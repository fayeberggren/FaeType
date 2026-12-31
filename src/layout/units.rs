//! What fonts have made of the words of texts, each kept with the space behind it.
//!
//! New text is shaped as it stands but for the words that are known: all new ones up to the end of the
//! run at once, one behind the other. The shaper tells how far what it did at one has to do with those
//! beside it ([`Edge`](crate::shape::Edge)). A word that has nothing to do with them comes out the same
//! wherever it stands, and is kept. One that hangs together with the next is kept with that, and where
//! most do, or the font has rules of another kind, runs come out as a whole.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::marks::Lay;
use super::rules::{Node, clings, goes_on, joining, own_script};
use super::shaped::{is_break, is_space};
use crate::face::{Face, FaceInstance};
use crate::lookup::{Seed, Table, same_bytes};
use crate::shape::{
    CONTEXT, Direction, Feature, Run, ShapedGlyph, Tail, is_default_ignorable, joins,
    native_direction, own_shaper, shape_direct, shape_units,
};
use crate::tables::{Tag, u16_at, u32_at};
use crate::unicode::props::{BidiClass, Class, LineBreak, Place, Script};
use crate::unicode::segment::{BREAK, GRAPHEMES};

/// What a unit was shaped behind: either of the next two, or a space of its run, or the start of that. That may
/// hang on how the letter before it joins ([`joining`]), or in Indic scripts on whether a word goes on there,
/// and a mark on whether the paragraph begins.
pub const ANY: u8 = 0;
pub const MID: u8 = 1;
pub const START: u8 = 2;
const WORD: u8 = 6;
const FIRST: u8 = 7;
/// And before what: more of its run, or the end of that, which a letter may join behind it.
pub const ON: u8 = 1;
const END: u8 = 2;
pub const JOINED: u8 = 3;

/// As many bytes may a unit have, and so many are shaped at once.
const LONG: usize = 256;
const CHUNK: usize = 2048;
/// So far ahead is looked for what is to be shaped.
const FAR: usize = 1 << 14;
/// What stands so near to the end of a part of a run may come out otherwise in more of it.
const MARGIN: usize = 64;
/// How many bytes may be kept.
const BUDGET: usize = 16 << 20;
/// How many looks and voices may be known.
const LOOKS: usize = 256;
/// How many of the last runs that came out as a whole are looked through for a part.
const WHOLES: usize = 8;

/// A face at a size with a language and features, by what tells it from others. It doesn't hold the face.
#[derive(Debug)]
pub struct Look {
    pub nr: u32,
    face: u64,
    coords: Box<[i32]>,
    size: u16,
    language: Box<str>,
    features: Box<[Feature]>,
}

/// Initial and maximum slot counts for a shared 2-way set-associative single-character table
/// (powers of two; each bucket holds 2 consecutive [`Single`] entries).
const SINGLES_MIN: usize = 128;
const SINGLES_MAX: usize = 16384;

/// Bit in [`Single::voice`] indicating `unit.tail != Tail::None`.
pub const SINGLE_TAIL: u16 = 0x8000;
/// Bit in [`Single::voice`] indicating the character has no own script (`Script::Common`).
pub const SINGLE_COMMON: u16 = 0x4000;
/// Mask for the voice index stored in [`Single::voice`].
pub const SINGLE_VOICE_MASK: u16 = 0x3FFF;

/// A direct-mapped single-character cache entry for simple standalone (`is_alone`) units (16 bytes).
/// Presence in a table guarantees `!clings`, `!is_break`, `!is_space`, `!default_ignorable`,
/// `!emoji`, `line_break != SA`, non-RTL/bidi-control, and `glyph != 0`.
#[derive(Clone, Copy)]
pub struct Single {
    pub ch: u32,
    pub unit: u32,
    pub glyph: u16,
    pub advance: i16,
    /// Bits 0..14: voice index; bit 14 ([`SINGLE_COMMON`]): no own script; bit 15 ([`SINGLE_TAIL`]): `tail != Tail::None`.
    pub voice: u16,
    pub class: Class,
}

impl Default for Single {
    fn default() -> Single {
        Single {
            ch: 0,
            unit: 0,
            glyph: 0,
            advance: 0,
            voice: 0,
            class: Class(0),
        }
    }
}

/// Slot in a `mask + 1`-entry [`Single`] table for character `ch`. Retained for callers outside
/// this track; prefer [`lookup_single`] for 2-way tables. O(1).
#[allow(dead_code)]
#[inline(always)]
pub fn single_slot(ch: u32, mask: usize) -> usize {
    (ch.wrapping_mul(0x9E37_79B9) >> 20) as usize & mask
}

/// Even starting slot of the 2-way bucket for `ch` in a `mask + 1`-entry [`Single`] table
/// (`mask` is `2 * buckets - 1`, power of two minus one). True top-bits Fibonacci hashing keeps
/// contiguous Unicode blocks evenly spread at every table size up to [`SINGLES_MAX`]. O(1).
#[inline(always)]
pub fn single_bucket(ch: u32, mask: usize) -> usize {
    let h = u64::from(ch.wrapping_mul(0x9E37_79B9));
    ((h * ((mask + 1) as u64)) >> 32) as usize & !1
}

/// Looks up `ch` in either way of its 2-way bucket inside `slots` (`slots.len() == mask + 1`). O(1).
#[inline(always)]
pub fn lookup_single(slots: &[Single], mask: usize, ch: u32) -> Option<Single> {
    let base = single_bucket(ch, mask);
    let way0 = slots[base];
    if way0.ch == ch {
        return Some(way0);
    }
    let way1 = slots[base | 1];
    if way1.ch == ch {
        return Some(way1);
    }
    None
}

/// Decodes the UTF-8 scalar value starting at `bytes[at..]` and returns `(ch, next_at)`. O(1).
#[inline(always)]
pub fn read_char(bytes: &[u8], at: usize) -> (u32, usize) {
    let b0 = bytes[at];
    if b0 < 0x80 {
        (u32::from(b0), at + 1)
    } else if b0 < 0xE0 {
        let ch = (u32::from(b0 & 0x1F) << 6) | u32::from(bytes[at + 1] & 0x3F);
        (ch, at + 2)
    } else if b0 < 0xF0 {
        let ch = (u32::from(b0 & 0x0F) << 12)
            | (u32::from(bytes[at + 1] & 0x3F) << 6)
            | u32::from(bytes[at + 2] & 0x3F);
        (ch, at + 3)
    } else {
        let ch = (u32::from(b0 & 0x07) << 18)
            | (u32::from(bytes[at + 1] & 0x3F) << 12)
            | (u32::from(bytes[at + 2] & 0x3F) << 6)
            | u32::from(bytes[at + 3] & 0x3F);
        (ch, at + 4)
    }
}

/// A look in one script and direction.
struct Voice {
    look: Arc<Look>,
    script: Script,
    direction: Direction,
    /// Whether its runs have letters: digits alone go from left to right in every script.
    letters: bool,
    /// Whether its runs come out as a whole.
    whole: bool,
    /// Whether some of its units stand nearer to some others.
    tails: bool,
    /// Whether the end of a run hangs on what is shaped behind it.
    bound: bool,
    /// How many units it has, and how many of them hang together with others.
    count: u32,
    open: u32,
    /// Index into [`Units::singles`] for simple standalone single-character units shared across scripts of the same look.
    singles: Option<u16>,
    /// Index into [`Units::tail_seconds`] for the per-face second-glyph bitset.
    tail_second: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    /// The font is being asked for it.
    Asked,
    /// It hangs together with what follows it in its run.
    Open,
    Shaped,
}

/// Bit in [`Unit::flags`] indicating all bytes of the unit belong to one script with no line break.
pub const UNIT_SINGLE_SCRIPT: u8 = 1;
/// Bit in [`Unit::flags`] indicating the unit has no default-ignorable or non-ASCII-space characters.
pub const UNIT_PLAIN_HANG: u8 = 2;
/// Bit in [`Unit::flags`] indicating all bytes of the unit are printable ASCII (`0x20..=0x7E`).
pub const UNIT_ASCII: u8 = 4;
/// Bit in [`Unit::flags`] indicating every character in the unit is a standalone non-hidden
/// single-character grapheme cluster (no combining marks, joiners, or default-ignorables).
pub const UNIT_SINGLE_GRAPHEME: u8 = 8;
/// Bit in [`Unit::flags`] indicating at least one glyph in the unit has a negative `x_advance`.
pub const UNIT_NEGATIVE_ADVANCE: u8 = 16;

/// A stretch of text that comes out by itself.
#[derive(Clone, Copy)]
pub struct Unit {
    text: [u32; 2],
    pub glyphs: [u32; 2],
    voice: u16,
    pub left: u8,
    pub right: u8,
    pub state: State,
    pub tail: Tail,
    /// Bit flags ([`UNIT_SINGLE_SCRIPT`], [`UNIT_PLAIN_HANG`]).
    pub flags: u8,
    /// What was made of its letters last: whether a line may end before it, and nothing else about
    /// lines, and how far it reaches up to the white space at its end.
    pub plain: Option<bool>,
    pub advance: i32,
    pub content: i32,
    pub before: Node,
    pub after_first: Node,
    pub after: Node,
}

/// A [`ShapedGlyph`] of a unit in 8 bytes, spilling rare wide values to [`Units::wide`].
#[derive(Clone, Copy)]
pub struct Glyph {
    /// If bit 0 is 0: bit 1 = unsafe_to_break, bits 2..16 = cluster (< 16.384), bits 16..32 = offset.
    /// If bit 0 is 1: bits 1..32 = index into `Units::wide`.
    packed: u32,
    glyph: u16,
    advance: i16,
}

/// Overflow storage for a [`Glyph`] whose cluster, advance, or offset index exceeds compact range.
#[derive(Clone, Copy)]
struct WideGlyph {
    place: u32,
    x_advance: i32,
    offset: u32,
}

/// What a run is asked for with: its text, in which it knows its place, its voice, and the instance.
#[derive(Clone, Copy)]
pub struct Asked<'a> {
    pub text: &'a str,
    pub lay: &'a Lay,
    pub voice: u16,
}

/// A unit that is shaped with others.
struct Part {
    range: Range<usize>,
    sides: [u8; 2],
    unit: u32,
}

#[derive(Default)]
pub struct Units {
    seed: Seed,
    /// Those that texts have (kept alive across short-lived layouts on the same face).
    looks: Vec<Arc<Look>>,
    voices: Vec<Voice>,
    places: Table<u32>,
    pub units: Vec<Unit>,
    texts: Vec<u8>,
    pub glyphs: Vec<Glyph>,
    wide: Vec<WideGlyph>,
    offsets: Vec<[i32; 2]>,
    /// By voice, how much nearer the first glyph of a unit stands to the last one of another: as much is
    /// in the advance of that, and in its own.
    sums: HashMap<(u16, u64, u64), [i32; 2], Seed>,
    /// Where the last runs stood that came out as a whole, and their units.
    wholes: Vec<(usize, u32)>,
    /// Shared single-character tables keyed by `(look.nr, direction, letters)`.
    singles: Vec<SinglesTable>,
    /// Per-face second-glyph bitsets used to skip `Units::sum` / `Units::learn` on unseen `Tail::Cluster` pairs.
    tail_seconds: Vec<TailSecond>,
}

/// Per-face bitset of glyph IDs that may be inspected as the second or lookahead glyph by any
/// `GPOS`, `GSUB`, or `kern` lookup. A standalone single-glyph unit absent from `bits` is
/// guaranteed to produce `[0, 0]` after a `Tail::Cluster` unit.
struct TailSecond {
    face: u64,
    /// `None` when the font uses tables we conservatively decline to analyse (e.g. `morx`,
    /// `kerx`, `GPOS` cursive positioning, non-zero class-0 PairPos, or malformed offsets).
    bits: Option<Box<[u64]>>,
}

/// 2-way set-associative cache of standalone single-character units shared across scripts of one look.
struct SinglesTable {
    look: u32,
    direction: Direction,
    letters: bool,
    count: u16,
    slots: Box<[Single]>,
}

/// Whether the character that `bytes` begin with, from the first ideographs on, is a unit of its own: all but
/// those of the scripts there that write their letters as others do. O(1).
#[inline(always)]
pub fn is_alone(bytes: &[u8]) -> bool {
    matches!(bytes, [0xE3..=0xE9 | 0xEB..=0xEF | 0xF1.., ..] | [0xEA, ..0x94 | 0xB0.., ..] | [0xF0, 0x97 | 0x98 | 0x9A..=0x9D | 0x9F.., ..])
}

/// The end of the unit that begins at `at`: behind the next space, or before a character that is one by
/// itself; but no cluster is parted, and nothing hidden stands at the start of one. None if it is long.
/// O(bytes of it).
#[inline(always)]
pub fn unit_end(text: &str, at: usize, until: usize) -> Option<usize> {
    let bytes = &text.as_bytes()[..until];
    let mut end = at;
    let mut clusters = (at, GRAPHEMES.start);
    loop {
        let first = bytes[end];
        let alone = first < b' ' || is_alone(&bytes[end..]);
        end += match first {
            ..0xE3 => 0,
            0xE3..0xF0 => 3,
            0xF0.. => 4,
        };
        end += match alone {
            true => usize::from(first < b' '),
            false => {
                let found = bytes[end..]
                    .iter()
                    .take(LONG)
                    .position(|&its| its <= b' ' || its >= 0xE3);
                let found = found.unwrap_or(bytes.len() - end);
                found + usize::from(bytes.get(end + found) == Some(&b' '))
            }
        };
        if end - at > LONG {
            return None;
        }
        let next = match bytes.get(end) {
            None => return Some(end),
            Some(0..=0xC1 | 0xC3..=0xCB | 0xE4..=0xE9)
                if first < 0xE3 && bytes[end - 1] == b' ' =>
            {
                return Some(end);
            }
            Some(0xE3..) if !alone && bytes[end - 1] != b' ' && !is_alone(&bytes[end..]) => {
                continue;
            }
            Some(_) => text[end..].chars().next().expect("one"),
        };
        let place = Place::of(next);
        let mut begins = || {
            while clusters.0 < end {
                let (place, next) = Place::read(bytes, clusters.0).expect("one");
                clusters = (next, GRAPHEMES.step(clusters.1, Some(place.class())));
            }
            GRAPHEMES.step(clusters.1, Some(place.class())).answers() & BREAK != 0
        };
        // The shaper takes a picture behind a joiner for a part of the one before that.
        let joined = || bytes[..end].ends_with("\u{200d}".as_bytes());
        if !clings(place, next) && (bytes[end - 1] == b' ' || begins() && !joined()) {
            return Some(end);
        }
    }
}

impl PartialEq for Look {
    fn eq(&self, other: &Look) -> bool {
        self.nr == other.nr
    }
}

impl Units {
    /// Forgets its units if they take more than their share. For a time when no line is at work. O(units).
    #[inline(always)]
    pub fn rest(&mut self) {
        if self.bytes() > BUDGET {
            let (looks, mut voices) = (
                std::mem::take(&mut self.looks),
                std::mem::take(&mut self.voices),
            );
            for v in &mut voices {
                v.singles = None;
                v.tail_second = None;
            }
            *self = Units {
                looks,
                voices,
                ..Units::default()
            };
        }
    }

    /// Begins anew if it knows too many looks. For a time when no text is at work. O(1) amortised.
    pub fn renew(&mut self) {
        if self.looks.len().max(self.voices.len()) > LOOKS {
            *self = Units::default();
        }
    }

    /// The glyphs of a text by itself, in its order. O(text) plus shaping cost.
    pub fn alone(&mut self, lay: &Lay, text: &str) -> Vec<ShapedGlyph> {
        let voice = self.voice(lay, Script::Common);
        self.shape(&Asked { text, lay, voice }, text, 0..text.len(), None)
            .0
    }

    /// Approximate heap bytes retained by this unit cache. O(looks + singles).
    pub fn bytes(&self) -> usize {
        let singles: usize = self
            .singles
            .iter()
            .map(|t| t.slots.len() * size_of::<Single>())
            .sum();
        let tail_seconds: usize = self
            .tail_seconds
            .iter()
            .map(|t| t.bits.as_ref().map_or(0, |b| b.len() * size_of::<u64>()))
            .sum();
        let looks: usize = self
            .looks
            .iter()
            .map(|l| {
                size_of::<Look>()
                    + l.coords.len() * size_of::<i32>()
                    + l.language.len()
                    + l.features.len() * size_of::<Feature>()
            })
            .sum();
        self.places.bytes(0)
            + self.units.capacity() * size_of::<Unit>()
            + self.texts.capacity()
            + self.glyphs.capacity() * size_of::<Glyph>()
            + self.wide.capacity() * size_of::<WideGlyph>()
            + self.offsets.capacity() * 8
            + self.sums.capacity() * 40
            + self.looks.capacity() * size_of::<Arc<Look>>()
            + looks
            + self.voices.capacity() * size_of::<Voice>()
            + self.singles.capacity() * size_of::<SinglesTable>()
            + self.tail_seconds.capacity() * size_of::<TailSecond>()
            + self.wholes.capacity() * size_of::<(usize, u32)>()
            + singles
            + tail_seconds
    }

    /// The cluster offset of `glyph` within its unit. O(1).
    #[inline(always)]
    pub fn glyph_cluster(&self, glyph: Glyph) -> usize {
        if glyph.packed & 1 == 0 {
            ((glyph.packed >> 2) & 0x3FFF) as usize
        } else {
            (self.wide[(glyph.packed >> 1) as usize].place >> 1) as usize
        }
    }

    /// The horizontal advance of `glyph` in font units. O(1).
    #[inline(always)]
    pub fn glyph_advance(&self, glyph: Glyph) -> i32 {
        if glyph.packed & 1 == 0 {
            i32::from(glyph.advance)
        } else {
            self.wide[(glyph.packed >> 1) as usize].x_advance
        }
    }

    /// Whether the text can be cut safely before byte `at` of the unit at `glyph`. O(1).
    #[inline(always)]
    pub fn glyph_is_safe(&self, glyph: Glyph, at: usize) -> bool {
        if glyph.packed & 1 == 0 {
            ((glyph.packed >> 1) & 0x7FFF) as usize == 2 * at
        } else {
            self.wide[(glyph.packed >> 1) as usize].place as usize == 2 * at
        }
    }

    /// The 2-way set-associative single-character table of `voice`, if active. O(1).
    #[inline(always)]
    pub fn singles(&self, voice: u16) -> Option<&[Single]> {
        let v = &self.voices[usize::from(voice)];
        if v.whole || joins(v.script) {
            return None;
        }
        let idx = v.singles?;
        Some(&self.singles[usize::from(idx)].slots)
    }

    /// Returns the per-voice second-glyph bitset if already built and sound for `Tail::Cluster`
    /// skipping. O(1).
    #[inline(always)]
    pub fn tail_second(&self, voice: u16) -> Option<&[u64]> {
        let idx = self.voices[usize::from(voice)].tail_second?;
        self.tail_seconds[usize::from(idx)].bits.as_deref()
    }

    /// Ensures the per-face second-glyph bitset for `voice` is populated (lazily, at most once
    /// per face), returning it if sound for `Tail::Cluster` skipping. O(lookups) on first call,
    /// O(1) thereafter.
    pub fn ensure_tail_second(
        &mut self,
        voice: u16,
        instance: Option<&FaceInstance>,
    ) -> Option<&[u64]> {
        let v_idx = usize::from(voice);
        if let Some(idx) = self.voices[v_idx].tail_second {
            return self.tail_seconds[usize::from(idx)].bits.as_deref();
        }
        let face_id = self.voices[v_idx].look.face;
        let idx = if let Some(pos) = self.tail_seconds.iter().position(|t| t.face == face_id) {
            pos
        } else {
            let instance = instance?;
            if instance.face().id() != face_id || self.tail_seconds.len() >= usize::from(u16::MAX) {
                return None;
            }
            let bits = build_tail_second(instance.face());
            self.tail_seconds.push(TailSecond {
                face: face_id,
                bits,
            });
            self.tail_seconds.len() - 1
        };
        self.voices[v_idx].tail_second = Some(idx as u16);
        self.tail_seconds[idx].bits.as_deref()
    }

    /// Whether `glyph` is guaranteed not to be inspected as a second or lookahead glyph after a
    /// `Tail::Cluster` unit according to `bits`. O(1).
    #[inline(always)]
    pub fn glyph_tail_safe(bits: &[u64], glyph: u16) -> bool {
        match bits.get((glyph as usize) >> 6) {
            Some(&word) => (word >> (glyph & 63)) & 1 == 0,
            None => true,
        }
    }

    /// Returns or allocates the shared single-character table index for `voice`.
    /// Returns `None` if `u16::MAX` tables already exist. O(tables).
    fn singles_slot(&mut self, voice: u16) -> Option<usize> {
        if let Some(idx) = self.voices[usize::from(voice)].singles {
            return Some(usize::from(idx));
        }
        let v = &self.voices[usize::from(voice)];
        let key = (v.look.nr, v.direction, v.letters);
        let idx = if let Some(pos) = self
            .singles
            .iter()
            .position(|t| (t.look, t.direction, t.letters) == key)
        {
            pos
        } else {
            if self.singles.len() >= usize::from(u16::MAX) {
                return None;
            }
            let slots: Box<[Single]> = vec![Single::default(); SINGLES_MIN].into_boxed_slice();
            self.singles.push(SinglesTable {
                look: key.0,
                direction: key.1,
                letters: key.2,
                count: 0,
                slots,
            });
            self.singles.len() - 1
        };
        self.voices[usize::from(voice)].singles = Some(idx as u16);
        Some(idx)
    }

    /// Evicts a single-character unit from `voice`'s shared [`SinglesTable`], if present. O(1).
    fn evict_single(&mut self, voice: u16, text_range: Range<usize>) {
        let Some(idx) = self.voices[usize::from(voice)].singles else {
            return;
        };
        let own = &self.texts[text_range];
        if let Ok(s) = std::str::from_utf8(own)
            && let Some(ch) = s.chars().next()
            && s.len() == ch.len_utf8()
        {
            let code = u32::from(ch);
            let tbl = &mut self.singles[usize::from(idx)];
            let base = single_bucket(code, tbl.slots.len() - 1);
            if tbl.slots[base].ch == code {
                tbl.slots[base].ch = 0;
                tbl.count = tbl.count.saturating_sub(1);
            } else if tbl.slots[base | 1].ch == code {
                tbl.slots[base | 1].ch = 0;
                tbl.count = tbl.count.saturating_sub(1);
            }
        }
    }

    /// Inserts `entry` into a 2-way bucket of `slots`, rotating way 0 to way 1 when both ways
    /// are occupied. Returns `true` if a previously empty slot was filled. O(1).
    #[inline(always)]
    fn single_put_2way(slots: &mut [Single], mask: usize, entry: Single) -> bool {
        let base = single_bucket(entry.ch, mask);
        if slots[base].ch == entry.ch {
            slots[base] = entry;
            return false;
        }
        if slots[base | 1].ch == entry.ch {
            slots[base | 1] = entry;
            return false;
        }
        if slots[base].ch == 0 {
            slots[base] = entry;
            return true;
        }
        if slots[base | 1].ch == 0 {
            slots[base | 1] = entry;
            return true;
        }
        slots[base | 1] = slots[base];
        slots[base] = entry;
        false
    }

    /// Inserts `entry` into `voice`'s shared 2-way single-character table, growing up to
    /// [`SINGLES_MAX`] at 50% load factor. Amortised O(1).
    fn singles_insert(&mut self, voice: u16, entry: Single) {
        if self.bytes() > BUDGET {
            return;
        }
        let Some(idx) = self.singles_slot(voice) else {
            return;
        };
        let tbl = &mut self.singles[idx];
        let mask = tbl.slots.len() - 1;
        let base = single_bucket(entry.ch, mask);
        let exists = tbl.slots[base].ch == entry.ch || tbl.slots[base | 1].ch == entry.ch;
        if !exists && usize::from(tbl.count) * 2 >= tbl.slots.len() && tbl.slots.len() < SINGLES_MAX
        {
            let new_len = (tbl.slots.len() * 2).min(SINGLES_MAX);
            let mut grown = vec![Single::default(); new_len].into_boxed_slice();
            let new_mask = new_len - 1;
            let mut kept = 0u16;
            for &old in tbl.slots.iter() {
                if old.ch != 0 && Self::single_put_2way(&mut grown, new_mask, old) {
                    kept += 1;
                }
            }
            if Self::single_put_2way(&mut grown, new_mask, entry) {
                kept += 1;
            }
            tbl.slots = grown;
            tbl.count = kept;
            return;
        }
        if Self::single_put_2way(&mut tbl.slots, mask, entry) {
            tbl.count += 1;
        }
    }

    /// Clears all entries belonging to `voice` from its shared single-character table. O(table).
    fn clear_singles(&mut self, voice: u16) {
        if let Some(idx) = self.voices[usize::from(voice)].singles {
            let tbl = &mut self.singles[usize::from(idx)];
            for slot in tbl.slots.iter_mut() {
                if slot.ch != 0 && slot.voice & SINGLE_VOICE_MASK == voice {
                    slot.ch = 0;
                    tbl.count = tbl.count.saturating_sub(1);
                }
            }
        }
    }

    /// Keeps `glyphs`, whose clusters are counted from `start` on, and gives their range, total
    /// advance, and whether any glyph has a negative `x_advance`. O(glyphs).
    fn keep(&mut self, glyphs: &[ShapedGlyph], start: u32) -> ([u32; 2], i32, bool) {
        let (from, mut advance, mut neg) = (self.glyphs.len() as u32, 0i32, false);
        grow(&mut self.glyphs, glyphs.len());
        for its in glyphs {
            neg |= its.x_advance < 0;
            let offset = [its.x_offset, its.y_offset];
            if offset != [0; 2] {
                grow(&mut self.offsets, 1);
                self.offsets.push(offset);
            }
            let offset = if offset == [0; 2] {
                0
            } else {
                self.offsets.len() as u32
            };
            let cluster = its.cluster - start;
            let glyph =
                if cluster < 16_384 && offset < 65_536 && i16::try_from(its.x_advance).is_ok() {
                    let packed = offset << 16 | cluster << 2 | u32::from(its.unsafe_to_break) << 1;
                    Glyph {
                        packed,
                        glyph: its.glyph,
                        advance: its.x_advance as i16,
                    }
                } else {
                    grow(&mut self.wide, 1);
                    let idx = self.wide.len() as u32;
                    let place = cluster << 1 | u32::from(its.unsafe_to_break);
                    self.wide.push(WideGlyph {
                        place,
                        x_advance: its.x_advance,
                        offset,
                    });
                    Glyph {
                        packed: idx << 1 | 1,
                        glyph: its.glyph,
                        advance: 0,
                    }
                };
            self.glyphs.push(glyph);
            advance = advance.saturating_add(its.x_advance);
        }
        ([from, self.glyphs.len() as u32], advance, neg)
    }

    /// Unpacks one compact [`Glyph`] into `(glyph_id, cluster, x_advance, x_offset, y_offset)`. O(1).
    #[inline(always)]
    pub fn unpack_glyph(&self, its: Glyph) -> (u16, u32, i32, i32, i32) {
        let (cluster, x_advance, off) = if its.packed & 1 == 0 {
            (
                (its.packed >> 2) & 0x3FFF,
                i32::from(its.advance),
                its.packed >> 16,
            )
        } else {
            let w = self.wide[(its.packed >> 1) as usize];
            (w.place >> 1, w.x_advance, w.offset)
        };
        let [x_offset, y_offset] = match off {
            0 => [0; 2],
            at => self.offsets[at as usize - 1],
        };
        (its.glyph, cluster, x_advance, x_offset, y_offset)
    }

    /// The one that all texts with this look have. O(looks × features).
    pub fn look(
        &mut self,
        instance: &FaceInstance,
        size: u16,
        language: &str,
        features: &[Feature],
    ) -> Arc<Look> {
        let face = instance.face().id();
        let same = |its: &&Arc<Look>| {
            (
                its.face,
                its.size,
                &*its.coords,
                &*its.language,
                &*its.features,
            ) == (face, size, instance.coords(), language, features)
        };
        if let Some(known) = self.looks.iter().find(same) {
            return Arc::clone(known);
        }
        // A text may be drawn with other units than those that it was laid out with.
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let look = Arc::new(Look {
            nr: COUNT.fetch_add(1, Ordering::Relaxed),
            face,
            coords: instance.coords().into(),
            size,
            language: language.into(),
            features: features.into(),
        });
        self.looks.push(Arc::clone(&look));
        look
    }

    /// The number of the voice in which `lay` has `script`. O(voices).
    pub fn voice(&mut self, lay: &Lay, script: Script) -> u16 {
        let direction = match (lay.up, lay.back) {
            (false, false) => Direction::LeftToRight,
            (false, true) => Direction::RightToLeft,
            (true, false) => Direction::TopToBottom,
            (true, true) => Direction::BottomToTop,
        };
        let look = lay.look.as_ref().expect("a face");
        let same = |its: &Voice| {
            (its.look.nr, its.script, its.direction, its.letters)
                == (look.nr, script, direction, lay.letters)
        };
        let at = self.voices.iter().position(same).unwrap_or_else(|| {
            // A run from left to right in a script from right to left depends on all of its text.
            let whole =
                lay.whole || !lay.back && native_direction(script) == Some(Direction::RightToLeft);
            self.voices.push(Voice {
                look: look.clone(),
                script,
                direction,
                letters: lay.letters,
                whole,
                tails: false,
                bound: false,
                count: 0,
                open: 0,
                singles: None,
                tail_second: None,
            });
            self.voices.len() - 1
        });
        u16::try_from(at).expect("too many font voices in one layout")
    }

    pub fn is_whole(&self, voice: u16) -> bool {
        self.voices[usize::from(voice)].whole
    }

    pub fn script(&self, voice: u16) -> Script {
        self.voices[usize::from(voice)].script
    }

    /// The UTF-8 bytes of unit `nr`. O(1).
    #[inline(always)]
    pub fn unit_text(&self, nr: u32) -> &[u8] {
        let range = self.units[nr as usize].text;
        &self.texts[range[0] as usize..range[1] as usize]
    }

    fn hash(&self, voice: u16, text: &str) -> u64 {
        let mut mix = self.seed.mix();
        mix.bytes(text.as_bytes());
        mix.pair(voice.into(), 0);
        mix.finish()
    }

    /// The unit `text` in `voice` for a place between `sides`, if it is known. O(bytes).
    #[inline(always)]
    pub fn find(&self, voice: u16, sides: [u8; 2], text: &str) -> Option<u32> {
        let fits = |its: &Unit| {
            let own = &self.texts[its.text[0] as usize..its.text[1] as usize];
            its.voice == voice
                && (its.left == ANY && sides[0] <= START || its.left == sides[0])
                && (its.right == ANY && sides[1] != JOINED || its.right == sides[1])
                && same_bytes(own, text.as_bytes())
        };
        self.places
            .find(self.hash(voice, text), |&nr| fits(&self.units[nr as usize]))
            .copied()
    }

    /// Inserts an unshaped unit record for `text` in `voice` between `sides`. O(text).
    fn put(&mut self, voice: u16, sides: [u8; 2], text: &str, state: State) -> u32 {
        let (nr, from) = (self.units.len() as u32, self.texts.len() as u32);
        grow(&mut self.texts, text.len());
        grow(&mut self.units, 1);
        self.texts.extend_from_slice(text.as_bytes());
        let node = Node::first("");
        self.units.push(Unit {
            text: [from, self.texts.len() as u32],
            glyphs: [0; 2],
            voice,
            left: sides[0],
            right: sides[1],
            state,
            tail: Tail::None,
            flags: 0,
            plain: None,
            advance: 0,
            content: 0,
            before: node,
            after_first: node,
            after: node,
        });
        self.places.insert(self.hash(voice, text), nr);
        nr
    }

    /// What stands before a run that begins at `at`. O(1) for non-joining, non-Indic scripts.
    #[inline(always)]
    pub fn left(&self, voice: u16, text: &str, at: usize) -> u8 {
        let script = self.script(voice);
        let (place, _) = Place::read(text.as_bytes(), at).expect("one");
        let mark = place.properties().general_category.is_mark();
        if !mark && !joins(script) && !is_indic(script) {
            return START;
        }
        let mut before = text[..at].chars().rev();
        if mark && begins(text, at) {
            FIRST
        } else if joins(script) {
            START + joining(before).0
        } else if is_indic(script) && before.next().is_some_and(goes_on) {
            WORD
        } else {
            START
        }
    }

    /// What stands behind a part that ends at `at` and whose run ends there or goes on. O(joining chars).
    pub fn right(&self, voice: u16, text: &str, at: usize, ends: bool) -> u8 {
        match ends {
            false => ON,
            true if joins(self.script(voice)) && joining(text[at..].chars()).1 => JOINED,
            true => END,
        }
    }

    /// The glyphs of the bytes `range` of `text`, what those that end at `ends` have to do with
    /// each other, and whether a whole run may be sliced safely at safe-to-break boundaries. In the
    /// order of the text, and along the line, their clusters counted from the start.
    /// O(glyphs + range) plus shaping cost.
    fn shape(
        &mut self,
        asked: &Asked,
        text: &str,
        range: Range<usize>,
        ends: Option<&[u32]>,
    ) -> (Vec<ShapedGlyph>, Option<Vec<crate::shape::Edge>>, bool) {
        let Voice {
            ref look,
            script,
            direction,
            ..
        } = self.voices[usize::from(asked.voice)];
        let Look {
            size,
            language,
            features,
            ..
        } = &**look;
        let instance = asked.lay.instance.as_ref().expect("a face");
        let run = Run {
            text,
            range,
            script,
            language,
            direction,
            size: *size,
        };
        let (shaped, edges, sliceable) = match ends {
            Some(ends) => {
                let (shaped, edges) = shape_units(instance, &run, features, ends);
                (shaped, edges, false)
            }
            None => {
                let (shaped, sliceable) = shape_direct(instance, &run, features);
                (shaped, None, sliceable)
            }
        };
        let mut glyphs = shaped.glyphs;
        if matches!(direction, Direction::RightToLeft | Direction::BottomToTop) {
            glyphs.reverse();
        }
        if instance.glyph(' ').is_none() {
            // Nothing is drawn for hidden characters then: what stands behind them is that of what shows.
            let (mut at, mut from) = (run.range.len() as u32, 0);
            for glyph in glyphs.iter_mut().rev() {
                if glyph.cluster != at {
                    let all = &text
                        [run.range.start + glyph.cluster as usize..run.range.start + at as usize];
                    let shown =
                        all.trim_start_matches(|its: char| is_default_ignorable(its.into()));
                    from = if shown.is_empty() {
                        glyph.cluster
                    } else {
                        at - shown.len() as u32
                    };
                    at = glyph.cluster;
                }
                glyph.cluster = from;
            }
        }
        if direction.is_vertical() {
            // Down a vertical line is along it, and right is above its baseline.
            for glyph in &mut glyphs {
                (glyph.x_advance, glyph.y_advance) = (-glyph.y_advance, 0);
                (glyph.x_offset, glyph.y_offset) = (-glyph.y_offset, glyph.x_offset);
            }
        }
        (glyphs, edges, sliceable)
    }

    /// Has the font shape the unit `first` between `sides`, and those `ahead` of it that aren't known: that
    /// gives the next one behind the end of another, if there is one, that stands behind what it says. `before`
    /// is the unit right before the first one in its run, where that begins, and behind what. False if the
    /// two hang together. O(bytes up to the last one) but for the shaping.
    #[inline(never)]
    pub fn learn(
        &mut self,
        asked: &Asked,
        before: Option<(usize, u32, u8)>,
        first: Range<usize>,
        sides: [u8; 2],
        mut ahead: impl FnMut(&Units, usize, u8) -> Option<(Range<usize>, [u8; 2], Option<u32>)>,
    ) -> bool {
        let (text, voice) = (asked.text, asked.voice);
        if self.bytes() > BUDGET {
            self.make_whole(voice);
            return false;
        }
        let mut parts: Vec<Part> = Vec::new();
        // The unit before the next one, and whether that is new.
        let mut last: Option<(Range<usize>, u32, bool)> =
            before.map(|(start, unit, _)| (start..first.start, unit, false));
        let start = |range: &Range<usize>| {
            before
                .filter(|before| before.0 == range.start)
                .map_or(MID, |before| before.2)
        };
        let (mut next, mut sides, mut known) = (
            first.clone(),
            sides,
            self.find(voice, sides, &text[first.clone()]),
        );
        let mut bytes = 0;
        let mut skipped = 0usize;
        loop {
            let tails = self.voices[usize::from(voice)].tails;
            // Whether the one before it has to stand there too.
            let near = match (&last, known) {
                (Some((_, _, true)), _) => tails,
                (Some((_, last, _)), Some(known)) => self.sum(*last, known).is_none(),
                (Some(_), None) => tails || parts.is_empty() && !text[..next.start].ends_with(' '),
                (None, _) => false,
            };
            let new = known.is_none();
            let unit = known.unwrap_or_else(|| {
                let loose = [
                    if sides[0] == MID { ANY } else { sides[0] },
                    if sides[1] == ON { ANY } else { sides[1] },
                ];
                self.put(voice, loose, &text[next.clone()], State::Asked)
            });
            if new || near {
                if let Some((range, unit, _)) = last.filter(|_| near)
                    && parts.last().is_none_or(|part| part.range != range)
                {
                    parts.push(Part {
                        sides: [start(&range), ON],
                        range,
                        unit,
                    });
                }
                bytes += next.len();
                parts.push(Part {
                    range: next.clone(),
                    sides,
                    unit,
                });
                skipped = 0;
            } else {
                skipped += 1;
            }
            last = (sides[1] == ON).then(|| (next.clone(), unit, new));
            if bytes >= CHUNK || next.end - first.start > FAR || skipped >= 16 {
                break;
            }
            let Some(more) = ahead(self, next.end, sides[1]) else {
                break;
            };
            (next, sides, known) = more;
        }
        // The text to shape: behind the characters before it, or in a run a space or the unit there.
        let from = parts[0].range.start;
        let mut buffer = String::new();
        let begins = begins(text, from);
        if !begins {
            let context = text[..from]
                .char_indices()
                .rev()
                .take(CONTEXT)
                .last()
                .map_or(from, |its| its.0);
            let start = text[context..from]
                .char_indices()
                .rev()
                .take_while(|its| Place::of(its.1).class().bidi() != BidiClass::B)
                .last();
            buffer.push_str(&text[context + start.map_or(from - context, |its| its.0)..from]);
        }
        let mut start = buffer.len();
        let within = parts[0].sides[0] == MID;
        if within {
            // What a run begins with has nothing to do with the one before it but for this character.
            start -= buffer.chars().next_back().map_or(0, char::len_utf8);
        }
        let has_space = asked
            .lay
            .instance
            .as_ref()
            .is_some_and(|f| f.glyph(' ').is_some());
        let own = buffer.len();
        let mut ends: Vec<u32> = Vec::new();
        if within {
            ends.push((own - start) as u32);
        }
        let mut part_edge: Vec<usize> = Vec::with_capacity(parts.len());
        let mut mid_after_space: Vec<bool> = Vec::new();
        if within {
            mid_after_space.push(false);
        }
        for (nr, part) in parts.iter().enumerate() {
            if nr > 0
                && part.sides[0] == START
                && parts[nr - 1].range.end != part.range.start
                && !buffer.ends_with(' ')
                && has_space
            {
                buffer.push(' ');
                ends.push((buffer.len() - start) as u32);
                mid_after_space.push(false);
            }
            part_edge.push(ends.len());
            let after_sp = part.sides[0] == MID && text[..part.range.start].ends_with(' ');
            mid_after_space.push(after_sp);
            buffer.push_str(&text[part.range.clone()]);
            ends.push((buffer.len() - start) as u32);
        }
        let end = buffer.len();
        let behind = parts.last().expect("one").range.end;
        buffer.extend(text[behind..].chars().take(CONTEXT));
        let (glyphs, edges, _) = self.shape(asked, &buffer, start..end, Some(&ends));
        let Some(mut edges) = edges else {
            self.voices[usize::from(voice)].whole = true;
            self.forget(&parts);
            return false;
        };

        let mut glyphs = glyphs;
        // Where the glyphs of each begin.
        let mut bounds = vec![0];
        let mut nr = 0;
        for &end in &ends {
            nr += glyphs[nr..]
                .iter()
                .take_while(|glyph| glyph.cluster < end)
                .count();
            bounds.push(nr);
        }
        let back = matches!(
            self.voices[usize::from(voice)].direction,
            Direction::RightToLeft | Direction::BottomToTop
        );
        for at in 0..edges.len() {
            // A cluster that goes on with the next one is parted by none.
            edges[at].open |= at + 1 < edges.len()
                && glyphs
                    .get(bounds[at + 1])
                    .is_none_or(|next| next.cluster != ends[at]);
            // One that looks at the character before it hangs on that, but if that is a space of its run.
            if at > 0 && edges[at].back && !mid_after_space[at] {
                edges[at - 1].open = true;
            }
        }
        for at in 0..edges.len() {
            let edge = edges[at];
            if !edge.open && (edge.sum, edge.next) != (0, 0) {
                if let Some(last) = glyphs[bounds[at]..bounds[at + 1]].last_mut() {
                    last.x_advance -= edge.sum;
                    last.x_offset -= if back { edge.sum } else { 0 };
                }
                if let Some(first) = glyphs.get_mut(bounds[at + 1]) {
                    first.x_advance -= edge.next;
                    first.x_offset -= if back { 0 } else { edge.next };
                }
            }
        }
        let syllables = own_shaper(self.script(voice), None);
        let mut stored: Vec<Option<u32>> = vec![None; parts.len()];
        let mut hangs = 0;
        let mut at = 0;
        while at < parts.len() {
            let edge = |nr: usize| edges[part_edge[nr]];
            let (first, mut last) = (at, at);
            while edge(last).open
                && last + 1 < parts.len()
                && parts[last].sides[1] == ON
                && parts[last].range.end == parts[last + 1].range.start
            {
                last += 1;
            }
            at = last + 1;
            hangs += (last - first) as u32;
            let first_e = part_edge[first];
            let last_e = part_edge[last];
            if first_e > 0 && edges[first_e - 1].open {
                // It hangs on what isn't before it in the text, or not in its line.
                self.forget(&parts[first..=last]);
                continue;
            }
            if edge(last).open && parts[last].sides[1] == END && at < parts.len() {
                // What isn't there has a say in it.
                self.voices[usize::from(voice)].bound = true;
                self.forget(&parts[first..=last]);
                continue;
            }
            for nr in first..last {
                if nr == first {
                    let (v_idx, text_range) = {
                        let its = &mut self.units[parts[first].unit as usize];
                        (its.state, its.right) = (State::Open, ON);
                        (its.voice, its.text[0] as usize..its.text[1] as usize)
                    };
                    self.evict_single(v_idx, text_range);
                } else {
                    self.put(
                        voice,
                        [ANY, ON],
                        &text[parts[first].range.start..parts[nr].range.end],
                        State::Open,
                    );
                }
            }
            let sides = [parts[first].sides[0], parts[last].sides[1]];
            let unit = match last > first {
                true => {
                    self.forget(&parts[first + 1..=last]);
                    self.put(
                        voice,
                        sides,
                        &text[parts[first].range.start..parts[last].range.end],
                        State::Asked,
                    )
                }
                false => parts[first].unit,
            };
            let start = first_e.checked_sub(1).map_or(0, |nr| ends[nr]);
            let its = &self.units[unit as usize];
            let open = edge(last).open;
            (stored[first], stored[last]) = (Some(unit), Some(unit));
            if its.state != State::Asked {
                continue;
            }
            let own_text = &text[parts[first].range.start..parts[last].range.end];
            // A unit that is open within a run must not be shadowed by an `ANY`-right entry from a run's end.
            let has_open = sides[1] == END && self.has_open(voice, own_text);
            let its = &mut self.units[unit as usize];
            its.left = if sides[0] <= START && !edge(first).back {
                ANY
            } else {
                sides[0]
            };
            // Behind the end of a run a syllable might have gone on.
            its.right = if sides[1] == JOINED
                || open
                || has_open
                || sides[1] == END && syllables && !text[..parts[last].range.end].ends_with(' ')
            {
                sides[1]
            } else {
                ANY
            };
            its.state = if open && sides[1] == ON {
                State::Open
            } else {
                State::Shaped
            };
            hangs += u32::from(its.state == State::Open);
            let own = &glyphs[bounds[first_e]..bounds[last_e + 1]];
            its.tail = match edge(last).tail {
                // The next one goes by the last glyph, and sees not that others are of its cluster.
                Tail::Cluster
                    if own.len() > 1
                        && own[own.len() - 1].cluster == own[own.len() - 2].cluster =>
                {
                    Tail::All
                }
                tail => tail,
            };
            let (kept, adv, neg) = self.keep(own, start);
            let its = &mut self.units[unit as usize];
            (its.glyphs, its.advance) = (kept, adv);
            if neg {
                its.flags |= UNIT_NEGATIVE_ADVANCE;
            }
            if is_alone(own_text.as_bytes()) {
                let ch = own_text.chars().next().expect("one");
                if own_text.len() == ch.len_utf8() {
                    let v_script = self.voices[usize::from(voice)].script;
                    let code = u32::from(ch);
                    let place = Place::of(ch);
                    let props = place.properties();
                    let own_sc = own_script(place);
                    let plain_ch = (own_sc == Some(v_script) || own_sc.is_none())
                        && !clings(place, ch)
                        && !is_break(place)
                        && !is_space(ch, props)
                        && !props.default_ignorable
                        && !props.emoji
                        && props.line_break != LineBreak::SA
                        && !matches!(
                            place.class().bidi(),
                            BidiClass::R
                                | BidiClass::AL
                                | BidiClass::AN
                                | BidiClass::LRE
                                | BidiClass::LRO
                                | BidiClass::RLE
                                | BidiClass::RLO
                                | BidiClass::PDF
                                | BidiClass::LRI
                                | BidiClass::RLI
                                | BidiClass::FSI
                                | BidiClass::PDI
                        )
                        && !matches!(ch, '\t' | '\u{fe0e}' | '\u{fe0f}' | '\u{20e3}' | '\u{ad}');
                    if plain_ch
                        && its.state == State::Shaped
                        && its.left == ANY
                        && its.right == ANY
                        && !joins(v_script)
                        && !self.voices[usize::from(voice)].whole
                        && voice <= SINGLE_VOICE_MASK
                        && own.len() == 1
                        && own[0].glyph != 0
                        && own[0].x_offset == 0
                        && own[0].y_offset == 0
                        && own[0].cluster == start
                        && !own[0].unsafe_to_break
                        && let Ok(adv) = i16::try_from(own[0].x_advance)
                    {
                        let tail_bit = if its.tail != Tail::None {
                            SINGLE_TAIL
                        } else {
                            0
                        };
                        let common_bit = if own_sc.is_none() { SINGLE_COMMON } else { 0 };
                        let entry = Single {
                            ch: code,
                            unit,
                            glyph: own[0].glyph,
                            advance: adv,
                            voice: voice | common_bit | tail_bit,
                            class: place.class(),
                        };
                        self.singles_insert(voice, entry);
                    } else {
                        let text_range = self.units[unit as usize].text;
                        self.evict_single(voice, text_range[0] as usize..text_range[1] as usize);
                    }
                }
            }
        }
        let was_whole = self.voices[usize::from(voice)].whole;
        let its = &mut self.voices[usize::from(voice)];
        its.count += parts.len() as u32;
        its.open += hangs;
        its.whole |= its.count >= 32 && 4 * its.open > its.count;
        its.tails |= edges.iter().any(|edge| edge.tail != Tail::None);
        let now_whole = its.whole;
        let has_tails = its.tails;
        let has_singles = its.singles.is_some();
        let v_script = its.script;
        if !was_whole && now_whole {
            self.clear_singles(voice);
        }
        // Only build the second-glyph bitset for voices that actually populate `singles`
        // (non-joining, non-whole scripts with standalone >= 0xE3 glyphs such as CJK).
        if has_tails
            && has_singles
            && !now_whole
            && !joins(v_script)
            && self.voices[usize::from(voice)].tail_second.is_none()
        {
            self.ensure_tail_second(voice, asked.lay.instance.as_ref());
        }
        for nr in 1..parts.len() {
            if part_edge[nr - 1] + 1 != part_edge[nr] {
                continue;
            }
            let edge = edges[part_edge[nr - 1]];
            if let (false, Some(one), Some(other)) = (edge.open, stored[nr - 1], stored[nr])
                && self.units[one as usize].tail != Tail::None
            {
                self.sums.insert(
                    (voice, self.foot(one), self.head(other)),
                    [edge.sum, edge.next],
                );
            }
        }
        !(within && edges[0].open)
    }

    /// Takes those of `parts` out that the font was asked for in vain. O(parts).
    fn forget(&mut self, parts: &[Part]) {
        for part in parts {
            let unit = self.units[part.unit as usize];
            if unit.state == State::Asked {
                let hash = {
                    let mut mix = self.seed.mix();
                    mix.bytes(&self.texts[unit.text[0] as usize..unit.text[1] as usize]);
                    mix.pair(unit.voice.into(), 0);
                    mix.finish()
                };
                self.places.remove(hash, |&nr| nr == part.unit);
            }
        }
    }

    /// Whether `text` in `voice` already has an open unit within a run. O(bytes).
    fn has_open(&self, voice: u16, text: &str) -> bool {
        let is_open = |its: &Unit| {
            let own = &self.texts[its.text[0] as usize..its.text[1] as usize];
            its.voice == voice && its.state == State::Open && same_bytes(own, text.as_bytes())
        };
        self.places
            .find(self.hash(voice, text), |&nr| {
                is_open(&self.units[nr as usize])
            })
            .is_some()
    }

    /// Has runs of `voice` come out as a whole from now on. O(SINGLES) when cached.
    pub fn make_whole(&mut self, voice: u16) {
        self.voices[usize::from(voice)].whole = true;
        self.clear_singles(voice);
    }

    /// Has a unit hang together with what follows it from now on. O(SINGLES) if flipping to whole, else O(1).
    pub fn open(&mut self, unit: u32) {
        let its = &mut self.units[unit as usize];
        let v_idx = its.voice;
        (its.state, its.right) = (State::Open, ON);
        let text_range = its.text[0] as usize..its.text[1] as usize;
        let voice = &mut self.voices[usize::from(v_idx)];
        let was_whole = voice.whole;
        voice.open += 1;
        voice.whole |= voice.count >= 32 && 4 * voice.open > voice.count;
        let now_whole = voice.whole;
        if !was_whole && now_whole {
            self.clear_singles(v_idx);
        } else {
            self.evict_single(v_idx, text_range);
        }
    }

    /// What of a unit says how near the next one stands, and what of that. O(text bytes of unit).
    fn foot(&self, unit: u32) -> u64 {
        let its = &self.units[unit as usize];
        match its.tail {
            Tail::All => 1 << 63 | u64::from(unit),
            _ => self.mark(its, true),
        }
    }

    /// Key identifying the leading glyph and codepoint of `unit`. O(1).
    fn head(&self, unit: u32) -> u64 {
        self.mark(&self.units[unit as usize], false)
    }

    /// Packs the first or last glyph and UTF-8 lead bytes of `its` into a hash key. O(text bytes of unit) when `last`.
    fn mark(&self, its: &Unit, last: bool) -> u64 {
        let [glyphs, text] =
            [its.glyphs, its.text].map(|range| range[0] as usize..range[1] as usize);
        let (glyphs, text) = (&self.glyphs[glyphs], &self.texts[text]);
        let (glyph, byte) = if last {
            let n = text.len();
            let at = if n == 0 {
                None
            } else if text[n - 1] < 0x80 {
                Some(n - 1)
            } else if n >= 3 && text[n - 3] >= 0xE0 && text[n - 3] < 0xF0 {
                Some(n - 3)
            } else if n >= 2 && text[n - 2] >= 0xC0 && text[n - 2] < 0xE0 {
                Some(n - 2)
            } else {
                text.iter().rposition(|&its| its & 0xC0 != 0x80)
            };
            (glyphs.last(), at)
        } else {
            (glyphs.first(), Some(0))
        };
        let lead = byte.map_or(0, |at| {
            text[at..]
                .iter()
                .take(4)
                .fold(0, |all, &its| all << 8 | u64::from(its))
        });
        lead << 16 | glyph.map_or(0, |its| its.glyph.into())
    }

    /// How much farther than by their advances `next` stands from `unit` before it: what the one's last
    /// glyph is wider by, and what the other's first is. None if that isn't known. O(1).
    #[inline(always)]
    pub fn sum(&self, unit: u32, next: u32) -> Option<[i32; 2]> {
        let its = &self.units[unit as usize];
        match its.tail {
            Tail::None => Some([0; 2]),
            Tail::Cluster => {
                let next_u = &self.units[next as usize];
                if its.state == State::Shaped
                    && next_u.state == State::Shaped
                    && next_u.left == ANY
                    && next_u.right == ANY
                    && next_u.glyphs[1] - next_u.glyphs[0] == 1
                    && let Some(bits) = self.tail_second(its.voice)
                    && Self::glyph_tail_safe(bits, self.glyphs[next_u.glyphs[0] as usize].glyph)
                {
                    return Some([0; 2]);
                }
                self.sums
                    .get(&(its.voice, self.foot(unit), self.head(next)))
                    .copied()
            }
            Tail::All => self
                .sums
                .get(&(its.voice, self.foot(unit), self.head(next)))
                .copied(),
        }
    }

    /// Whether the end of a run in `voice` may be shaped before something else. O(1).
    pub fn is_bound(&self, voice: u16) -> bool {
        self.voices[usize::from(voice)].bound
    }

    /// The end of the run in `voice` that has the byte at the start of `range` in it, or that of `range`, and
    /// whether the run ends there: where a cluster of another script begins or a line ends, and at `until`.
    /// O(bytes).
    pub fn run_end(
        &self,
        voice: u16,
        text: &str,
        range: Range<usize>,
        until: usize,
    ) -> (usize, bool) {
        let script = self.script(voice);
        let (mut at, mut cluster, mut own) = (range.start, GRAPHEMES.start, script);
        while at < until {
            let (place, next) = Place::read(text.as_bytes(), at).expect("one");
            cluster = GRAPHEMES.step(cluster, Some(place.class()));
            own = own_script(place).unwrap_or(own);
            if own != script && cluster.answers() & BREAK != 0 || is_break(place) {
                break;
            }
            if at >= range.end {
                return (at, false);
            }
            at = next;
        }
        (at, true)
    }

    /// The end of the run that was shaped last as a whole and can be cut safely at `at`. O(WHOLES × range).
    pub fn covered(&self, asked: &Asked, at: usize) -> Option<usize> {
        self.wholes.iter().find_map(|&(from, nr)| {
            let its = &self.units[nr as usize];
            let end = from + (its.text[1] - its.text[0]) as usize;
            if its.voice != asked.voice || !(from <= at && at < end) {
                return None;
            }
            let rel = at - from;
            let rest = &self.texts[its.text[0] as usize + rel..its.text[1] as usize];
            if asked.text.as_bytes().get(at..end) != Some(rest) {
                return None;
            }
            if rel > 0 {
                let all = &self.glyphs[its.glyphs[0] as usize..its.glyphs[1] as usize];
                let first = all.partition_point(|&glyph| self.glyph_cluster(glyph) < rel);
                if !all
                    .get(first)
                    .is_some_and(|&glyph| self.glyph_is_safe(glyph, rel))
                {
                    return None;
                }
            }
            Some(end)
        })
    }

    /// The glyphs of the bytes `range` as a run by themselves, and what their clusters are counted
    /// from: cut out of a longer run if that is safe on both sides, and else shaped. O(range).
    pub fn part_of(
        &mut self,
        asked: &Asked,
        range: Range<usize>,
        sides: [u8; 2],
    ) -> (usize, [u32; 2]) {
        let own = &asked.text.as_bytes()[range.clone()];
        let against = self.voices[usize::from(asked.voice)].direction == Direction::LeftToRight
            && native_direction(self.script(asked.voice)) == Some(Direction::RightToLeft);
        for &(from, nr) in &self.wholes {
            let its = self.units[nr as usize];
            let (text, all) = (
                &self.texts[its.text[0] as usize..its.text[1] as usize],
                &self.glyphs[its.glyphs[0] as usize..its.glyphs[1] as usize],
            );
            let Some(at) = range
                .start
                .checked_sub(from)
                .filter(|_| its.voice == asked.voice)
            else {
                continue;
            };
            let end = at + range.len();
            if text.get(at..end) != Some(own) || against && (at != 0 || end != text.len()) {
                continue;
            }
            let [first, last] = [at, end]
                .map(|place| all.partition_point(|&glyph| self.glyph_cluster(glyph) < place));
            let safe = |nr: usize, place: usize| {
                all.get(nr)
                    .is_some_and(|&glyph| self.glyph_is_safe(glyph, place))
            };
            let begins = if at == 0 {
                sides[0] == its.left
            } else {
                safe(first, at)
            };
            let ends = if end == text.len() {
                sides[1] == its.right
            } else {
                end + MARGIN <= text.len() && safe(last, end)
            };
            if begins && ends {
                return (
                    from,
                    [its.glyphs[0] + first as u32, its.glyphs[0] + last as u32],
                );
            }
        }
        let text = &asked.text[range.clone()];
        let known = self
            .find(asked.voice, sides, text)
            .filter(|&nr| self.units[nr as usize].state == State::Shaped);
        if known.is_none() && self.bytes() > BUDGET {
            let start = if begins(asked.text, range.start) {
                range.start
            } else {
                0
            };
            let (glyphs, _, _) = self.shape(
                asked,
                &asked.text[start..],
                range.start - start..range.end - start,
                None,
            );
            let (kept, _, _) = self.keep(&glyphs, 0);
            return (range.start, kept);
        }
        let mut sliceable = false;
        let nr = known.unwrap_or_else(|| {
            let nr = self.put(asked.voice, sides, text, State::Shaped);
            // A paragraph is a text of its own: a mark that begins it stands on a circle.
            let start = if begins(asked.text, range.start) {
                range.start
            } else {
                0
            };
            let (glyphs, _, ok) = self.shape(
                asked,
                &asked.text[start..],
                range.start - start..range.end - start,
                None,
            );
            sliceable = ok;
            let (kept, adv, neg) = self.keep(&glyphs, 0);
            let its = &mut self.units[nr as usize];
            (its.glyphs, its.advance) = (kept, adv);
            if neg {
                its.flags |= UNIT_NEGATIVE_ADVANCE;
            }
            nr
        });
        if sliceable {
            self.wholes.retain(|its| its.1 != nr);
            self.wholes.insert(0, (range.start, nr));
            self.wholes.truncate(WHOLES);
        }
        (range.start, self.units[nr as usize].glyphs)
    }
}

/// Makes room for `more` in `list`: an eighth of it, as it lives long. O(1) for each of all that it gets.
fn grow<T>(list: &mut Vec<T>, more: usize) {
    if list.capacity() - list.len() < more {
        list.reserve_exact(more.max(list.len() / 8));
    }
}

/// Whether the letters of `script` look at what stands before their run.
fn is_indic(script: Script) -> bool {
    use Script::*;
    matches!(
        script,
        Devanagari | Bengali | Gurmukhi | Gujarati | Oriya | Tamil | Telugu | Kannada | Malayalam
    )
}

/// Whether a paragraph begins at `at`.
fn begins(text: &str, at: usize) -> bool {
    text[..at]
        .chars()
        .next_back()
        .is_none_or(|its| Place::of(its).class().bidi() == BidiClass::B)
}

/// Dynamic bitset growing on demand up to 65.536 glyphs (8 KiB max).
struct GlyphBits {
    words: Vec<u64>,
    ops: usize,
}

const TAIL_BIT_MAX_OPS: usize = 200_000;

impl GlyphBits {
    fn new() -> GlyphBits {
        GlyphBits {
            words: Vec::new(),
            ops: 0,
        }
    }

    #[inline(always)]
    fn mark(&mut self, glyph: u16) -> bool {
        self.ops += 1;
        if self.ops > TAIL_BIT_MAX_OPS {
            return false;
        }
        let word = (glyph as usize) >> 6;
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        self.words[word] |= 1u64 << (glyph & 63);
        true
    }

    #[inline(always)]
    fn mark_range(&mut self, first: u16, last: u16) -> bool {
        if first > last {
            return true;
        }
        let count = usize::from(last - first) + 1;
        self.ops += count.min(64);
        if self.ops > TAIL_BIT_MAX_OPS {
            return false;
        }
        let end_word = (last as usize) >> 6;
        if end_word >= self.words.len() {
            self.words.resize(end_word + 1, 0);
        }
        let mut cur = first as usize;
        let end = last as usize;
        while cur <= end {
            let w = cur >> 6;
            let lo = cur & 63;
            let hi = (end - (w << 6)).min(63);
            let mask = if lo == 0 && hi == 63 {
                u64::MAX
            } else {
                ((1u64 << (hi - lo + 1)) - 1) << lo
            };
            self.words[w] |= mask;
            cur = (w + 1) << 6;
        }
        true
    }

    #[inline(always)]
    fn has(&self, glyph: u16) -> bool {
        self.words
            .get((glyph as usize) >> 6)
            .is_some_and(|&w| (w >> (glyph & 63)) & 1 != 0)
    }

    fn into_boxed(mut self) -> Box<[u64]> {
        while self.words.last() == Some(&0) {
            self.words.pop();
        }
        self.words.into_boxed_slice()
    }
}

/// Calls `f` for each covered glyph in an OpenType Coverage table at `data`. Returns `false` if
/// malformed or if `f` returns `false`. O(covered glyphs).
fn for_each_coverage(data: &[u8], mut f: impl FnMut(u16) -> bool) -> bool {
    let Ok(fmt) = u16_at(data, 0) else {
        return false;
    };
    let Ok(count) = u16_at(data, 2) else {
        return false;
    };
    match fmt {
        1 => {
            for i in 0..usize::from(count) {
                let Ok(g) = u16_at(data, 4 + i * 2) else {
                    return false;
                };
                if !f(g) {
                    return false;
                }
            }
            true
        }
        2 => {
            for i in 0..usize::from(count) {
                let at = 4 + i * 6;
                let (Ok(first), Ok(last)) = (u16_at(data, at), u16_at(data, at + 2)) else {
                    return false;
                };
                if first > last {
                    return false;
                }
                let mut g = first;
                loop {
                    if !f(g) {
                        return false;
                    }
                    if g == last {
                        break;
                    }
                    g += 1;
                }
            }
            true
        }
        _ => false,
    }
}

/// Marks every covered glyph of an OpenType Coverage table at `data`. O(ranges).
fn mark_coverage(data: &[u8], bits: &mut GlyphBits) -> bool {
    let Ok(fmt) = u16_at(data, 0) else {
        return false;
    };
    let Ok(count) = u16_at(data, 2) else {
        return false;
    };
    match fmt {
        1 => {
            for i in 0..usize::from(count) {
                let Ok(g) = u16_at(data, 4 + i * 2) else {
                    return false;
                };
                if !bits.mark(g) {
                    return false;
                }
            }
            true
        }
        2 => {
            for i in 0..usize::from(count) {
                let at = 4 + i * 6;
                let (Ok(first), Ok(last)) = (u16_at(data, at), u16_at(data, at + 2)) else {
                    return false;
                };
                if first > last || !bits.mark_range(first, last) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Marks every glyph mapped to a class where `pred(class)` holds. Returns `false` if malformed.
/// O(entries or ranges).
fn mark_class_def(data: &[u8], bits: &mut GlyphBits, mut pred: impl FnMut(u16) -> bool) -> bool {
    let Ok(fmt) = u16_at(data, 0) else {
        return false;
    };
    match fmt {
        1 => {
            let (Ok(start), Ok(count)) = (u16_at(data, 2), u16_at(data, 4)) else {
                return false;
            };
            for i in 0..usize::from(count) {
                let Ok(cls) = u16_at(data, 6 + i * 2) else {
                    return false;
                };
                if pred(cls) {
                    let Some(g) = start.checked_add(i as u16) else {
                        return false;
                    };
                    if !bits.mark(g) {
                        return false;
                    }
                }
            }
            true
        }
        2 => {
            let Ok(count) = u16_at(data, 2) else {
                return false;
            };
            for i in 0..usize::from(count) {
                let at = 4 + i * 6;
                let (Ok(first), Ok(last), Ok(cls)) =
                    (u16_at(data, at), u16_at(data, at + 2), u16_at(data, at + 4))
                else {
                    return false;
                };
                if first > last {
                    return false;
                }
                if pred(cls) && !bits.mark_range(first, last) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Scans a `Context` / `ContextPos` subtable (OpenType types GSUB 5 / GPOS 7) and marks glyphs
/// appearing in `input[1..]`. Returns `false` if malformed or class 0 is referenced. O(rules).
fn mark_context_subtable(sub: &[u8], bits: &mut GlyphBits) -> bool {
    let Ok(fmt) = u16_at(sub, 0) else {
        return false;
    };
    match fmt {
        1 => {
            let Ok(rs_count) = u16_at(sub, 4) else {
                return false;
            };
            for i in 0..usize::from(rs_count) {
                let Ok(rs_off) = u16_at(sub, 6 + i * 2) else {
                    return false;
                };
                if rs_off == 0 {
                    continue;
                }
                let Some(rs) = sub.get(usize::from(rs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(rs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    let Ok(r_off) = u16_at(rs, 2 + j * 2) else {
                        return false;
                    };
                    let Some(rule) = rs.get(usize::from(r_off)..) else {
                        return false;
                    };
                    let Ok(g_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    for k in 1..usize::from(g_count) {
                        let Ok(g) = u16_at(rule, 4 + (k - 1) * 2) else {
                            return false;
                        };
                        if !bits.mark(g) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        2 => {
            let (Ok(cd_off), Ok(cs_count)) = (u16_at(sub, 4), u16_at(sub, 6)) else {
                return false;
            };
            let Some(cd) = sub.get(usize::from(cd_off)..) else {
                return false;
            };
            let mut classes = Vec::new();
            for i in 0..usize::from(cs_count) {
                let Ok(cs_off) = u16_at(sub, 8 + i * 2) else {
                    return false;
                };
                if cs_off == 0 {
                    continue;
                }
                let Some(cs) = sub.get(usize::from(cs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(cs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    let Ok(r_off) = u16_at(cs, 2 + j * 2) else {
                        return false;
                    };
                    let Some(rule) = cs.get(usize::from(r_off)..) else {
                        return false;
                    };
                    let Ok(g_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    for k in 1..usize::from(g_count) {
                        let Ok(c) = u16_at(rule, 4 + (k - 1) * 2) else {
                            return false;
                        };
                        if c == 0 {
                            return false;
                        }
                        if !classes.contains(&c) {
                            classes.push(c);
                        }
                    }
                }
            }
            if classes.is_empty() {
                true
            } else {
                classes.sort_unstable();
                mark_class_def(cd, bits, |c| classes.binary_search(&c).is_ok())
            }
        }
        3 => {
            let Ok(g_count) = u16_at(sub, 2) else {
                return false;
            };
            for k in 1..usize::from(g_count) {
                let Ok(cov_off) = u16_at(sub, 6 + k * 2) else {
                    return false;
                };
                let Some(cov) = sub.get(usize::from(cov_off)..) else {
                    return false;
                };
                if !mark_coverage(cov, bits) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Scans a `ChainedContext` / `ChainedContextPos` subtable (OpenType types GSUB 6 / GPOS 8) and
/// marks glyphs appearing in `input[1..]` and `lookahead`. Returns `false` if malformed or class
/// 0 is referenced. O(rules).
fn mark_chained_context_subtable(sub: &[u8], bits: &mut GlyphBits) -> bool {
    let Ok(fmt) = u16_at(sub, 0) else {
        return false;
    };
    match fmt {
        1 => {
            let Ok(rs_count) = u16_at(sub, 4) else {
                return false;
            };
            for i in 0..usize::from(rs_count) {
                let Ok(rs_off) = u16_at(sub, 6 + i * 2) else {
                    return false;
                };
                if rs_off == 0 {
                    continue;
                }
                let Some(rs) = sub.get(usize::from(rs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(rs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    let Ok(r_off) = u16_at(rs, 2 + j * 2) else {
                        return false;
                    };
                    let Some(rule) = rs.get(usize::from(r_off)..) else {
                        return false;
                    };
                    let Ok(bt_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    let mut pos = 2 + usize::from(bt_count) * 2;
                    let Ok(in_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 1..usize::from(in_count) {
                        let Ok(g) = u16_at(rule, pos + (k - 1) * 2) else {
                            return false;
                        };
                        if !bits.mark(g) {
                            return false;
                        }
                    }
                    pos += usize::from(in_count.saturating_sub(1)) * 2;
                    let Ok(la_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 0..usize::from(la_count) {
                        let Ok(g) = u16_at(rule, pos + k * 2) else {
                            return false;
                        };
                        if !bits.mark(g) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        2 => {
            let (Ok(in_cd_off), Ok(la_cd_off), Ok(cs_count)) =
                (u16_at(sub, 6), u16_at(sub, 8), u16_at(sub, 10))
            else {
                return false;
            };
            let mut in_classes = Vec::new();
            let mut la_classes = Vec::new();
            for i in 0..usize::from(cs_count) {
                let Ok(cs_off) = u16_at(sub, 12 + i * 2) else {
                    return false;
                };
                if cs_off == 0 {
                    continue;
                }
                let Some(cs) = sub.get(usize::from(cs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(cs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    let Ok(r_off) = u16_at(cs, 2 + j * 2) else {
                        return false;
                    };
                    let Some(rule) = cs.get(usize::from(r_off)..) else {
                        return false;
                    };
                    let Ok(bt_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    let mut pos = 2 + usize::from(bt_count) * 2;
                    let Ok(in_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 1..usize::from(in_count) {
                        let Ok(c) = u16_at(rule, pos + (k - 1) * 2) else {
                            return false;
                        };
                        if c == 0 {
                            return false;
                        }
                        if !in_classes.contains(&c) {
                            in_classes.push(c);
                        }
                    }
                    pos += usize::from(in_count.saturating_sub(1)) * 2;
                    let Ok(la_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 0..usize::from(la_count) {
                        let Ok(c) = u16_at(rule, pos + k * 2) else {
                            return false;
                        };
                        if c == 0 {
                            return false;
                        }
                        if !la_classes.contains(&c) {
                            la_classes.push(c);
                        }
                    }
                }
            }
            if !in_classes.is_empty() {
                let Some(cd) = sub.get(usize::from(in_cd_off)..) else {
                    return false;
                };
                in_classes.sort_unstable();
                if !mark_class_def(cd, bits, |c| in_classes.binary_search(&c).is_ok()) {
                    return false;
                }
            }
            if !la_classes.is_empty() {
                let Some(cd) = sub.get(usize::from(la_cd_off)..) else {
                    return false;
                };
                la_classes.sort_unstable();
                if !mark_class_def(cd, bits, |c| la_classes.binary_search(&c).is_ok()) {
                    return false;
                }
            }
            true
        }
        3 => {
            let Ok(bt_count) = u16_at(sub, 2) else {
                return false;
            };
            let mut pos = 4 + usize::from(bt_count) * 2;
            let Ok(in_count) = u16_at(sub, pos) else {
                return false;
            };
            pos += 2;
            for k in 1..usize::from(in_count) {
                let Ok(cov_off) = u16_at(sub, pos + k * 2) else {
                    return false;
                };
                let Some(cov) = sub.get(usize::from(cov_off)..) else {
                    return false;
                };
                if !mark_coverage(cov, bits) {
                    return false;
                }
            }
            pos += usize::from(in_count) * 2;
            let Ok(la_count) = u16_at(sub, pos) else {
                return false;
            };
            pos += 2;
            for k in 0..usize::from(la_count) {
                let Ok(cov_off) = u16_at(sub, pos + k * 2) else {
                    return false;
                };
                let Some(cov) = sub.get(usize::from(cov_off)..) else {
                    return false;
                };
                if !mark_coverage(cov, bits) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Calls `f(inner_type, subtable)` for every subtable in a `GSUB`/`GPOS` lookup, unwrapping one
/// level of extension subtable (`ext_type`). Returns `false` on malformed or nested extensions.
fn for_each_subtable<'a>(
    lookup: &'a [u8],
    ext_type: u16,
    mut f: impl FnMut(u16, &'a [u8]) -> bool,
) -> bool {
    let (Ok(ltype), Ok(sub_count)) = (u16_at(lookup, 0), u16_at(lookup, 4)) else {
        return false;
    };
    for s in 0..usize::from(sub_count) {
        let Ok(off) = u16_at(lookup, 6 + s * 2) else {
            return false;
        };
        let Some(sub) = lookup.get(usize::from(off)..) else {
            return false;
        };
        if ltype == ext_type {
            let (Ok(fmt), Ok(inner_type), Ok(ext_off)) =
                (u16_at(sub, 0), u16_at(sub, 2), u32_at(sub, 4))
            else {
                return false;
            };
            if fmt != 1 || inner_type == ext_type {
                return false;
            }
            let Some(inner) = sub.get(ext_off as usize..) else {
                return false;
            };
            if !f(inner_type, inner) {
                return false;
            }
        } else if !f(ltype, sub) {
            return false;
        }
    }
    true
}

/// Builds the sound per-face bitset of glyphs that may be inspected as a second or lookahead glyph
/// by any `GPOS`, `GSUB`, or `kern` lookup. Returns `None` if the face has tables we decline to
/// analyse (`morx`, `kerx`, `GPOS` cursive positioning, non-zero class-0 PairPos, malformed data,
/// or work cap exceeded). O(lookup subtable entries).
fn build_tail_second(face: &Face) -> Option<Box<[u64]>> {
    let font = face.font();
    if font.table(Tag::new(b"morx")).is_some() || font.table(Tag::new(b"kerx")).is_some() {
        return None;
    }
    let mut bits = GlyphBits::new();
    // 1. Scan GPOS.
    if let Some(gpos) = font.table(Tag::new(b"GPOS")) {
        if crate::tables::layout::Table::parse(gpos).is_err() {
            return None;
        }
        let ll_off = usize::from(u16_at(gpos, 8).ok()?);
        let ll = gpos.get(ll_off..)?;
        let l_count = usize::from(u16_at(ll, 0).ok()?);
        for i in 0..l_count {
            let l_off = usize::from(u16_at(ll, 2 + i * 2).ok()?);
            let lookup = ll.get(l_off..)?;
            let ok = for_each_subtable(lookup, 9, |ltype, sub| match ltype {
                1 => true,
                2 => {
                    let Ok(fmt) = u16_at(sub, 0) else {
                        return false;
                    };
                    match fmt {
                        1 => {
                            let (Ok(vf1), Ok(vf2), Ok(ps_count)) =
                                (u16_at(sub, 4), u16_at(sub, 6), u16_at(sub, 8))
                            else {
                                return false;
                            };
                            let val_size = ((vf1 & 0xFF).count_ones() + (vf2 & 0xFF).count_ones())
                                as usize
                                * 2;
                            let rec_size = 2 + val_size;
                            for p in 0..usize::from(ps_count) {
                                let Ok(ps_off) = u16_at(sub, 10 + p * 2) else {
                                    return false;
                                };
                                let Some(ps) = sub.get(usize::from(ps_off)..) else {
                                    return false;
                                };
                                let Ok(pair_count) = u16_at(ps, 0) else {
                                    return false;
                                };
                                let end = match usize::from(pair_count)
                                    .checked_mul(rec_size)
                                    .and_then(|n| n.checked_add(2))
                                {
                                    Some(n) if n <= ps.len() => n,
                                    _ => return false,
                                };
                                let _ = end;
                                for r in 0..usize::from(pair_count) {
                                    let rec_at = 2 + r * rec_size;
                                    let Ok(sec) = u16_at(ps, rec_at) else {
                                        return false;
                                    };
                                    let val_slice = &ps[rec_at + 2..rec_at + rec_size];
                                    if val_slice.iter().any(|&b| b != 0) && !bits.mark(sec) {
                                        return false;
                                    }
                                }
                            }
                            true
                        }
                        2 => {
                            let (Ok(vf1), Ok(vf2), Ok(c2_off), Ok(n1), Ok(n2)) = (
                                u16_at(sub, 4),
                                u16_at(sub, 6),
                                u16_at(sub, 10),
                                u16_at(sub, 12),
                                u16_at(sub, 14),
                            ) else {
                                return false;
                            };
                            let val_size = ((vf1 & 0xFF).count_ones() + (vf2 & 0xFF).count_ones())
                                as usize
                                * 2;
                            let (n1, n2) = (usize::from(n1), usize::from(n2));
                            let matrix_len = match n1
                                .checked_mul(n2)
                                .and_then(|n| n.checked_mul(val_size))
                                .and_then(|n| n.checked_add(16))
                            {
                                Some(n) if n <= sub.len() => n,
                                _ => return false,
                            };
                            let matrix = &sub[16..matrix_len];
                            if n2 == 0 || val_size == 0 {
                                return true;
                            }
                            let mut nz_cols = vec![false; n2];
                            let row_stride = n2 * val_size;
                            for r in 0..n1 {
                                let row = &matrix[r * row_stride..(r + 1) * row_stride];
                                // Class 0 covers all unmapped glyphs; bail if it can be non-zero.
                                if row[..val_size].iter().any(|&b| b != 0) {
                                    return false;
                                }
                                for c in 1..n2 {
                                    if !nz_cols[c]
                                        && row[c * val_size..(c + 1) * val_size]
                                            .iter()
                                            .any(|&b| b != 0)
                                    {
                                        nz_cols[c] = true;
                                    }
                                }
                            }
                            let Some(cd2) = sub.get(usize::from(c2_off)..) else {
                                return false;
                            };
                            mark_class_def(cd2, &mut bits, |c| {
                                let ci = usize::from(c);
                                ci > 0 && ci < n2 && nz_cols[ci]
                            })
                        }
                        _ => false,
                    }
                }
                3 => false,
                4..=6 => {
                    let Ok(fmt) = u16_at(sub, 0) else {
                        return false;
                    };
                    if fmt != 1 {
                        return false;
                    }
                    let Ok(m_cov_off) = u16_at(sub, 2) else {
                        return false;
                    };
                    let Some(m_cov) = sub.get(usize::from(m_cov_off)..) else {
                        return false;
                    };
                    mark_coverage(m_cov, &mut bits)
                }
                7 => mark_context_subtable(sub, &mut bits),
                8 => mark_chained_context_subtable(sub, &mut bits),
                _ => false,
            });
            if !ok {
                return None;
            }
        }
    }
    // 2. Scan GSUB: mark ligature components and contextual input[1..]/lookahead glyphs.
    let mut gsub_has_ctx = false;
    let mut gsub_has_simple = false;
    if let Some(gsub) = font.table(Tag::new(b"GSUB")) {
        if crate::tables::layout::Table::parse(gsub).is_err() {
            return None;
        }
        let ll_off = usize::from(u16_at(gsub, 8).ok()?);
        let ll = gsub.get(ll_off..)?;
        let l_count = usize::from(u16_at(ll, 0).ok()?);
        for i in 0..l_count {
            let l_off = usize::from(u16_at(ll, 2 + i * 2).ok()?);
            let lookup = ll.get(l_off..)?;
            let ok = for_each_subtable(lookup, 7, |ltype, sub| match ltype {
                1..=3 => {
                    gsub_has_simple = true;
                    true
                }
                4 => {
                    gsub_has_ctx = true;
                    let Ok(ls_count) = u16_at(sub, 4) else {
                        return false;
                    };
                    for p in 0..usize::from(ls_count) {
                        let Ok(ls_off) = u16_at(sub, 6 + p * 2) else {
                            return false;
                        };
                        let Some(ls) = sub.get(usize::from(ls_off)..) else {
                            return false;
                        };
                        let Ok(lig_count) = u16_at(ls, 0) else {
                            return false;
                        };
                        for q in 0..usize::from(lig_count) {
                            let Ok(lig_off) = u16_at(ls, 2 + q * 2) else {
                                return false;
                            };
                            let Some(lig) = ls.get(usize::from(lig_off)..) else {
                                return false;
                            };
                            let Ok(comp_count) = u16_at(lig, 2) else {
                                return false;
                            };
                            for c in 1..usize::from(comp_count) {
                                let Ok(g) = u16_at(lig, 4 + (c - 1) * 2) else {
                                    return false;
                                };
                                if !bits.mark(g) {
                                    return false;
                                }
                            }
                        }
                    }
                    true
                }
                5 => {
                    gsub_has_ctx = true;
                    mark_context_subtable(sub, &mut bits)
                }
                6 => {
                    gsub_has_ctx = true;
                    mark_chained_context_subtable(sub, &mut bits)
                }
                // ReverseChainingContextSingleSubst looks ahead at the next glyph; handle conservatively.
                8 => false,
                _ => false,
            });
            if !ok {
                return None;
            }
        }
        // Close over GSUB type 1/2/3 outputs whose inputs are already marked, so a pre-GSUB
        // lookahead glyph substituted later into `single.glyph` cannot slip past the bitset.
        if gsub_has_ctx && gsub_has_simple {
            for _pass in 0..4 {
                let mut changed = false;
                for i in 0..l_count {
                    let l_off = usize::from(u16_at(ll, 2 + i * 2).ok()?);
                    let lookup = ll.get(l_off..)?;
                    let ok = for_each_subtable(lookup, 7, |ltype, sub| match ltype {
                        1 => {
                            let (Ok(fmt), Ok(cov_off)) = (u16_at(sub, 0), u16_at(sub, 2)) else {
                                return false;
                            };
                            let Some(cov) = sub.get(usize::from(cov_off)..) else {
                                return false;
                            };
                            match fmt {
                                1 => {
                                    let Ok(delta) = u16_at(sub, 4) else {
                                        return false;
                                    };
                                    for_each_coverage(cov, |g| {
                                        if bits.has(g) {
                                            let out = g.wrapping_add(delta);
                                            if !bits.has(out) {
                                                changed = true;
                                                return bits.mark(out);
                                            }
                                        }
                                        true
                                    })
                                }
                                2 => {
                                    let Ok(count) = u16_at(sub, 4) else {
                                        return false;
                                    };
                                    let mut idx = 0usize;
                                    for_each_coverage(cov, |g| {
                                        if idx >= usize::from(count) {
                                            return false;
                                        }
                                        if bits.has(g) {
                                            let Ok(out) = u16_at(sub, 6 + idx * 2) else {
                                                return false;
                                            };
                                            if !bits.has(out) {
                                                changed = true;
                                                if !bits.mark(out) {
                                                    return false;
                                                }
                                            }
                                        }
                                        idx += 1;
                                        true
                                    })
                                }
                                _ => false,
                            }
                        }
                        2 => {
                            let (Ok(cov_off), Ok(seq_count)) = (u16_at(sub, 2), u16_at(sub, 4))
                            else {
                                return false;
                            };
                            let Some(cov) = sub.get(usize::from(cov_off)..) else {
                                return false;
                            };
                            let mut idx = 0usize;
                            for_each_coverage(cov, |g| {
                                if idx >= usize::from(seq_count) {
                                    return false;
                                }
                                if bits.has(g) {
                                    let Ok(seq_off) = u16_at(sub, 6 + idx * 2) else {
                                        return false;
                                    };
                                    let Some(seq) = sub.get(usize::from(seq_off)..) else {
                                        return false;
                                    };
                                    let Ok(sc) = u16_at(seq, 0) else {
                                        return false;
                                    };
                                    for k in 0..usize::from(sc) {
                                        let Ok(out) = u16_at(seq, 2 + k * 2) else {
                                            return false;
                                        };
                                        if !bits.has(out) {
                                            changed = true;
                                            if !bits.mark(out) {
                                                return false;
                                            }
                                        }
                                    }
                                }
                                idx += 1;
                                true
                            })
                        }
                        3 => {
                            let (Ok(cov_off), Ok(set_count)) = (u16_at(sub, 2), u16_at(sub, 4))
                            else {
                                return false;
                            };
                            let Some(cov) = sub.get(usize::from(cov_off)..) else {
                                return false;
                            };
                            let mut idx = 0usize;
                            for_each_coverage(cov, |g| {
                                if idx >= usize::from(set_count) {
                                    return false;
                                }
                                if bits.has(g) {
                                    let Ok(set_off) = u16_at(sub, 6 + idx * 2) else {
                                        return false;
                                    };
                                    let Some(set) = sub.get(usize::from(set_off)..) else {
                                        return false;
                                    };
                                    let Ok(ac) = u16_at(set, 0) else {
                                        return false;
                                    };
                                    for k in 0..usize::from(ac) {
                                        let Ok(out) = u16_at(set, 2 + k * 2) else {
                                            return false;
                                        };
                                        if !bits.has(out) {
                                            changed = true;
                                            if !bits.mark(out) {
                                                return false;
                                            }
                                        }
                                    }
                                }
                                idx += 1;
                                true
                            })
                        }
                        _ => true,
                    });
                    if !ok {
                        return None;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
    }
    // 3. Scan legacy `kern` table if present.
    if let Some(kern) = font.table(Tag::new(b"kern")) {
        let (Ok(ver), Ok(n_tables)) = (u16_at(kern, 0), u16_at(kern, 2)) else {
            return None;
        };
        if ver != 0 {
            return None;
        }
        let mut at = 4usize;
        for _ in 0..usize::from(n_tables) {
            let (Ok(len), Ok(cov)) = (u16_at(kern, at + 2), u16_at(kern, at + 4)) else {
                return None;
            };
            let len = usize::from(len);
            if len < 6 || at + len > kern.len() {
                return None;
            }
            let fmt = cov >> 8;
            if fmt != 0 {
                return None;
            }
            let body = &kern[at + 6..at + len];
            let Ok(n_pairs) = u16_at(body, 0) else {
                return None;
            };
            for p in 0..usize::from(n_pairs) {
                let p_at = 8 + p * 6;
                let (Ok(right), Ok(val)) = (u16_at(body, p_at + 2), u16_at(body, p_at + 4)) else {
                    return None;
                };
                if val != 0 && !bits.mark(right) {
                    return None;
                }
            }
            at += len;
        }
    }
    Some(bits.into_boxed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_saturates_extreme_advances() {
        let mut units = Units::default();
        let g1 = ShapedGlyph {
            glyph: 1,
            cluster: 0,
            x_advance: i32::MAX,
            y_advance: 0,
            x_offset: 0,
            y_offset: 0,
            unsafe_to_break: false,
        };
        let g2 = ShapedGlyph {
            glyph: 2,
            cluster: 1,
            x_advance: i32::MAX,
            y_advance: 0,
            x_offset: 0,
            y_offset: 0,
            unsafe_to_break: false,
        };
        let (_, adv, _) = units.keep(&[g1, g2], 0);
        assert_eq!(adv, i32::MAX);
    }

    #[test]
    fn singles_2way_grows_to_16k_and_keeps_kanji_low_collision() {
        let mut slots = vec![Single::default(); SINGLES_MIN].into_boxed_slice();
        let mut count = 0u16;
        // Insert 3.500 simulated Kanji code points (U+4E00..).
        let total = 3500u32;
        for i in 0..total {
            let entry = Single {
                ch: 0x4E00 + i,
                unit: i,
                glyph: (i + 1) as u16,
                advance: 1000,
                voice: 0,
                class: Class(0),
            };
            let mask = slots.len() - 1;
            let base = single_bucket(entry.ch, mask);
            let exists = slots[base].ch == entry.ch || slots[base | 1].ch == entry.ch;
            if !exists && usize::from(count) * 2 >= slots.len() && slots.len() < SINGLES_MAX {
                let new_len = (slots.len() * 2).min(SINGLES_MAX);
                let mut grown = vec![Single::default(); new_len].into_boxed_slice();
                let new_mask = new_len - 1;
                let mut kept = 0u16;
                for &old in slots.iter() {
                    if old.ch != 0 && Units::single_put_2way(&mut grown, new_mask, old) {
                        kept += 1;
                    }
                }
                if Units::single_put_2way(&mut grown, new_mask, entry) {
                    kept += 1;
                }
                slots = grown;
                count = kept;
            } else if Units::single_put_2way(&mut slots, mask, entry) {
                count += 1;
            }
        }
        let mask = slots.len() - 1;
        let hits = (0..total)
            .filter(|&i| lookup_single(&slots, mask, 0x4E00 + i).is_some_and(|s| s.unit == i))
            .count();
        assert_eq!(slots.len(), 8192);
        assert!(
            hits as f64 / total as f64 > 0.99,
            "expected <1% eviction on 3.500 Kanji, got {hits}/{total}"
        );
    }

    #[test]
    fn glyph_tail_safe_checks_bits_and_bounds() {
        let bits = [1u64 | (1u64 << 63), 1u64 << 5];
        assert!(!Units::glyph_tail_safe(&bits, 0));
        assert!(Units::glyph_tail_safe(&bits, 1));
        assert!(!Units::glyph_tail_safe(&bits, 63));
        assert!(!Units::glyph_tail_safe(&bits, 64 + 5));
        assert!(Units::glyph_tail_safe(&bits, 64 + 6));
        assert!(Units::glyph_tail_safe(&bits, 5000));
    }
}

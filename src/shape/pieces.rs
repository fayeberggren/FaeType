//! What a recipe's runs keep of text that they have shaped, so that the next
//! ones put its glyphs together without a lookup.
//!
//! A run falls into *pieces*: stretches of its text whose glyphs come out the
//! same whatever stands beside them, but for what a pair of glyphs adds to an
//! advance. A piece is one *letter*, a character with the form that its
//! neighbours give it, or the letters that a rule, a cluster or a syllable has
//! joined.
//!
//! The proof that this gives what the lookups would: take a run whose pieces are
//! all known, and also each with the one beside it, from runs in which no try
//! that began in one of the two looked past the other. Go through the tries of
//! the lookups in their order. If all before one have done to each piece what
//! they did when it was learnt, this one sees what it saw then, as it looks no
//! farther than the piece beside its own. So it does the same. A try that looks
//! farther, or that changes one piece for what stands in another, has joined
//! them when they were learnt.
//!
//! Two pieces needn't have stood side by side before. The tries that look across the
//! break between them see only the glyphs near it: a *side* of each piece, which is
//! what these were from entry to entry. Where two pieces with the same sides have
//! stood, and no try across the break looked past a side, these do as those did.
//!
//! For that a side has to show every try of its own piece that looks across, with all
//! that it sees of the piece. How far from the break these begin shows in any run that
//! has the piece, as up to its first look across nothing beside the piece decides what
//! a try does. So a side takes in as many glyphs as they saw in the first such run.
//! Where others see more, the two pieces have to be known themselves. An entry's try
//! sees the glyphs behind it as they were before the entry, and those before it as they
//! are after it. Which of them begin a try shows as well, as a side has for each glyph
//! that a try took or made with others which one of these it is. Such a try may leave
//! more glyphs than it took, or fewer, so a side takes in as many more.

use std::collections::HashSet;
use std::mem::{MaybeUninit, replace};
use std::ops::Range;
use std::str::Chars;

use self::lesson::{Learned, Part, learn_with_glyphs};
use super::ledger::{Ledger, Sets, make_room};
use super::read::before;
use super::run::{Asked, Learnt};
use super::script::indic::goes_on;
use super::script::joining::{Letters, joins};
use super::work::Work;
use super::{Direction, Feature, Recipe, Run, ShapedGlyph, Shaper};
use crate::lookup::Seed;
use crate::unicode::props::{self, JoiningType};

mod lesson;

/// How many characters around an unknown place are learnt from with it at first and
/// at most, if the pieces beside it don't do.
const NEAREST: usize = 8;
const FARTHEST: usize = 128;

/// The bytes of a lesson, about, and how many pieces are looked through for more of it
/// for each unknown one.
const LESSON: usize = 512;
const GAP: usize = 24;

/// The work of a lesson beside what its text costs, in sixteenths of a unit.
const ROUND: u64 = 400;

/// `u16` encoding in [`Pieces::fast_links`]:
/// - `0x0000..=0x7FFF`: `Link::Apart { flag: bit 14, sum: sign-extended 14-bit (-8192..=8191) }`.
/// - `0x8000..=0xFFFC`: `Link::Joined(v & 0x7FFF)`.
/// - [`FAST_SPILL`]: direct link whose sum or joined number does not fit in the `u16` slot.
/// - [`FAST_SIDE`]: `Apart { flag: false, sum: 0 }` derived from facing `SHUT` sides (`open = true`).
/// - [`FAST_UNKNOWN`]: neither direct nor shut-side link cached (check `link_of_sides`).
const FAST_SPILL: u16 = 0xFFFD;
const FAST_SIDE: u16 = 0xFFFE;
const FAST_UNKNOWN: u16 = 0xFFFF;

/// Encodes a direct `Link::value()` into a 16-bit [`Pieces::fast_links`] slot. O(1).
#[inline(always)]
fn pack_fast(value: u32) -> u16 {
    if (value >> 30) == 1 {
        let number = value as u16;
        if number <= 0x7FFC {
            0x8000 | number
        } else {
            FAST_SPILL
        }
    } else {
        let flag = (value >> 16) & 1 != 0;
        let sum = value as i16;
        if (-8192..=8191).contains(&sum) {
            (u16::from(flag) << 14) | ((sum as u16) & 0x3FFF)
        } else {
            FAST_SPILL
        }
    }
}

/// Decodes a `0x0000..=0x7FFF` [`Pieces::fast_links`] slot into `(flag, sum)`. O(1).
#[inline(always)]
fn unpack_fast_apart(v: u16) -> (bool, i16) {
    debug_assert!(v < 0x8000);
    let flag = (v & 0x4000) != 0;
    let sum = ((v as i16) << 2) >> 2;
    (flag, sum)
}

/// Resolves a non-`Apart` (`>= 0x8000`) `fast_links` slot. Kept inline because `Joined`
/// ligatures/conjuncts/ZWJ sequences are frequent in Devanagari, Thai, and Emoji. O(1).
#[inline(always)]
fn resolve_fast_slow(pieces: &Pieces, prev_raw: Number, b_raw: Number, v: u16) -> Option<Link> {
    match v {
        FAST_SIDE => Some(APART),
        FAST_UNKNOWN => pieces.link_of_sides(prev_raw, b_raw),
        FAST_SPILL => pieces.links.get(key(prev_raw, b_raw)).map(Link::read),
        v => Some(Link::Joined(v & 0x7FFF)),
    }
}

/// Resolves the link between pieces `prev_raw` and `b_raw` for read-only assembly, checking
/// `fast_links` via power-of-two shift when in bounds and `SHUT` before `links` otherwise. O(1).
#[inline(always)]
fn resolve_link_read(pieces: &Pieces, prev_raw: Number, b_raw: Number) -> Option<Link> {
    let shift = pieces.fast_shift;
    if shift != 0 {
        let dim = 1usize << shift;
        let prev = usize::from(prev_raw & !SHUT);
        let b = usize::from(b_raw & !SHUT);
        if (prev | b) < dim {
            let v = pieces.fast_links[(prev << shift) | b];
            if v < 0x8000 {
                let (flag, sum) = unpack_fast_apart(v);
                return Some(Link::Apart { flag, sum });
            }
            return resolve_fast_slow(pieces, prev_raw, b_raw, v);
        }
    }
    if prev_raw & b_raw & SHUT != 0 {
        return Some(APART);
    }
    pieces
        .links
        .get(key(prev_raw, b_raw))
        .map(Link::read)
        .or_else(|| pieces.link_of_sides(prev_raw, b_raw))
}

/// Owns `dest`'s buffer for the duration of a call so LLVM can keep `(ptr, len, cap)` in
/// registers without `&mut Vec` aliasing, and always restores it on drop.
struct TakeVec<'a, T> {
    dest: &'a mut Vec<T>,
    buf: std::mem::ManuallyDrop<Vec<T>>,
}

impl<'a, T> TakeVec<'a, T> {
    #[inline(always)]
    fn new(dest: &'a mut Vec<T>) -> Self {
        let mut buf = std::mem::take(dest);
        buf.clear();
        Self {
            dest,
            buf: std::mem::ManuallyDrop::new(buf),
        }
    }

    #[inline(always)]
    fn fail(&mut self) -> bool {
        self.buf.clear();
        false
    }
}

impl<T> Drop for TakeVec<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: `TakeVec::new` replaced `*self.dest` with `Vec::new()` (no heap allocation,
        // trivial drop) and holds the exclusive `&mut` borrow of `self.dest` until `Drop`.
        // `self.buf` is taken once here and never read again.
        unsafe {
            std::ptr::write(self.dest, std::mem::ManuallyDrop::take(&mut self.buf));
        }
    }
}

/// Ensures an empty `buf` has capacity for at least `need` elements without going through
/// `RawVec::grow_amortized` when `buf` is unallocated (`cap == 0`).
/// O(1) when already large enough or unallocated, O(need) when growing an existing buffer.
#[inline(always)]
fn reserve_empty<T>(buf: &mut Vec<T>, need: usize) {
    debug_assert!(buf.is_empty());
    if buf.capacity() < need {
        if buf.capacity() == 0 {
            *buf = Vec::with_capacity(need);
        } else {
            buf.reserve(need);
        }
    }
}

/// Fast read-only assembly of `asked` from already-known `pieces` into `out`, reusing `out`'s
/// allocation when capacity suffices. Clears `out` on entry and leaves it empty on miss.
/// Caller must ensure the recipe is piece-eligible, `run.direction == recipe.shaped`, and all
/// features are unranged. O(characters + glyphs).
pub(super) fn put_together_read_into(
    asked: &Asked,
    learning: &Work,
    pieces: &Pieces,
    out: &mut Vec<ShapedGlyph>,
) -> bool {
    out.clear();
    let run = asked.run;
    let text = &run.text[run.range.clone()];
    if text.is_empty()
        || !text.starts_with(begins_well)
        || (asked.recipe.part.shaper == Shaper::Indic && before(run).next().is_some_and(goes_on))
    {
        return false;
    }
    let dir = asked.recipe.shaped;
    let rtl = dir == Direction::RightToLeft;
    let down = dir.is_vertical();
    let ends = asked.recipe.kern && rtl;
    if pieces.fast_shift != 0 && !down && !has_forms(asked.recipe, run) {
        if rtl && text.len() <= 64 {
            match put_read_rtl_stack_into(text, pieces, ends, out) {
                FastReadInto::Done => return true,
                FastReadInto::Miss => return false,
                FastReadInto::Fallback => {}
            }
        } else if !rtl {
            return put_read_ltr_fast_into(text, pieces, out);
        }
    }
    let first = text.as_bytes()[0];
    let cap = estimate_glyphs(text.len(), first);
    let mut taken = TakeVec::new(out);
    reserve_empty(&mut taken.buf, cap);
    let mut walk = Walk::START;
    let mut doubt = None;
    let steps = Steps::new(asked, pieces, &walk, learning);
    if steps
        .put(down, &mut walk, &mut taken.buf, &mut doubt)
        .is_err()
        || taken.buf.first().is_some_and(|first| first.cluster != 0)
    {
        return taken.fail();
    }
    if rtl {
        taken.buf.reverse();
    }
    true
}

enum FastReadInto {
    Done,
    Fallback,
    Miss,
}

/// Estimates glyph count in O(1) from the first UTF-8 lead byte without scanning `text`.
/// Uses `len / 2 + 1` for non-ASCII so 2-byte scripts and 3-byte scripts with ASCII spaces
/// fit without reallocating.
#[inline(always)]
fn estimate_glyphs(len: usize, first: u8) -> usize {
    if first < 0x80 {
        len
    } else {
        (len / 2 + 1).max(4)
    }
}

/// Stack-buffered reverse-emit fast path for short RTL settled runs (`text.len() <= 64`).
/// Eliminates the dummy `EDGE` step, `text.is_ascii()` scan, `Ledger` hashes, `self.glyphs`
/// indirection for inline pieces, and the post-loop `glyphs.reverse()`. O(characters).
fn put_read_rtl_stack_into(
    text: &str,
    pieces: &Pieces,
    ends: bool,
    out: &mut Vec<ShapedGlyph>,
) -> FastReadInto {
    const CAP: usize = 32;
    let shift = pieces.fast_shift;
    let dim = 1usize << shift;
    let fast = &pieces.fast_links;
    let list = &pieces.list;
    let mut buf: [MaybeUninit<ShapedGlyph>; CAP] = [const { MaybeUninit::uninit() }; CAP];
    let mut cursor = CAP;
    let mut prev_raw = EDGE;
    let mut prev = usize::from(EDGE);
    let mut first_glyph = true;

    for (at, ch) in text.char_indices() {
        let b_raw = pieces.letters.get(u32::from(ch));
        let b = usize::from(b_raw & !SHUT);
        if b == 0 {
            return FastReadInto::Miss;
        }
        if (prev | b) >= dim {
            return FastReadInto::Fallback;
        }
        let v = fast[(prev << shift) | b];
        let (flag, sum) = if v < 0x8000 {
            unpack_fast_apart(v)
        } else {
            match resolve_fast_slow(pieces, prev_raw, b_raw, v) {
                Some(Link::Apart { flag, sum }) => (flag, sum),
                Some(Link::Joined(_)) => return FastReadInto::Fallback,
                None => return FastReadInto::Miss,
            }
        };
        let piece = list[b];
        if !piece.is_known() {
            return FastReadInto::Miss;
        }
        if !piece.is_inline() {
            return FastReadInto::Fallback;
        }
        if sum != 0 && !first_glyph {
            // SAFETY: `!first_glyph` guarantees `cursor < CAP`, so `buf[cursor]` was initialized.
            unsafe {
                let last = buf[cursor].assume_init_mut();
                last.x_advance = last.x_advance.wrapping_add(i32::from(sum));
            }
        }
        if cursor == 0 {
            return FastReadInto::Fallback;
        }
        cursor -= 1;
        buf[cursor].write(ShapedGlyph {
            glyph: piece.inline_glyph(),
            cluster: at as u32,
            x_advance: i32::from(piece.inline_advance()),
            y_advance: 0,
            x_offset: 0,
            y_offset: 0,
            unsafe_to_break: flag,
        });
        first_glyph = false;
        prev_raw = b_raw;
        prev = b;
    }

    // Always check `(prev, EDGE)` for `Link::Joined` at run end (e.g. `Row::note`, `shrink-last`,
    // USE `fina`); apply end kerning only when `ends` is true.
    match resolve_link_read(pieces, prev_raw, EDGE) {
        Some(Link::Joined(_)) => return FastReadInto::Fallback,
        None if ends => return FastReadInto::Miss,
        Some(Link::Apart { sum, .. }) if ends && sum != 0 && !first_glyph => {
            // SAFETY: `!first_glyph` guarantees `cursor < CAP`, so `buf[cursor]` was initialized.
            unsafe {
                let last = buf[cursor].assume_init_mut();
                last.x_advance = last.x_advance.wrapping_add(i32::from(sum));
            }
        }
        _ => {}
    }

    if !first_glyph {
        // SAFETY: `!first_glyph` guarantees `buf[CAP - 1]` (first logical glyph) was initialized.
        let first_cluster = unsafe { buf[CAP - 1].assume_init_ref().cluster };
        if first_cluster != 0 {
            return FastReadInto::Miss;
        }
    }
    let len = CAP - cursor;
    out.clear();
    reserve_empty(out, len);
    // SAFETY: `buf[cursor..CAP]` holds exactly `len` initialised `ShapedGlyph` values, `out` has
    // length 0 with reserved capacity for at least `len` elements, and the stack array `buf` does
    // not overlap `out`'s heap buffer.
    unsafe {
        std::ptr::copy_nonoverlapping(
            buf.as_ptr().add(cursor) as *const ShapedGlyph,
            out.as_mut_ptr(),
            len,
        );
        out.set_len(len);
    }
    FastReadInto::Done
}

/// Branch-minimal 1-piece delayed-emit fast path for LTR settled non-joining horizontal runs.
/// Straight-line `Apart` hits in `fast_links` take one shift + one 16-bit L1d load with zero
/// `Option`/`leads`/`EDGE` checks; `Joined`, out-of-bounds, and side links stay inline without
/// discarding `out`. Clears `out` on entry and on any miss return. O(characters + glyphs).
fn put_read_ltr_fast_into(text: &str, pieces: &Pieces, out: &mut Vec<ShapedGlyph>) -> bool {
    let mut taken = TakeVec::new(out);
    let shift = pieces.fast_shift;
    let dim = 1usize << shift;
    let fast = &pieces.fast_links;
    let list = &pieces.list;

    let mut chars = text.char_indices();
    let Some((mut cur_at, first_ch)) = chars.next() else {
        return true;
    };
    let mut cur_raw = pieces.letters.get(u32::from(first_ch));
    let mut cur = usize::from(cur_raw & !SHUT);
    if cur == 0 {
        return taken.fail();
    }
    let mut before_raw = EDGE;
    let mut cur_grown = false;
    let mut cur_entry: u16 = match resolve_link_read(pieces, EDGE, cur_raw) {
        Some(Link::Apart { flag, sum }) => pack_fast(Link::Apart { flag, sum }.value()),
        Some(Link::Joined(joined)) => {
            before_raw = 0;
            cur_raw = joined;
            cur = usize::from(joined & !SHUT);
            cur_grown = true;
            0
        }
        // `(EDGE, first_ch)` may be unknown until `first_ch` joins with following letters
        // (e.g., Devanagari conjuncts, Emoji ZWJ sequences).
        None => FAST_UNKNOWN,
    };
    let first = text.as_bytes()[0];
    reserve_empty(&mut taken.buf, estimate_glyphs(text.len(), first));

    for (at, ch) in chars {
        let b_raw = pieces.letters.get(u32::from(ch));
        let b = usize::from(b_raw & !SHUT);
        if b == 0 {
            return taken.fail();
        }
        // Hot straight-line path: un-grown `cur` and direct `Apart` hit in `fast_links`.
        let mut ahead = None;
        let mut resolved = false;
        if !cur_grown && (cur | b) < dim {
            let v = fast[(cur << shift) | b];
            if v < 0x8000 && cur_entry < 0x8000 {
                let piece = list[cur];
                if !piece.is_known() {
                    return taken.fail();
                }
                let (flag, sum) = unpack_fast_apart(cur_entry);
                if sum != 0
                    && let Some(last) = taken.buf.last_mut()
                {
                    last.x_advance = last.x_advance.wrapping_add(i32::from(sum));
                }
                emit_piece(pieces, piece, cur_at as u32, flag, false, &mut taken.buf);
                before_raw = cur_raw;
                cur_raw = b_raw;
                cur = b;
                cur_at = at;
                cur_entry = v;
                continue;
            }
            ahead = if v < 0x8000 {
                let (flag, sum) = unpack_fast_apart(v);
                Some(Link::Apart { flag, sum })
            } else {
                resolve_fast_slow(pieces, cur_raw, b_raw, v)
            };
            resolved = true;
        }
        // General path: `cur_grown`, out-of-bounds `(cur | b) >= dim`, `Joined`, `FAST_SIDE`,
        // `FAST_UNKNOWN`, or `FAST_SPILL` — handled inline without discarding `taken.buf`.
        if !resolved && (!cur_grown || list[cur].leads()) {
            ahead = resolve_link_read(pieces, cur_raw, b_raw);
        }
        if let Some(Link::Joined(joined)) = ahead {
            cur_raw = joined;
            cur = usize::from(joined & !SHUT);
            cur_grown = true;
            continue;
        }
        let piece = list[cur];
        if !piece.is_known() {
            return taken.fail();
        }
        let (flag, sum) = if cur_grown {
            if before_raw == 0 {
                (false, 0)
            } else {
                match pieces
                    .link_of_sides(before_raw, cur_raw)
                    .or_else(|| resolve_link_read(pieces, before_raw, cur_raw))
                {
                    Some(Link::Apart { flag, sum }) => (flag, sum),
                    _ => return taken.fail(),
                }
            }
        } else if cur_entry < 0x8000 {
            unpack_fast_apart(cur_entry)
        } else {
            // Includes `cur_entry == FAST_UNKNOWN` set when the previous piece was `cur_grown && !leads()`.
            match resolve_link_read(pieces, before_raw, cur_raw) {
                Some(Link::Apart { flag, sum }) => (flag, sum),
                _ => return taken.fail(),
            }
        };
        if sum != 0
            && let Some(last) = taken.buf.last_mut()
        {
            last.x_advance = last.x_advance.wrapping_add(i32::from(sum));
        }
        emit_piece(pieces, piece, cur_at as u32, flag, false, &mut taken.buf);
        before_raw = cur_raw;
        cur_raw = b_raw;
        cur = b;
        cur_at = at;
        cur_grown = false;
        cur_entry = match ahead {
            Some(Link::Apart { flag, sum }) => pack_fast(Link::Apart { flag, sum }.value()),
            None => FAST_UNKNOWN,
            Some(Link::Joined(_)) => unreachable!(),
        };
    }

    // End of run: check `(cur, EDGE)` for `Link::Joined`.
    if (!cur_grown || list[cur].leads())
        && let Some(Link::Joined(joined)) = resolve_link_read(pieces, cur_raw, EDGE)
    {
        cur_raw = joined;
        cur = usize::from(joined & !SHUT);
        cur_grown = true;
    }
    let piece = list[cur];
    if !piece.is_known() {
        return taken.fail();
    }
    let (flag, sum) = if cur_grown {
        if before_raw == 0 {
            (false, 0)
        } else {
            match pieces
                .link_of_sides(before_raw, cur_raw)
                .or_else(|| resolve_link_read(pieces, before_raw, cur_raw))
            {
                Some(Link::Apart { flag, sum }) => (flag, sum),
                _ => return taken.fail(),
            }
        }
    } else if cur_entry < 0x8000 {
        unpack_fast_apart(cur_entry)
    } else {
        match resolve_link_read(pieces, before_raw, cur_raw) {
            Some(Link::Apart { flag, sum }) => (flag, sum),
            _ => return taken.fail(),
        }
    };
    if sum != 0
        && let Some(last) = taken.buf.last_mut()
    {
        last.x_advance = last.x_advance.wrapping_add(i32::from(sum));
    }
    emit_piece(pieces, piece, cur_at as u32, flag, false, &mut taken.buf);

    if taken.buf.first().is_some_and(|first| first.cluster != 0) {
        return taken.fail();
    }
    true
}

/// Whether `recipe` itself permits piece assembly (independent of run text or features). O(choices).
pub(super) fn recipe_pieceable(
    checked: &super::Checked,
    instance: &crate::face::FaceInstance,
    recipe: &Recipe,
) -> bool {
    !recipe.morx
        && !(recipe.kern
            && checked
                .kern(&instance.face().font())
                .is_some_and(|k| k.across))
        && recipe
            .choices
            .iter()
            .all(|choice| choice.alternate.is_some())
}

/// Writes the glyphs of the run that is asked for into `out`, put together from the pieces of
/// text that are held and reusing `out`'s allocation when capacity suffices. Those that aren't
/// are learnt from lessons first, by the work that `learning` has. Clears `out` on entry and
/// leaves it empty when returning `false` (nothing held yet, or the run cannot use pieces).
/// O(characters + glyphs), and what the lessons cost.
pub(super) fn put_together_into(
    asked: &Asked,
    features: &[Feature],
    learning: &Work,
    learnt: &mut Learnt,
    out: &mut Vec<ShapedGlyph>,
) -> bool {
    let mut taken = TakeVec::new(out);
    let Some(pieces) = learnt.pieces.as_mut() else {
        return false;
    };
    if !falls_into_pieces(asked, features) {
        return false;
    }
    // The run that filled it went by its lookups.
    if pieces.is_full() {
        pieces.clear();
    }
    let run = asked.run;
    let text = &run.text[run.range.clone()];
    let first = text.as_bytes().first().copied().unwrap_or(0);
    reserve_empty(&mut taken.buf, estimate_glyphs(text.len(), first));
    let mut walk = Walk::START;
    // Where it stood at each unknown place so far and in front of the piece before it.
    let mut stops: Vec<Point> = Vec::new();
    // The last of these, the end of what has been learnt from, and how many characters
    // around the unknown ones have been with them.
    let (mut last, mut end, mut around, mut taught) = ((usize::MAX, false), 0, 0, false);
    loop {
        let Some(pieces) = learnt.pieces.as_ref() else {
            return taken.fail();
        };
        let mut doubt = None;
        let steps = Steps::new(asked, pieces, &walk, learning);
        let down = asked.recipe.shaped.is_vertical();
        let known = match steps.put(down, &mut walk, &mut taken.buf, &mut doubt) {
            Ok(()) => break,
            Err(Stop::Unknown { known }) => known,
            Err(Stop::Astray) => {
                let here = walk.at;
                while walk.at == here {
                    let point = stops.pop().unwrap_or(Point::START);
                    walk = point.walk;
                    taken.buf.truncate(point.glyphs);
                    if let (Some(own), Some(last)) = (taken.buf.last_mut(), point.last) {
                        *own = last;
                    }
                }
                // About a third of a unit for each character.
                learning.pass(5 * (here - walk.at) as u64);
                continue;
            }
        };
        stops.extend(doubt);
        stops.push(Point::of(&walk, &taken.buf));
        learning.pass(ROUND);
        // A lesson that showed nothing of the place had too little around it.
        let here = (walk.at, known);
        around = match around {
            _ if here == last && around >= FARTHEST => {
                return taken.fail();
            }
            _ if here == last => (2 * around).max(NEAREST),
            _ if walk.at >= end => 0,
            _ => around,
        };
        last = here;
        let gap = if around > 0 { 1 } else { GAP };
        let steps = Steps::new(asked, pieces, &walk, learning);
        let mut unknown = steps.unknown(text, &walk, gap);
        for part in &mut unknown {
            *part = widened(asked, part.clone(), around, learning);
        }
        let Some(last_part) = unknown.last() else {
            return taken.fail();
        };
        end = last_part.end;
        let want_whole = walk.at == 0
            && walk.before == EDGE
            && unknown.len() == 1
            && unknown[0].start == 0
            && unknown[0].end == text.len();
        taught = true;
        match learn_with_glyphs(asked, &unknown, learning, learnt, want_whole) {
            Learned::Failed => return taken.fail(),
            Learned::Partial => {}
            Learned::Whole(direct) => {
                learnt.quiet = 0;
                if taken.buf.capacity() >= direct.len() {
                    taken.buf.clear();
                    taken.buf.extend_from_slice(&direct);
                } else {
                    *taken.buf = direct;
                }
                return true;
            }
        }
    }
    // Once runs need no lessons, the box for lookups is no longer kept.
    if taught {
        learnt.quiet = 0;
    } else {
        learnt.quiet = learnt.quiet.saturating_add(1);
        if learnt.quiet >= 4 {
            if let Some(pieces) = learnt.pieces.as_deref_mut()
                && (pieces.fast_dirty
                    || pieces.fast_shift == 0
                    || (pieces.fast_shift < 6 && pieces.list.len() > (1usize << pieces.fast_shift)))
            {
                pieces.rebuild_fast_links();
            }
            learnt.held = None;
        }
    }
    // What takes out the run's first glyph hands its cluster on to the next one.
    if taken.buf.first().is_some_and(|first| first.cluster != 0) {
        return taken.fail();
    }
    if asked.recipe.shaped == Direction::RightToLeft {
        taken.buf.reverse();
    }
    true
}

#[cfg(test)]
pub(super) fn put_together(
    asked: &Asked,
    features: &[Feature],
    learning: &Work,
    learnt: &mut Learnt,
) -> Option<Vec<ShapedGlyph>> {
    let mut out = Vec::new();
    put_together_into(asked, features, learning, learnt, &mut out).then_some(out)
}

/// The `part` of the run's text with `around` more letters on both sides. The form of
/// a letter hangs on one on each side of it at least. O(characters added), by `work`.
fn widened(asked: &Asked, part: Range<usize>, around: usize, work: &Work) -> Range<usize> {
    let text = &asked.run.text[asked.run.range.clone()];
    let forms = has_forms(asked.recipe, asked.run);
    let around = around.max(forms.into());
    let is_letter = |&(_, character): &(usize, char)| {
        work.pass(1);
        !forms || props::get(character).joining_type != JoiningType::T
    };
    let before = text[..part.start].char_indices().rev().filter(is_letter);
    let mut behind = text[part.end..].char_indices().filter(is_letter);
    let start = before.take(around).last().map_or(part.start, |(at, _)| at);
    start
        ..behind
            .nth(around)
            .map_or(text.len(), |(at, _)| part.end + at)
}

/// Whether the glyphs of the run can be put together from pieces of its text. They
/// can't where something else decides. O(features).
fn falls_into_pieces(asked: &Asked, features: &[Feature]) -> bool {
    let (run, recipe) = (asked.run, asked.recipe);
    !recipe.morx
        && !(recipe.kern && kerns_across(asked))
        && run.direction == recipe.shaped
        && features.iter().all(|feature| feature.range.is_none())
        && (recipe.choices.iter()).all(|choice| choice.alternate.is_some())
        && run.text[run.range.clone()].starts_with(begins_well)
        && !(recipe.part.shaper == Shaper::Indic && before(run).next().is_some_and(goes_on))
}

/// Whether a run that begins with `first` goes on from nothing that isn't there. O(1).
fn begins_well(first: char) -> bool {
    let first = props::get(first);
    !(first.general_category.is_mark() || first.joining_type == JoiningType::T)
}

/// Whether the table `kern` can move glyphs up or down, which stay so until another
/// pair moves them back.
fn kerns_across(asked: &Asked) -> bool {
    let kerning = asked.checked.kern(&asked.instance.face().font());
    kerning.is_some_and(|kerning| kerning.across)
}

/// Whether the letters of `run` have forms.
fn has_forms(recipe: &Recipe, run: &Run) -> bool {
    matches!(recipe.part.shaper, Shaper::Arabic | Shaper::Universal) && joins(run.script)
}

/// The letters of a run, each with its first byte and its key.
enum Keys<'a> {
    /// Their keys are the characters.
    Plain(Chars<'a>, usize),
    Formed(Letters<'a>),
}

impl<'a> Keys<'a> {
    /// Those from the byte `at` on. O(characters before that that joining passes
    /// over), by `work`.
    fn new(asked: &Asked<'a>, at: usize, work: &Work) -> Keys<'a> {
        let run = asked.run;
        match has_forms(asked.recipe, run) {
            true => Keys::Formed(Letters::new(run, at, work)),
            false => Keys::Plain(run.text[run.range.start + at..run.range.end].chars(), at),
        }
    }
}

impl Iterator for Keys<'_> {
    type Item = (usize, u32);

    #[inline(always)]
    fn next(&mut self) -> Option<(usize, u32)> {
        match self {
            Keys::Plain(characters, behind) => {
                let (character, at) = (characters.next()?, *behind);
                *behind += character.len_utf8();
                Some((at, character.into()))
            }
            Keys::Formed(letters) => letters.next(),
        }
    }
}

/// The number of a piece. 0 is none.
type Number = u16;

/// Set in the number of a side if nothing looks across it, and in the number of a
/// letter if that holds for both: of two such side by side nothing has to be known.
const SHUT: Number = 1 << 15;

/// The end of a run, on both sides, is a piece without glyphs, and has a side of its
/// own.
const EDGE: Number = 1;

/// The glyphs of a piece at most, so that a run has no more for each character than
/// [`Work::allows`].
const MOST: usize = 400;

/// Two pieces side by side, as [`Pieces::links`] has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    /// They stay apart. The first one's last glyph has `sum` more advance, and a
    /// break between them is unsafe if `flag`.
    Apart { flag: bool, sum: i16 },
    /// They are the piece of this number, or its start.
    Joined(Number),
}

const APART: Link = Link::Apart {
    flag: false,
    sum: 0,
};

impl Link {
    fn read(value: u32) -> Link {
        match value >> 30 {
            1 => Link::Joined(value as u16),
            _ => Link::Apart {
                flag: value >> 16 & 1 != 0,
                sum: value as i16,
            },
        }
    }

    fn value(self) -> u32 {
        match self {
            Link::Apart { flag, sum } => u32::from(flag) << 16 | u32::from(sum as u16),
            Link::Joined(number) => 1 << 30 | u32::from(number),
        }
    }
}

/// Flags on a [`Piece`].
const KNOWN: u8 = 1;
const LEADS: u8 = 1 << 1;
const JOINS: u8 = 1 << 2;
/// Set when the piece has exactly one glyph with `cluster == 0` (no internal unsafe bit)
/// and zero x/y offsets, packed directly into `start` as `glyph | ((advance as u16) << 16)`.
const INLINE: u8 = 1 << 3;

#[derive(Clone, Copy, Debug, Default)]
struct Piece {
    /// Where its glyphs stand in [`Pieces::glyphs`], in the order of the text, or the
    /// packed single glyph when [`INLINE`] is set.
    start: u32,
    count: u16,
    /// Bits of [`KNOWN`], [`LEADS`], [`JOINS`] and [`INLINE`].
    flags: u8,
    /// The numbers of its first and its last side, or 0.
    sides: [Number; 2],
}

impl Piece {
    /// Whether it has been seen as a piece, and not only as the start of one.
    #[inline(always)]
    fn is_known(self) -> bool {
        self.flags & KNOWN != 0
    }

    /// Whether [`Pieces::links`] has it by its number with what stands behind it.
    #[inline(always)]
    fn leads(self) -> bool {
        self.flags & LEADS != 0
    }

    /// Whether its single glyph is stored inline in `start`.
    #[inline(always)]
    fn is_inline(self) -> bool {
        self.flags & INLINE != 0
    }

    #[inline(always)]
    fn inline_glyph(self) -> u16 {
        self.start as u16
    }

    #[inline(always)]
    fn inline_advance(self) -> i16 {
        (self.start >> 16) as i16
    }
}

/// Emits the glyphs of `piece` starting at byte offset `at`. O(glyphs in piece).
#[inline(always)]
fn emit_piece(
    pieces: &Pieces,
    piece: Piece,
    at: u32,
    flag: bool,
    down: bool,
    out: &mut Vec<ShapedGlyph>,
) {
    if piece.is_inline() {
        let advance = i32::from(piece.inline_advance());
        let (x_advance, y_advance) = match down {
            true => (0, advance),
            false => (advance, 0),
        };
        out.push(ShapedGlyph {
            glyph: piece.inline_glyph(),
            cluster: at,
            x_advance,
            y_advance,
            x_offset: 0,
            y_offset: 0,
            unsafe_to_break: flag,
        });
    } else {
        let glyphs = &pieces.glyphs[piece.start as usize..][..piece.count.into()];
        out.extend(glyphs.iter().map(|glyph| glyph.unpack(at, flag, down)));
    }
}

/// The number of each letter, by its key, in blocks of 16 keys.
#[derive(Debug)]
struct Numbers {
    /// First block index covered by the flat `near` window (`near[i]` holds block `near_base + i`).
    /// Always `0` when the first character is in `U+0000..=U+0FFF` (excluding formed scripts) so
    /// Latin/Hebrew/Devanagari/Thai share a single zero-based prefix, and aligned to `at & !0xFF`
    /// for higher ranges (Arabic formed, Japanese Kana+Kanji, Emoji).
    near_base: usize,
    /// Inline slot for space (`U+0020`, plain `0x20` or formed `0x207`), which appears across
    /// every script's prose even when outside the script's `near` window.
    space_key: u32,
    space: Number,
    /// Script-windowed flat array of up to [`NEAR_WINDOW`] blocks, grown lazily to `idx + 1`.
    /// Keys outside this window live in `far` stored as `at + 1` so block `0` is never rejected.
    near: Vec<u16>,
    far: Ledger,
    /// The first one is empty, and stands for those that aren't there.
    blocks: Vec<[Number; 16]>,
}

/// Maximum number of 16-key blocks kept in the flat `near` window (`2048 * 2 = 4 KiB` max).
/// Covers `0x8000` plain code points (all of Japanese Kana + Kanji when anchored at `0x300`,
/// all of Emoji when anchored at `0x1F00`) or 2.048 formed base characters.
const NEAR_WINDOW: usize = 2048;

/// Maps a block index `at` into a non-zero `Ledger` key for [`Numbers::far`].
/// `at` is at most `0x10_FFFF`, so `at + 1` is always in `1..=0x11_0000`. O(1).
#[inline(always)]
fn far_key(at: u32) -> u32 {
    at + 1
}

impl Numbers {
    fn new(seed: Seed) -> Numbers {
        Numbers {
            near_base: 0,
            space_key: u32::MAX,
            space: 0,
            near: Vec::new(),
            far: Ledger::new(seed),
            blocks: vec![[0; 16]],
        }
    }

    fn bytes(&self) -> usize {
        self.near.capacity() * size_of::<u16>()
            + self.far.bytes()
            + self.blocks.capacity() * size_of::<[Number; 16]>()
    }

    /// The number of the letter with the key `key`, 0 if it has none. O(1).
    #[inline(always)]
    fn get(&self, key: u32) -> Number {
        if key == self.space_key {
            return self.space;
        }
        let at = key as usize >> 4;
        let idx = at.wrapping_sub(self.near_base);
        let block = match self.near.get(idx) {
            Some(&block) => block.into(),
            None => self.far.get(far_key(key >> 4)).unwrap_or(0) as usize,
        };
        self.blocks[block][key as usize & 15]
    }

    /// Gives a letter its number. False if there is no room. O(1), but for the
    /// blocks before a new one.
    fn put(&mut self, key: u32, number: Number) -> bool {
        if key == self.space_key {
            self.space = number;
            return true;
        }
        if self.space_key == u32::MAX && (key == 0x20 || key == 0x207) {
            let at = key as usize >> 4;
            let in_near = !self.near.is_empty() && at.wrapping_sub(self.near_base) < NEAR_WINDOW;
            if !in_near {
                self.space_key = key;
                self.space = number;
                return true;
            }
        }
        let at = key as usize >> 4;
        let idx = at.wrapping_sub(self.near_base);
        let known = match self.near.get(idx) {
            Some(&block) => block.into(),
            None => self.far.get(far_key(at as u32)).unwrap_or(0) as usize,
        };
        let block = if known == 0 { self.blocks.len() } else { known };
        if known == 0 {
            if self.near.is_empty() {
                self.near_base = if at < 0x100 { 0 } else { at & !0xFF };
            }
            let idx = at.wrapping_sub(self.near_base);
            if idx < NEAR_WINDOW {
                if idx >= self.near.len() {
                    self.near.reserve_exact(idx + 1 - self.near.len());
                    self.near.resize(idx + 1, 0);
                }
                self.near[idx] = block as u16;
            } else if !self.far.put(far_key(at as u32), block as u32) {
                return false;
            }
            make_room(&mut self.blocks, 1);
            self.blocks.push([0; 16]);
        }
        self.blocks[block][key as usize & 15] = number;
        true
    }
}

#[derive(Debug)]
pub(super) struct Pieces {
    letters: Numbers,
    /// The [`Link`] of two pieces, by their numbers or by those of their sides.
    links: Ledger,
    /// L1d-resident 2D transition matrix of `(1 << fast_shift)²` `u16` slots
    /// (`16×16`, `32×32`, or `64×64`, at most 8 KiB).
    fast_links: Box<[u16]>,
    /// Log2 side dimension of `fast_links` (`4`, `5`, or `6`), or `0` when inactive.
    fast_shift: u8,
    /// True after any mutation that invalidates `fast_links` until rebuilt.
    fast_dirty: bool,
    /// What a lesson tells of each side, from the number behind [`EDGE`] on.
    sides: Sets,
    list: Vec<Piece>,
    /// Their clusters count from the piece's first byte.
    glyphs: Vec<Packed>,
    /// The bytes that it may hold.
    most: usize,
}

/// A glyph of a piece.
#[derive(Clone, Copy, Debug)]
struct Packed {
    glyph: u16,
    /// From the piece's first byte on, and [`UNSAFE`].
    cluster: u16,
    /// Along the line, as in [`ShapedGlyph`].
    advance: i16,
    offset: [i16; 2],
}

/// Set in a packed cluster if a break before it is unsafe. At the piece's start its
/// neighbour decides that.
const UNSAFE: u16 = 1 << 15;

impl Packed {
    /// `None` if a value is too large, or an advance stands across the line, as none
    /// in a sound font does.
    fn new(glyph: &ShapedGlyph, start: u32, down: bool) -> Option<Packed> {
        let cluster = u16::try_from(glyph.cluster - start).ok()?;
        let flag = if glyph.unsafe_to_break && cluster > 0 {
            UNSAFE
        } else {
            0
        };
        let (along, across) = match down {
            true => (glyph.y_advance, glyph.x_advance),
            false => (glyph.x_advance, glyph.y_advance),
        };
        let narrow = |value: i32| i16::try_from(value).ok();
        (cluster < UNSAFE && across == 0).then_some(Packed {
            glyph: glyph.glyph,
            cluster: cluster | flag,
            advance: narrow(along)?,
            offset: [narrow(glyph.x_offset)?, narrow(glyph.y_offset)?],
        })
    }

    /// The glyph in a run where its piece begins at `start`, with a `flag` if a
    /// break there is unsafe.
    #[inline(always)]
    fn unpack(&self, start: u32, flag: bool, down: bool) -> ShapedGlyph {
        let (x_advance, y_advance) = match down {
            true => (0, self.advance.into()),
            false => (self.advance.into(), 0),
        };
        ShapedGlyph {
            glyph: self.glyph,
            cluster: start + u32::from(self.cluster & !UNSAFE),
            x_advance,
            y_advance,
            x_offset: self.offset[0].into(),
            y_offset: self.offset[1].into(),
            unsafe_to_break: self.cluster >= UNSAFE || flag && self.cluster == 0,
        }
    }
}

/// How far a run is put together.
#[derive(Clone, Copy)]
struct Walk {
    /// The last piece whose glyphs are out, and its first byte.
    before: Number,
    before_at: usize,
    /// The first byte behind it.
    at: usize,
}

/// Why a walk stops before the end of its run.
#[derive(Debug)]
enum Stop {
    /// What stands behind it is unknown: the piece, or if that is `known` what it
    /// does to the one before it.
    Unknown { known: bool },
    /// Two pieces that are out already join by now.
    Astray,
}

/// The key of two pieces side by side, or of two sides, never 0.
fn key(first: Number, second: Number) -> u32 {
    u32::from(first & !SHUT) << 16 | u32::from(second & !SHUT)
}

/// Set in the key of two sides.
const SIDES: u32 = 1 << 31;

/// Where a walk can be taken up again.
#[derive(Clone, Copy)]
struct Point {
    walk: Walk,
    /// How many glyphs are out, and the last one of them.
    glyphs: usize,
    last: Option<ShapedGlyph>,
}

impl Point {
    const START: Point = Point {
        walk: Walk::START,
        glyphs: 0,
        last: None,
    };

    fn of(walk: &Walk, glyphs: &[ShapedGlyph]) -> Point {
        Point {
            walk: *walk,
            glyphs: glyphs.len(),
            last: glyphs.last().copied(),
        }
    }
}

impl Walk {
    const START: Walk = Walk {
        before: EDGE,
        before_at: 0,
        at: 0,
    };
}

impl Pieces {
    /// None yet, for `most` bytes.
    pub fn new(most: usize) -> Pieces {
        let seed = Seed::new();
        let edge = Piece {
            flags: KNOWN,
            sides: [EDGE | SHUT; 2],
            ..Piece::default()
        };
        Pieces {
            letters: Numbers::new(seed),
            links: Ledger::with_first(seed, 64),
            fast_links: Box::new([]),
            fast_shift: 0,
            fast_dirty: false,
            sides: Sets::new(seed),
            list: vec![Piece::default(), edge],
            glyphs: Vec::new(),
            most,
        }
    }

    pub fn bytes(&self) -> usize {
        self.letters.bytes()
            + self.links.bytes()
            + self.fast_links.len() * size_of::<u16>()
            + self.sides.bytes()
            + self.list.capacity() * size_of::<Piece>()
            + self.glyphs.capacity() * size_of::<Packed>()
    }

    /// Marks the 2D `fast_links` matrix inactive after any mutation to `links` or `sides`. O(1).
    #[inline(always)]
    fn invalidate_fast(&mut self) {
        self.fast_shift = 0;
        self.fast_dirty = true;
    }

    /// Writes a direct link into `fast_links` in O(1) when active and in bounds.
    #[inline(always)]
    fn fast_set_direct(&mut self, first: Number, second: Number, value: u32) {
        let shift = self.fast_shift;
        if shift == 0 {
            return;
        }
        let dim = 1usize << shift;
        let a = usize::from(first & !SHUT);
        let b = usize::from(second & !SHUT);
        if (a | b) < dim {
            self.fast_links[(a << shift) | b] = pack_fast(value);
        }
    }

    /// Populates the L1d-resident 2D `fast_links` matrix (`dim × dim` `u16` slots, `dim` in
    /// `{16, 32, 64}`). Populates shut-pair links (pure bit checks, zero hashes) and scatters
    /// direct links from `self.links` so rebuilds stay O(n² bit checks + |links|).
    /// Side-keyed links remain [`FAST_UNKNOWN`] and fall through to `link_of_sides`.
    pub(super) fn rebuild_fast_links(&mut self) {
        let n = self.list.len().min(64);
        if n <= 2 {
            return;
        }
        let shift: u8 = if n <= 16 {
            4
        } else if n <= 32 {
            5
        } else {
            6
        };
        let dim = 1usize << shift;
        let slots = dim * dim;
        if self.fast_links.len() != slots {
            let needed =
                (slots * size_of::<u16>()).saturating_sub(self.fast_links.len() * size_of::<u16>());
            if self.bytes().saturating_add(needed) > self.most {
                return;
            }
            self.fast_links = vec![FAST_UNKNOWN; slots].into_boxed_slice();
        } else {
            self.fast_links.fill(FAST_UNKNOWN);
        }
        // Pass 1: shut-pair links (zero hashing).
        for a in 1..n {
            let s0 = self.list[a].sides[1];
            if s0 & SHUT == 0 {
                continue;
            }
            let a_shut_both = self.list[a].sides[0] & SHUT != 0;
            let row = a << shift;
            for b in 1..n {
                let b_s0 = self.list[b].sides[0];
                if b_s0 & SHUT != 0 {
                    let both_shut = a_shut_both && self.list[b].sides[1] & SHUT != 0;
                    self.fast_links[row | b] = if both_shut { 0 } else { FAST_SIDE };
                }
            }
        }
        // Pass 2: scatter direct links so they always take precedence over shut links.
        for (k, value) in self.links.iter() {
            if k & SIDES == 0 {
                let a = (k >> 16) as usize;
                let b = (k as u16) as usize;
                if (a | b) < dim {
                    self.fast_links[(a << shift) | b] = pack_fast(value);
                }
            }
        }
        self.fast_shift = shift;
        self.fast_dirty = false;
    }

    /// Raw entry from `fast_links` when active and in range, else `None`. O(1).
    #[inline(always)]
    fn fast_get(&self, first: Number, second: Number) -> Option<u16> {
        let shift = self.fast_shift;
        if shift == 0 {
            return None;
        }
        let dim = 1usize << shift;
        let a = usize::from(first & !SHUT);
        let b = usize::from(second & !SHUT);
        if (a | b) < dim {
            self.fast_links.get((a << shift) | b).copied()
        } else {
            None
        }
    }

    /// What is known of these two pieces themselves directly from `links`, bypassing `fast_links`. O(1).
    #[inline(always)]
    fn link_ledger(&self, first: Number, second: Number) -> Option<Link> {
        if first & second & SHUT != 0 {
            return Some(APART);
        }
        self.links.get(key(first, second)).map(Link::read)
    }

    /// What is known of these two pieces themselves. O(1).
    #[inline(always)]
    fn link(&self, first: Number, second: Number) -> Option<Link> {
        if first & second & SHUT != 0 {
            return Some(APART);
        }
        if let Some(v) = self.fast_get(first, second) {
            if v < 0x8000 {
                let (flag, sum) = unpack_fast_apart(v);
                return Some(Link::Apart { flag, sum });
            }
            return match v {
                FAST_UNKNOWN | FAST_SIDE => None,
                FAST_SPILL => self.links.get(key(first, second)).map(Link::read),
                v => Some(Link::Joined(v & 0x7FFF)),
            };
        }
        self.links.get(key(first, second)).map(Link::read)
    }

    /// What is known of two pieces by their sides. O(1).
    fn link_of_sides(&self, first: Number, second: Number) -> Option<Link> {
        let sides = |number: Number| self.list[usize::from(number & !SHUT)].sides;
        let (first, second) = (sides(first)[1], sides(second)[0]);
        if first & second & SHUT != 0 {
            return Some(APART);
        }
        let known = first & !SHUT != 0 && second & !SHUT != 0;
        let link = known.then(|| self.links.get(SIDES | key(first, second)));
        link.flatten().map(Link::read)
    }

    /// A new piece, of which nothing is known yet.
    fn new_piece(&mut self) -> Option<Number> {
        let number = Number::try_from(self.list.len()).ok()?;
        if number & SHUT != 0 || self.is_full() {
            return None;
        }
        make_room(&mut self.list, 1);
        self.list.push(Piece::default());
        Some(number)
    }

    /// Whether nothing is kept yet.
    fn is_empty(&self) -> bool {
        self.list.len() == 1 + usize::from(EDGE)
    }

    /// Whether no more may be kept.
    pub(super) fn is_full(&self) -> bool {
        self.bytes() >= self.most || self.list.len() >= usize::from(SHUT)
    }

    /// Forgets everything.
    fn clear(&mut self) {
        *self = Pieces::new(self.most);
    }

    /// The number of the letter with the key `key`.
    fn letter(&mut self, key: u32) -> Option<Number> {
        match self.letters.get(key) {
            0 => {
                let number = self.new_piece()?;
                self.letters.put(key, number).then_some(number)
            }
            number => Some(number),
        }
    }

    /// The number of the piece that `first` and the letter `second` behind it are, or
    /// begin, or 0 if they aren't known to join. O(1).
    fn known_to_join(&self, first: Number, second: Number) -> Number {
        match self.links.get(key(first, second)).map(Link::read) {
            Some(Link::Joined(number)) => number,
            _ => 0,
        }
    }

    /// As [`Pieces::known_to_join`], but they do by now. `letter` is the key of `first`
    /// if it is a single letter, so its [`SHUT`] bit is cleared if set. `None` if there
    /// is no room. O(1).
    fn joined(&mut self, first: Number, letter: Option<u32>, second: Number) -> Option<Number> {
        let known = self.known_to_join(first, second);
        let number = match known {
            0 => {
                let number = self.new_piece()?;
                let link = Link::Joined(number).value();
                if !self.links.put(key(first, second), link) {
                    return None;
                }
                self.fast_set_direct(first, second, link);
                number
            }
            known => known,
        };
        let cleared_shut = {
            let piece = &mut self.list[usize::from(first & !SHUT)];
            let had_shut = piece.sides[1] & SHUT != 0;
            piece.flags |= LEADS | JOINS;
            piece.sides[1] &= !SHUT;
            had_shut
        };
        if cleared_shut
            && self.fast_shift != 0
            && usize::from(first & !SHUT) < (1usize << self.fast_shift)
        {
            self.invalidate_fast();
        }
        if first & SHUT != 0
            && let Some(letter) = letter
        {
            self.letters.put(letter, first & !SHUT);
        }
        Some(number)
    }

    /// Gives the piece `number` the side `at`, first or last, that `side` tells, unless
    /// it has one. Nothing ever looks across the break from there if it is `shut`.
    /// O(side).
    fn tell(
        &mut self,
        number: Number,
        at: usize,
        shut: bool,
        side: Option<impl FnOnce(&mut Vec<u8>, &mut Vec<u32>) -> bool>,
        side_bytes: &mut Vec<u8>,
        side_words: &mut Vec<u32>,
    ) {
        let piece = &mut self.list[usize::from(number & !SHUT)];
        if piece.sides[at] & !SHUT != 0 {
            return;
        }
        if shut && (at == 0 || piece.flags & JOINS == 0) {
            piece.sides[at] = SHUT;
        }
        let told = side.is_some_and(|fill| fill(side_bytes, side_words));
        if told
            && !self.is_full()
            && let Some(side) = self.sides.keep(side_words)
            && side < SHUT - EDGE - 1
        {
            self.list[usize::from(number & !SHUT)].sides[at] |= side + EDGE + 1;
        }
    }

    /// How many glyphs of its piece the side `number` takes in. O(1).
    fn reach(&self, number: Number) -> u32 {
        match number.checked_sub(EDGE + 1) {
            Some(side) => self.sides.get(side)[0],
            None => u32::MAX,
        }
    }

    /// Keeps how two pieces stand side by side: by their sides if the tries across the
    /// break `saw` no more of them, or else by the pieces themselves. That is also how
    /// two `letters` are looked up, as most text is made of them. O(1).
    fn put_link(&mut self, pieces: [Number; 2], link: Link, letters: bool, saw: [u32; 2]) {
        let side = |place: usize| {
            let piece = usize::from(pieces[place] & !SHUT);
            self.list[piece].sides[1 - place]
        };
        let sides = [side(0), side(1)];
        if sides[0] & sides[1] & SHUT != 0 {
            return;
        }
        let shows = |place: usize| {
            let side = sides[place] & !SHUT;
            side != 0 && saw[place] <= self.reach(side)
        };
        let own = letters || !shows(0) || !shows(1);
        if own {
            self.list[usize::from(pieces[0] & !SHUT)].flags |= LEADS;
        }
        let value = link.value();
        let key = match own {
            true => key(pieces[0], pieces[1]),
            false => SIDES | key(sides[0], sides[1]),
        };
        if self.links.put(key, value) && own {
            self.fast_set_direct(pieces[0], pieces[1], value);
        }
    }

    /// Closes the letter `number`, whose key is `key`, if both its sides are shut. O(1).
    fn shut(&mut self, key: u32, number: Number) {
        let [first, last] = self.list[usize::from(number & !SHUT)].sides;
        if first & last & SHUT != 0 {
            self.letters.put(key, number | SHUT);
        }
    }

    /// Keeps the glyphs of the pieces that a run has fallen into: `glyphs` are
    /// those of the run in the order of the text. `None` if one can't be packed, or a
    /// piece has too many. O(glyphs).
    fn keep(&mut self, parts: &[Part], mut glyphs: &[ShapedGlyph], down: bool) -> Option<()> {
        for (at, part) in parts.iter().enumerate() {
            let end = parts.get(at + 1).map_or(u32::MAX, |next| next.start);
            let own = glyphs.iter().position(|glyph| glyph.cluster >= end);
            let own = glyphs.split_off(..own.unwrap_or(glyphs.len()))?;
            let number = usize::from(part.number & !SHUT);
            if self.list[number].is_known() || number == 0 {
                continue;
            }
            if own.len() > MOST || self.is_full() {
                return None;
            }
            if own.len() == 1 {
                let packed = Packed::new(&own[0], part.start, down)?;
                if packed.cluster == 0 && packed.offset == [0, 0] {
                    let piece = &mut self.list[number];
                    piece.start =
                        u32::from(packed.glyph) | (u32::from(packed.advance as u16) << 16);
                    piece.count = 1;
                    piece.flags |= KNOWN | INLINE;
                    continue;
                }
            }
            let piece = &mut self.list[number];
            piece.start = self.glyphs.len() as u32;
            piece.count = own.len() as u16;
            make_room(&mut self.glyphs, own.len());
            for glyph in own {
                self.glyphs.push(Packed::new(glyph, part.start, down)?);
            }
            piece.flags |= KNOWN;
        }
        Some(())
    }
}

/// The pieces that a run falls into, one after the other, as far as they are known.
struct Steps<'a> {
    pieces: &'a Pieces,
    letters: Keys<'a>,
    /// The bytes of the run.
    end: usize,
    /// The first byte of the next piece, its first letter, and what is known of that
    /// one and the piece before it.
    at: usize,
    own: Number,
    link: Option<Link>,
    /// The number of that piece, or 0 if there is none.
    before: Number,
    /// Whether the last piece can come out otherwise than beside others: from right to
    /// left a mark there begins a pair of the table `kern`.
    ends: bool,
}

/// A piece of a run.
struct Step {
    /// Its first byte, and the first one behind it.
    at: usize,
    end: usize,
    /// 0 if one of its letters is unknown.
    own: Number,
    piece: Piece,
    /// What is known of it and the piece before it.
    link: Option<Link>,
    /// Whether it may still turn out to go on.
    open: bool,
}

impl<'a> Steps<'a> {
    /// Those from `walk` on. As [`Keys::new`].
    fn new(asked: &Asked<'a>, pieces: &'a Pieces, walk: &Walk, work: &Work) -> Steps<'a> {
        let mut steps = Steps {
            pieces,
            letters: Keys::new(asked, walk.at, work),
            end: asked.run.range.len(),
            // The start of the run is a piece, or begins one.
            at: 0,
            own: EDGE,
            link: Some(APART),
            before: 0,
            ends: asked.recipe.kern && asked.recipe.shaped == Direction::RightToLeft,
        };
        if walk.before != EDGE {
            (steps.at, steps.own) = steps.letter();
            steps.link = pieces.link(walk.before, steps.own);
            steps.before = walk.before;
        }
        steps
    }

    /// The first byte and the number of the next letter, or of the end. O(1).
    #[inline(always)]
    fn letter(&mut self) -> (usize, Number) {
        match self.letters.next() {
            Some((at, key)) => (at, self.pieces.letters.get(key)),
            None => (self.end, EDGE),
        }
    }

    /// The next piece, which goes on as far as its letters are known to join.
    /// O(its letters).
    #[inline(always)]
    fn next_with<const FAST: bool>(&mut self) -> Step {
        let Steps {
            pieces,
            at,
            mut own,
            mut link,
            before,
            ..
        } = *self;
        let lookup = |a: Number, b: Number| match FAST {
            true => pieces.link(a, b),
            false => pieces.link_ledger(a, b),
        };
        let mut grown = false;
        let (behind, number, ahead) = loop {
            let (behind, number) = self.letter();
            // Most pieces of more letters are known by their sides alone.
            let leads = !grown || pieces.list[usize::from(own)].leads();
            let ahead = leads.then(|| lookup(own, number)).flatten();
            if let Some(Link::Joined(joined)) = ahead {
                (own, grown) = (joined, true);
                if behind < self.end {
                    continue;
                }
            }
            break (behind, number, ahead);
        };
        if grown && before != 0 {
            link = pieces.link_of_sides(before, own);
            link = link.or_else(|| lookup(before, own));
        }
        (self.at, self.own, self.link, self.before) = (behind, number, ahead, own);
        Step {
            at,
            end: behind,
            own,
            piece: pieces.list[usize::from(own & !SHUT)],
            link: link.or_else(|| pieces.link_of_sides(before, own)),
            open: ahead.is_none(),
        }
    }

    /// The next piece, using `fast_links` when active. O(its letters).
    #[inline(always)]
    fn next(&mut self) -> Step {
        self.next_with::<true>()
    }

    /// Puts the glyphs of the pieces behind `out`, in the order of the text, and takes
    /// `walk` along. The run may go `down` the page. `doubt` becomes the point in front
    /// of the last piece that may still turn out to go on. O(letters + glyphs).
    #[inline(always)]
    fn put(
        self,
        down: bool,
        walk: &mut Walk,
        out: &mut Vec<ShapedGlyph>,
        doubt: &mut Option<Point>,
    ) -> Result<(), Stop> {
        if self.pieces.fast_shift != 0 {
            self.put_with::<true>(down, walk, out, doubt)
        } else {
            self.put_with::<false>(down, walk, out, doubt)
        }
    }

    /// Inner loop of [`Steps::put`], specialised on whether `fast_links` is active.
    /// O(letters + glyphs).
    #[inline(always)]
    fn put_with<const FAST: bool>(
        mut self,
        down: bool,
        walk: &mut Walk,
        out: &mut Vec<ShapedGlyph>,
        doubt: &mut Option<Point>,
    ) -> Result<(), Stop> {
        if let Some(Link::Joined(_)) = self.link {
            return Err(Stop::Astray);
        }
        loop {
            let step = self.next_with::<FAST>();
            let known = step.piece.is_known();
            let Some(Link::Apart { flag, sum }) = step.link.filter(|_| known) else {
                return Err(Stop::Unknown { known });
            };
            if step.open {
                *doubt = Some(Point::of(walk, out));
            }
            if sum != 0
                && let Some(last) = out.last_mut()
            {
                match down {
                    true => last.y_advance = last.y_advance.wrapping_sub(sum.into()),
                    false => last.x_advance = last.x_advance.wrapping_add(sum.into()),
                }
            }
            emit_piece(self.pieces, step.piece, step.at as u32, flag, down, out);
            *walk = Walk {
                before: step.own,
                before_at: step.at,
                at: step.end,
            };
            // Where the run's end counts, it comes behind the last piece, unless that one
            // has taken it in.
            let ended = !self.ends || matches!(self.link, Some(Link::Joined(_)));
            if step.end == self.end && (ended || step.at == self.end) {
                return Ok(());
            }
        }
    }

    /// The parts of the `text` from `walk` on that have something unknown, each with the
    /// pieces beside it, but for closed letters ([`SHUT`]) beside one of which nothing is
    /// known: about a [`LESSON`], or fewer if more than `gap` known ones for each stand
    /// between them. The same unknown pieces come once. O(letters).
    fn unknown(mut self, text: &str, walk: &Walk, gap: usize) -> Vec<Range<usize>> {
        if self.pieces.is_empty() {
            let mut ends = (0..=text.len().min(LESSON)).rev();
            let end = ends.find(|&end| text.is_char_boundary(end));
            return Vec::from_iter(end.map(|end| 0..end));
        }
        // The first byte of the piece before the one at work, its number, and whether it is
        // known.
        let (mut before, mut first, mut known) = (walk.before_at, walk.before, true);
        // How many bytes are unknown, and how many pieces may still be looked at.
        let (mut bytes, mut left) = (0, gap);
        // The last part without the known pieces beside what is unknown, if it has any
        // that is, and those of the others.
        let (mut own, mut others) = (walk.before_at..walk.at, HashSet::new());
        let mut parts = vec![own.clone()];
        loop {
            let step = self.next();
            left -= 1;
            let apart = matches!(step.link, Some(Link::Apart { .. }));
            let is_alone = |new: Number, beside: Number| new == 0 && beside & SHUT != 0;
            let enough = if known {
                apart
            } else {
                is_alone(first, step.own)
            };
            if !(step.piece.is_known() && enough) {
                let from = if is_alone(step.own, first) {
                    step.at
                } else {
                    before
                };
                match parts.last_mut() {
                    Some(last) if last.end >= from => last.end = step.end,
                    _ => {
                        parts.push(from..step.end);
                        own = if step.piece.is_known() {
                            before
                        } else {
                            step.at
                        }..step.end;
                    }
                }
                if !step.piece.is_known() {
                    own.end = step.end;
                }
                bytes += step.end - step.at;
                left += gap;
            } else if !own.is_empty() && !others.insert(&text[replace(&mut own, 0..0)]) {
                parts.pop();
            }
            if step.end == self.end || left == 0 || bytes > LESSON {
                return parts;
            }
            (before, first, known) = (step.at, step.own, step.piece.is_known());
        }
    }
}

#[cfg(test)]
mod fast_tests {
    use super::*;
    use crate::shape::{Direction, Run, shape, shape_holding};
    use crate::unicode::props::Script;
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;

    #[test]
    fn numbers_far_keeps_block_zero_and_formed_space_distinct_from_u0200() {
        let seed = Seed::fixed([1, 2]);
        let mut numbers = Numbers::new(seed);
        // Anchor `near_base` at `0x0600` (Arabic formed keys) so block `0` goes to `far`.
        assert!(numbers.put(0x0628u32 << 4, 10));
        assert_eq!(numbers.near_base, 0x0600);
        // Bug #2: `\t`, `\n`, `\r` live in block 0, which previously failed `Ledger::put(0, ..)`.
        assert!(numbers.put(u32::from('\t'), 11));
        assert!(numbers.put(u32::from('\n'), 12));
        assert!(numbers.put(u32::from('\r'), 13));
        assert_eq!(numbers.get(u32::from('\t')), 11);
        assert_eq!(numbers.get(u32::from('\n')), 12);
        assert_eq!(numbers.get(u32::from('\r')), 13);
        // Bug #3: formed space is `0x207` (`(0x20 << 4) | LetterForm::None`), never `0x200`.
        assert!(numbers.put(0x207, 14));
        assert!(numbers.put(0x200, 15));
        assert_eq!(numbers.get(0x207), 14);
        assert_eq!(numbers.get(0x200), 15);
        assert_eq!(numbers.space_key, 0x207);
        // Japanese Kana (`U+3042`) and Kanji (`U+9FA0`) both fit inside `near` (`NEAR_WINDOW = 2048`).
        let mut ja = Numbers::new(seed);
        assert!(ja.put(u32::from('\u{3042}'), 20));
        assert!(ja.put(u32::from('\u{9FA0}'), 21));
        assert_eq!(ja.get(u32::from('\u{3042}')), 20);
        assert_eq!(ja.get(u32::from('\u{9FA0}')), 21);
        assert_eq!(ja.far.bytes(), 0);
    }

    #[test]
    fn fast_links_u16_packing_round_trips_and_spills_safely() {
        for flag in [false, true] {
            for sum in [-8192i16, -1, 0, 1, 8191] {
                let raw = Link::Apart { flag, sum }.value();
                let packed = pack_fast(raw);
                assert!(packed < 0x8000);
                assert_eq!(unpack_fast_apart(packed), (flag, sum));
            }
            for sum in [-8193i16, i16::MIN, 8192, i16::MAX] {
                assert_eq!(pack_fast(Link::Apart { flag, sum }.value()), FAST_SPILL);
            }
        }
        assert_eq!(pack_fast(Link::Joined(2).value()), 0x8002);
        assert_eq!(pack_fast(Link::Joined(0x7FFC).value()), 0xFFFC);
        assert_eq!(pack_fast(Link::Joined(0x7FFD).value()), FAST_SPILL);
    }

    #[test]
    fn settled_fast_paths_check_end_of_run_edge_join() {
        // Bug #1 (LTR): `shrink-last.ttf` joins the final piece with `EDGE`.
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/shaping/engine/fonts/shrink-last.ttf");
        let data = fs::read(&path).unwrap();
        let face = Arc::new(crate::face::Face::parse(std::borrow::Cow::Owned(data), 0).unwrap());
        let inst = crate::face::FaceInstance::new(face, &[]);
        for text in ["abc", "ab", "a"] {
            let run = Run {
                text,
                range: 0..text.len(),
                script: Script::Latin,
                language: "",
                direction: Direction::LeftToRight,
                size: 16,
            };
            let expected = shape_holding(0, &inst, &run, &[]).glyphs;
            // Run enough times to settle (`quiet >= 4`) and exercise `put_read_ltr_fast`.
            for _ in 0..8 {
                assert_eq!(shape(&inst, &run, &[]).glyphs, expected, "LTR {text:?}");
            }
        }
        // Bug #1 (RTL, `!ends` and `ends`): construct a settled RTL `Pieces` with `(a, EDGE)` Joined.
        let mut pieces = Pieces::new(64 * 1024);
        let a = pieces.letter(u32::from('a')).unwrap();
        let a_end = pieces.joined(a, Some(u32::from('a')), EDGE).unwrap();
        pieces.list[usize::from(a)].flags |= KNOWN | INLINE;
        pieces.list[usize::from(a)].start = 1 | (500u32 << 16);
        pieces.list[usize::from(a)].count = 1;
        pieces.list[usize::from(a_end)].flags |= KNOWN | INLINE;
        pieces.list[usize::from(a_end)].start = 2 | (300u32 << 16);
        pieces.list[usize::from(a_end)].count = 1;
        pieces.put_link([EDGE, a], APART, true, [0, 0]);
        pieces.rebuild_fast_links();
        let mut out = Vec::new();
        for ends in [false, true] {
            assert!(
                matches!(
                    put_read_rtl_stack_into("a", &pieces, ends, &mut out),
                    FastReadInto::Fallback
                ),
                "expected Fallback when (a, EDGE) is Joined (ends={ends})"
            );
        }
    }
}

#[cfg(test)]
mod tests;

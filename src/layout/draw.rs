//! A line's glyphs, each in its place.

use super::marks::{Kind, Lay};
use super::rules::{clings, way};
use super::units::{self, START};
use super::walk::{Break, Going, Hard, Machine, Road, Then, Walk};
use crate::shape::{ShapedGlyph, is_default_ignorable};
use crate::unicode::bidi::{reorder, resets_at_line_end};
use crate::unicode::props::{Place, Script};

/// Sentinel stored in [`Drawn::y`] when `y` or `off` exceeds compact `i16` range.
pub(super) const WIDE_Y: i16 = i16::MIN;

/// Rare full-precision `(y, off)` overflow entry for a glyph at `idx` in a line's `Vec<Drawn>`.
#[derive(Clone, Copy, Debug)]
pub(super) struct WideYOff {
    pub idx: u32,
    pub y: i32,
    pub off: i32,
}

/// Optional side table holding rare out-of-`i16` `(y, off)` values sorted by glyph index.
pub(super) type WideTable = Option<Box<Vec<WideYOff>>>;

/// A glyph on its line (24 bytes, zero padding). Its place counts from the line's start edge: from
/// the left, or in a paragraph from right to left, below 0, from the right.
#[derive(Clone, Copy, Debug, Default)]
pub struct Drawn {
    /// In the walk's Q32.32 fixed-point units (`±2^31` px range).
    pub x: i64,
    /// The first byte of its cluster, counted from the line's.
    pub cluster: u32,
    /// In font units.
    pub advance: i32,
    pub glyph: u16,
    pub lay: u16,
    /// In font units, y up. [`WIDE_Y`] signals spillover into the line's [`WideTable`].
    pub y: i16,
    /// How far right of its cluster's start it stands, in font units.
    pub off: i16,
}

const _: () = assert!(std::mem::size_of::<Drawn>() == 24);

/// Reads full-precision `(y, off)` for `glyph` at `idx` in its line buffer. O(1) fast path,
/// O(log wide) on rare `i16` spillover.
#[inline(always)]
pub(super) fn y_off_of(glyph: &Drawn, idx: usize, wide: Option<&[WideYOff]>) -> (i32, i32) {
    if glyph.y != WIDE_Y {
        (i32::from(glyph.y), i32::from(glyph.off))
    } else {
        wide_lookup(wide, idx)
    }
}

/// Cold lookup of spillover `(y, off)` for glyph `idx`. O(log wide).
#[cold]
fn wide_lookup(wide: Option<&[WideYOff]>, idx: usize) -> (i32, i32) {
    let Some(entries) = wide else {
        return (i32::from(WIDE_Y), 0);
    };
    let key = idx as u32;
    entries
        .binary_search_by_key(&key, |entry| entry.idx)
        .map_or((i32::from(WIDE_Y), 0), |pos| {
            (entries[pos].y, entries[pos].off)
        })
}

/// Cold insert/update of a spillover `(y, off)` entry, keeping `wide` sorted by `idx`. O(1) on
/// strictly increasing `idx`, else O(wide).
#[cold]
fn wide_upsert(wide: &mut WideTable, idx: usize, y: i32, off: i32) {
    let entries = wide.get_or_insert_with(|| Box::new(Vec::new()));
    let key = idx as u32;
    if entries.last().is_none_or(|entry| entry.idx < key) {
        entries.push(WideYOff { idx: key, y, off });
        return;
    }
    match entries.binary_search_by_key(&key, |entry| entry.idx) {
        Ok(pos) => {
            entries[pos].y = y;
            entries[pos].off = off;
        }
        Err(pos) => entries.insert(pos, WideYOff { idx: key, y, off }),
    }
}

/// Packs a [`Drawn`], spilling `(y, off)` into `wide` if `y == WIDE_Y` or either overflows `i16`.
/// O(1) on normal glyphs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_drawn(
    x: i64,
    cluster: u32,
    glyph: u16,
    lay: u16,
    advance: i32,
    y: i32,
    off: i32,
    idx: usize,
    wide: &mut WideTable,
) -> Drawn {
    let in_range = ((y.wrapping_sub(i32::from(WIDE_Y) + 1) as u32) < 65_535)
        & ((off.wrapping_sub(i32::from(i16::MIN)) as u32) < 65_536);
    let (cy, coff) = if in_range {
        (y as i16, off as i16)
    } else {
        wide_upsert(wide, idx, y, off);
        (WIDE_Y, 0)
    };
    Drawn {
        x,
        cluster,
        advance,
        glyph,
        lay,
        y: cy,
        off: coff,
    }
}

/// Adds `delta` font units to `glyph`'s offset at `idx`, spilling to `wide` on `i16` overflow.
/// O(1) on normal glyphs.
#[inline(always)]
pub(super) fn add_off(glyph: &mut Drawn, wide: &mut WideTable, idx: usize, delta: i32) {
    if delta == 0 {
        return;
    }
    if glyph.y != WIDE_Y {
        let next = i32::from(glyph.off).saturating_add(delta);
        if let Ok(o16) = i16::try_from(next) {
            glyph.off = o16;
        } else {
            let old_y = i32::from(glyph.y);
            glyph.y = WIDE_Y;
            glyph.off = 0;
            wide_upsert(wide, idx, old_y, next);
        }
    } else {
        add_off_wide(wide, idx, delta);
    }
}

/// Cold update of a spillover glyph's offset. O(log wide).
#[cold]
fn add_off_wide(wide: &mut WideTable, idx: usize, delta: i32) {
    if let Some(entries) = wide.as_deref_mut()
        && let Ok(pos) = entries.binary_search_by_key(&(idx as u32), |entry| entry.idx)
    {
        entries[pos].off = entries[pos].off.saturating_add(delta);
    }
}

/// The part of a line from one mark to the next.
#[derive(Clone, Copy, Debug)]
pub(super) struct Part {
    /// Its glyphs, and its bytes in the line.
    pub first: usize,
    pub end: usize,
    pub at: u32,
    pub until: u32,
    /// Where it begins on the line in the order of the text, and how wide it is.
    pub x: i64,
    pub width: i64,
    pub level: u8,
    pub back: bool,
    pub lay: u16,
    pub script: Script,
    pub kind: Kind,
}

/// A line's glyphs with the runs that they are of, in the order of the text.
pub(super) struct Set {
    pub parts: Vec<Part>,
    /// Rare full-precision `(y, off)` entries for glyphs whose `y == WIDE_Y`.
    pub wide: WideTable,
    /// Where the line begins in the text, and the separators that end it on the line.
    pub(super) start: usize,
    pub until: u32,
    /// How far in its content begins, and where it ends.
    pub indent: i64,
    pub width: i64,
    /// Whether an ellipsis ends it.
    pub cut: bool,
    /// Whether every character before `until` is a standalone non-hidden 1-char grapheme cluster
    /// (so raw glyph clusters need no grapheme-boundary snapping).
    pub single_graphemes: bool,
    /// Whether every byte before `until` is printable ASCII (`0x20..=0x7E`).
    pub ascii_only: bool,
}

impl Machine {
    /// Puts the glyphs of `line` behind `out`. If `plainly`, runs from left to right in one style have no
    /// parts. Reuses [`Machine::parts_scratch`] so multi-run lines allocate one exact-size `Vec<Part>`.
    /// O(bytes of the line).
    pub(super) fn put(
        &mut self,
        road: &Road,
        line: &Break,
        plainly: bool,
        out: &mut Vec<Drawn>,
    ) -> Result<Set, Hard> {
        let mut parts = std::mem::take(&mut self.parts_scratch);
        parts.clear();
        let mut res = self.put_into(road, line, plainly, out, &mut parts);
        if let Ok(ref mut set) = res
            && !parts.is_empty()
        {
            let mut exact = Vec::with_capacity(parts.len());
            exact.extend_from_slice(&parts);
            set.parts = exact;
        }
        parts.clear();
        if parts.capacity() <= 256 {
            self.parts_scratch = parts;
        }
        res
    }

    /// Inner body of [`Machine::put`] writing parts into reusable `parts` scratch.
    /// O(bytes of the line).
    fn put_into(
        &mut self,
        road: &Road,
        line: &Break,
        plainly: bool,
        out: &mut Vec<Drawn>,
        parts: &mut Vec<Part>,
    ) -> Result<Set, Hard> {
        let (start, end) = (line.start as usize, line.end as usize);
        let mut walk = self.walk(road, start, line.state);
        let rest = road.rest.filter(|_| line.then == Then::Cut);
        let base = road.base(start);
        let plain = plainly
            && rest.is_none()
            && walk.leg.until >= end
            && road.level_of(&walk.leg) == base
            && road.lay(&walk.leg).back == (base % 2 == 1)
            && walk.leg.kind == Kind::Text;
        let (indent, mut part) = (walk.x, (out.len(), walk.x, 0));
        let mut script = walk.node.script;
        let mut single_graphemes = true;
        let mut ascii_only = true;
        let mut wide: WideTable = None;
        let span = end - start;
        let est = if span > 0 && road.text.as_bytes()[start] >= 0x80 {
            span / 2 + 4
        } else {
            span
        };
        out.reserve(est);
        let mut close = |walk: &Walk, script: Script, out: &[Drawn], within: bool| {
            let (at, lay) = ((walk.at - start) as u32, road.lay(&walk.leg));
            if within && at == part.2 {
                return;
            }
            let (first, x, from) = std::mem::replace(&mut part, (out.len(), walk.x, at));
            if !plain {
                let (width, level, kind) = (walk.x - x, road.level_of(&walk.leg), walk.leg.kind);
                parts.push(Part {
                    first,
                    end: out.len(),
                    at: from,
                    until: at,
                    x,
                    width,
                    level,
                    back: lay.back,
                    lay: walk.leg.lay,
                    script,
                    kind,
                });
            }
        };
        let mut until = loop {
            let hops = walk.at == walk.leg.until && walk.at < end;
            if !hops && walk.at < end {
                let until = walk.leg.until.min(end);
                if walk.node.way & way::MUTE == 0 && road.text.as_bytes()[walk.at] >= 0xE3 {
                    let run = self.run(road, &walk);
                    if run.whole.is_none()
                        && (run.last.is_some() || run.left <= START)
                        && let Some(singles) = self.units.singles(run.voice)
                    {
                        let lay_idx = walk.leg.lay;
                        let lay = road.lay(&walk.leg);
                        let (scale, back) = (lay.scale, lay.back);
                        let bytes = road.text.as_bytes();
                        let mask = singles.len() - 1;
                        let lookup = |pos: usize| -> Option<(units::Single, usize)> {
                            if pos >= until || bytes[pos] < 0xE3 {
                                return None;
                            }
                            let (code, next_at) = units::read_char(bytes, pos);
                            let s = units::lookup_single(singles, mask, code)?;
                            Some((s, next_at))
                        };
                        let mut tail_second = self.units.tail_second(run.voice);
                        let mut cur_run = run;
                        let mut prev_tail = run.last.is_some_and(|(_, last)| {
                            self.units.units[last as usize].tail != crate::shape::Tail::None
                        });
                        let mut stepped = false;
                        let mut cur = lookup(walk.at);
                        while let Some((single, next_at)) = cur {
                            let s_voice = single.voice & units::SINGLE_VOICE_MASK;
                            let is_common = single.voice & units::SINGLE_COMMON != 0;
                            let same_voice = s_voice == cur_run.voice;
                            if is_common && !same_voice {
                                break;
                            }
                            let [own, next_s] = if same_voice && prev_tail {
                                let Some((_, prev_unit)) = cur_run.last else {
                                    break;
                                };
                                if self
                                    .units
                                    .single_tail_safe(tail_second, prev_unit, single.glyph)
                                {
                                    [0, 0]
                                } else if let Some(sums) = self.units.sum(prev_unit, single.unit) {
                                    sums
                                } else {
                                    break;
                                }
                            } else {
                                [0, 0]
                            };
                            let next = lookup(next_at);
                            if next.is_none() && next_at < until {
                                let (ncode, _) = units::read_char(bytes, next_at);
                                let nch = char::from_u32(ncode).expect("utf-8");
                                if clings(Place::of(nch), nch) {
                                    break;
                                }
                            }
                            let own_script = if is_common {
                                self.units.script(cur_run.voice)
                            } else {
                                self.units.script(s_voice)
                            };
                            if script != own_script {
                                close(&walk, script, out, true);
                                script = own_script;
                            }
                            if !same_voice {
                                cur_run = Going {
                                    voice: s_voice,
                                    left: START,
                                    from: walk.at,
                                    x: walk.x,
                                    last: None,
                                    whole: None,
                                };
                                tail_second = self.units.tail_second(s_voice);
                            }
                            cur_run.last = Some((walk.at, single.unit));
                            prev_tail = single.voice & units::SINGLE_TAIL != 0;
                            stepped = true;
                            let adv = i32::from(single.advance);
                            let from_idx = out.len();
                            let start_x = walk.x + i64::from(own + next_s) * scale;
                            let next_x = start_x + i64::from(adv) * scale;
                            let x = if back { -next_x } else { start_x };
                            out.push(Drawn {
                                x,
                                cluster: (walk.at - start) as u32,
                                advance: adv,
                                glyph: single.glyph,
                                lay: lay_idx,
                                y: 0,
                                off: 0,
                            });
                            if (own, next_s) != (0, 0) && from_idx > 0 && from_idx < out.len() {
                                out[from_idx - 1].advance =
                                    out[from_idx - 1].advance.saturating_add(own);
                                if back {
                                    add_off(&mut out[from_idx - 1], &mut wide, from_idx - 1, own);
                                }
                                out[from_idx].advance =
                                    out[from_idx].advance.saturating_add(next_s);
                                if !back {
                                    add_off(&mut out[from_idx], &mut wide, from_idx, next_s);
                                }
                            }
                            walk.x = next_x;
                            walk.at = next_at;
                            cur = next;
                        }
                        if stepped {
                            ascii_only = false;
                            walk.run = Some(cur_run);
                            walk.node.script = script;
                            continue;
                        }
                    }
                }
                let piece = self.piece(road, &mut walk, Some(end), true)?;
                // A separator ends the line.
                if piece.end > walk.at {
                    match piece.unit {
                        Some(nr) => {
                            let flags = self.units.units[nr as usize].flags;
                            single_graphemes &= flags & units::UNIT_SINGLE_GRAPHEME != 0;
                            ascii_only &= flags & units::UNIT_ASCII != 0;
                        }
                        None => {
                            let is_ascii = road.text.as_bytes()[walk.at..piece.end]
                                .iter()
                                .all(|&b| (0x20..=0x7e).contains(&b));
                            single_graphemes &= is_ascii;
                            ascii_only &= is_ascii;
                        }
                    }
                    let own = walk.run.map_or(script, |run| self.units.script(run.voice));
                    if script != own {
                        close(&walk, script, out, true);
                        script = own;
                    }
                    let lay_idx = walk.leg.lay;
                    let lay = road.lay(&walk.leg);
                    let base = piece.base.wrapping_sub(start) as u32;
                    let [own, next] = piece.sums;
                    let from = out.len();
                    let x = walk.x + i64::from(own + next) * lay.scale;
                    walk.x = lay_out_units(
                        &self.units,
                        piece.glyphs.clone(),
                        x,
                        lay_idx,
                        lay,
                        base,
                        out,
                        &mut wide,
                    );
                    if (own, next) != (0, 0) && from > 0 && from < out.len() {
                        out[from - 1].advance = out[from - 1].advance.saturating_add(own);
                        if lay.back {
                            add_off(&mut out[from - 1], &mut wide, from - 1, own);
                        }
                        out[from].advance = out[from].advance.saturating_add(next);
                        // As much of it is within its cluster.
                        if !lay.back {
                            add_off(&mut out[from], &mut wide, from, next);
                        }
                    }
                    walk.node = self.behind(&piece);
                    self.step(&mut walk, &piece);
                    continue;
                }
            }
            let at = (walk.at - start) as u32;
            // A line that shows nothing has not come past its first mark.
            if at > 0 {
                walk.x += road.width(&walk.leg, walk.x);
            }
            if !(hops && road.marks[walk.leg.mark].within) {
                close(&walk, script, out, false);
            }
            if !hops {
                break at;
            }
            self.hop(road, &mut walk);
        };
        if let Some(rest) = rest {
            let level = road.base(start);
            let back = level % 2 == 1;
            let x = lay_out(
                rest.glyphs.iter().copied(),
                walk.x,
                road.lays[usize::from(rest.lay)].scale,
                back,
                rest.lay,
                until,
                out,
                &mut wide,
            );
            let end = (road.text.len() - start) as u32;
            parts.push(Part {
                first: part.0,
                end: out.len(),
                at: until,
                until: end,
                x: walk.x,
                width: x - walk.x,
                level,
                back,
                lay: rest.lay,
                script: Script::Common,
                kind: Kind::Text,
            });
            (walk.x, until) = (x, end);
        }
        Ok(Set {
            parts: Vec::new(),
            wide,
            start,
            until,
            indent,
            width: walk.x,
            cut: rest.is_some(),
            single_graphemes,
            ascii_only,
        })
    }
}

/// Places compact cached unit glyphs directly into `out` from `pen` on. O(glyphs).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lay_out_units(
    units: &units::Units,
    range: std::ops::Range<usize>,
    mut pen: i64,
    lay_idx: u16,
    lay: &Lay,
    base: u32,
    out: &mut Vec<Drawn>,
    wide: &mut WideTable,
) -> i64 {
    let (scale, back) = (lay.scale, lay.back);
    for &its in &units.glyphs[range] {
        let (glyph, cluster, x_advance, x_offset, y_offset) = units.unpack_glyph(its);
        let next = pen + i64::from(x_advance) * scale;
        let x = if back { -next } else { pen };
        let idx = out.len();
        out.push(pack_drawn(
            x + i64::from(x_offset) * scale,
            base.wrapping_add(cluster),
            glyph,
            lay_idx,
            x_advance,
            y_offset,
            x_offset,
            idx,
            wide,
        ));
        pen = next;
    }
    pen
}

/// Puts `glyphs`, in the order of the text, side by side from `pen` on behind `out`, and gives where
/// the last one ends. Their clusters are counted from `base` on. O(glyphs).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lay_out(
    glyphs: impl Iterator<Item = ShapedGlyph>,
    mut pen: i64,
    scale: i64,
    back: bool,
    lay: u16,
    base: u32,
    out: &mut Vec<Drawn>,
    wide: &mut WideTable,
) -> i64 {
    for glyph in glyphs {
        let next = pen + i64::from(glyph.x_advance) * scale;
        let x = if back { -next } else { pen };
        let idx = out.len();
        out.push(pack_drawn(
            x + i64::from(glyph.x_offset) * scale,
            base.wrapping_add(glyph.cluster),
            glyph.glyph,
            lay,
            glyph.x_advance,
            glyph.y_offset,
            glyph.x_offset,
            idx,
            wide,
        ));
        pen = next;
    }
    pen
}

impl Drawn {
    /// Where its cluster or the part of it begins on the left. O(1) fast path, O(log wide) on spill.
    #[inline(always)]
    pub(super) fn left_at(&self, road: &Road, idx: usize, wide: Option<&[WideYOff]>) -> i64 {
        let off = if self.y != WIDE_Y {
            i32::from(self.off)
        } else {
            wide_lookup(wide, idx).1
        };
        self.x - i64::from(off) * road.lays[usize::from(self.lay)].scale
    }
}

/// Where the white space at the end of `text` begins, with what no one sees in it. That alone
/// is none. O(its bytes).
fn white_from(text: &str) -> u32 {
    let mut from = text.len();
    for (at, its) in text.char_indices().rev() {
        if resets_at_line_end(Place::of(its).class().bidi()) {
            from = at;
        } else if !is_default_ignorable(its.into()) {
            break;
        }
    }
    super::walk::cluster_from(text, from) as u32
}

impl Part {
    /// Has its glyphs, which are white space, follow each other to the left if it is to go `back`,
    /// and else to the right. O(glyphs).
    fn turn(&mut self, road: &Road, back: bool, glyphs: &mut [Drawn], wide: Option<&[WideYOff]>) {
        if std::mem::replace(&mut self.back, back) == back {
            return;
        }
        let own = &mut glyphs[self.first..self.end];
        // Where each begins and the last one ends, in the order of the text.
        let mut edges: Vec<i64> = own
            .iter()
            .enumerate()
            .map(|(nr, glyph)| {
                let left = glyph.left_at(road, self.first + nr, wide);
                if back { left } else { -left }
            })
            .collect();
        if back {
            edges.push(self.x + self.width)
        } else {
            edges.insert(0, self.x)
        }
        for (nr, glyph) in own.iter_mut().enumerate() {
            let left = glyph.left_at(road, self.first + nr, wide);
            glyph.x += if back { -edges[nr + 1] } else { edges[nr] } - left;
        }
    }
}

impl Set {
    /// Gives the white space at the end and before each segment separator (and the separator
    /// itself) the level `base` of the paragraph (L1), and puts the parts in their order from
    /// left to right (L2). O(parts × resets + bytes of the line).
    pub fn order(&mut self, road: &Road, base: u8, glyphs: &mut [Drawn]) {
        let text = &road.text[self.start..][..self.until as usize];
        let wide = self.wide.as_deref().map(Vec::as_slice);
        let parts = &mut self.parts;
        if !parts
            .iter()
            .all(|part| part.level == base && part.back == (base % 2 == 1))
        {
            let mut resets: Vec<(u32, u32)> = Vec::new();
            let mut add = |from: u32, to: u32| {
                if from < to {
                    match resets.last_mut() {
                        Some(last) if from <= last.1 => last.1 = last.1.max(to),
                        _ => resets.push((from, to)),
                    }
                }
            };
            for (at, &byte) in text.as_bytes().iter().enumerate() {
                if matches!(byte, b'\t' | 0x0b | 0x1f) {
                    let from = white_from(&text[..at + 1]);
                    let to = super::walk::cluster_from(text, at + 1) as u32;
                    add(from, to);
                }
            }
            let tail = match parts.last() {
                Some(last) if self.cut => last.at,
                _ => white_from(text),
            };
            add(tail, self.until);
            for (from, to) in resets.into_iter().rev() {
                for nr in (0..parts.len()).rev() {
                    let last = &mut parts[nr];
                    if last.until <= from {
                        break;
                    }
                    if last.at >= to || last.level == base && last.back == (base % 2 == 1) {
                        continue;
                    }
                    if last.until > to {
                        let split = last.first
                            + glyphs[last.first..last.end]
                                .partition_point(|glyph| glyph.cluster < to);
                        if split == last.first && last.first < last.end {
                            let right = Part { at: to, ..*last };
                            (last.end, last.until, last.width) = (last.first, to, 0);
                            parts.insert(nr + 1, right);
                        } else if split > last.first && split < last.end {
                            let x = if last.back {
                                -glyphs[split - 1].left_at(road, split - 1, wide)
                            } else {
                                glyphs[split].left_at(road, split, wide)
                            };
                            let right = Part {
                                first: split,
                                at: to,
                                x,
                                width: last.x + last.width - x,
                                ..*last
                            };
                            (last.end, last.until, last.width) = (split, to, x - last.x);
                            parts.insert(nr + 1, right);
                        }
                    }
                    let last = &mut parts[nr];
                    if last.at >= from {
                        last.level = base;
                        last.turn(road, base % 2 == 1, glyphs, wide);
                        continue;
                    }
                    let split = last.first
                        + glyphs[last.first..last.end]
                            .partition_point(|glyph| glyph.cluster < from);
                    if split == last.end {
                        continue;
                    }
                    if split == last.first {
                        let mut right = Part {
                            at: from,
                            level: base,
                            ..*last
                        };
                        (last.end, last.until, last.width) = (last.first, from, 0);
                        right.turn(road, base % 2 == 1, glyphs, wide);
                        parts.insert(nr + 1, right);
                        continue;
                    }
                    // Where the glyph at the split begins, which from right to left is where the one
                    // before it ends.
                    let x = if last.back {
                        -glyphs[split - 1].left_at(road, split - 1, wide)
                    } else {
                        glyphs[split].left_at(road, split, wide)
                    };
                    let mut right = Part {
                        first: split,
                        at: from,
                        x,
                        width: last.x + last.width - x,
                        level: base,
                        ..*last
                    };
                    (last.end, last.until, last.width) = (split, from, x - last.x);
                    right.turn(road, base % 2 == 1, glyphs, wide);
                    parts.insert(nr + 1, right);
                }
            }
        }
        reorder(parts, |part| part.level);
    }

    /// Puts the glyphs `out` of a line and its `parts` where they stand visually. O(glyphs + parts),
    /// or O(parts) if all runs go from left to right.
    pub(super) fn arrange(&mut self, road: &Road, base: u8, out: &mut [Drawn]) {
        if base == 0 && self.parts.iter().all(|part| part.level == 0 && !part.back) {
            return;
        }
        self.order(road, base, out);
        let mut left = if base % 2 == 1 {
            -self.width
        } else {
            self.indent
        };
        for part in &mut self.parts {
            let more = if part.back {
                left + part.width + part.x
            } else {
                left - part.x
            };
            out[part.first..part.end]
                .iter_mut()
                .for_each(|glyph| glyph.x += more);
            part.x = left;
            left += part.width;
        }
    }
}

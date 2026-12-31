//! A line's glyphs, each in its place.

use super::marks::{Kind, Lay};
use super::rules::{clings, way};
use super::units::{self, START};
use super::walk::{Break, Going, Hard, Machine, Road, Then, Walk};
use crate::shape::{ShapedGlyph, is_default_ignorable};
use crate::unicode::bidi::{reorder, resets_at_line_end};
use crate::unicode::props::{Place, Script};

/// A glyph on its line. Its place counts from the line's start edge: from the left, or in a
/// paragraph from right to left, below 0, from the right.
#[derive(Clone, Copy, Debug, Default)]
pub struct Drawn {
    /// In the walk's units.
    pub x: i64,
    /// The first byte of its cluster, counted from the line's.
    pub cluster: u32,
    pub glyph: u16,
    pub lay: u16,
    /// In font units, y up.
    pub y: i32,
    /// How far right of its cluster's start it stands.
    pub off: i32,
    pub advance: i32,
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
    /// Where the line begins in the text, and the separators that end it on the line.
    start: usize,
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
        let res = self.put_into(road, line, plainly, out, &mut parts);
        let out_parts = if res.is_ok() && !parts.is_empty() {
            let mut exact = Vec::with_capacity(parts.len());
            exact.extend_from_slice(&parts);
            exact
        } else {
            Vec::new()
        };
        parts.clear();
        self.parts_scratch = parts;
        let (start, until, indent, width, cut, single_graphemes, ascii_only) = res?;
        Ok(Set {
            parts: out_parts,
            start,
            until,
            indent,
            width,
            cut,
            single_graphemes,
            ascii_only,
        })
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
    ) -> Result<(usize, u32, i64, i64, bool, bool, bool), Hard> {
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
                                if let Some(bits) = tail_second
                                    && self.units.units[prev_unit as usize].tail
                                        == crate::shape::Tail::Cluster
                                    && units::Units::glyph_tail_safe(bits, single.glyph)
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
                                glyph: single.glyph,
                                lay: lay_idx,
                                y: 0,
                                off: 0,
                                advance: adv,
                            });
                            if (own, next_s) != (0, 0)
                                && let Ok([last, first]) =
                                    out.get_disjoint_mut([from_idx.wrapping_sub(1), from_idx])
                            {
                                last.advance += own;
                                if back {
                                    last.off += own;
                                }
                                first.advance += next_s;
                                first.off += if back { 0 } else { next_s };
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
                    );
                    if (own, next) != (0, 0)
                        && let Ok([last, first]) =
                            out.get_disjoint_mut([from.wrapping_sub(1), from])
                    {
                        last.advance += own;
                        if lay.back {
                            last.off += own;
                        }
                        first.advance += next;
                        // As much of it is within its cluster.
                        first.off += if lay.back { 0 } else { next };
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
        Ok((
            start,
            until,
            indent,
            walk.x,
            rest.is_some(),
            single_graphemes,
            ascii_only,
        ))
    }
}

/// Places compact cached unit glyphs directly into `out` from `pen` on. O(glyphs).
#[inline(always)]
fn lay_out_units(
    units: &units::Units,
    range: std::ops::Range<usize>,
    mut pen: i64,
    lay_idx: u16,
    lay: &Lay,
    base: u32,
    out: &mut Vec<Drawn>,
) -> i64 {
    let (scale, back) = (lay.scale, lay.back);
    for &its in &units.glyphs[range] {
        let (glyph, cluster, x_advance, x_offset, y_offset) = units.unpack_glyph(its);
        let next = pen + i64::from(x_advance) * scale;
        let x = if back { -next } else { pen };
        out.push(Drawn {
            x: x + i64::from(x_offset) * scale,
            cluster: base.wrapping_add(cluster),
            glyph,
            lay: lay_idx,
            y: y_offset,
            off: x_offset,
            advance: x_advance,
        });
        pen = next;
    }
    pen
}

/// Puts `glyphs`, in the order of the text, side by side from `pen` on behind `out`, and gives where
/// the last one ends. Their clusters are counted from `base` on. O(glyphs).
#[inline(always)]
fn lay_out(
    glyphs: impl Iterator<Item = ShapedGlyph>,
    mut pen: i64,
    scale: i64,
    back: bool,
    lay: u16,
    base: u32,
    out: &mut Vec<Drawn>,
) -> i64 {
    for glyph in glyphs {
        let next = pen + i64::from(glyph.x_advance) * scale;
        let x = if back { -next } else { pen };
        out.push(Drawn {
            x: x + i64::from(glyph.x_offset) * scale,
            cluster: base.wrapping_add(glyph.cluster),
            glyph: glyph.glyph,
            lay,
            y: glyph.y_offset,
            off: glyph.x_offset,
            advance: glyph.x_advance,
        });
        pen = next;
    }
    pen
}

impl Drawn {
    /// Where its cluster or the part of it begins on the left.
    pub(super) fn left(&self, road: &Road) -> i64 {
        self.x - i64::from(self.off) * road.lays[usize::from(self.lay)].scale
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
    fn turn(&mut self, road: &Road, back: bool, glyphs: &mut [Drawn]) {
        if std::mem::replace(&mut self.back, back) == back {
            return;
        }
        let own = &mut glyphs[self.first..self.end];
        // Where each begins and the last one ends, in the order of the text.
        let mut edges: Vec<i64> = own
            .iter()
            .map(|glyph| {
                if back {
                    glyph.left(road)
                } else {
                    -glyph.left(road)
                }
            })
            .collect();
        if back {
            edges.push(self.x + self.width)
        } else {
            edges.insert(0, self.x)
        }
        for (nr, glyph) in own.iter_mut().enumerate() {
            glyph.x += if back { -edges[nr + 1] } else { edges[nr] } - glyph.left(road);
        }
    }
}

impl Set {
    /// Gives the white space at the end and before each segment separator (and the separator
    /// itself) the level `base` of the paragraph (L1), and puts the parts in their order from
    /// left to right (L2). O(parts × resets + bytes of the line).
    pub fn order(&mut self, road: &Road, base: u8, glyphs: &mut [Drawn]) {
        let text = &road.text[self.start..][..self.until as usize];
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
                                -glyphs[split - 1].left(road)
                            } else {
                                glyphs[split].left(road)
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
                        last.turn(road, base % 2 == 1, glyphs);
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
                        right.turn(road, base % 2 == 1, glyphs);
                        parts.insert(nr + 1, right);
                        continue;
                    }
                    // Where the glyph at the split begins, which from right to left is where the one
                    // before it ends.
                    let x = if last.back {
                        -glyphs[split - 1].left(road)
                    } else {
                        glyphs[split].left(road)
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
                    right.turn(road, base % 2 == 1, glyphs);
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

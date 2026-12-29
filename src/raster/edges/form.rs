//! Curves as pieces that are free of size and place: each says how far right an
//! edge lies at every height, or how high at every column. This is what is worth
//! keeping of an outline. Whatever is drawn is drawn from it, the first time as
//! any later one, so the bits are the same.

use super::at_level;
use super::lanes::{self, FROM_LANE, Floats, Ints, Lanes, ROT_RIGHT, VertFloats, Vertical};
use super::mixed::MOST;
use super::parts::ALL;
use super::pieces::{FAR, LONG};
use super::step::Number;
use super::trace::{Eight, Trace, room_for};
use crate::outline::Transform;
use crate::simd::Kernel;

/// How far a raw outline coordinate may lie from the origin before `Form::set`
/// defers to 64-bit far-curve cutting, keeping `f32` differences and chord
/// lengths finite without overflow.
pub(super) const MAX_RAW: f32 = 1e35;

/// How often a curve is halved. Each time takes the error to a sixteenth, so a
/// few are all; what would need more becomes its chord, halved on until it is no
/// longer than [`LONG`], which takes at most 14 times more within ±[`FAR`].
const ROUNDS: f32 = 12.0;

/// How many pixels an outline takes for which it isn't asked where its curves
/// may lie over one another.
const SMALL: f32 = 160.0;

/// How far a piece may lie from its curve, in pixels.
const TOLERANCE: f32 = 1.0 / 64.0;

/// The pieces of an outline at a scale.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Form {
    /// Eight pieces each: rows of `from`, `to`, `a`, `b`, `starts`, and `ends`, of
    /// their [notes](Notes), and of the numbers of their parts. A piece is a cubic
    /// from `from` up to `to` along its main axis, whose place across goes from `a`
    /// to `b`, and which goes across at `starts` and at `ends` there times its
    /// length.
    eights: Vec<Eight>,
    /// Whether the parts have numbers: two pieces may lie over one another only
    /// where theirs are more than one apart, and nothing lies over one with 0.
    pub numbered: bool,
    /// Least x and y and greatest x and y of what the curves pass.
    pub bounds: [f32; 4],
    /// The same of where pieces whose numbers are more than one apart may touch the
    /// same pixel, but for a pixel around it.
    pub crossing: [f32; 4],
}

/// What a whole number says of each of eight pieces: with `TURNED` the winding
/// right of it or above it is lower, with [`FLAT`] its main axis is x, and with
/// [`STRAIGHT`] its place across stays the same. Without `SOME` there is none.
#[derive(Clone, Copy)]
pub struct Notes<L: Lanes>(pub L::I);
const TURNED: i32 = 1;
pub const FLAT: i32 = 2;
pub const STRAIGHT: i32 = 4;
const SOME: i32 = 8;

/// A bit for each of eight pieces that is steep, and changes something; upright;
/// flat; and for level lines, which change nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Kinds {
    pub steep: u8,
    pub upright: u8,
    pub flat: u8,
    pub level: u8,
}

/// The curves that wait to become pieces: for each its `Cubic`, how often it was
/// halved, and the bits of its part's number. Stored as 32-byte aligned 8-lane
/// chunks in `columns` plus a `< 8` tail in `tail` so pushes and pops never
/// trigger partial-overlap store-to-load forwarding stalls. Past `FULL` waiting
/// curves, lanes leave one by one in LIFO order (at most 26 halvings deep).
#[repr(align(32))]
#[derive(Debug, Default)]
pub struct Halves {
    columns: [[[f32; 8]; FULL / 8 + 7]; 10],
    tail: [[f32; 8]; 10],
    pub(super) pack: [[[f32; 8]; 2]; 8],
}
const FULL: usize = 48;

/// `[ax, ay, ex, ey, px, py, qx, qy]`: a cubic from a to e, whose control points
/// are a + p and e − q.
type Cubic<F> = [F; 8];

/// How far `to` scales an outline at most along an axis, and what it does to it
/// but for that scale and its place: no number of it is farther from 0 than 1.
/// O(1).
pub fn scale_of(to: &Transform) -> (f32, [f32; 4]) {
    let ways = [to[0], to[1], to[2], to[3]];
    let scale = ways
        .into_iter()
        .fold(0.0, |scale, way| way.abs().max(scale));
    if scale > 0.0 && scale < f32::INFINITY {
        (scale, ways.map(|way| way / scale))
    } else {
        (1.0, [0.0; 4])
    }
}

impl<L: Lanes> Notes<L> {
    #[inline(always)]
    pub fn of(l: L, eight: &Eight) -> Self {
        Notes(l.load(&eight.0[6]).bits())
    }

    /// Every bit of those that there are. O(1).
    #[inline(always)]
    pub fn some(self) -> L::I {
        self.0.up::<28>().down::<31>()
    }

    /// Every bit of those whose main axis is x. O(1).
    #[inline(always)]
    pub fn flat(self) -> L::I {
        self.0.up::<30>().down::<31>()
    }

    /// One for each that has the winding right of it or above it lower. O(1).
    #[inline(always)]
    pub fn turned(self, l: L) -> L::I {
        self.0 & l.wholes(TURNED)
    }

    /// The kinds of those pieces that `some` has a bit for. O(1).
    #[inline(always)]
    pub fn kinds(self, some: u8) -> Kinds {
        let flat = self.0.up::<30>().signs() as u8;
        let straight = self.0.up::<29>().signs() as u8;
        Kinds {
            steep: some & !flat & !straight,
            upright: some & !flat & straight,
            flat: some & flat & !straight,
            level: some & flat & straight,
        }
    }

    /// Those of lines along an axis, which is x where every bit of `flat` is set; and
    /// `turned` has the lowest one where the winding right of them or above them is
    /// lower. O(1).
    #[inline(always)]
    pub fn line(l: L, flat: L::I, turned: L::I) -> Self {
        Notes(l.wholes(STRAIGHT) | (flat & l.wholes(FLAT)) | turned)
    }
}

/// Fills eights with pieces, or curves, that come some at a time, staged in an
/// aligned buffer. Uses cyclic lane rotation on levels with a single-instruction
/// 8-lane permute (AVX2) and linear two-chunk staging on 4-wide/scalar levels.
pub(super) struct Pack<'a> {
    rows: &'a mut [[[f32; 8]; 2]; 8],
    pub count: usize,
}

impl<'a> Pack<'a> {
    /// An empty pack backed by `rows`. O(1).
    #[inline(always)]
    pub fn new(rows: &'a mut [[[f32; 8]; 2]; 8]) -> Self {
        Pack { rows, count: 0 }
    }

    /// Adds those pieces of eight that `some` has a bit for to what waits, and once
    /// eight wait those to `eights`. O(1).
    #[inline(always)]
    pub fn add<L: Lanes>(&mut self, l: L, pieces: [L::F; 8], some: u32, eights: &mut Vec<Eight>) {
        self.add_cols::<L, true>(l, pieces, some, eights);
    }

    /// Like [`Pack::add`], skipping row 7 (`part`) when `NUMBERED` is false and
    /// writing zeros to that slot in emitted `Eight`s. O(1).
    #[inline(always)]
    pub(super) fn add_cols<L: Lanes, const NUMBERED: bool>(
        &mut self,
        l: L,
        pieces: [L::F; 8],
        some: u32,
        eights: &mut Vec<Eight>,
    ) {
        if some == 255 && self.count == 0 {
            room_for(eights, 1);
            eights.push(Eight([
                pieces[0].array(),
                pieces[1].array(),
                pieces[2].array(),
                pieces[3].array(),
                pieces[4].array(),
                pieces[5].array(),
                pieces[6].array(),
                if NUMBERED {
                    pieces[7].array()
                } else {
                    [0.0; 8]
                },
            ]));
            return;
        }
        let at = self.count;
        let cols = if NUMBERED { 8 } else { 7 };
        if !L::FAST_PERMUTE {
            let perm = l.perm(l.first(some));
            for (row, v) in self.rows[..cols].iter_mut().zip(pieces) {
                row.as_flattened_mut()[at..][..8].copy_from_slice(&l.pick_f(v, perm).array());
            }
            self.count = at + some.count_ones() as usize;
            if self.count >= 8 {
                room_for(eights, 1);
                eights.push(Eight(lanes::make(|k| {
                    if NUMBERED || k < 7 {
                        self.rows[k][0]
                    } else {
                        [0.0; 8]
                    }
                })));
                for row in self.rows[..cols].iter_mut() {
                    row[0] = row[1];
                }
                self.count -= 8;
            }
            return;
        }
        if at == 0 {
            let perm = l.perm(l.first(some));
            for k in 0..cols {
                self.rows[k][0] = l.pick_f(pieces[k], perm).array();
            }
            self.count = some.count_ones() as usize;
            return;
        }
        let rot = l.load_wholes(&ROT_RIGHT[at]);
        let perm = l.perm(l.first(some).pick(rot));
        let mask = l.same(l.load_wholes(&FROM_LANE[at]));
        let total = at + some.count_ones() as usize;
        if total >= 8 {
            room_for(eights, 1);
            let mut out = [[0.0f32; 8]; 8];
            for k in 0..cols {
                let shifted = l.pick_f(pieces[k], perm);
                let merged = l.load(&self.rows[k][0]).or(shifted, mask);
                out[k] = merged.array();
                self.rows[k][0] = shifted.array();
            }
            eights.push(Eight(out));
            self.count = total - 8;
        } else {
            for k in 0..cols {
                let shifted = l.pick_f(pieces[k], perm);
                self.rows[k][0] = l.load(&self.rows[k][0]).or(shifted, mask).array();
            }
            self.count = total;
        }
    }

    /// Adds what still waits, and pieces of nothing. O(1).
    #[inline(always)]
    fn rest<L: Lanes, const NUMBERED: bool>(self, l: L, eights: &mut Vec<Eight>) {
        if self.count > 0 {
            let some = l.same(l.lanes(255 >> (8 - self.count)));
            room_for(eights, 1);
            eights.push(Eight([
                (l.load(&self.rows[0][0]) & some).array(),
                (l.load(&self.rows[1][0]) & some).array(),
                (l.load(&self.rows[2][0]) & some).array(),
                (l.load(&self.rows[3][0]) & some).array(),
                (l.load(&self.rows[4][0]) & some).array(),
                (l.load(&self.rows[5][0]) & some).array(),
                (l.load(&self.rows[6][0]) & some).array(),
                if NUMBERED {
                    (l.load(&self.rows[7][0]) & some).array()
                } else {
                    [0.0; 8]
                },
            ]));
        }
    }

    /// Adds what still waits, padding remaining lanes with zero-length curves at
    /// the first curve's starting point. O(1).
    #[inline(always)]
    pub fn rest_at_start<L: Lanes>(self, l: L, eights: &mut Vec<Eight>) {
        if self.count > 0 {
            let some = l.same(l.lanes(255 >> (8 - self.count)));
            let sx = l.all(self.rows[0][0][0]);
            let sy = l.all(self.rows[1][0][0]);
            room_for(eights, 1);
            eights.push(Eight([
                sx.or(l.load(&self.rows[0][0]), some).array(),
                sy.or(l.load(&self.rows[1][0]), some).array(),
                sx.or(l.load(&self.rows[2][0]), some).array(),
                sy.or(l.load(&self.rows[3][0]), some).array(),
                sx.or(l.load(&self.rows[4][0]), some).array(),
                sy.or(l.load(&self.rows[5][0]), some).array(),
                sx.or(l.load(&self.rows[6][0]), some).array(),
                sy.or(l.load(&self.rows[7][0]), some).array(),
            ]));
        }
    }
}

impl Form {
    pub fn eights(&self) -> &[Eight] {
        &self.eights
    }

    /// Gives its memory to `trace`, and has no pieces then. O(1).
    pub fn give(&mut self, trace: &mut Trace) {
        self.eights.clear();
        std::mem::swap(&mut self.eights, &mut trace.eights);
    }

    /// Makes it that of `trace` as `to` transforms it, and tells whether it has all
    /// pieces: after `most` eights it takes no more, and one that reaches farther than
    /// `FAR` has none. The trace's curves are gone then, and it has the memory that
    /// the form had. O(c + p) for c curves and p pieces.
    pub fn make(&mut self, trace: &mut Trace, to: &Transform, most: usize) -> bool {
        let numbered = trace.numbered();
        self.numbered = numbered;
        if numbered {
            at_level!(Kernel::chosen(), l => self.set_inner::<_, true>(l, trace, to, most))
        } else {
            at_level!(Kernel::chosen(), l => self.set_inner::<_, false>(l, trace, to, most))
        }
    }

    /// Builds the form from `trace` under `to`, rejecting outlines that exceed
    /// `most` eights, [`MAX_RAW`], or [`FAR`]. O(c + p) for c curves and p
    /// pieces.
    #[cfg(test)]
    #[inline(always)]
    pub(super) fn set<L: Lanes>(
        &mut self,
        l: L,
        trace: &mut Trace,
        to: &Transform,
        most: usize,
    ) -> bool {
        let numbered = trace.numbered();
        self.numbered = numbered;
        if numbered {
            self.set_inner::<L, true>(l, trace, to, most)
        } else {
            self.set_inner::<L, false>(l, trace, to, most)
        }
    }

    /// Specialised body of [`Form::make`]: skips `part` loads, stores, and
    /// permutations when `NUMBERED` is false, and pushes both halves of a split
    /// per column to eliminate Half-0-to-Half-1 store-to-load stalls.
    /// O(c + p) for c curves and p pieces.
    #[inline(always)]
    fn set_inner<L: Lanes, const NUMBERED: bool>(
        &mut self,
        l: L,
        trace: &mut Trace,
        to: &Transform,
        most: usize,
    ) -> bool {
        let (scale, ways) = scale_of(to);
        // Its pieces go after the curves, and each eight of these leaves its place
        // to the last ones of them.
        self.eights.clear();
        std::mem::swap(&mut self.eights, &mut trace.eights);
        (self.bounds, self.crossing) = ([0.0; 4], ALL);
        let eights = &mut self.eights;
        if eights.is_empty() {
            return true;
        }
        let extent = match trace.extent {
            Some(extent) if ways[1] == 0.0 && ways[2] == 0.0 => extent.scaled(ways[0], ways[3]),
            _ => extent(l, eights, ways),
        };
        let raw_outermost = extent.outermost();
        let outermost = raw_outermost * scale;
        if !raw_outermost.is_finite()
            || raw_outermost > MAX_RAW
            || !outermost.is_finite()
            || outermost > FAR
        {
            eights.clear();
            return false;
        }
        self.bounds = bounds(l, eights, ways, extent);
        let sides = [
            self.bounds[2] - self.bounds[0],
            self.bounds[3] - self.bounds[1],
        ];
        if NUMBERED && sides[0] * scale * sides[1] * scale > SMALL {
            self.crossing = trace.parts.crossing(l, ways, 2.0 / scale);
        }
        let within = [
            l.all(self.bounds[0]),
            l.all(self.bounds[1]),
            l.all(self.bounds[2]),
            l.all(self.bounds[3]),
        ];
        let (zero, pixel) = (l.wholes(0), l.all(1.0 / scale));
        let cols = if NUMBERED { 10 } else { 9 };
        let Trace {
            halves:
                Halves {
                    columns,
                    tail,
                    pack,
                },
            parts,
            ..
        } = trace;
        let mut pack = Pack::new(pack);
        let max_waiting = (columns[0].len() - 1) * 8;
        let mut curves = eights.len();
        let mut chunks = 0usize;
        let mut tail_n = 0usize;
        let mut waiting = 0usize;
        loop {
            // Eight that wait, or the outline's next eight, or what still waits.
            let (curve, times, part, some);
            if !L::FAST_PERMUTE {
                if waiting < 8 && curves > 0 {
                    curves -= 1;
                    let [ax, ay, bx, by, cx, cy, ex, ey] = points(l, &eights[curves], ways);
                    eights.swap_remove(curves);
                    curve = [ax, ay, ex, ey, bx - ax, by - ay, ex - cx, ey - cy];
                    times = l.all(0.0);
                    part = if NUMBERED {
                        l.load_wholes(&parts.of(curves)).min(l.wholes(MOST))
                    } else {
                        zero
                    };
                    some = 255;
                } else if waiting == 0 {
                    pack.rest::<L, NUMBERED>(l, eights);
                    return true;
                } else if waiting <= FULL {
                    let count = waiting.min(8);
                    waiting -= count;
                    let from = |k: usize| {
                        let col = columns[k].as_flattened();
                        l.load(col[waiting..][..8].try_into().expect("8 lanes"))
                    };
                    curve = [
                        from(0),
                        from(1),
                        from(2),
                        from(3),
                        from(4),
                        from(5),
                        from(6),
                        from(7),
                    ];
                    times = from(8);
                    part = if NUMBERED { from(9).bits() } else { zero };
                    some = 255 >> (8 - count);
                } else {
                    waiting -= 1;
                    let from = |k: usize| l.all(columns[k].as_flattened()[waiting]);
                    curve = [
                        from(0),
                        from(1),
                        from(2),
                        from(3),
                        from(4),
                        from(5),
                        from(6),
                        from(7),
                    ];
                    times = from(8);
                    part = if NUMBERED { from(9).bits() } else { zero };
                    some = 1;
                }
            } else if chunks == 0 && curves > 0 {
                curves -= 1;
                let [ax, ay, bx, by, cx, cy, ex, ey] = points(l, &eights[curves], ways);
                eights.swap_remove(curves);
                curve = [ax, ay, ex, ey, bx - ax, by - ay, ex - cx, ey - cy];
                times = l.all(0.0);
                part = if NUMBERED {
                    l.load_wholes(&parts.of(curves)).min(l.wholes(MOST))
                } else {
                    zero
                };
                some = 255;
            } else {
                let total = chunks * 8 + tail_n;
                if total == 0 {
                    pack.rest::<L, NUMBERED>(l, eights);
                    return true;
                }
                if total <= FULL {
                    if chunks > 0 {
                        chunks -= 1;
                        if tail_n == 0 {
                            curve = [
                                l.load(&columns[0][chunks]),
                                l.load(&columns[1][chunks]),
                                l.load(&columns[2][chunks]),
                                l.load(&columns[3][chunks]),
                                l.load(&columns[4][chunks]),
                                l.load(&columns[5][chunks]),
                                l.load(&columns[6][chunks]),
                                l.load(&columns[7][chunks]),
                            ];
                            times = l.load(&columns[8][chunks]);
                            part = if NUMBERED {
                                l.load(&columns[9][chunks]).bits()
                            } else {
                                zero
                            };
                        } else {
                            // Pop the top 8 curves [columns[chunks][tail_n..8], tail[0..tail_n]]
                            // in LIFO stack order to match linear staging bit-for-bit.
                            let mask = l.same(l.load_wholes(&FROM_LANE[tail_n]));
                            let rot = l.perm(l.load_wholes(&ROT_RIGHT[8 - tail_n]));
                            let mut pop = |k: usize| {
                                let c = l.load(&columns[k][chunks]);
                                let t = l.load(&tail[k]);
                                tail[k] = columns[k][chunks];
                                l.pick_f(t.or(c, mask), rot)
                            };
                            curve = [
                                pop(0),
                                pop(1),
                                pop(2),
                                pop(3),
                                pop(4),
                                pop(5),
                                pop(6),
                                pop(7),
                            ];
                            times = pop(8);
                            part = if NUMBERED { pop(9).bits() } else { zero };
                        }
                        some = 255;
                    } else {
                        curve = [
                            l.load(&tail[0]),
                            l.load(&tail[1]),
                            l.load(&tail[2]),
                            l.load(&tail[3]),
                            l.load(&tail[4]),
                            l.load(&tail[5]),
                            l.load(&tail[6]),
                            l.load(&tail[7]),
                        ];
                        times = l.load(&tail[8]);
                        part = if NUMBERED {
                            l.load(&tail[9]).bits()
                        } else {
                            zero
                        };
                        some = 255 >> (8 - tail_n);
                        tail_n = 0;
                    }
                } else {
                    if tail_n == 0 {
                        chunks -= 1;
                        for k in 0..cols {
                            tail[k] = columns[k][chunks];
                        }
                        tail_n = 8;
                    }
                    tail_n -= 1;
                    let idx = tail_n;
                    curve = [
                        l.all(tail[0][idx]),
                        l.all(tail[1][idx]),
                        l.all(tail[2][idx]),
                        l.all(tail[3][idx]),
                        l.all(tail[4][idx]),
                        l.all(tail[5][idx]),
                        l.all(tail[6][idx]),
                        l.all(tail[7][idx]),
                    ];
                    times = l.all(tail[8][idx]);
                    part = if NUMBERED {
                        l.all(tail[9][idx]).bits()
                    } else {
                        zero
                    };
                    some = 1;
                }
            }
            if eights.len() - curves >= most {
                eights.drain(..curves);
                return false;
            }

            let last = l.all(ROUNDS).at_most(times);
            let ([from, to, a, b, starts, ends], notes, need) =
                l.eval_piece(&curve, last, some as u8);
            let split = pixel.less(need).signs() & some;
            // Those of no length change nothing.
            let kept = some & !split & !from.equal(to).signs();
            if kept != 0 {
                let pieces = [from, to, a, b, starts, ends, l.same(notes), l.same(part)];
                if kept == 255 {
                    // Their order doesn't matter.
                    room_for(eights, 1);
                    eights.push(Eight([
                        pieces[0].array(),
                        pieces[1].array(),
                        pieces[2].array(),
                        pieces[3].array(),
                        pieces[4].array(),
                        pieces[5].array(),
                        pieces[6].array(),
                        if NUMBERED {
                            pieces[7].array()
                        } else {
                            [0.0; 8]
                        },
                    ]));
                } else {
                    pack.add_cols::<L, NUMBERED>(l, pieces, kept, eights);
                }
            }
            if split == 0 {
                continue;
            }
            // Compact before halving: 11 picks instead of 18, and lets 4-wide levels
            // skip the upper half whenever at most four curves split.
            let to = l.perm(l.first(split));
            let c_curve = [
                l.pick_f(curve[0], to),
                l.pick_f(curve[1], to),
                l.pick_f(curve[2], to),
                l.pick_f(curve[3], to),
                l.pick_f(curve[4], to),
                l.pick_f(curve[5], to),
                l.pick_f(curve[6], to),
                l.pick_f(curve[7], to),
            ];
            let c_last = l.pick_f(last, to);
            let rest_t = l.pick_f(times + l.all(1.0), to);
            let rest_p = if NUMBERED {
                l.pick_f(l.same(part), to)
            } else {
                l.all(0.0)
            };
            let n_split = split.count_ones() as usize;
            if !L::FAST_PERMUTE {
                if waiting + 2 * n_split > max_waiting {
                    eights.drain(..curves);
                    return false;
                }
                for half in l.eval_halve(&c_curve, c_last, &within, n_split as u8) {
                    let vals = [
                        half[0], half[1], half[2], half[3], half[4], half[5], half[6], half[7],
                        rest_t, rest_p,
                    ];
                    for (col, v) in columns[..cols].iter_mut().zip(vals) {
                        col.as_flattened_mut()[waiting..][..8].copy_from_slice(&v.array());
                    }
                    waiting += n_split;
                }
                continue;
            }
            if chunks * 8 + tail_n + 2 * n_split > max_waiting {
                eights.drain(..curves);
                return false;
            }
            let [h0, h1] = l.eval_halve(&c_curve, c_last, &within, n_split as u8);
            let v0 = [
                h0[0], h0[1], h0[2], h0[3], h0[4], h0[5], h0[6], h0[7], rest_t, rest_p,
            ];
            let v1 = [
                h1[0], h1[1], h1[2], h1[3], h1[4], h1[5], h1[6], h1[7], rest_t, rest_p,
            ];
            // Push both halves per column in registers to eliminate Half-0 -> Half-1
            // tail store-to-load forwarding stalls while preserving exact LIFO order.
            if tail_n == 0 {
                if n_split == 8 {
                    for k in 0..cols {
                        columns[k][chunks] = v0[k].array();
                        columns[k][chunks + 1] = v1[k].array();
                    }
                    chunks += 2;
                } else {
                    let rot = l.perm(l.load_wholes(&ROT_RIGHT[n_split]));
                    let mask = l.same(l.load_wholes(&FROM_LANE[n_split]));
                    let next_n = 2 * n_split;
                    if next_n >= 8 {
                        for k in 0..cols {
                            let s1 = l.pick_f(v1[k], rot);
                            columns[k][chunks] = v0[k].or(s1, mask).array();
                            if next_n > 8 {
                                tail[k] = s1.array();
                            }
                        }
                        chunks += 1;
                        tail_n = next_n - 8;
                    } else {
                        for k in 0..cols {
                            let s1 = l.pick_f(v1[k], rot);
                            tail[k] = v0[k].or(s1, mask).array();
                        }
                        tail_n = next_n;
                    }
                }
            } else {
                let rot0 = l.perm(l.load_wholes(&ROT_RIGHT[tail_n]));
                let mask0 = l.same(l.load_wholes(&FROM_LANE[tail_n]));
                let mid_n = tail_n + n_split;
                if mid_n >= 8 {
                    let t1 = mid_n - 8;
                    if t1 == 0 {
                        if n_split == 8 {
                            for k in 0..cols {
                                let s0 = l.pick_f(v0[k], rot0);
                                columns[k][chunks] = l.load(&tail[k]).or(s0, mask0).array();
                                columns[k][chunks + 1] = v1[k].array();
                            }
                            chunks += 2;
                            tail_n = 0;
                        } else {
                            for k in 0..cols {
                                let s0 = l.pick_f(v0[k], rot0);
                                columns[k][chunks] = l.load(&tail[k]).or(s0, mask0).array();
                                tail[k] = v1[k].array();
                            }
                            chunks += 1;
                            tail_n = n_split;
                        }
                    } else {
                        let rot1 = l.perm(l.load_wholes(&ROT_RIGHT[t1]));
                        let mask1 = l.same(l.load_wholes(&FROM_LANE[t1]));
                        let end_n = t1 + n_split;
                        if end_n >= 8 {
                            for k in 0..cols {
                                let s0 = l.pick_f(v0[k], rot0);
                                columns[k][chunks] = l.load(&tail[k]).or(s0, mask0).array();
                                let s1 = l.pick_f(v1[k], rot1);
                                columns[k][chunks + 1] = s0.or(s1, mask1).array();
                                if end_n > 8 {
                                    tail[k] = s1.array();
                                }
                            }
                            chunks += 2;
                            tail_n = end_n - 8;
                        } else {
                            for k in 0..cols {
                                let s0 = l.pick_f(v0[k], rot0);
                                columns[k][chunks] = l.load(&tail[k]).or(s0, mask0).array();
                                let s1 = l.pick_f(v1[k], rot1);
                                tail[k] = s0.or(s1, mask1).array();
                            }
                            chunks += 1;
                            tail_n = end_n;
                        }
                    }
                } else {
                    let rot1 = l.perm(l.load_wholes(&ROT_RIGHT[mid_n]));
                    let mask1 = l.same(l.load_wholes(&FROM_LANE[mid_n]));
                    let end_n = mid_n + n_split;
                    if end_n >= 8 {
                        for k in 0..cols {
                            let s0 = l.pick_f(v0[k], rot0);
                            let mid = l.load(&tail[k]).or(s0, mask0);
                            let s1 = l.pick_f(v1[k], rot1);
                            columns[k][chunks] = mid.or(s1, mask1).array();
                            if end_n > 8 {
                                tail[k] = s1.array();
                            }
                        }
                        chunks += 1;
                        tail_n = end_n - 8;
                    } else {
                        for k in 0..cols {
                            let s0 = l.pick_f(v0[k], rot0);
                            let mid = l.load(&tail[k]).or(s0, mask0);
                            let s1 = l.pick_f(v1[k], rot1);
                            tail[k] = mid.or(s1, mask1).array();
                        }
                        tail_n = end_n;
                    }
                }
            }
        }
    }
}

/// The control points of eight curves, `[ax, ay, bx, by, cx, cy, ex, ey]`, turned
/// by `ways`. O(1).
#[inline(always)]
fn points<L: Lanes>(l: L, eight: &Eight, ways: [f32; 4]) -> [L::F; 8] {
    let points = eight.load(l);
    if ways[1] == 0.0 && ways[2] == 0.0 {
        if ways[0] == 1.0 && ways[3] == 1.0 {
            let [[ax, ay], [bx, by], [cx, cy], [ex, ey]] = points;
            return [ax, ay, bx, by, cx, cy, ex, ey];
        }
        if ways[0] == 1.0 && ways[3] == -1.0 {
            let sign = l.all(-0.0);
            let [[ax, ay], [bx, by], [cx, cy], [ex, ey]] = points;
            return [ax, ay ^ sign, bx, by ^ sign, cx, cy ^ sign, ex, ey ^ sign];
        }
        let (xx, yy) = (l.all(ways[0]), l.all(ways[3]));
        let [[ax, ay], [bx, by], [cx, cy], [ex, ey]] = points;
        return [
            ax * xx,
            ay * yy,
            bx * xx,
            by * yy,
            cx * xx,
            cy * yy,
            ex * xx,
            ey * yy,
        ];
    }
    let [xx, xy, yx, yy] = [
        l.all(ways[0]),
        l.all(ways[1]),
        l.all(ways[2]),
        l.all(ways[3]),
    ];
    let [[ax, ay], [bx, by], [cx, cy], [ex, ey]] = points;
    [
        ax * xx + ay * yx,
        ay * yy + ax * xy,
        bx * xx + by * yx,
        by * yy + bx * xy,
        cx * xx + cy * yx,
        cy * yy + cx * xy,
        ex * xx + ey * yx,
        ey * yy + ex * xy,
    ]
}

/// How far curves reach.
#[derive(Clone, Copy, Debug)]
pub struct Extent {
    /// Least x and y and greatest x and y of their ends, and of the other control
    /// points.
    ends: [f32; 4],
    others: [f32; 4],
    /// Whether all are finite.
    pub whole: bool,
}

impl Extent {
    /// Constructs an extent from endpoint bounds, interior control bounds, and
    /// finiteness. O(1).
    pub(super) fn new(ends: [f32; 4], others: [f32; 4], whole: bool) -> Self {
        Extent {
            ends,
            others,
            whole,
        }
    }

    /// Least x and y and greatest x and y of all control points. O(1).
    pub fn all(&self) -> [f32; 4] {
        let ([x0, y0, x1, y1], [x2, y2, x3, y3]) = (self.ends, self.others);
        [x0.min(x2), y0.min(y2), x1.max(x3), y1.max(y3)]
    }

    /// That of the curves with every x times `x` and every y times `y`. O(1).
    fn scaled(self, x: f32, y: f32) -> Extent {
        let along = |a: f32, b: f32| if a < b { [a, b] } else { [b, a] };
        let scaled = |[x0, y0, x1, y1]: [f32; 4]| {
            let ([x0, x1], [y0, y1]) = (along(x0 * x, x1 * x), along(y0 * y, y1 * y));
            [x0, y0, x1, y1]
        };
        Extent {
            ends: scaled(self.ends),
            others: scaled(self.others),
            whole: self.whole,
        }
    }

    /// How far out a control point lies, or no number if one isn't finite. O(1).
    fn outermost(&self) -> f32 {
        match self.whole {
            true => self
                .all()
                .into_iter()
                .fold(0.0, |most, v| v.abs().max(most)),
            false => f32::NAN,
        }
    }
}

/// How far curves reach, each of which starts where another ends. O(c) for c of them.
#[inline(always)]
pub fn extent<L: Lanes>(l: L, eights: &[Eight], ways: [f32; 4]) -> Extent {
    let (least, most) = (l.all(f32::INFINITY), l.all(f32::NEG_INFINITY));
    let [mut left, mut top, mut right, mut bottom] = [least, least, most, most];
    let [mut left1, mut top1, mut right1, mut bottom1] = [least, least, most, most];
    // What isn't finite stays so in a sum.
    let mut sum = l.all(0.0);
    for eight in eights {
        let [ax, ay, bx, by, cx, cy, ex, ey] = points(l, eight, ways);
        (left, top, right, bottom) = (left.min(ax), top.min(ay), right.max(ax), bottom.max(ay));
        (left1, top1) = (left1.min(bx).min(cx), top1.min(by).min(cy));
        (right1, bottom1) = (right1.max(bx).max(cx), bottom1.max(by).max(cy));
        sum = sum + (ax + ay + bx + by) + (cx + cy + ex + ey);
    }
    let minus = |v: L::F| v ^ l.all(-0.0);
    let [x0, y0, x1, y1, x2, y2, x3, y3] = l.least([
        left,
        top,
        minus(right),
        minus(bottom),
        left1,
        top1,
        minus(right1),
        minus(bottom1),
    ]);
    Extent {
        ends: [x0, y0, -x1, -y1],
        others: [x2, y2, -x3, -y3],
        whole: (sum * l.all(0.0)).equal(l.all(0.0)).signs() == 255,
    }
}

/// Least x and y and greatest x and y that curves pass, of an `extent`. O(c) for c of
/// them, one at least.
#[inline(always)]
fn bounds<L: Lanes>(l: L, eights: &[Eight], ways: [f32; 4], extent: Extent) -> [f32; 4] {
    if extent.all() == extent.ends {
        return extent.ends;
    }
    // Some may turn between their ends.
    let [mut left, mut top, mut right, mut bottom] = lanes::make(|i| l.all(extent.ends[i]));
    for eight in eights {
        let [ax, ay, bx, by, cx, cy, ex, ey] = points(l, eight, ways);
        if (bx.min(cx).less(left) | right.less(bx.max(cx))).signs() != 0 {
            let [x0, x1] = turns(l, [ax, bx, cx, ex]);
            (left, right) = (left.min(x0).min(x1), right.max(x0).max(x1));
        }
        if (by.min(cy).less(top) | bottom.less(by.max(cy))).signs() != 0 {
            let [y0, y1] = turns(l, [ay, by, cy, ey]);
            (top, bottom) = (top.min(y0).min(y1), bottom.max(y0).max(y1));
        }
    }
    let minus = |v: L::F| v ^ l.all(-0.0);
    let (right, bottom) = (minus(right), minus(bottom));
    let [x0, y0, x1, y1, ..] = l.least([left, top, right, bottom, left, top, right, bottom]);
    [x0, y0, -x1, -y1]
}

/// Where eight cubics turn along an axis, or else any places that they pass, from
/// their control points' on it. O(1).
#[inline(always)]
fn turns<L: Lanes>(l: L, [a, b, c, e]: [L::F; 4]) -> [L::F; 2] {
    let (zero, one, sign) = (l.all(0.0), l.all(1.0), l.all(-0.0));
    let (p, r, q) = (b - a, c - b, e - c);
    let half = p - r;
    let root = (r * r - p * q).max(zero).sqrt();
    let sum = half + (root | (half & sign));
    #[inline(always)]
    fn at<F: Floats>(a: F, p: F, r: F, q: F, zero: F, one: F, t: F) -> F {
        let t = t.max(zero).min(one);
        let (pr, rq) = (p + (r - p) * t, r + (q - r) * t);
        a + (p + pr + (pr + (rq - pr) * t)) * t
    }
    [
        at(a, p, r, q, zero, one, sum / (half - r + q)),
        at(a, p, r, q, zero, one, p / sum),
    ]
}

/// The pieces of eight curves, as the first six rows of a [`Form`]'s; the lowest bits
/// of their [`Notes`]; and what each needs: it is good enough if that is a pixel at
/// most. It isn't where a curve turns past a diagonal, unless it
/// stays within a pixel across; where it lies farther than [`TOLERANCE`] from its
/// piece; and where the piece is long. Those where `last` holds become their chords.
/// O(1).
#[inline(always)]
pub(super) fn piece<V: Vertical>(
    l: V,
    [ax, ay, ex, ey, px, py, qx, qy]: Cubic<V::F>,
    last: V::F,
) -> ([V::F; 6], V::I, V::F) {
    let (zero, one, sign) = (l.all(0.0), l.all(1.0), l.all(-0.0));
    let abs = |v: V::F| v.without(sign);
    let (dx, dy) = (ex - ax, ey - ay);
    let flat = abs(dy).less(abs(dx));
    // Along the main axis, and across it.
    let along = |x: V::F, y: V::F| y.or(x, flat);
    let across = |x: V::F, y: V::F| x.or(y, flat);
    let (m, o) = (along(dx, dy), across(dx, dy));
    let (pm, po) = (along(px, py), across(px, py));
    let (qm, qo) = (along(qx, qy), across(qx, qy));
    // Turned so that the main coordinate grows.
    let turned = m.less(zero);
    let (am, ao) = (along(ax, ay), across(ax, ay));
    let (em, eo) = (along(ex, ey), across(ex, ey));
    let (from, to) = (am.or(em, turned), em.or(am, turned));
    let (a, b) = (ao.or(eo, turned), eo.or(ao, turned));
    // Its three steps from end to end, forward along the main axis.
    let back = m & sign;
    let (long, pm, qm) = (m ^ back, pm ^ back, qm ^ back);
    let (rm, ro) = (long - pm - qm, o - po - qo);
    let (pw, rw, qw) = (abs(po), abs(ro), abs(qo));
    let wide = pw + rw + qw;
    // What numbers so far out can't tell.
    let blur = (abs(ax) + abs(ay) + (abs(ex) + abs(ey))) * l.all(1.0 / 1_048_576.0);
    let steep = l.all(1.01);
    let least = (pm * steep - pw).min(rm * steep - rw).min(qm * steep - qw);
    let turns = (least + blur).less(zero);
    let ahead = pm.min(rm).min(qm);
    // Its slope at both ends times its length; the chord's where a step is 0.
    let slope = |o1: V::F, m1: V::F| (o1 / m1 * long).or(o, m1.equal(zero) | last);
    let (s0, s1) = (slope(po, pm), slope(qo, qm));
    // The turned ones' change sides and sign.
    let (starts, ends) = (s0.or(s1, turned) ^ back, s1.or(s0, turned) ^ back);
    let c2 = o * l.all(3.0) - (s0 + s0) - s1;
    let c3 = s0 + s1 - (o + o);
    let inverse = (one / long).without(m.equal(zero));
    // How far the curve lies from the piece a quarter in from either end. In
    // its middle that would be 16/9 of it, but a sharp turn can hide there.
    let part = |n: f32| l.all(n / 64.0);
    let off = |along: V::F, across: V::F| abs(((c3 * along + c2) * along + s0) * along - across);
    let far = off(
        part(10.0) + (pm * part(27.0) - qm * part(9.0)) * inverse,
        o * part(10.0) + (po * part(27.0) - qo * part(9.0)),
    );
    let far = far.max(off(
        part(54.0) - (qm * part(27.0) - pm * part(9.0)) * inverse,
        o * part(54.0) - (qo * part(27.0) - po * part(9.0)),
    ));
    let near = (far - blur) * l.all(16.0 / 9.0 / TOLERANCE);
    // One that turns must never go back, and stay within a pixel across.
    let short = wide.or(l.all(f32::INFINITY), ahead.less(zero)) & turns;
    // What is smaller than a 64th of a pixel is taken as it is.
    let tiny = (abs(pm) + abs(rm) + abs(qm) + wide - blur) * l.all(64.0);
    let straight = wide.equal(zero);
    let length = (long * l.all(1.0 / LONG)).without(straight);
    let need = short.max(near).min(tiny).without(last).max(length);
    let turned_n = turned.bits() & l.wholes(TURNED);
    let flat_n = flat.bits() & l.wholes(FLAT);
    let straight_n = straight.bits() & l.wholes(STRAIGHT);
    (
        [from, to, a, b, starts, ends],
        l.wholes(SOME) | turned_n | flat_n | straight_n,
        need,
    )
}

/// Eight curves, each parted where its tangent is a diagonal, or else in the
/// middle; and where `chords` holds, its chord in the middle. All parts lie
/// `within` the least x and y and greatest x and y of the figure. O(1).
#[inline(always)]
pub(super) fn halve<V: Vertical>(
    l: V,
    [ax, ay, ex, ey, mut px, mut py, mut qx, mut qy]: Cubic<V::F>,
    chords: V::F,
    [left, top, right, bottom]: &[V::F; 4],
) -> [Cubic<V::F>; 2] {
    let (zero, one, sign) = (l.all(0.0), l.all(1.0), l.all(-0.0));
    let abs = |v: V::F| v.without(sign);
    let mut t = l.all(0.5);
    if chords.signs() != 0 {
        let step = |p: V::F, a: V::F, e: V::F| p.or((e - a) * l.all(1.0 / 3.0), chords);
        (px, py) = (step(px, ax, ex), step(py, ay, ey));
        (qx, qy) = (step(qx, ax, ex), step(qy, ay, ey));
    }
    let (rx, ry) = (ex - ax - px - qx, ey - ay - py - qy);
    // Where the steps' sum or difference passes 0.
    for [e0, e1, e2] in [[px + py, rx + ry, qx + qy], [px - py, rx - ry, qx - qy]] {
        let crosses = (e0 * e2).less(zero);
        if crosses.signs() == 0 {
            continue;
        }
        let root = (e1 * e1 - e0 * e2).max(zero).sqrt();
        let at = e0 / (e0 - e1 + (root | (e0 & sign)));
        // Not a hair from an end, or what is left would not get shorter.
        let all = abs(e0) + abs(e1) + abs(e2);
        let inner = (l.all(1e-3) * all).less(abs(e0).min(abs(e2)));
        t = t.or(at, inner & crosses);
    }
    // de Casteljau on the three steps from end to end.
    let (prx, pry) = (px + (rx - px) * t, py + (ry - py) * t);
    let (rqx, rqy) = (rx + (qx - rx) * t, ry + (qy - ry) * t);
    let (sx, sy) = (prx + (rqx - prx) * t, pry + (rqy - pry) * t);
    let mx = (ax + (px + prx + sx) * t).max(*left).min(*right);
    let my = (ay + (py + pry + sy) * t).max(*top).min(*bottom);
    let rest = one - t;
    [
        [ax, ay, mx, my, px * t, py * t, sx * t, sy * t],
        [mx, my, ex, ey, sx * rest, sy * rest, qx * rest, qy * rest],
    ]
}

#[cfg(test)]
mod tests {
    use super::super::lanes::Scalar;
    use super::super::pieces::{Place, Spot};
    use super::super::steps::bits;
    use super::*;
    use crate::outline::{Command, IDENTITY};

    /// How much more of a figure's pieces goes down than up, in 1/1.024 pixel.
    fn open(commands: &[Command]) -> i64 {
        let (mut trace, mut form) = (Trace::default(), Form::default());
        trace.set(commands.iter().copied());
        form.set(Scalar, &mut trace, &IDENTITY, usize::MAX);
        let place = Place::of(Scalar, &form, &Spot::of(&IDENTITY));
        let mut sum = 0;
        for placed in (0..place.len()).filter_map(|at| place.eight(at, false)) {
            let kinds = placed.kinds();
            for i in bits((kinds.steep | kinds.upright | kinds.flat).into()) {
                let [from, to, a, b, _, c1, ..] = placed.piece(i);
                let tall = if kinds.flat >> i & 1 != 0 {
                    b - a
                } else {
                    to - from
                };
                sum += i64::from(tall) * i64::from(1 - 2 * (c1 & 1));
            }
        }
        sum
    }

    #[test]
    fn stops_at_the_most_pieces() {
        let (mut trace, mut form) = (Trace::default(), Form::default());
        let far = |i: i32| Command::Line([(i % 2) as f32 * 1e5, i as f32]);
        for (most, whole) in [(50, false), (usize::MAX, true)] {
            trace.set((0..100).map(far).chain([Command::Close]));
            assert_eq!(form.make(&mut trace, &IDENTITY, most), whole);
            assert_eq!(form.eights().len() == 50, !whole);
        }
    }

    #[test]
    fn keeps_a_curve_that_turns_a_hair_from_its_ends() {
        let (from, to) = ([-12.300922, 47.198986], [20.612413, -81.03238]);
        let turn = Command::Cubic([-12.301292, 47.198357], [20.611702, -81.03282], to);
        assert_eq!(open(&[Command::Move(from), turn, Command::Close]), 0);
    }

    #[test]
    fn keeps_lines_of_every_length() {
        for reach in [100.0, 10_000.0, 80_000.0] {
            for wide in [0.3 * reach, reach, 3.0 * reach] {
                let lines = [
                    Command::Line([wide, reach]),
                    Command::Line([wide + 7.0, reach]),
                ];
                let figure = [Command::Move([0.0; 2]), lines[0], lines[1], Command::Close];
                assert_eq!(open(&figure), 0, "{wide} by {reach} pixels");
            }
        }
    }
}

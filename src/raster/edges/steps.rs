//! Pieces as changes: in each row it passes, or each column, a piece changes
//! the light of at most three pixels, and what it changes there adds up to
//! what every pixel after them gets. All in whole numbers.

use super::ONE;
use super::bands::{Bands, LANES};
use super::lanes::{self, FROM_LANE, Floats, Ints, Lanes, ROT_RIGHT, VertFloats};
use super::mixed::{Kept, Line, Marks};
use super::pieces::{Piece, Place, Placed};
use super::step::{Number, Packed, Step};

use std::mem::MaybeUninit;

/// What is drawn: the pixels of a view, and the changes in them.
pub struct Page<'a> {
    /// The view: left, top, right, and bottom, within the figure's own box.
    pub view: [i32; 4],
    /// The figure's own box, which no edge leaves.
    pub bounds: [i32; 4],
    /// A row after another, and at least [`PAST`] more.
    pub image: &'a mut [i16],
    /// What begins left of the view in each row, if anything may.
    pub left: &'a mut [i32],
}

/// The changes past the last pixel that a step may name.
pub const PAST: usize = 4;

/// Steps that wait for a batch of eight, staged in 32-byte aligned buffers.
/// Uses cyclic lane rotation on levels with a single-instruction 8-lane
/// permute (AVX2) and linear two-chunk staging on 4-wide/scalar levels.
#[repr(align(32))]
struct Waiting {
    /// The numbers of the pieces of those before the first `old`. Initialized
    /// in full whenever `old > 0` (at the end of [`Wide::add`]).
    p: MaybeUninit<[[i32; 8]; 8]>,
    /// For each waiting step its row or column, its part number, and (from
    /// `old` on) its piece's lane in the eight currently being added.
    lines: [[i32; 8]; 2],
    parts: [[i32; 8]; 2],
    lanes: [[i32; 8]; 2],
    old: usize,
    count: usize,
}

impl Waiting {
    #[inline(always)]
    fn none() -> Self {
        Waiting {
            p: MaybeUninit::uninit(),
            lines: [[0; 8]; 2],
            parts: [[0; 8]; 2],
            lanes: [[0; 8]; 2],
            old: 0,
            count: 0,
        }
    }

    /// The numbers of the pieces of the first eight, `new` being the eight that are
    /// added. O(1).
    #[inline(always)]
    fn first<L: Lanes>(&self, l: L, new: &[L::I; 8], perm: L::Perm) -> [L::I; 8] {
        if self.old == 0 {
            return [
                l.pick_i(new[0], perm),
                l.pick_i(new[1], perm),
                l.pick_i(new[2], perm),
                l.pick_i(new[3], perm),
                l.pick_i(new[4], perm),
                l.pick_i(new[5], perm),
                l.pick_i(new[6], perm),
                l.pick_i(new[7], perm),
            ];
        }
        // SAFETY: `self.old > 0` only after `Wide::add` initialized all 8 rows of `self.p`.
        let p = unsafe { self.p.assume_init_ref() };
        let added = l.load_wholes(&FROM_LANE[self.old]);
        [
            l.load_wholes(&p[0]).or(l.pick_i(new[0], perm), added),
            l.load_wholes(&p[1]).or(l.pick_i(new[1], perm), added),
            l.load_wholes(&p[2]).or(l.pick_i(new[2], perm), added),
            l.load_wholes(&p[3]).or(l.pick_i(new[3], perm), added),
            l.load_wholes(&p[4]).or(l.pick_i(new[4], perm), added),
            l.load_wholes(&p[5]).or(l.pick_i(new[5], perm), added),
            l.load_wholes(&p[6]).or(l.pick_i(new[6], perm), added),
            l.load_wholes(&p[7]).or(l.pick_i(new[7], perm), added),
        ]
    }
}

/// A page's numbers in every lane, for drawing alone or for marking pixels too.
#[derive(Clone, Copy)]
struct Wide<L: Lanes, const MARK: bool> {
    l: L,
    /// Its box in 1/1.024 pixel.
    bounds: [L::I; 4],
    view: [L::I; 4],
    width: L::I,
    /// What a place in the image is less than its row × `width` + its column.
    corner: L::I,
    /// Whether the view is less than the figure's box, and whether it is less
    /// wide.
    part: bool,
    aside: bool,
    /// The first and the last of the pixels that are marked, their width, and what a
    /// place in them is less than its row × that + its column.
    marked: [L::I; 4],
    marks: [L::I; 2],
}

/// Draws what the pieces of `place` change in `page`'s view, the rows of a band of
/// `bands`, and marks the pixels that they touch if so asked. O(p + r) for p pieces in
/// the band and r rows and columns that they pass.
#[inline(always)]
pub fn draw<L: Lanes, const MARK: bool>(
    l: L,
    place: &Place<L>,
    bands: &mut Bands,
    page: &mut Page,
    marks: &mut Marks,
) {
    let [left, top, right, _] = page.view;
    let width = right - left;
    let wide = Wide::<L, MARK> {
        l,
        bounds: lanes::make(|i| l.wholes(page.bounds[i] * ONE)),
        view: lanes::make(|i| l.wholes(page.view[i])),
        width: l.wholes(width),
        corner: l.wholes(top.wrapping_mul(width).wrapping_add(left)),
        part: page.view != page.bounds,
        aside: page.view[0] != page.bounds[0] || page.view[2] != page.bounds[2],
        marked: lanes::make(|i| l.wholes(marks.view[i] - i32::from(i > 1))),
        marks: {
            let r = marks.rows();
            [l.wholes(r[0]), l.wholes(r[1])]
        },
    };
    let (mut steep, mut flat) = (Waiting::none(), Waiting::none());
    while let Some(placed) = bands.eight(l, place) {
        let mut kinds = placed.kinds();
        if !MARK {
            kinds.level = 0;
        }
        wide.add::<false>(&placed, kinds.steep, &mut steep, page, marks);
        wide.add::<true>(&placed, kinds.flat, &mut flat, page, marks);
        if kinds.upright | kinds.level != 0 {
            let from = placed.p[0].array();
            let to = placed.p[1].array();
            let across = placed.p[2].array();
            let c1 = placed.p[5].array();
            let part = placed.part.array();
            for i in bits(kinds.upright.into()) {
                let part = if MARK { part[i] } else { 0 };
                upright(
                    ([from[i], to[i], across[i]], c1[i] & 1 != 0),
                    page,
                    marks,
                    part,
                );
            }
            for i in bits(kinds.level.into()) {
                mark_level(
                    ([from[i], to[i], across[i]], c1[i] & 1 != 0),
                    marks,
                    part[i],
                );
            }
        }
    }
    wide.rest::<false>(&mut steep, page, marks);
    wide.rest::<true>(&mut flat, page, marks);
}

/// Out-of-line entry for drawing an unmarked band from a marked view without
/// duplicating `draw::<L, false>` inside the marked kernel. O(as for [`draw`]).
#[inline(never)]
pub fn draw_unmarked<L: Lanes>(
    l: L,
    place: &Place<L>,
    bands: &mut Bands,
    page: &mut Page,
    marks: &mut Marks,
) {
    l.apart(
        #[inline(always)]
        || draw::<L, false>(l, place, bands, page, marks),
    );
}

/// The places of the bits that are set among the lowest eight, from the lowest.
#[inline(always)]
pub fn bits(mut set: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let at = set.trailing_zeros() as usize % 8;
        let some = set != 0;
        set &= set.wrapping_sub(1);
        some.then_some(at)
    })
}

impl<L: Lanes, const MARK: bool> Wide<L, MARK> {
    /// Draws those of eight pieces, steep or flat, that `some` has a bit for: each
    /// one's lines eight at a time, and the rest of all once eight wait. O(r) for r
    /// lines.
    #[inline(always)]
    fn add<const FLAT: bool>(
        &self,
        placed: &Placed<L>,
        some: u8,
        wait: &mut Waiting,
        page: &mut Page,
        marks: &mut Marks,
    ) {
        if some == 0 {
            return;
        }
        let (l, p) = (self.l, &placed.p);
        let (mut first, mut end) = (p[0].down::<10>(), p[1] + l.wholes(ONE - 1));
        end = end.down::<10>();
        if self.part {
            if FLAT && self.aside {
                for i in bits(some.into()) {
                    aside(&placed.piece(i), page);
                }
            }
            let side = usize::from(!FLAT);
            (first, end) = (first.max(self.view[side]), end.min(self.view[side + 2]));
        }
        let mut n = (end - first) & l.lanes(some);
        if n.above(l.wholes(7)).signs() == 0 {
            // The first line of each waits, and then the second of each.
            let mut left = n.above(l.wholes(0)).signs();
            while left != 0 {
                let lanes = l.first(left);
                let count = left.count_ones() as usize;
                self.wait::<FLAT>(placed, [first.pick(lanes), lanes], count, wait, page, marks);
                (first, n) = (first + l.wholes(1), n - l.wholes(1));
                left = n.above(l.wholes(0)).signs();
            }
        } else {
            let (firsts, counts, parts) = (first.array(), n.array(), placed.part.array());
            for i in bits(some.into()) {
                let (mut first, mut n) = (firsts[i], counts[i]);
                if n >= 8 {
                    let p = lanes::make(|k| l.wholes(p[k].array()[i]));
                    self.long::<FLAT>(&p, [first, n], page, marks, parts[i]);
                    first += n & !7;
                    n &= 7;
                }
                if n > 0 {
                    let lines = l.wholes(first) + l.load_wholes(&LANES);
                    let lanes = l.wholes(i as i32);
                    self.wait::<FLAT>(placed, [lines, lanes], n as usize, wait, page, marks);
                }
            }
        }
        if wait.count > wait.old {
            let lanes = l.load_wholes(&wait.lanes[0]);
            let perm = l.perm(lanes);
            let first = wait.first(l, p, perm);
            wait.p.write([
                first[0].array(),
                first[1].array(),
                first[2].array(),
                first[3].array(),
                first[4].array(),
                first[5].array(),
                first[6].array(),
                first[7].array(),
            ]);
            wait.old = wait.count;
        }
    }

    /// Lets the first `count` of eight `lines` wait, each of the piece in one of eight
    /// pieces' `lanes`, and draws eight once as many do. O(1).
    #[inline(always)]
    fn wait<const FLAT: bool>(
        &self,
        placed: &Placed<L>,
        [lines, lanes]: [L::I; 2],
        count: usize,
        wait: &mut Waiting,
        page: &mut Page,
        marks: &mut Marks,
    ) {
        let l = self.l;
        let at = wait.count;
        let (p, batch_lines, parts) = if !L::FAST_PERMUTE {
            wait.lines.as_flattened_mut()[at..][..8].copy_from_slice(&lines.array());
            wait.lanes.as_flattened_mut()[at..][..8].copy_from_slice(&lanes.array());
            if MARK {
                let perm = l.perm(lanes);
                wait.parts.as_flattened_mut()[at..][..8]
                    .copy_from_slice(&l.pick_i(placed.part, perm).array());
            }
            let total = at + count;
            if total < 8 {
                wait.count = total;
                return;
            }
            let merged_lanes = l.load_wholes(&wait.lanes[0]);
            let perm = l.perm(merged_lanes);
            let p = wait.first(l, &placed.p, perm);
            let batch_lines = l.load_wholes(&wait.lines[0]);
            let parts = if MARK { wait.parts[0] } else { [0; 8] };
            wait.lines[0] = wait.lines[1];
            wait.lanes[0] = wait.lanes[1];
            if MARK {
                wait.parts[0] = wait.parts[1];
            }
            (wait.count, wait.old) = (total - 8, 0);
            (p, batch_lines, parts)
        } else if at == 0 {
            if count < 8 {
                wait.lines[0] = lines.array();
                wait.lanes[0] = lanes.array();
                if MARK {
                    wait.parts[0] = l.pick_i(placed.part, l.perm(lanes)).array();
                }
                wait.count = count;
                return;
            }
            let perm = l.perm(lanes);
            let p = [
                l.pick_i(placed.p[0], perm),
                l.pick_i(placed.p[1], perm),
                l.pick_i(placed.p[2], perm),
                l.pick_i(placed.p[3], perm),
                l.pick_i(placed.p[4], perm),
                l.pick_i(placed.p[5], perm),
                l.pick_i(placed.p[6], perm),
                l.pick_i(placed.p[7], perm),
            ];
            let parts = if MARK {
                l.pick_i(placed.part, perm).array()
            } else {
                [0; 8]
            };
            (p, lines, parts)
        } else {
            let rot = l.perm(l.load_wholes(&ROT_RIGHT[at]));
            let mask = l.load_wholes(&FROM_LANE[at]);
            let new_lines = l.pick_i(lines, rot);
            let new_lanes = l.pick_i(lanes, rot);
            let merged_lines = l.load_wholes(&wait.lines[0]).or(new_lines, mask);
            let merged_lanes = l.load_wholes(&wait.lanes[0]).or(new_lanes, mask);
            let (new_parts, merged_parts) = if MARK {
                let np = l.pick_i(placed.part, l.perm(new_lanes));
                let mp = l.load_wholes(&wait.parts[0]).or(np, mask);
                (np, mp)
            } else {
                let z = l.wholes(0);
                (z, z)
            };
            let total = at + count;
            if total < 8 {
                wait.lines[0] = merged_lines.array();
                wait.lanes[0] = merged_lanes.array();
                if MARK {
                    wait.parts[0] = merged_parts.array();
                }
                wait.count = total;
                return;
            }
            let perm = l.perm(merged_lanes);
            let p = wait.first(l, &placed.p, perm);
            let parts = if MARK { merged_parts.array() } else { [0; 8] };
            wait.lines[0] = new_lines.array();
            wait.lanes[0] = new_lanes.array();
            if MARK {
                wait.parts[0] = new_parts.array();
            }
            (wait.count, wait.old) = (total - 8, 0);
            (p, merged_lines, parts)
        };
        self.batch::<FLAT>(&p, batch_lines, page, marks, &parts, 255);
    }

    /// Of eight times eight columns from `first` on, those in which a flat piece
    /// reaches into the view's rows. O(1).
    #[inline(always)]
    fn inside(&self, p: &[L::I; 8], first: i32) -> u32 {
        let l = self.l;
        let from = l.wholes(first) + l.load_wholes(&[0, 8, 16, 24, 32, 40, 48, 56]);
        let one = l.wholes(1);
        let three = l.wholes(3);
        let half = l.wholes(1 << 13);
        let p0_down = p[0].down::<10>();
        let c1 = p[5].without(one);
        let c2 = p[6] * three;
        let ka = from - p0_down - one;
        let va = p[4] + ((((p[7] * ka).down::<3>() + c2) * ka + c1) * ka + half).down::<14>();
        let ba = from.up::<10>();
        let a = p[2].or(p[3].or(va, p[1].above(ba)), ba.above(p[0]));
        let to = from + l.wholes(8);
        let kb = to - p0_down - one;
        let vb = p[4] + ((((p[7] * kb).down::<3>() + c2) * kb + c1) * kb + half).down::<14>();
        let bb = to.up::<10>();
        let b = p[2].or(p[3].or(vb, p[1].above(bb)), bb.above(p[0]));
        // No steeper than a diagonal, it leaves the heights of both by half of what
        // it then still has to go, and a little for the numbers' rounding.
        let (low, high) = (a.min(b), a.max(b));
        let more = l.wholes(4 * ONE + ONE / 16) - (high - low).down::<1>();
        let (top, bottom) = (self.view[1].up::<10>(), self.view[3].up::<10>());
        ((high + more).above(top) & (bottom + more).above(low)).signs()
    }

    /// Draws what still waits. O(1).
    #[inline(always)]
    fn rest<const FLAT: bool>(&self, wait: &mut Waiting, page: &mut Page, marks: &mut Marks) {
        let l = self.l;
        if wait.count > 0 {
            debug_assert!(wait.old == wait.count);
            // SAFETY: `Wide::add` writes all 8 rows of `wait.p` whenever `wait.count > 0`.
            let wp = unsafe { wait.p.assume_init_ref() };
            // A piece of zeros changes nothing in line 0.
            let some = l.wholes(wait.count as i32).above(l.load_wholes(&LANES));
            let lines = l.load_wholes(&wait.lines[0]) & some;
            let parts = if MARK {
                (l.load_wholes(&wait.parts[0]) & some).array()
            } else {
                [0; 8]
            };
            let p = [
                l.load_wholes(&wp[0]) & some,
                l.load_wholes(&wp[1]) & some,
                l.load_wholes(&wp[2]) & some,
                l.load_wholes(&wp[3]) & some,
                l.load_wholes(&wp[4]) & some,
                l.load_wholes(&wp[5]) & some,
                l.load_wholes(&wp[6]) & some,
                l.load_wholes(&wp[7]) & some,
            ];
            self.batch::<FLAT>(&p, lines, page, marks, &parts, 255 >> (8 - wait.count));
        }
    }

    /// Draws eight times as many lines of a piece as are in `n`, from its line
    /// `first` on, all that reach into the view. O(n).
    #[inline(always)]
    fn long<const FLAT: bool>(
        &self,
        p: &[L::I; 8],
        [first, n]: [i32; 2],
        page: &mut Page,
        marks: &mut Marks,
        part: i32,
    ) {
        let l = self.l;
        let mut some = (1u32 << (n >> 3).min(31)) - 1;
        if FLAT && self.part {
            some &= self.inside(p, first);
        }
        if some == 0 {
            return;
        }
        let piece = lanes::make(|k| p[k].array()[0]);
        let linear = piece[6] == 0 && piece[7] == 0;
        let side = usize::from(FLAT);
        let clamp = [self.bounds[side], self.bounds[2 + side]];
        while some != 0 {
            let line = first + 8 * some.trailing_zeros() as i32;
            some &= some - 1;
            let lines = l.wholes(line) + l.load_wholes(&LANES);
            let s = self.step_long(p, &piece, lines, line, clamp, linear);
            self.emit::<FLAT, true>(p, lines, s, page, marks, &[part; 8]);
        }
    }

    /// Evaluates `step` for eight consecutive lines of one piece: shares
    /// `b[0..7] == a[1..8]`, skips quadratic/cubic terms for straight pieces,
    /// and skips division when none of the eight lines crosses a pixel border.
    /// Bit-identical to `step`. O(1).
    #[inline(always)]
    fn step_long(
        &self,
        p: &[L::I; 8],
        piece: &Piece,
        line: L::I,
        line0: i32,
        [least, most]: [L::I; 2],
        linear: bool,
    ) -> Step<L::I> {
        let l = self.l;
        let (zero, one, whole) = (l.wholes(0), l.wholes(1), l.wholes(ONE));
        let interior = (line0 << 10) > piece[0] && ((line0 + 8) << 10) < piece[1];
        let k0 = (piece[0].wrapping_add(ONE)) >> 10;
        let k = line - l.wholes(k0);
        let lower = p[5] & one;
        let c1 = p[5] - lower;
        let half = l.wholes(1 << 13);
        let (from, to) = if interior {
            (zero, whole)
        } else {
            let border = line.up::<10>();
            (p[0].max(border) - border, p[1].min(border + whole) - border)
        };
        let k8 = (line0 + 8).wrapping_sub(k0);
        let c1_s = piece[5] & !1;
        let last_border = (line0 + 8) << 10;
        let (a_raw, b_raw, sag);
        if linear {
            let at = p[4] + (c1 * k + half).down::<14>();
            let a_clamped = if interior {
                at
            } else {
                p[2].or(at, line.up::<10>().above(p[0]))
            };
            let b7 = if interior || piece[1] > last_border {
                piece[4].wrapping_add((c1_s.wrapping_mul(k8).wrapping_add(1 << 13)) >> 14)
            } else {
                piece[3]
            };
            a_raw = a_clamped;
            b_raw = l.same(a_clamped).then(l.same(l.wholes(b7))).bits();
            sag = zero;
        } else {
            let sixth = p[6];
            let c2 = sixth + sixth + sixth;
            let steep = p[7] * k;
            let at = p[4] + (((steep.down::<3>() + c2) * k + c1) * k + half).down::<14>();
            let a_clamped = if interior {
                at
            } else {
                p[2].or(at, line.up::<10>().above(p[0]))
            };
            let b7 = if interior || piece[1] > last_border {
                let v = (piece[7].wrapping_mul(k8) >> 3).wrapping_add(piece[6].wrapping_mul(3));
                let v = v.wrapping_mul(k8).wrapping_add(c1_s).wrapping_mul(k8);
                piece[4].wrapping_add(v.wrapping_add(1 << 13) >> 14)
            } else {
                piece[3]
            };
            a_raw = a_clamped;
            b_raw = l.same(a_clamped).then(l.same(l.wholes(b7))).bits();
            let bend = sixth + (steep + p[7].down::<11>() * (from + to)).down::<3>();
            sag = if interior {
                bend.down::<14>()
            } else {
                let long = to - from;
                ((bend.down::<12>() * long).down::<10>() * long).down::<12>()
            };
        }
        let a = a_raw.max(least).min(most);
        let b = b_raw.max(least).min(most);
        let mean = a + b - sag;
        let m = (mean + mean - sag + l.wholes(2))
            .down::<2>()
            .max(least)
            .min(most);
        l.eval_from_ends([from, to], [a, m, b], sag, one - (lower + lower))
    }

    /// Draws eight waiting steps, each of its own piece. O(1).
    #[inline(always)]
    fn batch<const FLAT: bool>(
        &self,
        p: &[L::I; 8],
        line: L::I,
        page: &mut Page,
        marks: &mut Marks,
        parts: &[i32; 8],
        some: u8,
    ) {
        let side = usize::from(FLAT);
        let s = self
            .l
            .eval_step(p, line, [self.bounds[side], self.bounds[2 + side]], some);
        self.emit::<FLAT, false>(p, line, s, page, marks, parts);
    }

    /// Emits eight evaluated steps into `page` and (when `MARK`) `marks`. O(1).
    #[inline(always)]
    fn emit<const FLAT: bool, const CONTIGUOUS: bool>(
        &self,
        p: &[L::I; 8],
        line: L::I,
        s: Step<L::I>,
        page: &mut Page,
        marks: &mut Marks,
        parts: &[i32; 8],
    ) {
        let l = self.l;
        let (zero, one) = (l.wholes(0), l.wholes(1));
        let at = if FLAT {
            [s.first, line]
        } else {
            [line, s.first]
        };
        let places = at[0] * self.width + at[1] - self.corner;
        let marked = if MARK {
            l.load_wholes(parts).above(zero).signs()
        } else {
            0
        };
        let straddles = self.aside && self.outside(at, 2) != 0;
        let [row, column] = at;
        if !FLAT {
            let changes = s.steep();
            if marked != 0 {
                self.touch::<FLAT>(&s, at, marked, marks, parts, p[5]);
            }
            if straddles {
                page.change(
                    [at[0].array(), at[1].array()],
                    [changes[0].array(), changes[1].array(), changes[2].array()],
                    255,
                );
            } else if s.over.above(zero).signs() == 0 {
                l.change_some(page.image, places, [changes[0], changes[1]], 255);
            } else {
                l.change(page.image, places, changes);
            }
            return;
        }
        let mut two = s.flat();
        let passes = s.over.above(zero).signs();
        if CONTIGUOUS && !straddles && row.equal(l.wholes(row.array()[0])).signs() == 255 {
            let raw_base = places.array()[0];
            let base = raw_base as usize;
            let w = (page.view[2] - page.view[0]) as usize;
            if raw_base >= 0 && base <= page.image.len().saturating_sub(9) {
                if passes != 0 {
                    let mut second = s.flat_second();
                    two = [two[0] - second[0], two[1] - second[1]];
                    let next = row + one;
                    let third = s.over.above(l.wholes(ONE)).signs();
                    if third != 0 {
                        let [a, b] = s.flat_third();
                        second = [second[0] - a, second[1] - b];
                        let at = [(next + one).array(), column.array()];
                        page.change(at, [a.array(), b.array(), [0; 8]], third);
                    }
                    if w <= page.image.len().saturating_sub(9) - base {
                        l.change_row(page.image, base + w, second);
                    } else {
                        l.change_some(page.image, places + self.width, second, passes);
                    }
                }
                l.change_row(page.image, base, two);
                if marked != 0 {
                    self.touch::<FLAT>(&s, at, marked, marks, parts, p[5]);
                }
                return;
            }
        }
        if passes != 0 {
            let mut second = s.flat_second();
            two = [two[0] - second[0], two[1] - second[1]];
            let next = row + one;
            let third = s.over.above(l.wholes(ONE)).signs();
            if third != 0 {
                let [a, b] = s.flat_third();
                second = [second[0] - a, second[1] - b];
                let at = [(next + one).array(), column.array()];
                page.change(at, [a.array(), b.array(), [0; 8]], third);
            }
            if straddles {
                page.change(
                    [next.array(), column.array()],
                    [second[0].array(), second[1].array(), [0; 8]],
                    passes,
                );
            } else {
                l.change_some(page.image, places + self.width, second, passes);
            }
        }
        if straddles {
            page.change(
                [row.array(), column.array()],
                [two[0].array(), two[1].array(), [0; 8]],
                255,
            );
        } else {
            l.change_some(page.image, places, two, 255);
        }
        if marked != 0 {
            self.touch::<FLAT>(&s, at, marked, marks, parts, p[5]);
        }
    }

    /// Those of eight pixels that aren't in the view, a row further down and
    /// `more` columns further on included. O(1).
    #[inline(always)]
    fn outside(&self, [row, column]: [L::I; 2], more: i32) -> u32 {
        let [left, top, right, bottom] = self.view;
        let one = self.l.wholes(1);
        let outside = left.above(column)
            | (column + self.l.wholes(more)).above(right - one)
            | top.above(row)
            | (row + self.l.wholes(more >> 1)).above(bottom - one);
        outside.signs()
    }

    /// Marks the pixels that eight steps touch from those `at` rows and columns on,
    /// those of `parts` that `marked` has a bit for, and keeps the steps if any is to
    /// be marked. O(1).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn touch<const FLAT: bool>(
        &self,
        s: &Step<L::I>,
        mut at: [L::I; 2],
        marked: u32,
        marks: &mut Marks,
        parts: &[i32; 8],
        c1: L::I,
    ) {
        let l = self.l;
        let one = l.wholes(1);
        let axis = usize::from(!FLAT);
        let [left, top, right, bottom] = self.marked;
        // A step touches up to two pixels after its first.
        let mut first = [top, left];
        first[axis] = first[axis] - l.wholes(2);
        let outside = |[row, column]: [L::I; 2], [top, left]: [L::I; 2]| {
            top.above(row) | row.above(bottom) | left.above(column) | column.above(right)
        };
        let marked = marked & !outside(at, first).signs();
        if marked == 0 {
            return;
        }
        let mut places = at[0] * self.marks[0] + at[1] - self.marks[1];
        // However little of it lies in a pixel: settling needs to know where it
        // passes a pixel's side.
        let second = s.over.above(l.wholes(0)).signs();
        let third = s.over.above(l.wholes(ONE)).signs();
        let Packed { across, along } = s.packed();
        let pa = places.array();
        let mut kept = Kept {
            steps: Packed {
                across: across.array(),
                along: along.array(),
            },
            places: lanes::make(|i| pa[i] as u16),
            touched: [0; 3],
            turned: (c1 & one).above(l.wholes(0)).signs() as u8,
            flat: FLAT,
        };
        for (touched, some) in kept.touched.iter_mut().zip([255, second, third]) {
            let some = some & marked;
            if some == 0 {
                break;
            }
            let some = some & !outside(at, [top, left]).signs();
            *touched = some as u8;
            let pixels = places.array();
            for i in bits(some) {
                marks.touch(pixels[i] as usize, parts[i]);
            }
            at[axis] = at[axis] + one;
            places = places + if FLAT { self.marks[0] } else { one };
        }
        marks.keep(kept);
    }
}

impl Page<'_> {
    /// Adds three changes from each of eight pixels on, of which `some` has a
    /// bit. O(1).
    #[cold]
    fn change(&mut self, [row, column]: [[i32; 8]; 2], changes: [[i32; 8]; 3], some: u32) {
        for i in bits(some) {
            self.add([row[i], column[i]], changes.map(|v| v[i]));
        }
    }

    /// Adds changes from a row and column anywhere on. Those right of the view go to
    /// the next row's first column, and those of a step that begins left of it, up to
    /// its first column, to `left`. O(1).
    #[inline(always)]
    fn add<const N: usize>(&mut self, [row, column]: [i32; 2], changes: [i32; N]) {
        let [left, top, right, bottom] = self.view;
        if row < top || row >= bottom {
            return;
        }
        let first = (row - top) * (right - left) - left;
        for (at, change) in (column..).zip(changes) {
            if column < left && at <= left {
                // Steps that pad eight may lie there too, and change nothing.
                if let Some(enters) = self.left.get_mut((row - top) as usize) {
                    *enters = enters.wrapping_add(change);
                }
            } else {
                let pixel = &mut self.image[(first + at.min(right)) as usize];
                *pixel = pixel.wrapping_add(change as i16);
            }
        }
    }

    /// Adds what begins left of the view to its first column, and tells whether that
    /// is no more than `most` in any row. O(r) for r rows.
    pub fn enter(&mut self, most: i32) -> bool {
        let width = (self.view[2] - self.view[0]) as usize;
        let mut sure = true;
        for (change, row) in self.left.iter().zip(self.image.chunks_mut(width)) {
            sure &= change.unsigned_abs() <= most as u32;
            row[0] = row[0].wrapping_add(*change as i16);
        }
        sure
    }
}

/// Marks what a level line runs through, unless it runs between two rows.
/// O(c) for c columns.
fn mark_level(([from, to, y], turned): ([i32; 3], bool), marks: &mut Marks, part: i32) {
    let [left, top, right, bottom] = marks.view;
    let (row, across) = (y >> 10, y & (ONE - 1));
    let columns = (from >> 10).max(left)..((to + ONE - 1) >> 10).min(right);
    if across == 0 || row < top || row >= bottom || columns.is_empty() {
        return;
    }
    let line = Line {
        place: ((row - top) * (right - left) + columns.start - left) as u32,
        from: from.max(columns.start * ONE) - columns.start * ONE,
        to: to.min(columns.end * ONE) - columns.start * ONE,
        across,
        level: true,
        turned,
    };
    marks.line(line, part);
}

/// An upright line: bit for bit what `step` would make of it. O(r)
/// for r rows.
#[inline(always)]
fn upright(
    ([from, to, x], turned): ([i32; 3], bool),
    page: &mut Page,
    marks: &mut Marks,
    part: i32,
) {
    let [left, top, right, bottom] = page.view;
    let (from, to) = (from.max(top * ONE), to.min(bottom * ONE));
    if from >= to {
        return;
    }
    let x = x.max(page.bounds[0] * ONE).min(page.bounds[2] * ONE);
    let column = x >> 10;
    if column < left {
        for row in from >> 10..=(to - 1) >> 10 {
            let long = to.min((row + 1) * ONE) - from.max(row * ONE);
            page.add([row, column], [if turned { -long } else { long }]);
        }
        return;
    }
    let share = (column + 1) * ONE - x;
    let first = (column.min(right) - left) as usize;
    let next = ((column + 1).min(right) - left) as usize;
    let changes = |long: i32| {
        let begun = (share * long + ONE / 2) >> 10;
        let other = long - begun;
        if turned {
            [(-begun) as i16, (-other) as i16]
        } else {
            [begun as i16, other as i16]
        }
    };
    let (row, last) = (from >> 10, (to - 1) >> 10);
    let place = (row - top) * (right - left);
    let image = &mut page.image[place as usize..];
    let mut add = |row: usize, [a, b]: [i16; 2]| {
        let row = row * (right - left) as usize;
        image[row + first] = image[row + first].wrapping_add(a);
        image[row + next] = image[row + next].wrapping_add(b);
    };
    add(0, changes(to.min((row + 1) * ONE) - from));
    if last > row {
        let whole = changes(ONE);
        for between in 1..last - row {
            add(between as usize, whole);
        }
        add((last - row) as usize, changes(to - last * ONE));
    }
    let [left, top, right, bottom] = marks.view;
    let (from, to) = (from.max(top * ONE), to.min(bottom * ONE));
    if part != 0 && column >= left && column < right && from < to {
        let row = from >> 10;
        let line = Line {
            place: ((row - top) * (right - left) + column - left) as u32,
            from: from - row * ONE,
            to: to - row * ONE,
            across: x - column * ONE,
            level: false,
            turned,
        };
        marks.line(line, part);
    }
}

/// The place across of a piece at the border before `line`, or at its end if
/// that is nearer. O(1).
fn place(p: &Piece, line: i32) -> i32 {
    let [from, to, a, b, c0, c1, c2, c3] = *p;
    if line * ONE <= from {
        return a;
    }
    if line * ONE >= to {
        return b;
    }
    let k = line - (from >> 10) - 1;
    let v = (c3.wrapping_mul(k) >> 3).wrapping_add(c2.wrapping_mul(3));
    let v = v.wrapping_mul(k).wrapping_add(c1 & !1).wrapping_mul(k);
    c0 + (v.wrapping_add(1 << 13) >> 14)
}

/// What a flat piece changes left and right of a view, on its sides. O(1 + r)
/// for r rows that it passes there.
#[cold]
#[inline(never)]
fn aside(p: &Piece, page: &mut Page) {
    let [left, top, right, bottom] = page.view;
    let [_, least, _, most] = page.bounds.map(|v| v * ONE);
    let sign = 1 - 2 * (p[5] & 1);
    let mut along = |from: i32, to: i32, column: i32| {
        let [a, b] = [from, to].map(|line| place(p, line).max(least).min(most));
        for row in (a.min(b) >> 10).max(top)..((a.max(b) + ONE - 1) >> 10).min(bottom) {
            let share = |y: i32| (y - row * ONE).clamp(0, ONE);
            page.add([row, column], [sign * (share(b) - share(a))]);
        }
    };
    let (first, end) = (p[0] >> 10, (p[1] + ONE - 1) >> 10);
    if first < left {
        along(first, end.min(left), left - 1);
    }
    if end > right {
        along(first.max(right), end, right);
    }
}

#[cfg(test)]
mod tests {
    use super::super::Shape;
    use super::super::lanes::Scalar;
    use super::super::trace::Trace;
    use super::*;
    use crate::outline::{Command, IDENTITY};
    use crate::raster::FillRule;

    /// What a closed figure changes in a row adds up to 0, or light would run on
    /// right of it. This one has a flat piece that rises from one row through the
    /// next into a third, in one column.
    #[test]
    fn closes_a_row_that_a_piece_hardly_reaches() {
        let figure = [
            Command::Move([0.0; 2]),
            Command::Cubic(
                [-0.00072752, -0.00026409223],
                [6.0, -6.0],
                [6.272238, -6.2561336],
            ),
            Command::Line([6.270223, -6.2566204]),
            Command::Close,
        ];
        let (mut trace, mut shape) = (Trace::default(), Shape::default());
        trace.set(figure);
        shape.set(&mut trace, &IDENTITY, FillRule::NonZero, usize::MAX);
        let bounds @ [left, top, right, bottom] = shape.bounds;
        // With the pixels right of it that its last changes reach.
        let view = [left, top, right + 3, bottom];
        let (width, height) = ((view[2] - left) as usize, (bottom - top) as usize);
        let mut image = vec![0; width * height + PAST];
        let mut page = Page {
            view,
            bounds,
            image: &mut image,
            left: &mut [],
        };
        let (place, mut bands) = (shape.place(Scalar), Bands::default());
        bands.list(&place, [top, bottom], height, false);
        bands.begin(0);
        draw::<_, false>(Scalar, &place, &mut bands, &mut page, &mut Marks::default());
        for row in image[..width * height].chunks(width) {
            assert_eq!(row.iter().sum::<i16>(), 0, "{row:?}");
        }
    }
}

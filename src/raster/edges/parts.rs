//! Which curves of a figure may lie over one another: they get numbers, and
//! two may do so only where theirs are more than one apart. Nothing here
//! depends on size.

use super::lanes::{self, Floats, Ints, Lanes, VertFloats};
use super::mixed::MOST;
use super::step::Number;
use super::steps::bits;
use super::trace::{Eight, Point, empty_for};
use std::ops::Range;

/// The most curves, and the most contours, that are compared with one another.
/// Of more, each contour has numbers of its own, which rise all along it.
const CURVES: usize = 512;
const CONTOURS: usize = 64;
/// Inline contour capacity for stack arrays in `Parts::sort` and `Parts::group`,
/// avoiding 3 KiB stack zeroing and glibc `memset` on 1..8-contour glyphs.
const SMALL_CONTOURS: usize = 8;

/// The most runs of curves with one number whose boxes are compared.
const RUNS: usize = 64;

/// Least x and y and greatest x and y of nothing, and of the whole plane.
const NOWHERE: [f32; 4] = [
    f32::INFINITY,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NEG_INFINITY,
];
pub const ALL: [f32; 4] = [
    f32::NEG_INFINITY,
    f32::NEG_INFINITY,
    f32::INFINITY,
    f32::INFINITY,
];

/// How often two curves are halved to tell them apart.
const ROUNDS: u32 = 6;

/// What numbering reuses, and its result.
#[derive(Debug, Default)]
pub struct Parts {
    /// The number of each curve, from 1 (clamped at [`MOST`]). None at all if
    /// one would do for all.
    pub numbers: Vec<u16>,
    /// The boxes of the curves, in eights.
    pub(super) boxes: Vec<Boxes>,
    /// Four rows of bytes, a byte of each for each curve and then those of the first
    /// ones again: where the curves' boxes begin on a grid of 255 lines each way, how
    /// far from the least x and y of all their left and their top lie, and from the
    /// greatest their right and their bottom. Two boxes meet if none of these and the
    /// opposite one of the other are more than 254 together.
    grid: Vec<u8>,
    contour: Vec<u8>,
    /// For each curve the one after the last one before it, in its contour, that
    /// it may meet, or 0. None at all if no contour meets itself.
    after: Vec<u32>,
    /// What finding the numbers took, about 100 instructions each.
    pub work: u32,
}

/// The boxes of eight curves: least x and y, and greatest x and y of each.
#[derive(Clone, Copy, Debug)]
pub(super) struct Boxes([[f32; 8]; 4]);

/// A figure's curves in eights, their boxes, and which are a contour's.
#[derive(Clone, Copy)]
struct Curves<'a> {
    eights: &'a [Eight],
    boxes: &'a [Boxes],
    contours: &'a [Range<usize>],
}

/// The control points of a cubic.
type Cubic = [Point; 4];

impl Boxes {
    #[inline(always)]
    fn of<L: Lanes>(l: L, eight: &Eight) -> Boxes {
        let [[ax, ay], [bx, by], [cx, cy], [ex, ey]] = eight.load(l);
        let least = |a: L::F, b: L::F, c: L::F, e: L::F| a.min(e).min(b.min(c)).array();
        let most = |a: L::F, b: L::F, c: L::F, e: L::F| a.max(e).max(b.max(c)).array();
        Boxes([
            least(ax, bx, cx, ex),
            least(ay, by, cy, ey),
            most(ax, bx, cx, ex),
            most(ay, by, cy, ey),
        ])
    }

    /// Those which share more than a side with the next, which is the first of
    /// `next` for the last. O(1).
    #[inline(always)]
    fn turning<L: Lanes>(&self, l: L, next: &Boxes) -> u32 {
        let left = l.load(&self.0[0]);
        let top = l.load(&self.0[1]);
        let right = l.load(&self.0[2]);
        let bottom = l.load(&self.0[3]);
        let x0 = left.then(l.load(&next.0[0]));
        let y0 = top.then(l.load(&next.0[1]));
        let x1 = right.then(l.load(&next.0[2]));
        let y1 = bottom.then(l.load(&next.0[3]));
        let apart = right.at_most(x0) | x1.at_most(left) | bottom.at_most(y0) | y1.at_most(top);
        !apart.signs() & 0xff
    }
}

impl<'a> Curves<'a> {
    #[inline(always)]
    fn cubic(&self, i: usize) -> Cubic {
        self.eights[i / 8].cubic(i % 8)
    }

    #[inline(always)]
    fn box_of(&self, i: usize) -> [f32; 4] {
        let b = &self.boxes[i / 8].0;
        let k = i % 8;
        [b[0][k], b[1][k], b[2][k], b[3][k]]
    }

    /// How often a contour passes the line from a point to the right: downwards
    /// less upwards. O(n) for its n curves.
    #[inline(always)]
    fn passes<L: Lanes>(&self, l: L, [px, py]: Point, contour: &Range<usize>) -> i32 {
        let (x, y) = (l.all(px), l.all(py));
        let mut sum = 0;
        for b in contour.start / 8..contour.end.div_ceil(8) {
            let some = 0xff << contour.start.saturating_sub(8 * b);
            let some = some & 0xff >> (8 * b + 8).saturating_sub(contour.end);
            let left = l.load(&self.boxes[b].0[0]);
            let top = l.load(&self.boxes[b].0[1]);
            let right = l.load(&self.boxes[b].0[2]);
            let bottom = l.load(&self.boxes[b].0[3]);
            let from = y.less(l.load(&self.eights[b].0[1])).signs() as i32;
            let to = y.less(l.load(&self.eights[b].0[7])).signs() as i32;
            let beyond = x.less(left).signs() as i32 & some;
            let down = (to & !from & beyond).count_ones() as i32;
            let up = (from & !to & beyond).count_ones() as i32;
            sum += down - up;
            let around = left.at_most(x) & x.at_most(right) & top.at_most(y) & y.at_most(bottom);
            for i in bits(around.signs() & some as u32) {
                sum += passes([px, py], &self.cubic(8 * b + i), ROUNDS);
            }
        }
        sum
    }
}

/// Twenty times the signed area between each of eight curves and its ends' lines
/// to the origin. O(1).
#[inline(always)]
fn areas<L: Lanes>(l: L, eight: &Eight) -> [f32; 8] {
    let [a, b, c, e] = eight.load(l);
    let cross = |p: [L::F; 2], q: [L::F; 2]| p[0] * q[1] - p[1] * q[0];
    let near = (cross(a, b) + cross(c, e)) * l.all(2.0) + cross(a, c) + cross(b, c) + cross(b, e);
    (near * l.all(3.0) + cross(a, e)).array()
}

/// Puts the boxes of `n` curves, which lie within least x and y and greatest x and y,
/// on a [grid](Parts::grid). O(n).
#[inline(always)]
fn put<L: Lanes>(l: L, grid: &mut Vec<u8>, boxes: &[Boxes], n: usize, [x0, y0, x1, y1]: [f32; 4]) {
    let from = [l.all(x0), l.all(y0)];
    let by = [l.all(254.0 / (x1 - x0)), l.all(254.0 / (y1 - y0))];
    let long = n + n / 2 + 32;
    if grid.len() < 4 * long {
        empty_for(grid, 4 * long);
        grid.resize(4 * long, 0);
    }
    let (upper, lower) = grid[..4 * long].split_at_mut(2 * long);
    let ((a, b), (c, d)) = (upper.split_at_mut(long), lower.split_at_mut(long));
    let mut rows = [a, b, c, d];
    let zero = l.all(0.0);
    let max_f = l.all(254.0);
    let last = l.wholes(254);
    for (at, eight) in boxes.iter().enumerate() {
        let left = ((l.load(&eight.0[0]) - from[0]) * by[0])
            .max(zero)
            .min(max_f)
            .whole();
        let top = ((l.load(&eight.0[1]) - from[1]) * by[1])
            .max(zero)
            .min(max_f)
            .whole();
        let right = ((l.load(&eight.0[2]) - from[0]) * by[0])
            .max(zero)
            .min(max_f)
            .whole();
        let bottom = ((l.load(&eight.0[3]) - from[1]) * by[1])
            .max(zero)
            .min(max_f)
            .whole();
        let bytes = l.narrow([left, top, last - right, last - bottom]);
        for (row, bytes) in rows.iter_mut().zip(bytes) {
            row[8 * at..][..8].copy_from_slice(&bytes);
        }
    }
    for row in rows {
        for at in (0..n / 2).step_by(32) {
            row.copy_within(at..at + 32, n + at);
        }
    }
}

/// Whose curves may meet.
struct Found<'a> {
    /// Each curve's contour; empty when there is only one contour (all are 0).
    of: &'a [u8],
    meets: &'a mut [u64],
    after: &'a mut Vec<u32>,
    /// How often two curves may still be halved.
    work: usize,
}

impl Found<'_> {
    #[inline(always)]
    fn contour_of(&self, i: usize) -> usize {
        if self.of.is_empty() {
            0
        } else {
            usize::from(self.of[i])
        }
    }
}

impl Parts {
    /// The numbers of the `at`th eight curves, 0 where there are none. O(1).
    #[inline(always)]
    pub fn of(&self, at: usize) -> [i32; 8] {
        lanes::make(|i| self.numbers.get(8 * at + i).map_or(0, |&v| i32::from(v)))
    }

    /// Heap bytes currently held by its reusable buffers. O(1).
    pub(crate) fn bytes_kept(&self) -> usize {
        self.numbers.capacity() * std::mem::size_of::<u16>()
            + self.boxes.capacity() * std::mem::size_of::<Boxes>()
            + self.grid.capacity()
            + self.contour.capacity()
            + self.after.capacity() * std::mem::size_of::<u32>()
    }

    /// Forgets the numbers and all that is known of them. O(1).
    pub fn clear(&mut self) {
        self.numbers.clear();
        self.boxes.clear();
        self.work = 0;
    }

    /// Least x and y and greatest x and y, in the outline's units turned by `ways`,
    /// of where two of its curves whose numbers are more than one apart may lie
    /// within a `margin` of each other: of the whole plane if that isn't known.
    /// O(n + r²) for n curves and r runs of them with one number.
    #[inline(never)]
    pub fn crossing<L: Lanes>(&self, l: L, ways: [f32; 4], margin: f32) -> [f32; 4] {
        if self.boxes.is_empty() {
            return ALL;
        }
        l.apart(
            #[inline(always)]
            || {
                // The runs' boxes in eights, and their numbers.
                let one = l.wholes(1);
                let mut boxes = [Boxes(lanes::map(NOWHERE, |v| [v; 8])); RUNS / 8];
                let mut numbers = [0; RUNS];
                let (mut count, mut last) = (0, 0);
                for (i, &number) in self.numbers.iter().enumerate() {
                    let number = u32::from(number);
                    if number == 0 {
                        continue;
                    }
                    if number != last {
                        if count == RUNS {
                            return ALL;
                        }
                        numbers[count] = number as i32;
                        (count, last) = (count + 1, number);
                    }
                    let src = &self.boxes[i / 8];
                    let Boxes(sides) = &mut boxes[(count - 1) / 8];
                    for (k, side) in sides.iter_mut().enumerate() {
                        let (own, side) = (src.0[k][i % 8], &mut side[(count - 1) % 8]);
                        *side = if k < 2 { side.min(own) } else { side.max(own) };
                    }
                }
                // A box turned: each of its ends is one of either side's.
                let [xx, xy, yx, yy] = lanes::map(ways, |way| l.all(way));
                let end =
                    |way: L::F, a: L::F, b: L::F| ((way * a).min(way * b), (way * a).max(way * b));
                for Boxes(sides) in &mut boxes[..count.div_ceil(8)] {
                    let [left, top, right, bottom] = lanes::make(|k| l.load(&sides[k]));
                    let ((x0, x1), (x2, x3)) = (end(xx, left, right), end(yx, top, bottom));
                    let ((y0, y1), (y2, y3)) = (end(xy, left, right), end(yy, top, bottom));
                    *sides = [
                        (x0 + x2).array(),
                        (y0 + y2).array(),
                        (x1 + x3).array(),
                        (y1 + y3).array(),
                    ];
                }
                let [mut left, mut top, mut right, mut bottom] = lanes::map(NOWHERE, |v| l.all(v));
                let margin = l.all(margin);
                for i in 0..count {
                    let src = &boxes[i / 8].0;
                    let lane = i % 8;
                    let own: [_; 4] = lanes::make(|k| l.all(src[k][lane]));
                    let number = l.wholes(numbers[i]);
                    for (others, numbers) in boxes[..=i / 8].iter().zip(numbers.as_chunks().0) {
                        let [x0, y0, x1, y1] = lanes::make(|k| l.load(&others.0[k]));
                        let (x0, y0) = (x0.max(own[0]), y0.max(own[1]));
                        let (x1, y1) = (x1.min(own[2]), y1.min(own[3]));
                        let other = l.load_wholes(numbers);
                        let apart = other.above(number + one)
                            | (number - one).above(other)
                            | other.equal(l.wholes(MOST));
                        // No run has number 0.
                        let some = l.same(apart & other.above(l.wholes(0)));
                        let some = some & (x0 - x1).less(margin) & (y0 - y1).less(margin);
                        if some.signs() == 0 {
                            continue;
                        }
                        (left, top) = (
                            left.min(left.or(x0.min(x1), some)),
                            top.min(top.or(y0.min(y1), some)),
                        );
                        (right, bottom) = (
                            right.max(right.or(x1.max(x0), some)),
                            bottom.max(bottom.or(y1.max(y0), some)),
                        );
                    }
                }
                let least = |v: L::F| v.array().into_iter().fold(f32::INFINITY, f32::min);
                let most = |v: L::F| v.array().into_iter().fold(f32::NEG_INFINITY, f32::max);
                [least(left), least(top), most(right), most(bottom)]
            },
        )
    }

    /// Numbers curves, computing their [`Extent`](super::form::Extent) in the
    /// same pass when `within` is `None`. When `cubics` is false (all curves
    /// are quadratics), skips the non-convex cubic self-crossing check.
    /// O(n²) for n curves, or O(n) for more than [`CURVES`].
    #[inline(always)]
    pub fn number_or_extent<L: Lanes>(
        &mut self,
        l: L,
        eights: &[Eight],
        contours: &[Range<usize>],
        within: Option<super::form::Extent>,
        cubics: bool,
    ) -> super::form::Extent {
        let n = contours.last().map_or(0, |contour| contour.end);
        self.numbers.clear();
        self.after.clear();
        empty_for(&mut self.boxes, eights.len());
        let dst = &mut self.boxes.spare_capacity_mut()[..eights.len()];
        let extent = if let Some(extent) = within {
            for (slot, eight) in dst.iter_mut().zip(eights) {
                slot.write(Boxes::of(l, eight));
            }
            extent
        } else {
            let (least, most) = (l.all(f32::INFINITY), l.all(f32::NEG_INFINITY));
            let [mut left, mut top, mut right, mut bottom] = [least, least, most, most];
            let [mut left1, mut top1, mut right1, mut bottom1] = [least, least, most, most];
            let mut sum = l.all(0.0);
            for (slot, eight) in dst.iter_mut().zip(eights) {
                let [[ax, ay], [bx, by], [cx, cy], [ex, ey]] = eight.load(l);
                (left, top, right, bottom) =
                    (left.min(ax), top.min(ay), right.max(ax), bottom.max(ay));
                (left1, top1) = (left1.min(bx).min(cx), top1.min(by).min(cy));
                (right1, bottom1) = (right1.max(bx).max(cx), bottom1.max(by).max(cy));
                sum = sum + (ax + ay + bx + by) + (cx + cy + ex + ey);
                slot.write(Boxes([
                    ax.min(ex).min(bx.min(cx)).array(),
                    ay.min(ey).min(by.min(cy)).array(),
                    ax.max(ex).max(bx.max(cx)).array(),
                    ay.max(ey).max(by.max(cy)).array(),
                ]));
            }
            let sign = l.all(-0.0);
            let [x0, y0, x1, y1, x2, y2, x3, y3] = l.least([
                left,
                top,
                right ^ sign,
                bottom ^ sign,
                left1,
                top1,
                right1 ^ sign,
                bottom1 ^ sign,
            ]);
            super::form::Extent::new(
                [x0, y0, -x1, -y1],
                [x2, y2, -x3, -y3],
                (sum * l.all(0.0)).equal(l.all(0.0)).signs() == 255,
            )
        };
        // SAFETY: `empty_for` reserved at least `eights.len()` elements and the
        // loop above initialised every slot in `0..eights.len()`.
        unsafe {
            self.boxes.set_len(eights.len());
        }
        let boxes = std::mem::take(&mut self.boxes);
        let curves = Curves {
            eights,
            boxes: &boxes,
            contours,
        };
        self.sort(l, curves, n, extent.all(), cubics);
        self.boxes = boxes;
        extent
    }

    /// [`Parts::number`] of `n` curves with their boxes. O(n²) for n curves, or
    /// O(n) for more than [`CURVES`] curves or [`CONTOURS`] contours.
    #[inline(always)]
    fn sort<L: Lanes>(&mut self, l: L, curves: Curves, n: usize, within: [f32; 4], cubics: bool) {
        let contours = curves.contours;
        let c = contours.len();
        if n <= CURVES && c <= SMALL_CONTOURS {
            if c == 0 {
                return;
            }
            let mut meets = [0u64; SMALL_CONTOURS];
            self.compare(l, curves, n, within, cubics, &mut meets[..c]);
            if c == 1 {
                if meets[0] & 1 != 0 {
                    self.assign_numbers(curves, n, 1, &[0], true);
                }
                return;
            }
            let mut groups = [0u32; SMALL_CONTOURS];
            let mut crossing = 0u64;
            for (i, &mask) in meets[..c].iter().enumerate() {
                crossing |= mask & (1u64 << i);
            }
            Self::group_in::<L, SMALL_CONTOURS>(l, curves, &meets[..c], &mut groups[..c]);
            if crossing == 0 && groups[..c].iter().all(|&group| group == 0) {
                return;
            }
            self.assign_numbers(curves, n, crossing, &groups[..c], true);
            return;
        }
        self.sort_many(l, curves, n, within, cubics);
    }

    /// Cold path of [`Parts::sort`] for outlines with more than
    /// [`SMALL_CONTOURS`] contours or more than [`CURVES`] curves. O(n²) up to
    /// [`CURVES`]/[`CONTOURS`], else O(n).
    #[cold]
    #[inline(never)]
    fn sort_many<L: Lanes>(
        &mut self,
        l: L,
        curves: Curves,
        n: usize,
        within: [f32; 4],
        cubics: bool,
    ) {
        l.apart(
            #[inline(always)]
            || {
                let contours = curves.contours;
                let c = contours.len();
                let compared = n <= CURVES && c <= CONTOURS;
                let mut meets = [0u64; CONTOURS];
                let mut groups = [0u32; CONTOURS];
                let mut crossing = u64::MAX;
                if compared {
                    self.compare(l, curves, n, within, cubics, &mut meets[..c]);
                    crossing = 0;
                    for (i, &mask) in meets[..c].iter().enumerate() {
                        crossing |= mask & (1u64 << i);
                    }
                    if c > 1 {
                        Self::group_in::<L, CONTOURS>(l, curves, &meets[..c], &mut groups[..c]);
                    }
                    if crossing == 0 && groups[..c].iter().all(|&group| group == 0) {
                        return;
                    }
                }
                self.assign_numbers(curves, n, crossing, &groups[..c.min(CONTOURS)], compared);
            },
        );
    }

    /// Populates `self.numbers` from contour group assignments and self-crossing
    /// masks. O(n) for n curves.
    #[cold]
    #[inline(never)]
    fn assign_numbers(
        &mut self,
        curves: Curves,
        n: usize,
        crossing: u64,
        groups: &[u32],
        compared: bool,
    ) {
        empty_for(&mut self.numbers, n);
        self.numbers.resize(n, 0);
        let mut last = if compared {
            groups
                .iter()
                .fold(1, |last, group| last.max(2 * group + 1))
        } else {
            1
        };
        for (i, contour) in curves.contours.iter().enumerate() {
            if crossing >> (i % 64) & 1 == 0 {
                self.numbers[contour.clone()].fill((2 * groups[i] + 1).min(MOST as u32) as u16);
            } else {
                last = self.run(curves, contour.clone(), last + 2);
            }
        }
    }

    /// Finds which contours may meet, others or themselves, and which curves of
    /// one. O(n²).
    #[inline(always)]
    fn compare<L: Lanes>(
        &mut self,
        l: L,
        curves: Curves,
        n: usize,
        within: [f32; 4],
        cubics: bool,
        meets: &mut [u64],
    ) {
        let Curves {
            boxes, contours, ..
        } = curves;
        if n >= 4 {
            put(l, &mut self.grid, boxes, n, within);
        }
        let of: &[u8] = if contours.len() > 1 {
            if self.contour.len() < n + 8 {
                empty_for(&mut self.contour, n + 8);
                self.contour.resize(n + 8, 0);
            }
            for (p, contour) in contours.iter().enumerate() {
                for at in contour.clone().step_by(8) {
                    self.contour[at..at + 8].copy_from_slice(&[p as u8; 8]);
                }
            }
            &self.contour
        } else {
            &[]
        };
        let most = 4 * n + 1024;
        let mut looked = 0;
        let mut found = Found {
            of,
            meets,
            after: &mut self.after,
            work: most,
        };
        if cubics {
            let zero = l.all(0.0);
            for (b, eight) in curves.eights.iter().enumerate() {
                let [[ax, ay], [bx, by], [cx, cy], [ex, ey]] = eight.load(l);
                let (px, py) = (bx - ax, by - ay);
                let (rx, ry) = (cx - bx, cy - by);
                let (qx, qy) = (ex - cx, ey - cy);
                let tx = px.min(rx).min(qx).less(zero) & zero.less(px.max(rx).max(qx));
                let ty = py.min(ry).min(qy).less(zero) & zero.less(py.max(ry).max(qy));
                let both_turns = tx & ty;
                if both_turns.signs() == 0 {
                    continue;
                }
                // Only a non-convex cubic (inflection or loop) that reverses in both
                // axes can create three winding levels inside one pixel; quadratics
                // and convex arcs have constant curvature sign and stay at two levels.
                let d0 = px * ry - py * rx;
                let d1 = px * qy - py * qx;
                let d2 = rx * qy - ry * qx;
                let non_convex = d0.min(d1).min(d2).less(zero) & zero.less(d0.max(d1).max(d2));
                let both = (both_turns & non_convex).signs();
                if both != 0 {
                    for lane in bits(both) {
                        let i = 8 * b + lane;
                        if i < n {
                            let p = found.contour_of(i);
                            found.meet(curves.contours[p].end, [p, p], [i, i]);
                        }
                    }
                }
            }
        }
        for (b, eight) in boxes.iter().enumerate() {
            let turning = eight.turning(l, boxes.get(b + 1).unwrap_or(eight));
            for i in bits(turning).map(|i| 8 * b + i) {
                if i + 1 < n && found.contour_of(i) == found.contour_of(i + 1) {
                    found.joined_overlapping(curves, found.contour_of(i), [i, i + 1]);
                }
            }
        }
        for (p, contour) in contours.iter().enumerate() {
            if contour.len() > 1 {
                found.joined(curves, p, [contour.end - 1, contour.start]);
            }
            // It and the next one after it, the first one after the last.
            if contour.len() < n {
                found.pair(curves, contour.end - 1, contour.end % n);
            }
        }
        if n >= 4 {
            l.near(
                &self.grid[..4 * (n + n / 2 + 32)],
                n,
                #[inline(always)]
                |from, far, mut near| {
                    looked += near.count_ones();
                    while near != 0 {
                        let i = from + near.trailing_zeros() as usize;
                        near &= near - 1;
                        found.pair(curves, i, if i + far < n { i + far } else { i + far - n });
                    }
                },
            );
        }
        self.work = 3 * (most - found.work) as u32 + looked / 2;
    }

    /// Numbers a contour whose curves may meet, from `number` on, and gives the
    /// last. Curves in a row that go one way in x and in y have the same number,
    /// since they never meet. The next ones have the next if one way is common
    /// to all of both, or it is known which of them meet; those that may are two
    /// apart. O(n) for n curves.
    #[cold]
    fn run(&mut self, curves: Curves, contour: Range<usize>, mut number: u32) -> u32 {
        // The ways that those of a number go: right, down, left, and up.
        let mut ways = 0;
        let turns = |ways: u32| ways & ways >> 2;
        for i in contour {
            let cubic = curves.cubic(i);
            let own = cubic.iter().zip(&cubic[1..]).fold(0, |ways, (p, q)| {
                let [right, down] = [q[0] > p[0], q[1] > p[1]].map(u32::from);
                let [left, up] = [q[0] < p[0], q[1] < p[1]].map(u32::from);
                ways | right | down << 1 | left << 2 | up << 3
            });
            let self_cross = if self.after.is_empty() {
                turns(own) == 3
            } else {
                self.after.get(i).copied() == Some(i as u32 + 1)
            };
            if self_cross {
                self.numbers[i] = MOST as u16;
                number += 2;
                ways = 0;
                continue;
            }
            let mut next = number;
            if turns(ways | own) != 0 {
                let known = !self.after.is_empty();
                let far = turns(ways) | turns(own) != 0 || !known && turns(ways | own) == 3;
                next += 1 + u32::from(far);
            }
            if let Some(&after) = self.after.get(i).filter(|&&after| after > 0) {
                let prev = self.numbers[after as usize - 1];
                if prev < MOST as u16 {
                    next = next.max(u32::from(prev) + 2);
                }
            }
            ways = if next > number { own } else { ways | own };
            number = next;
            self.numbers[i] = number.min(MOST as u32) as u16;
        }
        number
    }
}

impl Found<'_> {
    /// Asks whether two curves of a contour, the second going on from the first,
    /// share more than that place. O(1).
    #[inline(always)]
    fn joined(&mut self, curves: Curves, contour: usize, [i, j]: [usize; 2]) {
        let (p, q) = (curves.box_of(i), curves.box_of(j));
        if p[2] <= q[0] || q[2] <= p[0] || p[3] <= q[1] || q[3] <= p[1] {
            return;
        }
        self.joined_overlapping(curves, contour, [i, j]);
    }

    /// [`Found::joined`] when the curves' boxes are already known to share more
    /// than a side. O(1).
    #[inline(always)]
    fn joined_overlapping(&mut self, curves: Curves, contour: usize, [i, j]: [usize; 2]) {
        let own = &curves.contours[contour];
        let (a, b) = (curves.cubic(i), curves.cubic(j));
        if meet_top(&a, &b, [true, own.len() == 2], &mut self.work) {
            self.meet(own.end, [contour; 2], [i.min(j), i.max(j)]);
        }
    }

    /// Asks whether two curves meet that don't go on from one another, unless that is
    /// known. O(1).
    #[inline(always)]
    fn pair(&mut self, curves: Curves, i: usize, j: usize) {
        let [i, j] = [i.min(j), i.max(j)];
        let (p, q) = (self.contour_of(i), self.contour_of(j));
        let known = if p == q {
            // Only the last one that a curve may meet counts.
            let after = self.after.get(j).map_or(0, |&after| after as usize);
            let own = &curves.contours[p];
            after > i || i == own.start && j + 1 == own.end
        } else {
            self.meets[p] >> (q % 64) & 1 != 0
        };
        if known || apart(&curves.box_of(i), &curves.box_of(j)) {
            return;
        }
        let (a, b) = (curves.cubic(i), curves.cubic(j));
        if meet_top(&a, &b, [false; 2], &mut self.work) {
            self.meet(curves.contours[q].end, [p, q], [i, j]);
        }
    }

    /// Notes that two curves, the first before the second, of two contours may
    /// meet. Of the second `end` is the end.
    #[cold]
    fn meet(&mut self, end: usize, [p, q]: [usize; 2], [i, j]: [usize; 2]) {
        self.meets[p] |= 1 << q;
        self.meets[q] |= 1 << p;
        if p == q {
            let count = end.max(self.after.len());
            self.after.reserve_exact(count - self.after.len());
            self.after.resize(count, 0);
            self.after[j] = self.after[j].max(i as u32 + 1);
        }
    }
}

impl Parts {
    /// Puts those contours that don't meet themselves into groups, whose numbers
    /// it gives in `groups`: contours of one don't meet, and each lies in none of
    /// the others or in one that runs the other way, so that all windings by a
    /// group alone are 0 or one other. O(c² n) for c contours of n curves.
    #[inline(always)]
    fn group_in<L: Lanes, const CAP: usize>(
        l: L,
        curves: Curves,
        meets: &[u64],
        groups: &mut [u32],
    ) {
        let contours = curves.contours;
        let mut sizes = [0.0f32; CAP];
        let mut cboxes = [NOWHERE; CAP];
        let mut order = [0; CAP];
        let mut own = [0.0; 8];
        for ((contour, size), cbox) in contours.iter().zip(&mut sizes).zip(&mut cboxes) {
            for i in contour.clone() {
                if i % 8 == 0 {
                    own = areas(l, &curves.eights[i / 8]);
                }
                *size += own[i % 8];
                let b = curves.box_of(i);
                cbox[0] = cbox[0].min(b[0]);
                cbox[1] = cbox[1].min(b[1]);
                cbox[2] = cbox[2].max(b[2]);
                cbox[3] = cbox[3].max(b[3]);
            }
        }
        let some = |i: usize| meets[i] >> i & 1 == 0;
        let mut count = 0;
        for i in 0..contours.len() {
            if some(i) {
                order[count] = i;
                count += 1;
            }
        }
        // The greater ones first: what a contour lies in comes before it.
        // Inline insertion sort up to 16 contours stays inside the SIMD kernel
        // without an out-of-line sort call and vzeroupper transition.
        let order = &mut order[..count];
        if count <= 16 {
            for i in 1..count {
                let key = order[i];
                let key_bits = sizes[key].abs().to_bits();
                let mut j = i;
                while j > 0 {
                    let prev = order[j - 1];
                    let prev_bits = sizes[prev].abs().to_bits();
                    if key_bits > prev_bits || (key_bits == prev_bits && key < prev) {
                        order[j] = prev;
                        j -= 1;
                    } else {
                        break;
                    }
                }
                order[j] = key;
            }
        } else {
            order.sort_unstable_by(|&a, &b| {
                sizes[b].abs().total_cmp(&sizes[a].abs()).then(a.cmp(&b))
            });
        }
        let mut group_mask = [0u64; CAP];
        if let Some(&first) = order.first() {
            group_mask[0] = 1u64 << first;
        }
        for at in 1..order.len() {
            let i = order[at];
            let start = curves.cubic(contours[i].start)[0];
            let mut chosen = 0u32;
            loop {
                let g = chosen as usize;
                if meets[i] & group_mask[g] == 0 {
                    let (mut first, mut within) = (None, None);
                    for &j in &order[..at] {
                        if groups[j] != chosen {
                            continue;
                        }
                        first = first.or(Some(j));
                        let cb = cboxes[j];
                        if start[0] >= cb[0]
                            && start[0] <= cb[2]
                            && start[1] >= cb[1]
                            && start[1] <= cb[3]
                            && curves.passes(l, start, &contours[j]) != 0
                        {
                            within = Some(j);
                        }
                    }
                    let same = |j: usize| (sizes[i] < 0.0) == (sizes[j] < 0.0);
                    if within.map_or(first.is_none_or(same), |j| !same(j)) {
                        break;
                    }
                }
                chosen += 1;
            }
            groups[i] = chosen;
            group_mask[chosen as usize] |= 1u64 << i;
        }
    }
}

/// Whether two boxes have no point in common.
fn apart(a: &[f32; 4], b: &[f32; 4]) -> bool {
    a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]
}

/// Least x and y and greatest x and y of a cubic's control points.
fn box_of(cubic: &Cubic) -> [f32; 4] {
    let [mut left, mut top] = cubic[0];
    let [mut right, mut bottom] = cubic[0];
    for [x, y] in &cubic[1..] {
        (left, right) = (left.min(*x), right.max(*x));
        (top, bottom) = (top.min(*y), bottom.max(*y));
    }
    [left, top, right, bottom]
}

fn minus([ax, ay]: Point, [bx, by]: Point) -> Point {
    [ax - bx, ay - by]
}

/// Inline top-level check of [`meet`]: avoids an out-of-line call (and SIMD
/// state transition) when the separating-line or `goes_on` fast test already
/// settles the pair. O(1).
#[inline(always)]
fn meet_top(a: &Cubic, b: &Cubic, joined: [bool; 2], work: &mut usize) -> bool {
    *work = work.saturating_sub(1);
    if *work == 0 {
        return true;
    }
    let side = match joined {
        [false, false] => side(a, b).both(
            #[inline(always)]
            || side(b, a),
        ),
        [true, false] if goes_on_overlapping(a, b) => Side::Beside,
        [false, true] if goes_on_overlapping(b, a) => Side::Beside,
        _ => Side::Unclear,
    };
    match side {
        Side::Beside => false,
        Side::Across => true,
        Side::Unclear => meet_halves(a, b, joined, ROUNDS - 1, work),
    }
}

/// Recursive halving fallback of [`meet`]. O(1) (bounded by `rounds`).
#[cold]
fn meet_halves(a: &Cubic, b: &Cubic, joined: [bool; 2], rounds: u32, work: &mut usize) -> bool {
    let ([a1, a2], [b1, b2]) = (halves(a), halves(b));
    let mut halves = |a: &Cubic, b: &Cubic, joined: [bool; 2]| {
        !apart(&box_of(a), &box_of(b)) && meet(a, b, joined, rounds, work)
    };
    halves(&a1, &b1, [false; 2])
        || halves(&a2, &b2, [false; 2])
        || halves(&a2, &b1, [joined[0], false])
        || halves(&a1, &b2, [false, joined[1]])
}

/// Whether two cubics whose boxes meet may have a point in common, but where one
/// goes on from the other: b from a, or a from b, as `joined` says. They don't
/// if a line parts them, or else their halves. O(1).
fn meet(a: &Cubic, b: &Cubic, joined: [bool; 2], rounds: u32, work: &mut usize) -> bool {
    *work = work.saturating_sub(1);
    if *work == 0 {
        return true;
    }
    let side = match joined {
        [false, false] => side(a, b).both(
            #[inline(always)]
            || side(b, a),
        ),
        [true, false] if goes_on(a, b) => Side::Beside,
        [false, true] if goes_on(b, a) => Side::Beside,
        _ => Side::Unclear,
    };
    match side {
        Side::Beside => return false,
        Side::Across => return true,
        Side::Unclear if rounds == 0 => return true,
        Side::Unclear => {}
    }
    meet_halves(a, b, joined, rounds - 1, work)
}

/// How a cubic lies to the strip along another one's chord that holds that one:
/// beside it, or from one side of it to the other. Two that each cross the
/// other's strip meet.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Beside,
    Across,
    Unclear,
}

impl Side {
    /// What two cubics are to each other, by this and the `other` way round.
    #[inline(always)]
    fn both(self, other: impl FnOnce() -> Side) -> Side {
        match self {
            Side::Beside => self,
            _ => match other() {
                Side::Across => self,
                other => other,
            },
        }
    }
}

/// How a cubic lies to the strip along another one's chord. O(1).
#[inline(always)]
fn side(a: &Cubic, b: &Cubic) -> Side {
    let [x, y] = minus(a[3], a[0]);
    let height = |p: Point| {
        let [right, down] = minus(p, a[0]);
        right * y - down * x
    };
    let own = [height(a[1]), height(a[2])];
    let [low, high] = [own[0].min(own[1]).min(0.0), own[0].max(own[1]).max(0.0)];
    let [b0, b1, b2, b3] = [height(b[0]), height(b[1]), height(b[2]), height(b[3])];
    let (from, to) = (b0.min(b3), b0.max(b3));
    let (least, most) = (from.min(b1.min(b2)), to.max(b1.max(b2)));
    // More than what the products' rounding may make of nothing.
    let some = (high - low + most - least) * 1e-5;
    if least - high > some || low - most > some {
        Side::Beside
    } else if low - from > some && to - high > some {
        Side::Across
    } else {
        Side::Unclear
    }
}

/// Whether b, which starts where a ends, and a have no other point in common,
/// but maybe on a line. O(1).
#[inline(always)]
fn goes_on(a: &Cubic, b: &Cubic) -> bool {
    let (p, q) = (box_of(a), box_of(b));
    if p[2] <= q[0] || q[2] <= p[0] || p[3] <= q[1] || q[3] <= p[1] {
        return true;
    }
    goes_on_overlapping(a, b)
}

/// Whether two joined cubics `a` and `b` (meeting at `at = b[0]`) lie on
/// opposite sides of the line through `at` perpendicular to `up`. O(1).
#[inline(always)]
fn parts_along(a: &Cubic, b: &Cubic, at: Point, up: Point) -> bool {
    let a0 = (a[0][0] - at[0]) * up[0] + (a[0][1] - at[1]) * up[1];
    let a1 = (a[1][0] - at[0]) * up[0] + (a[1][1] - at[1]) * up[1];
    let a2 = (a[2][0] - at[0]) * up[0] + (a[2][1] - at[1]) * up[1];
    let b1 = (b[1][0] - at[0]) * up[0] + (b[1][1] - at[1]) * up[1];
    let b2 = (b[2][0] - at[0]) * up[0] + (b[2][1] - at[1]) * up[1];
    let b3 = (b[3][0] - at[0]) * up[0] + (b[3][1] - at[1]) * up[1];
    if (a0 * 0.0 + a1 * 0.0) + (a2 * 0.0 + b1 * 0.0) + (b2 * 0.0 + b3 * 0.0) != 0.0 {
        return false;
    }
    let amin = a0.min(a1).min(a2).min(0.0);
    let amax = a0.max(a1).max(a2).max(0.0);
    let bmin = b1.min(b2).min(b3).min(0.0);
    let bmax = b1.max(b2).max(b3).max(0.0);
    amax <= 0.0 && bmin >= 0.0 || bmax <= 0.0 && amin >= 0.0
}

#[cold]
#[inline(never)]
fn hypot_cold(x: f32, y: f32) -> f32 {
    x.hypot(y)
}

/// Unit direction of the first non-zero vector among `steps`. O(1).
#[inline(always)]
fn unit_step(steps: [Point; 3]) -> Point {
    let step = if steps[0] != [0.0; 2] {
        steps[0]
    } else if steps[1] != [0.0; 2] {
        steps[1]
    } else {
        steps[2]
    };
    let sq = step[0] * step[0] + step[1] * step[1];
    let long = if sq > 0.0 && sq.is_finite() {
        sq.sqrt()
    } else {
        hypot_cold(step[0], step[1])
    };
    [step[0] / long, step[1] / long]
}

/// Whether b, which starts where a ends, and a (whose boxes are already known
/// to share more than a side) have no other point in common, but maybe on a line.
/// O(1).
#[inline(always)]
fn goes_on_overlapping(a: &Cubic, b: &Cubic) -> bool {
    // The ways that a comes and b goes; a[3] == b[0] == at has height 0.
    let at = b[0];
    // Any nonzero vector defines a scale-invariant separating line through `at`;
    // the incoming step settles smooth joins without a square root or division.
    let fast_a = minus(at, a[2]);
    if fast_a != [0.0; 2] && parts_along(a, b, at, fast_a) {
        return true;
    }
    let from = unit_step([minus(at, a[2]), minus(at, a[1]), minus(at, a[0])]);
    let to = unit_step([minus(b[1], at), minus(b[2], at), minus(b[3], at)]);
    // A line across both ways parts them, or one between them.
    let between = [to[1] - from[1], from[0] - to[0]];
    parts_along(a, b, at, [from[0] + to[0], from[1] + to[1]]) || parts_along(a, b, at, between)
}

/// A cubic's halves.
pub fn halves(&[a, b, c, e]: &Cubic) -> [Cubic; 2] {
    let middle = |a: Point, b: Point| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
    let (ab, bc, ce) = (middle(a, b), middle(b, c), middle(c, e));
    let (abc, bce) = (middle(ab, bc), middle(bc, ce));
    let m = middle(abc, bce);
    [[a, ab, abc, m], [m, bce, ce, e]]
}

/// How often a cubic passes the line from a point to the right: downwards less
/// upwards. O(1).
fn passes(at: Point, cubic: &Cubic, rounds: u32) -> i32 {
    let [left, top, right, bottom] = box_of(cubic);
    if at[1] < top || at[1] > bottom || at[0] > right {
        return 0;
    }
    if at[0] < left || rounds == 0 {
        let below = |p: Point| i32::from(p[1] > at[1]);
        return below(cubic[3]) - below(cubic[0]);
    }
    halves(cubic)
        .iter()
        .map(|half| passes(at, half, rounds - 1))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn goes_on_overlapping_is_conservative_on_non_finite_projections() {
        // fast_a = [1e20, 1e20] and from + to ≈ [1.60, 1.15]; a[0] = [3e38, -3e38]
        // yields (+inf) + (-inf) = NaN in both projections, while the other control points
        // appear cleanly separated. Dropping NaN in min/max would falsely return true.
        // `between` is non-zero and straddled by a[0] and a[1], so it also returns false.
        let a = [[3e38, -3e38], [-1e20, -1e20], [-1e20, -1e20], [0.0, 0.0]];
        let b = [[0.0, 0.0], [1e20, 0.5e20], [1e20, 0.5e20], [1e20, 0.5e20]];
        assert!(!goes_on_overlapping(&a, &b));
    }
}

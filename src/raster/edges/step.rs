//! What a piece changes in one row or column that it passes: the arithmetic of
//! drawing, written once. It runs in the lanes of every CPU level and builds the
//! GPU's kernel, in the same whole numbers, so all of them draw the same bits.

use super::ONE;
use super::lanes::{make, map};
use std::ops::{Add, BitAnd, Mul, Sub};

/// Whole 32-bit numbers that wrap: one, or one in each lane.
pub trait Number:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + BitAnd<Output = Self>
{
    /// Whether something holds, for each.
    type Test: Copy;

    /// `value` wherever this has a number.
    fn all(self, value: i32) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    /// Times 2ⁿ.
    fn up<const N: i32>(self) -> Self;
    /// Divided by 2ⁿ, rounded down.
    fn down<const N: i32>(self) -> Self;
    /// Itself, from 0 and held at 2²⁴, divided by `other`, from 1 to 2²⁴, and
    /// rounded down.
    fn over(self, other: Self) -> Self;
    fn above(self, other: Self) -> Self::Test;
    /// `other` where `test` holds.
    fn or(self, other: Self, test: Self::Test) -> Self;
}

/// What a piece does in one line: in the row or the column between two borders
/// of a pixel, in 1/1.024 pixel.
#[derive(Clone, Copy)]
pub struct Step<N> {
    /// From where to where it goes along the line, from its first border.
    from: N,
    to: N,
    /// Its places across there, and in the middle of the two.
    a: N,
    m: N,
    b: N,
    /// Twice how far its mean lies below that of its ends.
    sag: N,
    /// The pixel across in which it begins.
    pub first: N,
    /// How far it goes past that pixel: above 0 where it reaches the second, and
    /// above a pixel where it reaches the third.
    pub over: N,
    /// The border after its first pixel.
    next: N,
    /// Four times its mean, and four times the mean of what lies past `next`: above
    /// 0 where that is enough to count.
    mean: N,
    pub past: N,
    /// How the winding right of it or above it differs, 1 or -1.
    sign: N,
}

/// The place across of a piece at the border before `line`, or at its end if that is
/// nearer, as [`step`] has it. O(1).
#[inline(always)]
pub fn place<N: Number>(p: &[N; 8], line: N) -> N {
    let border = line.up::<10>();
    let k = line - (p[0] + line.all(ONE)).down::<10>();
    let c1 = p[5] - (p[5] & line.all(1));
    let bend = (p[7] * k).down::<3>() + p[6] + p[6] + p[6];
    let at = p[4] + ((bend * k + c1) * k + line.all(1 << 13)).down::<14>();
    p[2].or(at, border.above(p[0]))
        .or(p[3], line.all(1).above(p[1] - border))
}

/// What a piece does in the row or column `line`, within the least and the most
/// of its figure's box across. O(1).
#[inline(always)]
pub fn step<N: Number>(p: &[N; 8], line: N, [least, most]: [N; 2]) -> Step<N> {
    let (one, whole) = (line.all(1), line.all(ONE));
    let border = line.up::<10>();
    let next = border + whole;
    let k = line - (p[0] + whole).down::<10>();
    let sixth = p[6];
    let c2 = sixth + sixth + sixth;
    let half = line.all(1 << 13);
    let steep = p[7] * k;
    // Its lowest bit is no part of it.
    let lower = p[5] & one;
    let c1 = p[5] - lower;
    let at = |k: N, steep: N| p[4] + (((steep.down::<3>() + c2) * k + c1) * k + half).down::<14>();
    let a = p[2].or(at(k, steep), border.above(p[0]));
    let b = p[3].or(at(k + one, steep + p[7]), p[1].above(next));
    let (from, to) = (p[0].max(border) - border, p[1].min(next) - border);
    // Twice how far its mean lies below that of its ends. Exact for a cubic: as
    // it bends in the middle of what the line holds.
    let bend = sixth + (steep + p[7].down::<11>() * (from + to)).down::<3>();
    let long = to - from;
    let sag = ((bend.down::<12>() * long).down::<10>() * long).down::<12>();
    // Past the figure's sides it goes along them.
    let [a, b] = map([a, b], |v| v.max(least).min(most));
    // A parabola's middle lies one and a half times as low as its mean.
    let mean = a + b - sag;
    let m = (mean + mean - sag + line.all(2)).down::<2>();
    let m = m.max(least).min(most);
    Step::of([from, to], [a, m, b], sag, one - (lower + lower))
}

/// What settling keeps of a step, in two numbers: everything else follows from them.
#[derive(Clone, Copy, Debug)]
pub struct Packed<V> {
    /// Its places at both ends, across from its first pixel's corner, and what of its
    /// sag that in its middle doesn't tell: a | b << 12 | (4 m + 3 sag − 2 (a + b)) << 24.
    pub across: V,
    /// From where to where it goes, and its place in the middle: from | (to − 1) << 10
    /// | m << 20.
    pub along: V,
}

impl<N: Number> Packed<N> {
    /// The step, from its first pixel's corner, as if no winding right of it or above it
    /// were lower. O(1).
    #[inline(always)]
    pub fn step(self) -> Step<N> {
        let Packed { across, along } = self;
        let (place, part) = (across.all(4095), across.all(1023));
        let [a, b] = [across & place, across.down::<12>() & place];
        let m = along.down::<20>() & place;
        let (from, to) = (along & part, along.down::<10>() & part);
        let thrice = across.down::<24>() + (a + b).up::<1>() - m.up::<2>();
        let sag = (thrice * across.all(21_846) + across.all(1 << 15)).down::<16>();
        let one = across.all(1);
        Step::of([from, to + one], [a, m, b], sag, one)
    }
}

impl Packed<i32> {
    /// Its [points](Step::points), and how far that in the middle lies from halfway
    /// between the others, times 2. O(1).
    #[inline(always)]
    pub fn points(self) -> ([[i32; 2]; 3], i32) {
        let Packed { across, along } = self;
        let [a, b, m] = [across & 4095, across >> 12 & 4095, along >> 20 & 4095];
        let (from, to) = (along & 1023, (along >> 10 & 1023) + 1);
        let bulge = (m + m - a - b).abs();
        ([[from, a], [(from + to) >> 1, m], [to, b]], bulge)
    }
}

impl<N: Number> Step<N> {
    /// Constructs a step from already-evaluated ends, midpoint, sag, and sign,
    /// computing `past` via `make_past` (allowing contiguous CPU batches to skip
    /// division when no lane crosses `next`, bit-identical to [`Step::of`]). O(1).
    #[inline(always)]
    pub(super) fn from_ends(
        [from, to]: [N; 2],
        [a, m, b]: [N; 3],
        sag: N,
        sign: N,
        make_past: impl FnOnce([N; 2], [N; 2], N, N) -> N,
    ) -> Self {
        let whole = a.all(ONE);
        let (low, high) = ([a.min(m), m.min(b)], [a.max(m), m.max(b)]);
        let first = low[0].min(low[1]).down::<10>();
        let next = first.up::<10>() + whole;
        let over = high[0].max(high[1]) - next;
        let past = make_past(low, high, next, sag.down::<2>());
        let mean = a + b - sag;
        Step {
            from,
            to,
            a,
            m,
            b,
            sag,
            first,
            over,
            next,
            mean: mean + mean,
            past,
            sign,
        }
    }

    /// That which goes so far along its line, and there across it. O(1).
    #[inline(always)]
    fn of([from, to]: [N; 2], [a, m, b]: [N; 3], sag: N, sign: N) -> Self {
        Self::from_ends([from, to], [a, m, b], sag, sign, |low, high, next, bend| {
            let (zero, one) = (a.all(0), a.all(1));
            // The products stay under 2²⁴, as no half goes farther than two pixels
            // across.
            let past: [N; 2] = make(
                #[inline(always)]
                |i| {
                    let over = (high[i] - next).max(zero);
                    let wide = (high[i] - low[i]).max(one);
                    let sum = (over + (low[i] - next).max(zero) - bend).max(zero);
                    (over.min(wide) * sum).over(wide)
                },
            );
            past[0] + past[1]
        })
    }

    /// What tells of it. O(1).
    #[inline(always)]
    pub fn packed(&self) -> Packed<N> {
        let one = self.next.all(1);
        let border = self.next - self.next.all(ONE);
        let [a, m, b] = map([self.a, self.m, self.b], |v| v - border);
        // 1/1.024 or two, but where the figure's side holds the middle.
        let rest = self.m.up::<2>() + self.sag - self.mean;
        let rest = rest.max(one.all(-128)).min(one.all(127));
        Packed {
            across: a + b.up::<12>() + rest.up::<24>(),
            along: self.from + (self.to - one).up::<10>() + m.up::<20>(),
        }
    }

    /// Its two ends and the point in the middle, each along the line and across
    /// it, from the corner of its first pixel. O(1).
    #[inline(always)]
    pub fn points(&self) -> [[N; 2]; 3] {
        let border = self.next - self.next.all(ONE);
        let along = [self.from, (self.from + self.to).down::<1>(), self.to];
        let across = [self.a, self.m, self.b].map(|v| v - border);
        std::array::from_fn(|i| [along[i], across[i]])
    }

    /// What a steep piece changes in its row: in the first pixel and the two after
    /// it. O(1).
    #[inline(always)]
    pub fn steep(&self) -> [N; 3] {
        let long = self.to - self.from;
        let round = long.all(1 << 11);
        let light = |share: N| (share * long + round).down::<12>();
        // The share of the row right of it in its first pixel, and in the next.
        let begun = light((self.next.up::<2>() - self.mean + self.past).max(long.all(0)));
        let after = light(self.past);
        [begun, long - after - begun, after].map(|v| v * self.sign)
    }

    /// What a flat piece changes in its column and the one after it, all rows
    /// together. O(1).
    #[inline(always)]
    pub fn flat(&self) -> [N; 2] {
        let border = self.next - self.next.all(ONE);
        self.right_of(
            [self.a - border, self.b - border],
            self.mean - border.up::<2>(),
        )
    }

    /// The part of that from its second row on. O(1).
    #[inline(always)]
    pub fn flat_second(&self) -> [N; 2] {
        let ends = [self.a, self.b].map(|v| (v - self.next).max(v.all(0)));
        self.right_of(ends, self.past)
    }

    /// The part of that in its third row. It reaches there by no more than the
    /// hundredth of a pixel that a piece may rise above one in a column, so all of
    /// that lies at the column's side. O(1).
    #[inline(always)]
    pub fn flat_third(&self) -> [N; 2] {
        let next = self.next + self.next.all(ONE);
        [next - self.a.max(next), self.b.max(next) - next].map(|v| v * self.sign)
    }

    /// What a flat piece changes in each of the rows that it may pass in its column:
    /// there and in the next column. O(1).
    #[inline(always)]
    pub fn flat_rows(&self) -> [[N; 2]; 3] {
        let (all, second, third) = (self.flat(), self.flat_second(), self.flat_third());
        let less = |a: [N; 2], b: [N; 2]| [a[0] - b[0], a[1] - b[1]];
        [less(all, second), less(second, third), third]
    }

    /// The area right of a flat piece in its column and what is left of that for
    /// the next, from its ends and four times its mean, all below one border.
    /// O(1).
    #[inline(always)]
    fn right_of(&self, [a, b]: [N; 2], mean: N) -> [N; 2] {
        let whole = a.all(ONE);
        let ends = ((whole - self.to) * b - (whole - self.from) * a).up::<2>();
        let area = (ends + (self.to - self.from) * mean + a.all(1 << 11)).down::<12>();
        [area, b - a - area].map(|v| v * self.sign)
    }
}

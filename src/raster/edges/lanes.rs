//! Eight numbers at a time, as each CPU level holds them. All levels give
//! the same bits: whole numbers wrap, and floats round to nearest, ties to
//! even, in every operation by itself.

use super::ONE;
use super::cells::Bits;
use super::form::{halve, piece};
use super::pieces::numbers;
use super::step::{Number, Step, step_with};
use super::steps::{PAST, bits};
use std::mem::MaybeUninit;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Sub};

/// Lane-independent float operations shared by 8-lane [`Lanes`] and 4-lane
/// [`Four`] halves.
pub trait VertFloats:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
{
    type I: VertInts;

    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn near(self) -> Self;
    fn sqrt(self) -> Self;
    fn less(self, other: Self) -> Self;
    fn at_most(self, other: Self) -> Self;
    fn equal(self, other: Self) -> Self;
    fn or(self, other: Self, mask: Self) -> Self;
    fn without(self, mask: Self) -> Self;
    fn signs(self) -> u32;
    fn whole(self) -> Self::I;
    fn bits(self) -> Self::I;
}

/// Lane-independent integer operations shared by 8-lane [`Lanes`] and 4-lane
/// [`Four`] halves.
pub trait VertInts: Number + BitOr<Output = Self> {}

/// Minimal lane-independent context for vertical math (`pieces::numbers`,
/// `form::piece`, `form::halve`).
pub trait Vertical: Copy {
    type F: VertFloats<I = Self::I>;
    type I: VertInts;

    fn all(self, value: f32) -> Self::F;
    fn wholes(self, value: i32) -> Self::I;
    fn floats(self, values: Self::I) -> Self::F;
}

/// A CPU level. A value of it proves that the CPU has its instructions.
pub trait Lanes: Vertical<F: Floats<I = Self::I>, I: Ints> {
    /// A prepared lane permutation for [`Lanes::pick_f`] and [`Lanes::pick_i`].
    type Perm: Copy;
    /// Whether an arbitrary 8-lane permute is a single hardware instruction
    /// (true on AVX2, false on 4-wide SSE4.2/NEON and scalar).
    const FAST_PERMUTE: bool = false;

    /// Calls `f` as a function of its own, compiled for the level.
    fn apart<R>(self, f: impl FnOnce() -> R) -> R;
    fn load(self, values: &[f32; 8]) -> Self::F;
    fn load_wholes(self, values: &[i32; 8]) -> Self::I;
    /// Deinterleaves eight `[x, y]` pairs stored across `lo` and `hi` into `[x, y]`.
    #[inline(always)]
    fn deinterleave(self, lo: &[f32; 8], hi: &[f32; 8]) -> [Self::F; 2] {
        let even = self.load_wholes(&[0, 2, 4, 6, 0, 2, 4, 6]);
        let upper = self.same(self.lanes(0xf0));
        let (p, q) = (self.load(lo), self.load(hi));
        let odd = even + self.wholes(1);
        [
            p.pick(even).or(q.pick(even), upper),
            p.pick(odd).or(q.pick(odd), upper),
        ]
    }
    /// Prepares a lane permutation from `lanes` (values 0..8) for repeated picks.
    fn perm(self, lanes: Self::I) -> Self::Perm;
    /// Applies a prepared permutation to floats.
    fn pick_f(self, v: Self::F, perm: Self::Perm) -> Self::F;
    /// Applies a prepared permutation to integers.
    fn pick_i(self, v: Self::I, perm: Self::Perm) -> Self::I;
    /// Names the lanes that `some` has a bit for, from the first, and then any.
    #[inline(always)]
    fn first(self, some: u32) -> Self::I {
        self.load_wholes(&map(FIRST[some as usize % 256], i32::from))
    }
    /// Eight rows as columns.
    fn columns(self, rows: [&[f32; 8]; 8]) -> [Self::F; 8];
    fn whole_columns(self, rows: [&[i32; 8]; 8]) -> [Self::I; 8];
    /// Eight columns as rows.
    fn rows(self, columns: [Self::F; 8]) -> [[f32; 8]; 8];
    fn whole_rows(self, columns: [Self::I; 8]) -> [[i32; 8]; 8];
    /// The floats that have the bits of whole numbers.
    fn same(self, values: Self::I) -> Self::F;
    /// Every bit of the lanes that `some` has a bit for.
    #[inline(always)]
    fn lanes(self, some: u8) -> Self::I {
        let bit = self.load_wholes(&[1, 2, 4, 8, 16, 32, 64, 128]);
        (self.wholes(some.into()) & bit).equal(bit)
    }
    /// The least lane of each, all of them numbers.
    #[inline(always)]
    fn least(self, of: [Self::F; 8]) -> [f32; 8] {
        let rows = self.rows(of);
        let mut best = self.load(&rows[0]);
        for row in &rows[1..] {
            best = best.min(self.load(row));
        }
        best.array()
    }

    /// Four times eight numbers, from 0 to 255, as bytes.
    #[inline(always)]
    fn narrow(self, of: [Self::I; 4]) -> [[u8; 8]; 4] {
        map(of, |v| map(v.array(), |v| v as u8))
    }
    /// For four `rows` of as many bytes, of which the first `n` come again right after
    /// them, gives `found` a place, a distance from 2 to n / 2, and a bit for each of
    /// the 32 columns from the place on, of the first n, whose bytes and those of the
    /// columns so far after them are within 254 together: those of the first row and the
    /// third, of the second and the fourth, and the other way round. O(n²).
    ///
    /// # Panics
    ///
    /// When a row is shorter than n + n / 2 + 32.
    #[inline(always)]
    fn near(self, rows: &[u8], n: usize, mut found: impl FnMut(usize, usize, u32)) {
        let long = rows.len() / 4;
        assert!(long >= n + n / 2 + 32);
        for from in (0..n).step_by(32) {
            for far in 2..=n / 2 {
                let within = |i: usize| {
                    let byte = |row: usize, i: usize| u32::from(rows[row % 4 * long + i]);
                    (0..4).all(|row| byte(row + 2, i) + byte(row, i + far) < 255)
                };
                let near = (from..n.min(from + 32))
                    .map(|i| u32::from(within(i)) << (i - from))
                    .sum();
                if near != 0 {
                    found(from, far, near);
                }
            }
        }
    }

    /// Adds the lanes of three `changes` to the three pixels from each of
    /// eight `places` on, as `i16`. A place that isn't at least `PAST` from
    /// the end of `image` is the last that is.
    fn change(self, image: &mut [i16], places: Self::I, changes: [Self::I; 3]);
    /// The same with two changes, of those lanes that `some` has a bit for.
    fn change_some(self, image: &mut [i16], places: Self::I, changes: [Self::I; 2], some: u32);
    /// Adds `a[k]` to `image[base + k]` and `b[k]` to `image[base + k + 1]` for
    /// `k in 0..8`, where all changes lie within `i16`. Requires `base + 9 <= image.len()`.
    /// O(1).
    #[inline(always)]
    fn change_row(self, image: &mut [i16], base: usize, [a, b]: [Self::I; 2]) {
        let [a, b] = [a.array(), b.array()];
        for k in 0..8 {
            image[base + k] = image[base + k].wrapping_add(a[k] as i16);
            image[base + k + 1] = image[base + k + 1].wrapping_add(b[k] as i16);
        }
    }

    /// Evaluates `step` for eight lanes with a fast zero-crossing skip; [`Four`]
    /// runs 4-lane passes (skipping the upper half when `some & 0xf0 == 0`) so
    /// 16-register CPUs avoid spilling. Bit-identical to [`step`]. O(1).
    #[inline(always)]
    fn eval_step(
        self,
        p: &[Self::I; 8],
        line: Self::I,
        bounds: [Self::I; 2],
        _some: u8,
    ) -> Step<Self::I> {
        let zero = self.wholes(0);
        step_with(
            p,
            line,
            bounds,
            #[inline(always)]
            |low, high, next, bend| {
                if (high[0].max(high[1]) - next).above(zero).signs() == 0 {
                    return zero;
                }
                Step::past_of(low, high, next, bend)
            },
        )
    }

    /// Evaluates `Step::from_ends` with a fast zero-crossing skip for eight lanes;
    /// [`Four`] runs two 4-lane passes to avoid register spilling in `step_long`.
    /// O(1).
    #[inline(always)]
    fn eval_from_ends(
        self,
        ends: [Self::I; 2],
        across: [Self::I; 3],
        sag: Self::I,
        sign: Self::I,
    ) -> Step<Self::I> {
        let zero = self.wholes(0);
        Step::from_ends(
            ends,
            across,
            sag,
            sign,
            #[inline(always)]
            |low, high, next, bend| {
                if (high[0].max(high[1]) - next).above(zero).signs() == 0 {
                    return zero;
                }
                Step::past_of(low, high, next, bend)
            },
        )
    }

    /// Evaluates `pieces::numbers` for eight lanes; [`Four`] skips the upper
    /// half when `some & 0xf0 == 0`. O(1).
    #[inline(always)]
    fn eval_numbers(
        self,
        along: [Self::I; 2],
        across: [Self::I; 2],
        slopes: [Self::F; 2],
        _some: u8,
    ) -> [Self::I; 4] {
        numbers(self, along, across, slopes)
    }

    /// Evaluates `form::piece` for eight lanes; [`Four`] skips the upper half
    /// when `some & 0xf0 == 0`. O(1).
    #[inline(always)]
    fn eval_piece(
        self,
        curve: &[Self::F; 8],
        last: Self::F,
        _some: u8,
    ) -> ([Self::F; 6], Self::I, Self::F) {
        piece(self, *curve, last)
    }

    /// Evaluates `form::halve` for `count` compacted lanes (`1..=8`); [`Four`]
    /// skips the upper half when `count <= 4`. O(1).
    #[inline(always)]
    fn eval_halve(
        self,
        curve: &[Self::F; 8],
        chords: Self::F,
        within: &[Self::F; 4],
        _count: u8,
    ) -> [[Self::F; 8]; 2] {
        halve(self, *curve, chords, within)
    }

    /// Turns changes into light: each pixel of `out` gets the magnitude of
    /// the sum of `image` up to it, `ONE` for 255, or, `EVEN_ODD`, how far
    /// that is from the nearest even multiple of it. `KEEP` leaves the sums in
    /// the runs of `image` that hold those pixels, and otherwise nothing is left
    /// there. Gives the greatest magnitude of a pixel's sum, or 0 if `EVEN_ODD`.
    /// O(p) for p pixels.
    #[inline(always)]
    fn light<const EVEN_ODD: bool, const KEEP: bool>(
        self,
        image: &mut [[i16; RUN]],
        out: &mut [u8],
    ) -> u16 {
        let (mut sum, mut most) = (0i16, 0);
        for (image, out) in image.iter_mut().zip(out.chunks_mut(RUN)) {
            let changes = *image;
            for (i, change) in changes.into_iter().enumerate() {
                sum = sum.wrapping_add(change);
                image[i] = if KEEP { sum } else { 0 };
                if let Some(out) = out.get_mut(i) {
                    *out = shade::<EVEN_ODD>(sum);
                    most = most.max(if EVEN_ODD { 0 } else { sum.unsigned_abs() });
                }
            }
        }
        most
    }
}

/// The places of the bits that are set in each number, from the lowest.
static FIRST: [[u8; 8]; 256] = {
    let mut out = [[0; 8]; 256];
    let mut some = 0;
    while some < 256 {
        let (mut bit, mut n) = (0, 0);
        while bit < 8 {
            if some >> bit & 1 != 0 {
                out[some][n] = bit as u8;
                n += 1;
            }
            bit += 1;
        }
        some += 1;
    }
    out
};

/// Cyclic right-rotation indices for lane merging: lane `j` reads from
/// `(j + 8 - at) & 7`, moving incoming lanes `0..8-at` to `at..8` and
/// overflow lanes `8-at..8` to `0..at`.
pub(super) const ROT_RIGHT: [[i32; 8]; 8] = [
    [0, 1, 2, 3, 4, 5, 6, 7],
    [7, 0, 1, 2, 3, 4, 5, 6],
    [6, 7, 0, 1, 2, 3, 4, 5],
    [5, 6, 7, 0, 1, 2, 3, 4],
    [4, 5, 6, 7, 0, 1, 2, 3],
    [3, 4, 5, 6, 7, 0, 1, 2],
    [2, 3, 4, 5, 6, 7, 0, 1],
    [1, 2, 3, 4, 5, 6, 7, 0],
];

/// Lane blend mask: `-1` (all bits set) for lanes `>= at`, `0` for lanes `< at`.
pub(super) const FROM_LANE: [[i32; 8]; 8] = [
    [-1, -1, -1, -1, -1, -1, -1, -1],
    [0, -1, -1, -1, -1, -1, -1, -1],
    [0, 0, -1, -1, -1, -1, -1, -1],
    [0, 0, 0, -1, -1, -1, -1, -1],
    [0, 0, 0, 0, -1, -1, -1, -1],
    [0, 0, 0, 0, 0, -1, -1, -1],
    [0, 0, 0, 0, 0, 0, -1, -1],
    [0, 0, 0, 0, 0, 0, 0, -1],
];

/// The pixels that [`Lanes::light`] takes at a time.
pub const RUN: usize = 32;

/// What `f` makes of each place, as `std::array::from_fn` has it. That one is a
/// function of its own in a build for a lower level than the code around it, which
/// this never is. O(N).
#[inline(always)]
pub fn make<T: Copy, const N: usize>(mut f: impl FnMut(usize) -> T) -> [T; N] {
    let mut all = [MaybeUninit::uninit(); N];
    // One call alone, or `f` might become a function too.
    for (i, one) in all.iter_mut().enumerate() {
        one.write(f(i));
    }
    // SAFETY: each is written, and such an array is like one of what they hold.
    unsafe { std::mem::transmute_copy(&all) }
}

/// What `f` makes of each value; see [`make`]. O(N).
#[inline(always)]
pub fn map<T: Copy, U: Copy, const N: usize>(of: [T; N], mut f: impl FnMut(T) -> U) -> [U; N] {
    let mut all = [MaybeUninit::uninit(); N];
    for i in 0..N {
        all[i].write(f(of[i]));
    }
    // SAFETY: each is written, and such an array is like one of what they hold.
    unsafe { std::mem::transmute_copy(&all) }
}

/// The light of a sum. O(1).
#[inline(always)]
pub fn shade<const EVEN_ODD: bool>(sum: i16) -> u8 {
    let sum = if EVEN_ODD {
        let part = sum as u16 & (2 * ONE as u16 - 1);
        part.min(2 * ONE as u16 - part)
    } else {
        sum.unsigned_abs().min(ONE as u16)
    };
    ((u32::from(sum) * 255 + 512) >> 10) as u8
}

/// Eight `f32`. A comparison sets every bit of a lane that it holds for, and
/// none of another.
pub trait Floats: VertFloats<I: Ints> {
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    /// Its lanes but the first, and then the first of `next`.
    fn then(self, next: Self) -> Self;
    /// The last lane of `before`, and then its lanes but the last.
    fn prev(self, before: Self) -> Self;
    /// In each lane that of its own which `lanes` names, from 0 to 7.
    fn pick(self, lanes: Self::I) -> Self;
    fn array(self) -> [f32; 8];
}

/// Eight `i32`, which wrap. A comparison sets every bit of a lane that it holds
/// for, and none of another.
pub trait Ints: Bits<Test = Self> + BitOr<Output = Self> {
    fn equal(self, other: Self) -> Self;
    /// Its bits but those of `mask`.
    fn without(self, mask: Self) -> Self;
    /// In each lane that of its own which `lanes` names, from 0 to 7.
    fn pick(self, lanes: Self) -> Self;
    /// The lanes below 0, the first lane's bit lowest.
    fn signs(self) -> u32;
    fn array(self) -> [i32; 8];
}

impl<T: Ints> VertInts for T {}

/// The level of the build itself.
#[derive(Clone, Copy)]
pub struct Scalar;

/// Eight numbers, one by one.
#[derive(Clone, Copy)]
pub struct Each<T>([T; 8]);

impl<T: Copy> Each<T> {
    #[inline(always)]
    fn zip<U: Copy, R>(self, other: Each<U>, f: impl Fn(T, U) -> R) -> Each<R> {
        Each(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
}

/// Every bit, or none.
#[inline(always)]
fn mask(holds: bool) -> i32 {
    -i32::from(holds)
}

/// Functions of eight lanes and eight more, each by one of two values.
macro_rules! each {
    ($type:ty: $($name:ident $f:expr;)*) => { $(
        #[inline(always)]
        fn $name(self, other: Self) -> Self {
            self.zip::<$type, $type>(other, $f)
        }
    )* };
}
/// Operators of eight lanes, each by a function of two values.
macro_rules! operators {
    ($type:ty: $($operator:ident $name:ident $f:expr;)*) => { $(
        impl $operator for Each<$type> {
            type Output = Self;
            each! { $type: $name $f; }
        }
    )* };
}
operators! { f32:
    Add add |a, b| a + b;
    Sub sub |a, b| a - b;
    Mul mul |a, b| a * b;
    Div div |a, b| a / b;
    BitAnd bitand |a, b| f32::from_bits(a.to_bits() & b.to_bits());
    BitOr bitor |a, b| f32::from_bits(a.to_bits() | b.to_bits());
    BitXor bitxor |a, b| f32::from_bits(a.to_bits() ^ b.to_bits());
}
operators! { i32:
    Add add i32::wrapping_add;
    Sub sub i32::wrapping_sub;
    Mul mul i32::wrapping_mul;
    BitAnd bitand |a, b| a & b;
    BitOr bitor |a, b| a | b;
    BitXor bitxor |a, b| a ^ b;
}

impl VertFloats for Each<f32> {
    type I = Each<i32>;

    each! { f32:
        min |a, b| if a < b { a } else { b };
        max |a, b| if a > b { a } else { b };
        less |a, b| f32::from_bits(mask(a < b) as u32);
        at_most |a, b| f32::from_bits(mask(a <= b) as u32);
        equal |a, b| f32::from_bits(mask(a == b) as u32);
        without |a, b| f32::from_bits(a.to_bits() & !b.to_bits());
    }
    #[inline(always)]
    fn near(self) -> Self {
        Each(self.0.map(f32::round_ties_even))
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Each(self.0.map(f32::sqrt))
    }
    #[inline(always)]
    fn or(self, other: Self, mask: Self) -> Self {
        self.without(mask) | (other & mask)
    }
    #[inline(always)]
    fn signs(self) -> u32 {
        (0..8).map(|i| (self.0[i].to_bits() >> 31) << i).sum()
    }
    #[inline(always)]
    fn whole(self) -> Each<i32> {
        Each(self.0.map(|v| v.round_ties_even() as i32))
    }
    #[inline(always)]
    fn bits(self) -> Each<i32> {
        Each(self.0.map(|v| v.to_bits() as i32))
    }
}

impl Floats for Each<f32> {
    #[inline(always)]
    fn floor(self) -> Self {
        Each(self.0.map(f32::floor))
    }
    #[inline(always)]
    fn ceil(self) -> Self {
        Each(self.0.map(f32::ceil))
    }
    #[inline(always)]
    fn then(self, next: Self) -> Self {
        Each(std::array::from_fn(|i| {
            if i < 7 { self.0[i + 1] } else { next.0[0] }
        }))
    }
    #[inline(always)]
    fn prev(self, before: Self) -> Self {
        Each(std::array::from_fn(|i| {
            if i == 0 { before.0[7] } else { self.0[i - 1] }
        }))
    }
    #[inline(always)]
    fn pick(self, lanes: Each<i32>) -> Self {
        Each(lanes.0.map(|lane| self.0[lane as usize % 8]))
    }
    #[inline(always)]
    fn array(self) -> [f32; 8] {
        self.0
    }
}

impl Number for Each<i32> {
    type Test = Self;

    each! { i32:
        min |a, b| a.min(b);
        max |a, b| a.max(b);
        over |a, b| a.min(1 << 24) / b;
        above |a, b| mask(a > b);
    }
    #[inline(always)]
    fn all(self, value: i32) -> Self {
        Each([value; 8])
    }
    #[inline(always)]
    fn up<const N: i32>(self) -> Self {
        Each(self.0.map(|v| v << N))
    }
    #[inline(always)]
    fn down<const N: i32>(self) -> Self {
        Each(self.0.map(|v| v >> N))
    }
    #[inline(always)]
    fn or(self, other: Self, mask: Self) -> Self {
        self ^ ((self ^ other) & mask)
    }
}

impl Bits for Each<i32> {
    each! { i32:
        up_by |a, b| a.wrapping_shl(b as u32);
    }
    #[inline(always)]
    fn every(self, test: Self) -> Self {
        test
    }
}

impl Ints for Each<i32> {
    each! { i32:
        equal |a, b| mask(a == b);
        without |a, b| a & !b;
    }
    #[inline(always)]
    fn pick(self, lanes: Self) -> Self {
        Each(lanes.0.map(|lane| self.0[lane as usize % 8]))
    }
    #[inline(always)]
    fn signs(self) -> u32 {
        (0..8).map(|i| (self.0[i] as u32 >> 31) << i).sum()
    }
    #[inline(always)]
    fn array(self) -> [i32; 8] {
        self.0
    }
}

/// Eight rows as columns, or columns as rows.
#[inline(always)]
fn turn<T: Copy>(rows: [[T; 8]; 8]) -> [[T; 8]; 8] {
    std::array::from_fn(|i| rows.map(|row| row[i]))
}

impl Vertical for Scalar {
    type F = Each<f32>;
    type I = Each<i32>;

    #[inline(always)]
    fn all(self, value: f32) -> Each<f32> {
        Each([value; 8])
    }
    #[inline(always)]
    fn wholes(self, value: i32) -> Each<i32> {
        Each([value; 8])
    }
    #[inline(always)]
    fn floats(self, values: Each<i32>) -> Each<f32> {
        Each(values.0.map(|v| v as f32))
    }
}

impl Lanes for Scalar {
    type Perm = Each<i32>;

    #[inline(never)]
    fn apart<R>(self, f: impl FnOnce() -> R) -> R {
        f()
    }
    #[inline(always)]
    fn perm(self, lanes: Each<i32>) -> Each<i32> {
        lanes
    }
    #[inline(always)]
    fn pick_f(self, v: Each<f32>, perm: Each<i32>) -> Each<f32> {
        v.pick(perm)
    }
    #[inline(always)]
    fn pick_i(self, v: Each<i32>, perm: Each<i32>) -> Each<i32> {
        v.pick(perm)
    }
    #[inline(always)]
    fn load(self, values: &[f32; 8]) -> Each<f32> {
        Each(*values)
    }
    #[inline(always)]
    fn load_wholes(self, values: &[i32; 8]) -> Each<i32> {
        Each(*values)
    }
    #[inline(always)]
    fn columns(self, rows: [&[f32; 8]; 8]) -> [Each<f32>; 8] {
        turn(rows.map(|row| *row)).map(Each)
    }
    #[inline(always)]
    fn whole_columns(self, rows: [&[i32; 8]; 8]) -> [Each<i32>; 8] {
        turn(rows.map(|row| *row)).map(Each)
    }
    #[inline(always)]
    fn rows(self, columns: [Each<f32>; 8]) -> [[f32; 8]; 8] {
        turn(columns.map(|column| column.0))
    }
    #[inline(always)]
    fn whole_rows(self, columns: [Each<i32>; 8]) -> [[i32; 8]; 8] {
        turn(columns.map(|column| column.0))
    }
    #[inline(always)]
    fn same(self, values: Each<i32>) -> Each<f32> {
        Each(values.0.map(|v| f32::from_bits(v as u32)))
    }
    #[inline(always)]
    fn change(self, image: &mut [i16], places: Each<i32>, changes: [Each<i32>; 3]) {
        add(image, places, changes, 255);
    }
    #[inline(always)]
    fn change_some(self, image: &mut [i16], places: Each<i32>, changes: [Each<i32>; 2], some: u32) {
        add(image, places, changes, some);
    }
}

/// [`Lanes::change_some`] with any number of changes, up to [`PAST`].
#[inline(always)]
fn add<const N: usize>(image: &mut [i16], places: Each<i32>, changes: [Each<i32>; N], some: u32) {
    let last = image.len() - PAST;
    for i in bits(some) {
        let place = (places.0[i] as u32 as usize).min(last);
        for (pixel, change) in image[place..].iter_mut().zip(changes) {
            *pixel = pixel.wrapping_add(change.0[i] as i16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
pub use avx2::Avx2;

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
mod four;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
pub use four::Four;

#[cfg(test)]
mod tests;

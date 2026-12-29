//! The cells that a pixel is cut into where no sum tells its light: the
//! arithmetic of settling, written once, as that of [`step()`](super::step::step)
//! is. It runs in the lanes of every CPU level and builds the GPU's kernel.

use super::ONE;
use super::step::Number;
use std::ops::BitXor;

/// The rows that a pixel is settled in, a height apart, from half of that on.
/// Each is one bit for each of 31 cells.
pub const ROWS: usize = 16;
const APART: i32 = ONE / ROWS as i32;
const FIRST: i32 = APART / 2;
const CELLS: i32 = 31;
/// The bits of a cell's winding in a pixel of few touches.
pub const PLANES: usize = 5;
/// The same in any pixel.
pub const DEEP: usize = 24;
/// The windings up to which a sum of 16 bits is sure, if no pixel's touches add more
/// than [`FEW`] in a row. From a pixel to the next it then changes by twice that at
/// most, and one that has passed 32 still shows as more than this.
pub const SURE: i32 = 8;
/// As many touches leave the winding of each cell in 5 bits, if the sum is sure.
pub const FEW: i32 = 31 - SURE;

/// What each row rounds the place of a step up by before it is cut to a cell, in
/// 1/`CELLS` of those in a pixel: spread evenly, so that an upright line is as
/// far right as it is on average.
const MOVES: [i32; 8] = {
    let mut moves = [0; 8];
    let mut row = 0;
    while row < 8 {
        // The bits of its number, turned around.
        moves[row] =
            ((row as i32 & 1) << 9) + ((row as i32 & 2) << 7) + ((row as i32 & 4) << 5) + 64;
        row += 1;
    }
    moves
};

/// Whole 32-bit numbers, or their bits.
pub trait Bits: Number + BitXor<Output = Self> {
    /// Times 2 to the power of `other`, from 0 to 31.
    fn up_by(self, other: Self) -> Self;
    /// Every bit where `test` holds, and none elsewhere.
    #[inline(always)]
    fn every(self, test: Self::Test) -> Self {
        self.all(0).or(self.all(-1), test)
    }
}

/// A single 32-bit number implementing [`Number`] and [`Bits`] for scalar
/// settling without ambiguity against `Ord::min` / `Ord::max` on `i32`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct One(pub i32);

impl std::ops::Add for One {
    type Output = One;
    #[inline(always)]
    fn add(self, other: One) -> One {
        One(self.0.wrapping_add(other.0))
    }
}
impl std::ops::Sub for One {
    type Output = One;
    #[inline(always)]
    fn sub(self, other: One) -> One {
        One(self.0.wrapping_sub(other.0))
    }
}
impl std::ops::Mul for One {
    type Output = One;
    #[inline(always)]
    fn mul(self, other: One) -> One {
        One(self.0.wrapping_mul(other.0))
    }
}
impl std::ops::BitAnd for One {
    type Output = One;
    #[inline(always)]
    fn bitand(self, other: One) -> One {
        One(self.0 & other.0)
    }
}
impl BitXor for One {
    type Output = One;
    #[inline(always)]
    fn bitxor(self, other: One) -> One {
        One(self.0 ^ other.0)
    }
}

impl Number for One {
    type Test = One;

    #[inline(always)]
    fn all(self, value: i32) -> One {
        One(value)
    }
    #[inline(always)]
    fn min(self, other: One) -> One {
        One(self.0.min(other.0))
    }
    #[inline(always)]
    fn max(self, other: One) -> One {
        One(self.0.max(other.0))
    }
    #[inline(always)]
    fn up<const N: i32>(self) -> One {
        One(self.0 << N)
    }
    #[inline(always)]
    fn down<const N: i32>(self) -> One {
        One(self.0 >> N)
    }
    #[inline(always)]
    fn over(self, other: One) -> One {
        One(self.0.min(1 << 24) / other.0)
    }
    #[inline(always)]
    fn above(self, other: One) -> One {
        One(-i32::from(self.0 > other.0))
    }
    #[inline(always)]
    fn or(self, other: One, mask: One) -> One {
        One(self.0 ^ ((self.0 ^ other.0) & mask.0))
    }
}

impl Bits for One {
    #[inline(always)]
    fn up_by(self, other: One) -> One {
        One(self.0.wrapping_shl(other.0 as u32))
    }
    #[inline(always)]
    fn every(self, test: One) -> One {
        test
    }
}

/// How high the `row`th row lies.
pub const fn height(row: usize) -> i32 {
    FIRST + APART * row as i32
}

/// The `MOVES` offset for `row`.
pub const fn row_move(row: usize) -> i32 {
    MOVES[row % 8]
}

/// The first row at a height or below it, from 0 to [`ROWS`] for one in the
/// pixel. O(1).
#[inline(always)]
pub fn row_from<N: Number>(y: N) -> N {
    const { assert!(APART == 64) };
    (y.max(y.all(0)).min(y.all(ONE)) + y.all(APART - 1 - FIRST)).down::<6>()
}

/// Where the `row`th row's share of a pixel ends: where a step does between its
/// height and the next row's, the first such place being `end`, or else halfway
/// there. O(1).
pub const fn half(row: usize) -> i32 {
    height(row) + APART / 2
}

/// As many of a pixel's rows as a number has lanes.
#[derive(Clone, Copy)]
pub struct Rows<N, const BITS: usize> {
    /// The windings of their cells less those on the pixel's left side: a bit of
    /// each in every plane.
    pub planes: [N; BITS],
    /// The windings there.
    pub left: N,
    /// How much of each row is right of the steps, by the windings they add.
    pub right: N,
    /// The windings that they add in all, if there are planes for more than a few.
    pub net: N,
}

/// Which rows those are.
#[derive(Clone, Copy)]
pub struct Heights<N> {
    height: N,
    moves: N,
}

impl<N: Bits> Heights<N> {
    /// Constructs a block of row heights and rounding moves directly. O(1).
    #[inline(always)]
    pub fn new(height: N, moves: N) -> Self {
        Heights { height, moves }
    }

    /// The rows of a number that `load` makes, given each one's lane by lane, from
    /// the `first` on. O(1).
    #[inline(always)]
    pub fn from(first: usize, load: impl Fn([i32; 8]) -> N) -> Self {
        Heights {
            height: load(std::array::from_fn(|i| height(first + i))),
            moves: load(std::array::from_fn(|i| MOVES[(first + i) % 8])),
        }
    }

    /// The one row of a number, by its own number. O(1).
    pub fn of(row: N) -> Self {
        let turned = |bit: i32, up: N| (row & row.all(bit)) * up;
        Heights {
            height: row * row.all(APART) + row.all(FIRST),
            moves: turned(1, row.all(512))
                + turned(2, row.all(128))
                + turned(4, row.all(32))
                + row.all(64),
        }
    }

    /// Every bit in the rows that a step from height `a` to height `b` passes.
    /// O(1).
    #[inline(always)]
    pub fn passed(&self, a: N, b: N) -> N {
        a.every(a.above(self.height)) ^ a.every(b.above(self.height))
    }
}

impl<N: Bits, const BITS: usize> Rows<N, BITS> {
    pub fn none(zero: N) -> Self {
        Rows {
            planes: [zero; BITS],
            left: zero,
            right: zero,
            net: zero,
        }
    }

    /// Counts that a step comes in from the left at height `y`, or goes there: the
    /// winding above changes by one, down where every bit of `less` is set and up
    /// where none is. O(1).
    #[inline(always)]
    pub fn beside(&mut self, rows: &Heights<N>, y: N, less: N) {
        let above = y.every(y.above(rows.height));
        // Less the one that `above` is as a number, or that less.
        self.left = self.left - ((above ^ less) - less);
    }

    /// Counts a line from `from` through the rows that it `passed`, going `slope`
    /// to the right for each unit down, in 2⁻¹²; `less` says whether the winding
    /// right of it is lower. O(1).
    #[inline(always)]
    pub fn pass(&mut self, rows: &Heights<N>, passed: N, [x, y]: [N; 2], slope: N, less: N) {
        let (zero, one) = (x.all(0), x.all(ONE));
        let way = ((rows.height - y) * slope).down::<12>();
        let place = (x + way).max(zero).min(one);
        let cell = (place * x.all(CELLS) + rows.moves).down::<10>();
        let more = (one - place) & passed;
        self.right = self.right + ((more ^ less) - less);
        if BITS > PLANES {
            self.net = self.net + (((passed & x.all(1)) ^ less) - less);
        }
        let mut cells = passed.up_by(cell);
        for plane in &mut self.planes {
            // Where the bit was set, a winding more is carried on, and where it
            // wasn't, a winding less.
            let own = *plane;
            *plane = own ^ cells;
            cells = cells & (own ^ less);
        }
    }

    /// What its steps tell of the pixel's sum, in 1/1.024 of its rows' `share`: 1.024
    /// times the first number, where they may be too many for one, and the second.
    /// O(1).
    #[inline(always)]
    pub fn known(&self, share: N) -> [N; 2] {
        let right = self.right + self.left.up::<10>();
        if BITS <= PLANES {
            [share.all(0), right * share]
        } else {
            [
                right.down::<10>() * share,
                (right & share.all(ONE - 1)) * share,
            ]
        }
    }

    /// The cells that nothing fills, where the windings are `least` more than the
    /// steps tell: a bit of each, and none elsewhere. O(1).
    #[inline(always)]
    pub fn empty(&self, least: N, even_odd: bool) -> N {
        let zero = least.all(0);
        // The windings in the planes that make none with those on the left.
        let mut other = zero - self.left - least;
        let mut empty = least.all(i32::MAX);
        for plane in &self.planes[..if even_odd { 1 } else { BITS }] {
            empty = empty & (*plane ^ ((other & least.all(1)) - least.all(1)));
            other = other.down::<1>();
        }
        empty
    }
}

/// Light as a byte. O(1).
pub fn shade(light: i32) -> u8 {
    ((light * 255 + ONE / 2) >> 10) as u8
}

/// What a sum of changes fills by itself, in 1/1.024. O(1).
pub fn filled(sum: i32, even_odd: bool) -> i32 {
    if even_odd {
        let part = sum & (2 * ONE - 1);
        part.min(2 * ONE - part)
    } else {
        sum.unsigned_abs().min(ONE as u32) as i32
    }
}

/// 1/1.024 of it, rounded. O(1).
#[inline(always)]
pub fn rounded<N: Number>(v: N) -> N {
    (v + v.all(ONE / 2)).down::<10>()
}

/// The part of a pixel that cells take, which count each as much as its row's share.
/// O(1).
#[inline(always)]
pub fn share<N: Number>(cells: N) -> N {
    (cells + cells.all(CELLS / 2)).over(cells.all(CELLS))
}

/// Whether a pixel has so many windings that its sum and what its steps tell of that
/// may be off by one, by the most that they add in a row, `net`, and its `sum`. O(1).
#[inline(always)]
pub fn many<N: Number>(net: N, sum: N, even_odd: bool) -> N::Test {
    // One of the two is above 0 where that is so.
    let few = net - net.all(FEW);
    let sum = sum.max(sum.all(0) - sum) - sum.all(SURE * ONE);
    few.max(if even_odd { few } else { sum }).above(net.all(0))
}

/// The light of a pixel by its `sum`, that by the windings that its steps tell of,
/// `known`, the two never more than half a winding apart, the windings on its left
/// side, `least`, and by how much of it is `empty`. The sum's own light is kept where
/// that corrects it by less than what is empty or what isn't: it is off as many times
/// as there are windings. O(1).
#[inline(always)]
pub fn light<N: Bits>(sum: N, known: N, least: N, empty: N, even_odd: bool) -> N {
    let (zero, one) = (sum.all(0), sum.all(ONE));
    // Light grows evenly with the windings up to one more or less than `from`: than
    // none, or than those on the left, and if these are odd it then falls.
    let (from, falls) = if even_odd {
        (least.up::<10>(), zero - (least & sum.all(1)))
    } else {
        (zero, zero)
    };
    let turned = |light: N| (light ^ falls) - falls + (one & falls);
    let back = zero.every(from.above(sum));
    let by = |windings: N| ((windings - from) ^ back) - back;
    let own = turned(one - empty);
    // How much more that is than what the cells tell.
    let more = by(known) - own;
    let light = (by(sum) - more).or(own, more.max(zero - more).above(own.min(one - own)));
    turned(light.max(zero).min(one))
}

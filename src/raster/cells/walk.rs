//! Lines to cells. Each piece of a line within one row and one column adds
//! its area, up to the column's right edge, to its own cell, and the rest of
//! its height to the cell right of it.
//!
//! Lines are walked downwards. A piece takes the time T, 256 for a row, and
//! its two ends lie the distance E from the column's right edge together,
//! 256 each for a column; its area is T × E / 2. The path renderer rounds
//! this as [`Level::pieces`] says, with W, T rounded up for the piece in
//! which a line leaves its row and down for every other.
//!
//! Distances are kept to the column edge ahead, in `f64`. What is rounded is
//! a multiple of 2⁻¹⁸ or coarser, as no line is longer than
//! [`MAX_EXTENT`](crate::raster::MAX_EXTENT), and `f64` errs by less than
//! 2⁻³⁴, so distances that are all [`BIAS`] too long round every half up and
//! lose no edge that a line ends on.

use super::level::Level;
use super::{NONE, ROWS, Window};

const BIAS: f64 = 1.0 / (1u64 << 33) as f64;

/// What to add to the area of a piece whose T is whole, to round it as
/// [`Level::pieces`] does: a little less than 1/16.
const WHOLE: f64 = 0.0625 - 1.0 / (1u64 << 23) as f64;

/// The cells from the first to the last that a row of a line writes at once:
/// three columns of a row.
const REACH: usize = 2 * ROWS + 1;

/// The value of an expression for each of a few indices.
macro_rules! each {
    ($i:ident => $value:expr) => {
        std::array::from_fn(|$i| $value)
    };
}

/// Four lines, each where its walk begins.
struct Four {
    /// Columns a row and rows a column, both without sign.
    slope: [f64; 4],
    inverse: [f64; 4],
    /// The distance to the column edge ahead.
    ahead: [f64; 4],
    /// The band, and the cell in it.
    band: [i32; 4],
    at: [i32; 4],
    /// The height in the first row, also in `f64`, what the line moves
    /// across there, and the height below that row.
    rise: [i32; 4],
    height: [f64; 4],
    run: [f64; 4],
    below: [i32; 4],
}

/// The integer nearest to `v`, which is halfway between none. O(1).
#[inline(always)]
fn round(v: f64) -> i32 {
    (v + 1.5 * (1u64 << 52) as f64).to_bits() as i32
}

impl Four {
    /// Moves the start of line `i`, above the window, to the window's first
    /// row; false if the line ends above that. O(1).
    #[cold]
    #[inline(never)]
    fn enter(&mut self, i: usize, leftward: bool) -> bool {
        // The height from the end of the row it begins in.
        let above = -256 * (i64::from(self.band[i] * 8 + (self.at[i] & 7)) + 1);
        if i64::from(self.below[i]) <= above {
            return false;
        }
        let above = above as i32;
        self.ahead[i] -= f64::from(self.rise[i] + above) * self.slope[i];
        self.at[i] &= !7;
        if self.ahead[i] < 0.0 {
            let crossed = (self.ahead[i] * (-1.0 / 256.0)).ceil();
            self.ahead[i] += 256.0 * crossed;
            let cells = ROWS as i32 * crossed as i32;
            self.at[i] += if leftward { -cells } else { cells };
        }
        let below = self.below[i] - above;
        self.band[i] = 0;
        self.rise[i] = below.min(256);
        self.height[i] = f64::from(self.rise[i]);
        self.run[i] = self.height[i] * self.slope[i];
        self.below[i] = below - self.rise[i];
        true
    }
}

impl<L: Level> Window<'_, L> {
    /// Draws the lines of all polylines, as far as the window goes. O(p)
    /// for p points, and as [`Window::walk`].
    #[inline(always)]
    pub fn draw_all(&mut self, ends: &[usize]) {
        let mut start = 0;
        for &end in ends {
            while start + 1 < end {
                let points = &self.points[start..end];
                let last;
                let five = match points.first_chunk::<5>() {
                    Some(five) => five,
                    None => {
                        // Past the end, lines of no height.
                        last = each!(i => points[i.min(points.len() - 1)]);
                        &last
                    }
                };
                let (from, to) = (each!(i => five[i]), each!(i => five[i + 1]));
                self.draw_four(from, to, |i| (start + i) as u32);
                start += 4;
            }
            start = end;
        }
    }

    /// Draws the lines that wait for the window, as far as it goes. O(l) for
    /// l lines, and as [`Window::walk`].
    #[inline(always)]
    pub fn draw_waiting(&mut self) {
        let mut line = self.waiting.first[self.number];
        while line != NONE {
            let mut lines = [NONE; 4];
            let (mut from, mut to) = ([[0; 2]; 4], [[0; 2]; 4]);
            for i in 0..4 {
                if line != NONE {
                    lines[i] = line;
                    from[i] = self.points[line as usize];
                    to[i] = self.points[line as usize + 1];
                    line = self.waiting.next[line as usize];
                }
            }
            self.draw_four(from, to, |i| lines[i]);
        }
    }

    /// Draws four lines, of those that have a height what lies in the
    /// window, and lists each that goes on below it for the next. As
    /// [`Window::walk`].
    #[inline(always)]
    fn draw_four(&mut self, from: [[i32; 2]; 4], to: [[i32; 2]; 4], number: impl Fn(usize) -> u32) {
        let ([x, y], [to_x, to_y]) = (self.level.axes(from), self.level.axes(to));
        // Turned downwards.
        let dx: [i32; 4] = each!(i => to_x[i] - x[i]);
        let dy: [i32; 4] = each!(i => to_y[i] - y[i]);
        let up = dy.map(|dy| dy >> 31);
        let x: [i32; 4] = each!(i => x[i] + (dx[i] & up[i]));
        let y: [i32; 4] = each!(i => y[i] + (dy[i] & up[i]));
        let dx: [i32; 4] = each!(i => (dx[i] ^ up[i]) - up[i]);
        let height: [i32; 4] = each!(i => (dy[i] ^ up[i]) - up[i]);

        let into = x.map(|x| x & 255);
        let ahead: [i32; 4] = each!(i => if dx[i] < 0 { into[i] } else { 256 - into[i] });
        let rise: [i32; 4] = each!(i => (256 - (y[i] & 255)).min(height[i]));
        let row = y.map(|y| (y >> 8) - self.top);
        let [across, down, first, ahead] =
            [dx.map(i32::abs), height, rise, ahead].map(|v| self.level.float(v));
        let slope: [f64; 4] = each!(i => across[i] / down[i]);
        let mut four = Four {
            slope,
            inverse: each!(i => down[i] / across[i]),
            ahead: ahead.map(|ahead| ahead + BIAS),
            band: row.map(|row| row >> 3),
            at: each!(i => ((x[i] >> 8) - self.left) * 8 + (row[i] & 7)),
            rise,
            height: first,
            run: each!(i => first[i] * slope[i]),
            below: each!(i => height[i] - rise[i]),
        };
        for i in 0..4 {
            if height[i] == 0 {
                continue;
            }
            let inside = (four.band[i] as u32 as usize) < self.marks.len();
            if !inside && (four.band[i] >= 0 || !four.enter(i, dx[i] < 0)) {
                continue;
            }
            let goes_on = match (dx[i] < 0, up[i] != 0) {
                (false, false) => self.walk::<false, false>(&four, i),
                (true, false) => self.walk::<true, false>(&four, i),
                (false, true) => self.walk::<false, true>(&four, i),
                (true, true) => self.walk::<true, true>(&four, i),
            };
            if goes_on {
                self.waiting.add(number(i), self.number + 1);
            }
        }
    }

    /// Walks line `i` of `four`, which runs left if `LEFT` and whose area
    /// counts below 0 if `UP`, to its end or the window's; true if it goes
    /// on below. O(r + c) for r rows and c columns of the raster crossed.
    #[inline(always)]
    fn walk<const LEFT: bool, const UP: bool>(&mut self, four: &Four, i: usize) -> bool {
        let (mut at, mut ahead) = (four.at[i] as isize, four.ahead[i]);
        let (mut band, mut first) = (four.band[i] as usize, at);
        let mut cells = &mut self.cells[band * self.pitch..][..self.pitch];
        let (level, inverse) = (self.level, four.inverse[i]);
        let (rise, height, run) = (four.rise[i], four.height[i], four.run[i]);
        (at, ahead) = row::<L, LEFT, UP>(level, cells, at, ahead, rise, height, run, inverse);
        let mut below = four.below[i];
        while below > 0 {
            at += 1;
            if at % ROWS as isize == 0 {
                at -= ROWS as isize;
                self.mark::<LEFT>(band, first, at);
                first = at;
                band += 1;
                if band == self.marks.len() {
                    return true;
                }
                cells = &mut self.cells[band * self.pitch..][..self.pitch];
            }
            let rise = below.min(256);
            below -= rise;
            let height = f64::from(rise);
            let run = height * four.slope[i];
            (at, ahead) = row::<L, LEFT, UP>(level, cells, at, ahead, rise, height, run, inverse);
        }
        self.mark::<LEFT>(band, first, at);
        false
    }

    /// Marks what a line touches in a band, from the column of its first
    /// cell to the one past its last's. O(1).
    #[inline(always)]
    fn mark<const LEFT: bool>(&mut self, band: usize, first: isize, last: isize) {
        if self.marking {
            let (a, b) = if LEFT { (last, first) } else { (first, last) };
            // What lies left of the raster is in its first column.
            let bit = |at: isize| at.clamp(0, self.pitch as isize - 1) as usize >> self.shift;
            let (a, b) = (bit(a), bit(b + ROWS as isize));
            self.marks[band] |= u64::MAX >> (63 - b) & u64::MAX << a;
        }
    }
}

/// From a cell to the next of its row that a line crosses. O(1).
const fn step(left: bool) -> isize {
    let rows = ROWS as isize;
    if left { -rows } else { rows }
}

/// Adds what a line covers in one row, of whose height it takes `rise`, from
/// cell `at` on, `ahead` from its column's edge ahead, moving `run` across;
/// and gives both where it leaves the row. O(c) for c columns of the raster
/// crossed.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn row<L: Level, const LEFT: bool, const UP: bool>(
    level: L,
    cells: &mut [i32],
    mut at: isize,
    ahead: f64,
    rise: i32,
    height: f64,
    run: f64,
    inverse: f64,
) -> (isize, f64) {
    let cover = rise << 8;
    let rest = ahead - run;
    if rest >= 0.0 {
        // It stays in its column.
        let half = height * (ahead + rest) * 0.5;
        let values = if LEFT {
            let right = round(half - WHOLE);
            [cover - right, right]
        } else {
            let area = round(half + WHOLE);
            [area, cover - area]
        };
        add::<UP, 2>(cells, at, values);
        return (at, rest);
    }
    let step = const { step(LEFT) };
    // The columns it crosses whole, and the distance to the last edge it
    // crosses, which is none that it ends on.
    let (mut whole, mut last) = (0, ahead);
    if rest < -256.0 {
        whole = (rest * (-1.0 / 256.0)) as i32;
        last += 256.0 * f64::from(whole);
    }
    // The times at which it crosses the first and the last edge.
    let (first, until) = (ahead * inverse, last * inverse);
    // The areas of the pieces right of the last edge crossed and left of
    // the first, or the other way round.
    let minus = if LEFT {
        [last - run, ahead - 512.0]
    } else {
        [run - last - (512.0 - 2.0 * BIAS), 2.0 * BIAS - ahead]
    };
    let [leaves, enters] = level.pieces(
        [height + inverse * (2.0 * BIAS) - until, first],
        [height - until.floor(), first.floor()],
        minus,
    );
    let full = round(first * 256.0);
    if whole == 0 {
        let (at, a, c) = if LEFT {
            (at + step, leaves, full - enters)
        } else {
            (at, enters, cover - full - leaves)
        };
        add::<UP, 3>(cells, at, [a, cover - a - c, c]);
    } else {
        add::<UP, 2>(cells, at, [enters, full - enters]);
        let full = cross::<LEFT, UP>(cells, at, ahead, inverse, whole);
        at += step * whole as isize;
        add::<UP, 2>(cells, at + step, [leaves, cover - full - leaves]);
    }
    (at + step, last + 256.0 - run)
}

/// Adds the pieces of a row that cross a whole column each, `whole` of them
/// after the piece at cell `at`, `ahead` of which its edge lies; and gives
/// the cover up to the last edge. O(c) for the c columns of them within the
/// raster.
// Inlined, a letter of 16 px costs 10 % more to draw.
#[inline(never)]
fn cross<const LEFT: bool, const UP: bool>(
    cells: &mut [i32],
    mut at: isize,
    mut ahead: f64,
    inverse: f64,
    whole: i32,
) -> i32 {
    let column = inverse * 256.0;
    let area = (round(1024.0 * column) + 4) >> 3;
    let mut full = round(ahead * column);
    // Those before the first in the raster, and those up to the last there.
    let (from, columns) = (at.div_euclid(ROWS as isize), cells.len() / ROWS);
    let past = from as i32 - columns as i32;
    let [before, within] = if LEFT {
        [past, from as i32]
    } else {
        [-1 - from as i32, -1 - past]
    }
    .map(|n| n.clamp(0, whole));
    let step = const { step(LEFT) };
    if before > 0 {
        at += step * before as isize;
        ahead += 256.0 * f64::from(before);
        let next = round(ahead * column);
        add::<UP, 1>(cells, at, [next - full]);
        full = next;
    }
    for _ in before..within {
        at += step;
        ahead += 256.0;
        let next = round(ahead * column);
        add::<UP, 2>(cells, at, [area, next - full - area]);
        full = next;
    }
    if within < whole {
        ahead += 256.0 * f64::from(whole - within);
        let next = round(ahead * column);
        add::<UP, 1>(cells, at + step, [next - full]);
        full = next;
    }
    full
}

/// Adds `values`, or subtracts them if `UP`, to the cells of a row, one a
/// column from cell `at` on: what lies left of the raster to its first
/// column, what lies right of it to none. O(1).
#[inline(always)]
fn add<const UP: bool, const N: usize>(cells: &mut [i32], at: isize, values: [i32; N]) {
    debug_assert!(cells.len() >= REACH);
    if at as usize <= cells.len() - REACH {
        // SAFETY: a band has more than `REACH` cells, so that many follow
        // cell `at`.
        let row = unsafe { &mut *cells.as_mut_ptr().add(at as usize).cast::<[i32; REACH]>() };
        for (i, value) in values.into_iter().enumerate() {
            let cell = &mut row[i * ROWS];
            *cell = if UP {
                cell.wrapping_sub(value)
            } else {
                cell.wrapping_add(value)
            };
        }
    } else {
        add_outside(
            cells,
            at,
            &values.map(|value| if UP { -value } else { value }),
        );
    }
}

/// [`add`] where a cell may lie outside. O(1).
#[cold]
#[inline(never)]
fn add_outside(cells: &mut [i32], at: isize, values: &[i32]) {
    for (at, value) in (at..).step_by(ROWS).zip(values) {
        let at = if at < 0 { at & (ROWS as isize - 1) } else { at };
        if let Some(cell) = cells.get_mut(at as usize) {
            *cell = cell.wrapping_add(*value);
        }
    }
}

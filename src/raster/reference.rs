//! The arithmetic of accumulation and resolution (`docs/design.md`,
//! Rasterisation) in plain steps, for the tests: what the [cells](super::cells)
//! and the [GPU's kernels](super::gpu) must give bit for bit.

use super::{FULL, FillRule, UNIT, Walk};

/// The ends of a line.
pub type Line = [[i32; 2]; 2];

/// A line as it is walked within `rows` rows of cells: from its top to its
/// bottom, from its exact x at the first of the rows it crosses. `None` for a
/// level one, or one outside them. O(1).
pub fn walk([from, to]: Line, rows: u32) -> Option<Walk> {
    let up = to[1] < from[1];
    let ([xa, ya], [xb, yb]) = if up { (to, from) } else { (from, to) };
    let (start_y, end_y) = (ya.max(0), yb.min(rows as i32 * UNIT));
    if start_y >= end_y {
        return None;
    }
    let [dx, dy] = [(xa, xb), (ya, yb)].map(|(a, b)| i64::from(b) - i64::from(a));
    let across = (i64::from(start_y) - i64::from(ya)) * dx;
    Some(Walk {
        xa,
        ya,
        xb,
        yb,
        start_y,
        start_x: xa + across.div_euclid(dy) as i32,
        start_r: across.rem_euclid(dy) as i32,
        end_y,
        tag: if up { Walk::UP } else { 0 },
    })
}

/// `n` / `d` rounded to nearest, halves up.
fn round(n: i64, d: i64) -> i64 {
    (2 * n + d).div_euclid(2 * d)
}

/// Adds the signed areas and covers of `walk` to `cells`, `stride` a row.
///
/// The walk is cut into pieces, one a cell, where it crosses an edge of a row
/// or a column. A point of it is a whole place and a remainder: x + r / dy,
/// and y + s / |dx|. A piece adds its cell the area
///
/// ⌊(4 dY W + r₁ − r₂ − r₃) / 8⌉, r₁ = ⌊4σW / |dx|⌉, r₂ = ⌊4 dY ρ / dy⌉,
/// r₃ = ⌊⌊256σ / |dx|⌋ ⌊256ρ / dy⌋ / 16.384⌉,
///
/// for its whole rise dY, twice the distance W of its whole x from the cell's
/// right edge, the difference σ of its y remainders, and the sum ρ of its x
/// remainders; and the next cell the rest of its cover, which is the
/// difference of its ends' y × 256, each rounded once. A cell left of the
/// first column adds to that column, and one right of the last adds nothing.
/// O(c) for c cells crossed.
pub fn accumulate(walk: &Walk, stride: i32, cells: &mut [i32]) {
    let [xa, ya, xb, yb] = [walk.xa, walk.ya, walk.xb, walk.yb].map(i64::from);
    let [mut x, mut r, mut y, end] =
        [walk.start_x, walk.start_r, walk.start_y, walk.end_y].map(i64::from);
    let (dx, dy, unit) = (xb - xa, yb - ya, i64::from(UNIT));
    let (width, up) = (dx.abs().max(1), walk.tag & Walk::UP != 0);
    if dy == 0 {
        return;
    }
    let (mut s, mut covered) = (0, y * unit);
    let (mut row, mut column) = (y / unit, x.div_euclid(unit));
    loop {
        // The next edge of a row, or that of a column when it comes first.
        let below = ((row + 1) * unit).min(end);
        let across = (below - ya) * dx;
        let (to_x, to_r) = (xa + across.div_euclid(dy), across.rem_euclid(dy));
        let edge = (column + i64::from(dx > 0)) * unit;
        let crosses = if dx > 0 {
            (to_x, to_r) > (edge, 0)
        } else {
            dx < 0 && to_x < edge
        };
        let (to_x, to_r, to_y, to_s) = if crosses {
            let down = (edge - xa).abs() * dy;
            (edge, 0, ya + down / width, down % width)
        } else {
            (to_x, to_r, below, 0)
        };
        let to_cover = to_y * unit + round(to_s * unit, width);
        let (rise, twice) = (to_y - y, 2 * (column + 1) * unit - x - to_x);
        let (sigma, rho) = (to_s - s, r + to_r);
        let r1 = round(4 * sigma * twice, width);
        let r2 = round(4 * rise * rho, dy);
        let r3 = round(
            (unit * sigma).div_euclid(width) * (unit * rho / dy),
            1 << 14,
        );
        let area = round(4 * rise * twice + r1 - r2 - r3, 8);
        let rest = to_cover - covered - area;
        for (column, value) in [(column, area), (column + 1, rest)] {
            if column < i64::from(stride) {
                let cell = row * i64::from(stride) + column.max(0);
                let value = if up { -value } else { value };
                cells[cell as usize] = cells[cell as usize].wrapping_add(value as i32);
            }
        }
        if crosses {
            column += dx.signum();
        } else if below == end {
            return;
        } else {
            row += 1;
        }
        (x, r, y, s, covered) = (to_x, to_r, to_y, to_s, to_cover);
    }
}

/// What a row's sum `sum` fills of a cell under `rule`, of [`FULL`]. O(1).
pub fn fill(sum: i32, rule: FillRule) -> i32 {
    match rule {
        FillRule::NonZero => sum.clamp(-FULL, FULL).abs(),
        FillRule::EvenOdd => {
            let folded = sum.wrapping_abs() & (2 * FULL - 1);
            folded.min(2 * FULL - folded)
        }
    }
}

/// The cells of an image of `width` × `height` pixels, whose lines these
/// `walks` are, and what they cover under `rule`, each row's sum starting from
/// `winding`. O(c + p) for c cells crossed and p pixels.
pub fn draw(
    [width, height]: [u32; 2],
    winding: i32,
    rule: FillRule,
    walks: impl Iterator<Item = Walk>,
) -> (Vec<i32>, Vec<u8>) {
    let mut cells = vec![0; (width * height) as usize];
    for walk in walks {
        accumulate(&walk, width as i32, &mut cells);
    }
    let mut coverage = Vec::with_capacity(cells.len());
    for row in cells.chunks(width.max(1) as usize) {
        let mut sum = winding.wrapping_mul(FULL);
        for cell in row {
            sum = sum.wrapping_add(*cell);
            coverage.push(((fill(sum, rule) * 255 + FULL / 2) / FULL) as u8);
        }
    }
    (cells, coverage)
}

/// The coverage of a `width` × `height` image that `lines` fill under `rule`,
/// wherever they lie. O(l) for l lines, and as for [`draw`].
pub fn rasterize(width: u32, height: u32, rule: FillRule, lines: &[Line]) -> Vec<u8> {
    let walks = lines.iter().filter_map(|&line| walk(line, height));
    draw([width, height], 0, rule, walks).1
}

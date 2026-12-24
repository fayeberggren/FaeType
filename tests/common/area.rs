//! What a raster should cover: the exact area that its lines fill of each
//! pixel, in `f64`, and how far from it integer accumulation may lie. It
//! shares nothing with the rasteriser but the lines.
//!
//! The suites include this file beside their `use faetype::raster`, and the
//! crate's unit tests include it as `crate::test_area`, so `super::raster`
//! is the rasteriser in both.

use super::raster::{FillRule, UNIT};

/// The ends of a line, in raster units.
type Line = [[i32; 2]; 2];

/// The raster pixels a side of a pixel drawn four times as large.
const LARGE: u32 = 4;

/// A line that is not horizontal, in pixels, and what crossing it from the
/// left adds to the winding.
struct Edge {
    top: [f64; 2],
    bottom: [f64; 2],
    winding: i64,
}

impl Edge {
    fn x(&self, y: f64) -> f64 {
        let ([x0, y0], [x1, y1]) = (self.top, self.bottom);
        x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    }
}

/// The area right of a line and left of `x` within a band `height` high,
/// which the line crosses from `x0` to `x1`. O(1).
fn left_of(x0: f64, x1: f64, height: f64, x: f64) -> f64 {
    let (low, high) = (x0.min(x1), x0.max(x1));
    if x <= low {
        0.0
    } else if x >= high {
        height * (x - (x0 + x1) * 0.5)
    } else {
        (x - low) * (x - low) * height / (2.0 * (high - low))
    }
}

/// The area that `lines`, closed contours in raster units, `factor` raster
/// pixels a pixel, fill under `rule` of each pixel of a `width` × `height`
/// image. O(as for [`filled`]).
pub fn exact(lines: &[Line], width: u32, height: u32, rule: FillRule, factor: u32) -> Vec<f64> {
    let scale = 1.0 / (f64::from(UNIT) * f64::from(factor));
    let pixels = |line: &Line| line.map(|end| end.map(|value| f64::from(value) * scale));
    filled(lines.iter().map(pixels), width, height, rule)
}

/// The area that `lines`, closed contours in pixels, fill under `rule` of
/// each pixel of a `width` × `height` image. It cuts the plane into bands at
/// every row's edge, line's end, and crossing. Within one no lines cross, so
/// each two neighbours bound a trapezoid. O(s log s + p + b × (k log k + c))
/// for s lines, p pairs of them at one height, and b bands that k lines and c
/// columns cross.
pub fn filled(
    lines: impl Iterator<Item = [[f64; 2]; 2]>,
    width: u32,
    height: u32,
    rule: FillRule,
) -> Vec<f64> {
    let edge = |[a, b]: [[f64; 2]; 2]| {
        let (top, bottom, winding) = if a[1] < b[1] { (a, b, 1) } else { (b, a, -1) };
        Edge {
            top,
            bottom,
            winding,
        }
    };
    let slanted = lines.filter(|[a, b]| a[1] != b[1]);
    let mut edges: Vec<Edge> = slanted.map(edge).collect();
    edges.sort_by(|a, b| a.top[1].total_cmp(&b.top[1]));
    let mut cuts: Vec<f64> = (0..=height).map(f64::from).collect();
    for (index, a) in edges.iter().enumerate() {
        cuts.extend([a.top[1], a.bottom[1]]);
        let rest = edges[index + 1..].iter();
        for b in rest.take_while(|b| b.top[1] < a.bottom[1]) {
            // They cross where the gap between them changes its sign.
            let (top, bottom) = (b.top[1], a.bottom[1].min(b.bottom[1]));
            let (above, below) = (a.x(top) - b.x(top), a.x(bottom) - b.x(bottom));
            if above * below < 0.0 {
                cuts.push(top + (bottom - top) * above / (above - below));
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    let mut area = vec![0.0; width as usize * height as usize];
    let mut next = edges.iter().peekable();
    let mut band: Vec<&Edge> = Vec::new();
    for cut in cuts.windows(2) {
        let (top, bottom) = (cut[0], cut[1]);
        let middle = (top + bottom) * 0.5;
        while let Some(edge) = next.next_if(|edge| edge.top[1] <= middle) {
            band.push(edge);
        }
        band.retain(|edge| edge.bottom[1] > middle);
        if middle <= 0.0 || middle >= f64::from(height) {
            continue;
        }
        band.sort_by(|a, b| a.x(middle).total_cmp(&b.x(middle)));
        let row = &mut area[middle as usize * width as usize..][..width as usize];
        let mut winding = 0;
        for pair in band.windows(2) {
            winding += pair[0].winding;
            let filled = match rule {
                FillRule::NonZero => winding != 0,
                FillRule::EvenOdd => winding % 2 != 0,
            };
            if !filled {
                continue;
            }
            let [(a0, a1), (b0, b1)] = [pair[0], pair[1]].map(|edge| (edge.x(top), edge.x(bottom)));
            let within =
                |x: f64| left_of(a0, a1, bottom - top, x) - left_of(b0, b1, bottom - top, x);
            let first = a0.min(a1).max(0.0) as usize;
            let last = (b0.max(b1).ceil().max(0.0) as usize).min(row.len());
            for (column, pixel) in row.iter_mut().enumerate().take(last).skip(first) {
                *pixel += within(column as f64 + 1.0) - within(column as f64);
            }
        }
    }
    area
}

/// The cells that `lines` touch, a pixel each at the lines' size, as (row,
/// column, line) in order; a point on the edge between cells touches both.
/// O(c log c) for c of them.
fn touched(lines: &[Line]) -> Vec<(i32, i32, usize)> {
    let unit = f64::from(UNIT);
    let mut touched = Vec::new();
    for (index, &[from, to]) in lines.iter().enumerate() {
        let [a, b] = if from[1] <= to[1] {
            [from, to]
        } else {
            [to, from]
        };
        for row in (a[1] - 1).div_euclid(UNIT)..=b[1].div_euclid(UNIT) {
            let x = |y: i32| {
                let along = f64::from(y - a[1]) / f64::from(b[1] - a[1]);
                f64::from(a[0]) + f64::from(b[0] - a[0]) * along
            };
            let (x0, x1) = if a[1] == b[1] {
                (f64::from(a[0]), f64::from(b[0]))
            } else {
                (x(a[1].max(row * UNIT)), x(b[1].min((row + 1) * UNIT)))
            };
            let left = ((x0.min(x1) - 1e-6) / unit).floor() as i32;
            let right = ((x0.max(x1) + 1e-6) / unit).floor() as i32;
            touched.extend((left..=right).map(|column| (row, column, index)));
        }
    }
    touched.sort_unstable();
    touched
}

/// How a raster drew its lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// As they are: within 1 of 255 in each pixel.
    Whole,
    /// As their union, whose crossings lie on the grid of raster units. So
    /// each line may lie most of a unit off, up to 1 of 255 more in a pixel.
    // Not everything that includes this file has the lines before the union.
    #[allow(dead_code)]
    United,
    /// Four times as large, as the lines are too: 1/16 of a pixel more for
    /// each of its subcells that two lines touch of which neither follows the
    /// other in its contour, which may count area twice.
    Large,
}

impl Drawn {
    /// What each pixel of the `width` × `height` raster of `lines`, closed
    /// contours one after another, may be off by beside 1, of 255. O(c log c +
    /// d²) for c cells that lines touch, d of them the same.
    fn allowance(self, lines: &[Line], width: u32, height: u32) -> Vec<f64> {
        let mut more = vec![0.0; width as usize * height as usize];
        if self == Drawn::Whole {
            return more;
        }
        // The line after each: the next one, or its contour's first.
        let (mut follower, mut first) = (Vec::with_capacity(lines.len()), 0);
        for (index, line) in lines.iter().enumerate() {
            if line[1] == lines[first][0] {
                follower.push(first);
                first = index + 1;
            } else {
                follower.push(index + 1);
            }
        }
        let factor = if self == Drawn::Large { LARGE } else { 1 };
        for cell in touched(lines).chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let [y, x] = [cell[0].0, cell[0].1].map(|at| at.div_euclid(factor as i32));
            if !(0..width as i32).contains(&x) || !(0..height as i32).contains(&y) {
                continue;
            }
            let twice = || {
                cell.iter().enumerate().any(|(place, &(.., a))| {
                    let mut rest = cell[place + 1..].iter();
                    rest.any(|&(.., b)| follower[a] != b && follower[b] != a)
                })
            };
            more[y as usize * width as usize + x as usize] += match self {
                Drawn::Large if twice() => 255.0 / 16.0,
                Drawn::Large => 0.0,
                _ => cell.len() as f64,
            };
        }
        more
    }
}

/// The area that `lines`, closed contours one after another in raster units,
/// fill under `rule` of each pixel, where `coverage`, their `width` ×
/// `height` raster, matches it as far as how it was `drawn` allows
/// ([`Drawn`]). O(as for [`exact`] and [`Drawn::allowance`]).
pub fn compare(
    lines: &[Line],
    [width, height]: [u32; 2],
    rule: FillRule,
    drawn: Drawn,
    coverage: &[u8],
) -> Result<Vec<f64>, String> {
    let factor = if drawn == Drawn::Large { LARGE } else { 1 };
    let exact = exact(lines, width, height, rule, factor);
    let mut allowance = Vec::new();
    for (index, (&byte, &area)) in coverage.iter().zip(&exact).enumerate() {
        let error = (f64::from(byte) - 255.0 * area).abs() - 1e-6;
        if error <= 1.0 {
            continue;
        }
        if allowance.is_empty() {
            allowance = drawn.allowance(lines, width, height);
        }
        let more = allowance[index];
        if error > 1.0 + more {
            return Err(format!(
                "pixel ({}, {}) of {width} × {height}, drawn {drawn:?}, holds {byte} against \
                 {:.2}, {more:.1} more allowed",
                index as u32 % width,
                index as u32 / width,
                255.0 * area
            ));
        }
    }
    Ok(exact)
}

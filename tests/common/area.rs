//! What a raster should cover: the exact area that its lines fill of each
//! pixel, in `f64`. It shares nothing with the rasteriser but the lines.
//!
//! The suites include this file beside their `use faetype::raster`.

use super::raster::FillRule;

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

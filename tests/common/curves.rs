//! The contours of an outline as lines, cut from its curves in `f64` as finely as
//! nobody sees, for the exact area that they fill ([`super::area::filled`]).

use faetype::outline::Command;

/// The furthest that a line lies from its curve, in pixels: under a tenth of a level
/// in a pixel for each curve through it.
pub const CUT: f64 = 1.0 / 4096.0;

pub type Point = [f64; 2];

/// A contour as its points in pixels, and whether it is closed.
pub type Contour = (Vec<Point>, bool);

/// The contours of `commands`, scaled by `scale` and moved by `offset`. A
/// curve becomes as many lines, even in its parameter, as keep each within
/// [`CUT`] of it. O(c + l) for c commands cut to l lines.
pub fn contours(commands: &[Command], scale: [f64; 2], offset: Point) -> Vec<Contour> {
    contours_mapped(commands, |p| {
        [0, 1].map(|axis| f64::from(p[axis]) * scale[axis] + offset[axis])
    })
}

/// The contours of `commands`, each point placed by `place`. O(c + l) for c
/// commands cut to l lines.
pub fn contours_mapped(commands: &[Command], place: impl Fn([f32; 2]) -> Point) -> Vec<Contour> {
    let mut out: Vec<Contour> = Vec::new();
    // How far a curve bends at each of three points in a row.
    let bend =
        |a: Point, b: Point, c: Point| (a[0] - 2.0 * b[0] + c[0]).hypot(a[1] - 2.0 * b[1] + c[1]);
    for &command in commands {
        if let Command::Move(p) = command {
            out.push((vec![place(p)], false));
            continue;
        }
        let (points, closed) = out.last_mut().expect("a contour starts with a move");
        let from = *points.last().unwrap();
        // The steps of a curve whose second derivative is at most `second`.
        let steps = |second: f64| (second / (8.0 * CUT)).sqrt().ceil().clamp(1.0, 4096.0) as usize;
        match command {
            Command::Move(_) => {}
            Command::Line(p) => points.push(place(p)),
            Command::Quad(a, p) => {
                let (a, p) = (place(a), place(p));
                let steps = steps(2.0 * bend(from, a, p));
                points.extend((1..=steps).map(|step| {
                    let t = step as f64 / steps as f64;
                    let u = 1.0 - t;
                    [0, 1].map(|i| u * u * from[i] + 2.0 * u * t * a[i] + t * t * p[i])
                }));
            }
            Command::Cubic(a, b, p) => {
                let (a, b, p) = (place(a), place(b), place(p));
                let steps = steps(6.0 * bend(from, a, b).max(bend(a, b, p)));
                points.extend((1..=steps).map(|step| {
                    let t = step as f64 / steps as f64;
                    let u = 1.0 - t;
                    let weights = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
                    [0, 1].map(|i| {
                        weights[0] * from[i]
                            + weights[1] * a[i]
                            + weights[2] * b[i]
                            + weights[3] * p[i]
                    })
                }));
            }
            Command::Close => *closed = true,
        }
    }
    out
}

/// Appends the sides of the polygon `points` to `out`. O(p) for p points.
pub fn polygon(points: &[Point], out: &mut Vec<[Point; 2]>) {
    let next = points.iter().cycle().skip(1);
    out.extend(points.iter().zip(next).map(|(&a, &b)| [a, b]));
}

/// The sides of `contours`, each closed, as a fill takes them. O(l) for l
/// lines.
pub fn sides(contours: &[Contour]) -> Vec<[Point; 2]> {
    let mut out = Vec::new();
    for (points, _) in contours {
        polygon(points, &mut out);
    }
    out
}

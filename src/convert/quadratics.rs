//! Cubic curves as quadratic ones.
//!
//! A cubic becomes n quadratics of which every two meet halfway between their
//! control points, with one direction: a point that `glyf` leaves out. The
//! first control point lies on the cubic's tangent at its start, and the last
//! on that at its end, so that curves that met smoothly still do.
//!
//! The control points start as those of n equal steps of the cubic's
//! parameter: (3 (c1 + c2) − p0 − p3) / 4 of each piece's own points, but for
//! the two on the tangents. They are fixed sums of the cubic's points, so that
//! they serve each region's part of a variable outline as they do the outline
//! itself. An outline that does not vary has them moved to where the
//! quadratics lie nearest to the cubic by least squares, which takes about a
//! tenth fewer of them.

use std::array::from_fn;

type P = [f64; 2];

/// How far a quadratic outline may lie from the cubic one, in em: half of
/// the unit that most fonts with cubic curves are drawn on, which rounding to
/// that unit moves a point by as well. That is 0,1 px at 200 px per em, and
/// 0,008 px at 16.
pub const TOLERANCE: f64 = 0.5 / 1000.0;

/// How often the control points move. A third time takes away less than one
/// in a hundred.
const ROUNDS: usize = 2;

/// The places of each quadratic that are compared with the cubic.
const SAMPLES: u32 = 8;

/// `a + (b − a) t`.
fn mix(a: P, b: P, t: f64) -> P {
    from_fn(|axis| a[axis] + (b[axis] - a[axis]) * t)
}

fn minus(a: P, b: P) -> P {
    from_fn(|axis| a[axis] - b[axis])
}

fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// The place of the cubic `curve` at `t`, and how fast it moves there. O(1).
fn cubic([p0, c1, c2, p3]: [P; 4], t: f64) -> [P; 2] {
    let (a, b, c) = (mix(p0, c1, t), mix(c1, c2, t), mix(c2, p3, t));
    let (d, e) = (mix(a, b, t), mix(b, c, t));
    [mix(d, e, t), minus(e, d).map(|speed| 3.0 * speed)]
}

/// Control point `at` of `n` quadratics, as `curve`'s equal steps give it.
/// O(1).
fn control(curve: [P; 4], n: usize, at: usize) -> P {
    let [p0, c1, c2, p3] = curve;
    let steps = n as f64;
    let first = mix(p0, c1, 1.5 / steps);
    let last = mix(p3, c2, 1.5 / steps);
    if n == 1 {
        mix(first, last, 0.5)
    } else if at == 0 {
        first
    } else if at == n - 1 {
        last
    } else {
        // The piece's own points: those of its ends, and a third of a step
        // along the curve from each.
        let [from, leaving] = cubic(curve, at as f64 / steps);
        let [to, arriving] = cubic(curve, (at + 1) as f64 / steps);
        from_fn(|axis| {
            let handles = (leaving[axis] - arriving[axis]) / steps;
            (from[axis] + to[axis]) / 2.0 + handles / 4.0
        })
    }
}

/// A place on one of a curve's quadratics.
struct Place {
    /// The quadratic, and how far along it the place is, from 0 to 1.
    piece: usize,
    t: f64,
    /// How far the place lies from one on the cubic near it.
    off: P,
    /// Upright to the cubic there, and 1 long, or 0 where it has no direction.
    normal: P,
}

/// [`SAMPLES`] places on each quadratic of `controls` against `curve`, each
/// compared with where the cubic comes nearest to it, for which one step along
/// the cubic is taken from where the parameter is the same. O(n) for n
/// quadratics.
fn places(curve: [P; 4], controls: &[P]) -> impl Iterator<Item = Place> {
    let last = controls.len() - 1;
    (0..=last).flat_map(move |piece| {
        let own = controls[piece];
        let end = |other: usize| mix(own, controls[other], 0.5);
        let from = if piece == 0 { curve[0] } else { end(piece - 1) };
        let to = if piece == last {
            curve[3]
        } else {
            end(piece + 1)
        };
        (1..=SAMPLES).map(move |sample| {
            let t = f64::from(sample) / f64::from(SAMPLES);
            let place = mix(mix(from, own, t), mix(own, to, t), t);
            let at = (piece as f64 + t) / (last + 1) as f64;
            let [near, speed] = cubic(curve, at);
            let along = dot(minus(place, near), speed) / dot(speed, speed);
            let [near, speed] = if along.is_finite() {
                cubic(curve, (at + along).clamp(0.0, 1.0))
            } else {
                [near, speed]
            };
            let length = speed[0].hypot(speed[1]);
            let upright = [-speed[1], speed[0]].map(|part| part / length);
            Place {
                piece,
                t,
                off: minus(place, near),
                normal: if length > 0.0 { upright } else { [0.0; 2] },
            }
        })
    })
}

/// The directions in which `curve` leaves its start and, seen backwards, its
/// end, each 1 long, or 0 for a curve of one point. O(1).
fn tangents([p0, c1, c2, p3]: [P; 4]) -> [P; 2] {
    let toward = |from: P, others: [P; 3]| {
        let away = others.map(|to| minus(to, from));
        let away = away.into_iter().find(|by| *by != [0.0; 2]);
        away.map_or([0.0; 2], |by| by.map(|part| part / by[0].hypot(by[1])))
    };
    [toward(p0, [c1, c2, p3]), toward(p3, [c2, c1, p0])]
}

/// Whether the quadratics of `controls` keep within `tolerance` of `curve`,
/// and leave its ends as it does: forward, and with the control point there no
/// farther than twice the tolerance from the tangent. O(n).
fn close(curve: [P; 4], controls: &[P], tolerance: f64) -> bool {
    let ends = [
        (curve[0], controls[0]),
        (curve[3], controls[controls.len() - 1]),
    ];
    let leaves = ends
        .iter()
        .zip(tangents(curve))
        .all(|(&(end, control), tangent)| {
            let by = minus(control, end);
            let aside = (by[0] * tangent[1] - by[1] * tangent[0]).abs();
            dot(by, tangent) >= 0.0 && aside <= 2.0 * tolerance
        });
    leaves && places(curve, controls).all(|place| place.off[0].hypot(place.off[1]) <= tolerance)
}

/// Moves `controls` to where the places of their quadratics lie nearest to
/// `curve` by least squares, each place keeping where it is compared, and the
/// first and the last control point keeping to the tangents. O(n): each place
/// hangs on three control points, so that each unknown meets five others.
fn settle(curve: [P; 4], controls: &mut [P]) {
    // Two unknowns for each control point, and for one before the first and
    // one after the last, which stay 0. A row has its own term and the five
    // after it.
    let count = 2 * (controls.len() + 2);
    let mut rows = vec![[0.0; 6]; count + 5];
    let mut sums = vec![0.0; count + 5];
    let mut add = |first: usize, terms: &[f64], off: f64| {
        for (at, term) in terms.iter().enumerate() {
            for (after, other) in terms[at..].iter().enumerate() {
                rows[first + at][after] += term * other;
            }
            sums[first + at] -= term * off;
        }
    };
    for place in places(curve, controls) {
        let Place {
            piece,
            t,
            off,
            normal,
        } = place;
        // The shares of the control points before, at, and after the piece,
        // the first and the last without one beside them.
        let [before, after] = [(1.0 - t) * (1.0 - t) / 2.0, t * t / 2.0];
        let mut shares = [before, 2.0 * t * (1.0 - t), after];
        for (side, end) in [(0, 0), (2, controls.len() - 1)] {
            if piece == end {
                shares[side] = 0.0;
            } else {
                shares[1] += shares[side];
            }
        }
        let terms: [f64; 6] = from_fn(|at| shares[at / 2] * normal[at % 2]);
        add(2 * piece, &terms, dot(off, normal));
    }
    let [first, last] = tangents(curve);
    for (at, [x, y]) in [(1, first), (controls.len(), last)] {
        add(2 * at, &[-y * 1e4, x * 1e4], 0.0);
    }
    for (at, row) in rows.iter_mut().enumerate() {
        // Along the curve, or past its ends, nothing else holds a point.
        row[0] += if at < count { 1e-6 } else { 1.0 };
    }
    for at in 0..count {
        let row = rows[at];
        for after in 1..6 {
            let share = row[after] / row[0];
            for more in after..6 {
                rows[at + after][more - after] -= share * row[more];
            }
            sums[at + after] -= share * sums[at];
        }
    }
    for at in (0..count).rev() {
        let known: f64 = (1..6).map(|after| rows[at][after] * sums[at + after]).sum();
        sums[at] = (sums[at] - known) / rows[at][0];
    }
    for (at, control) in controls.iter_mut().enumerate() {
        *control = from_fn(|axis| control[axis] + sums[2 * at + 2 + axis]);
    }
}

/// The control points of the quadratics for each of `curves`, which are one
/// cubic at several locations: as many for each, and the fewest that keep
/// within `tolerance`. With e = p3 − 3 c2 + 3 c1 − p0 those of n equal steps
/// lie within 0,22 |e| / n³ of the cubic, which bounds the search by halves. The
/// control points that it tries, and those it moves, join `tried`. O(c × m
/// log m) for c curves and that bound m.
pub fn fit(curves: &[[P; 4]], tolerance: f64, tried: &mut usize) -> Vec<Vec<P>> {
    let spread = curves.iter().map(|[p0, c1, c2, p3]| {
        let [x, y]: P = from_fn(|axis| p3[axis] - p0[axis] + 3.0 * (c1[axis] - c2[axis]));
        x.hypot(y)
    });
    let most = (0.22 * spread.fold(0.0, f64::max) / tolerance).cbrt();
    let mut most = (most.ceil() as usize).max(2);
    let steps = |n: usize| -> Vec<Vec<P>> {
        let of = |curve: &[P; 4]| (0..n).map(|at| control(*curve, n, at)).collect();
        curves.iter().map(of).collect()
    };
    let mut best = steps(most);
    let mut least = 1;
    while least < most {
        let n = (least + most) / 2;
        let mut controls = steps(n);
        *tried += n * curves.len();
        let keep = |controls: &[Vec<P>]| {
            let mut each = curves.iter().zip(controls);
            each.all(|(curve, controls)| close(*curve, controls, tolerance))
        };
        let mut close = keep(&controls);
        if let ([curve], 2..) = (curves, n) {
            for _ in 0..ROUNDS {
                if !close {
                    *tried += 2 * n;
                    settle(*curve, &mut controls[0]);
                    close = keep(&controls);
                }
            }
        }
        if close {
            (best, most) = (controls, n);
        } else {
            least = n + 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines that a curve is cut into to measure distances from it.
    const DENSE: usize = 1000;

    /// The quadratics that `controls` make of `curve`. O(n).
    fn quadratics(curve: [P; 4], controls: &[P]) -> Vec<[P; 3]> {
        let n = controls.len();
        (0..n)
            .map(|at| {
                let end = |at: usize| mix(controls[at - 1], controls[at], 0.5);
                let from = if at == 0 { curve[0] } else { end(at) };
                let to = if at + 1 == n { curve[3] } else { end(at + 1) };
                [from, controls[at], to]
            })
            .collect()
    }

    /// The greatest distance of a point of the quadratics from `curve`.
    /// O([`DENSE`]) for each of 64 points a quadratic.
    fn farthest(curve: [P; 4], controls: &[P]) -> f64 {
        let on: Vec<P> = (0..=DENSE)
            .map(|at| cubic(curve, at as f64 / DENSE as f64)[0])
            .collect();
        let mut farthest = 0.0f64;
        for [a, b, c] in quadratics(curve, controls) {
            for at in 0..=64 {
                let t = f64::from(at) / 64.0;
                let [x, y] = mix(mix(a, b, t), mix(b, c, t), t);
                let nearest = on.windows(2).map(|line| {
                    let [u, v]: P = from_fn(|axis| line[1][axis] - line[0][axis]);
                    let [p, q] = [x - line[0][0], y - line[0][1]];
                    let along = (p * u + q * v) / (u * u + v * v);
                    let along = if along > 0.0 { along.min(1.0) } else { 0.0 };
                    (p - along * u).hypot(q - along * v)
                });
                farthest = farthest.max(nearest.fold(f64::MAX, f64::min));
            }
        }
        farthest
    }

    /// Curves of the sizes and bends that glyphs have.
    fn curves() -> Vec<[P; 4]> {
        let mut state = 7u64;
        let mut next = |span: f64| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            ((state >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * span
        };
        let mut curves: Vec<[P; 4]> = (0..60)
            .map(|at| {
                let span = [60.0, 400.0, 1500.0][at % 3];
                from_fn(|_| [next(span), next(span)])
            })
            .collect();
        // A quarter of a circle, one with a loop, a cusp, a line, and a point.
        curves.extend([
            [[0.0, 0.0], [0.0, 276.0], [224.0, 500.0], [500.0, 500.0]],
            [[0.0, 0.0], [600.0, 400.0], [-300.0, 400.0], [300.0, 0.0]],
            [[0.0, 0.0], [300.0, 300.0], [0.0, 300.0], [300.0, 0.0]],
            [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]],
            [[5.0, 5.0]; 4],
        ]);
        curves
    }

    #[test]
    fn a_quadratic_curve_comes_back() {
        let [p, q, r] = [[0.0, 0.0], [120.0, 700.0], [600.0, 450.0]];
        let raised = [p, mix(p, q, 2.0 / 3.0), mix(r, q, 2.0 / 3.0), r];
        let back = fit(&[raised], 0.5, &mut 0);
        assert_eq!(back[0].len(), 1);
        let [x, y] = minus(back[0][0], q);
        assert!(x.hypot(y) < 1e-9, "{back:?}");
    }

    #[test]
    fn the_quadratics_keep_within_the_tolerance() {
        for curve in curves() {
            // Alone, and with itself, as one that varies.
            for curves in [&[curve][..], &[curve; 2]] {
                let controls = &fit(curves, 0.5, &mut 0)[0];
                let off = farthest(curve, controls);
                assert!(off < 0.505, "{curve:?} by {controls:?}: {off}");
            }
        }
    }

    #[test]
    fn a_quarter_of_a_circle_takes_three() {
        let quarter = [[0.0, 0.0], [0.0, 276.0], [224.0, 500.0], [500.0, 500.0]];
        let controls = &fit(&[quarter], 0.5, &mut 0)[0];
        assert_eq!(controls.len(), 3);
        // Their ends keep its tangents.
        assert!(controls[0][0].abs() < 1e-3 && controls[0][1] > 0.0);
        assert!((controls[2][1] - 500.0).abs() < 1e-3 && controls[2][0] < 500.0);
    }

    #[test]
    fn a_curve_counts_what_it_tries() {
        // A line whose control points lie far past its ends.
        let line = [[0.0, 0.0], [3e4, 0.0], [-3e4, 0.0], [100.0, 0.0]];
        let mut tried = 0;
        let controls = &fit(&[line], 0.5, &mut tried)[0];
        assert!(tried > 5 * controls.len(), "{tried}, {}", controls.len());
    }

    #[test]
    fn one_number_serves_every_location() {
        let [flat, round] = [
            [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]],
            [[0.0, 0.0], [0.0, 552.0], [448.0, 1000.0], [1000.0, 1000.0]],
        ];
        assert_eq!(fit(&[flat], 0.5, &mut 0)[0].len(), 1);
        let both = fit(&[flat, round], 0.5, &mut 0);
        assert_eq!(both[0].len(), both[1].len());
        assert!(farthest(round, &both[1]) <= 0.505);
        // The part that a region adds is cut as the whole is.
        let part: [P; 4] = from_fn(|at| minus(round[at], flat[at]));
        for (at, control) in both[0].iter().zip(&both[1]).enumerate() {
            let [x, y] = minus(
                minus(*control.1, *control.0),
                super::control(part, both[0].len(), at),
            );
            assert!(x.hypot(y) < 1e-9);
        }
    }
}

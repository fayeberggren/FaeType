//! Strokes as SVG 2 defines them: the union of the pen's line across the path
//! at each of its points, with its joins and caps, as thousands of convex
//! polygons. Two rules are the stroker's, as SVG 2 has none: the pen turns
//! half round at a cusp, over a disc, and a closed subpath's first and last
//! dashes that meet at its start are one. Else they share nothing with the
//! stroker but its style.

use super::super::{Cap, Join, StrokeStyle};
use super::{Shape, V, cubic_at};
use crate::outline::{Command, Transform};

fn along(a: V, d: V, s: f64) -> V {
    [a[0] + d[0] * s, a[1] + d[1] * s]
}

fn from_to(a: V, b: V) -> V {
    along(b, a, -1.0)
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: V, b: V) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn length(a: V) -> f64 {
    a[0].hypot(a[1])
}

fn unit(a: V) -> Option<V> {
    (length(a) > 0.0).then(|| along([0.0; 2], a, 1.0 / length(a)))
}

/// `d` turned a quarter turn counterclockwise.
fn left(d: V) -> V {
    [-d[1], d[0]]
}

fn back(d: V) -> V {
    [-d[0], -d[1]]
}

/// A point of the path, its direction there, and its distance along the
/// subpath; `corner` where it starts a new segment at the last one's point.
#[derive(Clone, Copy)]
struct At {
    p: V,
    d: V,
    s: f64,
    corner: bool,
}

/// The polygons so far, and the pen that makes them.
struct Pen<'a> {
    style: &'a StrokeStyle,
    half: f64,
    polygons: Shape,
}

impl Pen<'_> {
    /// Adds the convex hull of `points`, counterclockwise. O(n log n).
    fn hull(&mut self, mut points: Vec<V>) {
        points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
        points.dedup();
        if points.len() < 3 {
            return;
        }
        let mut hull: Vec<V> = Vec::new();
        for _ in 0..2 {
            let from = hull.len();
            for &p in &points {
                while let [.., a, b] = hull[from..]
                    && cross(from_to(a, b), from_to(a, p)) <= 0.0
                {
                    hull.pop();
                }
                hull.push(p);
            }
            hull.pop();
            points.reverse();
        }
        self.polygons.push(hull);
    }

    /// Adds the sector of the pen's circle about `p` from the direction `a`
    /// to `b`, at most half a turn, by way of `middle` between them. O(1).
    fn sector(&mut self, p: V, a: V, middle: V, b: V) {
        for (a, b) in [(a, middle), (middle, b)] {
            let turn = cross(a, b).atan2(dot(a, b));
            let points = (0..=64).map(|k| {
                let (sin, cos) = (turn * f64::from(k) / 64.0).sin_cos();
                along(along(p, a, self.half * cos), left(a), self.half * sin)
            });
            let points = points.chain([p]).collect();
            self.hull(points);
        }
    }

    /// Adds the cap at `p` of a stroke that arrives there along `d`. O(1).
    fn cap(&mut self, p: V, d: V) {
        let n = left(d);
        match self.style.cap {
            Cap::Butt => {}
            Cap::Square => {
                let sides = [n, back(n)].map(|n| along(p, n, self.half));
                let ends = sides.map(|q| along(q, d, self.half));
                self.hull([sides, ends].concat());
            }
            Cap::Round => self.sector(p, n, d, back(n)),
        }
    }

    /// Adds the join at `p` where the path turns from `a` to `b`. O(1).
    fn corner(&mut self, p: V, a: V, b: V) {
        let outward = |d| {
            if cross(a, b) >= 0.0 {
                back(left(d))
            } else {
                left(d)
            }
        };
        let (u, v) = (outward(a), outward(b));
        let half_cosine = ((1.0 + dot(a, b)) * 0.5).max(0.0).sqrt();
        // A path that turns straight back goes on past the corner.
        let bisector = unit(along(u, v, 1.0)).filter(|_| half_cosine > 1e-6);
        let middle = bisector.unwrap_or(a);

        if self.style.join == Join::Round {
            return self.sector(p, u, middle, v);
        }
        let mut points = vec![p, along(p, u, self.half), along(p, v, self.half)];
        let limit = f64::from(self.style.miter_limit);
        if self.style.join == Join::Miter && half_cosine * limit >= 1.0 {
            points.push(along(p, middle, self.half / half_cosine));
        }
        self.hull(points);
    }

    /// Adds the stroke through `points`. O(n).
    fn run(&mut self, points: &[At], closed: bool) {
        for w in points.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b.corner {
                self.corner(b.p, a.d, b.d);
                continue;
            }
            let across = |at: At| [1.0, -1.0].map(|s| along(at.p, left(at.d), s * self.half));
            self.hull([across(a), across(b)].concat());
            if dot(a.d, b.d) < 0.0 {
                // A cusp, where the pen turns all the way round.
                let n = left(b.d);
                self.sector(b.p, n, b.d, back(n));
                self.sector(b.p, back(n), back(b.d), n);
            }
        }
        let (first, last) = (points[0], points[points.len() - 1]);
        if closed {
            self.corner(first.p, last.d, first.d);
        } else {
            self.cap(last.p, last.d);
            self.cap(first.p, back(first.d));
        }
    }

    /// Adds the stroke of the point `p`, along +x. O(1).
    fn point(&mut self, p: V, d: V) {
        self.cap(p, d);
        self.cap(p, back(d));
    }
}

/// Adds the points of the cubic `c` between two of them, each with its
/// parameter, no more than a degree apart but at a cusp. O(n) for n points.
fn follow(c: &[V; 4], a: (f64, At), b: (f64, At), depth: u32, out: &mut Vec<At>) {
    if depth < 6 || (depth < 44 && dot(a.1.d, b.1.d) < 0.99985) {
        let t = (a.0 + b.0) * 0.5;
        let (p, derivative) = cubic_at(c, t);
        let d = unit(derivative).unwrap_or(a.1.d);
        let middle = (t, At { p, d, ..a.1 });
        follow(c, a, middle, depth + 1, out);
        follow(c, middle, b, depth + 1, out);
        return;
    }
    // An arc is longer than its chord by a 24th of its turn squared.
    let turn = from_to(a.1.d, b.1.d);
    let arc = length(from_to(a.1.p, b.1.p)) * (1.0 + dot(turn, turn) / 24.0);
    let s = out[out.len() - 1].s + arc;
    out.push(At { s, ..b.1 });
}

/// The dashes of `style` along a length `total`, by the pattern laid out
/// from before the subpath's start. O(d) for d steps.
fn dashes(style: &StrokeStyle, total: f64) -> Vec<[f64; 2]> {
    let lengths: Vec<f64> = style.dashes.iter().map(|&v| f64::from(v)).collect();
    let period = lengths.iter().sum::<f64>() * if lengths.len() % 2 == 1 { 2.0 } else { 1.0 };
    let mut from = -f64::from(style.dash_offset).rem_euclid(period);
    let mut dashes = Vec::new();
    for k in 0.. {
        if from > total || (from == total && total > 0.0) {
            break;
        }
        let to = from + lengths[k % lengths.len()];
        if k % 2 == 0 && to >= 0.0 {
            dashes.push([from.max(0.0), to.min(total)]);
        }
        from = to;
    }
    dashes
}

/// The point at `distance` along `points`, where a segment ends in it the
/// next one's start, or the end that `arrives`. O(n).
fn cut(points: &[At], distance: f64, arrives: bool) -> At {
    let before = |at: &At| at.s < distance || (at.s == distance && !arrives);
    let after = points.partition_point(before).clamp(1, points.len() - 1);
    let (a, b) = (points[after - 1], points[after]);
    let part = if b.s > a.s {
        ((distance - a.s) / (b.s - a.s)).min(1.0)
    } else {
        0.0
    };
    At {
        p: along(a.p, from_to(a.p, b.p), part),
        d: unit(along(a.d, from_to(a.d, b.d), part)).unwrap_or(b.d),
        s: distance,
        corner: false,
    }
}

/// The stroke of `path` in `style`, whose dashes and width are valid, under
/// `transform`, which it scales with. O(n log n) for n points of the path.
pub fn swept(path: &[Command], style: &StrokeStyle, transform: &Transform) -> Shape {
    let wide = |p: [f32; 2]| p.map(f64::from);
    let half = f64::from(style.width) * 0.5;
    let mut pen = Pen {
        style,
        half,
        polygons: Vec::new(),
    };
    let mut points: Vec<At> = Vec::new();
    let (mut start, mut last, mut open) = ([0.0; 2], [0.0; 2], false);
    for command in path.iter().chain([&Command::Move([0.0; 2])]) {
        let (c, straight) = match *command {
            Command::Move(p) => {
                if open {
                    subpath(&mut pen, &std::mem::take(&mut points), start, false);
                }
                (start, last, open) = (wide(p), wide(p), false);
                continue;
            }
            Command::Line(p) => ([last, last, wide(p), wide(p)], true),
            Command::Quad(c, p) => {
                let third = |end: V| along(end, from_to(end, wide(c)), 2.0 / 3.0);
                ([last, third(last), third(wide(p)), wide(p)], false)
            }
            Command::Cubic(c, d, p) => ([last, wide(c), wide(d), wide(p)], false),
            Command::Close => ([last, last, start, start], true),
        };
        open = true;
        if let Some(&toward) = c.iter().find(|&&q| q != c[0]) {
            let from = c.iter().rev().find(|&&q| q != c[3]).unwrap();
            let s = points.last().map_or(0.0, |at| at.s);
            let end = |p, d| At {
                p,
                d: unit(d).unwrap(),
                s,
                corner: false,
            };
            let (a, b) = (
                end(c[0], from_to(c[0], toward)),
                end(c[3], from_to(*from, c[3])),
            );
            points.push(At {
                corner: !points.is_empty(),
                ..a
            });
            if straight {
                points.push(At {
                    s: s + length(from_to(a.p, b.p)),
                    ..b
                });
            } else {
                follow(&c, (0.0, a), (1.0, b), 0, &mut points);
            }
        }
        last = c[3];
        if *command == Command::Close {
            subpath(&mut pen, &std::mem::take(&mut points), start, true);
            open = false;
        }
    }
    let [a, b, c, d, e, f] = transform.map(f64::from);
    let turned = a * d - b * c < 0.0;
    for polygon in &mut pen.polygons {
        for p in &mut *polygon {
            *p = [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f];
        }
        if turned {
            polygon.reverse();
        }
    }
    pen.polygons
}

/// Adds the stroke of a subpath through `points`, none for one of zero
/// length at `start`. O(n + d m) for n points, and d dashes of m.
fn subpath(pen: &mut Pen, points: &[At], start: V, closed: bool) {
    let dashed = pen.style.dashes.iter().sum::<f32>() > 0.0;
    let Some(end) = points.last() else {
        if !dashed || !dashes(pen.style, 0.0).is_empty() {
            pen.point(start, [1.0, 0.0]);
        }
        return;
    };
    let total = end.s;
    let mut dashes = if dashed {
        dashes(pen.style, total)
    } else {
        vec![[0.0, total]]
    };
    if !dashed || (closed && dashes == [[0.0, total]]) {
        return pen.run(points, closed);
    }
    let part = |[from, to]: [f64; 2]| {
        let within = points.iter().filter(|at| at.s > from && at.s < to).copied();
        let ends = (cut(points, from, false), cut(points, to, true));
        [ends.0]
            .into_iter()
            .chain(within)
            .chain([ends.1])
            .collect::<Vec<At>>()
    };
    let mut first = None;
    if closed && dashes.len() > 1 && dashes[0][0] == 0.0 && dashes[0][1] > 0.0 {
        first = (dashes[dashes.len() - 1][1] == total).then(|| dashes.remove(0));
    }
    for (i, &[from, to]) in dashes.iter().enumerate() {
        let at = cut(points, from, false);
        if from == to {
            pen.point(at.p, at.d);
            continue;
        }
        let mut run = part([from, to]);
        if let Some(first) = first
            && i + 1 == dashes.len()
        {
            let mut rest = part(first);
            rest[0].corner = true;
            run.extend(rest);
        }
        pen.run(&run, false);
    }
}

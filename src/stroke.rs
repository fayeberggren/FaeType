//! The stroker (`docs/design.md`, Stroker): a centre-line path to a fill
//! outline for nonzero winding, the stroke shape of SVG 2
//! (<https://www.w3.org/TR/SVG2/painting.html#StrokeShape>).
//!
//! The path is stroked in user space and the outline transformed to device
//! space after, so the width and the dashes scale and skew with the
//! transform; a non-scaling stroke (`vector-effect: non-scaling-stroke`,
//! the icons' absolute width) transforms the path first and strokes it in
//! device space. Curves are flattened within the tolerance divided by the
//! transform's largest singular value, so the error stays within the
//! tolerance in device space along every axis.
//!
//! Each flattened subpath, or each dash of it, is offset by half the width
//! on both sides of each segment. Each vertex keeps the path's own
//! directions there, a curve's derivative's inside it, and each turn
//! there, from the chord before to the path's direction, between the
//! path's directions, and on to the next chord, is round on its outer side,
//! but where two path segments meet, whose turn gets the style's join: SVG
//! draws no join inside a segment, and the swept stroke turns there as a
//! round join does. On its inner side, a turn between a chord and the
//! path's direction of less than a right angle takes that direction's
//! normal, so that each chord's stroke ends on the curve's own normals, as
//! SVG 2's stroke, the union of the curve's normals, does; any other turn
//! runs through the vertex. So the outline is the sum of one quadrilateral
//! per segment and one wedge per turn, all of one orientation, and nonzero
//! winding fills their union without removing self-intersections: the
//! outline is always overlap-flagged. Where the normals that bound a
//! segment's side cross within half the width, on a curve tighter than
//! that, the side folds over at the crossing and a triangle of the same
//! orientation adds what its normals sweep beyond it; along a curve, the
//! side its own normals bound is cut at more of them, as finely as keeps it
//! within the tolerance. Dashes are placed by distance along the path
//! itself, as SVG 2 places them, each chord inside a curve measured by the
//! curve's own length over its span, not by the chord's, which falls short
//! of it by about twice the tolerance a full turn; a dash that ends inside
//! a curve ends at the curve's point where its length reaches the dash's
//! distance, cut across the curve's own normal there.

use super::flatten::{cubic_points, quad_points};
use super::outline::{Command, Transform};
use super::raster::Path;
use std::f64::consts::PI;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// The shape at the open ends of a subpath or dash (`stroke-linecap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    Butt,
    /// A half-width extension: a width × width/2 rectangle.
    Square,
    /// A half circle of the width's diameter.
    Round,
}

/// The shape where two path segments meet (`stroke-linejoin`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    /// The outer edges extended until they meet, a bevel past the miter
    /// limit.
    Miter,
    Round,
    Bevel,
}

/// How a path is stroked, as SVG's stroke properties after resolution,
/// in the units of the space it is stroked in: user space, or device space
/// when `non_scaling`.
#[derive(Clone, Debug, PartialEq)]
pub struct StrokeStyle {
    pub width: f32,
    pub cap: Cap,
    pub join: Join,
    /// The longest miter as a multiple of the width (`stroke-miterlimit`);
    /// a negative or NaN value is taken as the initial 4, and infinity cuts
    /// no miter.
    pub miter_limit: f32,
    /// Alternating dash and gap lengths (`stroke-dasharray`); empty for
    /// none. An odd-length list is repeated; a list with a negative or
    /// non-finite length, or summing to 0, draws the undashed stroke.
    pub dashes: Vec<f32>,
    /// The distance into the pattern at which each subpath starts
    /// (`stroke-dashoffset`); a non-finite value is taken as 0.
    pub dash_offset: f32,
    /// Stroke in device space, after the transform, so the width and the
    /// dashes do not scale (`vector-effect: non-scaling-stroke`).
    pub non_scaling: bool,
}

impl Default for StrokeStyle {
    /// SVG's initial values: width 1, butt caps, miter joins with limit 4,
    /// no dashes, scaling.
    fn default() -> StrokeStyle {
        StrokeStyle {
            width: 1.0,
            cap: Cap::Butt,
            join: Join::Miter,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            non_scaling: false,
        }
    }
}

/// The most points one stroke's outline may hold, 16 MiB of f64 points:
/// every step that adds points checks first that its most stays within
/// it, and a stroke past it gives an empty outline. A 24 px icon's circle
/// takes about 170 points, and an SVG stroke of 10⁵ segments about
/// 5,5 × 10⁵.
pub const MAX_POINTS: usize = 1 << 20;

/// The most vertices one stroke may flatten its path to, each checked
/// before it is added; a path past it gives an empty outline. All its
/// subpaths' vertices share one list, 20 MiB at most, as their curves share
/// another, of at most as many (16 MiB), beside an end of 24 bytes for each
/// subpath (6 MiB), so that a stroke's memory follows its vertices however
/// many subpaths hold them; dashing copies one subpath's vertices at a
/// time. A vertex adds 2 points to an undashed outline along a line, about
/// 3 inside a curve, and 5 or 6 at a corner besides its join's arc, so the
/// outline of this many takes about [`MAX_POINTS`].
pub const MAX_VERTICES: usize = MAX_POINTS / 4;

/// The most steps of the dash pattern one stroke may take, counted as
/// pattern lengths over all its subpaths, checked before dashing; a
/// pattern past it gives an empty outline. Half the steps are dashes of
/// at least 4 points each, but for zero-length dashes with butt caps,
/// which draw nothing, so their outline would not fit [`MAX_POINTS`].
pub const MAX_DASH_STEPS: usize = 1 << 20;

/// The least tolerance relative to the path's extent, the longer side of
/// its bounding box, plus half the width, in the space it is stroked in:
/// it bounds the segments of every curve and round join, and does not
/// change as the path moves.
const PRECISION: f64 = 1.0 / (1u32 << 22) as f64;

type V = [f64; 2];

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s]
}

/// The unit vector along `v`, which is not zero.
fn unit(v: V) -> V {
    scale(v, 1.0 / v[0].hypot(v[1]))
}

/// The left normal of `d`: `d` turned a quarter turn counterclockwise.
fn normal(d: V) -> V {
    [-d[1], d[0]]
}

/// The point `p` under the transform `t`, in f64.
fn map(t: &Transform, p: [f32; 2]) -> V {
    let [a, b, c, d, e, f] = t.map(f64::from);
    let (x, y) = (f64::from(p[0]), f64::from(p[1]));
    [a * x + c * y + e, b * x + d * y + f]
}

/// The outline of `path` stroked with `style`, transformed by `transform`,
/// its curves and round joins and caps flattened within `tolerance` in the
/// transform's output units: an overlap-flagged path for the rasteriser.
/// It is empty for a width that is not positive and finite, a tolerance
/// that is not positive and finite, non-finite coordinates, a transform
/// that is not finite or not invertible, or a stroke past [`MAX_VERTICES`],
/// [`MAX_DASH_STEPS`], or [`MAX_POINTS`]. With it comes the work the
/// stroke took, which each call bounds but a caller stroking untrusted
/// paths many times sums: a unit a command and a dash length, a vertex
/// flattened ([`MAX_VERTICES`] for a path past it), a halving of a piece
/// of a curve measured for its dashes, counted once a span, a dash step
/// the pattern may take, counted before dashing and only within
/// [`MAX_DASH_STEPS`], and an outline point ([`MAX_POINTS`] for an outline
/// past it). O(c + s + d + j) for c commands and dash lengths, s flattened
/// segments, d dash steps, and j join, cap, and fold segments.
pub fn stroke(
    path: &[Command],
    style: &StrokeStyle,
    transform: &Transform,
    tolerance: f64,
) -> (Path, u64) {
    let mut work = (path.len() + style.dashes.len()) as u64;
    let (points, ends) =
        counted_outline(path, style, transform, tolerance, &mut work).unwrap_or_default();
    (Path::from_contours(points, ends, true), work)
}

/// A centre-line path with the style it is stroked in, as an atlas key
/// holds a stroke (`crate::atlas::Key::Stroke`). Clones share them; the
/// hash, taken once, keys the entry, and equality compares the commands
/// and the style bit for bit, so a hash collision is a miss.
#[derive(Clone, Debug)]
pub struct Stroked(Arc<StrokedData>);

#[derive(Debug)]
struct StrokedData {
    commands: Vec<Command>,
    style: StrokeStyle,
    hash: u64,
}

impl Stroked {
    /// `commands` stroked with `style`. O(c + d) for c commands and d
    /// dash lengths.
    pub fn new(commands: Vec<Command>, style: StrokeStyle) -> Stroked {
        // FNV-1a over the words that tell strokes apart.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for word in words(&commands, &style) {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        Stroked(Arc::new(StrokedData {
            commands,
            style,
            hash,
        }))
    }

    pub fn commands(&self) -> &[Command] {
        &self.0.commands
    }

    pub fn style(&self) -> &StrokeStyle {
        &self.0.style
    }

    pub fn hash(&self) -> u64 {
        self.0.hash
    }

    /// The address of the data this stroke and its clones share, which
    /// tells it from any other stroke while both live. O(1).
    pub(crate) fn address(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }
}

/// The words that tell a stroke of `commands` in `style` apart from any
/// other, bit for bit: each command's kind and its points' bits, then the
/// style's fields, its dash count, and its dashes. O(c + d) for c commands
/// and d dash lengths.
fn words<'a>(commands: &'a [Command], style: &'a StrokeStyle) -> impl Iterator<Item = u64> + 'a {
    let point = |[x, y]: [f32; 2]| u64::from(x.to_bits()) | u64::from(y.to_bits()) << 32;
    let commands = commands.iter().flat_map(move |command| {
        let (kind, points) = match *command {
            Command::Move(p) => (0, [p, [0.0; 2], [0.0; 2]]),
            Command::Line(p) => (1, [p, [0.0; 2], [0.0; 2]]),
            Command::Quad(c, p) => (2, [c, p, [0.0; 2]]),
            Command::Cubic(c0, c1, p) => (3, [c0, c1, p]),
            Command::Close => (4, [[0.0; 2]; 3]),
        };
        let used = [0, 1, 2, 3, 0][kind as usize];
        std::iter::once(kind).chain(points.into_iter().take(used).map(point))
    });
    let fields = [
        u64::from(style.width.to_bits()) | u64::from(style.miter_limit.to_bits()) << 32,
        u64::from(style.dash_offset.to_bits())
            | (style.cap as u64) << 32
            | (style.join as u64) << 40
            | u64::from(style.non_scaling) << 48,
        style.dashes.len() as u64,
    ];
    let dashes = style.dashes.iter().map(|dash| u64::from(dash.to_bits()));
    commands.chain(fields).chain(dashes)
}

impl PartialEq for Stroked {
    /// O(c + d) unless both share their data.
    fn eq(&self, other: &Stroked) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.commands.len() == other.0.commands.len()
                && words(&self.0.commands, &self.0.style)
                    .eq(words(&other.0.commands, &other.0.style)))
    }
}

impl Eq for Stroked {}

impl Hash for Stroked {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

/// The contours of the outline [`stroke`] makes, `None` where it is
/// empty. O(c + s + d + j).
#[cfg(test)]
fn outline(
    path: &[Command],
    style: &StrokeStyle,
    transform: &Transform,
    tolerance: f64,
) -> Option<Vec<Vec<[f32; 2]>>> {
    let (points, ends) = counted_outline(path, style, transform, tolerance, &mut 0)?;
    let mut start = 0;
    let contours = ends.iter().map(|&end| {
        let contour = points[start..end].to_vec();
        start = end;
        contour
    });
    Some(contours.collect())
}

/// The points of the outline [`stroke`] makes and the end of each of its
/// contours in them, `None` where it is empty, its work but the commands'
/// and the dash lengths' added to `work`. O(c + s + d + j).
fn counted_outline(
    path: &[Command],
    style: &StrokeStyle,
    transform: &Transform,
    tolerance: f64,
    work: &mut u64,
) -> Option<(Vec<[f32; 2]>, Vec<usize>)> {
    let width = f64::from(style.width);
    if !(width > 0.0 && width.is_finite() && tolerance > 0.0 && tolerance.is_finite()) {
        return None;
    }
    if !transform.iter().all(|v| v.is_finite()) {
        return None;
    }
    let [a, b, c, d, _, _] = transform.map(f64::from);
    if a * d - b * c == 0.0 {
        return None;
    }
    const IDENTITY: Transform = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let (before, after, tolerance) = if style.non_scaling {
        (*transform, IDENTITY, tolerance)
    } else {
        (IDENTITY, *transform, tolerance / largest_stretch(transform))
    };
    let half = width * 0.5;
    let extent = path_extent(path, &before)?;
    let tolerance = tolerance.max((extent + half) * PRECISION);
    let Some(flattened) = flatten(path, &before, tolerance) else {
        *work += MAX_VERTICES as u64;
        return None;
    };
    let vertices = flattened.vertices.len();
    let longest = flattened
        .subpaths()
        .map(|s| s.vertices.len())
        .max()
        .unwrap_or(0);
    *work += vertices as u64;
    // The pattern, the distances of the subpaths' vertices along them,
    // one subpath after another, and the end of each subpath's in them.
    let dashing = pattern(style).map(|pattern| {
        let mut along = Vec::with_capacity(vertices + flattened.ends.len());
        let ends: Vec<usize> = flattened
            .subpaths()
            .map(|subpath| {
                distances(subpath, tolerance, work, &mut along);
                along.len()
            })
            .collect();
        (pattern, along, ends)
    });
    if let Some((pattern, along, ends)) = &dashing {
        // NaN, from a length that is not finite, fails it too.
        let steps = dash_steps(pattern, ends.iter().map(|&end| along[end - 1]));
        if steps.is_nan() || steps > MAX_DASH_STEPS as f64 {
            return None;
        }
        *work += steps as u64;
    }
    let limit = f64::from(style.miter_limit);
    let round = Round::new(half, tolerance);
    // A turn adds at most its arc's segments and 4 points, and a fold 5
    // points a step on each side, at most as many steps as an arc's
    // segments; the most arc segments are a reversal's.
    let arc = round.segments(PI);
    let step = 3 * (arc + 4) + 2 * 5 * arc;
    let mut outliner = Outliner {
        half,
        tolerance,
        cap: style.cap,
        join: style.join,
        limit: if limit >= 0.0 { limit } else { 4.0 },
        round,
        cap_arc: round.turn(-PI),
        // Room for a few points a vertex, which most strokes take.
        points: Vec::with_capacity(4 * vertices),
        ends: Vec::new(),
        left: Vec::with_capacity(2 * longest + 8),
        right: Vec::with_capacity(2 * longest + 8),
        fan: Vec::new(),
        rim: Vec::new(),
        step,
        overflow: false,
    };
    for (index, subpath) in flattened.subpaths().enumerate() {
        match &dashing {
            Some((pattern, along, ends)) => {
                let start = if index == 0 { 0 } else { ends[index - 1] };
                dash(subpath, &along[start..ends[index]], pattern, &mut outliner);
            }
            None => outliner.subpath(subpath),
        }
        if outliner.overflow {
            break;
        }
    }
    if outliner.overflow {
        *work += MAX_POINTS as u64;
        return None;
    }
    *work += outliner.points.len() as u64;
    finish(&outliner.points, &outliner.ends, &after)
}

/// The transform's largest singular value: how far it stretches a unit
/// vector at most. O(1).
fn largest_stretch(t: &Transform) -> f64 {
    let [a, b, c, d, _, _] = t.map(f64::from);
    let sum = a * a + b * b + c * c + d * d;
    let det = a * d - b * c;
    ((sum + (sum * sum - 4.0 * det * det).max(0.0).sqrt()) * 0.5).sqrt()
}

/// The longer side of the bounding box of the path's points under `t`, 0
/// without points, `None` when one is not finite. O(c) for c commands.
fn path_extent(path: &[Command], t: &Transform) -> Option<f64> {
    let mut finite = true;
    let mut bounds = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    let mut visit = |p: [f32; 2]| {
        let [x, y] = map(t, p);
        // Checked apart, since `min` and `max` pass over NaN.
        finite &= x.is_finite() && y.is_finite();
        bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x),
            bounds[3].max(y),
        ];
    };
    for command in path {
        match *command {
            Command::Move(p) | Command::Line(p) => visit(p),
            Command::Quad(c, p) => {
                visit(c);
                visit(p);
            }
            Command::Cubic(c0, c1, p) => {
                visit(c0);
                visit(c1);
                visit(p);
            }
            Command::Close => {}
        }
    }
    let extent = (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]).max(0.0);
    (finite && extent.is_finite()).then_some(extent)
}

/// A point of a flattened subpath, with the path's unit directions
/// arriving at it and leaving it: a segment's own at its ends, and the
/// curve's own inside a curve ([`directions`]), or its chords' where they
/// vanish.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Vertex {
    p: V,
    tangents: (V, V),
    /// Whether it ends a path segment, where the turn between its
    /// directions is the style's join; inside a curve that turn is the
    /// curve's own, round.
    corner: bool,
    /// The curve the segment leaving it runs along, an index into its
    /// subpath's curves, `None` along a line; and the curve's parameters
    /// at this vertex and at the next.
    curve: Option<u32>,
    span: [f64; 2],
}

/// A flattened subpath: its distinct consecutive points, the curves its
/// vertices refer to, as cubics, and whether it is closed, in which case
/// the closing segment runs from the last vertex to the first.
#[derive(Clone, Copy, Debug)]
struct Subpath<'a> {
    vertices: &'a [Vertex],
    curves: &'a [[V; 4]],
    closed: bool,
}

/// The flattened subpaths of a path, their vertices and their curves each
/// in one list, a subpath's after the one's before, so that their memory
/// follows the vertices and curves they hold, however many subpaths share
/// them: at most [`MAX_VERTICES`] of each.
#[derive(Debug, Default)]
struct Flattened {
    vertices: Vec<Vertex>,
    curves: Vec<[V; 4]>,
    /// Each subpath's end in `vertices` and in `curves`, and whether it is
    /// closed.
    ends: Vec<(usize, usize, bool)>,
}

/// The subpath [`flatten`] is building: where its vertices and curves
/// start in [`Flattened`], and whether it draws anything, which a lone
/// move does not.
struct Open {
    vertices: usize,
    curves: usize,
    drawn: bool,
}

impl Flattened {
    /// Opens a subpath at its first point `p`. O(1) amortised.
    fn open(&mut self, p: V) -> Open {
        let open = Open {
            vertices: self.vertices.len(),
            curves: self.curves.len(),
            drawn: false,
        };
        self.vertices.push(Vertex {
            p,
            tangents: ([0.0; 2], [0.0; 2]),
            corner: true,
            curve: None,
            span: [0.0; 2],
        });
        open
    }

    /// Ends the subpath `open`, closed or not: kept where it draws, and
    /// dropped otherwise. O(1).
    fn end(&mut self, open: Open, closed: bool) {
        if open.drawn {
            self.ends
                .push((self.vertices.len(), self.curves.len(), closed));
        } else {
            self.vertices.truncate(open.vertices);
            self.curves.truncate(open.curves);
        }
    }

    /// The subpaths, in order. O(1) each.
    fn subpaths(&self) -> impl Iterator<Item = Subpath<'_>> {
        let mut from = (0, 0);
        self.ends.iter().map(move |&(vertices, curves, closed)| {
            let subpath = Subpath {
                vertices: &self.vertices[from.0..vertices],
                curves: &self.curves[from.1..curves],
                closed,
            };
            from = (vertices, curves);
            subpath
        })
    }
}

/// The point, derivative, and second derivative of the cubic `c` at `t`,
/// from its power form. O(1).
fn cubic(c: &[V; 4], t: f64) -> (V, V, V) {
    let [p0, p1, p2, p3] = *c;
    let b = scale(sub(p1, p0), 3.0);
    let c2 = scale(add(sub(p0, scale(p1, 2.0)), p2), 3.0);
    let d = sub(add(p3, scale(sub(p1, p2), 3.0)), p0);
    let point = add(p0, scale(add(b, scale(add(c2, scale(d, t)), t)), t));
    let derivative = add(b, scale(add(scale(c2, 2.0), scale(d, 3.0 * t)), t));
    let second = add(scale(c2, 2.0), scale(d, 6.0 * t));
    (point, derivative, second)
}

/// The unit directions in which the cubic `c` arrives at `t` and leaves
/// it: its derivative's; where that vanishes, within 2⁻²⁶ of its control
/// polygon's largest side, so that rounding would choose it, as at a cusp,
/// against its second derivative and along it; `None` where that vanishes
/// too. O(1).
fn directions(c: &[V; 4], t: f64) -> Option<(V, V)> {
    let (_, derivative, second) = cubic(c, t);
    let size = c.windows(2).map(|w| {
        let d = sub(w[1], w[0]);
        d[0].abs() + d[1].abs()
    });
    let least = size.fold(0.0, f64::max) / f64::from(1u32 << 26);
    let large = |v: V, scale: f64| v[0].abs() + v[1].abs() > least * scale;
    if large(derivative, 3.0) {
        let d = unit(derivative);
        Some((d, d))
    } else if large(second, 12.0) {
        let d = unit(second);
        Some((scale(d, -1.0), d))
    } else {
        None
    }
}

/// The parameters strictly between 0 and 1 where the cubic `c` changes
/// the way it turns, its inflections, and its cusps, where its derivative
/// vanishes, in increasing order, and how many there are: the roots of
/// B′(t) × B″(t) / 6 = (c × d) t² + (b × d) t + (b × c) / 3 for its power
/// form p0 + b t + c t² + d t³; none for a cubic along one line. O(1).
fn inflections(c: &[V; 4]) -> ([f64; 2], usize) {
    let [p0, p1, p2, p3] = *c;
    let cross = |u: V, v: V| u[0] * v[1] - u[1] * v[0];
    let b = scale(sub(p1, p0), 3.0);
    let c2 = scale(add(sub(p0, scale(p1, 2.0)), p2), 3.0);
    let d = sub(add(p3, scale(sub(p1, p2), 3.0)), p0);
    let (qa, qb, qc) = (cross(c2, d), cross(b, d), cross(b, c2) / 3.0);
    let mut roots = [f64::NAN; 2];
    if qa == 0.0 {
        roots[0] = -qc / qb;
    } else {
        let discriminant = qb * qb - 4.0 * qa * qc;
        if discriminant >= 0.0 {
            // The root of larger magnitude first, then its product's other.
            let q = -0.5 * (qb + discriminant.sqrt().copysign(qb));
            roots = [q / qa, qc / q];
        }
    }
    let mut out = [0.0; 2];
    let mut count = 0;
    for t in roots {
        // NaN, from no root, fails it.
        if t > 0.0 && t < 1.0 && (count == 0 || out[0] != t) {
            out[count] = t;
            count += 1;
        }
    }
    if count == 2 && out[0] > out[1] {
        out.swap(0, 1);
    }
    (out, count)
}

/// The speed of the cubic `c` at a parameter, |B′(t)|, from its
/// derivative's power form b + 2 c t + 3 d t². Its square cannot
/// overflow: points are f32 coordinates under an f32 transform, below
/// 2²⁵⁸, so the derivative stays below 2²⁶⁵. O(1).
fn speed(c: &[V; 4]) -> impl Fn(f64) -> f64 {
    let [p0, p1, p2, p3] = *c;
    let b = scale(sub(p1, p0), 3.0);
    let c2 = scale(add(sub(p0, scale(p1, 2.0)), p2), 6.0);
    let d = scale(sub(add(p3, scale(sub(p1, p2), 3.0)), p0), 3.0);
    move |t| {
        let v = add(b, scale(add(c2, scale(d, t)), t));
        (v[0] * v[0] + v[1] * v[1]).sqrt()
    }
}

/// The length of the curve of speed `speed` from parameter `a` to `b` by
/// the 3-point Gauss–Legendre rule, exact where the speed is a polynomial
/// of degree 5 or less. O(1).
fn gauss(speed: &impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    // √(3/5): the outer nodes on [−1, 1], weighted 5/9 to the middle's 8/9.
    const NODE: f64 = 0.774_596_669_241_483_4;
    let (middle, half) = ((a + b) * 0.5, (b - a) * 0.5);
    let outer = speed(middle - half * NODE) + speed(middle + half * NODE);
    half / 9.0 * (5.0 * outer + 8.0 * speed(middle))
}

/// The most times [`pieces`] halves the pieces of one span, which bounds
/// its work: the spans about the tips of 200 random needle-sharp
/// parabolas, where the speed nearly vanishes as the curve turns back,
/// took at most 19.
const HALVINGS: usize = 32;

/// How far one span's measured length may stray from the curve's, as a
/// fraction of the tolerance ([`pieces`]): 2⁻²⁰, so that the at most
/// [`MAX_VERTICES`] spans of a stroke stray by an estimated quarter of it
/// in all.
const SPAN_ERROR: f64 = 1.0 / (1u32 << 20) as f64;

/// Passes the pieces of the curve of speed `speed` over `span`, in order,
/// with their lengths by the 3-point rule ([`gauss`]), to `visit` until it
/// returns false, and gives the halvings it took. The span is halved, and
/// so is a piece again while the rule on it and the sum on its halves
/// differ by more than its share of [`SPAN_ERROR`] of `tolerance`, each
/// half taking half its share, at most [`HALVINGS`] times in all; the
/// pieces are the halves that agree, or, once the halvings run out, the
/// halves as they are. So the lengths of the at most [`MAX_VERTICES`]
/// spans of a stroke sum to within an estimated quarter of the tolerance
/// of its arc length where the halvings suffice: on circles, parabolas,
/// cubics with inflections, near-cusps, needle-sharp tips, and a line
/// turning back inside a span, a span's error stayed below 3 × 10⁻⁷ of
/// the tolerance. O(1).
fn pieces(
    speed: &impl Fn(f64) -> f64,
    span: [f64; 2],
    tolerance: f64,
    mut visit: impl FnMut(f64, f64, f64) -> bool,
) -> usize {
    let [a, b] = span;
    // The pieces still to halve, the next last, each with its rule's
    // length and its share; each halving adds one.
    let mut pending = [(0.0, 0.0, 0.0, 0.0); HALVINGS + 1];
    pending[0] = (a, b, gauss(speed, a, b), tolerance * SPAN_ERROR);
    let (mut count, mut halvings) = (1, 0);
    while count > 0 {
        count -= 1;
        let (a, b, whole, share) = pending[count];
        let middle = (a + b) * 0.5;
        let (left, right) = (gauss(speed, a, middle), gauss(speed, middle, b));
        if (left + right - whole).abs() <= share || halvings == HALVINGS {
            if !(visit(a, middle, left) && visit(middle, b, right)) {
                break;
            }
        } else {
            halvings += 1;
            pending[count] = (middle, b, right, share * 0.5);
            pending[count + 1] = (a, middle, left, share * 0.5);
            count += 2;
        }
    }
    halvings
}

/// The length of the cubic `c` over `span`, its [`pieces`]' sum, and the
/// halvings it took. O(1).
fn arc_length(c: &[V; 4], span: [f64; 2], tolerance: f64) -> (f64, usize) {
    let mut length = 0.0;
    let halvings = pieces(&speed(c), span, tolerance, |_, _, piece| {
        length += piece;
        true
    });
    (length, halvings)
}

/// A span of a cubic measured in its [`pieces`], to find the parameters
/// at lengths along it.
struct Measured {
    curve: [V; 4],
    /// Each piece's parameters and length, in order: the two halves of
    /// each piece not halved again, of which there is one more than the
    /// halvings.
    pieces: [(f64, f64, f64); 2 * (HALVINGS + 1)],
    count: usize,
    tolerance: f64,
}

impl Measured {
    /// The pieces of the cubic `c` over `span`. O(1).
    fn new(c: &[V; 4], span: [f64; 2], tolerance: f64) -> Measured {
        let mut measured = Measured {
            curve: *c,
            pieces: [(0.0, 0.0, 0.0); 2 * (HALVINGS + 1)],
            count: 0,
            tolerance,
        };
        pieces(&speed(c), span, tolerance, |a, b, length| {
            measured.pieces[measured.count] = (a, b, length);
            measured.count += 1;
            true
        });
        measured
    }

    /// The parameter at `length` along the span from its start, as
    /// [`arc_length`] measures it, the span's end past its length: in the
    /// piece the length falls in, Newton's method on the 3-point rule's
    /// length from the piece's start, from the parameter in proportion,
    /// halving the piece's range where a step would leave it, until within
    /// [`SPAN_ERROR`] of the tolerance of the length, or after 64 steps,
    /// which halving alone takes to reach the parameter's precision. O(1).
    fn parameter_at(&self, length: f64) -> f64 {
        let speed = speed(&self.curve);
        let close = self.tolerance * SPAN_ERROR;
        let mut reached = 0.0;
        for &(a, b, piece) in &self.pieces[..self.count] {
            if reached + piece < length {
                reached += piece;
                continue;
            }
            let rest = length - reached;
            let (mut low, mut high) = (a, b);
            let mut t = if piece > 0.0 {
                a + (b - a) * (rest / piece)
            } else {
                a
            };
            for _ in 0..64 {
                let error = gauss(&speed, a, t) - rest;
                if error.abs() <= close {
                    break;
                }
                if error < 0.0 {
                    low = t;
                } else {
                    high = t;
                }
                let step = t - error / speed(t);
                // Infinite, where the speed vanishes, it halves too.
                t = if step > low && step < high {
                    step
                } else {
                    (low + high) * 0.5
                };
            }
            return t;
        }
        self.pieces[self.count - 1].1
    }
}

/// The subpaths of `path`, its points under `t`, curves flattened within
/// `tolerance`, and zero-length segments dropped; `None` once it would
/// pass [`MAX_VERTICES`], each checked before it is added. A curve is kept
/// only where it adds a vertex, so the curves are no more than the
/// vertices. O(c + s) for c commands and s segments.
fn flatten(path: &[Command], t: &Transform, tolerance: f64) -> Option<Flattened> {
    let mut out = Flattened::default();
    let mut current: Option<Open> = None;
    // The start of the last subpath and the current point, from the origin
    // of the path's space.
    let mut start = map(t, [0.0, 0.0]);
    let mut last = start;
    let mut points = 0;
    for command in path {
        let starts = match command {
            Command::Move(_) => true,
            Command::Close => false,
            _ => current.is_none(),
        };
        if starts {
            // The vertex a new subpath starts with.
            if points == MAX_VERTICES {
                return None;
            }
            points += 1;
        }
        let (end, controls): (V, [Option<V>; 2]) = match *command {
            Command::Move(p) => {
                if let Some(open) = current.take() {
                    out.end(open, false);
                }
                start = map(t, p);
                last = start;
                current = Some(out.open(start));
                continue;
            }
            Command::Close => {
                if let Some(mut open) = current.take() {
                    close(&mut out.vertices, open.vertices);
                    open.drawn = true;
                    out.end(open, true);
                }
                last = start;
                continue;
            }
            Command::Line(p) => (map(t, p), [None, None]),
            Command::Quad(c, p) => (map(t, p), [Some(map(t, c)), None]),
            Command::Cubic(c0, c1, p) => (map(t, p), [Some(map(t, c0)), Some(map(t, c1))]),
        };
        // A drawing command outside a subpath opens one at the current
        // point, the start of the last one after a close.
        let open = current.get_or_insert_with(|| out.open(last));
        open.drawn = true;
        let p0 = last;
        last = end;
        // The directions at its ends: toward the first control point that
        // differs from its start, and from the last that differs from its
        // end, as the curve's derivative points in the limit.
        let away = [controls[0], controls[1], Some(end)];
        let Some(leaving) = away.iter().flatten().find(|&&q| q != p0) else {
            // A segment of zero length.
            continue;
        };
        let toward = [controls[1], controls[0], Some(p0)];
        let arriving = toward.iter().flatten().find(|&&q| q != end).unwrap_or(&p0);
        let (leaving, arriving) = (unit(sub(*leaving, p0)), unit(sub(end, *arriving)));
        // A curve as a cubic, a quadratic raised to one, for its directions.
        let curve = match controls {
            [None, _] => None,
            [Some(c), None] => {
                let third = |p: V| add(p, scale(sub(c, p), 2.0 / 3.0));
                Some([p0, third(p0), third(end), end])
            }
            [Some(c0), Some(c1)] => Some([p0, c0, c1, end]),
        };
        // Its index among its subpath's curves once kept.
        let index = curve.map(|_| (out.curves.len() - open.curves) as u32);
        let first = out.vertices.len();
        let vertices = &mut out.vertices;
        // A cubic's inflections and cusps join its points, so that each
        // piece turns one way and its chord lies between its ends'
        // directions; a quadratic turns one way.
        let (turns, count) = match (controls, curve) {
            ([Some(_), Some(_)], Some(c)) => inflections(&c),
            _ => ([0.0; 2], 0),
        };
        let mut turned = 0;
        // Stops the curve at the point past the limit. A point inside a
        // curve takes its directions there, none where they vanish, and
        // holds its parameter until the next point's ends its span.
        let mut push = |q: V, at: f64| {
            if vertices.last().is_some_and(|v| v.p != q) {
                if points == MAX_VERTICES {
                    return false;
                }
                points += 1;
                let none = ([0.0; 2], [0.0; 2]);
                vertices.push(Vertex {
                    p: q,
                    tangents: curve.and_then(|c| directions(&c, at)).unwrap_or(none),
                    corner: false,
                    curve: index,
                    span: [at, 1.0],
                });
            }
            true
        };
        // The parameter of the last point passed on.
        let mut passed = 0.0;
        let mut emit = |q: V, at: f64| {
            while turned < count && turns[turned] < at {
                let t = turns[turned];
                turned += 1;
                // One within 2⁻³⁰ of a point's parameter is that point, and
                // would only leave a piece too short to hold a direction.
                let apart = 1.0 / f64::from(1u32 << 30);
                let c = curve.expect("a curve's inflections");
                if t - passed > apart && at - t > apart && !push(cubic(&c, t).0, t) {
                    return false;
                }
            }
            passed = at;
            push(q, at)
        };
        let complete = match controls {
            [None, _] => emit(end, 1.0),
            [Some(c), None] => quad_points(p0, c, end, tolerance, true, &mut emit),
            [Some(c0), Some(c1)] => cubic_points(p0, c0, c1, end, tolerance, &mut emit),
        };
        if !complete {
            return None;
        }
        let n = vertices.len();
        if n == first {
            continue;
        }
        out.curves.extend(curve);
        let from = &mut vertices[first - 1];
        // A subpath's start has no arriving direction but its leaving one.
        let arrived = if first == open.vertices + 1 {
            leaving
        } else {
            from.tangents.0
        };
        from.tangents = (arrived, leaving);
        (from.curve, from.span[0]) = (index, 0.0);
        for k in first - 1..n - 1 {
            vertices[k].span[1] = vertices[k + 1].span[0];
        }
        // Where both derivatives vanish, the chords turn round there.
        for k in first..n - 1 {
            if vertices[k].tangents.0 == [0.0; 2] {
                let chord = |i: usize| unit(sub(vertices[i + 1].p, vertices[i].p));
                vertices[k].tangents = (chord(k - 1), chord(k));
            }
        }
        let last = vertices.last_mut().expect("a vertex");
        (last.tangents, last.corner) = ((arriving, arriving), true);
    }
    if let Some(open) = current {
        out.end(open, false);
    }
    Some(out)
}

/// Closes the subpath whose vertices start at `first` in `vertices`, the
/// last ones, with a line back to its start, unless it ends there, and
/// gives its start the closing segment's arriving direction. O(1).
fn close(vertices: &mut Vec<Vertex>, first: usize) {
    if vertices.len() - first < 2 {
        return;
    }
    let start = vertices[first].p;
    let arriving = if vertices[vertices.len() - 1].p == start {
        // The vertex before it keeps the span of the curve that ends there.
        vertices.pop().expect("a vertex").tangents.0
    } else {
        let last = vertices.last_mut().expect("a vertex");
        let direction = unit(sub(start, last.p));
        (last.tangents.1, last.curve) = (direction, None);
        direction
    };
    vertices[first].tangents.0 = arriving;
}

/// A valid dash pattern: its lengths, repeated to an even count, their
/// sum, and the offset in [0, sum).
struct Pattern {
    lengths: Vec<f64>,
    sum: f64,
    offset: f64,
}

/// The dash pattern of `style`, `None` for the undashed stroke: no dashes,
/// a negative or non-finite length, or a zero or non-finite sum. O(n) for
/// n lengths.
fn pattern(style: &StrokeStyle) -> Option<Pattern> {
    if style
        .dashes
        .iter()
        .any(|&length| !(length >= 0.0 && length.is_finite()))
    {
        return None;
    }
    let mut lengths: Vec<f64> = style.dashes.iter().map(|&v| f64::from(v)).collect();
    if lengths.len() % 2 == 1 {
        lengths.extend_from_within(..);
    }
    let sum: f64 = lengths.iter().sum();
    if !(sum > 0.0 && sum.is_finite()) {
        return None;
    }
    let offset = f64::from(style.dash_offset);
    let offset = if offset.is_finite() {
        offset.rem_euclid(sum)
    } else {
        0.0
    };
    Some(Pattern {
        lengths,
        sum,
        // rem_euclid may round up to the sum itself.
        offset: if offset < sum { offset } else { 0.0 },
    })
}

/// The most steps `pattern` takes over subpaths of `lengths` ([`distances`]):
/// each takes the pattern's lengths in turn until it ends. O(s) for s
/// subpaths.
fn dash_steps(pattern: &Pattern, lengths: impl Iterator<Item = f64>) -> f64 {
    let count = pattern.lengths.len() as f64;
    lengths
        .map(|length| (length / pattern.sum + 2.0) * count)
        .sum()
}

/// Appends to `out` the distance along `subpath` of each of its vertices
/// from the first, and last its length, its closing segment included, as
/// SVG 2 measures it, along the path itself: a line's segment by its
/// chord, and a curve's by the curve's length over its span
/// ([`arc_length`]), each within an estimated [`SPAN_ERROR`] of
/// `tolerance`; each halving the curves' lengths take is added to `work`.
/// O(n) for n vertices.
fn distances(subpath: Subpath, tolerance: f64, work: &mut u64, out: &mut Vec<f64>) {
    let vertices = subpath.vertices;
    let closing = (subpath.closed && vertices.len() > 1).then(|| &vertices[0]);
    let mut total = 0.0;
    out.push(total);
    for (from, to) in vertices.iter().zip(vertices.iter().skip(1).chain(closing)) {
        total += match from.curve {
            Some(curve) => {
                let curve = &subpath.curves[curve as usize];
                let (length, halvings) = arc_length(curve, from.span, tolerance);
                *work += halvings as u64;
                length
            }
            None => {
                let d = sub(to.p, from.p);
                d[0].hypot(d[1])
            }
        };
        out.push(total);
    }
}

/// The start and end distances of the dashes along a subpath of `length`,
/// as SVG 2's dash positions: the pattern restarts on each subpath at the
/// offset. The last end is `length` itself when the subpath ends inside a
/// dash. O(d + n) for d steps and n lengths.
fn positions(length: f64, pattern: &Pattern) -> Vec<(f64, f64)> {
    let lengths = &pattern.lengths;
    let mut positions = Vec::new();
    let mut index = 0;
    let mut reached = lengths[0];
    while reached < pattern.offset && index + 1 < lengths.len() {
        index += 1;
        reached += lengths[index];
    }
    let mut position = (reached - pattern.offset).min(length);
    if index % 2 == 0 {
        positions.push((0.0, position));
    }
    while position < length {
        index = (index + 1) % lengths.len();
        let end = if lengths[index] < length - position {
            position + lengths[index]
        } else {
            length
        };
        if index % 2 == 0 {
            positions.push((position, end));
        }
        position = end;
    }
    positions
}

/// Strokes the dashes of `subpath` under `pattern` into `outliner`, its
/// vertices at `distances` along it ([`distances`]). A closed subpath
/// whose first and last dashes meet at its start joins them into one dash
/// through the start, with its join, as SVG closes a subpath with a join;
/// one dash all around draws it undashed. O(n + d + j) for n vertices, d
/// steps, and j join, cap, and fold segments.
fn dash(subpath: Subpath, distances: &[f64], pattern: &Pattern, outliner: &mut Outliner) {
    if subpath.vertices.len() < 2 {
        if !positions(0.0, pattern).is_empty() {
            outliner.subpath(subpath);
        }
        return;
    }
    // A closed subpath's vertices end with a copy of its start.
    let mut vertices = Vec::with_capacity(subpath.vertices.len() + 1);
    vertices.extend_from_slice(subpath.vertices);
    if subpath.closed {
        vertices.push(vertices[0]);
    }
    let length = distances[distances.len() - 1];
    let mut dashes = positions(length, pattern);
    if subpath.closed && dashes == [(0.0, length)] {
        outliner.subpath(subpath);
        return;
    }
    let curves = subpath.curves;
    let tolerance = outliner.tolerance;
    let mut cutter = Cutter::new(&vertices, distances, curves, tolerance);
    // The first dash, to join to the last.
    let wrap = match (dashes.first(), dashes.last()) {
        (Some(&(start, first)), Some(&(_, last)))
            if subpath.closed
                && dashes.len() > 1
                && start == 0.0
                && first > 0.0
                && last == length =>
        {
            dashes.remove(0);
            Some(first)
        }
        _ => None,
    };
    let count = dashes.len();
    for (index, &(start, end)) in dashes.iter().enumerate() {
        let mut piece = cutter.cut(start, end);
        if let (Some(first), true) = (wrap, index + 1 == count) {
            let mut head = Cutter::new(&vertices, distances, curves, tolerance);
            // The piece ends at the closing copy of the start; the first
            // dash's start takes its place, with both of its directions and
            // its span as that dash ends it, so it joins there.
            piece.pop();
            let first = head.cut(0.0, first);
            piece.reserve_exact(first.len());
            piece.extend(first);
        }
        if piece.len() > 1 {
            outliner.open(&piece, curves);
        } else {
            // Both caps take SVG 2's direction of the path at the dash's
            // distance: the leaving one at a vertex, as [`Cutter::point`]
            // gives it, which at the end of an open subpath is the
            // arriving one.
            outliner.dot(piece[0].p, piece[0].tangents.1);
        }
        if outliner.overflow {
            return;
        }
    }
}

/// Cuts dashes from a flattened subpath by distance along the path, in
/// increasing order.
struct Cutter<'a> {
    vertices: &'a [Vertex],
    /// The distance of each vertex from the first ([`distances`]).
    distances: &'a [f64],
    /// The curves the vertices refer to.
    curves: &'a [[V; 4]],
    /// The tolerance the distances are measured within.
    tolerance: f64,
    /// The segment the last dash ended on.
    cursor: usize,
    /// The curve's span last cut inside, measured, and its segment, which
    /// the cuts after it, in increasing order, mostly fall in.
    measured: Option<(usize, Measured)>,
}

impl<'a> Cutter<'a> {
    /// Cuts from the start of `vertices`, at `distances` along them, of
    /// `curves`, measured within `tolerance`. O(1).
    fn new(
        vertices: &'a [Vertex],
        distances: &'a [f64],
        curves: &'a [[V; 4]],
        tolerance: f64,
    ) -> Cutter<'a> {
        Cutter {
            vertices,
            distances,
            curves,
            tolerance,
            cursor: 0,
            measured: None,
        }
    }

    /// The segment a dash starting at `distance` starts on: the later one
    /// at a vertex. Amortised O(1) over increasing distances.
    fn segment_from(&mut self, distance: f64) -> usize {
        let last = self.vertices.len() - 2;
        while self.cursor < last && self.distances[self.cursor + 1] <= distance {
            self.cursor += 1;
        }
        self.cursor
    }

    /// The point at `distance` along segment `segment`, with the path's
    /// directions there: an end vertex within 2⁻⁴⁰ of the segment's far
    /// end's distance of it, or where the curve's parameter is the
    /// vertex's; along a line its point, with its direction; inside a
    /// curve the curve's point at the parameter where its length from the
    /// vertex reaches the distance ([`Measured::parameter_at`]), its span's
    /// pieces kept for the next cut, with the curve's
    /// directions there ([`directions`]), the chord's where they vanish, so
    /// that the pieces on either side are chords of the curve. Its
    /// parameter starts the span it leaves along. O(1).
    fn point(&mut self, segment: usize, distance: f64) -> Vertex {
        let (d0, d1) = (self.distances[segment], self.distances[segment + 1]);
        // Within rounding of the distance, as at a vertex, so that no
        // piece is too short to hold a direction.
        let near = d1 / f64::from(1u32 << 30) / f64::from(1u32 << 10);
        if distance - d0 <= near {
            return self.vertices[segment];
        }
        if d1 - distance <= near {
            return self.vertices[segment + 1];
        }
        let from = self.vertices[segment];
        let (a, b) = (from.p, self.vertices[segment + 1].p);
        let chord = unit(sub(b, a));
        let [t0, t1] = from.span;
        let (p, tangents, at) = match from.curve {
            Some(curve) => {
                let c = &self.curves[curve as usize];
                if !matches!(&self.measured, Some((s, _)) if *s == segment) {
                    self.measured = None;
                }
                let tolerance = self.tolerance;
                let (_, measured) = self
                    .measured
                    .get_or_insert_with(|| (segment, Measured::new(c, from.span, tolerance)));
                let at = measured.parameter_at(distance - d0);
                if at == t0 || at == t1 {
                    return self.vertices[if at == t0 { segment } else { segment + 1 }];
                }
                (
                    cubic(c, at).0,
                    directions(c, at).unwrap_or((chord, chord)),
                    at,
                )
            }
            None => {
                let f = (distance - d0) / (d1 - d0);
                (add(a, scale(sub(b, a), f)), (chord, chord), t0)
            }
        };
        Vertex {
            p,
            tangents,
            corner: false,
            curve: from.curve,
            span: [at, t1],
        }
    }

    /// The vertices of the dash from `start` to `end`, the polyline's own
    /// between, with no two consecutive points equal, the one point at
    /// `start` for a dash of zero length, in a list of just their room; an
    /// end inside a segment ends the span of the vertex before it. O(k) for
    /// k vertices in it, amortised over increasing dashes.
    fn cut(&mut self, start: f64, end: f64) -> Vec<Vertex> {
        let mut segment = self.segment_from(start);
        let from = self.point(segment, start);
        if end == start {
            return vec![from];
        }
        // The segment the end falls on.
        let mut to = segment;
        while to + 1 < self.vertices.len() - 1 && self.distances[to + 1] < end {
            to += 1;
        }
        let mut out = Vec::with_capacity(to - segment + 2);
        out.push(from);
        // Where rounding puts a vertex onto the start's cut, the vertex
        // starts the dash, with its own directions and span.
        let push = |vertex: Vertex, out: &mut Vec<Vertex>| {
            if out[out.len() - 1].p != vertex.p {
                out.push(vertex);
            } else if out.len() == 1 {
                out[0] = vertex;
            }
        };
        while segment < to {
            segment += 1;
            push(self.vertices[segment], &mut out);
        }
        let mut last = self.point(segment, end);
        // An end found before the start, as a dash shorter than the
        // precision its ends are found to may find it, is the start.
        let first = out[0];
        if out.len() == 1
            && !last.corner
            && last.curve == first.curve
            && last.span[0] < first.span[0]
        {
            last = first;
        }
        let before = out.len() - 1;
        // A vertex keeps its span to the next, which a corner, whose span
        // starts its own segment, does not hold.
        if out[before].p != last.p && !last.corner {
            out[before].span[1] = last.span[0];
        }
        push(last, &mut out);
        self.cursor = segment;
        out
    }
}

/// The shape on the outer side of a turn.
#[derive(Clone, Copy)]
enum Shape {
    Miter,
    Bevel,
    /// A round join flattened as this arc.
    Round(Round),
}

/// A circular arc at half the width flattened within a tolerance: the
/// angle one segment turns at most, ⌈θ / (2 acos(1 − tol / r))⌉ segments
/// for a turn θ, or `None` when r ≤ tol / 2 and every arc takes one; and
/// the largest |cross| / dot of unit directions, the tangent of their
/// turn, that certainly turns within one segment, 0 for none.
#[derive(Clone, Copy)]
struct Round {
    step: Option<f64>,
    single: f64,
}

impl Round {
    /// The arc at half width `half` within `tolerance`. O(1).
    fn new(half: f64, tolerance: f64) -> Round {
        if half <= tolerance * 0.5 {
            return Round {
                step: None,
                single: f64::INFINITY,
            };
        }
        let step = 2.0 * (1.0 - tolerance / half).acos();
        // A tangent 2⁻²⁰ short of the step's keeps a turn 2⁻²¹ tan(step)
        // cos²(step) short of it, far more than its arctangent's error,
        // where the step is not near a right angle.
        let single = if step < 1.5 {
            step.tan() * (1.0 - 1.0 / f64::from(1u32 << 20))
        } else {
            0.0
        };
        Round {
            step: Some(step),
            single,
        }
    }

    /// The segments of an arc of `angle` radians, at least one. O(1).
    fn segments(self, angle: f64) -> usize {
        match self.step {
            None => 1,
            Some(step) => ((angle.abs() / step).ceil() as usize).max(1),
        }
    }

    /// An arc of `angle` radians: its segments, and the sine and cosine of
    /// each one's turn where it takes more than one. O(1).
    fn turn(self, angle: f64) -> Turn {
        let count = self.segments(angle);
        let (sin, cos) = if count > 1 {
            (angle / count as f64).sin_cos()
        } else {
            (0.0, 1.0)
        };
        Turn { count, sin, cos }
    }
}

/// An arc's segments and each one's turn, as [`Round::turn`] gives them.
#[derive(Clone, Copy)]
struct Turn {
    count: usize,
    sin: f64,
    cos: f64,
}

/// Offsets flattened subpaths into contours.
struct Outliner {
    /// Half the width.
    half: f64,
    /// The tolerance it is flattened within.
    tolerance: f64,
    cap: Cap,
    join: Join,
    limit: f64,
    /// The round joins and caps, and the turns inside a curve, whose
    /// vertices lie on it, flattened within the tolerance.
    round: Round,
    /// A round cap's half turn.
    cap_arc: Turn,
    /// The contours' points, and the end of each contour in them.
    points: Vec<V>,
    ends: Vec<usize>,
    /// The sides of the contour being built, kept for the next.
    left: Vec<V>,
    right: Vec<V>,
    /// A fold's run of crossings and the far ends of its normals, kept
    /// for the next ([`Outliner::beyond`]).
    fan: Vec<V>,
    rim: Vec<V>,
    /// The most points one vertex adds to both sides and the folds before
    /// it: its three turns, and each side's fold of the piece that ends
    /// there. A start or an end with its turn and caps, or a dot, adds no
    /// more.
    step: usize,
    /// Whether a step would have passed [`MAX_POINTS`].
    overflow: bool,
}

/// Appends `p` unless it repeats the last point. O(1).
fn push(out: &mut Vec<V>, p: V) {
    if out.last() != Some(&p) {
        out.push(p);
    }
}

/// Where the segment from `a.0` to `a.1` crosses the one from `b.0` to
/// `b.1`, strictly inside both; `None` where they do not cross or run
/// parallel. O(1).
fn crossing(a: (V, V), b: (V, V)) -> Option<V> {
    let (r, s, e) = (sub(a.1, a.0), sub(b.1, b.0), sub(b.0, a.0));
    let det = r[0] * s[1] - r[1] * s[0];
    // NaN or infinite where they run parallel, which fails both.
    let along = (e[0] * s[1] - e[1] * s[0]) / det;
    let other = (e[0] * r[1] - e[1] * r[0]) / det;
    (along > 0.0 && along < 1.0 && other > 0.0 && other < 1.0).then(|| add(a.0, scale(r, along)))
}

/// The path's direction `d` where it turns from or to `chord` by less than
/// a right angle, which the inner side of the turn between them takes as
/// its own ([`Outliner::turn`]); `None` from a right angle on, where the
/// inner side runs through the vertex. O(1).
fn own(chord: V, d: V) -> Option<V> {
    (chord[0] * d[0] + chord[1] * d[1] > 0.0).then_some(d)
}

impl Outliner {
    /// Strokes the whole of `subpath`. O(n + j) for n vertices and j join,
    /// cap, and fold segments.
    fn subpath(&mut self, subpath: Subpath) {
        let vertices = subpath.vertices;
        if vertices.len() < 2 {
            // A zero-length subpath, oriented along +x.
            self.dot(vertices[0].p, [1.0, 0.0]);
        } else if subpath.closed {
            self.closed(vertices, subpath.curves);
        } else {
            self.open(vertices, subpath.curves);
        }
    }

    fn style_shape(&self) -> Shape {
        match self.join {
            Join::Miter => Shape::Miter,
            Join::Bevel => Shape::Bevel,
            Join::Round => Shape::Round(self.round),
        }
    }

    /// Adds `contour`, built within the room [`Outliner::room`] found,
    /// unless it encloses nothing. O(n) for its n points.
    fn emit(&mut self, contour: &[V]) {
        let contour = match contour {
            [first, rest @ .., last] if first == last => &contour[..rest.len() + 1],
            _ => contour,
        };
        if contour.len() < 3 {
            return;
        }
        self.points.extend_from_slice(contour);
        self.ends.push(self.points.len());
    }

    /// Whether the outline has room for one more step after the `pending`
    /// points of the contour being built, noting an overflow when not.
    /// O(1).
    fn room(&mut self, pending: usize) -> bool {
        self.overflow |= self.points.len() + pending + self.step > MAX_POINTS;
        !self.overflow
    }

    /// Appends the points strictly inside the arc `turn` around `centre`
    /// from `centre + from`, counterclockwise for a positive turn. O(k) for
    /// its k segments.
    fn arc(centre: V, from: V, turn: Turn, out: &mut Vec<V>) {
        let Turn { count, sin, cos } = turn;
        let mut v = from;
        for _ in 1..count {
            v = [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos];
            push(out, add(centre, v));
        }
    }

    /// Appends the points of the turn at `p` from direction `a` to `b`
    /// after each side's offset of `a`, ending with its offset of `b`: the
    /// outer side gets `shape`; the inner side runs through `p`, or, given
    /// the path's own direction `own` there, takes only its offset, where
    /// the stroke of a curve, swept by the curve's own normals, ends. A
    /// reversal counts as a left turn, so its right side is outer. O(k) for
    /// k arc segments.
    fn turn(
        &self,
        p: V,
        (a, b): (V, V),
        shape: Shape,
        own: Option<V>,
        left: &mut Vec<V>,
        right: &mut Vec<V>,
    ) {
        let h = self.half;
        let cross = a[0] * b[1] - a[1] * b[0];
        let dot = a[0] * b[0] + a[1] * b[1];
        if cross == 0.0 && dot > 0.0 {
            push(left, add(p, scale(normal(b), h)));
            push(right, sub(p, scale(normal(b), h)));
            return;
        }
        // Whether it turns left, by its angle, and the arc of a round outer
        // side; a turn within one segment's leaves the arc without points,
        // so its angle matters only by its sign, cross's, as for the other
        // shapes, and a reversal's is π.
        let (left_turn, arc) = match shape {
            Shape::Round(round) if !(dot > 0.0 && cross.abs() <= dot * round.single) => {
                let angle = if cross == 0.0 { PI } else { cross.atan2(dot) };
                (angle > 0.0, Some(round.turn(angle)))
            }
            _ => (cross == 0.0 || (cross > 0.0 && !dot.is_nan()), None),
        };
        // The outer side's offset sign: the right side, −1, for a left
        // turn.
        let (outer, inner, side) = if left_turn {
            (right, left, -1.0)
        } else {
            (left, right, 1.0)
        };
        match own {
            Some(d) => push(inner, add(p, scale(normal(d), -side * h))),
            None => {
                push(inner, add(p, scale(normal(a), -side * h)));
                push(inner, p);
                push(inner, add(p, scale(normal(b), -side * h)));
            }
        }
        push(outer, add(p, scale(normal(a), side * h)));
        match shape {
            Shape::Bevel => {}
            Shape::Miter => {
                // The miter is h / cos(α/2) long for a turn of α, so
                // within the limit × width when 2 / (1 + cos α) ≤ limit².
                if (1.0 + dot) * self.limit * self.limit >= 2.0 {
                    let tip = scale(add(normal(a), normal(b)), side * h / (1.0 + dot));
                    push(outer, add(p, tip));
                }
            }
            Shape::Round(_) => {
                if let Some(turn) = arc {
                    Self::arc(p, scale(normal(a), side * h), turn, outer);
                }
            }
        }
        push(outer, add(p, scale(normal(b), side * h)));
    }

    /// The points each side starts with where a piece along `chord` ends
    /// at `p`, arriving along the path's direction `d`, as the turn from
    /// the chord to `d` makes them ([`Outliner::turn`]): the chord's
    /// offsets, but on the inner side of a turn of less than a right angle
    /// d's own. (left, right). O(1).
    fn ends(&self, p: V, chord: V, d: V) -> (V, V) {
        let h = self.half;
        let cross = chord[0] * d[1] - chord[1] * d[0];
        let dot = chord[0] * d[0] + chord[1] * d[1];
        let (mut left, mut right) = (
            add(p, scale(normal(chord), h)),
            sub(p, scale(normal(chord), h)),
        );
        if dot > 0.0 && cross > 0.0 {
            left = add(p, scale(normal(d), h));
        } else if dot > 0.0 && cross < 0.0 {
            right = sub(p, scale(normal(d), h));
        }
        (left, right)
    }

    /// Appends the turns at `vertex`, arriving along `chord_in` and leaving
    /// along `chord_out`: round from the chord to the path's arriving
    /// direction, its join to the leaving one, the style's at a corner and
    /// round inside a curve, and round to the next chord, each inner side
    /// at the path's own normal where it turns from its chord by less than
    /// a right angle ([`own`]). Where the path's one direction there lies
    /// between the chords, as inside most curves, one round turn spans
    /// them. O(k) for k arc segments.
    fn vertex(
        &self,
        vertex: &Vertex,
        (chord_in, chord_out): (V, V),
        left: &mut Vec<V>,
        right: &mut Vec<V>,
    ) {
        let (p, round) = (vertex.p, Shape::Round(self.round));
        let (arriving, leaving) = vertex.tangents;
        let cross = |a: V, b: V| a[0] * b[1] - a[1] * b[0];
        let dot = |a: V, b: V| a[0] * b[0] + a[1] * b[1];
        if arriving == leaving
            && dot(chord_in, arriving) > 0.0
            && dot(arriving, chord_out) > 0.0
            && cross(chord_in, arriving) * cross(arriving, chord_out) >= 0.0
        {
            self.turn(p, (chord_in, chord_out), round, Some(arriving), left, right);
            return;
        }
        let join = if vertex.corner {
            self.style_shape()
        } else {
            round
        };
        let ending = own(chord_in, arriving);
        self.turn(p, (chord_in, arriving), round, ending, left, right);
        self.turn(p, (arriving, leaving), join, None, left, right);
        let starting = own(chord_out, leaving);
        self.turn(p, (leaving, chord_out), round, starting, left, right);
    }

    /// The side of the piece from `from` to `to` that its own normals
    /// bound, converging, and how that side is cut: where the normals
    /// that bound a side, from `from` to its last point and from `to` to
    /// its point of `ends`, (left, right), cross, as on a curve tighter
    /// than half the width, the side folds over there: it runs through the
    /// crossing, keeping the triangle short of it, and a contour of the
    /// rectangles' orientation adds the triangle beyond, which the normals
    /// between sweep past the centre of curvature, as SVG 2's stroke, their
    /// union, holds it, one contour for each run of folds of one
    /// orientation ([`Outliner::beyond`]). Along a curve, the side its own normals bound is
    /// cut further at the curve's normals from points of the chord at equal
    /// steps of its parameter, each cut the same way: ⌈√(e / tol)⌉ steps
    /// for e the distance of the middle normal's far end from its
    /// neighbours' midpoint, as the error of joining them by a line falls
    /// with the steps' square, and, where it folds, at least as many as a
    /// round join of the turn between its end normals takes, which keeps a
    /// circle's fold, an arc of at most half the width about the centre of
    /// curvature, within the tolerance; at most a half turn's. O(k) for k
    /// steps.
    fn fold(
        &mut self,
        (from, to): (&Vertex, &Vertex),
        ends: (V, V),
        curves: &[[V; 4]],
        left: &mut Vec<V>,
        right: &mut Vec<V>,
    ) {
        let h = self.half;
        let along = sub(to.p, from.p);
        let cross = |u: V, v: V| u[0] * v[1] - u[1] * v[0];
        let dot = |u: V, v: V| u[0] * v[0] + u[1] * v[1];
        let (leaving, arriving) = (from.tangents.1, to.tangents.0);
        // The side the curve turns toward from the chord at its end, and
        // not away from at its start, +1 for the left: where both its
        // ends' sides are its own normals'.
        let own = if dot(leaving, along) > 0.0 && dot(along, arriving) > 0.0 {
            let (start, end) = (cross(leaving, along), cross(along, arriving));
            if end > 0.0 && start >= 0.0 {
                1.0
            } else if end < 0.0 && start <= 0.0 {
                -1.0
            } else {
                0.0
            }
        } else {
            0.0
        };
        let curve = from.curve.map(|c| &curves[c as usize]);
        let [t0, t1] = from.span;
        // The curve's normal on `side` at the fraction `f` of the piece,
        // from the chord's point there, unless it leaves the chord on the
        // other side.
        let at = |f: f64, side: f64| {
            let (_, d) = curve.and_then(|c| directions(c, t0 + (t1 - t0) * f))?;
            let base = add(from.p, scale(along, f));
            (dot(d, along) > 0.0).then(|| (base, add(base, scale(normal(d), side * h))))
        };
        let most = self.round.segments(PI);
        for (side, end, sign) in [(left, ends.0, 1.0), (right, ends.1, -1.0)] {
            let start = side[side.len() - 1];
            let folds = crossing((from.p, start), (to.p, end)).is_some();
            let mut steps = 1;
            if sign == own {
                if let Some((_, far)) = at(0.5, sign) {
                    let e = sub(far, scale(add(start, end), 0.5));
                    let error = e[0].hypot(e[1]) / self.tolerance;
                    // NaN, from a tolerance or half width out of range, takes one.
                    steps = (error.sqrt().ceil() as usize).clamp(1, most);
                }
                if folds {
                    let (u, w) = (sub(start, from.p), sub(end, to.p));
                    let turn = cross(u, w).atan2(dot(u, w));
                    steps = steps.max(self.round.segments(turn).min(most));
                }
            }
            if steps == 1 && !folds {
                continue;
            }
            let mut previous = (from.p, start);
            // The run of consecutive crossings: their points, the far ends
            // of the normals about them, and its triangles' orientation.
            let (mut fan, mut rim) = (std::mem::take(&mut self.fan), std::mem::take(&mut self.rim));
            let mut positive = false;
            // The far end of the last normal, which the side takes unless
            // crossings come on both sides of it: Xₖ, Eₖ₊₁, and Xₖ₊₁ lie
            // on one normal, so the side between them encloses nothing.
            let mut pending = None;
            for k in 1..=steps {
                let next = if k == steps {
                    (to.p, end)
                } else {
                    match at(k as f64 / steps as f64, sign) {
                        Some(normal) => normal,
                        None => continue,
                    }
                };
                match crossing(previous, next) {
                    Some(x) => {
                        if let Some(far) = pending.take().filter(|_| fan.is_empty()) {
                            push(side, far);
                        }
                        push(side, x);
                        let (a, b) = (sub(next.1, x), sub(previous.1, x));
                        let turns = a[0] * b[1] - a[1] * b[0] > 0.0;
                        if !fan.is_empty() && turns != positive {
                            self.beyond(&mut fan, &mut rim, positive);
                        }
                        if fan.is_empty() {
                            positive = turns;
                            rim.push(previous.1);
                        }
                        fan.push(x);
                        rim.push(next.1);
                    }
                    None => {
                        if let Some(far) = pending.take() {
                            push(side, far);
                        }
                        self.beyond(&mut fan, &mut rim, positive);
                    }
                }
                if k < steps {
                    pending = Some(next.1);
                }
                previous = next;
            }
            self.beyond(&mut fan, &mut rim, positive);
            (self.fan, self.rim) = (fan, rim);
        }
    }

    /// Adds the triangles beyond a run of consecutive crossings `fan`, each
    /// (Xₖ, Eₖ₊₁, Eₖ) for the far ends `rim` of the normals about them, all
    /// of one orientation, `positive` where it is the other than the
    /// rectangles', as one contour of the rectangles' orientation, unless
    /// the run is empty: (X₀ … Xₘ₋₁, Eₘ … E₀), whose winding is their sum,
    /// since Xₖ and Xₖ₊₁ lie on the normal through Eₖ₊₁. Empties both.
    /// O(m) for m crossings.
    fn beyond(&mut self, fan: &mut Vec<V>, rim: &mut Vec<V>, positive: bool) {
        if fan.is_empty() {
            return;
        }
        fan.extend(rim.iter().rev());
        if positive {
            fan.reverse();
        }
        self.emit(fan);
        fan.clear();
        rim.clear();
    }

    /// Appends the points of a cap at `p` along `d` strictly between the
    /// sides: around the front from the left side at an end, around the
    /// back from the right side at a start. O(k) for k arc segments.
    fn cap(&self, p: V, d: V, end: bool, out: &mut Vec<V>) {
        let sign = if end { 1.0 } else { -1.0 };
        let side = scale(normal(d), sign * self.half);
        match self.cap {
            Cap::Butt => {}
            Cap::Square => {
                let ahead = scale(d, sign * self.half);
                push(out, add(add(p, side), ahead));
                push(out, add(sub(p, side), ahead));
            }
            Cap::Round => Self::arc(p, side, self.cap_arc, out),
        }
    }

    /// Strokes an open polyline of distinct consecutive points, at least
    /// two, into one contour, the left side forward, the end cap, the right
    /// side back, and the start cap, each end cut across the path's own
    /// direction there, and a contour more for each fold of a side
    /// ([`Outliner::fold`]). O(n + j) for n vertices and j join, cap, and
    /// fold segments.
    fn open(&mut self, vertices: &[Vertex], curves: &[[V; 4]]) {
        let h = self.half;
        let n = vertices.len();
        let chord = |i: usize| unit(sub(vertices[i + 1].p, vertices[i].p));
        if !self.room(0) {
            return;
        }
        let (mut left, mut right) = self.sides();
        let (first, last) = (vertices[0], vertices[n - 1]);
        let (start, end) = (first.tangents.1, last.tangents.0);
        let round = Shape::Round(self.round);
        push(&mut left, add(first.p, scale(normal(start), h)));
        push(&mut right, sub(first.p, scale(normal(start), h)));
        // Each chord is taken once, as the one leaving a vertex and then
        // the one arriving at the next.
        let mut before = chord(0);
        self.turn(
            first.p,
            (start, before),
            round,
            own(before, start),
            &mut left,
            &mut right,
        );
        for (i, vertex) in vertices.iter().enumerate().skip(1) {
            if !self.room(left.len() + right.len()) {
                return;
            }
            let ends = self.ends(vertex.p, before, vertex.tangents.0);
            self.fold(
                (&vertices[i - 1], vertex),
                ends,
                curves,
                &mut left,
                &mut right,
            );
            if i + 1 < n {
                let after = chord(i);
                self.vertex(vertex, (before, after), &mut left, &mut right);
                before = after;
            }
        }
        if !self.room(left.len() + right.len()) {
            return;
        }
        self.turn(
            last.p,
            (before, end),
            round,
            own(before, end),
            &mut left,
            &mut right,
        );
        self.cap(last.p, end, true, &mut left);
        for &p in right.iter().rev() {
            push(&mut left, p);
        }
        self.cap(first.p, start, false, &mut left);
        self.emit(&left);
        (self.left, self.right) = (left, right);
    }

    /// Strokes a closed polyline of distinct consecutive points, at least
    /// two, closed from its last point to its first, into two contours,
    /// the left side and the right side reversed, and a contour more for
    /// each fold of a side. O(n + j) for n vertices and j join and fold
    /// segments.
    fn closed(&mut self, vertices: &[Vertex], curves: &[[V; 4]]) {
        let n = vertices.len();
        let chord = |i: usize| {
            let next = if i + 1 == n { 0 } else { i + 1 };
            unit(sub(vertices[next].p, vertices[i].p))
        };
        let (mut left, mut right) = self.sides();
        // Each chord is taken once, as the one leaving a vertex and then
        // the one arriving at the next; the sides start with the first
        // vertex's turns from the closing chord, whose fold comes last.
        let mut before = chord(n - 1);
        for (i, vertex) in vertices.iter().enumerate() {
            if !self.room(left.len() + right.len()) {
                return;
            }
            if i > 0 {
                let ends = self.ends(vertex.p, before, vertex.tangents.0);
                self.fold(
                    (&vertices[i - 1], vertex),
                    ends,
                    curves,
                    &mut left,
                    &mut right,
                );
            }
            let after = chord(i);
            self.vertex(vertex, (before, after), &mut left, &mut right);
            before = after;
        }
        if !self.room(left.len() + right.len()) {
            return;
        }
        let ends = (left[0], right[0]);
        self.fold(
            (&vertices[n - 1], &vertices[0]),
            ends,
            curves,
            &mut left,
            &mut right,
        );
        right.reverse();
        self.emit(&left);
        self.emit(&right);
        (self.left, self.right) = (left, right);
    }

    /// The emptied side buffers, taken from it until the contour they
    /// build is emitted. O(1).
    fn sides(&mut self) -> (Vec<V>, Vec<V>) {
        let (mut left, mut right) = (
            std::mem::take(&mut self.left),
            std::mem::take(&mut self.right),
        );
        left.clear();
        right.clear();
        (left, right)
    }

    /// Strokes a zero-length subpath or dash at `p`: the start and the end
    /// cap along `direction`, each closed through `p`, so a round cap
    /// draws a circle and a square one a square; a butt cap draws nothing.
    /// O(k) for k arc segments.
    fn dot(&mut self, p: V, direction: V) {
        if self.cap == Cap::Butt || !self.room(0) {
            return;
        }
        let side = scale(normal(direction), self.half);
        let (mut start, mut end) = self.sides();
        start.push(sub(p, side));
        self.cap(p, direction, false, &mut start);
        push(&mut start, add(p, side));
        self.emit(&start);
        end.push(add(p, side));
        self.cap(p, direction, true, &mut end);
        push(&mut end, sub(p, side));
        self.emit(&end);
        (self.left, self.right) = (start, end);
    }
}

/// The contours of `points` ending at `ends` under `t` as f32 points,
/// consecutive repeats dropped, and contours that enclose nothing
/// dropped, with the end of each contour kept; `None` when a point is not
/// finite. O(p) for p points.
fn finish(points: &[V], ends: &[usize], t: &Transform) -> Option<(Vec<[f32; 2]>, Vec<usize>)> {
    let [a, b, c, d, e, f] = t.map(f64::from);
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(points.len());
    let mut kept = Vec::with_capacity(ends.len());
    let mut from = 0;
    for &end in ends {
        let first = out.len();
        for &[x, y] in &points[from..end] {
            let p = [(a * x + c * y + e) as f32, (b * x + d * y + f) as f32];
            if !(p[0].is_finite() && p[1].is_finite()) {
                return None;
            }
            if out.len() == first || out.last() != Some(&p) {
                out.push(p);
            }
        }
        from = end;
        if out.len() > first + 1 && out[first] == out[out.len() - 1] {
            out.pop();
        }
        if out.len() >= first + 3 {
            kept.push(out.len());
        } else {
            out.truncate(first);
        }
    }
    Some((out, kept))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::IDENTITY;
    use crate::raster::{FillRule, rasterize};
    use crate::strips::Tiling;

    /// √3 / 2 and √2 / 2: the arc points of round caps and joins at the
    /// tests' tolerance.
    const S: f64 = 0.866_025_403_784_438_6;
    const Q: f64 = std::f64::consts::FRAC_1_SQRT_2;

    /// A width-2 style; half a width of 1 at a tolerance of 1/4 makes 3
    /// segments of a half circle and 2 of a quarter, since 2 acos(3/4) ≈
    /// 1,445.
    fn style(cap: Cap, join: Join) -> StrokeStyle {
        StrokeStyle {
            width: 2.0,
            cap,
            join,
            ..StrokeStyle::default()
        }
    }

    fn dashed(dashes: &[f32], offset: f32) -> StrokeStyle {
        StrokeStyle {
            dashes: dashes.to_vec(),
            dash_offset: offset,
            ..style(Cap::Butt, Join::Miter)
        }
    }

    /// The open polyline through `points`. O(n).
    fn polyline(points: &[[f32; 2]]) -> Vec<Command> {
        let mut path = vec![Command::Move(points[0])];
        path.extend(points[1..].iter().map(|&p| Command::Line(p)));
        path
    }

    fn square() -> Vec<Command> {
        let mut path = polyline(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]);
        path.push(Command::Close);
        path
    }

    fn contours(
        path: &[Command],
        style: &StrokeStyle,
        transform: &Transform,
    ) -> Vec<Vec<[f32; 2]>> {
        outline(path, style, transform, 0.25).unwrap_or_default()
    }

    /// Checks `actual` against `expected` point by point, within 10⁻⁵.
    /// O(p).
    fn assert_contours(actual: &[Vec<[f32; 2]>], expected: &[&[[f64; 2]]]) {
        let message = format!("{actual:?}\n  !=\n{expected:?}");
        assert_eq!(actual.len(), expected.len(), "{message}");
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(a.len(), e.len(), "{message}");
            for (p, q) in a.iter().zip(e.iter()) {
                let close =
                    (f64::from(p[0]) - q[0]).abs() < 1e-5 && (f64::from(p[1]) - q[1]).abs() < 1e-5;
                assert!(close, "{message}");
            }
        }
    }

    /// The filled area of `contours` as the rasteriser covers it,
    /// supersampled as the overlap flag makes it, and the pixels it
    /// touches. O(c + p).
    fn rasterized(contours: &[Vec<[f32; 2]>]) -> (f64, usize) {
        let path = Path::new(contours, true);
        let raster = path.raster(1.0);
        let side = raster.width.max(raster.height) as f32;
        let mut lines = Vec::new();
        assert!(path.lines(1.0, side, true, &mut lines, &mut Tiling::default()));
        let coverage = rasterize(raster.width, raster.height, FillRule::NonZero, true, &lines);
        let area = coverage.iter().map(|&c| f64::from(c)).sum::<f64>() / 255.0;
        (area, coverage.iter().filter(|&&c| c > 0).count())
    }

    /// Checks that the rasterised area of `contours` is `expected` within
    /// 1/255 per touched pixel. O(c + p).
    fn assert_area(contours: &[Vec<[f32; 2]>], expected: f64) {
        let (area, touched) = rasterized(contours);
        assert!(
            (area - expected).abs() <= touched as f64 / 255.0,
            "area {area}, expected {expected}"
        );
    }

    /// The nonzero winding of `contours` around `q`. O(p).
    fn winding(contours: &[Vec<[f32; 2]>], q: V) -> i32 {
        let mut winding = 0;
        for contour in contours {
            for (i, &a) in contour.iter().enumerate() {
                let b = contour[(i + 1) % contour.len()];
                let a = [f64::from(a[0]), f64::from(a[1])];
                let b = [f64::from(b[0]), f64::from(b[1])];
                let side = (b[0] - a[0]) * (q[1] - a[1]) - (q[0] - a[0]) * (b[1] - a[1]);
                if a[1] <= q[1] && q[1] < b[1] && side > 0.0 {
                    winding += 1;
                } else if b[1] <= q[1] && q[1] < a[1] && side < 0.0 {
                    winding -= 1;
                }
            }
        }
        winding
    }

    /// The area of a simple polygon. O(n).
    fn shoelace(points: &[[f64; 2]]) -> f64 {
        let mut twice = 0.0;
        for (i, a) in points.iter().enumerate() {
            let b = points[(i + 1) % points.len()];
            twice += a[0] * b[1] - b[0] * a[1];
        }
        twice.abs() * 0.5
    }

    #[test]
    fn caps_a_line_butt_square_and_round() {
        let path = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
        let butt = contours(&path, &style(Cap::Butt, Join::Miter), &IDENTITY);
        assert_contours(
            &butt,
            &[&[[0.0, 1.0], [10.0, 1.0], [10.0, -1.0], [0.0, -1.0]]],
        );
        assert_area(&butt, 20.0);
        let square = contours(&path, &style(Cap::Square, Join::Miter), &IDENTITY);
        assert_contours(
            &square,
            &[&[
                [0.0, 1.0],
                [10.0, 1.0],
                [11.0, 1.0],
                [11.0, -1.0],
                [10.0, -1.0],
                [0.0, -1.0],
                [-1.0, -1.0],
                [-1.0, 1.0],
            ]],
        );
        assert_area(&square, 24.0);
        // Each half circle is three 60° segments: half a hexagon.
        let round = contours(&path, &style(Cap::Round, Join::Miter), &IDENTITY);
        assert_contours(
            &round,
            &[&[
                [0.0, 1.0],
                [10.0, 1.0],
                [10.0 + S, 0.5],
                [10.0 + S, -0.5],
                [10.0, -1.0],
                [0.0, -1.0],
                [-S, -0.5],
                [-S, 0.5],
            ]],
        );
        assert_area(&round, 20.0 + 1.5 * 3f64.sqrt());
    }

    /// A left turn at (10, 0), y up: the right side, below and right, is
    /// outer, and the left side runs through the vertex.
    fn corner() -> Vec<Command> {
        polyline(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    }

    /// The corner's contour with `outer` as its join's points. O(n).
    fn with_outer(outer: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let mut points = vec![
            [0.0, 1.0],
            [10.0, 1.0],
            [10.0, 0.0],
            [9.0, 0.0],
            [9.0, 10.0],
            [11.0, 10.0],
            [11.0, 0.0],
        ];
        points.extend_from_slice(outer);
        points.extend([[10.0, -1.0], [0.0, -1.0]]);
        points
    }

    #[test]
    fn joins_miter_bevel_and_round() {
        // Two 20-unit rectangles overlapping in a unit square, and the
        // join's corner: a unit square, half of it, or two 45° triangles.
        let miter = contours(&corner(), &style(Cap::Butt, Join::Miter), &IDENTITY);
        assert_contours(&miter, &[&with_outer(&[[11.0, -1.0]])]);
        assert_area(&miter, 40.0);
        let bevel = contours(&corner(), &style(Cap::Butt, Join::Bevel), &IDENTITY);
        assert_contours(&bevel, &[&with_outer(&[])]);
        assert_area(&bevel, 39.5);
        let round = contours(&corner(), &style(Cap::Butt, Join::Round), &IDENTITY);
        assert_contours(&round, &[&with_outer(&[[10.0 + Q, -Q]])]);
        assert_area(&round, 39.0 + Q);
    }

    #[test]
    fn cuts_miters_past_the_limit_to_bevels() {
        // A right angle's miter is √2 widths long.
        let limited = |limit: f32| StrokeStyle {
            miter_limit: limit,
            ..style(Cap::Butt, Join::Miter)
        };
        let cut = contours(&corner(), &limited(1.41), &IDENTITY);
        assert_contours(&cut, &[&with_outer(&[])]);
        let kept = contours(&corner(), &limited(1.42), &IDENTITY);
        assert_contours(&kept, &[&with_outer(&[[11.0, -1.0]])]);
        // A negative limit is invalid, taken as the initial 4.
        assert_eq!(contours(&corner(), &limited(-1.0), &IDENTITY), kept);

        // A 30° corner's miter, 1 / sin 15° ≈ 3,86 widths, is within the
        // default limit: its tip lies that far from the vertex along the
        // bisector, at (10 + 2 + √3, −1).
        let (c, s) = (30f64.to_radians().cos(), 0.5);
        let end = [10.0 - 10.0 * c, 10.0 * s];
        let sharp = polyline(&[[0.0, 0.0], [10.0, 0.0], [end[0] as f32, end[1] as f32]]);
        let end = [f64::from(end[0] as f32), f64::from(end[1] as f32)];
        let miter = contours(&sharp, &style(Cap::Butt, Join::Miter), &IDENTITY);
        let tip = [12.0 + 3f64.sqrt(), -1.0];
        assert_contours(
            &miter,
            &[&[
                [0.0, 1.0],
                [10.0, 1.0],
                [10.0, 0.0],
                [10.0 - s, -c],
                [end[0] - s, end[1] - c],
                [end[0] + s, end[1] + c],
                [10.0 + s, c],
                tip,
                [10.0, -1.0],
                [0.0, -1.0],
            ]],
        );
        // The union: the first rectangle, then the second's outer edge, its
        // far end, and its inner edge back to where it leaves y = 1, at x =
        // 9,5 − √3 (1 + √3 / 2).
        let leave = 9.5 - 3f64.sqrt() * (1.0 + 3f64.sqrt() / 2.0);
        let union = [
            [0.0, -1.0],
            tip,
            [10.0 + s, c],
            [end[0] + s, end[1] + c],
            [end[0] - s, end[1] - c],
            [leave, 1.0],
            [0.0, 1.0],
        ];
        assert_area(&miter, shoelace(&union));

        // An 11° corner's, about 10,2 widths, is not: it is bevelled.
        let sharper = polyline(&[[0.0, 0.0], [10.0, 0.0], [0.0, 2.0]]);
        let cut = contours(&sharper, &style(Cap::Butt, Join::Miter), &IDENTITY);
        let n = [-2.0 / 104f64.sqrt(), -10.0 / 104f64.sqrt()];
        assert_contours(
            &cut,
            &[&[
                [0.0, 1.0],
                [10.0, 1.0],
                [10.0, 0.0],
                [10.0 + n[0], n[1]],
                [n[0], 2.0 + n[1]],
                [-n[0], 2.0 - n[1]],
                [10.0 - n[0], -n[1]],
                [10.0, -1.0],
                [0.0, -1.0],
            ]],
        );
        let bevel = contours(&sharper, &style(Cap::Butt, Join::Bevel), &IDENTITY);
        assert_eq!(cut, bevel);
        // An infinite limit cuts no miter.
        let unlimited = contours(&sharper, &limited(f32::INFINITY), &IDENTITY);
        assert_eq!(unlimited[0].len(), cut[0].len() + 1);
    }

    #[test]
    fn turns_back_at_a_cusp_through_its_outer_side() {
        // A reversal is a left turn here, so the right side gets the join,
        // a half circle ahead of the vertex, and the rectangle is covered
        // twice.
        let back = polyline(&[[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]]);
        let round = contours(&back, &style(Cap::Butt, Join::Round), &IDENTITY);
        let there = [
            [0.0, 1.0],
            [10.0, 1.0],
            [10.0, 0.0],
            [10.0, -1.0],
            [0.0, -1.0],
        ];
        let mut expected = there.to_vec();
        expected.extend([
            [0.0, 1.0],
            [10.0, 1.0],
            [10.0 + S, 0.5],
            [10.0 + S, -0.5],
            [10.0, -1.0],
            [0.0, -1.0],
        ]);
        assert_contours(&round, &[&expected]);
        assert_area(&round, 20.0 + 0.75 * 3f64.sqrt());
        assert_eq!(winding(&round, [5.0, 0.5]), -2);
        // A bevel or miter adds nothing: the miter would be infinite.
        let mut expected = there.to_vec();
        expected.extend([[0.0, 1.0], [10.0, 1.0], [10.0, -1.0], [0.0, -1.0]]);
        let bevel = contours(&back, &style(Cap::Butt, Join::Bevel), &IDENTITY);
        assert_contours(&bevel, &[&expected]);
        let miter = contours(&back, &style(Cap::Butt, Join::Miter), &IDENTITY);
        assert_eq!(bevel, miter);
        assert_area(&bevel, 20.0);
    }

    #[test]
    fn closes_a_subpath_with_its_join_into_two_contours() {
        // A counterclockwise square turns left at each corner: its outside
        // is the right side, whose miters make a 12-unit square, and its
        // inside the left side, running through each corner.
        let closed = contours(&square(), &style(Cap::Round, Join::Miter), &IDENTITY);
        let mut outer = vec![
            [-1.0, 0.0],
            [-1.0, -1.0],
            [0.0, -1.0],
            [10.0, -1.0],
            [11.0, -1.0],
            [11.0, 0.0],
            [11.0, 10.0],
            [11.0, 11.0],
            [10.0, 11.0],
            [0.0, 11.0],
            [-1.0, 11.0],
            [-1.0, 10.0],
        ];
        outer.reverse();
        let inner = [
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [10.0, 1.0],
            [10.0, 0.0],
            [9.0, 0.0],
            [9.0, 10.0],
            [10.0, 10.0],
            [10.0, 9.0],
            [0.0, 9.0],
            [0.0, 10.0],
            [1.0, 10.0],
        ];
        assert_contours(&closed, &[&inner, &outer]);
        assert_area(&closed, 144.0 - 64.0);
        assert_eq!(winding(&closed, [5.0, 5.0]), 0);
        // Closing at the start by a line of its own leaves the closing
        // segment zero-length; it is dropped, and the join stays.
        let mut explicit = polyline(&[
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [0.0, 0.0],
        ]);
        explicit.push(Command::Close);
        let round = style(Cap::Round, Join::Miter);
        assert_eq!(contours(&explicit, &round, &IDENTITY), closed);
        // Without the close, the ends are capped, not joined.
        explicit.pop();
        let open = contours(&explicit, &style(Cap::Butt, Join::Miter), &IDENTITY);
        assert_eq!(open.len(), 1);
        assert_area(&open, 80.0 - 1.0);
    }

    #[test]
    fn draws_zero_length_subpaths_as_dots_along_x() {
        let dot = |path: &[Command], cap, transform: &Transform| {
            contours(path, &style(cap, Join::Miter), transform)
        };
        let at = polyline(&[[5.0, 5.0], [5.0, 5.0]]);
        let round = dot(&at, Cap::Round, &IDENTITY);
        assert_contours(
            &round,
            &[
                &[[5.0, 4.0], [5.0 - S, 4.5], [5.0 - S, 5.5], [5.0, 6.0]],
                &[[5.0, 6.0], [5.0 + S, 5.5], [5.0 + S, 4.5], [5.0, 4.0]],
            ],
        );
        assert_area(&round, 1.5 * 3f64.sqrt());
        let square = dot(&at, Cap::Square, &IDENTITY);
        assert_contours(
            &square,
            &[
                &[[5.0, 4.0], [4.0, 4.0], [4.0, 6.0], [5.0, 6.0]],
                &[[5.0, 6.0], [6.0, 6.0], [6.0, 4.0], [5.0, 4.0]],
            ],
        );
        assert_area(&square, 4.0);
        assert!(dot(&at, Cap::Butt, &IDENTITY).is_empty());
        // A close draws a zero-length subpath; a lone move draws nothing.
        let closed = [Command::Move([5.0, 5.0]), Command::Close];
        assert_eq!(dot(&closed, Cap::Round, &IDENTITY), round);
        let alone = [Command::Move([5.0, 5.0])];
        assert!(dot(&alone, Cap::Round, &IDENTITY).is_empty());
        // So does a curve whose points all coincide.
        let curve = [
            Command::Move([5.0, 5.0]),
            Command::Cubic([5.0, 5.0], [5.0, 5.0], [5.0, 5.0]),
        ];
        assert_eq!(dot(&curve, Cap::Square, &IDENTITY), square);
        // The square is along user space's x, so a rotation turns it with
        // the path, and a non-scaling stroke keeps it along device x.
        let q = Q as f32;
        let rotation = [q, q, -q, q, 0.0, 0.0];
        let origin = polyline(&[[0.0, 0.0], [0.0, 0.0]]);
        let turned = dot(&origin, Cap::Square, &rotation);
        assert_contours(
            &turned,
            &[
                &[[Q, -Q], [0.0, -2.0 * Q], [-2.0 * Q, 0.0], [-Q, Q]],
                &[[-Q, Q], [0.0, 2.0 * Q], [2.0 * Q, 0.0], [Q, -Q]],
            ],
        );
        let device = contours(
            &origin,
            &StrokeStyle {
                non_scaling: true,
                ..style(Cap::Square, Join::Miter)
            },
            &rotation,
        );
        assert_contours(
            &device,
            &[
                &[[0.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [0.0, 1.0]],
                &[[0.0, 1.0], [1.0, 1.0], [1.0, -1.0], [0.0, -1.0]],
            ],
        );
    }

    /// Checks that `actual` is the rectangles of a width-2 horizontal
    /// line's dashes from x0 to x1. O(p).
    fn assert_dashes(actual: &[Vec<[f32; 2]>], spans: &[[f64; 2]]) {
        let expected: Vec<Vec<[f64; 2]>> = spans
            .iter()
            .map(|&[x0, x1]| vec![[x0, 1.0], [x1, 1.0], [x1, -1.0], [x0, -1.0]])
            .collect();
        let expected: Vec<&[[f64; 2]]> = expected.iter().map(|c| c.as_slice()).collect();
        assert_contours(actual, &expected);
    }

    #[test]
    fn dashes_by_arc_length_from_the_offset() {
        let line = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
        let dash = |dashes: &[f32], offset| contours(&line, &dashed(dashes, offset), &IDENTITY);
        assert_dashes(&dash(&[3.0, 2.0], 0.0), &[[0.0, 3.0], [5.0, 8.0]]);
        // An odd list repeats: 3 1 2 3 1 2.
        assert_dashes(
            &dash(&[3.0, 1.0, 2.0], 0.0),
            &[[0.0, 3.0], [4.0, 6.0], [9.0, 10.0]],
        );
        // The offset moves into the pattern; a negative one counts back
        // from its end.
        assert_dashes(&dash(&[3.0, 2.0], 4.0), &[[1.0, 4.0], [6.0, 9.0]]);
        assert_eq!(dash(&[3.0, 2.0], -1.0), dash(&[3.0, 2.0], 4.0));
        assert_eq!(dash(&[3.0, 2.0], 9.0), dash(&[3.0, 2.0], 4.0));
        // Zero-length dashes are dots with the caps.
        let dots = contours(
            &line,
            &StrokeStyle {
                cap: Cap::Square,
                ..dashed(&[0.0, 4.0], 0.0)
            },
            &IDENTITY,
        );
        assert_eq!(dots.len(), 6);
        assert_area(&dots, 12.0);
        for x in [0.0, 4.0, 8.0] {
            assert_ne!(winding(&dots, [x + 0.9, 0.9]), 0);
            assert_ne!(winding(&dots, [x - 0.9, -0.9]), 0);
        }
        // An array summing to 0, or with a negative or non-finite length,
        // draws the undashed stroke.
        let solid = dash(&[], 0.0);
        assert_dashes(&solid, &[[0.0, 10.0]]);
        for dashes in [
            &[0.0, 0.0][..],
            &[3.0, -1.0],
            &[f32::NAN, 1.0],
            &[f32::INFINITY],
        ] {
            assert_eq!(dash(dashes, 0.0), solid, "{dashes:?}");
        }
        assert_eq!(dash(&[3.0, 2.0], f32::NAN), dash(&[3.0, 2.0], 0.0));
        // A pattern of more steps than the limit gives an empty outline;
        // 10⁵ steps, 5 × 10⁴ dashes, are within it.
        assert!(dash(&[1e-6, 1e-6], 0.0).is_empty());
        assert_eq!(dash(&[1e-4, 1e-4], 0.0).len(), 50_000);
        let long = polyline(&[[0.0, 0.0], [70_000.0, 0.0]]);
        let many = contours(&long, &dashed(&[1.0, 1.0], 0.0), &IDENTITY);
        assert_eq!(many.len(), 35_000);
        // Dashes of zero length with butt caps draw nothing, past the limit
        // or within it.
        assert!(dash(&[0.0, 1e-6], 0.0).is_empty());
        assert!(dash(&[0.0, 1.0], 0.0).is_empty());
    }

    #[test]
    fn dashes_through_corners_with_their_joins() {
        // A dash over the corner gets its miter.
        let over = contours(&corner(), &dashed(&[12.0, 100.0], 0.0), &IDENTITY);
        assert_contours(
            &over,
            &[&[
                [0.0, 1.0],
                [10.0, 1.0],
                [10.0, 0.0],
                [9.0, 0.0],
                [9.0, 2.0],
                [11.0, 2.0],
                [11.0, 0.0],
                [11.0, -1.0],
                [10.0, -1.0],
                [0.0, -1.0],
            ]],
        );
        // A dash starting at the corner leaves along the next segment, one
        // ending there arrives along the last, and neither is joined.
        let from = contours(&corner(), &dashed(&[5.0, 5.0], 0.0), &IDENTITY);
        assert_contours(
            &from,
            &[
                &[[0.0, 1.0], [5.0, 1.0], [5.0, -1.0], [0.0, -1.0]],
                &[[9.0, 0.0], [9.0, 5.0], [11.0, 5.0], [11.0, 0.0]],
            ],
        );
        let to = contours(&corner(), &dashed(&[10.0, 5.0], 0.0), &IDENTITY);
        assert_contours(
            &to,
            &[
                &[[0.0, 1.0], [10.0, 1.0], [10.0, -1.0], [0.0, -1.0]],
                &[[9.0, 5.0], [9.0, 10.0], [11.0, 10.0], [11.0, 5.0]],
            ],
        );
        // A zero-length dash at the corner caps both ways along the path's
        // direction there, the leaving one, +y: half a square behind it and
        // half ahead, the whole square, and a round cap the whole circle.
        let dotted = |cap| {
            let style = StrokeStyle {
                cap,
                ..dashed(&[0.0, 10.0], 0.0)
            };
            contours(&corner(), &style, &IDENTITY)
        };
        let dot = dotted(Cap::Square);
        assert_eq!(dot.len(), 4);
        assert_contours(
            &dot[2..4],
            &[
                &[[11.0, 0.0], [11.0, -1.0], [9.0, -1.0], [9.0, 0.0]],
                &[[9.0, 0.0], [9.0, 1.0], [11.0, 1.0], [11.0, 0.0]],
            ],
        );
        assert_area(&dot[2..4], 4.0);
        let round = dotted(Cap::Round);
        assert_eq!(round.len(), 4);
        assert_area(&round[2..4], 1.5 * 3f64.sqrt());
        for q in [[9.5, -0.5], [10.5, -0.5], [9.5, 0.5], [10.5, 0.5]] {
            assert_ne!(winding(&round[2..4], q), 0, "{q:?}");
        }
    }

    #[test]
    fn joins_a_closed_subpaths_first_and_last_dashes() {
        // Dashes 0–30 and 35–40 of the 40-unit square meet at its start,
        // so they are one dash from 35 around to 30, mitered at (0, 0); it
        // ends with butt caps at (0, 10), where the 5-unit gap starts, and
        // at (0, 5).
        let merged = contours(&square(), &dashed(&[30.0, 5.0], 0.0), &IDENTITY);
        assert_eq!(merged.len(), 1);
        assert_area(&merged, 80.0 - 10.0);
        assert_ne!(winding(&merged, [-0.5, -0.5]), 0);
        assert_eq!(winding(&merged, [-0.5, 7.0]), 0);
        assert_eq!(winding(&merged, [-0.5, 10.5]), 0);
        // Dashes that do not reach the start are capped there.
        let apart = contours(&square(), &dashed(&[30.0, 5.0], 31.0), &IDENTITY);
        assert_eq!(apart.len(), 2);
        assert_eq!(winding(&apart, [-0.5, -0.5]), 0);
        // One dash all around, or exactly around, draws the closed stroke.
        let closed = contours(&square(), &style(Cap::Butt, Join::Miter), &IDENTITY);
        let around = |dash| contours(&square(), &dashed(&[dash, 10.0], 0.0), &IDENTITY);
        assert_eq!(around(50.0), closed);
        assert_eq!(around(40.0), closed);
    }

    #[test]
    fn strokes_in_user_space_or_device_space() {
        let wide = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let up = polyline(&[[0.0, 0.0], [0.0, 10.0]]);
        let user = contours(&up, &style(Cap::Butt, Join::Miter), &wide);
        assert_contours(
            &user,
            &[&[[-2.0, 0.0], [-2.0, 10.0], [2.0, 10.0], [2.0, 0.0]]],
        );
        let fixed = StrokeStyle {
            non_scaling: true,
            ..style(Cap::Butt, Join::Miter)
        };
        let device = contours(&up, &fixed, &wide);
        assert_contours(
            &device,
            &[&[[-1.0, 0.0], [-1.0, 10.0], [1.0, 10.0], [1.0, 0.0]]],
        );
        // Dash lengths are in the stroking space's units too.
        let across = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
        let user = contours(&across, &dashed(&[3.0, 2.0], 0.0), &wide);
        assert_dashes(&user, &[[0.0, 6.0], [10.0, 16.0]]);
        let device = contours(
            &across,
            &StrokeStyle {
                non_scaling: true,
                ..dashed(&[3.0, 2.0], 0.0)
            },
            &wide,
        );
        assert_dashes(
            &device,
            &[[0.0, 3.0], [5.0, 8.0], [10.0, 13.0], [15.0, 18.0]],
        );
    }

    #[test]
    fn flattens_within_the_tolerance_over_the_largest_stretch() {
        let shear = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        // (1 + √5) / 2, the golden ratio, stretches the shear's unit
        // circle most.
        assert!((largest_stretch(&shear) - (1.0 + 5f64.sqrt()) / 2.0).abs() < 1e-6);
        assert_eq!(largest_stretch(&[8.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 8.0);
        assert_eq!(largest_stretch(&[0.0, -3.0, 2.0, 0.0, 5.0, 5.0]), 3.0);
        // A half circle of radius 1 at 1/4 is 3 segments; at 1/32, 2
        // acos(31/32) ≈ 0,501 radians a segment, 7.
        let path = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
        let round = style(Cap::Round, Join::Miter);
        let points = |transform: &Transform| contours(&path, &round, transform)[0].len();
        assert_eq!(points(&IDENTITY), 4 + 2 * 2);
        assert_eq!(points(&[8.0, 0.0, 0.0, 8.0, 0.0, 0.0]), 4 + 2 * 6);
        assert_eq!(points(&[8.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 4 + 2 * 6);
        assert_eq!(points(&[1.0, 0.0, 0.0, 8.0, 0.0, 0.0]), 4 + 2 * 6);
    }

    /// The area of convex `polygon` inside the pixel at (`x`, `y`): the
    /// polygon clipped to each of the pixel's edges in turn. O(n).
    fn pixel_area(polygon: &[V], x: f64, y: f64) -> f64 {
        let mut points = polygon.to_vec();
        let edges: [(usize, f64, bool); 4] = [
            (0, x, true),
            (0, x + 1.0, false),
            (1, y, true),
            (1, y + 1.0, false),
        ];
        for (axis, bound, above) in edges {
            let inside = |p: &V| {
                if above {
                    p[axis] >= bound
                } else {
                    p[axis] <= bound
                }
            };
            let mut clipped = Vec::new();
            for (i, &a) in points.iter().enumerate() {
                let b = points[(i + 1) % points.len()];
                if inside(&a) {
                    clipped.push(a);
                }
                if inside(&a) != inside(&b) {
                    let t = (bound - a[axis]) / (b[axis] - a[axis]);
                    clipped.push(add(a, scale(sub(b, a), t)));
                }
            }
            points = clipped;
            if points.is_empty() {
                return 0.0;
            }
        }
        shoelace(&points)
    }

    #[test]
    fn covers_a_straight_stroke_as_its_rectangle() {
        let lines: [([f32; 2], [f32; 2], f32); 5] = [
            ([2.3, 3.7], [40.1, 3.7], 2.0),
            ([1.5, 1.25], [30.25, 21.75], 1.0),
            ([5.2, 30.1], [25.7, 2.9], 2.5),
            ([10.3, 2.1], [10.3, 35.6], 3.0),
            ([3.0, 4.0], [3.0 + 30.0 * 0.866, 4.0 + 30.0 * 0.5], 2.0),
        ];
        for (a, b, width) in lines {
            let stroked = StrokeStyle {
                width,
                ..StrokeStyle::default()
            };
            let (path, _) = stroke(&polyline(&[a, b]), &stroked, &IDENTITY, 0.25);
            assert!(path.overlap());
            let raster = path.raster(1.0);
            let side = raster.width.max(raster.height) as f32;
            let mut lines = Vec::new();
            assert!(path.lines(1.0, side, true, &mut lines, &mut Tiling::default()));
            let coverage = rasterize(raster.width, raster.height, FillRule::NonZero, true, &lines);
            // The exact rectangle, from the end points and the width.
            let (a, b) = (
                [f64::from(a[0]), f64::from(a[1])],
                [f64::from(b[0]), f64::from(b[1])],
            );
            let side = scale(normal(unit(sub(b, a))), f64::from(width) * 0.5);
            let rectangle = [add(a, side), add(b, side), sub(b, side), sub(a, side)];
            let mut total = 0.0;
            for row in 0..raster.height {
                for column in 0..raster.width {
                    let x = f64::from(raster.x) + f64::from(column);
                    let y = f64::from(raster.y) + f64::from(row);
                    let exact = pixel_area(&rectangle, x, y);
                    let covered =
                        f64::from(coverage[(row * raster.width + column) as usize]) / 255.0;
                    assert!(
                        (covered - exact).abs() <= 1.0 / 255.0,
                        "{a:?}–{b:?} at ({x}, {y}): {covered} for {exact}"
                    );
                    total += covered;
                }
            }
            let area = sub(b, a)[0].hypot(sub(b, a)[1]) * f64::from(width);
            assert!(
                (total - area).abs() < 0.05 * area.sqrt(),
                "{total} for {area}"
            );
        }
    }

    /// The point and derivative of the cubic `c` at `t`. O(1).
    fn cubic_at(c: &[V; 4], t: f64) -> (V, V) {
        let mt = 1.0 - t;
        let w = [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t];
        let dw = [
            -3.0 * mt * mt,
            3.0 * mt * (1.0 - 3.0 * t),
            3.0 * t * (2.0 - 3.0 * t),
            3.0 * t * t,
        ];
        let mut point = [0.0, 0.0];
        let mut derivative = [0.0, 0.0];
        for (i, p) in c.iter().enumerate() {
            point = add(point, scale(*p, w[i]));
            derivative = add(derivative, scale(*p, dw[i]));
        }
        (point, derivative)
    }

    /// The cubics of a circle around `centre` of `radius`, counterclockwise
    /// from +x, each a quarter, and the path they make, closed. O(1).
    fn circle(centre: V, radius: f64) -> (Vec<[V; 4]>, Vec<Command>) {
        let k = 0.552_284_749_830_793_4 * radius;
        let at = |x: f64, y: f64| add(centre, [x, y]);
        let quarter = |a: V, b: V| {
            [
                a,
                add(a, scale(b, k / radius)),
                add(b, scale(a, k / radius)),
                b,
            ]
        };
        let axes = [[radius, 0.0], [0.0, radius], [-radius, 0.0], [0.0, -radius]];
        let mut cubics = Vec::new();
        for i in 0..4 {
            let [a, b] = [axes[i], axes[(i + 1) % 4]];
            let [p0, p1, p2, p3] = quarter(a, b);
            cubics.push([
                at(p0[0], p0[1]),
                at(p1[0], p1[1]),
                at(p2[0], p2[1]),
                at(p3[0], p3[1]),
            ]);
        }
        // The exact curves are the f32 path's own.
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        for c in &mut cubics {
            *c = c.map(|p| narrow(p).map(f64::from));
        }
        let mut path = vec![Command::Move(narrow(cubics[0][0]))];
        for c in &cubics {
            path.push(Command::Cubic(narrow(c[1]), narrow(c[2]), narrow(c[3])));
        }
        path.push(Command::Close);
        (cubics, path)
    }

    /// The linear part of `t` applied to `v`. O(1).
    fn linear(t: &Transform, v: V) -> V {
        let [a, b, c, d, _, _] = t.map(f64::from);
        [a * v[0] + c * v[1], b * v[0] + d * v[1]]
    }

    /// Checks that the stroke of `cubics` in `contours` has its boundary
    /// within `tolerance` of the exact offset curves, in device space:
    /// along each offset's device normal, the point `tolerance` (and more)
    /// beyond is outside the stroke and the point as far within is inside.
    /// O(s × p) for s samples and p outline points.
    fn assert_offsets_within(
        cubics: &[[V; 4]],
        style: &StrokeStyle,
        transform: &Transform,
        tolerance: f64,
        contours: &[Vec<[f32; 2]>],
    ) {
        let h = f64::from(style.width) * 0.5;
        let margin = tolerance + 2e-4;
        for cubic in cubics {
            for i in 0..=400 {
                let (point, derivative) = cubic_at(cubic, f64::from(i) / 400.0);
                let tangent = linear(transform, derivative);
                for side in [1.0, -1.0] {
                    let (exact, outward) = if style.non_scaling {
                        let n = scale(normal(unit(tangent)), side * h);
                        (
                            add(map(transform, [point[0] as f32, point[1] as f32]), n),
                            n,
                        )
                    } else {
                        let n = scale(normal(unit(derivative)), side * h);
                        let p = add(point, n);
                        let [a, b, c, d, e, f] = transform.map(f64::from);
                        let device = [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f];
                        (device, linear(transform, n))
                    };
                    let mut nu = unit(normal(tangent));
                    if nu[0] * outward[0] + nu[1] * outward[1] < 0.0 {
                        nu = scale(nu, -1.0);
                    }
                    for beyond in [margin, 2.0 * margin, 0.5] {
                        let q = add(exact, scale(nu, beyond));
                        assert_eq!(winding(contours, q), 0, "outside at {q:?}");
                    }
                    let q = sub(exact, scale(nu, margin));
                    assert_ne!(winding(contours, q), 0, "inside at {q:?}");
                }
            }
        }
    }

    #[test]
    fn strokes_a_circle_within_the_tolerance_under_transforms() {
        let (cubics, path) = circle([12.0, 10.0], 8.0);
        let tolerance = 1.0 / 16.0;
        let transforms = [
            [8.0, 0.0, 0.0, 1.0, 3.0, 2.0],
            [1.0, 0.0, 0.0, 8.0, -1.0, 4.0],
            [1.0, 0.0, 0.75, 1.0, 0.0, 0.0],
            [2.0, 0.5, -1.0, 3.0, 7.0, -2.0],
        ];
        for transform in transforms {
            for join in [Join::Miter, Join::Round, Join::Bevel] {
                for non_scaling in [false, true] {
                    let style = StrokeStyle {
                        width: 2.0,
                        join,
                        non_scaling,
                        ..StrokeStyle::default()
                    };
                    let contours = outline(&path, &style, &transform, tolerance).unwrap();
                    assert_offsets_within(&cubics, &style, &transform, tolerance, &contours);
                }
            }
        }
        // Far from the origin, moved back by the transform: the tolerance's
        // floor follows the path's extent, not its position.
        let (cubics, path) = circle([1e5, 1e5], 8.0);
        for transform in [
            [1.0, 0.0, 0.0, 1.0, -1e5 + 12.0, -1e5 + 10.0],
            [8.0, 0.0, 0.0, 1.0, -8e5, -1e5 + 10.0],
        ] {
            let style = StrokeStyle {
                width: 2.0,
                ..StrokeStyle::default()
            };
            let contours = outline(&path, &style, &transform, tolerance).unwrap();
            assert_offsets_within(&cubics, &style, &transform, tolerance, &contours);
        }
    }

    /// Checks the butt end of `contours` at the cut through `point` across
    /// `along`, its stroke behind it, or ahead of it when `ahead`: along
    /// the cut, within half the width `h` less `margin` of the curve, the
    /// point `margin` on the stroke's side is inside and the one `margin`
    /// past it outside; where it is not, the offset along the cut. O(p)
    /// for p outline points.
    fn cut_within(
        contours: &[Vec<[f32; 2]>],
        (point, along): (V, V),
        h: f64,
        ahead: bool,
        margin: f64,
    ) -> Result<(), f64> {
        for i in 0..=20 {
            let u = -h + margin + 2.0 * (h - margin) * f64::from(i) / 20.0;
            let q = add(point, scale(normal(along), u));
            let (before, after) = (sub(q, scale(along, margin)), add(q, scale(along, margin)));
            let (inside, outside) = if ahead {
                (after, before)
            } else {
                (before, after)
            };
            if winding(contours, inside) == 0 || winding(contours, outside) != 0 {
                return Err(u);
            }
        }
        Ok(())
    }

    /// The length of the cubic `c` between the parameters `from` and `to`,
    /// a reference for the stroker's: adaptive Simpson's rule on its speed
    /// from its Bernstein form, each piece halved at least 4 times and
    /// then until its halves' sum is within 15 times its share of 10⁻¹²
    /// of the most its speed can be over the range, each half taking half
    /// its share, at most 50 times. The share outweighs the speed's
    /// rounding, which grows with the control points, and is far below
    /// the stroker's. O(k) for k pieces.
    fn exact_length(c: &[V; 4], from: f64, to: f64) -> f64 {
        fn halve(
            speed: &dyn Fn(f64) -> f64,
            [a, b]: [f64; 2],
            [fa, fm, fb]: [f64; 3],
            (whole, share): (f64, f64),
            depth: u32,
        ) -> f64 {
            let m = (a + b) * 0.5;
            let (fl, fr) = (speed((a + m) * 0.5), speed((m + b) * 0.5));
            let left = (m - a) / 6.0 * (fa + 4.0 * fl + fm);
            let right = (b - m) / 6.0 * (fm + 4.0 * fr + fb);
            let both = left + right;
            if depth == 50 || (depth >= 4 && (both - whole).abs() <= 15.0 * share) {
                return both + (both - whole) / 15.0;
            }
            let half = share * 0.5;
            halve(speed, [a, m], [fa, fl, fm], (left, half), depth + 1)
                + halve(speed, [m, b], [fm, fr, fb], (right, half), depth + 1)
        }
        let speed = |t: f64| {
            let d = cubic_at(c, t).1;
            d[0].hypot(d[1])
        };
        let fastest = c.windows(2).map(|w| {
            let d = sub(w[1], w[0]);
            3.0 * d[0].hypot(d[1])
        });
        let share = 1e-12 * fastest.fold(0.0, f64::max) * (to - from).abs();
        let ends = [speed(from), speed((from + to) * 0.5), speed(to)];
        let whole = (to - from) / 6.0 * (ends[0] + 4.0 * ends[1] + ends[2]);
        halve(&speed, [from, to], ends, (whole, share), 0)
    }

    /// The parameter of the cubic `c` at `length` along it from its start,
    /// by bisection on [`exact_length`], 1 past its length. O(k) for k
    /// pieces of it.
    fn exact_parameter(c: &[V; 4], length: f64) -> f64 {
        let (mut low, mut high, mut reached) = (0.0, 1.0, 0.0);
        for _ in 0..60 {
            let middle = (low + high) * 0.5;
            let piece = exact_length(c, low, middle);
            if reached + piece < length {
                (low, reached) = (middle, reached + piece);
            } else {
                high = middle;
            }
        }
        (low + high) * 0.5
    }

    /// The point at `length` along the cubics `cubics`, each starting
    /// where the last ends, and its unit direction. O(k) for k pieces of
    /// them.
    fn exact_at(cubics: &[[V; 4]], length: f64) -> (V, V) {
        let mut rest = length;
        for c in cubics {
            let whole = exact_length(c, 0.0, 1.0);
            if rest <= whole {
                let (p, d) = cubic_at(c, exact_parameter(c, rest));
                return (p, unit(d));
            }
            rest -= whole;
        }
        panic!("{length} lies past the cubics");
    }

    #[test]
    fn caps_curves_and_their_dashes_across_their_direction() {
        // Circles of radius 6 to 50, flattened at 1/16, stroked 2 to 16
        // wide: a chord turns off the curve's direction by up to half its
        // turn, about 0,05 radians at radius 50, so a butt end across a
        // chord would reach past the exact cut by up to h sin δ at its
        // corner, 0,25 for half a width of 5, as the chords before an end
        // just past a vertex would. Each end lies within the tolerance of
        // the exact cut, the curve's normal where the dash ends along the
        // curve, at, just before, and just past the length of every
        // flattened vertex along it, the circle's joins among them, and
        // between them.
        let tolerance = 1.0 / 16.0;
        let margin = tolerance + 0.01;
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        for (radius, h) in [(50.0, 5.0), (20.0, 8.0), (8.0, 1.0), (6.0, 4.5)] {
            let (cubics, path) = circle([0.0, 0.0], radius);
            let whole = StrokeStyle {
                width: 2.0 * h as f32,
                ..StrokeStyle::default()
            };
            // A quarter of it alone, its ends the curve's own.
            let quarter = cubics[0];
            let open = [
                Command::Move(narrow(quarter[0])),
                Command::Cubic(narrow(quarter[1]), narrow(quarter[2]), narrow(quarter[3])),
            ];
            let solid = outline(&open, &whole, &IDENTITY, tolerance).unwrap();
            let at = |t: f64| {
                let (p, d) = cubic_at(&quarter, t);
                (p, unit(d))
            };
            let what = |at: f64| format!("radius {radius}, half width {h}, at {at}");
            let check = |contours: &[Vec<[f32; 2]>], cut: (V, V), ahead: bool| {
                cut_within(contours, cut, h, ahead, margin)
            };
            check(&solid, at(0.0), true).unwrap_or_else(|u| panic!("{} {u}", what(0.0)));
            check(&solid, at(1.0), false).unwrap_or_else(|u| panic!("{} {u}", what(1.0)));
            // The lengths along the circle of its flattened vertices, back
            // to the first.
            let before: Vec<f64> = cubics
                .iter()
                .scan(0.0, |sum, c| {
                    let start = *sum;
                    *sum += exact_length(c, 0.0, 1.0);
                    Some(start)
                })
                .collect();
            let total = before[3] + exact_length(&cubics[3], 0.0, 1.0);
            let flattened = flatten(&path, &IDENTITY, tolerance).unwrap();
            let subpath = flattened.subpaths().next().unwrap();
            let mut lengths: Vec<f64> = subpath
                .vertices
                .iter()
                .map(|v| {
                    let curve = v.curve.expect("a curve") as usize;
                    before[curve] + exact_length(&cubics[curve], 0.0, v.span[0])
                })
                .collect();
            lengths.push(total);
            let near = lengths[1..lengths.len() - 1]
                .iter()
                .flat_map(|&length| [-0.05, -0.005, 0.0, 0.005, 0.05].map(|o| length + o));
            let between = lengths.windows(2).map(|w| (w[0] + w[1]) * 0.5);
            for length in near.chain(between) {
                // The length as the pattern holds it.
                let length = f64::from(length as f32);
                if !(0.1..total - 0.1).contains(&length) {
                    continue;
                }
                // A dash ending at the length, and one starting there.
                let ending = StrokeStyle {
                    dashes: vec![length as f32, 1e4],
                    ..whole.clone()
                };
                let starting = StrokeStyle {
                    dashes: vec![0.0, length as f32, 1e4, 1e4],
                    ..whole.clone()
                };
                let ends = outline(&path, &ending, &IDENTITY, tolerance).unwrap();
                let starts = outline(&path, &starting, &IDENTITY, tolerance).unwrap();
                let cut = exact_at(&cubics, length);
                check(&ends, cut, false)
                    .unwrap_or_else(|u| panic!("a dash ending {} {u}", what(length)));
                check(&starts, cut, true)
                    .unwrap_or_else(|u| panic!("a dash starting {} {u}", what(length)));
            }
        }
    }

    /// The distance from `q` to the cubic `c` between the parameters
    /// `range` and the parameter of its closest point there: the nearest
    /// of 200 samples, refined by ternary search. O(1).
    fn closest(c: &[V; 4], q: V, (from, to): (f64, f64)) -> (f64, f64) {
        let distance = |t: f64| {
            let d = sub(cubic_at(c, t).0, q);
            d[0].hypot(d[1])
        };
        let step = (to - from) / 200.0;
        let at = |i: u32| from + step * f64::from(i);
        let best = (0..=200).min_by(|&a, &b| distance(at(a)).total_cmp(&distance(at(b))));
        let t = at(best.unwrap());
        let (mut low, mut high) = ((t - step).max(from), (t + step).min(to));
        for _ in 0..60 {
            let (a, b) = (low + (high - low) / 3.0, high - (high - low) / 3.0);
            if distance(a) < distance(b) {
                high = b;
            } else {
                low = a;
            }
        }
        let t = (low + high) * 0.5;
        (distance(t), t)
    }

    /// Checks the butt-capped stroke of the cubic `c` in `contours`
    /// against SVG 2's ideal stroke, the points on each normal within half
    /// the width: a point farther than half the width plus the tolerance
    /// from the curve is outside, and one nearer than half the width less
    /// the tolerance to a point inside the curve is inside. O(g × p) for g
    /// grid points and p outline points.
    fn assert_swept(c: &[V; 4], h: f64, tolerance: f64, contours: &[Vec<[f32; 2]>]) {
        let xs = c.iter().map(|p| p[0]);
        let ys = c.iter().map(|p| p[1]);
        let low = [
            xs.clone().fold(f64::MAX, f64::min) - h - 1.0,
            ys.clone().fold(f64::MAX, f64::min) - h - 1.0,
        ];
        let high = [
            xs.fold(f64::MIN, f64::max) + h + 1.0,
            ys.fold(f64::MIN, f64::max) + h + 1.0,
        ];
        let step = 0.07;
        let margin = tolerance + 1e-3;
        let mut y = low[1];
        while y < high[1] {
            let mut x = low[0];
            while x < high[0] {
                let (distance, t) = closest(c, [x, y], (0.0, 1.0));
                if distance > h + margin {
                    assert_eq!(winding(contours, [x, y]), 0, "outside at ({x}, {y})");
                }
                if distance < h - margin && (0.02..0.98).contains(&t) {
                    assert_ne!(winding(contours, [x, y]), 0, "inside at ({x}, {y})");
                }
                x += step;
            }
            y += step;
        }
    }

    #[test]
    fn sweeps_a_cusp_and_a_tight_curve_like_svg() {
        let tolerance = 1.0 / 16.0;
        // Its derivative vanishes at t = 1/2, at (0; 7,5), where the stroke
        // turns all the way round: a disc of half the width.
        let cusp = [[-10.0, 0.0], [10.0, 10.0], [-10.0, 10.0], [10.0, 0.0]];
        // A parabola whose radius of curvature at its tip, 2,5, is less
        // than half the width, 3.
        let (elevated, quad) = parabola();
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        // Scaled by 1,1 it flattens into 24 pieces, and this S-curve,
        // inflecting at t = 1/2 where rounding finds it 2⁻⁵⁴ short, into
        // 8, so that each one's cusp or inflection is a flattened point,
        // which it holds once: no piece about it is too short to hold a
        // direction.
        let larger = cusp.map(|p| scale(p, 1.1));
        let at_cusp = drawn(&larger);
        let bend = drawn(&[[0.3, 0.7], [1.67, 0.7], [0.3, 3.82], [1.67, 3.82]]);
        for (path, count) in [(&at_cusp, 25), (&bend, 9)] {
            let flattened = flatten(path, &IDENTITY, tolerance).unwrap();
            let points = flattened.subpaths().next().unwrap().vertices;
            assert_eq!(points.len(), count);
            for w in points.windows(2) {
                let d = sub(w[1].p, w[0].p);
                assert!(d[0].hypot(d[1]) > 1e-3, "{:?} to {:?}", w[0].p, w[1].p);
            }
        }
        let cases = [
            (
                cusp,
                vec![
                    Command::Move(narrow(cusp[0])),
                    Command::Cubic(narrow(cusp[1]), narrow(cusp[2]), narrow(cusp[3])),
                ],
                2.0,
            ),
            (larger, at_cusp, 2.0),
            (elevated, quad, 6.0),
        ];
        for (cubic, path, width) in cases {
            for join in [Join::Miter, Join::Round, Join::Bevel] {
                let style = StrokeStyle {
                    width,
                    join,
                    ..StrokeStyle::default()
                };
                let contours = outline(&path, &style, &IDENTITY, tolerance).unwrap();
                assert_swept(&cubic, f64::from(width) * 0.5, tolerance, &contours);
            }
        }
        // A collinear quadratic turns back at x = 20/3, where it is capped
        // round by the turn; ending 5/3 back from there, within half the
        // width of the turn from 3,5 wide on, it keeps the stroke it passed
        // on its way out.
        let back = [
            Command::Move([0.0, 0.0]),
            Command::Quad([10.0, 0.0], [5.0, 0.0]),
        ];
        let turn = 20.0 / 3.0;
        for width in [2.0, 3.5, 4.0, 6.0] {
            let h = f64::from(width) * 0.5;
            let style = StrokeStyle {
                width,
                ..style(Cap::Butt, Join::Miter)
            };
            let contours = outline(&back, &style, &IDENTITY, tolerance).unwrap();
            assert_ne!(winding(&contours, [turn + h - tolerance, 0.0]), 0);
            assert_ne!(winding(&contours, [turn, h - tolerance]), 0);
            assert_eq!(winding(&contours, [turn + h + tolerance, 0.0]), 0);
            for i in 1..=20 {
                let x = 0.25 * f64::from(i);
                assert_ne!(winding(&contours, [x, 0.0]), 0, "width {width} at {x}");
                assert_ne!(
                    winding(&contours, [x, h - tolerance]),
                    0,
                    "width {width} at {x}"
                );
            }
        }
    }

    /// Whether a normal of the cubic `c` at a parameter within `range`
    /// passes through `q` within `h` of the curve, so that SVG 2's stroke
    /// of that part, the union of those normals, holds it: (q − B(t)) ·
    /// B′(t) changes sign over one of 400 steps of the range, and bisection
    /// finds the normal's foot there. O(1).
    fn swept(c: &[V; 4], range: (f64, f64), h: f64, q: V) -> bool {
        let foot = |t: f64| {
            let (p, d) = cubic_at(c, t);
            (q[0] - p[0]) * d[0] + (q[1] - p[1]) * d[1]
        };
        let steps = 400;
        let at = |i: u32| range.0 + (range.1 - range.0) * f64::from(i) / f64::from(steps);
        (0..steps).any(|i| {
            let (mut a, mut b) = (at(i), at(i + 1));
            if foot(a) * foot(b) > 0.0 {
                return false;
            }
            for _ in 0..40 {
                let m = (a + b) * 0.5;
                if foot(a) * foot(m) <= 0.0 {
                    b = m;
                } else {
                    a = m;
                }
            }
            let d = sub(q, cubic_at(c, a).0);
            d[0].hypot(d[1]) <= h
        })
    }

    /// Checks `contours` against the exact shape `inside` holds, on a grid
    /// of `step` over `bounds`, [x0, y0, x1, y1]: each point they cover
    /// lies within `margin` of a point inside, and each point they leave
    /// within `margin` of one outside, as a ring of 16 points that far
    /// shows. O(g × (p + s)) for g grid points, p outline points, and s the
    /// cost of `inside`.
    fn assert_shape(
        contours: &[Vec<[f32; 2]>],
        inside: &dyn Fn(V) -> bool,
        (bounds, step): ([f64; 4], f64),
        margin: f64,
        what: &str,
    ) {
        let ring = |q: V| {
            (0..16).map(move |k| {
                let (sin, cos) = (f64::from(k) * PI / 8.0).sin_cos();
                add(q, [margin * cos, margin * sin])
            })
        };
        let mut y = bounds[1];
        while y < bounds[3] {
            let mut x = bounds[0];
            while x < bounds[2] {
                let q = [x, y];
                x += step;
                let on = winding(contours, q) != 0;
                if on != inside(q) {
                    let near = ring(q).any(|r| inside(r) == on);
                    let fault = if on { "covered outside" } else { "left inside" };
                    assert!(near, "{what}: {fault} at {q:?}");
                }
            }
            y += step;
        }
    }

    /// The bounds of the points of `cubics` grown by `by`. O(n).
    fn grown(cubics: &[[V; 4]], by: f64) -> [f64; 4] {
        let points = cubics.iter().flatten();
        let fold = |f: fn(f64, f64) -> f64, start: f64, axis: usize| {
            points.clone().map(|p| p[axis]).fold(start, f)
        };
        [
            fold(f64::min, f64::MAX, 0) - by,
            fold(f64::min, f64::MAX, 1) - by,
            fold(f64::max, f64::MIN, 0) + by,
            fold(f64::max, f64::MIN, 1) + by,
        ]
    }

    /// A cubic arc of `radius` about the origin counterclockwise from +x
    /// through `angle`, its points those of the f32 path that draws it.
    /// O(1).
    fn arc(radius: f64, angle: f64) -> [V; 4] {
        let k = 4.0 / 3.0 * (angle / 4.0).tan() * radius;
        let (sin, cos) = angle.sin_cos();
        let end = [radius * cos, radius * sin];
        [
            [radius, 0.0],
            [radius, k],
            add(end, [k * sin, -k * cos]),
            end,
        ]
        .map(|p| [p[0] as f32, p[1] as f32].map(f64::from))
    }

    /// The open path of the cubic `c`. O(1).
    fn drawn(c: &[V; 4]) -> Vec<Command> {
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        vec![
            Command::Move(narrow(c[0])),
            Command::Cubic(narrow(c[1]), narrow(c[2]), narrow(c[3])),
        ]
    }

    /// A parabola 2,5 in radius of curvature at its tip, as a cubic and as
    /// the quadratic that draws it. O(1).
    fn parabola() -> ([V; 4], Vec<Command>) {
        let tight = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
        let elevated = [
            tight[0],
            add(tight[0], scale(sub(tight[1], tight[0]), 2.0 / 3.0)),
            add(tight[2], scale(sub(tight[1], tight[2]), 2.0 / 3.0)),
            tight[2],
        ];
        let path = vec![
            Command::Move([0.0, 0.0]),
            Command::Quad([5.0, 10.0], [10.0, 0.0]),
        ];
        (elevated, path)
    }

    #[test]
    fn sweeps_curves_tighter_than_half_the_width_like_svg() {
        // Past its centre of curvature, a curve tighter than half the width
        // h folds over: a circle's normals of radius ρ sweep a sector of
        // radius h − ρ beyond its centre. Each chord's own rectangle reaches
        // only ρ beyond it between two chords, a gap of up to h − 2ρ, and
        // its corners, σ off the curve, √((h − ρ)² + 2 h σ) − (h − ρ) past
        // it. Quarter and 150° arcs of radius 1 to 3 at half widths 2 to 8,
        // the parabola at 4 and 8, and a closed circle of radius 2 at 5,
        // which fills a disc of radius 7, each within the tolerance of the
        // union of its normals both ways.
        let tolerance = 1.0 / 16.0;
        let margin = tolerance + 1e-3;
        let mut cases: Vec<(Vec<[V; 4]>, Vec<Command>, f64)> = Vec::new();
        for (radius, angle, widths) in [
            (1.0, PI / 2.0, &[2.0, 4.0][..]),
            (2.0, PI / 2.0, &[3.0, 5.0, 8.0]),
            (3.0, PI / 2.0, &[4.0]),
            (2.0, PI * 5.0 / 6.0, &[2.4, 5.0]),
        ] {
            let c = arc(radius, angle);
            cases.extend(widths.iter().map(|&h| (vec![c], drawn(&c), h)));
        }
        let (tight, path) = parabola();
        cases.extend([4.0, 8.0].map(|h| (vec![tight], path.clone(), h)));
        let (cubics, path) = circle([0.0, 0.0], 2.0);
        cases.push((cubics, path, 5.0));
        for (cubics, path, h) in cases {
            let style = StrokeStyle {
                width: 2.0 * h as f32,
                ..StrokeStyle::default()
            };
            let contours = outline(&path, &style, &IDENTITY, tolerance).unwrap();
            let inside = |q: V| cubics.iter().any(|c| swept(c, (0.0, 1.0), h, q));
            let bounds = grown(&cubics, h + 0.5);
            let what = format!("{:?} at half width {h}", cubics[0]);
            assert_shape(&contours, &inside, (bounds, 0.1), margin, &what);
        }
    }

    #[test]
    fn cuts_dashes_of_tight_curves_across_their_own_normals() {
        // Dashes of an arc of 150° of radius 3, 4 wide, whose normals cross
        // no cut within half the width, and of curves tighter than half the
        // width, whose normals cross past their cuts beyond the centre of
        // curvature: arcs of a quarter and of 150° of radius 3, 8 and 10
        // wide; the parabola, 12 wide, whose curvature changes along each
        // chord; and the cusp cubic of
        // `sweeps_a_cusp_and_a_tight_curve_like_svg`, 2 and 4 wide, dashes
        // ending and starting about it, which turns round there as a disc.
        // Each takes dashes from its start, to its end, in its middle, and
        // 0,01 and 0,05 long. Each dash lies within the tolerance of the
        // union of the normals between its ends both ways: its ends are cut
        // across the curve's own normals there, at the curve's point at the
        // dash's length along it.
        let tolerance = 1.0 / 16.0;
        let margin = tolerance + 1e-3;
        let (tight, quad) = parabola();
        let cusp = [[-10.0, 0.0], [10.0, 10.0], [-10.0, 10.0], [10.0, 0.0]];
        let cases = [
            (
                arc(3.0, PI * 5.0 / 6.0),
                drawn(&arc(3.0, PI * 5.0 / 6.0)),
                2.0,
                false,
            ),
            (arc(3.0, PI / 2.0), drawn(&arc(3.0, PI / 2.0)), 4.0, false),
            (arc(3.0, PI / 2.0), drawn(&arc(3.0, PI / 2.0)), 5.0, false),
            (
                arc(3.0, PI * 5.0 / 6.0),
                drawn(&arc(3.0, PI * 5.0 / 6.0)),
                4.0,
                false,
            ),
            (
                arc(3.0, PI * 5.0 / 6.0),
                drawn(&arc(3.0, PI * 5.0 / 6.0)),
                5.0,
                false,
            ),
            (tight, quad, 6.0, false),
            (cusp, drawn(&cusp), 1.0, true),
            (cusp, drawn(&cusp), 2.0, true),
        ];
        for (cubic, path, h, cusped) in cases {
            let total = exact_length(&cubic, 0.0, 1.0);
            // The cusp's length along the curve, at its parameter 1/2.
            let at_cusp = cusped.then(|| exact_length(&cubic, 0.0, 0.5));
            let mut spans: Vec<(f64, f64)> = match at_cusp {
                Some(cusp) => [-0.1, -0.01, 0.001, 0.01, 0.1]
                    .into_iter()
                    .flat_map(|d| [(0.0, cusp + d), (cusp + d, total)])
                    .collect(),
                None => [0.3, 0.5, 0.7, 0.95].map(|f| (0.0, f * total)).to_vec(),
            };
            if at_cusp.is_none() {
                spans.extend([0.05, 0.3, 0.5, 0.7].map(|f| (f * total, total)));
                spans.push((0.2 * total, 0.8 * total));
                for start in [0.4 * total, 0.47 * total] {
                    spans.extend([(start, start + 0.01), (start, start + 0.05)]);
                }
            }
            for (from, to) in spans {
                // The lengths as the pattern holds them.
                let (from, to) = (f64::from(from as f32), f64::from(to as f32));
                let dashes = if from == 0.0 {
                    vec![to as f32, 1e4]
                } else {
                    vec![0.0, from as f32, (to - from) as f32, 1e4]
                };
                let range = (
                    if from == 0.0 {
                        0.0
                    } else {
                        exact_parameter(&cubic, from)
                    },
                    if to >= total {
                        1.0
                    } else {
                        exact_parameter(&cubic, to)
                    },
                );
                let style = StrokeStyle {
                    width: 2.0 * h as f32,
                    dashes,
                    ..StrokeStyle::default()
                };
                let contours = outline(&path, &style, &IDENTITY, tolerance).unwrap();
                // Where the dash holds the cusp, its stroke turns round
                // there.
                let cusp_point = cubic_at(&cubic, 0.5).0;
                let turns = cusped && range.0 < 0.5 && 0.5 < range.1;
                let inside = |q: V| {
                    let d = sub(q, cusp_point);
                    swept(&cubic, range, h, q) || (turns && d[0].hypot(d[1]) <= h)
                };
                let what = format!("half width {h}, from {from} to {to} of {total}");
                let bounds = grown(&[cubic], h + 0.5);
                assert_shape(&contours, &inside, (bounds, 0.1), margin, &what);
            }
        }
    }

    #[test]
    fn dashes_a_closed_curve_through_its_start() {
        // A loop of one cubic back to its start, where it turns a right
        // angle, its last dash joined to its first through the start, with
        // its join: the last chord, ending at the copy of the start that
        // closes the loop, keeps its span to the curve's end, though that
        // vertex starts the curve again.
        let tolerance = 1.0 / 16.0;
        let margin = tolerance + 1e-3;
        let c = [[0.0, 0.0], [30.0, -30.0], [30.0, 30.0], [0.0, 0.0]];
        let mut path = drawn(&c);
        path.push(Command::Close);
        let h = 2.0;
        let total = exact_length(&c, 0.0, 1.0);
        // Dashes from 0 to 0,35 of the length and from 0,75 to its end,
        // which the pattern cuts short there, joined; their ends'
        // parameters, at their lengths along it.
        let (first, gap) = ((0.35 * total) as f32, (0.4 * total) as f32);
        let (to, from) = (
            exact_parameter(&c, f64::from(first)),
            exact_parameter(&c, f64::from(first) + f64::from(gap)),
        );
        let style = StrokeStyle {
            width: 2.0 * h as f32,
            dashes: vec![first, gap],
            ..StrokeStyle::default()
        };
        let contours = outline(&path, &style, &IDENTITY, tolerance).unwrap();
        // The miter of the right angle at the start, within the limit.
        let (a, b) = (unit(sub(c[3], c[2])), unit(sub(c[1], c[0])));
        let side = if a[0] * b[1] - a[1] * b[0] > 0.0 {
            -1.0
        } else {
            1.0
        };
        let corners = [a, b].map(|d| scale(normal(d), side * h));
        let tip = scale(
            add(normal(a), normal(b)),
            side * h / (1.0 + a[0] * b[0] + a[1] * b[1]),
        );
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        let join = [vec![
            narrow(c[0]),
            narrow(corners[0]),
            narrow(tip),
            narrow(corners[1]),
        ]];
        let inside = |q: V| {
            swept(&c, (from, 1.0), h, q) || swept(&c, (0.0, to), h, q) || winding(&join, q) != 0
        };
        let bounds = grown(&[c], h + 0.5);
        assert_shape(&contours, &inside, (bounds, 0.1), margin, "the loop");
        // Each chord of the last dash, cut as `dash` cuts it, runs forward
        // along its curve's span, the last to the curve's end. Nothing
        // folds at this width, and a span run backwards finds no normal in
        // its middle on the chord's side, so the outline alone would not
        // show one; this does.
        let flattened = flatten(&path, &IDENTITY, tolerance).unwrap();
        let subpath = flattened.subpaths().next().unwrap();
        let mut cut = subpath.vertices.to_vec();
        cut.push(cut[0]);
        let mut lengths = Vec::new();
        distances(subpath, tolerance, &mut 0, &mut lengths);
        let mut cutter = Cutter::new(&cut, &lengths, subpath.curves, tolerance);
        let end = lengths[lengths.len() - 1];
        let last = cutter.cut(f64::from(first) + f64::from(gap), end);
        for v in &last[..last.len() - 1] {
            assert!(v.span[0] < v.span[1], "{v:?}");
        }
        assert_eq!(last[last.len() - 2].span[1], 1.0);
    }

    /// The open path of the cubics `cubics`, each starting where the last
    /// ends. O(n).
    fn chained(cubics: &[[V; 4]]) -> Vec<Command> {
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        let mut path = vec![Command::Move(narrow(cubics[0][0]))];
        path.extend(
            cubics
                .iter()
                .map(|c| Command::Cubic(narrow(c[1]), narrow(c[2]), narrow(c[3]))),
        );
        path
    }

    /// A spiral of `quarters` quarter circles counterclockwise from
    /// (`radius`, 0), each `step` larger in radius than the last, about a
    /// centre moved back along the last one's end normal, so that it leaves
    /// that end along its direction, as cubics, their points the f32
    /// path's own. O(n) for n quarters.
    fn spiral(radius: f64, step: f64, quarters: usize) -> Vec<[V; 4]> {
        let k = 0.552_284_749_830_793_4;
        let axes = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
        let narrow = |p: V| [p[0] as f32, p[1] as f32].map(f64::from);
        let mut centre = [0.0, 0.0];
        let mut cubics: Vec<[V; 4]> = Vec::new();
        for i in 0..quarters {
            let r = radius + step * i as f64;
            let (from, to) = (axes[i % 4], axes[(i + 1) % 4]);
            let (start, end) = (add(centre, scale(from, r)), add(centre, scale(to, r)));
            let c = [
                start,
                add(start, scale(to, k * r)),
                add(end, scale(from, k * r)),
                end,
            ]
            .map(narrow);
            // Each starts where the last ends, as the path does.
            cubics.push([cubics.last().map_or(c[0], |l| l[3]), c[1], c[2], c[3]]);
            centre = sub(centre, scale(to, step));
        }
        cubics
    }

    #[test]
    fn dashes_curves_by_their_own_length_over_turns() {
        // SVG 2 places dash ends by distance along the path itself. A
        // curve's chords, flattened within σ of a curve of radius ρ, fall
        // short of it by about σ / (3ρ) of their length, about 2σ a full
        // turn whatever the radius, so ends measured along them drift past
        // the tolerance within a turn: 0,11 a turn at 1/16. Spirals of
        // quarter circles of radius 6 to 21 and 50 to 65, four turns each;
        // a wave of parabolas 2,5 in radius at their tips, turning 4,2
        // times; and a wave of cubics with an inflection each, turning 4,3
        // times; each 2 wide, so its turns and waves stay apart. Each dash
        // ending, and each starting, at lengths spread along them lies
        // within the tolerance of the cut across the curve's normal at its
        // exact length along the path.
        let tolerance = 1.0 / 16.0;
        let margin = tolerance + 0.01;
        let h = 1.0;
        let elevated = |[p0, c, p2]: [V; 3]| {
            let third = |p: V| add(p, scale(sub(c, p), 2.0 / 3.0));
            [p0, third(p0), third(p2), p2]
        };
        let parabolas: Vec<[V; 3]> = (0..12)
            .map(|i| {
                let x = 10.0 * f64::from(i);
                let apex = if i % 2 == 0 { 10.0 } else { -10.0 };
                [[x, 0.0], [x + 5.0, apex], [x + 10.0, 0.0]]
            })
            .collect();
        let mut waved = vec![Command::Move([0.0, 0.0])];
        waved.extend(
            parabolas
                .iter()
                .map(|q| Command::Quad([q[1][0] as f32, q[1][1] as f32], [q[2][0] as f32, 0.0])),
        );
        let inflected: Vec<[V; 4]> = (0..6)
            .map(|i| {
                let x = 24.0 * f64::from(i);
                [
                    [x, 0.0],
                    [x + 8.0, 24.0],
                    [x + 16.0, -24.0],
                    [x + 24.0, 0.0],
                ]
            })
            .collect();
        let cases = [
            ("the spiral from 6", spiral(6.0, 1.0, 16), None),
            ("the spiral from 50", spiral(50.0, 1.0, 16), None),
            (
                "the parabolas",
                parabolas.iter().map(|&q| elevated(q)).collect(),
                Some(waved),
            ),
            ("the inflected cubics", inflected, None),
        ];
        for (what, cubics, path) in cases {
            let path = path.unwrap_or_else(|| chained(&cubics));
            let total: f64 = cubics.iter().map(|c| exact_length(c, 0.0, 1.0)).sum();
            for i in 0..25 {
                // The length as the pattern holds it.
                let length = f64::from((total * (f64::from(i) + 0.37) / 25.0) as f32);
                let style = |dashes: Vec<f32>| StrokeStyle {
                    width: 2.0 * h as f32,
                    dashes,
                    ..StrokeStyle::default()
                };
                let ending = style(vec![length as f32, 1e4]);
                let starting = style(vec![0.0, length as f32, 1e4, 1e4]);
                let ends = outline(&path, &ending, &IDENTITY, tolerance).unwrap();
                let starts = outline(&path, &starting, &IDENTITY, tolerance).unwrap();
                let cut = exact_at(&cubics, length);
                cut_within(&ends, cut, h, false, margin).unwrap_or_else(|u| {
                    panic!("{what}: a dash ending at {length} of {total}: {u}")
                });
                cut_within(&starts, cut, h, true, margin).unwrap_or_else(|u| {
                    panic!("{what}: a dash starting at {length} of {total}: {u}")
                });
            }
        }
    }

    #[test]
    fn measures_curves_within_a_share_of_the_tolerance() {
        // Each flattened span's length as `distances` takes it within 2⁻²⁰
        // of the tolerance of the curve's own, so that the at most 2¹⁸
        // spans of a stroke sum within a quarter of it, and the length to
        // the parameter a cut inside it takes within twice that: on
        // circles of radius 0,005 to 10⁴, where 4 spans or 940 make a
        // turn; needle-sharp parabolas, whose speed nearly vanishes as
        // they turn back inside one span, away from its middle, and a
        // milder one turning at a span's middle; cubics with inflections;
        // a cusp, and near-cusps, looped and not; a loop smaller than the
        // tolerance; and a cubic along a line, which turns back inside its
        // spans, its speed vanishing there. The worst span errs by 2,9 ×
        // 10⁻⁷ of the tolerance.
        let tolerance = 1.0 / 16.0;
        let share = tolerance * SPAN_ERROR;
        let mut paths: Vec<Vec<Command>> = [0.005, 0.3, 8.0, 1e4]
            .iter()
            .map(|&radius| circle([0.0, 0.0], radius).1)
            .collect();
        for (control, end) in [
            ([5.0, 1e5], [10.0, 3e4]),
            ([-7.0, 3e4], [10.0, -2e3]),
            ([23.0, 2e5], [10.0, 7e4]),
            ([5.0, 100.0], [10.0, 0.0]),
        ] {
            paths.push(vec![Command::Move([0.0, 0.0]), Command::Quad(control, end)]);
        }
        for c in [
            [[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 20.0]],
            [[0.0, 0.0], [5.0, 20.0], [5.0, -20.0], [10.0, 0.0]],
            [[-10.0, 0.0], [10.0, 10.0], [-10.0, 10.0], [10.0, 0.0]],
            [[-10.0, 0.0], [10.0, 10.1], [-10.0, 10.0], [10.0, 0.0]],
            [[-10.0, 0.0], [10.0, 9.999], [-10.0, 10.0], [10.0, 0.0]],
            [[0.0, 0.0], [0.2, 0.2], [-0.1, 0.2], [0.1, 0.0]],
            [[0.0, 0.0], [100.0, 0.0], [-100.0, 0.0], [1.0, 0.0]],
        ] {
            paths.push(drawn(&c));
        }
        for path in &paths {
            for subpath in flatten(path, &IDENTITY, tolerance).unwrap().subpaths() {
                for v in subpath.vertices {
                    let Some(curve) = v.curve else { continue };
                    let c = &subpath.curves[curve as usize];
                    let [t0, t1] = v.span;
                    let exact = exact_length(c, t0, t1);
                    let error = (arc_length(c, v.span, tolerance).0 - exact).abs();
                    assert!(error <= share, "{c:?} over {t0} to {t1}: {error}");
                    let measured = Measured::new(c, v.span, tolerance);
                    for f in [0.1, 0.5, 0.93] {
                        let at = measured.parameter_at(f * exact);
                        let error = (exact_length(c, t0, at) - f * exact).abs();
                        assert!(
                            error <= 2.0 * share,
                            "{c:?} at {f} of {t0} to {t1}: {error}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn joins_a_curve_from_its_own_normal_at_its_end() {
        // A quarter circle of radius r arriving along −x at (0, r), then a
        // line turning off it. The curve's last chord turns off its end
        // direction by about δ = √(2 tol / r), so its own rectangle would
        // reach past the end's normal by h sin δ on the inner side, beyond
        // a bevel there by up to about h δ sin(θ/2) for a turn of θ: 0,5 at
        // radius 10, half width 5, turning 170°. Turning right, the bevel
        // and a miter past its limit lie on the curve's inner side; turning
        // left, on its outer side. The last case's dash ends 0,25 past the
        // corner. Each within the tolerance of the union of the curve's
        // normals, the line's, and the join both ways.
        let tolerance = 1.0 / 16.0;
        let margin = tolerance + 1e-3;
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        let cases = [
            (10.0, 5.0, 90.0, Join::Bevel, None),
            (10.0, 5.0, 150.0, Join::Bevel, None),
            (10.0, 5.0, 150.0, Join::Miter, None),
            (10.0, 5.0, 170.0, Join::Miter, None),
            (10.0, 5.0, -90.0, Join::Bevel, None),
            (3.0, 2.5, 150.0, Join::Bevel, None),
            (50.0, 5.0, 120.0, Join::Bevel, None),
            (10.0, 5.0, 150.0, Join::Bevel, Some(0.25)),
        ];
        for (radius, h, degrees, join, dash) in cases {
            let c = arc(radius, PI / 2.0);
            let p = c[3];
            let a = [-1.0, 0.0];
            let (sin, cos) = (-f64::to_radians(degrees)).sin_cos();
            let b = [a[0] * cos - a[1] * sin, a[0] * sin + a[1] * cos];
            let end = add(p, scale(b, 10.0));
            let mut path = drawn(&c);
            path.push(Command::Line(narrow(end)));
            // A dash ends `dash` along the line: past the curve's flattened
            // length.
            let flattened = flatten(&drawn(&c), &IDENTITY, tolerance).unwrap();
            let curved: f64 = (flattened.subpaths().next().unwrap().vertices)
                .windows(2)
                .map(|w| sub(w[1].p, w[0].p)[0].hypot(sub(w[1].p, w[0].p)[1]))
                .sum();
            let style = StrokeStyle {
                width: 2.0 * h as f32,
                join,
                dashes: dash.map_or(Vec::new(), |d| vec![(curved + d) as f32, 1e4]),
                ..StrokeStyle::default()
            };
            let contours = outline(&path, &style, &IDENTITY, tolerance).unwrap();
            let reach = dash.unwrap_or(10.0);
            // The join on the outer side of the turn, a miter within the
            // limit of 4.
            let cross = a[0] * b[1] - a[1] * b[0];
            let side = if cross > 0.0 { -1.0 } else { 1.0 };
            let corners = [a, b].map(|d| add(p, scale(normal(d), side * h)));
            let dot = a[0] * b[0] + a[1] * b[1];
            let tip = add(p, scale(add(normal(a), normal(b)), side * h / (1.0 + dot)));
            let mitered = join == Join::Miter && (1.0 + dot) * 16.0 >= 2.0;
            let bevel = [vec![narrow(p), narrow(corners[0]), narrow(corners[1])]];
            let miter = [vec![narrow(corners[0]), narrow(tip), narrow(corners[1])]];
            let inside = |q: V| {
                let e = sub(q, p);
                let (along, off) = (e[0] * b[0] + e[1] * b[1], e[0] * b[1] - e[1] * b[0]);
                swept(&c, (0.0, 1.0), h, q)
                    || ((0.0..=reach).contains(&along) && off.abs() <= h)
                    || winding(&bevel, q) != 0
                    || (mitered && winding(&miter, q) != 0)
            };
            let what = format!("radius {radius}, half width {h}, turning {degrees}° {join:?}");
            let bounds = [
                p[0] - h - 1.0,
                p[1] - h - 1.0,
                p[0] + h + 1.0,
                p[1] + h + 1.0,
            ];
            assert_shape(&contours, &inside, (bounds, 0.07), margin, &what);
        }
    }

    #[test]
    fn gives_an_empty_outline_for_degenerate_input() {
        let line = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
        let butt = style(Cap::Butt, Join::Miter);
        for width in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let style = StrokeStyle {
                width,
                ..butt.clone()
            };
            assert_eq!(outline(&line, &style, &IDENTITY, 0.25), None, "{width}");
            let (path, _) = stroke(&line, &style, &IDENTITY, 0.25);
            assert_eq!(path.raster(1.0).width, 0);
            assert!(path.overlap());
        }
        for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                outline(&line, &butt, &IDENTITY, tolerance),
                None,
                "{tolerance}"
            );
        }
        for bad in [f32::NAN, f32::INFINITY] {
            let path = polyline(&[[0.0, 0.0], [bad, 0.0]]);
            assert_eq!(outline(&path, &butt, &IDENTITY, 0.25), None);
            let transform = [1.0, 0.0, 0.0, 1.0, bad, 0.0];
            assert_eq!(outline(&line, &butt, &transform, 0.25), None);
        }
        // A transform that is not invertible collapses the stroke.
        for singular in [[1.0, 2.0, 2.0, 4.0, 0.0, 0.0], [0.0; 6]] {
            for non_scaling in [false, true] {
                let style = StrokeStyle {
                    non_scaling,
                    ..butt.clone()
                };
                assert_eq!(outline(&line, &style, &singular, 0.25), None);
            }
        }
        // Points that overflow f32 in device space.
        let far = polyline(&[[0.0, 0.0], [1e10, 0.0]]);
        let huge = [1e30, 0.0, 0.0, 1e30, 0.0, 0.0];
        assert_eq!(outline(&far, &butt, &huge, 0.25), None);
        // Nothing to stroke.
        assert_eq!(outline(&[], &butt, &IDENTITY, 0.25), Some(Vec::new()));
        assert_eq!(
            outline(&[Command::Close], &butt, &IDENTITY, 0.25),
            Some(Vec::new())
        );
    }

    #[test]
    fn drops_zero_length_segments_and_opens_subpaths_as_svg_does() {
        let butt = style(Cap::Butt, Join::Miter);
        let expected = contours(&corner(), &butt, &IDENTITY);
        let repeated = [
            Command::Move([0.0, 0.0]),
            Command::Line([10.0, 0.0]),
            Command::Line([10.0, 0.0]),
            Command::Quad([10.0, 0.0], [10.0, 0.0]),
            Command::Cubic([10.0, 0.0], [10.0, 0.0], [10.0, 0.0]),
            Command::Line([10.0, 10.0]),
        ];
        assert_eq!(contours(&repeated, &butt, &IDENTITY), expected);
        // A drawing command without a move starts at the origin of user
        // space, in device space as well for a non-scaling stroke.
        assert_eq!(contours(&repeated[1..], &butt, &IDENTITY), expected);
        let moved = [1.0, 0.0, 0.0, 1.0, 100.0, 100.0];
        let line = [Command::Line([10.0, 0.0])];
        let fixed = StrokeStyle {
            non_scaling: true,
            ..butt.clone()
        };
        let rectangle: &[[f64; 2]] =
            &[[100.0, 101.0], [110.0, 101.0], [110.0, 99.0], [100.0, 99.0]];
        assert_contours(&contours(&line, &butt, &moved), &[rectangle]);
        assert_contours(&contours(&line, &fixed, &moved), &[rectangle]);
        // After a close, one starts at the closed subpath's start.
        let after = [
            Command::Move([5.0, 5.0]),
            Command::Line([10.0, 5.0]),
            Command::Close,
            Command::Line([5.0, 10.0]),
        ];
        let strokes = contours(&after, &butt, &IDENTITY);
        assert_eq!(strokes.len(), 3);
        assert_contours(
            &strokes[2..],
            &[&[[4.0, 5.0], [4.0, 10.0], [6.0, 10.0], [6.0, 5.0]]],
        );
        // A close of no subpath draws nothing.
        let twice = [
            Command::Move([5.0, 5.0]),
            Command::Line([10.0, 5.0]),
            Command::Close,
            Command::Close,
        ];
        assert_eq!(contours(&twice, &butt, &IDENTITY), strokes[..2]);
    }

    #[test]
    fn bounds_the_work_of_a_stroke() {
        // A tolerance finer than the outline's f32 points can show is
        // raised to their precision, so the circle stays a few thousand
        // points.
        let (_, path) = circle([12.0, 10.0], 8.0);
        let round = style(Cap::Round, Join::Round);
        let fine = outline(&path, &round, &IDENTITY, 1e-30).unwrap();
        let points: usize = fine.iter().map(Vec::len).sum();
        assert!((1000..20_000).contains(&points), "{points}");
        // Round caps of 400 strokes 10⁶ wide at 1/4 make about 1,26 × 10⁶
        // points, past the limit.
        let mut lines = Vec::new();
        for i in 0..400 {
            lines.extend(polyline(&[[0.0, i as f32], [1.0, i as f32]]));
        }
        let wide = StrokeStyle {
            width: 1e6,
            ..style(Cap::Round, Join::Miter)
        };
        assert_eq!(outline(&lines, &wide, &IDENTITY, 0.25), None);
        assert_eq!(
            outline(&lines[..200], &wide, &IDENTITY, 0.25).map(|c| c.len()),
            Some(100)
        );
        // So do round joins of a long zigzag 10⁶ wide, and round dots of a
        // dense dash pattern, each stopped before it adds past the limit.
        let zigzag: Vec<[f32; 2]> = (0..10_000)
            .map(|i| [i as f32, (i % 2) as f32 * 10.0])
            .collect();
        let joined = StrokeStyle {
            width: 1e6,
            ..style(Cap::Butt, Join::Round)
        };
        assert_eq!(outline(&polyline(&zigzag), &joined, &IDENTITY, 0.25), None);
        let dots = StrokeStyle {
            width: 1e6,
            dashes: vec![0.0, 0.5],
            ..style(Cap::Round, Join::Miter)
        };
        let long = polyline(&[[0.0, 0.0], [10_000.0, 0.0]]);
        assert_eq!(outline(&long, &dots, &IDENTITY, 0.25), None);
        // A NaN point makes the outline empty, and does not hide another
        // subpath's length from the dash steps' limit, past which a
        // 10³⁰-long subpath dotted every 1,2 units is empty too.
        let hostile = [
            Command::Move([0.0, 0.0]),
            Command::Quad([34.4, 1e30], [-46.0, 36.9]),
            Command::Move([14.5, -9.5]),
            Command::Line([-11.5, f32::NAN]),
        ];
        let dotted = StrokeStyle {
            width: 7.7,
            dashes: vec![0.0, 1.2],
            non_scaling: true,
            ..style(Cap::Round, Join::Bevel)
        };
        assert_eq!(outline(&hostile, &dotted, &IDENTITY, 0.01), None);
        assert_eq!(outline(&hostile[..2], &dotted, &IDENTITY, 0.01), None);
        // The work counts what draws nothing too: a line 1.000 long dotted
        // by zero-length butt dashes every unit, its 2 commands, 2 dash
        // lengths, 2 vertices, and (1.000 + 2) × 2 dash steps.
        let gaps = StrokeStyle {
            dashes: vec![0.0, 1.0],
            ..style(Cap::Butt, Join::Miter)
        };
        let line = polyline(&[[0.0, 0.0], [1000.0, 0.0]]);
        let (path, work) = stroke(&line, &gaps, &IDENTITY, 0.25);
        assert_eq!(path.raster(1.0).width, 0);
        assert_eq!(work, 2 + 2 + 2 + 2004);
        // Undashed, its 4 outline points instead; past the points' limit,
        // the limit, after the (10.000 / 0,5 + 2) × 2 steps of the dots.
        let butt = style(Cap::Butt, Join::Miter);
        assert_eq!(stroke(&line, &butt, &IDENTITY, 0.25).1, 2 + 2 + 4);
        let (_, work) = stroke(&long, &dots, &IDENTITY, 0.25);
        assert_eq!(work, 2 + 2 + 2 + 40_004 + MAX_POINTS as u64);

        // Real strokes sit far below the limit: a 24 px icon's circle, and
        // an SVG stroke of 10⁵ segments.
        let (_, icon) = circle([12.0, 12.0], 10.0);
        let round = style(Cap::Round, Join::Round);
        let points = |contours: Vec<Vec<[f32; 2]>>| contours.iter().map(Vec::len).sum::<usize>();
        let icon = points(outline(&icon, &round, &IDENTITY, 1.0 / 16.0).unwrap());
        let segments: Vec<[f32; 2]> = (0..100_000)
            .map(|i| [i as f32 * 0.01, (i as f32 * 0.37).sin() * 3.0])
            .collect();
        let svg = points(outline(&polyline(&segments), &round, &IDENTITY, 1.0 / 16.0).unwrap());
        assert!(icon < 200 && svg < 600_000, "{icon} {svg}");
        // A path of more vertices than the limit is not stroked, however
        // thin.
        let many: Vec<[f32; 2]> = (0..MAX_VERTICES + 1)
            .map(|i| [i as f32 * 0.01, (i % 2) as f32])
            .collect();
        let thin = StrokeStyle {
            width: 0.01,
            ..style(Cap::Butt, Join::Bevel)
        };
        assert_eq!(outline(&polyline(&many), &thin, &IDENTITY, 0.25), None);
        assert!(outline(&polyline(&many[..1000]), &thin, &IDENTITY, 0.25).is_some());
    }

    /// A xorshift generator.
    struct Random(u64);

    impl Random {
        /// O(1).
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// O(1).
        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }

        /// A value in [−`range`, `range`], or one time in 200 an extreme: 0,
        /// a huge or tiny magnitude, an infinity, or NaN. O(1).
        fn value(&mut self, range: f32) -> f32 {
            match self.below(1000) {
                0 => 0.0,
                1 => 1e30,
                2 => -1e-30,
                3 => f32::INFINITY,
                4 => f32::NAN,
                _ => (self.below(1 << 24) as f32 / (1 << 23) as f32 - 1.0) * range,
            }
        }

        fn point(&mut self, range: f32) -> [f32; 2] {
            [self.value(range), self.value(range)]
        }
    }

    #[test]
    fn strokes_random_paths_and_styles_within_its_limits() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut drawn = 0;
        for iteration in 0..3000 {
            let mut path = Vec::new();
            for _ in 0..random.below(12) {
                path.push(match random.below(6) {
                    0 => Command::Move(random.point(50.0)),
                    1 => Command::Line(random.point(50.0)),
                    2 => Command::Quad(random.point(50.0), random.point(50.0)),
                    3 => Command::Cubic(random.point(50.0), random.point(50.0), random.point(50.0)),
                    4 => Command::Close,
                    // A repeat of the current point, a zero-length segment.
                    _ => match path.last() {
                        Some(&Command::Line(p) | &Command::Move(p)) => Command::Line(p),
                        _ => Command::Close,
                    },
                });
            }
            let caps = [Cap::Butt, Cap::Square, Cap::Round];
            let joins = [Join::Miter, Join::Round, Join::Bevel];
            let dashes = (0..random.below(5))
                .map(|_| random.value(10.0).abs())
                .collect();
            let style = StrokeStyle {
                width: random.value(8.0).abs(),
                cap: caps[random.below(3) as usize],
                join: joins[random.below(3) as usize],
                miter_limit: random.value(10.0),
                dashes,
                dash_offset: random.value(20.0),
                non_scaling: random.below(2) == 0,
            };
            let transform = [
                random.value(4.0),
                random.value(1.0),
                random.value(1.0),
                random.value(4.0),
                random.value(100.0),
                random.value(100.0),
            ];
            let tolerance = f64::from(random.value(1.0).abs());
            let Some(contours) = outline(&path, &style, &transform, tolerance) else {
                continue;
            };
            drawn += usize::from(!contours.is_empty());
            let points: usize = contours.iter().map(Vec::len).sum();
            assert!(
                points <= MAX_POINTS,
                "iteration {iteration}: {points} points"
            );
            for contour in &contours {
                assert!(contour.len() >= 3, "iteration {iteration}");
                let finite = contour.iter().flatten().all(|v| v.is_finite());
                assert!(finite, "iteration {iteration}");
            }
            // Every piece has one orientation, so the winding never takes
            // both signs.
            let [mut x0, mut y0, mut x1, mut y1] = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
            for &[x, y] in contours.iter().flatten() {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            }
            let mut signs = [false; 2];
            for _ in 0..16 {
                let fx = random.below(1 << 16) as f64 / f64::from(1 << 16);
                let fy = random.below(1 << 16) as f64 / f64::from(1 << 16);
                let q = [
                    f64::from(x0) + fx * f64::from(x1 - x0),
                    f64::from(y0) + fy * f64::from(y1 - y0),
                ];
                match winding(&contours, q).signum() {
                    1 => signs[0] = true,
                    -1 => signs[1] = true,
                    _ => {}
                }
            }
            assert!(!(signs[0] && signs[1]), "iteration {iteration}");
            let path = Path::new(&contours, true);
            assert!(path.overlap());
        }
        // Most inputs stroke something rather than stopping at a check.
        assert!(drawn > 1500, "{drawn}");
    }

    /// The unit tests' allocator: the system's, counting the bytes each
    /// thread holds and the most it has held since [`peak_while`] last
    /// asked. A reallocation counts as holding both blocks at once, as one
    /// that copies does.
    struct Counting;

    thread_local! {
        /// The bytes the thread holds, and the most it has held.
        static HELD: std::cell::Cell<(isize, isize)> = const { std::cell::Cell::new((0, 0)) };
    }

    /// Adds `bytes` to what the thread holds. O(1).
    fn hold(bytes: isize) {
        // A thread being torn down counts nothing more.
        let _ = HELD.try_with(|held| {
            let (now, most) = held.get();
            held.set((now + bytes, most.max(now + bytes)));
        });
    }

    // SAFETY: each method passes its arguments to `System`'s, whose
    // contract its caller's is, and only counts the bytes of what it gets
    // back.
    unsafe impl std::alloc::GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
            // SAFETY: as the method's own contract.
            let block = unsafe { std::alloc::System.alloc(layout) };
            if !block.is_null() {
                hold(layout.size() as isize);
            }
            block
        }

        unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
            // SAFETY: as the method's own contract.
            let block = unsafe { std::alloc::System.alloc_zeroed(layout) };
            if !block.is_null() {
                hold(layout.size() as isize);
            }
            block
        }

        unsafe fn dealloc(&self, block: *mut u8, layout: std::alloc::Layout) {
            // SAFETY: as the method's own contract.
            unsafe { std::alloc::System.dealloc(block, layout) };
            hold(-(layout.size() as isize));
        }

        unsafe fn realloc(
            &self,
            block: *mut u8,
            layout: std::alloc::Layout,
            size: usize,
        ) -> *mut u8 {
            // SAFETY: as the method's own contract.
            let moved = unsafe { std::alloc::System.realloc(block, layout, size) };
            if !moved.is_null() {
                hold(size as isize);
                hold(-(layout.size() as isize));
            }
            moved
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    /// What `f` gives, and the most bytes the calling thread held while it
    /// ran beyond what it held before.
    fn peak_while<T>(f: impl FnOnce() -> T) -> (T, usize) {
        let before = HELD.with(|held| {
            let (now, _) = held.get();
            held.set((now, now));
            now
        });
        let out = f();
        let most = HELD.with(|held| held.get().1);
        (out, (most - before) as usize)
    }

    #[test]
    fn holds_its_vertices_by_need_however_many_subpaths() {
        // What MAX_VERTICES documents a stroke's vertex lists to hold at
        // most, and the outline's points MAX_POINTS.
        let lists = MAX_VERTICES
            * (size_of::<Vertex>() + size_of::<[V; 4]>() + size_of::<(usize, usize, bool)>());
        let documented = lists + MAX_POINTS * size_of::<V>();
        assert_eq!(documented, 58 << 20);
        let at = |i: usize| [(i % 512) as f32, (i / 512) as f32];
        // 2¹⁸ − 1 closed one-point subpaths, within the vertex limit.
        let mut dots = Vec::new();
        for i in 0..MAX_VERTICES - 1 {
            dots.extend([Command::Move(at(i)), Command::Close]);
        }
        // 2¹⁷ − 1 two-point ones.
        let mut dashes = Vec::new();
        for i in 0..MAX_VERTICES / 2 - 1 {
            let p = at(i);
            dashes.extend([Command::Move(p), Command::Line([p[0] + 0.5, p[1]])]);
        }
        // 2²⁰ curves that add no vertex, each turning back to its start
        // within one piece, before a line: no curve is kept for them.
        let mut loops = vec![Command::Move([0.0, 0.0])];
        loops.extend((0..1 << 20).map(|_| Command::Cubic([0.0, 1e-3], [0.0, 1e-3], [0.0, 0.0])));
        loops.push(Command::Line([1.0, 0.0]));
        for (name, path, cap, most) in [
            ("dots", &dots, Cap::Butt, documented),
            ("dots", &dots, Cap::Round, documented),
            ("dashes", &dashes, Cap::Butt, documented),
            ("loops", &loops, Cap::Butt, 1 << 20),
        ] {
            let style = StrokeStyle {
                width: 0.5,
                cap,
                ..StrokeStyle::default()
            };
            let (_, peak) = peak_while(|| stroke(path, &style, &IDENTITY, 1.0 / 16.0));
            assert!(peak <= most, "{name}, {cap:?} caps: {peak} bytes");
        }
    }
}

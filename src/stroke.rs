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
//! on both sides of each segment. At each vertex the outer side gets the
//! join and the inner side runs through the vertex itself, so the outline
//! is the sum of one rectangle per segment and one wedge per join, all of
//! one orientation, less what open ends take away (below), and nonzero
//! winding fills their union without removing self-intersections: the
//! outline is always overlap-flagged. A vertex
//! where two path segments meet gets the style's join between their true
//! tangents; the vertices inside a curve, and the turns between a curve's
//! tangent and its first or last chord, get round joins, since SVG draws
//! no join inside a segment and the swept stroke turns there as a round
//! join does. A dash that ends inside a curve ends on its flattened chord,
//! capped across the curve's direction there, interpolated between the
//! directions at the chord's ends; what the chords' stroke about an open
//! end reaches past its cut, off the curve's direction, is taken away by a
//! contour of the other orientation, which reverses no winding.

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

/// The most vertices one stroke may flatten its path to, 14 MiB of them,
/// each checked before it is added; a path past it gives an empty outline.
/// A vertex inside a curve adds about 5 points to an undashed outline, so
/// the outline of more would not fit [`MAX_POINTS`]; a straight polyline,
/// at 2 points a vertex, would fit twice as many.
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
/// flattened ([`MAX_VERTICES`] for a path past it), a dash step the
/// pattern may take, counted before dashing and only within
/// [`MAX_DASH_STEPS`], and an outline point ([`MAX_POINTS`] for an outline
/// past it). O(c + s + d + j) for c commands and dash lengths, s flattened
/// segments, d dash steps, and j join and cap segments.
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
    let Some(subpaths) = flatten(path, &before, tolerance) else {
        *work += MAX_VERTICES as u64;
        return None;
    };
    let vertices: usize = subpaths.iter().map(|s| s.vertices.len()).sum();
    let longest = subpaths.iter().map(|s| s.vertices.len()).max().unwrap_or(0);
    *work += vertices as u64;
    let pattern = pattern(style);
    if let Some(pattern) = &pattern {
        // NaN, from a length that is not finite, fails it too.
        let steps = dash_steps(pattern, &subpaths);
        if steps.is_nan() || steps > MAX_DASH_STEPS as f64 {
            return None;
        }
        *work += steps as u64;
    }
    let limit = f64::from(style.miter_limit);
    let round = Round::new(half, tolerance);
    // A turn adds at most its arc's segments and 3 points; the most arc
    // segments are a reversal's.
    let step = 3 * (round.segments(PI) + 3) + 2;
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
        step,
        overflow: false,
    };
    for subpath in &subpaths {
        match &pattern {
            Some(pattern) => dash(subpath, pattern, &mut outliner),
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

/// A point of a flattened subpath, with the path's directions arriving at
/// it and leaving it where it is a path segment's end, a subpath's start
/// or end, or a dash's; `None` inside a curve, where its chords give them.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Vertex {
    p: V,
    tangents: Option<(V, V)>,
}

/// A flattened subpath: its distinct consecutive points, whether it is
/// closed, in which case the closing segment runs from the last vertex to
/// the first, and whether it draws anything, which a lone move does not.
#[derive(Clone, Debug, Default, PartialEq)]
struct Subpath {
    vertices: Vec<Vertex>,
    closed: bool,
    drawn: bool,
}

impl Subpath {
    /// An open subpath of its first point `p`, with room for the few
    /// vertices most take. O(1).
    fn starting(p: V) -> Subpath {
        let mut vertices = Vec::with_capacity(16);
        vertices.push(Vertex { p, tangents: None });
        Subpath {
            vertices,
            ..Subpath::default()
        }
    }
}

/// The subpaths of `path`, its points under `t`, curves flattened within
/// `tolerance`, and zero-length segments dropped; `None` once it would
/// pass [`MAX_VERTICES`], each checked before it is added. O(c + s)
/// for c commands and s segments.
fn flatten(path: &[Command], t: &Transform, tolerance: f64) -> Option<Vec<Subpath>> {
    let mut subpaths = Vec::new();
    let mut current: Option<Subpath> = None;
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
                subpaths.extend(current.take().filter(|s| s.drawn));
                start = map(t, p);
                last = start;
                current = Some(Subpath::starting(start));
                continue;
            }
            Command::Close => {
                if let Some(mut subpath) = current.take() {
                    close(&mut subpath);
                    subpaths.push(subpath);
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
        let subpath = current.get_or_insert_with(|| Subpath::starting(last));
        subpath.drawn = true;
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
        let first = subpath.vertices.len();
        let vertices = &mut subpath.vertices;
        // Stops the curve at the point past the limit.
        let mut push = |q: V, _: f64| {
            if vertices.last().is_some_and(|v| v.p != q) {
                if points == MAX_VERTICES {
                    return false;
                }
                points += 1;
                vertices.push(Vertex {
                    p: q,
                    tangents: None,
                });
            }
            true
        };
        let complete = match controls {
            [None, _] => push(end, 1.0),
            [Some(c), None] => quad_points(p0, c, end, tolerance, true, &mut push),
            [Some(c0), Some(c1)] => cubic_points(p0, c0, c1, end, tolerance, &mut push),
        };
        if !complete {
            return None;
        }
        if vertices.len() == first {
            continue;
        }
        let from = &mut vertices[first - 1];
        from.tangents = Some((from.tangents.map_or(leaving, |t| t.0), leaving));
        vertices.last_mut().expect("a vertex").tangents = Some((arriving, arriving));
    }
    subpaths.extend(current.filter(|s| s.drawn));
    Some(subpaths)
}

/// Closes `subpath` with a line back to its start, unless it ends there,
/// and gives its start the closing segment's arriving direction. O(1).
fn close(subpath: &mut Subpath) {
    subpath.closed = true;
    subpath.drawn = true;
    let vertices = &mut subpath.vertices;
    if vertices.len() < 2 {
        return;
    }
    let start = vertices[0].p;
    let arriving = if vertices[vertices.len() - 1].p == start {
        let last = vertices.pop().expect("a vertex");
        last.tangents.expect("a segment's end").0
    } else {
        let last = vertices.last_mut().expect("a vertex");
        let direction = unit(sub(start, last.p));
        last.tangents = Some((last.tangents.map_or(direction, |t| t.0), direction));
        direction
    };
    let first = &mut vertices[0];
    first.tangents = Some((arriving, first.tangents.expect("a segment's start").1));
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

/// The most steps `pattern` takes over `subpaths`: each takes the
/// pattern's lengths in turn until it ends. O(n + v) for n lengths and v
/// vertices.
fn dash_steps(pattern: &Pattern, subpaths: &[Subpath]) -> f64 {
    let count = pattern.lengths.len() as f64;
    subpaths
        .iter()
        .map(|subpath| (length(subpath) / pattern.sum + 2.0) * count)
        .sum()
}

/// The length of `subpath`, its closing segment included. O(n) for n
/// vertices.
fn length(subpath: &Subpath) -> f64 {
    let vertices = &subpath.vertices;
    let mut total: f64 = vertices
        .windows(2)
        .map(|w| {
            let d = sub(w[1].p, w[0].p);
            d[0].hypot(d[1])
        })
        .sum();
    if subpath.closed && vertices.len() > 1 {
        let d = sub(vertices[0].p, vertices[vertices.len() - 1].p);
        total += d[0].hypot(d[1]);
    }
    total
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

/// Strokes the dashes of `subpath` under `pattern` into `outliner`. A
/// closed subpath whose first and last dashes meet at its start joins
/// them into one dash through the start, with its join, as SVG closes a
/// subpath with a join; one dash all around draws it undashed. O(n + d +
/// j) for n vertices, d steps, and j join and cap segments.
fn dash(subpath: &Subpath, pattern: &Pattern, outliner: &mut Outliner) {
    let mut vertices = subpath.vertices.clone();
    if vertices.len() < 2 {
        if !positions(0.0, pattern).is_empty() {
            outliner.subpath(subpath);
        }
        return;
    }
    if subpath.closed {
        vertices.push(vertices[0]);
    }
    let mut distances = Vec::with_capacity(vertices.len());
    let mut total = 0.0;
    distances.push(0.0);
    for w in vertices.windows(2) {
        let d = sub(w[1].p, w[0].p);
        total += d[0].hypot(d[1]);
        distances.push(total);
    }
    let length = total;
    let mut dashes = positions(length, pattern);
    if subpath.closed && dashes == [(0.0, length)] {
        outliner.subpath(subpath);
        return;
    }
    let mut cutter = Cutter {
        vertices: &vertices,
        distances: &distances,
        cursor: 0,
    };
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
            let mut head = Cutter {
                vertices: &vertices,
                distances: &distances,
                cursor: 0,
            };
            let rest = head.cut(0.0, first);
            // The piece ends at the closing copy of the start, which keeps
            // both of its directions, so it joins there.
            piece.extend_from_slice(&rest[1..]);
        }
        if piece.len() > 1 {
            outliner.open(&piece);
        } else {
            outliner.dot(piece[0].p, cutter.direction(start));
        }
        if outliner.overflow {
            return;
        }
    }
}

/// The path's direction at vertex `i` of the polyline `vertices`, arriving
/// or `leaving`: its own where it has them, else, inside a curve, the
/// bisector of its chords, which a reversal, whose bisector vanishes,
/// replaces by its chord on that side. O(1).
fn tangent(vertices: &[Vertex], i: usize, leaving: bool) -> V {
    if let Some((arriving, out)) = vertices[i].tangents {
        return if leaving { out } else { arriving };
    }
    // Only a vertex inside a curve, with chords on both sides, has none.
    let chord = |i: usize| unit(sub(vertices[i + 1].p, vertices[i].p));
    let (before, after) = (chord(i - 1), chord(i));
    let sum = add(before, after);
    if sum[0].hypot(sum[1]) < 1e-6 {
        return if leaving { after } else { before };
    }
    unit(sum)
}

/// Cuts dashes from a polyline by distance along it, in increasing order.
struct Cutter<'a> {
    vertices: &'a [Vertex],
    /// The distance of each vertex from the first.
    distances: &'a [f64],
    /// The segment the last dash ended on.
    cursor: usize,
}

impl Cutter<'_> {
    /// The segment a dash starting at `distance` starts on: the later one
    /// at a vertex. Amortised O(1) over increasing distances.
    fn segment_from(&mut self, distance: f64) -> usize {
        let last = self.vertices.len() - 2;
        while self.cursor < last && self.distances[self.cursor + 1] <= distance {
            self.cursor += 1;
        }
        self.cursor
    }

    /// The unit direction of segment `segment`. O(1).
    fn chord(&self, segment: usize) -> V {
        unit(sub(self.vertices[segment + 1].p, self.vertices[segment].p))
    }

    /// The path's direction at vertex `i`, arriving or `leaving`
    /// ([`tangent`]). O(1).
    fn tangent(&self, i: usize, leaving: bool) -> V {
        tangent(self.vertices, i, leaving)
    }

    /// The point at `distance` along segment `segment`, with the path's
    /// directions there: a vertex's own there, else the directions at the
    /// segment's ends interpolated by distance, its chord's where they
    /// cancel. O(1).
    fn point(&self, segment: usize, distance: f64) -> Vertex {
        let at = |i: usize| Vertex {
            p: self.vertices[i].p,
            tangents: Some((self.tangent(i, false), self.tangent(i, true))),
        };
        let (d0, d1) = (self.distances[segment], self.distances[segment + 1]);
        if distance == d0 {
            return at(segment);
        }
        if distance == d1 {
            return at(segment + 1);
        }
        let f = (distance - d0) / (d1 - d0);
        let (a, b) = (self.vertices[segment].p, self.vertices[segment + 1].p);
        let (t0, t1) = (
            self.tangent(segment, true),
            self.tangent(segment + 1, false),
        );
        let blend = add(scale(t0, 1.0 - f), scale(t1, f));
        let direction = if blend[0].hypot(blend[1]) < 1e-6 {
            self.chord(segment)
        } else {
            unit(blend)
        };
        Vertex {
            p: add(a, scale(sub(b, a), f)),
            tangents: Some((direction, direction)),
        }
    }

    /// The vertices of the dash from `start` to `end`, the polyline's own
    /// between, with no two consecutive points equal. O(k) for k vertices
    /// in it, amortised over increasing dashes.
    fn cut(&mut self, start: f64, end: f64) -> Vec<Vertex> {
        let mut segment = self.segment_from(start);
        let mut out = vec![self.point(segment, start)];
        let push = |vertex: Vertex, out: &mut Vec<Vertex>| {
            let last = out.len() - 1;
            if out[last].p != vertex.p {
                out.push(vertex);
            } else if vertex.tangents.is_some() && (last == 0 || out[last].tangents.is_none()) {
                // Rounding put a cut onto a vertex: keep the directions of
                // the vertex at the start, which are the path's, and of the
                // cut at the end, inside a curve.
                out[last] = vertex;
            }
        };
        while segment + 1 < self.vertices.len() - 1 && self.distances[segment + 1] < end {
            segment += 1;
            push(self.vertices[segment], &mut out);
        }
        push(self.point(segment, end), &mut out);
        self.cursor = segment;
        out
    }

    /// The direction at `distance`, where the last cut, of zero length,
    /// lay, which both its caps take: SVG 2's direction of the path at a
    /// distance, the leaving one at a vertex, as [`Cutter::point`] gives
    /// it, which at the end of an open subpath is the arriving one. O(1).
    fn direction(&self, distance: f64) -> V {
        let point = self.point(self.cursor, distance);
        point.tangents.expect("a cut's directions").1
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
    /// The most points one vertex adds to both sides: its two segment
    /// ends and three turns. A start or an end with its turn and caps, or
    /// a dot, adds no more.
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

/// The part of the closed polygon `polygon` where (p − `o`) · `d` ≥ 0, as
/// Sutherland and Hodgman clip it: each edge's part on that side, and
/// along the boundary from where the polygon leaves that side to where it
/// comes back, so a point on that side keeps its winding number and a
/// point off it has none. O(n) for n points.
fn clip(polygon: &[V], o: V, d: V) -> Vec<V> {
    let side = |p: V| (p[0] - o[0]) * d[0] + (p[1] - o[1]) * d[1];
    let mut out = Vec::with_capacity(polygon.len() + 2);
    let Some(&last) = polygon.last() else {
        return out;
    };
    let (mut a, mut at_a) = (last, side(last));
    for &b in polygon {
        let at_b = side(b);
        if (at_a >= 0.0) != (at_b >= 0.0) {
            out.push(add(a, scale(sub(b, a), at_a / (at_a - at_b))));
        }
        if at_b >= 0.0 {
            out.push(b);
        }
        (a, at_a) = (b, at_b);
    }
    out
}

impl Outliner {
    /// Strokes the whole of `subpath`. O(n + j) for n vertices and j join
    /// and cap segments.
    fn subpath(&mut self, subpath: &Subpath) {
        let vertices = &subpath.vertices;
        if vertices.len() < 2 {
            // A zero-length subpath, oriented along +x.
            self.dot(vertices[0].p, [1.0, 0.0]);
        } else if subpath.closed {
            self.closed(vertices);
        } else {
            self.open(vertices);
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
    /// outer side gets `shape`, the inner side runs through `p`. A reversal
    /// counts as a left turn, so its right side is outer. O(k) for k arc
    /// segments.
    fn turn(&self, p: V, a: V, b: V, shape: Shape, left: &mut Vec<V>, right: &mut Vec<V>) {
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
        push(inner, p);
        push(inner, add(p, scale(normal(b), -side * h)));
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

    /// Appends the turns at `vertex`, arriving along `chord_in` and leaving
    /// along `chord_out`: round from the chord to the path's arriving
    /// direction, the style's join to its leaving one, and round to the
    /// next chord; a vertex inside a curve turns round between its chords.
    /// O(k) for k arc segments.
    fn vertex(
        &self,
        vertex: &Vertex,
        chord_in: V,
        chord_out: V,
        left: &mut Vec<V>,
        right: &mut Vec<V>,
    ) {
        let smooth = Shape::Round(self.round);
        match vertex.tangents {
            Some((arriving, leaving)) => {
                self.turn(vertex.p, chord_in, arriving, smooth, left, right);
                self.turn(vertex.p, arriving, leaving, self.style_shape(), left, right);
                self.turn(vertex.p, leaving, chord_out, smooth, left, right);
            }
            None => self.turn(vertex.p, chord_in, chord_out, smooth, left, right),
        }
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

    /// Whether an end of a segment `length` long along `chord` can be cut
    /// across direction `d` instead of across the chord, leaving its piece
    /// a convex quadrilateral of the rectangles' orientation: when the cut
    /// turns its corners by less than half the segment along it. A curve's
    /// end so cut is across its tangent, as SVG caps it; cut across the
    /// chord instead, the chord's rectangle reaches past the cut by up to
    /// h sin δ for δ between chord and tangent, as the rectangles of the
    /// chords before it can, which [`Outliner::open`] takes away. O(1).
    fn cuts_across(&self, d: V, chord: V, length: f64) -> bool {
        let cross = d[0] * chord[1] - d[1] * chord[0];
        let dot = d[0] * chord[0] + d[1] * chord[1];
        dot > 0.0 && self.half * cross.abs() < 0.5 * length
    }

    /// The vertices that bound the segments of an open polyline of
    /// distinct consecutive points, at least two, cut across `start` at its
    /// first point and across `end` at its last, whose stroke may reach
    /// past either cut, (k, m): the head, its segments before vertex k, and
    /// the tail, its segments from vertex m, which share segments where
    /// k > m. Each grows from its cut over a vertex inside a curve, or a
    /// vertex of the path whose turn moves the normal's end by at most the
    /// tolerance, while the path's direction there and the segment past it
    /// head for the cut within a quarter turn of its direction and the
    /// vertex lies within half the width of the cut, so that the segment
    /// may reach the cut. O(k + n − m) for n vertices.
    fn reach(&self, vertices: &[Vertex], start: V, end: V) -> (usize, usize) {
        let n = vertices.len();
        // Whether the walk toward the cut at `cut`, `out` pointing out of
        // the stroke across it, grows over vertex `i`, arriving there along
        // the path when `forward`, else against it.
        let grows = |i: usize, cut: V, out: V, forward: bool| {
            let vertex = &vertices[i];
            if let Some((a, b)) = vertex.tangents {
                let cross = a[0] * b[1] - a[1] * b[0];
                if !(a[0] * b[0] + a[1] * b[1] > 0.0 && self.half * cross.abs() <= self.tolerance) {
                    return false;
                }
            }
            let d = tangent(vertices, i, forward);
            let toward = if forward { d } else { scale(d, -1.0) };
            // The segment the walk would add, toward the vertex: at a
            // reversal the path's direction is its neighbour's.
            let other = if forward { i - 1 } else { i + 1 };
            let added = sub(vertex.p, vertices[other].p);
            let ahead = sub(cut, vertex.p);
            toward[0] * out[0] + toward[1] * out[1] > 0.0
                && added[0] * out[0] + added[1] * out[1] > 0.0
                && ahead[0] * out[0] + ahead[1] * out[1] < self.half
        };
        let (first, last) = (vertices[0].p, vertices[n - 1].p);
        let mut tail = n - 2;
        while tail > 0 && grows(tail, last, end, true) {
            tail -= 1;
        }
        let mut head = 1;
        while head < n - 1 && grows(head, first, scale(start, -1.0), false) {
            head += 1;
        }
        (head, tail)
    }

    /// The stroke of the closed polygon `polygon`, a head's or a tail's
    /// sides closed across their ends ([`Outliner::reach`]), past its cut
    /// through `cut`, `out` the direction out of the stroke across it,
    /// reversed: a contour that takes it away. That stroke is the chords',
    /// off the curve's direction, but for the normals of the head's or
    /// tail's points, `normals`, each a point and the path's direction
    /// there, that cross the cut within half the width, as on a curve
    /// tighter than that, whose stroke goes on past the cut beyond where
    /// they cross it: the crossing nearest the cut's point on either side
    /// bounds what is taken away. A normal from within 2⁻¹⁰ of the
    /// tolerance of the cut crosses it nowhere that rounding leaves
    /// meaningful, and a neighbour's stands for it. Empty where nothing
    /// lies past the cut by more than that. O(p + v) for p points and v
    /// normals.
    fn past<'a>(
        &self,
        polygon: impl Iterator<Item = &'a V> + Clone,
        (cut, out): (V, V),
        normals: impl Iterator<Item = (V, V)>,
    ) -> Vec<V> {
        let beyond = |p: V| (p[0] - cut[0]) * out[0] + (p[1] - cut[1]) * out[1];
        let least = self.tolerance / 1024.0;
        if !polygon.clone().any(|&p| beyond(p) > least) {
            return Vec::new();
        }
        // The nearest crossings along the cut, toward the left of `out`
        // and the right.
        let across = normal(out);
        let (mut right, mut left) = (f64::NEG_INFINITY, f64::INFINITY);
        for (p, d) in normals {
            if beyond(p).abs() <= least {
                continue;
            }
            let n = normal(d);
            // The normal through p meets the cut s along it: infinite where
            // it runs along the cut, NaN where a reversal left it none.
            let s = -beyond(p) / (n[0] * out[0] + n[1] * out[1]);
            if s.is_nan() || s.abs() > self.half {
                continue;
            }
            let at = add(sub(p, cut), scale(n, s));
            let u = at[0] * across[0] + at[1] * across[1];
            if u > 0.0 {
                left = left.min(u);
            } else {
                right = right.max(u);
            }
        }
        let polygon: Vec<V> = polygon.copied().collect();
        let mut past = clip(&polygon, cut, out);
        if left.is_finite() {
            past = clip(&past, add(cut, scale(across, left)), scale(across, -1.0));
        }
        if right.is_finite() {
            past = clip(&past, add(cut, scale(across, right)), across);
        }
        past.reverse();
        past
    }

    /// Strokes an open polyline of distinct consecutive points, at least
    /// two, into one contour: the left side forward, the end cap, the
    /// right side back, and the start cap. Each end is cut across the
    /// path's direction there where [`Outliner::cuts_across`] allows, else
    /// across its chord and turned round to the direction; the stroke of
    /// the segments about either end that reaches past its cut, which the
    /// curve's does not, is taken away by up to one more contour each, of
    /// the other orientation ([`Outliner::past`]). Where head and tail
    /// share segments, the start's takes away only what lies behind the
    /// end's cut too and the end's only what lies ahead of the start's, so
    /// none is taken twice; what lies past both cuts lies past where they
    /// cross, the curve's own stroke there. O(n + j) for n vertices and j
    /// join and cap segments.
    fn open(&mut self, vertices: &[Vertex]) {
        let h = self.half;
        let n = vertices.len();
        let chord = |i: usize| unit(sub(vertices[i + 1].p, vertices[i].p));
        let length = |i: usize| {
            let d = sub(vertices[i + 1].p, vertices[i].p);
            d[0].hypot(d[1])
        };
        if !self.room(0) {
            return;
        }
        let (mut left, mut right) = self.sides();
        let (first, last) = (vertices[0], vertices[n - 1]);
        // Each chord is taken once, as the one leaving a vertex and then
        // the one arriving at the next.
        let mut before = chord(0);
        let start = first.tangents.map_or(before, |t| t.1);
        let end = last.tangents.map_or(chord(n - 2), |t| t.0);
        let (head, tail) = self.reach(vertices, start, end);
        // The sides' lengths through the head's end, across its last
        // chord, and through the tail's start, across its first.
        let mut marks = [(0, 0), (1, 1)];
        push(&mut left, add(first.p, scale(normal(start), h)));
        push(&mut right, sub(first.p, scale(normal(start), h)));
        let smooth = Shape::Round(self.round);
        if !self.cuts_across(start, before, length(0)) {
            self.turn(first.p, start, before, smooth, &mut left, &mut right);
        }
        for (i, vertex) in vertices.iter().enumerate().take(n - 1).skip(1) {
            if !self.room(left.len() + right.len()) {
                return;
            }
            let after = chord(i);
            push(&mut left, add(vertex.p, scale(normal(before), h)));
            push(&mut right, sub(vertex.p, scale(normal(before), h)));
            if i == head {
                marks[0] = (left.len(), right.len());
            }
            self.vertex(vertex, before, after, &mut left, &mut right);
            if i == tail {
                marks[1] = (left.len(), right.len());
            }
            before = after;
        }
        if !self.room(left.len() + right.len()) {
            return;
        }
        if !self.cuts_across(end, before, length(n - 2)) {
            push(&mut left, add(last.p, scale(normal(before), h)));
            push(&mut right, sub(last.p, scale(normal(before), h)));
            self.turn(last.p, before, end, smooth, &mut left, &mut right);
        }
        push(&mut left, add(last.p, scale(normal(end), h)));
        push(&mut right, sub(last.p, scale(normal(end), h)));
        if head == n - 1 {
            marks[0] = (left.len(), right.len());
        }
        // The head from the start's cut and the tail to the end's, with
        // the normals of their segments: at each one's middle, its ends'
        // directions blended, as a cut inside a segment takes them, and at
        // each vertex past the cut's own.
        let direction = |i: usize, leaving: bool| match i {
            0 => start,
            i if i == n - 1 => end,
            i => tangent(vertices, i, leaving),
        };
        let middle = |i: usize| {
            let p = scale(add(vertices[i].p, vertices[i + 1].p), 0.5);
            (p, unit(add(direction(i, true), direction(i + 1, false))))
        };
        let behind_start = self.past(
            (left[..marks[0].0].iter()).chain(right[..marks[0].1].iter().rev()),
            (first.p, scale(start, -1.0)),
            (0..head).flat_map(|i| [middle(i), (vertices[i + 1].p, direction(i + 1, false))]),
        );
        let beyond_end = self.past(
            (left[marks[1].0 - 1..].iter()).chain(right[marks[1].1 - 1..].iter().rev()),
            (last.p, end),
            (tail..n - 1).flat_map(|i| [(vertices[i].p, direction(i, true)), middle(i)]),
        );
        let (behind_start, beyond_end) = if head > tail {
            (
                clip(&behind_start, last.p, scale(end, -1.0)),
                clip(&beyond_end, first.p, start),
            )
        } else {
            (behind_start, beyond_end)
        };
        if !self.room(left.len() + right.len() + behind_start.len() + beyond_end.len()) {
            return;
        }
        self.cap(last.p, end, true, &mut left);
        for &p in right.iter().rev() {
            push(&mut left, p);
        }
        self.cap(first.p, start, false, &mut left);
        self.emit(&left);
        self.emit(&behind_start);
        self.emit(&beyond_end);
        (self.left, self.right) = (left, right);
    }

    /// Strokes a closed polyline of distinct consecutive points, at least
    /// two, closed from its last point to its first, into two contours:
    /// the left side, and the right side reversed. O(n + j) for n vertices
    /// and j join segments.
    fn closed(&mut self, vertices: &[Vertex]) {
        let h = self.half;
        let n = vertices.len();
        let chord = |i: usize| {
            let next = if i + 1 == n { 0 } else { i + 1 };
            unit(sub(vertices[next].p, vertices[i].p))
        };
        let (mut left, mut right) = self.sides();
        // Each chord is taken once, as the one leaving a vertex and then
        // the one arriving at the next.
        let mut before = chord(n - 1);
        for (i, vertex) in vertices.iter().enumerate() {
            if !self.room(left.len() + right.len()) {
                return;
            }
            let after = chord(i);
            push(&mut left, add(vertex.p, scale(normal(before), h)));
            push(&mut right, sub(vertex.p, scale(normal(before), h)));
            self.vertex(vertex, before, after, &mut left, &mut right);
            before = after;
        }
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

    #[test]
    fn caps_curves_and_their_dashes_across_their_direction() {
        // Circles of radius 6 to 50, flattened at 1/16, stroked 2 to 16
        // wide: a chord turns off the curve's direction by up to half its
        // turn, about 0,05 radians at radius 50, so a butt end across a
        // chord would reach past the exact cut by up to h sin δ at its
        // corner, 0,25 for half a width of 5, as the chords before an end
        // just past a vertex would. Each end lies within the tolerance of
        // the exact cut, the curve's normal where the dash ends along the
        // flattened curve, at, just before, and just past every flattened
        // vertex, the circle's joins among them, and between them.
        let tolerance = 1.0 / 16.0;
        let margin = tolerance + 0.01;
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        // Checks the butt end of `contours` at the cut through `point`
        // across `along`, its stroke behind it, or ahead of it when
        // `ahead`: along the cut, within half the width `h` less the
        // margin of the curve, the margin on the stroke's side is inside
        // and the margin past it outside.
        let check = |contours: &[Vec<[f32; 2]>], (point, along): (V, V), h: f64, ahead: bool| {
            for i in 0..=20 {
                let u = -h + margin + 2.0 * (h - margin) * f64::from(i) / 20.0;
                let q = add(point, scale(normal(along), u));
                let (before, after) = (sub(q, scale(along, margin)), add(q, scale(along, margin)));
                let (inside, outside) = if ahead {
                    (after, before)
                } else {
                    (before, after)
                };
                (winding(contours, inside) != 0 && winding(contours, outside) == 0)
                    .then_some(())
                    .ok_or(u)?;
            }
            Ok::<(), f64>(())
        };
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
            check(&solid, at(0.0), h, true).unwrap_or_else(|u| panic!("{} {u}", what(0.0)));
            check(&solid, at(1.0), h, false).unwrap_or_else(|u| panic!("{} {u}", what(1.0)));
            // The circle's flattened vertices, back to the first, and their
            // lengths along it.
            let mut vertices: Vec<V> = flatten(&path, &IDENTITY, tolerance).unwrap()[0]
                .vertices
                .iter()
                .map(|v| v.p)
                .collect();
            vertices.push(vertices[0]);
            let mut lengths = vec![0.0];
            for w in vertices.windows(2) {
                let d = sub(w[1], w[0]);
                lengths.push(lengths[lengths.len() - 1] + d[0].hypot(d[1]));
            }
            let total = lengths[lengths.len() - 1];
            // The exact cut of a dash that ends `length` along the
            // flattened circle: the curve's point nearest the polyline's
            // there, and its direction.
            let cut = |length: f64| {
                let j = lengths.partition_point(|&l| l <= length) - 1;
                let f = (length - lengths[j]) / (lengths[j + 1] - lengths[j]);
                let q = add(vertices[j], scale(sub(vertices[j + 1], vertices[j]), f));
                let nearest = cubics.iter().map(|c| (closest(c, q, (0.0, 1.0)), c));
                let ((_, t), c) = nearest.min_by(|a, b| a.0.0.total_cmp(&b.0.0)).unwrap();
                let (p, d) = cubic_at(c, t);
                (p, unit(d))
            };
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
                check(&ends, cut(length), h, false)
                    .unwrap_or_else(|u| panic!("a dash ending {} {u}", what(length)));
                check(&starts, cut(length), h, true)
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
        let tight = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
        let elevated = [
            tight[0],
            add(tight[0], scale(sub(tight[1], tight[0]), 2.0 / 3.0)),
            add(tight[2], scale(sub(tight[1], tight[2]), 2.0 / 3.0)),
            tight[2],
        ];
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        let cases = [
            (
                cusp,
                vec![
                    Command::Move(narrow(cusp[0])),
                    Command::Cubic(narrow(cusp[1]), narrow(cusp[2]), narrow(cusp[3])),
                ],
                2.0,
            ),
            (
                elevated,
                vec![
                    Command::Move(narrow(tight[0])),
                    Command::Quad(narrow(tight[1]), narrow(tight[2])),
                ],
                6.0,
            ),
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

    /// Checks the contours that take stroke away in `contours`, all but
    /// the first, a dash's own, against SVG 2's ideal stroke of the part of
    /// the cubic `c` between the parameters `range`, the dash's, the points
    /// on its normals within half the width `h`: they never reverse the
    /// dash's winding, and no grid point the dash's contour covers and the
    /// outline does not lies the tolerance (and a little more) inside that
    /// stroke, unless it lies as near a cut at
    /// either end of the part, or nearer than half the width times `skew`,
    /// the sine of the most a dash end's direction, interpolated along its
    /// chord, strays from the curve's. A point farther than half the width
    /// plus that margin from the part is outside. Returns the grid points
    /// taken away. O(g × (p + s)) for g grid points, p outline points, and
    /// s samples of the part.
    fn assert_takes_none_of_the_sweep(
        c: &[V; 4],
        range: (f64, f64),
        (h, skew): (f64, f64),
        tolerance: f64,
        contours: &[Vec<[f32; 2]>],
    ) -> usize {
        let margin = tolerance + 1e-3;
        let cuts = [range.0, range.1].map(|t| {
            let (p, d) = cubic_at(c, t);
            (p, unit(d))
        });
        let off_cuts = |q: V| {
            (cuts.iter()).all(|&(p, d)| {
                ((q[0] - p[0]) * d[0] + (q[1] - p[1]) * d[1]).abs() > margin + h * skew
            })
        };
        // Where the normal at t passes q: (q − B(t)) · B′(t) = 0.
        let foot = |q: V, t: f64| {
            let (p, d) = cubic_at(c, t);
            (q[0] - p[0]) * d[0] + (q[1] - p[1]) * d[1]
        };
        let (xs, ys) = (c.iter().map(|p| p[0]), c.iter().map(|p| p[1]));
        let low = [
            xs.clone().fold(f64::MAX, f64::min),
            ys.clone().fold(f64::MAX, f64::min),
        ];
        let high = [xs.fold(f64::MIN, f64::max), ys.fold(f64::MIN, f64::max)];
        let (step, mut taken) = (0.1, 0);
        let mut y = low[1] - h - 1.0;
        while y < high[1] + h + 1.0 {
            let mut x = low[0] - h - 1.0;
            while x < high[0] + h + 1.0 {
                let q = [x, y];
                x += step;
                // Taking away never reverses the dash's winding, and what
                // stays covered lies within half the width and the margin.
                let (own, all) = (winding(&contours[..1], q), winding(contours, q));
                assert!(
                    own * all >= 0 && all.abs() <= own.abs(),
                    "{own} to {all} at {q:?}"
                );
                if all != 0 {
                    assert!(closest(c, q, range).0 <= h + margin, "outside at {q:?}");
                }
                if own == 0 || all != 0 {
                    continue;
                }
                taken += 1;
                // Whether a normal of the part, its foot found by
                // bisection, passes q within half the width.
                let swept = |q: V| {
                    let samples = 400;
                    let at =
                        |i: u32| range.0 + (range.1 - range.0) * f64::from(i) / f64::from(samples);
                    (0..samples).any(|i| {
                        let (mut a, mut b) = (at(i), at(i + 1));
                        if foot(q, a) * foot(q, b) > 0.0 {
                            return false;
                        }
                        for _ in 0..40 {
                            let m = (a + b) * 0.5;
                            if foot(q, a) * foot(q, m) <= 0.0 {
                                b = m;
                            } else {
                                a = m;
                            }
                        }
                        let d = sub(q, cubic_at(c, a).0);
                        d[0].hypot(d[1]) <= h
                    })
                };
                let ring = (0..8).map(|k| {
                    let (sin, cos) = (f64::from(k) * PI / 4.0).sin_cos();
                    add(q, [margin * cos, margin * sin])
                });
                assert!(
                    !(off_cuts(q) && swept(q) && ring.clone().all(swept)),
                    "taken away at {q:?}, inside the stroke"
                );
            }
            y += step;
        }
        taken
    }

    #[test]
    fn takes_away_none_of_a_curves_own_sweep() {
        // An arc of 150° of radius 3, 4 wide, whose normals cross no cut
        // within half the width, and curves tighter than half the width,
        // whose dashes' own normals cross beyond the centre of curvature
        // and past a cut there, where the contours that take away the
        // stroke past a cut leave theirs: arcs of a quarter and of 150° of
        // radius 3, 8 and 10 wide, the longer one's dashes past a quarter
        // turn, where head and tail share segments; the parabola of
        // `sweeps_a_cusp_and_a_tight_curve_like_svg`,
        // 2,5 in radius at its tip, 12 wide; and its cusp, 2 and 4 wide,
        // dashes ending and starting about it. Each takes dashes from its
        // start, to its end, in its middle, and 0,01 and 0,05 long. The
        // parabola's curvature changes along a chord, so the direction a
        // dash end takes, interpolated along its chord, strays from the
        // curve's by up to 0,035 radians, and an arc's by little; about the
        // cusp it strays much further, but the crossings of the normals
        // there keep what is taken within the margin and 0,01 of the exact
        // cut, inside the parabola's allowance.
        let tolerance = 1.0 / 16.0;
        let narrow = |p: V| [p[0] as f32, p[1] as f32];
        // A cubic arc of radius 3 counterclockwise from +x through `angle`.
        let arc = |angle: f64| {
            let (r, k) = (3.0, 4.0 / 3.0 * (angle / 4.0).tan() * 3.0);
            let (sin, cos) = angle.sin_cos();
            let end = [r * cos, r * sin];
            [[r, 0.0], [r, k], add(end, [k * sin, -k * cos]), end].map(|p| narrow(p).map(f64::from))
        };
        let tight = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
        let elevated = [
            tight[0],
            add(tight[0], scale(sub(tight[1], tight[0]), 2.0 / 3.0)),
            add(tight[2], scale(sub(tight[1], tight[2]), 2.0 / 3.0)),
            tight[2],
        ];
        let cusp = [[-10.0, 0.0], [10.0, 10.0], [-10.0, 10.0], [10.0, 0.0]];
        let as_cubic = |c: [V; 4]| Command::Cubic(narrow(c[1]), narrow(c[2]), narrow(c[3]));
        let quad = Command::Quad(narrow(tight[1]), narrow(tight[2]));
        let cases = [
            (
                arc(PI * 5.0 / 6.0),
                as_cubic(arc(PI * 5.0 / 6.0)),
                2.0,
                0.005,
                false,
            ),
            (arc(PI / 2.0), as_cubic(arc(PI / 2.0)), 4.0, 0.005, false),
            (arc(PI / 2.0), as_cubic(arc(PI / 2.0)), 5.0, 0.005, false),
            (
                arc(PI * 5.0 / 6.0),
                as_cubic(arc(PI * 5.0 / 6.0)),
                4.0,
                0.005,
                false,
            ),
            (
                arc(PI * 5.0 / 6.0),
                as_cubic(arc(PI * 5.0 / 6.0)),
                5.0,
                0.005,
                false,
            ),
            (elevated, quad, 6.0, 0.04, false),
            (cusp, as_cubic(cusp), 1.0, 0.04, true),
            (cusp, as_cubic(cusp), 2.0, 0.04, true),
        ];
        for (cubic, curve, h, skew, cusped) in cases {
            let path = [Command::Move(narrow(cubic[0])), curve];
            let vertices: Vec<V> = flatten(&path, &IDENTITY, tolerance).unwrap()[0]
                .vertices
                .iter()
                .map(|v| v.p)
                .collect();
            let mut lengths = vec![0.0];
            for w in vertices.windows(2) {
                let d = sub(w[1], w[0]);
                lengths.push(lengths[lengths.len() - 1] + d[0].hypot(d[1]));
            }
            let total = lengths[lengths.len() - 1];
            // The cusp's vertex, the one nearest it, and its length.
            let at_cusp = (0..vertices.len())
                .min_by(|&a, &b| {
                    let (da, db) = (sub(vertices[a], [0.0, 7.5]), sub(vertices[b], [0.0, 7.5]));
                    da[0].hypot(da[1]).total_cmp(&db[0].hypot(db[1]))
                })
                .map(|k| lengths[k])
                .filter(|_| cusped);
            // The parameter of the curve's point nearest the polyline's
            // `length` along it, where a dash's cut there lies, on the
            // cusp's side the length is on.
            let parameter = |length: f64| {
                let j = lengths
                    .partition_point(|&l| l <= length)
                    .clamp(1, lengths.len() - 1)
                    - 1;
                let f = (length - lengths[j]) / (lengths[j + 1] - lengths[j]);
                let q = add(vertices[j], scale(sub(vertices[j + 1], vertices[j]), f));
                let range = match at_cusp {
                    Some(cusp) if length < cusp => (0.0, 0.5),
                    Some(_) => (0.5, 1.0),
                    None => (0.0, 1.0),
                };
                closest(&cubic, q, range).1
            };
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
            let mut taken = 0;
            for (from, to) in spans {
                // The lengths as the pattern holds them.
                let (from, to) = (f64::from(from as f32), f64::from(to as f32));
                let dashes = if from == 0.0 {
                    vec![to as f32, 1e4]
                } else {
                    vec![0.0, from as f32, (to - from) as f32, 1e4]
                };
                let range = (
                    if from == 0.0 { 0.0 } else { parameter(from) },
                    if to >= total { 1.0 } else { parameter(to) },
                );
                let style = StrokeStyle {
                    width: 2.0 * h as f32,
                    dashes,
                    ..StrokeStyle::default()
                };
                let contours = outline(&path, &style, &IDENTITY, tolerance).unwrap();
                taken +=
                    assert_takes_none_of_the_sweep(&cubic, range, (h, skew), tolerance, &contours);
            }
            assert!(taken > 0, "nothing taken away at half width {h}");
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
}

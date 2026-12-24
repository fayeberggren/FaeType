//! The stroker (`docs/design.md`, Stroker): a centre-line path to a fill
//! outline for nonzero winding, the stroke shape of SVG 2
//! (<https://www.w3.org/TR/SVG2/painting.html#StrokeShape>).
//!
//! The path is stroked in user space and the outline transformed to device
//! space after, so the width and the dashes scale and skew with the
//! transform; a non-scaling stroke (`vector-effect: non-scaling-stroke`,
//! the icons' absolute width) transforms the path first and strokes it in
//! device space. The tolerance is divided by the transform's largest
//! singular value, so the outline stays within it in device space along
//! every axis.
//!
//! Each subpath, or each dash of it, is flattened into chords (`line`,
//! `dash`), and the pen's two sides along them become one closed polygon,
//! or two for a closed subpath (`sides`). They may overlap: nonzero winding
//! fills their union, so the outline is always overlap-flagged.

mod dash;
mod line;
mod sides;

use super::flatten::{self, Polygons};
use super::outline::{Command, Transform};
use super::raster::Path;
use dash::Dashes;
use line::{Line, Segment};
use sides::Sides;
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

/// The most points one stroke's outline may hold, 32 MiB of `f64` points,
/// checked after every chord; a stroke past it gives an empty outline. A
/// 24 px icon's circle takes 64 points, and an SVG stroke of 10⁵ random lines
/// with round joins about 5,4 × 10⁵.
pub const MAX_POINTS: usize = 1 << 21;

/// The most vertices one stroke may flatten its path to, but for the ends
/// that dashes add; a path past it gives an empty outline. A vertex adds 2
/// points to the outline inside a curve, 4 where the pen runs back there, and
/// more at a corner, so the outline of this many takes half of [`MAX_POINTS`]
/// or more.
pub const MAX_VERTICES: usize = MAX_POINTS / 4;

/// The most steps one stroke may take along its dashes: a piece of a segment
/// measured for them, a length of the pattern passed, and each step of the
/// search for where one ends. A stroke past it gives an empty outline, before
/// any step along a segment whose dashes would not fit. A dash and its gap
/// take 4 steps along a line, and the dash adds at least 4 points, but for a
/// butt one of zero length, so dashes of lines that fit [`MAX_POINTS`] fit it.
pub const MAX_DASH_STEPS: u64 = 1 << 21;

/// The least tolerance relative to the path's extent, the longer side of
/// its bounding box, plus half the width, in the space it is stroked in:
/// it bounds the chords of every curve and round join, and does not
/// change as the path moves.
const PRECISION: f64 = 1.0 / (1u32 << 22) as f64;

type V = [f64; 2];

/// A [`Transform`] in f64.
type Map = [f64; 6];

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s]
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: V, b: V) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn length(v: V) -> f64 {
    dot(v, v).sqrt()
}

/// The unit vector along `v`, `None` for one without a length.
fn direction(v: V) -> Option<V> {
    let length = length(v);
    (length > 0.0).then(|| scale(v, 1.0 / length))
}

/// The left normal of `d`: `d` turned a quarter turn counterclockwise.
fn normal(d: V) -> V {
    [-d[1], d[0]]
}

/// The point `p` under the transform `t`.
fn map(t: &Map, [x, y]: V) -> V {
    let [a, b, c, d, e, f] = *t;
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
/// paths many times sums: a unit a command and a dash length; a vertex; a step
/// along the dashes; and an outline point. Past the limit of vertices or of
/// points it counts that limit. O(c + s + d + j) for c commands and dash
/// lengths, s flattened segments, d steps along the dashes, and j join, cap,
/// and fold segments.
pub fn stroke(
    path: &[Command],
    style: &StrokeStyle,
    transform: &Transform,
    tolerance: f64,
) -> (Path, u64) {
    let mut strokes = Strokes::default();
    let transform = transform.map(f64::from);
    let (after, work) = strokes.outline(path, style, &transform, [1.0; 2], tolerance);
    let Sides { points, ends, .. } = strokes.sides;
    let at = |&p: &V| after.map_or([f32::NAN; 2], |t| map(&t, p).map(|v| v as f32));
    let points: Vec<[f32; 2]> = points.iter().map(at).collect();
    let finite = points.iter().flatten().all(|v| v.is_finite());
    let (points, ends) = if finite {
        (points, ends)
    } else {
        Default::default()
    };
    (Path::from_contours(points, ends, true), work)
}

/// Strokes paths one after another in the same memory.
#[derive(Debug, Default)]
pub(crate) struct Strokes {
    line: Line,
    dashes: Dashes,
    sides: Sides,
}

/// What strokes a path: its style's width and shapes, in the space it is
/// stroked in, and how finely.
#[derive(Clone, Copy, Debug)]
struct Pen {
    half: f64,
    cap: Cap,
    join: Join,
    limit: f64,
    tolerance: f64,
    /// The cosine and sine of the angle of the arc that a line along the pen
    /// may span, and the distance from the centre of the ends of lines that
    /// enclose what the arc does.
    step: V,
    reach: f64,
}

impl Pen {
    /// The pen of a finite and positive width, drawn within `tolerance`.
    /// O(1).
    fn new(style: &StrokeStyle, half: f64, tolerance: f64) -> Pen {
        let limit = f64::from(style.miter_limit);
        // How far off its circle a line may run, by its radius: at least four
        // lines go around it.
        let off = (tolerance / half).min(0.29);
        let cosine = 2.0 * (1.0 - off) * (1.0 - off) - 1.0;
        Pen {
            half,
            cap: style.cap,
            join: style.join,
            limit: if limit >= 0.0 { limit } else { 4.0 },
            tolerance,
            step: [cosine, (1.0 - cosine * cosine).sqrt()],
            reach: half * (1.0 + off * (2.0 / 3.0)),
        }
    }
}

impl Strokes {
    /// Appends the outline [`stroke`] makes, but under a transform in f64,
    /// to `out` as polygons, its points in pixels cut to the flattener's
    /// coordinate limit before they round, and returns the work it took. The
    /// pixels are `scale` as many along each axis as those a non-scaling stroke
    /// is as wide in as its style says. O(as for [`stroke`]).
    pub(crate) fn polygons(
        &mut self,
        path: &[Command],
        style: &StrokeStyle,
        transform: &Map,
        scale: V,
        tolerance: f64,
        out: &mut Polygons,
    ) -> u64 {
        let (after, work) = self.outline(path, style, transform, scale, tolerance);
        if let Some(after) = after {
            let mut from = 0;
            for &end in &self.sides.ends {
                flatten::polygon(
                    self.sides.points[from..end].iter().map(|&p| map(&after, p)),
                    out,
                );
                from = end;
            }
        }
        work
    }

    /// Outlines `path` as [`stroke`] does into its `sides`, before what is
    /// left of the transform, which it returns, `None` for an empty outline,
    /// with the work it took. O(as for [`stroke`]).
    fn outline(
        &mut self,
        path: &[Command],
        style: &StrokeStyle,
        transform: &Map,
        [sx, sy]: V,
        tolerance: f64,
    ) -> (Option<Map>, u64) {
        const IDENTITY: Map = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut work = (path.len() + style.dashes.len()) as u64;
        let [a, b, c, d, e, f] = *transform;
        let (before, after) = if style.non_scaling {
            let before = [a / sx, b / sy, c / sx, d / sy, e / sx, f / sy];
            (before, [sx, 0.0, 0.0, sy, 0.0, 0.0])
        } else {
            (IDENTITY, *transform)
        };
        let half = f64::from(style.width) * 0.5;
        let valid = |v: f64| v > 0.0 && v.is_finite();
        let extent = extent(path, &before);
        if !(valid(half) && valid(tolerance) && extent.is_finite())
            || !transform.iter().all(|v| v.is_finite())
            || a * d - b * c == 0.0
        {
            return (None, work);
        }
        let tolerance = (tolerance / largest_stretch(&after)).max((extent + half) * PRECISION);
        let pen = Pen::new(style, half, tolerance);
        self.dashes.begin(style, &pen, path.len());
        self.line.nodes.clear();
        self.line.vertices = 0;
        self.sides.clear();

        let whole = self.path(path, &before, &pen);
        work += self.dashes.steps + self.line.vertices.min(MAX_VERTICES) as u64;
        work += self.sides.points.len().min(MAX_POINTS) as u64;
        (whole.then_some(after), work)
    }

    /// Strokes the subpaths of `path`, its points under `t`, and returns
    /// whether the stroke keeps within its limits. O(as for [`stroke`]).
    fn path(&mut self, path: &[Command], t: &Map, pen: &Pen) -> bool {
        let at = |p: [f32; 2]| map(t, p.map(f64::from));
        // The start of the last subpath, and the current point, from the
        // origin of the path's space; and whether a subpath is open, and
        // draws, which a lone move does not.
        let mut start = at([0.0; 2]);
        let (mut last, mut open, mut draws) = (start, false, false);
        for command in path {
            let segment = match *command {
                Command::Move(p) => {
                    if draws && !self.subpath(start, false, pen) {
                        return false;
                    }
                    (start, last) = (at(p), at(p));
                    (open, draws) = (true, false);
                    continue;
                }
                Command::Line(p) => Segment::line(last, at(p)),
                Command::Quad(c, p) => Segment::quadratic(last, at(c), at(p)),
                Command::Cubic(c, d, p) => Segment::cubic([last, at(c), at(d), at(p)]),
                Command::Close if open => Segment::line(last, start),
                Command::Close => continue,
            };
            (open, draws) = (true, true);
            // One of zero length draws nothing itself.
            if let Some(segment) = segment {
                last = segment.end;
                let whole = if self.dashes.any() {
                    self.dash(&segment, pen)
                } else {
                    self.line.follow(&segment, [0.0, 1.0], pen)
                };
                if !whole {
                    return false;
                }
            }
            if *command == Command::Close {
                if !self.subpath(start, true, pen) {
                    return false;
                }
                (last, open, draws) = (start, false, false);
            }
        }
        !draws || self.subpath(start, false, pen)
    }

    /// Strokes what is left of the subpath that starts at `start` and forgets
    /// it, and returns whether the stroke keeps within its limits. O(n + k)
    /// for n nodes left and k outline points.
    fn subpath(&mut self, start: V, closed: bool, pen: &Pen) -> bool {
        let Strokes {
            line: Line { nodes, .. },
            dashes,
            sides,
        } = self;
        if nodes.is_empty() && dashes.at == 0.0 {
            // One of zero length lies along +x.
            let whole = !dashes.on() || sides.dot(pen, start, [1.0, 0.0]);
            dashes.restart();
            return whole;
        }
        if closed && let (Some(last), [first, rest @ ..]) = (nodes.last_mut(), &dashes.first[..]) {
            // Its last dash goes on into its first.
            last.normals[1] = first.normals[1];
            nodes.extend_from_slice(rest);
            dashes.first.clear();
        }
        let whole = (nodes.is_empty() || sides.run(pen, nodes, closed && dashes.leads))
            && (dashes.first.is_empty() || sides.run(pen, &dashes.first, false));
        nodes.clear();
        dashes.restart();
        whole
    }
}

/// The transform's largest singular value: how far it stretches a unit
/// vector at most. O(1).
pub(crate) fn largest_stretch(t: &Map) -> f64 {
    let [a, b, c, d, _, _] = *t;
    let sum = a * a + b * b + c * c + d * d;
    let det = a * d - b * c;
    ((sum + (sum * sum - 4.0 * det * det).max(0.0).sqrt()) * 0.5).sqrt()
}

/// The points of `command`, the first so many of the three. O(1).
fn points(command: &Command) -> ([[f32; 2]; 3], usize) {
    const NONE: [f32; 2] = [0.0; 2];
    match *command {
        Command::Move(p) | Command::Line(p) => ([p, NONE, NONE], 1),
        Command::Quad(c, p) => ([c, p, NONE], 2),
        Command::Cubic(c, d, p) => ([c, d, p], 3),
        Command::Close => ([NONE; 3], 0),
    }
}

/// The longer side of the bounding box of the path's points under `t`, 0
/// without points, not finite when one is not. O(c) for c commands.
fn extent(path: &[Command], t: &Map) -> f64 {
    let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
    let mut sum = 0.0;
    for command in path {
        let (points, count) = points(command);
        for p in &points[..count] {
            let p = map(t, p.map(f64::from));
            // NaN if one is not finite, which `min` and `max` pass over.
            sum += (p[0] + p[1]) * 0.0;
            low = [low[0].min(p[0]), low[1].min(p[1])];
            high = [high[0].max(p[0]), high[1].max(p[1])];
        }
    }
    (high[0] - low[0]).max(high[1] - low[1]).max(0.0) + sum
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
        let (points, count) = points(command);
        let kind = u64::from(matches!(command, Command::Move(_))) << 2 | count as u64;
        std::iter::once(kind).chain(points.into_iter().take(count).map(point))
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

#[cfg(test)]
mod tests;

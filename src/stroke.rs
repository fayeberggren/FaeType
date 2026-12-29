//! The stroker (`docs/design.md`, Stroker): a centre-line path to the curves
//! that bound the stroke shape of SVG 2
//! (<https://www.w3.org/TR/SVG2/painting.html#StrokeShape>), as a [`Trace`].
//!
//! The path is stroked in user space and the outline transformed to device
//! space after, so the width and the dashes scale and skew with the
//! transform; a non-scaling stroke (`vector-effect: non-scaling-stroke`,
//! the icons' absolute width) transforms the path first and strokes it in
//! device space. The tolerance is divided by the transform's largest
//! singular value, so the outline stays within it in device space along
//! every axis.
//!
//! Each subpath becomes parts whose sides are cubics as well (`line`), short
//! ones that hardly leave a straight way taken together (`chord`). Each dash
//! of it (`dash`), or all of it, becomes the curves beside its parts, wedges at
//! its corners, and caps (`outline`). They may lie over one another, and all
//! wind one way: nonzero winding fills their union, and their numbers say
//! where drawing has to look at both.

mod chord;
mod dash;
mod line;
mod outline;

use super::geometry::largest_stretch;
use super::outline::Command;
use super::raster::edges::cut::Around;
use super::raster::edges::trace::{Eight, Trace};
use chord::Chord;
use dash::Dashes;
use line::{Line, Part};
use outline::{Out, Outline};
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

/// How far an outline may lie from the stroke's, in pixels.
const TOLERANCE: f64 = 1.0 / 64.0;

/// What a stroke may take, and where its outline has to be right.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    /// The pixels that matter, `[x0, y0, x1, y1]`.
    pub area: [f64; 4],
    /// The bytes that its curves may take there, 32 each.
    pub bytes: usize,
    /// The work that it may count ([`stroke`]).
    pub work: u64,
}

impl Room {
    /// All that a path asks for, which is as much as its dashes are fine.
    pub const ALL: Room = Room {
        area: [
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
        ],
        bytes: usize::MAX,
        work: u64::MAX,
    };
}

/// An outline would take more bytes than its [`Room`] has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooLarge;

/// The least tolerance relative to how far the path reaches from its first
/// point, plus half the width, in the space it is stroked in: what 64-bit floats
/// tell apart there, with some room.
const PRECISION: f64 = 1.0 / (1u64 << 48) as f64;

/// A vector, or a point from the first one of the path, in the space that it is
/// stroked in.
type V = [f64; 2];

/// A transform: (x, y) ↦ (a x + c y + e, b x + d y + f), as `[a, b, c, d, e, f]`.
type Map = [f64; 6];

const IDENTITY: Map = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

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

/// `v` turned a quarter turn to the left.
fn left(v: V) -> V {
    [-v[1], v[0]]
}

/// The point `p` under the transform `t`.
fn map(t: &Map, [x, y]: [f64; 2]) -> [f64; 2] {
    let [a, b, c, d, e, f] = *t;
    [a * x + c * y + e, b * x + d * y + f]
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
    /// How near one another points are taken for one.
    near: f64,
    /// The sine of the angle up to which a corner is none.
    even: f64,
}

/// Where the parts of a stroke go.
struct Feed<'a> {
    pen: Pen,
    dashes: Dashes<'a>,
    outline: Outline,
    out: Out<'a>,
    /// How many there were, and how many before this subpath.
    count: usize,
    before: usize,
    /// The most work that all may take.
    most: u64,
}

impl Feed<'_> {
    /// Adds the next part of a subpath. O(d) for d dashes in it.
    #[inline]
    fn part(&mut self, part: Part) {
        self.count += 1;
        if self.is_full() {
            return;
        }
        if self.dashes.any() {
            let left = self.most - self.work();
            self.dashes
                .part(part, &self.pen, &mut self.outline, &mut self.out, left);
        } else {
            self.outline.add(part, &self.pen, &mut self.out);
        }
    }

    /// Whether the stroke has no room left. O(1).
    fn is_full(&self) -> bool {
        self.work() > self.most || self.out.is_full
    }

    fn work(&self) -> u64 {
        self.dashes.steps + (self.count + self.out.count) as u64
    }
}

/// Makes `out` the outline of `path` stroked with `style` under `transform`, in its
/// output's units, to be filled by nonzero winding. The pixels are `scale` as many
/// along each axis as those a non-scaling stroke is as wide in as its style says.
///
/// It is empty for a width that is not positive and finite, non-finite coordinates,
/// or a transform that is not finite or not invertible. Returns the work that the
/// stroke took: a unit a command, a dash length, a part, a step along the dashes,
/// and a curve. Where that would pass the `room`'s, it stops, `out` is empty, and it
/// returns more than that. O(that). Its memory is O(the curves within the area).
pub fn stroke(
    path: &[Command],
    style: &StrokeStyle,
    transform: &Map,
    [sx, sy]: [f64; 2],
    room: &Room,
    out: &mut Trace,
) -> Result<u64, TooLarge> {
    out.begin();
    let work = (path.len() + style.dashes.len()) as u64;
    let Some(most) = room.work.checked_sub(work) else {
        return Ok(work);
    };
    let [a, b, c, d, e, f] = *transform;
    let (before, after) = if style.non_scaling {
        let before = [a / sx, b / sy, c / sx, d / sy, e / sx, f / sy];
        (before, [sx, 0.0, 0.0, sy, 0.0, 0.0])
    } else {
        (IDENTITY, *transform)
    };
    let half = f64::from(style.width) * 0.5;
    if !(half > 0.0 && half.is_finite())
        || !transform.iter().all(|v| v.is_finite())
        || a * d - b * c == 0.0
    {
        return Ok(work);
    }
    // From the first point on, so that where the path lies makes no difference.
    let first = path.iter().map(points).find(|(_, count)| *count > 0);
    let Some(([first, ..], _)) = first else {
        return Ok(work);
    };
    let wide = |p: [f32; 2]| map(&before, p.map(f64::from));
    let corner = wide(first);
    let scaling = !style.non_scaling;
    let at = |p: [f32; 2]| {
        if scaling {
            return [f64::from(p[0]) - corner[0], f64::from(p[1]) - corner[1]];
        }
        let [x, y] = wide(p);
        [x - corner[0], y - corner[1]]
    };
    let origin = at([0.0; 2]);
    let (mut lo, mut hi, mut sum) = if matches!(path.first(), Some(Command::Move(_))) {
        ([0.0; 2], [0.0; 2], 0.0)
    } else {
        (origin, origin, (origin[0] + origin[1]) * 0.0)
    };
    for command in path {
        let (points, count) = points(command);
        for &p in &points[..count] {
            let [x, y] = at(p);
            // NaN if one is not finite, which `min`/`max` pass over.
            sum += (x + y) * 0.0;
            lo = [lo[0].min(x), lo[1].min(y)];
            hi = [hi[0].max(x), hi[1].max(y)];
        }
    }
    let far = lo[0]
        .abs()
        .max(hi[0].abs())
        .max(lo[1].abs())
        .max(hi[1].abs());
    if sum != 0.0 || !far.is_finite() {
        return Ok(work);
    }
    let blur = (far + half) * PRECISION;
    let tolerance = (TOLERANCE / largest_stretch(&after)).max(blur);
    let limit = f64::from(style.miter_limit);
    let pen = Pen {
        half,
        cap: style.cap,
        join: style.join,
        limit: if limit >= 0.0 { limit } else { 4.0 },
        tolerance,
        near: (tolerance / 16.0).max(blur),
        even: (0.5 * tolerance / half).min(1.0 / 256.0),
    };
    let mut m = after;
    [m[4], m[5]] = map(&after, corner);
    // How far the stroke can reach from the path's control points.
    let reach = half
        * match pen.join {
            Join::Miter => pen.limit.clamp(2.0, 1500.0),
            _ => 2.0,
        };
    let from = [lo[0] - reach, lo[1] - reach, hi[0] + reach, hi[1] + reach];
    let spans = [0, 1].map(|axis| {
        let ways = [m[axis], m[2 + axis]];
        let moved = m[4 + axis];
        (0..2).fold([moved, moved], |[low, high], i| {
            let [a, b] = [from[i] * ways[i], from[2 + i] * ways[i]];
            [low + a.min(b), high + a.max(b)]
        })
    });
    let around = Around { area: room.area };
    if around.sides(spans) != 0 {
        return Ok(work);
    }
    let dashes = Dashes::new(style, &pen);
    let line = Line::new(origin, Chord::new(&pen, dashes.any()));
    let out = Out {
        trace: out,
        m,
        count: 0,
        around: (!around.holds(spans)).then_some(around),
        max_curves: (room.bytes / size_of::<Eight>()).saturating_mul(8),
        kept: 0,
        corners: [[f32::INFINITY; 2], [f32::NEG_INFINITY; 2]],
        is_full: false,
    };
    let mut feed = Feed {
        pen,
        dashes,
        outline: Outline::default(),
        out,
        count: 0,
        before: 0,
        most,
    };
    feed.path(path, at, line);
    if feed.is_full() {
        feed.out.trace.begin();
    } else if feed.out.around.is_some() && !feed.out.trace.eights().is_empty() {
        // Its curves no longer close where any were dropped, and extent reads starts.
        for corner in feed.out.corners {
            feed.out.trace.cubic([corner; 4], 0);
        }
    }
    if feed.out.is_full {
        return Err(TooLarge);
    }
    Ok(work + feed.work())
}

impl Feed<'_> {
    /// Adds the subpaths of `path`, whose points `at` places, by way of `line`,
    /// while it has room. O(as for [`stroke`]).
    fn path(&mut self, path: &[Command], at: impl Fn([f32; 2]) -> V, mut line: Line) {
        // The start of the last subpath, at first the origin of the path's space;
        // and whether a subpath is open, and draws, which a lone move does not.
        let mut start = line.at;
        let (mut open, mut draws) = (false, false);
        for command in path {
            match *command {
                Command::Move(p) => {
                    if draws {
                        self.subpath(&mut line, start, false);
                    }
                    start = at(p);
                    line.start(start);
                    (open, draws) = (true, false);
                    continue;
                }
                Command::Line(e) => line.line(at(e), self),
                Command::Quad(b, e) => {
                    let (a, b, e) = (line.at, at(b), at(e));
                    let toward = |a: V| add(a, scale(sub(b, a), 2.0 / 3.0));
                    line.curve([toward(a), toward(e), e], self);
                }
                Command::Cubic(b, c, e) => line.curve([at(b), at(c), at(e)], self),
                Command::Close => {
                    if open {
                        line.line(start, self);
                        self.subpath(&mut line, start, true);
                        line.start(start);
                    }
                    (open, draws) = (false, false);
                    continue;
                }
            }
            (open, draws) = (true, true);
            if self.is_full() {
                return;
            }
        }
        if draws {
            self.subpath(&mut line, start, false);
        }
    }

    /// Ends the subpath that `line` has gone and that starts at `start`. O(1), and
    /// O(d) for the d dashes in its last part.
    fn subpath(&mut self, line: &mut Line, start: V, closed: bool) {
        line.done(self);
        if self.count == self.before && self.dashes.is_dash() {
            // One of zero length lies along +x.
            self.outline.add(
                Part::dot(start, [1.0, 0.0], false),
                &self.pen,
                &mut self.out,
            );
        }
        self.outline
            .done(closed, self.dashes.leads(), &self.pen, &mut self.out);
        self.dashes.begin();
        self.before = self.count;
    }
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

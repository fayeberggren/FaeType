//! Compiling a document to paint ops: the walk over the rendering tree
//! (SVG 2, "Rendering Model"), geometry, strokes, and the compositing of
//! group opacity, blending, clip paths, masks, and filters.
//!
//! Each element computes its style from its parent in the rendering tree,
//! so `use` content inherits from the `use`; clip paths, masks, patterns,
//! gradients, and filters inherit from their own ancestors. A shape fills
//! and then strokes its geometry; its stroke is expanded by the stroker in
//! user space, or in device space for `vector-effect:
//! non-scaling-stroke`.
//!
//! An element with opacity below 1, a blend mode, `isolation: isolate`, a
//! clip path, a mask, or a filter draws into a group, in SVG's order:
//! its filters, the first innermost, then the clip path, then the mask,
//! then opacity and the blend. A clip path of one shape clips the group
//! directly; one of several shapes, or with clip paths of its own, is
//! drawn as an alpha mask of opaque fills, nested in a group of its own
//! when the element also has a mask. A group's layer is bounded by what
//! its content paints. A clip path reference that does not resolve to a
//! `clipPath` clips nothing, as CSS Masking states, and one that is empty
//! clips everything; a mask reference that does not resolve hides the
//! element, as a transparent mask layer would; a filter reference that
//! does not resolve leaves the element unfiltered, as Filter Effects
//! states, and a filter without primitives hides it.
//!
//! Under a rotation or skew, an element's filters run in an image of what
//! the drawn pixels show of the filter region, whose pixels lie along the
//! axes of user space, and which then draws in its place.

use std::collections::HashMap;
use std::f64::consts::SQRT_2;
use std::mem::size_of;
use std::rc::Rc;
use std::sync::Arc;

use super::element::{Kind, Region, Sides, Viewport};
use super::image::Shown;
use super::path;
use super::style::{Context, Property, Style};
use super::tree::{Id, Tree};
use super::units::{self, Axis, Length};
use super::{Error, Limits, MAX_COMPILED, MAX_NESTING, MAX_REFERENCES, Shapes, SvgDocument};
use crate::lookup::Seed;
use crate::outline::Command;
use crate::paint::{
    self, Affine, Drawing, Group, IDENTITY, Image, MaskKind, Mode, Op, Shape, Space, Traced,
    Tracer, Within, apply, multiply,
};
use crate::raster::{FillRule, Raster};
use crate::stroke::StrokeStyle;

/// What a command of a path counts against the picture's [`paint::max_work`].
const CURVE: u64 = 4;

/// What a shape itself counts against [`paint::max_work`] when filled.
const SHAPE: u64 = 32;

/// What a unit of a stroke's work ([`stroke`](crate::stroke::stroke)) counts
/// against it.
const STROKE_UNIT: u64 = 8;

/// The pixels, for each of the device's along an axis, that an image drawn
/// beforehand may hold: it takes the first at which it fits
/// ([`Compiler::fits`]). One that is too large for an image at the last, where
/// it would show as a smear, is left out alone.
pub(super) const SCALES: [f64; 5] = [1.0, 1.0 / 2.0, 1.0 / 4.0, 1.0 / 8.0, 1.0 / 16.0];

/// What a compilation starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Root {
    /// The root `svg` element, its viewport its own size, for a picture of
    /// these device pixels.
    Document(Raster),
    /// An element drawn as a `use` of it in the root's coordinate system,
    /// the root's viewport this many units square, as SVG-in-OpenType
    /// draws a glyph.
    Element(usize, f64),
}

/// A compiled picture.
pub(super) struct Compiled {
    pub ops: Vec<Op>,
    /// The device pixels it may paint, `[x0, y0, x1, y1]`.
    pub extent: Extent,
    /// The work compiling it took ([`Compiler::work`]).
    pub work: paint::Work,
    /// The pixels of the largest image that draws before it, as
    /// [`Compiler::largest`] has them.
    largest: f64,
}

/// Device pixels painted, `[x0, y0, x1, y1]`, `None` for none.
pub(super) type Extent = Option<[f64; 4]>;

pub(super) fn union(a: Extent, b: Extent) -> Extent {
    match (a, b) {
        (None, e) | (e, None) => e,
        (Some(a), Some(b)) => Some([
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]),
    }
}

fn intersect(a: Extent, b: [f64; 4]) -> Extent {
    let a = a?;
    let r = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    (r[2] > r[0] && r[3] > r[1]).then_some(r)
}

/// The transform and viewport an element draws in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct State {
    /// User space to device pixels.
    pub transform: Affine,
    /// The viewport's size in user units, which percentages refer to.
    pub viewport: [f64; 2],
    /// The device pixels along each axis for each of the picture's: one, or
    /// fewer in an image drawn beforehand from fewer ([`Compiler::most`]).
    pub scale: [f64; 2],
}

impl State {
    /// How many of the picture's pixels a unit along each axis of a space is
    /// long, which `m` maps to device pixels. O(1).
    pub fn picture_lengths(&self, m: &Affine) -> [f64; 2] {
        let [kx, ky] = self.scale;
        [(m[0] / kx).hypot(m[1] / ky), (m[2] / kx).hypot(m[3] / ky)]
    }
}

/// The `width` and `height`, in user units, a `use` gives the `svg` or
/// `symbol` it draws, each `None` when it leaves the target its own.
type UseSize = [Option<f64>; 2];

/// What an object bounding box depends on: the element, and the bits of
/// its viewport's size and of the size a `use` gives it.
type BoxKey = (usize, [u64; 2], [Option<u64>; 2]);

/// The elements and path segments a picture may still take: those the document
/// has, and [`Limits::instances`] and [`Limits::segments`] more.
#[derive(Clone, Copy)]
pub(super) struct Room {
    elements: u64,
    segments: u64,
}

impl Room {
    pub fn new(limits: &Limits, [elements, segments]: [u64; 2]) -> Room {
        Room {
            elements: limits.instances.saturating_add(elements),
            segments: limits.segments.saturating_add(segments),
        }
    }

    /// Counts `n` elements. O(1).
    fn elements(&mut self, n: u64) -> Result<(), Error> {
        let left = self.elements.checked_sub(n);
        self.elements = left.ok_or(Error::Limit("elements drawn"))?;
        Ok(())
    }

    /// Counts `n` path segments. O(1).
    pub fn segments(&mut self, n: u64) -> Result<(), Error> {
        let left = self.segments.checked_sub(n);
        self.segments = left.ok_or(Error::Limit("path segments drawn"))?;
        Ok(())
    }
}

/// A compilation in progress.
pub(super) struct Compiler<'a> {
    pub tree: &'a Tree,
    pub context: &'a Context,
    pub ops: Vec<Op>,
    /// Bytes of ops, outlines, stops, and filters so far, against
    /// [`MAX_COMPILED`].
    bytes: usize,
    /// What it may still draw, each time a reference repeats it.
    drawn: Room,
    /// What it may still measure for bounding boxes, in the same way.
    measured: Room,
    /// The referenced elements being drawn, innermost last.
    pub refs: Vec<usize>,
    depth: usize,
    /// The part of itself that each image drew last, by element and
    /// [`Part::factor`](crate::image::part::Part::factor).
    pub images: HashMap<(usize, [u32; 2]), Shown, Seed>,
    /// The most pixels that an image of pattern tiles or filtered content may
    /// show: one of more draws from fewer for each of the device's
    /// ([`SCALES`]). Infinite where it has no limit.
    most: f64,
    /// Those that the largest shows, infinite where no image holds as many or
    /// they are not known, and 0 without one.
    largest: f64,
    /// What it took so far of the picture's work: paths at [`CURVE`] a command,
    /// and the strokes' at [`STROKE_UNIT`] a unit. Compiling may pass the limit,
    /// once, and then fails.
    pub work: paint::Work,
    /// The pixels the content compiled now draws into: the picture's, its
    /// pattern image's, or those a filter around it reads; `None` for a
    /// glyph's picture until its content has compiled once, which decides them.
    pub area: Option<[f64; 4]>,
    /// Whether an image the ops compiled now draw holds only what `area`
    /// shows of it, so that they draw no other pixels.
    pub cut: bool,
    /// Whether the ops compiled now may draw more parts of a pattern's tile
    /// than `area`, so that their shapes keep what lies outside it.
    pub parted: bool,
    /// The size the picture draws at, whose limits its pattern tiles and
    /// filtered images take too.
    pub size: f32,
    /// The computed styles found so far ([`Self::tree_style`]).
    styles: HashMap<usize, Rc<Style>, Seed>,
    /// Object bounding boxes found so far.
    bboxes: HashMap<BoxKey, Option<[f64; 4]>, Seed>,
    /// The shapes found so far, when the document's are listed, not drawn
    /// ([`SvgDocument::shapes`]): then nothing compiles to ops.
    pub shapes: Option<Shapes>,
    tracer: Tracer,
    /// Optional streaming painter for bounded renders (`<= 160 × 160`).
    stream: Option<&'a mut paint::Stream<'static>>,
    /// Nesting depth of buffered captures (`separately` or non-streamed groups).
    capture_depth: usize,
}

/// Renders `document` into `area` under `transform` at `size`, streaming
/// directly onto a bounded surface when [`paint::Stream::can_stream`] holds
/// and falling back to multi-scale buffered compilation if an oversized
/// pre-drawn image requires downscaling. O(as for [`draw`]).
pub(super) fn render_document(
    document: &SvgDocument,
    context: &Context,
    transform: &Affine,
    area: Raster,
    size: f32,
) -> Result<paint::Picture, Error> {
    if paint::Stream::can_stream(area) {
        let rect = {
            let (x, y) = (f64::from(area.x), f64::from(area.y));
            let (w, h) = (f64::from(area.width), f64::from(area.height));
            [x, y, x + w, y + h]
        };
        let mut stream = paint::Stream::new(area, Space::Srgb, size, document.images());
        let (res, largest, spent, limit) = {
            let mut compiler = Compiler::new(document, context, Some(rect), size);
            compiler.stream = Some(&mut stream);
            let mut res = compiler.root(0, transform, document.size());
            if res.is_ok() && !compiler.ops.is_empty() {
                let ops = std::mem::take(&mut compiler.ops);
                if let Some(s) = compiler.stream.as_deref_mut()
                    && let Err(err) = s.flush_ops(&ops, &mut compiler.work)
                {
                    res = Err(err.into());
                }
            }
            (
                res,
                compiler.largest,
                compiler.work.spent,
                compiler.work.limit,
            )
        };
        match res {
            Ok(_) => return Ok(stream.finish(paint::Form::Srgb)),
            Err(Error::Paint(paint::Error::Memory | paint::Error::Size | paint::Error::Work))
                if largest > 0.0 && spent <= limit =>
            {
                let most = (largest / 3.0).min(image_pixels(size));
                let drawn = draw_from(
                    document,
                    context,
                    Root::Document(area),
                    transform,
                    size,
                    most,
                    1,
                    spent,
                    |picture, _| picture.picture(document.images()),
                )?;
                return Ok(drawn.expect("a picture of the area"));
            }
            Err(err) => return Err(err),
        }
    }
    let drawn = draw(
        document,
        context,
        Root::Document(area),
        transform,
        size,
        |picture, _| picture.picture(document.images()),
    )?;
    Ok(drawn.expect("a picture of the area"))
}

/// What `draw` makes of the picture of `document` from `root` under
/// `transform`, drawn at `size`, once all of it is known to be within the
/// limits ([`paint::prepare`]), and of its pixels; `None` when it paints none.
///
/// Where it passes the memory, the pixel operations, or the sides that an image
/// may have, the images it draws beforehand take fewer pixels: at most a third
/// of those of the largest, which half of them along each axis are even where
/// they round up, so that these shrink and small ones stay as they are, up to
/// four times over, as long as the compilations that failed took at most as much
/// work as one picture may. O(as for [`compile`] and [`paint::prepare`], at most
/// five times, and for `draw`).
pub(super) fn draw<T>(
    document: &SvgDocument,
    context: &Context,
    root: Root,
    transform: &Affine,
    size: f32,
    draw: impl FnOnce(paint::Prepared, Raster) -> Result<T, paint::Error>,
) -> Result<Option<T>, Error> {
    draw_from(
        document,
        context,
        root,
        transform,
        size,
        f64::INFINITY,
        0,
        0,
        draw,
    )
}

#[allow(clippy::too_many_arguments)]
fn draw_from<T>(
    document: &SvgDocument,
    context: &Context,
    root: Root,
    transform: &Affine,
    size: f32,
    mut most: f64,
    mut attempts: usize,
    mut failed: u64,
    draw: impl FnOnce(paint::Prepared, Raster) -> Result<T, paint::Error>,
) -> Result<Option<T>, Error> {
    let mut area = match root {
        Root::Document(area) => Some(area),
        Root::Element(..) => None,
    };
    // How much of what its filter's region shows an image paints, and so holds,
    // is not known before it compiles, so the first time each may show any.
    loop {
        let compiled = compile(document, context, root, transform, size, area, most)?;
        if let Root::Element(_, em) = root
            && area.is_none()
        {
            let middle = apply(transform, [em / 2.0, -em / 2.0]);
            let painted = compiled.extent;
            area = painted.and_then(|painted| paint::picture_area(painted, middle));
        }
        let Some(area) = area else {
            return Ok(None);
        };
        (attempts, failed) = (attempts + 1, failed + compiled.work.spent);
        match paint::prepare(&compiled.ops, area, Space::Srgb, size, compiled.work) {
            Err(paint::Error::Memory | paint::Error::Size | paint::Error::Work)
                if compiled.largest > 0.0
                    && attempts < SCALES.len()
                    && failed <= compiled.work.limit =>
            {
                most = (compiled.largest / 3.0).min(image_pixels(size));
            }
            prepared => return Ok(Some(draw(prepared?, area)?)),
        }
    }
}

/// The pixels of the largest image that a picture drawn at `size` holds
/// ([`paint::max_image`]). O(1).
fn image_pixels(size: f32) -> f64 {
    (paint::max_image(size) / 4) as f64
}

/// Compiles `document` from `root` under `transform`, for a picture of the
/// pixels `area`, when they are known, drawn at `size`, whose images drawn
/// beforehand show at most `most` pixels each where they can
/// ([`Compiler::fits`]). O(e + s + w) expected for the e elements and s path
/// segments it draws or measures, and the bytes and work w it charges
/// ([`Compiler::charge`], [`Compiler::spend`]).
pub(super) fn compile(
    document: &SvgDocument,
    context: &Context,
    root: Root,
    transform: &Affine,
    size: f32,
    area: Option<Raster>,
    most: f64,
) -> Result<Compiled, Error> {
    let area = area.map(|area| {
        let (x, y) = (f64::from(area.x), f64::from(area.y));
        let (width, height) = (f64::from(area.width), f64::from(area.height));
        [x, y, x + width, y + height]
    });
    let mut compiler = Compiler::new(document, context, area, size);
    compiler.most = most;
    let (target, size) = match root {
        Root::Document(_) => (0, document.size()),
        Root::Element(target, em) => (target, [em, em]),
    };
    let extent = compiler.root(target, transform, size)?;
    Ok(Compiled {
        ops: compiler.ops,
        extent,
        work: compiler.work,
        largest: compiler.largest,
    })
}

/// Checks the elements and path segments drawing `document` takes once `use`
/// references expand against its limits, a `use` on a cycle referencing
/// nothing. O(n) for the n elements of the document, each counted once.
pub(super) fn check_instances(document: &SvgDocument) -> Result<(), Error> {
    let tree = &document.tree;
    // What draws with `node`: its children, or what it references.
    let parts = |node: usize| {
        let kind = &tree.nodes[node].kind;
        let container = matches!(
            kind,
            Kind::Svg(_) | Kind::Symbol(_) | Kind::Group | Kind::Switch(_)
        );
        let children = container.then(|| tree.children(node));
        let target = matches!(kind, Kind::Use(_)).then(|| tree.referenced(node));
        children.into_iter().flatten().chain(target.flatten())
    };
    // The elements and segments of each element reached, none while those of
    // its parts are counted.
    let mut costs: Vec<Option<[u64; 2]>> = vec![None; tree.nodes.len()];
    let mut stack = vec![(0, false)];
    while let Some((node, counted)) = stack.pop() {
        if counted {
            let segments = match &tree.nodes[node].kind {
                Kind::Shape(shape) => shape.segments(),
                _ => 0,
            };
            let mut cost = [1, segments];
            for part in parts(node) {
                let part = costs[part].unwrap_or_default();
                cost = std::array::from_fn(|i| cost[i].saturating_add(part[i]));
            }
            costs[node] = Some(cost);
        } else if costs[node].is_none() {
            costs[node] = Some([0; 2]);
            stack.push((node, true));
            stack.extend(parts(node).map(|part| (part, false)));
        }
    }
    let [elements, segments] = costs[0].unwrap_or_default();
    let mut room = Room::new(&document.limits, document.own());
    room.elements(elements)?;
    room.segments(segments)
}

/// `sides` in user units of a viewport of size `viewport`. O(1).
pub(super) fn user_sides(sides: &Sides, viewport: [f64; 2]) -> [Option<f64>; 4] {
    let axes = [Axis::X, Axis::Y, Axis::X, Axis::Y];
    std::array::from_fn(|i| sides[i].map(|side| side.resolve(axes[i], viewport)))
}

/// The rectangle `[x, y, width, height]` of `sides` in user space: in units
/// of the object bounding box `units` maps ([`bbox_units`]), else of a
/// viewport of size `viewport`. O(1).
pub(super) fn region(sides: [Length; 4], units: Option<Affine>, viewport: [f64; 2]) -> [f64; 4] {
    match units {
        Some(m) => {
            let [x, y, w, h] = sides.map(|side| side.fraction());
            [m[4] + x * m[0], m[5] + y * m[3], w * m[0], h * m[3]]
        }
        None => {
            let [x, y, w, h] = sides;
            [
                x.resolve(Axis::X, viewport),
                y.resolve(Axis::Y, viewport),
                w.resolve(Axis::X, viewport),
                h.resolve(Axis::Y, viewport),
            ]
        }
    }
}

/// The pixels of `within`, `[x0, y0, x1, y1]`, that sampling `rect` reads:
/// those a sample at its edge blends in among them. O(1).
fn sampled(rect: [f64; 4], within: [i32; 4]) -> [i32; 4] {
    let [x0, y0, x1, y1] = rect;
    let [left, top, right, bottom] = within;
    // Within `within`, so within `i32`.
    let clamp = |v: f64, from: i32, to: i32| v.clamp(from.into(), to.into()) as i32;
    [
        clamp(x0.floor() - 2.0, left, right),
        clamp(y0.floor() - 2.0, top, bottom),
        clamp(x1.ceil() + 2.0, left, right),
        clamp(y1.ceil() + 2.0, top, bottom),
    ]
}

/// The bounding box of `rect` under `m`. O(1).
pub(super) fn map_rect(rect: [f64; 4], m: &Affine) -> [f64; 4] {
    let [x0, y0, x1, y1] = rect;
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(|p| apply(m, p));
    corners
        .iter()
        .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| {
            [
                b[0].min(p[0]),
                b[1].min(p[1]),
                b[2].max(p[0]),
                b[3].max(p[1]),
            ]
        })
}

/// The map from object-bounding-box units to user space of `bbox`, `None`
/// for a box without width or height. O(1).
pub(super) fn bbox_units(bbox: Option<[f64; 4]>) -> Option<Affine> {
    let [x0, y0, x1, y1] = bbox?;
    let (w, h) = (x1 - x0, y1 - y0);
    (w > 0.0 && h > 0.0 && w.is_finite() && h.is_finite()).then_some([w, 0.0, 0.0, h, x0, y0])
}

/// The space the children of `viewport` draw in under `state`, and its
/// rectangle `[x, y, width, height]` in the parent's user space; `None` when
/// it is empty or its `viewBox` cannot fit. O(1).
fn viewport_space(
    viewport: &Viewport,
    state: &State,
    via_use: Option<UseSize>,
) -> Option<(State, [f64; 4])> {
    let [x, y, own_width, own_height] = user_sides(&viewport.sides, state.viewport);
    let [use_width, use_height] = via_use.unwrap_or_default();
    // A side neither gives is 100 %.
    let (x, y) = (x.unwrap_or(0.0), y.unwrap_or(0.0));
    let w = use_width.or(own_width).unwrap_or(state.viewport[0]);
    let h = use_height.or(own_height).unwrap_or(state.viewport[1]);
    if !(w > 0.0 && h > 0.0) {
        return None;
    }
    let (fit, inner) = match viewport.view_box {
        Some(b) => (units::fit(b, viewport.ratio, [x, y, w, h])?, [b[2], b[3]]),
        None => ([1.0, 0.0, 0.0, 1.0, x, y], [w, h]),
    };
    let content = State {
        transform: multiply(&state.transform, &fit),
        viewport: inner,
        scale: state.scale,
    };
    Some((content, [x, y, w, h]))
}

/// A clip path resolved for one element.
enum Clip {
    /// No clipping.
    None,
    /// One shape and what it covers.
    Shape(Shape, Extent),
    /// The ops of an alpha mask.
    Ops(Vec<Op>),
    /// Everything clipped away.
    Empty,
}

/// What an element's mask reference resolves to.
enum Masking {
    /// No mask applies.
    None,
    /// The element is not drawn.
    Hidden,
    /// The mask's kind, its ops, and the device pixels it may let through.
    Apply(MaskKind, Vec<Op>, Extent),
}

/// The compositing [`Compiler::composite`] puts around an element's
/// content, resolved before the content draws.
enum Effects {
    /// None: the content draws as it is.
    Plain,
    /// The element is not drawn.
    Hidden,
    Apply(Box<Applied>),
}

/// The effects of an element that has some, and where its group's ops
/// start.
struct Applied {
    opacity: f32,
    mode: Mode,
    clip: Clip,
    mask: Option<(MaskKind, Vec<Op>, Extent)>,
    filtering: Option<Filtering>,
    /// What the content draws under: the element's own state, or its filters'
    /// scaled space.
    state: State,
    /// The op that becomes the group's push.
    mark: usize,
    /// The op that becomes the push of the group the clip's mask applies
    /// to, under the mask, when the element has both.
    nested: Option<usize>,
    /// Whether this group was opened directly on `Compiler::stream`.
    streamed: bool,
    /// Clip extent for a streamed group with a single-shape clip.
    stream_clip_bounds: Option<Extent>,
}

/// The filters opened around an element's content.
struct Filtering {
    /// The first applied first.
    filters: Vec<Arc<paint::Filter>>,
    outer: Outer,
    /// The image the filtered content draws into, when it takes one.
    image: Option<FilteredImage>,
}

/// An image filtered content draws into.
struct FilteredImage {
    place: Place,
    /// The ops before it.
    ops: Vec<Op>,
    outer: Outer,
}

/// Where an image of filtered content lies, its pixels along the axes of user
/// space.
struct Place {
    /// From its pixels to the device's.
    placed: Affine,
    /// The outermost filter's region, and its pixels whose place the picture
    /// shows.
    region: [i32; 4],
    shown: [i32; 4],
}

/// [`Compiler::area`], [`Compiler::cut`], and [`Compiler::parted`] outside
/// content that draws into pixels of its own.
pub(super) struct Outer {
    area: Option<[f64; 4]>,
    cut: bool,
    parted: bool,
}

/// A viewport's clip, opened around its children.
struct ViewportClip {
    shape: Shape,
    /// The device pixels it covers.
    bounds: [f64; 4],
    /// The op that becomes its group's push.
    mark: usize,
    /// Whether this clip group was opened directly on `Compiler::stream`.
    streamed: bool,
}

/// What an element's filter references resolve to.
pub(super) enum Filters {
    /// No filter applies.
    None,
    /// The element is not drawn.
    Hidden,
    /// The filters, the first applied first.
    Apply(Vec<Arc<paint::Filter>>),
}

impl<'a> Compiler<'a> {
    /// A compilation of `document` for a picture of the pixels `area` drawn at
    /// `size`, before it draws anything. O(e) for the document's e elements.
    pub fn new(
        document: &'a SvgDocument,
        context: &'a Context,
        area: Option<[f64; 4]>,
        size: f32,
    ) -> Compiler<'a> {
        let seed = Seed::new();
        let room = Room::new(&document.limits, document.own());
        Compiler {
            tree: &document.tree,
            context,
            ops: Vec::new(),
            bytes: 0,
            drawn: room,
            measured: room,
            refs: Vec::new(),
            depth: 0,
            images: HashMap::with_hasher(seed),
            most: f64::INFINITY,
            largest: 0.0,
            work: document.work(size),
            area,
            cut: false,
            parted: false,
            size,
            styles: HashMap::with_hasher(seed),
            bboxes: HashMap::with_hasher(seed),
            shapes: None,
            tracer: Tracer::default(),
            stream: None,
            capture_depth: 0,
        }
    }

    /// Whether ops are currently streaming directly to [`Self::stream`]. O(1).
    #[inline(always)]
    fn streaming(&self) -> bool {
        self.stream.is_some() && self.capture_depth == 0
    }

    /// Flushes any buffered ops onto [`Self::stream`] when leaving the
    /// outermost buffered capture. O(as for [`paint::Stream::flush_ops`]).
    fn flush_stream(&mut self) -> Result<(), Error> {
        if self.capture_depth == 0 && !self.ops.is_empty() && self.stream.is_some() {
            let ops = std::mem::take(&mut self.ops);
            self.stream
                .as_deref_mut()
                .expect("stream present")
                .flush_ops(&ops, &mut self.work)?;
        }
        Ok(())
    }

    /// Charges `bytes` against [`MAX_COMPILED`].
    pub fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        self.bytes += bytes;
        if self.bytes > MAX_COMPILED {
            Err(Error::Limit("compiled size"))
        } else {
            Ok(())
        }
    }

    /// Charges `work` against the picture's limit, shared with its drawing.
    pub(super) fn spend(&mut self, work: u64) -> Result<(), Error> {
        self.work.spent = self.work.spent.saturating_add(work);
        if self.work.spent > self.work.limit {
            Err(Error::Paint(paint::Error::Work))
        } else {
            Ok(())
        }
    }

    /// Whether an image drawn beforehand may show `width` × `height` pixels at
    /// `scale`: at most [`Self::most`], and more than [`paint::WIDEST`] a side or
    /// [`image_pixels`] in all only while that has no limit. One that may not
    /// draws at the next of the [`SCALES`]. At the last it shows more than
    /// [`Self::most`] too: a picture without the room for that fails, rather than
    /// lack the image. O(1).
    pub fn fits(&mut self, scale: f64, width: f64, height: f64) -> bool {
        let pixels = width * height;
        let possible =
            width.max(height) <= f64::from(paint::WIDEST) && pixels <= image_pixels(self.size);
        let last = possible && scale == SCALES[SCALES.len() - 1];
        let pixels = if possible { pixels } else { f64::INFINITY };
        let fits = last || pixels <= self.most;
        if fits {
            self.largest = self.largest.max(pixels);
        }
        fits
    }

    pub fn emit(&mut self, op: Op) -> Result<(), Error> {
        self.charge(size_of::<Op>())?;
        if self.capture_depth == 0
            && let Op::Fill { shape, paint } = &op
            && let Some(stream) = self.stream.as_deref_mut()
        {
            stream.fill(shape.as_ref(), paint, &mut self.work)?;
            return Ok(());
        }
        self.ops.push(op);
        Ok(())
    }

    /// Counts `n` more elements drawn. O(1).
    pub fn count_elements(&mut self, n: u64) -> Result<(), Error> {
        self.drawn.elements(n)
    }

    /// Enters reference `target`: `false` when it is already being drawn,
    /// a cycle. Errors past [`MAX_REFERENCES`]. O(r) for the r ≤ 32
    /// references entered.
    pub fn enter(&mut self, target: usize) -> Result<bool, Error> {
        if self.refs.contains(&target) {
            return Ok(false);
        }
        if self.refs.len() >= MAX_REFERENCES {
            return Err(Error::Limit("reference depth"));
        }
        self.refs.push(target);
        Ok(true)
    }

    pub fn leave(&mut self) {
        self.refs.pop();
    }

    /// The computed style of `node` from its document ancestors, as
    /// referenced resources take it. O(1) expected once found, and O(p) for
    /// the p properties of `node` and of each ancestor whose own is not.
    pub fn tree_style(&mut self, node: usize) -> Rc<Style> {
        let mut unknown = Vec::new();
        let mut next = Some(node);
        let mut known = None;
        while let Some(node) = next {
            known = self.styles.get(&node).cloned();
            if known.is_some() {
                break;
            }
            unknown.push(node);
            next = self.tree.nodes[node].parent;
        }
        let mut style = known.unwrap_or_else(|| Rc::new(Style::initial(self.context)));
        while let Some(node) = unknown.pop() {
            style = Rc::new(style.child(&self.tree.nodes[node].style, self.context));
            self.styles.insert(node, Rc::clone(&style));
        }
        style
    }

    /// Draws `target` in the space of the root `svg`: its viewport `size`,
    /// its `viewBox`, and its `transform`. The root draws as itself,
    /// unclipped, and any other element as a `use` of it would, an `svg` or
    /// `symbol` as a viewport of its own size. No `use` draws it, so it
    /// enters no reference, and a `use` that is the element enters itself.
    /// Under a `transform` that is not finite nothing draws. O(as for
    /// [`Self::element`]).
    pub fn root(
        &mut self,
        target: usize,
        transform: &Affine,
        size: [f64; 2],
    ) -> Result<Extent, Error> {
        if !transform.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let style = self.tree_style(0);
        let node = &self.tree.nodes[0];
        let Kind::Svg(root) = &node.kind else {
            return Ok(None);
        };
        let (fit, inner) = match root.view_box {
            Some(b) => match units::fit(b, root.ratio, [0.0, 0.0, size[0], size[1]]) {
                Some(m) => (m, [b[2], b[3]]),
                None => return Ok(None),
            },
            None => (IDENTITY, size),
        };
        // The outermost `svg` has a CSS box, whose `transform-origin` is
        // its centre (CSS Transforms 1).
        let (cx, cy) = (size[0] / 2.0, size[1] / 2.0);
        let own = multiply(
            &multiply(&[1.0, 0.0, 0.0, 1.0, cx, cy], &node.transform),
            &[1.0, 0.0, 0.0, 1.0, -cx, -cy],
        );
        if !style.display {
            return Ok(None);
        }
        let state = State {
            transform: multiply(&multiply(transform, &own), &fit),
            viewport: inner,
            scale: [1.0; 2],
        };
        match target {
            0 => self.composite(0, &style, &state, None, |c, state| {
                c.children(0, &style, state)
            }),
            _ => self.element(target, &style, &state, Some([None, None])),
        }
    }

    /// Draws the children of `node` in order. O(as for each child).
    pub fn children(&mut self, node: usize, style: &Style, state: &State) -> Result<Extent, Error> {
        let mut extent = None;
        for child in self.tree.children(node) {
            extent = union(extent, self.element(child, style, state, None)?);
        }
        Ok(extent)
    }

    /// Draws element `node` under a parent of computed style `parent`,
    /// with the `width` and `height` of the `use` drawing it when it is
    /// an `svg` or `symbol` a `use` references. O(the element's subtree
    /// and references drawn).
    pub fn element(
        &mut self,
        node: usize,
        parent: &Style,
        state: &State,
        via_use: Option<UseSize>,
    ) -> Result<Extent, Error> {
        // One that does not draw takes its visit too, each time a reference
        // repeats its parent.
        self.count_elements(1)?;
        let n = &self.tree.nodes[node];
        if !n.kind.draws(via_use.is_some()) {
            return Ok(None);
        }
        if self.depth >= MAX_NESTING {
            return Err(Error::Limit("element nesting"));
        }
        let mut style = parent.child(&n.style, self.context);
        if !style.display {
            return Ok(None);
        }
        // Fold single-shape opacity into fill/stroke opacity when streaming so
        // semi-transparent paths avoid allocating an extra group layer.
        if self.streaming()
            && matches!(n.kind, Kind::Shape(_))
            && style.mix_blend_mode == Mode::SourceOver
            && style.clip_path.is_none()
            && style.mask.is_none()
            && style.filter.is_none()
        {
            let op = crate::paint::fraction(style.opacity);
            if op > 0.0 && op < 1.0 {
                let is_pattern = |p: &super::style::Paint| match p {
                    super::style::Paint::Server(id, _) => self
                        .tree
                        .target(*id)
                        .is_some_and(|t| matches!(self.tree.nodes[t].kind, Kind::Pattern(_))),
                    _ => false,
                };
                let no_stroke = matches!(style.stroke, super::style::Paint::None);
                let no_fill = matches!(style.fill, super::style::Paint::None);
                if no_stroke && !is_pattern(&style.fill) {
                    style.fill_opacity = crate::paint::fraction(style.fill_opacity) * op;
                    style.opacity = 1.0;
                } else if no_fill && !is_pattern(&style.stroke) {
                    style.stroke_opacity = crate::paint::fraction(style.stroke_opacity) * op;
                    style.opacity = 1.0;
                }
            }
        }
        let inner = State {
            transform: multiply(&state.transform, &self.local(node, state.viewport)),
            ..*state
        };
        self.depth += 1;
        let result = self.composite(node, &style, &inner, via_use, |c, state| {
            c.content(node, &style, state, via_use)
        });
        self.depth -= 1;
        result
    }

    /// The content of `node`, without its compositing. O(as for
    /// [`Self::element`]).
    fn content(
        &mut self,
        node: usize,
        style: &Style,
        state: &State,
        via_use: Option<UseSize>,
    ) -> Result<Extent, Error> {
        match &self.tree.nodes[node].kind {
            Kind::Group => self.children(node, style, state),
            Kind::Switch(Some(child)) => self.element(*child, style, state, None),
            Kind::Svg(viewport) | Kind::Symbol(viewport) => {
                self.viewport(node, viewport, style, state, via_use)
            }
            Kind::Use(sides) => self.reference(node, sides, style, state),
            Kind::Image(image) => self.image(node, image, style, state),
            Kind::Shape(shape) => self.shape(shape, style, state),
            _ => Ok(None),
        }
    }

    /// The transform of `node` into its parent's user space, a `use`'s `x`
    /// and `y` included. O(1).
    fn local(&self, node: usize, viewport: [f64; 2]) -> Affine {
        let n = &self.tree.nodes[node];
        match &n.kind {
            Kind::Use(sides) => {
                let [x, y, ..] = user_sides(sides, viewport).map(|side| side.unwrap_or(0.0));
                multiply(&n.transform, &[1.0, 0.0, 0.0, 1.0, x, y])
            }
            _ => n.transform,
        }
    }

    /// Draws what `use` element `user`, of sides `sides` and computed style
    /// `style`, references. O(as for [`Self::element`]).
    fn reference(
        &mut self,
        user: usize,
        sides: &Sides,
        style: &Style,
        state: &State,
    ) -> Result<Extent, Error> {
        let Some(target) = self.enter_use(user)? else {
            return Ok(None);
        };
        let [.., width, height] = user_sides(sides, state.viewport);
        let extent = self.element(target, style, state, Some([width, height]))?;
        self.leave();
        Ok(extent)
    }

    /// Enters `use` element `user` and gives the element it references;
    /// `None`, entering nothing, when it references none, or is inside it or
    /// already entered, a cycle. O(as for [`Self::enter`]).
    fn enter_use(&mut self, user: usize) -> Result<Option<usize>, Error> {
        let target = self.tree.referenced(user);
        match target.filter(|&target| !self.tree.contains(target, user)) {
            Some(target) if self.enter(user)? => Ok(Some(target)),
            _ => Ok(None),
        }
    }

    /// A nested `svg`, or a `symbol` a `use` draws: a new viewport at
    /// `x`, `y` of `width` × `height`, the `use`'s when given, its
    /// `viewBox` fitted into it, clipped to it unless `overflow` is
    /// visible. The viewport is resolved and its clip opened and closed
    /// each in a call of its own, so the children draw from a small frame.
    /// O(as for its children).
    fn viewport(
        &mut self,
        node: usize,
        viewport: &Viewport,
        style: &Style,
        state: &State,
        via_use: Option<UseSize>,
    ) -> Result<Extent, Error> {
        let Some((content, rect)) = viewport_space(viewport, state, via_use) else {
            return Ok(None);
        };
        if style.overflow_visible || self.leave_out("overflow") {
            return self.children(node, style, &content);
        }
        let Some(clip) = self.open_viewport(rect, state)? else {
            return Ok(None);
        };
        let extent = self.children(node, style, &content)?;
        self.close_viewport(*clip, extent)
    }

    /// Opens the group clipping a viewport to `rect`, `[x, y, width,
    /// height]` under `state`; `None` when it covers no pixel. O(1).
    fn open_viewport(
        &mut self,
        rect: [f64; 4],
        state: &State,
    ) -> Result<Option<Box<ViewportClip>>, Error> {
        let [x, y, w, h] = rect;
        let (shape, bounds) = self.rectangle([x, y, x + w, y + h], &state.transform)?;
        let Some(bounds) = bounds else {
            return Ok(None);
        };
        if self.streaming() {
            self.charge(size_of::<Op>())?;
            self.stream.as_deref_mut().expect("streaming").push_group(
                1.0,
                Mode::SourceOver,
                Some(shape),
                None,
                &mut self.work,
            )?;
            return Ok(Some(Box::new(ViewportClip {
                shape: Shape::default(),
                bounds,
                mark: 0,
                streamed: true,
            })));
        }
        self.capture_depth += 1;
        let mark = self.ops.len();
        self.emit(Op::Pop)?;
        Ok(Some(Box::new(ViewportClip {
            shape,
            bounds,
            mark,
            streamed: false,
        })))
    }

    /// Closes the group [`Self::open_viewport`] opened around children
    /// painting `extent`, or drops it when they drew nothing. O(1).
    fn close_viewport(&mut self, clip: ViewportClip, extent: Extent) -> Result<Extent, Error> {
        let ViewportClip {
            shape,
            bounds,
            mark,
            streamed,
        } = clip;
        if streamed {
            if extent.is_some() {
                self.charge(size_of::<Op>())?;
            }
            self.stream
                .as_deref_mut()
                .expect("streaming")
                .pop_group(extent, &mut self.work)?;
            return Ok(intersect(extent, bounds));
        }
        let result = if self.ops.len() == mark + 1 {
            self.ops.truncate(mark);
            None
        } else {
            self.ops[mark] = Op::Push(Group {
                opacity: 1.0,
                mode: Mode::SourceOver,
                clip: Some(shape),
                filter: None,
            });
            self.emit(Op::Pop)?;
            intersect(extent, bounds)
        };
        self.capture_depth -= 1;
        self.flush_stream()?;
        Ok(result)
    }

    /// What a shape may take: it needs to be right only where the content draws,
    /// and has what is left of [`MAX_COMPILED`]. O(1).
    fn within(&self) -> Within {
        Within {
            area: self.area.filter(|_| !self.parted),
            bytes: MAX_COMPILED.saturating_sub(self.bytes),
        }
    }

    /// Takes a shape, charged, with the pixels it reaches over; `None` when it
    /// covers nothing. O(1).
    fn traced(&mut self, traced: Traced) -> Result<Option<(Shape, [f64; 4])>, Error> {
        let Ok(shape) = traced else {
            return Err(Error::Limit("compiled size"));
        };
        let Some(shape) = shape else {
            return Ok(None);
        };
        self.charge(shape.bytes())?;
        let extent = shape.reach().map(f64::from);
        Ok(Some((shape, extent)))
    }

    /// A rectangle as a shape: its corners under `m`. O(1).
    pub fn rectangle(&mut self, rect: [f64; 4], m: &Affine) -> Result<(Shape, Extent), Error> {
        let traced = self.tracer.rectangle(rect, m, self.within());
        let (shape, extent) = self.traced(traced)?.unzip();
        Ok((shape.unwrap_or_default(), extent))
    }

    /// The fill of `commands`, in user space, under `m`, with `rule`;
    /// `None` when it covers nothing. Each command is charged at [`CURVE`]
    /// ([`Compiler::spend`]). O(c + p) for c commands and the p pieces they make.
    pub fn fill_shape(
        &mut self,
        commands: &[Command],
        m: &Affine,
        rule: FillRule,
    ) -> Result<Option<(Shape, [f64; 4])>, Error> {
        self.spend(SHAPE + commands.len() as u64 * CURVE)?;
        let (work, traced) = self.tracer.fill(commands, m, rule, self.within());
        let shape = self.traced(traced)?;
        let pieces = shape.as_ref().map_or(0, |(s, _)| s.size() as u64);
        self.spend(work.saturating_add(pieces))?;
        Ok(shape)
    }

    /// The stroke of `commands`, in user space, under `state`; `None` when it
    /// covers nothing. Its work is charged at [`STROKE_UNIT`] a unit
    /// ([`Compiler::spend`]). O(as for [`stroke`](crate::stroke::stroke)).
    fn stroke_shape(
        &mut self,
        commands: &[Command],
        style: &StrokeStyle,
        state: &State,
    ) -> Result<Option<(Shape, [f64; 4])>, Error> {
        let (m, scale, within) = (&state.transform, state.scale, self.within());
        let most = self.work.left() / STROKE_UNIT;
        let traced = self.tracer.stroke(commands, style, m, scale, within, most);
        if let Ok((work, _)) = traced {
            self.spend(work.saturating_mul(STROKE_UNIT))?;
        }
        self.traced(traced.map(|(_, shape)| shape))
    }

    /// The stroke style of `style` in the viewport, `None` for no stroke;
    /// each dash length resolved is charged ([`Compiler::spend`]). O(d)
    /// for d dashes.
    fn stroke_style(
        &mut self,
        style: &Style,
        viewport: [f64; 2],
    ) -> Result<Option<StrokeStyle>, Error> {
        let width = style.stroke_width.resolve(Axis::Other, viewport);
        if !(width > 0.0 && width.is_finite()) {
            return Ok(None);
        }
        let dashes = match &style.stroke_dasharray {
            Some(lengths) => {
                self.spend(lengths.len() as u64)?;
                let values: Vec<f32> = lengths
                    .iter()
                    .map(|l| path::finite(l.resolve(Axis::Other, viewport)))
                    .collect();
                if values.iter().all(|&v| v >= 0.0) && values.iter().sum::<f32>() > 0.0 {
                    values
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };
        Ok(Some(StrokeStyle {
            width: path::finite(width),
            cap: style.stroke_linecap,
            join: style.stroke_linejoin,
            miter_limit: style.stroke_miterlimit,
            dashes,
            dash_offset: path::finite(style.stroke_dashoffset.resolve(Axis::Other, viewport)),
            non_scaling: style.non_scaling_stroke,
        }))
    }

    /// Fills and strokes `shape`, or lists it. O(as for its fill and stroke).
    fn shape(
        &mut self,
        shape: &path::Shape,
        style: &Style,
        state: &State,
    ) -> Result<Extent, Error> {
        if !style.visible {
            return Ok(None);
        }
        let commands = shape.geometry(state.viewport, &state.transform, &mut self.drawn)?;
        if commands.is_empty() {
            return Ok(None);
        }
        let paint = |c: &mut Self, paint, opacity, reach| {
            c.paint(paint, opacity, style.color, &commands, reach, state)
        };
        let fill = paint(self, &style.fill, style.fill_opacity, 0.0)?;
        let mut stroke = None;
        // No stroke needs no stroke style.
        if !matches!(style.stroke, super::style::Paint::None)
            && let Some(stroke_style) = self.stroke_style(style, state.viewport)?
        {
            // A corner's miter or a square end reaches the furthest.
            let furthest = f64::from(stroke_style.miter_limit).max(SQRT_2) / 2.0;
            let reach = match stroke_style.non_scaling {
                true => f64::INFINITY,
                false => f64::from(stroke_style.width) * furthest,
            };
            stroke = paint(self, &style.stroke, style.stroke_opacity, reach)?
                .map(|paint| (paint, stroke_style));
        }
        if self.shapes.is_some() {
            let fill = fill.map(|paint| (paint, style.fill_rule));
            self.list(super::Shape {
                path: commands.into_owned(),
                transform: state.transform,
                fill,
                stroke,
                opacity: paint::fraction(style.opacity),
            })?;
            return Ok(None);
        }
        // Another text colour may show what a glyph leaves clear.
        let glyph = self.context.opentype;
        let shows =
            |paint: &paint::Paint| glyph || !matches!(paint, paint::Paint::Solid([.., 0.0]));
        let mut extent = None;
        if self.streaming() {
            if let Some(paint) = fill.filter(shows) {
                self.spend(SHAPE + commands.len() as u64 * CURVE)?;
                let (work, res) = self.tracer.fill_in_place(
                    &commands,
                    &state.transform,
                    style.fill_rule,
                    self.within(),
                );
                let some = res.map_err(|_| Error::Limit("compiled size"))?;
                if some {
                    let shape = self.tracer.shape_ref();
                    let bytes = shape.bytes();
                    let pieces = shape.size() as u64;
                    let bounds = shape.reach().map(f64::from);
                    let charge_res = self
                        .charge(bytes)
                        .and_then(|()| self.spend(work.saturating_add(pieces)))
                        .and_then(|()| self.charge(size_of::<Op>()));
                    let draw_res = match charge_res {
                        Ok(()) => self
                            .stream
                            .as_deref_mut()
                            .expect("streaming")
                            .fill(Some(self.tracer.shape_ref()), &paint, &mut self.work)
                            .map_err(Error::from),
                        Err(err) => Err(err),
                    };
                    self.tracer.recycle();
                    draw_res?;
                    extent = Some(bounds);
                } else {
                    self.spend(work)?;
                }
            }
            if let Some((paint, stroke_style)) = stroke.filter(|(paint, _)| shows(paint)) {
                let (m, scale, within) = (&state.transform, state.scale, self.within());
                let most = self.work.left() / STROKE_UNIT;
                let (work, some) = self
                    .tracer
                    .stroke_in_place(&commands, &stroke_style, m, scale, within, most)
                    .map_err(|_| Error::Limit("compiled size"))?;
                if some {
                    let shape = self.tracer.shape_ref();
                    let bytes = shape.bytes();
                    let bounds = shape.reach().map(f64::from);
                    let charge_res = self
                        .spend(work.saturating_mul(STROKE_UNIT))
                        .and_then(|()| self.charge(bytes))
                        .and_then(|()| self.charge(size_of::<Op>()));
                    let draw_res = match charge_res {
                        Ok(()) => self
                            .stream
                            .as_deref_mut()
                            .expect("streaming")
                            .fill(Some(self.tracer.shape_ref()), &paint, &mut self.work)
                            .map_err(Error::from),
                        Err(err) => Err(err),
                    };
                    self.tracer.recycle();
                    draw_res?;
                    extent = union(extent, Some(bounds));
                } else {
                    self.spend(work.saturating_mul(STROKE_UNIT))?;
                }
            }
            return Ok(extent);
        }
        if let Some(paint) = fill.filter(shows)
            && let Some((shape, bounds)) =
                self.fill_shape(&commands, &state.transform, style.fill_rule)?
        {
            self.emit(Op::Fill {
                shape: Some(shape),
                paint,
            })?;
            extent = Some(bounds);
        }
        if let Some((paint, stroke_style)) = stroke.filter(|(paint, _)| shows(paint))
            && let Some((shape, bounds)) = self.stroke_shape(&commands, &stroke_style, state)?
        {
            let op = Op::Fill {
                shape: Some(shape),
                paint,
            };
            self.emit(op)?;
            extent = union(extent, Some(bounds));
        }
        Ok(extent)
    }

    /// The object bounding box of `node` in its user space, drawn by a `use`
    /// giving it the size `via_use` when that is set: its geometry's, or for
    /// a container the union of its children's mapped by their transforms, a
    /// `switch`'s only that of the one it draws; `None` when it has none.
    /// Each is found once for a viewport and size, whose elements and
    /// segments count as those drawn do, apart from them. The recursion
    /// through containers runs through small frames, each kind's own work in
    /// calls of their own. O(e + s) expected for the e elements and s path
    /// segments it counts.
    fn bbox(
        &mut self,
        node: usize,
        viewport: [f64; 2],
        via_use: Option<UseSize>,
    ) -> Result<Extent, Error> {
        let key = (
            node,
            viewport.map(f64::to_bits),
            via_use
                .unwrap_or_default()
                .map(|side| side.map(f64::to_bits)),
        );
        if let Some(b) = self.bboxes.get(&key) {
            return Ok(*b);
        }
        let b = self.measure(node, viewport, via_use)?;
        self.bboxes.insert(key, b);
        Ok(b)
    }

    /// [`Self::bbox`] of `node`, not yet found. O(as for [`Self::bbox`]).
    fn measure(
        &mut self,
        node: usize,
        viewport: [f64; 2],
        via_use: Option<UseSize>,
    ) -> Result<Extent, Error> {
        match &self.tree.nodes[node].kind {
            Kind::Shape(shape) => shape.bounds(viewport, &mut self.measured),
            Kind::Image(image) => {
                let rect = image.rect(viewport);
                Ok(rect.map(|[x, y, w, h]| [x, y, x + w, y + h]))
            }
            Kind::Group => self.children_bbox(node, viewport, &IDENTITY),
            Kind::Switch(Some(child)) => self.drawn_bbox(*child, viewport, None, &IDENTITY),
            Kind::Svg(own) | Kind::Symbol(own) => {
                let user = State {
                    transform: IDENTITY,
                    viewport,
                    scale: [1.0; 2],
                };
                match viewport_space(own, &user, via_use) {
                    Some((inner, _)) => self.children_bbox(node, inner.viewport, &inner.transform),
                    None => Ok(None),
                }
            }
            Kind::Use(sides) => self.use_bbox(node, sides, viewport),
            _ => Ok(None),
        }
    }

    /// The box of what `use` `node` of sides `sides` references, in the
    /// use's own user space, which its translation by x and y already maps,
    /// as SVG 2 appends it to the use's transform. O(as for [`Self::bbox`]).
    fn use_bbox(
        &mut self,
        node: usize,
        sides: &Sides,
        viewport: [f64; 2],
    ) -> Result<Extent, Error> {
        let Some(target) = self.enter_use(node)? else {
            return Ok(None);
        };
        let [.., width, height] = user_sides(sides, viewport);
        let b = self.drawn_bbox(target, viewport, Some([width, height]), &IDENTITY)?;
        self.leave();
        Ok(b)
    }

    /// The union of the boxes of the children of `node`, each under its
    /// transform and then `m`. O(as for [`Self::bbox`]).
    fn children_bbox(
        &mut self,
        node: usize,
        viewport: [f64; 2],
        m: &Affine,
    ) -> Result<Extent, Error> {
        let mut out = None;
        for child in self.tree.children(node) {
            out = union(out, self.drawn_bbox(child, viewport, None, m)?);
        }
        Ok(out)
    }

    /// The box of `node`, a container's child or what a `use` giving it the
    /// size `via_use` references, under its transform and then `m`; `None`
    /// when it draws nothing. O(p) for its p properties, and as for
    /// [`Self::bbox`].
    fn drawn_bbox(
        &mut self,
        node: usize,
        viewport: [f64; 2],
        via_use: Option<UseSize>,
        m: &Affine,
    ) -> Result<Extent, Error> {
        self.measured.elements(1)?;
        let n = &self.tree.nodes[node];
        // `inherit` takes the display of a parent that draws.
        let hidden = n.style.contains(&Property::display(Some(false)));
        if hidden || !n.kind.draws(via_use.is_some()) {
            return Ok(None);
        }
        if self.depth >= MAX_NESTING {
            return Err(Error::Limit("element nesting"));
        }
        self.depth += 1;
        let b = self.bbox(node, viewport, via_use)?;
        self.depth -= 1;
        Ok(b.map(|b| map_rect(b, &multiply(m, &self.local(node, viewport)))))
    }

    /// Draws `content` with the compositing `style` asks of `node`, drawn
    /// at the size `via_use` when a `use` gives it one: its filters, clip
    /// path, mask, opacity, blend mode, and isolation. The effects are
    /// opened before and closed after the content, each in a call of its own,
    /// so the content, which may nest 256 elements deep, draws from a small
    /// frame. O(the content and the resources it references).
    fn composite(
        &mut self,
        node: usize,
        style: &Style,
        state: &State,
        via_use: Option<UseSize>,
        content: impl FnOnce(&mut Self, &State) -> Result<Extent, Error>,
    ) -> Result<Extent, Error> {
        let effects = match self.effects(node, style, state, via_use)? {
            Effects::Plain => return content(self, state),
            Effects::Hidden => return Ok(None),
            Effects::Apply(effects) => effects,
        };
        let extent = content(self, &effects.state)?;
        self.apply_effects(*effects, extent)
    }

    /// The effects `style` asks of `node` drawn under `state`, at the size
    /// `via_use` when a `use` gives it one, its group's ops begun and its
    /// filters opened when it has some. O(the resources it references).
    fn effects(
        &mut self,
        node: usize,
        style: &Style,
        state: &State,
        via_use: Option<UseSize>,
    ) -> Result<Effects, Error> {
        let container = !matches!(self.tree.nodes[node].kind, Kind::Shape(_) | Kind::Image(_));
        let opacity = crate::paint::fraction(style.opacity);
        let isolate = container && style.isolation;
        if opacity >= 1.0
            && style.mix_blend_mode == Mode::SourceOver
            && !isolate
            && style.clip_path.is_none()
            && style.mask.is_none()
            && style.filter.is_none()
        {
            return Ok(Effects::Plain);
        }
        if opacity <= 0.0 {
            return Ok(Effects::Hidden);
        }
        if self.shapes.is_some() {
            // A shape is listed with its own opacity.
            for (asked, name) in [
                (container && opacity < 1.0, "opacity"),
                (style.mix_blend_mode != Mode::SourceOver, "mix-blend-mode"),
                (style.clip_path.is_some(), "clip-path"),
                (style.mask.is_some(), "mask"),
                (style.filter.is_some(), "filter"),
            ] {
                if asked {
                    self.leave_out(name);
                }
            }
            return Ok(Effects::Plain);
        }
        let needs_bbox =
            style.clip_path.is_some() || style.mask.is_some() || style.filter.is_some();
        // The root's effects apply after its viewBox mapping, in the space
        // of its content.
        let bbox = if !needs_bbox {
            None
        } else if node == 0 {
            self.children_bbox(0, state.viewport, &IDENTITY)?
        } else {
            self.bbox(node, state.viewport, via_use)?
        };
        let clip = match style.clip_path {
            Some(id) => self.clip(id, bbox, state)?,
            None => Clip::None,
        };
        if matches!(clip, Clip::Empty) {
            return Ok(Effects::Hidden);
        }
        let mask = match style.mask {
            Some(id) => match self.mask(id, bbox, state)? {
                Masking::Apply(kind, ops, bounds) => Some((kind, ops, bounds)),
                Masking::None => None,
                Masking::Hidden => return Ok(Effects::Hidden),
            },
            None => None,
        };
        let (filters, inner, place) = match &style.filter {
            Some(ids) => self.placed_filters(ids, bbox, state)?,
            None => (Filters::None, *state, None),
        };
        if matches!(filters, Filters::Hidden) {
            return Ok(Effects::Hidden);
        }
        if self.streaming()
            && matches!(filters, Filters::None)
            && !(matches!(clip, Clip::Ops(_)) && mask.is_some())
        {
            let (clip_shape, stream_clip_bounds, stream_mask) = match (clip, mask) {
                (Clip::Shape(s, b), Some((kind, ops, mb))) => {
                    self.charge(size_of::<Op>() * (ops.len() + 1))?;
                    let b = match (b, mb) {
                        (Some(a), Some(mb)) => intersect(Some(a), mb),
                        _ => None,
                    };
                    (Some(s), Some(b), Some((kind, ops)))
                }
                (Clip::Shape(s, b), None) => (Some(s), Some(b), None),
                (Clip::Ops(ops), None) => {
                    self.charge(size_of::<Op>() * (ops.len() + 1))?;
                    (None, None, Some((MaskKind::Alpha, ops)))
                }
                (Clip::None | Clip::Empty, Some((kind, ops, mb))) => {
                    self.charge(size_of::<Op>() * (ops.len() + 1))?;
                    (None, Some(mb), Some((kind, ops)))
                }
                (Clip::None | Clip::Empty, None) => (None, None, None),
                (Clip::Ops(_), Some(_)) => unreachable!("guarded above"),
            };
            self.charge(size_of::<Op>())?;
            self.stream.as_deref_mut().expect("streaming").push_group(
                opacity,
                style.mix_blend_mode,
                clip_shape,
                stream_mask,
                &mut self.work,
            )?;
            return Ok(Effects::Apply(Box::new(Applied {
                opacity,
                mode: style.mix_blend_mode,
                clip: Clip::None,
                mask: None,
                filtering: None,
                state: inner,
                mark: 0,
                nested: None,
                streamed: true,
                stream_clip_bounds,
            })));
        }
        self.capture_depth += 1;
        let mark = self.ops.len();
        self.emit(Op::Pop)?;
        let nested = if matches!(clip, Clip::Ops(_)) && mask.is_some() {
            self.emit(Op::Pop)?;
            Some(mark + 1)
        } else {
            None
        };
        let filtering = match filters {
            Filters::Apply(filters) => Some(self.open_filters(filters, place)?),
            _ => None,
        };
        Ok(Effects::Apply(Box::new(Applied {
            opacity,
            mode: style.mix_blend_mode,
            clip,
            mask,
            filtering,
            state: inner,
            mark,
            nested,
            streamed: false,
            stream_clip_bounds: None,
        })))
    }

    /// The filters `ids` name, for an element of object bounding box `bbox`
    /// under `state`, the state that what they filter draws under, and the place
    /// of the image it draws into when it takes one. O(as for
    /// [`Self::filters`], at most five times).
    fn placed_filters(
        &mut self,
        ids: &[Id],
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<(Filters, State, Option<Place>), Error> {
        let m = state.transform;
        if m[1] == 0.0 && m[2] == 0.0 && m[0] != 0.0 && m[3] != 0.0 {
            return Ok((self.filters(ids, bbox, state)?, *state, None));
        }
        // A filter works along the axes of user space. Where these do not lie
        // along the device's, under a rotation or skew, the content draws into
        // an image whose pixels lie along them, `scale` as many for a unit as
        // the unit is long on the device, and that image then draws where the
        // element stands: nowhere, where a unit has no length.
        let (drawn, bytes) = (self.drawn, self.bytes);
        let [px, py] = state.picture_lengths(&m);
        for scale in SCALES {
            let (sx, sy) = (m[0].hypot(m[1]) * scale, m[2].hypot(m[3]) * scale);
            let inner = State {
                transform: [sx, 0.0, 0.0, sy, 0.0, 0.0],
                scale: [sx / px, sy / py],
                ..*state
            };
            let filters = self.filters(ids, bbox, &inner)?;
            let region = match &filters {
                Filters::Apply(filters) => filters[filters.len() - 1].region,
                _ => return Ok((filters, *state, None)),
            };
            // From the image's pixels to the device's: the transform without the
            // lengths of its units, which the image's pixels already have.
            let placed = [m[0] / sx, m[1] / sx, m[2] / sy, m[3] / sy, m[4], m[5]];
            // The pixels whose place the ops' own pixels show.
            let shown = match (self.area, paint::invert(&placed)) {
                (None, _) => region,
                (Some(area), Some(inverse)) => sampled(map_rect(area, &inverse), region),
                (Some(_), None) => break,
            };
            let [left, top, right, bottom] = shown.map(f64::from);
            if !(right > left && bottom > top) {
                break;
            }
            // How much of it shows is not known before a glyph's pixels are.
            if self.area.is_none() {
                self.largest = self.most;
            } else if !self.fits(scale, right - left, bottom - top) {
                (self.drawn, self.bytes) = (drawn, bytes);
                continue;
            }
            let place = Place {
                placed,
                region,
                shown,
            };
            return Ok((filters, inner, Some(place)));
        }
        Ok((Filters::Hidden, *state, None))
    }

    /// Opens `filters` around content, the last outermost, in an image at
    /// `place` when that is set. O(f) for f filters.
    fn open_filters(
        &mut self,
        filters: Vec<Arc<paint::Filter>>,
        place: Option<Place>,
    ) -> Result<Filtering, Error> {
        let image = place.map(|place| {
            self.cut |= place.shown != place.region;
            FilteredImage {
                ops: std::mem::take(&mut self.ops),
                outer: self.narrow(Some(place.shown.map(f64::from)), false),
                place,
            }
        });
        let mut area = self.area;
        for filter in filters.iter().rev() {
            let source = match area {
                Some(area) => filter.source(area.map(|v| v as i32)),
                None => filter.region,
            };
            area = Some(source.map(f64::from));
            self.emit(Op::Push(Group {
                opacity: 1.0,
                mode: Mode::SourceOver,
                clip: None,
                filter: Some(filter.clone()),
            }))?;
        }
        Ok(Filtering {
            filters,
            outer: self.narrow(area, self.parted),
            image,
        })
    }

    /// Closes the filters of `filtering` around content painting `extent`,
    /// for the extent of the last one's result.
    /// O(the filters' primitives and inputs, and as for the image).
    fn close_filters(&mut self, filtering: Filtering, mut extent: Extent) -> Result<Extent, Error> {
        let cut = self.widen(filtering.outer);
        self.cut |= cut;
        for filter in &filtering.filters {
            self.emit(Op::Pop)?;
            let [x0, y0, x1, y1] = extent.unwrap_or_default();
            let source = [x0.floor(), y0.floor(), x1.ceil(), y1.ceil()].map(|v| v as i32);
            let result = filter.painted(source);
            extent =
                (result[2] > result[0] && result[3] > result[1]).then_some(result.map(f64::from));
        }
        match filtering.image {
            Some(image) => self.close_image(image, extent),
            None => Ok(extent),
        }
    }

    /// Fills the place of `image` with it, drawn by the ops since it began, which
    /// paint `extent`. O(1).
    fn close_image(&mut self, image: FilteredImage, extent: Extent) -> Result<Extent, Error> {
        self.widen(image.outer);
        let ops = std::mem::replace(&mut self.ops, image.ops);
        let Place {
            placed,
            region,
            shown,
        } = image.place;
        // Its pixels, whose sides lie alike whatever part of them shows.
        let whole = extent.map_or([0; 4], |painted| sampled(painted, region));
        let [left, top, right, bottom] = shown;
        let [x0, x1] = [whole[0], whole[2]].map(|x| x.clamp(left, right));
        let [y0, y1] = [whole[1], whole[3]].map(|y| y.clamp(top, bottom));
        if x1 <= x0 || y1 <= y0 {
            return Ok(None);
        }
        let area = Raster {
            x: x0,
            y: y0,
            width: (i64::from(x1) - i64::from(x0)) as u32,
            height: (i64::from(y1) - i64::from(y0)) as u32,
        };
        let parts = vec![(area, [0; 2])];
        let corner = [1.0, 0.0, 0.0, 1.0, f64::from(x0), f64::from(y0)];
        let (shape, extent) = self.rectangle(whole.map(f64::from), &placed)?;
        self.emit(Op::Fill {
            shape: Some(shape),
            paint: paint::Paint::Image(paint::ImagePaint {
                image: Arc::new(Image::drawn(
                    area.width,
                    area.height,
                    vec![Drawing { ops, parts }],
                )),
                transform: multiply(&placed, &corner),
                extend: paint::Extend::Pad,
            }),
        })?;
        Ok(extent)
    }

    /// Begins content that draws into the pixels `area`, and into more if
    /// `parted` ([`Self::parted`]), until [`Self::widen`]. O(1).
    pub fn narrow(&mut self, area: Option<[f64; 4]>, parted: bool) -> Outer {
        Outer {
            area: std::mem::replace(&mut self.area, area),
            cut: std::mem::take(&mut self.cut),
            parted: std::mem::replace(&mut self.parted, parted),
        }
    }

    /// Ends content begun inside `outer`, and gives whether its ops draw no
    /// other pixels than its area's ([`Self::cut`]). O(1).
    pub fn widen(&mut self, outer: Outer) -> bool {
        self.area = outer.area;
        self.parted = outer.parted;
        std::mem::replace(&mut self.cut, outer.cut)
    }

    /// Closes the filters and the group `effects` opened around content
    /// painting `extent`: the group's clip, mask, opacity, and blend mode, or
    /// nothing when the content paints nothing. O(as for the filters, and the
    /// clip's and the mask's ops).
    fn apply_effects(&mut self, effects: Applied, extent: Extent) -> Result<Extent, Error> {
        let Applied {
            opacity,
            mode,
            clip,
            mask,
            filtering,
            mark,
            nested,
            streamed,
            stream_clip_bounds,
            ..
        } = effects;
        if streamed {
            if extent.is_some() {
                self.charge(size_of::<Op>())?;
            }
            self.stream
                .as_deref_mut()
                .expect("streaming")
                .pop_group(extent, &mut self.work)?;
            let extent = match stream_clip_bounds {
                Some(Some(b)) => intersect(extent, b),
                Some(None) => None,
                None => extent,
            };
            return Ok(extent);
        }
        let result =
            self.apply_buffered_effects(opacity, mode, clip, mask, filtering, mark, nested, extent);
        self.capture_depth -= 1;
        let extent = result?;
        self.flush_stream()?;
        Ok(extent)
    }

    /// Closes a buffered group's filters, clip, mask, opacity, and blend mode.
    /// O(as for [`Self::apply_effects`]).
    #[allow(clippy::too_many_arguments)]
    fn apply_buffered_effects(
        &mut self,
        opacity: f32,
        mode: Mode,
        clip: Clip,
        mask: Option<(MaskKind, Vec<Op>, Extent)>,
        filtering: Option<Filtering>,
        mark: usize,
        nested: Option<usize>,
        extent: Extent,
    ) -> Result<Extent, Error> {
        let mut extent = match filtering {
            Some(filtering) => self.close_filters(filtering, extent)?,
            None => extent,
        };
        let Some(painted) = extent else {
            self.ops.truncate(mark);
            return Ok(None);
        };
        // A fill alone takes the opacity itself.
        if mode == Mode::SourceOver
            && matches!(clip, Clip::None)
            && mask.is_none()
            && let [_, Op::Fill { paint, .. }] = &mut self.ops[mark..]
            && paint.fade(opacity)
        {
            self.ops.remove(mark);
            return Ok(extent);
        }
        let bounds_clip = |compiler: &mut Self, painted: [f64; 4]| {
            let r = [
                painted[0].floor(),
                painted[1].floor(),
                painted[2].ceil(),
                painted[3].ceil(),
            ];
            Ok::<_, Error>(compiler.rectangle(r, &IDENTITY)?.0)
        };
        let mut group_clip = None;
        match clip {
            Clip::Shape(shape, bounds) => {
                extent = match bounds {
                    Some(b) => intersect(extent, b),
                    None => None,
                };
                group_clip = Some(shape);
            }
            Clip::Ops(ops) => {
                self.charge(size_of::<Op>() * (ops.len() + 1))?;
                self.ops.push(Op::Mask(MaskKind::Alpha));
                self.ops.extend(ops);
                if let Some(inner_mark) = nested {
                    self.emit(Op::Pop)?;
                    self.ops[inner_mark] = Op::Push(Group {
                        opacity: 1.0,
                        mode: Mode::SourceOver,
                        clip: Some(bounds_clip(self, painted)?),
                        filter: None,
                    });
                }
            }
            Clip::None | Clip::Empty => {}
        }
        if let Some((kind, ops, bounds)) = mask {
            self.charge(size_of::<Op>() * (ops.len() + 1))?;
            self.ops.push(Op::Mask(kind));
            self.ops.extend(ops);
            extent = match bounds {
                Some(b) => intersect(extent, b),
                None => None,
            };
        }
        self.emit(Op::Pop)?;
        let clip = match group_clip {
            Some(clip) => clip,
            None => bounds_clip(self, painted)?,
        };
        self.ops[mark] = Op::Push(Group {
            opacity,
            mode,
            clip: Some(clip),
            filter: None,
        });
        Ok(extent)
    }

    /// Compiles `body` into ops of its own, leaving the current ops as
    /// they were. O(as for `body`).
    pub fn separately<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<(Vec<Op>, T), Error> {
        self.capture_depth += 1;
        let saved = std::mem::take(&mut self.ops);
        let result = body(self);
        let ops = std::mem::replace(&mut self.ops, saved);
        self.capture_depth -= 1;
        result.map(|value| (ops, value))
    }

    /// The clip path `id` for an element of object bounding box `bbox`.
    /// O(its children and nested clip paths).
    fn clip(&mut self, id: Id, bbox: Option<[f64; 4]>, state: &State) -> Result<Clip, Error> {
        let target = self.tree.target(id);
        let Some((target, &Kind::ClipPath(in_box))) =
            target.map(|target| (target, &self.tree.nodes[target].kind))
        else {
            return Ok(Clip::None);
        };
        // A reference on a cycle is invalid, and clips nothing.
        if !self.enter(target)? {
            return Ok(Clip::None);
        }
        let result = self.clip_inner(target, in_box, bbox, state);
        self.leave();
        result
    }

    /// The clip path `target`, its content in units of `bbox` when `in_box`
    /// is set, entered: its children's union, each clipped by its own clip
    /// path, and by the referenced shape's when a `use`, within its own clip
    /// path. O(c + s) for c children and s segments, plus the nested clip
    /// paths.
    fn clip_inner(
        &mut self,
        target: usize,
        in_box: bool,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Clip, Error> {
        let tree = self.tree;
        let clip_style = self.tree_style(target);
        let mut m = multiply(&state.transform, &tree.nodes[target].transform);
        if in_box {
            match bbox_units(bbox) {
                Some(b) => m = multiply(&m, &b),
                None => return Ok(Clip::Empty),
            }
        }
        let outer = match clip_style.clip_path {
            Some(id) => self.clip(id, bbox, state)?,
            None => Clip::None,
        };
        if matches!(outer, Clip::Empty) {
            return Ok(Clip::Empty);
        }
        let mut pieces: Vec<(Shape, Extent, Vec<Clip>)> = Vec::new();
        'children: for child in tree.children(target) {
            self.count_elements(1)?;
            let c = &tree.nodes[child];
            let child_style = clip_style.child(&c.style, self.context);
            if !child_style.display || !child_style.visible {
                continue;
            }
            // The shape element, its style, and the clip path and user space
            // of the element that holds it: the clip path's own space, or the
            // `use`'s, which must reference a shape directly.
            let (shape_node, shape_style, use_clip, space) = match c.kind {
                Kind::Shape(_) => (c, child_style, None, m),
                Kind::Use(_) => {
                    let Some(target) = tree.referenced(child) else {
                        continue;
                    };
                    let target = &tree.nodes[target];
                    let target_style = child_style.child(&target.style, self.context);
                    if !target_style.display || !target_style.visible {
                        continue;
                    }
                    let own = self.local(child, state.viewport);
                    (
                        target,
                        target_style,
                        child_style.clip_path,
                        multiply(&m, &own),
                    )
                }
                _ => continue,
            };
            let Kind::Shape(shape) = &shape_node.kind else {
                continue;
            };
            let own = shape_node.transform;
            let shape_m = multiply(&space, &own);
            let commands = shape.geometry(state.viewport, &shape_m, &mut self.drawn)?;
            if commands.is_empty() {
                continue;
            }
            let Some((shape, bounds)) =
                self.fill_shape(&commands, &shape_m, shape_style.clip_rule)?
            else {
                continue;
            };
            // The clip paths on the shape and on the `use` clip it before
            // the union, each in its element's user space.
            let mut clips = Vec::new();
            let on_shape = (shape_style.clip_path, shape_m, IDENTITY);
            let on_use = (use_clip, space, own);
            for (id, transform, to_user) in [on_shape, on_use] {
                let Some(id) = id else { continue };
                let user_state = State {
                    transform,
                    ..*state
                };
                let user_bbox = path::bounds(&commands, |p| apply(&to_user, p));
                match self.clip(id, user_bbox, &user_state)? {
                    Clip::None => {}
                    Clip::Empty => continue 'children,
                    clip => clips.push(clip),
                }
            }
            pieces.push((shape, Some(bounds), clips));
        }
        if pieces.is_empty() {
            return Ok(Clip::Empty);
        }
        if pieces.len() == 1 && matches!(outer, Clip::None) && pieces[0].2.is_empty() {
            let (shape, bounds, _) = pieces.pop().expect("one piece");
            return Ok(Clip::Shape(shape, bounds));
        }
        let black = paint::Paint::Solid([0.0, 0.0, 0.0, 1.0]);
        let mut ops = Vec::new();
        let wrap = |ops: &mut Vec<Op>, clip: Clip, body: Vec<Op>| match clip {
            Clip::None | Clip::Empty => ops.extend(body),
            Clip::Shape(shape, _) => {
                ops.push(Op::Push(Group {
                    opacity: 1.0,
                    mode: Mode::SourceOver,
                    clip: Some(shape),
                    filter: None,
                }));
                ops.extend(body);
                ops.push(Op::Pop);
            }
            Clip::Ops(mask) => {
                ops.push(Op::Push(Group::new(Mode::SourceOver)));
                ops.extend(body);
                ops.push(Op::Mask(MaskKind::Alpha));
                ops.extend(mask);
                ops.push(Op::Pop);
            }
        };
        let mut body = Vec::new();
        for (shape, _, clips) in pieces {
            let mut piece = vec![Op::Fill {
                shape: Some(shape),
                paint: black.clone(),
            }];
            for clip in clips {
                let content = std::mem::take(&mut piece);
                wrap(&mut piece, clip, content);
            }
            body.append(&mut piece);
        }
        wrap(&mut ops, outer, body);
        self.charge(size_of::<Op>() * ops.len())?;
        Ok(Clip::Ops(ops))
    }

    /// The mask `id` for an element of object bounding box `bbox`.
    /// O(its content).
    fn mask(&mut self, id: Id, bbox: Option<[f64; 4]>, state: &State) -> Result<Masking, Error> {
        let tree = self.tree;
        let target = tree.target(id);
        let Some((target, Kind::Mask(mask))) = target.map(|t| (t, &tree.nodes[t].kind)) else {
            return Ok(Masking::Hidden);
        };
        // A reference on a cycle is dropped.
        if !self.enter(target)? {
            return Ok(Masking::None);
        }
        let result = self.mask_inner(target, mask, bbox, state);
        self.leave();
        result
    }

    /// The mask `target`, entered: `mask`, its region, its content, and its
    /// own mask. O(the content drawn).
    fn mask_inner(
        &mut self,
        target: usize,
        mask: &Region,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Masking, Error> {
        let mask_style = self.tree_style(target);
        let units = bbox_units(bbox);
        if (mask.in_box || mask.content_in_box) && units.is_none() {
            return Ok(Masking::Hidden);
        }
        let units_of = |in_box: bool| units.filter(|_| in_box);
        let rect = region(mask.sides, units_of(mask.in_box), state.viewport);
        if !(rect[2] > 0.0 && rect[3] > 0.0) {
            return Ok(Masking::Hidden);
        }
        let mut content = *state;
        if let Some(b) = units_of(mask.content_in_box) {
            content.transform = multiply(&state.transform, &b);
        }
        let (clip, bounds) = self.rectangle(
            [rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]],
            &state.transform,
        )?;
        let nested = match mask_style.mask {
            Some(id) => match self.mask(id, bbox, state)? {
                Masking::Apply(kind, ops, _) => Some((kind, ops)),
                Masking::None => None,
                Masking::Hidden => return Ok(Masking::Hidden),
            },
            None => None,
        };
        let (ops, _) = self.separately(|c| {
            c.emit(Op::Push(Group {
                opacity: 1.0,
                mode: Mode::SourceOver,
                clip: Some(clip),
                filter: None,
            }))?;
            let extent = c.children(target, &mask_style, &content)?;
            if let Some((kind, ops)) = nested {
                c.charge(size_of::<Op>() * (ops.len() + 1))?;
                c.ops.push(Op::Mask(kind));
                c.ops.extend(ops);
            }
            c.emit(Op::Pop)?;
            Ok(extent)
        })?;
        Ok(Masking::Apply(mask_style.mask_type, ops, bounds))
    }
}

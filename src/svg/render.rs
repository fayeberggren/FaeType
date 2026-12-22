//! Compiling a document to paint ops: the walk over the rendering tree
//! (SVG 2, "Rendering Model"), geometry, strokes, and the compositing of
//! group opacity, blending, clip paths, masks, and filters.
//!
//! Each element computes its style from its parent in the rendering tree,
//! so `use` content inherits from the `use`; clip paths, masks, patterns,
//! gradients, and filters inherit from their own ancestors. A shape fills
//! and then strokes its geometry; its stroke is expanded by the stroker in
//! user space, or in device space for `vector-effect:
//! non-scaling-stroke`. An evenodd fill is drawn supersampled, a nonzero
//! one as the overlap test decides, and a stroke always.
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
//! Under a rotation, skew, or flip, an element's filters run in a space
//! that only scales, into an image that then draws under the rest of the
//! transform. A filter region too large to run whole
//! ([`paint::Filter::frame`]) has an image of the part of it the drawn
//! pixels show.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

use super::style::{Context, Style};
use super::tree::{Attr, Kind, Node, Tree};
use super::units::{self, Axis, Length};
use super::{Error, MAX_COMPILED, MAX_NESTING, MAX_REFERENCES, SvgDocument, path};
use crate::flatten::{self, Polygons};
use crate::outline::Command;
use crate::overlap::Sweep;
use crate::paint::filter::runs_whole;
use crate::paint::{
    self, Affine, Group, IDENTITY, Image, MaskKind, Mode, Op, Shape, apply, multiply,
};
use crate::raster::{FillRule, Raster, UNIT};
use crate::stroke::{self, StrokeStyle};

/// What a unit of a stroke's work ([`stroke::stroke_polygons`]) counts against
/// the picture's [`paint::max_work`], measured in retired instructions. A
/// pixel operation retires 44 to 55 (a solid fill, a group's composite)
/// and up to 229 (a gradient's fill) beyond the picture's own 177 a pixel,
/// which its surface's one operation a pixel counts. A unit of a stroke,
/// its outline's points written as polygons here, retires 88 (one-point
/// subpaths refused past the dash-step limit) to 634 (dashing curves at
/// about one dash end a measured span, the heaviest over lines, curves,
/// dashes, joins, caps, folds, and strokes past a limit), so the charge of
/// 16 × 44 covers each measured unit 1,1 to 8 times.
const STROKE_UNIT: u64 = 16;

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
    /// The fills of its strokes, wherever they draw, when [`compile`]
    /// keeps them; else empty.
    pub strokes: Vec<Op>,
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
}

/// The `width` and `height`, in user units, a `use` gives the `svg` or
/// `symbol` it draws, each `None` when it leaves the target its own.
type UseSize = [Option<f64>; 2];

/// What an object bounding box depends on: the element, and the bits of
/// its viewport's size and of the size a `use` gives it.
type BoxKey = (usize, [u64; 2], [Option<u64>; 2]);

/// A compilation in progress.
pub(super) struct Compiler<'a> {
    pub tree: &'a Tree,
    pub context: &'a Context,
    pub ops: Vec<Op>,
    /// Bytes of ops, outlines, stops, and filters so far, against
    /// [`MAX_COMPILED`].
    bytes: usize,
    elements: u64,
    segments: u64,
    limits: super::Limits,
    /// The referenced elements being drawn, innermost last.
    pub refs: Vec<usize>,
    depth: usize,
    /// The images decoded so far, by element.
    pub images: HashMap<usize, Option<Arc<Image>>>,
    /// The RGBA8 bytes of the images tried so far, as their headers declare
    /// them, and of the filtered regions and pattern tiles drawn into images
    /// of their own, but those only ops already drawn and gone held: both
    /// against [`paint::MEMORY`].
    decoded_bytes: u64,
    pub drawn_bytes: u64,
    /// The work against [`paint::max_work`] of `size` spent so far: the
    /// points flattening samples, the overlap tests' work, the strokes' at
    /// [`STROKE_UNIT`] a unit, and the pixel operations of pattern tiles
    /// and filtered images drawn beforehand.
    pub work: u64,
    /// The reading and decoding work of the images tried so far
    /// ([`crate::image::read_work`], [`crate::image::decode_work`]).
    pub decoding: u64,
    /// The pixels the content compiled now draws into: the picture's, its
    /// pattern image's, or those a filter around it reads; `None` for a
    /// glyph's picture, whose pixels its content decides.
    pub area: Option<[f64; 4]>,
    /// Whether an image the ops compiled now draw holds only what `area`
    /// shows of it, so that they draw no other pixels.
    pub cut: bool,
    /// The size the picture draws at, whose fill-work and picture limits
    /// its pattern tiles and filtered images take too
    /// ([`paint::max_fill_work`], [`paint::max_work`]).
    pub size: f32,
    /// Object bounding boxes found so far.
    bboxes: HashMap<BoxKey, Option<[f64; 4]>>,
    /// The elements whose bounding box is being computed.
    measuring: Vec<usize>,
    /// The fills of the strokes compiled so far, when kept.
    strokes: Option<Vec<Op>>,
    /// The fills' overlap test.
    sweep: Sweep,
}

/// What a compilation spent, also when it failed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spent {
    /// Its work against [`paint::max_work`] of its size
    /// ([`Compiler::work`]).
    pub work: u64,
    /// Its images' reading and decoding work ([`Compiler::decoding`]).
    pub decoding: u64,
}

/// Compiles `document` from `root` under `transform`, for a picture drawn
/// at `size` ([`paint::execute`]), keeping a copy of its strokes' fills
/// when `strokes` is set; and what it spent, also when it fails.
/// O(e + s + c) for e elements and s path segments drawn and c compiled
/// bytes.
pub(super) fn compile(
    document: &SvgDocument,
    context: &Context,
    root: Root,
    transform: &Affine,
    size: f32,
    strokes: bool,
) -> (Result<Compiled, Error>, Spent) {
    let tree = &document.tree;
    let area = match root {
        Root::Document(area) => {
            let (x, y) = (f64::from(area.x), f64::from(area.y));
            let (width, height) = (f64::from(area.width), f64::from(area.height));
            Some([x, y, x + width, y + height])
        }
        Root::Element(..) => None,
    };
    let mut compiler = Compiler {
        tree,
        context,
        ops: Vec::new(),
        bytes: 0,
        elements: 0,
        segments: 0,
        limits: document.limits,
        refs: Vec::new(),
        depth: 0,
        images: HashMap::new(),
        decoded_bytes: 0,
        drawn_bytes: 0,
        work: 0,
        decoding: 0,
        area,
        cut: false,
        size,
        bboxes: HashMap::new(),
        measuring: Vec::new(),
        strokes: strokes.then(Vec::new),
        sweep: Sweep::default(),
    };
    let initial = Style::initial(context);
    let node = &tree.nodes[0];
    let style = initial.child(&node.style, false, context);
    if !transform.iter().all(|v| v.is_finite()) {
        let empty = Compiled {
            ops: Vec::new(),
            extent: None,
            strokes: Vec::new(),
        };
        return (Ok(empty), Spent::default());
    }
    let extent = match root {
        Root::Document(_) => {
            let size = document.size();
            compiler.root(&style, transform, size, |c, style, state| {
                c.composite(0, style, state, None, |c, state| {
                    c.children(0, style, state)
                })
            })
        }
        // The root as the glyph's element draws as itself, unclipped.
        Root::Element(0, em) => compiler.root(&style, transform, [em, em], |c, style, state| {
            c.composite(0, style, state, None, |c, state| {
                c.children(0, style, state)
            })
        }),
        // Any other draws as a `use` of it would: an `svg` or `symbol` as a
        // viewport of its own size. No `use` draws it, so it enters no
        // reference, and a `use` that is the element enters itself.
        Root::Element(target, em) => {
            compiler.root(&style, transform, [em, em], |c, style, state| {
                let via = matches!(c.tree.nodes[target].kind, Kind::Svg | Kind::Symbol)
                    .then_some([None, None]);
                c.element(target, style, state, via)
            })
        }
    };
    let compiled = extent.map(|extent| Compiled {
        ops: compiler.ops,
        extent,
        strokes: compiler.strokes.unwrap_or_default(),
    });
    let spent = Spent {
        work: compiler.work,
        decoding: compiler.decoding,
    };
    (compiled, spent)
}

/// The counts of elements and path segments drawing `start` takes once
/// `use` references expand, checked against the document's limits; a
/// `use` on a cycle counts nothing. O(n + r) expected for the n elements
/// and r references reachable from `start`, each counted once.
pub(super) fn check_instances(document: &SvgDocument, start: usize) -> Result<(), Error> {
    const NEW: u8 = 0;
    const BUSY: u8 = 1;
    const DONE: u8 = 2;
    let tree = &document.tree;
    // Marks and costs of the elements reached, absent ones new.
    let mut cost: HashMap<usize, (u64, u64)> = HashMap::new();
    let mut mark: HashMap<usize, u8> = HashMap::new();
    let dependencies = |node: usize| -> Vec<usize> {
        let n = &tree.nodes[node];
        match n.kind {
            Kind::Svg | Kind::G | Kind::A | Kind::Switch | Kind::Symbol => n.children.clone(),
            Kind::Use => n
                .attribute(Attr::Href)
                .and_then(super::style::href)
                .and_then(|id| tree.by_id(id))
                .into_iter()
                .collect(),
            _ => Vec::new(),
        }
    };
    let own_segments = |n: &Node| u64::from(n.segments);
    let mut stack = vec![(start, false)];
    while let Some((node, expanded)) = stack.pop() {
        let state = |mark: &HashMap<usize, u8>, n: usize| mark.get(&n).copied().unwrap_or(NEW);
        if !expanded {
            if state(&mark, node) != NEW {
                continue;
            }
            mark.insert(node, BUSY);
            stack.push((node, true));
            for d in dependencies(node) {
                if state(&mark, d) == NEW {
                    stack.push((d, false));
                }
            }
        } else {
            let mut total = (1u64, own_segments(&tree.nodes[node]));
            for d in dependencies(node) {
                if state(&mark, d) == DONE {
                    let (e, s) = cost[&d];
                    total.0 = total.0.saturating_add(e);
                    total.1 = total.1.saturating_add(s);
                }
            }
            cost.insert(node, total);
            mark.insert(node, DONE);
        }
    }
    let (elements, segments) = cost[&start];
    if elements > document.limits.instances {
        return Err(Error::Limit("elements drawn"));
    }
    if segments > document.limits.segments {
        return Err(Error::Limit("path segments drawn"));
    }
    Ok(())
}

/// The kinds whose `transform` attribute applies.
fn transformable(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::G | Kind::A | Kind::Switch | Kind::Use | Kind::Image | Kind::Svg
    ) || kind.is_shape()
}

/// Whether an element of `kind` establishes a viewport, so its initial
/// `overflow` is hidden.
fn hides_overflow(kind: Kind) -> bool {
    matches!(kind, Kind::Svg | Kind::Symbol | Kind::Image | Kind::Pattern)
}

/// The `transform` attribute of `node`, the identity when absent or
/// malformed. O(l).
pub(super) fn own_transform(node: &Node, attr: Attr) -> Affine {
    node.attribute(attr)
        .and_then(units::transform)
        .unwrap_or(IDENTITY)
}

/// A length attribute, `None` when absent or malformed. O(l).
pub(super) fn length(node: &Node, attr: Attr) -> Option<Length> {
    node.attribute(attr).and_then(units::length)
}

/// A rectangle as a shape: its corners under `m`. O(1).
pub(super) fn rectangle(rect: [f64; 4], m: &Affine) -> (Shape, Extent) {
    let [x0, y0, x1, y1] = rect;
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(|p| apply(m, p));
    let mut polygons = Polygons::default();
    flatten::polygon(corners, &mut polygons);
    let extent = polygons.bounds().and_then(|b| device_extent(&b));
    let shape = Shape {
        polygons,
        rule: FillRule::NonZero,
        supersample: false,
    };
    (shape, extent)
}

/// Raster-unit bounds in device pixels. O(1).
fn device_extent(b: &[i32; 4]) -> Extent {
    let unit = f64::from(UNIT);
    let r = b.map(|v| f64::from(v) / unit);
    (r[2] > r[0] && r[3] > r[1]).then_some(r)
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
    filters: Vec<Arc<paint::Filter>>,
    /// Under a rotation, skew, or flip with filters: the scaled space they
    /// run in, its scale, and the device transform.
    scaled: Option<(State, [f64; 2], Affine)>,
    /// The op that becomes the group's push.
    mark: usize,
    /// The op that becomes the push of the group the clip's mask applies
    /// to, under the mask, when the element has both.
    nested: Option<usize>,
}

/// A viewport's clip, opened around its children.
struct ViewportClip {
    shape: Shape,
    /// The device pixels it covers.
    bounds: [f64; 4],
    /// The op that becomes its group's push.
    mark: usize,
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
    /// Charges `bytes` against [`MAX_COMPILED`].
    pub fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        self.bytes += bytes;
        if self.bytes > MAX_COMPILED {
            Err(Error::Limit("compiled size"))
        } else {
            Ok(())
        }
    }

    /// Charges `work` against [`paint::max_work`] of the size, shared
    /// with the picture's own drawing.
    pub(super) fn spend(&mut self, work: u64) -> Result<(), Error> {
        self.work = self.work.saturating_add(work);
        if self.work > paint::max_work(self.size) {
            Err(Error::Paint(paint::Error::Work))
        } else {
            Ok(())
        }
    }

    /// The bytes of the images alive, or [`paint::Error::Memory`] past
    /// [`paint::MEMORY`]. O(1).
    fn images_alive(&self) -> Result<u64, Error> {
        let bytes = self.decoded_bytes.saturating_add(self.drawn_bytes);
        if bytes > paint::MEMORY {
            Err(Error::Paint(paint::Error::Memory))
        } else {
            Ok(bytes)
        }
    }

    /// Counts `bytes` more of images decoded. O(1).
    pub fn hold(&mut self, bytes: u64) -> Result<(), Error> {
        self.decoded_bytes = self.decoded_bytes.saturating_add(bytes);
        self.images_alive().map(|_| ())
    }

    /// A clear image to draw into, counted until its ops are gone. O(1) for
    /// its zeroed memory.
    pub fn blank(&mut self, width: u32, height: u32) -> Result<Image, Error> {
        let bytes = (u64::from(width) * u64::from(height)).saturating_mul(4);
        self.drawn_bytes = self.drawn_bytes.saturating_add(bytes);
        self.images_alive()?;
        let image = Image::new(width, height, vec![0; bytes as usize]);
        image.ok_or(Error::Paint(paint::Error::Size))
    }

    /// Draws `ops` over `area` into `rows`, the bytes of its rows in an image
    /// alive ([`paint::execute_image`]). O(ops × covered pixels).
    pub fn draw_ahead<'p>(
        &mut self,
        ops: &[Op],
        area: Raster,
        rows: impl Iterator<Item = &'p mut [u8]>,
    ) -> Result<(), Error> {
        let (size, images) = (self.size, self.images_alive()?);
        let work = &mut self.work;
        Ok(paint::execute_image(ops, area, size, images, work, rows)?)
    }

    pub fn emit(&mut self, op: Op) -> Result<(), Error> {
        self.charge(size_of::<Op>())?;
        self.ops.push(op);
        Ok(())
    }

    /// Counts one more element drawn.
    pub fn count_element(&mut self) -> Result<(), Error> {
        self.elements += 1;
        if self.elements > self.limits.instances {
            return Err(Error::Limit("elements drawn"));
        }
        Ok(())
    }

    /// Counts `n` more path segments drawn.
    fn count_segments(&mut self, n: usize) -> Result<(), Error> {
        self.segments += n as u64;
        if self.segments > self.limits.segments {
            return Err(Error::Limit("path segments drawn"));
        }
        Ok(())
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
    /// referenced resources take it. O(d × p) for d ancestors and p
    /// properties.
    pub fn tree_style(&self, node: usize) -> Style {
        let mut chain = vec![node];
        let mut at = node;
        while let Some(parent) = self.tree.nodes[at].parent {
            chain.push(parent);
            at = parent;
        }
        let mut style = Style::initial(self.context);
        for &n in chain.iter().rev() {
            let n = &self.tree.nodes[n];
            style = style.child(
                &n.style,
                hides_overflow(n.kind) && n.parent.is_some(),
                self.context,
            );
        }
        style
    }

    /// Draws the root `svg`: its viewport `size`, its `viewBox`, and its
    /// `transform`, then `body` in it. O(as for `body`).
    fn root(
        &mut self,
        style: &Style,
        transform: &Affine,
        size: [f64; 2],
        body: impl FnOnce(&mut Self, &Style, &State) -> Result<Extent, Error>,
    ) -> Result<Extent, Error> {
        let node = &self.tree.nodes[0];
        let viewport = [0.0, 0.0, size[0], size[1]];
        let ratio = node
            .attribute(Attr::PreserveAspectRatio)
            .and_then(units::aspect_ratio)
            .unwrap_or_default();
        let (fit, inner) = match node.attribute(Attr::ViewBox).and_then(units::view_box) {
            Some(b) => match units::fit(b, ratio, viewport) {
                Some(m) => (m, [b[2], b[3]]),
                None => return Ok(None),
            },
            None => (IDENTITY, size),
        };
        // The outermost `svg` has a CSS box, whose `transform-origin` is
        // its centre (CSS Transforms 1).
        let (cx, cy) = (size[0] / 2.0, size[1] / 2.0);
        let own = multiply(
            &multiply(
                &[1.0, 0.0, 0.0, 1.0, cx, cy],
                &own_transform(node, Attr::Transform),
            ),
            &[1.0, 0.0, 0.0, 1.0, -cx, -cy],
        );
        let m = multiply(&multiply(transform, &own), &fit);
        if !style.display {
            return Ok(None);
        }
        let state = State {
            transform: m,
            viewport: inner,
        };
        body(self, style, &state)
    }

    /// Draws the children of `node` in order. O(as for each child).
    pub fn children(&mut self, node: usize, style: &Style, state: &State) -> Result<Extent, Error> {
        let mut extent = None;
        let tree = self.tree;
        for &child in &tree.nodes[node].children {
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
        let n = &self.tree.nodes[node];
        let kind = n.kind;
        let drawable = matches!(
            kind,
            Kind::Svg | Kind::G | Kind::A | Kind::Switch | Kind::Use | Kind::Image
        ) || kind.is_shape()
            || (kind == Kind::Symbol && via_use.is_some());
        if !drawable {
            return Ok(None);
        }
        self.count_element()?;
        if self.depth >= MAX_NESTING {
            return Err(Error::Limit("element nesting"));
        }
        let style = parent.child(&n.style, hides_overflow(kind), self.context);
        if !style.display {
            return Ok(None);
        }
        let mut local = if transformable(kind) {
            own_transform(n, Attr::Transform)
        } else {
            IDENTITY
        };
        if kind == Kind::Use {
            let x = length(n, Attr::X).map_or(0.0, |l| l.resolve(Axis::X, state.viewport));
            let y = length(n, Attr::Y).map_or(0.0, |l| l.resolve(Axis::Y, state.viewport));
            local = multiply(&local, &[1.0, 0.0, 0.0, 1.0, x, y]);
        }
        let inner = State {
            transform: multiply(&state.transform, &local),
            viewport: state.viewport,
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
        let n = &self.tree.nodes[node];
        match n.kind {
            Kind::G | Kind::A => self.children(node, style, state),
            Kind::Switch => match self.chosen(node) {
                Some(child) => self.element(child, style, state, None),
                None => Ok(None),
            },
            Kind::Svg | Kind::Symbol => self.viewport(node, style, state, via_use),
            Kind::Use => {
                let Some(target) = n
                    .attribute(Attr::Href)
                    .and_then(super::style::href)
                    .and_then(|id| self.tree.by_id(id))
                else {
                    return Ok(None);
                };
                self.reference(target, node, style, state)
            }
            Kind::Image => self.image(node, style, state),
            _ => self.shape(node, style, state),
        }
    }

    /// The child `switch` `node` draws: its first that draws at all and has
    /// no conditional attribute. O(c × a) for c children of a attributes.
    fn chosen(&self, node: usize) -> Option<usize> {
        let nodes = &self.tree.nodes;
        nodes[node].children.iter().copied().find(|&child| {
            let c = &nodes[child];
            super::is_drawable(c.kind)
                && c.kind != Kind::Symbol
                && !c.has(Attr::RequiredFeatures)
                && !c.has(Attr::RequiredExtensions)
                && !c.has(Attr::SystemLanguage)
        })
    }

    /// Draws `target` as the content of `use` element `user`, of computed
    /// style `style`; nothing when `user` is already being drawn, a cycle.
    /// O(as for [`Self::element`]).
    fn reference(
        &mut self,
        target: usize,
        user: usize,
        style: &Style,
        state: &State,
    ) -> Result<Extent, Error> {
        if !self.enter(user)? {
            return Ok(None);
        }
        // A `use` of one of its own ancestors is a cycle.
        let mut cyclic = false;
        let mut at = Some(user);
        while let Some(a) = at {
            if a == target {
                cyclic = true;
                break;
            }
            at = self.tree.nodes[a].parent;
        }
        let result = if cyclic {
            Ok(None)
        } else {
            let via = self.use_size(user, target, state.viewport);
            self.element(target, style, state, via)
        };
        self.leave();
        result
    }

    /// The size `use` element `user` gives `target` in a viewport, `None`
    /// when that is neither an `svg` nor a `symbol`. O(l) for the lengths'
    /// l bytes.
    fn use_size(&self, user: usize, target: usize, viewport: [f64; 2]) -> Option<UseSize> {
        let n = &self.tree.nodes[user];
        matches!(self.tree.nodes[target].kind, Kind::Svg | Kind::Symbol).then(|| {
            [(Attr::Width, Axis::X), (Attr::Height, Axis::Y)]
                .map(|(attr, axis)| length(n, attr).map(|l| l.resolve(axis, viewport)))
        })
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
        style: &Style,
        state: &State,
        via_use: Option<UseSize>,
    ) -> Result<Extent, Error> {
        let Some((content, rect)) = self.viewport_space(node, state, via_use) else {
            return Ok(None);
        };
        if style.overflow_visible {
            return self.children(node, style, &content);
        }
        let Some(clip) = self.open_viewport(rect, state)? else {
            return Ok(None);
        };
        let extent = self.children(node, style, &content)?;
        self.close_viewport(*clip, extent)
    }

    /// The space the children of viewport `node` draw in under `state`,
    /// and the viewport's rectangle `[x, y, width, height]` in the parent's
    /// user space; `None` when it is empty or its `viewBox` cannot fit.
    /// O(1).
    fn viewport_space(
        &self,
        node: usize,
        state: &State,
        via_use: Option<UseSize>,
    ) -> Option<(State, [f64; 4])> {
        let n = &self.tree.nodes[node];
        let [use_width, use_height] = via_use.unwrap_or_default();
        let x = length(n, Attr::X).map_or(0.0, |l| l.resolve(Axis::X, state.viewport));
        let y = length(n, Attr::Y).map_or(0.0, |l| l.resolve(Axis::Y, state.viewport));
        let side = |attr: Attr, given: Option<f64>, axis: Axis| {
            given.unwrap_or_else(|| {
                length(n, attr)
                    .unwrap_or(Length::percent(100.0))
                    .resolve(axis, state.viewport)
            })
        };
        let w = side(Attr::Width, use_width, Axis::X);
        let h = side(Attr::Height, use_height, Axis::Y);
        if !(w > 0.0 && h > 0.0) {
            return None;
        }
        let ratio = n
            .attribute(Attr::PreserveAspectRatio)
            .and_then(units::aspect_ratio)
            .unwrap_or_default();
        let (fit, inner) = match n.attribute(Attr::ViewBox).and_then(units::view_box) {
            Some(b) => (units::fit(b, ratio, [x, y, w, h])?, [b[2], b[3]]),
            None => ([1.0, 0.0, 0.0, 1.0, x, y], [w, h]),
        };
        let content = State {
            transform: multiply(&state.transform, &fit),
            viewport: inner,
        };
        Some((content, [x, y, w, h]))
    }

    /// Opens the group clipping a viewport to `rect`, `[x, y, width,
    /// height]` under `state`; `None` when it covers no pixel. O(1).
    fn open_viewport(
        &mut self,
        rect: [f64; 4],
        state: &State,
    ) -> Result<Option<Box<ViewportClip>>, Error> {
        let [x, y, w, h] = rect;
        let (shape, bounds) = rectangle([x, y, x + w, y + h], &state.transform);
        let Some(bounds) = bounds else {
            return Ok(None);
        };
        let mark = self.ops.len();
        self.emit(Op::Pop)?;
        Ok(Some(Box::new(ViewportClip {
            shape,
            bounds,
            mark,
        })))
    }

    /// Closes the group [`Self::open_viewport`] opened around children
    /// painting `extent`, or drops it when they drew nothing. O(1).
    fn close_viewport(&mut self, clip: ViewportClip, extent: Extent) -> Result<Extent, Error> {
        let ViewportClip {
            shape,
            bounds,
            mark,
        } = clip;
        if self.ops.len() == mark + 1 {
            self.ops.truncate(mark);
            return Ok(None);
        }
        self.ops[mark] = Op::Push(Group {
            opacity: 1.0,
            mode: Mode::SourceOver,
            clip: Some(shape),
            filter: None,
        });
        self.emit(Op::Pop)?;
        Ok(intersect(extent, bounds))
    }

    /// The geometry of shape `node` in its user space, empty when it draws
    /// nothing. O(c) for c commands.
    pub fn geometry(&self, node: usize, viewport: [f64; 2]) -> Vec<Command> {
        let n = &self.tree.nodes[node];
        let get = |attr: Attr, axis: Axis| length(n, attr).map(|l| l.resolve(axis, viewport));
        let at = |attr: Attr, axis: Axis| get(attr, axis).unwrap_or(0.0);
        match n.kind {
            Kind::Path | Kind::Polyline | Kind::Polygon => n.geometry(),
            Kind::Rect => {
                let (x, y) = (at(Attr::X, Axis::X), at(Attr::Y, Axis::Y));
                let (w, h) = (at(Attr::Width, Axis::X), at(Attr::Height, Axis::Y));
                if !(w > 0.0 && h > 0.0) {
                    return Vec::new();
                }
                // `auto` takes the other radius; a negative one is auto.
                let rx = get(Attr::Rx, Axis::X).filter(|&v| v >= 0.0);
                let ry = get(Attr::Ry, Axis::Y).filter(|&v| v >= 0.0);
                let (rx, ry) = match (rx, ry) {
                    (None, None) => (0.0, 0.0),
                    (Some(r), None) | (None, Some(r)) => (r, r),
                    (Some(rx), Some(ry)) => (rx, ry),
                };
                path::rect(x, y, w, h, rx.min(w / 2.0), ry.min(h / 2.0))
            }
            Kind::Circle => {
                let r = at(Attr::R, Axis::Other);
                if r.is_nan() || r <= 0.0 {
                    return Vec::new();
                }
                path::ellipse(at(Attr::Cx, Axis::X), at(Attr::Cy, Axis::Y), r, r)
            }
            Kind::Ellipse => {
                let rx = get(Attr::Rx, Axis::X).filter(|&v| v >= 0.0);
                let ry = get(Attr::Ry, Axis::Y).filter(|&v| v >= 0.0);
                let (rx, ry) = match (rx, ry) {
                    (Some(rx), Some(ry)) => (rx, ry),
                    (Some(r), None) | (None, Some(r)) => (r, r),
                    (None, None) => return Vec::new(),
                };
                if !(rx > 0.0 && ry > 0.0) {
                    return Vec::new();
                }
                path::ellipse(at(Attr::Cx, Axis::X), at(Attr::Cy, Axis::Y), rx, ry)
            }
            Kind::Line => {
                let [x1, x2] = [Attr::X1, Attr::X2].map(|attr| at(attr, Axis::X));
                let [y1, y2] = [Attr::Y1, Attr::Y2].map(|attr| at(attr, Axis::Y));
                path::polyline(&[x1, y1, x2, y2], false)
            }
            _ => Vec::new(),
        }
    }

    /// The fill of `commands`, in user space, under `m`, with `rule`;
    /// `None` when it covers nothing. Its sampled points and its overlap
    /// test's work are charged ([`Compiler::spend`]), the test within what
    /// is left. O(c + p + k log k) for c commands and p points sampled, k
    /// of them extrema of their contours.
    pub fn fill_shape(
        &mut self,
        commands: &[Command],
        m: &Affine,
        rule: FillRule,
    ) -> Result<Option<(Shape, [f64; 4])>, Error> {
        let mut polygons = Polygons::default();
        let room = MAX_COMPILED.saturating_sub(self.bytes) / size_of::<[i32; 2]>();
        let at = |p: [f32; 2]| apply(m, p.map(f64::from));
        let Some(sampled) = flatten::flatten_mapped(commands, at, &mut polygons, room) else {
            return Err(Error::Limit("compiled size"));
        };
        self.spend(sampled as u64)?;
        self.charge(size_of::<[i32; 2]>() * polygons.points.len() + 8 * polygons.ends.len())?;
        let Some(extent) = polygons.bounds().and_then(|b| device_extent(&b)) else {
            return Ok(None);
        };
        let supersample = rule == FillRule::EvenOdd || {
            let left = paint::max_work(self.size).saturating_sub(self.work);
            let (overlap, work) = self.sweep.overlaps(&polygons, left);
            self.spend(work)?;
            overlap
        };
        Ok(Some((
            Shape {
                polygons,
                rule,
                supersample,
            },
            extent,
        )))
    }

    /// The stroke of `commands`, in user space, under `m`, its work
    /// charged at [`STROKE_UNIT`] a unit ([`Compiler::spend`]). O(as for
    /// [`stroke::stroke_polygons`]).
    fn stroke_shape(
        &mut self,
        commands: &[Command],
        style: &StrokeStyle,
        m: &Affine,
    ) -> Result<Option<(Shape, [f64; 4])>, Error> {
        let mut polygons = Polygons::default();
        let work = stroke::stroke_polygons(commands, style, m, flatten::TOLERANCE, &mut polygons);
        self.spend(work.saturating_mul(STROKE_UNIT))?;
        self.charge(size_of::<[i32; 2]>() * polygons.points.len() + 8 * polygons.ends.len())?;
        let Some(extent) = polygons.bounds().and_then(|b| device_extent(&b)) else {
            return Ok(None);
        };
        Ok(Some((
            Shape {
                polygons,
                rule: FillRule::NonZero,
                supersample: true,
            },
            extent,
        )))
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

    /// Fills and strokes shape `node`. O(as for its geometry, fill, and
    /// stroke).
    fn shape(&mut self, node: usize, style: &Style, state: &State) -> Result<Extent, Error> {
        if !style.visible {
            return Ok(None);
        }
        self.count_segments(self.tree.nodes[node].segments as usize)?;
        let commands = self.geometry(node, state.viewport);
        if commands.is_empty() {
            return Ok(None);
        }
        let bbox = path::bounds(&commands, |p| p);
        let mut extent = None;
        if let Some(paint) =
            self.paint(&style.fill, style.fill_opacity, style.color, bbox, state)?
        {
            let m = state.transform;
            if let Some((shape, bounds)) = self.fill_shape(&commands, &m, style.fill_rule)? {
                self.emit(Op::Fill {
                    shape: Some(shape),
                    paint,
                })?;
                extent = union(extent, Some(bounds));
            }
        }
        // No stroke needs no stroke style.
        if !matches!(style.stroke, super::style::Paint::None)
            && let Some(stroke_style) = self.stroke_style(style, state.viewport)?
            && let Some(paint) = self.paint(
                &style.stroke,
                style.stroke_opacity,
                style.color,
                bbox,
                state,
            )?
            && let Some((shape, bounds)) =
                self.stroke_shape(&commands, &stroke_style, &state.transform)?
        {
            let op = Op::Fill {
                shape: Some(shape),
                paint,
            };
            if let Some(strokes) = &mut self.strokes {
                strokes.push(op.clone());
            }
            self.emit(op)?;
            extent = union(extent, Some(bounds));
        }
        Ok(extent)
    }

    /// The object bounding box of `node` of computed style `style` in its
    /// user space, drawn by a `use` giving it the size `via_use` when that
    /// is set: its geometry's, or for a container the union of its
    /// children's mapped by their transforms, a `switch`'s only that of the
    /// one it draws; `None` when it has none.
    /// Each element's box is found once per viewport and size. The
    /// recursion through containers runs through small frames, each kind's
    /// own work in calls of their own. O(n × d) for the n elements below
    /// it, once, d deep at most.
    fn bbox(
        &mut self,
        node: usize,
        style: &Style,
        viewport: [f64; 2],
        via_use: Option<UseSize>,
    ) -> Option<[f64; 4]> {
        let key = (
            node,
            viewport.map(f64::to_bits),
            via_use
                .unwrap_or_default()
                .map(|side| side.map(f64::to_bits)),
        );
        if let Some(b) = self.bboxes.get(&key) {
            return *b;
        }
        if self.measuring.contains(&node) || self.measuring.len() >= MAX_NESTING {
            return None;
        }
        self.measuring.push(node);
        let b = self.measure(node, style, viewport, via_use);
        self.measuring.pop();
        self.bboxes.insert(key, b);
        b
    }

    /// [`Self::bbox`] of `node`, not yet found. O(as for [`Self::bbox`]).
    fn measure(
        &mut self,
        node: usize,
        style: &Style,
        viewport: [f64; 2],
        via_use: Option<UseSize>,
    ) -> Option<[f64; 4]> {
        let n = &self.tree.nodes[node];
        match n.kind {
            // A path past the segment limit cannot draw; it is not parsed.
            kind if kind.is_shape() && u64::from(n.segments) > self.limits.segments => None,
            kind if kind.is_shape() => self.shape_bbox(node, viewport),
            Kind::Image => self
                .image_rect(node, viewport)
                .map(|r| [r[0], r[1], r[0] + r[2], r[1] + r[3]]),
            Kind::G | Kind::A => self.children_bbox(node, style, viewport, &IDENTITY),
            Kind::Switch => {
                let child = self.chosen(node)?;
                let (b, local) = self.child_bbox(child, style, viewport)?;
                Some(map_rect(b, &local))
            }
            Kind::Svg | Kind::Symbol => {
                let user = State {
                    transform: IDENTITY,
                    viewport,
                };
                let (inner, _) = self.viewport_space(node, &user, via_use)?;
                self.children_bbox(node, style, inner.viewport, &inner.transform)
            }
            Kind::Use => self.use_bbox(node, style, viewport),
            _ => None,
        }
    }

    /// The box of shape `node`'s geometry. O(c) for c commands.
    fn shape_bbox(&self, node: usize, viewport: [f64; 2]) -> Option<[f64; 4]> {
        path::bounds(&self.geometry(node, viewport), |p| p)
    }

    /// The box of what `use` `node` references, in the use's own user
    /// space, which its translation by x and y already maps, as SVG 2
    /// appends it to the use's transform. O(as for [`Self::bbox`]).
    fn use_bbox(&mut self, node: usize, style: &Style, viewport: [f64; 2]) -> Option<[f64; 4]> {
        let tree = self.tree;
        let target = tree.nodes[node]
            .attribute(Attr::Href)
            .and_then(super::style::href)
            .and_then(|id| tree.by_id(id))?;
        let t = &tree.nodes[target];
        let target_style = style.child(&t.style, hides_overflow(t.kind), self.context);
        if !target_style.display {
            return None;
        }
        let m = if transformable(t.kind) {
            own_transform(t, Attr::Transform)
        } else {
            IDENTITY
        };
        let via = self.use_size(node, target, viewport);
        self.bbox(target, &target_style, viewport, via)
            .map(|b| map_rect(b, &m))
    }

    /// The union of the boxes of the children of `node`, each under its
    /// transform and then `m`. O(as for [`Self::bbox`]).
    fn children_bbox(
        &mut self,
        node: usize,
        style: &Style,
        viewport: [f64; 2],
        m: &Affine,
    ) -> Option<[f64; 4]> {
        let tree = self.tree;
        let mut out: Extent = None;
        for &child in &tree.nodes[node].children {
            if let Some((b, local)) = self.child_bbox(child, style, viewport) {
                out = union(out, Some(map_rect(b, &multiply(m, &local))));
            }
        }
        out
    }

    /// The box of `child` of a container of computed style `style`, in its
    /// own user space, and its transform into the container's; `None` when
    /// it draws nothing. O(as for [`Self::bbox`]).
    fn child_bbox(
        &mut self,
        child: usize,
        style: &Style,
        viewport: [f64; 2],
    ) -> Option<([f64; 4], Affine)> {
        let c = &self.tree.nodes[child];
        if !super::is_drawable(c.kind) || c.kind == Kind::Symbol {
            return None;
        }
        let child_style = style.child(&c.style, hides_overflow(c.kind), self.context);
        if !child_style.display {
            return None;
        }
        let mut local = if transformable(c.kind) {
            own_transform(c, Attr::Transform)
        } else {
            IDENTITY
        };
        if c.kind == Kind::Use {
            let x = length(c, Attr::X).map_or(0.0, |l| l.resolve(Axis::X, viewport));
            let y = length(c, Attr::Y).map_or(0.0, |l| l.resolve(Axis::Y, viewport));
            local = multiply(&local, &[1.0, 0.0, 0.0, 1.0, x, y]);
        }
        Some((self.bbox(child, &child_style, viewport, None)?, local))
    }

    /// Draws `content` with the compositing `style` asks of `node`, drawn
    /// at the size `via_use` when a `use` gives it one: its filters, clip
    /// path, mask, opacity, blend mode, and isolation. The
    /// effects are resolved before and applied after the content, each in
    /// a call of its own, so the content, which may nest 256 elements
    /// deep, draws from a small frame. O(the content and the resources it
    /// references).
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
        let extent = match &effects.scaled {
            Some((scaled, scale, m)) => {
                self.filtered_image(&effects.filters, scaled, *scale, m, content)?
            }
            None => self.filtered(&effects.filters, state, content)?,
        };
        self.apply_effects(*effects, extent)
    }

    /// The effects `style` asks of `node` drawn under `state`, at the size
    /// `via_use` when a `use` gives it one, its group's ops begun when it
    /// has some. O(the resources it references).
    fn effects(
        &mut self,
        node: usize,
        style: &Style,
        state: &State,
        via_use: Option<UseSize>,
    ) -> Result<Effects, Error> {
        let kind = self.tree.nodes[node].kind;
        let container = !kind.is_shape() && kind != Kind::Image;
        let opacity = crate::paint::fraction(style.opacity);
        let isolate = container && style.isolation;
        let filter_ids = match &style.filter {
            super::style::FilterValue::Urls(ids) if !ids.is_empty() => Some(ids.clone()),
            _ => None,
        };
        if opacity >= 1.0
            && style.mix_blend_mode == Mode::SourceOver
            && !isolate
            && style.clip_path.is_none()
            && style.mask.is_none()
            && filter_ids.is_none()
        {
            return Ok(Effects::Plain);
        }
        if opacity <= 0.0 {
            return Ok(Effects::Hidden);
        }
        let needs_bbox = style.clip_path.is_some() || style.mask.is_some() || filter_ids.is_some();
        // The root's effects apply after its viewBox mapping, in the space
        // of its content.
        let bbox = if !needs_bbox {
            None
        } else if node == 0 {
            self.children_bbox(0, style, state.viewport, &IDENTITY)
        } else {
            self.bbox(node, style, state.viewport, via_use)
        };
        let clip = match &style.clip_path {
            Some(id) => self.clip(id, bbox, state)?,
            None => Clip::None,
        };
        if matches!(clip, Clip::Empty) {
            return Ok(Effects::Hidden);
        }
        let mask = match &style.mask {
            Some(id) => match self.mask(id, bbox, state)? {
                Masking::Apply(kind, ops, bounds) => Some((kind, ops, bounds)),
                Masking::None => None,
                Masking::Hidden => return Ok(Effects::Hidden),
            },
            None => None,
        };
        // Under a rotation, skew, or flip, filters run in the space the
        // transform's column lengths scale to, as resvg runs them, and
        // their result draws as an image under the rest of the transform.
        let m = state.transform;
        let (sx, sy) = (m[0].hypot(m[1]), m[2].hypot(m[3]));
        let complex = m[1] != 0.0 || m[2] != 0.0 || m[0] <= 0.0 || m[3] <= 0.0;
        let filter_state = if complex {
            State {
                transform: [sx, 0.0, 0.0, sy, 0.0, 0.0],
                viewport: state.viewport,
            }
        } else {
            *state
        };
        let filters = match &filter_ids {
            Some(ids) => match self.filters(ids, bbox, &filter_state)? {
                Filters::None => Vec::new(),
                Filters::Hidden => return Ok(Effects::Hidden),
                Filters::Apply(filters) => filters,
            },
            None => Vec::new(),
        };
        let mark = self.ops.len();
        self.emit(Op::Pop)?;
        let nested = if matches!(clip, Clip::Ops(_)) && mask.is_some() {
            self.emit(Op::Pop)?;
            Some(mark + 1)
        } else {
            None
        };
        let scaled = (complex && !filters.is_empty()).then_some((filter_state, [sx, sy], m));
        Ok(Effects::Apply(Box::new(Applied {
            opacity,
            mode: style.mix_blend_mode,
            clip,
            mask,
            filters,
            scaled,
            mark,
            nested,
        })))
    }

    /// Draws `content` under `state`, filtered by `filters`, the last
    /// outermost, for the extent of that one's result
    /// ([`paint::Filter::extent`]). O(the content, and the filters'
    /// primitives and inputs).
    fn filtered(
        &mut self,
        filters: &[Arc<paint::Filter>],
        state: &State,
        content: impl FnOnce(&mut Self, &State) -> Result<Extent, Error>,
    ) -> Result<Extent, Error> {
        let mut area = self.area;
        // Whether one reads its whole region, whatever `area` is.
        let mut whole = false;
        for filter in filters.iter().rev() {
            whole |= runs_whole(filter.region, self.size);
            let frame = match area {
                Some(area) => filter.frame(area.map(|v| v as i32), self.size),
                None => filter.region,
            };
            area = Some(frame.map(f64::from));
            self.emit(Op::Push(Group {
                opacity: 1.0,
                mode: Mode::SourceOver,
                clip: None,
                filter: Some(filter.clone()),
            }))?;
        }
        let (mut extent, cut) = self.within(area, |c| content(c, state))?;
        self.cut |= cut && !whole;
        for filter in filters {
            self.emit(Op::Pop)?;
            let [x0, y0, x1, y1] = extent.unwrap_or_default();
            let source = [x0.floor(), y0.floor(), x1.ceil(), y1.ceil()].map(|v| v as i32);
            let result = filter.extent(source, self.size);
            extent =
                (result[2] > result[0] && result[3] > result[1]).then_some(result.map(f64::from));
        }
        Ok(extent)
    }

    /// Compiles `body` as content that draws into the pixels `area`, and
    /// gives whether its ops draw no others ([`Self::cut`]). O(as for
    /// `body`).
    pub fn within<T>(
        &mut self,
        area: Option<[f64; 4]>,
        body: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<(T, bool), Error> {
        let area = std::mem::replace(&mut self.area, area);
        let cut = std::mem::take(&mut self.cut);
        let value = body(self)?;
        self.area = area;
        Ok((value, std::mem::replace(&mut self.cut, cut)))
    }

    /// Closes the group `effects` opened around content painting `extent`:
    /// its clip, mask, opacity, and blend mode, or nothing when the content
    /// paints nothing. O(the clip's and the mask's ops).
    fn apply_effects(&mut self, effects: Applied, mut extent: Extent) -> Result<Extent, Error> {
        let Applied {
            opacity,
            mode,
            clip,
            mask,
            mark,
            nested,
            ..
        } = effects;
        let Some(painted) = extent else {
            self.ops.truncate(mark);
            return Ok(None);
        };
        let bounds_clip = |painted: [f64; 4]| {
            let r = [
                painted[0].floor(),
                painted[1].floor(),
                painted[2].ceil(),
                painted[3].ceil(),
            ];
            rectangle(r, &IDENTITY).0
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
                        clip: Some(bounds_clip(painted)),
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
        self.ops[mark] = Op::Push(Group {
            opacity,
            mode,
            clip: Some(group_clip.unwrap_or_else(|| bounds_clip(painted))),
            filter: None,
        });
        Ok(extent)
    }

    /// Draws `content` filtered by `filters` in the scaled space
    /// `filter_state`, whose scale is `scale`, as an image placed by the
    /// rest of the device transform `m`. O(the content, the filters, and
    /// the image's pixels).
    fn filtered_image(
        &mut self,
        filters: &[Arc<paint::Filter>],
        filter_state: &State,
        scale: [f64; 2],
        m: &Affine,
        content: impl FnOnce(&mut Self, &State) -> Result<Extent, Error>,
    ) -> Result<Extent, Error> {
        // The rest of the transform: the device transform with its
        // columns' lengths divided out.
        let [sx, sy] = scale;
        let rest = [m[0] / sx, m[1] / sx, m[2] / sy, m[3] / sy, m[4], m[5]];
        let empty = |[x0, y0, x1, y1]: [i32; 4]| x1 <= x0 || y1 <= y0;
        let region = filters[filters.len() - 1].region;
        // The pixels whose place under `rest` the ops' own pixels show.
        let shown = match (self.area, paint::invert(&rest)) {
            _ if runs_whole(region, self.size) => region,
            (None, _) => region,
            (Some(area), Some(inverse)) => {
                self.cut = true;
                sampled(map_rect(area, &inverse), region)
            }
            (Some(_), None) => [0; 4],
        };
        if empty(shown) {
            return Ok(None);
        }
        let outer = self.drawn_bytes;
        let ((ops, painted), _) = self.within(Some(shown.map(f64::from)), |c| {
            c.separately(|c| c.filtered(filters, filter_state, content))
        })?;
        let inner = self.drawn_bytes - outer;
        let region = painted.map_or([0; 4], |painted| sampled(painted, shown));
        let extent = if empty(region) {
            None
        } else {
            self.draw_filtered(&ops, region, &rest)?
        };
        self.drawn_bytes -= inner;
        Ok(extent)
    }

    /// Draws `ops`, filtered content in the space `rest` places in device
    /// pixels, into an image of the pixels `region` of that space, which
    /// then fills their place. O(the ops and the image's pixels).
    fn draw_filtered(
        &mut self,
        ops: &[Op],
        region: [i32; 4],
        rest: &Affine,
    ) -> Result<Extent, Error> {
        let [x0, y0, x1, y1] = region;
        let area = Raster {
            x: x0,
            y: y0,
            width: (i64::from(x1) - i64::from(x0)) as u32,
            height: (i64::from(y1) - i64::from(y0)) as u32,
        };
        let mut image = self.blank(area.width, area.height)?;
        self.draw_ahead(ops, area, image.rows_mut([0, 0]))?;
        let (shape, extent) = rectangle(region.map(f64::from), rest);
        let corner = [1.0, 0.0, 0.0, 1.0, f64::from(x0), f64::from(y0)];
        self.emit(Op::Fill {
            shape: Some(shape),
            paint: paint::Paint::Image(paint::ImagePaint {
                image: Arc::new(image),
                transform: multiply(rest, &corner),
                extend: paint::Extend::Pad,
            }),
        })?;
        Ok(extent)
    }

    /// Compiles `body` into ops of its own, leaving the current ops as
    /// they were. O(as for `body`).
    pub fn separately<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<(Vec<Op>, T), Error> {
        let saved = std::mem::take(&mut self.ops);
        let result = body(self);
        let ops = std::mem::replace(&mut self.ops, saved);
        result.map(|value| (ops, value))
    }

    /// The clip path `id` for an element of object bounding box `bbox`.
    /// O(its children and nested clip paths).
    fn clip(&mut self, id: &str, bbox: Option<[f64; 4]>, state: &State) -> Result<Clip, Error> {
        let Some(target) = self
            .tree
            .by_id(id)
            .filter(|&t| self.tree.nodes[t].kind == Kind::ClipPath)
        else {
            return Ok(Clip::None);
        };
        // A reference on a cycle is invalid, and clips nothing.
        if !self.enter(target)? {
            return Ok(Clip::None);
        }
        let result = self.clip_inner(target, bbox, state);
        self.leave();
        result
    }

    /// The clip path `target`, entered: its children's union, each
    /// clipped by its own clip path, and by the referenced shape's when a
    /// `use`, within its own clip path. O(c + s)
    /// for c children and s segments, plus the nested clip paths.
    fn clip_inner(
        &mut self,
        target: usize,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Clip, Error> {
        let tree = self.tree;
        let clip_node = &tree.nodes[target];
        let clip_style = self.tree_style(target);
        let mut m = multiply(&state.transform, &own_transform(clip_node, Attr::Transform));
        if clip_node.attribute(Attr::ClipPathUnits) == Some("objectBoundingBox") {
            match bbox_units(bbox) {
                Some(b) => m = multiply(&m, &b),
                None => return Ok(Clip::Empty),
            }
        }
        let outer = match &clip_style.clip_path {
            Some(id) => self.clip(id, bbox, state)?,
            None => Clip::None,
        };
        if matches!(outer, Clip::Empty) {
            return Ok(Clip::Empty);
        }
        let mut pieces: Vec<(Shape, Extent, Vec<Clip>)> = Vec::new();
        'children: for &child in &clip_node.children {
            self.count_element()?;
            let c = &tree.nodes[child];
            let child_style = clip_style.child(&c.style, false, self.context);
            if !child_style.display || !child_style.visible {
                continue;
            }
            // The shape, its style, and the user space of the element that
            // holds it: the clip path's own, or the `use`'s, which must
            // reference a shape directly.
            let (shape_node, shape_style, space) = match c.kind {
                kind if kind.is_shape() => (child, child_style.clone(), m),
                Kind::Use => {
                    let Some(t) = c
                        .attribute(Attr::Href)
                        .and_then(super::style::href)
                        .and_then(|id| tree.by_id(id))
                        .filter(|&t| tree.nodes[t].kind.is_shape())
                    else {
                        continue;
                    };
                    let target_style = child_style.child(&tree.nodes[t].style, false, self.context);
                    if !target_style.display || !target_style.visible {
                        continue;
                    }
                    let x = length(c, Attr::X).map_or(0.0, |l| l.resolve(Axis::X, state.viewport));
                    let y = length(c, Attr::Y).map_or(0.0, |l| l.resolve(Axis::Y, state.viewport));
                    let own = own_transform(c, Attr::Transform);
                    let own = multiply(&own, &[1.0, 0.0, 0.0, 1.0, x, y]);
                    (t, target_style, multiply(&m, &own))
                }
                _ => continue,
            };
            self.count_segments(tree.nodes[shape_node].segments as usize)?;
            let commands = self.geometry(shape_node, state.viewport);
            if commands.is_empty() {
                continue;
            }
            let own = own_transform(&tree.nodes[shape_node], Attr::Transform);
            let shape_m = multiply(&space, &own);
            let Some((shape, bounds)) =
                self.fill_shape(&commands, &shape_m, shape_style.clip_rule)?
            else {
                continue;
            };
            // The clip paths on the shape and on the `use` clip it before
            // the union, each in its element's user space.
            let mut clips = Vec::new();
            let on_shape = (&shape_style.clip_path, shape_m, IDENTITY);
            let on_use = (&child_style.clip_path, space, own);
            let users = [on_shape, on_use];
            let users = &users[..if c.kind == Kind::Use { 2 } else { 1 }];
            for (id, transform, to_user) in users {
                let Some(id) = id else { continue };
                let user_state = State {
                    transform: *transform,
                    viewport: state.viewport,
                };
                let user_bbox = path::bounds(&commands, |p| apply(to_user, p));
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
    fn mask(&mut self, id: &str, bbox: Option<[f64; 4]>, state: &State) -> Result<Masking, Error> {
        let Some(target) = self
            .tree
            .by_id(id)
            .filter(|&t| self.tree.nodes[t].kind == Kind::Mask)
        else {
            return Ok(Masking::Hidden);
        };
        // A reference on a cycle is dropped.
        if !self.enter(target)? {
            return Ok(Masking::None);
        }
        let result = self.mask_inner(target, bbox, state);
        self.leave();
        result
    }

    /// The mask `target`, entered: its region, its content, and its own
    /// mask. O(the content drawn).
    fn mask_inner(
        &mut self,
        target: usize,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Masking, Error> {
        let tree = self.tree;
        let mask_node = &tree.nodes[target];
        let mask_style = self.tree_style(target);
        let units = |attr: Attr, default_bbox: bool| match mask_node.attribute(attr) {
            Some("userSpaceOnUse") => false,
            Some("objectBoundingBox") => true,
            _ => default_bbox,
        };
        let region_bbox = units(Attr::MaskUnits, true);
        let content_bbox = units(Attr::MaskContentUnits, false);
        let x = length(mask_node, Attr::X).unwrap_or(Length::percent(-10.0));
        let y = length(mask_node, Attr::Y).unwrap_or(Length::percent(-10.0));
        let w = length(mask_node, Attr::Width).unwrap_or(Length::percent(120.0));
        let h = length(mask_node, Attr::Height).unwrap_or(Length::percent(120.0));
        let rect = if region_bbox {
            let Some([bx, by, bw, bh]) = bbox_units(bbox).map(|m| [m[4], m[5], m[0], m[3]]) else {
                return Ok(Masking::Hidden);
            };
            [
                bx + x.fraction() * bw,
                by + y.fraction() * bh,
                w.fraction() * bw,
                h.fraction() * bh,
            ]
        } else {
            [
                x.resolve(Axis::X, state.viewport),
                y.resolve(Axis::Y, state.viewport),
                w.resolve(Axis::X, state.viewport),
                h.resolve(Axis::Y, state.viewport),
            ]
        };
        if !(rect[2] > 0.0 && rect[3] > 0.0) {
            return Ok(Masking::Hidden);
        }
        let mut content = *state;
        if content_bbox {
            match bbox_units(bbox) {
                Some(b) => content.transform = multiply(&state.transform, &b),
                None => return Ok(Masking::Hidden),
            }
        }
        let (clip, bounds) = rectangle(
            [rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]],
            &state.transform,
        );
        let nested = match &mask_style.mask {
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

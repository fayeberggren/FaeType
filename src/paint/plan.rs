//! What drawing a picture takes, found before any of it is drawn: the
//! steps, the pixels each works on, and its work.
//!
//! A layer holds only the pixels where its finished content may be other
//! than transparent and the layers below it, down to the picture, use it.
//! It reads as transparent past them, and since every step but a filter
//! works on each pixel alone, those it holds come out as they would in a
//! layer over the whole picture. What a filter reads around a pixel is in
//! its [`Spans`]. A group that composites as its content would without it,
//! alone over pixels nothing has painted, has no layer: its content draws
//! into the one below.

use std::ops::Range;

use super::canvas::{Canvas, Layer};
use super::filter::Spans;
use super::gradient::Shader;
use super::pixels::{Plane, worked};
use super::{
    BAND, Bounds, Error, Group, MAX_DEPTH, MAX_SIDE, MEMORY, MaskKind, Mode, Op, Pixel, Shape,
    Space, Surface, image_memory, max_fill_work,
};
use crate::raster::{Line, SUPERSAMPLE, UNIT, line_work, push_line_within};

/// The pixel operations that reading an op or a filter primitive once counts,
/// a template choice: each then takes 8 to 89 instructions.
const READING: u64 = 32;

/// Those that preparing a stop of a gradient counts: 135 instructions, and up
/// to 592 of 60.000 stops out of order.
const STOP: u64 = 8;

/// The widest and the tallest pixels a shape rasterises in: as wide as
/// [`BAND`] rows, supersampled, fit the rasteriser's
/// [`SCRATCH`](crate::raster::SCRATCH) in, and as tall as its units count in an
/// `i32`. Only what a filter reads around a picture passes a picture's own.
const WIDEST: usize = 2 * MAX_SIDE as usize;
const TALLEST: usize = 1 << 20;

/// One step of drawing a picture.
#[derive(Debug)]
pub(super) enum Step<'a> {
    /// Composites a paint onto the top layer over `region`, or the part of
    /// it `coverage` covers.
    Fill {
        region: Bounds,
        coverage: Option<Coverage<'a>>,
        shader: Shader,
    },
    /// Starts a layer over the pixels `window`, a group's content or its
    /// mask, whose composite works on `region`.
    Layer { window: Bounds, region: Bounds },
    /// Ends the top group's layers, compositing them onto the one below.
    Composite(Box<Composite<'a>>),
}

impl Step<'_> {
    /// The pixels in whose bands it runs. O(1).
    pub fn region(&self) -> Bounds {
        match self {
            Step::Fill { region, .. } | Step::Layer { region, .. } => *region,
            Step::Composite(composite) => composite.region,
        }
    }
}

/// A group's composite.
#[derive(Debug)]
pub(super) struct Composite<'a> {
    pub group: &'a Group,
    /// The pixels it may change that the layers below use.
    pub region: Bounds,
    pub clip: Option<Coverage<'a>>,
    pub mask: Option<MaskKind>,
    /// The pixels its filter's images hold.
    pub spans: Spans,
}

/// A shape's coverage, not yet rasterised.
#[derive(Debug)]
pub(super) struct Coverage<'a> {
    pub shape: &'a Shape,
    /// The pixels it is for, of those the shape may cover.
    pub bounds: Bounds,
    /// Its lines among the plan's.
    pub lines: Range<usize>,
}

/// Rows of a picture ready to draw.
#[derive(Debug)]
pub(super) struct Plan<'a> {
    pub part: Bounds,
    /// The rows it draws at once: [`BAND`], but all where a filter reads
    /// others or images take turns.
    pub height: usize,
    pub steps: Vec<Step<'a>>,
    /// The lines of its shapes ([`Coverage::lines`]).
    pub lines: Vec<Line>,
    /// The bytes that its encoded images may take, decoded.
    pub room: u64,
}

/// A plan being made.
struct Planner<'a, 'b> {
    plan: Plan<'a>,
    /// The size the picture is drawn at, and its space.
    size: f32,
    space: Space,
    /// Counts what the steps take, each layer as if it started with a band.
    canvas: &'b mut Canvas,
}

/// A layer whose ops are being planned: the picture's own, or a group's.
#[derive(Default)]
struct Open {
    /// Its first step.
    start: usize,
    /// What the clips of its group and those around it leave of the picture,
    /// or what the filter of its group reads of that.
    frame: Bounds,
    /// The pixels it holds.
    window: Bounds,
    /// The pixels its composite may change and the layers below use.
    region: Bounds,
    spans: Spans,
    /// Its mask's kind, once its ops draw its mask.
    mask: Option<MaskKind>,
    /// Whether its content draws into the layer below.
    joins: bool,
}

impl<'a> Plan<'a> {
    /// The plan of drawing the rows `part` of `surface` by `ops`, charging
    /// `canvas` all that takes, with room for `encoded` bytes of its encoded
    /// images: those that need more take turns. O(n + p + f + min(l, limit))
    /// for n ops, their shapes' p points and l lines, their filters' f
    /// primitives' inputs, and the limit of `canvas`.
    pub fn new(
        ops: &'a [Op],
        surface: &Surface,
        part: Bounds,
        encoded: u64,
        canvas: &mut Canvas,
    ) -> Result<Plan<'a>, Error> {
        let mut planner = Planner {
            plan: Plan {
                part,
                height: if surface.filtered || encoded < surface.images.encoded {
                    i32::MAX as usize
                } else {
                    BAND
                },
                steps: Vec::with_capacity(ops.len()),
                lines: Vec::new(),
                room: 0,
            },
            size: surface.size,
            space: surface.space,
            canvas,
        };
        // What images take past what they may beside [`MEMORY`] counts in it.
        let (drawn, beside) = (surface.images.drawn, image_memory(surface.size));
        let room = encoded.max(beside.saturating_sub(drawn));
        planner.canvas.live = drawn + room - beside;
        planner.canvas.peak = 0;
        planner.read(ops, surface)?;
        planner.plan.room = room + (MEMORY - planner.canvas.peak);
        Ok(planner.plan)
    }
}

impl<'a> Planner<'a, '_> {
    /// Adds the steps that draw `ops` on `surface`, beside the images that
    /// the canvas counts. O(as for [`Plan::new`]).
    fn read(&mut self, ops: &'a [Op], surface: &Surface) -> Result<(), Error> {
        let part = self.plan.part;
        self.canvas.spend(worked(&part))?;
        let rows = self.rows(part);
        let counted = rows.area().saturating_sub(surface.uncounted);
        self.canvas.charge(counted * size_of::<Pixel>() as u64)?;
        self.canvas.layers = vec![Layer {
            window: rows,
            plane: Plane::counted(rows),
        }];
        let shapes = shapes(ops);
        let extents = extents(ops, &shapes, surface.area);
        let mut groups = extents.iter();
        let picture = Open {
            frame: surface.area,
            window: part,
            region: part,
            ..Open::default()
        };
        let mut layers = vec![(None, picture)];
        for (op, &pixels) in ops.iter().zip(&shapes) {
            let depth = layers.len();
            let (group, top) = layers.last_mut().expect("the picture's layer");
            match op {
                Op::Fill { shape, paint } => {
                    let Some(shader) = Shader::new(paint, surface.space) else {
                        continue;
                    };
                    let region = pixels.intersect(&top.window);
                    if region.is_empty() {
                        continue;
                    }
                    // Its coverage counts each pixel once already.
                    let (coverage, counted) = match shape {
                        Some(shape) => (Some(self.coverage(shape, region)?), 1),
                        None => (None, 0),
                    };
                    self.canvas
                        .spend(worked(&region) * (shader.work() - counted))?;
                    self.canvas.top()?;
                    self.plan.steps.push(Step::Fill {
                        region,
                        coverage,
                        shader,
                    });
                }
                Op::Push(group) => {
                    if depth > MAX_DEPTH {
                        return Err(Error::Depth);
                    }
                    let extent = groups.next().ok_or(Error::Unbalanced)?;
                    let open = extent.open(top, self.plan.steps.len());
                    if !open.joins {
                        self.layer(open.window, open.region)?;
                    }
                    layers.push((Some((group, pixels)), open));
                }
                Op::Mask(kind) => {
                    if group.is_none() || top.mask.is_some() {
                        return Err(Error::Unbalanced);
                    }
                    (top.mask, top.window) = (Some(*kind), top.region);
                    self.layer(top.region, top.region)?;
                }
                Op::Pop => {
                    let Some((Some((group, clip)), open)) = layers.pop() else {
                        return Err(Error::Unbalanced);
                    };
                    self.close(group, clip, open)?;
                }
            }
        }
        if layers.len() == 1 {
            Ok(())
        } else {
            Err(Error::Unbalanced)
        }
    }

    /// Plans a layer over `window`, whose composite works on `region`. O(1).
    fn layer(&mut self, window: Bounds, region: Bounds) -> Result<(), Error> {
        self.canvas.open(self.rows(window));
        self.plan.steps.push(Step::Layer { window, region });
        self.canvas.spend(worked(&window))
    }

    /// The rows of `window` that a layer holds at once, if it starts with a
    /// band. O(1).
    fn rows(&self, window: Bounds) -> Bounds {
        window.bands(self.plan.height).next().unwrap_or_default()
    }

    /// Plans the composite of `group`, whose clip may cover `pixels`, or drops
    /// its steps where it changes nothing used. O(p + l) for its clip's p
    /// points and l lines.
    fn close(&mut self, group: &'a Group, pixels: Bounds, open: Open) -> Result<(), Error> {
        if open.joins {
            return Ok(());
        }
        let mask = open.mask.map(|_| self.canvas.close());
        let mut content = self.canvas.close();
        let region = open.region;
        // Its layers then hold no pixels either.
        if region.is_empty() {
            self.plan.steps.truncate(open.start);
            return Ok(());
        }
        let clip = match &group.clip {
            Some(clip) => Some(self.coverage(clip, pixels.intersect(&region))?),
            None => None,
        };
        self.canvas.spend(worked(&region) * group.mode.work())?;
        if let Some(filter) = &group.filter {
            content = self
                .canvas
                .run_filter(filter, &open.spans, content, self.space)?;
        }
        self.canvas.top()?;
        self.canvas
            .release(content.bytes() + mask.map_or(0, |mask| mask.bytes()));
        self.plan.steps.push(Step::Composite(Box::new(Composite {
            group,
            region,
            clip,
            mask: open.mask,
            spans: open.spans,
        })));
        Ok(())
    }

    /// The coverage of `shape` over `bounds`, at least one of the pixels it
    /// may cover, its work charged: [`Error::Fill`] where that passes
    /// [`max_fill_work`], else [`Error::Work`] past the picture's limit, for
    /// either only the lines made until then charged. O(p + min(l, limit))
    /// for its p points and l lines.
    fn coverage(&mut self, shape: &'a Shape, bounds: Bounds) -> Result<Coverage<'a>, Error> {
        if bounds.width() > WIDEST || bounds.height() > TALLEST {
            return Err(Error::Size);
        }
        let left = self.canvas.left();
        let most = max_fill_work(self.size);
        let lines = &mut self.plan.lines;
        let start = lines.len();
        let work = coverage_work(shape, bounds, left.min(most), lines);
        let made = (lines.len() - start) as u64;
        let Some(work) = work else {
            self.canvas.spent += made;
            return Err(if most < left {
                Error::Fill
            } else {
                Error::Work
            });
        };
        // Each band after the first goes through all of them again.
        let again = made * (bounds.height() / BAND) as u64;
        self.canvas.spend(work + again)?;
        Ok(Coverage {
            shape,
            bounds,
            lines: start..self.plan.lines.len(),
        })
    }
}

/// The pixel operations that reading `ops` once counts: [`READING`] for each
/// and for each primitive of their filters, [`STOP`] for each stop of their
/// gradients, and one for each point of their shapes and input of the
/// primitives. O(n + f) for n ops and their filters' f primitives' inputs.
pub(super) fn reading(ops: &[Op]) -> u64 {
    let read = |op: &Op| {
        let (shape, stops, filter) = match op {
            Op::Fill { shape, paint } => (shape.as_ref(), paint.stops(), None),
            Op::Push(group) => (group.clip.as_ref(), 0, group.filter.as_ref()),
            Op::Mask(_) | Op::Pop => (None, 0, None),
        };
        let points = shape.map_or(0, |shape| shape.polygons.points.len());
        let (primitives, inputs) = filter.map_or((0, 0), |f| (f.primitives.len(), f.inputs()));
        READING * (1 + primitives as u64) + STOP * stops as u64 + (points + inputs) as u64
    };
    ops.iter().map(read).sum()
}

/// The most fill work any fill or clip of `ops` takes within the pixels
/// `area`, each as a layer over all of them draws it. O(Σ (p + l)) for each
/// shape's p points and l lines.
pub(super) fn fill_work(ops: &[Op], area: Bounds) -> u64 {
    let mut most = 0;
    let mut out = Vec::new();
    for op in ops {
        let (Op::Fill {
            shape: Some(shape), ..
        }
        | Op::Push(Group {
            clip: Some(shape), ..
        })) = op
        else {
            continue;
        };
        let bounds = shape.pixels().intersect(&area);
        if !bounds.is_empty() {
            out.clear();
            let work = coverage_work(shape, bounds, u64::MAX, &mut out);
            most = most.max(work.unwrap_or(0));
        }
    }
    most
}

/// Appends the [`lines`] of `shape` to `out` and counts the work its
/// coverage of the pixels `bounds` takes: theirs, and one for each pixel of
/// whole blocks; `None` once that passes `limit`. O(as for [`lines`]).
fn coverage_work(shape: &Shape, bounds: Bounds, limit: u64, out: &mut Vec<Line>) -> Option<u64> {
    let pixels = worked(&bounds);
    let left = limit.checked_sub(pixels)?;
    Some(pixels + lines(shape, bounds, left, out)?)
}

/// Appends the lines that cover what `shape` does of `bounds`, at least one of
/// the pixels it may cover, to `out`, in raster units from their corner, and
/// counts the [`line_work`] of each but horizontal ones, which cover nothing;
/// `None` once that passes `limit`. O(p + min(l, limit)) for p points and l
/// lines.
pub(super) fn lines(shape: &Shape, bounds: Bounds, limit: u64, out: &mut Vec<Line>) -> Option<u64> {
    let factor = if shape.supersample {
        SUPERSAMPLE as i32
    } else {
        1
    };
    if bounds == shape.pixels() {
        // No edge leaves the bounds.
        let corner = [bounds.x0 * UNIT, bounds.y0 * UNIT];
        let start = out.len();
        if let Some(work) = shape.polygons.lines_within(corner, factor, out, limit) {
            let level = out[start..].iter().filter(|line| line.y0 == line.y1);
            return Some(work - level.map(line_work).sum::<u64>());
        }
        out.truncate(start);
    }
    let factor = i64::from(factor);
    let unit = i64::from(UNIT) * factor;
    let [left, top] = [bounds.x0, bounds.y0].map(|v| i64::from(v) * unit);
    let sides = [bounds.width(), bounds.height()].map(|side| side as i64 * unit);
    let at = |[x, y]: [i32; 2]| [i64::from(x) * factor - left, i64::from(y) * factor - top];
    let mut work = 0;
    for contour in shape.polygons.contours() {
        let Some(&last) = contour.last() else {
            continue;
        };
        let mut from = at(last);
        for &point in contour {
            let to = at(point);
            work += push_line_within(out, from, to, sides);
            if work > limit {
                return None;
            }
            from = to;
        }
    }
    Some(work)
}

/// A group while its ops are read.
struct Extent<'a> {
    group: &'a Group,
    /// The pixels its clip may cover, every one without a clip.
    clip: Bounds,
    /// The pixels its finished content may paint, and its mask, when it
    /// has one.
    content: Bounds,
    mask: Option<Bounds>,
    /// The pixels the layer below may hold as the group closes.
    backdrop: Bounds,
}

impl Extent<'_> {
    /// Its layer, opened at the step `start` in the layer `below`. O(p + i)
    /// for its filter's p primitives and their i inputs.
    fn open(&self, below: &Open, start: usize) -> Open {
        let mode = self.group.mode;
        let clipped = |bounds: Bounds| bounds.intersect(&self.clip);
        // Where its result composites, and the pixels its shapes rasterise in
        // for that.
        let (mut within, mut frame) = (Bounds::ALL, clipped(below.frame));
        if let Some(filter) = &self.group.filter {
            within = Bounds::new(filter.region);
            frame = Bounds::new(filter.source(frame.edges()));
        }
        let ink = self.content.intersect(&frame);
        let result = match &self.group.filter {
            Some(filter) => filter.ink(ink),
            None => ink,
        };
        let changes = if mode.keeps_backdrop() {
            result
        } else {
            result.union(&self.backdrop)
        };
        let mut region = clipped(below.window).intersect(&within).intersect(&changes);
        if let Some(mask) = &self.mask {
            region = region.intersect(mask);
        }
        // Where the composite reads its content.
        let read = match reads_source(mode, self.backdrop) {
            Some(backdrop) => region.intersect(&backdrop),
            None => region,
        };
        let (window, spans) = match &self.group.filter {
            Some(filter) => {
                let spans = filter.spans(ink, read);
                (spans.source, spans)
            }
            None => (ink.intersect(&read), Spans::default()),
        };
        let clip = self.group.clip.as_ref();
        let joins = mode == Mode::SourceOver
            && self.group.opacity >= 1.0
            && self.group.filter.is_none()
            && self.mask.is_none()
            && clip.is_none_or(|clip| clip.surrounds(window.edges().map(f64::from)))
            && window.intersect(&self.backdrop).is_empty();
        Open {
            start,
            frame,
            window,
            region,
            spans,
            mask: None,
            joins,
        }
    }
}

/// A layer whose ops are being read.
struct Reading {
    /// Its group, `None` for the picture's own.
    group: Option<usize>,
    frame: Bounds,
    /// The pixels the ops so far may paint.
    ink: Bounds,
}

/// The pixels a composite of `source` onto `backdrop`, each other than
/// transparent only within these pixels, may leave other than transparent
/// where it takes full effect. O(1).
pub(super) fn painted(mode: Mode, source: Bounds, backdrop: Bounds) -> Bounds {
    match mode {
        Mode::Clear => Bounds::EMPTY,
        Mode::Source | Mode::SourceOut | Mode::DestinationAtop => source,
        Mode::Destination | Mode::DestinationOut | Mode::SourceAtop => backdrop,
        Mode::SourceIn | Mode::DestinationIn => source.intersect(&backdrop),
        _ => source.union(&backdrop),
    }
}

/// The pixels where a composite onto a layer holding `backdrop` reads its
/// source: everywhere when `None`. O(1).
fn reads_source(mode: Mode, backdrop: Bounds) -> Option<Bounds> {
    match mode {
        Mode::Clear | Mode::Destination => Some(Bounds::EMPTY),
        Mode::SourceIn | Mode::DestinationIn | Mode::SourceAtop | Mode::DestinationOut => {
            Some(backdrop)
        }
        _ => None,
    }
}

/// The pixels each of `ops` may cover: its shape's, a fill's or a group's
/// clip's, or every one without a shape. O(n + p) for n ops and their
/// shapes' p points.
pub(super) fn shapes(ops: &[Op]) -> Vec<Bounds> {
    let pixels = |op: &Op| match op {
        Op::Fill {
            shape: Some(shape), ..
        }
        | Op::Push(Group {
            clip: Some(shape), ..
        }) => shape.pixels(),
        _ => Bounds::ALL,
    };
    ops.iter().map(pixels).collect()
}

/// What each group of `ops`, whose shapes may cover the pixels `shapes`,
/// drawn into the pixels `area`, may paint, up to the first unbalanced op.
/// O(n + f) for n ops and their filters' f primitives' inputs.
fn extents<'a>(ops: &'a [Op], shapes: &[Bounds], area: Bounds) -> Vec<Extent<'a>> {
    let mut extents: Vec<Extent> = Vec::new();
    let mut layers = vec![Reading {
        group: None,
        frame: area,
        ink: Bounds::EMPTY,
    }];
    for (op, &pixels) in ops.iter().zip(shapes) {
        let Some(top) = layers.last_mut() else {
            break;
        };
        match op {
            Op::Fill { .. } => top.ink = top.ink.union(&pixels.intersect(&top.frame)),
            Op::Push(group) => {
                let frame = match &group.filter {
                    Some(filter) => Bounds::new(filter.region),
                    None => top.frame.intersect(&pixels),
                };
                layers.push(Reading {
                    group: Some(extents.len()),
                    frame,
                    ink: Bounds::EMPTY,
                });
                extents.push(Extent {
                    group,
                    clip: pixels,
                    content: Bounds::EMPTY,
                    mask: None,
                    backdrop: Bounds::EMPTY,
                });
            }
            Op::Mask(_) => {
                let Some(extent) = top.group.map(|group| &mut extents[group]) else {
                    break;
                };
                if extent.mask.is_some() {
                    break;
                }
                extent.content = top.ink;
                extent.mask = Some(Bounds::EMPTY);
                top.ink = Bounds::EMPTY;
            }
            Op::Pop => {
                let Some(group) = top.group else {
                    break;
                };
                let (frame, ink) = (top.frame, top.ink);
                layers.pop();
                let Some(below) = layers.last_mut() else {
                    break;
                };
                let extent = &mut extents[group];
                extent.backdrop = below.ink;
                let mut effect = frame.intersect(&extent.clip);
                match &mut extent.mask {
                    Some(mask) => {
                        *mask = ink;
                        effect = effect.intersect(&ink);
                    }
                    None => extent.content = ink,
                }
                let result = match &extent.group.filter {
                    Some(filter) => filter.ink(extent.content),
                    None => extent.content,
                };
                let mode = extent.group.mode;
                let painted = painted(mode, result.intersect(&effect), below.ink);
                // A clip or mask blends toward the backdrop, which stays
                // where the composite does not reach.
                let whole = extent.group.clip.is_none() && extent.mask.is_none();
                below.ink = if whole && frame.intersect(&below.ink) == below.ink {
                    painted
                } else {
                    painted.union(&below.ink)
                };
            }
        }
    }
    extents
}

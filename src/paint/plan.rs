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

use super::canvas::{Canvas, Layer};
use super::filter::Spans;
use super::gradient::Shader;
use super::pixels::{Plane, worked};
use super::{
    BAND, Bounds, Error, Group, MAX_DEPTH, MEMORY, MaskKind, Mode, Op, Pixel, Shape, Space,
    Surface, WIDEST, image_memory, max_fill_work,
};

/// The pixel operations that reading an op or a filter primitive once counts,
/// a template choice: each then takes 8 to 89 instructions.
const READING: u64 = 32;

/// Those that preparing a stop of a gradient counts: 135 instructions, and up
/// to 592 of 60.000 stops out of order.
const STOP: u64 = 8;

/// The tallest pixels a shape rasterises in, as its units count in an `i32`.
const TALLEST: usize = 1 << 20;

/// One step of drawing a picture.
#[derive(Debug)]
pub(super) enum Step<'a> {
    /// Composites a paint onto the top layer over `region`, or the part of
    /// it `shape` covers.
    Fill {
        region: Bounds,
        shape: Option<&'a Shape>,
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
    pub clip: Option<&'a Shape>,
    pub mask: Option<MaskKind>,
    /// The pixels its filter's images hold.
    pub spans: Spans,
}

/// Rows of a picture ready to draw.
#[derive(Debug)]
pub(super) struct Plan<'a> {
    pub part: Bounds,
    /// The rows it draws at once: [`BAND`], but all where a filter reads
    /// others or images take turns.
    pub height: usize,
    pub steps: Vec<Step<'a>>,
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
    /// images: those that need more take turns. O(n + p + f) for n ops, their
    /// shapes' p points, and their filters' f primitives' inputs.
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
                    let counted = u64::from(shape.is_some());
                    if let Some(shape) = shape {
                        self.cover(shape, region)?;
                    }
                    self.canvas
                        .spend(worked(&region) * (shader.work() - counted))?;
                    self.canvas.top()?;
                    self.plan.steps.push(Step::Fill {
                        region,
                        shape: shape.as_ref(),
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
                    layers.push((Some(group), open));
                }
                Op::Mask(kind) => {
                    if group.is_none() || top.mask.is_some() {
                        return Err(Error::Unbalanced);
                    }
                    (top.mask, top.window) = (Some(*kind), top.region);
                    self.layer(top.region, top.region)?;
                }
                Op::Pop => {
                    let Some((Some(group), open)) = layers.pop() else {
                        return Err(Error::Unbalanced);
                    };
                    self.close(group, open)?;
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

    /// Plans the composite of `group`, or drops its steps where it changes
    /// nothing used. O(p) for its clip's p points.
    fn close(&mut self, group: &'a Group, open: Open) -> Result<(), Error> {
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
        if let Some(clip) = &group.clip {
            self.cover(clip, region)?;
        }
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
            clip: group.clip.as_ref(),
            mask: open.mask,
            spans: open.spans,
        })));
        Ok(())
    }

    /// Charges what covering the pixels `region` with `shape` takes:
    /// [`Error::Fill`] where that passes [`max_fill_work`], else
    /// [`Error::Work`] past the picture's limit. O(p) for its p points.
    fn cover(&mut self, shape: &Shape, region: Bounds) -> Result<(), Error> {
        if region.width() > WIDEST as usize || region.height() > TALLEST {
            return Err(Error::Size);
        }
        let work = coverage_work(shape, region);
        if work > max_fill_work(self.size) {
            return Err(Error::Fill);
        }
        // Each band after the first goes through all of its points again.
        let again = shape.polylines().points.len() * (region.height() / BAND);
        self.canvas.spend(work + again as u64)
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
        let points = shape.map_or(0, |shape| shape.polylines().points.len());
        let (primitives, inputs) = filter.map_or((0, 0), |f| (f.primitives.len(), f.inputs()));
        READING * (1 + primitives as u64) + STOP * stops as u64 + (points + inputs) as u64
    };
    ops.iter().map(read).sum()
}

/// The most fill work any fill or clip of `ops` takes within the pixels
/// `area`, each as a layer over all of them draws it. O(n + p) for n ops and
/// their shapes' p points.
pub(super) fn fill_work(ops: &[Op], area: Bounds) -> u64 {
    let work = |op: &Op| match op {
        Op::Fill {
            shape: Some(shape), ..
        }
        | Op::Push(Group {
            clip: Some(shape), ..
        }) => coverage_work(shape, Bounds::of(shape.pixels()).intersect(&area)),
        _ => 0,
    };
    ops.iter().map(work).max().unwrap_or(0)
}

/// The work of covering the pixels `region`, which `shape` may cover: one for
/// each of whole blocks, and walking its lines there ([`Shape::walk`]). O(p)
/// for its p points.
fn coverage_work(shape: &Shape, region: Bounds) -> u64 {
    worked(&region) + shape.walk(&region.raster())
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
        }) => Bounds::of(shape.pixels()),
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

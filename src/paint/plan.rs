//! What drawing a picture takes, found before any of it is drawn: the
//! steps, the pixels each works on, and its work.
//!
//! A layer holds only the pixels where its finished content may be other
//! than transparent and the layers below it, down to the picture, use it.
//! It reads as transparent past them, and since every step but a filter
//! works on each pixel alone, those it holds come out as they would in a
//! layer over the whole picture. A group that composites as its content would
//! without it, alone over pixels nothing has painted, has no layer: its content
//! draws into the one below. What a filter reads has none either: the steps that
//! draw it are a [`Scene`] of their own, whose rows the filter asks for as it goes.

use super::filter::Flow;
use super::gradient::Shader;
use super::pixels::worked;
use super::tiles::Tiles;
use super::{
    BAND, Bounds, Error, Group, MEMORY, MaskKind, Mode, Op, Pixel, Shape, Space, Surface, WIDEST,
    Work, image_memory,
};

/// The pixel operations that reading an op or a filter primitive once counts,
/// a template choice: each then takes 7 to 116 instructions.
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
    /// What gives its content, where that is no layer of its own.
    pub filtered: Option<Filtered<'a>>,
}

/// A group's content through its filter.
#[derive(Debug)]
pub(super) struct Filtered<'a> {
    pub flow: Flow<'a>,
    /// What draws the image that the filter reads.
    pub content: Scene<'a>,
    /// Its place among those of the scene.
    pub at: usize,
}

/// Steps that draw on a surface of their own: a picture's, or the image that a filter
/// reads.
#[derive(Debug)]
pub(super) struct Scene<'a> {
    /// Its pixels.
    pub window: Bounds,
    /// Whether it draws all of its rows at once, one filter after another, or a band of
    /// them at a time, with all filters that reach it at work.
    pub whole: bool,
    pub steps: Vec<Step<'a>>,
    /// How many of its groups have a filter's result.
    pub filters: usize,
    /// Whether every step is a direct solid or gradient fill with no groups,
    /// filters, or image paints.
    pub direct: bool,
}

/// Rows of a picture ready to draw.
#[derive(Debug)]
pub(super) struct Plan<'a> {
    pub scene: Scene<'a>,
    /// The bytes that count in [`MEMORY`] while it draws.
    pub bytes: u64,
    /// Those that its encoded images may take, decoded.
    pub room: u64,
}

/// A plan being made.
struct Planner<'a, 'b> {
    space: Space,
    work: &'b mut Work,
    /// Whether encoded images take turns, so that all rows draw at once.
    turns: bool,
    /// Maximum open group depth allowed in this plan.
    max_depth: usize,
    /// The picture's own, and those of the groups around the next op that have filters.
    scenes: Vec<Draft<'a>>,
}

/// Bytes that a scene drawn in bands takes, and one drawn whole.
type Bytes = [u64; 2];

/// A [`Scene`] being planned.
struct Draft<'a> {
    window: Bounds,
    steps: Vec<Step<'a>>,
    /// The windows of its open layers, and whether something has drawn in each, which
    /// then has its pixels.
    layers: Vec<(Bounds, bool)>,
    /// What the layers take, and the most that they have, with a filter where it draws
    /// whole.
    live: Bytes,
    peak: Bytes,
    /// The rows that each group with a filter composites, and what the filter takes.
    filters: Vec<(Bounds, u64)>,
}

/// A layer whose ops are being planned: the picture's own, or a group's.
#[derive(Default)]
struct Open<'a> {
    /// Its first step.
    start: usize,
    /// What the clips of its group and those around it leave of the picture,
    /// or what the filter of its group reads of that.
    frame: Bounds,
    /// The pixels it holds.
    window: Bounds,
    /// The pixels its composite may change and the layers below use.
    region: Bounds,
    /// What the filter of its group does, until its content is planned; then with that,
    /// and the bytes that both take.
    flow: Option<Flow<'a>>,
    filtered: Option<(Filtered<'a>, u64)>,
    /// Its mask's kind, once its ops draw its mask.
    mask: Option<MaskKind>,
    /// Whether its content draws into the layer below.
    joins: bool,
}

impl<'a> Plan<'a> {
    /// The plan of drawing the rows `part` of `surface` by `ops`, whose pixel
    /// operations it takes from `work`, with room for `encoded` bytes of its encoded
    /// images: those that need more take turns. It draws in bands where those fit
    /// [`MEMORY`], or need no more than all rows at once. O(n + p + f log f) for n ops,
    /// their shapes' p pieces, and their filters' f primitives and inputs.
    pub fn new(
        ops: &'a [Op],
        surface: &Surface,
        part: Bounds,
        encoded: u64,
        work: &mut Work,
    ) -> Result<Plan<'a>, Error> {
        let mut planner = Planner {
            space: surface.space,
            work,
            turns: encoded < surface.encoded.all,
            max_depth: surface.max_depth,
            scenes: vec![Draft::new(part, ops.len())],
        };
        planner.read(ops, surface)?;
        let turns = planner.turns;
        let draft = planner.scenes.pop().expect("the picture's own");
        // What images take past what they may beside [`MEMORY`] counts in it.
        let (drawn, beside) = (surface.drawn, image_memory(surface.size));
        let room = encoded.max(beside.saturating_sub(drawn));
        let own = [false, true].map(|whole| {
            let counted = rows(part, whole).area().saturating_sub(surface.uncounted);
            counted * size_of::<Pixel>() as u64 + surface.base_bytes + drawn + room - beside
        });
        let (scene, bytes) = draft.scene(own, |[bands, whole]| turns || bands > MEMORY.max(whole));
        Ok(Plan {
            scene,
            bytes,
            room: room + MEMORY.saturating_sub(bytes),
        })
    }
}

/// The rows of `window` that a layer of a scene holds at once, if it starts with a
/// band. O(1).
fn rows(window: Bounds, whole: bool) -> Bounds {
    let most = if whole { i32::MAX } else { BAND as i32 };
    Bounds {
        y1: window.y1.min(window.y0.saturating_add(most)),
        ..window
    }
}

impl<'a> Draft<'a> {
    /// One of `window` without steps, with room for `steps`. O(1).
    fn new(window: Bounds, steps: usize) -> Draft<'a> {
        Draft {
            window,
            steps: Vec::with_capacity(steps),
            layers: Vec::new(),
            live: [0; 2],
            peak: [0; 2],
            filters: Vec::new(),
        }
    }

    /// Counts the top layer's pixels as something draws in it, but its own surface's.
    /// O(1).
    fn draws(&mut self) {
        if let Some((window, drawn)) = self.layers.last_mut()
            && !std::mem::replace(drawn, true)
        {
            for (i, whole) in [false, true].into_iter().enumerate() {
                self.live[i] = self.live[i].saturating_add(Tiles::bytes(&rows(*window, whole)));
                self.peak[i] = self.peak[i].max(self.live[i]);
            }
        }
    }

    /// Closes the top layer. O(1).
    fn close(&mut self) {
        if let Some((window, true)) = self.layers.pop() {
            for (i, whole) in [false, true].into_iter().enumerate() {
                self.live[i] = self.live[i].saturating_sub(Tiles::bytes(&rows(window, whole)));
            }
        }
    }

    /// The scene, whose surface takes `own`, drawn whole where `whole` says so of what
    /// it takes; and what it takes then. O(f log f) for the f filters in it.
    fn scene(self, own: Bytes, whole: impl Fn(Bytes) -> bool) -> (Scene<'a>, u64) {
        let [bands, all] = self.peak;
        let bytes = [
            own[0].saturating_add(bands).saturating_add(self.together()),
            own[1].saturating_add(all),
        ];
        let whole = whole(bytes);
        let direct = self.filters.is_empty()
            && self.steps.iter().all(|step| {
                matches!(
                    step,
                    Step::Fill {
                        shader: Shader::Solid(_) | Shader::Gradient(_),
                        ..
                    }
                )
            });
        let scene = Scene {
            window: self.window,
            whole,
            steps: self.steps,
            filters: self.filters.len(),
            direct,
        };
        (scene, bytes[usize::from(whole)])
    }

    /// The most bytes that the filters at work in one band take. O(f log f) for f
    /// filters.
    fn together(&self) -> u64 {
        if self.filters.len() < 2 {
            return self.filters.iter().map(|(_, bytes)| bytes).sum();
        }
        // What starts with each band, and what has ended before it. Bands may lie
        // otherwise than from the first row on, so each reaches one further.
        let y0 = i64::from(self.window.y0);
        let band = |y: i32| (i64::from(y) - y0).max(0) / BAND as i64;
        let mut events = Vec::with_capacity(self.filters.len() * 2);
        for (rows, bytes) in &self.filters {
            if rows.is_empty() {
                continue;
            }
            events.push((band(rows.y0), true, *bytes));
            events.push((band(rows.y1 - 1) + 2, false, *bytes));
        }
        // At one band, endings drop before starts count.
        events.sort_unstable_by_key(|&(at, starts, _)| (at, starts));
        let (mut most, mut sum) = (0_u64, 0_u64);
        for (_, starts, bytes) in events {
            if starts {
                sum = sum.saturating_add(bytes);
                most = most.max(sum);
            } else {
                sum = sum.saturating_sub(bytes);
            }
        }
        most
    }
}

impl<'a> Planner<'a, '_> {
    /// The scene that the next step belongs to. O(1).
    fn scene(&mut self) -> &mut Draft<'a> {
        self.scenes.last_mut().expect("the picture's own")
    }

    /// Adds the steps that draw `ops` on `surface`. O(as for [`Plan::new`]).
    fn read(&mut self, ops: &'a [Op], surface: &Surface) -> Result<(), Error> {
        let part = self.scene().window;
        self.work.spend(worked(&part))?;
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
                    let shape = self.cover(shape.as_ref(), region)?;
                    let counted = u64::from(shape.is_some());
                    (self.work).spend(worked(&region) * (shader.work() - counted))?;
                    self.scene().draws();
                    self.scene().steps.push(Step::Fill {
                        region,
                        shape,
                        shader,
                    });
                }
                Op::Push(group) => {
                    if depth > self.max_depth {
                        return Err(Error::Depth);
                    }
                    let extent = groups.next().ok_or(Error::Unbalanced)?;
                    let (open, taken) = extent.open(top, self.scene().steps.len(), self.space);
                    self.work.spend(taken)?;
                    if open.flow.is_some() {
                        self.work.spend(worked(&open.window))?;
                        self.scenes.push(Draft::new(open.window, 1));
                    } else if !open.joins {
                        self.layer(open.window, open.region)?;
                    }
                    layers.push((Some(group), open));
                }
                Op::Mask(kind) => {
                    if group.is_none() || top.mask.is_some() {
                        return Err(Error::Unbalanced);
                    }
                    self.finish(top);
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
        let scene = self.scene();
        scene.layers.push((window, false));
        scene.steps.push(Step::Layer { window, region });
        self.work.spend(worked(&window))
    }

    /// Ends the scene that draws the content of `open` for its filter, if it has one,
    /// which draws all its rows at once where that takes less. O(as for
    /// [`Draft::scene`]).
    fn finish(&mut self, open: &mut Open<'a>) {
        let Some(flow) = open.flow.take() else {
            return;
        };
        let draft = self.scenes.pop().expect("the content's");
        let own = [false, true].map(|whole| {
            let mut bytes = flow.bytes(whole);
            // When a split flow runs a second `late_content` cursor alongside
            // `content`, account for nested filters inside the late cursor too.
            if !whole && flow.is_split() && !draft.filters.is_empty() {
                bytes = bytes
                    .saturating_add(draft.peak[0])
                    .saturating_add(draft.together());
            }
            bytes
        });
        let turns = self.turns;
        let (content, bytes) = draft.scene(own, |[bands, whole]| turns || whole < bands);
        let at = self.scene().filters.len();
        open.filtered = Some((Filtered { flow, content, at }, bytes));
    }

    /// Plans the composite of `group`, or drops its steps where it changes
    /// nothing used. O(p) for its clip's p pieces, and as for [`Draft::scene`].
    fn close(&mut self, group: &'a Group, mut open: Open<'a>) -> Result<(), Error> {
        if open.joins {
            return Ok(());
        }
        self.finish(&mut open);
        let region = open.region;
        let scene = self.scene();
        if let Some((_, bytes)) = &open.filtered {
            scene.filters.push((region, *bytes));
            scene.peak[1] = scene.peak[1].max(scene.live[1].saturating_add(*bytes));
        } else {
            scene.close();
        }
        if open.mask.is_some() {
            scene.close();
        }
        // Its layers then hold no pixels either.
        if region.is_empty() {
            scene.steps.truncate(open.start);
            return Ok(());
        }
        let clip = self.cover(group.clip.as_ref(), region)?;
        (self.work).spend(worked(&region).saturating_mul(group.mode.work()))?;
        let composite = Composite {
            group,
            region,
            clip,
            mask: open.mask,
            filtered: open.filtered.map(|(filtered, _)| filtered),
        };
        let scene = self.scene();
        scene.draws();
        scene.steps.push(Step::Composite(Box::new(composite)));
        Ok(())
    }

    /// What of `shape` the pixels `region` draw through, what covering them
    /// with it takes charged, or [`Error::Work`] past the picture's limit: none
    /// where it covers them all whole. O(p) for its p pieces.
    fn cover(
        &mut self,
        shape: Option<&'a Shape>,
        region: Bounds,
    ) -> Result<Option<&'a Shape>, Error> {
        let whole = region.edges().map(f64::from);
        let Some(shape) = shape.filter(|shape| !shape.surrounds(whole)) else {
            return Ok(None);
        };
        if region.width() > WIDEST as usize || region.height() > TALLEST {
            return Err(Error::Size);
        }
        // Each pixel of whole blocks, the shape's work, and, as each band
        // after the first goes through all of its pieces again, by eights.
        let again = shape.size() / 8 * (region.height() / BAND);
        let work = shape.work(&region.raster());
        self.work.spend(worked(&region) + work + again as u64)?;
        Ok(Some(shape))
    }
}

/// The pixel operations that reading `ops` once counts: [`READING`] for each
/// and for each primitive of their filters, [`STOP`] for each stop of their
/// gradients, and one for each piece of their shapes and input of the
/// primitives. O(n + f) for n ops and their filters' f primitives' inputs.
pub(super) fn reading(ops: &[Op]) -> u64 {
    let read = |op: &Op| {
        let (shape, stops, filter) = match op {
            Op::Fill { shape, paint } => (shape.as_ref(), paint.stops(), None),
            Op::Push(group) => (group.clip.as_ref(), 0, group.filter.as_ref()),
            Op::Mask(_) | Op::Pop => (None, 0, None),
        };
        let pieces = shape.map_or(0, Shape::size);
        let (primitives, inputs) = filter.map_or((0, 0), |f| (f.primitives.len(), f.inputs()));
        READING * (1 + primitives as u64) + STOP * stops as u64 + (pieces + inputs) as u64
    };
    ops.iter().map(read).sum()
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

impl<'a> Extent<'a> {
    /// Its layer, opened at the step `start` in the layer `below` of a picture in
    /// `space`, and the pixel operations that its filter takes. O(p + i) for its
    /// filter's p primitives and their i inputs.
    fn open(&self, below: &Open, start: usize, space: Space) -> (Open<'a>, u64) {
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
        let (mut window, mut flow, mut taken) = (ink.intersect(&read), None, 0);
        if let Some(filter) = &self.group.filter {
            window = Bounds::EMPTY;
            if !region.is_empty() {
                (flow, taken) = Flow::new(filter, &filter.spans(ink, read), space);
            }
            if let Some(flow) = &flow {
                window = flow.source();
            }
        }
        let clip = self.group.clip.as_ref();
        let joins = mode == Mode::SourceOver
            && self.group.opacity >= 1.0
            && self.group.filter.is_none()
            && self.mask.is_none()
            && clip.is_none_or(|clip| clip.surrounds(window.edges().map(f64::from)))
            && window.intersect(&self.backdrop).is_empty();
        let open = Open {
            start,
            frame,
            window,
            region,
            flow,
            joins,
            ..Open::default()
        };
        (open, taken)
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
/// shapes' p pieces.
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

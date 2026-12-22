//! The pixels each group of a picture works on: the windows its layers
//! hold.
//!
//! A layer holds only the pixels where its finished content may be other
//! than transparent and the layers below it, down to the picture, use it.
//! It reads as transparent past them, and since every op but a filter
//! works on each pixel alone, those it holds come out as they would in a
//! layer over the whole picture. What a filter reads around a pixel is in
//! its [`Spans`].
//!
//! A shape rasterises within its layer's frame, the pixels its group's
//! clip and those around it leave, which holds the layer's window: cut to
//! the window, lines crossing its left side would round differently
//! ([`super::clip_edge`]).

use super::filter::Spans;
use super::{Bounds, Group, Mode, Op, Pixel};

/// The pixels one group works on.
#[derive(Clone, Debug)]
pub(super) struct Window {
    /// Where its content's shapes rasterise.
    pub frame: Bounds,
    /// The pixels its content's layer holds.
    pub content: Bounds,
    /// The pixels its composite may change and the layers below use, which
    /// its clip's coverage and its mask's layer hold.
    pub effect: Bounds,
    /// The pixels its filter's images hold.
    pub spans: Spans,
}

/// What a group may paint, whichever pixels of the picture are drawn.
#[derive(Debug)]
pub(super) struct Extent<'a> {
    group: &'a Group,
    /// The group whose content or, when set, whose mask holds it.
    parent: Option<(usize, bool)>,
    /// The pixels its clip may cover, every one without a clip.
    clip: Bounds,
    /// The pixels its finished content may paint, and its mask, when it
    /// has one.
    content: Bounds,
    mask: Option<Bounds>,
    /// The pixels the layer below may hold as the group closes.
    backdrop: Bounds,
}

/// A layer whose ops are being read.
struct Open {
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
        _ => Bounds::new([i32::MIN, i32::MIN, i32::MAX, i32::MAX]),
    };
    ops.iter().map(pixels).collect()
}

/// The windows of the groups of a picture of the pixels `area`, which paint
/// `extents` ([`extents`]), where its pixels `part` are drawn at `size`.
/// O(g + f) for g groups and their filters' f primitives' inputs.
pub(super) fn windows(extents: &[Extent], area: Bounds, part: Bounds, size: f32) -> Vec<Window> {
    let mut windows: Vec<Window> = Vec::with_capacity(extents.len());
    for extent in extents {
        // The pixels of the layer below, and those of them it uses.
        let (around, used) = match extent.parent {
            None => (area, part),
            Some((parent, masks)) => {
                let parent = &windows[parent];
                let used = if masks { parent.effect } else { parent.content };
                (parent.frame, used)
            }
        };
        let mode = extent.group.mode;
        let clipped = |bounds: Bounds| bounds.intersect(&extent.clip);
        let frame = match &extent.group.filter {
            Some(filter) => {
                let frame = Bounds::new(filter.frame(used.edges(), size));
                // Nothing of it draws where its clip misses all of it.
                if clipped(frame).is_empty() {
                    Bounds::EMPTY
                } else {
                    frame
                }
            }
            None => clipped(around),
        };
        let mut effect = clipped(used).intersect(&frame);
        if let Some(mask) = &extent.mask {
            effect = effect.intersect(mask);
        }
        // Where the composite reads its content.
        let read = match reads_source(mode, extent.backdrop) {
            Some(backdrop) => effect.intersect(&backdrop),
            None => effect,
        };
        let ink = extent.content.intersect(&frame);
        let (content, result, spans) = match &extent.group.filter {
            Some(filter) => {
                let spans = filter.spans(ink, read, frame);
                (spans.source, spans.result(), spans)
            }
            None => {
                let content = ink.intersect(&read);
                (content, content, Spans::default())
            }
        };
        if mode.passes_backdrop() {
            effect = result;
        }
        windows.push(Window {
            frame,
            content,
            effect,
            spans,
        });
    }
    windows
}

/// The most bytes that the layers, masks, and clips of groups painting
/// `extents` take in `windows`, all at once; `None` where a filter adds its
/// images to them. O(g) for g groups.
pub(super) fn bytes(extents: &[Extent], windows: &[Window]) -> Option<u64> {
    let pixel = size_of::<Pixel>() as u64;
    let mut groups = extents.iter().zip(windows);
    groups.try_fold(0, |sum, (extent, window)| {
        let bytes = window.content.area() * pixel + window.effect.area() * (pixel + 1);
        extent.group.filter.is_none().then_some(sum + bytes)
    })
}

/// What each group of `ops`, whose shapes may cover the pixels `shapes`
/// ([`shapes`]), drawn into the pixels `area`, may paint, in the order
/// their pushes come, up to the first unbalanced op. O(n + f) for n ops and
/// their filters' f primitives' inputs.
pub(super) fn extents<'a>(ops: &'a [Op], shapes: &[Bounds], area: Bounds) -> Vec<Extent<'a>> {
    let mut extents: Vec<Extent> = Vec::new();
    let mut layers = vec![Open {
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
                let parent = top
                    .group
                    .map(|parent| (parent, extents[parent].mask.is_some()));
                layers.push(Open {
                    group: Some(extents.len()),
                    frame,
                    ink: Bounds::EMPTY,
                });
                extents.push(Extent {
                    group,
                    parent,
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
                    Some(filter) => filter.ink(extent.content, frame),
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

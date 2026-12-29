//! `COLR` glyphs compiled to [paint pipeline](crate::paint) ops and drawn
//! in linear light (OpenType 1.9, COLR, "COLR version 1 rendering
//! algorithm").
//!
//! A base glyph in the BaseGlyphList draws its version 1 paint graph;
//! otherwise one with BaseGlyph records draws their version 0 layers, each
//! a glyph's outline filled with a palette colour. Paint coordinates are
//! font units, y upward, under the transforms of the graph and then the
//! glyph's scale and pen.
//!
//! The graph compiles as the chapter's algorithm renders it: a
//! `PaintColrLayers` draws its layers in order, source-over; a basic fill
//! fills its whole layer; a `PaintGlyph` draws its child in a group
//! clipped to the glyph's outline, or as one fill of the outline when the
//! child is a single fill; a transform composes with the current one; a
//! `PaintComposite` draws its backdrop in a group and composites its
//! source onto it in a nested group of its mode, an unknown mode being
//! `COMPOSITE_CLEAR`; a `PaintColrGlyph` draws the referenced glyph's
//! graph, clipped to that glyph's clip box when it has one, as the root's
//! clip box clips the whole glyph and as HarfBuzz, FreeType, and Skia do,
//! which the test fonts' nested clip boxes rely on. An upright clip box
//! around all the graph paints clips nothing: the edge pixels it shares
//! with an outline would take the coverage of both.
//!
//! A paint table that is malformed, of an unknown format, references a
//! missing glyph, layer, or base glyph, or is already on the path from the
//! root (a cycle) is ignored with its subgraph, and counts as bounded, as
//! the chapter's "Color glyphs as a directed acyclic graph" requires. The
//! graph nests at most [`MAX_DEPTH`] tables deep, visits at most
//! [`MAX_NODES`] paint tables, revisits included, compiles to at most
//! [`MAX_COMPILED`] bytes of ops, outlines, and pieces of shapes, and
//! spends at most [`MAX_DECODE_WORK`] on variation deltas and on loading,
//! and drawing outlines, and no more than its
//! picture may take at its size ([`paint::max_work`]), whose
//! drawing then takes the rest; passing a limit abandons the glyph with an
//! [`Error`], and it draws its monochrome outline.
//!
//! Without a clip box, a glyph draws only when its graph is bounded:
//! `PaintGlyph` is, basic fills are not, layers and transforms are when
//! their children are, a `PaintColrGlyph` when the referenced graph is or
//! that glyph has a clip box, and a `PaintComposite` per its mode,
//! `COMPOSITE_CLEAR` always, `SRC` and `SRC_OUT` by the source, `DEST`
//! and `DEST_OUT` by the backdrop, `SRC_IN` and `DEST_IN` when either
//! side is, and the rest when both are. The picture covers the pixels the
//! graph may paint, within the clip box when there is one.

use std::collections::HashMap;
use std::mem::size_of;
use std::ops::Range;

use super::{ColorPicture, Error, Rendered, Style};
use crate::face::{Face, FaceInstance, Scratch};
use crate::outline::{self, Command, IDENTITY};
use crate::paint::{
    self, Affine, Color, ColorLine, Extend, Group, Images, Interpolation, Linear, Mode, Op, Paint,
    Radial, Shape, Space, Stop, Sweep, Traced, Tracer, Within, multiply,
};
use crate::raster::edges::cut::fits_direct;
use crate::raster::edges::trace::{SavedTrace, TraceArena};
use crate::raster::{FillRule, Raster};
use crate::tables::Tag;
use crate::tables::colr::{self, ColorIndex, Colr, FOREGROUND};
use crate::tables::cpal::Cpal;

/// The deepest paint tables nest, the root at depth 1.
pub const MAX_DEPTH: usize = 64;

/// The most paint tables one glyph visits.
pub const MAX_NODES: u32 = 65_536;

/// The most bytes of ops, outline commands, pieces of shapes, and colour
/// stops one glyph compiles to: 64 MiB, as for an SVG document's picture.
/// The heaviest real one found, glyph 402 of Bitcount Grid Double Ink with
/// every axis at its maximum, takes 16 MiB at 900 px and 32 at 4.096.
pub const MAX_COMPILED: usize = 64 << 20;

/// The most decoding work one glyph may spend: each distinct glyph's
/// outline load, by its decoder work ([`Scratch::work`]) whether it
/// succeeds or fails, stopping once that passes what is left; on every
/// visit `CURVE` for each of its commands; and each varied field's delta, at the store's
/// most regions per delta set, charged before its paint table decodes,
/// with four for every clip-box lookup. 2²⁴: the most any glyph of Noto
/// Color Emoji's COLRv1 build, of googlefonts/color-fonts' noto,
/// noto_flags, twemoji, and test fonts, or of HarfBuzz's subset of
/// Bitcount Ink spends is 380.760 at 20 px per em and 3.447.148 at 4.096 px,
/// a fifth of the cap, both by the subset's. Below 64 px per em the picture's own limit
/// ([`paint::max_work`]) is the smaller, and the picture's drawing shares
/// it.
pub const MAX_DECODE_WORK: u64 = 1 << 24;

const COLR: Tag = Tag::new(b"COLR");
const CPAL: Tag = Tag::new(b"CPAL");

/// The composite mode of a `CompositeMode` value; an unknown value is
/// `COMPOSITE_CLEAR`. O(1).
pub fn mode(value: u8) -> Mode {
    const MODES: [Mode; 28] = [
        Mode::Clear,
        Mode::Source,
        Mode::Destination,
        Mode::SourceOver,
        Mode::DestinationOver,
        Mode::SourceIn,
        Mode::DestinationIn,
        Mode::SourceOut,
        Mode::DestinationOut,
        Mode::SourceAtop,
        Mode::DestinationAtop,
        Mode::Xor,
        Mode::Plus,
        Mode::Screen,
        Mode::Overlay,
        Mode::Darken,
        Mode::Lighten,
        Mode::ColorDodge,
        Mode::ColorBurn,
        Mode::HardLight,
        Mode::SoftLight,
        Mode::Difference,
        Mode::Exclusion,
        Mode::Multiply,
        Mode::Hue,
        Mode::Saturation,
        Mode::Color,
        Mode::Luminosity,
    ];
    MODES
        .get(usize::from(value))
        .copied()
        .unwrap_or(Mode::Clear)
}

/// The extend mode of an `Extend` value; an unknown value pads. O(1).
pub fn extend(value: u8) -> Extend {
    match value {
        1 => Extend::Repeat,
        2 => Extend::Reflect,
        _ => Extend::Pad,
    }
}

/// What a subgraph may paint, in device pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Extent {
    Empty,
    /// `[x0, y0, x1, y1]`.
    Rect([f64; 4]),
    Unbounded,
}

impl Extent {
    fn union(self, other: Extent) -> Extent {
        match (self, other) {
            (Extent::Unbounded, _) | (_, Extent::Unbounded) => Extent::Unbounded,
            (Extent::Empty, e) | (e, Extent::Empty) => e,
            (Extent::Rect(a), Extent::Rect(b)) => Extent::Rect([
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]),
        }
    }

    fn intersect(self, other: Extent) -> Extent {
        match (self, other) {
            (Extent::Empty, _) | (_, Extent::Empty) => Extent::Empty,
            (Extent::Unbounded, e) | (e, Extent::Unbounded) => e,
            (Extent::Rect(a), Extent::Rect(b)) => {
                let r = [
                    a[0].max(b[0]),
                    a[1].max(b[1]),
                    a[2].min(b[2]),
                    a[3].min(b[3]),
                ];
                if r[2] > r[0] && r[3] > r[1] {
                    Extent::Rect(r)
                } else {
                    Extent::Empty
                }
            }
        }
    }
}

/// Converts a COLR [`Extent`] into the painted extent passed to
/// [`paint::Stream::pop_group`]. O(1).
#[inline(always)]
fn extent_for_pop(extent: Extent) -> Option<[f64; 4]> {
    match extent {
        Extent::Empty => None,
        Extent::Rect(r) => Some(r),
        Extent::Unbounded => Some([f64::MIN, f64::MIN, f64::MAX, f64::MAX]),
    }
}

/// Draws the `COLR` presentation of `glyph` of `instance` in `style`,
/// preferring version 1 to version 0. O(r × a + i + v × (d + s × (k +
/// 1)) + c + n + o × p) for the store's r regions over a axes and i
/// variation data, v paint tables visited, d tables deep at most, s stops
/// per colour line, k regions per delta, c outline commands transformed,
/// n points sampled, o ops, and p pixels each covers, plus each distinct
/// glyph's outline load and each visit's union; the loads, the unions,
/// the deltas, c, and n stay within [`MAX_DECODE_WORK`] and the picture's
/// limit ([`paint::max_work`]), which the drawing shares.
pub fn render(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Rendered, Error> {
    if let Some(rendered) = render_streamed(instance, glyph, style, scratch)? {
        return Ok(rendered);
    }
    let Some(compiled) = compile(instance, glyph, style, scratch)? else {
        return Ok(Rendered::Absent);
    };
    let Some(area) = picture_area(compiled.extent, style) else {
        return Ok(Rendered::Nothing);
    };
    let (ops, work) = (&compiled.ops, compiled.picture_work(style));
    let picture = paint::prepare(ops, area, Space::Linear, style.size, work)?;
    let (drawer, paint) = scratch.paint_mut();
    let picture = picture.picture_with(Images::default(), drawer, paint);
    scratch.trim_drawer();
    Ok(Rendered::Picture(ColorPicture {
        picture: picture?,
        x: area.x,
        y: area.y,
        reads_foreground: compiled.reads_foreground,
    }))
}

/// Attempts direct streaming rendering of a bounded COLRv1 glyph (one with a
/// streamable clip box), returning `Ok(None)` when the glyph should take the
/// buffered `compile` + `paint::prepare` path. O(as for [`render`]).
fn render_streamed(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Option<Rendered>, Error> {
    let face = instance.face();
    let font = face.font();
    let (Some(colr), Some(cpal)) = (font.table(COLR), font.table(CPAL)) else {
        return Ok(None);
    };
    let (Ok(colr), Ok(cpal)) = (Colr::new(colr), Cpal::new(cpal)) else {
        return Ok(None);
    };
    let Some(root) = colr.base_paint(glyph) else {
        return Ok(None);
    };
    let scalars = match colr.store() {
        Some(store) if instance.coords().iter().any(|&c| c != 0) => {
            store.scalars(instance.coords())
        }
        _ => Vec::new(),
    };
    let Some(clip) = colr.clip_box(glyph, &scalars) else {
        return Ok(None);
    };
    let scale = f64::from(style.size) / f64::from(face.units_per_em());
    let transform = [
        scale,
        0.0,
        0.0,
        -scale,
        f64::from(style.phase[0]),
        f64::from(style.phase[1]),
    ];
    let corners = [
        [f64::from(clip[0]), f64::from(clip[1])],
        [f64::from(clip[2]), f64::from(clip[1])],
        [f64::from(clip[2]), f64::from(clip[3])],
        [f64::from(clip[0]), f64::from(clip[3])],
    ]
    .map(|p| paint::apply(&transform, p));
    if !corners.iter().flatten().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let clip_rect = corners
        .iter()
        .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| {
            [
                b[0].min(p[0]),
                b[1].min(p[1]),
                b[2].max(p[0]),
                b[3].max(p[1]),
            ]
        });
    let Some(clip_area) = picture_area(Extent::Rect(clip_rect), style) else {
        return Ok(None);
    };
    if clip_area.width == 0
        || clip_area.height == 0
        || clip_area.width > 32
        || clip_area.height > 32
    {
        return Ok(None);
    }
    let scalars_empty = scalars.is_empty();
    let (trace, commands, arena) = scratch.take_picture_buffers();
    let (mut drawer, mut paint_scratch) = scratch.take_paint_buffers();
    let mut stream = paint::Stream::with_scratch(
        clip_area,
        Space::Linear,
        style.size,
        &mut drawer,
        &mut paint_scratch,
    );
    let paint_limit = paint::max_work(style.size);
    let mut compiler = Compiler {
        instance,
        colr,
        cpal,
        scalars,
        palette: if style.palette < cpal.palettes() {
            style.palette
        } else {
            0
        },
        foreground: style.foreground,
        reads_foreground: false,
        scratch,
        ops: Vec::new(),
        nodes: 0,
        bytes: 0,
        path: [0; MAX_DEPTH],
        path_len: 0,
        outlines: Outlines::Small(Vec::new()),
        arena,
        commands,
        coord_limit: (u32::from(face.units_per_em()) * 16).max(65_535) as f32,
        tracer: Tracer::with_trace(trace),
        work: 0,
        limit: MAX_DECODE_WORK.min(paint_limit),
        delta_cost: match colr.store() {
            Some(store) if !scalars_empty => store.max_regions() as u64,
            _ => 0,
        },
        stream: Some((&mut stream, 0, paint_limit)),
    };
    let result = (|| -> Result<(Extent, Shape, Extent), Error> {
        compiler.spend(4 * compiler.delta_cost)?;
        let (clip_shape, clip_bounds) = compiler.rectangle(clip, &transform)?;
        let extent = compiler.node(root, transform, 1)?;
        Ok((extent, clip_shape, clip_bounds))
    })();
    let Compiler {
        scratch,
        reads_foreground,
        commands,
        tracer,
        arena,
        ..
    } = compiler;
    scratch.put_picture_buffers(tracer.into_trace(), commands, arena);
    let rendered = match result {
        Ok((extent, clip_shape, clip_bounds)) => {
            let final_extent = extent.intersect(clip_bounds);
            match picture_area(final_extent, style) {
                Some(area) => {
                    let root_clip = match extent {
                        Extent::Rect(painted) if clip_shape.surrounds(painted) => None,
                        _ => Some(&clip_shape),
                    };
                    let picture = stream.finish_sub(area, paint::Form::Linear, root_clip);
                    Ok(Some(Rendered::Picture(ColorPicture {
                        picture,
                        x: area.x,
                        y: area.y,
                        reads_foreground,
                    })))
                }
                None => {
                    drop(stream);
                    Ok(Some(Rendered::Nothing))
                }
            }
        }
        Err(err) => {
            drop(stream);
            Err(err)
        }
    };
    scratch.put_paint_buffers(drawer, paint_scratch);
    rendered
}

/// The device pixels of the picture of a glyph in `style` that covers
/// `extent` ([`paint::picture_area`]), `None` when it covers none or is
/// unbounded. O(1).
fn picture_area(extent: Extent, style: &Style) -> Option<Raster> {
    let Extent::Rect(painted) = extent else {
        return None;
    };
    let ([x, y], half) = (style.phase, style.size / 2.0);
    paint::picture_area(painted, [x + half, y - half].map(f64::from))
}

/// The pixel operations drawing the `COLR` presentation of `glyph` in
/// `style` takes, as [`render`] compiles and draws it, counted before it draws
/// ([`paint::prepare`]): 0 when it draws nothing, `None` when the face has none,
/// and the limit's [`Error`] when the compilation or the picture passes one.
/// O(as for [`render`]'s compilation and for [`paint::prepare`]).
pub fn picture_work(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Option<u64>, Error> {
    let Some(compiled) = compile(instance, glyph, style, scratch)? else {
        return Ok(None);
    };
    Ok(Some(match picture_area(compiled.extent, style) {
        Some(area) => {
            let work = compiled.picture_work(style);
            let picture = paint::prepare(&compiled.ops, area, Space::Linear, style.size, work)?;
            picture.work.spent
        }
        None => 0,
    }))
}

/// The face's `COLR` and `CPAL` tables, when both parse: a `COLR` table
/// without a `CPAL` table is ignored, as the COLR chapter requires. O(log
/// t) for t tables.
fn tables(face: &Face) -> Option<(Colr<'_>, Cpal<'_>)> {
    let font = face.font();
    let (colr, cpal) = (font.table(COLR)?, font.table(CPAL)?);
    Some((Colr::new(colr).ok()?, Cpal::new(cpal).ok()?))
}

/// Whether the face has a `COLR` table that draws: one that parses, with
/// its `CPAL`. O(t) for t tables.
pub fn has_table(face: &Face) -> bool {
    tables(face).is_some()
}

/// Whether `glyph` has a `COLR` presentation: a version 1 base paint or
/// version 0 layers, which [`render`] prefers in that order. O(t +
/// log b) for t tables and b base glyph records.
pub fn has_glyph(face: &Face, glyph: u16) -> bool {
    tables(face)
        .is_some_and(|(colr, _)| colr.base_paint(glyph).is_some() || colr.layers(glyph).is_some())
}

/// The decoding work compiling the `COLR` presentation of `glyph` in
/// `style` spends, as [`render`] compiles it, without drawing it: `None`
/// when the face has none, and the limit's [`Error`] when the compilation
/// passes one. O(as for [`render`], without the o × p of drawing).
pub fn decode_work(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Option<u64>, Error> {
    let compiled = compile(instance, glyph, style, scratch)?;
    Ok(compiled.map(|compiled| compiled.work))
}

/// A glyph's compiled paint graph: its ops, what they may paint, whether a
/// colour reference took the text colour, and the decoding work it spent.
struct Compiled {
    ops: Vec<Op>,
    extent: Extent,
    reads_foreground: bool,
    work: u64,
}

impl Compiled {
    /// The work of its picture in `style`, begun by compiling it. O(1).
    fn picture_work(&self, style: &Style) -> paint::Work {
        paint::Work {
            spent: self.work,
            ..paint::Work::new(style.size)
        }
    }
}

/// The paint graph of `glyph` compiled in `style`, `None` when the face
/// has no `COLR` presentation of it. O(as for [`render`], without the o × p
/// of drawing).
fn compile(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Option<Compiled>, Error> {
    let face = instance.face();
    let font = face.font();
    let (Some(colr), Some(cpal)) = (font.table(COLR), font.table(CPAL)) else {
        return Ok(None);
    };
    let (Ok(colr), Ok(cpal)) = (Colr::new(colr), Cpal::new(cpal)) else {
        return Ok(None);
    };
    let scalars = match colr.store() {
        Some(store) if instance.coords().iter().any(|&c| c != 0) => {
            store.scalars(instance.coords())
        }
        _ => Vec::new(),
    };
    let scale = f64::from(style.size) / f64::from(face.units_per_em());
    let transform = [
        scale,
        0.0,
        0.0,
        -scale,
        f64::from(style.phase[0]),
        f64::from(style.phase[1]),
    ];
    let scalars_empty = scalars.is_empty();
    let (trace, commands, arena) = scratch.take_picture_buffers();
    let mut compiler = Compiler {
        instance,
        colr,
        cpal,
        scalars,
        palette: if style.palette < cpal.palettes() {
            style.palette
        } else {
            0
        },
        foreground: style.foreground,
        reads_foreground: false,
        scratch,
        ops: Vec::new(),
        nodes: 0,
        bytes: 0,
        path: [0; MAX_DEPTH],
        path_len: 0,
        outlines: Outlines::Small(Vec::new()),
        arena,
        commands,
        coord_limit: (u32::from(face.units_per_em()) * 16).max(65_535) as f32,
        tracer: Tracer::with_trace(trace),
        work: 0,
        limit: MAX_DECODE_WORK.min(paint::max_work(style.size)),
        delta_cost: match colr.store() {
            Some(store) if !scalars_empty => store.max_regions() as u64,
            _ => 0,
        },
        stream: None,
    };
    let result = if let Some(root) = colr.base_paint(glyph) {
        compiler.colr_glyph(glyph, root, transform, 1).map(Some)
    } else if let Some((first, count)) = colr.layers(glyph) {
        compiler.layers_v0(first, count, transform)
    } else {
        Ok(None)
    };
    let Compiler {
        scratch,
        ops,
        reads_foreground,
        work,
        commands,
        tracer,
        arena,
        ..
    } = compiler;
    scratch.put_picture_buffers(tracer.into_trace(), commands, arena);
    let extent = result?;
    Ok(extent.map(|extent| Compiled {
        ops,
        extent,
        reads_foreground,
        work,
    }))
}

/// What a command of an outline counts as decoding work.
pub(super) const CURVE: u64 = 4;

/// A cached glyph entry: either a directly traced & numbered outline in
/// `TraceArena`, or raw `Command` range when coordinates exceeded the outline
/// limit or the face has custom CFF matrices.
#[derive(Clone)]
enum CachedOutline {
    Traced(SavedTrace),
    Commands(Range<usize>),
}

/// Loaded glyph outlines, kept inline in a small list up to 32 distinct glyphs
/// and promoted to a hash map for larger paint graphs.
enum Outlines {
    Small(Vec<(u16, Option<CachedOutline>)>),
    Map(HashMap<u16, Option<CachedOutline>>),
}

impl Outlines {
    /// Looks up a loaded glyph's cached outline. O(1) (at most 32 inline
    /// entries, hash map above).
    fn get(&self, glyph: u16) -> Option<Option<CachedOutline>> {
        match self {
            Outlines::Small(entries) => entries
                .iter()
                .find(|&&(g, _)| g == glyph)
                .map(|(_, r)| r.clone()),
            Outlines::Map(map) => map.get(&glyph).cloned(),
        }
    }

    /// Records a loaded glyph's cached outline, updating in place if present.
    /// O(1) amortised.
    fn insert(&mut self, glyph: u16, outline: Option<CachedOutline>) {
        match self {
            Outlines::Small(entries) => {
                if let Some((_, slot)) = entries.iter_mut().find(|(g, _)| *g == glyph) {
                    *slot = outline;
                } else if entries.len() < 32 {
                    entries.push((glyph, outline));
                } else {
                    let mut map = HashMap::with_capacity(entries.len() * 2);
                    for (g, r) in entries.drain(..) {
                        map.insert(g, r);
                    }
                    map.insert(glyph, outline);
                    *self = Outlines::Map(map);
                }
            }
            Outlines::Map(map) => {
                map.insert(glyph, outline);
            }
        }
    }
}

/// A glyph's compilation in progress.
struct Compiler<'a, 's, 'st, 'sc> {
    instance: &'a FaceInstance,
    colr: Colr<'a>,
    cpal: Cpal<'a>,
    /// The region scalars of the COLR store at the instance, empty at the
    /// default.
    scalars: Vec<f32>,
    palette: u16,
    foreground: Color,
    /// Whether a colour reference compiled so far took `foreground`.
    reads_foreground: bool,
    scratch: &'s mut Scratch,
    ops: Vec<Op>,
    nodes: u32,
    bytes: usize,
    /// The paint tables from the root to the current one.
    path: [usize; MAX_DEPTH],
    path_len: usize,
    /// Each glyph's outline loaded so far, `None` for one that fails.
    outlines: Outlines,
    arena: TraceArena,
    commands: Vec<Command>,
    coord_limit: f32,
    tracer: Tracer,
    /// The decoding work spent: outline loads, transforms, and variation deltas.
    work: u64,
    /// The most decoding work the glyph may spend: [`MAX_DECODE_WORK`],
    /// or its picture's limit at its size when that is smaller.
    limit: u64,
    /// The most one variation delta costs: the store's largest delta set's
    /// regions, 0 at the default.
    delta_cost: u64,
    /// Optional streaming painter (`(stream, paint_work_spent, total_work_limit)`).
    stream: Option<(&'st mut paint::Stream<'sc>, u64, u64)>,
}

impl Compiler<'_, '_, '_, '_> {
    /// Runs `f` with the active streaming painter and synchronized work
    /// counter (`decode_work + paint_work <= total_limit`). O(1) besides `f`.
    fn with_stream<R>(
        &mut self,
        f: impl FnOnce(&mut paint::Stream<'_>, &mut paint::Work) -> Result<R, paint::Error>,
    ) -> Result<R, Error> {
        let decode_work = self.work;
        let (stream, paint_spent, total_limit) = self.stream.as_mut().expect("streaming");
        let mut work = paint::Work {
            spent: decode_work.saturating_add(*paint_spent),
            limit: *total_limit,
        };
        let res = f(stream, &mut work);
        *paint_spent = work.spent.saturating_sub(decode_work);
        Ok(res?)
    }

    /// Charges `units` of decoding work against the glyph's limit.
    fn spend(&mut self, units: u64) -> Result<(), Error> {
        self.work += units;
        if self.work > self.limit {
            Err(Error::Graph("decoding work"))
        } else if let Some((_, paint_spent, total_limit)) = &self.stream
            && self.work.saturating_add(*paint_spent) > *total_limit
        {
            Err(Error::Paint(paint::Error::Work))
        } else {
            Ok(())
        }
    }

    /// Charges `bytes` of compiled ops against [`MAX_COMPILED`].
    fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        self.bytes += bytes;
        if self.bytes > MAX_COMPILED {
            Err(Error::Graph("compiled size"))
        } else {
            Ok(())
        }
    }

    /// What a shape may take: what is left of [`MAX_COMPILED`]. O(1).
    fn within(&self) -> Within {
        Within {
            area: None,
            bytes: MAX_COMPILED.saturating_sub(self.bytes),
        }
    }

    /// Takes a shape, charged, and what it covers. O(1).
    fn traced(&mut self, traced: Traced) -> Result<(Shape, Extent), Error> {
        let Ok(shape) = traced else {
            return Err(Error::Graph("compiled size"));
        };
        let Some(shape) = shape else {
            return Ok((Shape::default(), Extent::Empty));
        };
        self.charge(shape.bytes())?;
        let extent = Extent::Rect(shape.reach().map(f64::from));
        Ok((shape, extent))
    }

    fn emit(&mut self, op: Op) -> Result<(), Error> {
        self.charge(size_of::<Op>())?;
        self.ops.push(op);
        Ok(())
    }

    /// Version 0's `count` layers from record `first`, each a glyph filled
    /// with a palette colour; `None` when a record lies past the table. A
    /// layer whose glyph fails draws nothing. O(l) for l layers, plus
    /// their outlines' loads.
    fn layers_v0(
        &mut self,
        first: u16,
        count: u16,
        transform: Affine,
    ) -> Result<Option<Extent>, Error> {
        let mut extent = Extent::Empty;
        self.ops.reserve(usize::from(count).min(64));
        for index in 0..usize::from(count) {
            let Ok((glyph, palette_index)) = self.colr.layer_record(usize::from(first) + index)
            else {
                return Ok(None);
            };
            let Some((shape, bounds)) = self.shape(glyph, &transform)? else {
                continue;
            };
            let color = self.color(ColorIndex {
                palette_index,
                alpha: 1.0,
            });
            self.emit(Op::Fill {
                shape: Some(shape),
                paint: Paint::Solid(color),
            })?;
            extent = extent.union(bounds);
        }
        Ok(Some(extent))
    }

    /// The graph of base glyph `glyph`, whose root paint is at `root`,
    /// clipped to its clip box when it has one. O(as for [`Self::node`]).
    fn colr_glyph(
        &mut self,
        glyph: u16,
        root: usize,
        transform: Affine,
        depth: usize,
    ) -> Result<Extent, Error> {
        // A clip box may read four deltas.
        self.spend(4 * self.delta_cost)?;
        match self.colr.clip_box(glyph, &self.scalars) {
            Some(clip) => {
                let (shape, bounds) = self.rectangle(clip, &transform)?;
                if self.stream.is_some() {
                    self.charge(size_of::<Op>())?;
                    self.with_stream(|s, w| {
                        s.push_group(1.0, Mode::SourceOver, Some(shape), None, w)
                    })?;
                    let extent = self.node(root, transform, depth)?;
                    if let Extent::Rect(painted) = extent
                        && let Some((s, _, _)) = self.stream.as_mut()
                    {
                        s.drop_top_clip_if_surrounds(painted);
                    }
                    self.charge(size_of::<Op>())?;
                    self.with_stream(|s, w| s.pop_group(extent_for_pop(extent), w))?;
                    return Ok(extent.intersect(bounds));
                }
                let mark = self.ops.len();
                let extent = self.clipped(shape, |c| c.node(root, transform, depth))?;
                if let (Some(Op::Push(group)), Extent::Rect(painted)) =
                    (self.ops.get_mut(mark), extent)
                {
                    group.clip.take_if(|clip| clip.surrounds(painted));
                }
                Ok(extent.intersect(bounds))
            }
            None => self.node(root, transform, depth),
        }
    }

    /// Compiles `body` in a group clipped to `shape`: no group when it
    /// draws nothing, and one fill of `shape` when it is one fill of its
    /// whole layer, which composites the same. O(1) besides the body.
    fn clipped(
        &mut self,
        shape: Shape,
        body: impl FnOnce(&mut Self) -> Result<Extent, Error>,
    ) -> Result<Extent, Error> {
        let mark = self.ops.len();
        // A placeholder for the group's push.
        self.emit(Op::Pop)?;
        let extent = body(self)?;
        if self.ops.len() == mark + 1 {
            self.ops.truncate(mark);
            return Ok(Extent::Empty);
        }
        if self.ops.len() == mark + 2 && matches!(self.ops[mark + 1], Op::Fill { shape: None, .. })
        {
            if let Some(Op::Fill { paint, .. }) = self.ops.pop() {
                self.ops[mark] = Op::Fill {
                    shape: Some(shape),
                    paint,
                };
            }
        } else {
            self.ops[mark] = Op::Push(Group {
                opacity: 1.0,
                mode: Mode::SourceOver,
                clip: Some(shape),
                filter: None,
            });
            self.emit(Op::Pop)?;
        }
        Ok(extent)
    }

    /// The paint table at `offset`, `depth` tables from the root, under
    /// `transform`: what it may paint, nothing when it is ignored. O(v ×
    /// (d + s × (k + 1)) + c + n) for v paint tables visited, d tables deep
    /// at most, s stops per colour line, k regions per delta, c outline
    /// commands transformed, and n points sampled.
    fn node(&mut self, offset: usize, transform: Affine, depth: usize) -> Result<Extent, Error> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(Error::Graph("paint tables per glyph"));
        }
        if depth > MAX_DEPTH {
            return Err(Error::Graph("paint graph depth"));
        }
        // O(depth) per visit.
        if self.path[..self.path_len].contains(&offset) {
            return Ok(Extent::Empty);
        }
        let mark = self.ops.len();
        self.path[self.path_len] = offset;
        self.path_len += 1;
        let result = self.visit(offset, transform, depth);
        self.path_len -= 1;
        match result? {
            Some(extent) => Ok(extent),
            None => {
                self.ops.truncate(mark);
                Ok(Extent::Empty)
            }
        }
    }

    /// Compiles the paint table at `offset`; `None` when it is ill-formed.
    /// O(as for [`Self::node`]).
    fn visit(
        &mut self,
        offset: usize,
        transform: Affine,
        depth: usize,
    ) -> Result<Option<Extent>, Error> {
        // A varied field's delta costs up to the store's regions, charged
        // before the table decodes.
        if self.delta_cost > 0 {
            let Ok(fields) = self.colr.variable_fields(offset) else {
                return Ok(None);
            };
            self.spend(fields as u64 * self.delta_cost)?;
        }
        let Ok(paint) = self.colr.paint(offset, &self.scalars) else {
            return Ok(None);
        };
        let child = depth + 1;
        Ok(Some(match paint {
            colr::Paint::Layers { first, count } => {
                let last = first.checked_add(u32::from(count).saturating_sub(1));
                if count > 0 && last.is_none_or(|last| self.colr.layer(last).is_err()) {
                    return Ok(None);
                }
                let mut extent = Extent::Empty;
                if self.stream.is_none() {
                    self.ops.reserve(usize::from(count).min(64));
                }
                for index in 0..u32::from(count) {
                    let Ok(layer) = self.colr.layer(first + index) else {
                        return Ok(None);
                    };
                    extent = extent.union(self.node(layer, transform, child)?);
                }
                extent
            }
            colr::Paint::Solid(color) => {
                let paint = Paint::Solid(self.color(color));
                self.fill(paint)?
            }
            colr::Paint::Linear { line, p0, p1, p2 } => {
                let paint = Paint::Linear(Linear {
                    p0: p0.map(f64::from),
                    p1: p1.map(f64::from),
                    p2: p2.map(f64::from),
                    line: self.line(&line)?,
                    transform,
                });
                self.fill(paint)?
            }
            colr::Paint::Radial {
                line,
                c0,
                r0,
                c1,
                r1,
            } => {
                let paint = Paint::Radial(Radial {
                    c0: c0.map(f64::from),
                    r0: f64::from(r0),
                    c1: c1.map(f64::from),
                    r1: f64::from(r1),
                    line: self.line(&line)?,
                    transform,
                });
                self.fill(paint)?
            }
            colr::Paint::Sweep {
                line,
                center,
                start,
                end,
            } => {
                let paint = Paint::Sweep(Sweep {
                    center: center.map(f64::from),
                    start: f64::from(start),
                    end: f64::from(end),
                    line: self.line(&line)?,
                    transform,
                });
                self.fill(paint)?
            }
            colr::Paint::Glyph { glyph, paint } => {
                if self.stream.is_some() {
                    return self.visit_glyph_streamed(glyph, paint, transform, child);
                }
                let Some((shape, bounds)) = self.shape(glyph, &transform)? else {
                    return Ok(None);
                };
                if bounds == Extent::Empty {
                    return Ok(Some(Extent::Empty));
                }
                let extent = self.clipped(shape, |c| c.node(paint, transform, child))?;
                extent.intersect(bounds)
            }
            colr::Paint::ColrGlyph { glyph } => {
                let Some(root) = self.colr.base_paint(glyph) else {
                    return Ok(None);
                };
                self.colr_glyph(glyph, root, transform, child)?
            }
            colr::Paint::Transform { paint, matrix } => {
                self.node(paint, multiply(&transform, &matrix), child)?
            }
            colr::Paint::Composite {
                source,
                mode: value,
                backdrop,
            } => {
                let mode = mode(value);
                if mode == Mode::SourceOver {
                    let b = self.node(backdrop, transform, child)?;
                    b.union(self.node(source, transform, child)?)
                } else if self.stream.is_some() {
                    self.charge(size_of::<Op>() * 4)?;
                    self.with_stream(|s, w| s.push_group(1.0, Mode::SourceOver, None, None, w))?;
                    let b = self.node(backdrop, transform, child)?;
                    self.with_stream(|s, w| s.push_group(1.0, mode, None, None, w))?;
                    let s = self.node(source, transform, child)?;
                    let src_ext = if mode.keeps_backdrop() {
                        extent_for_pop(s)
                    } else {
                        Some([f64::MIN, f64::MIN, f64::MAX, f64::MAX])
                    };
                    self.with_stream(|st, w| st.pop_group(src_ext, w))?;
                    let combined = match mode {
                        Mode::Clear => Extent::Empty,
                        Mode::Source | Mode::SourceOut => s,
                        Mode::Destination | Mode::DestinationOut => b,
                        Mode::SourceIn | Mode::DestinationIn => b.intersect(s),
                        _ => b.union(s),
                    };
                    self.with_stream(|st, w| st.pop_group(extent_for_pop(combined), w))?;
                    combined
                } else {
                    self.emit(Op::Push(Group::new(Mode::SourceOver)))?;
                    let b = self.node(backdrop, transform, child)?;
                    self.emit(Op::Push(Group::new(mode)))?;
                    let s = self.node(source, transform, child)?;
                    self.emit(Op::Pop)?;
                    self.emit(Op::Pop)?;
                    match mode {
                        Mode::Clear => Extent::Empty,
                        Mode::Source | Mode::SourceOut => s,
                        Mode::Destination | Mode::DestinationOut => b,
                        Mode::SourceIn | Mode::DestinationIn => b.intersect(s),
                        _ => b.union(s),
                    }
                }
            }
        }))
    }

    /// Streams a `PaintGlyph`, avoiding `Shape::clone()` and group allocation
    /// when `paint` (after zero or more `PaintTransform`s) is a basic fill.
    /// O(as for [`Self::shape`] and [`Self::node`]).
    fn visit_glyph_streamed(
        &mut self,
        glyph: u16,
        paint: usize,
        transform: Affine,
        child: usize,
    ) -> Result<Option<Extent>, Error> {
        let Some(bounds) = self.shape_in_place(glyph, &transform)? else {
            return Ok(None);
        };
        if bounds == Extent::Empty {
            return Ok(Some(Extent::Empty));
        }
        if let Some(basic) = self.try_basic_fill(paint, transform, child)? {
            let res = self.charge(size_of::<Op>()).and_then(|()| {
                let decode_work = self.work;
                let (stream, paint_spent, total_limit) = self.stream.as_mut().expect("streaming");
                let mut work = paint::Work {
                    spent: decode_work.saturating_add(*paint_spent),
                    limit: *total_limit,
                };
                let r = stream.fill(Some(self.tracer.shape_ref()), &basic, &mut work);
                *paint_spent = work.spent.saturating_sub(decode_work);
                Ok(r?)
            });
            self.tracer.recycle();
            res?;
            return Ok(Some(bounds));
        }
        let shape = self.tracer.shape_ref().clone();
        self.tracer.recycle();
        self.charge(size_of::<Op>() * 2)?;
        self.with_stream(|s, w| s.push_group(1.0, Mode::SourceOver, Some(shape), None, w))?;
        let extent = self.node(paint, transform, child)?;
        self.with_stream(|s, w| s.pop_group(extent_for_pop(extent), w))?;
        Ok(Some(extent.intersect(bounds)))
    }

    /// Peeks through zero or more `PaintTransform`s at `offset` to see if the
    /// subtree is a single basic fill (`Solid`/`Linear`/`Radial`/`Sweep`).
    /// Mutates no state when returning `Ok(None)`. O(depth).
    fn try_basic_fill(
        &mut self,
        mut offset: usize,
        mut transform: Affine,
        mut depth: usize,
    ) -> Result<Option<Paint>, Error> {
        let mut extra_nodes = 0u32;
        let mut extra_deltas = 0u64;
        let mut seen = [0usize; MAX_DEPTH];
        let mut seen_len = 0usize;
        loop {
            if self.nodes.saturating_add(extra_nodes + 1) > MAX_NODES {
                return Ok(None);
            }
            if depth > MAX_DEPTH {
                return Ok(None);
            }
            if self.path[..self.path_len].contains(&offset) || seen[..seen_len].contains(&offset) {
                return Ok(None);
            }
            if self.delta_cost > 0 {
                let Ok(fields) = self.colr.variable_fields(offset) else {
                    return Ok(None);
                };
                let step = fields as u64 * self.delta_cost;
                if self.work.saturating_add(extra_deltas + step) > self.limit {
                    return Ok(None);
                }
                extra_deltas += step;
            }
            let Ok(p) = self.colr.paint(offset, &self.scalars) else {
                return Ok(None);
            };
            extra_nodes += 1;
            match p {
                colr::Paint::Transform { paint, matrix } => {
                    seen[seen_len] = offset;
                    seen_len += 1;
                    transform = multiply(&transform, &matrix);
                    offset = paint;
                    depth += 1;
                }
                colr::Paint::Solid(color) => {
                    self.nodes += extra_nodes;
                    if extra_deltas > 0 {
                        self.spend(extra_deltas)?;
                    }
                    return Ok(Some(Paint::Solid(self.color(color))));
                }
                colr::Paint::Linear { line, p0, p1, p2 } => {
                    self.nodes += extra_nodes;
                    if extra_deltas > 0 {
                        self.spend(extra_deltas)?;
                    }
                    let line = self.line(&line)?;
                    return Ok(Some(Paint::Linear(Linear {
                        p0: p0.map(f64::from),
                        p1: p1.map(f64::from),
                        p2: p2.map(f64::from),
                        line,
                        transform,
                    })));
                }
                colr::Paint::Radial {
                    line,
                    c0,
                    r0,
                    c1,
                    r1,
                } => {
                    self.nodes += extra_nodes;
                    if extra_deltas > 0 {
                        self.spend(extra_deltas)?;
                    }
                    let line = self.line(&line)?;
                    return Ok(Some(Paint::Radial(Radial {
                        c0: c0.map(f64::from),
                        r0: f64::from(r0),
                        c1: c1.map(f64::from),
                        r1: f64::from(r1),
                        line,
                        transform,
                    })));
                }
                colr::Paint::Sweep {
                    line,
                    center,
                    start,
                    end,
                } => {
                    self.nodes += extra_nodes;
                    if extra_deltas > 0 {
                        self.spend(extra_deltas)?;
                    }
                    let line = self.line(&line)?;
                    return Ok(Some(Paint::Sweep(Sweep {
                        center: center.map(f64::from),
                        start: f64::from(start),
                        end: f64::from(end),
                        line,
                        transform,
                    })));
                }
                _ => return Ok(None),
            }
        }
    }

    /// Fills the whole layer with `paint`: unbounded.
    fn fill(&mut self, paint: Paint) -> Result<Extent, Error> {
        if self.stream.is_some() {
            self.charge(size_of::<Op>())?;
            self.with_stream(|s, w| s.fill(None, &paint, w))?;
            return Ok(Extent::Unbounded);
        }
        self.emit(Op::Fill { shape: None, paint })?;
        Ok(Extent::Unbounded)
    }

    /// A colour reference's colour: a palette entry, transparent for one
    /// past the palette, or the foreground for 0xFFFF, which it records,
    /// its alpha times the reference's clamped to 0 to 1. O(1).
    fn color(&mut self, color: ColorIndex) -> Color {
        let base = if color.palette_index == FOREGROUND {
            self.reads_foreground = true;
            self.foreground
        } else {
            match self.cpal.color(self.palette, color.palette_index) {
                Some(bytes) => bytes.map(|v| f32::from(v) / 255.0),
                None => [0.0; 4],
            }
        };
        let alpha = if color.alpha.is_nan() {
            0.0
        } else {
            color.alpha.clamp(0.0, 1.0)
        };
        [base[0], base[1], base[2], base[3] * alpha]
    }

    /// A colour line for the pipeline, interpolated premultiplied in
    /// linear light. O(s) for s stops.
    fn line(&mut self, line: &colr::ColorLine) -> Result<ColorLine, Error> {
        self.charge(line.stops.len() * size_of::<Stop>())?;
        Ok(ColorLine {
            stops: line
                .stops
                .iter()
                .map(|stop| Stop {
                    offset: stop.offset,
                    color: self.color(stop.color),
                })
                .collect(),
            extend: extend(line.extend),
            interpolation: Interpolation::LinearPremultiplied,
        })
    }

    /// Traces `glyph` under `transform` in-place in `self.tracer.shape_ref()`
    /// without cloning; returns `Ok(Some(Extent::Empty))` when empty (nothing
    /// to recycle), `Ok(Some(Extent::Rect(..)))` when caller must recycle, or
    /// `Ok(None)` when the outline fails. O(as for [`Self::shape`]).
    fn shape_in_place(&mut self, glyph: u16, transform: &Affine) -> Result<Option<Extent>, Error> {
        let mut live_in_tracer = false;
        let cached = match self.outlines.get(glyph) {
            Some(cached) => cached,
            None => self.load_outline(glyph, &mut live_in_tracer)?,
        };
        let Some(cached) = cached else {
            return Ok(None);
        };
        let within = self.within();
        let non_empty = match cached {
            CachedOutline::Traced(saved) => {
                self.spend(saved.commands as u64 * CURVE)?;
                if saved.eights.is_empty() {
                    return Ok(Some(Extent::Empty));
                }
                if let Some(bounds) = saved.bounds_within(self.coord_limit)
                    && fits_direct(bounds, transform, Tracer::area(within))
                {
                    if !live_in_tracer {
                        self.arena.load(&saved, self.tracer.trace_mut());
                    }
                    self.tracer
                        .fill_traced_in_place(transform, FillRule::NonZero, within)
                        .map_err(|_| Error::Graph("compiled size"))?
                } else {
                    let Some(range) = self.fallback_commands(glyph)? else {
                        return Ok(None);
                    };
                    self.tracer
                        .fill_in_place(&self.commands[range], transform, FillRule::NonZero, within)
                        .1
                        .map_err(|_| Error::Graph("compiled size"))?
                }
            }
            CachedOutline::Commands(range) => {
                self.spend(range.len() as u64 * CURVE)?;
                self.tracer
                    .fill_in_place(&self.commands[range], transform, FillRule::NonZero, within)
                    .1
                    .map_err(|_| Error::Graph("compiled size"))?
            }
        };
        if !non_empty {
            return Ok(Some(Extent::Empty));
        }
        let shape = self.tracer.shape_ref();
        let bytes = shape.bytes();
        let extent = Extent::Rect(shape.reach().map(f64::from));
        if let Err(err) = self.charge(bytes) {
            self.tracer.recycle();
            return Err(err);
        }
        Ok(Some(extent))
    }

    /// Loads and caches `glyph`'s outline for the first time in this
    /// compilation. O(c) for c commands.
    fn load_outline(
        &mut self,
        glyph: u16,
        live_in_tracer: &mut bool,
    ) -> Result<Option<CachedOutline>, Error> {
        let left = self.limit.saturating_sub(self.work).min(outline::MAX_WORK);
        if !self.instance.has_matrices() {
            let loaded = self
                .instance
                .trace_within(glyph, self.scratch, self.tracer.trace_mut(), left)
                .ok();
            self.spend(self.scratch.work())?;
            if loaded.is_some() {
                let within_limit = {
                    let trace = self.tracer.trace_mut();
                    trace.eights().is_empty() || trace.bounds_within(self.coord_limit).is_some()
                };
                if within_limit {
                    let saved = self.arena.save(self.tracer.trace_mut());
                    self.charge(size_of::<Command>() * saved.commands)?;
                    let entry = Some(CachedOutline::Traced(saved));
                    self.outlines.insert(glyph, entry.clone());
                    *live_in_tracer = true;
                    return Ok(entry);
                }
                let left = self.limit.saturating_sub(self.work).min(outline::MAX_WORK);
                let start = self.commands.len();
                let fallback = self
                    .instance
                    .outline_within(glyph, IDENTITY, self.scratch, &mut self.commands, left)
                    .ok();
                self.spend(self.scratch.work())?;
                if fallback.is_none() {
                    self.commands.truncate(start);
                    self.outlines.insert(glyph, None);
                    return Ok(None);
                }
                let commands = start..self.commands.len();
                self.charge(size_of::<Command>() * commands.len())?;
                let entry = Some(CachedOutline::Commands(commands));
                self.outlines.insert(glyph, entry.clone());
                return Ok(entry);
            }
            self.outlines.insert(glyph, None);
            Ok(None)
        } else {
            let start = self.commands.len();
            let loaded = self
                .instance
                .outline_within(glyph, IDENTITY, self.scratch, &mut self.commands, left)
                .ok();
            self.spend(self.scratch.work())?;
            let commands = start..self.commands.len();
            self.charge(size_of::<Command>() * commands.len())?;
            let entry = loaded.map(|_| CachedOutline::Commands(commands));
            self.outlines.insert(glyph, entry.clone());
            Ok(entry)
        }
    }

    /// Decodes `glyph`'s outline into `self.commands` for 64-bit far-curve
    /// cutting and replaces its cache entry. O(c) for c commands.
    fn fallback_commands(&mut self, glyph: u16) -> Result<Option<Range<usize>>, Error> {
        let left = self.limit.saturating_sub(self.work).min(outline::MAX_WORK);
        let start = self.commands.len();
        let loaded = self
            .instance
            .outline_within(glyph, IDENTITY, self.scratch, &mut self.commands, left)
            .ok();
        self.spend(self.scratch.work())?;
        if loaded.is_none() {
            self.commands.truncate(start);
            self.outlines.insert(glyph, None);
            return Ok(None);
        }
        let range = start..self.commands.len();
        self.charge(size_of::<Command>() * range.len())?;
        self.outlines
            .insert(glyph, Some(CachedOutline::Commands(range.clone())));
        Ok(Some(range))
    }

    /// The outline of `glyph` under `transform` as a shape, and what it covers;
    /// `None` when its outline fails. Each glyph's outline loads once per
    /// compilation, in font units, within what is left of the glyph's decoding
    /// limit; every load's work, and every visit's commands count against it, and
    /// the shape may not pass what is left of [`MAX_COMPILED`]. O(c + p) for c
    /// commands and the p pieces they make, plus the first load.
    fn shape(&mut self, glyph: u16, transform: &Affine) -> Result<Option<(Shape, Extent)>, Error> {
        let mut live_in_tracer = false;
        let cached = match self.outlines.get(glyph) {
            Some(cached) => cached,
            None => {
                // The load stops once its work passes what is left, which then
                // abandons the glyph, or the most one load may spend.
                let left = self.limit.saturating_sub(self.work).min(outline::MAX_WORK);
                if !self.instance.has_matrices() {
                    let loaded = self
                        .instance
                        .trace_within(glyph, self.scratch, self.tracer.trace_mut(), left)
                        .ok();
                    self.spend(self.scratch.work())?;
                    if loaded.is_some() {
                        let within_limit = {
                            let trace = self.tracer.trace_mut();
                            trace.eights().is_empty()
                                || trace.bounds_within(self.coord_limit).is_some()
                        };
                        if within_limit {
                            let saved = self.arena.save(self.tracer.trace_mut());
                            self.charge(size_of::<Command>() * saved.commands)?;
                            let entry = Some(CachedOutline::Traced(saved));
                            self.outlines.insert(glyph, entry.clone());
                            live_in_tracer = true;
                            entry
                        } else {
                            // Out-of-limit coordinates need Pen clamping via outline_within.
                            let left = self.limit.saturating_sub(self.work).min(outline::MAX_WORK);
                            let start = self.commands.len();
                            let fallback = self
                                .instance
                                .outline_within(
                                    glyph,
                                    IDENTITY,
                                    self.scratch,
                                    &mut self.commands,
                                    left,
                                )
                                .ok();
                            self.spend(self.scratch.work())?;
                            if fallback.is_none() {
                                self.commands.truncate(start);
                                self.outlines.insert(glyph, None);
                                None
                            } else {
                                let commands = start..self.commands.len();
                                self.charge(size_of::<Command>() * commands.len())?;
                                let entry = Some(CachedOutline::Commands(commands));
                                self.outlines.insert(glyph, entry.clone());
                                entry
                            }
                        }
                    } else {
                        self.outlines.insert(glyph, None);
                        None
                    }
                } else {
                    let start = self.commands.len();
                    let loaded = self
                        .instance
                        .outline_within(glyph, IDENTITY, self.scratch, &mut self.commands, left)
                        .ok();
                    self.spend(self.scratch.work())?;
                    let commands = start..self.commands.len();
                    self.charge(size_of::<Command>() * commands.len())?;
                    let entry = loaded.map(|_| CachedOutline::Commands(commands));
                    self.outlines.insert(glyph, entry.clone());
                    entry
                }
            }
        };
        let Some(cached) = cached else {
            return Ok(None);
        };
        match cached {
            CachedOutline::Traced(saved) => {
                self.spend(saved.commands as u64 * CURVE)?;
                if saved.eights.is_empty() {
                    return Ok(Some((Shape::default(), Extent::Empty)));
                }
                let within = self.within();
                if let Some(bounds) = saved.bounds_within(self.coord_limit)
                    && fits_direct(bounds, transform, Tracer::area(within))
                {
                    if !live_in_tracer {
                        self.arena.load(&saved, self.tracer.trace_mut());
                    }
                    let traced = self
                        .tracer
                        .fill_traced(transform, FillRule::NonZero, within);
                    return self.traced(traced).map(Some);
                }
                // Extreme or non-finite transform: fall back to 64-bit far-curve cutting
                // and cache the decoded commands so repeated DAG visits reuse them.
                let left = self.limit.saturating_sub(self.work).min(outline::MAX_WORK);
                let start = self.commands.len();
                let loaded = self
                    .instance
                    .outline_within(glyph, IDENTITY, self.scratch, &mut self.commands, left)
                    .ok();
                self.spend(self.scratch.work())?;
                if loaded.is_none() {
                    self.commands.truncate(start);
                    self.outlines.insert(glyph, None);
                    return Ok(None);
                }
                let range = start..self.commands.len();
                self.charge(size_of::<Command>() * range.len())?;
                self.outlines
                    .insert(glyph, Some(CachedOutline::Commands(range.clone())));
                let traced = self
                    .tracer
                    .fill(&self.commands[range], transform, FillRule::NonZero, within)
                    .1;
                self.traced(traced).map(Some)
            }
            CachedOutline::Commands(range) => {
                self.spend(range.len() as u64 * CURVE)?;
                let (outline, within) = (&self.commands[range], self.within());
                let traced = self
                    .tracer
                    .fill(outline, transform, FillRule::NonZero, within)
                    .1;
                self.traced(traced).map(Some)
            }
        }
    }

    /// The clip box `[x_min, y_min, x_max, y_max]` in font units under
    /// `transform` as a shape, and what it covers. O(1).
    fn rectangle(&mut self, clip: [f32; 4], transform: &Affine) -> Result<(Shape, Extent), Error> {
        let within = self.within();
        let traced = (self.tracer).rectangle(clip.map(f64::from), transform, within);
        self.traced(traced)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{P, colr, cpal, face};
    use super::*;

    #[test]
    fn extreme_transform_dag_caches_commands_and_respects_work_limit() {
        let glyph_fill =
            |glyph: u16, palette: u16| P::Glyph(glyph, Box::new(P::Solid(palette, 1 << 14)));
        let leaf = P::Translate(5000, 0, Box::new(glyph_fill(1, 0)));
        let mut layers = vec![(leaf, 2)];
        for i in 0..11 {
            layers.push((P::Layers(2 * i, 2), 2));
        }
        let table = colr(&[(1, P::Layers(22, 2))], &layers, &[], &[], &[]);
        let instance = face(&[(b"COLR", table), (b"CPAL", cpal())]);
        let style = Style {
            size: 64.0,
            phase: [0.0, 0.0],
            palette: 0,
            foreground: [0.0, 0.0, 0.0, 1.0],
        };
        let mut scratch = Scratch::default();
        let compiled = compile(&instance, 1, &style, &mut scratch)
            .unwrap()
            .expect("DAG glyph compiles");
        assert!(compiled.work <= MAX_DECODE_WORK);

        let colr_table = Colr::new(instance.face().font().table(COLR).unwrap()).unwrap();
        let cpal_table = Cpal::new(instance.face().font().table(CPAL).unwrap()).unwrap();
        let mut compiler = Compiler {
            instance: &instance,
            colr: colr_table,
            cpal: cpal_table,
            scalars: Vec::new(),
            palette: 0,
            foreground: style.foreground,
            reads_foreground: false,
            scratch: &mut scratch,
            ops: Vec::new(),
            nodes: 0,
            bytes: 0,
            path: [0; MAX_DEPTH],
            path_len: 0,
            outlines: Outlines::Small(Vec::new()),
            arena: TraceArena::default(),
            commands: Vec::new(),
            coord_limit: (u32::from(instance.face().units_per_em()) * 16).max(65_535) as f32,
            tracer: Tracer::default(),
            work: 0,
            limit: MAX_DECODE_WORK,
            delta_cost: 0,
            stream: None,
        };
        let extreme = [1.0, 0.0, 0.0, 1.0, 5000.0, 0.0];
        compiler.shape(1, &extreme).unwrap();
        assert!(
            matches!(
                compiler.outlines.get(1),
                Some(Some(CachedOutline::Commands(_)))
            ),
            "extreme transform fallback must replace cached Traced entry with Commands"
        );
        let commands_len = compiler.commands.len();
        let work_after_first = compiler.work;
        compiler.shape(1, &extreme).unwrap();
        assert_eq!(
            compiler.commands.len(),
            commands_len,
            "second visit must reuse cached commands without re-decoding"
        );
        assert_eq!(
            compiler.work - work_after_first,
            commands_len as u64 * CURVE,
            "second visit charges only per-visit command work, not decoder work"
        );
    }
}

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
//! [`MAX_COMPILED`] bytes of ops, outlines, and flattened points, and
//! spends at most [`MAX_DECODE_WORK`] on variation deltas and on loading,
//! transforming, flattening, and testing outlines for overlap, and no more
//! than its picture may take at its size ([`paint::max_work`]), whose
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
use crate::flatten::{self, Polygons};
use crate::outline::{self, Command, IDENTITY, Info, Point};
use crate::paint::{
    self, Affine, Color, ColorLine, Extend, Group, Interpolation, Linear, MAX_SIDE, Mode, Op,
    Paint, Radial, Shape, Space, Stop, Sweep, apply, multiply,
};
use crate::raster::{FillRule, Raster, UNIT};
use crate::tables::Tag;
use crate::tables::colr::{self, ColorIndex, Colr, FOREGROUND};
use crate::tables::cpal::Cpal;

/// The deepest paint tables nest, the root at depth 1.
pub const MAX_DEPTH: usize = 64;

/// The most paint tables one glyph visits.
pub const MAX_NODES: u32 = 65_536;

/// The most bytes of ops, outline commands, flattened points, and colour
/// stops one glyph compiles to: 64 MiB, as for an SVG document's picture.
/// The heaviest real one found, glyph 402 of Bitcount Grid Double Ink with
/// every axis at its maximum, takes 16 MiB at 900 px and 32 at 4.096.
pub const MAX_COMPILED: usize = 64 << 20;

/// The most decoding work one glyph may spend: each distinct glyph's
/// outline load, by its decoder work ([`Scratch::work`]) whether it
/// succeeds or fails, and its overlap test, once, by its work
/// ([`crate::overlap::Sweep::overlaps`]), each stopping once that passes
/// what is left; on every visit the commands transformed and the points
/// the flattening samples; and each varied field's delta, at the store's
/// most regions per delta set, charged before its paint table decodes,
/// with four for every clip-box lookup. 2²⁴: the most any glyph of Noto
/// Color Emoji's COLRv1 build, of googlefonts/color-fonts' noto,
/// noto_flags, twemoji, and test fonts, or of HarfBuzz's subset of
/// Bitcount Ink spends is 162.322 at 20 px per em, by glyph 254 of the
/// noto_flags CFF2 build, and 1.073.471 at 4.096 px, a 15th of the cap, by
/// glyph 1 of the subset. Below 64 px per em the picture's own limit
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

/// Draws the `COLR` presentation of `glyph` of `instance` in `style`,
/// preferring version 1 to version 0. O(r × a + i + v × (d + s × (k +
/// 1)) + c + n + o × p) for the store's r regions over a axes and i
/// variation data, v paint tables visited, d tables deep at most, s stops
/// per colour line, k regions per delta, c outline commands transformed,
/// n points sampled, o ops, and p pixels each covers, plus each distinct
/// glyph's outline load and overlap test; the loads, the overlap tests,
/// the deltas, c, and n stay within [`MAX_DECODE_WORK`] and the picture's
/// limit ([`paint::max_work`]), which the drawing shares. The work it
/// took, also when refused, strains the face ([`Face::strain`]).
pub fn render(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Rendered, Error> {
    let (compiled, mut work) = compile(instance, glyph, style, scratch);
    let strain = |work, drawn| super::strain(instance.face(), style.size, work, drawn);
    let Some(compiled) = compiled.inspect_err(|_| strain(work, false))? else {
        // Version 0 layers past the table's records draw nothing, after
        // whatever work came before them.
        strain(work, false);
        return Ok(Rendered::Absent);
    };
    let drawn = picture_area(compiled.extent).and_then(|area| match area {
        Some(area) => {
            paint::execute_spent(&compiled.ops, area, Space::Linear, style.size, &mut work)
                .map(|picture| Some((area, picture)))
                .map_err(Error::Paint)
        }
        None => Ok(None),
    });
    strain(work, matches!(drawn, Ok(Some(_))));
    let Some((area, picture)) = drawn? else {
        return Ok(Rendered::Nothing);
    };
    Ok(Rendered::Picture(ColorPicture {
        picture,
        x: area.x,
        y: area.y,
        reads_foreground: compiled.reads_foreground,
    }))
}

/// The device pixels of the picture `extent` covers, `None` when it
/// covers none or is unbounded, and [`paint::Error::Size`] past
/// [`MAX_SIDE`] a side. O(1).
fn picture_area(extent: Extent) -> Result<Option<Raster>, Error> {
    let Extent::Rect([x0, y0, x1, y1]) = extent else {
        return Ok(None);
    };
    let (left, top, right, bottom) = (x0.floor(), y0.floor(), x1.ceil(), y1.ceil());
    let side = f64::from(MAX_SIDE);
    if !(right - left <= side && bottom - top <= side) {
        return Err(Error::Paint(paint::Error::Size));
    }
    Ok(Some(Raster {
        x: left as i32,
        y: top as i32,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    }))
}

/// The most fill work any fill or clip of the `COLR` presentation of
/// `glyph` in `style` takes, as [`render`] compiles it and as the paint
/// pipeline counts it within the picture ([`paint::fill_work`]), without
/// drawing it: 0 when it draws nothing, `None` when the face has none,
/// and the limit's [`Error`] when the compilation or the picture's size
/// passes one. O(as for [`render`]'s compilation, and each shape's points
/// and lines).
pub fn fill_work(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Option<u64>, Error> {
    let Some(compiled) = compile(instance, glyph, style, scratch).0? else {
        return Ok(None);
    };
    Ok(Some(match picture_area(compiled.extent)? {
        Some(area) => paint::fill_work(&compiled.ops, area),
        None => 0,
    }))
}

/// The pixel operations drawing the `COLR` presentation of `glyph` in
/// `style` takes, as [`render`] compiles and draws it, counted as the
/// paint pipeline counts them without drawing ([`paint::work`]): 0 when
/// it draws nothing, `None` when the face has none, and the limit's
/// [`Error`] when the compilation or the picture passes one. O(as for
/// [`render`]'s compilation and for [`paint::work`]).
pub fn picture_work(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Option<u64>, Error> {
    let (compiled, work) = compile(instance, glyph, style, scratch);
    let Some(compiled) = compiled? else {
        return Ok(None);
    };
    Ok(Some(match picture_area(compiled.extent)? {
        Some(area) => paint::work(&compiled.ops, area, Space::Linear, style.size, work)?,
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
/// its `CPAL`. O(log t) for t tables.
pub fn has_table(face: &Face) -> bool {
    tables(face).is_some()
}

/// Whether `glyph` has a `COLR` presentation: a version 1 base paint or
/// version 0 layers, which [`render`] prefers in that order. O(log t +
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
    let (compiled, work) = compile(instance, glyph, style, scratch);
    Ok(compiled?.map(|_| work))
}

/// A glyph's compiled paint graph: its ops, what they may paint, and
/// whether a colour reference took the text colour.
struct Compiled {
    ops: Vec<Op>,
    extent: Extent,
    reads_foreground: bool,
}

/// The paint graph of `glyph` compiled in `style`, `None` when the face
/// has no `COLR` presentation of it; and the decoding work it spent, also
/// when it fails. O(as for [`render`], without the o × p of drawing).
fn compile(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> (Result<Option<Compiled>, Error>, u64) {
    let face = instance.face();
    let font = face.font();
    let (Some(colr), Some(cpal)) = (font.table(COLR), font.table(CPAL)) else {
        return (Ok(None), 0);
    };
    let (Ok(colr), Ok(cpal)) = (Colr::new(colr), Cpal::new(cpal)) else {
        return (Ok(None), 0);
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
        path: Vec::new(),
        outlines: HashMap::new(),
        commands: Vec::new(),
        polygons: Polygons::default(),
        work: 0,
        limit: MAX_DECODE_WORK.min(paint::max_work(style.size)),
        delta_cost: match colr.store() {
            Some(store) if !scalars_empty => store.max_regions() as u64,
            _ => 0,
        },
    };
    let extent = if let Some(root) = colr.base_paint(glyph) {
        compiler.colr_glyph(glyph, root, transform, 1).map(Some)
    } else if let Some((first, count)) = colr.layers(glyph) {
        compiler.layers_v0(first, count, transform)
    } else {
        Ok(None)
    };
    let compiled = extent.map(|extent| {
        extent.map(|extent| Compiled {
            ops: compiler.ops,
            extent,
            reads_foreground: compiler.reads_foreground,
        })
    });
    (compiled, compiler.work)
}

/// A glyph's compilation in progress.
struct Compiler<'a, 's> {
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
    path: Vec<usize>,
    /// Each glyph's outline loaded so far, `None` for one that fails, and
    /// the commands of them all.
    outlines: HashMap<u16, Option<Outline>>,
    commands: Vec<Command>,
    /// Room to flatten an outline in.
    polygons: Polygons,
    /// The decoding work spent: outline loads, transforms, and
    /// flattening, and variation deltas.
    work: u64,
    /// The most decoding work the glyph may spend: [`MAX_DECODE_WORK`],
    /// or its picture's limit at its size when that is smaller.
    limit: u64,
    /// The most one variation delta costs: the store's largest delta set's
    /// regions, 0 at the default.
    delta_cost: u64,
}

/// A glyph's outline as a compilation keeps it.
struct Outline {
    /// Its commands among the compilation's, in font units.
    commands: Range<usize>,
    /// The magnitudes its points' x and y reach.
    reach: Point,
    info: Info,
    /// The overlap decision, once its first drawn flattening has taken it.
    overlap: Option<bool>,
}

/// The magnitudes the points of `commands` reach in x and in y. O(c) for c
/// commands.
fn reach(commands: &[Command]) -> Point {
    commands.iter().fold([0.0; 2], |reach, command| {
        let with = |[x, y]: Point, p: Point| [x.max(p[0].abs()), y.max(p[1].abs())];
        match *command {
            Command::Move(p) | Command::Line(p) => with(reach, p),
            Command::Quad(c, p) => with(with(reach, c), p),
            Command::Cubic(c0, c1, p) => with(with(with(reach, c0), c1), p),
            Command::Close => reach,
        }
    })
}

impl Compiler<'_, '_> {
    /// Charges `units` of decoding work against the glyph's limit.
    fn spend(&mut self, units: u64) -> Result<(), Error> {
        self.work += units;
        if self.work > self.limit {
            Err(Error::Graph("decoding work"))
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
        if self.path.contains(&offset) {
            return Ok(Extent::Empty);
        }
        let mark = self.ops.len();
        self.path.push(offset);
        let result = self.visit(offset, transform, depth);
        self.path.pop();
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

    /// Fills the whole layer with `paint`: unbounded.
    fn fill(&mut self, paint: Paint) -> Result<Extent, Error> {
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

    /// The outline of `glyph` under `transform` as a shape, and what it
    /// covers; `None` when its outline fails. Each glyph's outline loads
    /// once per compilation, in font units, and its overlap test runs on
    /// its first flattening of positive area, each within what is left of
    /// the glyph's decoding limit; every load's and overlap test's work,
    /// every visit's commands transformed, and every point sampled count
    /// against it, and the points sampled may not pass what is
    /// left of [`MAX_COMPILED`] either. O(c + n) for c commands and n
    /// points sampled, plus the first load and the first overlap test.
    fn shape(&mut self, glyph: u16, transform: &Affine) -> Result<Option<(Shape, Extent)>, Error> {
        if !self.outlines.contains_key(&glyph) {
            let start = self.commands.len();
            // The load stops once its work passes what is left, which then
            // abandons the glyph, or the most one load may spend.
            let left = self.limit.saturating_sub(self.work).min(outline::MAX_WORK);
            let loaded = self
                .instance
                .outline_within(glyph, IDENTITY, self.scratch, &mut self.commands, left)
                .ok();
            // The decoder's work, whether the load succeeded or failed.
            self.spend(self.scratch.work())?;
            let commands = start..self.commands.len();
            self.charge(size_of::<Command>() * commands.len())?;
            let outline = loaded.map(|info| Outline {
                reach: reach(&self.commands[commands.clone()]),
                commands,
                info,
                overlap: None,
            });
            self.outlines.insert(glyph, outline);
        }
        let Some(kept) = &self.outlines[&glyph] else {
            return Ok(None);
        };
        let (info, overlap, commands) = (kept.info, kept.overlap, kept.commands.clone());
        let [x, y] = kept.reach;
        // Each visit transforms the commands and samples their flattening
        // anew.
        self.spend(commands.len() as u64)?;
        // As the pen transforms each point: the same arithmetic in f32, but
        // for an outline whose sums' terms may pass 2²² px, which f32 rounds
        // to half pixels and more, however near the sums come to 0.
        let t = transform.map(|v| v as f32);
        let near = [0, 1].iter().all(|&axis| {
            t[axis].abs() * x + t[axis + 2].abs() * y + t[axis + 4].abs() <= (1 << 22) as f32
        });
        let at = |p: Point| {
            if near {
                outline::apply(&t, p).map(f64::from)
            } else {
                apply(transform, p.map(f64::from))
            }
        };
        let room = MAX_COMPILED.saturating_sub(self.bytes) / size_of::<[i32; 2]>();
        let left = self.limit.saturating_sub(self.work);
        let limit = room.min(usize::try_from(left).unwrap_or(usize::MAX));
        self.polygons.clear();
        let outline = &self.commands[commands];
        let Some(sampled) = flatten::flatten_mapped(outline, at, &mut self.polygons, limit) else {
            return Err(Error::Graph(if limit == room {
                "compiled size"
            } else {
                "decoding work"
            }));
        };
        self.spend(sampled as u64)?;
        let polygons = self.polygons.clone();
        self.charge(size_of::<[i32; 2]>() * polygons.points.len() + 8 * polygons.ends.len())?;
        let extent = match polygons.bounds() {
            Some([x0, y0, x1, y1]) => {
                let unit = f64::from(UNIT);
                Extent::Rect([
                    f64::from(x0) / unit,
                    f64::from(y0) / unit,
                    f64::from(x1) / unit,
                    f64::from(y1) / unit,
                ])
            }
            None => Extent::Empty,
        };
        // The overlap test runs once per glyph, on its first flattening of
        // positive area, within what is left, past which it abandons the
        // glyph; one that covers nothing draws nothing.
        let positive = matches!(extent, Extent::Rect([x0, y0, x1, y1]) if x1 > x0 && y1 > y0);
        let supersample = match overlap {
            _ if !positive => false,
            Some(overlap) => overlap,
            None => {
                let left = self.limit.saturating_sub(self.work);
                let (overlap, spent) =
                    self.instance
                        .overlap_within(info, &polygons, left, self.scratch);
                self.spend(spent)?;
                if let Some(Some(outline)) = self.outlines.get_mut(&glyph) {
                    outline.overlap = Some(overlap);
                }
                overlap
            }
        };
        let shape = Shape {
            polygons,
            rule: FillRule::NonZero,
            supersample,
        };
        Ok(Some((shape, extent)))
    }

    /// The clip box `[x_min, y_min, x_max, y_max]` in font units under
    /// `transform` as a shape, and what it covers. O(1).
    fn rectangle(&mut self, clip: [f32; 4], transform: &Affine) -> Result<(Shape, Extent), Error> {
        let [x0, y0, x1, y1] = clip.map(f64::from);
        let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(|p| apply(transform, p));
        let mut polygons = Polygons::default();
        flatten::polygon(corners, &mut polygons);
        self.charge(size_of::<[i32; 2]>() * polygons.points.len())?;
        let extent = match polygons.bounds() {
            Some([x0, y0, x1, y1]) if x1 > x0 && y1 > y0 => {
                let unit = f64::from(UNIT);
                Extent::Rect([
                    f64::from(x0) / unit,
                    f64::from(y0) / unit,
                    f64::from(x1) / unit,
                    f64::from(y1) / unit,
                ])
            }
            _ => Extent::Empty,
        };
        let shape = Shape {
            polygons,
            rule: FillRule::NonZero,
            supersample: false,
        };
        Ok((shape, extent))
    }
}

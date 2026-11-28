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
//! which the test fonts' nested clip boxes rely on.
//!
//! A paint table that is malformed, of an unknown format, references a
//! missing glyph, layer, or base glyph, or is already on the path from the
//! root (a cycle) is ignored with its subgraph, and counts as bounded, as
//! the chapter's "Color glyphs as a directed acyclic graph" requires. The
//! graph nests at most [`MAX_DEPTH`] tables deep, visits at most
//! [`MAX_NODES`] paint tables, revisits included, and compiles to at most
//! [`MAX_COMPILED`] bytes of ops, outlines, and flattened points; passing
//! a limit abandons the glyph with an [`Error`], and it draws its
//! monochrome outline.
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

use super::{ColorPicture, Error, Rendered, Style};
use crate::face::{FaceInstance, Scratch};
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
/// stops one glyph compiles to: 16 MiB, a template choice.
pub const MAX_COMPILED: usize = 16 << 20;

const COLR: Tag = Tag::new(b"COLR");
const CPAL: Tag = Tag::new(b"CPAL");

/// The largest coordinate magnitude kept, in pixels, as flattening keeps
/// it.
const LIMIT: f64 = (1 << 22) as f64;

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
/// preferring version 1 to version 0. O(r × a + v × (d + s) + c + o × p)
/// for the store's r regions over a axes, v paint tables visited, d
/// tables deep at most, s stops per colour line, c outline commands
/// transformed, o ops, and p pixels each covers, plus each distinct
/// glyph's outline load.
pub fn render(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Rendered, Error> {
    let face = instance.face();
    let font = face.font();
    let (Some(colr), Some(cpal)) = (font.table(COLR), font.table(CPAL)) else {
        return Ok(Rendered::Absent);
    };
    let (Ok(colr), Ok(cpal)) = (Colr::new(colr), Cpal::new(cpal)) else {
        return Ok(Rendered::Absent);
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
        scratch,
        ops: Vec::new(),
        nodes: 0,
        bytes: 0,
        path: Vec::new(),
        outlines: HashMap::new(),
    };
    let extent = if let Some(root) = colr.base_paint(glyph) {
        compiler.colr_glyph(glyph, root, transform, 1)?
    } else if let Some((first, count)) = colr.layers(glyph) {
        match compiler.layers_v0(first, count, transform)? {
            Some(extent) => extent,
            None => return Ok(Rendered::Absent),
        }
    } else {
        return Ok(Rendered::Absent);
    };
    let Extent::Rect([x0, y0, x1, y1]) = extent else {
        return Ok(Rendered::Nothing);
    };
    let (left, top, right, bottom) = (x0.floor(), y0.floor(), x1.ceil(), y1.ceil());
    let side = f64::from(MAX_SIDE);
    if !(right - left <= side && bottom - top <= side) {
        return Err(Error::Paint(paint::Error::Size));
    }
    let area = Raster {
        x: left as i32,
        y: top as i32,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    };
    let picture = paint::execute(&compiler.ops, area, Space::Linear)?;
    Ok(Rendered::Picture(ColorPicture {
        picture,
        x: area.x,
        y: area.y,
    }))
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
    scratch: &'s mut Scratch,
    ops: Vec<Op>,
    nodes: u32,
    bytes: usize,
    /// The paint tables from the root to the current one.
    path: Vec<usize>,
    /// Each glyph's outline loaded so far, in font units, `None` for one
    /// that fails.
    outlines: HashMap<u16, Option<(Vec<Command>, Info)>>,
}

impl Compiler<'_, '_> {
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
        match self.colr.clip_box(glyph, &self.scalars) {
            Some(clip) => {
                let (shape, bounds) = self.rectangle(clip, &transform)?;
                let extent = self.clipped(shape, |c| c.node(root, transform, depth))?;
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
            });
            self.emit(Op::Pop)?;
        }
        Ok(extent)
    }

    /// The paint table at `offset`, `depth` tables from the root, under
    /// `transform`: what it may paint, nothing when it is ignored. O(v ×
    /// (d + s) + c) for v paint tables visited, d tables deep at most, s
    /// stops per colour line, and c outline commands transformed.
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
    /// past the palette, or the foreground for 0xFFFF, its alpha times the
    /// reference's clamped to 0 to 1. O(1).
    fn color(&self, color: ColorIndex) -> Color {
        let base = if color.palette_index == FOREGROUND {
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
    /// once per compilation, in font units, and flattens within what is
    /// left of [`MAX_COMPILED`]. O(c + p + s log s) for c commands, p
    /// points, and s segments, the overlap test's cost, plus the first
    /// load.
    fn shape(&mut self, glyph: u16, transform: &Affine) -> Result<Option<(Shape, Extent)>, Error> {
        if !self.outlines.contains_key(&glyph) {
            let mut commands = Vec::new();
            let loaded = self
                .instance
                .outline(glyph, IDENTITY, self.scratch, &mut commands)
                .ok();
            self.charge(size_of::<Command>() * commands.len())?;
            self.outlines
                .insert(glyph, loaded.map(|info| (commands, info)));
        }
        let Some((commands, info)) = &self.outlines[&glyph] else {
            return Ok(None);
        };
        // As the pen transforms each point: the same arithmetic in f32.
        let t = transform.map(|v| v as f32);
        let at = |p: Point| outline::apply(&t, p);
        let commands: Vec<Command> = commands
            .iter()
            .map(|&command| match command {
                Command::Move(p) => Command::Move(at(p)),
                Command::Line(p) => Command::Line(at(p)),
                Command::Quad(c, p) => Command::Quad(at(c), at(p)),
                Command::Cubic(c0, c1, p) => Command::Cubic(at(c0), at(c1), at(p)),
                Command::Close => Command::Close,
            })
            .collect();
        let info = *info;
        let mut polygons = Polygons::default();
        let room = MAX_COMPILED.saturating_sub(self.bytes) / size_of::<[i32; 2]>();
        if !flatten::flatten_within(&commands, &mut polygons, room) {
            return Err(Error::Graph("compiled size"));
        }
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
        let supersample = extent != Extent::Empty && self.instance.overlap(info, &polygons);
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
        let unit = |v: f64| (v.clamp(-LIMIT, LIMIT) * f64::from(UNIT)).round() as i32;
        let points: Vec<[i32; 2]> = corners.iter().map(|p| [unit(p[0]), unit(p[1])]).collect();
        self.charge(size_of::<[i32; 2]>() * 4)?;
        let polygons = Polygons {
            points,
            ends: vec![4],
        };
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

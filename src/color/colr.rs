//! `COLR` glyphs compiled to [paint pipeline](crate::paint) ops and drawn
//! in linear light (OpenType 1.9, COLR).
//!
//! A base glyph with BaseGlyph records draws their version 0 layers,
//! bottom first, each a glyph's outline filled with a palette colour,
//! composited source-over in linear light as the chapter requires of COLR
//! composites. Coordinates are font units, y upward, under the glyph's
//! scale and pen. A layer whose glyph fails draws nothing. The glyph
//! compiles to at most [`MAX_COMPILED`] bytes of ops and outline points;
//! passing that limit abandons it with an [`Error`], and it draws its
//! monochrome outline. The picture covers the pixels the layers may
//! paint.

use std::mem::size_of;

use super::{ColorPicture, Error, Rendered, Style};
use crate::face::{FaceInstance, Scratch};
use crate::flatten::Polygons;
use crate::paint::{self, Affine, Color, MAX_SIDE, Op, Paint, Shape, Space};
use crate::raster::{FillRule, Raster, UNIT};
use crate::tables::Tag;
use crate::tables::colr::{ColorIndex, Colr, FOREGROUND};
use crate::tables::cpal::Cpal;

/// The most bytes of ops and outline points one glyph compiles to: 16
/// MiB, a template choice.
pub const MAX_COMPILED: usize = 16 << 20;

const COLR: Tag = Tag::new(b"COLR");
const CPAL: Tag = Tag::new(b"CPAL");

/// What a glyph's layers may paint, in device pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Extent {
    Empty,
    /// `[x0, y0, x1, y1]`.
    Rect([f64; 4]),
}

impl Extent {
    fn union(self, other: Extent) -> Extent {
        match (self, other) {
            (Extent::Empty, e) | (e, Extent::Empty) => e,
            (Extent::Rect(a), Extent::Rect(b)) => Extent::Rect([
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]),
        }
    }
}

/// Draws the `COLR` presentation of `glyph` of `instance` in `style`.
/// O(o × p) for o layers and p pixels each covers, plus the outlines'
/// loads.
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
        palette: if style.palette < cpal.palettes() {
            style.palette
        } else {
            0
        },
        foreground: style.foreground,
        scratch,
        ops: Vec::new(),
        bytes: 0,
    };
    let extent = if let Some((first, count)) = colr.layers(glyph) {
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
    palette: u16,
    foreground: Color,
    scratch: &'s mut Scratch,
    ops: Vec<Op>,
    bytes: usize,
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

    /// The outline of `glyph` under `transform` as a shape, and what it
    /// covers; `None` when its outline fails. O(p + s log s) for p points
    /// and s segments, the overlap test's cost.
    fn shape(&mut self, glyph: u16, transform: &Affine) -> Result<Option<(Shape, Extent)>, Error> {
        let t = transform.map(|v| v as f32);
        let mut polygons = Polygons::default();
        let Ok(info) = self
            .instance
            .polygons(glyph, t, self.scratch, &mut polygons)
        else {
            return Ok(None);
        };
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
}

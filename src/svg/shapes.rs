//! The shapes a document draws, as centre lines and outlines with their
//! paints, for a caller that fills and strokes them itself. The walk that
//! compiles a picture (`render`) finds them: it lists each shape where it
//! would draw it, and names what a list cannot hold where it would composite
//! it.

use super::render::Compiler;
use super::style::Context;
use super::{Error, SvgDocument};
use crate::outline::Command;
use crate::paint::{Affine, Paint};
use crate::raster::FillRule;
use crate::stroke::StrokeStyle;

/// What a document draws, as shapes ([`SvgDocument::shapes`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shapes {
    /// The shapes in the order they draw, each over those before it.
    pub list: Vec<Shape>,
    /// What of the document the list lacks, each named once: an `image` or
    /// `pattern` element, and the properties `clip-path`, `mask`, `filter`,
    /// and `mix-blend-mode`, the `opacity` of a group, and the `overflow` of
    /// a nested viewport, which clips to it. The shapes under such a property
    /// are listed as if it were not there, and one a pattern paints without
    /// that paint. When this is empty, the list is all that
    /// [`SvgDocument::render`] draws; what that skips too, such as `text`, is
    /// not named.
    pub left_out: Vec<&'static str>,
}

/// A shape as a document draws it: its fill, and its stroke over that.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// Its outline, or centre line, in its user space: that of a `path`, or
    /// of a basic shape. Its arcs are cubic curves, as few as lie within
    /// 1/64 px of them, and run at most 1/32 px longer in all, once
    /// `transform` maps them. Drawn larger they stray by as much more, so
    /// list the shapes under the largest transform that they draw under.
    pub path: Vec<Command>,
    /// From its user space to pixels. Its numbers are not finite where the
    /// document's transforms multiply past `f64`.
    pub transform: Affine,
    /// The paint it fills with, a solid colour or a gradient placed in pixels,
    /// `fill-opacity` in its alpha.
    pub fill: Option<(Paint, FillRule)>,
    /// The paint it strokes with, likewise, `stroke-opacity` in its alpha,
    /// and how it strokes `path` under `transform`
    /// ([`stroke`](crate::stroke::stroke)).
    pub stroke: Option<(Paint, StrokeStyle)>,
    /// The `opacity` of fill and stroke drawn together, above 0 to 1.
    pub opacity: f32,
}

impl SvgDocument {
    /// The shapes [`SvgDocument::render`] draws under `transform`, wherever
    /// they lie, and what else it draws. `currentColor` is black where the
    /// document gives no `color`. Within the document's [`Limits`](super::Limits),
    /// [`MAX_COMPILED`](super::MAX_COMPILED) bytes, and 2²² dash lengths.
    /// O(e + s + d) expected for e elements, gradient stops among them, s path
    /// segments, and d dash lengths, each time a reference draws them.
    pub fn shapes(&self, transform: &Affine) -> Result<Shapes, Error> {
        let context = Context::document();
        // A picture of size 0 has 2²² units of work, one for each dash length.
        let mut compiler = Compiler::new(self, &context, None, 0.0);
        compiler.shapes = Some(Shapes::default());
        compiler.root(0, transform, self.size())?;
        Ok(compiler.shapes.unwrap_or_default())
    }
}

impl Compiler<'_> {
    /// Whether shapes are listed, which then lack `what`. O(1): it is one of
    /// eight names.
    pub fn leave_out(&mut self, what: &'static str) -> bool {
        let Some(shapes) = &mut self.shapes else {
            return false;
        };
        if !shapes.left_out.contains(&what) {
            shapes.left_out.push(what);
        }
        true
    }

    /// Lists `shape` unless it has neither a fill nor a stroke. O(1).
    pub fn list(&mut self, shape: Shape) -> Result<(), Error> {
        if shape.fill.is_none() && shape.stroke.is_none() {
            return Ok(());
        }
        let dashes = shape.stroke.as_ref();
        let dashes = dashes.map_or(0, |(_, style)| size_of_val(&*style.dashes));
        self.charge(size_of::<Shape>() + size_of_val(&*shape.path) + dashes)?;
        self.shapes.get_or_insert_default().list.push(shape);
        Ok(())
    }
}

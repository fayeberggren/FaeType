//! Glyph outlines (`docs/design.md`, Outlines and variations):
//! `glyf` with composites, CFF and CFF2 charstrings, and the variation
//! instance whose coordinates and deltas they apply.
//!
//! Decoders emit `move`, `line`, `quad`, `cubic`, and `close` commands
//! through a [`Pen`] into a caller-provided buffer, in font units or under
//! a 2 × 3 transform, with every coordinate clamped to ±16 em after
//! variations. A contour is closed by [`Command::Close`], which implies a
//! line back to its start.

pub mod cff;
pub mod glyf;
pub mod variation;

use super::tables::{Error, Result, Tag};

/// The most decoder work one outline load may spend, as [`Work`] counts
/// it: 2²². The heaviest load of the test data's real fonts, glyph 1042
/// of color-fonts' noto_flags CFF build, spends 48,871, an 85th of it.
pub const MAX_WORK: u64 = 1 << 22;

/// An outline load's decoder work, counted as the decoder reaches it, and
/// the most it may spend: for `glyf`, each glyph its tree visits, each
/// component record, contour end, and point it reads, each point a
/// component's placement moves, and its `gvar` work
/// ([`variation::gvar`]); for CFF and CFF2, each charstring operator and
/// operand executed, each operand `blend` reads, and the charset entries
/// `seac`'s lookups may search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub spent: u64,
    pub limit: u64,
}

impl Work {
    pub fn new(limit: u64) -> Work {
        Work { spent: 0, limit }
    }

    /// Counts `units` of work before the decoder does it, failing when
    /// that passes the limit. O(1).
    pub fn charge(&mut self, units: u64) -> Result<()> {
        self.spent = self.spent.saturating_add(units);
        if self.spent > self.limit {
            return Err(Error::Limit("outline work"));
        }
        Ok(())
    }
}

/// A point: x and y.
pub type Point = [f32; 2];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    Move(Point),
    Line(Point),
    /// A quadratic curve through its control point to its end.
    Quad(Point, Point),
    /// A cubic curve through its two control points to its end.
    Cubic(Point, Point, Point),
    Close,
}

/// A 2 × 3 transform: (x, y) ↦ (a x + c y + e, b x + d y + f), as
/// `[a, b, c, d, e, f]`.
pub type Transform = [f32; 6];

pub const IDENTITY: Transform = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The point `p` under `t`. O(1).
pub fn apply(t: &Transform, [x, y]: Point) -> Point {
    [t[0] * x + t[2] * y + t[4], t[1] * x + t[3] * y + t[5]]
}

/// Where an outline's commands go: each point clamped to ±`limit` font
/// units, moved by an offset in font units, then transformed, into `out`.
/// A command drawn outside a contour opens one at the current point, and
/// moving or finishing closes an open one.
pub struct Pen<'a> {
    out: &'a mut Vec<Command>,
    transform: Transform,
    limit: f32,
    /// A shift in font units, which `seac` applies to its accent.
    pub offset: Point,
    open: bool,
}

impl<'a> Pen<'a> {
    pub fn new(out: &'a mut Vec<Command>, transform: Transform, units_per_em: u16) -> Pen<'a> {
        Pen {
            out,
            transform,
            limit: 16.0 * f32::from(units_per_em),
            offset: [0.0, 0.0],
            open: false,
        }
    }

    fn map(&self, [x, y]: Point) -> Point {
        let clamp = |value: f32| {
            if value.is_nan() {
                0.0
            } else {
                value.clamp(-self.limit, self.limit)
            }
        };
        apply(
            &self.transform,
            [clamp(x + self.offset[0]), clamp(y + self.offset[1])],
        )
    }

    /// The commands in the buffer.
    pub fn len(&self) -> usize {
        self.out.len()
    }

    pub fn is_empty(&self) -> bool {
        self.out.is_empty()
    }

    pub fn move_to(&mut self, p: Point) {
        self.close();
        self.out.push(Command::Move(self.map(p)));
        self.open = true;
    }

    pub fn line_to(&mut self, p: Point) {
        self.out.push(Command::Line(self.map(p)));
    }

    pub fn quad_to(&mut self, c: Point, p: Point) {
        self.out.push(Command::Quad(self.map(c), self.map(p)));
    }

    pub fn cubic_to(&mut self, c0: Point, c1: Point, p: Point) {
        self.out
            .push(Command::Cubic(self.map(c0), self.map(c1), self.map(p)));
    }

    /// Closes the open contour, if any.
    pub fn close(&mut self) {
        if self.open {
            self.out.push(Command::Close);
            self.open = false;
        }
    }
}

/// How an outline was stored, which decides whether its overlap flag can
/// be trusted ([overlapping contours](super::overlap)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A `glyf` glyph of `components` components, 0 for a simple glyph.
    Glyf {
        components: u32,
    },
    Cff,
    Cff2,
}

/// What a decoder reports of an outline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub kind: Kind,
    /// `OVERLAP_SIMPLE` on a simple glyph's first point, or
    /// `OVERLAP_COMPOUND` on any component, anywhere in the glyph's tree.
    pub overlap_flag: bool,
}

/// A CFF stem hint in font units: its edge and width, horizontal for an
/// `hstem`, whose edge is a y.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stem {
    pub horizontal: bool,
    pub position: f32,
    pub width: f32,
}

/// The most stems a CFF glyph may hint; more drops its hints.
pub const MAX_STEMS: usize = 96;

/// The stem hints of a CFF outline, for grid fitting: the stems, and each
/// `hintmask`'s mask, from the command it applies to on. Empty when the
/// hints were dropped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hints {
    pub stems: Vec<Stem>,
    pub masks: Vec<(usize, [u8; MAX_STEMS / 8])>,
}

impl Hints {
    pub fn clear(&mut self) {
        self.stems.clear();
        self.masks.clear();
    }
}

/// An axis tag and a user coordinate on it.
pub type Setting = (Tag, f32);

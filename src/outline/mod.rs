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
/// it: 2²¹. The heaviest load measured, glyph 1554 of Handjet's variable
/// build at a corner of its design space, spends 283.321, a 7th of it;
/// the test data's heaviest, glyph 1042 of color-fonts' noto_flags CFF
/// build, 48.871.
pub const MAX_WORK: u64 = 1 << 21;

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
    Close,
    Move(Point),
    Line(Point),
    /// A quadratic curve through its control point to its end.
    Quad(Point, Point),
    /// A cubic curve through its two control points to its end.
    Cubic(Point, Point, Point),
}

/// A 2 × 3 transform: (x, y) ↦ (a x + c y + e, b x + d y + f), as
/// `[a, b, c, d, e, f]`.
pub type Transform = [f32; 6];

pub const IDENTITY: Transform = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The point `p` under `t`. O(1).
pub fn apply(t: &Transform, [x, y]: Point) -> Point {
    [t[0] * x + t[2] * y + t[4], t[1] * x + t[3] * y + t[5]]
}

/// How a pen maps a point: moved by an offset in font units, clamped to
/// ±`limit` font units, NaN taken as 0, then transformed.
#[derive(Clone, Copy, Debug)]
pub struct Mapping {
    transform: Transform,
    /// Whether `transform` is [`IDENTITY`] bit for bit, under which a
    /// coordinate maps to itself plus 0, as `apply` computes it.
    identity: bool,
    limit: f32,
    /// A shift in font units, which `seac` applies to its accent.
    pub offset: Point,
}

impl Mapping {
    /// `p` moved, clamped, and transformed. Under the identity, `apply`'s
    /// `(1 x + 0 y) + 0` of a finite x is `x + 0`: x itself, or +0 for
    /// either zero, and its y likewise, which the fast form computes
    /// exactly. O(1).
    #[inline(always)]
    pub fn map(&self, [x, y]: Point) -> Point {
        let p = [
            self.clamp(x + self.offset[0]),
            self.clamp(y + self.offset[1]),
        ];
        if self.identity {
            [p[0] + 0.0, p[1] + 0.0]
        } else {
            apply(&self.transform, p)
        }
    }

    /// `value` clamped to ±`limit` by `f32::clamp`'s two comparisons,
    /// without its check that the limits are ordered, which they are, and
    /// NaN taken as 0. O(1).
    #[inline(always)]
    fn clamp(&self, value: f32) -> f32 {
        let limit = self.limit;
        let value = if value < -limit { -limit } else { value };
        let value = if value > limit { limit } else { value };
        if value.is_nan() { 0.0 } else { value }
    }

    /// Whether each of `points` maps to itself: under the identity and an
    /// offset of zero, a coordinate within ±`limit` other than −0 does.
    /// O(p) for p points.
    pub(crate) fn keeps(&self, points: &[Point]) -> bool {
        if !self.identity || self.offset != [0.0, 0.0] {
            return false;
        }
        // The largest magnitude's bits, past the limit's for NaN, and
        // whether any is −0.
        let (mut largest, mut negative_zero) = (0, false);
        for &value in points.as_flattened() {
            let bits = value.to_bits();
            largest = largest.max(bits & 0x7fff_ffff);
            negative_zero |= bits == 0x8000_0000;
        }
        largest <= self.limit.to_bits() && !negative_zero
    }

    /// The limit within which this mapping maps each coordinate other than
    /// −0 to itself, under the identity and an offset of zero; `None`
    /// otherwise. O(1).
    pub(crate) fn kept_limit(&self) -> Option<f32> {
        (self.identity && self.offset == [0.0, 0.0]).then_some(self.limit)
    }
}

/// Where an outline's commands go: each point mapped ([`Mapping`]) into
/// `out`. A command drawn outside a contour opens one at the current
/// point, and moving or finishing closes an open one.
pub struct Pen<'a> {
    out: &'a mut Vec<Command>,
    pub mapping: Mapping,
    open: bool,
}

impl<'a> Pen<'a> {
    pub fn new(out: &'a mut Vec<Command>, transform: Transform, units_per_em: u16) -> Pen<'a> {
        Pen {
            out,
            mapping: Mapping {
                identity: transform.map(f32::to_bits) == IDENTITY.map(f32::to_bits),
                transform,
                limit: 16.0 * f32::from(units_per_em),
                offset: [0.0, 0.0],
            },
            open: false,
        }
    }

    /// The commands in the buffer.
    pub fn len(&self) -> usize {
        self.out.len()
    }

    pub fn is_empty(&self) -> bool {
        self.out.is_empty()
    }

    #[inline]
    pub fn move_to(&mut self, p: Point) {
        self.close();
        self.out.push(Command::Move(self.mapping.map(p)));
        self.open = true;
    }

    #[inline]
    pub fn line_to(&mut self, p: Point) {
        self.out.push(Command::Line(self.mapping.map(p)));
    }

    #[inline]
    pub fn quad_to(&mut self, c: Point, p: Point) {
        let map = |p| self.mapping.map(p);
        self.out.push(Command::Quad(map(c), map(p)));
    }

    #[inline]
    pub fn cubic_to(&mut self, c0: Point, c1: Point, p: Point) {
        let command = if self.mapping.identity {
            let map = |[x, y]: Point| {
                [
                    self.mapping.clamp(x + self.mapping.offset[0]) + 0.0,
                    self.mapping.clamp(y + self.mapping.offset[1]) + 0.0,
                ]
            };
            Command::Cubic(map(c0), map(c1), map(p))
        } else {
            let map = |[x, y]: Point| {
                apply(
                    &self.mapping.transform,
                    [
                        self.mapping.clamp(x + self.mapping.offset[0]),
                        self.mapping.clamp(y + self.mapping.offset[1]),
                    ],
                )
            };
            Command::Cubic(map(c0), map(c1), map(p))
        };
        self.out.push(command);
    }

    /// Closes the open contour, if any.
    #[inline]
    pub fn close(&mut self) {
        if self.open {
            self.out.push(Command::Close);
            self.open = false;
        }
    }

    /// `count` slots after the commands, each [`Command::Close`], for a
    /// decoder that bounds its commands beforehand and closes the pen's
    /// open contour first, to write whole contours of mapped points into,
    /// each a store into a slice where a push checks for room; [`Pen::keep`]
    /// then keeps those it wrote. O(count).
    #[inline]
    pub(crate) fn slots(&mut self, count: usize) -> &mut [Command] {
        let start = self.out.len();
        self.out.resize(start + count, Command::Close);
        &mut self.out[start..]
    }

    /// Keeps the buffer's first `len` commands. O(1).
    pub(crate) fn keep(&mut self, len: usize) {
        self.out.truncate(len);
    }

    /// Whether every coordinate of the commands from `start` on lies
    /// within ±`limit`. O(c) for c commands.
    pub(crate) fn drawn_within(&self, start: usize, limit: f32) -> bool {
        let mut largest = 0;
        let mut take = |[x, y]: Point| {
            largest = largest.max((x.to_bits() & 0x7fff_ffff).max(y.to_bits() & 0x7fff_ffff));
        };
        for command in &self.out[start..] {
            match *command {
                Command::Move(p) | Command::Line(p) => take(p),
                Command::Quad(c, p) => {
                    take(c);
                    take(p);
                }
                Command::Cubic(c0, c1, p) => {
                    take(c0);
                    take(c1);
                    take(p);
                }
                Command::Close => {}
            }
        }
        largest <= limit.to_bits()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The mapping of a pen under `transform` at 1.000 units per em, whose
    /// limit is 16.000 units.
    fn mapping(transform: Transform) -> Mapping {
        Pen::new(&mut Vec::new(), transform, 1000).mapping
    }

    #[test]
    fn keeps_exactly_the_points_it_maps_to_themselves() {
        let bits = |p: Point| p.map(f32::to_bits);
        let identity = mapping(IDENTITY);
        let kept = [[16000.0, -16000.0], [0.0, 1.5], [-3.25, 7.0]];
        assert!(identity.keeps(&kept));
        for p in kept {
            assert_eq!(bits(identity.map(p)), bits(p));
        }
        // Past the limit, −0, NaN, and infinity each map elsewhere.
        for p in [
            [16000.5, 0.0],
            [0.0, -0.0],
            [f32::NAN, 0.0],
            [0.0, f32::INFINITY],
        ] {
            assert!(!identity.keeps(&[[1.0, 1.0], p]));
            assert_ne!(bits(identity.map(p)), bits(p));
        }
        // An offset or another transform keeps nothing.
        let offset = Mapping {
            offset: [1.0, 0.0],
            ..identity
        };
        assert!(!offset.keeps(&kept));
        assert!(!mapping([2.0, 0.0, 0.0, 2.0, 0.0, 0.0]).keeps(&kept));
    }
}

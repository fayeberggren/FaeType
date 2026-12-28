//! Glyph outlines (`docs/design.md`, Outlines and variations):
//! `glyf` with composites, CFF and CFF2 charstrings, and the variation
//! instance whose coordinates and deltas they apply.
//!
//! Decoders emit `move`, `line`, `quad`, `cubic`, and `close` commands
//! through a [`Pen`] into a caller-provided buffer, in font units or under
//! a 2 × 3 transform, with every coordinate clamped after variations to
//! ±65.535 units, or ±16 em where that is more. A contour is closed by
//! [`Command::Close`], which implies a line back to its start.

pub mod cff;
pub mod glyf;
pub mod variation;

use std::ops::Range;
use std::sync::OnceLock;

use super::flatten::{Flattener, Polygons};
use super::raster::UNIT;
use super::tables::cff::{Cff, Cids, HintValues};
use super::tables::glyf::Loca;
use super::tables::gvar::Gvar;
use super::tables::metrics::{Head, Header, Metrics};
use super::tables::var::Store;
use super::tables::{Error, Font, Result, Tag};

/// The most decoder work one outline load may spend, as [`Work`] counts
/// it: 3 × 2²¹, 1,94 times the 3.247.831 of the heaviest load found in
/// searching variable fonts' design spaces: glyph 1554 of Handjet at
/// `wght` 100, `ELGR` 1,35, and `ELSH` 15,5, where more of its tuples apply
/// than at any corner.
pub const MAX_WORK: u64 = 3 << 21;

/// An outline load's decoder work, counted as the decoder reaches it, and
/// the most it may spend: for `glyf`, each glyph its tree visits, six
/// units for each component record it reads, each contour end and point it
/// reads, each point a component's placement moves, and its `gvar` work
/// ([`variation::gvar`]); for CFF and CFF2, each charstring operator and
/// operand executed, and each operand `blend` reads. Phantom points read
/// without their outline ([`glyf::phantoms`]) count each glyph on the way,
/// six units for each component record there, and their `gvar` work
/// ([`variation::move_phantoms`]).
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

/// The largest magnitude of a face's coordinates and metrics, in font
/// units: 65.535, so that no 16-bit value of its tables is cut, or 16 em
/// where that is more. O(1).
pub(crate) fn limit(units_per_em: u16) -> f32 {
    (16.0 * f32::from(units_per_em)).max(f32::from(u16::MAX))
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
    /// `transform` for the coordinates of a font of `units_per_em`, moved by
    /// nothing. O(1).
    fn new(transform: Transform, units_per_em: u16) -> Mapping {
        Mapping {
            identity: transform.map(f32::to_bits) == IDENTITY.map(f32::to_bits),
            transform,
            limit: limit(units_per_em),
            offset: [0.0, 0.0],
        }
    }

    /// `p` moved, clamped, and transformed. O(1).
    #[inline(always)]
    pub fn map(&self, p: Point) -> Point {
        let [p] = self.map_each([p]);
        p
    }

    /// Each of `points` moved, clamped, and transformed. O(p) for p points.
    #[inline(always)]
    fn map_each<const N: usize>(&self, mut points: [Point; N]) -> [Point; N] {
        // Under the identity, `apply`'s `(1 x + 0 y) + 0` of a finite x is
        // `x + 0`: x itself, or +0 for either zero, and its y likewise.
        // Adding −0 instead leaves every value as it is.
        let zero = if self.identity { 0.0 } else { -0.0 };
        for p in &mut points {
            *p = [p[0] + self.offset[0], p[1] + self.offset[1]];
        }
        for value in points.as_flattened_mut() {
            *value = self.clamp(*value) + zero;
        }
        if !self.identity {
            points = points.map(|p| apply(&self.transform, p));
        }
        points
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
            mapping: Mapping::new(transform, units_per_em),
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
        let [c, p] = self.mapping.map_each([c, p]);
        self.out.push(Command::Quad(c, p));
    }

    // Drawn in place rather than by a call, a CFF2 load's curves save it 1 %
    // of its instructions.
    #[inline(always)]
    pub fn cubic_to(&mut self, c0: Point, c1: Point, p: Point) {
        let [c0, c1, p] = self.mapping.map_each([c0, c1, p]);
        self.out.push(Command::Cubic(c0, c1, p));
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
}

/// Destination for decoded outline commands (`glyf`, `CFF `, `CFF2`): either a
/// [`Pen`] (or `glyf`'s pre-reserved command slots) recording [`Command`]s, or
/// a [`FlattenPen`] streaming mapped points straight into
/// [`Polygons`].
pub(crate) trait Sink {
    /// Midpoint of `(ax, ay)` and `(bx, by)` in font units; identity-kept
    /// command slots add `+ 0.0` to match [`Mapping::map`]'s canonical zero.
    /// O(1).
    #[inline(always)]
    fn implied_mid(&self, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
        ((ax + bx) * 0.5, (ay + by) * 0.5)
    }
    /// Closes any open contour and starts a new contour at `(x, y)`. O(1).
    fn move_to(&mut self, x: f32, y: f32);
    /// Appends a line segment to `(x, y)`. O(1).
    fn line_to(&mut self, x: f32, y: f32);
    /// Appends a quadratic curve through `(cx, cy)` to `(px, py)`. O(1) for
    /// [`Pen`], O(min(s, limit)) for [`FlattenPen`] sampling s pieces within
    /// its point limit.
    fn quad_to(&mut self, cx: f32, cy: f32, px: f32, py: f32);
    /// Appends a cubic curve through `(c0x, c0y)` and `(c1x, c1y)` to
    /// `(px, py)`. O(1) for [`Pen`], O(min(s, limit)) for [`FlattenPen`]
    /// sampling s pieces within its point limit.
    fn cubic_to(&mut self, c0x: f32, c0y: f32, c1x: f32, c1y: f32, px: f32, py: f32);
    /// Closes the current contour if one is open. O(1).
    fn close(&mut self);
}

/// A [`Sink`] for CFF and CFF2 outlines, which also offset points (`seac`)
/// and index commands (`hintmask`).
pub(crate) trait CffSink: Sink {
    /// Whether the sink takes only the charstring's width, after which the
    /// interpreter stops.
    const WIDTH: bool = false;
    /// Takes the operand that a CFF charstring has for its width, when it has
    /// one. O(1).
    #[inline(always)]
    fn width(&mut self, _operand: f32) {}
    /// Whether the sink takes the deltas of every `blend` and the operands of
    /// every operator that clears the stack.
    const LAYERS: bool = false;
    /// Takes `deltas` before `blend` adds them to `count` operands, the first
    /// at `place` on the stack: together for each of these, one for each region
    /// of the item variation data `vsindex`. O(d) for d deltas.
    #[inline(always)]
    fn blend(&mut self, _place: usize, _count: usize, _deltas: &[f32], _vsindex: u16) {}
    /// Takes an operator, its second byte after 12, and all operands on the
    /// stack, before it runs: any but `blend`. O(as for the sink).
    #[inline(always)]
    fn operator(&mut self, _op: [u8; 2], _operands: &[f32]) {}
    /// Sets the font-unit offset applied to subsequent points. O(1).
    fn set_offset(&mut self, offset: Point);
    /// Number of commands emitted so far, matching [`Pen::len`] so `hintmask`
    /// command indices agree across sinks. O(1).
    fn len(&self) -> usize;
}

impl CffSink for Pen<'_> {
    #[inline(always)]
    fn set_offset(&mut self, offset: Point) {
        self.mapping.offset = offset;
    }

    #[inline(always)]
    fn len(&self) -> usize {
        Pen::len(self)
    }
}

impl Sink for Pen<'_> {
    #[inline(always)]
    fn move_to(&mut self, x: f32, y: f32) {
        Pen::move_to(self, [x, y]);
    }

    #[inline(always)]
    fn line_to(&mut self, x: f32, y: f32) {
        Pen::line_to(self, [x, y]);
    }

    #[inline(always)]
    fn quad_to(&mut self, cx: f32, cy: f32, px: f32, py: f32) {
        Pen::quad_to(self, [cx, cy], [px, py]);
    }

    #[inline(always)]
    fn cubic_to(&mut self, c0x: f32, c0y: f32, c1x: f32, c1y: f32, px: f32, py: f32) {
        Pen::cubic_to(self, [c0x, c0y], [c1x, c1y], [px, py]);
    }

    #[inline(always)]
    fn close(&mut self) {
        Pen::close(self);
    }
}

/// Minimum non-zero magnitude (`2^-70`) for a diagonal transform entry so
/// pre-multiplying by [`UNIT`] (`256.0`) preserves exact IEEE-754 rounding
/// for coordinates quantised to multiples of `2^-16` (simple `glyf` and CFF1)
/// without subnormals.
const MIN_PREMULT: f32 = f32::from_bits((127 - 70) << 23);

/// Clamps a finite coordinate to `[-limit, limit]`. O(1).
#[inline(always)]
fn clamp_finite(value: f32, limit: f32) -> f32 {
    let neg = -limit;
    let v = if value > neg { value } else { neg };
    if v < limit { v } else { limit }
}

/// Precomputed transform for direct outline-to-polygons flattening: maps
/// font-unit points straight into `f64` raster units (`1/256 px`), each
/// within ±4.000.000 px and so within the flattener's coordinate limit.
#[derive(Clone, Copy)]
pub(crate) struct FlattenMap {
    mapping: Mapping,
    /// `transform[1]` and `transform[2]` are `+0.0`, so `apply` reduces to
    /// `[t[0] * x + t[4], t[3] * y + t[5]]`.
    diagonal: bool,
    /// Pre-multiplied `[t[0]*256, t[3]*256, t[4]*256, t[5]*256]` for
    /// `2^-16`-quantised finite coordinates (simple `glyf` and CFF1) when
    /// `diagonal` and every non-zero entry has magnitude
    /// `>= MIN_PREMULT`.
    pub(crate) premult_units: Option<[f32; 4]>,
}

impl FlattenMap {
    /// Builds a direct outline-to-raster-unit mapper for `transform` and
    /// `units_per_em`, `None` when it may map a point past ±4.000.000 px.
    /// O(1).
    #[inline]
    pub(crate) fn new(transform: Transform, units_per_em: u16) -> Option<Self> {
        let mapping = Mapping::new(transform, units_per_em);
        let limit = f64::from(mapping.limit);
        let [a, b, c, d, e, f] = transform;
        let bound = |x: f32, y: f32, offset: f32| {
            let [x, y, offset] = [x, y, offset].map(|v| f64::from(v).abs());
            x * limit + y * limit + offset
        };
        if !(bound(a, c, e) <= 4_000_000.0 && bound(b, d, f) <= 4_000_000.0) {
            return None;
        }
        let diagonal = b.to_bits() == 0 && c.to_bits() == 0;
        let units = [a, d, e, f];
        let exact = |v: &f32| *v == 0.0 || v.abs() >= MIN_PREMULT;
        Some(Self {
            mapping,
            diagonal,
            premult_units: (diagonal && units.iter().all(exact))
                .then(|| units.map(|v| v * UNIT as f32)),
        })
    }

    /// Maps a guaranteed-finite `p` under pre-multiplied raster-unit diagonal
    /// coefficients `[sx*256, sy*256, tx*256, ty*256]`. O(1).
    #[inline(always)]
    fn map_units_premult(&self, [x, y]: Point, units: [f32; 4]) -> [f64; 2] {
        let limit = self.mapping.limit;
        let x = clamp_finite(x, limit);
        let y = clamp_finite(y, limit);
        [
            f64::from(units[0] * x + units[2]),
            f64::from(units[1] * y + units[3]),
        ]
    }

    /// Maps `p` straight into `f64` raster units for any transform or
    /// offset. O(1).
    #[inline(always)]
    pub(crate) fn map_units(&self, p: Point) -> [f64; 2] {
        if self.diagonal && self.mapping.offset == [0.0, 0.0] {
            let x = self.mapping.clamp(p[0]);
            let y = self.mapping.clamp(p[1]);
            let t = &self.mapping.transform;
            let unit = f64::from(UNIT);
            [
                f64::from(t[0] * x + t[4]) * unit,
                f64::from(t[3] * y + t[5]) * unit,
            ]
        } else {
            self.map_units_general(p)
        }
    }

    /// General fallback of [`FlattenMap::map_units`] for off-diagonal
    /// transforms (e.g. rotated COLRv1 layers) or non-zero offsets. O(1).
    #[cold]
    #[inline(never)]
    fn map_units_general(&self, p: Point) -> [f64; 2] {
        let mapped = self.mapping.map(p);
        let unit = f64::from(UNIT);
        [f64::from(mapped[0]) * unit, f64::from(mapped[1]) * unit]
    }
}

/// [`Sink`] that maps outline commands (`glyf`, `CFF `, `CFF2`) straight into
/// an owned [`Flattener`], skipping intermediate [`Command`] buffering.
/// `PREMULT` is true when `map.premult_units` holds exact pre-multiplied
/// diagonal raster-unit coefficients and coordinates are guaranteed finite
/// multiples of `2^-16` (simple unvaried `glyf` and CFF1). `COUNT` is true
/// for CFF/CFF2, whose pens are [`CffSink`]s that count commands and offset
/// points, and false for `glyf`, which needs neither.
pub(crate) struct FlattenPen<'a, const PREMULT: bool, const COUNT: bool> {
    flattener: Flattener<'a>,
    map: FlattenMap,
    units: [f32; 4],
    offset_zero: bool,
    commands: usize,
    open: bool,
}

impl<'a, const PREMULT: bool, const COUNT: bool> FlattenPen<'a, PREMULT, COUNT> {
    /// Creates a direct-flattening pen owning `flattener` with `map`. When
    /// `PREMULT` is true, `map.premult_units` must be `Some`. O(1).
    #[inline(always)]
    pub(crate) fn new(flattener: Flattener<'a>, map: FlattenMap) -> Self {
        let units = if PREMULT {
            map.premult_units.expect("PREMULT requires premult_units")
        } else {
            [0.0; 4]
        };
        Self {
            flattener,
            map,
            units,
            offset_zero: true,
            commands: 0,
            open: false,
        }
    }

    /// Finishes the owned flattener and returns the sampled point count, or
    /// `None` if the sample limit was exceeded. O(1).
    #[inline(always)]
    pub(crate) fn finish(self) -> Option<usize> {
        self.flattener.finish()
    }

    /// Maps one font-unit point into `f64` raster units. O(1).
    #[inline(always)]
    fn map_point(&self, p: Point) -> [f64; 2] {
        if PREMULT {
            if !COUNT || self.offset_zero {
                self.map.map_units_premult(p, self.units)
            } else {
                self.map.map_units_general(p)
            }
        } else {
            self.map.map_units(p)
        }
    }
}

impl<const PREMULT: bool> CffSink for FlattenPen<'_, PREMULT, true> {
    #[inline(always)]
    fn set_offset(&mut self, offset: Point) {
        self.map.mapping.offset = offset;
        self.offset_zero = offset == [0.0, 0.0];
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.commands
    }
}

impl<const PREMULT: bool, const COUNT: bool> Sink for FlattenPen<'_, PREMULT, COUNT> {
    #[inline(always)]
    fn move_to(&mut self, x: f32, y: f32) {
        if COUNT {
            self.commands += 1 + usize::from(self.open);
            self.open = true;
        }
        let u = self.map_point([x, y]);
        self.flattener.move_to_units(u);
    }

    #[inline(always)]
    fn line_to(&mut self, x: f32, y: f32) {
        if COUNT {
            self.commands += 1;
        }
        let u = self.map_point([x, y]);
        self.flattener.line_to_units(u);
    }

    #[inline(always)]
    fn quad_to(&mut self, cx: f32, cy: f32, px: f32, py: f32) {
        if COUNT {
            self.commands += 1;
        }
        let c = self.map_point([cx, cy]);
        let p = self.map_point([px, py]);
        self.flattener.quad_to_units(c, p);
    }

    #[inline(never)]
    fn cubic_to(&mut self, c0x: f32, c0y: f32, c1x: f32, c1y: f32, px: f32, py: f32) {
        if COUNT {
            self.commands += 1;
        }
        let c0 = self.map_point([c0x, c0y]);
        let c1 = self.map_point([c1x, c1y]);
        let p = self.map_point([px, py]);
        self.flattener.cubic_to_units(c0, c1, p);
    }

    #[inline(always)]
    fn close(&mut self) {
        if COUNT && self.open {
            self.commands += 1;
            self.open = false;
        }
        self.flattener.close();
    }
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

/// Buffers reused across `glyf`, CFF, and CFF2 outline loads.
#[derive(Debug, Default)]
pub(crate) struct Scratch {
    glyf: glyf::Scratch,
    cff: cff::Scratch,
    pub(crate) hints: Hints,
}

/// Where an outline is read in a face's variation space, away from the
/// default location: its normalised coordinates and the lazily computed
/// region scalars of `gvar` and `CFF2`.
#[derive(Default)]
pub(crate) struct At {
    pub(crate) coords: Vec<i32>,
    gvar: OnceLock<Vec<f32>>,
    cff2: OnceLock<Vec<f32>>,
}

impl At {
    pub(crate) fn new(coords: Vec<i32>) -> At {
        At {
            coords,
            ..Default::default()
        }
    }

    /// Computes and caches `gvar`'s shared-tuple scalars. O(r × a) for r
    /// shared tuples and a axes.
    #[cold]
    fn init_gvar(&self, gvar: Gvar<'_>) -> &[f32] {
        self.gvar.get_or_init(|| gvar.scalars(&self.coords))
    }

    /// Computes and caches `CFF2`'s region scalars. O(r × a) for r regions
    /// and a axes.
    #[cold]
    fn init_cff2(&self, store: Store<'_>) -> &[f32] {
        self.cff2.get_or_init(|| store.scalars(&self.coords))
    }
}

/// Parses and caches a face's CFF table on first use, logging a malformed one.
/// O(as for [`Cff::parse`]).
#[cold]
fn parse_cff<'a>(
    read: &'a OnceLock<Option<Box<Cff>>>,
    table: &[u8],
    second: bool,
    id: u64,
) -> &'a Option<Box<Cff>> {
    read.get_or_init(|| match Cff::parse(table, second) {
        Ok(cff) => Some(Box::new(cff)),
        Err(error) => {
            crate::log::line(format_args!("face {id} has no outlines: {error}"));
            None
        }
    })
}

/// How a face's glyphs are stored: `glyf` with `loca`, `CFF `, `CFF2`, or
/// none (a bitmap-only face, whose glyphs draw nothing here).
pub(crate) struct Outlines {
    units_per_em: u16,
    kind: Kind,
}

struct Glyf {
    glyf: Range<usize>,
    loca: Range<usize>,
    hmtx: Range<usize>,
    long_loca: bool,
    glyph_count: u16,
    hhea_metrics: u16,
    vertical: (i16, i16),
}

impl Glyf {
    /// Checked `loca` table slice. O(1).
    #[inline(always)]
    fn loca<'a>(&self, data: &'a [u8]) -> Loca<'a> {
        Loca::checked(&data[self.loca.clone()], self.long_loca, self.glyph_count)
    }
}

enum Kind {
    Glyf(Glyf),
    /// In a table of `CFF ` or, for the `second` version, `CFF2`.
    Cff {
        table: Range<usize>,
        id: u64,
        second: bool,
        /// Its structure, `None` for a malformed one, read for the first glyph.
        read: OnceLock<Option<Box<Cff>>>,
    },
    None,
}

impl Outlines {
    /// Finds `font`'s outline tables (`glyf` and `loca`, `CFF2`, or `CFF `),
    /// clamping `*glyph_count` to what `loca` has room for and checking `loca`.
    /// O(t + g) for t tables and g glyphs' `loca` entries.
    pub(crate) fn open(
        font: &Font,
        id: u64,
        head: &Head,
        hhea: &Header,
        hmtx: Range<usize>,
        glyph_count: &mut u16,
    ) -> Result<Outlines> {
        let glyf = font
            .place(Tag::new(b"glyf"))
            .zip(font.place(Tag::new(b"loca")));
        let cff = |tag, second| Some((font.place(Tag::new(tag))?, second));
        let kind = if let Some((glyf, loca)) = glyf {
            // A subset may count glyphs that its `loca` has no place for.
            let room = Loca::room(loca.len(), head.long_loca);
            *glyph_count = (*glyph_count).min(room.try_into().unwrap_or(u16::MAX));
            Loca::new(&font.data()[loca.clone()], head.long_loca, *glyph_count)?;
            Kind::Glyf(Glyf {
                glyf,
                loca,
                hmtx,
                long_loca: head.long_loca,
                glyph_count: *glyph_count,
                hhea_metrics: hhea.metrics,
                vertical: (hhea.ascender, hhea.descender),
            })
        } else if let Some((table, second)) = cff(b"CFF2", true).or_else(|| cff(b"CFF ", false)) {
            Kind::Cff {
                table,
                id,
                second,
                read: OnceLock::new(),
            }
        } else {
            Kind::None
        };
        Ok(Outlines {
            units_per_em: head.units_per_em,
            kind,
        })
    }

    /// Whether the outlines are stored in `glyf`. O(1).
    pub(crate) fn is_glyf(&self) -> bool {
        matches!(self.kind, Kind::Glyf(_))
    }

    /// The structure of its CFF table of either version, and the table. A
    /// malformed one is logged once and yields `None`. O(as for [`Cff::parse`])
    /// on the first call, then O(1).
    #[inline(always)]
    fn charstrings<'a>(&'a self, data: &'a [u8]) -> Option<(&'a Cff, &'a [u8])> {
        let Kind::Cff {
            table,
            id,
            second,
            read,
        } = &self.kind
        else {
            return None;
        };
        let table = &data[table.clone()];
        let cff = match read.get() {
            Some(cff) => cff,
            None => parse_cff(read, table, *second, *id),
        };
        Some((cff.as_deref()?, table))
    }

    /// The structure of `CFF ` (not `CFF2`) and its bytes. O(1) after the
    /// first call.
    fn cff<'a>(&'a self, data: &'a [u8]) -> Option<(&'a Cff, &'a [u8])> {
        match self.kind {
            Kind::Cff { second: false, .. } => self.charstrings(data),
            _ => None,
        }
    }

    /// Builds a `glyf` source from the face's tables and lazily computed `gvar`
    /// scalars. O(r × a) once when varied for r shared tuples and a axes, else O(1).
    #[inline(always)]
    fn glyf_source<'a>(
        &self,
        data: &'a [u8],
        at: Option<&'a At>,
        vmtx: impl FnOnce(&'a [u8]) -> Option<Metrics<'a>>,
        gvar: impl FnOnce(&'a [u8]) -> Option<Gvar<'a>>,
    ) -> Option<glyf::Source<'a>> {
        let Kind::Glyf(g) = &self.kind else {
            return None;
        };
        Some(glyf::Source {
            glyf: &data[g.glyf.clone()],
            loca: g.loca(data),
            hmtx: Metrics::checked(&data[g.hmtx.clone()], g.hhea_metrics),
            vmtx: vmtx(data),
            vertical: g.vertical,
            gvar: at.and_then(|at| {
                let table = gvar(data)?;
                let scalars = match at.gvar.get() {
                    Some(scalars) => scalars,
                    None => at.init_gvar(table),
                };
                Some(table.at(scalars))
            }),
        })
    }

    /// The charstrings source and lazily computed `CFF2` region scalars.
    /// O(r × a) once when varied for r regions and a axes, else O(1) after
    /// the first parse.
    #[inline(always)]
    fn cff_source<'a>(&'a self, data: &'a [u8], at: Option<&'a At>) -> Option<cff::Source<'a>> {
        let (cff, data) = self.charstrings(data)?;
        let store = cff
            .variation_store(data)
            .and_then(|store| Store::new(store).ok());
        let scalars = match (store, at) {
            (Some(store), Some(at)) => match at.cff2.get() {
                Some(scalars) => scalars,
                None => at.init_cff2(store),
            },
            _ => &[],
        };
        Some(cff::Source {
            data,
            cff,
            store,
            scalars,
        })
    }

    /// Whether the face has readable outlines of any format, without checking
    /// its CFF Private DICTs. O(1) after the first CFF parse.
    pub(crate) fn present(&self, data: &[u8]) -> bool {
        self.is_glyf() || self.charstrings(data).is_some()
    }

    /// Whether the face has drawable outlines: any `glyf` table, or a CFF
    /// table with at least one readable font Private DICT. O(1) with `glyf`,
    /// else O(b + f) on the first call for b bytes of directories and f fonts.
    pub(crate) fn can_draw(&self, data: &[u8]) -> bool {
        self.is_glyf()
            || self.charstrings(data).is_some_and(|(cff, table)| {
                (0..cff.fonts()).any(|font| cff.private(table, font).is_ok())
            })
    }

    /// The glyph names of a name-keyed `CFF ` font's charset, `None` for any
    /// other face. O(g + b) for g glyphs and names of b bytes together.
    pub(crate) fn glyph_names<'a>(&'a self, data: &'a [u8]) -> Option<Vec<&'a [u8]>> {
        self.cff(data).and_then(|(c, t)| c.glyph_names(t))
    }

    /// The built-in encoding of a name-keyed `CFF ` font, `None` for any
    /// other face. O(g) for g glyphs.
    pub(crate) fn encoding(&self, data: &[u8]) -> Option<[u16; 256]> {
        self.cff(data).and_then(|(c, t)| c.encoding(t))
    }

    /// The glyphs of a CID-keyed `CFF ` font by CID, `None` for any other
    /// face. O(g + m) for g glyphs and the largest CID, m.
    pub(crate) fn cids(&self, data: &[u8]) -> Option<Cids> {
        self.cff(data).and_then(|(c, t)| c.cids(t))
    }

    /// The CFF font index of `glyph`, restricted to `CFF ` (not `CFF2`) when
    /// `cff1` is set. O(log r) for r FDSelect ranges.
    pub(crate) fn font(&self, data: &[u8], glyph: u16, cff1: bool) -> Option<usize> {
        let (cff, table) = if cff1 {
            self.cff(data)
        } else {
            self.charstrings(data)
        }?;
        Some(cff.font(table, glyph).unwrap_or(0))
    }

    /// Whether a `glyf` face's glyphs make sense only once their bytecode has
    /// run. O(g + c) for g glyphs of c component records.
    pub(crate) fn needs_bytecode(&self, data: &[u8]) -> bool {
        let Kind::Glyf(g) = &self.kind else {
            return false;
        };
        let (glyf, loca) = (&data[g.glyf.clone()], g.loca(data));
        glyf::face_needs_bytecode(self.units_per_em, glyf, &loca, g.glyph_count)
    }

    /// For a `glyf` glyph, `Some(result)` with its header bounds (`None` for
    /// an empty glyph, `Err` for a malformed one); `None` for any other
    /// format. O(1).
    pub(crate) fn header_bounds(
        &self,
        data: &[u8],
        glyph: u16,
    ) -> Option<Result<Option<[i16; 4]>>> {
        let Kind::Glyf(g) = &self.kind else {
            return None;
        };
        let (glyf, loca) = (&data[g.glyf.clone()], g.loca(data));
        Some(super::tables::glyf::glyph(glyf, &loca, glyph).map(|h| h.map(|h| h.bounds)))
    }

    /// Calls `build` with each font's CFF alignment-zone values at `at`, in
    /// font order; empty without a valid CFF table. O(b) for b bytes of
    /// Private DICTs.
    pub(crate) fn hint_values<T>(
        &self,
        data: &[u8],
        at: Option<&At>,
        mut build: impl FnMut(Option<&HintValues>) -> T,
    ) -> Vec<T> {
        let Some(s) = self.cff_source(data, at) else {
            return Vec::new();
        };
        let one = |font| build(s.cff.hint_values(s.data, font, s.scalars).ok().as_ref());
        (0..s.cff.fonts()).map(one).collect()
    }

    /// The phantom points of `glyph` at `at`: its left, right, top, and
    /// bottom, read within `work`'s limit; `None` without `glyf`.
    /// O(as for [`glyf::phantoms`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn phantoms<'a>(
        &self,
        data: &'a [u8],
        at: Option<&'a At>,
        vmtx: impl FnOnce(&'a [u8]) -> Option<Metrics<'a>>,
        gvar: impl FnOnce(&'a [u8]) -> Option<Gvar<'a>>,
        glyph: u16,
        scratch: &mut Scratch,
        work: &mut Work,
    ) -> Option<Result<[Point; 4]>> {
        let source = self.glyf_source(data, at, vmtx, gvar)?;
        let coords = at.map_or(&[][..], |at| &at.coords);
        Some(glyf::phantoms(
            &source,
            glyph,
            coords,
            &mut scratch.glyf,
            work,
        ))
    }

    /// Draws `glyph` under `transform` into `out`, its CFF stem hints into
    /// `scratch.hints`, within `work`'s limit. O(min(w, limit)) for w work units.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commands<'a>(
        &'a self,
        data: &'a [u8],
        at: Option<&'a At>,
        vmtx: impl FnOnce(&'a [u8]) -> Option<Metrics<'a>>,
        gvar: impl FnOnce(&'a [u8]) -> Option<Gvar<'a>>,
        glyph: u16,
        transform: Transform,
        scratch: &mut Scratch,
        work: &mut Work,
        out: &mut Vec<Command>,
    ) -> Result<()> {
        let mut pen = Pen::new(out, transform, self.units_per_em);
        if let Some(source) = self.glyf_source(data, at, vmtx, gvar) {
            let coords = at.map_or(&[][..], |at| &at.coords);
            glyf::outline(&source, glyph, coords, &mut scratch.glyf, &mut pen, work)
        } else if let Some(source) = self.cff_source(data, at) {
            let (hints, cff) = (&mut scratch.hints, &mut scratch.cff);
            cff::outline_into(&source, glyph, hints, cff, &mut pen, work)
        } else {
            Ok(())
        }
    }

    /// Streams `glyph`'s unfitted outline under `map` directly into `polygons`
    /// within `work`'s limit and `limit` flattened points, collecting its CFF
    /// stem hints into `scratch.hints`. O(p + min(s, limit)) for p outline
    /// points and s points sampled.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flatten<'a>(
        &'a self,
        data: &'a [u8],
        at: Option<&'a At>,
        vmtx: impl FnOnce(&'a [u8]) -> Option<Metrics<'a>>,
        gvar: impl FnOnce(&'a [u8]) -> Option<Gvar<'a>>,
        glyph: u16,
        map: FlattenMap,
        scratch: &mut Scratch,
        work: &mut Work,
        polygons: &mut Polygons,
        limit: usize,
    ) -> (Result<()>, Option<usize>) {
        if let Some(source) = self.glyf_source(data, at, vmtx, gvar) {
            let coords = at.map_or(&[][..], |at| &at.coords);
            let glyf = &mut scratch.glyf;
            glyf::outline_flatten(&source, glyph, coords, glyf, map, polygons, limit, work)
        } else if let Some(source) = self.cff_source(data, at) {
            let (hints, cff) = (&mut scratch.hints, &mut scratch.cff);
            cff::outline_flatten(&source, glyph, hints, cff, map, polygons, limit, work)
        } else {
            (Ok(()), Some(0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_a_face_to_16_em_and_no_less_than_a_16_bit_value() {
        assert_eq!([16, 1000, 4095].map(limit), [65_535.0; 3]);
        assert_eq!([4096, 16384].map(limit), [65_536.0, 262_144.0]);
    }

    /// The mapping of a pen under `transform` at 1.000 units per em, whose
    /// limit is 65.535 units.
    fn mapping(transform: Transform) -> Mapping {
        Pen::new(&mut Vec::new(), transform, 1000).mapping
    }

    #[test]
    fn keeps_exactly_the_points_it_maps_to_themselves() {
        let bits = |p: Point| p.map(f32::to_bits);
        let identity = mapping(IDENTITY);
        let kept = [[65535.0, -65535.0], [0.0, 1.5], [-3.25, 7.0]];
        assert!(identity.keeps(&kept));
        for p in kept {
            assert_eq!(bits(identity.map(p)), bits(p));
        }
        // Past the limit, −0, NaN, and infinity each map elsewhere.
        for p in [
            [65535.5, 0.0],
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

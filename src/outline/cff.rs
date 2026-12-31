//! The Type 2 charstring interpreter of `CFF ` and `CFF2` (Adobe TN 5177,
//! the CFF2 chapter), bounded as HarfBuzz bounds it
//! (`hb-cff-interp-cs-common.hh`): an operand stack of 48 in CFF and 513 in
//! CFF2, subroutines nested at most 10 deep, and at most 200.000 operators
//! and operands per glyph, counted across its subroutine calls and `seac`
//! components (`HB_CFF_MAX_OPS`).
//!
//! It draws every path operator, `flex` and its variants as their two
//! curves, and `seac` as its base glyph and accent through Standard
//! Encoding and the charset; collects stem hints (`hstem`, `vstem`, their
//! `hm` forms, and `hintmask`'s masks) for grid fitting, dropping them for
//! a negative width other than an edge hint's −20 or −21 or more than 96
//! stems, and clamping the rest to the glyph's bounds; skips `cntrmask`,
//! and `dotsection`, which leaves the stack as it was in CFF and clears it
//! in CFF2, as in HarfBuzz; and evaluates CFF2's `blend` against the
//! instance's region scalars under the item variation data `vsindex`
//! selects. CFF's arithmetic, storage, and conditional operators compute in
//! 16.16 as FreeType does (`psintrp.c`), but `random` always gives 0,5, so
//! that a glyph draws the same each time; CFF2, which removed them, fails
//! on them.
//!
//! A load counts its work as it goes ([`Work`]) and fails once that passes
//! the caller's limit, before the work it would do: each operator and
//! operand, and each operand a `blend` reads, which costs that much even
//! without regions, where it leaves the stack as it was.

use std::fmt;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

use super::super::tables::cff::{Cff, Index};
use super::super::tables::var::Store;
use super::super::tables::{Error, Result, TRUNCATED};
use super::{CffSink, Hints, MAX_STEMS, Pen, Point, Sink, Stem, Work};

/// The operand stack's depth in CFF and in CFF2.
pub const CFF_STACK: usize = 48;
pub const CFF2_STACK: usize = 513;
/// The deepest subroutine nesting.
pub const MAX_SUBR_DEPTH: u32 = 10;
/// The most operators and operands one glyph may execute.
pub const MAX_OPS: u32 = 200_000;

/// The elements of the array `put` and `get` store operands in.
const TRANSIENT: usize = 32;

/// The most regions whose scalars a load keeps for `blend`: a blend of
/// n ≥ 1 values over k regions reads n × (k + 1) operands, which the stack
/// of [`CFF2_STACK`] holds only for k ≤ 512; a blend of none reads no
/// scalar.
const MAX_BLEND_REGIONS: usize = CFF2_STACK - 1;

/// A region whose scalar is not 0, by its place in the item variation
/// data, with its scalar.
type ActiveRegion = (u16, f32);

/// Active regions for one `vsindex` at a fixed variation location, stored
/// inline for the common case of at most 4 active regions.
#[derive(Debug)]
enum ActiveList {
    Inline { len: u8, items: [ActiveRegion; 4] },
    Heap(Box<[ActiveRegion]>),
}

impl ActiveList {
    /// Collects the non-zero region scalars for `regions` in order.
    /// O(k) for k regions.
    fn from_regions(regions: &[[u8; 2]], scalars: &[f32]) -> ActiveList {
        let mut inline = [(0u16, 0.0f32); 4];
        let mut len = 0usize;
        let mut heap: Option<Vec<ActiveRegion>> = None;
        for (at, &region) in (0u16..).zip(regions) {
            let scalar = scalars
                .get(usize::from(u16::from_be_bytes(region)))
                .copied()
                .unwrap_or(0.0);
            if scalar != 0.0 {
                if let Some(vec) = &mut heap {
                    vec.push((at, scalar));
                } else if len < 4 {
                    inline[len] = (at, scalar);
                    len += 1;
                } else {
                    let mut vec = Vec::with_capacity(8);
                    vec.extend_from_slice(&inline);
                    vec.push((at, scalar));
                    heap = Some(vec);
                }
            }
        }
        match heap {
            Some(vec) => ActiveList::Heap(vec.into_boxed_slice()),
            None => ActiveList::Inline {
                len: len as u8,
                items: inline,
            },
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[ActiveRegion] {
        match self {
            ActiveList::Inline { len, items } => &items[..usize::from(*len)],
            ActiveList::Heap(items) => items,
        }
    }
}

/// Cached region count and active regions for one `vsindex`.
#[derive(Debug)]
struct CachedRegions {
    count: usize,
    active: ActiveList,
}

/// Number of `vsindex` entries cached lock-free per instance.
const CACHED_VSINDEX: usize = 8;

/// Per-instance CFF2 variation cache: full region scalars plus lock-free
/// active-region lists for the first [`CACHED_VSINDEX`] item variation data
/// tables.
#[derive(Debug)]
pub(crate) struct Cff2Cache {
    pub(crate) scalars: Vec<f32>,
    by_vsindex: [OnceLock<Option<CachedRegions>>; CACHED_VSINDEX],
}

impl Cff2Cache {
    /// Creates a cache holding `scalars` with empty `vsindex` slots. O(1).
    pub(crate) fn new(scalars: Vec<f32>) -> Cff2Cache {
        Cff2Cache {
            scalars,
            by_vsindex: [const { OnceLock::new() }; CACHED_VSINDEX],
        }
    }

    /// Returns the cached `(region_count, active_regions)` for `vsindex`,
    /// populating its slot on first miss when `vsindex < CACHED_VSINDEX` and
    /// its region count fits in [`MAX_BLEND_REGIONS`]. O(1) on hit; O(k) once
    /// on miss for k regions.
    #[inline(always)]
    fn regions(&self, store: Store<'_>, vsindex: u16) -> Option<(usize, &[ActiveRegion])> {
        let slot = self.by_vsindex.get(usize::from(vsindex))?;
        let entry = match slot.get() {
            Some(entry) => entry,
            None => self.init_regions(slot, store, vsindex),
        };
        let cached = entry.as_ref()?;
        Some((cached.count, cached.active.as_slice()))
    }

    /// Populates `slot` with the active regions for `vsindex` when valid and
    /// within [`MAX_BLEND_REGIONS`]. O(k) for k regions.
    #[cold]
    #[inline(never)]
    fn init_regions<'a>(
        &'a self,
        slot: &'a OnceLock<Option<CachedRegions>>,
        store: Store<'_>,
        vsindex: u16,
    ) -> &'a Option<CachedRegions> {
        slot.get_or_init(|| {
            let regions = store.data_regions(vsindex).ok()?.as_chunks().0;
            if regions.len() > MAX_BLEND_REGIONS {
                return None;
            }
            Some(CachedRegions {
                count: regions.len(),
                active: ActiveList::from_regions(regions, &self.scalars),
            })
        })
    }
}

/// Buffers reused across CFF and CFF2 outline loads so each load avoids
/// zeroing the operand stack (padded by 8 slots for fixed-width 8-lane
/// SIMD decoding) and allocating the list of the active regions.
pub struct Scratch {
    values: [f32; CFF2_STACK + 8],
    active: Vec<ActiveRegion>,
    transient: [f32; TRANSIENT],
}

impl Default for Scratch {
    fn default() -> Scratch {
        Scratch {
            values: [0.0; CFF2_STACK + 8],
            active: Vec::new(),
            transient: [0.0; TRANSIENT],
        }
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scratch").finish_non_exhaustive()
    }
}

/// The table a charstring runs against: its bytes and structure, and for
/// CFF2 its item variation store with the instance's region scalars.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub data: &'a [u8],
    pub cff: &'a Cff,
    pub store: Option<Store<'a>>,
    pub scalars: &'a [f32],
}

/// Draws `glyph` into `pen`, its stem hints into `hints`, counting its
/// work into `work` whether it succeeds or fails, and failing once that
/// passes `work`'s limit. O(min(o + w, limit)) for the o operators and
/// operands it executes and the w operands `blend` reads, beside the
/// charset's glyphs at the font's first `seac`.
pub fn outline(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<()> {
    let mut scratch = Scratch::default();
    outline_into(source, glyph, hints, &mut scratch, pen, work)
}

/// [`outline`], reusing `scratch`'s operand stack and active region buffer
/// across loads. O(min(o + w, limit)).
pub(crate) fn outline_into(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<()> {
    outline_with_cached(source, None, None, glyph, hints, scratch, pen, work)
}

/// [`outline_into`], optionally reusing per-instance cached active regions
/// and pre-validated local subroutine byte ranges. O(min(o + w, limit)).
#[allow(clippy::too_many_arguments)]
pub(crate) fn outline_into_cached(
    source: &Source,
    cache: Option<&Cff2Cache>,
    local_subrs: Option<&[Code]>,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<()> {
    outline_with_cached(source, cache, local_subrs, glyph, hints, scratch, pen, work)
}

/// [`outline_into`] for any sink. O(as for it, beside what the sink takes).
pub(crate) fn outline_with<S: CffSink>(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    pen: &mut S,
    work: &mut Work,
) -> Result<()> {
    outline_with_cached(source, None, None, glyph, hints, scratch, pen, work)
}

/// [`outline_with`], optionally reusing per-instance cached active regions
/// and pre-validated local subroutine byte ranges.
/// O(as for it, beside what the sink takes).
#[allow(clippy::too_many_arguments)]
pub(crate) fn outline_with_cached<S: CffSink>(
    source: &Source,
    cache: Option<&Cff2Cache>,
    local_subrs: Option<&[Code]>,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    pen: &mut S,
    work: &mut Work,
) -> Result<()> {
    if source.cff.cff2 {
        interpret_into::<true, _>(source, cache, local_subrs, glyph, hints, scratch, pen, work)
    } else {
        interpret_into::<false, _>(source, cache, local_subrs, glyph, hints, scratch, pen, work)
    }
}

/// The smaller (`fmin`) or larger (`fmax`) of `a` and `b`, or `b` when `a` is
/// NaN, so a bound `b` that is never NaN stays so. O(1).
#[inline(always)]
fn fmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// One in 16.16.
const FIXED_ONE: i64 = 1 << 16;

/// The CFF operand `value` in 16.16, and back, saturating. O(1).
fn to_fixed(value: f32) -> i64 {
    i64::from((value * 65536.0) as i32)
}
fn from_fixed(value: i64) -> f32 {
    value.clamp(i32::MIN.into(), i32::MAX.into()) as f32 / 65536.0
}

/// `a / b` rounded to the nearest integer, half away from 0. O(1).
fn rounded_quotient(a: i64, b: i64) -> i64 {
    let half = b.abs() / 2 * a.signum();
    (a + half) / b
}

/// A charstring's width operand, and nothing of its outline.
struct Width(Option<f32>);

impl Sink for Width {
    fn move_to(&mut self, _: f32, _: f32) {}
    fn line_to(&mut self, _: f32, _: f32) {}
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {}
    fn cubic_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
    fn close(&mut self) {}
}

impl CffSink for Width {
    const WIDTH: bool = true;
    fn width(&mut self, operand: f32) {
        self.0 = Some(operand);
    }
    fn set_offset(&mut self, _: Point) {}
    fn len(&self) -> usize {
        0
    }
}

/// [`width`] of each glyph of the CFF table `data`, read as `cff`, in order,
/// all counting into `work`. O(as for [`width`]) a glyph.
pub(crate) fn widths<'a>(
    data: &'a [u8],
    cff: &'a Cff,
    work: &'a mut Work,
) -> impl Iterator<Item = f32> {
    let source = Source {
        data,
        cff,
        store: None,
        scalars: &[],
    };
    let mut scratch = Scratch::default();
    (0..cff.charstrings.count as u16).map(move |glyph| width(&source, glyph, &mut scratch, work))
}

/// The advance of `glyph` of the CFF table `source`, in its charstring's
/// units: the operand its first stack-clearing operator has beyond its own
/// and nominalWidthX, or defaultWidthX when it has none, as when it fails
/// before (Adobe TN 5177, section 3.1). Counts its work into `work`, as
/// [`outline`] does. O(min(o, limit)) for the o operators and operands up to
/// that one.
fn width(source: &Source, glyph: u16, scratch: &mut Scratch, work: &mut Work) -> f32 {
    let font = source.cff.font(source.data, glyph);
    let Ok(private) = font.and_then(|font| source.cff.private(source.data, font)) else {
        return 0.0;
    };
    let mut width = Width(None);
    let _ = interpret_into::<false, _>(
        source,
        None,
        None,
        glyph,
        &mut Hints::default(),
        scratch,
        &mut width,
        work,
    );
    match width.0 {
        Some(operand) => private.nominal_width + operand,
        None => private.default_width,
    }
}

/// Runs CFF (`CFF2 = false`) or CFF2 (`CFF2 = true`) decoding into `pen`,
/// collecting stem hints into `hints`. O(min(o + w, limit)).
#[allow(clippy::too_many_arguments)]
fn interpret_into<const CFF2: bool, S: CffSink>(
    source: &Source,
    cache: Option<&Cff2Cache>,
    local_subrs: Option<&[Code]>,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    pen: &mut S,
    work: &mut Work,
) -> Result<()> {
    hints.clear();
    if source.data.len() > u32::MAX as usize {
        return Err(TRUNCATED);
    }
    let cap = most_ops(work);
    let cap_room = work
        .limit
        .saturating_sub(work.spent)
        .saturating_sub(u64::from(cap));
    let mut machine = Machine {
        source,
        cache,
        local_subrs,
        pen,
        hints,
        hints_valid: true,
        point: [0.0, 0.0],
        open: false,
        stems: 0,
        mask_len: 0,
        width_done: CFF2,
        work: *work,
        cap,
        left: cap,
        cap_room,
        local: Index::default(),
        vsindex: 0,
        regions: None,
        cached_active: None,
        active: &mut scratch.active,
        transient: &mut scratch.transient,
        stored: 0,
        in_seac: false,
        bounds: Bounds::EMPTY,
    };
    machine.select(glyph)?;
    let range = source.cff.charstring_range(source.data, glyph)?;
    let drawn = machine.run::<CFF2>(&mut scratch.values, range);
    // Each operator and operand counted is a unit of work.
    let ops = u64::from(machine.cap - machine.left);
    work.spent = machine.work.spent.saturating_add(ops);
    drawn?;
    machine.pen.close();
    let (valid, bounds) = (machine.hints_valid, machine.bounds.get());
    if !valid || hints.stems.len() > MAX_STEMS {
        hints.clear();
    }
    if let Some([x0, y0, x1, y1]) = bounds {
        for stem in &mut hints.stems {
            let (low, high) = if stem.horizontal { (y0, y1) } else { (x0, x1) };
            stem.position = fmin(fmax(stem.position, low), high);
            if stem.width >= 0.0 {
                stem.width = fmin(stem.width, high - stem.position);
            }
        }
    }
    Ok(())
}

/// The most operators and operands a load may execute with `work` spent:
/// [`MAX_OPS`], or what the limit leaves, whichever is less. O(1).
fn most_ops(work: &Work) -> u32 {
    let left = work.limit.saturating_sub(work.spent);
    left.min(u64::from(MAX_OPS)) as u32
}

/// Axis-aligned bounding box of drawn points stored as `[-x_min, -y_min,
/// x_max, y_max]` so every lane updates monotonically via [`fmax`]. Empty
/// when `-bounds[0] > bounds[2]`.
#[derive(Clone, Copy)]
struct Bounds([f32; 4]);

impl Bounds {
    const EMPTY: Self = Self([f32::NEG_INFINITY; 4]);

    /// Expands the box to include `(x, y)`. O(1).
    #[inline(always)]
    fn grow(&mut self, x: f32, y: f32) {
        let [nx0, ny0, x1, y1] = self.0;
        self.0 = [fmax(-x, nx0), fmax(-y, ny0), fmax(x, x1), fmax(y, y1)];
    }

    /// Returns `[x_min, y_min, x_max, y_max]` if at least one point whose
    /// x is not NaN was added. O(1).
    #[inline(always)]
    fn get(&self) -> Option<[f32; 4]> {
        let [nx0, ny0, x1, y1] = self.0;
        let x0 = -nx0;
        (x0 <= x1).then_some([x0, -ny0, x1, y1])
    }
}

/// Starts a contour at `point`, which an operator other than a move does
/// only in a malformed charstring. O(1).
#[cold]
#[inline(never)]
fn start<S: Sink>(pen: &mut S, [x, y]: Point) {
    pen.move_to(x, y);
}

/// An open contour while an operator draws on it: the current point, the
/// bounds of the points drawn, and the pen.
struct Path<'a, S> {
    point: Point,
    bounds: Bounds,
    open: bool,
    pen: &'a mut S,
}

impl<S: Sink> Path<'_, S> {
    /// Opens a contour at the current point if none is open. O(1).
    #[inline(always)]
    fn open(&mut self) {
        if !self.open {
            start(self.pen, self.point);
            self.open = true;
        }
    }

    /// Draws a line by (`dx`, `dy`). O(1).
    #[inline(always)]
    fn line(&mut self, dx: f32, dy: f32) {
        self.open();
        let [x, y] = [self.point[0] + dx, self.point[1] + dy];
        self.point = [x, y];
        self.bounds.grow(x, y);
        self.pen.line_to(x, y);
    }

    /// Draws a curve through three points, each by its difference from the
    /// one before. O(1).
    #[inline(always)]
    fn curve(&mut self, [dx0, dy0, dx1, dy1, dx2, dy2]: [f32; 6]) {
        self.open();
        let [x0, y0] = [self.point[0] + dx0, self.point[1] + dy0];
        let [x1, y1] = [x0 + dx1, y0 + dy1];
        let [x2, y2] = [x1 + dx2, y1 + dy2];
        self.point = [x2, y2];
        self.bounds.grow(x0, y0);
        self.bounds.grow(x1, y1);
        self.bounds.grow(x2, y2);
        self.pen.cubic_to(x0, y0, x1, y1, x2, y2);
    }

    /// Draws a line by each pair of `args`. O(a) for a operands.
    #[inline(always)]
    fn lines(&mut self, args: &[f32]) {
        for &[dx, dy] in args.as_chunks().0 {
            self.line(dx, dy);
        }
    }

    /// Draws a curve by each six of `args`. O(a) for a operands, beside
    /// what [`Path::curve`] takes.
    #[inline(always)]
    fn curves(&mut self, args: &[f32]) {
        for &by in args.as_chunks().0 {
            self.curve(by);
        }
    }

    /// The path operator `op`, other than a move, over `args`, of which it
    /// draws the whole segments. O(a) for a operands.
    #[inline(always)]
    fn operator(&mut self, op: u8, args: &[f32]) {
        match op {
            // rlineto: {dx dy}+.
            5 => self.lines(args),
            // hlineto and vlineto: lines in turn along x and y.
            6 | 7 => {
                let mut horizontal = op == 6;
                for &d in args {
                    if horizontal {
                        self.line(d, 0.0);
                    } else {
                        self.line(0.0, d);
                    }
                    horizontal = !horizontal;
                }
            }
            // rrcurveto: {dxa dya dxb dyb dxc dyc}+.
            8 => self.curves(args),
            24 | 25 if args.len() < 8 => {}
            // rcurveline: rrcurveto's, then dx dy.
            24 => {
                let (curves, line) = args.split_at((args.len() - 2) / 6 * 6);
                self.curves(curves);
                self.line(line[0], line[1]);
            }
            // rlinecurve: rlineto's, then dxa dya dxb dyb dxc dyc.
            25 => {
                let (lines, curve) = args.split_at((args.len() - 6) / 2 * 2);
                self.lines(lines);
                self.curves(curve);
            }
            // vvcurveto: dx1? {dya dxb dyb dyc}+; hhcurveto: dy1? {dxa dxb
            // dyb dxc}+.
            26 | 27 => {
                let (mut first, args) = match args.len() % 4 {
                    1 => (args[0], &args[1..]),
                    _ => (0.0, args),
                };
                for &[a, b, c, d] in args.as_chunks().0 {
                    self.curve(if op == 26 {
                        [first, a, b, c, 0.0, d]
                    } else {
                        [a, first, b, c, d, 0.0]
                    });
                    first = 0.0;
                }
            }
            // vhcurveto (30) and hvcurveto: curves that start in turn along
            // y and x; the last may take a fifth operand.
            _ => {
                let mut horizontal = op == 31;
                let (fours, rest) = args.as_chunks();
                for (i, &[a, b, c, d]) in fours.iter().enumerate() {
                    let last = match *rest {
                        [last] if i + 1 == fours.len() => last,
                        _ => 0.0,
                    };
                    self.curve(if horizontal {
                        [a, 0.0, b, c, last, d]
                    } else {
                        [0.0, a, b, c, d, last]
                    });
                    horizontal = !horizontal;
                }
            }
        }
    }
}

/// How far the operator `op`, of those that start a contour, moves by its
/// `operands`, `None` where they are too few. O(1).
#[inline(always)]
fn moved(op: u8, operands: &[f32]) -> Option<Point> {
    match (op, operands) {
        (21, &[.., dx, dy]) => Some([dx, dy]),
        (22, &[.., dx]) => Some([dx, 0.0]),
        (4, &[.., dy]) => Some([0.0, dy]),
        _ => None,
    }
}

/// The two curves of the flex `12 op` over `args`, `default` telling whether
/// a `flex1` goes farther along x. O(1).
fn flex(op: u8, args: &[f32], default: &[f32]) -> Result<[[f32; 6]; 2]> {
    Ok(match (op, args) {
        // flex, whose flex depth is for low resolutions.
        (35, &[a, b, c, d, e, f, g, h, i, j, k, l, _]) => [[a, b, c, d, e, f], [g, h, i, j, k, l]],
        // hflex, which starts and ends at one y.
        (34, &[a, c, d, e, g, i, k]) => [[a, 0.0, c, d, e, 0.0], [g, 0.0, i, -d, k, 0.0]],
        // hflex1, likewise.
        (36, &[a, b, c, d, e, g, i, j, k]) => {
            [[a, b, c, d, e, 0.0], [g, 0.0, i, j, k, -(b + d + j)]]
        }
        // flex1, which ends at the start's y or x, as it went farther along
        // the other.
        (37, &[a, b, c, d, e, f, g, h, i, j, last]) => {
            let ([dx, dy], [x, y]) = (flex1_reach(args), flex1_reach(default).map(f32::abs));
            let (k, l) = if x > y { (last, -dy) } else { (-dx, last) };
            [[a, b, c, d, e, f], [g, h, i, j, k, l]]
        }
        (34..=37, _) => return Err(Error::Malformed("flex operands")),
        _ => return Err(Error::Unsupported("charstring operator")),
    })
}

/// How far a `flex1` over the operands `args`, eleven, goes along x and y before
/// its last point. O(1).
pub(crate) fn flex1_reach(args: &[f32]) -> Point {
    [0, 1].map(|axis| args[..10].iter().skip(axis).step_by(2).sum())
}

/// The points an outline draws.
struct Points<'a>(&'a mut Vec<Point>);

impl Sink for Points<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push([x, y]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.push([x, y]);
    }
    fn quad_to(&mut self, cx: f32, cy: f32, px: f32, py: f32) {
        self.0.extend([[cx, cy], [px, py]]);
    }
    fn cubic_to(&mut self, c0x: f32, c0y: f32, c1x: f32, c1y: f32, px: f32, py: f32) {
        self.0.extend([[c0x, c0y], [c1x, c1y], [px, py]]);
    }
    fn close(&mut self) {}
}

/// Appends to `points`, which hold what one region adds to the points that a
/// CFF2 charstring drew so far, what it adds to those that the operator `op`
/// draws ([`CffSink::operator`]) over the operands `default`, `args` being
/// what it adds to these: all that is drawn is a sum of operands. O(a) for a
/// operands.
pub(crate) fn draw_layer(op: [u8; 2], default: &[f32], args: &[f32], points: &mut Vec<Point>) {
    let mut path = Path {
        point: points.last().copied().unwrap_or_default(),
        bounds: Bounds::EMPTY,
        open: !points.is_empty(),
        pen: &mut Points(points),
    };
    match op {
        [4 | 21 | 22, _] => {
            let [dx, dy] = moved(op[0], args).unwrap_or_default();
            path.pen.move_to(path.point[0] + dx, path.point[1] + dy);
        }
        [5..=8 | 24..=27 | 30 | 31, _] => path.operator(op[0], args),
        [12, op] => {
            if let Ok(curves) = flex(op, args, default) {
                path.curves(curves.as_flattened());
            }
        }
        _ => {}
    }
}

/// Most local subroutines pre-validated per single-font CFF/CFF2 table.
const MAX_CACHED_SUBRS: u32 = 256;

/// Pre-validates all subroutine ranges in `index` when `1 <= count <= MAX_CACHED_SUBRS`.
/// Returns `None` for empty, large, or malformed tables (which fall back to
/// per-call [`Index::range`]). O(c) for c subroutines.
pub(crate) fn precompute_subrs(data: &[u8], index: Index) -> Option<Box<[Code]>> {
    if index.count == 0 || index.count > MAX_CACHED_SUBRS || data.len() > u32::MAX as usize {
        return None;
    }
    let mut out = Vec::with_capacity(index.count as usize);
    for i in 0..index.count {
        out.push(Code::new(index.range(data, i).ok()?));
    }
    Some(out.into_boxed_slice())
}

/// The subroutines of an INDEX, which calls name by numbers its count
/// biases.
struct Subrs<'a> {
    index: Index,
    bias: i32,
    cached: Option<&'a [Code]>,
}

impl<'a> Subrs<'a> {
    /// O(1).
    fn new(index: Index, cached: Option<&'a [Code]>) -> Subrs<'a> {
        let bias = match index.count {
            ..1240 => 107,
            1240..33_900 => 1131,
            _ => 32_768,
        };
        Subrs {
            index,
            bias,
            cached,
        }
    }

    /// The subroutine of `data` that a call names by `number`. O(1).
    #[inline(always)]
    fn code(&self, data: &[u8], number: i32) -> Result<Code> {
        let number = number.wrapping_add(self.bias) as u32;
        if let Some(cached) = self.cached
            && let Some(&code) = cached.get(number as usize)
        {
            return Ok(code);
        }
        Ok(Code::new(self.index.range(data, number)?))
    }
}

/// Where in the table, of at most 2³² − 1 bytes, the part of a charstring
/// lies that is not read yet.
#[derive(Clone, Copy, Default)]
pub(crate) struct Code {
    at: u32,
    end: u32,
}

impl Code {
    #[inline(always)]
    fn new((start, end): (usize, usize)) -> Code {
        Code {
            at: start as u32,
            end: end as u32,
        }
    }

    /// The next `N` bytes, passing them. O(1).
    #[inline(always)]
    fn take<const N: usize>(&mut self, data: &[u8]) -> Result<[u8; N]> {
        let at = self.at as usize;
        match data.get(at..at + N) {
            Some(bytes) if self.end - self.at >= N as u32 => {
                self.at += N as u32;
                Ok(bytes.try_into().expect("N bytes"))
            }
            _ => Err(Error::Malformed("charstring truncated")),
        }
    }
}

/// Stack of saved subroutine return positions, keeping `MaybeUninit<Code>`
/// initialisation encapsulated.
struct CallStack {
    slots: [MaybeUninit<Code>; MAX_SUBR_DEPTH as usize],
    depth: usize,
}

impl CallStack {
    /// Creates an empty call stack without zeroing its slots. O(1).
    #[inline(always)]
    fn new() -> CallStack {
        CallStack {
            slots: [const { MaybeUninit::uninit() }; MAX_SUBR_DEPTH as usize],
            depth: 0,
        }
    }

    /// Pushes `code` onto the call stack, failing at [`MAX_SUBR_DEPTH`]. O(1).
    #[inline(always)]
    fn enter(&mut self, code: Code) -> Result<()> {
        let Some(caller) = self.slots.get_mut(self.depth) else {
            return Err(Error::Limit("subroutine nesting"));
        };
        caller.write(code);
        self.depth += 1;
        Ok(())
    }

    /// Pops and returns the most recently pushed return position, if any. O(1).
    #[inline(always)]
    fn leave(&mut self) -> Option<Code> {
        let caller = self.slots.get(self.depth.wrapping_sub(1))?;
        self.depth -= 1;
        // SAFETY: `enter` is the only mutator of `self.depth` and initialises
        // `self.slots[depth]` before incrementing `self.depth`.
        Some(unsafe { caller.assume_init() })
    }
}

/// Adds to each of `values` its deltas, one for each of `regions` regions,
/// which stand together in `deltas`, times their regions' scalars, in the
/// regions' order. `active` holds the regions whose scalars are not 0, since
/// the others add 0.
///
/// # Safety
/// Every `(at, _)` in `active` must satisfy `usize::from(at) < regions`.
/// O(n × a) for n values and a active regions.
#[inline(always)]
unsafe fn blend(values: &mut [f32], deltas: &[f32], regions: usize, active: &[ActiveRegion]) {
    // Few regions are active at once. A loop whose number of them is fixed
    // saves 5 to 6 % of the instructions of the budget's costliest load.
    // SAFETY: caller guarantees every `at` in `active` is `< regions`.
    unsafe {
        match *active {
            [] => {}
            [a] => add_deltas(values, deltas, regions, [a]),
            [a, b] => add_deltas(values, deltas, regions, [a, b]),
            [a, b, c] => add_deltas(values, deltas, regions, [a, b, c]),
            [a, b, c, d] => add_deltas(values, deltas, regions, [a, b, c, d]),
            _ => add_deltas(values, deltas, regions, active),
        }
    }
}

/// [`blend`]'s loop. Advances a raw pointer by `regions` per value to avoid
/// the integer division emitted by `chunks_exact`.
///
/// # Safety
/// Every `(at, _)` in `active` must satisfy `usize::from(at) < regions`.
/// O(n × a) for n values and a active regions.
#[inline(always)]
unsafe fn add_deltas(
    values: &mut [f32],
    deltas: &[f32],
    regions: usize,
    active: impl AsRef<[ActiveRegion]>,
) {
    let slice = active.as_ref();
    let Some(needed) = values.len().checked_mul(regions) else {
        return;
    };
    if regions == 0 || deltas.len() < needed {
        return;
    }
    debug_assert!(slice.iter().all(|&(at, _)| usize::from(at) < regions));
    let mut ptr = deltas.as_ptr();
    for value in values {
        let mut sum = *value;
        for &(at, scalar) in slice {
            // SAFETY: caller guarantees `at < regions`, and `deltas.len() >= needed`
            // guarantees `ptr..ptr + regions` is in-bounds for every value.
            sum += unsafe { *ptr.add(usize::from(at)) } * scalar;
        }
        *value = sum;
        // SAFETY: stays within or one-past `deltas`.
        ptr = unsafe { ptr.add(regions) };
    }
}

/// Removes the bottom operand from `values[..len]` and returns the new length.
/// O(s) for s operands.
#[inline(never)]
fn remove_first(values: &mut [f32], len: usize) -> usize {
    values.copy_within(1..len, 0);
    len - 1
}

/// Puts `value` on the stack of `len` operands, which holds `most`, and
/// returns how many there are then. O(1).
#[inline(always)]
fn push(values: &mut [f32], len: usize, most: usize, value: f32) -> Result<usize> {
    if len >= most {
        return Err(Error::Limit("charstring operand stack"));
    }
    values[len] = value;
    Ok(len + 1)
}

/// The interpreter of one glyph's charstrings.
struct Machine<'a, S: CffSink> {
    source: &'a Source<'a>,
    cache: Option<&'a Cff2Cache>,
    local_subrs: Option<&'a [Code]>,
    pen: &'a mut S,
    hints: &'a mut Hints,
    hints_valid: bool,
    point: Point,
    open: bool,
    stems: usize,
    mask_len: usize,
    width_done: bool,
    /// The work spent, but for the operators and operands counted.
    work: Work,
    /// The most operators and operands that may be counted ([`most_ops`]),
    /// and how many of them are left.
    cap: u32,
    left: u32,
    /// Work headroom above `self.cap`, so `blend` skips recomputing `cap`
    /// until `self.work.spent` actually crowds `self.work.limit`.
    cap_room: u64,
    local: Index,
    vsindex: u16,
    /// The region count of the item variation data `vsindex` selects, once
    /// its active regions are loaded.
    regions: Option<usize>,
    /// Per-instance cached active regions for `vsindex`, when available.
    cached_active: Option<&'a [ActiveRegion]>,
    /// Scratch buffer for active regions when uncached.
    active: &'a mut Vec<ActiveRegion>,
    /// The array of `put` and `get`, whose element i holds what the current
    /// charstring stored where bit i of `stored` is set.
    transient: &'a mut [f32; TRANSIENT],
    stored: u32,
    in_seac: bool,
    /// The bounds of the points drawn in the current charstring.
    bounds: Bounds,
}

impl<'a, S: CffSink> Machine<'a, S> {
    /// Takes the local subroutines and default `vsindex` of `glyph`'s font.
    /// O(log r) for r FDSelect ranges, O(1) for single-font CFF, and once a
    /// font O(as for [`Cff::private`]).
    fn select(&mut self, glyph: u16) -> Result<()> {
        let Source { data, cff, .. } = self.source;
        let private = cff.private(data, cff.font(data, glyph)?)?;
        self.local = private.subrs;
        self.vsindex = private.vsindex;
        self.regions = None;
        self.cached_active = None;
        Ok(())
    }

    /// Runs `f`, which counts in the machine, where `left` holds what is
    /// left of the count. O(1) beyond `f`.
    #[inline(always)]
    fn counted<T>(&mut self, left: &mut u32, f: impl FnOnce(&mut Self) -> T) -> T {
        self.left = *left;
        let result = f(self);
        *left = self.left;
        result
    }

    /// Counts the operator or operand that passes a limit. O(1).
    #[cold]
    #[inline(never)]
    fn count_past(&mut self) -> Error {
        self.work.spent = self.work.spent.saturating_add(1);
        if self.work.spent.saturating_add(u64::from(self.cap)) > self.work.limit {
            return Error::Limit("outline work");
        }
        Error::Limit("charstring operations")
    }

    /// Drops the width before the first stack-clearing operator of a CFF
    /// charstring, present when the `len` operands are one more than
    /// `expected` allows, by parity when `pairs`, returning how many are
    /// left. O(s) when a width is dropped, O(1) after.
    #[inline(always)]
    fn width(&mut self, values: &mut [f32], len: usize, expected: usize, pairs: bool) -> usize {
        if self.width_done {
            return len;
        }
        self.width_done = true;
        let extra = if pairs { len % 2 == 1 } else { len > expected };
        if extra {
            self.pen.width(values[0]);
            remove_first(values, len)
        } else {
            len
        }
    }

    /// Starts a contour (`dx`, `dy`) from the current point. O(1).
    #[inline(always)]
    fn move_by(&mut self, dx: f32, dy: f32) {
        let [x, y] = [self.point[0] + dx, self.point[1] + dy];
        self.point = [x, y];
        self.bounds.grow(x, y);
        self.pen.move_to(x, y);
        self.open = true;
    }

    /// Draws with `f` on the open contour, opening one at the current point
    /// if none is. O(1) beyond `f`.
    #[inline(always)]
    fn draw(&mut self, f: impl FnOnce(&mut Path<S>)) {
        let mut path = Path {
            point: self.point,
            bounds: self.bounds,
            open: self.open,
            pen: self.pen,
        };
        f(&mut path);
        (self.point, self.bounds, self.open) = (path.point, path.bounds, path.open);
    }

    #[inline(always)]
    fn close(&mut self) {
        if self.open {
            self.pen.close();
            self.open = false;
        }
    }

    /// Records the stems of the `len` operands, horizontal ones for
    /// `hstem`. O(s) for s operands.
    #[inline(never)]
    fn stems(&mut self, values: &mut [f32], len: usize, horizontal: bool) {
        let len = self.width(values, len, 0, true);
        let pairs = values[..len].as_chunks().0;
        self.stems += pairs.len();
        self.mask_len = self.stems.div_ceil(8);
        let mut edge = 0.0;
        for &[from, width] in pairs {
            let position = edge + from;
            edge = position + width;
            if width < 0.0 && width != -20.0 && width != -21.0 {
                self.hints_valid = false;
            }
            if !self.in_seac {
                self.hints.stems.push(Stem {
                    horizontal,
                    position,
                    width,
                });
            }
        }
    }

    /// Loads the active regions of the item variation data `vsindex`
    /// selects, returning its region count. A blend of `n` = 0 values reads
    /// no scalar: it only checks the data, and the regions stay unloaded.
    /// O(1) for n = 0, otherwise O(k) for its k regions.
    #[cold]
    #[inline(never)]
    fn load_active(&mut self, n: usize) -> Result<usize> {
        let store = self
            .source
            .store
            .ok_or(Error::Malformed("blend without a store"))?;
        let regions = store.data_regions(self.vsindex)?.as_chunks().0;
        if n == 0 {
            return Ok(0);
        }
        if regions.len() > MAX_BLEND_REGIONS {
            return Err(Error::Malformed("blend operands"));
        }
        self.cached_active = None;
        self.active.clear();
        for (at, &region) in (0..).zip(regions) {
            let region = usize::from(u16::from_be_bytes(region));
            let scalar = self.source.scalars.get(region).copied().unwrap_or(0.0);
            if scalar != 0.0 {
                self.active.push((at, scalar));
            }
        }
        self.regions = Some(regions.len());
        Ok(regions.len())
    }

    /// Executes a `blend` operator of `n` values on `values[..len]`,
    /// returning how many operands are left. O(1 + n × k) for k regions,
    /// each of the n × k deltas counted.
    #[inline(never)]
    fn blend(&mut self, values: &mut [f32], len: usize, n: usize) -> Result<usize> {
        let k = match self.regions {
            Some(k) => k,
            None => {
                if n > 0
                    && let (Some(cache), Some(store)) = (self.cache, self.source.store)
                    && let Some((k, active)) = cache.regions(store, self.vsindex)
                {
                    self.regions = Some(k);
                    self.cached_active = Some(active);
                    k
                } else {
                    self.load_active(n)?
                }
            }
        };
        let total = n.saturating_mul(k + 1);
        let Some(base) = len.checked_sub(total) else {
            return Err(Error::Malformed("blend operands"));
        };
        // Without regions a blend costs n but leaves the stack as it was.
        let total_u64 = total as u64;
        self.work.spent = self.work.spent.saturating_add(total_u64);
        if total_u64 > self.cap_room {
            self.charge_blend_slow()?;
        } else {
            self.cap_room -= total_u64;
        }
        let (values, deltas) = values[base..len].split_at_mut(n);
        if S::LAYERS {
            self.pen.blend(base, n, deltas, self.vsindex);
        }
        if n > 0 {
            let active = self.cached_active.unwrap_or(self.active.as_slice());
            // SAFETY: both `load_active` and `ActiveList::from_regions` only
            // record region indices in `0..k` (with `k <= MAX_BLEND_REGIONS`).
            unsafe { blend(values, deltas, k, active) };
        }
        Ok(base + n)
    }

    /// Recomputes `cap`/`left` once `blend` deltas eat into `cap_room`. O(1).
    #[cold]
    #[inline(never)]
    fn charge_blend_slow(&mut self) -> Result<()> {
        let cap = most_ops(&self.work);
        let left = cap.checked_sub(self.cap - self.left);
        self.left = left.ok_or(Error::Limit("outline work"))?;
        self.cap = cap;
        self.cap_room = 0;
        Ok(())
    }

    /// [`Path::operator`] on the open contour. O(as for it).
    #[inline(never)]
    fn path(&mut self, op: u8, args: &[f32]) {
        self.draw(|path| path.operator(op, args));
    }

    /// The arithmetic, storage, or conditional operator `12 op` over the
    /// `len` operands of a CFF charstring in `values`: replaces the ones it
    /// takes by its results, as 16.16 numbers, which saturate, and returns
    /// how many are left. What TN 5177 leaves undefined is as in FreeType:
    /// a number over 0 is the largest, the root of a negative one 0, an
    /// element of the array not stored yet 0, and one outside it neither
    /// stored nor read; `index` takes the bottom operand for one below it.
    /// O(n) for the n ≤ [`CFF_STACK`] operands a `roll` moves, O(1) for the
    /// others.
    #[cold]
    #[inline(never)]
    fn calculate(
        &mut self,
        op: u8,
        values: &mut [f32; CFF2_STACK + 8],
        len: usize,
    ) -> Result<usize> {
        let taken = match op {
            23 => 0,
            5 | 9 | 14 | 18 | 21 | 26 | 27 => 1,
            3 | 4 | 10..=12 | 15 | 20 | 24 | 28..=30 => 2,
            22 => 4,
            _ => return Err(Error::Unsupported("charstring operator")),
        };
        let missing = Error::Malformed("charstring operands");
        let Some(left) = len.checked_sub(taken) else {
            return Err(missing);
        };
        if matches!(op, 23 | 27) && len == CFF_STACK {
            return Err(Error::Limit("charstring operand stack"));
        }
        // The operands taken, the first `taken` of them real.
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| to_fixed(values[left + i]));
        let truth = |is: bool| if is { FIXED_ONE } else { 0 };
        let result = match op {
            3 => truth(a != 0 && b != 0),
            4 => truth(a != 0 || b != 0),
            5 => truth(a == 0),
            9 => a.abs(),
            10 => a + b,
            11 => a - b,
            12 if b == 0 => {
                if a < 0 {
                    i64::MIN
                } else {
                    i64::MAX
                }
            }
            12 => rounded_quotient(a * FIXED_ONE, b),
            14 => -a,
            15 => truth(a == b),
            18 => return Ok(left),
            20 => {
                let at = b / FIXED_ONE;
                if (0..TRANSIENT as i64).contains(&at) {
                    self.transient[at as usize] = values[left];
                    self.stored |= 1 << at;
                }
                return Ok(left);
            }
            21 => {
                let at = a / FIXED_ONE;
                if !(0..TRANSIENT as i64).contains(&at) {
                    return Ok(left);
                }
                values[left] = if (self.stored >> at) & 1 == 1 {
                    self.transient[at as usize]
                } else {
                    0.0
                };
                return Ok(left + 1);
            }
            22 => {
                if c <= d {
                    a
                } else {
                    b
                }
            }
            23 => FIXED_ONE / 2,
            24 => rounded_quotient(a * b, FIXED_ONE),
            26 => ((a.max(0) * FIXED_ONE) as f64).sqrt().round() as i64,
            27 => {
                values[len] = values[left];
                return Ok(len + 1);
            }
            28 => {
                values.swap(left, left + 1);
                return Ok(len);
            }
            29 => {
                // Counted down from the top, which a negative number takes.
                let down = (b / FIXED_ONE).clamp(0, left as i64);
                values[left + 1] = values[left - down as usize];
                return Ok(len);
            }
            _ => {
                let (count, by) = (a / FIXED_ONE, b / FIXED_ONE);
                if count > left as i64 {
                    return Err(missing);
                }
                if count > 1 {
                    let from = left - count as usize;
                    values[from..left].rotate_right(by.rem_euclid(count) as usize);
                }
                return Ok(left);
            }
        };
        values[left] = from_fixed(result);
        Ok(left + 1)
    }

    /// The escaped operator `12 op` over its operands `args`: a flex as its
    /// two curves. O(1).
    #[cold]
    #[inline(never)]
    fn escape(&mut self, op: u8, args: &[f32]) -> Result<()> {
        let curves = flex(op, args, args)?;
        self.draw(|path| path.curves(curves.as_flattened()));
        Ok(())
    }

    /// Runs the charstring at `range` in the table and the subroutines it
    /// calls. O(min(o + w, limit)).
    #[inline(never)]
    fn run<const CFF2: bool>(
        &mut self,
        values: &mut [f32; CFF2_STACK + 8],
        range: (usize, usize),
    ) -> Result<()> {
        // A load takes 1 % fewer instructions than with the count in the
        // machine.
        let mut left = self.left;
        let result = self.interpret::<CFF2>(values, range, &mut left);
        self.left = left;
        result
    }

    /// [`Machine::run`], with what is left of the count in `left`.
    #[inline(always)]
    fn interpret<const CFF2: bool>(
        &mut self,
        values: &mut [f32; CFF2_STACK + 8],
        range: (usize, usize),
        left: &mut u32,
    ) -> Result<()> {
        let data = self.source.data;
        let mut code = Code::new(range);
        let most = if CFF2 { CFF2_STACK } else { CFF_STACK };
        let local = Subrs::new(self.local, self.local_subrs);
        let global = Subrs::new(self.source.cff.global_subrs, None);
        // Where the callers of the current subroutine go on.
        let mut callers = CallStack::new();
        // The operands on the stack.
        let mut len = 0;
        loop {
            if S::WIDTH && self.width_done {
                return Ok(());
            }
            if code.at >= code.end {
                // The charstring ran out: a subroutine returns.
                match callers.leave() {
                    Some(caller) => code = caller,
                    None => return Ok(()),
                }
                continue;
            }
            let at = code.at as usize;
            let mut op = data[at];
            // Numbers of one byte come in runs, up to 8 of which are read at
            // once where the stack and the count have room for as many and
            // an operator.
            if matches!(op, 32..=246)
                && len <= most - 8
                && let Some(bytes) = data.get(at..at + 8)
                && *left > 8
            {
                let bytes: &[u8; 8] = bytes.try_into().expect("8");
                let room = (&mut values[len..len + 8]).try_into().expect("8");
                let numbers = crate::simd::cff_decode_1b_8(bytes, room) as u32;
                let rest = code.end - code.at;
                // A CFF2 subroutine, which has no return operator, often
                // ends in numbers. Returning here saves 1 % of the
                // instructions of the budget's CFF2 loads.
                if CFF2 && numbers >= rest {
                    *left -= rest;
                    len += rest as usize;
                    match callers.leave() {
                        Some(caller) => code = caller,
                        None => return Ok(()),
                    }
                    continue;
                }
                if numbers >= rest || numbers == 8 {
                    let numbers = numbers.min(rest);
                    *left -= numbers;
                    code.at += numbers;
                    len += numbers as usize;
                    continue;
                }
                *left -= numbers + 1;
                code.at += numbers + 1;
                len += numbers as usize;
                op = bytes[numbers as usize];
                // In CFF2 most calls and blends follow their number at once.
                // Taking it here saves 7 % of those loads' instructions.
                if CFF2 && numbers > 0 {
                    let number = i32::from(bytes[numbers as usize - 1]) - 139;
                    match op {
                        10 => {
                            callers.enter(code)?;
                            code = local.code(data, number)?;
                            len -= 1;
                            continue;
                        }
                        16 => {
                            let (top, n) = (len - 1, number.max(0) as usize);
                            len = self.counted(left, |machine| machine.blend(values, top, n))?;
                            continue;
                        }
                        _ => {}
                    }
                }
            } else {
                if *left == 0 {
                    return Err(self.count_past());
                }
                *left -= 1;
                code.at += 1;
            }
            if S::LAYERS && !matches!(op, 16 | 28 | 32..) {
                let second = data.get(code.at as usize).copied().unwrap_or_default();
                self.pen.operator([op, second], &values[..len]);
            }
            // Each operand and operator leaves so many operands.
            len = match op {
                32..=246 => push(values, len, most, (i32::from(op) - 139) as f32)?,
                247..=254 => {
                    let [low] = code.take(data)?;
                    let magnitude = i32::from((op - 247) % 4) * 256 + i32::from(low) + 108;
                    let value = if op < 251 { magnitude } else { -magnitude };
                    push(values, len, most, value as f32)?
                }
                28 => {
                    let value = i16::from_be_bytes(code.take(data)?);
                    push(values, len, most, f32::from(value))?
                }
                255 => {
                    let value = i32::from_be_bytes(code.take(data)?);
                    push(values, len, most, from_fixed(value.into()))?
                }
                10 | 29 => {
                    let Some(top) = len.checked_sub(1) else {
                        return Err(Error::Malformed("callsubr without an index"));
                    };
                    callers.enter(code)?;
                    let number = values[top] as i32;
                    code = if op == 10 {
                        local.code(data, number)?
                    } else {
                        global.code(data, number)?
                    };
                    top
                }
                11 if CFF2 => return Err(Error::Malformed("return in CFF2")),
                11 => {
                    code.at = code.end;
                    len
                }
                16 if CFF2 => {
                    let Some(top) = len.checked_sub(1) else {
                        return Err(Error::Malformed("blend without a count"));
                    };
                    let n = (values[top] as i32).max(0) as usize;
                    self.counted(left, |machine| machine.blend(values, top, n))?
                }
                5..=8 | 24..=27 | 30 | 31 => {
                    self.path(op, &values[..len]);
                    0
                }
                4 | 21 | 22 => {
                    let expected = if op == 21 { 2 } else { 1 };
                    let len = self.width(values, len, expected, false);
                    let Some([dx, dy]) = moved(op, &values[..len]) else {
                        return Err(Error::Malformed("charstring operands"));
                    };
                    self.move_by(dx, dy);
                    0
                }
                14 if CFF2 => return Err(Error::Malformed("endchar in CFF2")),
                14 => {
                    // A width before endchar makes one or five operands.
                    if !self.width_done && matches!(len, 1 | 5) {
                        self.pen.width(values[0]);
                        len = remove_first(values, len);
                    }
                    if S::WIDTH {
                        return Ok(());
                    }
                    if let [adx, ady, bchar, achar] = values[..len] {
                        self.counted(left, |machine| {
                            machine.seac(values, [adx, ady], [bchar, achar])
                        })?;
                    }
                    self.close();
                    return Ok(());
                }
                1 | 3 | 18 | 23 => {
                    self.stems(values, len, matches!(op, 1 | 18));
                    0
                }
                19 | 20 => {
                    // The operands left before a mask are vertical stems.
                    if len > 0 {
                        self.stems(values, len, false);
                    }
                    self.width_done = true;
                    let rest = &data[code.at as usize..code.end as usize];
                    let Some(mask) = rest.get(..self.mask_len) else {
                        return Err(Error::Malformed("hintmask truncated"));
                    };
                    code.at += mask.len() as u32;
                    if op == 19 && !self.in_seac && mask.len() <= MAX_STEMS / 8 {
                        let mut bytes = [0; MAX_STEMS / 8];
                        bytes[..mask.len()].copy_from_slice(mask);
                        self.hints.masks.push((self.pen.len(), bytes));
                    }
                    0
                }
                15 if CFF2 => {
                    let [.., outer] = values[..len] else {
                        return Err(Error::Malformed("charstring operands"));
                    };
                    self.vsindex = (outer as i32).clamp(0, 0xffff) as u16;
                    self.regions = None;
                    self.cached_active = None;
                    0
                }
                12 => match code.take(data)? {
                    // `dotsection` does nothing; in CFF it leaves its
                    // operands to the next operator, so a `seac` endchar
                    // after it composes, and in CFF2 it clears them, as in
                    // HarfBuzz. TN 5177 marks it as clearing the stack.
                    [0] if CFF2 => 0,
                    [0] => len,
                    [escaped @ ..34] if !CFF2 => self.calculate(escaped, values, len)?,
                    [escaped] => {
                        self.escape(escaped, &values[..len])?;
                        0
                    }
                },
                _ => return Err(Error::Malformed("charstring operator")),
            };
        }
    }

    /// `seac`: the base glyph of Standard Encoding code `bchar`, then the
    /// accent of `achar` moved by `offset`; a seac inside a seac fails, as
    /// in HarfBuzz. It ends its charstring, whose state the components'
    /// replaces. O(o) for the o operations of the two components, beside
    /// the charset's glyphs at the font's first `seac`.
    #[cold]
    #[inline(never)]
    fn seac(
        &mut self,
        values: &mut [f32; CFF2_STACK + 8],
        offset: Point,
        [bchar, achar]: [f32; 2],
    ) -> Result<()> {
        if self.in_seac {
            return Err(Error::Malformed("seac within seac"));
        }
        let glyph = |code: f32| {
            let glyph = (self.source.cff).standard_glyph(self.source.data, code as u8);
            glyph.ok_or(Error::Malformed("seac glyph"))
        };
        let (base, accent) = (glyph(bchar)?, glyph(achar)?);
        self.close();
        self.in_seac = true;
        let mut merged = self.bounds;
        for (glyph, offset) in [(base, [0.0, 0.0]), (accent, offset)] {
            self.select(glyph)?;
            self.point = [0.0, 0.0];
            self.width_done = false;
            self.stems = 0;
            self.mask_len = 0;
            self.stored = 0;
            self.bounds = Bounds::EMPTY;
            self.pen.set_offset(offset);
            let range = self.source.cff.charstring_range(self.source.data, glyph)?;
            self.run::<false>(values, range)?;
            self.close();
            if let Some([x0, y0, x1, y1]) = self.bounds.get() {
                let [ox, oy] = offset;
                merged.grow(x0 + ox, y0 + oy);
                merged.grow(x1 + ox, y1 + oy);
            }
        }
        self.bounds = merged;
        self.pen.set_offset([0.0, 0.0]);
        Ok(())
    }
}

#[cfg(test)]
pub mod tests {
    use std::time::{Duration, Instant};

    use super::super::super::tables::cff::tests::{index, int};
    use super::super::super::tables::var::tests::store;
    use super::super::{Command, IDENTITY, MAX_WORK};
    use super::*;

    /// A name-keyed CFF of `charstrings` with global and local subrs.
    /// O(n).
    pub fn cff1(charstrings: &[Vec<u8>], global: &[Vec<u8>], local: &[Vec<u8>]) -> Vec<u8> {
        cff1_private(charstrings, global, local, &[])
    }

    /// [`cff1`] with the Private DICT entries `fields` before its `Subrs`.
    /// O(n).
    pub fn cff1_private(
        charstrings: &[Vec<u8>],
        global: &[Vec<u8>],
        local: &[Vec<u8>],
        fields: &[u8],
    ) -> Vec<u8> {
        let global = index(global);
        let charstrings = index(charstrings);
        let local = index(local);
        // Header, a one-name INDEX, a Top DICT INDEX of 17 bytes, and an
        // empty String INDEX come first.
        let at_charstrings = 4 + 6 + 22 + 2 + global.len();
        let private = [fields, &int(fields.len() as i32 + 6), &[19]].concat();
        let at_private = at_charstrings + charstrings.len();
        let top = [
            int(at_charstrings as i32),
            vec![17],
            int(private.len() as i32),
            int(at_private as i32),
            vec![18],
        ]
        .concat();
        assert_eq!(top.len(), 17);
        let mut out = vec![1, 0, 4, 1];
        out.extend(index(&[b"T".to_vec()]));
        out.extend(index(&[top]));
        out.extend(index(&[]));
        out.extend(global);
        out.extend(charstrings);
        out.extend(private);
        out.extend(local);
        out
    }

    /// A CFF2 of `charstrings` over one axis, whose store has one region
    /// peaking at 1. O(n).
    pub fn cff2(charstrings: &[Vec<u8>]) -> Vec<u8> {
        cff2_store(
            charstrings,
            &store(1, &[vec![(0, 16384, 16384)]], &[], false),
        )
    }

    /// A CFF2 of `charstrings` with the item variation store `variation`.
    /// O(n).
    fn cff2_store(charstrings: &[Vec<u8>], variation: &[u8]) -> Vec<u8> {
        let index2 = |objects: &[Vec<u8>]| {
            let mut out = (objects.len() as u32).to_be_bytes().to_vec();
            out.extend(&index(objects)[2..]);
            out
        };
        let charstrings = index2(charstrings);
        let at_charstrings = 5 + 19 + 4;
        let at_fd_array = at_charstrings + charstrings.len();
        let fd = [int(0), int(0), vec![18]].concat();
        let fd_array = index2(&[fd]);
        let at_store = at_fd_array + fd_array.len();
        let top = [
            int(at_charstrings as i32),
            vec![17],
            int(at_fd_array as i32),
            vec![12, 36],
            int(at_store as i32),
            vec![24],
        ]
        .concat();
        assert_eq!(top.len(), 19);
        let mut out = vec![2, 0, 5, 0, 19];
        out.extend(top);
        out.extend([0, 0, 0, 0]);
        out.extend(charstrings);
        out.extend(fd_array);
        out.extend((variation.len() as u16).to_be_bytes());
        out.extend(variation);
        out
    }

    /// A charstring number.
    pub fn n(value: i32) -> Vec<u8> {
        if (-107..=107).contains(&value) {
            vec![(value + 139) as u8]
        } else {
            let mut out = vec![28];
            out.extend((value as i16).to_be_bytes());
            out
        }
    }

    fn code(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.concat()
    }

    /// The commands of `glyph` and its hints, at region `scalars`.
    fn run(table: &[u8], cff2: bool, glyph: u16, scalars: &[f32]) -> Result<(Vec<Command>, Hints)> {
        load(table, cff2, glyph, scalars, MAX_WORK).0
    }

    /// [`run`] within `limit`, with the load's work, failed or not.
    fn load(
        table: &[u8],
        cff2: bool,
        glyph: u16,
        scalars: &[f32],
        limit: u64,
    ) -> (Result<(Vec<Command>, Hints)>, u64) {
        let cff = match Cff::parse(table, cff2) {
            Ok(cff) => cff,
            Err(error) => return (Err(error), 0),
        };
        let store = cff
            .variation_store(table)
            .map(|data| Store::new(data).unwrap());
        let source = Source {
            data: table,
            cff: &cff,
            store,
            scalars,
        };
        let mut out = Vec::new();
        let mut hints = Hints::default();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(limit);
        let loaded = outline(&source, glyph, &mut hints, &mut pen, &mut work);
        (loaded.map(|_| (out, hints)), work.spent)
    }

    /// The work of loading `glyph`, failed or not.
    fn work(table: &[u8], cff2: bool, glyph: u16) -> u64 {
        load(table, cff2, glyph, &[], MAX_WORK).1
    }

    #[test]
    fn draws_path_operators_after_the_width() {
        // Width 500, rmoveto (10, 20), rlineto (100, 0), hvcurveto, then an
        // hmoveto that closes the first contour, vlineto, endchar.
        let glyph = code(&[
            n(500),
            n(10),
            n(20),
            vec![21],
            n(100),
            n(0),
            vec![5],
            n(10),
            n(20),
            n(30),
            n(40),
            vec![31],
            n(50),
            vec![22],
            n(60),
            n(-70),
            vec![7],
            vec![14],
        ]);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (commands, _) = run(&table, false, 1, &[]).unwrap();
        // 12 operands and 6 operators.
        assert_eq!(work(&table, false, 1), 18);
        assert_eq!(
            commands,
            [
                Command::Move([10.0, 20.0]),
                Command::Line([110.0, 20.0]),
                Command::Cubic([120.0, 20.0], [140.0, 50.0], [140.0, 90.0]),
                Command::Close,
                Command::Move([190.0, 90.0]),
                Command::Line([190.0, 150.0]),
                Command::Line([120.0, 150.0]),
                Command::Close,
            ]
        );
    }

    #[test]
    fn calls_subroutines_with_their_bias_and_collects_hints() {
        // Local subr 0 (biased −107) draws a line and returns; global subr
        // 1 (−106) calls it.
        let local = vec![code(&[n(5), n(5), vec![5, 11]])];
        let global = vec![vec![11], code(&[n(-107), vec![10, 11]])];
        // hstem with a width and two stems, then hintmask with an implied
        // vstem: three stems, one mask byte.
        let glyph = code(&[
            n(400),
            n(10),
            n(20),
            n(5),
            n(-21),
            vec![18],
            n(30),
            n(40),
            vec![19],
            vec![0b1010_0000],
            n(0),
            n(0),
            vec![21],
            n(-106),
            vec![29],
            vec![14],
        ]);
        let table = cff1(&[vec![14], glyph], &global, &local);
        let (commands, hints) = run(&table, false, 1, &[]).unwrap();
        assert_eq!(commands[1], Command::Line([5.0, 5.0]));
        assert_eq!(hints.stems.len(), 3);
        assert_eq!(
            hints.stems[1],
            Stem {
                horizontal: true,
                position: 5.0,
                width: -21.0
            }
        );
        assert!(!hints.stems[2].horizontal);
        assert_eq!(
            hints.masks,
            [(0, [0b1010_0000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]
        );
        // Stems are clamped to the glyph's bounds: the first at y 10 lies
        // above the line's y of 5.
        assert_eq!(hints.stems[0].position, 5.0);
    }

    #[test]
    fn clamps_stems_declared_after_drawing_to_full_glyph_bounds() {
        // 0 0 rmoveto 0 100 rlineto 300 50 hstem endchar
        let glyph = code(&[
            n(0),
            n(0),
            vec![21],
            n(0),
            n(100),
            vec![5],
            n(300),
            n(50),
            vec![1, 14],
        ]);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (_, hints) = run(&table, false, 1, &[]).unwrap();
        assert_eq!(
            hints.stems,
            [Stem {
                horizontal: true,
                position: 100.0,
                width: 0.0,
            }]
        );
    }

    #[test]
    fn clamps_cff2_stems_declared_after_drawing_to_full_glyph_bounds() {
        // 0 0 rmoveto 0 100 rlineto 300 50 hstem (CFF2, no endchar)
        let glyph = code(&[
            n(0),
            n(0),
            vec![21],
            n(0),
            n(100),
            vec![5],
            n(300),
            n(50),
            vec![1],
        ]);
        let table = cff2(&[vec![], glyph]);
        let (_, hints) = run(&table, true, 1, &[]).unwrap();
        assert_eq!(
            hints.stems,
            [Stem {
                horizontal: true,
                position: 100.0,
                width: 0.0,
            }]
        );
    }

    #[test]
    fn drops_hints_with_a_negative_width_other_than_an_edge() {
        let glyph = code(&[
            n(10),
            n(-5),
            vec![1],
            n(0),
            n(0),
            vec![21],
            n(5),
            n(5),
            vec![5, 14],
        ]);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (_, hints) = run(&table, false, 1, &[]).unwrap();
        assert!(hints.stems.is_empty());
    }

    #[test]
    fn keeps_edge_hints_and_drops_more_than_96_stems() {
        // TN 5177's figure 4: 121 −21 400 −20 hstem, a bottom edge at 100
        // and a top edge at 500.
        let draw = [n(0), n(0), vec![21], n(0), n(600), vec![5, 14]].concat();
        let glyph = code(&[n(121), n(-21), n(400), n(-20), vec![1], draw.clone()]);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (_, hints) = run(&table, false, 1, &[]).unwrap();
        let stems: Vec<_> = hints.stems.iter().map(|s| (s.position, s.width)).collect();
        assert_eq!(stems, [(121.0, -21.0), (500.0, -20.0)]);
        // 97 stems of 1 unit, 1 apart, in hstems of at most 24 stems.
        let mut glyph = Vec::new();
        let mut left = 97;
        while left > 0 {
            let count = left.min(24);
            for _ in 0..count {
                glyph.extend([n(1), n(1)].concat());
            }
            glyph.push(1);
            left -= count;
        }
        glyph.extend(draw);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (_, hints) = run(&table, false, 1, &[]).unwrap();
        assert!(hints.stems.is_empty());
    }

    #[test]
    fn draws_flex_as_two_curves() {
        let flex = code(&[
            n(0),
            n(0),
            vec![21],
            n(1),
            n(2),
            n(3),
            n(4),
            n(5),
            n(6),
            n(7),
            n(8),
            n(9),
            n(10),
            n(11),
            n(12),
            n(50),
            vec![12, 35],
            n(1),
            n(2),
            n(3),
            n(4),
            n(5),
            n(6),
            n(7),
            vec![12, 34],
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(9),
            vec![12, 37],
            vec![14],
        ]);
        let table = cff1(&[vec![14], flex], &[], &[]);
        let (commands, _) = run(&table, false, 1, &[]).unwrap();
        assert_eq!(
            commands[1],
            Command::Cubic([1.0, 2.0], [4.0, 6.0], [9.0, 12.0])
        );
        assert_eq!(
            commands[2],
            Command::Cubic([16.0, 20.0], [25.0, 30.0], [36.0, 42.0])
        );
        // hflex from (36, 42): (1, 0), (2, 3), (4, 0); (5, 0), (6, −3), (7, 0).
        assert_eq!(
            commands[3],
            Command::Cubic([37.0, 42.0], [39.0, 45.0], [43.0, 45.0])
        );
        assert_eq!(
            commands[4],
            Command::Cubic([48.0, 45.0], [54.0, 42.0], [61.0, 42.0])
        );
        // flex1 with equal sums: the last point returns in x, takes d6 in y.
        let Command::Cubic(_, _, end) = commands[6] else {
            panic!()
        };
        assert_eq!(end, [61.0, 42.0 + 5.0 + 9.0]);
    }

    #[test]
    fn composes_seac_from_standard_encoding() {
        // 40 glyphs under the ISOAdobe charset, glyph i of SID i: 'A' is
        // code 65, SID 34; the grave accent, code 193, SID 124, is too far,
        // so the accent is 'B', SID 35.
        let mut charstrings = vec![vec![14]; 40];
        charstrings[34] = code(&[n(0), n(0), vec![21], n(10), n(0), vec![5, 14]]);
        charstrings[35] = code(&[n(0), n(0), vec![21], n(0), n(10), vec![5, 14]]);
        charstrings[1] = code(&[n(300), n(100), n(200), n(65), n(66), vec![14]]);
        let table = cff1(&charstrings, &[], &[]);
        let (commands, _) = run(&table, false, 1, &[]).unwrap();
        assert_eq!(
            commands,
            [
                Command::Move([0.0, 0.0]),
                Command::Line([10.0, 0.0]),
                Command::Close,
                Command::Move([100.0, 200.0]),
                Command::Line([100.0, 210.0]),
                Command::Close,
            ]
        );
        // 6 items, and 7 in each component.
        assert_eq!(work(&table, false, 1), 6 + 2 * 7);
        // dotsection keeps the operands for endchar, as in HarfBuzz; in
        // CFF2 it clears them, so a line after it takes only the operands
        // that follow.
        charstrings[2] = code(&[n(100), n(200), n(65), n(66), vec![12, 0, 14]]);
        let table = cff1(&charstrings, &[], &[]);
        let (dotted, _) = run(&table, false, 2, &[]).unwrap();
        assert_eq!(dotted, commands);
        let line = code(&[
            n(0),
            n(0),
            vec![21],
            n(100),
            n(0),
            vec![12, 0],
            n(0),
            n(100),
            vec![5],
        ]);
        let (cleared, _) = run(&cff2(&[vec![], line]), true, 1, &[]).unwrap();
        assert_eq!(cleared[1], Command::Line([0.0, 100.0]));
        // A seac naming a code no glyph has fails, its work counted.
        charstrings[1] = code(&[n(100), n(200), n(65), n(193), vec![14]]);
        let table = cff1(&charstrings, &[], &[]);
        assert!(run(&table, false, 1, &[]).is_err());
        assert_eq!(work(&table, false, 1), 4 + 1);
    }

    #[test]
    fn evaluates_arithmetic_storage_and_conditional_operators() {
        // The `depth` operands `program` leaves, as an rlineto draws them.
        let stack = |program: &[Vec<u8>], depth: usize| -> Vec<f32> {
            let pad = if depth % 2 == 1 { n(0) } else { vec![] };
            let glyph = code(&[n(0), vec![22], code(program), pad, vec![5, 14]]);
            let table = cff1(&[vec![14], glyph], &[], &[]);
            let (commands, _) = run(&table, false, 1, &[]).unwrap();
            let mut at = [0.0, 0.0];
            let mut steps = Vec::new();
            for command in &commands {
                if let &Command::Line([x, y]) = command {
                    steps.extend([x - at[0], y - at[1]]);
                    at = [x, y];
                }
            }
            assert_eq!(steps.len(), depth.next_multiple_of(2));
            steps.truncate(depth);
            steps
        };
        let op = |op: u8| vec![12, op];
        let fixed = |value: f32| {
            let bits = ((value * 65536.0) as i32).to_be_bytes();
            [&[255][..], &bits].concat()
        };
        type Case<'a> = (&'a str, &'a [Vec<u8>], &'a [f32]);
        let cases: [Case; 25] = [
            ("and", &[n(3), n(0), op(3), n(-1), n(2), op(3)], &[0.0, 1.0]),
            ("or", &[n(0), n(0), op(4), n(0), n(5), op(4)], &[0.0, 1.0]),
            ("not", &[n(0), op(5), n(7), op(5)], &[1.0, 0.0]),
            ("abs", &[n(-60), op(9), n(60), op(9)], &[60.0, 60.0]),
            ("add", &[n(60), n(-2), op(10)], &[58.0]),
            ("sub", &[n(60), n(2), op(11)], &[58.0]),
            ("div", &[n(-2), n(3), op(12)], &[-43691.0 / 65536.0]),
            // Dividing by 0 gives the largest number, here quartered.
            (
                "div by 0",
                &[n(1), n(0), op(12), fixed(0.25), op(24)],
                &[8192.0],
            ),
            (
                "negative div by 0",
                &[n(-1), n(0), op(12), fixed(0.25), op(24)],
                &[-8192.0],
            ),
            ("neg", &[n(60), op(14)], &[-60.0]),
            ("eq", &[n(5), n(5), op(15), n(5), n(6), op(15)], &[1.0, 0.0]),
            ("drop", &[n(5), n(7), op(18)], &[5.0]),
            (
                "put and get",
                &[n(60), n(31), op(20), n(31), op(21), n(30), op(21)],
                &[60.0, 0.0],
            ),
            (
                "put and get outside the array",
                &[n(9), n(8), n(32), op(20), n(-1), op(21)],
                &[9.0],
            ),
            ("ifelse, less", &[n(60), n(20), n(1), n(2), op(22)], &[60.0]),
            (
                "ifelse, equal",
                &[n(60), n(20), n(2), n(2), op(22)],
                &[60.0],
            ),
            (
                "ifelse, greater",
                &[n(60), n(20), n(2), n(1), op(22)],
                &[20.0],
            ),
            ("random", &[op(23), op(23)], &[0.5, 0.5]),
            ("mul", &[fixed(1.5), n(-3), op(24)], &[-4.5]),
            (
                "sqrt",
                &[n(16), op(26), n(2), op(26), n(-1), op(26)],
                &[4.0, 92682.0 / 65536.0, 0.0],
            ),
            ("dup", &[n(7), op(27), op(24)], &[49.0]),
            ("exch", &[n(60), n(2), op(28)], &[2.0, 60.0]),
            (
                "index",
                &[
                    n(10),
                    n(20),
                    n(30),
                    n(1),
                    op(29),
                    n(-1),
                    op(29),
                    n(9),
                    op(29),
                ],
                &[10.0, 20.0, 30.0, 20.0, 20.0, 10.0],
            ),
            (
                "roll up",
                &[n(1), n(2), n(3), n(4), n(4), n(5), op(30)],
                &[4.0, 1.0, 2.0, 3.0],
            ),
            (
                "roll down",
                &[n(1), n(2), n(3), n(4), n(3), n(-1), op(30)],
                &[1.0, 3.0, 4.0, 2.0],
            ),
        ];
        for (name, program, left) in cases {
            assert_eq!(stack(program, left.len()), left, "{name}");
        }
    }

    #[test]
    fn fails_arithmetic_without_its_operands_or_room_and_in_cff2() {
        let load = |program: &[Vec<u8>]| {
            let table = cff1(&[vec![14], code(program)], &[], &[]);
            run(&table, false, 1, &[]).map(|_| ())
        };
        let operands = Err(Error::Malformed("charstring operands"));
        assert_eq!(load(&[n(1), vec![12, 10]]), operands);
        assert_eq!(load(&[n(1), n(2), n(3), vec![12, 22]]), operands);
        assert_eq!(load(&[n(1), n(3), n(1), vec![12, 30]]), operands);
        assert_eq!(load(&[n(0), vec![12, 29]]), operands);
        let full: Vec<u8> = (0..48).flat_map(|_| n(1)).collect();
        let depth = Err(Error::Limit("charstring operand stack"));
        assert_eq!(load(&[full.clone(), vec![12, 27]]), depth);
        assert_eq!(load(&[full, vec![12, 23]]), depth);
        // Reserved, and in CFF2 all of them.
        let unknown = Err(Error::Unsupported("charstring operator"));
        assert_eq!(load(&[n(1), n(1), vec![12, 13]]), unknown);
        for op in 1..34 {
            let glyph = code(&[n(0), n(0), n(1), n(1), vec![12, op]]);
            let table = cff2(&[vec![], glyph]);
            assert_eq!(run(&table, true, 1, &[]).map(|_| ()), unknown);
        }
    }

    #[test]
    fn stores_operands_for_one_charstring_only() {
        // 'A' stores 70 and draws to it; 'B' stores nothing and draws to
        // what it gets.
        let mut charstrings = vec![vec![14]; 40];
        let draw = code(&[n(0), vec![22], n(0), vec![12, 21], n(9), vec![5, 14]]);
        charstrings[34] = code(&[n(70), n(0), vec![12, 20], draw.clone()]);
        charstrings[35] = draw;
        charstrings[1] = code(&[n(0), n(0), n(65), n(66), vec![14]]);
        let table = cff1(&charstrings, &[], &[]);
        let cff = Cff::parse(&table, false).unwrap();
        let source = Source {
            data: &table,
            cff: &cff,
            store: None,
            scalars: &[],
        };
        let mut scratch = Scratch::default();
        let mut lines = |glyph| -> Vec<Command> {
            let mut out = Vec::new();
            outline_into(
                &source,
                glyph,
                &mut Hints::default(),
                &mut scratch,
                &mut Pen::new(&mut out, IDENTITY, 1000),
                &mut Work::new(MAX_WORK),
            )
            .unwrap();
            out.retain(|command| matches!(command, Command::Line(_)));
            out
        };
        let (stored, unset) = (Command::Line([70.0, 9.0]), Command::Line([0.0, 9.0]));
        assert_eq!(lines(34), [stored]);
        assert_eq!(lines(35), [unset]);
        assert_eq!(lines(1), [stored, unset]);
    }

    #[test]
    fn stops_at_the_nesting_stack_and_operation_limits() {
        // Subr i calls subr i + 1, `depth` deep, by its number in one byte
        // or in three.
        let one = |number: i32| n(number);
        let three = |number: i32| [&[28][..], &(number as i16).to_be_bytes()].concat();
        for (call, number) in [
            (29, &one as &dyn Fn(i32) -> Vec<u8>),
            (29, &three),
            (10, &one),
        ] {
            let nested = |depth: i32| {
                let mut subrs: Vec<Vec<u8>> = (1..depth)
                    .map(|next| code(&[number(next - 107), vec![call, 11]]))
                    .collect();
                subrs.push(vec![11]);
                let glyph = code(&[number(-107), vec![call, 14]]);
                let (global, local) = if call == 29 {
                    (subrs, vec![])
                } else {
                    (vec![], subrs)
                };
                let table = cff1(&[vec![14], glyph], &global, &local);
                run(&table, false, 1, &[]).map(|_| ())
            };
            assert_eq!(nested(MAX_SUBR_DEPTH as i32), Ok(()));
            assert_eq!(
                nested(MAX_SUBR_DEPTH as i32 + 1),
                Err(Error::Limit("subroutine nesting"))
            );
        }
        let deep = code(&[(0..49).flat_map(|_| n(1)).collect(), vec![14]]);
        let table = cff1(&[vec![14], deep], &[], &[]);
        assert_eq!(
            run(&table, false, 1, &[]).map(|_| ()),
            Err(Error::Limit("charstring operand stack"))
        );
        let long: Vec<u8> = (0..70_000)
            .flat_map(|_| [140, 140, 5])
            .chain([14])
            .collect();
        let table = cff1(&[vec![14], long], &[], &[]);
        assert_eq!(work(&table, false, 1), u64::from(MAX_OPS) + 1);
        assert_eq!(
            run(&table, false, 1, &[]).map(|_| ()),
            Err(Error::Limit("charstring operations"))
        );
    }

    #[test]
    fn blends_cff2_operands_at_the_instance() {
        // rmoveto (10 + 4s, 20 − 2s), rlineto (100, 0), for scalar s.
        let glyph = code(&[
            n(10),
            n(20),
            n(4),
            n(-2),
            n(2),
            vec![16],
            vec![21],
            n(100),
            n(0),
            vec![5],
        ]);
        let table = cff2(&[vec![], glyph]);
        let (commands, _) = run(&table, true, 1, &[0.5]).unwrap();
        assert_eq!(
            commands,
            [
                Command::Move([12.0, 19.0]),
                Command::Line([112.0, 19.0]),
                Command::Close
            ]
        );
        let (commands, _) = run(&table, true, 1, &[0.0]).unwrap();
        assert_eq!(commands[0], Command::Move([10.0, 20.0]));
        // 10 operators and operands, and the blend's 2 values and 2
        // deltas, which it charges before it reads them: a limit of 9
        // fails there, past its 6 operations.
        assert_eq!(load(&table, true, 1, &[0.5], u64::MAX).1, 10 + 4);
        assert!(load(&table, true, 1, &[0.5], 14).0.is_ok());
        let (failed, spent) = load(&table, true, 1, &[0.5], 13);
        assert_eq!(
            (failed.map(|_| ()), spent),
            (Err(Error::Limit("outline work")), 14)
        );
        assert_eq!(load(&table, true, 1, &[0.5], 9).1, 6 + 4);
        // CFF2 has no endchar.
        let table = cff2(&[vec![], vec![14]]);
        assert!(run(&table, true, 1, &[0.0]).is_err());
    }

    #[test]
    fn blends_over_each_set_of_regions_whose_scalars_are_not_zero() {
        // `3 blend`, then hlineto: right by the first value, up by the
        // second, right by the third.
        for regions in 0..=8 {
            let delta = |value: usize, region: usize| 11 * value as i32 - 9 * region as i32 + 20;
            let mut parts: Vec<Vec<u8>> = (0..3).map(|value| n(30 * value - 40)).collect();
            for value in 0..3 {
                parts.extend((0..regions).map(|region| n(delta(value, region))));
            }
            parts.extend([n(3), vec![16, 6]]);
            let variation = store(1, &vec![vec![(0, 16384, 16384)]; regions], &[], false);
            let table = cff2_store(&[vec![], code(&parts)], &variation);
            for set in 0..1u32 << regions {
                // Scalars whose products round, so that a sum in another
                // order has other bits.
                let scalars: Vec<f32> = (0..regions)
                    .map(|region| (set >> region & 1) as f32 / (region + 3) as f32)
                    .collect();
                let [a, b, c] = [0, 1, 2].map(|value| {
                    let start = (30 * value as i32 - 40) as f32;
                    let deltas = (0..regions).map(|region| delta(value, region) as f32);
                    deltas
                        .zip(&scalars)
                        .fold(start, |sum, (delta, scalar)| sum + delta * scalar)
                });
                let (commands, _) = run(&table, true, 1, &scalars).unwrap();
                assert_eq!(
                    commands,
                    [
                        Command::Move([0.0, 0.0]),
                        Command::Line([a, 0.0]),
                        Command::Line([a, b]),
                        Command::Line([a + c, b]),
                        Command::Close,
                    ],
                    "{scalars:?}"
                );
            }
        }
    }

    #[test]
    fn reads_region_scalars_only_for_a_blend_that_counts_as_many() {
        // `0 vsindex`, then a blend of no values or of one, over the most
        // regions the stack holds deltas for beside the value and the
        // count; and a blend of no values past the item variation data.
        let variation = store(1, &vec![vec![(0, 16384, 16384)]; 511], &[], false);
        let none = code(&[n(0), vec![15], n(0), vec![16]]);
        let one = code(&[n(0), vec![15], vec![139; 512], n(1), vec![16]]);
        let past = code(&[n(1), vec![15], n(0), vec![16]]);
        let table = cff2_store(&[none, one, past], &variation);
        let cff = Cff::parse(&table, true).unwrap();
        let source = Source {
            data: &table,
            cff: &cff,
            store: Some(Store::new(cff.variation_store(&table).unwrap()).unwrap()),
            scalars: &[1.0; 511],
        };
        // How a load ends, its work, and the scalars it read.
        let load = |glyph| {
            let mut scratch = Scratch::default();
            let (mut out, mut hints) = (Vec::new(), Hints::default());
            let mut pen = Pen::new(&mut out, IDENTITY, 1000);
            let mut work = Work::new(MAX_WORK);
            let loaded = outline_into(
                &source,
                glyph,
                &mut hints,
                &mut scratch,
                &mut pen,
                &mut work,
            );
            (loaded.map(|_| ()), work.spent, scratch.active.len())
        };
        assert_eq!(load(0), (Ok(()), 4, 0));
        assert_eq!(load(1), (Ok(()), 2 + 512 + 2 + 512, 511));
        assert_eq!(
            load(2),
            (Err(Error::Malformed("vsindex past the store")), 4, 0)
        );
    }

    #[test]
    fn a_blend_of_no_values_costs_the_same_whatever_regions_are_active() {
        // A blend of one value over 511 regions, all active or none, then
        // blends of no values, which count only as operators and operands.
        let variation = store(1, &vec![vec![(0, 16384, 16384)]; 511], &[], false);
        let mut glyph = code(&[vec![139; 512], n(1), vec![16]]);
        glyph.extend([139, 16].repeat(1000));
        let table = cff2_store(&[vec![], glyph], &variation);
        // The quickest of many short loads is one that nothing interrupted.
        let mut quickest = [Duration::MAX; 2];
        for _ in 0..100 {
            for (quickest, scalar) in quickest.iter_mut().zip([0.0, 1.0]) {
                let start = Instant::now();
                let (loaded, work) = load(&table, true, 1, &[scalar; 511], MAX_WORK);
                *quickest = start.elapsed().min(*quickest);
                assert_eq!((loaded.map(|_| ()), work), (Ok(()), 514 + 512 + 2000));
            }
        }
        assert!(quickest[1] < 4 * quickest[0], "{quickest:?}");
    }

    #[test]
    fn stops_blends_without_regions_at_the_work_limit() {
        // 512 operands, then `512 blend` over and over against item
        // variation data of no regions: each blend reads 512 operands and
        // leaves them, for two operations. Under MAX_OPS alone its
        // 131.584 operations would read 512 × 2¹⁶ operands.
        let variation = store(1, &[], &[], false);
        let mut glyph = code(&(0..512).map(|_| n(0)).collect::<Vec<_>>());
        for _ in 0..(1 << 16) {
            glyph.extend(n(512));
            glyph.push(16);
        }
        let table = cff2_store(&[vec![], glyph], &variation);
        let (failed, spent) = load(&table, true, 1, &[], MAX_WORK);
        assert_eq!(failed.map(|_| ()), Err(Error::Limit("outline work")));
        // Past the limit by the last blend's charge at most.
        assert!(spent > MAX_WORK && spent <= MAX_WORK + 512, "{spent}");
    }

    #[test]
    fn rejects_negative_and_past_count_subroutine_numbers() {
        let subrs = [vec![11]];
        // Biased index -108 + 107 = -1: negative subroutine number.
        let neg = code(&[n(-108), vec![29, 14]]);
        // Biased index -106 + 107 = 1 == subrs.len(): past the INDEX count.
        let past = code(&[n(-106), vec![29, 14]]);
        let table = cff1(&[vec![14], neg, past], &subrs, &[]);
        for glyph in [1, 2] {
            assert_eq!(
                run(&table, false, glyph, &[]).map(|_| ()),
                Err(Error::Malformed("INDEX object past its count"))
            );
        }
    }
}

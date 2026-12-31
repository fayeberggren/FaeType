//! TrueType `glyf` outlines: simple glyphs from their flag, x, and y
//! streams, composites resolved recursively under HarfBuzz's limits
//! (`hb-limits.hh`, `OT/glyf/Glyph.hh`), and `gvar` deltas applied to each
//! glyph's points, a composite's points being its component offsets, with
//! the four phantom points that carry its metrics.
//!
//! A load counts its work as it goes ([`Work`]) and fails once that passes
//! the caller's limit, before the work it would do: each glyph visited,
//! six units for each component record read, each contour end and point
//! read, each point a component's placement moves, and the `gvar` work of
//! every visit.
//!
//! A composite places each component by its 2 × 2 transform and its offset,
//! the offset scaled only under `SCALED_COMPONENT_OFFSET`, or for a
//! point-matched component (`ARGS_ARE_XY_VALUES` clear) so that the
//! component's point lands on the composite's point of the given number,
//! counted from the composite's first point, as FreeType and fontTools
//! count it. The composite's four phantom points follow the points it has
//! so far, and the component's follow its own, as OpenType numbers them;
//! HarfBuzz takes a composite's number past its points for one of the
//! component's, and FreeType refuses the glyph. A component naming a glyph
//! already on its path is skipped, as HarfBuzz's decycler skips it.
//! `USE_MY_METRICS` gives the composite the component's phantom points,
//! which metrics read without the outline ([`phantoms`]). The
//! outline is drawn moved so its left phantom point lies at x = 0, as
//! HarfBuzz draws it, which places a glyph whose `hmtx` bearing differs
//! from its x minimum, or whose deltas move that point, at its bearing.
//! Instructions are skipped by their length.
//!
//! A simple glyph's flags decode first, then its points, eight a step
//! (`simd::glyf_points`), and its contours are drawn from them. Under the
//! identity transform points that all lie within the pen's limit are drawn
//! as they are, as mapping them would leave them.

use std::convert::Infallible;
use std::mem::MaybeUninit;

use super::super::simd;
use super::super::tables::glyf::{
    self, Loca, ON_CURVE, REPEAT, X_SAME_OR_POSITIVE, Y_SAME_OR_POSITIVE,
};
use super::super::tables::gvar::Gvar;
use super::super::tables::metrics::Metrics;
use super::super::tables::{Error, Reader, Result, TRUNCATED, padded, u16_at};
use super::variation::{self, Deltas};
use super::{Command, Mapping, Pen, Point, Sink, Work};
use crate::raster::Raster;
use crate::raster::edges::trace::Trace;
use crate::raster::edges::zero_scatter;
use crate::simd::Kernel;

/// The deepest composite nesting.
pub const MAX_DEPTH: u32 = 16;
/// The most glyphs one top-level glyph may visit
/// (`HB_MAX_GRAPH_EDGE_COUNT`).
pub const MAX_VISITS: u32 = 16_384;
/// The most points one top-level glyph may have (`HB_GLYF_MAX_POINTS`).
pub const MAX_POINTS: usize = 200_000;

/// The most bytes of a simple glyph whose x sums hold in an `i32` when they
/// start at the shift that puts its left phantom point at x = 0, which is
/// 65.535 at most: two bytes move a sum by 2¹⁵ at most.
const MAX_SHIFTED: usize = 131_068;

/// The flag of a point whose deltas are 0 and take no bytes.
const SAME: u8 = X_SAME_OR_POSITIVE | Y_SAME_OR_POSITIVE;

/// A byte of 1 in each lane of a word.
const LANES: u64 = 0x0101_0101_0101_0101;
/// [`REPEAT`] in each byte of a word.
const REPEATS: u64 = REPEAT as u64 * LANES;

pub(crate) const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
pub(crate) const ARGS_ARE_XY_VALUES: u16 = 0x0002;
const WE_HAVE_A_SCALE: u16 = 0x0008;
pub(crate) const MORE_COMPONENTS: u16 = 0x0020;
const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
const WE_HAVE_INSTRUCTIONS: u16 = 0x0100;
const USE_MY_METRICS: u16 = 0x0200;
pub(crate) const OVERLAP_COMPOUND: u16 = 0x0400;
const SCALED_COMPONENT_OFFSET: u16 = 0x0800;
const UNSCALED_COMPONENT_OFFSET: u16 = 0x1000;

/// The [`Work`] of reading a component record and finding its glyph on the
/// path: up to 330 instructions, where a unit stands for 56.
const RECORD: u64 = 6;

/// The tables a `glyf` outline reads.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub glyf: &'a [u8],
    pub loca: Loca<'a>,
    pub hmtx: Metrics<'a>,
    pub vmtx: Option<Metrics<'a>>,
    /// The ascender and descender that stand in for `vmtx`.
    pub vertical: (i16, i16),
    /// `None` at the default location too, where no point takes deltas.
    pub gvar: Option<Gvar<'a>>,
}

/// The buffers outline loads reuse.
#[derive(Debug, Default)]
pub struct Scratch {
    /// The loaded glyph's points, and its contours' exclusive ends, the
    /// last of which counts the points. Decoding writes eight points at a
    /// time, past the last one too; the buffer keeps its length from load to
    /// load, so it fills only as it grows.
    points: Vec<Point>,
    ends: Vec<usize>,
    /// Each loaded point's flag byte at its point's index, whose
    /// `ON_CURVE` bit drawing reads, then room for [`read_flags`] to write
    /// past them, as `points`.
    flags: Vec<u8>,
    /// The components of each composite on the path, and its own points: its
    /// components' offsets, then its phantom points.
    components: Vec<Component>,
    own: Vec<Point>,
    /// The exclusive contour ends of the glyph being varied, counted from
    /// its first point.
    own_ends: Vec<usize>,
    pub(crate) deltas: Deltas,
    /// The glyphs on the path to the one being loaded.
    pub(crate) path: Vec<u16>,
}

impl Scratch {
    /// How many points are loaded. O(1).
    fn count(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }

    /// Forgets the glyphs read, for [`Scratch::read`]. O(1).
    pub(crate) fn clear(&mut self) {
        self.ends.clear();
        self.path.clear();
    }

    /// Reads the simple glyph `data` after the `base` points of those read
    /// since [`Scratch::clear`], and returns its points and where each of its
    /// contours ends, counted from the first point of all. O(c + p) for c
    /// contours and p points.
    pub(crate) fn read(
        &mut self,
        data: &glyf::Glyph,
        base: usize,
        budget: &mut Budget,
    ) -> Result<(&[Point], &[usize])> {
        let first = self.ends.len();
        read_simple(data, base, 0, self, budget)?;
        let ends = &self.ends[first..];
        let end = ends.last().copied().unwrap_or(base);
        Ok((&self.points[base..end], ends))
    }

    /// Whether each of the `count` points from `base` on lies on the curve,
    /// and what else its flag says, for [`Scratch::again`]. O(1).
    pub(crate) fn flags(&self, base: usize, count: usize) -> &[u8] {
        &self.flags[base..base + count]
    }

    /// Takes a glyph read before after the `base` points of the others, by its
    /// `flags`, and where its contours end, counted from its own first point.
    /// O(c + p) for c contours and p points.
    pub(crate) fn again(&mut self, base: usize, flags: &[u8], ends: &[usize]) {
        self.ends.extend(ends.iter().map(|end| base + end));
        let end = base + flags.len();
        if self.flags.len() < end + simd::GLYF_FLAGS {
            self.flags.resize(end + simd::GLYF_FLAGS, SAME);
        }
        self.flags[base..end].copy_from_slice(flags);
    }

    /// Draws the contours of the glyphs read into `sink`, each point at its
    /// number on both axes. O(p) for p points.
    pub(crate) fn draw_numbers(&mut self, sink: &mut impl Sink) {
        let count = self.count();
        self.points.clear();
        self.points
            .extend((0..count).map(|number| [number as f32; 2]));
        draw_contours(self, sink);
    }
}

/// A component record.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Component {
    flags: u16,
    pub glyph: u16,
    /// The offset, or the two point numbers of a point-matched component.
    args: [i32; 2],
    matrix: [f32; 4],
}

impl Component {
    /// Reads the next record of a composite. O(1).
    #[inline(always)]
    fn read(reader: &mut Reader) -> Result<Component> {
        let flags = reader.u16()?;
        let glyph = reader.u16()?;
        let xy = flags & ARGS_ARE_XY_VALUES != 0;
        let args = if flags & ARG_1_AND_2_ARE_WORDS != 0 {
            if xy {
                [i32::from(reader.i16()?), i32::from(reader.i16()?)]
            } else {
                [i32::from(reader.u16()?), i32::from(reader.u16()?)]
            }
        } else if xy {
            [i32::from(reader.i8()?), i32::from(reader.i8()?)]
        } else {
            [i32::from(reader.u8()?), i32::from(reader.u8()?)]
        };
        let mut f2dot14 = || -> Result<f32> { Ok(f32::from(reader.i16()?) / 16384.0) };
        let matrix = if flags & WE_HAVE_A_SCALE != 0 {
            let scale = f2dot14()?;
            [scale, 0.0, 0.0, scale]
        } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
            [f2dot14()?, 0.0, 0.0, f2dot14()?]
        } else if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
            [f2dot14()?, f2dot14()?, f2dot14()?, f2dot14()?]
        } else {
            [1.0, 0.0, 0.0, 1.0]
        };
        Ok(Component {
            flags,
            glyph,
            args,
            matrix,
        })
    }

    /// Appends the records of the composite `data` to `to`, charging `work` for
    /// each before it is read. O(c) for c records.
    pub fn list(data: &glyf::Glyph, to: &mut Vec<Component>, work: &mut Work) -> Result<()> {
        let mut reader = Reader::new(data.body);
        loop {
            work.charge(RECORD)?;
            let component = Component::read(&mut reader)?;
            to.push(component);
            if component.flags & MORE_COMPONENTS == 0 {
                return Ok(());
            }
        }
    }

    /// Its offset, 0 for a point-matched one: the composite's own point for
    /// it, which deltas move. O(1).
    pub fn offset(&self) -> Point {
        if self.matched() {
            [0.0; 2]
        } else {
            self.args.map(|arg| arg as f32)
        }
    }

    /// Whether the composite takes its phantom points.
    pub fn gives_metrics(&self) -> bool {
        self.flags & USE_MY_METRICS != 0
    }

    /// Whether its place is that of a point of the composite.
    fn matched(&self) -> bool {
        self.flags & ARGS_ARE_XY_VALUES == 0
    }

    /// Moves its points, those of `points` from `start` on, to their place
    /// after the composite's others, by `offset`, or, for a point-matched
    /// one, so that its point `args[1]` lands on the composite's point `args[0]`.
    /// The composite's `phantoms` follow its other points, and the component's
    /// own follow its points. A number past them matches nothing. It charges
    /// `work` for its points before it moves them, and again where two match.
    /// O(p) for its p points.
    #[inline(always)]
    pub fn place(
        &self,
        points: &mut [Point],
        start: usize,
        offset: Point,
        phantoms: [Point; 4],
        own_phantoms: [Point; 4],
        work: &mut Work,
    ) -> Result<()> {
        let [a, b, c, d] = self.matrix;
        let transform = |[x, y]: Point| [a * x + c * y, b * x + d * y];
        let scaled = self.flags & (SCALED_COMPONENT_OFFSET | UNSCALED_COMPONENT_OFFSET)
            == SCALED_COMPONENT_OFFSET;
        let shift = if scaled { transform(offset) } else { offset };
        let place = |point: Point| {
            let moved = transform(point);
            [moved[0] + shift[0], moved[1] + shift[1]]
        };
        let (composite, own) = points.split_at_mut(start);
        work.charge(own.len() as u64)?;
        if self.matrix == [1.0, 0.0, 0.0, 1.0] {
            for point in &mut *own {
                *point = [point[0] + shift[0], point[1] + shift[1]];
            }
        } else {
            for point in &mut *own {
                *point = place(*point);
            }
        }
        if self.matched() {
            let numbered = |points: &[Point], phantoms: [Point; 4], number: i32| {
                let number = number as usize;
                match points.get(number) {
                    Some(&point) => Some(point),
                    None => phantoms.get(number - points.len()).copied(),
                }
            };
            let target = numbered(composite, phantoms, self.args[0]);
            let point = numbered(own, own_phantoms.map(place), self.args[1]);
            if let (Some(target), Some(point)) = (target, point) {
                work.charge(own.len() as u64)?;
                let delta = [target[0] - point[0], target[1] - point[1]];
                for point in own {
                    point[0] += delta[0];
                    point[1] += delta[1];
                }
            }
        }
        Ok(())
    }
}

/// What a load counts against the limits.
pub(crate) struct Budget {
    visits: u32,
    pub work: Work,
}

impl Budget {
    pub fn new(work: Work) -> Budget {
        Budget { visits: 0, work }
    }

    /// Counts a visit to a glyph. O(1).
    pub fn visit(&mut self) -> Result<()> {
        self.visits += 1;
        self.work.charge(1)?;
        if self.visits > MAX_VISITS {
            return Err(Error::Limit("glyphs visited"));
        }
        Ok(())
    }
}

/// Draws `glyph` at `coords` into `pen`, its left phantom
/// point at x = 0, counting its work into `work` whether it succeeds or
/// fails, and failing once that passes `work`'s limit. O(min(w, limit))
/// for the w work units it would spend.
pub fn outline(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<()> {
    let mut budget = Budget::new(*work);
    let loaded = load(source, glyph, coords, scratch, &mut budget);
    *work = budget.work;
    let kept = match loaded? {
        Some(largest) => pen
            .mapping
            .kept_limit()
            .is_some_and(|limit| largest as f32 <= limit),
        None => pen.mapping.keeps(&scratch.points[..scratch.count()]),
    };
    if kept {
        draw_slots(pen, Keep, scratch);
    } else {
        let mapping = pen.mapping;
        draw_slots(pen, &mapping, scratch);
    }
    Ok(())
}

/// Stack limits for decoding simple `glyf` glyphs directly into `Trace`
/// without touching `Scratch`'s heap vectors.
const STACK_POINTS: usize = 128;
const STACK_CONTOURS: usize = 16;

/// A `glyf` outline source whose `vmtx` table is fetched only when a
/// composite, varied glyph, or phantom-point query needs it.
pub(crate) struct LazySource<'a, V> {
    pub glyf: &'a [u8],
    pub loca: Loca<'a>,
    pub hmtx: Metrics<'a>,
    pub vmtx: Option<V>,
    /// The ascender and descender that stand in for `vmtx`.
    pub vertical: (i16, i16),
    /// `None` at the default location too, where no point takes deltas.
    pub gvar: Option<Gvar<'a>>,
}

impl<'a, V: FnOnce() -> Option<Metrics<'a>>> LazySource<'a, V> {
    /// Materialises a [`Source`] by resolving `vmtx` once. O(as for `vmtx`).
    #[inline(always)]
    fn into_source(self) -> Source<'a> {
        Source {
            glyf: self.glyf,
            loca: self.loca,
            hmtx: self.hmtx,
            vmtx: self.vmtx.and_then(|f| f()),
            vertical: self.vertical,
            gvar: self.gvar,
        }
    }
}

/// Draws `glyph` at `coords` into `pen`, its left phantom point at x = 0,
/// resolving `vmtx` only for composites or varied glyphs and decoding small
/// simple unvaried glyphs on the stack without touching `scratch`.
/// O(min(w, limit)) for w work units.
pub(crate) fn outline_lazy<'a, V: FnOnce() -> Option<Metrics<'a>>>(
    source: LazySource<'a, V>,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<()> {
    if source.gvar.is_none()
        && let Ok(Some(data)) = glyf::glyph(source.glyf, &source.loca, glyph)
        && data.contours >= 0
        && data.body.len() <= MAX_SHIFTED
    {
        let mut budget = Budget::new(*work);
        if let Some(result) =
            try_outline_stack(&source.hmtx, glyph, &data, scratch, pen, &mut budget).transpose()
        {
            *work = budget.work;
            return result;
        }
    }
    let source = source.into_source();
    outline(&source, glyph, coords, scratch, pen, work)
}

/// Decodes a simple unvaried `glyf` glyph onto stack buffers directly into
/// `pen`'s uninitialised spare capacity. Returns `Ok(None)` without charging
/// `budget` when the glyph exceeds [`STACK_CONTOURS`] or [`STACK_POINTS`] or
/// is truncated before its instructions end. O(c + p) for c contours and p points.
#[inline(always)]
fn try_outline_stack(
    hmtx: &Metrics<'_>,
    glyph: u16,
    data: &glyf::Glyph,
    _scratch: &mut Scratch,
    pen: &mut Pen,
    budget: &mut Budget,
) -> Result<Option<()>> {
    let contours = data.contours as usize;
    if contours > STACK_CONTOURS {
        return Ok(None);
    }
    let body = data.body;
    if body.len() / 2 < contours {
        return Ok(None);
    }
    let mut ends = [0usize; STACK_CONTOURS];
    let mut count = 0usize;
    for (dst, end) in ends[..contours].iter_mut().zip(body.chunks_exact(2)) {
        let end = usize::from(u16::from_be_bytes([end[0], end[1]])) + 1;
        if end <= count || end > STACK_POINTS {
            return Ok(None);
        }
        *dst = end;
        count = end;
    }
    let Some(length) = body.get(2 * contours..2 * contours + 2) else {
        return Ok(None);
    };
    let instructions = usize::from(u16::from_be_bytes([length[0], length[1]]));
    let at = 2 * contours + 2 + instructions;
    if at > body.len() {
        return Ok(None);
    }
    budget.visit()?;
    budget.work.charge(contours as u64)?;
    budget.work.charge(count as u64)?;
    if contours == 0 {
        return Ok(Some(()));
    }
    let mut raw_flags = [MaybeUninit::<u8>::uninit(); STACK_POINTS + simd::GLYF_FLAGS];
    let flags_len = count + simd::GLYF_FLAGS;
    let flags_out = &mut raw_flags[..flags_len];
    let at = read_flags_slice(data.tail, at as u32, count, flags_out);
    // SAFETY: `read_flags_slice` initialised every byte of `0..flags_len`.
    let flags =
        unsafe { std::slice::from_raw_parts_mut(flags_out.as_mut_ptr().cast::<u8>(), flags_len) };
    let room_flags = count.next_multiple_of(simd::GLYF_FLAGS);
    let room_pts = count.next_multiple_of(simd::GLYF_POINTS);
    let left = i32::from(data.bounds[0]) - i32::from(hmtx.bearing(glyph));
    let mut raw_points = [MaybeUninit::<Point>::uninit(); STACK_POINTS + simd::GLYF_POINTS];
    let (end, largest) = simd::glyf_points(
        &flags[..room_flags],
        data.tail,
        at,
        -left,
        &mut raw_points[..room_pts],
    );
    if end as usize > body.len() {
        return Err(TRUNCATED);
    }
    // SAFETY: `0..room_pts` was initialised by `simd::glyf_points`, and `count <= room_pts`.
    let points =
        unsafe { std::slice::from_raw_parts_mut(raw_points.as_mut_ptr().cast::<Point>(), count) };
    let kept = pen
        .mapping
        .kept_limit()
        .is_some_and(|limit| largest as f32 <= limit);
    if kept {
        draw_slots_slice(pen, Keep, points, &mut flags[..count], &ends[..contours]);
    } else {
        let mapping = pen.mapping;
        draw_slots_slice(
            pen,
            &mapping,
            points,
            &mut flags[..count],
            &ends[..contours],
        );
    }
    Ok(Some(()))
}

/// [`outline_trace`] with lazy `vmtx` resolution. O(min(w, limit)) for w work units.
#[allow(clippy::too_many_arguments)]
pub(crate) fn outline_trace_lazy<'a, V: FnOnce() -> Option<Metrics<'a>>>(
    source: LazySource<'a, V>,
    glyph: u16,
    coords: &[i32],
    units_per_em: u16,
    scratch: &mut Scratch,
    trace: &mut Trace,
    work: &mut Work,
    number: bool,
) -> Result<()> {
    let mapping = super::Mapping::new(super::IDENTITY, units_per_em);
    if source.gvar.is_none()
        && let Ok(Some(data)) = glyf::glyph(source.glyf, &source.loca, glyph)
        && data.contours >= 0
        && data.body.len() <= MAX_SHIFTED
    {
        let mut budget = Budget::new(*work);
        let done = try_outline_trace_stack(
            &source.hmtx,
            glyph,
            &data,
            &mapping,
            trace,
            &mut budget,
            number,
        );
        if let Some(result) = done.transpose() {
            *work = budget.work;
            return result;
        }
    }
    let source = source.into_source();
    outline_trace(
        &source,
        glyph,
        coords,
        units_per_em,
        scratch,
        trace,
        work,
        number,
    )
}

/// Makes `trace` `glyph` at `coords` in font units, as [`outline`] draws it,
/// clamping out-of-limit coordinates via `Mapping` when needed. Simple
/// unvaried glyphs within [`STACK_POINTS`] and [`STACK_CONTOURS`] decode on
/// the stack without touching `scratch`.
/// O(min(w, limit)) for the w work units it would spend.
#[allow(clippy::too_many_arguments)]
pub(crate) fn outline_trace(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    units_per_em: u16,
    scratch: &mut Scratch,
    trace: &mut Trace,
    work: &mut Work,
    number: bool,
) -> Result<()> {
    let mapping = super::Mapping::new(super::IDENTITY, units_per_em);
    if source.gvar.is_none()
        && let Ok(Some(data)) = glyf::glyph(source.glyf, &source.loca, glyph)
        && data.contours >= 0
        && data.body.len() <= MAX_SHIFTED
    {
        let mut budget = Budget::new(*work);
        let done = try_outline_trace_stack(
            &source.hmtx,
            glyph,
            &data,
            &mapping,
            trace,
            &mut budget,
            number,
        );
        if let Some(result) = done.transpose() {
            *work = budget.work;
            return result;
        }
    }
    let mut budget = Budget::new(*work);
    let loaded = load(source, glyph, coords, scratch, &mut budget);
    *work = budget.work;
    let kept = match loaded? {
        Some(largest) => mapping
            .kept_limit()
            .is_some_and(|limit| largest as f32 <= limit),
        None => mapping.keeps(&scratch.points[..scratch.count()]),
    };
    if !kept {
        return trace_clamped(scratch, &mapping, trace, number);
    }
    let room = scratch.count() + 8;
    let Scratch {
        points,
        flags,
        ends,
        ..
    } = scratch;
    if points.len() < room {
        points.resize(room, [0.0; 2]);
    }
    if flags.len() < room {
        flags.resize(room, 0);
    }
    trace.quads_with(points, flags, ends, number);
    Ok(())
}

/// Fused zero-IR `5A-1a-Glyf` fast path for simple unvaried certified-clean
/// `glyf` glyphs rendered unfitted at an axis-aligned positive scale
/// (`[scale, 0, 0, -scale, phase_x, phase_y]`) within `32 × 32` pixels.
/// Writes tightly packed `u8` coverage (`stride = width`) into `out` with
/// `0 B` heap allocation and returns `Some(raster)` on hit, or `None` to
/// fall back to the full outline pipeline.
/// O(c + p + s + sum_i r_span_i + width × height).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_raster_simple_small(
    glyf_bytes: &[u8],
    loca: &Loca<'_>,
    hmtx: &Metrics<'_>,
    glyph: u16,
    units_per_em: u16,
    scale: f32,
    phase: [f32; 2],
    work: &mut Work,
    out: &mut [u8],
) -> Option<Raster> {
    const MAX_C: usize = 32;
    const MAX_P: usize = 256;
    const SEG_CAP: usize = 512;

    if !scale.is_finite() || scale <= 0.0 || !phase[0].is_finite() || !phase[1].is_finite() {
        return None;
    }
    let data = glyf::glyph(glyf_bytes, loca, glyph).ok()??;
    if data.contours <= 0 || data.body.len() > MAX_SHIFTED {
        return None;
    }
    let nc = data.contours as usize;
    if nc > MAX_C {
        return None;
    }
    let body = data.body;
    if body.len() / 2 < nc {
        return None;
    }
    let mut ends = [0usize; MAX_C];
    let mut n_pts = 0usize;
    for (dst, end) in ends[..nc].iter_mut().zip(body.chunks_exact(2)) {
        let end = usize::from(u16::from_be_bytes([end[0], end[1]])) + 1;
        if end <= n_pts || end > MAX_P {
            return None;
        }
        *dst = end;
        n_pts = end;
    }
    let length = body.get(2 * nc..2 * nc + 2)?;
    let instructions = usize::from(u16::from_be_bytes([length[0], length[1]]));
    let at = 2 * nc + 2 + instructions;
    if at > body.len() {
        return None;
    }
    let mut raw_flags = [MaybeUninit::<u8>::uninit(); MAX_P + simd::GLYF_FLAGS];
    let flags_len = n_pts + simd::GLYF_FLAGS;
    let flags_out = &mut raw_flags[..flags_len];
    let at = read_flags_slice(data.tail, at as u32, n_pts, flags_out);
    // SAFETY: `read_flags_slice` initialized all `flags_len` bytes.
    let flags = unsafe { std::slice::from_raw_parts(flags_out.as_ptr().cast::<u8>(), flags_len) };
    let room_flags = n_pts.next_multiple_of(simd::GLYF_FLAGS);
    let room_pts = n_pts.next_multiple_of(simd::GLYF_POINTS);
    let left = i32::from(data.bounds[0]) - i32::from(hmtx.bearing(glyph));
    let mut raw_points = [MaybeUninit::<Point>::uninit(); MAX_P + simd::GLYF_POINTS];
    let (end, largest) = simd::glyf_points(
        &flags[..room_flags],
        data.tail,
        at,
        -left,
        &mut raw_points[..room_pts],
    );
    if end as usize > body.len() {
        return None;
    }
    let limit = super::limit(units_per_em);
    if largest as f32 > limit {
        return None;
    }
    // SAFETY: `0..room_pts` was initialized by `simd::glyf_points`, and `n_pts <= room_pts`.
    let pts = unsafe { std::slice::from_raw_parts(raw_points.as_ptr().cast::<Point>(), n_pts) };

    // Compute exact quadratic extrema bounding box in font units (ignoring
    // off-curve control points that do not expand the curve's hull), then snap
    // through `Spot` so `Raster` matches `Form::make` bit-for-bit.
    // `simd::glyf_points` already outputs finite `i32 as f32` coordinates
    // bounded by `largest <= limit`.
    #[inline(always)]
    fn quad_ext(p0: f32, p1: f32, p2: f32, lo: &mut f32, hi: &mut f32) {
        *lo = lo.min(p0).min(p2);
        *hi = hi.max(p0).max(p2);
        if p1 < *lo || p1 > *hi {
            let denom = p0 - 2.0 * p1 + p2;
            if denom != 0.0 {
                let t = (p0 - p1) / denom;
                if t > 0.0 && t < 1.0 {
                    let mt = 1.0 - t;
                    let v = mt * mt * p0 + 2.0 * mt * t * p1 + t * t * p2;
                    *lo = lo.min(v);
                    *hi = hi.max(v);
                }
            }
        }
    }
    let [mut min_x, mut min_y, mut max_x, mut max_y] = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut b_start = 0usize;
    let mut has_bounds = false;
    for &c_end_excl in &ends[..nc] {
        let c_end = c_end_excl - 1;
        if c_end <= b_start {
            b_start = c_end_excl;
            continue;
        }
        let p_first = pts[b_start];
        let p_last = pts[c_end];
        let first_on = (flags[b_start] & ON_CURVE) != 0;
        let last_on = (flags[c_end] & ON_CURVE) != 0;
        let (start_pt, mut idx) = if first_on {
            (p_first, b_start + 1)
        } else if last_on {
            (p_last, b_start)
        } else {
            (
                [
                    0.5 * (p_first[0] + p_last[0]),
                    0.5 * (p_first[1] + p_last[1]),
                ],
                b_start,
            )
        };
        let mut pen = start_pt;
        let mut pending_off: Option<Point> = None;
        while idx <= c_end {
            let p = pts[idx];
            if (flags[idx] & ON_CURVE) != 0 {
                if let Some(off) = pending_off.take() {
                    quad_ext(pen[0], off[0], p[0], &mut min_x, &mut max_x);
                    quad_ext(pen[1], off[1], p[1], &mut min_y, &mut max_y);
                    has_bounds = true;
                } else if p != pen {
                    min_x = min_x.min(pen[0]).min(p[0]);
                    max_x = max_x.max(pen[0]).max(p[0]);
                    min_y = min_y.min(pen[1]).min(p[1]);
                    max_y = max_y.max(pen[1]).max(p[1]);
                    has_bounds = true;
                }
                pen = p;
            } else {
                if let Some(off) = pending_off {
                    let mid = [0.5 * (off[0] + p[0]), 0.5 * (off[1] + p[1])];
                    quad_ext(pen[0], off[0], mid[0], &mut min_x, &mut max_x);
                    quad_ext(pen[1], off[1], mid[1], &mut min_y, &mut max_y);
                    has_bounds = true;
                    pen = mid;
                }
                pending_off = Some(p);
            }
            idx += 1;
        }
        if let Some(off) = pending_off {
            quad_ext(pen[0], off[0], start_pt[0], &mut min_x, &mut max_x);
            quad_ext(pen[1], off[1], start_pt[1], &mut min_y, &mut max_y);
            has_bounds = true;
        } else if pen != start_pt {
            min_x = min_x.min(pen[0]).min(start_pt[0]);
            max_x = max_x.max(pen[0]).max(start_pt[0]);
            min_y = min_y.min(pen[1]).min(start_pt[1]);
            max_y = max_y.max(pen[1]).max(start_pt[1]);
            has_bounds = true;
        }
        b_start = c_end_excl;
    }
    if !has_bounds {
        return None;
    }
    let spot = crate::raster::edges::Spot::of(&[scale, 0.0, 0.0, -scale, phase[0], phase[1]]);
    let [bx0, by0, bx1, by1] = spot.pixels([min_x, -max_y, max_x, -min_y]);
    let width = bx1.saturating_sub(bx0).max(0) as usize;
    let height = by1.saturating_sub(by0).max(0) as usize;
    if width == 0
        || height == 0
        || width > zero_scatter::SMALL_SIDE
        || height > zero_scatter::SMALL_SIDE
        || out.len() < width * height
    {
        return None;
    }
    // Charge decoder work identically to `try_outline_trace_stack`.
    let charge = 1u64 + nc as u64 + n_pts as u64;
    if work.charge(charge).is_err() {
        return None;
    }
    let [ax, ay, _, _] = spot.bounds([0.0; 4]);
    let ox = (i64::from(ax) - (i64::from(bx0) << 10)) as f32 * (1.0 / 1024.0);
    let oy = (i64::from(ay) - (i64::from(by0) << 10)) as f32 * (1.0 / 1024.0);

    let mut px0 = [MaybeUninit::<f32>::uninit(); SEG_CAP];
    let mut py0 = [MaybeUninit::<f32>::uninit(); SEG_CAP];
    let mut px1 = [MaybeUninit::<f32>::uninit(); SEG_CAP];
    let mut py1 = [MaybeUninit::<f32>::uninit(); SEG_CAP];
    let mut n = 0usize;
    let mut overflow = false;

    // Corrected `tol = 0.012 px` (`N=1: |a|/4`, `N=2: |a|/12`, `N=3: |a|/36`,
    // `N>=4: |a|/(6*N*(N-1))`).
    const T1_SQ: f32 = 0.002304;
    const T2_SQ: f32 = 0.020736;
    const T3_SQ: f32 = 0.186624;
    const INV_6TOL: f32 = 13.8889;

    macro_rules! push_s {
        ($x0:expr, $y0:expr, $x1:expr, $y1:expr) => {{
            if n < SEG_CAP {
                px0[n].write($x0);
                py0[n].write($y0);
                px1[n].write($x1);
                py1[n].write($y1);
                n += 1;
            } else {
                overflow = true;
            }
        }};
    }
    macro_rules! emit_q {
        ($p0:expr, $p1:expr, $p2:expr) => {{
            let (p0, p1, p2) = ($p0, $p1, $p2);
            let ax = p0[0] - 2.0 * p1[0] + p2[0];
            let ay = p0[1] - 2.0 * p1[1] + p2[1];
            let d2 = ax * ax + ay * ay;
            if d2 <= T1_SQ {
                push_s!(p0[0], p0[1], p2[0], p2[1]);
            } else if d2 <= T2_SQ {
                let mx = (p0[0] + 4.0 * p1[0] + p2[0]) * (1.0 / 6.0);
                let my = (p0[1] + 4.0 * p1[1] + p2[1]) * (1.0 / 6.0);
                push_s!(p0[0], p0[1], mx, my);
                push_s!(mx, my, p2[0], p2[1]);
            } else if d2 <= T3_SQ {
                let q1x = (5.0 * p0[0] + 6.0 * p1[0] + p2[0]) * (1.0 / 12.0);
                let q1y = (5.0 * p0[1] + 6.0 * p1[1] + p2[1]) * (1.0 / 12.0);
                let q2x = (p0[0] + 6.0 * p1[0] + 5.0 * p2[0]) * (1.0 / 12.0);
                let q2y = (p0[1] + 6.0 * p1[1] + 5.0 * p2[1]) * (1.0 / 12.0);
                push_s!(p0[0], p0[1], q1x, q1y);
                push_s!(q1x, q1y, q2x, q2y);
                push_s!(q2x, q2y, p2[0], p2[1]);
            } else {
                let ns = (((d2.sqrt() * INV_6TOL + 0.25).sqrt() + 0.5).ceil() as i32).clamp(4, 64);
                let nf = ns as f32;
                let dt = 1.0 / nf;
                let sh = -1.0 / (6.0 * nf * (nf - 1.0));
                let bx = 2.0 * (p1[0] - p0[0]);
                let by = 2.0 * (p1[1] - p0[1]);
                let mut prev = p0;
                for i in 1..ns {
                    let t = i as f32 * dt;
                    let nx = (ax * t + bx) * t + p0[0] + ax * sh;
                    let ny = (ay * t + by) * t + p0[1] + ay * sh;
                    push_s!(prev[0], prev[1], nx, ny);
                    prev = [nx, ny];
                }
                push_s!(prev[0], prev[1], p2[0], p2[1]);
            }
        }};
    }

    let xform = |p: Point| -> Point { [p[0] * scale + ox, -p[1] * scale + oy] };
    let mut c_start = 0usize;
    for &c_end_excl in &ends[..nc] {
        let c_end = c_end_excl - 1;
        if c_end <= c_start {
            c_start = c_end_excl;
            continue;
        }
        let p_first = xform(pts[c_start]);
        let first_on = (flags[c_start] & ON_CURVE) != 0;
        let p_last = xform(pts[c_end]);
        let last_on = (flags[c_end] & ON_CURVE) != 0;
        let (start_pt, mut idx) = if first_on {
            (p_first, c_start + 1)
        } else if last_on {
            (p_last, c_start)
        } else {
            (
                [
                    0.5 * (p_first[0] + p_last[0]),
                    0.5 * (p_first[1] + p_last[1]),
                ],
                c_start,
            )
        };
        let mut pen = start_pt;
        let mut pending_off: Option<Point> = None;
        while idx <= c_end {
            let p = xform(pts[idx]);
            if (flags[idx] & ON_CURVE) != 0 {
                if let Some(off) = pending_off.take() {
                    emit_q!(pen, off, p);
                } else {
                    push_s!(pen[0], pen[1], p[0], p[1]);
                }
                pen = p;
            } else {
                if let Some(off) = pending_off {
                    let mid = [0.5 * (off[0] + p[0]), 0.5 * (off[1] + p[1])];
                    emit_q!(pen, off, mid);
                    pen = mid;
                }
                pending_off = Some(p);
            }
            idx += 1;
        }
        if let Some(off) = pending_off {
            emit_q!(pen, off, start_pt);
        } else {
            push_s!(pen[0], pen[1], start_pt[0], start_pt[1]);
        }
        c_start = c_end_excl;
    }

    if overflow {
        return None;
    }
    // SAFETY: indices `0..n` were initialized above; `1 <= width, height <= 32`;
    // `out.len() >= width * height`.
    unsafe {
        zero_scatter::draw_small_soa(
            Kernel::chosen(),
            px0.as_ptr().cast(),
            py0.as_ptr().cast(),
            px1.as_ptr().cast(),
            py1.as_ptr().cast(),
            n,
            width,
            height,
            false,
            out,
            width,
        );
    }
    Some(Raster {
        x: bx0,
        y: by0,
        width: width as u32,
        height: height as u32,
    })
}

/// Decodes a simple unvaried `glyf` glyph onto stack buffers directly into
/// `trace`. Returns `Ok(None)` without charging `budget` when the glyph
/// exceeds [`STACK_CONTOURS`] or [`STACK_POINTS`] or is truncated before its
/// instructions end. O(c + p) for c contours and p points.
#[inline(always)]
fn try_outline_trace_stack(
    hmtx: &Metrics<'_>,
    glyph: u16,
    data: &glyf::Glyph,
    mapping: &Mapping,
    trace: &mut Trace,
    budget: &mut Budget,
    number: bool,
) -> Result<Option<()>> {
    let contours = data.contours as usize;
    if contours > STACK_CONTOURS {
        return Ok(None);
    }
    let body = data.body;
    if body.len() / 2 < contours {
        return Ok(None);
    }
    let mut ends = [0usize; STACK_CONTOURS];
    let mut count = 0usize;
    for (dst, end) in ends[..contours].iter_mut().zip(body.chunks_exact(2)) {
        let end = usize::from(u16::from_be_bytes([end[0], end[1]])) + 1;
        if end <= count || end > STACK_POINTS {
            return Ok(None);
        }
        *dst = end;
        count = end;
    }
    let Some(length) = body.get(2 * contours..2 * contours + 2) else {
        return Ok(None);
    };
    let instructions = usize::from(u16::from_be_bytes([length[0], length[1]]));
    let at = 2 * contours + 2 + instructions;
    if at > body.len() {
        return Ok(None);
    }
    budget.visit()?;
    budget.work.charge(contours as u64)?;
    budget.work.charge(count as u64)?;
    if contours == 0 {
        trace.begin();
        return Ok(Some(()));
    }
    let mut raw_flags = [MaybeUninit::<u8>::uninit(); STACK_POINTS + simd::GLYF_FLAGS];
    let flags_len = count + simd::GLYF_FLAGS;
    let flags = {
        // SAFETY: `read_flags_slice` writes every byte of `0..count + GLYF_FLAGS`.
        let out = &mut raw_flags[..flags_len];
        let at = read_flags_slice(data.tail, at as u32, count, out);
        // SAFETY: initialized above.
        (
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), flags_len) },
            at,
        )
    };
    let (flags, at) = flags;
    let room_flags = count.next_multiple_of(simd::GLYF_FLAGS);
    let room_pts = count.next_multiple_of(simd::GLYF_POINTS);
    let trace_room = count + 8;
    let left = i32::from(data.bounds[0]) - i32::from(hmtx.bearing(glyph));
    let mut raw_points = [MaybeUninit::<Point>::uninit(); STACK_POINTS + simd::GLYF_POINTS];
    let (end, largest) = simd::glyf_points(
        &flags[..room_flags],
        data.tail,
        at,
        -left,
        &mut raw_points[..room_pts],
    );
    if end as usize > body.len() {
        return Err(TRUNCATED);
    }
    raw_points[room_pts..trace_room].fill(MaybeUninit::new([0.0; 2]));
    // SAFETY: `0..room_pts` was fully initialised by `simd::glyf_points` and
    // `room_pts..trace_room` was filled with `[0.0; 2]` above.
    let points = unsafe {
        std::slice::from_raw_parts_mut(raw_points.as_mut_ptr().cast::<Point>(), trace_room)
    };
    let kept = mapping
        .kept_limit()
        .is_some_and(|limit| largest as f32 <= limit);
    if !kept {
        trace_clamped_slice(
            &mut points[..count],
            &mut flags[..count],
            &ends[..contours],
            mapping,
            trace,
            number,
        );
        return Ok(Some(()));
    }
    trace.quads_with(points, &mut flags[..trace_room], &ends[..contours], number);
    Ok(Some(()))
}

/// Emits `scratch`'s contours into `trace` through `mapping`'s clamping rules,
/// matching [`outline`] when coordinates exceed `±limit` or contain `-0.0`/`NaN`.
/// O(p + n²) when numbering, else O(p), for p points and n contours, up to 64 of them.
#[cold]
#[inline(never)]
fn trace_clamped(
    scratch: &mut Scratch,
    mapping: &Mapping,
    trace: &mut Trace,
    number: bool,
) -> Result<()> {
    let count = scratch.count();
    trace_clamped_slice(
        &mut scratch.points[..count],
        &mut scratch.flags[..count],
        &scratch.ends,
        mapping,
        trace,
        number,
    );
    Ok(())
}

/// Emits `(points, flags, ends)` into `trace` through `mapping`'s clamping rules.
/// O(p + n²) when numbering, else O(p), for p points and n contours, up to 64 of them.
#[cold]
#[inline(never)]
fn trace_clamped_slice(
    points: &mut [Point],
    flags: &mut [u8],
    ends: &[usize],
    mapping: &Mapping,
    trace: &mut Trace,
    number: bool,
) {
    struct Clamped<'a, S: Sink> {
        sink: &'a mut S,
        mapping: &'a Mapping,
    }
    impl<S: Sink> Sink for Clamped<'_, S> {
        #[inline(always)]
        fn move_to(&mut self, x: f32, y: f32) {
            let [x, y] = self.mapping.map([x, y]);
            self.sink.move_to(x, y);
        }
        #[inline(always)]
        fn line_to(&mut self, x: f32, y: f32) {
            let [x, y] = self.mapping.map([x, y]);
            self.sink.line_to(x, y);
        }
        #[inline(always)]
        fn quad_to(&mut self, cx: f32, cy: f32, px: f32, py: f32) {
            let [cx, cy] = self.mapping.map([cx, cy]);
            let [px, py] = self.mapping.map([px, py]);
            self.sink.quad_to(cx, cy, px, py);
        }
        #[inline(always)]
        fn cubic_to(&mut self, _c0x: f32, _c0y: f32, _c1x: f32, _c1y: f32, _px: f32, _py: f32) {
            unreachable!("glyf outlines emit only lines and quadratic curves");
        }
        #[inline(always)]
        fn close(&mut self) {
            self.sink.close();
        }
    }
    let mut pen = trace.pen();
    let mut clamped = Clamped {
        sink: &mut pen,
        mapping,
    };
    let mut start = 0;
    for &end in ends {
        let contour_pts = &mut points[start..end];
        let contour_flags = &mut flags[start..end];
        if contour_flags[0] & ON_CURVE == 0 {
            start_on_curve(contour_pts, contour_flags);
        }
        draw_contour(contour_pts, contour_flags, &mut clamped);
        start = end;
    }
    if number {
        pen.finish();
    } else {
        pen.finish_unnumbered();
    }
}

/// Loads `glyph` at `coords` into `scratch`'s points, flags, and
/// contour ends, moved so that its left phantom point lies at x = 0. For a
/// simple glyph without variations and of at most [`MAX_SHIFTED`] bytes,
/// whose coordinates are whole font units, returns the largest magnitude
/// among them. O(min(w, limit)) for w work units.
#[inline(always)]
fn load(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<Option<u32>> {
    scratch.ends.clear();
    if source.gvar.is_none()
        && let Ok(Some(data)) = glyf::glyph(source.glyf, &source.loca, glyph)
        && data.contours >= 0
        && data.body.len() <= MAX_SHIFTED
    {
        budget.visit()?;
        // Each point moves before mapping, so implied points lie midway
        // between the moved points.
        let left = i32::from(data.bounds[0]) - i32::from(source.hmtx.bearing(glyph));
        return read_simple(&data, 0, -left, scratch, budget).map(Some);
    }
    load_complex(source, glyph, coords, scratch, budget)?;
    Ok(None)
}

/// [`load`] for any other glyph. O(min(w, limit)) for w outline work units.
#[inline(never)]
fn load_complex(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<()> {
    scratch.components.clear();
    scratch.own.clear();
    scratch.path.clear();
    let phantoms = load_glyph(source, glyph, coords, 0, scratch, budget)?;
    let (shift, count) = (-phantoms[0][0], scratch.count());
    if shift != 0.0 {
        for point in &mut scratch.points[..count] {
            point[0] += shift;
        }
    }
    Ok(())
}

/// The phantom points of `glyph` at `coords`, whose first two give its
/// horizontal advance and the last two its vertical one, read without its
/// outline: those of the glyph that its last `USE_MY_METRICS` component
/// leads to, component by component, moved by that glyph's deltas for them
/// alone. They are the outline's own, and as in HarfBuzz a glyph whose
/// outline is malformed elsewhere has them too, but not one with a
/// malformed tuple on the way. One outside `glyf` has them at 0, one too short
/// for its header counts as empty, and a component record cut short ends
/// its list. The work joins `work`'s, and the read fails once that passes
/// its limit. O(min(c + g, limit)) for the c component records and glyphs
/// on the way and g units of their `gvar` work.
pub fn phantoms(
    source: &Source,
    mut glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    work: &mut Work,
) -> Result<[Point; 4]> {
    let path = &mut scratch.path;
    path.clear();
    loop {
        work.charge(1)?;
        let range = source.loca.range(glyph).ok();
        if range.is_none_or(|range| source.glyf.get(range).is_none()) {
            return Ok([[0.0; 2]; 4]);
        }
        let data = glyf::glyph(source.glyf, &source.loca, glyph).unwrap_or(None);
        let (count, metrics) = match data {
            None => (0, None),
            Some(data) if data.contours >= 0 => (point_count(&data)?, None),
            Some(data) => {
                if path.len() == MAX_DEPTH as usize {
                    return Err(Error::Limit("composite depth"));
                }
                path.push(glyph);
                metrics_component(&data, path, work)?
            }
        };
        let [x_min, _, _, y_max] = data.map_or([0; 4], |data| data.bounds).map(f32::from);
        let mut phantoms = default_phantoms(source, glyph, x_min, y_max);
        if let Some(gvar) = &source.gvar {
            variation::move_phantoms(gvar, glyph, coords, count + 4, &mut phantoms, work)?;
        }
        let Some(component) = metrics else {
            return Ok(phantoms);
        };
        glyph = component;
    }
}

/// The points of the simple glyph `data`, from its last contour's end;
/// fails where the ends or the instructions' length are cut short, or fewer
/// points than contours end there, as in HarfBuzz. O(1).
fn point_count(data: &glyf::Glyph) -> Result<usize> {
    let contours = data.contours as usize;
    let Some(last) = contours.checked_sub(1) else {
        return Ok(0);
    };
    let ends = data.body.get(..2 * contours + 2).ok_or(TRUNCATED)?;
    let count = usize::from(u16_at(ends, 2 * last)?) + 1;
    if count < contours {
        return Err(Error::Malformed("contour ends out of order"));
    }
    Ok(count)
}

/// The number of component records in the composite `data`, and the glyph
/// of the last with `USE_MY_METRICS` that is not on `path`. O(c × d) for c
/// records and the d ≤ [`MAX_DEPTH`] glyphs on the path.
fn metrics_component(
    data: &glyf::Glyph,
    path: &[u16],
    work: &mut Work,
) -> Result<(usize, Option<u16>)> {
    let mut reader = Reader::new(data.body);
    let (mut count, mut metrics) = (0, None);
    loop {
        work.charge(RECORD)?;
        let Ok(Component { flags, glyph, .. }) = Component::read(&mut reader) else {
            return Ok((count, metrics));
        };
        count += 1;
        if flags & USE_MY_METRICS != 0 && !path.contains(&glyph) {
            metrics = Some(glyph);
        }
        if flags & MORE_COMPONENTS == 0 {
            return Ok((count, metrics));
        }
    }
}

/// The most bytes of a glyph that [`needs_bytecode`] is given: over a hundred
/// component records, so that no font makes it slow.
pub(crate) const ASKED_BYTES: usize = 1024;

/// Whether only their bytecode puts the components of a face's composites in
/// place, as in some Chinese fonts of the 1990s, whose glyphs are strokes
/// shared among thousands of characters. The font itself tells: an ordinary
/// composite's box holds its components' boxes, but in such a font nearly every
/// box is as large as the em, whatever the glyph holds, so that a component lies
/// outside its composite's, by over a 16th of the em, where its record has it.
/// Most of the composites with bytecode among `glyphs` decide, so that a faulty
/// one among them does not. `data` gives a glyph's data, at most its first
/// [`ASKED_BYTES`]. O(g + c) for g glyphs of c component records.
pub(crate) fn needs_bytecode<D: AsRef<[u8]>, E>(
    units_per_em: u16,
    glyphs: impl Iterator<Item = u16>,
    mut data: impl FnMut(u16) -> std::result::Result<Option<D>, E>,
) -> std::result::Result<bool, E> {
    let far = i32::from(units_per_em) / 16;
    let mut votes = 0;
    for glyph in glyphs {
        let Some(record) = data(glyph)? else {
            continue;
        };
        let mut reader = Reader::new(record.as_ref());
        let Ok((..0, [x_min, y_min, x_max, y_max])) = header(&mut reader) else {
            continue;
        };
        let mut outside = false;
        while let Ok(component) = Component::read(&mut reader) {
            if component.flags & ARGS_ARE_XY_VALUES != 0
                && component.matrix == [1.0, 0.0, 0.0, 1.0]
                && let Some(part) = data(component.glyph)?
                && let Ok((_, part)) = header(&mut Reader::new(part.as_ref()))
            {
                let [x, y] = component.args;
                outside |= part[0] + x < x_min - far
                    || part[1] + y < y_min - far
                    || part[2] + x > x_max + far
                    || part[3] + y > y_max + far;
            }
            if component.flags & MORE_COMPONENTS == 0 {
                if component.flags & WE_HAVE_INSTRUCTIONS != 0 {
                    votes += if outside { 1 } else { -1 };
                }
                break;
            }
        }
    }
    Ok(votes > 0)
}

/// [`needs_bytecode`] by every glyph of a face, whose data lies in `glyf`
/// where `loca` has it. O(as for [`needs_bytecode`]).
pub(crate) fn face_needs_bytecode(units_per_em: u16, glyf: &[u8], loca: &Loca, count: u16) -> bool {
    let data = |glyph| {
        let data = loca.range(glyph).ok().and_then(|range| glyf.get(range));
        Ok::<_, Infallible>(data.map(|data| &data[..data.len().min(ASKED_BYTES)]))
    };
    let Ok(needs) = needs_bytecode(units_per_em, 0..count, data);
    needs
}

/// The contours in a glyph's header, negative for a composite, and its box:
/// x min, y min, x max, y max. O(1).
fn header(reader: &mut Reader) -> Result<(i16, [i32; 4])> {
    let contours = reader.i16()?;
    let mut side = || reader.i16().map(i32::from);
    Ok((contours, [side()?, side()?, side()?, side()?]))
}

/// The default phantom points of `glyph`, whose x min is `x_min` and y max
/// `y_max`. O(1).
pub(crate) fn default_phantoms(source: &Source, glyph: u16, x_min: f32, y_max: f32) -> [Point; 4] {
    let advance = f32::from(source.hmtx.advance(glyph));
    let left = x_min - f32::from(source.hmtx.bearing(glyph));
    let (top, height) = match source.vmtx {
        Some(vmtx) => (
            y_max + f32::from(vmtx.bearing(glyph)),
            f32::from(vmtx.advance(glyph)),
        ),
        None => {
            let (ascender, descender) = source.vertical;
            (
                f32::from(ascender),
                f32::from(ascender) - f32::from(descender),
            )
        }
    };
    [
        [left, 0.0],
        [left + advance, 0.0],
        [0.0, top],
        [0.0, top - height],
    ]
}

/// Adds `glyph`'s `gvar` deltas to `points`, its own points with its
/// phantom points, whose contours end at `ends`, counting their work into
/// `budget`. O(as for [`variation::gvar`]) within the limit.
fn vary(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    points: &mut [Point],
    ends: &[usize],
    deltas: &mut Deltas,
    budget: &mut Budget,
) -> Result<()> {
    let Some(gvar) = &source.gvar else {
        return Ok(());
    };
    variation::gvar(gvar, glyph, coords, points, ends, deltas, &mut budget.work)
}

/// Appends `glyph`'s points, `depth` composites deep, to `scratch`, and
/// returns its phantom points. O(min(w, limit)) for the w work units of
/// its tree: its visits, records, and points read, the d × p points moved
/// for p points and d levels at most, and its `gvar` work.
fn load_glyph(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    depth: u32,
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<[Point; 4]> {
    budget.visit()?;
    let data = glyf::glyph(source.glyf, &source.loca, glyph)?;
    let components = scratch.components.len();
    if let Some(data) = &data {
        if data.contours >= 0 {
            return simple(source, glyph, coords, data, scratch, budget);
        }
        if depth >= MAX_DEPTH {
            return Err(Error::Limit("composite depth"));
        }
        Component::list(data, &mut scratch.components, &mut budget.work)?;
    }
    // The deltas move a composite's own points, or an empty glyph's phantom
    // points alone.
    let [x_min, _, _, y_max] = data.map_or([0; 4], |data| data.bounds).map(f32::from);
    let own = scratch.own.len();
    let offsets = scratch.components[components..].iter();
    scratch.own.extend(offsets.map(Component::offset));
    let phantoms = default_phantoms(source, glyph, x_min, y_max);
    scratch.own.extend(phantoms);
    vary(
        source,
        glyph,
        coords,
        &mut scratch.own[own..],
        &[],
        &mut scratch.deltas,
        budget,
    )?;
    let mut phantoms = phantom_points(&scratch.own);
    let base = scratch.count();
    scratch.path.push(glyph);
    for place in 0..scratch.components.len() - components {
        let component = scratch.components[components + place];
        if scratch.path.contains(&component.glyph) {
            continue;
        }
        let start = scratch.count();
        let own_phantoms = load_glyph(source, component.glyph, coords, depth + 1, scratch, budget)?;
        if component.gives_metrics() {
            phantoms = own_phantoms;
        }
        let count = scratch.count();
        component.place(
            &mut scratch.points[base..count],
            start - base,
            scratch.own[own + place],
            phantoms,
            own_phantoms,
            &mut budget.work,
        )?;
        if count > MAX_POINTS {
            return Err(Error::Limit("points of a glyph"));
        }
    }
    scratch.path.pop();
    scratch.components.truncate(components);
    scratch.own.truncate(own);
    Ok(phantoms)
}

/// The last four points of `own`: its phantom points.
fn phantom_points(own: &[Point]) -> [Point; 4] {
    let n = own.len();
    [own[n - 4], own[n - 3], own[n - 2], own[n - 1]]
}

/// Decodes the simple glyph `glyph`, applies its deltas, appends its
/// points and contour ends to `scratch`, its flags at its points'
/// indices, and returns its phantom points. O(c + p + g) for c contours,
/// p points, and g units of `gvar` work, within the limit.
fn simple(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    data: &glyf::Glyph,
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<[Point; 4]> {
    let (base, first) = (scratch.count(), scratch.ends.len());
    read_simple(data, base, 0, scratch, budget)?;
    let [x_min, _, _, y_max] = data.bounds.map(f32::from);
    let mut phantoms = default_phantoms(source, glyph, x_min, y_max);
    if source.gvar.is_some() {
        // The phantom points follow the glyph's own.
        let end = scratch.count() + 4;
        if scratch.points.len() < end {
            scratch.points.resize(end, [0.0; 2]);
        }
        let points = &mut scratch.points[base..end];
        points[end - base - 4..].copy_from_slice(&phantoms);
        let own_ends = scratch.ends[first..].iter().map(|&end| end - base);
        scratch.own_ends.clear();
        scratch.own_ends.extend(own_ends);
        vary(
            source,
            glyph,
            coords,
            points,
            &scratch.own_ends,
            &mut scratch.deltas,
            budget,
        )?;
        phantoms = phantom_points(points);
    }
    Ok(phantoms)
}

/// Decodes the simple glyph `data` into `scratch`: its points, whose x sums
/// start at `start`, and their flags from index `base`, writing over what
/// lies past it and up to seven points past the last, and its contours'
/// ends, counted from index 0, after those there. Returns the largest
/// magnitude among its coordinates. O(c + p) for c contours and p points.
#[inline(always)]
fn read_simple(
    data: &glyf::Glyph,
    base: usize,
    start: i32,
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<u32> {
    let contours = data.contours as usize;
    budget.work.charge(contours as u64)?;
    let body = data.body;
    // Each end lies past the last, the first past 0.
    let mut total = base;
    for end in body.chunks_exact(2).take(contours) {
        let end = base + usize::from(u16::from_be_bytes([end[0], end[1]])) + 1;
        if end <= total {
            return Err(Error::Malformed("contour ends out of order"));
        }
        scratch.ends.push(end);
        total = end;
    }
    if body.len() / 2 < contours {
        return Err(TRUNCATED);
    }
    if total > MAX_POINTS {
        return Err(Error::Limit("points of a glyph"));
    }
    let count = total - base;
    budget.work.charge(count as u64)?;
    let length = body.get(2 * contours..2 * contours + 2).ok_or(TRUNCATED)?;
    let instructions = usize::from(u16::from_be_bytes([length[0], length[1]]));
    let at = 2 * contours + 2 + instructions;
    if at > body.len() {
        return Err(TRUNCATED);
    }
    // The flags, the x stream, and the y stream follow one another, and
    // are found to end past the glyph's data once they are read.
    let at = read_flags(data.tail, at as u32, base, count, &mut scratch.flags);
    let flags = &scratch.flags[base..base + count.next_multiple_of(simd::GLYF_FLAGS)];
    let room = base + count.next_multiple_of(simd::GLYF_POINTS);
    if scratch.points.len() < room {
        scratch.points.resize(room, [0.0, 0.0]);
    }
    let points = &mut scratch.points[base..room];
    // SAFETY: `MaybeUninit<Point>` is `#[repr(transparent)]` over `Point`, and
    // `simd::glyf_points` fully initialises every element before returning.
    let points_uninit = unsafe {
        std::slice::from_raw_parts_mut(
            points.as_mut_ptr().cast::<MaybeUninit<Point>>(),
            points.len(),
        )
    };
    let (end, largest) = simd::glyf_points(flags, data.tail, at, start, points_uninit);
    if end as usize > body.len() {
        return Err(TRUNCATED);
    }
    Ok(largest)
}

/// Writes the `count` flags of the flag stream at `at` in `bytes` into
/// `flags` from `base`, each flag with its repeats, and after them
/// [`SAME`] up to a multiple of [`simd::GLYF_FLAGS`], `flags` grown to hold
/// them. Returns where the stream ends; past the end of `bytes` it reads
/// zeros. O(f) for f flags.
#[inline(always)]
fn read_flags(bytes: &[u8], at: u32, base: usize, count: usize, flags: &mut Vec<u8>) -> u32 {
    // The room past the flags also takes the eight-byte stores that pass
    // them; bytes an earlier load left are written over.
    let room = base + count + simd::GLYF_FLAGS;
    if flags.len() < room {
        flags.resize(room, SAME);
    }
    let out = &mut flags[base..room];
    // SAFETY: `out` is already initialized.
    let out = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), out.len())
    };
    read_flags_slice(bytes, at, count, out)
}

/// Writes the `count` flags of the flag stream at `at` in `bytes` into
/// `flags[..count]` and fills `flags[count..count + simd::GLYF_FLAGS]` with
/// [`SAME`]. Returns where the flag stream ends; past the end of `bytes` it
/// reads zeros. Requires `flags.len() >= count + simd::GLYF_FLAGS`.
/// O(f) for f flags.
#[inline(always)]
fn read_flags_slice(bytes: &[u8], mut at: u32, count: usize, flags: &mut [MaybeUninit<u8>]) -> u32 {
    assert!(flags.len() >= count + simd::GLYF_FLAGS);
    let (count, mut filled) = (count as u32, 0);
    while filled < count {
        // Eight flags at once, kept up to the first that repeats: the
        // bytes copied past it are written again after it.
        let word = read_word(bytes, at);
        write_word_uninit(flags, filled, word);
        let literal = (word & REPEATS).trailing_zeros() / 8;
        at += literal;
        filled += literal;
        // The repeating flag and its count, where the word holds both.
        if literal < 7 && filled < count {
            let run = word >> (8 * literal);
            at += 2;
            let end = filled + 1 + (run >> 8 & 0xff) as u32;
            while filled < end.min(count) {
                write_word_uninit(flags, filled, (run & 0xff) * LANES);
                filled += 8;
            }
            filled = end.min(count);
        }
    }
    let count_usize = count as usize;
    flags[count_usize..count_usize + simd::GLYF_FLAGS].fill(MaybeUninit::new(SAME));
    // Literal flags past the last are not the glyph's.
    at - (filled - count)
}

/// The eight bytes of `bytes` at `at`, those past its end 0. O(1).
#[inline(always)]
fn read_word(bytes: &[u8], at: u32) -> u64 {
    match bytes.get(at as usize..at as usize + 8) {
        Some(word) => u64::from_le_bytes(word.try_into().expect("eight bytes")),
        None => u64::from_le_bytes(padded(bytes, at as usize)),
    }
}

/// Writes the eight bytes of `word` into `flags` at `at`, if it holds
/// them. O(1).
#[inline(always)]
fn write_word_uninit(flags: &mut [MaybeUninit<u8>], at: u32, word: u64) {
    if at as usize + 8 <= flags.len() {
        // SAFETY: bounds checked above; unaligned 8-byte write initializes `at..at+8`.
        unsafe {
            flags
                .as_mut_ptr()
                .add(at as usize)
                .cast::<u64>()
                .write_unaligned(word.to_le());
        }
    }
}

/// Point mapper for [`SlotSink`]: [`Keep`] (zero-sized) leaves coordinates as
/// they are under the identity mapping, while `&Mapping` clamps and transforms.
trait SlotMap: Copy {
    fn map(self, p: Point) -> Point;
    fn implied_mid(self, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32);
}

#[derive(Clone, Copy)]
struct Keep;

impl SlotMap for Keep {
    #[inline(always)]
    fn map(self, p: Point) -> Point {
        p
    }

    #[inline(always)]
    fn implied_mid(self, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
        ((ax + bx) * 0.5 + 0.0, (ay + by) * 0.5 + 0.0)
    }
}

impl SlotMap for &Mapping {
    #[inline(always)]
    fn map(self, p: Point) -> Point {
        Mapping::map(self, p)
    }

    #[inline(always)]
    fn implied_mid(self, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
        ((ax + bx) * 0.5, (ay + by) * 0.5)
    }
}

/// [`Sink`] writing `glyf` commands directly into uninitialised reserved
/// [`Pen`] spare slots using a raw advancing pointer (avoiding both a
/// `Command::Close` pre-fill and per-command bounds/multiply overhead).
/// Each command is written with zero points, then its coordinates one by one:
/// assigning it whole costs 11 % more instructions a load on x86-64.
///
/// Safety invariant: callers reserve `count + 2 * ends.len()` slots via
/// [`Pen::spare`], and [`draw_contour`] emits at most `points.len() + 2`
/// commands per non-empty contour (`1` move + `<= points.len()` segments +
/// `1` close).
struct SlotSink<M: SlotMap> {
    cur: *mut MaybeUninit<Command>,
    end: *mut MaybeUninit<Command>,
    map: M,
}

impl<M: SlotMap> SlotSink<M> {
    #[inline(always)]
    fn new(slots: &mut [MaybeUninit<Command>], map: M) -> Self {
        let cur = slots.as_mut_ptr();
        // SAFETY: `slots.len()` elements from `cur` is one-past-the-end.
        let end = unsafe { cur.add(slots.len()) };
        Self { cur, end, map }
    }

    /// Number of initialised commands written from `start`. O(1).
    #[inline(always)]
    fn written_since(&self, start: *mut MaybeUninit<Command>) -> usize {
        // SAFETY: `self.cur` starts at `start` and only advances within reserved slots.
        unsafe { self.cur.offset_from(start) as usize }
    }
}

impl<M: SlotMap> Sink for SlotSink<M> {
    #[inline(always)]
    fn implied_mid(&self, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
        self.map.implied_mid(ax, ay, bx, by)
    }

    #[inline(always)]
    fn move_to(&mut self, x: f32, y: f32) {
        let [x, y] = self.map.map([x, y]);
        debug_assert!(self.cur < self.end);
        // SAFETY: caller reserved `count + 2 * ends.len()`; see `SlotSink`.
        unsafe {
            let slot = (*self.cur).write(Command::Move([0.0; 2]));
            if let Command::Move(to) = slot {
                to[0] = x;
                to[1] = y;
            }
            self.cur = self.cur.add(1);
        }
    }

    #[inline(always)]
    fn line_to(&mut self, x: f32, y: f32) {
        let [x, y] = self.map.map([x, y]);
        debug_assert!(self.cur < self.end);
        // SAFETY: caller reserved `count + 2 * ends.len()`; see `SlotSink`.
        unsafe {
            let slot = (*self.cur).write(Command::Line([0.0; 2]));
            if let Command::Line(to) = slot {
                to[0] = x;
                to[1] = y;
            }
            self.cur = self.cur.add(1);
        }
    }

    #[inline(always)]
    fn quad_to(&mut self, cx: f32, cy: f32, px: f32, py: f32) {
        let [cx, cy] = self.map.map([cx, cy]);
        let [px, py] = self.map.map([px, py]);
        debug_assert!(self.cur < self.end);
        // SAFETY: caller reserved `count + 2 * ends.len()`; see `SlotSink`.
        unsafe {
            let slot = (*self.cur).write(Command::Quad([0.0; 2], [0.0; 2]));
            if let Command::Quad(to_c, to) = slot {
                to_c[0] = cx;
                to_c[1] = cy;
                to[0] = px;
                to[1] = py;
            }
            self.cur = self.cur.add(1);
        }
    }

    #[inline(always)]
    fn cubic_to(&mut self, _c0x: f32, _c0y: f32, _c1x: f32, _c1y: f32, _px: f32, _py: f32) {
        unreachable!("glyf outlines emit only lines and quadratic curves");
    }

    #[inline(always)]
    fn close(&mut self) {
        debug_assert!(self.cur < self.end);
        // SAFETY: caller reserved `count + 2 * ends.len()`; see `SlotSink`.
        unsafe {
            (*self.cur).write(Command::Close);
            self.cur = self.cur.add(1);
        }
    }
}

/// Draws `scratch`'s contours into `pen`, mapped by `map`. O(p) for p
/// points.
#[inline(never)]
fn draw_slots<M: SlotMap>(pen: &mut Pen, map: M, scratch: &mut Scratch) {
    let Some(&count) = scratch.ends.last() else {
        return;
    };
    draw_slots_slice(
        pen,
        map,
        &mut scratch.points[..count],
        &mut scratch.flags[..count],
        &scratch.ends,
    );
}

/// Draws the contours described by `(points, flags, ends)` directly into
/// `pen`'s uninitialised spare slots, mapped by `map`. O(p) for p points.
#[inline(always)]
fn draw_slots_slice<M: SlotMap>(
    pen: &mut Pen,
    map: M,
    points: &mut [Point],
    flags: &mut [u8],
    ends: &[usize],
) {
    // A contour draws a move, at most a command per point, and a close.
    let count = ends.last().copied().unwrap_or(0);
    let slots = pen.spare(count + 2 * ends.len());
    let start = slots.as_mut_ptr();
    let mut sink = SlotSink::new(slots, map);
    let mut begin = 0;
    for &end in ends {
        let contour_pts = &mut points[begin..end];
        let contour_flags = &mut flags[begin..end];
        begin = end;
        if contour_flags[0] & ON_CURVE == 0 {
            start_on_curve(contour_pts, contour_flags);
        }
        draw_contour(contour_pts, contour_flags, &mut sink);
    }
    let written = sink.written_since(start);
    // SAFETY: `SlotSink` only advances `cur` immediately after initialising
    // each slot, and nothing else touched `pen.out` before `finish_slots`.
    unsafe {
        pen.finish_slots(written);
    }
}

/// Draws the contours of `scratch`'s points into `sink`. O(p) for p points.
#[inline(always)]
fn draw_contours<S: Sink>(scratch: &mut Scratch, sink: &mut S) {
    let mut begin = 0;
    for &end in &scratch.ends {
        let points = &mut scratch.points[begin..end];
        let flags = &mut scratch.flags[begin..end];
        begin = end;
        if flags[0] & ON_CURVE == 0 {
            start_on_curve(points, flags);
        }
        draw_contour(points, flags, sink);
    }
}

/// Turns a contour to start at its first point on the curve, if it has
/// one. O(p) for p points.
#[cold]
#[inline(never)]
fn start_on_curve(points: &mut [Point], flags: &mut [u8]) {
    if let Some(first) = flags.iter().position(|flag| flag & ON_CURVE != 0) {
        points.rotate_left(first);
        flags.rotate_left(first);
    }
}

/// Draws the contour of `points`, at least one, each with its flag, into
/// `sink`: quadratic curves through each off-curve point, with an on-curve
/// point implied midway between two off-curve points. Its first point is on
/// the curve, or none is, and it starts at the midpoint of its last and
/// first points. O(p).
#[inline(always)]
fn draw_contour<S: Sink>(points: &[Point], flags: &[u8], sink: &mut S) {
    let (start, mut next) = if flags[0] & ON_CURVE != 0 {
        (points[0], 1)
    } else {
        let ([ax, ay], [bx, by]) = (points[points.len() - 1], points[0]);
        let (x, y) = sink.implied_mid(ax, ay, bx, by);
        ([x, y], 0)
    };
    sink.move_to(start[0], start[1]);
    'contour: loop {
        // No control point pending: lines until an off-curve point.
        let mut c = loop {
            if next >= points.len() {
                sink.line_to(start[0], start[1]);
                break 'contour;
            }
            let (p, flag) = (points[next], flags[next]);
            next += 1;
            if flag & ON_CURVE == 0 {
                break p;
            }
            sink.line_to(p[0], p[1]);
        };
        // One pending: curves until an on-curve point.
        loop {
            if next >= points.len() {
                sink.quad_to(c[0], c[1], start[0], start[1]);
                break 'contour;
            }
            let (p, flag) = (points[next], flags[next]);
            next += 1;
            if flag & ON_CURVE != 0 {
                sink.quad_to(c[0], c[1], p[0], p[1]);
                break;
            }
            let (x, y) = sink.implied_mid(c[0], c[1], p[0], p[1]);
            sink.quad_to(c[0], c[1], x, y);
            c = p;
        }
    }
    sink.close();
}

#[cfg(test)]
pub mod tests {
    use super::super::super::tables::glyf::{X_SHORT, Y_SHORT};
    use super::super::super::tables::tests::Bytes;
    use super::super::{IDENTITY, MAX_WORK};
    use super::*;
    use crate::tables::glyf::OVERLAP_SIMPLE;

    /// A simple glyph of `contours`, each points (x, y, on), with its
    /// first flag carrying `overlap`. Deltas are stored as words or bytes
    /// as they fit, and a bound past a word as the nearest one. O(p).
    pub fn simple_glyph<C: Copy + Into<i32>>(
        contours: &[Vec<(C, C, bool)>],
        overlap: bool,
    ) -> Vec<u8> {
        let points: Vec<(i32, i32, bool)> = (contours.iter().flatten())
            .map(|&(x, y, on)| (x.into(), y.into(), on))
            .collect();
        let (mut x_min, mut y_min, mut x_max, mut y_max) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for &(x, y, _) in &points {
            (x_min, y_min, x_max, y_max) = (x_min.min(x), y_min.min(y), x_max.max(x), y_max.max(y));
        }
        let mut out = Bytes::default();
        out.i16(contours.len() as i16);
        for bound in [x_min, y_min, x_max, y_max] {
            out.i16(bound.clamp(i16::MIN.into(), i16::MAX.into()) as i16);
        }
        let mut end = 0;
        for contour in contours {
            end += contour.len();
            out.u16(end as u16 - 1);
        }
        out.u16(2).u8(0xb0).u8(0x01);
        let word = |delta: i32| i16::try_from(delta).expect("a delta fits a word");
        let (mut px, mut py) = (0, 0);
        let mut xs = Bytes::default();
        let mut ys = Bytes::default();
        for (index, &(x, y, on)) in points.iter().enumerate() {
            let mut flag = u8::from(on);
            if index == 0 && overlap {
                flag |= OVERLAP_SIMPLE;
            }
            let (dx, dy) = (x - px, y - py);
            (px, py) = (x, y);
            if dx == 0 {
                flag |= X_SAME_OR_POSITIVE;
            } else if dx.unsigned_abs() < 256 {
                flag |= X_SHORT | if dx > 0 { X_SAME_OR_POSITIVE } else { 0 };
                xs.u8(dx.unsigned_abs() as u8);
            } else {
                xs.i16(word(dx));
            }
            if dy == 0 {
                flag |= Y_SAME_OR_POSITIVE;
            } else {
                ys.i16(word(dy));
            }
            out.u8(flag);
        }
        out.bytes(&xs.0).bytes(&ys.0);
        out.0
    }

    /// A composite of components (glyph, flags, args as words, matrix as
    /// 2.14 words). O(c).
    pub fn composite(components: &[(u16, u16, [i16; 2], Vec<i16>)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.i16(-1).i16(0).i16(0).i16(100).i16(100);
        for (index, (glyph, flags, args, matrix)) in components.iter().enumerate() {
            let more = if index + 1 < components.len() {
                MORE_COMPONENTS
            } else {
                0
            };
            out.u16(flags | more | ARG_1_AND_2_ARE_WORDS)
                .u16(*glyph)
                .i16(args[0])
                .i16(args[1]);
            for &value in matrix {
                out.i16(value);
            }
        }
        out.0
    }

    /// A `glyf` and short `loca` of `glyphs`, and an `hmtx` giving each an
    /// advance of 500 and a bearing of 0. O(n).
    pub fn tables(glyphs: &[Vec<u8>]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut glyf = Vec::new();
        let mut loca = Bytes::default();
        let mut hmtx = Bytes::default();
        for glyph in glyphs {
            loca.u16((glyf.len() / 2) as u16);
            glyf.extend(glyph);
            if glyf.len() % 2 == 1 {
                glyf.push(0);
            }
            hmtx.u16(500).i16(0);
        }
        loca.u16((glyf.len() / 2) as u16);
        (glyf, loca.0, hmtx.0)
    }

    /// The commands of `glyph` of `glyphs` in font units.
    fn decode(glyphs: &[Vec<u8>], glyph: u16) -> Result<Vec<Command>> {
        decode_work(glyphs, glyph).0
    }

    /// [`decode`], with the load's work, failed or not.
    fn decode_work(glyphs: &[Vec<u8>], glyph: u16) -> (Result<Vec<Command>>, u64) {
        decode_varied(glyphs, None, &[], glyph, MAX_WORK)
    }

    /// [`decode_work`] under the `gvar` table `gvar` at `coords`, within
    /// `limit`.
    fn decode_varied(
        glyphs: &[Vec<u8>],
        gvar: Option<&[u8]>,
        coords: &[i32],
        glyph: u16,
        limit: u64,
    ) -> (Result<Vec<Command>>, u64) {
        let (glyf, loca, hmtx) = tables(glyphs);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, glyphs.len() as u16).unwrap(),
            hmtx: Metrics::new(&hmtx, glyphs.len() as u16).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: gvar.map(|table| Gvar::new(table, coords.len()).unwrap()),
        };
        let mut out = Vec::new();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(limit);
        let drawn = outline(
            &source,
            glyph,
            coords,
            &mut Scratch::default(),
            &mut pen,
            &mut work,
        );
        (drawn.map(|()| out), work.spent)
    }

    /// A `gvar` over `axes` axes giving glyph 0 `tuples` tuples of its one
    /// shared tuple, which peaks at 1 on every axis, with the shared
    /// packed point numbers `points` and each the packed deltas `deltas`.
    /// O(axes + tuples × deltas).
    fn gvar_table(axes: u16, tuples: u16, points: &[u8], deltas: &[u8]) -> Vec<u8> {
        let mut data = Bytes::default();
        data.u16(0x8000 | tuples).u16(4 + 4 * tuples);
        for _ in 0..tuples {
            data.u16(deltas.len() as u16).u16(0);
        }
        data.bytes(points);
        for _ in 0..tuples {
            data.bytes(deltas);
        }
        let shared_at = 20 + 8;
        let array_at = shared_at + 2 * usize::from(axes);
        let mut table = Bytes::default();
        table
            .u16(1)
            .u16(0)
            .u16(axes)
            .u16(1)
            .u32(shared_at as u32)
            .u16(1)
            .u16(1)
            .u32(array_at as u32);
        table.u32(0).u32(data.len() as u32);
        for _ in 0..axes {
            table.i16(0x4000);
        }
        table.bytes(&data.0);
        table.0
    }

    /// Most of the composites with bytecode decide whether a face needs it, a
    /// component outside its composite's box by over a 16th of the em being
    /// one that its bytecode moves.
    #[test]
    fn needs_bytecode_where_most_composites_lie_outside_their_boxes() {
        let square = [(0, 0), (0, 100), (100, 100), (100, 0)].map(|(x, y)| (x, y, true));
        let square = simple_glyph(&[square.to_vec()], false);
        let program = ARGS_ARE_XY_VALUES | WE_HAVE_INSTRUCTIONS;
        let [near, below, right] =
            [[62, -62], [0, -63], [63, 0]].map(|at| composite(&[(0, program, at, vec![])]));
        let bare = composite(&[(0, ARGS_ARE_XY_VALUES, [500, 0], vec![])]);
        let cut = right[..14].to_vec();
        for (glyphs, needs) in [
            (vec![&near], false),
            (vec![&below], true),
            (vec![&right, &below, &near], true),
            (vec![&right, &near], false),
            (vec![&bare, &cut], false),
            (vec![&bare, &cut, &right], true),
        ] {
            let glyphs = [vec![&square], glyphs].concat();
            let told = needs_bytecode(1000, 0..glyphs.len() as u16, |glyph| {
                Ok::<_, Infallible>(glyphs.get(usize::from(glyph)))
            });
            assert_eq!(told, Ok(needs), "{glyphs:?}");
        }
    }

    /// Packed point numbers listing point 0, and the packed x and y
    /// deltas of one point, both zero.
    const POINT_0: [u8; 3] = [1, 0x00, 0];
    const ZERO_DELTAS: [u8; 2] = [0x80, 0x80];

    #[test]
    fn counts_shared_point_numbers_and_each_tuple_applied() {
        let square = simple_glyph(
            &[vec![
                (0, 0, true),
                (0, 10, true),
                (10, 10, true),
                (10, 0, true),
            ]],
            false,
        );
        // Two tuples sharing points 0 and 2, x and y deltas of 1.
        let gvar = gvar_table(1, 2, &[2, 0x01, 0, 2], &[0x01, 1, 1, 0x01, 1, 1]);
        let read = 1 + 1 + 4;
        // The 2 shared point numbers and 2 one-axis headers, then each
        // tuple's 4 points and 4 phantom points, its 2 listed deltas, and
        // their run on each axis.
        let (drawn, work) = decode_varied(
            std::slice::from_ref(&square),
            Some(&gvar),
            &[16384],
            0,
            MAX_WORK,
        );
        assert_eq!(work, read + 2 + 2 + 2 * (8 + 2 + 2));
        let commands = drawn.unwrap();
        assert_eq!(commands[0], Command::Move([2.0, 2.0]));
        // Each delta packed as a run of its own.
        let single = gvar_table(1, 2, &[2, 0x01, 0, 2], &[0, 1, 0, 1, 0, 1, 0, 1]);
        let squares = std::slice::from_ref(&square);
        let (same, work) = decode_varied(squares, Some(&single), &[16384], 0, MAX_WORK);
        assert_eq!(work, read + 2 + 2 + 2 * (8 + 2 + 4));
        assert_eq!(same.unwrap(), commands);
        // Where no tuple applies, the shared numbers and headers still
        // count.
        let (_, work) = decode_varied(&[square], Some(&gvar), &[-16384], 0, MAX_WORK);
        assert_eq!(work, read + 2 + 2);
    }

    #[test]
    fn stops_heavy_variations_at_the_work_limit() {
        // 60.000 points at one place, and 4.095 tuples each listing point
        // 0, so each infers the deltas of every other: 4.095 × 60.005
        // work units in all, 58 times the limit.
        let points = 60_000u64;
        let dense = simple_glyph(&[vec![(0, 0, true); points as usize]], false);
        let gvar = gvar_table(1, 4095, &POINT_0, &ZERO_DELTAS);
        let (failed, work) = decode_varied(&[dense], Some(&gvar), &[16384], 0, MAX_WORK);
        assert_eq!(failed.map(|_| ()), Err(Error::Limit("outline work")));
        // Past the limit by the last tuple's charge at most.
        assert!(work > MAX_WORK && work <= MAX_WORK + points + 5, "{work}");
        // 2.000 axes make the headers alone 4.095 × 2.000 units, charged
        // before any is read.
        let empty = vec![];
        let gvar = gvar_table(2000, 4095, &POINT_0, &ZERO_DELTAS);
        let (failed, work) = decode_varied(
            std::slice::from_ref(&empty),
            Some(&gvar),
            &[16384; 2000],
            0,
            MAX_WORK,
        );
        assert_eq!(failed.map(|_| ()), Err(Error::Limit("outline work")));
        assert_eq!(work, 1 + 1 + 4095 * 2000);
        // A tree of 2¹⁴ − 1 visits whose 2¹³ leaves, an empty glyph, have
        // the 4.095 tuples: 2¹³ × 4.096 units of headers alone.
        let xy = ARGS_ARE_XY_VALUES;
        let mut tree = vec![empty];
        for index in 0..13u16 {
            tree.push(composite(&[
                (index, xy, [0, 0], vec![]),
                (index, xy, [0, 0], vec![]),
            ]));
        }
        let gvar = gvar_table(1, 4095, &POINT_0, &ZERO_DELTAS);
        let (failed, work) = decode_varied(&tree, Some(&gvar), &[16384], 13, MAX_WORK);
        assert_eq!(failed.map(|_| ()), Err(Error::Limit("outline work")));
        assert!(work > MAX_WORK && work <= MAX_WORK + 4096, "{work}");
        // Without variations the tree loads, at its visits and records.
        let (loaded, work) = decode_varied(&tree, None, &[16384], 13, MAX_WORK);
        assert!(loaded.is_ok());
        assert_eq!(work, (1 << 14) - 1 + RECORD * ((1 << 14) - 2));
    }

    #[test]
    fn charges_records_of_skipped_components_as_any_others() {
        // Each record names the composite itself, which its path skips.
        let own = (0, ARGS_ARE_XY_VALUES | USE_MY_METRICS, [0, 0], vec![]);
        let glyphs = [composite(&vec![own; 256])];
        let whole = 1 + RECORD * 256;
        let (loaded, work) = decode_work(&glyphs, 0);
        assert!(loaded.is_ok());
        assert_eq!(work, whole);
        // A limit of one unit less stops the last record's read.
        let (failed, work) = decode_varied(&glyphs, None, &[], 0, whole - 1);
        assert_eq!(failed.map(|_| ()), Err(Error::Limit("outline work")));
        assert_eq!(work, whole);
        // Its metrics are read at the same work.
        let (glyf, loca, hmtx) = tables(&glyphs);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 1).unwrap(),
            hmtx: Metrics::new(&hmtx, 1).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut work = Work::new(whole);
        assert!(phantoms(&source, 0, &[], &mut Scratch::default(), &mut work).is_ok());
        assert_eq!(work.spent, whole);
    }

    #[test]
    fn counts_the_work_of_a_load_as_it_reads() {
        let square = simple_glyph(
            &[vec![
                (0, 0, true),
                (0, 10, true),
                (10, 10, true),
                (10, 0, true),
            ]],
            false,
        );
        // One visit, one contour end, and four points.
        assert_eq!(decode_work(std::slice::from_ref(&square), 0).1, 1 + 1 + 4);
        // Cut off in its flags, it fails with that work counted.
        let cut = square[..10 + 2 + 2 + 1].to_vec();
        let (failed, work) = decode_work(&[cut], 0);
        assert!(failed.is_err());
        assert_eq!(work, 1 + 1 + 4);
        // A composite of two squares: three visits, two records, and each
        // square's end and points, read and then moved into place.
        let xy = ARGS_ARE_XY_VALUES;
        let pair = composite(&[(0, xy, [0, 0], vec![]), (0, xy, [20, 0], vec![])]);
        assert_eq!(
            decode_work(&[square.clone(), pair], 1).1,
            3 + 2 * RECORD + 2 * (1 + 4 + 4)
        );
        // A point-matched component's points move twice, but once where it or
        // the composite has no point of the number.
        for (points, moves) in [([2, 0], 2), ([8, 0], 1), ([2, 8], 1)] {
            let matched = composite(&[(0, xy, [0, 0], vec![]), (0, 0, points, vec![])]);
            assert_eq!(
                decode_work(&[square.clone(), matched], 1).1,
                3 + 2 * RECORD + 2 * (1 + 4) + 4 + moves * 4
            );
        }
    }

    #[test]
    fn decodes_a_simple_glyph_with_implied_on_curve_points() {
        // An on, off, off, on contour and an all-off contour.
        let glyph = simple_glyph(
            &[
                vec![
                    (0, 0, true),
                    (0, 100, false),
                    (100, 100, false),
                    (100, 0, true),
                ],
                vec![
                    (300, 0, false),
                    (400, 0, false),
                    (400, 100, false),
                    (300, 100, false),
                ],
            ],
            true,
        );
        let commands = decode(&[glyph], 0).unwrap();
        assert_eq!(
            commands,
            [
                Command::Move([0.0, 0.0]),
                Command::Quad([0.0, 100.0], [50.0, 100.0]),
                Command::Quad([100.0, 100.0], [100.0, 0.0]),
                Command::Line([0.0, 0.0]),
                Command::Close,
                Command::Move([300.0, 50.0]),
                Command::Quad([300.0, 0.0], [350.0, 0.0]),
                Command::Quad([400.0, 0.0], [400.0, 50.0]),
                Command::Quad([400.0, 100.0], [350.0, 100.0]),
                Command::Quad([300.0, 100.0], [300.0, 50.0]),
                Command::Close,
            ]
        );
    }

    #[test]
    fn places_components_by_offset_matrix_and_matched_points() {
        let square = simple_glyph(
            &[vec![
                (0, 0, true),
                (0, 10, true),
                (10, 10, true),
                (10, 0, true),
            ]],
            false,
        );
        let half = 8192;
        let glyphs = [
            square,
            // Scaled by 1/2 and moved by (100, 0), its offset unscaled; then
            // the square again, placed so its point 0 lands on the
            // composite's point 2.
            composite(&[
                (
                    0,
                    ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE,
                    [100, 0],
                    vec![half],
                ),
                (0, 0, [2, 0], vec![]),
            ]),
            // Scaled offsets scale the offset too.
            composite(&[(
                0,
                ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE | SCALED_COMPONENT_OFFSET,
                [100, 0],
                vec![half],
            )]),
        ];
        let commands = decode(&glyphs, 1).unwrap();
        assert_eq!(commands[0], Command::Move([100.0, 0.0]));
        assert_eq!(commands[2], Command::Line([105.0, 5.0]));
        // The second square starts at the composite's point 2, (105, 5).
        assert_eq!(commands[6], Command::Move([105.0, 5.0]));
        assert_eq!(commands[8], Command::Line([115.0, 15.0]));
        let commands = decode(&glyphs, 2).unwrap();
        assert_eq!(commands[0], Command::Move([50.0, 0.0]));
    }

    #[test]
    fn matches_components_by_phantom_points() {
        // The square, points 0 to 3 and right phantom point 5 at (500, 0),
        // then itself halved and matched by the two given points.
        let corners = [(0, 0, true), (0, 10, true), (10, 10, true), (10, 0, true)];
        let square = simple_glyph(&[corners.to_vec()], false);
        let second = |points: [i16; 2]| {
            let pair = composite(&[
                (0, ARGS_ARE_XY_VALUES, [0, 0], vec![]),
                (0, WE_HAVE_A_SCALE, points, vec![8192]),
            ]);
            decode(&[square.clone(), pair], 1).unwrap()[6]
        };
        // The component's, at (250, 0) once halved, onto (10, 10).
        assert_eq!(second([2, 5]), Command::Move([-240.0, 10.0]));
        // Its point 1, at (0, 5), onto the composite's.
        assert_eq!(second([5, 1]), Command::Move([500.0, -5.0]));
        // No point has the number 8.
        assert_eq!(second([8, 1]), Command::Move([0.0, 0.0]));
        assert_eq!(second([1, 8]), Command::Move([0.0, 0.0]));
    }

    #[test]
    fn skips_cycles_and_stops_at_the_limits() {
        let square = simple_glyph(&[vec![(0, 0, true), (0, 10, true), (10, 0, true)]], false);
        let xy = ARGS_ARE_XY_VALUES;
        // Glyph 1 names itself and glyph 0: the cycle is skipped.
        let glyphs = [
            square.clone(),
            composite(&[(1, xy, [0, 0], vec![]), (0, xy, [5, 5], vec![])]),
        ];
        let commands = decode(&glyphs, 1).unwrap();
        assert_eq!(commands.len(), 5);
        assert_eq!(commands[0], Command::Move([5.0, 5.0]));
        // A chain 17 composites deep passes the depth limit; 16 does not.
        let mut chain = vec![square.clone()];
        for index in 0..17u16 {
            chain.push(composite(&[(index, xy, [1, 0], vec![])]));
        }
        assert!(decode(&chain, 16).is_ok());
        assert_eq!(
            decode(&chain, 17).map(|_| ()),
            Err(Error::Limit("composite depth"))
        );
        // 654 components, as a glyph of Jersey 25 Charted has, all draw.
        let parts = vec![(0, xy, [0, 0], vec![]); 654];
        let commands = decode(&[square.clone(), composite(&parts)], 1).unwrap();
        assert_eq!(commands.len(), 5 * 654);
        // A tree of 16 levels of 2 components visits 2¹⁶ glyphs.
        let mut tree = vec![square];
        for index in 0..16u16 {
            tree.push(composite(&[
                (index, xy, [0, 0], vec![]),
                (index, xy, [1, 0], vec![]),
            ]));
        }
        assert_eq!(
            decode(&tree, 16).map(|_| ()),
            Err(Error::Limit("glyphs visited"))
        );
        assert!(decode(&tree, 12).is_ok());
    }

    #[test]
    fn moves_the_outline_to_its_left_phantom_point() {
        // The triangle's x min is 0, and `tables` gives every glyph a
        // bearing of 0; a bearing of 30 moves it right by 30.
        let triangle = simple_glyph(&[vec![(0, 0, true), (0, 10, true), (10, 0, true)]], false);
        let (glyf, loca, mut hmtx) = tables(&[triangle]);
        hmtx[2..4].copy_from_slice(&30i16.to_be_bytes());
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 1).unwrap(),
            hmtx: Metrics::new(&hmtx, 1).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut out = Vec::new();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(MAX_WORK);
        outline(
            &source,
            0,
            &[],
            &mut Scratch::default(),
            &mut pen,
            &mut work,
        )
        .unwrap();
        assert_eq!(out[0], Command::Move([30.0, 0.0]));
    }

    #[test]
    fn makes_implied_points_from_the_moved_points() {
        // Glyph 0's off-curve points at x 1.297 and 1.073 scaled by
        // 9.997/16.384 in glyph 1, whose bearing of 252 moves it right by
        // 252: the implied point between them lies midway between the
        // moved points, which rounds otherwise than moving their midpoint.
        let base = simple_glyph(
            &[vec![
                (0, 0, true),
                (1297, 0, false),
                (1073, 100, false),
                (0, 100, true),
            ]],
            false,
        );
        let scaled = composite(&[(0, ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE, [0, 0], vec![9997])]);
        let (glyf, loca, mut hmtx) = tables(&[base, scaled]);
        hmtx[6..8].copy_from_slice(&252i16.to_be_bytes());
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 2).unwrap(),
            hmtx: Metrics::new(&hmtx, 2).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut out = Vec::new();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(MAX_WORK);
        outline(
            &source,
            1,
            &[],
            &mut Scratch::default(),
            &mut pen,
            &mut work,
        )
        .unwrap();
        let scale = 9997.0 / 16384.0;
        let (a, b) = (1297.0 * scale + 252.0, 1073.0 * scale + 252.0);
        let implied = (a + b) * 0.5;
        assert_ne!(implied, (1297.0 * scale + 1073.0 * scale) * 0.5 + 252.0);
        assert_eq!(
            out[1],
            Command::Quad([a, 0.0], [implied, 100.0 * scale * 0.5])
        );
    }

    #[test]
    fn closes_the_pens_open_contour_only_to_draw() {
        let square = simple_glyph(
            &[vec![
                (0, 0, true),
                (0, 10, true),
                (10, 10, true),
                (10, 0, true),
            ]],
            false,
        );
        let (glyf, loca, hmtx) = tables(&[square, vec![]]);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 2).unwrap(),
            hmtx: Metrics::new(&hmtx, 2).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut out = Vec::new();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(MAX_WORK);
        let mut scratch = Scratch::default();
        // The empty glyph leaves the open contour open; the square closes
        // it before its own.
        pen.move_to([5.0, 5.0]);
        outline(&source, 1, &[], &mut scratch, &mut pen, &mut work).unwrap();
        assert_eq!(pen.len(), 1);
        outline(&source, 0, &[], &mut scratch, &mut pen, &mut work).unwrap();
        pen.close();
        assert_eq!(
            out,
            [
                Command::Move([5.0, 5.0]),
                Command::Close,
                Command::Move([0.0, 0.0]),
                Command::Line([0.0, 10.0]),
                Command::Line([10.0, 10.0]),
                Command::Line([10.0, 0.0]),
                Command::Line([0.0, 0.0]),
                Command::Close,
            ]
        );
    }

    #[test]
    fn expands_flags_with_their_repeats() {
        // Flag at a time, as the specification reads them.
        let expected = |body: &[u8], count: usize| -> Option<(Vec<u8>, usize)> {
            let (mut flags, mut at) = (Vec::new(), 0);
            while flags.len() < count {
                let flag = *body.get(at)?;
                at += 1;
                let mut run = 1;
                if flag & REPEAT != 0 {
                    run += usize::from(*body.get(at)?);
                    at += 1;
                }
                flags.extend(std::iter::repeat_n(flag, run.min(count - flags.len())));
            }
            Some((flags, at))
        };
        let repeated =
            ON_CURVE | X_SHORT | Y_SHORT | X_SAME_OR_POSITIVE | Y_SAME_OR_POSITIVE | REPEAT;
        let cases: [(Vec<u8>, usize); 6] = [
            // Literal flags to the end of the data, which no eight bytes
            // of reach.
            (vec![ON_CURVE; 20], 20),
            // Literals, a run of 13 across words, literals, then the
            // coordinates.
            (
                [
                    &[0x01, 0x03, 0x35][..],
                    &[repeated, 12, 0x11, 0x23],
                    &[0; 8],
                ]
                .concat(),
                18,
            ),
            // A run past the count, cut to it.
            (vec![ON_CURVE | REPEAT, 200, 0, 0, 0, 0, 0, 0, 0, 0], 5),
            // Sixteen flags, two whole words of them.
            (
                (0..16)
                    .map(|index| [0x00, 0x02, 0x14, 0x26][index % 4])
                    .chain([0; 8])
                    .collect(),
                16,
            ),
            // A repeated flag as the last byte of a word and its count
            // in the next.
            ([&[0x01; 7][..], &[0x0b, 3, 0x30], &[0; 8]].concat(), 12),
            // No flags.
            (vec![], 0),
        ];
        for (body, count) in cases {
            // After three flags, into room that grows and into room an
            // earlier load left.
            for mut flags in [vec![0xff; 3], vec![0xff; count + 40]] {
                let at = read_flags(&body, 0, 3, count, &mut flags);
                let (want, end) = expected(&body, count).unwrap();
                assert_eq!(&flags[..3], [0xff; 3]);
                assert_eq!(flags[3..3 + count], want);
                let steps = count.next_multiple_of(simd::GLYF_FLAGS);
                let past = &flags[3 + count..3 + steps];
                assert!(past.iter().all(|&flag| flag == SAME));
                assert_eq!(at as usize, end);
            }
        }
        // A repeated flag without its count, and too few flags, end past
        // the data.
        assert!(read_flags(&[REPEAT], 0, 0, 3, &mut Vec::new()) > 1);
        assert!(read_flags(&[0; 4], 0, 0, 5, &mut Vec::new()) > 4);
    }

    #[test]
    fn clamps_points_past_the_limit_under_the_identity() {
        // At 1.000 units per em the limit is 65.535: the off-curve points
        // at 80.000 are clamped, and the point implied between them is
        // their midpoint clamped.
        let glyph = simple_glyph(
            &[vec![
                (0, 0, true),
                (30000, 0, true),
                (60000, 0, true),
                (80000, 0, false),
                (80000, 100, false),
                (60000, 100, true),
                (30000, 100, true),
                (0, 100, true),
            ]],
            false,
        );
        let commands = decode(&[glyph], 0).unwrap();
        assert_eq!(
            commands,
            [
                Command::Move([0.0, 0.0]),
                Command::Line([30000.0, 0.0]),
                Command::Line([60000.0, 0.0]),
                Command::Quad([65535.0, 0.0], [65535.0, 50.0]),
                Command::Quad([65535.0, 100.0], [60000.0, 100.0]),
                Command::Line([30000.0, 100.0]),
                Command::Line([0.0, 100.0]),
                Command::Line([0.0, 0.0]),
                Command::Close,
            ]
        );
    }

    #[test]
    fn closes_the_pens_open_contour_once_for_a_glyph_drawn_again_mapped() {
        // The points past the limit are first drawn as they are, then
        // drawn again clamped, after the one close of the open contour.
        let glyph = simple_glyph(
            &[vec![
                (0, 0, true),
                (30000, 0, true),
                (60000, 0, true),
                (80000, 0, false),
                (60000, 100, true),
                (30000, 100, true),
                (0, 100, true),
            ]],
            false,
        );
        let (glyf, loca, hmtx) = tables(&[glyph]);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 1).unwrap(),
            hmtx: Metrics::new(&hmtx, 1).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut out = Vec::new();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        pen.move_to([5.0, 5.0]);
        let mut work = Work::new(MAX_WORK);
        outline(
            &source,
            0,
            &[],
            &mut Scratch::default(),
            &mut pen,
            &mut work,
        )
        .unwrap();
        assert_eq!(
            out,
            [
                Command::Move([5.0, 5.0]),
                Command::Close,
                Command::Move([0.0, 0.0]),
                Command::Line([30000.0, 0.0]),
                Command::Line([60000.0, 0.0]),
                Command::Quad([65535.0, 0.0], [60000.0, 100.0]),
                Command::Line([30000.0, 100.0]),
                Command::Line([0.0, 100.0]),
                Command::Line([0.0, 0.0]),
                Command::Close,
            ]
        );
    }

    #[test]
    fn clamps_the_sums_of_the_most_and_largest_deltas_at_the_largest_shift() {
        // 65.535 x deltas of −32.768 and a shift of −65.535 to the left
        // phantom point (a bearing of −32.768, an x minimum of 32.767):
        // the sums with the shift pass the `i32`'s range, which the sums
        // alone stay within, and every point lies past the limit of
        // 65.535, clamped to it.
        const POINTS: usize = 65_535;
        let mut glyph = Bytes::default();
        glyph.i16(1).i16(i16::MAX).i16(0).i16(i16::MAX).i16(0);
        glyph.u16(POINTS as u16 - 1).u16(0);
        // Runs of 256 on-curve points whose y repeats, then one of 255.
        let flag = ON_CURVE | Y_SAME_OR_POSITIVE | REPEAT;
        for _ in 0..POINTS / 256 {
            glyph.u8(flag).u8(255);
        }
        glyph.u8(flag).u8((POINTS % 256 - 1) as u8);
        for _ in 0..POINTS {
            glyph.i16(i16::MIN);
        }
        let loca: Vec<u8> = [0u32, glyph.0.len() as u32]
            .iter()
            .flat_map(|offset| offset.to_be_bytes())
            .collect();
        let hmtx = [500u16.to_be_bytes(), i16::MIN.to_be_bytes()].concat();
        let source = Source {
            glyf: &glyph.0,
            loca: Loca::new(&loca, true, 1).unwrap(),
            hmtx: Metrics::new(&hmtx, 1).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut out = Vec::new();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(MAX_WORK);
        outline(
            &source,
            0,
            &[],
            &mut Scratch::default(),
            &mut pen,
            &mut work,
        )
        .unwrap();
        assert_eq!(work.spent, 1 + 1 + POINTS as u64);
        let clamped = [-65535.0, 0.0];
        let mut expected = vec![Command::Move(clamped)];
        expected.extend(std::iter::repeat_n(Command::Line(clamped), POINTS));
        expected.push(Command::Close);
        assert_eq!(out, expected);
    }

    #[test]
    fn keeps_points_within_the_limit_past_the_reach_of_their_deltas() {
        // 300 short deltas could reach 76.500 units, past the limit of
        // 65.535, but the points stay within 3.000.
        let points: Vec<_> = (0..300)
            .map(|index| (10 * index as i16, 10 * (index % 2) as i16, true))
            .collect();
        let glyph = simple_glyph(std::slice::from_ref(&points), false);
        let commands = decode(&[glyph], 0).unwrap();
        let point = |&(x, y, _): &(i16, i16, bool)| [f32::from(x), f32::from(y)];
        let mut expected = vec![Command::Move(point(&points[0]))];
        expected.extend(points[1..].iter().map(|p| Command::Line(point(p))));
        expected.extend([Command::Line(point(&points[0])), Command::Close]);
        assert_eq!(commands, expected);
    }

    #[test]
    fn draws_points_back_within_the_limit_exactly_after_sums_past_2_to_the_24() {
        // 520 x deltas of 32.767 take the sums to 17.038.840, past 2²⁴,
        // where an `f32` sum rounds; 520 of −32.767 bring them back to 0,
        // and two more to 1 and 3, within the limit of 65.535.
        const RISE: usize = 520;
        let deltas: Vec<i16> = std::iter::once(0)
            .chain(std::iter::repeat_n(i16::MAX, RISE))
            .chain(std::iter::repeat_n(-i16::MAX, RISE))
            .chain([1, 2])
            .collect();
        let mut glyph = Bytes::default();
        glyph.i16(1).i16(0).i16(0).i16(i16::MAX).i16(0);
        glyph.u16(deltas.len() as u16 - 1).u16(0);
        // On-curve points whose y repeats and whose x is a word, in runs
        // of at most 256.
        let flag = ON_CURVE | Y_SAME_OR_POSITIVE | REPEAT;
        for run in deltas.chunks(256) {
            glyph.u8(flag).u8((run.len() - 1) as u8);
        }
        for &delta in &deltas {
            glyph.i16(delta);
        }
        let commands = decode(&[glyph.0], 0).unwrap();
        let mut sum = 0i32;
        let mut points = deltas.iter().map(|&delta| {
            sum += i32::from(delta);
            Command::Line([sum.clamp(-65535, 65535) as f32, 0.0])
        });
        let mut expected = vec![Command::Move([0.0, 0.0])];
        points.next();
        expected.extend(points);
        expected.extend([Command::Line([0.0, 0.0]), Command::Close]);
        assert_eq!(commands, expected);
    }

    #[test]
    fn rejects_malformed_simple_glyphs() {
        let mut glyph = simple_glyph(
            &[vec![(0, 0, true), (0, 10, true)], vec![(5, 5, true)]],
            false,
        );
        // The second contour's end before the first's.
        glyph[12..14].copy_from_slice(&0u16.to_be_bytes());
        assert!(decode(&[glyph.clone()], 0).is_err());
        let truncated = &simple_glyph(&[vec![(0, 0, true), (0, 1000, true)]], false);
        // Two bytes short, so no padding fills them.
        assert!(decode(&[truncated[..truncated.len() - 2].to_vec()], 0).is_err());
    }

    #[test]
    fn checks_contour_order_and_charges_points_before_instruction_length() {
        // contours = 2, body = 00 05 00 03 (no instruction length): out-of-order
        // contour ends must report Malformed before checking instruction length.
        let mut out_of_order = Bytes::default();
        out_of_order
            .i16(2)
            .i16(0)
            .i16(0)
            .i16(10)
            .i16(10)
            .u16(5)
            .u16(3);
        assert_eq!(
            decode(&[out_of_order.0], 0),
            Err(Error::Malformed("contour ends out of order"))
        );

        // contours = 2, body = 00 03 00 05 (all ends present, missing instruction
        // length): must charge count (6) before failing with TRUNCATED, and fail
        // with Limit when that charge exceeds the work limit.
        let mut no_instr = Bytes::default();
        no_instr.i16(2).i16(0).i16(0).i16(10).i16(10).u16(3).u16(5);
        let (glyf, loca, hmtx) = tables(&[no_instr.0]);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 1).unwrap(),
            hmtx: Metrics::new(&hmtx, 1).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };

        let mut out = Vec::new();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(MAX_WORK);
        assert_eq!(
            outline(
                &source,
                0,
                &[],
                &mut Scratch::default(),
                &mut pen,
                &mut work,
            ),
            Err(TRUNCATED)
        );
        // 1 (visit) + 2 (contours) + 6 (points)
        assert_eq!(work.spent, 9);

        let mut tight = Work::new(8);
        assert_eq!(
            outline(
                &source,
                0,
                &[],
                &mut Scratch::default(),
                &mut pen,
                &mut tight,
            ),
            Err(Error::Limit("outline work"))
        );
        assert_eq!(tight.spent, 9);

        // contours = 3, body = 00 05 00 03 (truncated ends, but already out of
        // order): must report Malformed before TRUNCATED.
        let mut trunc_ooo = Bytes::default();
        trunc_ooo.i16(3).i16(0).i16(0).i16(10).i16(10).u16(5).u16(3);
        assert_eq!(
            decode(&[trunc_ooo.0], 0),
            Err(Error::Malformed("contour ends out of order"))
        );

        // contours = 3, body = 00 03 00 05 (valid present ends, missing 3rd):
        // must report TRUNCATED after charging 1 (visit) + 3 (contours) = 4.
        let mut trunc_ok = Bytes::default();
        trunc_ok.i16(3).i16(0).i16(0).i16(10).i16(10).u16(3).u16(5);
        let (glyf, loca, hmtx) = tables(&[trunc_ok.0]);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 1).unwrap(),
            hmtx: Metrics::new(&hmtx, 1).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut work = Work::new(MAX_WORK);
        assert_eq!(
            outline(
                &source,
                0,
                &[],
                &mut Scratch::default(),
                &mut pen,
                &mut work,
            ),
            Err(TRUNCATED)
        );
        assert_eq!(work.spent, 4);
    }

    #[test]
    fn clamped_outline_trace_rotates_off_curve_start_like_outline() {
        // With xMin = 32_767 and lsb = -32_768, left = 65_535, so x sums start
        // at -65_535 and P0 (off-curve) lands at (-85_535, 0), past ±limit (65_535),
        // exercising `trace_clamped_slice` with an off-curve first point.
        let mut glyph = Bytes::default();
        glyph
            .i16(1)
            .i16(32_767)
            .i16(0)
            .i16(32_767)
            .i16(100)
            .u16(2) // contour end: 3 points
            .u16(0) // instructions length
            .bytes(&[
                Y_SAME_OR_POSITIVE,            // P0: off-curve, dx = -20_000 -> -85_535, dy = 0
                ON_CURVE,                      // P1: on-curve, dx = +20_000 -> -65_535, dy = +100
                ON_CURVE | X_SAME_OR_POSITIVE, // P2: on-curve, dx = 0, dy = -100
            ])
            .i16(-20_000)
            .i16(20_000)
            .i16(100)
            .i16(-100);
        let (glyf, loca, _) = tables(&[glyph.0]);
        let mut hmtx = Bytes::default();
        hmtx.u16(1000).i16(-32_768);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 1).unwrap(),
            hmtx: Metrics::new(&hmtx.0, 1).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };

        let mut cmds = Vec::new();
        let mut pen = Pen::new(&mut cmds, IDENTITY, 1000);
        outline(
            &source,
            0,
            &[],
            &mut Scratch::default(),
            &mut pen,
            &mut Work::new(MAX_WORK),
        )
        .unwrap();
        let mut expected = Trace::default();
        expected.set(cmds.iter().copied());

        for number in [true, false] {
            let mut got = Trace::default();
            outline_trace(
                &source,
                0,
                &[],
                1000,
                &mut Scratch::default(),
                &mut got,
                &mut Work::new(MAX_WORK),
                number,
            )
            .unwrap();
            assert_eq!(got.eights(), expected.eights(), "number = {number}");
        }
    }

    #[test]
    fn degenerate_zero_length_contour_returns_none() {
        // Simple glyph with a single degenerate contour `[(100, 100), (100, 100)]`,
        // both on-curve, rendered at non-integer pixel coordinates.
        let mut body = Vec::new();
        body.extend_from_slice(&1i16.to_be_bytes()); // numberOfContours = 1
        body.extend_from_slice(&100i16.to_be_bytes()); // xMin
        body.extend_from_slice(&100i16.to_be_bytes()); // yMin
        body.extend_from_slice(&100i16.to_be_bytes()); // xMax
        body.extend_from_slice(&100i16.to_be_bytes()); // yMax
        body.extend_from_slice(&1u16.to_be_bytes()); // endPtsOfContours[0] = 1
        body.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
        body.push(ON_CURVE); // pt 0 flag
        body.push(ON_CURVE); // pt 1 flag
        body.extend_from_slice(&100i16.to_be_bytes()); // pt 0 dx
        body.extend_from_slice(&0i16.to_be_bytes()); // pt 1 dx
        body.extend_from_slice(&100i16.to_be_bytes()); // pt 0 dy
        body.extend_from_slice(&0i16.to_be_bytes()); // pt 1 dy
        let loca_bytes = [0u8, 0, (body.len() / 2) as u8];
        let _ = loca_bytes;
        let loca_long: Vec<u8> = [0u32, body.len() as u32]
            .into_iter()
            .flat_map(u32::to_be_bytes)
            .collect();
        let loca = Loca::checked(&loca_long, true, 1);
        let hmtx_bytes: Vec<u8> = [500u16, 100u16]
            .into_iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        let hmtx = Metrics::checked(&hmtx_bytes, 1);
        let mut out = [0u8; 32 * 32];
        let res = try_raster_simple_small(
            &body,
            &loca,
            &hmtx,
            0,
            1000,
            16.0 / 1000.0,
            [0.37, 0.63],
            &mut Work::new(MAX_WORK),
            &mut out,
        );
        assert!(res.is_none());
    }
}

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
//! operand, each operand a `blend` reads, which costs that much even
//! without regions, where it leaves the stack as it was, and the charset
//! entries `seac`'s two glyph lookups may search.

use std::fmt;

use super::super::flatten::{Flattener, Polygons};
use super::super::tables::cff::{Cff, Index, standard_sid};
use super::super::tables::var::Store;
use super::super::tables::{Error, Result, TRUNCATED};
use super::{
    CffSink, FlattenMap, FlattenPen, Hints, Info, Kind, MAX_STEMS, Pen, Point, Sink, Stem, Work,
};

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

/// Buffers reused across CFF and CFF2 outline loads so each load avoids
/// zeroing the operand stack (padded by 8 slots for fixed-width 8-lane
/// SIMD decoding) and 512-entry blend scalar array.
pub struct Scratch {
    values: [f32; CFF2_STACK + 8],
    blend_scalars: [f32; MAX_BLEND_REGIONS],
    transient: [f32; TRANSIENT],
}

impl Default for Scratch {
    fn default() -> Scratch {
        Scratch {
            values: [0.0; CFF2_STACK + 8],
            blend_scalars: [0.0; MAX_BLEND_REGIONS],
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
/// operands it executes and the w operands `blend` reads and charset
/// entries `seac` may search.
pub fn outline(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<Info> {
    let mut scratch = Scratch::default();
    outline_into(source, glyph, hints, &mut scratch, pen, work)
}

/// [`outline`], reusing `scratch`'s operand stack and blend scalar buffer
/// across loads. O(min(o + w, limit)).
pub(crate) fn outline_into(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<Info> {
    if source.cff.cff2 {
        outline_with::<true, _>(source, glyph, hints, scratch, pen, work)
    } else {
        outline_with::<false, _>(source, glyph, hints, scratch, pen, work)
    }
}

/// Decodes `glyph` directly into `polygons` within `flatten_limit` sampled
/// points without buffering intermediate [`Command`](super::Command)s,
/// collecting its stem hints into `hints`. Returns `(result, finished)` where
/// `finished` is `None` if flattening exceeded `flatten_limit`.
/// O(min(o + w, limit) + min(s, flatten_limit)) for s sampled points.
#[allow(clippy::too_many_arguments)]
pub(crate) fn outline_flatten(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    map: FlattenMap,
    polygons: &mut Polygons,
    flatten_limit: usize,
    work: &mut Work,
) -> (Result<Info>, Option<usize>) {
    let flattener = Flattener::new(polygons, flatten_limit);
    if source.cff.cff2 {
        let mut pen = FlattenPen::<false, true>::new(flattener, map);
        let res = outline_with::<true, _>(source, glyph, hints, scratch, &mut pen, work);
        (res, pen.finish())
    } else if map.premult_units.is_some() {
        let mut pen = FlattenPen::<true, true>::new(flattener, map);
        let res = outline_with::<false, _>(source, glyph, hints, scratch, &mut pen, work);
        (res, pen.finish())
    } else {
        let mut pen = FlattenPen::<false, true>::new(flattener, map);
        let res = outline_with::<false, _>(source, glyph, hints, scratch, &mut pen, work);
        (res, pen.finish())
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

/// Runs CFF (`CFF2 = false`) or CFF2 (`CFF2 = true`) decoding into `pen`,
/// collecting stem hints into `hints`. O(min(o + w, limit)) for [`Pen`],
/// O(min(o + w, limit) + min(s, flatten_limit)) for [`FlattenPen`] sampling
/// s points.
fn outline_with<const CFF2: bool, S: CffSink>(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    scratch: &mut Scratch,
    pen: &mut S,
    work: &mut Work,
) -> Result<Info> {
    let Scratch {
        values,
        blend_scalars,
        transient,
    } = scratch;
    let mut machine = Machine::new(source, glyph, pen, hints, blend_scalars, transient, *work)?;
    let (pos, end) = source.cff.charstring_range(source.data, glyph)?;
    let drawn = machine.run_inner::<CFF2>(values, pos, end);
    *work = machine.work();
    drawn?;
    let bounds = machine.bounds;
    let valid = machine.hints_valid;
    machine.pen.close();
    if !valid || machine.hints.stems.len() > MAX_STEMS {
        machine.hints.clear();
    } else if !machine.hints.stems.is_empty() {
        if let Some([x0, y0, x1, y1]) = bounds.get() {
            for stem in &mut machine.hints.stems {
                let (low, high) = if stem.horizontal { (y0, y1) } else { (x0, x1) };
                stem.position = fmin(fmax(stem.position, low), high);
                if stem.width >= 0.0 {
                    stem.width = fmin(stem.width, high - stem.position);
                }
            }
        }
    }
    Ok(Info {
        kind: if CFF2 { Kind::Cff2 } else { Kind::Cff },
        overlap_flag: false,
    })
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

/// Copies a wide `hintmask` (`3..=MAX_STEMS / 8` bytes) into `bytes`. O(m)
/// for m mask bytes.
#[cold]
#[inline(never)]
fn copy_mask_wide(bytes: &mut [u8; MAX_STEMS / 8], mask: &[u8]) {
    bytes[..mask.len()].copy_from_slice(mask);
}

/// Copies a `hintmask` byte slice (`mask.len() <= MAX_STEMS / 8`) into a
/// zero-padded fixed array. O(m) for m mask bytes.
#[inline(always)]
fn copy_mask(mask: &[u8]) -> [u8; MAX_STEMS / 8] {
    let mut bytes = [0u8; MAX_STEMS / 8];
    match mask.len() {
        0 => {}
        1 => bytes[0] = mask[0],
        2 => {
            bytes[0] = mask[0];
            bytes[1] = mask[1];
        }
        _ => copy_mask_wide(&mut bytes, mask),
    }
    bytes
}

/// Emits a relative line on an open contour, updating `point` and `bounds`.
/// O(1) for [`Pen`] and [`FlattenPen`].
#[inline(always)]
fn emit_line<S: Sink>(point: &mut Point, bounds: &mut Bounds, pen: &mut S, dx: f32, dy: f32) {
    let x = point[0] + dx;
    let y = point[1] + dy;
    *point = [x, y];
    bounds.grow(x, y);
    pen.line_to(x, y);
}

/// Emits a relative cubic curve on an open contour, updating `point` and
/// `bounds`. O(1) for [`Pen`], O(min(s, limit)) for [`FlattenPen`] sampling s
/// pieces.
#[inline(always)]
fn emit_curve<S: Sink>(point: &mut Point, bounds: &mut Bounds, pen: &mut S, d: [f32; 6]) {
    let [x, y] = *point;
    let c0x = x + d[0];
    let c0y = y + d[1];
    let c1x = c0x + d[2];
    let c1y = c0y + d[3];
    let ex = c1x + d[4];
    let ey = c1y + d[5];
    *point = [ex, ey];
    bounds.grow(c0x, c0y);
    bounds.grow(c1x, c1y);
    bounds.grow(ex, ey);
    pen.cubic_to(c0x, c0y, c1x, c1y, ex, ey);
}

/// Precomputed 2-byte offset fast-lookup view of a subroutine INDEX.
#[derive(Clone, Copy)]
struct Subrs<'a> {
    pairs: &'a [u8],
    base: usize,
    bias: i32,
}

impl<'a> Subrs<'a> {
    /// Builds a fast-lookup view of `index` within `data`. O(1).
    #[inline(always)]
    fn new(index: Option<&Index>, data: &'a [u8]) -> Self {
        let (pairs, base, count) = index.map_or((&[][..], 0, 0), |idx| idx.offsets_2(data));
        Self {
            pairs,
            base,
            bias: bias(count),
        }
    }

    /// Resolves a biased subroutine index from a 2-byte offset INDEX, or
    /// `None` to fall back to [`resolve_subr_range`]. O(1).
    #[inline(always)]
    fn range_fast(&self, raw_index: i32, data_len: usize) -> Option<(u32, u32)> {
        let n = raw_index.wrapping_add(self.bias);
        if n < 0 {
            return None;
        }
        let at = (n as usize) * 2;
        let pair = self.pairs.get(at..at + 4)?;
        let word = u32::from_be_bytes([pair[0], pair[1], pair[2], pair[3]]);
        let (start, sub_end) = ((word >> 16) as usize, (word & 0xffff) as usize);
        let abs_end = self.base + sub_end;
        (start != 0 && sub_end >= start && abs_end <= data_len)
            .then_some(((self.base + start) as u32, abs_end as u32))
    }
}

/// A subroutine's bias, by its INDEX's count. O(1).
#[inline(always)]
fn bias(count: u32) -> i32 {
    if count < 1240 {
        107
    } else if count < 33_900 {
        1131
    } else {
        32_768
    }
}

/// Resolves a biased `i32` subroutine operand from `index` to its byte range
/// `(start, end)` within `data`. Used on cold paths (`size != 2`, absent
/// local subrs, out-of-range indices, or subr calls not preceded by a 1-byte
/// operand). O(1).
#[cold]
#[inline(never)]
fn resolve_subr_range(
    index: Option<&Index>,
    data: &[u8],
    raw_index: i32,
) -> Result<(usize, usize)> {
    let Some(index) = index else {
        return Err(Error::Malformed("callsubr without local subrs"));
    };
    let number = i64::from(raw_index) + i64::from(bias(index.count));
    let number = u32::try_from(number).map_err(|_| Error::Malformed("subroutine number"))?;
    index.range(data, number)
}

/// Applies `blend` deltas to `n` values in-place over `k` regions when only
/// the subset `active` of `(region_index, scalar)` pairs has non-zero scalars,
/// preserving exact left-to-right IEEE-754 multiply-then-add order. O(n × a)
/// for `a = active.len()`.
#[inline(always)]
fn blend_apply_sparse(slice: &mut [f32], n: usize, scalars: &[f32], active: &[(u16, f32)]) {
    let k = scalars.len();
    if active.is_empty() {
        return;
    }
    if active.len() >= k || active.len() > 3 {
        blend_apply(slice, n, scalars);
        return;
    }
    let (values, deltas) = slice.split_at_mut(n);
    let mut deltas: &[f32] = deltas;
    match *active {
        [(i0, s0)] => {
            let o0 = usize::from(i0);
            if o0 < k {
                for v in values {
                    let (chunk, rest) = deltas.split_at(k);
                    deltas = rest;
                    *v += chunk[o0] * s0;
                }
            }
        }
        [(i0, s0), (i1, s1)] => {
            let (o0, o1) = (usize::from(i0), usize::from(i1));
            if o0 < k && o1 < k {
                for v in values {
                    let (chunk, rest) = deltas.split_at(k);
                    deltas = rest;
                    let mut sum = *v;
                    sum += chunk[o0] * s0;
                    sum += chunk[o1] * s1;
                    *v = sum;
                }
            }
        }
        [(i0, s0), (i1, s1), (i2, s2)] => {
            let (o0, o1, o2) = (usize::from(i0), usize::from(i1), usize::from(i2));
            if o0 < k && o1 < k && o2 < k {
                for v in values {
                    let (chunk, rest) = deltas.split_at(k);
                    deltas = rest;
                    let mut sum = *v;
                    sum += chunk[o0] * s0;
                    sum += chunk[o1] * s1;
                    sum += chunk[o2] * s2;
                    *v = sum;
                }
            }
        }
        _ => blend_apply(slice, n, scalars),
    }
}

/// Applies `blend` deltas to `n` values in-place over `scalars.len()`
/// regions, keeping exact left-to-right IEEE-754 multiply-then-add order.
/// O(n × k) for k regions.
#[inline(always)]
fn blend_apply(slice: &mut [f32], n: usize, scalars: &[f32]) {
    let k = scalars.len();
    let (values, deltas) = slice.split_at_mut(n);
    match k {
        1 => {
            let s0 = scalars[0];
            for (v, &d0) in values.iter_mut().zip(deltas.iter()) {
                *v += d0 * s0;
            }
        }
        2 => {
            let (s0, s1) = (scalars[0], scalars[1]);
            for (v, c) in values.iter_mut().zip(deltas.chunks_exact(2)) {
                if let &[d0, d1] = c {
                    let mut sum = *v;
                    sum += d0 * s0;
                    sum += d1 * s1;
                    *v = sum;
                }
            }
        }
        3 => {
            let (s0, s1, s2) = (scalars[0], scalars[1], scalars[2]);
            for (v, c) in values.iter_mut().zip(deltas.chunks_exact(3)) {
                if let &[d0, d1, d2] = c {
                    let mut sum = *v;
                    sum += d0 * s0;
                    sum += d1 * s1;
                    sum += d2 * s2;
                    *v = sum;
                }
            }
        }
        4 => {
            let (s0, s1, s2, s3) = (scalars[0], scalars[1], scalars[2], scalars[3]);
            for (v, c) in values.iter_mut().zip(deltas.chunks_exact(4)) {
                if let &[d0, d1, d2, d3] = c {
                    let mut sum = *v;
                    sum += d0 * s0;
                    sum += d1 * s1;
                    sum += d2 * s2;
                    sum += d3 * s3;
                    *v = sum;
                }
            }
        }
        5 => {
            let (s0, s1, s2, s3, s4) = (scalars[0], scalars[1], scalars[2], scalars[3], scalars[4]);
            for (v, c) in values.iter_mut().zip(deltas.chunks_exact(5)) {
                if let &[d0, d1, d2, d3, d4] = c {
                    let mut sum = *v;
                    sum += d0 * s0;
                    sum += d1 * s1;
                    sum += d2 * s2;
                    sum += d3 * s3;
                    sum += d4 * s4;
                    *v = sum;
                }
            }
        }
        6 => {
            let (s0, s1, s2, s3, s4, s5) = (
                scalars[0], scalars[1], scalars[2], scalars[3], scalars[4], scalars[5],
            );
            for (v, c) in values.iter_mut().zip(deltas.chunks_exact(6)) {
                if let &[d0, d1, d2, d3, d4, d5] = c {
                    let mut sum = *v;
                    sum += d0 * s0;
                    sum += d1 * s1;
                    sum += d2 * s2;
                    sum += d3 * s3;
                    sum += d4 * s4;
                    sum += d5 * s5;
                    *v = sum;
                }
            }
        }
        _ => blend_apply_many(values, deltas, scalars),
    }
}

/// General `blend` loop for more than 6 regions without integer division.
/// O(n × k) for n values and k regions.
#[cold]
#[inline(never)]
fn blend_apply_many(values: &mut [f32], mut deltas: &[f32], scalars: &[f32]) {
    let k = scalars.len();
    for value in values {
        if deltas.len() < k {
            break;
        }
        let (chunk, rest) = deltas.split_at(k);
        deltas = rest;
        let mut sum = *value;
        for (&delta, &scalar) in chunk.iter().zip(scalars) {
            sum += delta * scalar;
        }
        *value = sum;
    }
}

/// Removes the bottom operand from `values[..len]` and returns the new length.
/// O(s) for s operands.
#[inline(never)]
fn remove_first(values: &mut [f32], len: usize) -> usize {
    values.copy_within(1..len, 0);
    len - 1
}

/// Converts a 16.16 fixed-point operand (`255`) to `f32`. O(1).
#[cold]
#[inline(never)]
fn decode_fixed(bytes: [u8; 4]) -> f32 {
    i32::from_be_bytes(bytes) as f32 / 65536.0
}

/// Converts a non-1-byte `blend` operand count to `usize`, clamping negative
/// values to 0. O(1).
#[cold]
#[inline(never)]
fn blend_count_f32(raw: f32) -> usize {
    raw.max(0.0) as usize
}

/// Converts a `vsindex` operand to `u16`, clamping to `0..=65535`. O(1).
#[cold]
#[inline(never)]
fn vsindex_f32(raw: f32) -> u16 {
    raw.clamp(0.0, 65535.0) as u16
}

struct Machine<'s, 'p, 'h, 'b, S: CffSink> {
    source: &'s Source<'s>,
    pen: &'p mut S,
    hints: &'h mut Hints,
    hints_valid: bool,
    point: Point,
    open: bool,
    stems: usize,
    mask_len: usize,
    width_done: bool,
    /// The operators and operands counted.
    ops: u32,
    /// The work charged besides them: the work's at the start, the
    /// operands `blend` reads, and the charset entries `seac` may search.
    charged: u64,
    work_limit: u64,
    /// The most operators and operands that may be counted: [`MAX_OPS`],
    /// or what the work limit leaves past `charged`, whichever is less.
    cap: u32,
    local: Option<(Index, u32)>,
    vsindex: u16,
    /// The region count of the current `vsindex` loaded into
    /// `blend_scalars`, or `usize::MAX` if not yet loaded for `vsindex`.
    blend_k: usize,
    blend_active_k: usize,
    blend_scalars: &'b mut [f32; MAX_BLEND_REGIONS],
    blend_active: [(u16, f32); 4],
    /// The array of `put` and `get`, whose element i holds what the current
    /// charstring stored where bit i of `stored` is set.
    transient: &'b mut [f32; TRANSIENT],
    stored: u32,
    in_seac: bool,
    /// The bounds of the points drawn in the current charstring.
    bounds: Bounds,
}

impl<'s, 'p, 'h, 'b, S: CffSink> Machine<'s, 'p, 'h, 'b, S> {
    fn new(
        source: &'s Source<'s>,
        glyph: u16,
        pen: &'p mut S,
        hints: &'h mut Hints,
        blend_scalars: &'b mut [f32; MAX_BLEND_REGIONS],
        transient: &'b mut [f32; TRANSIENT],
        work: Work,
    ) -> Result<Self> {
        hints.clear();
        let mut machine = Machine {
            source,
            pen,
            hints,
            hints_valid: true,
            point: [0.0, 0.0],
            open: false,
            stems: 0,
            mask_len: 0,
            width_done: source.cff.cff2,
            ops: 0,
            charged: work.spent,
            work_limit: work.limit,
            cap: 0,
            local: None,
            vsindex: 0,
            blend_k: usize::MAX,
            blend_active_k: 0,
            blend_scalars,
            blend_active: [(0, 0.0); 4],
            transient,
            stored: 0,
            in_seac: false,
            bounds: Bounds::EMPTY,
        };
        machine.cap = machine.cap();
        machine.select(glyph)?;
        Ok(machine)
    }

    /// The work spent so far. O(1).
    fn work(&self) -> Work {
        Work {
            spent: self.charged.saturating_add(u64::from(self.ops)),
            limit: self.work_limit,
        }
    }

    /// The most operators and operands that may be counted. O(1).
    #[inline(always)]
    fn cap(&self) -> u32 {
        let left = self.work_limit.saturating_sub(self.charged);
        left.min(u64::from(MAX_OPS)) as u32
    }

    /// Takes the local subroutines and default `vsindex` of `glyph`'s font.
    /// O(log r) for r FDSelect ranges, O(1) for single-font CFF.
    fn select(&mut self, glyph: u16) -> Result<()> {
        let font = self.source.cff.font(self.source.data, glyph)?;
        let private = self.source.cff.fonts[font];
        self.local = private.subrs;
        self.vsindex = private.vsindex;
        self.blend_k = usize::MAX;
        Ok(())
    }

    /// Counts the operator or operand that passes a limit, recording the
    /// incremented count in `self.ops`. O(1).
    #[cold]
    #[inline(never)]
    fn count_past(&mut self, ops: u32) -> Error {
        self.ops = ops + 1;
        if self.charged.saturating_add(u64::from(self.ops)) > self.work_limit {
            return Error::Limit("outline work");
        }
        Error::Limit("charstring operations")
    }

    /// Charges `units` of work besides operators and operands, failing
    /// when that passes the limit. O(1).
    fn charge(&mut self, units: u64) -> Result<()> {
        self.charged = self.charged.saturating_add(units);
        self.cap = self.cap();
        if self.charged.saturating_add(u64::from(self.ops)) > self.work_limit {
            return Err(Error::Limit("outline work"));
        }
        Ok(())
    }

    /// Drops the width before the first stack-clearing operator of a CFF
    /// charstring, present when the operands are one more than `expected`
    /// allows, by parity when `pairs`, returning the updated stack length.
    /// O(s) when a width is dropped, O(1) after.
    #[inline(always)]
    fn width(
        &mut self,
        values: &mut [f32],
        stack_len: usize,
        expected: usize,
        pairs: bool,
    ) -> usize {
        if self.width_done {
            return stack_len;
        }
        self.width_done = true;
        let extra = if pairs {
            stack_len % 2 == 1
        } else {
            stack_len > expected
        };
        if extra && stack_len > 0 {
            remove_first(values, stack_len)
        } else {
            stack_len
        }
    }

    #[inline(always)]
    fn move_by(&mut self, dx: f32, dy: f32) {
        let x = self.point[0] + dx;
        let y = self.point[1] + dy;
        self.point = [x, y];
        self.bounds.grow(x, y);
        self.pen.move_to(x, y);
        self.open = true;
    }

    /// Opens a contour at the current point if none is open. O(1).
    #[inline(always)]
    fn ensure_open(&mut self) {
        if !self.open {
            self.open_contour();
        }
    }

    #[cold]
    #[inline(never)]
    fn open_contour(&mut self) {
        self.pen.move_to(self.point[0], self.point[1]);
        self.open = true;
    }

    /// Runs `f` on an open contour with local `point` and `bounds` copies
    /// written back once when `f` returns. O(1) beyond `f`.
    #[inline(always)]
    fn with_open_path(&mut self, f: impl FnOnce(&mut Point, &mut Bounds, &mut S)) {
        self.ensure_open();
        let mut point = self.point;
        let mut bounds = self.bounds;
        f(&mut point, &mut bounds, self.pen);
        self.point = point;
        self.bounds = bounds;
    }

    /// Emits a relative cubic curve, opening a contour if needed. O(1) for
    /// [`Pen`], O(min(s, limit)) for [`FlattenPen`] sampling s pieces.
    #[inline(always)]
    fn curve_by(&mut self, d: [f32; 6]) {
        self.with_open_path(|point, bounds, pen| emit_curve(point, bounds, pen, d));
    }

    #[inline(always)]
    fn close(&mut self) {
        if self.open {
            self.pen.close();
            self.open = false;
        }
    }

    /// Records the stems of the operands, horizontal ones for `hstem`.
    /// Clears the stack conceptually (caller resets `stack_len = 0`).
    /// O(s) for s operands.
    #[inline(never)]
    fn stems(&mut self, values: &mut [f32], stack_len: usize, horizontal: bool) {
        let stack_len = self.width(values, stack_len, 0, true);
        let pairs = stack_len / 2;
        let mut valid = self.hints_valid;
        if self.in_seac {
            for pair in values[..stack_len].chunks_exact(2) {
                let width = pair[1];
                if width < 0.0 && width != -20.0 && width != -21.0 {
                    valid = false;
                }
            }
        } else {
            let stems = &mut self.hints.stems;
            stems.reserve(pairs);
            let mut edge = 0.0;
            for pair in values[..stack_len].chunks_exact(2) {
                let position = edge + pair[0];
                let width = pair[1];
                edge = position + width;
                if width < 0.0 && width != -20.0 && width != -21.0 {
                    valid = false;
                }
                stems.push(Stem {
                    horizontal,
                    position,
                    width,
                });
            }
        }
        self.hints_valid = valid;
        self.stems += pairs;
        self.mask_len = self.stems.div_ceil(8);
    }

    /// Loads the region scalars of the item variation data `vsindex`
    /// selects into `self.blend_scalars` and compacts non-zero regions into
    /// `self.blend_active`, returning its total region count. A blend of
    /// `n` = 0 values reads no scalar: it only checks the data, and the
    /// scalars stay unloaded. O(1) for n = 0, otherwise O(k) for its k
    /// regions.
    #[cold]
    #[inline(never)]
    fn load_blend_scalars(&mut self, n: usize) -> Result<usize> {
        let store = self
            .source
            .store
            .ok_or(Error::Malformed("blend without a store"))?;
        let regions = store.data_regions(self.vsindex)?;
        if n == 0 {
            return Ok(0);
        }
        let count = regions.len() / 2;
        let mut active = 0usize;
        if count <= MAX_BLEND_REGIONS {
            for (region_i, (scalar, index)) in self
                .blend_scalars
                .iter_mut()
                .zip(regions.chunks_exact(2))
                .enumerate()
            {
                let index = usize::from(u16::from_be_bytes([index[0], index[1]]));
                let s = self.source.scalars.get(index).copied().unwrap_or(0.0);
                *scalar = s;
                if s != 0.0 {
                    if active < self.blend_active.len() {
                        self.blend_active[active] = (region_i as u16, s);
                    }
                    active += 1;
                }
            }
        }
        self.blend_k = count;
        self.blend_active_k = active;
        Ok(count)
    }

    /// Records the mask bytes for `hintmask` (19) or skips them for
    /// `cntrmask` (20) starting at `pos` within `end`, returning the updated
    /// offset. O(m) for m mask bytes.
    #[inline(always)]
    fn record_mask(&mut self, data: &[u8], b0: u8, pos: usize, end: usize) -> Result<usize> {
        let length = self.mask_len;
        if length > end - pos {
            return Err(Error::Malformed("hintmask truncated"));
        }
        if b0 == 19 && !self.in_seac && length <= MAX_STEMS / 8 {
            let bytes = copy_mask(&data[pos..pos + length]);
            self.hints.masks.push((self.pen.len(), bytes));
        }
        Ok(pos + length)
    }

    /// Handles `hintmask` (19) and `cntrmask` (20) when implied vstem operands
    /// or an unconsumed width precede the mask, returning the updated table
    /// offset. Caller resets `stack_len = 0`. O(s + m) for s implied vstem
    /// operands and m mask bytes.
    #[inline(never)]
    fn hintmask<const CFF2: bool>(
        &mut self,
        b0: u8,
        values: &mut [f32],
        stack_len: usize,
        pos: usize,
        end: usize,
    ) -> Result<usize> {
        if stack_len > 0 {
            self.stems(values, stack_len, false);
        }
        if !CFF2 {
            let _ = self.width(values, 0, 0, true);
        }
        self.record_mask(self.source.data, b0, pos, end)
    }

    /// Executes a `blend` operator of `n` values on `values[..stack_len]`,
    /// returning the updated `(stack_len, rem)`. O(1 + n × k) for k regions,
    /// each of the n × k deltas counted.
    #[inline(never)]
    fn do_blend(
        &mut self,
        values: &mut [f32],
        stack_len: usize,
        n: usize,
        mut rem: u32,
    ) -> Result<(usize, u32)> {
        let k = if self.blend_k != usize::MAX {
            self.blend_k
        } else {
            self.load_blend_scalars(n)?
        };
        if n > stack_len {
            return Err(Error::Malformed("blend operands"));
        }
        if k > MAX_BLEND_REGIONS {
            return if n == 0 {
                Ok((stack_len, rem))
            } else {
                Err(Error::Malformed("blend operands"))
            };
        }
        let total = n * (k + 1);
        if total > stack_len {
            return Err(Error::Malformed("blend operands"));
        }
        // Without regions a blend costs n but leaves the stack as it was.
        let charged = self.charged.saturating_add(total as u64);
        self.charged = charged;
        if charged > self.work_limit.saturating_sub(u64::from(MAX_OPS)) {
            let ops = self.cap - rem;
            if charged.saturating_add(u64::from(ops)) > self.work_limit {
                return Err(Error::Limit("outline work"));
            }
            let cap = self.cap();
            self.cap = cap;
            rem = cap.saturating_sub(ops);
        }
        let base = stack_len - total;
        if n > 0 && self.blend_active_k > 0 {
            if self.blend_active_k <= 3 && self.blend_active_k < k {
                blend_apply_sparse(
                    &mut values[base..stack_len],
                    n,
                    &self.blend_scalars[..k],
                    &self.blend_active[..self.blend_active_k],
                );
            } else {
                blend_apply(&mut values[base..stack_len], n, &self.blend_scalars[..k]);
            }
        }
        Ok((base + n, rem))
    }

    /// Resolves a local (`LOCAL = true`) or global (`LOCAL = false`)
    /// subroutine call at biased `raw_index` under `depth`, checking nesting
    /// depth, trying the 2-byte offset fast path when `use_fast` is true, and
    /// falling back to [`resolve_subr_range`] otherwise. O(1).
    #[inline(always)]
    fn call_subr<const LOCAL: bool>(
        &self,
        fast: &Subrs<'_>,
        data_len: usize,
        raw_index: i32,
        depth: usize,
        use_fast: bool,
    ) -> Result<(u32, u32)> {
        if depth >= MAX_SUBR_DEPTH as usize {
            return Err(Error::Limit("subroutine nesting"));
        }
        if use_fast {
            if let Some(range) = fast.range_fast(raw_index, data_len) {
                return Ok(range);
            }
        }
        let index = if LOCAL {
            self.local.as_ref().map(|(idx, _)| idx)
        } else {
            Some(&self.source.cff.global_subrs)
        };
        let (s, e) = resolve_subr_range(index, self.source.data, raw_index)?;
        Ok((s as u32, e as u32))
    }

    /// A path operator `op` (other than a move) over `args`. O(a) for [`Pen`],
    /// O(a + min(s, limit)) for [`FlattenPen`] sampling s curve pieces across
    /// its a operands.
    #[inline(never)]
    fn path(&mut self, op: u8, args: &[f32]) {
        match op {
            5 => {
                if args.len() >= 2 {
                    self.with_open_path(|point, bounds, pen| {
                        for pair in args.chunks_exact(2) {
                            emit_line(point, bounds, pen, pair[0], pair[1]);
                        }
                    });
                }
            }
            6 | 7 => {
                if !args.is_empty() {
                    self.with_open_path(|point, bounds, pen| {
                        let mut horizontal = op == 6;
                        for &d in args {
                            if horizontal {
                                emit_line(point, bounds, pen, d, 0.0);
                            } else {
                                emit_line(point, bounds, pen, 0.0, d);
                            }
                            horizontal = !horizontal;
                        }
                    });
                }
            }
            8 => {
                if args.len() >= 6 {
                    self.with_open_path(|point, bounds, pen| {
                        for six in args.chunks_exact(6) {
                            emit_curve(point, bounds, pen, six.try_into().expect("six"));
                        }
                    });
                }
            }
            24 => {
                if args.len() >= 8 {
                    self.with_open_path(|point, bounds, pen| {
                        let curves = (args.len() - 2) / 6;
                        for six in args[..curves * 6].chunks_exact(6) {
                            emit_curve(point, bounds, pen, six.try_into().expect("six"));
                        }
                        let rest = &args[curves * 6..];
                        emit_line(point, bounds, pen, rest[0], rest[1]);
                    });
                }
            }
            25 => {
                if args.len() >= 8 {
                    self.with_open_path(|point, bounds, pen| {
                        let lines = (args.len() - 6) / 2;
                        for pair in args[..lines * 2].chunks_exact(2) {
                            emit_line(point, bounds, pen, pair[0], pair[1]);
                        }
                        let six = &args[lines * 2..lines * 2 + 6];
                        emit_curve(point, bounds, pen, six.try_into().expect("six"));
                    });
                }
            }
            26 | 27 => {
                // vvcurveto: dx1? {dya dxb dyb dyc}+; hhcurveto: dy1?
                // {dxa dxb dyb dxc}+.
                let mut args = args;
                let mut first = 0.0;
                if args.len() % 4 == 1 {
                    first = args[0];
                    args = &args[1..];
                }
                if args.len() >= 4 {
                    self.with_open_path(|point, bounds, pen| {
                        for four in args.chunks_exact(4) {
                            let d = if op == 26 {
                                [first, four[0], four[1], four[2], 0.0, four[3]]
                            } else {
                                [four[0], first, four[1], four[2], four[3], 0.0]
                            };
                            emit_curve(point, bounds, pen, d);
                            first = 0.0;
                        }
                    });
                }
            }
            _ => {
                // 30 and 31: curves alternating between starting vertical
                // and horizontal; the last may take a fifth operand.
                if args.len() >= 4 {
                    self.with_open_path(|point, bounds, pen| {
                        let mut horizontal = op == 31;
                        let mut index = 0;
                        while index + 4 <= args.len() {
                            let a = &args[index..index + 4];
                            let last = if args.len() - index == 5 {
                                args[index + 4]
                            } else {
                                0.0
                            };
                            let d = if horizontal {
                                [a[0], 0.0, a[1], a[2], last, a[3]]
                            } else {
                                [0.0, a[0], a[1], a[2], a[3], last]
                            };
                            emit_curve(point, bounds, pen, d);
                            horizontal = !horizontal;
                            index += 4;
                        }
                    });
                }
            }
        }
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

    /// The escaped operator `12 op` over `s`, its operands: a flex as its
    /// two curves. O(1) for [`Pen`], O(min(p, limit)) for [`FlattenPen`]
    /// sampling p curve pieces.
    #[cold]
    #[inline(never)]
    fn escape(&mut self, op: u8, s: &[f32]) -> Result<()> {
        match (op, s.len()) {
            (35, 13) => {
                self.curve_by(s[0..6].try_into().expect("six"));
                self.curve_by(s[6..12].try_into().expect("six"));
            }
            (34, 7) => {
                self.curve_by([s[0], 0.0, s[1], s[2], s[3], 0.0]);
                self.curve_by([s[4], 0.0, s[5], -s[2], s[6], 0.0]);
            }
            (36, 9) => {
                self.curve_by([s[0], s[1], s[2], s[3], s[4], 0.0]);
                let dy6 = -(s[1] + s[3] + s[7]);
                self.curve_by([s[5], 0.0, s[6], s[7], s[8], dy6]);
            }
            (37, 11) => {
                let dx: f32 = s[0..10].iter().step_by(2).sum();
                let dy: f32 = s[1..10].iter().step_by(2).sum();
                self.curve_by(s[0..6].try_into().expect("six"));
                let (dx6, dy6) = if dx.abs() > dy.abs() {
                    (s[10], -dy)
                } else {
                    (-dx, s[10])
                };
                self.curve_by([s[6], s[7], s[8], s[9], dx6, dy6]);
            }
            (34..=37, _) => return Err(Error::Malformed("flex operands")),
            _ => return Err(Error::Unsupported("charstring operator")),
        }
        Ok(())
    }

    /// Runs the charstring at `data[pos..end]` and the subroutines it calls,
    /// specialised for CFF vs CFF2. Keeping the cursor as `(pos, end)` offsets
    /// into the whole table lets even short subroutines decode one-byte number
    /// runs in one fixed 8-byte SIMD step whenever
    /// `pos < data.len().saturating_sub(7)`, `stack_len <= stack_cap - 8`, and
    /// `rem >= 9`. O(min(o + w, limit)) for [`Pen`], O(min(o + w, limit) +
    /// min(s, flatten_limit)) for [`FlattenPen`] sampling s points.
    #[inline(never)]
    fn run_inner<const CFF2: bool>(
        &mut self,
        values: &mut [f32; CFF2_STACK + 8],
        pos: usize,
        end: usize,
    ) -> Result<()> {
        let data = self.source.data;
        if data.len() > u32::MAX as usize {
            return Err(TRUNCATED);
        }
        let data_len = data.len();
        let mut pos = pos as u32;
        let mut end = end as u32;
        let stack_cap: usize = if CFF2 { CFF2_STACK } else { CFF_STACK };
        let safe_stack: usize = stack_cap - 8;
        let mut frames = [(0u32, 0u32); 16];
        let mut depth = 0usize;
        let mut stack_len = 0usize;
        let mut rem = self.cap.saturating_sub(self.ops);
        let local_subrs = Subrs::new(self.local.as_ref().map(|(idx, _)| idx), data);
        let global_subrs = Subrs::new((!CFF2).then_some(&self.source.cff.global_subrs), data);
        let truncated = Error::Malformed("charstring truncated");

        let result: Result<()> = 'run: loop {
            if pos >= end {
                // The charstring ran out: a subroutine returns.
                if depth == 0 {
                    break 'run Ok(());
                }
                depth -= 1;
                (pos, end) = frames[depth & 15];
                continue;
            }
            let pos_u = pos as usize;
            let b0 = if let Some(chunk) = (stack_len <= safe_stack && rem >= 9)
                .then(|| pos_u.checked_add(8).and_then(|hi| data.get(pos_u..hi)))
                .flatten()
            {
                let chunk: &[u8; 8] = chunk.try_into().expect("8");
                if !CFF2 && chunk[0].wrapping_sub(32) >= 215 {
                    rem -= 1;
                    pos += 1;
                    chunk[0]
                } else {
                    let dst: &mut [f32; 8] = (&mut values[stack_len..stack_len + 8])
                        .try_into()
                        .expect("8");
                    let decoded = crate::simd::cff_decode_1b_8(chunk, dst);
                    let left = (end - pos) as usize;
                    if decoded < left {
                        if decoded < 8 {
                            rem -= (decoded + 1) as u32;
                            pos += (decoded + 1) as u32;
                            let stopped = chunk[decoded];
                            if decoded > 0 {
                                let prev = chunk[decoded - 1];
                                if stopped == 10 || (!CFF2 && stopped == 29) {
                                    stack_len += decoded - 1;
                                    let raw = i32::from(prev) - 139;
                                    let range = if stopped == 10 {
                                        self.call_subr::<true>(
                                            &local_subrs,
                                            data_len,
                                            raw,
                                            depth,
                                            true,
                                        )
                                    } else {
                                        self.call_subr::<false>(
                                            &global_subrs,
                                            data_len,
                                            raw,
                                            depth,
                                            true,
                                        )
                                    };
                                    match range {
                                        Ok((s, e)) => {
                                            frames[depth & 15] = (pos, end);
                                            depth += 1;
                                            (pos, end) = (s, e);
                                            continue 'run;
                                        }
                                        Err(e) => break 'run Err(e),
                                    }
                                }
                                if CFF2 && stopped == 16 {
                                    stack_len += decoded - 1;
                                    let blend_n = (i32::from(prev) - 139).max(0) as usize;
                                    match self.do_blend(values, stack_len, blend_n, rem) {
                                        Ok((new_len, new_rem)) => {
                                            stack_len = new_len;
                                            rem = new_rem;
                                        }
                                        Err(e) => break 'run Err(e),
                                    }
                                    continue 'run;
                                }
                                stack_len += decoded;
                            }
                            stopped
                        } else {
                            rem -= 8;
                            stack_len += 8;
                            pos += 8;
                            continue 'run;
                        }
                    } else {
                        // Run reached `end` of the current charstring or subroutine.
                        rem -= left as u32;
                        stack_len += left;
                        if depth == 0 {
                            break 'run Ok(());
                        }
                        depth -= 1;
                        (pos, end) = frames[depth & 15];
                        continue 'run;
                    }
                }
            } else {
                if rem == 0 {
                    return Err(self.count_past(self.cap));
                }
                rem -= 1;
                let first = data[pos_u];
                pos += 1;
                if first.wrapping_sub(32) < 215 {
                    if stack_len >= stack_cap {
                        break 'run Err(Error::Limit("charstring operand stack"));
                    }
                    values[stack_len] = (i32::from(first) - 139) as f32;
                    stack_len += 1;
                    continue 'run;
                }
                first
            };

            match b0 {
                247..=254 => {
                    if pos >= end {
                        break 'run Err(truncated);
                    }
                    let b1 = data[pos as usize];
                    pos += 1;
                    if stack_len >= stack_cap {
                        break 'run Err(Error::Limit("charstring operand stack"));
                    }
                    let mag = ((i32::from(b0) - 247) & 3) * 256 + i32::from(b1) + 108;
                    let value = if b0 < 251 { mag } else { -mag };
                    values[stack_len] = value as f32;
                    stack_len += 1;
                }
                28 => {
                    if end - pos < 2 {
                        break 'run Err(truncated);
                    }
                    let at = pos as usize;
                    let hi = data[at];
                    let lo = data[at + 1];
                    pos += 2;
                    if stack_len >= stack_cap {
                        break 'run Err(Error::Limit("charstring operand stack"));
                    }
                    values[stack_len] = f32::from(i16::from_be_bytes([hi, lo]));
                    stack_len += 1;
                }
                255 => {
                    if end - pos < 4 {
                        break 'run Err(truncated);
                    }
                    let at = pos as usize;
                    let bytes = [data[at], data[at + 1], data[at + 2], data[at + 3]];
                    pos += 4;
                    if stack_len >= stack_cap {
                        break 'run Err(Error::Limit("charstring operand stack"));
                    }
                    values[stack_len] = decode_fixed(bytes);
                    stack_len += 1;
                }
                10 | 29 => {
                    if stack_len == 0 {
                        break 'run Err(Error::Malformed("callsubr without an index"));
                    }
                    stack_len -= 1;
                    let raw = values[stack_len] as i32;
                    let range = if b0 == 10 {
                        self.call_subr::<true>(&local_subrs, data_len, raw, depth, !CFF2)
                    } else {
                        self.call_subr::<false>(&global_subrs, data_len, raw, depth, !CFF2)
                    };
                    match range {
                        Ok((s, e)) => {
                            frames[depth & 15] = (pos, end);
                            depth += 1;
                            (pos, end) = (s, e);
                        }
                        Err(e) => break 'run Err(e),
                    }
                }
                16 if CFF2 => {
                    if stack_len == 0 {
                        break 'run Err(Error::Malformed("blend without a count"));
                    }
                    stack_len -= 1;
                    let n = blend_count_f32(values[stack_len]);
                    match self.do_blend(values, stack_len, n, rem) {
                        Ok((new_len, new_rem)) => {
                            stack_len = new_len;
                            rem = new_rem;
                        }
                        Err(e) => break 'run Err(e),
                    }
                }
                5..=8 | 24..=27 | 30 | 31 => {
                    self.path(b0, &values[..stack_len]);
                    stack_len = 0;
                }
                21 => {
                    if !CFF2 {
                        stack_len = self.width(values, stack_len, 2, false);
                    }
                    if stack_len < 2 {
                        break 'run Err(Error::Malformed("charstring operands"));
                    }
                    let dx = values[stack_len - 2];
                    let dy = values[stack_len - 1];
                    self.move_by(dx, dy);
                    stack_len = 0;
                }
                22 | 4 => {
                    if !CFF2 {
                        stack_len = self.width(values, stack_len, 1, false);
                    }
                    if stack_len < 1 {
                        break 'run Err(Error::Malformed("charstring operands"));
                    }
                    let d = values[stack_len - 1];
                    if b0 == 22 {
                        self.move_by(d, 0.0);
                    } else {
                        self.move_by(0.0, d);
                    }
                    stack_len = 0;
                }
                11 => {
                    if CFF2 {
                        break 'run Err(Error::Malformed("return in CFF2"));
                    }
                    if depth == 0 {
                        break 'run Ok(());
                    }
                    depth -= 1;
                    (pos, end) = frames[depth & 15];
                }
                14 => {
                    if CFF2 {
                        break 'run Err(Error::Malformed("endchar in CFF2"));
                    }
                    // A width before endchar makes one or five operands.
                    if !self.width_done {
                        self.width_done = true;
                        if matches!(stack_len, 1 | 5) {
                            stack_len = remove_first(values, stack_len);
                        }
                    }
                    if stack_len == 4 {
                        self.ops = self.cap - rem;
                        let args: [f32; 4] = values[..4].try_into().expect("4");
                        self.seac(values, args)?;
                        self.close();
                        return Ok(());
                    }
                    self.close();
                    break 'run Ok(());
                }
                1 | 18 => {
                    self.stems(values, stack_len, true);
                    stack_len = 0;
                }
                3 | 23 => {
                    self.stems(values, stack_len, false);
                    stack_len = 0;
                }
                19 | 20 => {
                    let next = if stack_len == 0 && self.width_done {
                        self.record_mask(data, b0, pos as usize, end as usize)
                    } else {
                        self.hintmask::<CFF2>(b0, values, stack_len, pos as usize, end as usize)
                    };
                    pos = match next {
                        Ok(next) => next as u32,
                        Err(e) => break 'run Err(e),
                    };
                    stack_len = 0;
                }
                15 if CFF2 => {
                    if stack_len < 1 {
                        break 'run Err(Error::Malformed("charstring operands"));
                    }
                    self.vsindex = vsindex_f32(values[stack_len - 1]);
                    self.blend_k = usize::MAX;
                    stack_len = 0;
                }
                12 => {
                    if pos >= end {
                        break 'run Err(truncated);
                    }
                    let b1 = data[pos as usize];
                    pos += 1;
                    // `dotsection` does nothing; in CFF it leaves its
                    // operands to the next operator, so a `seac` endchar
                    // after it composes, and in CFF2 it clears them, as in
                    // HarfBuzz. TN 5177 marks it as clearing the stack.
                    if b1 == 0 {
                        if CFF2 {
                            stack_len = 0;
                        }
                    } else if !CFF2 && b1 < 34 {
                        stack_len = match self.calculate(b1, values, stack_len) {
                            Ok(len) => len,
                            Err(e) => break 'run Err(e),
                        };
                    } else {
                        if let Err(e) = self.escape(b1, &values[..stack_len]) {
                            break 'run Err(e);
                        }
                        stack_len = 0;
                    }
                }
                _ => break 'run Err(Error::Malformed("charstring operator")),
            }
        };
        self.ops = self.cap - rem;
        result
    }

    /// `seac`: the base glyph of Standard Encoding code `bchar`, then the
    /// accent of `achar` moved by (adx, ady), from the operands adx, ady,
    /// bchar, achar; a seac inside a seac fails, as in HarfBuzz. O(g + o)
    /// for the charset's g glyphs, which its two lookups may search, and
    /// the o operations of the two components.
    #[cold]
    #[inline(never)]
    fn seac(
        &mut self,
        values: &mut [f32; CFF2_STACK + 8],
        [adx, ady, bchar, achar]: [f32; 4],
    ) -> Result<()> {
        if self.in_seac {
            return Err(Error::Malformed("seac within seac"));
        }
        // Each glyph lookup may scan the whole charset.
        self.charge(2 * u64::from(self.source.cff.charstrings.count))?;
        let code = |value: f32| -> Result<u16> {
            let sid = standard_sid(value.clamp(0.0, 255.0) as u8);
            let glyph = self.source.cff.glyph_of_sid(self.source.data, sid);
            match glyph {
                Some(glyph) if glyph != 0 => Ok(glyph),
                _ => Err(Error::Malformed("seac glyph")),
            }
        };
        let (base, accent) = (code(bchar)?, code(achar)?);
        self.close();
        let saved = (
            self.local,
            self.vsindex,
            self.width_done,
            self.stems,
            self.mask_len,
        );
        let mut merged = self.bounds;
        self.in_seac = true;
        for (glyph, offset) in [(base, [0.0, 0.0]), (accent, [adx, ady])] {
            self.select(glyph)?;
            self.point = [0.0, 0.0];
            self.width_done = false;
            self.stems = 0;
            self.mask_len = 0;
            self.stored = 0;
            self.bounds = Bounds::EMPTY;
            self.pen.set_offset(offset);
            let (pos, end) = self.source.cff.charstring_range(self.source.data, glyph)?;
            self.run_inner::<false>(values, pos, end)?;
            self.close();
            if let Some([x0, y0, x1, y1]) = self.bounds.get() {
                let [ox, oy] = offset;
                merged.grow(x0 + ox, y0 + oy);
                merged.grow(x1 + ox, y1 + oy);
            }
        }
        self.bounds = merged;
        self.pen.set_offset([0.0, 0.0]);
        (
            self.local,
            self.vsindex,
            self.width_done,
            self.stems,
            self.mask_len,
        ) = saved;
        self.in_seac = false;
        Ok(())
    }
}

#[cfg(test)]
pub mod tests {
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
    fn n(value: i32) -> Vec<u8> {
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
        // 6 items, 7 in each component, and two searches of 40 entries.
        assert_eq!(work(&table, false, 1), 6 + 2 * 7 + 2 * 40);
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
        assert_eq!(work(&table, false, 1), 4 + 1 + 2 * 40);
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
            scratch.blend_scalars.fill(f32::NAN);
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
            let read = scratch.blend_scalars.iter().filter(|s| !s.is_nan());
            (loaded.map(|_| ()), work.spent, read.count())
        };
        assert_eq!(load(0), (Ok(()), 4, 0));
        assert_eq!(load(1), (Ok(()), 2 + 512 + 2 + 512, 511));
        assert_eq!(
            load(2),
            (Err(Error::Malformed("vsindex past the store")), 4, 0)
        );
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
        assert_eq!(
            run(&table, false, 1, &[]).map(|_| ()),
            Err(Error::Malformed("subroutine number"))
        );
        assert_eq!(
            run(&table, false, 2, &[]).map(|_| ()),
            Err(Error::Malformed("INDEX object past its count"))
        );
    }
}

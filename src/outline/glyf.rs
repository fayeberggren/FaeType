//! TrueType `glyf` outlines: simple glyphs from their flag, x, and y
//! streams, composites resolved recursively under HarfBuzz's limits
//! (`hb-limits.hh`, `OT/glyf/Glyph.hh`), and `gvar` deltas applied to each
//! glyph's points, a composite's points being its component offsets, with
//! the four phantom points that carry its metrics.
//!
//! A load counts its work as it goes ([`Work`]) and fails once that passes
//! the caller's limit, before the work it would do: each glyph visited,
//! each component record, contour end, and point read, each point a
//! component's placement moves, and the `gvar` work of every visit.
//!
//! A composite places each component by its 2 × 2 transform and its
//! offset, the offset scaled only under `SCALED_COMPONENT_OFFSET`, or for
//! a point-matched component (`ARGS_ARE_XY_VALUES` clear) so that the
//! component's point lands on the composite's point of the given number,
//! counted from the composite's first point, as FreeType and fontTools
//! count it. A component naming a glyph already on its path is skipped,
//! as HarfBuzz's decycler skips it. `USE_MY_METRICS` gives the composite
//! the component's phantom points. The outline is drawn moved so its left
//! phantom point lies at x = 0, as HarfBuzz draws it, which places a glyph
//! whose `hmtx` bearing differs from its x minimum, or whose deltas move
//! that point, at its bearing. Instructions are skipped by their length.
//!
//! A simple glyph without variations is drawn as its points decode, its
//! coordinates' sums drawn as they are under the identity transform when
//! they all lie within the pen's limit, as mapping them would leave them.

use super::super::flatten::{Flattener, Polygons};
use super::super::tables::glyf::{self, Loca};
use super::super::tables::gvar::Gvar;
use super::super::tables::metrics::Metrics;
use super::super::tables::{Error, Reader, Result, TRUNCATED};
use super::variation::{self, Deltas};
use super::{Command, FlattenMap, Info, Kind, Mapping, Pen, Point, Work, clamp_finite};

/// The deepest composite nesting.
pub const MAX_DEPTH: u32 = 16;
/// The most components of one composite.
pub const MAX_COMPONENTS: usize = 256;
/// The most glyphs one top-level glyph may visit
/// (`HB_MAX_GRAPH_EDGE_COUNT`).
pub const MAX_VISITS: u32 = 16_384;
/// The most points one top-level glyph may have (`HB_GLYF_MAX_POINTS`).
pub const MAX_POINTS: usize = 200_000;

const ON_CURVE: u8 = 0x01;
const X_SHORT: u8 = 0x02;
const Y_SHORT: u8 = 0x04;
const REPEAT: u8 = 0x08;
/// A byte of 1 in each lane of a word.
const LANES: u64 = 0x0101_0101_0101_0101;
/// [`REPEAT`] in each byte of a word.
const REPEATS: u64 = REPEAT as u64 * LANES;
const X_SAME_OR_POSITIVE: u8 = 0x10;
const Y_SAME_OR_POSITIVE: u8 = 0x20;
const OVERLAP_SIMPLE: u8 = 0x40;

const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
const ARGS_ARE_XY_VALUES: u16 = 0x0002;
const WE_HAVE_A_SCALE: u16 = 0x0008;
const MORE_COMPONENTS: u16 = 0x0020;
const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
const USE_MY_METRICS: u16 = 0x0200;
const OVERLAP_COMPOUND: u16 = 0x0400;
const SCALED_COMPONENT_OFFSET: u16 = 0x0800;
const UNSCALED_COMPONENT_OFFSET: u16 = 0x1000;

/// The tables a `glyf` outline reads.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub glyf: &'a [u8],
    pub loca: Loca<'a>,
    pub hmtx: Metrics<'a>,
    pub vmtx: Option<Metrics<'a>>,
    /// The ascender and descender that stand in for `vmtx`.
    pub vertical: (i16, i16),
    pub gvar: Option<Gvar<'a>>,
}

/// The buffers outline loads reuse.
#[derive(Debug, Default)]
pub struct Scratch {
    /// The loaded glyph's points and its contours' exclusive ends; the
    /// points also hold a contour drawn as it decodes that starts off its
    /// curve.
    points: Vec<Point>,
    ends: Vec<usize>,
    /// Each loaded point's flag byte at its point's index, whose
    /// `ON_CURVE` bit drawing reads. Past the flags [`read_flags`] wrote
    /// last lie at least eight bytes of room for its eight-byte stores;
    /// the buffer keeps its length from load to load, so it fills only
    /// as it grows.
    flags: Vec<u8>,
    /// A composite's own points, its component offsets, or an empty
    /// glyph's none, with its phantom points, before deltas.
    own: Vec<Point>,
    /// The exclusive contour ends of the simple glyph last read, or of
    /// the composite being varied, counted from its first point.
    own_ends: Vec<usize>,
    deltas: Deltas,
    /// The glyphs on the path to the one being loaded.
    path: Vec<u16>,
}

/// A component record.
#[derive(Clone, Copy, Debug)]
struct Component {
    flags: u16,
    glyph: u16,
    /// The offset, or the two point numbers of a point-matched component.
    args: [i32; 2],
    matrix: [f32; 4],
}

/// What a load counts against the limits.
struct Budget {
    visits: u32,
    overlap: bool,
    components: u32,
    work: Work,
}

impl Budget {
    fn new(work: Work) -> Budget {
        Budget {
            visits: 0,
            overlap: false,
            components: 0,
            work,
        }
    }

    /// What the load reports of its outline.
    fn info(&self) -> Info {
        Info {
            kind: Kind::Glyf {
                components: self.components,
            },
            overlap_flag: self.overlap,
        }
    }
}

/// Draws `glyph` at normalized `coords` into `pen`, its left phantom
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
) -> Result<Info> {
    let mut budget = Budget::new(*work);
    let drawn = draw_glyph(source, glyph, coords, scratch, pen, &mut budget);
    *work = budget.work;
    drawn.map(|()| budget.info())
}

/// Decodes `glyph` at normalized `coords` and streams its mapped contours
/// straight into `polygons` within `flatten_limit` sampled points without
/// buffering [`Command`]s. Returns `(result, finished)` where `finished` is
/// `None` if flattening exceeded `flatten_limit`. O(min(w, limit)) for its w
/// outline work units, plus flattening's O(min(s, flatten_limit)).
#[allow(clippy::too_many_arguments)]
pub(crate) fn outline_flatten(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    map: FlattenMap,
    polygons: &mut Polygons,
    flatten_limit: usize,
    work: &mut Work,
) -> (Result<Info>, Option<usize>) {
    let mut budget = Budget::new(*work);
    let mut flattener = Flattener::new(polygons, flatten_limit);
    let drawn = draw_glyph_flatten(
        source,
        glyph,
        coords,
        scratch,
        map,
        &mut flattener,
        &mut budget,
    );
    *work = budget.work;
    (drawn.map(|()| budget.info()), flattener.finish())
}

/// Direct-flattening counterpart of [`draw_glyph`]: streams simple unvaried
/// glyphs directly from their coordinate streams into `flattener`, and loads
/// composite or varied glyphs before streaming their contours. O(min(w, limit)).
fn draw_glyph_flatten(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    map: FlattenMap,
    flattener: &mut Flattener,
    budget: &mut Budget,
) -> Result<()> {
    let (data, tail) = visit_with_tail(source, glyph, budget)?;
    if let Some(data) = data.filter(|data| data.contours >= 0 && !varies(source, coords)) {
        let (streams_at, x_size, y_size, count, contours) =
            read_simple_at(&data, 0, scratch, budget)?;
        if count == 0 {
            return Ok(());
        }
        let streams = &data.body[streams_at..streams_at + x_size + y_size];
        let window: Option<&[u8; 257]> = if x_size + y_size <= 255 {
            tail.get(streams_at..streams_at + 257)
                .and_then(|slice| slice.try_into().ok())
        } else {
            None
        };
        let left = i32::from(data.bounds[0]) - i32::from(source.hmtx.bearing(glyph));
        let flags = &scratch.flags[..count];
        let ends = &scratch.own_ends[..contours];
        if let (Some(buf), Some(units)) = (window, map.premult_units) {
            draw_streams_window_flatten_fast(
                buf,
                x_size as u8,
                -left,
                flags,
                ends,
                &mut scratch.points,
                units,
                map.limit(),
                flattener,
            );
        } else {
            draw_streams_flatten_general(
                (streams, x_size),
                window,
                -left,
                flags,
                ends,
                &mut scratch.points,
                map,
                flattener,
            );
        }
        return Ok(());
    }
    draw_complex_flatten(source, glyph, data, coords, scratch, map, flattener, budget)
}

/// Cold direct-flattening path of [`draw_glyph_flatten`] for empty, composite,
/// or varied glyphs. O(min(w, limit)).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_complex_flatten(
    source: &Source,
    glyph: u16,
    data: Option<glyf::Glyph>,
    coords: &[i32],
    scratch: &mut Scratch,
    map: FlattenMap,
    flattener: &mut Flattener,
    budget: &mut Budget,
) -> Result<()> {
    scratch.points.clear();
    scratch.ends.clear();
    scratch.path.clear();
    let phantoms = load_data(source, glyph, data, coords, 0, scratch, budget)?;
    let shift = -phantoms[0][0];
    if shift != 0.0 {
        for point in &mut scratch.points {
            point[0] += shift;
        }
    }
    let flags = &scratch.flags[..scratch.points.len()];
    let mut emit = GeneralFlattenEmit { flattener, map };
    let mut begin = 0;
    for &end in &scratch.ends {
        let (contour, on) = (&scratch.points[begin..end], &flags[begin..end]);
        begin = end;
        draw_contour_flatten(contour, on, &mut emit);
    }
    Ok(())
}

/// `f32` values of `0u8..=255u8` so `Sum for f32` adds or subtracts a
/// short delta in one memory-operand instruction without integer-to-float
/// conversion (and without SSE's dependency-breaking `xorps` on v2).
const BYTE_F32: [f32; 256] = {
    let mut table = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = i as f32;
        i += 1;
    }
    table
};

/// Draws `glyph` into `pen`: a simple glyph without variations as it
/// decodes its points ([`draw_decoded`]), any other from the points its
/// tree loads ([`draw_loaded`]). O(min(w, limit)).
fn draw_glyph(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    pen: &mut Pen,
    budget: &mut Budget,
) -> Result<()> {
    let (data, tail) = visit_with_tail(source, glyph, budget)?;
    if let Some(data) = data.filter(|data| data.contours >= 0 && !varies(source, coords)) {
        let (streams_at, x_size, y_size, count, contours) =
            read_simple_at(&data, 0, scratch, budget)?;
        let streams = &data.body[streams_at..streams_at + x_size + y_size];
        let window: Option<&[u8; 257]> = if x_size + y_size <= 255 {
            tail.get(streams_at..streams_at + 257)
                .and_then(|slice| slice.try_into().ok())
        } else {
            None
        };
        // Each point moves to the left phantom point before the pen maps
        // it, so implied points lie midway between the moved points.
        let left = i32::from(data.bounds[0]) - i32::from(source.hmtx.bearing(glyph));
        draw_decoded(
            (streams, x_size),
            window,
            -left,
            &scratch.flags[..count],
            &scratch.own_ends[..contours],
            &mut scratch.points,
            pen,
        );
        return Ok(());
    }
    draw_complex(source, glyph, data, coords, scratch, pen, budget)
}

/// Cold path of [`draw_glyph`] for empty, composite, or varied glyphs.
/// O(min(w, limit)).
#[inline(never)]
fn draw_complex(
    source: &Source,
    glyph: u16,
    data: Option<glyf::Glyph>,
    coords: &[i32],
    scratch: &mut Scratch,
    pen: &mut Pen,
    budget: &mut Budget,
) -> Result<()> {
    scratch.points.clear();
    scratch.ends.clear();
    scratch.path.clear();
    let phantoms = load_data(source, glyph, data, coords, 0, scratch, budget)?;
    let shift = -phantoms[0][0];
    if shift != 0.0 {
        for point in &mut scratch.points {
            point[0] += shift;
        }
    }
    let flags = &scratch.flags[..scratch.points.len()];
    draw_loaded(&scratch.points, flags, &scratch.ends, pen);
    Ok(())
}

/// The phantom points of `glyph` at `coords`, whose first two give its
/// horizontal advance and the last two its vertical one, loaded within
/// `work`'s limit, which its spending joins. O(min(w, limit)) for its w
/// work units.
pub fn phantoms(
    source: &Source,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    work: &mut Work,
) -> Result<[Point; 4]> {
    scratch.points.clear();
    scratch.ends.clear();
    scratch.path.clear();
    let mut budget = Budget::new(*work);
    let loaded = load_glyph(source, glyph, coords, 0, scratch, &mut budget);
    *work = budget.work;
    loaded
}

/// The default phantom points of `glyph`, whose x min is `x_min` and y max
/// `y_max`. O(1).
fn default_phantoms(source: &Source, glyph: u16, x_min: f32, y_max: f32) -> [Point; 4] {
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

/// Whether a glyph's points take `gvar` deltas at `coords`. O(a) for a
/// axes.
fn varies(source: &Source, coords: &[i32]) -> bool {
    source.gvar.is_some() && coords.iter().any(|&coord| coord != 0)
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
    let Some(gvar) = source.gvar.filter(|_| varies(source, coords)) else {
        return Ok(());
    };
    variation::gvar(&gvar, glyph, coords, points, ends, deltas, &mut budget.work)?;
    for (point, delta) in points.iter_mut().zip(&deltas.total) {
        point[0] += delta[0];
        point[1] += delta[1];
    }
    Ok(())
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
    let data = visit(source, glyph, budget)?;
    load_data(source, glyph, data, coords, depth, scratch, budget)
}

/// Counts a visit to `glyph` and reads its header, `None` for an empty
/// glyph. O(1).
fn visit<'a>(
    source: &Source<'a>,
    glyph: u16,
    budget: &mut Budget,
) -> Result<Option<glyf::Glyph<'a>>> {
    budget.visits += 1;
    budget.work.charge(1)?;
    if budget.visits > MAX_VISITS {
        return Err(Error::Limit("glyphs visited"));
    }
    glyf::glyph(source.glyf, &source.loca, glyph)
}

/// Counts a visit to `glyph` and returns its header together with the
/// slice of `source.glyf` starting at its body (empty for an empty glyph),
/// so a small glyph's coordinate streams can borrow a 257-byte window
/// directly from the table without copying. O(1).
#[inline(always)]
fn visit_with_tail<'a>(
    source: &Source<'a>,
    glyph: u16,
    budget: &mut Budget,
) -> Result<(Option<glyf::Glyph<'a>>, &'a [u8])> {
    budget.visits += 1;
    budget.work.charge(1)?;
    if budget.visits > MAX_VISITS {
        return Err(Error::Limit("glyphs visited"));
    }
    let range = source.loca.range(glyph)?;
    if range.is_empty() {
        return Ok((None, &[]));
    }
    let data = source.glyf.get(range.clone()).ok_or(TRUNCATED)?;
    let (Some(header), Some(body)) = (data.get(..10), data.get(10..)) else {
        return Err(TRUNCATED);
    };
    let field = |at: usize| i16::from_be_bytes([header[at], header[at + 1]]);
    let parsed = glyf::Glyph {
        contours: field(0),
        bounds: [field(2), field(4), field(6), field(8)],
        body,
    };
    let tail = &source.glyf[range.start + 10..];
    Ok((Some(parsed), tail))
}

/// [`load_glyph`] of `glyph` from its header `data`, read by [`visit`].
/// O(as for [`load_glyph`]).
fn load_data(
    source: &Source,
    glyph: u16,
    data: Option<glyf::Glyph>,
    coords: &[i32],
    depth: u32,
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<[Point; 4]> {
    let Some(data) = data else {
        scratch.own.clear();
        scratch.own_ends.clear();
        scratch
            .own
            .extend(default_phantoms(source, glyph, 0.0, 0.0));
        vary(
            source,
            glyph,
            coords,
            &mut scratch.own,
            &scratch.own_ends,
            &mut scratch.deltas,
            budget,
        )?;
        return Ok(phantom_points(&scratch.own));
    };
    let [x_min, _, _, y_max] = data.bounds.map(f32::from);
    if data.contours >= 0 {
        return simple(source, glyph, coords, &data, scratch, budget);
    }
    if depth >= MAX_DEPTH {
        return Err(Error::Limit("composite depth"));
    }
    // The components, then the composite's own points: each component's
    // offset, then the phantom points, which the deltas move.
    let mut components = Vec::new();
    let mut reader = Reader::new(data.body);
    loop {
        budget.work.charge(1)?;
        let flags = reader.u16()?;
        let component_glyph = reader.u16()?;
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
        let f2dot14 =
            |reader: &mut Reader| -> Result<f32> { Ok(f32::from(reader.i16()?) / 16384.0) };
        let matrix = if flags & WE_HAVE_A_SCALE != 0 {
            let scale = f2dot14(&mut reader)?;
            [scale, 0.0, 0.0, scale]
        } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
            [f2dot14(&mut reader)?, 0.0, 0.0, f2dot14(&mut reader)?]
        } else if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
            [
                f2dot14(&mut reader)?,
                f2dot14(&mut reader)?,
                f2dot14(&mut reader)?,
                f2dot14(&mut reader)?,
            ]
        } else {
            [1.0, 0.0, 0.0, 1.0]
        };
        if components.len() == MAX_COMPONENTS {
            return Err(Error::Limit("components of a composite"));
        }
        components.push(Component {
            flags,
            glyph: component_glyph,
            args,
            matrix,
        });
        if flags & MORE_COMPONENTS == 0 {
            break;
        }
    }
    budget.components += components.len() as u32;
    scratch.own.clear();
    scratch.own_ends.clear();
    for (index, component) in components.iter().enumerate() {
        let offset = if component.flags & ARGS_ARE_XY_VALUES != 0 {
            component.args.map(|arg| arg as f32)
        } else {
            [0.0, 0.0]
        };
        scratch.own.push(offset);
        scratch.own_ends.push(index + 1);
    }
    scratch
        .own
        .extend(default_phantoms(source, glyph, x_min, y_max));
    vary(
        source,
        glyph,
        coords,
        &mut scratch.own,
        &scratch.own_ends,
        &mut scratch.deltas,
        budget,
    )?;
    let offsets: Vec<Point> = scratch.own[..components.len()].to_vec();
    let mut phantoms = phantom_points(&scratch.own);
    let base = scratch.points.len();
    scratch.path.push(glyph);
    for (component, offset) in components.iter().zip(offsets) {
        budget.overlap |= component.flags & OVERLAP_COMPOUND != 0;
        if scratch.path.contains(&component.glyph) {
            continue;
        }
        let start = scratch.points.len();
        let own_phantoms = load_glyph(source, component.glyph, coords, depth + 1, scratch, budget)?;
        if component.flags & USE_MY_METRICS != 0 {
            phantoms = own_phantoms;
        }
        // Placing the component moves each of its points, and matching a
        // point moves them again.
        let moved = (scratch.points.len() - start) as u64;
        budget.work.charge(moved)?;
        let [a, b, c, d] = component.matrix;
        let transform = |[x, y]: Point| [a * x + c * y, b * x + d * y];
        let scaled = component.flags & (SCALED_COMPONENT_OFFSET | UNSCALED_COMPONENT_OFFSET)
            == SCALED_COMPONENT_OFFSET;
        let shift = if scaled { transform(offset) } else { offset };
        for point in &mut scratch.points[start..] {
            let moved = transform(*point);
            *point = [moved[0] + shift[0], moved[1] + shift[1]];
        }
        if component.flags & ARGS_ARE_XY_VALUES == 0 {
            // Point matching: the composite's point args[0], counted from
            // its first point, and the component's point args[1].
            let parent = base + component.args[0] as usize;
            let child = start + component.args[1] as usize;
            if parent < start && child < scratch.points.len() {
                budget.work.charge(moved)?;
                let delta = [
                    scratch.points[parent][0] - scratch.points[child][0],
                    scratch.points[parent][1] - scratch.points[child][1],
                ];
                for point in &mut scratch.points[start..] {
                    point[0] += delta[0];
                    point[1] += delta[1];
                }
            }
        }
        if scratch.points.len() > MAX_POINTS {
            return Err(Error::Limit("points of a glyph"));
        }
    }
    scratch.path.pop();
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
    let base = scratch.points.len();
    let (streams, x_size, count, contours) = read_simple(data, base, scratch, budget)?;
    let points = &mut scratch.points;
    decode(&scratch.flags[base..base + count], streams, x_size, points);
    let total = points.len();
    let [x_min, _, _, y_max] = data.bounds.map(f32::from);
    let mut phantoms = default_phantoms(source, glyph, x_min, y_max);
    if varies(source, coords) {
        points.extend(phantoms);
        vary(
            source,
            glyph,
            coords,
            &mut points[base..],
            &scratch.own_ends[..contours],
            &mut scratch.deltas,
            budget,
        )?;
        phantoms = phantom_points(points);
        points.truncate(total);
    }
    scratch
        .ends
        .extend(scratch.own_ends[..contours].iter().map(|&end| base + end));
    Ok(phantoms)
}

/// Reads the contour ends of the simple glyph `data` into
/// `scratch.own_ends[..contours]`, counted from its first point, and its
/// points' flags into `scratch.flags`, from `base`; returns its x and y
/// streams, the y stream after the x stream's `x_size` bytes, its point
/// count, and its contour count. O(c + p) for c contours and p points.
fn read_simple<'a>(
    data: &glyf::Glyph<'a>,
    base: usize,
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<(&'a [u8], usize, usize, usize)> {
    let (at, x_size, y_size, count, contours) = read_simple_at(data, base, scratch, budget)?;
    Ok((
        &data.body[at..at + x_size + y_size],
        x_size,
        count,
        contours,
    ))
}

/// [`read_simple`], returning the streams' byte offset inside `data.body`
/// together with `(x_size, y_size, count, contours)`. O(c + p) for c
/// contours and p points.
#[inline(always)]
fn read_simple_at(
    data: &glyf::Glyph<'_>,
    base: usize,
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<(usize, usize, usize, usize, usize)> {
    let contours = data.contours as usize;
    budget.work.charge(contours as u64)?;
    let body = data.body;
    let Some(ends_bytes) = body.get(..2 * contours) else {
        return Err(truncated_ends_error(body, contours));
    };
    if scratch.own_ends.len() < contours {
        scratch.own_ends.resize(contours, 0);
    }
    // Each end lies past the last, the first past 0.
    let mut last = 0usize;
    for (slot, end) in scratch.own_ends[..contours]
        .iter_mut()
        .zip(ends_bytes.chunks_exact(2))
    {
        let end = usize::from(u16::from_be_bytes([end[0], end[1]])) + 1;
        if end <= last {
            return Err(Error::Malformed("contour ends out of order"));
        }
        *slot = end;
        last = end;
    }
    let count = last;
    if base + count > MAX_POINTS {
        return Err(Error::Limit("points of a glyph"));
    }
    budget.work.charge(count as u64)?;
    let instr_bytes = body.get(2 * contours..2 * contours + 2).ok_or(TRUNCATED)?;
    let instructions = usize::from(u16::from_be_bytes([instr_bytes[0], instr_bytes[1]]));
    let at = 2 * contours + 2 + instructions;
    if at > body.len() {
        return Err(TRUNCATED);
    }
    let (at, [x_size, y_size]) = read_flags(body, at, base, count, &mut scratch.flags)?;
    if count > 0 {
        budget.overlap |= scratch.flags[base] & OVERLAP_SIMPLE != 0;
    }
    // The x stream follows the flags, and the y stream it.
    if body.get(at..at + x_size + y_size).is_none() {
        return Err(TRUNCATED);
    }
    Ok((at, x_size, y_size, count, contours))
}

/// Returns the error for a simple glyph body shorter than `2 * contours`:
/// out-of-order ends if the present entries fail ordering first, else
/// [`TRUNCATED`]. O(c) for c contours.
#[cold]
fn truncated_ends_error(body: &[u8], contours: usize) -> Error {
    let mut last = 0usize;
    for end in body.chunks_exact(2).take(contours) {
        let end = usize::from(u16::from_be_bytes([end[0], end[1]])) + 1;
        if end <= last {
            return Error::Malformed("contour ends out of order");
        }
        last = end;
    }
    TRUNCATED
}

/// Writes the `count` flags of the flag stream of `body` at `at` into
/// `flags` from `base`, each flag with its repeats, `flags` grown to hold
/// eight bytes past them, and returns where the stream ends and the sizes
/// of the x and y streams after it. O(f) for f flags.
fn read_flags(
    body: &[u8],
    mut at: usize,
    base: usize,
    count: usize,
    flags: &mut Vec<u8>,
) -> Result<(usize, [usize; 2])> {
    // Eight bytes past the flags take the eight-byte stores that pass
    // them and the read of the last eight; bytes an earlier load left are
    // written over, so only growing fills.
    if flags.len() < base + count + 8 {
        flags.resize(base + count + 8, 0);
    }
    let expanded = &mut flags[base..];
    let mut filled = 0;
    while filled < count {
        // Eight flags at once, kept up to the first that repeats: the
        // bytes copied past it are written again after it.
        if let (Some(from), Some(to)) = (body.get(at..at + 8), expanded.get_mut(filled..filled + 8))
        {
            to.copy_from_slice(from);
            let word = u64::from_le_bytes(from.try_into().expect("eight bytes"));
            let literal = ((word & REPEATS).trailing_zeros() / 8) as usize;
            let kept = literal.min(count - filled);
            at += kept;
            filled += kept;
            if kept == 8 || filled == count {
                continue;
            }
        }
        let flag = *body.get(at).ok_or(TRUNCATED)?;
        at += 1;
        let mut end = filled + 1;
        if flag & REPEAT != 0 {
            let repeat = usize::from(*body.get(at).ok_or(TRUNCATED)?);
            at += 1;
            end = (end + repeat).min(count);
        }
        // Eight at a time, the bytes past the repeats written again after
        // them.
        let eight = (u64::from(flag) * LANES).to_le_bytes();
        while filled < end {
            // Never short: eight bytes of room follow the last flag.
            let Some(to) = expanded.get_mut(filled..filled + 8) else {
                break;
            };
            to.copy_from_slice(&eight);
            filled += 8;
        }
        filled = end;
    }
    Ok((at, stream_sizes(&expanded[..count + 8], count)))
}

/// The x and y stream byte sizes for the first `count` flags of `expanded`
/// (which has at least eight bytes past `count`), accumulated in 16-byte
/// vector lanes using two shifts per chunk (`>> 1` and `>> 4`) in batches
/// of up to 960 flags (60 chunks) so no doubled y byte lane exceeds 240.
/// O(f) for f flags.
#[inline(always)]
fn stream_sizes(expanded: &[u8], count: usize) -> [usize; 2] {
    let (mut total_x, mut total_y) = (0usize, 0usize);
    let vec_end = count & !15;
    for batch in expanded[..vec_end].chunks(60 * 16) {
        let (mut acc_x, mut acc_y2) = ([0u8; 16], [0u8; 16]);
        for chunk in batch.chunks_exact(16) {
            for i in 0..16 {
                let f = chunk[i];
                let short = (f >> 1) & 3;
                let long = !(short | (f >> 4)) & 3;
                acc_x[i] += (short & 1) + ((long & 1) << 1);
                acc_y2[i] += (short & 2) + ((long & 2) << 1);
            }
        }
        total_x += acc_x.iter().map(|&b| usize::from(b)).sum::<usize>();
        total_y += acc_y2.iter().map(|&b| usize::from(b)).sum::<usize>() >> 1;
    }
    let mut pos = vec_end;
    if count - pos >= 8 {
        let word = u64::from_le_bytes(expanded[pos..pos + 8].try_into().expect("eight flags"));
        let sx = (word >> 1) & LANES;
        let lx = !(sx | (word >> 4)) & LANES;
        let sy = (word >> 2) & LANES;
        let ly = !(sy | (word >> 5)) & LANES;
        total_x += ((sx + (lx << 1)).wrapping_mul(LANES) >> 56) as usize;
        total_y += ((sy + (ly << 1)).wrapping_mul(LANES) >> 56) as usize;
        pos += 8;
    }
    let rem = count - pos;
    if rem != 0 {
        let word = u64::from_le_bytes(expanded[pos..pos + 8].try_into().expect("eight flags"));
        let lanes = LANES & ((1u64 << (8 * rem)) - 1);
        let sx = (word >> 1) & lanes;
        let lx = !(sx | (word >> 4)) & lanes;
        let sy = (word >> 2) & lanes;
        let ly = !(sy | (word >> 5)) & lanes;
        total_x += ((sx + (lx << 1)).wrapping_mul(LANES) >> 56) as usize;
        total_y += ((sy + (ly << 1)).wrapping_mul(LANES) >> 56) as usize;
    }
    [total_x, total_y]
}

/// A pair of x and y coordinate delta streams read by [`deltas`].
trait StreamPair {
    fn x_byte(&mut self) -> Option<u8>;
    fn y_byte(&mut self) -> Option<u8>;
    fn x_word(&mut self) -> Option<i16>;
    fn y_word(&mut self) -> Option<i16>;
}

/// General x and y stream iterators sharing one end pointer.
struct IterStreams<'a> {
    x: std::slice::Iter<'a, u8>,
    y: std::slice::Iter<'a, u8>,
}

impl StreamPair for IterStreams<'_> {
    #[inline(always)]
    fn x_byte(&mut self) -> Option<u8> {
        self.x.next().copied()
    }

    #[inline(always)]
    fn y_byte(&mut self) -> Option<u8> {
        self.y.next().copied()
    }

    #[inline(always)]
    fn x_word(&mut self) -> Option<i16> {
        let (&high, &low) = (self.x.next()?, self.x.next()?);
        Some(i16::from_be_bytes([high, low]))
    }

    #[inline(always)]
    fn y_word(&mut self) -> Option<i16> {
        let (&high, &low) = (self.y.next()?, self.y.next()?);
        Some(i16::from_be_bytes([high, low]))
    }
}

/// Bounds-check-free x and y cursors into a 257-byte window borrowed
/// straight from `glyf` (`x_size + y_size <= 255`).
struct WindowStreams<'a> {
    buf: &'a [u8; 257],
    x: u8,
    y: u8,
}

impl StreamPair for WindowStreams<'_> {
    #[inline(always)]
    fn x_byte(&mut self) -> Option<u8> {
        let b = self.buf[usize::from(self.x)];
        self.x = self.x.wrapping_add(1);
        Some(b)
    }

    #[inline(always)]
    fn y_byte(&mut self) -> Option<u8> {
        let b = self.buf[usize::from(self.y)];
        self.y = self.y.wrapping_add(1);
        Some(b)
    }

    #[inline(always)]
    fn x_word(&mut self) -> Option<i16> {
        let i = usize::from(self.x);
        self.x = self.x.wrapping_add(2);
        Some(i16::from_be_bytes([self.buf[i], self.buf[i + 1]]))
    }

    #[inline(always)]
    fn y_word(&mut self) -> Option<i16> {
        let i = usize::from(self.y);
        self.y = self.y.wrapping_add(2);
        Some(i16::from_be_bytes([self.buf[i], self.buf[i + 1]]))
    }
}

/// Appends to `points` a point for each of `flags`, its x from the x
/// stream at the start of `streams` and its y from the y stream after it,
/// at `y_start`, as [`read_flags`] sized them ([`deltas`]). Sums wrap as
/// an `i32`. O(p) for p points.
fn decode(flags: &[u8], streams: &[u8], y_start: usize, points: &mut Vec<Point>) {
    let (mut sums, mut long) = ([0i32; 2], [0.0f32; 2]);
    let mut bytes = IterStreams {
        x: streams.iter(),
        y: streams[y_start..].iter(),
    };
    let base = points.len();
    points.resize(base + flags.len(), [0.0, 0.0]);
    for (point, &flag) in points[base..].iter_mut().zip(flags) {
        // A read past the streams, which their sizes rule out, leaves the
        // sums as the deltas before it moved them.
        let _ = deltas(&mut bytes, flag, &mut long, &mut sums);
        *point = sums.map(|sum| sum as f32);
    }
}

/// Moves `sums`, the x and y sums, by the deltas of the point of `flag`,
/// reading x and y deltas from `bytes`: each, when its short bit is set, a
/// byte added, or subtracted when its same-or-positive bit is clear; else
/// none when that bit marks it the same; else a word added, whose magnitude
/// it adds to the axis's `long` (tracked in `f32` so it stays in FP
/// registers and is exact up to 2²⁴, well past the pen's 16 em limit); the
/// four bits are matched at once. `None`, the sums moved by the deltas read
/// before, for a read past the end of `bytes`, which [`read_flags`]'s sizes
/// rule out for the streams they size. O(1).
#[inline(always)]
fn deltas<S: Sum, B: StreamPair>(
    bytes: &mut B,
    flag: u8,
    long: &mut [f32; 2],
    sums: &mut [S; 2],
) -> Option<()> {
    let ([long_x, long_y], [sum_x, sum_y]) = (long, sums);
    // Each arm's bits: x short 0x02 and same or positive 0x10, y short
    // 0x04 and same or positive 0x20.
    match flag & (X_SHORT | Y_SHORT | X_SAME_OR_POSITIVE | Y_SAME_OR_POSITIVE) {
        0x00 => {
            sum_x.add_word(bytes.x_word()?, long_x);
            sum_y.add_word(bytes.y_word()?, long_y);
        }
        0x02 => {
            sum_x.sub_byte(bytes.x_byte()?);
            sum_y.add_word(bytes.y_word()?, long_y);
        }
        0x12 => {
            sum_x.add_byte(bytes.x_byte()?);
            sum_y.add_word(bytes.y_word()?, long_y);
        }
        0x10 => sum_y.add_word(bytes.y_word()?, long_y),
        0x04 => {
            sum_x.add_word(bytes.x_word()?, long_x);
            sum_y.sub_byte(bytes.y_byte()?);
        }
        0x06 => {
            sum_x.sub_byte(bytes.x_byte()?);
            sum_y.sub_byte(bytes.y_byte()?);
        }
        0x16 => {
            sum_x.add_byte(bytes.x_byte()?);
            sum_y.sub_byte(bytes.y_byte()?);
        }
        0x14 => sum_y.sub_byte(bytes.y_byte()?),
        0x24 => {
            sum_x.add_word(bytes.x_word()?, long_x);
            sum_y.add_byte(bytes.y_byte()?);
        }
        0x26 => {
            sum_x.sub_byte(bytes.x_byte()?);
            sum_y.add_byte(bytes.y_byte()?);
        }
        0x36 => {
            sum_x.add_byte(bytes.x_byte()?);
            sum_y.add_byte(bytes.y_byte()?);
        }
        0x34 => sum_y.add_byte(bytes.y_byte()?),
        0x20 => sum_x.add_word(bytes.x_word()?, long_x),
        0x22 => sum_x.sub_byte(bytes.x_byte()?),
        0x32 => sum_x.add_byte(bytes.x_byte()?),
        _ => {}
    }
    Some(())
}

/// A coordinate sum that [`deltas`] moves: an `i32`, which wraps, or an
/// `f32`, which is the `i32` sum exactly while every sum before it lies
/// within ±2²⁰, since a delta then takes it no further than ±2²⁴.
trait Sum: Copy {
    fn add_byte(&mut self, delta: u8);
    fn sub_byte(&mut self, delta: u8);
    fn add_word(&mut self, delta: i16, long: &mut f32);
}

impl Sum for i32 {
    #[inline(always)]
    fn add_byte(&mut self, delta: u8) {
        *self = self.wrapping_add(i32::from(delta));
    }

    #[inline(always)]
    fn sub_byte(&mut self, delta: u8) {
        *self = self.wrapping_sub(i32::from(delta));
    }

    #[inline(always)]
    fn add_word(&mut self, delta: i16, _long: &mut f32) {
        *self = self.wrapping_add(i32::from(delta));
    }
}

impl Sum for f32 {
    #[inline(always)]
    fn add_byte(&mut self, delta: u8) {
        *self += BYTE_F32[usize::from(delta)];
    }

    #[inline(always)]
    fn sub_byte(&mut self, delta: u8) {
        *self -= BYTE_F32[usize::from(delta)];
    }

    #[inline(always)]
    fn add_word(&mut self, delta: i16, long: &mut f32) {
        let value = f32::from(delta);
        *self += value;
        *long += value.abs();
    }
}

/// Destination for direct `glyf`-to-`Flattener` contour streaming.
trait FlattenEmit {
    fn map_point(&self, p: Point) -> [f64; 2];
    fn map_mid(&self, a: Point, b: Point) -> [f64; 2];
    fn move_to(&mut self, p: [f64; 2]);
    fn line_to(&mut self, p: [f64; 2]);
    fn quad_to(&mut self, c: [f64; 2], p: [f64; 2]);
    fn close(&mut self);
}

/// [`FlattenEmit`] streaming simple unvaried `glyf` contours straight into a
/// [`Flattener`] under a diagonal, in-bounds transform with pre-multiplied
/// raster-unit scale and translation (`[sx*256, sy*256, tx*256, ty*256]`).
struct FastGlyfFlattenEmit<'a, 'f> {
    flattener: &'f mut Flattener<'a>,
    units: [f32; 4],
    limit: f32,
}

impl FlattenEmit for FastGlyfFlattenEmit<'_, '_> {
    #[inline(always)]
    fn map_point(&self, [x, y]: Point) -> [f64; 2] {
        let x = clamp_finite(x, self.limit);
        let y = clamp_finite(y, self.limit);
        [
            f64::from(self.units[0] * x + self.units[2]),
            f64::from(self.units[1] * y + self.units[3]),
        ]
    }

    #[inline(always)]
    fn map_mid(&self, a: Point, b: Point) -> [f64; 2] {
        self.map_point(mid(a, b))
    }

    #[inline(always)]
    fn move_to(&mut self, p: [f64; 2]) {
        self.flattener.move_to_units(p);
    }

    #[inline(always)]
    fn line_to(&mut self, p: [f64; 2]) {
        self.flattener.line_to_units(p);
    }

    #[inline(always)]
    fn quad_to(&mut self, c: [f64; 2], p: [f64; 2]) {
        self.flattener.quad_to_units(c, p);
    }

    #[inline(always)]
    fn close(&mut self) {
        self.flattener.close();
    }
}

/// General [`FlattenEmit`] streaming contours into a [`Flattener`] under any
/// [`FlattenMap`] (composite, varied, rotated, or extreme-scale glyphs).
struct GeneralFlattenEmit<'a, 'f> {
    flattener: &'f mut Flattener<'a>,
    map: FlattenMap,
}

impl FlattenEmit for GeneralFlattenEmit<'_, '_> {
    #[inline(always)]
    fn map_point(&self, p: Point) -> [f64; 2] {
        self.map.map_units(p)
    }

    #[inline(always)]
    fn map_mid(&self, a: Point, b: Point) -> [f64; 2] {
        self.map.map_units(mid(a, b))
    }

    #[inline(always)]
    fn move_to(&mut self, p: [f64; 2]) {
        self.flattener.move_to_units(p);
    }

    #[inline(always)]
    fn line_to(&mut self, p: [f64; 2]) {
        self.flattener.line_to_units(p);
    }

    #[inline(always)]
    fn quad_to(&mut self, c: [f64; 2], p: [f64; 2]) {
        self.flattener.quad_to_units(c, p);
    }

    #[inline(always)]
    fn close(&mut self) {
        self.flattener.close();
    }
}

/// Draws the contours of `points`, each with its flag, ending at `ends`,
/// into `pen`: as they are when its mapping keeps them
/// ([`Mapping::keeps`]), else mapped. O(p) for p points.
fn draw_loaded(points: &[Point], flags: &[u8], ends: &[usize], pen: &mut Pen) {
    let mapping = pen.mapping;
    let kept = mapping.keeps(points);
    draw(pen, points.len(), ends.len(), |out| {
        let mut begin = 0;
        for &end in ends {
            let (contour, on) = (&points[begin..end], &flags[begin..end]);
            begin = end;
            if kept {
                draw_contour::<true>(contour, on, &mapping, out);
            } else {
                draw_contour::<false>(contour, on, &mapping, out);
            }
        }
    });
}

/// Draws the contours of the simple glyph whose flags are `flags`, whose
/// contours end at `ends`, and whose points `streams` hold, the y stream
/// after the x stream's `x_size` bytes, each x moved by `shift`, into
/// `pen` as it decodes them ([`draw_streams`]). Under the identity, each
/// point is first drawn as its sums, which is what mapping it gives when
/// every point lies within the pen's limit: a bound on how far the sums
/// reach shows that they do, or else every coordinate drawn is checked.
/// When one does not, the glyph is drawn again, mapped. O(p) for p
/// points.
fn draw_decoded(
    (streams, x_size): (&[u8], usize),
    window: Option<&[u8; 257]>,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    pen: &mut Pen,
) {
    // Each draw takes its own copy of the mapping, so the first, which
    // reads none of it, keeps none of it live while it decodes.
    if let Some(limit) = pen.mapping.kept_limit() {
        let mapping = pen.mapping;
        let (start, long) = draw_with(pen, flags.len(), ends.len(), |slots| {
            if let Some(buf) = window {
                draw_streams_window_kept(buf, x_size as u8, shift, flags, ends, buffer, slots)
            } else {
                draw_streams_iter::<true>(
                    (streams, x_size),
                    shift,
                    flags,
                    ends,
                    buffer,
                    &mapping,
                    slots,
                )
            }
        });
        // A sum moves by at most 255 for each short delta and by its
        // magnitude for each long one, from the shift for x and 0 for y.
        // Every term and sum up to 2²⁴ (well past `limit <= 2²⁰`) is exact
        // in `f32`, and any sum past 2²⁴ stays past `limit`.
        let reach = 255.0 * (flags.len() as f32);
        let bounded = long.is_some_and(|[long_x, long_y]| {
            (shift.unsigned_abs() as f32) + reach + long_x <= limit && reach + long_y <= limit
        });
        if bounded || pen.drawn_within(start, limit) {
            return;
        }
        pen.keep(start);
    }
    let mapping = pen.mapping;
    draw_with(pen, flags.len(), ends.len(), |slots| {
        if let Some(buf) = window {
            draw_streams_window_mapped(
                buf,
                x_size as u8,
                shift,
                flags,
                ends,
                buffer,
                &mapping,
                slots,
            )
        } else {
            draw_streams_iter::<false>(
                (streams, x_size),
                shift,
                flags,
                ends,
                buffer,
                &mapping,
                slots,
            )
        }
    });
}

/// [`draw`], passing the reserved slot slice directly so a non-inlined
/// writer keeps its slice iterator in registers and returns both its
/// result and the number of unwritten tail slots. O(points + contours)
/// beyond `write`.
#[inline(always)]
fn draw_with<R: Default>(
    pen: &mut Pen,
    points: usize,
    contours: usize,
    write: impl FnOnce(&mut [Command]) -> (R, usize),
) -> (usize, R) {
    if points == 0 {
        return (pen.len(), R::default());
    }
    pen.close();
    let start = pen.len();
    let slots = pen.slots(points + 2 * contours);
    let reserved = slots.len();
    let (result, unwritten) = write(slots);
    pen.keep(start + reserved - unwritten);
    (start, result)
}

/// Hot zero-copy window path of [`draw_streams`] under the identity
/// mapping (`KEPT = true`). O(p) for p points.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_streams_window_kept(
    buf: &[u8; 257],
    x_size: u8,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    slots: &mut [Command],
) -> (Option<[f32; 2]>, usize) {
    let bytes = WindowStreams {
        buf,
        x: 0,
        y: x_size,
    };
    let mut out = slots.iter_mut();
    let dummy = Pen::new(&mut Vec::new(), super::IDENTITY, 1).mapping;
    let long = draw_streams::<true, _>(bytes, shift, flags, ends, buffer, &dummy, &mut out);
    (long, out.len())
}

/// Hot zero-copy window path of [`draw_streams`] under a non-identity
/// transform (`KEPT = false`). O(p) for p points.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_streams_window_mapped(
    buf: &[u8; 257],
    x_size: u8,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    mapping: &Mapping,
    slots: &mut [Command],
) -> (Option<[f32; 2]>, usize) {
    let bytes = WindowStreams {
        buf,
        x: 0,
        y: x_size,
    };
    let mut out = slots.iter_mut();
    let long = draw_streams::<false, _>(bytes, shift, flags, ends, buffer, mapping, &mut out);
    (long, out.len())
}

/// General iterator-stream path of [`draw_streams`] for large glyphs or
/// glyphs at the end of `glyf`. O(p) for p points.
#[inline(never)]
fn draw_streams_iter<const KEPT: bool>(
    (streams, x_size): (&[u8], usize),
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    mapping: &Mapping,
    slots: &mut [Command],
) -> (Option<[f32; 2]>, usize) {
    let bytes = IterStreams {
        x: streams.iter(),
        y: streams[x_size..].iter(),
    };
    let mut out = slots.iter_mut();
    let long = draw_streams::<KEPT, _>(bytes, shift, flags, ends, buffer, mapping, &mut out);
    (long, out.len())
}

/// Hot zero-copy window path streaming simple unvaried `glyf` points directly
/// into `flattener` using exact `f32` sums (`x_size + y_size <= 255` implies
/// `|coord| <= 4.227.326 < 2^24`) and pre-multiplied raster-unit diagonal
/// mapping. O(p + s) for p points and s flattened samples.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_streams_window_flatten_fast(
    buf: &[u8; 257],
    x_size: u8,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    units: [f32; 4],
    limit: f32,
    flattener: &mut Flattener,
) {
    let bytes = WindowStreams {
        buf,
        x: 0,
        y: x_size,
    };
    let mut emit = FastGlyfFlattenEmit {
        flattener,
        units,
        limit,
    };
    let _ = draw_streams_flatten::<true, _, _>(bytes, shift, flags, ends, buffer, &mut emit);
}

/// General direct-flattening path for large simple `glyf` glyphs or
/// non-diagonal/extreme transforms. O(p + s) for p points and s samples.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_streams_flatten_general(
    (streams, x_size): (&[u8], usize),
    window: Option<&[u8; 257]>,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    map: FlattenMap,
    flattener: &mut Flattener,
) {
    let mut emit = GeneralFlattenEmit { flattener, map };
    if let Some(buf) = window {
        let bytes = WindowStreams {
            buf,
            x: 0,
            y: x_size as u8,
        };
        let _ = draw_streams_flatten::<true, _, _>(bytes, shift, flags, ends, buffer, &mut emit);
    } else {
        let bytes = IterStreams {
            x: streams.iter(),
            y: streams[x_size..].iter(),
        };
        let _ = draw_streams_flatten::<false, _, _>(bytes, shift, flags, ends, buffer, &mut emit);
    }
}

/// Draws the contours of a glyph of `points` points in `contours`
/// contours into slots of `pen` through `write`, and returns where they
/// start. Every point lies in a contour, so a glyph with none draws
/// nothing, and one with any closes the pen's open contour first, as a
/// move would. O(points + contours) beyond `write`.
fn draw(
    pen: &mut Pen,
    points: usize,
    contours: usize,
    write: impl FnOnce(&mut std::slice::IterMut<Command>),
) -> usize {
    if points == 0 {
        return pen.len();
    }
    pen.close();
    let start = pen.len();
    // A contour draws a move, at most a command per point, and a close.
    let slots = pen.slots(points + 2 * contours);
    let reserved = slots.len();
    let mut out = slots.iter_mut();
    write(&mut out);
    let unwritten = out.len();
    pen.keep(start + reserved - unwritten);
    start
}

/// Decodes the points of the contours whose flags are `flags`, ending at
/// `ends`, from `bytes` ([`deltas`]) and draws each as it decodes into
/// `out`, as [`draw_contour`] does, and returns each axis's long deltas'
/// magnitudes summed; `None`, having drawn what came before, for a read
/// past the streams' end, which their sizes rule out. Under `KEPT` each
/// point is its sums, the x sum starting at `shift`, which the mapping
/// keeps when they lie within its limit, as the caller checks: summed as
/// `f32`s, which are the `i32` sums ([`Sum`]) up to the first point past
/// the pen's limit, at most 16 × 65.535 font units, below 2²⁰, and that
/// point is drawn, for the caller to find. Otherwise each point is its
/// `i32` sums with x moved by `shift`, then mapped. A contour that starts
/// off its curve is decoded into `buffer` first. O(p) for p points.
#[inline(always)]
fn draw_streams<const KEPT: bool, B: StreamPair>(
    mut bytes: B,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    mapping: &Mapping,
    out: &mut std::slice::IterMut<Command>,
) -> Option<[f32; 2]> {
    let mut long = [0.0f32; 2];
    let (mut sums, mut kept) = ([0i32; 2], [shift as f32, 0.0]);
    // The point of `flag`, the next one; a macro, so that its sums and
    // stream positions stay the loop's own variables, which a closure
    // capturing them leaves in memory.
    macro_rules! point {
        ($flag:expr) => {{
            if KEPT {
                deltas(&mut bytes, $flag, &mut long, &mut kept)?;
                kept
            } else {
                deltas(&mut bytes, $flag, &mut long, &mut sums)?;
                [sums[0] as f32 + shift as f32, sums[1] as f32]
            }
        }};
    }
    let map = |point| if KEPT { point } else { mapping.map(point) };
    // Midway between two whole points, never −0, a kept implied point is
    // their midpoint as it is.
    let midway = |a, b| map(mid(a, b));
    let mut begin = 0;
    for &end in ends {
        let on = &flags[begin..end];
        begin = end;
        let Some((&first, rest)) = on.split_first() else {
            continue;
        };
        if first & ON_CURVE == 0 {
            buffer.clear();
            for &flag in on {
                buffer.push(point!(flag));
            }
            draw_contour::<KEPT>(buffer, on, mapping, out);
            continue;
        }
        let first = point!(first);
        let start = map(first);
        put(out, Command::Move(start));
        let mut rest = rest.iter();
        // Each state, a control point pending or none, runs its own loop.
        'contour: loop {
            // None pending: on-curve points draw lines until an off-curve
            // one.
            let mut c = loop {
                let Some(&flag) = rest.next() else {
                    put(out, Command::Line(start));
                    break 'contour;
                };
                let point = point!(flag);
                if flag & ON_CURVE == 0 {
                    break point;
                }
                put(out, Command::Line(map(point)));
            };
            // An off-curve point pending, mapped as it is drawn: the next
            // point ends its curve.
            loop {
                let Some(&flag) = rest.next() else {
                    put(out, Command::Quad(map(c), start));
                    break 'contour;
                };
                let point = point!(flag);
                if flag & ON_CURVE != 0 {
                    put(out, Command::Quad(map(c), map(point)));
                    break;
                }
                put(out, Command::Quad(map(c), midway(c, point)));
                c = point;
            }
        }
        put(out, Command::Close);
    }
    Some(long)
}

/// Direct-flattening counterpart of [`draw_streams`]: decodes contours from
/// `bytes` and streams mapped raster-unit commands straight into `emit`.
/// O(p + s) for p points and s flattened samples.
#[inline(always)]
fn draw_streams_flatten<const F32_SUMS: bool, B: StreamPair, E: FlattenEmit>(
    mut bytes: B,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    emit: &mut E,
) -> Option<()> {
    let mut long = [0.0f32; 2];
    let (mut sums, mut kept) = ([0i32; 2], [shift as f32, 0.0]);
    macro_rules! point {
        ($flag:expr) => {{
            if F32_SUMS {
                deltas(&mut bytes, $flag, &mut long, &mut kept)?;
                kept
            } else {
                deltas(&mut bytes, $flag, &mut long, &mut sums)?;
                [sums[0] as f32 + shift as f32, sums[1] as f32]
            }
        }};
    }
    let mut begin = 0;
    for &end in ends {
        let on = &flags[begin..end];
        begin = end;
        let Some((&first, rest)) = on.split_first() else {
            continue;
        };
        if first & ON_CURVE == 0 {
            buffer.clear();
            for &flag in on {
                buffer.push(point!(flag));
            }
            draw_contour_flatten(buffer, on, emit);
            continue;
        }
        let first = point!(first);
        let start = emit.map_point(first);
        emit.move_to(start);
        let mut rest = rest.iter();
        'contour: loop {
            let mut c = loop {
                let Some(&flag) = rest.next() else {
                    emit.line_to(start);
                    break 'contour;
                };
                let point = point!(flag);
                if flag & ON_CURVE == 0 {
                    break point;
                }
                emit.line_to(emit.map_point(point));
            };
            loop {
                let Some(&flag) = rest.next() else {
                    emit.quad_to(emit.map_point(c), start);
                    break 'contour;
                };
                let point = point!(flag);
                if flag & ON_CURVE != 0 {
                    emit.quad_to(emit.map_point(c), emit.map_point(point));
                    break;
                }
                emit.quad_to(emit.map_point(c), emit.map_mid(c, point));
                c = point;
            }
        }
        emit.close();
    }
    Some(())
}

/// Draws the contour of `points`, each with its flag in `on`, into `out`:
/// quadratic curves through each off-curve point, with an on-curve point
/// implied midway between two off-curve points, starting at the first
/// on-curve point, or at the midpoint of the last and first points of a
/// contour that has none. Each point is mapped by `mapping` as it is
/// drawn, unless `KEPT`, when the mapping keeps every point
/// ([`Mapping::keeps`]), whose mapped points are then the points
/// themselves; each implied point is mapped from the midpoint of the
/// points it lies between, as drawing it through the pen maps it. O(p)
/// for p points.
#[inline(always)]
fn draw_contour<const KEPT: bool>(
    points: &[Point],
    on: &[u8],
    mapping: &Mapping,
    out: &mut std::slice::IterMut<Command>,
) {
    let Some(&last) = points.last() else {
        return;
    };
    match on.iter().position(|&flag| flag & ON_CURVE != 0) {
        // From an on-curve start the walk ends back at it.
        Some(first) => {
            let p = points[first];
            put(out, Command::Move(if KEPT { p } else { mapping.map(p) }));
            let (after, upto) = (first + 1.., ..=first);
            let control = walk::<KEPT>((&points[after.clone()], &on[after]), None, mapping, out);
            walk::<KEPT>((&points[upto], &on[upto]), control, mapping, out);
        }
        // From an implied one it takes every point once and curves back
        // after.
        None => {
            let origin = implied::<KEPT>(mapping, last, points[0]);
            put(out, Command::Move(origin));
            let control = walk::<KEPT>((points, on), None, mapping, out);
            if let Some((_, c)) = control {
                put(out, Command::Quad(c, origin));
            }
        }
    }
    put(out, Command::Close);
}

/// Direct-flattening counterpart of [`draw_contour`]. O(p + s) for p points
/// and s flattened samples.
#[inline(always)]
fn draw_contour_flatten<E: FlattenEmit>(points: &[Point], on: &[u8], emit: &mut E) {
    let Some(&last) = points.last() else {
        return;
    };
    match on.iter().position(|&flag| flag & ON_CURVE != 0) {
        Some(first) => {
            emit.move_to(emit.map_point(points[first]));
            let (after, upto) = (first + 1.., ..=first);
            let control = walk_flatten((&points[after.clone()], &on[after]), None, emit);
            walk_flatten((&points[upto], &on[upto]), control, emit);
        }
        None => {
            let origin = emit.map_mid(last, points[0]);
            emit.move_to(origin);
            let control = walk_flatten((points, on), None, emit);
            if let Some((_, c)) = control {
                emit.quad_to(c, origin);
            }
        }
    }
    emit.close();
}

/// Writes `command` into the next of the reserved slots `out`, each of
/// its points coordinate by coordinate into a command of its kind: a
/// point copied whole is first packed into one 64-bit integer, some four
/// instructions more for each. O(1).
#[inline(always)]
fn put(out: &mut std::slice::IterMut<Command>, command: Command) {
    let Some(slot) = out.next() else {
        return;
    };
    let set = |to: &mut Point, [x, y]: Point| {
        to[0] = x;
        to[1] = y;
    };
    match command {
        Command::Move(p) => {
            *slot = Command::Move([0.0; 2]);
            if let Command::Move(to) = slot {
                set(to, p);
            }
        }
        Command::Line(p) => {
            *slot = Command::Line([0.0; 2]);
            if let Command::Line(to) = slot {
                set(to, p);
            }
        }
        Command::Quad(c, p) => {
            *slot = Command::Quad([0.0; 2], [0.0; 2]);
            if let Command::Quad(to_c, to) = slot {
                set(to_c, c);
                set(to, p);
            }
        }
        Command::Cubic(c0, c1, p) => {
            *slot = Command::Cubic([0.0; 2], [0.0; 2], [0.0; 2]);
            if let Command::Cubic(to_c0, to_c1, to) = slot {
                set(to_c0, c0);
                set(to_c1, c1);
                set(to, p);
            }
        }
        Command::Close => *slot = Command::Close,
    }
}

/// The midpoint of `a` and `b`. O(1).
fn mid(a: Point, b: Point) -> Point {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}

/// The point implied between `a` and `b`, their midpoint under `mapping`;
/// when the mapping keeps them (`KEPT`), it keeps their midpoint too,
/// which lies within the limit, and maps it to itself plus 0. O(1).
#[inline(always)]
fn implied<const KEPT: bool>(mapping: &Mapping, a: Point, b: Point) -> Point {
    let [x, y] = mid(a, b);
    if KEPT {
        [x + 0.0, y + 0.0]
    } else {
        mapping.map([x, y])
    }
}

/// Draws `points`, each with its flag, after `control`, the off-curve
/// point pending before them with its mapped point, and returns the one
/// pending after them; `KEPT` as for [`draw_contour`]. It runs a loop for
/// each state, with a point pending or without, so each takes its own
/// branches. O(p).
#[inline(always)]
fn walk<const KEPT: bool>(
    (points, on): (&[Point], &[u8]),
    control: Option<(Point, Point)>,
    mapping: &Mapping,
    out: &mut std::slice::IterMut<Command>,
) -> Option<(Point, Point)> {
    let mut rest = points.iter().zip(on);
    let mut next = || {
        rest.next().map(|(&point, &flag)| {
            let mapped = if KEPT { point } else { mapping.map(point) };
            (point, mapped, flag)
        })
    };
    let mut pending = control;
    loop {
        // An off-curve point pending: the next point ends its curve.
        if let Some((mut c_point, mut c)) = pending {
            loop {
                let Some((point, p, flag)) = next() else {
                    return Some((c_point, c));
                };
                if flag & ON_CURVE != 0 {
                    put(out, Command::Quad(c, p));
                    break;
                }
                put(
                    out,
                    Command::Quad(c, implied::<KEPT>(mapping, c_point, point)),
                );
                (c_point, c) = (point, p);
            }
        }
        // None pending: on-curve points draw lines until an off-curve one.
        pending = loop {
            let (point, p, flag) = next()?;
            if flag & ON_CURVE == 0 {
                break Some((point, p));
            }
            put(out, Command::Line(p));
        };
    }
}

/// Direct-flattening counterpart of [`walk`]. O(p + s) for p points and s
/// flattened samples.
#[inline(always)]
fn walk_flatten<E: FlattenEmit>(
    (points, on): (&[Point], &[u8]),
    control: Option<(Point, [f64; 2])>,
    emit: &mut E,
) -> Option<(Point, [f64; 2])> {
    let mut rest = points.iter().zip(on);
    let mut pending = control;
    loop {
        if let Some((mut c_point, mut c)) = pending {
            loop {
                let Some((&point, &flag)) = rest.next() else {
                    return Some((c_point, c));
                };
                let p = emit.map_point(point);
                if flag & ON_CURVE != 0 {
                    emit.quad_to(c, p);
                    break;
                }
                emit.quad_to(c, emit.map_mid(c_point, point));
                (c_point, c) = (point, p);
            }
        }
        pending = loop {
            let (&point, &flag) = rest.next()?;
            let p = emit.map_point(point);
            if flag & ON_CURVE == 0 {
                break Some((point, p));
            }
            emit.line_to(p);
        };
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::super::tables::tests::Bytes;
    use super::super::{IDENTITY, MAX_WORK};
    use super::*;

    /// A simple glyph of `contours`, each points (x, y, on), with its
    /// first flag carrying `overlap`. Coordinates are stored as words or
    /// bytes as they fit. O(p).
    pub fn simple_glyph(contours: &[Vec<(i16, i16, bool)>], overlap: bool) -> Vec<u8> {
        let points: Vec<_> = contours.concat();
        let (mut x_min, mut y_min, mut x_max, mut y_max) = (i16::MAX, i16::MAX, i16::MIN, i16::MIN);
        for &(x, y, _) in &points {
            (x_min, y_min, x_max, y_max) = (x_min.min(x), y_min.min(y), x_max.max(x), y_max.max(y));
        }
        let mut out = Bytes::default();
        out.i16(contours.len() as i16)
            .i16(x_min)
            .i16(y_min)
            .i16(x_max)
            .i16(y_max);
        let mut end = 0;
        for contour in contours {
            end += contour.len();
            out.u16(end as u16 - 1);
        }
        out.u16(2).u8(0xb0).u8(0x01);
        let (mut px, mut py) = (0i16, 0i16);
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
                xs.i16(dx);
            }
            if dy == 0 {
                flag |= Y_SAME_OR_POSITIVE;
            } else {
                ys.i16(dy);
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
    fn decode(glyphs: &[Vec<u8>], glyph: u16) -> Result<(Vec<Command>, Info)> {
        decode_work(glyphs, glyph).0
    }

    /// [`decode`], with the load's work, failed or not.
    fn decode_work(glyphs: &[Vec<u8>], glyph: u16) -> (Result<(Vec<Command>, Info)>, u64) {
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
    ) -> (Result<(Vec<Command>, Info)>, u64) {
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
        let info = outline(
            &source,
            glyph,
            coords,
            &mut Scratch::default(),
            &mut pen,
            &mut work,
        );
        (info.map(|info| (out, info)), work.spent)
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
        // tuple's 4 points and 4 phantom points, and its 2 listed deltas.
        let (drawn, work) = decode_varied(
            std::slice::from_ref(&square),
            Some(&gvar),
            &[16384],
            0,
            MAX_WORK,
        );
        assert_eq!(work, read + 2 + 2 + 2 * (8 + 2));
        let (commands, _) = drawn.unwrap();
        assert_eq!(commands[0], Command::Move([2.0, 2.0]));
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
        assert_eq!(work, (1 << 14) - 1 + (1 << 14) - 2);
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
            3 + 2 + 2 * (1 + 4 + 4)
        );
        // A point-matched component's points move twice.
        let matched = composite(&[(0, xy, [0, 0], vec![]), (0, 0, [2, 0], vec![])]);
        assert_eq!(
            decode_work(&[square, matched], 1).1,
            3 + 2 + 2 * (1 + 4) + 4 + 2 * 4
        );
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
        let (commands, info) = decode(&[glyph], 0).unwrap();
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
        assert_eq!(info.kind, Kind::Glyf { components: 0 });
        assert!(info.overlap_flag);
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
                    ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE | OVERLAP_COMPOUND,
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
        let (commands, info) = decode(&glyphs, 1).unwrap();
        assert_eq!(
            info,
            Info {
                kind: Kind::Glyf { components: 2 },
                overlap_flag: true
            }
        );
        assert_eq!(commands[0], Command::Move([100.0, 0.0]));
        assert_eq!(commands[2], Command::Line([105.0, 5.0]));
        // The second square starts at the composite's point 2, (105, 5).
        assert_eq!(commands[6], Command::Move([105.0, 5.0]));
        assert_eq!(commands[8], Command::Line([115.0, 15.0]));
        let (commands, _) = decode(&glyphs, 2).unwrap();
        assert_eq!(commands[0], Command::Move([50.0, 0.0]));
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
        let (commands, _) = decode(&glyphs, 1).unwrap();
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
        // 257 components pass the component limit.
        let many: Vec<_> = (0..257).map(|_| (0u16, xy, [0i16, 0], vec![])).collect();
        let glyphs = [square.clone(), composite(&many)];
        assert_eq!(
            decode(&glyphs, 1).map(|_| ()),
            Err(Error::Limit("components of a composite"))
        );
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
    fn expands_flags_with_their_repeats_and_sizes_their_streams() {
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
        let size = |flag: u8, short: u8, same: u8| match (flag & short, flag & same) {
            (0, 0) => 2,
            (0, _) => 0,
            _ => 1,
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
                let (at, [x, y]) = read_flags(&body, 0, 3, count, &mut flags).unwrap();
                let (want, end) = expected(&body, count).unwrap();
                assert_eq!(&flags[..3], [0xff; 3]);
                assert_eq!(flags[3..3 + count], want);
                assert!(flags.len() >= 3 + count + 8);
                assert_eq!(at, end);
                let sum = |short, same| {
                    want.iter()
                        .map(|&flag| size(flag, short, same))
                        .sum::<usize>()
                };
                assert_eq!(x, sum(X_SHORT, X_SAME_OR_POSITIVE));
                assert_eq!(y, sum(Y_SHORT, Y_SAME_OR_POSITIVE));
            }
        }
        // A repeated flag without its count, and too few flags.
        assert_eq!(
            read_flags(&[REPEAT], 0, 0, 3, &mut Vec::new()),
            Err(TRUNCATED)
        );
        assert_eq!(
            read_flags(&[0; 4], 0, 0, 5, &mut Vec::new()),
            Err(TRUNCATED)
        );
    }

    #[test]
    fn takes_no_overlap_flag_from_an_earlier_load_for_a_glyph_without_points() {
        // The flags the first glyph leaves in the scratch start with its
        // overlap bit; the second glyph, of no contours, has no first
        // flag to carry one.
        let triangle = vec![(0, 0, true), (10, 0, true), (0, 10, true)];
        let glyphs = [simple_glyph(&[triangle], true), simple_glyph(&[], false)];
        let (glyf, loca, hmtx) = tables(&glyphs);
        let source = Source {
            glyf: &glyf,
            loca: Loca::new(&loca, false, 2).unwrap(),
            hmtx: Metrics::new(&hmtx, 2).unwrap(),
            vmtx: None,
            vertical: (800, -200),
            gvar: None,
        };
        let mut scratch = Scratch::default();
        let mut overlap = |glyph| {
            let mut out = Vec::new();
            let mut pen = Pen::new(&mut out, IDENTITY, 1000);
            let mut work = Work::new(MAX_WORK);
            outline(&source, glyph, &[], &mut scratch, &mut pen, &mut work)
                .unwrap()
                .overlap_flag
        };
        assert!(overlap(0));
        assert!(!overlap(1));
    }

    #[test]
    fn clamps_points_past_the_limit_under_the_identity() {
        // At 1.000 units per em the limit is 16.000: the off-curve points
        // at 20.000 are clamped, and the point implied between them is
        // their midpoint clamped.
        let glyph = simple_glyph(
            &[vec![
                (0, 0, true),
                (20000, 0, false),
                (20000, 100, false),
                (0, 100, true),
            ]],
            false,
        );
        let (commands, _) = decode(&[glyph], 0).unwrap();
        assert_eq!(
            commands,
            [
                Command::Move([0.0, 0.0]),
                Command::Quad([16000.0, 0.0], [16000.0, 50.0]),
                Command::Quad([16000.0, 100.0], [0.0, 100.0]),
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
            &[vec![(0, 0, true), (20000, 0, false), (0, 100, true)]],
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
                Command::Quad([16000.0, 0.0], [0.0, 100.0]),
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
        // 16.000, clamped to it.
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
        let clamped = [-16000.0, 0.0];
        let mut expected = vec![Command::Move(clamped)];
        expected.extend(std::iter::repeat_n(Command::Line(clamped), POINTS));
        expected.push(Command::Close);
        assert_eq!(out, expected);
    }

    #[test]
    fn keeps_points_within_the_limit_past_the_reach_of_their_deltas() {
        // Seventy short deltas could reach 17.850 units, past the limit of
        // 16.000, but the points stay within 700.
        let points: Vec<_> = (0..70)
            .map(|index| (10 * index as i16, 10 * (index % 2) as i16, true))
            .collect();
        let glyph = simple_glyph(std::slice::from_ref(&points), false);
        let (commands, _) = decode(&[glyph], 0).unwrap();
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
        // and two more to 1 and 3, within the limit of 16.000.
        const RISE: usize = 520;
        let deltas: Vec<i16> = std::iter::once(0)
            .chain(std::iter::repeat_n(i16::MAX, RISE))
            .chain(std::iter::repeat_n(-i16::MAX, RISE))
            .chain([1, 2])
            .collect();
        let mut glyph = Bytes::default();
        glyph.i16(1).i16(0).i16(0).i16(16000).i16(0);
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
        let (commands, _) = decode(&[glyph.0], 0).unwrap();
        let mut sum = 0i32;
        let mut points = deltas.iter().map(|&delta| {
            sum += i32::from(delta);
            Command::Line([sum.clamp(-16000, 16000) as f32, 0.0])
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
    }
}

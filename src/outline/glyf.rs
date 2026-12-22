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
//! A simple glyph without variations is drawn as its points decode, its
//! coordinates' sums drawn as they are under the identity transform when
//! they all lie within the pen's limit, as mapping them would leave them.

use super::super::flatten::{Flattener, Polygons};
use super::super::tables::glyf::{
    self, Loca, ON_CURVE, OVERLAP_SIMPLE, REPEAT, X_SAME_OR_POSITIVE, X_SHORT, Y_SAME_OR_POSITIVE,
    Y_SHORT,
};
use super::super::tables::gvar::Gvar;
use super::super::tables::metrics::Metrics;
use super::super::tables::{Error, Reader, Result, TRUNCATED, u16_at};
use super::variation::{self, Deltas};
use super::{Command, FlattenMap, FlattenPen, Info, Kind, Mapping, Pen, Point, Sink, Work};

/// The deepest composite nesting.
pub const MAX_DEPTH: u32 = 16;
/// The most components of one composite.
pub const MAX_COMPONENTS: usize = 256;
/// The most glyphs one top-level glyph may visit
/// (`HB_MAX_GRAPH_EDGE_COUNT`).
pub const MAX_VISITS: u32 = 16_384;
/// The most points one top-level glyph may have (`HB_GLYF_MAX_POINTS`).
pub const MAX_POINTS: usize = 200_000;

/// A byte of 1 in each lane of a word.
const LANES: u64 = 0x0101_0101_0101_0101;
/// [`REPEAT`] in each byte of a word.
const REPEATS: u64 = REPEAT as u64 * LANES;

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
    let drawn = match prepare_glyph(source, glyph, coords, scratch, &mut budget) {
        Ok(PreparedGlyph::Simple {
            streams,
            window,
            shift,
            count,
            contours,
        }) => {
            draw_simple_pen(
                pen,
                streams,
                window,
                shift,
                &scratch.flags[..count],
                &scratch.own_ends[..contours],
                &mut scratch.points,
            );
            Ok(())
        }
        Ok(PreparedGlyph::Loaded) => {
            draw_loaded_pen(
                pen,
                &scratch.points,
                &scratch.flags[..scratch.points.len()],
                &scratch.ends,
            );
            Ok(())
        }
        Err(e) => Err(e),
    };
    *work = budget.work;
    drawn.map(|()| budget.info())
}

/// Decodes `glyph` at normalized `coords` and streams its mapped contours
/// straight into `polygons` within `flatten_limit` sampled points without
/// buffering [`Command`]s. Returns `(result, finished)` where `finished` is
/// `None` if flattening exceeded `flatten_limit`. O(min(w, limit) + min(s,
/// flatten_limit)) for w outline work units and s sampled points.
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
    let flattener = Flattener::new(polygons, flatten_limit);
    let (drawn, finished) = match prepare_glyph(source, glyph, coords, scratch, &mut budget) {
        Ok(PreparedGlyph::Simple {
            streams: (streams, x_size),
            window,
            shift,
            count,
            contours,
        }) => {
            let flags = &scratch.flags[..count];
            let ends = &scratch.own_ends[..contours];
            let finished = if flags.is_empty() {
                flattener.finish()
            } else if let (Some(buf), true) = (window, map.premult_units.is_some()) {
                let sink = FlattenPen::<true, false>::new(flattener, map);
                draw_streams::<true, WindowStreams, _>(
                    (buf, x_size as u8),
                    shift,
                    flags,
                    ends,
                    &mut scratch.points,
                    sink,
                )
                .1
            } else {
                let sink = FlattenPen::<false, false>::new(flattener, map);
                draw_simple_streams::<false, _>(
                    (streams, x_size),
                    window,
                    shift,
                    flags,
                    ends,
                    &mut scratch.points,
                    sink,
                )
                .1
            };
            (Ok(()), finished)
        }
        Ok(PreparedGlyph::Loaded) => {
            let mut sink = FlattenPen::<false, false>::new(flattener, map);
            draw_contours(
                &scratch.points,
                &scratch.flags[..scratch.points.len()],
                &scratch.ends,
                &mut sink,
            );
            (Ok(()), sink.finish())
        }
        Err(e) => (Err(e), flattener.finish()),
    };
    *work = budget.work;
    (drawn.map(|()| budget.info()), finished)
}

/// `f32` values of `0u8..=255u8` so `Sum for f32` adds or subtracts a
/// short delta without integer-to-float conversion.
const BYTE_F32: [f32; 256] = {
    let mut table = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = i as f32;
        i += 1;
    }
    table
};

/// Decoded header and stream slices of a simple unvaried glyph, or `Loaded`
/// when `scratch.points`/`scratch.flags`/`scratch.ends` hold a loaded
/// composite or varied glyph.
enum PreparedGlyph<'a> {
    Simple {
        streams: (&'a [u8], usize),
        window: Option<&'a [u8; 257]>,
        shift: i32,
        count: usize,
        contours: usize,
    },
    Loaded,
}

/// Prepares `glyph` for drawing: a simple glyph without variations returns its
/// coordinate stream slices directly; any empty, composite, or varied glyph
/// loads its shifted points into `scratch`. O(min(w, limit)) for w work units.
#[inline(always)]
fn prepare_glyph<'a>(
    source: &'a Source<'a>,
    glyph: u16,
    coords: &[i32],
    scratch: &mut Scratch,
    budget: &mut Budget,
) -> Result<PreparedGlyph<'a>> {
    let (data, tail) = visit_with_tail(source, glyph, budget)?;
    let simple = data.filter(|data| data.contours >= 0 && source.gvar.is_none());
    if let Some(data) = simple {
        let (streams_at, x_size, y_size, count, contours) =
            read_simple_at(&data, 0, scratch, budget)?;
        let streams = &data.body[streams_at..streams_at + x_size + y_size];
        let window: Option<&[u8; 257]> = if x_size + y_size <= 255 {
            tail.get(streams_at..streams_at + 257)
                .and_then(|slice| slice.try_into().ok())
        } else {
            None
        };
        // Each point moves to the left phantom point before mapping, so
        // implied points lie midway between the moved points.
        let left = i32::from(data.bounds[0]) - i32::from(source.hmtx.bearing(glyph));
        return Ok(PreparedGlyph::Simple {
            streams: (streams, x_size),
            window,
            shift: -left,
            count,
            contours,
        });
    }
    load_complex(source, glyph, data, coords, scratch, budget)?;
    Ok(PreparedGlyph::Loaded)
}

/// Cold path of [`prepare_glyph`] for empty, composite, or varied glyphs.
/// O(min(w, limit)) for w outline work units.
#[inline(never)]
fn load_complex(
    source: &Source,
    glyph: u16,
    data: Option<glyf::Glyph>,
    coords: &[i32],
    scratch: &mut Scratch,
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
    Ok(())
}

/// The phantom points of `glyph` at `coords`, whose first two give its
/// horizontal advance and the last two its vertical one, read without its
/// outline: those of the glyph that its last `USE_MY_METRICS` component
/// leads to, component by component, moved by that glyph's deltas for them
/// alone. They are the outline's own, and as in HarfBuzz a glyph whose
/// outline is malformed elsewhere has them too, but not one with malformed
/// variations on the way. One outside `glyf` has them at 0, one too short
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
    variation::gvar(gvar, glyph, coords, points, ends, deltas, &mut budget.work)?;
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
        budget.work.charge(RECORD)?;
        let component = Component::read(&mut reader)?;
        if components.len() == MAX_COMPONENTS {
            return Err(Error::Limit("components of a composite"));
        }
        components.push(component);
        if component.flags & MORE_COMPONENTS == 0 {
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
        let place = |point: Point| {
            let moved = transform(point);
            [moved[0] + shift[0], moved[1] + shift[1]]
        };
        for point in &mut scratch.points[start..] {
            *point = place(*point);
        }
        if component.flags & ARGS_ARE_XY_VALUES == 0 {
            // Point matching: the composite's point args[0], counted from
            // its first point, and the component's point args[1].
            let numbered = |points: &[Point], phantoms: [Point; 4], number: i32| {
                let number = number as usize;
                match points.get(number) {
                    Some(&point) => Some(point),
                    None => phantoms.get(number - points.len()).copied(),
                }
            };
            let (composite, own) = scratch.points[base..].split_at(start - base);
            let target = numbered(composite, phantoms, component.args[0]);
            let point = numbered(own, own_phantoms.map(place), component.args[1]);
            if let (Some(target), Some(point)) = (target, point) {
                budget.work.charge(moved)?;
                let delta = [target[0] - point[0], target[1] - point[1]];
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
    if source.gvar.is_some() {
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
    let present = contours.min(body.len() / 2);
    if scratch.own_ends.len() < present {
        scratch.own_ends.resize(present, 0);
    }
    // Each end lies past the last, the first past 0.
    let mut last = 0usize;
    for (slot, end) in scratch.own_ends[..present]
        .iter_mut()
        .zip(body.chunks_exact(2))
    {
        let end = usize::from(u16::from_be_bytes([end[0], end[1]])) + 1;
        if end <= last {
            return Err(Error::Malformed("contour ends out of order"));
        }
        *slot = end;
        last = end;
    }
    if present < contours {
        return Err(TRUNCATED);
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
trait StreamPair: Sized {
    type Init;
    fn open(init: Self::Init) -> Self;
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

impl<'a> StreamPair for IterStreams<'a> {
    type Init = (&'a [u8], usize);

    #[inline(always)]
    fn open((streams, x_size): Self::Init) -> Self {
        Self {
            x: streams.iter(),
            y: streams[x_size..].iter(),
        }
    }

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

impl<'a> StreamPair for WindowStreams<'a> {
    type Init = (&'a [u8; 257], u8);

    #[inline(always)]
    fn open((buf, x_size): Self::Init) -> Self {
        Self {
            buf,
            x: 0,
            y: x_size,
        }
    }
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
/// it adds to the axis's `long` (tracked in `f32`, exact up to 2²⁴, well past
/// the pen's limit); the four bits are matched at once. `None`, the sums
/// moved by the deltas read before, for a read past the end of `bytes`, which
/// [`read_flags`]'s sizes rule out for the streams they size. O(1).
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

/// [`Sink`] writing `glyf` commands directly into reserved [`Pen`] slots.
/// Each command is written with zero points, then its coordinates one by one:
/// assigning it whole raises the `outline-glyf` budget row on x86-64 by 16 to
/// 19 %.
struct SlotSink<'a, M: SlotMap> {
    slots: std::slice::IterMut<'a, Command>,
    map: M,
}

impl<'a, M: SlotMap> SlotSink<'a, M> {
    #[inline(always)]
    fn new(slots: &'a mut [Command], map: M) -> Self {
        Self {
            slots: slots.iter_mut(),
            map,
        }
    }

    #[inline(always)]
    fn remaining(&self) -> usize {
        self.slots.len()
    }
}

impl<M: SlotMap> Sink for SlotSink<'_, M> {
    #[inline(always)]
    fn implied_mid(&self, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
        self.map.implied_mid(ax, ay, bx, by)
    }

    #[inline(always)]
    fn move_to(&mut self, x: f32, y: f32) {
        let [x, y] = self.map.map([x, y]);
        if let Some(slot) = self.slots.next() {
            *slot = Command::Move([0.0; 2]);
            if let Command::Move(to) = slot {
                to[0] = x;
                to[1] = y;
            }
        }
    }

    #[inline(always)]
    fn line_to(&mut self, x: f32, y: f32) {
        let [x, y] = self.map.map([x, y]);
        if let Some(slot) = self.slots.next() {
            *slot = Command::Line([0.0; 2]);
            if let Command::Line(to) = slot {
                to[0] = x;
                to[1] = y;
            }
        }
    }

    #[inline(always)]
    fn quad_to(&mut self, cx: f32, cy: f32, px: f32, py: f32) {
        let [cx, cy] = self.map.map([cx, cy]);
        let [px, py] = self.map.map([px, py]);
        if let Some(slot) = self.slots.next() {
            *slot = Command::Quad([0.0; 2], [0.0; 2]);
            if let Command::Quad(to_c, to) = slot {
                to_c[0] = cx;
                to_c[1] = cy;
                to[0] = px;
                to[1] = py;
            }
        }
    }

    #[inline(always)]
    fn cubic_to(&mut self, _c0x: f32, _c0y: f32, _c1x: f32, _c1y: f32, _px: f32, _py: f32) {
        unreachable!("glyf outlines emit only lines and quadratic curves");
    }

    #[inline(always)]
    fn close(&mut self) {
        if let Some(slot) = self.slots.next() {
            *slot = Command::Close;
        }
    }
}

/// Sink consumed by [`draw_streams`] that yields a compact final summary
/// (`usize` remaining slots or `Option<usize>` flattened sample count).
trait GlyfSink: Sink {
    type Out;
    fn into_out(self) -> Self::Out;
}

impl<M: SlotMap> GlyfSink for SlotSink<'_, M> {
    type Out = usize;

    #[inline(always)]
    fn into_out(self) -> usize {
        self.slots.len()
    }
}

impl<const PREMULT: bool> GlyfSink for FlattenPen<'_, PREMULT, false> {
    type Out = Option<usize>;

    #[inline(always)]
    fn into_out(self) -> Option<usize> {
        self.finish()
    }
}

/// Draws a simple unvaried glyph directly from its coordinate streams into
/// `pen`, trying the identity fast path when `pen`'s mapping keeps points
/// within its limit. O(p) for p points.
#[inline(always)]
fn draw_simple_pen(
    pen: &mut Pen,
    (streams, x_size): (&[u8], usize),
    window: Option<&[u8; 257]>,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
) {
    let mapping = pen.mapping;
    if let Some(limit) = mapping.kept_limit() {
        let (start, long) = draw_slots(pen, flags.len(), ends.len(), |slots| {
            let sink = SlotSink::new(slots, Keep);
            draw_simple_streams::<true, _>(
                (streams, x_size),
                window,
                shift,
                flags,
                ends,
                buffer,
                sink,
            )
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
    draw_slots(pen, flags.len(), ends.len(), |slots| {
        let sink = SlotSink::new(slots, &mapping);
        let (_, unwritten) = draw_simple_streams::<false, _>(
            (streams, x_size),
            window,
            shift,
            flags,
            ends,
            buffer,
            sink,
        );
        ((), unwritten)
    });
}

/// Draws the loaded contours of a composite or varied glyph into `pen`. O(p)
/// for p points.
#[inline(never)]
fn draw_loaded_pen(pen: &mut Pen, points: &[Point], flags: &[u8], ends: &[usize]) {
    let mapping = pen.mapping;
    let kept = mapping.keeps(points);
    draw_slots(pen, points.len(), ends.len(), |slots| {
        if kept {
            let mut sink = SlotSink::new(slots, Keep);
            draw_contours(points, flags, ends, &mut sink);
            ((), sink.remaining())
        } else {
            let mut sink = SlotSink::new(slots, &mapping);
            draw_contours(points, flags, ends, &mut sink);
            ((), sink.remaining())
        }
    });
}

/// Draws every contour of `points` and `flags` ending at `ends` into `sink`.
/// O(p) for command slots, O(p + min(s, limit)) for [`FlattenPen`] with s
/// sampled points.
#[inline(always)]
fn draw_contours<S: Sink>(points: &[Point], flags: &[u8], ends: &[usize], sink: &mut S) {
    let mut begin = 0;
    for &end in ends {
        let (contour, on) = (&points[begin..end], &flags[begin..end]);
        begin = end;
        draw_contour(contour, on, sink);
    }
}

/// Reserves `points + 2 * contours` command slots in `pen` (closing any open
/// contour first), runs `write` which returns `(result, unwritten)`, keeps
/// only the written slots, and returns `(start, result)`. O(points + contours)
/// beyond `write`.
#[inline(always)]
fn draw_slots<R: Default>(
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
    // A contour draws a move, at most a command per point, and a close.
    let slots = pen.slots(points + 2 * contours);
    let reserved = slots.len();
    let (result, unwritten) = write(slots);
    pen.keep(start + reserved - unwritten);
    (start, result)
}

/// Draws a simple glyph's coordinate streams, whose first `x_size` bytes are
/// x's, into `sink` by [`draw_streams`]: from `window` ([`WindowStreams`])
/// when they have one, whose at most 255 bytes keep every sum and `shift`
/// within 2²⁴ and so exact in `f32`, else from `streams`, with `F32_SUMS` as
/// given. O(p) for command slots and p points, O(p + min(s, limit)) for
/// [`FlattenPen`] with s sampled points.
#[inline(always)]
fn draw_simple_streams<const F32_SUMS: bool, S: GlyfSink>(
    (streams, x_size): (&[u8], usize),
    window: Option<&[u8; 257]>,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    sink: S,
) -> (Option<[f32; 2]>, S::Out) {
    match window {
        Some(window) => draw_streams::<true, WindowStreams, _>(
            (window, x_size as u8),
            shift,
            flags,
            ends,
            buffer,
            sink,
        ),
        None => draw_streams::<F32_SUMS, IterStreams, _>(
            (streams, x_size),
            shift,
            flags,
            ends,
            buffer,
            sink,
        ),
    }
}

/// Decodes the points of the contours whose flags are `flags`, ending at
/// `ends`, from `stream_init` ([`deltas`]) and draws each as it decodes into
/// `sink`, returning the summed magnitudes of 2-byte deltas (under
/// `F32_SUMS`; zero otherwise), or `None` on a read past the streams' end
/// (ruled out by [`read_flags`]). Under `F32_SUMS`, coordinates accumulate in
/// `f32` starting from `[shift, 0]` (exact up to ±2²⁴); otherwise they
/// accumulate in wrapping `i32` before adding `shift`. Contours starting
/// off-curve decode into `buffer` first. O(p) for command slots,
/// O(p + min(s, limit)) for [`FlattenPen`] with s sampled points.
#[inline(never)]
fn draw_streams<const F32_SUMS: bool, B: StreamPair, S: GlyfSink>(
    stream_init: B::Init,
    shift: i32,
    flags: &[u8],
    ends: &[usize],
    buffer: &mut Vec<Point>,
    mut sink: S,
) -> (Option<[f32; 2]>, S::Out) {
    let mut decoder = StreamDecoder::<F32_SUMS, B> {
        bytes: B::open(stream_init),
        long: [0.0; 2],
        sums: [0; 2],
        kept: [shift as f32, 0.0],
        shift: shift as f32,
    };
    let mut begin = 0;
    for &end in ends {
        let on = &flags[begin..end];
        begin = end;
        let Some((&first, rest)) = on.split_first() else {
            continue;
        };
        if first & ON_CURVE != 0 {
            let Some(start) = decoder.decode(first) else {
                return (None, sink.into_out());
            };
            sink.move_to(start[0], start[1]);
            let mut source = StreamContour {
                rest: rest.iter(),
                decoder: &mut decoder,
            };
            let Ok(pending) = walk::<false, _, _>(&mut source, None, &mut sink) else {
                return (None, sink.into_out());
            };
            match pending {
                Some(c) => sink.quad_to(c[0], c[1], start[0], start[1]),
                None => sink.line_to(start[0], start[1]),
            }
            sink.close();
        } else {
            match draw_off_curve(decoder, on, buffer, sink) {
                Ok((next_decoder, next_sink)) => {
                    decoder = next_decoder;
                    sink = next_sink;
                }
                Err(out) => return (None, out),
            }
        }
    }
    (Some(decoder.long), sink.into_out())
}

/// Out-of-line contour path for contours starting off-curve, keeping
/// `buffer` decoding and [`draw_contour`] separate from [`draw_streams`]'s
/// on-curve path. O(p) for command slots, O(p + min(s, limit)) for
/// [`FlattenPen`] with s sampled points.
#[cold]
#[inline(never)]
fn draw_off_curve<const F32_SUMS: bool, B: StreamPair, S: GlyfSink>(
    mut decoder: StreamDecoder<F32_SUMS, B>,
    on: &[u8],
    buffer: &mut Vec<Point>,
    mut sink: S,
) -> std::result::Result<(StreamDecoder<F32_SUMS, B>, S), S::Out> {
    buffer.clear();
    for &flag in on {
        let Some(p) = decoder.decode(flag) else {
            return Err(sink.into_out());
        };
        buffer.push(p);
    }
    draw_contour(buffer, on, &mut sink);
    Ok((decoder, sink))
}

/// Streaming coordinate decoder shared by [`draw_streams`] and
/// [`StreamContour`].
struct StreamDecoder<const F32_SUMS: bool, B: StreamPair> {
    bytes: B,
    long: [f32; 2],
    sums: [i32; 2],
    kept: [f32; 2],
    shift: f32,
}

impl<const F32_SUMS: bool, B: StreamPair> StreamDecoder<F32_SUMS, B> {
    /// Decodes the next point for `flag`, returning `None` past stream end.
    /// O(1).
    #[inline(always)]
    fn decode(&mut self, flag: u8) -> Option<Point> {
        if F32_SUMS {
            deltas(&mut self.bytes, flag, &mut self.long, &mut self.kept)?;
            Some(self.kept)
        } else {
            deltas(&mut self.bytes, flag, &mut self.long, &mut self.sums)?;
            Some([self.sums[0] as f32 + self.shift, self.sums[1] as f32])
        }
    }
}

/// Source of `(flag, point)` pairs walked by [`walk`].
trait ContourSource {
    /// Returns the next `(flag, point)` pair, `None` at contour end, or
    /// `Some(Err(()))` if a coordinate stream ended early. O(1).
    fn next_point(&mut self) -> Option<std::result::Result<(u8, Point), ()>>;
}

struct StreamContour<'a, 'd, const F32_SUMS: bool, B: StreamPair> {
    rest: std::slice::Iter<'a, u8>,
    decoder: &'d mut StreamDecoder<F32_SUMS, B>,
}

impl<const F32_SUMS: bool, B: StreamPair> ContourSource for StreamContour<'_, '_, F32_SUMS, B> {
    #[inline(always)]
    fn next_point(&mut self) -> Option<std::result::Result<(u8, Point), ()>> {
        let &flag = self.rest.next()?;
        Some(self.decoder.decode(flag).ok_or(()).map(|p| (flag, p)))
    }
}

struct SliceContour<'a> {
    points: std::slice::Iter<'a, Point>,
    flags: std::slice::Iter<'a, u8>,
}

impl ContourSource for SliceContour<'_> {
    #[inline(always)]
    fn next_point(&mut self) -> Option<std::result::Result<(u8, Point), ()>> {
        let (&p, &f) = (self.points.next()?, self.flags.next()?);
        Some(Ok((f, p)))
    }
}

/// Draws the contour of `points`, each with its flag in `on`, into `sink`:
/// quadratic curves through each off-curve point, with an on-curve point
/// implied midway between two off-curve points, starting at the first
/// on-curve point, or at the midpoint of the last and first points of a
/// contour that has none. O(p) for command slots, O(p + min(s, limit)) for
/// [`FlattenPen`] with s sampled points.
#[inline(always)]
fn draw_contour<S: Sink>(points: &[Point], on: &[u8], sink: &mut S) {
    let Some(&last) = points.last() else {
        return;
    };
    match on.iter().position(|&flag| flag & ON_CURVE != 0) {
        // From an on-curve start the walk ends back at it.
        Some(first) => {
            let p = points[first];
            sink.move_to(p[0], p[1]);
            let mut after = SliceContour {
                points: points[first + 1..].iter(),
                flags: on[first + 1..].iter(),
            };
            let control = walk::<false, _, _>(&mut after, None, sink).expect("infallible");
            let mut upto = SliceContour {
                points: points[..=first].iter(),
                flags: on[..=first].iter(),
            };
            let _ = walk::<true, _, _>(&mut upto, control, sink).expect("infallible");
        }
        // From an implied one it takes every point once and curves back after.
        None => {
            let (ox, oy) = sink.implied_mid(last[0], last[1], points[0][0], points[0][1]);
            sink.move_to(ox, oy);
            let mut all = SliceContour {
                points: points.iter(),
                flags: on.iter(),
            };
            if let Some(c) = walk::<false, _, _>(&mut all, None, sink).expect("infallible") {
                sink.quad_to(c[0], c[1], ox, oy);
            }
        }
    }
    sink.close();
}

/// Walks `(flag, point)` pairs produced by `source` after `pending`, which
/// must be `None` unless `START_PENDING`, emitting lines and quadratic curves
/// into `sink`, and returns the off-curve point still pending at the end.
/// O(p) for command slots, O(p + min(s, limit)) for [`FlattenPen`] with s
/// sampled points.
#[inline(always)]
fn walk<const START_PENDING: bool, C: ContourSource, S: Sink>(
    source: &mut C,
    pending: Option<Point>,
    sink: &mut S,
) -> std::result::Result<Option<Point>, ()> {
    debug_assert!(START_PENDING || pending.is_none());
    let (mut has_c, mut c) = if START_PENDING {
        match pending {
            Some(c) => (true, c),
            None => (false, [0.0, 0.0]),
        }
    } else {
        (false, [0.0, 0.0])
    };
    loop {
        // None pending: on-curve points draw lines until an off-curve one.
        if !has_c {
            c = loop {
                let Some(item) = source.next_point() else {
                    return Ok(None);
                };
                let (flag, point) = item?;
                if flag & ON_CURVE == 0 {
                    break point;
                }
                sink.line_to(point[0], point[1]);
            };
        }
        has_c = false;
        // An off-curve point pending: the next point ends its curve.
        loop {
            let Some(item) = source.next_point() else {
                return Ok(Some(c));
            };
            let (flag, point) = item?;
            if flag & ON_CURVE != 0 {
                sink.quad_to(c[0], c[1], point[0], point[1]);
                break;
            }
            let (mx, my) = sink.implied_mid(c[0], c[1], point[0], point[1]);
            sink.quad_to(c[0], c[1], mx, my);
            c = point;
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::super::tables::tests::Bytes;
    use super::super::{IDENTITY, MAX_WORK};
    use super::*;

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
        let (commands, _) = drawn.unwrap();
        assert_eq!(commands[0], Command::Move([2.0, 2.0]));
        // Each delta packed as a run of its own.
        let single = gvar_table(1, 2, &[2, 0x01, 0, 2], &[0, 1, 0, 1, 0, 1, 0, 1]);
        let squares = std::slice::from_ref(&square);
        let (same, work) = decode_varied(squares, Some(&single), &[16384], 0, MAX_WORK);
        assert_eq!(work, read + 2 + 2 + 2 * (8 + 2 + 4));
        assert_eq!(same.unwrap().0, commands);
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
        // The most records a composite may have, each of the composite
        // itself, which its path skips.
        let own = (0, ARGS_ARE_XY_VALUES | USE_MY_METRICS, [0, 0], vec![]);
        let glyphs = [composite(&vec![own; MAX_COMPONENTS])];
        let whole = 1 + RECORD * MAX_COMPONENTS as u64;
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
        // A point-matched component's points move twice.
        let matched = composite(&[(0, xy, [0, 0], vec![]), (0, 0, [2, 0], vec![])]);
        assert_eq!(
            decode_work(&[square, matched], 1).1,
            3 + 2 * RECORD + 2 * (1 + 4) + 4 + 2 * 4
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
            decode(&[square.clone(), pair], 1).unwrap().0[6]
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
        let glyphs = [
            simple_glyph(&[triangle], true),
            simple_glyph::<i16>(&[], false),
        ];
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
        let (commands, _) = decode(&[glyph], 0).unwrap();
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
        let (commands, _) = decode(&[glyph.0], 0).unwrap();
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
}

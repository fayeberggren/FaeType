//! `glyf`, `loca`, and `gvar` of outlines (OpenType 1.9, the chapters of
//! those names): simple glyphs without instructions, and their variations.

use std::array::from_fn;
use std::collections::{BTreeMap, HashMap};

use super::quadratics::Fit;
use super::shape::{Key, Shape, Verb};
use super::variations::{Region, Regions};
use crate::tables::Result;
use crate::tables::glyf::Packed;

/// The most points and contours `maxp` can count, and the tuple variations a
/// glyph may have.
const MAX_POINTS: usize = 0xffff;
const MAX_CONTOURS: usize = 0x7fff;
const MAX_TUPLES: usize = 0xfff;

/// What a control point that [`Fit::fit`] works on costs beside a unit of the decoders'
/// work ([`crate::outline::Work`]), measured.
const WORK: u64 = 10;

/// The work of a tuple beside that on its points, measured.
const TUPLE: u64 = 16;

/// The most points in all layers that are [`Known`] at once.
const KNOWN: usize = 1 << 16;

/// Contours drawn before.
#[derive(Debug, Default)]
pub struct Known {
    /// Where each has its points, by its [`Shape::key`], how many, and whether
    /// any curve was drawn anew.
    places: HashMap<Key, (usize, usize, bool)>,
    /// First 1 for each point of a contour that lies on the curve and 0 for others,
    /// then, for each layer, how far each lies from the first of the outline, rounded
    /// down.
    points: Vec<[i16; 2]>,
}

/// The contours of a simple glyph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Contours {
    /// The points at the default location, then for each of `regions` how
    /// far it moves each of them.
    pub layers: Vec<Vec<[i32; 2]>>,
    pub regions: Vec<u16>,
    /// Whether each point lies on the curve.
    on: Vec<bool>,
    /// Where each contour ends.
    ends: Vec<usize>,
}

impl Contours {
    /// Those of a glyph that draws nothing.
    pub fn none() -> Contours {
        Contours {
            layers: vec![Vec::new()],
            ..Contours::default()
        }
    }

    /// The contours of `shape`, in the direction `glyf` fills, its cubic
    /// curves as quadratic ones within `tolerance`, at the default location
    /// and at each region's peak; and whether any had to be made anew. `None`
    /// where they do not fit `glyf`. Those that are `known`, with the same
    /// tolerance, are taken from there, and the others join them. The fits'
    /// [`WORK`] and that of the layers join `work`. O(as for [`Fit::fit`] of each curve
    /// and [`Shape::rise`] of all points).
    pub fn new(
        shape: &Shape,
        tolerance: f64,
        known: &mut Known,
        work: &mut u64,
    ) -> Option<(Contours, bool)> {
        let mut contours = Contours {
            layers: vec![Vec::new(); shape.layers.len()],
            ..Contours::default()
        };
        let mut redrawn = false;
        let mut peaks = Vec::new();
        let mut layers: Vec<Vec<[f64; 2]>> = vec![Vec::new(); shape.layers.len()];
        let mut on = Vec::new();
        let (mut curves, mut fit, mut first) = (Vec::new(), Fit::default(), Vec::new());
        for (verbs, range) in shape.contours() {
            shape.read(range, &mut peaks, work)?;
            let key = shape.key(verbs, &peaks, 1.0);
            first.clear();
            let place = |points: &Vec<[f64; 2]>| points[0].map(|value| value.floor() as i32);
            first.extend(peaks.iter().map(place));
            if let Some(&(start, count, anew)) = known.places.get(&key) {
                if contours.on.len() + count > MAX_POINTS {
                    return None;
                }
                let (on, layers) = known.points[start..].split_at(count);
                contours.on.extend(on.iter().map(|on| on[0] != 0));
                contours.ends.push(contours.on.len());
                let layers = layers.chunks_exact(count).zip(&first);
                for (own, (layer, first)) in contours.layers.iter_mut().zip(layers) {
                    let place = |by: &[i16; 2]| from_fn(|axis| first[axis] + i32::from(by[axis]));
                    own.extend(layer.iter().map(place));
                }
                redrawn |= anew;
                continue;
            }
            shape.rise(&mut peaks, work);
            layers.iter_mut().for_each(Vec::clear);
            on.clear();
            let (mut at, mut anew) = (0, false);
            for verb in verbs {
                let start = at;
                at += verb.points();
                if *verb == Verb::Cubic {
                    let curve = |points: &Vec<[f64; 2]>| from_fn(|by| points[start - 1 + by]);
                    curves.clear();
                    curves.extend(peaks.iter().map(curve));
                    let mut spent = 0;
                    let controls = fit.fit(&curves, tolerance, &mut spent);
                    *work += WORK * spent as u64;
                    let count = controls.len() / curves.len();
                    anew |= count > 1;
                    on.extend((0..count).map(|_| false));
                    for (layer, controls) in layers.iter_mut().zip(controls.chunks_exact(count)) {
                        layer.extend(controls);
                    }
                }
                // Its control point of a quadratic one, and its last point.
                let kept = if *verb == Verb::Quad { 2 } else { 1 };
                for (layer, points) in layers.iter_mut().zip(&peaks) {
                    layer.extend(&points[at - kept..at]);
                }
                on.extend((1..kept).map(|_| false).chain([true]));
            }
            redrawn |= anew;
            let from = contours.on.len();
            contours.push(&shape.wholes(&layers, 1.0), &on);
            if contours.on.len() > MAX_POINTS {
                return None;
            }
            if contours.on.len() > from {
                contours.keep(from, &first, key, anew, known);
            }
        }
        let moves = |layer: &Vec<[i32; 2]>| layer.iter().any(|by| *by != [0; 2]);
        let own = shape.regions.iter().zip(&contours.layers[1..]);
        contours.regions = own
            .filter(|(_, layer)| moves(layer))
            .map(|(id, _)| *id)
            .collect();
        let mut first = true;
        contours
            .layers
            .retain(|layer| std::mem::take(&mut first) || moves(layer));
        let fits = contours.ends.len() <= MAX_CONTOURS
            && contours.regions.len() <= MAX_TUPLES
            && (contours.layers.iter().flatten().flatten())
                .all(|&value| i16::try_from(value).is_ok());
        fits.then_some((contours, redrawn))
    }

    /// Appends the contour of `layers`' points, `on` the curve or off it, turned
    /// round, without the points that change nothing: one that lies where the one
    /// before it does, and one on the curve that the two off it imply. O(p × l) for
    /// p points in l layers.
    fn push(&mut self, layers: &[Vec<[i32; 2]>], on: &[bool]) {
        // From its first point round to that again, which goes unless it is
        // the only one.
        let mut points: Vec<usize> = [0].into_iter().chain((0..on.len()).rev()).collect();
        let same = |a: usize, b: usize| layers.iter().all(|layer| layer[a] == layer[b]);
        points.dedup_by(|b, a| on[*a] && on[*b] && same(*a, *b));
        if points.len() > 1 && same(points[0], points[points.len() - 1]) {
            points.pop();
        }
        let count = points.len();
        if count < 2 {
            return;
        }
        for (place, &point) in points.iter().enumerate() {
            let (before, after) = (
                points[(place + count - 1) % count],
                points[(place + 1) % count],
            );
            let implied = place > 0
                && on[point]
                && !on[before]
                && !on[after]
                && !extreme(layers[0][before], layers[0][after])
                && halfway(layers, [before, point, after]);
            if !implied {
                self.on.push(on[point]);
                for (own, layer) in self.layers.iter_mut().zip(layers) {
                    own.push(layer[point]);
                }
            }
        }
        self.ends.push(self.on.len());
    }

    /// Has the points from `from` on, a contour whose layers `first` is near,
    /// `known` by `key`, if they are not too many and none lies too far from there.
    /// O(p × l) for p points in l layers.
    fn keep(&self, from: usize, first: &[[i32; 2]], key: Key, redrawn: bool, known: &mut Known) {
        let on = &self.on[from..];
        let count = on.len() * (self.layers.len() + 1);
        if known.points.len() + count > KNOWN {
            known.places.clear();
            known.points.clear();
        }
        if count > KNOWN {
            return;
        }
        let start = known.points.len();
        known.points.extend(on.iter().map(|on| [i16::from(*on), 0]));
        let mut near = true;
        for (layer, first) in self.layers.iter().zip(first) {
            known.points.extend(layer[from..].iter().map(|point| {
                from_fn(|axis| {
                    let by = i16::try_from(point[axis] - first[axis]);
                    near &= by.is_ok();
                    by.unwrap_or_default()
                })
            }));
        }
        if near {
            known.places.insert(key, (start, on.len(), redrawn));
        } else {
            known.points.truncate(start);
        }
    }

    /// The bounds of the points at the default location, `None` for a glyph
    /// without any. O(p) for p points.
    pub fn bounds(&self) -> Option<[i16; 4]> {
        let points = &self.layers[0];
        let &[x, y] = points.first()?;
        let bounds = points.iter().fold([x, y, x, y], |[a, b, c, d], &[x, y]| {
            [a.min(x), b.min(y), c.max(x), d.max(y)]
        });
        Some(bounds.map(|value| value as i16))
    }

    /// Whether each point lies on the curve. O(1).
    pub fn on(&self) -> &[bool] {
        &self.on
    }

    /// Where each contour ends. O(1).
    pub fn ends(&self) -> &[usize] {
        &self.ends
    }

    /// Each region with how far it moves the points. O(1).
    pub fn varied(&self) -> impl Iterator<Item = (u16, &[[i32; 2]])> {
        let layers = self.layers[1..].iter().map(|layer| &layer[..]);
        self.regions.iter().copied().zip(layers)
    }

    /// Its points and contours. O(1).
    pub fn counts(&self) -> [usize; 2] {
        [self.on.len(), self.ends.len()]
    }

    /// Appends the glyph to `glyf`, padded to two bytes, flagged where its
    /// contours may `overlap`. Fails where two points lie farther apart than
    /// `glyf` holds, leaving it as it was. O(p) for p points.
    pub fn write(&self, glyf: &mut Vec<u8>, overlap: bool, packed: &mut Packed) -> Result<()> {
        let Some(bounds) = self.bounds() else {
            return Ok(());
        };
        packed.clear();
        let mut last = [0, 0];
        for (&[x, y], &on) in self.layers[0].iter().zip(&self.on) {
            packed.push([x - last[0], y - last[1]], on)?;
            last = [x, y];
        }
        packed.write(glyf, bounds, &self.ends, overlap, &[]);
        glyf.resize(glyf.len().next_multiple_of(2), 0);
        Ok(())
    }
}

/// Whether the point of a smooth curve between control points at `a` and `b`
/// is an extreme of it, or level or upright there.
fn extreme(a: [i32; 2], b: [i32; 2]) -> bool {
    a[0] == b[0] || a[1] == b[1]
}

/// Whether point `p` of `layers` lies within half a unit of the midpoint of
/// points `a` and `b`, wherever their regions apply. O(l) for l layers.
fn halfway(layers: &[Vec<[i32; 2]>], [a, p, b]: [usize; 3]) -> bool {
    [0, 1].iter().all(|&axis| {
        let off = |layer: &Vec<[i32; 2]>| 2 * layer[p][axis] - layer[a][axis] - layer[b][axis];
        let offs = layers.iter().map(|layer| i64::from(off(layer).abs()));
        offs.sum::<i64>() <= 1
    })
}

/// How far each region moves a glyph's advance, vertical origin, and vertical
/// advance.
pub type Moves = Vec<(u16, [i32; 3])>;

/// What a region does to a glyph: how far it moves each point, if any, and the
/// metrics, as [`Moves`] have them.
type Part<'a> = (Option<&'a [[i32; 2]]>, [i32; 3]);

/// The tuple variations of a glyph, each its region and the bytes of its packed
/// deltas, and these deltas.
type Tuples<'a> = (&'a [(u16, u32)], &'a [u8]);

/// `gvar` in the making.
#[derive(Debug, Default)]
pub struct Variations {
    /// The tuple variations of one glyph after another, each its region and
    /// the bytes of its packed deltas, and where those of each glyph end.
    tuples: Vec<(u16, u32)>,
    ends: Vec<usize>,
    /// The packed deltas of all tuples, in order.
    deltas: Vec<u8>,
}

impl Variations {
    /// The bytes of the deltas so far. O(1).
    pub fn bytes(&self) -> usize {
        self.deltas.len()
    }

    /// The tuples of each glyph.
    pub fn glyphs(&self) -> impl Iterator<Item = Tuples<'_>> {
        let (mut first, mut rest) = (0, &self.deltas[..]);
        self.ends.iter().map(move |&end| {
            let tuples = &self.tuples[first..end];
            first = end;
            let size = tuples.iter().map(|(_, size)| *size as usize).sum();
            let (deltas, after) = rest.split_at(size);
            rest = after;
            (tuples, deltas)
        })
    }

    /// Adds the next glyph, with these tuples. O(b) for their b bytes.
    pub fn copy(&mut self, (tuples, deltas): Tuples) {
        self.tuples.extend(tuples);
        self.deltas.extend(deltas);
        self.ends.push(self.tuples.len());
    }

    /// Adds the next glyph, of `count` points that `layers` move, each its region
    /// and how far, and whose metrics move by `moves`. The work on these joins
    /// `work`. O(r × (p + log r)) for p points and r regions.
    pub fn push<'a>(
        &mut self,
        count: usize,
        layers: impl Iterator<Item = (u16, &'a [[i32; 2]])>,
        moves: &[(u16, [i32; 3])],
        work: &mut u64,
    ) {
        let metrics = moves.iter().map(|&(region, by)| (region, (None, by)));
        let mut regions: BTreeMap<u16, Part> = metrics.collect();
        for (region, layer) in layers {
            regions.entry(region).or_default().0 = Some(layer);
        }
        for (region, (layer, [advance, origin, height])) in regions {
            // The outline's own have their points counted.
            *work += TUPLE + if layer.is_none() { count as u64 } else { 0 };
            // The four phantom points follow the outline's.
            let phantoms = [[0, 0], [advance, 0], [0, origin], [0, origin - height]];
            let start = self.deltas.len();
            for axis in 0..2 {
                let mut deltas: Vec<i32> = match layer {
                    None => vec![0; count],
                    Some(layer) => layer.iter().map(|by| by[axis]).collect(),
                };
                deltas.extend(phantoms.map(|by| by[axis]));
                pack(&mut self.deltas, &deltas);
            }
            let size = self.deltas.len() - start;
            self.tuples.push((region, size as u32));
        }
        self.ends.push(self.tuples.len());
    }

    /// The table, over `axes` axes, marking in `still` every glyph whose own
    /// variations pass what its offsets reach, and every composite whose `parts`
    /// name one of them. O(b + p) for its b bytes and p composite parts, and
    /// O(r × (a + log r)) for r regions of a axes.
    pub fn write(
        &self,
        regions: &Regions,
        axes: usize,
        still: &mut [bool],
        parts: &[Vec<(u16, usize)>],
    ) -> Vec<u8> {
        let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
        for (region, _) in &self.tuples {
            *counts.entry(*region).or_default() += 1;
        }
        // The peaks that several tuples have go into the table once.
        let mut uses: HashMap<Vec<i16>, usize> = HashMap::new();
        let peak = |region: &Region| -> Vec<i16> { region.iter().map(|axis| axis[1]).collect() };
        for (region, count) in &counts {
            *uses.entry(peak(regions.get(*region))).or_default() += count;
        }
        let mut shared: Vec<(usize, Vec<i16>)> = (uses.into_iter())
            .filter(|(_, uses)| *uses > 1)
            .map(|(peak, uses)| (uses, peak))
            .collect();
        shared.sort_by(|a, b| b.cmp(a));
        shared.truncate(MAX_TUPLES + 1);
        let numbers: HashMap<&[i16], u16> =
            shared.iter().map(|(_, peak)| &peak[..]).zip(0..).collect();
        let words = |out: &mut Vec<u8>, values: &mut dyn Iterator<Item = i16>| {
            out.extend(values.flat_map(i16::to_be_bytes));
        };
        // What the header of a tuple says of its region.
        let header = |region: &Region| {
            let (peak, mut header) = (peak(region), Vec::new());
            let implied = (region.iter()).all(|&[a, b, c]| a == b.min(0) && c == b.max(0));
            let number = numbers.get(&peak[..]);
            let index = number.map_or(EMBEDDED_PEAK, |number| *number)
                | if implied { 0 } else { INTERMEDIATE };
            header.extend(index.to_be_bytes());
            if number.is_none() {
                words(&mut header, &mut peak.into_iter());
            }
            if !implied {
                for end in [0, 2] {
                    words(&mut header, &mut region.iter().map(|axis| axis[end]));
                }
            }
            header
        };
        let headers: BTreeMap<u16, Vec<u8>> = (counts.into_keys())
            .map(|region| (region, header(regions.get(region))))
            .collect();
        let (mut data, mut offsets) = (Vec::new(), vec![0]);
        let mut dropped = vec![false; self.ends.len()];
        for (glyph, (tuples, deltas)) in self.glyphs().enumerate() {
            let own = tuples.iter().map(|(region, _)| 2 + headers[region].len());
            let start = 4 + own.sum::<usize>();
            let fits = start <= 0xffff
                && tuples.len() <= MAX_TUPLES
                && tuples.iter().all(|(_, size)| *size <= 0xffff);
            if !fits {
                dropped[glyph] = true;
                if let Some(held) = still.get_mut(glyph) {
                    *held = true;
                }
            } else if !tuples.is_empty() {
                // Every tuple shares the point numbers, 0 of them for all.
                data.extend((tuples.len() as u16 | SHARED_POINTS).to_be_bytes());
                data.extend((start as u16).to_be_bytes());
                for (region, size) in tuples {
                    data.extend((*size as u16).to_be_bytes());
                    data.extend(&headers[region]);
                }
                data.push(0);
                data.extend(deltas);
                data.resize(data.len().next_multiple_of(2), 0);
            }
            offsets.push(data.len() as u32);
        }
        for (glyph, own) in parts.iter().enumerate() {
            if own
                .iter()
                .any(|&(part, _)| dropped.get(usize::from(part)).copied().unwrap_or(false))
                && let Some(held) = still.get_mut(glyph)
            {
                *held = true;
            }
        }
        let (offsets, long) = crate::tables::glyf::loca(&offsets, false);
        let shared_at = 20 + offsets.len();
        let data_at = shared_at + 2 * axes * shared.len();
        let mut out = vec![0, 1, 0, 0];
        out.extend((axes as u16).to_be_bytes());
        out.extend((shared.len() as u16).to_be_bytes());
        out.extend((shared_at as u32).to_be_bytes());
        out.extend((self.ends.len() as u16).to_be_bytes());
        out.extend(u16::from(long).to_be_bytes());
        out.extend((data_at as u32).to_be_bytes());
        out.extend(offsets);
        words(&mut out, &mut shared.into_iter().flat_map(|(_, peak)| peak));
        out.extend(data);
        out
    }
}

const SHARED_POINTS: u16 = 0x8000;
const EMBEDDED_PEAK: u16 = 0x8000;
const INTERMEDIATE: u16 = 0x4000;

/// Appends `deltas` in runs of up to 64: of zeros, which take no bytes, of
/// bytes, and of words. A single 0 between two bytes stays with them, as does
/// a byte between two words, as a run of its own takes no fewer bytes. O(d)
/// for d deltas.
fn pack(out: &mut Vec<u8>, deltas: &[i32]) {
    // The bytes a delta takes.
    let size = |delta: i32| match delta {
        0 => 0,
        -128..=127 => 1,
        _ => 2,
    };
    let mut at = 0;
    while at < deltas.len() {
        let own = size(deltas[at]);
        let mut end = at + 1;
        while end < deltas.len() && end - at < 64 {
            let next = size(deltas[end]);
            let after = deltas.get(end + 1).map(|&delta| size(delta));
            if next != own && !(next + 1 == own && after == Some(own)) {
                break;
            }
            end += 1;
        }
        let run = (end - at - 1) as u8;
        out.push(match own {
            0 => 0x80 | run,
            1 => run,
            _ => 0x40 | run,
        });
        if own > 0 {
            for delta in &deltas[at..end] {
                out.extend(&delta.to_be_bytes()[4 - own..]);
            }
        }
        at = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::Point;

    /// The contours of `verbs` through `layers`, the regions numbered from 0.
    fn contours(verbs: &[Verb], layers: Vec<Vec<Point>>) -> Contours {
        let shape = Shape {
            verbs: verbs.to_vec(),
            regions: (0..layers.len() as u16 - 1).collect(),
            shares: vec![Vec::new(); layers.len() - 1],
            layers,
            ..Shape::default()
        };
        Contours::new(&shape, 0.5, &mut Known::default(), &mut 0)
            .unwrap()
            .0
    }

    #[test]
    fn a_circle_keeps_its_extremes_and_drops_what_is_implied() {
        let (r, k) = (500.0, 276.0);
        let circle = vec![
            [r, 0.0],
            [r, k],
            [k, r],
            [0.0, r],
            [-k, r],
            [-r, k],
            [-r, 0.0],
            [-r, -k],
            [-k, -r],
            [0.0, -r],
            [k, -r],
            [r, -k],
            [r, 0.0],
        ];
        let verbs = [&[Verb::Move][..], &[Verb::Cubic; 4]].concat();
        let circle = contours(&verbs, vec![circle]);
        // Three curves a quarter, and the extremes, but none between two.
        assert_eq!(circle.counts(), [16, 1]);
        let on = circle.layers[0].iter().zip(&circle.on);
        let on: Vec<[i32; 2]> = on.filter(|(_, on)| **on).map(|(p, _)| *p).collect();
        assert_eq!(on, [[500, 0], [0, -500], [-500, 0], [0, 500]]);
        assert_eq!(circle.bounds(), Some([-500, -500, 500, 500]));
    }

    #[test]
    fn a_point_is_implied_only_where_it_is_everywhere() {
        let verbs = [Verb::Move, Verb::Quad, Verb::Quad, Verb::Line];
        let base = vec![
            [0.0, 0.0],
            [0.0, 80.0],
            [50.0, 90.0],
            [100.0, 100.0],
            [200.0, 0.0],
            [100.0, -50.0],
        ];
        let still = vec![[0.0; 2]; 6];
        let mut moved = still.clone();
        let count = |layers| contours(&verbs, layers).counts()[0];
        assert_eq!(count(vec![base.clone()]), 5);
        // One that a region takes from between its neighbours is not.
        moved[2] = [0.0, 20.0];
        assert_eq!(count(vec![base.clone(), moved.clone()]), 6);
        // One that goes with them is.
        moved[1] = [0.0, 20.0];
        moved[3] = [0.0, 20.0];
        assert_eq!(count(vec![base, moved]), 5);
    }

    #[test]
    fn degenerate_contours_go() {
        let point = contours(&[Verb::Move], vec![vec![[5.0, 5.0]]]);
        assert_eq!(point.counts(), [0, 0]);
        let twice = contours(&[Verb::Move, Verb::Line], vec![vec![[5.0, 5.0]; 2]]);
        assert_eq!(twice.counts(), [0, 0]);
        let far = Shape {
            verbs: vec![Verb::Move, Verb::Line],
            layers: vec![vec![[0.0, 0.0], [40_000.0, 0.0]]],
            ..Shape::default()
        };
        assert!(Contours::new(&far, 0.5, &mut Known::default(), &mut 0).is_none());
    }

    #[test]
    fn deltas_pack_in_runs() {
        let packed = |deltas: &[i32]| {
            let mut out = Vec::new();
            pack(&mut out, deltas);
            out
        };
        assert_eq!(packed(&[0; 70]), [0x80 | 63, 0x80 | 5]);
        assert_eq!(packed(&[1, 0, -2, 0, 0, 3]), [2, 1, 0, 254, 0x81, 0, 3]);
        assert_eq!(packed(&[300, 5, -300]), [0x42, 1, 44, 0, 5, 254, 212]);
        assert_eq!(packed(&[300, 5]), [0x40, 1, 44, 0, 5]);
    }

    #[test]
    fn a_known_contour_from_a_failed_glyph_still_counts_as_redrawn() {
        let curve = [[0.0, 0.0], [0.0, 276.0], [224.0, 500.0], [500.0, 500.0]];
        let one = Shape {
            verbs: vec![Verb::Move, Verb::Cubic],
            layers: vec![curve.to_vec()],
            ..Shape::default()
        };
        let failing = Shape {
            verbs: vec![Verb::Move, Verb::Cubic, Verb::Move, Verb::Line],
            layers: vec![[&curve[..], &[[0.0, 0.0], [40_000.0, 0.0]]].concat()],
            ..Shape::default()
        };
        let mut known = Known::default();
        assert!(Contours::new(&failing, 0.5, &mut known, &mut 0).is_none());
        let (_, redrawn) = Contours::new(&one, 0.5, &mut known, &mut 0).unwrap();
        assert!(redrawn);
    }

    #[test]
    fn repeated_known_contours_still_obey_max_points() {
        let mut points = Vec::new();
        let mut verbs = vec![Verb::Move];
        for at in 0..100 {
            points.push([at as f32, (at % 2) as f32 * 10.0]);
            if at > 0 {
                verbs.push(Verb::Line);
            }
        }
        let repeat = MAX_POINTS / points.len() + 2;
        let shape = Shape {
            verbs: verbs.repeat(repeat),
            layers: vec![points.repeat(repeat)],
            ..Shape::default()
        };
        assert!(Contours::new(&shape, 0.5, &mut Known::default(), &mut 0).is_none());
    }

    #[test]
    fn dropped_variations_mark_composites_that_use_the_glyph() {
        let mut regions = Regions::default();
        let region = regions.id([[0, 0x4000, 0x4000]].into()).unwrap();
        let mut variations = Variations::default();
        // Glyph 0 has too many delta bytes (> 65.535) for one tuple; glyph 1 is
        // a composite made of glyph 0 whose own tuple fits.
        let big: Vec<[i32; 2]> = (0..18_000).map(|at| [300 + at % 7, -300]).collect();
        variations.push(big.len(), [(region, &big[..])].into_iter(), &[], &mut 0);
        let small = [[1, 0]];
        variations.push(1, [(region, &small[..])].into_iter(), &[], &mut 0);
        let mut still = [false; 2];
        let parts = [vec![], vec![(0, 0)]];
        let _ = variations.write(&regions, 1, &mut still, &parts);
        assert_eq!(still, [true, true]);
    }
}

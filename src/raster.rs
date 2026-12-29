//! The path renderer's one algorithm, which the CPU and the [GPU's kernels](gpu)
//! both give, bit for bit (`docs/design.md`, Rasterisation). What fills a glyph
//! or a path is its [`Figure`].

pub mod edges;

pub use edges::gpu::{self, RasterBatch};
pub use edges::{Drawer, Figure, REACH, Shape, TooLarge};

use crate::outline::Sink;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// How far a piece may lie from its curve, in pixels.
pub const TOLERANCE: f64 = 1.0 / 32.0;

/// The scratch that one sequence of the GPU's jobs may take ([`gpu`]): 16 MiB.
pub const SCRATCH: u64 = 16 << 20;

/// The largest side of a glyph's or a path's raster: 2²⁰ px, within which
/// coordinates stay within 32 bits and tile rows and columns within 16.
pub const MAX_RASTER: u32 = 1 << 20;

/// The pixels `size` counts as in the fill-work limits: its magnitude
/// rounded up to a whole pixel, 0 for none, and at most
/// [`crate::paint::MAX_SIDE`], the largest side a picture takes, past
/// which the limits stop growing. O(1).
pub fn work_size(size: f32) -> u64 {
    let size = size.abs();
    if size > 0.0 {
        size.min(crate::paint::MAX_SIDE as f32).ceil() as u64
    } else {
        0
    }
}

/// The most work drawing one raster of a glyph drawn at `size` px per em, or
/// of a path drawn at `size` ([`Path::figure`]), may take, counted before it
/// draws (`Figure::finish`); a path may take [`PATH_WORK`] times as much.
/// 2²⁰ + 2¹⁷ s + 16 s² for s its [`work_size`], so 806.354.944 from 4.096 px
/// on: what lies along an outline grows with its length, s times its em's,
/// and the pixels of a raster with s²; the floor covers the many pieces of a
/// detailed glyph at small sizes. O(1).
pub fn max_work(size: f32) -> u64 {
    let s = work_size(size);
    (1 << 20) + (1 << 17) * s + 16 * s * s
}

/// The work that drawing a glyph at `size` px per em may take: [`max_work`], and past
/// [`crate::paint::MAX_SIDE`] px per em, where that stops growing, as many times it as
/// the size is, since the tiles along an outline grow with its length. O(1).
pub fn max_fill(size: f32) -> u64 {
    let past = f64::from(size.abs()) / f64::from(crate::paint::MAX_SIDE);
    (max_work(size) as f64 * past.max(1.0)) as u64
}

/// How many times [`max_work`] of the size it draws at a path's fill may
/// take: a stroke's outline has several times the curves of the path it
/// strokes.
pub const PATH_WORK: u64 = 4;

/// How a winding number fills.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

/// A filled outline: closed polygons in path units. Clones share the points; the
/// hash, taken once, keys its atlas entry, and equality compares the points, so a
/// collision is a miss.
#[derive(Clone, Debug)]
pub struct Path(Arc<PathData>);

#[derive(Debug, PartialEq)]
struct PathData {
    points: Vec<[f32; 2]>,
    /// The end of each contour in `points`.
    ends: Vec<usize>,
    /// The least x and y and the greatest x and y of the points.
    bounds: [f32; 4],
    hash: u64,
}

/// The whole device pixels a path's coverage takes at a scale, relative to
/// its origin at that scale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Raster {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Path {
    /// The polygons `contours`, each closed from its last point back to its
    /// first, a NaN coordinate taken as 0. O(p) for p points.
    pub fn new(contours: &[Vec<[f32; 2]>]) -> Path {
        let mut points = Vec::with_capacity(contours.iter().map(Vec::len).sum());
        let mut ends = Vec::with_capacity(contours.len());
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        // FNV-1a over the points' bits and the contour ends.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |word: u64| {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        };
        for contour in contours {
            for point in contour {
                let [x, y] = point.map(|v| if v.is_nan() { 0.0 } else { v });
                bounds = [
                    bounds[0].min(x),
                    bounds[1].min(y),
                    bounds[2].max(x),
                    bounds[3].max(y),
                ];
                mix(u64::from(x.to_bits()) | u64::from(y.to_bits()) << 32);
                points.push([x, y]);
            }
            ends.push(points.len());
            mix(points.len() as u64);
        }
        Path(Arc::new(PathData {
            points,
            ends,
            bounds,
            hash,
        }))
    }

    pub fn hash(&self) -> u64 {
        self.0.hash
    }

    /// The address of the points this path and its clones share, which
    /// tells it from any other path while both live. O(1).
    pub(crate) fn address(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Each contour's points, in path units.
    pub fn contours(&self) -> impl Iterator<Item = &[[f32; 2]]> {
        let mut start = 0;
        self.0.ends.iter().map(move |&end| {
            let contour = &self.0.points[start..end];
            start = end;
            contour
        })
    }

    /// The pixels that its box takes at `scale`, above 0, rounded out to whole ones;
    /// empty without points. O(1).
    pub fn raster(&self, scale: f32) -> Raster {
        if self.0.points.is_empty() {
            return Raster::default();
        }
        edges::pixels(self.0.bounds, &[scale, 0.0, 0.0, scale, 0.0, 0.0])
    }

    /// Makes `figure` what it fills under `rule` at `scale`, and gives the pixels that
    /// takes, [`Path::raster`], or `None`, `figure` empty, when it fills none, reaches
    /// farther than [`REACH`] from its origin, or would take more than [`PATH_WORK`] ×
    /// [`max_work`] of `size` to draw, the size it draws at: the longer side of the
    /// area, so its own points do not raise its limit. O(p + n²) for p points and n
    /// contours, 64 at most, of a path of at most 512 points, else O(p).
    pub fn figure(
        &self,
        rule: FillRule,
        scale: f32,
        size: f32,
        figure: &mut Figure,
    ) -> Option<Raster> {
        let mut pen = figure.trace().pen();
        for contour in self.contours() {
            let mut points = contour.iter();
            if let Some(&[x, y]) = points.next() {
                pen.move_to(x, y);
                points.for_each(|&[x, y]| pen.line_to(x, y));
            }
        }
        pen.finish();
        let to = [scale, 0.0, 0.0, scale, 0.0, 0.0];
        let drawn = figure.finish(&to, rule, PATH_WORK * max_work(size));
        drawn.unwrap_or(None)
    }
}

impl PartialEq for Path {
    fn eq(&self, other: &Path) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl Eq for Path {}

impl Hash for Path {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The coverage of the pixels that `path` takes at `scale`, drawn at `size`. O(as for
    /// [`Path::figure`] and [`Figure::draw`]).
    fn covered(path: &Path, rule: FillRule, scale: f32, size: f32) -> Option<Vec<u8>> {
        let mut figure = Figure::default();
        let drawn = path.figure(rule, scale, size, &mut figure);
        assert_eq!(figure.raster(), drawn.unwrap_or_default());
        let raster = drawn?;
        assert_eq!(raster, path.raster(scale));
        let mut out = vec![0; (raster.width * raster.height) as usize];
        figure.draw(&mut Drawer::default(), &mut out, raster.width as usize);
        Some(out)
    }

    /// How many pixels a coverage adds up to.
    fn sum(coverage: &[u8]) -> f64 {
        coverage.iter().map(|&v| f64::from(v)).sum::<f64>() / 255.0
    }

    #[test]
    fn rounds_a_path_to_whole_pixels_at_its_scale() {
        let path = Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]]);
        let raster = Raster {
            x: 2,
            y: 4,
            width: 18,
            height: 12,
        };
        assert_eq!(path.raster(2.0), raster);
        let drawn = covered(&path, FillRule::NonZero, 2.0, 16.0).unwrap();
        assert!((sum(&drawn) - 17.4 * 11.8 / 2.0).abs() < 0.1);
        let same = Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]]);
        assert_eq!(path, same);
        assert_eq!(path.hash(), same.hash());
        assert_ne!(
            path,
            Path::new(&[vec![[1.3, 2.0], [10.0, 2.0]], vec![[10.0, 7.9]]])
        );
    }

    #[test]
    fn fills_a_path_under_its_rule() {
        // A square inside another, both clockwise.
        let square = |low: f32, high: f32| vec![[low, low], [high, low], [high, high], [low, high]];
        let squares = Path::new(&[square(0.0, 4.0), square(1.0, 3.0)]);
        for (rule, inner) in [(FillRule::NonZero, 255), (FillRule::EvenOdd, 0)] {
            let within = |i| (1..3).contains(&(i % 4)) && (1..3).contains(&(i / 4));
            let expected = (0..16)
                .map(|i| if within(i) { inner } else { 255 })
                .collect();
            assert_eq!(
                covered(&squares, rule, 1.0, 16.0),
                Some(expected),
                "{rule:?}"
            );
        }
    }

    #[test]
    fn draws_nothing_of_a_path_that_reaches_too_far() {
        let square = Path::new(&[vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]);
        let mut figure = Figure::default();
        for (side, draws) in [(REACH, true), (REACH + 1.0, false), (1e30, false)] {
            let drawn = square.figure(FillRule::NonZero, side, side, &mut figure);
            assert_eq!(
                drawn.map(|raster| raster.width),
                draws.then_some(REACH as u32)
            );
            assert_eq!(figure.raster(), drawn.unwrap_or_default());
        }
        // A coordinate that is no number is 0.
        for x in [3e6, -9e6] {
            let path = |last: f32| Path::new(&[vec![[x, 0.0], [x + 10.0, 0.0], [last, 10.0]]]);
            assert_eq!(path(f32::NAN), path(0.0));
            assert_eq!(covered(&path(0.0), FillRule::NonZero, 1.0, 16.0), None);
        }
    }

    #[test]
    fn scales_the_work_limit_with_the_size() {
        assert_eq!(max_work(16.0), (1 << 20) + (1 << 17) * 16 + 16 * 256);
        assert_eq!(max_work(4096.0), 806_354_944);
        assert_eq!(max_work(15.5), max_work(16.0));
        assert_eq!(max_work(-16.0), max_work(16.0));
        for nothing in [0.0, -0.0, f32::NAN] {
            assert_eq!(max_work(nothing), 1 << 20);
        }
        for past in [4096.5, 1e6, 1e30, f32::INFINITY] {
            assert_eq!(max_work(past), 806_354_944);
        }
    }

    #[test]
    fn refuses_a_path_whose_fill_passes_its_size_limit() {
        // A zigzag in a 16 px square, of whose lines each crosses 16 rows.
        let zigzag = |n: usize| {
            let point = |i| [i as f32 * 16.0 / n as f32, (i % 2) as f32 * 16.0];
            Path::new(&[(0..n).map(point).collect()])
        };
        assert_eq!(
            covered(&zigzag(400_000), FillRule::NonZero, 1.0, 16.0),
            None
        );
        // 500 of them fill, each beside the next more the farther up or down, and all in a
        // path that is drawn at 1.024 px, whose limit is larger.
        let drawn = covered(&zigzag(500), FillRule::NonZero, 1.0, 16.0).unwrap();
        for (at, &light) in (0_i32..).zip(&drawn) {
            let (x, y) = (at % 16, at / 16);
            let below = 255 * (2 * y + 1) / 32;
            let exact = if x > y { below } else { 255 - below };
            assert!(x == y || exact.abs_diff(light.into()) <= 8, "{x}, {y}");
        }
        assert!(covered(&zigzag(400_000), FillRule::NonZero, 1.0, 1024.0).is_some());
    }

    #[test]
    fn refuses_a_path_whose_tiles_pass_its_size_limit() {
        // 128 × 128 one-pixel squares two tiles apart, 4.065 px a side: their edges
        // take little, but each square has a tile for itself.
        let squares: Vec<Vec<[f32; 2]>> = (0..128 * 128)
            .map(|i| {
                let [x, y] = [(i % 128) as f32 * 32.0, (i / 128) as f32 * 32.0];
                vec![[x, y], [x + 1.0, y], [x + 1.0, y + 1.0], [x, y + 1.0]]
            })
            .collect();
        let (path, mut figure) = (Path::new(&squares), Figure::default());
        let mut at = |size| path.figure(FillRule::NonZero, 1.0, size, &mut figure);
        assert_eq!(at(1.0), None);
        assert_eq!(at(64.0), Some(path.raster(1.0)));
    }
}

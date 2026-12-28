//! The path renderer's one algorithm, which the CPU's [`cells`] and the
//! [GPU's kernels](gpu) both give, bit for bit (`docs/design.md`,
//! Rasterisation). What fills a glyph or a path is its [`Figure`].
//!
//! A path is flattened to lines in 24.8 fixed point, [`UNIT`]s of 1/256
//! px, relative to the whole-pixel corner of the job it fills.
//! Accumulation walks each line through the cells it crosses, from its top
//! to its bottom, adding to the cell it lies in the signed area between it
//! and the cell's right edge and to the next cell the rest of its signed
//! cover, in a 32-bit 16.16 buffer, [`FULL`] for a whole pixel. Every
//! crossing of a row's or a column's boundary is exact, a grid position plus
//! a remainder over the line's extent. A cell's area adds the remainders'
//! shares, cover × remainder ÷ extent, each rounded to nearest, so it is off
//! by under 0,7 of a 16.16 step; its full cover is the difference of the
//! crossings' covers, each rounded once, so covers sum exactly over a row and
//! the winding beyond a line is a whole number. Lines are [cut] so neither
//! extent passes [`MAX_EXTENT`], which keeps every product below 2³¹.
//!
//! Resolution takes each row's prefix sum from the winding left of the
//! job, folds it by the fill rule, and scales it to 8 bits. Cells and sums
//! are 32 bits and wrap, so a winding counts by its remainder modulo 65.536.

pub mod cells;
mod figure;
pub mod gpu;
#[cfg(test)]
pub(crate) mod reference;
mod shape;

pub use figure::Figure;
pub use shape::{Shape, close, cut};

use crate::flatten::Polygons;
use crate::strips::{Strip, TILE, Tiling};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

/// Raster units per pixel: coordinates are 24.8 fixed point.
pub const UNIT: i32 = 256;

/// The accumulation of a fully covered pixel, in units², 16.16.
pub const FULL: i32 = 1 << 16;

/// The largest x or y extent of one line, in raster units: 1.024 raster
/// pixels, so cover × remainder stays below 2²⁹ and every rounding below
/// 2³¹.
pub const MAX_EXTENT: i32 = 1 << 18;

/// The scratch one sequence of jobs may take, accumulation cells and
/// coverage words together: 16 MiB.
pub const SCRATCH: u64 = 16 << 20;

/// The largest side of a glyph's or a path's raster: 2²⁰ px, within which
/// lines four times as large stay within 32 bits and tile rows and columns
/// within 16.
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
/// draws ([`Figure::set`]); a path may take [`PATH_WORK`] times as much.
/// 2²⁰ + 2¹⁷ s + 16 s² for s its [`work_size`], so 806.354.944 from 4.096 px
/// on: what lies along an outline grows with its length, s times its em's,
/// and the pixels of a raster with s²; the floor covers the many lines of a
/// detailed glyph at small sizes. The heaviest glyph of the test data's real
/// fonts stays 16 times or more below it (`docs/design.md`, Margins of real
/// fonts). At 16 px a raster just within the limit takes at most about
/// 2,4 × 10⁷ instructions to draw. O(1).
pub fn max_work(size: f32) -> u64 {
    let s = work_size(size);
    (1 << 20) + (1 << 17) * s + 16 * s * s
}

/// How many times [`max_work`] of the size it draws at a path's fill may
/// take: a stroke's outline has several times the lines of the path it
/// strokes. The heaviest stroke of the outlines of the test data's real
/// fonts, 1/25 em wide with round joins, is that of glyph 1042 of
/// color-fonts' noto_flags CFF build: it takes 1.640.912 at 32 px per em, a
/// margin of 12,8, and has margins no smaller at other sizes, up to 19,0 at
/// 4.096.
pub const PATH_WORK: u64 = 4;

/// What a point, and each edge of a cell that a line crosses, counts beside
/// a pixel. A unit of drawing takes 3 to 9 instructions with AVX2, up to 16
/// in a glyph of many lines drawn four times as large.
pub const CROSSING: u64 = 8;

/// What a unit of a union's work ([`crate::overlap::Union::lines`])
/// counts beside one of filling: it retires at most about 350 instructions,
/// so under 4 for each of these.
pub const UNION: u64 = 96;

/// How a winding number fills.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

/// A filled outline: closed polygons in path units, and whether its
/// contours may overlap, the overlap flag, for which their
/// [union](crate::overlap) is drawn, as it always is under even-odd. Clones
/// share the points; the hash, taken once, keys its atlas entry, and equality
/// compares the points, so a collision is a miss.
#[derive(Clone, Debug)]
pub struct Path(Arc<PathData>);

#[derive(Debug, PartialEq)]
struct PathData {
    points: Vec<[f32; 2]>,
    /// The end of each contour in `points`.
    ends: Vec<usize>,
    overlap: bool,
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

/// `value` path units at `scale` device pixels per unit, in raster units,
/// rounded.
fn unit(value: f32, scale: f32) -> i32 {
    (value * scale * 256.0).round() as i32
}

impl Path {
    /// The polygons `contours`, each closed from its last point back to its
    /// first, a NaN coordinate taken as 0; `overlap` sets the overlap flag.
    /// O(p) for p points.
    pub fn new(contours: &[Vec<[f32; 2]>], overlap: bool) -> Path {
        let mut points = Vec::with_capacity(contours.iter().map(Vec::len).sum());
        let mut ends = Vec::with_capacity(contours.len());
        for contour in contours {
            let number = |v: f32| if v.is_nan() { 0.0 } else { v };
            points.extend(contour.iter().map(|p| p.map(number)));
            ends.push(points.len());
        }
        Path::from_contours(points, ends, overlap)
    }

    /// [`Path::new`] of the contours of `points` ending at each of `ends`
    /// in turn, none of whose coordinates is NaN. O(p) for p points.
    pub(crate) fn from_contours(points: Vec<[f32; 2]>, ends: Vec<usize>, overlap: bool) -> Path {
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        // FNV-1a over the points' bits, the contour ends, and the flag.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |word: u64| {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        };
        let mut start = 0;
        for &end in &ends {
            for &[x, y] in &points[start..end] {
                bounds = [
                    bounds[0].min(x),
                    bounds[1].min(y),
                    bounds[2].max(x),
                    bounds[3].max(y),
                ];
                mix(u64::from(x.to_bits()) | u64::from(y.to_bits()) << 32);
            }
            mix(end as u64);
            start = end;
        }
        mix(u64::from(overlap));
        Path(Arc::new(PathData {
            points,
            ends,
            overlap,
            bounds,
            hash,
        }))
    }

    pub fn overlap(&self) -> bool {
        self.0.overlap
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

    /// The pixels its coverage takes at `scale`: its points' raster units
    /// rounded out to whole pixels; empty without points.
    pub fn raster(&self, scale: f32) -> Raster {
        let [x0, y0, x1, y1] = self.0.bounds;
        if self.0.points.is_empty() {
            return Raster {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            };
        }
        let low = |value: f32| unit(value, scale).div_euclid(UNIT);
        let high = |value: f32| {
            let units = unit(value, scale);
            units.div_euclid(UNIT) + i32::from(units.rem_euclid(UNIT) != 0)
        };
        let (left, top) = (low(x0), low(y0));
        Raster {
            x: left,
            y: top,
            width: (high(x1) - left) as u32,
            height: (high(y1) - top) as u32,
        }
    }

    /// Makes `figure` what it fills under `rule` at `scale`, its raster
    /// [`Path::raster`] ([`Figure::set`]), and gives the work of drawing it.
    /// `None`, `figure` empty, when the raster passes [`MAX_RASTER`] a side or
    /// the work would pass [`PATH_WORK`] × [`max_work`] of `size`, the size it
    /// draws at: the pixels per em of the glyph a stroke outlines, or the
    /// longer side of the area a path draws in, so its own points do not raise
    /// its limit. A stroke or path past its limits draws nothing. O(as for
    /// [`Figure::set`]).
    #[must_use]
    pub fn figure(
        &self,
        rule: FillRule,
        scale: f32,
        size: f32,
        figure: &mut Figure,
    ) -> Option<u64> {
        let raster = self.raster(scale);
        if raster.width > MAX_RASTER || raster.height > MAX_RASTER {
            figure.clear();
            return None;
        }
        let PathData { points, ends, .. } = &*self.0;
        let at = |point: [f32; 2]| point.map(|v| unit(v, scale));
        let limit = PATH_WORK * max_work(size);
        // Under even-odd one contour inside another parts what it fills too.
        let overlap = (self.0.overlap || rule == FillRule::EvenOdd).then_some(rule);
        (figure.set(points, ends, at, raster, overlap, [limit; 2])).0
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

/// A line as accumulation walks it within its tile row: from its top
/// (`xa`, `ya`) toward its bottom (`xb`, `yb`), `ya` < `yb`, adding its
/// area, or subtracting it for a line that runs up, from `start_y`, where
/// its x is `start_x` + `start_r` / (`yb` − `ya`), to `end_y`. Its fields
/// in order are the words the kernels read for it ([`Walk::words`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Walk {
    pub xa: i32,
    pub ya: i32,
    pub xb: i32,
    pub yb: i32,
    pub start_y: i32,
    pub start_x: i32,
    pub start_r: i32,
    pub end_y: i32,
    /// [`Walk::UP`] for a line that runs up; in a batch, with its job in
    /// the bits below.
    pub tag: u32,
}

/// The words of a walk the kernels read.
pub const WALK_WORDS: usize = 9;

impl Walk {
    /// The bit of [`Walk::tag`] set for a line that runs up.
    pub const UP: u32 = 1 << 31;

    /// The words the kernels read for it: its fields in order. O(1).
    pub fn words(&self) -> [u32; WALK_WORDS] {
        [
            self.xa as u32,
            self.ya as u32,
            self.xb as u32,
            self.yb as u32,
            self.start_y as u32,
            self.start_x as u32,
            self.start_r as u32,
            self.end_y as u32,
            self.tag,
        ]
    }
}

/// The words of a point the kernels read: its x and y, and its job, with
/// [`LAST`] at a polyline's last point.
pub const POINT_WORDS: usize = 3;

/// The bit set for a point from which no line leads to the next.
pub const LAST: u32 = 1 << 31;

/// One job of a batch: a `width` × `height` coverage image filled under
/// nonzero winding, its rows' sums starting from `winding`, the gap winding
/// of a strip; its points and walks; and where its accumulation cells, one a
/// pixel, and its coverage words start in its sequence's scratch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub width: u32,
    pub height: u32,
    pub winding: i32,
    pub points: Range<u32>,
    pub walks: Range<u32>,
    pub cells: u32,
    pub coverage: u32,
    pub sequence: u32,
}

/// The words of a job the kernels read.
pub const JOB_WORDS: usize = 4;

/// The words of a coverage row the kernels read: its job and its row.
pub const ROW_WORDS: usize = 2;

impl Job {
    /// Coverage words per row, four bytes each, little-endian.
    pub fn out_stride(&self) -> u32 {
        self.width.div_ceil(4)
    }

    /// The words the kernels read: its cells' offset, its width, its
    /// coverage's offset, and its starting winding. O(1).
    pub fn words(&self) -> [u32; JOB_WORDS] {
        [self.cells, self.width, self.coverage, self.winding as u32]
    }
}

/// A run of a batch's jobs that fits the scratch: their accumulation cells
/// first, then their coverage words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sequence {
    pub jobs: Range<u32>,
    pub points: Range<u32>,
    pub walks: Range<u32>,
    /// Its jobs' coverage rows among the batch's, which count each job's
    /// rows in turn.
    pub rows: Range<u32>,
    /// The cells, which the sequence clears first; its coverage starts
    /// after them.
    pub cells: u32,
    pub words: u32,
}

/// Lines and jobs for the GPU path: the frame's jobs, the points and walks
/// of their lines, and the sequences they split into, each within
/// [`SCRATCH`], whose coverage rows count the jobs' rows in order. It keeps
/// its allocations across frames.
#[derive(Debug, Default)]
pub struct RasterBatch {
    pub jobs: Vec<Job>,
    /// The points of each figure's polylines in turn, as the kernels read
    /// them ([`POINT_WORDS`]).
    pub points: Vec<[u32; POINT_WORDS]>,
    /// Each strip's walks in turn, each tagged with its job.
    pub walks: Vec<Walk>,
    pub sequences: Vec<Sequence>,
    /// The coverage rows of its jobs.
    rows: u32,
}

impl RasterBatch {
    pub fn clear(&mut self) {
        self.jobs.clear();
        self.points.clear();
        self.walks.clear();
        self.sequences.clear();
        self.rows = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Whether a single `width` × `height` job fits in [`SCRATCH`]: its
    /// accumulation cells and padded coverage words together, 4 bytes each.
    /// O(1).
    pub fn fits(width: u32, height: u32) -> bool {
        job_bytes(width, height).is_some_and(|bytes| bytes <= SCRATCH)
    }

    /// Adds the job of filling `figure` into an image of its raster's size,
    /// in the last sequence or, when that would pass the scratch, a new one;
    /// returns its index. `None`, nothing added, for a figure that only the CPU
    /// draws: one drawn [four times as large](Shape::is_large), or with points
    /// outside its raster. O(p) for p points of its polylines.
    ///
    /// # Panics
    ///
    /// When the job alone passes the scratch ([`RasterBatch::fits`]), or the
    /// batch already holds [`LAST`] jobs.
    pub fn push(&mut self, figure: &Figure) -> Option<usize> {
        let (Raster { width, height, .. }, shape) = (figure.raster(), figure.shape());
        (figure.suits_gpu()).then(|| self.push_polylines(width, height, 0, shape.polylines()))
    }

    /// [`RasterBatch::push`] of a strip of `tiling`, from the winding left of
    /// it: a job of its tiles, side by side. O(w) for its w walks.
    ///
    /// # Panics
    ///
    /// As there, which takes more than 13.107 tiles, or if the strip's width
    /// overflows `u32`.
    pub fn push_strip(&mut self, tiling: &Tiling, strip: &Strip) -> usize {
        let width = strip
            .tiles
            .checked_mul(TILE)
            .expect("a strip's width overflows u32");
        let bytes = self.check_job(width, TILE);
        let index = self.jobs.len() as u32;
        if width != 0 {
            let walks = &tiling.walks[strip.walks.start as usize..strip.walks.end as usize];
            self.walks.extend(walks.iter().map(|walk| Walk {
                tag: walk.tag | index,
                ..*walk
            }));
        }
        self.push_job(width, TILE, strip.winding, bytes)
    }

    /// Checks that a `width` × `height` job fits the scratch and its tag fits
    /// below [`LAST`], returning the scratch bytes it takes. O(1).
    fn check_job(&self, width: u32, height: u32) -> u64 {
        let Some(bytes) = job_bytes(width, height).filter(|&bytes| bytes <= SCRATCH) else {
            panic!("a {width} × {height} job passes the scratch");
        };
        assert!(
            self.jobs.len() < LAST as usize,
            "a batch holds at most {LAST} jobs"
        );
        bytes
    }

    /// Adds the job of `polylines` that lie within its image. O(p) for p
    /// points.
    fn push_polylines(
        &mut self,
        width: u32,
        height: u32,
        winding: i32,
        polylines: &Polygons,
    ) -> usize {
        let bytes = self.check_job(width, height);
        let index = self.jobs.len() as u32;
        if width != 0 && height != 0 {
            self.points.reserve(polylines.points.len());
            for polyline in polylines.contours() {
                let points = polyline.iter().map(|&[x, y]| [x as u32, y as u32, index]);
                self.points.extend(points);
                if let Some([.., tag]) = self.points.last_mut() {
                    *tag |= LAST;
                }
            }
        }
        self.push_job(width, height, winding, bytes)
    }

    /// Adds the job of the points and walks after the last job's, taking
    /// `bytes` of scratch. O(1).
    fn push_job(&mut self, width: u32, height: u32, winding: i32, bytes: u64) -> usize {
        let index = self.jobs.len() as u32;
        let [points, walks] = [self.points.len(), self.walks.len()].map(|len| len as u32);
        let (first_point, first_walk) =
            (self.jobs.last()).map_or((0, 0), |job| (job.points.end, job.walks.end));
        let words = |cells: u32, words: u32| 4 * (u64::from(cells) + u64::from(words));
        let fits = (self.sequences.last())
            .is_some_and(|sequence| words(sequence.cells, sequence.words) + bytes <= SCRATCH);
        if !fits {
            self.sequences.push(Sequence {
                jobs: index..index,
                points: first_point..first_point,
                walks: first_walk..first_walk,
                rows: self.rows..self.rows,
                cells: 0,
                words: 0,
            });
        }
        let number = self.sequences.len() as u32 - 1;
        let sequence = self.sequences.last_mut().expect("a sequence");
        let job = Job {
            width,
            height,
            winding,
            points: first_point..points,
            walks: first_walk..walks,
            cells: sequence.cells,
            coverage: sequence.words,
            sequence: number,
        };
        if width != 0 && height != 0 {
            self.rows += height;
            sequence.cells += width * height;
            sequence.words += job.out_stride() * height;
        }
        sequence.jobs.end = index + 1;
        sequence.points.end = points;
        sequence.walks.end = walks;
        sequence.rows.end = self.rows;
        self.jobs.push(job);
        index as usize
    }
}

/// The bytes of scratch a `width` × `height` job takes: its cells and padded
/// coverage words, 4 bytes each, or `None` if that overflows `u64`. O(1).
fn job_bytes(width: u32, height: u32) -> Option<u64> {
    let words = u64::from(width).checked_add(u64::from(width.div_ceil(4)))?;
    words.checked_mul(u64::from(height))?.checked_mul(4)
}

/// Where a batch's tables start among the words the kernels read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tables {
    pub jobs: u32,
    pub rows: u32,
    pub points: u32,
    pub walks: u32,
}

impl RasterBatch {
    /// Appends the words the kernels read to `out`: the jobs, each
    /// coverage row's job and its row there, the points, then the walks;
    /// returns where each table starts in `out`. O(j + r + p + w) for its
    /// jobs, coverage rows, points, and walks.
    pub fn words(&self, out: &mut Vec<u32>) -> Tables {
        let jobs = out.len();
        let rows = jobs + self.jobs.len() * JOB_WORDS;
        let points = rows + self.rows as usize * ROW_WORDS;
        let walks = points + self.points.len() * POINT_WORDS;
        out.reserve(walks + self.walks.len() * WALK_WORDS - jobs);
        for job in &self.jobs {
            out.extend_from_slice(&job.words());
        }
        for (index, job) in (0..).zip(&self.jobs) {
            if job.width != 0 {
                out.extend((0..job.height).flat_map(|row| [index, row]));
            }
        }
        out.extend_from_slice(self.points.as_flattened());
        for walk in &self.walks {
            out.extend_from_slice(&walk.words());
        }
        let [jobs, rows, points, walks] = [jobs, rows, points, walks].map(|at| at as u32);
        Tables {
            jobs,
            rows,
            points,
            walks,
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::raster::reference::Line;
    use crate::simd::Kernel;
    use crate::test_area::{Drawn, compare};

    /// The lines of `polygons`. O(p) for p points.
    fn lines(polygons: &Polygons) -> Vec<Line> {
        let polylines = polygons.contours();
        let pairs = polylines.flat_map(|line| line.windows(2));
        pairs.map(|pair| [pair[0], pair[1]]).collect()
    }

    /// The figure of `polygons` as they are, in a raster of `width` ×
    /// `height` pixels from the origin, which holds them. O(p) for p points.
    pub fn figure(polygons: &Polygons, [width, height]: [u32; 2]) -> Figure {
        let (mut figure, Polygons { points, ends }) = (Figure::default(), polygons);
        let raster = Raster {
            x: 0,
            y: 0,
            width,
            height,
        };
        let (work, _) = figure.set(points, ends, |p| p, raster, None, [u64::MAX; 2]);
        assert!(work.is_some());
        figure
    }

    /// A polygon of `n` points around (`cx`, `cy`) at `radius`, clockwise in
    /// y-down coordinates when `clockwise`, in raster units rounded to
    /// nearest. O(n).
    pub fn circle(cx: f64, cy: f64, radius: f64, n: u32, clockwise: bool) -> Polygons {
        let point = |i: u32| {
            let angle = std::f64::consts::TAU * f64::from(i) / f64::from(n);
            let angle = if clockwise { angle } else { -angle };
            [cx + radius * angle.cos(), cy + radius * angle.sin()]
        };
        polygon(&(0..n).map(point).map(units).collect::<Vec<_>>())
    }

    /// `point`, in pixels, in raster units rounded to nearest. O(1).
    fn units(point: [f64; 2]) -> [i32; 2] {
        point.map(|v| (v * 256.0).round() as i32)
    }

    /// The polygon of `points`. O(n).
    pub fn polygon(points: &[[i32; 2]]) -> Polygons {
        Polygons {
            points: points.to_vec(),
            ends: vec![points.len()],
        }
    }

    /// All of `polygons`. O(p) for p points.
    pub fn together(polygons: &[Polygons]) -> Polygons {
        let mut all = Polygons::default();
        for polygon in polygons.iter().flat_map(Polygons::contours) {
            all.points.extend(polygon);
            all.ends.push(all.points.len());
        }
        all
    }

    /// A bowl: the lower half of a ring around (`cx`, `cy`) from radius
    /// `inner` to `outer`, closed across its top. O(n).
    pub fn bowl(cx: f64, cy: f64, inner: f64, outer: f64, n: u32) -> Polygons {
        let at = |radius: f64, i: u32| {
            let angle = std::f64::consts::PI * f64::from(i) / f64::from(n);
            units([cx + radius * angle.cos(), cy + radius * angle.sin()])
        };
        let mut points: Vec<[i32; 2]> = (0..=n).map(|i| at(outer, i)).collect();
        points.extend((0..=n).rev().map(|i| at(inner, i)));
        polygon(&points)
    }

    /// A five-pointed star drawn in one stroke, whose edges cross, around
    /// (`cx`, `cy`). O(1).
    pub fn star(cx: f64, cy: f64, radius: f64) -> Polygons {
        let point = |i: i32| {
            let angle =
                std::f64::consts::TAU * f64::from(i * 2) / 5.0 - std::f64::consts::FRAC_PI_2;
            units([cx + radius * angle.cos(), cy + radius * angle.sin()])
        };
        polygon(&(0..5).map(point).collect::<Vec<_>>())
    }

    /// The coverage of the `width` × `height` pixels from the origin that
    /// `shape` fills, from the cells at every CPU level. O(as for
    /// [`cells::Rasterizer::fill`]).
    fn drawn(shape: &Shape, [width, height]: [u32; 2]) -> Vec<u8> {
        let area = Raster {
            x: 0,
            y: 0,
            width,
            height,
        };
        let mut images = Kernel::supported().into_iter().map(|kernel| {
            let mut out = vec![0; (width * height) as usize];
            cells::Rasterizer::default().fill(kernel, shape, &area, &mut out, width as usize);
            out
        });
        let first = images.next().expect("the scalar level");
        assert!(images.all(|image| image == first), "the levels differ");
        first
    }

    /// Checks what the cells draw of `polygons`, four times as large when
    /// `large`, against the exact area ([`compare`]). O(as for it).
    fn check(polygons: &Polygons, size: [u32; 2], rule: FillRule, large: bool) {
        let mut shape = Shape::new(polygons, rule, usize::MAX);
        if large {
            shape.enlarge(usize::MAX);
        }
        let (coverage, lines) = (drawn(&shape, size), lines(shape.polylines()));
        let drawn = if large { Drawn::Large } else { Drawn::Whole };
        if let Err(failure) = compare(&lines, size, rule, drawn, &coverage) {
            panic!("{rule:?}: {failure}");
        }
    }

    #[test]
    fn draws_exact_area_within_a_step_of_a_shallow_line() {
        // From (0, 0) to (3, 1) px and back down the right side: the first
        // pixel holds a triangle of 1/6 px², the second 1/2, the third 5/6.
        let triangle = polygon(&[[0, 0], [768, 256], [768, 0]]);
        let coverage = drawn(
            &Shape::new(&triangle, FillRule::NonZero, usize::MAX),
            [3, 1],
        );
        assert_eq!(coverage, [43, 128, 213]);
    }

    #[test]
    fn matches_the_exact_area_of_circles_rings_and_bowls() {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            for (radius, n) in [(0.7, 8), (3.3, 24), (20.4, 90), (29.9, 160)] {
                let circle = circle(32.25, 31.7, radius, n, true);
                check(&circle, [64, 64], rule, false);
            }
            // A ring: the inner contour runs the other way.
            let ring = [
                circle(40.0, 36.3, 30.0, 120, true),
                circle(40.0, 36.3, 22.5, 90, false),
            ];
            check(&together(&ring), [80, 72], rule, false);
            // A ring thinner than a pixel.
            let thin = [
                circle(20.0, 20.0, 15.4, 64, true),
                circle(20.0, 20.0, 15.0, 64, false),
            ];
            check(&together(&thin), [40, 40], rule, false);
            check(&bowl(30.0, 10.0, 12.0, 25.5, 48), [60, 40], rule, false);
        }
    }

    #[test]
    fn draws_crossing_contours_four_times_as_large_within_the_doubled_cells() {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            check(&star(24.0, 24.5, 22.0), [48, 48], rule, true);
            // Two overlapping circles running the same way: winding 2 where
            // they meet.
            let pair = [
                circle(18.0, 20.0, 14.0, 64, true),
                circle(30.0, 20.3, 14.0, 64, true),
            ];
            check(&together(&pair), [48, 40], rule, true);
            // It keeps a shape without overlaps exact.
            check(&circle(16.5, 16.0, 12.2, 48, true), [32, 32], rule, true);
        }
    }

    /// Lines left of a raster carry their whole cover into its first column
    /// and those right of it add nothing, so its coverage is the exact area
    /// of its lines on the plane.
    #[test]
    fn fills_lines_past_either_side_of_the_raster_as_on_the_plane() {
        // Past every side, and wholly left of the raster in its middle rows.
        let past = polygon(&[
            units([-30.6, 4.2]),
            units([18.3, -5.1]),
            units([52.7, 12.4]),
            units([14.1, 33.8]),
            units([-9.4, 21.5]),
            units([-2.2, 16.0]),
            units([-20.8, 11.3]),
        ]);
        // A ring whose left side lies past the raster.
        let ring = together(&[
            circle(2.5, 15.3, 12.0, 60, true),
            circle(2.5, 15.3, 7.25, 40, false),
        ]);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            for polygons in [&past, &ring] {
                check(polygons, [40, 30], rule, false);
                check(polygons, [40, 30], rule, true);
            }
        }
    }

    #[test]
    fn folds_windings_by_the_fill_rule() {
        // A square inside a square, both clockwise: winding 2 inside.
        let square = |from: i32, to: i32| {
            polygon(&[[from, from], [to, from], [to, to], [from, to]].map(|p| p.map(|v| v * 256)))
        };
        let squares = together(&[square(0, 8), square(2, 6)]);
        let [nonzero, evenodd] = [FillRule::NonZero, FillRule::EvenOdd]
            .map(|rule| drawn(&Shape::new(&squares, rule, usize::MAX), [8, 8]));
        assert_eq!(nonzero[4 * 8 + 4], 255);
        assert_eq!(evenodd[4 * 8 + 4], 0);
        assert_eq!(evenodd[8], 255);
    }

    #[test]
    fn fills_a_winding_whose_sum_wraps() {
        // 32.768 squares, of which the left halves lie inside the raster
        // and then past its left side: their sum is 2³¹ or −2³¹.
        for left in [256, -256] {
            let mut corners = [[left, 0], [768, 0], [768, 256], [left, 256]];
            for _ in 0..2 {
                let squares = together(&vec![polygon(&corners); 1 << 15]);
                let [nonzero, evenodd] = [FillRule::NonZero, FillRule::EvenOdd]
                    .map(|rule| drawn(&Shape::new(&squares, rule, usize::MAX), [4, 1]));
                let outside = if left > 0 { 0 } else { 255 };
                assert_eq!(nonzero, [outside, 255, 255, 0]);
                assert_eq!(evenodd, [0; 4]);
                corners.reverse();
            }
        }
    }

    #[test]
    fn matches_the_exact_area_of_the_longest_lines() {
        // Corner to corner of 256 px, four times as large as long as a line
        // may be, shallow and steep, both ways.
        let side = 256 * 256;
        assert_eq!(4 * side, MAX_EXTENT);
        let triangle = polygon(&[[0, 0], [side, side], [side - 1, 0]]);
        for large in [false, true] {
            check(&triangle, [256, 256], FillRule::NonZero, large);
        }
    }

    #[test]
    fn splits_a_batch_into_sequences_within_the_scratch() {
        let mut batch = RasterBatch::default();
        let side = 256 * UNIT;
        let square = polygon(&[[0, 0], [side, 0], [side, side], [0, side]]);
        let square = figure(&square, [256, 256]);
        // A 256 px job takes 256 KiB of cells and 64 KiB of coverage: 51 fit
        // one sequence, the next starts another.
        for index in 0..52 {
            assert_eq!(batch.push(&square), Some(index));
        }
        assert_eq!(batch.sequences.len(), 2);
        assert_eq!(batch.sequences[0].jobs, 0..51);
        assert_eq!(batch.jobs[51].cells, 0);
        assert_eq!(batch.jobs[2].cells, 2 * 256 * 256);
        assert_eq!(batch.jobs[1].coverage, 64 * 256);
        assert_eq!(batch.sequences[0].rows, 0..51 * 256);
        assert_eq!(batch.sequences[1].rows, 51 * 256..52 * 256);
        assert_eq!(batch.sequences[1].points, 51 * 5..52 * 5);
    }

    #[test]
    fn rounds_a_path_to_whole_pixels_at_its_scale() {
        let path = Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]], false);
        let raster = path.raster(2.0);
        assert_eq!(
            raster,
            Raster {
                x: 2,
                y: 4,
                width: 18,
                height: 12
            }
        );
        let mut figure = Figure::default();
        assert!(
            path.figure(FillRule::NonZero, 2.0, 16.0, &mut figure)
                .is_some()
        );
        assert_eq!(figure.raster(), raster);
        // 1,3 path units at 2 is 2,6 px, 0,6 px past the corner: 154 units.
        let low = (15.8f32 * 256.0).round() as i32 - 4 * 256;
        assert_eq!(
            figure.shape().polylines().points,
            [[154, 0], [18 * 256, 0], [18 * 256, low], [154, 0]]
        );
        let same = Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]], false);
        assert_eq!(path, same);
        assert_eq!(path.hash(), same.hash());
        assert_ne!(
            path,
            Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]], true)
        );
    }

    #[test]
    fn fills_a_path_under_its_rule() {
        // A square inside another, both clockwise.
        let square = |low: f32, high: f32| vec![[low, low], [high, low], [high, high], [low, high]];
        let squares = Path::new(&[square(0.0, 4.0), square(1.0, 3.0)], false);
        let mut figure = Figure::default();
        for (rule, inner) in [(FillRule::NonZero, 255), (FillRule::EvenOdd, 0)] {
            assert!(squares.figure(rule, 1.0, 16.0, &mut figure).is_some());
            let mut out = [0; 16];
            figure.draw(&mut cells::Rasterizer::default(), &mut out, 4);
            let within = |i| (1..3).contains(&(i % 4)) && (1..3).contains(&(i / 4));
            let expected = std::array::from_fn(|i| if within(i) { inner } else { 255 });
            assert_eq!(out, expected, "{rule:?}");
        }
    }

    #[test]
    fn rounds_a_path_past_the_least_raster_unit_to_no_pixels() {
        // Raster units reach −2³¹, 8.388.608 pixels left of the origin,
        // where points farther left lie too.
        for right in [-8_388_608.0, -8_900_000.0] {
            let path = Path::new(&[vec![[-9e6, 0.0], [right, 0.0], [right, 10.0]]], false);
            let raster = path.raster(1.0);
            assert_eq!((raster.x, raster.width, raster.height), (-8_388_608, 0, 10));
            assert!(
                path.figure(FillRule::NonZero, 1.0, 16.0, &mut Figure::default())
                    .is_some()
            );
        }
    }

    #[test]
    fn takes_a_nan_coordinate_of_a_path_as_0() {
        for x in [3e6, -9e6] {
            let path =
                |last: f32| Path::new(&[vec![[x, 0.0], [x + 10.0, 0.0], [last, 10.0]]], false);
            assert_eq!(path(f32::NAN), path(0.0));
            // The path spans more pixels than a raster may.
            let drawn = path(f32::NAN).figure(FillRule::NonZero, 1.0, 16.0, &mut Figure::default());
            assert_eq!(drawn, None);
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
        // A zigzag of 400.000 lines in a 16 px square: each crosses 16
        // rows and mostly no column boundary, 136 units, 5,4 × 10⁷ in all,
        // more than 4 times the limit of a path drawn at 16 px.
        let zigzag = |n: usize| {
            let points: Vec<[f32; 2]> = (0..n)
                .map(|i| {
                    [
                        i as f32 * 16.0 / n as f32,
                        if i % 2 == 0 { 0.0 } else { 16.0 },
                    ]
                })
                .collect();
            Path::new(&[points], true)
        };
        let limit = PATH_WORK * max_work(16.0);
        assert!(400_000 * CROSSING * 17 > 4 * limit);
        let mut figure = Figure::default();
        let path = zigzag(400_000);
        assert_eq!(path.raster(1.0).width, 16);
        assert_eq!(path.figure(FillRule::NonZero, 1.0, 16.0, &mut figure), None);
        assert!(figure.shape().polylines().points.is_empty());
        // 500 of them fill, their union found.
        assert!(
            zigzag(500)
                .figure(FillRule::NonZero, 1.0, 16.0, &mut figure)
                .is_some()
        );
        assert!(!figure.shape().is_large());
        assert!(figure.shape().polylines().points.len() > 500);
        // All of them fill a path drawn at 1.024 px, whose limit is larger,
        // but their union would take too much.
        assert!(
            path.figure(FillRule::NonZero, 1.0, 1024.0, &mut figure)
                .is_some()
        );
        assert!(figure.shape().is_large());
    }

    #[test]
    fn cuts_a_large_paths_lines_and_refuses_one_past_the_raster_side() {
        let square = Path::new(
            &[vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]],
            true,
        );
        let mut figure = Figure::default();
        let side = (1 << 15) as f32;
        assert!(
            square
                .figure(FillRule::NonZero, side, side, &mut figure)
                .is_some()
        );
        // 32 lines of 1.024 px a side.
        assert_eq!(figure.shape().polylines().points.len(), 4 * 32 + 1);
        // In strips it takes the top row of 2.048 tiles and both sides, the
        // bottom edge lying on the raster's edge and touching none.
        let mut tiling = Tiling::default();
        assert!(tiling.build(&figure));
        let tiles: u32 = tiling.strips.iter().map(|strip| strip.tiles).sum();
        assert_eq!(tiles, 2048 + 2 * 2047);
        // Past 2²⁰ px a side it draws nothing.
        let side = (1 << 21) as f32;
        assert_eq!(
            square.figure(FillRule::NonZero, side, side, &mut figure),
            None
        );
        assert!(figure.shape().polylines().points.is_empty());
    }

    #[test]
    fn refuses_a_path_whose_tiles_pass_its_size_limit() {
        // 128 × 128 one-pixel squares two tiles apart, 4.065 px a side:
        // their walks take little, but each square's tile holds an edge,
        // 16.384 tiles of 256 cells, past the limit of a path drawn at 1 px
        // and within that of one drawn at 64.
        let squares: Vec<Vec<[f32; 2]>> = (0..128 * 128)
            .map(|i| {
                let [x, y] = [(i % 128) as f32 * 32.0, (i / 128) as f32 * 32.0];
                vec![[x, y], [x + 1.0, y], [x + 1.0, y + 1.0], [x, y + 1.0]]
            })
            .collect();
        let path = Path::new(&squares, false);
        let raster = path.raster(1.0);
        assert_eq!((raster.width, raster.height), (4065, 4065));
        // A square's 5 points, and the 4 edges of cells it crosses.
        let (walked, tiles) = (128 * 128 * CROSSING * (5 + 4), 128 * 128 * (256 + CROSSING));
        let limit = PATH_WORK * max_work(1.0);
        assert!(walked < limit / 3 && walked + tiles > limit);
        let mut figure = Figure::default();
        let work = path.figure(FillRule::NonZero, 1.0, 64.0, &mut figure);
        assert_eq!(work, Some(walked + tiles));
        assert_eq!(path.figure(FillRule::NonZero, 1.0, 1.0, &mut figure), None);
        assert!(figure.shape().polylines().points.is_empty());
    }

    #[test]
    fn checks_whether_a_job_fits_the_scratch_without_overflowing() {
        assert!(RasterBatch::fits(0, 0));
        assert!(RasterBatch::fits(0, u32::MAX));
        assert!(RasterBatch::fits(u32::MAX, 0));
        assert!(!RasterBatch::fits(u32::MAX, u32::MAX));
        // 16 MiB = 4.194.304 words.
        assert!(RasterBatch::fits(1, 2_097_152));
        assert!(!RasterBatch::fits(1, 2_097_153));
        assert!(RasterBatch::fits(3_355_443, 1));
        assert!(!RasterBatch::fits(3_355_444, 1));
        assert!(RasterBatch::fits(4096, 819));
        assert!(!RasterBatch::fits(4096, 820));
    }

    #[test]
    fn skips_points_walks_and_rows_for_empty_jobs() {
        let mut batch = RasterBatch::default();
        let line = polygon(&[[0, 0], [0, 0]]);
        assert_eq!(batch.push_polylines(0, 4, 2, &line), 0);
        assert_eq!(batch.push_polylines(4, 0, -1, &line), 1);
        let mut tiling = Tiling::default();
        let square = figure(&polygon(&[[0, 0], [256, 0], [256, 256], [0, 256]]), [1, 1]);
        assert!(tiling.build(&square));
        let empty_strip = Strip {
            row: 0,
            column: 0,
            tiles: 0,
            winding: 3,
            walks: tiling.strips[0].walks.clone(),
        };
        assert_eq!(batch.push_strip(&tiling, &empty_strip), 2);
        assert_eq!(batch.jobs.len(), 3);
        assert!(batch.points.is_empty());
        assert!(batch.walks.is_empty());
        assert_eq!(batch.rows, 0);
        for index in 0..3 {
            assert_eq!(gpu::coverage(&batch, index), None);
        }
        let mut out = Vec::new();
        let tables = batch.words(&mut out);
        assert_eq!(tables.rows - tables.jobs, (3 * JOB_WORDS) as u32);
        assert_eq!(tables.points, tables.rows);
        assert_eq!(tables.walks, tables.points);
        assert_eq!(out.len(), tables.walks as usize);
    }

    #[test]
    fn leaves_the_batch_unchanged_when_an_oversized_job_panics() {
        let mut batch = RasterBatch::default();
        let square = figure(&polygon(&[[0, 0], [256, 0], [256, 256], [0, 256]]), [1, 1]);
        assert_eq!(batch.push(&square), Some(0));
        let before = (
            batch.jobs.len(),
            batch.points.len(),
            batch.walks.len(),
            batch.sequences.len(),
            batch.rows,
        );
        let oversized = polygon(&[[0, 0], [256, 256], [0, 256]]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batch.push_polylines(4096, 820, 0, &oversized);
        }));
        assert!(result.is_err());
        assert_eq!(
            (
                batch.jobs.len(),
                batch.points.len(),
                batch.walks.len(),
                batch.sequences.len(),
                batch.rows,
            ),
            before
        );
        let mut tiling = Tiling::default();
        assert!(tiling.build(&square));
        let huge_strip = Strip {
            row: 0,
            column: 0,
            tiles: 13_108,
            winding: 0,
            walks: tiling.strips[0].walks.clone(),
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batch.push_strip(&tiling, &huge_strip);
        }));
        assert!(result.is_err());
        assert_eq!(
            (
                batch.jobs.len(),
                batch.points.len(),
                batch.walks.len(),
                batch.sequences.len(),
                batch.rows,
            ),
            before
        );
    }
}

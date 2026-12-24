//! What fills a glyph or a path: the polylines that the CPU and the GPU draw
//! (`docs/design.md`, Overlapping contours).

use super::cells::Rasterizer;
use super::{CROSSING, FillRule, MAX_EXTENT, Raster, Shape, UNION, UNIT, close, cut};
use crate::flatten::Polygons;
use crate::overlap::Union;
use crate::simd::Kernel;
use crate::strips::TILE;

/// What fills a glyph or a path, with the memory that finding it reuses.
#[derive(Debug, Default)]
pub struct Figure {
    raster: Raster,
    shape: Shape,
    union: Union,
}

impl Figure {
    /// The pixels it takes.
    pub fn raster(&self) -> Raster {
        self.raster
    }

    /// What it fills, from its raster's corner. Unless it is
    /// [large](Shape::is_large), the signed areas beside its polylines count
    /// nothing twice; else only the CPU draws it.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Whether the GPU can draw it: it is not [large](Shape::is_large), and all
    /// its points lie in its raster or on its sides. The kernels rely on that,
    /// to end after as many steps as a line crosses cells and to add to no
    /// cell but the raster's. O(p) for p points.
    pub(crate) fn suits_gpu(&self) -> bool {
        let Raster { width, height, .. } = self.raster;
        let [right, bottom] = [width, height].map(|side| side as i32 * UNIT);
        // The sign of each distance to a side is set where a point is past it.
        let points = self.shape.polylines.points.iter();
        let past = points.fold(0, |past, [x, y]| past | x | y | (right - x) | (bottom - y));
        !self.shape.is_large() && past >= 0
    }

    /// Draws the coverage of its raster to `out`, 0 before, rows `stride`
    /// bytes apart, by the [chosen](Kernel::chosen) kernel. O(as for
    /// [`Rasterizer::fill`]).
    ///
    /// # Panics
    ///
    /// When `out` is too short.
    pub fn draw(&self, cells: &mut Rasterizer, out: &mut [u8], stride: usize) {
        let area = Raster {
            x: 0,
            y: 0,
            ..self.raster
        };
        cells.fill(Kernel::chosen(), &self.shape, &area, out, stride);
    }

    /// Empties it.
    pub fn clear(&mut self) {
        self.raster = Raster::default();
        self.shape.polylines.clear();
        (self.shape.rule, self.shape.large) = (FillRule::NonZero, false);
    }

    /// Makes it what polygons fill under nonzero winding: those of `points`,
    /// the contour ending at each of `ends` in turn and closed from its last
    /// point to its first, each point at the raster units `at` gives it.
    /// They take the pixels of `raster`, at most [`super::MAX_RASTER`] a
    /// side. Where they may `overlap`, their union under the rule given is
    /// found, unless that takes more than an eighth of `most`, about what
    /// drawing them four times as large takes instead ([`Shape::unite`]).
    ///
    /// Gives the work of drawing it, or `None`, empty then, where that would
    /// pass `most`, or that of walking its lines alone `walks`; and the work
    /// of the union. O((n + x) log n) for n points and x crossings of the
    /// polygons' lines, up to the union's limit.
    pub fn set<P: Copy>(
        &mut self,
        points: &[P],
        ends: &[usize],
        at: impl Fn(P) -> [i32; 2],
        raster: Raster,
        overlap: Option<FillRule>,
        [walks, most]: [u64; 2],
    ) -> (Option<u64>, u64) {
        self.clear();
        let corner = [raster.x * UNIT, raster.y * UNIT];
        let at = |point| {
            let [x, y] = at(point);
            [x - corner[0], y - corner[1]]
        };
        close(points, ends, at, &mut self.shape.polylines);
        // More points than this pass the walks' limit.
        let points = usize::try_from(walks / CROSSING).unwrap_or(usize::MAX);
        let fill = |shape: &Shape| {
            let [walked, resolved] = work(shape, &raster);
            Some(walked + resolved).filter(|&fill| walked <= walks && fill <= most)
        };
        let mut filled = fill(&self.shape);
        // A piece of a line crosses hundreds of cells, so lines within the
        // limit have few pieces.
        if filled.is_some() && raster.width.max(raster.height) > (MAX_EXTENT / UNIT) as u32 {
            cut(&mut self.shape.polylines, points);
            filled = fill(&self.shape);
        }
        let mut spent = 0;
        if let Some(rule) = overlap.filter(|_| filled.is_some()) {
            self.shape.rule = rule;
            spent = (self.shape).unite(&mut self.union, most / 8 / UNION, points);
            if self.shape.large {
                filled = fill(&self.shape);
            }
        }
        match filled {
            Some(_) => self.raster = raster,
            None => self.clear(),
        }
        (filled, spent)
    }
}

/// The work of drawing `shape`, of polygons, in `raster`: walking their
/// lines, and resolving the cells. These are at most those of the tiles their
/// lines touch, as in strips; of a [large](Shape::is_large) shape, the 16 of
/// a pixel and their average weigh as much as 4. A union has no more of
/// either than its polygons, but for the pieces its crossings cut, which its
/// own work counts. O(p) for p points.
fn work(shape: &Shape, raster: &Raster) -> [u64; 2] {
    let polygons = &shape.polylines;
    let walked = CROSSING * (polygons.points.len() as u64 + crossed(polygons, UNIT));
    let pixels = u64::from(raster.width) * u64::from(raster.height);
    let tile = u64::from(TILE * TILE) + CROSSING;
    let resolved = if shape.large {
        4 * pixels
    } else if pixels > tile {
        let tiles = polygons.ends.len() as u64 + crossed(polygons, TILE as i32 * UNIT);
        pixels.min(tile * tiles)
    } else {
        pixels
    };
    [walked, resolved]
}

/// How many edges of a grid, `side` units apart, the lines of `polygons`
/// cross, none of which is empty. O(p) for p points.
fn crossed(polygons: &Polygons, side: i32) -> u64 {
    let shift = side.ilog2();
    let between = |from: &[i32], to: &[i32]| -> u32 {
        let edges = from.iter().zip(to);
        edges.map(|(a, b)| (a >> shift).abs_diff(b >> shift)).sum()
    };
    let places = polygons.points.as_flattened();
    let next = places.get(2..).unwrap_or_default();
    let mut crossed = 0;
    // 2⁹ at a time: from one point to another lie at most 2²² edges.
    for (from, to) in places.chunks(1 << 9).zip(next.chunks(1 << 9)) {
        crossed += u64::from(between(from, to));
    }
    // But no line leads from a contour to the next.
    for ends in polygons.ends.windows(2) {
        let [from, to] = [ends[0] - 1, ends[0]].map(|i| &polygons.points[i]);
        crossed -= u64::from(between(from, to));
    }
    crossed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{MAX_RASTER, RasterBatch};
    use crate::strips::Tiling;
    use crate::test_memory::peak_while;

    /// A square of `side` px whose corner lies at `at` px.
    fn square(at: [i32; 2], side: i32) -> Vec<[i32; 2]> {
        [[0, 0], [side, 0], [side, side], [0, side]]
            .map(|p| [0, 1].map(|axis| (at[axis] + p[axis]) * UNIT))
            .to_vec()
    }

    /// The figure of `contours`, which may overlap, within `limit`, and the
    /// works of [`Figure::set`]. O(as there).
    fn set(contours: &[Vec<[i32; 2]>], raster: Raster, limit: u64) -> (Figure, [Option<u64>; 2]) {
        let points = contours.concat();
        let ends: Vec<usize> = (1..=contours.len())
            .map(|n| contours[..n].iter().map(Vec::len).sum())
            .collect();
        let mut figure = Figure::default();
        let overlap = Some(FillRule::NonZero);
        let (fill, union) = figure.set(&points, &ends, |p| p, raster, overlap, [limit; 2]);
        (figure, [fill, Some(union)])
    }

    #[test]
    fn counts_the_cells_its_lines_cross_and_its_tiles_or_pixels() {
        let raster = |side| Raster {
            x: -3,
            y: -3,
            width: side,
            height: side,
        };
        // Its 5 points, 4 × 7 edges of cells, and the pixels: fewer than
        // those of the one tile its contour begins in.
        let (_, [fill, union]) = set(&[square([-3, -3], 7)], raster(7), u64::MAX);
        assert_eq!(fill, Some(CROSSING * (5 + 4 * 7) + 7 * 7));
        assert!(union.is_some_and(|union| union > 0));
        // 512 px a side it crosses 4 × 32 edges of tiles.
        let walked = CROSSING * (5 + 4 * 512);
        let tiles = 1 + 4 * 32;
        let (_, [fill, _]) = set(&[square([-3, -3], 512)], raster(512), u64::MAX);
        assert_eq!(fill, Some(walked + tiles * (16 * 16 + CROSSING)));
        // Just within its limit it fills, and just past it does not.
        let limit = fill.unwrap();
        for (limit, filled) in [(limit, true), (limit - 1, false)] {
            let (figure, [fill, _]) = set(&[square([-3, -3], 512)], raster(512), limit);
            assert_eq!(fill.is_some(), filled);
            assert_eq!(figure.shape.polylines.points.is_empty(), !filled);
        }
    }

    #[test]
    fn leaves_what_passes_its_raster_to_the_cpu() {
        let raster = Raster {
            x: -3,
            y: 5,
            width: 4,
            height: 2,
        };
        let [left, top, right, bottom] = [-3, 5, 1, 7].map(|side| side * UNIT);
        let inside = [[left, top], [right, top], [right, bottom], [left, bottom]];
        for (corner, point, suits) in [
            (0, inside[0], true),
            (0, [left - 1, top], false),
            (1, [right, top - 1], false),
            (2, [right + 1, bottom], false),
            (3, [left, bottom + 1], false),
        ] {
            let mut contour = inside.to_vec();
            contour[corner] = point;
            let (figure, [fill, _]) = set(&[contour], raster, u64::MAX);
            assert!(fill.is_some());
            let mut batch = RasterBatch::default();
            assert_eq!(batch.push(&figure).is_some(), suits, "{point:?}");
            assert_eq!(batch.is_empty(), !suits);
            assert_eq!(Tiling::default().build(&figure), suits, "{point:?}");
        }
    }

    #[test]
    fn refuses_lines_past_its_limit_before_it_cuts_them() {
        // 3.000 lines as wide as a raster may be, of 1.024 pieces each.
        let side = MAX_RASTER as i32 * UNIT;
        let zigzag: Vec<[i32; 2]> = (0..3000).map(|i| [i % 2 * side, i]).collect();
        let raster = Raster {
            x: 0,
            y: 0,
            width: MAX_RASTER,
            height: 12,
        };
        let limit = CROSSING * 3000 * 1024;
        let (drawn, most) = peak_while(|| set(&[zigzag], raster, limit).1);
        assert_eq!(drawn, [None, Some(0)]);
        assert!(most < 1 << 20, "{most}");
    }

    #[test]
    fn draws_what_takes_too_long_to_unite_four_times_as_large() {
        // Two squares 4 px a side that share 2 × 2 px, their raster's
        // corner off the origin.
        let squares = [square([-3, 5], 4), square([-1, 7], 4)];
        let raster = Raster {
            x: -3,
            y: 5,
            width: 6,
            height: 6,
        };
        let (united, [least, Some(union)]) = set(&squares, raster, u64::MAX) else {
            unreachable!()
        };
        assert!(!united.shape.large);
        let cells = 4 * 4 * 2;
        let large = CROSSING * (2 * 5 + 4 * cells) + 4 * 36;
        // An eighth of the limit is one unit too little for the union.
        let limit = 8 * UNION * union - 1;
        assert!(limit > large && least < Some(large));
        let (figure, [fill, _]) = set(&squares, raster, limit);
        assert!(figure.shape.large);
        assert_eq!(fill, Some(large));
        let mut cells = Rasterizer::default();
        let [one, other] = [&united, &figure].map(|figure| {
            let mut out = [0; 36];
            figure.draw(&mut cells, &mut out, 6);
            out
        });
        assert_eq!(one, other);
        assert_eq!(one.iter().filter(|&&v| v == 255).count(), 16 + 16 - 4);
    }
}

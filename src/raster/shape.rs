//! What the cells draw: polylines, and what they fill (`docs/design.md`,
//! Overlapping contours).

use super::{CROSSING, FillRule, MAX_EXTENT, Raster, UNIT};
use crate::flatten::Polygons;
use crate::overlap::{Answer, Union};

/// What polylines fill.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    /// None of their lines is longer than [`MAX_EXTENT`].
    pub(super) polylines: Polygons,
    pub(super) rule: FillRule,
    /// Whether they are four times as large as what they fill.
    pub(super) large: bool,
}

impl Shape {
    /// What `polygons` fill under `rule`, each closed from its last point to
    /// its first. An edge pixel counts twice what two of them cover, until
    /// their [union](Shape::unite) is found or they are
    /// [enlarged](Shape::enlarge). Of its polylines, none may have more than
    /// `most` points for it to be whole ([`cut`]). O(p + min(m, `most`)) for p
    /// points and the m pieces of long lines.
    pub fn new(polygons: &Polygons, rule: FillRule, most: usize) -> Shape {
        let mut shape = Shape {
            rule,
            ..Shape::default()
        };
        let Polygons { points, ends } = polygons;
        close(points, ends, |point| point, &mut shape.polylines);
        cut(&mut shape.polylines, most);
        shape
    }

    /// Its polylines in raster units, or in quarters of them once it is
    /// [large](Shape::is_large). Under nonzero winding they fill it, or under
    /// its rule before a union took their place.
    pub fn polylines(&self) -> &Polygons {
        &self.polylines
    }

    /// Whether its polylines are four times as large as what they fill.
    pub fn is_large(&self) -> bool {
        self.large
    }

    /// Puts the union of its polygons in their place where they overlap, or
    /// [enlarges](Shape::enlarge) them where finding it takes more than
    /// `limit`; and gives the work of the union. O((n + x) log n) for n
    /// points and x crossings of their lines, up to `limit`.
    pub fn unite(&mut self, union: &mut Union, limit: u64, most: usize) -> u64 {
        let (answer, work) = union.lines(&self.polylines, self.rule, limit);
        match answer {
            Answer::Clean => self.rule = FillRule::NonZero,
            Answer::Lines => {
                std::mem::swap(&mut self.polylines, &mut union.outline);
                self.rule = FillRule::NonZero;
            }
            Answer::TooDear => self.enlarge(most),
        }
        work
    }

    /// Has it drawn four times as large, each pixel the average of 4 × 4, so
    /// that polygons that overlap count area twice only in the sixteenths of
    /// a pixel that the edges of two pass. O(as for [`Shape::new`]).
    pub fn enlarge(&mut self, most: usize) {
        for point in &mut self.polylines.points {
            *point = point.map(|v| 4 * v);
        }
        cut(&mut self.polylines, most);
        self.large = true;
    }

    /// The pixels it may cover. O(p) for p points.
    pub fn pixels(&self) -> Raster {
        let Some([x0, y0, x1, y1]) = self.polylines.bounds() else {
            return Raster::default();
        };
        let unit = self.scale() * UNIT;
        let (left, top) = (x0.div_euclid(unit), y0.div_euclid(unit));
        Raster {
            x: left,
            y: top,
            width: (-(-x1).div_euclid(unit) - left) as u32,
            height: (-(-y1).div_euclid(unit) - top) as u32,
        }
    }

    /// The bytes its points and ends take. O(1).
    pub fn bytes(&self) -> usize {
        let Polygons { points, ends } = &self.polylines;
        size_of_val(&points[..]) + size_of_val(&ends[..])
    }

    /// How many units of its polylines a raster unit has.
    fn scale(&self) -> i32 {
        if self.large { 4 } else { 1 }
    }

    /// The work of walking its lines to draw `area`: [`CROSSING`] for each
    /// line that has a height in its rows, and for each edge of its rows and
    /// of its columns of cells that such a line crosses. O(p) for p points.
    pub fn walk(&self, area: &Raster) -> u64 {
        let [left, top] = [area.x, area.y].map(|v| self.scale() * v);
        let right = left + self.scale() * area.width as i32;
        let bottom = top + self.scale() * area.height as i32;
        let mut crossed = 0;
        for polyline in self.polylines.contours() {
            for ends in polyline.windows(2) {
                let [[ax, ay], [bx, by]] = [ends[0], ends[1]].map(|p| p.map(|v| v >> 8));
                if ends[0][1] != ends[1][1] && ay.min(by) < bottom && ay.max(by) >= top {
                    let rows = ay.clamp(top, bottom).abs_diff(by.clamp(top, bottom));
                    let columns = ax.clamp(left, right).abs_diff(bx.clamp(left, right));
                    crossed += u64::from(1 + rows + columns);
                }
            }
        }
        CROSSING * crossed
    }

    /// Whether it covers all of `[x0, y0, x1, y1]`, in pixels, whole, and
    /// none of its lines passes there. Where a [union](Shape::unite) leaves a
    /// level edge out, its other lines tell that it ends there: those left of
    /// the area then stop winding around it below that height. O(p) for p
    /// points.
    pub fn surrounds(&self, [x0, y0, x1, y1]: [f64; 4]) -> bool {
        let unit = f64::from(self.scale() * UNIT);
        // All points lie at whole units, so the rows between two of them are
        // alike, and the sums exact.
        let [x0, x1] = [x0 * unit, x1 * unit];
        let [y0, y1] = [(y0 * unit).floor(), (y1 * unit).ceil()];
        // At the area's top, and over its height.
        let (mut winding, mut cover) = (0, 0.0);
        for polyline in self.polylines.contours() {
            for ends in polyline.windows(2) {
                let [[ax, ay], [bx, by]] = [ends[0], ends[1]].map(|p| p.map(f64::from));
                let left = ax.max(bx) <= x0;
                if !(left || ax.min(bx) >= x1 || ay.max(by) <= y0 || ay.min(by) >= y1) {
                    return false;
                }
                // Left of it, what passes the height of its top.
                if left {
                    winding += i32::from(ay <= y0) - i32::from(by <= y0);
                    cover += by.max(y0).min(y1) - ay.max(y0).min(y1);
                }
            }
        }
        if cover != f64::from(winding) * (y1 - y0) {
            return false;
        }
        match self.rule {
            FillRule::NonZero => winding != 0,
            FillRule::EvenOdd => winding & 1 != 0,
        }
    }
}

/// Appends polygons to `out` as polylines, which end in their first points:
/// those of `points`, one ending at each of `ends` in turn, each point where
/// `at` puts it, and none for an empty one. O(n) for n points.
pub fn close<P: Copy>(
    points: &[P],
    ends: &[usize],
    at: impl Fn(P) -> [i32; 2],
    out: &mut Polygons,
) {
    let mut start = 0;
    for &end in ends {
        let polygon = &points[start..end];
        start = end;
        let Some(&first) = polygon.first() else {
            continue;
        };
        out.points.extend(polygon.iter().map(|&point| at(point)));
        out.points.push(at(first));
        out.ends.push(out.points.len());
    }
}

/// Cuts each line of `polylines` wider or higher than [`MAX_EXTENT`] into
/// equal pieces, their ends rounded to nearest, halves up. Past `most`
/// points it cuts no more and leaves out the rest, so what has more than
/// `most` is to be refused. O(n + min(m, `most`)) for n points and m pieces.
pub fn cut(polylines: &mut Polygons, most: usize) {
    let long =
        |[x0, y0, x1, y1]: [i32; 4]| x0.abs_diff(x1).max(y0.abs_diff(y1)) > MAX_EXTENT as u32;
    if !polylines.bounds().is_some_and(long) {
        return;
    }
    let whole = std::mem::take(polylines);
    let cut = &mut polylines.points;
    for line in whole.contours() {
        cut.extend(line.first());
        for ends in line.windows(2) {
            if cut.len() > most {
                break;
            }
            let [a, b] = [ends[0], ends[1]].map(|point| point.map(i64::from));
            let [dx, dy] = [b[0] - a[0], b[1] - a[1]];
            let pieces = (dx.abs().max(dy.abs()) as u64).div_ceil(MAX_EXTENT as u64) as i64;
            let along =
                |a: i64, d: i64, i: i64| (a + (2 * d * i + pieces).div_euclid(2 * pieces)) as i32;
            cut.extend((1..=pieces).map(|i| [along(a[0], dx, i), along(a[1], dy, i)]));
        }
        polylines.ends.push(cut.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::interpret::Random;

    /// What rectangles, each `[x0, y0, x1, y1]` in pixels, fill under `rule`.
    fn rectangles(sides: &[[i32; 4]], rule: FillRule) -> Shape {
        let corners = |&[x0, y0, x1, y1]: &[i32; 4]| [[x0, y0], [x0, y1], [x1, y1], [x1, y0]];
        let points = sides.iter().flat_map(corners).map(|p| p.map(|v| v * UNIT));
        let polygons = Polygons {
            points: points.collect(),
            ends: (1..=sides.len()).map(|n| 4 * n).collect(),
        };
        Shape::new(&polygons, rule, usize::MAX)
    }

    #[test]
    fn cuts_long_lines_into_equal_pieces() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        for _ in 0..300 {
            let size = 1 << (10 + random.below(21));
            let mut at = || random.below(size) as i32 * 2 - size as i32;
            let points: [[i32; 2]; 4] = std::array::from_fn(|_| [at(), at()]);
            let cut_within = |most| {
                let mut both = Polygons {
                    points: points.to_vec(),
                    ends: vec![3, 4],
                };
                cut(&mut both, most);
                both
            };
            let whole = cut_within(usize::MAX);
            let mut expected = vec![points[0]];
            for [a, b] in [[points[0], points[1]], [points[1], points[2]]] {
                let long = a[0].abs_diff(b[0]).max(a[1].abs_diff(b[1]));
                let pieces = i64::from(long.div_ceil(MAX_EXTENT as u32));
                expected.extend((1..=pieces).map(|i| {
                    [0, 1].map(|axis| {
                        let [a, b] = [a[axis], b[axis]].map(i64::from);
                        let place = (a * (pieces - i) + b * i) as f64 / pieces as f64;
                        (place + 0.5).floor() as i32
                    })
                }));
            }
            assert_eq!(whole.ends, [expected.len(), expected.len() + 1]);
            expected.push(points[3]);
            assert_eq!(whole.points, expected);
            // Within as many points as it takes it is whole, and within
            // fewer it has more than those.
            let count = whole.points.len();
            assert_eq!(cut_within(count), whole);
            for most in [3, count / 2, count - 1] {
                assert!(cut_within(most).points.len() > most);
            }
        }
    }

    #[test]
    fn counts_the_cells_of_an_area_that_its_lines_cross() {
        let mut shape = rectangles(&[[-3, 2, 7, 22]], FillRule::NonZero);
        let rows = |y, height| Raster {
            x: 0,
            y,
            width: 5,
            height,
        };
        // Of its two upright sides, wherever they lie; the level ones cover
        // nothing.
        assert_eq!(shape.walk(&rows(0, 30)), CROSSING * 2 * (1 + 20));
        assert_eq!(shape.walk(&rows(4, 3)), CROSSING * 2 * (1 + 3));
        assert_eq!(shape.walk(&rows(0, 2)) + shape.walk(&rows(23, 9)), 0);
        shape.enlarge(usize::MAX);
        assert_eq!(shape.walk(&rows(4, 3)), CROSSING * 2 * (1 + 4 * 3));
        // And each of its 5 columns that a slanted line crosses.
        let slanted = Polygons {
            points: vec![[0, 0], [9 * UNIT, 4 * UNIT], [0, 4 * UNIT]],
            ends: vec![3],
        };
        let slanted = Shape::new(&slanted, FillRule::NonZero, usize::MAX);
        assert_eq!(
            slanted.walk(&rows(1, 2)),
            CROSSING * ((1 + 2 + 5) + (1 + 2))
        );
    }

    #[test]
    fn surrounds_what_it_covers_whole() {
        use FillRule::{EvenOdd, NonZero};
        let area = [2.0, 3.0, 8.0, 9.5];
        // Around it, a longer line than one may be; at its sides; and across
        // one of them.
        for (sides, whole) in [
            ([-3000, -1, 9, 10], true),
            ([2, 3, 8, 10], true),
            ([3, 3, 8, 10], false),
            ([2, 3, 8, 9], false),
            ([9, 3, 12, 10], false),
        ] {
            let mut shape = rectangles(&[sides], NonZero);
            assert_eq!(shape.surrounds(area), whole, "{sides:?}");
            shape.enlarge(usize::MAX);
            assert_eq!(shape.surrounds(area), whole, "{sides:?}");
        }
        // Twice around it, and around it with a corner cut off.
        let twice = [[0, 0, 9, 10], [1, 1, 10, 11]];
        assert!(rectangles(&twice, NonZero).surrounds(area));
        assert!(!rectangles(&twice, EvenOdd).surrounds(area));
        let corner = [[0, 0, 9, 10], [7, 9, 9, 10]];
        assert!(!rectangles(&corner, EvenOdd).surrounds(area));
        // Two that overlap, whose right sides fall. Their union leaves out the
        // lower side of the first and the upper side of the second.
        let mut united = rectangles(&[[10, 0, 0, 10], [15, 5, 5, 17]], NonZero);
        united.unite(&mut Union::default(), u64::MAX, usize::MAX);
        assert!(!united.is_large());
        for (area, whole) in [
            ([1.0, 2.0, 4.0, 10.0], true),
            ([1.0, 8.0, 4.0, 12.0], false),
            ([11.0, 5.0, 14.0, 9.0], true),
            ([11.0, 3.0, 14.0, 9.0], false),
            ([6.0, 0.1, 9.0, 16.2], true),
            ([6.0, 0.1, 9.0, 17.2], false),
        ] {
            assert_eq!(united.surrounds(area), whole, "{area:?}");
        }
    }

    #[test]
    fn unites_what_its_polygons_fill_under_either_rule() {
        let area = Raster {
            x: 0,
            y: 0,
            width: 9,
            height: 7,
        };
        let sides = [[0, 0, 6, 5], [3, 2, 9, 7]];
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let whole = rectangles(&sides, rule);
            let mut united = whole.clone();
            let work = united.unite(&mut Union::default(), u64::MAX, usize::MAX);
            assert!(!united.is_large());
            assert_eq!(united.rule, FillRule::NonZero);
            let mut large = whole;
            large.unite(&mut Union::default(), work - 1, usize::MAX);
            assert!(large.is_large());
            let covers = |x: i32, y: i32| {
                let within = |s: &&[i32; 4]| s[0] <= x && x < s[2] && s[1] <= y && y < s[3];
                let count = sides.iter().filter(within).count();
                match rule {
                    FillRule::NonZero => count > 0,
                    FillRule::EvenOdd => count == 1,
                }
            };
            let expected: Vec<u8> = (0..7)
                .flat_map(|y| (0..9).map(move |x| (x, y)))
                .map(|(x, y)| if covers(x, y) { 255 } else { 0 })
                .collect();
            for shape in [&united, &large] {
                let mut out = vec![0; 9 * 7];
                let kernel = crate::simd::Kernel::chosen();
                crate::raster::cells::Rasterizer::default().fill(kernel, shape, &area, &mut out, 9);
                assert_eq!(out, expected, "{rule:?}");
            }
        }
    }
}

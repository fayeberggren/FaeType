//! Bands drawn once more in numbers of 32 bits: those where so many windings may lie
//! over one another that sums of 16 bits don't tell them.

use super::ONE;
use super::bands::{Bands, LANES};
use super::lanes::{Ints, Lanes};
use super::pieces::Place;
use super::step::step;
use super::steps::bits;

/// Sums of a band in 32 bits, with the memory kept from one to the next.
#[derive(Debug, Default)]
pub struct Deep {
    /// Those of a view's pixels, a row after another.
    pub sums: Vec<i32>,
    /// A shape's pieces once more, from the band `next` on, if they are listed.
    bands: Bands,
    next: Option<usize>,
}

impl Deep {
    /// Forgets the shape before. O(1).
    pub fn clear(&mut self) {
        self.next = None;
    }

    /// Goes to the `band`th band of `place`, a shape drawn in the rows from one up to
    /// another, `size` at a time. For a shape's bands from its first down: O(p + b) in
    /// all, for p pieces and b bands.
    #[cold]
    #[inline(never)]
    pub fn begin<L: Lanes>(
        &mut self,
        l: L,
        place: &Place<L>,
        rows: [i32; 2],
        size: usize,
        band: usize,
    ) {
        l.apart(
            #[inline(always)]
            || {
                if self.next.is_none() {
                    self.bands.list(place, rows, size, false);
                }
                for above in self.next.unwrap_or(0)..band {
                    self.bands.begin(above);
                    while self.bands.eight(l, place).is_some() {}
                }
                self.bands.begin(band);
                self.next = Some(band + 1);
            },
        );
    }

    /// Sums the band in the pixels of `view`, of a shape in the box `bounds`.
    /// O(p + r + n) for p pieces in the band, r rows and columns that they pass, and n
    /// pixels.
    #[cold]
    #[inline(never)]
    pub fn sum<L: Lanes>(&mut self, l: L, place: &Place<L>, view: [i32; 4], bounds: [i32; 4]) {
        l.apart(
            #[inline(always)]
            || {
                let [left, top, right, bottom] = view;
                let width = (right - left) as usize;
                self.sums.clear();
                self.sums.resize(width * (bottom - top) as usize, 0);
                let sums = &mut self.sums;
                let mut add = |[row, column]: [i32; 2], change: i32| {
                    if row >= top && row < bottom && column < right {
                        let place =
                            (row - top) as usize * width + (column.max(left) - left) as usize;
                        sums[place] = sums[place].wrapping_add(change);
                    }
                };
                let bounds = [
                    l.wholes(bounds[0] * ONE),
                    l.wholes(bounds[1] * ONE),
                    l.wholes(bounds[2] * ONE),
                    l.wholes(bounds[3] * ONE),
                ];
                while let Some(placed) = self.bands.eight(l, place) {
                    let kinds = placed.kinds();
                    let [from, to] = [placed.p[0].array(), placed.p[1].array()];
                    for i in bits((kinds.steep | kinds.upright | kinds.flat).into()) {
                        let p = [
                            l.wholes(placed.p[0].array()[i]),
                            l.wholes(placed.p[1].array()[i]),
                            l.wholes(placed.p[2].array()[i]),
                            l.wholes(placed.p[3].array()[i]),
                            l.wholes(placed.p[4].array()[i]),
                            l.wholes(placed.p[5].array()[i]),
                            l.wholes(placed.p[6].array()[i]),
                            l.wholes(placed.p[7].array()[i]),
                        ];
                        let flat = kinds.flat >> i & 1 != 0;
                        let (mut first, mut end) = (from[i] >> 10, (to[i] + ONE - 1) >> 10);
                        if flat {
                            end = end.min(right);
                        } else {
                            (first, end) = (first.max(top), end.min(bottom));
                        }
                        let side = usize::from(flat);
                        for first in (first..end).step_by(8) {
                            let lines = l.wholes(first) + l.load_wholes(&LANES);
                            let s = step(&p, lines, [bounds[side], bounds[2 + side]]);
                            // Along the row from each of its three pixels on.
                            let changes = if flat {
                                s.flat_rows()
                            } else {
                                let [c0, c1, c2] = s.steep();
                                let zero = l.wholes(0);
                                [[c0, zero], [c1, zero], [c2, zero]]
                            };
                            let changes = [
                                [changes[0][0].array(), changes[0][1].array()],
                                [changes[1][0].array(), changes[1][1].array()],
                                [changes[2][0].array(), changes[2][1].array()],
                            ];
                            let pixels = s.first.array();
                            for lane in 0..(end - first).min(8) as usize {
                                let line = first + lane as i32;
                                for (n, [begun, rest]) in (0..).zip(&changes) {
                                    let across = pixels[lane] + n;
                                    let at = if flat { [across, line] } else { [line, across] };
                                    add(at, begun[lane]);
                                    add([at[0], at[1] + 1], rest[lane]);
                                }
                            }
                        }
                    }
                }
                for row in self.sums.chunks_exact_mut(width) {
                    let mut sum = 0i32;
                    for pixel in row {
                        sum = sum.wrapping_add(*pixel);
                        *pixel = sum;
                    }
                }
            },
        );
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::trace::{Point, Trace};
    use super::super::{Drawer, Shape};
    use crate::outline::IDENTITY;
    use crate::raster::{FillRule, Raster};
    use crate::simd::Kernel;

    /// What figures fill, each through its corners so many times, backwards if that
    /// is less than none.
    pub fn many(figures: &[(&[Point], i32)], rule: FillRule) -> Shape {
        let (mut trace, mut shape) = (Trace::default(), Shape::default());
        trace.begin();
        let mut part = 1;
        for &(corners, times) in figures {
            for _ in 0..times.unsigned_abs() {
                for (i, &a) in corners.iter().enumerate() {
                    let b = corners[(i + 1) % corners.len()];
                    let [a, b] = if times > 0 { [a, b] } else { [b, a] };
                    trace.line(a, b, part);
                }
                part += 2;
            }
        }
        shape.set(&mut trace, &IDENTITY, rule, usize::MAX);
        shape
    }

    /// Its light in the pixels of `area`.
    fn drawn(shape: &Shape, area: &Raster) -> Vec<u8> {
        let mut out = vec![0; (area.width * area.height) as usize];
        Drawer::default().fill(Kernel::chosen(), shape, area, &mut out, area.width as usize);
        out
    }

    /// Slanted, small, and upright ones.
    pub const FOURS: [[Point; 4]; 3] = [
        [[3.3, 1.2], [38.7, 6.1], [33.9, 41.4], [-1.6, 36.6]],
        [[7.08, 7.03], [7.97, 7.15], [7.85, 8.04], [6.96, 7.92]],
        [[2.3, 4.2], [2.3, 40.6], [30.4, 40.6], [30.4, 4.2]],
    ];

    /// Whole ones, and views without what lies left of them, above, and right.
    const AREAS: [[i32; 4]; 3] = [[-2, 0, 42, 43], [17, 5, 4, 30], [7, 7, 1, 1]];

    #[test]
    fn tells_any_number_of_windings_from_none() {
        for (corners, [x, y, width, height]) in FOURS.iter().flat_map(|v| AREAS.map(|a| (v, a))) {
            let area = Raster {
                x,
                y,
                width: width as u32,
                height: height as u32,
            };
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let one = drawn(&many(&[(corners, 1)], rule), &area);
                for less in [0, 1, 40, 300] {
                    for more in [
                        0, 1, 2, 8, 9, 23, 24, 31, 32, 33, 63, 64, 65, 128, 1000, 3000,
                    ] {
                        let light = drawn(
                            &many(&[(corners, less + more), (corners, -less)], rule),
                            &area,
                        );
                        let some = if rule == FillRule::EvenOdd {
                            more % 2 != 0
                        } else {
                            more > 0
                        };
                        for (i, (&light, &one)) in light.iter().zip(&one).enumerate() {
                            let one = if some { one } else { 0 };
                            assert!(
                                light.abs_diff(one) <= 8,
                                "{rule:?}, {more} more than {less}, {i}: {light} for {one}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Windings that lie between two edges in a pixel, and are gone right of it.
    #[test]
    fn tells_windings_that_end_in_the_pixel_they_begin_in() {
        let corners = |left: f32| [[left, 2.0], [left, 30.0], [20.5, 30.0], [20.5, 2.0]];
        let area = Raster {
            x: 0,
            y: 0,
            width: 24,
            height: 32,
        };
        for times in [1, 20, 24, 40, 80, 119, 120, 1000] {
            let shape = many(
                &[(&corners(5.1), times), (&corners(5.9), -times)],
                FillRule::NonZero,
            );
            for (i, light) in drawn(&shape, &area).into_iter().enumerate() {
                let within = (2..30).contains(&(i / 24)) && i % 24 == 5;
                assert!(
                    light.abs_diff(if within { 204 } else { 0 }) <= 8,
                    "{times}, {i}: {light}"
                );
            }
        }
    }

    /// In a view, or a band of one, a pixel has the light that it has in the whole.
    #[test]
    fn draws_the_same_in_any_view() {
        let slanted = |by: f32| FOURS[0].map(|[x, y]| [x + by, y * 0.8 + by]);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            for times in [5, 9, 24, 31, 40, 200] {
                let others = [slanted(0.0), slanted(0.4), slanted(7.3)];
                let shape = many(
                    &[(&others[0], times), (&others[1], times), (&others[2], -30)],
                    rule,
                );
                let all = Raster {
                    x: -3,
                    y: 0,
                    width: 52,
                    height: 45,
                };
                let whole = drawn(&shape, &all);
                for [x, y, width, height] in
                    [[0, 3, 40, 2], [12, 0, 9, 45], [1, 20, 1, 7], [9, 9, 30, 30]]
                {
                    let area = Raster {
                        x,
                        y,
                        width: width as u32,
                        height: height as u32,
                    };
                    for (i, light) in drawn(&shape, &area).into_iter().enumerate() {
                        let [row, column] = [y + i as i32 / width, x + i as i32 % width];
                        let own = whole[(row * 52 + column + 3) as usize];
                        assert_eq!(light, own, "{rule:?}, {times} in {row}, {column}");
                    }
                }
            }
        }
    }
}

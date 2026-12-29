//! What a shape reaches, covers, and takes to draw, told from its pieces alone.

use super::form::Form;
use super::lanes::{Ints, Lanes};
use super::pieces::{Piece, Placed};
use super::step::Number;
use super::steps::bits;
use super::trace::Eight;
use super::{FillRule, ONE, Raster, Shape, at_level};
use crate::simd::Kernel;

/// How a piece goes: along the rows, or along the columns.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    Steep,
    Flat,
}

/// The work that drawing a step takes, as [`Shape::work`] counts it, and settling the
/// pixels that it touches.
const STEP: u64 = 8;
const SETTLED: u64 = 32;

impl Form {
    /// The bytes that each eight of its pieces takes.
    pub const EIGHT: usize = size_of::<Eight>();
}

impl Shape {
    /// Its pieces where they lie, by eights.
    #[inline(always)]
    fn placed<L: Lanes>(&self, l: L) -> impl Iterator<Item = Placed<L>> {
        let place = self.place(l);
        (0..place.len()).filter_map(
            #[inline(always)]
            move |at| place.eight(at, false),
        )
    }

    /// Those that change something.
    #[inline(always)]
    fn changing<L: Lanes>(&self, l: L) -> impl Iterator<Item = (Piece, Way)> {
        self.placed(l).flat_map(
            #[inline(always)]
            |placed| {
                let (kinds, p) = (placed.kinds(), placed.p.map(|v| v.array()));
                let some = kinds.steep | kinds.upright | kinds.flat;
                bits(some.into()).map(move |i| {
                    let flat = kinds.flat >> i & 1 != 0;
                    (p.map(|v| v[i]), if flat { Way::Flat } else { Way::Steep })
                })
            },
        )
    }

    /// The bytes it takes besides its own. O(1).
    pub fn bytes(&self) -> usize {
        size_of_val(self.form.eights())
    }

    /// The least x and y and the greatest x and y that it may reach, the first two
    /// no less than the last if it covers nothing. O(1).
    pub fn reach(&self) -> [f32; 4] {
        self.spot
            .bounds(self.form.bounds)
            .map(|v| v as f32 / ONE as f32)
    }

    /// How many pieces it may have, each of which drawing any part of it looks at.
    /// O(1).
    pub fn size(&self) -> usize {
        8 * self.form.eights().len()
    }

    /// The work that drawing the pixels `area` of it takes beside what each pixel
    /// does, one of these being 1: `STEP` for each row there that its steep pieces
    /// pass, each column that its flat ones do, and each row of those beside it.
    /// O(p) for p pieces.
    pub fn work(&self, area: &Raster) -> u64 {
        let [left, top] = [area.x, area.y];
        let (right, bottom) = (left + area.width as i32, top + area.height as i32);
        STEP * at_level!(Kernel::chosen(), l => self.work_steps(l, [left, top, right, bottom]))
    }

    /// Counts the steps across `view` (`[left, top, right, bottom]`) eight
    /// pieces at a time directly from piece endpoints, without computing cubic
    /// coefficients. O(p) for p pieces.
    #[inline(always)]
    fn work_steps<L: Lanes>(&self, l: L, [left, top, right, bottom]: [i32; 4]) -> u64 {
        let place = self.place(l);
        let (zero, one_less) = (l.wholes(0), l.wholes(ONE - 1));
        let [vleft, vtop, vright, vbottom] = [left, top, right, bottom].map(|v| l.wholes(v));
        let [left_fine, right_fine] = [l.wholes(left * ONE), l.wholes(right * ONE)];
        let passed = |a: L::I, b: L::I, lo: L::I, hi: L::I| {
            let first = a.min(b).down::<10>().max(lo);
            let end = (a.max(b) + one_less).down::<10>().min(hi);
            (end - first).max(zero)
        };
        let mut total = 0u64;
        let mut at = 0;
        let len = place.len();
        while at < len {
            let chunk_end = (at + 128).min(len);
            let mut acc = zero;
            while at < chunk_end {
                let (notes, mut flat, [mut from, mut to, mut a, mut b]) = place.bounds_of(at);
                at += 1;
                let mut some = notes.some();
                if some.signs() == 0 {
                    continue;
                }
                let mut straight = notes.0.up::<29>().down::<31>();
                let short = some.without((to - from).above(zero));
                if short.signs() != 0 {
                    let s_from = a.min(b);
                    let s_to = a.max(b);
                    let s_across = from;
                    let s_flat = flat ^ l.wholes(-1);
                    some = some.without(a.equal(b) & short);
                    from = from.or(s_from, short);
                    to = to.or(s_to, short);
                    a = a.or(s_across, short);
                    b = b.or(s_across, short);
                    flat = flat.or(s_flat, short);
                    straight = straight.or(l.wholes(-1), short);
                }
                let active = some.without(flat & straight);
                let steep_n = passed(from, to, vtop, vbottom);
                let aside = left_fine.above(from) | to.above(right_fine);
                let flat_n =
                    passed(from, to, vleft, vright) + (passed(a, b, vtop, vbottom) & aside);
                acc = acc + (steep_n.or(flat_n, flat) & active);
            }
            for v in acc.array() {
                total += u64::from(v as u32);
            }
        }
        total
    }

    /// Whether drawing its pixels, `area`, takes no more work than `most`: 1 for each of
    /// them, but 256 at most for each tile of 16 by 16 that it touches, `STEP` for each
    /// step, and `SETTLED` more where parts may lie over one another. O(1) unless it
    /// comes near that, O(p) then for p pieces.
    pub fn takes_at_most(&self, area: &Raster, most: u64) -> bool {
        let [width, height] = [area.width, area.height].map(u64::from);
        let pieces = self.size() as u64;
        let takes = |steps: u64| {
            // Along a contour lies a border of tiles every eight steps at most, and it
            // has a piece at least.
            let pixels = (width * height).min(256 * (pieces + steps / 8));
            let step = if self.form.numbered {
                STEP + SETTLED
            } else {
                STEP
            };
            pixels + step * steps
        };
        takes(pieces * (width.max(height) + 1)) <= most || takes(self.work(area) / STEP) <= most
    }

    /// Whether it covers all of `[x0, y0, x1, y1]`, in pixels, whole, and none of
    /// its edges passes there. O(1) when the shape's bounds do not enclose the
    /// area, else O(p) for p pieces.
    pub fn surrounds(&self, area: [f64; 4]) -> bool {
        if self.form.eights().is_empty() {
            return false;
        }
        let unit = f64::from(ONE);
        let [x0, y0] = [area[0], area[1]].map(|v| (v * unit).floor() as i64);
        let [x1, y1] = [area[2], area[3]].map(|v| (v * unit).ceil() as i64);
        let [s0, s1, s2, s3] = self.spot.bounds(self.form.bounds).map(i64::from);
        if s0 - 1 > x0 || s1 - 1 > y0 || s2 + 1 < x1 || s3 + 1 < y1 {
            return false;
        }
        at_level!(Kernel::chosen(), l => self.covers(l, [x0, y0, x1, y1]))
    }

    /// Tests whether the outline covers `[x0, y0, x1, y1]` in 1/1.024 px. O(p)
    /// for p pieces.
    #[inline(always)]
    fn covers<L: Lanes>(&self, l: L, [x0, y0, x1, y1]: [i64; 4]) -> bool {
        // At the area's top, and over its height.
        let (mut winding, mut cover) = (0, 0);
        for (piece, way) in self.changing(l) {
            let [from, to, a, b, _, c1, ..] = piece.map(i64::from);
            let bend = bend(&piece);
            let across = [a.min(b) - bend, a.max(b) + bend];
            let ([left, right], [high, low]) = match way {
                Way::Steep => (across, [from, to]),
                Way::Flat => ([from, to], across),
            };
            if low <= y0 || high >= y1 || left >= x1 {
                continue;
            }
            if right > x0 {
                return false;
            }
            // Left of it, from a height to another: what lies right of it winds
            // once more where the first is above.
            let [mut first, mut last] = if way == Way::Steep {
                [from, to]
            } else {
                [a, b]
            };
            if c1 & 1 != 0 {
                std::mem::swap(&mut first, &mut last);
            }
            winding += i64::from(first <= y0) - i64::from(last <= y0);
            cover += last.clamp(y0, y1) - first.clamp(y0, y1);
        }
        // Where another winding begins within its height, the two differ.
        cover == winding * (y1 - y0)
            && match self.rule {
                FillRule::NonZero => winding != 0,
                FillRule::EvenOdd => winding & 1 != 0,
            }
    }
}

/// How far a piece may lie from its chord, in 1/1.024 pixel. O(1).
fn bend(piece: &Piece) -> i64 {
    let [from, to, a, b, _, _, c2, c3] = piece.map(i64::from);
    if [a, c2, c3] == [b, 0, 0] {
        return 0;
    }
    // 3 c2 k² strays by a quarter of what it is at the last of its lines, c3 k³ by
    // no more than two fifths.
    let lines = (to - from) / i64::from(ONE) + 2;
    let square = 3 * c2.abs() * lines * lines / 4;
    let cube = (c3.abs() >> 3) * lines * lines * lines * 2 / 5;
    ((square + cube) >> 14) + 1
}

#[cfg(test)]
mod tests {
    use super::super::Drawer;
    use super::super::trace::Trace;
    use super::*;
    use crate::outline::{Command, IDENTITY};
    use crate::shader::interpret::Random;

    fn shape(commands: impl IntoIterator<Item = Command>, rule: FillRule) -> Shape {
        let (mut trace, mut shape) = (Trace::default(), Shape::default());
        trace.set(commands);
        assert!(shape.set(&mut trace, &IDENTITY, rule, usize::MAX));
        shape
    }

    /// What rectangles, each `[x0, y0, x1, y1]`, fill under `rule`.
    fn rectangles(sides: &[[f32; 4]], rule: FillRule) -> Shape {
        let sides = sides.iter().flat_map(|&[x0, y0, x1, y1]| {
            let corners = [[x0, y1], [x1, y1], [x1, y0]].map(Command::Line);
            [Command::Move([x0, y0])].into_iter().chain(corners)
        });
        shape(sides, rule)
    }

    #[test]
    fn counts_the_steps_that_an_area_takes() {
        let rows = |y, height| Raster {
            x: 0,
            y,
            width: 5,
            height,
        };
        // Of its two upright sides, wherever they lie; the level ones take none.
        let box_ = rectangles(&[[-3.0, 2.0, 7.0, 22.0]], FillRule::NonZero);
        assert_eq!(box_.work(&rows(0, 30)), STEP * 2 * 20);
        assert_eq!(box_.work(&rows(4, 3)), STEP * 2 * 3);
        assert_eq!(box_.work(&rows(0, 2)) + box_.work(&rows(23, 9)), 0);
        // A flat one takes its columns, and its rows right of the area.
        let slanted = [[9.0, 4.0], [0.0, 4.0]].map(Command::Line);
        let slanted = [Command::Move([0.0; 2])].into_iter().chain(slanted);
        assert_eq!(
            shape(slanted, FillRule::NonZero).work(&rows(1, 2)),
            STEP * ((5 + 2) + 2)
        );
    }

    #[test]
    fn surrounds_what_it_covers_whole() {
        use FillRule::{EvenOdd, NonZero};
        let area = [2.0, 3.0, 8.0, 9.5];
        // Around it, a longer line than a piece may be; at its sides; and across
        // one of them.
        for (sides, whole) in [
            ([-3000.0, -1.0, 9.0, 10.0], true),
            ([2.0, 3.0, 8.0, 10.0], true),
            ([3.0, 3.0, 8.0, 10.0], false),
            ([2.0, 3.0, 8.0, 9.0], false),
            ([9.0, 3.0, 12.0, 10.0], false),
        ] {
            assert_eq!(
                rectangles(&[sides], NonZero).surrounds(area),
                whole,
                "{sides:?}"
            );
        }
        // Twice around it, and around it with a corner cut off.
        let twice = [[0.0, 0.0, 9.0, 10.0], [1.0, 1.0, 10.0, 11.0]];
        assert!(rectangles(&twice, NonZero).surrounds(area));
        assert!(!rectangles(&twice, EvenOdd).surrounds(area));
        let corner = [[0.0, 0.0, 9.0, 10.0], [7.0, 9.0, 9.0, 10.0]];
        assert!(!rectangles(&corner, EvenOdd).surrounds(area));
    }

    #[test]
    fn surrounds_only_whole_pixels() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let mut whole = 0;
        for round in 0..2000 {
            let mut place = || random.below(4096) as f32 / 64.0 - 16.0;
            let mut point = || [place(), place()];
            let start = [Command::Move(point())];
            let curves: [_; 3] = std::array::from_fn(|_| Command::Cubic(point(), point(), point()));
            let rule = [FillRule::NonZero, FillRule::EvenOdd][round % 2];
            let shape = shape(start.into_iter().chain(curves), rule);
            let [x, y, width, height] = [28, 28, 5, 5].map(|most| random.below(most) as u32);
            let area = Raster {
                x: x as i32,
                y: y as i32,
                width: 1 + width,
                height: 1 + height,
            };
            let far = [area.x + area.width as i32, area.y + area.height as i32];
            if shape.surrounds([area.x, area.y, far[0], far[1]].map(f64::from)) {
                let mut out = vec![0; (area.width * area.height) as usize];
                Drawer::default().fill(
                    Kernel::chosen(),
                    &shape,
                    &area,
                    &mut out,
                    area.width as usize,
                );
                assert!(out.iter().all(|&light| light == 255), "{round}: {out:?}");
                whole += 1;
            }
        }
        assert!(whole > 100, "{whole}");
    }
}

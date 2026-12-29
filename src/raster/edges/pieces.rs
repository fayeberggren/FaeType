//! Pieces at a size and place, in the whole numbers that drawing counts in.

use super::ONE;
use super::form::{Form, Kinds, Notes, scale_of};
use super::lanes::{self, Ints, Lanes, VertFloats, Vertical};
use super::step::Number;
use crate::outline::Transform;

/// How far out an outline may reach before it is moved, in pixels.
pub const FAR: f32 = 262_144.0;

/// And how far it may be moved: four times any place still is a number of 32
/// bits, in 1/1.024 pixel.
const MOVED: f32 = FAR - 8.0;

/// How long a piece may be unless it is upright, in pixels: its numbers then
/// give its places to 1/1.024.
pub const LONG: f32 = 64.0;

/// `[from, to, a, b, c0, c1, c2, c3]`: from `from` up to `to` along its main
/// axis, its place across goes from `a` to `b`, all in 1/1.024 pixel; and at the
/// k-th border of a pixel after the first one past `from` it is
/// c0 + (k (c1 + k (3 c2 + (c3 k >> 3))) >> 14), c1 and c2 in 2⁻²⁴ pixel, c3 in
/// 2⁻²⁷. The winding right of it or above it is 1 higher, or, where c1 is odd,
/// lower; that bit of c1 counts for nothing else.
pub type Piece = [i32; 8];

/// How large a form's units are in 1/1.024 pixel, their scale, and where their
/// origin lies.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spot {
    scale: f32,
    at: [i32; 2],
}

impl Spot {
    /// That of an outline that is taken to pixels by `to`. O(1).
    pub fn of(to: &Transform) -> Spot {
        let at = [to[4], to[5]].map(|v| v.clamp(-MOVED, MOVED) * ONE as f32);
        Spot {
            scale: scale_of(to).0,
            at: at.map(|v| v.round_ties_even() as i32),
        }
    }

    /// Where least x and y and greatest x and y in a form's units lie, in 1/1.024
    /// pixel. O(1).
    pub fn bounds(&self, of: [f32; 4]) -> [i32; 4] {
        let fine = self.scale * ONE as f32;
        std::array::from_fn(|i| {
            ((of[i] * fine).round_ties_even() as i32).saturating_add(self.at[i % 2])
        })
    }

    /// The pixels that those take: left, top, right, and bottom. O(1).
    pub fn pixels(&self, of: [f32; 4]) -> [i32; 4] {
        let [left, top, right, bottom] = self.bounds(of);
        let up = |v: i32| v.saturating_add(ONE - 1) >> 10;
        [left >> 10, top >> 10, up(right), up(bottom)]
    }
}

/// Where a form's pieces lie at a size and place.
#[derive(Clone, Copy)]
pub struct Place<'a, L: Lanes> {
    l: L,
    form: &'a Form,
    /// The units' size in 1/1.024 pixel, and where their origin lies.
    scale: L::F,
    at: [L::I; 2],
}

/// Eight pieces at a size and place.
pub struct Placed<L: Lanes> {
    /// Their numbers: those of one [`Piece`] are in one lane of each.
    pub p: [L::I; 8],
    /// Pieces may lie over one another only where these are more than one apart;
    /// 0 for one that nothing lies over.
    pub part: L::I,
    pub notes: Notes<L>,
    /// A bit for each that there is.
    pub some: u8,
    /// Between which heights each lies, where that was asked for.
    pub heights: [L::I; 2],
}

/// Where eight pieces start and end, in 1/1.024 pixel: from `from` up to `to`
/// along the main axis, and across it from `a` to `b`, with the slopes there times
/// their length. Those of `flat` have x for the main axis.
struct Ends<L: Lanes> {
    flat: L::I,
    from: L::I,
    to: L::I,
    a: L::I,
    b: L::I,
    slopes: [L::F; 2],
}

impl<L: Lanes> Placed<L> {
    /// The numbers of one. O(1).
    pub fn piece(&self, i: usize) -> Piece {
        lanes::map(self.p, |v| v.array()[i])
    }

    /// A bit for each that may reach into rows, from one up to another; for which its
    /// heights are needed. O(1).
    #[inline(always)]
    pub fn within(&self, l: L, rows: [i32; 2]) -> u8 {
        let [low, high] = self.heights;
        let (top, bottom) = (l.wholes(rows[0] * ONE), l.wholes(rows[1] * ONE));
        self.some & (bottom.above(low) & high.above(top)).signs() as u8
    }

    /// The kinds of all. O(1).
    #[inline(always)]
    pub fn kinds(&self) -> Kinds {
        self.notes.kinds(self.some)
    }
}

/// Eight pieces with the `short` ones, which have lost all their length on the grid,
/// made what is left of them: lines along the other axis, upright for `flat` ones and
/// level for the others. O(1).
#[cold]
#[inline(never)]
fn across<L: Lanes>(l: L, short: &L::I, flat: &L::I, placed: &mut Placed<L>) {
    l.apart(
        #[inline(always)]
        || {
            let (short, flat) = (*short, *flat);
            let (zero, one) = (l.wholes(0), l.wholes(1));
            let [along, _, a, b, _, c1, ..] = placed.p;
            let turned = (c1 & one) ^ (a.above(b) & one);
            let line = [a.min(b), a.max(b), along, along, along, turned, zero, zero];
            placed.some &= !(a.equal(b) & short).signs() as u8;
            placed.p = [
                placed.p[0].or(line[0], short),
                placed.p[1].or(line[1], short),
                placed.p[2].or(line[2], short),
                placed.p[3].or(line[3], short),
                placed.p[4].or(line[4], short),
                placed.p[5].or(line[5], short),
                placed.p[6].or(line[6], short),
                placed.p[7].or(line[7], short),
            ];
            let notes = Notes::<L>::line(l, flat ^ l.wholes(-1), turned);
            placed.notes = Notes(placed.notes.0.or(notes.0, short));
        },
    );
}

impl<'a, L: Lanes> Place<'a, L> {
    /// That of `form` at a spot. O(1).
    #[inline(always)]
    pub fn of(l: L, form: &'a Form, &Spot { scale, at }: &Spot) -> Self {
        Place {
            l,
            form,
            scale: l.all(scale * ONE as f32),
            at: [l.wholes(at[0]), l.wholes(at[1])],
        }
    }

    /// How many times eight pieces its form has. O(1).
    pub fn len(&self) -> usize {
        self.form.eights().len()
    }

    /// Where numbers in the form's units lie. Those that curves share are the same
    /// still, and none leaves the box. O(1).
    #[inline(always)]
    fn put(&self, v: L::F, at: L::I) -> L::I {
        (v * self.scale).whole() + at
    }

    /// The `at`th eight pieces of the form, if any changes something, with their `heights` if
    /// so asked. O(1).
    #[inline(always)]
    pub fn eight(&self, at: usize, heights: bool) -> Option<Placed<L>> {
        let (l, one, zero) = (self.l, self.l.wholes(1), self.l.wholes(0));
        let (notes, ends) = self.ends(at);
        let Ends {
            flat,
            from,
            to,
            a,
            b,
            slopes,
        } = ends;
        let long = to - from;
        let some = notes.some();
        let mask = some.signs() as u8;
        if mask == 0 {
            return None;
        }
        let [c0, c1, c2, c3] = l.eval_numbers([from, long], [a, b], slopes, mask);
        let c1 = c1.without(one) | notes.turned(l);
        let mut placed = Placed {
            p: [from, to, a, b, c0, c1, c2, c3],
            part: l.load(&self.form.eights()[at].0[7]).bits(),
            notes,
            some: mask,
            heights: if heights {
                self.heights(&ends)
            } else {
                [zero; 2]
            },
        };
        let short = some.without(long.above(zero));
        if short.signs() != 0 {
            let mut tmp = placed;
            across(l, &short, &flat, &mut tmp);
            placed = tmp;
        }
        Some(placed)
    }

    /// Where the form's `at`th eight pieces start and end, without slopes. O(1).
    #[inline(always)]
    pub(super) fn bounds_of(&self, at: usize) -> (Notes<L>, L::I, [L::I; 4]) {
        let (l, eight, [x, y]) = (self.l, &self.form.eights()[at], self.at);
        let notes = Notes::of(l, eight);
        let flat = notes.flat();
        let (along, across) = (y.or(x, flat), x.or(y, flat));
        let from = l.load(&eight.0[0]);
        let to = l.load(&eight.0[1]);
        let a = l.load(&eight.0[2]);
        let b = l.load(&eight.0[3]);
        (
            notes,
            flat,
            [
                self.put(from, along),
                self.put(to, along),
                self.put(a, across),
                self.put(b, across),
            ],
        )
    }

    /// Where the form's `at`th eight pieces start and end. O(1).
    #[inline(always)]
    fn ends(&self, at: usize) -> (Notes<L>, Ends<L>) {
        let (l, eight, [x, y]) = (self.l, &self.form.eights()[at], self.at);
        let notes = Notes::of(l, eight);
        let flat = notes.flat();
        let (along, across) = (y.or(x, flat), x.or(y, flat));
        let from = l.load(&eight.0[0]);
        let to = l.load(&eight.0[1]);
        let a = l.load(&eight.0[2]);
        let b = l.load(&eight.0[3]);
        let starts = l.load(&eight.0[4]);
        let ends = l.load(&eight.0[5]);
        let ends = Ends {
            flat,
            from: self.put(from, along),
            to: self.put(to, along),
            a: self.put(a, across),
            b: self.put(b, across),
            slopes: [starts * self.scale, ends * self.scale],
        };
        (notes, ends)
    }

    /// Between which heights each of eight pieces lies, in 1/1.024 pixel. O(1).
    #[inline(always)]
    fn heights(
        &self,
        &Ends {
            flat,
            from,
            to,
            a,
            b,
            slopes,
        }: &Ends<L>,
    ) -> [L::I; 2] {
        let l = self.l;
        // A flat one may rise and fall between its ends, but not past its control
        // points (a third of its slopes from its ends, or, where `numbers` turns a
        // short cubic into the parabola of the same ends and mean, halfway between
        // its ends plus a quarter of the difference of its slopes). A tiny one's
        // slopes may be any numbers.
        let far = l.all((1 << 29) as f32);
        let neg_far = l.all(-0.0) - far;
        let first = (slopes[0] * l.all(1.0 / 3.0)).min(far).max(neg_far).whole();
        let last = (slopes[1] * l.all(1.0 / 3.0)).min(far).max(neg_far).whole();
        let (p, q) = (a + first, b - last);
        let mid = (a + b).down::<1>()
            + ((slopes[0] - slopes[1]) * l.all(0.25))
                .min(far)
                .max(neg_far)
                .whole();
        let margin = l.wholes(4);
        [
            from.or(a.min(b).min(p.min(q)).min(mid) - margin, flat),
            to.or(a.max(b).max(p.max(q)).max(mid) + margin, flat),
        ]
    }

    /// The rows, from one up to another, that the form's `at`th eight pieces lie in.
    /// O(1).
    #[inline(always)]
    pub fn rows(&self, at: usize) -> [i32; 2] {
        let (notes, ends) = self.ends(at);
        let ([low, high], none) = (self.heights(&ends), notes.some() ^ self.l.wholes(-1));
        let low = low.or(self.l.wholes(i32::MAX), none).array();
        let high = high.or(self.l.wholes(-i32::MAX), none).array();
        let low = low.into_iter().fold(i32::MAX, i32::min);
        let high = high.into_iter().fold(-i32::MAX, i32::max);
        [low >> 10, (high + ONE - 1) >> 10]
    }
}

/// The numbers c0 to c3 of eight [`Piece`]s, all but c1's lowest bit: they start
/// at `from`, are `long`, go from `a` to `b`, and have the slopes `starts` and
/// `ends` there, times their length. O(1).
#[inline(always)]
pub(super) fn numbers<V: Vertical>(
    l: V,
    [from, long]: [V::I; 2],
    [a, b]: [V::I; 2],
    [starts, ends]: [V::F; 2],
) -> [V::I; 4] {
    // Along the main axis in pixels, across it in 1/1.024.
    let pixels = |v: V::I| l.floats(v) * l.all(1.0 / ONE as f32);
    let whole = l.wholes(ONE);
    let start = pixels(whole - (from & l.wholes(ONE - 1)));
    let long = pixels(long);
    let rise = l.floats(b - a);
    let c2 = rise * l.all(3.0) - (starts + starts) - ends;
    let c3 = starts + ends - (rise + rise);
    // Under half a pixel it is the parabola of the same ends and mean, and
    // what is as good as a point is straight: their numbers would be too great.
    let gone = c3 & long.less(l.all(0.5));
    let c3 = c3 - gone;
    let c2 = (c2 + gone * l.all(1.5)) & l.all(1.0 / 16.0).at_most(long);
    let c1 = rise - c2 - c3;
    // The same cubic from the first border.
    let inverse = l.all(1.0) / long;
    let square = inverse * inverse;
    let (b1, b2, b3) = (c1 * inverse, c2 * square, c3 * (square * inverse));
    let slant = start * b3;
    let bend = b2 + slant;
    let c0 = a + (start * (b1 + start * bend)).whole();
    let c1 = b1 + start * (bend + bend + slant);
    let c2 = bend + (slant + slant);
    // Each is rounded so that the next makes up for most of it on the way to
    // the last border.
    let unit = l.all(16_384.0);
    let way = (long - start).max(l.all(0.0));
    let c3 = b3 * (unit * l.all(8.0));
    let i3 = c3.near();
    let rest = (c3 - i3) * l.all(0.125) * way;
    let c2 = c2 * unit + rest * l.all(1.5);
    let i2 = (c2 * l.all(1.0 / 3.0)).near();
    let i1 = c1 * unit - rest * way * l.all(0.5625) + (c2 - i2 * l.all(3.0)) * way;
    // Only those of a piece that passes no border can be greater, where nothing
    // asks for them.
    let most = l.all(2_147_483_520.0);
    let neg_most = l.all(-0.0) - most;
    [
        c0,
        i1.min(most).max(neg_most).whole(),
        i2.min(most).max(neg_most).whole(),
        i3.min(most).max(neg_most).whole(),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::trace::Trace;
    use super::super::{Drawer, Shape};
    use crate::outline::{Command, IDENTITY};
    use crate::raster::{FillRule, Raster};
    use crate::simd::Kernel;

    /// A flat cubic shorter than half a pixel is drawn as the parabola of the
    /// same ends and mean, which can dip past the original cubic's control
    /// polygon; cutting the view at that row border must still include it.
    #[test]
    fn short_flat_cubic_matches_when_cut_at_row_border() {
        let commands = [
            Command::Move([0.636_583_4, 0.155_972]),
            Command::Cubic(
                [0.773_557_1, 0.018_998_3],
                [0.910_530_8, 0.001_891_926_9],
                [1.047_504_5, 0.001_891_926_9],
            ),
            Command::Line([1.047_504_5, -1.0]),
            Command::Line([0.636_583_4, -1.0]),
            Command::Close,
        ];
        let (mut trace, mut shape) = (Trace::default(), Shape::default());
        trace.set(commands);
        shape.set(&mut trace, &IDENTITY, FillRule::NonZero, usize::MAX);
        let whole_area = shape.pixels();
        assert!(whole_area.y < 0 && whole_area.y + whole_area.height as i32 > 0);
        let mut drawer = Drawer::default();
        let mut whole = vec![0; (whole_area.width * whole_area.height) as usize];
        drawer.fill(
            Kernel::chosen(),
            &shape,
            &whole_area,
            &mut whole,
            whole_area.width as usize,
        );
        let cut = Raster {
            x: whole_area.x,
            y: whole_area.y,
            width: whole_area.width,
            height: (-whole_area.y) as u32,
        };
        let mut part = vec![0; (cut.width * cut.height) as usize];
        drawer.fill(
            Kernel::chosen(),
            &shape,
            &cut,
            &mut part,
            cut.width as usize,
        );
        assert_eq!(part, whole[..part.len()]);
    }

    /// Its end is where the next one starts, or a pixel that is settled by what
    /// passes its left side goes wrong there.
    #[test]
    fn a_piece_that_has_lost_its_length_goes_on_across() {
        let flat = [
            [20.0, 15.463],
            [20.0, 24.537],
            [23.208, 16.792],
            [20.0001, 15.463],
        ];
        // Steep (|dy| > |dx|), loses all height on the 1/1.024 grid (both y's
        // round to 15.25 = 15.616 / 1.024), and steps from x = 20.0 (20.480) to
        // x = 20.0 + 1/1.024 (20.481). Combined with an overlapping top half so
        // pixel (20, 15) has both winding 0 and winding 2, dropping the piece
        // shifts the settled left winding above y = 15.25 by 1 (~64 of 255).
        let steep = [
            [19.0, 15.8],
            [20.0 + 0.1 / 1024.0, 15.25 - 0.48 / 1024.0],
            [20.0 + 0.9 / 1024.0, 15.25 + 0.48 / 1024.0],
            [20.5, 15.8],
        ];
        let cover = [[18.0, 15.0], [22.0, 15.0], [22.0, 15.5], [18.0, 15.5]];
        for (corners, extra) in [(flat, None), (steep, Some(cover))] {
            let draw = |parts: [u32; 4], shift: f32| {
                let (mut trace, mut shape) = (Trace::default(), Shape::default());
                trace.begin();
                for (i, part) in parts.into_iter().enumerate() {
                    let a = [corners[i][0] + shift, corners[i][1]];
                    let b = [corners[(i + 1) % 4][0] + shift, corners[(i + 1) % 4][1]];
                    trace.line(a, b, part);
                }
                if let Some(cover) = extra {
                    for i in 0..4 {
                        trace.line(
                            cover[i],
                            cover[(i + 1) % 4],
                            if parts[0] == 0 { 0 } else { 8 },
                        );
                    }
                }
                shape.set(&mut trace, &IDENTITY, FillRule::NonZero, usize::MAX);
                let area = shape.pixels();
                let mut out = vec![0; (area.width * area.height) as usize];
                let width = area.width as usize;
                Drawer::default().fill(Kernel::chosen(), &shape, &area, &mut out, width);
                out
            };
            // Reference: shifted by 1/512 px in x so the steep piece no longer
            // straddles the pixel border x = 20.0, or unsettled for non-overlapping.
            let reference = if extra.is_some() {
                draw([1, 2, 4, 6], 2.0 / 1024.0)
            } else {
                draw([0; 4], 0.0)
            };
            for (want, settled) in reference.into_iter().zip(draw([1, 2, 4, 6], 0.0)) {
                assert!(want.abs_diff(settled) < 8, "{settled} for {want}");
            }
        }
    }
}

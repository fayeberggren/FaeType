//! Pixels that hold both nothing and more than one winding, which no sum
//! tells: each is settled by itself, from the steps that touch it.

use super::ONE;
use super::cells::{self, DEEP, FEW, Heights, PLANES, ROWS, Rows, SURE, half, rounded, shade};
use super::lanes::{Ints, Lanes, make, map};
use super::step::{Number, Packed};
use super::steps::bits;
use super::trace::{empty_for, room_for};

/// The rows that are settled at a time.
const LANES: usize = 8;
const BLOCKS: usize = ROWS / LANES;

/// The parts that touch each pixel, and the steps they do it with. What a pixel's
/// steps are is looked up only once it is known which pixels parts touch that may
/// lie over one another: those whose numbers are more than one apart.
#[derive(Debug, Default)]
pub struct Marks {
    /// The parts that touch each pixel: 0 for none, twice the number of the one,
    /// or the odd number between twice the one and twice the next, or else
    /// [`MIXED`].
    seen: Vec<u16>,
    /// The pixels that are marked, left, top, right, and bottom, a row after another.
    pub view: [i32; 4],
    width: u32,
    kept: Vec<Kept>,
    lines: Vec<Line>,
    /// The pixels to settle.
    mixed: Vec<Mixed>,
    touches: Vec<Touch>,
    /// Whether more touches the pixels than can be named: the sums tell their light
    /// then.
    full: bool,
}

const MIXED: u16 = u16::MAX;
const NONE: u32 = (1 << 24) - 1;

/// The greatest number of a part. What parts with this one or a greater touch is
/// settled.
pub const MOST: i32 = 0x7fff;

/// The bits of a cell's winding in a pixel of fewer touches than [`FEW`], and of more.
const LESS: usize = 4;
const MORE: usize = 7;

/// The most touches that leave the winding of each cell in so many bits, if the sum is
/// sure.
const fn touches(bits: usize) -> u16 {
    (1 << bits) - 1 - SURE as u16
}

/// The most pixels that are marked at a time, and what `seen` has over the place in
/// `mixed` of each one to settle, once all are known.
pub const PIXELS: usize = 1 << 15;
const SETTLED: u16 = 1 << 15;

/// A pixel to settle, the place of the last of its touches, or [`NONE`], and how many
/// they are.
#[derive(Clone, Copy, Debug)]
struct Mixed {
    pixel: u16,
    count: u16,
    last: u32,
}

/// Eight steps.
#[derive(Clone, Copy, Debug)]
pub struct Kept {
    pub steps: Packed<[i32; LANES]>,
    /// Their first pixels, or where these would be, by their lowest bits.
    pub places: [u16; LANES],
    /// A bit for each that touches its first pixel, its second, and its third.
    pub touched: [u8; 3],
    /// A bit for each if the winding right of it or above it is lower.
    pub turned: u8,
    /// Whether their later pixels lie below the first one, not right of it.
    pub flat: bool,
}

/// A line along an axis, in 1/1.024 pixel from the corner of its first pixel.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub place: u32,
    pub from: i32,
    pub to: i32,
    /// How far it lies from the axis.
    pub across: i32,
    pub level: bool,
    /// Whether the winding right of it or above it is lower.
    pub turned: bool,
}

/// What a pixel to settle is touched with, in 24 bits: a line, as twice its place in
/// `lines` and one more, or a step, as 64 times the place of its eight in `kept`, 8
/// times its lane, and twice how many pixels that one is after the step's first; and
/// the place of the pixel's touch before it in 24 more.
#[derive(Clone, Copy, Debug)]
struct Touch([u16; 3]);

impl Touch {
    #[inline(always)]
    fn new(of: u32, before: u32) -> Self {
        Touch([
            of as u16,
            (of >> 16 | before << 8) as u16,
            (before >> 8) as u16,
        ])
    }

    /// What it is, and the one before it.
    #[inline(always)]
    fn get(self) -> [u32; 2] {
        let [a, b, c] = self.0.map(u32::from);
        [a | (b & 0xff) << 16, b >> 8 | c << 8]
    }
}

/// How many times eight steps, and how many lines, a [`Touch`] can name.
const KEPT: usize = 1 << 18;
const LINES: usize = 1 << 23;

impl Marks {
    /// Heap bytes currently held by its reusable buffers. O(1).
    pub(crate) fn bytes_kept(&self) -> usize {
        self.seen.capacity() * std::mem::size_of::<u16>()
            + self.kept.capacity() * std::mem::size_of::<Kept>()
            + self.lines.capacity() * std::mem::size_of::<Line>()
            + self.mixed.capacity() * std::mem::size_of::<Mixed>()
            + self.touches.capacity() * std::mem::size_of::<Touch>()
    }

    /// Forgets all touches, to mark the pixels of a `view`. O(p) for p of them.
    pub fn clear(&mut self, view: [i32; 4]) {
        let [width, height] = [0, 1].map(|i| (view[2 + i] - view[i]) as usize);
        empty_for(&mut self.seen, width * height);
        self.seen.resize(width * height, 0);
        (self.view, self.width) = (view, width as u32);
        self.kept.clear();
        self.lines.clear();
        self.mixed.clear();
        self.touches.clear();
        self.full = false;
    }

    /// How many pixels a row has, and what a place is less than its row times that and
    /// its column. O(1).
    pub fn rows(&self) -> [i32; 2] {
        let [left, top, right, _] = self.view;
        let width = right - left;
        [width, top.wrapping_mul(width).wrapping_add(left)]
    }

    /// Whether any pixel is to be settled. O(1).
    pub fn some(&self) -> bool {
        !self.mixed.is_empty()
    }

    /// Keeps eight steps, for the pixels to settle that [`Marks::touch`] finds.
    /// O(1).
    #[inline(always)]
    pub fn keep(&mut self, kept: Kept) {
        self.full |= self.kept.len() == KEPT;
        if !self.full {
            room_for(&mut self.kept, 1);
            self.kept.push(kept);
        }
    }

    /// Marks that a part touches a pixel. O(1).
    #[inline(always)]
    pub fn touch(&mut self, pixel: usize, part: i32) {
        let Some(seen) = self.seen.get_mut(pixel) else {
            return;
        };
        let part = 2 * part as u16;
        let apart = part.wrapping_sub(*seen);
        if *seen == 0 && part < MIXED - 1 {
            *seen = part;
        } else if apart.wrapping_add(1) > 2 || part == MIXED - 1 {
            self.meet(pixel, part);
        }
    }

    /// Marks that a part touches a pixel that others touched. O(1).
    #[cold]
    fn meet(&mut self, pixel: usize, part: u16) {
        let seen = &mut self.seen[pixel];
        if seen.is_multiple_of(2) && part.abs_diff(*seen) == 2 && part < MIXED - 1 {
            *seen = part.min(*seen) + 1;
        } else if *seen != MIXED {
            *seen = MIXED;
            room_for(&mut self.mixed, 1);
            self.mixed.push(Mixed {
                pixel: pixel as u16,
                last: NONE,
                count: 0,
            });
        }
    }

    /// Marks that a part touches the pixels along a line, and keeps that. O(p) for
    /// p of them.
    pub fn line(&mut self, line: Line, part: i32) {
        for pixel in self.pixels_of(line) {
            self.touch(pixel, part);
        }
        self.full |= self.lines.len() == LINES;
        if !self.full {
            room_for(&mut self.lines, 1);
            self.lines.push(line);
        }
    }

    /// The pixels along a line. O(1).
    #[inline(always)]
    fn pixels_of(&self, line: Line) -> impl Iterator<Item = usize> + use<> {
        let next = if line.level { 1 } else { self.width as usize };
        (line.place as usize..)
            .step_by(next)
            .take(((line.to + ONE - 1) >> 10) as usize)
    }

    /// Lists what touches the pixels to settle. O(p) for the p touches of all pixels.
    pub fn find(&mut self) {
        for (i, mixed) in self.mixed.iter().enumerate() {
            self.seen[usize::from(mixed.pixel)] = i as u16 | SETTLED;
        }
        for i in 0..self.kept.len() {
            let Kept { touched, flat, .. } = self.kept[i];
            let next = if flat { self.width as u16 } else { 1 };
            for (n, touched) in touched.into_iter().enumerate() {
                for lane in bits(touched.into()) {
                    let first = self.kept[i].places[lane];
                    self.add(
                        first.wrapping_add(n as u16 * next),
                        (i << 6 | lane << 3 | n << 1) as u32,
                    );
                }
            }
        }
        for i in 0..self.lines.len() {
            for pixel in self.pixels_of(self.lines[i]) {
                self.add(pixel as u16, (i << 1 | 1) as u32);
            }
        }
        if self.full {
            self.mixed.clear();
        }
    }

    /// Lists that something touches a pixel, if that is to be settled. O(1).
    #[inline(always)]
    fn add(&mut self, pixel: u16, of: u32) {
        let seen = self.seen[usize::from(pixel)];
        if seen < SETTLED {
            return;
        }
        // One with that bit may be a pixel's parts, too.
        let mixed = self.mixed.get_mut(usize::from(seen % SETTLED));
        let Some(mixed) = mixed.filter(|mixed| mixed.pixel == pixel) else {
            return;
        };
        let count = self.touches.len() as u32;
        self.full |= count == NONE;
        if count < NONE {
            mixed.count = mixed.count.saturating_add(1);
            let before = std::mem::replace(&mut mixed.last, count);
            room_for(&mut self.touches, 1);
            self.touches.push(Touch::new(of, before));
        }
    }

    /// From which point through which one to which that goes which touches a pixel,
    /// from its corner in 1/1.024 of it, whether it is turned, and its
    /// [bulge](Packed::points). O(1).
    #[inline(always)]
    fn points(&self, of: u32, pixel: u32) -> ([[i32; 2]; 3], bool, i32) {
        let of = of as usize;
        if of & 1 != 0 {
            let line = &self.lines[of / 2];
            let n = pixel - line.place;
            let n = if line.level { n } else { n / self.width };
            let [from, to] = [line.from, line.to].map(|v| {
                let along = (v - n as i32 * ONE).clamp(0, ONE);
                if line.level {
                    [along, line.across]
                } else {
                    [line.across, along]
                }
            });
            return ([from, to, to], line.turned, 0);
        }
        let kept = &self.kept[of >> 6];
        let (lane, n) = (of >> 3 & 7, (of >> 1 & 3) as i32);
        let Packed { across, along } = kept.steps;
        let step = Packed {
            across: across[lane],
            along: along[lane],
        };
        let (points, bulge) = step.points();
        let moved = points.map(|[along, across]| {
            let across = across - n * ONE;
            if kept.flat {
                [along, across]
            } else {
                [across, along]
            }
        });
        (moved, kept.turned >> lane & 1 != 0, bulge)
    }

    /// What that adds to the pixel's sum. O(1).
    fn own<L: Lanes>(&self, l: L, of: u32, pixel: u32) -> i32 {
        let ([from, .., to], turned, _) = self.points(of, pixel);
        let of = of as usize;
        let own = if of & 1 != 0 {
            let level = self.lines[of / 2].level;
            let share = if level { 0 } else { ONE - from[0] };
            (share * (to[1] - from[1]) + ONE / 2) >> 10
        } else {
            let kept = &self.kept[of >> 6];
            let Packed { across, along } = kept.steps;
            let [across, along] = map([across, along], |v| l.load_wholes(&v));
            let step = Packed { across, along }.step();
            let own = if kept.flat {
                map(step.flat_rows(), |[begun, _]| begun)
            } else {
                let [first, second, third] = step.steep();
                [first, first + second, first + second + third]
            };
            own[of >> 1 & 3].array()[of >> 3 & 7]
        };
        if turned { -own } else { own }
    }

    /// The windings on the left side of a pixel with such a `sum`, in 1/1.024: what its
    /// touches don't add to that, once what comes in from there or goes there is taken
    /// off. O(t) for its t touches.
    fn least<L: Lanes>(&self, l: L, mixed: &Mixed, sum: i32) -> i32 {
        let (mut least, mut last) = (sum, mixed.last);
        while let Some(touch) = self.touches.get(last as usize) {
            let of;
            [of, last] = touch.get();
            let ([from, .., to], turned, _) = self.points(of, mixed.pixel.into());
            least = least.wrapping_sub(self.own(l, of, mixed.pixel.into()));
            for ([x, y], less) in [(from, turned), (to, !turned)] {
                if x <= 0 {
                    let y = y.clamp(0, ONE);
                    least = least.wrapping_add(if less { y } else { -y });
                }
            }
        }
        least
    }

    /// Where its pixels lie in a view that holds its own. O(1).
    fn places(&self, view: [i32; 4]) -> impl Fn(u16) -> usize + Copy + use<> {
        let width = (view[2] - view[0]) as usize;
        let [left, top] = [0, 1].map(|i| (self.view[i] - view[i]) as usize);
        let own = self.width;
        let same = left == 0 && top == 0 && own as usize == width;
        move |pixel| {
            if same {
                return usize::from(pixel);
            }
            let [row, column] = [u32::from(pixel) / own, u32::from(pixel) % own];
            (top + row as usize) * width + left + column as usize
        }
    }

    /// Gives each mixed pixel, whose touches [`Marks::find`] listed, its light in `out`,
    /// the pixels of `view`, from its sum in `sums`, and tells whether 16 bits are sure
    /// to tell the sums of all. O(t) for the t touches of all pixels.
    #[inline(never)]
    pub fn settle<L: Lanes, const EVEN_ODD: bool>(
        &self,
        l: L,
        view: [i32; 4],
        sums: &[i16],
        out: &mut [u8],
    ) -> bool {
        l.apart(
            #[inline(always)]
            || {
                let place = self.places(view);
                let mut sure = true;
                for mixed in &self.mixed {
                    let place = place(mixed.pixel);
                    let sum = sums[place].into();
                    let (light, many) = if mixed.count <= const { touches(LESS) } {
                        self.light::<L, EVEN_ODD, LESS>(l, mixed, sum, false)
                    } else {
                        self.light_more::<L, EVEN_ODD>(l, mixed, sum)
                    };
                    sure &= !many;
                    out[place] = shade(light);
                }
                sure
            },
        )
    }

    /// Settles a pixel with more than `touches(LESS)` touches. O(t) for its t
    /// touches.
    #[cold]
    #[inline(never)]
    fn light_more<L: Lanes, const EVEN_ODD: bool>(
        &self,
        l: L,
        mixed: &Mixed,
        sum: i32,
    ) -> (i32, bool) {
        l.apart(
            #[inline(always)]
            || {
                if mixed.count <= const { touches(PLANES) } {
                    self.light::<L, EVEN_ODD, PLANES>(l, mixed, sum, false)
                } else if mixed.count <= const { touches(MORE) } {
                    self.light::<L, EVEN_ODD, MORE>(l, mixed, sum, false)
                } else {
                    self.light::<L, EVEN_ODD, DEEP>(l, mixed, sum, false)
                }
            },
        )
    }

    /// Gives each mixed pixel its light in `out`, whose rows lie `stride` bytes apart, as
    /// [`Marks::settle`] does, but from its whole sum in `sums`. O(t) for the t touches
    /// of all pixels.
    pub fn settle_again<L: Lanes, const EVEN_ODD: bool>(
        &self,
        l: L,
        view: [i32; 4],
        sums: &[i32],
        out: &mut [u8],
        stride: usize,
    ) {
        let (place, width) = (self.places(view), (view[2] - view[0]) as usize);
        for mixed in &self.mixed {
            let place = place(mixed.pixel);
            let (light, _) = self.light::<L, EVEN_ODD, DEEP>(l, mixed, sums[place], true);
            out[place / width * stride + place % width] = shade(light);
        }
    }

    /// The light of a pixel by its `sum`, or the lowest 16 bits of that if it isn't
    /// `whole`, and whether it has [many](cells::many) windings, so that it has to be:
    /// it is cut into rows of cells, and those that nothing fills are counted. O(t) for
    /// its t touches.
    #[inline(always)]
    fn light<L: Lanes, const EVEN_ODD: bool, const BITS: usize>(
        &self,
        l: L,
        mixed @ &Mixed {
            pixel,
            mut last,
            count,
        }: &Mixed,
        sum: i32,
        whole: bool,
    ) -> (i32, bool) {
        // How far the rows may be from the sum of all touches, in 32nds of 1/1.024. Where
        // a step ends near one, a row's share reaches a 16th of the pixel up or down from
        // it, so what a touch passes across, there and back, counts as much too far or too
        // near at most; its two halves are taken for straight, a sixth of the way that its
        // middle lies from between its ends; and all is rounded.
        let mut off = 0;
        let at: [_; BLOCKS] = make(|block| Heights::from(block * LANES, |v| l.load_wholes(&v)));
        let mut rows = [Rows::<L::I, BITS>::none(l.wholes(0)); BLOCKS];
        let mut ends = [ONE; ROWS + 1];
        let all = |test: bool| l.wholes(-i32::from(test));
        while let Some(touch) = self.touches.get(last as usize) {
            let of;
            [of, last] = touch.get();
            let (points, turned, bulge) = self.points(of, pixel.into());
            // A few may as well pass the whole pixel.
            let wide = if BITS == LESS {
                ONE
            } else {
                (points[2][0] - points[0][0]).abs()
            };
            off += 2 * wide + 5 * bulge + 3 * 32;
            let row_at = |y: i32| (y.clamp(0, ONE) + (ONE / ROWS as i32) / 2 - 1) >> 6;
            let first = [
                row_at(points[0][1]),
                row_at(points[1][1]),
                row_at(points[2][1]),
            ];
            for (i, comes) in [(0, true), (2, false)] {
                let [x, y] = points[i];
                // One that ends beside the pixel does nothing at that height.
                if (0..=ONE).contains(&x) && (0..ONE).contains(&y) {
                    let end = &mut ends[first[i] as usize];
                    *end = y.min(*end);
                }
                if x <= 0 {
                    for (rows, at) in rows.iter_mut().zip(&at) {
                        rows.beside(at, l.wholes(y), all(comes == turned));
                    }
                }
            }
            for i in 0..2 {
                if first[i] == first[i + 1] {
                    continue;
                }
                let [[x, y], [end, to]] = [points[i], points[i + 1]];
                let slope = l.wholes(((end - x) << 12) / (to - y));
                let less = all((y > to) != turned);
                let [x, y, to] = map([x, y, to], |v| l.wholes(v));
                for (rows, at) in rows.iter_mut().zip(&at) {
                    let passed = at.passed(y, to);
                    if passed.signs() != 0 {
                        rows.pass(at, passed, [x, y], slope, less);
                    }
                }
            }
        }
        let shares = shares(l, &ends);
        let told = rows
            .iter()
            .zip(shares)
            .fold([l.wholes(0); 2], |told, (rows, share)| {
                let more = rows.known(share);
                [told[0] + more[0], told[1] + more[1]]
            });
        let told = (if BITS <= PLANES {
            l.wholes(0)
        } else {
            total(l, told[0])
        }) + rounded(total(l, told[1]));
        // The sum tells the rest: as many whole windings as are nearest to it, if the
        // rows can't be so far off that the next nearest number is the one.
        let left = l.wholes(sum) - told;
        let left = if whole { left } else { low(left) };
        let mut least = rounded(left);
        let beside = (left - least.up::<10>()).array()[0].abs();
        let exact = || {
            let exact = l.apart(
                #[inline(always)]
                || self.least(l, mixed, sum),
            );
            rounded(l.wholes(if whole { exact } else { exact as i16 as i32 }))
        };
        if off >= 32 * (ONE - beside) {
            least = exact();
        }
        // 16 bits tell the windings of 64.
        debug_assert_eq!((least - exact()).array()[0] % 64, 0);
        let told = told + least.up::<10>();
        let (mut sum, mut many) = (l.wholes(sum), false);
        if BITS > PLANES {
            // The steps tell of windings that 16 bits don't.
            sum = told + low(sum - told);
            let zero = l.wholes(0);
            let net = rows
                .iter()
                .fold(zero, |most, rows| most.max(rows.net).max(zero - rows.net));
            let net = l.wholes(net.array().into_iter().fold(0, i32::max));
            many = cells::many(net, sum, EVEN_ODD).signs() != 0;
        }
        let mut empty = 0;
        for (rows, share) in rows.iter().zip(shares) {
            let cells = rows.empty(least, EVEN_ODD).array();
            for (cells, share) in cells.into_iter().zip(share.array()) {
                empty += cells.count_ones() as i32 * share;
            }
        }
        let empty = cells::share(l.wholes(empty));
        // Of many touches the sum is off by as many times what it is by one.
        let light = if count > FEW as u16 {
            l.wholes(ONE) - empty
        } else {
            cells::light(sum, told, least, empty, EVEN_ODD)
        };
        (light.array()[0], many)
    }
}

/// The number of 32 bits that has its lowest 16 and is nearest to 0. O(1).
#[inline(always)]
fn low<N: Number>(v: N) -> N {
    v.up::<16>().down::<16>()
}

/// The sum of its lanes in each. O(1).
#[inline(always)]
fn total<L: Lanes>(l: L, v: L::I) -> L::I {
    l.wholes(v.array().into_iter().fold(0, i32::wrapping_add))
}

/// Halfway from each row to the next.
const HALVES: [[i32; LANES]; BLOCKS] = {
    let mut halves = [[0; LANES]; BLOCKS];
    let mut row = 0;
    while row < ROWS {
        halves[row / LANES][row % LANES] = half(row);
        row += 1;
    }
    halves
};

/// Each row's share of the pixel, in 1/1.024: it reaches up and down to where a
/// step ends between its height and the next one's, or else halfway there. Of the
/// `ends`, each is the first past the row before it, or `ONE`. O(1).
#[inline(always)]
fn shares<L: Lanes>(l: L, ends: &[i32; ROWS + 1]) -> [L::I; BLOCKS] {
    let one = l.wholes(ONE);
    // Where each row ends, after where the first one begins.
    let mut sides = [0; ROWS + 1];
    let blocks = ends[1..].as_chunks().0.iter().zip(&HALVES);
    for ((ends, halves), sides) in blocks.zip(sides[1..].as_chunks_mut().0) {
        let ends = l.load_wholes(ends);
        *sides = l.load_wholes(halves).or(ends, one.above(ends)).array();
    }
    sides[ROWS] = ONE;
    let [from, to] = [&sides[..ROWS], &sides[1..]].map(|sides| sides.as_chunks().0);
    make(|block| l.load_wholes(&to[block]) - l.load_wholes(&from[block]))
}

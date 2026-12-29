//! Pixels that hold both nothing and more than one winding, which no sum
//! tells: each is settled by itself, from the steps that touch it.

use super::ONE;
use super::cells::{
    self, DEEP, FEW, Heights, One, PLANES, ROWS, Rows, SURE, half, height as cell_height, rounded,
    row_move, shade,
};
use super::lanes::{Ints, Lanes, make, map};
use super::step::{Number, Packed};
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

/// What a pixel to settle is touched with: a line, as twice its place in
/// `lines` and one more, or a step, as 64 times the place of its eight in `kept`, 8
/// times its lane, and twice how many pixels that one is after the step's first; and
/// the place of the pixel's touch before it.
#[derive(Clone, Copy, Debug)]
struct Touch([u32; 2]);

impl Touch {
    #[inline(always)]
    fn new(of: u32, before: u32) -> Self {
        Touch([of, before])
    }

    /// What it is, and the one before it.
    #[inline(always)]
    fn get(self) -> [u32; 2] {
        self.0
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
        debug_assert!(width * height <= PIXELS);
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
        let width = self.width as u16;
        let seen = &self.seen;
        let mixed = &mut self.mixed;
        let touches = &mut self.touches;
        let full = &mut self.full;
        room_for(touches, mixed.len() * 4);
        let mut add = |pixel: u16, of: u32| {
            let entry = seen[usize::from(pixel)];
            if entry < SETTLED {
                return;
            }
            // One with that bit may be a pixel's parts, too.
            let Some(m) = mixed
                .get_mut(usize::from(entry & !SETTLED))
                .filter(|m| m.pixel == pixel)
            else {
                return;
            };
            let count = touches.len() as u32;
            *full |= count == NONE;
            if count < NONE {
                m.count = m.count.saturating_add(1);
                let before = std::mem::replace(&mut m.last, count);
                room_for(touches, 1);
                touches.push(Touch::new(of, before));
            }
        };
        for (i, kept) in self.kept.iter().enumerate() {
            let next = if kept.flat { width } else { 1 };
            let base = i << 6;
            for n in 0..3 {
                let mut mask = kept.touched[n];
                if mask == 0 {
                    continue;
                }
                let step = n as u16 * next;
                let n_bits = n << 1;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let pixel = kept.places[lane].wrapping_add(step);
                    add(pixel, (base | lane << 3 | n_bits) as u32);
                }
            }
        }
        let stride = self.width as usize;
        for (i, line) in self.lines.iter().enumerate() {
            let step = if line.level { 1 } else { stride };
            let count = ((line.to + ONE - 1) >> 10) as usize;
            let of = (i << 1 | 1) as u32;
            let mut pixel = line.place as usize;
            for _ in 0..count {
                add(pixel as u16, of);
                pixel += step;
            }
        }
        if *full {
            mixed.clear();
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
            let shift = n as i32 * ONE;
            let a = (line.from - shift).clamp(0, ONE);
            let b = (line.to - shift).clamp(0, ONE);
            let (from, to) = if line.level {
                ([a, line.across], [b, line.across])
            } else {
                ([line.across, a], [line.across, b])
            };
            return ([from, to, to], line.turned, 0);
        }
        let kept = &self.kept[of >> 6];
        let (lane, n) = (of >> 3 & 7, (of >> 1 & 3) as i32);
        let step = Packed {
            across: kept.steps.across[lane],
            along: kept.steps.along[lane],
        };
        let ([[al0, ac0], [al1, ac1], [al2, ac2]], bulge) = step.points();
        let shift = n * ONE;
        let (ac0, ac1, ac2) = (ac0 - shift, ac1 - shift, ac2 - shift);
        let moved = if kept.flat {
            [[al0, ac0], [al1, ac1], [al2, ac2]]
        } else {
            [[ac0, al0], [ac1, al1], [ac2, al2]]
        };
        (moved, kept.turned >> lane & 1 != 0, bulge)
    }

    /// What that adds to the pixel's sum. O(1).
    fn own(&self, of: u32, pixel: u32) -> i32 {
        let ([from, .., to], turned, _) = self.points(of, pixel);
        let of = of as usize;
        let own = if of & 1 != 0 {
            let level = self.lines[of / 2].level;
            let share = if level { 0 } else { ONE - from[0] };
            (share * (to[1] - from[1]) + ONE / 2) >> 10
        } else {
            let kept = &self.kept[of >> 6];
            let lane = of >> 3 & 7;
            let step = Packed {
                across: One(kept.steps.across[lane]),
                along: One(kept.steps.along[lane]),
            }
            .step();
            let own = if kept.flat {
                map(step.flat_rows(), |[begun, _]| begun.0)
            } else {
                let [first, second, third] = step.steep();
                [first.0, (first + second).0, (first + second + third).0]
            };
            own[of >> 1 & 3]
        };
        if turned { -own } else { own }
    }

    /// The windings on the left side of a pixel with such a `sum`, in 1/1.024: what its
    /// touches don't add to that, once what comes in from there or goes there is taken
    /// off. O(t) for its t touches.
    #[cold]
    fn least(&self, mixed: &Mixed, sum: i32) -> i32 {
        let (mut least, mut last) = (sum, mixed.last);
        while let Some(touch) = self.touches.get(last as usize) {
            let of;
            [of, last] = touch.get();
            let ([from, .., to], turned, _) = self.points(of, mixed.pixel.into());
            least = least.wrapping_sub(self.own(of, mixed.pixel.into()));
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
    #[inline(always)]
    fn places(&self, view: [i32; 4]) -> impl Fn(u16) -> usize + Copy + use<> {
        let width = (view[2] - view[0]) as usize;
        let left = (self.view[0] - view[0]) as usize;
        let top = (self.view[1] - view[1]) as usize;
        let own = self.width as usize;
        let base = top * width + left;
        let stride_diff = width - own;
        // Ceiling of 2³² / own; exact quotient for all u16 dividends and own <= 65536.
        let recip = ((1u64 << 32) + own as u64 - 1) / own.max(1) as u64;
        let same = base == 0 && stride_diff == 0;
        move |pixel: u16| {
            let p = usize::from(pixel);
            if same {
                return p;
            }
            let row = ((p as u64 * recip) >> 32) as usize;
            base + p + row * stride_diff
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
        if self.mixed.is_empty() {
            return true;
        }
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
        if self.mixed.is_empty() {
            return;
        }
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
        let mut rows = [Rows::<L::I, BITS>::none(l.wholes(0)); BLOCKS];
        let mut ends = [ONE; ROWS + 1];
        let mut has_end = false;
        let row_at = |y: i32| (y.clamp(0, ONE) + (ONE / ROWS as i32) / 2 - 1) >> 6;
        while let Some(touch) = self.touches.get(last as usize) {
            let of;
            [of, last] = touch.get();
            let (points, turned, bulge) = self.points(of, pixel.into());
            let wide = (points[2][0] - points[0][0]).abs();
            off += 2 * wide + 5 * bulge + 3 * 32;
            let first = [
                row_at(points[0][1]),
                row_at(points[1][1]),
                row_at(points[2][1]),
            ];
            for (i, comes) in [(0, true), (2, false)] {
                let [x, y] = points[i];
                // One that ends beside the pixel does nothing at that height.
                if (0..=ONE).contains(&x) && (0..ONE).contains(&y) {
                    let slot = first[i] as usize;
                    if slot > 0 {
                        let end = &mut ends[slot];
                        if y < *end {
                            *end = y;
                            has_end = true;
                        }
                    }
                }
                if x <= 0 && first[i] > 0 {
                    let yv = l.wholes(y);
                    let less = l.wholes(-i32::from(comes == turned));
                    let at0 = Heights::new(
                        l.load_wholes(&HEIGHT_BLOCKS[0]),
                        l.load_wholes(&MOVE_BLOCKS[0]),
                    );
                    rows[0].beside(&at0, yv, less);
                    if first[i] > LANES as i32 {
                        let at1 = Heights::new(
                            l.load_wholes(&HEIGHT_BLOCKS[1]),
                            l.load_wholes(&MOVE_BLOCKS[1]),
                        );
                        rows[1].beside(&at1, yv, less);
                    }
                }
            }
            for i in 0..2 {
                let (f0, f1) = (first[i], first[i + 1]);
                if f0 == f1 {
                    continue;
                }
                let [[x, y], [end, to]] = [points[i], points[i + 1]];
                let slope = l.wholes(((end - x) << 12) / (to - y));
                let less = l.wholes(-i32::from((y > to) != turned));
                let (xv, yv, tov) = (l.wholes(x), l.wholes(y), l.wholes(to));
                let (lo, hi) = (f0.min(f1), f0.max(f1));
                if lo < LANES as i32 {
                    let at0 = Heights::new(
                        l.load_wholes(&HEIGHT_BLOCKS[0]),
                        l.load_wholes(&MOVE_BLOCKS[0]),
                    );
                    let passed = at0.passed(yv, tov);
                    rows[0].pass(&at0, passed, [xv, yv], slope, less);
                }
                if hi > LANES as i32 {
                    let at1 = Heights::new(
                        l.load_wholes(&HEIGHT_BLOCKS[1]),
                        l.load_wholes(&MOVE_BLOCKS[1]),
                    );
                    let passed = at1.passed(yv, tov);
                    rows[1].pass(&at1, passed, [xv, yv], slope, less);
                }
            }
        }
        let uniform = !has_end && BITS <= PLANES;
        let mut custom_shares = [l.wholes(ONE / ROWS as i32); BLOCKS];
        let told = if uniform {
            let right = rows[0].right + rows[1].right + (rows[0].left + rows[1].left).up::<10>();
            rounded(One(sum_lanes(right).wrapping_shl(6))).0
        } else {
            if has_end {
                custom_shares = shares(l, &ends);
            }
            let mut told = [l.wholes(0); 2];
            for i in 0..BLOCKS {
                let more = rows[i].known(custom_shares[i]);
                told[0] = told[0] + more[0];
                told[1] = told[1] + more[1];
            }
            (if BITS <= PLANES {
                0
            } else {
                sum_lanes(told[0])
            })
            .wrapping_add(rounded(One(sum_lanes(told[1]))).0)
        };
        // The sum tells the rest: as many whole windings as are nearest to it, if the
        // rows can't be so far off that the next nearest number is the one.
        let left = sum.wrapping_sub(told);
        let left = if whole { left } else { low(One(left)).0 };
        let mut least = rounded(One(left)).0;
        let beside = (left - (least << 10)).abs();
        let exact = || {
            let exact = self.least(mixed, sum);
            rounded(One(if whole { exact } else { exact as i16 as i32 })).0
        };
        if off >= 32 * (ONE - beside) {
            least = exact();
        }
        // 16 bits tell the windings of 64.
        debug_assert_eq!((least - exact()) % 64, 0);
        let told = told.wrapping_add(least << 10);
        let (mut sum, mut many) = (sum, false);
        if BITS > PLANES {
            // The steps tell of windings that 16 bits don't.
            sum = told.wrapping_add(low(One(sum.wrapping_sub(told))).0);
            let zero = l.wholes(0);
            let mut net = zero;
            for r in &rows {
                net = net.max(r.net).max(zero - r.net);
            }
            let net = net.array().into_iter().fold(0, i32::max);
            many = cells::many(One(net), One(sum), EVEN_ODD).0 != 0;
        }
        let least_v = l.wholes(least);
        let empty = if !has_end {
            let mut ones = 0u32;
            for r in &rows {
                for cells in r.empty(least_v, EVEN_ODD).array() {
                    ones += cells.count_ones();
                }
            }
            (ones as i32) << 6
        } else {
            let mut empty = 0;
            for (r, share) in rows.iter().zip(custom_shares) {
                let cells = r.empty(least_v, EVEN_ODD).array();
                for (cells, share) in cells.into_iter().zip(share.array()) {
                    empty += cells.count_ones() as i32 * share;
                }
            }
            empty
        };
        let empty = cells::share(One(empty)).0;
        // Of many touches the sum is off by as many times what it is by one.
        let light = if count > FEW as u16 {
            ONE - empty
        } else {
            cells::light(One(sum), One(told), One(least), One(empty), EVEN_ODD).0
        };
        (light, many)
    }
}

/// The number of 32 bits that has its lowest 16 and is nearest to 0. O(1).
#[inline(always)]
fn low<N: Number>(v: N) -> N {
    v.up::<16>().down::<16>()
}

/// The wrapping sum of its lanes. O(1).
#[inline(always)]
fn sum_lanes<I: Ints>(v: I) -> i32 {
    v.array().into_iter().fold(0, i32::wrapping_add)
}

/// Row heights and rounding moves for each block of [`LANES`] rows.
const HEIGHT_BLOCKS: [[i32; LANES]; BLOCKS] = {
    let mut out = [[0; LANES]; BLOCKS];
    let mut b = 0;
    while b < BLOCKS {
        let mut i = 0;
        while i < LANES {
            out[b][i] = cell_height(b * LANES + i);
            i += 1;
        }
        b += 1;
    }
    out
};

const MOVE_BLOCKS: [[i32; LANES]; BLOCKS] = {
    let mut out = [[0; LANES]; BLOCKS];
    let mut b = 0;
    while b < BLOCKS {
        let mut i = 0;
        while i < LANES {
            out[b][i] = row_move(b * LANES + i);
            i += 1;
        }
        b += 1;
    }
    out
};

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
    let from = sides[..ROWS].as_chunks().0;
    let to = sides[1..].as_chunks().0;
    make(|block| l.load_wholes(&to[block]) - l.load_wholes(&from[block]))
}

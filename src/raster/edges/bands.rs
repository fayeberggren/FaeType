//! Which pieces lie in which band of a shape's rows, where it is drawn in more than
//! one: an eight of them is placed once in each band in which one begins, and what
//! goes on from there is kept as it was placed.

use super::form::Notes;
use super::lanes::{Ints, Lanes};
use super::pieces::{Place, Placed};
use super::step::Number;
use super::trace::{empty_for, room_for};

/// The end of a list.
const NONE: u32 = u32::MAX;

/// How many pieces are kept, once placed, that begin in a band below. Of more an
/// eight is placed again.
const MOST: usize = 24;

/// Eight numbers from 0 on.
pub const LANES: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// The bands of a shape's rows, from the first down.
#[derive(Debug, Default)]
pub struct Bands {
    /// The first eight of the list of each band, or [`NONE`]: of those of whose
    /// pieces the next one begins there. None at all if there is one band.
    lists: Vec<u32>,
    /// For each eight the next one of its list.
    nexts: Vec<u32>,
    /// The pieces that go on from one band to the next, or only begin below it, in
    /// eights: the numbers of each, that of its part, its notes, and between which
    /// heights it lies.
    opens: Vec<[[i32; 8]; 12]>,
    open: usize,
    /// The rows of all, from one up to another, how many are a band's, and whether
    /// that is all of the shape.
    rows: [i32; 2],
    size: i32,
    whole: bool,
    /// The band that is drawn, its next eight, and how many of the pieces that the
    /// one above left open were drawn, of how many.
    band: i32,
    next: u32,
    drawn: usize,
    left: usize,
}

impl Bands {
    /// Configures a single whole-view band covering `rows` without allocating
    /// band lists. O(1).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub fn single(&mut self, rows: [i32; 2]) {
        self.nexts.clear();
        self.lists.clear();
        (self.rows, self.size, self.open, self.whole) = (rows, rows[1] - rows[0], 0, true);
    }

    /// Lists the pieces of `place` in the bands of so many as `size` rows, from one
    /// up to another; `whole` if that is all that they pass. O(b + e) for b bands and
    /// e eights.
    #[inline(always)]
    pub fn list<L: Lanes>(&mut self, place: &Place<L>, rows: [i32; 2], size: usize, whole: bool) {
        let [top, bottom] = rows;
        let height = (bottom - top) as usize;
        self.nexts.clear();
        self.lists.clear();
        (self.rows, self.size, self.open) = (rows, size.min(height) as i32, 0);
        self.whole = whole && height <= size;
        if height <= size {
            return;
        }
        empty_for(&mut self.nexts, place.len());
        empty_for(&mut self.lists, height.div_ceil(size));
        self.lists.resize(height.div_ceil(size), NONE);
        self.nexts.resize(place.len(), NONE);
        for at in 0..place.len() {
            let [first, end] = place.rows(at);
            if first.max(top) < end.min(bottom) {
                self.put(at as u32, first.max(top));
            }
        }
    }

    /// Lists an eight in the band of a row. O(1).
    #[cold]
    fn put(&mut self, at: u32, row: i32) {
        let first = &mut self.lists[((row - self.rows[0]) / self.size) as usize];
        self.nexts[at as usize] = std::mem::replace(first, at);
    }

    /// Goes on to the `band`th band. O(1).
    pub fn begin(&mut self, band: usize) {
        self.next = self.lists.get(band).copied().unwrap_or(0);
        self.band = band as i32;
        (self.drawn, self.left, self.open) = (0, self.open, 0);
    }

    /// The next eight pieces of `place` in the band, each of which is given once.
    /// O(1) for each time that one of its eight begins in the band or was left open.
    #[inline(always)]
    pub fn eight<L: Lanes>(&mut self, l: L, place: &Place<L>) -> Option<Placed<L>> {
        if self.whole {
            while (self.next as usize) < place.len() {
                let at = self.next;
                self.next = at + 1;
                if let Some(placed) = place.eight(at as usize, false) {
                    return Some(placed);
                }
            }
            return None;
        }
        self.eight_banded(l, place)
    }

    /// Multi-band path of [`Bands::eight`] when a shape spans more than one band.
    /// O(1) per eight visited.
    #[inline(always)]
    fn eight_banded<L: Lanes>(&mut self, l: L, place: &Place<L>) -> Option<Placed<L>> {
        let top = self.rows[0] + self.band * self.size;
        let bottom = top.saturating_add(self.size).min(self.rows[1]);
        if self.drawn < self.left {
            let at = self.drawn;
            let mut placed = self.opened(l, at);
            self.drawn += 8;
            let below = placed.within(l, [bottom, i32::MAX >> 10]);
            if below == placed.some && self.open == at {
                self.open = self.left.min(at + 8);
            } else {
                self.keep(l, &placed, below);
            }
            placed.some = placed.within(l, [top, bottom]);
            return Some(placed);
        }
        while (self.next as usize) < place.len() {
            let at = self.next;
            self.next = self.nexts.get(at as usize).copied().unwrap_or(at + 1);
            let Some(mut placed) = place.eight(at as usize, true) else {
                continue;
            };
            // Those that began above were drawn before, unless nothing was.
            let [low, _] = placed.heights;
            let border = l.wholes(top * super::ONE);
            let end = l.wholes(bottom * super::ONE);
            let before = if self.band > 0 {
                border.above(low).signs() as u8
            } else {
                0
            };
            let later = placed.some & !end.above(low).signs() as u8;
            let mut below = placed.within(l, [bottom, i32::MAX >> 10]) & !before;
            if later != 0 && self.open + below.count_ones() as usize > MOST {
                below &= !later;
                let low = low.or(l.wholes(i32::MAX), l.lanes(!later)).array();
                let row = low.into_iter().fold(i32::MAX, i32::min) >> 10;
                if row < self.rows[1] {
                    self.put(at, row);
                }
            }
            self.keep(l, &placed, below);
            placed.some = placed.within(l, [top, bottom]) & !before;
            return Some(placed);
        }
        None
    }

    /// The eight from the `at`th on of those that the band above left open. O(1).
    #[inline(always)]
    fn opened<L: Lanes>(&self, l: L, at: usize) -> Placed<L> {
        let columns = &self.opens[at / 8];
        let load = |k: usize| l.load_wholes(&columns[k]);
        Placed {
            p: [
                load(0),
                load(1),
                load(2),
                load(3),
                load(4),
                load(5),
                load(6),
                load(7),
            ],
            part: load(8),
            notes: Notes(load(9)),
            some: (255 >> (8 - (self.left - at).min(8))) as u8,
            heights: [load(10), load(11)],
        }
    }

    /// Keeps those of eight pieces that `some` has a bit for. O(1).
    #[inline(always)]
    fn keep<L: Lanes>(&mut self, l: L, placed: &Placed<L>, some: u8) {
        if some == 0 {
            return;
        }
        let (at, lane, n) = (self.open / 8, self.open % 8, some.count_ones() as usize);
        self.open += n;
        while self.opens.len() < self.open.div_ceil(8) {
            room_for(&mut self.opens, 1);
            self.opens.push([[0; 8]; 12]);
        }
        // The first go behind those there, and what the eight lacks room for is
        // the next one's first.
        let (lanes, lane) = (l.load_wholes(&LANES), l.wholes(lane as i32));
        let to = l.perm(l.first(some.into()).pick((lanes - lane) & l.wholes(7)));
        let there = lane.above(lanes);
        let Placed {
            p,
            part,
            notes,
            heights: [low, high],
            ..
        } = placed;
        let [a, b, c, d, e, f, g, h] = p;
        let columns = [a, b, c, d, e, f, g, h, part, &notes.0, low, high];
        if let [own, next @ ..] = &mut self.opens[at..self.open.div_ceil(8)] {
            for (k, v) in columns.into_iter().enumerate() {
                let v = l.pick_i(*v, to);
                own[k] = v.or(l.load_wholes(&own[k]), there).array();
                if let Some(next) = next.first_mut() {
                    next[k] = v.array();
                }
            }
        }
    }
}

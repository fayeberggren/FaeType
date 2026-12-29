//! A line with its clusters, for what needs more than its glyphs: letter spacing,
//! justification, clicks and carets.
//!
//! All of them are about two clusters that stand side by side, whatever runs they are of: how much
//! letter spacing goes between them, whether justification may widen the place, where a caret
//! stands. So they are said once, over the clusters from left to right.

use std::cmp::Ordering;

use super::draw::{Drawn, Part};
use super::marks::{Kind, Lay, units};
use super::shaped::{
    BOX, Kind as Class, Widens, by_carets, classify, equally, is_hidden, widens_loosely,
};
use super::spacing;
use super::walk::{Break, Machine, Road, UNIT, Unmarked};
use crate::shape::is_default_ignorable;
use crate::unicode::props::{self, JoiningType, Place, Script};
use crate::unicode::segment::{self, GRAPHEMES};

/// A grapheme cluster on its line.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    /// Its first byte, counted from the line's, and the first one behind it.
    pub at: u32,
    pub end: u32,
    /// Its left edge, counted as [`Drawn::x`] is, and its width.
    pub x: i64,
    pub width: i64,
    pub back: bool,
    pub class: Class,
    widens: Widens,
    /// Half the letter spacing of its style, and what its first and its last letter do with it: 1
    /// if they stand apart, and else what they keep together with ([`side_of`]).
    half: i64,
    sides: [u8; 2],
    /// Whether it is a part of a ligature but the first.
    pub(super) inner: bool,
    /// Its glyphs, and the part of the line that it is of.
    pub(super) glyphs: [u32; 2],
    pub(super) part: u16,
    /// How far behind its left edge what it draws begins.
    pub(super) lead: i64,
}

/// Compact hit-testing and caret cluster entry (24 bytes).
#[derive(Clone, Copy, Debug)]
struct HitCell {
    x: i64,
    width: i64,
    at: u32,
    /// Bits 0..31: `end`; bit 31: `back` (RTL).
    end_back: u32,
}

impl HitCell {
    #[inline(always)]
    fn end(self) -> u32 {
        self.end_back & 0x7FFF_FFFF
    }

    #[inline(always)]
    fn back(self) -> bool {
        self.end_back & 0x8000_0000 != 0
    }
}

/// Minimal per-line cluster geometry cached lazily for fast [`super::ParagraphLayout::hit_test`] and
/// [`super::ParagraphLayout::caret`] queries.
pub(super) struct HitRow {
    cells: Box<[HitCell]>,
    bytes: u32,
    until: u32,
    indent: i64,
    width: i64,
    back: bool,
    /// 0 = mixed/unsorted, 1 = strictly ascending `at`, 2 = strictly descending `at` (pure RTL).
    order: u8,
}

impl HitRow {
    /// Extracts compact hit/caret geometry from `row`. O(clusters).
    pub(super) fn from_row(row: &Row) -> HitRow {
        let cells: Box<[HitCell]> = row
            .cells
            .iter()
            .map(|c| HitCell {
                x: c.x,
                width: c.width,
                at: c.at,
                end_back: c.end | (u32::from(c.back) << 31),
            })
            .collect();
        let order = if row.sorted {
            1
        } else if cells.windows(2).all(|w| w[0].at > w[1].at) {
            2
        } else {
            0
        };
        HitRow {
            cells,
            bytes: row.bytes,
            until: row.until,
            indent: row.indent,
            width: row.width,
            back: row.back,
            order,
        }
    }

    /// Direct [`HitRow`] construction for plain single-part printable-ASCII LTR lines without
    /// ligatures, bypassing [`Row`] allocation. Returns `None` if any cluster spans >1 byte.
    /// O(glyphs).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_ascii_fast(
        glyphs: &[Drawn],
        parts: &[Part],
        road: &Road,
        bytes: u32,
        until: u32,
        indent: i64,
        width: i64,
    ) -> Option<HitRow> {
        if parts.len() != 1 || parts[0].kind != Kind::Text || parts[0].back || parts[0].level != 0 {
            return None;
        }
        let scale = road.lays[usize::from(parts[0].lay)].scale;
        let extra = usize::from(until < bytes);
        let mut cells = Vec::with_capacity(until as usize + extra);
        let mut i = 0;
        let mut expected: u32 = 0;
        let mut pen = indent;
        while i < glyphs.len() {
            let c = glyphs[i].cluster;
            if c != expected {
                return None;
            }
            let mut adv = i64::from(glyphs[i].advance);
            i += 1;
            while i < glyphs.len() && glyphs[i].cluster == c {
                adv += i64::from(glyphs[i].advance);
                i += 1;
            }
            let w = adv * scale;
            cells.push(HitCell {
                x: pen,
                width: w,
                at: c,
                end_back: c + 1,
            });
            pen += w;
            expected = c + 1;
        }
        if expected != until {
            return None;
        }
        if until < bytes {
            cells.push(HitCell {
                x: width,
                width: 0,
                at: until,
                end_back: bytes,
            });
        }
        Some(HitRow {
            cells: cells.into_boxed_slice(),
            bytes,
            until,
            indent,
            width,
            back: false,
            order: 1,
        })
    }

    /// Nearest cluster boundary to `x` in line-relative byte offset. O(log clusters).
    #[inline]
    pub(super) fn hit(&self, x: i64) -> u32 {
        let at = self.cells.partition_point(|cell| cell.x + cell.width <= x);
        let Some(&cell) = self.cells.get(at).or(self.cells.last()) else {
            return 0;
        };
        let right = (cell.x + cell.width - x).abs() < (x - cell.x).abs();
        let at = if right == cell.back() {
            cell.at
        } else {
            cell.end()
        };
        at.min(self.until)
    }

    /// Last cluster in text order starting at or before `at`. O(log clusters) for pure LTR or RTL,
    /// O(clusters) for mixed bidi lines.
    #[inline]
    fn holding(&self, at: u32) -> Option<HitCell> {
        match self.order {
            1 => self.cells[..self.cells.partition_point(|cell| cell.at <= at)]
                .last()
                .copied(),
            2 => {
                // Descending `at`: first element with `cell.at <= at` has the largest `at <= target`.
                let idx = self.cells.partition_point(|cell| cell.at > at);
                self.cells.get(idx).copied()
            }
            _ => self
                .cells
                .iter()
                .filter(|cell| cell.at <= at)
                .max_by_key(|cell| cell.at)
                .copied(),
        }
    }

    /// Primary and optional secondary caret for line-relative byte offset `at`. As [`HitRow::holding`].
    #[inline]
    pub(super) fn caret(&self, at: u32) -> ((i64, bool), Option<(i64, bool)>) {
        let at = at.min(self.until);
        let at = self
            .holding(at)
            .filter(|_| at < self.bytes)
            .map_or(at, |cell| cell.at);
        let (left, right) = if self.back {
            (-self.width, -self.indent)
        } else {
            (self.indent, self.width)
        };
        let (start, end) = if self.back {
            (right, left)
        } else {
            (left, right)
        };
        let edge = |cell: HitCell, behind: bool| {
            cell.x + if behind != cell.back() { cell.width } else { 0 }
        };
        let before = at
            .checked_sub(1)
            .and_then(|p| self.holding(p))
            .map_or((start, self.back), |c| (edge(c, true), c.back()));
        let after = self
            .holding(at)
            .filter(|_| at < self.bytes)
            .map_or((end, self.back), |c| (edge(c, false), c.back()));
        let (first, other) = if before.1 == self.back || after.1 != self.back {
            (before, after)
        } else {
            (after, before)
        };
        (first, (first.0 != other.0).then_some(other))
    }
}

/// A line with all that is known of it.
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub glyphs: Vec<Drawn>,
    /// From left to right.
    pub cells: Vec<Cell>,
    pub(super) parts: Vec<Part>,
    /// Where the line and its paragraph begin, and how long the line is.
    pub start: u32,
    pub bytes: u32,
    /// Where the separators that end it begin.
    pub until: u32,
    pub back: bool,
    /// Whether its clusters stand in the order of the text.
    sorted: bool,
    /// How far in it begins, where it ends from there, and what of it hangs at its end.
    pub indent: i64,
    pub width: i64,
    pub hang: i64,
}

impl Machine {
    /// The line with its clusters, as wide as `fill` if it is to be justified. O(bytes).
    pub(super) fn row(
        &mut self,
        road: &Road,
        line: &Break,
        fill: Option<i64>,
    ) -> Result<Row, Unmarked> {
        let mut row = Row {
            start: line.start,
            ..Row::default()
        };
        let mut set = self.steady(|machine| {
            row.glyphs.clear();
            machine.put(road, line, false, &mut row.glyphs)
        })?;
        let base = road.base(line.start as usize);
        row.bytes = (line.end - line.start).max(set.until);
        (row.back, row.indent, row.width, row.until) =
            (base % 2 == 1, set.indent, set.width, set.until);
        if set.until < row.bytes {
            // The separators are a cluster of their own.
            let end = row.glyphs.len();
            set.parts.push(Part {
                first: end,
                end,
                at: set.until,
                until: row.bytes,
                x: set.width,
                width: 0,
                level: base,
                back: row.back,
                lay: 0,
                script: Script::Common,
                kind: Kind::Text,
            });
        }
        set.order(road, base, &mut row.glyphs);
        let spaced = road.is_spaced(line.start as usize);
        for (nr, part) in set.parts.iter().enumerate() {
            if set.cut && part.until == set.until {
                let half = road.lays[usize::from(part.lay)].half;
                row.cells.push(Cell::of_ellipsis(part, nr as u16, half));
                continue;
            }
            row.cells_of(road, part, nr as u16, base, spaced);
        }
        row.sorted =
            set.parts.iter().all(|part| !part.back) && set.parts.is_sorted_by_key(|part| part.at);
        row.parts = set.parts;
        row.spread(road, fill, spaced);
        Ok(row)
    }
}

impl Row {
    /// Puts the clusters of `part` behind the others, from left to right. O(its bytes).
    fn cells_of(&mut self, road: &Road, part: &Part, nr: u16, base: u8, spaced: bool) {
        let first = self.cells.len();
        let at_level = part.level == base;
        let text = &road.text[self.start as usize..][..self.bytes as usize];
        let until = part.until as usize;
        let glyphs = &self.glyphs[part.first..part.end];
        // Where its grapheme clusters begin, and its end.
        let mut state = GRAPHEMES.start;
        let starts = text[part.at as usize..until]
            .char_indices()
            .filter_map(|(at, character)| {
                state = GRAPHEMES.step(state, Some(Place::of(character).class()));
                (at == 0 || state.answers() & segment::BREAK != 0).then_some(part.at as usize + at)
            });
        let bounds: Vec<usize> = starts.chain([until]).collect();
        let mut nr_of = 0;
        let mut first_of = 0;
        let mut moved = Vec::new();
        // Where the clusters of its glyphs begin, in the order of the text, and how far they reach.
        let mut reach = 0;
        while bounds[first_of] < until {
            let glyph = part.first + nr_of;
            let mut last_of = first_of;
            let mut end = part.width;
            if glyphs
                .get(nr_of)
                .is_some_and(|g| g.cluster as usize >= bounds[first_of + 1])
            {
                last_of = first_of + 1;
                end = reach;
            } else {
                nr_of += 1;
                while let Some(next) = glyphs.get(nr_of) {
                    while bounds[last_of] < next.cluster as usize {
                        last_of += 1;
                    }
                    // One that begins within a grapheme cluster is of the one before it.
                    if last_of > first_of && bounds[last_of] == next.cluster as usize {
                        // From right to left it begins where the one before it ends.
                        end = if part.back {
                            -glyphs[nr_of - 1].left(road)
                        } else {
                            next.left(road)
                        } - part.x;
                        break;
                    }
                    nr_of += 1;
                }
                if nr_of >= glyphs.len() {
                    (nr_of, last_of) = (glyphs.len(), bounds.len() - 1);
                }
            }
            let (from, to) = (bounds[first_of], bounds[last_of]);
            let bounds = &bounds[first_of..=last_of];
            let its = glyph..part.first + nr_of;
            // How far its parts reach, if it is a ligature.
            let ends = match bounds.len() {
                2 => Vec::new(),
                _ => {
                    let left = if part.back {
                        -part.x - end
                    } else {
                        part.x + reach
                    };
                    let parts: Vec<&str> =
                        bounds.windows(2).map(|its| &text[its[0]..its[1]]).collect();
                    parted(
                        &road.lays[usize::from(part.lay)],
                        &self.glyphs[its.clone()],
                        left,
                        end - reach,
                        part.back,
                        &parts,
                    )
                }
            };
            cell(
                &mut self.cells,
                text,
                bounds,
                [its.start as u32, its.end as u32],
                reach..end,
                &ends,
                part,
                nr,
                at_level,
                spaced,
            );
            let half = road.lays[usize::from(part.lay)].half;
            if half != 0 {
                let own = self
                    .cells
                    .iter_mut()
                    .rev()
                    .take_while(|cell| cell.part == nr && cell.at as usize >= from);
                own.for_each(|cell| cell.half = half);
                // The last glyph of such a vowel is a letter of its own.
                if text[from..to].ends_with(['\u{e33}', '\u{eb3}'])
                    && nr_of > glyph + 1 - part.first
                {
                    moved.push(part.first + nr_of - 1);
                    self.cells.last_mut().expect("one").width += 2 * half;
                }
            }
            (first_of, reach) = (last_of, end);
        }
        for glyph in moved {
            self.glyphs[glyph].x += 2 * road.lays[usize::from(part.lay)].half;
        }
        if part.back {
            self.cells[first..].reverse();
        }
    }

    /// Puts all in its place from left to right, with letter spacing, and with what `fill` leaves.
    /// Each cluster has half of its style's spacing on a side where it stands apart, and the space of
    /// an opening for justification is of the cluster that ends there.
    /// O(clusters + glyphs).
    fn spread(&mut self, road: &Road, fill: Option<i64>, spaced: bool) {
        // Where the content of the line ends, and the last tab in it.
        let last = self
            .cells
            .iter()
            .filter(|cell| !cell.class.hangs())
            .map(|cell| cell.at)
            .max();
        let hangs = |cell: &Cell| last.is_none_or(|last| cell.at > last);
        let tabs = self
            .cells
            .iter()
            .filter(|cell| cell.class == Class::Tab && !hangs(cell));
        let from = tabs.map(|tab| tab.at + 1).max().unwrap_or(0);
        // What each has on its left and on its right.
        let mut more = vec![[0i64; 2]; self.cells.len()];
        let shows = |cell: &Cell| !matches!(cell.class, Class::Hidden | Class::Break);
        self.pairs(
            |cell| spaced && shows(cell),
            |at, [left, right]| {
                if let Some(side) = [left, right]
                    .iter()
                    .position(|cell| cell.class == Class::Ellipsis)
                {
                    // All the space before it is its own.
                    more[at[side]][1 - side] = 2 * [left, right][side].half;
                } else if left.is_apart(right) {
                    let hung = [left, right].map(hangs);
                    for (side, cell) in [left, right].into_iter().enumerate() {
                        // The content ends with its last cluster.
                        if hung[side] || !hung[1 - side] {
                            more[at[side]][1 - side] = cell.half;
                        }
                    }
                }
            },
        );
        if spaced {
            // What follows a tab, after its letter spacing, starts on the next stop.
            let (lead, tail) = if self.back { (1, 0) } else { (0, 1) };
            let mut pen = self.indent;
            let at = |nr: usize| if self.back { more.len() - 1 - nr } else { nr };
            for nr in 0..more.len() {
                if self.cells[at(nr)].class == Class::Tab {
                    let next = (nr + 1..more.len())
                        .map(at)
                        .find(|&next| shows(&self.cells[next]));
                    let next = next.map_or(0, |next| more[next][lead]);
                    self.cells[at(nr)].width =
                        road.tab(pen + more[at(nr)][lead]) - more[at(nr)][tail] - next;
                }
                pen += self.cells[at(nr)].width + more[at(nr)][0] + more[at(nr)][1];
            }
        }
        let (mut width, mut hang) = (self.indent, 0);
        for (at, cell) in self.cells.iter().enumerate() {
            let wide = cell.width + more[at][0] + more[at][1];
            width += wide;
            hang += if hangs(cell) { wide } else { 0 };
        }
        let room = fill.map_or(0, |fill| fill - (width - hang)).max(0);
        if room > 0 {
            let open = |cell: &Cell| {
                cell.class != Class::Hidden
                    && last.is_some_and(|last| (from..=last).contains(&cell.at))
            };
            for loose in [false, true] {
                let mut count = 0;
                self.pairs(open, |_, pair| {
                    count += pair[0]
                        .opens(pair[1], loose)
                        .into_iter()
                        .filter(|&opens| opens)
                        .count() as i64
                });
                let mut nr = 0;
                self.pairs(open, |at, pair| {
                    for (side, opens) in pair[0].opens(pair[1], loose).into_iter().enumerate() {
                        if opens {
                            more[at[side]][1 - side] += room * (nr + 1) / count - room * nr / count;
                            nr += 1;
                        }
                    }
                });
                if count > 0 {
                    width += room;
                    break;
                }
            }
        }
        (self.width, self.hang) = (width, hang.min(width));
        let mut pen = if self.back { -width } else { self.indent };
        for (cell, [left, right]) in self.cells.iter_mut().zip(more) {
            for glyph in &mut self.glyphs[cell.glyphs[0] as usize..cell.glyphs[1] as usize] {
                glyph.x += pen + left - cell.x;
            }
            (cell.x, cell.lead) = (pen, left);
            cell.width += left + right;
            pen += cell.width;
        }
    }

    /// Gives `each` two clusters that stand side by side of those that `shows` holds for, with
    /// their places among all. O(clusters).
    fn pairs(&self, shows: impl Fn(&Cell) -> bool, mut each: impl FnMut([usize; 2], [&Cell; 2])) {
        let mut shown = (0..self.cells.len()).filter(|&at| shows(&self.cells[at]));
        let Some(mut left) = shown.next() else { return };
        for right in shown {
            each([left, right], [left, right].map(|at| &self.cells[at]));
            left = right;
        }
    }

    /// The place between clusters that is nearest to `x`, as a byte of the line. O(log clusters).
    pub fn hit(&self, x: i64) -> u32 {
        let at = self.cells.partition_point(|cell| cell.x + cell.width <= x);
        let Some(cell) = self.cells.get(at).or(self.cells.last()) else {
            return 0;
        };
        let right = (cell.x + cell.width - x).abs() < (x - cell.x).abs();
        let at = if right == cell.back {
            cell.at
        } else {
            cell.end
        };
        at.min(self.until)
    }

    /// The last cluster in the text that begins at the byte `at` or before it. O(log clusters), or
    /// O(clusters) in a line with text from right to left.
    fn holding(&self, at: u32) -> Option<&Cell> {
        match self.sorted {
            true => self.cells[..self.cells.partition_point(|cell| cell.at <= at)].last(),
            false => self
                .cells
                .iter()
                .filter(|cell| cell.at <= at)
                .max_by_key(|cell| cell.at),
        }
    }

    /// The caret at the byte `at` of the line, and the other one where the clusters beside it lie
    /// apart, each with whether it stands by text from right to left. As [`Row::holding`].
    pub fn caret(&self, at: u32) -> ((i64, bool), Option<(i64, bool)>) {
        let at = at.min(self.until);
        let at = self
            .holding(at)
            .filter(|_| at < self.bytes)
            .map_or(at, |cell| cell.at);
        let [before, after] = self.carets(at);
        let (first, other) = if before.1 == self.back || after.1 != self.back {
            (before, after)
        } else {
            (after, before)
        };
        (first, (first.0 != other.0).then_some(other))
    }

    /// Where carets stand at the byte `at` of the line: behind the cluster before it, and before
    /// the one behind it, each with its direction. As [`Row::holding`].
    fn carets(&self, at: u32) -> [(i64, bool); 2] {
        let holding = |at: u32| self.holding(at);
        let (left, right) = if self.back {
            (-self.width, -self.indent)
        } else {
            (self.indent, self.width)
        };
        let (start, end) = if self.back {
            (right, left)
        } else {
            (left, right)
        };
        let edge =
            |cell: &Cell, behind: bool| cell.x + if behind != cell.back { cell.width } else { 0 };
        [
            at.checked_sub(1)
                .and_then(holding)
                .map_or((start, self.back), |cell| (edge(cell, true), cell.back)),
            holding(at)
                .filter(|_| at < self.bytes)
                .map_or((end, self.back), |cell| (edge(cell, false), cell.back)),
        ]
    }
}

impl Cell {
    fn of_ellipsis(part: &Part, nr: u16, half: i64) -> Cell {
        Cell {
            at: part.at,
            end: part.until,
            x: if part.back {
                -part.x - part.width
            } else {
                part.x
            },
            width: part.width,
            back: part.back,
            class: Class::Ellipsis,
            widens: Widens::Nowhere,
            half,
            sides: [1; 2],
            inner: false,
            glyphs: [part.first as u32, part.end as u32],
            part: nr,
            lead: 0,
        }
    }

    /// Whether both are parts of one ligature, with `next` on its right.
    fn is_one_with(&self, next: &Cell) -> bool {
        self.part == next.part && if next.back { self.inner } else { next.inner }
    }

    /// Whether letter spacing goes between it and `next`, on its right.
    fn is_apart(&self, next: &Cell) -> bool {
        let sides = (
            self.sides[usize::from(!self.back)],
            next.sides[usize::from(next.back)],
        );
        !self.is_one_with(next) && (sides.0 == 1 || sides.0 != sides.1)
    }

    /// Whether justification widens it and whether it widens `next`, on its right, where they meet;
    /// `loose` in a line that has no other place for it.
    fn opens(&self, next: &Cell, loose: bool) -> [bool; 2] {
        if self.is_one_with(next) {
            return [false; 2];
        }
        let pair = [self, next];
        let ends = [!self.back, next.back];
        let mut opens =
            [0, 1].map(|side| !loose && ends[side] && pair[side].widens == Widens::After);
        let one = usize::from(!ends[0] && ends[1]);
        opens[one] |= match loose {
            true => {
                let clustered = |cell: &&Cell| {
                    matches!(cell.widens, Widens::LooselyAfter | Widens::LooselyAround)
                };
                let continues =
                    |side: usize| !ends[side] && pair[side].widens == Widens::LooselyAfter;
                pair.iter().any(clustered) && !continues(0) && !continues(1)
            }
            false => opens == [false; 2] && pair.iter().any(|cell| cell.widens == Widens::Around),
        };
        opens
    }
}

/// What a letter does with letter spacing: a box stands together with a box, and a letter that joins
/// with another one. 0 if the character is no letter of its own.
fn side_of(character: char) -> u8 {
    match character {
        BOX => 3,
        _ if props::get(character).joining_type == JoiningType::T
            || is_default_ignorable(character.into()) =>
        {
            0
        }
        _ => 1 + u8::from(spacing::joins(character)),
    }
}

/// Puts the clusters that begin at all of `bounds` but the last, which stand for `glyphs` over
/// `reach` of their part, behind `cells`; all but the last end at `ends` from there. O(their bytes).
#[allow(clippy::too_many_arguments)]
fn cell(
    cells: &mut Vec<Cell>,
    text: &str,
    bounds: &[usize],
    glyphs: [u32; 2],
    reach: std::ops::Range<i64>,
    ends: &[i64],
    part: &Part,
    nr: u16,
    at_level: bool,
    spaced: bool,
) {
    let own = &text[bounds[0]..bounds[bounds.len() - 1]];
    let (class, widens) = if own == "\t" {
        (Class::Tab, Widens::Nowhere)
    } else {
        classify(own, at_level)
    };
    // The first that shaping doesn't hide has the glyphs.
    let hidden = |bound: &[usize]| is_hidden(&text[bound[0]..bound[1]]);
    let first = bounds
        .windows(2)
        .position(|bound| !hidden(bound))
        .unwrap_or(0);
    let mut from = part.x + reach.start;
    for (k, bound) in bounds.windows(2).enumerate() {
        let part_of = &text[bound[0]..bound[1]];
        let widens = match widens {
            Widens::Nowhere => widens_loosely(part_of),
            _ => widens,
        };
        let to = part.x + ends.get(k).map_or(reach.end, |end| reach.start + end);
        cells.push(Cell {
            at: bound[0] as u32,
            end: bound[1] as u32,
            x: if part.back { -to } else { from },
            width: to - from,
            back: part.back,
            class: if class != Class::Break && !ends.is_empty() && hidden(bound) {
                Class::Hidden
            } else {
                class
            },
            widens,
            half: 0,
            sides: match spaced {
                false => [1; 2],
                true => {
                    let sides = || part_of.chars().map(side_of).filter(|&side| side != 0);
                    [sides().next(), sides().next_back()].map(|side| side.unwrap_or(1))
                }
            },
            inner: k > first,
            glyphs: match k.cmp(&first) {
                Ordering::Less => [glyphs[0]; 2],
                Ordering::Equal => glyphs,
                Ordering::Greater => [glyphs[1]; 2],
            },
            part: nr,
            lead: 0,
        });
        from = to;
    }
}

/// How far from its leading side the parts of a ligature end that stand for `texts`, but the last:
/// where the font has carets in one of `glyphs`, and else equally. It begins at `left` and is
/// `width` wide. O(texts + glyphs), and what [`by_carets`] and the font's carets cost.
fn parted(
    lay: &Lay,
    glyphs: &[Drawn],
    left: i64,
    width: i64,
    back: bool,
    texts: &[&str],
) -> Vec<i64> {
    let pixels = |its: i64| (its as f64 / UNIT) as f32;
    let most = texts.iter().map(|text| text.chars().count()).sum::<usize>() - 1;
    let carets = |glyph: &Drawn| {
        let instance = lay.instance.as_ref()?;
        let face = instance.face();
        let carets = face.gdef()?.lig_carets(
            glyph.glyph,
            most,
            lay.size,
            face.units_per_em(),
            instance.layout_scalars(),
        )?;
        let places = carets
            .iter()
            .map(|caret| pixels(glyph.x - left + (f64::from(*caret) * lay.scale as f64) as i64));
        Some(if back {
            places.rev().map(|x| pixels(width) - x).collect()
        } else {
            places.collect::<Vec<f32>>()
        })
    };
    let carets = if lay.up {
        None
    } else {
        glyphs.iter().find_map(carets)
    };
    let ends = carets.and_then(|carets| by_carets(texts, &carets, pixels(width)));
    ends.unwrap_or_else(|| equally(texts, pixels(width)))
        .into_iter()
        .map(|end| units(end.into()))
        .collect()
}

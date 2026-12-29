//! Placing the glyphs: their advances, what a lookup of `GPOS` other than a
//! context does at one glyph, and the pass at the end that turns joins and
//! seats into offsets.
//!
//! Until that pass a glyph's offset counts from what the glyph hangs or sits
//! on, so it holds no advance of a glyph between the two.

use std::{iter, mem};

use super::compare::{listed, table};
use super::row::Row;
use super::vertical::{onto_line, turn_page};
use super::work::Work;
use super::{Direction, Home, Job, Place, Saw, ShapedGlyph, Shaper, Tried, UNKNOWN, View};
use crate::face::{Advances, Scratch};
use crate::tables::layout::{class, coverage, device_delta, flag};
use crate::tables::var::Store;
use crate::tables::{self, partition_point, round};

/// The advance of `glyph`, by [`advance_by_outline`] where only an outline gives
/// it. O(as for [`Advances::get`]).
#[inline(always)]
pub(super) fn advance(advances: &Advances, glyph: u16, work: &Work, scratch: &mut Scratch) -> i32 {
    if advances.by_outlines {
        return advance_by_outline(advances, glyph, work, scratch);
    }
    advances.get(glyph, scratch) as i32
}

/// The advance that the outline of `glyph` gives. The read counts towards the
/// `work` of the run, and once that is spent the advance is that at the default
/// location. O(as for [`Advances::get`]).
#[cold]
#[inline(never)]
fn advance_by_outline(advances: &Advances, glyph: u16, work: &Work, scratch: &mut Scratch) -> i32 {
    if work.spent() {
        return advances.unvaried().get(glyph, scratch) as i32;
    }
    let advance = advances.get(glyph, scratch);
    work.load(scratch.work());
    advance as i32
}

/// Begins the result: each glyph with its advance and without an offset.
/// O(glyphs).
pub(super) fn place(job: &mut Job) {
    let advances = job.advances();
    job.placed.clear();
    job.placed.reserve(job.row.len());
    for record in job.row.all() {
        job.placed.push(ShapedGlyph {
            glyph: record.glyph,
            cluster: record.cluster,
            x_advance: match record.advance {
                UNKNOWN => advance(&advances, record.glyph, job.work, job.scratch),
                advance => advance,
            },
            ..ShapedGlyph::default()
        });
    }
    if job.recipe.shaped.is_vertical() {
        onto_line(job);
    }
    stop_marks(job, Stop::BeforeGpos);
}

/// Ends the placing, behind the last lookup and `kern`: marks and hidden
/// glyphs lose their advances, and then every glyph gets its offset from the
/// pen (P8). The page of a vertical run is turned back. O(glyphs).
pub(super) fn settle(job: &mut Job) {
    stop_marks(job, Stop::AtTheEnd);
    for (place, glyph) in job.placed.iter_mut().enumerate() {
        if job.row[place].hidden != 0 {
            (glyph.x_advance, glyph.x_offset) = (0, 0);
        }
    }
    job.links.settle(&mut job.placed, job.recipe.shaped);
    if job.recipe.shaped.is_vertical() {
        turn_page(job);
    }
}

/// When marks lose their advances.
#[derive(PartialEq)]
enum Stop {
    /// So that `GPOS` can give them new ones.
    BeforeGpos,
    AtTheEnd,
    NotAtAll,
}

/// Takes the marks' advances if this is `now` when the shaper does so. Where no
/// table places them, they also move back by that. O(glyphs).
fn stop_marks(job: &mut Job, now: Stop) {
    let recipe = job.recipe;
    // The table `kern` could place them, but only for shapers that take it.
    let (when, without_kern) = match recipe.shaper {
        Shaper::Default => (Stop::AtTheEnd, false),
        _ if recipe.morx => (Stop::NotAtAll, false),
        Shaper::Arabic | Shaper::Hebrew => (Stop::AtTheEnd, false),
        Shaper::Thai => (Stop::AtTheEnd, true),
        Shaper::Myanmar | Shaper::Universal => (Stop::BeforeGpos, true),
        Shaper::Hangul | Shaper::Indic | Shaper::Khmer => (Stop::NotAtAll, false),
    };
    if when != now {
        return;
    }
    let unplaced = recipe.beside || without_kern && !recipe.gpos;
    let back = unplaced && !recipe.morx && recipe.shaped != Direction::RightToLeft;
    for (place, glyph) in job.placed.iter_mut().enumerate() {
        if job.row[place].is_mark() {
            if back {
                glyph.x_offset = glyph.x_offset.wrapping_sub(glyph.x_advance);
            }
            glyph.x_advance = 0;
        }
    }
}

/// Tries the subtable `table` of `GPOS`, of type `kind`, 1 to 6, at the glyph at
/// `place`, which has `index` in the subtable's coverage. Its lookup sees its
/// input as `view`. `Err` if it has nothing for the glyph, and then the lookup's
/// next subtable is asked: what this one has seen counts for the whole try.
/// O(log subtable + glyphs stepped over + links followed).
pub(super) fn position(
    job: &mut Job,
    view: &View,
    kind: u8,
    table: &[u8],
    index: u16,
    place: Place,
) -> Result<Tried, Saw> {
    let format = word(table, 0).unwrap_or(0);
    match (kind, format) {
        (1, _) => single(job, format, table, index.into(), place).ok_or(Saw::First),
        (2, _) => pair(job, view, format, table, index, place),
        (3, 1) => cursive(job, view, table, index, place),
        (4..=6, 1) => mark(job, view, kind, table, index.into(), place),
        _ => Err(Saw::First),
    }
}

/// Adjusts the glyph by a subtable of type 1. O(1).
fn single(job: &mut Job, format: usize, table: &[u8], index: usize, place: Place) -> Option<Tried> {
    let fields = word(table, 4)?;
    let at = match format {
        1 => 6,
        2 if index < word(table, 6)? => 8 + index * width(fields),
        _ => return None,
    };
    let value = Value::read(job, table, fields, at)?;
    job.adjust(place, &value);
    let (saw, sum) = value.seen(Saw::First);
    Some(Tried {
        matched: value.added != [0; 3],
        saw,
        on: place + 1,
        sum,
    })
}

/// Adjusts the glyph and the next one by a subtable of type 2 (P3 to P5).
/// O(log pairs of the glyph, or log ranges of the classes, + glyphs stepped
/// over).
fn pair(
    job: &mut Job,
    view: &View,
    format: usize,
    table: &[u8],
    index: u16,
    place: Place,
) -> Result<Tried, Saw> {
    let row = &job.row;
    let seen = row.nearest_behind(place, view);
    let saw = row.saw(place, view, seen);
    let second = seen.taken().ok_or(saw)?;

    let glyphs = (row[place].glyph, row[second].glyph);
    let found = pair_values(format, table, index, glyphs);
    let (parent, at) = found.ok_or(saw)?;
    let fields = [4, 6].map(|at| word(table, at).unwrap_or(0));
    let behind = at + width(fields[0]);
    let first = Value::read(job, parent, fields[0], at).ok_or(saw)?;
    let both = width(fields[1]) != 0;
    let other = match both {
        true => Value::read(job, parent, fields[1], behind).ok_or(saw)?,
        false => Value::default(),
    };
    let ((saw, sum), counts) = (first.seen(saw), both || first.counts);
    let (saw, _) = other.seen(saw);
    if !both && sum != 0 {
        job.add_sum(place, sum);
    } else {
        if counts {
            job.row.took(place, second + usize::from(both));
        } else if second > place + 1 {
            let ends = [place, second].map(|place| job.row.cluster(place));
            job.row.bind(ends[0], ends[1]);
        }
        if let Some(shift) = first.shift(job.recipe.shaped).filter(|_| !both) {
            job.row.pair_unit(place, second, [shift, 0]);
        }
        job.adjust(place, &first);
        job.adjust(second, &other);
    }
    Ok(Tried {
        // Where a glyph was stepped over the pass goes on behind it, so that
        // it begins no pair.
        matched: counts || second > place + 1,
        saw,
        on: second + usize::from(both),
        sum: if both { 0 } else { sum },
    })
}

/// Where the values of a pair stand, and the table that offsets in them count
/// from. O(log pairs of the first glyph), or O(log ranges) by classes.
fn pair_values(
    format: usize,
    table: &[u8],
    index: u16,
    (first, second): (u16, u16),
) -> Option<(&[u8], usize)> {
    let size = width(word(table, 4)?) + width(word(table, 6)?);
    if format == 1 {
        let pairs = listed(table, 8, index);
        let (count, second) = (word(pairs, 0)?, Some(second.into()));
        if pairs.len() < 2 + count * (2 + size) {
            return None;
        }
        let glyph = |pair: usize| word(pairs, 2 + pair * (2 + size));
        let pair = partition_point(count, |pair| glyph(pair) < second);
        let has = pair < count && glyph(pair) == second;
        return has.then_some((pairs, 4 + pair * (2 + size)));
    }
    let of = |at, glyph| usize::from(class(linked(table, at), glyph));
    let (row, column) = (of(8, first), of(10, second));
    let (rows, columns) = (word(table, 12)?, word(table, 14)?);
    let has = format == 2 && row < rows && column < columns;
    has.then(|| (table, 16 + (row * columns + column) * size))
}

/// Joins the glyph to the one before it by a subtable of type 3 (P6).
/// O(log subtable + glyphs stepped over + links followed).
fn cursive(
    job: &mut Job,
    view: &View,
    table: &[u8],
    index: u16,
    place: Place,
) -> Result<Tried, Saw> {
    let point = |index: u16, side: usize| {
        let index = usize::from(index);
        let has = index < word(table, 4)?;
        let point = has.then(|| anchor(job, table, 6 + 4 * index + side))?;
        point.map(|point| along(job, point))
    };
    let entry = point(index, 0).ok_or(Saw::First)?;
    let row = &job.row;
    let previous = row.nearest_before(place, view).taken().ok_or(Saw::More)?;
    let index = coverage(linked(table, 2), row[previous].glyph).ok_or(Saw::More)?;
    let exit = point(index, 2).ok_or(Saw::More)?;
    job.row.took(previous, place);

    let ends = [(previous, exit), (place, entry)];
    let turned = [ends[1], ends[0]];
    // On the page the left one ends where the anchors meet, and the right one
    // begins there.
    let [(left, end), (right, start)] = match job.recipe.shaped {
        Direction::RightToLeft => turned,
        _ => ends,
    };
    let glyph = &mut job.placed[left];
    glyph.x_advance = whole(end[0]).wrapping_add(glyph.x_offset);
    let glyph = &mut job.placed[right];
    let fall = whole(start[0]).wrapping_add(glyph.x_offset);
    glyph.x_advance = glyph.x_advance.wrapping_sub(fall);
    glyph.x_offset = glyph.x_offset.wrapping_sub(fall);

    let [(on, there), (hung, here)] = match view.flags & flag::RIGHT_TO_LEFT {
        0 => ends,
        _ => turned,
    };
    let above = whole(there[1] - here[1]);
    job.links.hang(&mut job.placed, hung, on, above);
    Ok(attached(place))
}

/// Puts the mark at `place` on a base (`kind` 4), a ligature (5) or a mark
/// before it (A1 to A8). O(log subtable + glyphs stepped over + links
/// followed).
fn mark(
    job: &mut Job,
    view: &View,
    kind: u8,
    table: &[u8],
    index: usize,
    place: Place,
) -> Result<Tried, Saw> {
    let marks = complete(linked(table, 8), 1, 4);
    let recorded = Some(index) < word(marks, 0);
    let in_record = |at| word(marks, at).filter(|_| recorded).unwrap_or(0);
    let (class, classes) = (in_record(2 + 4 * index), word(table, 6).unwrap_or(0));
    if class >= classes {
        return Err(Saw::First);
    }

    let covered = linked(table, 4);
    let seat = match kind {
        6 => mark_before(&job.row, view, place),
        _ => job.row.seat(place, view, kind == 5, covered),
    };
    let to = seat.and_then(|seat| {
        let index = coverage(covered, job.row[seat].glyph)?;
        let seats = linked(table, 10);
        let (rows, row) = match kind {
            5 => {
                let rows = listed(seats, 0, index);
                let homes = [place, seat].map(|place| job.row[place].home);
                (rows, letter_row(word(rows, 0)?, homes)?)
            }
            _ => (seats, index.into()),
        };
        let rows = complete(rows, classes, 2);
        let has = row < word(rows, 0)?;
        has.then(|| anchor(job, rows, 2 + 2 * (row * classes + class)))?
    });
    let (Some(seat), Some([x, y])) = (seat, to) else {
        return Err(Saw::More);
    };
    let own = recorded.then(|| anchor(job, marks, 4 + 4 * index));
    let own = own.flatten().unwrap_or_default();
    job.row.took(seat, place);
    let from = along(job, [x - own[0], y - own[1]]).map(whole);
    job.links.sit(&mut job.placed, place, seat, from);
    Ok(attached(place))
}

/// The mark that a subtable of type 6 puts the one at `place` on (A6). O(glyphs
/// passed over).
fn mark_before(row: &Row, view: &View, place: Place) -> Option<Place> {
    let view = View {
        flags: view.flags & !flag::WHOLE_CLASSES,
        ..*view
    };
    let seat = row.nearest_before(place, &view).taken();
    seat.filter(|&seat| row[seat].is_mark() && belong_together(row[place].home, row[seat].home))
}

/// Whether a mark may be put on another (A6).
fn belong_together(a: Home, b: Home) -> bool {
    match (a.is_home(), b.is_home()) {
        (true, false) => b.is_ligature() && a.ligature != b.ligature,
        (false, true) => a.is_ligature() && a.ligature != b.ligature,
        (true, true) => a == b,
        (false, false) => true,
    }
}

/// Which of the `rows` of anchors of a ligature serves the mark: that of its
/// letter, or the last one (A7).
fn letter_row(rows: usize, [mark, seat]: [Home; 2]) -> Option<usize> {
    let last = rows.checked_sub(1)?;
    let is_here = mark.is_home() && mark.ligature == seat.ligature;
    let letter = usize::from(mark.letter).saturating_sub(1);
    Some(if is_here { letter.min(last) } else { last })
}

/// What a try that joined or attached the glyph at `place` did.
fn attached(place: Place) -> Tried {
    Tried {
        matched: true,
        saw: Saw::More,
        on: place + 1,
        sum: 0,
    }
}

/// The 16-bit number at `at`: a count, a class or an offset.
fn word(data: &[u8], at: usize) -> Option<usize> {
    tables::word(data, at).map(usize::from)
}

/// The table that the offset at `at` leads to, an empty one if that is null.
fn linked(data: &[u8], at: usize) -> &[u8] {
    table(data, word(data, at).unwrap_or(0) as u16)
}

/// `table`, which begins with its number of rows of so many `columns`, each of
/// `size` bytes, or an empty one if they aren't all there (T2). O(1).
fn complete(table: &[u8], columns: usize, size: usize) -> &[u8] {
    match word(table, 0) {
        Some(rows) if 2 + rows * columns * size <= table.len() => table,
        _ => &[],
    }
}

/// `x` rounded, halves up (P9).
fn whole(x: f32) -> i32 {
    round(x) as i32
}

/// The bytes of a value with `fields`, whose upper byte says nothing (P1).
pub(super) fn width(fields: usize) -> usize {
    2 * (fields & 0xFF).count_ones() as usize
}

/// A value record.
#[derive(Default)]
struct Value {
    /// To the offsets along and across the line, and to the advance.
    added: [i32; 3],
    /// Whether it isn't 0 to the rule of what is flagged (C5).
    counts: bool,
}

impl Value {
    /// The value of `fields` at `at` of `parent`, from whose start its offsets
    /// count (P1, P2). O(1).
    fn read(job: &Job, parent: &[u8], fields: usize, at: usize) -> Option<Value> {
        // The fields are x, y, and the advances in x and in y. The one across the
        // line doesn't count, nor does its table.
        match job.recipe.shaped.is_vertical() {
            true => Value::sort([(1, 1), (0, -1), (2, 0), (2, 1)], job, parent, fields, at),
            false => Value::sort([(0, 1), (1, 1), (2, 1), (2, 0)], job, parent, fields, at),
        }
    }

    /// As [`Value::read`], where each field goes `to` a place of
    /// [`Value::added`] with a sign, or doesn't count if that is 0.
    #[inline(always)]
    fn sort(
        to: [(usize, i32); 4],
        job: &Job,
        parent: &[u8],
        fields: usize,
        mut at: usize,
    ) -> Option<Value> {
        let mut value = Value::default();
        for (field, (place, sign)) in to.into_iter().enumerate() {
            if fields >> field & 1 != 0 {
                if sign != 0 {
                    let number = word(parent, at)? as i16;
                    value.added[place] = sign * i32::from(number);
                    value.counts |= number != 0;
                }
                at += 2;
            }
        }
        if fields & 0xF0 == 0 {
            return Some(value);
        }
        for (field, (place, sign)) in to.into_iter().enumerate() {
            if fields >> field & 0x10 != 0 {
                if sign != 0 && word(parent, at)? != 0 {
                    let delta = device(job, parent, at);
                    let more = sign.wrapping_mul(whole(delta.unwrap_or(0.0)));
                    value.added[place] = value.added[place].wrapping_add(more);
                    // To C5 one that counts isn't 0, whatever it adds.
                    value.counts |= delta.is_some();
                }
                at += 2;
            }
        }
        Some(value)
    }

    /// How much farther on the line all that follows its glyph stands by it, if that is all it does. O(1).
    fn shift(&self, shaped: Direction) -> Option<i32> {
        let [x, y, advance] = self.added;
        let own = if shaped == Direction::RightToLeft {
            advance
        } else {
            0
        };
        (x == own && y == 0).then_some(advance)
    }

    /// What a try that added this has seen, if `saw` is its farthest glyph, and
    /// its [`Tried::sum`].
    fn seen(&self, saw: Saw) -> (Saw, i16) {
        match (saw, self.added) {
            (Saw::First | Saw::Next, [0, 0, advance]) => (saw, i16::try_from(advance).unwrap_or(0)),
            _ => (saw, 0),
        }
    }
}

/// What the device or variation index table adds in this run that the offset at
/// `at` of `parent` leads to, `None` if tables of its kind don't count (P2). One that
/// isn't there whole doesn't count either (T2). O(axes + regions of its delta).
fn device(job: &Job, parent: &[u8], at: usize) -> Option<f32> {
    let table = linked(parent, at);
    let counts = match word(table, 4) {
        Some(0x8000) => job.instance.coords().iter().any(|&coord| coord != 0),
        _ => {
            job.sized.set(true);
            job.run.size != 0
        }
    };
    if !counts {
        return None;
    }
    let store = job.gdef.store.and_then(|store| Store::new(store).ok());
    let em = job.instance.face().units_per_em();
    let scalars = job.instance.layout_scalars();
    let delta = device_delta(table, job.run.size, em, store.as_ref(), scalars);
    let (delta, regions) = delta.ok()?;
    job.work.charge(1);
    job.work.pass(regions as u64);
    Some(delta)
}

/// A distance in x and y, as one along the line and one across it.
fn along(job: &Job, [x, y]: [f32; 2]) -> [f32; 2] {
    match job.recipe.shaped.is_vertical() {
        true => [-y, x],
        false => [x, y],
    }
}

/// The point of the anchor that the offset at `at` of `parent` leads to, or
/// `None` for a null one and one that isn't there whole (T2, A8).
/// O(regions of its deltas).
fn anchor(job: &Job, parent: &[u8], at: usize) -> Option<[f32; 2]> {
    let anchor = linked(parent, at);
    let size = match word(anchor, 0)? {
        1 => 6,
        2 => 8,
        3 => 10,
        _ => return Some([0.0; 2]),
    };
    let point = [word(anchor, 2)?, word(anchor, 4)?].map(|number| f32::from(number as i16));
    // One that moves along one axis has no table for the other.
    let moved = |at| match word(anchor, at) {
        Some(0) => 0.0,
        _ => device(job, anchor, at).unwrap_or(0.0),
    };
    match size {
        _ if anchor.len() < size => None,
        10 => Some([point[0] + moved(6), point[1] + moved(8)]),
        _ => Some(point),
    }
}

impl Job<'_> {
    /// Adds `sum` to the advance of the glyph at `place` for the one behind it, and
    /// flags them (C5). A run that is learnt from notes it instead, unless the
    /// advance can still change by more than a sum.
    pub(super) fn add_sum(&mut self, place: Place, sum: i16) {
        if self.row.notes.is_some() {
            let record = &self.row[place];
            if !record.is_mark() && record.hidden == 0 && self.keeps_sums() {
                if let Some(notes) = &mut self.row.notes {
                    notes.add(place, sum);
                }
                return;
            }
        }
        let glyph = &mut self.placed[place];
        glyph.x_advance = glyph.x_advance.wrapping_add(sum.into());
        self.row.took(place, place + 1);
        if self.row.unit_notes.is_some() {
            match self.recipe.shaped {
                Direction::RightToLeft => self.row.bind_unit(place, place + 1),
                _ => self.row.pair_unit(place, place + 1, [sum.into(), 0]),
            }
        }
    }

    /// Whether nothing replaces an advance that sums went into (P4, P6).
    pub(super) fn keeps_sums(&self) -> bool {
        let joins = || self.gpos.is_some_and(|gpos| gpos.may_have(3));
        !self.checked.joins.get_or_init(joins)
    }

    /// Adds `value` to the glyph at `place`.
    fn adjust(&mut self, place: Place, value: &Value) {
        let [x, y, advance] = value.added;
        let glyph = &mut self.placed[place];
        glyph.x_offset = glyph.x_offset.wrapping_add(x);
        glyph.x_advance = glyph.x_advance.wrapping_add(advance);
        if y != 0 {
            glyph.y_offset = glyph.y_offset.wrapping_add(y);
            self.links.moved(place);
        }
    }
}

/// What glyphs hang and sit on (P7). Offsets are those of the result.
pub(super) struct Links<'a> {
    /// One for each glyph, from the first join or attachment on.
    on: Vec<On>,
    /// Extra state for cursive joins, allocated only once [`Links::hang`] is called.
    hangs: Vec<Hang>,
    /// The number of the last change to what a held glyph adds to sums.
    change: u32,
    /// Each link followed is charged.
    work: &'a Work,
}

/// What a glyph hangs or sits on, packed into 4 bytes: 0 for nothing, top bit for
/// hanging on `place`, next bit for sitting on `place`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct On(u32);

impl On {
    const NOTHING: On = On(0);
    const SITS: u32 = 1 << 30;
    const HANGS: u32 = 1 << 31;
    const PLACE: u32 = (1 << 30) - 1;

    fn sits(place: Place) -> On {
        On(Self::SITS | (place as u32 & Self::PLACE))
    }

    fn hangs(place: Place) -> On {
        On(Self::HANGS | (place as u32 & Self::PLACE))
    }

    fn seat(self) -> Option<Place> {
        (self.0 & Self::SITS != 0).then_some((self.0 & Self::PLACE) as Place)
    }

    fn hung_on(self) -> Option<Place> {
        (self.0 & Self::HANGS != 0).then_some((self.0 & Self::PLACE) as Place)
    }
}

/// Cursive-join state for one glyph.
#[derive(Clone, Copy, Default)]
struct Hang {
    /// The offsets across the line of all that it hangs on, added up after the change of
    /// number `as_of`.
    sum: i32,
    as_of: u32,
    /// Top bit: whether a glyph hangs on this one (or once did). Low 31 bits: how far
    /// before it another glyph of its group stands, or 0 for the first one.
    back: u32,
}

impl Hang {
    const HELD: u32 = 1 << 31;

    fn is_held(self) -> bool {
        self.back & Self::HELD != 0
    }

    fn set_held(&mut self) {
        self.back |= Self::HELD;
    }

    fn back(self) -> usize {
        (self.back & !Self::HELD) as usize
    }

    fn set_back(&mut self, distance: usize) {
        self.back = (self.back & Self::HELD) | (distance as u32 & !Self::HELD);
    }
}

impl<'a> Links<'a> {
    pub fn new(work: &'a Work) -> Links<'a> {
        Links {
            on: Vec::new(),
            hangs: Vec::new(),
            change: 0,
            work,
        }
    }

    /// Hangs the glyph `hung` on the glyph `on`, `above` it (P7). What it hung
    /// on until now turns to hang on it, up to `on`. O(links turned + log glyphs),
    /// and O(links from `on`) more where the two are of one group already.
    fn hang(&mut self, placed: &mut [ShapedGlyph], hung: Place, on: Place, above: i32) {
        self.on.resize(placed.len(), On::NOTHING);
        self.hangs.resize(placed.len(), Hang::default());
        let mut followed = 0;
        let mut last = hung;
        let mut distance = mem::replace(&mut placed[hung].y_offset, above);
        let mut next = mem::replace(&mut self.on[hung], On::hangs(on));
        while let Some(turned) = next.hung_on()
            && turned != on
        {
            next = mem::replace(&mut self.on[turned], On::hangs(last));
            let below = distance.wrapping_neg();
            distance = mem::replace(&mut placed[turned].y_offset, below);
            self.hangs[last].set_held();
            last = turned;
            followed += 1;
        }
        // It is a ring if `on` leads to `hung`. It can't from another group, nor
        // where `hung` itself led to `on` until now.
        let groups = [hung, on].map(|place| self.group(place));
        let ring = groups[0] == groups[1]
            && next != On::hangs(on)
            && (self.way(on).inspect(|_| followed += 1)).any(|place| place == hung);
        if ring || self.on[on] == On::sits(hung) {
            self.on[on] = On::NOTHING;
            placed[on].y_offset = 0;
            self.moved(on);
        }
        self.hangs[groups[0].max(groups[1])].set_back(groups[0].abs_diff(groups[1]));
        self.hangs[on].set_held();
        self.hangs[hung].as_of = self.change.wrapping_sub(1);
        self.moved(hung);
        self.work.pass(followed);
    }

    /// The first glyph of the group of the one at `place`: a join makes one of the
    /// groups of its two glyphs, and no two of different groups ever hung together.
    /// O(log glyphs), shared out over the calls.
    fn group(&mut self, mut place: Place) -> Place {
        while self.hangs[place].back() > 0 {
            // It skips the next one from now on.
            let back = self.hangs[place].back();
            let next = place - back;
            let total = back + self.hangs[next].back();
            self.hangs[place].set_back(total);
            place -= total;
        }
        place
    }

    /// Puts `mark` on `seat`, a glyph before it, `from` the seat's place as it is
    /// now (A1). O(links followed).
    fn sit(&mut self, placed: &mut [ShapedGlyph], mark: Place, seat: Place, from: [i32; 2]) {
        self.on.resize(placed.len(), On::NOTHING);
        let sum = match self.hangs.is_empty() {
            true => 0,
            false => self.sum(placed, seat),
        };
        let there = placed[seat].y_offset.wrapping_add(sum);
        placed[mark].x_offset = from[0];
        placed[mark].y_offset = from[1].wrapping_add(there);
        self.on[mark] = On::sits(seat);
        self.moved(mark);
    }

    /// Whether the glyph at `place` follows another one along the line.
    pub fn sits(&self, place: Place) -> bool {
        self.on.get(place).is_some_and(|on| on.seat().is_some())
    }

    /// Notes that the glyph at `place` has another offset across the line.
    fn moved(&mut self, place: Place) {
        if self.hangs.get(place).is_some_and(|link| link.is_held()) {
            self.change = self.change.wrapping_add(1);
        }
    }

    /// The glyphs that the one at `place` hangs on, the nearest first. No ring
    /// arises ([`Links::hang`]), and one would end here all the same.
    fn way(&self, place: Place) -> impl Iterator<Item = Place> {
        let next = |place: &Place| self.on[*place].hung_on();
        iter::successors(next(&place), next).take(self.on.len())
    }

    /// The offsets across the line of all that the glyph at `place` hangs on,
    /// added up, and kept for each glyph on the way. O(links to the first glyph
    /// whose sum still holds).
    fn sum(&mut self, placed: &[ShapedGlyph], place: Place) -> i32 {
        let (mut sum, mut end) = (0i32, place);
        let mut followed = 0;
        for next in self.way(place) {
            let link = &self.hangs[end];
            if link.as_of == self.change {
                sum = sum.wrapping_add(link.sum);
                break;
            }
            sum = sum.wrapping_add(placed[next].y_offset);
            end = next;
            followed += 1;
        }
        self.work.pass(followed);
        let (mut at, mut left) = (place, sum);
        while at != end {
            let link = &mut self.hangs[at];
            (link.sum, link.as_of) = (left, self.change);
            let Some(next) = self.on[at].hung_on() else {
                break;
            };
            left = left.wrapping_sub(placed[next].y_offset);
            at = next;
        }
        sum
    }

    /// Makes each offset count from the pen (P8). O(glyphs).
    fn settle(&mut self, placed: &mut [ShapedGlyph], shaped: Direction) {
        if self.on.is_empty() {
            return;
        }
        let has_hangs = !self.hangs.is_empty();
        if has_hangs {
            // `kern` doesn't say what it moved.
            self.change = self.change.wrapping_add(1);
            for place in 0..placed.len() {
                self.sum(placed, place);
            }
        }
        let mut begins = vec![0i32; placed.len()];
        let mut pen = 0i32;
        for (place, glyph) in placed.iter_mut().enumerate() {
            let on = self.on[place];
            // From right to left the pen stands behind the glyph.
            if shaped == Direction::RightToLeft {
                pen = pen.wrapping_sub(glyph.x_advance);
            }
            let from = match on.seat() {
                Some(seat) => begins[seat],
                None => pen,
            };
            if has_hangs && on.hung_on().is_some() {
                glyph.y_offset = glyph.y_offset.wrapping_add(self.hangs[place].sum);
            }
            let begin = glyph.x_offset.wrapping_add(from);
            begins[place] = begin;
            glyph.x_offset = begin.wrapping_sub(pen);
            if shaped != Direction::RightToLeft {
                pen = pen.wrapping_add(glyph.x_advance);
            }
        }
    }
}

#[cfg(test)]
mod tests;

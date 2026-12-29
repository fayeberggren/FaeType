//! The row: a run's glyphs while its lookups work on them. It lends its
//! records only to be read, so nothing but this file changes a glyph or moves
//! a record; what others may write has a function here.
//!
//! Clusters rise along the row, or fall where the run is shaped against its
//! script. Every function but [`Row::arrange`], [`Row::reorder`] and
//! [`Row::reverse`] keeps that order. A record doesn't always know its cluster:
//! ask [`Row::cluster`].

use std::cell::RefCell;
use std::collections::VecDeque;
use std::mem::take;
use std::ops::{Index, Range};

use super::breaks::{Breaks, Unsafe};
use super::lookups::Beside;
use super::notes::{Notes, Point};
use super::passed::{Kind, Passed, SHORT, Slot, Sought};
use super::sieve::Sieve;
use super::unit_notes::{Notes as UnitNotes, Tail};
use super::work::Work;
use super::{Home, Place, Record, Saw, Seen, UNKNOWN, View, hidden, history};
use crate::tables::layout::{Gdef, coverage, flag, glyph_class};

/// The mark of a glyph that has to be asked for. Until then every entry may act
/// on it.
pub(super) const ASK: u64 = u64::MAX;

/// A run's glyphs in the order of the lookups.
pub(super) struct Row<'a> {
    /// In order, but for `room` free ones before the glyph at `gap`. The gap
    /// goes along with the edits, so a pass moves each record once.
    records: Vec<Record>,
    /// Beside each record a bit for each of 64 entries that may act on it.
    marks: Vec<u64>,
    /// Which 64 entries of the recipe they stand for.
    word: Option<usize>,
    /// Whether an edit has left an [`ASK`].
    changed: bool,
    gap: Place,
    room: usize,
    /// Its glyphs, and some that edits have replaced, once [`Row::may_hold`] is
    /// asked.
    holds: Option<Sieve>,
    /// How many ligatures have a number.
    ligatures: u16,
    /// A bit for each type of its syllables.
    types: u16,
    /// An edit cuts out what it touches ([`Row::touch`]).
    passed: RefCell<Passed>,
    breaks: Breaks,
    /// What the run shows of its rules, if it is learnt from.
    pub notes: Option<Box<Notes>>,
    /// What a run shaped by units shows of its edges ([`super::shape_units`]).
    pub unit_notes: Option<Box<UnitNotes>>,
    sunk: Sunk,
    /// Gives a replaced glyph its classes (G4).
    gdef: Gdef<'a>,
    /// Each edit is charged.
    work: &'a Work,
}

/// Whether a search under `view` passes over the glyph, or steps over it as one
/// of the bits `skipped`.
#[inline(always)]
fn is_passed(record: &Record, view: &View, skipped: u8) -> bool {
    // Most lookups have no flags, and then nothing is passed over.
    view.flags != 0 && view.passes(record) || skipped & record.hidden != 0
}

/// Glyphs whose records don't have their cluster yet. Where clusters fall along
/// the row, one that grows falls each time, and so all of it is written once.
#[derive(Default)]
struct Sunk {
    places: Range<Place>,
    cluster: u32,
}

impl<'a> Row<'a> {
    pub fn new(gdef: Gdef<'a>, work: &'a Work) -> Row<'a> {
        Row {
            records: Vec::new(),
            marks: Vec::new(),
            word: None,
            changed: false,
            gap: 0,
            room: 0,
            holds: None,
            ligatures: 0,
            types: 0,
            passed: RefCell::default(),
            breaks: Breaks::default(),
            notes: None,
            unit_notes: None,
            sunk: Sunk::default(),
            gdef,
            work,
        }
    }

    pub fn len(&self) -> usize {
        self.records.len() - self.room
    }

    /// All records side by side. O(glyphs) once behind an edit, else O(1).
    pub fn all(&mut self) -> &[Record] {
        self.slice(0..self.len())
    }

    /// Makes room for `count` records of a run of `bytes`, for reading.
    pub fn reserve(&mut self, count: usize, bytes: usize) {
        self.records.reserve(count);
        self.breaks.bytes = bytes;
    }

    /// Puts `record` at the end, for reading.
    pub fn push(&mut self, record: Record) {
        self.records.push(record);
        if !self.marks.is_empty() {
            self.marks.push(ASK);
        }
        self.holds = None;
    }

    /// Takes the records from `start` on out again, for reading. O(taken).
    pub fn take_back(&mut self, start: Place) -> impl Iterator<Item = Record> {
        if !self.marks.is_empty() {
            self.marks.truncate(start);
        }
        self.records.drain(start..)
    }

    /// Has the marks stand for the 64 entries of `word`: if they stood for others,
    /// all glyphs are to be asked. O(1), or O(glyphs) then.
    pub fn stand_for(&mut self, word: usize) {
        if self.marks.is_empty() {
            self.marks.resize(self.records.len(), ASK);
            self.word = Some(word);
        } else if self.word != Some(word) {
            self.touch(0..self.len());
            self.word = Some(word);
        }
        self.changed = false;
    }

    /// Whether an edit has left an [`ASK`] since [`Row::stand_for`].
    pub fn has_changed(&self) -> bool {
        self.changed
    }

    /// Marks the glyph at `place` with the entries that may act on it, and notes
    /// the `sum` that its pair with the next one adds.
    pub fn mark(&mut self, place: Place, entries: u64, sum: i16) {
        let at = self.at(place);
        self.marks[at] = entries;
        self.records[at].sum = sum;
    }

    pub fn mark_at(&self, place: Place) -> u64 {
        self.marks.get(self.at(place)).copied().unwrap_or(ASK)
    }

    /// The first place from `from` on whose marks have one of `entries`, or the
    /// end of the row. O(places passed over).
    pub fn next_marked(&self, from: Place, entries: u64) -> Place {
        let mut place = from;
        while place < self.len() {
            let end = if place < self.gap {
                self.gap
            } else {
                self.marks.len()
            };
            let marks = &self.marks[self.at(place)..end];
            let none =
                |eight: &&[u64; 8]| eight.iter().fold(0, |all, its| all | its) & entries == 0;
            let without = 8 * marks.as_chunks().0.iter().take_while(none).count();
            let found = marks[without..].iter().position(|its| its & entries != 0);
            if let Some(more) = found {
                return place + without + more;
            }
            place += marks.len();
        }
        place
    }

    /// Whether one of the glyphs there may be one of `glyphs`. O(1), but O(places)
    /// for the first question.
    #[inline(always)]
    pub fn may_hold(&mut self, glyphs: &Sieve) -> bool {
        if self.holds.is_none() {
            let held = (0..self.len()).map(|place| self[place].glyph);
            self.holds = Some(Sieve::of(held));
        }
        self.holds.is_some_and(|holds| holds.may_meet(glyphs))
    }

    /// Has the row hold `glyph` too.
    fn hold(&mut self, glyph: u16) {
        if let Some(holds) = &mut self.holds {
            holds.add(glyph, true);
        }
    }

    /// What stands beside `place`, `before` it or behind it, for a lookup that sees the
    /// row as `view`. O(1), and O(log marks) for a mark.
    #[inline(never)]
    pub fn stands_beside(&self, place: Place, before: bool, view: &View) -> Beside {
        let Some(at) = self.beside(place, !before) else {
            if self.unit_notes.is_some() && !view.inside {
                self.look_unit(None, !before);
            }
            return Beside::NOTHING;
        };
        let record = &self[at];
        if view.inside && record.syllable != self[place].syllable {
            return Beside::NOTHING;
        }
        if self.unit_notes.is_some() {
            self.look_unit(Some(at), !before);
        }
        if record.hidden != 0 || is_passed(record, view, 0) {
            return Beside::UNKNOWN;
        }
        Beside(record.glyph.into())
    }

    /// The first glyph behind `from` that the flags don't pass over, if it lies
    /// in the same syllable where the view asks for that (S7). As all of these it
    /// costs what [`Row::first_but`] does.
    #[inline(always)]
    pub fn next(&self, from: Place, view: &View) -> Seen {
        self.first_seen(from, view, true, Sought::Any)
    }

    /// The first one before `from`, as [`Row::next`].
    #[inline(always)]
    pub fn before(&self, from: Place, view: &View) -> Seen {
        self.first_seen(from, view, false, Sought::Any)
    }

    /// As [`Row::next`], but also past those that may be stepped over, as nothing
    /// particular is asked for (S5).
    #[inline(always)]
    pub fn nearest_behind(&self, from: Place, view: &View) -> Seen {
        self.first_seen(from, view, true, Sought::Shown)
    }

    /// The nearest one before `from`, as [`Row::nearest_behind`].
    #[inline(always)]
    pub fn nearest_before(&self, from: Place, view: &View) -> Seen {
        self.first_seen(from, view, false, Sought::Shown)
    }

    #[inline(always)]
    fn first_seen(&self, from: Place, view: &View, behind: bool, sought: Sought) -> Seen {
        let skipped = match sought {
            Sought::Any => 0,
            _ => view.pass,
        };
        let inside = self.inside(from, view);
        self.work.pass(1);
        let mut first = self.beside(from, behind);
        // Mostly it's the first one.
        if let Some(last) = first.filter(|&place| is_passed(&self[place], view, skipped))
            && inside(last)
        {
            first = self.first_behind(from, last, view, behind, sought, skipped);
        }
        if self.unit_notes.is_some() && !(view.inside && !first.is_some_and(&inside)) {
            self.look_unit(first, behind);
        }
        first
            .filter(|&place| inside(place))
            .map_or(Seen::End, |place| Seen::At {
                place,
                may_pass: view.may_pass(&self[place]),
                on: view.is_on(&self[place]),
            })
    }

    /// Goes on with [`Row::first_seen`], which has passed over all as far as `last`.
    #[inline(never)]
    fn first_behind(
        &self,
        from: Place,
        last: Place,
        view: &View,
        behind: bool,
        sought: Sought,
        skipped: u8,
    ) -> Option<Place> {
        let inside = self.inside(from, view);
        self.first_but(from, last, behind, view, sought, |place| {
            inside(place) && is_passed(&self[place], view, skipped)
        })
    }

    /// The next glyph `behind` `from`, or else before it, that the flags don't
    /// pass over, if it `fits` what a rule asks for, or else the first that does
    /// behind such as may be stepped over (S4, S5).
    #[inline(always)]
    pub fn asked_for(
        &self,
        from: Place,
        view: &View,
        behind: bool,
        sought: Sought,
        fits: impl Fn(u16) -> bool,
    ) -> Option<Place> {
        let inside = self.inside(from, view);
        let mut found = false;
        let first = self.first_but(from, from, behind, view, sought, |place| {
            let record = &self[place];
            inside(place)
                && (is_passed(record, view, 0) || {
                    found = view.is_on(record) && fits(record.glyph);
                    !found && view.may_pass(record)
                })
        });
        if self.unit_notes.is_some() && !(view.inside && !first.is_some_and(&inside)) {
            self.look_unit(first, behind);
        }
        first.filter(|_| found)
    }

    /// Notes for [`UnitNotes`] that the try at work has looked as far as `place`, or the end of the row. O(1).
    #[cold]
    #[inline(never)]
    fn look_unit(&self, place: Option<Place>, behind: bool) {
        let Some(notes) = &self.unit_notes else {
            return;
        };
        let cluster = place.map(|place| self.cluster(place));
        match behind {
            true => notes.look_ahead(cluster, self.cluster(place.unwrap_or(self.len()) - 1)),
            false => notes.look_back(cluster),
        }
    }

    /// Notes for [`UnitNotes`] that the glyphs at two places hang together (`last == len` means
    /// the end of the run). O(units between them).
    pub fn bind_unit(&mut self, first: Place, last: Place) {
        if self.unit_notes.is_none() {
            return;
        }
        let first = self.cluster(first);
        let last = (last < self.len()).then(|| self.cluster(last));
        if let Some(notes) = self.unit_notes.as_mut() {
            let unit = notes.unit(last);
            if notes.unit(Some(first)) < unit {
                notes.join(first + 1, unit);
            }
        }
    }

    /// Whether `place` is the last glyph of its unit while [`UnitNotes`] are recorded. O(1).
    #[inline(always)]
    pub fn ends_unit(&self, place: Place) -> bool {
        let Some(notes) = &self.unit_notes else {
            return false;
        };
        let behind = (place + 1 < self.len()).then(|| self.cluster(place + 1));
        notes.unit(Some(self.cluster(place))) != notes.unit(behind)
    }

    /// Notes for [`UnitNotes`] that `sums` are added between `place` and `next`, if they are of
    /// two units. O(1), or O(units between them) if separated across units.
    #[inline(always)]
    pub fn pair_unit(&mut self, place: Place, next: Place, sums: [i32; 2]) {
        if self.unit_notes.is_some() {
            self.note_pair_unit(place, next, sums);
        }
    }

    #[cold]
    #[inline(never)]
    fn note_pair_unit(&mut self, place: Place, next: Place, sums: [i32; 2]) {
        let behind = (next < self.len()).then(|| self.cluster(next));
        let own = self.cluster(place);
        let last = own == self.cluster(next - 1);
        let notes = self.unit_notes.as_mut().expect("some");
        let unit = notes.unit(Some(own));
        let next_unit = notes.unit(behind);
        if next_unit != unit {
            if next_unit > unit + 1 {
                notes.join(own + 1, next_unit);
            } else {
                notes.pair(unit, if last { Tail::Cluster } else { Tail::All }, sums);
                if sums != [0; 2] && place + 1 != next {
                    notes.join(own + 1, next_unit);
                }
            }
        }
    }

    /// Whether a place is in the syllable of `from`, if the view asks for that.
    #[inline(always)]
    fn inside(&self, from: Place, view: &View) -> impl Fn(Place) -> bool {
        let syllable = view.inside.then(|| self[from].syllable);
        move |place| syllable.is_none_or(|syllable| self[place].syllable == syllable)
    }

    /// The first glyph `behind` `from`, or else before it, that doesn't `pass`,
    /// if the row has one. The search has passed over all as far as `last`.
    /// What passes has to follow from the glyph, the one before it, `view` and
    /// `sought`. Each look is charged. Searches of one kind look at each glyph
    /// once until an edit touches it, but for [`SHORT`] ones each:
    /// O(SHORT + log rows) then.
    #[inline(always)]
    fn first_but(
        &self,
        from: Place,
        mut last: Place,
        behind: bool,
        view: &View,
        sought: Sought,
        mut passes: impl FnMut(Place) -> bool,
    ) -> Option<Place> {
        for _ in 0..SHORT {
            let place = self.beside(last, behind)?;
            self.work.pass(1);
            if !passes(place) {
                return Some(place);
            }
            last = place;
        }
        self.first_far(from, last, behind, Kind::of(view, sought), &mut passes)
    }

    /// Goes on with a search from `from` that has passed over all as far as
    /// `last`, as [`Row::first_but`].
    #[inline(never)]
    fn first_far(
        &self,
        from: Place,
        mut last: Place,
        behind: bool,
        kind: Kind,
        passes: &mut dyn FnMut(Place) -> bool,
    ) -> Option<Place> {
        self.work.charge(1);
        let mut passed = self.passed.borrow_mut();
        let rows = passed.rows(kind);
        let nearest = |slot| rows.and_then(|rows| rows.nearest(slot, behind));
        // The row that holds `last`, or the nearest ahead.
        let mut known = nearest(self.at(last));
        let end = loop {
            while let Some(row) = &known {
                let slot = self.at(last);
                let ahead = match behind {
                    true if row.contains(&slot) => {
                        last = self.glyphs_before(row.end) - 1;
                        Some(row.end)
                    }
                    false if row.contains(&slot) => {
                        last = self.glyphs_before(row.start);
                        row.start.checked_sub(1)
                    }
                    // It had only free slots left.
                    true if row.end <= slot => Some(slot),
                    false if slot < row.start => Some(slot),
                    _ => break,
                };
                known = ahead.and_then(nearest);
            }
            let Some(next) = self.beside(last, behind) else {
                break None;
            };
            self.work.pass(1);
            if !passes(next) {
                break Some(next);
            }
            last = next;
        };
        let (first, last) = match behind {
            true => (from + 1, last),
            false => (last, from - 1),
        };
        passed.keep(kind, self.at(first)..self.at(last) + 1, self.len());
        end
    }

    /// The place `behind` `place`, or else before it, if the row has it. Every search
    /// goes through here.
    #[inline(always)]
    fn beside(&self, place: Place, behind: bool) -> Option<Place> {
        let next = match behind {
            true => Some(place + 1).filter(|&next| next < self.len()),
            false => place.checked_sub(1),
        };
        if self.notes.is_some() {
            self.note(place, next, behind);
        }
        next
    }

    /// Notes that the try at work looked from `from` at the glyph at `next`, or at the
    /// end of the row, `behind` or before it. For one that stays inside a syllable the
    /// end of that is no look: it is there whatever comes next.
    #[inline(never)]
    fn note(&self, from: Place, next: Option<Place>, behind: bool) {
        let Some(notes) = &self.notes else { return };
        let ends = || next.is_none_or(|next| self[next].syllable != self[from].syllable);
        if notes.stays_inside() && ends() {
            return;
        }
        let to = match next {
            Some(place) => self.point(place),
            None if behind => self.point(self.len()),
            None => [0; 2],
        };
        notes.look(self.point(from), to);
    }

    /// Notes that a rule which began at the cluster `own` may act on the glyph at `place`,
    /// or found the end of the row there, though it took none so far, as others have left.
    /// O(bytes between them).
    pub fn moves_up(&mut self, own: u32, place: Place) {
        if place < self.len() {
            self.bind(own, self.cluster(place));
        } else {
            self.looked_at(own + 1, self.look(place));
        }
    }

    /// The place and the cluster of a glyph, as [`Notes`] count them. O(1).
    pub fn point(&self, place: Place) -> Point {
        [place as u32 + 1, self.look(place)]
    }

    /// The cluster at `place`, or behind the run, as [`Notes`] count them. O(1).
    pub fn look(&self, place: Place) -> u32 {
        match place < self.len() {
            true => self.cluster(place) + 1,
            false => self.breaks.bytes as u32 + 1,
        }
    }

    /// How far a search behind `from` looked that found `seen`.
    pub fn saw(&self, from: Place, view: &View, seen: Seen) -> Saw {
        let behind = from + 1;
        let direct = match seen {
            Seen::At { place, .. } => place == behind,
            Seen::End => {
                behind >= self.len() || view.inside && self[behind].syllable != self[from].syllable
            }
        };
        if direct { Saw::Next } else { Saw::More }
    }

    /// The glyph that a mark is put on by a subtable of type 5, if
    /// `to_ligature`, or of type 4 (A3 to A5). `covered` is the coverage of the
    /// subtable's bases or ligatures. O(log glyphs covered) for each later piece
    /// that a search looks at ([`Row::first_but`]).
    pub fn seat(
        &self,
        mark: Place,
        view: &View,
        to_ligature: bool,
        covered: &[u8],
    ) -> Option<Place> {
        let view = View {
            flags: flag::IGNORE_MARKS,
            inside: false,
            ..*view
        };
        let sought = Sought::Seat(covered.as_ptr().addr(), to_ligature);
        let seat = self.first_but(mark, mark, false, &view, sought, |place| {
            let record = &self[place];
            is_passed(record, &view, view.pass)
                || view.is_on(record) && self.goes_past(place, to_ligature, covered)
        });
        if self.unit_notes.is_some() {
            self.look_unit(seat, false);
        }
        seat.filter(|&seat| view.is_on(&self[seat]))
    }

    /// Whether a mark goes past the glyph at `place`: a later piece that isn't
    /// `covered` and, unless it goes `to_ligature`, that stands directly behind
    /// the piece with the number before its own, which is no mark (A3).
    /// O(log glyphs covered).
    fn goes_past(&self, place: Place, to_ligature: bool, covered: &[u8]) -> bool {
        let number = |record: &Record| record.is(history::PIECE).then_some(record.home.letter);
        let record = &self[place];
        let Some(before) = number(record).and_then(|number| number.checked_sub(1)) else {
            return false;
        };
        let follows = || {
            let previous = place.checked_sub(1).map(|place| &self[place]);
            previous.is_some_and(|record| !record.is_mark() && number(record) == Some(before))
        };
        self.work.ask(1);
        (to_ligature || follows()) && coverage(covered, record.glyph).is_none()
    }

    /// Turns the switches `off` off at `place`, and then `on` on.
    pub fn switch(&mut self, place: Place, off: u32, on: u32) {
        self.touch(place..place + 1);
        let switches = &mut self.record(place).switches;
        *switches = *switches & !off | on;
    }

    /// Gives the glyph at `place` another kind and rank, for a script.
    pub fn set_kind(&mut self, place: Place, kind: u8, rank: u8) {
        let record = self.record(place);
        (record.kind, record.rank) = (kind, rank);
    }

    /// Gives the glyph at `place` its rank in a script's order.
    pub fn set_rank(&mut self, place: Place, rank: u8) {
        self.record(place).rank = rank;
    }

    /// Makes `places` a syllable of a number and a type up to 15, for the cut.
    /// O(places).
    pub fn set_syllable(&mut self, places: Range<Place>, number: u8, syllable_type: u8) {
        self.types |= 1 << syllable_type;
        for record in self.rewrite(places) {
            (record.syllable, record.syllable_type) = (number, syllable_type);
        }
    }

    /// The syllable that begins at `start`, and its type. O(its glyphs).
    pub fn syllable_at(&self, start: Place) -> (Range<Place>, u8) {
        let first = &self[start];
        let others = |&place: &Place| self[place].syllable != first.syllable;
        let end = (start + 1..self.len()).find(others).unwrap_or(self.len());
        (start..end, first.syllable_type)
    }

    /// Whether a syllable was cut that has one of `types`. O(types).
    pub fn has_types(&self, types: &[u8]) -> bool {
        types.iter().any(|&its| self.types >> its & 1 != 0)
    }

    /// The records of `places` side by side, for a script to change what isn't the glyph.
    /// O(places), and as for an edit.
    pub fn rewrite(&mut self, places: Range<Place>) -> &mut [Record] {
        self.touch(places.clone());
        self.slice(places)
    }

    pub fn set_home(&mut self, place: Place, home: Home) {
        self.touch(place..place + 1);
        self.record(place).home = home;
    }

    /// The number for a new ligature: from 1, and again from 1 after 65.535.
    pub fn number_ligature(&mut self) -> u16 {
        self.ligatures = self.ligatures.checked_add(1).unwrap_or(1);
        self.ligatures
    }

    /// Takes [`history::REPLACED`] from `places`, so that a script can ask what
    /// the next lookups replace. O(places).
    pub fn forget_replaced(&mut self, places: Range<Place>) {
        for record in self.slice(places) {
            record.history &= !history::REPLACED;
        }
    }

    /// Flags what a rule that applies takes in, from the glyph `from` through
    /// `to`, or the last one if the row ends before (C5). Call it before the
    /// rule's first edit.
    pub fn took(&mut self, from: Place, to: Place) {
        // What comes there in another run is flagged, though nothing looks at it.
        if to >= self.len() {
            self.looked(from, to);
        }
        self.flag(from..self.len().min(to + 1));
    }

    /// Says that a break within `places` is unsafe. O(1).
    pub fn flag(&mut self, places: Range<Place>) {
        if places.len() > 1 {
            self.forbid(self.cluster(places.start), self.cluster(places.end - 1));
        }
    }

    /// Says that a break between two clusters, before the higher one too, is
    /// unsafe. O(1).
    pub fn forbid(&mut self, one: u32, other: u32) {
        self.breaks.forbid(one, other);
    }

    /// As [`Row::flag`], but for what the letters on both sides decide between
    /// them, whatever rule comes. O(1).
    pub fn flag_letters(&mut self, places: Range<Place>) {
        if places.len() > 1 {
            let ends = [places.start, places.end - 1].map(|place| self.cluster(place));
            let notes = self.notes.as_deref_mut().map(|notes| &mut notes.flags);
            let breaks = notes.unwrap_or(&mut self.breaks);
            breaks.forbid(ends[0], ends[1]);
        }
    }

    /// Flags what `flags` does too. O(clusters).
    pub fn flag_all(&mut self, flags: &Breaks) {
        self.breaks.add(flags);
    }

    pub fn breaks(&self) -> &Breaks {
        &self.breaks
    }

    /// Notes that what became of the glyph at `place` was decided by those as far
    /// as `last`, if the run is learnt from. O(1).
    pub fn looked(&mut self, place: Place, last: Place) {
        let [from, to] = [place, last].map(|place| self.look(place));
        self.looked_at(from, to);
    }

    /// As [`Row::looked`], from one cluster to another, both counted from 1.
    pub fn looked_at(&mut self, from: u32, to: u32) {
        if let Some(notes) = &mut self.notes {
            notes.look_at(from, to);
        }
    }

    /// Notes that the glyph at `place` looks at the next one, if the run is learnt
    /// from. O(1).
    #[inline(never)]
    pub fn looks_behind(&mut self, place: Place) {
        let [own, next] = [place, place + 1].map(|place| self.look(place));
        if let Some(notes) = &mut self.notes {
            notes.cross(own, next, [1, 0]);
        }
    }

    /// Notes that the glyphs between two clusters come out together, if the run
    /// is learnt from. O(1).
    pub fn bind(&mut self, one: u32, other: u32) {
        if let Some(notes) = &mut self.notes {
            notes.joins.forbid(one, other);
        }
    }

    /// Where a break is unsafe. O(clusters).
    pub fn unsafe_breaks(&mut self) -> Unsafe {
        take(&mut self.breaks).end()
    }

    /// Whether a break is unsafe before the cluster of each glyph.
    #[cfg(test)]
    pub fn flags(&self) -> Vec<bool> {
        let breaks = self.breaks.clone().end();
        let flag = |place| breaks.before(self.cluster(place));
        (0..self.len()).map(flag).collect()
    }

    /// The cluster of the glyph at `place`.
    pub fn cluster(&self, place: Place) -> u32 {
        match self.sunk.places.contains(&place) {
            true => self.sunk.cluster,
            false => self[place].cluster,
        }
    }

    /// Joins `places`: all take the lowest cluster there, with the glyphs beside
    /// them that share that of the first or the last one (C1). O(places +
    /// glyphs whose cluster falls), but of those before `places` only the ones
    /// that haven't sunk yet.
    pub fn one_cluster(&mut self, places: Range<Place>) {
        if places.len() < 2 {
            return;
        }
        self.edit(places.len());
        self.settle(places.start);
        let Some(lowest) = self.lowest(places.clone()) else {
            return;
        };
        let behind = self.sharing_behind(places.end - 1, lowest);
        self.sink(places.start, lowest);
        self.lower(places.start..behind, lowest);
    }

    /// The lowest cluster of `places`. O(places).
    fn lowest(&self, places: Range<Place>) -> Option<u32> {
        places.map(|place| self[place].cluster).min()
    }

    /// Lowers the glyphs before `place` that share the cluster of the one there,
    /// as [`Row::lower`], but has [`Row::settle`] write it. O(those of them that
    /// haven't sunk yet).
    fn sink(&mut self, place: Place, cluster: u32) {
        let own = self[place].cluster;
        if own <= cluster {
            return;
        }
        let mut start = place;
        while start > self.sunk.places.end && self[start - 1].cluster == own {
            start -= 1;
        }
        self.work.pass((place - start) as u64);
        if start == self.sunk.places.end && self.sunk.cluster == own {
            start = self.sunk.places.start;
        } else {
            self.settle(0);
        }
        self.sunk = Sunk {
            places: start..place,
            cluster,
        };
    }

    /// Writes the clusters of the sunk glyphs from `place` on. Before an edit
    /// there, or a look at the records. O(those).
    #[inline]
    fn settle(&mut self, place: Place) {
        if place < self.sunk.places.end {
            self.settle_some(place);
        }
    }

    #[cold]
    #[inline(never)]
    fn settle_some(&mut self, place: Place) {
        let sunk = take(&mut self.sunk);
        let start = sunk.places.start;
        self.lower(place.max(start)..sunk.places.end, sunk.cluster);
        if start < place {
            self.sunk = Sunk {
                places: start..place,
                ..sunk
            };
        }
    }

    /// Behind which glyph the unbroken row of those ends that share the cluster of
    /// the one at `place`, or behind `place` if that is `lowest` already.
    /// O(that row).
    fn sharing_behind(&self, mut place: Place, lowest: u32) -> Place {
        let cluster = self[place].cluster;
        place += 1;
        while cluster > lowest && place < self.len() && self[place].cluster == cluster {
            place += 1;
        }
        place
    }

    /// Lowers the clusters of `places` to `cluster`. O(places).
    fn lower(&mut self, places: Range<Place>, cluster: u32) {
        self.work.pass(places.len() as u64);
        for place in places {
            let own = &mut self.record(place).cluster;
            *own = cluster.min(*own);
        }
    }

    /// Puts `glyph` at `place`, as a lookup of `GSUB` that replaces one glyph by
    /// one.
    pub fn change(&mut self, place: Place, glyph: u16) {
        self.work.ask(1);
        self.replace(place, glyph, self[place].class);
    }

    /// Puts `glyph` at `place`, as `morx` does: what is hidden stays so (D4 of
    /// `apple.md`).
    pub fn set_glyph(&mut self, place: Place, glyph: u16) {
        self.edit(1);
        self.write(place, glyph, self[place].class);
    }

    /// Marks `places` for leaving once `morx` is done (D3 of `apple.md`).
    /// O(places).
    pub fn mark_deleted(&mut self, places: Range<Place>) {
        self.touch(places.clone());
        for place in places {
            self.record(place).hidden |= hidden::DELETED;
        }
    }

    /// Puts `glyphs` in the place of the one at `place`: none deletes it, one is
    /// as [`Row::change`], and several are its pieces (R4, A3, L10). False if
    /// the run may not grow so far, and then nothing has changed.
    /// O(glyphs) in a pass.
    pub fn split(&mut self, place: Place, glyphs: impl ExactSizeIterator<Item = u16>) -> bool {
        self.settle(place);
        let old = self[place];
        let class = match u16::from(old.class) {
            glyph_class::LIGATURE => glyph_class::BASE as u8,
            _ => old.class,
        };
        match glyphs.len() {
            0 => self.delete(place..place + 1),
            1 => glyphs.for_each(|glyph| self.change(place, glyph)),
            count if !self.open(place + 1, count - 1) => return false,
            _ => {
                for (number, glyph) in glyphs.enumerate() {
                    *self.record(place + number) = old;
                    let piece = self.replace(place + number, glyph, class);
                    piece.history |= history::PIECE;
                    if old.home.ligature == 0 {
                        piece.home.letter = number.min(255) as u8;
                    }
                }
            }
        }
        true
    }

    /// Makes the glyphs at `taken`, two or more and in order, one: `glyph`, in
    /// the place of the first (L1). `class` is for a font without glyph classes.
    /// O(from the first to the last + glyphs whose cluster falls).
    pub fn join(&mut self, taken: &[Place], glyph: u16, class: u8, home: Home) {
        let [first, rest @ ..] = taken else {
            return;
        };
        let last = rest.last().unwrap_or(first);
        self.one_cluster(*first..last + 1);
        let ligature = self.replace(*first, glyph, class);
        ligature.home = home;
        ligature.advance = UNKNOWN;
        ligature.history |= history::FROM_LIGATURE;
        ligature.history &= !(history::PIECE | history::SPACE);
        for (gone, place) in rest.iter().enumerate() {
            self.close(place - gone..place - gone + 1);
        }
    }

    /// Takes `places` out, one after the other, and hands their clusters on
    /// (C2). O(places + glyphs whose cluster falls), so take out side by side
    /// what stands so.
    pub fn delete(&mut self, places: Range<Place>) {
        self.edit(places.len());
        self.settle(places.start.saturating_sub(1));
        if places.start > 0 {
            if let Some(notes) = &self.unit_notes {
                notes.look_back(Some(self.cluster(places.start - 1)));
            }
            let mut cluster = self[places.start - 1].cluster;
            for place in places.clone() {
                let gone = self[place].cluster;
                if place + 1 == self.len() || self[place + 1].cluster != gone {
                    cluster = cluster.min(gone);
                }
            }
            self.sink(places.start - 1, cluster);
            self.lower(places.start - 1..places.start, cluster);
        } else if places.end < self.len() {
            let lowest = self.lowest(places.clone()).unwrap_or(u32::MAX);
            let to = self.sharing_behind(places.end, lowest);
            self.lower(places.end..to, lowest);
            self.notes.iter_mut().for_each(|notes| notes.ends[0] = true);
            if let Some(notes) = &self.unit_notes {
                notes.look_back(None);
            }
        } else if !places.is_empty()
            && let Some(notes) = &self.unit_notes
        {
            // Deleting the whole start of a run hands its cluster to whatever follows it.
            notes.look_back(None);
            notes.look_ahead(None, self.cluster(places.end - 1));
        }
        self.close(places);
    }

    /// Puts `glyphs` before the one at `place`, in all else copies of the one at
    /// `like`, as `morx` does (MI1 of `apple.md`). False as [`Row::split`].
    /// O(glyphs) in a pass.
    pub fn insert(
        &mut self,
        place: Place,
        like: Place,
        glyphs: impl ExactSizeIterator<Item = u16>,
    ) -> bool {
        self.settle(place.min(like));
        let like = self[like];
        let opened = self.open(place, glyphs.len());
        if opened {
            for (i, glyph) in glyphs.enumerate() {
                *self.record(place + i) = like;
                self.write(place + i, glyph, like.class);
            }
        }
        opened
    }

    /// Puts the dotted circle of a broken syllable before the glyph at `place`,
    /// in the cluster and with the features of the one at `first`. It has no
    /// class, whatever `GDEF` says. False as [`Row::split`]. O(1) in a pass.
    pub fn insert_circle(&mut self, place: Place, first: Place, glyph: u16) -> bool {
        self.settle(place.min(first));
        let first = self[first];
        let opened = self.open(place, 1);
        if opened {
            *self.record(place) = Record {
                character: '\u{25CC}',
                cluster: first.cluster,
                switches: first.switches,
                advance: UNKNOWN,
                glyph,
                syllable: first.syllable,
                syllable_type: first.syllable_type,
                history: history::CIRCLE,
                ..Record::default()
            };
            self.hold(glyph);
        }
        opened
    }

    /// Sorts `places` by rank, equal ones as they stand. The clusters go along:
    /// join what this mixes. O(p log p) for p places.
    pub fn arrange(&mut self, places: Range<Place>) {
        self.edit(places.len());
        self.touch(places.clone());
        self.slice(places).sort_by_key(|record| record.rank);
    }

    /// Moves the first `count` of `places` behind the others. All that they
    /// cross joins, and so do they. O(places + glyphs whose cluster falls).
    pub fn rotate(&mut self, places: Range<Place>, count: usize) {
        if count > 0 && count < places.len() {
            self.one_cluster(places.clone());
            self.slide(places, count);
        }
    }

    /// Moves the first `count` of `places` behind the others. The clusters go
    /// along, as in [`Row::arrange`]. O(places).
    pub fn slide(&mut self, places: Range<Place>, count: usize) {
        self.edit(places.len());
        self.touch(places.clone());
        self.slice(places).rotate_left(count);
    }

    /// Puts the glyphs of the places `order` in that order from `start` on, where
    /// they all stood in another. The clusters go along, as in [`Row::arrange`].
    /// O(order).
    pub fn reorder(&mut self, start: Place, order: &VecDeque<Place>) {
        let places = start..start + order.len();
        self.edit(places.len());
        self.settle(start);
        self.touch(places.clone());
        let ordered: Vec<Record> = order.iter().map(|&place| self[place]).collect();
        for (place, record) in places.zip(ordered) {
            *self.record(place) = record;
        }
    }

    /// Turns `places` round. The clusters go along, as in [`Row::arrange`].
    /// O(places).
    pub fn reverse(&mut self, places: Range<Place>) {
        self.edit(places.len());
        self.touch(places.clone());
        self.slice(places).reverse();
    }

    /// Turns the row round, for the order of the page. O(glyphs).
    pub fn turn(&mut self) {
        self.reverse(0..self.len());
    }

    /// Forgets what searches have passed over, once a lookup is done: those of the
    /// next mostly look for something else, and an edit has to go through all their
    /// kinds.
    pub fn forget_passed(&mut self) {
        let passed = self.passed.get_mut();
        if !passed.is_empty() {
            passed.clear();
        }
    }

    /// Has the glyphs of `places` asked again: by the marks with the one before
    /// them, as what may act on a glyph depends on the next one too, and by searches
    /// with the one behind them, whose neighbour is another now. O(places), and
    /// O(kinds of search × log rows), charged.
    fn touch(&mut self, places: Range<Place>) {
        if !self.passed.get_mut().is_empty() {
            self.cut(self.at(places.start)..self.at(places.end) + 1);
        }
        if !self.marks.is_empty() {
            for place in places.start.saturating_sub(1)..places.end {
                let at = self.at(place);
                self.marks[at] = ASK;
            }
        }
        self.changed = true;
    }

    /// Cuts `slots` out of the rows that searches have passed over.
    fn cut(&mut self, slots: Range<Slot>) {
        self.work.charge(self.passed.get_mut().cut(slots));
    }

    /// Charges an edit of `records`.
    fn edit(&self, records: usize) {
        self.work.ask(records);
    }

    /// Writes `glyph` at `place` for a lookup of `GSUB`. In a font without glyph
    /// classes it has `class` (G4). O(log classes).
    fn replace(&mut self, place: Place, glyph: u16, class: u8) -> &mut Record {
        let record = self.write(place, glyph, class);
        record.hidden = 0;
        record.history |= history::REPLACED;
        record
    }

    /// Writes `glyph` at `place`, and all that goes with it. O(log classes).
    fn write(&mut self, place: Place, glyph: u16, class: u8) -> &mut Record {
        self.touch(place..place + 1);
        self.hold(glyph);
        let at = self.at(place);
        let (gdef, record) = (&self.gdef, &mut self.records[at]);
        record.glyph = glyph;
        record.classify(gdef, class);
        if !record.is(history::SPACE) {
            record.advance = UNKNOWN;
        }
        record.sum = 0;
        record.history &= !(history::AS_READ | history::CIRCLE | history::INERT);
        record
    }

    /// Opens `count` places before the glyph at `place`, to be written at once.
    /// False if the run may not grow so far. O(count + records moved).
    fn open(&mut self, place: Place, count: usize) -> bool {
        if !self.work.allows(self.len() + count) {
            return false;
        }
        self.edit(count);
        self.shift(place);
        if self.room < count {
            // Half of what is moved, so that a pass which splits and splits
            // moves no more records than it makes.
            let rest = place + self.room..self.records.len();
            let more = (count - self.room).max(rest.len() / 2);
            self.records.resize(rest.end + more, Record::default());
            self.records.copy_within(rest.clone(), rest.start + more);
            if !self.marks.is_empty() {
                self.marks.resize(rest.end + more, ASK);
                self.marks.copy_within(rest.clone(), rest.start + more);
            }
            self.work.pass(rest.len() as u64);
            self.passed.get_mut().clear();
            self.room += more;
        }
        self.gap += count;
        self.room -= count;
        self.touch(place..place + count);
        true
    }

    /// Gives `places` to the gap. O(records moved).
    fn close(&mut self, places: Range<Place>) {
        self.shift(places.start);
        self.room += places.len();
        self.touch(places.start..places.start);
    }

    /// Moves the gap before the glyph at `place`. O(records between).
    fn shift(&mut self, place: Place) {
        if self.room > 0 && place != self.gap {
            let (from, to) = match place < self.gap {
                true => (place..self.gap, place + self.room),
                false => (self.gap + self.room..place + self.room, self.gap),
            };
            self.work.pass(from.len() as u64);
            self.cut(to..to + from.len());
            self.records.copy_within(from.clone(), to);
            if !self.marks.is_empty() {
                self.marks.copy_within(from, to);
            }
        }
        self.gap = place;
    }

    /// The records of `places` side by side. O(1), or O(places) if the gap lies
    /// among them, and O(those that settle).
    #[inline]
    pub fn slice(&mut self, places: Range<Place>) -> &mut [Record] {
        self.settle(places.start);
        if places.start < self.gap && self.gap < places.end {
            self.shift(places.end);
        }
        let start = self.at(places.start);
        &mut self.records[start..start + places.len()]
    }

    fn record(&mut self, place: Place) -> &mut Record {
        let at = self.at(place);
        &mut self.records[at]
    }

    /// How many glyphs stand before `slot`.
    fn glyphs_before(&self, slot: Slot) -> usize {
        slot.min(self.gap).max(slot.saturating_sub(self.room))
    }

    /// Where in `records` the glyph at `place` stands.
    fn at(&self, place: Place) -> Slot {
        if place < self.gap {
            place
        } else {
            place + self.room
        }
    }
}

impl Index<Place> for Row<'_> {
    type Output = Record;

    fn index(&self, place: Place) -> &Record {
        &self.records[self.at(place)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::layout::flag;
    use crate::tables::layout::tests::{classes2, coverage1};
    use crate::tables::tests::Bytes;

    const BASE: u8 = glyph_class::BASE as u8;
    const LIGATURE: u8 = glyph_class::LIGATURE as u8;
    const MARK: u8 = glyph_class::MARK as u8;

    /// Sees everything and steps over what `pass` says.
    fn view(flags: u16, pass: u8) -> View<'static> {
        View {
            flags,
            marks: None,
            pass,
            inside: false,
            switches: 0,
        }
    }

    /// A row of one record for each byte of `text`, with that byte as its glyph
    /// and character, its place as its cluster, and a class: marks are m to p,
    /// L is a ligature, digits have none, and all else is a base. A `+` is a ZWJ
    /// without a class.
    fn records(text: &str) -> Vec<Record> {
        let record = |(place, byte): (usize, u8)| Record {
            character: byte.into(),
            cluster: place as u32,
            advance: 500,
            glyph: byte.into(),
            class: match byte {
                b'm'..=b'p' => MARK,
                b'L' => LIGATURE,
                b'0'..=b'9' | b'+' => 0,
                _ => BASE,
            },
            hidden: if byte == b'+' { hidden::ZWJ } else { 0 },
            history: history::AS_READ | history::INERT,
            ..Record::default()
        };
        text.bytes().enumerate().map(record).collect()
    }

    /// `records` with the gap before `gap`, of `room` places. Each is marked with
    /// its place.
    fn with_gap<'a>(records: &[Record], gap: Place, room: usize, work: &'a Work) -> Row<'a> {
        let mut row = Row::new(Gdef::default(), work);
        for (place, &record) in records.iter().enumerate() {
            if place == gap {
                row.records.resize(gap + room, Record::default());
                row.marks.resize(gap + room, ASK);
            }
            row.push(record);
        }
        row.records.resize(records.len() + room, Record::default());
        row.marks.resize(records.len() + room, ASK);
        (row.gap, row.room) = (gap, room);
        (0..records.len()).for_each(|place| row.mark(place, place as u64, 0));
        row
    }

    #[test]
    fn finds_the_next_glyph_with_a_mark_on_both_sides_of_the_gap() {
        let (work, records) = (Work::of_run(40), records(&"a".repeat(40)));
        for gap in [0, 3, 8, 21, 40] {
            // The mark of each glyph is its place.
            let row = with_gap(&records, gap, 5, &work);
            for entries in [1, 1 << 3, 1 << 5, 1 << 6, 1 << 4 | 1 << 2] {
                for from in 0..=40 {
                    let marked = |place: &Place| *place as u64 & entries != 0;
                    let next = (from..40).find(marked).unwrap_or(40);
                    assert_eq!(row.next_marked(from, entries), next, "{gap} {from}");
                }
            }
        }
    }

    /// Checks that `row`, made of `records` by [`with_gap`] and then edited, has
    /// left no mark on a glyph for which it may be another now. Whose marks are
    /// left.
    fn left(records: &[Record], row: &Row) -> Vec<u64> {
        let says = |record: &Record| {
            let circle = record.is(history::CIRCLE);
            let Record {
                glyph,
                switches,
                syllable,
                hidden,
                ..
            } = *record;
            (glyph, switches, syllable, hidden, circle)
        };
        let pair =
            |records: &[Record], place| [place, place + 1].map(|at| records.get(at).map(says));
        let mut left = Vec::new();
        for place in 0..row.len() {
            let mark = row.mark_at(place);
            if mark != ASK {
                assert_eq!(
                    pair(&all(row), place),
                    pair(records, mark as usize),
                    "{records:?}"
                );
                left.push(mark);
            }
        }
        left
    }

    fn row<'a>(text: &str, work: &'a Work) -> Row<'a> {
        with_gap(&records(text), 0, 0, work)
    }

    fn all(row: &Row) -> Vec<Record> {
        let record = |place| {
            let mut record = row[place];
            if row.sunk.places.contains(&place) {
                record.cluster = record.cluster.min(row.sunk.cluster);
            }
            assert_eq!(record.cluster, row.cluster(place));
            record
        };
        (0..row.len()).map(record).collect()
    }

    /// Glyphs with their clusters, and `!` where a break is unsafe.
    fn shown(row: &Row) -> String {
        let one = |(r, flag): (Record, bool)| {
            let flag = if flag { "!" } else { "" };
            format!("{}{}{flag}", char::from(r.glyph as u8), r.cluster)
        };
        all(row)
            .into_iter()
            .zip(row.flags())
            .map(one)
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn at(place: Place) -> Seen {
        Seen::At {
            place,
            may_pass: false,
            on: true,
        }
    }

    #[test]
    fn the_row_lends_what_was_written() {
        let work = Work::of_run(3);
        let mut row = Row::new(Gdef::default(), &work);
        for character in ['a', 'b', 'c'] {
            row.push(Record {
                character,
                switches: 0b0011,
                ..Record::default()
            });
        }
        row.switch(1, 0b0001, 0b0100);
        row.set_kind(1, 5, 6);
        row.set_syllable(1..3, 255, 2);
        assert_eq!((row.len(), row[1].character), (3, 'b'));
        assert_eq!((row[1].switches, row[2].switches), (0b0110, 0b0011));
        assert_eq!((row[1].kind, row[1].rank, row[2].kind), (5, 6, 0));
        let syllables = [0, 1, 2].map(|i| (row[i].syllable, row[i].syllable_type));
        assert_eq!(syllables, [(0, 0), (255, 2), (255, 2)]);
        row.change(1, 9);
        row.change(2, 9);
        row.forget_replaced(0..2);
        assert!(!row[1].is(history::REPLACED) && row[2].is(history::REPLACED));
        assert_eq!((row.number_ligature(), row.number_ligature()), (1, 2));
        row.ligatures = u16::MAX;
        assert_eq!(row.number_ligature(), 1);
    }

    #[test]
    fn neighbours_are_the_next_that_the_flags_leave() {
        let work = Work::of_run(9);
        let row = row("amLnb", &work);
        let marks = view(flag::IGNORE_MARKS, 0);
        // S2.
        assert_eq!(row.next(0, &marks), at(2));
        assert_eq!((row.next(2, &marks), row.before(2, &marks)), (at(4), at(0)));
        assert_eq!(
            (row.next(4, &marks), row.before(0, &marks)),
            (Seen::End, Seen::End)
        );
        assert_eq!(
            (row.next(0, &view(0, 0)), row.before(4, &view(0, 0))),
            (at(1), at(3))
        );
        let only_marks = view(flag::IGNORE_BASE_GLYPHS | flag::IGNORE_LIGATURES, 0);
        assert_eq!(
            (row.next(3, &only_marks), row.before(3, &only_marks)),
            (Seen::End, at(1))
        );
        // Marks of another attachment class than 7.
        assert_eq!(row.next(0, &view(7 << 8, 0)), at(2));
    }

    #[test]
    fn a_hidden_neighbour_and_one_without_the_feature_are_told_of() {
        let work = Work::of_run(9);
        let mut row = row("a+b", &work);
        row.switch(2, 0, 0b10);
        let mut view = view(0, hidden::ZWJ);
        view.switches = 0b10;
        // S5, S4: the caller decides whether it takes them.
        let of = |place, may_pass, on| Seen::At {
            place,
            may_pass,
            on,
        };
        assert_eq!(row.next(0, &view), of(1, true, false));
        assert_eq!(row.next(1, &view), of(2, false, true));
        assert_eq!(row.before(1, &view), of(0, false, false));
        view.pass = hidden::ZWNJ;
        assert_eq!(row.next(0, &view), of(1, false, false));
    }

    #[test]
    fn where_nothing_is_asked_for_hidden_glyphs_are_passed_over_too() {
        let work = Work::of_run(9);
        let row = row("a+m+b+", &work);
        let marks = view(flag::IGNORE_MARKS, hidden::ZWJ);
        let behind = [0, 1, 4].map(|from| row.nearest_behind(from, &marks));
        assert_eq!(behind, [at(4), at(4), Seen::End]);
        let before = [5, 4, 0].map(|from| row.nearest_before(from, &marks));
        assert_eq!(before, [at(4), at(0), Seen::End]);
        assert_eq!(row.nearest_behind(2, &view(0, 0)), at(3));
    }

    #[test]
    fn a_search_tells_whether_it_looked_past_the_next_glyph() {
        let work = Work::of_run(9);
        let mut row = row("abmcm", &work);
        row.set_syllable(3..5, 1, 1);
        let mut marks = view(flag::IGNORE_MARKS, 0);
        let saw = |view: &View| {
            [0, 1, 2, 3, 4].map(|from| row.saw(from, view, row.next(from, view)) == Saw::Next)
        };
        assert_eq!(saw(&marks), [true, false, true, false, true]);
        marks.inside = true;
        assert_eq!(saw(&marks), [true, false, true, false, true]);
        assert_eq!(row.next(2, &marks), Seen::End);
    }

    #[test]
    fn a_search_looks_once_at_the_glyphs_of_a_long_row() {
        let work = Work::of_run(99);
        let looks = |search: &mut dyn FnMut() -> Seen, found: Place| {
            let before = work.left();
            assert_eq!(search(), at(found));
            before - work.left()
        };
        let mut row = row(&format!("a{}bc", "+".repeat(60)), &work);
        let all = view(0, hidden::ZWJ);
        // A unit for the rows known, and a look at each glyph and the one found.
        assert_eq!(looks(&mut || row.nearest_behind(0, &all), 61), 16 + 61);
        let short = 16 + SHORT as u64 + 2;
        for from in [0, 1, 40] {
            assert_eq!(looks(&mut || row.nearest_behind(from, &all), 61), short);
        }
        assert_eq!(looks(&mut || row.nearest_before(61, &all), 0), short);
        // Another view passes over other glyphs, and the two may take turns.
        let marks = view(flag::IGNORE_MARKS, hidden::ZWJ);
        assert_eq!(looks(&mut || row.nearest_before(61, &marks), 0), 16 + 61);
        assert_eq!(looks(&mut || row.nearest_behind(0, &all), 61), short);
        assert_eq!(looks(&mut || row.nearest_behind(0, &marks), 61), short);
        // An edit leaves the glyphs behind it as they are known, wherever they
        // move.
        row.delete(20..21);
        assert_eq!(looks(&mut || row.nearest_behind(20, &all), 60), short);
        assert!(row.split(20, [1, 2].into_iter()));
        assert_eq!(looks(&mut || row.nearest_behind(21, &all), 61), short);
        // They are glyphs of their own now, and nothing passes over those.
        assert_eq!(looks(&mut || row.nearest_before(61, &all), 21), short);
        assert_eq!(looks(&mut || row.nearest_behind(0, &all), 20), short);
        row.forget_passed();
        assert_eq!(looks(&mut || row.nearest_behind(21, &all), 61), 16 + 40);
    }

    #[test]
    fn a_row_holds_its_glyphs_and_those_of_its_edits() {
        let work = Work::of_run(99);
        let mut row = row("abc", &work);
        let held = |row: &mut Row| -> Vec<u16> {
            let held = |glyph: &u16| row.may_hold(&Sieve::of(std::iter::once(*glyph)));
            (0..256).filter(held).collect()
        };
        assert_eq!(held(&mut row), [97, 98, 99]);
        row.change(1, 1);
        assert!(row.split(1, [2, 3].into_iter()));
        assert!(row.insert(1, 1, [4].into_iter()));
        assert!(row.insert_circle(1, 1, 5));
        row.join(&[1, 2], 6, 0, Home::default());
        assert_eq!(held(&mut row), [1, 2, 3, 4, 5, 6, 97, 98, 99]);
        row.push(Record {
            glyph: 98,
            ..row[0]
        });
        assert_eq!(held(&mut row), [2, 3, 6, 97, 98, 99]);
    }

    #[test]
    fn a_search_sees_what_an_edit_moves_or_makes_a_seat() {
        let work = Work::of_run(99);
        let all = view(0, hidden::ZWJ);
        // More glyphs than there is room for move all those behind them.
        let joiners = |count| "+".repeat(count);
        let mut long = row(&format!("a{}b{}c", joiners(20), joiners(30)), &work);
        assert_eq!(long.nearest_behind(0, &all), at(21));
        assert_eq!(long.nearest_behind(21, &all), at(52));
        assert!(long.split(0, [1; 9].into_iter()));
        for from in 8..60 {
            let next = if from < 29 { 29 } else { 60 };
            assert_eq!(long.nearest_behind(from, &all), at(next), "{from}");
        }
        // A mark goes past the second piece of a letter, but not past the first.
        let mut pieces = row(&format!("wx{}m", joiners(20)), &work);
        number_pieces(&mut pieces, &format!("01{}", ".".repeat(21)));
        assert_eq!(pieces.seat(22, &all, false, &[]), Some(0));
        pieces.set_home(1, Home::default());
        assert_eq!(pieces.seat(22, &all, false, &[]), Some(1));
    }

    #[test]
    fn what_searches_know_is_true_in_every_syllable() {
        let work = Work::of_run(99);
        let mut row = row(&format!("a{}b", "+".repeat(40)), &work);
        let mut all = view(0, hidden::ZWJ);
        assert_eq!(row.nearest_behind(0, &all), at(41));
        row.set_syllable(0..20, 1, 0);
        row.set_syllable(20..42, 2, 0);
        all.inside = true;
        for _ in 0..2 {
            assert_eq!(row.nearest_behind(0, &all), Seen::End);
            assert_eq!(row.nearest_behind(20, &all), at(41));
            assert_eq!(row.nearest_before(41, &all), Seen::End);
            assert_eq!(row.nearest_before(19, &all), at(0));
        }
        // Not where the syllables are others.
        row.set_syllable(0..42, 1, 0);
        assert_eq!(row.nearest_behind(0, &all), at(41));
    }

    #[test]
    fn a_match_that_keeps_to_syllables_ends_at_the_next_one() {
        let work = Work::of_run(9);
        let mut row = row("abmc", &work);
        row.set_syllable(0..2, 255, 1);
        row.set_syllable(2..4, 0, 1);
        // S7: a glyph that is passed over ends it too.
        let mut view = view(flag::IGNORE_MARKS, 0);
        assert_eq!((row.next(1, &view), row.before(3, &view)), (at(3), at(1)));
        view.inside = true;
        assert_eq!((row.next(0, &view), row.next(1, &view)), (at(1), Seen::End));
        assert_eq!(
            (row.before(1, &view), row.before(3, &view)),
            (at(0), Seen::End)
        );
    }

    /// `row` with the pieces that `numbers` names, `.` for what is none.
    fn number_pieces(row: &mut Row, numbers: &str) {
        for (place, number) in numbers.bytes().enumerate() {
            if number != b'.' {
                let record = row.record(place);
                record.history |= history::PIECE;
                record.home.letter = number - b'0';
            }
        }
    }

    #[test]
    fn a_mark_is_put_on_the_nearest_glyph_that_no_rule_steps_over() {
        // Text, numbers of pieces, glyphs that the subtable covers beside the
        // first pieces; the seats that types 4 and 5 find for the last glyph.
        for (text, pieces, covered, base, ligature) in [
            // A5: marks and hidden characters, and nothing else.
            ("abm", "...", "", Some(1), Some(1)),
            ("anm", "...", "", Some(0), Some(0)),
            ("a+m", "...", "", Some(0), Some(0)),
            ("nm", "..", "", None, None),
            ("m", ".", "", None, None),
            ("a1m", "...", "", Some(1), Some(1)),
            // A3: later pieces side by side, and all others.
            ("xyzm", "012.", "", Some(0), Some(0)),
            ("xyzm", "012.", "y", Some(1), Some(1)),
            ("xnym", "0.1.", "", Some(2), Some(0)),
            ("xnym", "012.", "", Some(2), Some(0)),
            ("axym", "..1.", "", Some(2), Some(1)),
            ("xym", ".1.", "", Some(1), Some(0)),
            // Of a piece that was split again: 0, 0, 1 and 0, 1, 1.
            ("xyzm", "001.", "", Some(1), Some(1)),
            ("xyzm", "011.", "", Some(2), Some(0)),
            // Of a ligature, and at home at its second letter.
            ("xyzm", "000.", "", Some(2), Some(2)),
            ("Lxym", ".22.", "", Some(2), Some(0)),
        ] {
            let work = Work::of_run(9);
            let mut row = row(text, &work);
            number_pieces(&mut row, pieces);
            let covered = coverage1(&covered.bytes().map(u16::from).collect::<Vec<_>>());
            let mark = row.len() - 1;
            // The flags count for nothing (A5).
            for flags in [0, flag::WHOLE_CLASSES] {
                let view = view(flags, hidden::ZWJ);
                let seats = [false, true].map(|kind| row.seat(mark, &view, kind, &covered));
                assert_eq!(seats, [base, ligature], "{text} {pieces} {covered:?}");
            }
        }
    }

    #[test]
    fn a_glyph_that_may_not_be_stepped_over_is_the_seat() {
        let work = Work::of_run(9);
        let mut row = row("a+nm", &work);
        // S5: under `mark` a ZWJ, but not one that `GDEF` calls a mark.
        assert_eq!(row.seat(3, &view(0, hidden::OTHER), false, &[]), Some(1));
        assert_eq!(row.seat(3, &view(0, hidden::ZWJ), false, &[]), Some(0));
        assert_eq!(row.seat(3, &view(0, hidden::OTHER), false, &[]), Some(1));
        row.edit(0);
        row.record(1).class = MARK;
        assert_eq!(row.seat(3, &view(0, hidden::OTHER), false, &[]), Some(0));
    }

    #[test]
    fn a_glyph_without_the_feature_ends_the_search_for_a_seat() {
        let work = Work::of_run(9);
        let mut row = row("xy+nm", &work);
        number_pieces(&mut row, "01...");
        let mut view = view(0, hidden::ZWJ);
        view.switches = 1;
        row.switch(0, 0, 1);
        // A5: the later piece ends it, the hidden glyph and the mark don't.
        assert_eq!(row.seat(4, &view, true, &[]), None);
        row.switch(1, 0, 1);
        assert_eq!(row.seat(4, &view, true, &[]), Some(0));
        row.switch(0, 1, 0);
        assert_eq!(row.seat(4, &view, true, &[]), None);
    }

    #[test]
    fn joining_takes_in_the_clusters_at_both_ends() {
        let of = |clusters: [u32; 6], places: Range<Place>| {
            let work = Work::of_run(9);
            let mut row = row("abcdef", &work);
            for (place, cluster) in clusters.into_iter().enumerate() {
                row.record(place).cluster = cluster;
            }
            row.one_cluster(places);
            shown(&row)
        };
        // C1.
        assert_eq!(of([0, 1, 2, 2, 2, 3], 1..3), "a0 b1 c1 d1 e1 f3");
        assert_eq!(of([3, 2, 2, 2, 1, 0], 3..5), "a3 b1 c1 d1 e1 f0");
        // The first has the lowest already, so nothing before it changes.
        assert_eq!(of([1, 1, 2, 3, 3, 3], 1..4), "a1 b1 c1 d1 e1 f1");
        assert_eq!(of([0, 1, 1, 1, 1, 2], 2..4), "a0 b1 c1 d1 e1 f2");
        assert_eq!(of([0, 1, 2, 3, 4, 5], 2..2), "a0 b1 c2 d3 e4 f5");
        // Signs that a script moved lie out of order until it joins them.
        assert_eq!(of([4, 6, 2, 6, 6, 7], 1..4), "a4 b2 c2 d2 e2 f7");
    }

    #[test]
    fn a_glyph_that_leaves_hands_its_cluster_on() {
        let of = |clusters: [u32; 5], places: Range<Place>| {
            let work = Work::of_run(9);
            let mut row = row("abcde", &work);
            for (place, cluster) in clusters.into_iter().enumerate() {
                row.record(place).cluster = cluster;
            }
            row.delete(places);
            shown(&row)
        };
        // C2: the next one shares it, or the one before has a lower one.
        assert_eq!(of([0, 1, 1, 2, 3], 1..2), "a0 c1 d2 e3");
        assert_eq!(of([0, 1, 2, 3, 4], 2..3), "a0 b1 d3 e4");
        // The one before takes it, and all of its cluster do.
        assert_eq!(of([4, 3, 3, 2, 1], 3..4), "a4 b2 c2 e1");
        assert_eq!(of([4, 3, 2, 1, 1], 2..4), "a4 b2 e1");
        assert_eq!(of([4, 3, 2, 1, 0], 2..4), "a4 b1 e0");
        // The first one's goes to the next cluster.
        assert_eq!(of([0, 1, 1, 2, 3], 0..1), "b0 c0 d2 e3");
        assert_eq!(of([4, 3, 2, 1, 0], 0..1), "b3 c2 d1 e0");
        assert_eq!(of([0, 1, 2, 2, 3], 0..2), "c0 d0 e3");
        assert_eq!(of([0, 1, 2, 3, 4], 3..5), "a0 b1 c2");
        assert_eq!(of([0, 1, 2, 3, 4], 0..5), "");
    }

    #[test]
    fn a_flag_stays_where_it_is_in_the_text() {
        let of = |edit: &dyn Fn(&mut Row)| {
            [false, true].map(|falls| {
                let work = Work::of_run(9);
                let mut row = row("abcde", &work);
                row.flag(1..4);
                if falls {
                    row.turn();
                }
                edit(&mut row);
                shown(&row)
            })
        };
        assert_eq!(of(&|_| ()), ["a0 b1 c2! d3! e4", "e4 d3! c2! b1 a0"]);
        // C3: a cluster has the flag of its first character, whichever glyphs it
        // has, and whether they had another before.
        let first = of(&|row| row.delete(0..1));
        assert_eq!(first, ["b0 c2! d3! e4", "d3! c2! b1 a0"]);
        let middle = of(&|row| row.delete(2..3));
        assert_eq!(middle, ["a0 b1 d3! e4", "e4 d2! b1 a0"]);
        let last = of(&|row| row.delete(4..5));
        assert_eq!(last, ["a0 b1 c2! d3!", "e4 d3! c2! b0"]);
        let joined = of(&|row| row.one_cluster(2..5));
        assert_eq!(joined, ["a0 b1 c2! d2! e2!", "e4 d3! c0 b0 a0"]);
        let pieces = of(&|row| assert!(row.split(2, [120, 121].into_iter())));
        assert_eq!(pieces, ["a0 b1 x2! y2! d3! e4", "e4 d3! x2! y2! b1 a0"]);
    }

    #[test]
    fn what_a_rule_took_in_is_flagged_but_for_its_lowest_cluster() {
        let work = Work::of_run(9);
        let mut row = row("abcd", &work);
        row.took(1, 2);
        assert_eq!(shown(&row), "a0 b1 c2! d3");
        // C5: a pair with a second value names one more, if there is one.
        row.took(2, 4);
        assert_eq!(shown(&row), "a0 b1 c2! d3!");
        row.flag(0..2);
        assert_eq!(shown(&row), "a0 b1! c2! d3!");
        row.flag(3..3);
        assert_eq!(shown(&row), "a0 b1! c2! d3!");
    }

    /// Glyph 1 is a base, 2 a ligature, 3 a mark of attachment class 7, 4 one of
    /// 256, and 5 has the class 257.
    fn gdef(classes: bool) -> Vec<u8> {
        let glyphs = classes2(&[(1, 1, 1), (2, 2, 2), (3, 4, 3), (5, 5, 257)]);
        let mut table = Bytes::default();
        table.u16(1).u16(0).u16(if classes { 12 } else { 0 }).u16(0);
        table.u16(0).u16(12 + glyphs.len() as u16).bytes(&glyphs);
        table.bytes(&classes2(&[(3, 3, 7), (4, 4, 256)]));
        table.0
    }

    #[test]
    fn a_replaced_glyph_has_the_class_of_gdef_or_that_of_the_old_one() {
        let work = Work::of_run(9);
        let read = Record {
            cluster: 5,
            switches: 0b11,
            advance: 600,
            sum: -20,
            glyph: 9,
            class: MARK,
            hidden: hidden::ZWJ,
            kind: 4,
            history: history::AS_READ | history::INERT | history::CIRCLE,
            ..Record::default()
        };
        for classes in [true, false] {
            let table = gdef(classes);
            let gdef = Gdef::parse(&table).expect("a sound table");
            let mut row = Row::new(gdef, &work);
            row.push(read);
            let expected = [
                (1, BASE, 0),
                (2, LIGATURE, 0),
                (3, MARK, 7),
                (4, MARK, 0),
                (5, 0, 0),
            ];
            for (glyph, class, attachment) in expected {
                row.change(0, glyph);
                // G4, G3, G5, S6.
                let (class, attachment) = if classes {
                    (class, attachment)
                } else {
                    (MARK, 0)
                };
                let expected = Record {
                    advance: UNKNOWN,
                    sum: 0,
                    glyph,
                    class,
                    attachment,
                    hidden: 0,
                    history: history::REPLACED,
                    ..read
                };
                assert_eq!(row[0], expected);
            }
            // D4 of `apple.md`: `morx` leaves a hidden character hidden.
            *row.record(0) = read;
            row.set_glyph(0, 1);
            assert_eq!((row[0].hidden, row[0].glyph), (hidden::ZWJ, 1));
            assert_eq!(row[0].history, 0);
        }
    }

    #[test]
    fn a_glyph_becomes_pieces_with_numbers_of_their_own() {
        let work = Work::of_run(9);
        let mut row = row("aLb", &work);
        row.record(1).history |= history::FROM_LIGATURE;
        row.record(1).switches = 0b101;
        // L1, A3; without classes the pieces of a ligature are bases (G4).
        assert!(row.split(1, b"xyz".map(u16::from).into_iter()));
        assert_eq!(shown(&row), "a0 x1 y1 z1 b2");
        for place in 1..4 {
            let piece = row[place];
            assert_eq!(
                (piece.class, piece.switches, piece.advance),
                (BASE, 0b101, UNKNOWN)
            );
            assert_eq!(
                piece.home,
                Home {
                    letter: place as u8 - 1,
                    ..Home::default()
                }
            );
            let came = history::FROM_LIGATURE | history::REPLACED | history::PIECE;
            assert_eq!(piece.history, came);
        }
        // A piece's pieces count from 0 anew.
        assert!(row.split(2, b"vw".map(u16::from).into_iter()));
        assert_eq!(
            [1, 2, 3, 4].map(|place| row[place].home.letter),
            [0, 0, 1, 2]
        );
        // One glyph is no piece, and none deletes (R4).
        assert!(row.split(0, [u16::from(b'c')].into_iter()));
        assert!(!row[0].is(history::PIECE) && row[0].is(history::REPLACED));
        assert!(row.split(5, [].into_iter()));
        assert_eq!(shown(&row), "c0 x1 v1 w1 z1");
        // L10: pieces of a ligature, or of what is at home in one, stay that.
        for home in [(3, 0, 2), (3, 2, 0)] {
            let (ligature, letter, letters) = home;
            let home = Home {
                ligature,
                letter,
                letters,
            };
            row.set_home(0, home);
            assert!(row.split(0, b"de".map(u16::from).into_iter()));
            assert_eq!((row[0].home, row[1].home), (home, home));
        }
        // L8: from the 256th on they have the last number.
        assert!(row.split(0, (0..300).map(|_| 1)));
        assert_eq!((row[254].home.letter, row[299].home.letter), (2, 2));
        row.set_home(0, Home::default());
        assert!(row.split(0, (0..300).map(|_| 1)));
        assert_eq!(
            [254, 255, 299].map(|place| row[place].home.letter),
            [254, 255, 255]
        );
    }

    #[test]
    fn a_ligature_stands_first_and_what_it_stepped_over_follows() {
        let work = Work::of_run(9);
        let mut row = row("zfmnigz", &work);
        row.record(1).history |= history::PIECE | history::SPACE;
        row.record(1).switches = 0b1;
        let home = Home {
            ligature: 1,
            letter: 0,
            letters: 3,
        };
        row.join(&[1, 4, 5], b'F'.into(), LIGATURE, home);
        assert_eq!(shown(&row), "z0 F1 m1 n1 z6");
        let ligature = row[1];
        assert_eq!(
            (ligature.home, ligature.class, ligature.switches),
            (home, LIGATURE, 1)
        );
        assert_eq!((ligature.character, ligature.advance), ('f', UNKNOWN));
        // G5: ligating ends a piece and the width of a missing space.
        let came = history::REPLACED | history::FROM_LIGATURE;
        assert_eq!(ligature.history, came);
        // The rest is as it was.
        assert_eq!((row[2].home, row[2].advance), (Home::default(), 500));
    }

    #[test]
    fn a_missing_space_keeps_its_width_until_it_ligates() {
        let work = Work::of_run(9);
        let mut row = row("sb", &work);
        row.record(0).history = history::SPACE;
        row.change(0, 1);
        assert_eq!(row[0].advance, 500);
        assert!(row.split(0, [2, 3].into_iter()));
        assert_eq!((row[0].advance, row[1].advance), (500, 500));
        row.join(&[1, 2], 4, LIGATURE, Home::default());
        assert_eq!((row[0].advance, row[1].advance), (500, UNKNOWN));
    }

    #[test]
    fn an_inserted_circle_goes_with_the_first_glyph() {
        let work = Work::of_run(9);
        let mut row = row("arb", &work);
        row.switch(1, 0, 0b11);
        row.set_syllable(1..3, 7, 2);
        row.flag(0..2);
        // Behind a repha.
        assert!(row.insert_circle(2, 1, b'o'.into()));
        assert_eq!(shown(&row), "a0 r1! o1! b2");
        let circle = row[2];
        assert_eq!((circle.class, circle.switches), (0, 0b11));
        assert_eq!((circle.syllable, circle.syllable_type), (7, 2));
        assert_eq!((circle.character, circle.advance), ('\u{25CC}', UNKNOWN));
        assert!(circle.is(history::CIRCLE) && !circle.is(history::AS_READ));
        // A lookup that replaces it makes it an ordinary glyph.
        row.change(2, 1);
        assert!(!row[2].is(history::CIRCLE));
    }

    #[test]
    fn inserted_glyphs_are_copies_of_the_one_beside_them() {
        let work = Work::of_run(9);
        let mut row = row("a+b", &work);
        assert!(row.insert(1, 1, b"xy".map(u16::from).into_iter()));
        assert!(row.insert(1, 0, b"z".map(u16::from).into_iter()));
        assert!(row.insert(0, 0, [].into_iter()));
        assert_eq!(shown(&row), "a0 z0 x1 y1 +1 b2");
        assert_eq!(
            [0, 1, 2, 3, 4].map(|place| row[place].hidden),
            [0, 0, 1, 1, 1]
        );
        assert_eq!(
            (row[1].character, row[1].class, row[1].advance),
            ('a', BASE, UNKNOWN)
        );
    }

    #[test]
    fn a_script_sorts_by_rank_and_moves_across_clusters() {
        let work = Work::of_run(9);
        let mut row = row("abcdef", &work);
        for (place, rank) in [1, 3, 2, 1, 2, 0].into_iter().enumerate() {
            row.set_kind(place, 0, rank);
        }
        row.arrange(0..5);
        assert_eq!(shown(&row), "a0 d3 c2 e4 b1 f5");
        row.one_cluster(0..5);
        row.rotate(1..3, 0);
        row.rotate(1..3, 2);
        row.rotate(4..6, 1);
        assert_eq!(shown(&row), "a0 d0 c0 e0 f0 b0");
        let mut row = self::row("abcdef", &work);
        row.rotate(1..5, 3);
        assert_eq!(shown(&row), "a0 e1 b1 c1 d1 f5");
        row.slide(3..6, 1);
        assert_eq!(shown(&row), "a0 e1 b1 d1 f5 c1");
    }

    #[test]
    fn a_row_turns_round() {
        let work = Work::of_run(9);
        let mut row = with_gap(&records("ambnoc"), 2, 3, &work);
        row.turn();
        assert_eq!(shown(&row), "c5 o4 n3 b2 m1 a0");
    }

    #[test]
    fn a_mark_stays_until_its_glyph_or_the_next_one_changes() {
        type Change<'e> = &'e dyn Fn(&mut Row);
        let edits: [(Change, &[u64]); 11] = [
            (&|row| row.switch(2, 0, 1), &[0, 3, 4]),
            (&|row| row.set_syllable(2..4, 1, 0), &[0, 4]),
            (&|row| row.mark_deleted(2..3), &[0, 3, 4]),
            (&|row| row.change(2, 7), &[0, 3, 4]),
            (&|row| row.delete(2..3), &[0, 3, 4]),
            (&|row| assert!(row.split(2, [7, 8].into_iter())), &[0, 3, 4]),
            (&|row| assert!(row.insert_circle(2, 2, 7)), &[0, 2, 3, 4]),
            (&|row| row.rotate(2..4, 1), &[0, 4]),
            (&|row| row.reverse(0..2), &[2, 3, 4]),
            (
                &|row| {
                    row.set_rank(3, 1);
                    row.arrange(3..5);
                },
                &[0, 1],
            ),
            (&|row| row.one_cluster(0..5), &[0, 1, 2, 3, 4]),
        ];
        let records = records("abcde");
        for (number, (edit, stay)) in edits.iter().enumerate() {
            for (gap, room) in [(0, 0), (2, 3), (5, 1)] {
                let work = Work::of_run(9);
                let mut row = with_gap(&records, gap, room, &work);
                edit(&mut row);
                assert_eq!(left(&records, &row), *stay, "edit {number}, gap {gap}");
            }
        }
    }

    #[test]
    fn an_edit_past_the_limit_changes_nothing() {
        // 10.400 glyphs for one character.
        let work = Work::of_run(1);
        let mut row = row("ab", &work);
        assert!(row.split(0, (0..10_399).map(|_| 1)));
        let before = all(&row);
        assert_eq!(before.len(), 10_400);
        assert!(!row.split(5, [1, 2].into_iter()));
        assert!(work.spent());
        // Nothing grows any more, but what ends a run goes on (W3).
        assert!(!row.insert_circle(0, 0, 1));
        assert!(!row.insert(0, 0, [7].into_iter()));
        assert!(!row.split(0, [1, 2].into_iter()));
        assert_eq!(all(&row), before);
        row.change(0, 3);
        row.delete(1..10_400);
        assert_eq!((row.len(), row[0].glyph), (1, 3));
    }

    /// The row by the words of the specification: a plain vector, and the clusters
    /// at the ends of all that was flagged.
    #[derive(Clone, Debug)]
    struct Slow(Vec<Record>, Vec<[u32; 2]>);

    impl Slow {
        fn lowest(&self, places: Range<Place>) -> u32 {
            let clusters = self.0[places].iter().map(|record| record.cluster);
            clusters.min().expect("a glyph")
        }

        /// Gives `cluster` to `place` and all glyphs beside it, on either side,
        /// that share its own.
        fn fall(&mut self, place: Place, cluster: u32) {
            let old = self.0[place].cluster;
            if cluster < old {
                self.0[place].cluster = cluster;
                for beside in [place.wrapping_sub(1), place + 1] {
                    if self
                        .0
                        .get(beside)
                        .is_some_and(|record| record.cluster == old)
                    {
                        self.fall(beside, cluster);
                    }
                }
            }
        }

        fn one_cluster(&mut self, places: Range<Place>) {
            if !places.is_empty() {
                let lowest = self.lowest(places.clone());
                self.fall(places.start, lowest);
                self.fall(places.end - 1, lowest);
                for record in &mut self.0[places] {
                    record.cluster = lowest;
                }
            }
        }

        fn flag(&mut self, places: Range<Place>) {
            if !places.is_empty() {
                let clusters = self.0[places.clone()].iter().map(|record| record.cluster);
                self.1.push([self.lowest(places), clusters.max().unwrap()]);
            }
        }

        /// Whether the `row` has the same records, and says of each of their
        /// clusters what is flagged.
        fn check(&self, row: &Row) {
            assert_eq!(all(row), self.0);
            for (record, flag) in self.0.iter().zip(row.flags()) {
                let cluster = record.cluster;
                let holds = |&[low, high]: &[u32; 2]| low < cluster && cluster <= high;
                assert_eq!(flag, self.1.iter().any(holds), "{cluster} of {self:?}");
            }
        }

        fn delete(&mut self, places: Range<Place>) {
            for _ in places.clone() {
                let gone = self.0.remove(places.start);
                let next = self.0.get(places.start).map(|record| record.cluster);
                if next == Some(gone.cluster) {
                    continue;
                }
                if places.start == 0 && next.is_some() {
                    self.fall(0, gone.cluster);
                } else if places.start > 0 {
                    let before = self.0[places.start - 1].cluster;
                    let staying = self.0[..places.start].iter_mut().rev();
                    for record in staying.take_while(|record| record.cluster == before) {
                        if gone.cluster < before {
                            record.cluster = gone.cluster;
                        }
                    }
                }
            }
        }

        fn replaced(old: Record, glyph: u16, came: u8, ended: u8) -> Record {
            let ended = ended | history::AS_READ | history::INERT | history::CIRCLE;
            Record {
                glyph,
                hidden: 0,
                sum: 0,
                advance: if old.is(history::SPACE) {
                    old.advance
                } else {
                    UNKNOWN
                },
                history: old.history & !ended | came | history::REPLACED,
                ..old
            }
        }

        fn split(&mut self, place: Place, glyphs: &[u16]) {
            if glyphs.is_empty() {
                return self.delete(place..place + 1);
            }
            let old = self.0.remove(place);
            for (number, &glyph) in glyphs.iter().enumerate().rev() {
                let mut piece = Slow::replaced(old, glyph, 0, 0);
                if glyphs.len() > 1 {
                    piece.history |= history::PIECE;
                    if old.home.ligature == 0 {
                        piece.home = Home {
                            letter: number as u8,
                            ..Home::default()
                        };
                    }
                    if old.class == LIGATURE {
                        piece.class = BASE;
                    }
                }
                self.0.insert(place, piece);
            }
        }

        fn join(&mut self, taken: &[Place], glyph: u16, class: u8, home: Home) {
            self.one_cluster(taken[0]..taken[taken.len() - 1] + 1);
            let ended = history::PIECE | history::SPACE;
            let ligature = Slow::replaced(self.0[taken[0]], glyph, history::FROM_LIGATURE, ended);
            self.0[taken[0]] = Record {
                class,
                home,
                advance: UNKNOWN,
                ..ligature
            };
            for &place in taken[1..].iter().rev() {
                self.0.remove(place);
            }
        }

        /// The first glyph of `places` that isn't passed over, nor `skipped`.
        fn seen(
            &self,
            from: Place,
            view: &View,
            places: impl Iterator<Item = Place>,
            skipped: bool,
        ) -> Seen {
            for place in places {
                let record = &self.0[place];
                if view.inside && record.syllable != self.0[from].syllable {
                    return Seen::End;
                }
                if !view.passes(record) && !(skipped && view.may_pass(record)) {
                    let (may_pass, on) = (view.may_pass(record), view.is_on(record));
                    return Seen::At {
                        place,
                        may_pass,
                        on,
                    };
                }
            }
            Seen::End
        }

        /// Glyph 3, as [`Row::asked_for`].
        fn asked_for(
            &self,
            from: Place,
            view: &View,
            places: impl Iterator<Item = Place>,
        ) -> Option<Place> {
            for place in places {
                let record = &self.0[place];
                if view.inside && record.syllable != self.0[from].syllable {
                    return None;
                }
                if view.passes(record) {
                    continue;
                }
                if record.glyph == 3 && view.is_on(record) {
                    return Some(place);
                }
                if !view.may_pass(record) {
                    return None;
                }
            }
            None
        }

        fn seat(
            &self,
            places: Range<Place>,
            view: &View,
            to_ligature: bool,
            covers: impl Fn(u16) -> bool,
        ) -> Option<Place> {
            for place in places.rev() {
                let record = &self.0[place];
                if record.is_mark() || view.may_pass(record) {
                    continue;
                }
                if !view.is_on(record) {
                    return None;
                }
                let number =
                    |record: &Record| record.is(history::PIECE).then_some(record.home.letter);
                let later = number(record).filter(|&number| number > 0 && !covers(record.glyph));
                let before = place
                    .checked_sub(1)
                    .filter(|&before| !self.0[before].is_mark())
                    .and_then(|before| number(&self.0[before]));
                match later {
                    Some(_) if to_ligature => {}
                    Some(number) if before == Some(number - 1) => {}
                    _ => return Some(place),
                }
            }
            None
        }
    }

    /// All rows of `length` numbers below `below`.
    fn numbers(length: usize, below: u32) -> impl Iterator<Item = Vec<u32>> {
        (0..below.pow(length as u32)).map(move |mut n| {
            let mut digit = || (n % below, n /= below).0;
            (0..length).map(|_| digit()).collect()
        })
    }

    /// All ranges of `0..length`, the empty ones too.
    fn ranges(length: usize) -> impl Iterator<Item = Range<Place>> {
        (0..=length).flat_map(move |start| (start..=length).map(move |end| start..end))
    }

    #[test]
    fn edits_of_all_short_rows_equal_those_of_a_plain_vector() {
        let home = Home {
            ligature: 1,
            letter: 0,
            letters: 2,
        };
        for length in 1..=4 {
            for clusters in numbers(length, 3) {
                let mut records = records(&"aLmb"[..length]);
                for (place, record) in records.iter_mut().enumerate() {
                    record.cluster = clusters[place];
                }
                let ordered = clusters.is_sorted() || clusters.iter().rev().is_sorted();
                let check = |edit: &dyn Fn(&mut Row), slow: &dyn Fn(&mut Slow)| {
                    let mut expected = Slow(records.clone(), Vec::new());
                    slow(&mut expected);
                    for (gap, room) in (0..=length).flat_map(|gap| [(gap, 0), (gap, 2)]) {
                        let work = Work::of_run(9);
                        let mut row = with_gap(&records, gap, room, &work);
                        edit(&mut row);
                        expected.check(&row);
                        left(&records, &row);
                    }
                };
                for places in ranges(length) {
                    let of = || places.clone();
                    check(&|row| row.one_cluster(of()), &|slow| slow.one_cluster(of()));
                    if ordered {
                        check(&|row| row.flag(of()), &|slow| slow.flag(of()));
                    }
                    if ordered || places.len() == 1 {
                        check(&|row| row.delete(of()), &|slow| slow.delete(of()));
                    }
                }
                for place in 0..length {
                    for glyphs in [&[][..], &[7], &[7, 8], &[7, 8, 9, 7]] {
                        check(
                            &|row| assert!(row.split(place, glyphs.iter().copied())),
                            &|slow| slow.split(place, glyphs),
                        );
                    }
                }
                for taken in 0u32..1 << length {
                    let taken: Vec<Place> = (0..length).filter(|i| taken >> i & 1 != 0).collect();
                    if taken.len() > 1 {
                        check(&|row| row.join(&taken, 7, LIGATURE, home), &|slow| {
                            slow.join(&taken, 7, LIGATURE, home)
                        });
                    }
                }
            }
        }
    }

    /// A xorshift generator.
    struct Random(u64);

    impl Random {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % bound as u64) as usize
        }

        /// One of `bits`, or none half of the time.
        fn bit(&mut self, bits: &[u8]) -> u8 {
            let at = self.below(2 * bits.len());
            bits.get(at).copied().unwrap_or(0)
        }

        fn record(&mut self, cluster: usize) -> Record {
            Record {
                cluster: cluster as u32,
                switches: 1 << self.below(2),
                advance: 500,
                glyph: self.below(9) as u16,
                class: self.bit(&[BASE, LIGATURE, MARK, MARK, MARK]),
                hidden: self.bit(&[hidden::ZWJ, hidden::OTHER, 0, 0, 0]),
                rank: self.below(4) as u8,
                syllable: (cluster / 8) as u8,
                history: self.bit(&[history::PIECE]) | self.bit(&[history::SPACE, 0]),
                home: Home {
                    letter: self.below(3) as u8,
                    ..Home::default()
                },
                ..Record::default()
            }
        }
    }

    #[test]
    fn random_edits_of_long_rows_equal_those_of_a_plain_vector() {
        let covered = [coverage1(&[3]), coverage1(&[4, 5])];
        for seed in 1..=40 {
            let mut random = Random(0x9E37_79B9_7F4A_7C15 ^ seed);
            let work = Work::of_run(10_000);
            let mut row = Row::new(Gdef::default(), &work);
            let mut cluster = 0;
            for place in 0..200 {
                cluster += random.below(3) / 2;
                let falls = seed % 2 == 0;
                let mut record = random.record(if falls { 200 - cluster } else { cluster });
                // Long rows for searches to pass over.
                if seed % 4 > 0 && random.below(48) > 0 {
                    record.class = MARK;
                }
                row.push(record);
                assert_eq!(row.len(), place + 1);
            }
            let mut slow = Slow(all(&row), Vec::new());
            // Where each round's edits and marks are, so that they go through
            // the row as a pass does.
            let (mut place, mut views) = (0, [view(0, 0); 3]);
            for _ in 0..600 {
                place = if place + 1 < row.len() {
                    place + random.below(4)
                } else {
                    0
                };
                place = place.min(row.len() - 1);
                let near = place..row.len().min(place + 1 + random.below(6));
                let glyphs: Vec<u16> = (0..random.below(4) as u16).collect();
                match random.below(20) {
                    0 => {
                        row.one_cluster(near.clone());
                        slow.one_cluster(near);
                    }
                    1 | 2 => {
                        // Marks of one letter, or a range that grows.
                        for end in near.clone() {
                            row.took(near.start, end + 1);
                            slow.flag(near.start..slow.0.len().min(end + 2));
                        }
                    }
                    3 => {
                        assert!(row.split(place, glyphs.iter().copied()));
                        slow.split(place, &glyphs);
                    }
                    4 if near.len() > 1 => {
                        let mut taken = vec![place];
                        taken.extend((place + 1..near.end - 1).filter(|_| random.below(2) == 0));
                        taken.push(near.end - 1);
                        row.join(&taken, 5, MARK, Home::default());
                        slow.join(&taken, 5, MARK, Home::default());
                    }
                    5 => {
                        row.delete(near.clone());
                        slow.delete(near);
                    }
                    6 => {
                        row.change(place, 8);
                        slow.split(place, &[8]);
                    }
                    7 => {
                        assert!(row.insert(place, place, glyphs.iter().copied()));
                        for &glyph in glyphs.iter().rev() {
                            let mut copy = Slow::replaced(slow.0[place], glyph, 0, 0);
                            copy.history &= !history::REPLACED;
                            copy.history |= slow.0[place].history & history::REPLACED;
                            copy.hidden = slow.0[place].hidden;
                            slow.0.insert(place, copy);
                        }
                    }
                    8 => {
                        row.one_cluster(near.clone());
                        slow.one_cluster(near.clone());
                        row.arrange(near.clone());
                        slow.0[near].sort_by_key(|record| record.rank);
                    }
                    9 => {
                        let count = random.below(near.len() + 1);
                        row.rotate(near.clone(), count);
                        if count > 0 && count < near.len() {
                            slow.one_cluster(near.clone());
                        }
                        slow.0[near].rotate_left(count);
                    }
                    10 => {
                        row.one_cluster(near.clone());
                        slow.one_cluster(near.clone());
                        row.reverse(near.clone());
                        slow.0[near].reverse();
                    }
                    11 => {
                        let (off, on) = (random.below(4) as u32, random.below(4) as u32);
                        row.switch(place, off, on);
                        slow.0[place].switches = slow.0[place].switches & !off | on;
                    }
                    12 => {
                        row.set_syllable(near.clone(), 200, 0);
                        slow.0[near]
                            .iter_mut()
                            .for_each(|record| record.syllable = 200);
                    }
                    13 => {
                        let letter = random.below(3) as u8;
                        let home = Home {
                            letter,
                            ..Home::default()
                        };
                        row.set_home(place, home);
                        slow.0[place].home = home;
                    }
                    _ => {
                        // Around the edits, or where they are long passed.
                        let start = [place, random.below(row.len())][random.below(2)];
                        let near = start..row.len().min(start + 1 + random.below(6));
                        // Views that take turns, and one that is new at times.
                        let view = &mut views[random.below(3)];
                        match random.below(16) {
                            0 => view.flags = random.below(16) as u16,
                            1 => view.pass = random.below(16) as u8,
                            2 => view.inside = !view.inside,
                            3 => view.switches = random.below(4) as u32,
                            _ => {}
                        }
                        let view = *view;
                        let end = row.len();
                        for from in near.clone() {
                            let before = |skipped| slow.seen(from, &view, (0..from).rev(), skipped);
                            let next = |skipped| slow.seen(from, &view, from + 1..end, skipped);
                            assert_eq!(row.before(from, &view), before(false));
                            assert_eq!(row.nearest_before(from, &view), before(true));
                            assert_eq!(row.next(from, &view), next(false));
                            assert_eq!(row.nearest_behind(from, &view), next(true));
                            for behind in [false, true] {
                                let sought = Sought::Glyph(3);
                                let found =
                                    row.asked_for(from, &view, behind, sought, |glyph| glyph == 3);
                                let slow = match behind {
                                    true => slow.asked_for(from, &view, from + 1..end),
                                    false => slow.asked_for(from, &view, (0..from).rev()),
                                };
                                assert_eq!(found, slow);
                            }
                        }
                        for mark in near {
                            for (kind, covered) in [false, true]
                                .into_iter()
                                .flat_map(|kind| covered.iter().map(move |covered| (kind, covered)))
                            {
                                let covers = |glyph| coverage(covered, glyph).is_some();
                                let seat = slow.seat(0..mark, &view, kind, covers);
                                assert_eq!(row.seat(mark, &view, kind, covered), seat);
                            }
                        }
                    }
                }
                slow.check(&row);
                for record in slow.0.len()..100 {
                    row.push(slow.0[record % 7]);
                    slow.0.push(slow.0[record % 7]);
                }
            }
        }
    }

    /// Works at a place and gives the next one.
    type Edit<'e> = &'e dyn Fn(&mut Row, Place) -> Place;

    /// The work of a pass over `records` for each glyph it went through or made.
    fn cost(records: &[Record], edit: Edit) -> f64 {
        let work = Work::of_run(records.len());
        let mut row = with_gap(records, 0, 0, &work);
        let (before, mut place) = (work.left(), 0);
        while place < row.len() {
            place = edit(&mut row, place);
        }
        let glyphs = records.len() + row.len();
        (before - work.left()) as f64 / 16.0 / glyphs as f64
    }

    #[test]
    fn a_pass_costs_no_more_a_glyph_in_a_long_row() {
        let rising = records(&"ab".repeat(5000));
        let falling = |mut records: Vec<Record>| {
            let last = records.len() as u32 - 1;
            records
                .iter_mut()
                .for_each(|r| r.cluster = last - r.cluster);
            records
        };
        let edits: [Edit; 5] = [
            &|row, place| {
                row.change(place, 1);
                place + 1
            },
            &|row, place| {
                assert!(row.split(place, [1, 2, 3].into_iter()));
                place + 3
            },
            &|row, place| {
                row.join(&[place, place + 1], 1, LIGATURE, Home::default());
                place + 1
            },
            &|row, place| {
                row.delete(place..place + 1);
                place + 1
            },
            // A ligature, two pieces and a deleted glyph in turn.
            &|row, place| {
                assert!(row.split(place, [1, 2].into_iter()));
                if place + 3 < row.len() {
                    row.join(&[place + 1, place + 2], 1, LIGATURE, Home::default());
                    row.delete(place + 2..place + 3);
                }
                place + 2
            },
        ];
        for (at, edit) in edits.into_iter().enumerate() {
            assert!(
                cost(&rising, edit) < 6.0,
                "edit {at}: {}",
                cost(&rising, edit)
            );
            assert!(cost(&falling(rising.clone()), edit) < 6.0, "edit {at}");
        }
        // A cluster that grows by a glyph at a time, at its end or its start.
        let falling = falling(rising.clone());
        let end = [&rising, &falling].map(|records| {
            cost(records, &|row, place| {
                row.one_cluster(place..row.len().min(place + 2));
                place + 1
            })
        });
        let start = cost(&falling, &|row, place| {
            let last = row.len() - place;
            row.one_cluster(last.saturating_sub(2)..last);
            place + 1
        });
        // A row that nothing stays of but its first glyph, whose cluster falls.
        let shrink = cost(&falling, &|row, place| {
            row.delete(place + 1..row.len());
            place + 1
        });
        // Each glyph made one with a piece of the next, so that all share a
        // cluster.
        let pieces = cost(&falling, &|row, place| {
            if place + 1 < row.len() {
                assert!(row.split(place + 1, [1, 2].into_iter()));
                row.join(&[place, place + 1], 1, LIGATURE, Home::default());
            }
            place + 1
        });
        // A large cluster that falls with each glyph that leaves behind it.
        let mut large = falling.clone();
        large[..5000].iter_mut().for_each(|r| r.cluster = 9999);
        let left = cost(&large, &|row, place| {
            row.delete(place.max(5000)..place.max(5000) + 1);
            place.max(5000)
        });
        for cost in [end[0], end[1], start, shrink, pieces, left] {
            assert!(cost < 8.0, "{end:?} {start} {shrink} {pieces} {left}");
        }
    }

    #[test]
    fn many_marks_on_one_letter_cost_the_same_each() {
        // Marks with a cluster of their own, and ones in that of a joiner.
        let own = records(&("a".to_owned() + &"n".repeat(10_000)));
        let mut joined = records(&("a+".to_owned() + &"n".repeat(10_000)));
        joined[2..].iter_mut().for_each(|record| record.cluster = 1);
        let mut falling = own.clone();
        falling
            .iter_mut()
            .for_each(|r| r.cluster = 10_000 - r.cluster);
        for records in [own, joined, falling] {
            let last = records.len() - 1;
            let view = view(0, hidden::ZWJ);
            let cost = cost(&records, &|row, place| {
                if place > 1 {
                    // Two subtables, of which the second has the letter.
                    let seats = [false, true].map(|kind| row.seat(place, &view, kind, &[]));
                    assert_eq!(seats, [Some(0); 2]);
                    row.took(0, place);
                }
                if place == last {
                    let flagged = row.flags().into_iter().filter(|&flag| flag).count();
                    assert!(flagged >= last - 1);
                }
                place + 1
            });
            assert!(cost < 4.0, "{cost}");
        }
    }
}

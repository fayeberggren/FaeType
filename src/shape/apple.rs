//! `morx`, Apple's table of state machines, which takes the place of `GSUB`
//! where a face has none, and the language tags of `ltag`. The labels are those
//! of `apple.md`.
//!
//! A machine works on the row in its own processing order: the row is turned
//! for one that runs backwards. So "before" is always at the lower place.

use std::collections::VecDeque;
use std::iter::successors;
use std::mem::take;
use std::ops::{Range, RangeInclusive};

use super::row::Row;
use super::sieve::Sieve;
use super::work::Work;
use super::{Direction, Place, Record, ShapedGlyph, hidden};
use crate::tables::{Font, Tag, long, metrics, partition_point, word};

/// The number of a deleted glyph.
const DELETED: u16 = 0xFFFF;

/// The index in an entry that names no table or list.
const NONE: u16 = 0xFFFF;

/// The classes that no table gives: of the step behind the last glyph, of a
/// glyph that the table doesn't list, and of a deleted one.
mod class {
    pub const END: u16 = 0;
    pub const UNLISTED: u16 = 1;
    pub const DELETED: u16 = 2;
}

/// The bits of a subtable's coverage field.
mod coverage {
    pub const VERTICAL: u32 = 1 << 31;
    pub const BACKWARDS: u32 = 1 << 30;
    pub const BOTH_AXES: u32 = 1 << 29;
    pub const LOGICAL: u32 = 1 << 28;
}

/// The flags of an entry.
mod flag {
    /// Marks the glyph, as the first to rearrange too, or pushes it.
    pub const MARK: u16 = 0x8000;
    pub const STAY: u16 = 0x4000;
    /// Rearrangement: marks the last glyph.
    pub const LAST: u16 = 0x2000;
    /// Ligature: does the list of actions.
    pub const LIGATE: u16 = 0x2000;
    /// Insertion: where a list goes.
    pub const CURRENT_BEFORE: u16 = 0x0800;
    pub const MARKED_BEFORE: u16 = 0x0400;
}

/// The flags of an action in a ligature's list.
mod action {
    /// It ends the list, and stores what it comes to.
    pub const LAST: u32 = 1 << 31;
    pub const STORE: u32 = 1 << 30;
}

/// What the glyphs of a class do to a machine, a bit each.
mod role {
    /// In state 0 the machine does anything else than pass over them.
    pub const MOVES: u8 = 1;
    /// They act in a state that can be reached (R5).
    pub const FINISHES: u8 = 1 << 1;
    /// They lead out of state 0, or do something there (R4).
    pub const STARTS: u8 = 1 << 2;
}

/// `morx` as its check found it. It stays with the face.
#[derive(Debug)]
pub(super) struct Morx {
    chains: Vec<Chain>,
    /// The font's number of glyphs.
    glyphs: u16,
}

#[derive(Debug)]
struct Chain {
    /// The flags to start from (F7).
    flags: u32,
    records: Vec<Switch>,
    subtables: Vec<Subtable>,
}

/// A feature record that can hold.
#[derive(Debug)]
struct Switch {
    when: When,
    keep: u32,
    add: u32,
}

#[derive(Debug)]
enum When {
    /// In a language (G1): the number of its tag in `ltag`, from 1 on.
    Speaks(u16),
    /// In a vertical run (G3).
    Vertical,
}

#[derive(Debug)]
struct Subtable {
    /// It is on if the chain's flags have one of these.
    flags: u32,
    coverage: u32,
    /// Where its content begins, which may reach past its length (X6).
    at: usize,
    sieves: Sieves,
    /// None replaces the glyphs one by one (MN1).
    machine: Option<Machine>,
}

/// The glyphs that move a machine in state 0, and those that make it act: the
/// first two [`role`]s.
type Sieves = [Sieve; 2];

impl Morx {
    /// The font's `morx`, or `None` if it has none, with those of its chains that
    /// are there (X1). O(bytes that it checks and keeps), which have a limit (X15).
    pub fn check(font: &Font) -> Option<Morx> {
        let table = |tag| font.table(Tag::new(tag));
        let data = table(b"morx")?;
        let glyphs = metrics::glyph_count(table(b"maxp")?).ok()?;
        let work = Work::of_check(data.len());
        let count = long(data, 4).filter(|_| word(data, 0) != Some(0))?;
        let chains = successors(Some(8), |&at| next(data, at, 4, 16));
        Some(Morx {
            chains: chains
                .take(count as usize)
                .filter_map(|at| Chain::check(data, at, glyphs, &work))
                .collect(),
            glyphs,
        })
    }

    /// Runs the subtables over the row, for a language and the direction that
    /// the row is shaped in. The glyphs that they delete stay in it until
    /// [`leave`] (D1). O(glyphs) for each subtable that is on and may find
    /// glyphs to start and to act on, the steps that stay, and what the actions
    /// cost, all charged to `work`.
    pub fn substitute(
        &self,
        font: &Font,
        language: &str,
        shaped: Direction,
        row: &mut Row,
        work: &Work,
    ) {
        let table = |tag| font.table(Tag::new(tag)).unwrap_or_default();
        let (data, ltag) = (table(b"morx"), table(b"ltag"));
        // What the row holds, unless a subtable has run since.
        let (mut held, mut turned) = (None, false);
        for chain in &self.chains {
            // Once this spends the work, no charge below passes.
            work.charge(chain.records.len() + chain.subtables.len());
            let on = chain.on(ltag, language, shaped);
            for subtable in &chain.subtables {
                if subtable.flags & on == 0 || !subtable.serves(shaped) {
                    continue;
                }
                let glyphs = held
                    .get_or_insert_with(|| Sieve::of(row.all().iter().map(|record| record.glyph)));
                let may_act = subtable.sieves.iter().all(|sieve| sieve.may_meet(glyphs));
                if !may_act || !work.charge(row.len()) {
                    continue;
                }
                let content = &data[subtable.at..];
                if let Some(machine) = &subtable.machine {
                    let Some(tables) = Tables::read(machine.kind, content, self.glyphs) else {
                        continue;
                    };
                    let mut run = Run {
                        machine,
                        tables,
                        sieves: subtable.sieves,
                        row,
                        work,
                        place: 0,
                        mark: None,
                        end: 0,
                        order: VecDeque::new(),
                        joined: 0,
                        waiting: Vec::new(),
                        awaited: 0,
                        stack: Vec::new(),
                        joins: Vec::new(),
                    };
                    if !run.wakes() {
                        continue;
                    }
                    run.flag_sleepers();
                    if subtable.is_backwards(shaped) != turned {
                        run.row.turn();
                        turned = !turned;
                    }
                    run.go();
                } else if let Some(values) = Values::read(content, self.glyphs) {
                    map(values, subtable.sieves[0], row);
                }
                held = None;
            }
        }
        if turned {
            row.turn();
        }
    }
}

impl Chain {
    /// The chain at `at` with those of its subtables that can act, or `None` if
    /// its feature records don't lie in the table (X9). O(bytes that it checks).
    fn check(data: &[u8], at: usize, glyphs: u16, work: &Work) -> Option<Chain> {
        let field = |number: usize| long(data, at + 4 * number);
        let bytes = 12usize.checked_mul(field(2)? as usize)?;
        let records = data.get(at + 16..)?.get(..bytes)?;
        work.charge(16 + bytes).then_some(())?;
        let subtables = successors(Some(at + 16 + bytes), |&at| next(data, at, 0, 12));
        Some(Chain {
            flags: field(0)?,
            records: records.chunks_exact(12).filter_map(switch).collect(),
            subtables: subtables
                .take(field(3)? as usize)
                .filter_map(|at| Subtable::check(data, at, glyphs, work))
                .collect(),
        })
    }

    /// Its flags for a run of a language and direction (F7). O(records · tag).
    fn on(&self, ltag: &[u8], language: &str, shaped: Direction) -> u32 {
        let holds = |record: &&Switch| match &record.when {
            When::Speaks(number) => speaks(tag(ltag, *number), language),
            When::Vertical => shaped.is_vertical(),
        };
        let holding = self.records.iter().filter(holds);
        holding.fold(self.flags, |flags, record| flags & record.keep | record.add)
    }
}

impl Subtable {
    /// The subtable at `at` if it can act and is there (X1, X4). O(bytes that it
    /// checks and keeps).
    fn check(data: &[u8], at: usize, glyphs: u16, work: &Work) -> Option<Subtable> {
        let (coverage, flags) = (long(data, at + 4)?, long(data, at + 8)?);
        let content = &data[at + 12..];
        // Chains can share it, and each keeps its own.
        work.charge(size_of::<Subtable>()).then_some(())?;
        let run = |kind| {
            let (machine, sieves) = Machine::check(kind, content, glyphs, work)?;
            Some((Some(machine), sieves))
        };
        let (machine, sieves) = match coverage & 0xFF {
            0 => run(Kind::Rearrangement)?,
            1 => run(Kind::Contextual)?,
            2 => run(Kind::Ligature)?,
            4 => (None, Values::read(content, glyphs)?.check(work, |_| !0)?),
            5 => run(Kind::Insertion)?,
            _ => return None,
        };
        Some(Subtable {
            flags,
            coverage,
            at: at + 12,
            sieves,
            machine,
        })
    }

    /// Whether it acts on text of this direction (R1).
    fn serves(&self, shaped: Direction) -> bool {
        self.coverage & coverage::BOTH_AXES != 0
            || shaped.is_vertical() == (self.coverage & coverage::VERTICAL != 0)
    }

    /// Whether it goes from the row's end to its start (R2).
    fn is_backwards(&self, shaped: Direction) -> bool {
        let by_page = self.coverage & coverage::LOGICAL == 0;
        let backwards = self.coverage & coverage::BACKWARDS != 0;
        backwards != (by_page && shaped == Direction::RightToLeft)
    }
}

/// Where the chain or subtable behind the one at `at` begins, by the length in
/// its field `field`, if that is at least `least` and lies in the table (X5).
fn next(data: &[u8], at: usize, field: usize, least: usize) -> Option<usize> {
    let length = long(data, at + field)? as usize;
    (length >= least && length <= data.len() - at).then_some(at + length)
}

/// The feature record `record` if it can hold: a language's, but not setting 0,
/// which is none (G1), and that for vertical forms (G3).
fn switch(record: &[u8]) -> Option<Switch> {
    let when = match (word(record, 0)?, word(record, 2)?) {
        (39, number @ 1..) => When::Speaks(number),
        (4, 0) => When::Vertical,
        _ => return None,
    };
    Some(Switch {
        when,
        keep: long(record, 8)?,
        add: long(record, 4)?,
    })
}

/// Tag `number` of `ltag`, from 1 on, or an empty one if the table has none that
/// can be read (X13). O(1).
fn tag(ltag: &[u8], number: u16) -> &[u8] {
    let read = || {
        let field = |field: usize| {
            Some(usize::from(word(
                ltag,
                8 + 4 * usize::from(number) + field,
            )?))
        };
        let counts = long(ltag, 0)? != 0 && u32::from(number) <= long(ltag, 8)?;
        ltag.get(field(0)?..)?.get(..field(2)?).filter(|_| counts)
    };
    read().unwrap_or_default()
}

/// Whether a tag of `ltag` matches a run's language: they are equal, or the
/// language goes on with `-`. An empty one matches no language (G1, G2). O(the
/// shorter one).
fn speaks(tag: &[u8], language: &str) -> bool {
    let (mut tag, mut run) = (letters(tag).peekable(), letters(language.as_bytes()));
    if tag.peek().is_none() {
        return run.next().is_none();
    }
    tag.all(|letter| run.next() == Some(letter)) && matches!(run.next(), None | Some(b'-'))
}

/// A language tag up to the first character that none can hold, in small
/// letters and with `-` for `_`.
fn letters(tag: &[u8]) -> impl Iterator<Item = u8> {
    tag.iter().map_while(|&byte| match byte {
        b'-' | b'_' => Some(b'-'),
        _ => byte
            .is_ascii_alphanumeric()
            .then(|| byte.to_ascii_lowercase()),
    })
}

/// A lookup table, which gives some glyphs a value of 16 bits (S7). In formats
/// 0 and 8 each value is a unit.
#[derive(Clone, Copy)]
struct Values<'a> {
    table: &'a [u8],
    format: u16,
    /// The first glyph, in formats 0 and 8.
    first: u16,
    /// Where the units begin, their number without the end marker, and the bytes
    /// of each.
    start: usize,
    units: usize,
    size: usize,
}

impl<'a> Values<'a> {
    /// The lookup table at the start of `table`, if it lies there whole, but for
    /// the values of format 4. O(1).
    fn read(table: &'a [u8], glyphs: u16) -> Option<Values<'a>> {
        let field = |number: usize| word(table, 2 * number);
        let format = field(0)?;
        let (first, start, units, size, sizes) = match format {
            0 => (0, 2, glyphs, 2, 2..=2),
            2 | 4 => (0, 12, field(2)?, field(1)?, 6..=u16::MAX),
            6 => (0, 12, field(2)?, field(1)?, 4..=u16::MAX),
            8 => (field(1)?, 6, field(2)?, 2, 2..=2),
            10 => (0, 8, field(3)?, field(1)?, 1..=4),
            _ => (0, 2, 0, 0, 0..=0),
        };
        let (units, bytes) = (usize::from(units), usize::from(size));
        table.get(start..start + units * bytes)?;
        let mut values = Values {
            table,
            format,
            first,
            start,
            units: if format == 10 { 0 } else { units },
            size: bytes,
        };
        // An end marker has no glyph but 0xFFFF.
        let last = units.checked_sub(1).and_then(|unit| values.unit(unit));
        let marks = last.is_some_and(|(glyphs, ..)| glyphs == (0xFFFF..=0xFFFF));
        if marks && matches!(format, 2 | 4 | 6) {
            values.units -= 1;
        }
        sizes.contains(&size).then_some(values)
    }

    /// The glyphs of a unit, where the value of the first one stands, and how far
    /// from it that of the next, or `None` for a segment of format 4 that is not
    /// there (X16). O(1).
    #[inline(always)]
    fn unit(&self, unit: usize) -> Option<(RangeInclusive<usize>, usize, usize)> {
        let at = self.start + unit * self.size;
        let field = |number: usize| Some(usize::from(word(self.table, at + 2 * number)?));
        Some(match self.format {
            2 => (field(1)?..=field(0)?, at + 4, 0),
            4 => {
                let (last, first, at) = (field(0)?, field(1)?, field(2)?);
                let bytes = 2 * (last + 1).checked_sub(first)?;
                self.table.get(at..)?.get(..bytes)?;
                (first..=last, at, 2)
            }
            6 => (field(0)?..=field(0)?, at + 2, 0),
            _ => {
                let glyph = usize::from(self.first) + unit;
                (glyph..=glyph, at, 0)
            }
        })
    }

    /// The glyphs whose value has each of the first two of its `bits`, unless the
    /// work is spent. O(units + glyphs of format 4).
    fn check(&self, work: &Work, bits: impl Fn(u16) -> u8) -> Option<Sieves> {
        let mut sieves = Sieves::default();
        work.charge(self.start + self.units * self.size)
            .then_some(())?;
        for unit in 0..self.units {
            let Some((glyphs, at, step)) = self.unit(unit) else {
                continue;
            };
            // 256 glyphs of one value fill a sieve.
            let most = if step == 0 { 256 } else { usize::MAX };
            for (number, glyph) in glyphs.take(most).enumerate() {
                let bits = bits(word(self.table, at + step * number)?);
                for (bit, sieve) in sieves.iter_mut().enumerate() {
                    sieve.add(glyph as u16, bits >> bit & 1 != 0);
                }
                work.pass(2).then_some(())?;
            }
        }
        Some(sieves)
    }

    /// The value of `glyph`, if the table lists it. O(log units).
    fn get(&self, glyph: u16) -> Option<u16> {
        let unit = match self.format {
            // The first unit that doesn't end before the glyph.
            2 | 4 | 6 => partition_point(self.units, |unit| {
                word(self.table, self.start + unit * self.size) < Some(glyph)
            }),
            _ => usize::from(glyph.checked_sub(self.first)?),
        };
        if unit >= self.units {
            return None;
        }
        let (glyphs, at, step) = self.unit(unit)?;
        let number = usize::from(glyph).checked_sub(*glyphs.start())?;
        word(self.table, at + step * number)
    }
}

/// Puts the value of each glyph in its place (MN1). O(glyphs · log units).
fn map(values: Values, sieve: Sieve, row: &mut Row) {
    for place in 0..row.len() {
        let old = row[place].glyph;
        if sieve.may_hold(old)
            && let Some(glyph) = values.get(old)
        {
            write(row, place, glyph);
        }
    }
}

/// Puts `glyph` at `place`, which 0xFFFF deletes for good (D3).
fn write(row: &mut Row, place: Place, glyph: u16) {
    row.set_glyph(place, glyph);
    if glyph == DELETED {
        row.mark_deleted(place..place + 1);
    }
}

/// Takes the deleted glyphs out of the row, and out of `placed` if that has the
/// row's glyphs already (D1). They leave before placing where `GPOS` places the
/// run, and behind `kern` else, in the order of the page: from the row's end if
/// `backwards`. O(glyphs).
pub(super) fn leave(row: &mut Row, placed: &mut Vec<ShapedGlyph>, backwards: bool) {
    let is_left = |record: &Record| record.hidden & hidden::DELETED != 0;
    if !row.all().iter().any(is_left) {
        return;
    }
    let mut records = row.all().iter();
    placed.retain(|_| !records.next().is_some_and(is_left));
    if backwards {
        row.turn();
    }
    let mut from = 0;
    while let Some(start) = (from..row.len()).find(|&place| is_left(&row[place])) {
        let end = (start..row.len()).find(|&place| !is_left(&row[place]));
        row.delete(start..end.unwrap_or(row.len()));
        from = start;
    }
    if backwards {
        row.turn();
    }
}

/// A state table as its check found it (S1 to S7).
#[derive(Debug)]
struct Machine {
    kind: Kind,
    classes: usize,
    /// Those that its states name.
    entries: Vec<Entry>,
    /// The [`role`]s of its classes.
    roles: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Rearrangement,
    Contextual,
    Ligature,
    Insertion,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    next: u16,
    flags: u16,
    /// What the kind of machine has beside: the tables for the marked and the
    /// current glyph, the first action, or the lists for the current and the
    /// marked glyph.
    indices: [u16; 2],
    /// Whether it asks for something: the table of section 1.
    acts: bool,
}

impl Entry {
    /// The entry that `bytes` spell.
    fn read(kind: Kind, bytes: &[u8]) -> Option<Entry> {
        let flags = word(bytes, 2)?;
        let indices = [4, 6].map(|at| word(bytes, at).unwrap_or(NONE));
        let named = indices != [NONE; 2];
        Some(Entry {
            next: word(bytes, 0)?,
            flags,
            indices,
            acts: match kind {
                Kind::Rearrangement => flags & 0x000F != 0,
                Kind::Contextual => named,
                Kind::Ligature => flags & flag::LIGATE != 0,
                Kind::Insertion => named && flags & 0x03FF != 0,
            },
        })
    }

    fn has(self, flag: u16) -> bool {
        self.flags & flag != 0
    }
}

/// What a machine reads as it runs.
struct Tables<'a> {
    glyphs: u16,
    classes: Values<'a>,
    states: &'a [u8],
    /// Contextual: the substitution tables. Ligature: actions, components and
    /// ligatures. Insertion: the glyphs.
    lists: [&'a [u8]; 3],
}

impl<'a> Tables<'a> {
    /// Those of the machine in `content`. O(1).
    fn read(kind: Kind, content: &'a [u8], glyphs: u16) -> Option<Tables<'a>> {
        let offset = |field: usize| Some(long(content, 4 * field)? as usize);
        // Those that only a step checks (X10).
        let list = |field| match offset(field)? {
            0 => None,
            at => Some(content.get(at..).unwrap_or_default()),
        };
        Some(Tables {
            glyphs,
            classes: Values::read(content.get(offset(1)?..)?, glyphs)?,
            states: content.get(offset(2)?..)?,
            lists: match kind {
                Kind::Rearrangement => [&[]; 3],
                Kind::Contextual => [content.get(offset(4)?..)?, &[], &[]],
                Kind::Ligature => [list(4)?, list(5)?, list(6)?],
                Kind::Insertion => [list(4)?, &[], &[]],
            },
        })
    }

    /// The substitution table of a number, if the list has one that can be read
    /// (X3).
    fn substitution(&self, index: u16) -> Option<Values<'a>> {
        if index == NONE {
            return None;
        }
        let [tables, ..] = self.lists;
        let at = long(tables, 4 * usize::from(index))?;
        Values::read(tables.get(at as usize..)?, self.glyphs)
    }
}

impl Machine {
    /// The machine in `content` and the glyphs whose classes have a [`role`], if
    /// its class table and all states and entries that it can name lie in the
    /// table (X2). O(classes · states + entries + bytes of the class table).
    fn check(kind: Kind, content: &[u8], glyphs: u16, work: &Work) -> Option<(Machine, Sieves)> {
        work.charge(16).then_some(())?;
        let tables = Tables::read(kind, content, glyphs)?;
        let entries = content.get(long(content, 12)? as usize..)?;
        let size = match kind {
            Kind::Rearrangement => 4,
            Kind::Ligature => 6,
            Kind::Contextual | Kind::Insertion => 8,
        };
        let mut machine = Machine {
            kind,
            classes: long(content, 0)? as usize,
            entries: Vec::new(),
            roles: Vec::new(),
        };
        // No more classes than bytes, so that no product can overflow.
        if !(4..=content.len()).contains(&machine.classes) {
            return None;
        }
        let row = 2 * machine.classes;
        let (mut state, mut states) = (0, 1);
        while state < states {
            let cells = tables
                .states
                .get(state * row..)?
                .get(..row)?
                .chunks_exact(2);
            let last = cells
                .map(|cell| u16::from_be_bytes([cell[0], cell[1]]))
                .max();
            work.charge(row).then_some(())?;
            while machine.entries.len() <= usize::from(last?) {
                let bytes = entries.get(machine.entries.len() * size..)?.get(..size)?;
                work.charge(size_of::<Entry>()).then_some(())?;
                let entry = Entry::read(kind, bytes)?;
                states = states.max(usize::from(entry.next) + 1);
                machine.entries.push(entry);
            }
            state += 1;
        }
        machine.roles = machine.roles(tables.states, states);
        let role = |class: u16| machine.roles.get(usize::from(class)).copied().unwrap_or(0);
        let mut sieves = tables.classes.check(work, role)?;
        for (bit, sieve) in sieves.iter_mut().enumerate() {
            let has = |class| role(class) >> bit & 1 != 0;
            sieve.add(DELETED, has(class::DELETED));
            if has(class::END) || has(class::UNLISTED) {
                *sieve = Sieve::ALL;
            }
        }
        Some((machine, sieves))
    }

    /// The [`role`]s of its classes, from the states that lead on from state 0,
    /// whatever the class. O(classes · states).
    fn roles(&self, states: &[u8], count: usize) -> Vec<u8> {
        let mut roles = vec![0; self.classes];
        let mut reached = vec![false; count];
        reached[0] = true;
        let mut open = vec![0];
        while let Some(state) = open.pop() {
            for (class, roles) in (0..=u16::MAX).zip(&mut roles) {
                let entry = self.entry(states, state, class);
                if entry.acts {
                    *roles |= role::FINISHES;
                }
                if state == 0 && (entry.acts || entry.next != 0 || entry.has(flag::MARK)) {
                    *roles |= role::STARTS | role::MOVES;
                }
                // A list for the marked glyph flags even if it is empty (MI4).
                let flags = self.kind == Kind::Insertion && entry.indices[1] != NONE;
                if state == 0 && (flags || entry.has(flag::STAY | flag::LAST)) {
                    *roles |= role::MOVES;
                }
                if !std::mem::replace(&mut reached[usize::from(entry.next)], true) {
                    open.push(entry.next);
                }
            }
        }
        roles
    }

    /// What `state` does on a glyph of `class`.
    fn entry(&self, states: &[u8], state: u16, class: u16) -> Entry {
        let cell = usize::from(state) * self.classes + usize::from(class);
        self.entries[usize::from(word(states, 2 * cell).unwrap_or(0))]
    }
}

/// A machine at work on a row, and what it remembers from step to step (C2).
struct Run<'m, 'r> {
    machine: &'m Machine,
    tables: Tables<'m>,
    /// In state 0 it passes over all glyphs but those of the first.
    sieves: Sieves,
    row: &'m mut Row<'r>,
    work: &'m Work,
    /// The current glyph, or the end of the text.
    place: Place,
    /// The glyph marked, as the first to rearrange too.
    mark: Option<Place>,
    /// Behind the last glyph to rearrange, or 0 for none.
    end: Place,
    /// How a range is rearranged, which the row learns once another is marked:
    /// where each glyph stands in the row now, or nothing if none has moved. All
    /// up to `joined` becomes one cluster.
    order: VecDeque<Place>,
    joined: Place,
    /// Lists that go beside the marked glyph once another is marked, and whether
    /// each goes before it.
    waiting: Vec<(bool, &'m [u8])>,
    /// The number of their glyphs.
    awaited: usize,
    /// The glyphs pushed, places rising.
    stack: Vec<Place>,
    /// The glyphs that ligatures join, each range one cluster at the end, so that
    /// one that grows costs its glyphs once. The ranges rise and lie apart.
    joins: Vec<Range<Place>>,
}

impl Run<'_, '_> {
    /// Whether the row holds what it takes for the machine to act: a glyph that
    /// starts it, and one that finishes it unless an unlisted glyph or the end
    /// can (R4 to R6). O(glyphs · log class units).
    fn wakes(&self) -> bool {
        let roles = &self.machine.roles;
        let unlisted = roles[usize::from(class::END)] | roles[usize::from(class::UNLISTED)];
        let mut held = unlisted & role::FINISHES;
        (0..self.row.len()).any(|place| {
            let class = self.listed(self.row[place].glyph);
            held |= class.map_or(0, |class| roles[usize::from(class)]);
            held & role::STARTS != 0 && held & role::FINISHES != 0
        })
    }

    /// Flags the glyphs on either side that no part of the run cut among them
    /// would wake for, if the machine does anything there (U5).
    /// O(glyphs · log class units).
    fn flag_sleepers(&mut self) {
        let unlisted = self.machine.roles[usize::from(class::UNLISTED)];
        if unlisted & role::STARTS == 0 && !self.entry(0, class::END).acts {
            return;
        }
        let starts = |&place: &Place| {
            let class = self.listed(self.row[place].glyph);
            class.is_some_and(|class| self.machine.roles[usize::from(class)] & role::STARTS != 0)
        };
        let count = self.row.len();
        let first = (0..count).find(starts).unwrap_or(0);
        let last = (0..count).rfind(starts).unwrap_or(0);
        self.row.flag(0..first + 1);
        self.row.flag(last..count);
    }

    /// The class that the table gives `glyph`, or that a deleted one has (S5,
    /// S6). O(log units).
    fn listed(&self, glyph: u16) -> Option<u16> {
        if glyph == DELETED {
            return Some(class::DELETED);
        }
        let class = self.tables.classes.get(glyph)?;
        (usize::from(class) < self.machine.classes).then_some(class)
    }

    fn entry(&self, state: u16, class: u16) -> Entry {
        self.machine.entry(self.tables.states, state, class)
    }

    /// Whether neither side would notice a break before the current glyph, of
    /// `class`, from which `state` takes `step` (U1).
    fn may_break(&self, state: u16, class: u16, step: Entry) -> bool {
        // The left side ends in `state`.
        let left = !self.entry(state, class::END).acts;
        // The right side starts on the glyph, in state 0. This machine goes on as
        // that one does if its step leads to where that one starts, or to where
        // the first step of that one leads, and sets the same up.
        let setup = match self.machine.kind {
            Kind::Rearrangement => flag::MARK | flag::LAST,
            _ => flag::MARK,
        };
        let behind =
            |step: Entry| (!step.acts).then_some((step.next, step.flags & (flag::STAY | setup)));
        let here = behind(step);
        left && here.is_some()
            && (here == Some((0, flag::STAY)) || here == behind(self.entry(0, class)))
    }

    /// Goes over the row once. A step that stays is charged, and once the work
    /// is spent none does (S4), and no action does more than O(1). O(glyphs ·
    /// log class units + steps that stay + what the actions cost).
    fn go(mut self) {
        let mut state = 0;
        loop {
            let row = &*self.row;
            let mut current = self.current();
            let moves = |&place: &Place| self.sieves[0].may_hold(row[place].glyph);
            if state == 0 && current < row.len() && !moves(&current) {
                self.place = (self.place + 1..row.len()).find(moves).unwrap_or(row.len());
                current = self.place;
            }
            let ends = self.place == row.len();
            let class = match ends {
                true => class::END,
                false => (self.listed(row[current].glyph)).unwrap_or(class::UNLISTED),
            };
            let entry = self.entry(state, class);
            if self.place > 0 && !ends && !self.may_break(state, class, entry) {
                self.row.flag(self.place - 1..self.place + 1);
            }
            let mut new = 0;
            match self.machine.kind {
                Kind::Rearrangement => self.rearrange(entry),
                Kind::Contextual => self.replace(entry),
                Kind::Ligature if ends => {}
                Kind::Ligature => drop(self.ligate(entry)),
                Kind::Insertion => new = self.insert(entry),
            }
            if ends {
                self.settle();
                return;
            }
            state = entry.next;
            if !entry.has(flag::STAY) || !self.work.charge(1) {
                self.place += new + 1;
            }
        }
    }

    /// Where the current glyph stands in the row.
    fn current(&self) -> Place {
        let place = self.order.get(self.place - self.mark.unwrap_or(0));
        *place.unwrap_or(&self.place)
    }

    /// Does what waits until another glyph is marked, so that a mark far behind
    /// costs its way once, or until the end. O(from the mark to the current glyph +
    /// new glyphs + glyphs joined).
    fn settle(&mut self) {
        let mark = self.mark.unwrap_or(0);
        if !self.order.is_empty() {
            self.row.one_cluster(mark..self.joined);
            self.row.reorder(mark, &take(&mut self.order));
        }
        for (before, glyphs) in take(&mut self.waiting) {
            self.place += insert_beside(self.row, mark, before, glyphs);
        }
        self.awaited = 0;
        for range in take(&mut self.joins) {
            self.row.one_cluster(range);
        }
    }

    /// Marks the ends of a range, and rearranges what lies between (MR1 to
    /// MR7). O(glyphs that are new in the range).
    fn rearrange(&mut self, entry: Entry) {
        let here = self.row.len().min(self.place + 1);
        if entry.has(flag::MARK) {
            self.settle();
            self.mark = Some(self.place);
        }
        if entry.has(flag::LAST) {
            self.end = here;
        }
        let (first, end) = (self.mark.unwrap_or(0), self.end);
        let verb = VERBS[usize::from(entry.flags & 0x000F)];
        let (front, back) = verb.split_once('x').unwrap_or_default();
        let moved = front.len() + back.len();
        if moved == 0 || end < first + moved || self.work.spent() {
            return;
        }
        let order = &mut self.order;
        order.extend(first + order.len()..end);
        self.joined = here;
        let count = order.len();
        let named = |letter| match letter {
            'A' => order[0],
            'B' => order[1],
            'C' => order[count - 2],
            _ => order[count - 1],
        };
        let [front, back] = [front, back].map(|side| side.chars().map(named).collect::<Vec<_>>());
        order.drain(..back.len());
        order.truncate(count - moved);
        (front.into_iter().rev()).for_each(|place| order.push_front(place));
        order.extend(back);
    }

    /// Replaces the marked glyph and the current one, or at the end of the text
    /// the last one (MC1 to MC7). O(from the mark to the current glyph).
    fn replace(&mut self, entry: Entry) {
        if self.place < self.row.len() || self.mark.is_some() {
            let marked = self.mark.unwrap_or(0);
            let current = self.place.min(self.row.len() - 1);
            let [for_marked, for_current] =
                entry.indices.map(|index| self.tables.substitution(index));
            let value = |table: Option<Values>, glyph| table?.get(glyph);
            // At the end of the text all depends on whether there is a mark.
            if entry.indices[0] != NONE || self.place == self.row.len() && entry.acts {
                self.row.flag(marked..current + 1);
            }
            if let Some(glyph) = value(for_marked, self.row[marked].glyph)
                && !self.work.spent()
            {
                write(self.row, marked, glyph);
            }
            if let Some(glyph) = value(for_current, self.row[current].glyph) {
                write(self.row, current, glyph);
            }
        }
        if entry.has(flag::MARK) {
            self.mark = Some(self.place);
        }
    }

    /// Pushes the current glyph and makes ligatures of what is pushed (ML1 to
    /// ML10). `None` if a list leads outside, or work ends it: what it stored
    /// before stays (ML9). O(actions), shared out over the calls.
    fn ligate(&mut self, entry: Entry) -> Option<()> {
        let (row, stack, place) = (&mut *self.row, &mut self.stack, self.place);
        if entry.has(flag::MARK) && stack.last() != Some(&place) {
            stack.push(place);
        }
        let [actions, components, ligatures] = self.tables.lists;
        let (mut taken, mut sum) = (stack.len(), 0);
        let (mut number, mut goes_on) = (usize::from(entry.indices[0]), entry.has(flag::LIGATE));
        while goes_on {
            if taken == 0 {
                stack.clear();
                break;
            }
            taken -= 1;
            row.flag(stack[taken]..place + 1);
            let action = long(actions, 4 * number).filter(|_| self.work.charge(1))?;
            let glyph = i32::from(row[stack[taken]].glyph);
            // The low 30 bits, with their sign.
            let component = usize::try_from(glyph + ((action << 2) as i32 >> 2));
            sum += usize::from(word(components, 2 * component.ok()?)?);
            if action & (action::LAST | action::STORE) != 0 {
                let ligature = word(ligatures, 2 * sum)?;
                for &gone in &stack[taken + 1..] {
                    write(row, gone, DELETED);
                }
                write(row, stack[taken], ligature);
                let mut range = stack[taken]..stack[stack.len() - 1] + 1;
                while let Some(last) = self.joins.pop_if(|last| last.end > range.start) {
                    range = last.start.min(range.start)..last.end.max(range.end);
                }
                self.joins.push(range);
                stack.truncate(taken + 1);
            }
            goes_on = action & action::LAST == 0;
            number += 1;
        }
        Some(())
    }

    /// Inserts a list beside the marked glyph and one beside the current one
    /// (MI1 to MI12). Gives how many new glyphs a step goes past that advances
    /// (MI5). O(new glyphs).
    fn insert(&mut self, entry: Entry) -> usize {
        let [for_current, for_marked] = entry.indices;
        // Two bytes a glyph; nothing if it leads outside.
        let list = |index: u16, count: u16| {
            let glyphs = self.tables.lists[0].get(2 * usize::from(index)..);
            let glyphs = glyphs.and_then(|glyphs| glyphs.get(..2 * usize::from(count)));
            glyphs.filter(|_| index != NONE).unwrap_or_default()
        };
        let current = list(for_current, entry.flags >> 5 & 0x1F);
        let marked = list(for_marked, entry.flags & 0x1F);
        // An entry that would pass the limit of glyphs does nothing at all.
        let glyphs = self.awaited + (current.len() + marked.len()) / 2;
        if !self.work.allows(self.row.len() + glyphs) {
            return 0;
        }
        if entry.has(flag::MARK) {
            self.settle();
        }
        let (mark, place) = (self.mark.unwrap_or(0), self.place);
        if for_marked != NONE {
            self.row.flag(mark..self.row.len().min(place + 1));
        }
        if !marked.is_empty() {
            self.waiting.push((entry.has(flag::MARKED_BEFORE), marked));
            self.awaited += marked.len() / 2;
        }
        // The current glyph, at the end of the text the last one (MI6), moves along
        // at once if it is the marked one (MI10).
        if entry.has(flag::MARK) || mark == place.min(self.row.len() - 1) {
            self.settle();
        }
        // The mark is where the current glyph was (MI9).
        if entry.has(flag::MARK) {
            self.mark = Some(place);
        }
        let last = self.row.len() - 1;
        let before = entry.has(flag::CURRENT_BEFORE) && self.place <= last;
        insert_beside(self.row, self.place.min(last), before, current)
    }
}

/// Inserts `glyphs`, two bytes each, before the one at `place` or after it, and
/// gives their number, which is 0 if the work is spent. O(glyphs + from where
/// the row was last edited).
fn insert_beside(row: &mut Row, place: Place, before: bool, glyphs: &[u8]) -> usize {
    let glyphs = glyphs.chunks_exact(2);
    let mut glyphs = glyphs.map(|glyph| u16::from_be_bytes([glyph[0], glyph[1]]));
    let (start, count) = (place + usize::from(!before), glyphs.len());
    if count == 0 || !row.insert(start, place, glyphs.clone()) {
        return 0;
    }
    // A deleted glyph takes along what the list puts behind it (MI11).
    if let Some(first) = glyphs.position(|glyph| glyph == DELETED) {
        row.mark_deleted(start + first..start + count + usize::from(before));
    }
    count
}

/// What each verb makes of `ABxCD`, where `x` is all that stands between. A verb
/// moves the letters that it names from one side of the `x` to the other.
const VERBS: [&str; 16] = [
    "x", "xA", "Dx", "DxA", "xAB", "xBA", "CDx", "DCx", "CDxA", "DCxA", "DxAB", "DxBA", "CDxAB",
    "CDxBA", "DCxAB", "DCxBA",
];

#[cfg(test)]
mod tests {
    use super::action::{LAST, STORE};
    use super::*;
    use crate::shape::Record;
    use crate::tables::Directory;
    use crate::tables::layout::Gdef;
    use crate::tables::tests::{Bytes, sfnt};

    const LTR: Direction = Direction::LeftToRight;
    const RTL: Direction = Direction::RightToLeft;
    const DOWN: Direction = Direction::TopToBottom;

    /// The kinds of subtables.
    const REARRANGE: u32 = 0;
    const REPLACE: u32 = 1;
    const LIGATE: u32 = 2;
    const MAP: u32 = 4;
    const INSERT: u32 = 5;

    /// A coverage field and what stands behind the subtable's header.
    type Part = (u32, Vec<u8>);

    /// Its flags, its feature records and its subtables.
    type Chain<'a> = (u32, &'a [[u32; 4]], &'a [Part]);

    /// Glyphs are named by their ASCII letters, a deleted one by `-` and glyph 0
    /// by `.`.
    fn glyph(name: char) -> u16 {
        match name {
            '-' => DELETED,
            '.' => 0,
            _ => name as u16,
        }
    }

    fn name(glyph: u16) -> char {
        match glyph {
            DELETED => '-',
            0 => '.',
            _ => char::from(glyph as u8),
        }
    }

    fn words(numbers: impl IntoIterator<Item = u16>) -> Vec<u8> {
        numbers.into_iter().flat_map(u16::to_be_bytes).collect()
    }

    /// A lookup table of format 6 that gives each letter of `from` a value. The
    /// letters rise.
    fn singles(from: &str, values: impl IntoIterator<Item = u16>) -> Vec<u8> {
        let head = [6, 4, from.len() as u16, 0, 0, 0];
        let units = from.chars().zip(values).flat_map(|(c, v)| [glyph(c), v]);
        words(head.into_iter().chain(units))
    }

    /// One that puts the letters of `to` in the place of those of `from`.
    fn letters_to(from: &str, to: &str) -> Vec<u8> {
        singles(from, to.chars().map(glyph))
    }

    /// The offsets of `parts`, which begin behind them, and `parts`.
    fn listed(from: usize, parts: &[Vec<u8>]) -> Vec<u8> {
        let mut at = from + 4 * parts.len();
        let mut out = Bytes::default();
        for part in parts {
            out.u32(at as u32);
            at += part.len();
        }
        parts.iter().for_each(|part| {
            out.bytes(part);
        });
        out.0
    }

    /// A machine. The letters have the classes from 4 on, a row of states names
    /// an entry a digit, an entry is its next state, its flags and its indices.
    fn machine(
        kind: u32,
        letters: &str,
        states: &[&str],
        entries: &[[u16; 4]],
        lists: &[Vec<u8>],
    ) -> Part {
        let digits = states.iter().flat_map(|row| row.bytes());
        let fields = [2, 4, 3, 0, 0, 4][kind as usize];
        let entries = entries.iter().flat_map(|entry| &entry[..fields]);
        let mut parts = vec![
            singles(letters, 4..),
            words(digits.map(|digit| u16::from(digit - b'0'))),
            words(entries.copied()),
        ];
        parts.extend(lists.iter().cloned());
        let mut body = Bytes::default();
        body.u32(states[0].len() as u32).bytes(&listed(4, &parts));
        (kind, body.0)
    }

    /// A contextual subtable whose tables replace letters by letters.
    fn contextual(
        letters: &str,
        states: &[&str],
        entries: &[[u16; 4]],
        tables: &[(&str, &str)],
    ) -> Part {
        let tables: Vec<_> = tables.iter().map(|t| letters_to(t.0, t.1)).collect();
        machine(REPLACE, letters, states, entries, &[listed(0, &tables)])
    }

    /// A ligature subtable. An action is the letter that it takes, the component
    /// that it reads for it, and its flags.
    fn ligatures(
        letters: &str,
        states: &[&str],
        entries: &[[u16; 4]],
        actions: &[(char, i32, u32)],
        components: &[u16],
        ligatures: &str,
    ) -> Part {
        let action = |&(c, component, flags): &(char, i32, u32)| {
            (component - i32::from(glyph(c))) as u32 & 0x3FFF_FFFF | flags
        };
        let actions = actions.iter().flat_map(|a| action(a).to_be_bytes());
        let lists = [
            actions.collect(),
            words(components.iter().copied()),
            words(ligatures.chars().map(glyph)),
        ];
        machine(LIGATE, letters, states, entries, &lists)
    }

    fn insertion(letters: &str, states: &[&str], entries: &[[u16; 4]], glyphs: &str) -> Part {
        let glyphs = words(glyphs.chars().map(glyph));
        machine(INSERT, letters, states, entries, &[glyphs])
    }

    fn mapping(from: &str, to: &str) -> Part {
        (MAP, letters_to(from, to))
    }

    /// Chains whose subtables are on with flag 1.
    fn table(version: u16, chains: &[Chain]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(version).u16(0).u32(chains.len() as u32);
        for (flags, records, parts) in chains {
            let mut rest = Bytes::default();
            for &[kind, setting, add, keep] in *records {
                rest.u16(kind as u16).u16(setting as u16).u32(add).u32(keep);
            }
            for (coverage, body) in *parts {
                rest.u32(12 + body.len() as u32).u32(*coverage).u32(1);
                rest.bytes(body);
            }
            out.u32(*flags).u32(16 + rest.len() as u32);
            out.u32(records.len() as u32).u32(parts.len() as u32);
            out.bytes(&rest.0);
        }
        out.0
    }

    fn morx(parts: &[Part]) -> Vec<u8> {
        table(2, &[(1, &[], parts)])
    }

    /// A font of 128 glyphs, or what its `morx` and `ltag` come to.
    fn font(morx: &[u8], ltag: &[u8]) -> Vec<u8> {
        let tables = [
            (b"ltag", ltag.to_vec()),
            (b"maxp", words([0, 0x5000, 128])),
            (b"morx", morx.to_vec()),
        ];
        sfnt(0x0001_0000, &tables)
    }

    fn checked(morx: &[u8]) -> Option<Morx> {
        let data = font(morx, &[]);
        let directory = Directory::parse(&data, 0).unwrap();
        Morx::check(&Font::new(&data, &directory))
    }

    /// A row of the letters of `text`, each a cluster.
    fn row<'a>(text: &str, work: &'a Work) -> Row<'a> {
        let mut row = Row::new(Gdef::default(), work);
        for (place, letter) in text.chars().enumerate() {
            row.push(Record {
                character: letter,
                glyph: glyph(letter),
                cluster: place as u32,
                ..Record::default()
            });
        }
        row
    }

    /// Letters with their clusters, and `!` where a break is unsafe.
    fn shown(row: &Row) -> String {
        let flags = row.flags();
        let one = |place: Place| {
            let record = row[place];
            let flag = if flags[place] { "!" } else { "" };
            format!("{}{}{flag}", name(record.glyph), record.cluster)
        };
        (0..row.len()).map(one).collect::<Vec<_>>().join(" ")
    }

    /// Runs `morx` over `row`. The deleted glyphs stay.
    fn substitute(morx: &[u8], row: &mut Row, shaped: Direction, work: &Work) {
        let data = font(morx, &[]);
        let directory = Directory::parse(&data, 0).unwrap();
        let font = Font::new(&data, &directory);
        if let Some(morx) = Morx::check(&font) {
            morx.substitute(&font, "en", shaped, row, work);
        }
    }

    /// What the subtables make of `text` in `shaped`, without what they delete.
    fn shape(parts: &[Part], text: &str, shaped: Direction) -> String {
        shape_by(&morx(parts), text, shaped)
    }

    fn shape_by(morx: &[u8], text: &str, shaped: Direction) -> String {
        let work = Work::of_run(text.len());
        let mut row = row(text, &work);
        substitute(morx, &mut row, shaped, &work);
        leave(&mut row, &mut Vec::new(), false);
        shown(&row)
    }

    #[track_caller]
    fn all_give(parts: &[Part], cases: &[(&str, &str)]) {
        for (text, expected) in cases {
            assert_eq!(shape(parts, text, LTR), *expected, "{text}");
        }
    }

    /// Entries that do nothing, and one that marks and goes to state 2.
    const PASS: [u16; 4] = [0, 0, NONE, NONE];
    const MARK: [u16; 4] = [2, flag::MARK, NONE, NONE];

    /// `a` marks, and `b` behind it replaces the marked glyph.
    fn marked_pair() -> Part {
        let states = ["000010", "000010", "000012"];
        contextual("ab", &states, &[PASS, MARK, [0, 0, 0, NONE]], &[("a", "X")])
    }

    /// `b` is replaced anywhere behind `a`.
    fn behind(entries: &[[u16; 4]]) -> Part {
        let states = ["000010", "000010", "030012"];
        contextual("ab", &states, entries, &[("b", "Y")])
    }

    #[test]
    fn a_subtable_runs_in_its_own_order() {
        // R2: by the page or the text, forwards or backwards.
        let (forwards, backwards) = (["X0 b1!", "b0 a1"], ["a0 b1", "b0 X1!"]);
        for (order, shaped, expected) in [
            (0, LTR, forwards),
            (coverage::BACKWARDS, LTR, backwards),
            (coverage::LOGICAL, LTR, forwards),
            (coverage::LOGICAL | coverage::BACKWARDS, LTR, backwards),
            (0, RTL, backwards),
            (coverage::BACKWARDS, RTL, forwards),
            (coverage::LOGICAL, RTL, forwards),
            (coverage::LOGICAL | coverage::BACKWARDS, RTL, backwards),
            (0, DOWN, forwards),
            (coverage::BACKWARDS, DOWN, backwards),
            (coverage::LOGICAL, DOWN, forwards),
        ] {
            let mut part = marked_pair();
            part.0 |= order | coverage::BOTH_AXES;
            let parts = [part];
            let shaped = ["ab", "ba"].map(|text| shape(&parts, text, shaped));
            assert_eq!(shaped, expected, "{order:#x}");
        }
        // R1.
        for (axes, right, down) in [
            (0, "X0", "a0"),
            (coverage::VERTICAL, "a0", "X0"),
            (coverage::BOTH_AXES, "X0", "X0"),
            (coverage::VERTICAL | coverage::BOTH_AXES, "X0", "X0"),
        ] {
            let (kind, body) = mapping("a", "X");
            let parts = [(kind | axes, body)];
            assert_eq!([LTR, DOWN].map(|to| shape(&parts, "a", to)), [right, down]);
        }
    }

    #[test]
    fn a_machine_runs_only_if_the_row_can_start_and_finish_it() {
        // R4: class 1 acts, but only `a` starts it; `b` does nothing in state 0. A
        // piece without `a` would lose what it does (U5).
        let entries = [PASS, [0, 0, NONE, 0], [2, 0, NONE, NONE]];
        let states = ["010020", "010020", "010020"];
        let tables = [("bcd", "YZW")];
        let part = contextual("ab", &states, &entries, &tables);
        all_give(
            std::slice::from_ref(&part),
            &[("cd", "c0 d1"), ("bcd", "b0 c1 d2"), ("cda", "Z0 W1! a2!")],
        );
        // R6: an `a` that is gone starts nothing.
        all_give(&[mapping("a", "X"), part], &[("acd", "X0 c1 d2")]);
        // R5: without `b` nothing acts, so nothing is flagged.
        let part = behind(&[PASS, MARK, [0, 0, NONE, 0], [2, 0, NONE, NONE]]);
        // It costs nothing beside its chain then, as without `a`.
        for letter in ["a", "b", "c"] {
            let work = Work::of_run(1_000);
            let mut long = row(&letter.repeat(1_000), &work);
            let left = work.left();
            substitute(&morx(&vec![part.clone(); 100]), &mut long, LTR, &work);
            assert_eq!(left - work.left(), 16 * 100);
        }
        all_give(
            &[part],
            &[
                ("accc", "a0 c1 c2 c3"),
                ("accab", "a0 c1! c2! a3 Y4!"),
                ("", ""),
            ],
        );
    }

    #[test]
    fn the_end_of_the_text_is_a_step() {
        // S1, MC2: it acts on the last glyph, and only once a mark is set.
        for (mark, expected) in [(0, "b0 a1"), (flag::MARK, "b0 X1")] {
            let entries = [PASS, [2, mark, NONE, NONE], [0, 0, 0, 0]];
            let states = ["00001", "00001", "20001"];
            let part = contextual("a", &states, &entries, &[("a", "X")]);
            all_give(&[part], &[("ba", expected)]);
        }
    }

    #[test]
    fn a_step_that_stays_reads_the_glyph_again_until_the_work_is_spent() {
        // S3.
        let entries = [PASS, [0, flag::STAY, NONE, 0]];
        let states = ["0000111", "0000111"];
        let part = contextual("abc", &states, &entries, &[("abc", "bcX")]);
        all_give(&[part], &[("ac", "X0 X1!")]);
        // S4: `a` stays for ever. The rest is still gone over, and no later
        // subtable runs.
        let entries = [PASS, [0, flag::STAY, NONE, NONE], [0, 0, NONE, 0]];
        let part = contextual("ab", &["000012"; 2], &entries, &[("b", "Y")]);
        let morx = morx(&[part, mapping("d", "X")]);
        for (text, expected) in [("bbaabd", "Y0 Y1! a2 a3 Y4! d5"), ("bd", "Y0 X1")] {
            // Little, so that it is spent soon.
            let work = Work::of_check(0);
            let mut row = row(text, &work);
            substitute(&morx, &mut row, LTR, &work);
            assert_eq!(shown(&row), expected);
        }
    }

    #[test]
    fn classes_past_the_last_and_deleted_glyphs() {
        // S6: `b` has class 9 of 5, `c` is not listed, and both have class 1.
        let entries = [PASS, [2, 0, NONE, NONE], [0, 0, NONE, 0]];
        let (states, tables) = (["00001", "00001", "02001"], [("bc", "YZ")]);
        let mut part = contextual("ab", &states, &entries, &tables);
        // The class of `b`: the header and four offsets, then behind `a`'s unit.
        part.1[20 + 12 + 4 + 3] = 9;
        all_give(&[part], &[("ab", "a0 Y1!"), ("ac", "a0 Z1!"), ("b", "b0")]);
        // S5: a deleted glyph has class 2 as long as the subtables run.
        let entries = [PASS, MARK, [0, 0, 0, NONE]];
        let states = ["000010", "000010", "002010"];
        let part = contextual("ac", &states, &entries, &[("a", "X")]);
        all_give(
            &[mapping("b", "-"), part],
            &[("abc", "X0 c2"), ("ac", "a0 c1")],
        );
    }

    #[test]
    fn a_break_is_unsafe_where_a_fresh_start_would_differ() {
        // U1. `a` leads to state 2, where `b` acts, and `d` to state 3, where
        // the end does.
        let states = ["0000103", "0000103", "0000123", "4300103"];
        let entries = [
            PASS,
            [2, 0, NONE, NONE],
            [0, 0, NONE, 0],
            [3, 0, NONE, NONE],
            [0, 0, NONE, 0],
        ];
        let part = contextual("abd", &states, &entries, &[("b", "Y")]);
        all_give(
            &[part],
            &[
                ("ab", "a0 Y1!"),
                ("cab", "c0 a1 Y2!"),
                ("acb", "a0 c1 b2"),
                ("aab", "a0 a1 Y2!"),
                ("dcc", "d0 c1! c2!"),
                ("adc", "a0 d1 c2!"),
            ],
        );
        // In state 2 `b` stays and gives up, which is as good as a fresh start.
        // `c` goes on in it, which isn't.
        let entries = [PASS, MARK, [0, 0, NONE, 0], [0, flag::STAY, NONE, NONE]];
        let states = ["0000102", "0000102", "0100130"];
        let part = contextual("abd", &states, &entries, &[("d", "Y")]);
        all_give(&[part], &[("abd", "a0 b1 Y2!"), ("acd", "a0 c1! d2!")]);
    }

    /// Random numbers below a bound.
    fn random(mut state: u64) -> impl FnMut(usize) -> usize {
        move |bound| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        }
    }

    /// A machine of a random kind and order over `a` to `c`, so small that states,
    /// marks and pushes meet often.
    fn small(below: &mut impl FnMut(usize) -> usize) -> Part {
        let kind = [REARRANGE, REPLACE, LIGATE, INSERT][below(4)];
        // The flags that only this kind has, and how many numbers its lists have.
        let (own, bound) =
            [(0x000F, 1), (0, 3), (0, 4), (0, 1), (0, 1), (0x0C21, 6)][kind as usize];
        let mut entries = vec![PASS];
        for _ in 0..5 {
            let flags = (below(1 << 16) & below(1 << 16)) as u16 & (0xE000 | own);
            let next = below(3) as u16;
            let mut index = || match below(2) {
                0 if kind != LIGATE => NONE,
                _ => below(bound) as u16,
            };
            entries.push([next, flags, index(), index()]);
        }
        let mut digits = || char::from(b"0000012345"[below(10)]);
        let states: [String; 3] = std::array::from_fn(|_| (0..7).map(|_| digits()).collect());
        let states = states.each_ref().map(String::as_str);
        let (kind, body) = match kind {
            REARRANGE => machine(kind, "abc", &states, &entries, &[]),
            REPLACE => {
                let tables = [("abc", "bXc"), ("ab", "c-"), ("ac", "ba")];
                contextual("abc", &states, &entries, &tables)
            }
            LIGATE => {
                // Each glyph is its own component, by its number.
                let mut action = |ends| ('a', 97, if ends { LAST } else { [0, STORE][below(2)] });
                let actions = [false, true, false, true].map(&mut action);
                let components: Vec<u16> = (0..128).map(|glyph| glyph % 3).collect();
                ligatures("abc", &states, &entries, &actions, &components, "abXc-ba")
            }
            _ => insertion("abc", &states, &entries, "abcXba"),
        };
        (kind | (below(8) as u32) << 28, body)
    }

    #[test]
    fn a_text_cut_at_safe_breaks_gives_the_glyphs_of_the_whole() {
        let mut below = random(0x2545_F491_4F6C_DD1D);
        let (mut breaks, mut safe) = (0, 0);
        for number in 0..2_000 {
            let parts: Vec<Part> = (0..=below(2)).map(|_| small(&mut below)).collect();
            let data = font(&morx(&parts), &[]);
            let directory = Directory::parse(&data, 0).unwrap();
            let font = Font::new(&data, &directory);
            let morx = Morx::check(&font).unwrap();
            let shaped = [LTR, RTL][below(2)];
            // Glyphs, clusters and flags of a text that begins at cluster `from`.
            let shape = |text: &str, from: u32| {
                let work = Work::of_check(0).share();
                let mut row = row(text, &work);
                morx.substitute(&font, "en", shaped, &mut row, &work);
                leave(&mut row, &mut Vec::new(), shaped == RTL);
                let one = |place| (name(row[place].glyph), from + row.cluster(place));
                let glyphs: Vec<_> = (0..row.len()).map(one).collect();
                (!work.spent()).then(|| (glyphs, row.flags()))
            };
            let text: String = (0..2 + below(8))
                .map(|_| char::from(b"abcabcx"[below(7)]))
                .collect();
            let Some((whole, flags)) = shape(&text, 0) else {
                continue;
            };
            let ends = whole.windows(2).zip(&flags[1.min(flags.len())..]);
            for (pair, flag) in ends.filter(|(pair, _)| pair[0].1 < pair[1].1) {
                breaks += 1;
                let cut = pair[1].1;
                let (left, right) = text.split_at(cut as usize);
                if let (false, Some(left), Some(right)) = (flag, shape(left, 0), shape(right, cut))
                {
                    safe += 1;
                    let pieces = [left.0, right.0].concat();
                    assert_eq!(pieces, whole, "{number}: {text} before {cut}");
                }
            }
        }
        assert!(3 * safe > breaks, "{safe} of {breaks}");
    }

    #[test]
    fn a_verb_moves_the_ends_of_its_range() {
        // Apple's table, "Indic Rearrangement Subtable". Without a mark the range
        // begins at the first glyph, and here the end of the text ends it (S1).
        let verbs = [
            "Ax xA",
            "xD Dx",
            "AxD DxA",
            "ABx xAB",
            "ABx xBA",
            "xCD CDx",
            "xCD DCx",
            "AxCD CDxA",
            "AxCD DCxA",
            "ABxD DxAB",
            "ABxD DxBA",
            "ABxCD CDxAB",
            "ABxCD CDxBA",
            "ABxCD DCxAB",
            "ABxCD DCxBA",
        ];
        for (verb, row) in (1..).zip(verbs) {
            for between in ["", "x", "xyz"] {
                let row = row.replace('x', between);
                let (before, after) = row.split_once(' ').unwrap();
                let entries = [PASS, [0, flag::LAST | verb, 0, 0]];
                let letters = "ABCDx";
                let states = ["100000000"; 2];
                let mut part = machine(REARRANGE, letters, &states, &entries, &[]);
                // Every letter starts it: entry 2 leads to state 1.
                part = match before {
                    "" => part,
                    _ => {
                        let entries = [PASS, entries[1], [1, 0, 0, 0]];
                        let states = ["100022222", "100022222"];
                        machine(REARRANGE, letters, &states, &entries, &[])
                    }
                };
                let expected: Vec<_> = after.chars().map(|c| format!("{c}0")).collect();
                assert_eq!(shape(&[part], before, LTR), expected.join(" "), "{verb}");
            }
        }
    }

    #[test]
    fn a_range_stays_marked_and_joins_its_clusters() {
        // `a` marks the first glyph, `c` the last with Ax, `d` the last with
        // ABxCD, and `e` rearranges AxD.
        let entries = [
            PASS,
            [0, flag::MARK, 0, 0],
            [0, flag::LAST | 1, 0, 0],
            [0, flag::LAST | 15, 0, 0],
            [0, 3, 0, 0],
        ];
        let part = machine(REARRANGE, "abcde", &["000010234"; 2], &entries, &[]);
        all_give(
            &[part],
            &[
                ("abbc", "b0 b0 c0 a0"),
                ("abbd", "d0 b0 b0 a0"),
                // MR2: too short, and without a first glyph the run's first.
                ("abd", "a0 b1 d2!"),
                ("bbc", "b0 c0 b0"),
                // MR3, MR1: `e` acts on the same range, and all up to it joins.
                ("abcbe", "a0 c0 b0 b0 e0"),
                // MR5, and no last glyph.
                ("bcae", "c0 b0 a2 e3!"),
                ("abe", "a0 b1 e2!"),
            ],
        );
    }

    #[test]
    fn a_contextual_entry_replaces_the_marked_glyph_first() {
        // MC1: without a mark the run's first is the marked one.
        let entries = [PASS, [0, 0, 0, NONE]];
        let part = contextual("b", &["00001"; 2], &entries, &[("ab", "XY")]);
        all_give(&[part], &[("acb", "X0 c1! b2!"), ("b", "Y0")]);
        // MC3: one glyph replaced twice.
        let entries = [PASS, [2, flag::MARK | flag::STAY, NONE, NONE], [0, 0, 0, 1]];
        let states = ["00001", "00001", "00002"];
        let part = contextual("a", &states, &entries, &[("a", "b"), ("ab", "XY")]);
        all_give(&[part], &[("a", "Y0")]);
        // MC4, MC7: the new mark comes last, and the range is flagged.
        let entries = [PASS, MARK, [2, flag::MARK, 0, NONE]];
        let states = ["000010", "000010", "000020"];
        let part = contextual("ab", &states, &entries, &[("a", "X")]);
        all_give(&[part], &[("aaca", "X0 a1! c2 a3"), ("aaa", "X0 X1! a2!")]);
        // MC6, C2: a marked glyph deleted, and a second subtable marks anew.
        let states = ["000010", "000010", "000012"];
        let entries = [PASS, MARK, [0, 0, 0, NONE]];
        let part = contextual("ab", &states, &entries, &[("a", "-")]);
        all_give(
            &[part.clone(), part],
            &[("cab", "c0 b2!"), ("aab", "a0 b2!")],
        );
    }

    /// `a` pushes, `b` pushes and does the actions from 0, `c` those from 2.
    fn pushes(actions: &[(char, i32, u32)], components: &[u16], names: &str) -> Part {
        let push = flag::MARK;
        let entries = [
            [0, 0, 0, 0],
            [0, push, 0, 0],
            [0, push | flag::LIGATE, 0, 0],
            [0, push | flag::LIGATE, 2, 0],
        ];
        ligatures("abc", &["0000123"; 2], &entries, actions, components, names)
    }

    #[test]
    fn a_list_of_actions_makes_ligatures() {
        // `ab` is X, and X with `c` is W.
        let actions = [('b', 0, 0), ('a', 1, LAST), ('c', 2, 0), ('X', 4, LAST)];
        all_give(
            &[pushes(&actions, &[0, 0, 1, 1, 2], "XYZW")],
            &[
                // ML1: what stands between stays behind it, and joins.
                ("dabd", "d0 X1 d3"),
                ("adb", "X0 d0"),
                // ML2.
                ("abdc", "W0 d0"),
                // ML3: too long a list empties the stack.
                ("dbab", "d0 b1! X2"),
            ],
        );
        // ML4: the first `a` waits for a longer list.
        let actions = [
            ('b', 0, 0),
            ('a', 1, LAST),
            ('c', 2, 0),
            ('X', 1, 0),
            ('a', 0, LAST),
        ];
        all_give(
            &[pushes(&actions, &[0, 0, 1], "XY")],
            &[("aab", "a0 X1"), ("aabc", "Y0"), ("aabac", "a0 X1 a3 c4!")],
        );
        // ML5: the second ligature takes the first for a component.
        let actions = [('b', 0, STORE), ('a', 1, LAST)];
        all_give(
            &[pushes(&actions, &[1, 1], "XYZ")],
            &[("ab", "Z0"), ("adb", "Z0 d0")],
        );
        // ML9: what lies outside ends a list. What it stored stays, and else the
        // stack is as it was, so that the second `b` still finds both.
        let actions = [
            ('b', 0, STORE),
            ('a', 1 << 20, LAST),
            ('c', 1, STORE),
            ('b', 0, LAST),
        ];
        all_give(
            &[pushes(&actions, &[0, 0x4000], "X")],
            &[("ab", "a0 X1!"), ("ac", "a0 c1!")],
        );
        let actions = [('b', 0, 0), ('a', 1, LAST), ('c', 1 << 20, LAST)];
        let mut part = pushes(&actions, &[0, 0], "X");
        all_give(&[part.clone()], &[("acb", "a0 c1! b2!")]);
        // The same, but `c` pushes nothing.
        let entry = part.1.windows(6).position(|w| w == [0, 0, 0xA0, 0, 0, 2]);
        part.1[entry.unwrap() + 2] = 0x20;
        all_give(&[part], &[("acb", "X0 c0")]);
    }

    #[test]
    fn a_glyph_pushed_twice_is_one_component() {
        // ML6: `a` stays once in state 2 and is pushed again.
        let push = flag::MARK;
        let entries = [
            [0, 0, 0, 0],
            [2, push | flag::STAY, 0, 0],
            [0, push | flag::LIGATE, 0, 0],
            [0, push, 0, 0],
        ];
        let states = ["000012", "000012", "000032"];
        let actions = [('b', 0, 0), ('a', 1, LAST)];
        let part = ligatures("ab", &states, &entries, &actions, &[0, 0], "X");
        all_give(&[part], &[("ab", "X0"), ("b", "b0")]);
        // ML7: the end of the text pushes and does nothing.
        let states = ["200011"; 2];
        let entries = [[0, 0, 0, 0], [0, push, 0, 0], [0, flag::LIGATE, 0, 0]];
        let part = ligatures("ab", &states, &entries, &actions, &[0, 0], "X");
        all_give(&[part], &[("ab", "a0 b1!")]);
    }

    /// `a` marks, and `b` behind it inserts by `entry`.
    fn inserting(flags: u16, current: u16, marked: u16, glyphs: &str) -> Part {
        let entries = [PASS, MARK, [0, flags, current, marked], [2, 0, NONE, NONE]];
        insertion("ab", &["000010", "000010", "030012"], &entries, glyphs)
    }

    #[test]
    fn a_list_goes_before_or_after_its_glyph() {
        const BEFORE: u16 = flag::CURRENT_BEFORE;
        const MARKED: u16 = flag::MARKED_BEFORE;
        for (part, text, expected) in [
            // MI1, MI2.
            (inserting(2 << 5, 0, NONE, "XY"), "abc", "a0 b1! X1! Y1! c2"),
            (
                inserting(BEFORE | 2 << 5, 0, NONE, "XY"),
                "abc",
                "a0 X1! Y1! b1! c2",
            ),
            (inserting(2, NONE, 0, "XY"), "adb", "a0 X0 Y0 d1! b2!"),
            (
                inserting(MARKED | 2, NONE, 0, "XY"),
                "adb",
                "X0 Y0 a0 d1! b2!",
            ),
            // MI3.
            (
                inserting(MARKED | BEFORE | 1 << 5 | 1, 0, 1, "XY"),
                "adb",
                "Y0 a0 d1! X2! b2!",
            ),
            // MI4: it flags from the mark on, and inserts nothing.
            (inserting(1 << 5, NONE, 0, "XY"), "adb", "a0 d1! b2!"),
            // MI8.
            (inserting(31 << 5, 0x4000, NONE, "XY"), "ab", "a0 b1!"),
            // MI11: it takes the rest of the list and `b` behind it along.
            (
                inserting(BEFORE | 3 << 5, 0, NONE, "X-Y"),
                "abc",
                "a0 X1! c2",
            ),
            (inserting(3 << 5, 0, NONE, "X-Y"), "abc", "a0 b1! X1! c2"),
        ] {
            assert_eq!(shape(&[part], text, LTR), expected);
        }
    }

    #[test]
    fn an_index_alone_flags_from_the_mark_on() {
        // MI4, at glyphs that the table doesn't list.
        let entries = [PASS, [0, 0, NONE, 0], [0, 1, NONE, 0]];
        let part = insertion("a", &["01002"; 2], &entries, "X");
        all_give(&[part], &[("acc", "a0 X0 c1! c2!")]);
    }

    #[test]
    fn an_insertion_moves_the_mark_and_the_next_step() {
        // MI5: `b` stays, and the next step is at the first new glyph if they go
        // before it, and at `b` again if behind. In state 3 X and `b` each get
        // one.
        for (flags, expected) in [
            (flag::CURRENT_BEFORE, "a0 Z1! X1! b1! c2"),
            (0, "a0 Y1! b1! X1! c2"),
        ] {
            let before = flag::CURRENT_BEFORE | 1 << 5;
            let entries = [
                PASS,
                [2, 0, NONE, NONE],
                [3, flag::STAY | flags | 1 << 5, 0, NONE],
                [0, before, 1, NONE],
                [0, before, 2, NONE],
            ];
            let states = ["0000010", "0000010", "0000002", "0000403"];
            let part = insertion("Xab", &states, &entries, "XYZ");
            all_give(&[part], &[("abc", expected)]);
        }
        // MI6: at the end of the text the list goes behind the last glyph.
        for before in [0, flag::CURRENT_BEFORE] {
            let entries = [
                PASS,
                MARK,
                [0, before | 1 << 5, 0, NONE],
                [2, 0, NONE, NONE],
            ];
            let part = insertion("a", &["00001", "00001", "23001"], &entries, "X");
            all_give(&[part], &[("ab", "a0 b1! X1!")]);
        }
        // MI10 there: X goes behind the last glyph of the marked list, and leaves
        // with it (MI11).
        for (list, expected) in [("XY", "a0 b1 Y1 X1"), ("X-", "a0 b1")] {
            let entries = [PASS, MARK, [0, 1 << 5 | 1, 0, 1]];
            let part = insertion("b", &["00001", "00001", "20001"], &entries, list);
            all_give(&[part], &[("ab", expected)]);
        }
        // MI9: the new mark is where the current glyph was.
        let marks = flag::MARK | flag::MARKED_BEFORE | 1;
        let entries = [
            PASS,
            [0, flag::MARK, NONE, NONE],
            [0, marks, NONE, 0],
            [0, flag::MARKED_BEFORE | 1, NONE, 1],
        ];
        let part = insertion("abc", &["0000123"; 2], &entries, "XY");
        all_give(
            &[part],
            &[
                ("abc", "X0 Y0 a0 b1! c2!"),
                ("adbdc", "X0 a0 Y1! d1! b2! d3! c4!"),
            ],
        );
        // MI10: the last glyph inserted behind the current one is current then.
        let entries = [
            PASS,
            [2, flag::MARK | flag::STAY, NONE, NONE],
            [0, flag::CURRENT_BEFORE | 1 << 5 | 2, 2, 0],
        ];
        let part = insertion("a", &["00001", "00001", "00002"], &entries, "XYZ");
        all_give(&[part], &[("ab", "a0 X0 Z0 Y0 b1")]);
    }

    #[test]
    fn an_insertion_past_the_limit_leaves_the_entry_undone() {
        // A list of 31 at each of 1.000 glyphs is within 400 for each character.
        // One for each of the new glyphs in turn is not.
        let entries = [
            PASS,
            [0, flag::STAY | flag::CURRENT_BEFORE | 31 << 5, 0, NONE],
        ];
        let part = insertion("a", &["00001"; 2], &entries, &"a".repeat(31));
        let work = Work::of_run(2);
        let mut row = row("ab", &work);
        substitute(&morx(&[part, mapping("b", "X")]), &mut row, LTR, &work);
        assert!(work.spent());
        // 10.800 glyphs at most, and 31 at a time.
        assert_eq!(row.len(), 2 + 31 * 348);
        assert_eq!(row[row.len() - 1].glyph, glyph('b'));
    }

    #[test]
    fn a_deleted_place_leaves_whatever_stands_there() {
        // D3: `a` is deleted, then `b` pushes behind it and the two make X.
        let entries = [
            [0, 0, 0, 0],
            [0, flag::MARK, 0, 0],
            [0, flag::MARK | flag::LIGATE, 0, 0],
        ];
        let actions = [('b', 0, 0), ('-', 1, LAST)];
        let states = ["00102"; 2];
        let part = ligatures("b", &states, &entries, &actions, &[0, 0], "X");
        all_give(&[mapping("a", "-"), part], &[("cab", "c0")]);
        // What is inserted beside it leaves too.
        let entries = [PASS, [0, 1 << 5, 0, NONE]];
        let part = insertion("b", &["00101"; 2], &entries, "X");
        all_give(&[mapping("a", "-"), part], &[("cab", "c0 b2! X2!")]);
        // S8, MN1.
        all_give(&[mapping("ab", ".-")], &[("cabc", "c0 .1 c3")]);
        all_give(&[mapping("ab", "--")], &[("ab", ""), ("abc", "c0")]);
    }

    #[test]
    fn glyphs_leave_in_the_order_of_the_page() {
        // D1: `abc` with `b` deleted, from left to right and from right to left.
        for (backwards, expected) in [(false, "a0 c2"), (true, "a0 c1")] {
            let work = Work::of_run(3);
            let mut row = row("abc", &work);
            substitute(&morx(&[mapping("b", "-")]), &mut row, LTR, &work);
            assert_eq!(shown(&row), "a0 -1 c2");
            let mut placed = [10, 11, 12].map(|x_advance| ShapedGlyph {
                x_advance,
                ..ShapedGlyph::default()
            });
            let mut placed: Vec<_> = placed.iter_mut().map(|glyph| *glyph).collect();
            leave(&mut row, &mut placed, backwards);
            assert_eq!(shown(&row), expected);
            let advances: Vec<_> = placed.iter().map(|glyph| glyph.x_advance).collect();
            assert_eq!(advances, [10, 12]);
        }
    }

    #[test]
    fn lookup_tables_of_every_format() {
        // S7. Glyph 5 gives 50, 6 gives 60, and 4 and 7 nothing.
        let long_unit = [6, 6, 2, 0, 0, 0, 5, 50, 9, 6, 60, 9];
        for table in [
            &[2, 6, 2, 0, 0, 0, 5, 5, 50, 6, 6, 60][..],
            // With an end marker that is counted.
            &[2, 6, 3, 0, 0, 0, 5, 5, 50, 6, 6, 60, NONE, NONE, 9],
            &[4, 6, 1, 0, 0, 0, 6, 5, 18, 50, 60],
            &[4, 6, 2, 0, 0, 0, 6, 5, 24, NONE, NONE, 9999, 50, 60],
            &[6, 4, 2, 0, 0, 0, 5, 50, 6, 60],
            &[6, 4, 3, 0, 0, 0, 5, 50, 6, 60, NONE, 9],
            &long_unit,
            &[8, 5, 2, 50, 60],
        ] {
            let data = words(table.iter().copied());
            let values = Values::read(&data, 128).unwrap();
            assert!(
                values.check(&Work::of_check(0), |_| 0).is_some(),
                "{table:?}"
            );
            let given = [4, 5, 6, 7, NONE].map(|glyph| values.get(glyph));
            assert_eq!(given, [None, Some(50), Some(60), None, None], "{table:?}");
        }
        // Format 0 lists the font's glyphs, 10 and unknown formats none.
        let data = words([0, 10, 11, 12]);
        let values = Values::read(&data, 2).unwrap();
        assert_eq!([0, 1, 2].map(|g| values.get(g)), [Some(10), Some(11), None]);
        for table in [&[10, 2, 5, 1, 50][..], &[5]] {
            let data = words(table.iter().copied());
            assert_eq!(Values::read(&data, 128).unwrap().get(5), None);
        }
        // X16, and tables cut off.
        for table in [
            &[0, 10, 11][..],
            &[2, 4, 1, 0, 0, 0, 5, 50],
            &[6, 2, 1, 0, 0, 0, 5, 50],
            &[6, 4, 2, 0, 0, 0, 5, 50],
            &[8, 5, 2, 50],
            &[10, 0, 5, 1, 50],
            &[10, 5, 5, 1, 50, 0, 0],
            &[10, 4, 5, 1, 50],
        ] {
            let data = words(table.iter().copied());
            let values = Values::read(&data, 3);
            let sound = values.and_then(|values| values.check(&Work::of_check(0), |_| 0));
            assert!(sound.is_none(), "{table:?}");
        }
        // X16: a segment that is turned, or has only one of its values, gives none.
        // The one behind it counts, for a check as for a step.
        for (last, first) in [(5, 6), (6, 5)] {
            let data = words([4, 6, 2, 0, 0, 0, last, first, 24, 9, 9, 24, 90]);
            let values = Values::read(&data, 128).unwrap();
            let [sieve, _] = values.check(&Work::of_check(0), |_| 1).unwrap();
            let given = [5, 6, 9].map(|glyph| (sieve.may_hold(glyph), values.get(glyph)));
            assert_eq!(given, [(false, None), (false, None), (true, Some(90))]);
        }
    }

    #[test]
    fn a_chain_is_set_by_the_language_and_the_direction() {
        // F7, G1, G2.
        for (tag, language, holds) in [
            ("tr", "tr", true),
            ("tr", "TR_cy.utf8", true),
            ("tr", "trv", false),
            ("EN_us", "en-US-posix", true),
            ("en-US", "en", false),
            ("tr\0", "tr", true),
            ("tr-", "tr-cy", false),
            ("tr", "", false),
            ("", "tr", false),
            ("", "", true),
            (".tr", "", true),
        ] {
            assert_eq!(speaks(tag.as_bytes(), language), holds, "{tag} {language}");
        }
        let tags = |version, [first, second]: [u16; 2]| {
            let mut ltag = Bytes::default();
            ltag.u32(version).u32(0).u32(2);
            ltag.u16(20).u16(first).u16(22).u16(second);
            ltag.bytes(b"trno");
            ltag.0
        };
        let sound = tags(1, [2, 2]);
        // The first record is off, the second on, the third past the list, the
        // fourth is none, the fifth is no language's, and the last is on in a
        // vertical run (G3).
        let records = [
            [39, 1, 0b01, !0],
            [39, 2, 0b10, !0b01],
            [39, 3, 0b100, !0],
            [39, 0, 0b1000, !0],
            [38, 2, 0b1_0000, !0],
            [4, 0, 0b100_0000, !0],
        ];
        let table = table(2, &[(0b10_0001, &records, &[])]);
        let on_in = |shaped, ltag: &[u8], language| {
            let data = font(&table, ltag);
            let directory = Directory::parse(&data, 0).unwrap();
            let morx = Morx::check(&Font::new(&data, &directory)).unwrap();
            morx.chains[0].on(ltag, language, shaped)
        };
        let on = |ltag: &[u8], language| on_in(LTR, ltag, language);
        assert_eq!(on_in(DOWN, &sound, "no-NO"), 0b110_0010);
        assert_eq!(on(&sound, "no-NO"), 0b10_0010);
        assert_eq!(on(&sound, "tr"), 0b10_0001);
        assert_eq!(on(&sound, ""), 0b10_0101);
        // X13: a tag outside is none, and the others count, but none of version 0.
        assert_eq!(on(&tags(1, [5, 2]), "no"), 0b10_0010);
        for ltag in [tags(1, [2, 3]), tags(0, [2, 2])] {
            assert_eq!(on(&ltag, "no"), 0b10_0001);
            assert_eq!(on(&ltag, ""), 0b10_0110);
        }
    }

    #[test]
    fn chains_run_in_order_each_with_its_flags() {
        // F9.
        let chains: [Chain; 3] = [
            (1, &[], &[mapping("a", "b")]),
            (2, &[], &[mapping("b", "Y")]),
            (3, &[], &[mapping("b", "X")]),
        ];
        let work = Work::of_run(1);
        let mut row = row("a", &work);
        substitute(&table(2, &chains), &mut row, LTR, &work);
        assert_eq!(shown(&row), "X0");
    }

    #[test]
    fn a_bad_part_takes_nothing_beside_it() {
        // X1: a part that is there takes `a`, and the one behind it always `b`.
        let there = |part: Part| match &*shape(&[part, mapping("b", "Y")], "ab", LTR) {
            "X0 Y1" => true,
            "a0 Y1" => false,
            other => panic!("{other}"),
        };
        let pair = |states: &[&str], entries: &[[u16; 4]]| {
            there(contextual("ab", states, entries, &[("a", "X")]))
        };
        let act = [0, 0, NONE, 0];
        assert!(pair(&["000010"; 2], &[PASS, act]));
        // X2: fewer classes than 4, an entry and a state outside.
        assert!(!pair(&["000"; 2], &[PASS, act]));
        assert!(!pair(&["000019", "000010"], &[PASS, act]));
        assert!(!pair(&["000012"; 2], &[PASS, act, [999, 0, NONE, NONE]]));
        // An entry and a state that nothing names, and a state between two that
        // are named.
        assert!(pair(&["000010"; 2], &[PASS, act, [999, 0, NONE, NONE]]));
        assert!(pair(&["000010", "000090"], &[PASS, act]));
        let entries = [PASS, [2, 0, NONE, 0]];
        assert!(!pair(&["000010", "000090", "000000"], &entries));
        // X3: the table for the marked glyph lies outside, and has too few units.
        assert!(pair(&["000010"; 2], &[PASS, [0, 0, 0x4000, 0]]));
        assert!(!pair(&["000010"; 2], &[PASS, [0, 0, NONE, 0x4000]]));
        let tables = [words([6, 4, 0x7FFF, 0, 0, 0]), letters_to("a", "X")];
        for (indices, takes) in [([0, 1], true), ([1, 0], true), ([NONE, 0], false)] {
            let entries = [PASS, [0, 0, indices[0], indices[1]]];
            let lists = [listed(0, &tables)];
            let part = machine(REPLACE, "a", &["00001"; 2], &entries, &lists);
            assert_eq!(there(part), takes, "{indices:?}");
        }
        // X4, X16: types and formats that are not defined, and a table cut short.
        assert!(!there((3, vec![0xFF; 4])) && !there((MAP, words([5]))));
        assert!(!there((MAP, words([6, 4, 0x7FFF, 0, 0, 0, 97, 88]))));
    }

    #[test]
    fn a_list_at_offset_0_is_none() {
        // X10, ML9, MI8: with one a subtable flags nothing, and with a list
        // outside it acts, but in vain.
        let ligature = pushes(&[('b', 0, 0), ('a', 1, LAST)], &[0, 0], "X");
        let insertion = inserting(2 << 5, 0, NONE, "XY");
        for ((kind, body), lists, sound) in [(ligature, 3, "X0"), (insertion, 1, "a0 b1! X1! Y1!")]
        {
            all_give(&[(kind, body.clone())], &[("ab", sound)]);
            for list in 0..lists {
                for (byte, expected) in [(0x70, "a0 b1!"), (0, "a0 b1")] {
                    let mut body = body.clone();
                    body[16 + 4 * list..20 + 4 * list].fill(byte);
                    all_give(&[(kind, body)], &[("ab", expected)]);
                }
            }
        }
    }

    #[test]
    fn lengths_and_counts_of_a_table() {
        let first = [mapping("a", "X"), mapping("b", "Y")];
        let second = [mapping("c", "Z")];
        let good = table(2, &[(1, &[], &first), (1, &[], &second)]);
        let gives = |bytes: &[u8]| shape_by(bytes, "abc", LTR);
        let long = good.len() as u32;
        // The bytes of 32-bit fields: the count of chains, the first one's length,
        // records and subtables, and its first subtable's length.
        for (at, value, expected) in [
            (4, 2, "X0 Y1 Z2"),
            // X5: a length that is too short for a header, or leads outside, ends
            // the chains or the subtables, but takes not even its own.
            (12, 15, "X0 Y1 c2"),
            (12, long - 8, "X0 Y1 c2"),
            (12, long - 7, "X0 Y1 c2"),
            (24, 11, "X0 b1 Z2"),
            (24, long - 24, "X0 b1 Z2"),
            (24, long - 23, "X0 b1 Z2"),
            // X7: and so does the end of the table.
            (4, 1, "X0 Y1 c2"),
            (4, 0, "a0 b1 c2"),
            (4, u32::MAX, "X0 Y1 Z2"),
            (20, 1, "X0 b1 Z2"),
            (20, 0, "a0 b1 Z2"),
            (20, u32::MAX, "X0 Y1 Z2"),
            // X9.
            (16, 1, "a0 b1 Z2"),
            (16, u32::MAX, "a0 b1 Z2"),
        ] {
            let mut bytes = good.clone();
            bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
            assert_eq!(gives(&bytes), expected, "{value} at {at}");
        }
        assert_eq!(gives(&good[..good.len() - 1]), "X0 Y1 c2");
        assert!(checked(&[]).is_none() && checked(&good[..7]).is_none());
        // X6: the content of the last subtable begins behind its length.
        let mut bytes = good.clone();
        bytes[96..100].copy_from_slice(&12_u32.to_be_bytes());
        assert_eq!(gives(&bytes), "X0 Y1 Z2");
        // X5: a sound chain or subtable where a length that is too short leads is not
        // there either.
        let one = morx(&first[..1]);
        assert_eq!(gives(&one), "X0 b1 c2");
        let subtable = [&one[..24], &4_u32.to_be_bytes(), &one[24..]].concat();
        let chain = [&one[..8], &words([0, 1, 0, 8]), &one[8..]].concat();
        for (at, mut bytes) in [(20, subtable), (4, chain)] {
            bytes[at..at + 4].copy_from_slice(&2_u32.to_be_bytes());
            assert_eq!(gives(&bytes), "a0 b1 c2", "{at}");
        }
        // X8.
        for (version, counts) in [(0, false), (1, true), (3, true)] {
            bytes[1] = version;
            assert_eq!(checked(&bytes).is_some(), counts, "{version}");
        }
    }

    #[test]
    fn a_check_reads_no_more_than_its_limit() {
        // X15: one class table of 6.000 bytes, which 2 and 1.000 subtables share.
        let classes = singles(&"a".repeat(1_500), std::iter::repeat(4));
        for (times, expected) in [(2, "X0 Y1"), (1_000, "X0 b1")] {
            let mut parts = vec![machine(REARRANGE, "", &["00000"], &[[0; 4]], &[]); times];
            let last = mapping("b", "Y");
            let own = parts[0].1.len();
            for (number, (_, body)) in parts.iter_mut().enumerate() {
                // Behind itself, those that follow it and the last one.
                let behind = (times - number - 1) * (12 + own) + 12 + last.1.len();
                body[4..8].copy_from_slice(&((own + behind) as u32).to_be_bytes());
            }
            parts.insert(0, mapping("a", "X"));
            parts.push(last);
            let mut table = morx(&parts);
            table.extend(&classes);
            assert_eq!(shape_by(&table, "ab", LTR), expected, "{times}");
        }
        // Of 100 chains that share 1.300 subtables no more is kept either.
        let mut shared = Bytes::default();
        shared.u32(2 << 16).u32(100);
        for _ in 0..1_300 {
            shared.u32(4).u32(260).u32(0).u32(1_300).u32(20);
        }
        let limit = 44 * shared.0.len() + 10_000;
        let tables = [(b"maxp", words([0, 0x5000, 1])), (b"morx", shared.0)];
        let data = sfnt(0x0001_0000, &tables);
        let directory = Directory::parse(&data, 0).unwrap();
        let chains = Morx::check(&Font::new(&data, &directory)).unwrap().chains;
        let kept: usize = chains.iter().map(|chain| chain.subtables.len()).sum();
        assert!((1_300..=limit / size_of::<Subtable>()).contains(&kept));
        // X14: any number of subtables.
        let many = checked(&morx(&vec![mapping("a", "X"); 70_000])).unwrap();
        assert_eq!(many.chains[0].subtables.len(), 70_000);
    }

    /// Subtables of all kinds that act all over a text of `ab`, each by itself.
    fn busy() -> [Part; 9] {
        let push = flag::MARK | flag::LIGATE;
        let chained = [('a', 0, 0), ('a', 0, LAST)];
        [
            mapping("ab", "X-"),
            marked_pair(),
            machine(
                REARRANGE,
                "ab",
                &["000012"; 2],
                &[PASS, [0, flag::MARK, 0, 0], [0, flag::LAST | 3, 0, 0]],
                &[],
            ),
            pushes(&[('b', 0, 0), ('a', 1, LAST)], &[0, 0], "X"),
            // All of the text into one ligature.
            ligatures(
                "ab",
                &["000011"; 2],
                &[[0; 4], [0, push, 0, 0]],
                &chained,
                &[0; 128],
                "a",
            ),
            inserting(flag::CURRENT_BEFORE | 2 << 5 | 1, 0, 1, "XYZ"),
            inserting(flag::MARKED_BEFORE | 1, NONE, 0, "X"),
            // A range that grows, and a mark that stays behind.
            machine(
                REARRANGE,
                "ab",
                &["000011"; 2],
                &[PASS, [0, flag::LAST | 7, 0, 0]],
                &[],
            ),
            insertion(
                "ab",
                &["000010", "000010", "033332"],
                &[PASS, MARK, [2, 1 << 5 | 1, 0, 1], [2, 0, NONE, NONE]],
                "XY",
            ),
        ]
    }

    #[test]
    fn a_subtable_costs_the_same_for_each_glyph() {
        // Each `b` joins the last ligature and the `a` before it, so it grows on
        // both sides.
        let entries = [
            [0, 0, 0, 0],
            [0, flag::MARK, 0, 0],
            [0, flag::MARK | flag::LIGATE, 0, 0],
        ];
        let actions = [0, 0, LAST].map(|flags| ('a', 97, flags));
        let grows = ligatures("ab", &["000012"; 2], &entries, &actions, &[0; 128], "X");
        let mixed = |pairs| "ab".repeat(pairs);
        let sorted = |pairs| "a".repeat(pairs) + &"b".repeat(pairs);
        let busy = busy().map(|part| (part, mixed as fn(usize) -> String));
        let parts = busy
            .into_iter()
            .chain([(grows, sorted as fn(usize) -> String)]);
        for (number, (part, text)) in parts.enumerate() {
            let table = morx(&[part]);
            let cost = |pairs: usize| {
                let work = Work::of_run(2 * pairs);
                let mut row = row(&text(pairs), &work);
                let left = work.left();
                substitute(&table, &mut row, LTR, &work);
                let mut placed = vec![ShapedGlyph::default(); row.len()];
                leave(&mut row, &mut placed, true);
                assert_eq!(placed.len(), row.len());
                assert!(!work.spent());
                left - work.left()
            };
            let (short, long) = (cost(500), cost(5_000));
            assert!(long < 11 * short, "{number}: {short}, {long}");
        }
    }

    #[test]
    fn damaged_tables_and_odd_text_come_to_an_end() {
        let mut below = random(0x9E37_79B9_7F4A_7C15);
        let parts = busy();
        let mut counted = 0;
        for _ in 0..2_000 {
            let some: Vec<Part> = (0..=below(3))
                .map(|_| {
                    let (kind, body) = parts[below(parts.len())].clone();
                    (kind | (below(16) as u32) << 28, body)
                })
                .collect();
            let mut bytes = morx(&some);
            for _ in 0..below(6) {
                let at = below(bytes.len());
                bytes[at] = [0, 1, 2, 0x40, 0x80, 0xFF, below(256) as u8][below(7)];
            }
            bytes.truncate(bytes.len() - below(20) / 19 * below(40));
            let text: String = (0..below(12))
                .map(|_| char::from(b"abcX-."[below(6)]))
                .collect();
            let shaped = [LTR, RTL, DOWN][below(3)];
            let data = font(&bytes, &[]);
            let directory = Directory::parse(&data, 0).unwrap();
            let font = Font::new(&data, &directory);
            let Some(mut morx) = Morx::check(&font) else {
                continue;
            };
            counted += 1;
            let mut shape = |sieved: bool| {
                let subtables = morx
                    .chains
                    .iter_mut()
                    .flat_map(|chain| &mut chain.subtables);
                for subtable in subtables.filter(|_| !sieved) {
                    subtable.sieves = [Sieve::ALL; 2];
                }
                // The budget of a check is small, and any will do.
                let work = Work::of_check(10);
                let mut row = row(&text, &work);
                morx.substitute(&font, "en", shaped, &mut row, &work);
                leave(&mut row, &mut Vec::new(), shaped == RTL);
                let clusters: Vec<u32> = (0..row.len()).map(|place| row.cluster(place)).collect();
                assert!(clusters.is_sorted() && row.len() <= 14_000);
                let within = |&cluster: &u32| (cluster as usize) < text.len();
                assert!(clusters.iter().all(within));
                (!work.spent()).then(|| shown(&row))
            };
            // What the sieves let pass changes nothing.
            if let (Some(sieved), Some(all)) = (shape(true), shape(false)) {
                assert_eq!(sieved, all, "{text}");
            }
        }
        assert!(counted > 500, "{counted}");
    }
}

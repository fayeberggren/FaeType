//! What a recipe's runs find out about the font, held for the next ones: the
//! entries that can act on a glyph before another, and what pairs that need no
//! more tries add.
//!
//! An entry too many costs a try, one too few is an error. So whatever isn't
//! known leaves every entry on.

use std::mem::take;
use std::ops::Range;

use super::ledger::{Ledger, Words};
use super::row::{ASK, Row};
use super::rules::begins;
use super::{Job, Open, Place, Recipe, Record, Saw, Tried, history};
use crate::lookup::Seed;

/// Stands for the next glyph in a pair whose first one the row or the syllable
/// ends with.
const END: u16 = 65_534;

/// Stands for a next glyph whose number says too little: one that may be stepped
/// over, an inserted circle, and the glyphs of these two numbers.
const UNSEEN: u16 = 65_535;

/// What the runs of one recipe keep, all with the same coordinates.
#[derive(Debug)]
pub(super) struct Held {
    /// For a glyph and the next one the number of a set, and the sum that those
    /// add which the set leaves out for it.
    pairs: Ledger,
    /// Each different set of entries once, a bit each in words of 32. The
    /// first is empty.
    sets: Words,
    /// A bit for each glyph that is known to begin nothing, as most ideographs.
    idle: Vec<u64>,
    /// For each 64 entries.
    turns: Vec<Turns>,
    /// Room for a set at work.
    spare: Vec<u32>,
    /// The bytes that it may hold.
    most: usize,
}

/// When 64 entries are on, a bit each.
#[derive(Debug, Default)]
struct Turns {
    /// On at every glyph.
    whole: u64,
    /// Those on where one of these switches is.
    switched: Vec<(u32, u64)>,
}

/// What is known of a glyph before another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pair {
    /// The number of its set.
    set: u16,
    sum: i16,
}

impl Pair {
    fn read(value: u32) -> Pair {
        Pair {
            set: (value >> 16) as u16,
            sum: value as i16,
        }
    }

    fn value(self) -> u32 {
        u32::from(self.set) << 16 | u32::from(self.sum as u16)
    }

    /// Its sum with `more`, unless the two come to 0: that would say that no
    /// entry adds anything, and those that do also flag the glyph.
    fn plus(self, more: i16) -> Option<i16> {
        let sum = self.sum.checked_add(more)?;
        (sum != 0 || more == 0).then_some(sum)
    }
}

/// Never 0 but for glyph 65.535 before what is [`UNSEEN`], which isn't kept.
fn key(glyph: u16, next: u16) -> u32 {
    !(u32::from(glyph) << 16 | u32::from(next))
}

impl Held {
    /// An empty one for `recipe`, for `most` bytes. O(entries × different
    /// switches).
    pub fn new(recipe: &Recipe, most: usize) -> Held {
        let turns = recipe.entries.chunks(64).map(|entries| {
            let mut turns = Turns::default();
            for (number, entry) in entries.iter().enumerate() {
                let bit = 1 << number;
                let same = |its: &&mut (u32, u64)| its.0 == entry.switches;
                match turns.switched.iter_mut().find(same) {
                    _ if entry.switches == 0 => turns.whole |= bit,
                    Some(its) => its.1 |= bit,
                    None => turns.switched.push((entry.switches, bit)),
                }
            }
            turns
        });
        let seed = Seed::new();
        let mut held = Held {
            pairs: Ledger::new(seed),
            sets: Words::new(seed),
            idle: Vec::new(),
            turns: turns.collect(),
            spare: Vec::new(),
            most,
        };
        held.number(&vec![0; 2 * held.turns.len()]);
        held
    }

    pub fn bytes(&self) -> usize {
        self.pairs.bytes() + self.sets.bytes() + size_of_val(&self.idle[..])
    }

    /// Whether anything more may be kept, if the run has work left.
    pub fn has_room(&self) -> bool {
        self.bytes() < self.most
    }

    fn is_idle(&self, glyph: u16) -> bool {
        let bits = self.idle.get(usize::from(glyph / 64));
        bits.is_some_and(|bits| bits >> (glyph % 64) & 1 != 0)
    }

    /// Notes that no entry begins at `glyph`. O(1), and O(glyphs of the font)
    /// when it grows.
    fn set_idle(&mut self, glyph: u16) {
        let word = usize::from(glyph / 64);
        if self.idle.len() <= word {
            self.idle.resize(word + 1, 0);
        }
        self.idle[word] |= 1 << (glyph % 64);
    }

    fn pair(&self, glyph: u16, next: u16) -> Option<Pair> {
        self.pairs.get(key(glyph, next)).map(Pair::read)
    }

    /// Where the set of that number stands in `sets`.
    fn place(&self, number: u16) -> u32 {
        u32::from(number) * (2 * self.turns.len() as u32 + 1)
    }

    /// The entries of `word` in a set that are on with these `switches`.
    /// O(different switches).
    fn entries(&self, number: u16, word: usize, switches: u32) -> u64 {
        let half = |at| u64::from(self.sets.asked(self.place(number), at));
        let turns = &self.turns[word];
        let switched = turns.switched.iter();
        let on = switched
            .filter(|its| its.0 & switches != 0)
            .fold(turns.whole, |on, its| on | its.1);
        (half(2 * word) | half(2 * word + 1) << 32) & on
    }

    /// The number of `set`, if there is room for it. O(entries / 32).
    fn number(&mut self, set: &[u32]) -> Option<u16> {
        if !self.has_room() {
            return None;
        }
        let place = self.sets.keep(set, &[])? as usize;
        u16::try_from(place / (set.len() + 1)).ok()
    }

    /// Notes that entry `number` needs no more tries at the pair, as all it does
    /// is to add `sum`. O(entries / 32).
    fn settle(&mut self, glyph: u16, next: u16, number: u16, sum: i16) {
        let Some(pair) = self.pair(glyph, next) else {
            return;
        };
        let mut set = take(&mut self.spare);
        set.clear();
        set.extend_from_slice(self.sets.entry(self.place(pair.set))[0]);
        let (word, bit) = (usize::from(number / 32), 1 << (number % 32));
        // Another place of the row can have settled it before.
        let new = set[word] & bit != 0;
        set[word] &= !bit;
        if new
            && let Some(sum) = pair.plus(sum)
            && let Some(set) = self.number(&set)
        {
            self.pairs
                .change(key(glyph, next), Pair { set, sum }.value());
        }
        self.spare = set;
    }

    /// As the function [`mark`].
    fn mark(&mut self, job: &mut Job, word: usize) -> u64 {
        job.row.stand_for(word);
        let places = job.row.stretch();
        job.work.pass(2 * places.len() as u64);
        let mut all = 0;
        for place in places {
            let mut entries = job.row.mark_at(place);
            if entries == ASK {
                let sum;
                (entries, sum) = self.ask(job, place, word).unwrap_or((ASK, 0));
                job.row.mark(place, entries, sum);
            }
            all |= entries;
        }
        all
    }

    /// The entries of `word` that may act on the glyph at `place`, and what the
    /// others add to it. `None` if it isn't known. O(1) for a known pair, but for
    /// the switches.
    #[inline]
    fn ask(&mut self, job: &mut Job, place: Place, word: usize) -> Option<(u64, i16)> {
        let record = job.row[place];
        // It has no class, whatever `GDEF` says of its glyph.
        if record.is(history::CIRCLE) {
            return None;
        }
        if self.is_idle(record.glyph) {
            return Some((0, 0));
        }
        let next = behind(&job.row, place);
        let pair = match self.pair(record.glyph, next) {
            Some(pair) => pair,
            None => self.meet(job, &record, next)?,
        };
        Some((self.entries(pair.set, word, record.switches), pair.sum))
    }

    /// What is known of the glyph of `record` before `next`, which it wasn't met
    /// with yet: all that begin at the glyph may act on it.
    #[cold]
    #[inline(never)]
    fn meet(&mut self, job: &mut Job, record: &Record, next: u16) -> Option<Pair> {
        let own = match self.pair(record.glyph, UNSEEN) {
            Some(own) => own,
            None if self.has_room() => self.beginning(job, record)?,
            None => return None,
        };
        if next != UNSEEN && own.set != 0 && self.has_room() {
            self.pairs.put(key(record.glyph, next), own.value());
        }
        Some(own)
    }

    /// The glyph of `record` with the set of the entries that begin at it, from
    /// now on known. `None` if there is no room or work left for that. O(entries +
    /// subtables of those that may × log glyphs covered).
    fn beginning(&mut self, job: &mut Job, record: &Record) -> Option<Pair> {
        let at_work = job.entry;
        let (entries, placing) = (&job.recipe.entries, job.recipe.placing);
        let mut set = take(&mut self.spare);
        set.clear();
        set.resize(2 * entries.len().div_ceil(64), 0);
        let tables = [
            (job.gsub, 0..placing),
            (job.gpos, placing..entries.len() as u16),
        ];
        for (layout, numbers) in tables {
            let lookups = layout.map_or(&[][..], |layout| &layout.lookups.list);
            for number in numbers {
                let lookup = lookups.get(usize::from(entries[usize::from(number)].lookup));
                if lookup.is_some_and(|its| its.sieve.may_hold(record.glyph)) {
                    job.entry = number;
                    let on = u32::from(begins_at(job, record));
                    set[usize::from(number / 32)] |= on << (number % 32);
                }
            }
        }
        job.entry = at_work;
        let whole = job.work.pass(entries.len() as u64);
        let number = if whole { self.number(&set) } else { None };
        self.spare = set;
        let own = Pair {
            set: number?,
            sum: 0,
        };
        if own.set == 0 {
            self.set_idle(record.glyph);
        } else {
            self.pairs.put(key(record.glyph, UNSEEN), own.value());
        }
        Some(own)
    }
}

/// What stands behind the glyph at `place`, as pairs name it. O(1).
fn behind(row: &Row, place: Place) -> u16 {
    // A pair can step over this one, which then begins none itself.
    if row[place].hidden != 0 {
        return UNSEEN;
    }
    if place + 1 == row.stretch().end {
        return END;
    }
    let next = &row[place + 1];
    let unseen = next.hidden != 0 || next.is(history::CIRCLE) || next.glyph == END;
    if unseen { UNSEEN } else { next.glyph }
}

/// Asks for the marks of the stretch that are to be asked for: those of the 64
/// entries of `word` that may act on a glyph. All marks together. O(glyphs).
pub(super) fn mark(job: &mut Job, word: usize) -> u64 {
    // Outside of the job no write to a row can seem to change it, so its fields
    // are read once.
    let Some(mut held) = job.held.take() else {
        return u64::MAX;
    };
    let all = held.mark(job, word);
    job.held = Some(held);
    all
}

/// Whether the entry at work begins at the glyph of `record`, wherever that
/// stands. O(subtables × log glyphs covered).
fn begins_at(job: &Job, record: &Record) -> bool {
    let entry = &job.recipe.entries[usize::from(job.entry)];
    job.open(entry.lookup).is_some_and(|open| {
        // Its flags pass over a glyph by the class, which is always the same if
        // the font has classes.
        let passed_over = job.gdef.has_glyph_classes() && open.view.passes(record);
        !passed_over
            && open.subtables.iter().any(|subtable| {
                job.work.charge(1) && begins(open.data, subtable, record.glyph).is_some()
            })
    })
}

/// Learns from a try of the entry at work at `place`, which has the lookup
/// `open`. O(entries / 32).
pub(super) fn learn(job: &mut Job, open: &Open, place: Place, tried: &Tried) {
    // Only what these two glyphs decide.
    if tried.saw > Saw::Next || tried.matched && tried.sum == 0 {
        return;
    }
    let record = job.row[place];
    let Some(held) = &mut job.held else {
        return;
    };
    let entry = &job.recipe.entries[usize::from(job.entry)];
    let positions = job.entry >= job.recipe.placing;
    // A lookup takes nothing from the pairs behind it only if it is plain, and
    // a join would replace the advance (P4, P6).
    let adds = open.lookup.plain
        && entry.switches == 0
        && !job
            .checked
            .gpos
            .as_ref()
            .is_some_and(|gpos| gpos.has_type_3);
    // Which alternate there is depends on the feature's value. Without classes
    // of the font flags pass over a glyph for what the run did to it.
    let varies = open.lookup.kind == 3 && !positions
        || open.lookup.flags != 0 && !job.gdef.has_glyph_classes();
    let next = behind(&job.row, place);
    // At a next glyph that the entry can't take it sees an end.
    let ends =
        |next: &Record| !open.view.is_on(next) || entry.inside && next.syllable != record.syllable;
    if tried.matched && !adds
        || varies
        || next == UNSEEN
        || next != END && ends(&job.row[place + 1])
    {
        return;
    }
    held.settle(record.glyph, next, job.entry, tried.sum);
}

/// Adds the sums of all pairs to the advances, and flags those that count (C5).
/// O(glyphs).
pub(super) fn add_sums(job: &mut Job, places: Range<Place>) {
    for place in places {
        let sum = job.row[place].sum;
        if sum != 0 {
            let glyph = &mut job.placed[place];
            glyph.x_advance = glyph.x_advance.wrapping_add(sum.into());
            job.row.took(place, place + 1);
        }
    }
}

#[cfg(test)]
mod tests;

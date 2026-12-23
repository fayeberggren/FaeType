//! What a recipe's runs find out about the font, held for the next ones: the
//! entries that begin at a glyph.
//!
//! An entry too many costs a try, one too few is an error. So whatever isn't
//! known leaves every entry on.

use std::mem::take;

use super::ledger::{Ledger, Words};
use super::row::ASK;
use super::rules::begins;
use super::{Job, Place, Recipe, Record, history};
use crate::lookup::Seed;

/// What the runs of one recipe keep, all with the same coordinates.
#[derive(Debug)]
pub(super) struct Held {
    /// For each glyph the number of a set.
    glyphs: Ledger,
    /// Each different set of entries once, a bit each in words of 32. The
    /// first is empty.
    sets: Words,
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
            glyphs: Ledger::new(seed),
            sets: Words::new(seed),
            turns: turns.collect(),
            spare: Vec::new(),
            most,
        };
        held.number(&vec![0; 2 * held.turns.len()]);
        held
    }

    pub fn bytes(&self) -> usize {
        self.glyphs.bytes() + self.sets.bytes()
    }

    /// Whether anything more may be kept, if the run has work left.
    pub fn has_room(&self) -> bool {
        self.bytes() < self.most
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

    /// As the function [`mark`].
    fn mark(&mut self, job: &mut Job, word: usize) -> u64 {
        job.row.stand_for(word);
        let places = job.row.stretch();
        job.work.pass(2 * places.len() as u64);
        let mut all = 0;
        for place in places {
            let mut entries = job.row.mark_at(place);
            if entries == ASK {
                entries = self.ask(job, place, word).unwrap_or(ASK);
                job.row.mark(place, entries);
            }
            all |= entries;
        }
        all
    }

    /// The entries of `word` that may act on the glyph at `place`. `None` if it
    /// isn't known. O(1) for a known glyph, but for the switches.
    #[inline]
    fn ask(&mut self, job: &mut Job, place: Place, word: usize) -> Option<u64> {
        let record = job.row[place];
        // It has no class, whatever `GDEF` says of its glyph.
        if record.is(history::CIRCLE) {
            return None;
        }
        let set = match self.glyphs.get(!u32::from(record.glyph)) {
            Some(set) => set as u16,
            None if self.has_room() => self.beginning(job, &record)?,
            None => return None,
        };
        Some(self.entries(set, word, record.switches))
    }

    /// The set of the entries that begin at the glyph of `record`, from now on
    /// known. `None` if there is no room or work left for that. O(entries +
    /// subtables of those that may × log glyphs covered).
    #[cold]
    #[inline(never)]
    fn beginning(&mut self, job: &mut Job, record: &Record) -> Option<u16> {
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
        self.glyphs.put(!u32::from(record.glyph), number?.into());
        number
    }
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

#[cfg(test)]
mod tests;

//! What a recipe's runs find out about the font, held for the next ones: the
//! entries that can act on a glyph before another, and what pairs that need no
//! more tries add.
//!
//! An entry too many costs a try, one too few is an error. So whatever isn't
//! known leaves every entry on.

use std::mem::take;

use super::ledger::{Ledger, Sets};
use super::row::{ASK, Row};
use super::{Entry, Job, Place, Recipe, Record, Saw, Tried, View, history};
use crate::lookup::Seed;

/// Stands for the next glyph in a pair whose first one the row ends with, or the
/// syllable for an entry that stays inside it.
const END: u16 = 65_534;

/// Stands for a next glyph whose number says too little: one that may be stepped
/// over, an inserted circle, and the glyphs of these two numbers.
const UNSEEN: u16 = 65_535;

/// What the runs of one recipe keep, all with the same coordinates, and of the same size
/// if a rule asks for one.
#[derive(Debug)]
pub(super) struct Held {
    /// For a glyph and the next one the number of a set, and the sum that those
    /// add which the set leaves out for it.
    pairs: Ledger,
    /// The sets of entries. The first is empty.
    sets: Sets,
    /// A bit for each glyph that is known to begin nothing, as most ideographs.
    idle: Vec<u64>,
    /// For each 64 entries.
    turns: Vec<Turns>,
    /// Room for a set at work.
    spare: Vec<u32>,
    /// The bytes of all but `pairs`, `sets` and `idle`.
    fixed: usize,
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
    /// Those that stay inside a syllable.
    inside: u64,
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
                turns.inside |= u64::from(entry.inside) << number;
                let same = |its: &&mut (u32, u64)| its.0 == entry.switches;
                match turns.switched.iter_mut().find(same) {
                    _ if entry.switches == 0 => turns.whole |= bit,
                    Some(its) => its.1 |= bit,
                    None => turns.switched.push((entry.switches, bit)),
                }
            }
            turns
        });
        let turns: Vec<_> = turns.collect();
        let switched = |its: &Turns| size_of_val(&its.switched[..]);
        // A set has two words for each 64 entries.
        let each = size_of::<Turns>() + 2 * size_of::<u32>();
        let seed = Seed::new();
        let mut held = Held {
            pairs: Ledger::new(seed),
            sets: Sets::new(seed),
            idle: Vec::new(),
            fixed: size_of::<Held>()
                + turns.len() * each
                + turns.iter().map(switched).sum::<usize>(),
            turns,
            spare: Vec::new(),
            most,
        };
        held.number(&vec![0; 2 * held.turns.len()]);
        held
    }

    pub fn bytes(&self) -> usize {
        self.fixed + self.pairs.bytes() + self.sets.bytes() + size_of_val(&self.idle[..])
    }

    /// Whether anything more may be kept, if the run may still learn.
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

    /// The entries of `word` in a set that are on with these `switches`.
    /// O(different switches).
    #[inline(always)]
    fn entries(&self, number: u16, word: usize, switches: u32) -> u64 {
        let set = self.sets.get(number);
        let turns = &self.turns[word];
        let switched = turns.switched.iter();
        let on = switched
            .filter(|its| its.0 & switches != 0)
            .fold(turns.whole, |on, its| on | its.1);
        (u64::from(set[2 * word]) | u64::from(set[2 * word + 1]) << 32) & on
    }

    /// The number of `set`, if there is room for it. O(entries / 32).
    fn number(&mut self, set: &[u32]) -> Option<u16> {
        if !self.has_room() {
            return None;
        }
        self.sets.keep(set)
    }

    /// Notes that entry `number` needs no more tries at the pair, as all it does
    /// is to add `sum`. O(entries / 32).
    fn settle(&mut self, glyph: u16, next: u16, number: u16, sum: i16) {
        let Some(pair) = self.pair(glyph, next) else {
            return;
        };
        let mut set = take(&mut self.spare);
        set.clear();
        set.extend_from_slice(self.sets.get(pair.set));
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
        let mut all = 0;
        for place in 0..job.row.len() {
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
        let next = if job.row.ends_unit(place) {
            UNSEEN
        } else {
            behind(&job.row, place)
        };
        let pair = self.known(job, &record, next)?;
        // The tries that are left out would have looked there.
        if job.row.notes.is_some() && !self.is_idle(record.glyph) {
            job.row.looks_behind(place);
        }
        let entries = self.entries(pair.set, word, record.switches);
        let inside = self.turns[word].inside;
        if inside == 0 || place + 1 == job.row.len() || !ends_syllable(&job.row, place) {
            return Some((entries, pair.sum));
        }
        let own = self.known(job, &record, END)?;
        let own = self.entries(own.set, word, record.switches);
        Some((entries & !inside | own & inside, pair.sum))
    }

    /// What is known of the glyph of `record` before `next`. O(1), or O(as for
    /// [`Held::meet`]) for a pair that wasn't met yet.
    #[inline(always)]
    fn known(&mut self, job: &mut Job, record: &Record, next: u16) -> Option<Pair> {
        match self.pair(record.glyph, next) {
            Some(pair) => Some(pair),
            None => self.meet(job, record, next),
        }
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
    /// now on known. `None` if there is no room for that, or the run may not learn
    /// more. O(entries + subtables of those that may × log glyphs covered).
    fn beginning(&mut self, job: &mut Job, record: &Record) -> Option<Pair> {
        if !job.learning.pass(job.recipe.entries.len() as u64) {
            return None;
        }
        let at_work = job.entry;
        let entries = &job.recipe.entries;
        let mut set = take(&mut self.spare);
        set.clear();
        set.resize(2 * entries.len().div_ceil(64), 0);
        for (number, entry) in (0..).zip(entries) {
            if job.learning.spent() {
                break;
            }
            if entry.sieve.may_hold(record.glyph) {
                job.entry = number;
                let on = u32::from(begins_at(job, entry, record));
                set[usize::from(number / 32)] |= on << (number % 32);
            }
        }
        job.entry = at_work;
        let whole = !job.learning.spent();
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

/// Whether the glyph at `place`, which isn't the row's last, is a syllable's
/// last one and begins matches. What stays inside a syllable then sees an end
/// behind it. O(1).
fn ends_syllable(row: &Row, place: Place) -> bool {
    row[place].hidden == 0 && row[place + 1].syllable != row[place].syllable
}

/// What stands behind the glyph at `place`, as pairs name it. O(1).
#[inline(always)]
fn behind(row: &Row, place: Place) -> u16 {
    // A pair can step over this one, which then begins none itself.
    if row[place].hidden != 0 {
        return UNSEEN;
    }
    if place + 1 == row.len() {
        return END;
    }
    let next = &row[place + 1];
    let unseen = next.hidden != 0 || next.is(history::CIRCLE) || next.glyph == END;
    if unseen { UNSEEN } else { next.glyph }
}

/// Asks for the marks of the row that are to be asked for: those of the 64
/// entries of `word` that may act on a glyph. All marks together. O(glyphs), and
/// uncharged: it is asked for once for every 64 entries, and again only behind a
/// pass, which goes by as many.
pub(super) fn mark(job: &mut Job, word: usize) -> u64 {
    // It learns from the job, so it can't be in it.
    let Some(mut held) = job.held.take() else {
        return u64::MAX;
    };
    let all = held.mark(job, word);
    job.held = Some(held);
    all
}

/// Whether `entry`, the one at work, begins at the glyph of `record`, wherever
/// that stands. O(subtables × log glyphs covered).
fn begins_at(job: &Job, entry: &Entry, record: &Record) -> bool {
    job.open(entry.flags, entry.mark_set).is_some_and(|open| {
        // Its flags pass over a glyph by the class, which is always the same if
        // the font has classes.
        let passed_over = job.gdef.has_glyph_classes() && open.view.passes(record);
        let mut before = None;
        !passed_over
            && (job.recipe)
                .that_may_begin(entry, record.glyph, &job.learning)
                .take_while(|_| job.learning.ask(1))
                .any(|its| its.begins(open.data, record.glyph, &mut before).is_some())
    })
}

/// Learns from a try of the entry at work at `place`, whose lookup sees its input
/// as `view`. O(entries / 32), and once for a face as [`may_have`](super::Layout::may_have).
pub(super) fn learn(job: &mut Job, view: &View, place: Place, tried: &Tried) {
    // Only what these two glyphs decide.
    if tried.saw > Saw::Next || tried.matched && tried.sum == 0 {
        return;
    }
    let record = job.row[place];
    let entry = &job.recipe.entries[usize::from(job.entry)];
    // A lookup takes nothing from the pairs behind it only if it is plain, and
    // a join would replace the advance (P4, P6).
    let adds = tried.matched && entry.plain && entry.switches == 0 && job.keeps_sums();
    let Some(held) = &mut job.held else {
        return;
    };
    // Without classes of the font flags pass over a glyph for what the run did to
    // it.
    let varies = view.flags != 0 && !job.gdef.has_glyph_classes();
    let mut next = behind(&job.row, place);
    if entry.inside && next != END && ends_syllable(&job.row, place) {
        next = END;
    }
    if tried.matched && !adds
        || varies
        || next == UNSEEN
        // At a next glyph where the entry is off it sees an end.
        || next != END && !view.is_on(&job.row[place + 1])
        || !job.learning.pass(held.turns.len() as u64)
    {
        return;
    }
    held.settle(record.glyph, next, job.entry, tried.sum);
}

/// Adds the sums of all pairs to the advances, and flags those that count (C5).
/// O(glyphs).
pub(super) fn add_sums(job: &mut Job) {
    for place in 0..job.row.len() {
        let sum = job.row[place].sum;
        if sum != 0 {
            job.add_sum(place, sum);
        }
    }
}

#[cfg(test)]
pub(super) mod tests;

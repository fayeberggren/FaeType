//! What a run shows of how far its rules reach, noted while it is shaped in order
//! to be learnt from ([`super::pieces`]).

use std::cell::Cell;
use std::mem::{replace, take};
use std::ops::Range;

use super::breaks::Breaks;
use super::{Job, Place, Record};

/// How many looks, sums and standing glyphs a run may note, of 32 bytes each at most. The
/// dearest fonts for joined letters come to a third of it.
const ROOM: usize = 100_000;

/// Looks count clusters from 1: 0 is before the run, and the number behind the last
/// byte's is behind it.
pub(super) struct Notes {
    /// The glyph where the try at work began, whether it stays inside a syllable, and
    /// how far it has looked, if at others.
    own: Cell<Point>,
    inside: Cell<bool>,
    reach: Cell<Option<Reach>>,
    /// How far those have that looked past the next glyph: the first cluster, their
    /// own and the last one.
    pub looks: Vec<[u32; 3]>,
    /// What the tries across the break before each cluster looked at.
    across: Vec<Cell<Across>>,
    /// What is joined, though a break between it is safe.
    pub joins: Breaks,
    /// Where a break is unsafe, though nothing is joined: the pieces on the two
    /// sides decide it alone.
    pub flags: Breaks,
    /// What pairs of glyphs add to the advance of the first one.
    pub sums: Vec<(Place, i16)>,
    /// How many more of all these may be noted.
    room: Cell<usize>,
    /// The first cluster of each syllable, and the state of the automaton at its end.
    pub cuts: Vec<(u32, u8)>,
    /// Whether the first letter comes out as it does at a run's start alone, and the last
    /// one as at its end.
    pub ends: [bool; 2],
    /// Whether the glyphs depend on what no piece shows.
    pub strays: Cell<bool>,
    /// Whether glyphs may have changed since the last of `stood`, and from which entry
    /// on that shows.
    pub changed: bool,
    from: u16,
    /// Whether the active recipe has any entry, step, or positioning fallback
    /// that can observe another glyph or cluster, computed once on first snapshot.
    has_cross: Option<bool>,
    /// Flat slab of glyph snapshots taken before entries. If a try of the entry
    /// before took or made several at once, `advance` says which one of these each
    /// is, else it is 0.
    stood_records: Vec<Record>,
    /// `(entry, start, end)` spans into `stood_records`.
    stood_spans: Vec<(u16, u32, u32)>,
    /// Such tries since the last of `stood`: the first place, how many glyphs they
    /// made and how many they took.
    takes: Vec<[usize; 3]>,
}

/// A place in the row and its cluster, both counted from 1.
pub(super) type Point = [u32; 2];

/// The first and the last glyph that a try has looked at, and the lowest and the highest
/// cluster.
#[derive(Clone, Copy)]
struct Reach {
    ends: [Point; 2],
    clusters: [u32; 2],
}

/// How many glyphs before a break and behind it the tries across it looked at.
#[derive(Clone, Copy, Default)]
struct Across {
    /// Those that began on that side, at the time when they looked across.
    own: [u32; 2],
    all: [u32; 2],
    /// How many glyphs more or fewer than they took such tries made as began at the
    /// cluster behind it, or `u32::MAX` if one made none.
    grown: u32,
    /// Where the glyph before the break stands for the try at work, at least and at
    /// most: a search may pass over many at once.
    left: [u32; 2],
}

impl Notes {
    /// For a run of `bytes`. O(bytes).
    pub fn new(bytes: usize) -> Notes {
        let breaks = || Breaks::of(bytes + 2);
        Notes {
            own: Cell::default(),
            inside: Cell::default(),
            reach: Cell::default(),
            looks: Vec::new(),
            across: vec![Cell::default(); bytes + 2],
            joins: breaks(),
            flags: breaks(),
            sums: Vec::new(),
            room: Cell::new(ROOM),
            cuts: Vec::new(),
            ends: [false; 2],
            strays: Cell::new(false),
            changed: false,
            from: 0,
            has_cross: None,
            stood_records: Vec::new(),
            stood_spans: Vec::new(),
            takes: Vec::new(),
        }
    }

    /// Whether there is room for as many `more` notes. If not, the run is nothing to
    /// learn from. O(1).
    fn has_room(&self, more: usize) -> bool {
        let left = self.room.get().checked_sub(more);
        self.room.set(left.unwrap_or(0));
        self.strays.set(self.strays.get() || left.is_none());
        left.is_some()
    }

    /// Notes that a pair adds `sum` to the glyph at `place`. O(1).
    pub fn add(&mut self, place: Place, sum: i16) {
        if self.has_room(1) {
            self.sums.push((place, sum));
        }
    }

    /// Notes that the try took `taken` glyphs at once and made `made` of them. O(1).
    pub fn take(&mut self, made: usize, taken: usize) {
        let [place, cluster] = self.own.get();
        let most = usize::from(u8::MAX);
        let grown = match made {
            1.. if made.max(taken) <= most => made.abs_diff(taken) as u32,
            _ => u32::MAX,
        };
        let its = self.across[cluster as usize].get_mut();
        its.grown = its.grown.saturating_add(grown);
        if self.has_room(1) {
            (self.takes).push([place as usize - 1, made.min(most), taken.min(most)]);
        }
    }

    /// How many glyphs in all the tries that took or made several in these `bytes`
    /// added or took away, `u32::MAX` if places in there tell nothing. O(bytes).
    pub fn grown(&self, bytes: Range<u32>) -> u32 {
        let across = &self.across[bytes.start as usize + 1..bytes.end as usize + 1];
        (across.iter()).fold(0, |sum, its| sum.saturating_add(its.get().grown))
    }

    /// How many rows of glyphs are noted.
    pub fn rows(&self) -> usize {
        self.stood_spans.len()
    }

    /// Begins a try at the glyph at `own`, which may stay `inside` its syllable.
    pub fn begin(&self, own: Point, inside: bool) {
        self.own.set(own);
        self.inside.set(inside);
        self.reach.set(None);
    }

    /// Whether the try at work has looked at another glyph than its own.
    pub fn has_looked(&self) -> bool {
        self.reach.get().is_some()
    }

    /// Whether the try at work stays inside its syllable.
    pub fn stays_inside(&self) -> bool {
        self.inside.get()
    }

    /// Notes that the try looked from one glyph at the one beside it. O(bytes that this
    /// is farther than what it looked at before).
    pub fn look(&self, from: Point, to: Point) {
        let own = self.own.get();
        let mut reach = self.reach.get().unwrap_or(Reach {
            ends: [own; 2],
            clusters: [own[1]; 2],
        });
        let [first, last] = &mut reach.clusters;
        (*first, *last) = ((*first).min(to[1]), (*last).max(to[1]));
        let [first, last] = reach.ends;
        if to[0] > last[0] {
            for across in self.between(last[1].min(from[1]), to[1]) {
                let mut its = across.get();
                its.own[0] = its.own[0].max(from[0] + 1 - first[0]);
                its.left = [last[0], from[0]];
                across.set(its);
            }
            reach.ends[1] = to;
        } else if to[0] < first[0] {
            for across in self.between(to[1], first[1].max(from[1])) {
                let mut its = across.get();
                its.own[1] = its.own[1].max(last[0] + 1 - from[0]);
                its.left = [to[0], first[0] - 1];
                across.set(its);
            }
            reach.ends[0] = to;
        }
        self.reach.set(Some(reach));
    }

    /// The breaks between two clusters, none if the second one is no higher.
    fn between(&self, one: u32, other: u32) -> &[Cell<Across>] {
        &self.across[one as usize + 1..other.max(one) as usize + 1]
    }

    /// Ends the try. Where one that `matched` looked farther than at the next glyph,
    /// places no longer tell how far, as it may have changed what is there.
    /// O(bytes between what it looked at).
    pub fn end(&mut self, matched: bool) {
        let Some(Reach { ends, clusters }) = self.reach.get() else {
            return;
        };
        let ([first, last], [place, own]) = (ends, self.own.get());
        let more = first[0] < place || last[0] > place + 1;
        let look = [clusters[0], own, clusters[1]];
        let new = look[0] < look[2] && self.looks.last() != Some(&look);
        if more && new && self.has_room(1) {
            self.looks.push(look);
        }
        for across in self.between(look[0], look[2]) {
            let mut its = across.get();
            let [least, most] = its.left;
            its.all[0] = its.all[0].max((most + 1).saturating_sub(first[0]));
            its.all[1] = its.all[1].max(last[0].saturating_sub(least));
            if more && matched {
                (its.own, its.all) = ([u32::MAX; 2], [u32::MAX; 2]);
            }
            across.set(its);
        }
    }

    /// Notes that what stands from one cluster to another decided about the first.
    /// O(bytes between them).
    pub fn look_at(&mut self, from: u32, to: u32) {
        if self.has_room(1) {
            self.looks.push([from, from, to]);
        }
        self.cross(from, to, [u32::MAX; 2]);
    }

    /// Notes that something looked across all that stands between two clusters: from
    /// the first of them or from the second, where it had seen as many glyphs of its
    /// `own` side by then, and none if nothing did. O(bytes between them).
    pub fn cross(&mut self, from: u32, to: u32, own: [u32; 2]) {
        for across in self.between(from.min(to), from.max(to)) {
            let mut its = across.get();
            for side in 0..2 {
                its.own[side] = its.own[side].max(own[side]);
                its.all[side] = its.all[side].max(own[0].max(own[1]));
            }
            across.set(its);
        }
    }

    /// How many glyphs before and behind the break before the byte `start` the tries
    /// across it have looked at: those that began on that side, before they looked
    /// across, and all. O(1).
    pub fn across(&self, start: u32) -> [[u32; 2]; 2] {
        let Across { own, all, .. } = self.across[start as usize + 1].get();
        [own, all]
    }

    /// Appends to `side` what the first `count` glyphs of the piece of these `bytes`
    /// were from entry to entry, or its `last` ones: each time that one changed, what
    /// differs in it. O(kept rows × (log glyphs + count²)).
    pub fn stood(&self, bytes: Range<u32>, last: bool, count: usize, side: &mut Vec<u8>) {
        let mut before: &[Record] = &[];
        for &(entry, start, end) in &self.stood_spans {
            let row = &self.stood_records[start as usize..end as usize];
            // Inside a piece they can stand in another order than the text's.
            let [from, to] = [bytes.start, bytes.end]
                .map(|cluster| row.partition_point(|its| its.cluster < cluster));
            let glyphs = match last {
                true => &row[from.max(to.saturating_sub(count))..to],
                false => &row[from..to.min(from + count)],
            };
            let stays = |(new, old): (&Record, &Record)| {
                new.advance == 0
                    && new.cluster == old.cluster
                    && shown(new, glyphs) == shown(old, before)
            };
            if glyphs.len() != before.len() || !glyphs.iter().zip(before).all(stays) {
                write(side, u32::from(entry));
                write(side, glyphs.len() as u32);
                for (place, glyph) in glyphs.iter().enumerate() {
                    write(side, glyph.advance as u32);
                    let old = before
                        .get(place)
                        .map_or([0; 5], |old| told(old, before, bytes.start));
                    let new = told(glyph, glyphs, bytes.start);
                    let changes = [0, 1, 2, 3, 4].map(|word| new[word] ^ old[word]);
                    let which = |bits, change: &u32| bits << 1 | u32::from(*change != 0);
                    write(side, changes.iter().fold(0, which));
                    for change in changes.into_iter().filter(|&change| change != 0) {
                        write(side, change);
                    }
                }
            }
            before = glyphs;
        }
    }
}

/// Notes how the glyphs of a run that is learnt from stand, if they have changed, before
/// what changes them again for the entries from `from` on. Skips snapshotting entirely
/// when no entry, step, or positioning fallback in the recipe can look across a glyph
/// or cluster. O(glyphs) for a change, else O(1).
#[inline(never)]
pub(super) fn stand(job: &mut Job, from: u16) {
    let recipe = job.recipe;
    let row = &mut job.row;
    let count = row.len();
    let Some(notes) = row.notes.as_mut().filter(|notes| notes.from != from) else {
        return;
    };
    let entry = replace(&mut notes.from, from);
    if !take(&mut notes.changed) {
        return;
    }
    let has_cross = *notes.has_cross.get_or_insert_with(|| recipe.has_cross());
    if !has_cross {
        notes.takes.clear();
        return;
    }
    if !notes.has_room(count) {
        return;
    }
    let mut records = take(&mut notes.stood_records);
    let start = records.len();
    records.reserve(count);
    records.extend((0..count).map(|place| Record {
        cluster: row.cluster(place),
        advance: 0,
        ..row[place]
    }));
    let notes = row.notes.as_mut().expect("the notes");
    for [place, made, taken] in notes.takes.drain(..) {
        for (number, glyph) in records[start + place..].iter_mut().take(made).enumerate() {
            glyph.advance = i32::from_be_bytes([1, number as u8, made as u8, taken as u8]);
        }
    }
    let end = records.len();
    notes.stood_records = records;
    notes.stood_spans.push((entry, start as u32, end as u32));
}

/// Appends `number`, 7 bits a byte from the lowest ones on. O(1).
pub(super) fn write(bytes: &mut Vec<u8>, mut number: u32) {
    while number > 0x7F {
        bytes.push(number as u8 | 0x80);
        number >>= 7;
    }
    bytes.push(number as u8);
}

/// The cluster of a glyph from the byte `start` on, and what is [`shown`] of it.
fn told(record: &Record, glyphs: &[Record], start: u32) -> [u32; 5] {
    let [a, b, c, d] = shown(record, glyphs);
    [record.cluster - start, a, b, c, d]
}

/// All that a rule can ask of a glyph of another syllable. Ligature numbers are
/// normalised within `glyphs` so distinct ligatures stay distinct while run-wide
/// numbers don't show. O(glyphs).
fn shown(record: &Record, glyphs: &[Record]) -> [u32; 4] {
    let bytes = |bytes: [u8; 4]| u32::from_le_bytes(bytes);
    let home = record.home;
    let ligature = match home.ligature {
        0 => 0,
        id => {
            let first = glyphs.iter().position(|other| other.home.ligature == id);
            (first.unwrap_or(0) + 1).min(usize::from(u8::MAX)) as u8
        }
    };
    [
        u32::from(record.glyph) | bytes([0, 0, record.class, record.attachment]),
        record.switches,
        u32::from(record.character) | bytes([0, 0, 0, record.hidden]),
        bytes([ligature, home.letter, home.letters, record.history]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_that_notes_too_much_shows_nothing() {
        let mut notes = Notes::new(1);
        (0..ROOM).for_each(|_| notes.add(0, 1));
        assert!(!notes.strays.get());
        // Looks count as well.
        notes.look_at(1, 2);
        assert!(notes.strays.get());
        assert_eq!((notes.sums.len(), notes.looks.len()), (ROOM, 0));
    }

    #[test]
    fn stood_tells_distinct_ligatures_apart_without_run_numbers() {
        let rec = |ligature| Record {
            home: super::super::Home {
                ligature,
                letter: 1,
                letters: 0,
            },
            ..Record::default()
        };
        let push = |notes: &mut Notes, entry: u16, records: &[Record]| {
            let start = notes.stood_records.len();
            notes.stood_records.extend_from_slice(records);
            notes
                .stood_spans
                .push((entry, start as u32, notes.stood_records.len() as u32));
        };
        let mut same_1 = Notes::new(2);
        push(&mut same_1, 0, &[rec(1), rec(1)]);
        let mut same_5 = Notes::new(2);
        push(&mut same_5, 0, &[rec(5), rec(5)]);
        let mut diff = Notes::new(2);
        push(&mut diff, 0, &[rec(5), rec(6)]);
        let encode = |notes: &Notes| {
            let mut out = Vec::new();
            notes.stood(0..1, false, 2, &mut out);
            out
        };
        assert_eq!(encode(&same_1), encode(&same_5));
        assert_ne!(encode(&same_5), encode(&diff));
    }

    #[test]
    fn stand_skips_snapshots_when_recipe_has_no_cross_cluster_lookups() {
        use crate::face::{FaceInstance, Scratch};
        use crate::shape::work::Work;
        use crate::shape::{Checked, Direction, Entry, Recipe, Run};
        use crate::test_fonts::bundled;
        use crate::unicode::props::Script;

        let instance = FaceInstance::new(bundled()[2].clone(), &[]);
        let run = Run {
            text: "a",
            range: 0..1,
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        };
        let checked = Checked::default();
        let entry = Entry {
            meta: 0,
            ..Entry::default()
        };
        let recipe = Recipe {
            entries: vec![entry],
            placing: 1,
            ..crate::shape::tests::recipe()
        };
        assert!(!recipe.has_cross());
        let work = Work::of_run(1);
        let mut scratch = Scratch::default();
        let mut job = Job::new(&instance, &run, &[], &checked, &recipe, &work, &mut scratch);
        job.row.push(Record::default());
        let mut notes = Notes::new(1);
        notes.changed = true;
        notes.takes.push([0, 1, 1]);
        job.row.notes = Some(Box::new(notes));

        stand(&mut job, 1);

        let notes = job.row.notes.as_ref().expect("the notes");
        assert_eq!(notes.rows(), 0);
        assert!(notes.stood_records.is_empty());
        assert!(notes.takes.is_empty());
        assert_eq!(notes.has_cross, Some(false));
    }
}

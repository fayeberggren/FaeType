//! The shaping cache: what the last runs came to, found again by all that a
//! result depends on (`docs/design.md`, Shaping cache).

use std::fmt;
use std::sync::Arc;

use super::{CONTEXT, Feature, Run, ShapedGlyph, ShapedRun, shape};
use crate::face::FaceInstance;
use crate::lookup::{Seed, Table, same_bytes};

/// The most bytes that a cache holds.
pub const BUDGET: usize = 4 << 20;

/// The last runs of one user, the oldest leaving first.
pub struct ShapeCache {
    seed: Seed,
    /// Where the entry of a run stands in `slots`, by the run's hash.
    places: Table<u32>,
    /// In a ring by last use. The first one holds no entry: the newest is the
    /// one older than it, and the oldest the one newer.
    slots: Vec<Slot>,
    /// The first of the free slots, each of which has the next one as `older`,
    /// or 0 for none.
    free: u32,
    /// The bytes that the entries hold outside `slots`.
    held: usize,
}

#[derive(Default)]
struct Slot {
    newer: u32,
    older: u32,
    entry: Option<Entry>,
}

impl Slot {
    /// Whether its entry is for this run, whose range doesn't leave its text.
    /// O(bytes of the run + features). A call of its own would cost a hit 35
    /// instructions more.
    #[inline(always)]
    fn is(&self, instance: &FaceInstance, run: &Run, features: &[Feature]) -> bool {
        let Some(entry) = &self.entry else {
            return false;
        };
        let text = run.text.as_bytes();
        let [before, behind] = &entry.context;
        let same = || entry.face == instance.face().id() && *entry.coords == *instance.coords();
        entry.kind == kind(run)
            && before.fits(run.range.start)
            && behind.fits(text.len() - run.range.end)
            && (entry.instance == instance.id() || same())
            && same_bytes(entry.language.as_bytes(), run.language.as_bytes())
            && *entry.features == *features
            && same_bytes(
                &entry.text,
                &text[run.range.start - before.bytes..run.range.end + behind.bytes],
            )
    }
}

/// A run by all that its result depends on, and that result.
struct Entry {
    hash: u64,
    /// The instance that it was made for. Another one with the same face and
    /// coordinates finds it too.
    instance: u64,
    face: u64,
    coords: Box<[i32]>,
    /// Its [`kind`].
    kind: u32,
    language: Box<str>,
    features: Box<[Feature]>,
    /// The run with its context.
    text: Box<[u8]>,
    /// That before the run and that behind it.
    context: [Context; 2],
    shaped: Arc<ShapedRun>,
}

struct Context {
    bytes: usize,
    /// How many more there may be: any number behind [`CONTEXT`] characters, and
    /// none behind fewer, as the text ends there.
    more: usize,
}

impl Context {
    /// That in `characters`, of which the nearest is the first. O(1).
    fn new(characters: impl Iterator<Item = char>) -> Context {
        let characters = characters.take(CONTEXT).map(char::len_utf8);
        let (bytes, count) =
            characters.fold((0, 0), |(bytes, count), more| (bytes + more, count + 1));
        Context {
            bytes,
            more: if count == CONTEXT { usize::MAX } else { 0 },
        }
    }

    /// Whether a text with `bytes` on this side can have it.
    fn fits(&self, bytes: usize) -> bool {
        bytes >= self.bytes && bytes - self.bytes <= self.more
    }
}

/// Its script, direction and size.
fn kind(run: &Run) -> u32 {
    u32::from(run.size) << 16 | (run.script as u32) << 8 | run.direction as u32
}

/// Without the language, as hardly any text is shaped in two. O(bytes of the
/// run + features).
fn hash(seed: &Seed, instance: &FaceInstance, run: &Run, features: &[Feature]) -> u64 {
    let pair = |high: u32, low: u32| u64::from(high) << 32 | u64::from(low);
    let mut mix = seed.mix();
    // The bytes of the context that count for certain, however long its
    // characters are.
    let start = run.range.start.saturating_sub(CONTEXT);
    let end = run.text.len().min(run.range.end + CONTEXT);
    let text = &run.text.as_bytes()[start..end];
    mix.pair(instance.hash(), pair(text.len() as u32, kind(run)));
    mix.bytes(text);
    for feature in features {
        let range = feature.range.as_ref();
        mix.pair(
            pair(u32::from_be_bytes(feature.tag.0), feature.value),
            range.map_or(u64::MAX, |range| pair(range.start, range.end)),
        );
    }
    mix.finish()
}

impl Entry {
    /// The bytes that it holds outside its slot. O(1).
    fn bytes(&self) -> usize {
        // An `Arc` has two counts beside its content.
        let shaped = size_of::<ShapedRun>() + 2 * size_of::<usize>();
        size_of_val(&*self.coords)
            + size_of_val(&*self.language)
            + size_of_val(&*self.features)
            + size_of_val(&*self.text)
            + shaped
            + self.shaped.glyphs.capacity() * size_of::<ShapedGlyph>()
    }
}

impl Default for ShapeCache {
    fn default() -> ShapeCache {
        ShapeCache {
            seed: Seed::new(),
            places: Table::default(),
            slots: vec![Slot::default()],
            free: 0,
            held: 0,
        }
    }
}

/// How much it holds, and no hash of a run, as those would tell which ones
/// collide.
impl fmt::Debug for ShapeCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShapeCache")
            .field("runs", &self.places.len())
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

impl ShapeCache {
    pub fn new() -> ShapeCache {
        ShapeCache::default()
    }

    /// The bytes that it holds, [`BUDGET`] at most. O(1).
    pub fn bytes(&self) -> usize {
        self.held + self.frame(0)
    }

    /// What [`shape`] gives, the same `Arc` as long as the run is kept. O(bytes
    /// of the run and its context + features) if it is, else as [`shape`].
    pub fn shape(
        &mut self,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
    ) -> Arc<ShapedRun> {
        if run.text.as_bytes().get(run.range.clone()).is_none() {
            return Arc::new(shape(instance, run, features));
        }
        let hash = hash(&self.seed, instance, run, features);
        // The first entry of the hash is nearly always the one, and compared with
        // that alone a hit costs less.
        let mut found = self.places.find(hash, |_| true).copied();
        if found.is_some_and(|place| !self.slots[place as usize].is(instance, run, features)) {
            found = self.find(hash, instance, run, features);
        }
        if let Some(place) = found
            && let Some(entry) = &self.slots[place as usize].entry
        {
            let shaped = entry.shaped.clone();
            if self.slots[0].older != place {
                self.unlink(place);
                self.link(place);
            }
            return shaped;
        }
        self.shape_anew(hash, instance, run, features)
    }

    /// Where the entry for the run stands, among all of its hash. O(bytes of the
    /// run + features) for each of them.
    #[cold]
    fn find(
        &self,
        hash: u64,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
    ) -> Option<u32> {
        let is_run = |&place: &u32| self.slots[place as usize].is(instance, run, features);
        self.places.find(hash, is_run).copied()
    }

    /// Shapes the run and keeps the result, but for that of a range that parts a
    /// character. No entry has the bytes of such a run and its context.
    #[cold]
    fn shape_anew(
        &mut self,
        hash: u64,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
    ) -> Arc<ShapedRun> {
        let shaped = Arc::new(shape(instance, run, features));
        if run.text.get(run.range.clone()).is_none() {
            return shaped;
        }
        let before = Context::new(run.text[..run.range.start].chars().rev());
        let behind = Context::new(run.text[run.range.end..].chars());
        let text = run.range.start - before.bytes..run.range.end + behind.bytes;
        self.keep(Entry {
            hash,
            instance: instance.id(),
            face: instance.face().id(),
            coords: instance.coords().into(),
            kind: kind(run),
            language: run.language.into(),
            features: features.into(),
            text: run.text.as_bytes()[text].into(),
            context: [before, behind],
            shaped: shaped.clone(),
        });
        shaped
    }

    /// The bytes of the table and the slots, with room for `more` entries, 0 or
    /// 1. O(1).
    fn frame(&self, more: usize) -> usize {
        self.places.bytes(more) + self.room(more) * size_of::<Slot>()
    }

    /// How many slots it has with room for `more` entries, 0 or 1. O(1).
    fn room(&self, more: usize) -> usize {
        let room = self.slots.capacity();
        let grows = self.free == 0 && self.slots.len() + more > room;
        if grows { 2 * room.max(8) } else { room }
    }

    /// Keeps `entry`, for which the oldest ones leave until it fits. O(1) for
    /// each of them, amortised.
    fn keep(&mut self, entry: Entry) {
        let (hash, bytes) = (entry.hash, entry.bytes());
        if self.frame(0) + bytes > BUDGET {
            return;
        }
        while self.frame(1) + self.held + bytes > BUDGET {
            let oldest = self.slots[0].newer;
            let Some(entry) = &self.slots[oldest as usize].entry else {
                return;
            };
            self.places.remove(entry.hash, |&place| place == oldest);
            self.release(oldest);
        }
        self.slots.reserve_exact(self.room(1) - self.slots.len());
        if self.free == 0 {
            self.free = self.slots.len() as u32;
            self.slots.push(Slot::default());
        }
        let place = self.free;
        let slot = &mut self.slots[place as usize];
        self.free = slot.older;
        slot.entry = Some(entry);
        self.held += bytes;
        self.link(place);
        if let Some(crowded) = self.places.insert(hash, place) {
            self.release(crowded);
        }
    }

    /// Puts the slot at `place` into the ring as the newest. O(1).
    fn link(&mut self, place: u32) {
        let older = std::mem::replace(&mut self.slots[0].older, place);
        self.slots[older as usize].newer = place;
        let slot = &mut self.slots[place as usize];
        (slot.newer, slot.older) = (0, older);
    }

    /// Takes the slot at `place` out of the ring. O(1).
    fn unlink(&mut self, place: u32) {
        let Slot { newer, older, .. } = self.slots[place as usize];
        self.slots[newer as usize].older = older;
        self.slots[older as usize].newer = newer;
    }

    /// Lets go of the entry at `place`, which `places` has no more. O(1).
    fn release(&mut self, place: u32) {
        self.unlink(place);
        let slot = &mut self.slots[place as usize];
        slot.older = std::mem::replace(&mut self.free, place);
        let entry = slot.entry.take();
        self.held -= entry.map_or(0, |entry| entry.bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::Face;
    use crate::lookup::PROBES;
    use crate::shape::Direction;
    use crate::tables::Tag;
    use crate::test_fonts::bundled;
    use crate::unicode::props::Script;

    fn font(number: usize) -> FaceInstance {
        FaceInstance::new(bundled()[number].clone(), &[])
    }

    /// The word `two` of `text`.
    fn run(text: &str) -> Run<'_> {
        let start = text.find("two").expect("the word");
        Run {
            text,
            range: start..start + 3,
            script: Script::Latin,
            language: "en",
            direction: Direction::LeftToRight,
            size: 16,
        }
    }

    #[test]
    fn a_run_is_found_by_all_that_its_result_depends_on() {
        let (comic, mut cache) = (font(2), ShapeCache::new());
        let plain = run("twenty-one two three four");
        let first = cache.shape(&comic, &plain, &[]);
        let mut is_found = |font: &FaceInstance, run: &Run, features: &[Feature]| {
            let found = cache.shape(font, run, features);
            assert_eq!(*found, shape(font, run, features));
            Arc::ptr_eq(&found, &first)
        };
        assert!(is_found(&comic, &plain, &[]));
        let again = FaceInstance::new(comic.face().clone(), &[]);
        assert!(is_found(&again, &plain, &[]));
        for change in [
            |run: &mut Run| run.size = 17,
            |run: &mut Run| run.language = "",
            |run: &mut Run| run.script = Script::Greek,
            |run: &mut Run| run.direction = Direction::RightToLeft,
            |run: &mut Run| run.range.end += 1,
        ] {
            let mut other = plain.clone();
            change(&mut other);
            assert!(!is_found(&comic, &other, &[]), "{other:?}");
        }
        assert!(!is_found(&font(3), &plain, &[]));
        for (value, range) in [(1, None), (0, None), (1, Some(0..3)), (1, Some(0..2))] {
            let tag = Tag::new(b"kern");
            let kern = [Feature { tag, value, range }];
            assert!(!is_found(&comic, &plain, &kern), "{kern:?}");
        }
        assert!(is_found(&comic, &plain, &[]));
    }

    #[test]
    fn other_coordinates_are_another_run() {
        let data = include_bytes!("../../tests/data/shaping/engine/fonts/round-advance.ttf");
        let face = Face::parse(data.as_slice().into(), 0).expect("the font parses");
        let face = Arc::new(face);
        let at = |weight| FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), weight)]);
        let mut cache = ShapeCache::new();
        let mut shape = |weight| cache.shape(&at(weight), &run("two"), &[]);
        let (light, bold) = (shape(0.0), shape(1.0));
        assert!(!Arc::ptr_eq(&light, &bold));
        assert!(Arc::ptr_eq(&light, &shape(0.0)) && Arc::ptr_eq(&bold, &shape(1.0)));
    }

    #[test]
    fn a_face_goes_with_its_last_user_though_its_runs_stay() {
        let (font, mut cache) = (font(2), ShapeCache::new());
        cache.shape(&font, &run("two"), &[]);
        let face = Arc::downgrade(font.face());
        drop(font);
        assert_eq!((face.strong_count(), cache.places.len()), (0, 1));
    }

    #[test]
    fn five_characters_of_the_text_count_on_each_side() {
        let font = font(2);
        for (one, other, same) in [
            ("twenty-one two three", "-one two three", true),
            ("twenty-one two three", "€-one two thread", true),
            ("twenty-one two three", "twenty one two three", false),
            ("twenty-one two three", "twenty-one two throw", false),
            ("twenty-one two three", "one two three", false),
            ("twenty-one two three", "twenty-one two thr", false),
            ("one two", "none two", false),
            ("two", "two ", false),
            ("éééé two", "ééééé two", true),
            ("éééé two", "éèéé two", false),
            ("éééé two", "éé two", false),
            ("two éééé", "two ééééé", true),
            ("two éééé", "two éééè", false),
        ] {
            for (one, other) in [(one, other), (other, one)] {
                let mut cache = ShapeCache::new();
                let first = cache.shape(&font, &run(one), &[]);
                let found = Arc::ptr_eq(&first, &cache.shape(&font, &run(other), &[]));
                assert_eq!(found, same, "{one:?} {other:?}");
            }
        }
    }

    #[test]
    fn a_range_that_the_text_does_not_have_is_an_empty_run() {
        let (font, mut cache) = (font(2), ShapeCache::new());
        let empty = std::mem::size_of_val(&cache.slots[0]);
        #[expect(clippy::reversed_empty_ranges)]
        for range in [1..2, 0..9, 5..4, 9..9] {
            let run = Run {
                range,
                ..run("é two")
            };
            assert_eq!(cache.shape(&font, &run, &[]).glyphs, []);
        }
        assert_eq!(cache.bytes(), empty);
    }

    /// What [`ShapeCache::bytes`] says, counted entry by entry.
    fn counted(cache: &ShapeCache) -> usize {
        let entries = cache.slots.iter().filter_map(|slot| slot.entry.as_ref());
        cache.frame(0) + entries.map(Entry::bytes).sum::<usize>()
    }

    #[test]
    fn the_oldest_run_leaves_first_and_the_bytes_keep_to_the_budget() {
        let (font, mut cache) = (font(2), ShapeCache::new());
        let word = "two ".repeat(400);
        let texts: Vec<String> = (0..200).map(|number| format!("{word}{number}")).collect();
        let whole = |text| Run {
            range: 0..word.len() + 1,
            ..run(text)
        };
        let first: Vec<_> = texts
            .iter()
            .map(|text| {
                // One is asked for again and again.
                cache.shape(&font, &whole(&texts[0]), &[]);
                let shaped = cache.shape(&font, &whole(text), &[]);
                assert!(cache.bytes() <= BUDGET && cache.bytes() == counted(&cache));
                shaped
            })
            .collect();
        let entries = cache.places.len();
        assert!((90..120).contains(&entries), "{entries}");
        // From the newest one on, so that none leaves that is still to come.
        for number in std::iter::once(0).chain((1..200).rev()) {
            let again = cache.shape(&font, &whole(&texts[number]), &[]);
            let found = Arc::ptr_eq(&again, &first[number]);
            assert_eq!(found, number == 0 || number > 200 - entries, "{number}");
            assert_eq!(cache.places.len(), entries);
        }
        // Small ones fill the slots of the large, and large ones theirs.
        for (count, length) in [(20_000, 1), (300, 1_000)] {
            for number in 0..count {
                let text = format!("{}{number}", "a".repeat(length));
                let run = Run {
                    range: 0..text.len(),
                    ..run("two")
                };
                cache.shape(&font, &Run { text: &text, ..run }, &[]);
                assert!(cache.bytes() <= BUDGET);
            }
            assert_eq!(cache.bytes(), counted(&cache));
        }
    }

    #[test]
    fn a_run_past_the_budget_is_not_kept() {
        let (font, mut cache) = (font(2), ShapeCache::new());
        let small = cache.shape(&font, &run("two"), &[]);
        let bytes = cache.bytes();
        let text = "a".repeat(BUDGET / size_of::<ShapedGlyph>());
        let large = Run {
            text: &text,
            range: 0..text.len(),
            ..run("two")
        };
        cache.shape(&font, &large, &[]);
        assert_eq!(cache.bytes(), bytes);
        assert!(Arc::ptr_eq(&small, &cache.shape(&font, &run("two"), &[])));
    }

    #[test]
    fn lines_that_differ_in_their_middle_alone_are_all_kept() {
        let (font, mut cache) = (font(2), ShapeCache::new());
        // As a terminal's, centred.
        let line = |number| format!("{0}two {number:02}{0}", " ".repeat(100));
        let lines: Vec<String> = (0..60).map(line).collect();
        let mut shape = |text| {
            let run = Run {
                range: 0..206,
                ..run(text)
            };
            cache.shape(&font, &run, &[])
        };
        let first: Vec<_> = lines.iter().map(|text| shape(text)).collect();
        for (text, first) in lines.iter().zip(&first) {
            assert!(Arc::ptr_eq(first, &shape(text)), "{text:?}");
        }
    }

    #[test]
    fn runs_of_one_hash_push_each_other_out() {
        let (font, mut cache) = (font(2), ShapeCache::new());
        // The last step of a hash is a feature without a range, whose second
        // word this one takes away.
        cache.seed = Seed::fixed([1, u64::MAX]);
        let texts: Vec<String> = (0..40).map(|number| format!("two {number}")).collect();
        for text in texts.iter().chain(&texts) {
            let run = Run {
                range: 0..text.len(),
                ..run(text)
            };
            let features = [Feature::new(b"kern", 1)];
            let shaped = cache.shape(&font, &run, &features);
            assert_eq!(*shaped, shape(&font, &run, &features));
            assert_eq!(cache.bytes(), counted(&cache));
        }
        assert_eq!(cache.places.len(), PROBES);
    }
}

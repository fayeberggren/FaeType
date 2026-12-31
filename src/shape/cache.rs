//! The shaping cache: what the last runs came to, found again by all that a
//! result depends on (`docs/design.md`, Shaping cache).

use std::fmt;
use std::sync::Arc;

use super::{CONTEXT, Feature, Run, ShapedGlyph, ShapedRun, shape};
use crate::face::FaceInstance;
use crate::lookup::{Seed, Table, same_bytes};

/// The most bytes that a cache holds.
pub const BUDGET: usize = 4 << 20;

/// Sentinel marking the end of the intrusive free list.
const NO_FREE: u32 = u32::MAX;

/// Language tags up to this length are stored inline inside [`Entry`].
const INLINE_LANG: usize = 8;

/// The last runs of one user, evicted by CLOCK (second-chance).
pub struct ShapeCache {
    seed: Seed,
    /// Where the entry of a run stands in `slots`, by the run's hash.
    places: Table<u32>,
    slots: Vec<Slot>,
    /// Index of the first vacant slot (chained via `Slot::meta`), or [`NO_FREE`].
    free: u32,
    /// Next slot index inspected by the CLOCK eviction hand.
    hand: usize,
    /// The bytes that the entries hold outside `slots`.
    held: usize,
}

struct Slot {
    /// When occupied: `0` (untouched) or `1` (touched since last sweep).
    /// When vacant: index of the next vacant slot, or [`NO_FREE`].
    meta: u32,
    entry: Option<Entry>,
}

impl Slot {
    /// Whether its entry is for this run, whose range doesn't leave its text.
    /// O(bytes of the run + features). A call of its own would cost a hit 35
    /// instructions more.
    #[inline(always)]
    fn is(&self, instance: &FaceInstance, run: &Run, kind: u32, features: &[Feature]) -> bool {
        let Some(entry) = &self.entry else {
            return false;
        };
        let text = run.text.as_bytes();
        let [before, behind] = &entry.context;
        let same = || entry.face == instance.face().id() && *entry.coords == *instance.coords();
        let lang = run.language.as_bytes();
        let lang_len = usize::from(entry.language_len);
        let same_lang = if lang_len <= INLINE_LANG {
            lang.len() == lang_len
                && match lang_len {
                    0 => true,
                    1 => entry.language[0] == lang[0],
                    2 => entry.language[0] == lang[0] && entry.language[1] == lang[1],
                    3 => {
                        entry.language[0] == lang[0]
                            && entry.language[1] == lang[1]
                            && entry.language[2] == lang[2]
                    }
                    4 => {
                        u32::from_le_bytes([
                            entry.language[0],
                            entry.language[1],
                            entry.language[2],
                            entry.language[3],
                        ]) == u32::from_le_bytes([lang[0], lang[1], lang[2], lang[3]])
                    }
                    _ => entry.language[..lang_len] == *lang,
                }
        } else {
            same_bytes(entry.long_language.as_bytes(), lang)
        };
        entry.kind == kind
            && before.fits(run.range.start)
            && behind.fits(text.len() - run.range.end)
            && (entry.instance == instance.id() || same())
            && same_lang
            && (features.is_empty() && entry.features.is_empty() || *entry.features == *features)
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
    /// Short language tags inline (zero heap alloc); `u8::MAX` selects `long_language`.
    language_len: u8,
    language: [u8; INLINE_LANG],
    long_language: Box<str>,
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
fn hash(seed: &Seed, instance: &FaceInstance, run: &Run, kind: u32, features: &[Feature]) -> u64 {
    let pair = |high: u32, low: u32| u64::from(high) << 32 | u64::from(low);
    let mut mix = seed.mix();
    // The bytes of the context that count for certain, however long its
    // characters are.
    let start = run.range.start.saturating_sub(CONTEXT);
    let end = run.text.len().min(run.range.end + CONTEXT);
    let text = &run.text.as_bytes()[start..end];
    mix.pair(instance.hash(), pair(text.len() as u32, kind));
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
            + size_of_val(&*self.long_language)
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
            slots: Vec::new(),
            free: NO_FREE,
            hand: 0,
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
        let kind = kind(run);
        let hash = hash(&self.seed, instance, run, kind, features);
        // The first entry of the hash is nearly always the one; check and touch
        // its slot in a single lookup.
        if let Some(place) = self.places.find(hash, |_| true).copied()
            && let Some(slot) = self.slots.get_mut(place as usize)
            && slot.is(instance, run, kind, features)
            && let Some(entry) = &slot.entry
        {
            if slot.meta == 0 {
                slot.meta = 1;
            }
            return entry.shaped.clone();
        }
        self.shape_miss(hash, instance, run, kind, features)
    }

    /// Handles a cache lookup whose first probe did not match: checks remaining
    /// probes of the same hash, then shapes anew on a true miss.
    #[cold]
    fn shape_miss(
        &mut self,
        hash: u64,
        instance: &FaceInstance,
        run: &Run,
        kind: u32,
        features: &[Feature],
    ) -> Arc<ShapedRun> {
        if let Some(place) = self.find(hash, instance, run, kind, features)
            && let Some(slot) = self.slots.get_mut(place as usize)
            && let Some(entry) = &slot.entry
        {
            if slot.meta == 0 {
                slot.meta = 1;
            }
            return entry.shaped.clone();
        }
        self.shape_anew(hash, instance, run, kind, features)
    }

    /// Where the entry for the run stands, among all of its hash. O(bytes of the
    /// run + features) for each of them.
    #[cold]
    fn find(
        &self,
        hash: u64,
        instance: &FaceInstance,
        run: &Run,
        kind: u32,
        features: &[Feature],
    ) -> Option<u32> {
        let is_run = |&place: &u32| self.slots[place as usize].is(instance, run, kind, features);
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
        kind: u32,
        features: &[Feature],
    ) -> Arc<ShapedRun> {
        let shaped = Arc::new(shape(instance, run, features));
        if run.text.get(run.range.clone()).is_none() {
            return shaped;
        }
        let before = Context::new(run.text[..run.range.start].chars().rev());
        let behind = Context::new(run.text[run.range.end..].chars());
        let text = run.range.start - before.bytes..run.range.end + behind.bytes;
        let lang_bytes = run.language.as_bytes();
        let (language_len, language, long_language) = if lang_bytes.len() <= INLINE_LANG {
            let mut buf = [0_u8; INLINE_LANG];
            buf[..lang_bytes.len()].copy_from_slice(lang_bytes);
            (lang_bytes.len() as u8, buf, Box::from(""))
        } else {
            (u8::MAX, [0_u8; INLINE_LANG], run.language.into())
        };
        self.keep(Entry {
            hash,
            instance: instance.id(),
            face: instance.face().id(),
            coords: instance.coords().into(),
            kind,
            language_len,
            language,
            long_language,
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
        let grows = self.free == NO_FREE && self.slots.len() + more > room;
        if grows { 2 * room.max(8) } else { room }
    }

    /// Keeps `entry`, evicting untouched entries by CLOCK until it fits. O(1)
    /// amortised per evicted entry.
    fn keep(&mut self, entry: Entry) {
        let (hash, bytes) = (entry.hash, entry.bytes());
        if self.frame(0) + bytes > BUDGET {
            return;
        }
        while self.frame(1) + self.held + bytes > BUDGET {
            let Some(oldest) = self.evict_next() else {
                return;
            };
            let Some(entry) = &self.slots[oldest as usize].entry else {
                return;
            };
            self.places.remove(entry.hash, |&place| place == oldest);
            self.release(oldest);
        }
        self.slots.reserve_exact(self.room(1) - self.slots.len());
        let place = if self.free == NO_FREE {
            let place = self.slots.len() as u32;
            self.slots.push(Slot {
                meta: 0,
                entry: Some(entry),
            });
            place
        } else {
            let place = self.free;
            let slot = &mut self.slots[place as usize];
            self.free = slot.meta;
            slot.meta = 0;
            slot.entry = Some(entry);
            place
        };
        self.held += bytes;
        if let Some(crowded) = self.places.insert(hash, place) {
            self.release(crowded);
        }
    }

    /// Advances the CLOCK hand until finding an occupied untouched slot, clearing
    /// touched bits along the way. O(1) amortised.
    fn evict_next(&mut self) -> Option<u32> {
        let len = self.slots.len();
        if self.places.len() == 0 || len == 0 {
            return None;
        }
        loop {
            if self.hand >= len {
                self.hand = 0;
            }
            let place = self.hand;
            self.hand += 1;
            let slot = &mut self.slots[place];
            if slot.entry.is_none() {
                continue;
            }
            if slot.meta != 0 {
                slot.meta = 0;
                continue;
            }
            return Some(place as u32);
        }
    }

    /// Lets go of the entry at `place`, which `places` has no more. O(1).
    fn release(&mut self, place: u32) {
        let slot = &mut self.slots[place as usize];
        slot.meta = std::mem::replace(&mut self.free, place);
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
        #[expect(clippy::reversed_empty_ranges)]
        for range in [1..2, 0..9, 5..4, 9..9] {
            let run = Run {
                range,
                ..run("é two")
            };
            assert_eq!(cache.shape(&font, &run, &[]).glyphs, []);
        }
        assert_eq!(cache.bytes(), 0);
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

//! The shaping cache (`docs/design.md`, Shaping): shaped runs in a
//! 4 MiB least-recently-used cache keyed by face instance, size,
//! features, script, language, direction, and a hash of the run's text
//! with its context. Each entry keeps its key with the text, and a hit
//! compares it, so a hash collision is a miss. A key is hashed with the
//! cache's random seed and found in a table that compares a bounded number
//! of keys per lookup (`crate::lookup`), so runs whose keys collide cost
//! misses, their own and those of runs of nearby homes, never longer
//! lookups.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use crate::face::FaceInstance;
use crate::lookup::{Seed, Table, same_bytes};
use crate::unicode::props::Script;

use super::{CONTEXT, Feature, Run, ShapedGlyph, ShapedRun, shape};

/// The bytes the cache holds at most (`docs/design.md`, Shaping).
pub const BUDGET: usize = 4 << 20;

/// What a cached run was shaped from, which [`Key::matches`] compares.
#[derive(Debug)]
struct Key {
    /// The number of the run's instance, and those of its face and its
    /// normalized coordinates, by which an equal instance made anew matches.
    /// No other instance or face takes these numbers, so the key keeps
    /// neither alive.
    instance: u64,
    face: u64,
    coords: Box<[i32]>,
    /// The run's size, script, and direction, and its language's length
    /// ([`fields`]).
    fields: u64,
    features: Vec<Feature>,
    language: String,
    /// The run's text with its context, the context's bytes before the
    /// run and after it, and whether the context holds [`CONTEXT`]
    /// characters there, rather than all of the text's.
    text: String,
    before: usize,
    after: usize,
    full: [bool; 2],
}

impl Key {
    /// Where the key's text lies around `run` in `run.text`, if it can: as
    /// far as the key's context reaches on each side, and to the end of the
    /// text on a side where the key's context holds fewer than [`CONTEXT`]
    /// characters, for all of them lie there. The run's own context is not
    /// counted out, since equal bytes hold equal characters. O(1).
    fn window(&self, run: &Run) -> Option<Range<usize>> {
        let from = run.range.start.checked_sub(self.before)?;
        let to = run.range.end.checked_add(self.after)?;
        let reaches = (self.full[0] || from == 0) && (self.full[1] || to == run.text.len());
        reaches.then_some(from..to)
    }

    /// The key's window around `run` ([`Key::window`]) if the key may be
    /// the run's of `fields` ([`fields`]) in `instance`: all but bytes
    /// compared, with the instance shared, as a clone of the key's is.
    /// O(1).
    fn fit(&self, instance: &FaceInstance, run: &Run, fields: u64) -> Option<Range<usize>> {
        let fits = self.fields == fields && self.instance == instance.id();
        if fits { self.window(run) } else { None }
    }

    /// Whether the key's bytes are those of `run`'s text in `window`, of
    /// its language, and of `features`, for a key that fits it
    /// ([`Key::fit`]). The text is compared through [`same_bytes`], the
    /// language, mostly a short tag, a byte at a time, and the features one
    /// by one. O(t + f) for the t bytes of the text and language and f
    /// features.
    #[inline(always)]
    fn same_bytes(&self, run: &Run, window: Range<usize>, features: &[Feature]) -> bool {
        let mut language = self.language.bytes().zip(run.language.bytes());
        let same = (run.text.as_bytes().get(window))
            .is_some_and(|text| same_bytes(text, self.text.as_bytes()))
            && self.language.len() == run.language.len()
            && language.all(|(a, b)| a == b)
            && self.features.len() == features.len();
        if !same {
            return false;
        }
        for (a, b) in self.features.iter().zip(features) {
            if a != b {
                return false;
            }
        }
        true
    }

    /// Whether the key is `run`'s of `fields` ([`fields`]) in `instance`
    /// with `features`. O(t + a + f) for the t bytes of the text and
    /// language, the a axes of the instances, and f features.
    fn matches(
        &self,
        instance: &FaceInstance,
        run: &Run,
        fields: u64,
        features: &[Feature],
    ) -> bool {
        self.fields == fields
            && self.face == instance.face().id()
            && *self.coords == *instance.coords()
            && self.language == run.language
            && self.features == features
            && self
                .window(run)
                .is_some_and(|window| run.text.as_bytes().get(window) == Some(self.text.as_bytes()))
    }
}

/// An entry and its neighbors in recency order.
struct Slot {
    hash: u64,
    key: Key,
    run: Arc<ShapedRun>,
    bytes: usize,
    /// Newer and older slots.
    newer: Option<usize>,
    older: Option<usize>,
}

/// A slot without its hash, which would tell, with the others', which keys
/// collide under the cache's seed.
impl fmt::Debug for Slot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Slot")
            .field("key", &self.key)
            .field("run", &self.run)
            .field("bytes", &self.bytes)
            .field("newer", &self.newer)
            .field("older", &self.older)
            .finish_non_exhaustive()
    }
}

/// Shaped runs, most recently used first. Keep one for all the text a
/// thread shapes and lays out, and pass it to each
/// [`ParagraphLayout`](crate::layout::ParagraphLayout).
#[derive(Debug, Default)]
pub struct ShapeCache {
    slots: Vec<Option<Slot>>,
    free: Vec<usize>,
    /// Each live slot's index, by its key's hash under `seed`.
    by_hash: Table<usize>,
    seed: Seed,
    newest: Option<usize>,
    oldest: Option<usize>,
    bytes: usize,
}

/// The run's text with up to [`CONTEXT`] characters on each side, as its
/// range in `run.text`, and whether each side holds [`CONTEXT`]. O(c) for
/// the c bytes of the context.
fn with_context(run: &Run) -> (Range<usize>, [bool; 2]) {
    let before = &run.text[..run.range.start];
    let starts = before.char_indices().rev().take(CONTEXT);
    let (before_chars, start) = starts.fold((0, run.range.start), |(n, _), (at, _)| (n + 1, at));
    let after = &run.text[run.range.end..];
    let ends = after.char_indices().skip(1).map(|(at, _)| at);
    let ends = ends.chain([after.len()]).take(CONTEXT);
    let (after_chars, end) = ends.fold((0, 0), |(n, _), at| (n + 1, at));
    (
        start..run.range.end + end,
        [before_chars == CONTEXT, after_chars == CONTEXT],
    )
}

/// A run's size, script, and direction, and its language's length, in a
/// word: the size in its lowest 16 bits, the script and the direction in
/// the next 8 each, and the length above, as far as it fits, which a key
/// compares with the language itself. A key that fits a run
/// ([`Key::fit`]) compares no other size, script, or direction, so each
/// keeps its own bits. O(1).
fn fields(run: &Run) -> u64 {
    u64::from(run.size)
        | (run.script as u64) << 16
        | (run.direction as u64) << 24
        | (run.language.len() as u64) << 32
}

// The script's 8 bits hold every script, the last generated `Unknown`.
const _: () = assert!((Script::Unknown as u64) < 1 << 8);

/// The hash under `seed` of `run`'s key in `instance` with `features`,
/// with the run's fields ([`fields`]), which a lookup compares: of the
/// run's text with the nearest [`CONTEXT`] bytes on each side, or all of
/// the text's there when fewer, which lie in its context whatever
/// characters they belong to, the run's place in those, its fields, the
/// instance, and the features. Runs of one text and place share a hash
/// where only their languages differ, in languages of one length, or their
/// contexts, past those bytes. Keys that match a run ([`Key::matches`])
/// hash alike. O(t + f) for t bytes of text and f features.
fn key_hash(seed: &Seed, instance: &FaceInstance, run: &Run, features: &[Feature]) -> (u64, u64) {
    let bytes = run.text.as_bytes();
    let (start, end) = (run.range.start, run.range.end);
    let from = start.saturating_sub(CONTEXT);
    let to = end.saturating_add(CONTEXT).min(bytes.len());
    let mut mix = seed.mix();
    mix.bytes(bytes.get(from..to).unwrap_or_default());
    // The run's place in the bytes hashed tells apart runs of one text
    // whose bytes reach the same ends of it.
    let place = start.wrapping_sub(from) | to.wrapping_sub(end) << 8;
    let fields = fields(run);
    mix.pair(fields ^ instance.hash(), place as u64);
    for feature in features {
        let tag = u64::from(u32::from_be_bytes(feature.tag.0));
        mix.pair(
            tag << 32 | u64::from(feature.value),
            u64::from(feature.start) << 32 | u64::from(feature.end),
        );
    }
    (mix.finish(), fields)
}

impl ShapeCache {
    pub fn new() -> ShapeCache {
        ShapeCache::default()
    }

    /// The bytes the cache holds.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// `run` shaped in `instance` with `features`: cached, or shaped and
    /// kept, the least recently used runs dropped past the budget.
    /// O(text + key) on a hit, plus [`shape`]'s cost on a miss.
    pub fn shape(
        &mut self,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
    ) -> Arc<ShapedRun> {
        let (hash, fields) = key_hash(&self.seed, instance, run, features);
        let slots = &self.slots;
        let mut window = None;
        let fitting = self.by_hash.find(hash, |&index| {
            window = slots[index]
                .as_ref()
                .and_then(|slot| slot.key.fit(instance, run, fields));
            window.is_some()
        });
        if let (Some(&index), Some(window)) = (fitting, window) {
            let slot = slots[index].as_ref().expect("a live slot");
            if slot.key.same_bytes(run, window, features) {
                let shaped = slot.run.clone();
                if self.newest != Some(index) {
                    self.touch(index);
                }
                return shaped;
            }
        }
        self.find_or_shape(hash, fields, instance, run, features)
    }

    /// [`ShapeCache::shape`] of a run of `hash` that the first key fitting
    /// it with its instance shared ([`Key::fit`]) does not match, if any:
    /// a hit on an equal instance not shared, a hit past a fitting key
    /// whose bytes differ, or a miss. O(as for [`shape`]) plus O(t) for the
    /// t bytes of the key, and O(PROBES + c) per run dropped.
    #[cold]
    #[inline(never)]
    fn find_or_shape(
        &mut self,
        hash: u64,
        fields: u64,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
    ) -> Arc<ShapedRun> {
        // First, as a lookup that counts the context out does, so that a
        // range off the text's characters panics whatever the cache holds.
        let (context, full) = with_context(run);
        let text = &run.text[context.clone()];
        // A range that ends before it starts shapes to nothing, and is not
        // kept. No key matches it: a key's window around it ([`Key::window`])
        // falls short of the key's text by as much as the range runs back.
        if run.range.start > run.range.end {
            return Arc::new(shape(instance, run, features));
        }
        let slots = &self.slots;
        let found = self.by_hash.find(hash, |&index| {
            let slot = slots[index].as_ref();
            slot.is_some_and(|slot| slot.key.matches(instance, run, fields, features))
        });
        if let Some(&index) = found {
            self.touch(index);
            return self.slots[index].as_ref().expect("a live slot").run.clone();
        }
        let shaped = Arc::new(shape(instance, run, features));
        let key = Key {
            instance: instance.id(),
            face: instance.face().id(),
            coords: instance.coords().into(),
            fields,
            features: features.to_vec(),
            language: run.language.to_string(),
            text: text.to_string(),
            before: run.range.start - context.start,
            after: context.end - run.range.end,
            full,
        };
        let bytes = std::mem::size_of::<Slot>()
            + std::mem::size_of_val(&*key.coords)
            + key.text.len()
            + key.language.len()
            + key.features.len() * std::mem::size_of::<Feature>()
            + shaped.glyphs.len() * std::mem::size_of::<ShapedGlyph>();
        // A run larger than the whole cache is not kept.
        if bytes > BUDGET {
            return shaped;
        }
        while self.bytes + bytes > BUDGET {
            match self.oldest {
                Some(oldest) => self.remove(oldest),
                None => break,
            }
        }
        let slot = Slot {
            hash,
            key,
            run: shaped.clone(),
            bytes,
            newer: None,
            older: self.newest,
        };
        let index = match self.free.pop() {
            Some(index) => {
                self.slots[index] = Some(slot);
                index
            }
            None => {
                self.slots.push(Some(slot));
                self.slots.len() - 1
            }
        };
        if let Some(newest) = self.newest {
            self.slot(newest).newer = Some(index);
        }
        self.newest = Some(index);
        self.oldest.get_or_insert(index);
        self.bytes += bytes;
        // A slot of the new one's home may leave early, when the table's
        // window of it is full (`crate::lookup`).
        if let Some(dropped) = self.by_hash.insert(hash, index) {
            self.release(dropped);
        }
        shaped
    }

    fn slot(&mut self, index: usize) -> &mut Slot {
        self.slots[index].as_mut().expect("a live slot")
    }

    /// Takes slot `index` out of the recency list. O(1).
    fn unlink(&mut self, index: usize) {
        let (newer, older) = {
            let slot = self.slot(index);
            (slot.newer.take(), slot.older.take())
        };
        match newer {
            Some(n) => self.slot(n).older = older,
            None => self.newest = older,
        }
        match older {
            Some(o) => self.slot(o).newer = newer,
            None => self.oldest = newer,
        }
    }

    /// Makes slot `index` the most recent. O(1).
    fn touch(&mut self, index: usize) {
        if self.newest == Some(index) {
            return;
        }
        self.unlink(index);
        let newest = self.newest;
        self.slot(index).older = newest;
        if let Some(n) = newest {
            self.slot(n).newer = Some(index);
        }
        self.newest = Some(index);
        self.oldest.get_or_insert(index);
    }

    /// Drops slot `index`, which `by_hash` no longer holds. O(1).
    fn release(&mut self, index: usize) -> Slot {
        self.unlink(index);
        let slot = self.slots[index].take().expect("a live slot");
        self.bytes -= slot.bytes;
        self.free.push(index);
        slot
    }

    /// Drops slot `index`. O(PROBES + c) for the c slots of its hash's
    /// cluster in `by_hash` (`crate::lookup`).
    fn remove(&mut self, index: usize) {
        let slot = self.release(index);
        self.by_hash.remove(slot.hash, |&held| held == index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Direction;
    use crate::tables::Tag;
    use crate::test_fonts as text;

    #[test]
    fn hits_return_the_same_run_and_context_is_part_of_the_key() {
        let neue = FaceInstance::new(text::bundled()[2].clone(), &[]);
        let mut cache = ShapeCache::new();
        let run = |text: &'static str, range: std::ops::Range<usize>| Run {
            text,
            range,
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        };
        let first = cache.shape(&neue, &run("To be", 0..5), &[]);
        let again = cache.shape(&neue, &run("To be", 0..5), &[]);
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(*first, shape(&neue, &run("To be", 0..5), &[]));
        // The same run text in other context is another entry.
        let other = cache.shape(&neue, &run("xTo bex", 1..6), &[]);
        assert!(!Arc::ptr_eq(&first, &other));
        // Features are part of the key.
        let unkerned = cache.shape(&neue, &run("To be", 0..5), &[Feature::new(b"kern", 0)]);
        assert!(!Arc::ptr_eq(&first, &unkerned));
        assert!(cache.bytes() > 0 && cache.bytes() < BUDGET);
    }

    #[test]
    fn the_least_recently_used_runs_leave_first() {
        let neue = FaceInstance::new(text::bundled()[2].clone(), &[]);
        let mut cache = ShapeCache::new();
        let texts: Vec<String> = (0..20_000).map(|i| format!("word {i}")).collect();
        fn run(text: &str) -> Run<'_> {
            Run {
                text,
                range: 0..text.len(),
                script: Script::Latin,
                language: "",
                direction: Direction::LeftToRight,
                size: 0,
            }
        }
        let kept = cache.shape(&neue, &run(&texts[0]), &[]);
        for (i, text) in texts.iter().enumerate().skip(1) {
            cache.shape(&neue, &run(text), &[]);
            // Keep the first run in use.
            if i % 100 == 0 {
                assert!(Arc::ptr_eq(
                    &kept,
                    &cache.shape(&neue, &run(&texts[0]), &[])
                ));
            }
        }
        assert!(cache.bytes() <= BUDGET);
        assert!(Arc::ptr_eq(
            &kept,
            &cache.shape(&neue, &run(&texts[0]), &[])
        ));
        let evicted = cache.shape(&neue, &run(&texts[1]), &[]);
        assert_eq!(*evicted, shape(&neue, &run(&texts[1]), &[]));
    }

    fn latin<'a>(text: &'a str, range: Range<usize>) -> Run<'a> {
        Run {
            text,
            range,
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        }
    }

    /// The cache's slots, its table, its recency list, and its bytes agree.
    fn check(cache: &ShapeCache) {
        let live = cache.slots.iter().flatten().count();
        assert_eq!(cache.by_hash.len(), live);
        let mut listed = 0;
        let mut at = cache.newest;
        while let Some(index) = at {
            listed += 1;
            at = cache.slots[index].as_ref().unwrap().older;
        }
        assert_eq!(listed, live);
        let bytes: usize = cache.slots.iter().flatten().map(|slot| slot.bytes).sum();
        assert_eq!(cache.bytes(), bytes);
        for (index, slot) in cache.slots.iter().enumerate() {
            if let Some(slot) = slot {
                assert_eq!(cache.by_hash.find(slot.hash, |&i| i == index), Some(&index));
            }
        }
    }

    /// A run hits exactly when its text with up to [`CONTEXT`] characters
    /// on each side, and its place in that, are those of a run still kept,
    /// as counting the characters out on every lookup would decide, over
    /// texts of characters of one to four bytes. A run is kept until a
    /// table of the runs' hashes drops it, which depends on the seed: a
    /// random one drops few runs, mostly none, and one that hashes all runs
    /// without context alike drops some for certain.
    #[test]
    fn hits_exactly_runs_of_equal_text_and_context() {
        let neue = FaceInstance::new(text::bundled()[2].clone(), &[]);
        let alphabet = ['a', 'b', 'é', 'ж', '€', '中', '𝄞'];
        for (seed, drops) in [(Seed::new(), 0..50), (Seed::fixed([7, 0]), 1..3000)] {
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut random = |n: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % n as u64) as usize
            };
            let mut cache = ShapeCache::new();
            cache.seed = seed;
            let mut table = Table::default();
            // Each miss's run, and its reference while the table holds it.
            let (mut kept, mut runs) = (Vec::new(), Vec::new());
            let (mut hits, mut dropped) = (0, 0);
            for _ in 0..3000 {
                let length = random(15) + 1;
                let chars: Vec<char> = (0..length)
                    .map(|_| alphabet[random(2) * random(7)])
                    .collect();
                let text: String = chars.iter().collect();
                let first = random(length);
                let last = first + 1 + random((length - first).min(3));
                let offset = |c: usize| chars[..c].iter().map(|ch| ch.len_utf8()).sum::<usize>();
                let from = first.saturating_sub(CONTEXT);
                let to = (last + CONTEXT).min(length);
                let reference = Some((
                    chars[from..to].iter().collect::<String>(),
                    offset(first) - offset(from),
                    offset(last) - offset(from),
                ));
                let run = latin(&text, offset(first)..offset(last));
                let shaped = cache.shape(&neue, &run, &[]);
                let earlier = runs.iter().position(|other| Arc::ptr_eq(other, &shaped));
                let equal = kept.iter().position(|key| *key == reference);
                assert_eq!(earlier, equal, "{reference:?} in {text:?}");
                if equal.is_some() {
                    hits += 1;
                    continue;
                }
                let hash = key_hash(&cache.seed, &neue, &run, &[]).0;
                let left = table.insert(hash, runs.len());
                kept.push(reference);
                runs.push(shaped);
                if let Some(left) = left {
                    kept[left] = None;
                    dropped += 1;
                }
            }
            let misses = runs.len();
            assert!(hits > 200 && misses > 200, "{hits} hits, {misses} misses");
            assert!(drops.contains(&dropped), "{dropped} dropped");
            check(&cache);
        }
    }

    /// Runs that all share one hash, as an adversary's could: each shaping
    /// returns its own run's glyphs, the table holds at most [`PROBES`] of
    /// them, and the slots it drops leave the recency list and the bytes.
    #[test]
    fn colliding_runs_shape_their_own_text_or_miss() {
        use crate::lookup::PROBES;
        let neue = FaceInstance::new(text::bundled()[2].clone(), &[]);
        let mut cache = ShapeCache::new();
        // A run's hash folds its fields and instance last, by the seed's
        // second word xored with the run's place in the bytes hashed, 0 for
        // a run that is all of its text: with that word 0, every product
        // is 0.
        cache.seed = Seed::fixed([7, 0]);
        let texts: Vec<String> = (0..200).map(|i| format!("word {i}")).collect();
        fn run(text: &str) -> Run<'_> {
            latin(text, 0..text.len())
        }
        let hash = |cache: &ShapeCache, text: &str| key_hash(&cache.seed, &neue, &run(text), &[]).0;
        assert_eq!(hash(&cache, "word 0"), hash(&cache, "word 1"));
        let mut shaped = Vec::new();
        for text in &texts {
            let first = cache.shape(&neue, &run(text), &[]);
            assert!(Arc::ptr_eq(&first, &cache.shape(&neue, &run(text), &[])));
            assert_eq!(*first, shape(&neue, &run(text), &[]));
            shaped.push(first);
            check(&cache);
        }
        assert!(cache.by_hash.len() <= PROBES);
        // The runs kept are found, and the others shape again.
        for (text, first) in texts.iter().zip(&shaped) {
            let again = cache.shape(&neue, &run(text), &[]);
            assert_eq!(*again, **first);
        }
        check(&cache);
    }

    /// An instance equal to the kept run's but not shared with it, made
    /// anew from the same face, hits through the full comparison.
    #[test]
    fn hits_through_an_equal_instance_not_shared() {
        let face = text::bundled()[2].clone();
        let (one, other) = (
            FaceInstance::new(face.clone(), &[]),
            FaceInstance::new(face, &[]),
        );
        assert!(one == other && one.id() != other.id());
        let mut cache = ShapeCache::new();
        let first = cache.shape(&one, &latin("To be", 0..5), &[]);
        assert!(Arc::ptr_eq(
            &first,
            &cache.shape(&other, &latin("To be", 0..5), &[])
        ));
        // Text of another place in its context misses.
        let other_place = cache.shape(&one, &latin("To be", 0..2), &[]);
        assert!(!Arc::ptr_eq(&first, &other_place));
        check(&cache);
    }

    /// The cache lets a face go when its last owner does, and does not take
    /// another opened from the same bytes for it.
    #[test]
    fn a_dropped_face_is_freed_and_not_found_again() {
        let open = || FaceInstance::new(text::bundled()[2].clone(), &[]);
        let mut cache = ShapeCache::new();
        // Every key hashes alike, as in the test of colliding runs above.
        cache.seed = Seed::fixed([7, 0]);
        let run = latin("To be", 0..5);
        let one = open();
        let face = Arc::downgrade(one.face());
        let first = cache.shape(&one, &run, &[]);
        drop(one);
        assert!(face.upgrade().is_none());
        assert!(cache.bytes() > 0);
        let again = cache.shape(&open(), &run, &[]);
        assert!(!Arc::ptr_eq(&first, &again));
        assert_eq!(first, again);
        check(&cache);
    }

    /// Two instances of one face at other coordinates keep a run each, even
    /// where their keys share a hash.
    #[test]
    fn instances_at_other_coordinates_miss() {
        // An `fvar` of one axis, `wght` from 100 through 400 to 900.
        let mut fvar = vec![0, 1, 0, 0, 0, 16, 0, 2, 0, 1, 0, 20, 0, 0, 0, 8];
        fvar.extend(b"wght");
        fvar.extend(
            [100, 400, 900u32]
                .iter()
                .flat_map(|v| (v << 16).to_be_bytes()),
        );
        fvar.extend([0; 4]);
        let face = crate::color::tests::face(&[(b"fvar", fvar)]);
        let at = |value| {
            let tag = Tag(*b"wght");
            FaceInstance::new(face.face().clone(), &[(tag, value)])
        };
        let (light, bold) = (at(100.0), at(900.0));
        assert!(light != bold);
        let mut cache = ShapeCache::new();
        // Every key hashes alike here too.
        cache.seed = Seed::fixed([7, 0]);
        let run = latin("To be", 0..5);
        let first = cache.shape(&light, &run, &[]);
        let other = cache.shape(&bold, &run, &[]);
        assert!(!Arc::ptr_eq(&first, &other));
        for (instance, kept) in [(light, first), (bold, other)] {
            assert!(Arc::ptr_eq(&kept, &cache.shape(&instance, &run, &[])));
        }
        check(&cache);
    }

    /// A run whose range ends before it starts shapes to nothing and is
    /// not kept, so it is never found.
    #[test]
    fn a_reversed_range_misses() {
        let neue = FaceInstance::new(text::bundled()[2].clone(), &[]);
        let mut cache = ShapeCache::new();
        let reversed = || Range { start: 5, end: 3 };
        let first = cache.shape(&neue, &latin("aaaaaaaa", reversed()), &[]);
        assert!(first.glyphs.is_empty());
        let again = cache.shape(&neue, &latin("aaaaaaaa", reversed()), &[]);
        assert!(!Arc::ptr_eq(&first, &again));
        assert_eq!(cache.bytes(), 0);
        check(&cache);
    }
}

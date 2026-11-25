//! The shaping cache (`docs/design.md`, Shaping): shaped runs in a
//! 4 MiB least-recently-used cache keyed by face instance, size,
//! features, script, language, direction, and a hash of the run's text
//! with its context. Each entry keeps its key with the text, and a hit
//! compares it, so a hash collision is a miss.

use std::collections::HashMap;
use std::sync::Arc;

use crate::face::FaceInstance;
use crate::unicode::props::Script;

use super::{CONTEXT, Direction, Feature, Run, ShapedGlyph, ShapedRun, shape};

/// The bytes the cache holds at most, a template choice of glyph.md.
pub const BUDGET: usize = 4 << 20;

/// What a cached run was shaped from.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Key {
    instance: FaceInstance,
    size: u16,
    features: Vec<Feature>,
    script: Script,
    language: String,
    direction: Direction,
    /// The run's text with its context, and the run's place in it.
    text: String,
    start: usize,
    end: usize,
}

/// An entry and its neighbors in recency order.
#[derive(Debug)]
struct Slot {
    hash: u64,
    key: Key,
    run: Arc<ShapedRun>,
    bytes: usize,
    /// Newer and older slots.
    newer: Option<usize>,
    older: Option<usize>,
}

/// Shaped runs, most recently used first.
#[derive(Debug, Default)]
pub struct ShapeCache {
    slots: Vec<Option<Slot>>,
    free: Vec<usize>,
    by_hash: HashMap<u64, Vec<usize>>,
    newest: Option<usize>,
    oldest: Option<usize>,
    bytes: usize,
}

/// The run's text with up to [`CONTEXT`] characters on each side, and
/// the run's range in it. O(context + run).
fn with_context<'a>(run: &Run<'a>) -> (&'a str, usize, usize) {
    let before = &run.text[..run.range.start];
    let start = before
        .char_indices()
        .rev()
        .nth(CONTEXT - 1)
        .map_or(0, |(at, _)| at);
    let after = &run.text[run.range.end..];
    let end = run.range.end
        + after
            .char_indices()
            .nth(CONTEXT)
            .map_or(after.len(), |(at, _)| at);
    (
        &run.text[start..end],
        run.range.start - start,
        run.range.end - start,
    )
}

/// A hash of `bytes`, eight at a time. O(n).
fn hash_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        hash = (hash ^ word).wrapping_mul(K).rotate_left(29);
    }
    let mut tail = [0u8; 8];
    tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    (hash ^ u64::from_le_bytes(tail) ^ bytes.len() as u64).wrapping_mul(K)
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
        let (text, start, end) = with_context(run);
        let mut hash = hash_bytes(0, text.as_bytes());
        hash = hash_bytes(hash, run.language.as_bytes());
        let mut word = |value: u64| hash = (hash ^ value).wrapping_mul(0x100_0000_01B3);
        word(start as u64);
        word(end as u64);
        word(u64::from(run.size));
        word(run.script as u64);
        word(run.direction as u64);
        for feature in features {
            word(u64::from(u32::from_be_bytes(feature.tag.0)));
            word(u64::from(feature.value) << 32 | u64::from(feature.start));
            word(u64::from(feature.end));
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(instance, &mut hasher);
        word(std::hash::Hasher::finish(&hasher));

        let matches = |key: &Key| {
            key.instance == *instance
                && key.size == run.size
                && key.script == run.script
                && key.direction == run.direction
                && key.start == start
                && key.end == end
                && key.language == run.language
                && key.features == features
                && key.text == text
        };
        let found = self.by_hash.get(&hash).and_then(|slots| {
            slots
                .iter()
                .copied()
                .find(|&i| self.slots[i].as_ref().is_some_and(|s| matches(&s.key)))
        });
        if let Some(index) = found {
            self.touch(index);
            return self.slots[index].as_ref().expect("a live slot").run.clone();
        }

        let shaped = Arc::new(shape(instance, run, features));
        let key = Key {
            instance: instance.clone(),
            size: run.size,
            features: features.to_vec(),
            script: run.script,
            language: run.language.to_string(),
            direction: run.direction,
            text: text.to_string(),
            start,
            end,
        };
        let bytes = std::mem::size_of::<Slot>()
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
        self.by_hash.entry(hash).or_default().push(index);
        self.bytes += bytes;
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

    /// Drops slot `index`. O(slots of its hash).
    fn remove(&mut self, index: usize) {
        self.unlink(index);
        let slot = self.slots[index].take().expect("a live slot");
        self.bytes -= slot.bytes;
        if let Some(list) = self.by_hash.get_mut(&slot.hash) {
            list.retain(|&i| i != index);
            if list.is_empty() {
                self.by_hash.remove(&slot.hash);
            }
        }
        self.free.push(index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
}

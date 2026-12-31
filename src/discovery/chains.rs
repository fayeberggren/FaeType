//! What a collection keeps in memory of the questions asked (`docs/design.md`,
//! Discovery, Fallback): the look of each query, the chain of a style for each
//! kind of run, and the face of each cluster no chain covers.
//!
//! What a collection finds for a key changes only when a font file does, which
//! a rescan's collection tells, with entries of its own. Threads share the
//! entries under one lock, held to look a key up or to add an entry, never
//! while one is resolved; of two threads that resolve one key, both take the
//! first's entry.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

use super::look::{Look, MATCHED, Pick};
use super::matching::{Match, Rendering, RunKind};
use super::store::{LOOK, checksum};
use super::{FontCollection, Query, Slope};
use crate::chain::{Chain, Late};
use crate::face::FaceInstance;
use crate::lookup::Seed;
use crate::outline::Setting;
use crate::unicode::normalize::{self, Form};
use crate::unicode::props::Script;

/// The most entries of a sort kept: an entry past them drops all others, since
/// a layout asks for few keys, and those come back at one resolution each. A
/// chain of a desktop's `sans-serif` takes 4 KB, and as much for each of its
/// faces that text has come to; a cluster's entry takes 200 bytes.
pub(super) const CHAINS: usize = 64;
const MATCHES: usize = 256;
const CLUSTERS: usize = 4096;

/// The most looks a collection writes to the cache, so that a style that moves,
/// as a weight does in an animation, does not fill it. Past them, matching makes
/// none: a look costs several times what a match does.
pub(super) const WRITTEN: usize = 32;

type Map<T> = HashMap<Box<[u8]>, T, Seed>;

/// Mixes `word` into a 64-bit hash state. O(1).
#[inline]
fn mix(state: u64, word: u64) -> u64 {
    let product = u128::from(state ^ word) * 0x9e37_79b9_7f4a_7c15;
    product as u64 ^ (product >> 64) as u64
}

/// Hashes `bytes` into `state`, reading short strings directly without calling `checksum`. O(bytes).
#[inline]
fn mix_bytes(mut state: u64, bytes: &[u8]) -> u64 {
    let n = bytes.len();
    state = mix(state, n as u64);
    if n == 0 {
        return state;
    }
    if n <= 8 {
        let mut buf = [0u8; 8];
        buf[..n].copy_from_slice(bytes);
        return mix(state, u64::from_le_bytes(buf));
    }
    if n <= 16 {
        let first = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        let last = u64::from_le_bytes(bytes[n - 8..].try_into().expect("8 bytes"));
        return mix(mix(state, first), last);
    }
    mix(state, checksum(bytes))
}

/// Bitwise equality of two `Query` values, matching [`query_key`]. O(families).
#[inline]
fn query_eq(a: &Query, b: &Query) -> bool {
    let slope = |s: Slope| match s {
        Slope::Normal => (0u8, 0u32),
        Slope::Italic => (1u8, 0u32),
        Slope::Oblique(angle) => (2u8, angle.to_bits()),
    };
    a.weight.to_bits() == b.weight.to_bits()
        && a.width.to_bits() == b.width.to_bits()
        && slope(a.slope) == slope(b.slope)
        && a.size.map(f32::to_bits) == b.size.map(f32::to_bits)
        && a.families == b.families
}

/// Fast 64-bit hash of `query` without allocating or serializing. O(families).
#[inline]
fn hash_query(query: &Query) -> u64 {
    let (slope, angle) = match query.slope {
        Slope::Normal => (0u64, 0u32),
        Slope::Italic => (1u64, 0u32),
        Slope::Oblique(a) => (2u64, a.to_bits()),
    };
    let head = slope
        | (u64::from(query.size.is_some()) << 8)
        | (u64::from(query.families.len() as u32) << 16);
    let w = u64::from(query.weight.to_bits()) | (u64::from(query.width.to_bits()) << 32);
    let s = u64::from(angle) | (u64::from(query.size.unwrap_or(0.0).to_bits()) << 32);
    let mut state = mix(mix(mix(0x243f_6a88_85a3_08d3, head), w), s);
    for family in &query.families {
        state = mix_bytes(state, family.as_bytes());
    }
    state
}

/// Owned key for a cached [`FontCollection::chain`] result.
pub(super) struct ChainKey {
    query: Query,
    variations: Box<[Setting]>,
    kind: RunKind,
}

/// Owned key for a cached [`FontCollection::fallback`] result.
struct FallbackKey {
    query: Query,
    script: Script,
    emoji: bool,
    language: Box<str>,
    cluster: Box<str>,
}

/// Small open-addressed table keyed by a precomputed 64-bit hash with exact
/// equality verification, cleared when it reaches its entry limit. Avoids
/// serializing keys or allocating on cache hits.
pub(super) struct DirectCache<K, V> {
    /// Power-of-two slots; `None` is empty.
    slots: Vec<Option<(u64, K, V)>>,
    len: usize,
}

impl<K, V> Default for DirectCache<K, V> {
    fn default() -> DirectCache<K, V> {
        DirectCache {
            slots: Vec::new(),
            len: 0,
        }
    }
}

impl<K, V: Clone> DirectCache<K, V> {
    /// Number of cached entries. O(1).
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Looks up an entry matching `hash` and `matches`. O(1) expected.
    #[inline]
    fn get(&self, hash: u64, mut matches: impl FnMut(&K) -> bool) -> Option<V> {
        let mask = self.slots.len().checked_sub(1)?;
        let mut idx = (hash as usize) & mask;
        loop {
            match &self.slots[idx] {
                None => return None,
                Some((h, k, v)) if *h == hash && matches(k) => return Some(v.clone()),
                Some(_) => idx = (idx + 1) & mask,
            }
        }
    }

    /// Inserts `(hash, key, value)`, clearing when `len >= most`, and returns
    /// the stored value (preferring an existing equal entry). O(1) amortised.
    fn insert(
        &mut self,
        most: usize,
        hash: u64,
        key: K,
        value: V,
        mut matches: impl FnMut(&K) -> bool,
    ) -> V {
        if self.len >= most {
            for slot in &mut self.slots {
                *slot = None;
            }
            self.len = 0;
        }
        // Keep load factor <= 0.5 for short probe chains.
        if (self.len + 1) * 2 > self.slots.len() {
            let cap = (self.slots.len() * 2).max(16);
            let mut next: Vec<Option<(u64, K, V)>> = (0..cap).map(|_| None).collect();
            let mask = cap - 1;
            for entry in self.slots.drain(..).flatten() {
                let mut idx = (entry.0 as usize) & mask;
                while next[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                next[idx] = Some(entry);
            }
            self.slots = next;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            match &self.slots[idx] {
                None => {
                    self.slots[idx] = Some((hash, key, value.clone()));
                    self.len += 1;
                    return value;
                }
                Some((h, k, v)) if *h == hash && matches(k) => return v.clone(),
                Some(_) => idx = (idx + 1) & mask,
            }
        }
    }
}

/// A byte key built on the stack for typical queries, spilling to the heap only
/// past 256 bytes, so cache hits allocate nothing.
pub(super) struct StackKey {
    inline: [u8; 256],
    len: usize,
    heap: Vec<u8>,
}

impl StackKey {
    #[inline]
    pub fn new() -> StackKey {
        StackKey {
            inline: [0; 256],
            len: 0,
            heap: Vec::new(),
        }
    }

    #[inline]
    pub fn extend(&mut self, bytes: &[u8]) {
        if !self.heap.is_empty() {
            self.heap.extend_from_slice(bytes);
        } else if self.len + bytes.len() <= self.inline.len() {
            self.inline[self.len..self.len + bytes.len()].copy_from_slice(bytes);
            self.len += bytes.len();
        } else {
            self.heap.reserve((self.len + bytes.len()).max(512));
            self.heap.extend_from_slice(&self.inline[..self.len]);
            self.heap.extend_from_slice(bytes);
        }
    }

    #[inline]
    pub fn u8(&mut self, value: u8) {
        self.extend(&[value]);
    }

    #[inline]
    pub fn u32(&mut self, value: u32) {
        self.extend(&value.to_le_bytes());
    }

    #[inline]
    pub fn f32(&mut self, value: f32) {
        self.extend(&value.to_bits().to_le_bytes());
    }

    #[inline]
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.u32(bytes.len() as u32);
        self.extend(bytes);
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.heap.is_empty() {
            &self.inline[..self.len]
        } else {
            self.heap.as_slice()
        }
    }

    #[inline]
    fn into_boxed(self) -> Box<[u8]> {
        if self.heap.is_empty() {
            self.inline[..self.len].into()
        } else {
            self.heap.into_boxed_slice()
        }
    }
}

/// The entries.
#[derive(Default)]
pub(super) struct Kept {
    looks: Map<Arc<Look>>,
    matches: DirectCache<Query, Option<Match>>,
    pub chains: DirectCache<ChainKey, Arc<Chain>>,
    clusters: Map<Option<FaceInstance>>,
    fallbacks: DirectCache<FallbackKey, Option<Match>>,
}

/// The key of `query`: all of it, each part behind its length, so that keys
/// differ where a part does. O(k) for a key of k bytes.
pub(super) fn query_key(query: &Query) -> StackKey {
    let mut key = StackKey::new();
    let (slope, angle) = match query.slope {
        Slope::Normal => (0, 0.0),
        Slope::Italic => (1, 0.0),
        Slope::Oblique(angle) => (2, angle),
    };
    key.u8(slope);
    key.u8(query.size.is_some().into());
    for number in [query.weight, query.width, angle, query.size.unwrap_or(0.0)] {
        key.f32(number);
    }
    key.u32(query.families.len() as u32);
    for family in &query.families {
        key.bytes(family.as_bytes());
    }
    key
}

/// The key of a chain, or of a cluster's face, of `query`, `settings`, and
/// `kind`: all it depends on besides the collection. O(k) for a key of k bytes.
fn key_of(query: &Query, settings: &[Setting], kind: &RunKind, cluster: &str) -> StackKey {
    let mut key = query_key(query);
    key.u32(settings.len() as u32);
    for (tag, value) in settings {
        key.extend(&tag.0);
        key.f32(*value);
    }
    kind.write_key(&mut key);
    key.bytes(cluster.as_bytes());
    key
}

impl Pick {
    /// Its face, at the axis values matching chose, then at `settings`.
    fn late(&self, settings: &[Setting]) -> Late {
        let (file, index) = (self.file.clone(), self.index);
        let settings = [&self.variations(), settings].concat();
        Late::new(self.colour, move || file.instance(index, &settings))
    }
}

impl FontCollection {
    /// What `map` has under `key`, from `resolve` when there is none; past `most`
    /// entries it drops all others. O(k) expected for a key of k bytes, plus
    /// `resolve`.
    fn keep<T: Clone>(
        &self,
        map: impl Fn(&mut Kept) -> &mut Map<T>,
        most: usize,
        key: StackKey,
        resolve: impl FnOnce(&[u8]) -> T,
    ) -> T {
        let kept = || self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = map(&mut kept()).get(key.as_slice()) {
            return known.clone();
        }
        let resolved = resolve(key.as_slice());
        let mut kept = kept();
        let map = map(&mut kept);
        if map.len() >= most {
            map.clear();
        }
        map.entry(key.into_boxed()).or_insert(resolved).clone()
    }

    /// Cached [`FontCollection::match_face`]: hashes `query` directly with zero
    /// buffer serialization or heap allocation on hit, else calls `resolve`
    /// with the encoded query key. O(families) expected on hit, plus `resolve`
    /// on miss.
    pub(super) fn match_cached(
        &self,
        query: &Query,
        resolve: impl FnOnce(&[u8]) -> Option<Match>,
    ) -> Option<Match> {
        let hash = hash_query(query);
        let kept = || self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = kept().matches.get(hash, |k| query_eq(k, query)) {
            return known;
        }
        let encoded = query_key(query);
        let resolved = resolve(encoded.as_slice());
        kept()
            .matches
            .insert(MATCHES, hash, query.clone(), resolved, |k| {
                query_eq(k, query)
            })
    }

    /// Cached [`FontCollection::fallback`]: hashes arguments directly with zero
    /// buffer serialization or heap allocation on hit, else calls `resolve`.
    /// O(families + language + cluster) expected on hit, plus `resolve` on miss.
    pub(super) fn fallback_cached(
        &self,
        query: &Query,
        cluster: &str,
        script: Script,
        language: &str,
        emoji: bool,
        resolve: impl FnOnce() -> Option<Match>,
    ) -> Option<Match> {
        let tag = u64::from(script as u16) | (u64::from(emoji) << 16);
        let hash = mix_bytes(
            mix_bytes(mix(hash_query(query), tag), language.as_bytes()),
            cluster.as_bytes(),
        );
        let eq = |k: &FallbackKey| {
            k.script == script
                && k.emoji == emoji
                && &*k.cluster == cluster
                && &*k.language == language
                && query_eq(&k.query, query)
        };
        let kept = || self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = kept().fallbacks.get(hash, eq) {
            return known;
        }
        let resolved = resolve();
        let key = FallbackKey {
            query: query.clone(),
            script,
            emoji,
            language: language.into(),
            cluster: cluster.into(),
        };
        kept().fallbacks.insert(CLUSTERS, hash, key, resolved, eq)
    }

    /// The look of `query`: kept, else from the cache, else made of the list and
    /// written there. O(k) expected for a key of k bytes, the first time O(b)
    /// for a look of b bytes in the cache, and else O(as for [`List::look`](super::list::List::look)).
    pub(super) fn look(&self, query: &Query) -> Arc<Look> {
        self.look_with(query, true).0
    }

    /// Like [`FontCollection::look`], skipping immediate `pick.file.rest()`
    /// when `rest_unused` is `false` and returning whether the look was freshly
    /// built so the caller rests unused picks after opening the ones it wants.
    pub(super) fn look_with(&self, query: &Query, rest_unused: bool) -> (Arc<Look>, bool) {
        let mut built_fresh = false;
        let look = self.keep(
            |kept| &mut kept.looks,
            CHAINS,
            query_key(query),
            |key| {
                let (stored, trust_basis) = match (self.basis(), self.store.as_ref()) {
                    (Some(basis), Some(store)) => match store.read(LOOK, key) {
                        Ok(Some(stored)) => match Look::read(stored.body(), basis, &self.files) {
                            Ok(look) => (Some(look), false),
                            Err(_) => (None, false),
                        },
                        Ok(None) => (None, true),
                        Err(_) => (None, false),
                    },
                    _ => (None, false),
                };
                Arc::new(stored.unwrap_or_else(|| {
                    built_fresh = true;
                    let list = self.list_for(trust_basis);
                    let look = list.look(self.config(), &self.files, query, rest_unused);
                    // Without it, the next program makes it again.
                    let _ = self.write(key, &look);
                    look
                }))
            },
        );
        (look, built_fresh && !rest_unused)
    }

    /// The look of `query` (encoded as `key`) for [`FontCollection::match_face`]:
    /// from memory, else from the disk cache, else built and written while
    /// [`WRITTEN`] has not been reached (without keeping unused fallback lists
    /// in memory when only matching was asked). Returns `(look, needs_rest)`.
    /// O(k) expected on hit, else O(b) or O(as for [`List::look`](super::list::List::look)).
    pub(super) fn look_for_match(&self, query: &Query, key: &[u8]) -> Option<(Arc<Look>, bool)> {
        {
            let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(known) = kept.looks.get(key) {
                return Some((known.clone(), false));
            }
        }
        let basis = self.basis()?;
        let mut trust_basis = true;
        if let Some(store) = self.store.as_ref() {
            match store.read(LOOK, key) {
                Ok(Some(stored)) => match Look::read(stored.body(), basis, &self.files) {
                    Ok(look) => return Some((Arc::new(look), false)),
                    Err(_) => trust_basis = false,
                },
                Ok(None) => {}
                Err(_) => trust_basis = false,
            }
        }
        if self.written.load(Ordering::Relaxed) >= WRITTEN {
            return None;
        }
        let list = self.list_for(trust_basis);
        let look = list.look(self.config(), &self.files, query, false);
        let _ = self.write(key, &look);
        Some((Arc::new(look), true))
    }

    /// Writes `look`, of the query of `key`, to the cache, unless [`WRITTEN`]
    /// went there.
    fn write(&self, key: &[u8], look: &Look) -> Option<u64> {
        let body = look.body(self.basis()?)?;
        let store = self.store.as_ref()?;
        let before = self.written.fetch_add(1, Ordering::Relaxed);
        (before < WRITTEN).then(|| store.write(LOOK, key, &body).ok())?
    }

    /// Computes the hash of a `chain` lookup key. O(families + variations).
    #[inline]
    fn chain_hash(query: &Query, variations: &[Setting], kind: &RunKind) -> u64 {
        let mut hash = kind.hash_into(mix, hash_query(query));
        if !variations.is_empty() {
            hash = mix(hash, variations.len() as u64);
            for &(axis, value) in variations {
                let word =
                    u64::from(u32::from_be_bytes(axis.0)) | (u64::from(value.to_bits()) << 32);
                hash = mix(hash, word);
            }
        }
        hash
    }

    /// Tests whether a cached `ChainKey` matches `(query, variations, kind)`. O(families + variations).
    #[inline]
    fn chain_eq(k: &ChainKey, query: &Query, variations: &[Setting], kind: &RunKind) -> bool {
        k.kind == *kind
            && k.variations.len() == variations.len()
            && (variations.is_empty()
                || k.variations
                    .iter()
                    .zip(variations)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits()))
            && query_eq(&k.query, query)
    }

    /// Returns the first face of [`FontCollection::chain`], dropping the `self.kept` lock before
    /// calling `Chain::first()` so lazy font I/O never runs under the lock. O(k) expected on hit,
    /// else as for [`FontCollection::chain`].
    pub(crate) fn chain_first(
        &self,
        query: &Query,
        variations: &[Setting],
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Option<FaceInstance> {
        let kind = self.run_kind(script, language, emoji);
        let hash = Self::chain_hash(query, variations, &kind);
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let hit = kept
            .chains
            .get(hash, |k| Self::chain_eq(k, query, variations, &kind));
        drop(kept);
        let chain = hit.unwrap_or_else(|| self.chain(query, variations, script, language, emoji));
        chain.first().cloned()
    }

    /// The faces a run of `script` in `language` tries in the style of
    /// `query` and `variations`, set over the axis values matching chooses,
    /// for clusters of emoji presentation when `emoji`: those of
    /// [`FontCollection::fallback_chain`]'s steps, the last apart for
    /// emoji, each opened when a cluster comes to it. O(k) expected for a key of
    /// k bytes, and the first time as for [`FontCollection::look`].
    pub(crate) fn chain(
        &self,
        query: &Query,
        variations: &[Setting],
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Arc<Chain> {
        let kind = self.run_kind(script, language, emoji);
        let hash = Self::chain_hash(query, variations, &kind);
        let eq = |k: &ChainKey| Self::chain_eq(k, query, variations, &kind);
        let kept = || self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = kept().chains.get(hash, eq) {
            return known;
        }
        let look = self.look(query);
        let late = |pick: &Pick| pick.late(variations);
        let [mut faces, added, mut defaults] = std::array::from_fn(|step| kind.ranked(&look, step));
        faces.extend(added);
        if !emoji {
            faces.append(&mut defaults);
        }
        let matched = look.list(MATCHED).next();
        let any = || {
            let mut faces = self.list().records().iter();
            let face = faces.find_map(|record| self.face(record))?;
            Some(Late::from(FaceInstance::new(face, variations)))
        };
        let first = matched.or(faces.first().copied()).map(late).or_else(any);
        let lates = |picks: Vec<&Pick>| picks.into_iter().map(late).collect();
        let resolved = Arc::new(Chain::new(first, lates(faces), lates(defaults)));
        let key = ChainKey {
            query: query.clone(),
            variations: variations.into(),
            kind,
        };
        kept().chains.insert(CHAINS, hash, key, resolved, eq)
    }

    /// The face that [`FontCollection::fallback`]'s last step gives
    /// `cluster` of a run of `script` in `language` (a BCP 47 tag, empty when
    /// unknown), shown with emoji presentation when `emoji`, in its NFC form,
    /// else in its NFD form, as layout takes a face that covers either; `None`
    /// when no face covers it. O(k) expected for a key of k bytes, and the
    /// first time as for [`List::covering`](super::list::List::covering).
    pub(crate) fn beyond(
        &self,
        query: &Query,
        variations: &[Setting],
        cluster: &str,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Option<FaceInstance> {
        let kind = self.run_kind(script, language, emoji);
        let key = key_of(query, variations, &kind, cluster);
        self.keep(
            |kept| &mut kept.clusters,
            CLUSTERS,
            key,
            |_| {
                let mut forms = [Form::Nfc, Form::Nfd].into_iter();
                let pick = forms.find_map(|form| {
                    let cluster = normalize::normalize(cluster, form);
                    let undrawn = |_: &_, _| Rendering::default();
                    let list = self.list();
                    list.covering(&self.files, query, &cluster, &kind, undrawn)
                });
                pick?.late(variations).get().cloned()
            },
        )
    }
}

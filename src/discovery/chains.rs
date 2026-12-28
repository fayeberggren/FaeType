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
use super::matching::{Rendering, RunKind};
use super::store::{LOOK, Writer};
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
const CLUSTERS: usize = 4096;

/// The most looks a collection writes to the cache, so that a style that moves,
/// as a weight does in an animation, does not fill it. Past them, matching makes
/// none: a look costs several times what a match does.
pub(super) const WRITTEN: usize = 32;

type Map<T> = HashMap<Vec<u8>, T, Seed>;

/// The entries.
#[derive(Default)]
pub(super) struct Kept {
    looks: Map<Arc<Look>>,
    pub chains: Map<Arc<Chain>>,
    clusters: Map<Option<FaceInstance>>,
}

/// The key of `query`: all of it, each part behind its length, so that keys
/// differ where a part does. O(k) for a key of k bytes.
fn key(query: &Query) -> Writer {
    let mut key = Writer(Vec::with_capacity(256));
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
fn key_of(query: &Query, settings: &[Setting], kind: &RunKind, cluster: &str) -> Vec<u8> {
    let mut key = key(query);
    key.u32(settings.len() as u32);
    for (tag, value) in settings {
        key.0.extend_from_slice(&tag.0);
        key.f32(*value);
    }
    key.bytes(&kind.bytes());
    key.bytes(cluster.as_bytes());
    key.0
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
        key: Vec<u8>,
        resolve: impl FnOnce(&[u8]) -> T,
    ) -> T {
        let kept = || self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = map(&mut kept()).get(&key) {
            return known.clone();
        }
        let resolved = resolve(&key);
        let mut kept = kept();
        let map = map(&mut kept);
        if map.len() >= most {
            map.clear();
        }
        map.entry(key).or_insert(resolved).clone()
    }

    /// The look of `query`: kept, else from the cache, else made of the list and
    /// written there. O(k) expected for a key of k bytes, the first time O(b)
    /// for a look of b bytes in the cache, and else O(as for [`List::look`](super::list::List::look)).
    pub(super) fn look(&self, query: &Query) -> Arc<Look> {
        self.keep(
            |kept| &mut kept.looks,
            CHAINS,
            key(query).0,
            |key| {
                let stored = || {
                    let (basis, store) = (self.basis()?, self.store.as_ref()?);
                    let stored = store.read(LOOK, key).ok()??;
                    Look::read(stored.body(), basis, &self.files).ok()
                };
                Arc::new(stored().unwrap_or_else(|| {
                    let look = self.list().look(self.config(), &self.files, query);
                    // Without it, the next program makes it again.
                    let _ = self.write(key, &look);
                    look
                }))
            },
        )
    }

    /// The look of `query` as [`FontCollection::look`] gives it, unless it would
    /// have to be made and no next start would find it.
    pub(super) fn look_to_keep(&self, query: &Query) -> Option<Arc<Look>> {
        let written = self.written.load(Ordering::Relaxed);
        let mut wanted = written < WRITTEN && self.basis().is_some();
        if !wanted {
            let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            wanted = kept.looks.contains_key(&key(query).0);
        }
        wanted.then(|| self.look(query))
    }

    /// Writes `look`, of the query of `key`, to the cache, unless [`WRITTEN`]
    /// went there.
    fn write(&self, key: &[u8], look: &Look) -> Option<u64> {
        let body = look.body(self.basis()?)?;
        let store = self.store.as_ref()?;
        let before = self.written.fetch_add(1, Ordering::Relaxed);
        (before < WRITTEN).then(|| store.write(LOOK, key, &body).ok())?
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
        let key = key_of(query, variations, &kind, "");
        self.keep(
            |kept| &mut kept.chains,
            CHAINS,
            key,
            |_| {
                let look = self.look(query);
                let late = |pick: &Pick| pick.late(variations);
                let [mut faces, added, mut defaults] =
                    std::array::from_fn(|step| kind.ranked(&look, step));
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
                Arc::new(Chain::new(first, lates(faces), lates(defaults)))
            },
        )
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

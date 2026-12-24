//! The face instances paragraph layout takes from a collection, kept
//! (`docs/design.md`, Discovery, Fallback): the chain of a style for each
//! kind of run, and the face of each cluster no chain covers.
//!
//! What a collection finds for a key never changes: its records and its
//! configuration are fixed, and every face of a chain has loaded, while
//! one that fails to load is never chosen. So an entry holds until the
//! collection goes, as a rescan's collection keeps its own. Threads share
//! the entries under one lock, held to look a key up or to add an entry,
//! never while one is resolved; of two threads that resolve one key, both
//! take the first's entry.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, PoisonError};

use super::matching::{RunKind, Selected, variations};
use super::{FaceId, FontCollection, Query, Slope};
use crate::chain::Chain;
use crate::face::FaceInstance;
use crate::lookup::Seed;
use crate::outline::Setting;
use crate::unicode::normalize::{self, Form};
use crate::unicode::props::Script;

/// The bytes kept at most, by [`Kept::add`]'s count, which takes 30 to 60 KB
/// for each weight of a desktop's `sans-serif`, most of it for the zones and
/// stem heights that grid fitting may measure of each face. An entry that
/// would pass it drops all others, since a layout asks for few keys, and those
/// come back at one resolution each.
pub(super) const LIMIT: usize = 1 << 20;

/// The key of the entry of `query`, `settings`, and `kind`: all it depends
/// on besides the collection, each part behind its length, so that keys
/// differ where a part does. `cluster` is one no chain covers, whose face is
/// the entry's first; `None` for a chain. O(k) for a key of k bytes.
fn key(query: &Query, settings: &[Setting], kind: &RunKind, cluster: Option<&str>) -> Vec<u8> {
    let mut key = Vec::with_capacity(256);
    let mut part = |bytes: &[u8]| {
        key.extend_from_slice(&bytes.len().to_ne_bytes());
        key.extend_from_slice(bytes);
    };
    let (slope, angle) = match query.slope {
        Slope::Normal => (0, 0.0),
        Slope::Italic => (1, 0.0),
        Slope::Oblique(angle) => (2, angle),
    };
    let sized = query.size.is_some();
    part(&[slope, sized.into(), cluster.is_some().into()]);
    for number in [query.weight, query.width, angle, query.size.unwrap_or(0.0)] {
        part(&number.to_ne_bytes());
    }
    part(&kind.bytes());
    part(cluster.unwrap_or("").as_bytes());
    part(&settings.len().to_ne_bytes());
    for (tag, value) in settings {
        part(&tag.0);
        part(&value.to_ne_bytes());
    }
    for family in &query.families {
        part(family.as_bytes());
    }
    key
}

/// The entries, each with its faces, and every instance they hold, so that
/// entries with one face at the same axis values share its instance, and
/// what grid fitting measures of it once.
#[derive(Default)]
pub(super) struct Kept {
    chains: HashMap<Vec<u8>, Arc<Chain>, Seed>,
    instances: HashSet<FaceInstance, Seed>,
    bytes: usize,
}

impl Kept {
    /// The entry of `key`, `chain` if it has none, whose instances the kept
    /// ones equal to them replace. Counts the entry's table bucket twice,
    /// for the free ones, its key and lists, and the most each instance not
    /// kept before comes to hold ([`FaceInstance::most_bytes`]). O(k +
    /// faces) expected for a key of k bytes, or O(n) for n entries when it
    /// drops them.
    fn add(&mut self, key: Vec<u8>, mut chain: Chain) -> Arc<Chain> {
        if let Some(chain) = self.chains.get(&key) {
            return chain.clone();
        }
        let lists = 2 * chain.faces.len() + chain.emoji.len();
        let own = 2 * size_of::<(Vec<u8>, Arc<Chain>)>()
            + key.capacity()
            + size_of::<Chain>()
            + lists * size_of::<FaceInstance>();
        let mut beside = |kept: &HashSet<FaceInstance, Seed>| {
            let made = chain.instances().filter(|face| !kept.contains(*face));
            own + made.map(|face| face.most_bytes()).sum::<usize>()
        };
        if beside(&HashSet::default()) > LIMIT {
            return Arc::new(chain);
        }
        if self.bytes + beside(&self.instances) > LIMIT {
            *self = Kept::default();
        }
        for face in chain.instances() {
            match self.instances.get(face) {
                Some(kept) => *face = kept.clone(),
                None => {
                    self.bytes += face.most_bytes();
                    self.instances.insert(face.clone());
                }
            }
        }
        let chain = Arc::new(chain);
        self.bytes += own;
        self.chains.insert(key, chain.clone());
        chain
    }

    /// The entries and their bytes.
    #[cfg(test)]
    pub fn size(&self) -> (usize, usize) {
        (self.chains.len(), self.bytes)
    }
}

impl FontCollection {
    /// The faces a run of `script` in `language` tries in the style of
    /// `query` and `variations`, set over the axis values matching chooses,
    /// for clusters of emoji presentation when `emoji`: those of
    /// [`FontCollection::fallback_chain`]'s steps, the last apart for
    /// emoji. O(k) expected for a key of k bytes, and the first time as for
    /// [`FontCollection::fallback_chain`].
    pub(crate) fn chain(
        &self,
        query: &Query,
        variations: &[Setting],
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Arc<Chain> {
        let kind = self.run_kind(script, language, emoji);
        self.kept(key(query, variations, &kind, None), || {
            let (pattern, steps) = self.loaded_steps(query, &kind);
            let mut families = pattern.family.iter();
            let first = families.find_map(|family| self.select_in(family, query));
            let instance = |selected| self.instance(selected, variations);
            let [mut faces, added, mut defaults] =
                steps.map(|step| step.into_iter().filter_map(instance).collect::<Vec<_>>());
            faces.extend(added);
            if !emoji {
                faces.append(&mut defaults);
            }
            let any = || {
                let mut ids = (0..self.records().len() as u32).map(FaceId);
                let face = ids.find_map(|id| self.face(id))?;
                Some(FaceInstance::new(face, variations))
            };
            let first = first
                .and_then(instance)
                .or_else(|| faces.first().cloned())
                .or_else(any);
            Chain::new(first, faces, defaults)
        })
    }

    /// The face that [`FontCollection::fallback`]'s last step gives
    /// `cluster` of a run of `script`, in its NFC form, else in its NFD
    /// form, as layout takes a face that covers either; `None` when no face
    /// covers it. O(k) expected for a key of k bytes, and the first time as
    /// for [`FontCollection::covering`].
    pub(crate) fn beyond(
        &self,
        query: &Query,
        variations: &[Setting],
        cluster: &str,
        script: Script,
    ) -> Option<FaceInstance> {
        let kind = RunKind::ranked(script);
        let key = key(query, variations, &kind, Some(cluster));
        let chain = self.kept(key, || {
            let mut forms = [Form::Nfc, Form::Nfd].into_iter();
            let selected = forms.find_map(|form| {
                let cluster = normalize::normalize(cluster, form);
                self.covering(query, &cluster, &kind)
            });
            let first = selected.and_then(|selected| self.instance(selected, variations));
            Chain::new(first, Vec::new(), Vec::new())
        });
        chain.first.clone()
    }

    /// The entry of `key`, from `resolve` when there is none. O(k) expected
    /// for a key of k bytes, plus `resolve` and [`Kept::add`].
    fn kept(&self, key: Vec<u8>, resolve: impl FnOnce() -> Chain) -> Arc<Chain> {
        let kept = || self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(chain) = kept().chains.get(&key) {
            return chain.clone();
        }
        let chain = resolve();
        kept().add(key, chain)
    }

    /// The instance of `selected` at the axis values matching chose, then
    /// at `settings`; `None` when its face does not load. O(as for
    /// [`FaceInstance::new`]).
    fn instance(&self, selected: Selected, settings: &[Setting]) -> Option<FaceInstance> {
        let (id, weight, width, slope) = selected;
        let mut chosen = variations(&self.records()[id.0 as usize], weight, width, slope);
        chosen.extend(settings);
        Some(FaceInstance::new(self.face(id)?, &chosen))
    }
}

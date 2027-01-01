//! The list of every face (`docs/design.md`, Discovery): what a look at the
//! configuration and the font directories finds, or the cache holds of the last
//! one, with the indexes that matching and fallback search it by.

use std::borrow::Cow;
use std::collections::HashSet;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use super::basis::{self, Basis, Stamp};
use super::config::{self, Config};
use super::files;
use super::matching::{Families, Pages};
use super::record::FaceRecord;
use super::scan::{self, FileEntry, Index};
use super::store::{BASIS, FACES, Reader, Store};
use super::watch::Watches;
use super::{CacheState, Options, ScanReport, cache};

/// Complete, readable, non-relative configuration stamps carried on [`List`]
/// so `rescan()` can skip reading and decoding `.config` when nothing moved.
#[derive(Clone)]
pub(super) struct ConfigStamps {
    pub stamps: Arc<[(PathBuf, Stamp)]>,
    pub sum: u64,
}

/// The faces of an index that `<selectfont>` keeps.
pub(super) struct List {
    pub index: Index,
    /// The checksum of the index's file, `None` where there is none.
    pub sum: Option<u64>,
    /// The checksum of the basis file that tells whether it still holds.
    pub basis: Option<u64>,
    /// The checksum of the cached configuration file tied to `basis`, or 0.
    pub basis_config: u64,
    /// Stamps from the last clean configuration load, when available.
    pub config_stamps: Option<ConfigStamps>,
    /// The index's faces that are kept, when any is rejected; else all are.
    selected: Option<Vec<FaceRecord>>,
    config: OnceLock<Arc<Config>>,
    families: OnceLock<Families>,
    /// Sorted, deduplicated display family names, computed on first call.
    family_names: OnceLock<Vec<String>>,
    /// The faces that cover each page of code points.
    pages: OnceLock<Pages>,
}

impl List {
    /// The list of `index` without its faces `rejected`, in ascending order.
    /// O(f) for f faces.
    fn new(index: Index, rejected: &[u32]) -> List {
        let mut rejected = rejected.iter().peekable();
        let selected = rejected.peek().is_some().then(|| {
            let faces = (0..).zip(&index.faces);
            let kept = faces.filter(|(at, _)| rejected.next_if_eq(&at).is_none());
            kept.map(|(_, face)| face.clone()).collect()
        });
        List {
            index,
            sum: None,
            basis: None,
            basis_config: 0,
            config_stamps: None,
            selected,
            config: OnceLock::new(),
            families: OnceLock::new(),
            family_names: OnceLock::new(),
            pages: OnceLock::new(),
        }
    }

    /// The list that `store` keeps for `basis`. O(b) for the b bytes of its index.
    pub fn read(store: &Store, basis: &Basis) -> Option<List> {
        let stored = store.read(FACES, b"").ok()??;
        let own = stored.sum == basis.index;
        let (index, sum) = own.then(|| cache::decode_stored(stored).ok())??;
        Some(List {
            sum: Some(sum),
            basis: Some(basis.sum()),
            basis_config: basis.config,
            ..List::new(index, &basis.rejected)
        })
    }

    /// Whether no file of its index changed, of which some a basis has no stamp
    /// of. O(l) for the l bytes of their paths, and a stat of each.
    pub fn holds(&self) -> bool {
        self.holds_with(None)
    }

    /// Like [`List::holds`], skipping `stat` calls for files whose exact
    /// `(path, size, mtime, ctime)` stamp was already verified by `basis` on a
    /// clean look miss. Walks `basis.body()` in lockstep with `index.files`
    /// (zero allocations, zero hashing), falling back to `files::holds` for
    /// any file not matched near the cursor. O(b + f) for b basis bytes and f
    /// files, plus a stat for each unverified file.
    pub fn holds_with(&self, basis: Option<&Basis>) -> bool {
        if self.index.files.is_empty() {
            return true;
        }
        let mut cursor = basis.and_then(|basis| BasisCursor::new(basis.body()));
        self.index.files.iter().all(|file| {
            if let Some(ref mut c) = cursor
                && c.matches(file)
            {
                return true;
            }
            files::holds(file.path(), file.size, file.mtime)
        })
    }

    /// Every face kept, in collection order.
    #[inline]
    pub fn records(&self) -> &[FaceRecord] {
        self.selected.as_deref().unwrap_or(&self.index.faces)
    }

    /// The configuration; for a list from the cache, read from the cached
    /// configuration tied to its basis when present, else parsed on first use.
    /// O(b) for cached config bytes, else O(as for [`Config::load`]) once.
    pub fn config(&self, options: &Options, store: Option<&Store>) -> &Arc<Config> {
        self.config.get_or_init(|| {
            if let Some(cached) =
                store.and_then(|store| Config::read_held(store, self.basis_config))
            {
                return cached;
            }
            let load = |root: &PathBuf| Arc::new(Config::load(root, &options.environment));
            options.config.as_ref().map(load).unwrap_or_default()
        })
    }

    /// The faces by family name. O(as for [`Families::new`]) once.
    pub fn families(&self) -> &Families {
        self.families.get_or_init(|| Families::new(self.records()))
    }

    /// Sorted, deduplicated display family names of every kept face,
    /// preferring the typographic family (name ID 16) over the legacy family
    /// (name ID 1). Computed once on first call, allocating nothing when never
    /// called. O(f log f) for f faces and their name bytes once; O(1)
    /// thereafter.
    pub fn family_names(&self) -> &[String] {
        self.family_names.get_or_init(|| {
            let mut names: Vec<&str> = self
                .records()
                .iter()
                .filter_map(|face| face.typographic_family().or_else(|| face.family()))
                .collect();
            names.sort_unstable();
            names.dedup();
            names.into_iter().map(str::to_owned).collect()
        })
    }

    /// The faces by the pages they cover. O(as for [`Pages::new`]) once.
    pub fn pages(&self) -> &Pages {
        self.pages.get_or_init(|| Pages::new(self.records()))
    }
}

/// What is known when a look starts.
pub(super) struct Before<'a> {
    pub index: Cow<'a, Index>,
    /// The checksum of the index's file.
    pub sum: Option<u64>,
    pub state: CacheState,
    /// The collection to scan again, by what tells whether it stands.
    pub rests: Rests<'a>,
}

/// Zero-allocation lockstep cursor over verified `(path, stamp)` entries in
/// [`Basis::body`]. Avoids hashing and heap allocation on `discovery-new`.
struct BasisCursor<'a> {
    data: &'a [u8],
    pos: usize,
    in_files: bool,
    prefix_misses: u8,
}

impl<'a> BasisCursor<'a> {
    /// Positions the cursor after the basis header and rejected-face list.
    /// O(1).
    fn new(body: &'a [u8]) -> Option<BasisCursor<'a>> {
        let mut reader = Reader::new(body);
        let _index = reader.u64().ok()?;
        let _config = reader.u64().ok()?;
        let count = reader.count(4, scan::MAX_INDEX_FACES).ok()?;
        let _ = reader.take(count * 4).ok()?;
        Some(BasisCursor {
            data: body,
            pos: body.len() - reader.left(),
            in_files: false,
            prefix_misses: 0,
        })
    }

    /// Reads the next `(path_bytes, stamp)` at `at`, advancing `at`. O(1).
    #[inline]
    fn next_at(&self, at: &mut usize) -> Option<(&'a [u8], Stamp)> {
        let bytes = self.data.get(*at..)?;
        if bytes.len() < 4 {
            return None;
        }
        let len = u32::from_le_bytes(bytes[..4].try_into().ok()?) as usize;
        let end = 4usize.checked_add(len)?.checked_add(24)?;
        let entry = bytes.get(..end)?;
        let path = &entry[4..4 + len];
        let s = &entry[4 + len..end];
        let stamp = [
            i64::from_le_bytes(s[0..8].try_into().ok()?),
            i64::from_le_bytes(s[8..16].try_into().ok()?),
            i64::from_le_bytes(s[16..24].try_into().ok()?),
        ];
        *at += end;
        Some((path, stamp))
    }

    /// Checks whether `file`'s exact stamp is verified near `self.pos`.
    /// Skips the config/root/dir prefix on the first match, peeks at most 8
    /// entries ahead thereafter, and gives up on the prefix after 4 misses so
    /// all-managed `/usr/share` collections stay linear. O(1) amortised.
    fn matches(&mut self, file: &FileEntry) -> bool {
        if !self.in_files && self.prefix_misses >= 4 {
            return false;
        }
        let target = file.path().as_os_str().as_bytes();
        let mut probe = self.pos;
        let limit = if self.in_files { 8 } else { usize::MAX };
        for _ in 0..limit {
            let Some((path, stamp)) = self.next_at(&mut probe) else {
                break;
            };
            if path == target {
                self.pos = probe;
                self.in_files = true;
                return stamp[0] >= 0
                    && stamp[0] as u64 == file.size
                    && stamp[1] == file.mtime
                    && (scan::is_constant(file.ctime) || stamp[2] == file.ctime);
            }
        }
        if !self.in_files {
            self.prefix_misses += 1;
        }
        false
    }
}

/// What a collection rests on.
pub(super) enum Rests<'a> {
    /// There is none, or it does not stand.
    Nothing,
    Config {
        config: &'a Arc<Config>,
        stamps: Option<&'a ConfigStamps>,
        has_basis: bool,
    },
    Basis(&'a Basis),
}

impl Before<'_> {
    /// What the cache tells. O(b) for the b bytes of its index.
    pub fn cached(store: Option<&Store>) -> Before<'static> {
        let read = |store: &Store| {
            let stored = store.read(FACES, b"")?;
            stored.map(cache::decode_stored).transpose()
        };
        let (index, state) = match store.map(read) {
            None => (None, CacheState::Disabled),
            Some(Ok(None)) => (None, CacheState::Missing),
            Some(Err(corrupt)) => (None, CacheState::Discarded(corrupt)),
            Some(Ok(index)) => (index, CacheState::Loaded),
        };
        let (index, sum) = index.unzip();
        Before {
            index: Cow::Owned(index.unwrap_or_default()),
            sum,
            state,
            rests: Rests::Nothing,
        }
    }
}

/// The font directories of `options` and its configuration, in walk order.
/// O(d) expected for d directories.
pub(super) fn roots(options: &Options, config: &Config) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = options
        .environment
        .font_directories()
        .iter()
        .chain(&config.directories)
        .map(|dir| config::absolute(dir))
        .collect();
    // `absolute` gives a path one form, so equal paths' bytes are equal, which
    // hash faster than components.
    let mut seen = HashSet::with_capacity(roots.len());
    roots.retain(|root| seen.insert(root.as_os_str().to_owned()));
    roots
}

/// Looks at the configuration and the font directories, only where `watches`
/// tell of a change if they can, and writes to `store` what it found. `None`
/// where the collection that `before` tells of stands. O(as for
/// [`scan::walk`] and [`Config::load`]), plus O(b) for the b bytes written.
pub(super) fn look(
    options: &Options,
    store: Option<&Store>,
    before: Before,
    mut watches: Option<&mut Watches>,
) -> Option<(List, ScanReport)> {
    let began = SystemTime::now().duration_since(UNIX_EPOCH);
    let began = began.map_or(0, |now| i64::try_from(now.as_nanos()).unwrap_or(i64::MAX));
    let trusted = began - scan::RACY;
    if let Some(watches) = &mut watches {
        watches.begin();
    }
    let told = watches.as_ref().is_some_and(|watches| !watches.everything);
    let (config, config_stamps, config_sum, config_stamps_complete) =
        match (&before.rests, &options.config) {
            (Rests::Config { config, .. }, _) if told => (Arc::clone(config), None, 0, false),
            (_, None) => (Arc::default(), None, 0, true),
            (
                Rests::Config {
                    config,
                    stamps: Some(saved),
                    ..
                },
                Some(root),
            ) if watches.is_none()
                && config::stamps_hold(&config::absolute(root), &saved.stamps, trusted) =>
            {
                (Arc::clone(config), Some((*saved).clone()), saved.sum, true)
            }
            (_, Some(root)) => {
                let loaded = Config::load_cached(
                    root,
                    &options.environment,
                    store,
                    trusted,
                    watches.as_deref_mut(),
                );
                let stamps = (loaded.stamps_complete
                    && loaded.config.diagnostics.unreadable == 0
                    && !loaded.config.relative
                    && !loaded.stamps.is_empty())
                .then(|| ConfigStamps {
                    stamps: Arc::from(loaded.stamps),
                    sum: loaded.sum.unwrap_or(0),
                });
                (
                    loaded.config,
                    stamps,
                    loaded.sum.unwrap_or(0),
                    loaded.stamps_complete,
                )
            }
        };
    let roots = roots(options, &config);
    let accept = |path: &Path| config.select.accepts_path(path);
    let filters = config.select.filters_paths();
    let accept = filters.then_some(&accept as &dyn Fn(&Path) -> bool);
    let (index, walk) = scan::walk(&roots, &before.index, accept, watches.as_deref_mut());
    let configured = config.diagnostics.unreadable == 0;
    if let Some(watches) = watches {
        watches.end(walk.unreadable == 0 && configured);
    }
    let whole =
        !told && walk.retried == 0 && configured && !config.relative && config_stamps_complete;

    let mut sum = before.sum.filter(|_| index.is_none());
    let changed = index.is_some();
    // Skip `basis::body`, `.basis` write, and `store.clean()` when neither
    // fonts nor config changed (same `Arc`) and no new basis is needed.
    if !changed
        && let Rests::Config {
            config: own,
            has_basis,
            ..
        } = before.rests
        && Arc::ptr_eq(own, &config)
        && (has_basis || !whole || store.is_none())
    {
        return None;
    }
    let index = index.map_or(before.index, Cow::Owned);
    let faces = (0..).zip(&index.faces);
    let rejected = faces.filter(|(_, face)| !config.select.accepts_face(face));
    let rejected: Vec<u32> = rejected.map(|(at, _)| at).collect();
    let mut report = ScanReport {
        walk,
        cache: before.state,
        cache_written: false,
        cache_error: None,
        rejected_faces: rejected.len(),
    };
    let empty_stamps: &[(PathBuf, Stamp)] = &[];
    let stamps_slice = config_stamps
        .as_ref()
        .map_or(empty_stamps, |saved| &saved.stamps);
    let basis = |sum| {
        whole.then(|| {
            basis::body(
                &index,
                sum,
                config_sum,
                &rejected,
                &roots,
                stamps_slice,
                trusted,
            )
        })?
    };
    let mut new = sum.and_then(basis);
    let stands = !changed
        && match before.rests {
            Rests::Nothing => false,
            Rests::Config { config: own, .. } => Arc::ptr_eq(own, &config) || *own == config,
            Rests::Basis(own) => new.as_deref() == Some(own.body()),
        };
    let mut written = None;
    if let Some(store) = store {
        if sum.is_none() && !stands {
            let file = store.write_stream(FACES, b"", |out| cache::encode_stream(&index, out));
            report.cache_written = file.is_ok();
            report.cache_error = file.as_ref().err().map(ToString::to_string);
            sum = file.ok();
            new = sum.and_then(basis);
        }
        let kept = stands && matches!(before.rests, Rests::Basis(_));
        if let Some(body) = new.filter(|_| !kept) {
            written = store.write(BASIS, b"", &body).ok();
            store.clean();
        }
    }
    if stands {
        return None;
    }
    let list = List {
        sum,
        basis: written,
        basis_config: if written.is_some() { config_sum } else { 0 },
        config_stamps,
        config: OnceLock::from(config),
        ..List::new(index.into_owned(), &rejected)
    };
    Some((list, report))
}

//! The list of every face (`docs/design.md`, Discovery): what a look at the
//! configuration and the font directories finds, or the cache holds of the last
//! one, with the indexes that matching and fallback search it by.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use super::basis::{self, Basis};
use super::config::{self, Config};
use super::files;
use super::matching::{Families, Pages};
use super::record::FaceRecord;
use super::scan::{self, Index};
use super::store::{BASIS, FACES, Store};
use super::watch::Watches;
use super::{CacheState, Options, ScanReport, cache};

/// The faces of an index that `<selectfont>` keeps.
pub(super) struct List {
    pub index: Index,
    /// The checksum of the index's file, `None` where there is none.
    pub sum: Option<u64>,
    /// The checksum of the basis file that tells whether it still holds.
    pub basis: Option<u64>,
    /// The checksum of the cached configuration file tied to `basis`, or 0.
    pub basis_config: u64,
    /// The index's faces that are kept, when any is rejected; else all are.
    selected: Option<Vec<FaceRecord>>,
    config: OnceLock<Arc<Config>>,
    families: OnceLock<Families>,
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
            selected,
            config: OnceLock::new(),
            families: OnceLock::new(),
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
        let mut files = self.index.files.iter();
        files.all(|file| files::holds(file.path(), file.size, file.mtime))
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

/// What a collection rests on.
pub(super) enum Rests<'a> {
    /// There is none, or it does not stand.
    Nothing,
    Config(&'a Arc<Config>),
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
            (Rests::Config(config), _) if told => (Arc::clone(config), Vec::new(), 0, false),
            (_, None) => (Arc::default(), Vec::new(), 0, true),
            (_, Some(root)) => {
                let loaded = Config::load_cached(
                    root,
                    &options.environment,
                    store,
                    trusted,
                    watches.as_deref_mut(),
                );
                (
                    loaded.config,
                    loaded.stamps,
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
    let basis = |sum| {
        whole.then(|| {
            basis::body(
                &index,
                sum,
                config_sum,
                &rejected,
                &roots,
                &config_stamps,
                trusted,
            )
        })?
    };
    let mut new = sum.and_then(basis);
    let stands = !changed
        && match before.rests {
            Rests::Nothing => false,
            Rests::Config(own) => Arc::ptr_eq(own, &config) || *own == config,
            Rests::Basis(own) => new.as_deref() == Some(own.body()),
        };
    let mut written = None;
    if let Some(store) = store {
        if sum.is_none() && !stands {
            let file = store.write_with(FACES, b"", |out| cache::encode_into(&index, out));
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
        config: OnceLock::from(config),
        ..List::new(index.into_owned(), &rejected)
    };
    Some((list, report))
}

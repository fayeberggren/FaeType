//! Font discovery on Linux (`docs/design.md`, Discovery): the font
//! directories, the Fontconfig configuration subset, face records and
//! the cache of what was found, matching, fallback, and directory watching.
//!
//! [`FontCollection::scan`] starts from the cache where everything that the last
//! look rested on is as it was (`basis`): then a query asked before is answered
//! by its look (`look`), and the list of every face is read when a new query or
//! a cluster that no face of a look covers needs it (`list`). Else it reads the
//! configuration ([`Config`]), walks the font directories, reading only new or
//! changed files, and writes what it found. It blocks: the caller runs it on the
//! thread it chooses, and [`FontCollection::rescan`] looks at everything again.
//! A [`Watcher`] reports when a font directory or the configuration changes, and
//! rescans only where it did. Faces load on first use (`files`): those in the
//! font directories under `/usr/share` mapped read-only (`crate::map`), unless
//! [`Options::map_installed`] says no, and every other one read whole into
//! memory, so a file truncated in place cannot fault the process. The faces of
//! one file share its bytes.
//!
//! The directories, in order: `$XDG_DATA_HOME/fonts`, `~/.fonts`, each
//! `$XDG_DATA_DIRS` entry's `fonts`, then every Fontconfig `<dir>`; a
//! directory reached twice is walked once.

mod basis;
mod cache;
mod chains;
mod config;
mod files;
mod list;
mod look;
mod matching;
mod record;
mod rules;
mod scan;
mod store;
#[cfg(test)]
mod tests;
pub(crate) mod watch;

use std::borrow::Cow;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use basis::Basis;
use chains::Kept;
pub use config::{Config, Diagnostics, MAX_DEPTH};
use files::Files;
use list::{Before, List, Rests};
#[cfg(test)]
use matching::Name;
pub use matching::{Chosen, HintStyle, Match, Query, Rendering, Slope};
pub use record::{
    Axes, ColorFormats, Coverage, FaceRecord, Interval, MAX_FACES, MAX_FILE, NamedStyle,
};
pub use scan::WalkStats;
pub use store::Corrupt;
use store::Store;
pub use watch::Watcher;
use watch::Watches;

use crate::face::Face;

/// Monotonic identifier source for [`FontCollection::id`]. Never reuses IDs.
static NEXT_COLLECTION_ID: AtomicU64 = AtomicU64::new(1);

/// The directory whose fonts are mapped.
const PACKAGE_MANAGED: &str = "/usr/share/";

/// Whether `path`, its links followed, lies under `/usr/share/`.
/// O(path length) plus the kernel's work.
pub(super) fn in_package_managed(path: &Path) -> bool {
    fs::canonicalize(path).is_ok_and(|real| real.starts_with(PACKAGE_MANAGED))
}

/// Like [`in_package_managed`], honoring the test-only managed prefix hook
/// during `scan::walk` so unit tests can exercise directory-only rescanning
/// without touching `/usr/share/` or memory-mapping safety in `files.rs`.
#[inline]
pub(super) fn in_managed_for_walk(path: &Path) -> bool {
    #[cfg(test)]
    if let Some(managed) = scan::tests::MANAGED_PREFIX.with_borrow(|p| {
        p.as_ref()
            .map(|prefix| fs::canonicalize(path).is_ok_and(|real| real.starts_with(prefix)))
    }) {
        return managed;
    }
    in_package_managed(path)
}

/// Whether the font at `path` may be mapped rather than read: it lies, its
/// links followed, in a package-managed directory, on a target that maps
/// files. O(path length) plus the kernel's work.
pub(super) fn package_managed(path: &Path) -> bool {
    cfg!(target_pointer_width = "64") && in_package_managed(path)
}

/// A face of a [`List`]: its place in [`List::records`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FaceId(pub u32);

/// The XDG base directories and locale discovery reads, each `None` or
/// empty when unset and without a default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Environment {
    pub home: Option<PathBuf>,
    pub data_home: Option<PathBuf>,
    pub data_dirs: Vec<PathBuf>,
    pub config_home: Option<PathBuf>,
    pub cache_home: Option<PathBuf>,
    /// The locale's language as a BCP 47 tag, as Fontconfig takes it from
    /// `FC_LANG` (its first language), `LC_ALL`, `LC_CTYPE`, or `LANG`;
    /// empty for C or POSIX.
    pub locale: String,
}

impl Environment {
    /// The process's environment. O(variable lengths).
    pub fn from_process() -> Environment {
        Environment::from_variables(|name| std::env::var_os(name))
    }

    /// The environment of the variables `get` returns, with the XDG Base
    /// Directory defaults: `$HOME/.local/share`, `/usr/local/share` and
    /// `/usr/share`, `$HOME/.config`, and `$HOME/.cache`. A relative path
    /// is ignored, as the specification requires. O(variable lengths).
    pub fn from_variables(get: impl Fn(&str) -> Option<OsString>) -> Environment {
        let absolute = |value: OsString| {
            let path = PathBuf::from(value);
            path.is_absolute().then_some(path)
        };
        let home = get("HOME").and_then(absolute);
        let under_home = |variable: &str, default: &str| {
            get(variable)
                .filter(|value| !value.is_empty())
                .and_then(absolute)
                .or_else(|| home.as_ref().map(|home| home.join(default)))
        };
        let data_dirs = match get("XDG_DATA_DIRS").filter(|value| !value.is_empty()) {
            Some(dirs) => std::env::split_paths(&dirs)
                .filter(|path| path.is_absolute())
                .collect(),
            None => vec![
                PathBuf::from("/usr/local/share"),
                PathBuf::from("/usr/share"),
            ],
        };
        let locale = ["FC_LANG", "LC_ALL", "LC_CTYPE", "LANG"]
            .iter()
            .filter_map(|name| get(name))
            .find(|value| !value.is_empty())
            .map(|value| {
                // `FC_LANG` may list several languages, `:`-separated.
                let value = value.to_string_lossy();
                let first = value.split(':').next().unwrap_or("");
                let language = first.split(['.', '@']).next().unwrap_or("");
                match language {
                    "C" | "POSIX" => String::new(),
                    language => language.replace('_', "-"),
                }
            })
            .unwrap_or_default();
        Environment {
            data_home: under_home("XDG_DATA_HOME", ".local/share"),
            config_home: under_home("XDG_CONFIG_HOME", ".config"),
            cache_home: under_home("XDG_CACHE_HOME", ".cache"),
            home,
            data_dirs,
            locale,
        }
    }

    /// The font directories outside the configuration:
    /// `$XDG_DATA_HOME/fonts`, `~/.fonts`, and each `$XDG_DATA_DIRS`
    /// entry's `fonts`. O(entries).
    pub fn font_directories(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        out.extend(self.data_home.as_ref().map(|dir| dir.join("fonts")));
        out.extend(self.home.as_ref().map(|home| home.join(".fonts")));
        out.extend(self.data_dirs.iter().map(|dir| dir.join("fonts")));
        out
    }
}

/// Where a scan reads its configuration and keeps its cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub environment: Environment,
    /// The Fontconfig root file; `None` reads no configuration.
    pub config: Option<PathBuf>,
    /// The cache's directory, which programs may share; `None` keeps no cache.
    /// Its files' names start with `faetype-`, and those that nothing wrote for a
    /// month are removed.
    pub cache: Option<PathBuf>,
    /// The caller's interface language as a BCP 47 tag, empty for none:
    /// the row a Han run without a language of its own takes, before the
    /// locale's.
    pub language: String,
    /// Whether installed fonts, those under `/usr/share`, are mapped rather
    /// than read into memory. Every other font is read, and so are these where
    /// pointers are not 64 bits wide. [`Options::new`] sets it.
    ///
    /// - **Mapped**, a font takes only the pages that are used, and shares them
    ///   with every process that maps it. But whoever writes over the file in
    ///   place, as `cp` onto an installed font does, changes the bytes under its
    ///   faces, for which Rust promises nothing. If the file gets shorter, the
    ///   next read of a page past its end kills this process with `SIGBUS`.
    ///   Package managers put a new file in place of the old one, which harms
    ///   nobody.
    /// - **Read**, a loaded face stays as it is whatever happens to its file. But
    ///   each process holds every file whole that its text uses: 0,6 MiB for a
    ///   Latin text in Noto Sans, and 30 MiB more once Chinese and an emoji come
    ///   to it.
    ///
    /// Clear it where the end of the process costs more than that memory: a
    /// compositor takes the whole session with it. The strikes of a [shared
    /// cache](crate::shared) are mapped either way.
    pub map_installed: bool,
}

impl Options {
    /// The process's environment, `/etc/fonts/fonts.conf`, and the cache that
    /// all programs of the user share, `$XDG_CACHE_HOME/faetype/`.
    pub fn new() -> Options {
        let environment = Environment::from_process();
        let cache = environment.cache_home.as_ref();
        Options {
            config: Some(PathBuf::from("/etc/fonts/fonts.conf")),
            cache: cache.map(|dir| dir.join("faetype")),
            environment,
            language: String::new(),
            map_installed: true,
        }
    }

    /// For a program that must not be misled by what another program of its user
    /// writes, as one that asks for a password: only what the superuser made is
    /// read, the fonts of `/usr/local/share` and `/usr/share`,
    /// `/etc/fonts/fonts.conf` without what it includes from the home directory,
    /// and the cache in `/var/cache/faetype/`. A program of the superuser that
    /// scans with these options, as after a package brought a font, writes that
    /// cache; without one, each start looks at everything.
    pub fn system() -> Options {
        let share = ["/usr/local/share", "/usr/share"];
        Options {
            environment: Environment {
                data_dirs: share.map(PathBuf::from).to_vec(),
                locale: Environment::from_process().locale,
                ..Environment::default()
            },
            config: Some(PathBuf::from("/etc/fonts/fonts.conf")),
            cache: Some(PathBuf::from("/var/cache/faetype")),
            language: String::new(),
            map_installed: true,
        }
    }
}

impl Default for Options {
    fn default() -> Options {
        Options::new()
    }
}

/// What a start or a scan found of the cached index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheState {
    /// No cache directory was given.
    Disabled,
    /// All that the last look rested on held, so nothing was looked at.
    Held,
    /// The scan started from the collection it rescans.
    Previous,
    Missing,
    Loaded,
    /// The file failed a check and was discarded.
    Discarded(Corrupt),
}

/// What a scan did; nothing where the cache held.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanReport {
    pub walk: WalkStats,
    pub cache: CacheState,
    /// Whether the index was written to the cache, and why writing there failed.
    pub cache_written: bool,
    pub cache_error: Option<String>,
    /// Faces `<selectfont>` patterns reject.
    pub rejected_faces: usize,
}

/// What a look at everything gives that starts from the cached index. O(as for
/// [`list::look`]), plus O(b) for the index's b bytes.
fn scanned(
    options: &Options,
    store: Option<&Store>,
    watches: Option<&mut Watches>,
) -> (List, ScanReport) {
    list::look(options, store, Before::cached(store), watches)
        .expect("there is no collection that could stand")
}

/// The faces discovery found, and those loaded so far; `Send + Sync`, so a scan
/// on any thread can hand it to others.
pub struct FontCollection {
    /// Monotonic identifier unique to this collection instance.
    id: u64,
    options: Options,
    store: Option<Store>,
    /// What the cache rests on, where the collection came from there.
    basis: Option<Basis>,
    /// The list of every face, made when it is first needed.
    list: OnceLock<List>,
    files: Files,
    /// What was asked for.
    kept: Mutex<Kept>,
    /// How many looks went to the cache.
    written: AtomicUsize,
    report: ScanReport,
}

impl std::fmt::Debug for FontCollection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontCollection")
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}

impl FontCollection {
    /// The fonts of `options`. Where the cache holds, it takes a stat of each
    /// path that its basis has, and no more. Else it blocks for the walk: O(d +
    /// f) stats for d directories and f files, plus reading new or changed files
    /// and the cache.
    pub fn scan(options: Options) -> FontCollection {
        FontCollection::scan_with(options, None)
    }

    /// [`FontCollection::scan`], watching what it finds with `watches`, unless
    /// the cache holds.
    fn scan_with(options: Options, watches: Option<&mut Watches>) -> FontCollection {
        let store = Store::new(&options);
        let basis = store.as_ref().and_then(Basis::read);
        let (list, report) = match &basis {
            Some(basis) => {
                let report = ScanReport {
                    walk: WalkStats::default(),
                    cache: CacheState::Held,
                    cache_written: false,
                    cache_error: None,
                    rejected_faces: basis.rejected.len(),
                };
                (OnceLock::new(), report)
            }
            None => {
                let (list, report) = scanned(&options, store.as_ref(), watches);
                (OnceLock::from(list), report)
            }
        };
        FontCollection {
            id: NEXT_COLLECTION_ID.fetch_add(1, Ordering::Relaxed),
            store,
            basis,
            list,
            files: Files::new(options.map_installed),
            kept: Mutex::default(),
            written: AtomicUsize::new(0),
            report,
            options,
        }
    }

    /// Looks at everything again, reading only files added or changed since and
    /// keeping the faces already loaded from unchanged files; `None` when nothing
    /// changed. A directory or file modified within two seconds before a scan,
    /// or after it, is checked again on the next rescan because coarse
    /// timestamps can hide a write in the same moment, so a rescan can return a
    /// new collection even when nothing changed since. In package-managed
    /// directories under `/usr/share/`, an unchanged directory (with settled
    /// modification time and non-constant status-change time) keeps its
    /// previously indexed regular files without per-file `stat` calls, so an
    /// in-place overwrite there is noticed only once the directory changes;
    /// subdirectories and links are still followed and checked. O(d + f) stats
    /// for d directories and f files outside unchanged `/usr/share/` directories
    /// (plus links), plus reading the configuration and new or changed files. A
    /// [`Watcher`] looks only where something changed.
    pub fn rescan(&self) -> Option<FontCollection> {
        self.rescan_with(None)
    }

    /// [`FontCollection::rescan`] with `watches`, which saw this collection
    /// scanned.
    fn rescan_with(&self, watches: Option<&mut Watches>) -> Option<FontCollection> {
        let told = watches.as_ref().is_some_and(|watches| !watches.everything);
        // Of one that nothing asked for yet, the look below finds what changed. Only
        // events, of which more will come, make it stay.
        let read = || self.read_list(|_| true);
        let own = (!told && self.list.get().is_none()).then(read);
        let list = own.as_ref().unwrap_or_else(|| self.list.get_or_init(read));
        let rests = match &self.basis {
            // The looks may be older than the list.
            Some(basis) if list.basis != Some(basis.sum()) => Rests::Nothing,
            Some(basis) if !told => Rests::Basis(basis),
            _ => Rests::Config {
                config: list.config(&self.options, self.store.as_ref()),
                stamps: list.config_stamps.as_ref(),
                has_basis: list.basis.is_some(),
            },
        };
        let before = Before {
            index: Cow::Borrowed(&list.index),
            sum: list.sum,
            state: CacheState::Previous,
            rests,
        };
        let (new, report) = list::look(&self.options, self.store.as_ref(), before, watches)?;
        Some(FontCollection {
            id: NEXT_COLLECTION_ID.fetch_add(1, Ordering::Relaxed),
            options: self.options.clone(),
            store: Store::new(&self.options),
            basis: None,
            files: self.files.carried(&list.index, &new.index),
            list: OnceLock::from(new),
            kept: Mutex::default(),
            written: AtomicUsize::new(0),
            report,
        })
    }

    /// The list of every face: from the cache while that holds, else from a look
    /// at everything. O(as for [`List::read`] and [`List::holds`]) once, or O(as
    /// for [`list::look`]).
    fn list(&self) -> &List {
        self.list.get_or_init(|| self.read_list(List::holds))
    }

    /// Like [`FontCollection::list`], skipping `stat` calls in
    /// [`List::holds_with`] for files already verified by `self.basis` only
    /// when `trust_basis` is `true` (a clean cache miss with no stale look).
    fn list_for(&self, trust_basis: bool) -> &List {
        self.list.get_or_init(|| {
            let basis = trust_basis.then_some(self.basis.as_ref()).flatten();
            self.read_list(|list| list.holds_with(basis))
        })
    }

    /// The list that the cache keeps for the basis, where it `fits`, else that of a
    /// look at everything. O(as for [`List::read`] and `fits`), or O(as for
    /// [`list::look`]).
    fn read_list(&self, fits: impl FnOnce(&List) -> bool) -> List {
        let held = self.store.as_ref().zip(self.basis.as_ref());
        let held = held.and_then(|(store, basis)| List::read(store, basis));
        let held = held.filter(fits);
        held.unwrap_or_else(|| scanned(&self.options, self.store.as_ref(), None).0)
    }

    /// The checksum of the basis that the looks of this collection name, if it
    /// has one. O(1).
    fn basis(&self) -> Option<u64> {
        match self.list.get() {
            Some(list) => list.basis,
            None => self.basis.as_ref().map(Basis::sum),
        }
    }

    /// Monotonic identifier unique to this [`FontCollection`] instance, never
    /// reused after drop. O(1).
    #[allow(dead_code)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The face of `record`, one of [`FontCollection::faces`], parsed on first
    /// use from its file's bytes, which the faces of one file share; `None` when
    /// the file cannot be read, has changed size or modification time since the
    /// scan, or does not parse, the failure logged once. O(file bytes + as for
    /// [`Face::parse`]) once.
    pub fn face(&self, record: &FaceRecord) -> Option<Arc<Face>> {
        self.files.of(record).face(record.index)
    }

    /// Every face that `<selectfont>` keeps, in the order of the walk. O(1) once
    /// the list is there, as after a scan; else as for a new query.
    #[inline]
    pub fn faces(&self) -> &[FaceRecord] {
        self.list().records()
    }

    /// Sorted, deduplicated family names of every face `<selectfont>` keeps,
    /// preferring the typographic family (name ID 16) over the legacy family
    /// (name ID 1). Cached on the collection on first call, allocating nothing
    /// when never called. O(f log f) for f faces and their name bytes once;
    /// O(1) thereafter.
    #[inline]
    pub fn families(&self) -> &[String] {
        self.list().family_names()
    }

    /// The faces of the family that has `name` among its names, in the order of
    /// [`FontCollection::faces`]. O(l + log n + l log k) for n names, k of them
    /// sharing `name`'s hash, and names of l bytes.
    pub fn family(&self, name: &str) -> Vec<&FaceRecord> {
        let list = self.list();
        let faces = list
            .families()
            .get_str(list.records(), name, matching::name_hash(name));
        faces
            .iter()
            .map(|&FaceId(id)| &list.records()[id as usize])
            .collect()
    }

    /// The font directories the collection walks, in walk order.
    pub fn roots(&self) -> Vec<PathBuf> {
        list::roots(&self.options, self.config())
    }

    pub fn config(&self) -> &Arc<Config> {
        self.list().config(&self.options, self.store.as_ref())
    }

    pub fn report(&self) -> &ScanReport {
        &self.report
    }

    pub fn options(&self) -> &Options {
        &self.options
    }
}

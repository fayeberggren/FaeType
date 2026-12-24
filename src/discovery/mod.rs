//! Font discovery on Linux (`docs/design.md`, Discovery): the font
//! directories, the Fontconfig configuration subset, face records and
//! their index cache, matching, fallback, and directory watching.
//!
//! [`FontCollection::scan`] reads the configuration ([`Config`]), loads
//! the index cache when it is valid, walks the font directories, reading
//! only new or changed files, writes the cache when the index changed, and
//! files the faces `<selectfont>` keeps by family. It blocks: the caller
//! runs it on the thread it chooses, and [`FontCollection::rescan`] repeats
//! it against the collection's index. A [`Watcher`] reports when a font
//! directory or the configuration changes, and rescans only where it did.
//! Faces load on first use: those in the font directories under `/usr/share`
//! mapped read-only (`crate::map`), unless [`Options::map_installed`] says no,
//! and every other one read whole into memory, so a file truncated in place
//! cannot fault the process. The faces of one file share its bytes.
//!
//! The directories, in order: `$XDG_DATA_HOME/fonts`, `~/.fonts`, each
//! `$XDG_DATA_DIRS` entry's `fonts`, then every Fontconfig `<dir>`; a
//! directory reached twice is walked once.

mod cache;
mod chains;
mod config;
mod matching;
mod record;
mod rules;
mod scan;
#[cfg(test)]
mod tests;
pub(crate) mod watch;

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

pub use cache::Corrupt;
use chains::Kept;
pub use config::{Config, Diagnostics, MAX_DEPTH};
pub use matching::{Chosen, HintStyle, Match, Query, Rendering, Slope};
use matching::{Families, Pages};
pub use record::{
    Axes, ColorFormats, Coverage, FaceRecord, Interval, MAX_FACES, MAX_FILE, NamedStyle,
};
pub use scan::WalkStats;
pub use watch::Watcher;

use crate::face::Face;
use crate::map::Mapping;
use scan::Index;
use watch::Watches;

/// The directory whose fonts are mapped.
const PACKAGE_MANAGED: &str = "/usr/share/";

/// Whether the font at `path` may be mapped rather than read: it lies, its
/// links followed, in a package-managed directory, on a target that maps
/// files. O(path length) plus the kernel's work.
fn package_managed(path: &Path) -> bool {
    cfg!(target_pointer_width = "64")
        && fs::canonicalize(path).is_ok_and(|real| real.starts_with(PACKAGE_MANAGED))
}

/// A face of a [`FontCollection`]: an index into [`FontCollection::faces`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FaceId(pub u32);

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
    /// The index cache's directory; `None` keeps no cache.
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
    ///   each process holds every file it loads whole, and it loads all faces of
    ///   a style's fallback chain. Where a desktop's Fontconfig aliases add Noto
    ///   Sans CJK and Noto Color Emoji, that is 30 MiB even for a Latin text,
    ///   where mapped fonts take 2 to 4 MiB, shared.
    ///
    /// Clear it where the end of the process costs more than that memory: a
    /// compositor takes the whole session with it. The strikes of a [shared
    /// cache](crate::shared) are mapped either way.
    pub map_installed: bool,
}

impl Options {
    /// The process's environment, `/etc/fonts/fonts.conf`, and the cache
    /// in `$XDG_CACHE_HOME/<app>/faetype/`.
    pub fn new(app: &str) -> Options {
        let environment = Environment::from_process();
        let cache = environment
            .cache_home
            .as_ref()
            .map(|dir| dir.join(app).join("faetype"));
        Options {
            environment,
            config: Some(PathBuf::from("/etc/fonts/fonts.conf")),
            cache,
            language: String::new(),
            map_installed: true,
        }
    }
}

/// What happened to the index cache in a scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheState {
    /// No cache directory was given.
    Disabled,
    /// The scan started from the collection it rescans.
    Previous,
    Missing,
    Loaded,
    /// The file failed a check and was discarded.
    Discarded(Corrupt),
}

/// What a scan did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanReport {
    pub walk: WalkStats,
    pub cache: CacheState,
    /// Whether the cache file was written, and why writing it failed.
    pub cache_written: bool,
    pub cache_error: Option<String>,
    /// Faces `<selectfont>` patterns reject.
    pub rejected_faces: usize,
}

/// The faces discovery found, their family index, and the faces loaded so
/// far; `Send + Sync`, so a scan on any thread can hand it to others.
pub struct FontCollection {
    options: Options,
    config: Arc<Config>,
    roots: Vec<PathBuf>,
    index: Index,
    /// The index's faces `<selectfont>` keeps, when it rejects any; else
    /// the index's faces are the collection's.
    selected: Option<Vec<FaceRecord>>,
    families: Families,
    /// The faces that cover each page of code points, once fallback's last
    /// step has run.
    pages: OnceLock<Pages>,
    /// The chains paragraph layout has asked for.
    kept: Mutex<Kept>,
    loaded: Vec<OnceLock<Option<Arc<Face>>>>,
    /// One for each file, at the first of its faces, held while one loads.
    loading: Vec<Mutex<()>>,
    report: ScanReport,
}

/// What a look at the configuration and the font directories finds.
struct Found {
    config: Arc<Config>,
    roots: Vec<PathBuf>,
    /// `None` where the previous index stands.
    index: Option<Index>,
    walk: WalkStats,
}

impl Found {
    /// Looks against the previous index `old`; at the configuration too, unless
    /// `watches` tell that it is still `config`. O(as for [`scan::walk`]), plus
    /// O(as for [`Config::load`]).
    fn look(
        options: &Options,
        old: &Index,
        config: Option<&Arc<Config>>,
        mut watches: Option<&mut Watches>,
    ) -> Found {
        if let Some(watches) = &mut watches {
            watches.begin();
        }
        let told = watches.as_ref().is_some_and(|watches| !watches.everything);
        let environment = &options.environment;
        let config = match (config.filter(|_| told), &options.config) {
            (Some(config), _) => Arc::clone(config),
            (None, Some(root)) => Arc::new(Config::load_with(root, environment, &mut |path| {
                if let Some(watches) = &mut watches {
                    watches.configuration(path);
                }
            })),
            (None, None) => Arc::default(),
        };
        let mut roots: Vec<PathBuf> = environment
            .font_directories()
            .iter()
            .chain(&config.directories)
            .map(|dir| config::absolute(dir))
            .collect();
        // `absolute` gives a path one form, so equal paths' bytes are
        // equal, which hash faster than components.
        let mut seen = std::collections::HashSet::with_capacity(roots.len());
        roots.retain(|root| seen.insert(root.as_os_str().to_owned()));
        let accept = |path: &Path| config.select.accepts_path(path);
        let accept = config
            .select
            .filters_paths()
            .then_some(&accept as &dyn Fn(&Path) -> bool);
        let (index, walk) = scan::walk(&roots, old, accept, watches.as_deref_mut());
        if let Some(watches) = watches {
            watches.end(walk.unreadable == 0 && config.diagnostics.unreadable == 0);
        }
        Found {
            config,
            roots,
            index,
            walk,
        }
    }
}

/// A file's bytes, shared by the faces loaded from it.
type Shared = Arc<dyn AsRef<[u8]> + Send + Sync>;

impl std::fmt::Debug for FontCollection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontCollection")
            .field("faces", &self.records().len())
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}

impl FontCollection {
    /// Scans the font directories of `options`, starting from its index
    /// cache when that is valid. Blocks for the walk: O(d + f) stats for d
    /// directories and f files, plus reading new or changed files and the
    /// cache.
    pub fn scan(options: Options) -> FontCollection {
        FontCollection::scan_with(options, None)
    }

    /// [`FontCollection::scan`], watching what it finds with `watches`.
    fn scan_with(options: Options, watches: Option<&mut Watches>) -> FontCollection {
        let (old, state) = match &options.cache {
            None => (Index::default(), CacheState::Disabled),
            Some(dir) => match cache::load(dir) {
                Ok(Some(index)) => (index, CacheState::Loaded),
                Ok(None) => (Index::default(), CacheState::Missing),
                Err(corrupt) => (Index::default(), CacheState::Discarded(corrupt)),
            },
        };
        let found = Found::look(&options, &old, None, watches);
        FontCollection::build(options, found, Cow::Owned(old), state, None)
    }

    /// Scans again against this collection's index, reading only files
    /// added or changed since and keeping the faces already loaded from
    /// unchanged files; `None` when nothing changed. O(as for
    /// [`FontCollection::scan`]). A [`Watcher`] looks only where something
    /// changed.
    pub fn rescan(&self) -> Option<FontCollection> {
        self.rescan_with(None)
    }

    /// [`FontCollection::rescan`] with `watches`, which saw this collection
    /// scanned.
    fn rescan_with(&self, watches: Option<&mut Watches>) -> Option<FontCollection> {
        let found = Found::look(&self.options, &self.index, Some(&self.config), watches);
        let same = Arc::ptr_eq(&found.config, &self.config) || found.config == self.config;
        if same && found.index.is_none() {
            return None;
        }
        let (options, old) = (self.options.clone(), Cow::Borrowed(&self.index));
        let state = CacheState::Previous;
        Some(FontCollection::build(
            options,
            found,
            old,
            state,
            Some(self),
        ))
    }

    /// The collection of what a look against `old` found, reusing the faces
    /// `previous` loaded from unchanged files. O(n log n + l) for n files,
    /// faces, and family names of l bytes, plus writing the cache file.
    fn build(
        options: Options,
        found: Found,
        old: Cow<Index>,
        state: CacheState,
        previous: Option<&FontCollection>,
    ) -> FontCollection {
        let Found {
            config,
            roots,
            index,
            walk,
        } = found;
        let changed =
            index.is_some() || !matches!(state, CacheState::Loaded | CacheState::Previous);
        let index = index.unwrap_or_else(|| old.into_owned());
        let mut report = ScanReport {
            walk,
            cache: state,
            cache_written: false,
            cache_error: None,
            rejected_faces: 0,
        };
        if let (Some(dir), true) = (&options.cache, changed) {
            match cache::store(dir, &index) {
                Ok(()) => report.cache_written = true,
                Err(error) => report.cache_error = Some(error.to_string()),
            }
        }
        let accepted: Vec<bool> = (index.faces.iter())
            .map(|face| config.select.accepts_face(face))
            .collect();
        report.rejected_faces = accepted.iter().filter(|&&accepted| !accepted).count();
        let selected = (report.rejected_faces > 0).then(|| {
            let faces = index.faces.iter().zip(&accepted);
            faces
                .filter(|&(_, &accepted)| accepted)
                .map(|(face, _)| face.clone())
                .collect()
        });
        let records: &[FaceRecord] = selected.as_deref().unwrap_or(&index.faces);
        let families = Families::new(records);
        // Faces already loaded carry over to the records reused from the
        // previous index.
        let carried: HashMap<_, Arc<Face>> = previous
            .map(|previous| {
                previous
                    .records()
                    .iter()
                    .zip(&previous.loaded)
                    .filter_map(|(face, loaded)| Some((face.identity(), loaded.get()?.clone()?)))
                    .collect()
            })
            .unwrap_or_default();
        let loaded: Vec<_> = records
            .iter()
            .map(|face| {
                let cell = OnceLock::new();
                if let Some(face) = carried.get(&face.identity()) {
                    let _ = cell.set(Some(face.clone()));
                }
                cell
            })
            .collect();
        FontCollection {
            options,
            config,
            roots,
            index,
            selected,
            families,
            pages: OnceLock::new(),
            kept: Mutex::default(),
            loading: loaded.iter().map(|_| Mutex::default()).collect(),
            loaded,
            report,
        }
    }

    /// The face `id`, parsed on first use from its file's bytes, which the
    /// faces of one file share while any is loaded; `None` when the file
    /// cannot be read, has changed size or modification time since the
    /// scan, or does not parse, the failure logged once. O(file bytes + faces
    /// of the file + as for [`Face::parse`]) once.
    pub fn face(&self, id: FaceId) -> Option<Arc<Face>> {
        let at = id.0 as usize;
        if let Some(loaded) = self.loaded.get(at)?.get() {
            return loaded.clone();
        }
        let records = self.records();
        let record = &records[at];
        let of_file = |other: &&FaceRecord| other.path() == record.path();
        let first = at - records[..at].iter().rev().take_while(of_file).count();
        let count = records[first..].iter().take_while(of_file).count();
        // One at a time, so that no two of them read the file.
        let _loading = self.loading[first]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.loaded[at]
            .get_or_init(|| {
                let mut others = self.loaded[first..first + count].iter();
                let held = others.find_map(|loaded| loaded.get()?.as_ref()?.shared());
                let loaded = held.map_or_else(|| self.read(record), Ok);
                let parse = |bytes| {
                    let face = Face::parse_shared(bytes, record.index).ok();
                    face.filter(Face::sound).ok_or("does not parse")
                };
                match loaded.and_then(parse) {
                    Ok(face) => Some(Arc::new(face)),
                    Err(reason) => {
                        crate::log::line(format_args!(
                            "face {} of {} {reason}",
                            record.index,
                            record.path().display()
                        ));
                        None
                    }
                }
            })
            .clone()
    }

    /// The bytes of `record`'s file, mapped if it lies under `/usr/share` and
    /// the options allow it, and read whole otherwise, checked against the size
    /// and modification time the scan saw, not the status-change time, which a
    /// new hard link to the file moves too, as each deployment of OSTree makes.
    /// O(file bytes) when read.
    fn read(&self, record: &FaceRecord) -> Result<Shared, &'static str> {
        const CHANGED: &str = "unreadable or changed";
        let path = record.path();
        let unchanged = fs::metadata(path)
            .is_ok_and(|meta| meta.len() == record.size && scan::mtime(&meta) == record.mtime);
        if !unchanged {
            return Err(CHANGED);
        }
        let bytes: Shared = if self.options.map_installed && package_managed(path) {
            Arc::new(Mapping::open(path).map_err(|_| CHANGED)?)
        } else {
            Arc::new(fs::read(path).map_err(|_| CHANGED)?)
        };
        let whole = (*bytes).as_ref().len() as u64 == record.size;
        whole.then_some(bytes).ok_or(CHANGED)
    }

    /// The font directories the collection walks, in walk order.
    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn report(&self) -> &ScanReport {
        &self.report
    }

    pub fn options(&self) -> &Options {
        &self.options
    }
}

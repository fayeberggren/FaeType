//! The discovery rows: a cold scan of a pinned set of the test data's font
//! files, and a warm start from the index cache it writes.
//!
//! The set is the font files `tests/data/budgets-fonts.txt` lists, all from
//! fetched inputs at the commits `tools/fetch-data.lock` pins and none
//! derived, so the rows move only when code moves: a file added to the
//! test data's font directories is not scanned. The scan sees only the set
//! through a tree of links to its files in the system's temporary
//! directory, laid out as under `target/data`, at a path the same for every
//! checkout and CPU level, as discovery spends instructions per byte of its
//! paths.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use faetype::discovery::{CacheState, Environment, FontCollection, Options};

use crate::counter::{Counter, Measured, Recorder};

/// The font files the rows scan, one path relative to `target/data` per
/// line.
const FONTS: &str = include_str!("../data/budgets-fonts.txt");

/// The directories of the set that hold a `fonts` directory, each taken
/// as an `$XDG_DATA_DIRS` entry.
const ROOTS: [&str; 8] = [
    "katex",
    "color-fonts",
    "noto-emoji",
    "stix-two",
    "harfbuzz/test/api",
    "harfbuzz/test/shape/data/in-house",
    "harfbuzz/test/shape/data/text-rendering-tests",
    "harfbuzz/test/shape/data/aots",
];

const COLD_SCANS: usize = 3;
const WARM_STARTS: usize = 10;

/// The modification time of the tree's directories: long past, so the
/// walk trusts it, and the same in every run.
const TREE_TIME: Duration = Duration::from_secs(1_700_000_000);

/// The tree of links to the set's files in `data`, made once for this set
/// and data directory: built under a name of this process and renamed into
/// place, so a scan never sees part of it. O(f) for f files.
fn tree(data: &Path) -> Result<PathBuf, String> {
    let files: Vec<&str> = FONTS.lines().filter(|line| !line.is_empty()).collect();
    for file in &files {
        if !data.join(file).is_file() {
            return Err(format!("target/data/{file} is absent"));
        }
    }
    // FNV-1a of the list and the data directory's path names the tree.
    let hash = FONTS
        .bytes()
        .chain(data.as_os_str().as_encoded_bytes().iter().copied())
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
    let name = format!("faetype-budgets-fonts-{hash:016x}");
    let tree = std::env::temp_dir().join(&name);
    if tree.is_dir() {
        return Ok(tree);
    }
    let building = std::env::temp_dir().join(format!("{name}.{}", std::process::id()));
    let _ = fs::remove_dir_all(&building);
    let failed = |error: std::io::Error| format!("building {}: {error}", building.display());
    let mut directories = vec![building.clone()];
    for file in &files {
        let link = building.join(file);
        let mut parent = link.parent();
        while let Some(dir) = parent.filter(|dir| *dir != building) {
            directories.push(dir.to_owned());
            parent = dir.parent();
        }
        fs::create_dir_all(link.parent().unwrap_or(&building)).map_err(failed)?;
        std::os::unix::fs::symlink(data.join(file), &link).map_err(failed)?;
    }
    directories.sort();
    directories.dedup();
    for dir in &directories {
        fs::File::open(dir)
            .and_then(|dir| dir.set_modified(UNIX_EPOCH + TREE_TIME))
            .map_err(failed)?;
    }
    // A tree another run renamed into place first serves as well.
    if fs::rename(&building, &tree).is_err() {
        let _ = fs::remove_dir_all(&building);
        if !tree.is_dir() {
            return Err(format!("could not place {}", tree.display()));
        }
    }
    Ok(tree)
}

/// Options that scan the set, without a configuration, keeping the index
/// cache in `cache`. O(f) for the set's f files.
fn options(data: &Path, cache: &Path) -> Result<Options, String> {
    let tree = tree(data)?;
    Ok(Options {
        environment: Environment {
            data_dirs: ROOTS.iter().map(|root| tree.join(root)).collect(),
            ..Environment::default()
        },
        config: None,
        cache: Some(cache.to_path_buf()),
        language: String::new(),
    })
}

/// What a row scans, for its report.
fn what(faces: usize, runs: usize, kind: &str) -> String {
    let files = FONTS.lines().filter(|line| !line.is_empty()).count();
    format!(
        "{faces} faces of the {files} font files of tests/data/budgets-fonts.txt, {runs} {kind}"
    )
}

/// The index cache's directory for this run.
fn cache_dir() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("budgets-cache-{}", std::process::id()))
}

/// A scan without an index cache, which reads every file and writes the
/// cache, per face it records. O(n) scans for n cold scans.
pub fn cold_scan(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let cache = cache_dir();
    let options = options(data, &cache)?;
    let mut recorder = Recorder::new(counter);
    let mut faces = 0;
    for _ in 0..COLD_SCANS {
        let _ = fs::remove_dir_all(&cache);
        let options = options.clone();
        let collection = recorder.part("scan", move || FontCollection::scan(options));
        let report = collection.report();
        if report.cache != CacheState::Missing || !report.cache_written {
            return Err(format!("a cold scan's cache was {:?}", report.cache));
        }
        faces = collection.faces().len();
        recorder.end(faces as f64);
    }
    let _ = fs::remove_dir_all(&cache);
    Ok(recorder.finish(what(faces, COLD_SCANS, "scans")))
}

/// A scan whose index cache is valid and whose directories are unchanged,
/// after a cold scan that writes the cache. O(1 + n) scans for n warm
/// starts.
pub fn warm_start(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let cache = cache_dir();
    let options = options(data, &cache)?;
    let _ = fs::remove_dir_all(&cache);
    let faces = FontCollection::scan(options.clone()).faces().len();
    let mut recorder = Recorder::new(counter);
    for _ in 0..WARM_STARTS {
        let options = options.clone();
        let collection = recorder.part("scan", move || FontCollection::scan(options));
        let report = collection.report();
        if report.cache != CacheState::Loaded || report.walk.read > 0 || report.cache_written {
            return Err(format!(
                "a warm start's cache was {:?}, read {} files",
                report.cache, report.walk.read
            ));
        }
        recorder.end(1.0);
    }
    let _ = fs::remove_dir_all(&cache);
    Ok(recorder.finish(what(faces, WARM_STARTS, "starts")))
}

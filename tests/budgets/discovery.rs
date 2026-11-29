//! The discovery rows: a cold scan of the test data's font directories,
//! and a warm start from the index cache it writes.

use std::fs;
use std::path::{Path, PathBuf};

use faetype::discovery::{CacheState, Environment, FontCollection, Options};

use crate::counter::{Counter, Measured, Recorder};

/// The test data's directories that hold a `fonts` directory, each taken
/// as an `$XDG_DATA_DIRS` entry: every font of the test data but Latin
/// Modern Math's and the derived COLR instances.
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

/// Options that scan the test data's font directories, without a
/// configuration, keeping the index cache in `cache`. O(roots).
fn options(data: &Path, cache: &Path) -> Result<Options, String> {
    let mut data_dirs = Vec::new();
    for root in ROOTS {
        let dir = data.join(root);
        if !dir.join("fonts").is_dir() {
            return Err(format!("target/data/{root}/fonts is absent"));
        }
        data_dirs.push(dir);
    }
    Ok(Options {
        environment: Environment {
            data_dirs,
            ..Environment::default()
        },
        config: None,
        cache: Some(cache.to_path_buf()),
        language: String::new(),
    })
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
    Ok(recorder.finish(format!(
        "{faces} faces of the font directories of target/data/{{{}}}, {COLD_SCANS} scans",
        ROOTS.join(",")
    )))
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
    Ok(recorder.finish(format!(
        "{faces} faces of the font directories of target/data/{{{}}}, {WARM_STARTS} starts",
        ROOTS.join(",")
    )))
}

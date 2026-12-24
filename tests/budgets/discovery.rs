//! The discovery rows: a cold scan of a pinned set of the test data's font
//! files, the starts that the cache it writes leaves cheap, and a label laid out
//! again in a generic family.
//!
//! The set is the font files `tests/data/budgets-fonts.txt` lists, all from
//! fetched inputs at the commits `tools/fetch-data.lock` pins and none
//! derived, so the rows move only when code moves: a file added to the
//! test data's font directories is not scanned. The scan sees only the set
//! through a tree of links to its files, laid out as under `target/data`,
//! and keeps its index cache, in new directories each row makes under
//! names of fixed length in `/tmp` ([`TempDir`]), so that their paths have
//! the same length in every checkout, run, CPU level, and environment, as
//! discovery spends instructions per byte of its paths.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use faetype::discovery::{CacheState, Environment, FontCollection, Options, Query};
use faetype::layout::{Faces, Families, ParagraphLayout, ParagraphStyle, Style, StyleSpan};
use faetype::shape::ShapeCache;
use faetype::unicode::props::Script;

use crate::TempDir;
use crate::common::number;
use crate::counter::Counter;
use crate::samples::{Measured, Recorder};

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
const STARTS: usize = 10;
const LABELS: usize = 100;

/// A menu's label, and the configuration it finds its faces by: the
/// `sans-serif` alias's families, all in the set.
const LABEL: &str = "Open file";
const CONFIGURATION: &str = "<fontconfig><alias><family>sans-serif</family><prefer>
    <family>Noto Sans</family><family>Source Sans Pro</family>
    <family>KaTeX_SansSerif</family><family>STIX Two Math</family>
    </prefer></alias></fontconfig>";

/// How long after a change to a directory a scan first trusts it: until then
/// another change could leave the same time.
const SETTLED: Duration = Duration::from_millis(2_100);

/// The modification time of the tree's directories: long past, so the
/// walk trusts it, and the same in every run.
const TREE_TIME: Duration = Duration::from_secs(1_700_000_000);

/// A tree of links to the set's files in `data` in a new directory in
/// `/tmp`, laid out as under `target/data`, its directories with
/// [`TREE_TIME`]. O(f) for the set's f files.
fn tree(data: &Path) -> Result<TempDir, String> {
    let files: Vec<&str> = FONTS.lines().filter(|line| !line.is_empty()).collect();
    for file in &files {
        if !data.join(file).is_file() {
            return Err(format!("target/data/{file} is absent"));
        }
    }
    let tree = TempDir::new("faetype-budgets-fonts-")?;
    let path = &tree.0;
    let failed = |error: std::io::Error| format!("making {}: {error}", path.display());
    // Every directory between the tree and its files.
    let mut directories = vec![PathBuf::new()];
    for file in &files {
        let mut parent = Path::new(file).parent();
        while let Some(dir) = parent.filter(|dir| !dir.as_os_str().is_empty()) {
            directories.push(dir.to_owned());
            parent = dir.parent();
        }
    }
    directories.sort();
    directories.dedup();
    for file in &files {
        let link = path.join(file);
        fs::create_dir_all(link.parent().unwrap_or(path)).map_err(failed)?;
        std::os::unix::fs::symlink(data.join(file), &link).map_err(failed)?;
    }
    for dir in &directories {
        fs::File::open(path.join(dir))
            .and_then(|dir| dir.set_modified(UNIX_EPOCH + TREE_TIME))
            .map_err(failed)?;
    }
    Ok(tree)
}

/// Options that scan the set through a new tree, without a configuration,
/// keeping the index cache in the `index` directory of another new
/// directory in `/tmp`, with the tree and that directory, which they need
/// while they are used. O(f) for the set's f files.
fn options(data: &Path) -> Result<(Options, [TempDir; 2]), String> {
    let tree = tree(data)?;
    let cache = TempDir::new("faetype-budgets-cache-")?;
    let options = Options {
        environment: Environment {
            data_dirs: ROOTS.iter().map(|root| tree.0.join(root)).collect(),
            ..Environment::default()
        },
        config: None,
        cache: Some(cache.0.join("index")),
        language: String::new(),
        map_installed: true,
    };
    Ok((options, [tree, cache]))
}

/// What a row scans, for its report. O(f) for the set's f files.
fn what(faces: usize, runs: usize, kind: &str) -> String {
    let files = FONTS.lines().filter(|line| !line.is_empty()).count();
    format!(
        "{} faces of the {} font files of tests/data/budgets-fonts.txt, {} {kind}",
        number(faces),
        number(files),
        number(runs)
    )
}

/// A scan without an index cache, which reads every file and writes the
/// cache, per face it records. O(n) scans for n cold scans.
pub fn cold_scan(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let (options, _dirs) = options(data)?;
    let cache = options.cache.clone().unwrap_or_default();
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
    Ok(recorder.finish(what(faces, COLD_SCANS, "scans")))
}

/// A start whose cache holds: finding the chain of [`LABEL`] in `sans-serif`,
/// which an earlier start asked for. O(2 + n) scans for n starts.
pub fn start(data: &Path, counter: &Counter) -> Result<Measured, String> {
    starts(data, counter, CacheState::Held, |_, _| Ok(()))
}

/// The same at a size that no start asked for, for which the settings are read
/// and the list of all faces. O(2 + n) scans for n starts.
pub fn start_anew(data: &Path, counter: &Counter) -> Result<Measured, String> {
    starts(data, counter, CacheState::Held, |_, query| {
        query.size = Some(query.size.map_or(1.0, |size| size + 1.0));
        Ok(())
    })
}

/// The same where the cache doesn't tell what it rests on, as once a day or
/// after a change: everything is looked at, and nothing is read. O(2 + n) scans
/// for n starts.
pub fn full_look(data: &Path, counter: &Counter) -> Result<Measured, String> {
    starts(data, counter, CacheState::Loaded, |cache, _| {
        let entries = fs::read_dir(cache).map_err(|error| error.to_string())?;
        for path in entries.flatten().map(|entry| entry.path()) {
            if path.extension().is_some_and(|kind| kind == "basis") {
                fs::remove_file(path).map_err(|error| error.to_string())?;
            }
        }
        Ok(())
    })
}

/// [`STARTS`] starts that find the chain of [`LABEL`], after one that writes the
/// cache, having read every font, and one that finds the heap which that left in
/// pieces, as no program does; before each, `prepare` gets the cache's directory
/// and the query of the last. Each has to find the cache in `state`. O(2 + n)
/// scans for n starts.
fn starts(
    data: &Path,
    counter: &Counter,
    state: CacheState,
    prepare: impl Fn(&Path, &mut Query) -> Result<(), String>,
) -> Result<Measured, String> {
    let (options, dirs) = configured(data)?;
    let chain = |collection: &FontCollection, query: &Query| {
        let chain = collection.fallback_chain(query, Script::Latin, "en", false);
        chain.iter().flatten().count()
    };
    let mut query = Query::family("sans-serif");
    std::thread::sleep(SETTLED);
    let first = FontCollection::scan(options.clone());
    let (faces, wanted) = (first.faces().len(), chain(&first, &query));
    let mut recorder = Recorder::new(counter);
    for at in 0..=STARTS {
        prepare(&dirs[1].0.join("index"), &mut query)?;
        let options = options.clone();
        let start = || {
            let collection = FontCollection::scan(options);
            let found = chain(&collection, &query);
            (collection, found)
        };
        let (collection, found) = match at {
            0 => start(),
            _ => recorder.part("start", start),
        };
        let report = collection.report();
        if report.cache != state || report.walk.read > 0 || found != wanted {
            return Err(format!(
                "a start's cache was {:?}, it read {} files and found {found} of {wanted} faces",
                report.cache,
                number(report.walk.read)
            ));
        }
        if at > 0 {
            recorder.end(1.0);
        }
    }
    Ok(recorder.finish(what(faces, STARTS, "starts")))
}

/// [`options`] with [`CONFIGURATION`]. O(f) for the set's f files.
fn configured(data: &Path) -> Result<(Options, [TempDir; 2]), String> {
    let (options, dirs) = options(data)?;
    let config = dirs[1].0.join("fonts.conf");
    let written = fs::write(&config, CONFIGURATION);
    written.map_err(|error| format!("writing {}: {error}", config.display()))?;
    let options = Options {
        config: Some(config),
        ..options
    };
    Ok((options, dirs))
}

/// [`LABEL`] laid out in `sans-serif` at 16 px, as an interface draws its
/// labels anew each frame, after a first layout, which finds the family's
/// chain and shapes the text once, per label. O(n) layouts for n labels.
pub fn label(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let (options, _dirs) = configured(data)?;
    let collection = FontCollection::scan(options);
    let query = Query::family("sans-serif");
    let chain = collection.fallback_chain(&query, Script::Latin, "en", false);
    let faces = chain.iter().flatten().count();
    if faces != 4 {
        return Err(format!("the label's chain has {faces} faces, not 4"));
    }
    let families = Faces::Families(Families {
        collection: Arc::new(collection),
        query,
        variations: Vec::new(),
    });
    let spans = [StyleSpan {
        range: 0..LABEL.len(),
        style: Style {
            language: "en".to_owned(),
            ..Style::new(families, 16.0)
        },
    }];
    let mut cache = ShapeCache::new();
    let mut lay = || ParagraphLayout::new(&mut cache, LABEL, &spans, &ParagraphStyle::default());
    let first = lay();
    if first.lines().all(|line| line.runs().next().is_none()) {
        return Err("the label drew nothing".to_owned());
    }
    let mut recorder = Recorder::new(counter);
    for _ in 0..LABELS {
        recorder.part("layout", &mut lay);
        recorder.end(1.0);
    }
    Ok(recorder.finish(format!(
        "{LABEL:?} in a chain of {faces} faces, {LABELS} times"
    )))
}

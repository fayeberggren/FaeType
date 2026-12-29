//! The Fontconfig configuration subset (`docs/design.md`, Discovery,
//! Configuration), read as Fontconfig reads it (`fonts-conf(5)`).
//!
//! [`Config::load`] reads a root file, `/etc/fonts/fonts.conf` by default,
//! and its `<include>` tree. An include names a file or a directory, whose
//! files starting with a digit and ending in `.conf` are read in byte
//! order; a relative name is found in the root's directory, as in
//! Fontconfig's configuration directory, `~` starts the home directory,
//! and `prefix="xdg"` puts it under `$XDG_CONFIG_HOME`. An include deeper
//! than [`MAX_DEPTH`] below the root, or of a file or directory already
//! read anywhere in the tree, as Fontconfig skips every file it has
//! loaded, is skipped and counted, so cycles end and the tree is read in
//! time linear in its files.
//!
//! Read: `<dir>` (prefixes `default`, `cwd`, `relative`, and `xdg`, which
//! like Fontconfig adds `$XDG_DATA_HOME` and every `$XDG_DATA_DIRS` entry,
//! and `~`); `<alias>`; `<selectfont>`; and `<match>`, whose tests may read
//! `family`, `weight` (Fontconfig's scale), and `size` (points) and whose
//! values may be `<string>`, `<int>`, `<double>`, `<bool>`, and `<const>`;
//! a pattern match may edit `family`, `hintstyle`, and `embeddedbitmap`,
//! and a font match `hintstyle` and `embeddedbitmap`. A `<match>` with any
//! other test, or with `target="scan"`, is skipped whole; an edit of
//! another property or with another value is dropped; both are counted in
//! [`Diagnostics`], as is every other element by name. Path text is
//! trimmed of surrounding white space; other text is kept as written.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, Metadata};
use std::io::{self, Read};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use super::basis::{self, Stamp};
use super::matching::{self, Name};
use super::rules::{
    Compare, Edit, FontPattern, FontProperty, Mode, Qual, Rule, Rules, Select, Step, Test,
    TestProperty, Value,
};
use super::store::{CONFIG, Corrupt, Reader as BinReader, Store, Writer};
use super::watch::Watches;
use super::{Environment, scan, store};
use crate::lookup::Seed;
use crate::xml::{self, Attribute, Event, Reader as XmlReader};

/// The deepest include below the root file.
pub const MAX_DEPTH: usize = 16;

/// The largest configuration file read: 4 MiB.
const MAX_FILE: u64 = 4 << 20;

/// Bounds on untrusted cached configuration files.
const MAX_CONFIG_CACHE: usize = 4 * MAX_FILE as usize;
const MAX_STAMPS: usize = 1 << 14;
const MAX_STRINGS: usize = 1 << 16;
const MAX_STRING_BYTES: usize = 4096;
const MAX_DIRS: usize = 1 << 12;
const MAX_RULES: usize = 1 << 14;
const MAX_STEPS: usize = 256;
const MAX_TOTAL_STEPS: usize = 1 << 16;
const MAX_VALUES: usize = 1024;
const MAX_TOTAL_VALUES: usize = 1 << 16;
const MAX_GLOBS: usize = 1 << 12;
const MAX_PATTERNS: usize = 1 << 12;
const MAX_PATELTS: usize = 256;
const MAX_OTHER: usize = 1 << 12;
const MAX_OTHER_BYTES: usize = 64 << 10;

/// What reading the configuration skipped and why.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Diagnostics {
    /// Configuration files read.
    pub files: usize,
    /// Includes naming nothing, without and with `ignore_missing`.
    pub missing: usize,
    pub missing_ignored: usize,
    /// Files and directories that could not be read.
    pub unreadable: usize,
    /// Links to nothing, and what is no regular file, is past 4 MiB, is not
    /// well-formed XML, or whose root is not `<fontconfig>`.
    pub malformed: usize,
    /// Includes deeper than [`MAX_DEPTH`].
    pub too_deep: usize,
    /// Includes of a file or directory already read, cycles among them.
    pub repeated: usize,
    /// `<match>` and `<alias>` elements skipped whole for a target, test,
    /// or test value discovery does not evaluate.
    pub skipped_matches: usize,
    /// Edits dropped for their property or values.
    pub skipped_edits: usize,
    /// Tests, edits, and other parts Fontconfig itself rejects (an invalid
    /// qualifier, comparison, mode, or a missing name), dropped as it
    /// drops them.
    pub invalid: usize,
    /// `<selectfont>` parts not read, and `<patelt>`s of properties
    /// discovery does not record or with values it does not read, which no
    /// face matches.
    pub skipped_selectors: usize,
    /// Every other element, by name.
    pub other: BTreeMap<String, usize>,
}

/// The configuration discovery applies.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Config {
    /// The `<dir>` directories, absolute, in document order.
    pub directories: Vec<PathBuf>,
    pub(crate) pattern_rules: Rules,
    pub(crate) font_rules: Rules,
    pub(crate) select: Select,
    /// Whether a path in it is relative to the current directory.
    pub(crate) relative: bool,
    pub diagnostics: Diagnostics,
}

/// Exact-string interner so repeated family names across Fontconfig rules
/// share one `Arc<str>` allocation.
#[derive(Default)]
struct Interner {
    map: HashMap<Arc<str>, u64, Seed>,
}

impl Interner {
    /// Interns `text` as a [`Name`]. O(length) expected.
    fn name(&mut self, text: &str) -> Name {
        if let Some((arc, &hash)) = self.map.get_key_value(text) {
            return Name::from_arc(Arc::clone(arc), hash);
        }
        let arc: Arc<str> = text.into();
        let hash = matching::name_hash(text);
        self.map.insert(Arc::clone(&arc), hash);
        Name::from_arc(arc, hash)
    }
}

/// Result of [`Config::load_cached`].
pub(super) struct LoadedConfig {
    pub config: Arc<Config>,
    /// Stamps of every touched path (present or missing).
    pub stamps: Vec<(PathBuf, Stamp)>,
    /// Cache file checksum when reused or written.
    pub sum: Option<u64>,
    /// `false` if any touched path failed to stamp for a reason other than absence.
    pub stamps_complete: bool,
}

impl Config {
    /// The configuration of the root file `root` and its include tree.
    /// O(b) for the b bytes of the files read.
    pub fn load(root: &Path, environment: &Environment) -> Config {
        Config::load_with(root, environment, &mut |_| {})
    }

    /// [`Config::load`], calling `watch` with the path of each file and
    /// directory before it looks there, whether there is one or not.
    pub(crate) fn load_with(
        root: &Path,
        environment: &Environment,
        watch: &mut dyn FnMut(&Path),
    ) -> Config {
        Config::load_stamped(root, environment, watch).0
    }

    /// [`Config::load_with`], also returning the stamp of every touched path
    /// and whether every touched path was stamped cleanly (for reuse in basis
    /// construction and configuration caching). O(b) for the b bytes of the
    /// files read.
    pub(super) fn load_stamped(
        root: &Path,
        environment: &Environment,
        watch: &mut dyn FnMut(&Path),
    ) -> (Config, Vec<(PathBuf, Stamp)>, bool) {
        let root = absolute(root);
        let mut loader = Loader {
            environment,
            watch,
            config_dir: root.parent().map(Path::to_owned).unwrap_or_default(),
            read: HashSet::new(),
            directories: HashSet::new(),
            intern: Interner::default(),
            buf: Vec::new(),
            text: String::new(),
            stamps: Vec::new(),
            stamps_complete: true,
            config: Config::default(),
        };
        if let Some(meta) = loader.stat(&root) {
            loader.file(&root, meta, 0);
        } else {
            loader.config.diagnostics.missing += 1;
        }
        loader.config.pattern_rules.compact();
        loader.config.font_rules.compact();
        (loader.config, loader.stamps, loader.stamps_complete)
    }

    /// The configuration of one document's text, includes not followed,
    /// its relative paths against `file`'s directory. O(b).
    pub fn parse(text: &str, file: &Path, environment: &Environment) -> Config {
        let mut loader = Loader {
            environment,
            watch: &mut |_| {},
            config_dir: file.parent().map(Path::to_owned).unwrap_or_default(),
            read: HashSet::new(),
            directories: HashSet::new(),
            intern: Interner::default(),
            buf: Vec::new(),
            text: String::new(),
            stamps: Vec::new(),
            stamps_complete: true,
            config: Config::default(),
        };
        loader.document(text, file, MAX_DEPTH);
        loader.config.pattern_rules.compact();
        loader.config.font_rules.compact();
        loader.config
    }

    /// Loads the configuration from `store` when no watcher is installing
    /// watches, the cached stamps include `absolute(root)` and still hold, and
    /// all are settled before `trusted`; else parses `root` from disk and
    /// writes the cache when settled and complete. O(s) stats on hit for s
    /// config paths, else O(b) for b XML bytes.
    pub(super) fn load_cached(
        root: &Path,
        environment: &Environment,
        store: Option<&Store>,
        trusted: i64,
        mut watches: Option<&mut Watches>,
    ) -> LoadedConfig {
        let effective = basis::effective_trusted(trusted);
        // Skip the cached payload when installing watches so a stale or crafted
        // cache cannot pollute inotify watches or open a check-then-watch race.
        if watches.is_none()
            && let Some(store) = store
            && let Ok(Some(stored)) = store.read(CONFIG, b"")
            && let Ok((config, stamps)) = decode_cached(stored.body())
        {
            let abs_root = absolute(root);
            let has_root = stamps.first().is_some_and(|(p, _)| p == &abs_root);
            let valid = has_root
                && stamps.iter().all(|(path, saved)| {
                    saved[1].max(saved[2]) <= effective
                        && (saved[0] < 0 || !scan::is_constant(saved[2]))
                        && basis::stamp(path) == Some(*saved)
                });
            if valid {
                return LoadedConfig {
                    config: Arc::new(config),
                    stamps,
                    sum: Some(stored.sum),
                    stamps_complete: true,
                };
            }
        }
        let mut watch = |path: &Path| {
            if let Some(watches) = &mut watches {
                watches.configuration(path);
            }
        };
        let (config, mut stamps, stamps_complete) =
            Config::load_stamped(root, environment, &mut watch);
        dedup_stamps(&mut stamps);
        let cacheable = stamps_complete
            && config.diagnostics.unreadable == 0
            && !config.relative
            && !stamps.is_empty()
            && stamps.iter().all(|(_, s)| {
                s[1].max(s[2]) <= effective && (s[0] < 0 || !scan::is_constant(s[2]))
            });
        let sum = if cacheable {
            store.and_then(|store| {
                let body = encode_cached(&config, &stamps)?;
                store.write(CONFIG, b"", &body).ok()
            })
        } else {
            None
        };
        LoadedConfig {
            config: Arc::new(config),
            stamps,
            sum,
            stamps_complete,
        }
    }

    /// Reads the cached configuration whose file checksum matches `expected`
    /// (already validated by a holding [`Basis`](super::basis::Basis)).
    /// O(b) for b cached bytes.
    pub(super) fn read_held(store: &Store, expected: u64) -> Option<Arc<Config>> {
        if expected == 0 {
            return None;
        }
        let stored = store.read(CONFIG, b"").ok()??;
        if stored.sum != expected {
            return None;
        }
        let (config, _) = decode_cached(stored.body()).ok()?;
        Some(Arc::new(config))
    }
}

/// Deduplicates `stamps` by path, keeping the first occurrence. O(s) expected.
fn dedup_stamps(stamps: &mut Vec<(PathBuf, Stamp)>) {
    let mut seen: HashSet<PathBuf, Seed> =
        HashSet::with_capacity_and_hasher(stamps.len(), Seed::default());
    stamps.retain(|(path, _)| seen.insert(path.clone()));
}

/// `path` made absolute against the current directory, and [`clean`].
/// O(length).
pub(crate) fn absolute(path: &Path) -> PathBuf {
    let cwd = || std::env::current_dir().ok();
    match path.is_relative().then(cwd).flatten() {
        Some(cwd) => clean(&cwd.join(path)),
        None => clean(path),
    }
}

/// `path` without `.` and `..` components, taken out lexically, as
/// Fontconfig cleans one. O(length).
fn clean(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// `text` with a leading `~` replaced by the home directory; `None` when it
/// uses a home there is not. O(length).
fn expand_home(text: &str, home: Option<&Path>) -> Option<PathBuf> {
    match text.strip_prefix('~') {
        Some(rest) => {
            let mut joined = home?.as_os_str().to_owned();
            joined.push(rest);
            Some(PathBuf::from(joined))
        }
        None => Some(PathBuf::from(text)),
    }
}

/// The boolean that `text` writes, `true` or `false` in `fonts-conf(5)`, by
/// its first letter in any case, as Fontconfig reads one: `t`, `y`, or `1`,
/// or `on`, and `f`, `n`, or `0`, or `of`; `None` for another. Blanks before
/// it are skipped, where Fontconfig 2.18.4 warns and reads `false`. O(b)
/// for b blanks.
fn boolean(text: &str) -> Option<bool> {
    let word = text.trim_ascii_start().as_bytes();
    let letter = |at: usize| word.get(at).map(u8::to_ascii_lowercase);
    match (letter(0)?, letter(1)) {
        (b't' | b'y' | b'1', _) | (b'o', Some(b'n')) => Some(true),
        (b'f' | b'n' | b'0', _) | (b'o', Some(b'f')) => Some(false),
        _ => None,
    }
}

/// The value of Fontconfig constant `name` (`fonts-conf(5)`, `<const>`).
fn constant(name: &str) -> Option<f64> {
    Some(match name {
        "thin" => 0.0,
        "extralight" | "ultralight" => 40.0,
        "light" => 50.0,
        "demilight" | "semilight" => 55.0,
        "book" => 75.0,
        "regular" | "normal" => 80.0,
        "medium" => 100.0,
        "demibold" | "semibold" => 180.0,
        "bold" => 200.0,
        "extrabold" | "ultrabold" => 205.0,
        "black" | "heavy" => 210.0,
        "extrablack" | "ultrablack" => 215.0,
        "roman" => 0.0,
        "italic" => 100.0,
        "oblique" => 110.0,
        "ultracondensed" => 50.0,
        "extracondensed" => 63.0,
        "condensed" => 75.0,
        "semicondensed" => 87.0,
        "semiexpanded" => 113.0,
        "expanded" => 125.0,
        "extraexpanded" => 150.0,
        "ultraexpanded" => 200.0,
        "proportional" => 0.0,
        "dual" => 90.0,
        "mono" => 100.0,
        "charcell" => 110.0,
        "hintnone" => 0.0,
        "hintslight" => 1.0,
        "hintmedium" => 2.0,
        "hintfull" => 3.0,
        _ => return None,
    })
}

/// Which rules a `<match>` joins.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Pattern,
    Font,
}

/// A parsed top-level directive buffered until its XML document finishes
/// well-formed, so a malformed document counts for nothing.
enum DocItem {
    Dir {
        prefix: DirPrefix,
        content: String,
    },
    Include {
        xdg: bool,
        ignore_missing: bool,
        content: String,
    },
    PatternRule(Rule),
    FontRule(Rule),
    Glob {
        accept: bool,
        content: String,
    },
    Pattern {
        accept: bool,
        pattern: FontPattern,
    },
    Other(String),
}

#[derive(Clone, Copy)]
enum DirPrefix {
    Default,
    Xdg,
    Relative,
}

#[derive(Default)]
struct DocDelta {
    items: Vec<DocItem>,
    skipped_matches: usize,
    skipped_edits: usize,
    invalid: usize,
    skipped_selectors: usize,
}

/// Advances `reader` past the matching `Event::End` of the current open
/// element. O(bytes skipped).
fn skip_element(reader: &mut XmlReader<'_>) -> Result<(), xml::Error> {
    let mut depth = 1usize;
    while depth > 0 {
        match reader.event()? {
            Event::Start(..) => depth += 1,
            Event::End => depth -= 1,
            Event::Text(_) => {}
        }
    }
    Ok(())
}

/// Reads direct text children of the current open element into `out`, skipping
/// any nested child elements. O(bytes read).
fn read_text(reader: &mut XmlReader<'_>, out: &mut String) -> Result<(), xml::Error> {
    out.clear();
    let mut depth = 0usize;
    loop {
        match reader.event()? {
            Event::Start(..) => depth += 1,
            Event::End => {
                if depth == 0 {
                    return Ok(());
                }
                depth -= 1;
            }
            Event::Text(text) => {
                if depth == 0 {
                    out.push_str(&text);
                }
            }
        }
    }
}

/// Parses a value element whose start tag `name` was just consumed. O(bytes).
fn parse_value(
    reader: &mut XmlReader<'_>,
    name: &str,
    intern: &mut Interner,
    text: &mut String,
) -> Result<Option<Value>, xml::Error> {
    match name {
        "string" => {
            read_text(reader, text)?;
            Ok(Some(Value::String(intern.name(text))))
        }
        "int" | "double" => {
            read_text(reader, text)?;
            Ok(text.trim().parse().ok().map(Value::Number))
        }
        "bool" => {
            read_text(reader, text)?;
            Ok(boolean(text).map(Value::Bool))
        }
        "const" => {
            read_text(reader, text)?;
            Ok(constant(text.trim()).map(Value::Number))
        }
        _ => {
            skip_element(reader)?;
            Ok(None)
        }
    }
}

/// Parses a `<range>` element whose start tag was just consumed. O(bytes).
fn parse_range(
    reader: &mut XmlReader<'_>,
    intern: &mut Interner,
    text: &mut String,
) -> Result<Option<Value>, xml::Error> {
    let mut count = 0usize;
    let mut ends = [None, None];
    let mut bad = false;
    loop {
        match reader.event()? {
            Event::Start(child, _) => {
                let v = parse_value(reader, child, intern, text)?;
                if count < 2 {
                    ends[count] = v;
                } else {
                    bad = true;
                }
                count += 1;
            }
            Event::End => break,
            Event::Text(_) => {}
        }
    }
    if bad || count != 2 {
        return Ok(None);
    }
    Ok(match (ends[0].take(), ends[1].take()) {
        (Some(Value::Number(low)), Some(Value::Number(high))) if low <= high => {
            Some(Value::Range(low, high))
        }
        _ => None,
    })
}

/// A parsed test: kept, dropped as Fontconfig drops it, or one discovery
/// does not evaluate, which skips its whole rule.
enum Parsed<T> {
    Kept(T),
    Dropped,
    Unsupported,
}

/// Parsed header of a `<test>` element, extracted before advancing `reader`.
enum TestHead {
    Keep {
        request: bool,
        qual: Qual,
        property: TestProperty,
        compare: Compare,
        ignore_blanks: bool,
    },
    Drop,
    Unsupported,
}

/// Decodes `<test>` attributes before advancing `reader`. O(attributes).
fn test_head(attrs: &[Attribute<'_>], target: Target) -> TestHead {
    let attr = |name: &str| xml::attribute(attrs, name);
    let request = match (attr("target"), target) {
        (None | Some("default"), _) | (Some("pattern"), Target::Pattern) => false,
        (Some("pattern"), Target::Font) => true,
        (Some("font"), Target::Font) => false,
        (Some("font" | "scan"), _) => return TestHead::Unsupported,
        (Some(_), _) => return TestHead::Drop,
    };
    let qual = match attr("qual") {
        None | Some("any") => Qual::Any,
        Some("all") => Qual::All,
        Some("first") => Qual::First,
        Some("not_first") => Qual::NotFirst,
        Some(_) => return TestHead::Drop,
    };
    let property = match attr("name") {
        Some("family") => TestProperty::Family,
        Some("weight") => TestProperty::Weight,
        Some("size") => TestProperty::Size,
        Some(_) => return TestHead::Unsupported,
        None => return TestHead::Drop,
    };
    let compare = match attr("compare") {
        None | Some("eq") => Compare::Eq,
        Some("not_eq") => Compare::NotEq,
        Some("less") => Compare::Less,
        Some("less_eq") => Compare::LessEq,
        Some("more") => Compare::More,
        Some("more_eq") => Compare::MoreEq,
        Some("contains") => Compare::Contains,
        Some("not_contains") => Compare::NotContains,
        Some(_) => return TestHead::Drop,
    };
    let ignore_blanks = attr("ignore-blanks").and_then(boolean).unwrap_or(false);
    TestHead::Keep {
        request,
        qual,
        property,
        compare,
        ignore_blanks,
    }
}

/// Parses a `<test>` element's children given its decoded `head`. O(its bytes).
fn parse_test(
    reader: &mut XmlReader<'_>,
    head: TestHead,
    intern: &mut Interner,
    text: &mut String,
) -> Result<Parsed<Test>, xml::Error> {
    let TestHead::Keep {
        request,
        qual,
        property,
        compare,
        ignore_blanks,
    } = head
    else {
        skip_element(reader)?;
        return Ok(match head {
            TestHead::Drop => Parsed::Dropped,
            _ => Parsed::Unsupported,
        });
    };
    let mut values = Vec::new();
    let mut unsupported = false;
    loop {
        match reader.event()? {
            Event::Start(child, _) => {
                if unsupported {
                    skip_element(reader)?;
                } else {
                    match parse_value(reader, child, intern, text)? {
                        Some(v) => values.push(v),
                        None => unsupported = true,
                    }
                }
            }
            Event::End => break,
            Event::Text(_) => {}
        }
    }
    if unsupported {
        return Ok(Parsed::Unsupported);
    }
    if values.is_empty() {
        return Ok(Parsed::Dropped);
    }
    Ok(Parsed::Kept(Test {
        request,
        qual,
        property,
        compare,
        ignore_blanks,
        values,
    }))
}

/// Parsed header of an `<edit>` element, extracted before advancing `reader`.
enum EditHead {
    Keep { kind: u8, mode: Mode },
    Invalid,
    Skipped,
}

/// Decodes `<edit>` attributes before advancing `reader`. O(attributes).
fn edit_head(attrs: &[Attribute<'_>], target: Target) -> EditHead {
    let attr = |name: &str| xml::attribute(attrs, name);
    let Some(property) = attr("name") else {
        return EditHead::Invalid;
    };
    let kind = match (property, target) {
        ("family", Target::Pattern) => 0u8,
        ("hintstyle", _) => 1,
        ("embeddedbitmap", _) => 2,
        _ => return EditHead::Skipped,
    };
    let mode = match attr("mode") {
        None | Some("assign") => Mode::Assign,
        Some("assign_replace") => Mode::AssignReplace,
        Some("prepend") => Mode::Prepend,
        Some("prepend_first") => Mode::PrependFirst,
        Some("append") => Mode::Append,
        Some("append_last") => Mode::AppendLast,
        Some("delete") => Mode::Delete,
        Some("delete_all") => Mode::DeleteAll,
        Some(_) => return EditHead::Invalid,
    };
    EditHead::Keep { kind, mode }
}

/// Parses an `<edit>` element's children given its decoded `head`. O(its bytes).
fn parse_edit(
    reader: &mut XmlReader<'_>,
    head: EditHead,
    intern: &mut Interner,
    text: &mut String,
    delta: &mut DocDelta,
) -> Result<Option<Edit>, xml::Error> {
    let EditHead::Keep { kind, mode } = head else {
        skip_element(reader)?;
        match head {
            EditHead::Invalid => delta.invalid += 1,
            _ => delta.skipped_edits += 1,
        }
        return Ok(None);
    };
    let deletes = matches!(mode, Mode::Delete | Mode::DeleteAll);
    if deletes {
        skip_element(reader)?;
        return Ok(Some(match kind {
            0 => Edit::Family(mode, Vec::new()),
            1 => Edit::HintStyle(mode, Vec::new()),
            _ => Edit::EmbeddedBitmap(mode, Vec::new()),
        }));
    }
    let mut names = Vec::new();
    let mut styles = Vec::new();
    let mut bools = Vec::new();
    let mut ok = true;
    loop {
        match reader.event()? {
            Event::Start(child, _) => {
                if !ok {
                    skip_element(reader)?;
                    continue;
                }
                match (kind, parse_value(reader, child, intern, text)?) {
                    (0, Some(Value::String(name))) => names.push(name),
                    (1, Some(Value::Number(style))) => styles.push(style),
                    (2, Some(Value::Bool(b))) => bools.push(b),
                    _ => ok = false,
                }
            }
            Event::End => break,
            Event::Text(_) => {}
        }
    }
    if !ok {
        delta.skipped_edits += 1;
        return Ok(None);
    }
    Ok(Some(match kind {
        0 => Edit::Family(mode, names),
        1 => Edit::HintStyle(mode, styles),
        _ => Edit::EmbeddedBitmap(mode, bools),
    }))
}

/// Parses an `<alias>` element whose start tag was just consumed. O(its bytes).
fn parse_alias(
    reader: &mut XmlReader<'_>,
    intern: &mut Interner,
    text: &mut String,
    delta: &mut DocDelta,
) -> Result<(), xml::Error> {
    let mut tests = Vec::new();
    let mut families = Vec::new();
    let mut kinds: [Option<Step>; 3] = [None, None, None];
    loop {
        let (mode, kind) = match reader.event()? {
            Event::End => break,
            Event::Text(_) => continue,
            Event::Start("family", _) => {
                read_text(reader, text)?;
                families.push(Value::String(intern.name(text)));
                continue;
            }
            Event::Start("test", attrs) => {
                let head = test_head(attrs, Target::Pattern);
                match parse_test(reader, head, intern, text)? {
                    Parsed::Kept(test) => tests.push(Step::Test(test)),
                    Parsed::Dropped => delta.invalid += 1,
                    Parsed::Unsupported => {
                        delta.skipped_matches += 1;
                        skip_element(reader)?;
                        return Ok(());
                    }
                }
                continue;
            }
            Event::Start("prefer", _) => (Mode::Prepend, 0),
            Event::Start("accept", _) => (Mode::Append, 1),
            Event::Start("default", _) => (Mode::AppendLast, 2),
            Event::Start(other, _) => {
                let other = other.to_owned();
                skip_element(reader)?;
                delta.items.push(DocItem::Other(other));
                continue;
            }
        };
        let mut names = Vec::new();
        loop {
            match reader.event()? {
                Event::Start("family", _) => {
                    read_text(reader, text)?;
                    if kinds[kind].is_none() {
                        names.push(intern.name(text));
                    }
                }
                Event::Start(..) => skip_element(reader)?,
                Event::End => break,
                Event::Text(_) => {}
            }
        }
        if !names.is_empty() && kinds[kind].is_none() {
            kinds[kind] = Some(Step::Edit(Edit::Family(mode, names)));
        }
    }
    let edits: Vec<Step> = kinds.into_iter().flatten().collect();
    if families.is_empty() {
        delta.invalid += 1;
        return Ok(());
    }
    if edits.is_empty() {
        return Ok(());
    }
    tests.push(Step::Test(Test {
        request: false,
        qual: Qual::Any,
        property: TestProperty::Family,
        compare: Compare::Eq,
        ignore_blanks: true,
        values: families,
    }));
    tests.extend(edits);
    delta
        .items
        .push(DocItem::PatternRule(Rule { steps: tests }));
    Ok(())
}

/// Decoded `<match target="...">`.
enum MatchTarget {
    Keep(Target),
    Scan,
    Invalid,
}

/// Parses a `<match>` element whose start tag was just consumed. O(its bytes).
fn parse_match(
    reader: &mut XmlReader<'_>,
    target: MatchTarget,
    intern: &mut Interner,
    text: &mut String,
    delta: &mut DocDelta,
) -> Result<(), xml::Error> {
    let target = match target {
        MatchTarget::Keep(target) => target,
        MatchTarget::Scan => {
            delta.skipped_matches += 1;
            skip_element(reader)?;
            return Ok(());
        }
        MatchTarget::Invalid => {
            delta.invalid += 1;
            skip_element(reader)?;
            return Ok(());
        }
    };
    let mut steps = Vec::new();
    let mut has_edit = false;
    loop {
        match reader.event()? {
            Event::End => break,
            Event::Text(_) => {}
            Event::Start("test", attrs) => {
                let head = test_head(attrs, target);
                match parse_test(reader, head, intern, text)? {
                    Parsed::Kept(test) => steps.push(Step::Test(test)),
                    Parsed::Dropped => delta.invalid += 1,
                    Parsed::Unsupported => {
                        delta.skipped_matches += 1;
                        skip_element(reader)?;
                        return Ok(());
                    }
                }
            }
            Event::Start("edit", attrs) => {
                let head = edit_head(attrs, target);
                if let Some(edit) = parse_edit(reader, head, intern, text, delta)? {
                    has_edit = true;
                    steps.push(Step::Edit(edit));
                }
            }
            Event::Start(other, _) => {
                let other = other.to_owned();
                skip_element(reader)?;
                delta.items.push(DocItem::Other(other));
            }
        }
    }
    if has_edit {
        let rule = Rule { steps };
        delta.items.push(match target {
            Target::Pattern => DocItem::PatternRule(rule),
            Target::Font => DocItem::FontRule(rule),
        });
    }
    Ok(())
}

/// Parses a `<selectfont>` element whose start tag was just consumed.
/// O(its bytes).
fn parse_selectfont(
    reader: &mut XmlReader<'_>,
    intern: &mut Interner,
    text: &mut String,
    delta: &mut DocDelta,
) -> Result<(), xml::Error> {
    loop {
        let accept = match reader.event()? {
            Event::End => break,
            Event::Text(_) => continue,
            Event::Start("acceptfont", _) => true,
            Event::Start("rejectfont", _) => false,
            Event::Start(..) => {
                skip_element(reader)?;
                delta.skipped_selectors += 1;
                continue;
            }
        };
        loop {
            match reader.event()? {
                Event::End => break,
                Event::Text(_) => {}
                Event::Start("glob", _) => {
                    read_text(reader, text)?;
                    delta.items.push(DocItem::Glob {
                        accept,
                        content: text.trim().to_owned(),
                    });
                }
                Event::Start("pattern", _) => {
                    let pattern = parse_pattern(reader, intern, text, delta)?;
                    delta.items.push(DocItem::Pattern { accept, pattern });
                }
                Event::Start(..) => {
                    skip_element(reader)?;
                    delta.skipped_selectors += 1;
                }
            }
        }
    }
    Ok(())
}

/// Parses a `<pattern>` of `<patelt>`s whose start tag was just consumed.
/// O(its bytes).
fn parse_pattern(
    reader: &mut XmlReader<'_>,
    intern: &mut Interner,
    text: &mut String,
    delta: &mut DocDelta,
) -> Result<FontPattern, xml::Error> {
    let mut pattern = FontPattern::default();
    loop {
        match reader.event()? {
            Event::End => break,
            Event::Text(_) => {}
            Event::Start("patelt", attrs) => {
                let property = match xml::attribute(attrs, "name") {
                    Some("family") => FontProperty::Family,
                    Some("style") => FontProperty::Style,
                    Some("weight") => FontProperty::Weight,
                    Some("width") => FontProperty::Width,
                    Some("slant") => FontProperty::Slant,
                    Some("color") => FontProperty::Color,
                    Some("variable") => FontProperty::Variable,
                    Some("scalable") => FontProperty::Scalable,
                    Some("outline") => FontProperty::Outline,
                    _ => FontProperty::Unknown,
                };
                let mut values = Vec::new();
                let mut unread = false;
                loop {
                    match reader.event()? {
                        Event::End => break,
                        Event::Text(_) => {}
                        Event::Start("const", _) => {
                            if let Some(v) = parse_value(reader, "const", intern, text)? {
                                values.push(v);
                            }
                        }
                        Event::Start("range", _) => match parse_range(reader, intern, text)? {
                            Some(v) => values.push(v),
                            None => {
                                unread = true;
                                values.push(Value::Unread);
                            }
                        },
                        Event::Start(
                            name @ ("string" | "int" | "double" | "bool" | "charset" | "langset"),
                            _,
                        ) => match parse_value(reader, name, intern, text)? {
                            Some(v) => values.push(v),
                            None => {
                                unread = true;
                                values.push(Value::Unread);
                            }
                        },
                        Event::Start(..) => skip_element(reader)?,
                    }
                }
                if property == FontProperty::Unknown || unread {
                    delta.skipped_selectors += 1;
                }
                pattern.elements.push((property, values));
            }
            Event::Start(..) => skip_element(reader)?,
        }
    }
    Ok(pattern)
}

/// Streams a single Fontconfig XML document into `DocDelta`. O(its bytes).
fn parse_document(
    text: &str,
    intern: &mut Interner,
    scratch: &mut String,
) -> Result<Option<DocDelta>, xml::Error> {
    let mut reader = XmlReader::new(text, usize::MAX)?;
    match reader.event()? {
        Event::Start("fontconfig", _) => {}
        _ => return Ok(None),
    }
    let mut delta = DocDelta::default();
    loop {
        match reader.event()? {
            Event::End => return Ok(Some(delta)),
            Event::Text(_) => {}
            Event::Start("dir", attrs) => {
                let prefix = match xml::attribute(attrs, "prefix") {
                    Some("xdg") => DirPrefix::Xdg,
                    Some("relative") => DirPrefix::Relative,
                    _ => DirPrefix::Default,
                };
                read_text(&mut reader, scratch)?;
                let content = scratch.trim();
                if !content.is_empty() {
                    delta.items.push(DocItem::Dir {
                        prefix,
                        content: content.to_owned(),
                    });
                }
            }
            Event::Start("include", attrs) => {
                let xdg = xml::attribute(attrs, "prefix") == Some("xdg");
                let ignore_missing = xml::attribute(attrs, "ignore_missing")
                    .and_then(boolean)
                    .unwrap_or(false);
                read_text(&mut reader, scratch)?;
                delta.items.push(DocItem::Include {
                    xdg,
                    ignore_missing,
                    content: scratch.trim().to_owned(),
                });
            }
            Event::Start("alias", _) => parse_alias(&mut reader, intern, scratch, &mut delta)?,
            Event::Start("match", attrs) => {
                let target = match xml::attribute(attrs, "target") {
                    None | Some("pattern") => MatchTarget::Keep(Target::Pattern),
                    Some("font") => MatchTarget::Keep(Target::Font),
                    Some("scan") => MatchTarget::Scan,
                    Some(_) => MatchTarget::Invalid,
                };
                parse_match(&mut reader, target, intern, scratch, &mut delta)?
            }
            Event::Start("selectfont", _) => {
                parse_selectfont(&mut reader, intern, scratch, &mut delta)?
            }
            Event::Start(other, _) => {
                let other = other.to_owned();
                skip_element(&mut reader)?;
                delta.items.push(DocItem::Other(other));
            }
        }
    }
}

struct Loader<'a> {
    environment: &'a Environment,
    /// Called with each path before the look there.
    watch: &'a mut dyn FnMut(&Path),
    /// Where relative includes are found.
    config_dir: PathBuf,
    /// `(dev, ino)` of the files and directories read, avoiding `canonicalize`.
    read: HashSet<(u64, u64)>,
    /// The `<dir>` directories so far.
    directories: HashSet<PathBuf>,
    /// Exact-string interner for family names.
    intern: Interner,
    /// Reusable file-reading byte buffer.
    buf: Vec<u8>,
    /// Reusable element-text buffer.
    text: String,
    /// Stamps of every path looked at (present or missing).
    stamps: Vec<(PathBuf, Stamp)>,
    /// `false` if any path failed to stamp for a reason other than absence.
    stamps_complete: bool,
    config: Config,
}

impl Loader<'_> {
    /// Watches `path`, stats it, and records its stamp (or missing stamp).
    /// O(path length).
    fn stat(&mut self, path: &Path) -> Option<Metadata> {
        (self.watch)(path);
        match fs::metadata(path) {
            Ok(meta) => {
                match basis::stamp_meta(&meta) {
                    Some(s) => self.stamps.push((path.to_owned(), s)),
                    None => self.stamps_complete = false,
                }
                Some(meta)
            }
            Err(error) => {
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) {
                    self.stamps.push((path.to_owned(), [-1, 0, 0]));
                } else {
                    self.stamps_complete = false;
                }
                None
            }
        }
    }

    /// Reads the file or directory at `path` (whose metadata is `meta`),
    /// `depth` includes below the root. O(its bytes and those of its includes),
    /// and O(e log e) for a directory of e entries.
    fn file(&mut self, path: &Path, meta: Metadata, depth: usize) {
        if !self.read.insert((meta.dev(), meta.ino())) {
            self.config.diagnostics.repeated += 1;
            return;
        }
        if meta.is_dir() {
            let entries = fs::read_dir(path).and_then(Iterator::collect::<io::Result<Vec<_>>>);
            let Ok(entries) = entries else {
                self.config.diagnostics.unreadable += 1;
                return;
            };
            let mut files: Vec<PathBuf> = entries
                .iter()
                .filter_map(|entry| {
                    let name = entry.file_name();
                    let bytes = name.as_encoded_bytes();
                    let wanted =
                        bytes.first().is_some_and(u8::is_ascii_digit) && bytes.ends_with(b".conf");
                    wanted.then(|| path.join(name))
                })
                .collect();
            files.sort();
            for file in files {
                match self.stat(&file) {
                    Some(child_meta) => self.file(&file, child_meta, depth),
                    None => self.config.diagnostics.malformed += 1,
                }
            }
            return;
        }
        if !meta.is_file() {
            #[cfg(test)]
            super::watch::tests::looked(path);
            self.config.diagnostics.malformed += 1;
            return;
        }
        // Only a regular file, so a FIFO or device cannot block or feed
        // the read without end, and never past the limit.
        self.buf.clear();
        let read = (|| -> io::Result<()> {
            let (file, _) = store::open_regular(path)?;
            file.take(MAX_FILE + 1).read_to_end(&mut self.buf)?;
            Ok(())
        })();
        #[cfg(test)]
        super::watch::tests::looked(path);
        if read.is_err() {
            self.config.diagnostics.unreadable += 1;
            return;
        }
        if self.buf.len() as u64 > MAX_FILE {
            self.config.diagnostics.malformed += 1;
            return;
        }
        // Temporarily take `buf` so recursive `<include>`s can reuse `self.buf`.
        let bytes = std::mem::take(&mut self.buf);
        match String::from_utf8(bytes) {
            Ok(text) => {
                self.document(&text, path, depth);
                let mut recycled = text.into_bytes();
                recycled.clear();
                if recycled.capacity() > self.buf.capacity() {
                    self.buf = recycled;
                }
            }
            Err(err) => {
                let mut recycled = err.into_bytes();
                recycled.clear();
                self.buf = recycled;
                self.config.diagnostics.malformed += 1;
            }
        }
    }

    /// Reads one document's elements, committing only if well-formed.
    /// O(its bytes and its includes').
    fn document(&mut self, text: &str, path: &Path, depth: usize) {
        let delta = match parse_document(text, &mut self.intern, &mut self.text) {
            Ok(Some(delta)) => delta,
            _ => {
                self.config.diagnostics.malformed += 1;
                return;
            }
        };
        let d = &mut self.config.diagnostics;
        d.files += 1;
        d.skipped_matches += delta.skipped_matches;
        d.skipped_edits += delta.skipped_edits;
        d.invalid += delta.invalid;
        d.skipped_selectors += delta.skipped_selectors;
        for item in delta.items {
            match item {
                DocItem::Dir { prefix, content } => self.dir(prefix, &content, path),
                DocItem::Include {
                    xdg,
                    ignore_missing,
                    content,
                } => self.include(xdg, ignore_missing, &content, depth),
                DocItem::PatternRule(rule) => self.config.pattern_rules.push(rule),
                DocItem::FontRule(rule) => self.config.font_rules.push(rule),
                DocItem::Glob { accept, content } => {
                    let Some(glob) = expand_home(&content, self.environment.home.as_deref()) else {
                        continue;
                    };
                    let glob = match glob.starts_with("..") {
                        true => {
                            self.config.relative = true;
                            absolute(&glob)
                        }
                        false => clean(&glob),
                    };
                    let glob = glob.to_string_lossy().into_owned();
                    let select = &mut self.config.select;
                    match accept {
                        true => select.accept_globs.push(glob),
                        false => select.reject_globs.push(glob),
                    }
                }
                DocItem::Pattern { accept, pattern } => {
                    let select = &mut self.config.select;
                    match accept {
                        true => select.accept_patterns.push(pattern),
                        false => select.reject_patterns.push(pattern),
                    }
                }
                DocItem::Other(name) => {
                    *self.config.diagnostics.other.entry(name).or_default() += 1;
                }
            }
        }
    }

    /// `<dir>`: one directory, or for `prefix="xdg"` one under each data
    /// directory, `$XDG_DATA_HOME` first, each added once. O(length × data
    /// directories).
    fn dir(&mut self, prefix: DirPrefix, content: &str, file: &Path) {
        let environment = self.environment;
        let bases: Vec<PathBuf> = match prefix {
            DirPrefix::Xdg => match &environment.data_home {
                Some(home) => std::iter::once(home)
                    .chain(&environment.data_dirs)
                    .map(|base| base.join(content))
                    .collect(),
                None => return,
            },
            DirPrefix::Relative => {
                let real = fs::canonicalize(file).unwrap_or_else(|_| file.to_owned());
                vec![real.parent().unwrap_or(Path::new("/")).join(content)]
            }
            DirPrefix::Default => vec![PathBuf::from(content)],
        };
        for base in bases {
            let text = base.to_string_lossy();
            if let Some(path) = expand_home(&text, environment.home.as_deref()) {
                self.config.relative |= path.is_relative();
                let path = absolute(&path);
                if self.directories.insert(path.clone()) {
                    self.config.directories.push(path);
                }
            }
        }
    }

    /// `<include>`: a file or directory, `depth` the includer's.
    fn include(&mut self, xdg: bool, ignore_missing: bool, content: &str, depth: usize) {
        let named = if xdg {
            match &self.environment.config_home {
                Some(home) => Some(home.join(content)),
                // Fontconfig ignores the element without a home.
                None => return,
            }
        } else if content.starts_with('~') {
            expand_home(content, self.environment.home.as_deref())
        } else {
            Some(self.config_dir.join(content))
        };
        let found = named
            .filter(|_| !content.is_empty())
            .and_then(|path| self.stat(&path).map(|meta| (path, meta)));
        let diagnostics = &mut self.config.diagnostics;
        let Some((path, meta)) = found else {
            if ignore_missing {
                diagnostics.missing_ignored += 1;
            } else {
                diagnostics.missing += 1;
            }
            return;
        };
        if depth + 1 > MAX_DEPTH {
            diagnostics.too_deep += 1;
            return;
        }
        self.file(&path, meta, depth + 1);
    }
}

/// String table builder for compact binary configuration encoding.
#[derive(Default)]
struct StringTable<'a> {
    map: HashMap<&'a str, u32, Seed>,
    list: Vec<&'a str>,
}

impl<'a> StringTable<'a> {
    /// Returns the deduplicated index of `s`, or `None` if bounds are exceeded.
    /// O(length) expected.
    fn intern(&mut self, s: &'a str) -> Option<u32> {
        if s.len() > MAX_STRING_BYTES {
            return None;
        }
        if let Some(&id) = self.map.get(s) {
            return Some(id);
        }
        if self.list.len() >= MAX_STRINGS {
            return None;
        }
        let id = u32::try_from(self.list.len()).ok()?;
        self.map.insert(s, id);
        self.list.push(s);
        Some(id)
    }
}

/// Checks that `path` satisfies [`store::is_path`] without embedded NUL bytes.
/// O(length).
fn valid_cache_path(path: &Path) -> bool {
    let bytes = path.as_os_str().as_bytes();
    store::is_path(bytes) && !bytes.contains(&0)
}

/// Encodes `config` and its `stamps` into a compact binary payload, returning
/// `None` if any value falls outside the bounds [`decode_cached`] enforces.
/// O(size).
fn encode_cached<'a>(config: &'a Config, stamps: &[(PathBuf, Stamp)]) -> Option<Vec<u8>> {
    if stamps.len() > MAX_STAMPS || config.directories.len() > MAX_DIRS {
        return None;
    }
    if stamps.iter().any(|(p, _)| !valid_cache_path(p))
        || config.directories.iter().any(|p| !valid_cache_path(p))
    {
        return None;
    }
    let mut strings = StringTable::default();
    let mut body = Writer::default();
    let mut total_steps = 0usize;
    let mut total_values = 0usize;

    let encode_value = |out: &mut Writer,
                        strings: &mut StringTable<'a>,
                        total_values: &mut usize,
                        v: &'a Value|
     -> Option<()> {
        *total_values = total_values.checked_add(1)?;
        if *total_values > MAX_TOTAL_VALUES {
            return None;
        }
        match v {
            Value::String(name) => {
                out.u8(0);
                out.u32(strings.intern(&name.text)?);
            }
            Value::Number(n) => {
                if !n.is_finite() {
                    return None;
                }
                out.u8(1);
                out.f64(*n);
            }
            Value::Bool(b) => {
                out.u8(2);
                out.u8(u8::from(*b));
            }
            Value::Range(lo, hi) => {
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return None;
                }
                out.u8(3);
                out.f64(*lo);
                out.f64(*hi);
            }
            Value::Unread => out.u8(4),
        }
        Some(())
    };

    let encode_mode = |mode: Mode| match mode {
        Mode::Assign => 0u8,
        Mode::AssignReplace => 1,
        Mode::Prepend => 2,
        Mode::PrependFirst => 3,
        Mode::Append => 4,
        Mode::AppendLast => 5,
        Mode::Delete => 6,
        Mode::DeleteAll => 7,
    };

    let encode_rules = |out: &mut Writer,
                        strings: &mut StringTable<'a>,
                        total_steps: &mut usize,
                        total_values: &mut usize,
                        rules: &'a Rules|
     -> Option<()> {
        let slice = rules.slice();
        if slice.len() > MAX_RULES {
            return None;
        }
        out.u32(slice.len() as u32);
        for rule in slice {
            if rule.steps.len() > MAX_STEPS {
                return None;
            }
            *total_steps = total_steps.checked_add(rule.steps.len())?;
            if *total_steps > MAX_TOTAL_STEPS {
                return None;
            }
            out.u32(rule.steps.len() as u32);
            for step in &rule.steps {
                match step {
                    Step::Test(t) => {
                        if t.values.len() > MAX_VALUES {
                            return None;
                        }
                        out.u8(0);
                        out.u8(u8::from(t.request) | (u8::from(t.ignore_blanks) << 1));
                        out.u8(match t.qual {
                            Qual::Any => 0,
                            Qual::All => 1,
                            Qual::First => 2,
                            Qual::NotFirst => 3,
                        });
                        out.u8(match t.property {
                            TestProperty::Family => 0,
                            TestProperty::Weight => 1,
                            TestProperty::Size => 2,
                        });
                        out.u8(match t.compare {
                            Compare::Eq => 0,
                            Compare::NotEq => 1,
                            Compare::Less => 2,
                            Compare::LessEq => 3,
                            Compare::More => 4,
                            Compare::MoreEq => 5,
                            Compare::Contains => 6,
                            Compare::NotContains => 7,
                        });
                        out.u32(t.values.len() as u32);
                        for v in &t.values {
                            encode_value(out, strings, total_values, v)?;
                        }
                    }
                    Step::Edit(Edit::Family(mode, names)) => {
                        if names.len() > MAX_VALUES {
                            return None;
                        }
                        *total_values = total_values.checked_add(names.len())?;
                        if *total_values > MAX_TOTAL_VALUES {
                            return None;
                        }
                        out.u8(1);
                        out.u8(encode_mode(*mode));
                        out.u32(names.len() as u32);
                        for name in names {
                            out.u32(strings.intern(&name.text)?);
                        }
                    }
                    Step::Edit(Edit::HintStyle(mode, values)) => {
                        if values.len() > MAX_VALUES {
                            return None;
                        }
                        *total_values = total_values.checked_add(values.len())?;
                        if *total_values > MAX_TOTAL_VALUES {
                            return None;
                        }
                        out.u8(2);
                        out.u8(encode_mode(*mode));
                        out.u32(values.len() as u32);
                        for &v in values {
                            if !v.is_finite() {
                                return None;
                            }
                            out.f64(v);
                        }
                    }
                    Step::Edit(Edit::EmbeddedBitmap(mode, values)) => {
                        if values.len() > MAX_VALUES {
                            return None;
                        }
                        *total_values = total_values.checked_add(values.len())?;
                        if *total_values > MAX_TOTAL_VALUES {
                            return None;
                        }
                        out.u8(3);
                        out.u8(encode_mode(*mode));
                        out.u32(values.len() as u32);
                        for &b in values {
                            out.u8(u8::from(b));
                        }
                    }
                }
            }
        }
        Some(())
    };

    // Directories.
    body.u32(config.directories.len() as u32);
    for dir in &config.directories {
        body.bytes(dir.as_os_str().as_bytes());
    }
    // Pattern and font rules.
    encode_rules(
        &mut body,
        &mut strings,
        &mut total_steps,
        &mut total_values,
        &config.pattern_rules,
    )?;
    encode_rules(
        &mut body,
        &mut strings,
        &mut total_steps,
        &mut total_values,
        &config.font_rules,
    )?;
    // Selectfont globs and patterns.
    for globs in [&config.select.accept_globs, &config.select.reject_globs] {
        if globs.len() > MAX_GLOBS {
            return None;
        }
        body.u32(globs.len() as u32);
        for g in globs {
            if g.len() > MAX_STRING_BYTES {
                return None;
            }
            body.bytes(g.as_bytes());
        }
    }
    for patterns in [
        &config.select.accept_patterns,
        &config.select.reject_patterns,
    ] {
        if patterns.len() > MAX_PATTERNS {
            return None;
        }
        body.u32(patterns.len() as u32);
        for pat in patterns {
            if pat.elements.len() > MAX_PATELTS {
                return None;
            }
            body.u32(pat.elements.len() as u32);
            for (prop, vals) in &pat.elements {
                if vals.len() > MAX_VALUES {
                    return None;
                }
                body.u8(match prop {
                    FontProperty::Family => 0,
                    FontProperty::Style => 1,
                    FontProperty::Weight => 2,
                    FontProperty::Width => 3,
                    FontProperty::Slant => 4,
                    FontProperty::Color => 5,
                    FontProperty::Variable => 6,
                    FontProperty::Outline => 7,
                    FontProperty::Scalable => 8,
                    FontProperty::Unknown => 9,
                });
                body.u32(vals.len() as u32);
                for v in vals {
                    encode_value(&mut body, &mut strings, &mut total_values, v)?;
                }
            }
        }
    }
    body.u8(u8::from(config.relative));
    let d = &config.diagnostics;
    for count in [
        d.files,
        d.missing,
        d.missing_ignored,
        d.unreadable,
        d.malformed,
        d.too_deep,
        d.repeated,
        d.skipped_matches,
        d.skipped_edits,
        d.invalid,
        d.skipped_selectors,
    ] {
        body.u32(u32::try_from(count).ok()?);
    }
    if d.other.len() > MAX_OTHER {
        return None;
    }
    let mut other_bytes = 0usize;
    body.u32(d.other.len() as u32);
    for (name, &count) in &d.other {
        other_bytes = other_bytes
            .checked_add(name.len())
            .filter(|&b| b <= MAX_OTHER_BYTES)?;
        body.u32(strings.intern(name)?);
        body.u32(u32::try_from(count).ok()?);
    }

    // Prefix with stamps and the deduplicated string table so decoding is one pass.
    let mut out = Writer(Vec::with_capacity(
        body.0.len() + stamps.len() * 64 + strings.list.len() * 24,
    ));
    out.u32(stamps.len() as u32);
    for (path, s) in stamps {
        out.bytes(path.as_os_str().as_bytes());
        for &word in s {
            out.i64(word);
        }
    }
    out.u32(strings.list.len() as u32);
    for s in &strings.list {
        out.bytes(s.as_bytes());
    }
    out.0.extend_from_slice(&body.0);
    (out.0.len() <= MAX_CONFIG_CACHE).then_some(out.0)
}

/// Decodes an untrusted cached configuration file, validating every count,
/// enum, path, float, string index, aggregate bound, and trailing byte.
/// O(bytes).
fn decode_cached(data: &[u8]) -> Result<(Config, Vec<(PathBuf, Stamp)>), Corrupt> {
    if data.len() > MAX_CONFIG_CACHE {
        return Err(Corrupt("config size"));
    }
    let mut r = BinReader::new(data);
    let stamp_count = r.count(4 + 24, MAX_STAMPS)?;
    let mut stamps = Vec::with_capacity(stamp_count);
    for _ in 0..stamp_count {
        let path = r.path()?.to_owned();
        let s = [r.i64()?, r.i64()?, r.i64()?];
        stamps.push((path, s));
    }
    let str_count = r.count(4, MAX_STRINGS)?;
    let mut names = Vec::with_capacity(str_count);
    for _ in 0..str_count {
        let bytes = r.bytes()?;
        if bytes.len() > MAX_STRING_BYTES {
            return Err(Corrupt("config string length"));
        }
        let s = std::str::from_utf8(bytes).map_err(|_| Corrupt("config string"))?;
        names.push(Name::new(s));
    }
    let get_name = |r: &mut BinReader<'_>| -> Result<Name, Corrupt> {
        let idx = r.u32()? as usize;
        names.get(idx).cloned().ok_or(Corrupt("string index"))
    };
    let mut total_steps = 0usize;
    let mut total_values = 0usize;
    let charge_values = |total: &mut usize, count: usize| -> Result<(), Corrupt> {
        *total = total
            .checked_add(count)
            .filter(|&n| n <= MAX_TOTAL_VALUES)
            .ok_or(Corrupt("total values"))?;
        Ok(())
    };
    let decode_value =
        |r: &mut BinReader<'_>, total_values: &mut usize| -> Result<Value, Corrupt> {
            charge_values(total_values, 1)?;
            match r.u8()? {
                0 => Ok(Value::String(get_name(r)?)),
                1 => {
                    let n = r.f64()?;
                    n.is_finite()
                        .then_some(Value::Number(n))
                        .ok_or(Corrupt("number"))
                }
                2 => match r.u8()? {
                    0 => Ok(Value::Bool(false)),
                    1 => Ok(Value::Bool(true)),
                    _ => Err(Corrupt("bool")),
                },
                3 => {
                    let (lo, hi) = (r.f64()?, r.f64()?);
                    (lo.is_finite() && hi.is_finite() && lo <= hi)
                        .then_some(Value::Range(lo, hi))
                        .ok_or(Corrupt("range"))
                }
                4 => Ok(Value::Unread),
                _ => Err(Corrupt("value")),
            }
        };
    let decode_mode = |byte: u8| -> Result<Mode, Corrupt> {
        Ok(match byte {
            0 => Mode::Assign,
            1 => Mode::AssignReplace,
            2 => Mode::Prepend,
            3 => Mode::PrependFirst,
            4 => Mode::Append,
            5 => Mode::AppendLast,
            6 => Mode::Delete,
            7 => Mode::DeleteAll,
            _ => return Err(Corrupt("mode")),
        })
    };
    let decode_rules = |r: &mut BinReader<'_>,
                        total_steps: &mut usize,
                        total_values: &mut usize|
     -> Result<Rules, Corrupt> {
        let rule_count = r.count(4, MAX_RULES)?;
        let mut rules = Rules::default();
        for _ in 0..rule_count {
            let step_count = r.count(2, MAX_STEPS)?;
            *total_steps = total_steps
                .checked_add(step_count)
                .filter(|&n| n <= MAX_TOTAL_STEPS)
                .ok_or(Corrupt("total steps"))?;
            let mut steps = Vec::with_capacity(step_count);
            for _ in 0..step_count {
                match r.u8()? {
                    0 => {
                        let flags = r.u8()?;
                        if flags > 3 {
                            return Err(Corrupt("test flags"));
                        }
                        let qual = match r.u8()? {
                            0 => Qual::Any,
                            1 => Qual::All,
                            2 => Qual::First,
                            3 => Qual::NotFirst,
                            _ => return Err(Corrupt("qual")),
                        };
                        let property = match r.u8()? {
                            0 => TestProperty::Family,
                            1 => TestProperty::Weight,
                            2 => TestProperty::Size,
                            _ => return Err(Corrupt("property")),
                        };
                        let compare = match r.u8()? {
                            0 => Compare::Eq,
                            1 => Compare::NotEq,
                            2 => Compare::Less,
                            3 => Compare::LessEq,
                            4 => Compare::More,
                            5 => Compare::MoreEq,
                            6 => Compare::Contains,
                            7 => Compare::NotContains,
                            _ => return Err(Corrupt("compare")),
                        };
                        let v_count = r.count(1, MAX_VALUES)?;
                        let mut values = Vec::with_capacity(v_count);
                        for _ in 0..v_count {
                            values.push(decode_value(r, total_values)?);
                        }
                        steps.push(Step::Test(Test {
                            request: flags & 1 != 0,
                            ignore_blanks: flags & 2 != 0,
                            qual,
                            property,
                            compare,
                            values,
                        }));
                    }
                    1 => {
                        let mode = decode_mode(r.u8()?)?;
                        let n_count = r.count(4, MAX_VALUES)?;
                        charge_values(total_values, n_count)?;
                        let mut list = Vec::with_capacity(n_count);
                        for _ in 0..n_count {
                            list.push(get_name(r)?);
                        }
                        steps.push(Step::Edit(Edit::Family(mode, list)));
                    }
                    2 => {
                        let mode = decode_mode(r.u8()?)?;
                        let v_count = r.count(8, MAX_VALUES)?;
                        charge_values(total_values, v_count)?;
                        let mut list = Vec::with_capacity(v_count);
                        for _ in 0..v_count {
                            let v = r.f64()?;
                            if !v.is_finite() {
                                return Err(Corrupt("hintstyle"));
                            }
                            list.push(v);
                        }
                        steps.push(Step::Edit(Edit::HintStyle(mode, list)));
                    }
                    3 => {
                        let mode = decode_mode(r.u8()?)?;
                        let v_count = r.count(1, MAX_VALUES)?;
                        charge_values(total_values, v_count)?;
                        let mut list = Vec::with_capacity(v_count);
                        for _ in 0..v_count {
                            list.push(match r.u8()? {
                                0 => false,
                                1 => true,
                                _ => return Err(Corrupt("bitmap")),
                            });
                        }
                        steps.push(Step::Edit(Edit::EmbeddedBitmap(mode, list)));
                    }
                    _ => return Err(Corrupt("step")),
                }
            }
            rules.push(Rule { steps });
        }
        rules.compact();
        Ok(rules)
    };

    let dir_count = r.count(4, MAX_DIRS)?;
    let mut directories = Vec::with_capacity(dir_count);
    for _ in 0..dir_count {
        directories.push(r.path()?.to_owned());
    }
    let pattern_rules = decode_rules(&mut r, &mut total_steps, &mut total_values)?;
    let font_rules = decode_rules(&mut r, &mut total_steps, &mut total_values)?;

    let decode_globs = |r: &mut BinReader<'_>| -> Result<Vec<String>, Corrupt> {
        let count = r.count(4, MAX_GLOBS)?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let bytes = r.bytes()?;
            if bytes.len() > MAX_STRING_BYTES {
                return Err(Corrupt("glob length"));
            }
            let s = std::str::from_utf8(bytes).map_err(|_| Corrupt("glob"))?;
            out.push(s.to_owned());
        }
        Ok(out)
    };
    let decode_patterns =
        |r: &mut BinReader<'_>, total_values: &mut usize| -> Result<Vec<FontPattern>, Corrupt> {
            let count = r.count(4, MAX_PATTERNS)?;
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let e_count = r.count(5, MAX_PATELTS)?;
                let mut elements = Vec::with_capacity(e_count);
                for _ in 0..e_count {
                    let property = match r.u8()? {
                        0 => FontProperty::Family,
                        1 => FontProperty::Style,
                        2 => FontProperty::Weight,
                        3 => FontProperty::Width,
                        4 => FontProperty::Slant,
                        5 => FontProperty::Color,
                        6 => FontProperty::Variable,
                        7 => FontProperty::Outline,
                        8 => FontProperty::Scalable,
                        9 => FontProperty::Unknown,
                        _ => return Err(Corrupt("font property")),
                    };
                    let v_count = r.count(1, MAX_VALUES)?;
                    let mut values = Vec::with_capacity(v_count);
                    for _ in 0..v_count {
                        values.push(decode_value(r, total_values)?);
                    }
                    elements.push((property, values));
                }
                out.push(FontPattern { elements });
            }
            Ok(out)
        };

    let select = Select {
        accept_globs: decode_globs(&mut r)?,
        reject_globs: decode_globs(&mut r)?,
        accept_patterns: decode_patterns(&mut r, &mut total_values)?,
        reject_patterns: decode_patterns(&mut r, &mut total_values)?,
    };
    let relative = match r.u8()? {
        0 => false,
        1 => true,
        _ => return Err(Corrupt("relative")),
    };
    let mut diagnostics = Diagnostics {
        files: r.u32()? as usize,
        missing: r.u32()? as usize,
        missing_ignored: r.u32()? as usize,
        unreadable: r.u32()? as usize,
        malformed: r.u32()? as usize,
        too_deep: r.u32()? as usize,
        repeated: r.u32()? as usize,
        skipped_matches: r.u32()? as usize,
        skipped_edits: r.u32()? as usize,
        invalid: r.u32()? as usize,
        skipped_selectors: r.u32()? as usize,
        other: BTreeMap::new(),
    };
    let other_count = r.count(8, MAX_OTHER)?;
    let mut other_bytes = 0usize;
    for _ in 0..other_count {
        let name = get_name(&mut r)?;
        let count = r.u32()? as usize;
        other_bytes = other_bytes
            .checked_add(name.text.len())
            .filter(|&b| b <= MAX_OTHER_BYTES)
            .ok_or(Corrupt("other bytes"))?;
        if diagnostics
            .other
            .insert(name.text.to_string(), count)
            .is_some()
        {
            return Err(Corrupt("duplicate other key"));
        }
    }
    if r.left() > 0 {
        return Err(Corrupt("trailing bytes"));
    }
    Ok((
        Config {
            directories,
            pattern_rules,
            font_rules,
            select,
            relative,
            diagnostics,
        },
        stamps,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::Options;

    #[test]
    fn config_cache_rejects_oversized_strings_and_other_amplification() {
        // String table entry past MAX_STRING_BYTES.
        let mut out = Writer::default();
        out.u32(0); // stamps
        out.u32(1); // str_count
        out.bytes(&vec![b'a'; MAX_STRING_BYTES + 1]);
        assert!(decode_cached(&out.0).is_err());

        // Total payload past MAX_CONFIG_CACHE.
        assert!(decode_cached(&vec![0u8; MAX_CONFIG_CACHE + 1]).is_err());

        // Duplicate key in diagnostics.other.
        let mut dup = Writer::default();
        dup.u32(0); // stamps
        dup.u32(1); // str_count
        dup.bytes(b"dup");
        dup.u32(0); // dirs
        dup.u32(0); // pattern_rules
        dup.u32(0); // font_rules
        dup.u32(0); // accept_globs
        dup.u32(0); // reject_globs
        dup.u32(0); // accept_patterns
        dup.u32(0); // reject_patterns
        dup.u8(0); // relative
        for _ in 0..11 {
            dup.u32(0);
        }
        dup.u32(2); // other_count
        dup.u32(0);
        dup.u32(1);
        dup.u32(0);
        dup.u32(2);
        assert!(decode_cached(&dup.0).is_err());

        // Total diagnostics.other key bytes past MAX_OTHER_BYTES.
        let count = (MAX_OTHER_BYTES / 1024) + 1;
        let mut big = Writer::default();
        big.u32(0); // stamps
        big.u32(count as u32);
        for i in 0..count {
            let mut name = format!("{i:04}");
            name.push_str(&"x".repeat(1020));
            big.bytes(name.as_bytes());
        }
        big.u32(0); // dirs
        big.u32(0); // pattern_rules
        big.u32(0); // font_rules
        big.u32(0); // accept_globs
        big.u32(0); // reject_globs
        big.u32(0); // accept_patterns
        big.u32(0); // reject_patterns
        big.u8(0); // relative
        for _ in 0..11 {
            big.u32(0);
        }
        big.u32(count as u32);
        for i in 0..count {
            big.u32(i as u32);
            big.u32(1);
        }
        assert!(decode_cached(&big.0).is_err());

        // encode_cached rejects non-path directories, non-finite floats, and
        // oversized strings so it never emits a payload decode_cached rejects.
        let mut bad_dir = Config::default();
        bad_dir.directories.push(PathBuf::from("relative/dir"));
        assert!(encode_cached(&bad_dir, &[]).is_none());

        let mut bad_num = Config::default();
        bad_num.pattern_rules.push(Rule {
            steps: vec![Step::Edit(Edit::HintStyle(Mode::Assign, vec![f64::NAN]))],
        });
        assert!(encode_cached(&bad_num, &[]).is_none());

        let mut bad_str = Config::default();
        bad_str
            .select
            .accept_globs
            .push("g".repeat(MAX_STRING_BYTES + 1));
        assert!(encode_cached(&bad_str, &[]).is_none());

        let mut bad_other = Config::default();
        for i in 0..count {
            let mut name = format!("{i:04}");
            name.push_str(&"x".repeat(1020));
            bad_other.diagnostics.other.insert(name, 1);
        }
        assert!(encode_cached(&bad_other, &[]).is_none());
    }

    #[test]
    fn config_cache_requires_root_stamp_and_skips_when_watching() {
        let dir = std::env::temp_dir().join(format!("faetype-cfg-root-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let root = dir.join("fonts.conf");
        let other = dir.join("other.conf");
        let cache_dir = dir.join("cache");
        fs::write(&root, "<fontconfig><dir>/tmp/root-dir</dir></fontconfig>").unwrap();
        fs::write(&other, "<fontconfig><dir>/tmp/other-dir</dir></fontconfig>").unwrap();

        let store = Store::new(&Options {
            config: Some(root.clone()),
            cache: Some(cache_dir),
            environment: Environment::default(),
            language: String::new(),
            map_installed: true,
        })
        .unwrap();

        // Write a valid cache whose stamp list only contains `other`, not `root`.
        let mut fake = Config::default();
        fake.directories.push(PathBuf::from("/tmp/other-dir"));
        let other_stamp = basis::stamp(&other).unwrap();
        let body = encode_cached(&fake, &[(other.clone(), other_stamp)]).unwrap();
        store.write(CONFIG, b"", &body).unwrap();

        let effective_now = i64::MAX / 2;
        let loaded = Config::load_cached(
            &root,
            &Environment::default(),
            Some(&store),
            effective_now,
            None,
        );
        assert!(loaded.stamps_complete);
        assert_eq!(
            loaded.config.directories,
            vec![PathBuf::from("/tmp/root-dir")]
        );
        assert_eq!(
            loaded.stamps.first().map(|(p, _)| p.as_path()),
            Some(root.as_path())
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

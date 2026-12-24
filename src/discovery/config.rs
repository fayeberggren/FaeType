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

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use super::matching::Name;
use super::rules::{
    Compare, Edit, FontPattern, FontProperty, Mode, Qual, Rule, Rules, Select, Step, Test,
    TestProperty, Value,
};
use super::{Environment, store};
use crate::xml::{self, Element, Node};

/// The deepest include below the root file.
pub const MAX_DEPTH: usize = 16;

/// The largest configuration file read: 4 MiB.
const MAX_FILE: u64 = 4 << 20;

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
        let root = absolute(root);
        let mut loader = Loader {
            environment,
            watch,
            config_dir: root.parent().map(Path::to_owned).unwrap_or_default(),
            read: HashSet::new(),
            directories: HashSet::new(),
            config: Config::default(),
        };
        if loader.exists(&root) {
            loader.file(&root, 0);
        } else {
            loader.config.diagnostics.missing += 1;
        }
        loader.config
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
            config: Config::default(),
        };
        loader.document(text, file, MAX_DEPTH);
        loader.config
    }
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

/// An element's text: its text children joined. O(length).
fn text(element: &Element) -> String {
    element
        .children
        .iter()
        .filter_map(|node| match node {
            Node::Text(text) => Some(&**text),
            Node::Element(_) => None,
        })
        .collect()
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

/// A value element, `None` for another expression. O(length).
fn value(element: &Element) -> Option<Value> {
    let content = text(element);
    match element.name {
        "string" => Some(Value::String(Name::new(&content))),
        "int" | "double" => content.trim().parse().ok().map(Value::Number),
        "bool" => boolean(&content).map(Value::Bool),
        "const" => constant(content.trim()).map(Value::Number),
        _ => None,
    }
}

/// The `<range>` of two numbers, the lower first; `None` for another.
/// O(length).
fn range(element: &Element) -> Option<Value> {
    let mut ends = element.elements().map(value);
    match (ends.next()??, ends.next()??, ends.next()) {
        (Value::Number(low), Value::Number(high), None) if low <= high => {
            Some(Value::Range(low, high))
        }
        _ => None,
    }
}

/// What `read` finds in each of `values`, `None` when one is no value or
/// not of its type. O(values).
fn typed<T>(
    values: impl Iterator<Item = Option<Value>>,
    read: impl Fn(Value) -> Option<T>,
) -> Option<Vec<T>> {
    values.map(|value| value.and_then(&read)).collect()
}

/// Which rules a `<match>` joins.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Pattern,
    Font,
}

struct Loader<'a> {
    environment: &'a Environment,
    /// Called with each path before the look there.
    watch: &'a mut dyn FnMut(&Path),
    /// Where relative includes are found.
    config_dir: PathBuf,
    /// The canonical paths of the files and directories read.
    read: HashSet<PathBuf>,
    /// The `<dir>` directories so far.
    directories: HashSet<PathBuf>,
    config: Config,
}

impl Loader<'_> {
    /// Whether there is a file or directory at `path`, from now on watched.
    fn exists(&mut self, path: &Path) -> bool {
        (self.watch)(path);
        fs::metadata(path).is_ok()
    }

    /// Reads the file or directory at `path`, `depth` includes below the
    /// root. O(its bytes and those of its includes), and O(e log e) for a
    /// directory of e entries.
    fn file(&mut self, path: &Path, depth: usize) {
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
        if !self.read.insert(canonical) {
            self.config.diagnostics.repeated += 1;
            return;
        }
        if path.is_dir() {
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
                (self.watch)(&file);
                self.file(&file, depth);
            }
            return;
        }
        // Only a regular file, so a FIFO or device cannot block or feed
        // the read without end, and never past the limit.
        let file = fs::metadata(path).is_ok_and(|meta| meta.is_file());
        let mut bytes = Vec::new();
        let read = file.then(|| {
            let (file, _) = store::open_regular(path)?;
            file.take(MAX_FILE + 1).read_to_end(&mut bytes)
        });
        #[cfg(test)]
        super::watch::tests::looked(path);
        if let Some(Err(_)) = read {
            self.config.diagnostics.unreadable += 1;
            return;
        }
        match String::from_utf8(bytes) {
            Ok(text) if file && text.len() as u64 <= MAX_FILE => self.document(&text, path, depth),
            _ => self.config.diagnostics.malformed += 1,
        }
    }

    /// Reads one document's elements. O(its bytes and its includes').
    fn document(&mut self, text: &str, path: &Path, depth: usize) {
        let root = match xml::parse(text) {
            Ok(root) if root.name == "fontconfig" => root,
            _ => {
                self.config.diagnostics.malformed += 1;
                return;
            }
        };
        self.config.diagnostics.files += 1;
        for element in root.elements() {
            match element.name {
                "dir" => self.dir(element, path),
                "include" => self.include(element, depth),
                "alias" => self.alias(element),
                "match" => self.matching(element),
                "selectfont" => self.selectfont(element),
                other => self.other(other),
            }
        }
    }

    /// Counts element `name` among the others. O(log k) for k names.
    fn other(&mut self, name: &str) {
        *self
            .config
            .diagnostics
            .other
            .entry(name.to_owned())
            .or_default() += 1;
    }

    /// `<dir>`: one directory, or for `prefix="xdg"` one under each data
    /// directory, `$XDG_DATA_HOME` first, each added once. O(length × data
    /// directories).
    fn dir(&mut self, element: &Element, file: &Path) {
        let content = text(element);
        let content = content.trim();
        if content.is_empty() {
            return;
        }
        let environment = self.environment;
        let bases: Vec<PathBuf> = match element.attribute("prefix") {
            Some("xdg") => match &environment.data_home {
                Some(home) => std::iter::once(home)
                    .chain(&environment.data_dirs)
                    .map(|base| base.join(content))
                    .collect(),
                None => return,
            },
            Some("relative") => {
                let real = fs::canonicalize(file).unwrap_or_else(|_| file.to_owned());
                vec![real.parent().unwrap_or(Path::new("/")).join(content)]
            }
            _ => vec![PathBuf::from(content)],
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
    fn include(&mut self, element: &Element, depth: usize) {
        let content = text(element);
        let content = content.trim();
        let ignore_missing = element
            .attribute("ignore_missing")
            .and_then(boolean)
            .unwrap_or(false);
        let named = if element.attribute("prefix") == Some("xdg") {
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
        let named = named.filter(|path| !content.is_empty() && self.exists(path));
        let diagnostics = &mut self.config.diagnostics;
        let Some(path) = named else {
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
        self.file(&path, depth + 1);
    }

    /// `<alias>`: a test of its families, then `prepend` of `<prefer>`,
    /// `append` of `<accept>`, and `append_last` of `<default>`, in that
    /// order and the first non-empty one of each kind, as Fontconfig takes
    /// them. O(children).
    fn alias(&mut self, element: &Element) {
        let mut tests = Vec::new();
        let mut families = Vec::new();
        // The `<prefer>`, `<accept>`, and `<default>` edits.
        let mut kinds: [Option<Step>; 3] = [None, None, None];
        for child in element.elements() {
            let (mode, kind) = match child.name {
                "family" => {
                    families.push(Value::String(Name::new(&text(child))));
                    continue;
                }
                "test" => {
                    match self.test(child, Target::Pattern) {
                        Parsed::Kept(test) => tests.push(Step::Test(test)),
                        Parsed::Dropped => {}
                        Parsed::Unsupported => {
                            self.config.diagnostics.skipped_matches += 1;
                            return;
                        }
                    }
                    continue;
                }
                "prefer" => (Mode::Prepend, 0),
                "accept" => (Mode::Append, 1),
                "default" => (Mode::AppendLast, 2),
                other => {
                    self.other(other);
                    continue;
                }
            };
            let names: Vec<Name> = child
                .elements()
                .filter(|family| family.name == "family")
                .map(|family| Name::new(&text(family)))
                .collect();
            if !names.is_empty() && kinds[kind].is_none() {
                kinds[kind] = Some(Step::Edit(Edit::Family(mode, names)));
            }
        }
        let edits: Vec<Step> = kinds.into_iter().flatten().collect();
        if families.is_empty() {
            self.config.diagnostics.invalid += 1;
            return;
        }
        if edits.is_empty() {
            return;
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
        self.config.pattern_rules.push(Rule { steps: tests });
    }

    /// `<match>`: its tests and edits in order, or nothing when a test is
    /// one discovery does not evaluate. O(its elements' bytes).
    fn matching(&mut self, element: &Element) {
        let target = match element.attribute("target") {
            None | Some("pattern") => Target::Pattern,
            Some("font") => Target::Font,
            Some("scan") => {
                self.config.diagnostics.skipped_matches += 1;
                return;
            }
            Some(_) => {
                self.config.diagnostics.invalid += 1;
                return;
            }
        };
        let mut steps = Vec::new();
        for child in element.elements() {
            match child.name {
                "test" => match self.test(child, target) {
                    Parsed::Kept(test) => steps.push(Step::Test(test)),
                    Parsed::Dropped => {}
                    Parsed::Unsupported => {
                        self.config.diagnostics.skipped_matches += 1;
                        return;
                    }
                },
                "edit" => {
                    if let Some(edit) = self.edit(child, target) {
                        steps.push(Step::Edit(edit));
                    }
                }
                other => self.other(other),
            }
        }
        if steps.iter().any(|step| matches!(step, Step::Edit(_))) {
            let rules = match target {
                Target::Pattern => &mut self.config.pattern_rules,
                Target::Font => &mut self.config.font_rules,
            };
            rules.push(Rule { steps });
        }
    }

    /// A `<test>`. O(its values' bytes).
    fn test(&mut self, element: &Element, target: Target) -> Parsed<Test> {
        let request = match (element.attribute("target"), target) {
            (None | Some("default"), _) | (Some("pattern"), Target::Pattern) => false,
            (Some("pattern"), Target::Font) => true,
            (Some("font"), Target::Font) => false,
            (Some("font" | "scan"), _) => return Parsed::Unsupported,
            (Some(_), _) => return self.dropped(),
        };
        let qual = match element.attribute("qual") {
            None | Some("any") => Qual::Any,
            Some("all") => Qual::All,
            Some("first") => Qual::First,
            Some("not_first") => Qual::NotFirst,
            Some(_) => return self.dropped(),
        };
        let property = match element.attribute("name") {
            Some("family") => TestProperty::Family,
            Some("weight") => TestProperty::Weight,
            Some("size") => TestProperty::Size,
            Some(_) => return Parsed::Unsupported,
            None => return self.dropped(),
        };
        let compare = match element.attribute("compare") {
            None | Some("eq") => Compare::Eq,
            Some("not_eq") => Compare::NotEq,
            Some("less") => Compare::Less,
            Some("less_eq") => Compare::LessEq,
            Some("more") => Compare::More,
            Some("more_eq") => Compare::MoreEq,
            Some("contains") => Compare::Contains,
            Some("not_contains") => Compare::NotContains,
            Some(_) => return self.dropped(),
        };
        let ignore_blanks = element
            .attribute("ignore-blanks")
            .and_then(boolean)
            .unwrap_or(false);
        let mut values = Vec::new();
        for child in element.elements() {
            match value(child) {
                Some(value) => values.push(value),
                None => return Parsed::Unsupported,
            }
        }
        if values.is_empty() {
            return self.dropped();
        }
        Parsed::Kept(Test {
            request,
            qual,
            property,
            compare,
            ignore_blanks,
            values,
        })
    }

    fn dropped<T>(&mut self) -> Parsed<T> {
        self.config.diagnostics.invalid += 1;
        Parsed::Dropped
    }

    /// An `<edit>`, `None` when dropped. O(its values' bytes).
    fn edit(&mut self, element: &Element, target: Target) -> Option<Edit> {
        let diagnostics = &mut self.config.diagnostics;
        let Some(property) = element.attribute("name") else {
            diagnostics.invalid += 1;
            return None;
        };
        let written = matches!(
            (property, target),
            ("family", Target::Pattern) | ("hintstyle" | "embeddedbitmap", _)
        );
        if !written {
            diagnostics.skipped_edits += 1;
            return None;
        }
        let mode = match element.attribute("mode") {
            None | Some("assign") => Mode::Assign,
            Some("assign_replace") => Mode::AssignReplace,
            Some("prepend") => Mode::Prepend,
            Some("prepend_first") => Mode::PrependFirst,
            Some("append") => Mode::Append,
            Some("append_last") => Mode::AppendLast,
            Some("delete") => Mode::Delete,
            Some("delete_all") => Mode::DeleteAll,
            Some(_) => {
                diagnostics.invalid += 1;
                return None;
            }
        };
        let deletes = matches!(mode, Mode::Delete | Mode::DeleteAll);
        let values = element.elements().filter(|_| !deletes).map(value);
        let edit = match property {
            "family" => typed(values, |value| match value {
                Value::String(name) => Some(name),
                _ => None,
            })
            .map(|names| Edit::Family(mode, names)),
            "hintstyle" => typed(values, |value| match value {
                Value::Number(style) => Some(style),
                _ => None,
            })
            .map(|styles| Edit::HintStyle(mode, styles)),
            _ => typed(values, |value| match value {
                Value::Bool(value) => Some(value),
                _ => None,
            })
            .map(|values| Edit::EmbeddedBitmap(mode, values)),
        };
        diagnostics.skipped_edits += usize::from(edit.is_none());
        edit
    }

    /// `<selectfont>`: its `<acceptfont>` and `<rejectfont>` globs and
    /// patterns. O(its elements' bytes).
    fn selectfont(&mut self, element: &Element) {
        for list in element.elements() {
            let accept = match list.name {
                "acceptfont" => true,
                "rejectfont" => false,
                _ => {
                    self.config.diagnostics.skipped_selectors += 1;
                    continue;
                }
            };
            for selector in list.elements() {
                match selector.name {
                    "glob" => {
                        // As Fontconfig takes it: `~` expanded, then
                        // cleaned. A path matches a glob whole, so
                        // `*.pcf.gz` matches in every directory, and only
                        // a glob that starts with `..` is relative to the
                        // current one.
                        let content = text(selector);
                        let Some(glob) =
                            expand_home(content.trim(), self.environment.home.as_deref())
                        else {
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
                    "pattern" => {
                        let pattern = self.pattern(selector);
                        let select = &mut self.config.select;
                        match accept {
                            true => select.accept_patterns.push(pattern),
                            false => select.reject_patterns.push(pattern),
                        }
                    }
                    _ => self.config.diagnostics.skipped_selectors += 1,
                }
            }
        }
    }

    /// A `<pattern>` of `<patelt>`s. O(its elements' bytes).
    fn pattern(&mut self, element: &Element) -> FontPattern {
        let mut pattern = FontPattern::default();
        for patelt in element.elements().filter(|e| e.name == "patelt") {
            let property = match patelt.attribute("name") {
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
            // As in Fontconfig, an unknown constant and an element that is no
            // value add none, and an element without values takes every face.
            let values: Vec<Value> = (patelt.elements())
                .filter_map(|element| {
                    let read = match element.name {
                        "const" => return value(element),
                        "range" => range(element),
                        "string" | "int" | "double" | "bool" | "charset" | "langset" => {
                            value(element)
                        }
                        _ => return None,
                    };
                    Some(read.unwrap_or(Value::Unread))
                })
                .collect();
            if property == FontProperty::Unknown || values.contains(&Value::Unread) {
                self.config.diagnostics.skipped_selectors += 1;
            }
            pattern.elements.push((property, values));
        }
        pattern
    }
}

/// A parsed test: kept, dropped as Fontconfig drops it, or one discovery
/// does not evaluate, which skips its whole rule.
enum Parsed<T> {
    Kept(T),
    Dropped,
    Unsupported,
}

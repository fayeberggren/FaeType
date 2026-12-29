//! The Fontconfig rules discovery applies (`fonts-conf(5)`): `<match>` and
//! `<alias>` edits of a pattern or a matched font, and `<selectfont>`'s font
//! filters.
//!
//! A rule is a list of tests and edits in document order, applied until a
//! test fails. With `all`, a test passes when every value of the property
//! compares with its own value, so also on a property the pattern lacks.
//! Otherwise a test takes the first of its values that a value of the
//! property compares with, and the first of the property's that does; with
//! `first` that must be the property's first value, and with `not_first`
//! another. The manual gives a test one value; of several, `all` takes the
//! last, as Fontconfig does, and the others any, where Fontconfig 2.18.4
//! passes the test only if the last compares. The first test of the family marks the family it took, the
//! first one under `all`, and the edits insert, replace, or delete there;
//! without a mark they act at the ends of the list, as they do once the
//! mark is deleted or the whole list replaced. Strings compare with Unicode
//! case folding, `ignore-blanks` also skipping spaces; numbers compare as
//! numbers; a string against a number is unequal and nothing else.
//!
//! Most rules start with a test that one family is there, and do nothing to
//! a pattern without it. [`Rules`] finds those by the family's name, so a
//! pattern costs what the rules of the names it holds do, not a test of
//! every rule.

use std::collections::HashMap;
use std::path::Path;

use super::matching::Name;
use super::record::{FaceRecord, Interval, NamedStyle};
use crate::lookup::Seed;
use crate::unicode::case;

/// A property a test reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TestProperty {
    Family,
    /// Fontconfig's weight scale: 80 regular, 200 bold.
    Weight,
    /// The size in points.
    Size,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    String(Name),
    Number(f64),
    Bool(bool),
    /// A `<patelt>`'s range, both ends included.
    Range(f64, f64),
    /// A `<patelt>`'s value that discovery does not read, which no face has.
    Unread,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Qual {
    Any,
    All,
    First,
    NotFirst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Compare {
    Eq,
    NotEq,
    Less,
    LessEq,
    More,
    MoreEq,
    Contains,
    NotContains,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Assign,
    AssignReplace,
    Prepend,
    PrependFirst,
    Append,
    AppendLast,
    Delete,
    DeleteAll,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Test {
    /// In a font rule, the test reads the request pattern rather than the
    /// font (`target="pattern"`).
    pub request: bool,
    pub qual: Qual,
    pub property: TestProperty,
    pub compare: Compare,
    pub ignore_blanks: bool,
    pub values: Vec<Value>,
}

/// An edit of the property it names, with its values.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Edit {
    Family(Mode, Vec<Name>),
    HintStyle(Mode, Vec<f64>),
    EmbeddedBitmap(Mode, Vec<bool>),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Step {
    Test(Test),
    Edit(Edit),
}

/// A `<match>`, or an `<alias>` as `fonts-conf(5)` describes it: a family
/// test, then `prepend`, `append`, and `append_last` edits.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Rule {
    pub steps: Vec<Step>,
}

/// A pattern's properties that rules read and write.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pattern {
    pub family: Vec<Name>,
    pub weight: Option<f64>,
    pub size: Option<f64>,
    pub hint_style: Vec<f64>,
    pub embedded_bitmap: Vec<bool>,
}

impl Test {
    /// Whether the test passes on `pattern`, and which of the property's
    /// values it takes, which under `all` may not be there.
    /// O(t × v) for t test values and v of the property, plus O(l) for each
    /// family of l bytes whose key is the test's, or, for `contains`, for
    /// each.
    fn passes(&self, pattern: &Pattern) -> Option<usize> {
        let number = |&left: &f64, right: &Value| self.compares_number(left, right);
        match self.property {
            TestProperty::Family => self.takes(&pattern.family, |left, right| {
                self.compares_name(left, right)
            }),
            TestProperty::Weight => self.takes(pattern.weight.as_slice(), number),
            TestProperty::Size => self.takes(pattern.size.as_slice(), number),
        }
    }

    /// Which of `lefts` the test takes: under `all` the first, if all
    /// compare with the last of the test's values; else the first that
    /// compares with the first value any does, if the qualifier allows its
    /// place. O(t × v) calls of `compares`.
    fn takes<T>(&self, lefts: &[T], compares: impl Fn(&T, &Value) -> bool) -> Option<usize> {
        let mut values = self.values.iter();
        if self.qual == Qual::All {
            let last = values.next_back()?;
            return (lefts.iter().all(|left| compares(left, last))).then_some(0);
        }
        let first = values.find_map(|right| lefts.iter().position(|left| compares(left, right)))?;
        let allowed = match self.qual {
            Qual::First => first == 0,
            Qual::NotFirst => first > 0,
            Qual::Any | Qual::All => true,
        };
        allowed.then_some(first)
    }

    /// Whether the family `left` compares with the test's `right`. O(1),
    /// or O(l) for names of l bytes with one key or for `contains`.
    fn compares_name(&self, left: &Name, right: &Value) -> bool {
        let Value::String(right) = right else {
            return self.negative();
        };
        // `ignore-blanks` applies to `eq` and `not_eq` only.
        let equal = || left == right && (self.ignore_blanks || folded(left, right, str::eq));
        let contains = || folded(left, right, |left, right| left.contains(right));
        match self.compare {
            Compare::Eq => equal(),
            Compare::NotEq => !equal(),
            Compare::Contains => contains(),
            Compare::NotContains => !contains(),
            _ => false,
        }
    }

    /// Whether the number `left` compares with the test's `right`. O(1).
    fn compares_number(&self, left: f64, right: &Value) -> bool {
        let &Value::Number(right) = right else {
            return self.negative();
        };
        match self.compare {
            Compare::Eq | Compare::Contains => left == right,
            Compare::NotEq | Compare::NotContains => left != right,
            Compare::Less => left < right,
            Compare::LessEq => left <= right,
            Compare::More => left > right,
            Compare::MoreEq => left >= right,
        }
    }

    /// Whether the comparison holds between values of two types. O(1).
    fn negative(&self) -> bool {
        matches!(self.compare, Compare::NotEq | Compare::NotContains)
    }

    /// Whether the test fails on every pattern without a family of its
    /// values. O(1).
    fn needs_family(&self) -> bool {
        self.property == TestProperty::Family
            && !self.request
            && self.compare == Compare::Eq
            && self.qual != Qual::All
    }
}

/// Whether `left` and `right` are one text or `compares` holds of their case
/// foldings, blanks kept. O(length), and as for `compares`. Kept out of line,
/// as the caller tells most names apart by their hashes.
#[inline(never)]
fn folded(left: &Name, right: &Name, compares: fn(&str, &str) -> bool) -> bool {
    left.text == right.text || compares(&case::fold(&left.text, ""), &case::fold(&right.text, ""))
}

/// Edits `list` as `fonts-conf(5)`'s table of modes states: at `mark`, or at
/// its ends without one; and where the mark's value lies after it, the first
/// of the values that `assign` puts in its place, `None` once it is gone.
/// O(v) for the list's v values, before and after.
fn splice<T>(
    list: &mut Vec<T>,
    mark: Option<usize>,
    mode: Mode,
    values: impl Iterator<Item = T>,
) -> Option<usize> {
    let all = 0..list.len();
    let end = all.end..all.end;
    let place = match (mode, mark) {
        (Mode::Assign | Mode::Delete, Some(at)) => at..at + 1,
        (Mode::Prepend, Some(at)) => at..at,
        (Mode::Append, Some(at)) => at + 1..at + 1,
        (Mode::Prepend | Mode::PrependFirst, _) => 0..0,
        (Mode::Append | Mode::AppendLast, _) => end,
        (Mode::Assign | Mode::AssignReplace | Mode::Delete | Mode::DeleteAll, _) => all.clone(),
    };
    let kept = list.len() - place.len();
    list.splice(place.clone(), values);
    let added = list.len() - kept;
    let at = mark?;
    if place.contains(&at) {
        (mode == Mode::Assign && added > 0).then_some(at)
    } else if place.start <= at {
        Some(at + added)
    } else {
        Some(at)
    }
}

impl Rule {
    /// Applies the steps to `pattern` until a test fails; `request` as for
    /// [`Rules::apply`]. Whether an edit was applied. O(as for
    /// [`Test::passes`]) for each test, and O(v) for each edit of a list of
    /// v values.
    fn run(&self, pattern: &mut Pattern, request: Option<&Pattern>) -> bool {
        let (mut mark, mut edited) = (None, false);
        for step in &self.steps {
            match step {
                Step::Test(test) => {
                    let read = request.filter(|_| test.request).unwrap_or(pattern);
                    let Some(at) = test.passes(read) else {
                        return edited;
                    };
                    let marks = test.property == TestProperty::Family && !test.request;
                    if marks && at < pattern.family.len() {
                        mark = mark.or(Some(at));
                    }
                    continue;
                }
                Step::Edit(Edit::Family(mode, names)) => {
                    mark = splice(&mut pattern.family, mark, *mode, names.iter().cloned());
                }
                Step::Edit(Edit::HintStyle(mode, styles)) => {
                    let styles = styles.iter().copied();
                    splice(&mut pattern.hint_style, None, *mode, styles);
                }
                Step::Edit(Edit::EmbeddedBitmap(mode, values)) => {
                    let values = values.iter().copied();
                    splice(&mut pattern.embedded_bitmap, None, *mode, values);
                }
            }
            edited = true;
        }
        edited
    }

    /// The names the rule's edits add. O(names).
    fn added(&self) -> impl Iterator<Item = &Name> {
        let names = self.steps.iter().map(|step| match step {
            Step::Edit(Edit::Family(_, names)) => names.as_slice(),
            _ => &[],
        });
        names.flatten()
    }
}

/// Rules in document order, and which of them a family name calls for.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Rules {
    rules: Vec<Rule>,
    /// By a name, the rules that do nothing to a pattern without it, or
    /// without one of several such names, by number.
    by_family: HashMap<Name, Vec<u32>, Seed>,
    /// The other rules.
    always: Vec<u32>,
    /// Whether any rule edits `hintstyle` or `embeddedbitmap`.
    rendering_edits: bool,
    /// Whether any rule has a test reading the request pattern.
    reads_request: bool,
    /// Whether any rule tests `family` on the target pattern.
    reads_family: bool,
}

impl Rules {
    /// Adds `rule` after the others. O(its steps and values) expected.
    pub fn push(&mut self, rule: Rule) {
        let number = self.rules.len() as u32;
        for step in &rule.steps {
            match step {
                Step::Test(test) => {
                    self.reads_request |= test.request;
                    if test.property == TestProperty::Family && !test.request {
                        self.reads_family = true;
                    }
                }
                Step::Edit(Edit::HintStyle(..) | Edit::EmbeddedBitmap(..)) => {
                    self.rendering_edits = true;
                }
                Step::Edit(Edit::Family(..)) => {}
            }
        }
        let mut tests = rule.steps.iter().map_while(|step| match step {
            Step::Test(test) => Some(test),
            Step::Edit(_) => None,
        });
        match tests.find(|test| test.needs_family()) {
            Some(test) => {
                for value in &test.values {
                    if let Value::String(name) = value {
                        let rules = self.by_family.entry(name.clone()).or_default();
                        rules.push(number);
                    }
                }
            }
            None => self.always.push(number),
        }
        self.rules.push(rule);
    }

    /// The rules in document order. O(1).
    pub fn slice(&self) -> &[Rule] {
        &self.rules
    }

    /// Releases excess capacity after loading. O(r + f) for r rules and f
    /// indexed family names.
    pub fn compact(&mut self) {
        self.rules.shrink_to_fit();
        self.always.shrink_to_fit();
        self.by_family.shrink_to_fit();
        for list in self.by_family.values_mut() {
            list.shrink_to_fit();
        }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn has_rendering_edits(&self) -> bool {
        self.rendering_edits
    }

    pub fn reads_request(&self) -> bool {
        self.reads_request
    }

    pub fn reads_family(&self) -> bool {
        self.reads_family
    }

    /// The number of rules.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Tries every rule on `pattern` in order. O(r × t) for r rules of cost
    /// t.
    #[cfg(test)]
    pub fn try_every(&self, pattern: &mut Pattern, request: Option<&Pattern>) {
        for rule in &self.rules {
            rule.run(pattern, request);
        }
    }

    /// Applies the rules to `pattern` in order; `request` is the edited
    /// request pattern for font rules, whose tests may read it. A rule that
    /// needs a family is due from when the pattern first holds it, and is
    /// passed over if its turn comes before, when its test would fail; so
    /// the edits are those of trying every rule. O(r / 64 + v + c × t)
    /// expected for r rules, v families the pattern ever holds, and c rules
    /// that are due, each with tests and edits of cost t ([`Rule::run`]).
    pub fn apply(&self, pattern: &mut Pattern, request: Option<&Pattern>) {
        if self.rules.is_empty() {
            return;
        }
        let words = self.rules.len().div_ceil(64);
        let mut stack = [0u64; 16];
        let mut heap = Vec::new();
        let due: &mut [u64] = if words <= stack.len() {
            &mut stack[..words]
        } else {
            heap.resize(words, 0);
            &mut heap
        };
        let needing = |name: &Name| self.by_family.get(name).into_iter().flatten();
        let mut any = false;
        let present = pattern.family.iter().flat_map(needing);
        for &rule in self.always.iter().chain(present) {
            let rule = rule as usize;
            due[rule / 64] |= 1 << (rule % 64);
            any = true;
        }
        if !any {
            return;
        }
        for word in 0..due.len() {
            while due[word] != 0 {
                let number = 64 * word + due[word].trailing_zeros() as usize;
                due[word] &= due[word] - 1;
                let rule = &self.rules[number];
                if rule.run(pattern, request) {
                    let added = rule.added().flat_map(needing);
                    for &later in added.filter(|&&later| later as usize > number) {
                        let later = later as usize;
                        due[later / 64] |= 1 << (later % 64);
                    }
                }
            }
        }
    }
}

/// `<selectfont>`'s filters: globs over file and directory paths, and
/// patterns over faces. An accepting filter overrides a rejecting one.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Select {
    pub accept_globs: Vec<String>,
    pub reject_globs: Vec<String>,
    pub accept_patterns: Vec<FontPattern>,
    pub reject_patterns: Vec<FontPattern>,
}

/// A `<pattern>`: each element names a face property and values, of which
/// the face must have every one.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FontPattern {
    pub elements: Vec<(FontProperty, Vec<Value>)>,
}

/// The face properties a `<patelt>` may name; `Unknown` for one discovery
/// does not record, which no face has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FontProperty {
    Family,
    Style,
    Weight,
    Width,
    Slant,
    Color,
    Variable,
    Outline,
    Scalable,
    Unknown,
}

impl Select {
    /// Whether a file or directory at `path` stays. O(g × n × m) for g
    /// globs of m bytes over a path of n bytes.
    pub fn accepts_path(&self, path: &Path) -> bool {
        if !self.filters_paths() {
            return true;
        }
        let path = path.as_os_str().as_encoded_bytes();
        let any = |globs: &[String]| globs.iter().any(|glob| glob_match(glob.as_bytes(), path));
        any(&self.accept_globs) || !any(&self.reject_globs)
    }

    /// Whether any path can be rejected: only a `<rejectfont>` glob
    /// rejects one. O(1).
    pub fn filters_paths(&self) -> bool {
        !self.reject_globs.is_empty()
    }

    /// Whether `face` stays: whether Fontconfig keeps anything it lists
    /// the face as. O(p × (v + i)) for the patterns' p elements and the
    /// face's v values and i named instances.
    pub fn accepts_face(&self, face: &FaceRecord) -> bool {
        if self.reject_patterns.is_empty() {
            return true;
        }
        let accepts = |listed: Listed| {
            let matches = |pattern| pattern_matches(pattern, face, listed);
            let rejected = self.reject_patterns.iter().any(matches);
            !rejected || self.accept_patterns.iter().any(matches)
        };
        accepts(Listed::Default)
            || face.axes.0 != 0 && accepts(Listed::Ranges)
            || (face.named_instances()).any(|instance| accepts(Listed::Named(instance)))
    }
}

/// What Fontconfig lists a face as: every face at its default values, and a
/// variable one also over its axes' ranges and as each named instance.
#[derive(Clone, Copy)]
enum Listed<'a> {
    Default,
    Ranges,
    Named(NamedStyle<'a>),
}

/// Fontconfig's weight of CSS weight `weight`: that of `thin` up to 100, of
/// `extrablack` from 1.000, and between them straight from each bend below
/// to the next, which gives what Fontconfig 2.18.4 converts every eighth of
/// a weight from 0 to 1.100 to. O(1).
pub(crate) fn fontconfig_weight(weight: f32) -> f64 {
    const BENDS: [(f64, f64); 9] = [
        (100.0, 0.0),
        (200.0, 40.0),
        (350.0, 55.0),
        (380.0, 75.0),
        (400.0, 80.0),
        (500.0, 100.0),
        (600.0, 180.0),
        (700.0, 200.0),
        (1000.0, 215.0),
    ];
    let weight = f64::from(weight);
    match BENDS.iter().position(|&(css, _)| weight < css) {
        Some(0) => 0.0,
        Some(next) => {
            let ((from, low), (to, high)) = (BENDS[next - 1], BENDS[next]);
            low + (weight - from) * (high - low) / (to - from)
        }
        None => 215.0,
    }
}

/// Fontconfig's width range of a face: a `wdth` axis's range as it is,
/// and a width class as Fontconfig's constant for it, which rounds CSS's
/// 62,5; 87,5; and 112,5 to 63, 87, and 113. O(1).
fn fontconfig_width(face: &FaceRecord) -> (f64, f64) {
    let width = |value: f32| match value {
        62.5 => 63.0,
        87.5 => 87.0,
        112.5 => 113.0,
        other => f64::from(other),
    };
    if face.axes.has(super::record::Axes::WDTH) {
        (f64::from(face.width.min), f64::from(face.width.max))
    } else {
        (width(face.width.min), width(face.width.max))
    }
}

/// Fontconfig's slant of a face: 0 roman, 100 italic, 110 oblique. O(1).
fn fontconfig_slant(face: &FaceRecord) -> Vec<f64> {
    let mut out = Vec::new();
    if face.italic.is_some_and(|i| i.contains(0.0)) || face.oblique.is_some_and(|o| o.contains(0.0))
    {
        out.push(0.0);
    }
    if face.italic.is_some_and(|i| i.max >= 1.0) {
        out.push(100.0);
    }
    if face.oblique.is_some_and(|o| o.min != 0.0 || o.max != 0.0) {
        out.push(110.0);
    }
    out
}

/// Whether `face`, `listed` so, has every element of `pattern`, as
/// Fontconfig's listing comparison finds it: strings equal ignoring case and
/// blanks, numbers and booleans equal, and a weight or width, or all of its
/// axis, inside a range. No number equals an axis's range, nor the default on
/// it, which records leave out. O(p × v).
fn pattern_matches(pattern: &FontPattern, face: &FaceRecord, listed: Listed) -> bool {
    let inside = |value: &Value, min: f64, max: f64| match *value {
        Value::Number(n) => min == n && max == n,
        Value::Range(low, high) => low <= min && max <= high,
        _ => false,
    };
    pattern.elements.iter().all(|(property, values)| {
        values.iter().all(|value| match (property, value) {
            (FontProperty::Family, Value::String(s)) => {
                face.family_names().any(|name| Name::new(name) == *s)
            }
            (FontProperty::Style, Value::String(s)) => {
                let names = match listed {
                    Listed::Default => [
                        face.typographic_subfamily(),
                        face.subfamily(),
                        face.wws_subfamily(),
                    ],
                    Listed::Ranges => [None; 3],
                    Listed::Named(instance) => [instance.name, None, None],
                };
                names
                    .into_iter()
                    .flatten()
                    .any(|name| Name::new(name) == *s)
            }
            (FontProperty::Weight, value) => {
                let weight = match listed {
                    Listed::Named(instance) => Interval::point(instance.weight),
                    _ => face.weight,
                };
                inside(
                    value,
                    fontconfig_weight(weight.min),
                    fontconfig_weight(weight.max),
                )
            }
            (FontProperty::Width, value) => {
                let (min, max) = match listed {
                    Listed::Named(instance) => {
                        (f64::from(instance.width), f64::from(instance.width))
                    }
                    _ => fontconfig_width(face),
                };
                inside(value, min, max)
            }
            (FontProperty::Slant, Value::Number(n)) => match listed {
                Listed::Named(instance) if instance.italic >= 1.0 => *n == 100.0,
                Listed::Named(instance) if instance.oblique != 0.0 => *n == 110.0,
                Listed::Named(_) => *n == 0.0,
                _ => fontconfig_slant(face).contains(n),
            },
            (FontProperty::Color, Value::Bool(b)) => face.color.any() == *b,
            (FontProperty::Variable, Value::Bool(b)) => matches!(listed, Listed::Ranges) == *b,
            // Fontconfig's `outline` is a scalable outline face; its
            // `scalable` also takes colour faces.
            (FontProperty::Outline, Value::Bool(b)) => face.outlines == *b,
            (FontProperty::Scalable, Value::Bool(b)) => (face.outlines || face.color.any()) == *b,
            _ => false,
        })
    })
}

/// Whether `text` matches the shell glob `glob`: `*` any run of bytes,
/// slashes included, `?` any one byte, other bytes themselves. By the
/// greedy two-pointer walk with one backtrack point, O(n × m) for n text
/// and m glob bytes.
pub(crate) fn glob_match(glob: &[u8], text: &[u8]) -> bool {
    let (mut g, mut t) = (0, 0);
    // The glob index after the last `*` and the text index it resumes at.
    let mut star: Option<(usize, usize)> = None;
    while t < text.len() {
        match glob.get(g) {
            Some(b'*') => {
                star = Some((g + 1, t));
                g += 1;
            }
            Some(&c) if c == b'?' || c == text[t] => {
                g += 1;
                t += 1;
            }
            _ => match star {
                Some((after, resume)) => {
                    g = after;
                    t = resume + 1;
                    star = Some((after, resume + 1));
                }
                None => return false,
            },
        }
    }
    glob[g..].iter().all(|&c| c == b'*')
}

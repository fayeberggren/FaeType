//! The Fontconfig rules discovery applies: `<match>` and `<alias>` edits of
//! a pattern or a matched font, and `<selectfont>`'s font filters, with
//! the semantics of Fontconfig's `FcConfigSubstituteWithPat`,
//! `FcConfigCompareValue`, `FcConfigAcceptFilename`, and
//! `FcConfigAcceptFont` (Fontconfig 2.15).
//!
//! A rule is a list of tests and edits in document order, applied until a
//! test fails. A test compares the property's values with its own under
//! its qualifier (`any`, `all`, `first`, `not_first`); a property the
//! pattern lacks passes an `all` test and fails the others. The first test
//! of a property marks the value it matched, and that property's edits
//! insert, replace, or delete there; without a mark they act at the ends of
//! the list. Strings compare with Unicode case folding, `ignore-blanks`
//! also skipping spaces; numbers compare as numbers; a string against a
//! number is unequal and nothing else.

use std::path::Path;

use super::record::FaceRecord;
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

/// A property an edit writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EditProperty {
    Family,
    HintStyle,
    EmbeddedBitmap,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    String(String),
    Number(f64),
    Bool(bool),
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
    /// Its values; any of them may match.
    pub values: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Edit {
    pub property: EditProperty,
    pub mode: Mode,
    pub values: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Step {
    Test(Test),
    Edit(Edit),
}

/// A `<match>`, or an `<alias>` as Fontconfig turns it into one: a family
/// test, then `prepend`, `append`, and `append_last` edits.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Rule {
    pub steps: Vec<Step>,
}

/// A pattern's properties that rules read and write.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Pattern {
    pub family: Vec<String>,
    pub weight: Option<f64>,
    pub size: Option<f64>,
    pub hint_style: Vec<f64>,
    pub embedded_bitmap: Vec<bool>,
}

impl Pattern {
    /// The values of `property` as test operands. O(v) for v values.
    fn values(&self, property: TestProperty) -> Vec<Value> {
        match property {
            TestProperty::Family => self.family.iter().cloned().map(Value::String).collect(),
            TestProperty::Weight => self.weight.map(Value::Number).into_iter().collect(),
            TestProperty::Size => self.size.map(Value::Number).into_iter().collect(),
        }
    }
}

/// Unicode case folding, without spaces when `ignore_blanks`. O(n).
fn fold(text: &str, ignore_blanks: bool) -> String {
    let folded = case::fold(text, "");
    if ignore_blanks {
        folded.chars().filter(|&c| c != ' ').collect()
    } else {
        folded
    }
}

/// `left` (the pattern's) compared with `right` (the test's). O(n) for
/// strings of n bytes, O(n × m) for `contains`.
fn compare(left: &Value, compare: Compare, right: &Value, ignore_blanks: bool) -> bool {
    match (left, right) {
        (Value::String(l), Value::String(r)) => {
            // `ignore-blanks` applies to `eq` and `not_eq` only.
            let blanks = ignore_blanks && matches!(compare, Compare::Eq | Compare::NotEq);
            let (l, r) = (fold(l, blanks), fold(r, blanks));
            match compare {
                Compare::Eq => l == r,
                Compare::NotEq => l != r,
                Compare::Contains => l.contains(&r),
                Compare::NotContains => !l.contains(&r),
                _ => false,
            }
        }
        (Value::Number(l), Value::Number(r)) => match compare {
            Compare::Eq | Compare::Contains => l == r,
            Compare::NotEq | Compare::NotContains => l != r,
            Compare::Less => l < r,
            Compare::LessEq => l <= r,
            Compare::More => l > r,
            Compare::MoreEq => l >= r,
        },
        // Without Fontconfig's "don't care" value, `less` and `more` never
        // hold between booleans.
        (Value::Bool(l), Value::Bool(r)) => match compare {
            Compare::Eq | Compare::Contains | Compare::LessEq | Compare::MoreEq => l == r,
            Compare::NotEq | Compare::NotContains => l != r,
            Compare::Less | Compare::More => false,
        },
        _ => matches!(compare, Compare::NotEq | Compare::NotContains),
    }
}

/// The index of the value of `values` that `test` marks, `None` when the
/// test fails: the first matching value, or for `all` the first value when
/// all match. O(v × t) comparisons for v values and t test values.
fn matched(test: &Test, values: &[Value]) -> Option<usize> {
    let mut found = None;
    for expected in &test.values {
        for (index, value) in values.iter().enumerate() {
            if compare(value, test.compare, expected, test.ignore_blanks) {
                found.get_or_insert(index);
                if test.qual != Qual::All {
                    break;
                }
            } else if test.qual == Qual::All {
                found = None;
                break;
            }
        }
    }
    match test.qual {
        Qual::First if found != Some(0) => None,
        Qual::NotFirst if found == Some(0) => None,
        _ => found,
    }
}

/// Applies `rules` to `pattern` in order; `request` is the edited request
/// pattern for font rules, whose tests may read it. O(r × (v × t + e))
/// for r rules, v values, t test values, and e edited values.
pub(crate) fn substitute(rules: &[Rule], pattern: &mut Pattern, request: Option<&Pattern>) {
    for rule in rules {
        // The marked family value.
        let mut mark: Option<usize> = None;
        for step in &rule.steps {
            match step {
                Step::Test(test) => {
                    let source = match request {
                        Some(request) if test.request => request,
                        _ => &*pattern,
                    };
                    let values = source.values(test.property);
                    let result = if values.is_empty() {
                        (test.qual == Qual::All).then_some(None)
                    } else {
                        matched(test, &values).map(Some)
                    };
                    let Some(at) = result else {
                        break;
                    };
                    // A test of the target itself marks the value it
                    // matched while none is marked, and an `all` test of a
                    // missing family clears the mark, as in Fontconfig.
                    let own = request.is_none() || !test.request;
                    if test.property == TestProperty::Family {
                        match at {
                            None => mark = None,
                            Some(at) if own && mark.is_none() => mark = Some(at),
                            Some(_) => {}
                        }
                    }
                }
                Step::Edit(edit) => match edit.property {
                    EditProperty::Family => {
                        let values = strings(&edit.values);
                        mark = apply(&mut pattern.family, mark, edit.mode, values);
                    }
                    EditProperty::HintStyle => {
                        let values = edit
                            .values
                            .iter()
                            .filter_map(|v| match v {
                                Value::Number(n) => Some(*n),
                                _ => None,
                            })
                            .collect();
                        apply(&mut pattern.hint_style, None, edit.mode, values);
                    }
                    EditProperty::EmbeddedBitmap => {
                        let values = edit
                            .values
                            .iter()
                            .filter_map(|v| match v {
                                Value::Bool(b) => Some(*b),
                                _ => None,
                            })
                            .collect();
                        apply(&mut pattern.embedded_bitmap, None, edit.mode, values);
                    }
                },
            }
        }
    }
}

/// The strings of `values`. O(v) for v values.
fn strings(values: &[Value]) -> Vec<String> {
    values
        .iter()
        .filter_map(|v| match v {
            Value::String(s) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

/// Edits `list` at the marked value `mark` or at its ends, as Fontconfig's
/// modes do, and returns where later edits of the rule act: after
/// `assign`, the first value it inserted; after `assign_replace`,
/// `delete`, or `delete_all`, no value. O(n + v) for n values in the list
/// and v inserted.
fn apply<T>(list: &mut Vec<T>, mark: Option<usize>, mode: Mode, values: Vec<T>) -> Option<usize> {
    let count = values.len();
    match (mode, mark) {
        (Mode::Assign, Some(at)) => {
            list.splice(at..=at, values);
            (count > 0).then_some(at)
        }
        (Mode::Assign | Mode::AssignReplace, _) => {
            *list = values;
            None
        }
        (Mode::Prepend, Some(at)) => {
            list.splice(at..at, values);
            Some(at + count)
        }
        (Mode::Prepend | Mode::PrependFirst, _) => {
            list.splice(0..0, values);
            mark.map(|at| at + count)
        }
        (Mode::Append, Some(at)) => {
            list.splice(at + 1..at + 1, values);
            Some(at)
        }
        (Mode::Append | Mode::AppendLast, _) => {
            list.extend(values);
            mark
        }
        (Mode::Delete, Some(at)) => {
            list.remove(at);
            None
        }
        (Mode::Delete | Mode::DeleteAll, _) => {
            list.clear();
            None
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

    /// Whether `face` stays. O(p × v) for the patterns' p elements and the
    /// face's v values.
    pub fn accepts_face(&self, face: &FaceRecord) -> bool {
        if self.reject_patterns.is_empty() {
            return true;
        }
        let any = |patterns: &[FontPattern]| patterns.iter().any(|p| pattern_matches(p, face));
        any(&self.accept_patterns) || !any(&self.reject_patterns)
    }
}

/// Fontconfig's weight of CSS weight `weight`: linear between the weights
/// of Fontconfig's named constants (thin 0 at 100, extralight 40 at 200,
/// light 50 at 300, demilight 55 at 350, book 75 at 380, regular 80 at
/// 400, medium 100 at 500, demibold 180 at 600, bold 200 at 700, extrabold
/// 205 at 800, black 210 at 900, extrablack 215 at 1.000). O(1).
pub(crate) fn fontconfig_weight(weight: f32) -> f64 {
    const POINTS: [(f64, f64); 13] = [
        (0.0, 0.0),
        (100.0, 0.0),
        (200.0, 40.0),
        (300.0, 50.0),
        (350.0, 55.0),
        (380.0, 75.0),
        (400.0, 80.0),
        (500.0, 100.0),
        (600.0, 180.0),
        (700.0, 200.0),
        (800.0, 205.0),
        (900.0, 210.0),
        (1000.0, 215.0),
    ];
    let weight = f64::from(weight).clamp(0.0, 1000.0);
    for pair in POINTS.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        if weight <= x1 {
            return y0 + (weight - x0) * (y1 - y0) / (x1 - x0);
        }
    }
    215.0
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

/// Whether `face` has every element of `pattern`, as Fontconfig's
/// listing comparison finds it: strings equal ignoring case and blanks,
/// numbers equal or within a variable face's range, booleans equal.
/// O(p × v).
fn pattern_matches(pattern: &FontPattern, face: &FaceRecord) -> bool {
    pattern.elements.iter().all(|(property, values)| {
        let names = |names: Vec<&str>| -> Vec<String> {
            names.into_iter().map(|name| fold(name, true)).collect()
        };
        values.iter().all(|value| match (property, value) {
            (FontProperty::Family, Value::String(s)) => {
                names(face.family_names().collect()).contains(&fold(s, true))
            }
            (FontProperty::Style, Value::String(s)) => names(
                [
                    face.typographic_subfamily(),
                    face.subfamily(),
                    face.wws_subfamily(),
                ]
                .into_iter()
                .flatten()
                .collect(),
            )
            .contains(&fold(s, true)),
            (FontProperty::Weight, Value::Number(n)) => {
                let (low, high) = (
                    fontconfig_weight(face.weight.min),
                    fontconfig_weight(face.weight.max),
                );
                low <= *n && *n <= high
            }
            (FontProperty::Width, Value::Number(n)) => {
                let (low, high) = fontconfig_width(face);
                low <= *n && *n <= high
            }
            (FontProperty::Slant, Value::Number(n)) => fontconfig_slant(face).contains(n),
            (FontProperty::Color, Value::Bool(b)) => face.color.any() == *b,
            (FontProperty::Variable, Value::Bool(b)) => (face.axes.0 != 0) == *b,
            // Fontconfig's `outline` is a scalable outline face; its
            // `scalable` also takes colour faces (`fcfreetype.c`).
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

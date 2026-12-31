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
//! a pattern without it. [`Rules`] stores all rules, steps, values, edit
//! payloads, strings, and the family CSR index in flat arenas so loading
//! allocates a handful of buffers rather than thousands of per-rule vectors
//! and `Arc<str>` strings.

use std::ops::Range;
use std::path::Path;

use super::matching::{self, Name};
use super::record::{FaceRecord, Interval, NamedStyle};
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

/// A `<patelt>` value in `<selectfont>` filters.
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

/// Index into [`Rules::names`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct NameId(pub u32);

/// Contiguous slice `(start, len)` inside one of [`Rules`]'s arena vectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    #[inline]
    pub fn range(self) -> Range<usize> {
        let start = self.start as usize;
        start..start + self.len as usize
    }
}

/// Interned exact string inside [`Rules::text`] with its cached family-key hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NameEntry {
    pub start: u32,
    pub len: u32,
    pub hash: u64,
}

/// A compact value inside [`Rules::values`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RuleValue {
    String(NameId),
    Number(f64),
    Bool(bool),
}

/// A compact test step inside [`Rules::steps`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FlatTest {
    /// In a font rule, the test reads the request pattern rather than the
    /// font (`target="pattern"`).
    pub request: bool,
    pub ignore_blanks: bool,
    pub qual: Qual,
    pub property: TestProperty,
    pub compare: Compare,
    pub values: Span,
}

/// A compact step inside [`Rules::steps`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FlatStep {
    Test(FlatTest),
    EditFamily { mode: Mode, names: Span },
    EditHintStyle { mode: Mode, styles: Span },
    EditEmbeddedBitmap { mode: Mode, values: Span },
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

/// Checkpoint of [`Rules`]'s arena lengths for O(1) rollback.
#[derive(Clone, Copy)]
pub(crate) struct RulesMark {
    text: usize,
    names: usize,
    rules: usize,
    steps: usize,
    values: usize,
    edit_names: usize,
    edit_styles: usize,
    edit_bools: usize,
}

/// Flat CSR entry for one family key's dependent rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FamilyEntry {
    name: NameId,
    rules: Span,
}

/// Whether `left` and `right` are one text or `compares` holds of their case
/// foldings, blanks kept. O(length), and as for `compares`. Kept out of line,
/// as the caller tells most names apart by their hashes.
#[inline(never)]
fn folded(left: &str, right: &str, compares: fn(&str, &str) -> bool) -> bool {
    left == right || compares(&case::fold(left, ""), &case::fold(right, ""))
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

impl FlatTest {
    /// Whether the test fails on every pattern without a family of its
    /// values. O(1).
    #[inline]
    fn needs_family(&self) -> bool {
        self.property == TestProperty::Family
            && !self.request
            && self.compare == Compare::Eq
            && self.qual != Qual::All
    }

    /// Whether the comparison holds between values of two types. O(1).
    #[inline]
    fn negative(&self) -> bool {
        matches!(self.compare, Compare::NotEq | Compare::NotContains)
    }

    /// Whether the test passes on `pattern`, and which of the property's
    /// values it takes, which under `all` may not be there.
    /// O(t × v) for t test values and v of the property, plus O(l) for each
    /// family of l bytes whose key is the test's, or, for `contains`, for
    /// each.
    fn passes(&self, rules: &Rules, pattern: &Pattern) -> Option<usize> {
        let vals = &rules.values[self.values.range()];
        match self.property {
            TestProperty::Family => self.takes(vals, &pattern.family, |left, right| {
                self.compares_name(rules, left, *right)
            }),
            TestProperty::Weight => self.takes(vals, pattern.weight.as_slice(), |&left, right| {
                self.compares_number(left, *right)
            }),
            TestProperty::Size => self.takes(vals, pattern.size.as_slice(), |&left, right| {
                self.compares_number(left, *right)
            }),
        }
    }

    /// Which of `lefts` the test takes: under `all` the first, if all
    /// compare with the last of the test's values; else the first that
    /// compares with the first value any does, if the qualifier allows its
    /// place. O(t × v) calls of `compares`.
    fn takes<T>(
        &self,
        values: &[RuleValue],
        lefts: &[T],
        compares: impl Fn(&T, &RuleValue) -> bool,
    ) -> Option<usize> {
        let mut iter = values.iter();
        if self.qual == Qual::All {
            let last = iter.next_back()?;
            return (lefts.iter().all(|left| compares(left, last))).then_some(0);
        }
        let first = iter.find_map(|right| lefts.iter().position(|left| compares(left, right)))?;
        let allowed = match self.qual {
            Qual::First => first == 0,
            Qual::NotFirst => first > 0,
            Qual::Any | Qual::All => true,
        };
        allowed.then_some(first)
    }

    /// Whether the family `left` compares with the test's `right`. O(1),
    /// or O(l) for names of l bytes with one key or for `contains`.
    fn compares_name(&self, rules: &Rules, left: &Name, right: RuleValue) -> bool {
        let RuleValue::String(right_id) = right else {
            return self.negative();
        };
        let entry = rules.names[right_id.0 as usize];
        let right_text = rules.entry_str(entry);
        // `ignore-blanks` applies to `eq` and `not_eq` only.
        let equal = || {
            let same_key =
                left.hash() == entry.hash && matching::keys_equal(&left.text, right_text);
            same_key && (self.ignore_blanks || folded(&left.text, right_text, str::eq))
        };
        let contains = || folded(&left.text, right_text, |l, r| l.contains(r));
        match self.compare {
            Compare::Eq => equal(),
            Compare::NotEq => !equal(),
            Compare::Contains => contains(),
            Compare::NotContains => !contains(),
            _ => false,
        }
    }

    /// Whether the number `left` compares with the test's `right`. O(1).
    fn compares_number(&self, left: f64, right: RuleValue) -> bool {
        let RuleValue::Number(right) = right else {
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
}

/// Flat-arena Fontconfig rules in document order, with a CSR family index
/// for O(1) expected dispatch.
#[derive(Clone, Debug, Default)]
pub(crate) struct Rules {
    text: String,
    names: Vec<NameEntry>,
    rules: Vec<Span>,
    steps: Vec<FlatStep>,
    values: Vec<RuleValue>,
    edit_names: Vec<NameId>,
    edit_styles: Vec<f64>,
    edit_bools: Vec<bool>,
    rendering_edits: bool,
    reads_request: bool,
    reads_family: bool,
    // CSR family index populated by `finish()`.
    always: Vec<u32>,
    family_rules: Vec<u32>,
    family_entries: Vec<FamilyEntry>,
    /// Open-addressed power-of-two table storing indices into `family_entries`
    /// (`u32::MAX` marks empty).
    family_slots: Vec<u32>,
    /// Direct map `NameId -> family_entries` index (`u32::MAX` if no rule
    /// requires that name).
    name_to_entry: Vec<u32>,
}

impl PartialEq for Rules {
    fn eq(&self, other: &Rules) -> bool {
        self.rules == other.rules
            && self.steps == other.steps
            && self.values == other.values
            && self.edit_names == other.edit_names
            && self.edit_styles == other.edit_styles
            && self.edit_bools == other.edit_bools
            && self.text == other.text
            && self.names == other.names
            && self.rendering_edits == other.rendering_edits
            && self.reads_request == other.reads_request
            && self.reads_family == other.reads_family
    }
}

/// Probes an open-addressed power-of-two table of `FamilyEntry` indices by
/// family key `(text, hash)`. O(1) expected.
#[inline]
fn probe_family(
    slots: &[u32],
    entries: &[FamilyEntry],
    names: &[NameEntry],
    pool: &str,
    text: &str,
    hash: u64,
) -> (usize, Option<u32>) {
    let mask = slots.len() - 1;
    let mut idx = (hash as usize) & mask;
    loop {
        let slot = slots[idx];
        if slot == u32::MAX {
            return (idx, None);
        }
        let entry = names[entries[slot as usize].name.0 as usize];
        if entry.hash == hash {
            let start = entry.start as usize;
            let other = &pool[start..start + entry.len as usize];
            if matching::keys_equal(text, other) {
                return (idx, Some(slot));
            }
        }
        idx = (idx + 1) & mask;
    }
}

impl Rules {
    /// Returns the string slice of `entry` inside `self.text`. O(1).
    #[inline]
    pub(crate) fn entry_str(&self, entry: NameEntry) -> &str {
        let start = entry.start as usize;
        &self.text[start..start + entry.len as usize]
    }

    /// Returns the string slice for `id`. O(1).
    #[inline]
    pub(crate) fn name_str(&self, id: NameId) -> &str {
        self.entry_str(self.names[id.0 as usize])
    }

    /// Appends a raw exact string without deduplicating, using a precomputed
    /// family-key `hash`. Returns `None` if offsets overflow `u32`. O(length).
    pub(crate) fn push_raw_name_hashed(&mut self, text: &str, hash: u64) -> Option<NameId> {
        let start = u32::try_from(self.text.len()).ok()?;
        let len = u32::try_from(text.len()).ok()?;
        let id = u32::try_from(self.names.len()).ok()?;
        self.text.push_str(text);
        self.names.push(NameEntry { start, len, hash });
        Some(NameId(id))
    }

    /// Appends a raw exact string without deduplicating (used by staging).
    /// Returns `None` if offsets overflow `u32`. O(length).
    pub(crate) fn push_raw_name(&mut self, text: &str) -> Option<NameId> {
        self.push_raw_name_hashed(text, matching::name_hash(text))
    }

    /// Appends a pre-validated UTF-8 text buffer and name spans during cache
    /// decoding, computing each entry's family-key hash. O(bytes).
    pub(crate) fn set_names_from_raw(&mut self, text: String, spans: &[(u32, u32)]) {
        self.text = text;
        self.names.clear();
        self.names.reserve(spans.len());
        for &(start, len) in spans {
            let s = &self.text[start as usize..(start + len) as usize];
            self.names.push(NameEntry {
                start,
                len,
                hash: matching::name_hash(s),
            });
        }
    }

    /// Appends `value` to `self.values`. O(1) amortised.
    #[inline]
    pub(crate) fn push_value(&mut self, value: RuleValue) -> u32 {
        let at = self.values.len() as u32;
        self.values.push(value);
        at
    }

    /// Appends `id` to `self.edit_names`. O(1) amortised.
    #[inline]
    pub(crate) fn push_edit_name(&mut self, id: NameId) {
        self.edit_names.push(id);
    }

    /// Appends `style` to `self.edit_styles`. O(1) amortised.
    #[inline]
    pub(crate) fn push_edit_style(&mut self, style: f64) {
        self.edit_styles.push(style);
    }

    /// Appends `b` to `self.edit_bools`. O(1) amortised.
    #[inline]
    pub(crate) fn push_edit_bool(&mut self, b: bool) {
        self.edit_bools.push(b);
    }

    /// Appends `step` to `self.steps`. O(1) amortised.
    #[inline]
    pub(crate) fn push_step(&mut self, step: FlatStep) {
        match step {
            FlatStep::Test(test) => {
                self.reads_request |= test.request;
                if test.property == TestProperty::Family && !test.request {
                    self.reads_family = true;
                }
            }
            FlatStep::EditHintStyle { .. } | FlatStep::EditEmbeddedBitmap { .. } => {
                self.rendering_edits = true;
            }
            FlatStep::EditFamily { .. } => {}
        }
        self.steps.push(step);
    }

    /// Commits steps `[steps_start..self.steps.len()]` as one rule and returns
    /// its rule index. O(1) amortised.
    #[inline]
    pub(crate) fn commit_rule(&mut self, steps_start: usize) -> u32 {
        let idx = self.rules.len() as u32;
        self.rules.push(Span {
            start: steps_start as u32,
            len: (self.steps.len() - steps_start) as u32,
        });
        idx
    }

    /// Saves arena lengths for O(1) rollback via [`Rules::rollback`]. O(1).
    #[inline]
    pub(crate) fn mark(&self) -> RulesMark {
        RulesMark {
            text: self.text.len(),
            names: self.names.len(),
            rules: self.rules.len(),
            steps: self.steps.len(),
            values: self.values.len(),
            edit_names: self.edit_names.len(),
            edit_styles: self.edit_styles.len(),
            edit_bools: self.edit_bools.len(),
        }
    }

    /// Restores arena lengths to a prior [`RulesMark`]. O(1).
    #[inline]
    pub(crate) fn rollback(&mut self, mark: RulesMark) {
        self.text.truncate(mark.text);
        self.names.truncate(mark.names);
        self.rules.truncate(mark.rules);
        self.steps.truncate(mark.steps);
        self.values.truncate(mark.values);
        self.edit_names.truncate(mark.edit_names);
        self.edit_styles.truncate(mark.edit_styles);
        self.edit_bools.truncate(mark.edit_bools);
    }

    /// Arena slice accessors used by configuration caching.
    #[inline]
    pub(crate) fn text(&self) -> &str {
        &self.text
    }
    #[inline]
    pub(crate) fn names(&self) -> &[NameEntry] {
        &self.names
    }
    #[inline]
    pub(crate) fn rule_spans(&self) -> &[Span] {
        &self.rules
    }
    #[inline]
    pub(crate) fn steps(&self) -> &[FlatStep] {
        &self.steps
    }
    #[inline]
    pub(crate) fn values(&self) -> &[RuleValue] {
        &self.values
    }
    #[inline]
    pub(crate) fn edit_names(&self) -> &[NameId] {
        &self.edit_names
    }
    #[inline]
    pub(crate) fn edit_styles(&self) -> &[f64] {
        &self.edit_styles
    }
    #[inline]
    pub(crate) fn edit_bools(&self) -> &[bool] {
        &self.edit_bools
    }

    #[inline]
    pub(crate) fn values_len(&self) -> usize {
        self.values.len()
    }
    #[inline]
    pub(crate) fn edit_names_len(&self) -> usize {
        self.edit_names.len()
    }
    #[inline]
    pub(crate) fn edit_styles_len(&self) -> usize {
        self.edit_styles.len()
    }
    #[inline]
    pub(crate) fn edit_bools_len(&self) -> usize {
        self.edit_bools.len()
    }
    #[inline]
    pub(crate) fn steps_len(&self) -> usize {
        self.steps.len()
    }

    /// Recomputes flag bits from decoded `steps`. O(steps).
    pub(crate) fn recompute_flags(&mut self) {
        self.rendering_edits = false;
        self.reads_request = false;
        self.reads_family = false;
        for step in &self.steps {
            match step {
                FlatStep::Test(test) => {
                    self.reads_request |= test.request;
                    if test.property == TestProperty::Family && !test.request {
                        self.reads_family = true;
                    }
                }
                FlatStep::EditHintStyle { .. } | FlatStep::EditEmbeddedBitmap { .. } => {
                    self.rendering_edits = true;
                }
                FlatStep::EditFamily { .. } => {}
            }
        }
    }

    /// Direct setters used when reconstructing `Rules` from a validated cache.
    pub(crate) fn set_arenas(
        &mut self,
        rules: Vec<Span>,
        steps: Vec<FlatStep>,
        values: Vec<RuleValue>,
        edit_names: Vec<NameId>,
        edit_styles: Vec<f64>,
        edit_bools: Vec<bool>,
    ) {
        self.rules = rules;
        self.steps = steps;
        self.values = values;
        self.edit_names = edit_names;
        self.edit_styles = edit_styles;
        self.edit_bools = edit_bools;
        self.recompute_flags();
    }

    /// Copies rule `src_idx` from `src` into `self`, interning each name with
    /// `intern`. O(steps + values in rule).
    pub(crate) fn copy_rule_from(
        &mut self,
        src: &Rules,
        src_idx: u32,
        intern: &mut impl FnMut(&mut Rules, &str, u64) -> NameId,
    ) {
        let steps_start = self.steps.len();
        let span = src.rules[src_idx as usize];
        for &step in &src.steps[span.range()] {
            let copied = match step {
                FlatStep::Test(mut test) => {
                    let v_start = self.values.len() as u32;
                    for &v in &src.values[test.values.range()] {
                        let cv = match v {
                            RuleValue::String(id) => {
                                let entry = src.names[id.0 as usize];
                                RuleValue::String(intern(self, src.entry_str(entry), entry.hash))
                            }
                            other => other,
                        };
                        self.values.push(cv);
                    }
                    test.values = Span {
                        start: v_start,
                        len: (self.values.len() as u32) - v_start,
                    };
                    FlatStep::Test(test)
                }
                FlatStep::EditFamily { mode, names } => {
                    let n_start = self.edit_names.len() as u32;
                    for &id in &src.edit_names[names.range()] {
                        let entry = src.names[id.0 as usize];
                        let new_id = intern(self, src.entry_str(entry), entry.hash);
                        self.edit_names.push(new_id);
                    }
                    FlatStep::EditFamily {
                        mode,
                        names: Span {
                            start: n_start,
                            len: (self.edit_names.len() as u32) - n_start,
                        },
                    }
                }
                FlatStep::EditHintStyle { mode, styles } => {
                    let s_start = self.edit_styles.len() as u32;
                    self.edit_styles
                        .extend_from_slice(&src.edit_styles[styles.range()]);
                    FlatStep::EditHintStyle {
                        mode,
                        styles: Span {
                            start: s_start,
                            len: (self.edit_styles.len() as u32) - s_start,
                        },
                    }
                }
                FlatStep::EditEmbeddedBitmap { mode, values } => {
                    let b_start = self.edit_bools.len() as u32;
                    self.edit_bools
                        .extend_from_slice(&src.edit_bools[values.range()]);
                    FlatStep::EditEmbeddedBitmap {
                        mode,
                        values: Span {
                            start: b_start,
                            len: (self.edit_bools.len() as u32) - b_start,
                        },
                    }
                }
            };
            self.push_step(copied);
        }
        self.commit_rule(steps_start);
    }

    /// Builds the flat CSR family index (`always`, `family_entries`,
    /// `family_rules`, `family_slots`, `name_to_entry`) and releases excess
    /// arena capacity. O(r + s + n) expected for r rules, s steps, and n
    /// unique names.
    pub fn finish(&mut self) {
        self.always.clear();
        self.family_rules.clear();
        self.family_entries.clear();
        self.family_slots.clear();
        self.name_to_entry.clear();
        if self.rules.is_empty() {
            self.shrink_all();
            return;
        }
        let mut name_to_entry = vec![u32::MAX; self.names.len()];
        let mut entries: Vec<FamilyEntry> = Vec::new();
        let cap = (self.names.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mut slots = vec![u32::MAX; cap];
        let mut pairs: Vec<(u32, u32)> = Vec::new();

        for (rule_num, &rule_span) in self.rules.iter().enumerate() {
            let rule_num = rule_num as u32;
            let mut tests = self.steps[rule_span.range()]
                .iter()
                .map_while(|step| match step {
                    FlatStep::Test(test) => Some(test),
                    _ => None,
                });
            match tests.find(|test| test.needs_family()) {
                Some(test) => {
                    for &value in &self.values[test.values.range()] {
                        if let RuleValue::String(name_id) = value {
                            let existing = name_to_entry[name_id.0 as usize];
                            let entry_id = if existing != u32::MAX {
                                existing
                            } else {
                                if entries.len() * 2 >= slots.len() {
                                    grow_family_slots(&mut slots, &entries, &self.names);
                                }
                                let entry = self.names[name_id.0 as usize];
                                let text = &self.text
                                    [entry.start as usize..(entry.start + entry.len) as usize];
                                let (slot_idx, found) = probe_family(
                                    &slots,
                                    &entries,
                                    &self.names,
                                    &self.text,
                                    text,
                                    entry.hash,
                                );
                                let id = match found {
                                    Some(id) => id,
                                    None => {
                                        let id = entries.len() as u32;
                                        entries.push(FamilyEntry {
                                            name: name_id,
                                            rules: Span::default(),
                                        });
                                        slots[slot_idx] = id;
                                        id
                                    }
                                };
                                name_to_entry[name_id.0 as usize] = id;
                                id
                            };
                            pairs.push((entry_id, rule_num));
                        }
                    }
                }
                None => self.always.push(rule_num),
            }
        }

        // Pre-populate `name_to_entry` for family names inserted by edits so
        // `apply()` propagates dependent rules via a single array index.
        for &name_id in &self.edit_names {
            if name_to_entry[name_id.0 as usize] == u32::MAX && !entries.is_empty() {
                let entry = self.names[name_id.0 as usize];
                let text = &self.text[entry.start as usize..(entry.start + entry.len) as usize];
                let (_, found) =
                    probe_family(&slots, &entries, &self.names, &self.text, text, entry.hash);
                if let Some(id) = found {
                    name_to_entry[name_id.0 as usize] = id;
                }
            }
        }

        // Build CSR `family_rules` by 2-pass counting sort (preserving ascending rule order).
        for &(entry_id, _) in &pairs {
            entries[entry_id as usize].rules.len += 1;
        }
        let mut total = 0u32;
        for entry in &mut entries {
            entry.rules.start = total;
            total += entry.rules.len;
            entry.rules.len = 0;
        }
        let mut family_rules = vec![0u32; total as usize];
        for (entry_id, rule_num) in pairs {
            let entry = &mut entries[entry_id as usize];
            let at = (entry.rules.start + entry.rules.len) as usize;
            family_rules[at] = rule_num;
            entry.rules.len += 1;
        }

        // Deduplicate rule numbers within each family's slice (slices are sorted ascending).
        let mut write = 0u32;
        for entry in &mut entries {
            let start = write;
            let range = entry.rules.range();
            let mut prev = None;
            for read in range {
                let rule_num = family_rules[read];
                if prev != Some(rule_num) {
                    family_rules[write as usize] = rule_num;
                    write += 1;
                    prev = Some(rule_num);
                }
            }
            entry.rules = Span {
                start,
                len: write - start,
            };
        }
        family_rules.truncate(write as usize);

        self.family_rules = family_rules;
        self.family_entries = entries;
        self.family_slots = slots;
        self.name_to_entry = name_to_entry;
        self.shrink_all();
    }

    fn shrink_all(&mut self) {
        self.text.shrink_to_fit();
        self.names.shrink_to_fit();
        self.rules.shrink_to_fit();
        self.steps.shrink_to_fit();
        self.values.shrink_to_fit();
        self.edit_names.shrink_to_fit();
        self.edit_styles.shrink_to_fit();
        self.edit_bools.shrink_to_fit();
        self.always.shrink_to_fit();
        self.family_rules.shrink_to_fit();
        self.family_entries.shrink_to_fit();
        self.family_slots.shrink_to_fit();
        self.name_to_entry.shrink_to_fit();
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

    /// Runs rule `rule_num` against `pattern` until a test fails; returns
    /// whether any edit fired. O(steps + edits).
    fn run_rule(&self, rule_num: usize, pattern: &mut Pattern, request: Option<&Pattern>) -> bool {
        let (mut mark, mut edited) = (None, false);
        let rule_span = self.rules[rule_num];
        for &step in &self.steps[rule_span.range()] {
            match step {
                FlatStep::Test(test) => {
                    let read = request.filter(|_| test.request).unwrap_or(pattern);
                    let Some(at) = test.passes(self, read) else {
                        return edited;
                    };
                    let marks = test.property == TestProperty::Family && !test.request;
                    if marks && at < pattern.family.len() {
                        mark = mark.or(Some(at));
                    }
                    continue;
                }
                FlatStep::EditFamily { mode, names } => {
                    let iter = self.edit_names[names.range()].iter().map(|&id| {
                        let entry = self.names[id.0 as usize];
                        Name::with_hash(self.entry_str(entry), entry.hash)
                    });
                    mark = splice(&mut pattern.family, mark, mode, iter);
                }
                FlatStep::EditHintStyle { mode, styles } => {
                    let iter = self.edit_styles[styles.range()].iter().copied();
                    splice(&mut pattern.hint_style, None, mode, iter);
                }
                FlatStep::EditEmbeddedBitmap { mode, values } => {
                    let iter = self.edit_bools[values.range()].iter().copied();
                    splice(&mut pattern.embedded_bitmap, None, mode, iter);
                }
            }
            edited = true;
        }
        edited
    }

    /// Tries every rule on `pattern` in order. O(r × t) for r rules of cost t.
    #[cfg(test)]
    pub fn try_every(&self, pattern: &mut Pattern, request: Option<&Pattern>) {
        for rule_num in 0..self.rules.len() {
            self.run_rule(rule_num, pattern, request);
        }
    }

    /// Rules triggered by `name` via the open-addressed family table. O(1) expected.
    #[inline]
    fn rules_for_name(&self, name: &Name) -> &[u32] {
        if self.family_slots.is_empty() {
            return &[];
        }
        let (_, found) = probe_family(
            &self.family_slots,
            &self.family_entries,
            &self.names,
            &self.text,
            &name.text,
            name.hash(),
        );
        match found {
            Some(entry_id) => {
                &self.family_rules[self.family_entries[entry_id as usize].rules.range()]
            }
            None => &[],
        }
    }

    /// Applies the rules to `pattern` in order; `request` is the edited
    /// request pattern for font rules, whose tests may read it. A rule that
    /// needs a family is due from when the pattern first holds it, and is
    /// passed over if its turn comes before, when its test would fail; so
    /// the edits are those of trying every rule. O(r / 64 + v + c × t)
    /// expected for r rules, v families the pattern ever holds, and c rules
    /// that are due, each with tests and edits of cost t.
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
        let mut any = false;
        for &rule in &self.always {
            let rule = rule as usize;
            due[rule / 64] |= 1 << (rule % 64);
            any = true;
        }
        for name in &pattern.family {
            for &rule in self.rules_for_name(name) {
                let rule = rule as usize;
                due[rule / 64] |= 1 << (rule % 64);
                any = true;
            }
        }
        if !any {
            return;
        }
        for word in 0..due.len() {
            while due[word] != 0 {
                let number = 64 * word + due[word].trailing_zeros() as usize;
                due[word] &= due[word] - 1;
                if self.run_rule(number, pattern, request) {
                    let rule_span = self.rules[number];
                    for &step in &self.steps[rule_span.range()] {
                        if let FlatStep::EditFamily { names, .. } = step {
                            for &id in &self.edit_names[names.range()] {
                                let entry_id = self.name_to_entry[id.0 as usize];
                                if entry_id != u32::MAX {
                                    for &later in &self.family_rules
                                        [self.family_entries[entry_id as usize].rules.range()]
                                    {
                                        let later = later as usize;
                                        if later > number {
                                            due[later / 64] |= 1 << (later % 64);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Doubles the open-addressed `slots` table in [`Rules::finish`]. O(entries).
fn grow_family_slots(slots: &mut Vec<u32>, entries: &[FamilyEntry], names: &[NameEntry]) {
    let cap = (slots.len() * 2).max(16);
    let mut next = vec![u32::MAX; cap];
    let mask = cap - 1;
    for &id in slots.iter() {
        if id != u32::MAX {
            let entry = names[entries[id as usize].name.0 as usize];
            let mut idx = (entry.hash as usize) & mask;
            while next[idx] != u32::MAX {
                idx = (idx + 1) & mask;
            }
            next[idx] = id;
        }
    }
    *slots = next;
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

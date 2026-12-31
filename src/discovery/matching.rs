//! Matching and fallback (`docs/design.md`, Discovery, Matching and
//! Fallback).
//!
//! A query's families first go through the configuration's pattern rules,
//! which add aliases; the first family with faces is narrowed to one face
//! by CSS Fonts Level 4's font style matching (§ 5.2): width first, then
//! style, then weight, each keeping the faces that include the value its
//! search finds, a variable face's axis range counting as every value in
//! it; of several faces left, the first whose bold bit agrees with the
//! requested weight (600 or more), else the first, in collection order. Italic values
//! and oblique angles are kept apart, as the algorithm allows; a negative
//! oblique request mirrors the oblique steps only.
//!
//! Fallback picks a face for one cluster: the query's families in order,
//! then the families the aliases added, then the Linux default for the
//! run, then any face covering the cluster. Within a family only the face
//! its style selects is tried, as CSS tries it. Within each step, for a
//! script that needs a complex shaper, a face whose `GSUB` or `GPOS` lists
//! the run's script ranks first and one with only `morx` last, then the
//! step's order; for a script the default or Hangul shaper serves, the
//! step's order alone. In the alias step, a Han, Kana, Hangul, or Bopomofo
//! run whose row its script or a language chose, not shown as emoji, puts
//! its row's region, in every name form of a style the aliases name, at
//! the first Noto CJK family of that style: before it when it is another
//! region's, after it when it is the run's own. The styles are Sans
//! (`Noto Sans CJK` and the Google Fonts subset `Noto Sans`), Serif
//! (`Noto Serif CJK`, `Noto Serif`), and Sans Mono (`Noto Sans Mono CJK`).
//! Fontconfig's alias lists name the regions in one order for every
//! language, or name only one, which would draw Japanese Han with Korean
//! forms.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;

use super::chains::StackKey;
use super::config::Config;
use super::files::{self, Files};
use super::list::List;
use super::look::{Look, MATCHED, Pick, SORTS, STEPS};
use super::record::{Axes, Coverage, FaceRecord, Interval};
use super::rules::{self, Pattern};
use super::{FaceId, FontCollection};
use crate::bitmap;
use crate::color;
use crate::face::{Face, FaceInstance, Scratch};
use crate::lookup::Seed;
use crate::outline::Setting;
use crate::shape::{is_default_ignorable, own_shaper, script_tags};
use crate::tables::Tag;
use crate::unicode::case;
use crate::unicode::props::{self, GeneralCategory, Script};

/// A requested slope, as CSS `font-style`: an oblique angle in degrees,
/// clockwise positive, from −90 to 90.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Slope {
    Normal,
    Italic,
    Oblique(f32),
}

/// A face request: a family list, CSS weight (1–1.000), width (a
/// percentage), and slope, and the size in points that Fontconfig's
/// `size` tests read.
#[derive(Clone, Debug, PartialEq)]
pub struct Query {
    pub families: Vec<String>,
    pub weight: f32,
    pub width: f32,
    pub slope: Slope,
    pub size: Option<f32>,
}

impl Default for Query {
    fn default() -> Query {
        Query {
            families: Vec::new(),
            weight: 400.0,
            width: 100.0,
            slope: Slope::Normal,
            size: None,
        }
    }
}

impl Query {
    pub fn family(family: &str) -> Query {
        Query {
            families: vec![family.to_owned()],
            ..Query::default()
        }
    }

    /// The families as rules read them. O(their bytes).
    fn names(&self) -> Vec<Name> {
        self.families.iter().map(|name| Name::new(name)).collect()
    }
}

/// Fontconfig's `hintstyle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintStyle {
    None,
    Slight,
    Medium,
    Full,
}

/// What the configuration says about drawing a matched face: the first
/// `hintstyle` and `embeddedbitmap` values after all edits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rendering {
    pub hint_style: Option<HintStyle>,
    pub embedded_bitmap: Option<bool>,
}

/// The slope value a match chose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Chosen {
    Italic(f32),
    Oblique(f32),
}

/// A matched face, loaded, and the style values chosen within it.
#[derive(Clone, Debug)]
pub struct Match {
    pub face: Arc<Face>,
    /// Its file, and its index there.
    pub path: PathBuf,
    pub index: u32,
    pub weight: f32,
    pub width: f32,
    pub slope: Chosen,
    /// The `wght`, `wdth`, `slnt`, and `ital` values for the face's axes.
    pub variations: Vec<Setting>,
    pub rendering: Rendering,
}

/// One step of a value search: the values from `low` to `high`, each end
/// open or closed, nearest `low` first when ascending, else nearest
/// `high`.
#[derive(Clone, Copy)]
struct Step {
    low: f32,
    high: f32,
    low_open: bool,
    high_open: bool,
    ascending: bool,
}

const INFINITY: f32 = f32::INFINITY;

const fn step(low: f32, high: f32, low_open: bool, high_open: bool, ascending: bool) -> Step {
    Step {
        low,
        high,
        low_open,
        high_open,
        ascending,
    }
}

impl Step {
    /// The value of `interval` this step reaches first. The open end the
    /// search starts from is taken as closed: every step's starting
    /// boundary belongs to an earlier step, so an interval holding it was
    /// found there. O(1).
    fn first(&self, interval: Interval) -> Option<f32> {
        let above = if self.low_open {
            interval.max > self.low
        } else {
            interval.max >= self.low
        };
        let below = if self.high_open {
            interval.min < self.high
        } else {
            interval.min <= self.high
        };
        (above && below).then(|| match self.ascending {
            true => interval.min.max(self.low),
            false => interval.max.min(self.high),
        })
    }
}

/// Updates `best` with `candidate` according to `ascending`. O(1).
#[inline]
fn better(best: &mut Option<f32>, candidate: f32, ascending: bool) {
    let take = match *best {
        None => true,
        Some(prev) if ascending => candidate.total_cmp(&prev).is_lt(),
        Some(prev) => candidate.total_cmp(&prev).is_gt(),
    };
    if take {
        *best = Some(candidate);
    }
}

/// The width search for `desired` (§ 5.2, `font-width`). O(1).
fn width_steps(desired: f32) -> [Step; 2] {
    if desired <= 100.0 {
        [
            step(-INFINITY, desired, false, false, false),
            step(desired, INFINITY, true, false, true),
        ]
    } else {
        [
            step(desired, INFINITY, false, false, true),
            step(-INFINITY, desired, false, true, false),
        ]
    }
}

/// The weight search for `desired` (§ 5.2, `font-weight`), returning the active
/// steps and their count without heap allocation. O(1).
fn weight_steps(desired: f32) -> ([Step; 3], usize) {
    let dummy = step(0.0, 0.0, false, false, true);
    if (400.0..=500.0).contains(&desired) {
        (
            [
                step(desired, 500.0, false, false, true),
                step(-INFINITY, desired, false, true, false),
                step(500.0, INFINITY, true, false, true),
            ],
            3,
        )
    } else if desired < 400.0 {
        (
            [
                step(-INFINITY, desired, false, false, false),
                step(desired, INFINITY, true, false, true),
                dummy,
            ],
            2,
        )
    } else {
        (
            [
                step(desired, INFINITY, false, false, true),
                step(-INFINITY, desired, false, true, false),
                dummy,
            ],
            2,
        )
    }
}

/// Which style values a step searches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Italic,
    Oblique,
}

/// The style search for `slope` (§ 5.2, `font-style`), for a
/// non-negative oblique angle, returning steps on the stack without heap
/// allocation; a negative one is mirrored by the caller. O(1).
fn style_steps(slope: Slope) -> ([(Kind, Step); 7], usize) {
    use Kind::{Italic as I, Oblique as O};
    let dummy = (I, step(0.0, 0.0, false, false, true));
    match slope {
        Slope::Italic => (
            [
                (I, step(1.0, INFINITY, false, false, true)),
                (I, step(0.0, 1.0, true, true, false)),
                (O, step(11.0, INFINITY, false, false, true)),
                (O, step(0.0, 11.0, true, true, false)),
                (I, step(-INFINITY, 0.0, false, false, false)),
                (O, step(-INFINITY, 0.0, false, false, false)),
                dummy,
            ],
            6,
        ),
        Slope::Oblique(angle) if angle >= 11.0 => (
            [
                (O, step(angle, INFINITY, false, false, true)),
                (O, step(0.0, angle, true, true, false)),
                (I, step(1.0, INFINITY, false, false, true)),
                (I, step(0.0, 1.0, true, true, false)),
                (O, step(-INFINITY, 0.0, false, false, false)),
                (I, step(-INFINITY, 0.0, false, false, false)),
                dummy,
            ],
            6,
        ),
        // The italic step "less than 1 … followed by above 1" leaves out 1
        // itself, an italic face's value; it is taken with the first part.
        Slope::Oblique(angle) => (
            [
                (O, step(angle, angle, false, false, true)),
                (O, step(0.0, angle, true, true, false)),
                (O, step(angle, INFINITY, true, false, true)),
                (I, step(0.0, 1.0, true, false, false)),
                (I, step(1.0, INFINITY, true, false, true)),
                (O, step(-INFINITY, 0.0, false, false, false)),
                (I, step(-INFINITY, 0.0, false, false, false)),
            ],
            7,
        ),
        Slope::Normal => (
            [
                (O, step(0.0, INFINITY, false, false, true)),
                (I, step(0.0, INFINITY, false, false, true)),
                (O, step(-INFINITY, 0.0, false, true, false)),
                (I, step(-INFINITY, 0.0, false, true, false)),
                dummy,
                dummy,
                dummy,
            ],
            4,
        ),
    }
}

/// `interval` negated.
fn mirror(interval: Interval) -> Interval {
    Interval {
        min: -interval.max,
        max: -interval.min,
    }
}

/// A face style matching selected, with the weight, width, and slope it
/// chose.
pub(super) type Selected = (FaceId, f32, f32, Chosen);

/// The face CSS style matching selects among `faces`, given in collection
/// order, and the values chosen, without heap allocation for families of up
/// to 32 faces. O(f) for f faces.
pub(crate) fn select<'a>(
    faces: impl Iterator<Item = (FaceId, &'a FaceRecord)>,
    query: &Query,
) -> Option<Selected> {
    let mut stack: [Option<(FaceId, &'a FaceRecord)>; 32] = [None; 32];
    let mut len = 0usize;
    let mut heap: Vec<(FaceId, &'a FaceRecord)> = Vec::new();
    for item in faces {
        if heap.is_empty() && len < stack.len() {
            stack[len] = Some(item);
            len += 1;
        } else {
            if heap.is_empty() {
                heap.reserve(stack.len() * 2);
                heap.extend(stack.iter().flatten().copied());
            }
            heap.push(item);
        }
    }
    if len == 0 && heap.is_empty() {
        return None;
    }
    let iter = || {
        let from_stack = if heap.is_empty() { &stack[..len] } else { &[] };
        from_stack
            .iter()
            .flatten()
            .copied()
            .chain(heap.iter().copied())
    };
    // 1. Width search in a single pass.
    let w_steps = width_steps(query.width);
    let mut w_best = [None; 2];
    for (_, f) in iter() {
        for (i, step) in w_steps.iter().enumerate() {
            if let Some(v) = step.first(f.width) {
                better(&mut w_best[i], v, step.ascending);
            }
        }
    }
    let width = w_best[0].or(w_best[1])?;
    // 2. Style search in a single pass over width-matching faces.
    let mirrored = matches!(query.slope, Slope::Oblique(angle) if angle < 0.0);
    let abs_slope = match query.slope {
        Slope::Oblique(angle) => Slope::Oblique(angle.abs()),
        other => other,
    };
    let (s_steps, s_len) = style_steps(abs_slope);
    let mut s_best = [None; 7];
    for (_, f) in iter() {
        if !f.width.contains(width) {
            continue;
        }
        let ob = f.oblique.map(|o| if mirrored { mirror(o) } else { o });
        for (i, &(kind, step)) in s_steps[..s_len].iter().enumerate() {
            let interval = match kind {
                Kind::Italic => f.italic,
                Kind::Oblique => ob,
            };
            if let Some(v) = interval.and_then(|iv| step.first(iv)) {
                better(&mut s_best[i], v, step.ascending);
            }
        }
    }
    let slope = (0..s_len).find_map(|i| {
        let value = s_best[i]?;
        Some(match s_steps[i].0 {
            Kind::Italic => Chosen::Italic(value),
            Kind::Oblique => Chosen::Oblique(if mirrored { -value } else { value }),
        })
    })?;
    let slope_matches = |f: &FaceRecord| match slope {
        Chosen::Italic(value) => f.italic.is_some_and(|i| i.contains(value)),
        Chosen::Oblique(value) => f.oblique.is_some_and(|o| o.contains(value)),
    };
    // 3. Weight search in a single pass over width+slope-matching faces.
    let (wt_steps, wt_len) = weight_steps(query.weight);
    let mut wt_best = [None; 3];
    for (_, f) in iter() {
        if f.width.contains(width) && slope_matches(f) {
            for (i, step) in wt_steps[..wt_len].iter().enumerate() {
                if let Some(v) = step.first(f.weight) {
                    better(&mut wt_best[i], v, step.ascending);
                }
            }
        }
    }
    let weight = wt_best[..wt_len].iter().copied().flatten().next()?;
    // 4. Tie-break by bold bit agreements, else first in collection order.
    let bold = query.weight >= 600.0;
    let mut first = None;
    for (id, f) in iter() {
        if f.width.contains(width) && slope_matches(f) && f.weight.contains(weight) {
            if f.bold == bold {
                return Some((id, weight, width, slope));
            }
            first = first.or(Some(id));
        }
    }
    Some((first?, weight, width, slope))
}

/// The key the family index files `name` under: case-folded without
/// spaces, as Fontconfig compares family names. O(length).
pub(crate) fn family_key(name: &str) -> String {
    let key: Vec<u8> = key_bytes(&key_source(name)).collect();
    // Lowercasing ASCII letters and dropping spaces, which are never part
    // of a longer character, keep UTF-8 whole, so no byte is replaced.
    String::from_utf8_lossy(&key).into_owned()
}

/// What `name`'s key is read from: the name itself when it is ASCII, where
/// case folding changes only A to Z, else its case folding. O(length).
fn key_source(name: &str) -> Cow<'_, [u8]> {
    if name.is_ascii() {
        return Cow::Borrowed(name.as_bytes());
    }
    match case::fold(name, "") {
        Cow::Borrowed(name) => Cow::Borrowed(name.as_bytes()),
        Cow::Owned(folded) => Cow::Owned(folded.into_bytes()),
    }
}

/// The bytes of the key whose [`key_source`] is `source`: without spaces,
/// ASCII letters lowercased, which leaves a case folding as it is. O(1)
/// per byte read.
fn key_bytes(source: &[u8]) -> impl Iterator<Item = u8> + Clone + '_ {
    source
        .iter()
        .filter(|&&byte| byte != b' ')
        .map(u8::to_ascii_lowercase)
}

/// Each byte with ASCII letters lowercased, as [`key_bytes`] takes it.
const LOWER: [u8; 256] = {
    let mut lower = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        lower[byte] = (byte as u8).to_ascii_lowercase();
        byte += 1;
    }
    lower
};

/// The FNV-1a hash of the bytes of the key whose [`key_source`] is
/// `source`, which only spreads keys: [`key_bytes`] read a byte a step,
/// lowercased through a table. O(length).
fn key_hash(source: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for &byte in source {
        if byte != b' ' {
            hash = (hash ^ u64::from(LOWER[usize::from(byte)])).wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

/// Whether `a` and `b` have equal family keys (ASCII lowercased, spaces
/// stripped, Unicode case-folded for non-ASCII). O(length).
pub(crate) fn keys_equal(a: &str, b: &str) -> bool {
    a == b || key_bytes(&key_source(a)).eq(key_bytes(&key_source(b)))
}

/// The [`key_hash`] of `name`. O(length).
pub(crate) fn name_hash(name: &str) -> u64 {
    key_hash(&key_source(name))
}

/// A family name as rules and queries name one: names are equal when their
/// keys are, as Fontconfig compares family names.
#[derive(Clone, Debug)]
pub(crate) struct Name {
    pub text: Arc<str>,
    /// The [`key_hash`] of its key.
    hash: u64,
}

impl Name {
    /// O(length).
    pub fn new(text: &str) -> Name {
        Name {
            text: text.into(),
            hash: key_hash(&key_source(text)),
        }
    }

    /// Creates a [`Name`] with a precomputed [`name_hash`]. O(length).
    pub fn with_hash(text: &str, hash: u64) -> Name {
        Name {
            text: text.into(),
            hash,
        }
    }

    /// Returns the precomputed [`name_hash`] of this name. O(1).
    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }
}

impl PartialEq for Name {
    /// O(1) for names whose keys' hashes differ, else O(length).
    fn eq(&self, other: &Name) -> bool {
        self.hash == other.hash
            && (self.text == other.text
                || key_bytes(&key_source(&self.text)).eq(key_bytes(&key_source(&other.text))))
    }
}

impl Eq for Name {}

impl Hash for Name {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// The family index: every family name of every face, by its
/// [`family_key`], sorted by a hash of the key, then by the key, then by
/// face, so that each key's faces lie together in collection order and a
/// lookup searches them by halves. It holds where each name lies among
/// its face's names, and reads the name from the records it was built
/// from; keys are compared whole, so the hash only spreads them, and
/// sorting bounds the work whatever names a font gives.
#[derive(Default)]
pub(crate) struct Families {
    /// Per name filed: its key's hash, its face, and its number among its
    /// face's names.
    names: Vec<(u64, u32, u32)>,
    /// Per name filed, its face.
    faces: Vec<FaceId>,
}

/// The most top bits of their keys' hashes the index's names are first
/// sorted into buckets by: about as many buckets as faces, up to 2¹¹.
const BUCKET_BITS: u32 = 11;

impl Families {
    /// The index of `records`, a face filed once under each key of its
    /// names. O(f + n log n + l) for f faces and n family names of l
    /// bytes, O(f + n + l) expected.
    pub fn new(records: &[FaceRecord]) -> Families {
        // Every name in filing order, by face and then among its face's
        // names, with its face and number, and filed as its key's hash
        // and its place in that order, which sort as one integer.
        // Most faces have one family name.
        let mut names: Vec<&str> = Vec::with_capacity(records.len());
        let mut owners: Vec<(u32, u32)> = Vec::with_capacity(records.len());
        let mut filed: Vec<u128> = Vec::with_capacity(records.len());
        let bits = (usize::BITS - records.len().leading_zeros()).clamp(1, BUCKET_BITS);
        let mut counts = vec![0u32; (1 << bits) + 1];
        let mut last: Option<(&str, u64)> = None;
        for (id, face) in records.iter().enumerate() {
            for (number, name) in face.family_names().enumerate() {
                // Faces of one family follow one another with its names.
                let hash = match last {
                    Some((previous, hash)) if previous == name => hash,
                    _ => key_hash(&key_source(name)),
                };
                last = Some((name, hash));
                counts[(hash >> (64 - bits)) as usize + 1] += 1;
                filed.push(u128::from(hash) << 64 | names.len() as u128);
                names.push(name);
                owners.push((id as u32, number as u32));
            }
        }
        // By the hashes' top bits, then within each bucket in full.
        for bucket in 1..counts.len() {
            counts[bucket] += counts[bucket - 1];
        }
        let mut sorted = vec![0u128; filed.len()];
        let mut next = counts.clone();
        for &name in &filed {
            let bucket = (name >> (128 - bits)) as usize;
            sorted[next[bucket] as usize] = name;
            next[bucket] += 1;
        }
        for bucket in counts.windows(2) {
            if bucket[1] - bucket[0] > 1 {
                sorted[bucket[0] as usize..bucket[1] as usize].sort_unstable();
            }
        }
        let hash = |name: u128| (name >> 64) as u64;
        let name = |at: u128| names[at as u32 as usize];
        let owner = |at: u128| owners[at as u32 as usize];
        // Faces of one family mostly give it the same string.
        let same = |a: u128, b: u128| {
            name(a) == name(b)
                || key_bytes(&key_source(name(a))).eq(key_bytes(&key_source(name(b))))
        };
        // Keys of one hash in key order, where they differ.
        let mut run = 0;
        while run < sorted.len() {
            let mut end = run + 1;
            while end < sorted.len() && hash(sorted[end]) == hash(sorted[run]) {
                end += 1;
            }
            let run_names = &mut sorted[run..end];
            if run_names[1..].iter().any(|&at| !same(at, run_names[0])) {
                run_names.sort_by(|&a, &b| {
                    key_bytes(&key_source(name(a)))
                        .cmp(key_bytes(&key_source(name(b))))
                        .then(a.cmp(&b))
                });
            }
            run = end;
        }
        sorted.dedup_by(|a, b| hash(*a) == hash(*b) && owner(*a).0 == owner(*b).0 && same(*a, *b));
        Families {
            names: sorted
                .iter()
                .map(|&at| (hash(at), owner(at).0, owner(at).1))
                .collect(),
            faces: sorted.iter().map(|&at| FaceId(owner(at).0)).collect(),
        }
    }

    /// The faces filed under `name`'s key, in collection order, of the
    /// index built from `records`. O(l + log n + l log k) for n names
    /// filed, k of them sharing the key's hash, and names of l bytes, as
    /// only those compare their keys.
    pub fn get(&self, records: &[FaceRecord], name: &Name) -> &[FaceId] {
        self.get_str(records, &name.text, name.hash)
    }

    /// [`Families::get`] for a raw `&str` and its [`name_hash`], avoiding
    /// heap allocation. O(l + log n + l log k).
    pub fn get_str(&self, records: &[FaceRecord], text: &str, hash: u64) -> &[FaceId] {
        let start = self.names.partition_point(|&(filed, ..)| filed < hash);
        let sharing = self.names[start..].partition_point(|&(filed, ..)| filed == hash);
        if sharing == 0 {
            return &[];
        }
        let sharing = &self.names[start..start + sharing];
        let source = key_source(text);
        let order = |&(_, face, number): &(u64, u32, u32)| {
            let mut names = records[face as usize].family_names();
            let filed = key_source(names.nth(number as usize).unwrap_or_default());
            key_bytes(&filed).cmp(key_bytes(&source))
        };
        let before = sharing.partition_point(|name| order(name).is_lt());
        let length = sharing[before..].partition_point(|name| order(name).is_eq());
        &self.faces[start + before..start + before + length]
    }
}

/// The character whose glyph a face needs to draw `c`, as itemization counts
/// them: U+0020 for a space, and none for one that shaping hides. O(1).
fn needed(c: char) -> Option<char> {
    if is_default_ignorable(u32::from(c)) {
        return None;
    }
    let space = props::get(c).general_category == GeneralCategory::Zs && c != '\u{1680}';
    Some(if space { ' ' } else { c })
}

/// Whether a face that `has` some characters covers every one of `cluster`
/// ([`needed`]). O(n) for n characters.
pub(crate) fn covers(has: impl Fn(char) -> bool, cluster: &str) -> bool {
    cluster.chars().filter_map(needed).all(has)
}

/// The faces that cover a code point of each page of 256, and every face,
/// in collection order: 4 bytes for each page of Unicode, face, and page
/// that a face covers.
pub(crate) struct Pages {
    /// Where each page's faces start, then every face, then the end.
    starts: Vec<u32>,
    faces: Vec<FaceId>,
}

impl Pages {
    /// The pages of Unicode's code points, and the number that stands for
    /// every face.
    const ALL: usize = 0x11_0000 >> 8;

    /// The index of `records`. O(P + n) for the P pages of Unicode and the
    /// n that the faces cover.
    pub fn new(records: &[FaceRecord]) -> Pages {
        fn pages(face: &FaceRecord) -> impl Iterator<Item = usize> {
            face.coverage().pages().chain([Pages::ALL])
        }
        let mut starts = vec![0; Pages::ALL + 2];
        for page in records.iter().flat_map(pages) {
            starts[page + 1] += 1;
        }
        for page in 0..=Pages::ALL {
            starts[page + 1] += starts[page];
        }
        let mut next = starts.clone();
        let mut faces = vec![FaceId(0); starts[Pages::ALL + 1] as usize];
        for (id, face) in records.iter().enumerate() {
            for page in pages(face) {
                faces[next[page] as usize] = FaceId(id as u32);
                next[page] += 1;
            }
        }
        Pages { starts, faces }
    }

    /// The faces that cover a code point of the page of `c`, or every face
    /// without one. O(1).
    pub fn get(&self, c: Option<char>) -> &[FaceId] {
        let page = c.map_or(Pages::ALL, |c| c as usize >> 8);
        &self.faces[self.starts[page] as usize..self.starts[page + 1] as usize]
    }
}

/// Inline storage for the up to 3 OpenType script tags a complex shaper ranks
/// by, avoiding heap allocation on every run.
#[derive(Clone, Copy, Default)]
struct SmallTags {
    tags: [Tag; 4],
    len: u8,
}

impl PartialEq for SmallTags {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for SmallTags {}

impl SmallTags {
    const EMPTY: SmallTags = SmallTags {
        tags: [Tag([0; 4]); 4],
        len: 0,
    };

    #[inline]
    fn as_slice(&self) -> Option<&[Tag]> {
        (self.len > 0).then_some(&self.tags[..usize::from(self.len)])
    }
}

/// The script tags fallback ranks faces by for a run of `script`: for a
/// script that needs a complex shaper, whose `GSUB` and `GPOS` must know
/// it, those of its tags under which a font gets that shaper, as
/// [`own_shaper`] judges them (so not Myanmar's `mymr`); empty for a
/// script the default or Hangul shaper serves, where coverage alone
/// decides, as CSS Fonts 4 § 5.2 asks for shaping data only "if required
/// by the containing script". O(1).
fn ranking_tags(script: Script) -> SmallTags {
    // Common non-complex scripts never take a complex shaper; skip the Vec
    // allocation in `script_tags`.
    if matches!(
        script,
        Script::Latin
            | Script::Greek
            | Script::Cyrillic
            | Script::Han
            | Script::Hiragana
            | Script::Katakana
            | Script::Hangul
            | Script::Bopomofo
            | Script::Common
            | Script::Inherited
            | Script::Unknown
    ) {
        return SmallTags::EMPTY;
    }
    let mut out = SmallTags::EMPTY;
    for tag in script_tags(script) {
        if own_shaper(script, Some(tag)) && usize::from(out.len) < out.tags.len() {
            out.tags[usize::from(out.len)] = tag;
            out.len += 1;
        }
    }
    out
}

/// A face's rank within a fallback step, lower first: with `tags`, its
/// layout tables list one of them, as `has` tells, they do not, or it has only
/// `morx`; without, every face ranks alike. O(t) calls of `has` for t tags.
fn rank(morx_only: bool, has: impl Fn(Tag) -> bool, tags: Option<&[Tag]>) -> u8 {
    let Some(tags) = tags else {
        return 0;
    };
    if morx_only {
        2
    } else if tags.iter().any(|&tag| has(tag)) {
        0
    } else {
        1
    }
}

/// What of a run decides the faces fallback tries for it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct RunKind {
    /// The script tags its faces rank by ([`ranking_tags`]).
    tags: SmallTags,
    /// A CJK run's row, `None` when shown as emoji.
    row: Option<Row>,
    /// Whether it is shown with emoji presentation.
    emoji: bool,
}

impl RunKind {
    /// The sort of text it is of a [`Look`]: any, emoji, or a row's, one the
    /// fallback of a Han run and then each region's where it was chosen. O(1).
    fn sort(&self) -> usize {
        match self.row {
            _ if self.emoji => 1,
            None => 0,
            Some(Row { chosen: false, .. }) => 2,
            Some(Row { region, .. }) => {
                let at = REGIONS.iter().position(|&other| other == region);
                3 + at.expect("a row's region is one of them")
            }
        }
    }

    /// The faces of `step` of `look` for a run of this kind, in rank order.
    /// O(p × (t log s + log p)) for p faces, t tags, and s scripts.
    pub fn ranked<'a>(&self, look: &'a Look, step: usize) -> Vec<&'a Pick> {
        let mut picks: Vec<&Pick> = look.list(self.sort() * STEPS + step).collect();
        if let Some(tags) = self.tags.as_slice() {
            let has = |pick: &Pick, tag| look.pick_scripts(pick).binary_search(&tag).is_ok();
            picks.sort_by_key(|pick| rank(pick.morx_only, |tag| has(pick, tag), Some(tags)));
        }
        picks
    }

    /// Mixes the fields that distinguish this run kind into `state`. O(tags).
    #[inline]
    pub fn hash_into(&self, mix: impl Fn(u64, u64) -> u64, mut state: u64) -> u64 {
        let head = u64::from(self.emoji)
            | (u64::from(self.sort() as u8) << 1)
            | (u64::from(self.tags.len) << 8);
        state = mix(state, head);
        for tag in &self.tags.tags[..usize::from(self.tags.len)] {
            state = mix(state, u64::from(u32::from_be_bytes(tag.0)));
        }
        state
    }

    /// Appends bytes that no other kind has to `key`, length-prefixed. O(tags).
    pub fn write_key(&self, key: &mut StackKey) {
        let (region, chosen) = self.row.map_or(("", false), |row| (row.region, row.chosen));
        let len = 2 + region.len() + 4 * usize::from(self.tags.len);
        key.u32(len as u32);
        key.u8(self.emoji.into());
        key.u8(chosen.into());
        key.extend(region.as_bytes());
        for tag in &self.tags.tags[..usize::from(self.tags.len)] {
            key.extend(&tag.0);
        }
    }
}

/// The Noto CJK regions, as their family names end.
const REGIONS: [&str; 5] = ["SC", "TC", "HK", "JP", "KR"];

/// The row of a CJK run in the Linux defaults table (`docs/design.md`,
/// Discovery).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row {
    region: &'static str,
    /// The run's script or a language chose the row, rather than the
    /// Simplified Chinese fallback of a Han run no language names.
    chosen: bool,
}

/// The row of a run of `script`: Kana Japanese, Hangul Korean, Bopomofo
/// Traditional Chinese, and Han by the first of `languages` (BCP 47 tags)
/// whose tag gives a row, else Simplified Chinese, unchosen; `None` for
/// another script. O(tag lengths).
fn cjk_row(script: Script, languages: [&str; 3]) -> Option<Row> {
    let chosen = |region| Row {
        region,
        chosen: true,
    };
    match script {
        Script::Hiragana | Script::Katakana => Some(chosen("JP")),
        Script::Hangul => Some(chosen("KR")),
        Script::Bopomofo => Some(chosen("TC")),
        Script::Han => Some(languages.into_iter().find_map(language_region).map_or(
            Row {
                region: "SC",
                chosen: false,
            },
            chosen,
        )),
        _ => None,
    }
}

/// The languages of the Chinese macrolanguage `zh` (ISO 639-3), which take
/// the Chinese rows alone or as `zh`'s extended language subtag.
const CHINESE: [&str; 16] = [
    "cdo", "cjy", "cmn", "cnp", "cpx", "csp", "czh", "czo", "gan", "hak", "hsn", "lzh", "mnp",
    "nan", "wuu", "yue",
];

/// The region of BCP 47 tag `tag`'s row, in any case, `_` read as `-` and
/// a POSIX locale's codeset or modifier (`.UTF-8`, `@…`) cut off: Japanese
/// JP, Korean KR, and for Chinese (`zh`, a language of [`CHINESE`], or
/// `zh` with one of them as its extended language) a `Hans` or `Hant`
/// script subtag first, `Hans` SC and `Hant` HK in Hong Kong or Macao, or
/// for Cantonese (`yue`) without a region, else TC; without either, the
/// region, HK or MO HK, TW TC, others SC, except that Cantonese takes HK.
/// `None` for another language. O(tag length).
fn language_region(tag: &str) -> Option<&'static str> {
    let tag = tag.split(['.', '@']).next().unwrap_or("");
    let tag = tag.to_ascii_lowercase().replace('_', "-");
    let mut subtags = tag.split('-').peekable();
    let mut language = subtags.next()?;
    // An extended language subtag names the language itself (`zh-yue`).
    if language == "zh" {
        if let Some(&extended) = subtags.peek() {
            if CHINESE.contains(&extended) {
                language = extended;
                subtags.next();
            }
        }
    }
    match language {
        "ja" => return Some("JP"),
        "ko" => return Some("KR"),
        "zh" => {}
        _ if CHINESE.contains(&language) => {}
        _ => return None,
    }
    let (mut script, mut region) = (None, None);
    for subtag in subtags {
        let alphabetic = subtag.bytes().all(|b| b.is_ascii_alphabetic());
        match subtag.len() {
            // A singleton starts an extension or private use.
            1 => break,
            4 if alphabetic && script.is_none() && region.is_none() => script = Some(subtag),
            2 if alphabetic && region.is_none() => region = Some(subtag),
            3 if subtag.bytes().all(|b| b.is_ascii_digit()) && region.is_none() => {
                region = Some(subtag)
            }
            _ => {}
        }
    }
    let hong_kong = matches!(region, Some("hk" | "mo"));
    Some(match (script, language) {
        (Some("hans"), _) => "SC",
        (Some("hant"), _) if hong_kong => "HK",
        (Some("hant"), "yue") if region.is_none() => "HK",
        (Some("hant"), _) => "TC",
        (_, "yue") => "HK",
        _ if hong_kong => "HK",
        _ if region == Some("tw") => "TC",
        _ => "SC",
    })
}

/// The Noto family name forms that carry a CJK region, as family-key
/// prefixes with their display prefixes and styles: the pan-CJK Sans,
/// Sans Mono, and Serif families, and the Google Fonts Sans and Serif
/// subsets of one region each, slices of the same designs.
const NOTO_CJK: [(&str, &str, &str); 5] = [
    ("notosansmonocjk", "Noto Sans Mono CJK", "Sans Mono"),
    ("notosanscjk", "Noto Sans CJK", "Sans"),
    ("notoserifcjk", "Noto Serif CJK", "Serif"),
    ("notosans", "Noto Sans", "Sans"),
    ("notoserif", "Noto Serif", "Serif"),
];

/// The name form (its display prefix), style, and region of a Noto CJK
/// family, as the family index compares names, so case and spaces do not
/// matter: `Noto Sans CJK KR`, `Noto Sans Mono CJK KR`, `Noto Serif CJK
/// KR`, and the subsets `Noto Sans KR` and `Noto Serif KR`; `None` for
/// another family. O(name length).
fn noto_cjk(family: &str) -> Option<(&'static str, &'static str, &'static str)> {
    // Most names need no key to tell.
    let first = family.bytes().find(|&byte| byte != b' ')?;
    let key = matches!(first, b'n' | b'N').then(|| family_key(family))?;
    NOTO_CJK.into_iter().find_map(|(prefix, display, style)| {
        let region = key.strip_prefix(prefix)?;
        let region = REGIONS
            .into_iter()
            .find(|r| r.eq_ignore_ascii_case(region))?;
        Some((display, style, region))
    })
}

/// The alias step's families `added` with a CJK run's own `region` put,
/// in every name form of a style the aliases name, at the first Noto CJK
/// family of that style: before it when it is another region's, after it
/// when it is the run's own. So the run's region in any of a style's
/// forms comes before another region's family of the style, and a form
/// missing from the system leaves another to reach the run's region:
/// Fontconfig's alias lists name the regions in one order for every
/// language, or only one, so Japanese Han would otherwise take Korean
/// forms. Families before them, such as a Latin face for the run's
/// digits or a CJK face the user prefers, keep their place. O(a × l) for
/// a families of l bytes.
fn lead_with_region(added: Vec<Name>, region: &str) -> Vec<Name> {
    // The name forms of each style the aliases name, in their order.
    let mut styles: Vec<(&str, Vec<&str>)> = Vec::with_capacity(3);
    for (form, style, _) in added.iter().filter_map(|family| noto_cjk(&family.text)) {
        match styles.iter_mut().find(|(named, _)| *named == style) {
            Some((_, forms)) if !forms.contains(&form) => forms.push(form),
            Some(_) => {}
            None => styles.push((style, vec![form])),
        }
    }
    let mut done: Vec<&str> = Vec::with_capacity(styles.len());
    let mut out = Vec::with_capacity(added.len() + NOTO_CJK.len());
    for family in added {
        let first = noto_cjk(&family.text).filter(|(_, style, _)| !done.contains(style));
        let Some((form, style, other)) = first else {
            out.push(family);
            continue;
        };
        done.push(style);
        let forms = styles
            .iter()
            .find(|(named, _)| *named == style)
            .map_or(&[][..], |(_, forms)| forms.as_slice());
        let ours = forms
            .iter()
            .filter(|&&named| other != region || named != form)
            .map(|named| Name::new(&format!("{named} {region}")));
        if other == region {
            out.push(family);
            out.extend(ours);
        } else {
            out.extend(ours);
            out.push(family);
        }
    }
    out
}

/// The pattern of `families` with `query`'s weight and size after the pattern
/// rules of `config`. O(as for [`rules::Rules::apply`]).
fn edited(config: &Config, families: Vec<Name>, query: &Query) -> Pattern {
    let mut pattern = Pattern {
        family: families,
        weight: Some(rules::fontconfig_weight(query.weight)),
        size: query.size.map(f64::from),
        ..Pattern::default()
    };
    config.pattern_rules.apply(&mut pattern, None);
    pattern
}

/// How the font rules of `config` have `face` drawn at `weight` for a query
/// whose pattern is `pattern`. O(as for [`rules::Rules::apply`]).
fn rendering(config: &Config, pattern: &Pattern, face: &FaceRecord, weight: f32) -> Rendering {
    if config.font_rules.is_empty() {
        return rendering_of(&pattern.hint_style, &pattern.embedded_bitmap);
    }
    let family = if config.font_rules.reads_family() {
        face.family_names().map(Name::new).collect()
    } else {
        Vec::new()
    };
    let mut font = Pattern {
        family,
        weight: Some(rules::fontconfig_weight(weight)),
        size: pattern.size,
        hint_style: pattern.hint_style.clone(),
        embedded_bitmap: pattern.embedded_bitmap.clone(),
    };
    config.font_rules.apply(&mut font, Some(pattern));
    rendering_of(&font.hint_style, &font.embedded_bitmap)
}

/// Extracts [`Rendering`] from a pattern's hintstyle and embeddedbitmap lists. O(1).
fn rendering_of(hint_style: &[f64], embedded_bitmap: &[bool]) -> Rendering {
    let hint_style = hint_style.first().and_then(|&style| match style {
        0.0 => Some(HintStyle::None),
        1.0 => Some(HintStyle::Slight),
        2.0 => Some(HintStyle::Medium),
        3.0 => Some(HintStyle::Full),
        _ => None,
    });
    Rendering {
        hint_style,
        embedded_bitmap: embedded_bitmap.first().copied(),
    }
}

/// The default CJK family pairs for each region in [`REGIONS`].
const REGION_DEFAULTS: [[&str; 2]; 5] = [
    ["Noto Sans CJK SC", "Noto Sans SC"],
    ["Noto Sans CJK TC", "Noto Sans TC"],
    ["Noto Sans CJK HK", "Noto Sans HK"],
    ["Noto Sans CJK JP", "Noto Sans JP"],
    ["Noto Sans CJK KR", "Noto Sans KR"],
];

/// What `places` gives of the families that each step of fallback before the last
/// tries, for one sort of text after another ([`RunKind::sort`]): the query's,
/// those `pattern`, which the rules made of them, adds, and the Linux default's.
/// O(as for [`rules::Rules::apply`]), and `places` for a dozen lists.
fn steps(
    config: &Config,
    query: &Query,
    pattern: &Pattern,
    mut places: impl FnMut(&[Name]) -> Vec<u16>,
) -> Vec<Vec<u16>> {
    let given = query.names();
    let added: Vec<Name> = {
        let given: HashSet<&Name> = given.iter().collect();
        let added = pattern.family.iter().filter(|name| !given.contains(name));
        added.cloned().collect()
    };
    let alias = |name| edited(config, vec![Name::new(name)], query).family;
    // For `sans-serif` itself, the steps before try the alias's families.
    let text = match query.families == ["sans-serif"] {
        true => Vec::new(),
        false => alias("sans-serif"),
    };
    let mut emoji = alias("emoji");
    emoji.push(Name::new("Noto Color Emoji"));
    let default_names = |idx: usize| REGION_DEFAULTS[idx].map(Name::new);
    let (first, second) = (places(&given), places(&added));
    let mut lists = Vec::with_capacity(SORTS * STEPS + 1);
    // Only a row the script or a language chose reorders the aliases; Simplified
    // Chinese for an untagged Han run waits for the defaults step, so the aliases'
    // own order, as Fontconfig keeps it, comes first.
    let sc_default = default_names(0);
    for defaults in [&text[..], &emoji, &sc_default[..]] {
        lists.extend([first.clone(), second.clone(), places(defaults)]);
    }
    let has_noto_cjk = added.iter().any(|family| noto_cjk(&family.text).is_some());
    for (idx, &region) in REGIONS.iter().enumerate() {
        let led = if has_noto_cjk {
            places(&lead_with_region(added.clone(), region))
        } else {
            second.clone()
        };
        let defaults = if idx == 0 {
            lists[2 * STEPS + 2].clone()
        } else {
            places(&default_names(idx))
        };
        lists.extend([first.clone(), led, defaults]);
    }
    lists
}

/// What [`List::choose`] chose for a query.
#[derive(Default)]
struct Found {
    picks: Vec<Pick>,
    /// Flat script tags for all picks in `picks`.
    scripts: Vec<Tag>,
    /// Of each pick, what the style selected.
    faces: Vec<Selected>,
    /// The faces that don't load.
    failed: Vec<FaceId>,
    /// Whether one of them changed since it was recorded.
    outdated: bool,
}

impl List {
    /// `selected` as a pick, its file from `files`, to be drawn as `rendering`
    /// tells of its record and weight; `None` when it does not load. O(as for
    /// `rendering`), plus a face load.
    fn pick(
        &self,
        files: &Files,
        selected: Selected,
        rendering: impl Fn(&FaceRecord, f32) -> Rendering,
        all_scripts: Option<&mut Vec<Tag>>,
    ) -> Option<Pick> {
        let (id, weight, width, slope) = selected;
        let record = self.record(id);
        let file = files.of(record);
        let face = file.face(record.index)?;
        let scripts = match all_scripts {
            Some(buf) => {
                let start = buf.len() as u32;
                buf.extend(record.scripts());
                (start, (buf.len() - start as usize) as u16)
            }
            None => (0, 0),
        };
        Some(Pick {
            file,
            index: record.index,
            weight,
            width,
            slope,
            axes: record.axes,
            rendering: rendering(record, weight),
            colour: color::has_color(&face),
            morx_only: record.morx_only,
            scripts,
        })
    }

    /// The record of face `id`. O(1).
    fn record(&self, id: FaceId) -> &FaceRecord {
        &self.records()[id.0 as usize]
    }

    /// The face that `query`'s style selects in `family`, one that loads, by its
    /// place in `found`, to which it is added, to be drawn as `rendering` tells.
    /// O(l + log n + g) expected for a family of l bytes and g faces looked up
    /// among n names, plus a face load, again for each that fails to load.
    fn choose(
        &self,
        files: &Files,
        query: &Query,
        rendering: impl Fn(&FaceRecord, f32) -> Rendering,
        family: &Name,
        found: &mut Found,
    ) -> Option<u16> {
        loop {
            let own = self.families().get(self.records(), family).iter();
            let own = own.filter(|id| !found.failed.contains(id));
            let selected = select(own.map(|&id| (id, self.record(id))), query)?;
            if let Some(known) = found.faces.iter().position(|face| *face == selected) {
                return Some(known as u16);
            }
            match self.pick(files, selected, &rendering, Some(&mut found.scripts)) {
                Some(pick) => {
                    let place = u16::try_from(found.picks.len()).ok()?;
                    found.picks.push(pick);
                    found.faces.push(selected);
                    return Some(place);
                }
                None => {
                    let face = self.record(selected.0);
                    found.outdated |= !files::holds(face.path(), face.size, face.mtime);
                    found.failed.push(selected.0);
                }
            }
        }
    }

    /// The first face of [`List::look`]'s last list, returned directly as a
    /// [`Match`] without building a [`Pick`] or checking colour/script tables.
    /// O(r + f × (l + log n + g)) expected, as there.
    pub(super) fn match_one(&self, config: &Config, files: &Files, query: &Query) -> Option<Match> {
        let pattern = edited(config, query.names(), query);
        let mut failed: Vec<FaceId> = Vec::new();
        for family in &pattern.family {
            let own = self.families().get(self.records(), family);
            if own.is_empty() {
                continue;
            }
            loop {
                let candidates = own
                    .iter()
                    .filter(|id| !failed.contains(id))
                    .map(|&id| (id, self.record(id)));
                let Some((id, weight, width, slope)) = select(candidates, query) else {
                    break;
                };
                let record = self.record(id);
                let file = files.of(record);
                if let Some(face) = file.face(record.index) {
                    return Some(Match {
                        face,
                        path: file.path.clone(),
                        index: record.index,
                        weight,
                        width,
                        slope,
                        variations: axis_variations(record.axes, weight, width, slope),
                        rendering: rendering(config, &pattern, record, weight),
                    });
                }
                failed.push(id);
            }
        }
        None
    }

    /// The look of `query` under `config`: the face its style selects in each
    /// family that a step of fallback before the last tries, for each sort of
    /// text, a face of an earlier step left out of later ones; and in each of
    /// `query`'s families after the pattern rules. Every face loads: one that does
    /// not is passed over, as CSS treats a face whose font data is invalid as
    /// absent. When `rest_unused` is `true`, opened faces are rested before
    /// returning; active query callers pass `false` and rest them after
    /// extracting the faces they keep. O(r + f × (l + log n + g)) expected for
    /// the rules' cost r ([`rules::Rules::apply`]) for the query and for each
    /// face, and f families of l bytes and at most g faces, looked up among n
    /// names, plus a face load for each, again for each that fails to load.
    pub(super) fn look(
        &self,
        config: &Config,
        files: &Files,
        query: &Query,
        rest_unused: bool,
    ) -> Look {
        let pattern = edited(config, query.names(), query);
        let rendering = |face: &_, weight| rendering(config, &pattern, face, weight);
        let mut found = Found::default();
        let mut chosen: HashMap<Name, Option<u16>, Seed> = HashMap::default();
        let mut place = |family: &Name| match chosen.get(family) {
            Some(&known) => known,
            None => {
                let place = self.choose(files, query, rendering, family, &mut found);
                *chosen.entry(family.clone()).or_insert(place)
            }
        };
        let mut places = |families: &[Name]| families.iter().filter_map(&mut place).collect();
        let mut lists = steps(config, query, &pattern, &mut places);
        let mut matched = places(&pattern.family);
        let mut seen = HashSet::new();
        matched.retain(|&place| seen.insert(place));
        lists.push(matched);
        if rest_unused {
            // Most of them no text comes to.
            found.picks.iter().for_each(|pick| pick.file.rest());
        }
        for steps in lists.chunks_exact_mut(STEPS) {
            let mut seen = HashSet::new();
            for step in steps {
                step.retain(|&place| seen.insert(found.faces[usize::from(place)].0));
            }
        }
        let total: usize = lists.iter().map(Vec::len).sum();
        let mut entries = Vec::with_capacity(total);
        let mut offsets = [0u32; MATCHED + 2];
        for (at, list) in lists.iter().enumerate() {
            entries.extend_from_slice(list);
            offsets[at + 1] = entries.len() as u32;
        }
        Look {
            picks: found.picks,
            scripts: found.scripts,
            entries,
            offsets,
            outdated: found.outdated,
        }
    }

    /// The face of fallback's last step for `cluster` of a run of `kind`:
    /// among the faces that load, from `files`, the best ranked first face that
    /// covers it, its family narrowed by `query`'s style among its covering
    /// faces; `None` when no face covers it. Ranks by layout-table support for
    /// complex scripts, then by CJK region orthography coverage for a CJK row
    /// (with Hong Kong preferring Traditional Chinese over other regions). For
    /// clusters with visible characters, at most [`MAX_BLANK_TRIED`] faces
    /// whose glyphs for them draw nothing are passed over while any drawing
    /// face covers the cluster, keeping the first blank face as a last resort.
    /// O(p × n + g) expected for the p faces that cover a code point of the
    /// page of the cluster's first character that needs a glyph, its n
    /// characters, and the family's g faces, again for each face that fails to
    /// load or draws nothing (at most [`MAX_BLANK_TRIED`] blank faces), plus
    /// [`Pages::new`] the first time, [`face_draws`] for candidates tried, and
    /// as for `rendering`.
    pub(super) fn covering(
        &self,
        files: &Files,
        query: &Query,
        cluster: &str,
        kind: &RunKind,
        mut rendering: impl FnMut(&FaceRecord, f32) -> Rendering,
    ) -> Option<Pick> {
        let faces = self.pages().get(cluster.chars().find_map(needed));
        if faces.is_empty() {
            return None;
        }
        let tags = kind.tags.as_slice();
        let region = kind.row.map(|row| row.region);
        let visible = cluster.chars().filter_map(needed).any(expects_ink);
        let mut failed: Option<HashSet<FaceId, Seed>> = None;
        let mut blank: Option<Pick> = None;
        let mut blank_tried = 0usize;
        loop {
            let fits = |id: &FaceId| {
                failed.as_ref().is_none_or(|failed| !failed.contains(id)) && {
                    let coverage = self.record(*id).coverage();
                    covers(|c| coverage.contains(c), cluster)
                }
            };
            let rank = |id: &FaceId| {
                let face = self.record(*id);
                let script = rank(face.morx_only, |tag| face.has_script(tag), tags);
                let language = region.map_or(0, |r| region_rank(face.coverage(), r));
                (script, language)
            };
            let Some(first) = faces.iter().copied().filter(fits).min_by_key(rank) else {
                return blank;
            };
            let family = match self.record(first).family_names().next() {
                Some(name) => self
                    .families()
                    .get_str(self.records(), name, name_hash(name)),
                None => &[first],
            };
            let faces = family.iter().copied().filter(fits);
            let Some(selected) = select(faces.map(|id| (id, self.record(id))), query) else {
                return blank;
            };
            let (id, weight, width, slope) = selected;
            let record = self.record(id);
            let file = files.of(record);
            if let Some(face) = file.face(record.index) {
                let draws = !visible || face_draws(Arc::clone(&face), cluster);
                if draws {
                    if let Some(skipped) = blank {
                        skipped.file.rest();
                    }
                    return Some(Pick {
                        file,
                        index: record.index,
                        weight,
                        width,
                        slope,
                        axes: record.axes,
                        rendering: rendering(record, weight),
                        colour: color::has_color(&face),
                        morx_only: record.morx_only,
                        scripts: (0, 0),
                    });
                }
                blank_tried += 1;
                if blank.is_none() {
                    blank = Some(Pick {
                        file,
                        index: record.index,
                        weight,
                        width,
                        slope,
                        axes: record.axes,
                        rendering: rendering(record, weight),
                        colour: color::has_color(&face),
                        morx_only: record.morx_only,
                        scripts: (0, 0),
                    });
                } else {
                    file.rest();
                }
                if blank_tried >= MAX_BLANK_TRIED {
                    return blank;
                }
            }
            failed
                .get_or_insert_with(HashSet::default)
                .insert(selected.0);
        }
    }
}

/// The most blank-glyph faces [`List::covering`] opens and passes over before
/// returning the first blank face as a last resort, bounding fallback work in
/// directories of blank fonts.
const MAX_BLANK_TRIED: usize = 32;

/// How well `coverage` fits a CJK `region`, lower first: 0 when it covers the
/// region's representative orthography, 1 for a Hong Kong run when it covers
/// Traditional Chinese, and 2 otherwise. O(1).
fn region_rank(coverage: Coverage<'_>, region: &str) -> u8 {
    if covers_region(coverage, region) {
        0
    } else if region == "HK" && covers_region(coverage, "TC") {
        1
    } else {
        2
    }
}

/// Whether `coverage` holds the representative orthography characters of a CJK
/// `region`: Simplified Chinese, Traditional Chinese, Hong Kong Chinese,
/// Japanese, or Korean. O(1).
fn covers_region(coverage: Coverage<'_>, region: &str) -> bool {
    let sample: &[char] = match region {
        "SC" => &['这', '们', '为', '时', '说', '产', '进', '还'],
        "TC" => &['說', '產', '嗎', '呢', '吧', '啊', '這', '為'],
        "HK" => &['嘅', '咗', '喺', '啲', '嘢', '邨'],
        "JP" => &['あ', 'い', 'ん', 'ア', 'イ', '込', '働'],
        "KR" => &['가', '나', '다', '한', '글'],
        _ => return false,
    };
    sample.iter().all(|&c| coverage.contains(c))
}

/// Whether a glyph for `c`, after [`needed`], is expected to draw something
/// rather than be intentionally blank, as spaces, controls, Hangul fillers,
/// and Braille blank are. O(1).
fn expects_ink(c: char) -> bool {
    let props = props::get(c);
    !matches!(c, ' ' | '\u{2800}')
        && !props.default_ignorable
        && !matches!(
            props.general_category,
            GeneralCategory::Cc | GeneralCategory::Cf | GeneralCategory::Zl | GeneralCategory::Zp
        )
}

/// Whether `face` draws something for every visible character of `cluster`:
/// a colour glyph, an `EBDT` bitmap record, or an outline with non-zero
/// extents. O(n) times [`Face::glyph`], [`color::has_color_glyph`],
/// [`bitmap::has_coverage_record`], and [`FaceInstance::extents`] for n
/// characters.
fn face_draws(face: Arc<Face>, cluster: &str) -> bool {
    let instance = FaceInstance::new(face, &[]);
    let mut scratch = Scratch::default();
    cluster
        .chars()
        .filter_map(needed)
        .filter(|&c| expects_ink(c))
        .all(|c| {
            let Some(glyph) = instance.face().glyph(c) else {
                return false;
            };
            color::has_color_glyph(instance.face(), glyph)
                || bitmap::has_coverage_record(instance.face(), glyph)
                || instance
                    .extents(glyph, &mut scratch)
                    .is_some_and(|extents| extents.width != 0 || extents.height != 0)
        })
}

/// The axis values that set a face with `axes` to the chosen style. O(1).
fn axis_variations(axes: Axes, weight: f32, width: f32, slope: Chosen) -> Vec<Setting> {
    if axes.0 == 0 {
        return Vec::new();
    }
    let (slant, italic) = match slope {
        Chosen::Oblique(angle) => (-angle, 0.0),
        Chosen::Italic(value) => (0.0, value),
    };
    let values = [
        (Axes::WGHT, b"wght", weight),
        (Axes::WDTH, b"wdth", width),
        (Axes::SLNT, b"slnt", slant),
        (Axes::ITAL, b"ital", italic),
    ];
    let own = values.iter().filter(|(axis, ..)| axes.has(*axis));
    own.map(|&(_, tag, value)| (Tag::new(tag), value)).collect()
}

impl Pick {
    /// The axis values that set its face to the chosen style. O(1).
    pub fn variations(&self) -> Vec<Setting> {
        axis_variations(self.axes, self.weight, self.width, self.slope)
    }

    /// The match of it from an already-opened `face`. O(path length).
    fn found_with_face(&self, face: Arc<Face>) -> Match {
        Match {
            face,
            path: self.file.path.clone(),
            index: self.index,
            weight: self.weight,
            width: self.width,
            slope: self.slope,
            variations: self.variations(),
            rendering: self.rendering,
        }
    }

    /// The match of it, `None` when its face does not load. O(path length), and a
    /// face load.
    fn found(&self) -> Option<Match> {
        Some(self.found_with_face(self.file.face(self.index)?))
    }
}

impl FontCollection {
    /// The face for `query`: its families after the pattern rules, the
    /// first with faces narrowed by style; `None` when no family has
    /// faces. One that fails to load is passed over. O(k) expected on a
    /// cached query of k bytes, else O(as for `FontCollection::look` or
    /// `List::match_one`), and a face load.
    pub fn match_face(&self, query: &Query) -> Option<Match> {
        self.match_cached(query, |key| match self.look_for_match(query, key) {
            Some((look, needs_rest)) => {
                let found = look.list(MATCHED).find_map(Pick::found);
                if needs_rest {
                    look.picks.iter().for_each(|pick| pick.file.rest());
                }
                found
            }
            None => self.list().match_one(self.config(), &self.files, query),
        })
    }

    /// The face for `cluster`, a grapheme cluster of a run of `script` in
    /// `language` (a BCP 47 tag, empty when unknown), shown with emoji
    /// presentation when `emoji`. The first face that covers it, from:
    /// `query`'s families; then the families the pattern rules add, where
    /// a Han, Kana, Hangul, or Bopomofo run not shown as emoji, whose row
    /// its script or a language chose, has its row's region put, in every
    /// name form of a style the aliases name, at the first Noto CJK family
    /// of that style, before it when it is another region's and after it
    /// when it is the run's own; then the Linux default: for emoji the
    /// `emoji` alias's families and Noto Color Emoji, for a CJK run Noto
    /// Sans CJK and Noto Sans of its row (Kana Japanese, Hangul Korean,
    /// Bopomofo Traditional Chinese, Han by `language`, else the caller's
    /// interface language, else the locale's, else Simplified Chinese), and
    /// otherwise the `sans-serif` alias's families; then any face, the best
    /// ranked covering face's family narrowed by style among its covering
    /// faces, ranking by layout-table support for complex scripts, then by CJK
    /// region coverage for a CJK run (Hong Kong preferring Traditional Chinese
    /// ahead of other regions), and passing over at most 32 faces whose glyphs
    /// for visible characters draw nothing while any drawing face covers it.
    /// Within each step the faces rank as the module describes. `None` when
    /// no face covers it. One that fails to load is passed over. O(k) expected
    /// on a cached call of k bytes, else O(as for `FontCollection::look`), a
    /// face load for each face tried, and n lookups in each for n characters;
    /// and when the last step runs, O(as for `List::covering`) and the font
    /// rules.
    pub fn fallback(
        &self,
        query: &Query,
        cluster: &str,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Option<Match> {
        self.fallback_cached(query, cluster, script, language, emoji, || {
            let kind = self.run_kind(script, language, emoji);
            let (look, needs_rest) = self.look_with(query, false);
            let sort = kind.sort();
            let mut found = None;
            for step in 0..STEPS {
                let mut check = |pick: &Pick| -> Option<Match> {
                    let face = pick.file.face(pick.index)?;
                    covers(|c| face.glyph(c).is_some(), cluster).then(|| pick.found_with_face(face))
                };
                if kind.tags.as_slice().is_none() {
                    if let Some(m) = look.list(sort * STEPS + step).find_map(&mut check) {
                        found = Some(m);
                        break;
                    }
                } else if let Some(m) = kind.ranked(&look, step).into_iter().find_map(&mut check) {
                    found = Some(m);
                    break;
                }
            }
            if needs_rest {
                look.picks.iter().for_each(|pick| pick.file.rest());
            }
            if let Some(m) = found {
                return Some(m);
            }
            let list = self.list();
            let mut pattern: Option<Pattern> = None;
            let pick = list.covering(&self.files, query, cluster, &kind, |face, weight| {
                let config = self.config();
                if config.font_rules.is_empty() && !config.pattern_rules.has_rendering_edits() {
                    return Rendering::default();
                }
                if !config.pattern_rules.has_rendering_edits() && !config.font_rules.reads_request()
                {
                    let empty = Pattern {
                        size: query.size.map(f64::from),
                        ..Pattern::default()
                    };
                    return rendering(config, &empty, face, weight);
                }
                let pat = pattern.get_or_insert_with(|| edited(config, query.names(), query));
                rendering(config, pat, face, weight)
            })?;
            pick.found()
        })
    }

    /// The faces fallback tries for the clusters of a run of `script` in
    /// `language` (a BCP 47 tag, empty when unknown), shown with emoji
    /// presentation when `emoji`, by step, in the order
    /// [`FontCollection::fallback`] tries them before its last step: the
    /// face `query`'s style selects in each of its families, in each family
    /// the pattern rules add, and in each of the Linux default's families,
    /// each step ranked as the module describes. A face of an earlier step
    /// is left out of later ones. The faces are loaded, and one that fails
    /// to load is passed over. Paragraph layout orders a style's faces by
    /// presentation from these. O(as for `FontCollection::look`), and a face
    /// load for each face.
    pub fn fallback_chain(
        &self,
        query: &Query,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> [Vec<Match>; STEPS] {
        let kind = self.run_kind(script, language, emoji);
        let (look, needs_rest) = self.look_with(query, false);
        let out = std::array::from_fn(|step| {
            let picks = kind.ranked(&look, step).into_iter();
            picks.filter_map(Pick::found).collect()
        });
        if needs_rest {
            look.picks.iter().for_each(|pick| pick.file.rest());
        }
        out
    }

    /// What of a run of `script` in `language`, shown as emoji when
    /// `emoji`, decides the faces fallback tries. O(tag lengths) for a Han
    /// run's `language` and the caller's, else O(1).
    pub(super) fn run_kind(&self, script: Script, language: &str, emoji: bool) -> RunKind {
        let options = &self.options;
        let languages = [language, &options.language, &options.environment.locale];
        RunKind {
            tags: ranking_tags(script),
            row: cjk_row(script, languages).filter(|_| !emoji),
            emoji,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_keys_of_ascii_names_fold_as_unicode_does() {
        let ascii: String = (0..0x80u8).map(char::from).collect();
        let folded: String = case::fold(&ascii, "")
            .chars()
            .filter(|&c| c != ' ')
            .collect();
        assert_eq!(family_key(&ascii), folded);
        assert_eq!(family_key("Noto Sans CJK JP"), "notosanscjkjp");
        assert_eq!(family_key("Ärger Sans"), "ärgersans");
        // The index files a name by the FNV-1a hash of its key's bytes.
        let fnv = |key: String| {
            key.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            })
        };
        for name in [
            &*ascii,
            "Noto Sans CJK JP",
            "NOTO sans cjkJP ",
            "Ärger Sans",
        ] {
            assert_eq!(
                key_hash(&key_source(name)),
                fnv(family_key(name)),
                "{name:?}"
            );
        }
    }

    #[test]
    fn ranks_by_layout_tables_for_complex_shapers_only() {
        let tags = |script| {
            ranking_tags(script)
                .as_slice()
                .map(|tags| tags.iter().map(|t| t.0).collect::<Vec<_>>())
        };
        let some = |tags: &[&[u8; 4]]| Some(tags.iter().map(|t| **t).collect::<Vec<_>>());
        assert_eq!(tags(Script::Arabic), some(&[b"arab"]));
        assert_eq!(tags(Script::Syriac), some(&[b"syrc"]));
        assert_eq!(tags(Script::Devanagari), some(&[b"dev3", b"dev2", b"deva"]));
        // A font listing only `mymr` gets the default shaper.
        assert_eq!(tags(Script::Myanmar), some(&[b"mym2"]));
        for script in [
            Script::Latin,
            Script::Greek,
            Script::Cyrillic,
            Script::Han,
            Script::Hiragana,
            Script::Hangul,
            Script::Thaana,
            Script::Common,
            Script::Inherited,
            Script::Unknown,
        ] {
            assert_eq!(tags(script), None, "{script:?}");
        }
    }

    #[test]
    fn maps_language_tags_to_rows() {
        for (tag, region) in [
            ("ja", Some("JP")),
            ("ja-JP", Some("JP")),
            ("ko_KR", Some("KR")),
            ("zh", Some("SC")),
            ("zh-CN", Some("SC")),
            ("zh-SG", Some("SC")),
            ("zh-TW", Some("TC")),
            ("zh-HK", Some("HK")),
            ("zh-MO", Some("HK")),
            ("zh-Hant", Some("TC")),
            ("ZH-HANT-HK", Some("HK")),
            // The script subtag decides before the region.
            ("zh-Hans-HK", Some("SC")),
            ("zh-Hans-TW", Some("SC")),
            ("zh-Hant-CN", Some("TC")),
            // Cantonese without a script subtag is Hong Kong's.
            ("yue", Some("HK")),
            ("yue-CN", Some("HK")),
            ("yue-Hant", Some("HK")),
            ("yue-Hans", Some("SC")),
            ("zh-yue", Some("HK")),
            ("zh-yue-Hans", Some("SC")),
            // Mandarin and Literary Chinese follow the `zh` rules.
            ("cmn", Some("SC")),
            ("cmn-TW", Some("TC")),
            ("cmn-Hant-HK", Some("HK")),
            ("lzh", Some("SC")),
            ("zh-lzh-Hant", Some("TC")),
            ("zh-419", Some("SC")),
            // Private use is not a region.
            ("zh-x-hk", Some("SC")),
            // As documented: `Hant` Cantonese without a region, and
            // Cantonese with another script subtag, take HK.
            ("yue-Latn", Some("HK")),
            ("yue-Hant-TW", Some("TC")),
            // Other Chinese languages, alone or as extended languages.
            ("nan-TW", Some("TC")),
            ("zh-nan-TW", Some("TC")),
            ("hak-TW", Some("TC")),
            ("wuu", Some("SC")),
            // A POSIX locale name, its codeset and modifier cut off.
            ("zh_TW.UTF-8", Some("TC")),
            ("zh_HK@stroke", Some("HK")),
            ("ja_JP.eucJP", Some("JP")),
            ("en", None),
            ("", None),
        ] {
            assert_eq!(language_region(tag), region, "{tag}");
        }
    }

    #[test]
    fn chooses_rows_by_script_then_language() {
        let row = |script, languages| cjk_row(script, languages);
        let chosen = |region| {
            Some(Row {
                region,
                chosen: true,
            })
        };
        assert_eq!(row(Script::Katakana, ["zh-CN", "", ""]), chosen("JP"));
        assert_eq!(row(Script::Hangul, ["ja", "", ""]), chosen("KR"));
        assert_eq!(row(Script::Bopomofo, ["", "", ""]), chosen("TC"));
        // A run tagged `en` falls through to the interface language, then
        // the locale.
        assert_eq!(row(Script::Han, ["en", "ja", "ko"]), chosen("JP"));
        assert_eq!(row(Script::Han, ["en", "", "zh-HK"]), chosen("HK"));
        // No language: Simplified Chinese, not chosen.
        assert_eq!(
            row(Script::Han, ["en", "", "en-US"]),
            Some(Row {
                region: "SC",
                chosen: false
            })
        );
        assert_eq!(row(Script::Latin, ["ja", "", ""]), None);
    }

    #[test]
    fn puts_the_run_s_region_first_in_each_style() {
        let lead = |families: &[&str], region| {
            let families = families.iter().map(|name| Name::new(name)).collect();
            let led = lead_with_region(families, region).into_iter();
            led.map(|name| name.text.to_string()).collect::<Vec<_>>()
        };
        // Before each style's first Noto CJK family, when another region's.
        assert_eq!(
            lead(
                &[
                    "Comic Mono",
                    "Noto Serif CJK KR",
                    "Noto Sans CJK KR",
                    "Noto Sans CJK SC"
                ],
                "JP"
            ),
            [
                "Comic Mono",
                "Noto Serif CJK JP",
                "Noto Serif CJK KR",
                "Noto Sans CJK JP",
                "Noto Sans CJK KR",
                "Noto Sans CJK SC",
            ]
        );
        // A style whose first family is the run's region keeps it first.
        assert_eq!(
            lead(&["Noto Sans CJK JP", "Noto Sans CJK KR"], "JP"),
            ["Noto Sans CJK JP", "Noto Sans CJK KR"]
        );
        // The pan-CJK families and the Google Fonts subsets of a style are
        // one style: the run's region in each form comes before another
        // region's family of the style, whichever form comes first.
        assert_eq!(
            lead(&["Noto Sans KR", "Noto Sans CJK KR"], "JP"),
            [
                "Noto Sans JP",
                "Noto Sans CJK JP",
                "Noto Sans KR",
                "Noto Sans CJK KR"
            ]
        );
        assert_eq!(
            lead(&["Noto Sans CJK JP", "Noto Sans KR"], "JP"),
            ["Noto Sans CJK JP", "Noto Sans JP", "Noto Sans KR"]
        );
        // The subsets match in any case and spacing; other families are
        // not Noto CJK.
        assert_eq!(
            lead(
                &[
                    "noto sans KR",
                    "NotoSerifTC",
                    "Noto Sans Mono CJK HK",
                    "Noto Sans"
                ],
                "SC"
            ),
            [
                "Noto Sans SC",
                "noto sans KR",
                "Noto Serif SC",
                "NotoSerifTC",
                "Noto Sans Mono CJK SC",
                "Noto Sans Mono CJK HK",
                "Noto Sans",
            ]
        );
        assert_eq!(noto_cjk("Noto Sans Symbols"), None);
        assert_eq!(noto_cjk("Noto Sans CJK"), None);
    }
}

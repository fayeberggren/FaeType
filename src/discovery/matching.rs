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
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::record::{Axes, FaceRecord, Interval};
use super::rules::{self, Pattern};
use super::{FaceId, FontCollection};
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

/// A matched face and the style values chosen within it.
#[derive(Clone, Debug, PartialEq)]
pub struct Match {
    pub face: FaceId,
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

/// The first value of `intervals` that `steps` reach. O(s × i) for s steps
/// and i intervals.
fn search(intervals: &[Interval], steps: &[Step]) -> Option<f32> {
    for step in steps {
        let reached = intervals
            .iter()
            .filter_map(|&interval| step.first(interval));
        let best = match step.ascending {
            true => reached.min_by(f32::total_cmp),
            false => reached.max_by(f32::total_cmp),
        };
        if best.is_some() {
            return best;
        }
    }
    None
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

/// The weight search for `desired` (§ 5.2, `font-weight`). O(1).
fn weight_steps(desired: f32) -> Vec<Step> {
    if (400.0..=500.0).contains(&desired) {
        vec![
            step(desired, 500.0, false, false, true),
            step(-INFINITY, desired, false, true, false),
            step(500.0, INFINITY, true, false, true),
        ]
    } else if desired < 400.0 {
        vec![
            step(-INFINITY, desired, false, false, false),
            step(desired, INFINITY, true, false, true),
        ]
    } else {
        vec![
            step(desired, INFINITY, false, false, true),
            step(-INFINITY, desired, false, true, false),
        ]
    }
}

/// Which style values a step searches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Italic,
    Oblique,
}

/// The style search for `slope` (§ 5.2, `font-style`), for a
/// non-negative oblique angle; a negative one is mirrored by the caller.
/// O(1).
fn style_steps(slope: Slope) -> Vec<(Kind, Step)> {
    use Kind::{Italic as I, Oblique as O};
    match slope {
        Slope::Italic => vec![
            (I, step(1.0, INFINITY, false, false, true)),
            (I, step(0.0, 1.0, true, true, false)),
            (O, step(11.0, INFINITY, false, false, true)),
            (O, step(0.0, 11.0, true, true, false)),
            (I, step(-INFINITY, 0.0, false, false, false)),
            (O, step(-INFINITY, 0.0, false, false, false)),
        ],
        Slope::Oblique(angle) if angle >= 11.0 => vec![
            (O, step(angle, INFINITY, false, false, true)),
            (O, step(0.0, angle, true, true, false)),
            (I, step(1.0, INFINITY, false, false, true)),
            (I, step(0.0, 1.0, true, true, false)),
            (O, step(-INFINITY, 0.0, false, false, false)),
            (I, step(-INFINITY, 0.0, false, false, false)),
        ],
        // The italic step "less than 1 … followed by above 1" leaves out 1
        // itself, an italic face's value; it is taken with the first part.
        Slope::Oblique(angle) => vec![
            (O, step(angle, angle, false, false, true)),
            (O, step(0.0, angle, true, true, false)),
            (O, step(angle, INFINITY, true, false, true)),
            (I, step(0.0, 1.0, true, false, false)),
            (I, step(1.0, INFINITY, true, false, true)),
            (O, step(-INFINITY, 0.0, false, false, false)),
            (I, step(-INFINITY, 0.0, false, false, false)),
        ],
        Slope::Normal => vec![
            (O, step(0.0, INFINITY, false, false, true)),
            (I, step(0.0, INFINITY, false, false, true)),
            (O, step(-INFINITY, 0.0, false, true, false)),
            (I, step(-INFINITY, 0.0, false, true, false)),
        ],
    }
}

/// `interval` negated.
fn mirror(interval: Interval) -> Interval {
    Interval {
        min: -interval.max,
        max: -interval.min,
    }
}

/// The slope value the style search finds among `faces`. O(f) for f
/// faces.
fn style_search(faces: &[(FaceId, &FaceRecord)], slope: Slope) -> Option<Chosen> {
    let mirrored = matches!(slope, Slope::Oblique(angle) if angle < 0.0);
    let slope = match slope {
        Slope::Oblique(angle) => Slope::Oblique(angle.abs()),
        other => other,
    };
    let italics: Vec<Interval> = faces.iter().filter_map(|(_, f)| f.italic).collect();
    let obliques: Vec<Interval> = faces
        .iter()
        .filter_map(|(_, f)| f.oblique)
        .map(|o| if mirrored { mirror(o) } else { o })
        .collect();
    for (kind, step) in style_steps(slope) {
        match kind {
            Kind::Italic => {
                if let Some(value) = search(&italics, &[step]) {
                    return Some(Chosen::Italic(value));
                }
            }
            Kind::Oblique => {
                if let Some(value) = search(&obliques, &[step]) {
                    return Some(Chosen::Oblique(if mirrored { -value } else { value }));
                }
            }
        }
    }
    None
}

/// A face style matching selected, with the weight, width, and slope it
/// chose.
pub(super) type Selected = (FaceId, f32, f32, Chosen);

/// The face CSS style matching selects among `faces`, given in collection
/// order, and the values chosen. O(f) for f faces.
pub(crate) fn select<'a>(
    faces: impl Iterator<Item = (FaceId, &'a FaceRecord)>,
    query: &Query,
) -> Option<Selected> {
    let mut set: Vec<(FaceId, &FaceRecord)> = faces.collect();
    let widths: Vec<Interval> = set.iter().map(|(_, f)| f.width).collect();
    let width = search(&widths, &width_steps(query.width))?;
    set.retain(|(_, f)| f.width.contains(width));
    let slope = style_search(&set, query.slope)?;
    set.retain(|(_, f)| match slope {
        Chosen::Italic(value) => f.italic.is_some_and(|i| i.contains(value)),
        Chosen::Oblique(value) => f.oblique.is_some_and(|o| o.contains(value)),
    });
    let weights: Vec<Interval> = set.iter().map(|(_, f)| f.weight).collect();
    let weight = search(&weights, &weight_steps(query.weight))?;
    set.retain(|(_, f)| f.weight.contains(weight));
    let bold = query.weight >= 600.0;
    let &(face, _) = set.iter().find(|(_, f)| f.bold == bold).or(set.first())?;
    Some((face, weight, width, slope))
}

/// The axis values that set `face` to the chosen style. O(1).
pub(super) fn variations(
    face: &FaceRecord,
    weight: f32,
    width: f32,
    slope: Chosen,
) -> Vec<Setting> {
    let mut out = Vec::new();
    if face.axes.has(Axes::WGHT) {
        out.push((Tag::new(b"wght"), weight));
    }
    if face.axes.has(Axes::WDTH) {
        out.push((Tag::new(b"wdth"), width));
    }
    let (slant, italic) = match slope {
        Chosen::Oblique(angle) => (-angle, 0.0),
        Chosen::Italic(value) => (0.0, value),
    };
    if face.axes.has(Axes::SLNT) {
        out.push((Tag::new(b"slnt"), slant));
    }
    if face.axes.has(Axes::ITAL) {
        out.push((Tag::new(b"ital"), italic));
    }
    out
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
        let source = key_source(&name.text);
        let start = self.names.partition_point(|&(filed, ..)| filed < name.hash);
        let sharing = self.names[start..].partition_point(|&(filed, ..)| filed == name.hash);
        let sharing = &self.names[start..start + sharing];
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

/// Whether `face` covers every character of `cluster` ([`needed`]). O(n)
/// for n characters.
pub(crate) fn covers(face: &FaceRecord, cluster: &str) -> bool {
    let mut needed = cluster.chars().filter_map(needed);
    needed.all(|c| face.coverage().contains(c))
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

/// The script tags fallback ranks faces by for a run of `script`: for a
/// script that needs a complex shaper, whose `GSUB` and `GPOS` must know
/// it, those of its tags under which a font gets that shaper, as
/// [`own_shaper`] judges them (so not Myanmar's `mymr`); `None` for a
/// script the default or Hangul shaper serves, where coverage alone
/// decides, as CSS Fonts 4 § 5.2 asks for shaping data only "if required
/// by the containing script". O(1).
fn ranking_tags(script: Script) -> Option<Vec<Tag>> {
    let tags: Vec<Tag> = script_tags(script)
        .into_iter()
        .filter(|&tag| own_shaper(script, Some(tag)))
        .collect();
    (!tags.is_empty()).then_some(tags)
}

/// A face's rank within a fallback step, lower first: with `tags`, its
/// layout tables list one of them, they do not, or it has only `morx`;
/// without, every face ranks alike. O(t log s).
fn rank(face: &FaceRecord, tags: Option<&[Tag]>) -> u8 {
    let Some(tags) = tags else {
        return 0;
    };
    if face.morx_only {
        2
    } else if tags.iter().any(|&tag| face.has_script(tag)) {
        0
    } else {
        1
    }
}

/// What of a run decides the faces fallback tries for it.
pub(super) struct RunKind {
    /// The script tags its faces rank by ([`ranking_tags`]).
    tags: Option<Vec<Tag>>,
    /// A CJK run's row, `None` when shown as emoji.
    row: Option<Row>,
    /// Whether it is shown with emoji presentation.
    emoji: bool,
}

impl RunKind {
    /// What decides the last step's face for a run of `script`. O(1).
    pub fn ranked(script: Script) -> RunKind {
        RunKind {
            tags: ranking_tags(script),
            row: None,
            emoji: false,
        }
    }

    /// Bytes that no other kind has: whether it is shown as emoji and its
    /// row chosen, the row's region of two letters, if any, and its tags,
    /// of four. O(tags).
    pub fn bytes(&self) -> Vec<u8> {
        let (region, chosen) = self.row.map_or(("", false), |row| (row.region, row.chosen));
        let mut bytes = vec![self.emoji.into(), chosen.into()];
        bytes.extend_from_slice(region.as_bytes());
        bytes.extend(self.tags.iter().flatten().flat_map(|tag| tag.0));
        bytes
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
    let key = family_key(family);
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

impl FontCollection {
    /// The pattern of `families` with `query`'s weight and size after the
    /// configuration's pattern rules. O(as for [`rules::Rules::apply`]).
    fn edited(&self, families: Vec<Name>, query: &Query) -> Pattern {
        let mut pattern = Pattern {
            family: families,
            weight: Some(rules::fontconfig_weight(query.weight)),
            size: query.size.map(f64::from),
            ..Pattern::default()
        };
        self.config.pattern_rules.apply(&mut pattern, None);
        pattern
    }

    /// The faces filed under `family`, in collection order. O(l + log n +
    /// l log k) for the family index's n names, k of them sharing
    /// `family`'s key hash, and names of l bytes.
    pub fn family(&self, family: &str) -> &[FaceId] {
        self.families.get(self.records(), &Name::new(family))
    }

    /// Whether face `id` has not failed to load; CSS treats a face whose
    /// font data is invalid as absent. O(1).
    fn usable(&self, id: FaceId) -> bool {
        !matches!(self.loaded[id.0 as usize].get(), Some(None))
    }

    /// The face of `family` that `query`'s style selects among those that
    /// have not failed to load. O(f) for the family's f faces, and as for
    /// [`Families::get`].
    pub(super) fn select_in(&self, family: &Name, query: &Query) -> Option<Selected> {
        let faces = self.families.get(self.records(), family);
        select(
            faces
                .iter()
                .filter(|&&id| self.usable(id))
                .map(|&id| (id, &self.records()[id.0 as usize])),
            query,
        )
    }

    /// The match of a selection, with the font rules applied for its
    /// rendering. O(as for [`rules::Rules::apply`]).
    fn finish(&self, pattern: &Pattern, selected: Selected) -> Match {
        let (face, weight, width, slope) = selected;
        let record = &self.records()[face.0 as usize];
        let mut font = Pattern {
            family: record.family_names().map(Name::new).collect(),
            weight: Some(rules::fontconfig_weight(weight)),
            size: pattern.size,
            hint_style: pattern.hint_style.clone(),
            embedded_bitmap: pattern.embedded_bitmap.clone(),
        };
        self.config.font_rules.apply(&mut font, Some(pattern));
        let hint_style = font.hint_style.first().and_then(|&style| match style {
            0.0 => Some(HintStyle::None),
            1.0 => Some(HintStyle::Slight),
            2.0 => Some(HintStyle::Medium),
            3.0 => Some(HintStyle::Full),
            _ => None,
        });
        Match {
            face,
            weight,
            width,
            slope,
            variations: variations(record, weight, width, slope),
            rendering: Rendering {
                hint_style,
                embedded_bitmap: font.embedded_bitmap.first().copied(),
            },
        }
    }

    /// The face for `query`: its families after the pattern rules, the
    /// first with faces narrowed by style; `None` when no family has
    /// faces. The face is loaded, and one that fails to load is passed
    /// over. O(r + f × (l + log F) + g) expected for the rules' cost r, f
    /// families of l bytes looked up among the F faces' names, and the first
    /// one's g faces, and a face load, again for each face that fails.
    pub fn match_face(&self, query: &Query) -> Option<Match> {
        let pattern = self.edited(query.names(), query);
        loop {
            let selected = pattern
                .family
                .iter()
                .find_map(|family| self.select_in(family, query))?;
            if self.face(selected.0).is_some() {
                return Some(self.finish(&pattern, selected));
            }
        }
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
    /// Sans CJK of its row (Kana Japanese, Hangul Korean, Bopomofo
    /// Traditional Chinese, Han by `language`, else the caller's interface
    /// language, else the locale's, else Simplified Chinese), and otherwise
    /// the `sans-serif` alias's families; then any face, the best ranked
    /// covering face's family narrowed by style among its covering faces.
    /// Within each step the faces rank as the module describes. `None` when
    /// no face covers it. The face is loaded, and one that fails to load
    /// is passed over. O(r + f × (l + log F + g + log f + n))
    /// expected for the rules' cost r, f families of l bytes and at most g
    /// faces, looked up among the F faces' names, and n characters; and
    /// when the last step runs, O(p × n) for the p faces that cover
    /// something in the page of one of the characters; again for each face
    /// that fails to load.
    pub fn fallback(
        &self,
        query: &Query,
        cluster: &str,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Option<Match> {
        let kind = self.run_kind(script, language, emoji);
        loop {
            let (pattern, steps) = self.fallback_steps(query, &kind);
            let covering = steps
                .into_iter()
                .flatten()
                .find(|(face, ..)| covers(&self.records()[face.0 as usize], cluster));
            let selected = covering.or_else(|| self.covering(query, cluster, &kind))?;
            if self.face(selected.0).is_some() {
                return Some(self.finish(&pattern, selected));
            }
        }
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
    /// presentation from these. O(r + f × (l + log F + g + log f)) expected
    /// for the pattern rules' cost r, and f families of l bytes and at most
    /// g faces, looked up among the F faces' names, plus the font rules'
    /// cost and a face load for each face, again for each that fails to
    /// load.
    pub fn fallback_chain(
        &self,
        query: &Query,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> [Vec<Match>; 3] {
        let (pattern, steps) = self.loaded_steps(query, &self.run_kind(script, language, emoji));
        steps.map(|step| {
            let step = step.into_iter();
            step.map(|selected| self.finish(&pattern, selected))
                .collect()
        })
    }

    /// What of a run of `script` in `language`, shown as emoji when
    /// `emoji`, decides the faces fallback tries. O(tag lengths) for a Han
    /// run's `language` and the caller's, else O(1).
    pub(super) fn run_kind(&self, script: Script, language: &str, emoji: bool) -> RunKind {
        let options = &self.options;
        let languages = [language, &options.language, &options.environment.locale];
        RunKind {
            row: cjk_row(script, languages).filter(|_| !emoji),
            emoji,
            ..RunKind::ranked(script)
        }
    }

    /// [`FontCollection::fallback_steps`] with each face in the first of
    /// the steps that has it, and loaded. O(as for
    /// [`FontCollection::fallback_steps`]), plus a face load for each, again
    /// for each face that fails to load.
    pub(super) fn loaded_steps(
        &self,
        query: &Query,
        kind: &RunKind,
    ) -> (Pattern, [Vec<Selected>; 3]) {
        loop {
            let (pattern, mut steps) = self.fallback_steps(query, kind);
            let mut seen = HashSet::new();
            for step in &mut steps {
                step.retain(|&(face, ..)| seen.insert(face));
            }
            let mut faces = steps.iter().flatten();
            if faces.all(|&(face, ..)| self.face(face).is_some()) {
                return (pattern, steps);
            }
        }
    }

    /// The edited pattern of `query` and the faces of fallback's first
    /// three steps for a run of `kind`, each step's faces in its rank order:
    /// among the faces that have not failed to load, the face each family's
    /// style selects, ranked by layout tables, then family order. O(r + f ×
    /// (l + log n + g + log f)) expected for the pattern rules' cost r
    /// ([`rules::Rules::apply`]) and f families of l bytes and at most g
    /// faces, looked up among n names.
    fn fallback_steps(&self, query: &Query, kind: &RunKind) -> (Pattern, [Vec<Selected>; 3]) {
        let RunKind { tags, row, emoji } = kind;
        let given = query.names();
        let pattern = self.edited(given.clone(), query);
        let added: Vec<Name> = {
            let given: HashSet<&Name> = given.iter().collect();
            let added = pattern.family.iter();
            added
                .filter(|name| !given.contains(name))
                .cloned()
                .collect()
        };
        // Only a row the script or a language chose reorders the aliases;
        // Simplified Chinese for an untagged Han run waits for the
        // defaults step, so the aliases' own order, as Fontconfig keeps
        // it, comes first.
        let added = match row {
            Some(row) if row.chosen => lead_with_region(added, row.region),
            _ => added,
        };
        let defaults = if *emoji {
            let mut families = self.edited(vec![Name::new("emoji")], query).family;
            families.push(Name::new("Noto Color Emoji"));
            families
        } else if let Some(row) = row {
            vec![Name::new(&format!("Noto Sans CJK {}", row.region))]
        } else if query.families == ["sans-serif"] {
            // The steps before try the alias's families.
            Vec::new()
        } else {
            self.edited(vec![Name::new("sans-serif")], query).family
        };
        // A family tried before gives the face it gave then.
        let mut tried = HashSet::new();
        let steps = [&given, &added, &defaults].map(|families| {
            let mut faces: Vec<(u8, Selected)> = families
                .iter()
                .filter(|&family| tried.insert(family))
                .filter_map(|family| self.select_in(family, query))
                .map(|selected| {
                    let face = &self.records()[selected.0.0 as usize];
                    (rank(face, tags.as_deref()), selected)
                })
                .collect();
            faces.sort_by_key(|&(rank, _)| rank);
            faces.into_iter().map(|(_, selected)| selected).collect()
        });
        (pattern, steps)
    }

    /// The face of fallback's last step for `cluster` of a run of `kind`:
    /// among the faces that have not failed to load, the best ranked first
    /// face that covers it, its family narrowed by `query`'s style among its
    /// covering faces; `None` when no face covers it. The face is loaded,
    /// and one that fails to load is passed over. O(p × n + g) for the p
    /// faces that cover a code point of the page of the cluster's first
    /// character that needs a glyph, its n characters, and the family's g
    /// faces, again for each face that fails to load, plus [`Pages::new`]
    /// the first time.
    pub(super) fn covering(
        &self,
        query: &Query,
        cluster: &str,
        kind: &RunKind,
    ) -> Option<Selected> {
        let record = |id: FaceId| &self.records()[id.0 as usize];
        let fits = |id: &FaceId| self.usable(*id) && covers(record(*id), cluster);
        let pages = self.pages.get_or_init(|| Pages::new(self.records()));
        let faces = pages.get(cluster.chars().find_map(needed));
        loop {
            let first = (faces.iter().copied().filter(fits))
                .min_by_key(|&id| rank(record(id), kind.tags.as_deref()))?;
            let family = match record(first).family_names().next() {
                Some(name) => self.family(name),
                None => &[first],
            };
            let faces = family.iter().copied().filter(fits);
            let selected = select(faces.map(|id| (id, record(id))), query)?;
            if self.face(selected.0).is_some() {
                return Some(selected);
            }
        }
    }

    /// Every face record the collection holds, in collection order, which
    /// [`FaceId`]s index.
    pub fn faces(&self) -> &[FaceRecord] {
        self.records()
    }

    /// The faces `<selectfont>` keeps, which [`FaceId`]s index.
    pub(crate) fn records(&self) -> &[FaceRecord] {
        self.selected.as_deref().unwrap_or(&self.index.faces)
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
        let tags =
            |script| ranking_tags(script).map(|tags| tags.iter().map(|t| t.0).collect::<Vec<_>>());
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

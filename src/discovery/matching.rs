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

use super::record::{Axes, FaceRecord, Interval};
use super::rules::{self, Pattern};
use super::{FaceId, FontCollection};
use crate::outline::Setting;
use crate::shape::plan::complex_shaper;
use crate::shape::tag::script_tags;
use crate::shape::unicode::is_default_ignorable;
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
type Selected = (FaceId, f32, f32, Chosen);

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
fn variations(face: &FaceRecord, weight: f32, width: f32, slope: Chosen) -> Vec<Setting> {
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
        Cow::Borrowed(name.as_bytes())
    } else {
        Cow::Owned(case::fold(name, "").into_bytes())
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
    /// filed, k of them sharing `name`'s key hash, and names of l bytes,
    /// as only names of equal hashes compare their keys.
    pub fn get(&self, records: &[FaceRecord], name: &str) -> &[FaceId] {
        let query = key_source(name);
        let query_hash = key_hash(&query);
        let order = |&(hash, face, number): &(u64, u32, u32)| {
            hash.cmp(&query_hash).then_with(|| {
                let mut names = records[face as usize].family_names();
                let source = key_source(names.nth(number as usize).unwrap_or_default());
                key_bytes(&source).cmp(key_bytes(&query))
            })
        };
        let start = self.names.partition_point(|name| order(name).is_lt());
        let length = self.names[start..].partition_point(|name| order(name).is_eq());
        &self.faces[start..start + length]
    }
}

/// Whether `face` covers every character of `cluster`: those that shaping
/// hides count as covered and spaces as covered by U+0020, as itemization
/// counts them. O(n) for n characters.
pub(crate) fn covers(face: &FaceRecord, cluster: &str) -> bool {
    cluster.chars().all(|c| {
        if is_default_ignorable(u32::from(c)) {
            return true;
        }
        if props::get(c).general_category == GeneralCategory::Zs && c != '\u{1680}' {
            return face.coverage().contains(' ');
        }
        face.coverage().contains(c)
    })
}

/// The script tags fallback ranks faces by for a run of `script`: for a
/// script that needs a complex shaper, whose `GSUB` and `GPOS` must know
/// it, those of its tags under which a font gets that shaper, as
/// [`complex_shaper`] judges them (so not Myanmar's `mymr`); `None` for a
/// script the default or Hangul shaper serves, where coverage alone
/// decides, as CSS Fonts 4 § 5.2 asks for shaping data only "if required
/// by the containing script". O(1).
fn ranking_tags(script: Script) -> Option<Vec<Tag>> {
    let tags: Vec<Tag> = script_tags(script)
        .into_iter()
        .filter(|&tag| complex_shaper(script, Some(tag)))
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
fn lead_with_region(added: Vec<String>, region: &str) -> Vec<String> {
    // The name forms of each style the aliases name, in their order.
    let mut styles: Vec<(&str, Vec<&str>)> = Vec::with_capacity(3);
    for (form, style, _) in added.iter().filter_map(|family| noto_cjk(family)) {
        match styles.iter_mut().find(|(named, _)| *named == style) {
            Some((_, forms)) if !forms.contains(&form) => forms.push(form),
            Some(_) => {}
            None => styles.push((style, vec![form])),
        }
    }
    let mut done: Vec<&str> = Vec::with_capacity(styles.len());
    let mut out = Vec::with_capacity(added.len() + NOTO_CJK.len());
    for family in added {
        let first = noto_cjk(&family).filter(|(_, style, _)| !done.contains(style));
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
            .map(|named| format!("{named} {region}"));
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
    /// `query`'s pattern after the configuration's pattern rules. O(as
    /// for [`rules::substitute`]).
    fn edited(&self, families: &[String], query: &Query) -> Pattern {
        let mut pattern = Pattern {
            family: families.to_vec(),
            weight: Some(rules::fontconfig_weight(query.weight)),
            size: query.size.map(f64::from),
            ..Pattern::default()
        };
        rules::substitute(&self.config.pattern_rules, &mut pattern, None);
        pattern
    }

    /// The faces filed under `family`, in collection order. O(l + log n +
    /// l log k) for the family index's n names, k of them sharing
    /// `family`'s key hash, and names of l bytes.
    pub fn family(&self, family: &str) -> &[FaceId] {
        self.families.get(self.records(), family)
    }

    /// Whether face `id` has not failed to load; CSS treats a face whose
    /// font data is invalid as absent. O(1).
    fn usable(&self, id: FaceId) -> bool {
        !matches!(self.loaded[id.0 as usize].get(), Some(None))
    }

    /// The face of `family` that `query`'s style selects among those that
    /// have not failed to load. O(f) for the family's f faces.
    fn select_in(&self, family: &str, query: &Query) -> Option<Selected> {
        let faces = self.family(family);
        select(
            faces
                .iter()
                .filter(|&&id| self.usable(id))
                .map(|&id| (id, &self.records()[id.0 as usize])),
            query,
        )
    }

    /// The match of a selection, with the font rules applied for its
    /// rendering. O(as for [`rules::substitute`]).
    fn finish(&self, pattern: &Pattern, selected: Selected) -> Match {
        let (face, weight, width, slope) = selected;
        let record = &self.records()[face.0 as usize];
        let mut font = Pattern {
            family: record.family_names().map(str::to_owned).collect(),
            weight: Some(rules::fontconfig_weight(weight)),
            size: pattern.size,
            hint_style: pattern.hint_style.clone(),
            embedded_bitmap: pattern.embedded_bitmap.clone(),
        };
        rules::substitute(&self.config.font_rules, &mut font, Some(pattern));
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
    /// over. O(r + f) for the rules' cost r and the family's f faces, and
    /// a face load, again for each face that fails.
    pub fn match_face(&self, query: &Query) -> Option<Match> {
        let pattern = self.edited(&query.families, query);
        loop {
            let found = pattern
                .family
                .iter()
                .find_map(|family| self.select_in(family, query))
                .map(|selected| self.finish(&pattern, selected))?;
            if self.face(found.face).is_some() {
                return Some(found);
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
    /// is passed over. O(r + f × n) for the rules' cost
    /// r, f faces in the families tried, and n characters, and O(F × n)
    /// over all F faces when the last step runs, again for each face that
    /// fails to load.
    pub fn fallback(
        &self,
        query: &Query,
        cluster: &str,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Option<Match> {
        loop {
            let found = self.fallback_once(query, cluster, script, language, emoji)?;
            if self.face(found.face).is_some() {
                return Some(found);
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
    /// presentation from these. O(r + f × (log f + r')) for the pattern
    /// rules' cost r, f faces in the families, and the font rules' cost r'
    /// per face, plus a face load for each, again for each face that fails
    /// to load.
    pub fn fallback_chain(
        &self,
        query: &Query,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> [Vec<Match>; 3] {
        'retry: loop {
            let (pattern, steps) = self.fallback_steps(query, script, language, emoji);
            let mut seen = std::collections::HashSet::new();
            let mut chain: [Vec<Match>; 3] = Default::default();
            for (step, out) in steps.into_iter().zip(&mut chain) {
                for selected in step {
                    if !seen.insert(selected.0) {
                        continue;
                    }
                    if self.face(selected.0).is_none() {
                        continue 'retry;
                    }
                    out.push(self.finish(&pattern, selected));
                }
            }
            return chain;
        }
    }

    /// The edited pattern of `query` and the faces of fallback's first
    /// three steps for a run of `script` in `language`, emoji when
    /// `emoji`, each step's faces in its rank order: among the faces that
    /// have not failed to load, the face each family's style selects,
    /// ranked by layout tables, then family order. O(r + f × (g + log
    /// f)) for the pattern rules' cost r and f families of at most g
    /// faces.
    fn fallback_steps(
        &self,
        query: &Query,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> (Pattern, [Vec<Selected>; 3]) {
        let languages = [
            language,
            self.options.language.as_str(),
            self.options.environment.locale.as_str(),
        ];
        let tags = ranking_tags(script);
        let tags = tags.as_deref();
        let pattern = self.edited(&query.families, query);
        let given: Vec<String> = query.families.iter().map(|f| family_key(f)).collect();
        let added: Vec<String> = pattern
            .family
            .iter()
            .filter(|family| !given.contains(&family_key(family)))
            .cloned()
            .collect();
        let row = if emoji {
            None
        } else {
            cjk_row(script, languages)
        };
        let defaults = if emoji {
            let mut families = self.edited(&["emoji".to_owned()], query).family;
            families.push("Noto Color Emoji".to_owned());
            families
        } else if let Some(row) = row {
            vec![format!("Noto Sans CJK {}", row.region)]
        } else {
            self.edited(&["sans-serif".to_owned()], query).family
        };
        // Only a row the script or a language chose reorders the aliases;
        // Simplified Chinese for an untagged Han run waits for the
        // defaults step, so the aliases' own order, as Fontconfig keeps
        // it, comes first.
        let added = match row {
            Some(row) if row.chosen => lead_with_region(added, row.region),
            _ => added,
        };
        let step = |families: &[String]| -> Vec<Selected> {
            let mut faces: Vec<(usize, Selected)> = families
                .iter()
                .filter_map(|family| self.select_in(family, query))
                .enumerate()
                .collect();
            faces.sort_by_key(|&(order, (face, ..))| {
                (rank(&self.records()[face.0 as usize], tags), order)
            });
            faces.into_iter().map(|(_, selected)| selected).collect()
        };
        let steps = [step(&query.families), step(&added), step(&defaults)];
        (pattern, steps)
    }

    /// [`FontCollection::fallback`] among the faces that have not failed
    /// to load. O(as for it, once).
    fn fallback_once(
        &self,
        query: &Query,
        cluster: &str,
        script: Script,
        language: &str,
        emoji: bool,
    ) -> Option<Match> {
        let (pattern, steps) = self.fallback_steps(query, script, language, emoji);
        let tags = ranking_tags(script);
        let tags = tags.as_deref();
        let first = steps
            .into_iter()
            .flatten()
            .find(|(face, ..)| covers(&self.records()[face.0 as usize], cluster));
        if let Some(selected) = first {
            return Some(self.finish(&pattern, selected));
        }
        // Any face: the best ranked first covering face's family, narrowed
        // by style among its covering faces.
        let (first, _) = self
            .records()
            .iter()
            .enumerate()
            .filter(|&(id, face)| self.usable(FaceId(id as u32)) && covers(face, cluster))
            .min_by_key(|&(id, face)| (rank(face, tags), id))?;
        let record = &self.records()[first];
        let name = record.family_names().next();
        let ids = name
            .map(|name| self.families.get(self.records(), name))
            .filter(|ids| !ids.is_empty());
        let family: Vec<(FaceId, &FaceRecord)> = match ids {
            Some(ids) => ids
                .iter()
                .filter(|&&id| self.usable(id))
                .map(|&id| (id, &self.records()[id.0 as usize]))
                .filter(|(_, face)| covers(face, cluster))
                .collect(),
            None => vec![(FaceId(first as u32), record)],
        };
        let selected = select(family.into_iter(), query)?;
        Some(self.finish(&pattern, selected))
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
            let families = families.iter().map(|f| f.to_string()).collect();
            lead_with_region(families, region)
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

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
//! run puts the Noto CJK face of its row's region just before the first
//! Noto CJK family the aliases name, in that family's style, when that
//! family is another region's: Fontconfig's alias lists name the regions
//! in one order for every language, or name only one, which would draw
//! Japanese Han with Korean forms.

use std::sync::Arc;

use super::record::{Axes, FaceRecord, Interval};
use super::rules::{self, Pattern};
use super::{FaceId, FontCollection};
use crate::outline::Setting;
use crate::shape::plan::complex_shaper;
use crate::shape::tag::script_tags;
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

/// A face request: a family list, CSS weight (1–1000), width (a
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

/// The face CSS style matching selects among `faces`, given in collection
/// order, and the values chosen. O(f) for f faces.
pub(crate) fn select<'a>(
    faces: impl Iterator<Item = (FaceId, &'a FaceRecord)>,
    query: &Query,
) -> Option<(FaceId, f32, f32, Chosen)> {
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
    case::fold(name, "").chars().filter(|&c| c != ' ').collect()
}

/// Whether `face` covers every character of `cluster`: default-ignorables
/// count as covered and spaces as covered by U+0020, as itemization counts
/// them. O(n) for n characters.
pub(crate) fn covers(face: &FaceRecord, cluster: &str) -> bool {
    cluster.chars().all(|c| {
        let properties = props::get(c);
        if properties.default_ignorable {
            return true;
        }
        if properties.general_category == GeneralCategory::Zs && c != '\u{1680}' {
            return face.coverage.contains(' ');
        }
        face.coverage.contains(c)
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
    } else if tags
        .iter()
        .any(|tag| face.scripts.binary_search(tag).is_ok())
    {
        0
    } else {
        1
    }
}

/// The Noto CJK regions, as their family names end.
const REGIONS: [&str; 5] = ["SC", "TC", "HK", "JP", "KR"];

/// The region of a CJK run's row in the Linux defaults table: by its
/// script (Kana Japanese, Hangul Korean, Bopomofo Traditional Chinese),
/// and for Han by the first of `languages` (BCP 47 tags) with a row, else
/// Simplified Chinese (`docs/design.md`, Discovery). O(tag lengths).
fn cjk_region(script: Script, languages: [&str; 3]) -> Option<&'static str> {
    let row = |tag: &str| -> Option<&'static str> {
        let tag = tag.to_ascii_lowercase().replace('_', "-");
        let mut subtags = tag.split('-');
        match subtags.next()? {
            "ja" => Some("JP"),
            "ko" => Some("KR"),
            "zh" => {
                let rest: Vec<&str> = subtags.collect();
                Some(if rest.iter().any(|s| matches!(*s, "hk" | "mo")) {
                    "HK"
                } else if rest.iter().any(|s| matches!(*s, "hant" | "tw")) {
                    "TC"
                } else {
                    "SC"
                })
            }
            _ => None,
        }
    };
    match script {
        Script::Hiragana | Script::Katakana => Some("JP"),
        Script::Hangul => Some("KR"),
        Script::Bopomofo => Some("TC"),
        Script::Han => Some(languages.into_iter().find_map(row).unwrap_or("SC")),
        _ => None,
    }
}

/// The style (`Noto Sans CJK`, `Noto Serif CJK`, or `Noto Sans Mono CJK`)
/// and region of a Noto CJK family, compared as the family index compares
/// names; `None` for another family. O(name length).
fn noto_cjk(family: &str) -> Option<(&'static str, &'static str)> {
    let key = family_key(family);
    [
        ("Noto Sans Mono CJK", "notosansmonocjk"),
        ("Noto Sans CJK", "notosanscjk"),
        ("Noto Serif CJK", "notoserifcjk"),
    ]
    .into_iter()
    .find_map(|(style, prefix)| {
        let region = key.strip_prefix(prefix)?;
        let region = REGIONS
            .into_iter()
            .find(|r| r.eq_ignore_ascii_case(region))?;
        Some((style, region))
    })
}

/// The alias step's families `added` with a CJK run's own Noto CJK face of
/// `region` put just before the first Noto CJK family they name when that
/// one is another region's, in its style: Fontconfig's alias lists name
/// the regions in one order for every language, or only one, so Japanese
/// Han would otherwise take Korean forms; families before it, such as a
/// Latin face for the run's digits or a CJK face the user prefers, keep
/// their place. O(a × l) for a families of l bytes.
fn lead_with_region(mut added: Vec<String>, region: &str) -> Vec<String> {
    let first = added
        .iter()
        .enumerate()
        .find_map(|(at, family)| Some((at, noto_cjk(family)?)));
    if let Some((at, (style, other))) = first {
        if other != region {
            added.insert(at, format!("{style} {region}"));
        }
    }
    added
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

    /// The faces filed under `family`, in collection order. O(1).
    pub fn family(&self, family: &str) -> &[FaceId] {
        self.families
            .get(&family_key(family))
            .map_or(&[], Vec::as_slice)
    }

    /// Whether face `id` has not failed to load; CSS treats a face whose
    /// font data is invalid as absent. O(1).
    fn usable(&self, id: FaceId) -> bool {
        !matches!(self.loaded[id.0 as usize].get(), Some(None))
    }

    /// The face of `family` that `query`'s style selects among those that
    /// have not failed to load. O(f) for the family's f faces.
    fn select_in(&self, family: &str, query: &Query) -> Option<(FaceId, f32, f32, Chosen)> {
        let faces = self.family(family);
        select(
            faces
                .iter()
                .filter(|&&id| self.usable(id))
                .map(|&id| (id, &*self.records[id.0 as usize])),
            query,
        )
    }

    /// The match of a selection, with the font rules applied for its
    /// rendering. O(as for [`rules::substitute`]).
    fn finish(&self, pattern: &Pattern, selected: (FaceId, f32, f32, Chosen)) -> Match {
        let (face, weight, width, slope) = selected;
        let record = &self.records[face.0 as usize];
        let mut font = Pattern {
            family: record.family_names.clone(),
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
    /// presentation when `emoji`: the first face that covers it from
    /// `query`'s families, then the families the pattern rules add, with a
    /// CJK run's own region put before another region's Noto CJK family,
    /// then the Linux default for the run (the CJK face of its language,
    /// else of the caller's interface language, else of the locale's, the
    /// `emoji` alias and Noto Color Emoji, or the `sans-serif` alias), then
    /// any face; `None` when no face covers it. The face is loaded, and one
    /// that fails to load is passed over. O(r + f × n) for the rules' cost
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
        let region = if emoji {
            None
        } else {
            cjk_region(script, languages)
        };
        let defaults = if emoji {
            let mut families = self.edited(&["emoji".to_owned()], query).family;
            families.push("Noto Color Emoji".to_owned());
            families
        } else if let Some(region) = region {
            vec![format!("Noto Sans CJK {region}")]
        } else {
            self.edited(&["sans-serif".to_owned()], query).family
        };
        let added = match region {
            Some(region) => lead_with_region(added, region),
            None => added,
        };
        for families in [&query.families, &added, &defaults] {
            let best = families
                .iter()
                .filter_map(|family| self.select_in(family, query))
                .enumerate()
                .filter(|(_, (face, ..))| covers(&self.records[face.0 as usize], cluster))
                .min_by_key(|&(order, (face, ..))| {
                    (rank(&self.records[face.0 as usize], tags), order)
                });
            if let Some((_, selected)) = best {
                return Some(self.finish(&pattern, selected));
            }
        }
        // Any face: the best ranked first covering face's family, narrowed
        // by style among its covering faces.
        let (first, _) = self
            .records
            .iter()
            .enumerate()
            .filter(|&(id, face)| self.usable(FaceId(id as u32)) && covers(face, cluster))
            .min_by_key(|&(id, face)| (rank(face, tags), id))?;
        let record = &self.records[first];
        let key = record.family_names.first().map(|name| family_key(name));
        let family: Vec<(FaceId, &FaceRecord)> = match key.and_then(|key| self.families.get(&key)) {
            Some(ids) => ids
                .iter()
                .filter(|&&id| self.usable(id))
                .map(|&id| (id, &*self.records[id.0 as usize]))
                .filter(|(_, face)| covers(face, cluster))
                .collect(),
            None => vec![(FaceId(first as u32), &**record)],
        };
        let selected = select(family.into_iter(), query)?;
        Some(self.finish(&pattern, selected))
    }

    /// Every face record the collection holds, in collection order, which
    /// [`FaceId`]s index.
    pub fn faces(&self) -> &[Arc<FaceRecord>] {
        &self.records
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

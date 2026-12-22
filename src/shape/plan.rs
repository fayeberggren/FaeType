//! Shaping plans (`docs/design.md`, Shaping): the script shaper, the
//! `GSUB` and `GPOS` script and language systems a run's tags select, the
//! features the shaper and the user ask for with their mask bits, and the
//! lookups of each stage with the mask that enables them, as HarfBuzz's
//! `hb_ot_map_builder_t` and `hb_ot_shape_planner_t` compile them. A plan
//! depends only on the face, the run's script, language, and direction,
//! the user features, and the instance's `FeatureVariations` records, and
//! is cached per face.

use crate::tables::Tag;
use crate::tables::layout::Table;
use crate::unicode::props::Script;

use super::accel::{GPOS, GSUB, Layout};
use super::buffer::{Direction, GLYPH_FLAGS};
use super::tag::{self, DFLT, DFLT_LANGUAGE, LATN};

/// A feature the run asks for: `value` (0 disables, 1 enables, more picks
/// an alternate) over the characters whose byte offsets from the run's
/// start lie in `start..end`, `0..u32::MAX` for the whole run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Feature {
    pub tag: Tag,
    pub value: u32,
    pub start: u32,
    pub end: u32,
}

impl Feature {
    pub const GLOBAL_END: u32 = u32::MAX;

    /// `tag` at `value` over the whole run.
    pub fn new(tag: &[u8; 4], value: u32) -> Feature {
        Feature {
            tag: Tag::new(tag),
            value,
            start: 0,
            end: Feature::GLOBAL_END,
        }
    }

    pub fn is_global(&self) -> bool {
        self.start == 0 && self.end == Feature::GLOBAL_END
    }
}

/// The script shapers built: those of capability levels 1 and 2, and the
/// Indic, Khmer, Myanmar, and Thai shapers and the Universal Shaping Engine
/// of level 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shaper {
    Default,
    Hangul,
    /// Arabic and Syriac.
    Arabic,
    Hebrew,
    /// Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu,
    /// Kannada, and Malayalam.
    Indic,
    Khmer,
    Myanmar,
    /// Thai and Lao.
    Thai,
    /// The Universal Shaping Engine.
    Universal,
    /// The default shaper without mark zeroing or fallback positioning,
    /// which a `morx` face gets for scripts with their own shaper.
    Dumber,
}

/// How a shaper normalizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    /// Decompose only where the font lacks the composed glyph, and never
    /// recompose.
    None,
    /// Decompose, reorder marks, and recompose where the font has the
    /// composite.
    ComposedDiacritics,
    /// As `ComposedDiacritics`, decomposing even where the font has the
    /// composed glyph.
    ComposedDiacriticsNoShortCircuit,
}

/// When mark advances are zeroed: never, or by `GDEF` before or after
/// `GPOS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroMarks {
    None,
    ByGdefEarly,
    ByGdefLate,
}

impl Shaper {
    pub fn normalization(self) -> Normalization {
        match self {
            Shaper::Hangul => Normalization::None,
            Shaper::Indic | Shaper::Khmer | Shaper::Myanmar | Shaper::Universal => {
                Normalization::ComposedDiacriticsNoShortCircuit
            }
            Shaper::Default | Shaper::Arabic | Shaper::Hebrew | Shaper::Thai | Shaper::Dumber => {
                Normalization::ComposedDiacritics
            }
        }
    }

    /// The Universal Shaping Engine zeroes marks before `GPOS`, as the
    /// Myanmar shaper does, so its `dist` feature can give a glyph `GDEF`
    /// calls a mark a width back, as Microsoft's specification asks of
    /// fonts ("Positional feature application").
    pub fn zero_marks(self) -> ZeroMarks {
        match self {
            Shaper::Default | Shaper::Arabic | Shaper::Hebrew | Shaper::Thai => {
                ZeroMarks::ByGdefLate
            }
            Shaper::Myanmar | Shaper::Universal => ZeroMarks::ByGdefEarly,
            Shaper::Hangul | Shaper::Indic | Shaper::Khmer | Shaper::Dumber => ZeroMarks::None,
        }
    }

    /// Whether the shaper kerns by the `kern` table and places marks by
    /// their combining classes where `GPOS` does not, as HarfBuzz's
    /// shaper of the same scripts does.
    pub fn fallback_position(self) -> bool {
        match self {
            Shaper::Default | Shaper::Arabic | Shaper::Hebrew | Shaper::Hangul => true,
            Shaper::Indic
            | Shaper::Khmer
            | Shaper::Myanmar
            | Shaper::Thai
            | Shaper::Universal
            | Shaper::Dumber => false,
        }
    }
}

/// Whether `script` has a shaper of capability level 2 or 3
/// (`docs/design.md`, Capability levels), for the `gsub_script` the font's
/// `GSUB` chose (`None` for a font without `GSUB` or without a fitting
/// script), by HarfBuzz's `hb_ot_shaper_categorize`. O(1).
pub fn complex_shaper(script: Script, gsub_script: Option<Tag>) -> bool {
    use Script::*;
    let generic = |tag: Option<Tag>| tag == Some(DFLT) || tag == Some(LATN);
    match script {
        Arabic => true,
        Syriac => gsub_script != Some(DFLT),
        Thai | Lao | Hebrew | Khmer => true,
        Bengali | Devanagari | Gujarati | Gurmukhi | Kannada | Malayalam | Oriya | Tamil
        | Telugu => !generic(gsub_script),
        Myanmar => !generic(gsub_script) && gsub_script != Some(Tag::new(b"mymr")),
        Tibetan | Mongolian | Sinhala | Buhid | Hanunoo | Tagalog | Tagbanwa | Limbu | TaiLe
        | Buginese | Kharoshthi | SylotiNagri | Tifinagh | Balinese | Nko | PhagsPa | Cham
        | KayahLi | Lepcha | Rejang | Saurashtra | Sundanese | EgyptianHieroglyphs | Javanese
        | Kaithi | MeeteiMayek | TaiTham | TaiViet | Batak | Brahmi | Mandaic | Chakma | Miao
        | Sharada | Takri | Duployan | Grantha | Khojki | Khudawadi | Mahajani | Manichaean
        | Modi | PahawhHmong | PsalterPahlavi | Siddham | Tirhuta | Ahom | Multani | Adlam
        | Bhaiksuki | Marchen | Newa | MasaramGondi | Soyombo | ZanabazarSquare | Dogra
        | GunjalaGondi | HanifiRohingya | Makasar | Medefaidrin | OldSogdian | Sogdian
        | Elymaic | Nandinagari | NyiakengPuachueHmong | Wancho | Chorasmian | DivesAkuru
        | KhitanSmallScript | Yezidi | CyproMinoan | OldUyghur | Tangsa | Toto | Vithkuqi
        | Kawi | NagMundari | Garay | GurungKhema | KiratRai | OlOnal | Sunuwar | Todhri
        | TuluTigalari | BeriaErfe | Sidetic | TaiYo | TolongSiki | Jurchen | ProtoCuneiform
        | Seal => !generic(gsub_script),
        _ => false,
    }
}

/// Whether `script` takes the Indic shaper for the `gsub_script` the
/// font's `GSUB` chose: an Indic script whose font has no generic script
/// and no `xxx3` tag, which takes the Universal Shaping Engine. O(1).
pub fn indic_shaper(script: Script, gsub_script: Option<Tag>) -> bool {
    use Script::*;
    matches!(
        script,
        Bengali | Devanagari | Gujarati | Gurmukhi | Kannada | Malayalam | Oriya | Tamil | Telugu
    ) && complex_shaper(script, gsub_script)
        && gsub_script.is_none_or(|tag| tag.0[3] != b'3')
}

/// Whether `script` takes the Universal Shaping Engine for the
/// `gsub_script` the font's `GSUB` chose: a script of complex shaping
/// without a shaper of its own, or an Indic script whose font has an
/// `xxx3` tag. O(1).
pub fn universal_shaper(script: Script, gsub_script: Option<Tag>) -> bool {
    use Script::*;
    complex_shaper(script, gsub_script)
        && !matches!(
            script,
            Arabic | Syriac | Hebrew | Thai | Lao | Khmer | Myanmar
        )
        && !indic_shaper(script, gsub_script)
}

/// The shaper of `script` for the `gsub_script` the font's `GSUB` chose,
/// before a `morx` face replaces it. O(1).
fn categorize(script: Script, gsub_script: Option<Tag>) -> Shaper {
    match script {
        Script::Hangul => Shaper::Hangul,
        Script::Hebrew => Shaper::Hebrew,
        Script::Arabic | Script::Syriac if complex_shaper(script, gsub_script) => Shaper::Arabic,
        _ if indic_shaper(script, gsub_script) => Shaper::Indic,
        Script::Khmer => Shaper::Khmer,
        Script::Myanmar if complex_shaper(script, gsub_script) => Shaper::Myanmar,
        Script::Thai | Script::Lao => Shaper::Thai,
        _ if universal_shaper(script, gsub_script) => Shaper::Universal,
        _ => Shaper::Default,
    }
}

/// Adds the Arabic shaper's features in their stages, as HarfBuzz's
/// Arabic shaper orders them after Microsoft's Arabic and Syriac
/// specifications: `stch`, with the direction and fraction features,
/// then `ccmp` and `locl`, each joining form alone, `rlig`, `calt`, and
/// `liga`, `clig`, and `mset` with the common features, whose stage `calt`
/// shares when the language system has `rclt` (`has_rclt`). All but `stch`
/// match ZWJ as a glyph, so it breaks their ligatures as ZWNJ does, as
/// Unicode asks of Arabic. Returns the stage of `stch`. O(1).
fn arabic_features(builder: &mut Builder, script: Script, has_rclt: bool) -> usize {
    use super::joining::FEATURES;
    builder.enable(b"stch", 0, 1);
    let stch_stage = builder.stage[GSUB];
    builder.pause();
    builder.enable(b"ccmp", fflag::MANUAL_ZWJ, 1);
    builder.enable(b"locl", fflag::MANUAL_ZWJ, 1);
    builder.pause();
    for tag in FEATURES {
        builder.add(tag, fflag::MANUAL_ZWJ, 1);
        builder.pause();
    }
    builder.enable(b"rlig", fflag::MANUAL_ZWJ, 1);
    // HarfBuzz pauses after `rlig` for its presentation-form fallback,
    // for Arabic only.
    if script == Script::Arabic {
        builder.pause();
    }
    builder.enable(b"calt", fflag::MANUAL_ZWJ, 1);
    if !has_rclt {
        builder.pause();
    }
    for tag in [b"liga", b"clig", b"mset"] {
        builder.enable(tag, fflag::MANUAL_ZWJ, 1);
    }
    stch_stage
}

/// Adds the Indic shaper's features in their stages, as Microsoft's
/// specifications order them ("Shaping features") and HarfBuzz's Indic
/// shaper applies them: syllables are found before any lookup; `locl`
/// and `ccmp`; initial reordering; each basic shaping feature alone;
/// final reordering; then the presentation features together with the
/// common features. The shaper's features apply within syllables, and
/// all but `locl` and `ccmp` match ZWJ and ZWNJ as glyphs, so a joiner
/// blocks the forms it is typed to block. O(1).
fn indic_features(builder: &mut Builder) {
    use super::indic::{BASIC_FEATURES, PRESENTATION_FEATURES};
    let joiners = fflag::MANUAL_ZWJ | fflag::MANUAL_ZWNJ | fflag::PER_SYLLABLE;
    builder.pause_with(Pause::IndicSyllables);
    builder.enable(b"locl", fflag::PER_SYLLABLE, 1);
    builder.enable(b"ccmp", fflag::PER_SYLLABLE, 1);
    builder.pause_with(Pause::IndicInitial);
    for (tag, global) in BASIC_FEATURES {
        let flags = if global {
            fflag::GLOBAL | joiners
        } else {
            joiners
        };
        builder.add(tag, flags, 1);
        builder.pause();
    }
    builder.pause_with(Pause::IndicFinal);
    for (tag, global) in PRESENTATION_FEATURES {
        let flags = if global {
            fflag::GLOBAL | joiners
        } else {
            joiners
        };
        builder.add(tag, flags, 1);
    }
}

/// Adds the Khmer shaper's features in their stages, as HarfBuzz's
/// Khmer shaper orders them after Microsoft's Khmer specification:
/// syllables are found and reordered before any lookup; `locl` and
/// `ccmp` then share a stage with `pref`, `blwf`, `abvf`, `pstf`, and
/// `cfar`, which apply to the glyphs reordering gives them, all within
/// syllables; then `pres`, `abvs`, `blws`, and `psts` over the run with
/// the common features. The shaper's own features match ZWJ and ZWNJ as
/// glyphs. O(1).
fn khmer_features(builder: &mut Builder) {
    let joiners = fflag::MANUAL_ZWJ | fflag::MANUAL_ZWNJ;
    builder.pause_with(Pause::KhmerSyllables);
    builder.pause_with(Pause::KhmerReorder);
    builder.enable(b"locl", fflag::PER_SYLLABLE, 1);
    builder.enable(b"ccmp", fflag::PER_SYLLABLE, 1);
    for tag in [b"pref", b"blwf", b"abvf", b"pstf", b"cfar"] {
        builder.add(tag, joiners | fflag::PER_SYLLABLE, 1);
    }
    builder.pause();
    for tag in [b"pres", b"abvs", b"blws", b"psts"] {
        builder.enable(tag, joiners, 1);
    }
}

/// Adds the Myanmar shaper's features in their stages, as HarfBuzz's
/// Myanmar shaper orders them after Microsoft's Myanmar specification:
/// syllables are found before any lookup; `locl` and `ccmp`; reordering;
/// `rphf`, `pref`, `blwf`, and `pstf` each alone, all within syllables;
/// then `pres`, `abvs`, `blws`, and `psts` over the run with the common
/// features. The shaper's own features match ZWJ as a glyph. O(1).
fn myanmar_features(builder: &mut Builder) {
    builder.pause_with(Pause::MyanmarSyllables);
    builder.enable(b"locl", fflag::PER_SYLLABLE, 1);
    builder.enable(b"ccmp", fflag::PER_SYLLABLE, 1);
    builder.pause_with(Pause::MyanmarReorder);
    for tag in [b"rphf", b"pref", b"blwf", b"pstf"] {
        builder.enable(tag, fflag::MANUAL_ZWJ | fflag::PER_SYLLABLE, 1);
        builder.pause();
    }
    for tag in [b"pres", b"abvs", b"blws", b"psts"] {
        builder.enable(tag, fflag::MANUAL_ZWJ, 1);
    }
}

/// Adds the Universal Shaping Engine's features in the stages Microsoft's
/// specification orders ("OpenType feature application I" and "II"):
/// clusters are found before any lookup; the default glyph
/// pre-processing group `locl`, `ccmp`, `nukt`, and `akhn` together;
/// `rphf` and `pref` each alone, the glyphs each forms recorded for
/// reordering; the orthographic unit shaping group `rkrf` … `cjct`
/// together; reordering; the topographical features `isol`, `init`,
/// `medi`, and `fina` together; then the standard typographic features
/// with the common ones. The features up to the basic ones apply one
/// cluster at a time; the topographical ones, whose forms the joining of
/// neighbouring clusters gives, see across clusters, as each letter of a
/// joining script is a cluster of its own.
/// `akhn`, `rphf`, `pref`, and the basic and standard typographic
/// features of the shaper match ZWJ as a glyph. O(1).
fn universal_features(builder: &mut Builder) {
    use super::universal::{BASIC_FEATURES, OTHER_FEATURES, TOPOGRAPHICAL_FEATURES};
    let cluster = fflag::PER_SYLLABLE;
    let joiner = fflag::MANUAL_ZWJ | fflag::PER_SYLLABLE;
    builder.pause_with(Pause::UniversalSyllables);
    builder.enable(b"locl", cluster, 1);
    builder.enable(b"ccmp", cluster, 1);
    builder.enable(b"nukt", cluster, 1);
    builder.enable(b"akhn", joiner, 1);
    builder.pause_with(Pause::UniversalClearSubstituted);
    builder.add(b"rphf", joiner, 1);
    builder.pause_with(Pause::UniversalRecordRphf);
    builder.enable(b"pref", joiner, 1);
    builder.pause_with(Pause::UniversalRecordPref);
    for tag in BASIC_FEATURES {
        builder.enable(tag, joiner, 1);
    }
    builder.pause_with(Pause::UniversalReorder);
    for tag in TOPOGRAPHICAL_FEATURES {
        builder.add(tag, 0, 1);
    }
    builder.pause();
    for tag in OTHER_FEATURES {
        builder.enable(tag, fflag::MANUAL_ZWJ, 1);
    }
}

/// What runs between two `GSUB` stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pause {
    /// The Arabic shaper records the glyphs `stch` decomposed.
    RecordStch,
    /// The Indic shaper finds syllables, before any lookup of its own.
    IndicSyllables,
    /// The Indic shaper's initial reordering, after `locl` and `ccmp`.
    IndicInitial,
    /// The Indic shaper's final reordering, after the basic features.
    IndicFinal,
    /// The Khmer shaper finds syllables, before any lookup of its own.
    KhmerSyllables,
    /// The Khmer shaper's reordering, right after.
    KhmerReorder,
    /// The Myanmar shaper finds syllables, before any lookup of its own.
    MyanmarSyllables,
    /// The Myanmar shaper's reordering, after `locl` and `ccmp`.
    MyanmarReorder,
    /// The Universal Shaping Engine validates clusters, before any lookup
    /// of its own.
    UniversalSyllables,
    /// It forgets which glyphs were substituted, before `rphf`.
    UniversalClearSubstituted,
    /// It records the glyphs `rphf` formed, before `pref`.
    UniversalRecordRphf,
    /// It records the glyphs `pref` formed.
    UniversalRecordPref,
    /// It reorders reph and pre-base glyphs, after the basic features.
    UniversalReorder,
}

/// What a plan depends on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanKey {
    pub script: Script,
    pub language: String,
    pub direction: Direction,
    pub features: Vec<Feature>,
    /// The `FeatureVariations` record of `GSUB` and `GPOS` the instance's
    /// coordinates select.
    pub variations: [Option<u32>; 2],
}

/// Feature flags, as HarfBuzz's `hb_ot_map_feature_flags_t`.
mod fflag {
    pub const GLOBAL: u8 = 0x01;
    pub const HAS_FALLBACK: u8 = 0x02;
    pub const MANUAL_ZWNJ: u8 = 0x04;
    pub const MANUAL_ZWJ: u8 = 0x08;
    pub const GLOBAL_SEARCH: u8 = 0x10;
    pub const RANDOM: u8 = 0x20;
    /// The feature's lookups match within the current glyph's syllable.
    pub const PER_SYLLABLE: u8 = 0x40;
}

/// The largest feature value, and the bits it takes.
pub const MAX_VALUE: u32 = 255;
const MAX_BITS: u32 = 8;
const GLOBAL_SHIFT: u32 = 31;
const GLOBAL_MASK: u32 = 1 << GLOBAL_SHIFT;

/// A feature as the plan collects it.
#[derive(Clone, Copy, Debug)]
struct FeatureInfo {
    tag: Tag,
    seq: usize,
    max_value: u32,
    flags: u8,
    default_value: u32,
    stage: [usize; 2],
}

/// A feature's mask bits.
#[derive(Clone, Copy, Debug)]
pub struct FeatureMap {
    pub tag: Tag,
    index: [Option<u16>; 2],
    stage: [usize; 2],
    pub shift: u32,
    pub mask: u32,
    /// The mask of value 1.
    pub one_mask: u32,
    /// Whether the last request for the feature is for the whole run.
    global: bool,
    auto_zwnj: bool,
    auto_zwj: bool,
    random: bool,
    per_syllable: bool,
}

/// A lookup to apply and the glyphs it applies to.
#[derive(Clone, Copy, Debug)]
pub struct LookupMap {
    pub index: u16,
    pub mask: u32,
    pub auto_zwnj: bool,
    pub auto_zwj: bool,
    pub random: bool,
    pub per_syllable: bool,
}

/// A compiled plan.
#[derive(Debug)]
pub struct Plan {
    pub key: PlanKey,
    pub shaper: Shaper,
    pub direction: Direction,
    pub script: Script,
    /// The script tag each of `GSUB` and `GPOS` chose, if any.
    pub chosen_script: [Option<Tag>; 2],
    pub global_mask: u32,
    features: Vec<FeatureMap>,
    /// The lookups of `GSUB` and `GPOS` in application order.
    pub lookups: [Vec<LookupMap>; 2],
    /// The end of each stage in `lookups`.
    pub stages: [Vec<usize>; 2],
    pub apply_gpos: bool,
    pub apply_kern: bool,
    pub apply_morx: bool,
    pub zero_marks: bool,
    pub fallback_glyph_classes: bool,
    pub fallback_mark_positioning: bool,
    pub adjust_mark_positioning_when_zeroing: bool,
    pub frac_mask: u32,
    pub numr_mask: u32,
    pub dnom_mask: u32,
    pub has_frac: bool,
    pub rtlm_mask: u32,
    pub kern_mask: u32,
    /// The Hangul jamo feature masks, by the shaper's jamo kind, and
    /// `calt`'s.
    pub jamo_masks: [u32; 4],
    pub calt_mask: u32,
    /// The mask of each joining form, by the form's number in
    /// [`joining`](super::joining), 0 for none.
    pub form_masks: [u32; 8],
    /// What runs after a `GSUB` stage, by stage, in stage order.
    pub pauses: Vec<(usize, Pause)>,
    /// The Indic shaper's data, for its plans.
    pub indic: Option<super::indic::IndicPlan>,
    /// The Universal Shaping Engine's data, for its plans.
    pub universal: Option<super::universal::UniversalPlan>,
    /// Whether `GPOS` positions the run and `GSUB` or `GPOS` has a `mark`
    /// feature for the language system.
    pub has_gpos_mark: bool,
    /// The feature flags of each `morx` chain, when `morx` applies.
    pub morx_flags: Vec<u32>,
}

impl Plan {
    /// The mask and shift that a request for `tag` over part of the run
    /// sets, (0, 0) when the plan has no bits for it or a later request
    /// for the whole run supersedes it. O(log f).
    pub fn range_mask(&self, tag: Tag) -> (u32, u32) {
        self.feature(tag)
            .filter(|f| !f.global)
            .map_or((0, 0), |f| (f.mask, f.shift))
    }

    /// The mask of `tag` at value 1. O(log f).
    pub fn one_mask(&self, tag: Tag) -> u32 {
        self.feature(tag).map_or(0, |f| f.one_mask)
    }

    /// The bits of `tag`. O(log f).
    fn feature(&self, tag: Tag) -> Option<&FeatureMap> {
        self.features
            .binary_search_by_key(&tag, |f| f.tag)
            .ok()
            .map(|i| &self.features[i])
    }

    /// The index of `tag` among `table`'s features of the language
    /// system, if the plan found it there. O(log f).
    fn feature_index(&self, table: usize, tag: Tag) -> Option<u16> {
        self.feature(tag).and_then(|f| f.index[table])
    }

    /// The `GSUB` lookups of `tag`'s stage that `tag`'s mask enables:
    /// those a sequence is tested against for the feature. O(log f +
    /// the stage's lookups).
    pub fn feature_stage_lookups(&self, tag: Tag) -> Vec<u16> {
        let Some(feature) = self.feature(tag) else {
            return Vec::new();
        };
        let stage = feature.stage[GSUB];
        let stages = &self.stages[GSUB];
        let Some(&end) = stages.get(stage) else {
            return Vec::new();
        };
        let start = if stage == 0 { 0 } else { stages[stage - 1] };
        self.lookups[GSUB][start..end]
            .iter()
            .filter(|lookup| lookup.mask & feature.mask != 0)
            .map(|lookup| lookup.index)
            .collect()
    }
}

/// Collects features for a plan.
struct Builder {
    infos: Vec<FeatureInfo>,
    stage: [usize; 2],
    pauses: Vec<(usize, Pause)>,
}

impl Builder {
    /// Ends the current `GSUB` stage.
    fn pause(&mut self) {
        self.stage[GSUB] += 1;
    }

    /// Ends the current `GSUB` stage, running `pause` after it.
    fn pause_with(&mut self, pause: Pause) {
        self.pauses.push((self.stage[GSUB], pause));
        self.pause();
    }

    fn add(&mut self, tag: &[u8; 4], flags: u8, value: u32) {
        self.add_tag(Tag::new(tag), flags, value);
    }

    fn add_tag(&mut self, tag: Tag, flags: u8, value: u32) {
        let seq = self.infos.len() + 1;
        self.infos.push(FeatureInfo {
            tag,
            seq,
            max_value: value,
            flags,
            default_value: if flags & fflag::GLOBAL != 0 { value } else { 0 },
            stage: self.stage,
        });
    }

    fn enable(&mut self, tag: &[u8; 4], flags: u8, value: u32) {
        self.add(tag, fflag::GLOBAL | flags, value);
    }
}

/// A table's chosen script and language system.
struct Selection {
    script: Option<u16>,
    chosen: Option<Tag>,
    language: Option<u16>,
}

/// The script and language system of `table` for `tags`, falling back to
/// `DFLT`, `dflt`, and `latn` scripts and the `dflt` language as HarfBuzz
/// does. O(tags × log scripts).
fn select(table: &Table, tags: &tag::Tags) -> Selection {
    let mut script = None;
    let mut chosen = None;
    for &tag in &tags.scripts {
        if let Some(index) = table.find_script(tag) {
            script = Some(index);
            chosen = Some(tag);
            break;
        }
    }
    if script.is_none() {
        for fallback in [DFLT, DFLT_LANGUAGE, LATN] {
            if let Some(index) = table.find_script(fallback) {
                script = Some(index);
                chosen = Some(fallback);
                break;
            }
        }
    }
    let language = script.and_then(|index| {
        let script = table.script(index).ok()?;
        tags.languages
            .iter()
            .find_map(|&tag| script.find_language(tag))
            .or_else(|| script.find_language(DFLT_LANGUAGE))
    });
    Selection {
        script,
        chosen,
        language,
    }
}

/// The number of bits `value` takes. O(1).
fn bit_storage(value: u32) -> u32 {
    32 - value.leading_zeros()
}

/// The features of the selected language system: each tag's first
/// feature index, sorted by tag. O(f log f).
fn language_features(table: &Table, selection: &Selection) -> Vec<(Tag, u16)> {
    let Some(script) = selection.script else {
        return Vec::new();
    };
    let Ok(language) = table
        .script(script)
        .and_then(|script| script.language(selection.language))
    else {
        return Vec::new();
    };
    let mut features: Vec<(Tag, u16)> = language
        .features()
        .filter_map(|index| Some((table.feature_tag(index).ok()?, index)))
        .collect();
    // A stable sort keeps the first of a tag first.
    features.sort_by_key(|&(tag, _)| tag);
    features.dedup_by_key(|&mut (tag, _)| tag);
    features
}

/// Builds the plan of `key` for a face whose tables are `tables`
/// (`GSUB` and `GPOS`, parsed) with `layout`'s lookups. O(f log f + stages ×
/// f + l log l + f × s) for f features, l lookups they take, and s
/// substitutions of the feature variations that hold.
pub fn build(
    key: PlanKey,
    layout: &Layout,
    tables: [Option<Table>; 2],
    has_gdef_classes: bool,
    has_kern: bool,
    cross_stream_kern: bool,
) -> Plan {
    let tags = tag::tags(key.script, &key.language);
    let selections = [0, 1].map(|i| match &tables[i] {
        Some(table) => select(table, &tags),
        None => Selection {
            script: None,
            chosen: None,
            language: None,
        },
    });
    let chosen_script = [selections[0].chosen, selections[1].chosen];
    let language_systems = [0, 1].map(|i| match &tables[i] {
        Some(table) => {
            let required = selections[i]
                .script
                .and_then(|s| table.script(s).ok())
                .and_then(|s| s.language(selections[i].language).ok())
                .map_or(0xFFFF, |l| l.required);
            let required = (required != 0xFFFF)
                .then(|| Some((required, table.feature_tag(required).ok()?)))
                .flatten();
            (language_features(table, &selections[i]), required)
        }
        None => (Vec::new(), None),
    });

    // `morx` applies only to faces without `GSUB`, which FæType prefers
    // (`docs/design.md`, Tables).
    let apply_morx = layout.morx.is_some();
    // Mark zeroing and fallback positioning follow the script's own
    // shaper, even when `morx` replaces it, as in HarfBuzz.
    let categorized = categorize(key.script, chosen_script[GSUB]);
    let script_zero_marks = categorized.zero_marks() != ZeroMarks::None;
    let script_fallback_position = categorized.fallback_position();
    let shaper = if apply_morx && categorized != Shaper::Default {
        Shaper::Dumber
    } else {
        categorized
    };

    let mut builder = Builder {
        infos: Vec::new(),
        stage: [0, 0],
        pauses: Vec::new(),
    };
    builder.enable(b"rvrn", 0, 1);
    builder.pause();
    match key.direction {
        Direction::LeftToRight => {
            builder.enable(b"ltra", 0, 1);
            builder.enable(b"ltrm", 0, 1);
        }
        Direction::RightToLeft => {
            builder.enable(b"rtla", 0, 1);
            builder.add(b"rtlm", 0, 1);
        }
    }
    builder.add(b"frac", 0, 1);
    builder.add(b"numr", 0, 1);
    builder.add(b"dnom", 0, 1);
    builder.enable(b"rand", fflag::RANDOM, MAX_VALUE);
    builder.enable(b"Harf", 0, 1);
    builder.enable(b"HARF", 0, 1);
    let mut stch_stage = None;
    match shaper {
        Shaper::Hangul => {
            for tag in [b"ljmo", b"vjmo", b"tjmo"] {
                builder.add(tag, 0, 1);
            }
        }
        Shaper::Arabic => {
            let has_rclt = language_systems.iter().any(|(features, _)| {
                features
                    .binary_search_by_key(&Tag::new(b"rclt"), |&(tag, _)| tag)
                    .is_ok()
            });
            stch_stage = Some(arabic_features(&mut builder, key.script, has_rclt));
        }
        Shaper::Indic => indic_features(&mut builder),
        Shaper::Khmer => khmer_features(&mut builder),
        Shaper::Myanmar => myanmar_features(&mut builder),
        Shaper::Universal => {
            universal_features(&mut builder);
        }
        _ => {}
    }
    builder.enable(b"Buzz", 0, 1);
    builder.enable(b"BUZZ", 0, 1);
    for (tag, flags) in [
        (b"abvm", 0),
        (b"blwm", 0),
        (b"ccmp", 0),
        (b"locl", 0),
        (b"mark", fflag::MANUAL_ZWNJ | fflag::MANUAL_ZWJ),
        (b"mkmk", fflag::MANUAL_ZWNJ | fflag::MANUAL_ZWJ),
        (b"rlig", 0),
    ] {
        builder.enable(tag, flags, 1);
    }
    for (tag, flags) in [
        (b"calt", 0),
        (b"clig", 0),
        (b"curs", 0),
        (b"dist", 0),
        (b"kern", fflag::HAS_FALLBACK),
        (b"liga", 0),
        (b"rclt", 0),
    ] {
        builder.enable(tag, flags, 1);
    }
    if matches!(shaper, Shaper::Indic | Shaper::Khmer) {
        // Uniscribe applies no `liga` to Indic or Khmer text, as
        // HarfBuzz's shapers have it, though it does to Myanmar; a user
        // may.
        builder.enable(b"liga", 0, 0);
    }
    for feature in &key.features {
        let flags = if feature.is_global() {
            fflag::GLOBAL
        } else {
            0
        };
        builder.add_tag(feature.tag, flags, feature.value);
    }
    match shaper {
        Shaper::Hangul => builder.add(b"calt", 0, 1),
        // Microsoft's Khmer specification joins vowels to subscripts by
        // `clig`, so it applies whatever the caller asks.
        Shaper::Khmer => builder.enable(b"clig", 0, 1),
        _ => {}
    }

    // Sort by tag and merge duplicates.
    let mut infos = builder.infos;
    infos.sort_by_key(|info| (info.tag, info.seq));
    let mut merged: Vec<FeatureInfo> = Vec::with_capacity(infos.len());
    for info in infos {
        match merged.last_mut() {
            Some(last) if last.tag == info.tag => {
                if info.flags & fflag::GLOBAL != 0 {
                    last.flags |= fflag::GLOBAL;
                    last.max_value = info.max_value;
                    last.default_value = info.default_value;
                } else {
                    last.flags &= !fflag::GLOBAL;
                    last.max_value = last.max_value.max(info.max_value);
                }
                last.flags |= info.flags & fflag::HAS_FALLBACK;
                last.stage[0] = last.stage[0].min(info.stage[0]);
                last.stage[1] = last.stage[1].min(info.stage[1]);
            }
            _ => merged.push(info),
        }
    }

    // Allocate bits.
    let mut global_mask = GLOBAL_MASK;
    let mut next_bit = GLYPH_FLAGS.count_ones() + 1;
    let mut required_stage = [0usize; 2];
    let mut features = Vec::new();
    for info in &merged {
        let bits = if info.flags & fflag::GLOBAL != 0 && info.max_value == 1 {
            0
        } else {
            bit_storage(info.max_value).min(MAX_BITS)
        };
        if info.max_value == 0 || next_bit + bits > GLOBAL_SHIFT {
            continue;
        }
        let mut found = false;
        let mut index = [None, None];
        for table in [GSUB, GPOS] {
            let (features, required) = &language_systems[table];
            if required.is_some_and(|(_, tag)| tag == info.tag) {
                required_stage[table] = info.stage[table];
            }
            if let Ok(i) = features.binary_search_by_key(&info.tag, |&(tag, _)| tag) {
                index[table] = Some(features[i].1);
                found = true;
            }
        }
        if !found && info.flags & fflag::GLOBAL_SEARCH != 0 {
            for table in [GSUB, GPOS] {
                if let Some(t) = &tables[table] {
                    index[table] = t.find_feature(info.tag);
                    found |= index[table].is_some();
                }
            }
        }
        if !found && info.flags & fflag::HAS_FALLBACK == 0 {
            continue;
        }
        let (shift, mask) = if info.flags & fflag::GLOBAL != 0 && info.max_value == 1 {
            (GLOBAL_SHIFT, GLOBAL_MASK)
        } else {
            let shift = next_bit;
            let mask = (1u32 << (next_bit + bits)) - (1u32 << next_bit);
            next_bit += bits;
            global_mask |= (info.default_value << shift) & mask;
            (shift, mask)
        };
        features.push(FeatureMap {
            tag: info.tag,
            index,
            stage: info.stage,
            shift,
            mask,
            one_mask: (1u32 << shift) & mask,
            global: info.flags & fflag::GLOBAL != 0,
            auto_zwnj: info.flags & fflag::MANUAL_ZWNJ == 0,
            auto_zwj: info.flags & fflag::MANUAL_ZWJ == 0,
            random: info.flags & fflag::RANDOM != 0,
            per_syllable: info.flags & fflag::PER_SYLLABLE != 0,
        });
    }
    features.sort_by_key(|f| f.tag);

    // The lookups of each stage, by lookup index.
    let stage_count = [builder.stage[GSUB] + 1, builder.stage[GPOS] + 1];
    let mut lookups: [Vec<LookupMap>; 2] = [Vec::new(), Vec::new()];
    let mut stages: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for table in [GSUB, GPOS] {
        let (Some(t), Some(prepared)) = (&tables[table], &layout.tables[table]) else {
            stages[table] = vec![0; stage_count[table]];
            continue;
        };
        let lookup_count = prepared.lookups.len();
        let variations = t.feature_variations();
        let add = |list: &mut Vec<LookupMap>, index: u16, map: LookupMap| {
            let feature = key.variations[table]
                .and_then(|record| variations.and_then(|fv| fv.substitute(record, index)))
                .or_else(|| t.feature(index).ok());
            for lookup in feature.iter().flat_map(|f| f.lookups()) {
                if usize::from(lookup) < lookup_count {
                    list.push(LookupMap {
                        index: lookup,
                        ..map
                    });
                }
            }
        };
        let list = &mut lookups[table];
        for stage in 0..stage_count[table] {
            let start = list.len();
            if let Some((required, _)) = language_systems[table].1 {
                if required_stage[table] == stage {
                    add(
                        list,
                        required,
                        LookupMap {
                            index: 0,
                            mask: GLOBAL_MASK,
                            auto_zwnj: true,
                            auto_zwj: true,
                            random: false,
                            per_syllable: false,
                        },
                    );
                }
            }
            for feature in features.iter().filter(|f| f.stage[table] == stage) {
                if let Some(index) = feature.index[table] {
                    add(
                        list,
                        index,
                        LookupMap {
                            index: 0,
                            mask: feature.mask,
                            auto_zwnj: feature.auto_zwnj,
                            auto_zwj: feature.auto_zwj,
                            random: feature.random,
                            // Syllables bound `GSUB` lookups only.
                            per_syllable: feature.per_syllable && table == GSUB,
                        },
                    );
                }
            }
            // Sort the stage's lookups and merge duplicates.
            let mut stage_lookups = list.split_off(start);
            stage_lookups.sort_by_key(|l| l.index);
            for lookup in stage_lookups {
                let in_stage = list.len() > start;
                match list.last_mut() {
                    Some(last) if in_stage && last.index == lookup.index => {
                        last.mask |= lookup.mask;
                        last.auto_zwnj &= lookup.auto_zwnj;
                        last.auto_zwj &= lookup.auto_zwj;
                    }
                    _ => list.push(lookup),
                }
            }
            stages[table].push(list.len());
        }
    }

    let mut plan = Plan {
        shaper,
        direction: key.direction,
        script: key.script,
        chosen_script,
        global_mask,
        features,
        lookups,
        stages,
        apply_gpos: false,
        apply_kern: false,
        apply_morx,
        zero_marks: false,
        fallback_glyph_classes: !has_gdef_classes,
        fallback_mark_positioning: false,
        adjust_mark_positioning_when_zeroing: false,
        frac_mask: 0,
        numr_mask: 0,
        dnom_mask: 0,
        has_frac: false,
        rtlm_mask: 0,
        kern_mask: 0,
        jamo_masks: [0; 4],
        calt_mask: 0,
        form_masks: [0; 8],
        pauses: builder.pauses,
        indic: None,
        universal: None,
        has_gpos_mark: false,
        morx_flags: Vec::new(),
        key,
    };
    plan.frac_mask = plan.one_mask(Tag::new(b"frac"));
    plan.numr_mask = plan.one_mask(Tag::new(b"numr"));
    plan.dnom_mask = plan.one_mask(Tag::new(b"dnom"));
    plan.has_frac = plan.frac_mask != 0 || (plan.numr_mask != 0 && plan.dnom_mask != 0);
    plan.rtlm_mask = plan.one_mask(Tag::new(b"rtlm"));
    plan.kern_mask = plan.feature(Tag::new(b"kern")).map_or(0, |f| f.mask);
    plan.calt_mask = plan.one_mask(Tag::new(b"calt"));
    plan.jamo_masks = [
        0,
        plan.one_mask(Tag::new(b"ljmo")),
        plan.one_mask(Tag::new(b"vjmo")),
        plan.one_mask(Tag::new(b"tjmo")),
    ];
    for (form, tag) in super::joining::FEATURES.iter().enumerate() {
        plan.form_masks[form + 1] = plan.one_mask(Tag::new(tag));
    }
    if let (Some(stage), true) = (stch_stage, plan.one_mask(Tag::new(b"stch")) != 0) {
        plan.pauses.insert(0, (stage, Pause::RecordStch));
    }
    if plan.shaper == Shaper::Indic {
        plan.indic = Some(super::indic::IndicPlan::new(&plan));
    }
    if plan.shaper == Shaper::Universal {
        plan.universal = Some(super::universal::UniversalPlan::new(&plan));
    }
    // Who positions: GPOS, else kern, else the fallbacks.
    let has_gpos_kern = plan.feature_index(GPOS, Tag::new(b"kern")).is_some();
    // The Hebrew shaper positions by `GPOS` only when `GPOS` has the
    // `hebr` script, as HarfBuzz's does.
    let disable_gpos =
        plan.shaper == Shaper::Hebrew && plan.chosen_script[GPOS] != Some(Tag::new(b"hebr"));
    plan.apply_gpos = tables[GPOS].is_some() && !disable_gpos;
    plan.has_gpos_mark = plan.apply_gpos && plan.one_mask(Tag::new(b"mark")) != 0;
    if (!has_gpos_kern || !plan.apply_gpos) && has_kern {
        plan.apply_kern = script_fallback_position;
    }
    plan.zero_marks = script_zero_marks;
    plan.adjust_mark_positioning_when_zeroing =
        !plan.apply_gpos && (!plan.apply_kern || !cross_stream_kern);
    plan.fallback_mark_positioning =
        plan.adjust_mark_positioning_when_zeroing && script_fallback_position;
    // Apple Color Emoji's sequences expect marks left where `morx` puts
    // them.
    if plan.apply_morx {
        plan.adjust_mark_positioning_when_zeroing = false;
    }
    plan
}

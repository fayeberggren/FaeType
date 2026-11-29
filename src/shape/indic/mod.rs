//! The Indic shaper (`docs/design.md`, Shaping), for Devanagari, Bengali,
//! Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, and Malayalam, as
//! Microsoft's script development specifications describe it and
//! HarfBuzz's `hb-ot-shaper-indic.cc` shapes them: each character's
//! category and position ([`category`]), syllables ([`machine`]) with
//! dotted circles in broken ones, base-consonant search, reph and
//! pre-base forms, and initial reordering before the basic shaping
//! features, and the final reordering of matras, reph, and pre-base
//! consonants after them ([`reorder`]). The plan applies the basic
//! features one stage each and the presentation features together, all
//! within syllables and with joiners matched as glyphs.
//!
//! A script tag ending in `2` (`dev2`) selects the specifications' new
//! model; any other (`deva`, or none) the old one, in which consonant
//! forms come from consonant + halant lookups, a post-base halant moves
//! to the syllable's last consonant, and Devanagari's Ra + halant before
//! the base takes `blwf`.

pub mod category;
pub mod machine;
mod reorder;

use std::collections::HashMap;

use crate::face::Face;
use crate::tables::Tag;
use crate::unicode::props::Script;

use super::apply::Tables;
use super::buffer::{Buffer, GlyphInfo, gprops};
use super::gsub;
use super::normalize::nominal;
use super::plan::Plan;
use super::unicode;
use category::{Category, Position};
use machine::Kind;

/// The longest syllable reordering takes as one: longer ones are cut
/// into pieces of this length, and their glyphs merged into one cluster
/// (`docs/design.md`, Shaping, limits).
pub const MAX_SYLLABLE: usize = 64;

/// How a script's text asks for reph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RephMode {
    /// Ra + halant forms reph.
    Implicit,
    /// Ra + halant + ZWJ forms reph.
    Explicit,
    /// Reph is a character of its own, Malayalam's dot reph.
    Logical,
}

/// Which consonants before the base take below-base forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlwfMode {
    PreAndPost,
    PostOnly,
}

/// A script's configuration. Every script finds its base as the last
/// consonant without a below-base or post-base form, and tries `pref` on
/// halant + consonant pairs. The reph classes are the specifications'
/// "Character reordering classes"; Malayalam's dot reph is its
/// specification's; Telugu forms reph only from Ra + halant + ZWJ, since
/// its text writes Ra + halant + consonant with Ra in full and the
/// consonant subjoined, though the specification's general text has ZWJ
/// prevent reph, as HarfBuzz reads it; and that Telugu and Kannada take
/// below-base forms after the base only is the old specification's
/// syllable order for them ("{Cpre + H} + Cbase + … + {Cbelow + H}").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The virama, whose glyph tests which consonants have forms.
    pub virama: u32,
    /// The reordering class of reph.
    pub reph_position: Position,
    pub reph_mode: RephMode,
    pub blwf_mode: BlwfMode,
}

/// The configuration of `script`. O(1).
pub fn config(script: Script) -> Config {
    use Position::*;
    let (virama, reph_position, reph_mode, blwf_mode) = match script {
        Script::Bengali => (
            0x09CD,
            AfterSubscript,
            RephMode::Implicit,
            BlwfMode::PreAndPost,
        ),
        Script::Gurmukhi => (
            0x0A4D,
            BeforeSubscript,
            RephMode::Implicit,
            BlwfMode::PreAndPost,
        ),
        Script::Gujarati => (
            0x0ACD,
            BeforePostscript,
            RephMode::Implicit,
            BlwfMode::PreAndPost,
        ),
        Script::Oriya => (0x0B4D, AfterMain, RephMode::Implicit, BlwfMode::PreAndPost),
        Script::Tamil => (
            0x0BCD,
            AfterPostscript,
            RephMode::Implicit,
            BlwfMode::PreAndPost,
        ),
        Script::Telugu => (
            0x0C4D,
            AfterPostscript,
            RephMode::Explicit,
            BlwfMode::PostOnly,
        ),
        Script::Kannada => (
            0x0CCD,
            AfterPostscript,
            RephMode::Implicit,
            BlwfMode::PostOnly,
        ),
        Script::Malayalam => (0x0D4D, AfterMain, RephMode::Logical, BlwfMode::PreAndPost),
        _ => (
            0x094D,
            BeforePostscript,
            RephMode::Implicit,
            BlwfMode::PreAndPost,
        ),
    };
    Config {
        virama,
        reph_position,
        reph_mode,
        blwf_mode,
    }
}

/// The basic shaping features, each applied alone in its own stage, and
/// whether each is on for every glyph (else initial reordering enables
/// it where it applies).
pub const BASIC_FEATURES: [(&[u8; 4], bool); 11] = [
    (b"nukt", true),
    (b"akhn", true),
    (b"rphf", false),
    (b"rkrf", true),
    (b"pref", false),
    (b"blwf", false),
    (b"abvf", false),
    (b"half", false),
    (b"pstf", false),
    (b"vatu", true),
    (b"cjct", true),
];

/// The presentation features, applied together after final reordering:
/// `init` where final reordering enables it.
pub const PRESENTATION_FEATURES: [(&[u8; 4], bool); 6] = [
    (b"init", false),
    (b"pres", true),
    (b"abvs", true),
    (b"blws", true),
    (b"psts", true),
    (b"haln", true),
];

/// The mask bits of the features reordering enables.
#[derive(Clone, Copy, Debug, Default)]
pub struct Masks {
    pub rphf: u32,
    pub pref: u32,
    pub blwf: u32,
    pub abvf: u32,
    pub half: u32,
    pub pstf: u32,
    pub init: u32,
}

/// The lookups of a feature, which reordering tests sequences against.
#[derive(Clone, Debug, Default)]
pub struct WouldSubstitute {
    lookups: Vec<u16>,
}

/// What the Indic shaper keeps in a plan.
#[derive(Clone, Debug)]
pub struct IndicPlan {
    pub script: Script,
    pub config: Config,
    /// The font's script tag is not a `2` tag.
    pub old_spec: bool,
    /// Feature tests ignore lookups with context; the old specification
    /// and Malayalam fonts need them.
    pub zero_context: bool,
    pub masks: Masks,
    pub rphf: WouldSubstitute,
    pub pref: WouldSubstitute,
    pub blwf: WouldSubstitute,
    pub pstf: WouldSubstitute,
    pub vatu: WouldSubstitute,
}

impl IndicPlan {
    /// The Indic data of `plan`, whose features and lookups are
    /// compiled. O(lookups).
    pub fn new(plan: &Plan) -> IndicPlan {
        let old_spec = plan.chosen_script[super::accel::GSUB].is_none_or(|tag| tag.0[3] != b'2');
        let mask = |tag: &[u8; 4]| plan.one_mask(Tag::new(tag));
        let would = |tag: &[u8; 4]| WouldSubstitute {
            lookups: plan.feature_stage_lookups(Tag::new(tag)),
        };
        IndicPlan {
            script: plan.script,
            config: config(plan.script),
            old_spec,
            zero_context: !old_spec && plan.script != Script::Malayalam,
            masks: Masks {
                rphf: mask(b"rphf"),
                pref: mask(b"pref"),
                blwf: mask(b"blwf"),
                abvf: mask(b"abvf"),
                half: mask(b"half"),
                pstf: mask(b"pstf"),
                init: mask(b"init"),
            },
            rphf: would(b"rphf"),
            pref: would(b"pref"),
            blwf: would(b"blwf"),
            pstf: would(b"pstf"),
            vatu: would(b"vatu"),
        }
    }

    /// Whether `feature`'s lookups would substitute `glyphs` as they are,
    /// without context when the plan asks; each rule tried is charged.
    /// O(lookups × rules).
    fn would_substitute(
        &self,
        feature: &WouldSubstitute,
        t: &Tables,
        buffer: &mut Buffer,
        glyphs: &[u16],
    ) -> bool {
        let mut rules = 0;
        let found = feature
            .lookups
            .iter()
            .any(|&lookup| gsub::would_apply(t, lookup, glyphs, self.zero_context, &mut rules));
        buffer.charge(rules);
        found
    }
}

/// The glyphs of a face the shaper uses: the script's virama and the
/// dotted circle.
#[derive(Clone, Copy, Debug)]
pub struct RunGlyphs {
    pub virama: Option<u16>,
    pub dotted_circle: Option<u16>,
}

impl RunGlyphs {
    /// The glyphs of `face` for `plan`. O(log cmap).
    pub fn new(face: &Face, plan: &IndicPlan) -> RunGlyphs {
        RunGlyphs {
            virama: nominal(face, plan.config.virama).filter(|&g| g != 0),
            dotted_circle: nominal(face, 0x25CC).filter(|&g| g != 0),
        }
    }
}

pub fn category(info: &GlyphInfo) -> Category {
    Category::from_u8(info.shaper)
}

pub fn position(info: &GlyphInfo) -> Position {
    Position::from_u8(info.shaper_position)
}

fn set_position(info: &mut GlyphInfo, position: Position) {
    info.shaper_position = position as u8;
}

/// The syllable's kind of a glyph.
fn kind(info: &GlyphInfo) -> Kind {
    Kind::from_u8(info.syllable & 0x0F)
}

/// Whether normalisation keeps `u` whole, though Unicode decomposes it:
/// Devanagari RRA, which as Ra + nukta would form reph; Bengali RRA and
/// RHA, which fonts draw as letters of their own; and Tamil AU, which
/// would become a letter and a vowel sign.
pub fn keeps_whole(u: u32) -> bool {
    matches!(u, 0x0931 | 0x09DC | 0x09DD | 0x0B94)
}

/// What `starter` and the mark `b` recompose to: nothing for a starter
/// that is itself a mark, so split vowel signs stay split; Bengali YYA,
/// which Unicode excludes from composition but fonts draw as a letter;
/// else their canonical composition. O(1).
pub fn compose(starter: &GlyphInfo, b: u32) -> Option<u32> {
    if starter.is_mark_category() {
        return None;
    }
    if (starter.codepoint, b) == (0x09AF, 0x09BC) {
        return Some(0x09DF);
    }
    let (a, b) = (char::from_u32(starter.codepoint)?, char::from_u32(b)?);
    crate::unicode::normalize::compose(a, b).map(|c| c as u32)
}

/// Sets each glyph's category and position from its character. O(n).
pub fn setup_masks(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        let (category, position) = char::from_u32(info.codepoint)
            .map_or((Category::X, Position::End), category::properties);
        info.shaper = category as u8;
        set_position(info, position);
    }
}

/// The ends of the syllables of `buffer`, each a run of glyphs with one
/// syllable value. O(n).
fn syllable_ends(buffer: &Buffer) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut start = 0;
    while start < buffer.len() {
        start = buffer.group_end(start, |a, b| a.syllable == b.syllable);
        ends.push(start);
    }
    ends
}

/// Numbers the syllables, cutting those longer than [`MAX_SYLLABLE`]
/// glyphs into pieces of that length, each a syllable of the same kind,
/// after merging the long one's glyphs into one cluster so the cut is no
/// break; serials run from 1 to 15 and wrap, so neighbours differ.
/// O(n).
fn number_syllables(buffer: &mut Buffer, syllables: &[(usize, Kind)]) {
    let mut serial = 0u8;
    let mut start = 0;
    for &(end, kind) in syllables {
        if end - start > MAX_SYLLABLE {
            buffer.merge_clusters(start, end);
        }
        let mut piece = start;
        while piece < end {
            let piece_end = (piece + MAX_SYLLABLE).min(end);
            serial = serial % 15 + 1;
            for info in &mut buffer.info[piece..piece_end] {
                info.syllable = serial << 4 | kind as u8;
            }
            piece = piece_end;
        }
        start = end;
    }
}

/// Finds the run's syllables and marks each unsafe to break inside: the
/// first pause, before any lookup of the shaper's. O(n).
pub fn setup_syllables(buffer: &mut Buffer) {
    let categories: Vec<Category> = buffer.info.iter().map(category).collect();
    let syllables = machine::syllables(&categories);
    number_syllables(buffer, &syllables);
    let mut start = 0;
    for end in syllable_ends(buffer) {
        buffer.unsafe_to_break(start, end);
        start = end;
    }
}

/// Whether a broken cluster starting with `info` takes a dotted circle:
/// every one does but those of superscript and subscript digits, which
/// are spacing characters that need no base.
fn takes_dotted_circle(info: &GlyphInfo) -> bool {
    info.category != crate::unicode::props::GeneralCategory::No
}

/// Puts a dotted circle at the start of each broken cluster, after a
/// leading repha character, as the base its marks lack, when the face
/// has one; its cluster, mask, and syllable are the cluster's first
/// glyph's. Pieces the circle takes over [`MAX_SYLLABLE`] glyphs are cut
/// again. O(n).
fn insert_dotted_circles(buffer: &mut Buffer, t: &Tables, glyph: u16) {
    if !buffer.info.iter().any(|info| kind(info) == Kind::Broken) {
        return;
    }
    let mut circle = GlyphInfo::new(0x25CC, 0);
    unicode::set_props(&mut circle, &mut buffer.scratch);
    circle.glyph = glyph;
    circle.glyph_props = if t.gdef.has_glyph_classes() {
        t.glyph_props(glyph)
    } else {
        gprops::BASE_GLYPH
    };
    circle.shaper = Category::DottedCircle as u8;
    set_position(&mut circle, Position::End);
    buffer.clear_output();
    let mut last = None;
    let mut inserted = false;
    while buffer.idx < buffer.len() && buffer.successful {
        let first = *buffer.cur();
        if last != Some(first.syllable)
            && kind(&first) == Kind::Broken
            && takes_dotted_circle(&first)
        {
            last = Some(first.syllable);
            while buffer.idx < buffer.len()
                && buffer.successful
                && buffer.cur().syllable == first.syllable
                && category(buffer.cur()) == Category::Repha
            {
                buffer.next_glyph();
            }
            let mut info = circle;
            info.cluster = first.cluster;
            info.mask = first.mask;
            info.syllable = first.syllable;
            buffer.output_info(info);
            inserted = true;
        } else {
            last = Some(first.syllable);
            buffer.next_glyph();
        }
    }
    buffer.sync();
    if inserted && buffer.successful {
        let ends = syllable_ends(buffer);
        if ends
            .iter()
            .scan(0, |start, &end| Some(end - std::mem::replace(start, end)))
            .any(|len| len > MAX_SYLLABLE)
        {
            let syllables: Vec<(usize, Kind)> = ends
                .iter()
                .map(|&end| (end, kind(&buffer.info[end - 1])))
                .collect();
            number_syllables(buffer, &syllables);
        }
    }
}

/// The position a consonant's forms give it: below the base when the
/// font has a below-base or vattu form for it with the virama, after
/// the base for a post-base or pre-base-reordering form, else a base.
/// Both orders of the pair are tried: the specifications' new model
/// pairs halant + consonant and the old one consonant + halant, and some
/// fonts carry old-model lookups under new-model tags. O(lookups ×
/// rules).
fn consonant_position(
    plan: &IndicPlan,
    t: &Tables,
    buffer: &mut Buffer,
    consonant: u16,
    virama: u16,
) -> Position {
    let pairs = [[virama, consonant], [consonant, virama]];
    let any = |buffer: &mut Buffer, feature: &WouldSubstitute| {
        pairs
            .iter()
            .any(|pair| plan.would_substitute(feature, t, buffer, pair))
    };
    if any(buffer, &plan.blwf) || any(buffer, &plan.vatu) {
        Position::Below
    } else if any(buffer, &plan.pstf) || any(buffer, &plan.pref) {
        Position::PostBase
    } else {
        Position::Base
    }
}

/// Initial reordering, after `locl` and `ccmp`: consonants take the
/// positions their forms give them, broken clusters their dotted
/// circles, and each consonant, vowel, standalone, and broken syllable
/// is reordered and has its features enabled ([`reorder::initial`]).
/// O(n + g × lookups × rules + Σ syllable²), for the g distinct
/// consonant glyphs the font's forms are tested for, each once, and the
/// syllables' lengths.
pub fn initial_reordering(plan: &IndicPlan, glyphs: &RunGlyphs, t: &Tables, buffer: &mut Buffer) {
    if let Some(virama) = glyphs.virama {
        let mut known: HashMap<u16, Position> = HashMap::new();
        for i in 0..buffer.len() {
            if position(&buffer.info[i]) != Position::Base {
                continue;
            }
            let consonant = buffer.info[i].glyph;
            let found = match known.get(&consonant) {
                Some(&found) => found,
                None => {
                    let found = consonant_position(plan, t, buffer, consonant, virama);
                    known.insert(consonant, found);
                    found
                }
            };
            set_position(&mut buffer.info[i], found);
        }
    }
    if let Some(circle) = glyphs.dotted_circle {
        insert_dotted_circles(buffer, t, circle);
    }
    let mut start = 0;
    for end in syllable_ends(buffer) {
        if matches!(
            kind(&buffer.info[start]),
            Kind::Consonant | Kind::Vowel | Kind::Standalone | Kind::Broken
        ) {
            reorder::initial(plan, t, buffer, start, end);
        }
        start = end;
    }
}

/// Final reordering, after the basic shaping features, of every
/// syllable ([`reorder::finish`]). O(Σ syllable²).
pub fn final_reordering(plan: &IndicPlan, glyphs: &RunGlyphs, buffer: &mut Buffer) {
    let mut start = 0;
    for end in syllable_ends(buffer) {
        if !buffer.successful {
            break;
        }
        reorder::finish(plan, glyphs, buffer, start, end);
        start = end;
    }
}

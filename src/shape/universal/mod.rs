//! The Universal Shaping Engine (`docs/design.md`, Shaping), for the
//! complex scripts without a shaper of their own and for the Indic
//! scripts in fonts with `xxx3` tags, as Microsoft's "Creating and
//! supporting OpenType fonts for the Universal Shaping Engine" describes
//! it: each character's class ([`category`](mod@category)); cluster validation
//! ([`machine`]), with dotted circles in broken clusters; the basic
//! features one cluster at a time, recording the glyphs `rphf` and `pref`
//! form; the reordering of reph and of pre-base glyphs after them; for
//! the scripts that join, the topographical forms the Arabic shaper's
//! joining states (`ArabicShaping.txt`) give; and the standard
//! typographic features over the whole run.

pub mod category;
pub mod machine;

use crate::unicode::props::{GeneralCategory, Script};

use super::apply::Tables;
use super::buffer::{Buffer, GlyphInfo, gprops};
use super::joining::{self, Class};
use super::plan::Plan;
use super::syllable::{self, DottedCircle};
use category::Category;
use machine::{Kind, Unit};

/// The orthographic unit shaping group, applied together.
pub const BASIC_FEATURES: [&[u8; 4]; 7] = [
    b"rkrf", b"abvf", b"blwf", b"half", b"pstf", b"vatu", b"cjct",
];

/// The topographical features of the scripts that join, applied
/// together.
pub const TOPOGRAPHICAL_FEATURES: [&[u8; 4]; 4] = [b"isol", b"init", b"medi", b"fina"];

/// The shaper's own standard typographic features, applied with the
/// common ones over the whole run.
pub const OTHER_FEATURES: [&[u8; 4]; 5] = [b"abvs", b"blws", b"haln", b"pres", b"psts"];

/// Whether `script` joins as Arabic does (`Joining_Type` in
/// `ArabicShaping.txt`), taking topographical forms: Adlam, Chorasmian,
/// Hanifi Rohingya, Mandaic, Manichaean, Mongolian, N'Ko, Old Uyghur,
/// Phags-pa, Psalter Pahlavi, and Sogdian. O(1).
pub fn joins(script: Script) -> bool {
    use Script::*;
    matches!(
        script,
        Adlam
            | Chorasmian
            | HanifiRohingya
            | Mandaic
            | Manichaean
            | Mongolian
            | Nko
            | OldUyghur
            | PhagsPa
            | PsalterPahlavi
            | Sogdian
    )
}

/// What the shaper keeps in a plan: the masks of the features it enables
/// itself.
#[derive(Clone, Copy, Debug)]
pub struct UniversalPlan {
    pub rphf: u32,
    pub pref: u32,
}

impl UniversalPlan {
    /// The shaper's data of `plan`, whose features are compiled. O(log
    /// features).
    pub fn new(plan: &Plan) -> UniversalPlan {
        use crate::tables::Tag;
        UniversalPlan {
            rphf: plan.one_mask(Tag::new(b"rphf")),
            pref: plan.one_mask(Tag::new(b"pref")),
        }
    }
}

/// Flags in a glyph's `shaper_position`: substituted before the
/// substitution flags were last cleared, formed by `rphf`, formed by
/// `pref`.
const REPLACED: u8 = 0x01;
const REPH: u8 = 0x02;
const PREF: u8 = 0x04;

pub fn category(info: &GlyphInfo) -> Category {
    Category::from_u8(info.shaper)
}

/// The cluster kind of a glyph.
fn kind(info: &GlyphInfo) -> Kind {
    Kind::from_u8(syllable::kind(info))
}

/// What `starter` and the mark `b` recompose to: nothing for a starter
/// that is itself a mark, so split vowels stay split, as the
/// specification validates clusters on them; else their canonical
/// composition. O(1).
pub fn compose(starter: &GlyphInfo, b: u32) -> Option<u32> {
    if starter.is_mark_category() {
        return None;
    }
    let (a, b) = (char::from_u32(starter.codepoint)?, char::from_u32(b)?);
    crate::unicode::normalize::compose(a, b).map(|c| c as u32)
}

/// Whether `u` is a Mongolian free variation selector, which selects a
/// variant of the letter before it.
fn is_free_variation_selector(u: u32) -> bool {
    matches!(u, 0x180B..=0x180D | 0x180F)
}

/// Sets each glyph's joining form in its `shaper` field
/// ([`joining::assign`]), with `before` and `after` the joining
/// neighbours beyond the run. A Mongolian free variation selector takes
/// the form of the character before it, whose variant it selects, so a
/// ligature of the two applies under that form's feature. O(n).
fn assign_forms(buffer: &mut Buffer, before: Option<Class>, after: Option<Class>) {
    joining::assign(buffer, before, after);
    for i in 1..buffer.len() {
        if is_free_variation_selector(buffer.info[i].codepoint) {
            buffer.info[i].shaper = buffer.info[i - 1].shaper;
        }
    }
}

/// Sets each glyph's joining form and its feature mask, for the scripts
/// that join (`assign_forms`), then its class. O(n log overrides).
pub fn setup_masks(plan: &Plan, buffer: &mut Buffer, before: Option<Class>, after: Option<Class>) {
    if joins(plan.script) {
        assign_forms(buffer, before, after);
        for info in &mut buffer.info {
            info.mask |= plan.form_masks[usize::from(info.shaper)];
        }
    }
    for info in &mut buffer.info {
        let category = char::from_u32(info.codepoint).map_or(Category::O, category::category);
        info.shaper = category as u8;
        info.shaper_position = 0;
    }
}

/// Whether a cluster of `kind` is reordered and has `rphf` and `pref`
/// applied: the standard, virama-terminated, and broken ones.
fn reorders(kind: Kind) -> bool {
    matches!(kind, Kind::Standard | Kind::ViramaTerminated | Kind::Broken)
}

/// The machine's view of `info`: its class, and whether it is a mark of
/// `General_Category` Mn or Mc.
fn unit(info: &GlyphInfo) -> Unit {
    Unit {
        category: category(info),
        mark: matches!(info.category, GeneralCategory::Mn | GeneralCategory::Mc),
    }
}

/// The clusters of `infos`, each one's end and kind. O(n).
fn syllables(infos: &[GlyphInfo]) -> Vec<(usize, u8)> {
    let units: Vec<Unit> = infos.iter().map(unit).collect();
    machine::syllables(&units)
        .into_iter()
        .map(|(end, kind)| (end, kind as u8))
        .collect()
}

/// Whether the first cluster of the characters `text` is broken, so it
/// takes a dotted circle wherever it stands. O(text log overrides).
pub fn starts_broken_syllable(text: &[u32]) -> bool {
    let infos: Vec<GlyphInfo> = text
        .iter()
        .map(|&u| {
            let mut info = GlyphInfo::new(u, 0);
            let mut flags = 0;
            super::unicode::set_props(&mut info, &mut flags);
            info.shaper = char::from_u32(u).map_or(Category::O, category::category) as u8;
            info
        })
        .collect();
    syllables(&infos)
        .first()
        .is_some_and(|&(_, kind)| kind == Kind::Broken as u8)
}

/// Validates the run's clusters, the first pause, before any lookup of
/// the shaper's: numbers them and marks each unsafe to break inside
/// ([`syllable::setup`]), puts `circle` (when the face has a dotted
/// circle) at the start of each broken cluster, after a leading repha
/// ([`syllable::insert_dotted_circles`]), and enables `rphf` on the
/// first three glyphs of each cluster that reorders, as the
/// specification scopes it, and `pref` on all of them. O(n).
pub fn setup_syllables(plan: &UniversalPlan, t: &Tables, circle: Option<u16>, buffer: &mut Buffer) {
    let found = syllables(&buffer.info);
    syllable::setup(buffer, &found);
    if let Some(glyph) = circle {
        let circle = DottedCircle {
            glyph,
            broken: Kind::Broken as u8,
            category: category::category('\u{25CC}') as u8,
            position: 0,
            after: Some(Category::R as u8),
        };
        syllable::insert_dotted_circles(buffer, t, &circle);
    }
    let mut start = 0;
    for end in syllable::ends(buffer) {
        if reorders(kind(&buffer.info[start])) {
            for (i, info) in buffer.info[start..end].iter_mut().enumerate() {
                if i < 3 {
                    info.mask |= plan.rphf;
                }
                info.mask |= plan.pref;
            }
        }
        start = end;
    }
}

/// Forgets which glyphs were substituted, remembering in their flags
/// those that were, so the glyphs the next feature forms show: before
/// `rphf`, and with [`record_rphf`] before `pref`. O(n).
pub fn clear_substituted(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        if info.substituted() {
            info.shaper_position |= REPLACED;
            info.glyph_props &= !gprops::SUBSTITUTED;
        }
    }
}

/// Flags in each cluster the first glyph with `mask` that the feature
/// just applied substituted. O(n).
fn record(buffer: &mut Buffer, mask: u32, flag: u8) {
    if mask == 0 {
        return;
    }
    let mut start = 0;
    for end in syllable::ends(buffer) {
        if let Some(info) = buffer.info[start..end]
            .iter_mut()
            .find(|info| info.mask & mask != 0 && info.substituted())
        {
            info.shaper_position |= flag;
        }
        start = end;
    }
}

/// Records the glyphs `rphf` formed, which reorder as reph, and clears
/// the substitution flags again for `pref`. O(n).
pub fn record_rphf(plan: &UniversalPlan, buffer: &mut Buffer) {
    record(buffer, plan.rphf, REPH);
    clear_substituted(buffer);
}

/// Records the glyphs `pref` formed, which reorder before the base, and
/// restores the substitution flags of the glyphs substituted before.
/// O(n).
pub fn record_pref(plan: &UniversalPlan, buffer: &mut Buffer) {
    record(buffer, plan.pref, PREF);
    for info in &mut buffer.info {
        if info.shaper_position & REPLACED != 0 {
            info.glyph_props |= gprops::SUBSTITUTED;
        }
    }
}

/// Whether `info` is an explicit virama: a halant or reordering killer
/// that no substitution replaced, which reordering does not cross.
fn is_explicit_halant(info: &GlyphInfo) -> bool {
    use Category::*;
    matches!(category(info), H | HVM | Sk | RK) && !info.substituted()
}

/// Whether `info` comes after the full base: a medial, vowel, vowel
/// modifier, or final.
fn is_post_base(info: &GlyphInfo) -> bool {
    use Category::*;
    matches!(
        category(info),
        MPre | MAbv
            | MBlw
            | MPst
            | VPre
            | VAbv
            | VBlw
            | VPst
            | VMPre
            | VMAbv
            | VMBlw
            | VMPst
            | FAbv
            | FBlw
            | FPst
            | FM
    )
}

/// Whether `info` is a later piece of a glyph a multiple substitution
/// split, which stays where the substitution put it: of a split vowel
/// the font decomposes, only the first piece is the pre-base vowel, as
/// the specification says ("Split vowel handling").
fn later_piece(info: &GlyphInfo) -> bool {
    info.multiplied() && info.lig_comp() != 0
}

/// Reorders cluster `start..end` after the basic features, as the
/// specification's "Glyph reordering" orders it, merging the clusters of
/// the glyphs each move crosses and charging each move, until the
/// operation budget runs out: a reph (a repha, or the glyph `rphf`
/// formed) at the start moves after the full base, before the first
/// glyph that comes after the base or is an explicit virama, else to the
/// end; then, in passes in the specification's order ("Reordering is
/// applied in logical order: rphf, pref, VPre, VMPre"), the first glyph
/// `pref` formed, the pre-base vowels, and the pre-base vowel modifiers,
/// but the [`later_piece`]s of one, each in turn move before the base,
/// so each goes before those moved before it, as the conformance data
/// has two Lepcha pre-base vowels: to the start, or after the last
/// explicit virama before them, which they do not cross. O((end − start)
/// × (1 + the glyphs moved)).
fn reorder_cluster(buffer: &mut Buffer, start: usize, end: usize) {
    let first = buffer.info[start];
    if category(&first) == Category::R || first.shaper_position & REPH != 0 {
        let to = (start + 1..end)
            .find(|&i| is_post_base(&buffer.info[i]) || is_explicit_halant(&buffer.info[i]))
            .map_or(end - 1, |i| i - 1);
        if to > start {
            buffer.charge(to - start);
            buffer.merge_clusters(start, to + 1);
            buffer.info[start..=to].rotate_left(1);
        }
    }
    let passes: [fn(&GlyphInfo) -> bool; 3] = [
        |info| info.shaper_position & PREF != 0,
        |info| category(info) == Category::VPre && !later_piece(info),
        |info| category(info) == Category::VMPre && !later_piece(info),
    ];
    for (pass, moves) in passes.iter().enumerate() {
        let mut target = start;
        for i in start..end {
            if !buffer.successful {
                return;
            }
            let info = &buffer.info[i];
            if is_explicit_halant(info) {
                target = i + 1;
                continue;
            }
            if !moves(info) {
                continue;
            }
            if target < i {
                buffer.charge(i - target);
                buffer.merge_clusters(target, i + 1);
                buffer.info[target..=i].rotate_right(1);
            }
            // Only one glyph `pref` formed reorders.
            if pass == 0 {
                break;
            }
        }
    }
}

/// Reorders every cluster that reorders (`reorder_cluster`), after the
/// basic features. O(Σ cluster length × the glyphs moved).
pub fn reorder(buffer: &mut Buffer) {
    let mut start = 0;
    for end in syllable::ends(buffer) {
        if !buffer.successful {
            break;
        }
        if reorders(kind(&buffer.info[start])) {
            reorder_cluster(buffer, start, end);
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::Direction;
    use crate::shape::joining::{FINA, INIT, MEDI, NONE};
    use Category::*;

    /// A cluster of glyphs 0, 1, … of `categories`, each its own cluster.
    fn cluster(categories: &[Category]) -> Buffer {
        let mut buffer = Buffer::new(categories.len(), Direction::LeftToRight);
        buffer.info = categories
            .iter()
            .enumerate()
            .map(|(i, &category)| {
                let mut info = GlyphInfo::new(0x1B13, i as u32);
                info.glyph = i as u16;
                info.shaper = category as u8;
                info
            })
            .collect();
        buffer
    }

    fn reordered(mut buffer: Buffer) -> (Vec<u16>, Vec<u32>) {
        let len = buffer.len();
        reorder_cluster(&mut buffer, 0, len);
        (
            buffer.info.iter().map(|info| info.glyph).collect(),
            buffer.info.iter().map(|info| info.cluster).collect(),
        )
    }

    fn text(codepoints: &[u32]) -> Buffer {
        let mut buffer = Buffer::new(codepoints.len(), Direction::LeftToRight);
        let mut flags = 0;
        buffer.info = codepoints
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut info = GlyphInfo::new(c, i as u32);
                super::super::unicode::set_props(&mut info, &mut flags);
                info
            })
            .collect();
        buffer
    }

    #[test]
    fn reph_moves_after_the_full_base() {
        // After the base and its modifier, before the vowel; the clusters
        // it crosses merge.
        assert_eq!(
            reordered(cluster(&[R, B, CMBlw, VAbv])),
            (vec![1, 2, 0, 3], vec![0, 0, 0, 3])
        );
        // An explicit virama stops it; a replaced one does not.
        assert_eq!(reordered(cluster(&[R, B, H, B])).0, [1, 0, 2, 3]);
        let mut joined = cluster(&[R, B, H, B]);
        joined.info[2].glyph_props |= gprops::SUBSTITUTED;
        assert_eq!(reordered(joined).0, [1, 2, 3, 0]);
        // A glyph `rphf` formed moves as a repha does.
        let mut formed = cluster(&[B, B, VBlw]);
        formed.info[0].shaper_position |= REPH;
        assert_eq!(reordered(formed).0, [1, 0, 2]);
    }

    #[test]
    fn pre_base_glyphs_move_before_the_base() {
        // A pre-base vowel goes before the base, but not across an
        // explicit virama.
        assert_eq!(
            reordered(cluster(&[B, VAbv, VPre])),
            (vec![2, 0, 1], vec![0, 0, 0])
        );
        assert_eq!(reordered(cluster(&[B, H, B, VPre])).0, [0, 1, 3, 2]);
        // The glyph `pref` formed, then the vowel before it, then the
        // vowel modifier before both.
        let mut pref = cluster(&[B, MBlw, VPre, VMPre]);
        pref.info[1].shaper_position |= PREF;
        assert_eq!(reordered(pref).0, [3, 2, 1, 0]);
        // A medial before the base moves only when `pref` formed it.
        assert_eq!(reordered(cluster(&[B, MPre])).0, [0, 1]);
        // The glyph `pref` formed moves before the vowel does, so the
        // vowel goes before it, wherever it stands; only one moves.
        let mut late = cluster(&[B, VPre, FAbv, FBlw]);
        late.info[2].shaper_position |= PREF;
        late.info[3].shaper_position |= PREF;
        assert_eq!(reordered(late).0, [1, 2, 0, 3]);
    }

    #[test]
    fn later_pieces_of_a_split_pre_base_vowel_stay() {
        let mut split = cluster(&[B, VPre, VPre]);
        split.info[1].glyph_props |= gprops::MULTIPLIED;
        split.info[2].glyph_props |= gprops::MULTIPLIED;
        split.info[2].set_lig_props_for_mark(0, 1);
        assert_eq!(reordered(split).0, [1, 0, 2]);
        // Two pre-base vowels of their own both move, the later before
        // the earlier.
        assert_eq!(reordered(cluster(&[B, VPre, VPre])).0, [2, 1, 0]);
    }

    #[test]
    fn reordering_stops_with_the_operation_budget() {
        // Each move is charged by the glyphs it crosses; once the budget
        // is spent, the rest stay.
        let mut many = cluster(&[B, VPre, VPre, VPre]);
        many.max_ops = 3;
        let (glyphs, _) = reordered(many);
        assert_eq!(glyphs, [2, 1, 0, 3]);
    }

    #[test]
    fn free_variation_selectors_take_the_letters_form() {
        let mut buffer = text(&[0x1820, 0x180B, 0x1820, 0x1820, 0x180C]);
        assign_forms(&mut buffer, None, None);
        let forms: Vec<u8> = buffer.info.iter().map(|info| info.shaper).collect();
        assert_eq!(forms, [INIT, INIT, MEDI, FINA, FINA]);
        // N'Ko joins as Arabic does; its tone marks are transparent.
        let mut buffer = text(&[0x07CA, 0x07EB, 0x07CA]);
        assign_forms(&mut buffer, None, None);
        let forms: Vec<u8> = buffer.info.iter().map(|info| info.shaper).collect();
        assert_eq!(forms, [INIT, NONE, FINA]);
        assert!(joins(Script::Nko) && !joins(Script::Balinese));
    }

    /// `codepoints` with their properties and classes.
    fn classified(codepoints: &[u32]) -> Buffer {
        let mut buffer = text(codepoints);
        for info in &mut buffer.info {
            info.shaper = category::category(char::from_u32(info.codepoint).unwrap()) as u8;
        }
        buffer
    }

    const PLAN: UniversalPlan = UniversalPlan {
        rphf: 1 << 8,
        pref: 1 << 9,
    };

    fn codepoints(buffer: &Buffer) -> Vec<u32> {
        buffer.info.iter().map(|info| info.codepoint).collect()
    }

    #[test]
    fn clusters_take_dotted_circles_and_feature_masks() {
        let t = Tables {
            which: 0,
            data: &[],
            lookups: &[],
            gdef: Default::default(),
            found: &Default::default(),
            store: None,
            scalars: &[],
            ppem: 0,
            upem: 1000,
        };
        // Balinese KA + suku, a lone ulu, KA + ZWJ, and ZWJ + ulu: each
        // broken cluster takes a circle at its start.
        let mut buffer = classified(&[0x1B13, 0x1B38, 0x1B36, 0x1B13, 0x200D, 0x200D, 0x1B36]);
        setup_syllables(&PLAN, &t, Some(99), &mut buffer);
        assert_eq!(
            codepoints(&buffer),
            [
                0x1B13, 0x1B38, 0x25CC, 0x1B36, 0x1B13, 0x200D, 0x25CC, 0x200D, 0x1B36
            ]
        );
        assert_eq!(buffer.info[2].glyph, 99);
        assert_eq!(category(&buffer.info[2]), B);
        // `rphf` on the first three glyphs of each cluster, `pref` on all.
        let mut buffer = classified(&[0x1B13, 0x1B44, 0x1B13, 0x1B38]);
        setup_syllables(&PLAN, &t, Some(99), &mut buffer);
        let both = PLAN.rphf | PLAN.pref;
        let masks: Vec<u32> = buffer.info.iter().map(|info| info.mask & both).collect();
        assert_eq!(masks, [both, both, both, PLAN.pref]);
        // A repha alone takes the circle as its base, after it; without a
        // circle in the face, none.
        let mut buffer = classified(&[0x0D4E]);
        setup_syllables(&PLAN, &t, Some(99), &mut buffer);
        assert_eq!(codepoints(&buffer), [0x0D4E, 0x25CC]);
        let mut buffer = classified(&[0x1B36]);
        setup_syllables(&PLAN, &t, None, &mut buffer);
        assert_eq!(codepoints(&buffer), [0x1B36]);
        // A run that starts with a lone mark starts broken.
        assert!(starts_broken_syllable(&[0x1B36, 0x1B13]));
        assert!(!starts_broken_syllable(&[0x1B13, 0x1B36]));
    }

    #[test]
    fn substitution_flags_are_cleared_and_restored_around_rphf_and_pref() {
        let mut buffer = cluster(&[R, B, MBlw]);
        for info in &mut buffer.info {
            info.syllable = 0x11;
            info.mask = PLAN.rphf | PLAN.pref;
        }
        // `ccmp` substituted the base.
        buffer.info[1].glyph_props |= gprops::SUBSTITUTED;
        clear_substituted(&mut buffer);
        assert!(!buffer.info[1].substituted());
        // `rphf` formed the reph.
        buffer.info[0].glyph_props |= gprops::SUBSTITUTED;
        record_rphf(&PLAN, &mut buffer);
        assert_eq!(buffer.info[0].shaper_position & REPH, REPH);
        assert!(!buffer.info[0].substituted());
        // `pref` formed the medial.
        buffer.info[2].glyph_props |= gprops::SUBSTITUTED;
        record_pref(&PLAN, &mut buffer);
        let flags: Vec<u8> = buffer
            .info
            .iter()
            .map(|info| info.shaper_position & (REPH | PREF))
            .collect();
        assert_eq!(flags, [REPH, 0, PREF]);
        assert!(buffer.info.iter().all(GlyphInfo::substituted));
    }

    #[test]
    fn split_vowels_stay_split() {
        let buffer = text(&[0x0DD9, 0x1B05]);
        assert_eq!(compose(&buffer.info[0], 0x0DCF), None);
        assert_eq!(compose(&buffer.info[1], 0x1B35), Some(0x1B06));
    }
}

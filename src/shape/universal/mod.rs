//! The Universal Shaping Engine (`docs/design.md`, Shaping), for the
//! complex scripts without a shaper of their own and for the Indic
//! scripts in fonts with `xxx3` tags, as Microsoft's "Creating and
//! supporting OpenType fonts for the Universal Shaping Engine" describes
//! it: each character's class ([`category`](mod@category)); cluster validation
//! ([`machine`]), with dotted circles in broken clusters; the basic
//! features one cluster at a time, recording the glyphs `rphf` and `pref`
//! form; the reordering of reph and of pre-base glyphs after them; the
//! topographical forms, which for the scripts that join the Arabic
//! shaper's joining states (`ArabicShaping.txt`) give, and for the others
//! the clusters' places in their words; and the standard typographic
//! features over the whole run.

pub mod category;
pub mod machine;

use crate::unicode::props::Script;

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

/// The topographical features, applied together.
pub const TOPOGRAPHICAL_FEATURES: [&[u8; 4]; 4] = [b"isol", b"init", b"medi", b"fina"];

/// The shaper's own standard typographic features, applied with the
/// common ones over the whole run.
pub const OTHER_FEATURES: [&[u8; 4]; 5] = [b"abvs", b"blws", b"haln", b"pres", b"psts"];

/// Whether `script` joins by character, as Arabic does (`Joining_Type` in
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
    /// The topographical features, in the order of
    /// [`TOPOGRAPHICAL_FEATURES`], for the forms of clusters: 0 in a script
    /// that joins by character, for a feature the font lacks, and for one
    /// asked for over the whole run.
    pub forms: [u32; 4],
}

impl UniversalPlan {
    /// The shaper's data of `plan`, whose features are compiled. O(log
    /// features).
    pub fn new(plan: &Plan) -> UniversalPlan {
        use crate::tables::Tag;
        let mask = |tag: &[u8; 4]| plan.one_mask(Tag::new(tag));
        UniversalPlan {
            rphf: mask(b"rphf"),
            forms: if joins(plan.script) {
                [0; 4]
            } else {
                TOPOGRAPHICAL_FEATURES.map(|tag| match mask(tag) {
                    mask if mask == plan.global_mask => 0,
                    mask => mask,
                })
            },
        }
    }
}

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
/// that join by character (`assign_forms`), then its class. O(n log overrides).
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
    }
}

/// The first character of `infos` in a cluster, and the clusters from
/// there on: each one's end and kind. O(n).
fn syllables(infos: &[GlyphInfo]) -> (usize, Vec<(usize, u8)>) {
    let units: Vec<Unit> = infos
        .iter()
        .map(|info| Unit {
            category: category(info),
            mark: info.is_mark_category(),
        })
        .collect();
    let (first, clusters) = machine::syllables(&units);
    let clusters = clusters.into_iter().map(|(end, kind)| (end, kind as u8));
    (first, clusters.collect())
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
    let (_, clusters) = syllables(&infos);
    clusters
        .first()
        .is_some_and(|&(_, kind)| kind == Kind::Broken as u8)
}

/// Validates the run's clusters, the first pause, before any lookup of
/// the shaper's: numbers them and marks each unsafe to break inside
/// ([`syllable::setup`]); enables `rphf` on a repha, or on the first
/// three glyphs of a cluster that starts with none, as the specification
/// scopes it; gives the clusters their forms (`topographical_forms`); and
/// puts `circle` (when the face has a dotted circle) at the start of each
/// broken cluster, after a leading repha
/// ([`syllable::insert_dotted_circles`]). O(n).
pub fn setup_syllables(plan: &UniversalPlan, t: &Tables, circle: Option<u16>, buffer: &mut Buffer) {
    let (first, clusters) = syllables(&buffer.info);
    syllable::setup(buffer, first, &clusters);
    let mut start = 0;
    for end in syllable::ends(buffer) {
        let repha = category(&buffer.info[start]) == Category::R;
        let scope = if repha { 1 } else { 3 }.min(end - start);
        for info in &mut buffer.info[start..start + scope] {
            info.mask |= plan.rphf;
        }
        start = end;
    }
    topographical_forms(&plan.forms, buffer);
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
}

/// Whether the cluster `infos` takes the form of its place in a word:
/// symbols, hieroglyphs, characters outside any cluster, and the clusters
/// on a generic base do not. O(1).
fn takes_form(infos: &[GlyphInfo]) -> bool {
    let lead = matches!(category(&infos[0]), Category::R | Category::CS);
    let base = infos.get(usize::from(lead));
    base.is_none_or(|base| category(base) != Category::GB)
        && !matches!(
            kind(&infos[0]),
            Kind::Symbol | Kind::Hieroglyph | Kind::NonCluster
        )
}

/// Gives each cluster its form's mask of `masks`, which are in the order
/// of [`TOPOGRAPHICAL_FEATURES`], by its place among the clusters next to
/// each other that take one ([`takes_form`]): the first `init`, the last
/// `fina`, those between `medi`, and one alone `isol`. A ZWNJ in a
/// cluster ends the word after it. The text between two clusters that
/// join is no place to break. O(n).
fn topographical_forms(masks: &[u32; 4], buffer: &mut Buffer) {
    let every = masks.iter().fold(0, |every, mask| every | mask);
    if every == 0 {
        return;
    }
    let [isol, init, medi, fina] = *masks;
    let give = |infos: &mut [GlyphInfo], mask: u32| {
        for info in infos {
            info.mask = info.mask & !every | mask;
        }
    };
    // The start of the cluster before, when it joins this one, and
    // whether it joins one before it.
    let mut previous: Option<(usize, bool)> = None;
    let mut start = 0;
    for end in syllable::ends(buffer) {
        let mut joined = None;
        if takes_form(&buffer.info[start..end]) {
            if let Some((from, joins)) = previous {
                buffer.unsafe_to_break(from, end);
                give(
                    &mut buffer.info[from..start],
                    if joins { medi } else { init },
                );
            }
            let form = if previous.is_some() { fina } else { isol };
            give(&mut buffer.info[start..end], form);
            let ends_word = |info: &GlyphInfo| category(info) == Category::ZWNJ;
            if !buffer.info[start..end].iter().any(ends_word) {
                joined = Some((start, previous.is_some()));
            }
        }
        previous = joined;
        start = end;
    }
}

/// Forgets which glyphs were substituted, so the glyphs the next feature
/// forms show: before `rphf`, and with [`record_rphf`] before `pref`.
/// O(n).
pub fn clear_substituted(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        info.glyph_props &= !gprops::SUBSTITUTED;
    }
}

/// Gives the first glyph of each cluster that the feature just applied
/// substituted, of those from its start that `takes` it, the class
/// `category`. O(n).
fn record(buffer: &mut Buffer, category: Category, takes: impl Fn(&GlyphInfo) -> bool) {
    let mut start = 0;
    for end in syllable::ends(buffer) {
        if let Some(info) = buffer.info[start..end]
            .iter_mut()
            .take_while(|info| takes(info))
            .find(|info| info.substituted())
        {
            info.shaper = category as u8;
        }
        start = end;
    }
}

/// Records the glyphs `rphf` formed, which reorder as a repha does, and
/// clears the substitution flags for `pref`. O(n).
pub fn record_rphf(plan: &UniversalPlan, buffer: &mut Buffer) {
    record(buffer, Category::R, |info| info.mask & plan.rphf != 0);
    clear_substituted(buffer);
}

/// Records the glyphs `pref` formed, which reorder as pre-base vowels do.
/// O(n).
pub fn record_pref(buffer: &mut Buffer) {
    record(buffer, Category::VPre, |_| true);
}

/// Whether `info` is a halant that formed no ligature, which reordering
/// does not cross.
fn is_explicit_halant(info: &GlyphInfo) -> bool {
    use Category::*;
    matches!(category(info), H | HVM | IS) && !info.ligated()
}

/// Whether `info` comes after the full base: a medial, vowel, vowel
/// modifier, final, or final modifier.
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
            | FMAbv
            | FMBlw
            | FMPst
    )
}

/// Reorders cluster `start..end` after the basic features, as the
/// specification's "Glyph reordering" does, merging the clusters of the
/// glyphs each move crosses: a repha, or the glyph `rphf` formed, at the
/// start moves after the full base, before the first glyph that comes
/// after the base or is an explicit halant, else to the end; then each
/// pre-base vowel, glyph `pref` formed, and pre-base vowel modifier moves
/// to the start, or after the last explicit halant before it, so before
/// those moved before it. Of a pre-base glyph that a multiple
/// substitution split only the first piece moves, as the specification
/// says ("Split vowel handling"). O((end − start)²).
fn reorder_cluster(buffer: &mut Buffer, start: usize, end: usize) {
    if category(&buffer.info[start]) == Category::R {
        let to = (start + 1..end)
            .find(|&i| is_post_base(&buffer.info[i]) || is_explicit_halant(&buffer.info[i]))
            .unwrap_or(end)
            - 1;
        buffer.merge_clusters(start, to + 1);
        buffer.info[start..=to].rotate_left(1);
    }
    let mut target = start;
    for i in start..end {
        let info = &buffer.info[i];
        if is_explicit_halant(info) {
            target = i + 1;
        } else if matches!(category(info), Category::VPre | Category::VMPre)
            && info.lig_comp() == 0
            && target < i
        {
            buffer.merge_clusters(target, i + 1);
            buffer.info[target..=i].rotate_right(1);
        }
    }
}

/// Reorders every cluster but numbers, hieroglyphs, and characters
/// outside any (`reorder_cluster`), after the basic features. O(n ×
/// [`MAX_LENGTH`](syllable::MAX_LENGTH)).
pub fn reorder(buffer: &mut Buffer) {
    let mut start = 0;
    for end in syllable::ends(buffer) {
        if matches!(
            kind(&buffer.info[start]),
            Kind::ViramaTerminated
                | Kind::SakotTerminated
                | Kind::Standard
                | Kind::Symbol
                | Kind::Broken
        ) {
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
        // A halant that formed no ligature stops it.
        assert_eq!(reordered(cluster(&[R, B, H, B])).0, [1, 0, 2, 3]);
        let mut joined = cluster(&[R, B, H, B]);
        joined.info[2].glyph_props |= gprops::LIGATED;
        assert_eq!(reordered(joined).0, [1, 2, 3, 0]);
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
        // The vowel, then the vowel modifier before it.
        assert_eq!(reordered(cluster(&[B, MBlw, VPre, VMPre])).0, [3, 2, 0, 1]);
        // A medial before the base moves only when `pref` formed it,
        // which makes it a vowel.
        assert_eq!(reordered(cluster(&[B, MPre])).0, [0, 1]);
    }

    #[test]
    fn later_pieces_of_a_split_pre_base_vowel_stay() {
        let mut split = cluster(&[B, VPre, VPre]);
        split.info[2].set_lig_props_for_mark(0, 1);
        assert_eq!(reordered(split).0, [1, 0, 2]);
        // Two pre-base vowels of their own both move, the later before
        // the earlier.
        assert_eq!(reordered(cluster(&[B, VPre, VPre])).0, [2, 1, 0]);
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
        forms: [1 << 9, 1 << 10, 1 << 11, 1 << 12],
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
        // Balinese KA + suku, a lone ulu, KA + ZWJ, and ulu after them:
        // the broken cluster takes a circle at its start.
        let mut buffer = classified(&[0x1B13, 0x1B38, 0x1B36, 0x1B13, 0x200D, 0x1B36]);
        setup_syllables(&PLAN, &t, Some(99), &mut buffer);
        assert_eq!(
            codepoints(&buffer),
            [0x1B13, 0x1B38, 0x25CC, 0x1B36, 0x1B13, 0x200D, 0x1B36]
        );
        assert_eq!(buffer.info[2].glyph, 99);
        assert_eq!(category(&buffer.info[2]), B);
        // `rphf` on the first three glyphs of each cluster, or on a repha.
        let rphf = |codepoints: &[u32]| {
            let mut buffer = classified(codepoints);
            setup_syllables(&PLAN, &t, Some(99), &mut buffer);
            let masks = buffer.info.iter().map(|info| info.mask & PLAN.rphf != 0);
            masks.collect::<Vec<bool>>()
        };
        assert_eq!(
            rphf(&[0x1B13, 0x1B44, 0x1B13, 0x1B38]),
            [true, true, true, false]
        );
        assert_eq!(rphf(&[0x0D4E, 0x0D15, 0x0D3E]), [true, false, false]);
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
    fn clusters_take_the_forms_of_their_places() {
        let forms = |codepoints: &[u32]| {
            let mut buffer = classified(codepoints);
            let (first, clusters) = syllables(&buffer.info);
            syllable::setup(&mut buffer, first, &clusters);
            topographical_forms(&PLAN.forms, &mut buffer);
            let masks = buffer.info.iter().map(|info| {
                let form = PLAN.forms.iter().position(|mask| info.mask & mask != 0);
                form.map(|form| str::from_utf8(TOPOGRAPHICAL_FEATURES[form]).unwrap())
            });
            masks.collect::<Vec<Option<&str>>>()
        };
        let [isol, init, medi, fina] = ["isol", "init", "medi", "fina"].map(Some);
        assert_eq!(forms(&[0x1B13, 0x1B38]), [isol, isol]);
        assert_eq!(
            forms(&[0x1B13, 0x1B38, 0x1B13, 0x1B13, 0x1B36]),
            [init, init, medi, fina, fina]
        );
        // Punctuation, a space, and a generic base stand between words; a
        // ZWNJ ends the one it stands in.
        assert_eq!(
            forms(&[0x1B13, 0x1B13, 0x1B5E, 0x1B13, 0x0020, 0x00A0, 0x1B13]),
            [init, fina, None, isol, None, None, isol]
        );
        assert_eq!(forms(&[0x1B13, 0x200C, 0x1B13]), [isol, isol, isol]);
    }

    #[test]
    fn the_glyphs_rphf_and_pref_form_take_the_classes_they_reorder_as() {
        let mut buffer = cluster(&[B, B, MBlw]);
        for info in &mut buffer.info {
            info.syllable = 0x12;
            info.mask = PLAN.rphf;
        }
        // `ccmp` substituted the base.
        buffer.info[1].glyph_props |= gprops::SUBSTITUTED;
        clear_substituted(&mut buffer);
        // `rphf` formed the reph.
        buffer.info[0].glyph_props |= gprops::SUBSTITUTED;
        record_rphf(&PLAN, &mut buffer);
        // `pref` formed the medial.
        buffer.info[2].glyph_props |= gprops::SUBSTITUTED;
        record_pref(&mut buffer);
        let categories: Vec<Category> = buffer.info.iter().map(category).collect();
        assert_eq!(categories, [R, B, VPre]);
    }

    #[test]
    fn split_vowels_stay_split() {
        let buffer = text(&[0x0DD9, 0x1B05]);
        assert_eq!(compose(&buffer.info[0], 0x0DCF), None);
        assert_eq!(compose(&buffer.info[1], 0x1B35), Some(0x1B06));
    }
}

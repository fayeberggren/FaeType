//! Shaping (`docs/design.md`, Shaping): [`shape`] turns a run of
//! text in one face, script, language, and direction into positioned
//! glyphs, through HarfBuzz's pipeline: Unicode properties and clusters,
//! the script shaper's preprocessing, normalization and glyph mapping,
//! `GSUB` (or `morx` for a face without it), default advances, `GPOS` (or
//! `kern` and the fallbacks), and the hiding of default-ignorables.
//! Capability level 1 has the default and Hangul shapers, level 2 the
//! Arabic and Hebrew shapers, and level 3 the Indic, Khmer, Myanmar, and
//! Thai shapers and the Universal Shaping Engine.

pub mod aat;
pub mod accel;
pub mod apply;
pub mod arabic;
pub mod buffer;
pub mod cache;
pub mod fallback;
pub mod gpos;
mod grammar;
pub mod gsub;
pub mod hangul;
pub mod hebrew;
pub mod indic;
pub mod joining;
pub mod khmer;
pub mod myanmar;
pub mod normalize;
pub mod plan;
pub mod sanitize;
pub mod syllable;
pub mod tag;
#[cfg(test)]
mod tests;
pub mod thai;
pub mod unicode;
pub mod universal;
pub mod vowel;

use std::ops::Range;

use crate::face::{FaceInstance, Scratch};
use crate::tables::kern::Kern;
use crate::tables::layout::{Gdef, Table};
use crate::tables::morx::Morx;
use crate::tables::var::Store;
use crate::unicode::props::{self, GeneralCategory, Script};

use accel::{GPOS, GSUB};
use apply::{Context, State, Tables};
pub use buffer::Direction;
use buffer::{Buffer, GlyphInfo, RangeMask, UNSAFE_TO_BREAK, gprops, scratch, uflag};
use fallback::ShapeFont;
pub use plan::Feature;
use plan::{Pause, Plan, PlanKey, Shaper, ZeroMarks};

/// The characters of context shaping sees on each side of a run, as
/// HarfBuzz's `CONTEXT_LENGTH`.
pub const CONTEXT: usize = 5;

/// A run to shape: `text[range]` in one script, language, and direction,
/// with up to [`CONTEXT`] characters of `text` on each side as context;
/// `size` in pixels per em selects device table deltas, 0 for none.
#[derive(Clone, Debug)]
pub struct Run<'a> {
    pub text: &'a str,
    pub range: Range<usize>,
    pub script: Script,
    /// A BCP 47 language tag, or empty.
    pub language: &'a str,
    pub direction: Direction,
    pub size: u16,
}

/// A shaped glyph: its ID, the byte offset from the run's start of its
/// cluster's first character, and its advance and offset in font units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapedGlyph {
    pub glyph: u16,
    pub cluster: u32,
    pub x_advance: i32,
    pub y_advance: i32,
    pub x_offset: i32,
    pub y_offset: i32,
    /// A break at this glyph's cluster would shape differently.
    pub unsafe_to_break: bool,
}

/// A shaped run, in visual order: left to right for either direction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShapedRun {
    pub glyphs: Vec<ShapedGlyph>,
    pub units_per_em: u16,
}

/// The native direction of `script`: right to left for the scripts
/// HarfBuzz lists, `None` for those written either way. O(1).
pub fn native_direction(script: Script) -> Option<Direction> {
    use Script::*;
    match script {
        Arabic
        | Hebrew
        | Syriac
        | Thaana
        | Cypriot
        | Kharoshthi
        | Phoenician
        | Nko
        | Lydian
        | Avestan
        | ImperialAramaic
        | InscriptionalPahlavi
        | InscriptionalParthian
        | OldSouthArabian
        | OldTurkic
        | Samaritan
        | Mandaic
        | MeroiticCursive
        | MeroiticHieroglyphs
        | Manichaean
        | MendeKikakui
        | Nabataean
        | OldNorthArabian
        | Palmyrene
        | PsalterPahlavi
        | Hatran
        | Adlam
        | HanifiRohingya
        | OldSogdian
        | Sogdian
        | Elymaic
        | Chorasmian
        | Yezidi
        | OldUyghur
        | Garay
        | Sidetic => Some(Direction::RightToLeft),
        OldHungarian | OldItalic | Runic | Tifinagh => None,
        _ => Some(Direction::LeftToRight),
    }
}

/// Shapes `run` in `instance` with `features`, which add to and override
/// the shaper's own. O(characters × applied lookups), within the run's
/// glyph and operation limits, past which no further lookup applies and
/// each glyph stays as the lookups so far left it; and once an instance O(r
/// × c) for r records of feature variations of c conditions.
pub fn shape(instance: &FaceInstance, run: &Run, features: &[Feature]) -> ShapedRun {
    let face = instance.face();
    if run.range.is_empty() {
        return ShapedRun {
            glyphs: Vec::new(),
            units_per_em: face.units_per_em(),
        };
    }
    let layout = face.layout();
    let data = face.font().data();
    let table = |which: usize| {
        layout.tables[which]
            .as_ref()
            .and_then(|t| Table::parse(&data[t.range.clone()]).ok())
    };
    let tables = [table(GSUB), table(GPOS)];
    let gdef = layout
        .gdef
        .clone()
        .and_then(|range| Gdef::parse(&data[range]).ok())
        .unwrap_or_default();
    let kern = layout
        .kern
        .clone()
        .and_then(|range| Kern::parse(&data[range]).ok());
    let variations = instance.feature_variations(|| {
        [GSUB, GPOS].map(|i| {
            tables[i]
                .as_ref()
                .and_then(|t| t.feature_variations())
                .and_then(|fv| fv.find(instance.coords()))
        })
    });
    let key = PlanKey {
        script: run.script,
        language: tag::canonical(run.language),
        direction: run.direction,
        features: features.to_vec(),
        variations,
    };
    let morx = (layout.morx.as_ref())
        .and_then(|prepared| Some((prepared, Morx::parse(&data[prepared.range.clone()]).ok()?)));
    let plan = layout.plan(&key, || {
        let cross_kern = kern.as_ref().is_some_and(Kern::has_cross_stream);
        let mut plan = plan::build(
            key.clone(),
            layout,
            tables,
            gdef.has_glyph_classes(),
            kern.is_some(),
            cross_kern,
        );
        if let (true, Some((_, morx))) = (plan.apply_morx, &morx) {
            let ltag = face.font().table(crate::tables::Tag::new(b"ltag"));
            plan.morx_flags = aat::chain_flags(morx, ltag, &key.language);
        }
        plan
    });

    let text = &run.text[run.range.clone()];
    let mut buffer = Buffer::new(text.chars().count(), run.direction);
    buffer.info = text
        .char_indices()
        .map(|(at, c)| GlyphInfo::new(c as u32, at as u32))
        .collect();
    let mut font = ShapeFont {
        instance,
        advances: instance.advances(),
        direction: run.direction,
        scratch: Scratch::default(),
        upem: i32::from(face.units_per_em()),
    };
    let store = gdef.store.and_then(|store| Store::new(store).ok());
    let scalars = instance.layout_scalars();
    let tables_of = |which: usize| -> Option<Tables> {
        let prepared = layout.tables[which].as_ref()?;
        Some(Tables {
            which,
            data: &data[prepared.range.clone()],
            lookups: &prepared.lookups,
            gdef,
            found: &layout.found,
            store,
            scalars,
            ppem: run.size,
            upem: face.units_per_em(),
        })
    };

    set_unicode_props(&mut buffer, plan.global_mask);
    insert_dotted_circle(&mut buffer, face, run.range.start == 0);
    form_clusters(&mut buffer);
    ensure_native_direction(&mut buffer, run.script);
    if plan.shaper == Shaper::Hangul {
        hangul::preprocess(instance, &mut font.scratch, &mut buffer);
    }
    if matches!(plan.shaper, Shaper::Indic | Shaper::Universal) {
        vowel::insert_dotted_circles(&mut buffer, run.script);
    }
    if plan.shaper == Shaper::Thai {
        thai::preprocess(&mut buffer);
    }

    // Substitute.
    rotate_chars(&mut buffer, &plan, face, run.direction);
    normalize::normalize(face, &mut buffer, &plan);
    setup_masks(&mut buffer, &plan, features, run);
    if plan.fallback_mark_positioning {
        fallback::recategorize_marks(&mut buffer);
    }
    let mut digest = accel::Digest::default();
    for info in &mut buffer.info {
        digest.add(info.glyph);
        info.glyph_props = if gdef.has_glyph_classes() {
            apply::glyph_props(&gdef, &layout.found, info.glyph)
        } else {
            0
        };
        info.lig_props = 0;
    }
    if plan.fallback_glyph_classes {
        synthesize_glyph_classes(&mut buffer);
    }
    match (&morx, plan.apply_morx) {
        (Some((prepared, morx)), true) => {
            aat::substitute(
                morx,
                &plan.morx_flags,
                &prepared.completers,
                gdef,
                &layout.found,
                face.glyph_count,
                &mut buffer,
            );
            if plan.apply_gpos {
                remove_deleted_glyphs(&mut buffer);
                // GPOS sees the glyphs `morx` made.
                digest = accel::Digest::default();
                for info in &buffer.info {
                    digest.add(info.glyph);
                }
            }
        }
        _ => {
            // Without `GSUB` the shaper's pauses still run, between no
            // lookups.
            let t = tables_of(GSUB).unwrap_or(Tables {
                which: GSUB,
                data: &[],
                lookups: &[],
                gdef,
                found: &layout.found,
                store,
                scalars,
                ppem: run.size,
                upem: face.units_per_em(),
            });
            let indic = plan
                .indic
                .as_ref()
                .map(|indic| (indic, indic::RunGlyphs::new(face, indic)));
            let circle = || normalize::nominal(face, 0x25CC).filter(|&g| g != 0);
            let mut pause = |pause: Pause, t: &Tables, buffer: &mut Buffer| match (pause, indic) {
                (Pause::RecordStch, _) => arabic::record_stch(buffer),
                (Pause::IndicSyllables, Some(_)) => indic::setup_syllables(buffer),
                (Pause::IndicInitial, Some((indic, glyphs))) => {
                    indic::initial_reordering(indic, &glyphs, t, buffer)
                }
                (Pause::IndicFinal, Some((indic, glyphs))) => {
                    let before = run.text[..run.range.start].chars().next_back();
                    let before =
                        before.map_or(GeneralCategory::Zs, |c| props::get(c).general_category);
                    indic::final_reordering(indic, &glyphs, buffer, before)
                }
                (Pause::IndicSyllables | Pause::IndicInitial | Pause::IndicFinal, None) => {}
                (Pause::KhmerSyllables, _) => khmer::setup_syllables(buffer),
                (Pause::KhmerReorder, _) => khmer::reorder(&plan, t, buffer, circle()),
                (Pause::MyanmarSyllables, _) => myanmar::setup_syllables(buffer),
                (Pause::MyanmarReorder, _) => myanmar::reorder(t, buffer, circle()),
                (Pause::UniversalSyllables, _) => {
                    if let Some(universal) = &plan.universal {
                        universal::setup_syllables(universal, t, circle(), buffer);
                    }
                }
                (Pause::UniversalClearSubstituted, _) => universal::clear_substituted(buffer),
                (Pause::UniversalRecordRphf, _) => {
                    if let Some(universal) = &plan.universal {
                        universal::record_rphf(universal, buffer);
                    }
                }
                (Pause::UniversalRecordPref, _) => universal::record_pref(buffer),
                (Pause::UniversalReorder, _) => universal::reorder(buffer),
            };
            digest = apply_lookups(t, &plan, &mut buffer, digest, &mut pause);
        }
    }

    // Position.
    buffer.clear_positions();
    let count = buffer.len();
    for i in 0..count {
        let glyph = buffer.info[i].glyph;
        buffer.pos[i].x_advance = font.advance(glyph);
    }
    if buffer.scratch & scratch::HAS_SPACE_FALLBACK != 0 {
        fallback::spaces(&mut font, &mut buffer);
    }
    let adjust_offsets =
        plan.adjust_mark_positioning_when_zeroing && !buffer.direction.is_backward();
    gpos::position_start(&mut buffer);
    if plan.zero_marks && plan.shaper.zero_marks() == ZeroMarks::ByGdefEarly {
        zero_mark_widths(&mut buffer, adjust_offsets);
    }
    if plan.apply_gpos {
        if let Some(t) = tables_of(GPOS) {
            apply_lookups(t, &plan, &mut buffer, digest, &mut |_, _, _| {});
        }
    }
    if plan.apply_kern {
        if let Some(kern) = &kern {
            let t = Tables {
                which: GPOS,
                data: &[],
                lookups: &[],
                gdef,
                found: &layout.found,
                store,
                scalars,
                ppem: run.size,
                upem: face.units_per_em(),
            };
            fallback::kern(&t, kern, &mut buffer, plan.kern_mask, plan.apply_gpos);
        }
    }
    if plan.zero_marks && plan.shaper.zero_marks() == ZeroMarks::ByGdefLate {
        zero_mark_widths(&mut buffer, adjust_offsets);
    }
    zero_width_default_ignorables(&mut buffer);
    gpos::position_finish_offsets(&mut buffer);
    if plan.fallback_mark_positioning {
        fallback::mark_position(&mut font, &mut buffer, adjust_offsets);
    }
    if plan.shaper == Shaper::Arabic {
        arabic::stretch(&mut font, &mut buffer);
    }
    if buffer.direction.is_backward() {
        buffer.reverse();
    }

    if plan.apply_morx && !plan.apply_gpos {
        remove_deleted_glyphs(&mut buffer);
    }
    hide_default_ignorables(&mut buffer, face);
    propagate_flags(&mut buffer);

    ShapedRun {
        glyphs: buffer
            .info
            .iter()
            .zip(&buffer.pos)
            .map(|(info, pos)| ShapedGlyph {
                glyph: info.glyph,
                cluster: info.cluster,
                x_advance: pos.x_advance,
                y_advance: pos.y_advance,
                x_offset: pos.x_offset,
                y_offset: pos.y_offset,
                unsafe_to_break: info.mask & UNSAFE_TO_BREAK != 0,
            })
            .collect(),
        units_per_em: face.units_per_em(),
    }
}

/// Sets each character's Unicode properties and the global mask, and
/// marks grapheme continuations: marks, emoji modifiers, the second of a
/// regional indicator pair, ZWJ and the pictograph after it, and the
/// halfwidth voicing marks and tags. O(n).
fn set_unicode_props(buffer: &mut Buffer, global_mask: u32) {
    let count = buffer.len();
    let mut i = 0;
    while i < count {
        let mut flags = buffer.scratch;
        let info = &mut buffer.info[i];
        info.mask = global_mask;
        unicode::set_props(info, &mut flags);
        let u = info.codepoint;
        if u >= 0x80
            && !matches!(
                info.category,
                GeneralCategory::Ll
                    | GeneralCategory::Lu
                    | GeneralCategory::Lt
                    | GeneralCategory::Lo
                    | GeneralCategory::Zs
            )
        {
            if info.category == GeneralCategory::Sk && (0x1F3FB..=0x1F3FF).contains(&u) {
                info.uflags |= uflag::CONTINUATION;
                flags |= scratch::HAS_CONTINUATIONS;
            } else if i > 0 && unicode::is_regional_indicator(u) {
                let before = buffer.info[i - 1];
                if unicode::is_regional_indicator(before.codepoint) && !before.is_continuation() {
                    buffer.info[i].uflags |= uflag::CONTINUATION;
                    flags |= scratch::HAS_CONTINUATIONS;
                }
            } else if buffer.info[i].is_zwj() {
                buffer.info[i].uflags |= uflag::CONTINUATION;
                flags |= scratch::HAS_CONTINUATIONS;
                if i + 1 < count && unicode::is_extended_pictographic(buffer.info[i + 1].codepoint)
                {
                    i += 1;
                    let next = &mut buffer.info[i];
                    next.mask = global_mask;
                    unicode::set_props(next, &mut flags);
                    next.uflags |= uflag::CONTINUATION;
                }
            } else if (0xFF9E..=0xFF9F).contains(&u) || (0xE0020..=0xE007F).contains(&u) {
                buffer.info[i].uflags |= uflag::CONTINUATION;
                flags |= scratch::HAS_CONTINUATIONS;
            } else if u == 0x2044 {
                flags |= scratch::HAS_FRACTION_SLASH;
            }
        }
        buffer.scratch = flags;
        i += 1;
    }
}

/// Puts a dotted circle before a mark that starts the text, when the
/// face has one. O(n).
fn insert_dotted_circle(buffer: &mut Buffer, face: &crate::face::Face, beginning: bool) {
    if !beginning || buffer.is_empty() || !buffer.info[0].is_mark_category() {
        return;
    }
    if normalize::nominal(face, 0x25CC).is_none() {
        return;
    }
    let mut circle = GlyphInfo::new(0x25CC, buffer.info[0].cluster);
    unicode::set_props(&mut circle, &mut buffer.scratch);
    circle.mask = buffer.info[0].mask;
    buffer.clear_output();
    buffer.output_info(circle);
    buffer.sync();
}

/// Merges each grapheme into one cluster. O(n).
fn form_clusters(buffer: &mut Buffer) {
    if buffer.scratch & scratch::HAS_CONTINUATIONS == 0 {
        return;
    }
    let mut start = 0;
    while start < buffer.len() {
        let end = buffer.group_end(start, |_, b| b.is_continuation());
        buffer.merge_clusters(start, end);
        start = end;
    }
}

/// Reverses a run written against its script's native direction, by
/// graphemes, so it shapes natively; digits and regional indicators
/// without letters in a right-to-left script shape left to right.
/// O(n).
fn ensure_native_direction(buffer: &mut Buffer, script: Script) {
    let direction = buffer.direction;
    let mut native = native_direction(script);
    if native == Some(Direction::RightToLeft) && direction == Direction::LeftToRight {
        let mut found_number = false;
        let mut found_letter = false;
        let mut found_ri = false;
        for info in &buffer.info {
            match info.category {
                GeneralCategory::Ll
                | GeneralCategory::Lu
                | GeneralCategory::Lt
                | GeneralCategory::Lm
                | GeneralCategory::Lo => {
                    found_letter = true;
                    break;
                }
                GeneralCategory::Nd => found_number = true,
                _ if unicode::is_regional_indicator(info.codepoint) => found_ri = true,
                _ => {}
            }
        }
        if (found_number || found_ri) && !found_letter {
            native = Some(Direction::LeftToRight);
        }
    }
    if native.is_some_and(|native| native != direction) {
        buffer.reverse_groups(|_, b| b.is_continuation());
        buffer.direction = direction.reverse();
    }
}

/// Mirrors characters in right-to-left text: to their mirror when the
/// face has it, else under `rtlm`. O(n).
fn rotate_chars(buffer: &mut Buffer, plan: &Plan, face: &crate::face::Face, target: Direction) {
    if !target.is_backward() {
        return;
    }
    for info in &mut buffer.info {
        let mirror = char::from_u32(info.codepoint).and_then(props::mirror);
        match mirror {
            Some(m) if normalize::nominal(face, m as u32).is_some() => info.codepoint = m as u32,
            _ => info.mask |= plan.rtlm_mask,
        }
    }
}

/// Sets the masks of fractions around U+2044, of the shaper, and of the
/// user's ranged features. O(n + f log f) for f features.
fn setup_masks(buffer: &mut Buffer, plan: &Plan, features: &[Feature], run: &Run) {
    if buffer.scratch & scratch::HAS_FRACTION_SLASH != 0 && plan.has_frac {
        let (pre, post) = if buffer.direction.is_backward() {
            (
                plan.frac_mask | plan.dnom_mask,
                plan.numr_mask | plan.frac_mask,
            )
        } else {
            (
                plan.numr_mask | plan.frac_mask,
                plan.frac_mask | plan.dnom_mask,
            )
        };
        let count = buffer.len();
        let mut i = 0;
        while i < count {
            if buffer.info[i].codepoint == 0x2044 {
                let (mut start, mut end) = (i, i + 1);
                while start > 0 && buffer.info[start - 1].category == GeneralCategory::Nd {
                    start -= 1;
                }
                while end < count && buffer.info[end].category == GeneralCategory::Nd {
                    end += 1;
                }
                if start == i || end == i + 1 {
                    i += 1;
                    continue;
                }
                buffer.unsafe_to_break(start, end);
                for info in &mut buffer.info[start..i] {
                    info.mask |= pre;
                }
                buffer.info[i].mask |= plan.frac_mask;
                for info in &mut buffer.info[i + 1..end] {
                    info.mask |= post;
                }
                i = end;
            } else {
                i += 1;
            }
        }
    }
    let before = || joining::context_class(run.text[..run.range.start].chars().rev().take(CONTEXT));
    let after = || joining::context_class(run.text[run.range.end..].chars().take(CONTEXT));
    match plan.shaper {
        Shaper::Hangul => hangul::setup_masks(plan, buffer),
        Shaper::Indic => indic::setup_masks(buffer),
        Shaper::Khmer => khmer::setup_masks(buffer),
        Shaper::Myanmar => myanmar::setup_masks(buffer),
        Shaper::Arabic => arabic::setup_masks(plan, buffer, before(), after()),
        Shaper::Universal => universal::setup_masks(plan, buffer, before(), after()),
        _ => {}
    }
    let ranges: Vec<RangeMask> = (features.iter())
        .filter(|feature| !feature.is_global())
        .map(|feature| {
            let (mask, shift) = plan.range_mask(feature.tag);
            RangeMask {
                value: feature.value << shift,
                mask,
                start: feature.start,
                end: feature.end,
            }
        })
        .filter(|range| range.mask != 0)
        .collect();
    buffer.set_masks(&ranges);
}

/// Classes from general categories, for a face without `GDEF` classes:
/// nonspacing marks are marks, except default-ignorables. O(n).
fn synthesize_glyph_classes(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        info.glyph_props = if info.category != GeneralCategory::Mn || info.is_default_ignorable() {
            gprops::BASE_GLYPH
        } else {
            gprops::MARK
        };
    }
}

/// Applies the plan's lookups of `t`'s table, stage by stage, running
/// the plan's pauses through `pause` after their `GSUB` stages, and
/// returns the run's digest. O(lookups × n × the lookups' work, plus the
/// pauses' work).
fn apply_lookups(
    t: Tables,
    plan: &Plan,
    buffer: &mut Buffer,
    digest: accel::Digest,
    pause: &mut dyn FnMut(Pause, &Tables, &mut Buffer),
) -> accel::Digest {
    let which = t.which;
    let masks = buffer.info.iter().fold(0, |masks, info| masks | info.mask);
    let mut context = Context {
        t,
        s: State {
            digest,
            masks,
            ..State::default()
        },
        buffer,
    };
    let lookups = &plan.lookups[which];
    let mut start = 0;
    for (stage, &end) in plan.stages[which].iter().enumerate() {
        for lookup in &lookups[start..end] {
            if !context.buffer.successful {
                break;
            }
            let Some(info) = context.t.lookups.get(usize::from(lookup.index)) else {
                continue;
            };
            if !info.digest.may_intersect(&context.s.digest) {
                continue;
            }
            context.s.lookup_mask = lookup.mask;
            context.s.auto_zwj = lookup.auto_zwj;
            context.s.auto_zwnj = lookup.auto_zwnj;
            context.s.random = lookup.random;
            context.s.per_syllable = lookup.per_syllable;
            context.s.last_base = None;
            context.s.last_base_until = 0;
            apply::apply_string(&mut context, lookup.index);
        }
        start = end;
        if !context.buffer.successful {
            break;
        }
        if which != GSUB {
            continue;
        }
        let mut paused = false;
        for &(_, kind) in plan.pauses.iter().filter(|&&(after, _)| after == stage) {
            pause(kind, &context.t, context.buffer);
            paused = true;
        }
        if paused {
            // A pause may add glyphs, such as dotted circles, and set
            // masks.
            for info in &context.buffer.info {
                context.s.digest.add(info.glyph);
                context.s.masks |= info.mask;
            }
        }
    }
    context.s.digest
}

/// Removes the glyphs `morx` deleted, with their positions. O(n).
fn remove_deleted_glyphs(buffer: &mut Buffer) {
    if buffer.info.iter().any(aat::is_deleted) {
        buffer.delete_glyphs_inplace(aat::is_deleted);
    }
}

/// Zeroes the advances of `GDEF` marks, moving each back over its
/// former advance when `adjust_offsets`, so it hangs over the glyph
/// before it. O(n).
fn zero_mark_widths(buffer: &mut Buffer, adjust_offsets: bool) {
    for i in 0..buffer.len() {
        if buffer.info[i].is_mark() {
            let pos = &mut buffer.pos[i];
            if adjust_offsets {
                pos.x_offset = pos.x_offset.saturating_sub(pos.x_advance);
                pos.y_offset = pos.y_offset.saturating_sub(pos.y_advance);
            }
            pos.x_advance = 0;
            pos.y_advance = 0;
        }
    }
}

/// Zeroes the advances of default-ignorables. O(n).
fn zero_width_default_ignorables(buffer: &mut Buffer) {
    if buffer.scratch & scratch::HAS_DEFAULT_IGNORABLES == 0 {
        return;
    }
    for i in 0..buffer.len() {
        if buffer.info[i].is_default_ignorable() {
            let pos = &mut buffer.pos[i];
            pos.x_advance = 0;
            pos.y_advance = 0;
            pos.x_offset = 0;
        }
    }
}

/// Draws default-ignorables with the space glyph, or removes them from
/// a face without one. O(n).
fn hide_default_ignorables(buffer: &mut Buffer, face: &crate::face::Face) {
    if buffer.scratch & scratch::HAS_DEFAULT_IGNORABLES == 0 {
        return;
    }
    match normalize::nominal(face, 0x20) {
        Some(space) => {
            for info in &mut buffer.info {
                if info.is_default_ignorable() {
                    info.glyph = space;
                }
            }
        }
        None => buffer.delete_glyphs_inplace(GlyphInfo::is_default_ignorable),
    }
}

/// Gives every glyph of a cluster the cluster's glyph flags, without
/// `UNSAFE_TO_CONCAT`, which shaping does not report. O(n).
fn propagate_flags(buffer: &mut Buffer) {
    let mut start = 0;
    while start < buffer.len() {
        let end = buffer.group_end(start, |a, b| a.cluster == b.cluster);
        let mask = buffer.info[start..end]
            .iter()
            .fold(0, |mask, info| mask | info.mask)
            & UNSAFE_TO_BREAK;
        for info in &mut buffer.info[start..end] {
            info.mask = mask;
        }
        start = end;
    }
}

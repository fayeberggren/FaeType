//! Reordering of one syllable (`docs/design.md`, Shaping), as Microsoft's
//! specifications describe it ("Reorder characters") with the
//! refinements the conformance data needs: [`initial`] finds the base
//! consonant, sorts the syllable by position, and enables the basic
//! features where they apply; after them [`finish`] finds the base again
//! among the forms the font made and moves pre-base matras, reph, and
//! pre-base-reordering consonants to their final places.
//!
//! A glyph a ligature formed is no consonant, halant, or joiner any more,
//! whatever its first character was: the tests of those kinds read
//! unformed glyphs only.

use crate::unicode::props::{GeneralCategory, Script};

use super::super::apply::Tables;
use super::super::buffer::{Buffer, GlyphInfo, gprops};
use super::category::{Category, Position};
use super::{BlwfMode, IndicPlan, RephMode, RunGlyphs, category, position, set_position};

use Category::*;
use Position::*;

/// Whether `info` is an unformed glyph of a category of `of`.
fn is(info: &GlyphInfo, of: &[Category]) -> bool {
    !info.ligated() && of.contains(&category(info))
}

fn is_consonant(info: &GlyphInfo) -> bool {
    !info.ligated() && category(info).is_consonant()
}

fn is_halant(info: &GlyphInfo) -> bool {
    is(info, &[H])
}

fn is_joiner(info: &GlyphInfo) -> bool {
    !info.ligated() && category(info).is_joiner()
}

/// A ligature that did not come from a multiple substitution: a form the
/// font made.
fn formed(info: &GlyphInfo) -> bool {
    info.ligated() && !info.multiplied()
}

/// Finds the base of syllable `start..end`: the last consonant without
/// a below-base or post-base form (a post-base form only after a
/// below-base one), searched back to the first consonant after a reph,
/// a halant + ZWJ stopping the search for its explicit half form. A
/// syllable starting with Ra + halant (Ra + halant + ZWJ in Telugu) the
/// font forms reph of, or with a repha character, has reph when another
/// consonant follows. Returns the base, or `end` for none, and whether
/// the syllable has reph. O(syllable + rphf lookups × rules).
fn find_base(
    plan: &IndicPlan,
    t: &Tables,
    buffer: &mut Buffer,
    start: usize,
    end: usize,
) -> (usize, bool) {
    let mut base = end;
    let mut has_reph = false;
    let mut limit = start;
    let mode = plan.config.reph_mode;
    let reph_sequence = start + 3 <= end
        && match mode {
            RephMode::Implicit => !is_joiner(&buffer.info[start + 2]),
            RephMode::Explicit => category(&buffer.info[start + 2]) == Zwj,
            RephMode::Logical => false,
        };
    if plan.masks.rphf != 0 && reph_sequence {
        let glyphs = [
            buffer.info[start].glyph,
            buffer.info[start + 1].glyph,
            buffer.info[start + 2].glyph,
        ];
        if plan.would_substitute(&plan.rphf, t, buffer, &glyphs[..2])
            || (mode == RephMode::Explicit && plan.would_substitute(&plan.rphf, t, buffer, &glyphs))
        {
            limit += 2;
            while limit < end && is_joiner(&buffer.info[limit]) {
                limit += 1;
            }
            base = start;
            has_reph = true;
        }
    } else if mode == RephMode::Logical && category(&buffer.info[start]) == Repha {
        limit += 1;
        while limit < end && is_joiner(&buffer.info[limit]) {
            limit += 1;
        }
        base = start;
        has_reph = true;
    }

    let mut i = end;
    let mut seen_below = false;
    loop {
        i -= 1;
        let info = &buffer.info[i];
        if is_consonant(info) {
            let at = position(info);
            if at != Below && (at != PostBase || seen_below) {
                base = i;
                break;
            }
            seen_below |= at == Below;
            base = i;
        } else if start < i && category(info) == Zwj && category(&buffer.info[i - 1]) == H {
            break;
        }
        if i <= limit {
            break;
        }
    }
    // Ra + halant with no other consonant is the base itself.
    if has_reph && base == start && limit - base <= 2 {
        has_reph = false;
    }
    (base, has_reph)
}

/// Gives the glyphs of syllable `start..end` before base `base` the
/// pre-base position, or their own when earlier, and the base its.
/// O(syllable).
fn mark_base(buffer: &mut Buffer, start: usize, end: usize, base: usize) {
    for info in &mut buffer.info[start..base] {
        set_position(info, position(info).min(PreBase));
    }
    if base < end {
        set_position(&mut buffer.info[base], Base);
    }
}

/// Gives the glyphs of syllable `start..end` with base `base` that have
/// no position of their own one to sort by: nuktas, halants, joiners,
/// and medials go with the glyph before them (a halant after a left
/// matra with the glyph before the matra), a syllable modifier before
/// Gurmukhi II with the II, and what lies between two post-base
/// consonants with the later one. O(syllable).
fn attach_marks(buffer: &mut Buffer, start: usize, end: usize, base: usize) {
    let mut last = Start;
    // The position of the last glyph so far that is not a left matra.
    let mut before_left = None;
    for i in start..end {
        let kind = category(&buffer.info[i]);
        if matches!(kind, Zwj | Zwnj | N | RegisterShifter | Cm | H) {
            let mut at = last;
            if kind == H && at == BeforeHalf {
                at = before_left.unwrap_or(BeforeHalf);
            }
            set_position(&mut buffer.info[i], at);
        } else if position(&buffer.info[i]) != Modifier {
            if kind == MPst && i > start && category(&buffer.info[i - 1]) == Sm {
                let at = position(&buffer.info[i]);
                set_position(&mut buffer.info[i - 1], at);
            }
            last = position(&buffer.info[i]);
        }
        let at = position(&buffer.info[i]);
        if at != BeforeHalf {
            before_left = Some(at);
        }
    }
    let mut last = base;
    for i in (base + 1).min(end)..end {
        if is_consonant(&buffer.info[i]) {
            let at = position(&buffer.info[i]);
            for info in &mut buffer.info[last + 1..i] {
                if position(info) < Modifier {
                    set_position(info, at);
                }
            }
            last = i;
        } else if category(&buffer.info[i]).is_matra() {
            last = i;
        }
    }
}

/// Sorts syllable `start..end` stably by position, puts runs of left
/// matras inside out (the last typed nearest the base), each with the
/// nuktas after it, and merges the clusters of glyphs the sort moved
/// across the base; returns the base after the sort, `end` for none.
/// Pre-base clusters merge in final reordering, once matras have moved
/// nearer the base. `glyphs` is scratch space, which a run's syllables
/// share. O(syllable log syllable) plus the merges.
fn sort(
    plan: &IndicPlan,
    buffer: &mut Buffer,
    start: usize,
    end: usize,
    glyphs: &mut Vec<(GlyphInfo, usize)>,
) -> usize {
    glyphs.clear();
    glyphs.extend(buffer.info[start..end].iter().copied().zip(0..));
    glyphs.sort_by_key(|(info, _)| position(info));
    let base = glyphs
        .iter()
        .position(|(info, _)| position(info) == Base)
        .unwrap_or(end - start);
    let mut left = glyphs[..base]
        .iter()
        .enumerate()
        .filter(|(_, (info, _))| position(info) == BeforeHalf)
        .map(|(k, _)| k);
    if let Some(first) = left.next() {
        let last = left.next_back().unwrap_or(first);
        if first < last {
            glyphs[first..=last].reverse();
            let mut from = first;
            for k in first..=last {
                if category(&glyphs[k].0).is_matra() {
                    glyphs[from..=k].reverse();
                    from = k + 1;
                }
            }
        }
    }
    for (k, &(info, _)) in glyphs.iter().enumerate() {
        buffer.info[start + k] = info;
    }
    let base = start + base;
    if plan.old_spec {
        // The old model moves halants after the base, so its clusters
        // merge whole.
        buffer.merge_clusters(base, end);
    } else {
        // Each cycle of the permutation from the base on merges the
        // clusters it spans after the base. A glyph's origin is
        // forgotten once its cycle is walked, which marks it done.
        const DONE: usize = usize::MAX;
        for i in base..end {
            if glyphs[i - start].1 == DONE {
                continue;
            }
            let (mut low, mut high) = (i, i);
            let mut j = start + glyphs[i - start].1;
            while j != i {
                low = low.min(j);
                high = high.max(j);
                let origin = std::mem::replace(&mut glyphs[j - start].1, DONE);
                j = start + origin;
            }
            buffer.merge_clusters(base.max(low), high + 1);
        }
    }
    base
}

/// Initial reordering of syllable `start..end`: base, reph, positions,
/// the old model's halant move, the sort, and the masks of `rphf` on
/// reph, `half` (with `blwf` where the script forms below-base forms
/// before the base too) before the base, `blwf`, `abvf`, and `pstf`
/// after it, and `pref` on the first halant + consonant after the base
/// the font forms one of; a ZWNJ after the base takes `half` from the
/// glyphs back to the consonant before it, as the specifications ask of
/// consonant + halant + ZWNJ. Syllables are at most
/// [`MAX_LENGTH`](super::super::syllable::MAX_LENGTH) glyphs and a dotted circle
/// here. `scratch` is space the run's syllables share. O(syllable² +
/// syllable × lookups × rules).
pub fn initial(
    plan: &IndicPlan,
    t: &Tables,
    buffer: &mut Buffer,
    start: usize,
    end: usize,
    scratch: &mut Vec<(GlyphInfo, usize)>,
) {
    // Kannada's legacy Ra + halant + ZWJ asks for reph as Ra + ZWJ +
    // halant does.
    if plan.script == Script::Kannada
        && start + 3 <= end
        && is(&buffer.info[start], &[Ra])
        && is(&buffer.info[start + 1], &[H])
        && is(&buffer.info[start + 2], &[Zwj])
    {
        buffer.merge_clusters(start + 1, start + 3);
        buffer.info.swap(start + 1, start + 2);
    }

    let (base, has_reph) = find_base(plan, t, buffer, start, end);
    mark_base(buffer, start, end, base);
    if has_reph {
        set_position(&mut buffer.info[start], Reph);
    }
    if plan.old_spec {
        // The old model moves the first halant after the base to after
        // the last consonant, unless one ends the syllable already; in
        // Kannada a halant after it counts as that end too.
        let doubled = plan.script == Script::Kannada;
        if let Some(i) = (base + 1..end).find(|&i| category(&buffer.info[i]) == H) {
            let mut j = end - 1;
            while j > i
                && !(is_consonant(&buffer.info[j]) || (doubled && category(&buffer.info[j]) == H))
            {
                j -= 1;
            }
            if j > i && category(&buffer.info[j]) != H {
                buffer.info[i..=j].rotate_left(1);
            }
        }
    }
    attach_marks(buffer, start, end, base);
    let base = sort(plan, buffer, start, end, scratch);

    let masks = plan.masks;
    for info in &mut buffer.info[start..end] {
        if position(info) != Reph {
            break;
        }
        info.mask |= masks.rphf;
    }
    let mut pre = masks.half;
    if !plan.old_spec && plan.config.blwf_mode == BlwfMode::PreAndPost {
        pre |= masks.blwf;
    }
    for info in &mut buffer.info[start..base] {
        info.mask |= pre;
    }
    let after = (base + 1).min(end);
    for info in &mut buffer.info[after..end] {
        info.mask |= masks.blwf | masks.abvf | masks.pstf;
    }
    if plan.old_spec && plan.script == Script::Devanagari {
        // The old model's vattu: Ra + halant before the base takes
        // `blwf`, unless a ZWJ asks for its eyelash form.
        for i in start..base.saturating_sub(1) {
            let info = &buffer.info;
            if category(&info[i]) == Ra
                && category(&info[i + 1]) == H
                && (i + 2 == base || category(&info[i + 2]) != Zwj)
            {
                buffer.info[i].mask |= masks.blwf;
                buffer.info[i + 1].mask |= masks.blwf;
            }
        }
    }
    if masks.pref != 0 && base + 2 < end {
        for i in base + 1..end - 1 {
            let pair = [buffer.info[i].glyph, buffer.info[i + 1].glyph];
            if plan.would_substitute(&plan.pref, t, buffer, &pair) {
                buffer.info[i].mask |= masks.pref;
                buffer.info[i + 1].mask |= masks.pref;
                break;
            }
        }
    }
    for i in after..end {
        if is_joiner(&buffer.info[i]) && category(&buffer.info[i]) == Zwnj {
            let mut j = i;
            loop {
                j -= 1;
                buffer.info[j].mask &= !masks.half;
                if j <= start || is_consonant(&buffer.info[j]) {
                    break;
                }
            }
        }
    }
}

/// The base of syllable `start..end` after the basic features: the first
/// glyph at or after the base position, or the consonant after a `pref`
/// candidate the font did not form, and in Malayalam the last unformed
/// below-base consonant after it; then back over a ZWJ ending the
/// syllable and over nuktas and halants. `end` when lost; also whether
/// `pref` may still have formed. O(syllable).
fn find_final_base(
    plan: &IndicPlan,
    buffer: &mut Buffer,
    start: usize,
    end: usize,
) -> (usize, bool) {
    let pref = plan.masks.pref;
    let mut try_pref = pref != 0;
    let mut base = start;
    while base < end {
        if position(&buffer.info[base]) < Base {
            base += 1;
            continue;
        }
        if try_pref && base + 1 < end {
            if let Some(i) = (base + 1..end).find(|&i| buffer.info[i].mask & pref != 0) {
                let info = &buffer.info[i];
                if !(info.substituted() && formed(info)) {
                    // A `pref` candidate the font did not form: the base
                    // is around it.
                    base = i;
                    while base < end && is_halant(&buffer.info[base]) {
                        base += 1;
                    }
                    if base < end {
                        set_position(&mut buffer.info[base], Base);
                    }
                    try_pref = false;
                }
            }
            if base == end {
                break;
            }
        }
        if plan.script == Script::Malayalam {
            // Skip unformed below-base (not post-base) forms.
            let mut i = base + 1;
            while i < end {
                while i < end && is_joiner(&buffer.info[i]) {
                    i += 1;
                }
                if i == end || !is_halant(&buffer.info[i]) {
                    break;
                }
                i += 1;
                while i < end && is_joiner(&buffer.info[i]) {
                    i += 1;
                }
                if i < end && is_consonant(&buffer.info[i]) && position(&buffer.info[i]) == Below {
                    base = i;
                    set_position(&mut buffer.info[base], Base);
                }
                i += 1;
            }
        }
        if start < base && position(&buffer.info[base]) > Base {
            base -= 1;
        }
        break;
    }
    if base == end && start < base && is(&buffer.info[base - 1], &[Zwj]) {
        base -= 1;
    }
    if base < end {
        while start < base && is(&buffer.info[base], &[N, H]) {
            base -= 1;
        }
    }
    (base, try_pref)
}

/// The scripts whose left matras go just before the main consonant
/// (their specifications' class `BeforeMain`), after any chillus or
/// ligated viramas `half` formed, rather than before the half forms.
fn no_half_forms(script: Script) -> bool {
    matches!(script, Script::Malayalam | Script::Tamil)
}

/// Moves pre-base matras from the syllable's start to after the last
/// halant before the base that formed no half form (the specifications'
/// "after last standalone halant glyph"), but not past a halant before
/// ZWJ, which asks for the half form the matra stays before, and merges
/// their clusters with the base's; each move is charged. O(syllable²).
fn move_matras(plan: &IndicPlan, buffer: &mut Buffer, start: usize, end: usize, base: &mut usize) {
    if start + 1 >= end || start >= *base {
        return;
    }
    let mut new = if *base == end { *base - 2 } else { *base - 1 };
    if !no_half_forms(plan.script) {
        loop {
            while new > start && !is(&buffer.info[new], &[M, MPst, H]) {
                new -= 1;
            }
            if is_halant(&buffer.info[new]) && position(&buffer.info[new]) != BeforeHalf {
                // A halant and ZWNJ end a syllable already, so only ZWJ
                // follows a halant here.
                if new + 1 < end && category(&buffer.info[new + 1]) == Zwj && new > start {
                    new -= 1;
                    continue;
                }
            } else {
                new = start;
            }
            break;
        }
    }
    if start < new && position(&buffer.info[new]) != BeforeHalf {
        let mut i = new;
        while i > start && buffer.successful {
            if position(&buffer.info[i - 1]) == BeforeHalf {
                let old = i - 1;
                if old < *base && *base <= new {
                    *base -= 1;
                }
                buffer.charge(new - old);
                buffer.info[old..=new].rotate_left(1);
                buffer.merge_clusters(new, end.min(*base + 1));
                new -= 1;
            }
            i -= 1;
        }
    } else if let Some(i) = (start..*base).find(|&i| position(&buffer.info[i]) == BeforeHalf) {
        buffer.merge_clusters(i, end.min(*base + 1));
    }
}

/// The position after the first halant between reph and the base, or
/// after the joiner following it. O(syllable).
fn after_first_halant(buffer: &Buffer, start: usize, base: usize) -> Option<usize> {
    let mut at = start + 1;
    while at < base && !is_halant(&buffer.info[at]) {
        at += 1;
    }
    if at >= base {
        return None;
    }
    if at + 1 < base && is_joiner(&buffer.info[at + 1]) {
        at += 1;
    }
    Some(at)
}

/// Where reph goes, by the specifications' "Reorder reph" steps as the
/// conformance data reads them: after the first explicit halant before
/// the base (step b, which the classes after the post-base forms take
/// last); for the class `AfterMain` (Oriya, Malayalam), after the main
/// consonant and what sorts with it (step c); for `AfterSubscript`
/// (Bengali), before the first post-base consonant, post-base matra, or
/// modifier (step d); else at the syllable's end, before syllable
/// modifiers and Vedic signs, which puts it after the post-base matras
/// as the old specification places it for the scripts like Devanagari,
/// and, when that end is a halant, back once per matra after the base,
/// so reph meets the matra. O(syllable).
fn reph_target(plan: &IndicPlan, buffer: &Buffer, start: usize, end: usize, base: usize) -> usize {
    let class = plan.config.reph_position;
    if class != AfterPostscript {
        if let Some(at) = after_first_halant(buffer, start, base) {
            return at;
        }
        if class == AfterMain {
            let mut at = base;
            while at + 1 < end && position(&buffer.info[at + 1]) <= AfterMain {
                at += 1;
            }
            if at < end {
                return at;
            }
        }
        if class == AfterSubscript {
            let mut at = base;
            while at + 1 < end
                && !matches!(
                    position(&buffer.info[at + 1]),
                    PostBase | AfterPostscript | Modifier
                )
            {
                at += 1;
            }
            if at < end {
                return at;
            }
        }
    }
    if let Some(at) = after_first_halant(buffer, start, base) {
        return at;
    }
    let mut at = end - 1;
    while at > start && position(&buffer.info[at]) == Modifier {
        at -= 1;
    }
    if is_halant(&buffer.info[at]) {
        let mut i = base + 1;
        while i < at {
            if category(&buffer.info[i]).is_matra() {
                at -= 1;
            }
            i += 1;
        }
    }
    at
}

/// Moves a pre-base-reordering consonant the font formed to before the
/// base, after the last halant, matra, or joiner before it, as pre-base
/// matras go. O(syllable).
fn move_pref(plan: &IndicPlan, buffer: &mut Buffer, start: usize, end: usize, base: &mut usize) {
    let pref = plan.masks.pref;
    let Some(old) = (*base + 1..end).find(|&i| buffer.info[i].mask & pref != 0) else {
        return;
    };
    if !formed(&buffer.info[old]) {
        return;
    }
    let mut new = *base;
    if !no_half_forms(plan.script) {
        while new > start && !is(&buffer.info[new - 1], &[M, MPst, H]) {
            new -= 1;
        }
    }
    if new > start && is_halant(&buffer.info[new - 1]) && new < end && is_joiner(&buffer.info[new])
    {
        new += 1;
    }
    buffer.charge(old - new);
    buffer.merge_clusters(new, old + 1);
    buffer.info[new..=old].rotate_right(1);
    if new <= *base && *base < old {
        *base += 1;
    }
}

/// Final reordering of syllable `start..end`, after the basic features:
/// a virama glyph a decomposition left is a halant again; then pre-base
/// matras, reph (when the font formed it from Ra + halant, or did not
/// ligate a repha character), and a formed pre-base-reordering
/// consonant move to their places, and a left matra at a word's start
/// takes `init`, `before` being the category of the character before
/// the run. O(syllable²).
pub fn finish(
    plan: &IndicPlan,
    glyphs: &RunGlyphs,
    buffer: &mut Buffer,
    start: usize,
    end: usize,
    before: GeneralCategory,
) {
    if let Some(virama) = glyphs.virama {
        for info in &mut buffer.info[start..end] {
            if info.glyph == virama && info.ligated() && info.multiplied() {
                info.shaper = H as u8;
                info.glyph_props &= !(gprops::LIGATED | gprops::MULTIPLIED);
            }
        }
    }

    let (mut base, try_pref) = find_final_base(plan, buffer, start, end);
    move_matras(plan, buffer, start, end, &mut base);
    if !buffer.successful {
        return;
    }

    let first = buffer.info[start];
    if start + 1 < end && position(&first) == Reph && ((category(&first) == Repha) ^ formed(&first))
    {
        let target = reph_target(plan, buffer, start, end, base);
        buffer.charge(target - start);
        buffer.merge_clusters(start, target + 1);
        buffer.info[start..=target].rotate_left(1);
        if start < base && base <= target {
            base -= 1;
        }
    }

    if try_pref && base + 1 < end {
        move_pref(plan, buffer, start, end, &mut base);
    }

    if position(&buffer.info[start]) == BeforeHalf {
        // A word goes on over letters and marks, format characters such
        // as the joiners, and unassigned and private-use characters,
        // which may be letters.
        use GeneralCategory::*;
        let previous = if start > 0 {
            buffer.info[start - 1].category
        } else {
            before
        };
        if !matches!(
            previous,
            Cf | Cn | Co | Ll | Lm | Lo | Lt | Lu | Mc | Me | Mn
        ) {
            buffer.info[start].mask |= plan.masks.init;
        } else if start > 0 {
            buffer.unsafe_to_break(start - 1, start + 1);
        }
    }
}

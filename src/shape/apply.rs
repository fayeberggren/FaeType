//! Lookup application (`docs/design.md`, Shaping): the context a
//! lookup applies in, the matcher that skips glyphs by lookup flags and
//! joiners, the walk of a lookup over the run, nested lookups, and the
//! context and chained context subtables both tables share, as HarfBuzz's
//! `hb-ot-layout-gsubgpos.hh` applies them.
//!
//! A subtable that reads past its data does not apply. Limits are
//! HarfBuzz's: lookups nest at most 64 deep, an input sequence or
//! ligature longer than 64 glyphs does not match, and the operations
//! charged here count toward the run's budget.

use crate::tables::layout::{self, Gdef, flag};
use crate::tables::var::Store;
use crate::tables::{Result, u16_at};

use super::accel::{Digest, Found, GDEF, GPOS, GSUB, LookupInfo, Search};
use super::buffer::{Buffer, GlyphInfo, gprops};
use super::{gpos, gsub};

/// The deepest lookups nest, and the longest sequence that matches.
pub const MAX_NESTING: u32 = 64;
pub const MAX_CONTEXT: usize = 64;

/// What lookups read: the table, its prepared lookups, `GDEF`, the
/// face's cache of searches, and the instance's variation scalars and
/// size.
pub struct Tables<'a> {
    /// `GSUB` or `GPOS`.
    pub which: usize,
    pub data: &'a [u8],
    pub lookups: &'a [LookupInfo],
    pub gdef: Gdef<'a>,
    pub found: &'a Found,
    pub store: Option<Store<'a>>,
    pub scalars: &'a [f32],
    pub ppem: u16,
    pub upem: u16,
}

impl Tables<'_> {
    /// Whether a lookup with `props` sees `info`: not ignored by class,
    /// and, for a mark, in the lookup's mark filtering set or attachment
    /// class. O(log n) for a mark filtering set.
    #[inline]
    pub fn check_glyph_property(&self, info: &GlyphInfo, props: u32) -> bool {
        let glyph = u32::from(info.glyph_props);
        if glyph & props & u32::from(flag::IGNORE_FLAGS) != 0 {
            return false;
        }
        if glyph & u32::from(gprops::MARK) != 0 {
            if props & u32::from(flag::USE_MARK_FILTERING_SET) != 0 {
                return self.in_mark_set(info.glyph, props);
            }
            let attachment = u32::from(flag::MARK_ATTACHMENT_TYPE);
            if props & attachment != 0 {
                return props & attachment == glyph & attachment;
            }
        }
        true
    }

    /// Whether `glyph` is in the mark filtering set of `props`. O(log n).
    #[inline(never)]
    fn in_mark_set(&self, glyph: u16, props: u32) -> bool {
        self.gdef.mark_set_covers((props >> 16) as u16, glyph)
    }

    /// The `GDEF` properties of `glyph`. O(log n), O(1) when the face's
    /// cache holds them.
    pub fn glyph_props(&self, glyph: u16) -> u16 {
        glyph_props(&self.gdef, self.found, glyph)
    }

    /// The coverage index of `glyph` in `coverage`, as
    /// [`layout::coverage`] finds it. O(log n), O(1) when the face's cache
    /// holds it.
    pub fn coverage(&self, coverage: &[u8], glyph: u16) -> Option<u16> {
        let find = || layout::coverage(coverage, glyph);
        let Some(offset) = self.offset(coverage) else {
            return find();
        };
        let found = self
            .found
            .search(self.which, Search::Coverage, offset, glyph, || {
                find().map_or(0, |index| 0x1_0000 | u32::from(index))
            });
        (found & 0x1_0000 != 0).then_some(found as u16)
    }

    /// The class of `glyph` in class definition `classes`, as
    /// [`layout::class`] finds it. O(log n), O(1) when the face's cache
    /// holds it.
    pub fn class(&self, classes: &[u8], glyph: u16) -> u16 {
        let find = || layout::class(classes, glyph);
        match self.offset(classes) {
            Some(offset) => self
                .found
                .search(self.which, Search::Class, offset, glyph, || {
                    u32::from(find())
                }) as u16,
            None => find(),
        }
    }

    /// The offset of `part` in the table when it runs to the table's end,
    /// as every offset's data does, so that it alone keys a search of it.
    /// O(1).
    fn offset(&self, part: &[u8]) -> Option<usize> {
        let offset = (part.as_ptr() as usize).wrapping_sub(self.data.as_ptr() as usize);
        (offset <= self.data.len() && self.data.len() - offset == part.len()).then_some(offset)
    }

    /// A device or variation index table's delta at offset `offset` of
    /// `base`, in font units, unrounded, and the regions summed for it; 0
    /// for a null offset or a table that does not fit, which HarfBuzz checks
    /// whole as it reads it. O(r) for r regions, which the caller charges.
    pub fn device(&self, base: &[u8], offset: u16) -> (f32, usize) {
        if offset == 0 {
            return (0.0, 0);
        }
        let fits = |device: &&[u8]| layout::device_size(device).is_some_and(|n| n <= device.len());
        let device = base.get(usize::from(offset)..).filter(fits);
        let (ppem, upem, store) = (self.ppem, self.upem, self.store.as_ref());
        let delta = |device| layout::device_delta(device, ppem, upem, store, self.scalars).ok();
        device.and_then(delta).unwrap_or((0.0, 0))
    }

    /// Whether device tables apply: at a size or a varied instance.
    pub fn use_devices(&self) -> bool {
        self.ppem != 0 || !self.scalars.is_empty()
    }
}

/// The `GDEF` properties of `glyph`: its class bits, and a mark's
/// attachment class above them, kept in the face's cache. O(log n), O(1)
/// when the cache holds them.
pub fn glyph_props(gdef: &Gdef, found: &Found, glyph: u16) -> u16 {
    let find = || match gdef.glyph_class(glyph) {
        layout::glyph_class::BASE => gprops::BASE_GLYPH,
        layout::glyph_class::LIGATURE => gprops::LIGATURE,
        layout::glyph_class::MARK => gprops::MARK | (gdef.mark_class(glyph) << 8),
        _ => 0,
    };
    found.search(GDEF, Search::Props, 0, glyph, || u32::from(find())) as u16
}

/// The lookup being applied and its settings.
#[derive(Clone, Debug)]
pub struct State {
    pub lookup_mask: u32,
    pub lookup_props: u32,
    pub lookup_index: u16,
    pub auto_zwj: bool,
    pub auto_zwnj: bool,
    pub random: bool,
    /// The lookup matches within the current glyph's syllable.
    pub per_syllable: bool,
    pub nesting_left: u32,
    /// The base the last mark attached to, and the glyph up to which the
    /// search for it has run, so marks after one base search once.
    pub last_base: Option<usize>,
    pub last_base_until: usize,
    /// How far the glyphs that marks attach to lie across the line.
    pub cross_offsets: gpos::CrossOffsets,
    /// The positions of the glyphs the last input match took.
    pub positions: Vec<usize>,
    /// The glyphs the run may hold.
    pub digest: Digest,
    /// Bits that hold every bit of the run's glyphs' masks: a lookup
    /// whose mask has none of them applies at no glyph.
    pub masks: u32,
}

impl Default for State {
    fn default() -> State {
        State {
            lookup_mask: 1,
            lookup_props: 0,
            lookup_index: 0,
            auto_zwj: true,
            auto_zwnj: true,
            random: false,
            per_syllable: false,
            nesting_left: MAX_NESTING,
            last_base: None,
            last_base_until: 0,
            cross_offsets: gpos::CrossOffsets::default(),
            positions: Vec::new(),
            digest: Digest::default(),
            masks: u32::MAX,
        }
    }
}

/// A lookup application: the tables, the state, and the buffer.
pub struct Context<'a, 'b> {
    pub t: Tables<'a>,
    pub s: State,
    pub buffer: &'b mut Buffer,
}

/// Whether a matcher skips a glyph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    No,
    Yes,
    /// A default-ignorable glyph: skipped unless it is the glyph sought.
    Maybe,
}

/// What a matcher finds at a glyph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Match,
    NotMatch,
    Skip,
}

/// How a lookup steps over glyphs: its flags, mask, which joiners and
/// hidden glyphs it skips, and the syllable it matches within.
#[derive(Clone, Copy, Debug)]
pub struct Matcher {
    pub lookup_props: u32,
    pub mask: u32,
    ignore_zwnj: bool,
    ignore_zwj: bool,
    ignore_hidden: bool,
    /// The syllable a glyph must be of, 0 for any.
    syllable: u8,
}

impl Matcher {
    /// The matcher of the lookup in `context`: for input when not
    /// `context_match`, for backtrack and lookahead when it is. In `GSUB`,
    /// ZWJ is skipped in input unless the feature joins manually and ZWNJ
    /// only in context; in `GPOS` both are, and hidden glyphs too. A
    /// per-syllable lookup matches input, backtrack, and lookahead within
    /// the current glyph's syllable, as DirectWrite and HarfBuzz do.
    pub fn new(context: &Context, context_match: bool) -> Matcher {
        let gpos = context.t.which == GPOS;
        let syllable = if context.s.per_syllable {
            context
                .buffer
                .info
                .get(context.buffer.idx)
                .map_or(0, |info| info.syllable)
        } else {
            0
        };
        Matcher {
            lookup_props: context.s.lookup_props,
            mask: if context_match {
                u32::MAX
            } else {
                context.s.lookup_mask
            },
            ignore_zwnj: gpos || (context_match && context.s.auto_zwnj),
            ignore_zwj: context_match || context.s.auto_zwj,
            ignore_hidden: gpos,
            syllable,
        }
    }

    /// Whether the matcher skips `info`. O(log n) for a mark filtering
    /// set.
    pub fn may_skip(&self, t: &Tables, info: &GlyphInfo) -> Skip {
        if !t.check_glyph_property(info, self.lookup_props) {
            return Skip::Yes;
        }
        if info.is_default_ignorable()
            && (self.ignore_zwnj || !info.is_zwnj())
            && (self.ignore_zwj || !info.is_zwj())
            && (self.ignore_hidden || !info.is_hidden())
        {
            return Skip::Maybe;
        }
        Skip::No
    }

    /// Whether `info` is of another syllable than the lookup matches in,
    /// which ends a search even at a glyph the lookup skips. O(1).
    fn leaves_syllable(&self, info: &GlyphInfo) -> bool {
        self.syllable != 0 && info.syllable != self.syllable
    }

    /// The step at `info` for a sought glyph that `matches` tests, or any
    /// glyph when it is `None`. O(log n) plus `matches`.
    pub fn step(
        &self,
        t: &Tables,
        info: &GlyphInfo,
        matches: Option<&dyn Fn(&GlyphInfo) -> bool>,
    ) -> Step {
        if self.leaves_syllable(info) {
            return Step::NotMatch;
        }
        let skip = self.may_skip(t, info);
        if skip == Skip::Yes {
            return Step::Skip;
        }
        let matched = if info.mask & self.mask == 0 {
            Some(false)
        } else {
            matches.map(|f| f(info))
        };
        match (matched, skip) {
            (Some(true), _) | (None, Skip::No) => Step::Match,
            (_, Skip::No) => Step::NotMatch,
            _ => Step::Skip,
        }
    }
}

/// The next glyph after `idx` before `end` of the input that `matcher`
/// stops at, `Ok` when it matches, `Err` with the end of the glyphs
/// examined otherwise; the skipped glyphs are charged. O(skipped glyphs).
pub fn next(
    t: &Tables,
    buffer: &mut Buffer,
    matcher: &Matcher,
    idx: usize,
    end: usize,
    matches: Option<&dyn Fn(&GlyphInfo) -> bool>,
) -> std::result::Result<usize, usize> {
    let (found, skipped) = peek_next(t, buffer, matcher, idx, end, matches);
    buffer.charge_skipped(skipped);
    found
}

/// [`next`] without its charge: where it stops, and the glyphs it skips.
/// O(skipped glyphs).
pub fn peek_next(
    t: &Tables,
    buffer: &Buffer,
    matcher: &Matcher,
    mut idx: usize,
    end: usize,
    matches: Option<&dyn Fn(&GlyphInfo) -> bool>,
) -> (std::result::Result<usize, usize>, usize) {
    let mut skipped = 0;
    while idx + 1 < end {
        idx += 1;
        match matcher.step(t, &buffer.info[idx], matches) {
            Step::Match => return (Ok(idx), skipped),
            Step::NotMatch => return (Err(idx + 1), skipped),
            Step::Skip => skipped += 1,
        }
    }
    (Err(end), skipped)
}

/// The glyphs before `idx` that backtrack matching reads: the output, or
/// the input when there is none.
pub fn backtrack(buffer: &Buffer) -> &[GlyphInfo] {
    if buffer.have_output {
        buffer.out_info()
    } else {
        &buffer.info[..buffer.idx]
    }
}

/// The previous glyph before `idx` of the backtrack that `matcher` stops
/// at, as [`next`]. O(skipped glyphs).
pub fn prev(
    t: &Tables,
    buffer: &mut Buffer,
    matcher: &Matcher,
    start: usize,
    matches: Option<&dyn Fn(&GlyphInfo) -> bool>,
) -> std::result::Result<usize, usize> {
    let glyphs = backtrack(buffer);
    let mut idx = start;
    let (found, skipped) = loop {
        if idx == 0 {
            break (Err(0), start);
        }
        idx -= 1;
        match matcher.step(t, &glyphs[idx], matches) {
            Step::Match => break (Ok(idx), start - idx - 1),
            Step::NotMatch => break (Err(idx.max(1) - 1), start - idx - 1),
            Step::Skip => {}
        }
    };
    buffer.charge_skipped(skipped);
    found
}

/// What the values of a context rule's sequence are.
#[derive(Clone, Copy, Debug)]
pub enum Values<'a> {
    Glyphs,
    /// Classes of this class definition.
    Classes(&'a [u8]),
    /// Offsets of coverage tables from this base.
    Coverages(&'a [u8]),
}

/// A sequence a rule matches: big-endian 16-bit values of a kind.
#[derive(Clone, Copy, Debug)]
pub struct Sequence<'a> {
    pub kind: Values<'a>,
    pub values: &'a [u8],
}

impl Sequence<'_> {
    pub fn len(&self) -> usize {
        self.values.len() / 2
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Whether `info` matches value `k`, its classes or coverages in
    /// `t`. O(log n).
    pub fn matches(&self, t: &Tables, k: usize, info: &GlyphInfo) -> bool {
        self.matches_glyph(t, k, info.glyph)
    }

    /// Whether `glyph` matches value `k`, its classes or coverages in
    /// `t`. O(log n).
    pub fn matches_glyph(&self, t: &Tables, k: usize, glyph: u16) -> bool {
        let Ok(value) = u16_at(self.values, 2 * k) else {
            return false;
        };
        match self.kind {
            Values::Glyphs => glyph == value,
            Values::Classes(classes) => t.class(classes, glyph) == value,
            Values::Coverages(base) => base
                .get(usize::from(value)..)
                .and_then(|coverage| t.coverage(coverage, glyph))
                .is_some(),
        }
    }
}

impl Context<'_, '_> {
    /// Sets a substituted glyph's properties: from `GDEF` when it has
    /// classes, else `class_guess`, keeping what substitution did. O(log
    /// n).
    pub fn set_glyph_class(
        &mut self,
        glyph: u16,
        class_guess: u16,
        ligature: bool,
        component: bool,
    ) {
        self.s.digest.add(glyph);
        let gdef_props = if self.t.gdef.has_glyph_classes() {
            Some(self.t.glyph_props(glyph))
        } else {
            None
        };
        let cur = self.buffer.cur_mut();
        let mut props = cur.glyph_props | gprops::SUBSTITUTED;
        if ligature {
            props |= gprops::LIGATED;
            props &= !gprops::MULTIPLIED;
        }
        if component {
            props |= gprops::MULTIPLIED;
        }
        cur.glyph_props = match gdef_props {
            Some(gdef) => (props & gprops::PRESERVE) | gdef,
            None if class_guess != 0 => (props & gprops::PRESERVE) | class_guess,
            None => props,
        };
    }

    /// Replaces the current glyph. O(log n), or O(out_len) when the
    /// output moves to its own storage.
    pub fn replace_glyph(&mut self, glyph: u16) {
        self.set_glyph_class(glyph, 0, false, false);
        self.buffer.replace_glyph(glyph);
    }

    /// Replaces the current glyph in place. O(log n).
    pub fn replace_glyph_inplace(&mut self, glyph: u16) {
        self.set_glyph_class(glyph, 0, false, false);
        self.buffer.cur_mut().glyph = glyph;
    }

    /// Replaces the current glyph with a ligature. O(log n), or
    /// O(out_len) when the output moves.
    pub fn replace_glyph_with_ligature(&mut self, glyph: u16, class_guess: u16) {
        self.set_glyph_class(glyph, class_guess, true, false);
        self.buffer.replace_glyph(glyph);
    }

    /// Outputs a piece of a multiple substitution. O(log n), or
    /// O(out_len) when the output moves.
    pub fn output_glyph_for_component(&mut self, glyph: u16, class_guess: u16) {
        self.set_glyph_class(glyph, class_guess, false, true);
        self.buffer.output_glyph(glyph);
    }

    /// A random number, from the `rand` feature's minimal standard
    /// generator, as HarfBuzz draws it.
    pub fn random_number(&mut self) -> u32 {
        // In 32 bits, as HarfBuzz's state wraps before the modulus.
        self.buffer.random_state = self.buffer.random_state.wrapping_mul(48271) % 2_147_483_647;
        self.buffer.random_state
    }

    /// Applies `lookup`, lookup `index`, at `idx`, whose glyph its digest
    /// may hold: its first subtable that applies, past those whose digest
    /// rules the glyph out, and none past the one the budget ends in.
    /// O(subtables × the subtable's work).
    pub fn apply_at(&mut self, index: u16, lookup: &LookupInfo) -> bool {
        let kind = lookup.kind;
        if self.t.which == GPOS && kind == 2 {
            return gpos::pair_lookup(self, index, lookup);
        }
        let data = self.t.data;
        let glyph = self.buffer.cur().glyph;
        for subtable in &lookup.subtables {
            if !subtable.digest.may_have(glyph) {
                continue;
            }
            let subtable = &data[subtable.offset as usize..];
            let applied = if self.t.which == GSUB {
                gsub::apply(self, kind, subtable)
            } else {
                gpos::apply(self, kind, subtable)
            };
            if applied.unwrap_or(false) {
                return true;
            }
            if !self.buffer.successful {
                return false;
            }
        }
        false
    }

    /// Applies nested lookup `index` at `idx`, as context lookups do,
    /// under its own flags. It is charged an operation, and one more for
    /// each of its subtables when it may have the glyph, which HarfBuzz does
    /// not charge. O(the lookup's work).
    pub fn recurse(&mut self, index: u16) -> bool {
        if self.s.nesting_left == 0 {
            self.buffer.successful = false;
            return false;
        }
        self.buffer.charge(1);
        if !self.buffer.successful {
            return false;
        }
        let Some(lookup) = self.t.lookups.get(usize::from(index)) else {
            return false;
        };
        if !lookup.may_have(self.buffer.cur().glyph) {
            return false;
        }
        self.buffer.charge(lookup.subtables.len());
        if !self.buffer.successful {
            return false;
        }
        let saved_props = self.s.lookup_props;
        let saved_index = self.s.lookup_index;
        self.s.lookup_index = index;
        self.s.lookup_props = lookup.props;
        self.s.nesting_left -= 1;
        let applied = self.apply_at(index, lookup);
        self.s.nesting_left += 1;
        self.s.lookup_index = saved_index;
        self.s.lookup_props = saved_props;
        applied
    }

    /// Where matching input after the current glyph tests its first
    /// value, as [`Context::match_input`] steps to it: the glyph there,
    /// `None` when the lookup's mask or syllable fails it for any value or
    /// the run ends first, with the glyphs skipped before it, which a
    /// match charges. `None` when a default-ignorable glyph comes first,
    /// as the value decides whether it is skipped. O(skipped glyphs).
    pub fn first_input(&self) -> Option<(Option<u16>, usize)> {
        let matcher = Matcher::new(self, false);
        let mut skipped = 0;
        for info in self.buffer.info.get(self.buffer.idx + 1..).unwrap_or(&[]) {
            if matcher.leaves_syllable(info) {
                break;
            }
            match matcher.may_skip(&self.t, info) {
                Skip::Yes => skipped += 1,
                Skip::Maybe => return None,
                Skip::No => {
                    let seen = info.mask & matcher.mask != 0;
                    return Some((seen.then_some(info.glyph), skipped));
                }
            }
        }
        Some((None, skipped))
    }

    /// Whether matching a rule's `input` fails at its first value, tested
    /// at the glyph [`Context::first_input`] finds, which `ahead` keeps for
    /// the rules of one set; charged as the match is. `false` when it may
    /// match. O(log n) for a class or coverage, and once a set O(skipped
    /// glyphs), for a rule that is charged them.
    fn fails_first(
        &mut self,
        ahead: &mut Option<Option<(Option<u16>, usize)>>,
        input: &Sequence,
    ) -> bool {
        if input.is_empty() {
            return false;
        }
        // A rule too long is not matched.
        if input.len() >= MAX_CONTEXT {
            return true;
        }
        let Some((glyph, skipped)) = *ahead.get_or_insert_with(|| self.first_input()) else {
            return false;
        };
        if glyph.is_some_and(|glyph| input.matches_glyph(&self.t, 0, glyph)) {
            return false;
        }
        self.buffer.charge_skipped(skipped);
        true
    }

    /// Matches the `count - 1` glyphs of `input` after `idx`, recording
    /// the positions; on a match, the end of the match and the total of
    /// the components of the matched glyphs; otherwise the end of the
    /// glyphs examined. Glyphs attached to different ligature components
    /// do not ligate, as HarfBuzz rules. O(count + skipped glyphs).
    pub fn match_input(
        &mut self,
        count: usize,
        input: &Sequence,
    ) -> std::result::Result<(usize, usize), usize> {
        let idx = self.buffer.idx;
        self.s.positions.clear();
        self.s.positions.push(idx);
        if count == 1 {
            let components = usize::from(self.buffer.cur().lig_num_comps());
            return Ok((idx + 1, components));
        }
        if count > MAX_CONTEXT {
            return Err(idx + 1);
        }
        let matcher = Matcher::new(self, false);
        let first = *self.buffer.cur();
        let (first_id, first_comp) = (first.lig_id(), first.lig_comp());
        // Whether the first glyph's ligature base may be skipped, found
        // once.
        let mut ligbase: Option<bool> = None;
        let mut total = 0usize;
        let mut at = idx;
        let end = self.buffer.len();
        for i in 1..count {
            let found = next(
                &self.t,
                self.buffer,
                &matcher,
                at,
                end,
                Some(&|info: &GlyphInfo| input.matches(&self.t, i - 1, info)),
            );
            at = found?;
            self.s.positions.push(at);
            let this = self.buffer.info[at];
            let (this_id, this_comp) = (this.lig_id(), this.lig_comp());
            if first_id != 0 && first_comp != 0 {
                if first_id != this_id || first_comp != this_comp {
                    if ligbase.is_none() {
                        // The base is sought in the output, which
                        // `GPOS` does not write, as in HarfBuzz.
                        let out = if self.buffer.have_output {
                            self.buffer.out_info()
                        } else {
                            &[]
                        };
                        let mut j = out.len();
                        let mut found = None;
                        while j > 0 && out[j - 1].lig_id() == first_id {
                            j -= 1;
                            if out[j].lig_comp() == 0 {
                                found = Some(out[j]);
                                break;
                            }
                        }
                        let walked = out.len() - j;
                        self.buffer.charge(walked);
                        let skippable =
                            found.is_some_and(|base| matcher.may_skip(&self.t, &base) == Skip::Yes);
                        ligbase = Some(skippable);
                    }
                    if ligbase == Some(false) {
                        return Err(at + 1);
                    }
                }
            } else if this_id != 0 && this_comp != 0 && this_id != first_id {
                return Err(at + 1);
            }
            total += usize::from(this.lig_num_comps_in_ligation());
        }
        total += usize::from(first.lig_num_comps());
        Ok((at + 1, total))
    }

    /// Replaces the matched glyphs with `glyph`, a ligature of
    /// `components` components, giving the marks between and after them
    /// the new ligature's ID and their components, as HarfBuzz's
    /// `ligate_input`. O(match + following marks).
    pub fn ligate_input(&mut self, count: usize, match_end: usize, glyph: u16, components: usize) {
        self.buffer.merge_clusters(self.buffer.idx, match_end);
        let positions = std::mem::take(&mut self.s.positions);
        let first = self.buffer.info[positions[0]];
        let mut is_base_ligature = first.is_base_glyph();
        let mut is_mark_ligature = first.is_mark();
        for &p in &positions[1..count] {
            if !self.buffer.info[p].is_mark() {
                is_base_ligature = false;
                is_mark_ligature = false;
                break;
            }
        }
        let is_ligature = !is_base_ligature && !is_mark_ligature;
        let class = if is_ligature { gprops::LIGATURE } else { 0 };
        let lig_id = if is_ligature {
            self.buffer.allocate_lig_id()
        } else {
            0
        };
        let mut last_lig_id = self.buffer.cur().lig_id();
        let mut last_components = usize::from(self.buffer.cur().lig_num_comps());
        let mut so_far = last_components;
        if is_ligature {
            let cur = self.buffer.cur_mut();
            cur.set_lig_props_for_ligature(lig_id, components as u8);
            if cur.category == crate::unicode::props::GeneralCategory::Mn {
                cur.category = crate::unicode::props::GeneralCategory::Lo;
            }
        }
        self.replace_glyph_with_ligature(glyph, class);
        for &p in &positions[1..count] {
            // The glyphs up to the component were matched and charged
            // already, so they are copied even past the budget, keeping
            // the run whole.
            while self.buffer.idx < p {
                if is_ligature {
                    let cur = self.buffer.cur_mut();
                    let mut this = usize::from(cur.lig_comp());
                    if this == 0 {
                        this = last_components;
                    }
                    let new = so_far - last_components + this.min(last_components);
                    cur.set_lig_props_for_mark(lig_id, new as u8);
                }
                self.buffer.next_glyph();
            }
            last_lig_id = self.buffer.cur().lig_id();
            last_components = usize::from(self.buffer.cur().lig_num_comps_in_ligation());
            so_far += last_components;
            // Skip the component.
            self.buffer.idx += 1;
        }
        if !is_mark_ligature && last_lig_id != 0 {
            let start = self.buffer.idx;
            let mut i = start;
            while i < self.buffer.len() {
                let info = &mut self.buffer.info[i];
                if info.lig_id() != last_lig_id {
                    break;
                }
                let this = usize::from(info.lig_comp());
                if this == 0 {
                    break;
                }
                let new = so_far - last_components + this.min(last_components);
                info.set_lig_props_for_mark(lig_id, new as u8);
                i += 1;
            }
            self.buffer.charge(i - start);
        }
        self.s.positions = positions;
    }

    /// Matches `backtrack` before `idx`, value 0 nearest; the start of the
    /// match in the backtrack, or where examination stopped. O(count +
    /// skipped glyphs).
    pub fn match_backtrack(
        &mut self,
        backtrack_values: &Sequence,
    ) -> std::result::Result<usize, usize> {
        let mut at = self.buffer.backtrack_len();
        if backtrack_values.is_empty() {
            return Ok(at);
        }
        let matcher = Matcher::new(self, true);
        for i in 0..backtrack_values.len() {
            let found = prev(
                &self.t,
                self.buffer,
                &matcher,
                at,
                Some(&|info: &GlyphInfo| backtrack_values.matches(&self.t, i, info)),
            );
            at = found?;
        }
        Ok(at)
    }

    /// Matches `lookahead` from input position `start`; the end of the
    /// match, or where examination stopped. O(count + skipped glyphs).
    pub fn match_lookahead(
        &mut self,
        lookahead: &Sequence,
        start: usize,
    ) -> std::result::Result<usize, usize> {
        if lookahead.is_empty() {
            return Ok(start);
        }
        let matcher = Matcher::new(self, true);
        let mut at = start - 1;
        let end = self.buffer.len();
        for i in 0..lookahead.len() {
            let found = next(
                &self.t,
                self.buffer,
                &matcher,
                at,
                end,
                Some(&|info: &GlyphInfo| lookahead.matches(&self.t, i, info)),
            );
            at = found?;
        }
        Ok(at + 1)
    }

    /// Applies a rule's lookup records to the `count` matched glyphs,
    /// adjusting the match positions when a nested lookup changes the
    /// glyph count, and moves to the end of the match, as HarfBuzz's
    /// `apply_lookup`. O(records × nested lookups' work).
    pub fn apply_lookup(&mut self, count: usize, records: &[u8], match_end: usize) {
        let mut count = count;
        let bl = self.buffer.backtrack_len() as i64;
        let idx = self.buffer.idx as i64;
        let mut end = bl + match_end as i64 - idx;
        let delta0 = bl - idx;
        let mut positions: Vec<i64> = self.s.positions[..count]
            .iter()
            .map(|&p| p as i64 + delta0)
            .collect();
        for record in records.chunks_exact(4) {
            if !self.buffer.successful {
                break;
            }
            let sequence = usize::from(u16::from_be_bytes([record[0], record[1]]));
            let lookup = u16::from_be_bytes([record[2], record[3]]);
            if sequence >= count {
                self.buffer.charge(1);
                continue;
            }
            let orig_len = (self.buffer.backtrack_len() + self.buffer.lookahead_len()) as i64;
            if positions[sequence] >= orig_len {
                self.buffer.charge(1);
                continue;
            }
            if !self.buffer.move_to(positions[sequence] as usize) {
                break;
            }
            if self.buffer.max_ops <= 0 {
                break;
            }
            if !self.recurse(lookup) {
                continue;
            }
            let new_len = (self.buffer.backtrack_len() + self.buffer.lookahead_len()) as i64;
            let mut delta = new_len - orig_len;
            if delta == 0 {
                continue;
            }
            end += delta;
            if end < positions[sequence] {
                delta += positions[sequence] - end;
                end = positions[sequence];
            }
            let mut next = sequence + 1;
            if delta > 0 {
                if delta as usize + count > MAX_CONTEXT {
                    break;
                }
            } else {
                delta = delta.max(next as i64 - count as i64);
                next = (next as i64 - delta) as usize;
            }
            // Shift the positions after the recursed one by delta.
            let tail: Vec<i64> = positions[next..count].to_vec();
            let new_count = (count as i64 + delta) as usize;
            positions.resize(new_count.max(count), 0);
            let new_next = (next as i64 + delta) as usize;
            positions.truncate(new_next);
            positions.extend_from_slice(&tail);
            count = new_count;
            for j in sequence + 1..new_next {
                positions[j] = positions[j - 1] + 1;
            }
            for p in &mut positions[new_next..count] {
                *p += delta;
            }
        }
        let _ = self.buffer.move_to(end.max(0) as usize);
    }

    /// Applies a context rule of `glyphs` input glyphs: `input` after the
    /// first glyph, then its lookup records. A rule of no glyphs matches as
    /// one of the first glyph alone and applies none of its records, as in
    /// HarfBuzz. O(match + records).
    pub fn context_rule(&mut self, glyphs: usize, input: &Sequence, records: &[u8]) -> bool {
        let count = input.len() + 1;
        if count > MAX_CONTEXT || !self.buffer.successful {
            return false;
        }
        match self.match_input(count, input) {
            Ok((end, _)) => {
                self.buffer.unsafe_to_break(self.buffer.idx, end);
                self.apply_lookup(glyphs, records, end);
                true
            }
            Err(_) => false,
        }
    }

    /// Applies a chained context rule of `glyphs` input glyphs, as
    /// [`Context::context_rule`]. O(match + records).
    pub fn chain_rule(
        &mut self,
        glyphs: usize,
        backtrack_values: &Sequence,
        input: &Sequence,
        lookahead: &Sequence,
        records: &[u8],
    ) -> bool {
        let count = input.len() + 1;
        if count > MAX_CONTEXT || !self.buffer.successful {
            return false;
        }
        let Ok((match_end, _)) = self.match_input(count, input) else {
            return false;
        };
        let Ok(end) = self.match_lookahead(lookahead, match_end) else {
            return false;
        };
        let Ok(start) = self.match_backtrack(backtrack_values) else {
            return false;
        };
        self.buffer.unsafe_to_break_from_outbuffer(start, end);
        self.apply_lookup(glyphs, records, match_end);
        true
    }

    /// Applies a context subtable (`GSUB` type 5, `GPOS` type 7). A set of
    /// rules is charged an operation for each before they are read, and a
    /// rule whose first value matches one for each of its values, which
    /// HarfBuzz does not charge. O(rules × match), where a match reads the
    /// rule's values and the glyphs skipped between them.
    pub fn context(&mut self, data: &[u8]) -> Result<bool> {
        let glyph = self.buffer.cur().glyph;
        match u16_at(data, 0)? {
            1 | 2 => {
                let format = u16_at(data, 0)?;
                let coverage = layout::offset16(data, 2)?.unwrap_or(&[]);
                let Some(index) = self.t.coverage(coverage, glyph) else {
                    return Ok(false);
                };
                let (set_index, kind, sets_at) = if format == 1 {
                    (index, Values::Glyphs, 4)
                } else {
                    let classes = layout::offset16(data, 4)?.unwrap_or(&[]);
                    (self.t.class(classes, glyph), Values::Classes(classes), 6)
                };
                let set_count = u16_at(data, sets_at)?;
                if set_index >= set_count {
                    return Ok(false);
                }
                let Some(set) = layout::offset16(data, sets_at + 2 + 2 * usize::from(set_index))?
                else {
                    return Ok(false);
                };
                // Where the rules' second glyphs are tested, found once.
                let mut ahead = None;
                let rules = usize::from(u16_at(set, 0)?);
                self.buffer.charge(rules);
                if !self.buffer.successful {
                    return Ok(false);
                }
                for r in 0..rules {
                    let Some(rule) = layout::offset16(set, 2 + 2 * r)? else {
                        continue;
                    };
                    // A rule of no glyphs matches as one of the first
                    // glyph alone, as in HarfBuzz.
                    let glyphs = usize::from(u16_at(rule, 0)?);
                    let records = usize::from(u16_at(rule, 2)?);
                    let inputs = glyphs.saturating_sub(1);
                    let values = crate::tables::slice(rule, 4, 2 * inputs)?;
                    let records = crate::tables::slice(rule, 4 + 2 * inputs, 4 * records)?;
                    let input = Sequence { kind, values };
                    if self.fails_first(&mut ahead, &input) {
                        continue;
                    }
                    self.buffer.charge(input.len());
                    if self.context_rule(glyphs, &input, records) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            3 => {
                let glyphs = usize::from(u16_at(data, 2)?);
                let records = usize::from(u16_at(data, 4)?);
                if glyphs == 0 {
                    return Ok(false);
                }
                let coverages = crate::tables::slice(data, 6, 2 * glyphs)?;
                let first = layout::offset16(data, 6)?.unwrap_or(&[]);
                if self.t.coverage(first, glyph).is_none() {
                    return Ok(false);
                }
                let records = crate::tables::slice(data, 6 + 2 * glyphs, 4 * records)?;
                let input = Sequence {
                    kind: Values::Coverages(data),
                    values: &coverages[2..],
                };
                Ok(self.context_rule(glyphs, &input, records))
            }
            _ => Ok(false),
        }
    }

    /// Applies a chained context subtable (`GSUB` type 6, `GPOS` type 8),
    /// charged as [`Context::context`] is, and a rule that is alone in its
    /// subtable by [`Buffer::charge_lone_rule`]. O(rules × match), where a
    /// match reads the rule's values, of which the backtrack and lookahead
    /// have no other limit, and the glyphs skipped between them.
    pub fn chain_context(&mut self, data: &[u8]) -> Result<bool> {
        let glyph = self.buffer.cur().glyph;
        let format = u16_at(data, 0)?;
        match format {
            1 | 2 => {
                let coverage = layout::offset16(data, 2)?.unwrap_or(&[]);
                let Some(index) = self.t.coverage(coverage, glyph) else {
                    return Ok(false);
                };
                let (set_index, kinds, sets_at) = if format == 1 {
                    (index, [Values::Glyphs; 3], 4)
                } else {
                    let classes = |at| layout::offset16(data, at).map(|c| c.unwrap_or(&[]));
                    let (b, i, l) = (classes(4)?, classes(6)?, classes(8)?);
                    (
                        self.t.class(i, glyph),
                        [Values::Classes(b), Values::Classes(i), Values::Classes(l)],
                        10,
                    )
                };
                let set_count = u16_at(data, sets_at)?;
                if set_index >= set_count {
                    return Ok(false);
                }
                let Some(set) = layout::offset16(data, sets_at + 2 + 2 * usize::from(set_index))?
                else {
                    return Ok(false);
                };
                // Where the rules' second input glyphs are tested, found
                // once.
                let mut ahead = None;
                let rules = usize::from(u16_at(set, 0)?);
                self.buffer.charge(rules);
                if !self.buffer.successful {
                    return Ok(false);
                }
                for r in 0..rules {
                    let Some(rule) = layout::offset16(set, 2 + 2 * r)? else {
                        continue;
                    };
                    let mut at = 0;
                    let array = |at: &mut usize, minus: usize| -> Result<&[u8]> {
                        let count = usize::from(u16_at(rule, *at)?).saturating_sub(minus);
                        let values = crate::tables::slice(rule, *at + 2, 2 * count)?;
                        *at += 2 + 2 * count;
                        Ok(values)
                    };
                    let back = array(&mut at, 0)?;
                    let glyphs = usize::from(u16_at(rule, at)?);
                    let input = array(&mut at, 1)?;
                    let lookahead = array(&mut at, 0)?;
                    let record_count = usize::from(u16_at(rule, at)?);
                    let records = crate::tables::slice(rule, at + 2, 4 * record_count)?;
                    let input = Sequence {
                        kind: kinds[1],
                        values: input,
                    };
                    if self.fails_first(&mut ahead, &input) {
                        continue;
                    }
                    let values = (back.len() + lookahead.len()) / 2 + input.len();
                    self.buffer.charge(values);
                    let applied = self.chain_rule(
                        glyphs,
                        &Sequence {
                            kind: kinds[0],
                            values: back,
                        },
                        &input,
                        &Sequence {
                            kind: kinds[2],
                            values: lookahead,
                        },
                        records,
                    );
                    if applied {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            3 => {
                let mut at = 2;
                let array = |at: &mut usize| -> Result<&[u8]> {
                    let count = usize::from(u16_at(data, *at)?);
                    let values = crate::tables::slice(data, *at + 2, 2 * count)?;
                    *at += 2 + 2 * count;
                    Ok(values)
                };
                let back = array(&mut at)?;
                let input = array(&mut at)?;
                let ahead = array(&mut at)?;
                let record_count = usize::from(u16_at(data, at)?);
                let records = crate::tables::slice(data, at + 2, 4 * record_count)?;
                // The three counts take 6 bytes after the format's 2.
                self.buffer.charge_lone_rule((at - 8) / 2);
                let first = u16_at(input, 0)?;
                let covered = data
                    .get(usize::from(first)..)
                    .and_then(|coverage| self.t.coverage(coverage, glyph))
                    .is_some();
                if !covered {
                    return Ok(false);
                }
                let kind = Values::Coverages(data);
                Ok(self.chain_rule(
                    input.len() / 2,
                    &Sequence { kind, values: back },
                    &Sequence {
                        kind,
                        values: &input[2..],
                    },
                    &Sequence {
                        kind,
                        values: ahead,
                    },
                    records,
                ))
            }
            _ => Ok(false),
        }
    }
}

/// Applies `lookup` (with its settings in `context.s`) over the whole
/// run: forward through the output for `GSUB`, in place for `GPOS`, and
/// backward in place for reverse chained substitutions. Each pass is
/// charged len / 16. O(n × the lookup's work per glyph).
pub fn apply_string(context: &mut Context, index: u16) {
    let Some(lookup) = context.t.lookups.get(usize::from(index)) else {
        return;
    };
    let buffer = &mut *context.buffer;
    if buffer.is_empty() || context.s.lookup_mask == 0 {
        return;
    }
    buffer.charge(buffer.len() / 16);
    if !buffer.successful {
        return;
    }
    context.s.lookup_props = lookup.props;
    context.s.lookup_index = index;
    let gsub = context.t.which == GSUB;
    let reverse = gsub && lookup.kind == 8;
    let props = lookup.props;
    let mask = context.s.lookup_mask;
    if mask & context.s.masks == 0 {
        // No glyph has the lookup's feature, so the pass would apply at
        // none: it ends where the pass would.
        context.buffer.idx = if gsub { 0 } else { context.buffer.len() };
        return;
    }
    let applies = |t: &Tables, info: &GlyphInfo| {
        info.mask & mask != 0 && lookup.may_have(info.glyph) && t.check_glyph_property(info, props)
    };
    // Where the pass stops by the lookup's digest, which lets through
    // glyphs no subtable covers.
    let digest_stops = |t: &Tables, info: &GlyphInfo| {
        info.mask & mask != 0
            && lookup.digest.may_have(info.glyph)
            && t.check_glyph_property(info, props)
    };
    if !reverse {
        if gsub {
            context.buffer.clear_output();
        }
        context.buffer.idx = 0;
        while context.buffer.successful {
            let start = context.buffer.idx;
            let rest = context.buffer.info.get(start..).unwrap_or(&[]);
            let mut skip = rest
                .iter()
                .position(|info| applies(&context.t, info))
                .unwrap_or(rest.len());
            if gsub && context.buffer.out_len + skip > context.buffer.max_len {
                // Copying the glyphs passes the glyph limit, which ends the
                // pass after its next stop, where it applies: that stop is
                // the first glyph the digest lets through, as the pass
                // stops at each of them, and when no subtable covers it the
                // pass ends without applying.
                skip = rest
                    .iter()
                    .position(|info| digest_stops(&context.t, info))
                    .unwrap_or(rest.len());
            }
            context.buffer.next_glyphs(skip);
            if context.buffer.idx >= context.buffer.len() {
                break;
            }
            if !context.apply_at(index, lookup) {
                context.buffer.next_glyph();
            }
        }
        if gsub {
            context.buffer.sync();
        }
    } else {
        context.buffer.idx = context.buffer.len() - 1;
        loop {
            if applies(&context.t, context.buffer.cur()) {
                context.apply_at(index, lookup);
            }
            if context.buffer.idx == 0 || !context.buffer.successful {
                break;
            }
            context.buffer.idx -= 1;
        }
        context.buffer.idx = 0;
    }
}

//! `morx` for faces without `GSUB` (`docs/design.md`, Tables), as
//! HarfBuzz's `hb-aat-layout-morx-table.hh` runs it: each chain's
//! subtables whose feature flags the chain's defaults and the run's
//! language enable, in order, each in the direction its coverage asks, its
//! state machine driven over the run within the operation budget.
//! Rearrangement, contextual, ligature, noncontextual, and insertion
//! subtables apply; deleted glyphs are removed after positioning or
//! before it.

use crate::tables::layout::Gdef;
use crate::tables::morx::{
    self, Chain, DELETED_GLYPH, Entry, Morx, StateTable, Subtable, class, coverage,
};
use crate::tables::{Result, from, slice, u16_at, u32_at};
use crate::unicode::props::GeneralCategory;

use super::accel::{APPLE, Found, Search};
use super::apply::{MAX_CONTEXT, glyph_props};
use super::buffer::{Buffer, GlyphInfo, uflag};
use super::sanitize::byte_limit;

/// The AAT feature type of language tags.
const LANGUAGE_TAG_TYPE: u16 = 39;

/// The flags of each chain of `morx` for `language`: its defaults, with
/// the language-tag features `ltag` matches applied. O(chains ×
/// features).
pub fn chain_flags(morx: &Morx, ltag: Option<&[u8]>, language: &str) -> Vec<u32> {
    morx.chains()
        .map(|chain| {
            let mut flags = chain.default_flags;
            for feature in chain.features() {
                let language_matches = feature.kind == LANGUAGE_TAG_TYPE
                    && feature.setting != 0
                    && ltag.is_some_and(|ltag| {
                        morx::ltag_matches(ltag, u32::from(feature.setting) - 1, language)
                    });
                if language_matches {
                    flags &= feature.disable;
                    flags |= feature.enable;
                }
            }
            flags
        })
        .collect()
}

/// The most subtables of a table that applies, as in HarfBuzz
/// (`HB_AAT_MAX_SUBTABLES`).
const MAX_SUBTABLES: u64 = 1024;

/// Whether `morx` applies: its chains claim no more than `MAX_SUBTABLES`
/// subtables together, and their feature records, which may overlap, take
/// fewer bytes than HarfBuzz checks of a table (`sanitize::byte_limit`).
/// O(chains).
pub fn within_limits(morx: &Morx) -> bool {
    let (mut subtables, mut feature_bytes) = (0, 0);
    for chain in morx.chains() {
        subtables += u64::from(chain.subtable_count);
        feature_bytes += 12 * chain.features().len() as u64;
    }
    subtables <= MAX_SUBTABLES && feature_bytes < byte_limit(morx.size()) as u64
}

/// What subtables read.
struct Context<'a, 'b> {
    buffer: &'b mut Buffer,
    /// The `morx` table.
    data: &'a [u8],
    gdef: Gdef<'a>,
    found: &'a Found,
    glyph_count: u16,
}

impl Context<'_, '_> {
    /// The value of `glyph` in `table`, a lookup table of a `morx`
    /// subtable, as [`morx::lookup`] finds it. The lookup table's offset
    /// keys it, as each runs to the end of `morx`, wherever it begins.
    /// O(log g) for the g glyphs or segments it lists, O(1) when the face's
    /// cache holds it.
    fn lookup(&self, table: &[u8], glyph: u16) -> Option<u16> {
        let find = || morx::lookup(table, glyph, self.glyph_count);
        let offset = (table.as_ptr() as usize).wrapping_sub(self.data.as_ptr() as usize);
        let found = self.found.search(APPLE, Search::Class, offset, glyph, || {
            find().map_or(0, |value| 0x1_0000 | u32::from(value))
        });
        (found & 0x1_0000 != 0).then_some(found as u16)
    }

    /// The class of `glyph` in `table` ([`StateTable::listed_class`]).
    /// O(as [`Context::lookup`]).
    fn listed_class(&self, table: &StateTable, glyph: u16) -> Option<u16> {
        table.listed_class(glyph, |classes| self.lookup(classes, glyph))
    }

    /// Marks `info` deleted when `glyph` is the deleted glyph, and gives
    /// it `glyph`'s `GDEF` properties: also for a deleted glyph when
    /// `both`, as replacements do, and otherwise only for others, as
    /// insertions do. O(log n) for `GDEF`'s class ranges, O(1) when the
    /// face's cache holds them.
    fn set_glyph(&self, info: &mut GlyphInfo, glyph: u16, both: bool) {
        let deleted = glyph == DELETED_GLYPH;
        if deleted {
            set_deleted(info);
        }
        if (both || !deleted) && self.gdef.has_glyph_classes() {
            info.glyph_props = glyph_props(&self.gdef, self.found, glyph);
        }
    }

    /// Replaces glyph `i` in place. O(log n).
    fn replace_inplace(&mut self, i: usize, glyph: u16) {
        let mut info = self.buffer.info[i];
        info.glyph = glyph;
        self.set_glyph(&mut info, glyph, true);
        self.buffer.info[i] = info;
    }

    /// Replaces the current glyph in the output. O(log n), or O(out_len)
    /// when the output moves to its own storage.
    fn replace_glyph(&mut self, glyph: u16) -> bool {
        let mut info = *self.buffer.cur();
        self.set_glyph(&mut info, glyph, true);
        *self.buffer.cur_mut() = info;
        self.buffer.replace_glyph(glyph)
    }

    /// Outputs `glyphs` as copies of the current glyph, or of the last
    /// output one at the end of the run. O(glyphs).
    fn output_glyphs(&mut self, glyphs: &[u16]) -> bool {
        for &glyph in glyphs {
            let at_end = self.buffer.idx == self.buffer.len();
            if at_end {
                if !self.buffer.output_glyph(glyph) {
                    return false;
                }
                let Some(&prev) = self.buffer.prev() else {
                    return false;
                };
                let mut info = prev;
                self.set_glyph(&mut info, glyph, false);
                let last = self.buffer.out_len - 1;
                self.buffer.out_info_mut()[last] = info;
            } else {
                let mut info = *self.buffer.cur();
                self.set_glyph(&mut info, glyph, false);
                *self.buffer.cur_mut() = info;
                if !self.buffer.output_glyph(glyph) {
                    return false;
                }
            }
        }
        true
    }
}

/// Marks `info` deleted: hidden, of category Cf.
fn set_deleted(info: &mut GlyphInfo) {
    info.category = GeneralCategory::Cf;
    info.combining = 0;
    info.uflags |= uflag::AAT_DELETED | uflag::HIDDEN;
}

/// Whether `info` was deleted by `morx`.
pub fn is_deleted(info: &GlyphInfo) -> bool {
    info.category == GeneralCategory::Cf && info.uflags & uflag::AAT_DELETED != 0
}

/// The most classes of a state table whose completers [`completers`]
/// finds, as in HarfBuzz.
const SET_CLASSES: usize = 512;

/// A set of a state table's first `SET_CLASSES` classes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassSet([u64; SET_CLASSES / 64]);

impl ClassSet {
    fn add(&mut self, class: u16) {
        self.0[usize::from(class) / 64] |= 1 << (class % 64);
    }

    fn contains(&self, class: u16) -> bool {
        self.0[usize::from(class) / 64] >> (class % 64) & 1 != 0
    }
}

/// The classes that complete an action in each of `morx`'s subtables, in
/// order over its chains: those with an action in a state the machine can
/// reach. `None` for a subtable that may act without a glyph of such a
/// class, at the end of the text or on a glyph its table does not list,
/// and for one without a state machine, with a malformed one, or with one
/// of more than `SET_CLASSES` classes. Subtables may share their states,
/// so the searches together read fewer bytes of them than HarfBuzz checks
/// of a table (`sanitize::byte_limit`); one that would pass that finds
/// `None`. O(the table's size).
pub fn completers(morx: &Morx) -> Vec<Option<Box<ClassSet>>> {
    let mut left = byte_limit(morx.size());
    morx.chains()
        .flat_map(|chain| chain.subtables())
        .map(|Subtable { kind, body, .. }| {
            let left = &mut left;
            let classes = match kind {
                0 => completer_classes(&Rearrangement::new(body).ok()?, left),
                1 => completer_classes(&Contextual::new(body).ok()?, left),
                2 => completer_classes(&Ligature::new(body).ok()?, left),
                5 => completer_classes(&Insertion::new(body).ok()?, left),
                _ => None,
            };
            classes.map(Box::new)
        })
        .collect()
}

/// The classes that complete an action in `machine`, as [`completers`]
/// gives them, its states' rows drawn from the `left` bytes. O(states
/// reached × classes).
fn completer_classes<'a>(machine: &impl Machine<'a>, left: &mut usize) -> Option<ClassSet> {
    let table = machine.table();
    let classes = u16::try_from(table.class_count()).ok()?;
    if usize::from(classes) > SET_CLASSES {
        return None;
    }
    let mut completers = ClassSet::default();
    // No entry leads to a state past `u16`.
    let mut reached = vec![false; table.state_count().min(1 << 16)];
    *reached.get_mut(usize::from(START_OF_TEXT))? = true;
    let mut states = vec![START_OF_TEXT];
    while let Some(state) = states.pop() {
        *left = (left.checked_sub(2 * usize::from(classes))).filter(|&left| left > 0)?;
        for class in 0..classes {
            let entry = table.entry(state, class).ok()?;
            if machine.is_actionable(&entry) {
                if matches!(class, class::END_OF_TEXT | class::OUT_OF_BOUNDS) {
                    return None;
                }
                completers.add(class);
            }
            let reached = reached.get_mut(usize::from(entry.new_state))?;
            if !*reached {
                *reached = true;
                states.push(entry.new_state);
            }
        }
    }
    Some(completers)
}

/// Applies `morx`'s chains with `flags` to the run, which is in logical
/// order; `completers` are its subtables' ([`completers`]). O(chains ×
/// subtables × n), within the operation budget.
pub fn substitute(
    morx: &Morx,
    flags: &[u32],
    completers: &[Option<Box<ClassSet>>],
    gdef: Gdef,
    found: &Found,
    glyph_count: u16,
    buffer: &mut Buffer,
) {
    let mut context = Context {
        buffer,
        data: morx.data(),
        gdef,
        found,
        glyph_count,
    };
    let backward = context.buffer.direction.is_backward();
    let mut completers = completers.iter().map(Option::as_deref);
    for (chain, &chain_flags) in morx.chains().zip(flags) {
        apply_chain(&mut context, &chain, &mut completers, chain_flags, backward);
        if !context.buffer.successful {
            return;
        }
    }
}

/// Applies the chain's enabled horizontal subtables, taking each
/// subtable's completers off `completers`. O(subtables × n).
fn apply_chain<'a>(
    context: &mut Context,
    chain: &Chain,
    completers: &mut impl Iterator<Item = Option<&'a ClassSet>>,
    flags: u32,
    backward: bool,
) {
    let mut reversed = false;
    for subtable in chain.subtables() {
        let completers = completers.next().flatten();
        if subtable.flags & flags == 0 {
            continue;
        }
        if subtable.coverage & coverage::ALL_DIRECTIONS == 0
            && subtable.coverage & coverage::VERTICAL != 0
        {
            continue;
        }
        let backwards = subtable.coverage & coverage::BACKWARDS != 0;
        let reverse = if subtable.coverage & coverage::LOGICAL != 0 {
            backwards
        } else {
            backwards != backward
        };
        if reverse != reversed {
            context.buffer.reverse();
            reversed = reverse;
        }
        // A malformed subtable is skipped.
        let _ = apply_subtable(context, &subtable, completers);
        if !context.buffer.successful {
            break;
        }
    }
    if reversed {
        context.buffer.reverse();
    }
}

/// Applies one subtable. O(n) transitions with their actions, or
/// substitutions, each with a lookup ([`Context::lookup`]).
fn apply_subtable(
    context: &mut Context,
    subtable: &Subtable,
    completers: Option<&ClassSet>,
) -> Result<()> {
    let body = subtable.body;
    match subtable.kind {
        0 => run(context, &mut Rearrangement::new(body)?, completers),
        1 => run(context, &mut Contextual::new(body)?, completers),
        2 => run(context, &mut Ligature::new(body)?, completers),
        4 => {
            noncontextual(context, body);
            Ok(())
        }
        5 => run(context, &mut Insertion::new(body)?, completers),
        _ => Ok(()),
    }
}

/// Drives `machine` over the run when one of the run's glyphs sets it off
/// from its start state and, where its `completers` are known, one
/// completes an action. O(n) lookups ([`Context::lookup`]), besides the
/// drive.
fn run<'a>(
    context: &mut Context,
    machine: &mut impl Machine<'a>,
    completers: Option<&ClassSet>,
) -> Result<()> {
    let table = machine.table();
    let sets_off = |class| {
        table.entry(START_OF_TEXT, class).is_ok_and(|entry| {
            entry.new_state != START_OF_TEXT
                || entry.flags & SET_MARK != 0
                || machine.is_actionable(&entry)
        })
    };
    let (mut set_off, mut completed) = (false, completers.is_none());
    for info in &context.buffer.info {
        let Some(class) = context.listed_class(table, info.glyph) else {
            continue;
        };
        set_off = set_off || sets_off(class);
        completed = completed || completers.is_some_and(|set| set.contains(class));
        if set_off && completed {
            return drive(context, machine);
        }
    }
    Ok(())
}

/// A subtable type's state machine and actions.
trait Machine<'a> {
    fn table(&self) -> &StateTable<'a>;
    /// Whether the machine works in place, rather than writing an output.
    fn in_place(&self) -> bool;
    fn is_actionable(&self, entry: &Entry) -> bool;
    /// Takes `entry` at the current glyph. O(the action's glyphs).
    fn transition(&mut self, context: &mut Context, entry: &Entry) -> Result<()>;
}

/// The entry flag that marks the current glyph, or pushes it as a
/// ligature's component.
const SET_MARK: u16 = 0x8000;
const DONT_ADVANCE: u16 = 0x4000;
const START_OF_TEXT: u16 = 0;

/// Drives `machine` over the run, marking glyphs unsafe to break where a
/// break would change the machine's path. O(n + epsilon transitions) with
/// their lookups ([`Context::lookup`]) and actions, within the operation
/// budget.
fn drive<'a>(context: &mut Context, machine: &mut impl Machine<'a>) -> Result<()> {
    if !machine.in_place() {
        context.buffer.clear_output();
    }
    let table = *machine.table();
    let mut state = START_OF_TEXT;
    context.buffer.idx = 0;
    let result = (|| -> Result<()> {
        while context.buffer.successful {
            let buffer = &*context.buffer;
            let class = if buffer.idx < buffer.len() {
                context
                    .listed_class(&table, buffer.cur().glyph)
                    .unwrap_or(class::OUT_OF_BOUNDS)
            } else {
                class::END_OF_TEXT
            };
            let entry = table.entry(state, class)?;
            let next_state = entry.new_state;
            // Whether a break before the current glyph is safe: no action
            // now, the same path from the start state, and no
            // end-of-text action before it.
            let safe = !machine.is_actionable(&entry)
                && (state == START_OF_TEXT
                    || (entry.flags & DONT_ADVANCE != 0 && next_state == START_OF_TEXT)
                    || {
                        let would = table.entry(START_OF_TEXT, class)?;
                        !machine.is_actionable(&would)
                            && next_state == would.new_state
                            && entry.flags & DONT_ADVANCE == would.flags & DONT_ADVANCE
                    })
                && !machine.is_actionable(&table.entry(state, class::END_OF_TEXT)?);
            let buffer = &mut *context.buffer;
            if !safe && buffer.backtrack_len() > 0 && buffer.idx < buffer.len() {
                let start = buffer.backtrack_len() - 1;
                let end = buffer.idx + 1;
                buffer.unsafe_to_break_from_outbuffer(start, end);
            }
            machine.transition(context, &entry)?;
            state = next_state;
            let buffer = &mut *context.buffer;
            if buffer.idx >= buffer.len() {
                break;
            }
            let advance = entry.flags & DONT_ADVANCE == 0;
            if advance || {
                buffer.max_ops -= 1;
                buffer.max_ops < 0
            } {
                buffer.next_glyph();
            }
        }
        Ok(())
    })();
    if !machine.in_place() {
        context.buffer.sync();
    }
    result
}

/// Type 0: reorders the glyphs between a marked first and last.
struct Rearrangement<'a> {
    table: StateTable<'a>,
    start: usize,
    end: usize,
}

impl<'a> Rearrangement<'a> {
    fn new(body: &'a [u8]) -> Result<Rearrangement<'a>> {
        Ok(Rearrangement {
            table: StateTable::parse(body, 0)?,
            start: 0,
            end: 0,
        })
    }
}

impl<'a> Machine<'a> for Rearrangement<'a> {
    fn table(&self) -> &StateTable<'a> {
        &self.table
    }

    fn in_place(&self) -> bool {
        true
    }

    fn is_actionable(&self, entry: &Entry) -> bool {
        entry.flags & 0x000F != 0
    }

    /// O(1), or O(the glyphs since the marked first one, at most 64, and
    /// those of the clusters they merge with) for one that reorders, charged
    /// as the merges are.
    fn transition(&mut self, context: &mut Context, entry: &Entry) -> Result<()> {
        let buffer = &mut *context.buffer;
        let flags = entry.flags;
        if flags & SET_MARK != 0 {
            self.start = buffer.idx;
        }
        if flags & 0x2000 != 0 {
            self.end = (buffer.idx + 1).min(buffer.len());
        }
        if flags & 0x000F == 0 || self.start >= self.end {
            return Ok(());
        }
        // The counts moved from the start and the end, 3 meaning two
        // reversed.
        const MAP: [u8; 16] = [
            0x00, 0x10, 0x01, 0x11, 0x20, 0x30, 0x02, 0x03, 0x12, 0x13, 0x21, 0x31, 0x22, 0x32,
            0x23, 0x33,
        ];
        let m = MAP[usize::from(flags & 0x000F)];
        let l = usize::from((m >> 4).min(2));
        let r = usize::from((m & 0x0F).min(2));
        let reverse_l = m >> 4 == 3;
        let reverse_r = m & 0x0F == 3;
        let (start, end) = (self.start, self.end);
        if end - start >= l + r && end - start <= MAX_CONTEXT {
            let cluster_end = (buffer.idx + 1).min(buffer.len());
            buffer.merge_clusters(start, cluster_end);
            buffer.merge_clusters(start, end);
            let info = &mut buffer.info;
            let left: Vec<GlyphInfo> = info[start..start + l].to_vec();
            let right: Vec<GlyphInfo> = info[end - r..end].to_vec();
            if l != r {
                info.copy_within(start + l..end - r, start + r);
            }
            info[start..start + r].copy_from_slice(&right);
            info[end - l..end].copy_from_slice(&left);
            if reverse_l {
                info.swap(end - 1, end - 2);
            }
            if reverse_r {
                info.swap(start, start + 1);
            }
        }
        Ok(())
    }
}

/// Type 1: substitutes the marked and the current glyph through lookups.
struct Contextual<'a> {
    table: StateTable<'a>,
    substitutions: &'a [u8],
    mark_set: bool,
    mark: usize,
}

impl<'a> Contextual<'a> {
    fn new(body: &'a [u8]) -> Result<Contextual<'a>> {
        Ok(Contextual {
            table: StateTable::parse(body, 4)?,
            substitutions: from(body, u32_at(body, 16)? as usize)?,
            mark_set: false,
            mark: 0,
        })
    }

    /// The substitute of `glyph` in substitution table `index`. O(as
    /// [`Context::lookup`]).
    fn substitute(&self, context: &Context, index: u16, glyph: u16) -> Option<u16> {
        let offset = u32_at(self.substitutions, 4 * usize::from(index)).ok()?;
        let lookup = from(self.substitutions, offset as usize).ok()?;
        context.lookup(lookup, glyph)
    }
}

impl<'a> Machine<'a> for Contextual<'a> {
    fn table(&self) -> &StateTable<'a> {
        &self.table
    }

    fn in_place(&self) -> bool {
        true
    }

    fn is_actionable(&self, entry: &Entry) -> bool {
        let mark = u16_at(entry.data, 0).unwrap_or(0xFFFF);
        let current = u16_at(entry.data, 2).unwrap_or(0xFFFF);
        mark != 0xFFFF || current != 0xFFFF
    }

    fn transition(&mut self, context: &mut Context, entry: &Entry) -> Result<()> {
        let len = context.buffer.len();
        let idx = context.buffer.idx;
        // CoreText applies neither substitution at the end of the text
        // without a mark.
        if idx == len && !self.mark_set {
            return Ok(());
        }
        let mark_index = u16_at(entry.data, 0)?;
        let current_index = u16_at(entry.data, 2)?;
        if mark_index != 0xFFFF && self.mark < len {
            let glyph = context.buffer.info[self.mark].glyph;
            if let Some(substitute) = self.substitute(context, mark_index, glyph) {
                let end = (idx + 1).min(len);
                context.buffer.unsafe_to_break(self.mark, end);
                context.replace_inplace(self.mark, substitute);
            }
        }
        if current_index != 0xFFFF {
            let at = idx.min(len - 1);
            let glyph = context.buffer.info[at].glyph;
            if let Some(substitute) = self.substitute(context, current_index, glyph) {
                context.replace_inplace(at, substitute);
            }
        }
        if entry.flags & SET_MARK != 0 {
            self.mark_set = true;
            self.mark = idx;
        }
        Ok(())
    }
}

/// Type 2: forms ligatures from the glyphs pushed on its component stack.
struct Ligature<'a> {
    table: StateTable<'a>,
    actions: &'a [u8],
    components: &'a [u8],
    ligatures: &'a [u8],
    /// The output positions of the components pushed, a ring of 64.
    stack: [usize; MAX_CONTEXT],
    length: usize,
}

impl<'a> Ligature<'a> {
    fn new(body: &'a [u8]) -> Result<Ligature<'a>> {
        Ok(Ligature {
            table: StateTable::parse(body, 2)?,
            actions: from(body, u32_at(body, 16)? as usize)?,
            components: from(body, u32_at(body, 20)? as usize)?,
            ligatures: from(body, u32_at(body, 24)? as usize)?,
            stack: [0; MAX_CONTEXT],
            length: 0,
        })
    }

    /// Runs the ligature actions from `action_index` over the component
    /// stack, up to the last one or one that reads past a table's end.
    /// O(components × the distance moved).
    fn perform(&mut self, context: &mut Context, mut action_index: usize) {
        let end = context.buffer.out_len;
        if self.length == 0 || context.buffer.idx >= context.buffer.len() {
            return;
        }
        let mut cursor = self.length;
        let mut ligature_index: u32 = 0;
        loop {
            if cursor == 0 {
                // Stack underflow clears the stack.
                self.length = 0;
                break;
            }
            cursor -= 1;
            if !context.buffer.move_to(self.stack[cursor % MAX_CONTEXT]) {
                return;
            }
            let Ok(action) = u32_at(self.actions, 4 * action_index) else {
                break;
            };
            let mut offset = action & 0x3FFF_FFFF;
            if offset & 0x2000_0000 != 0 {
                offset |= 0xC000_0000;
            }
            let component = (u32::from(context.buffer.cur().glyph)).wrapping_add(offset);
            let Ok(component) = u16_at(self.components, 2 * component as usize) else {
                break;
            };
            ligature_index = ligature_index.wrapping_add(u32::from(component));
            if action & 0xC000_0000 != 0 {
                let Ok(ligature) = u16_at(self.ligatures, 2 * ligature_index as usize) else {
                    break;
                };
                if !context.replace_glyph(ligature) {
                    return;
                }
                let ligature_end = self.stack[(self.length - 1) % MAX_CONTEXT] + 1;
                // Delete the components after this one.
                while self.length - 1 > cursor {
                    self.length -= 1;
                    if !context
                        .buffer
                        .move_to(self.stack[self.length % MAX_CONTEXT])
                    {
                        return;
                    }
                    if !context.replace_glyph(DELETED_GLYPH) {
                        return;
                    }
                }
                if !context.buffer.move_to(ligature_end) {
                    return;
                }
                let start = self.stack[cursor % MAX_CONTEXT];
                let out_len = context.buffer.out_len;
                context.buffer.merge_out_clusters(start, out_len);
            }
            action_index += 1;
            if action & 0x8000_0000 != 0 {
                break;
            }
        }
        context.buffer.move_to(end);
    }
}

impl<'a> Machine<'a> for Ligature<'a> {
    fn table(&self) -> &StateTable<'a> {
        &self.table
    }

    fn in_place(&self) -> bool {
        false
    }

    fn is_actionable(&self, entry: &Entry) -> bool {
        entry.flags & 0x2000 != 0
    }

    fn transition(&mut self, context: &mut Context, entry: &Entry) -> Result<()> {
        if entry.flags & SET_MARK != 0 {
            let out_len = context.buffer.out_len;
            // Never push the same position twice, as after DontAdvance.
            if self.length > 0 && self.stack[(self.length - 1) % MAX_CONTEXT] == out_len {
                self.length -= 1;
            }
            self.stack[self.length % MAX_CONTEXT] = out_len;
            self.length += 1;
        }
        if entry.flags & 0x2000 != 0 {
            self.perform(context, usize::from(u16_at(entry.data, 0)?));
        }
        Ok(())
    }
}

/// Type 5: inserts glyphs at the marked and the current glyph.
struct Insertion<'a> {
    table: StateTable<'a>,
    glyphs: &'a [u8],
    mark: usize,
}

impl<'a> Insertion<'a> {
    fn new(body: &'a [u8]) -> Result<Insertion<'a>> {
        Ok(Insertion {
            table: StateTable::parse(body, 4)?,
            glyphs: from(body, u32_at(body, 16)? as usize)?,
            mark: 0,
        })
    }

    /// The `count` glyphs of the insertion list from `start`, none when
    /// the list ends before them. O(count).
    fn list(&self, start: u16, count: u16) -> Vec<u16> {
        slice(self.glyphs, 2 * usize::from(start), 2 * usize::from(count))
            .unwrap_or_default()
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect()
    }

    /// Inserts `glyphs` before or after the current glyph. O(glyphs).
    fn insert(context: &mut Context, glyphs: &[u16], before: bool) -> bool {
        let inside = context.buffer.idx < context.buffer.len();
        if inside && !before && !context.buffer.copy_glyph() {
            return false;
        }
        if !context.output_glyphs(glyphs) {
            return false;
        }
        if inside && !before {
            context.buffer.skip_glyph();
        }
        true
    }
}

impl<'a> Machine<'a> for Insertion<'a> {
    fn table(&self) -> &StateTable<'a> {
        &self.table
    }

    fn in_place(&self) -> bool {
        false
    }

    fn is_actionable(&self, entry: &Entry) -> bool {
        let current = u16_at(entry.data, 0).unwrap_or(0xFFFF);
        let marked = u16_at(entry.data, 2).unwrap_or(0xFFFF);
        entry.flags & 0x03FF != 0 && (current != 0xFFFF || marked != 0xFFFF)
    }

    fn transition(&mut self, context: &mut Context, entry: &Entry) -> Result<()> {
        let current = u16_at(entry.data, 0)?;
        let marked = u16_at(entry.data, 2)?;
        let flags = entry.flags;
        if current == 0xFFFF && marked == 0xFFFF {
            if flags & SET_MARK != 0 {
                self.mark = context.buffer.out_len;
            }
            return Ok(());
        }
        let mark_location = context.buffer.out_len;
        if marked != 0xFFFF {
            let count = flags & 0x001F;
            context.buffer.max_ops -= i64::from(count);
            if context.buffer.max_ops <= 0 {
                return Ok(());
            }
            let glyphs = self.list(marked, count);
            let end = context.buffer.out_len;
            if !context.buffer.move_to(self.mark) {
                return Ok(());
            }
            if !Insertion::insert(context, &glyphs, flags & 0x0400 != 0) {
                return Ok(());
            }
            if !context.buffer.move_to(end + glyphs.len()) {
                return Ok(());
            }
            let finish = (context.buffer.idx + 1).min(context.buffer.len());
            context
                .buffer
                .unsafe_to_break_from_outbuffer(self.mark, finish);
        }
        if flags & SET_MARK != 0 {
            self.mark = mark_location;
        }
        if current != 0xFFFF {
            let count = (flags & 0x03E0) >> 5;
            context.buffer.max_ops -= i64::from(count);
            if context.buffer.max_ops <= 0 {
                return Ok(());
            }
            let glyphs = self.list(current, count);
            let end = context.buffer.out_len;
            if !Insertion::insert(context, &glyphs, flags & 0x0800 != 0) {
                return Ok(());
            }
            // Without DontAdvance the inserted glyphs are passed over.
            let to = if flags & DONT_ADVANCE != 0 {
                end
            } else {
                end + glyphs.len()
            };
            context.buffer.move_to(to);
        }
        Ok(())
    }
}

/// Type 4: substitutes every glyph through one lookup. O(n) lookups
/// ([`Context::lookup`]).
fn noncontextual(context: &mut Context, body: &[u8]) {
    for i in 0..context.buffer.len() {
        let glyph = context.buffer.info[i].glyph;
        if let Some(substitute) = context.lookup(body, glyph) {
            context.replace_inplace(i, substitute);
        }
    }
}

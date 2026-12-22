//! The shaping buffer (`docs/design.md`, Shaping): the run's glyphs
//! with their clusters, masks, and properties, an output side that
//! substitutions write to, and positions, as HarfBuzz's `hb_buffer_t`
//! keeps them.
//!
//! Substitutions read glyphs at `idx` and write them to the output, which
//! shares the input's storage until an operation would write past `idx`,
//! when it moves to its own; `sync` makes the output the new input.
//! Clusters stay monotone over graphemes (HarfBuzz's default
//! `MONOTONE_GRAPHEMES` level): a merge gives every glyph of the merged
//! range the smallest cluster. Every operation charges the run's operation
//! budget where HarfBuzz charges `max_ops`; past it `successful` clears and
//! no further lookup applies.

use std::collections::BinaryHeap;

use crate::unicode::props::GeneralCategory;

/// Glyph flags in a glyph's mask: a break or a split of the text at this
/// glyph's cluster start may shape differently.
pub const UNSAFE_TO_BREAK: u32 = 0x1;
pub const UNSAFE_TO_CONCAT: u32 = 0x2;
/// The bits of the mask that hold glyph flags; feature bits start above
/// them.
pub const GLYPH_FLAGS: u32 = 0x7;

/// Unicode property flags of a glyph's character.
pub mod uflag {
    /// `Default_Ignorable_Code_Point`, as HarfBuzz narrows it.
    pub const IGNORABLE: u16 = 0x01;
    /// Mongolian free variation selectors, tags, and CGJ: hidden, yet not
    /// skipped while matching `GSUB`.
    pub const HIDDEN: u16 = 0x02;
    /// Continues the grapheme of the glyph before.
    pub const CONTINUATION: u16 = 0x04;
    pub const ZWJ: u16 = 0x08;
    pub const ZWNJ: u16 = 0x10;
    /// A variation selector that did not select a glyph through `cmap`.
    pub const VARIATION_SELECTOR: u16 = 0x20;
    /// A glyph `morx` deleted.
    pub const AAT_DELETED: u16 = 0x40;
}

/// Glyph properties: the `GDEF` class bits, which match the lookup flags'
/// ignore bits, and what substitution did.
pub mod gprops {
    pub const BASE_GLYPH: u16 = 0x02;
    pub const LIGATURE: u16 = 0x04;
    pub const MARK: u16 = 0x08;
    pub const CLASS_MASK: u16 = 0x0E;
    pub const SUBSTITUTED: u16 = 0x10;
    pub const LIGATED: u16 = 0x20;
    pub const MULTIPLIED: u16 = 0x40;
    pub const PRESERVE: u16 = SUBSTITUTED | LIGATED | MULTIPLIED;
}

/// Scratch flags of the whole run.
pub mod scratch {
    pub const HAS_DEFAULT_IGNORABLES: u32 = 0x01;
    pub const HAS_SPACE_FALLBACK: u32 = 0x02;
    pub const HAS_GPOS_ATTACHMENT: u32 = 0x04;
    pub const HAS_CGJ: u32 = 0x08;
    pub const HAS_CONTINUATIONS: u32 = 0x10;
    pub const HAS_FRACTION_SLASH: u32 = 0x20;
    pub const HAS_VARIATION_SELECTOR_FALLBACK: u32 = 0x40;
    /// `stch` decomposed a glyph, which the Arabic shaper stretches.
    pub const HAS_STCH: u32 = 0x80;
}

/// One glyph of the run and what shaping knows of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphInfo {
    /// The character the glyph came from; ligatures and decompositions
    /// keep the first one's.
    pub codepoint: u32,
    pub glyph: u16,
    /// Feature bits and glyph flags.
    pub mask: u32,
    /// The byte offset of the cluster's first character in the text.
    pub cluster: u32,
    pub category: GeneralCategory,
    /// [`uflag`] bits.
    pub uflags: u16,
    /// The modified combining class of a mark, or the space fallback kind
    /// of a space.
    pub combining: u8,
    /// [`gprops`] bits and, for marks, the attachment class above them.
    pub glyph_props: u16,
    /// Ligature ID (3 bits), whether it is a ligature, and its component
    /// count or component index (4 bits), as HarfBuzz packs them.
    pub lig_props: u8,
    /// The syllable's serial (high 4 bits) and kind (low 4 bits), for
    /// the syllabic shapers; 0 outside them.
    pub syllable: u8,
    /// A value of the script shaper's own: the Hangul jamo feature, the
    /// joining form or `stch` glyph kind of the Arabic shaper, the Indic
    /// shaper's syllabic category, or the Universal Shaping Engine's
    /// class.
    pub shaper: u8,
    /// A second value of the script shaper's own: the Indic shaper's
    /// position class, or the Universal Shaping Engine's reordering
    /// flags.
    pub shaper_position: u8,
}

impl GlyphInfo {
    /// A glyph for `codepoint` at `cluster`, before its properties are
    /// set.
    pub fn new(codepoint: u32, cluster: u32) -> GlyphInfo {
        GlyphInfo {
            codepoint,
            glyph: 0,
            mask: 0,
            cluster,
            category: GeneralCategory::Cn,
            uflags: 0,
            combining: 0,
            glyph_props: 0,
            lig_props: 0,
            syllable: 0,
            shaper: 0,
            shaper_position: 0,
        }
    }

    pub fn is_mark_category(&self) -> bool {
        matches!(
            self.category,
            GeneralCategory::Mn | GeneralCategory::Mc | GeneralCategory::Me
        )
    }

    /// The modified combining class, 0 for a character that is not a
    /// mark.
    pub fn combining_class(&self) -> u8 {
        if self.is_mark_category() {
            self.combining
        } else {
            0
        }
    }

    pub fn is_default_ignorable(&self) -> bool {
        self.uflags & uflag::IGNORABLE != 0 && self.glyph_props & gprops::SUBSTITUTED == 0
    }

    pub fn is_hidden(&self) -> bool {
        self.uflags & uflag::HIDDEN != 0
    }

    pub fn is_continuation(&self) -> bool {
        self.uflags & uflag::CONTINUATION != 0
    }

    pub fn is_zwj(&self) -> bool {
        self.category == GeneralCategory::Cf && self.uflags & uflag::ZWJ != 0
    }

    pub fn is_zwnj(&self) -> bool {
        self.category == GeneralCategory::Cf && self.uflags & uflag::ZWNJ != 0
    }

    pub fn is_base_glyph(&self) -> bool {
        self.glyph_props & gprops::BASE_GLYPH != 0
    }

    pub fn is_ligature(&self) -> bool {
        self.glyph_props & gprops::LIGATURE != 0
    }

    pub fn is_mark(&self) -> bool {
        self.glyph_props & gprops::MARK != 0
    }

    pub fn substituted(&self) -> bool {
        self.glyph_props & gprops::SUBSTITUTED != 0
    }

    pub fn ligated(&self) -> bool {
        self.glyph_props & gprops::LIGATED != 0
    }

    pub fn multiplied(&self) -> bool {
        self.glyph_props & gprops::MULTIPLIED != 0
    }

    pub fn lig_id(&self) -> u8 {
        self.lig_props >> 5
    }

    fn ligated_internal(&self) -> bool {
        self.lig_props & 0x10 != 0
    }

    /// The ligature component a mark belongs to, 0 for a ligature itself.
    pub fn lig_comp(&self) -> u8 {
        if self.ligated_internal() {
            0
        } else {
            self.lig_props & 0x0F
        }
    }

    /// The components of a ligature, 1 for any other glyph.
    pub fn lig_num_comps(&self) -> u8 {
        if self.is_ligature() && self.ligated_internal() {
            self.lig_props & 0x0F
        } else {
            1
        }
    }

    /// The components this glyph adds to a ligature that takes it: none
    /// for the later pieces of a multiple substitution, which belong to
    /// the first piece's component, as HarfBuzz counts them.
    pub fn lig_num_comps_in_ligation(&self) -> u8 {
        if self.multiplied() && self.lig_comp() != 0 {
            0
        } else {
            self.lig_num_comps()
        }
    }

    pub fn set_lig_props_for_ligature(&mut self, id: u8, components: u8) {
        self.lig_props = id << 5 | 0x10 | (components & 0x0F);
    }

    pub fn set_lig_props_for_mark(&mut self, id: u8, component: u8) {
        self.lig_props = id << 5 | (component & 0x0F);
    }
}

/// A glyph's position in font units: its advance, its offset from the
/// pen, and, while `GPOS` runs, the glyph it attaches to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Position {
    pub x_advance: i32,
    pub y_advance: i32,
    pub x_offset: i32,
    pub y_offset: i32,
    /// The distance to the glyph this one attaches to, 0 for none.
    pub attach_chain: i16,
    pub attach_type: u8,
}

/// The glyphs skipped in one search that count as one operation.
pub const SKIPPED_PER_OPERATION: usize = 32;

/// The most values that a chained rule alone in its subtable matches
/// uncharged. The longest of the 173.258 context rules in 1.758 font files
/// has 15.
const LONE_RULE: usize = 16;

/// Attachment types of [`Position::attach_type`].
pub const ATTACH_MARK: u8 = 1;
pub const ATTACH_CURSIVE: u8 = 2;

/// A value for the `mask` bits of the masks of the glyphs whose clusters lie
/// in `start..end`.
#[derive(Clone, Copy, Debug)]
pub struct RangeMask {
    pub value: u32,
    pub mask: u32,
    pub start: u32,
    pub end: u32,
}

/// The run's direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Direction {
    #[default]
    LeftToRight,
    RightToLeft,
}

impl Direction {
    pub fn is_backward(self) -> bool {
        self == Direction::RightToLeft
    }

    pub fn reverse(self) -> Direction {
        match self {
            Direction::LeftToRight => Direction::RightToLeft,
            Direction::RightToLeft => Direction::LeftToRight,
        }
    }
}

/// The last cluster of glyphs written one after another, as merges lower
/// it: its glyphs take the cluster once, when it ends, so the merges of n
/// glyphs whose clusters descend, as in a right-to-left run of a
/// left-to-right script, take O(n) and not O(n²).
#[derive(Default)]
pub struct LastCluster {
    /// Its first glyph.
    pub start: usize,
    pub cluster: u32,
    /// The glyphs yet to take the cluster, and the glyph flags they take
    /// with it.
    merged: std::ops::Range<usize>,
    mask: u32,
}

impl LastCluster {
    /// Adds glyph `at` of `infos`, the next written, of `cluster`: a
    /// cluster of its own, which ends the last, when that is another. O(1)
    /// amortised over the glyphs.
    pub fn push(&mut self, infos: &mut [GlyphInfo], at: usize, cluster: u32) {
        if at == 0 || cluster != self.cluster {
            self.write(infos);
            self.start = at;
            self.cluster = cluster;
        }
    }

    /// Merges the glyphs up to `end` of `infos`, the last cluster's and
    /// any written after it, into `cluster`, which is no higher than the
    /// last: those it changes are to take the glyph flags of `mask`. O(1),
    /// besides the glyphs of a cluster before it that it joins.
    pub fn lower(&mut self, infos: &[GlyphInfo], end: usize, cluster: u32, mask: u32) {
        self.merged = self.start..end;
        self.cluster = cluster;
        self.mask = mask;
        while self.start > 0 && infos[self.start - 1].cluster == cluster {
            self.start -= 1;
        }
    }

    /// Gives the last cluster's glyphs in `infos` what they are yet to
    /// take, as whoever writes them does at the end. O(those glyphs).
    pub fn write(&mut self, infos: &mut [GlyphInfo]) {
        for info in &mut infos[std::mem::take(&mut self.merged)] {
            Buffer::set_cluster(info, self.cluster, self.mask);
        }
    }
}

/// The glyphs being shaped.
#[derive(Debug, Default)]
pub struct Buffer {
    pub info: Vec<GlyphInfo>,
    pub pos: Vec<Position>,
    /// The output while it has its own storage; empty while it shares the
    /// input's.
    out: Vec<GlyphInfo>,
    separate: bool,
    pub have_output: bool,
    pub idx: usize,
    pub out_len: usize,
    pub successful: bool,
    /// The operations left of the run's budget.
    pub max_ops: i64,
    /// The most glyphs the run may grow to.
    pub max_len: usize,
    pub direction: Direction,
    /// [`scratch`] bits.
    pub scratch: u32,
    serial: u8,
    /// The state of the `rand` feature's generator.
    pub random_state: u32,
}

impl Buffer {
    /// An empty buffer for a run of `input` characters, with HarfBuzz's
    /// limits: at most max(512 × input, 65.536) glyphs and max(65.536 ×
    /// input, 524.288) operations, the latter at most 2³⁰ − 1. O(1).
    pub fn new(input: usize, direction: Direction) -> Buffer {
        Buffer {
            successful: true,
            max_len: input.saturating_mul(512).max(65_536),
            max_ops: input.saturating_mul(65_536).clamp(524_288, 0x3FFF_FFFF) as i64,
            direction,
            random_state: 1,
            ..Buffer::default()
        }
    }

    pub fn len(&self) -> usize {
        self.info.len()
    }

    pub fn is_empty(&self) -> bool {
        self.info.is_empty()
    }

    /// Charges `count` operations; past the budget the run stops.
    pub fn charge(&mut self, count: usize) {
        self.max_ops -= count as i64;
        if self.max_ops < 0 {
            self.successful = false;
        }
    }

    /// Charges for `count` glyphs a matcher skipped in one search: an
    /// operation for each full [`SKIPPED_PER_OPERATION`] of them, as
    /// HarfBuzz does. O(1).
    pub fn charge_skipped(&mut self, count: usize) {
        self.charge(count / SKIPPED_PER_OPERATION);
    }

    /// Charges for matching a chained rule that is alone in its subtable
    /// against its `count` values: one operation each when they are more
    /// than `LONE_RULE`, which HarfBuzz does not charge. O(1).
    pub fn charge_lone_rule(&mut self, count: usize) {
        if count > LONE_RULE {
            self.charge(count);
        }
    }

    pub fn cur(&self) -> &GlyphInfo {
        &self.info[self.idx]
    }

    pub fn cur_mut(&mut self) -> &mut GlyphInfo {
        &mut self.info[self.idx]
    }

    /// The output glyphs so far.
    pub fn out_info(&self) -> &[GlyphInfo] {
        if self.separate {
            &self.out[..self.out_len]
        } else {
            &self.info[..self.out_len]
        }
    }

    pub fn out_info_mut(&mut self) -> &mut [GlyphInfo] {
        if self.separate {
            &mut self.out[..self.out_len]
        } else {
            &mut self.info[..self.out_len]
        }
    }

    /// The last output glyph, or the first input one before any output;
    /// `None` for an empty run.
    pub fn prev(&self) -> Option<&GlyphInfo> {
        self.out_info().last().or(self.info.first())
    }

    /// The glyphs before `idx` that context matching looks back over.
    pub fn backtrack_len(&self) -> usize {
        if self.have_output {
            self.out_len
        } else {
            self.idx
        }
    }

    pub fn lookahead_len(&self) -> usize {
        self.len() - self.idx
    }

    /// A ligature ID: the next of a 3-bit serial, never 0. O(1).
    pub fn allocate_lig_id(&mut self) -> u8 {
        loop {
            self.serial = self.serial.wrapping_add(1);
            if self.serial == 0 {
                self.serial = 1;
            }
            let id = self.serial & 0x07;
            if id != 0 {
                return id;
            }
        }
    }

    /// Starts writing an output. O(1).
    pub fn clear_output(&mut self) {
        self.have_output = true;
        self.idx = 0;
        self.out_len = 0;
        self.separate = false;
        self.out.clear();
    }

    /// Zeroes the positions, one per glyph. O(n).
    pub fn clear_positions(&mut self) {
        self.have_output = false;
        self.out_len = 0;
        self.pos.clear();
        self.pos.resize(self.info.len(), Position::default());
    }

    /// Makes the output the input: the input left after `idx` is copied
    /// first, so a run stopped by its limits keeps the glyphs it had not
    /// reached. O(n) when the output has its own storage, else O(1)
    /// besides the copy.
    pub fn sync(&mut self) {
        debug_assert!(self.have_output);
        let rest = self.len() - self.idx;
        self.next_glyphs(rest);
        if self.separate {
            std::mem::swap(&mut self.info, &mut self.out);
            self.out.clear();
        } else {
            self.info.truncate(self.out_len);
        }
        self.have_output = false;
        self.separate = false;
        self.out_len = 0;
        self.idx = 0;
    }

    /// Ensures the output can take `num_out` glyphs for `num_in` input
    /// ones, moving it to its own storage when it would pass `idx`;
    /// false past the run's length limit. O(out_len) when it moves.
    fn make_room_for(&mut self, num_in: usize, num_out: usize) -> bool {
        if self.out_len + num_out > self.max_len {
            self.successful = false;
            return false;
        }
        if !self.separate && self.out_len + num_out > self.idx + num_in {
            self.out.clear();
            self.out.extend_from_slice(&self.info[..self.out_len]);
            self.separate = true;
        }
        true
    }

    /// Writes `info` to the output at `out_len`. O(1).
    fn put(&mut self, info: GlyphInfo) {
        if self.separate {
            self.out.truncate(self.out_len);
            self.out.push(info);
        } else {
            self.info[self.out_len] = info;
        }
        self.out_len += 1;
    }

    /// Copies the glyph at `idx` to the output and moves past it. O(1).
    pub fn next_glyph(&mut self) {
        if self.have_output {
            let info = self.info[self.idx];
            self.check_length(1);
            if self.separate || self.out_len != self.idx {
                self.put(info);
            } else {
                self.out_len += 1;
            }
        }
        self.idx += 1;
    }

    /// Copies `n` glyphs from `idx` to the output. O(n).
    pub fn next_glyphs(&mut self, n: usize) {
        if self.have_output {
            self.check_length(n);
            if self.separate {
                self.out.truncate(self.out_len);
                self.out
                    .extend_from_slice(&self.info[self.idx..self.idx + n]);
            } else if self.out_len != self.idx {
                self.info.copy_within(self.idx..self.idx + n, self.out_len);
            }
            self.out_len += n;
        }
        self.idx += n;
    }

    /// Stops the run once copying `n` more glyphs would take the output
    /// past the run's length limit. The glyphs are still copied, so none
    /// is lost, and no further lookup applies, so the run ends at most one
    /// pass's input past the limit.
    fn check_length(&mut self, n: usize) {
        if self.out_len + n > self.max_len {
            self.successful = false;
        }
    }

    /// Moves past the glyph at `idx` without output. O(1).
    pub fn skip_glyph(&mut self) {
        self.idx += 1;
    }

    /// Replaces `num_in` glyphs at `idx` with one glyph each of `glyphs`,
    /// all copies of the first, their clusters merged. O(num_in +
    /// glyphs).
    pub fn replace_glyphs(&mut self, num_in: usize, glyphs: &[u16]) -> bool {
        if !self.make_room_for(num_in, glyphs.len()) {
            return false;
        }
        self.merge_clusters(self.idx, self.idx + num_in);
        let orig = match self.info.get(self.idx).or(self.prev()) {
            Some(&info) => info,
            None => return false,
        };
        let at = self.idx;
        // In place, the output never passes the input it reads.
        for &glyph in glyphs {
            let mut info = orig;
            info.glyph = glyph;
            self.put(info);
        }
        self.idx = at + num_in;
        true
    }

    /// As [`Buffer::replace_glyphs`], replacing characters before glyphs
    /// are mapped. O(num_in + chars).
    pub fn replace_chars(&mut self, num_in: usize, chars: &[u32]) -> bool {
        if !self.make_room_for(num_in, chars.len()) {
            return false;
        }
        self.merge_clusters(self.idx, self.idx + num_in);
        let orig = match self.info.get(self.idx).or(self.prev()) {
            Some(&info) => info,
            None => return false,
        };
        let at = self.idx;
        for &codepoint in chars {
            let mut info = orig;
            info.codepoint = codepoint;
            self.put(info);
        }
        self.idx = at + num_in;
        true
    }

    /// Replaces the glyph at `idx`. O(1), or O(out_len) when the output
    /// moves to its own storage.
    pub fn replace_glyph(&mut self, glyph: u16) -> bool {
        self.replace_glyphs(1, &[glyph])
    }

    /// Outputs a copy of the glyph at `idx` as `glyph`, without moving
    /// past it. O(1).
    pub fn output_glyph(&mut self, glyph: u16) -> bool {
        self.replace_glyphs(0, &[glyph])
    }

    /// Outputs `info`. O(1).
    pub fn output_info(&mut self, info: GlyphInfo) -> bool {
        if !self.make_room_for(0, 1) {
            return false;
        }
        self.put(info);
        true
    }

    /// Outputs a copy of the glyph at `idx` without moving past it. O(1).
    pub fn copy_glyph(&mut self) -> bool {
        let info = self.info[self.idx];
        self.output_info(info)
    }

    /// Moves the input position so `i` glyphs are output, copying input
    /// forward or rewinding output into the input. O(distance), and O(the
    /// glyphs left in the input) more when the rewound ones find no room
    /// before them, all charged.
    pub fn move_to(&mut self, i: usize) -> bool {
        if !self.have_output {
            self.idx = i;
            return true;
        }
        if !self.successful {
            return false;
        }
        if self.out_len < i {
            let count = i - self.out_len;
            if !self.make_room_for(count, count) {
                return false;
            }
            self.charge(count);
            if !self.successful {
                return false;
            }
            self.next_glyphs(count);
        } else if self.out_len > i {
            let count = self.out_len - i;
            if self.idx < count {
                // Make room in the input before idx.
                let shift = count - self.idx;
                self.charge(self.len() - self.idx);
                if !self.successful || self.len() + shift > self.max_len {
                    self.successful = false;
                    return false;
                }
                let filler = self
                    .info
                    .get(self.idx)
                    .copied()
                    .unwrap_or(GlyphInfo::new(0, 0));
                self.info
                    .splice(self.idx..self.idx, std::iter::repeat_n(filler, shift));
                self.idx += shift;
            }
            self.charge(count);
            if !self.successful {
                return false;
            }
            self.idx -= count;
            self.out_len -= count;
            if self.separate {
                let (idx, out_len) = (self.idx, self.out_len);
                self.info[idx..idx + count].copy_from_slice(&self.out[out_len..out_len + count]);
                self.out.truncate(out_len);
            } else {
                self.info
                    .copy_within(self.out_len..self.out_len + count, self.idx);
            }
        }
        true
    }

    /// Gives `info` `cluster`, clearing its glyph flags when the cluster
    /// changes and taking those of `mask`.
    pub(super) fn set_cluster(info: &mut GlyphInfo, cluster: u32, mask: u32) {
        if info.cluster != cluster {
            info.mask = (info.mask & !GLYPH_FLAGS) | (mask & GLYPH_FLAGS);
        }
        info.cluster = cluster;
    }

    /// Merges the clusters of input glyphs `start..end`, extended over
    /// the glyphs that share their first and last clusters, and into the
    /// output when the range starts at `idx`. O(the glyphs so covered), all
    /// charged, so that merges that each reach back over the last take
    /// O(n²) for n glyphs, up to the budget, as in HarfBuzz.
    pub fn merge_clusters(&mut self, start: usize, end: usize) {
        if end.saturating_sub(start) < 2 || !self.successful {
            return;
        }
        let (mut start, mut end) = (start, end);
        let cluster = self.info[start..end]
            .iter()
            .map(|info| info.cluster)
            .min()
            .expect("a range of two");
        if cluster != self.info[end - 1].cluster {
            while end < self.len() && self.info[end - 1].cluster == self.info[end].cluster {
                end += 1;
            }
        }
        if cluster != self.info[start].cluster {
            while self.idx < start && self.info[start - 1].cluster == self.info[start].cluster {
                start -= 1;
            }
        }
        let mut j = self.out_len;
        if self.idx == start && self.info[start].cluster != cluster {
            let old = self.info[start].cluster;
            let out = self.out_info_mut();
            while j > 0 && out[j - 1].cluster == old {
                Self::set_cluster(&mut out[j - 1], cluster, 0);
                j -= 1;
            }
        }
        self.charge(end - start + (self.out_len - j));
        for info in &mut self.info[start..end] {
            Self::set_cluster(info, cluster, 0);
        }
    }

    /// Merges the clusters of output glyphs `start..end`, extended as
    /// [`Buffer::merge_clusters`] extends, and into the input when the
    /// range ends the output. O(the glyphs so covered), charged as there.
    pub fn merge_out_clusters(&mut self, start: usize, end: usize) {
        if end.saturating_sub(start) < 2 || !self.successful {
            return;
        }
        let (mut start, mut end) = (start, end);
        let out_len = self.out_len;
        let idx = self.idx;
        let cluster = self.out_info()[start..end]
            .iter()
            .map(|info| info.cluster)
            .min()
            .expect("a range of two");
        {
            let out = self.out_info();
            if cluster != out[start].cluster {
                while start > 0 && out[start - 1].cluster == out[start].cluster {
                    start -= 1;
                }
            }
            if cluster != out[end - 1].cluster {
                while end < out_len && out[end - 1].cluster == out[end].cluster {
                    end += 1;
                }
            }
        }
        let mut j = idx;
        if end == out_len {
            let last = self.out_info()[end - 1].cluster;
            while j < self.len() && self.info[j].cluster == last {
                Self::set_cluster(&mut self.info[j], cluster, 0);
                j += 1;
            }
        }
        self.charge(end - start + (j - idx));
        for info in &mut self.out_info_mut()[start..end] {
            Self::set_cluster(info, cluster, 0);
        }
    }

    /// Deletes the glyph at `idx`, merging its cluster into a neighbor's
    /// when it would vanish. O(cluster).
    pub fn delete_glyph(&mut self) {
        let cluster = self.info[self.idx].cluster;
        let survives = (self.idx + 1 < self.len() && cluster == self.info[self.idx + 1].cluster)
            || (self.out_len > 0 && cluster == self.out_info()[self.out_len - 1].cluster);
        if !survives {
            if self.out_len > 0 {
                let last = self.out_info()[self.out_len - 1].cluster;
                if cluster < last && self.successful {
                    let mask = self.info[self.idx].mask;
                    let out = self.out_info_mut();
                    let mut i = out.len();
                    while i > 0 && out[i - 1].cluster == last {
                        Self::set_cluster(&mut out[i - 1], cluster, mask);
                        i -= 1;
                    }
                    let walked = self.out_len - i;
                    self.charge(walked);
                }
            } else if self.idx + 1 < self.len() {
                self.merge_clusters(self.idx, self.idx + 2);
            }
        }
        self.skip_glyph();
    }

    /// Deletes the glyphs `filter` selects, in place with their positions,
    /// merging clusters as [`Buffer::delete_glyph`] does and charging the
    /// glyphs of each merge. O(n) for clusters in order, as shaping keeps
    /// them.
    pub fn delete_glyphs_inplace(&mut self, filter: impl Fn(&GlyphInfo) -> bool) {
        let count = self.len();
        let mut j = 0;
        let mut last = LastCluster::default();
        for i in 0..count {
            let cluster = self.info[i].cluster;
            if filter(&self.info[i]) {
                if i + 1 < count && cluster == self.info[i + 1].cluster {
                    continue;
                }
                if j > 0 {
                    if cluster < last.cluster && self.successful {
                        self.charge(j - last.start);
                        last.lower(&self.info, j, cluster, self.info[i].mask);
                    }
                    continue;
                }
                if i + 1 < count {
                    // As merge_clusters from i, without the output.
                    let next = self.info[i + 1].cluster;
                    let merged = cluster.min(next);
                    let mut end = i + 2;
                    if merged != next {
                        while end < count && self.info[end - 1].cluster == self.info[end].cluster {
                            end += 1;
                        }
                    }
                    for info in &mut self.info[i..end] {
                        Self::set_cluster(info, merged, 0);
                    }
                }
                continue;
            }
            if j != i {
                self.info[j] = self.info[i];
                if !self.pos.is_empty() {
                    self.pos[j] = self.pos[i];
                }
            }
            last.push(&mut self.info, j, cluster);
            j += 1;
        }
        last.write(&mut self.info);
        self.info.truncate(j);
        if !self.pos.is_empty() {
            self.pos.truncate(j);
        }
    }

    /// Sets `flags` on the glyphs `start..end` of `infos` whose cluster is
    /// not `cluster`, the smallest, as HarfBuzz's monotone clusters do.
    /// O(range).
    fn set_glyph_flags(infos: &mut [GlyphInfo], cluster: u32, flags: u32) {
        let (Some(first), Some(last)) = (infos.first(), infos.last()) else {
            return;
        };
        let (first, last) = (first.cluster, last.cluster);
        if cluster != first && cluster != last {
            for info in infos.iter_mut().filter(|info| info.cluster != cluster) {
                info.mask |= flags;
            }
        } else if cluster == first {
            for info in infos.iter_mut().rev() {
                if info.cluster == first {
                    break;
                }
                info.mask |= flags;
            }
        } else {
            for info in infos.iter_mut() {
                if info.cluster == last {
                    break;
                }
                info.mask |= flags;
            }
        }
    }

    /// Marks glyphs `start..end` of the input unsafe to break, except
    /// those of the smallest cluster: a break inside the range would
    /// reshape. Ranges over 255 glyphs are not marked, as in HarfBuzz.
    /// O(range).
    pub fn unsafe_to_break(&mut self, start: usize, end: usize) {
        if end.saturating_sub(start) <= 255 {
            self.set_unsafe_to_break(start, end);
        }
    }

    /// Marks the whole run unsafe to break, however long, except its
    /// smallest cluster. O(n).
    pub fn all_unsafe_to_break(&mut self) {
        self.set_unsafe_to_break(0, self.len());
    }

    /// Marks glyphs `start..end` of the input unsafe to break, except
    /// those of the smallest cluster. O(range).
    fn set_unsafe_to_break(&mut self, start: usize, end: usize) {
        let end = end.min(self.len());
        if end < start + 2 {
            return;
        }
        let infos = &self.info[start..end];
        let cluster = infos[0].cluster.min(infos[end - start - 1].cluster);
        self.charge(end - start);
        Self::set_glyph_flags(
            &mut self.info[start..end],
            cluster,
            UNSAFE_TO_BREAK | UNSAFE_TO_CONCAT,
        );
    }

    /// Marks the output glyphs from `start` on unsafe to break, however
    /// many, except those of the smallest cluster. O(range).
    pub fn unsafe_to_break_in_outbuffer(&mut self, start: usize) {
        let len = self.out_len - start;
        if len < 2 {
            return;
        }
        self.charge(len);
        let infos = &mut self.out_info_mut()[start..];
        let cluster = infos[0].cluster.min(infos[len - 1].cluster);
        Self::set_glyph_flags(infos, cluster, UNSAFE_TO_BREAK | UNSAFE_TO_CONCAT);
    }

    /// As [`Buffer::unsafe_to_break`] over output glyphs `start..out_len`
    /// and input glyphs `idx..end`, whatever the lookups before added to
    /// the output. O(range).
    pub fn unsafe_to_break_from_outbuffer(&mut self, start: usize, end: usize) {
        if !self.have_output {
            self.unsafe_to_break(start, end);
            return;
        }
        if end.saturating_sub(start) > 255 {
            return;
        }
        let end = end.min(self.len());
        let (idx, out_len) = (self.idx, self.out_len);
        let mut cluster = u32::MAX;
        if idx < end {
            cluster = cluster
                .min(self.info[idx].cluster)
                .min(self.info[end - 1].cluster);
        }
        if start < out_len {
            let out = self.out_info();
            cluster = cluster
                .min(out[start].cluster)
                .min(out[out_len - 1].cluster);
        }
        let flags = UNSAFE_TO_BREAK | UNSAFE_TO_CONCAT;
        if start < out_len {
            self.charge(out_len - start);
            Self::set_glyph_flags(&mut self.out_info_mut()[start..out_len], cluster, flags);
        }
        if idx < end {
            self.charge(end - idx);
            Self::set_glyph_flags(&mut self.info[idx..end], cluster, flags);
        }
    }

    /// Sets the value of each of `ranges` in its bits of the masks of the
    /// glyphs whose clusters it holds, the last range's where several hold
    /// one: two ranges' bits are the same or have none in common, as each
    /// feature has its own. Each is charged the run's length, as HarfBuzz
    /// charges its pass. O(n + r × (f + log r)) for r ranges of f features
    /// and clusters in order.
    pub fn set_masks(&mut self, ranges: &[RangeMask]) {
        if ranges.is_empty() {
            return;
        }
        self.charge(self.len().saturating_mul(ranges.len()));
        let mut starts: Vec<usize> = (0..ranges.len()).collect();
        starts.sort_by_key(|&r| ranges[r].start);
        let mut starts = starts.into_iter().peekable();
        let mut edges: Vec<u32> = ranges.iter().flat_map(|r| [r.start, r.end]).collect();
        edges.sort_unstable();
        // The ranges begun of each feature's bits, the last first, and from
        // each edge on the bits set and their values.
        let mut begun: Vec<(u32, BinaryHeap<usize>)> = Vec::new();
        let mut spans: Vec<(u32, u32, u32)> = Vec::with_capacity(edges.len());
        for edge in edges {
            while let Some(r) = starts.next_if(|&r| ranges[r].start == edge) {
                match begun.iter_mut().find(|(mask, _)| *mask == ranges[r].mask) {
                    Some((_, heap)) => heap.push(r),
                    None => begun.push((ranges[r].mask, BinaryHeap::from([r]))),
                }
            }
            let (mut set, mut value) = (0, 0);
            for (mask, heap) in &mut begun {
                while heap.peek().is_some_and(|&r| ranges[r].end <= edge) {
                    heap.pop();
                }
                if let Some(&r) = heap.peek() {
                    set |= *mask;
                    value |= ranges[r].value & *mask;
                }
            }
            spans.push((edge, set, value));
        }
        // The spans that begin at or before the glyph's cluster.
        let mut passed = 0;
        for info in &mut self.info {
            while spans.get(passed).is_some_and(|s| s.0 <= info.cluster) {
                passed += 1;
            }
            while passed > 0 && spans[passed - 1].0 > info.cluster {
                passed -= 1;
            }
            if passed > 0 {
                let (_, set, value) = spans[passed - 1];
                info.mask = (info.mask & !set) | value;
            }
        }
    }

    /// Reverses glyphs `start..end` and their positions. O(range).
    pub fn reverse_range(&mut self, start: usize, end: usize) {
        self.info[start..end].reverse();
        if self.pos.len() == self.info.len() {
            self.pos[start..end].reverse();
        }
    }

    /// Reverses the run. O(n).
    pub fn reverse(&mut self) {
        let len = self.len();
        self.reverse_range(0, len);
    }

    /// Reverses the order of the groups that `same` joins, keeping each
    /// group's own order. O(n).
    pub fn reverse_groups(&mut self, same: impl Fn(&GlyphInfo, &GlyphInfo) -> bool) {
        if self.is_empty() {
            return;
        }
        let mut start = 0;
        for i in 1..self.len() {
            if !same(&self.info[i - 1], &self.info[i]) {
                self.reverse_range(start, i);
                start = i;
            }
        }
        let len = self.len();
        self.reverse_range(start, len);
        self.reverse();
    }

    /// Sorts glyphs `start..end` stably by `key`, merging the clusters
    /// each move crosses, as HarfBuzz's insertion sort does.
    /// O(range²).
    pub fn sort(&mut self, start: usize, end: usize, key: impl Fn(&GlyphInfo) -> u8) {
        for i in start + 1..end {
            let mut j = i;
            while j > start && key(&self.info[j - 1]) > key(&self.info[i]) {
                j -= 1;
            }
            if i == j {
                continue;
            }
            self.merge_clusters(j, i + 1);
            let moved = self.info[i];
            self.info.copy_within(j..i, j + 1);
            self.info[j] = moved;
        }
    }

    /// The end of the group that starts at `start`: the glyphs after it
    /// that `same` joins to their predecessor. O(group).
    pub fn group_end(&self, start: usize, same: impl Fn(&GlyphInfo, &GlyphInfo) -> bool) -> usize {
        let mut end = start + 1;
        while end < self.len() && same(&self.info[end - 1], &self.info[end]) {
            end += 1;
        }
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(clusters: &[u32]) -> Buffer {
        let mut buffer = Buffer::new(clusters.len(), Direction::LeftToRight);
        buffer.info = clusters
            .iter()
            .enumerate()
            .map(|(i, &cluster)| {
                let mut info = GlyphInfo::new(0x61, cluster);
                info.glyph = i as u16 + 1;
                info
            })
            .collect();
        buffer
    }

    fn glyphs(buffer: &Buffer) -> Vec<(u16, u32)> {
        buffer.info.iter().map(|i| (i.glyph, i.cluster)).collect()
    }

    #[test]
    fn output_shares_storage_until_it_grows_past_the_input() {
        let mut b = buffer(&[0, 1, 2]);
        b.clear_output();
        b.next_glyph();
        assert!(b.replace_glyph(9));
        assert!(!b.separate);
        // A multiple substitution writes past idx.
        assert!(b.replace_glyphs(1, &[7, 8]));
        assert!(b.separate);
        b.sync();
        assert_eq!(glyphs(&b), [(1, 0), (9, 1), (7, 2), (8, 2)]);
    }

    #[test]
    fn ligation_merges_clusters_into_the_smallest() {
        let mut b = buffer(&[0, 1, 2, 3]);
        b.clear_output();
        b.next_glyph();
        assert!(b.replace_glyphs(2, &[5]));
        b.sync();
        assert_eq!(glyphs(&b), [(1, 0), (5, 1), (4, 3)]);
        // A merge reaching the start of the input continues in the output.
        let mut b = buffer(&[0, 1, 1, 2]);
        b.clear_output();
        b.next_glyph();
        b.next_glyph();
        b.merge_clusters(2, 4);
        b.sync();
        assert_eq!(glyphs(&b), [(1, 0), (2, 1), (3, 1), (4, 1)]);
    }

    #[test]
    fn a_range_is_flagged_after_the_run_grew() {
        let mut b = buffer(&[0, 1, 2]);
        b.clear_output();
        b.next_glyph();
        assert!(b.replace_glyphs(1, &[5; 4]));
        b.unsafe_to_break_from_outbuffer(4, 3);
        b.sync();
        let flagged = b.info.iter().filter(|i| i.mask & UNSAFE_TO_BREAK != 0);
        assert!(flagged.map(|i| i.cluster).eq([2]));
    }

    #[test]
    fn deleted_glyphs_give_their_cluster_to_a_neighbor() {
        let mut b = buffer(&[0, 1, 2]);
        b.clear_output();
        b.next_glyph();
        b.delete_glyph();
        b.sync();
        assert_eq!(glyphs(&b), [(1, 0), (3, 2)]);
        // The first glyph merges forward.
        let mut b = buffer(&[0, 1, 2]);
        b.clear_output();
        b.delete_glyph();
        b.sync();
        assert_eq!(glyphs(&b), [(2, 0), (3, 2)]);
        // A later deleted cluster smaller than the one before merges back.
        let mut b = buffer(&[0, 2, 1, 3]);
        b.delete_glyphs_inplace(|info| info.glyph == 3);
        assert_eq!(glyphs(&b), [(1, 0), (2, 1), (4, 3)]);
    }

    #[test]
    fn rewinding_moves_output_back_into_the_input() {
        let mut b = buffer(&[0, 1, 2, 3]);
        b.clear_output();
        b.next_glyphs(3);
        assert!(b.move_to(1));
        assert_eq!((b.idx, b.out_len), (1, 1));
        assert!(b.move_to(4));
        b.sync();
        assert_eq!(glyphs(&b), [(1, 0), (2, 1), (3, 2), (4, 3)]);
        // Rewinding past idx after output grew shifts the input.
        let mut b = buffer(&[0, 1]);
        b.clear_output();
        assert!(b.replace_glyphs(1, &[7, 8, 9]));
        assert!(b.move_to(0));
        assert_eq!(b.idx, 0);
        b.sync();
        assert_eq!(glyphs(&b), [(7, 0), (8, 0), (9, 0), (2, 1)]);
    }

    #[test]
    fn unsafe_to_break_skips_the_smallest_cluster() {
        let mut b = buffer(&[0, 1, 2, 3]);
        b.unsafe_to_break(1, 3);
        let flags: Vec<u32> = b.info.iter().map(|i| i.mask & UNSAFE_TO_BREAK).collect();
        assert_eq!(flags, [0, 0, 1, 0]);
    }

    #[test]
    fn sorting_is_stable_and_merges_crossed_clusters() {
        let mut b = buffer(&[0, 1, 2, 3]);
        let keys = [0u8, 230, 220, 230];
        b.sort(1, 4, |info| keys[info.glyph as usize - 1]);
        assert_eq!(glyphs(&b), [(1, 0), (3, 1), (2, 1), (4, 3)]);
    }

    #[test]
    fn the_operation_budget_stops_the_run() {
        let mut b = buffer(&[0]);
        assert_eq!(b.max_ops, 524_288);
        b.charge(524_289);
        assert!(!b.successful);
        // Skipped glyphs count 32 to an operation in each search.
        let mut b = buffer(&[0]);
        b.charge_skipped(31);
        assert_eq!(b.max_ops, 524_288);
        b.charge_skipped(95);
        assert_eq!(b.max_ops, 524_286);
        let run = |input| Buffer::new(input, Direction::LeftToRight);
        assert_eq!(run(100).max_ops, 6_553_600);
        assert_eq!(run(100_000).max_ops, 0x3FFF_FFFF);
        assert_eq!(run(1000).max_len, 512_000);
    }
}

//! The Khmer shaper (`docs/design.md`, Shaping), after Microsoft's
//! "Developing OpenType Fonts for Khmer Script" and as HarfBuzz's
//! `hb-ot-shaper-khmer.cc` shapes: split vowels decompose into U+17C1
//! and themselves, each character takes a Khmer category, syllables are
//! found by the grammar HarfBuzz takes from what Uniscribe accepts, a
//! broken syllable takes a dotted circle, and each syllable is reordered:
//! a pre-base vowel and a COENG + RO move to its start, and its glyphs
//! take the `pref`, `blwf`, `abvf`, `pstf`, and `cfar` features. The
//! features and their stages are in [`plan`](super::plan).

use crate::tables::Tag;

use super::apply::Tables;
use super::buffer::{Buffer, GlyphInfo};
use super::plan::Plan;
use super::syllable::{self, DottedCircle};

/// Khmer categories, kept in a glyph's `shaper` value.
mod cat {
    pub const OTHER: u8 = 0;
    /// A consonant other than RO.
    pub const C: u8 = 1;
    /// An independent vowel.
    pub const V: u8 = 2;
    pub const RA: u8 = 3;
    /// A generic base or a number, which takes marks as a consonant.
    pub const PLACEHOLDER: u8 = 4;
    pub const DOTTED_CIRCLE: u8 = 5;
    pub const COENG: u8 = 6;
    /// The register shifters and ROBAT, written right after a consonant.
    pub const ROBATIC: u8 = 7;
    /// The above-base signs and the killers, written among the vowels.
    pub const XGROUP: u8 = 8;
    /// The post-base signs and the signs written last.
    pub const YGROUP: u8 = 9;
    pub const V_PRE: u8 = 10;
    pub const V_BLW: u8 = 11;
    pub const V_ABV: u8 = 12;
    pub const V_PST: u8 = 13;
    pub const ZWJ: u8 = 14;
    pub const ZWNJ: u8 = 15;
    /// Past the glyphs a syllable may take.
    pub const END: u8 = 255;
}

/// Syllable kinds.
const CONSONANT: u8 = 0;
const BROKEN: u8 = 1;
const NON_KHMER: u8 = 2;

/// The Khmer category of `u`, by Microsoft's character classes as
/// HarfBuzz refines them: consonants (RO apart), independent vowels,
/// numbers and generic bases, COENG, the dependent vowels by where they
/// are written (the split vowels U+17BE as above, U+17BF, U+17C0, U+17C4,
/// and U+17C5 as post-base, after U+17C1 comes off), the register
/// shifters with ROBAT, the above-base signs with the killers, and the
/// post-base signs with BATHAMASAT and ATTHACAN, which HarfBuzz writes
/// last though Microsoft lists them as above-base signs. U+17D9 takes
/// marks as a base, as HarfBuzz's tests have it; the inherent vowels
/// U+17B4 and U+17B5, which Unicode makes invisible, take part in no
/// syllable. O(1).
fn category(u: u32) -> u8 {
    use cat::*;
    match u {
        0x179A => RA,
        0x1780..=0x17A2 => C,
        0x17A3..=0x17B3 => V,
        0x17B6 | 0x17BF | 0x17C0 | 0x17C4 | 0x17C5 => V_PST,
        0x17B7..=0x17BA | 0x17BE => V_ABV,
        0x17BB..=0x17BD => V_BLW,
        0x17C1..=0x17C3 => V_PRE,
        0x17C9 | 0x17CA | 0x17CC => ROBATIC,
        0x17C6 | 0x17CB | 0x17CD..=0x17D1 => XGROUP,
        0x17C7 | 0x17C8 | 0x17D3 | 0x17DD => YGROUP,
        0x17D2 => COENG,
        0x17D9 | 0x17E0..=0x17E9 | 0x0030..=0x0039 => PLACEHOLDER,
        0x200C => ZWNJ,
        0x200D => ZWJ,
        0x25CC => DOTTED_CIRCLE,
        _ if syllable::is_generic_base(u) => PLACEHOLDER,
        _ => OTHER,
    }
}

/// The split vowels' decomposition: U+17C1 before the vowel itself,
/// which Microsoft's specification has the shaping engine prepend.
/// O(1).
pub fn decompose(u: u32) -> Option<(u32, Option<u32>)> {
    matches!(u, 0x17BE | 0x17BF | 0x17C0 | 0x17C4 | 0x17C5).then_some((0x17C1, Some(u)))
}

/// Gives each glyph its character's Khmer category. O(n).
pub fn setup_masks(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        info.shaper = category(info.codepoint);
    }
}

/// Whether a glyph of `category` is ZWJ or ZWNJ.
fn is_joiner(category: u8) -> bool {
    matches!(category, cat::ZWJ | cat::ZWNJ)
}

/// A position in the run's glyphs as syllables are scanned.
struct Cursor<'a> {
    infos: &'a [GlyphInfo],
    /// For each glyph, the first glyph from it on that is no joiner.
    after_joiners: &'a [usize],
    at: usize,
}

impl Cursor<'_> {
    /// The category `k` glyphs ahead, [`cat::END`] past the glyphs.
    fn cat(&self, k: usize) -> u8 {
        self.infos
            .get(self.at + k)
            .map_or(cat::END, |info| info.shaper)
    }

    fn joiner(&self, k: usize) -> bool {
        is_joiner(self.cat(k))
    }

    fn consonant(&self, k: usize) -> bool {
        matches!(self.cat(k), cat::C | cat::RA | cat::V)
    }

    /// An optional ROBAT or register shifter, after an optional joiner.
    fn robatic(&mut self) {
        if self.cat(0) == cat::ROBATIC {
            self.at += 1;
        } else if self.joiner(0) && self.cat(1) == cat::ROBATIC {
            self.at += 2;
        }
    }

    /// Any above-base signs, each after any joiners. O(signs).
    fn xgroup(&mut self) {
        while self.at < self.infos.len() {
            let sign = self.after_joiners[self.at];
            if self
                .infos
                .get(sign)
                .is_none_or(|info| info.shaper != cat::XGROUP)
            {
                return;
            }
            self.at = sign + 1;
        }
    }

    /// What follows a base: subscripts, each a COENG and a consonant or
    /// independent vowel with an optional ROBAT, then a lone COENG, or
    /// at most one vowel of each position in the order pre-base,
    /// below-base, above-base (after an optional joiner), post-base,
    /// with above-base signs among them, one more subscript, and the
    /// post-base signs. O(glyphs taken).
    fn tail(&mut self) {
        while self.cat(0) == cat::COENG && self.consonant(1) {
            self.at += 2;
            self.robatic();
        }
        if self.cat(0) == cat::COENG {
            self.at += 1;
            return;
        }
        self.xgroup();
        for vowel in [cat::V_PRE, cat::V_BLW, cat::V_ABV, cat::V_PST] {
            if self.cat(0) == vowel {
                self.at += 1;
                self.xgroup();
            } else if vowel == cat::V_ABV && self.joiner(0) && self.cat(1) == vowel {
                self.at += 2;
                self.xgroup();
            }
        }
        if self.cat(0) == cat::COENG && self.consonant(1) {
            self.at += 2;
        }
        while self.cat(0) == cat::YGROUP {
            self.at += 1;
        }
    }
}

/// The length and kind of the syllable at `cursor`: a base (a
/// consonant or independent vowel with an optional ROBAT or register
/// shifter after an optional joiner, a generic base, or a dotted
/// circle), one more ROBAT or register shifter, and the tail; else a
/// broken syllable, the same without a base, when it takes a glyph; else
/// one glyph that is no Khmer syllable. The grammar extends Microsoft's
/// syllable order to what Uniscribe accepts, as HarfBuzz's Khmer machine
/// does. Each choice is decided by the glyph after the next, or the
/// first after a run of joiners, so the longest match is found in one
/// pass. O(syllable).
fn scan(mut cursor: Cursor) -> (usize, u8) {
    let start = cursor.at;
    let base = matches!(
        cursor.cat(0),
        cat::C | cat::RA | cat::V | cat::PLACEHOLDER | cat::DOTTED_CIRCLE
    );
    if base {
        let consonant = cursor.consonant(0);
        cursor.at += 1;
        if consonant {
            cursor.robatic();
        }
    }
    if cursor.cat(0) == cat::ROBATIC {
        cursor.at += 1;
    }
    cursor.tail();
    match (base, cursor.at - start) {
        (true, length) => (length, CONSONANT),
        (false, 0) => (1, NON_KHMER),
        (false, length) => (length, BROKEN),
    }
}

/// The ends and kinds of the syllables of `infos`. O(n): each scan reads
/// the glyphs it takes and two more.
fn syllables(infos: &[GlyphInfo]) -> Vec<(usize, u8)> {
    let mut after_joiners = vec![infos.len(); infos.len()];
    let mut next = infos.len();
    for i in (0..infos.len()).rev() {
        if !is_joiner(infos[i].shaper) {
            next = i;
        }
        after_joiners[i] = next;
    }
    let mut syllables = Vec::new();
    let mut start = 0;
    while start < infos.len() {
        let (length, kind) = scan(Cursor {
            infos,
            after_joiners: &after_joiners,
            at: start,
        });
        start += length;
        syllables.push((start, kind));
    }
    syllables
}

/// Finds the run's syllables, the first pause, before any lookup of the
/// shaper's. O(n).
pub fn setup_syllables(buffer: &mut Buffer) {
    let found = syllables(&buffer.info);
    syllable::setup(buffer, 0, &found);
}

/// Whether the first syllable of the characters `text` is broken, so it
/// takes a dotted circle wherever it stands. O(text).
pub fn starts_broken_syllable(text: &[u32]) -> bool {
    let infos: Vec<GlyphInfo> = text
        .iter()
        .map(|&u| GlyphInfo {
            shaper: category(u),
            ..GlyphInfo::new(u, 0)
        })
        .collect();
    syllables(&infos)
        .first()
        .is_some_and(|&(_, kind)| kind == BROKEN)
}

/// Gives each broken syllable a dotted circle, `circle` being the face's
/// glyph for it, and reorders each Khmer syllable, right after the
/// syllables are found. O(n × 64), syllables being at most 65 glyphs
/// long with their circle.
pub fn reorder(plan: &Plan, t: &Tables, buffer: &mut Buffer, circle: Option<u16>) {
    if let Some(glyph) = circle {
        let circle = DottedCircle {
            glyph,
            broken: BROKEN,
            category: cat::DOTTED_CIRCLE,
            position: 0,
            after: None,
        };
        syllable::insert_dotted_circles(buffer, t, &circle);
    }
    let mask = |tag: &[u8; 4]| plan.one_mask(Tag::new(tag));
    let masks = Masks {
        pref: mask(b"pref"),
        post_base: mask(b"blwf") | mask(b"abvf") | mask(b"pstf"),
        cfar: mask(b"cfar"),
    };
    let mut start = 0;
    for end in syllable::ends(buffer) {
        if syllable::kind(&buffer.info[start]) != NON_KHMER {
            reorder_syllable(buffer, start, end, &masks);
        }
        start = end;
    }
}

/// The masks of the features reordering gives glyphs.
struct Masks {
    pref: u32,
    post_base: u32,
    cfar: u32,
}

/// Reorders the syllable `start..end` as Microsoft's specification has
/// the shaping engine do, from its second glyph on: every glyph after
/// the first takes `blwf`, `abvf`, and `pstf`; a COENG + RO among the
/// first two subscripts takes `pref`, moves to the syllable's start,
/// gives the glyphs after it `cfar`, and ends the subscripts looked at;
/// a pre-base vowel moves to the start. A later move goes before an
/// earlier one, and each merges the clusters it crosses. O(syllable²).
fn reorder_syllable(buffer: &mut Buffer, start: usize, end: usize, masks: &Masks) {
    for info in &mut buffer.info[start + 1..end] {
        info.mask |= masks.post_base;
    }
    let mut subscripts = 0;
    for i in start + 1..end {
        match buffer.info[i].shaper {
            cat::V_PRE => {
                buffer.merge_clusters(start, i + 1);
                buffer.info[start..=i].rotate_right(1);
            }
            cat::COENG if subscripts < 2 && i + 1 < end => {
                subscripts += 1;
                if buffer.info[i + 1].shaper != cat::RA {
                    continue;
                }
                for info in &mut buffer.info[i..i + 2] {
                    info.mask |= masks.pref;
                }
                for info in &mut buffer.info[i + 2..end] {
                    info.mask |= masks.cfar;
                }
                buffer.merge_clusters(start, i + 2);
                buffer.info[start..i + 2].rotate_right(2);
                subscripts = 2;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::Direction;

    fn buffer(codepoints: &[u32]) -> Buffer {
        let mut buffer = Buffer::new(codepoints.len(), Direction::LeftToRight);
        buffer.info = codepoints
            .iter()
            .enumerate()
            .map(|(i, &u)| GlyphInfo::new(u, 3 * i as u32))
            .collect();
        setup_masks(&mut buffer);
        setup_syllables(&mut buffer);
        buffer
    }

    fn found(codepoints: &[u32]) -> Vec<(Vec<u32>, u8)> {
        let buffer = buffer(codepoints);
        let mut found = Vec::new();
        let mut start = 0;
        for end in syllable::ends(&buffer) {
            let text = buffer.info[start..end]
                .iter()
                .map(|i| i.codepoint)
                .collect();
            found.push((text, syllable::kind(&buffer.info[start])));
            start = end;
        }
        found
    }

    #[test]
    fn syllables_follow_the_grammar() {
        // A base, two subscripts, a pre-base and an above-base vowel, an
        // above-base sign, and a post-base sign.
        let word = [
            0x1780, 0x17D2, 0x1782, 0x17D2, 0x179A, 0x17C1, 0x17B8, 0x17C6, 0x17C7,
        ];
        assert_eq!(found(&word), [(word.to_vec(), CONSONANT)]);
        // A register shifter after a joiner, and a subscript after the
        // vowels.
        let word = [0x1798, 0x200C, 0x17C9, 0x17B9, 0x17D2, 0x1788];
        assert_eq!(found(&word), [(word.to_vec(), CONSONANT)]);
        // A below-base vowel after an above-base one starts a broken
        // syllable; a lone COENG ends one.
        assert_eq!(
            found(&[0x179F, 0x17B8, 0x17BB, 0x17D2, 0x17D2]),
            [
                (vec![0x179F, 0x17B8], CONSONANT),
                (vec![0x17BB], BROKEN),
                (vec![0x17D2], BROKEN),
                (vec![0x17D2], BROKEN),
            ]
        );
        // A register shifter alone is broken; on U+17D9 it is not.
        assert_eq!(found(&[0x17C9]), [(vec![0x17C9], BROKEN)]);
        assert_eq!(
            found(&[0x17D9, 0x17C9]),
            [(vec![0x17D9, 0x17C9], CONSONANT)]
        );
        // Joiners before an above-base sign belong to the syllable; a run
        // of them before none ends it, each joiner then no syllable.
        let word = [0x1780, 0x200D, 0x200C, 0x200D, 0x17C6];
        assert_eq!(found(&word), [(word.to_vec(), CONSONANT)]);
        assert_eq!(found(&[0x1780, 0x200D, 0x200D, 0x61]).len(), 4);
        // A consonant takes a register shifter or ROBAT, after a joiner
        // or not, and one more without a joiner; a generic base takes
        // only the one without.
        for word in [
            &[0x1780, 0x17C9, 0x17CA][..],
            &[0x1780, 0x17CC, 0x17C9],
            &[0x1780, 0x200C, 0x17C9, 0x17CA],
            &[0x2D, 0x17C9, 0x17B6],
        ] {
            assert_eq!(found(word), [(word.to_vec(), CONSONANT)]);
        }
        assert_eq!(
            found(&[0x17D9, 0x200C, 0x17C9]),
            [
                (vec![0x17D9], CONSONANT),
                (vec![0x200C], NON_KHMER),
                (vec![0x17C9], BROKEN),
            ]
        );
        // Latin digits take marks as Khmer ones do; the divination signs
        // take none.
        assert_eq!(found(&[0x31, 0x17C9]), [(vec![0x31, 0x17C9], CONSONANT)]);
        assert_eq!(
            found(&[0x17F1, 0x17C9]),
            [(vec![0x17F1], NON_KHMER), (vec![0x17C9], BROKEN)]
        );
        // BATHAMASAT and ATTHACAN come last.
        let word = [0x1780, 0x17C7, 0x17D3];
        assert_eq!(found(&word), [(word.to_vec(), CONSONANT)]);
        assert_eq!(
            found(&[0x1780, 0x17DD, 0x17B6]),
            [(vec![0x1780, 0x17DD], CONSONANT), (vec![0x17B6], BROKEN)]
        );
        // A joiner alone, and Latin, are no Khmer syllable.
        assert_eq!(
            found(&[0x200D, 0x61]),
            [(vec![0x200D], NON_KHMER), (vec![0x61], NON_KHMER)]
        );
    }

    #[test]
    fn a_long_syllable_is_cut() {
        let mut word = vec![0x1780];
        for _ in 0..40 {
            word.extend([0x17D2, 0x1780]);
        }
        let found = found(&word);
        assert_eq!(found[0].0.len(), syllable::MAX_LENGTH);
        assert_eq!(found[1].0.len(), word.len() - syllable::MAX_LENGTH);
        assert!(found.iter().all(|&(_, kind)| kind == CONSONANT));
        assert!(buffer(&word).info.iter().all(|i| i.cluster == 0));
    }

    #[test]
    fn broken_syllables_start_with_a_mark() {
        assert!(starts_broken_syllable(&[0x17C9]));
        assert!(starts_broken_syllable(&[0x17D2, 0x17D2]));
        assert!(!starts_broken_syllable(&[0x1780, 0x17C9]));
        assert!(!starts_broken_syllable(&[0x200D]));
    }

    #[test]
    fn reordering_moves_coeng_ro_and_pre_base_vowels_to_the_start() {
        let mut buffer = buffer(&[0x1780, 0x17C1, 0x17D2, 0x179A]);
        let masks = Masks {
            pref: 0x100,
            post_base: 0x200,
            cfar: 0x400,
        };
        reorder_syllable(&mut buffer, 0, 4, &masks);
        let order: Vec<u32> = buffer.info.iter().map(|i| i.codepoint).collect();
        assert_eq!(order, [0x17D2, 0x179A, 0x17C1, 0x1780]);
        assert!(buffer.info.iter().all(|i| i.cluster == 0));
        let masks: Vec<u32> = buffer.info.iter().map(|i| i.mask & 0x700).collect();
        assert_eq!(masks, [0x300, 0x300, 0x200, 0]);
    }

    /// The code points of `codepoints` reordered as one syllable, with
    /// the `pref` (0x100) and `cfar` (0x400) bits of each glyph's mask.
    fn reordered(codepoints: &[u32]) -> Vec<(u32, u32)> {
        let mut buffer = buffer(codepoints);
        let masks = Masks {
            pref: 0x100,
            post_base: 0x200,
            cfar: 0x400,
        };
        reorder_syllable(&mut buffer, 0, codepoints.len(), &masks);
        buffer
            .info
            .iter()
            .map(|i| (i.codepoint, i.mask & 0x500))
            .collect()
    }

    #[test]
    fn only_the_first_two_subscripts_move_as_coeng_ro() {
        // The first COENG + RO moves and gives the glyphs after it `cfar`;
        // the second stays.
        assert_eq!(
            reordered(&[0x1780, 0x17D2, 0x179A, 0x17D2, 0x179A]),
            [
                (0x17D2, 0x100),
                (0x179A, 0x100),
                (0x1780, 0),
                (0x17D2, 0x400),
                (0x179A, 0x400),
            ]
        );
        // A third subscript's COENG + RO stays.
        let word = [0x1780, 0x17D2, 0x1781, 0x17D2, 0x1782, 0x17D2, 0x179A];
        assert_eq!(reordered(&word), word.map(|u| (u, 0)));
        // As a second subscript, it moves.
        assert_eq!(
            reordered(&[0x1780, 0x17D2, 0x1781, 0x17D2, 0x179A])
                .iter()
                .map(|g| g.0)
                .collect::<Vec<_>>(),
            [0x17D2, 0x179A, 0x1780, 0x17D2, 0x1781]
        );
    }

    #[test]
    fn split_vowels_decompose() {
        assert_eq!(decompose(0x17C4), Some((0x17C1, Some(0x17C4))));
        assert_eq!(decompose(0x17C1), None);
    }
}

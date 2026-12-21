//! The Myanmar shaper (`docs/design.md`, Shaping), after Microsoft's
//! "Creating and Supporting OpenType Fonts for Myanmar Script" and as
//! HarfBuzz's `hb-ot-shaper-myanmar.cc` shapes: each character takes a
//! Myanmar category, syllables are found by HarfBuzz's Myanmar grammar,
//! a broken syllable takes a dotted circle, and each syllable is
//! reordered: a kinzi moves after the base, the medial RA before it, the
//! pre-base vowels to the syllable's start, and an anusvara after
//! below-base vowels before them. The features and their stages are in
//! [`plan`](super::plan).

use super::apply::Tables;
use super::buffer::{Buffer, GlyphInfo};
use super::syllable::{self, DottedCircle};

/// Myanmar categories, kept in a glyph's `shaper` value; the names are
/// Microsoft's classes.
mod cat {
    pub const OTHER: u8 = 0;
    /// A consonant other than the three kinzi letters.
    pub const C: u8 = 1;
    /// An independent vowel.
    pub const IV: u8 = 2;
    /// NGA, RA, and MON NGA, which start a kinzi.
    pub const RA: u8 = 3;
    /// A generic base or a digit.
    pub const GB: u8 = 4;
    pub const DOTTED_CIRCLE: u8 = 5;
    /// The virama, which stacks the next consonant.
    pub const H: u8 = 6;
    /// The asat.
    pub const AS: u8 = 7;
    /// The medials YA, RA, WA, HA, and LA.
    pub const MY: u8 = 8;
    pub const MR: u8 = 9;
    pub const MW: u8 = 10;
    pub const MH: u8 = 11;
    pub const ML: u8 = 12;
    pub const V_PRE: u8 = 13;
    pub const V_ABV: u8 = 14;
    pub const V_BLW: u8 = 15;
    pub const V_PST: u8 = 16;
    /// The anusvara class.
    pub const A: u8 = 17;
    /// The dot below.
    pub const DB: u8 = 18;
    /// The Pwo Karen and other tones.
    pub const PT: u8 = 19;
    /// The visarga and Shan tones.
    pub const SM: u8 = 20;
    /// The superscript and subscript digits that write tones, which are
    /// spacing and so need no base.
    pub const SM_PST: u8 = 24;
    /// A variation selector.
    pub const VS: u8 = 21;
    pub const ZWJ: u8 = 22;
    pub const ZWNJ: u8 = 23;
    /// Past the glyphs a syllable may take.
    pub const END: u8 = 255;
}

/// Syllable kinds.
const CONSONANT: u8 = 0;
const BROKEN: u8 = 1;
const NON_MYANMAR: u8 = 2;

/// The Myanmar category of `u`, by the character classes of Microsoft's
/// specification, with the medial LA apart from HA, and the digits,
/// Latin's too, the punctuation U+104A and U+104B, and the Khamti
/// logograms as generic bases that take marks, as HarfBuzz has them, and
/// the characters Unicode added since by their Indic categories: the Shan
/// and Tai Laing letters of Myanmar Extended-B and Shwe Palaung's of
/// Extended-A as consonants, U+A9E5 as an above-base vowel, the Tai Laing
/// tones with the dot below, and their digits and Extended-C's as generic
/// bases. O(1).
fn category(u: u32) -> u8 {
    use cat::*;
    match u {
        0x1004 | 0x101B | 0x105A => RA,
        0x1000..=0x1020
        | 0x103F
        | 0x104E
        | 0x1050..=0x1051
        | 0x105B..=0x105D
        | 0x1061
        | 0x1065..=0x1066
        | 0x106E..=0x1070
        | 0x1075..=0x1081
        | 0x108E
        | 0xA9E0..=0xA9E4
        | 0xA9E7..=0xA9EF
        | 0xA9FA..=0xA9FE
        | 0xAA60..=0xAA6F
        | 0xAA71..=0xAA73
        | 0xAA7A
        | 0xAA7E..=0xAA7F => C,
        0x1021..=0x102A | 0x1052..=0x1055 => IV,
        0x0030..=0x0039
        | 0x1040..=0x1049
        | 0x104A
        | 0x104B
        | 0x1090..=0x1099
        | 0xA9F0..=0xA9F9
        | 0x116D0..=0x116E3 => GB,
        0x1039 => H,
        0x103A => AS,
        0x103B | 0x105E | 0x105F => MY,
        0x103C => MR,
        0x103D | 0x1082 => MW,
        0x103E => MH,
        0x1060 => ML,
        0x1031 | 0x1084 => V_PRE,
        0x102D | 0x102E | 0x1033..=0x1035 | 0x1071..=0x1074 | 0x1085 | 0x1086 | 0x109D | 0xA9E5 => {
            V_ABV
        }
        0x102F | 0x1030 | 0x1058 | 0x1059 => V_BLW,
        0x102B | 0x102C | 0x1056 | 0x1057 | 0x1062 | 0x1067 | 0x1068 | 0x1083 => V_PST,
        0x1032 | 0x1036 => A,
        0x1037 | 0xAA7C | 0xAA7D => DB,
        0x1063 | 0x1064 | 0x1069..=0x106D | 0xAA7B => PT,
        0x1038 | 0x1087..=0x108D | 0x108F | 0x109A..=0x109C => SM,
        0x00B2 | 0x00B3 | 0x2074 | 0x2082..=0x2084 => SM_PST,
        0xFE00..=0xFE0F => VS,
        0x200C => ZWNJ,
        0x200D => ZWJ,
        0x25CC => DOTTED_CIRCLE,
        _ if syllable::is_generic_base(u) => GB,
        _ => OTHER,
    }
}

/// Whether a glyph of `category` can be a syllable's base.
fn is_consonant(category: u8) -> bool {
    matches!(
        category,
        cat::C | cat::RA | cat::IV | cat::GB | cat::DOTTED_CIRCLE
    )
}

/// Gives each glyph its character's Myanmar category. O(n).
pub fn setup_masks(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        info.shaper = category(info.codepoint);
    }
}

/// A position in the glyphs a syllable may take.
struct Cursor<'a> {
    infos: &'a [GlyphInfo],
    at: usize,
}

impl Cursor<'_> {
    /// The category `k` glyphs ahead, [`cat::END`] past the glyphs.
    fn cat(&self, k: usize) -> u8 {
        self.infos
            .get(self.at + k)
            .map_or(cat::END, |info| info.shaper)
    }

    /// Takes the next glyph if it is of `category`.
    fn eat(&mut self, category: u8) -> bool {
        let found = self.cat(0) == category;
        if found {
            self.at += 1;
        }
        found
    }

    /// Takes the glyphs of `category` that follow. O(glyphs taken).
    fn eat_all(&mut self, category: u8) {
        while self.eat(category) {}
    }

    /// A kinzi, NGA, RA, or MON NGA with an asat and a virama.
    fn kinzi(&self) -> bool {
        self.cat(0) == cat::RA && self.cat(1) == cat::AS && self.cat(2) == cat::H
    }

    /// What follows a base: stacked consonants or independent vowels,
    /// each after a virama with an optional variation selector, then a
    /// lone virama or the rest of HarfBuzz's grammar: asats, the medials
    /// (YA, an asat, RA, then WA with HA and LA, HA with LA, or LA, and
    /// an asat), the pre-base vowels with their variation selectors, the
    /// above-base and below-base vowels, anusvaras, and a dot below with
    /// an asat; post-base vowel groups, each with HA, LA, asats, above
    /// vowels, anusvaras, and a dot below with an asat; Pwo tones, each
    /// with anusvaras, a dot below, and an asat, and visargas in any
    /// order; and a final joiner. O(glyphs taken).
    fn tail(&mut self) {
        while self.cat(0) == cat::H && matches!(self.cat(1), cat::C | cat::RA | cat::IV) {
            self.at += 2;
            self.eat(cat::VS);
        }
        if self.eat(cat::H) {
            return;
        }
        self.eat_all(cat::AS);
        self.eat(cat::MY);
        self.eat(cat::AS);
        self.eat(cat::MR);
        let medial = if self.eat(cat::MW) {
            self.eat(cat::MH);
            self.eat(cat::ML);
            true
        } else if self.eat(cat::MH) {
            self.eat(cat::ML);
            true
        } else {
            self.eat(cat::ML)
        };
        if medial {
            self.eat(cat::AS);
        }
        while self.eat(cat::V_PRE) {
            self.eat(cat::VS);
        }
        self.eat_all(cat::V_ABV);
        self.eat_all(cat::V_BLW);
        self.eat_all(cat::A);
        if self.eat(cat::DB) {
            self.eat(cat::AS);
        }
        while self.eat(cat::V_PST) {
            self.eat(cat::MH);
            self.eat(cat::ML);
            self.eat_all(cat::AS);
            self.eat_all(cat::V_ABV);
            self.eat_all(cat::A);
            if self.eat(cat::DB) {
                self.eat(cat::AS);
            }
        }
        loop {
            if self.eat(cat::PT) {
                self.eat_all(cat::A);
                self.eat(cat::DB);
                self.eat(cat::AS);
            } else if !self.eat(cat::SM) && !self.eat(cat::SM_PST) {
                break;
            }
        }
        if !self.eat(cat::ZWJ) {
            self.eat(cat::ZWNJ);
        }
    }
}

/// The length of a consonant syllable at the start of `infos`, an
/// optional kinzi, a base, an optional variation selector, and its tail;
/// 0 for none. O(syllable).
fn consonant_syllable(infos: &[GlyphInfo], kinzi: bool) -> usize {
    let mut cursor = Cursor { infos, at: 0 };
    if kinzi {
        cursor.at = 3;
    }
    if !is_consonant(cursor.cat(0)) {
        return 0;
    }
    cursor.at += 1;
    cursor.eat(cat::VS);
    cursor.tail();
    cursor.at
}

/// The length of a broken syllable at the start of `infos`: an optional
/// kinzi, an optional variation selector, and a tail. O(syllable).
fn broken_syllable(infos: &[GlyphInfo], kinzi: bool) -> usize {
    let mut cursor = Cursor { infos, at: 0 };
    if kinzi {
        cursor.at = 3;
    }
    cursor.eat(cat::VS);
    cursor.tail();
    cursor.at
}

/// The length and kind of the syllable at the start of `infos`: the
/// longest of a consonant syllable, a lone joiner or digit that writes a
/// tone (no Myanmar syllable), a broken syllable, and one other glyph,
/// the first of them on a tie, with and without a kinzi, as HarfBuzz's
/// machine matches.
/// O(syllable).
fn scan(infos: &[GlyphInfo]) -> (usize, u8) {
    let first = Cursor { infos, at: 0 };
    let kinzi = first.kinzi();
    let consonant = consonant_syllable(infos, false).max(if kinzi {
        consonant_syllable(infos, true)
    } else {
        0
    });
    let broken = broken_syllable(infos, false).max(if kinzi {
        broken_syllable(infos, true)
    } else {
        0
    });
    let alone = matches!(first.cat(0), cat::ZWJ | cat::ZWNJ | cat::SM_PST);
    if consonant >= broken.max(1) {
        (consonant, CONSONANT)
    } else if broken > 1 || (broken == 1 && !alone) {
        (broken, BROKEN)
    } else {
        (1, NON_MYANMAR)
    }
}

/// The ends and kinds of the syllables of `infos`. O(n): each scan reads
/// the glyphs it takes and two more, a few times over.
fn syllables(infos: &[GlyphInfo]) -> Vec<(usize, u8)> {
    let mut syllables = Vec::new();
    let mut start = 0;
    while start < infos.len() {
        let (length, kind) = scan(&infos[start..]);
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

/// Where reordering puts a glyph in its syllable, in order, kept in its
/// `shaper_position`.
mod position {
    pub const PRE_M: u8 = 0;
    pub const PRE_C: u8 = 1;
    pub const BASE_C: u8 = 2;
    pub const AFTER_MAIN: u8 = 3;
    pub const BEFORE_SUB: u8 = 4;
    pub const BELOW_C: u8 = 5;
    pub const AFTER_SUB: u8 = 6;
}

/// Gives each broken syllable a dotted circle, `circle` being the face's
/// glyph for it, and reorders each Myanmar syllable, after `locl` and
/// `ccmp`. O(n × 64), syllables being at most 65 glyphs long with their
/// circle.
pub fn reorder(t: &Tables, buffer: &mut Buffer, circle: Option<u16>) {
    if let Some(glyph) = circle {
        let circle = DottedCircle {
            glyph,
            broken: BROKEN,
            category: cat::DOTTED_CIRCLE,
            position: position::BASE_C,
            after: None,
        };
        syllable::insert_dotted_circles(buffer, t, &circle);
    }
    let mut start = 0;
    for end in syllable::ends(buffer) {
        if syllable::kind(&buffer.info[start]) != NON_MYANMAR {
            reorder_syllable(buffer, start, end);
        }
        start = end;
    }
}

/// Where the glyphs after the base go, by what came before them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Before any below-base vowel.
    Main,
    /// Among the below-base vowels and the anusvaras after them.
    Below,
    /// After those.
    AfterBelow,
}

/// Reorders the syllable `start..end`, as Microsoft's specification and
/// HarfBuzz do: a kinzi goes after the base, the first consonant after
/// it, or the glyph after it when there is none; the medial RA before
/// the base; the pre-base vowels, each with its variation selectors, to
/// the start, the last typed first, as HarfBuzz orders them; an anusvara
/// after below-base vowels before them; and everything after those
/// after the rest. A variation selector stays with the glyph before it.
/// The moves are a stable sort by these positions that merges the
/// clusters each move crosses. O(syllable²).
fn reorder_syllable(buffer: &mut Buffer, start: usize, end: usize) {
    use position::*;
    let info = &mut buffer.info;
    let kinzi = Cursor {
        infos: &info[start..end],
        at: 0,
    }
    .kinzi();
    let limit = if kinzi { start + 3 } else { start };
    let base = (limit..end)
        .find(|&i| is_consonant(info[i].shaper))
        .unwrap_or(limit);
    let mut phase = Phase::Main;
    for i in start..end {
        let category = info[i].shaper;
        info[i].shaper_position = if i < limit {
            AFTER_MAIN
        } else if i < base {
            PRE_C
        } else if i == base {
            BASE_C
        } else if category == cat::MR {
            PRE_C
        } else if category == cat::V_PRE {
            PRE_M
        } else if category == cat::VS {
            info[i - 1].shaper_position
        } else {
            match (phase, category) {
                (Phase::Main | Phase::Below, cat::V_BLW) => {
                    phase = Phase::Below;
                    BELOW_C
                }
                (Phase::Main, _) => AFTER_MAIN,
                (Phase::Below, cat::A) => BEFORE_SUB,
                _ => {
                    phase = Phase::AfterBelow;
                    AFTER_SUB
                }
            }
        };
    }
    buffer.sort(start, end, |info| info.shaper_position);

    // The sort put the pre-base vowels first, each followed by its
    // variation selectors; they go in reverse, as units.
    let pre = buffer.info[start..end]
        .iter()
        .take_while(|info| info.shaper_position == PRE_M)
        .count();
    if pre > 1 {
        let block = &mut buffer.info[start..start + pre];
        let mut reversed = Vec::with_capacity(pre);
        let mut unit_end = pre;
        for i in (0..pre).rev() {
            if block[i].shaper == cat::V_PRE {
                reversed.extend_from_slice(&block[i..unit_end]);
                unit_end = i;
            }
        }
        reversed.extend_from_slice(&block[..unit_end]);
        block.copy_from_slice(&reversed);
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
            .map(|(i, &u)| GlyphInfo::new(u, i as u32))
            .collect();
        setup_masks(&mut buffer);
        setup_syllables(&mut buffer);
        buffer
    }

    fn found(codepoints: &[u32]) -> Vec<(usize, u8)> {
        let buffer = buffer(codepoints);
        let mut found = Vec::new();
        let mut start = 0;
        for end in syllable::ends(&buffer) {
            found.push((end - start, syllable::kind(&buffer.info[start])));
            start = end;
        }
        found
    }

    #[test]
    fn syllables_follow_the_grammar() {
        // Microsoft's sample of a full cluster is one syllable.
        let sample = [
            0x1004, 0x103A, 0x1039, 0x1000, 0x1039, 0x1000, 0x103B, 0x103C, 0x103D, 0x103E, 0x1031,
            0x102D, 0x102F, 0x1037, 0x103A, 0x102C, 0x103E, 0x102E, 0x1037, 0x1064, 0x1032, 0x1036,
            0x1037, 0x1038, 0x108D,
        ];
        assert_eq!(found(&sample), [(sample.len(), CONSONANT)]);
        // A visarga before a Pwo tone, as HarfBuzz's tests have it.
        assert_eq!(found(&[0x1000, 0x1032, 0x1038, 0x1069]), [(4, CONSONANT)]);
        // Pre-base vowels with variation selectors.
        assert_eq!(
            found(&[0x101D, 0xFE00, 0x1031, 0xFE00, 0x1031, 0xFE00]),
            [(6, CONSONANT)]
        );
        // A medial after a vowel starts a broken syllable, and a lone
        // joiner is none.
        assert_eq!(
            found(&[0x1000, 0x102D, 0x103B, 0x200D]),
            [(2, CONSONANT), (2, BROKEN)]
        );
        assert_eq!(found(&[0x200C]), [(1, NON_MYANMAR)]);
        // A kinzi without a base is broken, as long as it is longest.
        assert_eq!(found(&[0x1004, 0x103A, 0x1039, 0x102D]), [(4, BROKEN)]);
        // The section signs, Latin digits, and Khamti logograms take
        // marks.
        for base in [0x104A, 0x31, 0xAA74] {
            assert_eq!(found(&[base, 0x102D]), [(2, CONSONANT)]);
        }
        // A superscript digit writes a tone after a syllable, and needs
        // none.
        assert_eq!(found(&[0x1000, 0x102D, 0xB2]), [(3, CONSONANT)]);
        assert_eq!(found(&[0xB2, 0x1000]), [(1, NON_MYANMAR), (1, CONSONANT)]);
        // A Tai Laing tone comes before a post-base vowel, as the dot
        // below does.
        assert_eq!(found(&[0x1000, 0xAA7C, 0x102C]), [(3, CONSONANT)]);
    }

    #[test]
    fn reordering_follows_microsofts_sample() {
        let input = [
            0x1004, 0x103A, 0x1039, 0x1000, 0x1039, 0x1000, 0x103B, 0x103C, 0x103D, 0x1031, 0x1031,
            0x102D, 0x102F, 0x1036, 0x102C, 0x1036,
        ];
        let mut b = buffer(&input);
        reorder_syllable(&mut b, 0, input.len());
        let order: Vec<u32> = b.info.iter().map(|i| i.codepoint).collect();
        assert_eq!(
            order,
            [
                0x1031, 0x1031, 0x103C, 0x1000, 0x1004, 0x103A, 0x1039, 0x1039, 0x1000, 0x103B,
                0x103D, 0x102D, 0x1036, 0x102F, 0x102C, 0x1036
            ]
        );
        // Each move merges the clusters it crosses: those of the glyphs
        // that moved before the base, and the anusvara's with the vowel
        // it moved before; the other glyphs keep theirs.
        let clusters: Vec<u32> = b.info.iter().map(|i| i.cluster).collect();
        assert_eq!(clusters[..11], [0; 11]);
        assert_eq!(clusters[11..], [11, 12, 12, 14, 15]);
    }

    #[test]
    fn a_kinzi_without_a_base_goes_after_the_glyph_that_follows_it() {
        let input = [0x1004, 0x103A, 0x1039, 0x102D];
        let mut b = buffer(&input);
        reorder_syllable(&mut b, 0, input.len());
        let order: Vec<u32> = b.info.iter().map(|i| i.codepoint).collect();
        assert_eq!(order, [0x102D, 0x1004, 0x103A, 0x1039]);
    }

    #[test]
    fn broken_syllables_start_with_a_mark() {
        assert!(starts_broken_syllable(&[0x102D]));
        assert!(!starts_broken_syllable(&[0x1000, 0x102D]));
        assert!(!starts_broken_syllable(&[0x200C]));
    }

    #[test]
    fn pre_base_vowels_reverse_with_their_selectors() {
        let input = [0x1000, 0x1031, 0xFE00, 0x1084, 0xFE01];
        let mut b = buffer(&input);
        reorder_syllable(&mut b, 0, input.len());
        let order: Vec<u32> = b.info.iter().map(|i| i.codepoint).collect();
        assert_eq!(order, [0x1084, 0xFE01, 0x1031, 0xFE00, 0x1000]);
    }
}

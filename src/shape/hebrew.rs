//! The Hebrew shaper (`docs/design.md`, Shaping): the default shaper's
//! pipeline, positioning by `GPOS` only when `GPOS` has the `hebr` script,
//! a meteg or below mark moved between a patah or qamats and the sheva or
//! hiriq after it, and, for fonts without `mark` positioning,
//! recomposition into the Alphabetic Presentation Forms (U+FB1D–U+FB4E)
//! that Unicode excludes from composition, so older fonts draw a letter
//! with its point as one glyph, as HarfBuzz's `hb-ot-shaper-hebrew.cc`
//! does.

use super::buffer::Buffer;

/// The modified combining classes
/// ([`super::unicode::modified_combining_class`]) of patah (class 17) and
/// of qamats and qamats qatan (18), the first marks [`reorder_marks`]
/// reads.
const PATAH_QAMATS: [u8; 2] = [20, 21];
/// The modified combining classes of sheva (class 10) and hiriq (14).
const SHEVA_HIRIQ: [u8; 2] = [22, 23];
/// The modified combining classes of meteg (class 22) and of every below
/// mark (220).
const METEG_BELOW: [u8; 2] = [25, 220];

/// Reorders the marks `start..end`, already sorted by modified combining
/// class, as HarfBuzz 15.2.0's Hebrew shaper does as a black box: a patah
/// or qamats followed by a sheva or hiriq and then a meteg or below mark
/// takes the meteg or below mark before the sheva or hiriq, merging their
/// clusters. The marks keep their classes, so the moved mark blocks the
/// sheva or hiriq from composing with the letter. No Unicode or Microsoft
/// text states the move; the SBL Hebrew manual has "the latest generation
/// of Hebrew shaping engines" perform "corrective mark ordering during
/// rendering". Sorted marks hold at most one such sequence.
/// O(end − start).
pub fn reorder_marks(buffer: &mut Buffer, start: usize, end: usize) {
    let class = |buffer: &Buffer, i: usize| buffer.info[i].combining_class();
    for i in start..end.saturating_sub(2) {
        if PATAH_QAMATS.contains(&class(buffer, i))
            && SHEVA_HIRIQ.contains(&class(buffer, i + 1))
            && METEG_BELOW.contains(&class(buffer, i + 2))
        {
            buffer.merge_clusters(i + 1, i + 3);
            buffer.info.swap(i + 1, i + 2);
            return;
        }
    }
}

/// Each presentation form as the pair it composes from, in the order
/// modified combining classes sort the points (shin and sin dots before
/// dagesh): the canonical decomposition of each form, and shin with a
/// shin or sin dot followed by dagesh.
const PRESENTATION_FORMS: [(u32, u32, u32); 36] = [
    (0x05D9, 0x05B4, 0xFB1D),
    (0x05F2, 0x05B7, 0xFB1F),
    (0x05E9, 0x05C1, 0xFB2A),
    (0x05E9, 0x05C2, 0xFB2B),
    (0xFB49, 0x05C1, 0xFB2C),
    (0xFB49, 0x05C2, 0xFB2D),
    (0xFB2A, 0x05BC, 0xFB2C),
    (0xFB2B, 0x05BC, 0xFB2D),
    (0x05D0, 0x05B7, 0xFB2E),
    (0x05D0, 0x05B8, 0xFB2F),
    (0x05D0, 0x05BC, 0xFB30),
    (0x05D1, 0x05BC, 0xFB31),
    (0x05D2, 0x05BC, 0xFB32),
    (0x05D3, 0x05BC, 0xFB33),
    (0x05D4, 0x05BC, 0xFB34),
    (0x05D5, 0x05BC, 0xFB35),
    (0x05D6, 0x05BC, 0xFB36),
    (0x05D8, 0x05BC, 0xFB38),
    (0x05D9, 0x05BC, 0xFB39),
    (0x05DA, 0x05BC, 0xFB3A),
    (0x05DB, 0x05BC, 0xFB3B),
    (0x05DC, 0x05BC, 0xFB3C),
    (0x05DE, 0x05BC, 0xFB3E),
    (0x05E0, 0x05BC, 0xFB40),
    (0x05E1, 0x05BC, 0xFB41),
    (0x05E3, 0x05BC, 0xFB43),
    (0x05E4, 0x05BC, 0xFB44),
    (0x05E6, 0x05BC, 0xFB46),
    (0x05E7, 0x05BC, 0xFB47),
    (0x05E8, 0x05BC, 0xFB48),
    (0x05E9, 0x05BC, 0xFB49),
    (0x05EA, 0x05BC, 0xFB4A),
    (0x05D5, 0x05B9, 0xFB4B),
    (0x05D1, 0x05BF, 0xFB4C),
    (0x05DB, 0x05BF, 0xFB4D),
    (0x05E4, 0x05BF, 0xFB4E),
];

/// The presentation form that `a` followed by the point `b` composes
/// to, if any. O(1): a search of 36 pairs.
pub fn compose(a: u32, b: u32) -> Option<u32> {
    PRESENTATION_FORMS
        .iter()
        .find(|&&(first, second, _)| first == a && second == b)
        .map(|&(_, _, form)| form)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::{Direction, GlyphInfo};
    use crate::shape::unicode::{modified_combining_class, set_props};
    use crate::unicode::normalize::{Form, normalize};

    fn nfd(text: &[u32]) -> String {
        let text: String = text.iter().map(|&c| char::from_u32(c).unwrap()).collect();
        normalize(&text, Form::Nfd).into_owned()
    }

    /// `text` as a buffer, each character its own cluster, its marks
    /// sorted by modified combining class.
    fn sorted(text: &[u32]) -> Buffer {
        let mut buffer = Buffer::new(text.len(), Direction::RightToLeft);
        let mut flags = 0;
        buffer.info = text
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut info = GlyphInfo::new(c, i as u32);
                set_props(&mut info, &mut flags);
                info
            })
            .collect();
        buffer.sort(1, text.len(), GlyphInfo::combining_class);
        buffer
    }

    fn order(buffer: &Buffer) -> Vec<(u32, u32)> {
        buffer.info[1..]
            .iter()
            .map(|info| (info.codepoint, info.cluster))
            .collect()
    }

    #[test]
    fn the_classes_read_are_the_points_modified_classes() {
        let modified = |c: u32, class: u8| modified_combining_class(c, class);
        assert_eq!(PATAH_QAMATS, [modified(0x5B7, 17), modified(0x5B8, 18)]);
        assert_eq!(SHEVA_HIRIQ, [modified(0x5B0, 10), modified(0x5B4, 14)]);
        assert_eq!(METEG_BELOW, [modified(0x5BD, 22), modified(0x596, 220)]);
    }

    #[test]
    fn a_meteg_or_below_mark_moves_between_patah_or_qamats_and_sheva_or_hiriq() {
        // Lamed, patah, hiriq, tipeha: the tipeha moves before the hiriq,
        // the two merging their clusters.
        let mut buffer = sorted(&[0x5DC, 0x5B7, 0x5B4, 0x596]);
        reorder_marks(&mut buffer, 1, 4);
        assert_eq!(order(&buffer), [(0x5B7, 1), (0x596, 2), (0x5B4, 2)]);
        // The moved marks keep their classes, out of sorted order.
        let classes: Vec<u8> = buffer.info[1..]
            .iter()
            .map(GlyphInfo::combining_class)
            .collect();
        assert_eq!(classes, [20, 220, 23]);
        // Typed hiriq, meteg, qamats, they sort to qamats, hiriq, meteg;
        // the meteg moves.
        let mut buffer = sorted(&[0x5DC, 0x5B4, 0x5BD, 0x5B8]);
        reorder_marks(&mut buffer, 1, 4);
        let marks: Vec<u32> = order(&buffer).iter().map(|m| m.0).collect();
        assert_eq!(marks, [0x5B8, 0x5BD, 0x5B4]);
        // Only the mark right after the sheva moves: qamats, sheva,
        // meteg, tipeha.
        let mut buffer = sorted(&[0x5DC, 0x5B8, 0x5B0, 0x5BD, 0x596]);
        reorder_marks(&mut buffer, 1, 5);
        let marks: Vec<u32> = order(&buffer).iter().map(|m| m.0).collect();
        assert_eq!(marks, [0x5B8, 0x5BD, 0x5B0, 0x596]);
        // Without a patah or qamats, and with an above mark (zinor, class
        // 228) in place of the below one, nothing moves.
        for text in [[0x5DC, 0x5B0, 0x5BD, 0x596], [0x5DC, 0x5B7, 0x5B0, 0x5AE]] {
            let mut buffer = sorted(&text);
            let before = order(&buffer);
            reorder_marks(&mut buffer, 1, 4);
            assert_eq!(order(&buffer), before);
        }
    }

    #[test]
    fn presentation_forms_decompose_to_their_pairs() {
        for (a, b, form) in PRESENTATION_FORMS {
            assert_eq!(nfd(&[form]), nfd(&[a, b]), "U+{form:04X}");
            assert_eq!(compose(a, b), Some(form));
        }
        assert_eq!(compose(0x05D7, 0x05BC), None);
    }
}

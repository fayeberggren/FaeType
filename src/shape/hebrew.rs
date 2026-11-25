//! The Hebrew shaper (`docs/design.md`, Shaping): the default shaper's
//! pipeline, positioning by `GPOS` only when `GPOS` has the `hebr` script,
//! and, for fonts without `mark` positioning, recomposition into the
//! Alphabetic Presentation Forms (U+FB1D–U+FB4E) that Unicode excludes
//! from composition, so older fonts draw a letter with its point as one
//! glyph, as HarfBuzz's `hb-ot-shaper-hebrew.cc` does.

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
    use crate::unicode::normalize::{Form, normalize};

    fn nfd(text: &[u32]) -> String {
        let text: String = text.iter().map(|&c| char::from_u32(c).unwrap()).collect();
        normalize(&text, Form::Nfd).into_owned()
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

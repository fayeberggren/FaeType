//! The Unicode properties shaping keeps per glyph (`docs/design.md`,
//! Shaping, step 2), as HarfBuzz's `hb-unicode.hh` and `hb-ot-layout.hh`
//! derive them: the general category, the modified combining class of
//! marks, HarfBuzz's narrowed default-ignorables with joiners and hidden
//! characters marked, and grapheme continuations.

use crate::unicode::props::{self, GeneralCategory};

use super::buffer::{GlyphInfo, scratch, uflag};

/// HarfBuzz's modified combining class: Hebrew, Arabic, Syriac, Telugu,
/// Thai, Lao, and Tibetan classes remapped so marks order as fonts
/// expect, and three Tai Tham and Tibetan marks moved. O(1).
pub fn modified_combining_class(codepoint: u32, class: u8) -> u8 {
    match codepoint {
        0x1A60 | 0x0FC6 => return 254,
        0x0F39 => return 127,
        _ => {}
    }
    match class {
        10 => 22,
        11 => 15,
        12 => 16,
        13 => 17,
        14 => 23,
        15 => 18,
        16 => 19,
        17 => 20,
        18 => 21,
        19 => 14,
        20 => 24,
        21 => 12,
        22 => 25,
        23 => 13,
        24 => 10,
        25 => 11,
        26 => 26,
        27 => 28,
        28 => 29,
        29 => 30,
        30 => 31,
        31 => 32,
        32 => 33,
        33 => 27,
        34 => 34,
        35 => 35,
        36 => 36,
        84 => 4,
        91 => 5,
        103 => 3,
        107 => 107,
        118 => 118,
        122 => 122,
        129 => 129,
        130 => 132,
        132 => 131,
        other => other,
    }
}

/// HarfBuzz's default-ignorables: `Default_Ignorable_Code_Point` without
/// the Hangul fillers U+115F, U+1160, U+3164, and U+FFA0, which fonts
/// draw, and without U+1BCA0–U+1BCA3. O(1).
pub fn is_default_ignorable(c: u32) -> bool {
    match c >> 16 {
        0 => match c >> 8 {
            0x00 => c == 0x00AD,
            0x03 => c == 0x034F,
            0x06 => c == 0x061C,
            0x17 => (0x17B4..=0x17B5).contains(&c),
            0x18 => (0x180B..=0x180F).contains(&c),
            0x20 => {
                (0x200B..=0x200F).contains(&c)
                    || (0x202A..=0x202E).contains(&c)
                    || (0x2060..=0x206F).contains(&c)
            }
            0xFE => (0xFE00..=0xFE0F).contains(&c) || c == 0xFEFF,
            0xFF => (0xFFF0..=0xFFF8).contains(&c),
            _ => false,
        },
        0x01 => (0x1D173..=0x1D17A).contains(&c),
        0x0E => (0xE0000..=0xE0FFF).contains(&c),
        _ => false,
    }
}

/// Variation selectors 1–256, which `cmap` format 14 maps; the Mongolian
/// free variation selectors are not among them.
pub fn is_variation_selector(c: u32) -> bool {
    (0xFE00..=0xFE0F).contains(&c) || (0xE0100..=0xE01EF).contains(&c)
}

/// The space fallback kind of a space character: 0 for none, else the
/// fraction of an em it is (1, 2, 3, 4, 5, 6, 16), or 17 for 4/18 em,
/// 18 for the space, 19 for a figure, 20 for punctuation, 21 for narrow,
/// as HarfBuzz's `space_t`. O(1).
pub fn space_fallback(c: u32) -> u8 {
    match c {
        0x0020 | 0x00A0 => SPACE,
        0x2000 | 0x2002 => 2,
        0x2001 | 0x2003 | 0x3000 => 1,
        0x2004 => 3,
        0x2005 => 4,
        0x2006 => 6,
        0x2007 => FIGURE,
        0x2008 => PUNCTUATION,
        0x2009 => 5,
        0x200A => 16,
        0x202F => NARROW,
        0x205F => EM_4_18,
        _ => 0,
    }
}

pub const EM_4_18: u8 = 17;
pub const SPACE: u8 = 18;
pub const FIGURE: u8 = 19;
pub const PUNCTUATION: u8 = 20;
pub const NARROW: u8 = 21;

/// Sets `info`'s Unicode properties from its code point, noting in the
/// run's `scratch` flags what it holds. O(1).
pub fn set_props(info: &mut GlyphInfo, scratch_flags: &mut u32) {
    let c = info.codepoint;
    let Some(ch) = char::from_u32(c) else {
        info.category = GeneralCategory::Cn;
        info.uflags = 0;
        info.combining = 0;
        return;
    };
    let properties = props::get(ch);
    info.category = properties.general_category;
    info.uflags = 0;
    info.combining = 0;
    if c < 0x80 {
        return;
    }
    if is_default_ignorable(c) {
        *scratch_flags |= scratch::HAS_DEFAULT_IGNORABLES;
        info.uflags |= uflag::IGNORABLE;
        match c {
            0x200C => info.uflags |= uflag::ZWNJ,
            0x200D => info.uflags |= uflag::ZWJ,
            0x180B..=0x180D | 0x180F | 0xE0020..=0xE007F => info.uflags |= uflag::HIDDEN,
            0x034F => {
                *scratch_flags |= scratch::HAS_CGJ;
                info.uflags |= uflag::HIDDEN;
            }
            _ => {}
        }
    }
    if info.is_mark_category() {
        *scratch_flags |= scratch::HAS_CONTINUATIONS;
        info.uflags |= uflag::CONTINUATION;
        info.combining = modified_combining_class(c, properties.canonical_combining_class);
    }
}

/// Whether `c` is a regional indicator.
pub fn is_regional_indicator(c: u32) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&c)
}

/// Whether `c` is Extended_Pictographic. O(1).
pub fn is_extended_pictographic(c: u32) -> bool {
    char::from_u32(c).is_some_and(|c| props::get(c).extended_pictographic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn properties_follow_harfbuzz() {
        let mut flags = 0;
        let mut acute = GlyphInfo::new(0x301, 0);
        set_props(&mut acute, &mut flags);
        assert_eq!(acute.combining_class(), 230);
        assert!(acute.is_continuation());
        // Hebrew sheva (10) sorts as 22.
        let mut sheva = GlyphInfo::new(0x5B0, 0);
        set_props(&mut sheva, &mut flags);
        assert_eq!(sheva.combining_class(), 22);
        let mut zwj = GlyphInfo::new(0x200D, 0);
        set_props(&mut zwj, &mut flags);
        assert!(zwj.is_zwj() && zwj.is_default_ignorable() && !zwj.is_zwnj());
        let mut cgj = GlyphInfo::new(0x34F, 0);
        set_props(&mut cgj, &mut flags);
        assert!(cgj.is_hidden());
        assert_ne!(flags & scratch::HAS_CGJ, 0);
        assert!(!is_default_ignorable(0x3164));
        assert_eq!(space_fallback(0x2003), 1);
        assert_eq!(space_fallback(0x1680), 0);
    }
}

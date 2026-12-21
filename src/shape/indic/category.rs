//! The Indic shaper's character classes (`docs/design.md`, Shaping): each
//! character's syllabic category, which the syllable machine reads, and
//! its position class, by which initial reordering sorts a syllable. Both
//! come from the UCD's `Indic_Syllabic_Category` and
//! `Indic_Positional_Category`, with the classes Microsoft's script
//! development specifications and the conformance data need where the UCD
//! differs from them.

use crate::unicode::props::{self, IndicPositionalCategory as Ipc, IndicSyllabicCategory as Isc};

/// A character's place in the syllable grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Category {
    /// Not part of an Indic syllable.
    X,
    /// A consonant other than Ra.
    C,
    /// An independent vowel.
    V,
    /// A nukta, or a mark that, like it, modifies the character before.
    N,
    /// A halant (virama).
    H,
    Zwnj,
    Zwj,
    /// A dependent vowel (matra).
    M,
    /// A syllable modifier: bindu, visarga, and the like.
    Sm,
    /// A syllable modifier that is spacing, such as the superscript
    /// digits, and so needs no base.
    SmPst,
    /// A Vedic accent or tone mark.
    A,
    /// A base for marks that is not a consonant, such as NBSP or a digit.
    Placeholder,
    DottedCircle,
    RegisterShifter,
    /// A repha encoded as a character of its own, as Malayalam's dot reph.
    Repha,
    /// The consonant Ra, which forms reph.
    Ra,
    /// A medial consonant.
    Cm,
    /// A character that takes marks without being a consonant, such as
    /// the avagraha.
    Symbol,
    /// A consonant with a stacker, such as the Kannada jihvamuliya.
    Cs,
    /// A post-base matra that a syllable modifier may come before.
    MPst,
}

impl Category {
    pub(super) const ALL: [Category; 20] = [
        Category::X,
        Category::C,
        Category::V,
        Category::N,
        Category::H,
        Category::Zwnj,
        Category::Zwj,
        Category::M,
        Category::Sm,
        Category::SmPst,
        Category::A,
        Category::Placeholder,
        Category::DottedCircle,
        Category::RegisterShifter,
        Category::Repha,
        Category::Ra,
        Category::Cm,
        Category::Symbol,
        Category::Cs,
        Category::MPst,
    ];

    /// The category stored as `value`, X for a value of none. O(1).
    pub fn from_u8(value: u8) -> Category {
        Category::ALL
            .get(usize::from(value))
            .copied()
            .unwrap_or(Category::X)
    }

    /// Whether the category is a consonant for base search: consonants,
    /// vowels, and the bases of standalone clusters.
    pub fn is_consonant(self) -> bool {
        matches!(
            self,
            Category::C
                | Category::Cs
                | Category::Ra
                | Category::Cm
                | Category::V
                | Category::Placeholder
                | Category::DottedCircle
        )
    }

    pub fn is_joiner(self) -> bool {
        matches!(self, Category::Zwj | Category::Zwnj)
    }

    pub fn is_matra(self) -> bool {
        matches!(self, Category::M | Category::MPst)
    }
}

/// Where a glyph sits in its syllable, in the order initial reordering
/// sorts syllables to: the specifications' reordering classes
/// (`BeforeHalf`, `AfterMain`, `BeforeSubscript`, `AfterSubscript`,
/// `BeforePostscript`, `AfterPostscript`) between the places of reph and
/// the consonant forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Position {
    Start,
    /// Ra that is to form reph, at the syllable's start.
    Reph,
    /// Left matras.
    BeforeHalf,
    /// Consonants before the base: half forms and the like.
    PreBase,
    Base,
    AfterMain,
    Above,
    BeforeSubscript,
    /// Below-base consonant forms.
    Below,
    AfterSubscript,
    BeforePostscript,
    /// Post-base consonant forms.
    PostBase,
    AfterPostscript,
    /// Syllable modifiers and Vedic signs.
    Modifier,
    End,
}

impl Position {
    const ALL: [Position; 15] = [
        Position::Start,
        Position::Reph,
        Position::BeforeHalf,
        Position::PreBase,
        Position::Base,
        Position::AfterMain,
        Position::Above,
        Position::BeforeSubscript,
        Position::Below,
        Position::AfterSubscript,
        Position::BeforePostscript,
        Position::PostBase,
        Position::AfterPostscript,
        Position::Modifier,
        Position::End,
    ];

    /// The position stored as `value`, End for a value of none. O(1).
    pub fn from_u8(value: u8) -> Position {
        Position::ALL
            .get(usize::from(value))
            .copied()
            .unwrap_or(Position::End)
    }
}

/// The category of each `Indic_Syllabic_Category`. O(1).
fn syllabic(category: Isc) -> Category {
    use Category::*;
    match category {
        Isc::Avagraha => Symbol,
        Isc::Bindu | Isc::GeminationMark | Isc::SyllableModifier | Isc::Visarga => Sm,
        Isc::BrahmiJoiningNumber | Isc::ConsonantPlaceholder | Isc::Number | Isc::NumberJoiner => {
            Placeholder
        }
        Isc::CantillationMark => A,
        Isc::Consonant
        | Isc::ConsonantDead
        | Isc::ConsonantHeadLetter
        | Isc::ConsonantInitialPostfixed => C,
        Isc::ConsonantFinal
        | Isc::ConsonantMedial
        | Isc::ConsonantSubjoined
        | Isc::ConsonantSucceedingRepha => Cm,
        // Killers draw like vowel signs.
        Isc::ConsonantKiller | Isc::PureKiller | Isc::VowelDependent => M,
        Isc::ConsonantPrecedingRepha => Repha,
        Isc::ConsonantWithStacker => Cs,
        Isc::InvisibleStacker | Isc::Virama => H,
        Isc::Joiner => Zwj,
        Isc::NonJoiner => Zwnj,
        Isc::Nukta | Isc::ToneMark => N,
        Isc::RegisterShifter => RegisterShifter,
        Isc::Vowel | Isc::VowelIndependent => V,
        Isc::ConsonantPrefixed
        | Isc::ModifyingLetter
        | Isc::Other
        | Isc::ReorderingKiller
        | Isc::ToneLetter => X,
    }
}

/// The categories that differ from the UCD's. O(1).
fn category_override(u: u32) -> Option<Category> {
    use Category::*;
    Some(match u {
        // Ra, the consonant that forms reph in the scripts with one.
        0x0930 | 0x09B0 | 0x09F0 | 0x0A30 | 0x0AB0 | 0x0B30 | 0x0BB0 | 0x0C30 | 0x0CB0 | 0x0D30 => {
            Ra
        }
        // The Devanagari grave and acute accents sit on the syllable as
        // the specifications' syllable modifiers do; the UCD gives them
        // no class.
        0x0953 | 0x0954 => Sm,
        // Grantha marks that Tamil text uses.
        0x11301..=0x11303 => Sm,
        0x1133B | 0x1133C => N,
        // The Gurmukhi vowel bearers take marks as consonants do.
        0x0A72 | 0x0A73 => C,
        // The generic bases of Microsoft's Myanmar specification.
        0x2015 | 0x2022 | 0x25FB..=0x25FE => Placeholder,
        // Vedic signs, which the specifications include in syllables
        // (their VD), that the UCD gives no class.
        0x1CE2..=0x1CE8 | 0x1CED => A,
        // Spacing signs that take marks, as the avagraha does, which as
        // the UCD's bindus would take dotted circles.
        0xA8F2..=0xA8F7 | 0x1CE9..=0x1CEC | 0x1CEE..=0x1CF1 => Symbol,
        // Gurmukhi Udaat goes with the vowel signs, as a consonant may
        // take both.
        0x0A51 => M,
        // Gurmukhi II, which text may encode after a bindi.
        0x0A40 => MPst,
        // The Gujarati shadda and the Oriya overline modify the character
        // before them, as a nukta does, so they keep their place.
        0x0AFB | 0x0B55 => N,
        // Spacing letters the UCD calls bindus, which take marks.
        0x09FC | 0x0C80 | 0x0D04 => Placeholder,
        0x25CC => DottedCircle,
        _ => return None,
    })
}

/// The position of each `Indic_Positional_Category` before matras are
/// placed: a sign of several parts takes its last part's. O(1).
fn positional(category: Ipc) -> Position {
    match category {
        Ipc::Left => Position::PreBase,
        Ipc::Top | Ipc::TopAndLeft => Position::Above,
        Ipc::Bottom | Ipc::BottomAndLeft | Ipc::TopAndBottom | Ipc::TopAndBottomAndLeft => {
            Position::Below
        }
        Ipc::Right
        | Ipc::BottomAndRight
        | Ipc::LeftAndRight
        | Ipc::TopAndBottomAndRight
        | Ipc::TopAndLeftAndRight
        | Ipc::TopAndRight => Position::PostBase,
        Ipc::Overstruck => Position::AfterMain,
        Ipc::VisualOrderLeft => Position::BeforeHalf,
        Ipc::NotApplicable => Position::End,
    }
}

/// The script block of a matra, for the reordering classes each
/// specification gives its matras.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Devanagari,
    Bengali,
    Gurmukhi,
    Gujarati,
    Oriya,
    Tamil,
    Telugu,
    Kannada,
    Malayalam,
    Other,
}

fn block(u: u32) -> Block {
    match u {
        0x0900..=0x097F => Block::Devanagari,
        0x0980..=0x09FF => Block::Bengali,
        0x0A00..=0x0A7F => Block::Gurmukhi,
        0x0A80..=0x0AFF => Block::Gujarati,
        0x0B00..=0x0B7F => Block::Oriya,
        0x0B80..=0x0BFF => Block::Tamil,
        0x0C00..=0x0C7F => Block::Telugu,
        0x0C80..=0x0CFF => Block::Kannada,
        0x0D00..=0x0D7F => Block::Malayalam,
        _ => Block::Other,
    }
}

/// The reordering class of matra `u` placed at `position`, as each
/// script's specification lists its matras' classes ("Character
/// reordering classes"): left matras go before the half forms; the
/// others after the subjoined or post-base consonants, Oriya's top
/// matras after the main consonant, and Telugu's and Kannada's before
/// their subjoined consonants, but for the vocalic R and L signs and
/// Kannada's length marks. O(1).
fn matra_position(u: u32, position: Position) -> Position {
    use Position::*;
    let block = block(u);
    match position {
        PreBase | BeforeHalf => BeforeHalf,
        PostBase => match block {
            Block::Devanagari | Block::Other => AfterSubscript,
            Block::Telugu if u <= 0x0C42 => BeforeSubscript,
            Block::Telugu => AfterSubscript,
            Block::Kannada if !(0x0CC3..=0x0CD6).contains(&u) => BeforeSubscript,
            Block::Kannada => AfterSubscript,
            _ => AfterPostscript,
        },
        Above => match block {
            Block::Oriya => AfterMain,
            Block::Telugu | Block::Kannada => BeforeSubscript,
            Block::Gurmukhi => AfterPostscript,
            _ => AfterSubscript,
        },
        Below => match block {
            Block::Gurmukhi | Block::Gujarati | Block::Tamil | Block::Malayalam => AfterPostscript,
            Block::Telugu | Block::Kannada => BeforeSubscript,
            _ => AfterSubscript,
        },
        other => other,
    }
}

/// Whether the character `u` may be part of an Indic syllable: those of
/// the blocks of the nine scripts, of the Vedic signs, and of the Latin
/// digits and punctuation, but none of other scripts. O(1).
fn in_indic_block(u: u32) -> bool {
    matches!(
        u,
        0x0000..=0x00FF
            | 0x0900..=0x0D7F
            | 0x1CD0..=0x1CFF
            | 0x2000..=0x209F
            | 0xA8E0..=0xA8FF
            | 0x11B00..=0x11B5F
            | 0x11DF0..=0x11DFF
    )
}

/// The category and position of `c`. O(1).
pub fn properties(c: char) -> (Category, Position) {
    let u = c as u32;
    let p = props::get(c);
    let category = match category_override(u) {
        Some(category) => category,
        None if !in_indic_block(u) => Category::X,
        None => match syllabic(p.indic_syllabic_category) {
            Category::Sm if p.indic_positional_category == Ipc::NotApplicable => Category::SmPst,
            category => category,
        },
    };
    let position = match category {
        _ if category.is_consonant() => Position::Base,
        Category::M | Category::MPst => matra_position(u, positional(p.indic_positional_category)),
        Category::Sm | Category::SmPst | Category::A | Category::Symbol => Position::Modifier,
        Category::RegisterShifter => positional(p.indic_positional_category),
        _ => Position::End,
    };
    let position = match u {
        // Below the consonant, before the vowel signs above.
        0x0A51 => Position::Below,
        // The Oriya specification's class for its candrabindu.
        0x0B01 => Position::BeforeSubscript,
        _ => position,
    };
    (category, position)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(u: u32) -> (Category, Position) {
        properties(char::from_u32(u).unwrap())
    }

    #[test]
    fn letters_signs_and_joiners_take_their_classes() {
        use Category::*;
        use Position::*;
        assert_eq!(of(0x0915), (C, Base));
        assert_eq!(of(0x0930), (Ra, Base));
        assert_eq!(of(0x0905), (V, Base));
        assert_eq!(of(0x094D), (H, End));
        assert_eq!(of(0x093C), (N, End));
        assert_eq!(of(0x0902), (Sm, Modifier));
        assert_eq!(of(0x0951), (A, Modifier));
        assert_eq!(of(0x093D), (Symbol, Modifier));
        assert_eq!(of(0x00A0), (Placeholder, Base));
        assert_eq!(of(0x25CC), (DottedCircle, Base));
        assert_eq!(of(0x200C), (Zwnj, End));
        assert_eq!(of(0x200D), (Zwj, End));
        assert_eq!(of(0x0D4E), (Repha, End));
        assert_eq!(of(0x0A75), (Cm, Base));
        assert_eq!(of(0x0CF1), (Cs, Base));
        assert_eq!(of(0x0041), (X, End));
        // Gurmukhi iri; a superscript digit; Grantha signs Tamil uses.
        assert_eq!(of(0x0A72), (C, Base));
        assert_eq!(of(0x00B2), (SmPst, Modifier));
        assert_eq!(of(0x11303), (Sm, Modifier));
        assert_eq!(of(0x1133C), (N, End));
        assert_eq!(of(0x2022), (Placeholder, Base));
        // Letters and signs of other scripts are in no syllable.
        for u in [0x0D9A, 0x0E47, 0x1000, 0x11315] {
            assert_eq!(of(u), (X, End), "U+{u:04X}");
        }
    }

    #[test]
    fn matras_take_their_scripts_reordering_classes() {
        use Position::*;
        // Devanagari: I before the half forms, the others after the
        // subjoined consonants.
        assert_eq!(of(0x093F).1, BeforeHalf);
        for u in [0x093E, 0x0940, 0x0941, 0x0945, 0x0948] {
            assert_eq!(of(u).1, AfterSubscript, "U+{u:04X}");
        }
        // Bengali AA after the post-base consonants, U after the
        // subjoined ones.
        assert_eq!(of(0x09BE).1, AfterPostscript);
        assert_eq!(of(0x09C1).1, AfterSubscript);
        // Oriya I and the AI length mark after the main consonant.
        assert_eq!(of(0x0B3F).1, AfterMain);
        assert_eq!(of(0x0B56).1, AfterMain);
        assert_eq!(of(0x0B01).1, BeforeSubscript);
        // Telugu and Kannada before the subjoined consonants, but the
        // vocalic R signs and Kannada's length marks after them.
        assert_eq!(of(0x0C3E).1, BeforeSubscript);
        assert_eq!(of(0x0C43).1, AfterSubscript);
        assert_eq!(of(0x0CC1).1, BeforeSubscript);
        assert_eq!(of(0x0CD5).1, AfterSubscript);
        // Malayalam E before the base, AA after the post-base forms.
        assert_eq!(of(0x0D46).1, BeforeHalf);
        assert_eq!(of(0x0D3E).1, AfterPostscript);
        // Gurmukhi EE, U, and AA after the post-base consonants.
        assert_eq!(of(0x0A47).1, AfterPostscript);
        assert_eq!(of(0x0A41).1, AfterPostscript);
        assert_eq!(of(0x0A3E).1, AfterPostscript);
        assert_eq!(of(0x0A51), (Category::M, Below));
        assert_eq!(of(0x0A40), (Category::MPst, AfterPostscript));
    }

    #[test]
    fn stored_values_round_trip() {
        for category in Category::ALL {
            assert_eq!(Category::from_u8(category as u8), category);
        }
        for position in Position::ALL {
            assert_eq!(Position::from_u8(position as u8), position);
        }
    }
}

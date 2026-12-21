//! The Universal Shaping Engine's character classes (`docs/design.md`,
//! Shaping), derived from `General_Category`, `Joining_Type`,
//! `Indic_Syllabic_Category`, and `Indic_Positional_Category`, the two
//! Indic properties as Microsoft's `IndicSyllabicCategory-Additional.txt`
//! and `IndicPositionalCategory-Additional.txt` override them
//! (`src/shape/tables/universal.rs`), as Microsoft's specification
//! ("Character classification") derives them and with HarfBuzz's
//! refinements of its classes, which the grammar ([`super::machine`])
//! needs:
//!
//! - a default-ignorable mark, such as CGJ or a variation selector, and
//!   ZWJ share a class the grammar does not read;
//! - the halants divide into those of `Virama` (H), the invisible
//!   stackers (IS), the Tai Tham sakot U+1A60 (Sk), and the Sinhala
//!   al-lakuna U+0DCA (HVM), the last part of the split vowels U+0DDA and
//!   U+0DDD, which may also follow the vowels;
//! - the final modifiers divide by position, and the marks of symbols are
//!   a class of their own;
//! - `Consonant_Initial_Postfixed`, which the specification does not
//!   name, is a medial consonant;
//! - a character of joining type C, D, L, or R is a base, whatever its
//!   syllabic category but for ZWJ;
//! - spaces are apart from the other characters outside the classes, which
//!   are O, symbols and characters of other scripts alike: a space takes no
//!   marks;
//! - a split vowel's place is its first part's, and a mark at a place that
//!   its class has no row for is below;
//! - the characters of the scripts that shape elsewhere whatever the font
//!   (Arabic, Syriac, Samaritan, Thai, and Lao) are outside the classes.

use crate::unicode::props::{
    self, GeneralCategory as Gc, IndicPositionalCategory as Ipc, IndicSyllabicCategory as Isc,
    JoiningType, Script,
};

use super::super::unicode::is_default_ignorable;

#[path = "../tables/universal.rs"]
mod overrides;

/// A syllabic category: the UCD's `Indic_Syllabic_Category`, or a value
/// only Microsoft's overrides use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Syllabic {
    Ucd(Isc),
    ConsonantFinalModifier,
    /// A mark on a symbol.
    SymbolModifier,
    /// The specification's extended syllabic categories (ESC) of
    /// hieroglyphic scripts.
    Hieroglyph,
    HieroglyphJoiner,
    HieroglyphMarkBegin,
    HieroglyphMarkEnd,
    HieroglyphSegmentBegin,
    HieroglyphSegmentEnd,
    HieroglyphMirror,
    HieroglyphModifier,
}

/// A character's class, with its positional subclass, by the
/// specification's sigla.
#[allow(clippy::upper_case_acronyms)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Category {
    /// OTHER: symbols, punctuation, and characters of other scripts.
    O,
    /// BASE.
    B,
    /// BASE_NUM, a number a number joiner stacks.
    N,
    /// BASE_OTHER, a generic base.
    GB,
    /// A space, but for the no-break space, a generic base.
    SP,
    /// CGJ, the variation selectors, and ZWJ.
    CGJ,
    ZWNJ,
    /// The word joiner and the other default-ignorable characters.
    WJ,
    /// CONS_MOD above and below.
    CMAbv,
    CMBlw,
    /// CONS_SUB.
    SUB,
    /// CONS_WITH_STACKER.
    CS,
    /// REPHA.
    R,
    /// HALANT.
    H,
    /// HALANT_NUM.
    HN,
    /// A halant that may also follow the vowels.
    HVM,
    /// An invisible stacker.
    IS,
    /// The Tai Tham sakot, a halant that may also stack a consonant after
    /// the vowels.
    Sk,
    /// A reordering killer.
    RK,
    /// CONS_MED above, below, before, and after.
    MAbv,
    MBlw,
    MPre,
    MPst,
    /// VOWEL above, below, before, and after.
    VAbv,
    VBlw,
    VPre,
    VPst,
    /// VOWEL_MOD above, below, before, and after.
    VMAbv,
    VMBlw,
    VMPre,
    VMPst,
    /// CONS_FINAL above, below, and after.
    FAbv,
    FBlw,
    FPst,
    /// CONS_FINAL_MOD above, below, and without a place.
    FMAbv,
    FMBlw,
    FMPst,
    /// SYM_MOD above and below.
    SMAbv,
    SMBlw,
    /// HIEROGLYPH, its joiner, mirror, and modifier, and the beginning and
    /// end of a segment.
    G,
    J,
    HR,
    HM,
    SB,
    SE,
}

impl Category {
    const ALL: [Category; 45] = [
        Category::O,
        Category::B,
        Category::N,
        Category::GB,
        Category::SP,
        Category::CGJ,
        Category::ZWNJ,
        Category::WJ,
        Category::CMAbv,
        Category::CMBlw,
        Category::SUB,
        Category::CS,
        Category::R,
        Category::H,
        Category::HN,
        Category::HVM,
        Category::IS,
        Category::Sk,
        Category::RK,
        Category::MAbv,
        Category::MBlw,
        Category::MPre,
        Category::MPst,
        Category::VAbv,
        Category::VBlw,
        Category::VPre,
        Category::VPst,
        Category::VMAbv,
        Category::VMBlw,
        Category::VMPre,
        Category::VMPst,
        Category::FAbv,
        Category::FBlw,
        Category::FPst,
        Category::FMAbv,
        Category::FMBlw,
        Category::FMPst,
        Category::SMAbv,
        Category::SMBlw,
        Category::G,
        Category::J,
        Category::HR,
        Category::HM,
        Category::SB,
        Category::SE,
    ];

    /// The category stored as `value`, O for a value of none. O(1).
    pub fn from_u8(value: u8) -> Category {
        Category::ALL
            .get(usize::from(value))
            .copied()
            .unwrap_or(Category::O)
    }
}

/// The value of `u` in a sorted table of disjoint ranges. O(log ranges).
fn lookup<T: Copy>(table: &[(u32, u32, T)], u: u32) -> Option<T> {
    let i = table.partition_point(|&(_, last, _)| last < u);
    table
        .get(i)
        .filter(|&&(first, _, _)| first <= u)
        .map(|&(_, _, value)| value)
}

/// The syllabic category of `c`, as the overrides give it. Vedic tone
/// marks and Tibetan signs that the UCD places but gives no syllabic
/// category take their neighbours'. O(log overrides).
pub fn syllabic(c: char) -> Syllabic {
    lookup(&overrides::SYLLABIC, c as u32).unwrap_or_else(|| {
        Syllabic::Ucd(match c as u32 {
            0x0F18 | 0x0F19 | 0x0F3E | 0x0F3F => Isc::VowelDependent,
            0x1CE2..=0x1CE8 => Isc::CantillationMark,
            0x1CED => Isc::ToneMark,
            _ => props::get(c).indic_syllabic_category,
        })
    })
}

/// The positional category of `c`, as the overrides give it. The Grantha
/// anusvara and visarga and the Tirhuta visarga, which the UCD places
/// after the base, may come before the marks above it, so they class with
/// those. O(log overrides).
pub fn positional(c: char) -> Ipc {
    if matches!(c, '\u{11302}' | '\u{11303}' | '\u{114C1}') {
        return Ipc::Top;
    }
    lookup(&overrides::POSITIONAL, c as u32).unwrap_or(props::get(c).indic_positional_category)
}

/// Where a mark sits, by the specification's four cardinal positions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Above,
    Below,
    Pre,
    Post,
}

/// The cardinal position of `position`, as the specification's subclass
/// rows group the positions. O(1).
fn place(position: Ipc) -> Place {
    match position {
        Ipc::Top | Ipc::TopAndBottom | Ipc::TopAndBottomAndRight | Ipc::TopAndRight => Place::Above,
        Ipc::Left
        | Ipc::TopAndLeft
        | Ipc::TopAndLeftAndRight
        | Ipc::LeftAndRight
        | Ipc::TopAndBottomAndLeft
        | Ipc::VisualOrderLeft => Place::Pre,
        Ipc::Right => Place::Post,
        Ipc::Bottom
        | Ipc::BottomAndRight
        | Ipc::BottomAndLeft
        | Ipc::Overstruck
        | Ipc::NotApplicable => Place::Below,
    }
}

/// The class of a mark at `position` among `classes`, those above, below,
/// before, and after the base. O(1).
fn by_place(position: Ipc, classes: [Category; 4]) -> Category {
    let [above, below, pre, post] = classes;
    match place(position) {
        Place::Above => above,
        Place::Below => below,
        Place::Pre => pre,
        Place::Post => post,
    }
}

/// The class of a final modifier at `position`: one that no place is
/// given for, such as the Batak and Lepcha ones, follows its cluster.
/// O(1).
fn final_modifier(position: Ipc) -> Category {
    match position {
        Ipc::NotApplicable => Category::FMPst,
        _ => by_place(position, [FMAbv, FMBlw, FMBlw, FMBlw]),
    }
}

use Category::*;

/// The class of `c`. O(log overrides).
pub fn category(c: char) -> Category {
    let u = c as u32;
    let properties = props::get(c);
    let gc = properties.general_category;
    let ignorable = is_default_ignorable(u);
    let position = positional(c);
    match u {
        0x0DCA => return HVM,
        0x1A60 => return Sk,
        _ if ignorable && matches!(gc, Gc::Mn | Gc::Mc | Gc::Me) => return CGJ,
        _ => {}
    }
    if matches!(
        properties.script,
        Script::Arabic | Script::Syriac | Script::Samaritan | Script::Thai | Script::Lao
    ) {
        return O;
    }
    let isc = match syllabic(c) {
        Syllabic::Ucd(isc) => isc,
        Syllabic::ConsonantFinalModifier => return final_modifier(position),
        Syllabic::SymbolModifier => return by_place(position, [SMAbv, SMBlw, SMBlw, SMBlw]),
        Syllabic::Hieroglyph => return G,
        Syllabic::HieroglyphJoiner => return J,
        Syllabic::HieroglyphMarkBegin | Syllabic::HieroglyphSegmentBegin => return SB,
        Syllabic::HieroglyphMarkEnd | Syllabic::HieroglyphSegmentEnd => return SE,
        Syllabic::HieroglyphMirror => return HR,
        Syllabic::HieroglyphModifier => return HM,
    };
    if isc == Isc::Joiner {
        return CGJ;
    }
    if matches!(
        properties.joining_type,
        JoiningType::C | JoiningType::D | JoiningType::L | JoiningType::R
    ) {
        return B;
    }
    let letter = gc == Gc::Lo;
    match isc {
        Isc::Number
        | Isc::Consonant
        | Isc::ConsonantHeadLetter
        | Isc::ToneLetter
        | Isc::VowelIndependent => B,
        Isc::Avagraha
        | Isc::Bindu
        | Isc::ConsonantFinal
        | Isc::ConsonantMedial
        | Isc::ConsonantSubjoined
        | Isc::Vowel
        | Isc::VowelDependent
            if letter =>
        {
            B
        }
        Isc::BrahmiJoiningNumber => N,
        Isc::ConsonantPlaceholder => GB,
        Isc::NonJoiner => ZWNJ,
        Isc::Nukta | Isc::GeminationMark | Isc::ConsonantKiller => {
            by_place(position, [CMAbv, CMBlw, CMBlw, CMBlw])
        }
        Isc::ConsonantSubjoined => SUB,
        Isc::ConsonantWithStacker => CS,
        Isc::ConsonantPrecedingRepha | Isc::ConsonantPrefixed => R,
        Isc::Virama => H,
        Isc::NumberJoiner => HN,
        Isc::InvisibleStacker => IS,
        Isc::ReorderingKiller => RK,
        Isc::ConsonantMedial | Isc::ConsonantInitialPostfixed => {
            by_place(position, [MAbv, MBlw, MPre, MPst])
        }
        Isc::Vowel | Isc::VowelDependent | Isc::PureKiller => {
            by_place(position, [VAbv, VBlw, VPre, VPst])
        }
        Isc::Bindu
        | Isc::ToneMark
        | Isc::CantillationMark
        | Isc::RegisterShifter
        | Isc::Visarga => by_place(position, [VMAbv, VMBlw, VMPre, VMPst]),
        Isc::ConsonantFinal | Isc::ConsonantSucceedingRepha => {
            by_place(position, [FAbv, FBlw, FBlw, FPst])
        }
        Isc::SyllableModifier => final_modifier(position),
        Isc::Avagraha | Isc::ConsonantDead | Isc::ModifyingLetter | Isc::Joiner | Isc::Other => {
            match gc {
                Gc::Zs => SP,
                _ if ignorable && isc == Isc::Other => WJ,
                _ => O,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(u: u32) -> Category {
        category(char::from_u32(u).unwrap())
    }

    #[test]
    fn letters_and_signs_take_their_classes() {
        // Balinese KA, the adeg adeg, taling, and ulu.
        assert_eq!(of(0x1B13), B);
        assert_eq!(of(0x1B44), H);
        assert_eq!(of(0x1B3E), VPre);
        assert_eq!(of(0x1B36), VAbv);
        // Javanese cakra and pengkal, as the overrides place them.
        assert_eq!(of(0xA9BF), MBlw);
        assert_eq!(of(0xA9BE), MPst);
        // The Ahom medial ra, before the base as the Myanmar one is.
        assert_eq!(of(0x1171E), MPre);
        // Tibetan subjoined KA; the overrides' I below and U above.
        assert_eq!(of(0x0F90), SUB);
        assert_eq!(of(0x0F72), VBlw);
        assert_eq!(of(0x0F74), VAbv);
        // The Malayalam dot reph, Brahmi numbers, and the number joiner.
        assert_eq!(of(0x0D4E), R);
        assert_eq!(of(0x11052), N);
        assert_eq!(of(0x1107F), HN);
        // Joining letters are bases; ZWJ, though join-causing, is not.
        assert_eq!(of(0x1820), B);
        assert_eq!(of(0x07CA), B);
        assert_eq!(of(0x200D), CGJ);
        assert_eq!(of(0x200C), ZWNJ);
        // The halants, and a stacker without a sign of its own.
        assert_eq!(of(0x0DCA), HVM);
        assert_eq!(of(0x1A60), Sk);
        assert_eq!(of(0x1BAB), IS);
        // Default-ignorable marks and other characters.
        assert_eq!(of(0x034F), CGJ);
        assert_eq!(of(0xFE00), CGJ);
        assert_eq!(of(0x180B), CGJ);
        assert_eq!(of(0x2060), WJ);
        // A generic base, and the dotted circle, a base.
        assert_eq!(of(0x00A0), GB);
        assert_eq!(of(0x25CC), B);
        // Lepcha ran, which only the overrides class, is above; a Limbu
        // final modifier is below; a superscript digit has no place.
        assert_eq!(of(0x1C36), FMAbv);
        assert_eq!(of(0x193B), FMBlw);
        assert_eq!(of(0x00B2), FMPst);
        // Signs without a syllabic category, or placed as others are.
        assert_eq!(of(0x0F3F), VPre);
        assert_eq!(of(0x1CE2), VMBlw);
        assert_eq!(of(0x11302), VMAbv);
        // Letters that never shape here.
        assert_eq!(of(0x0628), O);
        assert_eq!(of(0x0E01), O);
        // Hieroglyphs.
        assert_eq!(of(0x13000), G);
        assert_eq!(of(0x13430), J);
        assert_eq!(of(0x13437), SB);
        assert_eq!(of(0x13438), SE);
        // Spaces, and what is outside every class.
        assert_eq!(of(0x0020), SP);
        assert_eq!(of(0x3000), SP);
        assert_eq!(of(0x0F15), O);
        assert_eq!(of(0x0F0B), O);
        assert_eq!(of(0x0041), O);
        assert_eq!(of(0x0378), O);
    }

    #[test]
    fn stored_values_round_trip() {
        for category in Category::ALL {
            assert_eq!(Category::from_u8(category as u8), category);
        }
    }

    #[test]
    fn override_tables_are_sorted_and_disjoint() {
        for pair in overrides::SYLLABIC.windows(2) {
            assert!(pair[0].1 < pair[1].0);
        }
        for pair in overrides::POSITIONAL.windows(2) {
            assert!(pair[0].1 < pair[1].0);
        }
        assert_eq!(syllabic('\u{0F71}'), Syllabic::Ucd(Isc::Nukta));
        assert_eq!(positional('\u{0F72}'), Ipc::Bottom);
    }
}

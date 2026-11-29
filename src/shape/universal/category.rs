//! The Universal Shaping Engine's character classes (`docs/design.md`,
//! Shaping), derived as Microsoft's specification ("Character
//! classification") derives them: from `General_Category`,
//! `Joining_Type`, `Indic_Syllabic_Category`, and
//! `Indic_Positional_Category`, the two Indic properties as Microsoft's
//! `IndicSyllabicCategory-Additional.txt` and
//! `IndicPositionalCategory-Additional.txt` override them
//! (`src/shape/tables/universal.rs`).
//!
//! The specification's table leaves a few orders and values open; this
//! module settles them so:
//!
//! - the classes defined by code point (CGJ, WJ, VS, and the generic bases
//!   U+2015, U+2022, U+25FB–U+25FE) come first, then the joiners by
//!   syllabic category, as ZWJ's `Joining_Type` C would make it a base;
//! - the Mongolian free variation selectors U+180B–U+180D and U+180F,
//!   variation selectors as U+FE00–U+FE0F are, are VS, so they stay in the
//!   cluster of the letter they select a form of; the Sharada separator
//!   U+111C8 is a generic base, as the sandhi mark U+111C9 goes with it
//!   (Unicode's WG2 N4330);
//! - the Sinhala al-lakuna U+0DCA, which ends the split vowels U+0DDA and
//!   U+0DDD, is HVM, a halant that may also follow the vowels, and the
//!   Tai Tham sakot U+1A60 is Sk, a halant that may also stack a
//!   consonant after them, as the conformance data needs;
//! - a character of joining type C, D, L, or R is a base, before the
//!   syllabic categories;
//! - the syllabic categories decide before the general category, so a
//!   punctuation mark with a syllabic category (Tibetan's head marks, the
//!   Mongolian birga) takes it;
//! - the overrides' `Consonant_Final_Modifier` and `Symbol_Modifier`,
//!   which the table names no UCD value of, are the classes they are named
//!   for, CONS_FINAL_MOD (FM) and CONS_MOD; the UCD's
//!   `Consonant_Initial_Postfixed`, a consonant sign after the initial
//!   one, which the table does not name, is CONS_MED;
//! - a positional subclass the table names no row for takes the row whose
//!   group lists its position: a split vowel's positions group under its
//!   first part (VAbv for top and bottom or top and right, VPre for left
//!   and right), an overstruck consonant modifier is below as overstruck
//!   vowels and vowel modifiers are, and a mark without a position the
//!   table lists is below; of the two positions no row lists, bottom and
//!   left is below and top, bottom, and left is before the base, as
//!   Microsoft's overrides place the Javanese cakra U+A9BF and the
//!   Myanmar medial ra U+103C, which have them in the UCD.
//!
//! Characters the table classes as none of these are IND (BASE_IND) in
//! the run's own script and O (OTHER) in the Common and Inherited
//! scripts; both form clusters of their own.

use crate::unicode::props::{
    self, GeneralCategory as Gc, IndicPositionalCategory as Ipc, IndicSyllabicCategory as Isc,
    JoiningType, Script,
};

#[path = "../tables/universal.rs"]
mod overrides;

/// A syllabic category: the UCD's `Indic_Syllabic_Category`, or a value
/// only Microsoft's overrides use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Syllabic {
    Ucd(Isc),
    ConsonantFinalModifier,
    /// A mark on a symbol, which the specification classes CONS_MOD.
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

/// A character's class, with its positional subclass, as the
/// specification's sigla name them.
#[allow(clippy::upper_case_acronyms)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Category {
    /// OTHER: Common characters and spaces.
    O,
    /// BASE.
    B,
    CGJ,
    /// CONS_MOD above and below.
    CMAbv,
    CMBlw,
    /// CONS_WITH_STACKER.
    CS,
    /// CONS_FINAL above, below, and after.
    FAbv,
    FBlw,
    FPst,
    /// CONS_FINAL_MOD.
    FM,
    /// HIEROGLYPH.
    G,
    /// BASE_OTHER, a generic base.
    GB,
    /// HALANT.
    H,
    /// HIEROGLYPH_MOD.
    HM,
    /// HALANT_NUM.
    HN,
    /// HIEROGLYPH_MIRROR.
    HR,
    /// BASE_IND.
    IND,
    /// HIEROGLYPH_JOINER.
    J,
    /// CONS_MED above, below, before, and after.
    MAbv,
    MBlw,
    MPre,
    MPst,
    /// BASE_NUM.
    N,
    /// REPHA.
    R,
    /// Reordering killer.
    RK,
    /// Reserved: unassigned code points.
    Rsv,
    /// SYM.
    S,
    /// HIEROGLYPH_SEGMENT_BEGIN.
    SB,
    /// HIEROGLYPH_SEGMENT_END.
    SE,
    /// CONS_SUB.
    SUB,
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
    /// VARIATION_SELECTOR.
    VS,
    /// Word joiner.
    WJ,
    ZWJ,
    ZWNJ,
    /// A halant that may also follow the vowels: the Sinhala al-lakuna,
    /// the last part of the split vowels U+0DDA and U+0DDD.
    HVM,
    /// The Tai Tham sakot, a halant that may also stack a consonant
    /// after the vowels.
    Sk,
}

impl Category {
    const ALL: [Category; 44] = [
        Category::O,
        Category::B,
        Category::CGJ,
        Category::CMAbv,
        Category::CMBlw,
        Category::CS,
        Category::FAbv,
        Category::FBlw,
        Category::FPst,
        Category::FM,
        Category::G,
        Category::GB,
        Category::H,
        Category::HM,
        Category::HN,
        Category::HR,
        Category::IND,
        Category::J,
        Category::MAbv,
        Category::MBlw,
        Category::MPre,
        Category::MPst,
        Category::N,
        Category::R,
        Category::RK,
        Category::Rsv,
        Category::S,
        Category::SB,
        Category::SE,
        Category::SUB,
        Category::VAbv,
        Category::VBlw,
        Category::VPre,
        Category::VPst,
        Category::VMAbv,
        Category::VMBlw,
        Category::VMPre,
        Category::VMPst,
        Category::VS,
        Category::WJ,
        Category::ZWJ,
        Category::ZWNJ,
        Category::HVM,
        Category::Sk,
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

/// The syllabic category of `c`, as the overrides give it. O(log
/// overrides).
pub fn syllabic(c: char) -> Syllabic {
    lookup(&overrides::SYLLABIC, c as u32)
        .unwrap_or(Syllabic::Ucd(props::get(c).indic_syllabic_category))
}

/// The positional category of `c`, as the overrides give it. O(log
/// overrides).
pub fn positional(c: char) -> Ipc {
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

/// The class of a mark of `kind`, one of four by place (above, below,
/// before, after); consonant modifiers have no place before or after the
/// base in the specification and are kept above or below.
fn by_place(position: Ipc, kind: [Category; 4]) -> Category {
    let [above, below, pre, post] = kind;
    match place(position) {
        Place::Above => above,
        Place::Below => below,
        Place::Pre => pre,
        Place::Post => post,
    }
}

/// The class of `c`. O(log overrides).
pub fn category(c: char) -> Category {
    use Category::*;
    let u = c as u32;
    let properties = props::get(c);
    let gc = properties.general_category;
    let syllabic = syllabic(c);
    let position = positional(c);
    match u {
        0x034F => return CGJ,
        0x2060 => return WJ,
        0xFE00..=0xFE0F | 0x180B..=0x180D | 0x180F => return VS,
        0x2015 | 0x2022 | 0x25FB..=0x25FE | 0x111C8 => return GB,
        0x0DCA => return HVM,
        0x1A60 => return Sk,
        _ => {}
    }
    let isc = match syllabic {
        Syllabic::Ucd(isc) => isc,
        Syllabic::ConsonantFinalModifier => return FM,
        Syllabic::SymbolModifier => return by_place(position, [CMAbv, CMBlw, CMBlw, CMBlw]),
        Syllabic::Hieroglyph => return G,
        Syllabic::HieroglyphJoiner => return J,
        Syllabic::HieroglyphMarkBegin | Syllabic::HieroglyphSegmentBegin => return SB,
        Syllabic::HieroglyphMarkEnd | Syllabic::HieroglyphSegmentEnd => return SE,
        Syllabic::HieroglyphMirror => return HR,
        Syllabic::HieroglyphModifier => return HM,
    };
    match isc {
        Isc::Joiner => return ZWJ,
        Isc::NonJoiner => return ZWNJ,
        _ => {}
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
        Isc::Nukta | Isc::GeminationMark | Isc::ConsonantKiller => {
            by_place(position, [CMAbv, CMBlw, CMBlw, CMBlw])
        }
        Isc::ConsonantWithStacker => CS,
        Isc::ConsonantFinal | Isc::ConsonantSucceedingRepha => {
            by_place(position, [FAbv, FBlw, FBlw, FPst])
        }
        Isc::SyllableModifier => FM,
        Isc::ConsonantPlaceholder => GB,
        Isc::Virama | Isc::InvisibleStacker => H,
        Isc::NumberJoiner => HN,
        Isc::ConsonantDead | Isc::ModifyingLetter => IND,
        Isc::ConsonantMedial | Isc::ConsonantInitialPostfixed => {
            by_place(position, [MAbv, MBlw, MPre, MPst])
        }
        Isc::BrahmiJoiningNumber => N,
        Isc::ConsonantPrecedingRepha | Isc::ConsonantPrefixed => R,
        Isc::ReorderingKiller => RK,
        Isc::ConsonantSubjoined => SUB,
        Isc::Vowel | Isc::VowelDependent | Isc::PureKiller => {
            by_place(position, [VAbv, VBlw, VPre, VPst])
        }
        Isc::Bindu
        | Isc::ToneMark
        | Isc::CantillationMark
        | Isc::RegisterShifter
        | Isc::Visarga => by_place(position, [VMAbv, VMBlw, VMPre, VMPst]),
        Isc::Avagraha | Isc::Joiner | Isc::NonJoiner | Isc::Other => match gc {
            Gc::Po if u != 0x104E => IND,
            Gc::Cn => Rsv,
            Gc::So | Gc::Sc if u != 0x25CC => S,
            Gc::Zs => O,
            _ if matches!(properties.script, Script::Common | Script::Inherited) => O,
            _ => IND,
        },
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
        use Category::*;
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
        // Joining letters are bases; ZWJ, though join-causing, is ZWJ.
        assert_eq!(of(0x1820), B);
        assert_eq!(of(0x07CA), B);
        assert_eq!(of(0x200D), ZWJ);
        assert_eq!(of(0x200C), ZWNJ);
        // By code point.
        assert_eq!(of(0x034F), CGJ);
        assert_eq!(of(0x2060), WJ);
        assert_eq!(of(0xFE00), VS);
        assert_eq!(of(0x00A0), GB);
        assert_eq!(of(0x25CC), B);
        // Lepcha ran, which only the overrides class.
        assert_eq!(of(0x1C36), FM);
        // Hieroglyphs.
        assert_eq!(of(0x13000), G);
        assert_eq!(of(0x13430), J);
        assert_eq!(of(0x13437), SB);
        assert_eq!(of(0x13438), SE);
        // Spaces and symbols; unassigned code points.
        assert_eq!(of(0x0020), O);
        assert_eq!(of(0x0F15), S);
        assert_eq!(of(0x0F0B), IND);
        assert_eq!(of(0x0378), Rsv);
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

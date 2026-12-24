//! What each character is: its class, a byte that says all that segmentation and
//! bidi ask, and its properties, a record that characters share. One trie of three
//! stages leads to both (`docs/design.md`, Unicode).

#[rustfmt::skip]
#[path = "tables/props.rs"]
mod data;

pub use data::{
    BidiClass, BracketType, EastAsianWidth, GeneralCategory, GraphemeBreak,
    IndicPositionalCategory, IndicSyllabicCategory, JoiningGroup, JoiningType, LineBreak,
    Properties, Script, VerticalOrientation,
};
pub(super) use data::{GRAPHEME, LINE, LINE_CJ, RAISING, SENTENCE, WORD};

impl GeneralCategory {
    /// Whether it is Mn, Mc or Me.
    pub fn is_mark(self) -> bool {
        matches!(self, Self::Mn | Self::Mc | Self::Me)
    }
}

/// Where the tables hold a character: one look for its class and its properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place(usize);

impl Place {
    /// The place of `c`. O(1).
    pub fn of(c: char) -> Place {
        let c = c as usize;
        let row = match c {
            ..0x1_0000 => c >> 6,
            _ => usize::from(data::PLANES[c >> 12]) + (c >> 6 & 63),
        };
        Place::at(row, c)
    }

    /// The place of the character that starts at `at` in the UTF-8 `text`, and
    /// where the next one starts; `None` at the text's end. O(1).
    #[inline(always)]
    pub(crate) fn read(text: &[u8], at: usize) -> Option<(Place, usize)> {
        let lead = *text.get(at)?;
        let byte = |after: usize| usize::from(text[at + after]);
        let first = usize::from(lead);
        Some(match lead {
            ..0x80 => (Place(first), at + 1),
            0x80..0xE0 => (Place::at(first & 0x1F, byte(1)), at + 2),
            0xE0..0xF0 => {
                let row = (first & 0xF) << 6 | byte(1) & 63;
                (Place::at(row, byte(2)), at + 3)
            }
            _ => {
                let plane = data::PLANES[(first & 7) << 6 | byte(1) & 63];
                let row = usize::from(plane) + (byte(2) & 63);
                (Place::at(row, byte(3)), at + 4)
            }
        })
    }

    /// The place in `row` that the low 6 bits of `last` have. O(1).
    #[inline(always)]
    fn at(row: usize, last: usize) -> Place {
        Place(usize::from(data::ROWS[row]) + (last & 63))
    }

    /// O(1).
    #[inline(always)]
    pub fn class(self) -> Class {
        Class(data::CLASS[self.0])
    }

    /// O(1).
    pub fn properties(self) -> &'static Properties {
        &data::RECORDS[usize::from(data::RECORD[self.0])]
    }
}

/// A kind of character that the passes over a text tell apart, by its number, which
/// another version of Unicode gives to others: what a pass takes it for is a look in a
/// table of 256 bytes, so any number is one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Class(pub u8);

impl Class {
    /// Bidi_Class. O(1).
    #[inline(always)]
    pub fn bidi(self) -> BidiClass {
        data::BIDI[usize::from(self.0)]
    }

    /// Bidi_Paired_Bracket_Type. O(1).
    #[inline(always)]
    pub fn bracket(self) -> BracketType {
        data::BRACKET[usize::from(self.0)]
    }
}

/// The properties of `c`. O(1).
pub fn get(c: char) -> &'static Properties {
    Place::of(c).properties()
}

/// Script_Extensions: the scripts `c` is used with, which hold its Script
/// alone unless `ScriptExtensions.txt` lists more. O(1).
pub fn script_extensions(c: char) -> &'static [Script] {
    data::SCRIPT_EXTENSIONS[get(c).script_extensions as usize]
}

/// The ISO 15924 code of `script`, its short alias in
/// `PropertyValueAliases.txt`, such as `Latn`. O(1).
pub fn script_code(script: Script) -> [u8; 4] {
    data::SCRIPT_CODES[script as usize]
}

/// The class of `c` in the shaper's table of what its scripts take characters
/// for. O(1).
pub(crate) fn syllable_class(c: char) -> u8 {
    get(c).syllable_class
}

/// Bidi_Mirroring_Glyph: the character that mirrors `c`, if any (UAX #9,
/// L4); for a bracket also the one it pairs with (BD16), which the generator
/// checks. O(1).
pub fn mirror(c: char) -> Option<char> {
    match get(c).mirror {
        0 => None,
        delta => char::from_u32((c as i32 + delta) as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerated_properties_match_the_ucd() {
        let a = get('A');
        assert_eq!(a.general_category, GeneralCategory::Lu);
        assert_eq!(a.script, Script::Latin);
        assert_eq!(a.bidi_class, BidiClass::L);
        assert_eq!(a.line_break, LineBreak::AL);
        assert_eq!(a.east_asian_width, EastAsianWidth::Na);
        assert!(a.cased && !a.case_ignorable);

        let alef = get('\u{627}');
        assert_eq!(alef.bidi_class, BidiClass::AL);
        assert_eq!(alef.joining_type, JoiningType::R);
        assert_eq!(alef.joining_group, JoiningGroup::Alef);
        let beh = get('\u{628}');
        assert_eq!(beh.joining_type, JoiningType::D);
        assert_eq!(get('\u{64B}').joining_type, JoiningType::T);

        let virama = get('\u{94D}');
        assert_eq!(virama.canonical_combining_class, 9);
        assert_eq!(
            virama.indic_syllabic_category,
            IndicSyllabicCategory::Virama
        );
        assert_eq!(
            virama.indic_positional_category,
            IndicPositionalCategory::Bottom
        );

        assert_eq!(get('\u{301}').canonical_combining_class, 230);

        assert_eq!(
            get('\u{1F1E6}').grapheme_break,
            GraphemeBreak::RegionalIndicator
        );
        assert_eq!(get('\u{200D}').grapheme_break, GraphemeBreak::ZWJ);
        assert_eq!(get('\u{1100}').grapheme_break, GraphemeBreak::L);
        assert_eq!(get('\u{AC00}').grapheme_break, GraphemeBreak::LV);
        assert_eq!(get('\u{AC01}').grapheme_break, GraphemeBreak::LVT);
        assert_eq!(get('\u{E01}').line_break, LineBreak::SA);
        assert_eq!(get('\u{3041}').line_break, LineBreak::CJ);
        assert_eq!(get('\u{4E00}').east_asian_width, EastAsianWidth::W);
        assert_eq!(get('\u{4E00}').vertical_orientation, VerticalOrientation::U);
        assert_eq!(get('a').vertical_orientation, VerticalOrientation::R);
    }

    #[test]
    fn a_text_has_the_place_of_each_character() {
        for c in '\0'..=char::MAX {
            let text = format!("é{c}");
            let found = Place::read(text.as_bytes(), 2);
            assert_eq!(found, Some((Place::of(c), text.len())), "{c:?}");
        }
    }

    #[test]
    fn defaults_cover_unassigned_code_points() {
        let unassigned = get('\u{378}');
        assert_eq!(unassigned.general_category, GeneralCategory::Cn);
        assert_eq!(unassigned.script, Script::Unknown);
        assert_eq!(unassigned.line_break, LineBreak::XX);
        // `@missing` ranges: unassigned Hebrew is R, unassigned CJK is W
        // and ID, and unassigned currency symbols are ET.
        assert_eq!(get('\u{5FF}').bidi_class, BidiClass::R);
        assert_eq!(get('\u{20CF}').bidi_class, BidiClass::ET);
        assert_eq!(get('\u{3FFFD}').east_asian_width, EastAsianWidth::W);
        assert_eq!(get('\u{3FFFD}').line_break, LineBreak::ID);
        assert_eq!(get('\u{10FFFF}').general_category, GeneralCategory::Cn);
        assert_eq!(get('\u{10FFFD}').general_category, GeneralCategory::Co);
    }

    #[test]
    fn binary_properties_match_the_ucd() {
        assert!(get('\u{200B}').default_ignorable);
        assert!(get('\u{AD}').default_ignorable);
        assert!(!get(' ').default_ignorable);
        let grin = get('\u{1F600}');
        assert!(grin.emoji && grin.emoji_presentation && grin.extended_pictographic);
        assert!(get('\u{1F3FB}').emoji_modifier);
        assert!(get('\u{1F44D}').emoji_modifier_base);
        assert!(get('#').emoji_component && get('#').emoji && !get('#').emoji_presentation);
        assert!(get('\u{A9}').extended_pictographic && !get('\u{A9}').emoji_presentation);
        assert!(get('i').soft_dotted && !get('I').soft_dotted);
        assert!(get('\u{301}').case_ignorable && !get('\u{301}').cased);
    }

    #[test]
    fn scripts_mirrors_and_brackets() {
        assert_eq!(script_extensions('a'), &[Script::Latin]);
        let tatweel = script_extensions('\u{640}');
        assert!(tatweel.contains(&Script::Arabic) && tatweel.contains(&Script::Syriac));
        assert_eq!(get('\u{640}').script, Script::Common);
        assert_eq!(get('\u{300}').script, Script::Inherited);
        assert_eq!(&script_code(Script::Latin), b"Latn");
        assert_eq!(&script_code(Script::Inherited), b"Zinh");
        assert_eq!(&script_code(Script::Hangul), b"Hang");

        assert_eq!(mirror('('), Some(')'));
        assert_eq!(mirror(')'), Some('('));
        assert_eq!(mirror('\u{2215}'), Some('\u{29F5}'));
        assert_eq!(mirror('a'), None);
        assert_eq!(mirror('\u{2211}'), None);
        let bracket = |c| Place::of(c).class().bracket();
        assert_eq!((mirror('['), bracket('[')), (Some(']'), BracketType::Open));
        assert_eq!((mirror(']'), bracket(']')), (Some('['), BracketType::Close));
        assert_eq!((mirror('<'), bracket('<')), (Some('>'), BracketType::None));
        assert_eq!(mirror('\u{2329}'), Some('\u{232A}'));
    }
}

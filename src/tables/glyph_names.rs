//! Glyph names, both ways: those of a CFF font's charset, or else of `post`
//! (OpenType 1.9.1, `post`).

use std::collections::HashMap;

use super::{Reader, u32_at};

/// The longest name read, in bytes, which is the longest that `post` can
/// hold; a CFF string over it names nothing, so that strings overlapping in
/// a small table cannot make much of it.
pub(crate) const MAX_NAME: usize = 255;

/// The names of a font's glyphs. They are bytes, as in the font, which for
/// most are ASCII.
#[derive(Clone, Debug)]
pub struct GlyphNames<'a> {
    /// By glyph, empty for one without a name.
    names: Vec<&'a [u8]>,
    glyphs: HashMap<&'a [u8], u16>,
}

impl<'a> GlyphNames<'a> {
    /// The glyphs named `names`, from glyph 0 on, empty for one without a
    /// name. O(b) for names of b bytes together and their count.
    pub(crate) fn new(names: Vec<&'a [u8]>) -> GlyphNames<'a> {
        let mut glyphs = HashMap::with_capacity(names.len());
        for (glyph, &name) in (0..=u16::MAX).zip(&names) {
            if !name.is_empty() {
                glyphs.entry(name).or_insert(glyph);
            }
        }
        GlyphNames { names, glyphs }
    }

    /// The name of `glyph`, `None` for one without. O(1).
    pub fn name(&self, glyph: u16) -> Option<&'a [u8]> {
        let name = *self.names.get(usize::from(glyph))?;
        (!name.is_empty()).then_some(name)
    }

    /// The glyph named `name`, the first of several, `None` when no glyph
    /// is. O(n) for its n bytes.
    pub fn glyph(&self, name: &[u8]) -> Option<u16> {
        self.glyphs.get(name).copied()
    }
}

/// The names that the `post` table `data` gives `count` glyphs, as far as
/// it goes, empty for a glyph it names by a string it lacks. `None` for a
/// version without names. O(d + g) for d bytes and g glyphs.
pub(crate) fn post(data: &[u8], count: u16) -> Option<Vec<&[u8]>> {
    let mut strings: Vec<&[u8]> = MACINTOSH.split(' ').map(str::as_bytes).collect();
    let mut reader = Reader::at(data, 32).ok()?;
    let version = u32_at(data, 0).ok()?;
    if version == 0x0001_0000 {
        strings.truncate(count.into());
        return Some(strings);
    }
    let listed = usize::from(reader.u16().ok()?);
    let indices: Vec<i32> = match version {
        0x0002_0000 => {
            let indices = reader.bytes(2 * listed).ok()?.chunks_exact(2);
            // An index of 16 bits reaches no further string.
            while strings.len() <= usize::from(u16::MAX)
                && let Ok(length) = reader.u8()
                && let Ok(name) = reader.bytes(length.into())
            {
                strings.push(name);
            }
            indices
                .map(|index| u16::from_be_bytes([index[0], index[1]]).into())
                .collect()
        }
        // 2.5, as OpenType writes a version and as a 16.16 number, has the
        // Macintosh glyphs in another order: how far each is moved.
        0x0002_5000 | 0x0002_8000 => {
            let moves = reader.bytes(listed).ok()?;
            (0..)
                .zip(moves)
                .map(|(glyph, &by)| glyph + i32::from(by as i8))
                .collect()
        }
        _ => return None,
    };
    let string = |index: i32| strings.get(usize::try_from(index).ok()?).copied();
    let names = indices.into_iter().take(count.into());
    Some(
        names
            .map(|index| string(index).unwrap_or_default())
            .collect(),
    )
}

/// The names that Macintosh fonts have in their standard order (Apple,
/// TrueType Reference Manual, `post`, format 1).
pub(crate) const MACINTOSH: &str = "\
    .notdef .null nonmarkingreturn space exclam quotedbl numbersign dollar \
    percent ampersand quotesingle parenleft parenright asterisk plus comma \
    hyphen period slash zero one two three four five six seven eight nine \
    colon semicolon less equal greater question at A B C D E F G H I J K L M N \
    O P Q R S T U V W X Y Z bracketleft backslash bracketright asciicircum \
    underscore grave a b c d e f g h i j k l m n o p q r s t u v w x y z \
    braceleft bar braceright asciitilde Adieresis Aring Ccedilla Eacute Ntilde \
    Odieresis Udieresis aacute agrave acircumflex adieresis atilde aring \
    ccedilla eacute egrave ecircumflex edieresis iacute igrave icircumflex \
    idieresis ntilde oacute ograve ocircumflex odieresis otilde uacute ugrave \
    ucircumflex udieresis dagger degree cent sterling section bullet paragraph \
    germandbls registered copyright trademark acute dieresis notequal AE \
    Oslash infinity plusminus lessequal greaterequal yen mu partialdiff \
    summation product pi integral ordfeminine ordmasculine Omega ae oslash \
    questiondown exclamdown logicalnot radical florin approxequal Delta \
    guillemotleft guillemotright ellipsis nonbreakingspace Agrave Atilde \
    Otilde OE oe endash emdash quotedblleft quotedblright quoteleft quoteright \
    divide lozenge ydieresis Ydieresis fraction currency guilsinglleft \
    guilsinglright fi fl daggerdbl periodcentered quotesinglbase quotedblbase \
    perthousand Acircumflex Ecircumflex Aacute Edieresis Egrave Iacute \
    Icircumflex Idieresis Igrave Oacute Ocircumflex apple Ograve Uacute \
    Ucircumflex Ugrave dotlessi circumflex tilde macron breve dotaccent ring \
    cedilla hungarumlaut ogonek caron Lslash lslash Scaron scaron Zcaron \
    zcaron brokenbar Eth eth Yacute yacute Thorn thorn minus multiply \
    onesuperior twosuperior threesuperior onehalf onequarter threequarters \
    franc Gbreve gbreve Idotaccent Scedilla scedilla Cacute cacute Ccaron \
    ccaron dcroat";

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// A `post` table of `version` whose fields are followed by `rest`.
    fn table(version: u32, rest: &[u8]) -> Vec<u8> {
        [&version.to_be_bytes()[..], &[0; 28], rest].concat()
    }

    /// The names of a font of `count` glyphs with the `post` table `data`,
    /// as text.
    fn names(data: &[u8], count: u16) -> Vec<&str> {
        let names = post(data, count).unwrap().into_iter();
        names
            .map(|name| std::str::from_utf8(name).unwrap())
            .collect()
    }

    #[test]
    fn reads_the_names_of_every_version_of_post() {
        // The Macintosh order, whole and for fewer glyphs.
        let whole = names(&table(0x10000, &[]), 300).len();
        assert_eq!(whole, 258);
        let data = table(0x10000, &[]);
        assert_eq!(names(&data, 4)[1..], [".null", "nonmarkingreturn", "space"]);
        assert_eq!(names(&data, 258)[257], "dcroat");
        // Version 2: A (36), two strings, one that is not there, and more
        // glyphs than the font has.
        let mut rest = Bytes::default();
        rest.u16(6)
            .u16(0)
            .u16(36)
            .u16(259)
            .u16(258)
            .u16(260)
            .u16(37);
        rest.bytes(b"\x03f_i\x05A.alt\xffcut short");
        let data = table(0x20000, &rest.0);
        assert_eq!(names(&data, 5), [".notdef", "A", "A.alt", "f_i", ""]);
        assert_eq!(names(&data, 9).len(), 6);
        // Version 2.5, written both ways: A, B, and none before the first.
        for version in [0x25000, 0x28000] {
            let data = table(version, &[0, 4, 0, 35, 35, 256u16.wrapping_sub(4) as u8]);
            assert_eq!(names(&data, 4), [".notdef", "A", "B", ""]);
        }
        // Version 3 has no names, and a table cut short none that count.
        assert_eq!(post(&table(0x30000, &[]), 4), None);
        assert_eq!(post(&table(0x20000, &[0, 4, 0, 0]), 4), None);
        assert_eq!(post(&table(0x10000, &[])[..31], 4), None);
    }

    #[test]
    fn finds_the_first_glyph_of_a_name() {
        let names = GlyphNames::new(vec![b".notdef", b"A", b"", b"A", b"\xe9"]);
        assert_eq!(names.name(3), Some(&b"A"[..]));
        assert_eq!((names.name(2), names.name(5)), (None, None));
        assert_eq!(names.glyph(b"A"), Some(1));
        assert_eq!(names.glyph(b"\xe9"), Some(4));
        assert_eq!((names.glyph(b""), names.glyph(b"B")), (None, None));
    }

    #[test]
    fn reads_no_more_strings_than_an_index_reaches() {
        // 100.000 empty strings after the indices of two glyphs.
        let mut rest = Bytes::default();
        rest.u16(2).u16(65535).u16(258).bytes(&[0; 100_000]);
        rest.bytes(b"\x01x");
        assert_eq!(names(&table(0x20000, &rest.0), 2), ["", ""]);
    }
}

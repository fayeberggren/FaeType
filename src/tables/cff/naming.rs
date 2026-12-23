//! What a `CFF ` table says of its glyphs beside their outlines (Adobe TN
//! 5176, sections 9 to 13 and 18): the charset, by which each glyph has a
//! name, or a CID in a CID-keyed font; the built-in encoding, by which codes
//! reach glyphs; and the Top DICT's matrices and bounding box, which give a
//! font without a wrapper its metrics. Each is read when it is asked for, and
//! nothing of it is kept but the glyphs that `seac` composes from.
//!
//! What a broken font cuts short is read as far as it goes: the glyphs past
//! the end of a charset have no name and no CID, and the codes past the end
//! of an encoding no glyph.

use std::sync::OnceLock;

use super::super::{Error, Reader, Result};
use super::{Cff, Index, dict, first_font, offset, op};
use crate::paint::{Affine, multiply};
use crate::tables::glyph_names::MAX_NAME;

/// The glyph of each SID that Standard Encoding uses, 0 to 149, and 0 for
/// one no glyph has, kept from the first `seac` on. Any two are equal, as
/// the table decides what they hold.
#[derive(Clone, Debug, Default)]
pub(super) struct StandardGlyphs(OnceLock<Box<[u16]>>);

impl PartialEq for StandardGlyphs {
    fn eq(&self, _: &StandardGlyphs) -> bool {
        true
    }
}

/// The Top DICT's fields that outlines do not need.
#[derive(Default)]
pub(crate) struct Top {
    strings: Index,
    /// A CID-keyed font's registry and ordering, as SIDs, and its supplement.
    collection: Option<[f64; 3]>,
    /// The encoding's offset, 0 and 1 for the predefined ones.
    encoding: usize,
    pub bounds: Option<[f64; 4]>,
    matrix: Option<Affine>,
    /// The offset of the Font DICTs of a CID-keyed font.
    fd_array: Option<usize>,
}

impl Top {
    /// The FontMatrix of a font that gives none.
    pub const MATRIX: Affine = [0.001, 0.0, 0.0, 0.001, 0.0, 0.0];

    /// The fields in the `CFF ` table `data`. O(d) for the d bytes of its
    /// Top DICT.
    pub fn read(data: &[u8]) -> Result<Top> {
        let (fields, strings, _) = first_font(data)?;
        let mut top = Top {
            strings,
            ..Top::default()
        };
        dict(fields, None, |op, operands| {
            let first = operands.first().copied().unwrap_or(0.0);
            match op {
                op::ROS => top.collection = operands.first_chunk().copied(),
                op::ENCODING => top.encoding = offset(first).unwrap_or_default(),
                op::FONT_BBOX => top.bounds = operands.first_chunk().copied(),
                op::FONT_MATRIX => top.matrix = operands.first_chunk().copied(),
                op::FD_ARRAY => top.fd_array = Some(offset(first)?),
                _ => {}
            }
            Ok(())
        })?;
        Ok(top)
    }

    /// The matrix from the charstrings of each of the table's fonts, one per
    /// [`Cff::fonts`], to a text space of 1 em: a CID-keyed font's own and
    /// then the Top DICT's, either alone where the other is not given, and
    /// 0,001 where neither is. O(d) for the d bytes of the Font DICTs.
    pub fn matrices(&self, data: &[u8]) -> Vec<Affine> {
        let mut own = vec![None];
        if let Some(at) = self.fd_array
            && let Ok((fonts, _)) = Index::parse(data, at, false)
            && fonts.count > 0
        {
            own = (0..fonts.count)
                .map(|font| {
                    let mut matrix = None;
                    // A malformed DICT gives what it holds up to there.
                    let _ = dict(fonts.get(data, font).ok()?, None, |op, operands| {
                        if op == op::FONT_MATRIX {
                            matrix = operands.first_chunk().copied();
                        }
                        Ok(())
                    });
                    matrix
                })
                .collect();
        }
        own.into_iter()
            .map(|own| match (self.matrix, own) {
                (Some(top), Some(own)) => multiply(&top, &own),
                (top, own) => top.or(own).unwrap_or(Top::MATRIX),
            })
            .collect()
    }

    /// The table's strings, by SID, empty for one it lacks or that is over
    /// [`MAX_NAME`]. O(1), the standard strings being few.
    fn strings<'a>(&self, data: &'a [u8]) -> impl Fn(u16) -> &'a [u8] + use<'a> {
        let standard: Vec<&str> = STANDARD_STRINGS.split(' ').collect();
        let own = self.strings;
        move |sid| match standard.get(usize::from(sid)) {
            Some(string) => string.as_bytes(),
            None => {
                let index = u32::from(sid) - standard.len() as u32;
                let string = own.get(data, index).unwrap_or_default();
                if string.len() <= MAX_NAME {
                    string
                } else {
                    &[]
                }
            }
        }
    }
}

/// The glyphs of a CID-keyed font by CID, the numbers that a character
/// collection such as Adobe-Japan1 gives its characters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cids {
    /// Who the collection is from, such as `Adobe`.
    pub registry: Vec<u8>,
    /// Its name there, such as `Japan1`, or `Identity` for none.
    pub ordering: Vec<u8>,
    /// How far the collection had grown.
    pub supplement: u32,
    /// The CID of each glyph.
    cids: Vec<u16>,
    /// The glyph of each CID, 0 for one without, up to the largest.
    glyphs: Vec<u16>,
}

impl Cids {
    /// The glyph of `cid`, the first of several, `None` for a CID that the
    /// font does not have. O(1).
    pub fn glyph(&self, cid: u16) -> Option<u16> {
        let glyph = *self.glyphs.get(usize::from(cid))?;
        (glyph != 0 || cid == 0).then_some(glyph)
    }

    /// The CID of `glyph`, `None` for a glyph past the charset's end. O(1).
    pub fn cid(&self, glyph: u16) -> Option<u16> {
        self.cids.get(usize::from(glyph)).copied()
    }
}

impl Cff {
    /// The SID of each glyph, or its CID in a CID-keyed font, from glyph 0
    /// on, as far as the charset goes. A CID-keyed font with a predefined
    /// charset, which TN 5176 does not allow, has each glyph's number as its
    /// CID, as a complete one does. O(g) for g glyphs.
    fn charset(&self, data: &[u8]) -> Vec<u16> {
        let count = self.charstrings.count as usize;
        let mut ids = vec![0];
        let predefined = match self.charset {
            0..=2 if self.cid => &[(1, u16::MAX)],
            0 => ISO_ADOBE,
            1 => EXPERT,
            2 => EXPERT_SUBSET,
            at => {
                // One cut short gives the glyphs up to there.
                let _ = read_charset(data, at as usize, count, &mut ids);
                &[]
            }
        };
        let predefined = predefined.iter().flat_map(|&(first, last)| first..=last);
        ids.extend(predefined.take(count));
        ids.truncate(count);
        ids
    }

    /// The name of each glyph, from glyph 0 on, as far as the charset goes,
    /// empty for one without. `None` for a CID-keyed font, whose
    /// glyphs have [CIDs](Cff::cids) instead, and for CFF2, which names none.
    /// O(g) for g glyphs.
    pub(crate) fn glyph_names<'a>(&self, data: &'a [u8]) -> Option<Vec<&'a [u8]>> {
        if self.cid || self.cff2 {
            return None;
        }
        let string = Top::read(data).ok()?.strings(data);
        Some(self.charset(data).into_iter().map(string).collect())
    }

    /// The glyphs of a CID-keyed font by CID, `None` for any other. O(g + m)
    /// for g glyphs and the largest CID, m.
    pub fn cids(&self, data: &[u8]) -> Option<Cids> {
        if !self.cid {
            return None;
        }
        let top = Top::read(data).ok()?;
        let string = top.strings(data);
        let (registry, ordering, supplement) = match top.collection {
            Some([registry, ordering, supplement]) => (
                string(registry as u16),
                string(ordering as u16),
                supplement as u32,
            ),
            None => Default::default(),
        };
        let cids = self.charset(data);
        Some(Cids {
            registry: registry.to_vec(),
            ordering: ordering.to_vec(),
            supplement,
            glyphs: first_glyphs(&cids),
            cids,
        })
    }

    /// The glyph of each code of the built-in encoding, 0 for a code without
    /// one. `None` for a CID-keyed font and for CFF2, which have none. O(g)
    /// for g glyphs.
    pub fn encoding(&self, data: &[u8]) -> Option<[u16; 256]> {
        if self.cid || self.cff2 {
            return None;
        }
        let glyphs = first_glyphs(&self.charset(data));
        let glyph = |sid: u16| glyphs.get(usize::from(sid)).copied().unwrap_or(0);
        let mut codes = [0; 256];
        let predefined = match Top::read(data).ok()?.encoding {
            0 => STANDARD_ENCODING,
            1 => EXPERT_ENCODING,
            at => {
                // One cut short gives the codes up to there.
                let _ = read_encoding(data, at, self.charstrings.count, glyph, &mut codes);
                return Some(codes);
            }
        };
        for (code, slot) in (0..=u8::MAX).zip(&mut codes) {
            *slot = glyph(encoded_sid(predefined, code));
        }
        Some(codes)
    }

    /// The glyph of Standard Encoding's code `code`, `None` when no glyph
    /// has it. O(g) for g glyphs the first time, O(1) from then on.
    pub fn standard_glyph(&self, data: &[u8], code: u8) -> Option<u16> {
        let glyphs = self.standard.0.get_or_init(|| {
            let mut glyphs = first_glyphs(&self.charset(data));
            glyphs.resize(150, 0);
            glyphs.into_boxed_slice()
        });
        let glyph = glyphs[usize::from(encoded_sid(STANDARD_ENCODING, code))];
        (glyph != 0).then_some(glyph)
    }
}

/// The first glyph of each ID of `ids`, which holds each glyph's, up to the
/// largest ID, and 0 for one that none has. O(g + m) for g glyphs and the
/// largest ID, m.
fn first_glyphs(ids: &[u16]) -> Vec<u16> {
    let largest = ids.iter().max().copied().unwrap_or(0);
    let mut glyphs = vec![0; usize::from(largest) + 1];
    for (glyph, &id) in ids.iter().enumerate().rev() {
        glyphs[usize::from(id)] = glyph as u16;
    }
    glyphs
}

/// Adds the IDs of the charset at `at` to `ids` until that holds at least
/// `count`. O(g) for g glyphs.
fn read_charset(data: &[u8], at: usize, count: usize, ids: &mut Vec<u16>) -> Result<()> {
    let mut reader = Reader::at(data, at)?;
    let format = reader.u8()?;
    while ids.len() < count {
        let first = reader.u16()?;
        let left = match format {
            0 => 0,
            1 => reader.u8()?.into(),
            2 => reader.u16()?,
            _ => return Err(Error::Malformed("charset format")),
        };
        ids.extend(first..=first.saturating_add(left));
    }
    Ok(())
}

/// Sets in `codes` the glyph of each code that the encoding at `at` has for
/// one of the font's `count` glyphs, the later of two for one code; a
/// supplement names its glyph by SID, which `glyph` finds. O(1), an encoding
/// having at most 255 ranges of 256 codes.
fn read_encoding(
    data: &[u8],
    at: usize,
    count: u32,
    glyph: impl Fn(u16) -> u16,
    codes: &mut [u16; 256],
) -> Result<()> {
    let mut reader = Reader::at(data, at)?;
    let format = reader.u8()?;
    let mut glyphs = 1..count;
    for _ in 0..reader.u8()? {
        let first = usize::from(reader.u8()?);
        let left = match format & 0x7f {
            0 => 0,
            1 => reader.u8()?.into(),
            _ => return Err(Error::Malformed("encoding format")),
        };
        for (code, glyph) in (first..=first + left).zip(&mut glyphs) {
            if let Some(slot) = codes.get_mut(code) {
                *slot = glyph as u16;
            }
        }
    }
    if format & 0x80 != 0 {
        for _ in 0..reader.u8()? {
            let code = usize::from(reader.u8()?);
            codes[code] = glyph(reader.u16()?);
        }
    }
    Ok(())
}

/// A run of codes whose SIDs count up with them: its first and last code,
/// and the first one's SID.
type Codes = (u8, u8, u16);

/// The SID of `code` in the predefined encoding `runs`, 0 for `.notdef`.
/// O(1), a predefined encoding having at most 31 runs.
fn encoded_sid(runs: &[Codes], code: u8) -> u16 {
    let run = runs
        .iter()
        .find(|(first, last, _)| (*first..=*last).contains(&code));
    run.map_or(0, |&(first, _, sid)| sid + u16::from(code - first))
}

/// Standard Encoding (TN 5176, appendix B).
const STANDARD_ENCODING: &[Codes] = &[
    (32, 126, 1),
    (161, 175, 96),
    (177, 180, 111),
    (182, 189, 115),
    (191, 191, 123),
    (193, 200, 124),
    (202, 203, 132),
    (205, 208, 134),
    (225, 225, 138),
    (227, 227, 139),
    (232, 235, 140),
    (241, 241, 144),
    (245, 245, 145),
    (248, 251, 146),
];

/// Expert Encoding (TN 5176, appendix B).
const EXPERT_ENCODING: &[Codes] = &[
    (32, 32, 1),
    (33, 34, 229),
    (36, 43, 231),
    (44, 46, 13),
    (47, 47, 99),
    (48, 57, 239),
    (58, 59, 27),
    (60, 63, 249),
    (65, 69, 253),
    (73, 73, 258),
    (76, 79, 259),
    (82, 84, 263),
    (86, 86, 266),
    (87, 88, 109),
    (89, 91, 267),
    (93, 126, 270),
    (161, 163, 304),
    (166, 170, 307),
    (172, 172, 312),
    (175, 175, 313),
    (178, 179, 314),
    (182, 184, 316),
    (188, 188, 158),
    (189, 189, 155),
    (190, 190, 163),
    (191, 197, 319),
    (200, 200, 326),
    (201, 201, 150),
    (202, 202, 164),
    (203, 203, 169),
    (204, 255, 327),
];

/// The predefined charsets (TN 5176, appendix C): the first and last SID of
/// each run, glyph 1 having the first run's first.
const ISO_ADOBE: &[(u16, u16)] = &[(1, 228)];

/// As [`ISO_ADOBE`].
const EXPERT: &[(u16, u16)] = &[
    (1, 1),
    (229, 238),
    (13, 15),
    (99, 99),
    (239, 248),
    (27, 28),
    (249, 266),
    (109, 110),
    (267, 318),
    (158, 158),
    (155, 155),
    (163, 163),
    (319, 326),
    (150, 150),
    (164, 164),
    (169, 169),
    (327, 378),
];

/// As [`ISO_ADOBE`].
const EXPERT_SUBSET: &[(u16, u16)] = &[
    (1, 1),
    (231, 232),
    (235, 238),
    (13, 15),
    (99, 99),
    (239, 248),
    (27, 28),
    (249, 251),
    (253, 266),
    (109, 110),
    (267, 270),
    (272, 272),
    (300, 302),
    (305, 305),
    (314, 315),
    (158, 158),
    (155, 155),
    (163, 163),
    (320, 326),
    (150, 150),
    (164, 164),
    (169, 169),
    (327, 346),
];

/// The strings of SIDs 0 to 390 (TN 5176, appendix A).
pub(crate) const STANDARD_STRINGS: &str = "\
    .notdef space exclam quotedbl numbersign dollar percent ampersand \
    quoteright parenleft parenright asterisk plus comma hyphen period slash \
    zero one two three four five six seven eight nine colon semicolon less \
    equal greater question at A B C D E F G H I J K L M N O P Q R S T U V W X \
    Y Z bracketleft backslash bracketright asciicircum underscore quoteleft a \
    b c d e f g h i j k l m n o p q r s t u v w x y z braceleft bar braceright \
    asciitilde exclamdown cent sterling fraction yen florin section currency \
    quotesingle quotedblleft guillemotleft guilsinglleft guilsinglright fi fl \
    endash dagger daggerdbl periodcentered paragraph bullet quotesinglbase \
    quotedblbase quotedblright guillemotright ellipsis perthousand \
    questiondown grave acute circumflex tilde macron breve dotaccent dieresis \
    ring cedilla hungarumlaut ogonek caron emdash AE ordfeminine Lslash Oslash \
    OE ordmasculine ae dotlessi lslash oslash oe germandbls onesuperior \
    logicalnot mu trademark Eth onehalf plusminus Thorn onequarter divide \
    brokenbar degree thorn threequarters twosuperior registered minus eth \
    multiply threesuperior copyright Aacute Acircumflex Adieresis Agrave Aring \
    Atilde Ccedilla Eacute Ecircumflex Edieresis Egrave Iacute Icircumflex \
    Idieresis Igrave Ntilde Oacute Ocircumflex Odieresis Ograve Otilde Scaron \
    Uacute Ucircumflex Udieresis Ugrave Yacute Ydieresis Zcaron aacute \
    acircumflex adieresis agrave aring atilde ccedilla eacute ecircumflex \
    edieresis egrave iacute icircumflex idieresis igrave ntilde oacute \
    ocircumflex odieresis ograve otilde scaron uacute ucircumflex udieresis \
    ugrave yacute ydieresis zcaron exclamsmall Hungarumlautsmall \
    dollaroldstyle dollarsuperior ampersandsmall Acutesmall parenleftsuperior \
    parenrightsuperior twodotenleader onedotenleader zerooldstyle oneoldstyle \
    twooldstyle threeoldstyle fouroldstyle fiveoldstyle sixoldstyle \
    sevenoldstyle eightoldstyle nineoldstyle commasuperior threequartersemdash \
    periodsuperior questionsmall asuperior bsuperior centsuperior dsuperior \
    esuperior isuperior lsuperior msuperior nsuperior osuperior rsuperior \
    ssuperior tsuperior ff ffi ffl parenleftinferior parenrightinferior \
    Circumflexsmall hyphensuperior Gravesmall Asmall Bsmall Csmall Dsmall \
    Esmall Fsmall Gsmall Hsmall Ismall Jsmall Ksmall Lsmall Msmall Nsmall \
    Osmall Psmall Qsmall Rsmall Ssmall Tsmall Usmall Vsmall Wsmall Xsmall \
    Ysmall Zsmall colonmonetary onefitted rupiah Tildesmall exclamdownsmall \
    centoldstyle Lslashsmall Scaronsmall Zcaronsmall Dieresissmall Brevesmall \
    Caronsmall Dotaccentsmall Macronsmall figuredash hypheninferior \
    Ogoneksmall Ringsmall Cedillasmall questiondownsmall oneeighth \
    threeeighths fiveeighths seveneighths onethird twothirds zerosuperior \
    foursuperior fivesuperior sixsuperior sevensuperior eightsuperior \
    ninesuperior zeroinferior oneinferior twoinferior threeinferior \
    fourinferior fiveinferior sixinferior seveninferior eightinferior \
    nineinferior centinferior dollarinferior periodinferior commainferior \
    Agravesmall Aacutesmall Acircumflexsmall Atildesmall Adieresissmall \
    Aringsmall AEsmall Ccedillasmall Egravesmall Eacutesmall Ecircumflexsmall \
    Edieresissmall Igravesmall Iacutesmall Icircumflexsmall Idieresissmall \
    Ethsmall Ntildesmall Ogravesmall Oacutesmall Ocircumflexsmall Otildesmall \
    Odieresissmall OEsmall Oslashsmall Ugravesmall Uacutesmall \
    Ucircumflexsmall Udieresissmall Yacutesmall Thornsmall Ydieresissmall \
    001.000 001.001 001.002 001.003 Black Bold Book Light Medium Regular Roman \
    Semibold";

#[cfg(test)]
mod tests {
    use super::super::tests::{Parts, int};
    use super::*;

    /// A name-keyed font of `count` empty glyphs, with the strings `A.x`,
    /// `B.x`, and one of 256 bytes.
    fn named(count: usize, charset: &[u8], encoding: &[u8]) -> (Cff, Vec<u8>) {
        let table = Parts {
            charstrings: vec![vec![14]; count],
            strings: vec![b"A.x".to_vec(), b"B.x".to_vec(), vec![b'l'; 256]],
            charset: charset.to_vec(),
            encoding: encoding.to_vec(),
            ..Parts::default()
        };
        let table = table.write();
        (Cff::parse(&table, false).unwrap(), table)
    }

    /// The entry `value op` of a Top DICT.
    fn entry(value: i32, op: u8) -> Vec<u8> {
        [int(value), vec![op]].concat()
    }

    /// The names of a font with the Top DICT entries `top`, as text.
    fn names(count: usize, charset: &[u8]) -> Vec<String> {
        let (cff, table) = named(count, charset, &[]);
        let names = cff.glyph_names(&table).unwrap();
        let text = |name: &&[u8]| String::from_utf8(name.to_vec()).unwrap();
        names.iter().map(text).collect()
    }

    /// A font of `count` empty glyphs with the predefined charset or
    /// encoding `value` of `op`.
    fn predefined(count: usize, value: i32, op: u8) -> (Cff, Vec<u8>) {
        let table = Parts {
            charstrings: vec![vec![14]; count],
            top: entry(value, op),
            ..Parts::default()
        };
        let table = table.write();
        (Cff::parse(&table, false).unwrap(), table)
    }

    #[test]
    fn names_glyphs_by_charsets_of_every_format() {
        // SIDs 34 (A), 391 and 392, and 35 (B), in formats 0, 1, and 2.
        let expected = [".notdef", "A", "A.x", "B.x", "B"];
        assert_eq!(names(5, &[0, 0, 34, 1, 135, 1, 136, 0, 35]), expected);
        assert_eq!(names(5, &[1, 0, 34, 0, 1, 135, 1, 0, 35, 0]), expected);
        assert_eq!(
            names(5, &[2, 0, 34, 0, 0, 1, 135, 0, 1, 0, 35, 0, 0]),
            expected
        );
        // Cut short, past the last glyph, of no format, and outside the
        // table.
        assert_eq!(names(5, &[0, 0, 34, 1]), [".notdef", "A"]);
        assert_eq!(names(3, &[2, 0, 34, 255, 255]), [".notdef", "A", "B"]);
        assert_eq!(names(3, &[3, 0, 34, 0, 35]), [".notdef"]);
        let (cff, table) = predefined(3, 1 << 20, 15);
        assert_eq!(cff.glyph_names(&table).unwrap(), [b".notdef"]);
        // A string over 255 bytes, and one that is not there.
        let expected = [".notdef", "", "", "A"];
        assert_eq!(names(4, &[0, 1, 137, 1, 138, 0, 34]), expected);
    }

    #[test]
    fn names_glyphs_by_the_predefined_charsets() {
        let ends = |charset: i32| {
            let (cff, table) = predefined(400, charset, 15);
            let names = cff.glyph_names(&table).unwrap();
            let last = names.last().unwrap().to_vec();
            (names.len(), names[2].to_vec(), String::from_utf8(last))
        };
        // .notdef, and the 228, 165, and 86 names of appendix C.
        let end = |name: &str| Ok(name.to_string());
        assert_eq!(ends(0), (229, b"exclam".to_vec(), end("zcaron")));
        assert_eq!(
            ends(1),
            (166, b"exclamsmall".to_vec(), end("Ydieresissmall"))
        );
        assert_eq!(
            ends(2),
            (87, b"dollaroldstyle".to_vec(), end("commainferior"))
        );
        // A font without a charset has ISOAdobe.
        let (cff, table) = named(3, &[], &[]);
        let names = cff.glyph_names(&table).unwrap();
        assert_eq!(names, [&b".notdef"[..], b"space", b"exclam"]);
    }

    #[test]
    fn encodes_glyphs_by_formats_supplements_and_predefined_encodings() {
        // Glyphs 1 to 4: A, B, C, D.
        let charset = [2, 0, 34, 0, 3];
        let codes = |encoding: &[u8]| {
            let (cff, table) = named(5, &charset, encoding);
            let codes = cff.encoding(&table).unwrap();
            let used = (0..).zip(codes).filter(|&(_, glyph)| glyph != 0);
            used.collect::<Vec<(usize, u16)>>()
        };
        assert_eq!(codes(&[0, 2, 70, 9]), [(9, 2), (70, 1)]);
        assert_eq!(
            codes(&[1, 2, 70, 1, 9, 1]),
            [(9, 3), (10, 4), (70, 1), (71, 2)]
        );
        // A supplement gives C a second code, B's code to A, and one to a
        // SID that no glyph has.
        assert_eq!(
            codes(&[0x80, 2, 70, 9, 3, 20, 0, 36, 9, 0, 34, 21, 0, 99]),
            [(9, 1), (20, 3), (70, 1)]
        );
        // More codes than glyphs, a range past code 255, and cut short.
        assert_eq!(
            codes(&[0, 6, 1, 2, 3, 4, 5, 6]),
            [(1, 1), (2, 2), (3, 3), (4, 4)]
        );
        assert_eq!(codes(&[1, 2, 254, 3, 7, 0]), [(254, 1), (255, 2)]);
        assert_eq!(codes(&[2, 1, 70, 0]), []);
        // Without an encoding, the standard one.
        assert_eq!(codes(&[]), [(65, 1), (66, 2), (67, 3), (68, 4)]);
        let (cff, table) = predefined(3, 1 << 20, 16);
        assert_eq!(cff.encoding(&table), Some([0; 256]));
    }

    #[test]
    fn encodes_the_expert_charset_by_the_expert_encoding() {
        let table = Parts {
            charstrings: vec![vec![14]; 166],
            top: [entry(1, 15), entry(1, 16)].concat(),
            ..Parts::default()
        };
        let table = table.write();
        let cff = Cff::parse(&table, false).unwrap();
        let names = cff.glyph_names(&table).unwrap();
        let codes = cff.encoding(&table).unwrap();
        // Every glyph of the charset has one code.
        let mut glyphs: Vec<u16> = codes.into_iter().filter(|&glyph| glyph != 0).collect();
        glyphs.sort_unstable();
        assert!(glyphs.into_iter().eq(1..=165));
        for (code, name) in [
            (0x21, "exclamsmall"),
            (0x30, "zerooldstyle"),
            (0x59, "ffi"),
            (0xbc, "onequarter"),
            (0xc9, "onesuperior"),
            (0xff, "Ydieresissmall"),
        ] {
            assert_eq!(names[usize::from(codes[code])], name.as_bytes());
        }
    }

    /// The CID-keyed font of 4 glyphs with `charset` and the ROS operands
    /// `collection`.
    fn cid_keyed(charset: &[u8], collection: &[i32]) -> Option<Cids> {
        let ros: Vec<u8> = collection.iter().copied().flat_map(int).collect();
        let table = Parts {
            charstrings: vec![vec![14]; 4],
            strings: vec![b"Adobe".to_vec(), b"Japan1".to_vec()],
            top: [ros, vec![12, 30]].concat(),
            charset: charset.to_vec(),
            fonts: vec![(vec![], vec![])],
            cid: true,
            ..Parts::default()
        };
        let table = table.write();
        let mut cff = Cff::parse(&table, false).unwrap();
        assert_eq!(cff.glyph_names(&table), None);
        assert_eq!(cff.encoding(&table), None);
        let cids = cff.cids(&table);
        // A predefined charset, of names, stands for none.
        for predefined in 0..=2 {
            cff.charset = predefined;
            let cids = cff.cids(&table).unwrap();
            assert_eq!((cids.glyph(3), cids.glyph(4)), (Some(3), None));
        }
        cids
    }

    #[test]
    fn finds_glyphs_and_cids_of_cid_keyed_fonts() {
        // CIDs 700, 9, and 700 again.
        let cids = cid_keyed(&[0, 2, 188, 0, 9, 2, 188], &[391, 392, 6]).unwrap();
        assert_eq!(
            (&cids.registry[..], &cids.ordering[..]),
            (&b"Adobe"[..], &b"Japan1"[..])
        );
        assert_eq!(cids.supplement, 6);
        let glyphs = [0, 1, 9, 700, 701].map(|cid| cids.glyph(cid));
        assert_eq!(glyphs, [Some(0), None, Some(2), Some(1), None]);
        let of_glyphs = [0, 1, 2, 3, 4].map(|glyph| cids.cid(glyph));
        assert_eq!(of_glyphs, [Some(0), Some(700), Some(9), Some(700), None]);
        // Without a charset, each glyph's number; without a collection's
        // strings, none.
        let cids = cid_keyed(&[], &[391, 500, 0]).unwrap();
        assert_eq!((cids.glyph(3), cids.glyph(4)), (Some(3), None));
        assert_eq!(
            (&cids.registry[..], &cids.ordering[..]),
            (&b"Adobe"[..], &b""[..])
        );
        assert_eq!(cid_keyed(&[], &[]).unwrap().registry, b"");
        // A name-keyed font has none.
        let (cff, table) = named(3, &[], &[]);
        assert_eq!(cff.cids(&table), None);
    }

    #[test]
    fn maps_standard_encoding_codes_to_sids() {
        let standard_sid = |code| encoded_sid(STANDARD_ENCODING, code);
        assert_eq!(standard_sid(b'A'), 34);
        assert_eq!(standard_sid(b'~'), 95);
        assert_eq!(standard_sid(161), 96);
        assert_eq!(standard_sid(175), 110);
        assert_eq!(standard_sid(176), 0);
        assert_eq!(standard_sid(180), 114);
        assert_eq!(standard_sid(189), 122);
        assert_eq!(standard_sid(200), 131);
        assert_eq!(standard_sid(203), 133);
        assert_eq!(standard_sid(208), 137);
        assert_eq!(standard_sid(235), 143);
        assert_eq!(standard_sid(251), 149);
        assert_eq!(standard_sid(252), 0);
    }

    #[test]
    fn finds_standard_encodings_glyphs_through_charsets() {
        let cff = |charset| Cff {
            charstrings: Index {
                count: 10,
                size: 1,
                offsets: 0,
                data_base: 10,
            },
            charset,
            ..Cff::default()
        };
        let glyphs = |charset: u32, data: &[u8], codes: &[u8]| -> Vec<Option<u16>> {
            let cff = cff(charset);
            codes.iter().map(|&c| cff.standard_glyph(data, c)).collect()
        };
        // Codes 32 to 126 have SIDs 1 to 95, and 176 none. ISOAdobe has
        // glyph i of SID i, of 10 glyphs, and Expert the space alone.
        assert_eq!(
            glyphs(0, &[], &[32, 40, 41, 176]),
            [Some(1), Some(9), None, None]
        );
        assert_eq!(glyphs(1, &[], &[32, 33]), [Some(1), None]);
        // Format 1 at offset 3: SIDs 40–42 for glyphs 1–3, then 41–46 for
        // glyphs 4–9; the first glyph of a SID counts.
        let data = [0, 0, 0, 1, 0, 40, 2, 0, 41, 5];
        assert_eq!(
            glyphs(3, &data, &[70, 71, 73, 74, 77, 78]),
            [None, Some(1), Some(3), Some(6), Some(9), None]
        );
        // Format 2: a run past the last glyph.
        let data = [0, 0, 0, 2, 0, 40, 1, 0];
        assert_eq!(glyphs(3, &data, &[71, 79, 80]), [Some(1), Some(9), None]);
        // Format 0, truncated: SIDs 0, 7, and 9 for glyphs 1 to 3.
        let data = [0, 0, 0, 0, 0, 0, 0, 7, 0, 9];
        assert_eq!(
            glyphs(3, &data, &[31, 38, 39, 40]),
            [None, Some(2), None, Some(3)]
        );
        // What a lookup keeps makes no table differ from itself.
        let looked_up = cff(0);
        looked_up.standard_glyph(&[], 32);
        assert_eq!(looked_up, cff(0));
    }
}

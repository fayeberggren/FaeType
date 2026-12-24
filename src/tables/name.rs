//! `name`: the face's strings, and the Mac OS Roman encoding that its
//! Macintosh records and `cmap`'s 1/0 subtables use, with the Mac OS
//! Turkish one of those in Turkish.

use super::{Reader, Result};

/// The characters of Mac OS Roman bytes 0x80–0xFF; bytes below are ASCII.
pub const MAC_ROMAN: [char; 128] = [
    'Ä', 'Å', 'Ç', 'É', 'Ñ', 'Ö', 'Ü', 'á', 'à', 'â', 'ä', 'ã', 'å', 'ç', 'é', 'è', //
    'ê', 'ë', 'í', 'ì', 'î', 'ï', 'ñ', 'ó', 'ò', 'ô', 'ö', 'õ', 'ú', 'ù', 'û', 'ü', //
    '†', '°', '¢', '£', '§', '•', '¶', 'ß', '®', '©', '™', '´', '¨', '≠', 'Æ', 'Ø', //
    '∞', '±', '≤', '≥', '¥', 'µ', '∂', '∑', '∏', 'π', '∫', 'ª', 'º', 'Ω', 'æ', 'ø', //
    '¿', '¡', '¬', '√', 'ƒ', '≈', '∆', '«', '»', '…', '\u{a0}', 'À', 'Ã', 'Õ', 'Œ', 'œ', //
    '–', '—', '“', '”', '‘', '’', '÷', '◊', 'ÿ', 'Ÿ', '⁄', '€', '‹', '›', 'ﬁ', 'ﬂ', //
    '‡', '·', '‚', '„', '‰', 'Â', 'Ê', 'Á', 'Ë', 'È', 'Í', 'Î', 'Ï', 'Ì', 'Ó', 'Ô', //
    '\u{f8ff}', 'Ò', 'Ú', 'Û', 'Ù', 'ı', 'ˆ', '˜', '¯', '˘', '˙', '˚', '¸', '˝', '˛', 'ˇ', //
];

/// The Mac OS Roman byte of `c`, if it has one. O(1) for ASCII, else O(128).
pub fn to_mac_roman(c: char) -> Option<u8> {
    if c.is_ascii() {
        return Some(c as u8);
    }
    MAC_ROMAN
        .iter()
        .position(|&roman| roman == c)
        .map(|index| 0x80 + index as u8)
}

/// The character of Mac OS Roman byte `byte`. O(1).
pub fn from_mac_roman(byte: u8) -> char {
    if byte < 0x80 {
        char::from(byte)
    } else {
        MAC_ROMAN[usize::from(byte - 0x80)]
    }
}

/// The Macintosh language ID of Turkish.
pub const TURKISH: u16 = 17;

/// The characters of the bytes from 0xDA in Mac OS Turkish, which gives
/// 0xF5 none and is otherwise Mac OS Roman (Apple's `TURKISH.TXT`).
const TURKISH_LETTERS: [char; 6] = ['Ğ', 'ğ', 'İ', 'ı', 'Ş', 'ş'];

/// The character of Mac OS Turkish byte `byte`, if it has one. O(1).
pub fn from_mac_turkish(byte: u8) -> Option<char> {
    match byte {
        0xda..=0xdf => Some(TURKISH_LETTERS[usize::from(byte - 0xda)]),
        0xf5 => None,
        _ => Some(from_mac_roman(byte)),
    }
}

/// The Mac OS Turkish byte of `c`, if it has one. O(1): at most the 134
/// letters and Roman bytes past ASCII are searched.
pub fn to_mac_turkish(c: char) -> Option<u8> {
    match TURKISH_LETTERS.iter().position(|&letter| letter == c) {
        Some(index) => Some(0xda + index as u8),
        None => to_mac_roman(c).filter(|&byte| from_mac_turkish(byte) == Some(c)),
    }
}

/// Family, subfamily, typographic family and subfamily, and the WWS
/// family and subfamily: the name IDs discovery reads.
pub const FAMILY: u16 = 1;
pub const SUBFAMILY: u16 = 2;
pub const TYPOGRAPHIC_FAMILY: u16 = 16;
pub const TYPOGRAPHIC_SUBFAMILY: u16 = 17;
pub const WWS_FAMILY: u16 = 21;
pub const WWS_SUBFAMILY: u16 = 22;

/// The preference among records of one name ID, lower first, of a record
/// of `platform`, `encoding`, and `language`: a Windows Unicode record in
/// US English, then any Windows Unicode record, then a Unicode-platform
/// record, then a Macintosh Roman record in English; `None` for others.
fn rank(platform: u16, encoding: u16, language: u16) -> Option<u8> {
    match (platform, encoding, language) {
        (3, 1 | 10, 0x409) => Some(0),
        (3, 1 | 10, _) => Some(1),
        (0, _, _) => Some(2),
        (1, 0, 0) => Some(3),
        _ => None,
    }
}

/// Whether a record's string can be decoded: Windows Unicode,
/// Unicode-platform, and Macintosh Roman records, in any language.
fn readable(platform: u16, encoding: u16) -> bool {
    matches!((platform, encoding), (3, 1 | 10) | (0, _) | (1, 0))
}

/// The string of name ID `id`: from the record of the lowest `rank`,
/// the first of them; `None` when there is none or that record lies past
/// the table. O(r + l) for r records and the string's l bytes.
pub fn name(data: &[u8], id: u16) -> Result<Option<String>> {
    let mut reader = Reader::new(data);
    let _version = reader.u16()?;
    let count = reader.u16()?;
    let storage = usize::from(reader.u16()?);
    // The best record so far: its rank, lower first, its platform and
    // language, and its bytes.
    let mut best: Option<(u8, [u16; 2], usize, usize)> = None;
    for _ in 0..count {
        let platform = reader.u16()?;
        let encoding = reader.u16()?;
        let language = reader.u16()?;
        let name_id = reader.u16()?;
        let length = usize::from(reader.u16()?);
        let offset = usize::from(reader.u16()?);
        if name_id != id {
            continue;
        }
        let Some(rank) = rank(platform, encoding, language) else {
            continue;
        };
        if best.is_none_or(|(rank_so_far, ..)| rank < rank_so_far) {
            best = Some((rank, [platform, language], storage + offset, length));
        }
    }
    let Some((_, [platform, language], start, length)) = best else {
        return Ok(None);
    };
    Ok(data
        .get(start..start + length)
        .map(|bytes| decode(platform, language, bytes)))
}

/// A `name` table's readable records grouped by name ID, so that many
/// names are found in one pass over the records.
pub struct Names<'a> {
    data: &'a [u8],
    /// The readable records before the first that does not fit the table,
    /// sorted by name ID and within one ID in record order.
    records: Vec<Record>,
    /// Whether a record does not fit the table.
    truncated: bool,
}

/// A readable `name` record: its name ID, its [`rank`] (`u8::MAX` for
/// none), its platform and language, and where its string lies.
#[derive(Clone, Copy)]
struct Record {
    id: u16,
    rank: u8,
    platform: u16,
    language: u16,
    start: usize,
    length: usize,
}

impl<'a> Names<'a> {
    /// The records of the `name` table `data`; an error when its header
    /// does not fit. O(r log r) for r records.
    pub fn parse(data: &'a [u8]) -> Result<Names<'a>> {
        let mut reader = Reader::new(data);
        let _version = reader.u16()?;
        let count = reader.u16()?;
        let storage = usize::from(reader.u16()?);
        let mut records = Vec::with_capacity(usize::from(count).min(data.len() / 12));
        let mut truncated = false;
        let mut next = || -> Result<[u16; 6]> {
            Ok([
                reader.u16()?,
                reader.u16()?,
                reader.u16()?,
                reader.u16()?,
                reader.u16()?,
                reader.u16()?,
            ])
        };
        for _ in 0..count {
            let Ok([platform, encoding, language, id, length, offset]) = next() else {
                truncated = true;
                break;
            };
            if readable(platform, encoding) {
                records.push(Record {
                    id,
                    rank: rank(platform, encoding, language).unwrap_or(u8::MAX),
                    platform,
                    language,
                    start: storage + usize::from(offset),
                    length: usize::from(length),
                });
            }
        }
        records.sort_by_key(|record| record.id);
        Ok(Names {
            data,
            records,
            truncated,
        })
    }

    /// The readable records of name ID `id`, in record order. O(log r).
    fn of(&self, id: u16) -> &[Record] {
        let start = self.records.partition_point(|record| record.id < id);
        let length = self.records[start..].partition_point(|record| record.id == id);
        &self.records[start..start + length]
    }

    /// The bytes of the readable records of name ID `id` and of their strings,
    /// in the measure of which [`name`](Self::name) and [`all`](Self::all) read
    /// them. O(log r + k) for k records of the ID.
    pub fn size(&self, id: u16) -> u64 {
        let records = self.of(id).iter();
        records.map(|record| 12 + record.length as u64).sum()
    }

    /// [`name`]'s string of `id`, `None` also when a record does not fit
    /// the table. O(log r + k + l) for k records of the ID and the
    /// string's l bytes.
    pub fn name(&self, id: u16) -> Option<String> {
        if self.truncated {
            return None;
        }
        let mut best: Option<&Record> = None;
        for record in self.of(id) {
            if record.rank != u8::MAX && best.is_none_or(|best| record.rank < best.rank) {
                best = Some(record);
            }
        }
        let best = best?;
        self.data
            .get(best.start..best.start + best.length)
            .map(|bytes| decode(best.platform, best.language, bytes))
    }

    /// The first `max` distinct strings of name ID `id` in readable records,
    /// in record order. A record past the table or longer than `max_bytes`
    /// is skipped, so a table of many long overlapping records costs at
    /// most k × `max_bytes`; none when a record that does not fit the table
    /// comes before the `max`th string. O(log r + k × b × max) for k
    /// records of the ID of at most b bytes.
    pub fn all(&self, id: u16, max: usize, max_bytes: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for record in self.of(id) {
            if record.length > max_bytes {
                continue;
            }
            if let Some(bytes) = self.data.get(record.start..record.start + record.length) {
                let string = decode(record.platform, record.language, bytes);
                if !out.contains(&string) {
                    out.push(string);
                    if out.len() >= max {
                        return out;
                    }
                }
            }
        }
        if self.truncated {
            out.clear();
        }
        out
    }
}

/// A record's string: Mac OS Roman bytes on the Macintosh platform, or Mac
/// OS Turkish ones in Turkish, else UTF-16BE; with what is no character,
/// an unpaired surrogate or Turkish's 0xF5, replaced. O(l).
fn decode(platform: u16, language: u16, bytes: &[u8]) -> String {
    match (platform, language) {
        (1, TURKISH) => bytes
            .iter()
            .map(|&byte| from_mac_turkish(byte).unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect(),
        (1, _) => bytes.iter().map(|&byte| from_mac_roman(byte)).collect(),
        _ => {
            let units = bytes
                .chunks_exact(2)
                .map(|pair| u16::from_be_bytes([pair[0], pair[1]]));
            char::decode_utf16(units)
                .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    #[test]
    fn picks_windows_english_then_other_records() {
        let mut table = Bytes::default();
        let strings: [(u16, u16, u16, u16, &[u8]); 4] = [
            (1, 0, 0, 1, b"Mac\x8e"),
            (3, 1, 0x40c, 1, &[0, b'F', 0, b'r']),
            (3, 1, 0x409, 1, &[0, b'E', 0, b'n']),
            (1, 0, 0, 2, b"Bold"),
        ];
        table.u16(0).u16(4).u16(6 + 12 * 4);
        let mut offset = 0;
        for (platform, encoding, language, id, bytes) in strings {
            table.u16(platform).u16(encoding).u16(language).u16(id);
            table.u16(bytes.len() as u16).u16(offset);
            offset += bytes.len() as u16;
        }
        for (.., bytes) in strings {
            table.bytes(bytes);
        }
        // `Names` finds what `name` does.
        let both = |table: &[u8], id: u16| {
            let found = name(table, id).unwrap();
            assert_eq!(Names::parse(table).unwrap().name(id), found);
            found
        };
        assert_eq!(both(&table.0, FAMILY), Some("En".to_owned()));
        assert_eq!(both(&table.0, SUBFAMILY), Some("Bold".to_owned()));
        assert_eq!(both(&table.0, 16), None);
        // Without the English Windows record, French wins over Macintosh.
        table.0[6 + 12 * 2 + 6] = 9;
        assert_eq!(both(&table.0, FAMILY), Some("Fr".to_owned()));
        table.0[6 + 12 + 6] = 9;
        assert_eq!(both(&table.0, FAMILY), Some("Macé".to_owned()));
        // A record that does not fit the table fails every name.
        table.0[2] = 1;
        assert!(name(&table.0, FAMILY).is_err());
        assert_eq!(Names::parse(&table.0).unwrap().name(FAMILY), None);
    }

    #[test]
    fn lists_every_language_s_string_once() {
        let mut table = Bytes::default();
        let strings: [(u16, u16, u16, u16, &[u8]); 5] = [
            (1, 0, 0, 1, b"Mac\x8e"),
            (3, 1, 0x40c, 1, &[0, b'F', 0, b'r']),
            (3, 1, 0x409, 1, &[0, b'F', 0, b'r']),
            (3, 1, 0x411, 1, &[0x30, 0x42]),
            (1, 1, 0, 1, b"Ignored"),
        ];
        table.u16(0).u16(5).u16(6 + 12 * 5);
        let mut offset = 0;
        for (platform, encoding, language, id, bytes) in strings {
            table.u16(platform).u16(encoding).u16(language).u16(id);
            table.u16(bytes.len() as u16).u16(offset);
            offset += bytes.len() as u16;
        }
        for (.., bytes) in strings {
            table.bytes(bytes);
        }
        let names = Names::parse(&table.0).unwrap();
        assert_eq!(
            names.all(FAMILY, 8, 64),
            ["Macé".to_owned(), "Fr".to_owned(), "\u{3042}".to_owned()]
        );
        assert!(names.all(SUBFAMILY, 8, 64).is_empty());
        assert!(Names::parse(&table.0[..4]).is_err());
        // The count and length limits.
        assert_eq!(names.all(FAMILY, 2, 64).len(), 2);
        assert_eq!(names.all(FAMILY, 8, 2), ["\u{3042}".to_owned()]);
        // A record that does not fit the table, here past 260 the count
        // claims, ends the strings, unless the count was reached before it.
        table.0[2] = 1;
        let truncated = Names::parse(&table.0).unwrap();
        assert!(truncated.all(FAMILY, 8, 64).is_empty());
        assert_eq!(
            truncated.all(FAMILY, 2, 64),
            ["Macé".to_owned(), "Fr".to_owned()]
        );
    }

    #[test]
    fn reads_macintosh_records_in_turkish_as_mac_turkish() {
        let mut table = Bytes::default();
        table.u16(0).u16(1).u16(18);
        table.u16(1).u16(0).u16(TURKISH).u16(FAMILY);
        table.u16(6).u16(0).bytes(b"\xdeark\xdd\xf5");
        let names = Names::parse(&table.0).unwrap();
        // Mac OS Turkish has no character 0xF5.
        assert_eq!(names.all(FAMILY, 8, 64), ["Şarkı\u{fffd}"]);
    }

    #[test]
    fn maps_mac_roman_both_ways() {
        assert_eq!(to_mac_roman('A'), Some(0x41));
        assert_eq!(to_mac_roman('é'), Some(0x8e));
        assert_eq!(to_mac_roman('€'), Some(0xdb));
        assert_eq!(to_mac_roman('Ж'), None);
        for byte in 0..=255u8 {
            assert_eq!(to_mac_roman(from_mac_roman(byte)), Some(byte));
        }
    }
}

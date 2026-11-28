//! `name`: the face's strings, and the Mac OS Roman encoding that its
//! Macintosh records and `cmap`'s 1/0 subtables use.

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

/// Family, subfamily, typographic family and subfamily, and the WWS
/// family and subfamily: the name IDs discovery reads.
pub const FAMILY: u16 = 1;
pub const SUBFAMILY: u16 = 2;
pub const TYPOGRAPHIC_FAMILY: u16 = 16;
pub const TYPOGRAPHIC_SUBFAMILY: u16 = 17;
pub const WWS_FAMILY: u16 = 21;
pub const WWS_SUBFAMILY: u16 = 22;

/// The string of name ID `id`: from a Windows Unicode record in US English
/// first, then any Windows Unicode record, then a Unicode-platform record,
/// then a Macintosh Roman record in English; `None` when there is none or
/// the chosen record lies past the table. O(r + l) for r records and the
/// string's l bytes.
pub fn name(data: &[u8], id: u16) -> Result<Option<String>> {
    let mut reader = Reader::new(data);
    let _version = reader.u16()?;
    let count = reader.u16()?;
    let storage = usize::from(reader.u16()?);
    // The best record so far: its rank, lower first, and its bytes.
    let mut best: Option<(u8, u16, usize, usize)> = None;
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
        let rank = match (platform, encoding, language) {
            (3, 1 | 10, 0x409) => 0,
            (3, 1 | 10, _) => 1,
            (0, _, _) => 2,
            (1, 0, 0) => 3,
            _ => continue,
        };
        if best.is_none_or(|(rank_so_far, ..)| rank < rank_so_far) {
            best = Some((rank, platform, storage + offset, length));
        }
    }
    let Some((_, platform, start, length)) = best else {
        return Ok(None);
    };
    Ok(data
        .get(start..start + length)
        .map(|bytes| decode(platform, bytes)))
}

/// The first `max` distinct strings of name ID `id` in the records
/// [`name`] chooses among, in any language: Windows Unicode,
/// Unicode-platform, and Macintosh Roman records, in record order. A
/// record past the table or longer than `max_bytes` is skipped, so a table
/// of many long overlapping records costs at most r × `max_bytes`.
/// O(r × b × max) for r records of at most b bytes.
pub fn all(data: &[u8], id: u16, max: usize, max_bytes: usize) -> Result<Vec<String>> {
    let mut reader = Reader::new(data);
    let _version = reader.u16()?;
    let count = reader.u16()?;
    let storage = usize::from(reader.u16()?);
    let mut out: Vec<String> = Vec::new();
    for _ in 0..count {
        let platform = reader.u16()?;
        let encoding = reader.u16()?;
        let _language = reader.u16()?;
        let name_id = reader.u16()?;
        let length = usize::from(reader.u16()?);
        let start = storage + usize::from(reader.u16()?);
        let readable = matches!((platform, encoding), (3, 1 | 10) | (0, _) | (1, 0));
        if name_id != id || !readable || length > max_bytes {
            continue;
        }
        if let Some(bytes) = data.get(start..start + length) {
            let string = decode(platform, bytes);
            if !out.contains(&string) {
                out.push(string);
                if out.len() >= max {
                    break;
                }
            }
        }
    }
    Ok(out)
}

/// A record's string: Mac OS Roman bytes on the Macintosh platform, else
/// UTF-16BE with unpaired surrogates replaced. O(l).
fn decode(platform: u16, bytes: &[u8]) -> String {
    if platform == 1 {
        bytes.iter().map(|&byte| from_mac_roman(byte)).collect()
    } else {
        let units = bytes
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]));
        char::decode_utf16(units)
            .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect()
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
        assert_eq!(name(&table.0, FAMILY), Ok(Some("En".to_owned())));
        assert_eq!(name(&table.0, SUBFAMILY), Ok(Some("Bold".to_owned())));
        assert_eq!(name(&table.0, 16), Ok(None));
        // Without the English Windows record, French wins over Macintosh.
        table.0[6 + 12 * 2 + 6] = 9;
        assert_eq!(name(&table.0, FAMILY), Ok(Some("Fr".to_owned())));
        table.0[6 + 12 + 6] = 9;
        assert_eq!(name(&table.0, FAMILY), Ok(Some("Macé".to_owned())));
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
        assert_eq!(
            all(&table.0, FAMILY, 8, 64),
            Ok(vec![
                "Macé".to_owned(),
                "Fr".to_owned(),
                "\u{3042}".to_owned()
            ])
        );
        assert_eq!(all(&table.0, SUBFAMILY, 8, 64), Ok(vec![]));
        assert!(all(&table.0[..20], FAMILY, 8, 64).is_err());
        // The count and length limits.
        assert_eq!(all(&table.0, FAMILY, 2, 64).unwrap().len(), 2);
        assert_eq!(all(&table.0, FAMILY, 8, 2), Ok(vec!["\u{3042}".to_owned()]));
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

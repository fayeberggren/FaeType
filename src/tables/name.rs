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

/// 64-bit sort key `(platform, encoding, language, name_id)` of a 12-byte
/// `name` record. O(1).
#[inline(always)]
fn rec_key(rec: &[u8; 12]) -> u64 {
    u64::from_be_bytes([
        rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], rec[7],
    ])
}

/// Checks whether a `name` table's records are sorted by `(platform, encoding,
/// language, name_id)` as OpenType specifies. O(r) for r records.
pub(crate) fn is_sorted(data: &[u8]) -> bool {
    if data.len() < 6 {
        return false;
    }
    let count = usize::from(u16::from_be_bytes([data[2], data[3]]));
    let available = (data.len() - 6) / 12;
    if count > available {
        return false;
    }
    let records = data[6..6 + 12 * count].as_chunks::<12>().0;
    records.windows(2).all(|w| rec_key(&w[0]) <= rec_key(&w[1]))
}

/// Binary-search variant of [`name`] for a table already known to be sorted by
/// `(platform, encoding, language, name_id)`. Checks rank-0 Windows English
/// `(3, 1, 0x409, id)` and `(3, 10, 0x409, id)` first, then falls back to the
/// general linear scan for other ranks. O(log r + l) for Windows English hits,
/// else O(r + l).
pub(crate) fn name_sorted(data: &[u8], id: u16, sorted: bool) -> Result<Option<String>> {
    if sorted {
        let count = usize::from(u16::from_be_bytes([data[2], data[3]]));
        let storage = usize::from(u16::from_be_bytes([data[4], data[5]]));
        let records = data[6..6 + 12 * count].as_chunks::<12>().0;
        for target_enc in [1u16, 10u16] {
            let key =
                (3u64 << 48) | (u64::from(target_enc) << 32) | (0x409u64 << 16) | u64::from(id);
            let idx = records.partition_point(|r| rec_key(r) < key);
            if let Some(rec) = records.get(idx)
                && rec_key(rec) == key
            {
                let length = usize::from(rec_u16(rec, 8));
                let start = storage + usize::from(rec_u16(rec, 10));
                return Ok(data
                    .get(start..start + length)
                    .map(|bytes| decode(3, 0x409, bytes)));
            }
        }
    }
    name(data, id)
}

/// The string of name ID `id`: from the record of the lowest `rank`,
/// the first of them; `None` when there is none or that record lies past
/// the table. O(r + l) for r records and the string's l bytes.
pub fn name(data: &[u8], id: u16) -> Result<Option<String>> {
    let mut reader = Reader::new(data);
    let _version = reader.u16()?;
    let count = usize::from(reader.u16()?);
    let storage = usize::from(reader.u16()?);
    let available = (data.len() - 6) / 12;
    if count > available {
        return Err(super::TRUNCATED);
    }
    let records = data[6..6 + 12 * count].as_chunks::<12>().0;
    // The best record so far: its rank, lower first, its platform and
    // language, and its bytes.
    let mut best: Option<(u8, [u16; 2], usize, usize)> = None;
    for rec in records {
        if rec_u16(rec, 6) != id {
            continue;
        }
        let platform = rec_u16(rec, 0);
        let encoding = rec_u16(rec, 2);
        let language = rec_u16(rec, 4);
        let Some(rank) = rank(platform, encoding, language) else {
            continue;
        };
        if best.is_none_or(|(rank_so_far, ..)| rank < rank_so_far) {
            let length = usize::from(rec_u16(rec, 8));
            let offset = usize::from(rec_u16(rec, 10));
            best = Some((rank, [platform, language], storage + offset, length));
            if rank == 0 {
                break;
            }
        }
    }
    let Some((_, [platform, language], start, length)) = best else {
        return Ok(None);
    };
    Ok(data
        .get(start..start + length)
        .map(|bytes| decode(platform, language, bytes)))
}

/// A `name` table's readable records, kept zero-copy over the raw record array.
pub struct Names<'a> {
    data: &'a [u8],
    storage: usize,
    /// Complete 12-byte records before any truncation.
    records: &'a [[u8; 12]],
    /// Whether the header claims more records than fit in `data`.
    truncated: bool,
}

/// Reads a big-endian `u16` from bytes `at..at + 2` of a 12-byte record. O(1).
#[inline(always)]
fn rec_u16(rec: &[u8; 12], at: usize) -> u16 {
    u16::from_be_bytes([rec[at], rec[at + 1]])
}

impl<'a> Names<'a> {
    /// The records of the `name` table `data`; an error when its header
    /// does not fit. O(1), zero heap allocations.
    pub fn parse(data: &'a [u8]) -> Result<Names<'a>> {
        let mut reader = Reader::new(data);
        let _version = reader.u16()?;
        let count = usize::from(reader.u16()?);
        let storage = usize::from(reader.u16()?);
        let available = (data.len() - 6) / 12;
        let truncated = count > available;
        let valid = count.min(available);
        let records = data[6..6 + 12 * valid].as_chunks::<12>().0;
        Ok(Names {
            data,
            storage,
            records,
            truncated,
        })
    }

    /// The bytes of the readable records of name ID `id` and of their strings,
    /// in the measure of which [`name`](Self::name) and [`all`](Self::all) read
    /// them. O(r) for r records.
    pub fn size(&self, id: u16) -> u64 {
        let mut total = 0u64;
        for rec in self.records {
            if rec_u16(rec, 6) == id && readable(rec_u16(rec, 0), rec_u16(rec, 2)) {
                total += 12 + u64::from(rec_u16(rec, 8));
            }
        }
        total
    }

    /// [`name`]'s string of `id`, `None` also when a record does not fit
    /// the table. O(r + l) for r records and the string's l bytes.
    pub fn name(&self, id: u16) -> Option<String> {
        if self.truncated {
            return None;
        }
        let mut best: Option<(u8, u16, u16, usize, usize)> = None;
        for rec in self.records {
            if rec_u16(rec, 6) != id {
                continue;
            }
            let platform = rec_u16(rec, 0);
            let encoding = rec_u16(rec, 2);
            let language = rec_u16(rec, 4);
            let Some(rank) = rank(platform, encoding, language) else {
                continue;
            };
            if best.is_none_or(|(r, ..)| rank < r) {
                let length = usize::from(rec_u16(rec, 8));
                let start = self.storage + usize::from(rec_u16(rec, 10));
                best = Some((rank, platform, language, start, length));
                if rank == 0 {
                    break;
                }
            }
        }
        let (_, platform, language, start, length) = best?;
        self.data
            .get(start..start + length)
            .map(|bytes| decode(platform, language, bytes))
    }

    /// The first `max` distinct strings of name ID `id` in readable records,
    /// in record order. A record past the table or longer than `max_bytes`
    /// is skipped, so a table of many long overlapping records costs at
    /// most k × `max_bytes`; none when a record that does not fit the table
    /// comes before the `max`th string. O(r + k × b × max) for r records and
    /// k records of the ID of at most b bytes.
    pub fn all(&self, id: u16, max: usize, max_bytes: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut seen_raw: Vec<(u8, &[u8])> = Vec::new();
        for rec in self.records {
            if rec_u16(rec, 6) != id {
                continue;
            }
            let platform = rec_u16(rec, 0);
            let encoding = rec_u16(rec, 2);
            if !readable(platform, encoding) {
                continue;
            }
            let length = usize::from(rec_u16(rec, 8));
            if length > max_bytes {
                continue;
            }
            let start = self.storage + usize::from(rec_u16(rec, 10));
            let Some(bytes) = self.data.get(start..start + length) else {
                continue;
            };
            let language = rec_u16(rec, 4);
            let bucket = match (platform, language) {
                (1, TURKISH) => 2,
                (1, _) => 1,
                _ => 0,
            };
            if seen_raw.contains(&(bucket, bytes)) {
                continue;
            }
            if seen_raw.len() < 64 {
                seen_raw.push((bucket, bytes));
            }
            let string = decode(platform, language, bytes);
            if !out.contains(&string) {
                out.push(string);
                if out.len() >= max {
                    return out;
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
        (1, TURKISH) => {
            if bytes.is_ascii() {
                return std::str::from_utf8(bytes).expect("ASCII").to_owned();
            }
            let mut out = String::with_capacity(bytes.len());
            for &byte in bytes {
                out.push(from_mac_turkish(byte).unwrap_or(char::REPLACEMENT_CHARACTER));
            }
            out
        }
        (1, _) => {
            if bytes.is_ascii() {
                return std::str::from_utf8(bytes).expect("ASCII").to_owned();
            }
            let mut out = String::with_capacity(bytes.len());
            for &byte in bytes {
                out.push(from_mac_roman(byte));
            }
            out
        }
        _ => {
            let pairs = bytes.as_chunks::<2>().0;
            // Single-pass optimistic ASCII UTF-16BE decode; fall back to full
            // UTF-16 decoding on the first non-ASCII code unit.
            let mut ascii = Vec::with_capacity(pairs.len());
            for (i, &[hi, lo]) in pairs.iter().enumerate() {
                if hi == 0 && lo < 0x80 {
                    ascii.push(lo);
                } else {
                    let mut out = String::from_utf8(ascii).expect("ASCII");
                    out.reserve(pairs.len() - i);
                    let units = pairs[i..].iter().map(|&pair| u16::from_be_bytes(pair));
                    for c in char::decode_utf16(units) {
                        out.push(c.unwrap_or(char::REPLACEMENT_CHARACTER));
                    }
                    return out;
                }
            }
            String::from_utf8(ascii).expect("ASCII")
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

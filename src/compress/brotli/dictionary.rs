//! Brotli's static dictionary and word transforms (RFC 7932 section 8 and
//! appendices A and B).
//!
//! `dictionary.bin` is google/brotli's `c/common/dictionary.bin`,
//! Copyright 2009, 2010, 2013-2016 by the Brotli Authors, under the MIT
//! license in `LICENSE` beside it and in `THIRD-PARTY.txt`: the
//! 122.784 bytes of appendix A.

/// Appendix A's DICT array.
static DICTIONARY: &[u8; 122_784] = include_bytes!("dictionary.bin");

/// NDBITS: log2 of the number of words of each length.
const SIZE_BITS: [u8; 25] = [
    0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5,
];

/// DOFFSET: where the words of each length start. O(25).
const OFFSETS: [usize; 25] = {
    let mut offsets = [0; 25];
    let mut length = 4;
    while length < 24 {
        offsets[length + 1] = offsets[length] + length * (1 << SIZE_BITS[length]);
        length += 1;
    }
    offsets
};

/// The shortest and longest dictionary words.
pub(super) const MIN_LENGTH: usize = 4;
pub(super) const MAX_LENGTH: usize = 24;

/// The longest transformed word: a 24-byte word and 13 added bytes.
pub(super) const MAX_TRANSFORMED: usize = 37;

/// The elementary transforms, numbered as appendix B serializes them.
const IDENTITY: u8 = 0;
const FERMENT_FIRST: u8 = 1;
const FERMENT_ALL: u8 = 2;
/// `OMIT_FIRST + k` omits the first k bytes, and `OMIT_LAST + k` the last.
const OMIT_FIRST: u8 = 2;
const OMIT_LAST: u8 = 11;

/// Appendix B's 121 transforms: prefix, elementary transform, suffix.
const TRANSFORMS: [(&[u8], u8, &[u8]); 121] = [
    (b"", IDENTITY, b""),
    (b"", IDENTITY, b" "),
    (b" ", IDENTITY, b" "),
    (b"", OMIT_FIRST + 1, b""),
    (b"", FERMENT_FIRST, b" "),
    (b"", IDENTITY, b" the "),
    (b" ", IDENTITY, b""),
    (b"s ", IDENTITY, b" "),
    (b"", IDENTITY, b" of "),
    (b"", FERMENT_FIRST, b""),
    (b"", IDENTITY, b" and "),
    (b"", OMIT_FIRST + 2, b""),
    (b"", OMIT_LAST + 1, b""),
    (b", ", IDENTITY, b" "),
    (b"", IDENTITY, b", "),
    (b" ", FERMENT_FIRST, b" "),
    (b"", IDENTITY, b" in "),
    (b"", IDENTITY, b" to "),
    (b"e ", IDENTITY, b" "),
    (b"", IDENTITY, b"\""),
    (b"", IDENTITY, b"."),
    (b"", IDENTITY, b"\">"),
    (b"", IDENTITY, b"\n"),
    (b"", OMIT_LAST + 3, b""),
    (b"", IDENTITY, b"]"),
    (b"", IDENTITY, b" for "),
    (b"", OMIT_FIRST + 3, b""),
    (b"", OMIT_LAST + 2, b""),
    (b"", IDENTITY, b" a "),
    (b"", IDENTITY, b" that "),
    (b" ", FERMENT_FIRST, b""),
    (b"", IDENTITY, b". "),
    (b".", IDENTITY, b""),
    (b" ", IDENTITY, b", "),
    (b"", OMIT_FIRST + 4, b""),
    (b"", IDENTITY, b" with "),
    (b"", IDENTITY, b"'"),
    (b"", IDENTITY, b" from "),
    (b"", IDENTITY, b" by "),
    (b"", OMIT_FIRST + 5, b""),
    (b"", OMIT_FIRST + 6, b""),
    (b" the ", IDENTITY, b""),
    (b"", OMIT_LAST + 4, b""),
    (b"", IDENTITY, b". The "),
    (b"", FERMENT_ALL, b""),
    (b"", IDENTITY, b" on "),
    (b"", IDENTITY, b" as "),
    (b"", IDENTITY, b" is "),
    (b"", OMIT_LAST + 7, b""),
    (b"", OMIT_LAST + 1, b"ing "),
    (b"", IDENTITY, b"\n\t"),
    (b"", IDENTITY, b":"),
    (b" ", IDENTITY, b". "),
    (b"", IDENTITY, b"ed "),
    (b"", OMIT_FIRST + 9, b""),
    (b"", OMIT_FIRST + 7, b""),
    (b"", OMIT_LAST + 6, b""),
    (b"", IDENTITY, b"("),
    (b"", FERMENT_FIRST, b", "),
    (b"", OMIT_LAST + 8, b""),
    (b"", IDENTITY, b" at "),
    (b"", IDENTITY, b"ly "),
    (b" the ", IDENTITY, b" of "),
    (b"", OMIT_LAST + 5, b""),
    (b"", OMIT_LAST + 9, b""),
    (b" ", FERMENT_FIRST, b", "),
    (b"", FERMENT_FIRST, b"\""),
    (b".", IDENTITY, b"("),
    (b"", FERMENT_ALL, b" "),
    (b"", FERMENT_FIRST, b"\">"),
    (b"", IDENTITY, b"=\""),
    (b" ", IDENTITY, b"."),
    (b".com/", IDENTITY, b""),
    (b" the ", IDENTITY, b" of the "),
    (b"", FERMENT_FIRST, b"'"),
    (b"", IDENTITY, b". This "),
    (b"", IDENTITY, b","),
    (b".", IDENTITY, b" "),
    (b"", FERMENT_FIRST, b"("),
    (b"", FERMENT_FIRST, b"."),
    (b"", IDENTITY, b" not "),
    (b" ", IDENTITY, b"=\""),
    (b"", IDENTITY, b"er "),
    (b" ", FERMENT_ALL, b" "),
    (b"", IDENTITY, b"al "),
    (b" ", FERMENT_ALL, b""),
    (b"", IDENTITY, b"='"),
    (b"", FERMENT_ALL, b"\""),
    (b"", FERMENT_FIRST, b". "),
    (b" ", IDENTITY, b"("),
    (b"", IDENTITY, b"ful "),
    (b" ", FERMENT_FIRST, b". "),
    (b"", IDENTITY, b"ive "),
    (b"", IDENTITY, b"less "),
    (b"", FERMENT_ALL, b"'"),
    (b"", IDENTITY, b"est "),
    (b" ", FERMENT_FIRST, b"."),
    (b"", FERMENT_ALL, b"\">"),
    (b" ", IDENTITY, b"='"),
    (b"", FERMENT_FIRST, b","),
    (b"", IDENTITY, b"ize "),
    (b"", FERMENT_ALL, b"."),
    (b"\xc2\xa0", IDENTITY, b""),
    (b" ", IDENTITY, b","),
    (b"", FERMENT_FIRST, b"=\""),
    (b"", FERMENT_ALL, b"=\""),
    (b"", IDENTITY, b"ous "),
    (b"", FERMENT_ALL, b", "),
    (b"", FERMENT_FIRST, b"='"),
    (b" ", FERMENT_FIRST, b","),
    (b" ", FERMENT_ALL, b"=\""),
    (b" ", FERMENT_ALL, b", "),
    (b"", FERMENT_ALL, b","),
    (b"", FERMENT_ALL, b"("),
    (b"", FERMENT_ALL, b". "),
    (b" ", FERMENT_ALL, b"."),
    (b"", FERMENT_ALL, b"='"),
    (b" ", FERMENT_ALL, b". "),
    (b" ", FERMENT_FIRST, b"=\""),
    (b" ", FERMENT_ALL, b"='"),
    (b" ", FERMENT_FIRST, b"='"),
];

/// Writes into `out` the dictionary word of `length` bytes, between
/// [`MIN_LENGTH`] and [`MAX_LENGTH`], that `word_id` names, transformed as
/// it says, and returns the result's length, or `None` when `word_id`
/// names a transform past the 121. O(length).
pub(super) fn word(length: usize, word_id: u32, out: &mut [u8; MAX_TRANSFORMED]) -> Option<usize> {
    let bits = SIZE_BITS[length];
    let index = word_id as usize & ((1 << bits) - 1);
    let (prefix, kind, suffix) = *TRANSFORMS.get((word_id >> bits) as usize)?;
    let start = OFFSETS[length] + index * length;
    let mut word = &DICTIONARY[start..start + length];
    match kind {
        IDENTITY | FERMENT_FIRST | FERMENT_ALL => {}
        k if k <= OMIT_LAST => word = &word[word.len().min((k - OMIT_FIRST) as usize)..],
        k => word = &word[..word.len().saturating_sub((k - OMIT_LAST) as usize)],
    }
    out[..prefix.len()].copy_from_slice(prefix);
    let body = prefix.len()..prefix.len() + word.len();
    out[body.clone()].copy_from_slice(word);
    match kind {
        FERMENT_FIRST if !word.is_empty() => {
            ferment(&mut out[body.clone()], 0);
        }
        FERMENT_ALL => {
            let mut at = 0;
            while at < word.len() {
                at += ferment(&mut out[body.clone()], at);
            }
        }
        _ => {}
    }
    out[body.end..body.end + suffix.len()].copy_from_slice(suffix);
    Some(body.end + suffix.len())
}

/// Section 8's Ferment: uppercases the UTF-8 character at `at` the way
/// Brotli does, flipping one bit of the byte that holds its case, and
/// returns the character's length. O(1).
fn ferment(word: &mut [u8], at: usize) -> usize {
    if word[at] < 192 {
        if word[at].is_ascii_lowercase() {
            word[at] ^= 32;
        }
        1
    } else if word[at] < 224 {
        if at + 1 < word.len() {
            word[at + 1] ^= 32;
        }
        2
    } else {
        if at + 2 < word.len() {
            word[at + 2] ^= 5;
        }
        3
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::checksum::crc32;
    use super::*;

    #[test]
    fn matches_the_rfcs_lengths_and_check_values() {
        // Appendix A: 122.784 bytes with CRC-32 0x5136cb04.
        assert_eq!(OFFSETS[24] + 24 * (1 << SIZE_BITS[24]), DICTIONARY.len());
        assert_eq!(crc32(0, DICTIONARY), 0x5136_cb04);
        // Appendix B: each transform as its prefix, a zero, its elementary
        // transform's number, its suffix, and a zero: 648 bytes with
        // CRC-32 0x3d965f81.
        let mut serialized = Vec::new();
        for (prefix, kind, suffix) in TRANSFORMS {
            serialized.extend_from_slice(prefix);
            serialized.push(0);
            serialized.push(kind);
            serialized.extend_from_slice(suffix);
            serialized.push(0);
        }
        assert_eq!(serialized.len(), 648);
        assert_eq!(crc32(0, &serialized), 0x3d96_5f81);
    }

    #[test]
    fn transforms_words() {
        let mut out = [0; MAX_TRANSFORMED];
        // The first 4-byte word, "time", plain and under transforms 9
        // (FermentFirst), 44 (FermentAll), 49 (OmitLast1 + "ing "), and 54
        // (OmitFirst9, which leaves nothing).
        let transformed = |id: u32, out: &mut [u8; MAX_TRANSFORMED]| {
            let length = word(4, id << 10, out).unwrap();
            out[..length].to_vec()
        };
        assert_eq!(transformed(0, &mut out), b"time");
        assert_eq!(transformed(9, &mut out), b"Time");
        assert_eq!(transformed(44, &mut out), b"TIME");
        assert_eq!(transformed(49, &mut out), b"timing ");
        assert_eq!(transformed(54, &mut out), b"");
        assert_eq!(transformed(73, &mut out), b" the time of the ");
        assert_eq!(word(4, 121 << 10, &mut out), None);
        // Ferment flips the case bit of two- and three-byte characters.
        let mut cyrillic = "дея".as_bytes().to_vec();
        assert_eq!(ferment(&mut cyrillic, 0), 2);
        assert_eq!(cyrillic, "Дея".as_bytes());
        let mut devanagari = "पु".as_bytes().to_vec();
        assert_eq!(ferment(&mut devanagari, 0), 3);
        assert_eq!(devanagari[2], "प".as_bytes()[2] ^ 5);
    }
}

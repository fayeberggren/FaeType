//! The spelling units of Thai, Lao, Khmer, Myanmar, Chinese, and Japanese
//! text, between which a word can start, and the rows of a table of weights
//! that they name. `tools/ucd-gen/` compiles this file too: it counts for a
//! table what the crate reads from it.

use Script::*;

/// A script whose words are written without spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    Thai,
    Lao,
    Khmer,
    Myanmar,
    /// Han, hiragana, and katakana, for word segmentation only.
    HanKana,
}

/// What a character is and does, as flags. A letter, with which a cluster
/// starts.
pub const LETTER: u8 = 1;
/// A mark on the letter before it.
pub const MARK: u8 = 2;
/// A letter that no word starts with: a vowel written after its consonant, or
/// the sign that repeats the word before it.
const JOINS: u8 = 4;
/// A letter or mark whose syllable needs the next letter.
const BINDS: u8 = 8;
/// A tone or another mark that spells no vowel.
const TONE: u8 = 16;
/// A mark that silences its letter or makes it end a syllable.
const KILLS: u8 = 32;
/// A mark that does so where only tones stand between the two.
const KILLS_BARE: u8 = 64;

/// The flags of the characters whose code points have each low byte, from
/// ranges of them, the later ones over the earlier. O(256).
const fn classes(ranges: &[(u8, u8, u8)]) -> [u8; 256] {
    let mut classes = [0; 256];
    let mut range = 0;
    while range < ranges.len() {
        let (first, last, class) = ranges[range];
        let mut byte = first as usize;
        while byte <= last as usize {
            classes[byte] = class;
            byte += 1;
        }
        range += 1;
    }
    classes
}

const THAI: [u8; 256] = classes(&[
    (0x01, 0x30, LETTER),
    (0x30, 0x33, LETTER | JOINS),
    (0x34, 0x3A, MARK),
    (0x31, 0x31, MARK | BINDS),
    (0x37, 0x37, MARK | BINDS),
    (0x40, 0x44, LETTER | BINDS),
    (0x45, 0x46, LETTER | JOINS),
    (0x47, 0x47, MARK),
    (0x48, 0x4E, MARK | TONE),
    (0x4C, 0x4C, MARK | TONE | KILLS),
]);

const LAO: [u8; 256] = classes(&[
    (0x81, 0x82, LETTER),
    (0x84, 0x84, LETTER),
    (0x86, 0x8A, LETTER),
    (0x8C, 0xA3, LETTER),
    (0xA5, 0xA5, LETTER),
    (0xA7, 0xAF, LETTER),
    (0xB0, 0xB3, LETTER | JOINS),
    (0xB4, 0xBC, MARK),
    (0xB1, 0xB1, MARK | BINDS),
    (0xBB, 0xBB, MARK | BINDS),
    (0xBD, 0xBD, LETTER | JOINS),
    (0xC0, 0xC4, LETTER | BINDS),
    (0xC6, 0xC6, LETTER | JOINS),
    (0xC8, 0xCE, MARK | TONE),
    (0xCC, 0xCC, MARK | TONE | KILLS),
    (0xDC, 0xDF, LETTER),
]);

const KHMER: [u8; 256] = classes(&[
    (0x80, 0xB3, LETTER),
    (0xB4, 0xD3, MARK),
    (0xCB, 0xCB, MARK | KILLS),
    (0xCD, 0xCD, MARK | KILLS),
    (0xD2, 0xD2, MARK | BINDS),
    (0xD7, 0xD7, LETTER | JOINS),
    (0xDC, 0xDC, LETTER),
    (0xDD, 0xDD, MARK),
]);

const MYANMAR: [u8; 256] = classes(&[
    (0x00, 0x9F, MARK),
    (0x00, 0x2A, LETTER),
    (0x37, 0x38, MARK | TONE),
    (0x39, 0x39, MARK | BINDS | KILLS),
    (0x3A, 0x3A, MARK | KILLS_BARE),
    (0x3F, 0x3F, LETTER),
    (0x40, 0x4F, 0),
    (0x50, 0x55, LETTER),
    (0x5A, 0x5D, LETTER),
    (0x61, 0x61, LETTER),
    (0x65, 0x66, LETTER),
    (0x6E, 0x70, LETTER),
    (0x75, 0x81, LETTER),
    (0x8E, 0x8E, LETTER),
    (0x90, 0x99, 0),
    (0x9E, 0x9F, LETTER),
]);

impl Script {
    /// The script of the letter that the UTF-8 text `bytes` starts with, if
    /// it is one of these scripts' blocks. `han_kana` includes Han, hiragana,
    /// and katakana. O(1).
    pub fn of(bytes: &[u8], han_kana: bool) -> Option<Script> {
        let script = match *bytes {
            [0xE0, 0xB8 | 0xB9, _, ..] => Thai,
            [0xE0, 0xBA | 0xBB, _, ..] => Lao,
            [0xE1, 0x80..=0x82, _, ..] => Myanmar,
            [0xE1, 0x9E | 0x9F, _, ..] => Khmer,
            [0xE3..=0xE9 | 0xEF | 0xF0, ..] if han_kana => HanKana,
            _ => return None,
        };
        (script.class(bytes).0 & LETTER != 0).then_some(script)
    }

    /// The flags of the character that `bytes` starts with (0 for one of
    /// another block that joins no letters), a non-zero number for it, and its
    /// UTF-8 byte length. O(1).
    pub fn class(self, bytes: &[u8]) -> (u8, u32, usize) {
        if self == HanKana {
            return match *bytes {
                // U+5000..=U+9FFF: 100% CJK Unified Ideographs (LETTER).
                [a @ 0xE5..=0xE9, b, c, ..] => {
                    let cp = (u32::from(a & 0x0F) << 12)
                        | (u32::from(b & 0x3F) << 6)
                        | u32::from(c & 0x3F);
                    (LETTER, cp, 3)
                }
                // U+4000..=U+4FFF excluding U+4DC0..=U+4DFF (0xE4 0xB7 ..).
                [0xE4, b, c, ..] if b != 0xB7 => {
                    let cp = 0x4000 | (u32::from(b & 0x3F) << 6) | u32::from(c & 0x3F);
                    (LETTER, cp, 3)
                }
                [a @ (0xE3 | 0xE4 | 0xEF), b, c, ..] => {
                    let cp = (u32::from(a & 0x0F) << 12)
                        | (u32::from(b & 0x3F) << 6)
                        | u32::from(c & 0x3F);
                    match cp {
                        0x3005
                        | 0x3007
                        | 0x3041..=0x3096
                        | 0x309B..=0x309F
                        | 0x30A1..=0x30FA
                        | 0x30FC..=0x30FF
                        | 0x31F0..=0x31FF
                        | 0x3400..=0x4DBF
                        | 0x4E00..=0x9FFF
                        | 0xF900..=0xFAFF => (LETTER, cp, 3),
                        0x3099..=0x309A | 0xFE00..=0xFE0F => (MARK, cp, 3),
                        _ => (0, 0, 0),
                    }
                }
                // CJK Unified Ideographs Extensions B–I (U+20000..=U+3FFFF).
                [0xF0, b @ 0xA0..=0xBF, c, d, ..] => {
                    let cp = (u32::from(b & 0x3F) << 12)
                        | (u32::from(c & 0x3F) << 6)
                        | u32::from(d & 0x3F);
                    (LETTER, cp, 4)
                }
                // Ideographic Variation Selectors (U+E0100..=U+E01EF).
                [0xF3, 0xA0, c @ 0x84..=0x87, d, ..] if c < 0x87 || d <= 0xAF => {
                    let cp = 0xE0000 | (u32::from(c & 0x3F) << 6) | u32::from(d & 0x3F);
                    (MARK, cp, 4)
                }
                [0xE2, 0x80, c @ (0x8C | 0x8D), ..] => (MARK | TONE, u32::from(c), 3),
                _ => (0, 0, 0),
            };
        }
        let (first, second, classes) = match self {
            Thai => (0xE0, 0x2E, &THAI),
            Lao => (0xE0, 0x2E, &LAO),
            Khmer => (0xE1, 0x27, &KHMER),
            Myanmar => (0xE1, 0x20, &MYANMAR),
            HanKana => unreachable!(),
        };
        match *bytes {
            [a, b, c, ..] if a == first && b >> 2 == second => {
                let low = b << 6 | c & 0x3F;
                (classes[usize::from(low)], u32::from(!low), 3)
            }
            // The zero width joiner and non-joiner.
            [0xE2, 0x80, 0x8C | 0x8D, ..] => (MARK | TONE, 1, 3),
            _ => (0, 0, 0),
        }
    }
}

/// The spelling units of one run, the letters of one script with the marks on
/// them: a word can start with each of them, and nowhere else.
#[derive(Clone, Copy)]
pub struct Units<'a> {
    script: Script,
    text: &'a [u8],
    /// Where the cluster after the last one read starts.
    next: usize,
    /// The last cluster read, with which the next unit starts: where it
    /// starts, its characters' numbers, and how many bits those take, modulo
    /// 64; at the run's end, 0 for both.
    place: usize,
    /// Byte offset of the last base letter read, and of the last mark on it
    /// (or the base letter itself if it has none).
    last_base: usize,
    last_mark: usize,
    key: u64,
    bits: u32,
    /// Whether a unit can start with that cluster, and whether the next letter
    /// belongs to its syllable.
    starts: bool,
    bound: bool,
    /// Cached classification of the character at `self.next`, avoiding a
    /// duplicate `script.class` decode between consecutive clusters.
    peek_class: u8,
    peek_len: u8,
    peek_num: u32,
}

impl<'a> Units<'a> {
    /// The units of the run that starts at `start` in the UTF-8 `text`, with a
    /// letter of `script`. O(length of the first cluster).
    pub fn new(text: &'a [u8], start: usize, script: Script) -> Units<'a> {
        let (class, num, len) = script.class(&text[start..]);
        let mut units = Units {
            script,
            text,
            next: start,
            place: start,
            last_base: start,
            last_mark: start,
            key: 0,
            bits: 0,
            starts: true,
            bound: false,
            peek_class: class,
            peek_len: len as u8,
            peek_num: num,
        };
        units.read();
        units
    }

    /// The script of this run. O(1).
    #[allow(dead_code)]
    pub fn script(&self) -> Script {
        self.script
    }

    /// Where the next unit starts, or the run ends. O(1).
    pub fn place(&self) -> usize {
        self.place
    }

    /// The byte offsets of the last base letter of the run and its last mark
    /// (equal when it has no trailing mark). O(1).
    #[allow(dead_code)]
    pub fn last_cluster(&self) -> (usize, usize) {
        (self.last_base, self.last_mark)
    }

    /// Where the run ends, once its last unit is read. O(1).
    pub fn end(&self) -> Option<usize> {
        (self.place == self.next).then_some(self.place)
    }

    /// Reads a cluster, consuming the cached lookahead at `self.next` and
    /// refilling it with the first non-mark character that follows. O(its length).
    fn read(&mut self) {
        self.place = self.next;
        let (class, number, len) = (self.peek_class, self.peek_num, usize::from(self.peek_len));
        if class & LETTER == 0 {
            (self.key, self.bits, self.starts) = (0, 0, true);
            return;
        }
        self.last_base = self.place;
        self.last_mark = self.place;
        self.next += len;
        (self.key, self.bits) = (u64::from(number), 8);
        self.starts = !self.bound && class & JOINS == 0;
        self.bound = class & BINDS != 0;
        let mut bare = true;
        loop {
            let (class, number, len) = self.script.class(&self.text[self.next..]);
            if class & MARK == 0 {
                self.peek_class = class;
                self.peek_num = number;
                self.peek_len = len as u8;
                return;
            }
            self.last_mark = self.next;
            self.next += len;
            self.key = self.key.rotate_left(8) ^ u64::from(number);
            self.bits = (self.bits + 8) & 63;
            self.starts &= class & KILLS == 0 && !(bare && class & KILLS_BARE != 0);
            self.bound |= class & BINDS != 0;
            bare &= class & TONE != 0;
        }
    }
}

impl Iterator for Units<'_> {
    /// Where a unit starts, and a key that units of up to 8 characters share
    /// only with their equals.
    type Item = (usize, u64);

    /// O(length of the unit and of the cluster after it).
    fn next(&mut self) -> Option<(usize, u64)> {
        if self.end().is_some() {
            return None;
        }
        let (place, mut key) = (self.place, self.key);
        loop {
            self.read();
            if self.starts {
                return Some((place, key));
            }
            key = key.rotate_left(self.bits) ^ self.key;
        }
    }
}

/// The rows of a table that the last units name.
#[derive(Clone, Copy)]
pub struct Rows {
    /// What parts the rows of one script from those of the others.
    script: u64,
    /// The keys of the last unit and of the one before it, mixed for the row
    /// of the next.
    before: [u64; 2],
}

impl Rows {
    /// Those of a run of `script`, before its first unit. O(1).
    pub fn new(script: Script) -> Rows {
        Rows {
            script: (script as u64 + 1) << 40,
            before: [0; 2],
        }
    }

    /// The rows that the last one, two, and three units name once a unit of
    /// `key` follows, 0 for none, as before a run and after it: in a table of
    /// 2^n rows, each the top n bits. O(1).
    pub fn next(&mut self, key: u64) -> [u32; 3] {
        let [second, third] = self.before;
        let one = (key ^ self.script).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let two = one.wrapping_add(second);
        let three = two.wrapping_add(third);
        self.before = [one.rotate_left(21), second.rotate_left(21)];
        [one, two, three].map(|row| (row >> 32) as u32)
    }
}

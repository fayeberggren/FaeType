//! Finding the few characters of a text that an operation acts on ([`Scan`]),
//! and making its result with the rest copied as bytes ([`Edit`]).

use std::borrow::Cow;

use crate::simd::pairs::{self, Pairs, STEP, WINDOW};

/// A set of characters past ASCII.
pub(super) struct Set {
    /// The first bytes of the characters.
    pub pairs: &'static Pairs,
    /// The block of each 64 code points, and for each block a word with a bit
    /// for each of the characters.
    pub index: &'static [u16],
    pub words: &'static [u64],
}

/// A character found: where it starts and ends, and the place of its code point
/// among those of the set's blocks.
pub(super) struct Found {
    pub start: usize,
    pub end: usize,
    pub place: usize,
}

/// A pass over a text from one character of a set to the next.
pub(super) struct Scan<'a> {
    set: Set,
    text: &'a str,
    /// The end of the bytes looked at, and which of the last [`STEP`] of
    /// them may start a character of the set.
    ahead: usize,
    found: u32,
}

impl<'a> Scan<'a> {
    pub(super) fn new(text: &'a str, set: Set) -> Scan<'a> {
        Scan {
            set,
            text,
            ahead: 0,
            found: 0,
        }
    }

    /// The next character of the set from the byte `from` on. O(bytes up to
    /// it).
    #[inline]
    pub(super) fn next(&mut self, from: usize) -> Option<Found> {
        let bytes = self.text.as_bytes();
        let (mut ahead, mut found) = (self.ahead, self.found);
        loop {
            while found != 0 {
                let start = ahead + found.trailing_zeros() as usize - STEP;
                found &= found - 1;
                if let Some(character) = self.look(start)
                    && start >= from
                {
                    (self.ahead, self.found) = (ahead, found);
                    return Some(character);
                }
            }
            let mut rest = bytes.get(ahead.max(from)..)?;
            while let Some(window) = rest.first_chunk() {
                found = pairs::find(window, self.set.pairs);
                if found != 0 {
                    break;
                }
                rest = &rest[STEP..];
            }
            if found == 0 {
                // The last bytes, fewer than a window.
                if rest.is_empty() {
                    return None;
                }
                let mut window = [0; WINDOW];
                window[..rest.len()].copy_from_slice(rest);
                found = pairs::find(&window, self.set.pairs);
            }
            ahead = bytes.len() - rest.len() + STEP;
        }
    }

    /// The character past ASCII that starts at `start`, if it is in the set.
    /// O(1).
    #[inline]
    fn look(&self, start: usize) -> Option<Found> {
        let bytes = self.text.as_bytes().get(start..)?;
        let word = match bytes.first_chunk() {
            Some(four) => u32::from_le_bytes(*four),
            None => {
                let rest = bytes.iter().rev();
                rest.fold(0, |word, &byte| word << 8 | u32::from(byte))
            }
        };
        // The low 6 bits of a character's code point are those of its last
        // byte, so the bytes before it name the block.
        let (second, third) = (word >> 8 & 63, word >> 16 & 63);
        let (block, bit, length) = match word & 0xF0 {
            0xE0 => ((word & 15) << 6 | second, third, 3),
            0xF0 => ((word & 7) << 12 | second << 6 | third, word >> 24 & 63, 4),
            _ => (word & 31, second, 2),
        };
        let block = usize::from(*self.set.index.get(block as usize)?);
        let holds = self.set.words.get(block)? >> bit & 1 != 0;
        holds.then_some(Found {
            start,
            end: start + length,
            place: block << 6 | bit as usize,
        })
    }
}

/// What an operation makes of a text.
pub(super) struct Edit<'a> {
    text: &'a str,
    /// The result for the text's first bytes, and how many those are. It is
    /// UTF-8, since whole characters are added and taken back.
    out: Vec<u8>,
    copied: usize,
}

impl<'a> Edit<'a> {
    pub(super) fn new(text: &'a str) -> Edit<'a> {
        Edit {
            text,
            out: Vec::new(),
            copied: 0,
        }
    }

    /// Brings the result up to the byte `to` of the text, where a character
    /// starts, with what stands there as it is, and returns its length.
    /// O(bytes).
    #[inline]
    pub(super) fn copy(&mut self, to: usize) -> usize {
        self.put(self.text, [self.copied, to]);
        self.pass(to);
        self.out.len()
    }

    /// Adds the characters of `pool` from the byte `start` to `end`, where
    /// characters start. O(bytes).
    #[inline]
    pub(super) fn put(&mut self, pool: &str, [start, end]: [usize; 2]) {
        debug_assert!(pool.get(start..end).is_some());
        let (from, length) = (pool.as_bytes(), end - start);
        self.room(length);
        // A few are cheapest as the first of a fixed number.
        if length <= 16
            && self.out.capacity() - self.out.len() >= 16
            && let Some(sixteen) = from.get(start..).and_then(|from| from.first_chunk::<16>())
        {
            let length = self.out.len() + length;
            self.out.extend_from_slice(sixteen);
            self.out.truncate(length);
        } else {
            self.out.extend_from_slice(&from[start..end]);
        }
    }

    /// Adds `c`. O(1).
    pub(super) fn push(&mut self, c: char) {
        let mut bytes = [0; 4];
        let bytes = c.encode_utf8(&mut bytes).as_bytes();
        self.room(bytes.len());
        self.out.extend_from_slice(bytes);
    }

    /// Adds `bytes`, which are whole characters in UTF-8. O(1).
    #[inline]
    pub(super) fn push_bytes<const N: usize>(&mut self, bytes: [u8; N]) {
        debug_assert!(std::str::from_utf8(&bytes).is_ok());
        self.room(N);
        self.out.extend_from_slice(&bytes);
    }

    /// Makes room for `more` bytes. O(1) but for the result's moves, whose bytes
    /// are O(the result) together.
    #[inline]
    fn room(&mut self, more: usize) {
        if self.out.capacity() - self.out.len() < more {
            self.grow(more);
        }
    }

    /// Makes room for `more` bytes and for the rest of the text at the rate the
    /// result has grown so far, but at least by a fixed share of the result.
    #[cold]
    fn grow(&mut self, more: usize) {
        let rest = self.text.len() - self.copied;
        let room = if self.copied == 0 {
            rest
        } else {
            let rate = self.out.len() as f64 / self.copied as f64;
            (rest as f64 * rate * 1.0625) as usize
        };
        self.out
            .reserve_exact(room.max(more).max(self.out.len() / 64));
    }

    /// Says that the result stands for the text up to the byte `to`, where a
    /// character starts. O(1).
    #[inline]
    pub(super) fn pass(&mut self, to: usize) {
        debug_assert!(self.text.is_char_boundary(to));
        self.copied = to;
    }

    /// Takes back the result for the text from the byte `start` on, where a
    /// character starts, which is what it has from `written` on. O(1).
    pub(super) fn back(&mut self, start: usize, written: usize) {
        if start < self.copied {
            self.out.truncate(written);
            self.pass(start);
        }
    }

    /// Whether the result is another than the text so far.
    pub(super) fn changed(&self) -> bool {
        self.copied != 0
    }

    /// The result for the whole text, whose rest stays as it is; the text itself
    /// when nothing changed. O(bytes).
    pub(super) fn finish(mut self) -> Cow<'a, str> {
        if !self.changed() {
            return Cow::Borrowed(self.text);
        }
        self.copy(self.text.len());
        debug_assert!(std::str::from_utf8(&self.out).is_ok());
        // SAFETY: whole characters were added and taken back.
        Cow::Owned(unsafe { String::from_utf8_unchecked(self.out) })
    }
}

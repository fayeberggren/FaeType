//! Finding the few characters of a text that an operation acts on ([`Scan`]),
//! and making its result with the rest copied as bytes ([`Edit`]).

use std::borrow::Cow;

use crate::simd::pairs::{self, Pairs, STEP, WINDOW};

/// The places of a text where characters of [`Pairs`] may start.
pub(super) struct Places<'a> {
    text: &'a [u8],
    pairs: &'static Pairs,
    /// Which of the last [`STEP`] bytes looked at are such places, from the lowest bit
    /// on, and where the first of those bytes is: [`STEP`] before the text at first.
    found: u32,
    from: isize,
}

impl<'a> Places<'a> {
    pub(super) fn new(text: &'a str, pairs: &'static Pairs) -> Places<'a> {
        Places {
            text: text.as_bytes(),
            pairs,
            found: 0,
            from: -(STEP as isize),
        }
    }

    /// Whether there are no more. O(bytes up to the next).
    #[inline]
    pub(super) fn is_empty(&mut self) -> bool {
        if self.found == 0 {
            let next = look(self.text, (self.from + STEP as isize) as usize, self.pairs);
            (self.from, self.found) = next.unwrap_or((self.text.len() as isize, 0));
        }
        self.found == 0
    }
}

impl Iterator for Places<'_> {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        let place = self.from as usize + self.found.trailing_zeros() as usize;
        self.found &= self.found - 1;
        Some(place)
    }
}

/// The next `from` and `found` of [`Places`] behind the byte `from` of the UTF-8 `text`,
/// unless there are no more. O(bytes up to there).
#[inline]
fn look(text: &[u8], from: usize, pairs: &Pairs) -> Option<(isize, u32)> {
    let mut rest = text.get(from..)?;
    let mut found = 0;
    while let Some(window) = rest.first_chunk() {
        found = pairs::find(window, pairs);
        if found != 0 {
            break;
        }
        rest = &rest[STEP..];
    }
    if found == 0 && !rest.is_ascii() {
        // The last bytes, fewer than a window.
        let mut window = [0; WINDOW];
        window[..rest.len()].copy_from_slice(rest);
        found = pairs::find(&window, pairs);
    }
    (found != 0).then(|| ((text.len() - rest.len()) as isize, found))
}

/// The characters past ASCII that an operation may change, and a trie of a value for
/// every character.
#[derive(Clone, Copy)]
pub(super) struct Set {
    /// The block of each 64 code points, for each block a word with a bit for each of
    /// those characters, and the values of its code points.
    pub index: &'static [u16],
    pub words: &'static [u64],
    pub values: &'static [u16],
}

/// A character found: its code point, where it starts and ends, and its value.
pub(super) struct Found {
    pub c: u32,
    pub start: usize,
    pub end: usize,
    pub value: u16,
}

/// A pass over a text from one character of a set to the next.
pub(super) struct Scan<'a> {
    set: Set,
    places: Places<'a>,
}

impl Set {
    /// The value of `c`. O(1).
    pub(super) fn value(&self, c: char) -> u16 {
        let c = c as usize;
        let block = self.index.get(c >> 6);
        block.map_or(0, |&block| self.values[usize::from(block) << 6 | c & 63])
    }

    /// The character past ASCII that starts at `start`, if it is in the set. O(1).
    #[inline]
    fn find(&self, text: &[u8], start: usize) -> Option<Found> {
        let bytes = text.get(start..)?;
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
        let c = block << 6 | bit;
        let block = usize::from(*self.index.get(block as usize)?);
        let holds = self.words.get(block)? >> bit & 1 != 0;
        holds.then(|| Found {
            c,
            start,
            end: start + length,
            value: self.values[block << 6 | bit as usize],
        })
    }
}

impl<'a> Scan<'a> {
    /// One over the `places` where characters of `set` may start.
    pub(super) fn new(places: Places<'a>, set: Set) -> Scan<'a> {
        Scan { set, places }
    }

    /// Leaves out the characters before the byte `to`. O(1).
    #[inline]
    pub(super) fn pass(&mut self, to: usize) {
        let places = &mut self.places;
        let before = (to as isize - places.from).clamp(0, STEP as isize);
        places.found &= u32::MAX << before;
        places.from = places.from.max(to as isize - STEP as isize);
    }

    /// The next character of the set. O(bytes up to it).
    #[inline(always)]
    pub(super) fn next(&mut self) -> Option<Found> {
        loop {
            let at = self.places.next()?;
            if let Some(found) = self.set.find(self.places.text, at) {
                return Some(found);
            }
        }
    }

    /// [`Scan::next`] from the byte `from` on, for a set whose characters often follow
    /// one another.
    #[inline]
    pub(super) fn follow(&mut self, from: usize) -> Option<Found> {
        let text = self.places.text;
        if text.get(from).is_some_and(|&first| first >= 0xC0)
            && let Some(found) = self.set.find(text, from)
        {
            return Some(found);
        }
        self.pass(from);
        self.next()
    }
}

/// Whether `byte` is one of the 26 letters of ASCII from `letters` on. O(1).
pub(super) fn is_letter(byte: u8, letters: u8) -> bool {
    byte.wrapping_sub(letters) < 26
}

/// What an operation makes of a text.
pub(super) struct Edit<'a> {
    text: &'a str,
    /// The result for the text's first bytes, and how many those are: what they
    /// become is added after [`Edit::pass`]. It is UTF-8, since whole characters
    /// are added and taken back.
    out: Vec<u8>,
    copied: usize,
    /// How many bytes more than the text's rest the result first makes room for.
    spare: usize,
}

impl<'a> Edit<'a> {
    /// The result is likely at most `spare` bytes longer than `text`.
    pub(super) fn new(text: &'a str, spare: usize) -> Edit<'a> {
        Edit {
            text,
            out: Vec::new(),
            copied: 0,
            spare,
        }
    }

    /// Brings the result up to the byte `to` of the text, where a character
    /// starts, with what stands there as it is, and returns its length.
    /// O(bytes).
    #[inline]
    pub(super) fn copy(&mut self, to: usize) -> usize {
        let from = self.copied;
        if from != to {
            self.pass(to);
            self.put(self.text, [from, to]);
        }
        self.out.len()
    }

    /// [`Edit::copy`], with the other case for each of the 26 letters of ASCII from
    /// `letters` on. O(bytes).
    #[inline]
    pub(super) fn copy_cased(&mut self, to: usize, letters: u8) {
        let from = self.copied;
        if from != to {
            self.pass(to);
            self.put_mapped(self.text, [from, to], |byte| {
                byte ^ u8::from(is_letter(byte, letters)) << 5
            });
        }
    }

    /// Adds the characters of `pool` from the byte `start` to `end`, where
    /// characters start. O(bytes).
    #[inline]
    pub(super) fn put(&mut self, pool: &str, range: [usize; 2]) {
        self.put_mapped(pool, range, |byte| byte);
    }

    /// [`Edit::put`], each byte as `map` has it, which changes ASCII to ASCII and
    /// nothing else. O(bytes).
    #[inline]
    fn put_mapped(&mut self, pool: &str, [start, end]: [usize; 2], map: impl Fn(u8) -> u8) {
        debug_assert!(pool.get(start..end).is_some());
        let (from, length) = (pool.as_bytes(), end - start);
        self.room(length);
        let before = self.out.len();
        // A few are cheapest as the first of a fixed number.
        if length <= 16
            && self.out.capacity() - before >= 16
            && let Some(sixteen) = from.get(start..).and_then(|from| from.first_chunk::<16>())
        {
            self.out.extend_from_slice(&sixteen.map(map));
            self.out.truncate(before + length);
        } else {
            self.out
                .extend(from[start..end].iter().map(|&byte| map(byte)));
        }
    }

    /// Adds `chars`, any number for the bytes passed at once. O(characters).
    pub(super) fn extend(&mut self, chars: impl Iterator<Item = char> + Clone) {
        self.room(chars.clone().map(char::len_utf8).sum());
        chars.for_each(|c| self.push(c));
    }

    /// Adds `c`. O(1).
    #[inline]
    pub(super) fn push(&mut self, c: char) {
        let last = |bits: u32| 0x80 | (c as u32 >> bits & 63) as u8;
        match c as u32 {
            at @ 0x80..0x800 => self.push_bytes([0xC0 | (at >> 6) as u8, last(0)]),
            at @ 0x800..0x1_0000 => self.push_bytes([0xE0 | (at >> 12) as u8, last(6), last(0)]),
            _ => {
                let mut bytes = [0; 4];
                let bytes = c.encode_utf8(&mut bytes).as_bytes();
                self.room(bytes.len());
                self.out.extend_from_slice(bytes);
            }
        }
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

    /// Makes room for `more` bytes, up to which the text has been passed, and for
    /// the rest of the text at the rate the result has grown so far, but at least by
    /// a fixed share of the result, unless that is more than the rest can need: no
    /// character becomes more than 11 times as long, as U+FDFA does in NFKC.
    #[cold]
    fn grow(&mut self, more: usize) {
        let rest = self.text.len() - self.copied;
        let room = if self.out.is_empty() {
            rest + self.spare
        } else {
            let rate = (self.out.len() + more) as f64 / self.copied as f64;
            (rest as f64 * rate * 1.0625) as usize
        };
        let share = (self.out.len() / 64).min(12 * rest);
        self.out.reserve_exact(more + room.max(share));
    }

    /// Says that the result stands for the text up to the byte `to`, where a
    /// character starts, once what is added next is there. O(1).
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Also what lies further behind than 32 bits count.
    #[test]
    fn a_scan_leaves_out_what_it_has_passed() {
        static PAIRS: Pairs = {
            let mut pairs = [0xFF; size_of::<Pairs>()];
            let mut third = 64;
            while third < 80 {
                pairs[third] = 0;
                third += 1;
            }
            pairs
        };
        let set = Set {
            index: &[0; 32],
            words: &[u64::MAX],
            values: &[0; 64],
        };
        let text = "é".repeat(20);
        let far = [2, 6, 40].map(|by| (1u64 << 32 | by) as usize);
        for to in (0..=48).step_by(2).chain(far) {
            for before in 0..20 {
                let mut scan = Scan::new(Places::new(&text, &PAIRS), set);
                for _ in 0..before {
                    scan.next();
                }
                scan.pass(to);
                assert!(to < text.len() || scan.places.is_empty(), "{to} bytes");
                let found = std::iter::from_fn(|| scan.next()).map(|found| found.start);
                let behind = (to.max(2 * before)..text.len()).step_by(2);
                assert!(found.eq(behind), "{before} characters, then {to} bytes");
            }
        }
    }
}

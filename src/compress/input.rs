//! Reading a compressed stream's bits, least significant first.

use super::Error;

pub(super) const ENDS_EARLY: Error = Error::Corrupt("the stream ends early");

/// The bits left of a stream given whole, in pieces that follow each other,
/// as the chunks of a PNG hold its image data.
#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    piece: &'a [u8],
    rest: &'a [&'a [u8]],
    /// How many bits of `piece` are read, or of it and those after it when it
    /// has fewer: past the stream's end where that comes early.
    at: usize,
}

impl<'a> Input<'a> {
    pub(super) fn new(pieces: &'a [&'a [u8]]) -> Self {
        Input {
            piece: &[],
            rest: pieces,
            at: 0,
        }
    }

    /// The next bits, 57 at least, zeros after the last, unless more were read
    /// already than there are. O(1), and O(p) for p pieces that end among them.
    #[inline(always)]
    pub(super) fn peek(&mut self) -> Result<u64, Error> {
        let byte = self.at / 8;
        let word = match self.piece.get(byte..byte + 8) {
            Some(word) => u64::from_le_bytes(word.try_into().unwrap()),
            None => self.gather()?,
        };
        Ok(word >> (self.at % 8))
    }

    /// Moves on to the piece the next bit is in, or to the last. O(p) for p
    /// pieces passed.
    fn move_on(&mut self) {
        while let Some(at) = self.at.checked_sub(8 * self.piece.len()) {
            let Some((next, rest)) = self.rest.split_first() else {
                break;
            };
            (self.piece, self.rest, self.at) = (next, rest, at);
        }
    }

    /// The 8 bytes from the next bit's on, where `piece` has fewer. O(p) for p
    /// pieces that end among them.
    #[cold]
    #[inline(never)]
    fn gather(&mut self) -> Result<u64, Error> {
        if self.overrun() {
            return Err(ENDS_EARLY);
        }
        let mut word = [0; 8];
        let own = self.piece.get(self.at / 8..).unwrap_or_default();
        let bytes = [own].into_iter().chain(self.rest.iter().copied());
        for (to, from) in word.iter_mut().zip(bytes.flatten()) {
            *to = *from;
        }
        Ok(u64::from_le_bytes(word))
    }

    /// Passes over the next `n` bits. O(1).
    #[inline(always)]
    pub(super) fn skip(&mut self, n: usize) {
        self.at += n;
    }

    /// Reads the next `n` bits, at most 32. O(as for [`Input::peek`]).
    #[inline]
    pub(super) fn take(&mut self, n: usize) -> Result<usize, Error> {
        let bits = self.peek()? & ((1 << n) - 1);
        self.skip(n);
        Ok(bits as usize)
    }

    /// Reads the bits left of a byte begun. O(as for [`Input::peek`]).
    pub(super) fn align(&mut self) -> Result<usize, Error> {
        self.take(self.at.wrapping_neg() % 8)
    }

    /// Whether more bits are read than the stream has. O(p) for p pieces
    /// passed.
    #[inline]
    pub(super) fn overrun(&mut self) -> bool {
        self.move_on();
        self.at > 8 * self.piece.len()
    }

    /// Reads whole bytes into all of `out`, with zeros past the last. O(b + p)
    /// for b bytes from p pieces.
    pub(super) fn copy(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            self.move_on();
            let bytes = self.piece.get(self.at / 8..).unwrap_or_default();
            if bytes.is_empty() {
                out.fill(0);
                self.skip(8 * out.len());
                return;
            }
            let n = bytes.len().min(out.len());
            let (now, later) = out.split_at_mut(n);
            now.copy_from_slice(&bytes[..n]);
            self.skip(8 * n);
            out = later;
        }
    }

    /// The piece the next bit is in, and that bit's place in it, when it has
    /// 8 bytes from there on. O(1).
    #[inline(always)]
    pub(super) fn piece(&self) -> Option<(&'a [u8], usize)> {
        (self.at / 8 + 8 <= self.piece.len()).then_some((self.piece, self.at))
    }
}

//! Reading a Brotli stream's bits, least significant first.

use super::super::Error;
use super::super::input::ENDS_EARLY;

/// The bit above the last of [`Reader::bits`].
const END: u64 = 1 << 63;

/// The bytes of a word but one: how many of the stream follow the last byte
/// that a word is loaded from.
const AFTER: usize = size_of::<u64>() - 1;

/// A stream, and its last bytes with zeros after them, up to 15 from `start`
/// on: enough that whole words are loaded from one or the other.
pub(super) struct Stream<'a> {
    bytes: &'a [u8],
    tail: [u8; 32],
    start: usize,
}

impl<'a> Stream<'a> {
    /// O(1).
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        let start = bytes.len().saturating_sub(2 * AFTER + 1);
        let mut tail = [0; 32];
        tail[..bytes.len() - start].copy_from_slice(&bytes[start..]);
        Stream { bytes, tail, start }
    }
}

/// The bits left of a stream. A read shifts them out of `bits`, and
/// [`fill`](Reader::fill) loads more where that has too few.
#[derive(Clone, Copy)]
pub(super) struct Reader<'a> {
    stream: &'a Stream<'a>,
    /// What words are loaded from, the stream's bytes and then its tail, how
    /// many of its bytes have [`AFTER`] more after them, and how many bytes of
    /// the stream come before it.
    bytes: &'a [u8],
    words: usize,
    before: usize,
    in_tail: bool,
    /// The byte of `bytes` that `bits` were loaded from.
    at: usize,
    /// The next bits of the stream, then [`END`]: the zeros above it are as
    /// many as the bits read since that byte.
    pub(super) bits: u64,
}

impl<'a> Reader<'a> {
    /// O(1).
    pub(super) fn new(stream: &'a Stream<'a>) -> Result<Self, Error> {
        let mut reader = Reader {
            stream,
            bytes: stream.bytes,
            words: stream.bytes.len().saturating_sub(AFTER),
            before: 0,
            in_tail: false,
            at: 0,
            bits: END,
        };
        reader.fill()?;
        Ok(reader)
    }

    /// Goes to where `other` is, between the same two switches to the stream's
    /// tail. O(1).
    #[inline(always)]
    pub(super) fn go_to(&mut self, other: &Self) {
        (self.at, self.bits) = (other.at, other.bits);
    }

    /// How many bits are read. O(1).
    pub(super) fn place(&self) -> usize {
        8 * (self.before + self.at) + self.bits.leading_zeros() as usize
    }

    /// Makes at least the next `n` ≤ 56 bits there, zeros after the last,
    /// unless well more were read already than there are. O(1).
    #[inline(always)]
    pub(super) fn need(&mut self, n: usize) -> Result<(), Error> {
        if self.bits >> n == 0 {
            self.fill()
        } else {
            Ok(())
        }
    }

    /// [`Reader::need`] for 56 bits. O(1).
    pub(super) fn fill(&mut self) -> Result<(), Error> {
        if self.word() {
            return Ok(());
        }
        if self.in_tail {
            return Err(ENDS_EARLY);
        }
        let Stream { tail, start, .. } = self.stream;
        self.bytes = tail;
        self.words = tail.len() - AFTER;
        self.before = *start;
        self.in_tail = true;
        self.at -= start;
        self.word();
        Ok(())
    }

    /// Makes at least the next `n` ≤ 56 bits there, unless the last word is
    /// loaded. O(1).
    #[inline(always)]
    pub(super) fn load(&mut self, n: usize) -> bool {
        self.bits >> n != 0 || self.word()
    }

    /// [`Reader::load`] for 56 bits. O(1).
    #[inline(always)]
    fn word(&mut self) -> bool {
        let read = self.bits.leading_zeros() as usize;
        let at = self.at + read / 8;
        if at >= self.words {
            return false;
        }
        // SAFETY: `AFTER` of the bytes at least follow that at `at`.
        let word = unsafe { self.bytes.as_ptr().add(at).cast::<u64>().read_unaligned() };
        self.at = at;
        self.bits = (u64::from_le(word) | END) >> (read % 8);
        true
    }

    /// Reads the next `n` bits, of those there. O(1).
    #[inline(always)]
    pub(super) fn low(&mut self, n: usize) -> usize {
        let bits = self.bits;
        self.bits >>= n;
        (bits ^ self.bits << n) as usize
    }

    /// Reads the next `n` bits, at most 32. O(1).
    pub(super) fn take(&mut self, n: usize) -> Result<usize, Error> {
        self.need(n)?;
        Ok(self.low(n))
    }

    /// Reads up to the next byte, an error for `reason` when a bit is set.
    /// O(1).
    pub(super) fn align(&mut self, reason: &'static str) -> Result<(), Error> {
        match self.take(self.place().wrapping_neg() % 8)? {
            0 => Ok(()),
            _ => Err(Error::Corrupt(reason)),
        }
    }

    /// Reads the next `n` bytes, from a byte's start. O(1).
    pub(super) fn bytes(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let start = self.place() / 8;
        let left = self.stream.bytes.get(start..).ok_or(ENDS_EARLY)?;
        let bytes = left.get(..n).ok_or(ENDS_EARLY)?;
        (self.at, self.bits) = (start + n - self.before, END);
        self.fill()?;
        Ok(bytes)
    }

    /// An error when more bits are read than the stream has. O(1).
    pub(super) fn check(&self) -> Result<(), Error> {
        if self.place() > 8 * self.stream.bytes.len() {
            return Err(ENDS_EARLY);
        }
        Ok(())
    }
}

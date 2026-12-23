//! The least-significant-bit-first reader and writer DEFLATE and Brotli
//! share.
//!
//! A decoder keeps up to 63 bits of input in [`Bits`] between calls and
//! reads through a [`Reader`] over each call's input. A read that needs
//! more bits than the buffer holds pulls input: eight bytes at once without
//! branches while eight remain, byte by byte near the end. The fast refill
//! loads a partial byte above the count, which is the next byte's own bits,
//! so a later pull ORs identical bits; [`Reader::finish`] masks them off.

/// Bits saved between calls: the buffer, its first bit in bit 0, and how
/// many of its bits are input, at most 63.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Bits {
    buffer: u64,
    count: u32,
}

/// The most bits one read may ask for, so a pull never fills the buffer: a
/// byte is pulled only while fewer bits are held, and leaves at most 63.
pub(super) const MAX_READ: u32 = 56;

pub(super) struct Reader<'a> {
    buffer: u64,
    count: u32,
    input: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn new(bits: Bits, input: &'a [u8]) -> Self {
        Reader {
            buffer: bits.buffer,
            count: bits.count,
            input,
            pos: 0,
        }
    }

    /// Ends the call: returns the whole bytes the buffer holds that this
    /// call read and no read used when `give_back` is set, and the input
    /// consumed with the bits to keep. A decoder gives bytes back when it
    /// stops with input left, never when it waits for more, since then
    /// every buffered bit belongs to the read it waits on.
    pub(super) fn finish(mut self, give_back: bool) -> (usize, Bits) {
        if give_back {
            let bytes = ((self.count / 8) as usize).min(self.pos);
            self.pos -= bytes;
            self.count -= 8 * bytes as u32;
        }
        let bits = Bits {
            buffer: self.buffer & ((1 << self.count) - 1),
            count: self.count,
        };
        (self.pos, bits)
    }

    /// Makes at least `n` ≤ [`MAX_READ`] bits available; false when the
    /// input ends first, with every remaining byte pulled.
    #[inline]
    pub(super) fn fill(&mut self, n: u32) -> bool {
        debug_assert!(n <= MAX_READ);
        if self.count >= n {
            return true;
        }
        if let Some(word) = self.input.get(self.pos..self.pos + 8) {
            let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
            self.buffer |= word << self.count;
            self.pos += ((63 - self.count) / 8) as usize;
            self.count |= 56;
            return true;
        }
        while self.count < n {
            let Some(&byte) = self.input.get(self.pos) else {
                return false;
            };
            self.buffer |= u64::from(byte) << self.count;
            self.count += 8;
            self.pos += 1;
        }
        true
    }

    /// The buffered bits from `at` on, past the count unspecified.
    #[inline]
    pub(super) fn peek(&self, at: u32) -> u64 {
        self.buffer >> at
    }

    /// How many bits are buffered.
    #[inline]
    pub(super) fn count(&self) -> u32 {
        self.count
    }

    /// The `n` ≤ 32 bits at offset `at`, filling as needed, or `None` when
    /// the input ends first; nothing is consumed.
    #[inline]
    pub(super) fn bits_at(&mut self, at: u32, n: u32) -> Option<u32> {
        if !self.fill(at + n) {
            return None;
        }
        Some((self.buffer >> at) as u32 & mask(n))
    }

    /// Drops `n` buffered bits.
    #[inline]
    pub(super) fn consume(&mut self, n: u32) {
        debug_assert!(n <= self.count);
        self.buffer >>= n;
        self.count -= n;
    }

    /// Reads and consumes `n` ≤ 32 bits.
    #[inline]
    pub(super) fn take(&mut self, n: u32) -> Option<u32> {
        let value = self.bits_at(0, n)?;
        self.consume(n);
        Some(value)
    }

    /// Drops the bits up to the next byte boundary and returns them, which
    /// formats require to be zero.
    pub(super) fn align(&mut self) -> u32 {
        let n = self.count % 8;
        let bits = self.buffer as u32 & mask(n);
        self.consume(n);
        bits
    }

    /// Copies whole bytes into `out` after [`Reader::align`]: first those
    /// the buffer holds, then input directly. Returns how many it copied.
    /// O(out.len()).
    pub(super) fn copy_bytes(&mut self, out: &mut [u8]) -> usize {
        debug_assert!(self.count.is_multiple_of(8));
        let mut copied = 0;
        while self.count > 0 && copied < out.len() {
            out[copied] = self.buffer as u8;
            self.consume(8);
            copied += 1;
        }
        if self.count > 0 {
            return copied;
        }
        // Reading past the buffer leaves its partial byte stale.
        self.buffer = 0;
        let n = (out.len() - copied).min(self.input.len() - self.pos);
        out[copied..copied + n].copy_from_slice(&self.input[self.pos..self.pos + n]);
        self.pos += n;
        copied + n
    }

    /// Skips up to `n` whole bytes after [`Reader::align`], returning how
    /// many it skipped. O(1).
    pub(super) fn skip_bytes(&mut self, n: usize) -> usize {
        debug_assert!(self.count.is_multiple_of(8));
        let buffered = ((self.count / 8) as usize).min(n);
        self.consume(8 * buffered as u32);
        if self.count > 0 {
            return buffered;
        }
        // Reading past the buffer leaves its partial byte stale.
        self.buffer = 0;
        let direct = (n - buffered).min(self.input.len() - self.pos);
        self.pos += direct;
        buffered + direct
    }
}

/// Writes bits, least significant first, into bytes.
#[derive(Debug, Default)]
pub(super) struct Writer {
    bytes: Vec<u8>,
    /// The bits of the last bytes not yet written, fewer than 32.
    buffer: u64,
    count: u32,
}

impl Writer {
    /// Appends the low `n` ≤ 32 bits of `value`, whose others are 0. O(1).
    #[inline]
    pub(super) fn bits(&mut self, value: u32, n: u32) {
        debug_assert!(value <= mask(n));
        self.buffer |= u64::from(value) << self.count;
        self.count += n;
        if self.count >= 32 {
            self.bytes.extend((self.buffer as u32).to_le_bytes());
            self.buffer >>= 32;
            self.count -= 32;
        }
    }

    /// Fills the last byte with zero bits and returns the bytes, to which
    /// whole ones may be added. O(1).
    pub(super) fn align(&mut self) -> &mut Vec<u8> {
        let rest = self.count.div_ceil(8) as usize;
        self.bytes.extend(&self.buffer.to_le_bytes()[..rest]);
        (self.buffer, self.count) = (0, 0);
        &mut self.bytes
    }
}

/// The low `n` ≤ 32 bits set.
#[inline]
pub(super) fn mask(n: u32) -> u32 {
    if n >= 32 { u32::MAX } else { (1 << n) - 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_least_significant_bits_first() {
        let input = [0b1010_1100, 0b0000_0001, 0xff];
        let mut reader = Reader::new(Bits::default(), &input);
        assert_eq!(reader.take(2), Some(0b00));
        assert_eq!(reader.take(3), Some(0b011));
        assert_eq!(reader.take(4), Some(0b1101));
        assert_eq!(reader.take(8), Some(0b1000_0000));
        assert_eq!(reader.take(7), Some(0b111_1111));
        assert_eq!(reader.take(1), None);
    }

    #[test]
    fn refills_eight_bytes_at_once_and_keeps_partial_bytes_consistent() {
        let input: Vec<u8> = (0..32).collect();
        let mut reader = Reader::new(Bits::default(), &input);
        assert!(reader.fill(1));
        // The fast refill takes seven whole bytes and part of the eighth.
        assert_eq!((reader.count(), reader.pos), (56, 7));
        reader.consume(5);
        assert!(reader.fill(56));
        assert_eq!((reader.count(), reader.pos), (59, 8));
        // Every byte read after that matches the input.
        reader.consume(3);
        for byte in 1..24u32 {
            assert_eq!(reader.take(8), Some(byte), "byte {byte}");
        }
    }

    #[test]
    fn pulls_byte_by_byte_near_the_end() {
        let input = [1, 2, 3];
        let mut reader = Reader::new(Bits::default(), &input);
        assert!(reader.fill(9));
        assert_eq!((reader.count(), reader.pos), (16, 2));
        assert!(!reader.fill(25));
        assert_eq!((reader.count(), reader.pos), (24, 3));
        assert_eq!(reader.bits_at(8, 16), Some(0x0302));
    }

    #[test]
    fn gives_back_unused_whole_bytes_and_masks_the_rest() {
        let input: Vec<u8> = (1..=16).collect();
        let mut reader = Reader::new(Bits::default(), &input);
        assert_eq!(reader.take(12), Some(0x201));
        let (consumed, bits) = reader.finish(true);
        // Byte 2 is half read; the bytes after it go back to the caller.
        assert_eq!((consumed, bits.count, bits.buffer), (2, 4, 0));
        let rest = &input[consumed..];
        let mut reader = Reader::new(bits, rest);
        assert_eq!(reader.take(4), Some(0));
        assert_eq!(reader.take(8), Some(3));
        let (consumed, bits) = reader.finish(false);
        // Waiting for input keeps every buffered byte.
        assert_eq!((consumed, bits.count), (7, 48));
        assert_eq!(bits.buffer, 0x0908_0706_0504);
    }

    #[test]
    fn copies_and_skips_whole_bytes_from_the_buffer_then_the_input() {
        let input: Vec<u8> = (10..30).collect();
        let mut reader = Reader::new(Bits::default(), &input);
        assert_eq!(reader.take(3), Some(10 & 7));
        assert_eq!(reader.align(), 10 >> 3);
        let mut out = [0; 4];
        assert_eq!(reader.copy_bytes(&mut out), 4);
        assert_eq!(out, [11, 12, 13, 14]);
        assert_eq!(reader.skip_bytes(10), 10);
        let mut out = [0; 4];
        assert_eq!(reader.copy_bytes(&mut out), 4);
        assert_eq!(out, [25, 26, 27, 28]);
        // Bits read after bytes taken directly start at the next byte.
        assert_eq!(reader.take(8), Some(29));
        assert_eq!(reader.take(1), None);
    }
}

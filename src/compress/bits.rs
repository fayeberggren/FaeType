//! Writing a compressed stream's bits, least significant first.

/// Writes bits, least significant first, into an existing byte buffer.
pub(super) struct BitWriter<'a> {
    pub(super) bytes: &'a mut Vec<u8>,
    /// The bits of the last bytes not yet written, fewer than 32.
    pub(super) buffer: u64,
    pub(super) count: u32,
}

impl<'a> BitWriter<'a> {
    /// Starts writing at the end of `bytes`. O(1).
    #[inline]
    pub(super) fn new(bytes: &'a mut Vec<u8>) -> Self {
        BitWriter {
            bytes,
            buffer: 0,
            count: 0,
        }
    }

    /// Appends the low `n` ≤ 32 bits of `value`, whose others are 0. O(1).
    #[inline(always)]
    pub(super) fn bits(&mut self, value: u32, n: u32) {
        debug_assert!(u64::from(value) >> n == 0);
        self.buffer |= u64::from(value) << self.count;
        self.count += n;
        if self.count >= 32 {
            self.bytes
                .extend_from_slice(&(self.buffer as u32).to_le_bytes());
            self.buffer >>= 32;
            self.count -= 32;
        }
    }

    /// Fills the last byte with zero bits and flushes all buffered bytes.
    /// O(1).
    #[inline]
    pub(super) fn align(&mut self) {
        let rest = self.count.div_ceil(8) as usize;
        self.bytes
            .extend_from_slice(&self.buffer.to_le_bytes()[..rest]);
        (self.buffer, self.count) = (0, 0);
    }

    /// Number of zero padding bits needed to reach the next byte boundary.
    /// O(1).
    #[inline]
    pub(super) fn pad_bits(&self) -> u32 {
        (8 - (self.count & 7)) & 7
    }

    /// Appends whole bytes directly after [`align`](Self::align). O(n).
    #[inline]
    pub(super) fn write_bytes(&mut self, data: &[u8]) {
        debug_assert_eq!(self.count, 0);
        self.bytes.extend_from_slice(data);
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
        debug_assert!(u64::from(value) >> n == 0);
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

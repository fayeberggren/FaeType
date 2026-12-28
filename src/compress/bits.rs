//! Writing a compressed stream's bits, least significant first.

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

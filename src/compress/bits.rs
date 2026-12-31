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

    /// Appends whole bytes directly after [`align`](Self::align). O(n) for n
    /// bytes in `data`.
    #[inline]
    pub(super) fn write_bytes(&mut self, data: &[u8]) {
        debug_assert_eq!(self.count, 0);
        self.bytes.extend_from_slice(data);
    }

    /// Borrows this writer for branchless 64-bit emission with spare-capacity
    /// guards, reserving at least `reserve` bytes up front. O(reserve).
    #[inline]
    pub(super) fn fast(&mut self, reserve: usize) -> FastBitWriter<'_> {
        const MARGIN: usize = 64;
        self.bytes.reserve(reserve + MARGIN);
        let base = self.bytes.as_mut_ptr();
        let len = self.bytes.len();
        let cap = self.bytes.capacity();
        let buf = self.buffer;
        let bits = self.count;
        // SAFETY: `reserve(reserve + MARGIN)` ensures `cap >= len + MARGIN`.
        let (dst, guard) = unsafe { (base.add(len), base.add(cap - MARGIN)) };
        FastBitWriter {
            bytes: self.bytes,
            out_buf: &mut self.buffer,
            out_count: &mut self.count,
            buf,
            bits,
            dst,
            guard,
        }
    }
}

/// Branchless 64-bit bit writer operating directly inside a `Vec<u8>`'s spare
/// capacity, with a 64-byte guard margin so hot-path flushes never risk
/// out-of-bounds writes even on incompressible or high-switch inputs.
pub(super) struct FastBitWriter<'b> {
    bytes: &'b mut Vec<u8>,
    out_buf: &'b mut u64,
    out_count: &'b mut u32,
    pub(super) buf: u64,
    pub(super) bits: u32,
    dst: *mut u8,
    guard: *mut u8,
}

impl FastBitWriter<'_> {
    /// Ensures at least 64 bytes of spare capacity remain at `self.dst`.
    /// O(1) on the fast path.
    #[inline(always)]
    pub(super) fn ensure(&mut self) {
        if self.dst >= self.guard {
            self.grow(4096);
        }
    }

    /// Commits written bytes and grows spare capacity by at least `extra + 64`.
    #[cold]
    fn grow(&mut self, extra: usize) {
        const MARGIN: usize = 64;
        // SAFETY: `self.dst` stayed within `[as_ptr, as_ptr + capacity)`.
        let written = unsafe { self.dst.offset_from(self.bytes.as_ptr()) as usize };
        // SAFETY: all bytes up to `written` were initialized by flushes.
        unsafe { self.bytes.set_len(written) };
        self.bytes.reserve(extra + MARGIN);
        let base = self.bytes.as_mut_ptr();
        let cap = self.bytes.capacity();
        // SAFETY: `reserve(extra + MARGIN)` ensures `cap >= written + MARGIN`.
        unsafe {
            self.dst = base.add(written);
            self.guard = base.add(cap - MARGIN);
        }
    }

    /// Writes `self.buf` as 8 little-endian bytes and keeps only `bits & 7`
    /// leftover bits in the register. Requires `self.dst < self.guard` (or at
    /// least 8 bytes spare at `self.dst`). O(1).
    #[inline(always)]
    pub(super) fn flush(&mut self) {
        // SAFETY: `MARGIN` is 64, so `guard.add(56)` is `capacity - 8`, inside the allocation.
        debug_assert!(self.dst <= unsafe { self.guard.add(56) });
        // SAFETY: caller maintains `self.dst < self.guard` (64-byte margin).
        unsafe { self.dst.cast::<u64>().write_unaligned(self.buf.to_le()) };
        let nbytes = (self.bits >> 3) as usize;
        // SAFETY: `bits < 64`, so `nbytes <= 7 < 64`.
        unsafe { self.dst = self.dst.add(nbytes) };
        self.buf >>= nbytes << 3;
        self.bits &= 7;
    }

    /// Appends the low `n` ≤ 32 bits of `value`, flushing 4 bytes when `bits >= 32`.
    /// O(1).
    #[inline(always)]
    pub(super) fn put(&mut self, value: u32, n: u32) {
        debug_assert!(n == 32 || u64::from(value) >> n == 0);
        self.buf |= u64::from(value) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.ensure();
            // SAFETY: `ensure()` guarantees >= 64 bytes spare at `self.dst`.
            unsafe {
                self.dst
                    .cast::<u32>()
                    .write_unaligned((self.buf as u32).to_le());
                self.dst = self.dst.add(4);
            }
            self.buf >>= 32;
            self.bits -= 32;
        }
    }

    /// Current total number of bits written to `self.bytes` including buffered bits.
    /// O(1).
    #[inline(always)]
    pub(super) fn bit_len(&self) -> usize {
        // SAFETY: `self.dst` stays within the `Vec` allocation.
        let written = unsafe { self.dst.offset_from(self.bytes.as_ptr()) as usize };
        written * 8 + self.bits as usize
    }

    /// Commits the written byte count and returns leftover bits to the
    /// underlying [`BitWriter`]. O(1).
    #[inline]
    pub(super) fn finish(self) {
        // SAFETY: `self.dst` stays within `[as_ptr, as_ptr + capacity)`.
        let written = unsafe { self.dst.offset_from(self.bytes.as_ptr()) as usize };
        debug_assert!(written <= self.bytes.capacity());
        // SAFETY: all bytes up to `written` were initialized by flushes.
        unsafe { self.bytes.set_len(written) };
        *self.out_buf = self.buf;
        *self.out_count = self.bits;
    }
}

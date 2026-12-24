//! Finding the characters past ASCII whose first UTF-8 bytes are in a set, 16
//! bytes at a time, in the build target's compile-time vector instructions,
//! beside the scalar reference.

/// A set of the first bytes of characters past ASCII: for each first byte from
/// 0xC0 on, a bit for each value of the second's bits 3 to 5; then for each
/// first byte of three, 0xE0 to 0xEF, a bit for each value of the third's bits 3
/// to 5 that the set has not.
pub(crate) type Pairs = [u8; 80];

/// The places [`find`] looks at, and the bytes it needs for them.
pub(crate) const STEP: usize = 16;
pub(crate) const WINDOW: usize = STEP + 2;

/// Which of the first [`STEP`] of `bytes` start a character of `set`, from the
/// lowest bit on. O(1).
#[inline(always)]
pub(crate) fn find(bytes: &[u8; WINDOW], set: &Pairs) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
    // SAFETY: the build enables these instructions.
    unsafe {
        find_sse42(bytes, set)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    // SAFETY: as above.
    unsafe {
        find_neon(bytes, set)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )))]
    {
        find_scalar(bytes, set)
    }
}

/// The scalar reference of [`find`]. O(1).
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    ))
))]
fn find_scalar(bytes: &[u8; WINDOW], set: &Pairs) -> u32 {
    let firsts = bytes.windows(3).enumerate();
    firsts.fold(0, |found, (at, first)| {
        let seconds = first[0]
            .checked_sub(0xC0)
            .map_or(0, |byte| set[usize::from(byte)]);
        let others = match first[0] {
            byte @ 0xE0..0xF0 => set[usize::from(byte - 0xE0) + 64],
            _ => 0,
        };
        let holds = seconds >> (first[1] >> 3 & 7) & !(others >> (first[2] >> 3 & 7)) & 1;
        found | u32::from(holds) << at
    })
}

/// [`find`] in SSE4.2: the 16 first bytes that share their high 4 bits have a
/// table, which a byte of others takes 0 from. O(1).
#[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
#[inline]
#[target_feature(enable = "sse4.2")]
fn find_sse42(bytes: &[u8; WINDOW], set: &Pairs) -> u32 {
    use std::arch::x86_64::*;

    // SAFETY: each load reads 16 bytes, which the arrays hold from there.
    let load = |bytes: &[u8]| unsafe {
        assert!(bytes.len() >= 16);
        _mm_loadu_si128(bytes.as_ptr().cast())
    };
    let first = load(&bytes[..16]);
    if _mm_movemask_epi8(first) == 0 {
        return 0;
    }
    let taken = |table: &[u8], high: u8| {
        // 0x70 more has the highest bit unless the high bits are the table's.
        let low = _mm_xor_si128(first, _mm_set1_epi8(high as i8));
        _mm_shuffle_epi8(load(table), _mm_adds_epu8(low, _mm_set1_epi8(0x70)))
    };
    let two = _mm_or_si128(taken(&set[..16], 0xC0), taken(&set[16..], 0xD0));
    let more = _mm_or_si128(taken(&set[32..], 0xE0), taken(&set[48..], 0xF0));
    // The bit of the byte's bits 3 to 5.
    let bit = |bytes| {
        let place = _mm_and_si128(_mm_srli_epi16::<3>(bytes), _mm_set1_epi8(7));
        _mm_shuffle_epi8(_mm_set1_epi64x(0x8040_2010_0804_0201u64 as i64), place)
    };
    let none = |of, bit| _mm_cmpeq_epi8(_mm_and_si128(of, bit), _mm_setzero_si128());
    let other = none(_mm_or_si128(two, more), bit(load(&bytes[1..])));
    let third = none(taken(&set[64..], 0xE0), bit(load(&bytes[2..])));
    _mm_movemask_epi8(_mm_andnot_si128(other, third)) as u32
}

/// [`find`] in NEON. O(1).
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
#[target_feature(enable = "neon")]
fn find_neon(bytes: &[u8; WINDOW], set: &Pairs) -> u32 {
    use std::arch::aarch64::*;

    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: each load reads 16 bytes, or the table's 64, which the arrays
    // hold from there.
    let (table, others, bits) = unsafe {
        let set = set.as_ptr();
        (
            vld1q_u8_x4(set),
            vld1q_u8(set.add(64)),
            vld1q_u8(BITS.as_ptr()),
        )
    };
    // SAFETY: as above.
    let [first, second, third] = [0, 1, 2].map(|at| unsafe { vld1q_u8(bytes.as_ptr().add(at)) });
    // A byte below those of a table names a place past it, which holds 0.
    let seconds = vqtbl4q_u8(table, vsubq_u8(first, vdupq_n_u8(0xC0)));
    let others = vqtbl1q_u8(others, vsubq_u8(first, vdupq_n_u8(0xE0)));
    // The bit of the byte's bits 3 to 5.
    let bit = |bytes| vqtbl1q_u8(bits, vandq_u8(vshrq_n_u8::<3>(bytes), vdupq_n_u8(7)));
    let own = vbicq_u8(vtstq_u8(seconds, bit(second)), vtstq_u8(others, bit(third)));
    let own = vandq_u8(own, bits);
    let low = u32::from(vaddv_u8(vget_low_u8(own)));
    low | u32::from(vaddv_u8(vget_high_u8(own))) << 8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The build's form against the reference, over every pair of bytes with
    /// random ones around it, in sets of random bits.
    #[test]
    fn find_match_the_scalar_reference() {
        let mut state = 0x9E37_79B9u32;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        for first in 0..=255 {
            let set: Pairs = std::array::from_fn(|_| random());
            for second in 0..=255 {
                let mut bytes: [u8; WINDOW] = std::array::from_fn(|_| random() | 0x80);
                let at = usize::from(random()) % STEP;
                (bytes[at], bytes[at + 1]) = (first, second);
                let found = find_scalar(&bytes, &set);
                assert_eq!(find(&bytes, &set), found, "{bytes:X?} in {set:X?}");
            }
        }
    }

    #[test]
    fn find_are_of_the_first_bytes() {
        fn found(text: &str, set: &Pairs) -> u32 {
            find(text.as_bytes().first_chunk().unwrap(), set)
        }
        let mut set = [0; 80];
        set[..64].fill(0xFF);
        assert_eq!(found("plain ASCII text..", &set), 0);
        assert_eq!(found("é中\u{1F600} plain text", &set), 0b10_0101);
        // é is C3 A9, 中 is E4 B8 AD.
        set[0x03] = !(1 << 5);
        assert_eq!(found("é中\u{1F600} plain text", &set), 0b10_0100);
        set[64 + 4] = 1 << 5;
        assert_eq!(found("é中\u{1F600} plain text", &set), 0b10_0000);
    }
}

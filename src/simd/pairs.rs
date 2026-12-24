//! Finding the characters past ASCII whose first UTF-8 bytes are in a set, 16
//! bytes at a time, in the build target's compile-time vector instructions,
//! beside the scalar reference.

/// A set of the first bytes of characters past ASCII: for each first byte from
/// 0xC0 on, a bit for each value of the second's bits 3 to 5; then for each
/// first byte of three, 0xE0 to 0xEF, a bit for each value of the third's bits 3
/// to 5 that the set has not; then, since the scripts of India and South-East Asia
/// share the first bytes 0xE0 and 0xE1, for each second byte behind these, from 0xA0
/// and from 0x80 on, a bit for each value of the third's bits 3 to 5.
pub(crate) type Pairs = [u8; 176];

/// Where the place in [`Pairs`] of a second byte's low 6 bits starts, plus 64 behind
/// 0xE1.
const SCRIPTS: usize = 48;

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
        let place = SCRIPTS + usize::from((first[0] & 1) << 6 | first[1] & 63);
        let scripts = match first[0] {
            0xE0 | 0xE1 if place >= SCRIPTS + 0x20 => set[place],
            0xE0 => 0,
            _ => 0xFF,
        };
        let holds = seconds >> (first[1] >> 3 & 7) & (scripts & !others) >> (first[2] >> 3 & 7) & 1;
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
    // Loaded before the check, so that a loop does it once.
    let table = |from: usize| load(&set[from..][..16]);
    let (seconds, others) = ([0, 16, 32, 48].map(table), table(64));
    if _mm_movemask_epi8(first) == 0 {
        return 0;
    }
    // What tables of 16 have for each byte, the first for those with the bits `high`.
    let taken = |bytes, tables: &[__m128i], high: u8| {
        let taken = tables.iter().enumerate().map(|(at, table)| {
            // 0x70 more has the highest bit unless the high bits are the table's.
            let low = _mm_xor_si128(bytes, _mm_set1_epi8((high + 16 * at as u8) as i8));
            _mm_shuffle_epi8(*table, _mm_adds_epu8(low, _mm_set1_epi8(0x70)))
        });
        taken
            .reduce(|one, two| _mm_or_si128(one, two))
            .expect("a table")
    };
    // The bit of the byte's bits 3 to 5.
    let bit = |bytes| {
        let place = _mm_and_si128(_mm_srli_epi16::<3>(bytes), _mm_set1_epi8(7));
        _mm_shuffle_epi8(_mm_set1_epi64x(0x8040_2010_0804_0201u64 as i64), place)
    };
    let none = |of, bit| _mm_cmpeq_epi8(_mm_and_si128(of, bit), _mm_setzero_si128());
    let (second, third) = (load(&bytes[1..]), bit(load(&bytes[2..])));
    let other = none(taken(first, &seconds, 0xC0), bit(second));
    let own = _mm_andnot_si128(other, none(taken(first, &[others], 0xE0), third));
    let found = _mm_movemask_epi8(own) as u32;
    if found == 0 {
        return 0;
    }
    let even = _mm_and_si128(first, _mm_set1_epi8(!1));
    let shared = _mm_cmpeq_epi8(even, _mm_set1_epi8(0xE0u8 as i8));
    if _mm_testz_si128(own, shared) != 0 {
        return found;
    }
    // 0xA0 to 0xBF behind 0xE0, and 0x80 to 0xBF behind 0xE1, as 0x20 to 0x7F.
    let lead = _mm_and_si128(_mm_slli_epi16::<6>(first), _mm_set1_epi8(64));
    let place = _mm_or_si128(_mm_and_si128(second, _mm_set1_epi8(63)), lead);
    let scripts = [0x20, 0x30, 0x40, 0x50, 0x60, 0x70].map(|from| table(SCRIPTS + from));
    let scripts = taken(place, &scripts, 0x20);
    let other = _mm_and_si128(shared, none(scripts, third));
    found & !(_mm_movemask_epi8(other) as u32)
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
    // SAFETY: each load reads 16 bytes, or a table's 32 or 64, which the
    // arrays hold from there.
    let (table, others, low, high, bits) = unsafe {
        let set = set.as_ptr();
        (
            vld1q_u8_x4(set),
            vld1q_u8(set.add(64)),
            vld1q_u8_x4(set.add(SCRIPTS + 0x20)),
            vld1q_u8_x2(set.add(SCRIPTS + 0x60)),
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
    // 0xA0 to 0xBF behind 0xE0, and 0x80 to 0xBF behind 0xE1, as 0x20 to 0x7F.
    let shared = vceqq_u8(vandq_u8(first, vdupq_n_u8(!1)), vdupq_n_u8(0xE0));
    let place = vsliq_n_u8::<6>(second, vandq_u8(first, vdupq_n_u8(1)));
    let scripts = vorrq_u8(
        vqtbl4q_u8(low, vsubq_u8(place, vdupq_n_u8(0x20))),
        vqtbl2q_u8(high, vsubq_u8(place, vdupq_n_u8(0x60))),
    );
    let own = vbicq_u8(own, vbicq_u8(shared, vtstq_u8(scripts, bit(third))));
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
        let mut set = [0xFF; 176];
        set[64..80].fill(0);
        assert_eq!(found("plain ASCII text..", &set), 0);
        assert_eq!(found("é中\u{1F600} plain text", &set), 0b10_0101);
        // é is C3 A9, 中 is E4 B8 AD.
        set[0x03] = !(1 << 5);
        assert_eq!(found("é中\u{1F600} plain text", &set), 0b10_0100);
        set[64 + 4] = 1 << 5;
        assert_eq!(found("é中\u{1F600} plain text", &set), 0b10_0000);
        // ก is E0 B8 81, and က is E1 80 80.
        assert_eq!(found("กက plain ASCII text", &set), 0b1001);
        set[SCRIPTS + 0x38] = !1;
        assert_eq!(found("กက plain ASCII text", &set), 0b1000);
        set[SCRIPTS + 64] = !1;
        assert_eq!(found("กက plain ASCII text", &set), 0);
    }
}

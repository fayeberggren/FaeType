//! CRC-32 (ISO 3309, the IEEE polynomial), which PNG chunks and gzip
//! streams carry, and Adler-32 (RFC 1950), which zlib streams carry.

/// The reflected IEEE polynomial.
const POLYNOMIAL: u32 = 0xedb8_8320;

/// Slice-by-8 tables: `TABLES[0]` is the bytewise table, and `TABLES[k]`
/// advances a byte's contribution past k further zero bytes.
static TABLES: [[u32; 256]; 8] = crc_tables();

/// O(8 × 256).
const fn crc_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0; 256]; 8];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = byte as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                POLYNOMIAL ^ (crc >> 1)
            } else {
                crc >> 1
            };
            bit += 1;
        }
        tables[0][byte] = crc;
        byte += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut byte = 0;
        while byte < 256 {
            let previous = tables[k - 1][byte];
            tables[k][byte] = (previous >> 8) ^ tables[0][(previous & 0xff) as usize];
            byte += 1;
        }
        k += 1;
    }
    tables
}

/// Continues the CRC-32 `crc` over `data`; 0 starts one. O(n) for n bytes.
#[inline]
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 64 && std::arch::is_x86_feature_detected!("pclmulqdq") {
        // SAFETY: the instructions it needs are there.
        return unsafe { fold(crc, data) };
    }
    look_up(crc, data)
}

/// [`crc32`] by tables, eight bytes a step. O(n) for n bytes.
fn look_up(crc: u32, data: &[u8]) -> u32 {
    let mut crc = !crc;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let low = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let high = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = TABLES[7][(low & 0xff) as usize]
            ^ TABLES[6][(low >> 8 & 0xff) as usize]
            ^ TABLES[5][(low >> 16 & 0xff) as usize]
            ^ TABLES[4][(low >> 24) as usize]
            ^ TABLES[3][(high & 0xff) as usize]
            ^ TABLES[2][(high >> 8 & 0xff) as usize]
            ^ TABLES[1][(high >> 16 & 0xff) as usize]
            ^ TABLES[0][(high >> 24) as usize];
    }
    for &byte in chunks.remainder() {
        crc = (crc >> 8) ^ TABLES[0][((crc ^ u32::from(byte)) & 0xff) as usize];
    }
    !crc
}

/// x^n modulo the polynomial, in the upper half of 64 bits, the highest power
/// lowest. O(n).
#[cfg(target_arch = "x86_64")]
const fn power(n: u32) -> i64 {
    let mut value = 1 << 31;
    let mut i = 0;
    while i < n {
        value = if value & 1 != 0 {
            POLYNOMIAL ^ (value >> 1)
        } else {
            value >> 1
        };
        i += 1;
    }
    ((value as u64) << 32) as i64
}

/// [`crc32`] of at least 64 bytes by carry-less multiplication: a CRC is a
/// remainder, so each 16 bytes may be replaced by their halves times powers
/// of x with the same remainders, added to bytes further on (V. Gopal et
/// al., "Fast CRC Computation for Generic Polynomials Using PCLMULQDQ
/// Instruction", Intel, 2009). O(n) for n bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq")]
fn fold(crc: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    let lanes = |step: &[u8; 64]| {
        [0, 16, 32, 48].map(|at| {
            let half = |at: usize| i64::from_le_bytes(step[at..at + 8].try_into().unwrap());
            _mm_set_epi64x(half(at + 8), half(at))
        })
    };
    let move_on = |lane, by, onto| {
        let low = _mm_clmulepi64_si128::<0x00>(lane, by);
        let high = _mm_clmulepi64_si128::<0x11>(lane, by);
        _mm_xor_si128(_mm_xor_si128(low, high), onto)
    };
    let (steps, rest) = data.as_chunks::<64>();
    let mut sums = lanes(&steps[0]);
    sums[0] = _mm_xor_si128(sums[0], _mm_cvtsi32_si128(!crc as i32));
    // The low half lies 64 bits further from the end than the high one, and
    // reversed bits make a product one power lower.
    let by_64 = _mm_set_epi64x(const { power(511) }, const { power(575) });
    for step in &steps[1..] {
        for (sum, lane) in sums.iter_mut().zip(lanes(step)) {
            *sum = move_on(*sum, by_64, lane);
        }
    }
    let by_16 = _mm_set_epi64x(const { power(127) }, const { power(191) });
    let sum = sums
        .into_iter()
        .reduce(|sum, lane| move_on(sum, by_16, lane));
    let sum = sum.expect("four lanes");
    let mut bytes = [0; 16];
    for (bytes, half) in bytes
        .chunks_exact_mut(8)
        .zip([sum, _mm_unpackhi_epi64(sum, sum)])
    {
        bytes.copy_from_slice(&_mm_cvtsi128_si64(half).to_le_bytes());
    }
    look_up(look_up(!0, &bytes), rest)
}

/// Adler-32's modulus, the largest prime below 2^16.
const BASE: u32 = 65521;

/// Continues the Adler-32 `adler` over `data`; 1 starts one. O(n) for n
/// bytes.
#[inline]
pub fn adler32(adler: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::Kernel::chosen().level() == crate::simd::Level::Avx2 {
        // SAFETY: the kernel is chosen from what the CPU has.
        return unsafe { add_wide(adler, data) };
    }
    add_columns(adler, data)
}

/// Continues the two sums over a few bytes, one by one. O(n) for n bytes.
fn add_bytes((mut a, mut b): (u32, u32), data: &[u8]) -> (u32, u32) {
    for &byte in data {
        a += u32::from(byte);
        b += a;
    }
    (a % BASE, b % BASE)
}

/// [`adler32`] by rows of 32 bytes: a column's sum counts for its place in
/// the row, and the sum of a column's sums for the row. O(n) for n bytes.
fn add_columns(adler: u32, data: &[u8]) -> u32 {
    const WIDTH: usize = 32;
    // Of 22 rows, a column's second sum is at most 64.515.
    const RUN: usize = 22 * WIDTH;
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    for run in data.chunks(RUN) {
        let (rows, rest) = run.as_chunks::<WIDTH>();
        let (mut sums, mut twice) = ([0u16; WIDTH], [0u16; WIDTH]);
        for row in rows {
            for i in 0..WIDTH {
                sums[i] += u16::from(row[i]);
                twice[i] += sums[i];
            }
        }
        b += (WIDTH * rows.len()) as u32 * a;
        for i in 0..WIDTH {
            a += u32::from(sums[i]);
            b += WIDTH as u32 * u32::from(twice[i]) - i as u32 * u32::from(sums[i]);
        }
        (a, b) = add_bytes((a, b), rest);
    }
    b << 16 | a
}

/// [`adler32`] by steps of 64 bytes. O(n) for n bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn add_wide(adler: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    // How many times the second sum counts each of 32 bytes.
    const COUNTS: [u8; 32] = {
        let mut counts = [0; 32];
        let mut i = 0;
        while i < 32 {
            counts[i] = 32 - i as u8;
            i += 1;
        }
        counts
    };
    // SAFETY: it reads a whole array.
    let load = |bytes: &[u8; 32]| unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
    let add = |sums| {
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32::<0x4e>(halves));
        _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_shuffle_epi32::<0xb1>(pairs))) as u32
    };
    let zero = _mm256_setzero_si256();
    let counts = load(&COUNTS);
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    // The second sum of 86 steps stays below 2³², 255 × 5.504 × 5.505 ÷ 2 +
    // 5.505 × 65.520 at most.
    for run in data.chunks(86 * 64) {
        let (steps, rest) = run.as_chunks::<32>();
        let (steps, odd) = steps.as_chunks::<2>();
        // The sums of the bytes, of those before each step, of each step's
        // first half, and of the bytes by their counts.
        let (mut sums, mut before, mut first, mut counted) = (zero, zero, zero, zero);
        for step in steps {
            let [one, two] = [load(&step[0]), load(&step[1])];
            before = _mm256_add_epi32(before, sums);
            let sum = _mm256_sad_epu8(one, zero);
            first = _mm256_add_epi32(first, sum);
            sums = _mm256_add_epi32(_mm256_add_epi32(sums, sum), _mm256_sad_epu8(two, zero));
            // At most 2 × 255 × (32 + 31), within 16 bits.
            let pairs = _mm256_add_epi16(
                _mm256_maddubs_epi16(one, counts),
                _mm256_maddubs_epi16(two, counts),
            );
            counted = _mm256_add_epi32(counted, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        b += 64 * steps.len() as u32 * a;
        b += 64 * add(before) + 32 * add(first) + add(counted);
        a += add(sums);
        (a, b) = add_bytes((a, b), odd.as_flattened());
        (a, b) = add_bytes((a, b), rest);
    }
    b << 16 | a
}

/// Continues Adler-32 `adler` and computes the SFNT big-endian 32-bit word sum
/// (zero-padded to 4 bytes) over `data` in a single pass. When called across
/// chunks, every chunk before the last must have a length divisible by 4.
/// O(n) for n bytes.
#[inline]
pub(crate) fn adler32_and_be32_sum(adler: u32, data: &[u8]) -> (u32, u32) {
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 64 && crate::simd::Kernel::chosen().level() == crate::simd::Level::Avx2 {
        // SAFETY: the kernel is chosen from what the CPU has.
        return unsafe { add_wide_and_be32(adler, data) };
    }
    (adler32(adler, data), be32_sum_scalar(data))
}

/// Scalar big-endian 32-bit word sum, zero-padded to 4 bytes. O(n) for n bytes.
#[inline]
fn be32_sum_scalar(data: &[u8]) -> u32 {
    let (words, rest) = data.as_chunks::<4>();
    let mut sum = 0u32;
    for &word in words {
        sum = sum.wrapping_add(u32::from_be_bytes(word));
    }
    if !rest.is_empty() {
        let mut last = [0u8; 4];
        last[..rest.len()].copy_from_slice(rest);
        sum = sum.wrapping_add(u32::from_be_bytes(last));
    }
    sum
}

/// Fused AVX2 [`adler32`] + big-endian `u32` SFNT checksum over 64 bytes per
/// step, reusing each loaded 32-byte vector for both sums. O(n) for n bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn add_wide_and_be32(adler: u32, data: &[u8]) -> (u32, u32) {
    use std::arch::x86_64::*;
    const COUNTS: [u8; 32] = {
        let mut counts = [0; 32];
        let mut i = 0;
        while i < 32 {
            counts[i] = 32 - i as u8;
            i += 1;
        }
        counts
    };
    // SAFETY: it reads a whole array.
    let load = |bytes: &[u8; 32]| unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
    let hsum32 = |sums| {
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32::<0x4e>(halves));
        _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_shuffle_epi32::<0xb1>(pairs))) as u32
    };
    let zero = _mm256_setzero_si256();
    let counts = load(&COUNTS);
    let ones16 = _mm256_set1_epi16(1);
    let bswap = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    let mut be0 = zero;
    let mut be1 = zero;
    let mut be_tail = 0u32;
    // `86 * 64 = 5504` is a multiple of 4, preserving word alignment across runs.
    for run in data.chunks(86 * 64) {
        let (steps, rest) = run.as_chunks::<32>();
        let (steps, odd) = steps.as_chunks::<2>();
        let (mut sums, mut before, mut first, mut counted) = (zero, zero, zero, zero);
        for step in steps {
            let [one, two] = [load(&step[0]), load(&step[1])];
            be0 = _mm256_add_epi32(be0, _mm256_shuffle_epi8(one, bswap));
            be1 = _mm256_add_epi32(be1, _mm256_shuffle_epi8(two, bswap));
            before = _mm256_add_epi32(before, sums);
            let sum = _mm256_sad_epu8(one, zero);
            first = _mm256_add_epi32(first, sum);
            sums = _mm256_add_epi32(_mm256_add_epi32(sums, sum), _mm256_sad_epu8(two, zero));
            let pairs = _mm256_add_epi16(
                _mm256_maddubs_epi16(one, counts),
                _mm256_maddubs_epi16(two, counts),
            );
            counted = _mm256_add_epi32(counted, _mm256_madd_epi16(pairs, ones16));
        }
        b += 64 * steps.len() as u32 * a;
        b += 64 * hsum32(before) + 32 * hsum32(first) + hsum32(counted);
        a += hsum32(sums);
        let odd_bytes = odd.as_flattened();
        (a, b) = add_bytes((a, b), odd_bytes);
        (a, b) = add_bytes((a, b), rest);
        be_tail = be_tail
            .wrapping_add(be32_sum_scalar(odd_bytes))
            .wrapping_add(be32_sum_scalar(rest));
    }
    let be_total = hsum32(_mm256_add_epi32(be0, be1)).wrapping_add(be_tail);
    (b << 16 | a, be_total)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RFC 7932 appendix C's bitwise CRC-32. O(n) for n bytes.
    fn bitwise_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff;
        for &byte in data {
            let mut c = (crc ^ u32::from(byte)) & 0xff;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    POLYNOMIAL ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            crc = c ^ (crc >> 8);
        }
        crc ^ 0xffff_ffff
    }

    #[test]
    fn crc32_matches_its_check_value_and_the_bitwise_definition() {
        // The CRC catalogue's check value for CRC-32/ISO-HDLC.
        assert_eq!(crc32(0, b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(0, b""), 0);
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + i / 13) as u8).collect();
        for len in [0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 200, 999, 1000] {
            let expected = bitwise_crc32(&data[..len]);
            assert_eq!(crc32(0, &data[..len]), expected, "{len} bytes");
            assert_eq!(look_up(0, &data[..len]), expected, "{len} bytes");
        }
        // Continuing over a split equals one pass.
        assert_eq!(crc32(crc32(0, &data[..333]), &data[333..]), crc32(0, &data));
    }

    /// RFC 1950's sums. O(n) for n bytes.
    fn defined_adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1, 0);
        for &byte in data {
            a = (a + u32::from(byte)) % BASE;
            b = (b + a) % BASE;
        }
        b << 16 | a
    }

    #[test]
    fn adler32_matches_its_definition_across_reductions() {
        // The usual worked example, from Wikipedia.
        assert_eq!(adler32(1, b"Wikipedia"), 0x11e6_0398);
        // All 0xff bytes make the sums grow fastest.
        let full = vec![0xff; 3 * 5552 + 17];
        let mixed: Vec<u8> = (0..1000u32).map(|i| (i * 7 + i / 13) as u8).collect();
        for data in [&full, &mixed] {
            for len in [
                0,
                1,
                31,
                32,
                63,
                64,
                65,
                97,
                704,
                737,
                999,
                5504,
                5505,
                data.len(),
            ] {
                let data = &data[..len.min(data.len())];
                let expected = defined_adler32(data);
                assert_eq!(adler32(1, data), expected, "{len} bytes");
                assert_eq!(add_columns(1, data), expected, "{len} bytes");
            }
            let (one, two) = data.split_at(100);
            assert_eq!(adler32(adler32(1, one), two), adler32(1, data));
        }
    }

    #[test]
    fn fused_adler32_and_be32_sum_matches_separate_passes() {
        let full = vec![0xff; 3 * 5552 + 19];
        let mixed: Vec<u8> = (0..12_000u32).map(|i| (i * 13 + i / 7) as u8).collect();
        for data in [&full, &mixed] {
            for len in [
                0,
                1,
                2,
                3,
                4,
                31,
                32,
                35,
                63,
                64,
                65,
                96,
                97,
                5504,
                5505,
                5508,
                data.len(),
            ] {
                let slice = &data[..len.min(data.len())];
                let expected = (adler32(1, slice), be32_sum_scalar(slice));
                assert_eq!(adler32_and_be32_sum(1, slice), expected, "{len} bytes");
            }
            // Streaming across 4-byte-aligned chunks matches a single pass.
            let mut adler = 1u32;
            let mut be = 0u32;
            for chunk in data.chunks(1024) {
                let (next_adler, chunk_be) = adler32_and_be32_sum(adler, chunk);
                adler = next_adler;
                be = be.wrapping_add(chunk_be);
            }
            assert_eq!((adler, be), (adler32(1, data), be32_sum_scalar(data)));
        }
    }
}

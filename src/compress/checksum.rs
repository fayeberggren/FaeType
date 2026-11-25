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

/// Continues the CRC-32 `crc` over `data`; 0 starts one. Eight bytes per
/// step by slice-by-8. O(n) for n bytes.
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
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

/// Adler-32's modulus, the largest prime below 2^16.
const BASE: u32 = 65521;

/// The most bytes whose sums cannot overflow 32 bits before reduction:
/// the largest n with 255 n (n + 1) / 2 + (n + 1)(BASE − 1) < 2^32.
const MAX_RUN: usize = 5552;

/// Continues the Adler-32 `adler` over `data`; 1 starts one. O(n) for n
/// bytes.
pub fn adler32(adler: u32, data: &[u8]) -> u32 {
    let mut a = adler & 0xffff;
    let mut b = adler >> 16;
    for run in data.chunks(MAX_RUN) {
        for &byte in run {
            a += u32::from(byte);
            b += a;
        }
        a %= BASE;
        b %= BASE;
    }
    b << 16 | a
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
        for len in [0, 1, 7, 8, 9, 15, 16, 17, 999, 1000] {
            assert_eq!(
                crc32(0, &data[..len]),
                bitwise_crc32(&data[..len]),
                "{len} bytes"
            );
        }
        // Continuing over a split equals one pass.
        assert_eq!(crc32(crc32(0, &data[..333]), &data[333..]), crc32(0, &data));
    }

    #[test]
    fn adler32_matches_its_definition_across_reductions() {
        // The usual worked example, from Wikipedia.
        assert_eq!(adler32(1, b"Wikipedia"), 0x11e6_0398);
        // All 0xff bytes make the sums grow fastest.
        let data = vec![0xff; 3 * MAX_RUN + 17];
        let (mut a, mut b) = (1u64, 0u64);
        for &byte in &data {
            a = (a + u64::from(byte)) % u64::from(BASE);
            b = (b + a) % u64::from(BASE);
        }
        assert_eq!(adler32(1, &data), (b << 16 | a) as u32);
        assert_eq!(
            adler32(adler32(1, &data[..100]), &data[100..]),
            adler32(1, &data)
        );
    }
}

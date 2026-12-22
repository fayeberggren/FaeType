//! The inverse DCT (ITU-T T.81, A.3.3) in integers, and dequantization
//! (A.3.4), to the bit as `djpeg -dct int` for files of cjpeg whose
//! quantizers stay below 8.192, where cjpeg itself overflows. For any other
//! file djpeg agrees while no dequantized coefficient passes 35.082 without
//! its SIMD code, and 2.127 with it.
//!
//! The transform is separable: each column of coefficients becomes 8
//! samples, and each row across those columns the block's 8 samples.

use super::entropy::Block;

/// What the columns' results lose of the 13 fractional bits of [`COSINES`]:
/// all but 2.
const COLUMN_BITS: u32 = 13 - 2;

/// What the rows' results lose: those 2, their own 13, and the scale of 8.
const ROW_BITS: u32 = 2 + 13 + 3;

/// Row k holds √2 × cos((2n + 1)kπ / 16) for samples n 0 to 3 of a line, and
/// row 0 holds 1: A.3.3's basis times √8, which leaves the two passes 3 bits
/// too large. Samples 7 to 4 mirror an even row, and an odd one negated.
///
/// An entry can differ by one unit from its rounded cosine, as it is the
/// sum of the rounded constants on its path through Loeffler, Ligtenberg,
/// and Moschytz's flow graph (ICASSP 1989) with one multiplication a path.
/// With C(k) for √2 × cos(kπ / 16), that graph takes
///
/// - from frequencies 2 and 6 the products (x2 + x6) × C(6),
///   x2 × (C(2) − C(6)), and x6 × (C(2) + C(6));
/// - from the odd ones (x1 + x3 + x5 + x7) × C(3), (x1 + x7) × (C(3) − C(7)),
///   (x3 + x5) × (C(1) + C(3)), (x3 + x7) × (C(3) + C(5)),
///   (x1 + x5) × (C(3) − C(5)), and of each its own remainder.
const COSINES: [[i32; 4]; 8] = [
    [8192, 8192, 8192, 8192],
    [11363, 9633, 6437, 2260],
    [10703, 4433, -4433, -10703],
    [9633, -2259, -11362, -6436],
    [8192, -8192, -8192, 8192],
    [6437, -11362, 2261, 9633],
    [4433, -10704, 10704, -4433],
    [2260, -6436, 9633, -11363],
];

/// The 8 samples of a line whose frequency k has `value(k)`, those from `N`
/// on 0, rounding half up as they lose their last `bits` bits. Sums wrap at
/// 32 bits. O(N).
#[inline]
fn line<const N: usize>(bits: u32, value: impl Fn(usize) -> i32) -> [i32; 8] {
    // What the even frequencies give samples 0 to 3, and what the odd do.
    let mut sums = [[1i32 << (bits - 1); 4], [0; 4]];
    for k in 0..N {
        for (sum, cosine) in sums[k % 2].iter_mut().zip(COSINES[k]) {
            *sum = sum.wrapping_add(value(k).wrapping_mul(cosine));
        }
    }
    let [even, odd] = sums;
    std::array::from_fn(|n| match n {
        0..4 => even[n].wrapping_add(odd[n]) >> bits,
        _ => even[7 - n].wrapping_sub(odd[7 - n]) >> bits,
    })
}

/// Dequantizes a block's coefficients by `quant` and writes the 8 × 8
/// samples to `out`, rows `stride` apart. The zigzag sequence starts at the
/// DC coefficient, and its first 10 places lie in the first 4 rows and
/// columns. O(1).
pub(super) fn idct(block: &Block, quant: &[u16; 64], out: &mut [u8], stride: usize) {
    match block.nonzero {
        0..2 => transform::<1>(block, quant, out, stride),
        2..0x400 => transform::<4>(block, quant, out, stride),
        _ => transform::<8>(block, quant, out, stride),
    }
}

/// [`idct`] of the first `N` rows and columns, the others 0. O(N²).
fn transform<const N: usize>(block: &Block, quant: &[u16; 64], out: &mut [u8], stride: usize) {
    let values: [[i32; N]; N] = std::array::from_fn(|v| {
        std::array::from_fn(|u| {
            let at = 8 * v + u;
            i32::from(block.coefficients[at]).wrapping_mul(i32::from(quant[at]))
        })
    });
    let columns: [_; N] = std::array::from_fn(|u| line::<N>(COLUMN_BITS, |v| values[v][u]));
    for y in 0..8 {
        let row = line::<N>(ROW_BITS, |u| columns[u][y]);
        for (out, sample) in out[y * stride..][..8].iter_mut().zip(row) {
            // The low 10 bits, signed, count from the center.
            let centered = (sample << 22 >> 22) as i16;
            *out = (centered + 128).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::entropy::ZIGZAG;
    use super::*;

    /// A block of `coefficients`, given in rows. O(64).
    fn block(coefficients: &[i16; 64]) -> Block {
        let mut block = Block::default();
        for (k, &at) in ZIGZAG.iter().enumerate() {
            block.set(k, coefficients[usize::from(at)]);
        }
        block
    }

    /// The inverse DCT in `f64`, T.81's A.3.3 definition, centered on 128.
    /// O(64²).
    fn reference(coefficients: &[i16; 64], quant: &[u16; 64]) -> [f64; 64] {
        std::array::from_fn(|i| {
            let (y, x) = ((i / 8) as f64, (i % 8) as f64);
            let mut sum = 0.0;
            for v in 0..8 {
                for u in 0..8 {
                    let c = |k: usize| {
                        if k == 0 {
                            std::f64::consts::FRAC_1_SQRT_2
                        } else {
                            1.0
                        }
                    };
                    let value = f64::from(coefficients[8 * v + u]) * f64::from(quant[8 * v + u]);
                    sum += c(u)
                        * c(v)
                        * value
                        * ((2.0 * x + 1.0) * u as f64 * std::f64::consts::PI / 16.0).cos()
                        * ((2.0 * y + 1.0) * v as f64 * std::f64::consts::PI / 16.0).cos();
                }
            }
            sum / 4.0 + 128.0
        })
    }

    #[test]
    fn transforms_a_dc_block_exactly() {
        let mut coefficients = [0; 64];
        coefficients[0] = 80;
        let mut out = [0; 64];
        idct(&block(&coefficients), &[1; 64], &mut out, 8);
        // 80 / 8 = 10 above the 128 center.
        assert_eq!(out, [138; 64]);
    }

    #[test]
    fn stays_within_one_step_of_the_exact_transform() {
        // A deterministic spread of coefficients, quantized as an encoder
        // would leave them.
        let mut seed = 0x1234_5678u32;
        for _ in 0..200 {
            let mut coefficients = [0i16; 64];
            for (i, coefficient) in coefficients.iter_mut().enumerate() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let magnitude = 64 / (1 + i as i32);
                *coefficient = ((seed % (2 * magnitude as u32 + 1)) as i32 - magnitude) as i16;
            }
            let quant = [4; 64];
            let mut out = [0; 64];
            idct(&block(&coefficients), &quant, &mut out, 8);
            for (sample, exact) in out.iter().zip(reference(&coefficients, &quant)) {
                assert!(
                    (f64::from(*sample) - exact.clamp(0.0, 255.0)).abs() <= 1.0,
                    "{sample} vs {exact}"
                );
            }
        }
    }
}

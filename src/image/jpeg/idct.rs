//! libjpeg-turbo's accurate integer inverse DCT, `jpeg_idct_islow` in
//! `jidctint.c` (after the Loeffler, Ligtenberg, and Moschytz algorithm),
//! bit for bit, so output matches `djpeg -dct int`.

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 2;

const FIX_0_298631336: i64 = 2446;
const FIX_0_390180644: i64 = 3196;
const FIX_0_541196100: i64 = 4433;
const FIX_0_765366865: i64 = 6270;
const FIX_0_899976223: i64 = 7373;
const FIX_1_175875602: i64 = 9633;
const FIX_1_501321110: i64 = 12299;
const FIX_1_847759065: i64 = 15137;
const FIX_1_961570560: i64 = 16069;
const FIX_2_053119869: i64 = 16819;
const FIX_2_562915447: i64 = 20995;
const FIX_3_072711026: i64 = 25172;

/// `x` divided by 2^n, rounded.
#[inline]
fn descale(x: i64, n: u32) -> i64 {
    (x + (1 << (n - 1))) >> n
}

/// libjpeg's post-IDCT range limit for a centered value: clamping to 0 to
/// 255 after adding 128, over the value masked to 10 bits, which wraps
/// values far out of range as libjpeg's table does.
#[inline]
fn range_limit(x: i64) -> u8 {
    match x as i32 & 0x3ff {
        x @ 0..=127 => (x + 128) as u8,
        128..=511 => 255,
        512..=895 => 0,
        x => (x - 896) as u8,
    }
}

/// One pass's 1-D transform of eight inputs, the even part from 0, 2, 4,
/// and 6 and the odd part from 1, 3, 5, and 7, scaled up by 2^13; returns
/// the outputs' sums before descaling, by pairs: (tmp10, tmp11, tmp12,
/// tmp13) and (tmp0, tmp1, tmp2, tmp3). O(1).
#[inline]
fn transform(input: [i64; 8]) -> ([i64; 4], [i64; 4]) {
    let (z2, z3) = (input[2], input[6]);
    let z1 = (z2 + z3) * FIX_0_541196100;
    let tmp2 = z1 + z3 * -FIX_1_847759065;
    let tmp3 = z1 + z2 * FIX_0_765366865;
    let tmp0 = (input[0] + input[4]) << CONST_BITS;
    let tmp1 = (input[0] - input[4]) << CONST_BITS;
    let even = [tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3];

    let (mut tmp0, mut tmp1, mut tmp2, mut tmp3) = (input[7], input[5], input[3], input[1]);
    let z1 = tmp0 + tmp3;
    let z2 = tmp1 + tmp2;
    let z3 = tmp0 + tmp2;
    let z4 = tmp1 + tmp3;
    let z5 = (z3 + z4) * FIX_1_175875602;
    tmp0 *= FIX_0_298631336;
    tmp1 *= FIX_2_053119869;
    tmp2 *= FIX_3_072711026;
    tmp3 *= FIX_1_501321110;
    let z1 = z1 * -FIX_0_899976223;
    let z2 = z2 * -FIX_2_562915447;
    let z3 = z3 * -FIX_1_961570560 + z5;
    let z4 = z4 * -FIX_0_390180644 + z5;
    (
        even,
        [
            tmp0 + z1 + z3,
            tmp1 + z2 + z4,
            tmp2 + z2 + z3,
            tmp3 + z1 + z4,
        ],
    )
}

/// Dequantizes a block's coefficients, in natural order, by `quant` and
/// writes the 8 × 8 samples to `out`, rows `stride` apart. O(1).
pub(super) fn idct(coefficients: &[i16; 64], quant: &[u16; 64], out: &mut [u8], stride: usize) {
    let mut workspace = [0i32; 64];
    // Pass 1: columns, scaled up by 2^PASS1_BITS.
    for column in 0..8 {
        let input: [i64; 8] = std::array::from_fn(|row| {
            i64::from(coefficients[8 * row + column]) * i64::from(quant[8 * row + column])
        });
        if input[1..].iter().all(|&value| value == 0) {
            let dc = (input[0] << PASS1_BITS) as i32;
            for row in 0..8 {
                workspace[8 * row + column] = dc;
            }
            continue;
        }
        let ([tmp10, tmp11, tmp12, tmp13], [tmp0, tmp1, tmp2, tmp3]) = transform(input);
        let shift = CONST_BITS - PASS1_BITS;
        for (row, value) in [
            tmp10 + tmp3,
            tmp11 + tmp2,
            tmp12 + tmp1,
            tmp13 + tmp0,
            tmp13 - tmp0,
            tmp12 - tmp1,
            tmp11 - tmp2,
            tmp10 - tmp3,
        ]
        .into_iter()
        .enumerate()
        {
            workspace[8 * row + column] = descale(value, shift) as i32;
        }
    }
    // Pass 2: rows, descaled by 8 and 2^PASS1_BITS.
    for row in 0..8 {
        let input: [i64; 8] = std::array::from_fn(|column| i64::from(workspace[8 * row + column]));
        let line = &mut out[row * stride..row * stride + 8];
        if input[1..].iter().all(|&value| value == 0) {
            line.fill(range_limit(descale(input[0], PASS1_BITS + 3)));
            continue;
        }
        let ([tmp10, tmp11, tmp12, tmp13], [tmp0, tmp1, tmp2, tmp3]) = transform(input);
        let shift = CONST_BITS + PASS1_BITS + 3;
        for (sample, value) in line.iter_mut().zip([
            tmp10 + tmp3,
            tmp11 + tmp2,
            tmp12 + tmp1,
            tmp13 + tmp0,
            tmp13 - tmp0,
            tmp12 - tmp1,
            tmp11 - tmp2,
            tmp10 - tmp3,
        ]) {
            *sample = range_limit(descale(value, shift));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        idct(&coefficients, &[1; 64], &mut out, 8);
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
            idct(&coefficients, &quant, &mut out, 8);
            for (sample, exact) in out.iter().zip(reference(&coefficients, &quant)) {
                assert!(
                    (f64::from(*sample) - exact.clamp(0.0, 255.0)).abs() <= 1.0,
                    "{sample} vs {exact}"
                );
            }
        }
    }

    #[test]
    fn limits_the_range_as_libjpegs_table_does() {
        assert_eq!(range_limit(-128), 0);
        assert_eq!(range_limit(-129), 0);
        assert_eq!(range_limit(127), 255);
        assert_eq!(range_limit(300), 255);
        assert_eq!(range_limit(0), 128);
        // From −512 to 511 it clamps; beyond, the 10-bit mask wraps.
        assert_eq!(range_limit(-512), 0);
        assert_eq!(range_limit(511), 255);
        assert_eq!(range_limit(1024), 128);
        assert_eq!(range_limit(-600), 255);
    }
}

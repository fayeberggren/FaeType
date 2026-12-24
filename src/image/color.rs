//! Color conversions of decoded pixels: straight RGBA8 to the texture
//! form, and PNG's `gAMA` and `cHRM` transforms to sRGB.

use std::sync::OnceLock;

use super::pixels::{Block, Encode, Form, LANES};
use crate::simd::Kernel;

/// `v` clamped to 0 to 1, NaN as 0. O(1).
#[inline(always)]
pub(crate) fn fraction(v: f32) -> f32 {
    let v = if v > 0.0 { v } else { 0.0 };
    if v < 1.0 { v } else { 1.0 }
}

/// The sRGB transfer function's decoding to linear light, on 0 to 1.
pub fn srgb_decode(value: f64) -> f64 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear light sRGB-encoded, on 0 to 1.
pub fn srgb_encode(value: f64) -> f64 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

/// [`srgb_decode`], to within 6,2 × 10⁻⁷ of its value, and 1 at 1. O(1).
#[inline(always)]
pub(crate) fn decode(value: f32) -> f32 {
    // y^2,4 ÷ 1,055^2,4 is y² times a polynomial in y^¼.
    let y = value + 0.055;
    let curve = [
        -0.012_617_52,
        0.225_641_35,
        0.899_496_26,
        -0.338_327_77,
        0.128_706_59,
        -0.023_483_18,
    ];
    let curve = y * y * polynomial(y.sqrt().sqrt(), curve);
    if value <= 0.04045 {
        value * (1.0 / 12.92)
    } else {
        curve
    }
}

/// [`srgb_encode`], to within 4,8 × 10⁻⁷, and 1 at 1. O(1).
#[inline(always)]
pub(crate) fn encode(value: f32) -> f32 {
    // A polynomial in the value's ⅛ power.
    let curve = [
        -0.058_269_132,
        0.033_302_05,
        -0.163_995_64,
        0.910_733_64,
        0.312_001_53,
        -0.033_772_53,
    ];
    let curve = polynomial(value.sqrt().sqrt().sqrt(), curve);
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        curve
    }
}

/// The polynomial of `c`'s coefficients, from the constant up, at `t`. Those
/// of the curves are fitted for the least greatest error of all that give 1
/// where the curve does, in `f32`. O(1).
#[inline(always)]
fn polynomial(t: f32, c: [f32; 6]) -> f32 {
    ((((c[5] * t + c[4]) * t + c[3]) * t + c[2]) * t + c[1]) * t + c[0]
}

/// The decoding of every sRGB-encoded byte to linear light. O(256) once.
pub(crate) fn decode_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| srgb_decode(i as f64 / 255.0) as f32))
}

/// A value on 0 to 1 as the nearest 8-bit step.
pub(crate) fn to_byte(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// `PREMULTIPLIED[a][c]`: the sRGB-encoded byte c premultiplied by alpha a
/// in linear light, `encode(decode(c) × a)`. O(256²) once.
fn premultiplied() -> &'static [[u8; 256]; 256] {
    static TABLE: OnceLock<Box<[[u8; 256]; 256]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([[0; 256]; 256]);
        for (alpha, row) in table.iter_mut().enumerate() {
            for (color, entry) in row.iter_mut().enumerate() {
                let linear = srgb_decode(color as f64 / 255.0) * alpha as f64 / 255.0;
                *entry = to_byte(srgb_encode(linear));
            }
        }
        table
    })
}

/// Converts straight sRGB-encoded RGBA8 pixels to the texture form: color
/// premultiplied in linear light, then sRGB-encoded, with linear alpha.
/// O(pixels).
pub fn to_texture(pixels: &mut [u8]) {
    let table = premultiplied();
    for pixel in pixels.chunks_exact_mut(4) {
        let alpha = pixel[3];
        if alpha == 255 {
            continue;
        }
        let row = &table[alpha as usize];
        for channel in &mut pixel[..3] {
            *channel = row[*channel as usize];
        }
    }
}

/// A 3 × 3 matrix, by rows.
type Matrix = [[f64; 3]; 3];

/// O(1).
fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// O(1).
fn apply(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// The inverse, or `None` for a singular matrix. O(1).
fn invert(m: &Matrix) -> Option<Matrix> {
    let cofactor = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let determinant =
        m[0][0] * cofactor(0, 0) + m[0][1] * cofactor(0, 1) + m[0][2] * cofactor(0, 2);
    if determinant.abs() < 1e-12 {
        return None;
    }
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| cofactor(j, i) / determinant)
    }))
}

/// CIE XYZ of the chromaticity `(x, y)` at luminance 1.
fn xyz((x, y): (f64, f64)) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// The RGB-to-XYZ matrix of a white point and red, green, and blue
/// primaries, scaled so RGB white is the white point at luminance 1, or
/// `None` for degenerate chromaticities. O(1).
fn rgb_to_xyz(white: (f64, f64), primaries: [(f64, f64); 3]) -> Option<Matrix> {
    if [white]
        .iter()
        .chain(&primaries)
        .any(|&(x, y)| !(0.0..=1.0).contains(&x) || !(y > 0.0 && y <= 1.0))
    {
        return None;
    }
    let columns = primaries.map(xyz);
    let unscaled: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| columns[j][i]));
    let scale = apply(&invert(&unscaled)?, xyz(white));
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| unscaled[i][j] * scale[j])
    }))
}

/// sRGB's D65 white and BT.709 primaries.
const SRGB_WHITE: (f64, f64) = (0.3127, 0.3290);
const SRGB_PRIMARIES: [(f64, f64); 3] = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)];

/// The Bradford cone response matrix.
const BRADFORD: Matrix = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// The linear-light matrix from RGB with `white` and `primaries` to sRGB,
/// adapting the white point to D65 by Bradford, so white stays white; or
/// `None` for chromaticities that define no color space. O(1).
pub(super) fn chromaticity_matrix(white: (f64, f64), primaries: [(f64, f64); 3]) -> Option<Matrix> {
    let source = rgb_to_xyz(white, primaries)?;
    let destination = invert(&rgb_to_xyz(SRGB_WHITE, SRGB_PRIMARIES)?)?;
    let from = apply(&BRADFORD, xyz(white));
    let to = apply(&BRADFORD, xyz(SRGB_WHITE));
    let gain: Matrix = std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { to[i] / from[i] } else { 0.0 })
    });
    let adapt = multiply(&invert(&BRADFORD)?, &multiply(&gain, &BRADFORD));
    Some(multiply(&destination, &multiply(&adapt, &source)))
}

/// A PNG's conversion from its samples to sRGB-encoded output: decoding
/// each 8-bit sample to linear light by its `gAMA` exponent, or the sRGB
/// curve without one, then its `cHRM` primaries' matrix, then sRGB
/// encoding.
pub(super) struct Conversion {
    linear: [f64; 256],
    /// `None` when the matrix is the identity, so each sample converts on
    /// its own through `table`.
    matrix: Option<Matrix>,
    table: [u8; 256],
}

impl Conversion {
    /// The conversion for a file gamma (`gAMA` ÷ 100.000: the exponent
    /// that encodes linear light as samples) and a linear-light matrix.
    /// O(256).
    pub(super) fn new(gamma: Option<f64>, matrix: Option<Matrix>) -> Self {
        let linear: [f64; 256] = std::array::from_fn(|sample| {
            let value = sample as f64 / 255.0;
            match gamma {
                Some(gamma) => value.powf(1.0 / gamma),
                None => srgb_decode(value),
            }
        });
        let identity = matrix.is_none_or(|m| {
            (0..3).all(|i| (0..3).all(|j| (m[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-4))
        });
        Conversion {
            linear,
            matrix: if identity { None } else { matrix },
            table: linear.map(|value| to_byte(srgb_encode(value))),
        }
    }

    /// Converts straight RGBA8 pixels in place, alpha unchanged; `gray`
    /// pixels skip the matrix, which keeps gray gray. O(pixels).
    pub(super) fn apply(&self, pixels: &mut [u8], gray: bool) {
        match self.matrix {
            Some(matrix) if !gray => {
                for pixels in pixels.chunks_mut(4 * LANES) {
                    let mut block = Block::splat([1.0; 4]);
                    for (i, pixel) in pixels.chunks_exact(4).enumerate() {
                        let rgb = [0, 1, 2].map(|i| self.linear[pixel[i] as usize]);
                        let [r, g, b] = apply(&matrix, rgb).map(|v| v as f32);
                        block.set(i, [r, g, b, 1.0]);
                    }
                    let mut out = [0; 4 * LANES];
                    Kernel::chosen().run(Encode {
                        row: &[block],
                        above: None,
                        skip: 0,
                        form: Form::Linear,
                        out: &mut out,
                    });
                    for (pixel, out) in pixels.chunks_exact_mut(4).zip(out.chunks_exact(4)) {
                        pixel[..3].copy_from_slice(&out[..3]);
                    }
                }
            }
            _ => {
                for pixel in pixels.chunks_exact_mut(4) {
                    for channel in &mut pixel[..3] {
                        *channel = self.table[*channel as usize];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premultiplies_in_linear_light() {
        let mut pixels = [
            255, 128, 0, 255, 255, 128, 0, 128, 200, 100, 50, 0, 188, 188, 188, 64,
        ];
        to_texture(&mut pixels);
        // Opaque pixels keep their color, transparent ones lose it; half
        // alpha halves linear light: 255 → 0,5 linear → 188 encoded.
        assert_eq!(pixels[..4], [255, 128, 0, 255]);
        let half = |c: f64| to_byte(srgb_encode(srgb_decode(c / 255.0) * 128.0 / 255.0));
        assert_eq!(pixels[4..8], [188, half(128.0), 0, 128]);
        assert_eq!(half(255.0), 188);
        assert_eq!(pixels[8..12], [0, 0, 0, 0]);
        let quarter = to_byte(srgb_encode(srgb_decode(188.0 / 255.0) * 64.0 / 255.0));
        assert_eq!(pixels[12..], [quarter, quarter, quarter, 64]);
    }

    #[test]
    fn single_precision_follows_the_curve() {
        for bits in (0..=1.0f32.to_bits())
            .step_by(997)
            .chain([1.0f32.to_bits()])
        {
            let value = f32::from_bits(bits);
            let (light, step) = (srgb_decode(value.into()), srgb_encode(value.into()));
            assert!(
                (f64::from(decode(value)) - light).abs() <= 6.2e-7 * light + 1e-40,
                "{value}"
            );
            assert!((f64::from(encode(value)) - step).abs() <= 4.8e-7, "{value}");
        }
        assert_eq!((decode(1.0), encode(1.0)), (1.0, 1.0));
    }

    #[test]
    fn encodes_and_decodes_srgb_as_inverses() {
        for step in 0..=255 {
            let value = step as f64 / 255.0;
            assert!((srgb_decode(srgb_encode(value)) - value).abs() < 1e-12);
        }
        assert_eq!(to_byte(srgb_encode(0.5)), 188);
        assert_eq!(to_byte(srgb_decode(0.5)), 55);
    }

    #[test]
    fn maps_adobe_rgb_to_srgb_by_its_known_matrix() {
        // Adobe RGB (1998) shares D65 with sRGB, so no adaptation applies;
        // the expected values are the exact rational result from the
        // chromaticities.
        let m = chromaticity_matrix((0.3127, 0.3290), [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)])
            .unwrap();
        let expected = [
            [1.398_355_744, -0.398_355_744, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.042_928_989, 1.042_928_989],
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert!((m[i][j] - expected[i][j]).abs() < 1e-8, "{m:?}");
            }
        }
        // sRGB's own chromaticities give the identity.
        let m = chromaticity_matrix(SRGB_WHITE, SRGB_PRIMARIES).unwrap();
        assert!(
            (0..3).all(|i| (0..3).all(|j| (m[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9))
        );
    }

    #[test]
    fn adapts_another_white_point_to_d65() {
        // sRGB primaries with D50 white: RGB white still maps to white.
        let m = chromaticity_matrix((0.3457, 0.3585), SRGB_PRIMARIES).unwrap();
        for value in apply(&m, [1.0, 1.0, 1.0]) {
            assert!((value - 1.0).abs() < 1e-9);
        }
        assert!(chromaticity_matrix((0.3, 0.0), SRGB_PRIMARIES).is_none());
        assert!(chromaticity_matrix(SRGB_WHITE, [(0.3, 0.3); 3]).is_none());
    }

    #[test]
    fn converts_samples_by_the_file_gamma() {
        // gAMA 1,0: samples are linear light.
        let conversion = Conversion::new(Some(1.0), None);
        let mut pixels = [0, 128, 255, 7];
        conversion.apply(&mut pixels, false);
        assert_eq!(pixels, [0, to_byte(srgb_encode(128.0 / 255.0)), 255, 7]);
        // gAMA 0,45455 decodes by the power 2,2.
        let conversion = Conversion::new(Some(0.454_55), None);
        let mut pixels = [128, 128, 128, 255];
        conversion.apply(&mut pixels, true);
        assert_eq!(
            pixels[0],
            to_byte(srgb_encode((128.0f64 / 255.0).powf(1.0 / 0.454_55)))
        );
    }
}

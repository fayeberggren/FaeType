//! Color conversions of decoded pixels: straight RGBA8 to the texture
//! form, and PNG's `gAMA` and `cHRM` transforms to sRGB.

use super::pixels::{Block, Encode, Form, LANES};
use crate::simd::Kernel;
#[cfg(target_arch = "x86_64")]
use crate::simd::Level;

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

/// [`srgb_decode`] for every 8-bit sample in `.rodata` (no heap or cold init).
#[allow(clippy::excessive_precision)]
pub(crate) const DECODE_F32: [f32; 256] = [
    0.0,
    0.0003035269910469651,
    0.0006070539820939302,
    0.0009105809731408954,
    0.0012141079641878605,
    0.0015176349552348256,
    0.0018211619462817907,
    0.002124688820913434,
    0.002428215928375721,
    0.0027317428030073643,
    0.0030352699104696512,
    0.0033465358428657055,
    0.0036765073891729116,
    0.004024717025458813,
    0.0043914420530200005,
    0.004776953253895044,
    0.005181516520678997,
    0.005605391692370176,
    0.006048833020031452,
    0.006512090563774109,
    0.006995410192757845,
    0.007499032188206911,
    0.00802319310605526,
    0.008568125776946545,
    0.009134058840572834,
    0.009721217676997185,
    0.01032982300966978,
    0.010960093699395657,
    0.011612244881689548,
    0.012286487966775894,
    0.012983032502233982,
    0.013702083379030228,
    0.014443843625485897,
    0.015208514407277107,
    0.01599629409611225,
    0.016807375475764275,
    0.017641954123973846,
    0.01850022003054619,
    0.019382361322641373,
    0.020288562402129173,
    0.021219009533524513,
    0.022173885256052017,
    0.023153366521000862,
    0.024157632142305374,
    0.02518685907125473,
    0.026241222396492958,
    0.027320891618728638,
    0.028426039963960648,
    0.02955683507025242,
    0.03071344457566738,
    0.03189603239297867,
    0.03310476616024971,
    0.03433980792760849,
    0.03560131415724754,
    0.03688944876194,
    0.0382043719291687,
    0.039546236395835876,
    0.040915198624134064,
    0.0423114113509655,
    0.04373503103852272,
    0.045186202973127365,
    0.04666508734226227,
    0.04817182570695877,
    0.04970656707882881,
    0.05126945674419403,
    0.052860647439956665,
    0.05448027700185776,
    0.05612849071621895,
    0.05780543014407158,
    0.05951123684644699,
    0.061246052384376526,
    0.06301001459360123,
    0.06480326503515244,
    0.0666259378194809,
    0.06847816705703735,
    0.07036009430885315,
    0.07227185368537903,
    0.07421357184648514,
    0.07618538290262222,
    0.07818742096424103,
    0.0802198201417923,
    0.08228270709514618,
    0.08437620848417282,
    0.08650045841932297,
    0.08865558356046677,
    0.09084171056747437,
    0.09305896610021591,
    0.09530746936798096,
    0.09758734703063965,
    0.09989872574806213,
    0.10224173218011856,
    0.10461648553609848,
    0.10702310502529144,
    0.109461709856987,
    0.1119324266910553,
    0.11443537473678589,
    0.11697066575288773,
    0.11953842639923096,
    0.12213877588510513,
    0.12477181851863861,
    0.12743768095970154,
    0.13013647496700287,
    0.13286831974983215,
    0.13563333451747894,
    0.1384316086769104,
    0.14126329123973846,
    0.1441284716129303,
    0.14702726900577545,
    0.14995978772640228,
    0.15292614698410034,
    0.15592646598815918,
    0.15896083414554596,
    0.16202937066555023,
    0.16513219475746155,
    0.16826939582824707,
    0.17144110798835754,
    0.17464740574359894,
    0.177888423204422,
    0.18116424977779388,
    0.18447498977184296,
    0.18782077729701996,
    0.19120168685913086,
    0.1946178376674652,
    0.19806931912899017,
    0.2015562504529953,
    0.20507873594760895,
    0.20863686501979828,
    0.21223075687885284,
    0.2158605009317398,
    0.21952620148658752,
    0.22322796285152435,
    0.22696587443351746,
    0.23074005544185638,
    0.2345505803823471,
    0.23839756846427917,
    0.24228112399578094,
    0.2462013214826584,
    0.25015828013420105,
    0.2541520893573761,
    0.2581828534603119,
    0.2622506618499756,
    0.26635560393333435,
    0.27049779891967773,
    0.2746773064136505,
    0.2788942754268646,
    0.28314873576164246,
    0.28744083642959595,
    0.2917706370353699,
    0.2961382567882538,
    0.30054378509521484,
    0.3049873113632202,
    0.30946892499923706,
    0.31398871541023254,
    0.31854677200317383,
    0.32314321398735046,
    0.3277781009674072,
    0.3324515223503113,
    0.33716362714767456,
    0.34191441535949707,
    0.34670406579971313,
    0.35153260827064514,
    0.35640013217926025,
    0.3613067865371704,
    0.366252601146698,
    0.37123769521713257,
    0.3762621283531189,
    0.38132601976394653,
    0.38642942905426025,
    0.3915724754333496,
    0.3967552185058594,
    0.4019777774810791,
    0.40724021196365356,
    0.4125426113605499,
    0.41788506507873535,
    0.423267662525177,
    0.42869049310684204,
    0.43415364623069763,
    0.43965718150138855,
    0.44520118832588196,
    0.4507857859134674,
    0.4564110338687897,
    0.46207699179649353,
    0.4677838087081909,
    0.47353148460388184,
    0.4793201684951782,
    0.48514994978904724,
    0.4910208582878113,
    0.4969329833984375,
    0.5028864741325378,
    0.5088813304901123,
    0.5149176716804504,
    0.520995557308197,
    0.5271151065826416,
    0.533276379108429,
    0.5394794940948486,
    0.5457244515419006,
    0.5520114302635193,
    0.5583403706550598,
    0.5647115111351013,
    0.5711248517036438,
    0.577580451965332,
    0.5840784311294556,
    0.5906188488006592,
    0.5972017645835876,
    0.6038273572921753,
    0.6104955673217773,
    0.6172065734863281,
    0.6239603757858276,
    0.6307571530342102,
    0.637596845626831,
    0.6444796919822693,
    0.6514056324958801,
    0.6583748459815979,
    0.6653872728347778,
    0.672443151473999,
    0.6795424818992615,
    0.68668532371521,
    0.6938717365264893,
    0.7011018991470337,
    0.7083757519721985,
    0.715693473815918,
    0.7230551242828369,
    0.7304607629776001,
    0.7379103899002075,
    0.7454041838645935,
    0.7529422044754028,
    0.7605245113372803,
    0.7681511640548706,
    0.7758222222328186,
    0.7835378050804138,
    0.7912979125976562,
    0.7991027235984802,
    0.8069522380828857,
    0.8148465752601624,
    0.8227857351303101,
    0.8307698965072632,
    0.838798999786377,
    0.8468732237815857,
    0.8549926280975342,
    0.8631572127342224,
    0.8713670969009399,
    0.8796223998069763,
    0.8879231214523315,
    0.8962693810462952,
    0.9046611785888672,
    0.9130986332893372,
    0.9215818643569946,
    0.9301108717918396,
    0.9386857151985168,
    0.9473065137863159,
    0.9559733271598816,
    0.9646862745285034,
    0.9734452962875366,
    0.9822505712509155,
    0.9911020994186401,
    1.0,
];

/// [`srgb_decode`] for every 8-bit sample scaled to 0..=65535 in `.rodata`.
pub(crate) const DECODE_U16: [u16; 256] = [
    0, 20, 40, 60, 80, 99, 119, 139, 159, 179, 199, 219, 241, 264, 288, 313, 340, 367, 396, 427,
    458, 491, 526, 562, 599, 637, 677, 718, 761, 805, 851, 898, 947, 997, 1048, 1101, 1156, 1212,
    1270, 1330, 1391, 1453, 1517, 1583, 1651, 1720, 1790, 1863, 1937, 2013, 2090, 2170, 2250, 2333,
    2418, 2504, 2592, 2681, 2773, 2866, 2961, 3058, 3157, 3258, 3360, 3464, 3570, 3678, 3788, 3900,
    4014, 4129, 4247, 4366, 4488, 4611, 4736, 4864, 4993, 5124, 5257, 5392, 5530, 5669, 5810, 5953,
    6099, 6246, 6395, 6547, 6700, 6856, 7014, 7174, 7335, 7500, 7666, 7834, 8004, 8177, 8352, 8528,
    8708, 8889, 9072, 9258, 9445, 9635, 9828, 10022, 10219, 10417, 10619, 10822, 11028, 11235,
    11446, 11658, 11873, 12090, 12309, 12530, 12754, 12980, 13209, 13440, 13673, 13909, 14146,
    14387, 14629, 14874, 15122, 15371, 15623, 15878, 16135, 16394, 16656, 16920, 17187, 17456,
    17727, 18001, 18277, 18556, 18837, 19121, 19407, 19696, 19987, 20281, 20577, 20876, 21177,
    21481, 21787, 22096, 22407, 22721, 23038, 23357, 23678, 24002, 24329, 24658, 24990, 25325,
    25662, 26001, 26344, 26688, 27036, 27386, 27739, 28094, 28452, 28813, 29176, 29542, 29911,
    30282, 30656, 31033, 31412, 31794, 32179, 32567, 32957, 33350, 33745, 34143, 34544, 34948,
    35355, 35764, 36176, 36591, 37008, 37429, 37852, 38278, 38706, 39138, 39572, 40009, 40449,
    40891, 41337, 41785, 42236, 42690, 43147, 43606, 44069, 44534, 45002, 45473, 45947, 46423,
    46903, 47385, 47871, 48359, 48850, 49344, 49841, 50341, 50844, 51349, 51858, 52369, 52884,
    53401, 53921, 54445, 54971, 55500, 56032, 56567, 57105, 57646, 58190, 58737, 59287, 59840,
    60396, 60955, 61517, 62082, 62650, 63221, 63795, 64372, 64952, 65535,
];

/// The decoding of every sRGB-encoded byte to linear light. O(1).
pub(crate) fn decode_table() -> &'static [f32; 256] {
    &DECODE_F32
}

/// A value on 0 to 1 as the nearest 8-bit step.
pub(crate) fn to_byte(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Margin around a half-step boundary beyond which the `f32` sRGB polynomial
/// matches exact `f64` premultiplication.
const PREMUL_NEAR: f32 = 1.0 / 2048.0;

/// Exact `f64` sRGB premultiplication of channel byte `c` by alpha byte `a`. O(1).
#[cold]
#[inline(never)]
fn premul_exact(c: u8, a: u8) -> u8 {
    let linear = srgb_decode(f64::from(c) / 255.0) * f64::from(a) / 255.0;
    to_byte(srgb_encode(linear))
}

/// Premultiplies one channel byte `c` by alpha byte `a` using `DECODE_F32` and
/// the `f32` polynomial, resolving half-step ties in `f64`. O(1).
#[inline(always)]
fn premul_scalar(c: u8, a: u8) -> u8 {
    let x = DECODE_F32[usize::from(c)] * (f32::from(a) * (1.0 / 255.0));
    let step = encode(x) * 255.0;
    let rounded = (step + 0.5) as u32;
    if (step - rounded as f32).abs() > 0.5 - PREMUL_NEAR {
        return premul_exact(c, a);
    }
    rounded as u8
}

/// Converts straight sRGB-encoded RGBA8 pixels to the texture form using the
/// portable scalar path (zero heap allocation). O(pixels).
fn to_texture_scalar(pixels: &mut [u8]) {
    for pixel in pixels.chunks_exact_mut(4) {
        let a = pixel[3];
        if a == 255 {
            continue;
        }
        if a == 0 {
            pixel.fill(0);
            continue;
        }
        pixel[0] = premul_scalar(pixel[0], a);
        pixel[1] = premul_scalar(pixel[1], a);
        pixel[2] = premul_scalar(pixel[2], a);
    }
}

/// Converts straight sRGB-encoded RGBA8 pixels to the texture form using AVX2
/// with 8-pixel opaque/transparent skipping and exact `f64` tie-breaking.
/// O(pixels).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn to_texture_avx2(pixels: &mut [u8]) {
    use std::arch::x86_64::*;

    let c5 = _mm256_set1_ps(-0.033_772_53);
    let c4 = _mm256_set1_ps(0.312_001_53);
    let c3 = _mm256_set1_ps(0.910_733_64);
    let c2 = _mm256_set1_ps(-0.163_995_64);
    let c1 = _mm256_set1_ps(0.033_302_05);
    let c0 = _mm256_set1_ps(-0.058_269_132);
    let c_lin = _mm256_set1_ps(12.92);
    let c_thresh = _mm256_set1_ps(0.003_130_8);
    let c_255 = _mm256_set1_ps(255.0);
    let c_half = _mm256_set1_ps(0.5);
    let c_abs = _mm256_set1_ps(-0.0);
    let c_close = _mm256_set1_ps(0.5 - PREMUL_NEAR);

    macro_rules! enc8 {
        ($vals:expr) => {{
            // SAFETY: `$vals` is 8 readable `f32`s and this function has AVX2.
            let x = unsafe { _mm256_loadu_ps($vals.as_ptr()) };
            let t = _mm256_sqrt_ps(_mm256_sqrt_ps(_mm256_sqrt_ps(x)));
            let p = _mm256_add_ps(_mm256_mul_ps(c5, t), c4);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c3);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c2);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c1);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c0);
            let lin = _mm256_mul_ps(x, c_lin);
            let mask = _mm256_cmp_ps::<_CMP_LE_OQ>(x, c_thresh);
            let srgb = _mm256_blendv_ps(p, lin, mask);
            let step = _mm256_mul_ps(srgb, c_255);
            let rounded = _mm256_cvttps_epi32(_mm256_add_ps(step, c_half));
            let dist = _mm256_andnot_ps(c_abs, _mm256_sub_ps(step, _mm256_cvtepi32_ps(rounded)));
            let close = _mm256_cmp_ps::<_CMP_GT_OQ>(dist, c_close);
            let mut out = [0i32; 8];
            // SAFETY: `out` is 32 writable bytes.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), rounded) };
            (out, _mm256_movemask_ps(close))
        }};
    }

    let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
    let zero = _mm256_setzero_si256();
    let (chunks, rest) = pixels.as_chunks_mut::<32>();
    for chunk in chunks {
        // SAFETY: `chunk` is 32 readable/writable bytes.
        let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
        let a = _mm256_and_si256(v, alpha_mask);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi32(a, alpha_mask)) == -1 {
            continue;
        }
        if _mm256_testz_si256(a, a) != 0 {
            // SAFETY: `chunk` is 32 writable bytes.
            unsafe { _mm256_storeu_si256(chunk.as_mut_ptr().cast(), zero) };
            continue;
        }
        let mut r = [0.0f32; 8];
        let mut g = [0.0f32; 8];
        let mut b = [0.0f32; 8];
        let mut am = [0u8; 8];
        for i in 0..8 {
            let px = &chunk[4 * i..4 * i + 4];
            am[i] = px[3];
            let af = f32::from(px[3]) * (1.0 / 255.0);
            r[i] = DECODE_F32[usize::from(px[0])] * af;
            g[i] = DECODE_F32[usize::from(px[1])] * af;
            b[i] = DECODE_F32[usize::from(px[2])] * af;
        }
        let (rb, rclose) = enc8!(r);
        let (gb, gclose) = enc8!(g);
        let (bb, bclose) = enc8!(b);
        let any_close = rclose | gclose | bclose;
        for i in 0..8 {
            let alpha = am[i];
            if alpha == 255 {
                continue;
            }
            if alpha == 0 {
                chunk[4 * i..4 * i + 4].fill(0);
            } else if any_close & (1 << i) != 0 {
                let px = &mut chunk[4 * i..4 * i + 4];
                px[0] = if rclose & (1 << i) != 0 {
                    premul_exact(px[0], alpha)
                } else {
                    rb[i] as u8
                };
                px[1] = if gclose & (1 << i) != 0 {
                    premul_exact(px[1], alpha)
                } else {
                    gb[i] as u8
                };
                px[2] = if bclose & (1 << i) != 0 {
                    premul_exact(px[2], alpha)
                } else {
                    bb[i] as u8
                };
            } else {
                chunk[4 * i] = rb[i] as u8;
                chunk[4 * i + 1] = gb[i] as u8;
                chunk[4 * i + 2] = bb[i] as u8;
            }
        }
    }
    to_texture_scalar(rest);
}

/// Converts straight sRGB-encoded RGBA8 pixels to the texture form: color
/// premultiplied in linear light, then sRGB-encoded, with linear alpha.
/// Zero heap allocation and zero cold table init. O(pixels).
pub fn to_texture(pixels: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if Kernel::chosen().level() == Level::Avx2 {
        // SAFETY: `Kernel::chosen()` only reports `Level::Avx2` on AVX2 CPUs.
        return unsafe { to_texture_avx2(pixels) };
    }
    to_texture_scalar(pixels);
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
    fn to_texture_matches_f64_for_all_pairs() {
        let mut expected = Vec::with_capacity(256 * 256 * 4);
        let mut input = Vec::with_capacity(256 * 256 * 4);
        for a in 0..=255u8 {
            for c in 0..=255u8 {
                let linear = srgb_decode(f64::from(c) / 255.0) * f64::from(a) / 255.0;
                let p = to_byte(srgb_encode(linear));
                expected.extend_from_slice(&[p, p, p, a]);
                input.extend_from_slice(&[c, c, c, a]);
            }
        }
        let mut got = input.clone();
        to_texture(&mut got);
        assert_eq!(got, expected, "dispatched to_texture mismatch");

        let mut got_scalar = input;
        to_texture_scalar(&mut got_scalar);
        assert_eq!(got_scalar, expected, "scalar to_texture mismatch");

        // Verify tail handling (< 8 pixels) matches too.
        let mut tail_in = [
            255u8, 128, 0, 127, 200, 100, 50, 0, 188, 188, 188, 255, 73, 19, 251, 3, 255, 0, 12,
            254,
        ];
        let mut tail_scalar = tail_in;
        to_texture(&mut tail_in);
        to_texture_scalar(&mut tail_scalar);
        assert_eq!(tail_in, tail_scalar);
    }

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

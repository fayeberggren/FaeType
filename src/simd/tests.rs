use super::*;

/// A xorshift generator.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// A value on −`bound` to `bound`.
    fn signed(&mut self, bound: i32) -> i32 {
        (self.below(2 * bound as u64 + 1) as i64 - i64::from(bound)) as i32
    }
}

#[test]
fn supports_the_scalar_kernel_first_and_chooses_the_widest() {
    let supported = Kernel::supported();
    assert_eq!(supported[0].name(), "scalar");
    assert_eq!(Some(&Kernel::chosen()), supported.last());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        assert_eq!(Kernel::chosen().name(), "avx2");
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    assert_eq!(Kernel::chosen().name(), "neon");
}

#[test]
fn keeps_the_chosen_kernel_once_chosen() {
    let first = Kernel::chosen();
    for kernel in Kernel::supported() {
        assert!(!kernel.choose());
        assert_eq!(Kernel::chosen(), first);
    }
}

#[test]
fn round_pack_f64x2_matches_scalar_reference() {
    let limit = f64::from(1i32 << 30);
    let edges = [
        -limit,
        -limit + 0.5,
        -limit + 1.5,
        -3.5,
        -2.5,
        -1.5,
        -0.5,
        -0.500_000_000_000_000_1,
        -0.499_999_999_999_999_94,
        -0.0,
        0.0,
        0.499_999_999_999_999_94,
        0.5,
        0.500_000_000_000_000_1,
        1.5,
        2.5,
        3.5,
        limit - 1.5,
        limit - 0.5,
        limit,
    ];
    for &x in &edges {
        for &y in &edges {
            assert_eq!(
                round_pack_f64x2([x, y]),
                round_pack_f64x2_scalar([x, y]),
                "round_pack_f64x2 mismatch on [{x}, {y}]"
            );
        }
    }
    let mut random = Random(0x243f_6a88_85a3_08d3);
    for _ in 0..10_000 {
        let mut coord = || {
            let whole = f64::from(random.signed((1 << 30) - 1));
            let frac = (random.below(16) as f64 - 8.0) / 8.0;
            (whole + frac).clamp(-limit, limit)
        };
        let pair = [coord(), coord()];
        assert_eq!(
            round_pack_f64x2(pair),
            round_pack_f64x2_scalar(pair),
            "round_pack_f64x2 mismatch on {pair:?}"
        );
    }
}

/// The build's form of [`cff_decode_1b_8`], and on x86-64 each the CPU
/// runs, match the scalar reference on every byte value `0..=255` in every
/// lane `0..8`, on full 8-byte runs, and on fuzzed 8-byte sequences.
#[test]
fn cff_decode_1b_8_matches_scalar_reference() {
    type Form = fn(&[u8; 8], &mut [f32; 8]) -> usize;
    #[allow(unused_mut)]
    let mut forms: Vec<(&str, Form)> = vec![("the build's", cff_decode_1b_8)];
    #[cfg(target_arch = "x86_64")]
    for kernel in Kernel::supported() {
        match kernel.0 {
            // SAFETY: the CPU runs the kernels it supports.
            Level::Sse42 => forms.push(("sse4.2", |src, dst| unsafe {
                x86::cff_decode_1b_8_sse42(src, dst)
            })),
            // SAFETY: as above.
            Level::Avx2 => forms.push(("avx2", |src, dst| unsafe {
                x86::cff_decode_1b_8_avx2(src, dst)
            })),
            Level::Scalar => {}
        }
    }
    let check_one = |src: &[u8; 8]| {
        let mut expected = [f32::NAN; 8];
        let n_exp = cff_decode_1b_8_scalar(src, &mut expected);
        for (name, form) in &forms {
            let mut got = [f32::NAN; 8];
            let n_got = form(src, &mut got);
            assert_eq!(n_got, n_exp, "{name}: count mismatch on {src:?}");
            for i in 0..n_exp {
                assert_eq!(
                    got[i].to_bits(),
                    expected[i].to_bits(),
                    "{name}: lane {i} mismatch on {src:?}"
                );
            }
        }
    };
    for lane in 0..8 {
        for byte in 0..=255u8 {
            let mut buf = [32, 139, 246, 100, 200, 33, 245, 138];
            buf[lane] = byte;
            check_one(&buf);
        }
    }
    let mut random = Random(0x1319_8a2e_0370_7344);
    for _ in 0..10_000 {
        let mut buf = [0u8; 8];
        let valid_prefix = random.below(9) as usize;
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = if i < valid_prefix {
                32 + random.below(215) as u8
            } else {
                random.next() as u8
            };
        }
        check_one(&buf);
    }
}

/// The build's form of [`glyf_points`], and on x86-64 each the CPU
/// supports, against the scalar reference: random flags of 1 to 70 points,
/// and streams of random bytes or of the extremes of a word, which end
/// anywhere.
#[test]
fn glyf_points_matches_scalar_reference() {
    type Form = fn(&[u8], &[u8], u32, i32, &mut [[f32; 2]]) -> (u32, u32);
    #[allow(unused_mut)]
    let mut forms: Vec<(&str, Form)> = vec![("the build's", |flags, bytes, at, start, points| {
        glyf_points(flags, bytes, at, start, points)
    })];
    #[cfg(target_arch = "x86_64")]
    for kernel in Kernel::supported() {
        match kernel.0 {
            // SAFETY: the CPU runs the kernels it supports.
            Level::Sse42 => forms.push(("sse4.2", |flags, bytes, at, start, points| unsafe {
                x86::glyf_points_sse42(flags, bytes, at, start, points)
            })),
            // SAFETY: as above.
            Level::Avx2 => forms.push(("avx2", |flags, bytes, at, start, points| unsafe {
                x86::glyf_points_avx2(flags, bytes, at, start, points)
            })),
            Level::Scalar => {}
        }
    }
    let bits = |points: &[[f32; 2]]| -> Vec<[u32; 2]> {
        points.iter().map(|point| point.map(f32::to_bits)).collect()
    };
    let mut random = Random(0x4528_21e6_38d0_1377);
    for count in 1..=70usize {
        for round in 0..200 {
            let mut flags: Vec<u8> = (0..count).map(|_| random.next() as u8).collect();
            flags.resize(count.next_multiple_of(GLYF_FLAGS), 0x30);
            let at = random.below(20) as u32;
            // No delta takes more than 2 bytes.
            let len = random.below(u64::from(at) + 4 * count as u64 + 20) as usize;
            let bytes: Vec<u8> = (0..len)
                .map(|_| match round % 2 {
                    0 => random.next() as u8,
                    _ => [0, 0x7f, 0x80, 0xff][random.below(4) as usize],
                })
                .collect();
            let start = [0, -300, 70_000, i32::MAX][random.below(4) as usize];
            let room = count.next_multiple_of(GLYF_POINTS);
            let mut expected = vec![[f32::NAN; 2]; room];
            let read = glyf_points_scalar(&flags, &bytes, at, start, &mut expected);
            for (name, form) in &forms {
                let mut points = vec![[f32::NAN; 2]; room];
                let got = form(&flags, &bytes, at, start, &mut points);
                let case = || format!("{name}: {flags:?} {bytes:?} at {at}, from {start}");
                assert_eq!(got, read, "{}", case());
                assert_eq!(bits(&points), bits(&expected), "{}", case());
            }
        }
    }
}

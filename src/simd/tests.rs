use super::*;
use crate::face::{FaceInstance, Scratch};
use crate::flatten::Polygons;
use crate::raster::{FULL, FillRule, Line, RasterBatch, UNIT, Walk, accumulate};
use crate::test_fonts;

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

/// A job of `width` × `height` pixels without lines or walks.
fn job(width: u32, height: u32, rule: FillRule, supersample: bool, winding: i32) -> Job {
    Job {
        width,
        height,
        rule,
        supersample,
        winding,
        lines: 0..0,
        walks: 0..0,
        cells: 0,
        coverage: 0,
        sequence: 0,
    }
}

/// Every kernel's resolve of `job`'s `cells` into rows `stride` bytes
/// apart from byte `offset` of a marked buffer, against the reference's,
/// the bytes around and between the rows included; and its clearing
/// resolve of a copy of them, with cells past the job's, which must give
/// the same bytes, leave the job's cells 0, and leave the cells past them
/// as they were. O(k × (p + b)) for k kernels, p raster pixels, and b
/// buffer bytes.
fn check(job: &Job, cells: &[i32], stride: usize, offset: usize) {
    let len = offset + (job.height as usize - 1) * stride + job.width as usize + 7;
    let mut expected = vec![0xa5; len];
    raster::resolve(job, cells, &mut expected[offset..], stride);
    let count = job.stride() as usize * job.rows() as usize;
    for kernel in Kernel::supported() {
        let mut out = vec![0xa5; len];
        kernel.resolve(job, cells, &mut out[offset..], stride);
        assert!(
            out == expected,
            "the {} kernel differs on {job:?}, stride {stride}",
            kernel.name()
        );
        let mut cleared = cells[..count].to_vec();
        cleared.extend([7; 9]);
        let mut out = vec![0xa5; len];
        kernel.resolve_clearing(job, &mut cleared, &mut out[offset..], stride);
        assert!(
            out == expected,
            "the {} kernel's clearing resolve differs on {job:?}, stride {stride}",
            kernel.name()
        );
        assert!(
            cleared[..count].iter().all(|&cell| cell == 0) && cleared[count..] == [7; 9],
            "the {} kernel's clearing resolve leaves {job:?}'s cells",
            kernel.name()
        );
    }
}

#[test]
fn supports_the_scalar_reference_first_and_chooses_the_widest() {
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
fn matches_the_reference_on_fuzzed_cells() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for _ in 0..4000 {
        // Widths shorter than a vector, between, and longer, so every
        // remainder of 4 and 8 pixels ends a row.
        let width = if random.below(8) == 0 {
            1 + random.below(300)
        } else {
            1 + random.below(70)
        } as u32;
        let height = 1 + random.below(5) as u32;
        let rule = [FillRule::NonZero, FillRule::EvenOdd][random.below(2) as usize];
        let supersample = random.below(2) == 0;
        let job = job(width, height, rule, supersample, random.signed(3));
        // Magnitudes within 2²⁰ keep every sum of a 1.200-cell subrow,
        // from a winding of at most 3, within 32 bits, as accumulation's
        // are, so the reference does not overflow.
        let bound = [FULL / 2, 2 * FULL, 1 << 20][random.below(3) as usize];
        let sparse = random.below(2) == 0;
        let start = random.below(8) as usize;
        let count = job.stride() as usize * job.rows() as usize;
        let mut cells = vec![0; start + count];
        for cell in &mut cells[start..] {
            *cell = if sparse && random.below(4) != 0 {
                0
            } else if sparse && random.below(2) == 0 {
                random.signed(3) * FULL
            } else {
                random.signed(bound)
            };
        }
        let stride = width as usize + random.below(9) as usize;
        check(&job, &cells[start..], stride, random.below(16) as usize);
    }
}

/// Jobs as strips are, 16 rows of whole steps of 16 cells each, their
/// rows filling `out` without gaps, from gap windings: the SIMD kernels'
/// whole-step loops, which the clearing resolve sets each step's halves to
/// 0 in.
#[test]
fn matches_the_reference_on_fuzzed_strip_jobs() {
    let mut random = Random(0x5851_f42d_4c95_7f2d);
    for _ in 0..3000 {
        let width = 16 * (1 + random.below(4)) as u32;
        let rule = [FillRule::NonZero, FillRule::EvenOdd][random.below(2) as usize];
        let job = job(width, 16, rule, false, random.signed(3));
        let count = job.stride() as usize * job.rows() as usize;
        // Mostly 0, as a strip's cells are, so whole halves of steps are.
        let cells: Vec<i32> = (0..count)
            .map(|_| match random.below(16) {
                0 => random.signed(2 * FULL),
                1 => random.signed(3) * FULL,
                _ => 0,
            })
            .collect();
        check(&job, &cells, width as usize, 0);
    }
}

/// Sums past 32 bits, `i32::MIN` among them, and rows that overlap or
/// coincide, where the reference wraps and lets a later row overwrite an
/// earlier one, and every kernel must do the same.
#[test]
fn wraps_and_overwrites_as_the_reference_does() {
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    let extremes = [i32::MIN, i32::MAX, 1 << 30, -(1 << 30), FULL, -FULL, 0, 0];
    let windings = [0, 1, -1, 1 << 15, -(1 << 15), i32::MAX, i32::MIN];
    for _ in 0..3000 {
        let width = 1 + random.below(40) as u32;
        let height = 1 + random.below(4) as u32;
        let rule = [FillRule::NonZero, FillRule::EvenOdd][random.below(2) as usize];
        let winding = windings[random.below(windings.len() as u64) as usize];
        let job = job(width, height, rule, random.below(2) == 0, winding);
        let count = job.stride() as usize * job.rows() as usize;
        // Half the jobs mostly 0, so whole steps of cells that are all 0
        // start from and repeat extreme sums.
        let sparse = random.below(2) == 0;
        let cells: Vec<i32> = (0..count)
            .map(|_| match random.below(3) {
                _ if sparse && random.below(16) != 0 => 0,
                0 => random.next() as i32,
                _ => extremes[random.below(extremes.len() as u64) as usize],
            })
            .collect();
        let strides = [0, width as usize / 2, width as usize, width as usize + 5];
        let stride = strides[random.below(4) as usize];
        check(&job, &cells, stride, random.below(4) as usize);
    }
}

#[test]
fn matches_the_reference_on_the_test_fonts_glyphs() {
    let (mut scratch, mut polygons) = (Scratch::default(), Polygons::default());
    let (mut lines, mut batch, mut cells) = (Vec::new(), RasterBatch::default(), Vec::new());
    for face in test_fonts::bundled() {
        let instance = FaceInstance::new(face.clone(), &[]);
        for size in [9.0, 31.0] {
            let scale = size / f32::from(face.units_per_em());
            let transform = [scale, 0.0, 0.0, -scale, 0.3, 0.6];
            for glyph in 0..face.glyph_count {
                polygons.clear();
                if instance
                    .polygons(glyph, transform, &mut scratch, &mut polygons)
                    .is_err()
                {
                    continue;
                }
                let Some([x0, y0, x1, y1]) = polygons.bounds() else {
                    continue;
                };
                let (left, top) = (x0.div_euclid(UNIT), y0.div_euclid(UNIT));
                let width = (-(-x1).div_euclid(UNIT) - left) as u32;
                let height = (-(-y1).div_euclid(UNIT) - top) as u32;
                if width == 0 || height == 0 {
                    continue;
                }
                for (factor, supersample) in [(1, false), (4, true)] {
                    lines.clear();
                    polygons.lines_within([left * UNIT, top * UNIT], factor, &mut lines, u64::MAX);
                    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                        for winding in [0, -1] {
                            batch.clear();
                            let index = batch.push(
                                width,
                                height,
                                rule,
                                supersample,
                                winding,
                                &lines,
                                [0, 0],
                            );
                            let job = &batch.jobs[index];
                            cells.clear();
                            cells.resize(job.stride() as usize * job.rows() as usize, 0);
                            for line in &batch.lines {
                                accumulate(&Walk::whole(line), job.stride() as i32, &mut cells);
                            }
                            for walk in &batch.walks {
                                accumulate(walk, job.stride() as i32, &mut cells);
                            }
                            check(job, &cells, width as usize + 3, 1);
                        }
                    }
                }
            }
        }
    }
}

/// Every kernel's lines of `polygons`, moved by −`origin` and scaled by
/// `factor`, appended after lines already in `out`, against the scalar
/// reference's: the same lines and the same work, or `None` with the same
/// lines. O(k × (p + n)) for k kernels, p points, and n lines.
fn check_lines(polygons: &Polygons, origin: [i32; 2], factor: i32, limit: u64, before: &[Line]) {
    let lines = |kernel: Kernel| {
        let mut out = before.to_vec();
        let (points, ends) = (&polygons.points, &polygons.ends);
        let work = kernel.lines(points, ends, origin, factor, &mut out, limit);
        (work, out)
    };
    let supported = Kernel::supported();
    let expected = lines(supported[0]);
    for &kernel in &supported[1..] {
        assert!(
            lines(kernel) == expected,
            "the {} kernel's lines differ from the reference's of {polygons:?} from {origin:?} \
             times {factor} within {limit}",
            kernel.name()
        );
    }
}

/// Contours of 0 to 700 points, so that steps run past the reference's
/// blocks of 256 lines, each count's parity and the one-point contour
/// included, their points steps of a pixel or so apart or, in a quarter
/// of the polygons, now and then far past the extent that needs a split,
/// so that long contours are kept whole as well as split; at factors and
/// origins of either sign, within no limit and within one their work
/// passes at any line.
#[test]
fn makes_the_references_lines_of_fuzzed_polygons() {
    let mut random = Random(0x3c6e_f372_fe94_f82b);
    for _ in 0..3000 {
        let mut polygons = Polygons::default();
        let far = random.below(4) == 0;
        for _ in 0..random.below(5) {
            let count = match random.below(8) {
                0 => 0,
                1 => 1,
                2 => 250 + random.below(450),
                _ => 2 + random.below(14),
            };
            let mut point = [random.signed(1 << 16), random.signed(1 << 16)];
            for _ in 0..count {
                let step = if far && random.below(64) == 0 {
                    1 << 20
                } else {
                    400
                };
                point = [
                    point[0] + random.signed(step),
                    point[1] + random.signed(step),
                ];
                polygons.points.push(point);
            }
            polygons.ends.push(polygons.points.len());
        }
        let origin = [random.signed(1 << 20), random.signed(1 << 20)];
        let factor = [1, 4, 2, -3][random.below(4) as usize];
        let mut lines = Vec::new();
        let work = Kernel::supported()[0]
            .lines(
                &polygons.points,
                &polygons.ends,
                origin,
                factor,
                &mut lines,
                u64::MAX,
            )
            .expect("no limit");
        let limit = match random.below(3) {
            0 => u64::MAX,
            _ => random.below(work + 2),
        };
        let before = [Line {
            x0: 1,
            y0: 2,
            x1: 3,
            y1: 4,
        }];
        check_lines(
            &polygons,
            origin,
            factor,
            limit,
            &before[..random.below(2) as usize],
        );
    }
}

/// The test fonts' glyphs' lines from their rasters' corners,
/// single-sampled and supersampled, within no limit and within the fill's.
#[test]
fn makes_the_references_lines_of_the_test_fonts_glyphs() {
    let (mut scratch, mut polygons) = (Scratch::default(), Polygons::default());
    for face in test_fonts::bundled() {
        let instance = FaceInstance::new(face.clone(), &[]);
        for size in [9.0, 31.0, 700.0] {
            let scale = size / f32::from(face.units_per_em());
            let transform = [scale, 0.0, 0.0, -scale, 0.3, 0.6];
            for glyph in 0..face.glyph_count {
                polygons.clear();
                if instance
                    .polygons(glyph, transform, &mut scratch, &mut polygons)
                    .is_err()
                {
                    continue;
                }
                let Some([x0, y0, ..]) = polygons.bounds() else {
                    continue;
                };
                let origin = [x0.div_euclid(UNIT) * UNIT, y0.div_euclid(UNIT) * UNIT];
                for factor in [1, 4] {
                    for limit in [u64::MAX, crate::raster::max_work(size)] {
                        check_lines(&polygons, origin, factor, limit, &[]);
                    }
                }
            }
        }
    }
}

/// Lines whose extents are `MAX_EXTENT` and one more, in each place of a
/// step, and limits at their work and one below it, where the reference's
/// checks turn.
#[test]
fn makes_the_references_lines_at_their_limits() {
    let max = crate::raster::MAX_EXTENT;
    for extent in [max, max + 1] {
        for count in 1..8 {
            for at in 0..count {
                let mut points: Vec<[i32; 2]> = (0..count as i32).map(|i| [0, 300 * i]).collect();
                points[at][at % 2] += extent;
                let polygons = Polygons {
                    ends: vec![count],
                    points,
                };
                let mut lines = Vec::new();
                let work = Kernel::supported()[0]
                    .lines(
                        &polygons.points,
                        &polygons.ends,
                        [0, 0],
                        1,
                        &mut lines,
                        u64::MAX,
                    )
                    .expect("no limit");
                for limit in [u64::MAX, work, work - 1] {
                    check_lines(&polygons, [0, 0], 1, limit, &[]);
                }
            }
        }
    }
}

/// Compile-time [`round_pack_f64x2`] matches its scalar reference across
/// half-way ties-to-even, near-half values, signed zeros, `±2³⁰` extremes,
/// and fuzzed coordinate pairs.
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

//! The inverse DCT (ITU-T T.81, A.3.3) in integers, and dequantization
//! (A.3.4), to the bit as `djpeg -dct int` while no dequantized coefficient
//! passes 2.127, which those of an 8-bit image stay well below. Where an image
//! is drawn smaller, it gives the averages of a block's samples instead.
//!
//! The transform is separable: each column of coefficients becomes 8
//! samples, and each row across those columns the block's 8 samples.

use super::super::lanes::{Job, Lanes, Wide, widest};
use super::entropy::{Block, Coefficients};

/// What the columns' results lose of the 13 fractional bits of [`COSINES`]:
/// all but 2.
const COLUMN_BITS: i32 = 13 - 2;

/// What the rows' results lose: those 2, their own 13, and the scale of 8.
const ROW_BITS: i32 = 2 + 13 + 3;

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
const COSINES: [[i16; 4]; 8] = [
    [8192, 8192, 8192, 8192],
    [11363, 9633, 6437, 2260],
    [10703, 4433, -4433, -10703],
    [9633, -2259, -11362, -6436],
    [8192, -8192, -8192, 8192],
    [6437, -11362, 2261, 9633],
    [4433, -10704, 10704, -4433],
    [2260, -6436, 9633, -11363],
];
/// By the logarithm of the samples that a line of a block becomes, [`COSINES`]
/// averaged over the 8, 4, 2, or 1 samples that each of the first half stands for.
/// The last half mirrors it as the samples do.
const AVERAGES: [[[i16; 4]; 8]; 4] = {
    let mut averages = [[[0; 4]; 8]; 4];
    let mut at = 0;
    while at < 4 * 8 * 4 {
        let (level, k, n) = (at / 32, at / 4 % 8, at % 4);
        // The samples from `first` on, `count` of them, rounded half up.
        let (count, mut sum) = (8 >> level, 4 >> level);
        let (first, mut i) = (n * count, 0);
        while i < count && first < 4 {
            sum += match first + i {
                sample @ 0..4 => COSINES[k][sample] as i32,
                _ if k % 2 == 0 => COSINES[k][7 - i] as i32,
                _ => -(COSINES[k][7 - i] as i32),
            };
            i += 1;
        }
        averages[level][k][n] = (sum >> (3 - level)) as i16;
        at += 1;
    }
    averages
};

/// Where the blocks of a component lie in those of several MCUs, `every` blocks
/// each: from the one `first` in each MCU on, `across` × `down` of them.
#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub(super) every: usize,
    pub(super) first: usize,
    pub(super) across: usize,
    pub(super) down: usize,
    /// How many blocks lie left of the first and above it in the image.
    pub(super) from: [usize; 2],
}

/// Dequantizes the blocks that `grid` names by `quant` and writes the samples of
/// each, `size` across and down: all 8 × 8 of them, or the averages of as many
/// each. The MCUs lie side by side, rows of `samples` start `stride` apart. O(blocks).
pub(super) fn idct(
    blocks: &[Block],
    grid: Grid,
    quant: &[u16; 64],
    size: [usize; 2],
    samples: &mut [u8],
    stride: usize,
) {
    widest(Transform {
        blocks,
        grid,
        quant,
        size,
        samples,
        stride,
    });
}

/// Writes as [`idct`] does the averages of those of the blocks that the image's
/// right or bottom edge cuts, from their samples within `extent` alone. O(blocks).
pub(super) fn average_edges(
    blocks: &[Block],
    grid: Grid,
    quant: &[u16; 64],
    size: [usize; 2],
    extent: [usize; 2],
    samples: &mut [u8],
    stride: usize,
) {
    let mcus = blocks.len() / grid.every;
    // The samples within the image from the first block on.
    let [wide, high] = [0, 1].map(|axis| extent[axis].saturating_sub(8 * grid.from[axis]));
    if wide >= 8 * mcus * grid.across && high >= 8 * grid.down {
        return;
    }
    let one = Grid {
        every: 1,
        first: 0,
        across: 1,
        down: 1,
        from: [0, 0],
    };
    let cell = size.map(|averages| 8 / averages);
    for (mcu, blocks) in blocks.chunks_exact(grid.every).enumerate() {
        for (i, block) in blocks[grid.first..][..grid.across * grid.down]
            .iter()
            .enumerate()
        {
            let (x, y) = (mcu * grid.across + i % grid.across, i / grid.across);
            let [wide, high] = [wide.saturating_sub(8 * x), high.saturating_sub(8 * y)];
            if wide.min(high) >= 8 {
                continue;
            }
            let mut whole = [0; 64];
            idct(
                std::slice::from_ref(block),
                one,
                quant,
                [8, 8],
                &mut whole,
                8,
            );
            let samples = &mut samples[y * size[1] * stride + x * size[0]..];
            for y in 0..high.min(8).div_ceil(cell[1]) {
                for x in 0..wide.min(8).div_ceil(cell[0]) {
                    let rows = y * cell[1]..high.min((y + 1) * cell[1]).min(8);
                    let columns = x * cell[0]..wide.min((x + 1) * cell[0]).min(8);
                    let count = rows.len() * columns.len();
                    let sum: usize = rows
                        .flat_map(|y| &whole[8 * y..][columns.clone()])
                        .map(|&sample| usize::from(sample))
                        .sum();
                    samples[y * stride + x] = ((sum + count / 2) / count) as u8;
                }
            }
        }
    }
}

/// The arguments of [`idct`].
struct Transform<'a> {
    blocks: &'a [Block],
    grid: Grid,
    quant: &'a [u16; 64],
    size: [usize; 2],
    samples: &'a mut [u8],
    stride: usize,
}

impl Job for Transform<'_> {
    #[inline(always)]
    fn run<W: Wide>(self, wide: W) {
        let (quant, stride) = (self.quant, self.stride);
        match self.size {
            [8, 8] => {
                let Grid {
                    every,
                    first,
                    across,
                    down,
                    ..
                } = self.grid;
                let mut pending: Option<(&Block, usize)> = None;
                for (mcu, blocks) in self.blocks.chunks_exact(every).enumerate() {
                    let mut iter = blocks[first..].iter();
                    for y in 0..down {
                        let mut at = y * 8 * stride + mcu * across * 8;
                        for block in iter.by_ref().take(across) {
                            match block.last() {
                                0 => write_dc::<8, 8>(
                                    average(block.coefficients[0], quant[0]),
                                    &mut self.samples[at..],
                                    stride,
                                ),
                                1..10 => {
                                    let rows =
                                        transform::<W, 4>(wide, &block.coefficients, quant, [8, 8]);
                                    write::<8, 8>(rows, &mut self.samples[at..], stride);
                                }
                                _ => {
                                    if let Some((b0, at0)) = pending.take() {
                                        if !wide.idct_2blk_djpeg(
                                            &b0.coefficients,
                                            &block.coefficients,
                                            quant,
                                            self.samples,
                                            at0,
                                            at,
                                            stride,
                                        ) {
                                            let r0 = transform::<W, 8>(
                                                wide,
                                                &b0.coefficients,
                                                quant,
                                                [8, 8],
                                            );
                                            write::<8, 8>(r0, &mut self.samples[at0..], stride);
                                            let r1 = transform::<W, 8>(
                                                wide,
                                                &block.coefficients,
                                                quant,
                                                [8, 8],
                                            );
                                            write::<8, 8>(r1, &mut self.samples[at..], stride);
                                        }
                                    } else {
                                        pending = Some((block, at));
                                    }
                                }
                            }
                            at += 8;
                        }
                    }
                }
                if let Some((b0, at0)) = pending {
                    let r0 = transform::<W, 8>(wide, &b0.coefficients, quant, [8, 8]);
                    write::<8, 8>(r0, &mut self.samples[at0..], stride);
                }
            }
            [4, 4] => self.each(
                #[inline(always)]
                |block, out| {
                    let coefficients = &block.coefficients;
                    match block.last() {
                        0 => write_dc::<4, 4>(average(coefficients[0], quant[0]), out, stride),
                        1..10 => {
                            let rows = transform::<W, 4>(wide, coefficients, quant, [4, 4]);
                            write::<4, 4>(rows, out, stride);
                        }
                        _ => {
                            let rows = transform::<W, 8>(wide, coefficients, quant, [4, 4]);
                            write::<4, 4>(rows, out, stride);
                        }
                    }
                },
            ),
            [2, 2] => self.each(
                #[inline(always)]
                |block, out| {
                    let coefficients = &block.coefficients;
                    match block.last() {
                        0 => write_dc::<2, 2>(average(coefficients[0], quant[0]), out, stride),
                        1..10 => {
                            let rows = transform::<W, 4>(wide, coefficients, quant, [2, 2]);
                            write::<2, 2>(rows, out, stride);
                        }
                        _ => {
                            let rows = transform::<W, 8>(wide, coefficients, quant, [2, 2]);
                            write::<2, 2>(rows, out, stride);
                        }
                    }
                },
            ),
            [1, 1] => self.each(
                #[inline(always)]
                |block, out| out[0] = average(block.coefficients[0], quant[0]),
            ),
            size => self.averages(wide, size),
        }
    }
}

impl Transform<'_> {
    /// Writes averages of each block's samples, `size` across and down. O(blocks).
    #[inline(always)]
    fn averages<W: Wide>(self, wide: W, size: [usize; 2]) {
        let (quant, stride) = (self.quant, self.stride);
        self.each(
            #[inline(always)]
            |block, out| {
                let rows = transform::<W, 8>(wide, &block.coefficients, quant, size);
                write_dyn(rows, size, out, stride);
            },
        );
    }

    /// Gives `transform` each block and the samples from its first on. O(blocks).
    #[inline(always)]
    fn each(self, transform: impl Fn(&Block, &mut [u8])) {
        let (
            Grid {
                every,
                first,
                across,
                down,
                ..
            },
            [wide_by, high_by],
        ) = (self.grid, self.size);
        for (mcu, blocks) in self.blocks.chunks_exact(every).enumerate() {
            let mut blocks = blocks[first..].iter();
            for y in 0..down {
                let mut at = y * high_by * self.stride + mcu * across * wide_by;
                for block in blocks.by_ref().take(across) {
                    transform(block, &mut self.samples[at..]);
                    at += wide_by;
                }
            }
        }
    }
}

/// The average of a block's samples, of which its first coefficient is 8 times
/// the distance from 128. O(1).
#[inline(always)]
fn average(coefficient: i16, factor: u16) -> u8 {
    let average = i32::from(coefficient.wrapping_mul(factor as i16));
    (((average + 4) >> 3) + 128).clamp(0, 255) as u8
}

/// Writes a constant `ACROSS × DOWN` DC block, `stride` apart. O(1).
#[inline(always)]
fn write_dc<const ACROSS: usize, const DOWN: usize>(value: u8, out: &mut [u8], stride: usize) {
    assert!(out.len() >= stride.saturating_mul(DOWN - 1).saturating_add(ACROSS));
    let mut y = 0;
    while y < DOWN {
        // SAFETY: asserted above that `out` has `ACROSS` bytes at `y * stride`.
        unsafe {
            std::ptr::write_bytes(out.as_mut_ptr().add(y * stride), value, ACROSS);
        }
        y += 1;
    }
}

/// Writes a fixed `ACROSS × DOWN` block with compile-time copy widths. O(1).
#[inline(always)]
fn write<const ACROSS: usize, const DOWN: usize>(
    rows: [[u8; 8]; 8],
    out: &mut [u8],
    stride: usize,
) {
    assert!(
        ACROSS <= 8
            && DOWN >= 1
            && out.len() >= stride.saturating_mul(DOWN - 1).saturating_add(ACROSS)
    );
    let mut y = 0;
    while y < DOWN {
        // SAFETY: `rows[y]` holds 8 bytes and asserted above `out` has `ACROSS`
        // non-overlapping bytes at `y * stride`.
        unsafe {
            let to = out.as_mut_ptr().add(y * stride);
            std::ptr::copy_nonoverlapping(rows[y].as_ptr(), to, ACROSS);
        }
        y += 1;
    }
}

/// Writes the first `size` of each row and of the rows, `stride` apart. O(1).
#[inline(always)]
fn write_dyn(rows: [[u8; 8]; 8], [across, down]: [usize; 2], out: &mut [u8], stride: usize) {
    assert!(
        across <= 8
            && down >= 1
            && out.len() >= stride.saturating_mul(down - 1).saturating_add(across)
    );
    for (y, row) in rows[..down].iter().enumerate() {
        // SAFETY: `row` holds 8 bytes and `y` is less than `down`, so as asserted
        // `out` has `across` bytes from `y × stride` on too, and is not `rows`.
        unsafe {
            let to = out.as_mut_ptr().add(y * stride);
            std::ptr::copy_nonoverlapping(row.as_ptr(), to, across);
        }
    }
}

/// The rows of a block's samples, or of its averages, `size` across and down, from
/// the coefficients in its first `N` rows and columns, 4 or 8, the others 0. O(1).
#[inline(always)]
fn transform<W: Wide, const N: usize>(
    wide: W,
    coefficients: &Coefficients,
    quant: &[u16; 64],
    [across, down]: [usize; 2],
) -> [[u8; 8]; 8] {
    let mut lines = [Lanes::of([0; 4]); 8];
    let mut i = 0;
    while i < N {
        let off = i * 8;
        let row = [
            coefficients[off],
            coefficients[off + 1],
            coefficients[off + 2],
            coefficients[off + 3],
            coefficients[off + 4],
            coefficients[off + 5],
            coefficients[off + 6],
            coefficients[off + 7],
        ];
        let q = [
            quant[off] as i16,
            quant[off + 1] as i16,
            quant[off + 2] as i16,
            quant[off + 3] as i16,
            quant[off + 4] as i16,
            quant[off + 5] as i16,
            quant[off + 6] as i16,
            quant[off + 7] as i16,
        ];
        lines[i] = Lanes::of_halves(row).times(Lanes::of_halves(q));
        i += 1;
    }
    // Columns 0 to 3 lie in the first part of each value and 4 to 7 in the
    // last: first two samples of each, then all 8 of one.
    let samples = halves(pass::<W, N, COLUMN_BITS>(wide, &lines, down, 0));
    let columns = turned_halves(samples);
    let mut i = 0;
    while i < 4 {
        let [first, last] = columns[i].parts();
        lines[i] = first;
        lines[4 + i] = last;
        i += 1;
    }
    let samples = halves(pass::<W, N, ROW_BITS>(
        wide,
        &lines,
        across,
        128 << ROW_BITS,
    ));
    let b0 = samples[0].to_bytes(samples[1]);
    let b1 = samples[2].to_bytes(samples[3]);
    // Two rows in each part, rows 4 to 7 in the last parts.
    let [one, other] = turned_bytes([b0, b1]);
    let [p0, p2] = one.parts();
    let [p1, p3] = other.parts();
    let pairs = [p0.bytes(), p1.bytes(), p2.bytes(), p3.bytes()];
    let mut out = [[0u8; 8]; 8];
    let mut y = 0;
    while y < 8 {
        let src = &pairs[y / 2];
        let base = (y % 2) * 8;
        out[y] = [
            src[base],
            src[base + 1],
            src[base + 2],
            src[base + 3],
            src[base + 4],
            src[base + 5],
            src[base + 6],
            src[base + 7],
        ];
        y += 1;
    }
    out
}

/// Each two of `samples` as halves in one value (no `from_fn` closure). O(1).
#[inline(always)]
fn halves<W: Wide>(samples: [W; 8]) -> [W; 4] {
    [
        samples[0].to_halves(samples[1]),
        samples[2].to_halves(samples[3]),
        samples[4].to_halves(samples[5]),
        samples[6].to_halves(samples[7]),
    ]
}

/// Three rounds of `zip_halves` without closures. O(1).
#[inline(always)]
fn turned_halves<W: Wide>(v: [W; 4]) -> [W; 4] {
    let [a0, a1] = v[0].zip_halves(v[2]);
    let [a2, a3] = v[1].zip_halves(v[3]);
    let [b0, b1] = a0.zip_halves(a2);
    let [b2, b3] = a1.zip_halves(a3);
    let [c0, c1] = b0.zip_halves(b2);
    let [c2, c3] = b1.zip_halves(b3);
    [c0, c1, c2, c3]
}

/// Three rounds of `zip_bytes` without closures. O(1).
#[inline(always)]
fn turned_bytes<W: Wide>(v: [W; 2]) -> [W; 2] {
    let [a0, a1] = v[0].zip_bytes(v[1]);
    let [b0, b1] = a0.zip_bytes(a1);
    b0.zip_bytes(b1)
}

/// The first `size` samples of 8 lines, as words, each the average of as many of
/// theirs: `lines[k]` has their frequency k, 0 from `N` on. With `more` added
/// they round half up as they lose their last `BITS` bits. O(1).
#[inline(always)]
fn pass<W: Wide, const N: usize, const BITS: i32>(
    wide: W,
    lines: &[Lanes; 8],
    size: usize,
    more: i32,
) -> [W; 8] {
    let factors = &AVERAGES[size.ilog2() as usize];
    macro_rules! all {
        ($w:expr) => {
            wide.of([Lanes::of([$w; 4]); 2])
        };
    }
    macro_rules! part {
        ($j:expr, $k:expr, $n:expr) => {{
            let jf = factors[$j][$n] as u16;
            let kf = factors[$k][$n] as u16;
            let f = all!(u32::from(jf) | (u32::from(kf) << 16));
            wide.of(lines[$j].zip_halves(lines[$k])).dot(f)
        }};
    }
    let rounding = all!((more + (1 << (BITS - 1))) as u32);
    let s0 = part!(0, 4, 0).add_words(rounding);
    let s1 = part!(0, 4, 1).add_words(rounding);
    let o0 = part!(2, 6, 0);
    let o1 = part!(2, 6, 1);
    let mut samples = [rounding; 8];
    let half = size.div_ceil(2);
    let mut n = 0;
    while n < half {
        let mirrored = half - 1 - n;
        let even = if n == 0 {
            s0.add_words(o0)
        } else if n == 1 && 1 <= mirrored {
            s1.add_words(o1)
        } else if mirrored == 0 {
            s0.less_words(o0)
        } else {
            s1.less_words(o1)
        };
        let mut odd = part!(1, 3, n);
        if N > 4 {
            odd = odd.add_words(part!(5, 7, n));
        }
        samples[n] = even.add_words(odd).down::<BITS>();
        samples[size - 1 - n] = even.less_words(odd).down::<BITS>();
        n += 1;
    }
    samples
}

#[cfg(test)]
mod tests {
    use super::super::entropy::ZIGZAG;
    use super::*;

    /// The last place of the zigzag sequence that is not 0, or 0. O(64).
    fn last(coefficients: &Coefficients) -> usize {
        let mut places = ZIGZAG[..64].iter();
        places
            .rposition(|&at| coefficients[usize::from(at)] != 0)
            .unwrap_or(0)
    }

    /// [`idct`] of one block.
    fn transform_one(
        coefficients: Coefficients,
        quant: &[u16; 64],
        size: [usize; 2],
        samples: &mut [u8],
        stride: usize,
    ) {
        let block = Block {
            coefficients,
            nonzero: 1 << last(&coefficients),
        };
        let grid = Grid {
            every: 1,
            first: 0,
            across: 1,
            down: 1,
            from: [0, 0],
        };
        idct(&[block], grid, quant, size, samples, stride);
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
        let mut samples = [0; 64];
        transform_one(coefficients, &[1; 64], [8, 8], &mut samples, 8);
        // 80 / 8 = 10 above the 128 center.
        assert_eq!(samples, [138; 64]);
    }

    #[test]
    fn averages_only_real_samples_at_the_edges() {
        // Two blocks, steep along both axes, in an image 11 × 5.
        let mut coefficients = [0; 64];
        coefficients[..2].copy_from_slice(&[30, 200]);
        coefficients[8] = -150;
        let blocks = [Block {
            coefficients,
            nonzero: 1 << 2,
        }; 2];
        let grid = Grid {
            every: 2,
            first: 0,
            across: 2,
            down: 1,
            from: [0, 0],
        };
        let (quant, mut whole) = ([1; 64], [0; 16 * 8]);
        idct(&blocks, grid, &quant, [8, 8], &mut whole, 16);
        for size in [[1, 1], [2, 4]] {
            let mut samples = [7; 4 * 4];
            average_edges(&blocks, grid, &quant, size, [11, 5], &mut samples, 4);
            let [wide, high] = size.map(|averages| 8 / averages);
            for (i, sample) in samples.into_iter().enumerate() {
                let (left, top) = (i % 4 * wide, i / 4 * high);
                let rows = (top..5.min(top + high)).map(|y| &whole[16 * y..]);
                let real: Vec<f64> = rows
                    .flat_map(|row| row[left.min(11)..11.min(left + wide)].iter())
                    .map(|&sample| f64::from(sample))
                    .collect();
                let average = match real.len() {
                    0 => 7.0,
                    count => real.iter().sum::<f64>() / count as f64,
                };
                assert!((f64::from(sample) - average).abs() <= 0.5, "{size:?} {i}");
            }
        }
    }

    #[test]
    fn stays_within_one_step_of_the_exact_transform() {
        // A deterministic spread of coefficients, quantized as an encoder
        // would leave them, up to each place of the zigzag sequence.
        let mut seed = 0x1234_5678u32;
        for turn in 0..256 {
            let mut coefficients = [0i16; 64];
            for (k, &at) in ZIGZAG[..=turn % 64].iter().enumerate() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let magnitude = 64 / (1 + k as i32);
                let value = (seed % (2 * magnitude as u32 + 1)) as i32 - magnitude;
                coefficients[usize::from(at)] = value as i16;
            }
            let quant = [4; 64];
            let exact = reference(&coefficients, &quant);
            for size in [[8, 8], [4, 4], [2, 2], [1, 1], [8, 4], [2, 1], [1, 8]] {
                let mut samples = [7; 9 * 8];
                let out = &mut samples[1..9 * size[1]];
                transform_one(coefficients, &quant, size, out, 9);
                for (i, sample) in samples.into_iter().enumerate() {
                    let [x, y] = [(i % 9).wrapping_sub(1), i / 9];
                    if x >= size[0] || y >= size[1] {
                        assert_eq!(sample, 7);
                        continue;
                    }
                    let [across, down] = size.map(|samples| 8 / samples);
                    let averaged = (0..down).flat_map(|j| (0..across).map(move |i| (i, j)));
                    let sum: f64 = averaged
                        .map(|(i, j)| exact[8 * (y * down + j) + x * across + i])
                        .sum();
                    let average = (sum / (across * down) as f64).clamp(0.0, 255.0);
                    assert!(
                        (f64::from(sample) - average).abs() <= 1.0,
                        "{size:?} {sample} vs {average}"
                    );
                }
            }
        }
    }

    #[test]
    fn fast_2blk_djpeg_matches_reference_bit_exact() {
        let mut seed = 0xdead_beef_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let quant: [u16; 64] = std::array::from_fn(|i| 1 + (i % 24) as u16);
        for _ in 0..128 {
            let mut b0 = [0i16; 64];
            let mut b1 = [0i16; 64];
            for k in 0..64 {
                let mag = 128 / (1 + k as i32);
                b0[usize::from(ZIGZAG[k])] = ((next() as i32).rem_euclid(2 * mag + 1) - mag) as i16;
                b1[usize::from(ZIGZAG[k])] = ((next() as i32).rem_euclid(2 * mag + 1) - mag) as i16;
            }
            let grid = Grid {
                every: 2,
                first: 0,
                across: 2,
                down: 1,
                from: [0, 0],
            };
            let blocks = [
                Block {
                    coefficients: b0,
                    nonzero: 1 << 63,
                },
                Block {
                    coefficients: b1,
                    nonzero: 1 << 63,
                },
            ];
            let mut got = [0u8; 16 * 8];
            idct(&blocks, grid, &quant, [8, 8], &mut got, 16);
            for (bi, b) in [b0, b1].iter().enumerate() {
                let mut ref_out = [0u8; 64];
                let r = transform::<[Lanes; 2], 8>([Lanes::of([0; 4]); 2], b, &quant, [8, 8]);
                write::<8, 8>(r, &mut ref_out, 8);
                for y in 0..8 {
                    assert_eq!(&got[y * 16 + bi * 8..][..8], &ref_out[y * 8..][..8]);
                }
            }
        }
    }
}

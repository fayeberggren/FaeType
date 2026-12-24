//! Cells to pixels. Only the blocks that a line touched are summed; between
//! two of them, a row has one coverage and is filled as a run.

use super::level::Level;
use super::{BLOCK, ROWS};
use std::ops::Range;

/// The pixels of a window's rows, 0 before.
pub struct Out<'a> {
    pub pixels: &'a mut [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// Writes the pixels of a window's cells, `pitch` a band, and leaves cells
/// and marks 0. A band's mark has a bit for `1 << shift` blocks.
/// O(b + m + p / 32) for b bands, m blocks marked, and p pixels in runs.
#[inline(always)]
pub fn window<L: Level, const EVEN_ODD: bool>(
    level: L,
    cells: &mut [i32],
    marks: &mut [u64],
    pitch: usize,
    shift: u32,
    out: Out,
) {
    let Out {
        pixels,
        stride,
        width,
        height,
    } = out;
    for (band, mark) in marks.iter_mut().enumerate() {
        let y = band * ROWS;
        let pixels = &mut pixels[y * stride..];
        let (cells, _) = cells[band * pitch..][..pitch].as_chunks_mut::<BLOCK>();
        let rows = (height - y).min(ROWS);
        // Left of it, a block's pixels all lie in the image.
        let whole = if rows == ROWS { width & !7 } else { 0 };
        // Each row's winding right of the last block drawn, and where that
        // block ends.
        let (mut sums, mut done) = ([0; ROWS], 0);
        let mut left = std::mem::take(mark);
        while left != 0 {
            // The next marks side by side.
            let first = left.trailing_zeros();
            let end = first + (left >> first).trailing_ones();
            left &= left.wrapping_add(1 << first);
            let first = (first as usize) << shift;
            let end = ((end as usize) << shift).min(cells.len());
            run::<L, EVEN_ODD>(
                level,
                sums,
                pixels,
                stride,
                rows,
                done..(first * 8).min(width),
            );
            done = end * 8;
            for (x, cells) in (first * 8..).step_by(8).zip(&mut cells[first..end]) {
                if x < whole {
                    level.block::<EVEN_ODD>(cells, &mut sums, &mut pixels[x..], stride);
                } else if x >= width {
                    // Right of the raster, where a line on its edge writes.
                    cells.fill(0);
                } else {
                    let mut block = [[0; 8]; ROWS];
                    level.block::<EVEN_ODD>(cells, &mut sums, block.as_flattened_mut(), 8);
                    part(pixels, stride, x..width, &block[..rows]);
                }
            }
        }
        run::<L, EVEN_ODD>(level, sums, pixels, stride, rows, done..width);
    }
}

/// Fills `columns` of a band's `rows` with the coverage of each row's
/// winding. O(p / 32) for p pixels.
#[inline(always)]
fn run<L: Level, const EVEN_ODD: bool>(
    level: L,
    mut sums: [i32; ROWS],
    pixels: &mut [u8],
    stride: usize,
    rows: usize,
    columns: Range<usize>,
) {
    if columns.is_empty() || sums == [0; ROWS] {
        return;
    }
    level.apart(
        #[inline(always)]
        || {
            // A block without cells.
            let mut block = [[0; 8]; ROWS];
            level.block::<EVEN_ODD>(&mut [0; BLOCK], &mut sums, block.as_flattened_mut(), 8);
            let mut x = columns.start;
            if rows == ROWS {
                let four = block.map(|row| [row; 4]);
                while x + 32 <= columns.end {
                    tile(pixels, stride, x, &four);
                    x += 32;
                }
                while x + 8 <= columns.end {
                    tile(pixels, stride, x, &block.map(|row| [row]));
                    x += 8;
                }
            }
            while x < columns.end {
                part(pixels, stride, x..columns.end, &block[..rows]);
                x += 8;
            }
        },
    )
}

/// Writes a block's `rows` to as many rows of pixels, 0 before, as far as
/// `columns` go. O(1).
#[inline(never)]
fn part(pixels: &mut [u8], stride: usize, columns: Range<usize>, rows: &[[u8; 8]]) {
    let within = u64::MAX >> (64 - 8 * columns.len().min(8));
    for (y, row) in rows.iter().enumerate() {
        let row = u64::from_le_bytes(*row) & within;
        let out = &mut pixels[y * stride + columns.start..];
        if let Some(out) = out.first_chunk_mut() {
            *out = (u64::from_le_bytes(*out) | row).to_le_bytes();
        } else {
            for (out, value) in out.iter_mut().zip(row.to_le_bytes()) {
                *out |= value;
            }
        }
    }
}

/// Writes `N` × 8 pixels to each of 8 rows, from column `x` on. O(`N`).
#[inline(always)]
fn tile<const N: usize>(pixels: &mut [u8], stride: usize, x: usize, rows: &[[[u8; 8]; N]; ROWS]) {
    assert!((ROWS - 1) * stride + x + 8 * N <= pixels.len());
    for (y, row) in rows.iter().enumerate() {
        // SAFETY: row 7's pixels end within `pixels`, by the assertion, and
        // so do those of the rows above it.
        unsafe {
            let to = pixels.as_mut_ptr().add(y * stride + x);
            to.cast::<[[u8; 8]; N]>().write_unaligned(*row);
        }
    }
}

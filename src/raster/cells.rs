//! Fills polylines into an image of coverage, bit for bit as the path
//! renderer defines it (`docs/design.md`, Cells).
//!
//! `walk` turns lines into cells and `resolve` turns cells into pixels.
//! A cell is 16.16 and holds the change of area at its column, so a pixel's
//! winding is the sum of its row's cells up to it. Cells lie in bands of 8
//! rows, `column × 8 + row % 8` within one, so that a vector sums 8 rows at
//! once, and only blocks of 8 × 8 cells that a line touched are summed.
//!
//! A raster is drawn in windows of bands, so that its cells stay few. A line
//! waits in a list for the window it begins in, then for each next one that
//! it goes on in.

mod level;
mod resolve;
mod walk;

use super::{FillRule, Raster, Shape};
use crate::simd::{self, Kernel};
use level::Level;
use resolve::Out;

/// The rows of a band, and the cells of a block.
const ROWS: usize = 8;
const BLOCK: usize = 64;

/// The cells drawn at a time, unless a single band has more: 32 KiB.
const WINDOW: usize = 1 << 13;

/// The most blocks of a window that are all summed: marking so few costs
/// more.
const FEW: usize = 16;

/// The end of a list.
const NONE: u32 = u32::MAX;

/// Draws polylines, with the memory it keeps from raster to raster.
#[derive(Debug, Default)]
pub struct Rasterizer {
    /// 0 between rasters, as the marks are.
    cells: Vec<i32>,
    /// A word a band, with a bit set where a line touched it: for a block,
    /// or for 2, 4, … of them where a band has more than 64.
    marks: Vec<u64>,
    waiting: Waiting,
    /// A drawing four times as large, before its average.
    large: Vec<u8>,
    /// Whether a raster stopped, by a panic, before its cells were 0 again.
    drawing: bool,
}

/// The lines that wait for each window, in lists. A line's number is its
/// first point's.
#[derive(Debug, Default)]
struct Waiting {
    /// Each window's first line; empty for a raster of one window.
    first: Vec<u32>,
    /// The line after each line.
    next: Vec<u32>,
}

impl Waiting {
    /// Lists each line for the window it begins in, windows of `rows` rows,
    /// `windows` in all. O(p + w) for p points and w windows.
    #[inline(always)]
    fn list(
        &mut self,
        points: &[[i32; 2]],
        ends: &[usize],
        area: &Raster,
        rows: usize,
        windows: usize,
    ) {
        self.first.resize(windows, NONE);
        if self.next.len() < points.len() {
            self.next.resize(points.len(), NONE);
        }
        let mut start = 0;
        for &end in ends {
            for (line, ends) in (start..).zip(points[start..end].windows(2)) {
                let (a, b) = (ends[0][1], ends[1][1]);
                let row = (a.min(b) >> 8) - area.y;
                if a != b {
                    self.add(line as u32, row.max(0) as usize / rows);
                }
            }
            start = end;
        }
    }

    /// Adds a line to a window's list, if there is such a window. O(1).
    #[inline(always)]
    fn add(&mut self, line: u32, window: usize) {
        if let Some(first) = self.first.get_mut(window) {
            self.next[line as usize] = std::mem::replace(first, line);
        }
    }
}

/// A window of a raster, while lines are drawn into it.
struct Window<'a, L> {
    level: L,
    points: &'a [[i32; 2]],
    number: usize,
    /// Its first column and row.
    left: i32,
    top: i32,
    /// `pitch` cells a band, and as many marks as bands.
    cells: &'a mut [i32],
    marks: &'a mut [u64],
    pitch: usize,
    /// Log₂ of the cells that a mark's bit stands for.
    shift: u32,
    /// Whether to mark what a line touches, and not all.
    marking: bool,
    waiting: &'a mut Waiting,
}

/// The least pixels drawn at a time where they are drawn four times as large,
/// each of 16 bytes: a glyph's in one go.
const LARGE: usize = 256 * 256;

/// The value of an expression that takes a kernel's [`Level`], compiled for
/// each.
macro_rules! at_level {
    ($kernel:expr, $level:ident => $value:expr) => {
        match $kernel.level() {
            simd::Level::Scalar => {
                let $level = level::Scalar;
                $value
            }
            #[cfg(target_arch = "x86_64")]
            simd::Level::Sse42 => {
                // SAFETY: a kernel of the level is made only where its
                // features were detected.
                let $level = unsafe { level::Sse42::new() };
                $value
            }
            #[cfg(target_arch = "x86_64")]
            simd::Level::Avx2 => {
                // SAFETY: as above.
                let $level = unsafe { level::Avx2::new() };
                $value
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            simd::Level::Neon => {
                let $level = level::Neon;
                $value
            }
        }
    };
}

impl Rasterizer {
    /// Draws the pixels of `area` that `shape` fills to `out`, 0 before,
    /// their rows `stride` bytes apart, at a kernel's level: as
    /// [`Rasterizer::draw`], or, for a [large](Shape::is_large) one, each
    /// pixel the average of the 4 × 4 it takes. O(as there, for the lines and
    /// pixels it has then).
    ///
    /// # Panics
    ///
    /// When `out` is too short.
    pub fn fill(
        &mut self,
        kernel: Kernel,
        shape: &Shape,
        area: &Raster,
        out: &mut [u8],
        stride: usize,
    ) {
        let (points, ends) = (&shape.polylines.points, &shape.polylines.ends);
        if !shape.large {
            return self.draw(kernel, points, ends, area, shape.rule, out, stride);
        }
        let (width, height) = (area.width as usize, area.height as usize);
        // At least a pixel a point at a time, so that going through the
        // points anew each time costs no more than the pixels.
        let rows = (LARGE.max(points.len()) / width.max(1)).clamp(1, height.max(1));
        let mut large = std::mem::take(&mut self.large);
        for y in (0..height).step_by(rows) {
            let rows = rows.min(height - y);
            let area = Raster {
                x: 4 * area.x,
                y: 4 * (area.y + y as i32),
                width: 4 * area.width,
                height: 4 * rows as u32,
            };
            large.clear();
            large.resize(16 * width * rows, 0);
            self.draw(
                kernel,
                points,
                ends,
                &area,
                shape.rule,
                &mut large,
                4 * width,
            );
            for (y, large) in (y..y + rows).zip(large.chunks_exact(16 * width)) {
                for (x, pixel) in out[y * stride..][..width].iter_mut().enumerate() {
                    let row = |row: usize| &large[4 * (row * width + x)..][..4];
                    let sum: u32 = (0..4).flat_map(row).map(|&v| u32::from(v)).sum();
                    *pixel = ((sum + 8) >> 4) as u8;
                }
            }
        }
        self.large = large;
    }

    /// Draws the pixels of `area` that polylines fill under `rule` to `out`,
    /// 0 before, their rows `stride` bytes apart. `ends` has the exclusive
    /// end of each polyline in `points`, in raster units. A polyline need not
    /// be closed, and may lie anywhere; none of its lines may be wider or
    /// higher than [`MAX_EXTENT`](super::MAX_EXTENT) ([`super::cut`]). `area`
    /// begins within 2²³ px of the origin, as every point does.
    ///
    /// O(l + r + c + b + p / 32) time for l lines, r rows and c columns of
    /// `area` they cross, b blocks they touch, at most 2 (r + c), and p pixels;
    /// 4 bytes a line, and 4 a pixel up to 32 KiB or a band.
    ///
    /// # Panics
    ///
    /// When `out` is too short, or an end past the points or below another
    /// before it.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        kernel: Kernel,
        points: &[[i32; 2]],
        ends: &[usize],
        area: &Raster,
        rule: FillRule,
        out: &mut [u8],
        stride: usize,
    ) {
        let (width, height) = (area.width as usize, area.height as usize);
        if width == 0 || height == 0 {
            return;
        }
        assert!(width <= stride && (height - 1) * stride + width <= out.len());
        let out = Out {
            pixels: out,
            stride,
            width,
            height,
        };
        at_level!(kernel, level => self.draw_at(level, points, ends, area, rule, out))
    }

    /// [`Rasterizer::draw`] at a CPU level.
    fn draw_at<L: Level>(
        &mut self,
        level: L,
        points: &[[i32; 2]],
        ends: &[usize],
        area: &Raster,
        rule: FillRule,
        out: Out,
    ) {
        level.apart(
            #[inline(always)]
            || self.windows(level, points, ends, area, rule, out),
        )
    }

    /// [`Rasterizer::draw`], window by window.
    #[inline(always)]
    fn windows<L: Level>(
        &mut self,
        level: L,
        points: &[[i32; 2]],
        ends: &[usize],
        area: &Raster,
        rule: FillRule,
        out: Out,
    ) {
        // A line on the raster's right edge writes three columns from there.
        let pitch = (out.width + 3).next_multiple_of(8) * ROWS;
        let bands = out.height.div_ceil(ROWS);
        let high = (WINDOW / pitch).clamp(1, bands);
        if std::mem::replace(&mut self.drawing, true) {
            self.cells.fill(0);
            self.marks.fill(0);
        }
        if self.cells.len() < high * pitch {
            self.cells.reserve_exact(high * pitch - self.cells.len());
            self.cells.resize(high * pitch, 0);
        }
        if self.marks.len() < high {
            self.marks.resize(high, 0);
        }
        self.waiting.first.clear();
        let windows = bands.div_ceil(high);
        if windows > 1 {
            let rows = high * ROWS;
            self.waiting.list(points, ends, area, rows, windows);
        }
        let blocks = pitch / BLOCK;
        let shift = blocks.div_ceil(64).next_power_of_two().ilog2();
        for number in 0..windows {
            let y = number * high * ROWS;
            let rows = (out.height - y).min(high * ROWS);
            let bands = rows.div_ceil(ROWS);
            let mut window = Window {
                level,
                points,
                number,
                left: area.x,
                top: area.y + y as i32,
                cells: &mut self.cells[..bands * pitch],
                marks: &mut self.marks[..bands],
                pitch,
                shift: shift + BLOCK.ilog2(),
                marking: high * blocks > FEW,
                waiting: &mut self.waiting,
            };
            if !window.marking {
                window.marks.fill(u64::MAX >> (64 - blocks));
            }
            if windows == 1 {
                window.draw_all(ends);
            } else {
                window.draw_waiting();
            }
            let Window { cells, marks, .. } = window;
            let out = Out {
                pixels: &mut out.pixels[y * out.stride..],
                height: rows,
                ..out
            };
            match rule {
                FillRule::NonZero => level.apart(
                    #[inline(always)]
                    || resolve::window::<L, false>(level, cells, marks, pitch, shift, out),
                ),
                FillRule::EvenOdd => level.apart(
                    #[inline(always)]
                    || resolve::window::<L, true>(level, cells, marks, pitch, shift, out),
                ),
            }
        }
        self.drawing = false;
    }
}

#[cfg(test)]
mod tests;

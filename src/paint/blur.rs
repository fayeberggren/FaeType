//! Gaussian blurs (W3C Filter Effects 1, `feGaussianBlur`).
//!
//! A blur convolves premultiplied colours, along each axis on its own, with
//! the Gaussian exp(−x² / 2σ²) at whole pixels, over the sum of these
//! values: the standard's convolution with weights that add up to 1, which
//! changes nothing where σ is 0.
//!
//! Up to a σ of 1,8 a pixel is the weighted sum of its neighbours less than
//! 5σ away, up to 17 of them. A wider Gaussian is one of σ / √2 applied
//! twice, and what the first gives is needed only at samples σ / 1,45 apart:
//! each pixel is given to the nine samples nearest to it, weighted by the
//! narrower Gaussian of its distance to each, and each pixel of the result is
//! taken from the nine nearest to it alike. So a pixel takes no more work
//! under a wider blur, and what runs along the second axis runs over the
//! first one's samples, of which a wider blur has fewer.
//!
//! No picture brings a pixel further from the exact convolution than
//! 5,2 × 10⁻⁵ of the values' range along an axis: along both, 0,03 steps of 8
//! bits, or 0,18 where linear light is then encoded as sRGB.
//!
//! The samples lie at whole multiples of their distance from the device's
//! origin, and every sum adds in the order of the positions. So a pixel's bits
//! depend on where it is and on the pixels in reach of it, and not on which
//! others a blur reads or writes.

use std::array::from_fn;
use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::Range;

use super::Bounds;
use super::pixels::{Block, LANES, Plane, blocks};
use crate::simd::{Kernel, Task};

#[cfg(test)]
mod tests;

/// The widest σ whose samples are the pixels themselves.
const NARROW: f64 = 1.8;

/// The samples to a σ past it.
const DENSITY: f64 = 1.45;

/// How many deviations from its middle the Gaussian of pixels ends.
const END: f64 = 5.0;

/// The widest σ told from wider ones, which leave nothing of a picture.
const WIDEST: f64 = (1 << 24) as f64;

/// The samples a sum takes at a time.
const TAPS: usize = 9;

/// Eight neighbouring values of a row, aligned as a [`Block`]'s are. A build
/// for x86-64-v2 moves eight unaligned ones as two fours, in the AVX2 kernel
/// too, and a wide blur of 128² px or more then takes 1,6 to 1,9 times the
/// instructions.
#[derive(Clone, Copy, Debug, Default)]
#[repr(align(32))]
struct Lane([f32; LANES]);

/// Pixels or samples along an axis.
type Span = Range<i64>;

/// The number of pixels or samples in `span`. O(1).
fn length(span: &Span) -> usize {
    (span.end - span.start) as usize
}

/// The least span that holds both. O(1).
fn union(a: &Span, b: &Span) -> Span {
    a.start.min(b.start)..a.end.max(b.end)
}

/// A blur along one axis.
#[derive(Clone, Copy, Debug)]
struct Axis {
    /// The pixels from a sample to the next, 1 where they are the samples.
    spacing: f64,
    /// The deviation of a sum's weights, in samples.
    deviation: f64,
    /// How many times [`TAPS`] samples a sum takes.
    rounds: usize,
}

/// The samples a pixel is given to and taken from: those from `first` on, by
/// their weights.
#[derive(Clone, Copy, Debug)]
struct Link {
    first: i64,
    weights: [[f32; TAPS]; 2],
}

impl Axis {
    /// That of σ `sigma`, a negative one or NaN as 0. O(1).
    fn new(sigma: f64) -> Axis {
        // Of a Gaussian up to 0,2 only the middle is less than 5σ away.
        let sigma = if sigma > 0.1 { sigma.min(WIDEST) } else { 0.1 };
        if sigma <= NARROW {
            Axis {
                spacing: 1.0,
                deviation: sigma,
                rounds: if sigma <= 1.0 { 1 } else { 2 },
            }
        } else {
            Axis {
                spacing: sigma / DENSITY,
                deviation: DENSITY * FRAC_1_SQRT_2,
                rounds: 1,
            }
        }
    }

    /// Whether the pixels are the samples, and none is given to others.
    fn is_narrow(&self) -> bool {
        self.spacing == 1.0
    }

    /// What a value counts for in the samples it is given to, which lie
    /// further apart than the pixels.
    fn scale(&self) -> f32 {
        (1.0 / self.spacing) as f32
    }

    /// The most pixels from one of the result to one it depends on. O(1).
    fn reach(&self) -> i32 {
        if self.is_narrow() {
            (END * self.deviation).ceil() as i32 - 1
        } else {
            (TAPS as f64 * self.spacing).ceil() as i32
        }
    }

    /// The first of the samples `pixel` is linked to. O(1).
    fn first(&self, pixel: i64) -> i64 {
        (pixel as f64 / self.spacing).round() as i64 - (self.rounds * TAPS / 2) as i64
    }

    /// The samples `pixels` are linked to. O(1).
    fn samples(&self, pixels: &Span) -> Span {
        self.first(pixels.start)..self.first(pixels.end - 1) + (self.rounds * TAPS) as i64
    }

    /// The links of `pixels`. O(n) for its n pixels.
    fn links(&self, pixels: &Span) -> Links {
        let taps = self.rounds * TAPS;
        let middle = (taps / 2) as i32;
        let bell: [f64; 2 * TAPS] = from_fn(|tap| {
            let away = f64::from(tap as i32 - middle) / self.deviation;
            let within = tap < taps && away.abs() < END;
            if within {
                (-0.5 * away * away).exp()
            } else {
                0.0
            }
        });
        let link = |pixel: i64| {
            let first = self.first(pixel);
            let past = pixel as f64 / self.spacing - (first + i64::from(middle)) as f64;
            // Moving a Gaussian multiplies it by the powers of a ratio, and by
            // a factor that dividing by the sum takes out.
            let ratio = (past / (self.deviation * self.deviation)).exp();
            let mut power = ratio.powi(-middle);
            let weights = bell.map(|weight| {
                let weight = weight * power;
                power *= ratio;
                weight
            });
            let sum: f64 = weights.iter().sum();
            let weight = |tap: usize| (weights[tap] / sum) as f32;
            Link {
                first,
                weights: from_fn(|round| from_fn(|tap| weight(round * TAPS + tap))),
            }
        };
        Links {
            start: pixels.start,
            each: pixels.clone().map(link).collect(),
        }
    }
}

/// The links of the pixels from `start` on.
struct Links {
    start: i64,
    each: Vec<Link>,
}

impl Links {
    /// `pixels`, all among them, each with its link. O(1), and for each.
    fn of(&self, pixels: &Span) -> impl Iterator<Item = (i64, &Link)> {
        let skip = (pixels.start - self.start) as usize;
        pixels.clone().zip(&self.each[skip..])
    }
}

/// Values over rows and columns of pixels or of samples.
struct Sheet {
    rows: Span,
    columns: Span,
    /// The eights of a row, which hold its columns from the first on.
    width: usize,
    /// The rows, zeros after them up to a multiple of eight.
    values: Vec<Lane>,
}

impl Sheet {
    /// One of no rows, in memory for `lanes` eights.
    fn new(lanes: usize) -> Sheet {
        Sheet {
            rows: 0..0,
            columns: 0..0,
            width: 0,
            values: Vec::with_capacity(lanes),
        }
    }

    /// The eights of one of `rows` and `columns`. O(1).
    fn lanes(rows: usize, columns: usize) -> usize {
        rows.next_multiple_of(LANES) * columns.div_ceil(LANES)
    }

    /// Makes it zeros over `rows` and `columns`. O(n) for n values.
    #[inline(always)]
    fn reset(&mut self, rows: &Span, columns: &Span) {
        let lanes = Sheet::lanes(length(rows), length(columns));
        (self.rows, self.columns) = (rows.clone(), columns.clone());
        self.width = length(columns).div_ceil(LANES);
        self.values.clear();
        self.values.resize(lanes, Lane::default());
    }

    /// The rows from `row` on. O(1).
    #[inline(always)]
    fn from(&self, row: i64) -> impl Iterator<Item = &[Lane]> {
        let start = (row - self.rows.start) as usize * self.width;
        self.values[start..].chunks_exact(self.width)
    }

    /// The row at `row`. O(1).
    #[inline(always)]
    fn row_mut(&mut self, row: i64) -> &mut [Lane] {
        let start = (row - self.rows.start) as usize * self.width;
        &mut self.values[start..start + self.width]
    }

    /// Adds `line`, a whole row's values, `scale` times to the rows of
    /// `link`. O(n) for its n values.
    #[inline(always)]
    fn give(&mut self, line: &[Lane], link: &Link, scale: f32) {
        let width = line.len();
        let start = (link.first - self.rows.start) as usize * width;
        let mut rows = self.values[start..start + TAPS * width].chunks_exact_mut(width);
        let mut rows: [&mut [Lane]; TAPS] =
            from_fn(|_| &mut rows.next().expect("a row to each tap")[..width]);
        let weights = link.weights[0].map(|weight| [weight * scale; LANES]);
        for (at, Lane(from)) in line.iter().copied().enumerate() {
            for (row, weights) in rows.iter_mut().zip(&weights) {
                let to = row[at].0;
                row[at].0 = from_fn(|i| to[i] + weights[i] * from[i]);
            }
        }
    }

    /// Makes it `from`, whose rows become its columns. O(n) for the n values.
    #[inline(always)]
    fn turn(&mut self, from: &Sheet) {
        self.reset(&from.columns, &from.rows);
        for (at, group) in from.values.chunks_exact(from.width * LANES).enumerate() {
            let to = self.values.chunks_exact_mut(self.width * LANES);
            for (column, to) in to.enumerate() {
                let mut to = to.chunks_exact_mut(self.width).map(|row| &mut row[at]);
                let to: [&mut Lane; LANES] = from_fn(|_| to.next().expect("eight rows"));
                for i in 0..LANES {
                    let from = &group[i * from.width + column].0;
                    for j in 0..LANES {
                        to[j].0[i] = from[j];
                    }
                }
            }
        }
    }
}

/// Makes `line` the sum of as many `rows`, of what `eight` gives of each eight,
/// as there are `weights`, each by its own. O(n t) for its n values and t
/// weights.
#[inline(always)]
fn take<'a, T: 'a>(
    mut rows: impl Iterator<Item = &'a [T]>,
    eight: impl Fn(&T) -> [f32; LANES],
    weights: &[[f32; TAPS]],
    line: &mut [Lane],
) {
    let width = line.len();
    for (round, weights) in weights.iter().enumerate() {
        let rows: [&[T]; TAPS] = from_fn(|_| &rows.next().expect("a row to each tap")[..width]);
        let weights = weights.map(|weight| [weight; LANES]);
        for (at, to) in line.iter_mut().enumerate() {
            let mut sum = if round == 0 { [0.0; LANES] } else { to.0 };
            for (row, weights) in rows.iter().zip(&weights) {
                let from = eight(&row[at]);
                sum = from_fn(|i| sum[i] + weights[i] * from[i]);
            }
            to.0 = sum;
        }
    }
}

/// A blur, σ per axis in device pixels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Blur([Axis; 2]);

impl Blur {
    pub fn new(sigma: [f64; 2]) -> Blur {
        Blur(sigma.map(Axis::new))
    }

    /// Whether it changes no pixel.
    pub fn is_none(&self) -> bool {
        self.0.iter().all(|axis| axis.reach() == 0)
    }

    /// The pixels in reach of `bounds`: those that these pixels of the result
    /// depend on, and those of the result that depend on these. O(1).
    pub fn around(&self, bounds: Bounds) -> Bounds {
        if bounds.is_empty() {
            return Bounds::EMPTY;
        }
        let [x, y] = self.0.map(|axis| axis.reach());
        Bounds::new([
            bounds.x0.saturating_sub(x),
            bounds.y0.saturating_sub(y),
            bounds.x1.saturating_add(x),
            bounds.y1.saturating_add(y),
        ])
    }
}

/// A blur of some components of some pixels, and what it takes of a picture's
/// limits.
pub(super) struct Pass {
    axes: [Axis; 2],
    components: Range<usize>,
    ink: Bounds,
    target: Bounds,
    /// The pixels of `ink` and of `target` along each axis, across those of
    /// whole blocks, and the samples they are linked to.
    from: [Span; 2],
    to: [Span; 2],
    samples: [Span; 2],
}

impl Pass {
    /// `blur` of the `components` of the pixels `ink`, for the pixels
    /// `target`; neither is empty. O(1).
    pub fn new(blur: Blur, components: Range<usize>, ink: Bounds, target: Bounds) -> Pass {
        let spans = |bounds: &Bounds| {
            let (across, lanes) = (blocks(bounds), LANES as i64);
            [
                i64::from(across.start) * lanes..i64::from(across.end) * lanes,
                i64::from(bounds.y0)..i64::from(bounds.y1),
            ]
        };
        let (axes, from, to) = (blur.0, spans(&ink), spans(&target));
        Pass {
            axes,
            components,
            ink,
            target,
            samples: from_fn(|axis| axes[axis].samples(&union(&from[axis], &to[axis]))),
            from,
            to,
        }
    }

    /// The pixel operations it takes: one for each four sums of nine values,
    /// a value read as one. O(1).
    pub fn operations(&self) -> u64 {
        let [x, y] = self.axes.map(|axis| axis.rounds as u64);
        let count = |spans: &[Span; 2]| spans.each_ref().map(|span| length(span) as u64);
        let (from, to, samples) = (count(&self.from), count(&self.to), count(&self.samples));
        let across = samples[1] * (from[0] + to[0]) * x;
        let down = (from[0] * from[1] + to[0] * to[1]) * y;
        (across + down) * self.components.len() as u64 / 4
    }

    /// The eights of its longest line, of at most three, and of its largest
    /// [`Sheet`]. O(1).
    fn lanes(&self) -> [usize; 2] {
        let widths = [&self.from, &self.to, &self.samples].map(|spans| length(&spans[0]));
        let width = widths.into_iter().fold(0, usize::max);
        let sheet = Sheet::lanes(length(&self.samples[1]), width);
        [width.div_ceil(LANES), sheet]
    }

    /// The bytes it works in. O(1).
    pub fn bytes(&self) -> u64 {
        let [line, sheet] = self.lanes();
        let sheets = if self.axes[0].is_narrow() { 1 } else { 2 };
        let lanes = (3 * line + sheets * sheet) * size_of::<Lane>();
        let links = |axis: usize| length(&union(&self.from[axis], &self.to[axis]));
        (lanes + (links(0) + links(1)) * size_of::<Link>()) as u64
    }

    /// Sets the components of the target's pixels in `result` to those of
    /// `input` blurred, and leaves anything in these ones' blocks past the
    /// target's sides. O(p) for the p pixels read and written.
    pub fn run(&self, kernel: Kernel, input: &Plane<Block>, result: &mut Plane<Block>) {
        kernel.run(Run(self, input, result));
    }
}

/// [`Pass::run`]'s loops.
struct Run<'a>(&'a Pass, &'a Plane<Block>, &'a mut Plane<Block>);

impl Task for Run<'_> {
    #[inline(always)]
    fn run(self) {
        let Run(pass, input, result) = self;
        let ([x, y], [from_x, from_y]) = (&pass.axes, &pass.from);
        let ([to_x, to_y], [samples_x, samples_y]) = (&pass.to, &pass.samples);
        let links_x = x.links(&union(from_x, to_x));
        let links_y = y.links(&union(from_y, to_y));
        let [_, lanes] = pass.lanes();
        let mut sheet = Sheet::new(lanes);
        let mut turned = Sheet::new(if x.is_narrow() { 0 } else { lanes });
        // A row's narrow sums take its place.
        let columns = if x.is_narrow() {
            &union(from_x, to_x)
        } else {
            from_x
        };
        let skip = (from_x.start - columns.start) as usize / LANES;
        let line = |columns: &Span| vec![Lane::default(); length(columns).div_ceil(LANES)];
        let (mut read, mut taken) = (line(columns), line(to_x));
        for component in pass.components.clone() {
            // The rows, or the samples down the columns that they are given to.
            sheet.reset(samples_y, columns);
            for (row, link) in links_y.of(from_y) {
                let line = if y.is_narrow() {
                    sheet.row_mut(row)
                } else {
                    &mut read[..]
                };
                let pixels = input.span(row as i32, &pass.ink);
                for (to, from) in line[skip..].iter_mut().zip(pixels) {
                    to.0 = from.0[component];
                }
                if !y.is_narrow() {
                    sheet.give(&read, link, y.scale());
                }
            }
            // These blurred along themselves, from the target's first column on.
            if x.is_narrow() {
                let (_, link) = links_x.of(to_x).next().expect("a column");
                let [first, own] =
                    [link.first, columns.start].map(|at| (at - samples_x.start) as usize);
                // A row between zeros, up to its samples' sides.
                let mut flat = vec![0.0; length(samples_x)];
                for row in samples_y.clone() {
                    let row = sheet.row_mut(row);
                    for (to, from) in flat[own..].as_chunks_mut().0.iter_mut().zip(&*row) {
                        *to = from.0;
                    }
                    let moved = (0..).map(|tap| flat[first + tap..].as_chunks::<LANES>().0);
                    take(moved, |eight| *eight, &link.weights[..x.rounds], &mut taken);
                    row[..taken.len()].copy_from_slice(&taken);
                }
            } else {
                turned.turn(&sheet);
                sheet.reset(samples_x, samples_y);
                for (row, link) in links_x.of(from_x) {
                    sheet.give(turned.row_mut(row), link, x.scale());
                }
                turned.reset(to_x, samples_y);
                for (row, link) in links_x.of(to_x) {
                    let rows = sheet.from(link.first);
                    take(
                        rows,
                        |lane| lane.0,
                        &link.weights[..x.rounds],
                        turned.row_mut(row),
                    );
                }
                sheet.turn(&turned);
            }
            // The rows of the result, taken from them.
            for (row, link) in links_y.of(to_y) {
                let rows = sheet.from(link.first);
                take(rows, |lane| lane.0, &link.weights[..y.rounds], &mut taken);
                let to = result.span_mut(row as i32, &pass.target);
                for (to, from) in to.iter_mut().zip(&taken) {
                    to.0[component] = from.0;
                }
            }
        }
    }
}

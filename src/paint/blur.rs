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

use super::pixels::{Block, CLEAR, LANES, blocks, lanes};
use super::tiles::{COLUMNS, Pixels, ROWS, Tiles, places};
use super::{BAND, Bounds, Pixel};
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

/// Eight neighbouring values of a row, aligned as a [`Block`]'s are. Without
/// 32-byte alignment, a wide blur of 128² px or more takes 1,6 to 1,9 times the
/// instructions.
#[derive(Clone, Copy, Debug, Default)]
#[repr(align(32))]
struct Lane([f32; LANES]);

/// Eight rows of eight values, or eight columns.
type Cell = [Lane; LANES];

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

    /// The first row past those that the rows before `row` depend on. O(1).
    fn needs(&self, row: i64) -> i64 {
        if self.is_narrow() {
            self.first(row - 1) + (self.rounds * TAPS) as i64
        } else {
            row + i64::from(self.reach())
        }
    }

    /// The Gaussian at the samples around one of them. O(1).
    fn bell(&self) -> Bell {
        let taps = self.rounds * TAPS;
        let middle = (taps / 2) as i32;
        Bell(from_fn(|tap| {
            let away = f64::from(tap as i32 - middle) / self.deviation;
            let within = tap < taps && away.abs() < END;
            if within {
                (-0.5 * away * away).exp()
            } else {
                0.0
            }
        }))
    }

    /// The link of `pixel`, from the axis' own `bell`. O(1).
    fn link(&self, Bell(bell): &Bell, pixel: i64) -> Link {
        let middle = (self.rounds * TAPS / 2) as i32;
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
    }
}

/// The weights of an axis' samples around one at a pixel, before they add up to 1.
#[derive(Clone, Copy, Debug)]
struct Bell([f64; 2 * TAPS]);

/// The links of the pixels from `start` on.
#[derive(Debug)]
struct Links {
    start: i64,
    each: Vec<Link>,
}

impl Links {
    /// Those of `pixels` along `axis`, or of the first alone where they are narrow. O(n)
    /// for its n pixels.
    fn new(axis: &Axis, mut pixels: Span) -> Links {
        let bell = axis.bell();
        if axis.is_narrow() {
            pixels.end = pixels.start + 1;
        }
        Links {
            start: pixels.start,
            each: pixels.map(|pixel| axis.link(&bell, pixel)).collect(),
        }
    }

    /// Those of the eight pixels from `pixel` on, by the samples from `start` on, their
    /// weights `scale` times. O(1).
    #[inline(always)]
    fn eight(&self, pixel: i64, start: i64, scale: f32) -> [Wide; LANES] {
        let mut eight = [Wide::NONE; LANES];
        let each = &self.each[(pixel - self.start) as usize..][..LANES];
        for (wide, link) in eight.iter_mut().zip(each) {
            *wide = link.wide(start, scale);
        }
        eight
    }
}

/// A link with its samples counted from the first of a column, and each weight for eight
/// values.
#[derive(Clone, Copy)]
struct Wide {
    first: i64,
    weights: [[Lane; TAPS]; 2],
}

impl Wide {
    const NONE: Wide = Wide {
        first: 0,
        weights: [[Lane([0.0; LANES]); TAPS]; 2],
    };
}

impl Link {
    /// It by the samples from `start` on, its weights `scale` times. O(1).
    #[inline(always)]
    fn wide(&self, start: i64, scale: f32) -> Wide {
        let mut wide = Wide::NONE;
        wide.first = self.first - start;
        for (wide, weights) in wide.weights.iter_mut().zip(&self.weights) {
            for (wide, weight) in wide.iter_mut().zip(weights) {
                *wide = Lane([weight * scale; LANES]);
            }
        }
        wide
    }
}

/// Rows of values in columns of eight, each column's rows one after another. Rows go at
/// the top and come at the bottom.
#[derive(Debug)]
struct Sheet {
    rows: Span,
    /// The rows that a column has room for, seven more than it holds: so eight can
    /// always be written at once.
    height: usize,
    values: Vec<Lane>,
}

impl Sheet {
    /// The rows that one takes room for, to hold `rows`. O(1).
    fn height(rows: usize) -> usize {
        rows + LANES - 1
    }

    /// One of no rows before `first`, of `columns`, with room for `rows`. O(n) for its n
    /// values.
    fn new(first: i64, columns: usize, rows: usize) -> Sheet {
        let height = Sheet::height(rows);
        Sheet {
            rows: first..first,
            height,
            values: vec![Lane::default(); columns * height],
        }
    }

    /// Lets the rows before `start` go, and has those before `end` that it had not
    /// come as zeros. O(n) for the n values it had and has.
    #[inline(always)]
    fn slide(&mut self, start: i64, end: i64) {
        let had = length(&self.rows);
        let start = start.max(self.rows.start);
        let gone = had.min((start - self.rows.start) as usize);
        self.rows = start..end.max(self.rows.end).max(start);
        let has = length(&self.rows);
        for column in self.values.chunks_exact_mut(self.height) {
            column.copy_within(gone..had, 0);
            column[had - gone..has].fill(Lane::default());
        }
    }

    /// The rows of a column. O(1).
    #[inline(always)]
    fn column(&self, at: usize) -> &[Lane] {
        &self.values[at * self.height..][..self.height]
    }

    /// [`Self::column`], to write. O(1).
    #[inline(always)]
    fn column_mut(&mut self, at: usize) -> &mut [Lane] {
        &mut self.values[at * self.height..][..self.height]
    }
}

/// The columns of `cell` as rows. O(1).
#[inline(always)]
fn turned(cell: &Cell) -> Cell {
    let mut cell = *cell;
    for i in [0, 2, 4, 6] {
        let (a, b) = (cell[i].0, cell[i + 1].0);
        cell[i].0 = [a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]];
        cell[i + 1].0 = [a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]];
    }
    let from = cell;
    for i in [0, 4] {
        for j in [0, 1] {
            let (a, b) = (from[i + j].0, from[i + j + 2].0);
            cell[i + 2 * j].0 = [a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]];
            cell[i + 2 * j + 1].0 = [a[2], a[3], b[2], b[3], a[6], a[7], b[6], b[7]];
        }
    }
    let from = cell;
    for i in 0..4 {
        let (a, b) = (from[i].0, from[i + 4].0);
        cell[i].0 = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
        cell[i + 4].0 = [a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]];
    }
    cell
}

impl Axis {
    /// Gives the values `own` of `cell` along the axis to the samples of `column`, by
    /// their `links`. O(1).
    #[inline(always)]
    fn give(&self, cell: &Cell, own: Range<usize>, links: &[Wide; LANES], column: &mut [Lane]) {
        if self.is_narrow() {
            // The middle one is the value itself.
            let skip = links[own.start].first + (self.rounds * TAPS / 2) as i64;
            for (to, from) in column[skip as usize..].iter_mut().zip(&cell[own]) {
                *to = *from;
            }
            return;
        }
        let (cell, links) = (&cell[own.clone()], &links[own]);
        let mut at = 0;
        while at < cell.len() {
            // Those given to the same samples.
            let first = links[at].first;
            let Some(samples) = column[first as usize..].first_chunk_mut::<TAPS>() else {
                return;
            };
            let mut sums = *samples;
            while at < cell.len() && links[at].first == first {
                for tap in 0..TAPS {
                    let (sum, weight) = (sums[tap].0, &links[at].weights[0][tap].0);
                    sums[tap].0 = lanes(|i| sum[i] + weight[i] * cell[at].0[i]);
                }
                at += 1;
            }
            *samples = sums;
        }
    }

    /// Takes the values `own` of `cell` along the axis from the samples of `column`, by
    /// their `links`. O(1).
    #[inline(always)]
    fn take(&self, column: &[Lane], links: &[Wide; LANES], own: Range<usize>, cell: &mut Cell) {
        if self.is_narrow() {
            // All have the same weights.
            let first = links[own.start].first as usize;
            for round in 0..self.rounds {
                let weights = links[own.start].weights[round];
                let samples = column[first + round * TAPS..].windows(TAPS);
                for (to, samples) in cell[own.clone()].iter_mut().zip(samples) {
                    let mut sum = if round == 0 { [0.0; LANES] } else { to.0 };
                    for tap in 0..TAPS {
                        sum = lanes(|i| sum[i] + weights[tap].0[i] * samples[tap].0[i]);
                    }
                    to.0 = sum;
                }
            }
            return;
        }
        let (cell, links) = (&mut cell[own.clone()], &links[own]);
        let mut at = 0;
        while at < cell.len() {
            let first = links[at].first;
            let Some(samples) = column[first as usize..].first_chunk::<TAPS>() else {
                return;
            };
            let samples = *samples;
            while at < cell.len() && links[at].first == first {
                let mut sum = [0.0; LANES];
                for tap in 0..TAPS {
                    let weight = &links[at].weights[0][tap].0;
                    sum = lanes(|i| sum[i] + weight[i] * samples[tap].0[i]);
                }
                cell[at].0 = sum;
                at += 1;
            }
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
#[derive(Clone, Debug)]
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
        let across = samples[1]
            .saturating_mul(from[0].saturating_add(to[0]))
            .saturating_mul(x);
        let down = from[0]
            .saturating_mul(from[1])
            .saturating_add(to[0].saturating_mul(to[1]))
            .saturating_mul(y);
        across
            .saturating_add(down)
            .saturating_mul(self.components.len() as u64)
            / 4
    }

    /// How many rows past one of the result it reads for it. O(1).
    pub fn past(&self) -> i32 {
        self.axes[1].needs(0) as i32
    }

    /// The eights of a row read and of one written. O(1).
    fn widths(&self) -> [usize; 2] {
        [&self.from, &self.to].map(|spans| length(&spans[0]) / LANES)
    }

    /// The most rows of samples that still take from the rows read, and that rows are
    /// still taken from, at most [`BAND`] at a time. O(1).
    fn rows(&self) -> [usize; 2] {
        let y = &self.axes[1];
        let (band, all) = ((BAND as f64 / y.spacing).ceil() as usize, &self.samples[1]);
        // Before the first row is written, as many as both ends of its reach hold.
        [band + 3 * TAPS + 3, band + y.rounds * TAPS + 1].map(|rows| rows.min(length(all)))
    }

    /// The most bytes it works in. O(1).
    pub fn bytes(&self) -> u64 {
        let ([from, to], [given, taken]) = (self.widths(), self.rows());
        let components = self.components.len() as u64;
        let sheets = (Sheet::height(given) as u64)
            .saturating_mul(from as u64)
            .saturating_add((Sheet::height(taken) as u64).saturating_mul(to as u64))
            .saturating_mul(components)
            .saturating_mul(size_of::<Lane>() as u64);
        let (along, links) = if self.axes[0].is_narrow() {
            (
                (length(&self.samples[0]) as u64).saturating_mul(size_of::<f32>() as u64),
                1_u64,
            )
        } else {
            let eights = given.min(taken).div_ceil(LANES) as u64;
            let lanes = eights
                .saturating_mul(length(&self.samples[0]) as u64)
                .saturating_mul(components);
            (
                lanes.saturating_mul(size_of::<Lane>() as u64),
                length(&self.columns()) as u64,
            )
        };
        sheets
            .saturating_add(along)
            .saturating_add(links.saturating_mul(size_of::<Link>() as u64))
    }

    /// The columns it reads and writes. O(1).
    fn columns(&self) -> Span {
        union(&self.from[0], &self.to[0])
    }
}

/// What becomes of the pixels of a blur.
#[derive(Clone, Copy, Debug)]
pub(super) enum After {
    /// Nothing.
    #[cfg(test)]
    Keep,
    /// Alphas are clamped to 0 to 1, and colours to 0 to the alpha.
    Clamp,
    /// Each is the part of this colour that its alpha is.
    Tint(Pixel),
}

/// A [`Pass`] whose rows come and go: what they were given to, and what the next
/// ones are taken from.
#[derive(Debug)]
pub(super) struct Blurring {
    pass: Pass,
    after: After,
    columns: Links,
    down: Bell,
    /// The first row not read yet, the first not written, and the first sample down
    /// the columns that is not blurred along its row yet.
    read: i64,
    written: i64,
    ready: i64,
    /// The samples from `ready` on, which rows are given to, each component's column
    /// after another's; and which eights across have been given anything.
    given: Sheet,
    held: Range<usize>,
    /// Those that are blurred along their rows, and that rows are taken from.
    blurred: Sheet,
    /// The samples along eight rows at a time, while these are blurred.
    along: Vec<Lane>,
}

impl Blurring {
    /// `pass` before its first row. O(n) for the n values it works in.
    pub fn new(pass: Pass, after: After) -> Blurring {
        let [x, y] = &pass.axes;
        let ([_, from], [_, to]) = (&pass.from, &pass.to);
        let ready = if y.is_narrow() {
            from.start
        } else {
            y.first(from.start)
        };
        let [own, other] = pass.widths().map(|width| width * pass.components.len());
        let [given, taken] = pass.rows();
        Blurring {
            columns: Links::new(x, pass.columns()),
            down: y.bell(),
            read: from.start,
            written: to.start,
            ready,
            given: Sheet::new(ready, own, given),
            held: Range {
                start: usize::MAX,
                end: 0,
            },
            blurred: Sheet::new(y.first(to.start), other, taken),
            along: Vec::new(),
            after,
            pass,
        }
    }

    /// Writes to `result` the rows before `to` that it has not written yet, all of its
    /// next tiles' but at its ends, from the rows of `image` that these depend on. O(p)
    /// for the p pixels read and written.
    pub fn run<'a>(&mut self, kernel: Kernel, image: &Tiles<'a>, result: &mut Tiles<'a>, to: i64) {
        kernel.run(Rows {
            blur: self,
            image,
            result,
            to,
        });
    }

    /// The first row of the result that it reads more for; no row once it has read all.
    /// O(1).
    pub fn next(&self) -> i64 {
        let more = self.read < self.pass.from[1].end;
        if more {
            self.read - i64::from(self.pass.past())
        } else {
            i64::MAX
        }
    }

    /// The links of the rows `own` of a tile whose first is `top`, or of the first of
    /// them alone where they are narrow, by the samples from `start` on, their weights
    /// `scale` times. O(1).
    #[inline(always)]
    fn links(&self, top: i64, own: &Range<usize>, start: i64, scale: f32) -> [Wide; LANES] {
        let mut links = [Wide::NONE; LANES];
        let one = self.pass.axes[1].is_narrow();
        let end = if one { own.start + 1 } else { own.end };
        for (r, link) in links.iter_mut().enumerate().take(end).skip(own.start) {
            *link = (self.pass.axes[1].link(&self.down, top + r as i64)).wide(start, scale);
        }
        links
    }

    /// Reads the rows of `image` before `to`, giving them to their samples. O(p) for the
    /// p pixels.
    #[inline(always)]
    fn read(&mut self, image: &Tiles, to: i64) {
        if self.read >= to {
            return;
        }
        let (y, [width, _]) = (self.pass.axes[1], self.pass.widths());
        let end = if y.is_narrow() {
            to
        } else {
            y.first(to - 1) + TAPS as i64
        };
        self.given.slide(self.ready, end);
        let components = self.pass.components.clone();
        let first = blocks(&self.pass.ink).start;
        let [across, _] = places(&self.pass.ink);
        while self.read < to {
            let (rows, top, own) = tile_rows(self.read..to);
            self.read = rows.end;
            let links = self.links(top, &own, self.given.rows.start, y.scale());
            for x in across.clone() {
                let mut one = CLEAR;
                let pixels = image.look([x, (top / ROWS as i64) as i32], &mut one);
                if pixels.len() == 1 && pixels[0].is_clear() {
                    continue;
                }
                for c in 0..COLUMNS {
                    let at = (x * COLUMNS as i32 + c as i32 - first) as usize;
                    if at >= width {
                        continue;
                    }
                    self.held = self.held.start.min(at)..self.held.end.max(at + 1);
                    for (k, component) in components.clone().enumerate() {
                        let mut cell = Cell::default();
                        for (r, lane) in cell.iter_mut().enumerate() {
                            let block: &Block = &pixels[(r * COLUMNS + c) & (pixels.len() - 1)];
                            lane.0 = block.0[component];
                        }
                        let column = self.given.column_mut(at * components.len() + k);
                        y.give(&cell, own.clone(), &links, column);
                    }
                }
            }
        }
    }

    /// Blurs the samples in `rows` along themselves by a narrow axis, each row alone, as
    /// all of its pixels have the same weights. O(n) for their n values.
    #[inline(always)]
    fn along_each(&mut self, rows: Span) {
        let (x, samples) = (self.pass.axes[0], self.pass.samples[0].clone());
        let (count, [_, other]) = (self.pass.components.len(), self.pass.widths());
        let from = (rows.start - self.given.rows.start) as usize;
        let to = (rows.start - self.blurred.rows.start) as usize;
        let own = (self.pass.from[0].start - samples.start) as usize;
        let first = (x.first(self.pass.to[0].start) - samples.start) as usize;
        let all = self.columns.each[0].weights;
        let mut line = vec![0.0; length(&samples)];
        for k in 0..count {
            for row in 0..length(&rows) {
                for at in self.held.clone() {
                    let Lane(values) = self.given.column(at * count + k)[from + row];
                    line[own + at * LANES..][..LANES].copy_from_slice(&values);
                }
                for (round, weights) in all[..x.rounds].iter().enumerate() {
                    let weights = *weights;
                    let samples = line[first + round * TAPS..].windows(TAPS + LANES - 1);
                    for (at, samples) in (0..other).zip(samples.step_by(LANES)) {
                        let Lane(to) = &mut self.blurred.column_mut(at * count + k)[to + row];
                        let mut sum = if round == 0 { [0.0; LANES] } else { *to };
                        for tap in 0..TAPS {
                            sum = lanes(|i| sum[i] + weights[tap] * samples[tap + i]);
                        }
                        *to = sum;
                    }
                }
            }
        }
    }

    /// Blurs the samples in `rows` along themselves by a wide axis, eight rows at a time.
    /// O(n) for their n values.
    #[inline(always)]
    fn along(&mut self, rows: Span) {
        let (x, samples) = (self.pass.axes[0], self.pass.samples[0].clone());
        let (count, line) = (self.pass.components.len(), length(&samples));
        let [_, other] = self.pass.widths();
        let from = (rows.start - self.given.rows.start) as usize;
        let to = (rows.start - self.blurred.rows.start) as usize;
        let (rows, side) = (length(&rows), LANES as i64);
        let eights = rows.div_ceil(LANES);
        let needed = eights * count * line;
        self.along.clear();
        if needed > self.along.capacity() {
            self.along.reserve_exact(needed);
        }
        self.along.resize(needed, Lane::default());
        for at in self.held.clone() {
            let first = self.pass.from[0].start + at as i64 * side;
            let links = self.columns.eight(first, samples.start, x.scale());
            for (i, line) in self.along.chunks_exact_mut(line).enumerate() {
                let (group, k) = (i / count, i % count);
                let column = &self.given.column(at * count + k)[from + group * LANES..];
                let mut cell = Cell::default();
                let own = (rows - group * LANES).min(LANES);
                for (to, from) in cell[..own].iter_mut().zip(column) {
                    *to = *from;
                }
                x.give(&turned(&cell), 0..LANES, &links, line);
            }
        }
        for at in 0..other {
            let first = self.pass.to[0].start + at as i64 * side;
            let links = self.columns.eight(first, samples.start, 1.0);
            for (i, line) in self.along.chunks_exact(line).enumerate() {
                let (group, k) = (i / count, i % count);
                let mut cell = Cell::default();
                x.take(line, &links, 0..LANES, &mut cell);
                let column = &mut self.blurred.column_mut(at * count + k)[to + group * LANES..];
                if let Some(own) = column.first_chunk_mut() {
                    *own = turned(&cell);
                }
            }
        }
    }

    /// Writes the rows before `to` to `result`. O(p) for the p pixels.
    #[inline(always)]
    fn write(&mut self, result: &mut Tiles, to: i64) {
        let (y, [_, width]) = (self.pass.axes[1], self.pass.widths());
        let components = self.pass.components.clone();
        let first = blocks(&self.pass.target).start;
        let [across, _] = places(&self.pass.target);
        while self.written < to {
            let (rows, top, own) = tile_rows(self.written..to);
            self.written = rows.end;
            let links = self.links(top, &own, self.blurred.rows.start, 1.0);
            // The components it doesn't blur stay zeros.
            let mut cells = [Cell::default(); 4];
            for x in across.clone() {
                let mut pixels: Pixels = [CLEAR; COLUMNS * ROWS];
                for c in 0..COLUMNS {
                    let at = (x * COLUMNS as i32 + c as i32 - first) as usize;
                    if at >= width {
                        continue;
                    }
                    for (k, component) in components.clone().enumerate() {
                        let column = self.blurred.column(at * components.len() + k);
                        y.take(column, &links, own.clone(), &mut cells[component]);
                    }
                    for r in own.clone() {
                        let block = Block::of(|component| cells[component][r].0);
                        if block.is_clear() {
                            continue;
                        }
                        pixels[r * COLUMNS + c] = match &self.after {
                            #[cfg(test)]
                            After::Keep => block,
                            After::Clamp => block.clamped(),
                            After::Tint(color) => block.tinted(color),
                        };
                    }
                }
                let place = [x, (top / ROWS as i64) as i32];
                result.put(place, &mut pixels, COLUMNS * ROWS);
            }
        }
    }
}

/// Those of `rows` that the first one's row of tiles has, that tile's first row, and
/// which of its own they are. O(1).
#[inline(always)]
fn tile_rows(rows: Span) -> (Span, i64, Range<usize>) {
    let top = rows.start.div_euclid(ROWS as i64) * ROWS as i64;
    let end = rows.end.min(top + ROWS as i64);
    let own = (rows.start - top) as usize..(end - top) as usize;
    (rows.start..end, top, own)
}

/// [`Blurring::run`]'s loops.
struct Rows<'r, 'a> {
    blur: &'r mut Blurring,
    image: &'r Tiles<'a>,
    result: &'r mut Tiles<'a>,
    to: i64,
}

impl Task for Rows<'_, '_> {
    #[inline(always)]
    fn run(self) {
        let blur = self.blur;
        let (y, end) = (blur.pass.axes[1], blur.pass.to[1].end);
        loop {
            // At most a band, for which there is room.
            let to = (self.to).min(tile_rows(blur.written..i64::MAX).1 + BAND as i64);
            blur.read(self.image, blur.pass.from[1].end.min(y.needs(to)));
            let to = to.min(end);
            if to <= blur.written {
                return;
            }
            // The samples that the rows are taken from: zeros where nothing was given.
            let samples = y.samples(&(blur.written..to));
            blur.blurred.slide(samples.start, samples.end);
            let rows = blur.ready.max(samples.start)..samples.end.min(blur.given.rows.end);
            if !rows.is_empty() {
                if blur.pass.axes[0].is_narrow() {
                    blur.along_each(rows);
                } else {
                    blur.along(rows);
                }
            }
            blur.ready = blur.ready.max(samples.end);
            blur.write(self.result, to);
        }
    }
}

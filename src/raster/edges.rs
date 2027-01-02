//! Draws outlines from their curves, without lines (`docs/design.md`,
//! Rasterisation).

mod bands;
mod cells;
pub mod cut;
mod deep;
mod extent;
pub mod form;
pub mod gpu;
pub mod lanes;
mod mixed;
mod parts;
mod pieces;
pub(crate) mod planar;
#[cfg(target_arch = "x86_64")]
mod small;
mod step;
mod steps;
pub mod strips;
pub mod trace;

use super::{FillRule, Raster};
use crate::outline::Transform;
use crate::simd::Kernel;
use bands::Bands;
use cells::SURE;
use deep::Deep;
use form::Form;
use lanes::{Lanes, RUN};
use mixed::Marks;
use pieces::{Place, Spot};
use steps::{PAST, Page};
use trace::Trace;

/// A whole pixel in the sums: 1/1.024 apart, as heights are, and from 32
/// windings one way to 32 the other.
const ONE: i32 = 1024;

/// How far from its origin a figure may reach, in pixels, before it is moved.
pub const REACH: f32 = pieces::FAR;

/// The most pieces that a figure may have: 16 MiB of them.
const PIECES: u64 = 1 << 19;

/// How large contours are drawn to tell whether they overlap, in pixels, and how many
/// levels a pixel of them then differs in under the two fill rules at least.
const LOOK: f64 = 256.0;
const DIFFERS: u8 = 16;

/// A figure reaches too far, or would take more to draw than it may.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooLarge;

/// What an outline fills at one size and place.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    pub form: Form,
    spot: Spot,
    /// The pixels it takes: left, top, right, and bottom.
    bounds: [i32; 4],
    rule: FillRule,
}

/// An outline and what it fills at a size and place, with the memory it keeps
/// from one to the next.
#[derive(Debug, Default)]
pub struct Figure {
    trace: Trace,
    shape: Shape,
    raster: Raster,
}

impl Figure {
    /// The pixels it takes: none unless `Figure::finish` gave them. O(1).
    pub fn raster(&self) -> Raster {
        self.raster
    }

    /// Takes its reusable [`Trace`] out of the figure, leaving it empty. O(1).
    pub(crate) fn take_trace(&mut self) -> Trace {
        self.raster = Raster::default();
        self.shape.form.give(&mut self.trace);
        std::mem::take(&mut self.trace)
    }

    /// Restores a [`Trace`] taken with [`Figure::take_trace`]. O(1).
    pub(crate) fn put_trace(&mut self, trace: Trace) {
        self.trace = trace;
    }

    /// Empties it, for an outline that is to be traced. O(1).
    pub fn trace(&mut self) -> &mut Trace {
        self.raster = Raster::default();
        self.shape.form.give(&mut self.trace);
        &mut self.trace
    }

    /// Whether the held trace carries part numbers, without clearing it. O(1).
    #[inline(always)]
    pub(crate) fn trace_numbered(&self) -> bool {
        self.trace.numbered()
    }

    /// Replaces the held trace with a planarised, unnumbered outline. O(c).
    #[inline(always)]
    pub(crate) fn set_planar(&mut self, glyph: &planar::PlanarGlyph) {
        self.trace().set_planar(glyph);
    }

    /// Makes it what its trace fills under `rule`, taken to pixels by `to`, and gives the
    /// pixels that takes, `None` for none. It is too large, and nothing, if it reaches
    /// farther than [`REACH`] from its origin, has more pieces than `PIECES` or a 16th
    /// of `most`, or takes more work to draw than `most`.
    /// O(c + p) for c curves and p pieces.
    pub fn finish(
        &mut self,
        to: &Transform,
        rule: FillRule,
        most: u64,
    ) -> Result<Option<Raster>, TooLarge> {
        let eights = (most / 16).min(PIECES).div_ceil(8) as usize;
        let whole = self.shape.set(&mut self.trace, to, rule, eights);
        let raster = self.shape.pixels();
        if !whole || !self.shape.takes_at_most(&raster, most) {
            return Err(TooLarge);
        }
        let some = raster.width > 0 && raster.height > 0;
        self.raster = if some { raster } else { Raster::default() };
        Ok(some.then_some(raster))
    }

    /// Whether contours that it is traced with, or one alone, wind around a place more
    /// than once, so that not every program fills them alike; and what telling it took,
    /// about 100 instructions each. Those that would take more than `most` to draw 256
    /// pixels long count as if they did, and no place counts that is smaller than about
    /// a 16th of one of those pixels. It has no pixels after that. O(c + p) for c curves
    /// and p pieces.
    pub(crate) fn overlaps(&mut self, drawer: &mut Drawer, most: u64) -> (bool, u64) {
        let work = self.trace.eights().len() as u64 + u64::from(self.trace.work());
        if !self.trace.numbered() {
            return (false, work);
        }
        let [left, top, right, bottom] = self.trace.bounds();
        let scale = (LOOK / (right - left).max(bottom - top)) as f32;
        let to = [scale, 0.0, 0.0, scale, 0.0, 0.0];
        let drawn = self.finish(&to, FillRule::NonZero, most);
        let raster = std::mem::take(&mut self.raster);
        if drawn.is_err() {
            return (true, work);
        }
        let (width, height) = (raster.width as usize, raster.height as usize);
        let [some, odd] = [FillRule::NonZero, FillRule::EvenOdd].map(|rule| {
            self.shape.rule = rule;
            let mut light = vec![0; width * height];
            drawer.fill(Kernel::chosen(), &self.shape, &raster, &mut light, width);
            light
        });
        let mut pixels = some.iter().zip(&odd);
        (
            pixels.any(|(some, odd)| some.abs_diff(*odd) >= DIFFERS),
            work + (self.shape.work(&raster) + some.len() as u64) / 8,
        )
    }

    /// Draws the coverage of its raster to `out`, rows `stride` bytes apart, by
    /// the [chosen](Kernel::chosen) kernel. O(as for [`Drawer::fill`]).
    ///
    /// # Panics
    ///
    /// When `out` is too short.
    pub fn draw(&self, drawer: &mut Drawer, out: &mut [u8], stride: usize) {
        drawer.fill(Kernel::chosen(), &self.shape, &self.raster, out, stride);
    }
}

/// Copies `n` bytes from `src` to `dst` inline without calling glibc `memcpy`,
/// preventing `vzeroupper` transitions inside SIMD kernels. O(n).
#[inline(always)]
fn copy_inline(dst: &mut [u8], src: &[u8]) {
    let n = src.len();
    assert!(dst.len() >= n);
    let (mut d, mut s) = (dst.as_mut_ptr(), src.as_ptr());
    let mut rem = n;
    // SAFETY: `rem` tracks remaining bytes within `dst[..n]` and `src[..n]`;
    // unaligned `u64`/`u32`/`u16`/`u8` copies are valid for any alignment and
    // slices do not overlap.
    unsafe {
        while rem >= 16 {
            d.cast::<u64>()
                .write_unaligned(s.cast::<u64>().read_unaligned());
            d.add(8)
                .cast::<u64>()
                .write_unaligned(s.add(8).cast::<u64>().read_unaligned());
            d = d.add(16);
            s = s.add(16);
            rem -= 16;
        }
        if rem >= 8 {
            d.cast::<u64>()
                .write_unaligned(s.cast::<u64>().read_unaligned());
            d = d.add(8);
            s = s.add(8);
            rem -= 8;
        }
        if rem >= 4 {
            d.cast::<u32>()
                .write_unaligned(s.cast::<u32>().read_unaligned());
            d = d.add(4);
            s = s.add(4);
            rem -= 4;
        }
        if rem >= 2 {
            d.cast::<u16>()
                .write_unaligned(s.cast::<u16>().read_unaligned());
            d = d.add(2);
            s = s.add(2);
            rem -= 2;
        }
        if rem >= 1 {
            *d = *s;
        }
    }
}
/// The changes that are held at a time, and those of a shape whose pixels are
/// marked: a shape is drawn in bands of as many rows, but of [`LEAST`] at least.
const WINDOW: usize = 8192;
const MARKED: usize = 4096;
const LEAST: usize = 4;
/// The most columns that are drawn at a time.
const WIDE: usize = 8192;
const _: () = assert!(MARKED <= mixed::PIXELS && LEAST * WIDE <= mixed::PIXELS);

/// Draws shapes, with the memory it keeps from one to the next.
#[derive(Debug, Default)]
pub struct Drawer {
    /// Holds nothing between two bands.
    image: Vec<[i16; RUN]>,
    rows: Vec<u8>,
    bands: Bands,
    marks: Marks,
    /// What begins left of a view in each row of a band.
    left: Vec<i32>,
    deep: Deep,
}

/// The value of an expression that takes a kernel's level, compiled for each.
macro_rules! at_level {
    ($kernel:expr, $level:ident => $value:expr) => {{
        use $crate::raster::edges::lanes;
        use $crate::simd::Level;
        match $kernel.level() {
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => {
                // SAFETY: a kernel of the level is made only where its features were
                // detected, here and below.
                let $level = unsafe { lanes::Avx2::new() };
                at_level!($level: $value)
            }
            #[cfg(target_arch = "x86_64")]
            Level::Sse42 => {
                // SAFETY: as above.
                let $level = unsafe { lanes::Four::new() };
                at_level!($level: $value)
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Level::Neon => {
                // SAFETY: as above.
                let $level = unsafe { lanes::Four::new() };
                at_level!($level: $value)
            }
            Level::Scalar => {
                let $level = lanes::Scalar;
                at_level!($level: $value)
            }
        }
    }};
    ($level:ident: $value:expr) => {
        $level.apart(
            #[inline(always)]
            || $value,
        )
    };
}

use at_level;

impl Shape {
    /// Makes it what `trace` fills under `rule`, taken to pixels by `to`, and tells
    /// whether it is whole: after `most` eights of pieces it takes no more, and nothing
    /// of what reaches farther than [`REACH`]. This empties the trace. O(c + p) for c
    /// curves and p pieces.
    pub fn set(&mut self, trace: &mut Trace, to: &Transform, rule: FillRule, most: usize) -> bool {
        self.rule = rule;
        let whole = self.form.make(trace, to, most);
        self.spot = Spot::of(to);
        self.bounds = self.spot.pixels(self.form.bounds);
        whole
    }

    /// Its pieces, for drawing. O(1).
    #[inline(always)]
    fn place<L: Lanes>(&self, l: L) -> Place<'_, L> {
        Place::of(l, &self.form, &self.spot)
    }

    /// Those pixels of `view` that parts which may lie over one another touch, if there
    /// may be any: left, top, right, and bottom. O(1).
    #[inline(always)]
    fn crossing(&self, view: [i32; 4]) -> [i32; 4] {
        if !self.form.numbered {
            return [0; 4];
        }
        let around = self.spot.bounds(self.form.crossing);
        std::array::from_fn(|i| match i {
            0 | 1 => ((around[i] >> 10) - 1).max(view[i]),
            _ => ((around[i] >> 10) + 2).min(view[i]),
        })
    }

    /// The pixels it takes. O(1).
    pub fn pixels(&self) -> Raster {
        raster_of(self.bounds)
    }

    /// Its pixel bounds `[left, top, right, bottom]`. O(1).
    #[inline(always)]
    pub(crate) fn bounds(&self) -> [i32; 4] {
        self.bounds
    }

    /// Its fill rule. O(1).
    #[inline(always)]
    pub(crate) fn rule(&self) -> FillRule {
        self.rule
    }

    /// Whether no potentially overlapping pieces touch `view`. O(1).
    #[inline(always)]
    pub(crate) fn is_unmarked(&self, view: [i32; 4]) -> bool {
        let crossing = self.crossing(view);
        crossing[0] >= crossing[2] || crossing[1] >= crossing[3]
    }
}

/// The pixels between a left, a top, a right, and a bottom. O(1).
fn raster_of([left, top, right, bottom]: [i32; 4]) -> Raster {
    Raster {
        x: left,
        y: top,
        width: right.saturating_sub(left).max(0) as u32,
        height: bottom.saturating_sub(top).max(0) as u32,
    }
}

/// The pixels that a box of least x and y and greatest x and y takes, taken to pixels by
/// `to`, which only moves it and scales it by more than 0. O(1).
pub fn pixels(of: [f32; 4], to: &Transform) -> Raster {
    raster_of(Spot::of(to).pixels(of))
}

impl Drawer {
    /// Accumulates edge deltas for an unmarked `shape` inside `view`
    /// (`[left, top, right, bottom]`, non-empty and within `shape.bounds`, with
    /// [`Shape::is_unmarked`] true) directly into `self.image` (already zeroed
    /// between calls) and hands `&mut self.image[..runs]` and `sure` to
    /// `consume`. `consume` must leave all chunks of `image` zeroed before
    /// returning; this method clears the final trailing `PAST` chunk.
    /// O(p + r) plus `consume`.
    pub(crate) fn with_clean_deltas<R>(
        &mut self,
        kernel: Kernel,
        shape: &Shape,
        view @ [left, top, right, bottom]: [i32; 4],
        consume: impl FnOnce(&mut [[i16; RUN]], bool) -> R,
    ) -> R {
        let width = (right - left) as usize;
        let height = (bottom - top) as usize;
        let pixels = width * height;
        let runs = (pixels + PAST).div_ceil(RUN);
        if runs > self.image.len() {
            self.image.reserve_exact(runs - self.image.len());
            self.image.resize(runs, [0; RUN]);
        }
        self.left.clear();
        if left != shape.bounds[0] {
            self.left.resize(height, 0);
        }
        let sure = at_level!(kernel, l => {
            let place = shape.place(l);
            self.bands
                .list(&place, [top, bottom], height, view == shape.bounds);
            self.bands.begin(0);
            let mut page = Page {
                view,
                bounds: shape.bounds,
                image: self.image[..runs].as_flattened_mut(),
                left: &mut self.left,
            };
            steps::draw::<_, false>(l, &place, &mut self.bands, &mut page, &mut self.marks);
            page.enter(SURE * ONE)
        });
        let result = consume(&mut self.image[..runs], sure);
        // Clear the final two chunks to guarantee any trailing `PAST` slots
        // straddling a `RUN` boundary are zeroed before the next shape.
        let tail_start = runs.saturating_sub(2);
        self.image[tail_start..runs].fill([0; RUN]);
        result
    }

    /// Drops scratch buffers that grew beyond `most` bytes so one huge draw
    /// does not retain peak memory across subsequent small draws. O(1).
    pub(crate) fn trim(&mut self, most: usize) {
        let kept = self.image.capacity() * std::mem::size_of::<[i16; RUN]>()
            + self.rows.capacity()
            + self.left.capacity() * std::mem::size_of::<i32>()
            + self.marks.bytes_kept();
        if kept > most {
            *self = Drawer::default();
        }
    }

    /// Draws the pixels of `area` that `shape` fills to `out`, their rows
    /// `stride` bytes apart, at a kernel's level.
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
        let (width, height) = (area.width as usize, area.height as usize);
        if width == 0 || height == 0 {
            return;
        }
        let out = &mut out[..(height - 1) * stride + width];
        assert!(width <= stride);
        let far = [area.x + area.width as i32, area.y + area.height as i32];
        let [left, top, right, bottom] = shape.bounds;
        let view = [
            area.x.max(left),
            area.y.max(top),
            far[0].min(right),
            far[1].min(bottom),
        ];
        let whole = view == [area.x, area.y, far[0], far[1]];
        if !whole {
            for row in out.chunks_mut(stride) {
                row[..width].fill(0);
            }
        }
        if view[0] < view[2] && view[1] < view[3] {
            let [left, top, right, bottom] = view;
            for left in (left..right).step_by(WIDE) {
                let view = [
                    left,
                    top,
                    right.min(left.saturating_add(WIDE as i32)),
                    bottom,
                ];
                let first = (top - area.y) as usize * stride + (left - area.x) as usize;
                let crossing = shape.crossing(view);
                if crossing[0] < crossing[2] && crossing[1] < crossing[3] {
                    at_level!(kernel, l => self.draw::<_, true>(l, shape, view, crossing, &mut out[first..], stride));
                } else {
                    #[cfg(target_arch = "x86_64")]
                    if kernel.level() == crate::simd::Level::Avx2
                        && shape.rule == FillRule::NonZero
                        && (view[2] - view[0]) as usize == stride
                        && view == shape.bounds
                        && small::fits(view)
                    {
                        // SAFETY: `kernel.level() == Level::Avx2` proves AVX2 support,
                        // `view == shape.bounds`, `small::fits(view)`, and `out[first..]`
                        // holds `(bottom - top) * stride` bytes.
                        let sure = unsafe {
                            small::draw_avx2(
                                shape,
                                view,
                                &mut self.bands,
                                &mut self.marks,
                                &mut out[first..],
                            )
                        };
                        if !sure {
                            // SAFETY: `kernel.level() == Level::Avx2` proves AVX2 support.
                            let l = unsafe { lanes::Avx2::new() };
                            let height = (view[3] - view[1]) as usize;
                            l.apart(
                                #[inline(always)]
                                || {
                                    self.marks.clear([0; 4]);
                                    self.deep.clear();
                                    self.deep.begin(
                                        l,
                                        &shape.place(l),
                                        [view[1], view[3]],
                                        height,
                                        0,
                                    );
                                    self.redo(l, shape, view, &mut out[first..], stride);
                                },
                            );
                        }
                        continue;
                    }
                    at_level!(kernel, l => self.draw::<_, false>(l, shape, view, [0; 4], &mut out[first..], stride));
                }
            }
        }
    }

    /// Fills the pixels of a view that isn't empty, its rows `stride` bytes apart
    /// in `out`: in bands from its top down.
    #[inline(always)]
    fn draw<L: Lanes, const MARK: bool>(
        &mut self,
        l: L,
        shape: &Shape,
        [left, top, right, bottom]: [i32; 4],
        crossing: [i32; 4],
        out: &mut [u8],
        stride: usize,
    ) {
        let width = (right - left) as usize;
        let place = shape.place(l);
        let view = [left, top, right, bottom];
        let rows = (if MARK { MARKED } else { WINDOW } / width).max(LEAST);
        self.bands
            .list(&place, [top, bottom], rows, view == shape.bounds);
        self.deep.clear();
        for (band, from) in (top..bottom).step_by(rows).enumerate() {
            let view = [
                left,
                from,
                right,
                bottom.min(from.saturating_add(rows as i32)),
            ];
            let out = &mut out[band * rows * stride..];
            self.bands.begin(band);
            if !self.view::<L, MARK>(l, shape, &place, view, crossing, out, stride) {
                self.deep.begin(l, &place, [top, bottom], rows, band);
                self.redo(l, shape, view, out, stride);
            }
        }
    }

    /// Fills the pixels of a view, the band that was begun, and tells whether 16 bits
    /// are sure to hold their sums. O(p + r) for p pieces in the band and r rows and
    /// columns that they pass.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn view<L: Lanes, const MARK: bool>(
        &mut self,
        l: L,
        shape: &Shape,
        place: &Place<L>,
        view @ [left, top, right, bottom]: [i32; 4],
        crossing: [i32; 4],
        out: &mut [u8],
        stride: usize,
    ) -> bool {
        let [width, height] = [right - left, bottom - top].map(|v| v as usize);
        let pixels = width * height;
        let runs = (pixels + PAST).div_ceil(RUN);
        if runs > self.image.len() {
            self.image.reserve_exact(runs - self.image.len());
            self.image.resize(runs, [0; RUN]);
        }
        let mark = if MARK {
            let marked = [
                crossing[0].max(left),
                crossing[1].max(top),
                crossing[2].min(right),
                crossing[3].min(bottom),
            ];
            let some = marked[0] < marked[2] && marked[1] < marked[3];
            if some {
                self.marks.clear(marked);
            }
            some
        } else {
            false
        };
        self.left.clear();
        if left != shape.bounds[0] {
            self.left.resize(height, 0);
        }
        let mut page = Page {
            view,
            bounds: shape.bounds,
            image: self.image[..runs].as_flattened_mut(),
            left: &mut self.left,
        };
        let (bands, marks) = (&mut self.bands, &mut self.marks);
        if MARK {
            if mark {
                steps::draw::<L, true>(l, place, bands, &mut page, marks);
            } else {
                steps::draw_unmarked(l, place, bands, &mut page, marks);
            }
        } else {
            steps::draw::<L, false>(l, place, bands, &mut page, marks);
        }
        let mut sure = page.enter(SURE * ONE);
        // Sums stay only for the pixels to settle.
        let mark = MARK && mark && self.marks.some();
        if mark {
            self.marks.find();
        }
        let target: &mut [u8] = if width == stride {
            &mut out[..pixels]
        } else {
            if self.rows.len() < pixels {
                self.rows.resize(pixels, 0);
            }
            &mut self.rows[..pixels]
        };
        sure &= Self::finish::<L, MARK>(
            l,
            &mut self.marks,
            &mut self.image[..runs],
            view,
            shape.rule,
            mark,
            target,
        );
        if width != stride {
            for (dst, row) in out
                .chunks_mut(stride)
                .zip(self.rows[..pixels].chunks_exact(width))
            {
                copy_inline(dst, row);
            }
        }
        // `light` clears all chunks it consumes when `!mark`; only the trailing
        // chunk touched past the last pixel needs clearing.
        if mark {
            self.image[..runs].fill([0; RUN]);
        } else {
            self.image[runs - 1] = [0; RUN];
        }
        if !sure && !mark {
            self.marks.clear([0; 4]);
        }
        sure
    }

    /// Fills a view of the band that `deep` is at anew, where 16 bits may not hold its
    /// sums. O(as for [`Deep::sum`]).
    #[cold]
    fn redo<L: Lanes>(
        &mut self,
        l: L,
        shape: &Shape,
        view: [i32; 4],
        out: &mut [u8],
        stride: usize,
    ) {
        l.apart(
            #[inline(always)]
            || {
                self.deep.sum(l, &shape.place(l), view, shape.bounds);
                let sums = &self.deep.sums;
                let width = (view[2] - view[0]) as usize;
                let even_odd = shape.rule == FillRule::EvenOdd;
                for (out, sums) in out.chunks_mut(stride).zip(sums.chunks_exact(width)) {
                    for (out, &sum) in out.iter_mut().zip(sums) {
                        *out = cells::shade(cells::filled(sum, even_odd));
                    }
                }
                if even_odd {
                    self.marks
                        .settle_again::<L, true>(l, view, sums, out, stride);
                } else {
                    self.marks
                        .settle_again::<L, false>(l, view, sums, out, stride);
                }
            },
        );
    }

    /// Turns a band's changes into the light of its pixels, one row right after
    /// another, and tells whether 16 bits are sure to hold their sums.
    #[inline(always)]
    fn finish<L: Lanes, const MARK: bool>(
        l: L,
        marks: &mut Marks,
        image: &mut [[i16; RUN]],
        view: [i32; 4],
        rule: FillRule,
        mark: bool,
        out: &mut [u8],
    ) -> bool {
        if rule == FillRule::EvenOdd {
            return Self::light_even_odd::<L, MARK>(l, marks, image, view, mark, out);
        }
        if !MARK || !mark {
            Self::light::<L, false, false>(l, marks, image, view, out)
        } else {
            Self::light::<L, false, true>(l, marks, image, view, out)
        }
    }

    #[cold]
    #[inline(never)]
    fn light_even_odd<L: Lanes, const MARK: bool>(
        l: L,
        marks: &mut Marks,
        image: &mut [[i16; RUN]],
        view: [i32; 4],
        mark: bool,
        out: &mut [u8],
    ) -> bool {
        l.apart(
            #[inline(always)]
            || {
                if !MARK || !mark {
                    Self::light::<L, true, false>(l, marks, image, view, out)
                } else {
                    Self::light::<L, true, true>(l, marks, image, view, out)
                }
            },
        )
    }

    #[inline(always)]
    fn light<L: Lanes, const EVEN_ODD: bool, const MARK: bool>(
        l: L,
        marks: &mut Marks,
        image: &mut [[i16; RUN]],
        view: [i32; 4],
        out: &mut [u8],
    ) -> bool {
        let most = l.light::<EVEN_ODD, MARK>(image, out);
        let mut sure = i32::from(most) <= SURE * ONE;
        if MARK {
            let sums = image.as_flattened();
            sure &= marks.settle::<L, EVEN_ODD>(l, view, sums, out);
        }
        sure
    }
}

#[cfg(test)]
mod tests;

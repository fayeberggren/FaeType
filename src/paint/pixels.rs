//! A layer's pixels, and the loops that composite and encode them.
//!
//! A row's pixels are held in blocks of eight that start at the device x
//! that are multiples of eight, each component's eight values together, and
//! coverage in the same eights, so a loop over a block's pixels computes
//! all eight at once and one comparison skips eight that nothing covers.
//! What a loop does to a pixel is written once, for one pixel; every CPU
//! level runs it ([`Kernel::run`]) and gives the same bits, as IEEE
//! arithmetic on each value alone does. A [`Plane`] holds the blocks over
//! a window of device pixels.

use std::ops::Range;
use std::sync::OnceLock;

use super::{Bounds, Pixel, blend, blend::Mode, fraction};
use crate::image::color::srgb_decode;
use crate::simd::{Kernel, Task};

/// The pixels a block holds.
pub(crate) const LANES: usize = 8;

/// Eight neighbouring pixels of a row, premultiplied: their reds, greens,
/// blues, and alphas.
#[derive(Clone, Copy, Debug, Default)]
#[repr(align(32))]
pub(crate) struct Block(pub [[f32; LANES]; 4]);

/// The coverage of eight neighbouring pixels, of 255.
pub(super) type Cover = [u8; LANES];

impl Block {
    /// Eight pixels of `color`. O(1).
    pub fn splat(color: Pixel) -> Block {
        Block(color.map(|c| [c; LANES]))
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> Pixel {
        let [r, g, b, a] = &self.0;
        [r[i], g[i], b[i], a[i]]
    }

    #[inline(always)]
    pub fn set(&mut self, i: usize, pixel: Pixel) {
        let [r, g, b, a] = &mut self.0;
        [r[i], g[i], b[i], a[i]] = pixel;
    }

    /// What `f` gives of each pixel. O(1).
    #[inline(always)]
    pub fn map(mut self, f: impl Fn(Pixel) -> Pixel) -> Block {
        for i in 0..LANES {
            self.set(i, f(self.get(i)));
        }
        self
    }

    /// What `f` gives of each pixel and `other`'s. O(1).
    #[inline(always)]
    pub fn zip(mut self, other: &Block, f: impl Fn(Pixel, Pixel) -> Pixel) -> Block {
        for i in 0..LANES {
            self.set(i, f(self.get(i), other.get(i)));
        }
        self
    }

    /// Whether each value has the bits of `other`'s. O(1).
    #[inline(always)]
    fn same(&self, other: &Block) -> bool {
        let values = self.0.as_flattened().iter().zip(other.0.as_flattened());
        values.fold(0, |all, (a, b)| all | (a.to_bits() ^ b.to_bits())) == 0
    }

    /// Composites `source`, weighted by `cover`, source-over. O(1).
    #[inline(always)]
    pub fn over(&mut self, source: &Block, cover: &Cover) {
        for (i, &cover) in cover.iter().enumerate() {
            let weight = f32::from(cover) / 255.0;
            let [r, g, b, a] = source.get(i).map(|v| v * weight);
            let [dr, dg, db, da] = self.get(i);
            let keep = 1.0 - a;
            self.set(
                i,
                [r + dr * keep, g + dg * keep, b + db * keep, a + da * keep],
            );
        }
    }

    /// It composited onto `below` under `mode`. O(1).
    #[inline(always)]
    pub fn onto(self, below: &Block, mode: Mode) -> Block {
        match mode.fractions() {
            Some(fractions) => self.zip(below, |s, d| fractions.composite(s, d)),
            None => self.zip(below, |s, d| blend::composite(mode, s, d)),
        }
    }

    /// Composites `source` under `mode`, each pixel taking `effect` of the
    /// way from what it is to the result. O(1).
    #[inline(always)]
    pub fn composite(&mut self, mode: Mode, source: Block, effect: &[f32; LANES]) {
        let result = source.onto(self, mode);
        for (values, result) in self.0.iter_mut().zip(&result.0) {
            for ((value, result), effect) in values.iter_mut().zip(result).zip(effect) {
                *value += (result - *value) * effect;
            }
        }
    }
}

/// Values in blocks of eight over a window of device pixels, such as a
/// layer's colour or a shape's coverage, zero everywhere else.
#[derive(Clone, Debug, Default)]
pub(super) struct Plane<T> {
    window: Bounds,
    /// The blocks that hold the window's rows, top to bottom.
    values: Vec<T>,
}

/// One row of a plane, or none of its values outside its window.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row<'a, T> {
    window: Bounds,
    values: &'a [T],
}

/// The blocks that hold the pixels from `x0` to `x1`. O(1).
pub(super) fn blocks(bounds: &Bounds) -> Range<i32> {
    let lanes = LANES as i32;
    let more = i32::from(bounds.x1.rem_euclid(lanes) != 0);
    bounds.x0.div_euclid(lanes)..bounds.x1.div_euclid(lanes) + more
}

/// The pixels of the blocks that hold those of `bounds`, which a loop over
/// them works on. O(1).
pub(super) fn worked(bounds: &Bounds) -> u64 {
    (blocks(bounds).len() * LANES) as u64 * bounds.height() as u64
}

/// Which pixels of the first and the last of [`blocks`] lie right of
/// `bounds`' left side and left of its right one: 255 for each, 0 for the
/// others. O(1).
pub(super) fn sides(bounds: &Bounds) -> [Cover; 2] {
    let lanes = LANES as i32;
    let (first, past) = (bounds.x0.rem_euclid(lanes), (-bounds.x1).rem_euclid(lanes));
    let within = |within: bool| if within { 255 } else { 0 };
    [
        std::array::from_fn(|i| within(i as i32 >= first)),
        std::array::from_fn(|i| within((i as i32) < lanes - past)),
    ]
}

impl<T: Copy + Default> Plane<T> {
    /// Zeros over `window`. O(p) for its p pixels.
    pub fn new(window: Bounds) -> Plane<T> {
        let mut plane = Plane {
            window,
            values: Vec::new(),
        };
        plane.reset(window);
        plane
    }

    /// One over `window` that holds no values, which only count. O(1).
    pub fn counted(window: Bounds) -> Plane<T> {
        Plane {
            window,
            values: Vec::new(),
        }
    }

    /// Makes it zeros over `window`, in the memory it holds. O(p) for its p
    /// pixels.
    pub fn reset(&mut self, window: Bounds) {
        self.window = window;
        self.values.clear();
        self.values
            .resize(blocks(&window).len() * window.height(), T::default());
    }

    pub fn window(&self) -> Bounds {
        self.window
    }

    /// The bytes of a plane over `window`. O(1).
    pub fn size(window: &Bounds) -> u64 {
        worked(window) / LANES as u64 * size_of::<T>() as u64
    }

    /// The bytes its values take, or would.
    pub fn bytes(&self) -> u64 {
        Plane::<T>::size(&self.window)
    }

    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// The row at `y`. O(1).
    pub fn row(&self, y: i32) -> Row<'_, T> {
        let within = y >= self.window.y0 && y < self.window.y1;
        Row {
            window: self.window,
            values: if within {
                &self.values[self.range(y, &self.window)]
            } else {
                &[]
            },
        }
    }

    /// The blocks of the row at `y` that hold the pixels from `within.x0`
    /// to `within.x1`, all in the window. O(1).
    pub fn span(&self, y: i32, within: &Bounds) -> &[T] {
        &self.values[self.range(y, within)]
    }

    /// [`Self::span`], to write. O(1).
    pub fn span_mut(&mut self, y: i32, within: &Bounds) -> &mut [T] {
        let range = self.range(y, within);
        &mut self.values[range]
    }

    /// Keeps the values over `window` only, which lies within its own.
    /// O(p) for the p pixels kept.
    pub fn crop(&mut self, window: Bounds) {
        if window == self.window || self.values.is_empty() {
            self.window = window;
            return;
        }
        let row = blocks(&window).len();
        for (at, y) in (window.y0..window.y1).enumerate() {
            let from = self.range(y, &window);
            self.values.copy_within(from, at * row);
        }
        self.values.truncate(row * window.height());
        self.values.shrink_to_fit();
        self.window = window;
    }

    fn range(&self, y: i32, within: &Bounds) -> Range<usize> {
        let (own, part) = (blocks(&self.window), blocks(within));
        let start = (y - self.window.y0) as usize * own.len();
        start + (part.start - own.start) as usize..start + (part.end - own.start) as usize
    }
}

impl<'a, T: Copy + Default> Row<'a, T> {
    pub fn values(&self) -> &'a [T] {
        self.values
    }

    /// The block `at`, zeros where the plane has none. O(1).
    #[inline(always)]
    pub fn block(&self, at: i32) -> T {
        let index = at.wrapping_sub(self.window.x0.div_euclid(LANES as i32)) as u32 as usize;
        self.values.get(index).copied().unwrap_or_default()
    }
}

impl Row<'_, Block> {
    /// The pixel at `x`, transparent outside the window. O(1).
    #[inline(always)]
    pub fn at(&self, x: i32) -> Pixel {
        if self.values.is_empty() || x < self.window.x0 || x >= self.window.x1 {
            return [0.0; 4];
        }
        self.block(x.div_euclid(LANES as i32))
            .get(x.rem_euclid(LANES as i32) as usize)
    }

    /// The eight pixels from `x` on, transparent outside the window. O(1).
    #[inline(always)]
    pub fn from(&self, x: i32) -> Block {
        let (at, skip) = (
            x.div_euclid(LANES as i32),
            x.rem_euclid(LANES as i32) as usize,
        );
        let (left, right) = (self.block(at), self.block(at + 1));
        Block(std::array::from_fn(|c| {
            let both = [left.0[c], right.0[c]];
            std::array::from_fn(|i| both.as_flattened()[skip + i])
        }))
    }
}

impl Plane<Block> {
    /// Sets each block to what `row` gives for its y, given the x of the
    /// block's first pixel and the block, within the window. O(p) for its p
    /// pixels.
    pub fn map<F: Fn(i32, Block) -> Block>(&mut self, row: impl Fn(i32) -> F) {
        Kernel::chosen().run(Map { plane: self, row });
    }
}

/// [`Plane::map`]'s loop.
struct Map<'a, R> {
    plane: &'a mut Plane<Block>,
    row: R,
}

impl<F: Fn(i32, Block) -> Block, R: Fn(i32) -> F> Task for Map<'_, R> {
    #[inline(always)]
    fn run(self) {
        let window = self.plane.window;
        let (across, sides) = (blocks(&window), sides(&window));
        let rows = self.plane.values.chunks_exact_mut(across.len().max(1));
        for (y, row) in (window.y0..).zip(rows) {
            let color = (self.row)(y);
            for (at, block) in across.clone().zip(&mut *row) {
                *block = color(at * LANES as i32, *block);
            }
            for (at, side) in [0, row.len() - 1].into_iter().zip(sides) {
                for values in &mut row[at].0 {
                    *values = std::array::from_fn(|i| if side[i] == 0 { 0.0 } else { values[i] });
                }
            }
        }
    }
}

/// What [`Encode`] makes of premultiplied pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// The atlas encoding of linear light.
    Linear,
    /// The atlas encoding of sRGB-encoded values.
    Srgb,
    /// Straight sRGB-encoded values of the same.
    Straight,
}

/// The linear-light value at each midpoint between two consecutive
/// sRGB-encoded bytes: a value encodes, rounded to nearest, to the count
/// of midpoints at or below it. O(256) once.
fn encode_thresholds() -> &'static [f32; 255] {
    static TABLE: OnceLock<[f32; 255]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| srgb_decode((i as f64 + 0.5) / 255.0) as f32))
}

/// A premultiplied pixel in `form`, NaN as 0: what [`Encode`] gives.
/// O(log 256).
pub(super) fn encoded([r, g, b, a]: Pixel, form: Form) -> [u8; 4] {
    let a = fraction(a);
    let color = |c: f32| {
        let straight = || f64::from(fraction(c / a));
        let light = match form {
            _ if a == 0.0 => 0.0,
            Form::Linear => fraction(c).min(a),
            Form::Srgb => srgb_decode(straight()) as f32 * a,
            Form::Straight => return (straight() * 255.0).round() as u8,
        };
        encode_thresholds().partition_point(|&t| t <= light) as u8
    };
    [color(r), color(g), color(b), (a * 255.0).round() as u8]
}

/// x^(1/2,4) for x from 0,003 to 1, within 5,4 × 10⁻⁷: a polynomial in x^⅛
/// through its values at the Chebyshev nodes of that range. O(1).
#[inline(always)]
fn root(x: f32) -> f32 {
    let t = x.sqrt().sqrt().sqrt();
    let high = ((-0.032_131_246 * t + 0.296_141_4) * t + 0.862_714_05) * t;
    (((high - 0.155_091_8) * t + 0.031_451_847) * t) - 0.003_084_345
}

/// How near the middle between two bytes [`encoded`] decides: more than twice
/// the most that [`steps`] errs.
const NEAR: f32 = 1.0 / 2048.0;

/// A premultiplied pixel in `form`, on 0 to 255, not yet rounded, each
/// component within half of [`NEAR`]; one it cannot give is halfway between
/// two bytes. Encoding c / a, decoded and multiplied by a, is (c / a +
/// 0,055) a^(1/2,4) − 0,055, but where either end is on the curve's line.
/// O(1).
#[inline(always)]
fn steps([r, g, b, a]: Pixel, form: Form) -> Pixel {
    let clamp = |v: f32, most: f32| {
        let v = if v > 0.0 { v } else { 0.0 };
        if v < most { v } else { most }
    };
    let a = clamp(a, 1.0);
    let scale = if form == Form::Srgb {
        root(a) * 255.0
    } else {
        0.0
    };
    let color = |c: f32| match form {
        Form::Linear => {
            let c = clamp(c, a);
            if c <= 0.003_130_8 {
                c * (12.92 * 255.0)
            } else {
                root(c) * (1.055 * 255.0) - 0.055 * 255.0
            }
        }
        Form::Srgb => {
            let c = clamp(c / a, 1.0);
            let curve = (c + 0.055) * scale - 0.055 * 255.0;
            if c <= 0.04045 {
                c * a * 255.0
            } else if curve >= 10.5 {
                curve
            } else {
                0.5
            }
        }
        Form::Straight if a > 0.0 => clamp(c / a, 1.0) * 255.0,
        Form::Straight => 0.0,
    };
    [color(r), color(g), color(b), a * 255.0]
}

/// Writes a row's pixels in `form` as RGBA8 over all of `out`, NaN as 0, from
/// the pixel `skip` of its first block on. O(w) for its w pixels.
pub(crate) struct Encode<'a> {
    pub row: &'a [Block],
    pub skip: usize,
    pub form: Form,
    pub out: &'a mut [u8],
}

impl Task for Encode<'_> {
    #[inline(always)]
    fn run(self) {
        match self.form {
            Form::Linear => self.row(Form::Linear),
            Form::Srgb => self.row(Form::Srgb),
            Form::Straight => self.row(Form::Straight),
        }
    }
}

impl Encode<'_> {
    /// The loop, compiled for each form alone. O(w) for the row's w pixels.
    #[inline(always)]
    fn row(self, form: Form) {
        let mut last = (Block::default(), [0; LANES]);
        let mut at = 0;
        for (index, block) in self.row.iter().enumerate() {
            if !block.same(&last.0) {
                last = (*block, encode_block(block, form));
            }
            let skip = if index == 0 { self.skip } else { 0 };
            let end = self.out.len().min(at + 4 * (LANES - skip));
            let pixels = self.out[at..end].chunks_exact_mut(4).zip(&last.1[skip..]);
            for (out, pixel) in pixels {
                out.copy_from_slice(&pixel.to_le_bytes());
            }
            at = end;
        }
    }
}

/// A block's pixels in `form`, each a little-endian RGBA8: its [`steps`]
/// rounded, and [`encoded`] of a pixel with a component too near the middle
/// between two bytes for that. O(1).
#[inline(always)]
fn encode_block(block: &Block, form: Form) -> [u32; LANES] {
    // Adding 2²³ rounds to a whole number, which the low bits then hold.
    const WHOLE: f32 = (1 << 23) as f32;
    let mut out = [0; LANES];
    let mut near = [0; LANES];
    for i in 0..LANES {
        let steps = steps(block.get(i), form);
        let whole = steps.map(|step| step + WHOLE);
        let [r, g, b, a] = whole.map(|whole| whole.to_bits() & 255);
        out[i] = r | g << 8 | b << 16 | a << 24;
        let near_middle = |k: usize| u32::from((steps[k] - (whole[k] - WHOLE)).abs() > 0.5 - NEAR);
        near[i] = near_middle(0) | near_middle(1) | near_middle(2) | near_middle(3);
    }
    if near.iter().fold(0, |any, near| any | near) != 0 {
        for i in 0..LANES {
            if near[i] != 0 {
                out[i] = u32::from_le_bytes(encoded(block.get(i), form));
            }
        }
    }
    out
}

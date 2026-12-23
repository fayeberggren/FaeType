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

use super::{Bounds, Pixel, blend, blend::Mode, fraction};
use crate::image::color::{decode, encode, srgb_decode, srgb_encode, to_byte};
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
    /// The alpha alone.
    Alpha,
}

impl Form {
    /// The bytes a pixel takes. O(1).
    pub fn bytes(self) -> usize {
        if self == Form::Alpha { 1 } else { 4 }
    }
}

/// A premultiplied pixel in `form`, NaN as 0: what [`Encode`] gives. O(1).
pub(super) fn encoded([r, g, b, a]: Pixel, form: Form) -> [u8; 4] {
    let a = fraction(a);
    let color = |c: f32| {
        let straight = if a > 0.0 { fraction(c / a) } else { 0.0 };
        let (straight, a) = (f64::from(straight), f64::from(a));
        to_byte(match form {
            Form::Linear => srgb_encode(f64::from(fraction(c)).min(a)),
            Form::Srgb => srgb_encode(srgb_decode(straight) * a),
            Form::Straight | Form::Alpha => straight,
        })
    };
    [color(r), color(g), color(b), to_byte(f64::from(a))]
}

/// How near the middle between two bytes [`encoded`] decides: more than twice
/// the most that [`steps`] errs.
const NEAR: f32 = 1.0 / 2048.0;

/// The colour of a premultiplied pixel in `form`, on 0 to 255, not yet
/// rounded, each component within half of [`NEAR`]. O(1).
#[inline(always)]
fn steps([r, g, b, a]: Pixel, form: Form) -> [f32; 3] {
    let clamp = |v: f32, most: f32| {
        let v = if v > 0.0 { v } else { 0.0 };
        if v < most { v } else { most }
    };
    let a = fraction(a);
    let color = |c: f32| {
        255.0
            * match form {
                Form::Linear => encode(clamp(c, a)),
                Form::Srgb => encode(decode(clamp(c / a, 1.0)) * a),
                Form::Straight if a > 0.0 => clamp(c / a, 1.0),
                Form::Straight | Form::Alpha => 0.0,
            }
    };
    [color(r), color(g), color(b)]
}

/// An alpha as its nearest 8-bit step, exactly, NaN as 0. The one alpha
/// half-way, 0,5, goes to the even 128. O(1).
#[inline(always)]
fn alpha_step(a: f32) -> u32 {
    // Adding 2⁵² rounds to a whole number, which the low bits then hold.
    const WHOLE: f64 = (1_u64 << 52) as f64;
    (255.0 * f64::from(fraction(a)) + WHOLE).to_bits() as u32 & 255
}

/// Writes a row's pixels in `form`, RGBA8 or the alpha alone, over all of
/// `out`, NaN as 0, from the pixel `skip` of its first block on. O(w) for its
/// w pixels.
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
            Form::Alpha => self.row(Form::Alpha),
        }
    }
}

impl Encode<'_> {
    /// The loop, compiled for each form alone. O(w) for the row's w pixels.
    #[inline(always)]
    fn row(self, form: Form) {
        let size = form.bytes();
        let mut last = (Block::default(), [0; 4 * LANES]);
        let (mut out, mut skip) = (self.out, size * self.skip);
        for block in self.row {
            if !block.same(&last.0) {
                last = (*block, encode_block(block, form));
            }
            let pixels = &last.1[skip..size * LANES];
            let (here, rest) = out.split_at_mut(pixels.len().min(out.len()));
            here.copy_from_slice(&pixels[..here.len()]);
            (out, skip) = (rest, 0);
        }
    }
}

/// The bytes of a block's pixels in `form`, first in the array: their
/// [`steps`] rounded and their [`alpha_step`]s, and [`encoded`] of a pixel
/// with a colour component too near the middle between two bytes for that.
/// O(1).
#[inline(always)]
fn encode_block(block: &Block, form: Form) -> [u8; 4 * LANES] {
    let mut bytes = [0; 4 * LANES];
    if form == Form::Alpha {
        for (byte, &a) in bytes.iter_mut().zip(&block.0[3]) {
            *byte = alpha_step(a) as u8;
        }
        return bytes;
    }
    // Adding 2²³ rounds to a whole number, which the low bits then hold.
    const WHOLE: f32 = (1 << 23) as f32;
    let mut out = [0; LANES];
    let mut near = [0; LANES];
    for i in 0..LANES {
        let pixel = block.get(i);
        let steps = steps(pixel, form);
        let whole = steps.map(|step| step + WHOLE);
        let [r, g, b] = whole.map(|whole| whole.to_bits() & 255);
        out[i] = r | g << 8 | b << 16 | alpha_step(pixel[3]) << 24;
        let near_middle = |k: usize| u32::from((steps[k] - (whole[k] - WHOLE)).abs() > 0.5 - NEAR);
        near[i] = near_middle(0) | near_middle(1) | near_middle(2);
    }
    if near.iter().fold(0, |any, near| any | near) != 0 {
        for i in 0..LANES {
            if near[i] != 0 {
                out[i] = u32::from_le_bytes(encoded(block.get(i), form));
            }
        }
    }
    for (bytes, pixel) in bytes.chunks_exact_mut(4).zip(out) {
        bytes.copy_from_slice(&pixel.to_le_bytes());
    }
    bytes
}

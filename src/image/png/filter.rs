//! Undoing the filters of a PNG's rows.
//!
//! Every row comes out as *raw pixels* of four bytes, whatever its colour type:
//! the first are the pixel's, in the file's order, and those a smaller pixel
//! lacks may be any. The bytes of a pixel are filtered each by itself, so one of
//! six or eight makes two raw pixels, of its first four and its last four.

use super::super::lanes::Lanes;
use super::Error;

/// The bytes of a raw pixel, or of one of RGBA8.
pub type Pixel = [u8; 4];

/// How many bytes [`undo`] may read past the last row, whatever they are.
pub const PAST: usize = 3;

/// Where the raw pixels of rows lie in the image data, and where they go.
#[derive(Clone, Copy)]
pub struct Layout {
    /// The bytes of a row, the first of which names its filter.
    pub row: usize,
    /// Where the first raw pixel starts, and how far the next is from it.
    pub first: usize,
    pub step: usize,
    /// The raw pixels of a row, at least one.
    pub width: usize,
    /// How far each row starts after the one before, as raw pixels.
    pub stride: usize,
}

/// The filters that take the row above into account pixel by pixel, which are
/// the dear ones to undo: Average, and Paeth after it.
const AVERAGE: u8 = 3;
const PAETH: u8 = 4;

/// Undoes the filters of the first `rows` rows of `filtered` into `out`. `above`
/// starts with the row before them, or is empty for none. O(pixels).
pub fn undo(
    filtered: &[u8],
    layout: Layout,
    above: &[Pixel],
    out: &mut [Pixel],
    rows: usize,
) -> Result<(), Error> {
    let mut done = 0;
    while done < rows {
        let filtered = &filtered[done * layout.row..];
        let (before, out) = out.split_at_mut(done * layout.stride);
        let above = match done.checked_sub(1) {
            Some(last) => &before[last * layout.stride..],
            None => above,
        };
        let filter = |i: usize| filtered[i * layout.row];
        let dear = |most: usize| (0..most).filter(|&i| filter(i) >= AVERAGE).count();
        // Rows that go together cost as if all of them were dear.
        done += match filter(0) {
            0..AVERAGE => alone(filtered, layout, above, out),
            _ if rows - done >= 4 && dear(4) >= 3 => together::<4>(filtered, layout, above, out)?,
            _ if rows - done >= 2 && dear(2) == 2 => together::<2>(filtered, layout, above, out)?,
            _ => together::<1>(filtered, layout, above, out)?,
        };
    }
    Ok(())
}

/// Undoes None, Sub, or Up in the first row of `filtered`, and returns how many
/// rows that is. O(pixels).
fn alone(filtered: &[u8], layout: Layout, above: &[Pixel], out: &mut [Pixel]) -> usize {
    let out = &mut out[..layout.width];
    let from = &filtered[layout.first..];
    match layout.step {
        1 => spread::<1>(from, out),
        2 => spread::<2>(from, out),
        3 => spread::<3>(from, out),
        4 => spread::<4>(from, out),
        6 => spread::<6>(from, out),
        _ => spread::<8>(from, out),
    }
    match filtered[0] {
        0 => {}
        1 => add_left(out),
        _ => {
            let bytes = out.as_flattened_mut().iter_mut();
            for (byte, above) in bytes.zip(above.as_flattened()) {
                *byte = byte.wrapping_add(*above);
            }
        }
    }
    1
}

/// Copies pixels that start `STEP` bytes after each other. O(pixels).
fn spread<const STEP: usize>(from: &[u8], out: &mut [Pixel]) {
    if STEP == 4 {
        let out = out.as_flattened_mut();
        out.copy_from_slice(&from[..out.len()]);
    } else if STEP == 1 {
        for (pixel, &byte) in out.iter_mut().zip(from) {
            *pixel = [byte, 0, 0, 0];
        }
    } else {
        for (pixel, from) in out.iter_mut().zip(from.windows(4).step_by(STEP)) {
            pixel.copy_from_slice(from);
        }
    }
}

/// Adds to each pixel those before it. O(pixels).
fn add_left(pixels: &mut [Pixel]) {
    let mut left = 0;
    let (fours, rest) = pixels.as_chunks_mut::<4>();
    for pixels in fours {
        let sums = Lanes::of(pixels.map(u32::from_le_bytes));
        let sums = sums.add(sums.pushed(0));
        let sums = sums.add(sums.pushed(0).pushed(0));
        let sums = sums.add(Lanes::of([left; 4])).words();
        *pixels = sums.map(u32::to_le_bytes);
        left = sums[3];
    }
    let mut left = left.to_le_bytes();
    for pixel in rest {
        for (byte, left) in pixel.iter_mut().zip(&mut left) {
            *left = left.wrapping_add(*byte);
            *byte = *left;
        }
    }
}

/// Undoes any filters in the first `ROWS` rows of `filtered`, 1 to 4 of them, at
/// once, and returns `ROWS`. Each row is worked on a pixel behind the one above
/// it, so what its pixel is predicted from is known by then. O(pixels).
fn together<const ROWS: usize>(
    filtered: &[u8],
    layout: Layout,
    above: &[Pixel],
    out: &mut [Pixel],
) -> Result<usize, Error> {
    let Layout {
        row,
        first,
        step,
        width,
        stride,
    } = layout;
    let mut filters = [0; 4];
    for (i, filter) in filters[..ROWS].iter_mut().enumerate() {
        *filter = filtered[i * row];
        if *filter > PAETH {
            return Err(Error::Corrupt("invalid filter type"));
        }
    }
    let mut front = Front::new(filters);
    // The turns in which not every row has a pixel.
    let edge = |turn: usize, front: &mut Front, out: &mut [Pixel]| {
        let pixel = |i: usize| turn.checked_sub(i).filter(|&x| i < ROWS && x < width);
        let from = std::array::from_fn(|i| {
            pixel(i).map_or(0, |x| word(&filtered[i * row + first + x * step..]))
        });
        let above = pixel(0).and_then(|x| above.get(x)).copied();
        let done = front.step(u32::from_le_bytes(above.unwrap_or_default()), from);
        for (i, done) in done.into_iter().enumerate() {
            if let Some(x) = pixel(i) {
                out[i * stride + x] = done.to_le_bytes();
            }
        }
    };
    let last = ROWS - 1;
    for turn in 0..last.min(width) {
        edge(turn, &mut front, out);
    }
    if let Some(most) = width.checked_sub(last + 1) {
        // The pixels of each row in the turns in which every row has one.
        let from: [&[u8]; ROWS] = std::array::from_fn(|i| {
            &filtered[i * row + first + (last - i) * step..][..most * step + 4]
        });
        let mut rows = out.chunks_mut(stride);
        let mut out: [&mut [Pixel]; ROWS] = std::array::from_fn(|i| {
            let row = rows.next().expect("there is room for each row");
            &mut row[last - i..][..most + 1]
        });
        let above = above.get(last..).unwrap_or_default();
        for x in 0..most + 1 {
            let mut pixels = [0; 4];
            for (pixel, from) in pixels.iter_mut().zip(from) {
                *pixel = word(&from[x * step..]);
            }
            let above = above.get(x).copied().unwrap_or_default();
            let done = front.step(u32::from_le_bytes(above), pixels);
            for (out, done) in out.iter_mut().zip(done) {
                out[x] = done.to_le_bytes();
            }
        }
    }
    for turn in width..width + last {
        edge(turn, &mut front, out);
    }
    Ok(ROWS)
}

/// The first four bytes. O(1).
#[inline(always)]
fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// The last pixel undone in each of four rows, and the one above it.
struct Front {
    left: Lanes,
    above: Lanes,
    /// Which rows are predicted by the pixel to the left, by that above, by
    /// that above to the left, and by the mean of the first two.
    lefts: Lanes,
    aboves: Lanes,
    corners: Lanes,
    means: Lanes,
}

impl Front {
    /// Before the first pixel of rows with these filters. O(1).
    fn new(filters: [u8; 4]) -> Self {
        let rows = |of: [u8; 2]| {
            Lanes::of(filters.map(|filter| if of.contains(&filter) { !0 } else { 0 }))
        };
        Front {
            left: Lanes::of([0; 4]),
            above: Lanes::of([0; 4]),
            lefts: rows([1, PAETH]),
            aboves: rows([2, PAETH]),
            corners: rows([PAETH; 2]),
            means: rows([AVERAGE; 2]),
        }
    }

    /// Undoes the next pixel of each row, a pixel behind the row above it, given
    /// that above the first row's. O(1).
    #[inline(always)]
    fn step(&mut self, first: u32, filtered: [u32; 4]) -> [u32; 4] {
        let (left, corner) = (self.left, self.above);
        self.above = left.pushed(first);
        // Paeth's predictor gives the one that is not zero if two are.
        let predicted = paeth(
            left.and(self.lefts),
            self.above.and(self.aboves),
            corner.and(self.corners),
        );
        let mean = left.mean(self.above).and(self.means);
        self.left = Lanes::of(filtered).add(predicted.or(mean));
        self.left.words()
    }
}

/// The Paeth predictor of the bytes to the `left`, `above`, and above to the
/// left of each: whichever is nearest to `left + above - corner`, and the first
/// of those that are as near. O(1).
///
/// That sum is as far from the greater of `left` and `above` as `corner` is from
/// the smaller, and the other way round, and as far from `corner` as these two
/// distances differ. Where `corner` is not between the two, the distance to the
/// nearer counts as zero.
#[inline(always)]
fn paeth(left: Lanes, above: Lanes, corner: Lanes) -> Lanes {
    let (low, high) = (left.min(above), left.max(above));
    let (to_high, to_low) = (corner.less(low), high.less(corner));
    let (near, far) = (to_high.min(to_low), to_high.max(to_low));
    let nearer = near.equals(to_high).pick(high, low);
    let is_nearest = far.less(near).min(near).equals(near);
    is_nearest.pick(nearer, corner)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The predictor as the specification (9.4) words it. O(1).
    fn specified(left: u8, above: u8, corner: u8) -> u8 {
        let [a, b, c] = [left, above, corner].map(i32::from);
        let estimate = a + b - c;
        let [to_a, to_b, to_c] = [a, b, c].map(|value| (estimate - value).abs());
        if to_a <= to_b && to_a <= to_c {
            left
        } else if to_b <= to_c {
            above
        } else {
            corner
        }
    }

    #[test]
    fn predicts_by_paeth_from_any_bytes() {
        for left in 0..=255 {
            for above in 0..=255 {
                for corners in [0u8, 64, 128, 192] {
                    let corners: [Pixel; 16] = std::array::from_fn(|i| {
                        std::array::from_fn(|j| corners + (4 * i + j) as u8)
                    });
                    for corners in corners.as_chunks::<4>().0 {
                        let all = |byte: u8| Lanes::of([u32::from_le_bytes([byte; 4]); 4]);
                        let corner = Lanes::of(corners.map(u32::from_le_bytes));
                        let predicted = paeth(all(left), all(above), corner).words();
                        let expected = corners.map(|corners| {
                            u32::from_le_bytes(corners.map(|corner| specified(left, above, corner)))
                        });
                        assert_eq!(predicted, expected, "{left} {above} {corners:?}");
                    }
                }
            }
        }
    }

    /// Rows of every filter in every order undo to what the specification
    /// says, for each size of a pixel, with and without a row above.
    #[test]
    fn undoes_rows_as_specified() {
        let mut state = 0x2545_f491u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 9) as u8
        };
        for (bytes, first, step) in [1, 2, 3, 4, 6, 8].iter().flat_map(|&step| {
            let firsts = if step > 4 { vec![1, step - 3] } else { vec![1] };
            firsts
                .into_iter()
                .map(move |first| (step.min(4), first, step))
        }) {
            for width in [1, 2, 3, 4, 5, 9, 40] {
                for turn in 0..40 {
                    let (row, rows) = (1 + step * width, 1 + turn % 9);
                    let mut filtered: Vec<u8> = (0..rows * row + PAST).map(|_| next()).collect();
                    for (i, row) in filtered.chunks_mut(row).enumerate().take(rows) {
                        // All of one filter, or mixed.
                        row[0] = if turn < 5 {
                            turn as u8
                        } else {
                            (row[0] ^ i as u8) % 5
                        };
                    }
                    let mut pixels = vec![[0; 4]; width];
                    if turn % 2 == 1 {
                        pixels.fill_with(|| std::array::from_fn(|_| next()));
                    }
                    // Rows follow each other, or leave what lies between.
                    let stride = width * (1 + turn % 2);
                    let layout = Layout {
                        row,
                        first,
                        step,
                        width,
                        stride,
                    };
                    let mut out = vec![[7; 4]; rows * stride];
                    let above = if turn % 2 == 1 { &pixels[..] } else { &[] };
                    undo(&filtered, layout, above, &mut out, rows).unwrap();
                    for y in 0..rows {
                        for x in 0..width {
                            pixels.push(std::array::from_fn(|i| {
                                let at = pixels.len();
                                let left = if x > 0 { pixels[at - 1][i] } else { 0 };
                                let above = pixels[at - width][i];
                                let corner = if x > 0 { pixels[at - width - 1][i] } else { 0 };
                                let predicted = match filtered[y * row] {
                                    0 => 0,
                                    1 => left,
                                    2 => above,
                                    3 => ((u16::from(left) + u16::from(above)) / 2) as u8,
                                    _ => specified(left, above, corner),
                                };
                                let byte = filtered[y * row + first + x * step + i];
                                predicted.wrapping_add(byte)
                            }));
                        }
                    }
                    let expected = pixels[width..].chunks(width);
                    for (got, expected) in out.chunks(stride).zip(expected) {
                        for (got, expected) in got.iter().zip(expected) {
                            assert_eq!(got[..bytes], expected[..bytes], "{step} {width} {turn}");
                        }
                        assert!(got[width..].iter().all(|&pixel| pixel == [7; 4]));
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_an_unknown_filter() {
        let layout = Layout {
            row: 2,
            first: 1,
            step: 1,
            width: 1,
            stride: 1,
        };
        for filters in [[5, 0, 0, 0], [4, 4, 4, 5], [3, 255, 0, 0]] {
            let mut filtered = filters.map(|filter| [filter, 1]).as_flattened().to_vec();
            filtered.extend([0; PAST]);
            let undone = undo(&filtered, layout, &[], &mut [[0; 4]; 4], 4);
            assert_eq!(undone, Err(Error::Corrupt("invalid filter type")));
        }
    }
}

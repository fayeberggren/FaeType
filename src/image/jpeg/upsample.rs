//! Upsampling of subsampled components to the image's resolution, as djpeg
//! does by default. At a 2:1 ratio a triangle filter weighs the nearer
//! sample 3 and the further 1, its halves rounding up and down in turn.
//! Other ratios replicate samples, as does a horizontal 2:1 ratio of a
//! component at most two samples wide. Samples past a component's edge
//! repeat the edge.

use crate::simd::{Kernel, Task};

/// The most pixels of a row made at a time, a multiple of [`CHUNK`] and of every
/// number of pixels a sample gives.
pub(super) const STEP: usize = 3 * CHUNK;

/// The pixels that one round of the filters makes.
const CHUNK: usize = 64;

/// How many bytes a component's samples need after those of its last row,
/// whatever they are.
pub(super) const AFTER: usize = CHUNK;

/// A component's samples as they decode, `width` by `height` of them real:
/// a row of MCUs from the component's row `first` on, with the `above` rows above
/// it before them, 1 where a ratio is 2 down. Rows start `stride` apart, each with a byte before its first
/// sample and after its last that repeats it.
pub(super) struct Plane<'a> {
    pub(super) samples: &'a [u8],
    pub(super) stride: usize,
    pub(super) above: usize,
    pub(super) first: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

/// A row of pixels to make from a component's samples: from the row of them
/// `near` it and the `far` one on its other side, each from the byte before its
/// first sample on.
pub(super) struct Line<'a> {
    near: &'a [u8],
    far: &'a [u8],
    filter: Filter,
}

enum Filter {
    /// Each sample gives this many pixels.
    Repeat(usize),
    /// Each gives one, filtered between the rows; what is added before the
    /// quotient rounds down.
    Down(u16),
    /// Each gives two, filtered along the rows and between them; what is added
    /// for the left one and for the right.
    Across([u16; 2]),
}

impl<'a> Line<'a> {
    /// The output row `y` of a component whose samples cover `ratio` pixels
    /// across and down each. O(1).
    pub(super) fn new(plane: &Plane<'a>, ratio: [usize; 2], y: usize) -> Self {
        let row = |y: usize| {
            let y = y.min(plane.height - 1) + plane.above - plane.first;
            &plane.samples[y * plane.stride..]
        };
        let near = row(y / ratio[1]);
        // The further row lies above an even output row and below an odd one.
        let odd = y % 2;
        let further = || row((y / 2 + odd).saturating_sub(1 - odd));
        let (far, filter) = match ratio {
            [2, 1] if plane.width > 2 => (near, Filter::Across([4, 8])),
            [2, 2] if plane.width > 2 => (further(), Filter::Across([8, 7])),
            [1, 2] => (further(), Filter::Down(1 + odd as u16)),
            [across, _] => (near, Filter::Repeat(across)),
        };
        Line { near, far, filter }
    }

    /// Returns the raw sample row starting at column 0 when this component is
    /// unsubsampled (`Filter::Repeat(1)`), or `None` otherwise. O(1).
    pub(super) fn plain_row(&self) -> Option<&'a [u8]> {
        match self.filter {
            Filter::Repeat(1) => Some(&self.near[1..]),
            _ => None,
        }
    }

    /// Returns the raw `(near, far, add)` slices for a fused horizontal-and-vertical
    /// triangle filter (`2:1` or `2:2`), or `None` for other filters. O(1).
    pub(super) fn across_rows(&self) -> Option<(&'a [u8], &'a [u8], [u16; 2])> {
        match self.filter {
            Filter::Across(add) => Some((self.near, self.far, add)),
            _ => None,
        }
    }

    /// Its `count` pixels from `x` on, a multiple of [`STEP`], and as many more as
    /// fill the last 32, which may be any: made in `room` where they are not
    /// samples themselves. O(`count`).
    #[inline]
    pub(super) fn pixels<'b>(
        &'b self,
        x: usize,
        count: usize,
        room: &'b mut [u8; STEP],
    ) -> &'b [u8] {
        let needed = count.next_multiple_of(32);
        let rows = [self.near, self.far];
        match self.filter {
            Filter::Repeat(1) => return &self.near[1 + x..][..needed],
            Filter::Repeat(across) => {
                let samples = &self.near[1 + x / across..];
                let out = &mut room[..count.next_multiple_of(across)];
                match across {
                    2 => repeat::<2>(samples, out),
                    3 => repeat::<3>(samples, out),
                    _ => repeat::<4>(samples, out),
                }
            }
            Filter::Down(add) => Kernel::chosen().run(Down {
                rows: rows.map(|row| &row[1 + x..]),
                add,
                out: &mut room[..count],
            }),
            Filter::Across(add) => Kernel::chosen().run(Across {
                rows: rows.map(|row| &row[x / 2..]),
                add,
                out: &mut room[..count.next_multiple_of(CHUNK)],
            }),
        }
        &room[..needed]
    }
}

/// Writes each of `samples` `N` times into a slice whose length is a multiple
/// of `N`. O(`out`).
fn repeat<const N: usize>(samples: &[u8], out: &mut [u8]) {
    for (out, &sample) in out.as_chunks_mut::<N>().0.iter_mut().zip(samples) {
        *out = [sample; N];
    }
}

/// Weighs a sample of the nearer row with that of the further. O(1).
#[inline(always)]
fn weighed(near: u8, far: u8) -> u16 {
    3 * u16::from(near) + u16::from(far)
}

/// [`Filter::Down`]. O(`out`).
struct Down<'a> {
    rows: [&'a [u8]; 2],
    add: u16,
    out: &'a mut [u8],
}

impl Task for Down<'_> {
    #[inline(always)]
    fn run(self) {
        let [near, far] = self.rows;
        for ((out, near), far) in self.out.iter_mut().zip(near).zip(far) {
            *out = ((weighed(*near, *far) + self.add) >> 2) as u8;
        }
    }
}

/// [`Filter::Across`]. O(`out`).
struct Across<'a> {
    rows: [&'a [u8]; 2],
    add: [u16; 2],
    out: &'a mut [u8],
}

impl Task for Across<'_> {
    #[inline(always)]
    fn run(self) {
        for (i, out) in self.out.as_chunks_mut::<CHUNK>().0.iter_mut().enumerate() {
            // Two more are needed than half a chunk, and sixteen cost less.
            let [near, far]: [&[u8; CHUNK / 2 + 16]; 2] = self.rows.map(|row| {
                let row = &row[i * CHUNK / 2..];
                row.first_chunk().expect("the samples end with room")
            });
            let sums: [u16; CHUNK / 2 + 16] = std::array::from_fn(|i| weighed(near[i], far[i]));
            let [left, middle, right] = [0, 1, 2].map(|at| &sums[at..][..CHUNK / 2]);
            let pixels = |further: &[u16], add: u16| -> [u16; CHUNK / 2] {
                std::array::from_fn(|i| (3 * middle[i] + further[i] + add) >> 4)
            };
            let (left, right) = (pixels(left, self.add[0]), pixels(right, self.add[1]));
            for (i, out) in out.as_chunks_mut().0.iter_mut().enumerate() {
                *out = (left[i] | right[i] << 8).to_le_bytes();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upsamples every row of `samples`, `width` × `height`, to
    /// `out_width` × `out_height`. O(output).
    fn upsample(
        samples: &[u8],
        width: usize,
        height: usize,
        ratio: (usize, usize),
        out: (usize, usize),
    ) -> Vec<u8> {
        // With the row above the first, which must not matter.
        let mut padded = vec![99; width + 2];
        for row in samples.chunks(width) {
            padded.extend([&row[..1], row, &row[width - 1..]].concat());
        }
        padded.extend([77; AFTER]);
        let plane = Plane {
            samples: &padded,
            stride: width + 2,
            above: 1,
            first: 0,
            width,
            height,
        };
        let mut result = Vec::with_capacity(out.0 * out.1);
        for y in 0..out.1 {
            let line = Line::new(&plane, [ratio.0, ratio.1], y);
            for x in (0..out.0).step_by(STEP) {
                let (count, mut room) = (STEP.min(out.0 - x), [0; STEP]);
                result.extend(&line.pixels(x, count, &mut room)[..count]);
            }
        }
        result
    }

    #[test]
    fn filters_2_to_1_horizontally() {
        // Edges keep their sample; between, 3/4 nearer and 1/4 further,
        // rounding up by 1/4 and 2/4.
        assert_eq!(
            upsample(&[0, 100, 200], 3, 1, (2, 1), (6, 1)),
            [0, 25, 75, 125, 175, 200]
        );
        // Two samples wide replicates.
        assert_eq!(upsample(&[0, 100], 2, 1, (2, 1), (4, 1)), [0, 0, 100, 100]);
        // So they do across the steps a row is made in.
        let samples: Vec<u8> = (0..300).map(|x| (x * x % 251) as u8).collect();
        let row = upsample(&samples, 300, 1, (2, 1), (600, 1));
        for (x, &pixel) in row.iter().enumerate() {
            let [near, far] = [x / 2, (x + x % 2 * 2).saturating_sub(1) / 2];
            let [near, far] = [near, far.min(299)].map(|x| u32::from(samples[x]));
            let expected = (3 * near + far + 1 + x as u32 % 2) / 4;
            assert_eq!(u32::from(pixel), expected, "{x}");
        }
        // An odd output width drops the last sample.
        assert_eq!(
            upsample(&[0, 100, 200], 3, 1, (2, 1), (5, 1)),
            [0, 25, 75, 125, 175]
        );
    }

    #[test]
    fn filters_2_to_1_vertically() {
        let rows = upsample(&[0, 100, 200], 1, 3, (1, 2), (1, 6));
        // Row 0: (3 × 0 + 0 + 1) >> 2; row 1: (3 × 0 + 100 + 2) >> 2; ...
        assert_eq!(rows, [0, 25, 75, 125, 175, 200]);
    }

    #[test]
    fn filters_2_to_1_both_ways() {
        // Column sums 3 × near + far, then horizontal 3:1 with biases 8, 7.
        let samples = [0, 64, 128, 0, 64, 128];
        let out = upsample(&samples, 3, 2, (2, 2), (6, 4));
        // Every row's column sums are 4 × the column's value.
        let sums: [u16; 3] = [0, 256, 512];
        let mut expected = Vec::new();
        for i in 0..3 {
            let this = 3 * sums[i];
            expected.push(((this + sums[i.saturating_sub(1)] + 8) >> 4) as u8);
            expected.push(((this + sums[(i + 1).min(2)] + 7) >> 4) as u8);
        }
        for row in out.chunks(6) {
            assert_eq!(row, expected);
        }
        assert_eq!(expected, [0, 16, 48, 80, 112, 128]);
        // Vertical weights: a 0 row over a 100 row.
        let out = upsample(&[0, 0, 0, 100, 100, 100], 3, 2, (2, 2), (6, 4));
        assert_eq!(
            out.chunks(6).map(|row| row[2]).collect::<Vec<_>>(),
            [0, 25, 75, 100]
        );
    }

    #[test]
    fn replicates_other_ratios() {
        assert_eq!(
            upsample(&[1, 2], 2, 1, (4, 1), (7, 1)),
            [1, 1, 1, 1, 2, 2, 2]
        );
        assert_eq!(
            upsample(&[1, 2, 3, 4], 2, 2, (2, 2), (4, 4)),
            [1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]
        );
        assert_eq!(upsample(&[5], 1, 1, (1, 4), (1, 3)), [5, 5, 5]);
    }
}

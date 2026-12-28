//! What a decoder gives of an image: its pixels, or, for one drawn smaller,
//! averages of them, and all of those or the ones that show. The decoders
//! hand over the image's rows from the top down and keep none, so an image
//! takes the memory of what is drawn of it, whatever its own size.

use super::Size;

/// The part of an image to decode. Reduced by `factor`, the image has a
/// pixel for every `factor[0]` × `factor[1]` of its own, fewer at its right
/// and bottom edges, each their exact average (or, for JPEG at 2, 4, or 8
/// along both axes, the transform's per-component average); the part holds
/// `size` of those from `from` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub factor: [u32; 2],
    pub from: [u32; 2],
    pub size: Size,
}

impl Part {
    /// All of an image of `size`, reduced by `factor`. O(1).
    pub fn reduced(size: Size, factor: [u32; 2]) -> Part {
        Part {
            factor,
            from: [0, 0],
            size: Size {
                width: size.width.div_ceil(factor[0]),
                height: size.height.div_ceil(factor[1]),
            },
        }
    }

    /// Whether it holds every pixel of `other`. O(1).
    pub fn holds(&self, other: &Part) -> bool {
        let within = |from: u32, size: u32, other: u32, other_size: u32| {
            from <= other && other + other_size <= from + size
        };
        let ([left, top], [x, y]) = (self.from, other.from);
        self.factor == other.factor
            && within(left, self.size.width, x, other.size.width)
            && within(top, self.size.height, y, other.size.height)
    }

    /// All the pixels of an image of `size`. O(1).
    pub fn whole(size: Size) -> Part {
        Part::reduced(size, [1, 1])
    }
}

/// Writes a part of an image from the image's rows.
pub(super) struct Rows<'a> {
    part: Part,
    /// The image's size, and how many of its rows it has given.
    size: Size,
    given: usize,
    /// Room for one of those that [`Rows::add`] takes.
    row: Vec<u8>,
    /// For each of the part's columns, the sums of red, green, and blue,
    /// each times alpha, and of alpha, over the rows that its next row
    /// averages.
    sums: Vec<[u64; 4]>,
    output: &'a mut [u8],
}

impl<'a> Rows<'a> {
    /// The rows of an image of `size`, whose `part` goes into `output`, at
    /// least its [`Size::bytes`] long. O(1) for its zeroed memory.
    pub fn new(part: Part, size: Size, output: &'a mut [u8]) -> Rows<'a> {
        let averaged = part.factor != [1, 1];
        Rows {
            part,
            size,
            given: 0,
            row: Vec::new(),
            sums: vec![
                [0; 4];
                if averaged {
                    part.size.width as usize
                } else {
                    0
                }
            ],
            output: &mut output[..part.size.bytes()],
        }
    }

    /// Takes the image's next row, straight RGBA8, which `write` writes to all of
    /// what it is given, unless the part has none of it. O(w) for its w pixels.
    pub fn add(&mut self, write: impl FnOnce(&mut [u8])) {
        let bytes = 4 * self.size.width as usize;
        if self.part == Part::whole(self.size) {
            write(&mut self.output[self.given * bytes..][..bytes]);
            self.given += 1;
            return;
        }
        let mut row = std::mem::take(&mut self.row);
        row.resize(bytes, 0);
        let [_, top] = self.part.from;
        if self.given / self.part.factor[1] as usize >= top as usize {
            write(&mut row);
        }
        self.push(&row);
        self.row = row;
    }

    /// Takes the image's next row, straight RGBA8. Averages are of
    /// premultiplied colours, as filtering takes them. O(w) for its w
    /// pixels.
    pub fn push(&mut self, row: &[u8]) {
        let [across, down] = self.part.factor.map(|factor| factor as usize);
        let [left, top] = self.part.from.map(|from| from as usize);
        let y = self.given;
        self.given += 1;
        let stride = 4 * self.part.size.width as usize;
        let out = (y / down).checked_sub(top).map(|y| y * stride);
        let Some(out) = out.and_then(|at| self.output.get_mut(at..at + stride)) else {
            return;
        };
        if [across, down] == [1, 1] {
            out.copy_from_slice(&row[4 * left..][..stride]);
            return;
        }
        let averaged = || row.chunks(4 * across).skip(left);
        for (sums, pixels) in self.sums.iter_mut().zip(averaged()) {
            for pixel in pixels.chunks_exact(4) {
                let [r, g, b, a] = [0, 1, 2, 3].map(|i| u64::from(pixel[i]));
                for (sum, value) in sums.iter_mut().zip([r * a, g * a, b * a, a]) {
                    *sum += value;
                }
            }
        }
        if !(y + 1).is_multiple_of(down) && y + 1 != self.size.height as usize {
            return;
        }
        let rows = y % down + 1;
        let columns = self.sums.iter_mut().zip(averaged());
        for (out, (sums, pixels)) in out.chunks_exact_mut(4).zip(columns) {
            let count = (rows * pixels.len() / 4) as u64;
            let [r, g, b, a] = std::mem::take(sums);
            let nearest = |sum: u64, of: u64| ((sum + of / 2) / of.max(1)) as u8;
            let color = [nearest(r, a), nearest(g, a), nearest(b, a)];
            out[..3].copy_from_slice(&color);
            out[3] = nearest(a, count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pixels of `width` × `height`, of every alpha. O(pixels).
    fn noise(width: usize, height: usize) -> Vec<u8> {
        let mut state = 0x2545_f491u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        (0..4 * width * height).map(|_| next()).collect()
    }

    /// `part` of `pixels`, an image `width` pixels wide. O(pixels).
    fn taken(pixels: &[u8], width: usize, part: Part) -> Vec<u8> {
        let mut output = vec![7; part.size.bytes()];
        let size = Size {
            width: width as u32,
            height: (pixels.len() / (4 * width)) as u32,
        };
        let mut rows = Rows::new(part, size, &mut output);
        pixels.chunks(4 * width).for_each(|row| rows.push(row));
        output
    }

    #[test]
    fn averages_premultiplied_colors_exactly() {
        let (width, height) = (13, 11);
        let size = Size {
            width: 13,
            height: 11,
        };
        let pixels = noise(width, height);
        for factor in [[1, 1], [2, 1], [1, 3], [4, 4], [5, 2], [13, 11]] {
            let part = Part::reduced(size, factor);
            let output = taken(&pixels, width, part);
            let [across, down] = factor.map(|factor| factor as usize);
            for (i, got) in output.chunks(4).enumerate() {
                let columns = part.size.width as usize;
                let (x, y) = (i % columns * across, i / columns * down);
                let mut sums = [0.0; 4];
                let mut count = 0.0;
                for y in y..(y + down).min(height) {
                    for x in x..(x + across).min(width) {
                        let pixel = &pixels[4 * (y * width + x)..][..4];
                        let alpha = f64::from(pixel[3]) / 255.0;
                        for (sum, &value) in sums.iter_mut().zip(&pixel[..3]) {
                            *sum += f64::from(value) * alpha;
                        }
                        sums[3] += f64::from(pixel[3]);
                        count += 1.0;
                    }
                }
                if factor == [1, 1] || sums[3] == 0.0 {
                    continue;
                }
                let alpha = sums[3] / 255.0;
                let exact = [sums[0] / alpha, sums[1] / alpha, sums[2] / alpha];
                for (&got, exact) in got.iter().zip(exact.into_iter().chain([sums[3] / count])) {
                    assert!((f64::from(got) - exact).abs() <= 0.500_001, "{factor:?}");
                }
            }
            if factor == [1, 1] {
                assert_eq!(output, pixels);
            }
        }
    }

    #[test]
    fn gives_the_pixels_of_a_part_as_the_whole_has_them() {
        let size = Size {
            width: 13,
            height: 11,
        };
        let pixels = noise(13, 11);
        for factor in [[1, 1], [3, 2]] {
            let whole = Part::reduced(size, factor);
            let all = taken(&pixels, 13, whole);
            for from in [[0, 0], [1, 2], [3, 4]] {
                let size = Size {
                    width: whole.size.width - from[0],
                    height: 2,
                };
                let part = taken(
                    &pixels,
                    13,
                    Part {
                        from,
                        size,
                        ..whole
                    },
                );
                let [left, top] = from.map(|from| from as usize);
                let rows = all.chunks(whole.size.width as usize * 4).skip(top);
                let expected: Vec<u8> = rows
                    .take(2)
                    .flat_map(|row| &row[4 * left..])
                    .copied()
                    .collect();
                assert_eq!(part, expected, "{factor:?} from {from:?}");
            }
        }
    }

    #[test]
    fn holds_the_sums_of_the_largest_average() {
        // One row of the widest image, white, averaged with itself as often
        // as it is wide.
        let row = vec![255; 4 * 65_535];
        let side = 65_535;
        let part = Part::reduced(
            Size {
                width: side,
                height: side,
            },
            [side, side],
        );
        let mut output = [0; 4];
        let size = Size {
            width: side,
            height: side,
        };
        let mut rows = Rows::new(part, size, &mut output);
        rows.push(&row);
        let most = rows.sums[0].map(|sum| sum.checked_mul(u64::from(side)));
        assert!(most.iter().all(Option::is_some), "{most:?}");
    }
}

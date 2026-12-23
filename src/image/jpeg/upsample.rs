//! Upsampling of subsampled components to the image's resolution, as djpeg
//! does by default. At a 2:1 ratio a triangle filter weighs the nearer
//! sample 3 and the further 1, its halves rounding up and down in turn.
//! Other ratios replicate samples, as does a horizontal 2:1 ratio of a
//! component at most two samples wide. Samples past a component's edge
//! repeat the edge.

/// A component's samples as they decode, `width` by `height` of them real,
/// the rest padding to whole blocks: the last rows decoded, `stride` apart,
/// each at its number modulo the rows held.
pub(super) struct Plane<'a> {
    pub(super) samples: &'a [u8],
    pub(super) stride: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Plane<'_> {
    /// Row `y`, clamped to the real rows.
    fn row(&self, y: usize) -> &[u8] {
        let y = y.min(self.height - 1) % (self.samples.len() / self.stride);
        &self.samples[y * self.stride..][..self.width]
    }
}

/// Writes output row `y` of a component sampled at 1 / `horizontal` and
/// 1 / `vertical` of the image's resolution to `out`, which holds
/// `horizontal` samples for each of the component's. `sums` is scratch
/// space: pass the same one for every row. O(out).
pub(super) fn upsample_row(
    plane: &Plane,
    horizontal: usize,
    vertical: usize,
    y: usize,
    sums: &mut Vec<u16>,
    out: &mut [u8],
) {
    let near = plane.row(y / vertical);
    // At a vertical 2:1 ratio, the further row lies above an even output row
    // and below an odd one.
    let odd = y % 2;
    let weighed = || {
        let far = plane.row((y / 2 + odd).saturating_sub(1 - odd));
        let pairs = near.iter().zip(far);
        pairs.map(|(&near, &far)| 3 * u16::from(near) + u16::from(far))
    };
    match (horizontal, vertical) {
        (1, 2) => {
            for (sample, sum) in out.iter_mut().zip(weighed()) {
                *sample = ((sum + 1 + odd as u16) >> 2) as u8;
            }
        }
        (1, _) => out.copy_from_slice(near),
        (2, 1) if plane.width > 2 => widen(near.iter().map(|&s| s.into()), [1, 2], 2, sums, out),
        (2, 2) if plane.width > 2 => widen(weighed(), [8, 7], 4, sums, out),
        _ => {
            for (samples, &sample) in out.chunks_exact_mut(horizontal).zip(near) {
                samples.fill(sample);
            }
        }
    }
}

/// Writes two output samples for each of a row's `sums`: three times the sum
/// plus the one to its left, then to its right, plus its of `halves`, over
/// 2^`shift`. `padded` is scratch space. O(out).
fn widen(
    sums: impl Iterator<Item = u16>,
    halves: [u16; 2],
    shift: u32,
    padded: &mut Vec<u16>,
    out: &mut [u8],
) {
    padded.clear();
    padded.push(0);
    padded.extend(sums);
    padded[0] = padded[1];
    padded.push(padded[padded.len() - 1]);
    for (pair, sums) in out.chunks_exact_mut(2).zip(padded.windows(3)) {
        pair[0] = ((3 * sums[1] + sums[0] + halves[0]) >> shift) as u8;
        pair[1] = ((3 * sums[1] + sums[2] + halves[1]) >> shift) as u8;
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
        let plane = Plane {
            samples,
            stride: width,
            width,
            height,
        };
        let mut result = Vec::with_capacity(out.0 * out.1);
        let mut row = vec![0; width * ratio.0];
        let mut sums = Vec::new();
        for y in 0..out.1 {
            upsample_row(&plane, ratio.0, ratio.1, y, &mut sums, &mut row);
            result.extend(&row[..out.0]);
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

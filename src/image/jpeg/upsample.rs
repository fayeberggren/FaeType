//! Upsampling of subsampled components to the image's resolution, as
//! libjpeg-turbo's default does (`jdsample.c`): its triangle filter for
//! the 2:1 ratios, 3/4 of the nearer sample and 1/4 of the further, with
//! its alternating rounding biases, and replication for the others and
//! for components two samples wide or narrower, whose 2:1 horizontal
//! ratios libjpeg-turbo replicates. Rows past the component's top and
//! bottom repeat its first and last, as `jdmainct.c`'s context rows do.

/// A component's decoded samples: its rows `stride` apart, `width` by
/// `height` of them real, the rest padding to whole blocks.
pub(super) struct Plane<'a> {
    pub(super) samples: &'a [u8],
    pub(super) stride: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Plane<'_> {
    /// Row `y`, clamped to the real rows.
    fn row(&self, y: isize) -> &[u8] {
        let y = y.clamp(0, self.height as isize - 1) as usize;
        &self.samples[y * self.stride..y * self.stride + self.width]
    }
}

/// Writes output row `y` of a component sampled at 1 / `horizontal` and
/// 1 / `vertical` of the image's resolution, as wide as `out`. O(out).
pub(super) fn upsample_row(
    plane: &Plane,
    horizontal: usize,
    vertical: usize,
    y: usize,
    out: &mut [u8],
) {
    let fancy_width = plane.width > 2;
    match (horizontal, vertical) {
        (1, 1) => out.copy_from_slice(&plane.row(y as isize)[..out.len()]),
        (2, 1) if fancy_width => {
            let row = plane.row(y as isize);
            for (i, pair) in out.chunks_mut(2).enumerate() {
                let near = 3 * u16::from(row[i]);
                pair[0] = ((near + u16::from(row[i.saturating_sub(1)]) + 1) >> 2) as u8;
                if let Some(right) = pair.get_mut(1) {
                    *right = ((near + u16::from(row[(i + 1).min(row.len() - 1)]) + 2) >> 2) as u8;
                }
            }
        }
        (1, 2) => {
            let (near, far, bias) = vertical_neighbors(plane, y);
            for (x, sample) in out.iter_mut().enumerate() {
                *sample = ((3 * u16::from(near[x]) + u16::from(far[x]) + bias) >> 2) as u8;
            }
        }
        (2, 2) if fancy_width => {
            let (near, far, _) = vertical_neighbors(plane, y);
            let sum = |i: usize| 3 * u16::from(near[i]) + u16::from(far[i]);
            for (i, pair) in out.chunks_mut(2).enumerate() {
                let this = 3 * sum(i);
                pair[0] = ((this + sum(i.saturating_sub(1)) + 8) >> 4) as u8;
                if let Some(right) = pair.get_mut(1) {
                    *right = ((this + sum((i + 1).min(plane.width - 1)) + 7) >> 4) as u8;
                }
            }
        }
        _ => {
            let row = plane.row((y / vertical) as isize);
            for (x, sample) in out.iter_mut().enumerate() {
                *sample = row[x / horizontal];
            }
        }
    }
}

/// For output row `y` of a 2:1 vertical ratio: the nearer input row, the
/// further one, above for even rows and below for odd, and the rounding
/// bias of `h1v2_fancy_upsample`, 1 above and 2 below.
fn vertical_neighbors<'a>(plane: &'a Plane, y: usize) -> (&'a [u8], &'a [u8], u16) {
    let row = (y / 2) as isize;
    if y.is_multiple_of(2) {
        (plane.row(row), plane.row(row - 1), 1)
    } else {
        (plane.row(row), plane.row(row + 1), 2)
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
        let mut result = vec![0; out.0 * out.1];
        for (y, row) in result.chunks_mut(out.0).enumerate() {
            upsample_row(&plane, ratio.0, ratio.1, y, row);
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
        // Two samples wide replicates, as libjpeg-turbo's h2v1_upsample.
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

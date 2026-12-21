//! A variation instance's coordinates, and `gvar` deltas applied with IUP.
//!
//! User settings normalize against `fvar`'s axes, unset axes at their
//! defaults, then pass through `avar`, and are rounded to 2.14 last
//! ([`tables::var`](super::super::tables::var)).
//! A glyph's `gvar` deltas are summed over its tuples, each scaled by its
//! scalar at the instance; a tuple that lists only some points infers the
//! deltas of the others from the nearest listed points before and after
//! them in their contour, by the original coordinates, as the `gvar`
//! chapter's interpolation of untouched points (IUP) specifies and
//! HarfBuzz computes it. Phantom points take explicit deltas only.

use super::super::tables::Result;
use super::super::tables::gvar::Gvar;
use super::super::tables::var::{Avar, Axis, to_2_14};
use super::{Point, Setting, Work};

/// The normalized 2.14 coordinates of `settings` on `axes`: an axis the
/// settings name takes the last value given for its tag, others their
/// default, then `avar` maps them. O(a × s + avar's mapping) for a axes and
/// s settings.
pub fn normalize(axes: &[Axis], avar: Option<&Avar>, settings: &[Setting]) -> Vec<i32> {
    let mut coords: Vec<i32> = axes
        .iter()
        .map(|axis| {
            let value = settings
                .iter()
                .rev()
                .find(|(tag, _)| *tag == axis.tag)
                .map_or(axis.default, |&(_, value)| value);
            axis.normalize(value)
        })
        .collect();
    if let Some(avar) = avar {
        avar.map(&mut coords);
    }
    coords.into_iter().map(to_2_14).collect()
}

/// The buffers delta application reuses.
#[derive(Debug, Default)]
pub struct Deltas {
    /// The summed delta of each point.
    pub total: Vec<Point>,
    tuple: Vec<Point>,
    referenced: Vec<bool>,
    x: Vec<i32>,
    y: Vec<i32>,
}

/// Sums into `deltas.total` the `gvar` deltas of `glyph` at `coords` for
/// its points `original`, phantom points last, whose contours end at the
/// exclusive indices `ends`, charging `work` as it goes, each part before
/// it is done but the packed point numbers, at most 32.767 of them, which
/// it reads with the headers when shared and with their tuple when
/// private: the shared point numbers and the axes of every tuple header,
/// then the points, which IUP may infer, and the listed deltas of every
/// tuple applied; it fails once that passes `work`'s limit. O(min(m + t ×
/// (a + n + l), limit) + m + l) for m shared point numbers, t tuples, a
/// axes, n points, and l listed deltas per tuple.
pub fn gvar(
    gvar: &Gvar,
    glyph: u16,
    coords: &[i32],
    original: &[Point],
    ends: &[usize],
    deltas: &mut Deltas,
    work: &mut Work,
) -> Result<()> {
    let count = original.len();
    deltas.total.clear();
    deltas.total.resize(count, [0.0, 0.0]);
    let Some(mut tuples) = gvar.glyph(glyph)? else {
        return Ok(());
    };
    work.charge(tuples.shared_points() as u64 + tuples.len() as u64 * coords.len().max(1) as u64)?;
    while let Some(tuple) = tuples.next(coords)? {
        let listed = if tuple.points.all() {
            count
        } else {
            tuple.points.count
        };
        work.charge((count + listed) as u64)?;
        tuple.deltas(listed, &mut deltas.x, &mut deltas.y)?;
        let scalar = tuple.scalar;
        if tuple.points.all() {
            for (total, (&x, &y)) in deltas.total.iter_mut().zip(deltas.x.iter().zip(&deltas.y)) {
                total[0] += x as f32 * scalar;
                total[1] += y as f32 * scalar;
            }
            continue;
        }
        deltas.tuple.clear();
        deltas.tuple.resize(count, [0.0, 0.0]);
        deltas.referenced.clear();
        deltas.referenced.resize(count, false);
        let mut index = 0;
        let (x, y) = (&deltas.x, &deltas.y);
        let (tuple_deltas, referenced) = (&mut deltas.tuple, &mut deltas.referenced);
        tuple.points.each(|point| {
            if point < count {
                referenced[point] = true;
                tuple_deltas[point][0] += x[index] as f32 * scalar;
                tuple_deltas[point][1] += y[index] as f32 * scalar;
            }
            index += 1;
        })?;
        let mut start = 0;
        for &end in ends {
            if end > start && end <= count {
                infer(original, &mut deltas.tuple, &deltas.referenced, start, end);
            }
            start = end;
        }
        for (total, delta) in deltas.total.iter_mut().zip(&deltas.tuple) {
            total[0] += delta[0];
            total[1] += delta[1];
        }
    }
    Ok(())
}

/// Infers the deltas of the unreferenced points of the contour from
/// `start` to the exclusive `end`, gap by gap between referenced points,
/// as HarfBuzz's `apply_deltas_to_points` does. O(n) for its n points.
fn infer(original: &[Point], deltas: &mut [Point], referenced: &[bool], start: usize, end: usize) {
    let length = end - start;
    let listed = referenced[start..end].iter().filter(|&&r| r).count();
    if listed == 0 || listed == length {
        return;
    }
    let next = |i: usize| if i + 1 == end { start } else { i + 1 };
    let mut unreferenced = length - listed;
    let mut j = start;
    loop {
        // The next gap: a referenced point followed by an unreferenced one.
        let mut i;
        loop {
            i = j;
            j = next(i);
            if referenced[i] && !referenced[j] {
                break;
            }
        }
        let prev = i;
        j = i;
        loop {
            i = j;
            j = next(i);
            if !referenced[i] && referenced[j] {
                break;
            }
        }
        let after = j;
        let mut i = prev;
        loop {
            i = next(i);
            if i == after {
                break;
            }
            for axis in 0..2 {
                deltas[i][axis] = infer_axis(original, deltas, i, prev, after, axis);
            }
            unreferenced -= 1;
            if unreferenced == 0 {
                return;
            }
        }
    }
}

/// The inferred delta on `axis` of point `target` between referenced
/// points `prev` and `next`: theirs where it lies at or outside the pair,
/// else interpolated by its original coordinate. O(1).
fn infer_axis(
    original: &[Point],
    deltas: &[Point],
    target: usize,
    prev: usize,
    next: usize,
    axis: usize,
) -> f32 {
    let value = original[target][axis];
    let (a, b) = (original[prev][axis], original[next][axis]);
    let (da, db) = (deltas[prev][axis], deltas[next][axis]);
    if a == b {
        return if da == db { da } else { 0.0 };
    }
    if value <= a.min(b) {
        return if a < b { da } else { db };
    }
    if value >= a.max(b) {
        return if a > b { da } else { db };
    }
    da + (value - a) / (b - a) * (db - da)
}

#[cfg(test)]
mod tests {
    use super::super::super::tables::Tag;
    use super::super::super::tables::tests::Bytes;
    use super::*;

    /// A tuple of a test table: its peak, its packed points or `None` for
    /// all, and its x and y deltas.
    pub type Spec = (i16, Option<Vec<u8>>, Vec<i8>, Vec<i8>);

    /// A `gvar` of one axis and one glyph of `tuples`. O(n).
    pub fn gvar_table(tuples: &[Spec]) -> Vec<u8> {
        let mut data = Bytes::default();
        // Headers.
        data.u16(tuples.len() as u16).u16(0);
        let header_size = 4 + tuples.len() * 6;
        data.0[2..4].copy_from_slice(&(header_size as u16).to_be_bytes());
        let mut serialized = Vec::new();
        for (peak, points, x, y) in tuples {
            let mut tuple = Vec::new();
            if let Some(points) = points {
                tuple.extend(points);
            }
            for deltas in [x, y] {
                tuple.push(deltas.len() as u8 - 1);
                tuple.extend(deltas.iter().map(|&d| d as u8));
            }
            let flags = 0x8000 | if points.is_some() { 0x2000 } else { 0 };
            data.u16(tuple.len() as u16).u16(flags).i16(*peak);
            serialized.extend(tuple);
        }
        data.bytes(&serialized);
        if data.len() % 2 == 1 {
            data.u8(0);
        }
        let glyph = data.0;
        let mut table = Bytes::default();
        table.u16(1).u16(0).u16(1).u16(0).u32(0).u16(1).u16(0);
        let array_at = 20 + 4;
        table
            .u32(array_at as u32)
            .u16(0)
            .u16((glyph.len() / 2) as u16);
        table.bytes(&glyph);
        table.0
    }

    #[test]
    fn infers_untouched_points_between_their_referenced_neighbors() {
        // A square contour of four points, and a fifth point off it; one
        // tuple moves points 0 and 2 only. Point 1 lies between them in x
        // and at their y; point 3 lies outside them in x.
        let original = [
            [0.0, 0.0],
            [50.0, 0.0],
            [100.0, 0.0],
            [150.0, 0.0],
            [7.0, 7.0],
        ];
        let table = gvar_table(&[(16384, Some(vec![2, 0x01, 0, 2]), vec![10, 30], vec![4, 4])]);
        let gvar = Gvar::new(&table, 1).unwrap();
        let mut deltas = Deltas::default();
        let mut work = Work::new(u64::MAX);
        super::gvar(&gvar, 0, &[16384], &original, &[4], &mut deltas, &mut work).unwrap();
        // One header of one axis, and a tuple of 5 points listing 2.
        assert_eq!(work.spent, 1 + 5 + 2);
        assert_eq!(deltas.total[0], [10.0, 4.0]);
        assert_eq!(deltas.total[1], [20.0, 4.0]);
        assert_eq!(deltas.total[2], [30.0, 4.0]);
        // Beyond the larger x, point 3 takes that point's delta.
        assert_eq!(deltas.total[3], [30.0, 4.0]);
        // Outside every contour, point 4 takes no inferred delta.
        assert_eq!(deltas.total[4], [0.0, 0.0]);
        // Halfway along the axis, the tuple's scalar halves every delta.
        super::gvar(&gvar, 0, &[8192], &original, &[4], &mut deltas, &mut work).unwrap();
        assert_eq!(deltas.total[1], [10.0, 2.0]);
        // At the default or the other side, nothing moves.
        super::gvar(&gvar, 0, &[-8192], &original, &[4], &mut deltas, &mut work).unwrap();
        assert!(deltas.total.iter().all(|d| *d == [0.0, 0.0]));
        // A header read and no tuple applied.
        assert_eq!(work.spent, 2 * 8 + 1);
    }

    #[test]
    fn shifts_a_contour_with_one_referenced_point_and_sums_tuples() {
        let original = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
        let table = gvar_table(&[
            (16384, Some(vec![1, 0x00, 1]), vec![5], vec![-5]),
            (16384, None, vec![1, 2, 3], vec![0, 0, 1]),
        ]);
        let gvar = Gvar::new(&table, 1).unwrap();
        let mut deltas = Deltas::default();
        let mut work = Work::new(u64::MAX);
        super::gvar(&gvar, 0, &[16384], &original, &[3], &mut deltas, &mut work).unwrap();
        assert_eq!(deltas.total, [[6.0, -5.0], [7.0, -5.0], [8.0, -4.0]]);
    }

    #[test]
    fn normalizes_settings_through_the_axes() {
        let axes = [
            Axis {
                tag: Tag::new(b"wght"),
                min: 100.0,
                default: 400.0,
                max: 900.0,
                hidden: false,
                name: 0,
            },
            Axis {
                tag: Tag::new(b"wdth"),
                min: 50.0,
                default: 100.0,
                max: 100.0,
                hidden: false,
                name: 0,
            },
        ];
        let settings = [
            (Tag::new(b"wdth"), 75.0),
            (Tag::new(b"wght"), 900.0),
            (Tag::new(b"wght"), 650.0),
        ];
        assert_eq!(normalize(&axes, None, &settings), [8192, -8192]);
        assert_eq!(normalize(&axes, None, &[]), [0, 0]);
    }

    #[test]
    fn rounds_coordinates_to_2_14_only_after_avar() {
        // 100 of 1.000 is 0,1, which a segment map of slope 4 up to 0,25
        // takes to 0,4, in 2.14 6.554; 0,1 rounded first gives 6.552.
        let axis = Axis {
            tag: Tag::new(b"wght"),
            min: 0.0,
            default: 0.0,
            max: 1000.0,
            hidden: false,
            name: 0,
        };
        let one = 16384;
        let mut avar = Bytes::default();
        avar.u16(1).u16(0).u16(0).u16(1).u16(4);
        for (from, to) in [(-one, -one), (0, 0), (one / 4, one), (one, one)] {
            avar.i16(from).i16(to);
        }
        let avar = Avar::new(&avar.0, 1).unwrap();
        let settings = [(Tag::new(b"wght"), 100.0)];
        assert_eq!(normalize(&[axis], Some(&avar), &settings), [6554]);
    }
}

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
//! HarfBuzz computes it. Phantom points take explicit deltas only, so a
//! glyph's metrics read theirs without the others' ([`move_phantoms`]).

use std::ops::Range;

use super::super::tables::Result;
use super::super::tables::gvar::{Gvar, STEP, Tuple};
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

/// How far a glyph's points move, summed over its tuples, and what summing
/// reuses.
#[derive(Debug, Default)]
pub struct Deltas {
    /// The x of each point's sum, then their y, each with room for a step
    /// of [`Tuple::add`] after them.
    total: Vec<f32>,
    /// A tuple's scaled deltas for the points it lists, laid out as `total`.
    packed: Vec<f32>,
    /// Those points, ascending, each with its delta.
    listed: Vec<Listed>,
}

/// A point a tuple lists, and its scaled delta.
#[derive(Clone, Copy, Debug)]
struct Listed {
    point: usize,
    delta: Point,
}

/// The [`Work`] of applying a tuple to phantom points alone, beside the
/// numbers, runs, and deltas it reads: about 400 instructions, where a unit
/// stands for 56.
const APPLIED: u64 = 8;

/// Moves the points `points` of `glyph`, phantom points last, whose contours
/// end at the ascending exclusive indices `ends`, by its `gvar` deltas at
/// `coords`, charging `work` as it goes: the shared point numbers and the
/// axes of every tuple header, then for every tuple applied as
/// [`Deltas::apply`] does. It fails where a tuple applied is malformed, or
/// once the count passes `work`'s limit; variations cut short before their
/// tuples move nothing. O(min(m + n + t × a + w, limit)) for m shared point
/// numbers, n points, t tuples of a axes, and the w that applying some takes.
pub fn gvar(
    gvar: &Gvar,
    glyph: u16,
    coords: &[i32],
    points: &mut [Point],
    ends: &[usize],
    deltas: &mut Deltas,
    work: &mut Work,
) -> Result<()> {
    let Some(mut tuples) = gvar.glyph(glyph, work)? else {
        return Ok(());
    };
    work.charge(tuples.len() as u64 * coords.len().max(1) as u64)?;
    deltas.clear(points.len());
    while let Some(tuple) = tuples.next(|region| region.scalar(coords), work)? {
        deltas.apply(&tuple, points, ends, work)?;
    }
    deltas.add_to(points);
    Ok(())
}

impl Deltas {
    /// Sets the sums of `count` points to 0. O(n) for n points.
    pub fn clear(&mut self, count: usize) {
        zeros(&mut self.total, count);
    }

    /// Adds each point's sum to `points`. O(n) for n points.
    pub fn add_to(&self, points: &mut [Point]) {
        let (x, y) = self.total.split_at(self.total.len() / 2);
        for (point, (x, y)) in points.iter_mut().zip(x.iter().zip(y)) {
            add(point, [*x, *y]);
        }
    }

    /// Adds to the sums how far `tuple` moves each of a glyph's points
    /// `original`, phantom points last, whose contours end at the ascending
    /// exclusive indices `ends`. It charges `work` for the points, which IUP
    /// may infer, and the listed deltas before their part is done, and for
    /// their runs, which it counts as it unpacks them. O(r + d) for r runs of
    /// d deltas where the tuple lists every point; else O(r + l log c + p)
    /// for l listed points and the p points of those of the c contours that
    /// hold one.
    #[inline(always)]
    pub fn apply(
        &mut self,
        tuple: &Tuple,
        original: &[Point],
        ends: &[usize],
        work: &mut Work,
    ) -> Result<()> {
        let count = original.len();
        let packed = tuple.points.listed(count);
        // The unit charged for each point number of its own stands for
        // its delta too.
        let own = if tuple.private { tuple.points.count } else { 0 };
        work.charge((count + packed - own) as u64)?;
        if tuple.points.all() {
            return tuple.add(count, axes(&mut self.total), work);
        }
        zeros(&mut self.packed, packed);
        tuple.add(packed, axes(&mut self.packed), work)?;
        self.infer(tuple, original, ends)
    }

    /// Adds to the sums the deltas of the points that `tuple` lists, which
    /// `packed` holds, and those they imply (OpenType, `gvar`, Inferred deltas
    /// for un-referenced point numbers): the points of a gap between two
    /// listed points of a contour, where the last comes before the first, take
    /// theirs from these. O(l log c + p) as for [`Deltas::apply`].
    #[inline(never)]
    fn infer(&mut self, tuple: &Tuple, original: &[Point], ends: &[usize]) -> Result<()> {
        let Deltas {
            total,
            packed,
            listed,
        } = self;
        listed.clear();
        let (x, y) = packed.split_at(packed.len() / 2);
        let mut deltas = x.iter().zip(y).map(|(&x, &y)| [x, y]);
        tuple.points.each(|point| {
            let Some(delta) = deltas.next().filter(|_| point < original.len()) else {
                return;
            };
            // A point listed again takes the sum of its deltas.
            match listed.last_mut() {
                Some(last) if last.point == point => add(&mut last.delta, delta),
                _ => listed.push(Listed { point, delta }),
            }
        })?;
        let mut total = axes(total);
        for listed in &*listed {
            total[0][listed.point] += listed.delta[0];
            total[1][listed.point] += listed.delta[1];
        }
        let (mut contour, mut rest) = (0, listed.iter().peekable());
        while let Some(first) = rest.next() {
            let before = |&end: &usize| end <= first.point;
            if ends.get(contour).is_some_and(before) {
                contour += 1 + ends[contour + 1..].partition_point(before);
            }
            // Past the last contour come the phantom points.
            let Some(&end) = ends.get(contour) else {
                break;
            };
            let start = contour.checked_sub(1).map_or(0, |before| ends[before]);
            let mut last = first;
            while let Some(next) = rest.next_if(|next| next.point < end) {
                infer(original, &mut total, last.point + 1..next.point, last, next);
                last = next;
            }
            infer(original, &mut total, last.point + 1..end, last, first);
            infer(original, &mut total, start..first.point, last, first);
        }
        Ok(())
    }
}

/// Fills `to` with zeros for the x and the y of `count` points and a step
/// more. O(count).
fn zeros(to: &mut Vec<f32>, count: usize) {
    to.clear();
    to.resize(2 * (count + STEP), 0.0);
}

/// The x and the y in `values`, which [`zeros`] filled.
fn axes(values: &mut [f32]) -> [&mut [f32]; 2] {
    let (x, y) = values.split_at_mut(values.len() / 2);
    [x, y]
}

/// Moves `phantoms`, the phantom points of `glyph`, by its `gvar` deltas at
/// `coords`, where they are the last four of its `count` points, as
/// [`gvar`] moves them, but without the other points' deltas or IUP. It
/// charges `work` for the shared point numbers and the axes of every tuple
/// header, then for every tuple applied `APPLIED` units, the point numbers of
/// its own, the phantom points it lists, and its runs of deltas, once read,
/// also where it proves malformed. It fails there, or once the count passes
/// `work`'s limit. O(m + t × a + l + k + r), stopped at the limit, for m
/// shared point numbers, t tuples of a axes, the l point numbers of the
/// tuples' own, the k times they list a phantom point, and r runs of
/// deltas.
pub fn move_phantoms(
    gvar: &Gvar,
    glyph: u16,
    coords: &[i32],
    count: usize,
    phantoms: &mut [Point; 4],
    work: &mut Work,
) -> Result<()> {
    let Some(mut tuples) = gvar.glyph(glyph, work)? else {
        return Ok(());
    };
    work.charge(tuples.len() as u64 * coords.len().max(1) as u64)?;
    let shared = tuples.shared.phantoms(count)?;
    let mut total = [[0.0; 2]; 4];
    while let Some(tuple) = tuples.next(|region| region.scalar(coords), work)? {
        let places = if tuple.private {
            tuple.points.phantoms(count)?
        } else {
            shared
        };
        work.charge(APPLIED + (places[4] - places[0]) as u64)?;
        let deltas = tuple.phantoms(tuple.points.listed(count), places, work)?;
        for (total, delta) in total.iter_mut().zip(deltas) {
            add(total, delta);
        }
    }
    for (point, delta) in phantoms.iter_mut().zip(total) {
        add(point, delta);
    }
    Ok(())
}

/// Adds `delta` to `point`. O(1).
fn add(point: &mut Point, delta: Point) {
    point[0] += delta[0];
    point[1] += delta[1];
}

/// Adds to `total` the deltas of the points of `gap`, which those of the
/// listed points `a` and `b` imply. O(n) for n points.
#[inline(always)]
fn infer(
    original: &[Point],
    total: &mut [&mut [f32]; 2],
    gap: Range<usize>,
    a: &Listed,
    b: &Listed,
) {
    if gap.is_empty() {
        return;
    }
    for (axis, total) in total.iter_mut().enumerate() {
        let [a, b] = [a, b].map(|at| (original[at.point][axis], at.delta[axis]));
        if a.1 == 0.0 && b.1 == 0.0 {
            continue;
        }
        let delta = inferred(a, b);
        for (total, point) in total[gap.clone()].iter_mut().zip(&original[gap.clone()]) {
            *total += delta(point[axis]);
        }
    }
}

/// The delta, on one axis, of a point at a coordinate between two listed
/// points, each given by its coordinate and its delta: that of the nearer one
/// outside their coordinates, and linear between them. Two at one coordinate
/// give their delta if they share it, else 0. O(1).
fn inferred(a: (f32, f32), b: (f32, f32)) -> impl Fn(f32) -> f32 {
    let (mut low, mut high) = if a.0 < b.0 { (a, b) } else { (b, a) };
    if low.0 == high.0 && low.1 != high.1 {
        (low.1, high.1) = (0.0, 0.0);
    }
    let slope = (high.1 - low.1) / (high.0 - low.0);
    move |at| {
        if at <= low.0 {
            low.1
        } else if at >= high.0 {
            high.1
        } else {
            low.1 + (at - low.0) * slope
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tables::tests::Bytes;
    use super::super::super::tables::{Error, TRUNCATED, Tag};
    use super::*;

    /// A tuple of a test table: its peak, its packed points or `None` for
    /// all, and its x and y deltas.
    pub type Spec = (i16, Option<Vec<u8>>, Vec<i8>, Vec<i8>);

    /// Each point's sum in `deltas`.
    fn sums(deltas: &Deltas) -> Vec<Point> {
        let mut points = vec![[0.0; 2]; deltas.total.len() / 2 - STEP];
        deltas.add_to(&mut points);
        points
    }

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
        table_of(&data.0)
    }

    /// A `gvar` of one axis and one glyph, whose data is `glyph`, of an
    /// even length.
    fn table_of(glyph: &[u8]) -> Vec<u8> {
        let mut table = Bytes::default();
        table.u16(1).u16(0).u16(1).u16(0).u32(0).u16(1).u16(0);
        let array_at = 20 + 4;
        table
            .u32(array_at as u32)
            .u16(0)
            .u16((glyph.len() / 2) as u16);
        table.bytes(glyph);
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
        super::gvar(
            &gvar,
            0,
            &[16384],
            &mut original.clone(),
            &[4],
            &mut deltas,
            &mut work,
        )
        .unwrap();
        // One header of one axis, and a tuple of 5 points listing 2, with a
        // run of deltas on each axis.
        assert_eq!(work.spent, 1 + 5 + 2 + 2);
        assert_eq!(sums(&deltas)[0], [10.0, 4.0]);
        assert_eq!(sums(&deltas)[1], [20.0, 4.0]);
        assert_eq!(sums(&deltas)[2], [30.0, 4.0]);
        // Beyond the larger x, point 3 takes that point's delta.
        assert_eq!(sums(&deltas)[3], [30.0, 4.0]);
        // Outside every contour, point 4 takes no inferred delta.
        assert_eq!(sums(&deltas)[4], [0.0, 0.0]);
        // Halfway along the axis, the tuple's scalar halves every delta.
        super::gvar(
            &gvar,
            0,
            &[8192],
            &mut original.clone(),
            &[4],
            &mut deltas,
            &mut work,
        )
        .unwrap();
        assert_eq!(sums(&deltas)[1], [10.0, 2.0]);
        // At the default or the other side, nothing moves.
        super::gvar(
            &gvar,
            0,
            &[-8192],
            &mut original.clone(),
            &[4],
            &mut deltas,
            &mut work,
        )
        .unwrap();
        assert!(sums(&deltas).iter().all(|d| *d == [0.0, 0.0]));
        // A header read and no tuple applied.
        assert_eq!(work.spent, 2 * 10 + 1);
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
        super::gvar(
            &gvar,
            0,
            &[16384],
            &mut original.clone(),
            &[3],
            &mut deltas,
            &mut work,
        )
        .unwrap();
        assert_eq!(sums(&deltas), [[6.0, -5.0], [7.0, -5.0], [8.0, -4.0]]);
    }

    #[test]
    fn infers_the_points_before_the_first_and_after_the_last_listed_one() {
        // A contour whose points a tuple leaves out, then one it lists the
        // second point of, twice, and the fourth; it lists a point past the
        // glyph's too.
        let x = [0.0, 10.0, 0.0, 10.0, 20.0, 30.0, 40.0];
        let original = x.map(|x| [x, 0.0]);
        let listed = Some(vec![4, 0x03, 3, 0, 2, 9]);
        let table = gvar_table(&[(16384, listed, vec![4, 6, 20, 99], vec![1, 1, 5, 99])]);
        let gvar = Gvar::new(&table, 1).unwrap();
        let (mut deltas, mut work) = (Deltas::default(), Work::new(u64::MAX));
        let ends = [2, 7];
        super::gvar(
            &gvar,
            0,
            &[16384],
            &mut original.clone(),
            &ends,
            &mut deltas,
            &mut work,
        )
        .unwrap();
        // The listed points share their y but not their y deltas, so the
        // points between them take none.
        let y = [0.0, 0.0, 0.0, 2.0, 0.0, 5.0, 0.0];
        let x = [0.0, 0.0, 10.0, 10.0, 15.0, 20.0, 20.0];
        assert_eq!(sums(&deltas), [0, 1, 2, 3, 4, 5, 6].map(|i| [x[i], y[i]]));
    }

    #[test]
    fn infers_in_proportion_to_the_distance_from_either_listed_point() {
        // Point 1 lies three quarters of the way to point 0, in the gap after
        // it, and point 3 a quarter, in the gap before it.
        let original = [40.0, 30.0, 0.0, 10.0].map(|x| [x, 0.0]);
        let table = gvar_table(&[(16384, Some(vec![2, 0x01, 0, 2]), vec![8, 0], vec![0, 0])]);
        let gvar = Gvar::new(&table, 1).unwrap();
        let (mut deltas, mut work) = (Deltas::default(), Work::new(u64::MAX));
        super::gvar(
            &gvar,
            0,
            &[16384],
            &mut original.clone(),
            &[4],
            &mut deltas,
            &mut work,
        )
        .unwrap();
        assert_eq!(sums(&deltas), [8.0, 6.0, 0.0, 2.0].map(|x| [x, 0.0]));
    }

    #[test]
    fn takes_the_scalars_of_shared_tuples_from_the_instance() {
        // Each tuple moves the first of four points on x.
        let mut glyph = Bytes::default();
        glyph.u16(4).u16(24);
        glyph.u16(6).u16(0).u16(6).u16(1);
        // The region from 0,125 to 1 around the first shared tuple's peak,
        // and a shared tuple that is not there.
        glyph.u16(6).u16(0x4000).i16(0x0800).i16(0x4000);
        glyph.u16(6).u16(2);
        for x in [4, 8, 3, 100] {
            glyph.bytes(&[0x03, x, 0, 0, 0, 0x83]);
        }
        let mut table = Bytes::default();
        table.u16(1).u16(0).u16(1).u16(2).u32(24).u16(1).u16(0);
        table.u32(28).u16(0).u16((glyph.len() / 2) as u16);
        table.i16(0x2000).i16(0x4000).bytes(&glyph.0);
        let (table, coords) = (Gvar::new(&table.0, 1).unwrap(), [0x1000]);
        assert_eq!(table.scalars(&coords), [0.5, 0.25]);
        for (scalars, moved) in [
            (&[][..], 2.0 + 2.0 + 1.0),
            (&[0.5, 0.25], 2.0 + 2.0 + 1.0),
            (&[0.0, 1.0], 8.0 + 1.0),
        ] {
            let (mut points, mut work) = ([[0.0; 2]; 4], Work::new(u64::MAX));
            let (table, mut deltas) = (table.at(scalars), Deltas::default());
            gvar(&table, 0, &coords, &mut points, &[], &mut deltas, &mut work).unwrap();
            assert_eq!(points, [[moved, 0.0], [0.0; 2], [0.0; 2], [0.0; 2]]);
        }
    }

    #[test]
    fn rejects_a_tuple_whose_deltas_pass_its_end() {
        let table = gvar_table(&[
            (16384, None, vec![1, 2], vec![3]),
            (16384, None, vec![1, 2], vec![3, 4]),
        ]);
        let gvar = Gvar::new(&table, 1).unwrap();
        let (mut deltas, mut work) = (Deltas::default(), Work::new(u64::MAX));
        let original = [[0.0, 0.0]; 2];
        let varied = super::gvar(
            &gvar,
            0,
            &[16384],
            &mut original.clone(),
            &[2],
            &mut deltas,
            &mut work,
        );
        assert_eq!(varied, Err(TRUNCATED));
    }

    #[test]
    fn moves_phantom_points_alone_as_with_their_glyph() {
        // Points 0 to 2, then phantom points 3 to 6: every point listed;
        // some, among them the second phantom point twice, the last, and
        // one past the glyph's; none of the phantom points; and at another
        // peak.
        let (one, half) = (16384, 8192);
        let table = gvar_table(&[
            (
                one,
                None,
                vec![1, 2, 3, 4, 5, 6, 7],
                vec![0, 0, 0, 7, 6, 5, 4],
            ),
            (
                one,
                Some(vec![6, 0x05, 0, 1, 3, 0, 2, 1]),
                vec![9, 8, 30, 40, 50, 60],
                vec![-9, -8, -30, -40, -50, -60],
            ),
            (one, Some(vec![2, 0x01, 0, 2]), vec![70, 80], vec![70, 80]),
            (half, Some(vec![1, 0x00, 3]), vec![-11], vec![13]),
        ]);
        let gvar = Gvar::new(&table, 1).unwrap();
        let original: Vec<Point> = (0..7).map(|i| [i as f32, 0.0]).collect();
        let mut deltas = Deltas::default();
        for coord in [one, 12_000, half, 1, 0, -one] {
            let coords = [i32::from(coord)];
            let mut work = Work::new(u64::MAX);
            super::gvar(
                &gvar,
                0,
                &coords,
                &mut original.clone(),
                &[3],
                &mut deltas,
                &mut work,
            )
            .unwrap();
            let mut phantoms = [[0.0; 2]; 4];
            move_phantoms(&gvar, 0, &coords, 7, &mut phantoms, &mut work).unwrap();
            assert_eq!(phantoms, sums(&deltas)[3..], "at {coord}");
        }
        let mut phantoms = [[0.0; 2]; 4];
        let mut work = Work::new(u64::MAX);
        move_phantoms(&gvar, 0, &[one.into()], 7, &mut phantoms, &mut work).unwrap();
        assert_eq!(
            phantoms,
            [[4.0, 7.0], [75.0, -64.0], [6.0, 5.0], [57.0, -46.0]]
        );
        // Four headers of one axis, and of the three tuples applied, the 6
        // and 2 point numbers, the 4 and 3 phantom points listed, and a run
        // of deltas on each axis.
        assert_eq!(work.spent, 4 + 6 + 2 + 4 + 3 + 3 * (APPLIED + 2));
        let mut work = Work::new(work.spent - 1);
        assert!(move_phantoms(&gvar, 0, &[one.into()], 7, &mut phantoms, &mut work).is_err());
    }

    #[test]
    fn moves_phantom_points_by_tuples_of_shared_and_own_points() {
        // Points 1, 4, and 6 shared by the first and the last tuple, the
        // last two the second and fourth phantom points; the second tuple
        // lists point 3 of its own, the first phantom point.
        let mut data = Bytes::default();
        data.u16(0x8003).u16(22);
        for (size, flags) in [(8, 0x8000), (7, 0xa000), (8, 0x8000)] {
            data.u16(size).u16(flags).i16(16384);
        }
        data.bytes(&[3, 0x02, 1, 3, 2]);
        data.bytes(&[0x02, 9, 10, 20, 0x02, 9, 1, 2]);
        data.bytes(&[1, 0x00, 3, 0x00, 5, 0x00, 6]);
        data.bytes(&[0x02, 9, 30, 40, 0x02, 9, 3, 4]);
        let table = table_of(&data.0);
        let gvar = Gvar::new(&table, 1).unwrap();
        let mut phantoms = [[0.0; 2]; 4];
        let mut work = Work::new(u64::MAX);
        move_phantoms(&gvar, 0, &[16384], 7, &mut phantoms, &mut work).unwrap();
        assert_eq!(phantoms, [[5.0, 6.0], [40.0, 4.0], [0.0, 0.0], [60.0, 6.0]]);
        // The shared point numbers once, three headers of one axis, the own
        // point number, the phantom points listed, and a run of deltas on
        // each axis of each tuple.
        assert_eq!(work.spent, 3 + 3 + 1 + (2 + 1 + 2) + 3 * (APPLIED + 2));
        let mut deltas = Deltas::default();
        let original = [[0.0; 2]; 7];
        let mut whole = Work::new(u64::MAX);
        super::gvar(
            &gvar,
            0,
            &[16384],
            &mut original.clone(),
            &[3],
            &mut deltas,
            &mut whole,
        )
        .unwrap();
        assert_eq!(sums(&deltas)[3..], phantoms);
    }

    #[test]
    fn variations_cut_before_their_tuples_move_nothing() {
        // A tuple count alone; data that starts past its end; and 100
        // shared point numbers in 7 bytes, each byte a unit of work.
        let cut: [(&[u8], u64); 3] = [
            (&[0, 1], 0),
            (&[0, 1, 0, 12, 0, 0, 0x80, 0, 0x40, 0], 0),
            (
                &[
                    0x80, 1, 0, 10, 0, 0, 0x80, 0, 0x40, 0, 100, 0, 1, 0, 1, 0, 1, 0,
                ],
                7,
            ),
        ];
        let original = [[0.0; 2]; 7];
        for (glyph, units) in cut {
            let table = table_of(glyph);
            let gvar = Gvar::new(&table, 1).unwrap();
            let read = |limit| {
                let (mut deltas, mut work) = (Deltas::default(), Work::new(limit));
                let coords = [16384];
                let mut moved = original.to_vec();
                super::gvar(&gvar, 0, &coords, &mut moved, &[3], &mut deltas, &mut work)?;
                let whole = (moved, work.spent);
                let (mut phantoms, mut work) = ([[0.0; 2]; 4], Work::new(limit));
                move_phantoms(&gvar, 0, &coords, 7, &mut phantoms, &mut work)?;
                Ok((whole, (phantoms, work.spent)))
            };
            let still = ((original.to_vec(), units), ([[0.0; 2]; 4], units));
            assert_eq!(read(units), Ok(still));
            // Below its work a read fails all the same.
            if let Some(limit) = units.checked_sub(1) {
                assert_eq!(read(limit), Err(Error::Limit("outline work")));
            }
        }
    }

    #[test]
    fn charges_a_failed_read_of_phantom_points_for_what_it_read() {
        // The data of tuples of 7 points, `sizes` bytes each.
        let read = |flags: u16, sizes: &[u16], tuple_flags: u16, serialized: &[u8]| {
            let mut data = Bytes::default();
            data.u16(flags | sizes.len() as u16);
            data.u16(4 + 6 * sizes.len() as u16);
            for &size in sizes {
                data.u16(size).u16(0x8000 | tuple_flags).i16(16384);
            }
            data.bytes(serialized);
            let table = table_of(&data.0);
            let gvar = Gvar::new(&table, 1).unwrap();
            let mut work = Work::new(u64::MAX);
            let mut phantoms = [[0.0; 2]; 4];
            let moved = move_phantoms(&gvar, 0, &[16384], 7, &mut phantoms, &mut work);
            assert_eq!(phantoms, [[0.0; 2]; 4]);
            (moved, work.spent)
        };
        // 100 point numbers in 7 bytes, a unit a byte: shared, then a
        // tuple's own, after a unit for its header.
        let numbers = [100, 0, 1, 0, 1, 0, 1, 0];
        assert_eq!(read(0x8000, &[0], 0, &numbers), (Ok(()), 7));
        assert_eq!(read(0, &[8], 0x2000, &numbers), (Err(TRUNCATED), 1 + 7));
        // Seven zeros for x, and two of the seven deltas for y.
        let cut = [0x86, 0x01, 1, 2];
        assert_eq!(
            read(0, &[4], 0, &cut),
            (Err(TRUNCATED), 1 + APPLIED + 4 + 2)
        );
        // The same whose y deltas go on in the next tuple's data.
        let on = [0x86, 0x01, 1, 0x86, 0x86, 0x86];
        assert_eq!(
            read(0, &[3, 3], 0, &on),
            (Err(TRUNCATED), 2 + APPLIED + 4 + 3)
        );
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

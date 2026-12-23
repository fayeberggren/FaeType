//! `gvar`: each glyph's tuple variations, their scalars at an instance's
//! coordinates, and their packed point numbers and deltas. Applying the
//! deltas, with IUP for the points a tuple leaves out, is
//! `outline::variation`'s.

use std::ops::Range;

use super::super::outline::Work;
use super::var::axis_scalar;
use super::{Error, Reader, Result, TRUNCATED, from, padded, slice, u16_at, u32_at};

const SHARED_POINT_NUMBERS: u16 = 0x8000;
const COUNT_MASK: u16 = 0x0fff;
const EMBEDDED_PEAK_TUPLE: u16 = 0x8000;
const INTERMEDIATE_REGION: u16 = 0x4000;
const PRIVATE_POINT_NUMBERS: u16 = 0x2000;
const TUPLE_INDEX_MASK: u16 = 0x0fff;

/// Where a glyph's tuple variations are read: at normalized coordinates, one
/// for each axis, or wherever else each has a scalar.
pub trait Location {
    /// The axes it has a place on. O(1).
    fn axes(&self) -> usize;

    /// The scalar of a tuple whose region has these starts, peaks, and ends,
    /// one of each for each axis. O(a) for a axes.
    fn scalar(&self, region: impl Iterator<Item = [i32; 3]>) -> f32;
}

impl<C: AsRef<[i32]> + ?Sized> Location for C {
    fn axes(&self) -> usize {
        self.as_ref().len()
    }

    #[inline(always)]
    fn scalar(&self, region: impl Iterator<Item = [i32; 3]>) -> f32 {
        let mut scalar = 1.0;
        for ([start, peak, end], &coord) in region.zip(self.as_ref()) {
            scalar *= axis_scalar(start, peak, end, coord);
            if scalar == 0.0 {
                break;
            }
        }
        scalar
    }
}

/// The table's header.
#[derive(Clone, Copy, Debug)]
pub struct Gvar<'a> {
    data: &'a [u8],
    axes: usize,
    shared: &'a [u8],
    glyphs: u16,
    long: bool,
    array_at: usize,
}

impl<'a> Gvar<'a> {
    /// The table over `axes` axes; one whose shared tuples or offsets do
    /// not fit it is rejected. O(1).
    pub fn new(data: &'a [u8], axes: usize) -> Result<Gvar<'a>> {
        let mut reader = Reader::new(data);
        reader.skip(4)?;
        if usize::from(reader.u16()?) != axes {
            return Err(Error::Malformed("gvar axis count"));
        }
        let shared_count = usize::from(reader.u16()?);
        let shared_at = reader.u32()? as usize;
        let glyphs = reader.u16()?;
        let long = reader.u16()? & 1 != 0;
        let array_at = reader.u32()? as usize;
        let offsets = (usize::from(glyphs) + 1) * if long { 4 } else { 2 };
        reader.skip(offsets)?;
        Ok(Gvar {
            data,
            axes,
            shared: slice(data, shared_at, 2 * axes * shared_count)?,
            glyphs,
            long,
            array_at,
        })
    }

    /// The tuple variations of `glyph`, charging `work` for its shared
    /// point numbers. `None` when it has none, or when they are cut short
    /// before their tuples, so that it fails only past `work`'s limit.
    /// O(1), and O(n) for its n shared point numbers.
    pub fn glyph(&self, glyph: u16, work: &mut Work) -> Result<Option<Tuples<'a>>> {
        let tuples = self.read(glyph, work);
        work.charge(0)?;
        Ok(tuples.unwrap_or(None))
    }

    /// [`Gvar::glyph`], which fails where the variations are cut short too.
    /// O(as for it).
    fn read(&self, glyph: u16, work: &mut Work) -> Result<Option<Tuples<'a>>> {
        if glyph >= self.glyphs {
            return Ok(None);
        }
        let index = usize::from(glyph);
        let (start, end) = if self.long {
            (
                u32_at(self.data, 20 + 4 * index)? as usize,
                u32_at(self.data, 24 + 4 * index)? as usize,
            )
        } else {
            (
                2 * usize::from(u16_at(self.data, 20 + 2 * index)?),
                2 * usize::from(u16_at(self.data, 22 + 2 * index)?),
            )
        };
        if end <= start {
            return Ok(None);
        }
        let data = slice(self.data, self.array_at + start, end - start)?;
        let mut reader = Reader::new(data);
        let header = reader.u16()?;
        let serialized_at = usize::from(reader.u16()?);
        let serialized = from(data, serialized_at)?;
        let (shared, next) = if header & SHARED_POINT_NUMBERS != 0 {
            Points::read(serialized, 0, work)?
        } else {
            (Points::ALL, 0)
        };
        Ok(Some(Tuples {
            headers: reader,
            data: from(self.data, self.array_at + start + serialized_at)?,
            end: serialized.len(),
            next,
            remaining: header & COUNT_MASK,
            shared,
            axes: self.axes,
            peaks: self.shared,
        }))
    }
}

/// A glyph's tuple variations, read in turn.
#[derive(Clone, Debug)]
pub struct Tuples<'a> {
    headers: Reader<'a>,
    /// The serialized data, the shared point numbers, if any, then each
    /// tuple's data, up to `end`, and all the table holds after it.
    data: &'a [u8],
    end: usize,
    /// Where the next tuple's data starts.
    next: usize,
    remaining: u16,
    /// The points of each tuple without its own.
    pub shared: Points<'a>,
    axes: usize,
    peaks: &'a [u8],
}

/// Where a list of points holds a glyph's four phantom points: the i-th at
/// `[i]..[i + 1]`, an empty range when the list leaves it out.
pub type Places = [usize; 5];

/// Which points a tuple's deltas are for.
#[derive(Clone, Copy, Debug)]
pub struct Points<'a> {
    /// The packed numbers after their count, `None` for every point.
    data: Option<&'a [u8]>,
    pub count: usize,
}

impl<'a> Points<'a> {
    /// Every point.
    const ALL: Points<'static> = Points {
        data: None,
        count: 0,
    };

    /// The packed point numbers at `at` of `data`, and where they end. It
    /// first charges `work` for each, or where `data` is too short for them
    /// all, for each byte left. O(r) for their r runs.
    fn read(data: &'a [u8], at: usize, work: &mut Work) -> Result<(Points<'a>, usize)> {
        let mut reader = Reader::at(data, at)?;
        let first = reader.u8()?;
        let count = if first & 0x80 != 0 {
            usize::from(first & 0x7f) << 8 | usize::from(reader.u8()?)
        } else {
            usize::from(first)
        };
        if count == 0 {
            return Ok((Points::ALL, reader.offset()));
        }
        let start = reader.offset();
        work.charge(count.min(data.len() - start) as u64)?;
        let mut read = 0;
        while read < count {
            let control = reader.u8()?;
            let run = usize::from(control & 0x7f) + 1;
            reader.skip(run * if control & 0x80 != 0 { 2 } else { 1 })?;
            read += run;
        }
        let points = Points {
            data: Some(&data[start..reader.offset()]),
            count,
        };
        Ok((points, reader.offset()))
    }

    /// Whether every point is listed.
    pub fn all(&self) -> bool {
        self.data.is_none()
    }

    /// How many of a glyph's `count` points are listed.
    pub fn listed(&self, count: usize) -> usize {
        if self.all() { count } else { self.count }
    }

    /// The places in the list of the last four of a glyph's `count` points,
    /// its phantom points. O(1) for every point, else O(n).
    pub fn phantoms(&self, count: usize) -> Result<Places> {
        let first = count - 4;
        if self.all() {
            return Ok(std::array::from_fn(|point| first + point));
        }
        // The numbers ascend, their steps having no sign.
        let mut places = [self.count; 5];
        let (mut place, mut found) = (0, 0);
        self.each(|point| {
            while found < places.len() && point >= first + found {
                places[found] = place;
                found += 1;
            }
            place += 1;
        })?;
        Ok(places)
    }

    /// Calls `each` with every point number in turn, each the sum of the
    /// steps so far. O(n).
    pub fn each(&self, mut each: impl FnMut(usize)) -> Result<()> {
        let Some(data) = self.data else {
            return Ok(());
        };
        let mut reader = Reader::new(data);
        let (mut read, mut point) = (0, 0usize);
        while read < self.count {
            let control = reader.u8()?;
            let run = usize::from(control & 0x7f) + 1;
            for _ in 0..run.min(self.count - read) {
                let step = if control & 0x80 != 0 {
                    usize::from(reader.u16()?)
                } else {
                    usize::from(reader.u8()?)
                };
                point += step;
                each(point);
            }
            read += run;
        }
        Ok(())
    }
}

/// One tuple variation: its scalar at the instance, its points, and its
/// packed x and y deltas.
#[derive(Clone, Debug)]
pub struct Tuple<'a> {
    pub scalar: f32,
    pub points: Points<'a>,
    /// Whether `points` are the tuple's own, not [`Tuples::shared`].
    pub private: bool,
    /// The glyph's serialized data and all the table holds after it, and
    /// where in it the packed deltas lie: x deltas, then y deltas.
    data: &'a [u8],
    deltas: Range<usize>,
}

impl Tuple<'_> {
    /// Unpacks `count` x deltas, then `count` y deltas, into the start of
    /// `x` and `y`, which it grows to have room for them, charging `work`
    /// for each run. O(count).
    pub fn deltas(
        &self,
        count: usize,
        x: &mut Vec<f32>,
        y: &mut Vec<f32>,
        work: &mut Work,
    ) -> Result<()> {
        for out in [&mut *x, &mut *y] {
            if out.len() < count + STEP {
                out.resize(count + STEP, 0.0);
            }
        }
        let mut axes = [x, y];
        let mut runs = 0;
        let read = self.unpack(count, 0..count, &mut runs, |axis, place, _, step| {
            *axes[axis][place..]
                .first_chunk_mut()
                .expect("a step past the deltas") = step;
        });
        work.charge(runs).and(read)
    }

    /// The scaled deltas of the phantom points at `places` among `listed`
    /// points, 0 for one the tuple leaves out. It passes over the others' a
    /// run at a time, and charges `work` for each run. O(r + k) for r runs
    /// of deltas and k deltas at `places`.
    pub fn phantoms(
        &self,
        listed: usize,
        places: Places,
        work: &mut Work,
    ) -> Result<[[f32; 2]; 4]> {
        let mut deltas = [[0.0; 2]; 4];
        let mut runs = 0;
        let kept = places[0]..places[4];
        let read = self.unpack(listed, kept, &mut runs, |axis, place, count, step| {
            for (place, delta) in (place..).zip(&step[..count]) {
                let point = places[1..4].partition_point(|&start| start <= place);
                deltas[point][axis] += delta * self.scalar;
            }
        });
        work.charge(runs).and(read).map(|()| deltas)
    }

    /// Reads `count` deltas for x, then as many for y, in runs of zeros,
    /// bytes, words, or longs, counting in `runs` each it reads. It calls
    /// `each` with the deltas at places `kept`, up to [`STEP`] at a time:
    /// their axis, the first one's place, their number, and their values,
    /// after which the rest of the step means nothing. The others it passes
    /// over a run at a time. O(r + k) for r runs and k deltas kept.
    fn unpack(
        &self,
        count: usize,
        kept: Range<usize>,
        runs: &mut u64,
        mut each: impl FnMut(usize, usize, usize, [f32; STEP]),
    ) -> Result<()> {
        let mut packed = &self.data[self.deltas.start..];
        for axis in 0..2 {
            let mut each = |place, count, step| each(axis, place, count, step);
            let mut at = 0;
            while at < count {
                let (&control, run) = packed.split_first().ok_or(TRUNCATED)?;
                *runs += 1;
                let end = (at + usize::from(control & 0x3f) + 1).min(count);
                let places = kept.start.max(at)..kept.end.min(end);
                let size = match control >> 6 {
                    0 => widen::<1>(run, at, places, &mut each),
                    1 => widen::<2>(run, at, places, &mut each),
                    2 => widen::<0>(run, at, places, &mut each),
                    _ => widen::<4>(run, at, places, &mut each),
                };
                packed = run.get(size * (end - at)..).ok_or(TRUNCATED)?;
                at = end;
            }
        }
        if packed.len() < self.data.len() - self.deltas.end {
            return Err(TRUNCATED);
        }
        Ok(())
    }
}

/// How many deltas are decoded at a step.
const STEP: usize = 8;

/// Calls `each` for the big-endian signed integers at `places` in `run`,
/// whose first is at `first`, as [`Tuple::unpack`] does, with zeros where
/// `run` ends sooner, and returns the `N` bytes each takes. O(k) for k
/// places.
fn widen<const N: usize>(
    run: &[u8],
    first: usize,
    places: Range<usize>,
    each: &mut impl FnMut(usize, usize, [f32; STEP]),
) -> usize {
    let mut place = places.start;
    while place < places.end {
        let at = N * (place - first);
        let last: [u8; 4 * STEP];
        let bytes = match run.get(at..at + N * STEP) {
            Some(bytes) => bytes,
            None => {
                last = padded(run, at);
                &last[..N * STEP]
            }
        };
        let step = std::array::from_fn(|i| {
            let mut long = [0; 4];
            long[..N].copy_from_slice(&bytes[N * i..N * i + N]);
            (i64::from(i32::from_be_bytes(long)) >> (32 - 8 * N)) as f32
        });
        each(place, STEP.min(places.end - place), step);
        place += STEP;
    }
    N
}

/// The 2.14 value at the start of a tuple record's bytes.
fn coordinate(bytes: &[u8]) -> i32 {
    i32::from(i16::from_be_bytes([bytes[0], bytes[1]]))
}

impl<'a> Tuples<'a> {
    /// The tuple headers not yet read.
    pub fn len(&self) -> usize {
        usize::from(self.remaining)
    }

    pub fn is_empty(&self) -> bool {
        self.remaining == 0
    }

    /// The next tuple and its scalar at `location`, passing over tuples
    /// whose scalar is 0; `None` after the last, or, as in HarfBuzz, where
    /// the headers run past the glyph's data.
    /// It charges `work` for the point numbers of the tuple's own. O(a) for
    /// a axes per tuple header read, and O(r) for the r point runs of the
    /// tuple returned.
    pub fn next<L: Location + ?Sized>(
        &mut self,
        location: &L,
        work: &mut Work,
    ) -> Result<Option<Tuple<'a>>> {
        while self.remaining > 0 {
            self.remaining -= 1;
            let Ok((size, index, scalar)) = self.header(location) else {
                break;
            };
            let at = self.next;
            self.next = at + size;
            if scalar == 0.0 {
                continue;
            }
            if self.next > self.end {
                return Err(TRUNCATED);
            }
            let private = index & PRIVATE_POINT_NUMBERS != 0;
            let (points, deltas_at) = if private {
                Points::read(&self.data[..self.next], at, work)?
            } else {
                (self.shared, at)
            };
            return Ok(Some(Tuple {
                scalar,
                points,
                private,
                data: self.data,
                deltas: deltas_at..self.next,
            }));
        }
        Ok(None)
    }

    /// Reads the next tuple's header: its data's size, its index with its
    /// flags, and its scalar at `location`, 0 where the index names a shared
    /// tuple that is not there. O(a) for a axes.
    fn header<L: Location + ?Sized>(&mut self, location: &L) -> Result<(usize, u16, f32)> {
        let width = 2 * self.axes;
        let header = self.headers.u32()?;
        let (size, index) = ((header >> 16) as usize, header as u16);
        let peak = if index & EMBEDDED_PEAK_TUPLE != 0 {
            Some(self.headers.bytes(width)?)
        } else {
            let shared = usize::from(index & TUPLE_INDEX_MASK);
            slice(self.peaks, width * shared, width).ok()
        };
        let intermediate = if index & INTERMEDIATE_REGION != 0 {
            Some(self.headers.bytes(2 * width)?.split_at(width))
        } else {
            None
        };
        let Some(peak) = peak else {
            return Ok((size, index, 0.0));
        };
        let region = peak.chunks_exact(2).enumerate().map(|(axis, peak)| {
            let peak = coordinate(peak);
            match intermediate {
                Some((starts, ends)) => [
                    coordinate(&starts[2 * axis..]),
                    peak,
                    coordinate(&ends[2 * axis..]),
                ],
                None => [peak.min(0), peak, peak.max(0)],
            }
        });
        Ok((size, index, location.scalar(region)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A delta's axis, place, and value.
    type Unpacked = (usize, usize, f32);

    /// The deltas at places `kept` of the `count` that `packed` holds for
    /// each axis, and the number of runs.
    fn unpacked(packed: &[u8], count: usize, kept: Range<usize>) -> Result<(Vec<Unpacked>, u64)> {
        let tuple = Tuple {
            scalar: 1.0,
            points: Points::ALL,
            private: false,
            data: packed,
            deltas: 0..packed.len(),
        };
        let (mut out, mut runs) = (Vec::new(), 0);
        tuple.unpack(count, kept, &mut runs, |axis, place, count, step| {
            out.extend(
                (place..)
                    .zip(&step[..count])
                    .map(|(place, &d)| (axis, place, d)),
            );
        })?;
        Ok((out, runs))
    }

    /// The deltas `values` of axis `axis`, the first at place `from`.
    fn listed(axis: usize, from: usize, values: &[f32]) -> impl Iterator<Item = Unpacked> {
        (from..)
            .zip(values)
            .map(move |(place, &value)| (axis, place, value))
    }

    #[test]
    fn unpacks_runs_of_zeros_bytes_words_and_longs() {
        let packed = [
            0x01, 0x05, 0xfb, // two bytes: 5, −5
            0x82, // three zeros
            0x40, 0x01, 0x00, // one word: 256
            0xc0, 0x00, 0x01, 0x00, 0x00, // one long: 65.536
        ];
        let deltas = [5.0, -5.0, 0.0, 0.0, 0.0, 256.0, 65536.0];
        let both = packed.repeat(2);
        for from in 0..=7 {
            for to in from..=7 {
                let kept = &deltas[from..to];
                let expected = listed(0, from, kept).chain(listed(1, from, kept)).collect();
                assert_eq!(unpacked(&both, 7, from..to), Ok((expected, 8)));
            }
        }
        for cut in 0..both.len() {
            for kept in [0..7, 0..1] {
                assert_eq!(
                    unpacked(&both[..cut], 7, kept),
                    Err(TRUNCATED),
                    "{cut} bytes"
                );
            }
        }
        // A run longer than the deltas asked for ends with them.
        let expected = vec![(0, 0, 5.0), (1, 0, 6.0)];
        assert_eq!(unpacked(&[0x01, 5, 0x01, 6], 1, 0..1), Ok((expected, 2)));
    }

    #[test]
    fn unpacks_runs_of_every_length() {
        for length in 1..=64 {
            for (kind, size) in [(0x00, 1), (0x40, 2), (0x80, 0), (0xc0, 4)] {
                // Values that need all of a run's bytes, of either sign.
                let value = |i: i32| match size {
                    0 => 0,
                    1 => 100 - 3 * i,
                    2 => 500 * i - 16_000,
                    _ => 1 << 24 | i << 8 | (i % 2) << 31,
                };
                let mut packed = vec![kind | (length - 1) as u8];
                for i in 0..length {
                    packed.extend(&value(i).to_be_bytes()[4 - size..]);
                }
                // A run of one byte ends each axis, the last the data too.
                packed.extend([0x00, 0xff]);
                let values: Vec<f32> = (0..length)
                    .map(value)
                    .chain([-1])
                    .map(|v| v as f32)
                    .collect();
                let expected = listed(0, 0, &values).chain(listed(1, 0, &values)).collect();
                let count = values.len();
                assert_eq!(
                    unpacked(&packed.repeat(2), count, 0..count),
                    Ok((expected, 4)),
                    "{length} deltas of {size} bytes"
                );
            }
        }
    }

    #[test]
    fn reads_point_numbers_as_running_sums() {
        // Four points: a byte run of 2 (1, +2), then a word run of 2
        // (+300, +1).
        let packed = [4, 0x01, 1, 2, 0x81, 0x01, 0x2c, 0x00, 0x01, 0xaa];
        let mut work = Work::new(u64::MAX);
        let (points, end) = Points::read(&packed, 0, &mut work).unwrap();
        assert_eq!((points.count, end), (4, 9));
        let mut numbers = Vec::new();
        points.each(|point| numbers.push(point)).unwrap();
        assert_eq!(numbers, [1, 3, 303, 304]);
        let (all, end) = Points::read(&[0], 0, &mut work).unwrap();
        assert!(all.all());
        assert_eq!(end, 1);
        // A count of 0x8000 | n takes a second byte.
        let (long, _) = Points::read(&[0x80, 0x02, 0x01, 0, 1], 0, &mut work).unwrap();
        assert_eq!(long.count, 2);
        assert_eq!(work.spent, 4 + 2);
    }
}

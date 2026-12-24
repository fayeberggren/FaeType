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

/// The region where a tuple applies.
#[derive(Clone, Copy, Debug)]
pub struct Region<'a> {
    peaks: &'a [u8],
    /// Its starts and its ends, where its peaks do not imply them.
    ends: Option<(&'a [u8], &'a [u8])>,
}

impl<'a> Region<'a> {
    /// Its start, peak, and end on each axis. O(1) for each.
    #[inline(always)]
    pub fn axes(self) -> impl Iterator<Item = [i32; 3]> + 'a {
        let peaks = self.peaks.chunks_exact(2).enumerate();
        peaks.map(move |(axis, peak)| {
            let peak = coordinate(peak);
            match self.ends {
                Some((starts, ends)) => [
                    coordinate(&starts[2 * axis..]),
                    peak,
                    coordinate(&ends[2 * axis..]),
                ],
                None => [peak.min(0), peak, peak.max(0)],
            }
        })
    }

    /// Its scalar at normalized `coords`, one for each axis. O(a) for a axes.
    #[inline(always)]
    pub fn scalar(self, coords: &[i32]) -> f32 {
        let mut scalar = 1.0;
        for ([start, peak, end], &coord) in self.axes().zip(coords) {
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
    /// The scalars of the first shared tuples at the instance.
    scalars: &'a [f32],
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
            scalars: &[],
        })
    }

    /// The scalars of the shared tuples that a header can name at normalized
    /// `coords`, one for each axis. O(t × a) for t tuples of a axes.
    pub fn scalars(&self, coords: &[i32]) -> Vec<f32> {
        let tuples = self.shared.chunks_exact((2 * self.axes).max(1));
        let tuples = tuples.take(usize::from(TUPLE_INDEX_MASK) + 1);
        tuples
            .map(|peaks| Region { peaks, ends: None }.scalar(coords))
            .collect()
    }

    /// The table at the instance where its shared tuples have the scalars
    /// `scalars`, which [`Gvar::scalars`] gave.
    pub fn at(self, scalars: &'a [f32]) -> Gvar<'a> {
        Gvar { scalars, ..self }
    }

    /// The tuple variations of `glyph`, charging `work` for its shared
    /// point numbers. `None` when it has none, or when they are cut short
    /// before their tuples, so that it fails only past `work`'s limit.
    /// O(1), and O(n) for its n shared point numbers.
    #[inline(always)]
    pub fn glyph(&self, glyph: u16, work: &mut Work) -> Result<Option<Tuples<'a>>> {
        let tuples = self.read(glyph, work);
        work.charge(0)?;
        Ok(tuples.unwrap_or(None))
    }

    /// [`Gvar::glyph`], which fails where the variations are cut short too.
    /// O(as for it).
    #[inline(always)]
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
            scalars: self.scalars,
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
    /// The peaks of the table's shared tuples, and the first ones' scalars.
    peaks: &'a [u8],
    scalars: &'a [f32],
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
    /// Adds the tuple's `count` deltas on x and as many on y, scaled, to the
    /// first of `to`'s x and y, which hold [`STEP`] more, charging `work` for
    /// each run. O(r + d) for r runs and d deltas other than those that a run
    /// says are 0.
    pub fn add(&self, count: usize, to: [&mut [f32]; 2], work: &mut Work) -> Result<()> {
        let mut packed = Packed::new(self);
        let read = to.into_iter().try_for_each(|to| {
            let mut to = &mut to[..count + STEP];
            while to.len() > STEP {
                let (kind, length) = packed.run(to.len() - STEP)?;
                match kind {
                    0 => packed.add::<1>(length, self.scalar, to),
                    1 => packed.add::<2>(length, self.scalar, to),
                    ZEROS => {}
                    _ => packed.add::<4>(length, self.scalar, to),
                }
                to = &mut to[length..];
            }
            Ok(())
        });
        work.charge(packed.runs).and(read)?;
        packed.end(self)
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
        let mut packed = Packed::new(self);
        let read = (0..2).try_for_each(|axis| {
            let mut end = 0;
            while end < listed {
                let (kind, length) = packed.run(listed - end)?;
                let first = end;
                end += length;
                if kind == ZEROS {
                    continue;
                }
                let size = usize::from(kind) + 1;
                for place in places[0].max(first)..places[4].min(end) {
                    let bytes: [u8; 4] = packed.bytes(size * (place - first));
                    let delta = i32::from_be_bytes(bytes) >> (32 - 8 * size);
                    let point = places[1..4].partition_point(|&start| start <= place);
                    deltas[point][axis] += delta as f32 * self.scalar;
                }
                packed.at += size * length;
            }
            Ok(())
        });
        work.charge(packed.runs).and(read)?;
        packed.end(self)?;
        Ok(deltas)
    }
}

/// How many deltas are decoded at a step.
pub const STEP: usize = 8;

/// The kind of a run of zeros, which takes no bytes. Of the others, 0 has a
/// byte, 1 a word, and 3 a long for each delta.
const ZEROS: u8 = 2;

/// The most deltas of a run.
const RUN: usize = 64;

/// The packed deltas of a tuple, being read.
struct Packed<'a> {
    /// The tuple's and all the table holds after them.
    data: &'a [u8],
    at: usize,
    /// The runs read.
    runs: u64,
}

impl<'a> Packed<'a> {
    fn new(tuple: &Tuple<'a>) -> Packed<'a> {
        Packed {
            data: &tuple.data[tuple.deltas.start..],
            at: 0,
            runs: 0,
        }
    }

    /// Passes over the first byte of a run, of which at most `left` deltas
    /// count, and returns its kind and its length. O(1).
    #[inline(always)]
    fn run(&mut self, left: usize) -> Result<(u8, usize)> {
        let control = *self.data.get(self.at).ok_or(TRUNCATED)?;
        self.at += 1;
        self.runs += 1;
        Ok((control >> 6, (usize::from(control & 0x3f) + 1).min(left)))
    }

    /// The `N` bytes at `offset` from here, zeros past the data's end. O(N).
    #[inline(always)]
    fn bytes<const N: usize>(&self, offset: usize) -> [u8; N] {
        let bytes = self.data.get(self.at + offset..);
        match bytes.and_then(|bytes| bytes.first_chunk()) {
            Some(bytes) => *bytes,
            None => padded(self.data, self.at + offset),
        }
    }

    /// Passes over the `length` deltas of a run, from 1 to [`RUN`], of `N`
    /// bytes each, and adds them, times `scalar`, to the first of `to`, which
    /// holds [`STEP`] more. O(length).
    #[inline(always)]
    fn add<const N: usize>(&mut self, length: usize, scalar: f32, to: &mut [f32]) {
        let padding: [u8; 4 * RUN];
        let rest = self.data.get(self.at..).unwrap_or_default();
        let bytes = match rest.get(..N * RUN) {
            Some(bytes) => bytes,
            None => {
                padding = padded(rest, 0);
                &padding[..N * RUN]
            }
        };
        self.at += N * length;
        let step = |to: &mut [f32; STEP], bytes: &[u8], masks: &[i32; STEP]| {
            let deltas: [f32; STEP] = std::array::from_fn(|i| {
                let mut long = [0; 4];
                long[..N].copy_from_slice(&bytes[N * i..N * i + N]);
                (i32::from_be_bytes(long) >> (32 - 8 * N) & masks[i]) as f32
            });
            for (to, delta) in to.iter_mut().zip(deltas) {
                *to += delta * scalar;
            }
        };
        let last = (length - 1) / STEP;
        let (steps, rest) = to.as_chunks_mut().0.split_at_mut(last);
        for (to, bytes) in steps.iter_mut().zip(bytes.chunks_exact(N * STEP)) {
            step(to, bytes, &[-1; STEP]);
        }
        // The rest of the last step belongs to the next run.
        let masks = &MASKS[length.wrapping_neg() % STEP..];
        let bytes = &bytes[N * STEP * last..][..N * STEP];
        step(&mut rest[0], bytes, masks.first_chunk().expect("a step"));
    }

    /// Whether what was read lies in `tuple`'s data. O(1).
    fn end(&self, tuple: &Tuple) -> Result<()> {
        if self.at > tuple.deltas.len() {
            return Err(TRUNCATED);
        }
        Ok(())
    }
}

/// From place [`STEP`] − n on, a mask for a step's first n deltas.
const MASKS: [i32; 2 * STEP] = {
    let mut masks = [0; 2 * STEP];
    let mut place = 0;
    while place < STEP {
        masks[place] = -1;
        place += 1;
    }
    masks
};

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

    /// The next tuple, with its scalar, that `scalar` gives its region where
    /// [`Gvar::at`] was not given it, passing over tuples whose scalar is 0;
    /// `None` after the last, or, as in HarfBuzz, where the headers run past
    /// the glyph's data. It charges `work` for the point numbers of the
    /// tuple's own. O(1) for each tuple header read, O(a) for a axes for one
    /// whose scalar was not given, and O(r) for the r point runs of the tuple
    /// returned.
    #[inline(always)]
    pub fn next(
        &mut self,
        mut scalar: impl FnMut(Region<'a>) -> f32,
        work: &mut Work,
    ) -> Result<Option<Tuple<'a>>> {
        while self.remaining > 0 {
            self.remaining -= 1;
            let Ok(header) = self.headers.u32() else {
                break;
            };
            let (size, index) = ((header >> 16) as usize, header as u16);
            // One with a region of its own lies past every shared one.
            let shared = index & (EMBEDDED_PEAK_TUPLE | INTERMEDIATE_REGION | TUPLE_INDEX_MASK);
            let scalar = match self.scalars.get(usize::from(shared)) {
                Some(&scalar) => scalar,
                None => match self.region(index) {
                    Ok(region) => region.map_or(0.0, &mut scalar),
                    Err(_) => break,
                },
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

    /// Reads the region of the tuple whose header gives `index`, its index
    /// with its flags, `None` where that names a shared tuple that is not
    /// there. O(1).
    #[inline(always)]
    fn region(&mut self, index: u16) -> Result<Option<Region<'a>>> {
        let width = 2 * self.axes;
        let peaks = if index & EMBEDDED_PEAK_TUPLE != 0 {
            Some(self.headers.bytes(width)?)
        } else {
            let shared = usize::from(index & TUPLE_INDEX_MASK);
            slice(self.peaks, width * shared, width).ok()
        };
        let ends = if index & INTERMEDIATE_REGION != 0 {
            Some(self.headers.bytes(2 * width)?.split_at(width))
        } else {
            None
        };
        Ok(peaks.map(|peaks| Region { peaks, ends }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `count` deltas that `packed` holds for each axis, and the number of
    /// runs. Those of the phantom points agree, wherever these lie.
    fn unpacked(packed: &[u8], count: usize) -> Result<([Vec<f32>; 2], u64)> {
        let tuple = Tuple {
            scalar: 1.0,
            points: Points::ALL,
            private: false,
            data: packed,
            deltas: 0..packed.len(),
        };
        let mut deltas = [0; 2].map(|_| vec![0.0; count + STEP]);
        let mut work = Work::new(u64::MAX);
        let [x, y] = &mut deltas;
        let added = tuple.add(count, [x, y], &mut work);
        for axis in &deltas {
            assert_eq!(axis[count..], [0.0; STEP], "past the deltas");
        }
        for first in 0..=count {
            let places = std::array::from_fn(|point| (first + point).min(count));
            let mut again = Work::new(u64::MAX);
            let phantoms = tuple.phantoms(count, places, &mut again);
            let expected = |point: usize| match first + point < count {
                true => [0, 1].map(|axis: usize| deltas[axis][first + point]),
                false => [0.0; 2],
            };
            assert_eq!(phantoms, added.map(|()| std::array::from_fn(expected)));
            assert_eq!(again.spent, work.spent);
        }
        added?;
        deltas.iter_mut().for_each(|axis| axis.truncate(count));
        Ok((deltas, work.spent))
    }

    #[test]
    fn unpacks_runs_of_zeros_bytes_words_and_longs() {
        let packed = [
            0x01, 0x05, 0xfb, // two bytes: 5, −5
            0x82, // three zeros, before a byte whose first bit is set
            0xc0, 0x00, 0x01, 0x00, 0x00, // one long: 65.536
            0x40, 0x01, 0x00, // one word: 256
        ];
        let deltas = [5.0, -5.0, 0.0, 0.0, 0.0, 65536.0, 256.0];
        let both = packed.repeat(2);
        let expected = [deltas.to_vec(), deltas.to_vec()];
        assert_eq!(unpacked(&both, 7), Ok((expected, 8)));
        for cut in 0..both.len() {
            assert_eq!(unpacked(&both[..cut], 7), Err(TRUNCATED), "{cut} bytes");
        }
        // A run longer than the deltas asked for ends with them.
        let expected = [vec![5.0], vec![6.0]];
        assert_eq!(unpacked(&[0x01, 5, 0x01, 6], 1), Ok((expected, 2)));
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
                assert_eq!(
                    unpacked(&packed.repeat(2), values.len()),
                    Ok(([values.clone(), values], 4)),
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

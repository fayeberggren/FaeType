//! `gvar`: each glyph's tuple variations, their scalars at an instance's
//! coordinates, and their packed point numbers and deltas. Applying the
//! deltas, with IUP for the points a tuple leaves out, is
//! `outline::variation`'s.

use super::var::axis_scalar;
use super::{Error, Reader, Result, from, slice, u16_at, u32_at};

const SHARED_POINT_NUMBERS: u16 = 0x8000;
const COUNT_MASK: u16 = 0x0fff;
const EMBEDDED_PEAK_TUPLE: u16 = 0x8000;
const INTERMEDIATE_REGION: u16 = 0x4000;
const PRIVATE_POINT_NUMBERS: u16 = 0x2000;
const TUPLE_INDEX_MASK: u16 = 0x0fff;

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

    /// The tuple variations of `glyph`, `None` when it has none. O(1),
    /// and O(n) for its n shared point numbers.
    pub fn glyph(&self, glyph: u16) -> Result<Option<Tuples<'a>>> {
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
        let serialized = from(data, usize::from(reader.u16()?))?;
        let (shared, next) = if header & SHARED_POINT_NUMBERS != 0 {
            let (points, end) = Points::read(serialized, 0)?;
            (Some(points), end)
        } else {
            (None, 0)
        };
        Ok(Some(Tuples {
            headers: reader,
            data: serialized,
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
    /// The serialized data: the shared point numbers, if any, then each
    /// tuple's data.
    data: &'a [u8],
    /// Where the next tuple's data starts.
    next: usize,
    remaining: u16,
    shared: Option<Points<'a>>,
    axes: usize,
    peaks: &'a [u8],
}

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

    /// The packed point numbers at `at` of `data`, and where they end. O(r)
    /// for their r runs.
    fn read(data: &'a [u8], at: usize) -> Result<(Points<'a>, usize)> {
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
#[derive(Clone, Copy, Debug)]
pub struct Tuple<'a> {
    pub scalar: f32,
    pub points: Points<'a>,
    /// The packed deltas: x deltas, then y deltas.
    deltas: &'a [u8],
}

impl Tuple<'_> {
    /// Unpacks `count` x deltas, then `count` y deltas, into `x` and `y`.
    /// O(count).
    pub fn deltas(&self, count: usize, x: &mut Vec<i32>, y: &mut Vec<i32>) -> Result<()> {
        let mut reader = Reader::new(self.deltas);
        unpack(&mut reader, count, x)?;
        unpack(&mut reader, count, y)
    }
}

/// Unpacks `count` packed deltas from `reader` into `out`, which it
/// clears: runs of zeros, bytes, words, or longs. O(count).
pub fn unpack(reader: &mut Reader, count: usize, out: &mut Vec<i32>) -> Result<()> {
    out.clear();
    while out.len() < count {
        let control = reader.u8()?;
        let run = (usize::from(control & 0x3f) + 1).min(count - out.len());
        for _ in 0..run {
            out.push(match control & 0xc0 {
                0x80 => 0,
                0x40 => i32::from(reader.i16()?),
                0xc0 => reader.i32()?,
                _ => i32::from(reader.i8()?),
            });
        }
    }
    Ok(())
}

/// The 2.14 value of axis `axis` in a tuple record's bytes.
fn coordinate(bytes: &[u8], axis: usize) -> i32 {
    i32::from(i16::from_be_bytes([bytes[2 * axis], bytes[2 * axis + 1]]))
}

impl<'a> Tuples<'a> {
    /// The tuple headers not yet read.
    pub fn len(&self) -> usize {
        usize::from(self.remaining)
    }

    pub fn is_empty(&self) -> bool {
        self.remaining == 0
    }

    /// The points of the shared point numbers, decoded with the tuples; 0
    /// without them.
    pub fn shared_points(&self) -> usize {
        self.shared.map_or(0, |points| points.count)
    }

    /// The next tuple and its scalar at normalized `coords`, passing over
    /// tuples whose scalar is 0; `None` after the last. O(a) for a axes per
    /// tuple header read, and O(r) for the r point runs of the tuple
    /// returned.
    pub fn next(&mut self, coords: &[i32]) -> Result<Option<Tuple<'a>>> {
        while self.remaining > 0 {
            self.remaining -= 1;
            let size = usize::from(self.headers.u16()?);
            let index = self.headers.u16()?;
            let peak = if index & EMBEDDED_PEAK_TUPLE != 0 {
                self.headers.bytes(2 * self.axes)?
            } else {
                let shared = usize::from(index & TUPLE_INDEX_MASK);
                slice(self.peaks, 2 * self.axes * shared, 2 * self.axes)?
            };
            let intermediate = if index & INTERMEDIATE_REGION != 0 {
                Some((
                    self.headers.bytes(2 * self.axes)?,
                    self.headers.bytes(2 * self.axes)?,
                ))
            } else {
                None
            };
            let at = self.next;
            let tuple = slice(self.data, at, size)?;
            self.next = at + size;
            let mut scalar = 1.0;
            for axis in 0..self.axes {
                let peak = coordinate(peak, axis);
                let (start, end) = match intermediate {
                    Some((start, end)) => (coordinate(start, axis), coordinate(end, axis)),
                    None => (peak.min(0), peak.max(0)),
                };
                scalar *= axis_scalar(start, peak, end, coords.get(axis).copied().unwrap_or(0));
                if scalar == 0.0 {
                    break;
                }
            }
            if scalar == 0.0 {
                continue;
            }
            let (points, deltas_at) = if index & PRIVATE_POINT_NUMBERS != 0 {
                Points::read(tuple, 0)?
            } else {
                (self.shared.unwrap_or(Points::ALL), 0)
            };
            return Ok(Some(Tuple {
                scalar,
                points,
                deltas: from(tuple, deltas_at)?,
            }));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_runs_of_zeros_bytes_words_and_longs() {
        let packed = [
            0x01, 0x05, 0xfb, // two bytes: 5, −5
            0x82, // three zeros
            0x40, 0x01, 0x00, // one word: 256
            0xc0, 0x00, 0x01, 0x00, 0x00, // one long: 65.536
        ];
        let mut out = Vec::new();
        unpack(&mut Reader::new(&packed), 7, &mut out).unwrap();
        assert_eq!(out, [5, -5, 0, 0, 0, 256, 65536]);
        assert!(unpack(&mut Reader::new(&packed[..4]), 7, &mut out).is_err());
    }

    #[test]
    fn reads_point_numbers_as_running_sums() {
        // Four points: a byte run of 2 (1, +2), then a word run of 2
        // (+300, +1).
        let packed = [4, 0x01, 1, 2, 0x81, 0x01, 0x2c, 0x00, 0x01, 0xaa];
        let (points, end) = Points::read(&packed, 0).unwrap();
        assert_eq!((points.count, end), (4, 9));
        let mut numbers = Vec::new();
        points.each(|point| numbers.push(point)).unwrap();
        assert_eq!(numbers, [1, 3, 303, 304]);
        let (all, end) = Points::read(&[0], 0).unwrap();
        assert!(all.all());
        assert_eq!(end, 1);
        // A count of 0x8000 | n takes a second byte.
        let (long, _) = Points::read(&[0x80, 0x02, 0x01, 0, 1], 0).unwrap();
        assert_eq!(long.count, 2);
    }
}

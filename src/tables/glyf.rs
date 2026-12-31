//! `loca` and `glyf`: where each glyph's data lies, its header, the flags
//! of a simple glyph's points, and writing the two. The outline decoder in
//! `outline::glyf` reads the rest.

use super::{Error, Result, TRUNCATED};

/// A simple glyph's point flags (OpenType 1.9, `glyf`): the point lies on
/// the curve.
pub(crate) const ON_CURVE: u8 = 0x01;
/// The point's x delta takes one byte, a magnitude; else it takes a word,
/// or nothing under [`X_SAME_OR_POSITIVE`].
pub(crate) const X_SHORT: u8 = 0x02;
/// As [`X_SHORT`], for y.
pub(crate) const Y_SHORT: u8 = 0x04;
/// The next byte counts the further points that have this flag.
pub(crate) const REPEAT: u8 = 0x08;
/// Under [`X_SHORT`], the x delta is positive; else it is 0.
pub(crate) const X_SAME_OR_POSITIVE: u8 = 0x10;
/// As [`X_SAME_OR_POSITIVE`], for y.
pub(crate) const Y_SAME_OR_POSITIVE: u8 = 0x20;
/// On the first point: the glyph's contours may overlap.
pub(crate) const OVERLAP_SIMPLE: u8 = 0x40;

/// `loca`: the glyph data offsets, `glyphs + 1` of them.
#[derive(Clone, Copy, Debug)]
pub struct Loca<'a> {
    data: &'a [u8],
    long: bool,
    glyphs: u16,
}

impl<'a> Loca<'a> {
    /// The table for `glyphs` glyphs, 32-bit when `long`; a table too short
    /// for them is rejected. O(1).
    pub fn new(data: &'a [u8], long: bool, glyphs: u16) -> Result<Loca<'a>> {
        let size = if long { 4 } else { 2 };
        if data.len() < size * (usize::from(glyphs) + 1) {
            return Err(Error::Malformed("loca shorter than its glyphs"));
        }
        Ok(Loca { data, long, glyphs })
    }

    /// The glyphs that a `loca` of `length` bytes has room for. O(1).
    pub(crate) fn room(length: usize, long: bool) -> usize {
        (length / if long { 4 } else { 2 }).saturating_sub(1)
    }

    /// A `loca` table that [`Loca::new`] has already checked. O(1).
    pub(crate) fn checked(data: &'a [u8], long: bool, glyphs: u16) -> Loca<'a> {
        debug_assert!(Loca::new(data, long, glyphs).is_ok());
        Loca { data, long, glyphs }
    }

    /// The byte range of `glyph`'s data in `glyf`, empty for an empty glyph,
    /// and up to `usize::MAX` for one whose end comes before its start. O(1).
    pub fn range(&self, glyph: u16) -> Result<std::ops::Range<usize>> {
        if glyph >= self.glyphs {
            return Err(Error::Malformed("glyph past maxp's count"));
        }
        let index = usize::from(glyph);
        let (start, end) = if self.long {
            let at = 4 * index;
            let bytes = self.data.get(at..at + 8).ok_or(TRUNCATED)?;
            let [a, b, c, d, e, f, g, h]: [u8; 8] = bytes.try_into().expect("8 bytes");
            (
                u32::from_be_bytes([a, b, c, d]) as usize,
                u32::from_be_bytes([e, f, g, h]) as usize,
            )
        } else {
            let at = 2 * index;
            let bytes = self.data.get(at..at + 4).ok_or(TRUNCATED)?;
            let [a, b, c, d]: [u8; 4] = bytes.try_into().expect("4 bytes");
            (
                2 * usize::from(u16::from_be_bytes([a, b])),
                2 * usize::from(u16::from_be_bytes([c, d])),
            )
        };
        Ok(start..if end < start { usize::MAX } else { end })
    }
}

/// A glyph's header and the data after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glyph<'a> {
    /// Contours of a simple glyph; negative for a composite.
    pub contours: i16,
    /// x min, y min, x max, y max.
    pub bounds: [i16; 4],
    pub body: &'a [u8],
    /// The table from `body` on.
    pub tail: &'a [u8],
}

/// The data of `glyph`, `None` for an empty glyph. One that `loca` ends before
/// its start or past `glyf`, as in some subsets in PDF files, has what `glyf`
/// holds from its start on. O(1).
#[inline]
pub fn glyph<'a>(glyf: &'a [u8], loca: &Loca, glyph: u16) -> Result<Option<Glyph<'a>>> {
    let range = loca.range(glyph)?;
    if range.is_empty() || range.start == glyf.len() {
        return Ok(None);
    }
    let tail = glyf.get(range.start..).ok_or(TRUNCATED)?;
    let data = &tail[..range.len().min(tail.len())];
    let (Some((header, body)), Some(tail)) = (data.split_first_chunk::<10>(), tail.get(10..))
    else {
        return Err(TRUNCATED);
    };
    let field = |at: usize| i16::from_be_bytes([header[at], header[at + 1]]);
    Ok(Some(Glyph {
        contours: field(0),
        bounds: [field(2), field(4), field(6), field(8)],
        body,
        tail,
    }))
}

/// The points of a simple glyph as `glyf` packs them: a flag for each, and
/// the bytes of its x and of its y.
#[derive(Debug, Default)]
pub(crate) struct Packed {
    flags: Vec<u8>,
    x: Vec<u8>,
    y: Vec<u8>,
}

/// Appends the coordinate that lies `delta` from the last point's to `out`
/// in the fewest bytes, and returns its bits of the point's flag, of its
/// axis's `short` and `same`. A delta past the 16 bits `glyf` holds is
/// malformed. O(1).
fn push_delta(out: &mut Vec<u8>, delta: i32, short: u8, same: u8) -> Result<u8> {
    Ok(match delta {
        0 => same,
        -255..=255 => {
            out.push(delta.unsigned_abs() as u8);
            if delta > 0 { short | same } else { short }
        }
        _ => {
            let delta =
                i16::try_from(delta).map_err(|_| Error::Malformed("point delta past glyf's"))?;
            out.extend(delta.to_be_bytes());
            0
        }
    })
}

impl Packed {
    pub fn clear(&mut self) {
        self.flags.clear();
        self.x.clear();
        self.y.clear();
    }

    /// Adds a point that lies (`x`, `y`) from the last one, `on` the curve or
    /// off it; an error where that is past 16 bits. O(1).
    #[inline]
    pub fn push(&mut self, [x, y]: [i32; 2], on: bool) -> Result<()> {
        let x_bits = push_delta(&mut self.x, x, X_SHORT, X_SAME_OR_POSITIVE)?;
        let y_bits = push_delta(&mut self.y, y, Y_SHORT, Y_SAME_OR_POSITIVE)?;
        let on = if on { ON_CURVE } else { 0 };
        self.flags.push(on | x_bits | y_bits);
        Ok(())
    }

    /// Appends the glyph of these points to `glyf`, its contours ending
    /// before the point numbers `ends`, and flagged where they may `overlap`.
    /// O(p) for p points.
    pub fn write(
        &mut self,
        glyf: &mut Vec<u8>,
        bounds: [i16; 4],
        ends: &[usize],
        overlap: bool,
        instructions: &[u8],
    ) {
        if let (true, Some(first)) = (overlap, self.flags.first_mut()) {
            *first |= OVERLAP_SIMPLE;
        }
        glyf.reserve(
            10 + 2 * ends.len()
                + 2
                + instructions.len()
                + self.flags.len()
                + self.x.len()
                + self.y.len(),
        );
        push_header(glyf, ends.len() as i16, bounds);
        for &end in ends {
            glyf.extend_from_slice(&((end as u16).wrapping_sub(1)).to_be_bytes());
        }
        glyf.extend_from_slice(&(instructions.len() as u16).to_be_bytes());
        glyf.extend_from_slice(instructions);
        // A flag and the count of its repeats, up to 255, take two bytes.
        // Two equal flags stay apart: as long, and read in fewer steps.
        let fl = self.flags.as_slice();
        let mut i = 0;
        while i < fl.len() {
            let f = fl[i];
            let mut run = 1;
            while i + run < fl.len() && fl[i + run] == f && run < 256 {
                run += 1;
            }
            if run > 2 {
                glyf.extend_from_slice(&[f | REPEAT, (run - 1) as u8]);
            } else if run == 2 {
                glyf.extend_from_slice(&[f, f]);
            } else {
                glyf.push(f);
            }
            i += run;
        }
        glyf.extend_from_slice(&self.x);
        glyf.extend_from_slice(&self.y);
    }
}

/// Appends a glyph's header to `glyf`. O(1).
pub(crate) fn push_header(glyf: &mut Vec<u8>, contours: i16, bounds: [i16; 4]) {
    for value in [contours].iter().chain(&bounds) {
        glyf.extend(value.to_be_bytes());
    }
}

/// The longest `glyf` that two-byte `loca` offsets, which count pairs of
/// bytes, reach the end of.
pub(crate) const SHORT_LOCA: usize = 2 * 0xffff;

/// The `loca` of glyphs that start, and the last of which ends, at `offsets`,
/// all even: in four bytes each where `long` asks for them or the end is past
/// [`SHORT_LOCA`], or else in two; and whether it takes four. O(g) for g
/// glyphs.
pub(crate) fn loca(offsets: &[u32], long: bool) -> (Vec<u8>, bool) {
    let long = long || offsets.last().is_some_and(|&end| end as usize > SHORT_LOCA);
    let loca = if long {
        let mut out = vec![0u8; offsets.len() * 4];
        // SAFETY: `out` has exact byte length `offsets.len() * 4`, and
        // `write_unaligned` handles arbitrary alignment.
        unsafe {
            let mut dst = out.as_mut_ptr().cast::<u32>();
            for &at in offsets {
                dst.write_unaligned(at.to_be());
                dst = dst.add(1);
            }
        }
        out
    } else {
        let mut out = vec![0u8; offsets.len() * 2];
        // SAFETY: `out` has exact byte length `offsets.len() * 2`, and
        // `write_unaligned` handles arbitrary alignment.
        unsafe {
            let mut dst = out.as_mut_ptr().cast::<u16>();
            for &at in offsets {
                dst.write_unaligned(((at >> 1) as u16).to_be());
                dst = dst.add(1);
            }
        }
        out
    };
    (loca, long)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_glyph_ranges_in_both_offset_sizes() {
        let short: Vec<u8> = [0u16, 0, 6, 6, 4]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        let loca = Loca::new(&short, false, 4).unwrap();
        assert_eq!(loca.range(0), Ok(0..0));
        assert_eq!(loca.range(1), Ok(0..12));
        assert_eq!(loca.range(2), Ok(12..12));
        // An end before its start.
        assert_eq!(loca.range(3), Ok(12..usize::MAX));
        assert!(loca.range(4).is_err());
        assert!(Loca::new(&short, false, 5).is_err());
        assert_eq!(Loca::room(short.len(), false), 4);
        assert_eq!((Loca::room(7, true), Loca::room(0, true)), (0, 0));
        let long: Vec<u8> = [0u32, 14].iter().flat_map(|v| v.to_be_bytes()).collect();
        let loca = Loca::new(&long, true, 1).unwrap();
        let mut glyf = vec![0, 1, 0xff, 0xf6, 0, 0, 0, 100, 0, 50, 9, 9, 9, 9, 7];
        assert_eq!(
            glyph(&glyf, &loca, 0),
            Ok(Some(Glyph {
                contours: 1,
                bounds: [-10, 0, 100, 50],
                body: &[9, 9, 9, 9],
                tail: &[9, 9, 9, 9, 7],
            }))
        );
        glyf.truncate(9);
        assert_eq!(glyph(&glyf, &loca, 0), Err(TRUNCATED));
    }

    #[test]
    fn reads_a_glyph_to_the_end_of_glyf_where_loca_ends_it_elsewhere() {
        let glyf = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4];
        let body = |start: u16, end: u16| {
            let loca = [start.to_be_bytes(), end.to_be_bytes()].concat();
            let loca = Loca::new(&loca, false, 1).unwrap();
            glyph(&glyf, &loca, 0).map(|glyph| glyph.map(|glyph| glyph.body.to_vec()))
        };
        assert_eq!(body(0, 6), Ok(Some(vec![1, 2])));
        assert_eq!(body(0, 8), Ok(Some(vec![1, 2, 3, 4])));
        assert_eq!(body(1, 0), Ok(Some(vec![3, 4])));
        assert_eq!(body(3, 0), Err(TRUNCATED));
        // Nothing lies at the end of `glyf`, and no glyph past it.
        assert_eq!((body(7, 0), body(7, 9)), (Ok(None), Ok(None)));
        assert_eq!((body(9, 9), body(9, 0)), (Ok(None), Err(TRUNCATED)));
    }
}

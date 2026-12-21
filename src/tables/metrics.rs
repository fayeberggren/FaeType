//! The required and metrics tables: `head`, `hhea` and `vhea`, `hmtx` and
//! `vmtx`, `maxp`, `OS/2`, `post`, `VORG`, and `gasp`. Each parses its
//! fixed fields once; the per-glyph tables are views. O(1) per field.

use super::{Error, Reader, Result, TRUNCATED, i16_at, u16_at, u32_at};

/// The fields of `head` FæType reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub units_per_em: u16,
    /// The font-wide bounding box: x min, y min, x max, y max.
    pub bounds: [i16; 4],
    pub mac_style: u16,
    /// `loca` offsets are 32-bit.
    pub long_loca: bool,
}

impl Head {
    /// `unitsPerEm` outside 16–16.384 rejects the face. O(1).
    pub fn parse(data: &[u8]) -> Result<Head> {
        if data.len() < 54 {
            return Err(TRUNCATED);
        }
        let units_per_em = u16_at(data, 18)?;
        if !(16..=16384).contains(&units_per_em) {
            return Err(Error::Malformed("unitsPerEm outside 16–16.384"));
        }
        let long_loca = match i16_at(data, 50)? {
            0 => false,
            1 => true,
            _ => return Err(Error::Malformed("indexToLocFormat")),
        };
        Ok(Head {
            units_per_em,
            bounds: [
                i16_at(data, 36)?,
                i16_at(data, 38)?,
                i16_at(data, 40)?,
                i16_at(data, 42)?,
            ],
            mac_style: u16_at(data, 44)?,
            long_loca,
        })
    }
}

/// `hhea` or `vhea`, which share a layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub ascender: i16,
    pub descender: i16,
    pub line_gap: i16,
    pub caret_slope_rise: i16,
    pub caret_slope_run: i16,
    pub caret_offset: i16,
    /// The long metrics in `hmtx` or `vmtx`.
    pub metrics: u16,
}

impl Header {
    /// O(1).
    pub fn parse(data: &[u8]) -> Result<Header> {
        if data.len() < 36 {
            return Err(TRUNCATED);
        }
        Ok(Header {
            ascender: i16_at(data, 4)?,
            descender: i16_at(data, 6)?,
            line_gap: i16_at(data, 8)?,
            caret_slope_rise: i16_at(data, 18)?,
            caret_slope_run: i16_at(data, 20)?,
            caret_offset: i16_at(data, 22)?,
            metrics: u16_at(data, 34)?,
        })
    }
}

/// `hmtx` or `vmtx`: an advance and a side bearing per glyph, the glyphs
/// past the long metrics taking the last advance.
#[derive(Clone, Copy, Debug)]
pub struct Metrics<'a> {
    data: &'a [u8],
    long: u16,
}

impl<'a> Metrics<'a> {
    /// The table of `long` long metrics; a table too short for them, or
    /// with none, is rejected. O(1).
    pub fn new(data: &'a [u8], long: u16) -> Result<Metrics<'a>> {
        if long == 0 || data.len() < 4 * usize::from(long) {
            return Err(Error::Malformed("metric count past its table"));
        }
        Ok(Metrics { data, long })
    }

    /// The table of `long` long metrics in `data`, which [`Metrics::new`]
    /// accepted before, as a face that checked it when it opened reads
    /// it: without checking it again. O(1).
    pub(crate) fn checked(data: &'a [u8], long: u16) -> Metrics<'a> {
        debug_assert!(Metrics::new(data, long).is_ok());
        Metrics { data, long }
    }

    /// The advance of `glyph`. O(1).
    pub fn advance(&self, glyph: u16) -> u16 {
        let index = glyph.min(self.long - 1);
        u16_at(self.data, 4 * usize::from(index)).unwrap_or(0)
    }

    /// The side bearing of `glyph`, 0 where the table stops short. O(1).
    pub fn bearing(&self, glyph: u16) -> i16 {
        let offset = if glyph < self.long {
            4 * usize::from(glyph) + 2
        } else {
            4 * usize::from(self.long) + 2 * usize::from(glyph - self.long)
        };
        i16_at(self.data, offset).unwrap_or(0)
    }
}

/// `maxp`'s glyph count. O(1).
pub fn glyph_count(data: &[u8]) -> Result<u16> {
    u16_at(data, 4)
}

/// The fields of `OS/2` FæType reads, `None` past a short table's end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Os2 {
    pub weight: u16,
    pub width: u16,
    pub selection: u16,
    /// The Windows 3.1 font page a version 0 table's `fsSelection` has in
    /// its high byte, 0 for none.
    pub font_page: u16,
    pub typo_ascender: Option<i16>,
    pub typo_descender: Option<i16>,
    pub typo_line_gap: Option<i16>,
    pub win_ascent: Option<u16>,
    pub win_descent: Option<u16>,
    /// `ulCodePageRange1`, from version 1.
    pub code_pages: Option<u32>,
    pub x_height: Option<i16>,
    pub cap_height: Option<i16>,
}

impl Os2 {
    /// `fsSelection`'s BOLD bit.
    pub const BOLD: u16 = 1 << 5;
    /// `fsSelection`'s ITALIC bit.
    pub const ITALIC: u16 = 1;
    /// `fsSelection`'s USE_TYPO_METRICS bit.
    pub const USE_TYPO_METRICS: u16 = 1 << 7;

    /// O(1).
    pub fn parse(data: &[u8]) -> Result<Os2> {
        let version = u16_at(data, 0)?;
        let i16_if = |offset: usize, from: u16| {
            if version >= from {
                i16_at(data, offset).ok()
            } else {
                None
            }
        };
        let selection = u16_at(data, 62)?;
        Ok(Os2 {
            weight: u16_at(data, 4)?,
            width: u16_at(data, 6)?,
            selection,
            font_page: match version {
                0 => selection & 0xff00,
                _ => 0,
            },
            typo_ascender: i16_at(data, 68).ok(),
            typo_descender: i16_at(data, 70).ok(),
            typo_line_gap: i16_at(data, 72).ok(),
            win_ascent: u16_at(data, 74).ok(),
            win_descent: u16_at(data, 76).ok(),
            code_pages: match version {
                0 => None,
                _ => u32_at(data, 78).ok(),
            },
            x_height: i16_if(86, 2),
            cap_height: i16_if(88, 2),
        })
    }
}

/// The fields of `post` FæType reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Post {
    pub italic_angle: f32,
    pub underline_position: i16,
    pub underline_thickness: i16,
    pub fixed_pitch: bool,
}

impl Post {
    /// O(1).
    pub fn parse(data: &[u8]) -> Result<Post> {
        let mut reader = Reader::new(data);
        reader.skip(4)?;
        Ok(Post {
            italic_angle: reader.fixed()?,
            underline_position: reader.i16()?,
            underline_thickness: reader.i16()?,
            fixed_pitch: reader.u32()? != 0,
        })
    }
}

/// `VORG`: the vertical origins of CFF glyphs.
#[derive(Clone, Copy, Debug)]
pub struct Vorg<'a> {
    default: i16,
    records: &'a [u8],
}

impl<'a> Vorg<'a> {
    /// O(1).
    pub fn new(data: &'a [u8]) -> Result<Vorg<'a>> {
        let mut reader = Reader::new(data);
        reader.skip(4)?;
        let default = reader.i16()?;
        let count = reader.u16()?;
        let records = reader.bytes(4 * usize::from(count))?;
        Ok(Vorg { default, records })
    }

    /// The vertical origin's y of `glyph`, by binary search over the
    /// records sorted by glyph. O(log r) for r records.
    pub fn origin(&self, glyph: u16) -> i16 {
        let (mut low, mut high) = (0, self.records.len() / 4);
        while low < high {
            let middle = (low + high) / 2;
            let at = u16_at(self.records, 4 * middle).unwrap_or(0);
            match at.cmp(&glyph) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => {
                    return i16_at(self.records, 4 * middle + 2).unwrap_or(self.default);
                }
            }
        }
        self.default
    }
}

/// `gasp`'s behavior flags for a size in pixels per em: those of the first
/// range whose maximum is at least the size, else 0. O(r) for r ranges.
pub fn gasp(data: &[u8], ppem: u16) -> Result<u16> {
    let mut reader = Reader::new(data);
    let _version = reader.u16()?;
    let count = reader.u16()?;
    for _ in 0..count {
        let max = reader.u16()?;
        let behavior = reader.u16()?;
        if ppem <= max {
            return Ok(behavior);
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    fn head(units_per_em: u16, loca: i16) -> Vec<u8> {
        let mut head = Bytes::default();
        head.u32(0x0001_0000)
            .u32(0)
            .u32(0)
            .u32(0x5f0f_3cf5)
            .u16(0)
            .u16(units_per_em);
        head.bytes(&[0; 16])
            .i16(-10)
            .i16(-200)
            .i16(900)
            .i16(800)
            .u16(1)
            .u16(8)
            .i16(2);
        head.i16(loca).i16(0);
        head.0
    }

    #[test]
    fn reads_head_and_rejects_units_per_em_outside_its_range() {
        let parsed = Head::parse(&head(2048, 1)).unwrap();
        assert_eq!(parsed.units_per_em, 2048);
        assert_eq!(parsed.bounds, [-10, -200, 900, 800]);
        assert!(parsed.long_loca);
        assert_eq!(parsed.mac_style, 1);
        assert!(Head::parse(&head(15, 0)).is_err());
        assert!(Head::parse(&head(16385, 0)).is_err());
        assert!(Head::parse(&head(16, 0)).is_ok());
        assert!(Head::parse(&head(1000, 2)).is_err());
        assert!(Head::parse(&head(1000, 0)[..53]).is_err());
    }

    #[test]
    fn gives_glyphs_past_the_long_metrics_the_last_advance() {
        let mut hmtx = Bytes::default();
        hmtx.u16(500).i16(10).u16(600).i16(-20).i16(30).i16(40);
        let metrics = Metrics::new(&hmtx.0, 2).unwrap();
        assert_eq!((metrics.advance(0), metrics.bearing(0)), (500, 10));
        assert_eq!((metrics.advance(1), metrics.bearing(1)), (600, -20));
        assert_eq!((metrics.advance(3), metrics.bearing(3)), (600, 40));
        // Past the table's end the bearing is 0.
        assert_eq!(metrics.bearing(9), 0);
        assert!(Metrics::new(&hmtx.0, 4).is_err());
        assert!(Metrics::new(&hmtx.0, 0).is_err());
    }

    #[test]
    fn reads_vertical_origins_and_gasp_ranges() {
        let mut vorg = Bytes::default();
        vorg.u16(1).u16(0).i16(880).u16(3);
        vorg.u16(2).i16(900).u16(7).i16(870).u16(40).i16(-5);
        let vorg = Vorg::new(&vorg.0).unwrap();
        assert_eq!(vorg.origin(7), 870);
        assert_eq!(vorg.origin(40), -5);
        assert_eq!(vorg.origin(8), 880);
        let mut table = Bytes::default();
        table.u16(1).u16(2).u16(8).u16(2).u16(0xffff).u16(0xf);
        assert_eq!(gasp(&table.0, 8), Ok(2));
        assert_eq!(gasp(&table.0, 9), Ok(0xf));
    }

    #[test]
    fn reads_os2_fields_its_version_has() {
        let mut os2 = Bytes::default();
        os2.u16(1)
            .i16(0)
            .u16(700)
            .u16(5)
            .bytes(&[0; 54])
            .u16(Os2::BOLD);
        os2.u16(0)
            .u16(0)
            .i16(800)
            .i16(-200)
            .i16(90)
            .u16(1000)
            .u16(300);
        os2.bytes(&[0; 8]).i16(500).i16(700);
        let parsed = Os2::parse(&os2.0).unwrap();
        assert_eq!(
            (parsed.weight, parsed.width, parsed.selection),
            (700, 5, Os2::BOLD)
        );
        assert_eq!(parsed.typo_ascender, Some(800));
        assert_eq!(parsed.win_descent, Some(300));
        // Version 1 has no x-height or cap height.
        assert_eq!((parsed.x_height, parsed.cap_height), (None, None));
        os2.0[1] = 2;
        let parsed = Os2::parse(&os2.0).unwrap();
        assert_eq!((parsed.x_height, parsed.cap_height), (Some(500), Some(700)));
        // Only version 0 has a font page, here Simplified Arabic.
        os2.0[62] = 0xb2;
        assert_eq!(Os2::parse(&os2.0).unwrap().font_page, 0);
        os2.0[1] = 0;
        assert_eq!(Os2::parse(&os2.0).unwrap().font_page, 0xb200);
    }
}

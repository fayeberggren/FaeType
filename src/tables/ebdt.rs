//! `EBDT` and `CBDT`: a glyph's bitmap data at the place `EBLC` or `CBLC`
//! gives (OpenType 1.9, EBDT and CBDT chapters). Image formats 1, 2, 5, 6,
//! and 7 hold bitmap rows, byte- or bit-aligned, under small, big, or the
//! index's metrics; 8 and 9 compose other glyphs of the strike; and
//! `CBDT`'s 17, 18, and 19 hold PNG data. Formats 3 and 4, which OpenType
//! does not support, are not read.

use super::eblc::{Location, Metrics, Strike};
use super::{Error, Reader, Result, TRUNCATED, slice, u16_at};

/// `EBDT` or `CBDT`.
#[derive(Clone, Copy, Debug)]
pub struct Ebdt<'a> {
    data: &'a [u8],
}

/// A glyph's metrics and image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glyph<'a> {
    pub metrics: Metrics,
    pub image: Image<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Image<'a> {
    /// Rows of the strike's bit depth per pixel, top to bottom, the first
    /// pixel in a byte's most significant bits; each row starts a byte
    /// unless `bit_aligned`.
    Bitmap { data: &'a [u8], bit_aligned: bool },
    /// Component glyphs of the same strike, each placed with its bitmap's
    /// top-left corner at an offset from the composite's.
    Composite(Components<'a>),
    /// PNG data.
    Png(&'a [u8]),
}

/// A composite's EbdtComponent records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Components<'a> {
    data: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    pub glyph: u16,
    pub x: i8,
    pub y: i8,
}

impl<'a> Components<'a> {
    pub fn len(&self) -> usize {
        self.data.len() / 4
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The records in order. O(1) per record.
    pub fn iter(&self) -> impl Iterator<Item = Component> + 'a {
        self.data.chunks_exact(4).map(|record| Component {
            glyph: u16::from_be_bytes([record[0], record[1]]),
            x: record[2] as i8,
            y: record[3] as i8,
        })
    }
}

impl<'a> Ebdt<'a> {
    /// The table in `data`, at major version 2 (`EBDT`) or 3 (`CBDT`).
    /// O(1).
    pub fn parse(data: &'a [u8]) -> Result<Ebdt<'a>> {
        if !matches!(u16_at(data, 0)?, 2 | 3) {
            return Err(Error::Unsupported("EBDT version"));
        }
        Ok(Ebdt { data })
    }

    /// The glyph at `location` of `strike`; image data shorter than its
    /// metrics need is rejected. O(1).
    pub fn glyph(&self, strike: &Strike, location: &Location) -> Result<Glyph<'a>> {
        let data = slice(self.data, location.offset, location.length)?;
        let mut reader = Reader::new(data);
        let vertical = strike.vertical_small_metrics;
        let index_metrics = || location.metrics.ok_or(Error::Malformed("no index metrics"));
        let metrics = match location.image_format {
            1 | 2 | 8 | 17 => Metrics::small(&mut reader, vertical)?,
            6 | 7 | 9 | 18 => Metrics::big(&mut reader)?,
            5 | 19 => index_metrics()?,
            _ => return Err(Error::Unsupported("EBDT image format")),
        };
        let rest = &data[reader.offset()..];
        let image = match location.image_format {
            1 | 2 | 5 | 6 | 7 => {
                let bit_aligned = matches!(location.image_format, 2 | 5 | 7);
                let need = bitmap_bytes(&metrics, strike.bit_depth, bit_aligned)?;
                Image::Bitmap {
                    data: rest.get(..need).ok_or(TRUNCATED)?,
                    bit_aligned,
                }
            }
            8 | 9 => {
                if location.image_format == 8 {
                    reader.skip(1)?;
                }
                let count = usize::from(reader.u16()?);
                Image::Composite(Components {
                    data: reader.bytes(4 * count)?,
                })
            }
            _ => {
                let length = reader.u32()? as usize;
                Image::Png(reader.bytes(length)?)
            }
        };
        Ok(Glyph { metrics, image })
    }
}

/// The bytes a bitmap of `metrics`' size takes at `depth` bits per pixel.
/// O(1).
fn bitmap_bytes(metrics: &Metrics, depth: u8, bit_aligned: bool) -> Result<usize> {
    if !matches!(depth, 1 | 2 | 4 | 8) {
        return Err(Error::Unsupported("EBDT bit depth"));
    }
    let (width, height) = (usize::from(metrics.width), usize::from(metrics.height));
    let depth = usize::from(depth);
    Ok(if bit_aligned {
        (width * height * depth).div_ceil(8)
    } else {
        (width * depth).div_ceil(8) * height
    })
}

/// Writes a bitmap image of `width` × `height` pixels at `depth` bits per
/// pixel, as [`Image::Bitmap`] stores it, into `out` as 8-bit coverage, a
/// value v of d bits becoming v × 255 / (2ᵈ − 1): 1 bits are ink. `data`
/// holds at least the bytes the size needs, as [`Ebdt::glyph`] checks.
/// O(width × height).
pub fn coverage(
    data: &[u8],
    bit_aligned: bool,
    width: usize,
    height: usize,
    depth: u8,
    out: &mut [u8],
) {
    let depth = usize::from(depth);
    let maximum = (1u32 << depth) - 1;
    let row_bits = if bit_aligned {
        width * depth
    } else {
        (width * depth).div_ceil(8) * 8
    };
    for y in 0..height {
        for x in 0..width {
            let bit = y * row_bits + x * depth;
            let byte = u32::from(data[bit / 8]);
            // A pixel never spans bytes: depths divide 8.
            let value = (byte >> (8 - depth - bit % 8)) & maximum;
            out[y * width + x] = (value * 255 / maximum) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::eblc::Bearing;
    use crate::tables::tests::Bytes;

    fn strike(depth: u8, vertical: bool) -> Strike {
        let mut table = Bytes::default();
        let flags = if vertical { 2 } else { 1 };
        table
            .u16(2)
            .u16(0)
            .u32(1)
            .u32(56)
            .u32(0)
            .u32(0)
            .u32(0)
            .bytes(&[0; 24])
            .u16(0)
            .u16(0)
            .u8(9)
            .u8(9)
            .u8(depth)
            .u8(flags);
        super::super::eblc::Eblc::parse(&table.0)
            .unwrap()
            .strike(0)
            .unwrap()
    }

    fn location(format: u16, data: &[u8], metrics: Option<Metrics>) -> (Vec<u8>, Location) {
        let mut table = vec![0, 2, 0, 0];
        let offset = table.len();
        table.extend_from_slice(data);
        (
            table,
            Location {
                image_format: format,
                offset,
                length: data.len(),
                metrics,
            },
        )
    }

    fn read(
        strike: &Strike,
        format: u16,
        data: &[u8],
        metrics: Option<Metrics>,
    ) -> Result<Glyph<'static>> {
        let (table, location) = location(format, data, metrics);
        let table: &'static [u8] = Vec::leak(table);
        Ebdt::parse(table)?.glyph(strike, &location)
    }

    fn small(width: u8, height: u8) -> Metrics {
        Metrics {
            width,
            height,
            horizontal: Some(Bearing {
                x: 1,
                y: -2,
                advance: 7,
            }),
            vertical: None,
        }
    }

    #[test]
    fn reads_each_image_format() {
        let one = strike(1, false);
        // 3 × 2, byte-aligned: two rows of one byte each.
        let glyph = read(&one, 1, &[2, 3, 1, 0xfe, 7, 0xa0, 0x40], None).unwrap();
        assert_eq!(glyph.metrics, small(3, 2));
        assert_eq!(
            glyph.image,
            Image::Bitmap {
                data: &[0xa0, 0x40],
                bit_aligned: false
            }
        );
        let mut out = [0; 6];
        coverage(&[0xa0, 0x40], false, 3, 2, 1, &mut out);
        assert_eq!(out, [255, 0, 255, 0, 255, 0]);
        // Bit-aligned: the second row continues the first's byte.
        coverage(&[0b1010_1000], true, 3, 2, 1, &mut out);
        assert_eq!(out, [255, 0, 255, 0, 255, 0]);
        // Bit-aligned rows across a byte boundary: 5 pixels of 1 bit, then
        // 3 of 2 bits.
        let mut five = [0; 10];
        coverage(&[0b1011_0011, 0b0100_0000], true, 5, 2, 1, &mut five);
        assert_eq!(five, [255, 0, 255, 255, 0, 0, 255, 255, 0, 255]);
        coverage(&[0b1101_1000, 0b0111_0000], true, 3, 2, 2, &mut out);
        assert_eq!(out, [255, 85, 170, 0, 85, 255]);
        let glyph = read(&one, 2, &[2, 3, 1, 0xfe, 7, 0xa8], None).unwrap();
        assert_eq!(
            glyph.image,
            Image::Bitmap {
                data: &[0xa8],
                bit_aligned: true
            }
        );
        // Too short for its rows.
        assert_eq!(
            read(&one, 1, &[2, 3, 1, 0xfe, 7, 0xa0], None),
            Err(TRUNCATED)
        );
        // Vertical small metrics.
        let vertical = read(&strike(1, true), 1, &[1, 1, 1, 0xfe, 7, 0x80], None).unwrap();
        assert_eq!(vertical.metrics.horizontal, None);
        assert!(vertical.metrics.vertical.is_some());
        // Format 5 takes the index's metrics, and needs them.
        let two = strike(2, false);
        assert_eq!(
            read(&two, 5, &[0b1101_1000], Some(small(3, 1)))
                .unwrap()
                .image,
            Image::Bitmap {
                data: &[0b1101_1000],
                bit_aligned: true
            }
        );
        coverage(&[0b1101_1000], true, 3, 1, 2, &mut out);
        assert_eq!(out[..3], [255, 85, 170]);
        assert_eq!(
            read(&two, 5, &[0], None),
            Err(Error::Malformed("no index metrics"))
        );
        // Formats 6 and 7: big metrics, 4 and 8 bits deep.
        let big = [1, 2, 0, 1, 2, 0, 0, 2];
        let mut data = big.to_vec();
        data.push(0xf1);
        let glyph = read(&strike(4, false), 6, &data, None).unwrap();
        assert_eq!(glyph.metrics.width, 2);
        assert_eq!(glyph.metrics.vertical.unwrap().advance, 2);
        coverage(&[0xf1], false, 2, 1, 4, &mut out);
        assert_eq!(out[..2], [255, 17]);
        data.push(0x80);
        let glyph = read(&strike(8, false), 7, &data, None).unwrap();
        assert_eq!(
            glyph.image,
            Image::Bitmap {
                data: &[0xf1, 0x80],
                bit_aligned: true
            }
        );
        assert_eq!(
            read(&strike(3, false), 7, &data, None),
            Err(Error::Unsupported("EBDT bit depth"))
        );
    }

    #[test]
    fn reads_composites_and_png_data() {
        let one = strike(1, false);
        // Format 8: small metrics, a pad byte, and two components.
        let data = [4, 4, 0, 4, 5, 0, 0, 2, 0, 7, 1, 2, 0, 9, 0xff, 0];
        let glyph = read(&one, 8, &data, None).unwrap();
        let Image::Composite(components) = glyph.image else {
            panic!("a composite");
        };
        assert_eq!(
            components.iter().collect::<Vec<_>>(),
            [
                Component {
                    glyph: 7,
                    x: 1,
                    y: 2
                },
                Component {
                    glyph: 9,
                    x: -1,
                    y: 0
                }
            ]
        );
        assert_eq!(read(&one, 8, &data[..15], None), Err(TRUNCATED));
        // Format 9: big metrics, no pad.
        let data = [4, 4, 0, 4, 5, 0, 0, 5, 0, 1, 0, 3, 0, 0];
        let Image::Composite(components) = read(&one, 9, &data, None).unwrap().image else {
            panic!("a composite");
        };
        assert_eq!(components.len(), 1);
        // Formats 17, 18, and 19.
        let color = strike(32, false);
        let glyph = read(
            &color,
            17,
            &[2, 3, 1, 0xfe, 7, 0, 0, 0, 2, 0xaa, 0xbb, 0],
            None,
        )
        .unwrap();
        assert_eq!(glyph.image, Image::Png(&[0xaa, 0xbb]));
        assert_eq!(glyph.metrics, small(3, 2));
        let glyph = read(&color, 18, &[1, 2, 0, 1, 2, 0, 0, 2, 0, 0, 0, 1, 5], None).unwrap();
        assert_eq!(glyph.image, Image::Png(&[5]));
        let glyph = read(&color, 19, &[0, 0, 0, 1, 6], Some(small(3, 2))).unwrap();
        assert_eq!(glyph.image, Image::Png(&[6]));
        // A data length past the glyph's data.
        assert_eq!(
            read(&color, 19, &[0, 0, 0, 2, 6], Some(small(3, 2))),
            Err(TRUNCATED)
        );
        assert_eq!(
            read(&color, 4, &[0; 8], None),
            Err(Error::Unsupported("EBDT image format"))
        );
        // A location past the table.
        let (table, mut location) = location(17, &[0; 4], None);
        location.offset = usize::MAX;
        assert_eq!(
            Ebdt::parse(&table).unwrap().glyph(&color, &location),
            Err(TRUNCATED)
        );
        assert!(Ebdt::parse(&[0, 1, 0, 0]).is_err());
    }
}

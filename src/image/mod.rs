//! Decoders of the bitmaps fonts and SVG documents embed
//! (`docs/codecs.md`): PNG and JPEG.
//!
//! Each format's `size` reads an image's dimensions and `decode` writes the
//! [`Part`] of it the caller asks for, reduced or not, into the
//! caller's buffer of its [`Size::bytes`], as RGBA8 in the [`Form`] the
//! caller picks. The decoders hold a few rows of the image beside that, so
//! its own size sets no memory. Every input is untrusted: an image wider or
//! taller than [`MAX_SOURCE_SIDE`], or whose decoding would pass the
//! [`Work`] the caller allows, fails with [`Error::LimitExceeded`], and a
//! corrupt one with [`Error::Corrupt`], failing only its own decode.

pub mod color;
pub mod jpeg;
mod lanes;
pub mod part;
pub(crate) mod pixels;
pub mod png;

use std::fmt;

use part::Part;

/// The widest and tallest image a glyph or a picture becomes: 4.096 pixels,
/// the size every Vulkan device can sample as a texture.
pub const MAX_DIMENSION: u32 = 4096;

/// The widest and tallest image the decoders read: 65.535 pixels, the most
/// a JPEG's header can hold.
pub const MAX_SOURCE_SIDE: u32 = 65_535;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    /// The bytes of its RGBA8 pixels.
    pub fn bytes(self) -> usize {
        self.width as usize * self.height as usize * 4
    }
}

/// The most work the images of one glyph's draw, those a bitmap glyph
/// tries or an SVG glyph embeds, may take together: 3 × 2²⁵ units, at most
/// about 7,3 × 10⁹ instructions but in PNGs of a few pixels across. An 8-bit
/// PNG with alpha of 3.840 × 2.160 pixels fits up to about 1,9 bytes a
/// pixel, and a JPEG of 4.096 × 4.096 up to 0,7; every 8-bit 1.000 × 1.000
/// PNG, the largest Fontself asks of a bitmap SVG font's glyphs, takes at
/// most a sixth of it.
pub const MAX_WORK: u64 = 3 << 25;

/// [`MAX_WORK`] for a standalone SVG document's draw, whose image files take
/// `bytes`: 2²⁹ units, which decode an 8-bit PNG of 50 million pixels, not
/// interlaced, however flat, and 64 for each byte, so that as many
/// photographs draw as the document holds: a JPEG of 2 to 8 pixels a byte
/// takes 9 to 25 units a byte, or 18 to 62 in full colour and the 14 blocks
/// for every 64 pixels of `cjpeg -progressive`. O(1).
pub fn document_work(bytes: usize) -> u64 {
    (1 << 29) + 64 * bytes as u64
}

/// The work of reading and decoding images, counted before it is done, and
/// kept within a limit. Of every image measured a unit retires at most
/// about 72 instructions, whatever the image's format, content, and size,
/// but up to 107 of a PNG one pixel wide:
///
/// | Part | Units | Instructions |
/// |---|---|---|
/// | An image tried | 256 | |
/// | A byte of PNG data ([`read_work`]) | 1 | 10 to 26 |
/// | A byte of JPEG data ([`read_work`]) | 4 | 5 to 190, in marker segments; about 320 as the bits of dense coefficients |
/// | A byte of a PNG's filtered rows | 2 | 58 to 65 by the Paeth filter, and up to 97 more to inflate as a literal |
/// | A pixel of a PNG | 2 | 15 to 110, and 95 more to convert through a `cHRM` matrix |
/// | A PNG's deflate block of Huffman codes | 1.024 | 160 to 28.000 |
/// | A PNG's conversion by `gAMA` or `cHRM` | 1.024 | 68.000 for its tables, and 25.000 more for a palette |
/// | A pixel of a JPEG, padded to whole MCUs | 2 | 3 to 25 |
/// | A block a JPEG's scans code | 24 | 170 to 280, and its bits |
#[derive(Clone, Copy, Debug)]
pub struct Work {
    spent: u64,
    limit: u64,
}

impl Work {
    pub const fn new(limit: u64) -> Work {
        Work { spent: 0, limit }
    }

    /// The units spent so far.
    pub fn spent(&self) -> u64 {
        self.spent
    }

    /// The units left before the limit.
    pub fn left(&self) -> u64 {
        self.limit - self.spent
    }

    /// Spends `units`, or none of them and fails when they pass the limit.
    /// O(1).
    pub fn charge(&mut self, units: u64) -> Result<(), Error> {
        if units > self.left() {
            return Err(Error::LimitExceeded);
        }
        self.spent += units;
        Ok(())
    }

    /// Keeps `units` of those left for work after the next, until
    /// [`Work::release`] gives them back. O(1).
    pub fn reserve(&mut self, units: u64) {
        self.limit -= units;
    }

    /// Gives back `units` reserved. O(1).
    pub fn release(&mut self, units: u64) {
        self.limit += units;
    }
}

/// The work of reading `bytes` of image data, a JPEG's when `jpeg`, whether
/// it then decodes or not, which a caller charges before it reads the
/// size: 256 to set up, and what walking each byte takes ([`Work`]). O(1).
pub fn read_work(bytes: usize, jpeg: bool) -> u64 {
    256 + bytes as u64 * if jpeg { 4 } else { 1 }
}

/// An encoded image whose format is known, its header read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    /// Whether it is a JPEG, or else a PNG.
    jpeg: bool,
    size: Size,
    data: Box<[u8]>,
}

impl Encoded {
    /// The JPEG, when `jpeg`, or else the PNG that `data` holds, `None` when
    /// its header does not give a size within the limits. O(n) for n bytes.
    pub fn new(data: Vec<u8>, jpeg: bool) -> Option<Encoded> {
        let size = if jpeg {
            jpeg::size(&data)
        } else {
            png::size(&data)
        };
        Some(Encoded {
            jpeg,
            size: size.ok()?,
            data: data.into_boxed_slice(),
        })
    }

    /// The image's size, as its header declares it.
    pub fn size(&self) -> Size {
        self.size
    }

    /// The bytes of its data. O(1).
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// The pixels of `part` of it, in [`Form::Straight`], `None` when it
    /// fails or passes a limit, `work`'s among them, which it charges for
    /// reading and decoding it. O(b + p + k) for its b bytes, p pixels, and
    /// the k blocks a JPEG's scans code.
    pub fn decode(&self, part: &Part, work: &mut Work) -> Option<Vec<u8>> {
        work.charge(read_work(self.data.len(), self.jpeg)).ok()?;
        let mut pixels = vec![0; part.size.bytes()];
        let decoded = if self.jpeg {
            jpeg::decode(&self.data, part, Form::Straight, work, &mut pixels)
        } else {
            png::decode(&self.data, part, Form::Straight, work, &mut pixels)
        };
        decoded.ok()?;
        Some(pixels)
    }
}

/// The two RGBA8 forms a decoder writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// For textures: color premultiplied in linear light and then
    /// sRGB-encoded, `encode(decode(c) × a)`, with linear alpha, so
    /// sampling through an `_SRGB` format yields linear premultiplied color.
    Texture,
    /// For glyph's paint pipeline: straight sRGB-encoded color with alpha.
    Straight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The data breaks its format, for the stated reason.
    Corrupt(&'static str),
    /// The data uses a feature the decoder does not implement.
    Unsupported(&'static str),
    /// The image is larger than the untrusted-input limits allow.
    LimitExceeded,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Corrupt(reason) => write!(f, "corrupt image: {reason}"),
            Error::Unsupported(feature) => write!(f, "unsupported image: {feature}"),
            Error::LimitExceeded => f.write_str("image larger than the limits allow"),
        }
    }
}

impl std::error::Error for Error {}

/// Checks an image's own dimensions. O(1).
fn check_size(width: u32, height: u32) -> Result<Size, Error> {
    if width == 0 || height == 0 {
        return Err(Error::Corrupt("empty image"));
    }
    if width > MAX_SOURCE_SIDE || height > MAX_SOURCE_SIDE {
        return Err(Error::LimitExceeded);
    }
    Ok(Size { width, height })
}

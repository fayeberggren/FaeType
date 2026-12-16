//! Decoders of the bitmaps fonts and SVG documents embed
//! (`docs/codecs.md`): PNG and JPEG.
//!
//! Each format's `size` reads an image's dimensions and `decode` writes its
//! pixels into the caller's buffer of [`Size::bytes`], never allocating
//! output on its own, as RGBA8 in the [`Form`] the caller picks. Every
//! input is untrusted: an image wider or taller than [`MAX_DIMENSION`]
//! fails with [`Error::LimitExceeded`], and a corrupt one with
//! [`Error::Corrupt`], failing only its own decode.

pub mod color;
pub mod jpeg;
pub mod png;

use std::fmt;

/// The widest and tallest image the decoders accept: 4.096 pixels, the
/// size every Vulkan device can sample as a texture.
pub const MAX_DIMENSION: u32 = 4096;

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

/// The work of reading `bytes` of image data, whether it then decodes or
/// not, in the units [`decode_work`] counts: 256 for its set-up, and one
/// for each byte, which its walks pass over. O(1).
pub fn read_work(bytes: usize) -> u64 {
    256 + bytes as u64
}

/// The work decoding `data`, a JPEG when `jpeg` and else a PNG, whose
/// header declares `size`, takes beyond [`read_work`]: a unit for each
/// pixel its decoder fills, a JPEG's padded to whole MCUs, and 4 for each
/// block each of a JPEG's scans codes ([`jpeg::extent`]), so at most 4 a
/// padded pixel, and none for a JPEG whose scans pass its limits, which
/// [`jpeg::decode`] refuses before decoding. With [`read_work`]'s, a unit
/// retires at most about 670 instructions of every input measured, the
/// most in a PNG whose `cHRM` primaries convert through a matrix, and else
/// at most about 600. O(bytes) for a JPEG, whose markers it walks, else
/// O(1).
pub fn decode_work(data: &[u8], jpeg: bool, size: Size) -> u64 {
    if jpeg {
        jpeg::extent(data).map_or(0, |(pixels, blocks)| {
            pixels.saturating_add(blocks.saturating_mul(SCAN_BLOCK_WORK))
        })
    } else {
        u64::from(size.width) * u64::from(size.height)
    }
}

/// The units of [`decode_work`] for each block a JPEG scan codes. Of the
/// blocks measured, a sequential scan's, decoded and transformed, retires
/// 977 to 7.298 instructions (977 with the 2 bits of a lone DC
/// coefficient, 2.044 with the 5 that run every row of the transform,
/// 3.248 with the 27 that run every row and column, 7.298 with the 127 of
/// all 64 coefficients), and a progressive refinement scan's about 880.
/// With the bits that code it, which [`read_work`] counts a byte at a
/// time, none takes more than about 440 instructions a unit: 2.044 over
/// 4 + 5/8 units, 3.248 over 4 + 27/8, 7.298 over 4 + 127/8.
const SCAN_BLOCK_WORK: u64 = 4;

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

/// Checks dimensions against the limits.
fn check_size(width: u32, height: u32) -> Result<Size, Error> {
    if width == 0 || height == 0 {
        return Err(Error::Corrupt("empty image"));
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(Error::LimitExceeded);
    }
    Ok(Size { width, height })
}

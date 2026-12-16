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

/// The work decoding an image of `size` takes, in units of about 65 to
/// 440 instructions: one for each pixel, and a 16th more for each of a
/// JPEG's `scans` ([`jpeg::scans`]; 0 for a PNG), each of which passes
/// over every block it covers. O(1).
pub fn decode_work(size: Size, scans: usize) -> u64 {
    let pixels = u64::from(size.width) * u64::from(size.height);
    pixels.saturating_add(pixels.saturating_mul(scans as u64) / 16)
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

//! Decoders of the compressed data fonts and SVG documents carry
//! (`docs/codecs.md`): DEFLATE with its zlib and gzip wrappers, and
//! Brotli; CRC-32 and Adler-32, which those formats check; and SHA-256.
//!
//! [`Inflate`] and [`Brotli`] decode over caller-provided buffers: each
//! `decompress(input, output)` call takes the next input bytes and the free
//! output space, never allocates output, and reports in [`Progress`] what
//! it consumed and produced. A [`Limits`] value caps the total output and
//! the history window kept between calls, so a decompression bomb ends
//! with [`Error::LimitExceeded`] instead of exhausting memory. Every input
//! is untrusted: malformed data ends with [`Error::Corrupt`].

mod bits;
mod brotli;
mod checksum;
mod huffman;
mod inflate;
pub mod sha256;
mod window;

use std::fmt;

pub use brotli::Brotli;
pub use checksum::{adler32, crc32};
pub use inflate::Inflate;

/// What one `decompress` call did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    /// Input bytes used; the caller passes the rest again.
    pub consumed: usize,
    /// Output bytes produced, from the start of the output given; up to 14
    /// after them may be written too.
    pub produced: usize,
    /// The stream ended; later calls produce nothing.
    pub done: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The stream breaks its format, for the stated reason.
    Corrupt(&'static str),
    /// The stream would produce more output, or keep a larger window, than
    /// the limits allow.
    LimitExceeded,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Corrupt(reason) => write!(f, "corrupt stream: {reason}"),
            Error::LimitExceeded => f.write_str("decompression limit exceeded"),
        }
    }
}

impl std::error::Error for Error {}

/// Caps on what one stream may cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The most bytes the stream may produce in all.
    pub output: u64,
    /// The most history, in bytes, the decoder may keep between calls for
    /// later matches to reach.
    pub window: usize,
    /// The most Huffman-coded blocks, fixed or dynamic, a DEFLATE stream
    /// may begin; a Brotli stream has none. Building a block's code tables
    /// takes up to about 45.000 instructions, however little it holds, so
    /// empty blocks cost far more than their bytes.
    pub blocks: u64,
}

impl Limits {
    /// WOFF and WOFF2 tables: 256 MiB of output, above the largest system
    /// fonts' sfnt size, and RFC 7932's largest Brotli window, 16 MiB.
    pub const FONT: Limits = Limits {
        output: 256 << 20,
        window: 16 << 20,
        blocks: u64::MAX,
    };

    /// A gzip-compressed SVG-in-OpenType document: 16 MiB, the most of one
    /// that is not compressed too.
    pub const SVG: Limits = Limits {
        output: 16 << 20,
        window: 32 << 10,
        blocks: u64::MAX,
    };
}

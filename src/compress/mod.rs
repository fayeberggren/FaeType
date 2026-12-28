//! Codecs of the compressed data fonts and SVG documents carry
//! (`docs/codecs.md`): DEFLATE with its zlib and gzip wrappers, and
//! Brotli; CRC-32 and Adler-32, which those formats check; and SHA-256.
//!
//! [`to_zlib`] and [`to_brotli`] compress, for the font files that
//! [`container`](crate::container) writes.
//!
//! [`Inflate`] and [`Brotli`] decode over caller-provided buffers and never
//! allocate output. `Inflate` is given the whole stream and fills a buffer
//! that keeps the output before it. Each [`Brotli::decompress`] call takes the
//! next input bytes and the free output space, and reports in [`Progress`]
//! what it consumed and produced. A [`Limits`] value caps what a stream may
//! cost, so a decompression bomb ends with [`Error::LimitExceeded`] instead of
//! exhausting memory. Every input is untrusted: malformed data ends with
//! [`Error::Corrupt`].

mod bits;
mod brotli;
mod checksum;
mod deflate;
mod entropy;
mod huffman;
mod inflate;
mod input;
mod matches;
pub mod sha256;
mod window;

use std::fmt;

pub use brotli::{Brotli, to_brotli};
pub use checksum::{adler32, crc32};
pub use deflate::to_zlib;
pub use inflate::{Inflate, WINDOW};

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
    /// The stream would produce more output, keep a larger window, or take
    /// more work than the limits allow.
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
    /// The most history, in bytes, [`Brotli`] may keep between calls for later
    /// matches to reach.
    pub window: usize,
    /// The most work a few of the stream's bits, or none, may ask for. A
    /// unit retires at most about 98 instructions:
    ///
    /// | Part | Units |
    /// |---|---|
    /// | A DEFLATE block of Huffman codes, fixed or dynamic | [`BLOCK_WORK`] |
    /// | A Brotli prefix code | 64, and 1 for each symbol of its alphabet |
    /// | A value of a context map of more than one tree | 2 |
    /// | A command read from no bits | 4 |
    /// | A literal read from no bits, of several codes or block types | 1 |
    pub work: u64,
}

/// The [`Limits::work`] of a DEFLATE block of Huffman codes.
pub const BLOCK_WORK: u64 = 1 << 10;

impl Limits {
    /// The most bytes of a decoded font: 256 MiB, above the largest system
    /// fonts.
    pub const MAX_FONT: u64 = 256 << 20;

    /// The tables of a WOFF or WOFF2 file of `length` bytes together, more
    /// than four times what any real font measured takes: 16 MiB of output
    /// and 64 bytes for each of the file's, up to [`Limits::MAX_FONT`]; 2¹⁹
    /// units of work and 4 for each byte; and RFC 7932's largest window.
    pub fn font(length: usize) -> Limits {
        Limits {
            output: Limits::MAX_FONT.min((16 << 20) + 64 * length as u64),
            window: 16 << 20,
            work: (1 << 19) + 4 * length as u64,
        }
    }

    /// A gzip-compressed SVG-in-OpenType document: 32 MiB, the most of one
    /// that is not compressed too, and a block for each 2 KiB of it. zlib's
    /// default is one for each 16.383 literals and matches.
    pub const SVG: Limits = Limits {
        output: 32 << 20,
        window: 32 << 10,
        work: (16 << 10) * BLOCK_WORK,
    };
}

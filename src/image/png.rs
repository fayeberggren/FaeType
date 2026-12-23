//! PNG (the W3C's third edition): every color type and bit depth, Adam7
//! interlacing, `tRNS`, and the static image of an APNG.
//!
//! Color comes from `cICP` when it names sRGB exactly (BT.709 primaries,
//! the sRGB transfer, matrix coefficients 0, and full range), any other
//! `cICP` being ignored, else from `sRGB`, else from `gAMA` and `cHRM`, as
//! the third edition ranks them; `iCCP` is ignored. Samples round to 8
//! bits first, 16-bit ones as libpng's `png_set_scale_16` does, then
//! convert. A chunk whose CRC fails is ignored when ancillary and fails
//! the image when critical, as libpng treats them.

use super::color::{Conversion, chromaticity_matrix, to_texture};
use super::{DEFLATE_BLOCK_WORK, Error, Form, Size, Work, check_size};
use crate::compress::{self, Inflate, Limits, crc32};

#[cfg(test)]
mod tests;

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];

/// Adam7's passes: first column and row, then column and row steps.
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

#[derive(Clone, Copy, Debug)]
struct Header {
    width: usize,
    height: usize,
    depth: u8,
    color_type: u8,
    interlaced: bool,
}

impl Header {
    fn channels(&self) -> usize {
        match self.color_type {
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 1,
        }
    }

    /// The bytes of a filtered row of `width` pixels, without its filter
    /// type byte.
    fn row_bytes(&self, width: usize) -> usize {
        (width * self.channels() * self.depth as usize).div_ceil(8)
    }

    /// The distance back to the corresponding byte of the previous pixel,
    /// at least 1, which the filters use.
    fn filter_distance(&self) -> usize {
        (self.channels() * self.depth as usize / 8).max(1)
    }

    /// Each pass's first column and row, steps, and size in pixels; one
    /// pass of the whole image when not interlaced. O(1).
    fn passes(&self) -> Vec<(usize, usize, usize, usize, usize, usize)> {
        if !self.interlaced {
            return vec![(0, 0, 1, 1, self.width, self.height)];
        }
        ADAM7
            .iter()
            .map(|&(x, y, dx, dy)| {
                (
                    x,
                    y,
                    dx,
                    dy,
                    (self.width + dx - 1 - x) / dx,
                    (self.height + dy - 1 - y) / dy,
                )
            })
            .filter(|pass| self.width > pass.0 && self.height > pass.1)
            .collect()
    }

    /// The bytes the zlib stream holds: each row of each pass one filter
    /// byte and its filtered bytes. O(1).
    fn filtered_bytes(&self) -> usize {
        self.passes()
            .iter()
            .map(|&(_, _, _, _, width, height)| height * (1 + self.row_bytes(width)))
            .sum()
    }
}

/// A chunk: its type, data, and CRC, and where the next chunk starts.
struct Chunk<'a> {
    kind: [u8; 4],
    body: &'a [u8],
    crc: u32,
    next: usize,
}

impl Chunk<'_> {
    /// Whether its CRC matches. O(b) for its b bytes.
    fn valid(&self) -> bool {
        crc32(crc32(0, &self.kind), self.body) == self.crc
    }
}

/// The chunk at `at`, `None` at the end of `data`. O(1).
fn chunk(data: &[u8], at: usize) -> Result<Option<Chunk<'_>>, Error> {
    if at == data.len() {
        return Ok(None);
    }
    let field = |offset: usize| {
        data.get(offset..offset + 4)
            .ok_or(Error::Corrupt("truncated chunk"))
    };
    let length = u32::from_be_bytes(field(at)?.try_into().unwrap());
    if length > i32::MAX as u32 {
        return Err(Error::Corrupt("chunk length too large"));
    }
    let kind: [u8; 4] = field(at + 4)?.try_into().unwrap();
    let end = at + 8 + length as usize;
    let body = data
        .get(at + 8..end)
        .ok_or(Error::Corrupt("truncated chunk"))?;
    Ok(Some(Chunk {
        kind,
        body,
        crc: u32::from_be_bytes(field(end)?.try_into().unwrap()),
        next: end + 4,
    }))
}

/// The signature and `IHDR`. O(1).
fn header(data: &[u8]) -> Result<Header, Error> {
    if !data.starts_with(&SIGNATURE) {
        return Err(Error::Corrupt("not a PNG file"));
    }
    let chunk = chunk(data, 8)?.ok_or(Error::Corrupt("no IHDR"))?;
    let body = chunk.body;
    if &chunk.kind != b"IHDR" || body.len() != 13 {
        return Err(Error::Corrupt("no IHDR"));
    }
    if !chunk.valid() {
        return Err(Error::Corrupt("IHDR CRC mismatch"));
    }
    let width = u32::from_be_bytes(body[0..4].try_into().unwrap());
    let height = u32::from_be_bytes(body[4..8].try_into().unwrap());
    let (depth, color_type) = (body[8], body[9]);
    let valid_depth = match color_type {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        _ => false,
    };
    if !valid_depth || body[10] != 0 || body[11] != 0 || body[12] > 1 {
        return Err(Error::Corrupt("invalid IHDR"));
    }
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(Error::Corrupt("invalid IHDR"));
    }
    check_size(width, height)?;
    Ok(Header {
        width: width as usize,
        height: height as usize,
        depth,
        color_type,
        interlaced: body[12] == 1,
    })
}

/// The image's size, from its `IHDR`. O(1).
pub fn size(data: &[u8]) -> Result<Size, Error> {
    let header = header(data)?;
    Ok(Size {
        width: header.width as u32,
        height: header.height as u32,
    })
}

/// What the chunks before the image data say about its color.
#[derive(Default)]
struct Metadata<'a> {
    palette: Option<&'a [u8]>,
    transparency: Option<&'a [u8]>,
    gamma: Option<f64>,
    chromaticities: Option<[f64; 8]>,
    srgb: bool,
    cicp_srgb: bool,
}

/// The [`Work`] of each filtered byte, of each pixel, and of setting up
/// the conversion the color chunks ask for.
const FILTERED_WORK: u64 = 2;
const PIXEL_WORK: u64 = 2;
const CONVERSION_WORK: u64 = 1 << 10;

/// Decodes the image into `output`, at least [`Size::bytes`] long, as
/// `form` says, and returns its size, charging `work` for what it takes
/// beyond [`read_work`](super::read_work): its filtered bytes and pixels
/// before it inflates them, the deflate blocks it then reads, no more
/// than `work` has left for, and its color conversion's tables. O(compressed
/// bytes + pixels).
pub fn decode(data: &[u8], form: Form, work: &mut Work, output: &mut [u8]) -> Result<Size, Error> {
    let header = header(data)?;
    let size = Size {
        width: header.width as u32,
        height: header.height as u32,
    };
    assert!(output.len() >= size.bytes(), "the output holds the image");
    let output = &mut output[..size.bytes()];

    let mut metadata = Metadata::default();
    let mut image_data: Vec<&[u8]> = Vec::new();
    // Past the signature and IHDR.
    let mut at = 8 + 12 + 13;
    loop {
        let chunk = match chunk(data, at) {
            Ok(Some(chunk)) => chunk,
            Ok(None) => break,
            // A chunk cut off after the image data cannot change it.
            Err(_) if !image_data.is_empty() => break,
            Err(error) => return Err(error),
        };
        let Chunk { kind, body, .. } = chunk;
        at = chunk.next;
        let critical = kind[0].is_ascii_uppercase();
        if !chunk.valid() {
            if critical {
                return Err(Error::Corrupt("chunk CRC mismatch"));
            }
            continue;
        }
        if &kind == b"IDAT" {
            image_data.push(body);
            continue;
        }
        if !image_data.is_empty() {
            // The image data has ended; later chunks cannot change it.
            break;
        }
        match &kind {
            b"IHDR" => return Err(Error::Corrupt("IHDR repeated")),
            b"IEND" => break,
            b"PLTE" => {
                if metadata.palette.is_some() {
                    return Err(Error::Corrupt("PLTE repeated"));
                }
                let entries = body.len() / 3;
                if body.len() % 3 != 0 || entries == 0 || entries > 256 {
                    if header.color_type == 3 {
                        return Err(Error::Corrupt("invalid PLTE"));
                    }
                } else {
                    metadata.palette = Some(body);
                }
            }
            b"tRNS" => metadata.transparency = Some(body),
            b"gAMA" if body.len() == 4 => {
                let gamma = u32::from_be_bytes(body.try_into().unwrap());
                if gamma > 0 {
                    metadata.gamma = Some(f64::from(gamma) / 100_000.0);
                }
            }
            b"cHRM" if body.len() == 32 => {
                metadata.chromaticities = Some(std::array::from_fn(|i| {
                    f64::from(u32::from_be_bytes(
                        body[4 * i..4 * i + 4].try_into().unwrap(),
                    )) / 100_000.0
                }));
            }
            b"sRGB" if body.len() == 1 => metadata.srgb = true,
            b"cICP" if body.len() == 4 => metadata.cicp_srgb = body == [1, 13, 0, 1],
            _ if critical => {
                return Err(Error::Unsupported("unknown critical chunk"));
            }
            _ => {}
        }
    }
    if image_data.is_empty() {
        return Err(Error::Corrupt("no image data"));
    }
    if header.color_type == 3 && metadata.palette.is_none() {
        return Err(Error::Corrupt("no palette"));
    }

    let pixels = header.width as u64 * header.height as u64;
    work.charge(FILTERED_WORK * header.filtered_bytes() as u64 + PIXEL_WORK * pixels)?;
    let mut filtered = vec![0; header.filtered_bytes()];
    inflate(&image_data, work, &mut filtered)?;
    let conversion = color_conversion(&metadata, work)?;
    let palette = palette(&header, &metadata, conversion.as_ref());
    let transparency = transparency(&header, &metadata);
    let mut row = vec![0; header.width * 4];
    let mut start = 0;
    for (x0, y0, dx, dy, width, height) in header.passes() {
        let row_bytes = header.row_bytes(width);
        for y in 0..height {
            let (done, rest) = filtered[start..].split_at_mut(y * (1 + row_bytes));
            let previous = if y == 0 {
                None
            } else {
                Some(&done[done.len() - row_bytes..])
            };
            let (filter, current) = rest[..1 + row_bytes].split_first_mut().unwrap();
            unfilter(*filter, current, previous, header.filter_distance())?;
            let pixels = &mut row[..width * 4];
            expand(&header, current, pixels, &palette, transparency);
            if let Some(conversion) = &conversion {
                if header.color_type != 3 {
                    conversion.apply(pixels, header.color_type & 2 == 0);
                }
            }
            let target = 4 * (y0 + y * dy) * header.width;
            if dx == 1 {
                output[target..target + pixels.len()].copy_from_slice(pixels);
            } else {
                for (x, pixel) in pixels.chunks_exact(4).enumerate() {
                    let at = target + 4 * (x0 + x * dx);
                    output[at..at + 4].copy_from_slice(pixel);
                }
            }
        }
        start += height * (1 + row_bytes);
    }
    if form == Form::Texture {
        to_texture(output);
    }
    Ok(size)
}

/// Inflates the concatenated `IDAT` data into `filtered`, the bytes the
/// header implies, and no further, charging `work` for its Huffman-coded
/// blocks: a crop that rewrites the header alone leaves more, which libpng
/// ignores too. O(compressed bytes + filtered bytes).
fn inflate(chunks: &[&[u8]], work: &mut Work, filtered: &mut [u8]) -> Result<(), Error> {
    let joined: Vec<u8>;
    let stream = if let [only] = chunks {
        *only
    } else {
        joined = chunks.concat();
        &joined
    };
    let limits = Limits {
        // `filtered` bounds it.
        output: u64::MAX,
        window: 32 << 10,
        blocks: work.left() / DEFLATE_BLOCK_WORK,
    };
    let mut inflate = Inflate::zlib(limits);
    let progress = inflate.decompress(stream, filtered);
    work.charge(DEFLATE_BLOCK_WORK * inflate.blocks())?;
    let progress = progress.map_err(|error| match error {
        compress::Error::Corrupt(_) => Error::Corrupt("corrupt image data"),
        compress::Error::LimitExceeded => Error::LimitExceeded,
    })?;
    // Input left once `filtered` is full is surplus; a stream cut off
    // before its end leaves none.
    let surplus = progress.consumed < stream.len();
    if progress.produced == filtered.len() && (progress.done || surplus) {
        Ok(())
    } else {
        Err(Error::Corrupt("image data ends early"))
    }
}

/// The conversion to sRGB the color chunks ask for, charging `work` for
/// its tables, or `None` for sRGB. O(1).
fn color_conversion(metadata: &Metadata, work: &mut Work) -> Result<Option<Conversion>, Error> {
    if metadata.cicp_srgb || metadata.srgb {
        return Ok(None);
    }
    let matrix = metadata.chromaticities.and_then(|c| {
        chromaticity_matrix((c[0], c[1]), [(c[2], c[3]), (c[4], c[5]), (c[6], c[7])])
    });
    if metadata.gamma.is_none() && matrix.is_none() {
        return Ok(None);
    }
    work.charge(CONVERSION_WORK)?;
    Ok(Some(Conversion::new(metadata.gamma, matrix)))
}

/// The palette as converted RGBA8, its alpha from `tRNS`, for palette
/// images; entries past the palette are opaque black, as libpng's
/// zero-filled palette makes them. O(256).
fn palette(header: &Header, metadata: &Metadata, conversion: Option<&Conversion>) -> Vec<u8> {
    if header.color_type != 3 {
        return Vec::new();
    }
    let mut entries = vec![0; 256 * 4];
    let colors = metadata.palette.unwrap_or_default();
    let alphas = metadata
        .transparency
        .filter(|alphas| alphas.len() <= colors.len() / 3)
        .unwrap_or_default();
    for (index, entry) in entries.chunks_exact_mut(4).enumerate() {
        if let Some(rgb) = colors.get(3 * index..3 * index + 3) {
            entry[..3].copy_from_slice(rgb);
        }
        entry[3] = alphas.get(index).copied().unwrap_or(255);
    }
    if let Some(conversion) = conversion {
        conversion.apply(&mut entries, false);
    }
    entries
}

/// A `tRNS` chunk's transparent sample of a gray or truecolor image.
#[derive(Clone, Copy)]
enum Transparent {
    None,
    Gray(u16),
    Rgb([u16; 3]),
}

/// The transparent sample, from a `tRNS` chunk of the length the color
/// type gives it; palette alpha is the palette's.
fn transparency(header: &Header, metadata: &Metadata) -> Transparent {
    // Below 16 bits, decoders mask the sample to the bit depth, as the
    // PNG specification requires and libpng does.
    let mask = if header.depth < 16 {
        (1u16 << header.depth) - 1
    } else {
        u16::MAX
    };
    let sample =
        |bytes: &[u8], i: usize| u16::from_be_bytes([bytes[2 * i], bytes[2 * i + 1]]) & mask;
    match (header.color_type, metadata.transparency) {
        (0, Some(bytes)) if bytes.len() == 2 => Transparent::Gray(sample(bytes, 0)),
        (2, Some(bytes)) if bytes.len() == 6 => {
            Transparent::Rgb([0, 1, 2].map(|i| sample(bytes, i)))
        }
        _ => Transparent::None,
    }
}

/// A 16-bit sample rounded to 8 bits as libpng's `png_set_scale_16` does:
/// the nearest of V × 255 ÷ 65.535.
#[inline]
fn scale_16(sample: u16) -> u8 {
    ((u32::from(sample) + 128) / 257) as u8
}

/// Expands one unfiltered row into straight RGBA8 pixels. O(width).
fn expand(
    header: &Header,
    row: &[u8],
    pixels: &mut [u8],
    palette: &[u8],
    transparent: Transparent,
) {
    let opaque_unless = |transparent: bool| if transparent { 0 } else { 255 };
    let sample16 = |i: usize| u16::from_be_bytes([row[2 * i], row[2 * i + 1]]);
    let pixels = pixels.chunks_exact_mut(4).enumerate();
    match (header.color_type, header.depth) {
        (0 | 3, 1 | 2 | 4) => {
            let depth = header.depth as usize;
            let per_byte = 8 / depth;
            let mask = (1u16 << depth) - 1;
            for (x, pixel) in pixels {
                let shift = 8 - depth * (x % per_byte + 1);
                let sample = u16::from(row[x / per_byte] >> shift) & mask;
                if header.color_type == 3 {
                    pixel.copy_from_slice(&palette[4 * sample as usize..4 * sample as usize + 4]);
                } else {
                    let value = (sample * (255 / mask)) as u8;
                    let alpha =
                        opaque_unless(matches!(transparent, Transparent::Gray(t) if t == sample));
                    pixel.copy_from_slice(&[value, value, value, alpha]);
                }
            }
        }
        (3, _) => {
            for (x, pixel) in pixels {
                let index = row[x] as usize;
                pixel.copy_from_slice(&palette[4 * index..4 * index + 4]);
            }
        }
        (0, 8) => {
            for (x, pixel) in pixels {
                let value = row[x];
                let alpha = opaque_unless(
                    matches!(transparent, Transparent::Gray(t) if t == u16::from(value)),
                );
                pixel.copy_from_slice(&[value, value, value, alpha]);
            }
        }
        (0, _) => {
            for (x, pixel) in pixels {
                let sample = sample16(x);
                let value = scale_16(sample);
                let alpha =
                    opaque_unless(matches!(transparent, Transparent::Gray(t) if t == sample));
                pixel.copy_from_slice(&[value, value, value, alpha]);
            }
        }
        (2, 8) => {
            for (x, pixel) in pixels {
                let rgb = &row[3 * x..3 * x + 3];
                let key = [0, 1, 2].map(|i| u16::from(rgb[i]));
                let alpha = opaque_unless(matches!(transparent, Transparent::Rgb(t) if t == key));
                pixel.copy_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
            }
        }
        (2, _) => {
            for (x, pixel) in pixels {
                let key = [0, 1, 2].map(|i| sample16(3 * x + i));
                let alpha = opaque_unless(matches!(transparent, Transparent::Rgb(t) if t == key));
                pixel.copy_from_slice(&[
                    scale_16(key[0]),
                    scale_16(key[1]),
                    scale_16(key[2]),
                    alpha,
                ]);
            }
        }
        (4, 8) => {
            for (x, pixel) in pixels {
                let (value, alpha) = (row[2 * x], row[2 * x + 1]);
                pixel.copy_from_slice(&[value, value, value, alpha]);
            }
        }
        (4, _) => {
            for (x, pixel) in pixels {
                let value = scale_16(sample16(2 * x));
                pixel.copy_from_slice(&[value, value, value, scale_16(sample16(2 * x + 1))]);
            }
        }
        (_, 8) => {
            for (x, pixel) in pixels {
                pixel.copy_from_slice(&row[4 * x..4 * x + 4]);
            }
        }
        _ => {
            for (x, pixel) in pixels {
                for (i, channel) in pixel.iter_mut().enumerate() {
                    *channel = scale_16(sample16(4 * x + i));
                }
            }
        }
    }
}

/// Undoes a row's filter in place, given the previous row of its pass and
/// the byte distance to the previous pixel. O(row bytes).
fn unfilter(
    filter: u8,
    row: &mut [u8],
    previous: Option<&[u8]>,
    distance: usize,
) -> Result<(), Error> {
    let up = |i: usize| previous.map_or(0, |previous| previous[i]);
    match filter {
        0 => {}
        1 => {
            for i in distance..row.len() {
                row[i] = row[i].wrapping_add(row[i - distance]);
            }
        }
        2 => {
            if let Some(previous) = previous {
                for (byte, &above) in row.iter_mut().zip(previous) {
                    *byte = byte.wrapping_add(above);
                }
            }
        }
        3 => {
            for i in 0..row.len() {
                let left = if i >= distance { row[i - distance] } else { 0 };
                row[i] = row[i].wrapping_add(((u16::from(left) + u16::from(up(i))) / 2) as u8);
            }
        }
        4 => {
            for i in 0..row.len() {
                let (left, upper_left) = if i >= distance {
                    (row[i - distance], up(i - distance))
                } else {
                    (0, 0)
                };
                row[i] = row[i].wrapping_add(paeth(left, up(i), upper_left));
            }
        }
        _ => return Err(Error::Corrupt("invalid filter type")),
    }
    Ok(())
}

/// The Paeth predictor: whichever of left, above, and upper left is
/// nearest their gradient estimate, preferring them in that order.
#[inline]
fn paeth(left: u8, above: u8, upper_left: u8) -> u8 {
    let (a, b, c) = (i16::from(left), i16::from(above), i16::from(upper_left));
    let estimate = a + b - c;
    let (pa, pb, pc) = (
        (estimate - a).abs(),
        (estimate - b).abs(),
        (estimate - c).abs(),
    );
    if pa <= pb && pa <= pc {
        left
    } else if pb <= pc {
        above
    } else {
        upper_left
    }
}

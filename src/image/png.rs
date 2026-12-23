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
use super::part::{Part, Rows};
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

/// A pass: its first column and row, column and row steps, and size in
/// pixels.
type Pass = (usize, usize, usize, usize, usize, usize);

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

    /// Its passes, one of the whole image when not interlaced. O(1).
    fn passes(&self) -> Vec<Pass> {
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

/// Decodes `part` of the image into `output`, at least its [`Size::bytes`]
/// long, as `form` says, and returns the image's size, charging `work` for
/// what it takes beyond [`read_work`](super::read_work): its filtered bytes
/// and pixels before it inflates them, the deflate blocks it then reads, no
/// more than `work` has left for, and its color conversion's tables. It
/// holds 64 KiB of rows, or two where those take more, and of an interlaced
/// image as much for each pass. O(compressed bytes + pixels).
pub fn decode(
    data: &[u8],
    part: &Part,
    form: Form,
    work: &mut Work,
    output: &mut [u8],
) -> Result<Size, Error> {
    let header = header(data)?;
    let size = Size {
        width: header.width as u32,
        height: header.height as u32,
    };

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

    // Every pass but the last inflates twice: to find where the next starts,
    // and to give its rows.
    let passes = header.passes();
    let row_bytes = |width| 1 + header.row_bytes(width);
    let filtered = |&(.., width, height): &Pass| height * row_bytes(width);
    let (last, before) = passes.split_last().expect("an image has a pass");
    let inflated = filtered(last) + 2 * before.iter().map(filtered).sum::<usize>();
    let pixels = header.width * header.height;
    work.charge(FILTERED_WORK * inflated as u64 + PIXEL_WORK * pixels as u64)?;
    let conversion = color_conversion(&metadata, work)?;
    let palette = palette(&header, &metadata, conversion.as_ref());
    let transparency = transparency(&header, &metadata);
    let mut streams = vec![Stream::new(&image_data)];
    for (i, pass) in before.iter().enumerate() {
        let mut next = streams[i].clone();
        next.skip(filtered(pass), work)?;
        streams.push(next);
    }
    let reader = |(&(.., width, height), stream): (&Pass, _)| {
        PassRows::new(stream, row_bytes(width), height)
    };
    let mut readers: Vec<PassRows> = passes.iter().zip(streams).map(reader).collect();
    let mut rows = Rows::new(*part, header.height, output);
    let mut row = vec![0; header.width * 4];
    let mut own = vec![0; header.width * 4];
    for y in 0..header.height {
        for (&(x0, y0, dx, dy, width, _), reader) in passes.iter().zip(&mut readers) {
            if y % dy != y0 {
                continue;
            }
            let filtered = reader.next(header.filter_distance(), work)?;
            let pixels = if dx == 1 { &mut row } else { &mut own };
            let pixels = &mut pixels[..width * 4];
            expand(&header, filtered, pixels, &palette, transparency);
            if let Some(conversion) = &conversion {
                if header.color_type != 3 {
                    conversion.apply(pixels, header.color_type & 2 == 0);
                }
            }
            if dx != 1 {
                let places = row.chunks_exact_mut(4).skip(x0).step_by(dx);
                for (place, pixel) in places.zip(own.chunks_exact(4)) {
                    place.copy_from_slice(pixel);
                }
            }
        }
        rows.push(&row);
    }
    if form == Form::Texture {
        to_texture(&mut output[..part.size.bytes()]);
    }
    Ok(size)
}

/// The image data, inflated as it is asked for.
#[derive(Clone)]
struct Stream<'a> {
    inflate: Inflate,
    /// The data left, by chunks, the first from `at` on.
    chunks: &'a [&'a [u8]],
    at: usize,
}

impl<'a> Stream<'a> {
    /// All the data in `chunks`. O(1).
    fn new(chunks: &'a [&'a [u8]]) -> Stream<'a> {
        let limits = Limits {
            // The header bounds it.
            output: u64::MAX,
            window: 32 << 10,
            blocks: 0,
        };
        Stream {
            inflate: Inflate::zlib(limits),
            chunks,
            at: 0,
        }
    }

    /// Passes by the next `bytes`. O(as for [`Self::fill`]).
    fn skip(&mut self, mut bytes: usize, work: &mut Work) -> Result<(), Error> {
        let mut passed = vec![0; bytes.min(HELD)];
        while bytes > 0 {
            let next = bytes.min(HELD);
            self.fill(&mut passed[..next], work)?;
            bytes -= next;
        }
        Ok(())
    }

    /// Inflates the next bytes into all of `output`, charging `work` for the
    /// Huffman-coded blocks begun, no more than it has left for. Data left
    /// after the last bytes is surplus, as a crop that rewrites the header
    /// alone leaves it, which libpng ignores too; a stream cut off before
    /// its end leaves none. O(compressed bytes + output).
    fn fill(&mut self, output: &mut [u8], work: &mut Work) -> Result<(), Error> {
        let mut filled = 0;
        while let Some((chunk, rest)) = self.chunks.split_first() {
            let begun = self.inflate.blocks();
            self.inflate.allow_blocks(work.left() / DEFLATE_BLOCK_WORK);
            let (input, output) = (&chunk[self.at..], &mut output[filled..]);
            let progress = self.inflate.decompress(input, output);
            work.charge(DEFLATE_BLOCK_WORK * (self.inflate.blocks() - begun))?;
            let progress = progress.map_err(|error| match error {
                compress::Error::Corrupt(_) => Error::Corrupt("corrupt image data"),
                compress::Error::LimitExceeded => Error::LimitExceeded,
            })?;
            let full = progress.produced == output.len();
            if full && (progress.done || progress.consumed < input.len()) {
                self.at += progress.consumed;
                return Ok(());
            }
            if progress.done {
                break;
            }
            filled += progress.produced;
            (self.chunks, self.at) = (rest, 0);
        }
        Err(Error::Corrupt("image data ends early"))
    }
}

/// The bytes of rows a pass inflates at a time, or one row where that takes
/// more.
const HELD: usize = 64 << 10;

/// The rows of one pass. Each pass of an interlaced image reads the image
/// data by itself, so that the image's rows come in order, each put together
/// from the passes that hold a part of it.
struct PassRows<'a> {
    stream: Stream<'a>,
    /// The bytes of a row, its filter type first, and those of the pass not
    /// yet inflated.
    row: usize,
    left: usize,
    /// The row before the next one, unfiltered, at `previous`, zeros above
    /// the first, and after it the rows inflated.
    buffer: Vec<u8>,
    previous: usize,
}

impl<'a> PassRows<'a> {
    /// The `height` rows of `row` bytes that `stream` gives next. O(1) for
    /// its zeroed memory.
    fn new(stream: Stream<'a>, row: usize, height: usize) -> PassRows<'a> {
        let held = (HELD / row).clamp(1, height);
        PassRows {
            stream,
            row,
            left: row * height,
            buffer: vec![0; (1 + held) * row],
            previous: held * row,
        }
    }

    /// The pass's next row, unfiltered, without its filter type;
    /// `distance` is [`Header::filter_distance`]. O(as for
    /// [`Stream::fill`]).
    fn next(&mut self, distance: usize, work: &mut Work) -> Result<&[u8], Error> {
        if self.previous + self.row == self.buffer.len() {
            self.buffer.copy_within(self.previous.., 0);
            self.previous = 0;
            self.buffer.truncate(self.row + self.left);
            let rows = &mut self.buffer[self.row..];
            self.left -= rows.len();
            self.stream.fill(rows, work)?;
        }
        let (previous, rows) = self.buffer[self.previous..].split_at_mut(self.row);
        let (filter, row) = rows[..self.row].split_first_mut().unwrap();
        unfilter(*filter, row, &previous[1..], distance)?;
        self.previous += self.row;
        Ok(row)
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

/// Undoes a row's filter in place, given the previous row of its pass, zeros
/// before the first, and the byte distance to the previous pixel. O(row
/// bytes).
fn unfilter(filter: u8, row: &mut [u8], previous: &[u8], distance: usize) -> Result<(), Error> {
    match filter {
        0 => {}
        1 => {
            for i in distance..row.len() {
                row[i] = row[i].wrapping_add(row[i - distance]);
            }
        }
        2 => {
            for (byte, &above) in row.iter_mut().zip(previous) {
                *byte = byte.wrapping_add(above);
            }
        }
        3 => {
            for i in 0..row.len() {
                let left = if i >= distance { row[i - distance] } else { 0 };
                row[i] =
                    row[i].wrapping_add(((u16::from(left) + u16::from(previous[i])) / 2) as u8);
            }
        }
        4 => {
            for i in 0..row.len() {
                let (left, upper_left) = if i >= distance {
                    (row[i - distance], previous[i - distance])
                } else {
                    (0, 0)
                };
                row[i] = row[i].wrapping_add(paeth(left, previous[i], upper_left));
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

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

use super::color::{Conversion, DECODE_U16, chromaticity_matrix, to_texture};
use super::part::{Part, Rows};
use super::{Error, Form, MAX_DIMENSION, Size, Work, check_size};
use crate::compress::{self, Inflate, crc32};
use filter::{Layout, PAST, Pixel, undo};

mod filter;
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
#[derive(Clone, Copy)]
struct Pass {
    from: [usize; 2],
    step: [usize; 2],
    width: usize,
    height: usize,
}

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

    /// Where the raw pixels of a row of `width` pixels lie, the first of
    /// those that each makes. A byte that several share makes one.
    fn layout(&self, width: usize) -> Layout {
        let bytes = self.row_bytes(width);
        Layout {
            row: 1 + bytes,
            first: 1,
            step: self.row_bytes(1),
            width: if self.depth < 8 { bytes } else { width },
            stride: width,
        }
    }

    /// Its passes, one of the whole image when not interlaced. O(1).
    fn passes(&self) -> Vec<Pass> {
        let passes = if self.interlaced {
            &ADAM7[..]
        } else {
            &[(0, 0, 1, 1)]
        };
        let passes = passes
            .iter()
            .filter(|pass| self.width > pass.0 && self.height > pass.1);
        let pass = |&(x, y, across, down): &(usize, usize, usize, usize)| Pass {
            from: [x, y],
            step: [across, down],
            width: (self.width - x).div_ceil(across),
            height: (self.height - y).div_ceil(down),
        };
        passes.map(pass).collect()
    }
}

impl Pass {
    /// Copies its `row` to its places in `line`, which has the image's row from
    /// column `left` on. O(width).
    fn place(&self, row: &[Pixel], line: &mut [Pixel], left: usize) {
        let ([x, _], [step, _]) = (self.from, self.step);
        let before = left.saturating_sub(x).div_ceil(step);
        let places = line.iter_mut().skip(x + before * step - left).step_by(step);
        for (place, pixel) in places.zip(row.iter().skip(before)) {
            *place = *pixel;
        }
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
    let end = (at + 8)
        .checked_add(length as usize)
        .ok_or(Error::Corrupt("truncated chunk"))?;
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

/// The data of the next `IDAT` chunk of `chunks`, which start with one and hold
/// no critical one that is invalid, and the chunks after it. O(bytes).
fn image_data(mut chunks: &[u8]) -> Option<(&[u8], &[u8])> {
    loop {
        let next = chunk(chunks, 0).ok()??;
        let rest = &chunks[next.next..];
        if &next.kind == b"IDAT" {
            return Some((next.body, rest));
        }
        if next.valid() {
            return None;
        }
        chunks = rest;
    }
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

/// Parses the chunks between `IHDR` and the end of `IDAT`, returning the
/// metadata and the slice starting at the first `IDAT` chunk. O(bytes).
fn parse_metadata<'a>(data: &'a [u8], header: &Header) -> Result<(Metadata<'a>, &'a [u8]), Error> {
    let mut metadata = Metadata::default();
    let mut data_chunks: Option<&'a [u8]> = None;
    let mut at = 8 + 12 + 13;
    loop {
        let chunk = match chunk(data, at) {
            Ok(Some(chunk)) => chunk,
            Ok(None) => break,
            Err(_) if data_chunks.is_some() => break,
            Err(error) => return Err(error),
        };
        let Chunk { kind, body, .. } = chunk;
        let start = std::mem::replace(&mut at, chunk.next);
        let critical = kind[0].is_ascii_uppercase();
        if !chunk.valid() {
            if critical {
                return Err(Error::Corrupt("chunk CRC mismatch"));
            }
            continue;
        }
        if &kind == b"IDAT" {
            data_chunks.get_or_insert(&data[start..]);
            continue;
        }
        if data_chunks.is_some() {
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
    let data_chunks = data_chunks.ok_or(Error::Corrupt("no image data"))?;
    if header.color_type == 3 && metadata.palette.is_none() {
        return Err(Error::Corrupt("no palette"));
    }
    Ok((metadata, data_chunks))
}

/// Output of [`decode_for_scale`], avoiding both `to_texture` and the
/// straight-RGBA8 round-trip when scaling colour bitmap glyphs.
pub(crate) enum ForScale {
    /// Already in [`Form::Texture`] at the target size (no scaling needed).
    Texture { pixels: Vec<u8> },
    /// Straight RGBA8 at the image's own size (caller downsamples and encodes).
    Straight {
        width: usize,
        height: usize,
        pixels: Vec<u8>,
    },
    /// Linear premultiplied 16-bit texels, already box-downsampled by `2^kx × 2^ky`.
    Linear {
        width: usize,
        height: usize,
        texels: Vec<[u16; 4]>,
    },
}

/// Upper bound on raw filtered PNG size for the single-buffer fused palette-8
/// linear-downsampling fast path (keeps peak heap small on huge images).
const MAX_FUSED_PALETTE_BYTES: usize = 64 * 1024;

/// Decodes a PNG specifically for [`bitmap`](crate::bitmap) scaling: returns
/// texture-form pixels when `dst == src`, streams 8-bit non-interlaced palette
/// PNGs directly through a 256-entry linear-premul palette into single-pass
/// `2^kx × 2^ky` box accumulation, and otherwise decodes `Form::Straight` once.
/// O(compressed bytes + pixels).
pub(crate) fn decode_for_scale(
    data: &[u8],
    expected: Option<(u8, u8)>,
    scale: [f32; 2],
    work: &mut Work,
) -> Result<(u32, u32, ForScale), Error> {
    let header = header(data)?;
    let size = Size {
        width: header.width as u32,
        height: header.height as u32,
    };
    if size.width.max(size.height) > MAX_DIMENSION {
        return Err(Error::LimitExceeded);
    }
    if let Some((w, h)) = expected
        && (u32::from(w), u32::from(h)) != (size.width, size.height)
    {
        return Err(Error::Corrupt("unexpected bitmap size"));
    }
    let target = |dim: usize, s: f32| ((dim as f32 * s).round() as usize).max(1);
    let dst_w = target(header.width, scale[0]);
    let dst_h = target(header.height, scale[1]);
    if dst_w.max(dst_h) > MAX_DIMENSION as usize {
        return Err(Error::LimitExceeded);
    }
    if dst_w == header.width && dst_h == header.height {
        let (metadata, data_chunks) = parse_metadata(data, &header)?;
        let mut out = vec![0; size.bytes()];
        decode_parsed(
            &header,
            &metadata,
            data_chunks,
            &Part::whole(size),
            Form::Texture,
            work,
            &mut out,
        )?;
        return Ok((
            dst_w as u32,
            dst_h as u32,
            ForScale::Texture { pixels: out },
        ));
    }

    let row_bytes = 1 + header.width;
    let bytes = header.height * row_bytes;
    let fuse_dims = if !header.interlaced
        && header.color_type == 3
        && header.depth == 8
        && bytes <= MAX_FUSED_PALETTE_BYTES
    {
        let mut kx = 0usize;
        let mut w = header.width;
        while w >= 2 * dst_w {
            w /= 2;
            kx += 1;
        }
        let mut ky = 0usize;
        let mut h = header.height;
        while h >= 2 * dst_h {
            h /= 2;
            ky += 1;
        }
        let bx = 1usize << kx;
        let by = 1usize << ky;
        // Exact power-of-two halving requires divisible axes; odd axes fall
        // through to `ForScale::Straight` so `scale` handles 3-wide tail spans.
        if header.width.is_multiple_of(bx) && header.height.is_multiple_of(by) {
            Some((kx, ky, w, h))
        } else {
            None
        }
    } else {
        None
    };

    let (metadata, data_chunks) = parse_metadata(data, &header)?;
    if let Some((kx, ky, w, h)) = fuse_dims {
        let pixels = header.width * header.height;
        work.charge(FILTERED_WORK * bytes as u64 + PIXEL_WORK * pixels as u64)?;
        let colors = Colors::new(&header, &metadata, Form::Straight, false, work)?;
        let mut inflate = Inflate::zlib(&[], 0).in_pieces(data_chunks, image_data);
        let mut raw = vec![0u8; bytes + SPARE + PAST];
        inflate.allow_work(work.left());
        let room = bytes + SPARE;
        let end = inflate.decompress(&mut raw[..room], 0);
        work.charge(work.left() - inflate.work_left())?;
        let end = end.map_err(|error| match error {
            compress::Error::Corrupt(_) => Error::Corrupt("corrupt image data"),
            compress::Error::LimitExceeded => Error::LimitExceeded,
        })?;
        if end < bytes {
            return Err(Error::Corrupt("image data ends early"));
        }
        unfilter_palette_in_place(&mut raw[..bytes], header.width, header.height)?;
        let (pal, trans_idx) = build_linear_palette(&colors.table);
        let texels = palette_downsample(&raw[..bytes], row_bytes, w, h, kx, ky, &pal, trans_idx);
        return Ok((
            dst_w as u32,
            dst_h as u32,
            ForScale::Linear {
                width: w,
                height: h,
                texels,
            },
        ));
    }

    let mut out = vec![0; size.bytes()];
    decode_parsed(
        &header,
        &metadata,
        data_chunks,
        &Part::whole(size),
        Form::Straight,
        work,
        &mut out,
    )?;
    Ok((
        dst_w as u32,
        dst_h as u32,
        ForScale::Straight {
            width: header.width,
            height: header.height,
            pixels: out,
        },
    ))
}

/// Checks filter bytes of a 1-byte-per-pixel palette image and unfilters any
/// non-None rows in place. O(width × height).
fn unfilter_palette_in_place(raw: &mut [u8], width: usize, height: usize) -> Result<(), Error> {
    let stride = 1 + width;
    let mut any_filtered = false;
    for y in 0..height {
        let f = raw[y * stride];
        if f > 4 {
            return Err(Error::Corrupt("invalid filter type"));
        }
        any_filtered |= f != 0;
    }
    if !any_filtered {
        return Ok(());
    }
    for y in 0..height {
        let start = y * stride;
        let f = raw[start];
        if f == 0 {
            continue;
        }
        raw[start] = 0;
        let (prev_all, cur_all) = raw.split_at_mut(start);
        let cur = &mut cur_all[1..1 + width];
        let prev = if y > 0 {
            &prev_all[start - stride + 1..start - stride + 1 + width]
        } else {
            &[]
        };
        match f {
            1 => {
                for x in 1..width {
                    cur[x] = cur[x].wrapping_add(cur[x - 1]);
                }
            }
            2 => {
                for (c, &u) in cur.iter_mut().zip(prev) {
                    *c = c.wrapping_add(u);
                }
            }
            3 => {
                for x in 0..width {
                    let a = if x > 0 { u16::from(cur[x - 1]) } else { 0 };
                    let b = prev.get(x).copied().map_or(0, u16::from);
                    cur[x] = cur[x].wrapping_add(((a + b) / 2) as u8);
                }
            }
            _ => {
                for x in 0..width {
                    let a = if x > 0 { i32::from(cur[x - 1]) } else { 0 };
                    let b = prev.get(x).copied().map_or(0, i32::from);
                    let c = if x > 0 {
                        prev.get(x - 1).copied().map_or(0, i32::from)
                    } else {
                        0
                    };
                    let p = a + b - c;
                    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                    let pred = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    cur[x] = cur[x].wrapping_add(pred as u8);
                }
            }
        }
    }
    Ok(())
}

/// Converts a 256-entry straight RGBA8 palette to linear-premultiplied `[u32; 4]`
/// scaled to `0..=65535`, plus the first fully transparent index if any. O(256).
fn build_linear_palette(table: &[Pixel; 256]) -> ([[u32; 4]; 256], Option<u8>) {
    let mut pal = [[0u32; 4]; 256];
    let mut trans_idx = None;
    for (i, &[r, g, b, a]) in table.iter().enumerate() {
        if a == 0 {
            if trans_idx.is_none() {
                trans_idx = Some(i as u8);
            }
            continue;
        }
        if a == 255 {
            pal[i] = [
                u32::from(DECODE_U16[usize::from(r)]),
                u32::from(DECODE_U16[usize::from(g)]),
                u32::from(DECODE_U16[usize::from(b)]),
                65535,
            ];
        } else {
            let a32 = u32::from(a);
            let pm = |c: u8| {
                let t = u32::from(DECODE_U16[usize::from(c)]) * a32 + 128;
                (t + (t >> 8)) >> 8
            };
            pal[i] = [pm(r), pm(g), pm(b), a32 * 257];
        }
    }
    (pal, trans_idx)
}

/// Accumulates an 8-bit Filter-None palette image through `pal` with `2^kx × 2^ky`
/// box averaging in a single pass. O(width × height).
#[allow(clippy::too_many_arguments)]
fn palette_downsample(
    raw: &[u8],
    row_stride: usize,
    dst_w: usize,
    dst_h: usize,
    kx: usize,
    ky: usize,
    pal: &[[u32; 4]; 256],
    trans_idx: Option<u8>,
) -> Vec<[u16; 4]> {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::Kernel::chosen().level() == crate::simd::Level::Avx2 {
        // SAFETY: `Kernel::chosen()` only reports `Level::Avx2` on AVX2 CPUs.
        return unsafe {
            palette_downsample_avx2(raw, row_stride, dst_w, dst_h, kx, ky, pal, trans_idx)
        };
    }
    palette_downsample_scalar(raw, row_stride, dst_w, dst_h, kx, ky, pal, trans_idx)
}

/// Portable scalar path for [`palette_downsample`]. O(width × height).
#[allow(clippy::too_many_arguments)]
fn palette_downsample_scalar(
    raw: &[u8],
    row_stride: usize,
    dst_w: usize,
    dst_h: usize,
    kx: usize,
    ky: usize,
    pal: &[[u32; 4]; 256],
    trans_idx: Option<u8>,
) -> Vec<[u16; 4]> {
    let bx = 1usize << kx;
    let by = 1usize << ky;
    let src_w = dst_w * bx;
    let mut out = vec![[0u16; 4]; dst_w * dst_h];
    if kx == 0 && ky == 0 {
        for y in 0..dst_h {
            let srow = &raw[y * row_stride + 1..y * row_stride + 1 + src_w];
            let orow = &mut out[y * dst_w..(y + 1) * dst_w];
            for (o, &idx) in orow.iter_mut().zip(srow) {
                let p = pal[usize::from(idx)];
                *o = [p[0] as u16, p[1] as u16, p[2] as u16, p[3] as u16];
            }
        }
        return out;
    }
    let shift = kx + ky;
    let half = 1u32 << (shift - 1);
    let mut acc = vec![[0u32; 4]; dst_w];
    let tu64 = trans_idx.map(|t| u64::from_ne_bytes([t; 8]));
    for oy in 0..dst_h {
        acc.fill([0; 4]);
        for dy in 0..by {
            let sy = oy * by + dy;
            let srow = &raw[sy * row_stride + 1..sy * row_stride + 1 + src_w];
            for (ox, a) in acc.iter_mut().enumerate() {
                let chunk = &srow[ox * bx..(ox + 1) * bx];
                if let (8, Some(tu)) = (bx, tu64)
                    && u64::from_ne_bytes(chunk.try_into().unwrap()) == tu
                {
                    continue;
                }
                for &idx in chunk {
                    let p = pal[usize::from(idx)];
                    a[0] += p[0];
                    a[1] += p[1];
                    a[2] += p[2];
                    a[3] += p[3];
                }
            }
        }
        let orow = &mut out[oy * dst_w..(oy + 1) * dst_w];
        for (o, a) in orow.iter_mut().zip(&acc) {
            *o = [
                ((a[0] + half) >> shift) as u16,
                ((a[1] + half) >> shift) as u16,
                ((a[2] + half) >> shift) as u16,
                ((a[3] + half) >> shift) as u16,
            ];
        }
    }
    out
}

/// AVX2/SSE2 SIMD path for [`palette_downsample`] with 8-byte transparent-run
/// skipping for `bx ∈ {1, 2, 4, 8}`. O(width × height).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn palette_downsample_avx2(
    raw: &[u8],
    row_stride: usize,
    dst_w: usize,
    dst_h: usize,
    kx: usize,
    ky: usize,
    pal: &[[u32; 4]; 256],
    trans_idx: Option<u8>,
) -> Vec<[u16; 4]> {
    use std::arch::x86_64::*;

    let bx = 1usize << kx;
    let by = 1usize << ky;
    let src_w = dst_w * bx;
    let trans_u64 = trans_idx.map(|t| u64::from_ne_bytes([t; 8]));
    let mut out = vec![[0u16; 4]; dst_w * dst_h];

    if kx == 0 && ky == 0 {
        for y in 0..dst_h {
            let srow = &raw[y * row_stride + 1..y * row_stride + 1 + src_w];
            let orow = &mut out[y * dst_w..(y + 1) * dst_w];
            let (in_chunks, in_rest) = srow.as_chunks::<8>();
            let (out_chunks, out_rest) = orow.as_chunks_mut::<8>();
            for (oc, ic) in out_chunks.iter_mut().zip(in_chunks) {
                if let Some(tu) = trans_u64
                    && u64::from_ne_bytes(*ic) == tu
                {
                    continue;
                }
                for i in 0..8 {
                    let p = pal[usize::from(ic[i])];
                    oc[i] = [p[0] as u16, p[1] as u16, p[2] as u16, p[3] as u16];
                }
            }
            for (o, &idx) in out_rest.iter_mut().zip(in_rest) {
                let p = pal[usize::from(idx)];
                *o = [p[0] as u16, p[1] as u16, p[2] as u16, p[3] as u16];
            }
        }
        return out;
    }

    let shift = (kx + ky) as i32;
    let half = _mm_set1_epi32(1 << (shift - 1));
    let sh = _mm_cvtsi32_si128(shift);
    let mut acc = vec![_mm_setzero_si128(); dst_w];

    macro_rules! load_pal {
        ($idx:expr) => {
            // SAFETY: `pal` has 256 entries and `$idx` is a `u8`.
            unsafe { _mm_loadu_si128(pal.as_ptr().add(usize::from($idx)).cast()) }
        };
    }

    for oy in 0..dst_h {
        acc.fill(_mm_setzero_si128());
        for dy in 0..by {
            let sy = oy * by + dy;
            let srow = &raw[sy * row_stride + 1..sy * row_stride + 1 + src_w];
            if bx == 8 {
                for (a, chunk) in acc.iter_mut().zip(srow.as_chunks::<8>().0) {
                    if let Some(tu) = trans_u64
                        && u64::from_ne_bytes(*chunk) == tu
                    {
                        continue;
                    }
                    let mut sum = *a;
                    sum = _mm_add_epi32(sum, load_pal!(chunk[0]));
                    sum = _mm_add_epi32(sum, load_pal!(chunk[1]));
                    sum = _mm_add_epi32(sum, load_pal!(chunk[2]));
                    sum = _mm_add_epi32(sum, load_pal!(chunk[3]));
                    sum = _mm_add_epi32(sum, load_pal!(chunk[4]));
                    sum = _mm_add_epi32(sum, load_pal!(chunk[5]));
                    sum = _mm_add_epi32(sum, load_pal!(chunk[6]));
                    sum = _mm_add_epi32(sum, load_pal!(chunk[7]));
                    *a = sum;
                }
            } else if bx == 4 {
                let (acc_pairs, acc_tail) = acc.as_chunks_mut::<2>();
                let (in_8, in_tail) = srow.as_chunks::<8>();
                for (ac, chunk) in acc_pairs.iter_mut().zip(in_8) {
                    if let Some(tu) = trans_u64
                        && u64::from_ne_bytes(*chunk) == tu
                    {
                        continue;
                    }
                    let p01 = _mm_add_epi32(load_pal!(chunk[0]), load_pal!(chunk[1]));
                    let p23 = _mm_add_epi32(load_pal!(chunk[2]), load_pal!(chunk[3]));
                    ac[0] = _mm_add_epi32(ac[0], _mm_add_epi32(p01, p23));
                    let q01 = _mm_add_epi32(load_pal!(chunk[4]), load_pal!(chunk[5]));
                    let q23 = _mm_add_epi32(load_pal!(chunk[6]), load_pal!(chunk[7]));
                    ac[1] = _mm_add_epi32(ac[1], _mm_add_epi32(q01, q23));
                }
                for (a, chunk) in acc_tail.iter_mut().zip(in_tail.chunks_exact(4)) {
                    let p01 = _mm_add_epi32(load_pal!(chunk[0]), load_pal!(chunk[1]));
                    let p23 = _mm_add_epi32(load_pal!(chunk[2]), load_pal!(chunk[3]));
                    *a = _mm_add_epi32(*a, _mm_add_epi32(p01, p23));
                }
            } else if bx == 2 {
                let (acc_quads, acc_tail) = acc.as_chunks_mut::<4>();
                let (in_8, in_tail) = srow.as_chunks::<8>();
                for (ac, chunk) in acc_quads.iter_mut().zip(in_8) {
                    if let Some(tu) = trans_u64
                        && u64::from_ne_bytes(*chunk) == tu
                    {
                        continue;
                    }
                    ac[0] = _mm_add_epi32(
                        ac[0],
                        _mm_add_epi32(load_pal!(chunk[0]), load_pal!(chunk[1])),
                    );
                    ac[1] = _mm_add_epi32(
                        ac[1],
                        _mm_add_epi32(load_pal!(chunk[2]), load_pal!(chunk[3])),
                    );
                    ac[2] = _mm_add_epi32(
                        ac[2],
                        _mm_add_epi32(load_pal!(chunk[4]), load_pal!(chunk[5])),
                    );
                    ac[3] = _mm_add_epi32(
                        ac[3],
                        _mm_add_epi32(load_pal!(chunk[6]), load_pal!(chunk[7])),
                    );
                }
                for (a, chunk) in acc_tail.iter_mut().zip(in_tail.chunks_exact(2)) {
                    *a = _mm_add_epi32(*a, _mm_add_epi32(load_pal!(chunk[0]), load_pal!(chunk[1])));
                }
            } else {
                for (a, chunk) in acc.iter_mut().zip(srow.chunks_exact(bx)) {
                    let mut sum = *a;
                    for &idx in chunk {
                        sum = _mm_add_epi32(sum, load_pal!(idx));
                    }
                    *a = sum;
                }
            }
        }
        let orow = &mut out[oy * dst_w..(oy + 1) * dst_w];
        for (o, &a) in orow.iter_mut().zip(&acc) {
            let avg = _mm_srl_epi32(_mm_add_epi32(a, half), sh);
            let packed = _mm_packus_epi32(avg, avg);
            // SAFETY: `o` is 8 writable bytes (`[u16; 4]`).
            unsafe { _mm_storel_epi64(o.as_mut_ptr().cast(), packed) };
        }
    }
    out
}

/// Decodes `part` of the image into `output`, at least its [`Size::bytes`]
/// long, as `form` says, and returns the image's size, charging `work` for
/// what it takes beyond [`read_work`](super::read_work): its filtered bytes
/// and pixels before it inflates them, the deflate blocks it then reads, no
/// more than `work` has left for, and its color conversion's tables. It
/// holds up to 64 KiB of filtered rows, or 32 KiB and two where these take
/// more, and up to six rows of pixels, and five more for averages: as much for
/// each pass of an interlaced image that is averaged.
/// O(compressed bytes + pixels).
pub fn decode(
    data: &[u8],
    part: &Part,
    form: Form,
    work: &mut Work,
    output: &mut [u8],
) -> Result<Size, Error> {
    let header = header(data)?;
    let (metadata, data_chunks) = parse_metadata(data, &header)?;
    decode_parsed(&header, &metadata, data_chunks, part, form, work, output)
}

/// Decodes `part` of an already-parsed PNG (`header`, `metadata`, `data_chunks`)
/// into `output` without re-scanning chunks or repeating IDAT CRC32 checks.
/// O(compressed bytes + pixels).
fn decode_parsed(
    header: &Header,
    metadata: &Metadata<'_>,
    data_chunks: &[u8],
    part: &Part,
    form: Form,
    work: &mut Work,
    output: &mut [u8],
) -> Result<Size, Error> {
    let size = Size {
        width: header.width as u32,
        height: header.height as u32,
    };

    let passes = header.passes();
    let filtered = |pass: &Pass| pass.height * header.layout(pass.width).row;
    let bytes: usize = passes.iter().map(filtered).sum();
    let reduced = part.factor != [1, 1];
    // Averages take an interlaced image's rows in order, so its passes at once.
    // All but the last then inflate twice, to find where the next starts too.
    let twice = if reduced { passes.len() - 1 } else { 0 };
    let again: usize = passes[..twice].iter().map(filtered).sum();
    let pixels = header.width * header.height;
    work.charge(FILTERED_WORK * (bytes + again) as u64 + PIXEL_WORK * pixels as u64)?;
    let colors = Colors::new(header, metadata, form, reduced, work)?;
    let mut stream = Stream::new(data_chunks, bytes, header.layout(header.width));
    let output = output[..part.size.bytes()].as_chunks_mut::<4>().0;
    if !reduced {
        let [left, top] = part.from.map(|from| from as usize);
        let whole = *part == Part::whole(size);
        for pass in &passes {
            let mut rows = PassRows::new(header, pass, &mut stream);
            if whole && pass.step[0] == 1 {
                let stride = pass.step[1] * header.width;
                rows.write(&colors, output, pass.from[1] * header.width, stride, work)?;
                continue;
            }
            for y in (pass.from[1]..).step_by(pass.step[1]).take(pass.height) {
                let row = rows.next(&colors, work)?;
                let lines = output.chunks_exact_mut(part.size.width as usize);
                if let Some(line) = y.checked_sub(top).and_then(|y| lines.into_iter().nth(y)) {
                    pass.place(row, line, left);
                }
            }
        }
    } else {
        let mut streams = vec![stream];
        for pass in &passes[..passes.len() - 1] {
            let mut next = streams[streams.len() - 1].clone();
            let mut left = pass.height;
            while left > 0 {
                left -= next.rows(header.layout(pass.width).row, left, work)?.0;
            }
            streams.push(next);
        }
        let readers = passes.iter().zip(&mut streams);
        let mut readers: Vec<PassRows> = readers
            .map(|(pass, stream)| PassRows::new(header, pass, stream))
            .collect();
        let mut rows = Rows::new(*part, size, output.as_flattened_mut());
        let mut line = vec![[0; 4]; header.width];
        for y in 0..header.height {
            if let [reader] = &mut readers[..] {
                rows.push(reader.next(&colors, work)?.as_flattened());
                continue;
            }
            for (pass, reader) in passes.iter().zip(&mut readers) {
                if y % pass.step[1] == pass.from[1] {
                    pass.place(reader.next(&colors, work)?, &mut line, 0);
                }
            }
            rows.push(line.as_flattened());
        }
    }
    if form == Form::Texture && !colors.premultiplied {
        to_texture(output.as_flattened_mut());
    }
    Ok(size)
}

/// The image data, inflated as it is asked for.
#[derive(Clone)]
struct Stream<'a> {
    inflate: Inflate<'a>,
    /// The last bytes inflated, up to `end`, those from `at` on not yet given,
    /// and room for those that [`undo`] may read past them.
    window: Vec<u8>,
    at: usize,
    end: usize,
    /// How many of the image's bytes are not yet inflated.
    left: usize,
}

impl<'a> Stream<'a> {
    /// The first `bytes` of the [`image_data`] of `chunks`, in rows of at most
    /// those of `layout`. O(1) for its zeroed memory.
    fn new(chunks: &'a [u8], bytes: usize, layout: Layout) -> Stream<'a> {
        let rows = |rows| rows * layout.row;
        let held = if layout.step <= 4 && layout.width <= 2048 && rows(8) <= WAVE8_HELD {
            rows(8).max(LEAST_HELD)
        } else {
            rows(if layout.step > 4 { 2 } else { 4 })
                .clamp(LEAST_HELD, MOST_HELD)
                .max(rows(2))
        };
        Stream {
            inflate: Inflate::zlib(&[], 0).in_pieces(chunks, image_data),
            window: vec![0; bytes.min(compress::WINDOW + held) + SPARE + PAST],
            at: 0,
            end: 0,
            left: bytes,
        }
    }

    /// The next rows of `row` bytes, 1 to `most`: how many, and their bytes
    /// with [`PAST`] more. O(as for [`Self::fill`]).
    fn rows(&mut self, row: usize, most: usize, work: &mut Work) -> Result<(usize, &[u8]), Error> {
        // Filters are undone fastest in 8 rows at once when the window holds them.
        let batch = if self.window.len() >= compress::WINDOW + 8 * row + SPARE + PAST {
            8
        } else {
            4
        };
        if (self.end - self.at) / row < most.min(batch) && self.left > 0 {
            self.fill(work)?;
        }
        let rows = most.min((self.end - self.at) / row);
        if rows == 0 {
            return Err(Error::Corrupt("image data ends early"));
        }
        let start = self.at;
        self.at += rows * row;
        Ok((rows, &self.window[start..self.at + PAST]))
    }

    /// Inflates into the room after the bytes that matches may still copy,
    /// charging `work` for the Huffman-coded blocks begun, no more than it has
    /// left for. Data left after the last bytes is surplus, as a crop that
    /// rewrites the header alone leaves it, which libpng ignores too.
    /// O(compressed bytes + bytes made + 32 KiB).
    fn fill(&mut self, work: &mut Work) -> Result<(), Error> {
        let kept = self.at.min(self.end.saturating_sub(compress::WINDOW));
        self.window.copy_within(kept..self.end, 0);
        (self.at, self.end) = (self.at - kept, self.end - kept);
        self.inflate.allow_work(work.left());
        let room = (self.window.len() - PAST).min(self.end + self.left + SPARE);
        let end = self.inflate.decompress(&mut self.window[..room], self.end);
        work.charge(work.left() - self.inflate.work_left())?;
        let end = end.map_err(|error| match error {
            compress::Error::Corrupt(_) => Error::Corrupt("corrupt image data"),
            compress::Error::LimitExceeded => Error::LimitExceeded,
        })?;
        self.left = self.left.saturating_sub(end - self.end);
        self.end = end;
        Ok(())
    }
}

/// The least and the most bytes inflated at a time, but for two rows that take
/// more, and the cap for holding 8 rows so the AVX2 Paeth wavefront fills.
const LEAST_HELD: usize = 12 << 10;
const MOST_HELD: usize = 32 << 10;
const WAVE8_HELD: usize = 64 << 10;

/// Room for bytes past the image's, with which its last inflate faster.
const SPARE: usize = 32;

/// Expands Filter-None RGB8 triples in `src` (with at least `PAST` padding
/// bytes past the row) into opaque RGBA8 pixels in `dst`. O(dst.len()).
fn expand_rgb8_none(src: &[u8], dst: &mut [Pixel]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::Kernel::chosen().level() == crate::simd::Level::Avx2 {
        // SAFETY: `Kernel::chosen()` only reports `Level::Avx2` on AVX2 CPUs.
        return unsafe { expand_rgb8_none_avx2(src, dst) };
    }
    for (pixel, from) in dst.iter_mut().zip(src.windows(3).step_by(3)) {
        *pixel = [from[0], from[1], from[2], 255];
    }
}

/// Fused AVX2 `vpshufb` RGB8 → opaque RGBA8 expansion (8 pixels/iteration).
/// O(dst.len()).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn expand_rgb8_none_avx2(src: &[u8], dst: &mut [Pixel]) {
    use std::arch::x86_64::*;

    let shuf = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8,
        -1, 9, 10, 11, -1,
    );
    let alpha = _mm256_set1_epi32(0xff00_0000u32 as i32);
    let n = dst.len();
    let mut i = 0;
    while i + 8 <= n && i * 3 + 28 <= src.len() {
        // SAFETY: `i * 3 + 28 <= src.len()` covers both 16-byte loads
        // (`0..16` and `12..28`), and `i + 8 <= n` covers the 32-byte store.
        unsafe {
            let lo = _mm_loadu_si128(src.as_ptr().add(i * 3).cast());
            let hi = _mm_loadu_si128(src.as_ptr().add(i * 3 + 12).cast());
            let v = _mm256_set_m128i(hi, lo);
            let rgba = _mm256_or_si256(_mm256_shuffle_epi8(v, shuf), alpha);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), rgba);
        }
        i += 8;
    }
    for (pixel, from) in dst[i..].iter_mut().zip(src[i * 3..].windows(3).step_by(3)) {
        *pixel = [from[0], from[1], from[2], 255];
    }
}

/// The first `rows` of a pass's rows, for `PassRows::undo` and `write`.
struct PassRows<'s, 'a> {
    stream: &'s mut Stream<'a>,
    layout: Layout,
    /// The rows not yet undone.
    left: usize,
    /// Where a pixel makes two raw ones, the second ones of the row undone
    /// before the last ones, zeros at first, and of up to two rows after it.
    second: Vec<Pixel>,
    /// Of the rows undone last for [`Self::next`] the one before, raw, then
    /// `held` of them, of which `given` were given.
    rows: Vec<Pixel>,
    held: usize,
    given: usize,
}

impl<'s, 'a> PassRows<'s, 'a> {
    /// The rows of `pass`, which `stream` gives next. O(1) for its zeroed
    /// memory.
    fn new(header: &Header, pass: &Pass, stream: &'s mut Stream<'a>) -> PassRows<'s, 'a> {
        let layout = header.layout(pass.width);
        let second = if layout.step > 4 { 3 * layout.width } else { 0 };
        PassRows {
            stream,
            layout,
            left: pass.height,
            second: vec![[0; 4]; second],
            rows: Vec::new(),
            held: 0,
            given: 0,
        }
    }

    /// Writes them all to `output`, the first from `at` on and each `stride`
    /// after the one before. O(as for [`Stream::fill`]).
    fn write(
        &mut self,
        colors: &Colors,
        output: &mut [Pixel],
        mut at: usize,
        stride: usize,
        work: &mut Work,
    ) -> Result<(), Error> {
        // Fast 1-pass direct expand for 8-bit grey/palette Filter-None rows and
        // fused AVX2 RGB8→RGBA8 for opaque (2, 8) Filter-None rows.
        let direct_pal = self.second.is_empty()
            && matches!((colors.color_type, colors.depth), (0 | 3, 8))
            && colors.conversion.is_none();
        let direct_rgb = self.second.is_empty()
            && colors.color_type == 2
            && colors.depth == 8
            && colors.key == u64::MAX
            && colors.conversion.is_none();
        // The last row undone stays raw until the next ones are.
        let mut raw = 0;
        while self.left > 0 {
            if direct_pal || direct_rgb {
                let row = self.layout.row;
                let width = self.layout.width;
                let most = self.left.min((output.len() - at).div_ceil(stride));
                let (rows, filtered) = self.stream.rows(row, most, work)?;
                self.left -= rows;
                let all_none = (0..rows).all(|i| filtered[i * row] == 0);
                if all_none && direct_rgb {
                    if raw > 0 {
                        colors.finish(&mut output[at - stride..][..width], &[]);
                    }
                    // For RGB8 without tRNS, byte 3 is ignored by subsequent
                    // Up/Average/Paeth rows, so writing 0xff alpha is exact.
                    for i in 0..rows {
                        let src = &filtered[i * row + 1..];
                        let dst = &mut output[at + i * stride..][..width];
                        expand_rgb8_none(src, dst);
                    }
                    at += rows * stride;
                    raw = 0;
                    continue;
                }
                if all_none && direct_pal {
                    if raw > 0 {
                        colors.finish(&mut output[at - stride..][..width], &[]);
                    }
                    // Keep only the last row raw when more rows follow so a
                    // later filtered row still has raw `above` indices.
                    let expand_count = if self.left == 0 { rows } else { rows - 1 };
                    for i in 0..expand_count {
                        let src = &filtered[i * row + 1..i * row + 1 + width];
                        let dst = &mut output[at + i * stride..][..width];
                        for (d, &idx) in dst.iter_mut().zip(src) {
                            *d = colors.table[usize::from(idx)];
                        }
                    }
                    if self.left == 0 {
                        return Ok(());
                    }
                    let last = rows - 1;
                    let src = &filtered[last * row + 1..last * row + 1 + width];
                    let dst = &mut output[at + last * stride..][..width];
                    for (d, &idx) in dst.iter_mut().zip(src) {
                        *d = [idx, 0, 0, 0];
                    }
                    at += rows * stride;
                    raw = 1;
                    continue;
                }
                // Not all Filter-None: undo this batch via standard path.
                let layout = Layout {
                    stride,
                    ..self.layout
                };
                let (before, out) = output.split_at_mut(at);
                let above = at.checked_sub(stride).map(|at| &before[at..]);
                undo(filtered, layout, above.unwrap_or_default(), out, rows)?;
                for line in output[at - raw * stride..]
                    .chunks_mut(stride)
                    .take(raw + rows - 1)
                {
                    colors.finish(&mut line[..width], &[]);
                }
                at += rows * stride;
                raw = 1;
                continue;
            }
            let rows = self.undo(output, at, stride, work)?;
            let lines = output[at - raw * stride..].chunks_mut(stride);
            self.finish(colors, lines.take(raw + rows - 1), 1 - raw);
            self.keep_second(rows);
            at += rows * stride;
            raw = 1;
        }
        if raw > 0 {
            self.finish(colors, output[at - stride..].chunks_mut(stride), 0);
        }
        Ok(())
    }

    /// The next row. O(as for [`Stream::fill`]).
    fn next(&mut self, colors: &Colors, work: &mut Work) -> Result<&[Pixel], Error> {
        let width = self.layout.stride;
        if self.given == self.held {
            let mut rows = std::mem::take(&mut self.rows);
            if rows.is_empty() {
                let four = width <= 1 << 10 && self.second.is_empty();
                let most = if four { 4 } else { 2 };
                rows = vec![[0; 4]; (1 + most.min(self.left)) * width];
            }
            let undone = self.undo(&mut rows, width, width, work)?;
            rows.copy_within(undone * width..(undone + 1) * width, 0);
            self.finish(colors, rows[width..].chunks_mut(width).take(undone), 1);
            self.keep_second(undone);
            (self.rows, self.held, self.given) = (rows, undone, 0);
        }
        self.given += 1;
        Ok(&self.rows[self.given * width..][..width])
    }

    /// Undoes as many of the next rows as are inflated and fit into `out`, the
    /// first from `at` on and each `stride` after the one before, which it
    /// needs raw, and returns how many. O(as for [`Stream::fill`]).
    fn undo(
        &mut self,
        out: &mut [Pixel],
        at: usize,
        stride: usize,
        work: &mut Work,
    ) -> Result<usize, Error> {
        let layout = Layout {
            stride,
            ..self.layout
        };
        let width = layout.width;
        let held = self.second.len() / 3;
        let (above_second, second) = self.second.split_at_mut(held);
        let mut most = self.left.min((out.len() - at).div_ceil(stride));
        if !second.is_empty() {
            most = most.min(2);
        }
        let (rows, filtered) = self.stream.rows(layout.row, most, work)?;
        self.left -= rows;
        let (before, out) = out.split_at_mut(at);
        let above = at.checked_sub(stride).map(|at| &before[at..]);
        undo(filtered, layout, above.unwrap_or_default(), out, rows)?;
        if !second.is_empty() {
            let layout = Layout {
                first: layout.first + layout.step - 4,
                stride: width,
                ..layout
            };
            undo(filtered, layout, above_second, second, rows)?;
        }
        Ok(rows)
    }

    /// Finishes the rows that `lines` start with, whose second raw pixels are in
    /// `second` from the row `from` on. O(pixels).
    fn finish<'l>(
        &self,
        colors: &Colors,
        lines: impl Iterator<Item = &'l mut [Pixel]>,
        from: usize,
    ) {
        for (i, line) in lines.enumerate() {
            let second = self.second.get((from + i) * self.layout.width..);
            let line = &mut line[..self.layout.stride];
            colors.finish(line, second.unwrap_or_default());
        }
    }

    /// Keeps the second raw pixels of the last of `rows` rows undone for the
    /// next. O(width).
    fn keep_second(&mut self, rows: usize) {
        if !self.second.is_empty() {
            let width = self.layout.width;
            self.second.copy_within(rows * width..(rows + 1) * width, 0);
        }
    }
}

/// What turns raw pixels into straight RGBA8 ones.
struct Colors {
    color_type: u8,
    depth: u8,
    /// The pixel for each sample of at most 8 bits, of a grey or a palette
    /// image, converted.
    table: [Pixel; 256],
    /// The conversion that others need.
    conversion: Option<Conversion>,
    /// The transparent sample, or three with the first lowest, each in
    /// `depth` bits. Past any for none.
    key: u64,
    /// Whether `table` is already converted to [`Form::Texture`].
    premultiplied: bool,
}

impl Colors {
    /// Those of an image, charging `work` for the tables of a conversion.
    /// O(1).
    fn new(
        header: &Header,
        metadata: &Metadata,
        form: Form,
        reduced: bool,
        work: &mut Work,
    ) -> Result<Colors, Error> {
        let mut conversion = color_conversion(metadata, work)?;
        let key = transparent(header, metadata);
        let mut table = [[0; 4]; 256];
        let mut premultiplied = false;
        if matches!(header.color_type, 0 | 3) {
            table = if header.color_type == 3 {
                palette(metadata)
            } else {
                grays(header.depth, key)
            };
            if let Some(conversion) = conversion.take() {
                conversion.apply(table.as_flattened_mut(), header.color_type == 0);
            }
            // A 16-bit grey image with `tRNS` overwrites alpha to 0 in `finish`,
            // and `Rows::push` expects straight RGBA8 when averaging reduced images.
            if !reduced
                && form == Form::Texture
                && !(header.color_type == 0 && header.depth == 16 && key != u64::MAX)
            {
                to_texture(table.as_flattened_mut());
                premultiplied = true;
            }
        }
        Ok(Colors {
            color_type: header.color_type,
            depth: header.depth,
            table,
            conversion,
            key,
            premultiplied,
        })
    }

    /// Turns the raw pixels that `line` starts with, and the `second` ones of
    /// pixels that make two, into those of the row that `line` is. O(width).
    fn finish(&self, line: &mut [Pixel], second: &[Pixel]) {
        let sample = |high: u8, low: u8| u16::from_be_bytes([high, low]);
        let scaled = |high: u8, low: u8| scale_16(sample(high, low));
        match (self.color_type, self.depth) {
            (0 | 3, 1) => self.unpack::<8>(line),
            (0 | 3, 2) => self.unpack::<4>(line),
            (0 | 3, 4) => self.unpack::<2>(line),
            (0 | 3, 8) => {
                for pixel in line.iter_mut() {
                    *pixel = self.table[usize::from(pixel[0])];
                }
            }
            (0, _) => {
                for pixel in line.iter_mut() {
                    let sample = sample(pixel[0], pixel[1]);
                    *pixel = self.table[usize::from(scale_16(sample))];
                    if u64::from(sample) == self.key {
                        pixel[3] = 0;
                    }
                }
            }
            (2, 8) => {
                for pixel in line.iter_mut() {
                    let color = u32::from_le_bytes(*pixel) & 0xff_ffff;
                    let alpha = if color == self.key as u32 { 0 } else { 255 };
                    *pixel = (color | alpha << 24).to_le_bytes();
                }
            }
            (2, _) => {
                for (pixel, second) in line.iter_mut().zip(second) {
                    let samples = [
                        [pixel[0], pixel[1]],
                        [pixel[2], pixel[3]],
                        [second[2], second[3]],
                    ];
                    let [r, g, b] = samples.map(u16::from_be_bytes);
                    let key = u64::from(r) | u64::from(g) << 16 | u64::from(b) << 32;
                    let alpha = if key == self.key { 0 } else { 255 };
                    *pixel = [scale_16(r), scale_16(g), scale_16(b), alpha];
                }
            }
            (4, 8) => {
                for pixel in line.iter_mut() {
                    let [gray, alpha, ..] = *pixel;
                    *pixel = [gray, gray, gray, alpha];
                }
            }
            (4, _) => {
                for pixel in line.iter_mut() {
                    let [a, b, c, d] = *pixel;
                    let gray = scaled(a, b);
                    *pixel = [gray, gray, gray, scaled(c, d)];
                }
            }
            (_, 8) => {}
            _ => {
                for (pixel, &[e, f, g, h]) in line.iter_mut().zip(second) {
                    let [a, b, c, d] = *pixel;
                    *pixel = [scaled(a, b), scaled(c, d), scaled(e, f), scaled(g, h)];
                }
            }
        }
        if let Some(conversion) = &self.conversion {
            conversion.apply(line.as_flattened_mut(), self.color_type & 2 == 0);
        }
    }

    /// The pixels of samples that `COUNT` share a byte of, the first in its
    /// highest bits, from the last on: none is written over a byte still to
    /// come. O(pixels).
    fn unpack<const COUNT: usize>(&self, line: &mut [Pixel]) {
        let depth = 8 / COUNT;
        for i in (0..line.len().div_ceil(COUNT)).rev() {
            let byte = usize::from(line[i][0]);
            let end = line.len().min((i + 1) * COUNT);
            for (j, pixel) in line[i * COUNT..end].iter_mut().enumerate() {
                *pixel = self.table[byte >> (8 - depth * (j + 1)) & ((1 << depth) - 1)];
            }
        }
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

/// The palette, its alpha from `tRNS`; entries past the palette are opaque
/// black, as libpng's zero-filled palette makes them. O(256).
fn palette(metadata: &Metadata) -> [Pixel; 256] {
    let mut entries = [[0, 0, 0, 255]; 256];
    let colors = metadata.palette.unwrap_or_default().as_chunks::<3>().0;
    for (entry, color) in entries.iter_mut().zip(colors) {
        entry[..3].copy_from_slice(color);
    }
    let alphas = metadata.transparency.unwrap_or_default();
    if alphas.len() <= colors.len() {
        for (entry, alpha) in entries.iter_mut().zip(alphas) {
            entry[3] = *alpha;
        }
    }
    entries
}

/// The pixels of the gray samples of `depth` bits, of those of 16 rounded to 8,
/// the one of `key` transparent. O(256).
fn grays(depth: u8, key: u64) -> [Pixel; 256] {
    let most = (1 << depth.min(8)) - 1;
    std::array::from_fn(|sample| {
        let gray = (sample.min(most) * 255 / most) as u8;
        let transparent = depth <= 8 && sample as u64 == key;
        [gray, gray, gray, if transparent { 0 } else { 255 }]
    })
}

/// The transparent sample of a gray image or the three of a truecolor one, as
/// [`Colors`] holds them, from a `tRNS` chunk of the length that the color type
/// gives it; palette alpha is the palette's. O(1).
fn transparent(header: &Header, metadata: &Metadata) -> u64 {
    let samples = match header.color_type {
        0 => 1,
        2 => 3,
        _ => 0,
    };
    let bytes = metadata.transparency.unwrap_or_default();
    if samples == 0 || bytes.len() != 2 * samples {
        return u64::MAX;
    }
    // Below 16 bits, decoders mask the sample to the bit depth, as the
    // PNG specification requires and libpng does.
    let mask = (1 << header.depth) - 1;
    bytes.as_chunks().0.iter().rev().fold(0, |key, &sample| {
        key << header.depth | u64::from(u16::from_be_bytes(sample)) & mask
    })
}

/// A 16-bit sample rounded to 8 bits as libpng's `png_set_scale_16` does:
/// the nearest of V × 255 ÷ 65.535.
#[inline]
fn scale_16(sample: u16) -> u8 {
    ((u32::from(sample) + 128) / 257) as u8
}

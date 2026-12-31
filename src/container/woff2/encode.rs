//! The WOFF2 encoder: a font or collection's tables, each once, `glyf`,
//! `loca`, and `hmtx` transformed where that loses nothing, in one Brotli
//! stream.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use super::super::super::tables::glyf::{
    ON_CURVE, OVERLAP_SIMPLE, REPEAT, SHORT_LOCA, X_SAME_OR_POSITIVE, X_SHORT, Y_SAME_OR_POSITIVE,
    Y_SHORT,
};
use super::super::super::tables::{Directory, Error, Reader, Result, Tag, slice, u16_at};
use super::super::{Format, faces, format, open, unpack};
use super::{GLYF, HEAD, HHEA, HMTX, KNOWN, LOCA, components};
use crate::compress::{Limits, to_brotli_with_work};

const DSIG: Tag = Tag::new(b"DSIG");

/// The flag of a simple glyph's points that OpenType 1.9 reserves, which some
/// programs take for cubic curves.
const RESERVED: u8 = 0x80;

/// A table of the file.
struct Table<'a> {
    tag: Tag,
    original: &'a [u8],
    /// Its length in the font that a decoder makes.
    length: u32,
    /// What the stream holds of it.
    stored: Cow<'a, [u8]>,
    transformed: bool,
}

impl Table<'_> {
    fn transform(&mut self, stored: Vec<u8>) {
        self.stored = Cow::Owned(stored);
        self.transformed = true;
    }
}

/// The WOFF2 file of the font file `data`: of a collection, one of all its
/// faces, which keep sharing the tables they share, but `glyf` and `loca`
/// only as a pair. It says all that the font says, but for the signature of
/// a `DSIG` table, which no longer holds and is left out; bit 11 of `head`'s
/// `flags` tells that the font went through this. The metadata and private
/// data of a WOFF or WOFF2 file are left out too. A font past
/// [`Limits::MAX_FONT`] is rejected, as is one that shrinks so far that
/// [`Limits::font`] refuses the file. O(n) for n bytes of the font, by
/// [`crate::compress::to_brotli`]'s work for each.
pub fn to_woff2(data: &[u8]) -> Result<Vec<u8>> {
    let data = &*unpack(data)?;
    let mut tables: Vec<Table> = Vec::new();
    // Each face's version and tables, as in the file.
    let mut listed: Vec<(u32, Vec<u16>)> = Vec::new();
    let mut places = HashMap::new();
    let (count, collection) = (faces(data)?, format(data)? == Format::Collection);
    let mut size = if collection {
        12 + 4 * u64::from(count)
    } else {
        0
    };
    for face in 0..count {
        let directory = Directory::parse(data, open(data, face)?.offset)?;
        let mut records = directory.records(data);
        records.retain(|record| record.tag != DSIG);
        // Right after `glyf` comes its `loca` (section 5.5).
        records.sort_by_key(|record| match record.tag {
            LOCA => (GLYF, 1),
            tag => (tag, 0),
        });
        size += 12 + 16 * records.len() as u64;
        // Faces share a `glyf` and its `loca` both or neither. Section 4.2 has an
        // encoder reject faces that share one only: here each gets its own pair.
        let place = |tag| {
            let record = records.iter().find(|record| record.tag == tag);
            record.map(|record| (record.offset, record.length))
        };
        let outlines = (place(GLYF), place(LOCA));
        let mut indices = Vec::with_capacity(records.len());
        for record in records {
            let outlines = matches!(record.tag, GLYF | LOCA).then_some(outlines);
            let place = (record.tag, record.offset, record.length, outlines);
            let index = *places.entry(place).or_insert(tables.len());
            if index == tables.len() {
                let table = slice(data, record.offset as usize, record.length as usize)?;
                size += u64::from(record.length).next_multiple_of(4);
                tables.push(Table {
                    tag: record.tag,
                    original: table,
                    length: record.length,
                    stored: Cow::Borrowed(table),
                    transformed: false,
                });
            }
            indices.push(index as u16);
        }
        listed.push((directory.version, indices));
        if size > Limits::MAX_FONT || listed.len().max(tables.len()) > 0xffff {
            return Err(Error::Limit("font file size"));
        }
    }
    let glyf_limits = transform(&mut tables, &listed);
    let mut stream = Vec::new();
    let mut hints = Vec::new();
    let mut rebuilt_hmtx = 0u64;
    let mut reconstructed_size = size;
    let mut glyf_iter = glyf_limits.iter();
    for table in &tables {
        let base = stream.len();
        if base > 0 {
            hints.push(base);
        }
        stream.extend(&*table.stored);
        let stored_len = table.stored.len();
        if table.tag == GLYF && table.transformed && stored_len >= 36 {
            let mut cur = 36usize;
            for i in 0..7 {
                let off = base + 8 + 4 * i;
                let sl = u32::from_be_bytes(stream[off..off + 4].try_into().unwrap()) as usize;
                if cur < stored_len {
                    hints.push(base + cur);
                }
                let Some(next) = cur.checked_add(sl) else {
                    break;
                };
                cur = next;
            }
        }
        if table.tag == HMTX && table.transformed {
            rebuilt_hmtx += u64::from(table.length);
        }
        let orig_padded = (table.original.len() as u64).next_multiple_of(4);
        size -= orig_padded;
        size += u64::from(table.length).next_multiple_of(4);
        reconstructed_size -= orig_padded;
        let recon_len = if table.tag == GLYF && table.transformed {
            glyf_iter
                .next()
                .map_or(u64::from(table.length), |&(_, r2)| r2)
        } else {
            u64::from(table.length)
        };
        reconstructed_size += recon_len.next_multiple_of(4);
    }
    if size > Limits::MAX_FONT || reconstructed_size > Limits::MAX_FONT {
        return Err(Error::Limit("font file size"));
    }
    let stream_uncompressed = stream.len() as u64;
    let (stream, brotli_work) = to_brotli_with_work(&stream, &hints);

    let flavor = match listed[..] {
        [(version, _)] if !collection => version.to_be_bytes(),
        _ => *b"ttcf",
    };
    let mut out = Vec::with_capacity(48 + tables.len() * 16);
    out.extend(b"wOF2");
    out.extend(flavor);
    // The file's length, once it is known.
    out.extend([0; 4]);
    out.extend((tables.len() as u16).to_be_bytes());
    out.extend([0; 2]);
    out.extend((size as u32).to_be_bytes());
    out.extend((stream.len() as u32).to_be_bytes());
    // Version 0.0, and no metadata or private data.
    out.extend([0; 4 + 12 + 8]);
    for table in &tables {
        let known = KNOWN.iter().position(|&known| *known == table.tag.0);
        // `glyf` and `loca` are transformed by version 0 and kept by 3; any
        // other table is kept by 0, and `hmtx` transformed by 1.
        let version = match (matches!(table.tag, GLYF | LOCA), table.transformed) {
            (true, true) | (false, false) => 0,
            (true, false) => 3,
            (false, true) => 1,
        };
        out.push(version << 6 | known.unwrap_or(63) as u8);
        if known.is_none() {
            out.extend(table.tag.0);
        }
        push_base128(&mut out, table.length);
        if table.transformed {
            push_base128(&mut out, table.stored.len() as u32);
        }
    }
    if collection {
        // The collection's own version.
        out.extend(slice(data, 4, 4)?);
        push_u255(&mut out, listed.len() as u16);
        for (version, indices) in &listed {
            push_u255(&mut out, indices.len() as u16);
            out.extend(version.to_be_bytes());
            for &index in indices {
                push_u255(&mut out, index);
            }
        }
    }
    let final_len = (out.len() + stream.len()).next_multiple_of(4);
    out.reserve_exact(final_len - out.len());
    out.extend_from_slice(&stream);
    out.resize(final_len, 0);
    let length = out.len() as u32;
    out[8..12].copy_from_slice(&length.to_be_bytes());
    let limits = Limits::font(out.len());
    if brotli_work > limits.work || stream_uncompressed + rebuilt_hmtx > limits.output {
        return Err(Error::Limit("what readers decode of so small a file"));
    }
    let mut left = limits.output;
    for (bound, rebuilt_2) in glyf_limits {
        if bound > left {
            return Err(Error::Limit("what readers decode of so small a file"));
        }
        left -= rebuilt_2;
    }
    Ok(out)
}

/// Transforms the `glyf` and `loca` of the faces `listed`, and the `hmtx` of
/// a font of one face, those that a transform would change kept as they are,
/// and marks each `head`. Returns `(bound, rebuilt_2_len)` for each
/// transformed `glyf` for [`Limits::font`] checking. O(n) for n bytes of these
/// tables.
fn transform(tables: &mut [Table], listed: &[(u32, Vec<u16>)]) -> Vec<(u64, u64)> {
    let mut seen = HashSet::new();
    let mut glyf_limits = Vec::new();
    for (_, indices) in listed {
        let find = |tag| {
            let mut indices = indices.iter().map(|&index| usize::from(index));
            indices.find(|&index| tables[index].tag == tag)
        };
        let field = |tag, at| u16_at(tables[find(tag)?].original, at).ok();
        let (glyf, loca, hmtx) = (find(GLYF), find(LOCA), find(HMTX));
        let (long, advances) = (field(HEAD, 50), field(HHEA, 34));
        let (Some(glyf), Some(loca), Some(long)) = (glyf, loca, long) else {
            continue;
        };
        if !seen.insert(glyf) {
            continue;
        }
        let [glyphs, offsets] = [glyf, loca].map(|index| tables[index].original);
        let long = long != 0;
        let Ok((streams, rebuilt)) = transform_glyf(glyphs, offsets, long) else {
            continue;
        };
        if rebuilt.long != long {
            // The `head` of several faces may serve a short `loca` as well.
            let ([_], Some(head)) = (listed, find(HEAD)) else {
                continue;
            };
            tables[head].stored.to_mut()[51] = 1;
            tables[loca].length *= 2;
        }
        glyf_limits.push((rebuilt.bound, rebuilt.rebuilt_2_len));
        tables[glyf].length = rebuilt.length;
        tables[glyf].transform(streams);
        tables[loca].transform(Vec::new());
        // Decoders in use read the bearings only beside the first face that
        // lists a `glyf`, so a collection keeps its `hmtx`.
        if let ([_], Some(hmtx), Some(advances)) = (listed, hmtx, advances) {
            let table = tables[hmtx].original;
            let given = given_bearings(table, advances, &rebuilt.x_minima);
            if given != 0 {
                tables[hmtx].transform(transform_hmtx(table, advances, given));
            }
        }
    }
    for table in tables.iter_mut().filter(|table| table.tag == HEAD) {
        if table.original.len() > 16 {
            table.stored.to_mut()[16] |= 1 << (11 - 8);
        }
    }
    glyf_limits
}

/// Appends a UIntBase128. O(1).
fn push_base128(out: &mut Vec<u8>, value: u32) {
    let groups = (value | 1).ilog2() / 7;
    for group in (0..=groups).rev() {
        let more = if group > 0 { 0x80 } else { 0 };
        out.push(more | (value >> (7 * group)) as u8 & 0x7f);
    }
}

/// Appends a 255UInt16 in the fewest bytes. O(1).
fn push_u255(out: &mut Vec<u8>, value: u16) {
    match value {
        0..253 => out.push(value as u8),
        253..506 => out.extend([255, (value - 253) as u8]),
        506..762 => out.extend([254, (value - 506) as u8]),
        _ => {
            out.push(253);
            out.extend(value.to_be_bytes());
        }
    }
}

/// The streams of a transformed `glyf` (section 5.1), in their order.
#[derive(Default)]
struct Streams {
    contours: Vec<u8>,
    points: Vec<u8>,
    flags: Vec<u8>,
    glyphs: Vec<u8>,
    composites: Vec<u8>,
    boxes: Vec<u8>,
    instructions: Vec<u8>,
}

/// What `woff2_decompress`, FreeType, and browsers rebuild of a `glyf`,
/// each glyph on four bytes.
struct Aligned {
    length: u32,
    /// Total 2-byte-aligned rebuilt `glyf` length (matching `reconstruct_glyf`).
    rebuilt_2_len: u64,
    /// Upper bound checked by `reconstruct_glyf` against [`Limits::font`].
    bound: u64,
    /// Whether its offsets take four bytes. The transform must say so: these
    /// decoders cut off offsets that do not fit in two.
    long: bool,
    x_minima: Vec<i16>,
}

/// Lookup table mapping `(flag & 0x36)` to `(x_byte_len, y_byte_len)`.
const XY_BYTE_LEN: [(u8, u8); 64] = {
    let mut t = [(0u8, 0u8); 64];
    let mut f = 0usize;
    while f < 64 {
        let xl = if f & (X_SHORT as usize) != 0 {
            1
        } else if f & (X_SAME_OR_POSITIVE as usize) != 0 {
            0
        } else {
            2
        };
        let yl = if f & (Y_SHORT as usize) != 0 {
            1
        } else if f & (Y_SAME_OR_POSITIVE as usize) != 0 {
            0
        } else {
            2
        };
        t[f] = (xl, yl);
        f += 1;
    }
    t
};

/// Returns the encoded length in bytes of a packed TrueType flag run of
/// length `run_len`. O(1).
#[inline(always)]
fn flush_run_fast(run_len: usize) -> usize {
    if run_len <= 2 {
        run_len
    } else if run_len <= 256 {
        2
    } else {
        let full = run_len >> 8;
        let rem = run_len & 255;
        (full << 1) + if rem > 2 { 2 } else { rem }
    }
}

/// The transform of a `glyf` with its `loca`, whose offsets are `long` or
/// short, and what decoders make of it. What they could not give back is an
/// error: glyphs that end early, or out of order, or no contours in a box.
/// So are points that take more bytes than `glyf`, where one that lies on
/// the last takes none. O(n) for n bytes.
fn transform_glyf(glyf: &[u8], loca: &[u8], long: bool) -> Result<(Vec<u8>, Aligned)> {
    const COUNT: Error = Error::Malformed("loca length");
    let size = if long { 4 } else { 2 };
    let count = (loca.len() / size).checked_sub(1).ok_or(COUNT)?;
    let glyphs = u16::try_from(count).map_err(|_| COUNT)?;
    if !loca.len().is_multiple_of(size) {
        return Err(COUNT);
    }
    let read_loca = |idx: usize| -> usize {
        if long {
            u32::from_be_bytes(loca[4 * idx..4 * idx + 4].try_into().unwrap()) as usize
        } else {
            usize::from(u16::from_be_bytes([loca[2 * idx], loca[2 * idx + 1]])) * 2
        }
    };
    let mut start = read_loca(0);
    if start > glyf.len() {
        return Err(Error::Malformed("loca back or past glyf"));
    }
    let mut streams = Streams {
        contours: Vec::with_capacity(2 * count),
        points: Vec::with_capacity(count * 2),
        flags: Vec::with_capacity(glyf.len() / 3 + 64),
        glyphs: Vec::with_capacity(glyf.len() / 2 + 64),
        composites: Vec::new(),
        boxes: Vec::new(),
        instructions: Vec::new(),
    };
    let mut box_bitmap = vec![0u8; 4 * count.div_ceil(32)];
    let mut overlap = vec![0u8; count.div_ceil(8)];
    let mut x_minima = Vec::with_capacity(count);
    let mut scratch_flags = Vec::with_capacity(256);
    let mut rebuilt_2_len = 0u64;
    let mut rebuilt_4_len = 0usize;

    for index in 0..count {
        let next = read_loca(index + 1);
        if next < start || next > glyf.len() {
            return Err(Error::Malformed("loca back or past glyf"));
        }
        let gslice = &glyf[start..next];
        start = next;
        if streams.flags.len() + streams.glyphs.len() > glyf.len() {
            return Err(Error::Limit("points of a glyf transform"));
        }
        let (byte, bit) = (index >> 3, 0x80u8 >> (index & 7));
        let mut contours = 0i16;
        let mut glyph_len = 0usize;
        let mut x_min = 0i16;
        if !gslice.is_empty() {
            if gslice.len() < 10 {
                return Err(Error::Malformed("glyph header"));
            }
            let raw_contours = i16::from_be_bytes([gslice[0], gslice[1]]);
            let gbounds = [
                i16::from_be_bytes([gslice[2], gslice[3]]),
                i16::from_be_bytes([gslice[4], gslice[5]]),
                i16::from_be_bytes([gslice[6], gslice[7]]),
                i16::from_be_bytes([gslice[8], gslice[9]]),
            ];
            let body = &gslice[10..];
            // Any negative count is a composite's.
            contours = raw_contours.max(-1);
            let computed = match contours {
                0 if gbounds != [0; 4] => {
                    return Err(Error::Malformed("box of no contours"));
                }
                0 => Some([0; 4]),
                1.. => {
                    let (computed, overlaps, packed_len) =
                        transform_simple(&mut streams, body, contours, &mut scratch_flags)?;
                    if overlaps {
                        overlap[byte] |= bit;
                    }
                    glyph_len = packed_len;
                    x_min = gbounds[0];
                    computed
                }
                _ => {
                    glyph_len = transform_composite(&mut streams, Reader::new(body))?;
                    x_min = gbounds[0];
                    None
                }
            };
            if computed != Some(gbounds) {
                box_bitmap[byte] |= bit;
                let bounds = gbounds.map(i16::to_be_bytes);
                streams.boxes.extend_from_slice(bounds.as_flattened());
            }
        }
        streams.contours.extend_from_slice(&contours.to_be_bytes());
        x_minima.push(x_min);
        rebuilt_2_len += glyph_len.next_multiple_of(2) as u64;
        rebuilt_4_len += glyph_len.next_multiple_of(4);
    }
    let bound = 13 * count as u64
        + 2 * streams.points.len() as u64
        + streams.instructions.len() as u64
        + 5 * streams.flags.len() as u64
        + streams.composites.len() as u64;
    if bound > Limits::MAX_FONT || rebuilt_2_len > bound {
        return Err(Error::Limit("decoded font size"));
    }
    let overlaps = overlap.iter().any(|&byte| byte != 0);
    let boxes_len = box_bitmap.len() + streams.boxes.len();
    let long = long || rebuilt_4_len > SHORT_LOCA;
    let total_stream_bytes = streams.contours.len()
        + streams.points.len()
        + streams.flags.len()
        + streams.glyphs.len()
        + streams.composites.len()
        + boxes_len
        + streams.instructions.len()
        + if overlaps { overlap.len() } else { 0 };
    let mut out = Vec::with_capacity(8 + 28 + total_stream_bytes);
    for field in [0u16, overlaps.into(), glyphs, long.into()] {
        out.extend_from_slice(&field.to_be_bytes());
    }
    for stream_len in [
        streams.contours.len(),
        streams.points.len(),
        streams.flags.len(),
        streams.glyphs.len(),
        streams.composites.len(),
        boxes_len,
        streams.instructions.len(),
    ] {
        out.extend_from_slice(&(stream_len as u32).to_be_bytes());
    }
    out.extend_from_slice(&streams.contours);
    out.extend_from_slice(&streams.points);
    out.extend_from_slice(&streams.flags);
    out.extend_from_slice(&streams.glyphs);
    out.extend_from_slice(&streams.composites);
    out.extend_from_slice(&box_bitmap);
    out.extend_from_slice(&streams.boxes);
    out.extend_from_slice(&streams.instructions);
    if overlaps {
        out.extend_from_slice(&overlap);
    }
    let aligned = Aligned {
        length: rebuilt_4_len as u32,
        rebuilt_2_len,
        bound,
        long,
        x_minima,
    };
    Ok((out, aligned))
}

/// Adds a simple glyph of `contours` contours, whose data starts at `body`,
/// in a fused lockstep X+Y pass with direct pointer writes into `streams`,
/// returning `(computed_box, overlaps, rebuilt_glyph_len)`. O(p) for p points.
#[inline]
fn transform_simple(
    streams: &mut Streams,
    body: &[u8],
    contours: i16,
    flags: &mut Vec<u8>,
) -> Result<(Option<[i16; 4]>, bool, usize)> {
    let n_contours = contours as usize;
    let hdr_bytes = n_contours * 2 + 2;
    if body.len() < hdr_bytes {
        return Err(Error::Malformed("contour ends"));
    }
    let mut total = 0u16;
    streams.points.reserve(n_contours * 3);
    for i in 0..n_contours {
        let end_pt = u16::from_be_bytes([body[2 * i], body[2 * i + 1]]);
        let points = end_pt
            .checked_add(1)
            .and_then(|e| e.checked_sub(total))
            .ok_or(Error::Malformed("contour ends"))?;
        push_u255(&mut streams.points, points);
        total += points;
    }
    let total = usize::from(total);
    let instructions = usize::from(u16::from_be_bytes([
        body[n_contours * 2],
        body[n_contours * 2 + 1],
    ]));
    let prog_end = hdr_bytes
        .checked_add(instructions)
        .ok_or(Error::Malformed("instructions"))?;
    if prog_end > body.len() {
        return Err(Error::Malformed("instructions"));
    }
    let program = &body[hdr_bytes..prog_end];

    // Pass 1: expand RLE flags and tally exact X and Y byte lengths.
    flags.clear();
    flags.reserve(total);
    let mut pos = prog_end;
    let blen = body.len();
    let mut x_bytes = 0usize;
    let mut y_bytes = 0usize;
    while flags.len() < total {
        if pos >= blen {
            return Err(Error::Malformed("flags eof"));
        }
        // SAFETY: `pos < blen`.
        let flag = unsafe { *body.get_unchecked(pos) };
        pos += 1;
        if flag & RESERVED != 0 {
            // The transform has no place for it.
            return Err(Error::Malformed("reserved point flag"));
        }
        let count = if flag & REPEAT != 0 {
            if pos >= blen {
                return Err(Error::Malformed("repeat eof"));
            }
            // SAFETY: `pos < blen`.
            let r = unsafe { *body.get_unchecked(pos) };
            pos += 1;
            1 + usize::from(r)
        } else {
            1
        };
        if flags.len() + count > total {
            return Err(Error::Malformed("flags past the points"));
        }
        let (xl, yl) = XY_BYTE_LEN[usize::from(flag & 0x36)];
        x_bytes += count * usize::from(xl);
        y_bytes += count * usize::from(yl);
        if count == 1 {
            flags.push(flag);
        } else {
            let old = flags.len();
            // SAFETY: `flags.reserve(total)` and `old + count <= total`.
            unsafe {
                std::ptr::write_bytes(flags.as_mut_ptr().add(old), flag, count);
                flags.set_len(old + count);
            }
        }
    }
    // Single overflow-checked bounds check for all X and Y bytes of this glyph.
    if pos
        .checked_add(x_bytes)
        .and_then(|s| s.checked_add(y_bytes))
        .is_none_or(|end| end > blen)
    {
        return Err(Error::Malformed("xy eof"));
    }

    let overlaps = flags.first().is_some_and(|&f| f & OVERLAP_SIMPLE != 0);

    // Reserve worst-case room once (1 flag byte and up to 4 coordinate bytes per point).
    streams.flags.reserve(total);
    streams.glyphs.reserve(total * 4 + 4);
    // SAFETY: reservations above cover all writes below.
    let mut fp = unsafe { streams.flags.as_mut_ptr().add(streams.flags.len()) };
    // SAFETY: reservations above cover all writes below.
    let mut gp = unsafe { streams.glyphs.as_mut_ptr().add(streams.glyphs.len()) };

    // Pass 2: fused lockstep X + Y decode, triplet pointer write, bounds, and rebuilt length.
    // SAFETY: `pos + x_bytes + y_bytes <= blen`.
    let mut xp = unsafe { body.as_ptr().add(pos) };
    // SAFETY: `pos + x_bytes + y_bytes <= blen`.
    let mut yp = unsafe { body.as_ptr().add(pos + x_bytes) };
    let mut ax = 0i32;
    let mut ay = 0i32;
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    let mut packed_flags_len = 0usize;
    let mut packed_xy_len = 0usize;
    let mut run_flag = 0u8;
    let mut run_len = 0usize;

    let fl_ptr = flags.as_ptr();
    // SAFETY: `flags.len() == total`, `x_bytes`/`y_bytes` match the exact
    // consumed bytes verified above, and `streams.flags`/`streams.glyphs` have
    // spare capacity for `total` and `total * 4 + 4` bytes respectively.
    unsafe {
        for idx in 0..total {
            let flag = *fl_ptr.add(idx);
            let dx = if flag & X_SHORT != 0 {
                let v = i32::from(*xp);
                xp = xp.add(1);
                if flag & X_SAME_OR_POSITIVE != 0 {
                    v
                } else {
                    -v
                }
            } else if flag & X_SAME_OR_POSITIVE != 0 {
                0
            } else {
                let v = i32::from(i16::from_be_bytes([*xp, *xp.add(1)]));
                xp = xp.add(2);
                v
            };
            let dy = if flag & Y_SHORT != 0 {
                let v = i32::from(*yp);
                yp = yp.add(1);
                if flag & Y_SAME_OR_POSITIVE != 0 {
                    v
                } else {
                    -v
                }
            } else if flag & Y_SAME_OR_POSITIVE != 0 {
                0
            } else {
                let v = i32::from(i16::from_be_bytes([*yp, *yp.add(1)]));
                yp = yp.add(2);
                v
            };

            write_triplet_ptr(&mut fp, &mut gp, dx, dy, flag & ON_CURVE != 0);

            ax += dx;
            ay += dy;
            if ax < min_x {
                min_x = ax;
            }
            if ax > max_x {
                max_x = ax;
            }
            if ay < min_y {
                min_y = ay;
            }
            if ay > max_y {
                max_y = ay;
            }

            let (x_bits, x_len) = if dx == 0 {
                (X_SAME_OR_POSITIVE, 0)
            } else if dx.unsigned_abs() <= 255 {
                (
                    if dx > 0 {
                        X_SHORT | X_SAME_OR_POSITIVE
                    } else {
                        X_SHORT
                    },
                    1,
                )
            } else {
                (0, 2)
            };
            let (y_bits, y_len) = if dy == 0 {
                (Y_SAME_OR_POSITIVE, 0)
            } else if dy.unsigned_abs() <= 255 {
                (
                    if dy > 0 {
                        Y_SHORT | Y_SAME_OR_POSITIVE
                    } else {
                        Y_SHORT
                    },
                    1,
                )
            } else {
                (0, 2)
            };
            packed_xy_len += x_len + y_len;

            let mut pflag = (flag & ON_CURVE) | x_bits | y_bits;
            if idx == 0 && overlaps {
                pflag |= OVERLAP_SIMPLE;
            }
            if pflag == run_flag && run_len > 0 {
                run_len += 1;
            } else {
                if run_len > 0 {
                    packed_flags_len += flush_run_fast(run_len);
                }
                run_flag = pflag;
                run_len = 1;
            }
        }
        let new_flen = fp.offset_from(streams.flags.as_ptr()) as usize;
        let new_glen = gp.offset_from(streams.glyphs.as_ptr()) as usize;
        streams.flags.set_len(new_flen);
        streams.glyphs.set_len(new_glen);
    }
    if run_len > 0 {
        packed_flags_len += flush_run_fast(run_len);
    }
    push_u255(&mut streams.glyphs, instructions as u16);
    if instructions > 0 {
        streams.instructions.extend_from_slice(program);
    }

    let rebuilt_len = 10 + 2 * n_contours + 2 + instructions + packed_flags_len + packed_xy_len;
    let bounds = if total == 0 {
        None
    } else if min_x >= i32::from(i16::MIN)
        && max_x <= i32::from(i16::MAX)
        && min_y >= i32::from(i16::MIN)
        && max_y <= i32::from(i16::MAX)
    {
        Some([min_x as i16, min_y as i16, max_x as i16, max_y as i16])
    } else {
        None
    };
    Ok((bounds, overlaps, rebuilt_len))
}

/// Adds a composite glyph, which `reader` holds from its components on, and
/// returns its rebuilt byte length. O(n) for n bytes.
fn transform_composite(streams: &mut Streams, mut reader: Reader) -> Result<usize> {
    let (length, instructed) = components(reader)?;
    streams.composites.extend(reader.bytes(length)?);
    let mut rebuilt = 10 + length;
    if instructed {
        let instructions = reader.u16()?;
        push_u255(&mut streams.glyphs, instructions);
        let program = reader.bytes(instructions.into())?;
        streams.instructions.extend(program);
        rebuilt += 2 + usize::from(instructions);
    }
    Ok(rebuilt)
}

/// Appends a point that lies `(dx, dy)` from the last to raw pointers `fp`
/// (flags) and `gp` (coordinates), as the first row of section 5.2's table
/// that holds it. O(1).
///
/// # Safety
/// Caller must ensure `fp` has room for 1 byte and `gp` has room for 4 bytes.
#[inline(always)]
unsafe fn write_triplet_ptr(fp: &mut *mut u8, gp: &mut *mut u8, dx: i32, dy: i32, on: bool) {
    let x = dx.unsigned_abs();
    let y = dy.unsigned_abs();
    let x_sign = u32::from(dx > 0);
    let y_sign = u32::from(dy > 0);
    let signs = x_sign | (y_sign << 1);
    let on_bit = if on { 0u8 } else { 0x80u8 };
    // Fast path: 1-byte triplets (~75-85 % of font outline points).
    if x == 0 && y < 1280 {
        // SAFETY: caller reserved 1 flag byte and >= 1 coordinate byte.
        unsafe {
            **fp = ((y >> 8 << 1) | y_sign) as u8 | on_bit;
            *fp = (*fp).add(1);
            **gp = y as u8;
            *gp = (*gp).add(1);
        }
        return;
    }
    if y == 0 && x < 1280 {
        // SAFETY: caller reserved 1 flag byte and >= 1 coordinate byte.
        unsafe {
            **fp = (10 + ((x >> 8 << 1) | x_sign)) as u8 | on_bit;
            *fp = (*fp).add(1);
            **gp = x as u8;
            *gp = (*gp).add(1);
        }
        return;
    }
    if x <= 64 && y <= 64 {
        let xm = x - 1;
        let ym = y - 1;
        let row = 20 + ((xm >> 4) << 4) + ((ym >> 4) << 2) + signs;
        // SAFETY: caller reserved 1 flag byte and >= 1 coordinate byte.
        unsafe {
            **fp = row as u8 | on_bit;
            *fp = (*fp).add(1);
            **gp = (((xm & 15) << 4) | (ym & 15)) as u8;
            *gp = (*gp).add(1);
        }
        return;
    }
    if x <= 768 && y <= 768 {
        let xm = x - 1;
        let ym = y - 1;
        let row = 84 + 12 * (xm >> 8) + 4 * (ym >> 8) + signs;
        // SAFETY: caller reserved 1 flag byte and >= 2 coordinate bytes.
        unsafe {
            **fp = row as u8 | on_bit;
            *fp = (*fp).add(1);
            **gp = xm as u8;
            *(*gp).add(1) = ym as u8;
            *gp = (*gp).add(2);
        }
        return;
    }
    if x < 4096 && y < 4096 {
        let data = (x << 12) | y;
        // SAFETY: caller reserved 1 flag byte and >= 3 coordinate bytes.
        unsafe {
            **fp = (120 + signs) as u8 | on_bit;
            *fp = (*fp).add(1);
            **gp = (data >> 16) as u8;
            *(*gp).add(1) = (data >> 8) as u8;
            *(*gp).add(2) = data as u8;
            *gp = (*gp).add(3);
        }
        return;
    }
    // SAFETY: caller reserved 1 flag byte and >= 4 coordinate bytes.
    unsafe {
        **fp = (124 + signs) as u8 | on_bit;
        *fp = (*fp).add(1);
        let bytes = ((x << 16) | y).to_be_bytes();
        (*gp).cast::<[u8; 4]>().write_unaligned(bytes);
        *gp = (*gp).add(4);
    }
}

#[cfg(test)]
fn push_triplet(flags: &mut Vec<u8>, glyphs: &mut Vec<u8>, delta: [i32; 2], on: bool) {
    flags.reserve(1);
    glyphs.reserve(4);
    // SAFETY: reserved 1 byte in `flags` and 4 bytes in `glyphs`.
    unsafe {
        let mut fp = flags.as_mut_ptr().add(flags.len());
        let mut gp = glyphs.as_mut_ptr().add(glyphs.len());
        write_triplet_ptr(&mut fp, &mut gp, delta[0], delta[1], on);
        let fl = fp.offset_from(flags.as_ptr()) as usize;
        let gl = gp.offset_from(glyphs.as_ptr()) as usize;
        flags.set_len(fl);
        glyphs.set_len(gl);
    }
}

/// The side bearings of `hmtx` that the glyphs' `x_minima` give, as the
/// flags of its transform (section 5.4): bit 0 for those of the first
/// `advances` glyphs, bit 1 for those of the others. O(g) for g glyphs.
fn given_bearings(hmtx: &[u8], advances: u16, x_minima: &[i16]) -> u8 {
    let advances = usize::from(advances);
    let (Some((metrics, rest)), Some((first, others))) = (
        hmtx.split_at_checked(4 * advances),
        x_minima.split_at_checked(advances),
    ) else {
        return 0;
    };
    if advances == 0 || rest.len() != 2 * others.len() {
        return 0;
    }
    let equal = |(bearing, x_min): (&[u8], &i16)| *bearing == x_min.to_be_bytes();
    let first = metrics
        .chunks_exact(4)
        .map(|metric| &metric[2..])
        .zip(first)
        .all(equal);
    let others = !others.is_empty() && rest.chunks_exact(2).zip(others).all(equal);
    u8::from(first) | u8::from(others) << 1
}

/// The transform of an `hmtx` of `advances` advances without the side
/// bearings that are `given`. O(n) for n bytes.
fn transform_hmtx(hmtx: &[u8], advances: u16, given: u8) -> Vec<u8> {
    let (metrics, rest) = hmtx.split_at(4 * usize::from(advances));
    let mut out = vec![given];
    out.extend(metrics.chunks_exact(4).flat_map(|metric| &metric[..2]));
    if given & 1 == 0 {
        out.extend(metrics.chunks_exact(4).flat_map(|metric| &metric[2..]));
    }
    if given & 2 == 0 {
        out.extend(rest);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::super::super::outline::glyf::tests::simple_glyph;
    use super::super::super::super::tables::tests::Bytes;
    use super::super::super::super::tables::u32_at;
    use super::super::super::{Sfnt, faces, write};
    use super::super::{base128, header, reconstruct_hmtx, triplet, u255};
    use super::*;

    #[test]
    fn writes_integers_that_the_decoder_reads() {
        for value in [0, 1, 127, 128, 16_383, 16_384, 1 << 28, u32::MAX] {
            let mut out = Vec::new();
            push_base128(&mut out, value);
            assert_eq!(base128(&mut Reader::new(&out)), Ok(value));
        }
        for value in 0..=u16::MAX {
            let mut out = Vec::new();
            push_u255(&mut out, value);
            assert_eq!(u255(&mut Reader::new(&out)), Ok(value));
            assert_eq!(
                out.len(),
                [3, 2, 1][(value < 762) as usize + (value < 253) as usize]
            );
        }
    }

    #[test]
    fn writes_deltas_as_triplets_that_the_decoder_reads() {
        let sizes = [
            0, 1, 16, 17, 64, 65, 255, 256, 768, 769, 1279, 1280, 4095, 4096, 32_767,
        ];
        let deltas = || sizes.iter().flat_map(|&size: &i32| [size, -size]);
        for (x, y) in deltas().flat_map(|x| deltas().map(move |y| (x, y))) {
            let (mut flags, mut glyphs) = (Vec::new(), Vec::new());
            push_triplet(&mut flags, &mut glyphs, [x, y], x < y);
            assert_eq!(flags[0] & 0x80 == 0, x < y);
            let mut reader = Reader::new(&glyphs);
            assert_eq!(triplet(flags[0], &mut reader), Ok((x, y)));
            assert_eq!(reader.remaining(), 0);
        }
    }

    #[test]
    fn leaves_out_the_side_bearings_that_the_glyphs_give() {
        // Two advances, 500 and 600, for four glyphs.
        let hmtx = |bearings: [i16; 4]| {
            let mut out = Bytes::default();
            out.u16(500).i16(bearings[0]).u16(600).i16(bearings[1]);
            out.i16(bearings[2]).i16(bearings[3]);
            out.0
        };
        let x_minima = [10, -20, 0, 40];
        for (bearings, given) in [
            ([10, -20, 0, 40], 3),
            ([10, -20, 0, 41], 1),
            ([11, -20, 0, 40], 2),
            ([11, -20, 1, 40], 0),
        ] {
            let table = hmtx(bearings);
            assert_eq!(given_bearings(&table, 2, &x_minima), given);
            if given != 0 {
                let stored = transform_hmtx(&table, 2, given);
                assert_eq!(stored.len(), 5 + 4 * (2 - given.count_ones() as usize));
                let whole = reconstruct_hmtx(&stored, 2, &x_minima, table.len() as u32);
                assert_eq!(whole, Ok(table));
            }
        }
        // More advances than glyphs, or bytes of neither.
        assert_eq!(
            given_bearings(&hmtx([10, -20, 0, 40]), 3, &x_minima[..2]),
            0
        );
        assert_eq!(
            given_bearings(&hmtx([10, -20, 0, 40]), 2, &x_minima[..3]),
            0
        );
    }

    /// A face of `glyphs`, and a `loca` and an `hmtx` for them, whose
    /// bearings are the glyphs' x minima.
    fn face(glyphs: &[Vec<u8>]) -> Sfnt<'static> {
        let [mut glyf, mut loca, mut hmtx] = [(); 3].map(|()| Bytes::default());
        for glyph in glyphs {
            loca.u16((glyf.len() / 2) as u16);
            glyf.bytes(glyph).bytes(&vec![0; glyph.len() % 2]);
            hmtx.u16(500);
            hmtx.bytes(glyph.get(2..4).unwrap_or(&[0; 2]));
        }
        loca.u16((glyf.len() / 2) as u16);
        let count = glyphs.len() as u8;
        let mut hhea = vec![0; 36];
        hhea[35] = count;
        let tables = [
            (b"DSIG", vec![1; 8]),
            (b"glyf", glyf.0),
            (b"head", vec![0; 54]),
            (b"hhea", hhea),
            (b"hmtx", hmtx.0),
            (b"loca", loca.0),
            (b"maxp", vec![0, 0, 0x50, 0, 0, count]),
        ];
        let tables = tables.map(|(tag, table)| (Tag::new(tag), Cow::Owned(table)));
        Sfnt {
            version: 0x0001_0000,
            tables: tables.into(),
        }
    }

    /// The tables of face `index` of what `file` unpacks to, and those that
    /// it holds transformed.
    fn unpacked(file: &[u8], index: u32) -> (Vec<(Tag, Vec<u8>)>, Vec<Tag>) {
        let font = unpack(file).unwrap();
        let face = Sfnt::read(&font, open(&font, index).unwrap().offset).unwrap();
        let tables = face.tables.into_iter();
        let entries = header(file).unwrap().entries;
        let transformed = entries.iter().filter(|entry| entry.transformed);
        (
            tables
                .map(|(tag, table)| (tag, table.into_owned()))
                .collect(),
            transformed.map(|entry| entry.tag).collect(),
        )
    }

    /// The tables of `face` as a WOFF2 gives them back that keeps the bytes
    /// of all: without `DSIG`, and with bit 11 of `head`'s `flags`.
    fn kept(face: &Sfnt) -> Vec<(Tag, Vec<u8>)> {
        let tables = face.tables.iter().filter(|(tag, _)| **tag != DSIG);
        let tables = tables.map(|(&tag, table)| {
            let mut table = table.to_vec();
            if tag == HEAD {
                table[16] = 8;
            }
            (tag, table)
        });
        tables.collect()
    }

    /// Sets `checkSumAdjustment` to 0.
    fn cleared(mut tables: Vec<(Tag, Vec<u8>)>) -> Vec<(Tag, Vec<u8>)> {
        let head = tables.iter_mut().find(|(tag, _)| *tag == HEAD);
        head.unwrap().1[8..12].fill(0);
        tables
    }

    #[test]
    fn transforms_a_font_that_unpacks_to_the_same() {
        let triangle = simple_glyph(
            &[vec![(10, 0, true), (300, 300, false), (60, 900, true)]],
            true,
        );
        // One whose box is not that of its points.
        let mut boxed = triangle.clone();
        boxed[3] = 5;
        // Two components, of which the last is scaled, and instructions.
        let mut composite = Bytes::default();
        composite.i16(-1).i16(-3).i16(0).i16(300).i16(900);
        composite.u16(0x0022).u16(0).u8(1).u8(2);
        composite.u16(0x0108).u16(1).u8(3).u8(4).u16(0x4000);
        composite.u16(3).bytes(&[7; 3]);
        let face = face(&[triangle, vec![], boxed, composite.0]);
        let file = to_woff2(&write(std::slice::from_ref(&face)).unwrap()).unwrap();
        let (tables, transformed) = unpacked(&file, 0);
        assert_eq!(transformed, [GLYF, LOCA, HMTX]);
        assert_eq!(cleared(tables), kept(&face));
    }

    #[test]
    fn keeps_a_glyf_that_a_transform_would_change() {
        let triangle = simple_glyph(&[vec![(0, 0, true), (3, 0, true), (0, 3, true)]], false);
        // The flag of the first point follows 10 bytes of header, 2 for the
        // contour's end, and 4 of instructions.
        let mut reserved = triangle.clone();
        reserved[16] |= RESERVED;
        // A box around no contours, a glyph that ends early, and that flag.
        for glyph in [
            vec![0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            triangle[..18].to_vec(),
            reserved,
        ] {
            let face = face(&[triangle.clone(), glyph]);
            let file = to_woff2(&write(std::slice::from_ref(&face)).unwrap()).unwrap();
            let (tables, transformed) = unpacked(&file, 0);
            assert_eq!(transformed, []);
            assert_eq!(cleared(tables), kept(&face));
        }
    }

    #[test]
    fn keeps_a_glyf_whose_loca_ends_a_glyph_elsewhere() {
        let triangle = simple_glyph(&[vec![(0, 0, true), (3, 0, true), (0, 3, true)]], false);
        // The last glyph ends before its start, or past `glyf`.
        for end in [0u16, 100] {
            let mut face = face(&[triangle.clone(), triangle.clone()]);
            let loca = face.tables.get_mut(&LOCA).unwrap().to_mut();
            loca[4..].copy_from_slice(&end.to_be_bytes());
            let file = to_woff2(&write(std::slice::from_ref(&face)).unwrap()).unwrap();
            let (tables, transformed) = unpacked(&file, 0);
            assert_eq!(transformed, []);
            assert_eq!(cleared(tables), kept(&face));
        }
    }

    #[test]
    fn keeps_a_glyf_that_a_transform_would_enlarge() {
        // A composite of 1.000 bytes that every other glyph gives again.
        let mut composite = Bytes::default();
        composite.i16(-1).bytes(&[0; 8]);
        composite
            .u16(0x0100)
            .u16(0)
            .u16(0)
            .u16(982)
            .bytes(&[7; 982]);
        let mut again = face(&[composite.0]);
        let loca = [0u16, 500].repeat(20).into_iter();
        let loca = loca.flat_map(u16::to_be_bytes);
        again.tables.insert(LOCA, Cow::Owned(loca.collect()));
        // 40.000 points at one place, whose flag 157 bytes repeat.
        let mut points = Bytes::default();
        points.i16(1).bytes(&[0; 8]).u16(39_999).u16(0);
        points.bytes(&[0x39, 255].repeat(156)).bytes(&[0x39, 63]);
        let points = face(&[points.0.clone(), points.0]);
        for face in [again, points] {
            let file = to_woff2(&write(std::slice::from_ref(&face)).unwrap()).unwrap();
            let (tables, transformed) = unpacked(&file, 0);
            assert_eq!(transformed, []);
            assert_eq!(cleared(tables), kept(&face));
        }
    }

    #[test]
    fn states_the_length_of_the_rebuilt_glyf() {
        // The second has bytes of its own past its end.
        let triangle = simple_glyph(&[vec![(0, 0, true), (3, 0, true), (0, 3, true)]], false);
        let longer = [&triangle[..], &[0; 200]].concat();
        let file = to_woff2(&write(&[face(&[triangle, longer])]).unwrap()).unwrap();
        let entries = header(&file).unwrap().entries;
        let glyf = entries.iter().find(|entry| entry.tag == GLYF).unwrap();
        // Both take 22 bytes, on 24 where glyphs lie on four.
        assert_eq!(glyf.original, 2 * 24);
        // So does `totalSfntSize` count them.
        let size = open(&file, 0).unwrap().data.len() + 2 * 24 - 2 * 22;
        assert_eq!(u32_at(&file, 16), Ok(size as u32));
    }

    #[test]
    fn states_offsets_that_reach_glyphs_on_four_bytes() {
        // 255 glyphs of 514 bytes end where short offsets do, but not on
        // 516 bytes each.
        let mut composite = Bytes::default();
        composite.i16(-1).bytes(&[0; 8]);
        composite
            .u16(0x0100)
            .u16(0)
            .u16(0)
            .u16(496)
            .bytes(&[7; 496]);
        let short = face(&vec![composite.0; 255]);
        let font = write(std::slice::from_ref(&short)).unwrap();
        let file = to_woff2(&font).unwrap();
        let entries = header(&file).unwrap().entries;
        let loca = entries.iter().find(|entry| entry.tag == LOCA).unwrap();
        assert!(loca.transformed && loca.original == 4 * 256);
        let (tables, _) = unpacked(&file, 0);
        let tables: HashMap<_, _> = tables.into_iter().collect();
        assert_eq!(tables[&GLYF], *short.tables[&GLYF]);
        assert_eq!(tables[&HEAD][50..52], [0, 1]);
        assert_eq!(u32_at(&tables[&LOCA], 4 * 255), Ok(2 * 0xffff));
        // Where another face has the same `head`, the glyphs stay.
        let mut other = short.clone();
        other.tables.insert(GLYF, Cow::Owned(vec![]));
        other.tables.insert(LOCA, Cow::Owned(vec![0; 4]));
        let file = to_woff2(&write(&[short.clone(), other]).unwrap()).unwrap();
        assert_eq!(cleared(unpacked(&file, 0).0), cleared(kept(&short)));
    }

    #[test]
    fn keeps_the_tables_that_faces_share_shared() {
        let glyph = |x| simple_glyph(&[vec![(x, 0, true), (99, 0, true), (50, 300, true)]], false);
        let mut faces_of = [1, 1, 2, 1].map(|x| face(&[glyph(x), glyph(0)]));
        faces_of[1]
            .tables
            .insert(Tag::new(b"name"), Cow::Owned(vec![1, 2, 3]));
        // The first `glyf` with a `loca` for its first glyph alone.
        let loca = faces_of[3].tables.get_mut(&LOCA).unwrap();
        loca.to_mut().copy_within(2..4, 4);
        let font = write(&faces_of).unwrap();
        let file = to_woff2(&font).unwrap();
        assert_eq!(faces(&file), Ok(4));
        // Three pairs of `glyf` and `loca`, two `hmtx`, and one table of
        // each other tag.
        assert_eq!(header(&file).unwrap().entries.len(), 3 * 2 + 2 + 4);
        for (index, face) in (0..).zip(&faces_of) {
            let (tables, transformed) = unpacked(&file, index);
            assert_eq!(transformed, [GLYF, LOCA].repeat(3));
            if index < 3 {
                assert_eq!(tables, kept(face));
            }
        }
    }
}

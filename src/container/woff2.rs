//! WOFF2 (W3C WOFF2, sections 4 and 5): the table directory with its
//! known-tag codes, the collection directory, one Brotli stream holding
//! every table, and the reconstruction of a transformed `glyf` and `loca`
//! (triplet-encoded points, explicit or computed bounding boxes, composite
//! and instruction streams, overlap flags) and `hmtx` (side bearings from
//! the glyphs' x minima).

mod encode;

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry as Slot;
use std::ops::Range;

use super::super::tables::glyf::{self, push_header};
use super::super::tables::{Error, Reader, Result, Tag, slice, u16_at, u32_at};
use super::write::{checksum, directory};
use super::{Decoded, Sfnt, Table, failed, wants, write};
use crate::compress::{Limits, from_brotli};

pub use encode::to_woff2;

/// The tags of known-tag codes 0 to 62.
const KNOWN: [&[u8; 4]; 63] = [
    b"cmap", b"head", b"hhea", b"hmtx", b"maxp", b"name", b"OS/2", b"post", b"cvt ", b"fpgm",
    b"glyf", b"loca", b"prep", b"CFF ", b"VORG", b"EBDT", b"EBLC", b"gasp", b"hdmx", b"kern",
    b"LTSH", b"PCLT", b"VDMX", b"vhea", b"vmtx", b"BASE", b"GDEF", b"GPOS", b"GSUB", b"EBSC",
    b"JSTF", b"MATH", b"CBDT", b"CBLC", b"COLR", b"CPAL", b"SVG ", b"sbix", b"acnt", b"avar",
    b"bdat", b"bloc", b"bsln", b"cvar", b"fdsc", b"feat", b"fmtx", b"fvar", b"gvar", b"hsty",
    b"just", b"lcar", b"mort", b"morx", b"opbd", b"prop", b"trak", b"Zapf", b"Silf", b"Glat",
    b"Gloc", b"Feat", b"Sill",
];

const GLYF: Tag = Tag::new(b"glyf");
const LOCA: Tag = Tag::new(b"loca");
const HMTX: Tag = Tag::new(b"hmtx");
const HHEA: Tag = Tag::new(b"hhea");
const HEAD: Tag = Tag::new(b"head");

/// A UIntBase128: up to five bytes of seven bits, most significant first,
/// without leading zeros or overflow. O(1).
fn base128(reader: &mut Reader) -> Result<u32> {
    let mut value = 0u32;
    for index in 0..5 {
        let byte = reader.u8()?;
        if index == 0 && byte == 0x80 {
            return Err(Error::Malformed("UIntBase128 leading zero"));
        }
        if value & 0xfe00_0000 != 0 {
            return Err(Error::Malformed("UIntBase128 overflow"));
        }
        value = value << 7 | u32::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(Error::Malformed("UIntBase128 too long"))
}

/// A 255UInt16. O(1).
fn u255(reader: &mut Reader) -> Result<u16> {
    Ok(match reader.u8()? {
        253 => reader.u16()?,
        255 => 253 + u16::from(reader.u8()?),
        254 => 506 + u16::from(reader.u8()?),
        code => u16::from(code),
    })
}

/// A table directory entry: its tag, its transform, its original length,
/// and where it starts and how long it is in the decompressed stream.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// Its place in the directory.
    index: u16,
    tag: Tag,
    transformed: bool,
    original: u32,
    start: u64,
    stored: u32,
}

impl Entry {
    /// Where it lies in the decompressed stream.
    fn range(&self) -> Range<usize> {
        let start = self.start as usize;
        start..start + self.stored as usize
    }
}

/// The parsed header and directories.
struct Header {
    entries: Vec<Entry>,
    /// The length of the decompressed stream.
    total: u64,
    /// Each face's flavor and table indices; one face of every table
    /// outside a collection.
    faces: Vec<(u32, Vec<u16>)>,
    /// The compressed stream.
    stream: (usize, usize),
}

/// O(t + f) for t tables and f faces' table indices.
fn header(data: &[u8]) -> Result<Header> {
    let mut reader = Reader::at(data, 4)?;
    let flavor = reader.u32()?;
    let _length = reader.u32()?;
    let count = usize::from(reader.u16()?);
    reader.skip(2)?;
    let _total_sfnt_size = reader.u32()?;
    let compressed = reader.u32()? as usize;
    reader.skip(4 + 12 + 8)?;
    let mut entries = Vec::with_capacity(count.min(data.len()));
    let mut total = 0;
    for index in 0..count {
        let flags = reader.u8()?;
        let tag = match flags & 0x3f {
            63 => reader.tag()?,
            known => Tag(*KNOWN[usize::from(known)]),
        };
        let version = flags >> 6;
        let original = base128(&mut reader)?;
        // glyf and loca are transformed by version 0 and kept by 3; any
        // other table is kept by 0, and hmtx transformed by 1.
        let transformed = match (tag == GLYF || tag == LOCA, version) {
            (true, 0) => true,
            (true, 3) | (false, 0) => false,
            (false, 1) if tag == HMTX => true,
            _ => return Err(Error::Malformed("WOFF2 transform version")),
        };
        let stored = if transformed {
            base128(&mut reader)?
        } else {
            original
        };
        if tag == LOCA && transformed && stored != 0 {
            return Err(Error::Malformed("WOFF2 loca transform length"));
        }
        entries.push(Entry {
            index: index as u16,
            tag,
            transformed,
            original,
            start: total,
            stored,
        });
        total += u64::from(stored);
    }
    let faces = if flavor == u32::from_be_bytes(*b"ttcf") {
        let _version = reader.u32()?;
        let fonts = u255(&mut reader)?;
        // A face takes five bytes or more: its count and its flavor.
        let mut faces = Vec::with_capacity(usize::from(fonts).min(reader.remaining() / 5));
        for _ in 0..fonts {
            let tables = u255(&mut reader)?;
            let face_flavor = reader.u32()?;
            let indices = (0..tables)
                .map(|_| {
                    let index = u255(&mut reader)?;
                    if usize::from(index) >= entries.len() {
                        return Err(Error::Malformed("WOFF2 collection table index"));
                    }
                    Ok(index)
                })
                .collect::<Result<Vec<u16>>>()?;
            faces.push((face_flavor, indices));
        }
        faces
    } else {
        vec![(flavor, (0..entries.len() as u16).collect())]
    };
    let start = reader.offset();
    slice(data, start, compressed)?;
    Ok(Header {
        entries,
        total,
        faces,
        stream: (start, compressed),
    })
}

/// The faces of a WOFF2 file. O(t + f).
pub fn faces(data: &[u8]) -> Result<u32> {
    Ok(header(data)?.faces.len() as u32)
}

/// The tables of a face.
struct Listed {
    flavor: u32,
    /// Their places in the directory, sorted by tag, the first that the face
    /// lists of each.
    tables: Vec<u16>,
    /// A transformed `glyf` and its `loca`.
    glyf: Option<(Entry, Entry)>,
    /// A transformed `hmtx` and its `hhea`.
    hmtx: Option<(Entry, Entry)>,
}

impl Listed {
    /// Whether the tables `wanted` take a transformed `glyf` rebuilt: it, its
    /// `loca`, and a transformed `hmtx`, whose side bearings it gives. O(w)
    /// for w tables wanted.
    fn rebuilds(&self, wanted: Option<&[Tag]>) -> bool {
        let bearings = self.hmtx.is_some() && wants(wanted, HMTX);
        self.glyf.is_some() && (bearings || wants(wanted, GLYF) || wants(wanted, LOCA))
    }
}

impl Header {
    /// The directory's entries of the tables of `face`.
    fn entries<'a>(&'a self, face: &'a Listed) -> impl Iterator<Item = &'a Entry> {
        let tables = face.tables.iter();
        tables.map(|&index| &self.entries[usize::from(index)])
    }

    /// The tables of face `index`, checked for those that a transform takes.
    /// O(t log t) for t tables.
    fn face(&self, index: usize) -> Result<Listed> {
        let (flavor, mut tables) = self.faces[index].clone();
        let tag = |index: u16| self.entries[usize::from(index)].tag;
        // A stable sort keeps the first listed of two tables with one tag first.
        tables.sort_by_key(|&index| tag(index));
        tables.dedup_by_key(|index| tag(*index));
        let find = |wanted: Tag| {
            let at = tables.binary_search_by_key(&wanted, |&index| tag(index));
            at.ok().map(|at| self.entries[usize::from(tables[at])])
        };
        // A table when it is transformed, with the other its rebuilding takes.
        let transformed = |tag, other, missing| match find(tag).filter(|table| table.transformed) {
            Some(table) => Ok(Some((table, find(other).ok_or(Error::Malformed(missing))?))),
            None => Ok(None),
        };
        let glyf = transformed(GLYF, LOCA, "WOFF2 glyf without loca")?;
        let hmtx = transformed(HMTX, HHEA, "WOFF2 hmtx without hhea")?;
        if glyf.is_none() && hmtx.is_some() {
            return Err(Error::Malformed("WOFF2 hmtx transform without glyf"));
        }
        if glyf.is_none() && find(LOCA).is_some_and(|loca| loca.transformed) {
            return Err(Error::Malformed("WOFF2 loca transformed without glyf"));
        }
        Ok(Listed {
            flavor,
            tables,
            glyf,
            hmtx,
        })
    }

    /// The first `end` bytes of the decompressed stream of `data`, which has
    /// this header. O(end).
    fn run(&self, data: &[u8], end: usize) -> Result<Vec<u8>> {
        let (at, length) = self.stream;
        let mut stream = vec![0; end];
        let work = Limits::font(data.len()).work;
        let decoded = from_brotli(&data[at..at + length], &mut stream, work)
            .map_err(|error| failed(error, "WOFF2 stream"))?;
        if decoded != (end as u64 == self.total).then_some(end) {
            return Err(Error::Malformed("WOFF2 stream length"));
        }
        Ok(stream)
    }

    /// Where in the decompressed stream the last table ends that is read for
    /// the tables `wanted` of `face`: beside those the `hhea` of a transformed
    /// `hmtx`, and a transformed `glyf` for `head` too, whose
    /// `indexToLocFormat` it gives. O(t × w) for t tables and w wanted.
    fn end(&self, face: &Listed, wanted: Option<&[Tag]>) -> usize {
        let read = |entry: &&Entry| match entry.tag {
            GLYF if face.glyf.is_some() => face.rebuilds(wanted) || wants(wanted, HEAD),
            LOCA if face.glyf.is_some() => false,
            HHEA if face.hmtx.is_some() && wants(wanted, HMTX) => true,
            tag => wants(wanted, tag),
        };
        let ends = self.entries(face).filter(read);
        ends.map(|entry| entry.range().end).max().unwrap_or(0)
    }

    /// The tables of `face` taken from the decompressed `stream`, only those
    /// `wanted` with their data. A transformed `glyf` and `loca` are rebuilt
    /// if [`Listed::rebuilds`] says so, a `glyf` past `limit` bytes not. With
    /// a transformed `glyf`, `head`'s `indexToLocFormat` is the offset size
    /// of the `loca` rebuilt, or else the one the transform states.
    /// O(t × w + n) for t tables, w wanted, and n bytes of the tables rebuilt.
    fn decode<'a>(
        &self,
        face: &Listed,
        wanted: Option<&[Tag]>,
        stream: &'a [u8],
        limit: u64,
    ) -> Result<Decoded<'a>> {
        let stored = |entry: &Entry| &stream[entry.range()];
        let need_x_mins = face.hmtx.is_some() && wants(wanted, HMTX);
        let mut rebuilt = match face.glyf {
            Some((glyf, loca)) if face.rebuilds(wanted) => Some(reconstruct_glyf(
                stored(&glyf),
                loca.original,
                limit,
                glyf.original as usize,
                need_x_mins,
            )?),
            _ => None,
        };
        // Whether loca's offsets take four bytes, for head.
        let long = match (&rebuilt, face.glyf) {
            (Some(rebuilt), _) => Some(rebuilt.long),
            (None, Some((glyf, _))) if wants(wanted, HEAD) => Some(long_offsets(stored(&glyf))?),
            _ => None,
        };
        let mut tables = Vec::with_capacity(face.tables.len());
        for entry in self.entries(face) {
            let tag = entry.tag;
            let data = match (tag, &mut rebuilt, face.hmtx) {
                (GLYF, Some(rebuilt), _) => Some(Cow::Owned(std::mem::take(&mut rebuilt.glyf))),
                (LOCA, Some(rebuilt), _) => Some(Cow::Owned(std::mem::take(&mut rebuilt.loca))),
                _ if !wants(wanted, tag) => None,
                (HMTX, Some(rebuilt), Some((_, hhea))) => {
                    let metrics = u16_at(stored(&hhea), 34)?;
                    let (data, x_mins) = (stored(entry), &rebuilt.x_mins);
                    let whole = reconstruct_hmtx(data, metrics, x_mins, entry.original)?;
                    Some(Cow::Owned(whole))
                }
                _ => {
                    let mut data = Cow::Borrowed(stored(entry));
                    if let (HEAD, Some(long)) = (tag, long) {
                        set_offset_size(&mut data, long);
                    }
                    Some(data)
                }
            };
            let length = data
                .as_ref()
                .map_or(entry.original, |data| data.len() as u32);
            let data = data.filter(|_| wants(wanted, tag));
            tables.push(Table { tag, length, data });
        }
        Ok(Decoded {
            flavor: face.flavor,
            tables,
        })
    }
}

/// Those of the faces `faces` that a WOFF2 file has, each with only the
/// tables `wanted` names decoded, all of them for `None`. The Brotli stream
/// runs once, into `stream`, as far as the last table ends that a face takes,
/// or to its end when every table of the file is wanted; one run to its
/// declared end must end there, and one run part way must not. The faces
/// borrow their tables from it, so one that many list takes no more than one
/// of them. A face fails alone when its own tables do, and with all others
/// when the stream does. O(f + t × w + t log t + n) for f faces that list t
/// tables, w wanted, and n bytes of the stream, plus [`Header::decode`] for
/// each face taken.
pub fn decode<'a>(
    data: &[u8],
    faces: Range<u32>,
    wanted: Option<&'a [Tag]>,
    stream: &'a mut Vec<u8>,
) -> Result<impl Iterator<Item = Result<Decoded<'a>>> + use<'a>> {
    let header = header(data)?;
    let limit = Limits::font(data.len()).output;
    if header.total > limit {
        return Err(Error::Limit("decoded font size"));
    }
    let faces = faces.start as usize..header.faces.len().min(faces.end as usize);
    let faces: Vec<_> = faces.map(|index| header.face(index)).collect();
    let whole = header.entries.iter().all(|entry| wants(wanted, entry.tag));
    let ends = faces.iter().flatten().map(|face| match whole {
        true => header.total as usize,
        false => header.end(face, wanted),
    });
    *stream = header.run(data, ends.max().unwrap_or(0))?;
    let stream = &**stream;
    let faces = faces.into_iter();
    Ok(faces.map(move |face| header.decode(&face?, wanted, stream, limit)))
}

/// Decodes face `index` of a WOFF2 file directly into an sfnt with zero
/// checksums; when none of the face's tables are transformed, decodes the
/// Brotli stream in-place at the tail of the sfnt buffer to avoid holding two
/// copies at once. O(t log t + n) for t tables and n output bytes.
pub(super) fn open(data: &[u8], index: u32) -> Result<Vec<u8>> {
    let header = header(data)?;
    let limit = Limits::font(data.len()).output;
    if header.total > limit {
        return Err(Error::Limit("decoded font size"));
    }
    let idx = usize::try_from(index).map_err(|_| Error::Malformed("face index past the file"))?;
    if idx >= header.faces.len() {
        return Err(Error::Malformed("face index past the file"));
    }
    let face = header.face(idx)?;
    if face.glyf.is_none() && face.hmtx.is_none() {
        let dir_size = 12 + 16 * face.tables.len();
        let end = header.total as usize;
        let aligned_used: u64 = face
            .tables
            .iter()
            .map(|&i| u64::from(header.entries[usize::from(i)].original).next_multiple_of(4))
            .sum();
        let sfnt_size = dir_size as u64 + aligned_used;
        if sfnt_size > Limits::MAX_FONT {
            return Err(Error::Limit("decoded font size"));
        }
        // Decode the stream at the tail of a buffer large enough so moving
        // each table forward in stream order never overwrites unread bytes.
        let aligned_all: u64 = header
            .entries
            .iter()
            .map(|e| u64::from(e.stored).next_multiple_of(4))
            .sum();
        let cap_u64 = dir_size as u64 + aligned_all;
        if cap_u64 <= Limits::MAX_FONT {
            let cap = cap_u64 as usize;
            let stream_start = cap - end;
            let mut out = vec![0u8; cap];
            let (at, length) = header.stream;
            let work = Limits::font(data.len()).work;
            let decoded = from_brotli(&data[at..at + length], &mut out[stream_start..cap], work)
                .map_err(|error| failed(error, "WOFF2 stream"))?;
            if decoded != Some(end) {
                return Err(Error::Malformed("WOFF2 stream length"));
            }
            let mut order: Vec<usize> = (0..face.tables.len()).collect();
            order.sort_unstable_by_key(|&pos| header.entries[usize::from(face.tables[pos])].start);
            let mut offsets = vec![0u32; face.tables.len()];
            let mut cursor = dir_size;
            for pos in order {
                let entry = &header.entries[usize::from(face.tables[pos])];
                let src = stream_start + entry.start as usize;
                let len = entry.stored as usize;
                let dst = cursor;
                debug_assert!(dst <= src);
                out.copy_within(src..src + len, dst);
                let aligned = len.next_multiple_of(4);
                out[dst + len..dst + aligned].fill(0);
                offsets[pos] = dst as u32;
                cursor += aligned;
            }
            let mut dir = Vec::with_capacity(dir_size);
            let records = face.tables.iter().enumerate().map(|(pos, &i)| {
                let entry = &header.entries[usize::from(i)];
                (entry.tag, [0, offsets[pos], entry.original])
            });
            directory(&mut dir, face.flavor, records);
            out[..dir_size].copy_from_slice(&dir);
            out.truncate(cursor);
            return Ok(out);
        }
    }
    if face.glyf.is_some() {
        return assemble_glyf_last(data, &header, &face, limit, false);
    }
    let stream = header.run(data, header.total as usize)?;
    let decoded = header.decode(&face, None, &stream, limit)?;
    super::sfnt(&decoded)
}

/// Assembles a single-face (or collection-face) WOFF2 with a transformed `glyf`
/// directly into its final sfnt buffer by placing `glyf` physically last while
/// keeping the directory records sorted by tag (OpenType spec), eliminating the
/// intermediate `rebuilt.glyf` allocation and copy. When `with_checksums` is
/// true, populates per-table checksums and `head`'s `checkSumAdjustment`.
/// O(t + n) for t already-sorted tables and n output bytes.
fn assemble_glyf_last(
    data: &[u8],
    header: &Header,
    face: &Listed,
    limit: u64,
    with_checksums: bool,
) -> Result<Vec<u8>> {
    let (glyf_entry, loca_entry) = face.glyf.expect("caller checked face.glyf");
    let rebuilt_hmtx = face.hmtx.map_or(0, |(h, _)| u64::from(h.original));
    if header.total.saturating_add(rebuilt_hmtx) > limit {
        return Err(Error::Limit("decoded font size"));
    }
    let stream = header.run(data, header.total as usize)?;
    let stored = |entry: &Entry| &stream[entry.range()];
    let glyf_streams = parse_glyf_streams(
        stored(&glyf_entry),
        loca_entry.original,
        limit,
        glyf_entry.original as usize,
    )?;
    if let Some((h, _)) = face.hmtx
        && u64::from(h.original) > 4u64.saturating_mul(glyf_streams.glyphs as u64)
    {
        return Err(Error::Malformed("WOFF2 hmtx counts"));
    }

    let count = face.tables.len();
    let dir_size = 12 + 16 * count;
    let mut non_glyf_sz = 0u64;
    for &i in &face.tables {
        let entry = &header.entries[usize::from(i)];
        if entry.index != glyf_entry.index {
            non_glyf_sz += u64::from(entry.original).next_multiple_of(4);
        }
    }
    if dir_size as u64 + non_glyf_sz > Limits::MAX_FONT {
        return Err(Error::Limit("decoded font size"));
    }
    let total_cap = (dir_size as u64 + non_glyf_sz)
        .saturating_add(glyf_streams.estimate as u64)
        .min(Limits::MAX_FONT) as usize;
    let mut out = Vec::with_capacity(total_cap);
    out.resize(dir_size, 0);

    let mut offsets = vec![0u32; count];
    let mut lens = vec![0u32; count];
    let mut checksums = if with_checksums {
        vec![0u32; count]
    } else {
        Vec::new()
    };
    let mut glyf_pos = 0usize;
    let mut loca_pos = 0usize;
    let mut loca_slot = 0usize;
    let mut loca_cap = 0usize;
    let mut hmtx_pos = None;
    let mut hmtx_slot = 0usize;
    let mut head_info: Option<(usize, usize, usize)> = None;

    for (pos, &i) in face.tables.iter().enumerate() {
        let entry = &header.entries[usize::from(i)];
        if entry.index == glyf_entry.index {
            glyf_pos = pos;
            continue;
        }
        let off = out.len();
        let orig = entry.original as usize;
        let aligned = orig.next_multiple_of(4);
        offsets[pos] = off as u32;
        lens[pos] = entry.original;
        if entry.index == loca_entry.index {
            loca_pos = pos;
            loca_slot = off;
            loca_cap = aligned;
            out.resize(off + aligned, 0);
        } else if face.hmtx.is_some_and(|(h, _)| h.index == entry.index) {
            hmtx_pos = Some(pos);
            hmtx_slot = off;
            out.resize(off + aligned, 0);
        } else {
            let bytes = stored(entry);
            out.extend_from_slice(bytes);
            out.resize(off + aligned, 0);
            if entry.tag == HEAD {
                head_info = Some((pos, off, orig));
            } else if with_checksums {
                checksums[pos] = checksum(&out[off..off + orig]);
            }
        }
    }

    // Reconstruct `glyf` straight into the tail of `out`.
    let glyf_off = out.len();
    offsets[glyf_pos] = glyf_off as u32;
    let (gw, loca_bytes, long, x_mins) =
        reconstruct_glyf_into(glyf_streams, face.hmtx.is_some(), &mut out)?;
    if out.len() as u64 > Limits::MAX_FONT {
        return Err(Error::Limit("decoded font size"));
    }
    out.resize(out.len().next_multiple_of(4), 0);
    lens[glyf_pos] = gw as u32;
    if with_checksums {
        checksums[glyf_pos] = checksum(&out[glyf_off..glyf_off + gw]);
    }

    // Write `loca` into its reserved slot, or append it after `glyf` in the
    // rare case where short offsets promoted to 4-byte offsets.
    if loca_bytes.len() <= loca_cap {
        out[loca_slot..loca_slot + loca_bytes.len()].copy_from_slice(&loca_bytes);
    } else {
        let new_off = out.len();
        if (new_off as u64) + (loca_bytes.len() as u64).next_multiple_of(4) > Limits::MAX_FONT {
            return Err(Error::Limit("decoded font size"));
        }
        offsets[loca_pos] = new_off as u32;
        out.extend_from_slice(&loca_bytes);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    lens[loca_pos] = loca_bytes.len() as u32;
    if with_checksums {
        checksums[loca_pos] = checksum(&loca_bytes);
    }

    // Patch `head`'s `indexToLocFormat` (keeping at most 54 bytes if changed,
    // matching `set_offset_size`).
    if let Some((hp, head_slot, mut head_len)) = head_info {
        let format = u16::from(long).to_be_bytes();
        if head_len >= 52 && out[head_slot + 50..head_slot + 52] != format {
            out[head_slot + 50..head_slot + 52].copy_from_slice(&format);
            if head_len > 54 {
                out[head_slot + 54..head_slot + head_len].fill(0);
                head_len = 54;
                lens[hp] = 54;
            }
        }
        if with_checksums {
            let head_bytes = &out[head_slot..head_slot + head_len];
            let own = checksum(head_bytes).wrapping_sub(u32_at(head_bytes, 8).unwrap_or(0));
            checksums[hp] = own;
        }
        head_info = Some((hp, head_slot, head_len));
    }

    // Reconstruct transformed `hmtx` directly into its reserved slot.
    if let (Some(pos), Some((hmtx_entry, hhea_entry))) = (hmtx_pos, face.hmtx) {
        let metrics = u16_at(stored(&hhea_entry), 34)?;
        let hmtx_len = hmtx_entry.original as usize;
        let dst = &mut out[hmtx_slot..hmtx_slot + hmtx_len];
        reconstruct_hmtx_into(stored(&hmtx_entry), metrics, &x_mins, dst)?;
        if with_checksums {
            checksums[pos] = checksum(dst);
        }
    }
    drop(stream);

    // Emit directory records strictly in `face.tables` tag-sorted order.
    let mut dir = Vec::with_capacity(dir_size);
    let records = face.tables.iter().enumerate().map(|(pos, &i)| {
        let entry = &header.entries[usize::from(i)];
        let csum = if with_checksums { checksums[pos] } else { 0 };
        (entry.tag, [csum, offsets[pos], lens[pos]])
    });
    directory(&mut dir, face.flavor, records);
    out[..dir_size].copy_from_slice(&dir);

    if with_checksums
        && let Some((_, head_slot, head_len)) = head_info
        && head_len >= 12
    {
        let table_sum = checksums.iter().copied().fold(0u32, u32::wrapping_add);
        let adjustment =
            0xb1b0_afba_u32.wrapping_sub(table_sum.wrapping_add(checksum(&out[..dir_size])));
        out[head_slot + 8..head_slot + 12].copy_from_slice(&adjustment.to_be_bytes());
    }
    if out.capacity() > out.len() + out.len() / 8 + 256 {
        out.shrink_to_fit();
    }
    Ok(out)
}

/// The WOFF2 file `data` as an sfnt or, of several faces, a collection, in
/// which they share the tables that they share in the file. O(t + n) for t
/// tables that its faces list and n bytes of the stream and the font.
pub fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    const UNPAIRED: Error = Error::Malformed("WOFF2 glyf and loca not in pairs");
    let header = header(data)?;
    // A few bytes of a transformed `hmtx` make many; others make no more
    // than a few times their own.
    let rebuilt_hmtx: u64 = header
        .entries
        .iter()
        .filter(|entry| entry.tag == HMTX && entry.transformed)
        .map(|entry| u64::from(entry.original))
        .sum();
    // What each `glyf` leaves for those after it.
    let mut left = Limits::font(data.len()).output;
    if header.total + rebuilt_hmtx > left {
        return Err(Error::Limit("decoded font size"));
    }
    let listed: Vec<Listed> = (0..header.faces.len())
        .map(|face| header.face(face))
        .collect::<Result<_>>()?;
    if listed.len() == 1 && listed[0].glyf.is_some() {
        return assemble_glyf_last(data, &header, &listed[0], left, true);
    }
    if !header.entries.iter().any(|entry| entry.transformed)
        && let Some(out) = unpack_untransformed_in_place(data, &header, &listed)?
    {
        return Ok(out);
    }
    let stream = header.run(data, header.total as usize)?;
    let stored = |entry: Entry| &stream[entry.range()];
    // Track which transformed `glyf` indices actually need `x_mins` for a
    // transformed `hmtx`.
    let mut need_x_mins = vec![false; header.entries.len()];
    for face in &listed {
        if let (Some((glyf, _)), Some(_)) = (face.glyf, face.hmtx) {
            need_x_mins[usize::from(glyf.index)] = true;
        }
    }
    // Each table, once those that are transformed are rebuilt; and by the
    // index of a rebuilt `glyf` that of its `loca`, with what else it gives.
    let mut tables: Vec<Cow<[u8]>> = header
        .entries
        .iter()
        .map(|&entry| Cow::Borrowed(stored(entry)))
        .collect();
    let mut rebuilt: HashMap<u16, (u16, Rebuilt)> = HashMap::new();
    // The offset size that each `head` states.
    let mut heads: HashMap<u16, bool> = HashMap::new();
    for face in &listed {
        let Some((glyf, loca)) = face.glyf else {
            continue;
        };
        let (paired, rebuilt) = match rebuilt.entry(glyf.index) {
            Slot::Occupied(slot) => slot.into_mut(),
            Slot::Vacant(slot) => {
                if matches!(tables[usize::from(loca.index)], Cow::Owned(_)) {
                    return Err(UNPAIRED);
                }
                let mut rebuilt = reconstruct_glyf(
                    stored(glyf),
                    loca.original,
                    left,
                    glyf.original as usize,
                    need_x_mins[usize::from(glyf.index)],
                )?;
                left -= rebuilt.glyf.len() as u64;
                tables[usize::from(glyf.index)] = Cow::Owned(std::mem::take(&mut rebuilt.glyf));
                tables[usize::from(loca.index)] = Cow::Owned(std::mem::take(&mut rebuilt.loca));
                slot.insert((loca.index, rebuilt))
            }
        };
        if *paired != loca.index {
            return Err(UNPAIRED);
        }
        if let Some(head) = header.entries(face).find(|entry| entry.tag == HEAD) {
            let long = rebuilt.long;
            if *heads.entry(head.index).or_insert(long) != long {
                return Err(Error::Malformed("WOFF2 head of unlike loca"));
            }
            set_offset_size(&mut tables[usize::from(head.index)], long);
        }
        if let Some((hmtx, hhea)) = face.hmtx {
            // An `hmtx` that faces share is what the glyphs of each give.
            let table = &mut tables[usize::from(hmtx.index)];
            if matches!(table, Cow::Borrowed(_)) {
                let metrics = u16_at(stored(hhea), 34)?;
                let whole =
                    reconstruct_hmtx(stored(hmtx), metrics, &rebuilt.x_mins, hmtx.original)?;
                *table = Cow::Owned(whole);
            }
        }
    }
    drop(rebuilt);
    drop(heads);
    let faces = listed.iter().map(|face| {
        let tables = header.entries(face).map(|entry| {
            let table = &*tables[usize::from(entry.index)];
            (entry.tag, Cow::Borrowed(table))
        });
        Sfnt {
            version: face.flavor,
            tables: tables.collect(),
        }
    });
    write(&faces.collect::<Vec<Sfnt>>())
}

/// Decodes a WOFF2 with no transformed tables directly into the final sfnt or
/// collection buffer in-place, halving peak heap by decoding the Brotli stream
/// at the tail of the output buffer and moving each table forward into place.
/// Returns `Ok(None)` if the uncompacted capacity would exceed
/// [`Limits::MAX_FONT`]. O(t + n) for t tables and n bytes.
fn unpack_untransformed_in_place(
    data: &[u8],
    header: &Header,
    listed: &[Listed],
) -> Result<Option<Vec<u8>>> {
    let dir_header = if listed.len() == 1 {
        0
    } else {
        12 + 4 * listed.len()
    };
    let dir_size: u64 = dir_header as u64
        + listed
            .iter()
            .map(|face| 12 + 16 * face.tables.len() as u64)
            .sum::<u64>();
    let aligned_all: u64 = header
        .entries
        .iter()
        .map(|entry| u64::from(entry.original).next_multiple_of(4))
        .sum();
    let cap_u64 = dir_size + aligned_all;
    if cap_u64 > Limits::MAX_FONT {
        return Ok(None);
    }
    let dir_size = dir_size as usize;
    let cap = cap_u64 as usize;
    let total = header.total as usize;
    let stream_start = cap - total;
    let mut out = vec![0u8; cap];
    let (at, length) = header.stream;
    let work = Limits::font(data.len()).work;
    let decoded = from_brotli(&data[at..at + length], &mut out[stream_start..cap], work)
        .map_err(|error| failed(error, "WOFF2 stream"))?;
    if decoded != Some(total) {
        return Err(Error::Malformed("WOFF2 stream length"));
    }

    let mut used = vec![false; header.entries.len()];
    for face in listed {
        for &idx in &face.tables {
            used[usize::from(idx)] = true;
        }
    }
    let multi = listed.len() > 1;
    let mut info = vec![[0u32; 2]; header.entries.len()];
    let mut dedup: HashMap<(Tag, usize, u32), Vec<usize>> = HashMap::new();
    let mut heads: Vec<(usize, usize)> = Vec::new();
    let mut cursor = dir_size;
    let mut sum = 0u32;
    for (idx, entry) in header.entries.iter().enumerate() {
        if !used[idx] {
            continue;
        }
        let src = stream_start + entry.start as usize;
        let len = entry.stored as usize;
        let mut own = checksum(&out[src..src + len]);
        if entry.tag == HEAD {
            own = own.wrapping_sub(u32_at(&out[src..src + len], 8).unwrap_or(0));
        }
        if multi {
            let bucket = dedup.entry((entry.tag, len, own)).or_default();
            if let Some(&prev_dst) = bucket
                .iter()
                .find(|&&prev_dst| out[prev_dst..prev_dst + len] == out[src..src + len])
            {
                info[idx] = [own, prev_dst as u32];
                continue;
            }
            bucket.push(cursor);
        }
        let dst = cursor;
        debug_assert!(dst <= src);
        out.copy_within(src..src + len, dst);
        let aligned = len.next_multiple_of(4);
        out[dst + len..dst + aligned].fill(0);
        info[idx] = [own, dst as u32];
        sum = sum.wrapping_add(own);
        if entry.tag == HEAD {
            heads.push((dst, len));
        }
        cursor += aligned;
    }

    let mut dir = Vec::with_capacity(dir_size);
    if listed.len() != 1 {
        dir.extend(b"ttcf\0\x01\0\0");
        dir.extend((listed.len() as u32).to_be_bytes());
        let mut offset = dir_header as u32;
        for face in listed {
            dir.extend(offset.to_be_bytes());
            offset += (12 + 16 * face.tables.len()) as u32;
        }
    }
    for face in listed {
        let records = face.tables.iter().map(|&idx| {
            let entry = &header.entries[usize::from(idx)];
            let [own, offset] = info[usize::from(idx)];
            (entry.tag, [own, offset, entry.original])
        });
        directory(&mut dir, face.flavor, records);
    }
    out[..dir_size].copy_from_slice(&dir);
    let adjustment = if listed.len() == 1 {
        0xb1b0_afba_u32.wrapping_sub(sum.wrapping_add(checksum(&out[..dir_size])))
    } else {
        0
    };
    for (dst, len) in heads {
        if len >= 12 {
            out[dst + 8..dst + 12].copy_from_slice(&adjustment.to_be_bytes());
        }
    }
    out.truncate(cursor);
    Ok(Some(out))
}

/// Sets the `indexToLocFormat` of `head` to that of a `loca` whose offsets
/// are `long` or short. One that changes keeps only the 54 bytes that OpenType
/// gives a `head`, so that a thousand faces can each have their own of a long
/// one. O(1).
fn set_offset_size(head: &mut Cow<[u8]>, long: bool) {
    let format = u16::from(long).to_be_bytes();
    if head.get(50..52).is_some_and(|old| *old != format) {
        let mut own = head[..head.len().min(54)].to_vec();
        own[50..52].copy_from_slice(&format);
        *head = Cow::Owned(own);
    }
}

/// Pre-validated slice handles and size bounds for a transformed `glyf`.
struct GlyfStreams<'a> {
    long: bool,
    glyphs: usize,
    contours: &'a [u8],
    points: &'a [u8],
    flags: &'a [u8],
    glyph_data: &'a [u8],
    composites: &'a [u8],
    box_bitmap: &'a [u8],
    boxes: &'a [u8],
    instructions: &'a [u8],
    overlap: Option<&'a [u8]>,
    bound: u64,
    estimate: usize,
}

/// A `glyf` and `loca` rebuilt from their transform.
struct Rebuilt {
    glyf: Vec<u8>,
    loca: Vec<u8>,
    /// Whether `loca`'s offsets take four bytes.
    long: bool,
    /// Each glyph's x minimum.
    x_mins: Vec<i16>,
}

/// Whether the transformed `glyf` in `data` states four-byte `loca`
/// offsets, as every `indexFormat` but 0 does (W3C WOFF2, 5.3). O(1).
fn long_offsets(data: &[u8]) -> Result<bool> {
    Ok(u16_at(data, 6)? != 0)
}

/// Parses and validates the header, stream slices, and output bounds of a
/// transformed `glyf` without allocating. O(1).
fn parse_glyf_streams(
    data: &[u8],
    loca_length: u32,
    limit: u64,
    glyf_hint: usize,
) -> Result<GlyfStreams<'_>> {
    let long = long_offsets(data)?;
    let mut reader = Reader::new(data);
    reader.skip(2)?;
    let options = reader.u16()?;
    let glyphs = usize::from(reader.u16()?);
    reader.skip(2)?;
    let mut sizes = [0usize; 7];
    for size in &mut sizes {
        *size = reader.u32()? as usize;
    }
    if loca_length as usize != (glyphs + 1) * if long { 4 } else { 2 } {
        return Err(Error::Malformed("WOFF2 loca length"));
    }
    let contours = reader.bytes(sizes[0])?;
    let points = reader.bytes(sizes[1])?;
    let flags = reader.bytes(sizes[2])?;
    let glyph_data = reader.bytes(sizes[3])?;
    let composites = reader.bytes(sizes[4])?;
    let boxes_all = reader.bytes(sizes[5])?;
    let instructions = reader.bytes(sizes[6])?;
    let overlap = if options & 1 != 0 {
        Some(reader.bytes(glyphs.div_ceil(8))?)
    } else {
        None
    };
    let bitmap_size = 4 * glyphs.div_ceil(32);
    if boxes_all.len() < bitmap_size || contours.len() < 2 * glyphs {
        return Err(Error::Malformed("WOFF2 glyf streams"));
    }
    let (box_bitmap, boxes) = boxes_all.split_at(bitmap_size);
    // Each glyph's header, padding, and instruction length, and per point
    // at most a flag and two words, bound the output before it is made.
    let bound = 13 * glyphs as u64
        + 2 * points.len() as u64
        + instructions.len() as u64
        + 5 * flags.len() as u64
        + composites.len() as u64;
    if bound > limit {
        return Err(Error::Limit("decoded font size"));
    }
    let estimate = if glyf_hint > 0 {
        (glyf_hint as u64).saturating_add(glyf_hint as u64 / 16)
    } else {
        12 * glyphs as u64
            + 2 * flags.len() as u64
            + instructions.len() as u64
            + composites.len() as u64
    }
    .min(bound) as usize;
    Ok(GlyfStreams {
        long,
        glyphs,
        contours,
        points,
        flags,
        glyph_data,
        composites,
        box_bitmap,
        boxes,
        instructions,
        overlap,
        bound,
        estimate,
    })
}

/// Rebuilds the transformed `glyf` in `data` and its `loca`, `loca_length`
/// bytes long before compression. `loca`'s offsets take the size the
/// transform states, as W3C WOFF2, 5.3, requires, or four bytes when two
/// do not reach the end of the rebuilt `glyf`, whose flags an encoder may
/// have packed tighter. A `glyf` that may take more than `limit` bytes is
/// not rebuilt. O(output bytes).
fn reconstruct_glyf(
    data: &[u8],
    loca_length: u32,
    limit: u64,
    glyf_hint: usize,
    need_x_mins: bool,
) -> Result<Rebuilt> {
    let streams = parse_glyf_streams(data, loca_length, limit, glyf_hint)?;
    let mut glyf = Vec::with_capacity(streams.estimate);
    let (_, loca, long, x_mins) = reconstruct_glyf_into(streams, need_x_mins, &mut glyf)?;
    Ok(Rebuilt {
        glyf,
        loca,
        long,
        x_mins,
    })
}

/// Branchless 32-bit triplet decoding row (W3C WOFF2, 5.2).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct TripletFast {
    /// `32 - 8 * bytes` (24, 16, 8, or 0) for shifting a big-endian `u32` load.
    rshift: u8,
    bytes: u8,
    y_bits: u8,
    /// Non-zero for indices `20..84`: precomputed TrueType flag bits
    /// (`X_SHORT | Y_SHORT | signs`).
    fast_1b: u8,
    y_mask: u32,
    base_x: i16,
    base_y: i16,
    /// `0` for `+1`, `-1` for `-1`, enabling branchless `(v ^ sign) - sign`.
    sign_x: i16,
    sign_y: i16,
}

/// Row `index` of the triplet encoding table (W3C WOFF2, 5.2). O(1).
const fn triplet_row(index: i16) -> TripletFast {
    let (bytes, y_bits, base_x, base_y) = match index {
        0..10 => (1, 8, 0, index / 2 * 256),
        10..20 => (1, 0, (index - 10) / 2 * 256, 0),
        20..84 => {
            let step = (index - 20) / 4;
            (1, 4, 1 + step / 4 * 16, 1 + step % 4 * 16)
        }
        84..120 => {
            let step = (index - 84) / 4;
            (2, 8, 1 + step / 3 * 256, 1 + step % 3 * 256)
        }
        120..124 => (3, 12, 0, 0),
        _ => (4, 16, 0, 0),
    };
    // Bit 0 is the sign of the only delta, or of x with bit 1 for y.
    let y_bit = if index < 10 { 1 } else { 2 };
    let sx_pos = index & 1 != 0;
    let sy_pos = index & y_bit != 0;
    let fast_1b = if index >= 20 && index < 84 {
        glyf::X_SHORT
            | glyf::Y_SHORT
            | if sx_pos { glyf::X_SAME_OR_POSITIVE } else { 0 }
            | if sy_pos { glyf::Y_SAME_OR_POSITIVE } else { 0 }
    } else {
        0
    };
    TripletFast {
        rshift: 32 - 8 * bytes,
        bytes,
        y_bits,
        fast_1b,
        y_mask: (1u32 << y_bits) - 1,
        base_x,
        base_y,
        sign_x: if sx_pos { 0 } else { -1 },
        sign_y: if sy_pos { 0 } else { -1 },
    }
}

static FAST_TRIPLETS: [TripletFast; 128] = {
    let mut rows = [triplet_row(0); 128];
    let mut index = 1;
    while index < 128 {
        rows[index] = triplet_row(index as i16);
        index += 1;
    }
    rows
};

/// Reads a `255UInt16` from raw pointer range `[p, end)`. O(1).
///
/// # Safety
/// `p` must be valid for reads up to `end` (with `*p <= end`).
#[inline(always)]
unsafe fn u255_ptr(p: &mut *const u8, end: *const u8) -> Result<u16> {
    let rem = (end as usize).saturating_sub(*p as usize);
    if rem == 0 {
        return Err(Error::Malformed("WOFF2 glyf streams"));
    }
    // SAFETY: `rem >= 1`, so `*p < end` is valid to read.
    let b = unsafe { **p };
    // SAFETY: `rem >= 1`, so advancing by 1 stays `<= end`.
    *p = unsafe { (*p).add(1) };
    if b < 253 {
        return Ok(u16::from(b));
    }
    if b == 253 {
        if rem < 3 {
            return Err(Error::Malformed("WOFF2 glyf streams"));
        }
        // SAFETY: `rem >= 3`, so 2 bytes remain after the lead byte.
        let v = u16::from_be(unsafe { (*p).cast::<u16>().read_unaligned() });
        // SAFETY: `rem >= 3`, so advancing by 2 stays `<= end`.
        *p = unsafe { (*p).add(2) };
        Ok(v)
    } else {
        if rem < 2 {
            return Err(Error::Malformed("WOFF2 glyf streams"));
        }
        // SAFETY: `rem >= 2`, so 1 byte remains after the lead byte.
        let n = u16::from(unsafe { **p });
        // SAFETY: `rem >= 2`, so advancing by 1 stays `<= end`.
        *p = unsafe { (*p).add(1) };
        Ok(if b == 255 { 253 + n } else { 506 + n })
    }
}

/// Cold tail reader for big-endian `1..=4`-byte triplet payloads when fewer
/// than 4 bytes remain in the stream. O(bytes).
///
/// # Safety
/// `p` must be valid for reads up to `end` (with `*p <= end`).
#[cold]
unsafe fn read_be_slow(p: &mut *const u8, end: *const u8, bytes: usize) -> Result<u32> {
    if (end as usize).saturating_sub(*p as usize) < bytes {
        return Err(Error::Malformed("WOFF2 glyf streams"));
    }
    let mut v = 0u32;
    for _ in 0..bytes {
        // SAFETY: remaining length was verified `>= bytes`.
        unsafe {
            v = (v << 8) | u32::from(**p);
            *p = (*p).add(1);
        }
    }
    Ok(v)
}

/// Reconstructs a validated transformed `glyf` directly into the tail of
/// `glyf_out`, using branchless 32-bit triplet decoding, a zero-branch
/// `20..84` short-pair fast path, pre-checked pointer streams, and inline
/// pointer RLE flag emission. Returns `(glyf_bytes_written, loca, long, x_mins)`.
/// O(output bytes).
fn reconstruct_glyf_into(
    streams: GlyfStreams<'_>,
    need_x_mins: bool,
    glyf_out: &mut Vec<u8>,
) -> Result<(usize, Vec<u8>, bool, Vec<i16>)> {
    let glyphs = streams.glyphs;
    let bound = streams.bound;
    let base_off = glyf_out.len();
    let mut offsets = Vec::with_capacity(glyphs + 1);
    let mut x_mins = Vec::with_capacity(if need_x_mins { glyphs } else { 0 });

    let mut composites = Reader::new(streams.composites);
    let mut instructions = Reader::new(streams.instructions);
    let box_bitmap = streams.box_bitmap;
    let overlap = streams.overlap;

    let mut c_ptr = streams.contours.as_ptr();
    let mut p_ptr = streams.points.as_ptr();
    // SAFETY: `ptr.add(slice.len())` is the one-past-the-end pointer of `streams.points`.
    let p_end = unsafe { p_ptr.add(streams.points.len()) };
    let mut f_ptr = streams.flags.as_ptr();
    // SAFETY: `ptr.add(slice.len())` is the one-past-the-end pointer of `streams.flags`.
    let f_end = unsafe { f_ptr.add(streams.flags.len()) };
    let mut g_ptr = streams.glyph_data.as_ptr();
    // SAFETY: `ptr.add(slice.len())` is the one-past-the-end pointer of `streams.glyph_data`.
    let g_end = unsafe { g_ptr.add(streams.glyph_data.len()) };
    let g_has_4 = streams.glyph_data.len() >= 4;
    let g_fast_end = if g_has_4 {
        // SAFETY: `streams.glyph_data.len() >= 4`, so `g_end.sub(4)` stays within the slice.
        unsafe { g_end.sub(4) }
    } else {
        g_ptr
    };
    let mut box_ptr = streams.boxes.as_ptr();
    // SAFETY: `ptr.add(slice.len())` is the one-past-the-end pointer of `streams.boxes`.
    let box_end = unsafe { box_ptr.add(streams.boxes.len()) };

    // Reusable scratch buffers grown once to the largest glyph's point count.
    let mut s_flags: Vec<u8> = Vec::with_capacity(512);
    let mut s_x: Vec<u8> = Vec::with_capacity(1024);
    let mut s_y: Vec<u8> = Vec::with_capacity(1024);
    let mut ends: Vec<u16> = Vec::with_capacity(32);

    for g in 0..glyphs {
        offsets.push((glyf_out.len() - base_off) as u32);
        // SAFETY: `parse_glyf_streams` verified `contours.len() >= 2 * glyphs`.
        let nc = i16::from_be(unsafe { c_ptr.cast::<i16>().read_unaligned() });
        // SAFETY: `parse_glyf_streams` verified `contours.len() >= 2 * glyphs`.
        c_ptr = unsafe { c_ptr.add(2) };
        // SAFETY: `parse_glyf_streams` verified `box_bitmap.len() == 4 * glyphs.div_ceil(32)`.
        let explicit = unsafe { *box_bitmap.get_unchecked(g >> 3) } & (0x80 >> (g & 7)) != 0;

        let x_min = match nc {
            0 if explicit => return Err(Error::Malformed("WOFF2 empty glyph with a box")),
            0 => 0i16,
            -1 if explicit => {
                if (box_end as usize).saturating_sub(box_ptr as usize) < 8 {
                    return Err(Error::Malformed("WOFF2 glyf streams"));
                }
                // SAFETY: verified at least 8 bytes remain in `boxes`.
                let bounds = unsafe {
                    let b = [
                        i16::from_be(box_ptr.cast::<i16>().read_unaligned()),
                        i16::from_be(box_ptr.add(2).cast::<i16>().read_unaligned()),
                        i16::from_be(box_ptr.add(4).cast::<i16>().read_unaligned()),
                        i16::from_be(box_ptr.add(6).cast::<i16>().read_unaligned()),
                    ];
                    box_ptr = box_ptr.add(8);
                    b
                };
                push_header(glyf_out, -1, bounds);
                let (clen, instructed) = components(composites)?;
                glyf_out.extend_from_slice(composites.bytes(clen)?);
                if instructed {
                    // SAFETY: `g_ptr <= g_end` within `streams.glyph_data`.
                    let il = unsafe { u255_ptr(&mut g_ptr, g_end)? };
                    glyf_out.extend_from_slice(&il.to_be_bytes());
                    glyf_out.extend_from_slice(instructions.bytes(usize::from(il))?);
                }
                bounds[0]
            }
            -1 => return Err(Error::Malformed("WOFF2 composite without a box")),
            1.. => {
                let nc_u = nc as usize;
                ends.clear();
                let mut total = 0usize;
                for _ in 0..nc_u {
                    // SAFETY: `p_ptr <= p_end` within `streams.points`.
                    total += usize::from(unsafe { u255_ptr(&mut p_ptr, p_end)? });
                    if total > 0xffff {
                        return Err(Error::Malformed("WOFF2 glyph points"));
                    }
                    ends.push((total as u16).wrapping_sub(1));
                }
                if (f_end as usize).saturating_sub(f_ptr as usize) < total {
                    return Err(Error::Malformed("WOFF2 glyf streams"));
                }
                if s_flags.capacity() < total {
                    s_flags.reserve(total);
                }
                if s_x.capacity() < total * 2 {
                    s_x.reserve(total * 2);
                }
                if s_y.capacity() < total * 2 {
                    s_y.reserve(total * 2);
                }

                let mut fp = s_flags.as_mut_ptr();
                let mut xp = s_x.as_mut_ptr();
                let mut yp = s_y.as_mut_ptr();
                let fp0 = fp;
                let xp0 = xp;
                let yp0 = yp;

                let (mut x, mut y) = (0i32, 0i32);
                let (mut xmin, mut ymin, mut xmax, mut ymax) =
                    (i32::MAX, i32::MAX, i32::MIN, i32::MIN);

                // SAFETY: `f_ptr` has at least `total` bytes left; `s_flags`
                // has capacity `>= total`, `s_x` and `s_y` have capacity
                // `>= 2 * total`; `g_ptr` reads are bounds-checked against
                // `g_end` / `g_fast_end`; `fl & 0x7f < 128 == FAST_TRIPLETS.len()`.
                unsafe {
                    let mut rem = total;
                    while rem > 0 {
                        let fl = *f_ptr;
                        f_ptr = f_ptr.add(1);
                        let row = FAST_TRIPLETS.get_unchecked(usize::from(fl & 0x7f));
                        if row.fast_1b != 0 && g_ptr < g_end {
                            // Indices 20..84 guarantee |dx|, |dy| in 1..=64 so
                            // both fit in one byte and the TT flag is in the LUT.
                            let b = *g_ptr;
                            g_ptr = g_ptr.add(1);
                            let ux = i32::from(b >> 4) + i32::from(row.base_x);
                            let uy = i32::from(b & 15) + i32::from(row.base_y);
                            *xp = ux as u8;
                            xp = xp.add(1);
                            *yp = uy as u8;
                            yp = yp.add(1);
                            *fp = row.fast_1b | (((fl >> 7) ^ 1) & 1);
                            fp = fp.add(1);
                            let sx = i32::from(row.sign_x);
                            let sy = i32::from(row.sign_y);
                            x += (ux ^ sx) - sx;
                            y += (uy ^ sy) - sy;
                            if x < xmin {
                                xmin = x;
                            }
                            if x > xmax {
                                xmax = x;
                            }
                            if y < ymin {
                                ymin = y;
                            }
                            if y > ymax {
                                ymax = y;
                            }
                            rem -= 1;
                            continue;
                        }
                        let dv = if g_has_4 && g_ptr <= g_fast_end {
                            let raw = u32::from_be(g_ptr.cast::<u32>().read_unaligned());
                            g_ptr = g_ptr.add(usize::from(row.bytes));
                            raw >> row.rshift
                        } else {
                            read_be_slow(&mut g_ptr, g_end, usize::from(row.bytes))?
                        };
                        let ux = (dv >> row.y_bits) as i32 + i32::from(row.base_x);
                        let uy = (dv & row.y_mask) as i32 + i32::from(row.base_y);
                        let sx = i32::from(row.sign_x);
                        let sy = i32::from(row.sign_y);
                        let dx = (ux ^ sx) - sx;
                        let dy = (uy ^ sy) - sy;

                        let mut out_f = ((fl >> 7) ^ 1) & 1;
                        if dx == 0 {
                            out_f |= glyf::X_SAME_OR_POSITIVE;
                        } else if (dx + 255) as u32 <= 510 {
                            *xp = dx.unsigned_abs() as u8;
                            xp = xp.add(1);
                            out_f |=
                                glyf::X_SHORT | if dx > 0 { glyf::X_SAME_OR_POSITIVE } else { 0 };
                        } else {
                            if !(-32_768..=32_767).contains(&dx) {
                                return Err(Error::Malformed("point delta past glyf's"));
                            }
                            xp.cast::<u16>().write_unaligned((dx as i16).to_be() as u16);
                            xp = xp.add(2);
                        }

                        if dy == 0 {
                            out_f |= glyf::Y_SAME_OR_POSITIVE;
                        } else if (dy + 255) as u32 <= 510 {
                            *yp = dy.unsigned_abs() as u8;
                            yp = yp.add(1);
                            out_f |=
                                glyf::Y_SHORT | if dy > 0 { glyf::Y_SAME_OR_POSITIVE } else { 0 };
                        } else {
                            if !(-32_768..=32_767).contains(&dy) {
                                return Err(Error::Malformed("point delta past glyf's"));
                            }
                            yp.cast::<u16>().write_unaligned((dy as i16).to_be() as u16);
                            yp = yp.add(2);
                        }

                        // Up to 65.535 valid 16-bit deltas sum within i32.
                        x += dx;
                        y += dy;
                        if x < xmin {
                            xmin = x;
                        }
                        if x > xmax {
                            xmax = x;
                        }
                        if y < ymin {
                            ymin = y;
                        }
                        if y > ymax {
                            ymax = y;
                        }

                        *fp = out_f;
                        fp = fp.add(1);
                        rem -= 1;
                    }
                }

                // SAFETY: `xp` stays within `s_x` at an offset `>= xp0`.
                let x_len = unsafe { xp.offset_from(xp0) as usize };
                // SAFETY: `yp` stays within `s_y` at an offset `>= yp0`.
                let y_len = unsafe { yp.offset_from(yp0) as usize };
                // SAFETY: `g_ptr <= g_end` within `streams.glyph_data`.
                let il = usize::from(unsafe { u255_ptr(&mut g_ptr, g_end)? });
                let instr = instructions.bytes(il)?;
                let bounds = if explicit {
                    if (box_end as usize).saturating_sub(box_ptr as usize) < 8 {
                        return Err(Error::Malformed("WOFF2 glyf streams"));
                    }
                    // SAFETY: verified at least 8 bytes remain in `boxes`.
                    unsafe {
                        let b = [
                            i16::from_be(box_ptr.cast::<i16>().read_unaligned()),
                            i16::from_be(box_ptr.add(2).cast::<i16>().read_unaligned()),
                            i16::from_be(box_ptr.add(4).cast::<i16>().read_unaligned()),
                            i16::from_be(box_ptr.add(6).cast::<i16>().read_unaligned()),
                        ];
                        box_ptr = box_ptr.add(8);
                        b
                    }
                } else if total == 0 {
                    [0; 4]
                } else {
                    // The low 16 bits of each, as `woff2_decompress` stores them:
                    // the x minimum places the outline at its side bearing.
                    [xmin as i16, ymin as i16, xmax as i16, ymax as i16]
                };

                // SAFETY: `overlap` has length `glyphs.div_ceil(8)`.
                let ov = overlap.is_some_and(
                    |bm| unsafe { *bm.get_unchecked(g >> 3) } & (0x80 >> (g & 7)) != 0,
                );
                if ov && total > 0 {
                    // SAFETY: `total > 0` implies `s_flags` has at least 1 initialised byte.
                    unsafe { *fp0 |= glyf::OVERLAP_SIMPLE };
                }

                // RLE flags emit at most `total` bytes; +2 covers optional 2-byte pad.
                let max_glyph_bytes = 10 + 2 * nc_u + 2 + il + total + x_len + y_len + 2;
                glyf_out.reserve(max_glyph_bytes);
                let old_len = glyf_out.len();
                // SAFETY: `glyf_out` has spare capacity `>= max_glyph_bytes`;
                // `fp0`, `xp0`, `yp0`, and `instr` are disjoint from `glyf_out`.
                unsafe {
                    let mut wp = glyf_out.as_mut_ptr().add(old_len);
                    wp.cast::<u16>().write_unaligned((nc as u16).to_be());
                    wp = wp.add(2);
                    for bound in bounds {
                        wp.cast::<u16>().write_unaligned((bound as u16).to_be());
                        wp = wp.add(2);
                    }
                    for &end in &ends {
                        wp.cast::<u16>().write_unaligned(end.to_be());
                        wp = wp.add(2);
                    }
                    wp.cast::<u16>().write_unaligned((il as u16).to_be());
                    wp = wp.add(2);
                    if il > 0 {
                        std::ptr::copy_nonoverlapping(instr.as_ptr(), wp, il);
                        wp = wp.add(il);
                    }
                    // Direct pointer RLE flag compression.
                    let mut i = 0usize;
                    while i < total {
                        let f = *fp0.add(i);
                        let mut run = 1usize;
                        let lim = (total - i).min(256);
                        while run < lim && *fp0.add(i + run) == f {
                            run += 1;
                        }
                        if run > 2 {
                            *wp = f | glyf::REPEAT;
                            *wp.add(1) = (run - 1) as u8;
                            wp = wp.add(2);
                        } else if run == 2 {
                            *wp = f;
                            *wp.add(1) = f;
                            wp = wp.add(2);
                        } else {
                            *wp = f;
                            wp = wp.add(1);
                        }
                        i += run;
                    }
                    if x_len > 0 {
                        std::ptr::copy_nonoverlapping(xp0, wp, x_len);
                        wp = wp.add(x_len);
                    }
                    if y_len > 0 {
                        std::ptr::copy_nonoverlapping(yp0, wp, y_len);
                        wp = wp.add(y_len);
                    }
                    let new_len = wp.offset_from(glyf_out.as_ptr()) as usize;
                    if (new_len - base_off) & 1 != 0 {
                        *wp = 0;
                        glyf_out.set_len(new_len + 1);
                    } else {
                        glyf_out.set_len(new_len);
                    }
                }
                bounds[0]
            }
            _ => return Err(Error::Malformed("WOFF2 contour count")),
        };

        if need_x_mins {
            x_mins.push(x_min);
        }
        // A short loca holds half of each offset.
        if (glyf_out.len() - base_off) & 1 != 0 {
            glyf_out.push(0);
        }
        if (glyf_out.len() - base_off) as u64 > bound {
            return Err(Error::Malformed("WOFF2 glyf past its bound"));
        }
    }
    let glyf_written = glyf_out.len() - base_off;
    offsets.push(glyf_written as u32);
    let (loca, long) = glyf::loca(&offsets, streams.long);
    Ok((glyf_written, loca, long, x_mins))
}

/// One point's delta from its triplet flag and data. O(1).
#[cfg(test)]
fn triplet(flag: u8, reader: &mut Reader) -> Result<(i32, i32)> {
    let row = &FAST_TRIPLETS[usize::from(flag & 0x7f)];
    let data = match row.bytes {
        1 => u32::from(reader.u8()?),
        2 => u32::from(reader.u16()?),
        3 => reader.u24()?,
        _ => reader.u32()?,
    };
    let ux = (data >> row.y_bits) as i32 + i32::from(row.base_x);
    let uy = (data & row.y_mask) as i32 + i32::from(row.base_y);
    let sx = i32::from(row.sign_x);
    let sy = i32::from(row.sign_y);
    Ok(((ux ^ sx) - sx, (uy ^ sy) - sy))
}

/// The length of the component records that `reader` starts with, and
/// whether instructions follow them. O(c) for c components.
fn components(mut reader: Reader) -> Result<(usize, bool)> {
    let start = reader.offset();
    let mut instructed = false;
    loop {
        let flags = reader.u16()?;
        reader.skip(2)?;
        reader.skip(if flags & 0x0001 != 0 { 4 } else { 2 })?;
        reader.skip(if flags & 0x0008 != 0 {
            2
        } else if flags & 0x0040 != 0 {
            4
        } else if flags & 0x0080 != 0 {
            8
        } else {
            0
        })?;
        instructed |= flags & 0x0100 != 0;
        if flags & 0x0020 == 0 {
            return Ok((reader.offset() - start, instructed));
        }
    }
}

/// Validates a transformed `hmtx` header and output length before allocating.
/// Returns `(flags, reader_after_flags)`. O(1).
fn validate_hmtx_header(
    data: &[u8],
    metrics: u16,
    glyphs: usize,
    length: u64,
) -> Result<(u8, Reader<'_>)> {
    let mut reader = Reader::new(data);
    let flags = reader.u8()?;
    if flags & 0xfc != 0 || flags & 3 == 0 {
        return Err(Error::Malformed("WOFF2 hmtx flags"));
    }
    let metrics_us = usize::from(metrics);
    let expected = 4u64
        .saturating_mul(metrics_us as u64)
        .saturating_add(2u64.saturating_mul(glyphs.saturating_sub(metrics_us) as u64));
    if metrics_us == 0 || metrics_us > glyphs || length != expected {
        return Err(Error::Malformed("WOFF2 hmtx counts"));
    }
    Ok((flags, reader))
}

/// Rebuilds `hmtx` directly into `dst` from its transform: the advances, then
/// the side bearings that are present, the others taken from `x_mins`.
/// O(g) for g glyphs.
fn reconstruct_hmtx_into(data: &[u8], metrics: u16, x_mins: &[i16], dst: &mut [u8]) -> Result<()> {
    let (flags, mut reader) = validate_hmtx_header(data, metrics, x_mins.len(), dst.len() as u64)?;
    let metrics = usize::from(metrics);
    let mut advances = reader;
    reader.skip(2 * metrics)?;
    let mut at = 0usize;
    for (glyph, &x_min) in x_mins.iter().enumerate() {
        let long = glyph < metrics;
        if long {
            dst[at..at + 2].copy_from_slice(advances.bytes(2)?);
            at += 2;
        }
        let left_out = if long { 1 } else { 2 };
        let bearing = if flags & left_out != 0 {
            x_min
        } else {
            reader.i16()?
        };
        dst[at..at + 2].copy_from_slice(&bearing.to_be_bytes());
        at += 2;
    }
    Ok(())
}

/// Rebuilds `hmtx`, `length` bytes long, from its transform: the
/// advances, then the side bearings that are present, the others taken
/// from `x_mins`. O(g) for g glyphs.
fn reconstruct_hmtx(data: &[u8], metrics: u16, x_mins: &[i16], length: u32) -> Result<Vec<u8>> {
    validate_hmtx_header(data, metrics, x_mins.len(), u64::from(length))?;
    let mut out = vec![0u8; length as usize];
    reconstruct_hmtx_into(data, metrics, x_mins, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::super::face::{Face, FaceInstance, Scratch};
    use super::super::super::outline::{IDENTITY, glyf::tests::simple_glyph};
    use super::super::super::tables::metrics::{Head, Metrics};
    use super::super::super::tables::tests::{Bytes, sfnt};
    use super::super::super::tables::{Directory, Font, glyf};
    use super::super::super::test_memory::peak_while;
    use super::super::tests::first_face;
    use super::*;

    /// Appends the low `count` bits of `value`, least significant first.
    fn put(bits: &mut Vec<bool>, value: u32, count: u32) {
        bits.extend((0..count).map(|i| value >> i & 1 != 0));
    }

    /// A Brotli stream holding `data` in uncompressed meta-blocks, then an
    /// empty last one.
    fn brotli_stored(data: &[u8]) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        // WBITS 16: a single 0 bit.
        put(&mut bits, 0, 1);
        let mut bytes = Vec::new();
        for chunk in data.chunks(65536) {
            put(&mut bits, 0, 1); // ISLAST
            put(&mut bits, 0, 2); // MNIBBLES 4
            put(&mut bits, chunk.len() as u32 - 1, 16);
            put(&mut bits, 1, 1); // ISUNCOMPRESSED
            while !bits.len().is_multiple_of(8) {
                bits.push(false);
            }
            flush(&mut bits, &mut bytes);
            bytes.extend(chunk);
        }
        put(&mut bits, 1, 1); // ISLAST
        put(&mut bits, 1, 1); // ISLASTEMPTY
        while !bits.len().is_multiple_of(8) {
            bits.push(false);
        }
        flush(&mut bits, &mut bytes);
        bytes
    }

    fn flush(bits: &mut Vec<bool>, bytes: &mut Vec<u8>) {
        for byte in bits.chunks(8) {
            bytes.push(
                byte.iter()
                    .enumerate()
                    .fold(0, |b, (i, &bit)| b | u8::from(bit) << i),
            );
        }
        bits.clear();
    }

    /// A table of a test file: its flags, its tag when not a known one, its
    /// original length, and its data in the stream.
    type Spec<'a> = (u8, Option<&'a [u8; 4]>, u32, Vec<u8>);

    /// A WOFF2 of `tables`.
    fn woff2(tables: &[Spec]) -> Vec<u8> {
        let stream: Vec<u8> = tables.iter().flat_map(|t| t.3.clone()).collect();
        woff2_of(tables, &brotli_stored(&stream))
    }

    /// A WOFF2 of `tables`, whose data the Brotli stream `compressed` holds.
    fn woff2_of(tables: &[Spec], compressed: &[u8]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.tag(b"wOF2")
            .u32(0x0001_0000)
            .u32(0)
            .u16(tables.len() as u16)
            .u16(0);
        out.u32(0)
            .u32(compressed.len() as u32)
            .u16(1)
            .u16(0)
            .u32(0)
            .u32(0)
            .u32(0)
            .u32(0)
            .u32(0);
        for (flags, tag, original, data) in tables {
            out.u8(*flags);
            if let Some(tag) = tag {
                out.tag(tag);
            }
            base(&mut out, *original);
            if (flags >> 6 == 0 && (flags & 0x3f == 10 || flags & 0x3f == 11))
                || (flags >> 6 == 1 && flags & 0x3f == 3)
            {
                base(&mut out, data.len() as u32);
            }
        }
        out.bytes(compressed);
        out.0
    }

    fn base(out: &mut Bytes, value: u32) {
        let mut groups = vec![(value & 0x7f) as u8];
        let mut rest = value >> 7;
        while rest > 0 {
            groups.push((rest & 0x7f) as u8 | 0x80);
            rest >>= 7;
        }
        for group in groups.iter().rev() {
            out.u8(*group);
        }
    }

    /// The WOFF2 `file` as a collection of `faces`, each the indices of the
    /// tables it lists, all below 253.
    fn collection(mut file: Vec<u8>, faces: &[&[u8]]) -> Vec<u8> {
        let mut directory = Bytes::default();
        directory.u32(0x0001_0000).u8(faces.len() as u8);
        for indices in faces {
            directory.u8(253).u16(indices.len() as u16);
            directory.u32(0x0001_0000).bytes(indices);
        }
        let stream = u32::from_be_bytes(file[20..24].try_into().unwrap());
        let end = file.len() - stream as usize;
        file.splice(end..end, directory.0);
        file[4..8].copy_from_slice(b"ttcf");
        file
    }

    /// A collection's face that lists its tables as often as it can holds
    /// each once, the first it lists of a tag.
    #[test]
    fn copies_a_table_once_however_often_a_face_lists_it() {
        let name = |fill| (5, None, 4 << 10, vec![fill; 4 << 10]);
        let file = woff2(&[name(1), name(2), (1, None, 4, vec![3; 4])]);
        let mut indices = vec![0; 0xffff];
        (indices[0], indices[7]) = (1, 2);
        let file = collection(file, &[&indices]);
        let name = Tag::new(b"name");
        let (face, peak) = peak_while(|| first_face(&file, &[HEAD, name]).unwrap());
        // The face's list, two bytes a table, as it grows and is sorted.
        assert!(peak < 512 << 10, "{peak} bytes");
        let held = face
            .tables
            .iter()
            .map(|table| (table.tag, table.data.as_deref().unwrap()));
        assert!(held.eq([(HEAD, &[3; 4][..]), (name, &[2; 4 << 10][..])]));
        let (whole, peak) = peak_while(|| super::super::open(&file, 0).unwrap());
        assert_eq!(whole.data.len(), 12 + 2 * 16 + 4 + (4 << 10));
        assert!(peak < 512 << 10, "{peak} bytes");
    }

    #[test]
    fn faces_share_one_run_of_the_stream() {
        let [name, post] = [Tag::new(b"name"), Tag::new(b"post")];
        let faces = [1, 2, 3].map(|fill| Sfnt {
            version: 0x0001_0000,
            tables: [
                (name, vec![fill; 8].into()),
                (post, vec![7; 4 << 10].into()),
            ]
            .into(),
        });
        let file = to_woff2(&write(&faces).unwrap()).unwrap();
        let (mut stream, wanted) = (Vec::new(), [name, post]);
        // The file has no fourth face.
        let decoded = super::super::tables(&file, 0..4, &wanted, &mut stream).unwrap();
        let decoded: Vec<Decoded> = decoded.collect::<Result<_>>().unwrap();
        assert_eq!(decoded.len(), 3);
        let held = |face: &Decoded| -> Vec<(Tag, Vec<u8>)> {
            let tables = face.tables.iter();
            let held = tables.map(|table| (table.tag, table.data.as_deref().unwrap().to_vec()));
            held.collect()
        };
        for (face, sfnt) in decoded.iter().zip(&faces) {
            let whole = sfnt
                .tables
                .iter()
                .map(|(&tag, table)| (tag, table.to_vec()));
            assert!(whole.eq(held(face)));
        }
        // One place in memory holds the `post` of all.
        let place = |face: &Decoded| face.tables[1].data.as_deref().unwrap().as_ptr();
        assert!(decoded.iter().all(|face| place(face) == place(&decoded[0])));
        assert!(super::super::open(&file, 3).is_err());
        assert!(super::super::open(&file, u32::MAX).is_err());
    }

    #[test]
    fn a_face_fails_alone_but_for_the_stream() {
        let post = Tag::new(b"post");
        let glyf = contour_glyphs(0, &[(&[(300, 300, true)], 0)]);
        let end = 4 + glyf.len() + 4;
        let file = woff2(&[
            (7, None, 4, vec![1; 4]),
            (10, None, 0, glyf),
            (7, None, 4, vec![2; 4]),
            (5, None, 4, vec![3; 4]),
        ]);
        // The second face lists a transformed `glyf` without its `loca`.
        let mut file = collection(file, &[&[0], &[1, 2], &[2]]);
        let posts = |file: &[u8], faces| -> Result<(Vec<Option<u8>>, usize)> {
            let (mut stream, wanted) = (Vec::new(), [post]);
            let faces = super::super::tables(file, faces, &wanted, &mut stream)?;
            let first = |face: Decoded| face.tables[0].data.as_deref().unwrap()[0];
            let first = faces.map(|face| face.ok().map(first)).collect();
            Ok((first, stream.len()))
        };
        assert_eq!(posts(&file, 0..3), Ok((vec![Some(1), None, Some(2)], end)));
        for (index, opens) in [(0, true), (1, false), (2, true), (3, false)] {
            assert_eq!(super::super::open(&file, index).is_ok(), opens, "{index}");
        }
        // The stream runs as far as the faces asked for take it, and one that
        // ends before that gives none of them.
        assert_eq!(posts(&file, 0..1), Ok((vec![Some(1)], 4)));
        let length = u32::from_be_bytes(file[20..24].try_into().unwrap()) - 12;
        file[20..24].copy_from_slice(&length.to_be_bytes());
        file.truncate(file.len() - 12);
        assert_eq!(posts(&file, 0..1), Ok((vec![Some(1)], 4)));
        assert!(posts(&file, 0..3).is_err());
    }

    #[test]
    fn unpacks_only_faces_that_agree_on_what_they_share() {
        let glyf = |format| contour_glyphs(format, &[(&[(300, 300, true)], 0)]);
        let file = woff2(&[
            (10, None, 0, glyf(0)),
            (11, None, 4, vec![]),
            (10, None, 0, glyf(1)),
            (11, None, 8, vec![]),
            (1, None, 54, vec![0; 54]),
        ]);
        let unpack = |faces: &[&[u8]]| unpack(&collection(file.clone(), faces));
        let font = unpack(&[&[0, 1, 4], &[0, 1], &[2, 3]]).unwrap();
        assert_eq!(super::super::faces(&font), Ok(3));
        // One `loca` with two `glyf`, one `glyf` with two `loca`, and one
        // `head` beside offsets of two sizes.
        assert!(unpack(&[&[0, 1], &[2, 1]]).is_err());
        assert!(unpack(&[&[0, 1], &[0, 3]]).is_err());
        assert!(unpack(&[&[0, 1, 4], &[2, 3, 4]]).is_err());
    }

    #[test]
    fn limits_the_side_bearings_that_few_bytes_make() {
        let hmtx = (0x40 | 3, None, 128 << 20, vec![3]);
        let file = woff2(&[hmtx.clone(), hmtx]);
        assert_eq!(unpack(&file), Err(Error::Limit("decoded font size")));
    }

    #[test]
    fn reads_variable_length_integers() {
        assert_eq!(base128(&mut Reader::new(&[0x3f])), Ok(63));
        assert_eq!(base128(&mut Reader::new(&[0x81, 0x00])), Ok(128));
        assert!(base128(&mut Reader::new(&[0x80, 0x01])).is_err());
        assert!(base128(&mut Reader::new(&[0x90, 0x80, 0x80, 0x80, 0x00])).is_err());
        assert_eq!(u255(&mut Reader::new(&[252])), Ok(252));
        assert_eq!(u255(&mut Reader::new(&[255, 0])), Ok(253));
        assert_eq!(u255(&mut Reader::new(&[254, 0])), Ok(506));
        assert_eq!(u255(&mut Reader::new(&[253, 0x12, 0x34])), Ok(0x1234));
    }

    #[test]
    fn decodes_triplets() {
        let one = |flag: u8, data: &[u8]| triplet(flag, &mut Reader::new(data)).unwrap();
        assert_eq!(one(1, &[5]), (0, 5));
        assert_eq!(one(2, &[5]), (0, -(256 + 5)));
        assert_eq!(one(11, &[7]), (7, 0));
        // Flag 20: dx = 1 + (b1 >> 4), dy = 1 + (b1 & 15), both negative.
        assert_eq!(one(20, &[0x23]), (-3, -4));
        assert_eq!(one(23, &[0x23]), (3, 4));
        // Flag 84 + 12 + 4: dx 1 + 256 + b1, dy 1 + 256 + b2, signs from bits.
        assert_eq!(one(100, &[1, 2]), (-258, -259));
        assert_eq!(one(123, &[0x12, 0x34, 0x56]), (0x123, 0x456));
        assert_eq!(one(127, &[1, 0, 2, 0]), (256, 512));
    }

    /// A transformed `glyf` of `glyphs` glyphs that states `options` and,
    /// as its `indexFormat`, `format`, and holds `streams`.
    fn transformed(options: u16, glyphs: usize, format: u16, streams: [&[u8]; 7]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(0).u16(options).u16(glyphs as u16).u16(format);
        for stream in streams {
            out.u32(stream.len() as u32);
        }
        for stream in streams {
            out.bytes(stream);
        }
        out.0
    }

    /// A point's x and y deltas, and whether it lies on the curve.
    type Delta = (i32, i32, bool);

    /// The transformed `glyf` of `glyphs`, stating `format` as its
    /// `indexFormat`: of each its one contour's points, in triplets of two
    /// words, and how many bytes of instructions it has. No box is given.
    fn contour_glyphs(format: u16, glyphs: &[(&[Delta], usize)]) -> Vec<u8> {
        let put = |out: &mut Bytes, value: usize| match value {
            0..253 => _ = out.u8(value as u8),
            _ => _ = out.u8(253).u16(value as u16),
        };
        let [mut counts, mut flags, mut data] = [(); 3].map(|()| Bytes::default());
        let mut instructions = 0;
        for &(deltas, length) in glyphs {
            put(&mut counts, deltas.len());
            for &(dx, dy, on) in deltas {
                flags.u8(124 | u8::from(dx >= 0) | u8::from(dy >= 0) << 1 | u8::from(!on) << 7);
                data.u16(dx.unsigned_abs() as u16)
                    .u16(dy.unsigned_abs() as u16);
            }
            put(&mut data, length);
            instructions += length;
        }
        transformed(
            0,
            glyphs.len(),
            format,
            [
                &[0, 1].repeat(glyphs.len()),
                &counts.0,
                &flags.0,
                &data.0,
                &[],
                &vec![0; 4 * glyphs.len().div_ceil(32)],
                &vec![0; instructions],
            ],
        )
    }

    /// The points of a glyph that takes 28.016 bytes of `glyf` with a flag
    /// and two words a point, and 16.248 packed: a run of 600 equal flags,
    /// then deltas on both sides of what one byte holds.
    fn many_points() -> Vec<(i16, i16, bool)> {
        const DELTAS: [(i16, i16); 8] = [
            (0, 300),
            (255, 0),
            (-255, -256),
            (256, 0),
            (3, 4),
            (3, 4),
            (3, 4),
            (-259, -48),
        ];
        let deltas = std::iter::repeat_n((1, 0), 600).chain(DELTAS.repeat(625));
        let (mut x, mut y) = (0, 0);
        deltas
            .enumerate()
            .map(|(index, (dx, dy))| {
                (x, y) = (x + dx, y + dy);
                (x, y, index < 600 || index % 3 > 0)
            })
            .collect()
    }

    /// A face of `glyphs` glyphs, each [`many_points`] in one contour, as
    /// a WOFF2 file whose transformed `glyf` states `stated` as its
    /// `indexFormat` and whose `head` gives `head`, and as an sfnt.
    fn large_face(glyphs: usize, stated: u16, head: u8) -> [Vec<u8>; 2] {
        let points = many_points();
        let mut last = (0, 0);
        let deltas: Vec<_> = (points.iter())
            .map(|&(x, y, on)| {
                let (from_x, from_y) = std::mem::replace(&mut last, (x, y));
                (i32::from(x - from_x), i32::from(y - from_y), on)
            })
            .collect();
        // As many bytes of instructions as `simple_glyph` gives.
        let glyf = contour_glyphs(stated, &vec![(&deltas[..], 2); glyphs]);
        let head_of = |format: u8| {
            let mut head = vec![0; 54];
            head[18..20].copy_from_slice(&1000u16.to_be_bytes());
            head[51] = format;
            head
        };
        let mut hhea = vec![0; 36];
        hhea[35] = 1;
        let hmtx = vec![0; 4 + 2 * (glyphs - 1)];
        let maxp = vec![0, 0, 0x50, 0, 0, glyphs as u8];
        let loca_length = (glyphs + 1) * if stated == 0 { 2 } else { 4 };
        let file = woff2(&[
            (10, None, 0, glyf),
            (11, None, loca_length as u32, vec![]),
            (1, None, 54, head_of(head)),
            (2, None, 36, hhea.clone()),
            (3, None, hmtx.len() as u32, hmtx.clone()),
            (4, None, 6, maxp.clone()),
        ]);
        let glyph = simple_glyph(&[points], false);
        let mut loca = Bytes::default();
        for index in 0..=glyphs {
            loca.u32((index * glyph.len()) as u32);
        }
        let plain = sfnt(
            0x0001_0000,
            &[
                (b"glyf", glyph.repeat(glyphs)),
                (b"head", head_of(1)),
                (b"hhea", hhea),
                (b"hmtx", hmtx),
                (b"loca", loca.0),
                (b"maxp", maxp),
            ],
        );
        [file, plain]
    }

    /// Whether the faces of two font files draw every glyph alike, drawing
    /// each.
    fn draw_alike(files: &[Vec<u8>; 2]) -> bool {
        let drawn = files.each_ref().map(|file| {
            let face = Face::parse(Cow::Owned(file.clone()), 0).unwrap();
            let instance = FaceInstance::new(Arc::new(face), &[]);
            let mut scratch = Scratch::default();
            (0..instance.face().glyph_count)
                .map(|glyph| {
                    let mut commands = Vec::new();
                    instance
                        .outline(glyph, IDENTITY, &mut scratch, &mut commands)
                        .unwrap();
                    assert!(!commands.is_empty());
                    commands
                })
                .collect::<Vec<_>>()
        });
        drawn[0] == drawn[1]
    }

    #[test]
    fn packs_glyphs_that_a_short_loca_reaches_only_packed() {
        let files = large_face(8, 0, 0);
        assert!(draw_alike(&files));
        let face = super::super::open(&files[0], 0).unwrap();
        let directory = Directory::parse(&face.data, 0).unwrap();
        let font = Font::new(&face.data, &directory);
        let length = |tag| font.table(tag).unwrap().len();
        assert_eq!((length(GLYF), length(LOCA)), (8 * 16_248, 2 * 9));
    }

    #[test]
    fn rebuilds_a_glyph_that_fills_the_bound() {
        // A header, an end point, an instruction length, a flag, two words,
        // and a byte of padding.
        let glyf = contour_glyphs(0, &[(&[(300, 300, true)], 0)]);
        assert_eq!(
            reconstruct_glyf(&glyf, 4, 20, 0, false).unwrap().glyf.len(),
            20
        );
        let short = reconstruct_glyf(&glyf, 4, 19, 0, false).map(|_| ());
        assert_eq!(short, Err(Error::Limit("decoded font size")));
    }

    #[test]
    fn gives_loca_four_byte_offsets_only_past_the_reach_of_two() {
        // Each glyph takes 15 bytes and its instructions, and the first is
        // padded to 65.536 bytes.
        for (last, end, long) in [(65_519, 131_070, false), (65_521, 131_072, true)] {
            let point = &[(0, 0, true)][..];
            let glyf = contour_glyphs(0, &[(point, 65_521), (point, last)]);
            let rebuilt = reconstruct_glyf(&glyf, 6, u64::MAX, 0, false).unwrap();
            assert_eq!((rebuilt.glyf.len(), rebuilt.long), (end, long));
            let loca = glyf::Loca::new(&rebuilt.loca, long, 2).unwrap();
            assert_eq!(loca.range(1), Ok(65_536..end));
        }
    }

    #[test]
    fn head_gives_the_offset_size_of_the_loca_beside_it() {
        // Glyphs, the indexFormat the transform states, head's own, and the
        // rebuilt loca's: as stated, whatever head gave, unless two-byte
        // offsets do not reach every glyph.
        for (glyphs, stated, head, long) in [
            (8, 0, 0, false),
            (8, 0, 1, false),
            (8, 1, 0, true),
            (8, 1, 1, true),
            (8, 2, 1, true),
            (9, 0, 0, true),
            (9, 0, 1, true),
            (9, 1, 0, true),
        ] {
            let files = large_face(glyphs, stated, head);
            assert!(draw_alike(&files), "{glyphs} glyphs, {stated}, {head}");
            let format = |wanted: &[Tag]| {
                let face = first_face(&files[0], wanted).unwrap();
                let table = |tag| face.tables.iter().find(|table| table.tag == tag).unwrap();
                let head = Head::parse(table(HEAD).data.as_deref().unwrap()).unwrap();
                (head.long_loca, table(LOCA).length as usize)
            };
            let entries = |long| (long, (glyphs + 1) * if long { 4 } else { 2 });
            assert_eq!(format(&[HEAD, GLYF]), entries(long));
            // Without glyf rebuilt, head and loca's length are as stated.
            assert_eq!(format(&[HEAD]), entries(stated != 0));
        }
    }

    #[test]
    fn a_face_copies_only_what_opentype_defines_of_a_head() {
        // The transform states two-byte offsets, and head four-byte ones.
        let mut head = vec![0; 1 << 20];
        head[51] = 1;
        let glyf = contour_glyphs(0, &[(&[(300, 300, true)], 0)]);
        let file = woff2(&[
            (10, None, 0, glyf),
            (11, None, 4, vec![]),
            (1, None, 1 << 20, head),
        ]);
        let face = first_face(&file, &[HEAD]).unwrap();
        let head = face.tables.iter().find(|table| table.tag == HEAD).unwrap();
        assert_eq!(
            (head.length, head.data.as_deref()),
            (54, Some(&[0; 54][..]))
        );
    }

    #[test]
    fn keeps_points_whose_positions_leave_16_bits() {
        let rebuild = |deltas: &[Delta]| {
            let glyf = contour_glyphs(0, &[(deltas, 0)]);
            reconstruct_glyf(&glyf, 4, u64::MAX, 0, false)
        };
        // Points at 0, 20.000, 40.000, and 20.000 along x, and at the same
        // below 0 along y.
        let forth = (20_000, -20_000, true);
        let rebuilt = rebuild(&[(0, 0, true), forth, forth, (-20_000, 20_000, true)]).unwrap();
        let loca = glyf::Loca::new(&rebuilt.loca, false, 1).unwrap();
        let glyph = glyf::glyph(&rebuilt.glyf, &loca, 0).unwrap().unwrap();
        // The box's 40.000 and −40.000 keep their low 16 bits.
        assert_eq!(glyph.bounds, [0, 25_536, -25_536, 0]);
        let (forth, back) = ([0x4e, 0x20], [0xb1, 0xe0]);
        let coordinates = [forth, forth, back, back, back, forth].concat();
        assert_eq!(glyph.body[..7], [0, 3, 0, 0, 0x31, 0x09, 2]);
        assert_eq!(glyph.body[7..19], coordinates);
        // A delta past 16 bits fits no glyf.
        assert!(rebuild(&[(-32_768, 32_767, true)]).is_ok());
        assert!(rebuild(&[(32_768, 0, true)]).is_err());
        assert!(rebuild(&[(0, -32_769, true)]).is_err());
    }

    #[test]
    fn rebuilds_a_transformed_glyf_loca_and_hmtx() {
        // Three glyphs: a triangle with a computed box, an empty glyph, and
        // a composite of the triangle with an explicit box; overlap flags
        // on the triangle.
        let contours = [0u8, 1, 0, 0, 0xff, 0xff];
        let points = [3u8];
        // Points (0, 0) on, (0, 100) off, (50, 100) on: flags 1 (dy +b),
        // then 10 + ... : dy 100 is flag 1 with data 100; dx 50 is flag 11
        // with data 50.
        let flags = [0x01u8, 0x81, 0x0b];
        let glyph_stream = [0u8, 100, 50, 0];
        let composite = {
            let mut c = Bytes::default();
            c.u16(0x0002).u16(0).u8(10).u8(20);
            c.0
        };
        let bitmap = [0b0010_0000u8, 0, 0, 0];
        let boxes = {
            let mut b = Bytes::default();
            b.bytes(&bitmap).i16(10).i16(20).i16(60).i16(120);
            b.0
        };
        let mut glyf = transformed(
            1,
            3,
            0,
            [
                &contours,
                &points,
                &flags,
                &glyph_stream,
                &composite,
                &boxes,
                &[],
            ],
        );
        glyf.push(0b1000_0000);
        let mut hhea = vec![0u8; 36];
        hhea[35] = 2;
        // hmtx: advances 500 and 600, the proportional bearings taken from
        // the boxes, the monospaced one stored: −7.
        let mut hmtx = Bytes::default();
        hmtx.u8(1).u16(500).u16(600).i16(-7);
        let file_of = |glyf: Vec<u8>| {
            woff2(&[
                (10, None, 0, glyf),
                (11, None, 8, vec![]),
                (2, None, 36, hhea.clone()),
                (0x40 | 3, None, 4 * 2 + 2, hmtx.0.clone()),
            ])
        };
        let file = file_of(glyf.clone());
        let face = super::super::open(&file, 0).unwrap();
        let directory = Directory::parse(&face.data, 0).unwrap();
        let font = Font::new(&face.data, &directory);
        let loca_data = font.table(LOCA).unwrap();
        let loca = glyf::Loca::new(loca_data, false, 3).unwrap();
        let glyf_data = font.table(GLYF).unwrap();
        let triangle = glyf::glyph(glyf_data, &loca, 0).unwrap().unwrap();
        assert_eq!(triangle.contours, 1);
        assert_eq!(triangle.bounds, [0, 0, 50, 100]);
        // End point 2, no instructions, flags with the overlap bit first,
        // then the x and y deltas other than 0 as bytes, and padding.
        assert_eq!(triangle.body, &[0, 2, 0, 0, 0x71, 0x34, 0x33, 50, 100, 0]);
        assert_eq!(glyf::glyph(glyf_data, &loca, 1), Ok(None));
        let composite = glyf::glyph(glyf_data, &loca, 2).unwrap().unwrap();
        assert_eq!(
            (composite.contours, composite.bounds),
            (-1, [10, 20, 60, 120])
        );
        let hmtx = Metrics::new(font.table(HMTX).unwrap(), 2).unwrap();
        assert_eq!((hmtx.advance(0), hmtx.bearing(0)), (500, 0));
        assert_eq!((hmtx.advance(1), hmtx.bearing(1)), (600, 0));
        assert_eq!((hmtx.advance(2), hmtx.bearing(2)), (600, -7));
        // Asked for only hhea, the face lists glyf, loca, and hmtx by
        // their lengths without rebuilding them; a transformed hmtx asked
        // for rebuilds glyf for its side bearings and gives what the whole
        // face holds.
        let listed = |face: &Decoded| -> Vec<(Tag, u32, bool)> {
            (face.tables.iter())
                .map(|t| (t.tag, t.length, t.data.is_some()))
                .collect()
        };
        let part = first_face(&file, &[HHEA]).unwrap();
        assert_eq!(
            listed(&part),
            [
                (GLYF, 0, false),
                (HHEA, 36, true),
                (HMTX, 10, false),
                (LOCA, 8, false)
            ]
        );
        let part = first_face(&file, &[HMTX]).unwrap();
        assert_eq!(part.tables[2].data.as_deref(), font.table(HMTX));
        assert_eq!(part.tables[0].length as usize, glyf_data.len());
        // A glyf transform that fails to rebuild fails only the tables
        // that need it.
        let mut index_format = glyf;
        index_format[7] = 2;
        let bad = file_of(index_format);
        assert!(super::super::open(&bad, 0).is_err());
        for wanted in [GLYF, LOCA, HMTX] {
            assert!(first_face(&bad, &[wanted]).is_err());
        }
        assert!(first_face(&bad, &[HHEA]).is_ok());
    }

    #[test]
    fn runs_the_stream_only_as_far_as_the_tables_asked_for() {
        // The directory's tables need 4 + 10 bytes; the stream holds 7.
        let file = woff2(&[
            (1, None, 4, vec![1, 2, 3, 4]),
            (63, Some(b"ABCD"), 10, vec![5, 6, 7]),
        ]);
        assert!(super::super::open(&file, 0).is_err());
        assert!(first_face(&file, &[Tag::new(b"ABCD")]).is_err());
        let face = first_face(&file, &[Tag::new(b"head")]).unwrap();
        assert_eq!(face.tables[1].data.as_deref(), Some(&[1u8, 2, 3, 4][..]));
        assert_eq!(
            (face.tables[0].tag, face.tables[0].length),
            (Tag::new(b"ABCD"), 10)
        );
        // A stream that ends with the tables asked for, short of the
        // others, is cut short.
        let file = woff2(&[
            (1, None, 4, vec![1, 2, 3, 4]),
            (63, Some(b"ABCD"), 3, vec![]),
        ]);
        assert!(first_face(&file, &[Tag::new(b"head")]).is_err());
    }

    #[test]
    fn limits_the_work_of_a_files_stream() {
        // Meta-blocks of one byte x, each with three codes of one symbol:
        // (64 + 256) + (64 + 704) + (64 + 64) units in under ten bytes.
        let open = |blocks: u32| {
            let mut bits = Vec::new();
            put(&mut bits, 0, 1);
            for _ in 0..blocks {
                put(&mut bits, 0, 1 + 2 + 16 + 1);
                put(&mut bits, 0, 3 + 6 + 2 + 2);
                for (symbol, width) in [(u32::from(b'x'), 8), (8, 10), (0, 6)] {
                    put(&mut bits, 1, 4);
                    put(&mut bits, symbol, width);
                }
            }
            put(&mut bits, 0b11, 2);
            let mut stream = Vec::new();
            flush(&mut bits, &mut stream);
            let file = woff2_of(&[(1, None, blocks, Vec::new())], &stream);
            super::super::open(&file, 0).map(|face| face.data.len())
        };
        assert_eq!(open(400), Ok(12 + 16 + 400));
        assert_eq!(open(450), Err(Error::Limit("work of decoding a font")));
    }

    #[test]
    fn limits_a_files_decoded_size_by_its_own() {
        // The limit of a WOFF2 of `tables`, and what opening it gives.
        let open = |tables: &[Spec], stream: &[u8]| {
            let file = woff2_of(tables, stream);
            let opened = super::super::open(&file, 0).map(|_| ());
            ((16 << 20) + 64 * file.len() as u32, opened)
        };
        let past = Err(Error::Limit("decoded font size"));
        let table = |length| open(&[(1, None, length, Vec::new())], &[]);
        let (limit, _) = table(16 << 20);
        let cut = Err(Error::Malformed("WOFF2 stream"));
        assert_eq!(table(limit), (limit, cut));
        assert_eq!(table(limit + 1), (limit, past));
        // A glyf transform of one empty glyph, and flags that no point takes.
        let glyf = |flags: u32| {
            let mut head = [0; 38];
            (head[5], head[11], head[31]) = (1, 2, 4);
            head[16..20].copy_from_slice(&flags.to_be_bytes());
            let length = 38 + flags + 4;
            let (mut bits, mut stream) = (Vec::new(), Vec::new());
            // Up to the glyph's contour count as they are.
            put(&mut bits, 0, 4);
            put(&mut bits, 38 - 1, 16);
            put(&mut bits, 1, 1);
            flush(&mut bits, &mut stream);
            stream.extend(head);
            // The zeros after it in one copy from four bytes back, of 2.118
            // bytes and what 24 bits say.
            put(&mut bits, 0b1001, 4);
            put(&mut bits, length - 38 - 1, 24);
            put(&mut bits, 0, 3 + 6 + 2 + 2);
            for (symbol, width) in [(0, 8), (6 << 6 | 7, 10), (0, 6)] {
                put(&mut bits, 1, 4);
                put(&mut bits, symbol, width);
            }
            put(&mut bits, length - 38 - 2118, 24);
            flush(&mut bits, &mut stream);
            let table = (10, None, length, vec![0; length as usize]);
            open(&[table, (11, None, 4, Vec::new())], &stream)
        };
        // A flag may give five bytes, and the glyph 13.
        let (limit, _) = glyf(3 << 20);
        let most = (limit - 13) / 5;
        assert_eq!(glyf(most), (limit, Ok(())));
        assert_eq!(glyf(most + 1), (limit, past));
    }

    #[test]
    fn keeps_untransformed_tables_and_rejects_bad_directories() {
        let file = woff2(&[
            (1, None, 4, vec![1, 2, 3, 4]),
            (63, Some(b"ABCD"), 3, vec![5, 6, 7]),
        ]);
        let face = super::super::open(&file, 0).unwrap();
        let directory = Directory::parse(&face.data, 0).unwrap();
        let font = Font::new(&face.data, &directory);
        assert_eq!(font.table(Tag::new(b"head")), Some(&[1u8, 2, 3, 4][..]));
        assert_eq!(font.table(Tag::new(b"ABCD")), Some(&[5u8, 6, 7][..]));
        // A transform version a table may not have.
        let file = woff2(&[(0x80 | 1, None, 4, vec![1, 2, 3, 4])]);
        assert!(super::super::open(&file, 0).is_err());
        // A stream shorter than its tables.
        let mut file = woff2(&[(1, None, 4, vec![1, 2, 3, 4])]);
        file[48 + 1] = 5;
        assert!(super::super::open(&file, 0).is_err());
    }

    #[test]
    fn rejects_hostile_hmtx_length_before_allocating() {
        assert_eq!(
            reconstruct_hmtx(&[1], 1, &[0], u32::MAX),
            Err(Error::Malformed("WOFF2 hmtx counts"))
        );
    }

    #[test]
    fn open_rejects_oversized_transformed_hmtx() {
        let glyf = contour_glyphs(0, &[(&[(10, 10, true)], 0)]);
        let mut hhea = vec![0u8; 36];
        hhea[35] = 1;
        let file = woff2(&[
            (10, None, 0, glyf),
            (11, None, 4, vec![]),
            (2, None, 36, hhea),
            (0x40 | 3, None, 250_000_000, vec![1, 0, 10]),
        ]);
        assert_eq!(
            super::super::open(&file, 0).map(|_| ()),
            Err(Error::Limit("decoded font size"))
        );
    }

    #[test]
    fn unpacks_head_longer_than_54_with_valid_checksum() {
        let mut head = vec![0x55u8; 100];
        head[50] = 0;
        head[51] = 1;
        let glyf = contour_glyphs(0, &[(&[(300, 300, true)], 0)]);
        let file = woff2(&[
            (10, None, 0, glyf),
            (11, None, 4, vec![]),
            (1, None, 100, head),
        ]);
        let unpacked = unpack(&file).unwrap();
        let directory = Directory::parse(&unpacked, 0).unwrap();
        let head_rec = directory
            .records(&unpacked)
            .into_iter()
            .find(|r| r.tag == HEAD)
            .unwrap();
        assert_eq!(head_rec.length, 54);
        let start = head_rec.offset as usize;
        assert!(unpacked[start + 54..start + 100].iter().all(|&b| b == 0));
        assert_eq!(checksum(&unpacked), 0xb1b0_afba);
    }
}

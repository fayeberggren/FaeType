//! The cached index (`docs/design.md`, Discovery, Cache): the file of
//! [`FACES`](super::store::FACES) in the cache directory.
//!
//! It holds the walked directories with how many files each has and their
//! entries' names in one run of bytes; the face records' [`Records`], their
//! strings in one run of text and, in one run of data, the deduplicated
//! non-empty [`Coverage`] blocks, the files' paths, and then each face's
//! lists in turn; the coverage block length table; the walked files, each
//! with its path's length, its size, its times, its face count, and whether
//! its read was refused; and each file's face records in turn, a fixed
//! number of bytes each ([`FACE`]). Every coverage block is canonical
//! (unique, non-empty, first-appearance order across faces) and every other
//! part is told by its length alone. It is untrusted input: every count is
//! checked against the bytes left and against the limit the scan keeps to
//! (faces per file, names, instances, scripts, pages, and the index's
//! totals) before anything is allocated, every place in the records is
//! checked to lie within them, every value is validated as the scan that
//! wrote it would have made it, and a file that fails any check is
//! discarded and the index rebuilt. So the decoded index takes memory
//! linear in the file's size.
//!
//! The records read their parts from its text and data in place.

use std::io;
use std::os::unix::ffi::OsStrExt;
use std::sync::Arc;

use super::record::{
    Axes, COV_LEN_MASK, ColorFormats, Coverage, FIXED_MAX, FaceRecord, INSTANCE_ENTRY,
    ITALIC_RANGE, Interval, MAX_FACES, MAX_FILE, MAX_INSTANCES, MAX_NAME_BYTES, MAX_NAMES,
    MAX_SCRIPTS, NAME_ENTRY, OBLIQUE_RANGE, Parts, Records, Span, Str, TAG_ENTRY, WEIGHT_RANGE,
    WIDTH_RANGE, name_entry,
};
use super::scan::{Directory, Entries, FileEntry, Index, Kind, MAX_INDEX_FACES, Totals};
use super::store::{Corrupt, Reader, Stored, StreamWriter, TRUNCATED, Writer, is_path};

/// The most directory entries a cache file holds.
pub const MAX_ENTRIES: usize = 1 << 18;

/// Linux's `NAME_MAX`.
const MAX_NAME: usize = 255;

/// The most directories or files reserved ahead of reading them.
const RESERVE: usize = 1024;

/// The bytes of a face record: its index; its six names' places in the
/// text (start, then length, `u16::MAX` for none); its count of family
/// names; its weight, width, italic, and oblique intervals (minimum, then
/// maximum, zeros for none); a byte of flags (italic present, oblique
/// present, `morx` only, outlines, bold); its axes; its colour formats; its
/// counts of named instances and of script tags; and its coverage ID
/// (`u32::MAX` for empty coverage, else an index into the deduplicated
/// coverage table).
pub(crate) const FACE: usize = 4 + 6 * 6 + 2 + 4 * 8 + 3 + 2 + 2 + 4;

/// The bytes of a walked file: its path's length, its size, its
/// modification and status-change times, its face count, and 1 when its
/// read was refused, else 0.
const FILE: usize = 4 + 8 + 8 + 8 + 4 + 1;

/// Internal byte sink shared by `encode_into` (exact-size `Vec<u8>`) and
/// [`encode_stream`] (64 KiB streaming [`StreamWriter`]).
trait Sink {
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()>;
    #[inline]
    fn u32(&mut self, value: u32) -> io::Result<()> {
        self.write_all(&value.to_le_bytes())
    }
    #[inline]
    fn bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.u32(bytes.len() as u32)?;
        self.write_all(bytes)
    }
}

impl Sink for Writer {
    #[inline]
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.0.extend_from_slice(bytes);
        Ok(())
    }
}

/// Fixed 16 KiB batching sink over [`StreamWriter`] so small record writes are
/// coalesced before entering `StreamWriter::write_all` and its incremental
/// hasher.
struct BufSink<'a> {
    inner: &'a mut StreamWriter,
    buf: Vec<u8>,
}

const SINK_BUF: usize = 16 << 10;

impl<'a> BufSink<'a> {
    fn new(inner: &'a mut StreamWriter) -> BufSink<'a> {
        BufSink {
            inner,
            buf: Vec::with_capacity(SINK_BUF),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            self.inner.write_all(&self.buf)?;
            self.buf.clear();
        }
        Ok(())
    }
}

impl Sink for BufSink<'_> {
    #[inline]
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.buf.len() + bytes.len() <= self.buf.capacity() {
            self.buf.extend_from_slice(bytes);
            return Ok(());
        }
        self.flush()?;
        if bytes.len() >= self.buf.capacity() {
            self.inner.write_all(bytes)
        } else {
            self.buf.extend_from_slice(bytes);
            Ok(())
        }
    }
}

/// Compact open-addressed string interner used during index encoding to
/// globally deduplicate `Records::text` in deterministic insertion order.
#[derive(Default)]
struct TextPool {
    text: String,
    /// Power-of-two slots storing `(hash, Str)`. `Str::NONE` marks empty.
    slots: Vec<(u64, Str)>,
    len: usize,
}

/// 64-bit word-at-a-time multiply hash shared by [`TextPool`] and
/// [`CoveragePool`]. O(bytes.len()).
#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut state = 0x243f_6a88_85a3_08d3u64 ^ (bytes.len() as u64);
    let mix = |st: u64, word: u64| {
        let product = u128::from(st ^ word) * 0x9e37_79b9_7f4a_7c15;
        product as u64 ^ (product >> 64) as u64
    };
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        state = mix(state, u64::from_le_bytes(chunk.try_into().expect("8")));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        state = mix(state, u64::from_le_bytes(tail));
    }
    state
}

impl TextPool {
    /// Creates a pool pre-sized for `face_count` faces (avoiding repeated
    /// rehashes during encoding). O(cap).
    fn with_faces(face_count: usize) -> TextPool {
        let cap = (face_count.saturating_mul(4))
            .next_power_of_two()
            .clamp(32, 1 << 16);
        TextPool {
            text: String::with_capacity(face_count.saturating_mul(16).min(1 << 18)),
            slots: vec![(0u64, Str::NONE); cap],
            len: 0,
        }
    }

    /// Interns `s`, returning its canonical [`Str`] inside `self.text`.
    /// O(s.len()) expected amortised.
    fn intern(&mut self, s: &str) -> Str {
        if self.len * 2 >= self.slots.len() {
            let cap = (self.slots.len() * 2).max(32);
            let mut next = vec![(0u64, Str::NONE); cap];
            let mask = cap - 1;
            for &(h, at) in &self.slots {
                if at.len != u16::MAX {
                    let mut idx = (h as usize) & mask;
                    while next[idx].1.len != u16::MAX {
                        idx = (idx + 1) & mask;
                    }
                    next[idx] = (h, at);
                }
            }
            self.slots = next;
        }
        let h = hash_bytes(s.as_bytes());
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let (slot_h, slot_at) = self.slots[idx];
            if slot_at.len == u16::MAX {
                let start = self.text.len() as u32;
                let len = s.len() as u16;
                self.text.push_str(s);
                let at = Str { start, len };
                self.slots[idx] = (h, at);
                self.len += 1;
                return at;
            }
            if slot_h == h {
                let start = slot_at.start as usize;
                let end = start + usize::from(slot_at.len);
                if self.text.as_bytes().get(start..end) == Some(s.as_bytes()) {
                    return slot_at;
                }
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Compact open-addressed coverage block interner used during index encoding
/// to deduplicate identical non-empty [`Coverage`] blocks across faces in
/// deterministic first-appearance order.
struct CoveragePool {
    bytes: Vec<u8>,
    /// Spans of unique non-empty coverage blocks inside `self.bytes`.
    entries: Vec<Span>,
    /// Power-of-two slots storing `(hash, coverage_id)`. `u32::MAX` marks empty.
    slots: Vec<(u64, u32)>,
}

impl CoveragePool {
    /// Creates a pool pre-sized for `face_count` faces. O(cap).
    fn with_faces(face_count: usize) -> CoveragePool {
        let cap = (face_count.saturating_mul(2))
            .next_power_of_two()
            .clamp(16, 1 << 16);
        CoveragePool {
            bytes: Vec::with_capacity(face_count.saturating_mul(64).min(1 << 20)),
            entries: Vec::with_capacity(face_count.min(1024)),
            slots: vec![(0u64, u32::MAX); cap],
        }
    }

    /// Interns `block`, returning `u32::MAX` for an empty block or its
    /// canonical coverage ID otherwise. O(block.len()) expected amortised.
    fn intern(&mut self, block: &[u8]) -> u32 {
        if block.is_empty() {
            return u32::MAX;
        }
        if self.entries.len() * 2 >= self.slots.len() {
            let cap = (self.slots.len() * 2).max(16);
            let mut next = vec![(0u64, u32::MAX); cap];
            let mask = cap - 1;
            for &(h, id) in &self.slots {
                if id != u32::MAX {
                    let mut idx = (h as usize) & mask;
                    while next[idx].1 != u32::MAX {
                        idx = (idx + 1) & mask;
                    }
                    next[idx] = (h, id);
                }
            }
            self.slots = next;
        }
        let h = hash_bytes(block);
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let (slot_h, slot_id) = self.slots[idx];
            if slot_id == u32::MAX {
                let id = self.entries.len() as u32;
                let start = self.bytes.len() as u32;
                self.bytes.extend_from_slice(block);
                self.entries.push(Span {
                    start,
                    len: block.len() as u32,
                });
                self.slots[idx] = (h, id);
                return id;
            }
            if slot_h == h && &self.bytes[self.entries[slot_id as usize].range()] == block {
                return slot_id;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Precomputed encoding pools and exact sizes shared by `encode_into` and
/// [`encode_stream`].
struct EncodedPools {
    text: TextPool,
    interned: Vec<Str>,
    cov: CoveragePool,
    cov_ids: Vec<u32>,
    data_len: usize,
    #[cfg(test)]
    total_len: usize,
}

/// Builds the globally deduplicated text and coverage pools once, records
/// every interned [`Str`] and coverage ID in sequential face order, and
/// computes exact `data` and total payload byte lengths. O(n) for n bytes.
fn build_pools_and_sizes(index: &Index) -> EncodedPools {
    let mut text = TextPool::with_faces(index.faces.len());
    let mut interned = Vec::with_capacity(index.faces.len() * 8);
    let mut cov = CoveragePool::with_faces(index.faces.len());
    let mut cov_ids = Vec::with_capacity(index.faces.len());
    #[cfg(test)]
    let mut dir_bytes = 4usize;
    #[cfg(test)]
    for dir in &index.directories {
        dir_bytes += 4 + dir.path.as_os_str().as_bytes().len() + 8 + 8 + 8 + 1 + 4 + 4;
        dir_bytes += 4 + dir.entries.names.len() + 3 * dir.entries.ends.len();
    }
    let mut data_bytes = 0usize;
    for file in &index.files {
        data_bytes += file.path().as_os_str().as_bytes().len();
    }
    for face in &index.faces {
        for name in [
            face.family(),
            face.subfamily(),
            face.typographic_family(),
            face.typographic_subfamily(),
            face.wws_family(),
            face.wws_subfamily(),
        ] {
            interned.push(name.map_or(Str::NONE, |s| text.intern(s)));
        }
        let fam_count = face.parts.family_names_len() as usize / NAME_ENTRY;
        data_bytes += fam_count * NAME_ENTRY;
        for name in face.family_names() {
            interned.push(text.intern(name));
        }
        let inst_count = face.parts.instances_len() as usize / INSTANCE_ENTRY;
        data_bytes += inst_count * INSTANCE_ENTRY;
        for instance in face.named_instances() {
            interned.push(instance.name.map_or(Str::NONE, |s| text.intern(s)));
        }
        data_bytes += face.records.bytes(face.parts.scripts_span()).len();
        cov_ids.push(cov.intern(face.coverage().block()));
    }
    data_bytes += cov.bytes.len();
    #[cfg(test)]
    let total_len = {
        let text_bytes = 4 + text.text.len();
        let tables_bytes =
            4 + cov.entries.len() * 4 + 4 + index.files.len() * FILE + index.faces.len() * FACE;
        dir_bytes + text_bytes + 4 + data_bytes + tables_bytes
    };
    EncodedPools {
        text,
        interned,
        cov,
        cov_ids,
        data_len: data_bytes,
        #[cfg(test)]
        total_len,
    }
}

/// Encodes `index` into any [`Sink`] using the deduplicated text and coverage
/// pools and pre-interned IDs with zero intermediate `Records` or `tables`
/// copy and zero re-hashing. O(n) for n bytes.
fn encode_to<S: Sink>(index: &Index, sink: &mut S, pools: &EncodedPools) -> io::Result<()> {
    let entries: usize = index.directories.iter().map(|d| d.entries.ends.len()).sum();
    if entries > MAX_ENTRIES {
        return Err(io::Error::from(io::ErrorKind::FileTooLarge));
    }
    // 1. Directories.
    sink.u32(index.directories.len() as u32)?;
    for dir in &index.directories {
        sink.bytes(dir.path.as_os_str().as_bytes())?;
        let mut hdr = [0u8; 33];
        hdr[0..8].copy_from_slice(&dir.size.to_le_bytes());
        hdr[8..16].copy_from_slice(&dir.mtime.to_le_bytes());
        hdr[16..24].copy_from_slice(&dir.ctime.to_le_bytes());
        hdr[24] = u8::from(dir.is_link);
        hdr[25..29].copy_from_slice(&dir.files.to_le_bytes());
        hdr[29..33].copy_from_slice(&(dir.entries.ends.len() as u32).to_le_bytes());
        sink.write_all(&hdr)?;
        sink.bytes(&dir.entries.names)?;
        for (name, kind) in dir.entries.iter() {
            let len = (name.len() as u16).to_le_bytes();
            let k = match kind {
                Kind::Directory => 0,
                Kind::File => 1,
                Kind::Other => 2,
                Kind::Link => 3,
            };
            sink.write_all(&[k, len[0], len[1]])?;
        }
    }
    // 2. Globally deduplicated text block.
    sink.bytes(pools.text.text.as_bytes())?;
    // 3. Data block: deduplicated coverages, then file paths, then per-face lists.
    sink.u32(pools.data_len as u32)?;
    sink.write_all(&pools.cov.bytes)?;
    for file in &index.files {
        sink.write_all(file.path().as_os_str().as_bytes())?;
    }
    let mut cursor = 0usize;
    for face in &index.faces {
        // Skip the 6 fixed name slots (written in section 6).
        cursor += 6;
        let fam_len = face.parts.family_names_len() as usize / NAME_ENTRY;
        for &at in &pools.interned[cursor..cursor + fam_len] {
            let mut e = [0u8; NAME_ENTRY];
            e[0..4].copy_from_slice(&at.start.to_le_bytes());
            e[4..6].copy_from_slice(&at.len.to_le_bytes());
            sink.write_all(&e)?;
        }
        cursor += fam_len;
        for instance in face.named_instances() {
            let at = pools.interned[cursor];
            cursor += 1;
            let mut e = [0u8; INSTANCE_ENTRY];
            e[0..4].copy_from_slice(&at.start.to_le_bytes());
            e[4..6].copy_from_slice(&at.len.to_le_bytes());
            e[6..10].copy_from_slice(&instance.weight.to_bits().to_le_bytes());
            e[10..14].copy_from_slice(&instance.width.to_bits().to_le_bytes());
            e[14..18].copy_from_slice(&instance.italic.to_bits().to_le_bytes());
            e[18..22].copy_from_slice(&instance.oblique.to_bits().to_le_bytes());
            sink.write_all(&e)?;
        }
        sink.write_all(face.records.bytes(face.parts.scripts_span()))?;
    }
    // 4. Unique coverage block lengths (in canonical first-appearance order).
    sink.u32(pools.cov.entries.len() as u32)?;
    for entry in &pools.cov.entries {
        sink.u32(entry.len)?;
    }
    // 5. Fixed-size file table.
    sink.u32(index.files.len() as u32)?;
    for file in &index.files {
        let mut e = [0u8; FILE];
        e[0..4].copy_from_slice(&(file.path().as_os_str().as_bytes().len() as u32).to_le_bytes());
        e[4..12].copy_from_slice(&file.size.to_le_bytes());
        e[12..20].copy_from_slice(&file.mtime.to_le_bytes());
        e[20..28].copy_from_slice(&file.ctime.to_le_bytes());
        e[28..32].copy_from_slice(&file.faces.to_le_bytes());
        e[32] = u8::from(file.unreadable);
        sink.write_all(&e)?;
    }
    // 6. Fixed-size face table.
    cursor = 0;
    for (face_idx, face) in index.faces.iter().enumerate() {
        let mut e = [0u8; FACE];
        e[0..4].copy_from_slice(&face.index.to_le_bytes());
        for i in 0..6 {
            let at = pools.interned[cursor + i];
            e[4 + 6 * i..8 + 6 * i].copy_from_slice(&at.start.to_le_bytes());
            e[8 + 6 * i..10 + 6 * i].copy_from_slice(&at.len.to_le_bytes());
        }
        let fam_len = face.parts.family_names_len() as usize / NAME_ENTRY;
        let inst_len = face.parts.instances_len() as usize / INSTANCE_ENTRY;
        let script_len = face.parts.scripts_len() as usize / TAG_ENTRY;
        cursor += 6 + fam_len + inst_len;
        e[40..42].copy_from_slice(&(fam_len as u16).to_le_bytes());
        let mut off = 42usize;
        for interval in [
            Some(face.weight),
            Some(face.width),
            face.italic,
            face.oblique,
        ] {
            let interval = interval.unwrap_or(Interval { min: 0.0, max: 0.0 });
            e[off..off + 4].copy_from_slice(&interval.min.to_bits().to_le_bytes());
            e[off + 4..off + 8].copy_from_slice(&interval.max.to_bits().to_le_bytes());
            off += 8;
        }
        e[74] = u8::from(face.italic.is_some())
            | u8::from(face.oblique.is_some()) << 1
            | u8::from(face.morx_only) << 2
            | u8::from(face.outlines) << 3
            | u8::from(face.bold) << 4;
        e[75] = face.axes.0;
        e[76] = face.color.0;
        e[77..79].copy_from_slice(&(inst_len as u16).to_le_bytes());
        e[79..81].copy_from_slice(&(script_len as u16).to_le_bytes());
        e[81..85].copy_from_slice(&pools.cov_ids[face_idx].to_le_bytes());
        sink.write_all(&e)?;
    }
    Ok(())
}

/// The body of the file of `index`: what its records hold, wherever it
/// lies, copied into one deduplicated text, one deduplicated coverage table,
/// and one data, so equal indexes encode equally; an error for one past
/// what [`decode`] accepts. O(n).
#[cfg(test)]
pub(crate) fn encode(index: &Index) -> io::Result<Vec<u8>> {
    let mut payload = Writer::default();
    encode_into(index, &mut payload)?;
    Ok(payload.0)
}

/// Appends the encoded body of `index` directly into `payload` using a single
/// exact-sized reservation (zero `Vec` doubling, zero intermediate `Records` or
/// `tables` buffer). O(n).
#[cfg(test)]
pub(crate) fn encode_into(index: &Index, payload: &mut Writer) -> io::Result<()> {
    let pools = build_pools_and_sizes(index);
    payload.0.reserve_exact(pools.total_len);
    encode_to(index, payload, &pools)
}

/// Streams the encoded body of `index` directly to `stream` with only the
/// deduplicated text and coverage pools, a 16 KiB coalescing buffer, and
/// `stream`'s 64 KiB buffer allocated. O(n).
pub(crate) fn encode_stream(index: &Index, stream: &mut StreamWriter) -> io::Result<()> {
    let pools = build_pools_and_sizes(index);
    let mut sink = BufSink::new(stream);
    encode_to(index, &mut sink, &pools)?;
    sink.flush()
}

/// The index of a cache file's bytes, every field checked. O(n) for n
/// bytes: no two faces share a part, and each pair of a face's family names,
/// at most [`MAX_NAMES`] of [`MAX_NAME_BYTES`], is compared.
#[cfg(test)]
pub(crate) fn decode(data: &[u8]) -> Result<Index, Corrupt> {
    decode_impl(data)
}

/// Decodes `stored` taking ownership so `Records` reuses its backing
/// buffer for the `data` blob without copying it. O(n) for n bytes.
pub(crate) fn decode_stored(stored: Stored) -> Result<(Index, u64), Corrupt> {
    let (raw, body_start, sum) = stored.into_parts();
    decode_owned(raw, body_start).map(|index| (index, sum))
}

/// Slack threshold below which [`decode_owned`] reuses `raw` zero-copy
/// instead of compacting it down to `data` (keeps small-cache starts
/// zero-copy while trimming multi-MB caches).
const COMPACT_SLACK: usize = 512 << 10;

/// Decodes `raw[body_start..]`, reusing `raw` zero-copy when reclaimable slack
/// is below [`COMPACT_SLACK`], and otherwise compacting `raw` in place via
/// `copy_within` + `truncate` + `shrink_to_fit` (copying only the smaller
/// `tail`) so peak memory never holds two copies of `data`. O(n) for n bytes.
fn decode_owned(mut raw: Vec<u8>, body_start: usize) -> Result<Index, Corrupt> {
    let (mut index, text, data_start, data_len, rest_start) = {
        let body = &raw[body_start..];
        let mut reader = Reader::new(body);
        let (index, text) = decode_header(&mut reader)?;
        let data_bytes = reader.bytes()?;
        let data_len = data_bytes.len();
        let data_offset = body.len() - reader.left() - data_len;
        let rest_offset = body.len() - reader.left();
        (
            index,
            text,
            body_start + data_offset,
            data_len,
            body_start + rest_offset,
        )
    };
    if raw.capacity().saturating_sub(data_len) >= COMPACT_SLACK {
        let tail = raw[rest_start..].to_vec();
        raw.copy_within(data_start..data_start + data_len, 0);
        raw.truncate(data_len);
        raw.shrink_to_fit();
        let records = Arc::new(Records::from_backed(text, raw, 0, data_len));
        decode_tables(&tail, &records, &mut index)?;
    } else {
        let records = Arc::new(Records::from_backed(text, raw, data_start, data_len));
        decode_tables(records.raw_tail(rest_start), &records, &mut index)?;
    }
    Ok(index)
}

#[cfg(test)]
fn decode_impl(data: &[u8]) -> Result<Index, Corrupt> {
    let mut reader = Reader::new(data);
    let (mut index, text) = decode_header(&mut reader)?;
    let data_vec = reader.bytes()?.to_vec();
    let data_len = data_vec.len();
    let records = Arc::new(Records::from_backed(text, data_vec, 0, data_len));
    let tail = &data[data.len() - reader.left()..];
    decode_tables(tail, &records, &mut index)?;
    Ok(index)
}

/// Decodes the directory table and shared text block of an index. O(b) for b
/// bytes read.
fn decode_header(reader: &mut Reader<'_>) -> Result<(Index, String), Corrupt> {
    let mut index = Index::default();
    // A directory takes at least its path's length, size, two times, link flag,
    // two counts, and its names' length.
    let count = reader.count(4 + 8 + 8 + 8 + 1 + 4 + 4 + 4, usize::MAX)?;
    index.directories.reserve(count.min(RESERVE));
    let mut entries_left = MAX_ENTRIES;
    let mut first_file = 0_u32;
    for _ in 0..count {
        let path = reader.path()?.to_owned();
        let size = reader.u64()?;
        let mtime = reader.i64()?;
        let ctime = reader.i64()?;
        let is_link = match reader.u8()? {
            0 => false,
            1 => true,
            _ => return Err(Corrupt("directory link flag")),
        };
        let files = reader.u32()?;
        // An entry takes at least a name byte, its kind, and its length.
        let entries = reader.count(1 + 1 + 2, entries_left)?;
        entries_left -= entries;
        let names = reader.bytes()?;
        if holds_either(names, [b'/', 0]) {
            return Err(Corrupt("entry name"));
        }
        let mut ends = Vec::with_capacity(entries);
        let (mut start, mut previous) = (0, None);
        for &[kind, low, high] in reader.take(3 * entries)?.as_chunks().0 {
            let kind = match kind {
                0 => Kind::Directory,
                1 => Kind::File,
                2 => Kind::Other,
                3 => Kind::Link,
                _ => return Err(Corrupt("entry kind")),
            };
            // As the walk lists them: no `.` names, which it skips, and
            // in strictly ascending order.
            let end = start + usize::from(u16::from_le_bytes([low, high]));
            let name = names.get(start..end).ok_or(Corrupt("entry name"))?;
            if name.first().is_none_or(|&first| first == b'.')
                || name.len() > MAX_NAME
                || previous.is_some_and(|previous: &[u8]| previous >= name)
            {
                return Err(Corrupt("entry name"));
            }
            ends.push((end as u32, kind));
            (start, previous) = (end, Some(name));
        }
        if start != names.len() {
            return Err(Corrupt("entry names"));
        }
        let names = names.to_vec();
        index.directories.push(Directory {
            path,
            size,
            mtime,
            ctime,
            is_link,
            entries: Entries { names, ends },
            first_file,
            files,
        });
        first_file = first_file.checked_add(files).ok_or(Corrupt("count"))?;
    }
    let text = String::from_utf8(reader.bytes()?.to_vec()).map_err(|_| Corrupt("text"))?;
    Ok((index, text))
}

/// Decodes the coverage length table, file table, and face table of an index
/// against `records`, enforcing canonical first-appearance ordering for
/// deduplicated coverages. O(b + f + n) for b coverage bytes, f files, and n faces.
fn decode_tables(tail: &[u8], records: &Arc<Records>, index: &mut Index) -> Result<(), Corrupt> {
    let mut reader = Reader::new(tail);
    let data = records.data_slice();
    let cov_count = reader.count(4, MAX_INDEX_FACES)?;
    let mut cov_spans = Vec::with_capacity(cov_count.min(RESERVE));
    let mut cov_end: u32 = 0;
    for _ in 0..cov_count {
        let len = reader.u32()?;
        if len == 0 || len > COV_LEN_MASK {
            return Err(Corrupt("coverage"));
        }
        let end = cov_end.checked_add(len).ok_or(Corrupt("coverage"))?;
        let place = Span {
            start: cov_end,
            len,
        };
        let block = data.get(place.range()).ok_or(Corrupt("coverage"))?;
        if !Coverage::valid(block) {
            return Err(Corrupt("coverage"));
        }
        cov_spans.push(place);
        cov_end = end;
    }
    let expected_files: u32 = index.directories.iter().map(|d| d.files).sum();
    let count = reader.count(FILE, usize::MAX)?;
    if count != expected_files as usize {
        return Err(Corrupt("count"));
    }
    index.files.reserve(count.min(RESERVE));
    let mut faces = 0;
    let paths_start = cov_end;
    let mut paths_end = paths_start;
    for _ in 0..count {
        let file: &[u8; FILE] = reader.take(FILE)?.try_into().expect("FILE bytes");
        let field = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().expect("4 bytes"));
        let path_at = Span {
            start: paths_end,
            len: field(0),
        };
        let path = data.get(path_at.range()).unwrap_or_default();
        if !is_path(path) {
            return Err(Corrupt("path"));
        }
        paths_end = paths_end.checked_add(path_at.len).ok_or(Corrupt("path"))?;
        let size = u64::from_le_bytes(file[4..12].try_into().expect("8 bytes"));
        let mtime = i64::from_le_bytes(file[12..20].try_into().expect("8 bytes"));
        let ctime = i64::from_le_bytes(file[20..28].try_into().expect("8 bytes"));
        let count = field(28);
        if count > MAX_FACES {
            return Err(Corrupt("count"));
        }
        if count > 0 && size > MAX_FILE {
            return Err(Corrupt("size"));
        }
        // An unreadable file has no faces.
        let unreadable = match file[32] {
            0 => false,
            1 if count == 0 => true,
            _ => return Err(Corrupt("unreadable file")),
        };
        index.files.push(FileEntry {
            records: Arc::clone(records),
            path_at,
            size,
            mtime,
            ctime,
            first_face: faces,
            faces: count,
            unreadable,
        });
        // The index's limit, before the faces are reserved.
        faces = (faces.checked_add(count))
            .filter(|&faces| faces as usize <= MAX_INDEX_FACES)
            .ok_or(Corrupt("count"))?;
    }
    if has_zero_byte(&data[paths_start as usize..paths_end as usize]) {
        return Err(Corrupt("path"));
    }
    let count = faces as usize;
    if count.saturating_mul(FACE) > reader.left() {
        return Err(TRUNCATED);
    }
    index.faces.reserve_exact(count);
    let mut totals = Totals::default();
    let mut parts_end = paths_end;
    let mut next_new_cov: u32 = 0;
    for file in &index.files {
        let mut last = None;
        for _ in 0..file.faces {
            let bytes = reader.take(FACE)?.try_into().expect("FACE bytes");
            let face = read_record(
                bytes,
                records,
                parts_end,
                &cov_spans,
                &mut next_new_cov,
                file,
            )?;
            parts_end = face.parts.data_end();
            // As a file's faces come: in ascending order, within the
            // collection limit, and within the index's limits.
            if last.is_some_and(|last| last >= face.index)
                || face.index >= MAX_FACES
                || !totals.fits(&face)
            {
                return Err(Corrupt("face"));
            }
            last = Some(face.index);
            index.faces.push(face);
        }
    }
    if next_new_cov as usize != cov_spans.len() {
        return Err(Corrupt("coverage"));
    }
    if reader.left() > 0 || parts_end as usize != data.len() {
        return Err(Corrupt("trailing bytes"));
    }
    Ok(())
}

/// The face record of `file` in the [`FACE`] bytes `bytes`, its strings in
/// `records`, its private lists in their data from `start` on, and its
/// coverage ID resolved in canonical first-appearance order against
/// `cov_spans`. O(its parts' bytes + n² × m) for n family names of m bytes.
fn read_record(
    bytes: &[u8; FACE],
    records: &Records,
    start: u32,
    cov_spans: &[Span],
    next_new_cov: &mut u32,
    file: &FileEntry,
) -> Result<FaceRecord, Corrupt> {
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
    let f32_at = |at: usize| f32::from_bits(u32_at(at));
    let name = |at: Str| at.len == u16::MAX && at.start == 0 || valid_name(records, at);
    let mut names = [Str::NONE; 6];
    for (i, at) in names.iter_mut().enumerate() {
        *at = Str {
            start: u32_at(4 + 6 * i),
            len: u16_at(8 + 6 * i),
        };
        if !name(*at) {
            return Err(Corrupt("name"));
        }
    }
    // The place and the bytes of the next part, `len` long; `None` past the
    // data.
    let mut end = start;
    let data = records.data_slice();
    let mut part = |len: u32| {
        let place = Span { start: end, len };
        let bytes = data.get(place.range())?;
        end = place.range().end as u32;
        Some((place, bytes))
    };
    // Those of a list of `entry` bytes each, its count at `at`; `None` for
    // one of more than `max` entries, too.
    let mut list = |at: usize, entry: usize, max: usize| {
        let count = usize::from(u16_at(at));
        part((count * entry) as u32).filter(|_| count <= max)
    };
    let Some((family_names, entries)) = list(40, NAME_ENTRY, MAX_NAMES) else {
        return Err(Corrupt("list"));
    };
    if !entries
        .chunks_exact(NAME_ENTRY)
        .all(|entry| valid_name(records, name_entry(entry)))
    {
        return Err(Corrupt("family name"));
    }
    let family = |i: usize| name_entry(&entries[NAME_ENTRY * i..]);
    let same = |a: Str, b: Str| a.len == b.len && records.str(a) == records.str(b);
    let count = entries.len() / NAME_ENTRY;
    if (1..count).any(|i| (0..i).any(|j| same(family(i), family(j)))) {
        return Err(Corrupt("family name repeated"));
    }
    let flags = bytes[74];
    if flags > 31 {
        return Err(Corrupt("flags"));
    }
    let axes = Axes(bytes[75]);
    if axes.0 & !(Axes::WGHT | Axes::WDTH | Axes::SLNT | Axes::ITAL) != 0 {
        return Err(Corrupt("axes"));
    }
    // The interval at `at`, `None` unless in order within `range` and a
    // range only along the face's `axis`.
    let interval = |at: usize, range: Interval, axis: u8| {
        let (min, max) = (f32_at(at), f32_at(at + 4));
        let fits = range.min <= min && min <= max && max <= range.max;
        (fits && (min == max || axes.has(axis))).then_some(Interval { min, max })
    };
    // A slope interval, present by its flag, else held as zeros: `None`
    // when neither.
    let slope = |at: usize, present: bool, range: Interval, axis: u8| match present {
        true => interval(at, range, axis).map(Some),
        false => (u32_at(at) == 0 && u32_at(at + 4) == 0).then_some(None),
    };
    let weight = interval(42, WEIGHT_RANGE, Axes::WGHT);
    let width = interval(50, WIDTH_RANGE, Axes::WDTH);
    let italic = slope(58, flags & 1 != 0, ITALIC_RANGE, Axes::ITAL);
    let oblique = slope(66, flags & 2 != 0, OBLIQUE_RANGE, Axes::SLNT);
    let (Some(weight), Some(width), Some(italic), Some(oblique)) = (weight, width, italic, oblique)
    else {
        return Err(Corrupt("interval"));
    };
    if italic.is_none() && oblique.is_none() {
        return Err(Corrupt("slope"));
    }
    let color = ColorFormats(bytes[76]);
    if color.0 & !ColorFormats::ALL != 0 {
        return Err(Corrupt("colour formats"));
    }
    let Some((instances, entries)) = list(77, INSTANCE_ENTRY, MAX_INSTANCES) else {
        return Err(Corrupt("list"));
    };
    // An `f32`'s magnitude orders as its bits without the sign do, which
    // for an infinity or NaN pass every finite one's.
    let fixed_max = FIXED_MAX.to_bits();
    for entry in entries.chunks_exact(INSTANCE_ENTRY) {
        let magnitude = |at: usize| {
            u32::from_le_bytes(entry[at..at + 4].try_into().expect("4 bytes")) & 0x7fff_ffff
        };
        let largest = magnitude(6)
            .max(magnitude(10))
            .max(magnitude(14).max(magnitude(18)));
        if largest > fixed_max || !name(name_entry(entry)) {
            return Err(Corrupt("instance"));
        }
    }
    let Some((scripts, tags)) = list(79, TAG_ENTRY, MAX_SCRIPTS) else {
        return Err(Corrupt("list"));
    };
    // Tags compare as their bytes do, which big-endian words keep.
    let mut tag_words = tags
        .chunks_exact(TAG_ENTRY)
        .map(|tag| u32::from_be_bytes(tag.try_into().expect("TAG_ENTRY bytes")));
    let mut previous = tag_words.next();
    for tag in tag_words {
        if previous >= Some(tag) {
            return Err(Corrupt("scripts"));
        }
        previous = Some(tag);
    }
    let cov_id = u32_at(81);
    let coverage = if cov_id == u32::MAX {
        Span { start: 0, len: 0 }
    } else if cov_id <= *next_new_cov {
        let Some(&span) = cov_spans.get(cov_id as usize) else {
            return Err(Corrupt("coverage"));
        };
        if cov_id == *next_new_cov {
            *next_new_cov += 1;
        }
        span
    } else {
        return Err(Corrupt("coverage"));
    };
    Ok(FaceRecord {
        index: u32_at(0),
        size: file.size,
        mtime: file.mtime,
        weight,
        width,
        italic,
        oblique,
        bold: flags & 16 != 0,
        axes,
        color,
        morx_only: flags & 4 != 0,
        outlines: flags & 8 != 0,
        records: Arc::clone(&file.records),
        parts: Parts::from_spans(
            file.path_at,
            names,
            family_names.len,
            instances.len,
            scripts.len,
            coverage,
            start,
        ),
    })
}

/// Whether any byte of `bytes` is zero: whether their least is. It reads
/// every byte, whether or not an earlier one is zero. O(n) for n bytes.
fn has_zero_byte(bytes: &[u8]) -> bool {
    bytes.iter().fold(u8::MAX, |least, &byte| least.min(byte)) == 0
}

/// Whether any byte of `bytes` is one of `targets`: whether the least of
/// the bytes xored with either target is zero, over every byte as in
/// [`has_zero_byte`]. O(n) for n bytes.
fn holds_either(bytes: &[u8], targets: [u8; 2]) -> bool {
    let [a, b] = targets;
    let least = |least: u8, &byte: &u8| least.min(byte ^ a).min(byte ^ b);
    bytes.iter().fold(u8::MAX, least) == 0
}

/// Whether `at` is a string of `records` of at most [`MAX_NAME_BYTES`],
/// as [`Records::str`] reads one: within the text, which is UTF-8, and
/// starting and ending at characters' first bytes or its end. O(1).
#[inline]
fn valid_name(records: &Records, at: Str) -> bool {
    let text = records.text.as_bytes();
    // A sum that cannot overflow, where `usize` has 32 bits too.
    let end = u64::from(at.start) + u64::from(at.len);
    // No byte from 0x80 to 0xBF starts a character.
    let boundary = |at: usize| text.get(at).is_none_or(|&byte| byte as i8 >= -0x40);
    usize::from(at.len) <= MAX_NAME_BYTES
        && end <= text.len() as u64
        && boundary(at.start as usize)
        && boundary(end as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::store::{self, FACES, Store};

    #[test]
    fn encode_stream_matches_encode_into_and_decode_owned_has_zero_bloat() {
        let dir = std::env::temp_dir().join(format!("faetype-cache-stream-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let options = crate::discovery::Options {
            cache: Some(dir.clone()),
            config: None,
            ..Default::default()
        };
        let store = Store::new(&options).unwrap();
        let mut records = Records::default();
        let path_at = records.push_bytes(b"/tmp/a.ttf");
        let name = records.push_str("Alpha");
        let sub = records.push_str("Regular");
        let mut fam_buf = Vec::new();
        fam_buf.extend_from_slice(&name.start.to_le_bytes());
        fam_buf.extend_from_slice(&name.len.to_le_bytes());
        let fam = records.push_bytes(&fam_buf);
        let inst = records.push_bytes(&[]);
        let scr = records.push_bytes(b"latn");
        let cov = records.push_bytes(&[]);
        let shared = Arc::new(records);
        let index = Index {
            directories: vec![Directory {
                path: "/tmp".into(),
                size: 4096,
                mtime: 100,
                ctime: 200,
                is_link: false,
                entries: Entries {
                    names: b"a.ttf".to_vec(),
                    ends: vec![(5, Kind::File)],
                },
                first_file: 0,
                files: 1,
            }],
            files: vec![FileEntry {
                records: Arc::clone(&shared),
                path_at,
                size: 1234,
                mtime: 100,
                ctime: 200,
                first_face: 0,
                faces: 1,
                unreadable: false,
            }],
            faces: vec![FaceRecord {
                index: 0,
                size: 1234,
                mtime: 100,
                weight: Interval::point(400.0),
                width: Interval::point(100.0),
                italic: Some(Interval::point(0.0)),
                oblique: Some(Interval::point(0.0)),
                bold: false,
                axes: Axes::default(),
                color: ColorFormats::default(),
                morx_only: false,
                outlines: true,
                records: shared,
                parts: Parts::from_spans(
                    path_at,
                    [name, sub, Str::NONE, Str::NONE, Str::NONE, Str::NONE],
                    fam.len,
                    inst.len,
                    scr.len,
                    cov,
                    fam.start,
                ),
            }],
        };

        let into_bytes = encode(&index).unwrap();
        let sum_into = store
            .write_with(FACES, b"", |out| encode_into(&index, out))
            .unwrap();
        let sum_stream = store
            .write_stream(FACES, b"s", |out| encode_stream(&index, out))
            .unwrap();
        let stored_into = store.read(FACES, b"").unwrap().unwrap();
        let stored_stream = store.read(FACES, b"s").unwrap().unwrap();
        assert_eq!(stored_into.body(), into_bytes.as_slice());
        assert_eq!(stored_stream.body(), into_bytes.as_slice());
        assert_ne!(sum_into, 0);
        assert_ne!(sum_stream, 0);

        let (decoded, _) = decode_stored(stored_stream).unwrap();
        assert_eq!(decoded, index);
        // Below COMPACT_SLACK, `decode_owned` keeps the backing buffer zero-copy.
        assert!(decoded.files[0].records.data.capacity() >= decoded.files[0].records.data.len());
        // Above COMPACT_SLACK, `decode_owned` compacts the buffer down to `data`.
        let mut padded = Vec::with_capacity(COMPACT_SLACK + into_bytes.len() + 4096);
        padded.extend_from_slice(&into_bytes);
        let compacted = decode_owned(padded, 0).unwrap();
        assert_eq!(compacted, index);
        assert!(compacted.files[0].records.data.capacity() < COMPACT_SLACK);

        // Corrupt `is_link` flag is rejected.
        let mut bad = into_bytes;
        let is_link_off = 4 + 4 + 4 + 8 + 8 + 8;
        bad[is_link_off] = 2;
        assert_eq!(decode(&bad).err(), Some(Corrupt("directory link flag")));
        assert!(store::check(&[0u8; 4]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn coverage_pool_dedups_and_validates_canonical_ids() {
        // Build a minimal 18 B/word coverage block for 'A' (page 0, word 0).
        let make_cov = |bit: u64| {
            let mut b = Vec::with_capacity(3 + 18 + 32);
            b.push(1);
            b.extend_from_slice(&1u16.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes()); // present: page 0
            b.extend_from_slice(&0u64.to_le_bytes()); // full: none
            b.extend_from_slice(&0u16.to_le_bytes()); // rank: 0
            b.extend_from_slice(&bit.to_le_bytes());
            b.extend_from_slice(&[0u8; 24]);
            b
        };
        let cov_a = make_cov(1u64 << 1);
        let cov_b = make_cov(1u64 << 2);

        let mut records = Records::default();
        let path_at = records.push_bytes(b"/tmp/f.ttc");
        let fam_name = records.push_str("Shared");
        let sub = records.push_str("Regular");
        let mut fam_buf = Vec::new();
        fam_buf.extend_from_slice(&fam_name.start.to_le_bytes());
        fam_buf.extend_from_slice(&fam_name.len.to_le_bytes());
        let fam0 = records.push_bytes(&fam_buf);
        let scr0 = records.push_bytes(&[]);
        let c0 = records.push_bytes(&cov_a);
        let fam1 = records.push_bytes(&fam_buf);
        let scr1 = records.push_bytes(&[]);
        let c1 = records.push_bytes(&cov_a); // duplicate of cov_a
        let fam2 = records.push_bytes(&fam_buf);
        let scr2 = records.push_bytes(&[]);
        let c2 = records.push_bytes(&cov_b);
        let fam3 = records.push_bytes(&fam_buf);
        let scr3 = records.push_bytes(&[]);
        let c3 = Span { start: 0, len: 0 }; // empty coverage -> u32::MAX
        let shared = Arc::new(records);
        let mk_face = |index: u32, fam: Span, scr: Span, cov: Span| FaceRecord {
            index,
            size: 1234,
            mtime: 100,
            weight: Interval::point(400.0),
            width: Interval::point(100.0),
            italic: Some(Interval::point(0.0)),
            oblique: Some(Interval::point(0.0)),
            bold: false,
            axes: Axes::default(),
            color: ColorFormats::default(),
            morx_only: false,
            outlines: true,
            records: Arc::clone(&shared),
            parts: Parts::from_spans(
                path_at,
                [fam_name, sub, Str::NONE, Str::NONE, Str::NONE, Str::NONE],
                fam.len,
                0,
                scr.len,
                cov,
                fam.start,
            ),
        };
        let index = Index {
            directories: vec![Directory {
                path: "/tmp".into(),
                size: 4096,
                mtime: 100,
                ctime: 200,
                is_link: false,
                entries: Entries {
                    names: b"f.ttc".to_vec(),
                    ends: vec![(5, Kind::File)],
                },
                first_file: 0,
                files: 1,
            }],
            files: vec![FileEntry {
                records: Arc::clone(&shared),
                path_at,
                size: 1234,
                mtime: 100,
                ctime: 200,
                first_face: 0,
                faces: 4,
                unreadable: false,
            }],
            faces: vec![
                mk_face(0, fam0, scr0, c0),
                mk_face(1, fam1, scr1, c1),
                mk_face(2, fam2, scr2, c2),
                mk_face(3, fam3, scr3, c3),
            ],
        };

        let encoded = encode(&index).unwrap();
        let decoded = decode(&encoded).unwrap();
        assert_eq!(decoded, index);
        // Faces 0 and 1 share the exact same coverage span in decoded data.
        assert_eq!(
            decoded.faces[0].parts.coverage_span(),
            decoded.faces[1].parts.coverage_span()
        );
        // Face 3 has empty coverage (encoded as u32::MAX).
        assert_eq!(decoded.faces[3].coverage().block(), &[]);
        assert_eq!(decoded.faces[3].parts.coverage_span().len, 0);
        // Canonical re-encode is byte-identical.
        assert_eq!(encode(&decoded).unwrap(), encoded);

        // Locate cov_count right before files + faces tables and face cov_id offsets.
        let tail_start = encoded.len() - (4 + 8 + 4 + FILE + 4 * FACE);
        let face_cov_at = |i: usize| encoded.len() - (4 - i) * FACE + 81;
        assert_eq!(
            u32::from_le_bytes(encoded[tail_start..tail_start + 4].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(
                encoded[face_cov_at(0)..face_cov_at(0) + 4]
                    .try_into()
                    .unwrap()
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes(
                encoded[face_cov_at(1)..face_cov_at(1) + 4]
                    .try_into()
                    .unwrap()
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes(
                encoded[face_cov_at(2)..face_cov_at(2) + 4]
                    .try_into()
                    .unwrap()
            ),
            1
        );
        assert_eq!(
            u32::from_le_bytes(
                encoded[face_cov_at(3)..face_cov_at(3) + 4]
                    .try_into()
                    .unwrap()
            ),
            u32::MAX
        );

        // Out-of-order coverage ID (face 0 uses 1 before 0) rejected.
        let mut bad = encoded.clone();
        bad[face_cov_at(0)..face_cov_at(0) + 4].copy_from_slice(&1u32.to_le_bytes());
        bad[face_cov_at(2)..face_cov_at(2) + 4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(decode(&bad).err(), Some(Corrupt("coverage")));

        // Unused coverage ID (face 2 also uses 0 so 1 is never referenced) rejected.
        let mut bad = encoded.clone();
        bad[face_cov_at(2)..face_cov_at(2) + 4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(decode(&bad).err(), Some(Corrupt("coverage")));

        // Out-of-bounds coverage ID rejected.
        let mut bad = encoded.clone();
        bad[face_cov_at(2)..face_cov_at(2) + 4].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(decode(&bad).err(), Some(Corrupt("coverage")));

        // Zero-length coverage entry rejected.
        let mut bad = encoded.clone();
        bad[tail_start + 4..tail_start + 8].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(decode(&bad).err(), Some(Corrupt("coverage")));

        // Coverage length past data bounds rejected.
        let mut bad = encoded;
        bad[tail_start + 4..tail_start + 8].copy_from_slice(&(COV_LEN_MASK).to_le_bytes());
        assert_eq!(decode(&bad).err(), Some(Corrupt("coverage")));
    }
}

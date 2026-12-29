//! The cached index (`docs/design.md`, Discovery, Cache): the file of
//! [`FACES`](super::store::FACES) in the cache directory.
//!
//! It holds the walked directories with how many files each has and their
//! entries' names in one run of bytes; the face records' [`Records`], their
//! strings in one run of text and, in one run of data, the files' paths and
//! then each face's lists and coverage in turn; the walked files, each with its
//! path's length, its size, its times, its face count, and whether its read was
//! refused; and each file's face records in turn, a fixed number of bytes each
//! ([`FACE`]). The data's parts are told by their lengths alone, so that no
//! two faces can share one. It is untrusted input: every count is checked
//! against the bytes left and against the limit the scan keeps to (faces per
//! file, names, instances, scripts, pages, and the index's totals) before
//! anything is allocated, every place in the records is checked to lie within
//! them, every value is validated as the scan that wrote it would have made it,
//! and a file that fails any check is discarded and the index rebuilt. So the
//! decoded index takes memory linear in the file's size.
//!
//! The records read their parts from its text and data in place.

use std::io;
use std::os::unix::ffi::OsStrExt;
use std::sync::Arc;

use super::record::{
    Axes, ColorFormats, Coverage, FIXED_MAX, FaceRecord, INSTANCE_ENTRY, ITALIC_RANGE, Interval,
    MAX_FACES, MAX_FILE, MAX_INSTANCES, MAX_NAME_BYTES, MAX_NAMES, MAX_SCRIPTS, NAME_ENTRY,
    OBLIQUE_RANGE, Parts, Records, Span, Str, TAG_ENTRY, WEIGHT_RANGE, WIDTH_RANGE, name_entry,
};
use super::scan::{Directory, Entries, FileEntry, Index, Kind, MAX_INDEX_FACES, Totals};
use super::store::{Corrupt, Reader, Stored, TRUNCATED, Writer, is_path};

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
/// counts of named instances and of script tags; and its coverage block's
/// length.
pub(crate) const FACE: usize = 4 + 6 * 6 + 2 + 4 * 8 + 3 + 2 + 2 + 4;

/// The bytes of a walked file: its path's length, its size, its
/// modification and status-change times, its face count, and 1 when its
/// read was refused, else 0.
const FILE: usize = 4 + 8 + 8 + 8 + 4 + 1;

/// The body of the file of `index`: what its records hold, wherever it
/// lies, copied into one text and one data, so equal indexes encode
/// equally; an error for one past what [`decode`] accepts. O(n).
#[cfg(test)]
pub(crate) fn encode(index: &Index) -> io::Result<Vec<u8>> {
    let mut payload = Writer::default();
    encode_into(index, &mut payload)?;
    Ok(payload.0)
}

/// Appends the encoded body of `index` directly into `payload`. O(n).
pub(crate) fn encode_into(index: &Index, payload: &mut Writer) -> io::Result<()> {
    let entries: usize = index.directories.iter().map(|d| d.entries.ends.len()).sum();
    if entries > MAX_ENTRIES {
        return Err(io::Error::from(io::ErrorKind::FileTooLarge));
    }
    payload.u32(index.directories.len() as u32);
    for dir in &index.directories {
        payload.bytes(dir.path.as_os_str().as_bytes());
        payload.i64(dir.mtime);
        payload.i64(dir.ctime);
        payload.u32(dir.files);
        payload.u32(dir.entries.ends.len() as u32);
        payload.bytes(&dir.entries.names);
        for (name, kind) in dir.entries.iter() {
            payload.u8(match kind {
                Kind::Directory => 0,
                Kind::File => 1,
                Kind::Other => 2,
                Kind::Link => 3,
            });
            payload.u16(name.len() as u16);
        }
    }
    let mut records = Records::default();
    let mut tables = Writer(Vec::with_capacity(
        4 + index.files.len() * FILE + index.faces.len() * FACE,
    ));
    tables.u32(index.files.len() as u32);
    for file in &index.files {
        let path = records.push_bytes(file.path().as_os_str().as_bytes());
        tables.u32(path.len);
        tables.u64(file.size);
        tables.i64(file.mtime);
        tables.i64(file.ctime);
        tables.u32(file.faces);
        tables.u8(u8::from(file.unreadable));
    }
    let mut scratch = Vec::new();
    for face in &index.faces {
        record(&mut tables, &mut records, face, &mut scratch);
    }
    payload.bytes(records.text.as_bytes());
    payload.bytes(records.data_slice());
    payload.0.extend_from_slice(&tables.0);
    Ok(())
}

/// Writes `face`'s [`FACE`] bytes to `out`, its parts copied to `records`;
/// a family name equal to one of its names takes that name's string. Its
/// path is its file's. O(its parts' bytes).
fn record(out: &mut Writer, records: &mut Records, face: &FaceRecord, entries: &mut Vec<u8>) {
    let str = |out: &mut Writer, at: Str| {
        out.u32(at.start);
        out.u16(at.len);
    };
    let count = |out: &mut Writer, list: Span, entry: usize| {
        out.u16((list.len as usize / entry) as u16);
    };
    out.u32(face.index);
    let names = [
        face.family(),
        face.subfamily(),
        face.typographic_family(),
        face.typographic_subfamily(),
        face.wws_family(),
        face.wws_subfamily(),
    ];
    let names = names.map(|name| name.map_or(Str::NONE, |name| records.push_str(name)));
    for at in names {
        str(out, at);
    }
    entries.clear();
    for name in face.family_names() {
        let same = names.iter().find(|&&at| records.str(at) == Some(name));
        let at = match same {
            Some(&at) => at,
            None => records.push_str(name),
        };
        entries.extend_from_slice(&at.start.to_le_bytes());
        entries.extend_from_slice(&at.len.to_le_bytes());
    }
    let family_names = records.push_bytes(entries);
    count(out, family_names, NAME_ENTRY);
    for interval in [
        Some(face.weight),
        Some(face.width),
        face.italic,
        face.oblique,
    ] {
        let interval = interval.unwrap_or(Interval { min: 0.0, max: 0.0 });
        out.f32(interval.min);
        out.f32(interval.max);
    }
    out.u8(u8::from(face.italic.is_some())
        | u8::from(face.oblique.is_some()) << 1
        | u8::from(face.morx_only) << 2
        | u8::from(face.outlines) << 3
        | u8::from(face.bold) << 4);
    out.u8(face.axes.0);
    out.u8(face.color.0);
    entries.clear();
    for instance in face.named_instances() {
        let name = instance
            .name
            .map_or(Str::NONE, |name| records.push_str(name));
        entries.extend_from_slice(&name.start.to_le_bytes());
        entries.extend_from_slice(&name.len.to_le_bytes());
        for value in [
            instance.weight,
            instance.width,
            instance.italic,
            instance.oblique,
        ] {
            entries.extend_from_slice(&value.to_le_bytes());
        }
    }
    let instances = records.push_bytes(entries);
    count(out, instances, INSTANCE_ENTRY);
    let scripts = records.push_bytes(face.records.bytes(face.parts.scripts));
    count(out, scripts, TAG_ENTRY);
    let coverage = records.push_bytes(face.coverage().block());
    out.u32(coverage.len);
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

/// Decodes `raw[body_start..]` reusing `raw` zero-copy for `Records::data`.
/// O(n) for n bytes.
fn decode_owned(raw: Vec<u8>, body_start: usize) -> Result<Index, Corrupt> {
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
    let tail = raw[rest_start..].to_vec();
    let records = Arc::new(Records::from_backed(text, raw, data_start, data_len));
    decode_tables(&tail, records, &mut index)?;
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
    decode_tables(tail, records, &mut index)?;
    Ok(index)
}

/// Decodes the directory table and shared text block of an index. O(b) for b
/// bytes read.
fn decode_header(reader: &mut Reader<'_>) -> Result<(Index, String), Corrupt> {
    let mut index = Index::default();
    // A directory takes at least its path's length, two times, two counts, and
    // its names' length.
    let count = reader.count(4 + 8 + 8 + 4 + 4 + 4, usize::MAX)?;
    index.directories.reserve(count.min(RESERVE));
    let mut entries_left = MAX_ENTRIES;
    let mut first_file = 0_u32;
    for _ in 0..count {
        let path = reader.path()?.to_owned();
        let mtime = reader.i64()?;
        let ctime = reader.i64()?;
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
            mtime,
            ctime,
            entries: Entries { names, ends },
            first_file,
            files,
        });
        first_file = first_file.checked_add(files).ok_or(Corrupt("count"))?;
    }
    let text = String::from_utf8(reader.bytes()?.to_vec()).map_err(|_| Corrupt("text"))?;
    Ok((index, text))
}

/// Decodes the file and face tables of an index against `records`. O(f + n)
/// for f files and n faces.
fn decode_tables(tail: &[u8], records: Arc<Records>, index: &mut Index) -> Result<(), Corrupt> {
    let mut reader = Reader::new(tail);
    let expected_files: u32 = index.directories.iter().map(|d| d.files).sum();
    let count = reader.count(FILE, usize::MAX)?;
    if count != expected_files as usize {
        return Err(Corrupt("count"));
    }
    index.files.reserve(count.min(RESERVE));
    let data = records.data_slice();
    let mut faces = 0;
    let mut paths_end = 0;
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
        paths_end += path_at.len;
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
            records: Arc::clone(&records),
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
    if has_zero_byte(&data[..paths_end as usize]) {
        return Err(Corrupt("path"));
    }
    let count = faces as usize;
    if count.saturating_mul(FACE) > reader.left() {
        return Err(TRUNCATED);
    }
    index.faces.reserve_exact(count);
    let mut totals = Totals::default();
    let mut parts_end = paths_end;
    for file in &index.files {
        let mut last = None;
        for _ in 0..file.faces {
            let bytes = reader.take(FACE)?.try_into().expect("FACE bytes");
            let face = read_record(bytes, &records, parts_end, file)?;
            parts_end = face.parts.coverage.range().end as u32;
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
    if reader.left() > 0 || parts_end as usize != data.len() {
        return Err(Corrupt("trailing bytes"));
    }
    Ok(())
}

/// The face record of `file` in the [`FACE`] bytes `bytes`, its strings in
/// `records`, and its lists and then its coverage in their data from
/// `start` on, as the scan makes one: each name a string of at most
/// [`MAX_NAME_BYTES`], at most [`MAX_NAMES`] family names, none repeated,
/// [`MAX_INSTANCES`] named instances with values within ±[`FIXED_MAX`],
/// and [`MAX_SCRIPTS`] script tags in ascending order; intervals in order
/// within their values' ranges, a range only along an axis the face has,
/// and an italic or oblique interval or both; and a valid [`Coverage`]
/// block. O(its parts' bytes + n² × m) for n family names of m bytes.
fn read_record(
    bytes: &[u8; FACE],
    records: &Records,
    start: u32,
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
    let coverage = match part(u32_at(81)) {
        Some((place, block)) if Coverage::valid(block) => place,
        _ => return Err(Corrupt("coverage")),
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
        parts: Parts {
            path: file.path_at,
            names,
            family_names,
            instances,
            scripts,
            coverage,
        },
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

//! The face index cache (`docs/design.md`, Discovery, Index cache):
//! `faces-v<FORMAT>.bin` in the cache directory.
//!
//! The file is little-endian: the magic `FTfi`, the format, the payload's
//! length and [`checksum`], then the payload: the walked directories with
//! how many files each has and their entries' names in one run of bytes;
//! the face records' [`Records`], their strings in one run of text and, in
//! one run of data, the files' paths and then each face's lists and
//! coverage in turn; the walked files, each with its path's length, its
//! size, its times, its face count, and whether its read was refused; and
//! each file's face records in turn, a fixed number of bytes each
//! ([`FACE`]). The data's parts are told by their lengths alone, so that no
//! two faces can share one. Any process of the user can write it, so it is
//! untrusted input: every count is checked against the bytes left and
//! against the limit the scan keeps to (faces per file, names, instances,
//! scripts, pages, and the index's totals) before anything is allocated,
//! every place in the records is checked to lie within them, every value is
//! validated as the scan that wrote it would have made it, and a file that
//! fails any check is discarded and the index rebuilt. So the decoded index
//! takes memory linear in the file's size.
//!
//! The file is read whole into memory, not mapped: the records read their
//! parts from its text and data in place, and a mapping of a file other
//! processes write could fault if one truncated it. It is written to a new
//! temporary file in the same directory, unique to the process, the
//! write, and the time, and renamed over the old one, so a reader or a
//! second writer sees one whole file or the other; then the files of
//! earlier formats in the directory are removed. A writer that ends before
//! the rename leaves its temporary file, which a later write removes
//! ([`remove_abandoned`]).

use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::record::{
    Axes, ColorFormats, Coverage, FIXED_MAX, FaceRecord, INSTANCE_ENTRY, ITALIC_RANGE, Interval,
    MAX_FACES, MAX_INSTANCES, MAX_NAME_BYTES, MAX_NAMES, MAX_SCRIPTS, NAME_ENTRY, OBLIQUE_RANGE,
    Parts, Records, Span, Str, TAG_ENTRY, WEIGHT_RANGE, WIDTH_RANGE, name_entry,
};
use super::scan::{Directory, Entries, FileEntry, Index, Kind, MAX_INDEX_FACES, Totals};

/// The most directory entries a cache file holds.
pub const MAX_ENTRIES: usize = 1 << 18;

/// Linux's `PATH_MAX`, with its NUL, and `NAME_MAX`.
const MAX_PATH: usize = 4096;
const MAX_NAME: usize = 255;

/// The cache format, in the file name and the header; a change to what
/// the file holds increments it.
pub const FORMAT: u32 = 13;

const MAGIC: &[u8; 4] = b"FTfi";

/// The header: magic, format, payload length, payload checksum.
const HEADER: usize = 4 + 4 + 8 + 8;

/// The most directories or files reserved ahead of reading them.
const RESERVE: usize = 1024;

/// The largest cache file read: 256 MiB.
const MAX_SIZE: u64 = 256 << 20;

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

/// The cache file's name.
pub fn file_name() -> String {
    format_file_name(FORMAT)
}

/// The name of the cache file of format `format`. O(1).
fn format_file_name(format: u32) -> String {
    format!("faces-v{format}.bin")
}

/// Why a cache file was discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Corrupt(pub &'static str);

/// The index in the cache file of `dir`: `Ok(None)` when there is none,
/// `Err` when it is unreadable or fails a check. O(n) for n bytes.
pub(crate) fn load(dir: &Path) -> Result<Option<Index>, Corrupt> {
    let path = dir.join(file_name());
    let meta = match fs::metadata(&path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(Corrupt("unreadable")),
    };
    if !meta.is_file() {
        return Err(Corrupt("not a file"));
    }
    // A file that grows after the check is read only past the limit; one
    // of the size the check saw is read without growing the buffer.
    let mut data = Vec::with_capacity(meta.len().min(MAX_SIZE) as usize + 1);
    fs::File::open(&path)
        .and_then(|file| file.take(MAX_SIZE + 1).read_to_end(&mut data))
        .map_err(|_| Corrupt("unreadable"))?;
    if data.len() as u64 > MAX_SIZE {
        return Err(Corrupt("too large"));
    }
    decode(&data).map(Some)
}

/// The age past which a temporary file is one whose writer ended: a write
/// takes seconds, and a writer that was suspended for longer finds its file
/// gone when it renames it, and fails as on any other error.
const ABANDONED: Duration = Duration::from_secs(3600);

/// Writes `index` to the cache file of `dir`, creating the directory and
/// first removing abandoned temporary files there ([`remove_abandoned`]),
/// and then removes the cache files of earlier formats
/// ([`remove_earlier_formats`]); an index past what [`load`] accepts is
/// not written. O(n + e + FORMAT) for n bytes written and e entries of
/// `dir`.
pub(crate) fn store(dir: &Path, index: &Index) -> io::Result<()> {
    let entries: usize = index.directories.iter().map(|d| d.entries.ends.len()).sum();
    let data = encode(index);
    if entries > MAX_ENTRIES || data.len() as u64 > MAX_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the index is past the cache file's limits",
        ));
    }
    fs::create_dir_all(dir)?;
    remove_abandoned(dir);
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    let mut file = None;
    // A name another process took, such as one of the same number in
    // another PID namespace, is passed over for the next.
    for _ in 0..16 {
        let temporary = dir.join(format!(
            ".{}.{}.{}.{nanos}.tmp",
            file_name(),
            std::process::id(),
            WRITES.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(opened) => {
                file = Some((opened, temporary));
                break;
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    let Some((mut file, temporary)) = file else {
        return Err(io::Error::from(io::ErrorKind::AlreadyExists));
    };
    let written = file.write_all(&data).and_then(|()| file.sync_all());
    let renamed = written.and_then(|()| fs::rename(&temporary, dir.join(file_name())));
    if renamed.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    renamed?;
    remove_earlier_formats(dir);
    Ok(())
}

/// Removes from `dir` the temporary files of a cache of any format, as
/// [`store`] names them, whose modification time is more than
/// [`ABANDONED`] from now, and nothing else. A file it fails to remove
/// stays, for the next write to try again. O(e) for e entries of `dir`.
fn remove_abandoned(dir: &Path) {
    let now = SystemTime::now();
    let abandoned = |entry: &fs::DirEntry| {
        let modified = entry.metadata().and_then(|meta| meta.modified());
        modified.is_ok_and(|modified| {
            let age = now.duration_since(modified);
            age.unwrap_or_else(|later| later.duration()) > ABANDONED
        })
    };
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if is_temporary(entry.file_name().as_bytes()) && abandoned(&entry) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Whether `name` is one [`store`] gives a temporary file, of any format:
/// `.faces-v<format>.bin.<process>.<write>.<time>.tmp`. O(name length).
fn is_temporary(name: &[u8]) -> bool {
    let is_number = |part: &&[u8]| !part.is_empty() && part.iter().all(u8::is_ascii_digit);
    let name = name.strip_prefix(b".faces-v");
    let Some(name) = name.and_then(|name| name.strip_suffix(b".tmp")) else {
        return false;
    };
    let parts: Vec<&[u8]> = name.split(|&byte| byte == b'.').collect();
    matches!(parts[..], [format, b"bin", process, write, time]
        if [format, process, write, time].iter().all(is_number))
}

/// Removes from `dir` the cache files of the formats before [`FORMAT`],
/// from the first, 1, each named as [`file_name`] names this one, and
/// nothing else: not the files of later formats, which a newer version of
/// the application sharing the directory writes and would write again at
/// every start. A file it fails to remove stays, for the next write to try
/// again. O(FORMAT) removals.
fn remove_earlier_formats(dir: &Path) {
    for format in 1..FORMAT {
        let _ = fs::remove_file(dir.join(format_file_name(format)));
    }
}

/// The cache file's bytes of `index`: what its records hold, wherever it
/// lies, copied into one text and one data, so equal indexes encode
/// equally. O(n).
pub(crate) fn encode(index: &Index) -> Vec<u8> {
    let mut payload = Writer::default();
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
    let mut tables = Writer::default();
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
    for face in &index.faces {
        record(&mut tables, &mut records, face);
    }
    payload.bytes(records.text.as_bytes());
    payload.bytes(&records.data);
    payload.0.extend_from_slice(&tables.0);
    let payload = payload.0;
    let mut out = Vec::with_capacity(HEADER + payload.len());
    out.extend(MAGIC);
    out.extend(FORMAT.to_le_bytes());
    out.extend((payload.len() as u64).to_le_bytes());
    out.extend(checksum(&payload).to_le_bytes());
    out.extend(payload);
    out
}

/// The payload's checksum: each 8-byte little-endian word, the last padded
/// with zeros, is xored into the state, and the 128-bit product of that
/// and an odd constant becomes the state, its high half xored onto its low
/// half. The product's carries make how a changed word moves the state
/// depend on the data, so no change of several words cancels out for
/// every payload. It detects corruption, not a crafted file; the decoder
/// checks every value either way. At four words a loop step it retires
/// about four instructions per 8 bytes, at x86-64-v2 and at x86-64-v3.
/// O(n) for n bytes.
pub(crate) fn checksum(payload: &[u8]) -> u64 {
    let step = |state: u64, word: u64| {
        let product = u128::from(state ^ word) * 0x9e37_79b9_7f4a_7c15;
        product as u64 ^ (product >> 64) as u64
    };
    let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
    let mut state = 0x243f_6a88_85a3_08d3;
    let mut blocks = payload.chunks_exact(32);
    for block in &mut blocks {
        state = step(state, word(&block[..8]));
        state = step(state, word(&block[8..16]));
        state = step(state, word(&block[16..24]));
        state = step(state, word(&block[24..]));
    }
    let mut words = blocks.remainder().chunks_exact(8);
    for chunk in &mut words {
        state = step(state, word(chunk));
    }
    let rest = words.remainder();
    if !rest.is_empty() {
        let mut last = [0; 8];
        last[..rest.len()].copy_from_slice(rest);
        state = step(state, u64::from_le_bytes(last));
    }
    state
}

/// Writes `face`'s [`FACE`] bytes to `out`, its parts copied to `records`;
/// a family name equal to one of its names takes that name's string. Its
/// path is its file's. O(its parts' bytes).
fn record(out: &mut Writer, records: &mut Records, face: &FaceRecord) {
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
    let mut entries = Vec::with_capacity(NAME_ENTRY * face.family_names().len());
    for name in face.family_names() {
        let same = names.iter().find(|&&at| records.str(at) == Some(name));
        let at = match same {
            Some(&at) => at,
            None => records.push_str(name),
        };
        entries.extend_from_slice(&at.start.to_le_bytes());
        entries.extend_from_slice(&at.len.to_le_bytes());
    }
    let family_names = records.push_bytes(&entries);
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
    let instances = records.push_bytes(&entries);
    count(out, instances, INSTANCE_ENTRY);
    let scripts = records.push_bytes(face.records.bytes(face.parts.scripts));
    count(out, scripts, TAG_ENTRY);
    let coverage = records.push_bytes(face.coverage().block());
    out.u32(coverage.len);
}

/// The index of a cache file's bytes, every field checked. O(n) for n
/// bytes: no two faces share a part, and each pair of a face's family names,
/// at most [`MAX_NAMES`] of [`MAX_NAME_BYTES`], is compared.
pub(crate) fn decode(data: &[u8]) -> Result<Index, Corrupt> {
    let mut header = Reader { data, at: 0 };
    if header.take(4)? != MAGIC {
        return Err(Corrupt("not a cache file"));
    }
    if header.u32()? != FORMAT {
        return Err(Corrupt("another format"));
    }
    let length = header.u64()?;
    let sum = header.u64()?;
    let payload = &data[HEADER..];
    if payload.len() as u64 != length {
        return Err(Corrupt("length"));
    }
    if checksum(payload) != sum {
        return Err(Corrupt("checksum"));
    }
    let mut reader = Reader {
        data: payload,
        at: 0,
    };
    let mut index = Index::default();
    // A directory takes at least its path's length, two times, two counts, and
    // its names' length.
    let count = reader.count(4 + 8 + 8 + 4 + 4 + 4, usize::MAX)?;
    index.directories.reserve(count.min(RESERVE));
    let mut entries_left = MAX_ENTRIES;
    let mut first_file = 0_u32;
    for _ in 0..count {
        let path = reader.path()?;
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
    let data = reader.bytes()?.to_vec();
    let records = Arc::new(Records { text, data });
    // A file takes its path's length, size, times, face count, and whether
    // its read was refused; the paths lie one after another from the start
    // of the data.
    let count = reader.count(FILE, usize::MAX)?;
    if count != first_file as usize {
        return Err(Corrupt("count"));
    }
    index.files.reserve(count.min(RESERVE));
    let mut faces = 0;
    let mut paths_end = 0;
    for _ in 0..count {
        let file: &[u8; FILE] = reader.take(FILE)?.try_into().expect("FILE bytes");
        let field = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().expect("4 bytes"));
        let path_at = Span {
            start: paths_end,
            len: field(0),
        };
        let path = records.data.get(path_at.range()).unwrap_or_default();
        if path.first() != Some(&b'/') || path.len() >= MAX_PATH {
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
    if has_zero_byte(&records.data[..paths_end as usize]) {
        return Err(Corrupt("path"));
    }
    let count = faces as usize;
    if count.saturating_mul(FACE) > reader.data.len() - reader.at {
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
    if reader.at != payload.len() || parts_end as usize != records.data.len() {
        return Err(Corrupt("trailing bytes"));
    }
    Ok(index)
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
    let mut part = |len: u32| {
        let place = Span { start: end, len };
        let bytes = records.data.get(place.range())?;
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

/// Little-endian bytes, field by field.
#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    fn u16(&mut self, value: u16) {
        self.0.extend(value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.0.extend(value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    fn i64(&mut self, value: i64) {
        self.0.extend(value.to_le_bytes());
    }

    fn f32(&mut self, value: f32) {
        self.0.extend(value.to_bits().to_le_bytes());
    }

    /// A length, then the bytes.
    fn bytes(&mut self, bytes: &[u8]) {
        self.u32(bytes.len() as u32);
        self.0.extend(bytes);
    }
}

/// A cursor over the payload whose reads check the length.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

const TRUNCATED: Corrupt = Corrupt("truncated");

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], Corrupt> {
        let end = self.at.checked_add(count).ok_or(TRUNCATED)?;
        let bytes = self.data.get(self.at..end).ok_or(TRUNCATED)?;
        self.at = end;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Corrupt> {
        Ok(self.take(N)?.try_into().expect("N bytes"))
    }

    fn u32(&mut self) -> Result<u32, Corrupt> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, Corrupt> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn i64(&mut self) -> Result<i64, Corrupt> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    /// A count of items of at least `size` bytes each, at most `max` and
    /// checked against the bytes left, so no count allocates more than the
    /// file holds.
    fn count(&mut self, size: usize, max: usize) -> Result<usize, Corrupt> {
        let count = self.u32()? as usize;
        if count > max {
            return Err(Corrupt("count"));
        }
        if count.saturating_mul(size) > self.data.len() - self.at {
            return Err(TRUNCATED);
        }
        Ok(count)
    }

    fn bytes(&mut self) -> Result<&'a [u8], Corrupt> {
        let length = self.u32()? as usize;
        self.take(length)
    }

    /// An absolute path within Linux's `PATH_MAX`.
    fn path(&mut self) -> Result<PathBuf, Corrupt> {
        let bytes = self.bytes()?;
        if bytes.first() != Some(&b'/') || bytes.len() >= MAX_PATH || bytes.contains(&0) {
            return Err(Corrupt("path"));
        }
        Ok(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both scans find a target at every place in every length to 300
    /// bytes.
    #[test]
    fn scans_find_a_target_anywhere() {
        for length in 0..300 {
            let mut bytes = vec![b'a'; length];
            assert!(!has_zero_byte(&bytes) && !holds_either(&bytes, [b'/', 0]));
            for at in 0..length {
                for target in [0, b'/'] {
                    bytes[at] = target;
                    assert_eq!(has_zero_byte(&bytes), target == 0, "{length} {at}");
                    assert!(holds_either(&bytes, [b'/', 0]), "{length} {at}");
                    assert!(!holds_either(&bytes, *b"bc"), "{length} {at}");
                }
                bytes[at] = b'a';
            }
            // A byte above every target is none.
            bytes.fill(0xff);
            assert!(!has_zero_byte(&bytes) && !holds_either(&bytes, [b'/', 0]));
        }
    }
}

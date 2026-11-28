//! The face index cache (`docs/design.md`, Discovery, Index cache):
//! `faces-v<FORMAT>.bin` in the cache directory.
//!
//! The file is little-endian: the magic `FTfi`, the format, the payload's
//! length and CRC-32, then the payload, the walked directories with their
//! entries and the walked files with their face records. Any process of
//! the user can write it, so it is untrusted input: every count is checked
//! against the bytes left and against the limit the scan keeps to (faces
//! per file, names, instances, scripts, pages, and the index's totals)
//! before anything is allocated, every value is validated as the scan that
//! wrote it would have made it, and a file that fails any check is
//! discarded and the index rebuilt. So the decoded index takes memory
//! linear in the file's size, plus a fixed part per face.
//!
//! The file is read whole into memory, not mapped: decoding copies every
//! field, so a mapping would save nothing, and a mapping of a file other
//! processes write could fault if one truncated it. It is written to a new
//! temporary file in the same directory, unique to the process, the
//! write, and the time, and renamed over the old one, so a reader or a
//! second writer sees one whole file or the other.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::record::{
    Axes, ColorFormats, Coverage, FaceRecord, Interval, MAX_FACES, MAX_INSTANCES, MAX_NAME_BYTES,
    MAX_NAMES, MAX_SCRIPTS, NamedStyle,
};
use super::scan::{Directory, Entry, FileEntry, Index, Kind, Totals};
use crate::compress::crc32;
use crate::tables::Tag;

/// The most directory entries a cache file holds.
pub const MAX_ENTRIES: usize = 1 << 18;

/// Linux's `PATH_MAX`, with its NUL, and `NAME_MAX`.
const MAX_PATH: usize = 4096;
const MAX_NAME: usize = 255;

/// The most items reserved ahead of reading them.
const RESERVE: usize = 1024;

/// The cache format, in the file name and the header; a change to what
/// the file holds increments it.
pub const FORMAT: u32 = 1;

const MAGIC: &[u8; 4] = b"FTfi";

/// The header: magic, format, payload length, payload CRC-32.
const HEADER: usize = 4 + 4 + 8 + 4;

/// The largest cache file read: 256 MiB.
const MAX_SIZE: u64 = 256 << 20;

/// The cache file's name.
pub fn file_name() -> String {
    format!("faces-v{FORMAT}.bin")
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
    // A file that grows after the check is read only past the limit.
    let mut data = Vec::new();
    fs::File::open(&path)
        .and_then(|file| file.take(MAX_SIZE + 1).read_to_end(&mut data))
        .map_err(|_| Corrupt("unreadable"))?;
    if data.len() as u64 > MAX_SIZE {
        return Err(Corrupt("too large"));
    }
    decode(&data).map(Some)
}

/// Writes `index` to the cache file of `dir`, creating the directory;
/// an index past what [`load`] accepts is not written. O(n) for n bytes
/// written.
pub(crate) fn store(dir: &Path, index: &Index) -> io::Result<()> {
    let entries: usize = index.directories.iter().map(|d| d.entries.len()).sum();
    let data = encode(index);
    if entries > MAX_ENTRIES || data.len() as u64 > MAX_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the index is past the cache file's limits",
        ));
    }
    fs::create_dir_all(dir)?;
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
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
    renamed
}

/// The cache file's bytes of `index`. O(n).
pub(crate) fn encode(index: &Index) -> Vec<u8> {
    let mut payload = Writer::default();
    payload.u32(index.directories.len() as u32);
    for dir in &index.directories {
        payload.bytes(dir.path.as_os_str().as_bytes());
        payload.i64(dir.mtime);
        payload.u32(dir.entries.len() as u32);
        for entry in &dir.entries {
            payload.u8(match entry.kind {
                Kind::Directory => 0,
                Kind::File => 1,
                Kind::Other => 2,
            });
            payload.bytes(entry.name.as_bytes());
        }
    }
    payload.u32(index.files.len() as u32);
    for file in &index.files {
        payload.bytes(file.path.as_os_str().as_bytes());
        payload.u64(file.size);
        payload.i64(file.mtime);
        payload.u32(file.faces.len() as u32);
        for face in &file.faces {
            record(&mut payload, face);
        }
    }
    let payload = payload.0;
    let mut out = Vec::with_capacity(HEADER + payload.len());
    out.extend(MAGIC);
    out.extend(FORMAT.to_le_bytes());
    out.extend((payload.len() as u64).to_le_bytes());
    out.extend(crc32(0, &payload).to_le_bytes());
    out.extend(payload);
    out
}

/// Writes a face record; its path, size, and time are its file's.
fn record(out: &mut Writer, face: &FaceRecord) {
    out.u32(face.index);
    for name in [
        &face.family,
        &face.subfamily,
        &face.typographic_family,
        &face.typographic_subfamily,
        &face.wws_family,
        &face.wws_subfamily,
    ] {
        match name {
            Some(name) => {
                out.u8(1);
                out.bytes(name.as_bytes());
            }
            None => out.u8(0),
        }
    }
    out.u32(face.family_names.len() as u32);
    for name in &face.family_names {
        out.bytes(name.as_bytes());
    }
    for interval in [
        Some(face.weight),
        Some(face.width),
        face.italic,
        face.oblique,
    ] {
        match interval {
            Some(interval) => {
                out.u8(1);
                out.f32(interval.min);
                out.f32(interval.max);
            }
            None => out.u8(0),
        }
    }
    out.u8(face.axes.0);
    out.u32(face.named_instances.len() as u32);
    for instance in &face.named_instances {
        match &instance.name {
            Some(name) => {
                out.u8(1);
                out.bytes(name.as_bytes());
            }
            None => out.u8(0),
        }
        for value in [
            instance.weight,
            instance.width,
            instance.italic,
            instance.oblique,
        ] {
            out.f32(value);
        }
    }
    out.u8(face.color.0);
    out.u8(u8::from(face.morx_only) | u8::from(face.outlines) << 1 | u8::from(face.bold) << 2);
    out.u32(face.scripts.len() as u32);
    for tag in &face.scripts {
        out.0.extend(tag.0);
    }
    let pages: Vec<_> = face.coverage.pages().collect();
    out.u32(pages.len() as u32);
    for (page, bits) in pages {
        out.u16(page);
        for word in bits {
            out.u64(*word);
        }
    }
}

/// The index of a cache file's bytes, every field checked. O(n).
pub(crate) fn decode(data: &[u8]) -> Result<Index, Corrupt> {
    let mut header = Reader { data, at: 0 };
    if header.take(4)? != MAGIC {
        return Err(Corrupt("not a cache file"));
    }
    if header.u32()? != FORMAT {
        return Err(Corrupt("another format"));
    }
    let length = header.u64()?;
    let checksum = header.u32()?;
    let payload = &data[HEADER..];
    if payload.len() as u64 != length {
        return Err(Corrupt("length"));
    }
    if crc32(0, payload) != checksum {
        return Err(Corrupt("checksum"));
    }
    let mut reader = Reader {
        data: payload,
        at: 0,
    };
    let mut index = Index::default();
    // A directory takes at least its path's length, a time, and a count.
    let count = reader.count(4 + 8 + 4, usize::MAX)?;
    let mut entries_left = MAX_ENTRIES;
    for _ in 0..count {
        let path = reader.path()?;
        let mtime = reader.i64()?;
        let entries = reader.count(1 + 4, entries_left)?;
        entries_left -= entries;
        let mut list: Vec<Entry> = Vec::with_capacity(entries.min(RESERVE));
        for _ in 0..entries {
            let kind = match reader.u8()? {
                0 => Kind::Directory,
                1 => Kind::File,
                2 => Kind::Other,
                _ => return Err(Corrupt("entry kind")),
            };
            // As the walk lists them: no `.` names, which it skips, and
            // in strictly ascending order.
            let name = OsString::from_vec(reader.bytes()?.to_vec());
            let bytes = name.as_bytes();
            if bytes.is_empty()
                || bytes.len() > MAX_NAME
                || bytes[0] == b'.'
                || bytes.contains(&b'/')
                || list.last().is_some_and(|last| last.name >= name)
            {
                return Err(Corrupt("entry name"));
            }
            list.push(Entry { name, kind });
        }
        index.directories.push(Directory {
            path,
            mtime,
            entries: list,
        });
    }
    let count = reader.count(4 + 8 + 8 + 4, usize::MAX)?;
    let mut totals = Totals::default();
    for _ in 0..count {
        let path = reader.path()?;
        let size = reader.u64()?;
        let mtime = reader.i64()?;
        let faces = reader.count(MIN_RECORD, MAX_FACES as usize)?;
        let mut list: Vec<Arc<FaceRecord>> = Vec::with_capacity(faces);
        for _ in 0..faces {
            let face = read_record(&mut reader, &path, size, mtime)?;
            // As a file's faces come: in ascending order, within the
            // collection limit, and within the index's limits.
            let ascending = list.last().is_none_or(|last| last.index < face.index);
            if !ascending || face.index >= MAX_FACES || !totals.fits(&face) {
                return Err(Corrupt("face"));
            }
            list.push(Arc::new(face));
        }
        index.files.push(FileEntry {
            path,
            size,
            mtime,
            faces: list,
        });
    }
    if reader.at != payload.len() {
        return Err(Corrupt("trailing bytes"));
    }
    Ok(index)
}

/// The fewest bytes a record takes: its index, six name flags, the family
/// name count, four interval flags, axes, the instance count, colour,
/// flags, the script count, and the page count.
const MIN_RECORD: usize = 4 + 6 + 4 + 4 + 1 + 4 + 1 + 1 + 4 + 4;

/// A face record of the file at `path`. O(its bytes).
fn read_record(
    reader: &mut Reader,
    path: &Path,
    size: u64,
    mtime: i64,
) -> Result<FaceRecord, Corrupt> {
    let index = reader.u32()?;
    let mut names = [const { None }; 6];
    for name in &mut names {
        *name = reader.optional_string()?;
    }
    let [
        family,
        subfamily,
        typographic_family,
        typographic_subfamily,
        wws_family,
        wws_subfamily,
    ] = names;
    let count = reader.count(4, MAX_NAMES)?;
    let mut family_names = Vec::with_capacity(count);
    for _ in 0..count {
        family_names.push(reader.string()?);
    }
    let mut intervals = [None; 4];
    for interval in &mut intervals {
        *interval = match reader.u8()? {
            0 => None,
            1 => {
                let (min, max) = (reader.f32()?, reader.f32()?);
                if !(min.is_finite() && max.is_finite() && min <= max) {
                    return Err(Corrupt("interval"));
                }
                Some(Interval { min, max })
            }
            _ => return Err(Corrupt("interval flag")),
        };
    }
    let [Some(weight), Some(width), italic, oblique] = intervals else {
        return Err(Corrupt("weight or width"));
    };
    let axes = Axes(reader.u8()?);
    if axes.0 & !(Axes::WGHT | Axes::WDTH | Axes::SLNT | Axes::ITAL) != 0 {
        return Err(Corrupt("axes"));
    }
    let count = reader.count(1 + 16, MAX_INSTANCES)?;
    let mut named_instances = Vec::with_capacity(count);
    for _ in 0..count {
        let name = reader.optional_string()?;
        let mut values = [0.0; 4];
        for value in &mut values {
            *value = reader.f32()?;
            if !value.is_finite() {
                return Err(Corrupt("instance"));
            }
        }
        let [weight, width, italic, oblique] = values;
        named_instances.push(NamedStyle {
            name,
            weight,
            width,
            italic,
            oblique,
        });
    }
    let color = ColorFormats(reader.u8()?);
    let flags = reader.u8()?;
    if flags > 7 {
        return Err(Corrupt("flags"));
    }
    let count = reader.count(4, MAX_SCRIPTS)?;
    let mut scripts = Vec::with_capacity(count);
    for _ in 0..count {
        scripts.push(Tag(reader.take(4)?.try_into().expect("4 bytes")));
    }
    if scripts.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(Corrupt("scripts"));
    }
    // At most one per page of the code space.
    let count = reader.count(2 + 32, 0x11_0000 / 256)?;
    let mut pages = Vec::with_capacity(count);
    for _ in 0..count {
        let page = reader.u16()?;
        let mut bits = [0; 4];
        for word in &mut bits {
            *word = reader.u64()?;
        }
        pages.push((page, bits));
    }
    let coverage = Coverage::from_pages(pages).ok_or(Corrupt("coverage"))?;
    Ok(FaceRecord {
        path: path.to_owned(),
        index,
        size,
        mtime,
        family,
        subfamily,
        typographic_family,
        typographic_subfamily,
        wws_family,
        wws_subfamily,
        family_names,
        weight,
        width,
        italic,
        oblique,
        axes,
        named_instances,
        color,
        scripts,
        morx_only: flags & 1 != 0,
        outlines: flags & 2 != 0,
        bold: flags & 4 != 0,
        coverage,
    })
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

    fn u8(&mut self) -> Result<u8, Corrupt> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, Corrupt> {
        Ok(u16::from_le_bytes(self.array()?))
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

    fn f32(&mut self) -> Result<f32, Corrupt> {
        Ok(f32::from_bits(self.u32()?))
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

    /// A name string of at most [`MAX_NAME_BYTES`].
    fn string(&mut self) -> Result<String, Corrupt> {
        let bytes = self.bytes()?;
        if bytes.len() > MAX_NAME_BYTES {
            return Err(Corrupt("string length"));
        }
        String::from_utf8(bytes.to_vec()).map_err(|_| Corrupt("string"))
    }

    fn optional_string(&mut self) -> Result<Option<String>, Corrupt> {
        match self.u8()? {
            0 => Ok(None),
            1 => self.string().map(Some),
            _ => Err(Corrupt("string flag")),
        }
    }

    /// An absolute path within Linux's `PATH_MAX`.
    fn path(&mut self) -> Result<PathBuf, Corrupt> {
        let bytes = self.bytes()?;
        if bytes.first() != Some(&b'/') || bytes.len() >= MAX_PATH || bytes.contains(&0) {
            return Err(Corrupt("path"));
        }
        Ok(PathBuf::from(OsString::from_vec(bytes.to_vec())))
    }
}

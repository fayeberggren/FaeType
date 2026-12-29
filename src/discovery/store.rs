//! The files discovery keeps in its cache directory (`docs/design.md`,
//! Discovery, Cache), and the reading of files that others write.
//!
//! A file is little-endian: the magic `FTfi`, the format, its payload's length
//! and [`checksum`], and the payload, which starts with its key: all that what
//! follows depends on besides the files it was made from. Its name holds the
//! key's checksum, so that programs with other settings keep other files, and a
//! reader compares the whole key.
//!
//! Any process of the user can write these files, so they are untrusted input,
//! and what reads them checks every value. They are read into memory, not
//! mapped: a mapping of a file that another process shortens would fault. A
//! file is written under a new name and renamed over the old one, so a reader
//! or a second writer sees one whole file or the other. It is not forced to
//! the disk: after a crash the checksum tells.

use std::borrow::Cow;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::{Environment, Options, config, watch};

/// The format of the files, in their names and headers; a change to what one
/// holds, or to what makes it, increments it.
pub(super) const FORMAT: u32 = 17;

const MAGIC: &[u8; 4] = b"FTfi";

/// The header: magic, format, payload length, payload checksum.
pub(super) const HEADER: usize = 4 + 4 + 8 + 8;

/// The largest file read: 256 MiB.
const MAX_SIZE: u64 = 256 << 20;

/// Linux's `PATH_MAX`, with its NUL.
const MAX_PATH: usize = 4096;

/// How the name of every file starts, those being written included.
const NAME: &str = "faetype-";

/// How long a file stays that nothing writes again, and the most files that
/// [`Store::clean`] leaves.
const UNUSED: Duration = Duration::from_secs(30 * 24 * 3600);
const MOST: usize = 1024;

/// Why a cache file was discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Corrupt(pub &'static str);

/// What a file holds, as its name ends: the index of every face
/// ([`super::cache`]), what it and the looks rest on ([`super::basis`]), the
/// parsed configuration ([`super::config`]), and the faces of one query
/// ([`super::look`]).
pub(super) const FACES: &str = "faces";
pub(super) const BASIS: &str = "basis";
pub(super) const CONFIG: &str = "config";
pub(super) const LOOK: &str = "look";

/// A cache directory, for the programs of one environment.
pub(super) struct Store {
    dir: PathBuf,
    /// What the key of each file starts with.
    key: Writer,
}

/// A file read, its header and key checked.
pub(super) struct Stored {
    data: Vec<u8>,
    start: usize,
    pub sum: u64,
    pub meta: Metadata,
}

impl Stored {
    /// What follows the key.
    pub fn body(&self) -> &[u8] {
        &self.data[self.start..]
    }

    /// Consumes `self`, returning its raw backing buffer, the start offset of
    /// its body, and its checksum (for zero-copy decoding). O(1).
    pub fn into_parts(self) -> (Vec<u8>, usize, u64) {
        (self.data, self.start, self.sum)
    }
}

impl Store {
    /// The store of `options`, if they give a directory. O(path lengths).
    pub fn new(options: &Options) -> Option<Store> {
        let dir = options.cache.clone()?;
        let Environment {
            home,
            data_home,
            data_dirs,
            config_home,
            // The first is where the files are, and a look answers for every
            // language.
            cache_home: _,
            locale: _,
        } = &options.environment;
        let mut key = Writer::default();
        let own = [&options.config, home, data_home, config_home].map(Option::as_deref);
        let add = |key: &mut Writer, path: Option<&Path>| {
            let path = path.map(|path| match path.is_relative() {
                true => Cow::Owned(config::absolute(path)),
                false => Cow::Borrowed(path),
            });
            // No path is empty.
            let path = path.as_deref().unwrap_or(Path::new(""));
            key.bytes(path.as_os_str().as_bytes());
        };
        own.into_iter().for_each(|path| add(&mut key, path));
        key.u32(data_dirs.len() as u32);
        data_dirs.iter().for_each(|dir| add(&mut key, Some(dir)));
        Some(Store { dir, key })
    }

    /// Where the file of `kind` about `query`, empty for one about everything,
    /// lies, and its key. O(path and key length).
    pub fn place(&self, kind: &str, query: &[u8]) -> (PathBuf, Vec<u8>) {
        let mut key = self.key.clone();
        key.bytes(query);
        let sum = checksum(&key.0);
        let name = format!("{NAME}{FORMAT}-{sum:016x}.{kind}");
        (self.dir.join(name), key.0)
    }

    /// The file of `kind` about `query`: `Ok(None)` when there is none, `Err`
    /// when it cannot be read or fails a check. O(n) for n bytes.
    pub fn read(&self, kind: &str, query: &[u8]) -> Result<Option<Stored>, Corrupt> {
        let (path, key) = self.place(kind, query);
        let (file, meta) = match open(&path) {
            Ok(opened) => opened,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(Corrupt("unreadable")),
        };
        // One that grows after the check is read only past the limit; one of
        // the size the check saw is read without growing the buffer.
        let mut data = Vec::with_capacity(meta.len().min(MAX_SIZE) as usize + 1);
        file.take(MAX_SIZE + 1)
            .read_to_end(&mut data)
            .map_err(|_| Corrupt("unreadable"))?;
        if data.len() as u64 > MAX_SIZE {
            return Err(Corrupt("too large"));
        }
        let sum = check(&data)?;
        if !data[HEADER..].starts_with(&key) {
            return Err(Corrupt("of another key"));
        }
        Ok(Some(Stored {
            start: HEADER + key.len(),
            data,
            sum,
            meta,
        }))
    }

    /// Writes `body` as the file of `kind` about `query`, making the directory;
    /// its checksum. O(n) for n bytes.
    pub fn write(&self, kind: &str, query: &[u8], body: &[u8]) -> io::Result<u64> {
        self.write_with(kind, query, |out| {
            out.0.extend_from_slice(body);
            Ok(())
        })
    }

    /// Writes a framed file of `kind` about `query` by streaming the body
    /// directly into the output buffer, avoiding an intermediate copy.
    /// O(n) for n bytes.
    pub fn write_with(
        &self,
        kind: &str,
        query: &[u8],
        write_body: impl FnOnce(&mut Writer) -> io::Result<()>,
    ) -> io::Result<u64> {
        let (path, key) = self.place(kind, query);
        let mut out = Writer(Vec::with_capacity(HEADER + key.len() + 4096));
        out.0.extend_from_slice(MAGIC);
        out.0.extend_from_slice(&FORMAT.to_le_bytes());
        out.0.extend_from_slice(&[0; 16]);
        out.0.extend_from_slice(&key);
        write_body(&mut out)?;
        let length = out.0.len() - HEADER;
        if out.0.len() as u64 > MAX_SIZE {
            return Err(io::Error::from(ErrorKind::FileTooLarge));
        }
        let sum = checksum(&out.0[HEADER..]);
        out.0[8..16].copy_from_slice(&(length as u64).to_le_bytes());
        out.0[16..24].copy_from_slice(&sum.to_le_bytes());
        fs::create_dir_all(&self.dir)?;
        static WRITES: AtomicU64 = AtomicU64::new(0);
        let write = WRITES.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH);
        let nanos = nanos.map_or(0, |since| since.as_nanos());
        let process = std::process::id();
        let temporary = format!("{NAME}{process}-{write}-{nanos}.tmp");
        let temporary = self.dir.join(temporary);
        let written = File::create_new(&temporary).and_then(|mut file| {
            let written = file.write_all(&out.0);
            let renamed = written.and_then(|()| fs::rename(&temporary, &path));
            renamed.inspect_err(|_| drop(fs::remove_file(&temporary)))
        });
        written.map(|()| sum)
    }

    /// Removes from the directory each file of a store that nothing wrote for
    /// [`UNUSED`], counted from now either way, and what is past the first
    /// [`MOST`]; not the index or basis of this one, whose index is given the
    /// present time. A file it fails to remove stays, for the next time. O(e)
    /// for e entries.
    pub fn clean(&self) {
        let now = SystemTime::now();
        let index = self.place(FACES, b"").0;
        let basis = self.place(BASIS, b"").0;
        let config = self.place(CONFIG, b"").0;
        for path in [&index, &config] {
            if let Ok((file, _)) = open_writable(path) {
                let _ = file.set_modified(now);
            }
        }
        let keep = [&index, &basis, &config].map(|path| path.file_name());
        let entries = fs::read_dir(&self.dir).into_iter().flatten().flatten();
        let own = entries.filter(|entry| {
            let name = entry.file_name();
            name.as_bytes().starts_with(NAME.as_bytes())
        });
        let mut left = 0;
        for entry in own {
            let own_file = keep.contains(&Some(entry.file_name().as_os_str()));
            let modified = entry.metadata().and_then(|meta| meta.modified());
            let old = modified.is_ok_and(|modified| {
                let age = now.duration_since(modified);
                age.unwrap_or_else(|later| later.duration()) > UNUSED
            });
            if !own_file && (old || left >= MOST) {
                let _ = fs::remove_file(entry.path());
            } else {
                left += 1;
            }
        }
    }
}

/// The file at `path`, links followed, open for writing without truncating, if
/// it is a regular file.
fn open_writable(path: &Path) -> io::Result<(File, Metadata)> {
    regular(fs::metadata(path)?)?;
    let file = OpenOptions::new()
        .write(true)
        .custom_flags(watch::O_NONBLOCK.unwrap_or(0))
        .open(path)?;
    let meta = regular(file.metadata()?)?;
    Ok((file, meta))
}

/// The file at `path`, links followed, open for reading, with what a stat of it
/// tells. Only a regular file is opened, so that no device is touched and no
/// pipe waited for.
pub(super) fn open(path: &Path) -> io::Result<(File, Metadata)> {
    regular(fs::metadata(path)?)?;
    open_regular(path)
}

/// [`open`] for a path where a stat just told of a regular file. What was opened
/// is asked again: where a pipe took its place meanwhile, it doesn't block.
pub(super) fn open_regular(path: &Path) -> io::Result<(File, Metadata)> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(watch::O_NONBLOCK.unwrap_or(0))
        .open(path)?;
    let meta = regular(file.metadata()?)?;
    Ok((file, meta))
}

/// `meta`, an error where it is not a regular file's.
fn regular(meta: Metadata) -> io::Result<Metadata> {
    match meta.is_file() {
        true => Ok(meta),
        false => Err(io::Error::from(ErrorKind::InvalidInput)),
    }
}

/// Checks the header of a file's bytes, and its payload against it; the
/// payload's checksum. O(n) for n bytes.
pub(super) fn check(data: &[u8]) -> Result<u64, Corrupt> {
    let mut header = Reader::new(data);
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
    Ok(sum)
}

/// The payload's checksum: each 8-byte little-endian word, the last padded
/// with zeros, is xored into the state, and the 128-bit product of that
/// and an odd constant becomes the state, its high half xored onto its low
/// half. The product's carries make how a changed word moves the state
/// depend on the data, so no change of several words cancels out for
/// every payload. It detects corruption, not a crafted file; what reads the
/// file checks every value either way. At four words a loop step it retires
/// about four instructions per 8 bytes, at x86-64-v2 and at x86-64-v3.
/// O(n) for n bytes.
pub(super) fn checksum(payload: &[u8]) -> u64 {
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

/// Little-endian bytes, field by field.
#[derive(Clone, Default)]
pub(super) struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    pub fn u16(&mut self, value: u16) {
        self.0.extend(value.to_le_bytes());
    }

    pub fn u32(&mut self, value: u32) {
        self.0.extend(value.to_le_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    pub fn i64(&mut self, value: i64) {
        self.0.extend(value.to_le_bytes());
    }

    pub fn f32(&mut self, value: f32) {
        self.0.extend(value.to_bits().to_le_bytes());
    }

    pub fn f64(&mut self, value: f64) {
        self.0.extend(value.to_bits().to_le_bytes());
    }

    /// A length, then the bytes.
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.u32(bytes.len() as u32);
        self.0.extend_from_slice(bytes);
    }
}

/// A cursor over a file's bytes whose reads check the length.
pub(super) struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

pub(super) const TRUNCATED: Corrupt = Corrupt("truncated");

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, at: 0 }
    }

    /// The bytes not yet read.
    pub fn left(&self) -> usize {
        self.data.len() - self.at
    }

    pub fn take(&mut self, count: usize) -> Result<&'a [u8], Corrupt> {
        let end = self.at.checked_add(count).ok_or(TRUNCATED)?;
        let bytes = self.data.get(self.at..end).ok_or(TRUNCATED)?;
        self.at = end;
        Ok(bytes)
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N], Corrupt> {
        Ok(self.take(N)?.try_into().expect("N bytes"))
    }

    pub fn u8(&mut self) -> Result<u8, Corrupt> {
        Ok(self.array::<1>()?[0])
    }

    pub fn u32(&mut self) -> Result<u32, Corrupt> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub fn u64(&mut self) -> Result<u64, Corrupt> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    pub fn i64(&mut self) -> Result<i64, Corrupt> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    pub fn f32(&mut self) -> Result<f32, Corrupt> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub fn f64(&mut self) -> Result<f64, Corrupt> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// A count of items of at least `size` bytes each, at most `max` and
    /// checked against the bytes left, so no count allocates more than the
    /// file holds.
    pub fn count(&mut self, size: usize, max: usize) -> Result<usize, Corrupt> {
        let count = self.u32()? as usize;
        if count > max {
            return Err(Corrupt("count"));
        }
        if count.saturating_mul(size) > self.left() {
            return Err(TRUNCATED);
        }
        Ok(count)
    }

    pub fn bytes(&mut self) -> Result<&'a [u8], Corrupt> {
        let length = self.u32()? as usize;
        self.take(length)
    }

    /// An absolute path within Linux's `PATH_MAX`. O(length).
    pub fn path(&mut self) -> Result<&'a Path, Corrupt> {
        let bytes = self.bytes()?;
        match is_path(bytes) && !bytes.contains(&0) {
            true => Ok(Path::new(std::ffi::OsStr::from_bytes(bytes))),
            false => Err(Corrupt("path")),
        }
    }
}

/// Whether `bytes` are an absolute path's, within Linux's `PATH_MAX`, but for a
/// zero byte. O(1).
pub(super) fn is_path(bytes: &[u8]) -> bool {
    bytes.first() == Some(&b'/') && bytes.len() < MAX_PATH
}

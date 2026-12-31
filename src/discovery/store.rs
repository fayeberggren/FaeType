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
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::{Environment, Options, config, watch};

/// The format of the files, in their names and headers; a change to what one
/// holds, or to what makes it, increments it.
pub(super) const FORMAT: u32 = 18;

const MAGIC: &[u8; 4] = b"FTfi";

/// The header: magic, format, payload length, payload checksum.
pub(super) const HEADER: usize = 4 + 4 + 8 + 8;

/// The largest file read: 256 MiB.
const MAX_SIZE: u64 = 256 << 20;

/// Linux's `PATH_MAX`, with its NUL.
pub(super) const MAX_PATH: usize = 4096;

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
        let (file, meta) = match open_cache(&path) {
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
        let (temporary, mut file) = self.create_temp()?;
        let written = file.write_all(&out.0);
        let renamed = written.and_then(|()| fs::rename(&temporary, &path));
        renamed.inspect_err(|_| drop(fs::remove_file(&temporary)))?;
        Ok(sum)
    }

    /// Writes a framed file of `kind` about `query` by streaming its body
    /// through a fixed 64 KiB buffer with an incremental [`Hasher`], then
    /// patching `(length, checksum)` at offset 8 with `pwrite` before atomic
    /// rename. Avoids holding the whole file in memory. O(n) for n bytes.
    pub fn write_stream(
        &self,
        kind: &str,
        query: &[u8],
        write_body: impl FnOnce(&mut StreamWriter) -> io::Result<()>,
    ) -> io::Result<u64> {
        let (path, key) = self.place(kind, query);
        let (temporary, file) = self.create_temp()?;
        let result = (|| -> io::Result<u64> {
            let mut stream = StreamWriter::new(file)?;
            stream.write_all(&key)?;
            write_body(&mut stream)?;
            let (file, length, sum) = stream.finish()?;
            let mut patch = [0u8; 16];
            patch[..8].copy_from_slice(&length.to_le_bytes());
            patch[8..16].copy_from_slice(&sum.to_le_bytes());
            file.write_all_at(&patch, 8)?;
            fs::rename(&temporary, &path)?;
            Ok(sum)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result
    }

    /// Creates a unique temporary file in `self.dir`, creating `self.dir` only
    /// if missing so warm writes avoid a `statx`/`mkdir`. O(path length).
    fn create_temp(&self) -> io::Result<(PathBuf, File)> {
        static WRITES: AtomicU64 = AtomicU64::new(0);
        let write = WRITES.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH);
        let nanos = nanos.map_or(0, |since| since.as_nanos());
        let process = std::process::id();
        let temporary = self
            .dir
            .join(format!("{NAME}{process}-{write}-{nanos}.tmp"));
        match File::create_new(&temporary) {
            Ok(file) => Ok((temporary, file)),
            Err(err) if err.kind() == ErrorKind::NotFound => {
                fs::create_dir_all(&self.dir)?;
                let file = File::create_new(&temporary)?;
                Ok((temporary, file))
            }
            Err(err) => Err(err),
        }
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

/// [`open`] for FæType's own cache files: skips the pre-`open` `stat` when
/// `O_NONBLOCK` is available and relies on `O_NONBLOCK` + `fstat` so pipes and
/// directories are still rejected without blocking, saving one syscall per
/// cache read. Falls back to [`open`] where `O_NONBLOCK` is unavailable.
fn open_cache(path: &Path) -> io::Result<(File, Metadata)> {
    if watch::O_NONBLOCK.is_some() {
        open_regular(path)
    } else {
        open(path)
    }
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

const CHECKSUM_INIT: u64 = 0x243f_6a88_85a3_08d3;
const CHECKSUM_MUL: u128 = 0x9e37_79b9_7f4a_7c15;

#[inline]
fn checksum_step(state: u64, word: u64) -> u64 {
    let product = u128::from(state ^ word) * CHECKSUM_MUL;
    product as u64 ^ (product >> 64) as u64
}

#[inline]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("8 bytes"))
}

/// Streaming implementation of [`checksum`]: feeding any sequence of slices
/// yields the exact same `u64` as calling [`checksum`] on their concatenation.
pub(super) struct Hasher {
    state: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl Default for Hasher {
    fn default() -> Hasher {
        Hasher {
            state: CHECKSUM_INIT,
            tail: [0; 8],
            tail_len: 0,
        }
    }
}

impl Hasher {
    /// Feeds `bytes` into the hash state. O(bytes.len()).
    #[inline]
    pub fn update(&mut self, mut bytes: &[u8]) {
        if self.tail_len > 0 {
            let need = 8 - self.tail_len;
            let take = bytes.len().min(need);
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&bytes[..take]);
            self.tail_len += take;
            bytes = &bytes[take..];
            if self.tail_len == 8 {
                self.state = checksum_step(self.state, u64::from_le_bytes(self.tail));
                self.tail_len = 0;
            }
        }
        let mut blocks = bytes.chunks_exact(32);
        for block in &mut blocks {
            self.state = checksum_step(self.state, read_u64_le(&block[..8]));
            self.state = checksum_step(self.state, read_u64_le(&block[8..16]));
            self.state = checksum_step(self.state, read_u64_le(&block[16..24]));
            self.state = checksum_step(self.state, read_u64_le(&block[24..]));
        }
        let mut words = blocks.remainder().chunks_exact(8);
        for chunk in &mut words {
            self.state = checksum_step(self.state, read_u64_le(chunk));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            self.tail[..rest.len()].copy_from_slice(rest);
            self.tail_len = rest.len();
        }
    }

    /// Finalises and returns the checksum. O(1).
    #[inline]
    pub fn finish(self) -> u64 {
        if self.tail_len == 0 {
            return self.state;
        }
        let mut last = [0u8; 8];
        last[..self.tail_len].copy_from_slice(&self.tail[..self.tail_len]);
        checksum_step(self.state, u64::from_le_bytes(last))
    }
}

/// Fixed 64 KiB buffered writer that tracks payload length and incremental
/// [`Hasher`] checksum after the 24-byte cache header.
pub(super) struct StreamWriter {
    file: File,
    buf: Vec<u8>,
    hasher: Hasher,
    flushed_len: u64,
    /// Start of payload bytes inside `buf` (`HEADER` before the first flush, `0` after).
    payload_start: usize,
    /// Remaining bytes that fit in `buf` without exceeding `buf.capacity()` or
    /// `MAX_SIZE - HEADER as u64`.
    room: usize,
}

const STREAM_BUF: usize = 64 << 10;

impl StreamWriter {
    /// Creates a writer with the 24-byte header placeholder written to `buf`.
    fn new(file: File) -> io::Result<StreamWriter> {
        let mut buf = Vec::with_capacity(STREAM_BUF);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&FORMAT.to_le_bytes());
        buf.extend_from_slice(&[0; 16]);
        let mut writer = StreamWriter {
            file,
            buf,
            hasher: Hasher::default(),
            flushed_len: 0,
            payload_start: HEADER,
            room: 0,
        };
        writer.recompute_room();
        Ok(writer)
    }

    /// Recomputes `room` from `flushed_len`, `payload_start`, and `buf` state.
    #[inline]
    fn recompute_room(&mut self) {
        let payload_in_buf = (self.buf.len() - self.payload_start) as u64;
        let payload_left = (MAX_SIZE - HEADER as u64) - (self.flushed_len + payload_in_buf);
        let buf_free = self.buf.capacity() - self.buf.len();
        self.room = buf_free.min(payload_left.min(usize::MAX as u64) as usize);
    }

    /// Appends payload `bytes`, flushing and hashing chunks once the buffer
    /// fills (or directly on bypass writes). O(bytes.len()).
    #[inline]
    pub fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() <= self.room {
            self.buf.extend_from_slice(bytes);
            self.room -= bytes.len();
            return Ok(());
        }
        self.write_slow(bytes)
    }

    #[cold]
    #[inline(never)]
    fn write_slow(&mut self, bytes: &[u8]) -> io::Result<()> {
        let payload_in_buf = (self.buf.len() - self.payload_start) as u64;
        let total = (self.flushed_len + payload_in_buf)
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| io::Error::from(ErrorKind::FileTooLarge))?;
        if total > MAX_SIZE - HEADER as u64 {
            return Err(io::Error::from(ErrorKind::FileTooLarge));
        }
        self.flush()?;
        if bytes.len() >= self.buf.capacity() {
            self.file.write_all(bytes)?;
            self.hasher.update(bytes);
            self.flushed_len += bytes.len() as u64;
        } else {
            self.buf.extend_from_slice(bytes);
        }
        self.recompute_room();
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            self.file.write_all(&self.buf)?;
            let payload = &self.buf[self.payload_start..];
            if !payload.is_empty() {
                self.hasher.update(payload);
                self.flushed_len += payload.len() as u64;
            }
            self.buf.clear();
            self.payload_start = 0;
            self.recompute_room();
        }
        Ok(())
    }

    /// Flushes remaining bytes and returns `(file, payload_len, checksum)`. O(buffered).
    fn finish(mut self) -> io::Result<(File, u64, u64)> {
        self.flush()?;
        Ok((self.file, self.flushed_len, self.hasher.finish()))
    }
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
    let mut hasher = Hasher::default();
    hasher.update(payload);
    hasher.finish()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_hasher_matches_checksum_across_splits() {
        let data: Vec<u8> = (0..1000).map(|i| (i * 37 + 13) as u8).collect();
        for len in [0, 1, 7, 8, 9, 31, 32, 33, 100, 1000] {
            let expected = checksum(&data[..len]);
            for chunk in [1, 2, 3, 5, 7, 8, 13, 32, 64] {
                let mut h = Hasher::default();
                for part in data[..len].chunks(chunk) {
                    h.update(part);
                }
                assert_eq!(h.finish(), expected, "len={len} chunk={chunk}");
            }
        }
    }

    #[test]
    fn write_stream_round_trips_and_cleans_up_on_error() {
        let dir = std::env::temp_dir().join(format!("faetype-stream-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Store {
            dir: dir.clone(),
            key: Writer::default(),
        };
        let body: Vec<u8> = (0..150_000).map(|i| (i * 19 + 7) as u8).collect();
        let exact_cap = |q: &[u8]| STREAM_BUF - HEADER - 4 - q.len();
        let cases: &[(&[u8], &[usize])] = &[
            (b"empty", &[]),
            (b"small", &[1, 2, 13]),
            (b"exact-hdr-buf", &[exact_cap(b"exact-hdr-buf")]),
            (b"hdr-buf-plus-1", &[exact_cap(b"hdr-buf-plus-1") + 1]),
            (b"bypass-after-hdr", &[STREAM_BUF]),
            (b"bypass-then-small", &[STREAM_BUF, 37]),
            (b"mixed", &[17, 70_000 - 17, 150_000 - 70_000]),
            (
                b"boundary-splits",
                &[exact_cap(b"boundary-splits"), STREAM_BUF, 5],
            ),
        ];
        for (query, lens) in cases {
            let total: usize = lens.iter().sum();
            let slice = &body[..total];
            let sum = store
                .write_stream(FACES, query, |out| {
                    let mut at = 0;
                    for &len in *lens {
                        out.write_all(&slice[at..at + len])?;
                        at += len;
                    }
                    Ok(())
                })
                .unwrap();
            let stored = store.read(FACES, query).unwrap().unwrap();
            let mut expected = Writer::default();
            expected.bytes(query);
            expected.0.extend_from_slice(slice);
            assert_eq!(sum, checksum(&expected.0), "query={query:?}");
            assert_eq!(stored.sum, sum, "query={query:?}");
            assert_eq!(stored.body(), slice, "query={query:?}");
        }
        // Small writes spanning multiple flushes.
        let sum = store
            .write_stream(FACES, b"multi-flush", |out| {
                for chunk in body.chunks(997) {
                    out.write_all(chunk)?;
                }
                Ok(())
            })
            .unwrap();
        let stored = store.read(FACES, b"multi-flush").unwrap().unwrap();
        assert_eq!(stored.sum, sum);
        assert_eq!(stored.body(), body.as_slice());

        // Returning an error cleans up the temporary file.
        assert!(
            store
                .write_stream(FACES, b"err", |out| {
                    out.write_all(b"partial")?;
                    Err(io::Error::other("boom"))
                })
                .is_err()
        );
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().as_bytes().ends_with(b".tmp"))
            .collect();
        assert!(leftovers.is_empty());
        // Enforces MAX_SIZE - HEADER via room + write_slow without modifying buf on error.
        let limit_path = dir.join("limit.tmp");
        let limit_file = File::create_new(&limit_path).unwrap();
        let mut writer = StreamWriter::new(limit_file).unwrap();
        writer.flushed_len = MAX_SIZE - HEADER as u64 - 3;
        writer.recompute_room();
        assert_eq!(writer.room, 3);
        writer.write_all(b"abc").unwrap();
        assert_eq!(writer.room, 0);
        writer.write_all(b"").unwrap();
        assert_eq!(
            writer.write_all(b"d").unwrap_err().kind(),
            ErrorKind::FileTooLarge
        );
        let (_, len, _) = writer.finish().unwrap();
        assert_eq!(len, MAX_SIZE - HEADER as u64);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_cache_rejects_fifo_and_dir_without_blocking() {
        let dir = std::env::temp_dir().join(format!("faetype-cache-open-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let pipe = dir.join("pipe");
        let ok = std::process::Command::new("mkfifo")
            .arg(&pipe)
            .status()
            .unwrap();
        assert!(ok.success());
        assert!(open_cache(&pipe).is_err());
        assert!(open_cache(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}

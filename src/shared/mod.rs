//! The shared coverage cache (`docs/design.md`, Shared cache): strike
//! files in a directory that the user's processes map, so a glyph is
//! rasterised once per session and its coverage held once in memory.
//!
//! A caller opens a directory with [`SharedCache::open`], such as
//! [`SharedCache::directory`]'s `$XDG_RUNTIME_DIR/<app>/faetype/strikes-v1/`.
//! A process that never opens one rasterises privately and touches no file
//! there; a process that draws trusted interface, such as a password
//! prompt or a lock screen, must not open one, since any process of the
//! user can write the directory and so choose what a strike's glyphs look
//! like.
//!
//! Each frame starts with [`SharedCache::begin_frame`] at the caller's
//! clock. A glyph is looked up by its atlas key ([`Key::Glyph`]) and its
//! face file's identity ([`FaceFile`]) with [`SharedCache::find`]: in the
//! file mapped for its strike, then among the glyphs this process
//! rasterised and gave [`SharedCache::insert`]. After a miss, the strike's
//! file is `stat`ed at most once per frame, and a replaced file is mapped
//! in its place. A GPU caller copies a [`Hit`]'s coverage into the atlas
//! slot it inserts the same key into; a CPU caller samples the coverage
//! where it lies, in the mapping, and keeps no copy.
//!
//! [`SharedCache::publish`], called once per frame, writes each strike
//! holding at least [`PUBLISH_GLYPHS`] inserted glyphs its file lacks, at
//! most once per [`INTERVAL`], as a new file of the union renamed over
//! the old one, refreshes the modification time of each strike file the
//! process maps and used, at most once per [`INTERVAL`], and closes the
//! strikes not used for [`INTERVAL`]; [`SharedCache::close`] publishes at
//! exit. A file is never written in place, so a reader keeps the old one
//! whole until it maps the new. The directory limit deletes the files
//! with the oldest modification time first, so the strikes least recently
//! used go first.

mod strike;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{self, Metadata};
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use crate::atlas::Key;
use crate::discovery::map::Mapping;
use crate::lookup::Seed;
use strike::{ENTRY, Entry, HEADER, StrikeKey, Table, Written};
pub use strike::{FORMAT, MAX_STRIKE};

/// The most bytes the cache's files in its directory take: 64 MiB.
pub const MAX_DIRECTORY: u64 = 64 << 20;

/// The inserted glyphs a strike's file must lack for it to be published.
pub const PUBLISH_GLYPHS: usize = 32;

/// The least time between two publishes of a strike by one process, and
/// between two refreshes of its file's modification time, and the time
/// after which a strike not used is closed.
pub const INTERVAL: Duration = Duration::from_secs(10);

/// A face file's identity, which a strike's key holds: its device, inode,
/// size in bytes, and modification time in nanoseconds since the Unix
/// epoch, with the face's index in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FaceFile {
    pub device: u64,
    pub inode: u64,
    pub size: u64,
    pub mtime: i64,
    pub index: u32,
}

impl FaceFile {
    /// The identity of face `index` of the file at `path`, links followed,
    /// which must be the file the face's bytes were read from. O(1) plus
    /// the kernel's work.
    pub fn of(path: &Path, index: u32) -> io::Result<FaceFile> {
        Ok(FaceFile::from_metadata(&fs::metadata(path)?, index))
    }

    /// The identity of face `index` of the file `meta` describes. O(1).
    pub fn from_metadata(meta: &Metadata, index: u32) -> FaceFile {
        let stamp = Stamp::of(meta);
        FaceFile {
            device: stamp.device,
            inode: stamp.inode,
            size: stamp.size,
            mtime: stamp.mtime,
            index,
        }
    }
}

/// What tells a file at a path from the one that was there before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    device: u64,
    inode: u64,
    size: u64,
    mtime: i64,
}

impl Stamp {
    /// Whether `other` is the same file, by its device and inode,
    /// whatever its size and times.
    fn same_file(&self, other: &Stamp) -> bool {
        self.device == other.device && self.inode == other.inode
    }

    fn of(meta: &Metadata) -> Stamp {
        Stamp {
            device: meta.dev(),
            inode: meta.ino(),
            size: meta.size(),
            mtime: meta
                .mtime()
                .saturating_mul(1_000_000_000)
                .saturating_add(meta.mtime_nsec()),
        }
    }
}

/// `O_NONBLOCK | O_NOFOLLOW`, with which a strike is opened, so a FIFO put
/// at its name opens without waiting for a writer and a symbolic link
/// fails to open: the generic values (`include/uapi/asm-generic/fcntl.h`),
/// except `O_NOFOLLOW` on ARM (`arch/arm*/include/uapi/asm/fcntl.h`).
/// Elsewhere the cache does not open.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "riscv64",
    target_arch = "loongarch64",
))]
const OPEN_FLAGS: Option<i32> = Some(0o4000 | 0o400_000);
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const OPEN_FLAGS: Option<i32> = Some(0o4000 | 0o100_000);
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "riscv64",
    target_arch = "loongarch64",
    target_arch = "aarch64",
    target_arch = "arm",
)))]
const OPEN_FLAGS: Option<i32> = None;

/// A strike file mapped, and its entry table, read once into this
/// process's memory.
struct Mapped {
    mapping: Mapping,
    table: Table,
    /// The file's stamp when it was opened or written.
    stamp: Stamp,
}

impl Mapped {
    /// The strike file of `key` at `path`, opened without following a link
    /// or waiting on a FIFO, with the stamp of what was opened: `None` with
    /// it when that is not a regular file of [`HEADER`] to [`MAX_STRIKE`]
    /// bytes that [`strike::validate`] accepts, and an error when it could
    /// not be opened or mapped. O(g) for g entries, plus the kernel's work.
    fn open(path: &Path, key: &StrikeKey) -> io::Result<(Option<Mapped>, Stamp)> {
        let flags = OPEN_FLAGS.ok_or(io::ErrorKind::Unsupported)?;
        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(flags)
            .open(path)?;
        let meta = file.metadata()?;
        let stamp = Stamp::of(&meta);
        let length = meta.len() as usize;
        if !meta.is_file() || !(HEADER..=MAX_STRIKE).contains(&length) {
            return Ok((None, stamp));
        }
        let mapping = Mapping::shared(&file, length)?;
        let mapped = strike::validate(mapping.as_ref(), key).map(|table| Mapped {
            mapping,
            table,
            stamp,
        });
        Ok((mapped, stamp))
    }

    fn bytes(&self) -> &[u8] {
        self.mapping.as_ref()
    }
}

/// A glyph's coverage, found in a strike's mapping or among the glyphs
/// the process inserted; it keeps what it reads from alive, so a hit taken
/// before its strike maps a replaced file stays whole.
#[derive(Clone)]
pub struct Hit {
    pub width: u32,
    pub height: u32,
    /// Where the coverage starts from the pen's whole pixel, as an atlas
    /// slot's origin.
    pub origin: [i32; 2],
    source: Source,
}

#[derive(Clone)]
enum Source {
    /// A mapping, from this byte.
    Mapped(Arc<Mapped>, usize),
    Inserted(Arc<[u8]>),
}

impl Hit {
    /// The R8 coverage, `width × height` bytes in rows from the top, as
    /// the atlas's coverage pages hold it.
    pub fn coverage(&self) -> &[u8] {
        let length = self.width as usize * self.height as usize;
        match &self.source {
            // The entry was checked against the mapping's fixed length.
            Source::Mapped(mapped, start) => mapped
                .bytes()
                .get(*start..*start + length)
                .unwrap_or_default(),
            Source::Inserted(coverage) => coverage,
        }
    }

    /// Whether the coverage lies in a strike's mapping.
    pub fn mapped(&self) -> bool {
        matches!(self.source, Source::Mapped(..))
    }
}

impl fmt::Debug for Hit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hit")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("origin", &self.origin)
            .field("mapped", &self.mapped())
            .finish()
    }
}

/// A glyph the process inserted that its strike's file lacks.
struct Inserted {
    width: u32,
    height: u32,
    origin: [i32; 2],
    coverage: Arc<[u8]>,
}

impl Inserted {
    fn hit(&self) -> Hit {
        Hit {
            width: self.width,
            height: self.height,
            origin: self.origin,
            source: Source::Inserted(self.coverage.clone()),
        }
    }

    /// The bytes it takes in a strike file.
    fn cost(&self) -> usize {
        ENTRY + self.coverage.len()
    }
}

/// A strike in use: its file's mapping and the glyphs inserted since.
struct Strike {
    path: PathBuf,
    mapped: Option<Arc<Mapped>>,
    /// The file last examined at `path`, valid or not.
    seen: Option<Stamp>,
    /// The frame of the last `stat` after a miss.
    checked: u64,
    /// The inserted glyphs the mapping lacks, by [`Entry::order`].
    inserted: BTreeMap<u32, Inserted>,
    /// Their cost in a strike file.
    inserted_bytes: usize,
    /// When the process last tried to publish the strike.
    attempted: Option<Duration>,
    /// When the process last tried to refresh its file's modification
    /// time, or published it.
    touched: Option<Duration>,
    /// When a lookup or insertion last used it.
    used: Duration,
}

impl Strike {
    /// The strike of `key` in `dir`, its file mapped when valid. O(g) for
    /// the file's g entries.
    fn new(dir: &Path, key: &StrikeKey, frame: u64, now: Duration) -> Strike {
        let mut strike = Strike {
            path: dir.join(key.name()),
            mapped: None,
            seen: None,
            checked: frame,
            inserted: BTreeMap::new(),
            inserted_bytes: 0,
            attempted: None,
            touched: None,
            used: now,
        };
        strike.refresh(key);
        strike
    }

    /// `glyph` at `phase` in the mapping, else among the inserted glyphs.
    /// O(log g + log i) for g entries and i inserted glyphs.
    fn find(&self, glyph: u16, phase: u8) -> Option<Hit> {
        if let Some(mapped) = &self.mapped {
            if let Some(entry) = mapped.table.find(glyph, phase) {
                return Some(Hit {
                    width: entry.width,
                    height: entry.height,
                    origin: entry.origin,
                    source: Source::Mapped(mapped.clone(), entry.start),
                });
            }
        }
        self.inserted
            .get(&Entry::order(glyph, phase))
            .map(Inserted::hit)
    }

    /// The bytes a file of the mapping's entries and the inserted glyphs
    /// would take.
    fn size(&self) -> usize {
        let mapped = self.mapped.as_ref().map_or(HEADER, |m| m.table.compact);
        mapped + self.inserted_bytes
    }

    /// `lstat`s the file and, when another one lies there now, maps it if
    /// it is valid and drops the inserted glyphs it holds; a missing or
    /// malformed file leaves the mapping as it was, since its entries are
    /// the strike's still, and one that could not be opened is examined
    /// again at the next refresh. A file of the mapping's device and inode
    /// is the file mapped, whose mapping keeps its inode from reuse, and
    /// is not mapped again for a new modification time, which processes
    /// using the strike refresh ([`Strike::touch`]). O(g + i log g) for g
    /// entries and i inserted glyphs, when a file is mapped.
    fn refresh(&mut self, key: &StrikeKey) {
        let Ok(meta) = fs::symlink_metadata(&self.path) else {
            self.seen = None;
            return;
        };
        let stamp = Stamp::of(&meta);
        if self.seen == Some(stamp) {
            return;
        }
        if self
            .mapped
            .as_ref()
            .is_some_and(|mapped| mapped.stamp.same_file(&stamp))
        {
            self.seen = Some(stamp);
            return;
        }
        let length = meta.len() as usize;
        if !meta.is_file() || !(HEADER..=MAX_STRIKE).contains(&length) {
            self.seen = Some(stamp);
            return;
        }
        if let Ok((mapped, opened)) = Mapped::open(&self.path, key) {
            self.seen = Some(opened);
            if let Some(mapped) = mapped {
                self.map(mapped);
            }
        }
    }

    /// Takes `mapped` as the strike's mapping and drops the inserted
    /// glyphs it holds. O(i log g) for i inserted glyphs and g entries.
    fn map(&mut self, mapped: Mapped) {
        let mut dropped = 0;
        self.inserted.retain(|&order, glyph| {
            let held = mapped
                .table
                .find((order >> 8) as u16, order as u8)
                .is_some();
            if held {
                dropped += glyph.cost();
            }
            !held
        });
        self.inserted_bytes -= dropped;
        self.mapped = Some(Arc::new(mapped));
    }

    /// Refreshes the modification time of the strike's file ([`touch`]),
    /// when the process maps one and has not refreshed or published it
    /// for [`INTERVAL`], so the directory limit, which deletes the oldest
    /// first, keeps the strikes in use. A failed refresh waits as long.
    fn touch(&mut self, now: Duration) {
        let due = self
            .touched
            .is_none_or(|at| now.saturating_sub(at) >= INTERVAL);
        if self.mapped.is_some() && due {
            self.touched = Some(now);
            let _ = touch(&self.path);
        }
    }

    /// Drops the mapping and the inserted glyphs, the file to be examined
    /// again when the strike is next used. O(i) for i inserted glyphs.
    fn release(&mut self) {
        self.mapped = None;
        self.seen = None;
        self.inserted.clear();
        self.inserted_bytes = 0;
    }

    /// Writes the union of the strike's freshest file and its inserted
    /// glyphs, those that fit [`MAX_STRIKE`] in order, as a new file in
    /// `dir` renamed over the old, when at least [`PUBLISH_GLYPHS`] are
    /// missing from that file; whether it wrote. O(g + i log(g + i) + c +
    /// e + f log f) for g entries, i inserted glyphs, c coverage bytes, e
    /// directory entries, and f of them the cache's files.
    fn publish(&mut self, dir: &Path, key: &StrikeKey) -> bool {
        self.refresh(key);
        if self.inserted.len() < PUBLISH_GLYPHS {
            return false;
        }
        let mapped = self.mapped.clone();
        let entries = mapped.as_ref().map_or(&[][..], |m| &m.table.entries[..]);
        let mut size = HEADER + entries.iter().map(|e| ENTRY + e.len()).sum::<usize>();
        let mut chosen = Vec::new();
        for (&order, glyph) in &self.inserted {
            if size + glyph.cost() <= MAX_STRIKE {
                size += glyph.cost();
                chosen.push(order);
            }
        }
        if chosen.is_empty() {
            return false;
        }
        let bytes = mapped.as_ref().map_or(&[][..], |mapped| mapped.bytes());
        let mut glyphs = Vec::with_capacity(entries.len() + chosen.len());
        let (mut old, mut new) = (entries.iter().peekable(), chosen.iter().peekable());
        loop {
            let take_old = match (old.peek(), new.peek()) {
                (Some(entry), Some(&&order)) => Entry::order(entry.glyph, entry.phase) < order,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_old {
                // Validation placed the entry within the mapping's length.
                let entry = old.next().expect("peeked");
                glyphs.push(Written {
                    entry: *entry,
                    coverage: &bytes[entry.start..entry.start + entry.len()],
                });
            } else {
                let order = *new.next().expect("peeked");
                let glyph = &self.inserted[&order];
                glyphs.push(Written {
                    entry: Entry {
                        glyph: (order >> 8) as u16,
                        phase: order as u8,
                        width: glyph.width,
                        height: glyph.height,
                        origin: glyph.origin,
                        start: 0,
                    },
                    coverage: &glyph.coverage,
                });
            }
        }
        let data = strike::encode(key, &glyphs);
        drop(glyphs);
        // The file read back as a reader reads it, which also gives its
        // table.
        let Some(table) = strike::validate(&data, key) else {
            debug_assert!(false, "a strike written is valid");
            return false;
        };
        let Ok((mapping, stamp)) = write(dir, &self.path, &key.name(), &data) else {
            return false;
        };
        for order in chosen {
            if let Some(glyph) = self.inserted.remove(&order) {
                self.inserted_bytes -= glyph.cost();
            }
        }
        self.mapped = Some(Arc::new(Mapped {
            mapping,
            table,
            stamp,
        }));
        self.seen = Some(stamp);
        true
    }
}

/// Writes `data` to a new file in `dir`, unique to the process and the
/// write, maps it, and renames it over `path`, after making room for it
/// ([`make_room`]); the mapping and the file's stamp. O(n + e + f log f)
/// for n bytes, e directory entries, and f of them the cache's files.
fn write(dir: &Path, path: &Path, name: &str, data: &[u8]) -> io::Result<(Mapping, Stamp)> {
    make_room(dir, name, data.len() as u64)?;
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let mut opened = None;
    // A name another process took, such as one of the same number in
    // another PID namespace, is passed over for the next.
    for _ in 0..16 {
        let temporary = dir.join(format!(
            ".{name}.{}.{}.tmp",
            std::process::id(),
            WRITES.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temporary)
        {
            Ok(file) => {
                opened = Some((file, temporary));
                break;
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    let Some((mut file, temporary)) = opened else {
        return Err(io::Error::from(io::ErrorKind::AlreadyExists));
    };
    let written = (|| {
        file.write_all(data)?;
        let stamp = Stamp::of(&file.metadata()?);
        let mapping = Mapping::shared(&file, data.len())?;
        fs::rename(&temporary, path)?;
        Ok((mapping, stamp))
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    written
}

/// Sets the modification time of the file at `path` to now, from the
/// system's clock, when it is a regular file of [`HEADER`] to
/// [`MAX_STRIKE`] bytes, as a reader maps: `lstat`ed, then opened
/// read-only, without following a link or waiting on a FIFO, as a strike
/// is for mapping, checked again through its descriptor, and changed
/// through it (`futimens`), which the file's owner may do whatever the
/// descriptor's access mode; its contents are left alone. Whichever such
/// file lies at `path` is refreshed: the one a reader maps, or one a
/// publisher renamed over it since, which holds the strike's entries too;
/// a malformed one, which no publisher writes, is refreshed as well and
/// stays until a publisher replaces it. O(1) plus the kernel's work.
fn touch(path: &Path) -> io::Result<()> {
    let flags = OPEN_FLAGS.ok_or(io::ErrorKind::Unsupported)?;
    let mappable = |meta: &Metadata| {
        meta.is_file() && (HEADER as u64..=MAX_STRIKE as u64).contains(&meta.len())
    };
    if !mappable(&fs::symlink_metadata(path)?) {
        return Ok(());
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(path)?;
    if !mappable(&file.metadata()?) {
        return Ok(());
    }
    file.set_modified(SystemTime::now())
}

/// Whether `name` is one the cache writes: a strike's 16 lowercase
/// hexadecimal digits, or a temporary `.<strike>.<process>.<write>.tmp`.
/// O(n) for n bytes of the name.
fn ours(name: &[u8]) -> bool {
    let strike = |part: &[u8]| {
        part.len() == 16
            && part
                .iter()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    };
    let number = |part: &[u8]| !part.is_empty() && part.iter().all(u8::is_ascii_digit);
    if strike(name) {
        return true;
    }
    let Some(inner) = name
        .strip_prefix(b".")
        .and_then(|rest| rest.strip_suffix(b".tmp"))
    else {
        return false;
    };
    let mut parts = inner.split(|&byte| byte == b'.');
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(name), Some(process), Some(write), None)
            if strike(name) && number(process) && number(write)
    )
}

/// The cache's regular file `entry`, other than the strike `replacing`:
/// its modification time, path, and length. O(name length) plus the
/// kernel's work.
fn cache_file(entry: &fs::DirEntry, replacing: &str) -> Option<(i64, PathBuf, u64)> {
    let name = entry.file_name();
    if !ours(name.as_bytes()) || name == replacing {
        return None;
    }
    // A file deleted since the listing is passed over.
    let meta = entry.metadata().ok()?;
    meta.is_file()
        .then(|| (Stamp::of(&meta).mtime, entry.path(), meta.len()))
}

/// Deletes the cache's files in `dir` other than the strike `replacing`,
/// oldest modification time first, which a strike's use refreshes
/// ([`touch`]), until they and `adding` more bytes take at most
/// [`MAX_DIRECTORY`]; files of other names are neither counted nor
/// deleted, and the cache's are listed only when they pass the limit. O(e + f log f) for e directory entries
/// and f of them the cache's files.
fn make_room(dir: &Path, replacing: &str, adding: u64) -> io::Result<()> {
    let limit = u128::from(MAX_DIRECTORY);
    // Exact sums: a sparse file may claim nearly 2⁶³ bytes.
    let mut total = u128::from(adding);
    for entry in fs::read_dir(dir)? {
        if let Some((_, _, length)) = cache_file(&entry?, replacing) {
            total += u128::from(length);
        }
    }
    if total <= limit {
        return Ok(());
    }
    let mut files = Vec::new();
    let mut total = u128::from(adding);
    for entry in fs::read_dir(dir)? {
        if let Some(file) = cache_file(&entry?, replacing) {
            total += u128::from(file.2);
            files.push(file);
        }
    }
    files.sort_unstable();
    for (_, path, length) in files {
        if total <= limit {
            break;
        }
        match fs::remove_file(&path) {
            Ok(()) => total -= u128::from(length),
            Err(error) if error.kind() == io::ErrorKind::NotFound => total -= u128::from(length),
            Err(_) => {}
        }
    }
    Ok(())
}

/// A glyph atlas key's strike, glyph, and phase, with its face file;
/// `None` for another key, a phase past the 16 the atlas uses, or a glyph
/// whose `EBDT` strike replaces outlines, which strikes do not hold. O(a)
/// for a variation axes.
fn split(file: &FaceFile, key: &Key) -> Option<(StrikeKey, u16, u8)> {
    let Key::Glyph {
        instance,
        glyph,
        size,
        phase,
        fit,
        embedded,
    } = key
    else {
        return None;
    };
    if *phase >= 16 || *embedded {
        return None;
    }
    let strike = StrikeKey {
        file: *file,
        coords: strike::coordinates(instance.coords()),
        size: *size,
        fit: *fit,
    };
    Some((strike, *glyph, *phase))
}

/// The strikes of one directory that a process uses, with the glyphs it
/// inserted; see the [module](self).
pub struct SharedCache {
    dir: PathBuf,
    /// The strikes in use, by a hash of their keys under a seed of the
    /// cache's own (`crate::lookup`). A key's fields fold into one word
    /// ([`StrikeKey`]'s `Hash`), so keys can share a hash past the seed only
    /// where a word does, which their coordinates' fixed-seed hash would
    /// have to be found for.
    strikes: HashMap<StrikeKey, Strike, Seed>,
    frame: u64,
    now: Duration,
}

impl fmt::Debug for SharedCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedCache")
            .field("dir", &self.dir)
            .field("strikes", &self.strikes.len())
            .field("frame", &self.frame)
            .finish_non_exhaustive()
    }
}

impl SharedCache {
    /// `$XDG_RUNTIME_DIR/<app>/faetype/strikes-v<FORMAT>/`, with `app`
    /// from the caller; `None` when `$XDG_RUNTIME_DIR` is unset, relative,
    /// or not a directory, which leaves the cache closed. O(variable
    /// length) plus the kernel's work.
    pub fn directory(app: &str) -> Option<PathBuf> {
        let runtime = PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR")?);
        (runtime.is_absolute() && runtime.is_dir()).then(|| {
            runtime
                .join(app)
                .join("faetype")
                .join(format!("strikes-v{FORMAT}"))
        })
    }

    /// The cache of the strike files in `dir`, created with its missing
    /// parents at mode 0700; an error when it is not a directory, grants
    /// its group or others any access, or lies on an architecture whose
    /// open flags the cache does not know. Opens no file. O(path length)
    /// plus the kernel's work.
    pub fn open(dir: &Path) -> io::Result<SharedCache> {
        if OPEN_FLAGS.is_none() {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        }
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        let meta = fs::metadata(dir)?;
        if !meta.is_dir() {
            return Err(io::Error::from(io::ErrorKind::NotADirectory));
        }
        if meta.mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the strike directory grants other users access",
            ));
        }
        Ok(SharedCache {
            dir: dir.to_path_buf(),
            strikes: HashMap::default(),
            frame: 0,
            now: Duration::ZERO,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Starts a frame at `now` on the caller's monotonic clock, from any
    /// fixed start: each strike's file may be `stat`ed once more after a
    /// miss, and [`SharedCache::publish`] measures [`INTERVAL`] by it.
    pub fn begin_frame(&mut self, now: Duration) {
        self.frame += 1;
        self.now = now;
    }

    /// The strike of `key`, opened on first use and marked used now.
    /// O(1) expected, plus O(g) for its file's g entries on first use.
    fn strike(&mut self, key: StrikeKey) -> &mut Strike {
        let (dir, frame, now) = (&self.dir, self.frame, self.now);
        let strike = self
            .strikes
            .entry(key)
            .or_insert_with(|| Strike::new(dir, &key, frame, now));
        strike.used = now;
        strike
    }

    /// The coverage of the glyph atlas key `key`, whose face was read from
    /// `file`: in its strike's mapping, else among the glyphs inserted;
    /// after a miss, the strike's file is `stat`ed once per frame and a
    /// replaced one mapped and searched. `None` for a miss, for keys other
    /// than glyphs, and for glyph keys whose `EBDT` strike replaces
    /// outlines. O(a + log g + log i) for a variation axes, g
    /// entries, and i inserted glyphs, plus O(g + i log g) when a file is
    /// mapped.
    pub fn find(&mut self, file: &FaceFile, key: &Key) -> Option<Hit> {
        let (strike_key, glyph, phase) = split(file, key)?;
        let frame = self.frame;
        let strike = self.strike(strike_key);
        if let Some(hit) = strike.find(glyph, phase) {
            return Some(hit);
        }
        if strike.checked == frame {
            return None;
        }
        strike.checked = frame;
        strike.refresh(&strike_key);
        strike.find(glyph, phase)
    }

    /// Keeps the coverage this process rasterised for the glyph atlas key
    /// `key`, whose face was read from `file`, to publish it: `width ×
    /// height` bytes, `origin` pixels from the pen's whole pixel, as the
    /// atlas's slot takes them. The hit of the glyph, the one already
    /// mapped or inserted if any; `None` for a key other than a glyph's, or
    /// one whose `EBDT` strike replaces outlines, sides past
    /// [`crate::atlas::MAX_ENTRY`] or coverage not of their size, or a
    /// strike whose file and inserted glyphs would pass [`MAX_STRIKE`].
    /// O(a + c + log g + log i) for a variation axes, c coverage bytes, g
    /// entries, and i inserted glyphs, plus O(g) when the strike is first
    /// used and its file mapped.
    pub fn insert(
        &mut self,
        file: &FaceFile,
        key: &Key,
        width: u32,
        height: u32,
        origin: [i32; 2],
        coverage: &[u8],
    ) -> Option<Hit> {
        let (strike_key, glyph, phase) = split(file, key)?;
        if !strike::storable(width, height, origin)
            || coverage.len() != width as usize * height as usize
        {
            return None;
        }
        let strike = self.strike(strike_key);
        if let Some(hit) = strike.find(glyph, phase) {
            return Some(hit);
        }
        if strike.size() + ENTRY + coverage.len() > MAX_STRIKE {
            return None;
        }
        let inserted = Inserted {
            width,
            height,
            origin,
            coverage: coverage.into(),
        };
        let hit = inserted.hit();
        strike.inserted_bytes += inserted.cost();
        strike.inserted.insert(Entry::order(glyph, phase), inserted);
        Some(hit)
    }

    /// Publishes each strike that holds at least [`PUBLISH_GLYPHS`]
    /// inserted glyphs its freshest file lacks and that the process has
    /// not tried to publish for [`INTERVAL`]; refreshes the modification
    /// time of the file of each strike used within [`INTERVAL`] whose file
    /// the process maps and has not refreshed or written for [`INTERVAL`];
    /// then closes the strikes not used for [`INTERVAL`], their mappings
    /// and unpublished glyphs dropped, each forgotten once [`INTERVAL`] has
    /// passed since its last try and its last refresh, so reopening it
    /// cannot publish or refresh sooner; the strikes written. A publisher
    /// that would pass [`MAX_DIRECTORY`] first deletes the directory's
    /// strikes of the oldest modification time, those least recently
    /// used. A failed write leaves the glyphs for the next try, unless the
    /// strike is closed first. O(s + i) for s strikes and i glyphs
    /// dropped, plus the kernel's work per refresh, plus, per strike due,
    /// O(g + i log(g + i) + c + e + f log f) for its g entries, i inserted
    /// glyphs, and c coverage bytes, and the directory's e entries, f of
    /// them the cache's files.
    pub fn publish(&mut self) -> usize {
        let (dir, now) = (&self.dir, self.now);
        let mut written = 0;
        self.strikes.retain(|key, strike| {
            let due = strike.inserted.len() >= PUBLISH_GLYPHS
                && strike
                    .attempted
                    .is_none_or(|at| now.saturating_sub(at) >= INTERVAL);
            if due {
                strike.attempted = Some(now);
                if strike.publish(dir, key) {
                    // The new file's modification time is now.
                    strike.touched = Some(now);
                    written += 1;
                }
            }
            if now.saturating_sub(strike.used) < INTERVAL {
                strike.touch(now);
                return true;
            }
            strike.release();
            [strike.attempted, strike.touched]
                .into_iter()
                .flatten()
                .any(|at| now.saturating_sub(at) < INTERVAL)
        });
        written
    }

    /// Publishes, at exit, each strike that holds at least
    /// [`PUBLISH_GLYPHS`] inserted glyphs its freshest file lacks, however
    /// recently it was published; the strikes written. O(as for
    /// [`SharedCache::publish`]).
    pub fn close(mut self) -> usize {
        let dir = &self.dir;
        self.strikes
            .iter_mut()
            .filter(|(_, strike)| strike.inserted.len() >= PUBLISH_GLYPHS)
            .map(|(key, strike)| usize::from(strike.publish(dir, key)))
            .sum()
    }
}

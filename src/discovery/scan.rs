//! The font directory walk and rescan (`docs/design.md`, Discovery,
//! Rescan).
//!
//! The walk descends each root recursively, as Fontconfig scans a `<dir>`:
//! entries whose names start with `.` are skipped, symbolic links are
//! followed, and a directory reached twice, through a link or as a second
//! root inside a first, is walked once. A directory whose modification
//! time matches the previous [`Index`] keeps its listed entries, since
//! adding, removing, or renaming an entry changes it; every file is
//! checked by size and modification time, since a file overwritten in
//! place leaves its directory's time alone, and only new or changed files
//! are read.
//!
//! Timestamps are coarse: a file added in the clock tick its directory
//! was listed in leaves the directory's time unchanged, and a file written
//! twice in one tick keeps its time. So a directory or file modified within
//! [`RACY`] of the walk is stored with the time [`UNVERIFIED`], which no
//! later time equals, and the next walk lists or reads it again.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use super::record::{self, Builder, FaceRecord, FileError, Records, Span};

/// The most faces an index holds, and the most coverage pages of all its
/// faces together: far above any system's fonts, they bound the memory a
/// directory of hostile collections, or a hostile cache file, can take.
pub const MAX_INDEX_FACES: usize = 1 << 16;
pub const MAX_INDEX_PAGES: usize = 1 << 22;

/// The faces and coverage pages an index holds so far.
#[derive(Default)]
pub(crate) struct Totals {
    faces: usize,
    pages: usize,
}

impl Totals {
    /// Whether `face` fits within [`MAX_INDEX_FACES`] and
    /// [`MAX_INDEX_PAGES`], counting it when it does. O(1).
    pub fn fits(&mut self, face: &FaceRecord) -> bool {
        let pages = self.pages + face.coverage().page_count();
        if self.faces >= MAX_INDEX_FACES || pages > MAX_INDEX_PAGES {
            return false;
        }
        self.faces += 1;
        self.pages = pages;
        true
    }
}

/// What a directory entry was when its directory was listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Directory,
    File,
    Other,
}

/// A directory's entries in name order: their names one after another in
/// one buffer, and where each entry's name ends with its kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entries {
    names: Vec<u8>,
    ends: Vec<(u32, Kind)>,
}

impl Entries {
    /// The entries of `names`, one after another, and `ends`, where each
    /// entry's name ends in them with its kind; `None` when an end is
    /// before the last or past the names, or the last is not their end.
    /// O(e) for e entries.
    pub fn from_parts(names: Vec<u8>, ends: Vec<(u32, Kind)>) -> Option<Entries> {
        let mut last = 0;
        for &(end, _) in &ends {
            if end < last || end as usize > names.len() {
                return None;
            }
            last = end;
        }
        (last as usize == names.len()).then_some(Entries { names, ends })
    }

    /// Adds an entry after the others. O(name length) amortised.
    pub fn push(&mut self, name: &OsStr, kind: Kind) {
        self.names.extend_from_slice(name.as_bytes());
        self.ends.push((self.names.len() as u32, kind));
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// The names one after another.
    pub fn names(&self) -> &[u8] {
        &self.names
    }

    /// Each entry's name and kind, in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&OsStr, Kind)> {
        let starts = std::iter::once(0).chain(self.ends.iter().map(|&(end, _)| end));
        starts.zip(&self.ends).map(|(start, &(end, kind))| {
            (
                OsStr::from_bytes(&self.names[start as usize..end as usize]),
                kind,
            )
        })
    }
}

/// A walked directory: its modification time and its entries, sorted by
/// name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Directory {
    pub path: PathBuf,
    pub mtime: i64,
    pub entries: Entries,
}

/// A walked file, a font or not: its path in `records`, which its faces'
/// records share, its size and time, and where its faces start in its
/// index's faces and how many it has.
#[derive(Clone, Debug)]
pub(crate) struct FileEntry {
    pub records: Arc<Records>,
    pub path_at: Span,
    pub size: u64,
    pub mtime: i64,
    pub first_face: u32,
    pub faces: u32,
}

impl FileEntry {
    pub fn path(&self) -> &Path {
        Path::new(OsStr::from_bytes(self.records.bytes(self.path_at)))
    }

    /// Where its faces lie in its index's faces.
    pub fn face_range(&self) -> std::ops::Range<usize> {
        self.first_face as usize..(self.first_face + self.faces) as usize
    }
}

/// Files are equal by their paths, sizes, times, and faces' places.
impl PartialEq for FileEntry {
    fn eq(&self, other: &FileEntry) -> bool {
        self.path() == other.path()
            && self.size == other.size
            && self.mtime == other.mtime
            && self.face_range() == other.face_range()
    }
}

/// The walked directories and files, in walk order, and the records of the
/// files' faces, file by file.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Index {
    pub directories: Vec<Directory>,
    pub files: Vec<FileEntry>,
    pub faces: Vec<FaceRecord>,
}

/// What a walk did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    /// Directories walked, and those of them listed because they were new
    /// or their modification time changed.
    pub directories: usize,
    pub listed: usize,
    /// Files walked, those read because they were new or changed, and
    /// those whose records the previous index gave.
    pub files: usize,
    pub read: usize,
    pub reused: usize,
    /// Files read that are not fonts, and files past
    /// [`MAX_FILE`](super::MAX_FILE), which are not read.
    pub not_fonts: usize,
    /// Faces of font files that could not be recorded, past a file's
    /// limits, or past [`MAX_INDEX_FACES`] or [`MAX_INDEX_PAGES`].
    pub failed_faces: usize,
    /// Files or directories that could not be read; tried again next walk.
    pub unreadable: usize,
    /// Files and directories a `<selectfont>` glob rejects.
    pub rejected: usize,
}

/// How close to the walk a modification time must be for the walk not to
/// trust it: 2 s, FAT's timestamp granularity.
pub(crate) const RACY: i64 = 2_000_000_000;

/// The stored time of a directory or file modified within [`RACY`] of
/// its walk.
pub(crate) const UNVERIFIED: i64 = i64::MIN;

/// `meta`'s modification time in nanoseconds since the Unix epoch,
/// saturating.
pub(crate) fn mtime(meta: &fs::Metadata) -> i64 {
    let nanos = i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec());
    i64::try_from(nanos).unwrap_or(if nanos < 0 { i64::MIN } else { i64::MAX })
}

/// The entries of `dir`, sorted by name, without those starting with `.`;
/// a link takes the kind of what it points to. O(e log e) for e entries.
fn list(dir: &Path) -> Option<Entries> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).ok()? {
        let Ok(entry) = entry else {
            continue;
        };
        let name = entry.file_name();
        if name.as_encoded_bytes().first() == Some(&b'.') {
            continue;
        }
        let kind = match entry.file_type() {
            Ok(kind) if kind.is_symlink() => match fs::metadata(entry.path()) {
                Ok(meta) if meta.is_dir() => Kind::Directory,
                Ok(meta) if meta.is_file() => Kind::File,
                _ => Kind::Other,
            },
            Ok(kind) if kind.is_dir() => Kind::Directory,
            Ok(kind) if kind.is_file() => Kind::File,
            _ => Kind::Other,
        };
        entries.push((name, kind));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Entries::default();
    for (name, kind) in &entries {
        out.push(name, *kind);
    }
    Some(out)
}

/// The previous index's directories or files, each taken at most once: in
/// walk order while the walk meets them in that order, as it does when
/// nothing changed, and by path from the first one it does not.
struct Previous<T> {
    ordered: std::iter::Peekable<std::vec::IntoIter<T>>,
    by_path: Option<HashMap<PathBuf, T>>,
    path_of: fn(&T) -> &Path,
}

impl<T> Previous<T> {
    fn new(items: Vec<T>, path_of: fn(&T) -> &Path) -> Previous<T> {
        Previous {
            ordered: items.into_iter().peekable(),
            by_path: None,
            path_of,
        }
    }

    /// The next item in walk order, when the walk still meets them in
    /// order and `is_next` holds for its path. O(1) plus `is_next`.
    fn next_if(&mut self, is_next: impl FnOnce(&Path) -> bool) -> Option<T> {
        if self.by_path.is_some() {
            return None;
        }
        let path_of = self.path_of;
        self.ordered.next_if(|item| is_next(path_of(item)))
    }

    /// The item at `path`, which paths equal component by component
    /// match: the next in walk order when its path has the same bytes,
    /// else found by path, the first miss filing the n items left by path
    /// in O(n × l) for paths of l bytes. O(l) expected.
    fn take(&mut self, path: &Path) -> Option<T> {
        if self.by_path.is_none() {
            if let Some(item) = self.next_if(|at| at.as_os_str() == path.as_os_str()) {
                return Some(item);
            }
            let path_of = self.path_of;
            let rest = self
                .ordered
                .by_ref()
                .map(|item| (path_of(&item).to_owned(), item));
            self.by_path = Some(rest.collect());
        }
        // An empty map hashes the path all the same.
        let by_path = self.by_path.as_mut().filter(|map| !map.is_empty())?;
        by_path.remove(path)
    }
}

/// Whether `path` is what `dir.join(name)` makes of a directory entry's
/// `name`, without building it. O(path length).
fn is_child(path: &Path, dir: &Path, name: &OsStr) -> bool {
    let (path, dir, name) = (
        path.as_os_str().as_encoded_bytes(),
        dir.as_os_str().as_encoded_bytes(),
        name.as_encoded_bytes(),
    );
    let separator = usize::from(dir.last().is_some_and(|&last| last != b'/'));
    path.len() == dir.len() + separator + name.len()
        && path.starts_with(dir)
        && path.ends_with(name)
        && (separator == 0 || path[dir.len()] == b'/')
}

/// A file the walk visits: the previous index's entry of it, which was
/// next in walk order and has its path, or its path and the previous
/// entry found by it.
enum Visit {
    Next(FileEntry),
    Path(PathBuf, Option<FileEntry>),
}

impl Visit {
    fn path(&self) -> &Path {
        match self {
            Visit::Next(file) => file.path(),
            Visit::Path(path, _) => path,
        }
    }

    fn old(&self) -> Option<&FileEntry> {
        match self {
            Visit::Next(file) => Some(file),
            Visit::Path(_, old) => old.as_ref(),
        }
    }
}

/// Walks `roots` against the previous index `old`, reading only new or
/// changed files and moving the entries of unchanged ones into the new
/// index; `accept` filters every file and directory below a root.
/// O(d + f) directory and file stats for d directories and f files, plus
/// O(e log e) per listed directory of e entries and the reads of new or
/// changed files; the previous index's entries are found in
/// O(path length) each, as [`Previous`] finds them.
pub(crate) fn walk(
    roots: &[PathBuf],
    old: Index,
    accept: &dyn Fn(&Path) -> bool,
) -> (Index, WalkStats) {
    let mut index = Index {
        directories: Vec::with_capacity(old.directories.len()),
        files: Vec::with_capacity(old.files.len()),
        faces: Vec::with_capacity(old.faces.len()),
    };
    let mut old_directories = Previous::new(old.directories, |dir| &dir.path);
    let mut old_files = Previous::new(old.files, FileEntry::path);
    let old_faces = old.faces;
    let mut stats = WalkStats::default();
    let mut visited = HashSet::new();
    let mut builder = Builder::default();
    let mut totals = Totals::default();
    let now = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_nanos()).unwrap_or(i64::MAX)
        });
    let settled = |mtime: i64| {
        if mtime > now.saturating_sub(RACY) {
            UNVERIFIED
        } else {
            mtime
        }
    };
    for root in roots {
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            let Ok(meta) = fs::metadata(&dir) else {
                continue;
            };
            if !meta.is_dir() {
                continue;
            }
            // The device and inode name the directory however it is
            // reached, through links and bind mounts alike.
            if !visited.insert((meta.dev(), meta.ino())) {
                continue;
            }
            let mtime = mtime(&meta);
            let entries = match old_directories.take(&dir) {
                Some(old) if old.mtime == mtime => old.entries,
                _ => match list(&dir) {
                    Some(entries) => {
                        stats.listed += 1;
                        entries
                    }
                    None => {
                        stats.unreadable += 1;
                        continue;
                    }
                },
            };
            stats.directories += 1;
            let mut subdirectories = Vec::new();
            for (name, kind) in entries.iter() {
                let visit = match kind {
                    Kind::Other => continue,
                    Kind::Directory => {
                        let path = dir.join(name);
                        if accept(&path) {
                            subdirectories.push(path);
                        } else {
                            stats.rejected += 1;
                        }
                        continue;
                    }
                    Kind::File => match old_files.next_if(|path| is_child(path, &dir, name)) {
                        Some(old) => Visit::Next(old),
                        None => {
                            let path = dir.join(name);
                            let old = old_files.take(&path);
                            Visit::Path(path, old)
                        }
                    },
                };
                if !accept(visit.path()) {
                    stats.rejected += 1;
                    continue;
                }
                let Some((mut file, read)) = visit_file(visit, &mut builder, &mut stats) else {
                    continue;
                };
                file.mtime = settled(file.mtime);
                let faces = match &read {
                    Some(faces) => faces.as_slice(),
                    None => old_faces.get(file.face_range()).unwrap_or_default(),
                };
                file.first_face = index.faces.len() as u32;
                for face in faces {
                    if totals.fits(face) {
                        index.faces.push(face.clone());
                    } else {
                        stats.failed_faces += 1;
                    }
                }
                file.faces = index.faces.len() as u32 - file.first_face;
                index.files.push(file);
            }
            // Popped in name order, each subtree before the next.
            stack.extend(subdirectories.into_iter().rev());
            index.directories.push(Directory {
                path: dir,
                mtime: settled(mtime),
                entries,
            });
        }
    }
    (index, stats)
}

/// The entry of the file `visit` names, with its faces when read: its
/// previous entry, moved, without, when its size and modification time
/// are unchanged, so that its faces are the previous index's; else its
/// faces read anew. `None` when it cannot be read. O(as for
/// [`record::read_file`]) when read.
fn visit_file(
    visit: Visit,
    builder: &mut Builder,
    stats: &mut WalkStats,
) -> Option<(FileEntry, Option<Vec<FaceRecord>>)> {
    let Ok(meta) = fs::metadata(visit.path()) else {
        stats.unreadable += 1;
        return None;
    };
    if !meta.is_file() {
        return None;
    }
    stats.files += 1;
    let (size, mtime) = (meta.len(), mtime(&meta));
    if visit
        .old()
        .is_some_and(|file| file.size == size && file.mtime == mtime)
    {
        stats.reused += 1;
        let old = match visit {
            Visit::Next(file) => Some(file),
            Visit::Path(_, old) => old,
        };
        return old.map(|file| (file, None));
    }
    let path = match &visit {
        Visit::Next(file) => file.path(),
        Visit::Path(path, _) => path,
    };
    stats.read += 1;
    let mut records = Records::default();
    let path_at = records.push_bytes(path.as_os_str().as_bytes());
    let read = record::read_file(path, size, mtime, &mut records, path_at, builder);
    let records = Arc::new(records);
    let faces = match read {
        Ok(read) => {
            stats.failed_faces += read.failed;
            read.share(Arc::clone(&records)).faces
        }
        Err(FileError::NotFont | FileError::TooLarge) => {
            stats.not_fonts += 1;
            Vec::new()
        }
        Err(FileError::Io) => {
            stats.unreadable += 1;
            return None;
        }
    };
    let file = FileEntry {
        records,
        path_at,
        size,
        mtime,
        first_face: 0,
        faces: 0,
    };
    Some((file, Some(faces)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes `join` makes, not paths equal component by component,
    /// which the walk finds by path instead.
    #[test]
    fn finds_a_child_path_as_join_makes_it() {
        for dir in ["/fonts", "/fonts/", "/", "fonts", ""] {
            let dir = Path::new(dir);
            let name = OsStr::new("a.ttf");
            assert!(is_child(&dir.join(name), dir, name), "{dir:?}");
            for other in [
                "/fonts/b.ttf",
                "/fontsa.ttf",
                "/fonts//a.ttf",
                "/font/a.ttf",
                "a.ttf/",
            ] {
                let joined = dir.join(name);
                let same = other.as_bytes() == joined.as_os_str().as_encoded_bytes();
                assert_eq!(
                    is_child(Path::new(other), dir, name),
                    same,
                    "{dir:?} {other:?}"
                );
            }
        }
    }
}

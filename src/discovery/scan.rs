//! The font directory walk and rescan (`docs/design.md`, Discovery,
//! Rescan).
//!
//! The walk descends each root recursively, as Fontconfig scans a `<dir>`:
//! entries whose names start with `.` are skipped, symbolic links are
//! followed, and a directory reached twice, through a link or as a second
//! root inside a first, is walked once. A directory whose modification
//! time matches the previous [`Index`] keeps its listed entries, since
//! adding, removing, or renaming an entry changes it, but every link among
//! them is followed again, since what it points to can appear, go, or turn
//! from a file into a directory without a change of the link's directory;
//! every file is checked by size and modification time, since a file
//! overwritten in place leaves its directory's time alone, and only new or
//! changed files are read. Directories and files are told apart by their
//! status-change times too, which the kernel moves with every change and no
//! call sets, since a package store gives every one the same modification
//! time.
//!
//! A file system image of such a store, such as the erofs image a composefs
//! OSTree deployment mounts, gives that constant for the status-change time
//! as well ([`is_constant`]). Neither time then tells of a change, nor does
//! an inode number, which is a place in the image that another entry can
//! take, and which overlayfs need not keep between mounts. So such a
//! directory is listed at every walk, and its entries compared; a file
//! replaced there by one of its name and size is not seen to change.
//!
//! Timestamps are coarse: a file added in the clock tick its directory
//! was listed in leaves the directory's time unchanged, and a file written
//! twice in one tick keeps its time. So a directory or file modified within
//! [`RACY`] of the walk, or after it, is listed or read whatever time the
//! previous index stores for it, as after the clock was set back, and is
//! stored with the time [`UNVERIFIED`], which no later time equals, so that
//! the next walk lists or reads it again.
//!
//! A file whose stat succeeds but whose read is refused for want of
//! permission is indexed as unreadable, with no faces; a walk reads it
//! again only once it changes, as it does any other file, and a change of
//! its permissions or owner moves its status-change time. One whose read
//! fails otherwise, through an I/O error or the process's limits, such as
//! on open files, is left out of the index, so the next walk reads it again.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io;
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

/// What a directory entry was when its directory was listed: a link itself,
/// not what it pointed to then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Directory,
    File,
    Link,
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

/// A walked directory: its modification and status-change times, and its
/// entries, sorted by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Directory {
    pub path: PathBuf,
    pub mtime: i64,
    pub ctime: i64,
    pub entries: Entries,
}

impl Directory {
    /// Whether `meta`, of the directory at its path, is of the directory it
    /// indexes, its entries as they were. O(1).
    pub fn matches(&self, meta: &fs::Metadata) -> bool {
        mtime(meta) == self.mtime && ctime(meta) == self.ctime
    }
}

/// A walked file, a font or not: its path in `records`, which its faces'
/// records share, its size, modification and status-change times, where its
/// faces start in its index's faces and how many it has, and whether its
/// read was refused, which leaves it no faces.
#[derive(Clone, Debug)]
pub(crate) struct FileEntry {
    pub records: Arc<Records>,
    pub path_at: Span,
    pub size: u64,
    pub mtime: i64,
    pub ctime: i64,
    pub first_face: u32,
    pub faces: u32,
    pub unreadable: bool,
}

impl FileEntry {
    pub fn path(&self) -> &Path {
        Path::new(OsStr::from_bytes(self.records.bytes(self.path_at)))
    }

    /// Whether `meta`, of its path, is of the file it indexes: a file of
    /// its size and times. O(1).
    pub fn matches(&self, meta: &fs::Metadata) -> bool {
        meta.is_file()
            && meta.len() == self.size
            && mtime(meta) == self.mtime
            && ctime(meta) == self.ctime
    }

    /// Where its faces lie in its index's faces.
    pub fn face_range(&self) -> std::ops::Range<usize> {
        self.first_face as usize..(self.first_face + self.faces) as usize
    }
}

/// Files are equal by their paths, sizes, times, faces' places, and
/// whether they could be read. O(l) for paths of l bytes.
impl PartialEq for FileEntry {
    fn eq(&self, other: &FileEntry) -> bool {
        self.path() == other.path()
            && self.size == other.size
            && self.mtime == other.mtime
            && self.ctime == other.ctime
            && self.face_range() == other.face_range()
            && self.unreadable == other.unreadable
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
    /// Directories walked, and those of them that were new or had changed,
    /// and so were listed.
    pub directories: usize,
    pub listed: usize,
    /// Files walked, those read because they were new or changed, refused
    /// reads included but not those that failed otherwise, which leave the
    /// index alone, and those whose records the previous index gave.
    pub files: usize,
    pub read: usize,
    pub reused: usize,
    /// Files read that are not fonts, and files past
    /// [`MAX_FILE`](super::MAX_FILE), which are not read.
    pub not_fonts: usize,
    /// Faces of font files that could not be recorded, past a file's
    /// limits, or past `MAX_INDEX_FACES` or `MAX_INDEX_PAGES`.
    pub failed_faces: usize,
    /// Files or directories that could not be read: a file whose read was
    /// refused is tried again once its size or status-change time changes,
    /// any other by the next walk.
    pub unreadable: usize,
    /// Links to nothing.
    pub dangling: usize,
    /// Files and directories a `<selectfont>` glob rejects.
    pub rejected: usize,
}

impl WalkStats {
    /// Counts an entry whose stat gives `error`.
    fn count(&mut self, error: &io::Error) {
        match error.kind() {
            io::ErrorKind::NotFound => self.dangling += 1,
            _ => self.unreadable += 1,
        }
    }
}

/// How close to the walk a modification time must be, or how far after
/// it, for the walk not to trust it: 2 s, FAT's timestamp granularity.
pub(crate) const RACY: i64 = 2_000_000_000;

/// The stored modification time of a directory or file modified within
/// [`RACY`] of its walk, or after it, or whose status changed then where its
/// read was refused.
pub(crate) const UNVERIFIED: i64 = i64::MIN;

/// `meta`'s modification time in nanoseconds since the Unix epoch,
/// saturating.
pub(crate) fn mtime(meta: &fs::Metadata) -> i64 {
    nanoseconds(meta.mtime(), meta.mtime_nsec())
}

/// `meta`'s status-change time in nanoseconds since the Unix epoch,
/// saturating.
pub(crate) fn ctime(meta: &fs::Metadata) -> i64 {
    #[cfg(test)]
    if tests::IN_IMAGE.get() {
        return 0;
    }
    nanoseconds(meta.ctime(), meta.ctime_nsec())
}

/// Whether a status-change time is the constant that an image of a package
/// store gives everything in it, and so says nothing of a change: at most
/// one second after the epoch, Nix's constant; OSTree's is the epoch.
fn is_constant(ctime: i64) -> bool {
    ctime <= 1_000_000_000
}

/// `seconds` and `nanos` since the Unix epoch in nanoseconds, saturating.
fn nanoseconds(seconds: i64, nanos: i64) -> i64 {
    // In 64 bits while the sum fits, as for any time of this era.
    let sum = seconds.checked_mul(1_000_000_000);
    if let Some(sum) = sum.and_then(|sum| sum.checked_add(nanos)) {
        return sum;
    }
    let sum = i128::from(seconds) * 1_000_000_000 + i128::from(nanos);
    i64::try_from(sum).unwrap_or(if sum < 0 { i64::MIN } else { i64::MAX })
}

/// The entries of `dir`, sorted by name, without those starting with `.`.
/// O(e log e) for e entries.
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
            Ok(kind) if kind.is_symlink() => Kind::Link,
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

/// How much of the previous index a walk keeps unchanged: its first
/// directories, files, and faces.
#[derive(Clone, Copy, Debug, Default)]
struct Prefix {
    directories: usize,
    files: usize,
    faces: usize,
}

/// Walks `roots` against the previous index `old`, reading only new or
/// changed files; `accept`, when given, filters every file and directory
/// below a root. While each directory and file the walk meets is the next
/// of `old`, unchanged and with a time a walk from nothing would keep, it
/// only counts them, and passes over one that `old` left out and the walk
/// still leaves out: a directory it cannot list, or a file or link it
/// rejects, cannot stat, or finds to be neither file nor directory; from
/// the first that is neither, it keeps that prefix of `old` and builds the
/// rest after it, moving the entries of unchanged ones in. O(d + f)
/// directory and file stats for d directories and f files, and as many for
/// the links among them, plus O(e log e) per listed directory of e entries,
/// one whose times are an image's constant at every walk, and the reads of
/// new or changed files; the previous index's entries are found in O(path
/// length) each, as [`Previous`] finds them, and a directory not next of it
/// in O(d × path length) while the walk meets it in order.
pub(crate) fn walk(
    roots: &[PathBuf],
    old: Index,
    accept: Option<&dyn Fn(&Path) -> bool>,
) -> (Index, WalkStats) {
    let (index, stats, _) = walk_until(roots, old, accept, false);
    (index, stats)
}

/// Whether a [`walk`] would keep the whole of `index`, which it goes along
/// up to the first directory or file it would list anew or read: a new, a
/// changed, or a missing one, or one with the time [`UNVERIFIED`]. Reads no
/// file. O(as for [`walk`]) without reads.
pub(crate) fn is_current(
    roots: &[PathBuf],
    index: &Index,
    accept: Option<&dyn Fn(&Path) -> bool>,
) -> bool {
    // Only what a walk builds takes faces from it.
    let index = Index {
        directories: index.directories.clone(),
        files: index.files.clone(),
        faces: Vec::new(),
    };
    walk_until(roots, index, accept, true).2
}

/// The [`walk`], and whether it kept the whole of `old`; one that is to
/// `stop` ends where it does not, with neither index nor stats. O(as for
/// [`walk`]).
fn walk_until(
    roots: &[PathBuf],
    mut old: Index,
    accept: Option<&dyn Fn(&Path) -> bool>,
    stop: bool,
) -> (Index, WalkStats, bool) {
    let accept = |path: &Path| accept.is_none_or(|accept| accept(path));
    // `Some` while the walk has met only `old`'s next entries unchanged;
    // then the prefix kept, `old`'s rest, and what follows the prefix.
    let mut same = Some(Prefix::default());
    let mut kept = Prefix::default();
    let mut old_directories = Previous::new(Vec::new(), |dir: &Directory| &dir.path);
    let mut old_files = Previous::new(Vec::new(), FileEntry::path);
    let mut index = Index::default();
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
            let next = same.and_then(|prefix| old.directories.get(prefix.directories));
            // A directory `old` does not hold went unindexed, as one that
            // cannot be listed does: while it still cannot, the walk keeps
            // the prefix. One it holds later is found by its path.
            let unindexed = same.is_some_and(|prefix| {
                next.is_none_or(|next| next.path.as_os_str() != dir.as_os_str())
                    && !old.directories[prefix.directories..]
                        .iter()
                        .any(|old| old.path == dir)
            });
            let mut listed = None;
            if unindexed || is_constant(ctime(&meta)) {
                listed = list(&dir);
                if listed.is_none() {
                    stats.unreadable += 1;
                    continue;
                }
            }
            let in_prefix = next.is_some_and(|next| {
                next.path.as_os_str() == dir.as_os_str()
                    && next.matches(&meta)
                    && settled(mtime) == mtime
                    && listed
                        .as_ref()
                        .is_none_or(|entries| *entries == next.entries)
            });
            // A directory of the prefix lends its entries to the walk, which
            // gives them back after: a split keeps the prefix in `old`.
            let lent = same.filter(|_| in_prefix).map(|prefix| prefix.directories);
            let entries = match same.as_mut() {
                Some(prefix) if in_prefix => {
                    prefix.directories += 1;
                    std::mem::take(&mut old.directories[prefix.directories - 1].entries)
                }
                _ => {
                    if let Some(prefix) = same.take() {
                        if stop {
                            return Default::default();
                        }
                        kept = prefix;
                        (old_directories, old_files) = split(&mut old, prefix, &mut totals);
                    }
                    let previous = match listed {
                        Some(_) => None,
                        None => old_directories.take(&dir),
                    };
                    match previous {
                        Some(old) if old.matches(&meta) && settled(mtime) == mtime => old.entries,
                        _ => match listed.or_else(|| list(&dir)) {
                            Some(entries) => {
                                stats.listed += 1;
                                entries
                            }
                            None => {
                                stats.unreadable += 1;
                                continue;
                            }
                        },
                    }
                }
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
                    Kind::File | Kind::Link => {
                        // A link can point to anything by now.
                        let mut look = kind == Kind::Link;
                        if let Some(prefix) = same.as_mut() {
                            let next = old.files.get(prefix.files);
                            let unchanged = |file: &FileEntry| {
                                settled(file.mtime) == file.mtime
                                    && unchanged(file, &dir, name, accept)
                            };
                            if next.is_some_and(unchanged) {
                                stats.files += 1;
                                stats.reused += 1;
                                prefix.files += 1;
                                prefix.faces += old.files[prefix.files - 1].faces as usize;
                                continue;
                            }
                            // A file `old` does not hold next went unindexed,
                            // as one rejected or whose stat failed does:
                            // while it still is, the walk keeps the prefix.
                            look |= !next.is_some_and(|file| is_child(file.path(), &dir, name));
                        }
                        if look {
                            let path = dir.join(name);
                            match look_at(&path, accept, &mut stats) {
                                Some(Kind::File) => {}
                                Some(Kind::Directory) => {
                                    subdirectories.push(path);
                                    continue;
                                }
                                _ => continue,
                            }
                        }
                        if let Some(prefix) = same.take() {
                            if stop {
                                return Default::default();
                            }
                            kept = prefix;
                            (old_directories, old_files) = split(&mut old, kept, &mut totals);
                        }
                        match old_files.next_if(|path| is_child(path, &dir, name)) {
                            Some(old) => Visit::Next(old),
                            None => {
                                let path = dir.join(name);
                                let old = old_files.take(&path);
                                Visit::Path(path, old)
                            }
                        }
                    }
                };
                if !accept(visit.path()) {
                    stats.rejected += 1;
                    continue;
                }
                let visited = visit_file(visit, &settled, &mut builder, &mut stats);
                let Some((mut file, read)) = visited else {
                    continue;
                };
                let faces = match &read {
                    Some(faces) => faces.as_slice(),
                    None => old.faces.get(file.face_range()).unwrap_or_default(),
                };
                file.first_face = (kept.faces + index.faces.len()) as u32;
                for face in faces {
                    if totals.fits(face) {
                        index.faces.push(face.clone());
                    } else {
                        stats.failed_faces += 1;
                    }
                }
                file.faces = (kept.faces + index.faces.len()) as u32 - file.first_face;
                index.files.push(file);
            }
            // Popped in name order, each subtree before the next.
            stack.extend(subdirectories.into_iter().rev());
            if let Some(at) = lent {
                old.directories[at].entries = entries;
            } else {
                index.directories.push(Directory {
                    path: dir,
                    mtime: settled(mtime),
                    ctime: ctime(&meta),
                    entries,
                });
            }
        }
    }
    let whole = same.is_some_and(|prefix| {
        prefix.directories == old.directories.len() && prefix.files == old.files.len()
    });
    // The prefix kept, then what was built after it.
    let prefix = same.unwrap_or(kept);
    old.directories.truncate(prefix.directories);
    old.files.truncate(prefix.files);
    old.faces.truncate(prefix.faces);
    old.directories.append(&mut index.directories);
    old.files.append(&mut index.files);
    old.faces.append(&mut index.faces);
    (old, stats, whole)
}

/// The rest of `old` after `prefix`, to find its directories and files in
/// as the walk meets them, `old` keeping the prefix, whose faces count
/// against the index's limits in `totals`. O(p + r) for the prefix's p
/// faces and the r entries after it.
fn split(
    old: &mut Index,
    prefix: Prefix,
    totals: &mut Totals,
) -> (Previous<Directory>, Previous<FileEntry>) {
    for face in old.faces.get(..prefix.faces).unwrap_or_default() {
        totals.fits(face);
    }
    let directories = old.directories.split_off(prefix.directories);
    let files = old.files.split_off(prefix.files);
    (
        Previous::new(directories, |dir| &dir.path),
        Previous::new(files, FileEntry::path),
    )
}

/// Whether `file`, the previous index's next file, is the unchanged file
/// of entry `name` of `dir`, which `accept` keeps: its path's bytes are
/// what the walk makes of the entry, and it is the file indexed
/// ([`FileEntry::matches`]). O(path length) and a stat.
fn unchanged(file: &FileEntry, dir: &Path, name: &OsStr, accept: impl Fn(&Path) -> bool) -> bool {
    let path = file.path();
    is_child(path, dir, name)
        && accept(path)
        && fs::metadata(path).is_ok_and(|meta| file.matches(&meta))
}

/// What lies at `path` now, following a link: a directory, a file, or
/// neither; `None` when a walk leaves it out, since `accept` rejects it or
/// its stat fails, as [`visit_file`] counts them. O(path length) and a
/// stat.
#[cold]
fn look_at(path: &Path, accept: impl Fn(&Path) -> bool, stats: &mut WalkStats) -> Option<Kind> {
    if !accept(path) {
        stats.rejected += 1;
        return None;
    }
    match fs::metadata(path) {
        Ok(meta) if meta.is_dir() => Some(Kind::Directory),
        Ok(meta) if meta.is_file() => Some(Kind::File),
        Ok(_) => Some(Kind::Other),
        Err(error) => {
            stats.count(&error);
            None
        }
    }
}

/// The entry of the file `visit` names, with its faces when read: its
/// previous entry, moved, without, when it is unchanged
/// ([`FileEntry::matches`]) and its time is one `settled` keeps, so that
/// its faces are the previous index's; else its faces read anew, none when
/// its read is refused, which marks it unreadable. `None` when its stat
/// fails, it is no file, or its read fails otherwise. O(as for
/// [`record::read_file`]) when read.
fn visit_file(
    visit: Visit,
    settled: &dyn Fn(i64) -> i64,
    builder: &mut Builder,
    stats: &mut WalkStats,
) -> Option<(FileEntry, Option<Vec<FaceRecord>>)> {
    let meta = match fs::metadata(visit.path()) {
        Ok(meta) => meta,
        Err(error) => {
            stats.count(&error);
            return None;
        }
    };
    if !meta.is_file() {
        return None;
    }
    stats.files += 1;
    let (size, mtime) = (meta.len(), mtime(&meta));
    if visit
        .old()
        .is_some_and(|file| file.matches(&meta) && settled(file.mtime) == file.mtime)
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
    let mut records = Records::default();
    let path_at = records.push_bytes(path.as_os_str().as_bytes());
    let read = record::read_file(path, size, mtime, &mut records, path_at, builder);
    let records = Arc::new(records);
    let (faces, unreadable) = match read {
        Ok(read) => {
            stats.failed_faces += read.failed;
            (read.share(Arc::clone(&records)).faces, false)
        }
        Err(FileError::NotFont | FileError::TooLarge) => {
            stats.not_fonts += 1;
            (Vec::new(), false)
        }
        Err(FileError::Denied) => {
            stats.unreadable += 1;
            (Vec::new(), true)
        }
        Err(FileError::Io) => {
            stats.unreadable += 1;
            return None;
        }
    };
    stats.read += 1;
    // A change of permissions moves the status-change time alone.
    let latest = match unreadable {
        true => mtime.max(ctime(&meta)),
        false => mtime,
    };
    let file = FileEntry {
        records,
        path_at,
        size,
        mtime: match settled(latest) {
            UNVERIFIED => UNVERIFIED,
            _ => mtime,
        },
        ctime: ctime(&meta),
        first_face: 0,
        faces: 0,
        unreadable,
    };
    Some((file, Some(faces)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        /// Whether this thread's walks see the status-change times of a
        /// package store's image, which only root can mount.
        pub(crate) static IN_IMAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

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

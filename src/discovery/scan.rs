//! The font directory walk and rescan (`docs/design.md`, Discovery,
//! Rescan).
//!
//! The walk descends each root recursively, as Fontconfig scans a `<dir>`:
//! entries whose names start with `.` are skipped, symbolic links are
//! followed, and a directory reached twice, through a link or as a second
//! root inside a first, is walked once.
//!
//! It checks what it looks at against the previous [`Index`]. A directory
//! whose modification time matches keeps its listed entries, since adding,
//! removing, or renaming an entry changes it, but every link among them is
//! followed again, since what it points to can appear, go, or turn from a
//! file into a directory without a change of the link's directory; every file
//! is checked by size and modification time, since a file overwritten in
//! place leaves its directory's time alone, and only new or changed files
//! are read. Directories and files are told apart by their status-change
//! times too, which the kernel moves with every change and no call sets,
//! since a package store gives every one the same modification time.
//!
//! Where a [`Watcher`](super::Watcher)'s watches tell what changed since the
//! previous index was made, the walk looks only there: at the entries they
//! name, what is new below these, and the directories they are in. The rest
//! of the index stands.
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
use std::io::{self, ErrorKind};
use std::mem;
use std::ops::Range;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::record::{self, Builder, FaceRecord, FileError, Records, Span};
use super::watch::Watches;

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
    /// The names one after another.
    pub names: Vec<u8>,
    /// Where each entry's name ends in them, the last with them, and its kind.
    pub ends: Vec<(u32, Kind)>,
}

impl Entries {
    /// Adds an entry after the others. O(name length) amortised.
    pub fn push(&mut self, name: &OsStr, kind: Kind) {
        self.names.extend_from_slice(name.as_bytes());
        self.ends.push((self.names.len() as u32, kind));
    }

    /// Each entry's name and kind, in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&OsStr, Kind)> {
        let mut start = 0;
        self.ends.iter().map(move |&(end, kind)| {
            let name = &self.names[mem::replace(&mut start, end as usize)..end as usize];
            (OsStr::from_bytes(name), kind)
        })
    }
}

/// A walked directory: its modification and status-change times, its entries,
/// sorted by name, and where its own files start in its index's files and how
/// many it has, which come in name order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Directory {
    pub path: PathBuf,
    pub mtime: i64,
    pub ctime: i64,
    pub entries: Entries,
    pub first_file: u32,
    pub files: u32,
}

impl Directory {
    /// Where its own files lie in its index's files.
    fn file_range(&self) -> Range<usize> {
        self.first_file as usize..(self.first_file + self.files) as usize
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
    pub fn face_range(&self) -> Range<usize> {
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

impl Index {
    /// The place and path of the file `name` of the directory `dir`, which ends
    /// in `/`. Those of the directory's files from there on are at `rest`,
    /// which it and those before it leave. O(length of the paths it passes
    /// over).
    fn take_file(
        &self,
        rest: &mut Range<usize>,
        dir: &OsStr,
        name: &OsStr,
    ) -> Option<(usize, &Path)> {
        while rest.start < rest.end {
            let path = self.files[rest.start].path();
            let next = path.as_os_str().as_bytes().strip_prefix(dir.as_bytes());
            if next == Some(name.as_bytes()) {
                rest.start += 1;
                return Some((rest.start - 1, path));
            }
            if next > Some(name.as_bytes()) {
                return None;
            }
            rest.start += 1;
        }
        None
    }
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
    /// Faces of font files that could not be recorded, that need their
    /// bytecode, or past a file's limits, `MAX_INDEX_FACES`, or
    /// `MAX_INDEX_PAGES`.
    pub failed_faces: usize,
    /// Files or directories that could not be read: a file whose read was
    /// refused is tried again once its size or status-change time changes,
    /// any other by the next walk.
    pub unreadable: usize,
    /// Those of them that the next walk tries again.
    pub retried: usize,
    /// Links to nothing.
    pub dangling: usize,
    /// Files and directories a `<selectfont>` glob rejects.
    pub rejected: usize,
}

impl WalkStats {
    /// How many files the walk has put in its index.
    fn indexed(&self) -> usize {
        self.reused + self.read
    }

    /// Counts an entry that the next walk tries again.
    fn retry(&mut self) {
        self.unreadable += 1;
        self.retried += 1;
    }

    /// Counts an entry whose stat gives `error`.
    fn count(&mut self, error: &io::Error) {
        match error.kind() {
            io::ErrorKind::NotFound => self.dangling += 1,
            _ => self.retry(),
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
pub(super) fn is_constant(ctime: i64) -> bool {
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

/// The entries of `dir`, sorted by name, without those starting with `.`;
/// `None` where they cannot be read to the last. O(e log e) for e entries.
fn list(dir: &Path) -> Option<Entries> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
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
    #[cfg(test)]
    super::watch::tests::looked(dir);
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Entries::default();
    for (name, kind) in &entries {
        out.push(name, *kind);
    }
    Some(out)
}

/// Walks `roots` against the previous index `old`; `accept`, when given,
/// filters every file and directory below a root. Gives the new index, or
/// `None` where it would be `old` again.
///
/// It looks at everything without `watches`, or where these cannot tell what
/// changed since the walk that gave `old`: it lists the directories and reads
/// the files that are new or changed. Else it looks only at the entries that
/// events named, and at what is new below them, and keeps the rest of `old`.
/// Each look comes after the watch that reports a later change of what it
/// finds.
///
/// O(l) expected for the l bytes of the paths and names in `old` and in the
/// new index, plus a few system calls for each directory, file, and link
/// looked at, O(e log e) for each directory of e entries listed, and O(as for
/// [`record::read_file`]) for each file read.
pub(crate) fn walk(
    roots: &[PathBuf],
    old: &Index,
    accept: Option<&dyn Fn(&Path) -> bool>,
    mut watches: Option<&mut Watches>,
) -> (Option<Index>, WalkStats) {
    let look = watches.as_ref().is_none_or(|watches| watches.everything);
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let now = now.map_or(0, |now| i64::try_from(now.as_nanos()).unwrap_or(i64::MAX));
    let places = old.directories.iter().enumerate();
    let mut walk = Walk {
        old,
        new: Index::default(),
        records: Records::default(),
        places: places.map(|(at, dir)| (dir.path.as_os_str(), at)).collect(),
        accept,
        trusted: now - RACY,
        visited: HashSet::new(),
        directories: Vec::new(),
        files: Vec::new(),
        counts: Vec::new(),
        builder: None,
        stats: WalkStats::default(),
    };
    for root in roots {
        let place = watches.as_mut().and_then(|watches| watches.go(root));
        let path = root.clone();
        let mut stack = vec![Visit { path, look, place }];
        while let Some(visit) = stack.pop() {
            let below = walk.directory(visit, watches.as_deref_mut());
            // Popped in name order, each subtree before the next.
            stack.extend(below.into_iter().flatten().rev());
        }
    }
    walk.finish()
}

/// A directory a walk goes on to.
struct Visit {
    path: PathBuf,
    /// Whether to look at it and all below it, or only at what events named.
    look: bool,
    /// Its place among the watches, for one to look at.
    place: Option<usize>,
}

/// Adds the place `at` to `runs` of places. O(1) amortised.
fn add(runs: &mut Vec<Range<usize>>, at: usize) {
    match runs.last_mut() {
        Some(run) if run.end == at => run.end += 1,
        _ => runs.push(at..at + 1),
    }
}

/// Whether `runs` are the first `count` places in order. O(1).
fn are_first(runs: &[Range<usize>], count: usize) -> bool {
    match runs {
        [] => count == 0,
        [run] => *run == (0..count),
        _ => false,
    }
}

/// A walk under way.
struct Walk<'a> {
    old: &'a Index,
    /// The directories and files that are new or have changed, with the files'
    /// faces.
    new: Index,
    /// Shared strings and variable-length data for all files newly read in this
    /// walk, wrapped in one `Arc` at [`Walk::finish`].
    records: Records,
    /// Where `old` has the directory of each path.
    places: HashMap<&'a OsStr, usize>,
    accept: Option<&'a dyn Fn(&Path) -> bool>,
    /// The latest modification time that tells of every change.
    trusted: i64,
    /// The device and inode of each directory walked, which name it however
    /// it is reached, through links and bind mounts alike.
    visited: HashSet<(u64, u64)>,
    /// The directories and files walked, as runs of places: `old`'s, and after
    /// the last of these `new`'s.
    directories: Vec<Range<usize>>,
    files: Vec<Range<usize>>,
    /// How many files each of the directories has.
    counts: Vec<u32>,
    /// Made for the first file read.
    builder: Option<Builder>,
    stats: WalkStats,
}

impl Walk<'_> {
    /// Walks the directory of `visit`, and gives those below it to go on to,
    /// in name order; `None` for one that is not there or was walked before.
    /// O(l) expected for the l bytes of its entries' paths, plus
    /// O(as for [`Walk::look_at`] and [`Walk::entry`]) for what it looks at.
    fn directory(&mut self, visit: Visit, mut watches: Option<&mut Watches>) -> Option<Vec<Visit>> {
        let (path, look, mut place) = (visit.path, visit.look, visit.place);
        let at = self.places.get(path.as_os_str()).copied();
        let mut old_files = at.map_or(0..0, |at| self.old.directories[at].file_range());
        // The entries to look at, of a directory not looked at as a whole.
        let mut named = HashSet::new();
        let (id, new) = if look {
            self.look_at(&path, at)?
        } else {
            // One that the last walk did not come to stays out of the index.
            let (watched, known) = watches.as_mut()?.known(&path)?;
            named = mem::take(&mut known.named);
            if named.is_empty() {
                if !self.visited.insert(known.id) {
                    return None;
                }
                (known.id, None)
            } else {
                place = Some(watched);
                self.look_at(&path, at)?
            }
        };
        if let (Some(watches), Some(place)) = (&mut watches, place) {
            watches.walked(place, &path, id);
        }
        self.stats.directories += 1;
        let entries = match &new {
            Some(new) => &new.entries,
            None => &self.old.directories[at?].entries,
        };
        let (mut below, files) = (Vec::new(), self.stats.indexed());
        // Joined with nothing, it ends in `/`.
        let dir = path.join("");
        for (name, kind) in entries.iter() {
            let old = (self.old).take_file(&mut old_files, dir.as_os_str(), name);
            if look || named.contains(name) {
                let place = watches.as_deref_mut().zip(place);
                if let Some(visit) = self.entry(&dir, name, kind, old, place) {
                    below.push(visit);
                }
            } else if kind == Kind::Directory || kind == Kind::Link && old.is_none() {
                // A link that is no file may lead to a directory. One that is
                // rejected here may be known as a root.
                let path = dir.join(name);
                if self.accept.is_none_or(|accept| accept(&path)) {
                    below.push(Visit {
                        path,
                        look,
                        place: None,
                    });
                }
            } else if let Some((at, _)) = old {
                self.keep(at);
            }
        }
        let at = match new {
            Some(new) => {
                self.new.directories.push(new);
                self.old.directories.len() + self.new.directories.len() - 1
            }
            None => at?,
        };
        add(&mut self.directories, at);
        self.counts.push((self.stats.indexed() - files) as u32);
        Some(below)
    }

    /// Looks at the directory at `path`, `old`'s at `at` if it has it: its
    /// device and inode, and it anew where it changed. `None` where there is
    /// none, it was walked before, or it cannot be read. O(path length), plus
    /// O(as for [`list`]) where it is listed.
    fn look_at(
        &mut self,
        path: &Path,
        at: Option<usize>,
    ) -> Option<((u64, u64), Option<Directory>)> {
        let meta = match metadata(path) {
            Ok(meta) if meta.is_dir() => meta,
            Err(error) if error.kind() != ErrorKind::NotFound => {
                self.stats.retry();
                return None;
            }
            _ => return None,
        };
        let id = (meta.dev(), meta.ino());
        if !self.visited.insert(id) {
            return None;
        }
        let (mtime, ctime) = (mtime(&meta), ctime(&meta));
        let old = at.map(|at| &self.old.directories[at]);
        let same =
            old.filter(|old| (mtime, ctime) == (old.mtime, old.ctime) && mtime <= self.trusted);
        if same.is_some() && !is_constant(ctime) {
            return Some((id, None));
        }
        let Some(entries) = list(path) else {
            self.stats.retry();
            return None;
        };
        if same.is_some_and(|same| same.entries == entries) {
            return Some((id, None));
        }
        self.stats.listed += 1;
        let new = Directory {
            path: path.to_owned(),
            mtime: if mtime <= self.trusted {
                mtime
            } else {
                UNVERIFIED
            },
            ctime,
            entries,
            first_file: 0,
            files: 0,
        };
        Some((id, Some(new)))
    }

    /// Looks at the entry `name` of `dir`, which was of `kind` when listed, is
    /// the previous index's file `old` if any, and whose way starts at the
    /// place `watched` among the watches; the directory it is or leads to, to
    /// go on to. O(as for [`Watches::enter`]), plus O(as for
    /// [`record::read_file`]) for a file that is new or changed.
    fn entry(
        &mut self,
        dir: &Path,
        name: &OsStr,
        kind: Kind,
        old: Option<(usize, &Path)>,
        watched: Option<(&mut Watches, usize)>,
    ) -> Option<Visit> {
        let joined;
        let path = match old {
            Some((_, path)) => path,
            None => {
                joined = dir.join(name);
                &joined
            }
        };
        if self.accept.is_some_and(|accept| !accept(path)) {
            self.stats.rejected += 1;
            return None;
        }
        let place = watched.and_then(|(watches, place)| watches.enter(place, name, kind));
        if kind != Kind::Directory {
            let found = metadata(path);
            let meta = match &found {
                Ok(meta) => meta,
                Err(error) => {
                    self.stats.count(error);
                    return None;
                }
            };
            if let Some((at, _)) = old
                && self.old.files[at].matches(meta)
                && self.old.files[at].mtime <= self.trusted
            {
                self.keep(at);
                return None;
            }
            if meta.is_file() {
                self.read(path, meta);
            }
            if !meta.is_dir() || kind != Kind::Link {
                return None;
            }
        }
        Some(Visit {
            path: path.to_owned(),
            look: true,
            place,
        })
    }

    /// Adds the file at `path`, of which `meta` tells, with its faces read, none
    /// when its read is refused, which marks it unreadable. One whose read
    /// fails otherwise is left out.
    fn read(&mut self, path: &Path, meta: &fs::Metadata) {
        self.stats.files += 1;
        let (size, mtime, ctime) = (meta.len(), mtime(meta), ctime(meta));
        let path_at = self.records.push_bytes(path.as_os_str().as_bytes());
        let builder = self.builder.get_or_insert_default();
        let read = record::read_file(path, size, mtime, &mut self.records, path_at, builder);
        let (faces, unreadable) = match read {
            Ok(read) => {
                self.stats.failed_faces += read.failed;
                (read.faces, false)
            }
            Err(FileError::NotFont | FileError::TooLarge) => {
                self.stats.not_fonts += 1;
                (Vec::new(), false)
            }
            Err(FileError::Denied) => {
                self.stats.unreadable += 1;
                (Vec::new(), true)
            }
            Err(FileError::Io) => {
                self.stats.retry();
                return;
            }
        };
        self.stats.read += 1;
        add(&mut self.files, self.old.files.len() + self.new.files.len());
        // A change of permissions moves the status-change time alone.
        let settled = mtime <= self.trusted && !(unreadable && ctime > self.trusted);
        self.new.files.push(FileEntry {
            records: Arc::default(),
            path_at,
            size,
            mtime: if settled { mtime } else { UNVERIFIED },
            ctime,
            first_face: self.new.faces.len() as u32,
            faces: faces.len() as u32,
            unreadable,
        });
        self.new.faces.extend(faces);
    }

    /// Adds `old`'s file at `at`, unchanged.
    fn keep(&mut self, at: usize) {
        self.stats.files += 1;
        self.stats.reused += 1;
        add(&mut self.files, at);
    }

    /// The index, `None` where it is `old`, and what the walk did. O(n) for n
    /// directories, files, and faces.
    fn finish(self) -> (Option<Index>, WalkStats) {
        let (old, mut new, mut stats) = (self.old, self.new, self.stats);
        if are_first(&self.directories, old.directories.len())
            && are_first(&self.files, old.files.len())
        {
            return (None, stats);
        }
        if !new.files.is_empty() {
            let shared = Arc::new(self.records);
            for file in &mut new.files {
                file.records = Arc::clone(&shared);
            }
            for face in &mut new.faces {
                face.records = Arc::clone(&shared);
            }
        }
        // Cold scan fast path: move `new` in place without cloning every entry.
        if old.directories.is_empty()
            && old.files.is_empty()
            && are_first(&self.directories, new.directories.len())
            && are_first(&self.files, new.files.len())
        {
            let mut first_file = 0;
            for (dir, files) in new.directories.iter_mut().zip(self.counts) {
                dir.first_file = first_file;
                dir.files = files;
                first_file += files;
            }
            let mut totals = Totals::default();
            if new.faces.iter().all(|face| totals.fits(face)) {
                return (Some(new), stats);
            }
            let mut filtered_faces = Vec::with_capacity(new.faces.len());
            let mut totals = Totals::default();
            for file in &mut new.files {
                let first_face = filtered_faces.len() as u32;
                for face in new.faces.get(file.face_range()).unwrap_or_default() {
                    if totals.fits(face) {
                        filtered_faces.push(face.clone());
                    } else {
                        stats.failed_faces += 1;
                    }
                }
                file.first_face = first_face;
                file.faces = filtered_faces.len() as u32 - first_face;
            }
            new.faces = filtered_faces;
            return (Some(new), stats);
        }
        // Which index has what is at the place `at`, where `old` has `count`.
        let find = |at: usize, count| match at.checked_sub(count) {
            Some(at) => (&new, at),
            None => (old, at),
        };
        let mut index = Index::default();
        let mut first_file = 0;
        for (at, files) in self.directories.into_iter().flatten().zip(self.counts) {
            let (from, at) = find(at, old.directories.len());
            index.directories.push(Directory {
                first_file,
                files,
                ..from.directories[at].clone()
            });
            first_file += files;
        }
        let mut totals = Totals::default();
        for at in self.files.into_iter().flatten() {
            let (from, at) = find(at, old.files.len());
            let file = &from.files[at];
            let first_face = index.faces.len() as u32;
            for face in from.faces.get(file.face_range()).unwrap_or_default() {
                if totals.fits(face) {
                    index.faces.push(face.clone());
                } else {
                    stats.failed_faces += 1;
                }
            }
            index.files.push(FileEntry {
                first_face,
                faces: index.faces.len() as u32 - first_face,
                ..file.clone()
            });
        }
        (Some(index), stats)
    }
}

/// What a stat of `path` tells, a link followed.
fn metadata(path: &Path) -> io::Result<fs::Metadata> {
    let found = fs::metadata(path);
    #[cfg(test)]
    super::watch::tests::looked(path);
    found
}

#[cfg(test)]
pub(crate) mod tests {
    thread_local! {
        /// Whether this thread's walks see the status-change times of a
        /// package store's image, which only root can mount.
        pub(crate) static IN_IMAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
}

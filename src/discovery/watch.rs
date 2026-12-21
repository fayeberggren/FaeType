//! Font directory watching (`docs/design.md`, Discovery, Rescan): one
//! inotify descriptor watching every directory a collection walked.
//!
//! The caller polls [`Watcher`]'s descriptor in its event loop; when it is
//! readable, [`Watcher::read`] takes the events, adds a watch for each
//! directory created or moved in and the real directories below it, and
//! says whether a font directory changed. The caller then runs
//! [`FontCollection::rescan`] on its own thread and [`Watcher::update`]
//! with the new collection, which watches what the rescan walked, links
//! followed, and drops the watches no longer needed.
//!
//! Nothing that changes in the font directories after a collection's scan
//! began is lost, as long as the caller answers each change
//! [`Watcher::read`] reports with a rescan begun after it. In a directory
//! watched since before the scan, a change is an event, reported whenever
//! it is read: during the scan, after it, or after the update. For one
//! watched only since, the update walks the font directories again, once
//! every watch is there, and compares. It reads no font: a file or directory
//! only reading or listing could tell to be as it was counts as changed. A
//! file outside them that a link in them points to is not watched; a rescan
//! finds its changes.
//!
//! A font directory that does not exist yet, such as `~/.local/share/fonts`
//! before the first font is installed, is found through a watch on its
//! nearest existing ancestor, whose events count only when they name a step
//! towards it or say that the ancestor itself went.
//!
//! A directory whose watch could not be added, past the user's watch
//! limit, is counted in [`Watcher::unwatched`] and still rescanned, since a
//! rescan walks every directory; any event names the whole set changed,
//! so a lost event or a full queue costs only a rescan. Entries of a font
//! directory whose names start with `.` are ignored, as the walk skips them;
//! steps towards a font directory are not, whatever their names. Watches are
//! kept by descriptor, which the kernel gives per directory, so a
//! directory reached by two paths, through a link or after a rename, is
//! one watch under its latest path.
//!
//! The standard library has no inotify, so this module declares the C
//! library's `inotify_init1`, `inotify_add_watch`, and `inotify_rm_watch`.

use std::collections::{HashMap, HashSet};
use std::ffi::{CString, OsStr, c_char, c_int};
use std::fs::File;
use std::io::{self, Read};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::FontCollection;

unsafe extern "C" {
    pub(crate) fn inotify_init1(flags: c_int) -> c_int;
    pub(crate) fn inotify_add_watch(fd: c_int, path: *const c_char, mask: u32) -> c_int;
    fn inotify_rm_watch(fd: c_int, wd: c_int) -> c_int;
}

/// `IN_NONBLOCK` and `IN_CLOEXEC`: `O_NONBLOCK` and `O_CLOEXEC`, whose
/// values these architectures share; elsewhere there is no watcher.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "riscv64",
    target_arch = "loongarch64",
))]
pub(crate) const FLAGS: Option<c_int> = Some(0o4000 | 0o2_000_000);
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "riscv64",
    target_arch = "loongarch64",
)))]
pub(crate) const FLAGS: Option<c_int> = None;

/// The inotify event bits discovery reads (`<sys/inotify.h>`).
const IN_ATTRIB: u32 = 0x4;
const IN_CLOSE_WRITE: u32 = 0x8;
const IN_MOVED_FROM: u32 = 0x40;
const IN_MOVED_TO: u32 = 0x80;
const IN_CREATE: u32 = 0x100;
const IN_DELETE: u32 = 0x200;
const IN_DELETE_SELF: u32 = 0x400;
const IN_MOVE_SELF: u32 = 0x800;
const IN_Q_OVERFLOW: u32 = 0x4000;
const IN_IGNORED: u32 = 0x8000;
const IN_ONLYDIR: u32 = 0x0100_0000;
const IN_ISDIR: u32 = 0x4000_0000;

/// What a watch reports: entries added, removed, renamed, or rewritten,
/// permissions changed, which can make a font readable or no longer so, and
/// the directory itself removed or moved. One mask for every role, since
/// the kernel keeps one mask per directory.
const MASK: u32 = IN_ATTRIB
    | IN_CLOSE_WRITE
    | IN_MOVED_FROM
    | IN_MOVED_TO
    | IN_CREATE
    | IN_DELETE
    | IN_DELETE_SELF
    | IN_MOVE_SELF
    | IN_ONLYDIR;

/// The size of an event's fixed part: watch, mask, cookie, name length.
const EVENT: usize = 16;

/// An inotify descriptor watching a collection's directories.
pub struct Watcher {
    file: File,
    watches: HashMap<c_int, Watch>,
    /// Whether something changed that no event told of.
    missed: bool,
    /// Directories whose watch could not be added at the last update and
    /// since.
    pub unwatched: usize,
}

/// A watched directory, and since when its events count as what.
struct Watch {
    /// The path it was last added under.
    path: PathBuf,
    /// Set for a font directory: every event in it is a change.
    walked: Option<Instant>,
    /// The missing font directories it is the nearest existing ancestor
    /// of: an event that names a step towards one is a change.
    awaited: Vec<(PathBuf, Instant)>,
}

impl Watcher {
    /// A descriptor watching every directory `collection` walked, and the
    /// ancestors of its missing roots; what changed since its scan began is
    /// reported as [`Watcher::update`] says. O(as for [`Watcher::update`]).
    pub fn new(collection: &FontCollection) -> io::Result<Watcher> {
        let Some(flags) = FLAGS else {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        };
        // SAFETY: `inotify_init1` takes flags only and returns a new
        // descriptor or −1.
        let fd = unsafe { inotify_init1(flags) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a descriptor just opened and owned by nothing
        // else.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let mut watcher = Watcher {
            file: File::from(fd),
            watches: HashMap::new(),
            missed: false,
            unwatched: 0,
        };
        watcher.update(collection);
        Ok(watcher)
    }

    /// Watches the directories `collection` walked and the nearest
    /// existing ancestor of each root it could not walk, and drops every
    /// other watch, as after a rescan.
    ///
    /// A watch reports what changes after it is added, so when one was added
    /// since the collection's scan began, the font directories are walked
    /// again, now that all are watched. If they are not as the scan left
    /// them, or only reading a file could tell, the descriptor becomes
    /// readable and [`Watcher::read`] reports a change. O(d + r × (depth +
    /// r)) for d directories and r roots, plus, for the walk, O(as for
    /// [`FontCollection::rescan`]) without reading a file.
    pub fn update(&mut self, collection: &FontCollection) {
        self.unwatched = 0;
        let mut old = std::mem::take(&mut self.watches);
        // The latest time an event a watch reports now began to count.
        let mut latest = None;
        for dir in &collection.index.directories {
            match self.watch(&dir.path, &old) {
                Some((watch, before)) => {
                    let since = before.and_then(|before| before.walked);
                    let since = *watch.walked.insert(since.unwrap_or_else(Instant::now));
                    latest = latest.max(Some(since));
                }
                // Refused, unless it is gone since the scan.
                None => {
                    self.unwatched += 1;
                    self.missed |= !dir.path.is_dir();
                }
            }
        }
        let walked: HashSet<&Path> = collection
            .index
            .directories
            .iter()
            .map(|dir| dir.path.as_path())
            .collect();
        for root in collection
            .roots()
            .iter()
            .filter(|r| !walked.contains(r.as_path()))
        {
            let nearest = || root.ancestors().skip(1).find(|dir| dir.is_dir());
            let Some(ancestor) = nearest() else {
                continue;
            };
            match self.watch(ancestor, &old) {
                Some((watch, before)) => {
                    let awaited = before.map_or(&[][..], |before| &before.awaited);
                    let since = awaited.iter().find(|(awaited, _)| awaited == root);
                    let since = since.map_or_else(Instant::now, |&(_, since)| since);
                    watch.awaited.push((root.clone(), since));
                    latest = latest.max(Some(since));
                }
                None => self.unwatched += 1,
            }
            // A step towards the root made before the watch raised no event.
            self.missed |= nearest() != Some(ancestor);
        }
        old.retain(|wd, _| !self.watches.contains_key(wd));
        for wd in old.into_keys() {
            self.remove(wd);
        }
        if latest >= Some(collection.began) && !collection.is_current() {
            self.missed = true;
        }
        if self.missed {
            self.wake();
        }
    }

    /// The watch of `dir`, added or kept, under this path, and what it was
    /// in `old`; `None` when the kernel refuses it. O(path length).
    fn watch<'a>(
        &mut self,
        dir: &Path,
        old: &'a HashMap<c_int, Watch>,
    ) -> Option<(&mut Watch, Option<&'a Watch>)> {
        let wd = self.add(dir)?;
        let watch = self.watches.entry(wd).or_insert_with(|| Watch {
            path: PathBuf::new(),
            walked: None,
            awaited: Vec::new(),
        });
        watch.path = dir.to_owned();
        Some((watch, old.get(&wd)))
    }

    /// Adds the watch of `dir`, or refreshes it; its descriptor, `None`
    /// when the kernel refuses it. O(path length).
    fn add(&self, dir: &Path) -> Option<c_int> {
        let path = CString::new(dir.as_os_str().as_bytes()).ok()?;
        // SAFETY: the descriptor is open while `self` lives, and `path` is
        // a NUL-terminated string that outlives the call.
        let wd = unsafe { inotify_add_watch(self.file.as_raw_fd(), path.as_ptr(), MASK) };
        (wd >= 0).then_some(wd)
    }

    /// Drops the kernel's watch `wd`, which queues an event.
    fn remove(&self, wd: c_int) {
        // SAFETY: the descriptor is open while `self` lives; a watch
        // descriptor the kernel no longer knows is an error the call
        // reports and changes nothing.
        unsafe {
            inotify_rm_watch(self.file.as_raw_fd(), wd);
        }
    }

    /// Makes the descriptor readable, which only an event does, by dropping
    /// a watch and adding it again, or one of `/` where there is none; what
    /// changes between the two comes before the rescan this calls for.
    /// O(path length).
    fn wake(&mut self) {
        let any = self.watches.keys().next().copied();
        let Some(wd) = any.or_else(|| self.add(Path::new("/"))) else {
            return;
        };
        self.remove(wd);
        let Some(mut watch) = self.watches.remove(&wd) else {
            return;
        };
        let Some(wd) = self.add(&watch.path) else {
            self.unwatched += 1;
            return;
        };
        let now = Instant::now();
        watch.walked = watch.walked.map(|_| now);
        for (_, since) in &mut watch.awaited {
            *since = now;
        }
        self.watches.insert(wd, watch);
    }

    /// Takes the queued events, watching directories created or moved
    /// into a watched one and the real directories below them; whether any
    /// font directory changed, which calls for a rescan begun after this.
    /// Never blocks. O(e + n) for e events and n new directories.
    pub fn read(&mut self) -> io::Result<bool> {
        let mut changed = false;
        let mut buffer = vec![0u8; 64 << 10];
        loop {
            let length = match self.file.read(&mut buffer) {
                Ok(length) => length,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            };
            if length == 0 {
                break;
            }
            let mut created = Vec::new();
            changed |= self.events(&buffer[..length], &mut created);
            for dir in created {
                self.watch_tree(dir);
            }
        }
        Ok(std::mem::take(&mut self.missed) | changed)
    }

    /// Reads one buffer of events, collecting new directories; whether any
    /// counts as a change. O(events × roots awaited).
    fn events(&mut self, mut data: &[u8], created: &mut Vec<PathBuf>) -> bool {
        let mut changed = false;
        while data.len() >= EVENT {
            let field = |at: usize| u32::from_ne_bytes(data[at..at + 4].try_into().expect("4"));
            let (wd, mask, length) = (field(0) as c_int, field(4), field(12) as usize);
            let Some(name) = data.get(EVENT..EVENT + length) else {
                break;
            };
            let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(name.len())];
            data = &data[EVENT + length..];
            if mask & IN_Q_OVERFLOW != 0 {
                changed = true;
                continue;
            }
            if mask & IN_IGNORED != 0 {
                self.watches.remove(&wd);
                continue;
            }
            let Some(watch) = self.watches.get(&wd) else {
                continue;
            };
            if mask & (IN_MOVE_SELF | IN_DELETE_SELF) != 0 {
                // Its path is no longer known; the rescan's update watches
                // it again under the new one, or the ancestor that is now
                // the nearest to a missing font directory.
                self.watches.remove(&wd);
                self.remove(wd);
                changed = true;
                continue;
            }
            // An event without a name is of the directory itself, whose
            // permissions can hide what lies below it: a step to every font
            // directory under it.
            let name = OsStr::from_bytes(name);
            let step = watch.path.join(name);
            changed |= (watch.awaited.iter()).any(|(root, _)| root.starts_with(&step));
            if watch.walked.is_none() || name.as_bytes().first() == Some(&b'.') {
                continue;
            }
            changed = true;
            if mask & IN_ISDIR != 0 && mask & (IN_CREATE | IN_MOVED_TO) != 0 {
                created.push(step);
            }
        }
        changed
    }

    /// Watches `dir` and the real directories below it, not following
    /// links, which the next update follows as the walk does, and not
    /// descending into a font directory already watched. O(directories
    /// below).
    fn watch_tree(&mut self, dir: PathBuf) {
        let mut stack = vec![dir];
        while let Some(dir) = stack.pop() {
            let Some((watch, _)) = self.watch(&dir, &HashMap::new()) else {
                self.unwatched += 1;
                continue;
            };
            if watch.walked.is_some() {
                continue;
            }
            watch.walked = Some(Instant::now());
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let real_directory = entry.file_type().is_ok_and(|kind| kind.is_dir());
                if real_directory && entry.file_name().as_bytes().first() != Some(&b'.') {
                    stack.push(entry.path());
                }
            }
        }
    }
}

impl AsFd for Watcher {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }
}

impl AsRawFd for Watcher {
    fn as_raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }
}

//! Font directory watching (`docs/design.md`, Discovery, Starting and
//! watching): one inotify descriptor watching every directory a collection
//! walked, and the ways to them.
//!
//! The caller polls [`Watcher`]'s descriptor in its event loop; when it is
//! readable, [`Watcher::read`] takes the events, adds a watch for each
//! directory created or moved in and the real directories below it, and
//! says whether a font directory changed. The caller then runs
//! [`FontCollection::rescan`] on its own thread and [`Watcher::update`]
//! with the new collection, which watches what the rescan walked, links
//! followed, and drops the watches no longer needed.
//!
//! The way to a font directory is each directory the kernel passes from `/`
//! to it, and to the targets of the links it meets, and so is the way to
//! what a link in a font directory points to. A directory on a way is
//! watched for the entry the way takes: when that is switched, replaced,
//! renamed, or written, or made where the way ended, as `~/.fonts` is when
//! the first font is installed, a font directory may have changed. An event
//! of any other entry there, as of a file in the home directory, is taken
//! and is no change.
//!
//! Nothing that changes in the font directories, or on the ways to them,
//! after a collection's scan began is lost, as long as the caller answers
//! each change [`Watcher::read`] reports with a rescan begun after it. In a
//! directory watched since before the scan, a change is an event, reported
//! whenever it is read: during the scan, after it, or after the update. For
//! one watched only since, the update walks the font directories again, once
//! every watch is there, and compares. It reads no font: a file or directory
//! only reading or listing could tell to be as it was counts as changed.
//!
//! Only a rescan finds what inotify does not tell of: a file system mounted
//! over a directory, one unmounted there but still mounted elsewhere, as a
//! bind mount is, a change that another machine makes in a network file
//! system, and a write to a font through a hard link elsewhere. The same
//! goes for a directory whose watch could not be added, past the user's
//! watch limit or for want of permission, which [`Watcher::unwatched`]
//! counts. So every update goes the ways afresh. Any event names the whole
//! set changed, so a full queue costs only a rescan. Entries of a font
//! directory whose names start with `.` are ignored, as the walk skips them;
//! those on a way are not, whatever their names. Watches are kept by
//! descriptor, which the kernel gives per directory, so a directory reached
//! by two paths, through a mount or after a rename, is one watch under its
//! latest path.
//!
//! The standard library has no inotify, so this module declares the C
//! library's `inotify_init1`, `inotify_add_watch`, and `inotify_rm_watch`.

use std::collections::HashMap;
use std::ffi::{CString, OsStr, OsString, c_char, c_int};
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use super::FontCollection;
use super::scan::{self, Kind};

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
const IN_DONT_FOLLOW: u32 = 0x0200_0000;
const IN_ISDIR: u32 = 0x4000_0000;

/// What a watch reports: entries added, removed, renamed, or rewritten,
/// permissions changed, which can make a font readable or no longer so, and
/// the directory itself removed or renamed, which its own directory reports
/// too, unless this process may enter that one but not list it, and so not
/// watch it. A link that took a directory's place is not followed. One mask
/// for every role, since the kernel keeps one mask per directory.
const MASK: u32 = IN_ATTRIB
    | IN_CLOSE_WRITE
    | IN_MOVED_FROM
    | IN_MOVED_TO
    | IN_CREATE
    | IN_DELETE
    | IN_DELETE_SELF
    | IN_MOVE_SELF
    | IN_ONLYDIR
    | IN_DONT_FOLLOW;

/// The most links the kernel follows on the way to one path (`MAXSYMLINKS`).
const MAX_LINKS: usize = 40;

/// The size of an event's fixed part: watch, mask, cookie, name length.
const EVENT: usize = 16;

/// An inotify descriptor watching a collection's directories.
pub struct Watcher {
    file: File,
    watches: HashMap<c_int, Watch>,
    /// The number of the last pass over the ways, from 1. A pass marks what
    /// it comes to with its number and drops the rest.
    pass: u64,
    /// When a pass last made an event count as a change that did not before.
    added: Option<Instant>,
    /// Whether something changed that no event told of.
    missed: bool,
    /// Directories, walked or on a way, whose watch could not be added at
    /// the last update and since.
    pub unwatched: usize,
}

/// A watched directory, and which of its events are changes.
#[derive(Default)]
struct Watch {
    /// The path it was last added under.
    path: PathBuf,
    /// The last pass that came to it.
    reached: u64,
    /// The last pass that came to it as a font directory, all but its hidden
    /// entries walked; 0 where it is none.
    walked: u64,
    /// The entries that ways take here, each with the last pass that did.
    taken: HashMap<OsString, u64>,
}

impl Watch {
    /// Whether a walk comes to its entry `name`. O(1).
    fn walks(&self, name: &OsStr) -> bool {
        self.walked != 0 && name.as_bytes().first() != Some(&b'.')
    }

    /// Whether an event of its entry `name` is a change. One without a name
    /// is of the directory itself: it was removed or renamed, its
    /// permissions changed, which can hide what lies below it, or its file
    /// system was unmounted. O(name length) expected.
    fn reports(&self, name: &OsStr) -> bool {
        name.is_empty() || self.walks(name) || self.taken.contains_key(name)
    }
}

/// A pass over the ways: the directories it comes to, as a tree whose paths
/// are free of links and of `..`, so that each is watched, and each directory
/// and link on the ways looked at, once, whatever ways and texts of links
/// lead there.
struct Ways<'a> {
    watcher: &'a mut Watcher,
    /// The first is `/`.
    directories: Vec<Directory>,
}

struct Directory {
    path: PathBuf,
    /// Where `..` leads: the directory's own directory, and `/` from `/`.
    parent: usize,
    /// Its watch, once asked for; then `None` where the kernel refused it.
    watch: Option<Option<c_int>>,
    /// Its entries that ways go on from.
    entries: HashMap<OsString, Entry>,
}

#[derive(Clone)]
enum Entry {
    Directory(usize),
    Link(Rc<Path>),
}

impl Ways<'_> {
    /// Adds the directory at `path`, in `parent`. O(1) amortised.
    fn enter(&mut self, path: PathBuf, parent: usize) -> usize {
        self.directories.push(Directory {
            path,
            parent,
            watch: None,
            entries: HashMap::new(),
        });
        self.directories.len() - 1
    }

    /// Goes the way of `path`, from the directory `at` when it is relative;
    /// the directory it leads to, if any. O(b) expected for the b bytes of
    /// `path` and of the links' texts it goes through, so at most
    /// [`MAX_LINKS`] + 1 paths' length, plus O(as for [`Ways::take`]) for
    /// each directory and link that no way took before, and for its end.
    fn go(&mut self, path: &[u8], at: usize) -> Option<usize> {
        let mut links = MAX_LINKS;
        self.follow(path, at, &mut links)
    }

    /// [`Ways::go`] with `links` links left, of which it takes those it
    /// goes through.
    fn follow(&mut self, path: &[u8], mut at: usize, links: &mut usize) -> Option<usize> {
        if path.first() == Some(&b'/') {
            at = 0;
        }
        for name in path.split(|&byte| byte == b'/') {
            if matches!(name, b"" | b".") {
                continue;
            }
            if name == b".." {
                at = self.directories[at].parent;
                continue;
            }
            let name = OsStr::from_bytes(name);
            let entry = match self.directories[at].entries.get(name) {
                Some(entry) => entry.clone(),
                None => self.take(at, name)?,
            };
            at = match entry {
                Entry::Directory(directory) => directory,
                Entry::Link(target) => {
                    *links = links.checked_sub(1)?;
                    self.follow(target.as_os_str().as_bytes(), at, links)?
                }
            };
        }
        Some(at)
    }

    /// Goes the way of each link in the font directory `dir`, which is `at`
    /// and whose own entries, the links among them, are watched. O(e) for
    /// its e entries, plus O(as for [`Ways::go`]) for each link.
    fn go_links(&mut self, dir: &scan::Directory, at: usize) {
        // Links often point into the directory that the one before did.
        let (mut last, mut led) = (Vec::new(), Some(at));
        for (name, kind) in dir.entries.iter() {
            if kind != Kind::Link {
                continue;
            }
            let Ok(target) = fs::read_link(child(&dir.path, name)) else {
                continue;
            };
            let target = target.as_os_str().as_bytes();
            let slash = target.iter().rposition(|&byte| byte == b'/');
            let (into, name) = target.split_at(slash.map_or(0, |slash| slash + 1));
            if into != last {
                led = self.go(into, at);
                last = into.to_owned();
            }
            if let Some(led) = led {
                self.go(name, led);
            }
        }
    }

    /// Takes the entry `name` of the directory `at`, whose every change is
    /// reported from now on: what it is, unless a way ends there. O(path
    /// length) expected, with up to three system calls.
    fn take(&mut self, at: usize, name: &OsStr) -> Option<Entry> {
        // Watched before the look, so that any change after it is an event.
        if let Some(watch) = self.watch(at) {
            self.watcher.take(watch, name);
        }
        let path = child(&self.directories[at].path, name);
        let found = fs::symlink_metadata(&path);
        #[cfg(test)]
        if let Some(looked) = tests::LOOKED.get() {
            looked(&path);
        }
        let found = found.ok()?;
        let entry = if found.is_dir() {
            Entry::Directory(self.enter(path, at))
        } else if found.is_symlink() {
            Entry::Link(fs::read_link(&path).ok()?.into())
        } else {
            return None;
        };
        let entries = &mut self.directories[at].entries;
        entries.insert(name.to_owned(), entry.clone());
        Some(entry)
    }

    /// The watch of the directory `at`, `None` when the kernel refuses it.
    /// O(path length) expected the first time, then O(1).
    fn watch(&mut self, at: usize) -> Option<c_int> {
        let directory = &mut self.directories[at];
        *directory
            .watch
            .get_or_insert_with(|| self.watcher.reach(&directory.path))
    }
}

/// The path of the entry `name` of `dir`: `dir.join(name)` in one
/// allocation. O(path length).
fn child(dir: &Path, name: &OsStr) -> PathBuf {
    let mut path = PathBuf::with_capacity(dir.as_os_str().len() + 1 + name.len());
    path.push(dir);
    path.push(name);
    path
}

/// Adds the kernel's watch of `dir` to `inotify`, or refreshes it; its
/// descriptor, `None` when the kernel refuses it. O(path length).
fn add(inotify: &File, dir: &Path) -> Option<c_int> {
    let path = CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: the descriptor is open while `inotify` lives, and `path` is a
    // NUL-terminated string that outlives the call.
    let wd = unsafe { inotify_add_watch(inotify.as_raw_fd(), path.as_ptr(), MASK) };
    #[cfg(test)]
    let wd = tests::limited(inotify, wd);
    (wd >= 0).then_some(wd)
}

/// Drops the kernel's watch `wd` of `inotify`, which queues an event.
fn remove(inotify: &File, wd: c_int) {
    // SAFETY: the descriptor is open while `inotify` lives; a watch
    // descriptor the kernel no longer knows is an error the call reports and
    // changes nothing.
    unsafe {
        inotify_rm_watch(inotify.as_raw_fd(), wd);
    }
}

impl Watcher {
    /// A descriptor watching every directory `collection` walked, and the
    /// ways to them; what changed since its scan began is reported as
    /// [`Watcher::update`] says. O(as for [`Watcher::update`]).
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
            pass: 0,
            added: None,
            missed: false,
            unwatched: 0,
        };
        watcher.update(collection);
        Ok(watcher)
    }

    /// Watches the directories `collection` walked, the ways to them and to
    /// its roots, and those to what the links in its directories point to,
    /// and drops every other watch, as after a rescan.
    ///
    /// What an update adds reports only what changes from then on. So when
    /// one added anything since the collection's scan began, the font
    /// directories are walked again, now that all are watched. If they are
    /// not as the scan left them, or only reading a file could tell, the
    /// descriptor becomes readable and [`Watcher::read`] reports a change.
    ///
    /// O(b) expected for the b bytes of the paths of the directories walked,
    /// the roots, and the links, and of the texts of the links on their
    /// ways, at most 41 paths' length for each of them, which is what the
    /// kernel goes through to look at each once; plus O(path length) and a
    /// few system calls for each way and for each directory and link on the
    /// ways; plus, for the walk, O(as for [`FontCollection::rescan`])
    /// without reading a file.
    pub fn update(&mut self, collection: &FontCollection) {
        // At the limit of watches, what the first pass drops makes room for
        // what it was refused. A second pass watches that, going the ways
        // again, as a directory is watched before its entries are looked at.
        for _ in 0..2 {
            let dropped = self.watch_ways(collection);
            if self.unwatched == 0 || !dropped {
                break;
            }
        }
        if self.added >= Some(collection.began) && !collection.is_current() {
            self.missed = true;
        }
        if self.missed {
            self.wake();
        }
    }

    /// Passes over the ways, watching the directories they come to, and drops
    /// every other watch; whether there were any. O(as for
    /// [`Watcher::update`]) without the walk.
    fn watch_ways(&mut self, collection: &FontCollection) -> bool {
        self.pass += 1;
        self.unwatched = 0;
        let mut ways = Ways {
            watcher: self,
            directories: Vec::new(),
        };
        ways.enter(PathBuf::from("/"), 0);
        for dir in &collection.index.directories {
            // Where it is gone since the scan, an earlier watch tells of it,
            // or the walk that follows an added one finds it so.
            let Some(at) = ways.go(dir.path.as_os_str().as_bytes(), 0) else {
                continue;
            };
            let watch = ways.watch(at);
            if watch.is_some_and(|watch| ways.watcher.walk(watch)) {
                ways.watcher.added = Some(Instant::now());
            }
            ways.go_links(dir, at);
        }
        for root in collection.roots() {
            ways.go(root.as_os_str().as_bytes(), 0);
        }
        self.sweep()
    }

    /// The watch of `dir`, added or kept, under this path from now on;
    /// `None` when the kernel refuses it, which is counted. O(path length)
    /// expected.
    fn reach(&mut self, dir: &Path) -> Option<c_int> {
        let Some(wd) = add(&self.file, dir) else {
            self.unwatched += 1;
            return None;
        };
        let watch = self.watches.entry(wd).or_default();
        watch.path = dir.to_owned();
        watch.reached = self.pass;
        Some(wd)
    }

    /// Makes every event of the directory `watch` a change, but one of a
    /// hidden entry; whether it was none before. O(1) expected.
    fn walk(&mut self, watch: c_int) -> bool {
        let Some(watch) = self.watches.get_mut(&watch) else {
            return false;
        };
        std::mem::replace(&mut watch.walked, self.pass) == 0
    }

    /// Makes an event of the entry `name` of the directory `watch` a change.
    /// O(name length) expected.
    fn take(&mut self, watch: c_int, name: &OsStr) {
        let Some(watch) = self.watches.get_mut(&watch) else {
            return;
        };
        if let Some(taken) = watch.taken.get_mut(name) {
            *taken = self.pass;
            return;
        }
        if !watch.walks(name) {
            self.added = Some(Instant::now());
        }
        watch.taken.insert(name.to_owned(), self.pass);
    }

    /// Drops the watches, and in those kept the entries, that the last pass
    /// did not come to; whether there were any such watches. O(d + e) for d
    /// watches and e entries.
    fn sweep(&mut self) -> bool {
        let (inotify, pass) = (&self.file, self.pass);
        let before = self.watches.len();
        self.watches.retain(|&wd, watch| {
            if watch.reached != pass {
                remove(inotify, wd);
                return false;
            }
            if watch.walked != pass {
                watch.walked = 0;
            }
            watch.taken.retain(|_, taken| *taken == pass);
            true
        });
        self.watches.len() < before
    }

    /// Makes the descriptor readable, which only an event does, by dropping
    /// a watch and adding it again; what changes between the two comes before
    /// the rescan this calls for. O(path length).
    fn wake(&mut self) {
        let Some(&wd) = self.watches.keys().next() else {
            return;
        };
        remove(&self.file, wd);
        let Some(watch) = self.watches.remove(&wd) else {
            return;
        };
        match add(&self.file, &watch.path) {
            Some(wd) => {
                self.watches.insert(wd, watch);
            }
            None => self.unwatched += 1,
        }
    }

    /// Takes the queued events, watching directories created or moved
    /// into a font directory and the real directories below them; whether a
    /// font directory or a way changed, which calls for a rescan begun after
    /// this. Never blocks. O(e + n) for e events and n new directories.
    pub fn read(&mut self) -> io::Result<bool> {
        let mut changed = false;
        let mut buffer = [0u8; 4096];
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
    /// counts as a change. O(events) expected.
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
            let name = OsStr::from_bytes(name);
            if !watch.reports(name) {
                continue;
            }
            changed = true;
            if watch.walks(name) && mask & IN_ISDIR != 0 && mask & (IN_CREATE | IN_MOVED_TO) != 0 {
                created.push(watch.path.join(name));
            }
        }
        changed
    }

    /// Watches `dir` and the real directories below it, not following
    /// links, which the next update follows as the walk does, and not
    /// descending into a font directory already watched. O(path length +
    /// directories below).
    fn watch_tree(&mut self, dir: PathBuf) {
        // Since its event, a link may have taken the place of one above it.
        if !fs::canonicalize(&dir).is_ok_and(|real| real == dir) {
            return;
        }
        let mut stack = vec![dir];
        while let Some(dir) = stack.pop() {
            // One already watched as a font directory has its tree watched.
            if !self.reach(&dir).is_some_and(|watch| self.walk(watch)) {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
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

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local! {
        /// What this thread's watchers do after each look at an entry of a
        /// way, to change files in between.
        pub(crate) static LOOKED: Cell<Option<fn(&Path)>> = const { Cell::new(None) };

        /// The most watches each of this thread's watchers may have, as the
        /// kernel limits those of a user.
        pub(crate) static LIMIT: Cell<usize> = const { Cell::new(usize::MAX) };
    }

    /// `wd`, which the kernel gave for a directory of `inotify`, or −1, its
    /// watch dropped, where it goes past [`LIMIT`]. O(watches).
    pub(super) fn limited(inotify: &File, wd: c_int) -> c_int {
        if LIMIT.get() == usize::MAX || held(inotify) <= LIMIT.get() {
            return wd;
        }
        remove(inotify, wd);
        -1
    }

    /// How many watches the kernel holds for `inotify`. O(watches).
    pub(crate) fn held(inotify: &impl AsRawFd) -> usize {
        let info = format!("/proc/self/fdinfo/{}", inotify.as_raw_fd());
        let info = fs::read_to_string(info).unwrap();
        info.lines()
            .filter(|line| line.starts_with("inotify "))
            .count()
    }
}

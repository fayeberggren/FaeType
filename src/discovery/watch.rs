//! Font directory watching (`docs/design.md`, Discovery, Starting and
//! watching): a collection that follows its font directories and its
//! configuration through one inotify descriptor.
//!
//! The caller polls [`Watcher`]'s descriptor in its event loop. When it is
//! readable, [`Watcher::read`] takes the events and says whether one tells of
//! a change, and [`Watcher::rescan`], on a thread of the caller's choice, looks
//! at what changed.
//!
//! One rule keeps every change: a scan looks at nothing before a watch
//! reports each later change of what it finds. So what a scan found holds until
//! an event says otherwise, and a rescan looks again only where one did. An
//! event of an entry of a font directory names a file, a directory, or a link
//! there: a rescan looks at that, at all below it, and at its directory. Any
//! other event may change what lies elsewhere, and so the next rescan looks at
//! everything, as it does where events were lost, where the kernel refused a
//! watch, and where something could not be read.
//!
//! What a scan finds at a path depends on each directory and link the kernel
//! passes from `/` to it. On these ways, to the font directories, to what links
//! in them point to, and to the configuration files, a directory is watched for
//! the entry the way takes, there or not: `~/.fonts` is made when the first
//! font is installed. An event of any other entry there, as of a file in the
//! home directory, is no change, nor is one of an entry of a font directory
//! whose name starts with `.`, which walks skip.
//!
//! A font written in place is looked at once its writer closes it. inotify does
//! not tell of a file system mounted over a directory, of one unmounted there
//! but still mounted elsewhere, as a bind mount is, of a change that another
//! machine makes in a network file system, or of a write to a font through
//! another hard link to it. Of a font truncated, or given another modification
//! time alone, without being opened for writing, it tells only in an event that
//! comes with every write to a file too, and so is not asked for. Only a look at
//! everything finds these, for which a caller that knows of one asks with
//! [`Watcher::distrust`].
//!
//! The standard library has no inotify, so this module declares the C
//! library's `inotify_init1`, `inotify_add_watch`, and `inotify_rm_watch`.

use std::collections::{HashMap, HashSet};
use std::ffi::{CString, OsStr, OsString, c_char, c_int};
use std::fs::{self, File};
use std::io::{self, Read};
use std::mem;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::scan::Kind;
use super::{FontCollection, Options};

unsafe extern "C" {
    pub(crate) fn inotify_init1(flags: c_int) -> c_int;
    pub(crate) fn inotify_add_watch(fd: c_int, path: *const c_char, mask: u32) -> c_int;
    fn inotify_rm_watch(fd: c_int, wd: c_int) -> c_int;
}

/// `O_NONBLOCK`, whose value these architectures share.
pub(super) const O_NONBLOCK: Option<c_int> = match cfg!(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "riscv64",
    target_arch = "loongarch64",
)) {
    true => Some(0o4000),
    false => None,
};

/// `IN_NONBLOCK` and `IN_CLOEXEC`: [`O_NONBLOCK`] and `O_CLOEXEC`, which the
/// same architectures share; elsewhere there is no watcher.
pub(crate) const FLAGS: Option<c_int> = match O_NONBLOCK {
    Some(flag) => Some(flag | 0o2_000_000),
    None => None,
};

/// The inotify event bits discovery reads (`<sys/inotify.h>`).
const IN_ATTRIB: u32 = 0x4;
const IN_CLOSE_WRITE: u32 = 0x8;
const IN_MOVED_FROM: u32 = 0x40;
const IN_MOVED_TO: u32 = 0x80;
const IN_CREATE: u32 = 0x100;
const IN_DELETE: u32 = 0x200;
const IN_MOVE_SELF: u32 = 0x800;
const IN_Q_OVERFLOW: u32 = 0x4000;

/// What a watch reports: entries added, removed, renamed, or rewritten,
/// permissions changed, which can make a font readable or no longer so, and
/// the directory itself renamed. That it was removed or its file system
/// unmounted, which ends the watch, every watch reports. A directory's own
/// directory reports most of this too, unless this process may enter that one
/// but not list it, and so not watch it. One mask for every role, since the
/// kernel keeps one mask per directory.
const MASK: u32 =
    IN_ATTRIB | IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_MOVE_SELF;

/// The size of an event's fixed part: watch, mask, cookie, name length.
const EVENT: usize = 16;

/// A collection that follows its font directories and its configuration.
pub struct Watcher {
    collection: Arc<FontCollection>,
    watches: Watches,
}

/// The kernel's watches of what a collection's scans find, and what events
/// told since the last of them.
pub(super) struct Watches {
    inotify: File,
    /// The directories on the ways and those walked, the first of them `/`.
    directories: Vec<Directory>,
    /// The directories of each watch: several where several paths lead to
    /// one, as through a bind mount.
    by_watch: HashMap<c_int, Vec<usize>>,
    /// The places of the font directories, by the paths that walks come to
    /// them by.
    fonts: HashMap<OsString, usize>,
    /// Whether the scan under way, or else the next, looks at everything.
    pub everything: bool,
    /// Whether an event told of a change since the last scan began.
    changed: bool,
    /// Directories whose watch the kernel refused.
    unwatched: usize,
    /// Watches from before the scan under way, needed again or not.
    old: Vec<c_int>,
}

struct Directory {
    /// Its path, free of links and of `..`.
    path: PathBuf,
    /// Where `..` leads: the directory's own directory, and `/` from `/`.
    parent: usize,
    /// The entries that ways take, each with the directory it leads to, if
    /// any.
    ways: HashMap<OsString, Option<usize>>,
    /// Whether it is a directory of configuration files.
    configuration: bool,
    /// Where it is a font directory.
    fonts: Option<FontDirectory>,
}

pub(super) struct FontDirectory {
    /// Its device and inode.
    pub id: (u64, u64),
    /// Its entries that events told of since the last scan.
    pub named: HashSet<OsString>,
}

impl Watcher {
    /// Starts as [`FontCollection::scan`] does, watching what a scan finds. Where
    /// the cache still holds, nothing is scanned, and so nothing watched yet:
    /// then the descriptor is readable at once, and [`Watcher::read`] says that a
    /// rescan is due, which watches and looks at everything. An error where the
    /// process gets no inotify descriptor. O(as for [`FontCollection::scan`]).
    pub fn new(options: Options) -> io::Result<Watcher> {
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
        let mut watches = Watches {
            inotify: File::from(fd),
            directories: Vec::new(),
            by_watch: HashMap::new(),
            fonts: HashMap::new(),
            everything: true,
            changed: true,
            unwatched: 0,
            old: Vec::new(),
        };
        let collection = Arc::new(FontCollection::scan_with(options, Some(&mut watches)));
        if watches.changed {
            watches.wake();
        }
        Ok(Watcher {
            collection,
            watches,
        })
    }

    /// The collection as the last scan found it.
    pub fn collection(&self) -> &Arc<FontCollection> {
        &self.collection
    }

    /// The directories, of fonts or on a way, that the kernel refused to watch,
    /// past the user's limit of watches or for want of permission. While there
    /// are any, a change in them is found only once another is reported.
    pub fn unwatched(&self) -> usize {
        self.watches.unwatched
    }

    /// Takes the queued events; whether a rescan is due, since one of them, or
    /// of those read since the last rescan, may change the collection. Never
    /// blocks. O(l) expected for events of l bytes.
    pub fn read(&mut self) -> io::Result<bool> {
        let mut buffer = [0; 4096];
        loop {
            match self.watches.inotify.read(&mut buffer) {
                Ok(0) => break,
                Ok(length) => self.watches.take_events(&buffer[..length]),
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(self.watches.changed)
    }

    /// Scans again where events told of changes, keeping the faces loaded from
    /// unchanged files; the new collection, or `None` when nothing changed. As
    /// for [`FontCollection::rescan`], a directory or file modified within two
    /// seconds before a scan, or after it, is checked again when looked at, so
    /// a rescan can return a new collection even when nothing changed since. It
    /// blocks. Events that come meanwhile wait for the next [`Watcher::read`],
    /// so leave the descriptor out of your event loop until it returns.
    ///
    /// O(n log n) in memory for n files and faces, with system calls only for
    /// the entries events named, what is new below them, and their directories;
    /// or O(as for [`FontCollection::rescan`]) where it looks at everything.
    pub fn rescan(&mut self) -> Option<Arc<FontCollection>> {
        let collection = self.collection.rescan_with(Some(&mut self.watches))?;
        self.collection = Arc::new(collection);
        Some(Arc::clone(&self.collection))
    }

    /// Makes a rescan due that looks at everything, as after a mount, of which
    /// `/proc/self/mountinfo` tells whoever polls it for `POLLPRI`. The
    /// watcher's descriptor does not become readable for it, so call
    /// [`Watcher::rescan`] yourself.
    pub fn distrust(&mut self) {
        (self.watches.everything, self.watches.changed) = (true, true);
    }
}

impl Watches {
    /// Notes what the events in `data` tell. O(length) expected, for watches
    /// of one directory each.
    fn take_events(&mut self, mut data: &[u8]) {
        while data.len() >= EVENT {
            let field = |at: usize| u32::from_ne_bytes(data[at..at + 4].try_into().expect("4"));
            let (wd, mask, length) = (field(0) as c_int, field(4), field(12) as usize);
            let Some(name) = data.get(EVENT..EVENT + length) else {
                break;
            };
            let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(name.len())];
            data = &data[EVENT + length..];
            if mask & IN_Q_OVERFLOW != 0 {
                (self.everything, self.changed) = (true, true);
            }
            let hidden = name.first() == Some(&b'.');
            let name = OsStr::from_bytes(name);
            for &at in self.by_watch.get(&wd).into_iter().flatten() {
                let directory = &mut self.directories[at];
                // One without a name is of the directory itself: it was
                // removed or renamed, its permissions changed, which can hide
                // what lies below it, or its file system was unmounted.
                if name.is_empty()
                    || directory.ways.contains_key(name)
                    || directory.configuration && !hidden
                {
                    (self.everything, self.changed) = (true, true);
                } else if let Some(fonts) = directory.fonts.as_mut().filter(|_| !hidden) {
                    fonts.named.insert(name.to_owned());
                    self.changed = true;
                }
            }
        }
    }

    /// Makes the descriptor readable: a watch that goes queues an event, which
    /// tells of no directory. O(1).
    fn wake(&mut self) {
        match add(&self.inotify, Path::new("/")) {
            Some(wd) => remove(&self.inotify, wd),
            None => self.unwatched += 1,
        }
    }

    /// Begins a scan: one of everything makes every watch again. O(w) for the w
    /// watches it drops.
    pub fn begin(&mut self) {
        self.changed = false;
        if self.everything {
            self.old.extend(self.by_watch.drain().map(|(wd, _)| wd));
            self.directories.clear();
            self.fonts.clear();
            self.unwatched = 0;
            self.add(PathBuf::from("/"), 0);
        }
    }

    /// Ends a scan, which could read everything, or not. O(w) for w watches
    /// from before it.
    pub fn end(&mut self, complete: bool) {
        self.drop_old();
        self.everything = !complete || self.unwatched > 0;
    }

    /// Drops the watches from before the scan under way that it has not made
    /// again.
    fn drop_old(&mut self) {
        for wd in mem::take(&mut self.old) {
            if !self.by_watch.contains_key(&wd) {
                remove(&self.inotify, wd);
            }
        }
    }

    /// Adds the directory at `path`, in `parent`, and watches it. O(path
    /// length) expected.
    fn add(&mut self, path: PathBuf, parent: usize) -> usize {
        let mut wd = add(&self.inotify, &path);
        if wd.is_none() && !self.old.is_empty() {
            // At the limit of watches, the old ones make room.
            self.drop_old();
            wd = add(&self.inotify, &path);
        }
        let at = self.directories.len();
        match wd {
            Some(wd) => self.by_watch.entry(wd).or_default().push(at),
            None => self.unwatched += 1,
        }
        self.directories.push(Directory {
            path,
            parent,
            ways: HashMap::new(),
            configuration: false,
            fonts: None,
        });
        at
    }

    /// The font directory that the last walk came to by `path`, if any, with
    /// its place. O(path length) expected.
    pub fn known(&mut self, path: &Path) -> Option<(usize, &mut FontDirectory)> {
        let &place = self.fonts.get(path.as_os_str())?;
        Some((place, self.directories[place].fonts.as_mut()?))
    }

    /// Notes that a walk came to the directory `place`, of the device and
    /// inode `id`, by `path`. O(path length) expected.
    pub fn walked(&mut self, place: usize, path: &Path, id: (u64, u64)) {
        let named = HashSet::new();
        self.directories[place].fonts = Some(FontDirectory { id, named });
        self.fonts.insert(path.as_os_str().to_owned(), place);
    }

    /// Watches the way of a configuration file, or of a directory of them and
    /// the entries of that. O(as for [`Watches::go`]).
    pub fn configuration(&mut self, path: &Path) {
        if let Some(at) = self.go(path) {
            self.directories[at].configuration = true;
        }
    }

    /// Goes the way of the absolute `path`; the directory it leads to, if any.
    /// O(as for [`Watches::go_from`]).
    pub fn go(&mut self, path: &Path) -> Option<usize> {
        self.go_from(0, path.as_os_str())
    }

    /// Goes to the entry `name`, of `kind`, of the directory `at` as a walk
    /// does; the directory it is or leads to, if any. O(path length) expected
    /// for a directory, O(as for [`Watches::go_from`]) for a link.
    pub fn enter(&mut self, at: usize, name: &OsStr, kind: Kind) -> Option<usize> {
        match kind {
            Kind::Directory => Some(self.add(self.directories[at].path.join(name), at)),
            Kind::Link => self.go_from(at, name),
            Kind::File | Kind::Other => None,
        }
    }

    /// Goes the way of `path` from the directory `at`, and those of the links
    /// on it; the directory it leads to, if any. Every change on them is
    /// reported from now on. O(b) expected for the b bytes of `path` and of the
    /// texts of the links it is the first to take, plus O(path length) and up
    /// to three system calls for each entry it is the first to take.
    fn go_from(&mut self, mut at: usize, path: &OsStr) -> Option<usize> {
        // The path, and the text of each entry the way is in the middle of.
        let mut texts = vec![Text {
            bytes: path.as_bytes().to_vec(),
            gone: 0,
            of: None,
        }];
        while let Some(text) = texts.last_mut() {
            let rest = &text.bytes[text.gone..];
            if rest.is_empty() {
                // The entry leads here.
                if let Some((directory, name)) = text.of.take() {
                    self.directories[directory].ways.insert(name, Some(at));
                }
                texts.pop();
                continue;
            }
            if text.gone == 0 && rest[0] == b'/' {
                at = 0;
            }
            let end = rest.iter().position(|&byte| byte == b'/');
            let name = OsStr::from_bytes(&rest[..end.unwrap_or(rest.len())]);
            text.gone += end.map_or(rest.len(), |end| end + 1);
            match name.as_bytes() {
                b"" | b"." => {}
                b".." => at = self.directories[at].parent,
                _ => match self.directories[at].ways.get(name) {
                    Some(&led) => at = led?,
                    None => {
                        let text = self.take(&mut at, name.to_owned())?;
                        texts.push(text);
                    }
                },
            }
        }
        Some(at)
    }

    /// Takes the entry `name` of the directory `at` on a way for the first
    /// time, into the directory it is, or else along its text as a link.
    fn take(&mut self, at: &mut usize, name: OsString) -> Option<Text> {
        // It leads nowhere until its end is found, and so not on its own way.
        let directory = &mut self.directories[*at];
        directory.ways.insert(name.clone(), None);
        let path = directory.path.join(&name);
        let of = Some((*at, name));
        let found = fs::symlink_metadata(&path);
        #[cfg(test)]
        tests::looked(&path);
        let found = found.ok()?;
        let bytes = if found.is_dir() {
            *at = self.add(path, *at);
            Vec::new()
        } else if found.is_symlink() {
            fs::read_link(&path).ok()?.into_os_string().into_vec()
        } else {
            return None;
        };
        Some(Text { bytes, gone: 0, of })
    }
}

/// A text that a way goes along.
struct Text {
    bytes: Vec<u8>,
    /// How many of them the way has gone.
    gone: usize,
    /// The entry it is of, a link or, without a text, a directory, by its
    /// directory and name.
    of: Option<(usize, OsString)>,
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

impl AsFd for Watcher {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.watches.inotify.as_fd()
    }
}

impl AsRawFd for Watcher {
    fn as_raw_fd(&self) -> RawFd {
        self.watches.inotify.as_raw_fd()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    /// What a look at a path is followed by.
    type Looked = Box<dyn FnMut(&Path)>;

    thread_local! {
        /// What this thread's scans do after each look at a path, to change
        /// files in between.
        pub(crate) static LOOKED: RefCell<Option<Looked>> = const { RefCell::new(None) };

        /// The most watches each of this thread's watchers may have, as the
        /// kernel limits those of a user.
        pub(crate) static LIMIT: Cell<usize> = const { Cell::new(usize::MAX) };
    }

    /// Tells [`LOOKED`] of a look at `path`.
    pub(crate) fn looked(path: &Path) {
        LOOKED.with_borrow_mut(|looked| looked.iter_mut().for_each(|looked| looked(path)));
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

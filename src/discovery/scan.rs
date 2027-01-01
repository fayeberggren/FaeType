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
//! are read — except in package-managed directories under `/usr/share/`,
//! where an unchanged directory keeps its previously indexed regular files
//! without per-file stats (subdirectories and links are still walked and
//! checked). Directories and files are told apart by their status-change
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

/// A walked directory: its size, modification and status-change times, whether
/// the directory entry leading to it was a symlink, its entries sorted by name,
/// and where its own files start in its index's files and how many it has,
/// which come in name order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Directory {
    pub path: PathBuf,
    pub size: u64,
    pub mtime: i64,
    pub ctime: i64,
    pub is_link: bool,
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
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    pub fn matches(&self, meta: &fs::Metadata) -> bool {
        meta.is_file()
            && meta.len() == self.size
            && mtime(meta) == self.mtime
            && ctime(meta) == self.ctime
    }

    /// Whether `stat`, of its path, is of the file it indexes: a file of
    /// its size and times. O(1).
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn matches_stat(&self, stat: &StatInfo) -> bool {
        stat.is_file()
            && stat.size == self.size
            && stat.mtime == self.mtime
            && stat.ctime == self.ctime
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

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_io {
    use std::ffi::{CString, OsStr, c_char, c_int, c_long, c_uint, c_void};
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;

    use super::{Entries, Kind, nanoseconds};

    pub(super) const AT_FDCWD: c_int = -100;
    pub(super) const AT_SYMLINK_NOFOLLOW: c_int = 0x100;
    const AT_EMPTY_PATH: c_int = 0x1000;
    pub(super) const STATX_TYPE: c_uint = 0x0001;
    pub(super) const STATX_BASIC_STATS: c_uint = 0x07ff;

    const O_RDONLY: c_int = 0;
    const O_NONBLOCK: c_int = 0o4000;
    const O_CLOEXEC: c_int = 0o2_000_000;

    #[cfg(target_arch = "x86_64")]
    const O_DIRECTORY: c_int = 0o200_000;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECTORY: c_int = 0o40_000;

    #[cfg(target_arch = "x86_64")]
    const O_NOFOLLOW: c_int = 0o400_000;
    #[cfg(target_arch = "aarch64")]
    const O_NOFOLLOW: c_int = 0o100_000;

    #[cfg(target_arch = "x86_64")]
    const SYS_GETDENTS64: c_long = 217;
    #[cfg(target_arch = "aarch64")]
    const SYS_GETDENTS64: c_long = 61;

    pub(super) const ENOENT: i32 = 2;
    pub(super) const ELOOP: i32 = 40;
    const EINTR: i32 = 4;

    const S_IFMT: u16 = 0xf000;
    const S_IFDIR: u16 = 0x4000;
    const S_IFREG: u16 = 0x8000;
    const S_IFLNK: u16 = 0xa000;

    const DT_UNKNOWN: u8 = 0;
    const DT_DIR: u8 = 4;
    const DT_REG: u8 = 8;
    const DT_LNK: u8 = 10;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct StatxTimestamp {
        tv_sec: i64,
        tv_nsec: u32,
        __reserved: i32,
    }

    /// Fixed 256-byte Linux kernel `struct statx` ABI (identical on x86_64 and
    /// aarch64).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Statx {
        stx_mask: u32,
        stx_blksize: u32,
        stx_attributes: u64,
        stx_nlink: u32,
        stx_uid: u32,
        stx_gid: u32,
        stx_mode: u16,
        __spare0: [u16; 1],
        stx_ino: u64,
        stx_size: u64,
        stx_blocks: u64,
        stx_attributes_mask: u64,
        stx_atime: StatxTimestamp,
        stx_btime: StatxTimestamp,
        stx_ctime: StatxTimestamp,
        stx_mtime: StatxTimestamp,
        stx_rdev_major: u32,
        stx_rdev_minor: u32,
        stx_dev_major: u32,
        stx_dev_minor: u32,
        stx_mnt_id: u64,
        stx_dio_mem_align: u32,
        stx_dio_offset_align: u32,
        __spare3: [u64; 12],
    }

    const _: () = {
        assert!(std::mem::size_of::<Statx>() == 256);
        assert!(std::mem::offset_of!(Statx, stx_mode) == 28);
        assert!(std::mem::offset_of!(Statx, stx_ino) == 32);
        assert!(std::mem::offset_of!(Statx, stx_size) == 40);
        assert!(std::mem::offset_of!(Statx, stx_ctime) == 96);
        assert!(std::mem::offset_of!(Statx, stx_mtime) == 112);
        assert!(std::mem::offset_of!(Statx, stx_dev_major) == 136);
        assert!(std::mem::offset_of!(Statx, stx_dev_minor) == 140);
    };

    unsafe extern "C" {
        fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
        fn statx(
            dirfd: c_int,
            pathname: *const c_char,
            flags: c_int,
            mask: c_uint,
            statxbuf: *mut Statx,
        ) -> c_int;
        fn syscall(num: c_long, ...) -> c_long;
    }

    /// Compact platform-neutral metadata extracted from `statx`.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct StatInfo {
        pub mode: u16,
        pub dev: u64,
        pub ino: u64,
        pub size: u64,
        pub mtime: i64,
        pub ctime: i64,
    }

    impl StatInfo {
        #[inline]
        pub fn is_dir(&self) -> bool {
            self.mode & S_IFMT == S_IFDIR
        }

        #[inline]
        pub fn is_file(&self) -> bool {
            self.mode & S_IFMT == S_IFREG
        }

        #[inline]
        pub fn is_symlink(&self) -> bool {
            self.mode & S_IFMT == S_IFLNK
        }

        #[inline]
        pub fn id(&self) -> (u64, u64) {
            (self.dev, self.ino)
        }
    }

    #[inline]
    fn mkdev(major: u32, minor: u32) -> u64 {
        (u64::from(major & 0xfff) << 8)
            | (u64::from(major & !0xfff) << 32)
            | u64::from(minor & 0xff)
            | (u64::from(minor & !0xff) << 12)
    }

    fn from_statx(sx: &Statx) -> StatInfo {
        let ctime = {
            #[cfg(test)]
            if super::tests::IN_IMAGE.get() {
                0
            } else {
                nanoseconds(sx.stx_ctime.tv_sec, i64::from(sx.stx_ctime.tv_nsec))
            }
            #[cfg(not(test))]
            nanoseconds(sx.stx_ctime.tv_sec, i64::from(sx.stx_ctime.tv_nsec))
        };
        StatInfo {
            mode: sx.stx_mode,
            dev: mkdev(sx.stx_dev_major, sx.stx_dev_minor),
            ino: sx.stx_ino,
            size: sx.stx_size,
            mtime: nanoseconds(sx.stx_mtime.tv_sec, i64::from(sx.stx_mtime.tv_nsec)),
            ctime,
        }
    }

    /// Invokes `f` with a NUL-terminated path pointer using an uninitialised
    /// 256 B stack buffer (writing only `bytes` and its NUL) to avoid per-entry
    /// heap allocations and stack zeroing. Rejects embedded NULs. O(bytes.len()).
    #[inline]
    fn with_cstr<T>(bytes: &[u8], f: impl FnOnce(*const c_char) -> io::Result<T>) -> io::Result<T> {
        if bytes.contains(&0) {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        if bytes.len() < 256 {
            let mut stack = [std::mem::MaybeUninit::<u8>::uninit(); 256];
            // SAFETY: `bytes.len() < 256`, `bytes` does not overlap `stack`,
            // and we write the trailing NUL before reading as a C string.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    stack.as_mut_ptr().cast::<u8>(),
                    bytes.len(),
                );
                stack[bytes.len()].write(0);
            }
            f(stack.as_ptr().cast::<c_char>())
        } else {
            let cstr =
                CString::new(bytes).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
            f(cstr.as_ptr())
        }
    }

    /// RAII wrapper around an open directory descriptor (`O_DIRECTORY | O_CLOEXEC`).
    pub(super) struct DirFd(OwnedFd);

    impl DirFd {
        /// Opens directory `name` relative to `parent` (or `AT_FDCWD` when `None`).
        pub fn open_at(parent: Option<&DirFd>, name: &OsStr) -> io::Result<DirFd> {
            let dfd = parent.map_or(AT_FDCWD, |p| p.0.as_raw_fd());
            let fd = with_cstr(name.as_bytes(), |ptr| {
                loop {
                    // SAFETY: `dfd` is `AT_FDCWD` or an open dirfd; `ptr` is valid,
                    // NUL-terminated for the call; `openat` returns a new fd or -1.
                    let fd = unsafe { openat(dfd, ptr, O_RDONLY | O_DIRECTORY | O_CLOEXEC) };
                    if fd >= 0 {
                        return Ok(fd);
                    }
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() != Some(EINTR) {
                        return Err(err);
                    }
                }
            })?;
            // SAFETY: `fd` was just returned by `openat` and is uniquely owned here.
            Ok(DirFd(unsafe { OwnedFd::from_raw_fd(fd) }))
        }

        /// Queries `statx` directly on this open directory descriptor.
        pub fn stat(&self) -> io::Result<StatInfo> {
            // SAFETY: `Statx` is a plain-old-data C struct valid when zeroed.
            let mut sx: Statx = unsafe { std::mem::zeroed() };
            let empty = b"\0";
            loop {
                // SAFETY: `self.0` is open; `empty` is NUL-terminated; `sx` points
                // to a writable 256-byte `Statx` struct.
                let rc = unsafe {
                    statx(
                        self.0.as_raw_fd(),
                        empty.as_ptr().cast::<c_char>(),
                        AT_EMPTY_PATH,
                        STATX_BASIC_STATS,
                        &mut sx,
                    )
                };
                if rc >= 0 {
                    return Ok(from_statx(&sx));
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(EINTR) {
                    return Err(err);
                }
            }
        }

        /// Opens regular file `name` inside this directory with `O_NONBLOCK` so
        /// pipes never block; sets `O_NOFOLLOW` when `follow` is false.
        pub fn open_file(&self, name: &OsStr, follow: bool) -> io::Result<File> {
            let mut flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC;
            if !follow {
                flags |= O_NOFOLLOW;
            }
            let dfd = self.0.as_raw_fd();
            let fd = with_cstr(name.as_bytes(), |ptr| {
                loop {
                    // SAFETY: `dfd` is an open dirfd; `ptr` is valid, NUL-terminated
                    // for the call; `openat` returns a new fd or -1.
                    let fd = unsafe { openat(dfd, ptr, flags) };
                    if fd >= 0 {
                        return Ok(fd);
                    }
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() != Some(EINTR) {
                        return Err(err);
                    }
                }
            })?;
            // SAFETY: `fd` was just returned by `openat` and is uniquely owned here.
            Ok(unsafe { File::from_raw_fd(fd) })
        }

        /// Lists entries using `getdents64` on this freshly opened dirfd,
        /// reusing `buf` and returning entries sorted by name without leading `.`.
        /// O(e log e) for e entries.
        pub fn list(&self, buf: &mut Vec<u8>) -> Option<Entries> {
            if buf.len() < 16 << 10 {
                buf.resize(16 << 10, 0);
            }
            let dfd = self.0.as_raw_fd();
            let mut names_buf: Vec<u8> = Vec::new();
            let mut spans: Vec<(u32, u32, Kind)> = Vec::new();
            loop {
                // SAFETY: `dfd` is an open directory fd; `buf` is a valid
                // writable buffer of `buf.len()` bytes; kernel writes at most
                // `buf.len()` bytes and returns bytes written, 0 at EOF, or -1.
                let n = unsafe {
                    syscall(
                        SYS_GETDENTS64,
                        dfd,
                        buf.as_mut_ptr().cast::<c_void>(),
                        buf.len(),
                    )
                };
                if n < 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return None;
                }
                if n == 0 {
                    break;
                }
                let n = n as usize;
                let mut pos = 0usize;
                while pos < n {
                    if pos + 19 > n {
                        return None;
                    }
                    let reclen = usize::from(u16::from_ne_bytes([buf[pos + 16], buf[pos + 17]]));
                    if reclen < 20 || pos + reclen > n {
                        return None;
                    }
                    let d_type = buf[pos + 18];
                    let name_field = &buf[pos + 19..pos + reclen];
                    let end = name_field.iter().position(|&b| b == 0)?;
                    let name = &name_field[..end];
                    pos += reclen;
                    if name.is_empty() || name[0] == b'.' {
                        continue;
                    }
                    let kind = match d_type {
                        DT_DIR => Kind::Directory,
                        DT_REG => Kind::File,
                        DT_LNK => Kind::Link,
                        DT_UNKNOWN => match statx_at(
                            Some(self),
                            OsStr::from_bytes(name),
                            AT_SYMLINK_NOFOLLOW,
                            STATX_TYPE,
                        ) {
                            Ok(st) if st.is_symlink() => Kind::Link,
                            Ok(st) if st.is_dir() => Kind::Directory,
                            Ok(st) if st.is_file() => Kind::File,
                            _ => Kind::Other,
                        },
                        _ => Kind::Other,
                    };
                    let start = names_buf.len() as u32;
                    names_buf.extend_from_slice(name);
                    spans.push((start, names_buf.len() as u32, kind));
                }
            }
            spans.sort_unstable_by(|a, b| {
                names_buf[a.0 as usize..a.1 as usize].cmp(&names_buf[b.0 as usize..b.1 as usize])
            });
            let mut out = Entries {
                names: Vec::with_capacity(names_buf.len()),
                ends: Vec::with_capacity(spans.len()),
            };
            for (start, end, kind) in spans {
                out.push(
                    OsStr::from_bytes(&names_buf[start as usize..end as usize]),
                    kind,
                );
            }
            Some(out)
        }
    }

    /// Queries `statx` on `name` relative to `dir` (or `AT_FDCWD` when `None`).
    pub(super) fn statx_at(
        dir: Option<&DirFd>,
        name: &OsStr,
        flags: c_int,
        mask: c_uint,
    ) -> io::Result<StatInfo> {
        let dfd = dir.map_or(AT_FDCWD, |p| p.0.as_raw_fd());
        // SAFETY: `Statx` is a plain-old-data C struct valid when zeroed.
        let mut sx: Statx = unsafe { std::mem::zeroed() };
        let rc = with_cstr(name.as_bytes(), |ptr| {
            loop {
                // SAFETY: `dfd` is `AT_FDCWD` or an open dirfd; `ptr` is valid,
                // NUL-terminated for the call; `sx` is a writable 256-byte `Statx`.
                let rc = unsafe { statx(dfd, ptr, flags, mask, &mut sx) };
                if rc >= 0 {
                    return Ok(rc);
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(EINTR) {
                    return Err(err);
                }
            }
        })?;
        let _ = rc;
        Ok(from_statx(&sx))
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use linux_io::StatInfo;

/// Result of opening and checking a directory on Linux.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
type LookedDir = ((u64, u64), Option<Directory>, Option<Arc<linux_io::DirFd>>);

/// Maximum simultaneously open directory descriptors during DFS walk.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const MAX_OPEN_DIRFDS: usize = 32;

/// The entries of `dir`, sorted by name, without those starting with `.`;
/// `None` where they cannot be read to the last. O(e log e) for e entries.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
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
/// [`record::read_opened`]) for each file read.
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
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        dents_buf: Vec::new(),
    };
    for root in roots {
        let place = watches.as_mut().and_then(|watches| watches.go(root));
        let path = root.clone();
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let is_link = linux_io::statx_at(
            None,
            path.as_os_str(),
            linux_io::AT_SYMLINK_NOFOLLOW,
            linux_io::STATX_TYPE,
        )
        .is_ok_and(|st| st.is_symlink());
        #[cfg(not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let is_link = fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink());
        let managed = super::in_managed_for_walk(&path);
        let mut stack = vec![Visit {
            path,
            look,
            place,
            is_link,
            managed,
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            parent_fd: None,
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            entry_name: None,
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            depth: 0,
        }];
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
    /// Whether the entry leading to this directory was a symlink.
    is_link: bool,
    /// Whether this directory lies under `/usr/share/` (its links followed).
    managed: bool,
    /// Parent directory descriptor for depth-1 `openat` (capped by `MAX_OPEN_DIRFDS`).
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    parent_fd: Option<Arc<linux_io::DirFd>>,
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    entry_name: Option<std::ffi::OsString>,
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    depth: usize,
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
    /// Reusable `getdents64` buffer across all listed directories.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    dents_buf: Vec<u8>,
}

impl Walk<'_> {
    /// Walks the directory of `visit`, and gives those below it to go on to,
    /// in name order; `None` for one that is not there or was walked before.
    /// O(l) expected for the l bytes of its entries' paths, plus
    /// O(as for [`Walk::look_at`] and [`Walk::entry`]) for what it looks at.
    fn directory(&mut self, visit: Visit, mut watches: Option<&mut Watches>) -> Option<Vec<Visit>> {
        let (path, look, mut place, is_link, managed) = (
            visit.path,
            visit.look,
            visit.place,
            visit.is_link,
            visit.managed,
        );
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let (parent_fd, entry_name, depth) = (visit.parent_fd, visit.entry_name, visit.depth);
        let at = self.places.get(path.as_os_str()).copied();
        let mut old_files = at.map_or(0..0, |at| self.old.directories[at].file_range());
        // The entries to look at, of a directory not looked at as a whole.
        let mut named = HashSet::new();
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let (id, new, mut dir_fd) = if look {
            self.look_at(
                &path,
                at,
                is_link,
                parent_fd.as_deref(),
                entry_name.as_deref(),
            )?
        } else {
            // One that the last walk did not come to stays out of the index.
            let (watched, known) = watches.as_mut()?.known(&path)?;
            named = mem::take(&mut known.named);
            if named.is_empty() {
                if !self.visited.insert(known.id) {
                    return None;
                }
                (known.id, None, None)
            } else {
                place = Some(watched);
                self.look_at(
                    &path,
                    at,
                    is_link,
                    parent_fd.as_deref(),
                    entry_name.as_deref(),
                )?
            }
        };
        #[cfg(not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let (id, new) = if look {
            self.look_at(&path, at, is_link)?
        } else {
            let (watched, known) = watches.as_mut()?.known(&path)?;
            named = mem::take(&mut known.named);
            if named.is_empty() {
                if !self.visited.insert(known.id) {
                    return None;
                }
                (known.id, None)
            } else {
                place = Some(watched);
                self.look_at(&path, at, is_link)?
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
        let dir_managed_unchanged = new.is_none()
            && managed
            && named.is_empty()
            && at.is_some_and(|at| !is_constant(self.old.directories[at].ctime));
        let (mut below, files) = (Vec::new(), self.stats.indexed());
        // Joined with nothing, it ends in `/`.
        let dir = path.join("");
        for (name, kind) in entries.iter() {
            let old = (self.old).take_file(&mut old_files, dir.as_os_str(), name);
            if dir_managed_unchanged
                && kind == Kind::File
                && let Some((old_at, old_path)) = old
                && {
                    let file = &self.old.files[old_at];
                    !file.unreadable && file.mtime != UNVERIFIED && file.mtime <= self.trusted
                }
                && self.accept.is_none_or(|accept| accept(old_path))
            {
                self.keep(old_at);
            } else if look || named.contains(name) {
                let place = watches.as_deref_mut().zip(place);
                #[cfg(all(
                    target_os = "linux",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                let child = self.entry(&dir, name, kind, old, place, &mut dir_fd, depth, managed);
                #[cfg(not(all(
                    target_os = "linux",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                let child = self.entry(&dir, name, kind, old, place, managed);
                if let Some(visit) = child {
                    below.push(visit);
                }
            } else if kind == Kind::Directory || kind == Kind::Link && old.is_none() {
                // A link that is no file may lead to a directory. One that is
                // rejected here may be known as a root.
                let path = dir.join(name);
                if self.accept.is_none_or(|accept| accept(&path)) {
                    let child_managed = if kind == Kind::Link {
                        super::in_managed_for_walk(&path)
                    } else {
                        managed
                    };
                    below.push(Visit {
                        path,
                        look,
                        place: None,
                        is_link: kind == Kind::Link,
                        managed: child_managed,
                        #[cfg(all(
                            target_os = "linux",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        ))]
                        parent_fd: None,
                        #[cfg(all(
                            target_os = "linux",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        ))]
                        entry_name: None,
                        #[cfg(all(
                            target_os = "linux",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        ))]
                        depth: depth + 1,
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
    /// device and inode, it anew where it changed, and its open `DirFd`.
    /// `None` where there is none, it was walked before, or it cannot be read.
    /// O(path length), plus O(as for [`linux_io::DirFd::list`]) where it is listed.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn look_at(
        &mut self,
        path: &Path,
        at: Option<usize>,
        is_link: bool,
        parent_fd: Option<&linux_io::DirFd>,
        entry_name: Option<&OsStr>,
    ) -> Option<LookedDir> {
        let open_res = match (parent_fd, entry_name) {
            (Some(p), Some(name)) => linux_io::DirFd::open_at(Some(p), name),
            _ => linux_io::DirFd::open_at(None, path.as_os_str()),
        };
        let dir_fd = match open_res {
            Ok(fd) => fd,
            Err(error) => {
                // ENOTDIR / ENOENT means there is no directory at `path`.
                let missing =
                    matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory);
                if !missing {
                    self.stats.retry();
                }
                return None;
            }
        };
        let stat = match dir_fd.stat() {
            Ok(stat) if stat.is_dir() => stat,
            Err(error) if error.kind() != ErrorKind::NotFound => {
                self.stats.retry();
                return None;
            }
            _ => return None,
        };
        #[cfg(test)]
        super::watch::tests::looked(path);
        let id = stat.id();
        if !self.visited.insert(id) {
            return None;
        }
        let (mtime, ctime) = (stat.mtime, stat.ctime);
        let old = at.map(|at| &self.old.directories[at]);
        let same = old.filter(|old| {
            (stat.size, mtime, ctime, is_link) == (old.size, old.mtime, old.ctime, old.is_link)
                && mtime <= self.trusted
        });
        let dir_fd = Arc::new(dir_fd);
        if same.is_some() && !is_constant(ctime) {
            return Some((id, None, Some(dir_fd)));
        }
        let Some(entries) = dir_fd.list(&mut self.dents_buf) else {
            self.stats.retry();
            return None;
        };
        #[cfg(test)]
        super::watch::tests::looked(path);
        if same.is_some_and(|same| same.entries == entries) {
            return Some((id, None, Some(dir_fd)));
        }
        self.stats.listed += 1;
        let new = Directory {
            path: path.to_owned(),
            size: stat.size,
            mtime: if mtime <= self.trusted {
                mtime
            } else {
                UNVERIFIED
            },
            ctime,
            is_link,
            entries,
            first_file: 0,
            files: 0,
        };
        Some((id, Some(new), Some(dir_fd)))
    }

    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    fn look_at(
        &mut self,
        path: &Path,
        at: Option<usize>,
        is_link: bool,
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
        let same = old.filter(|old| {
            (meta.len(), mtime, ctime, is_link) == (old.size, old.mtime, old.ctime, old.is_link)
                && mtime <= self.trusted
        });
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
            size: meta.len(),
            mtime: if mtime <= self.trusted {
                mtime
            } else {
                UNVERIFIED
            },
            ctime,
            is_link,
            entries,
            first_file: 0,
            files: 0,
        };
        Some((id, Some(new)))
    }

    /// Looks at the entry `name` of `dir`, which was of `kind` when listed, is
    /// the previous index's file `old` if any, and whose way starts at the
    /// place `watched` among the watches; the directory it is or leads to, to
    /// go on to. On Linux, cold regular files open directly via `openat` +
    /// single `fstat` (eliminating a redundant `statx` and `fstat`).
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[allow(clippy::too_many_arguments)]
    fn entry(
        &mut self,
        dir: &Path,
        name: &OsStr,
        kind: Kind,
        old: Option<(usize, &Path)>,
        watched: Option<(&mut Watches, usize)>,
        dir_fd: &mut Option<Arc<linux_io::DirFd>>,
        depth: usize,
        managed: bool,
    ) -> Option<Visit> {
        let joined;
        let path = match old {
            Some((_, path)) => path,
            None => {
                joined = dir.join(name);
                &joined
            }
        };
        // Never emit paths reaching Linux's PATH_MAX (cache decode rejects them).
        if path.as_os_str().as_bytes().len() >= super::store::MAX_PATH {
            self.stats.retry();
            return None;
        }
        if self.accept.is_some_and(|accept| !accept(path)) {
            self.stats.rejected += 1;
            return None;
        }
        let place = watched.and_then(|(watches, place)| watches.enter(place, name, kind));
        if kind == Kind::Directory {
            let (parent_fd, entry_name) = if depth < MAX_OPEN_DIRFDS {
                (dir_fd.clone(), Some(name.to_owned()))
            } else {
                (None, None)
            };
            return Some(Visit {
                path: path.to_owned(),
                look: true,
                place,
                is_link: false,
                managed,
                parent_fd,
                entry_name,
                depth: depth + 1,
            });
        }
        // Lazily open `dir_fd` for partial watcher rescans where `look_at` was skipped.
        if dir_fd.is_none() {
            *dir_fd = linux_io::DirFd::open_at(None, dir.as_os_str())
                .ok()
                .map(Arc::new);
        }
        let Some(dfd) = dir_fd.as_deref() else {
            self.stats.retry();
            return None;
        };
        // Cold `Kind::File`: open directly with O_NOFOLLOW|O_NONBLOCK and run ONE fstat.
        if kind == Kind::File && old.is_none() {
            match dfd.open_file(name, false) {
                Ok(file) => {
                    #[cfg(test)]
                    super::watch::tests::looked(path);
                    let meta = match file.metadata() {
                        Ok(meta) => meta,
                        Err(_) => {
                            self.stats.retry();
                            return None;
                        }
                    };
                    if meta.is_file() {
                        self.read_opened(file, path, &meta);
                    }
                    return None;
                }
                Err(error) => {
                    let raw = error.raw_os_error();
                    if raw == Some(linux_io::ENOENT) {
                        #[cfg(test)]
                        super::watch::tests::looked(path);
                        self.stats.dangling += 1;
                        return None;
                    }
                    if error.kind() == ErrorKind::PermissionDenied {
                        #[cfg(test)]
                        super::watch::tests::looked(path);
                        match linux_io::statx_at(
                            Some(dfd),
                            name,
                            linux_io::AT_SYMLINK_NOFOLLOW,
                            linux_io::STATX_BASIC_STATS,
                        ) {
                            Ok(st) if st.is_file() => {
                                self.record_denied(path, st.size, st.mtime, st.ctime);
                            }
                            Ok(_) => {}
                            Err(_) => self.stats.retry(),
                        }
                        return None;
                    }
                    if raw != Some(linux_io::ELOOP) {
                        self.stats.retry();
                        return None;
                    }
                    // Replaced by a symlink since `getdents64`: fall through to follow-stat.
                }
            }
        }
        let stat_flags = if kind == Kind::Link {
            0
        } else {
            linux_io::AT_SYMLINK_NOFOLLOW
        };
        let mut st =
            match linux_io::statx_at(Some(dfd), name, stat_flags, linux_io::STATX_BASIC_STATS) {
                Ok(st) => st,
                Err(error) => {
                    #[cfg(test)]
                    super::watch::tests::looked(path);
                    self.stats.count(&error);
                    return None;
                }
            };
        if stat_flags != 0 && st.is_symlink() {
            st = match linux_io::statx_at(Some(dfd), name, 0, linux_io::STATX_BASIC_STATS) {
                Ok(st) => st,
                Err(error) => {
                    #[cfg(test)]
                    super::watch::tests::looked(path);
                    self.stats.count(&error);
                    return None;
                }
            };
        }
        #[cfg(test)]
        super::watch::tests::looked(path);
        if let Some((at, _)) = old
            && self.old.files[at].matches_stat(&st)
            && self.old.files[at].mtime <= self.trusted
        {
            self.keep(at);
            return None;
        }
        if st.is_file() {
            match dfd.open_file(name, true) {
                Ok(file) => {
                    let meta = match file.metadata() {
                        Ok(meta) => meta,
                        Err(_) => {
                            self.stats.retry();
                            return None;
                        }
                    };
                    if meta.is_file() {
                        self.read_opened(file, path, &meta);
                    }
                }
                Err(error) if error.kind() == ErrorKind::PermissionDenied => {
                    self.record_denied(path, st.size, st.mtime, st.ctime);
                }
                Err(_) => self.stats.retry(),
            }
        }
        if !st.is_dir() || kind != Kind::Link {
            return None;
        }
        Some(Visit {
            path: path.to_owned(),
            look: true,
            place,
            is_link: true,
            managed: super::in_managed_for_walk(path),
            parent_fd: None,
            entry_name: None,
            depth: depth + 1,
        })
    }

    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    fn entry(
        &mut self,
        dir: &Path,
        name: &OsStr,
        kind: Kind,
        old: Option<(usize, &Path)>,
        watched: Option<(&mut Watches, usize)>,
        managed: bool,
    ) -> Option<Visit> {
        let joined;
        let path = match old {
            Some((_, path)) => path,
            None => {
                joined = dir.join(name);
                &joined
            }
        };
        // Never emit paths reaching Linux's PATH_MAX (cache decode rejects them).
        if path.as_os_str().as_bytes().len() >= super::store::MAX_PATH {
            self.stats.retry();
            return None;
        }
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
            is_link: kind == Kind::Link,
            managed: if kind == Kind::Link {
                super::in_managed_for_walk(path)
            } else {
                managed
            },
        })
    }

    /// Records a file whose stat succeeded but whose read was refused. O(path length).
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn record_denied(&mut self, path: &Path, size: u64, mtime: i64, ctime: i64) {
        self.stats.files += 1;
        self.stats.unreadable += 1;
        self.stats.read += 1;
        let path_at = self.records.push_bytes(path.as_os_str().as_bytes());
        add(&mut self.files, self.old.files.len() + self.new.files.len());
        let settled = mtime <= self.trusted && ctime <= self.trusted;
        self.new.files.push(FileEntry {
            records: Arc::default(),
            path_at,
            size,
            mtime: if settled { mtime } else { UNVERIFIED },
            ctime,
            first_face: self.new.faces.len() as u32,
            faces: 0,
            unreadable: true,
        });
    }

    /// Adds the already-opened regular `file` at `path`, of which `meta` tells,
    /// with its faces read without a second `openat` or `fstat`.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn read_opened(&mut self, file: fs::File, path: &Path, meta: &fs::Metadata) {
        self.stats.files += 1;
        let (size, mtime, ctime) = (meta.len(), mtime(meta), ctime(meta));
        let path_at = self.records.push_bytes(path.as_os_str().as_bytes());
        let builder = self.builder.get_or_insert_default();
        let read = record::read_opened(file, size, mtime, &mut self.records, path_at, builder);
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

    /// Adds the file at `path`, of which `meta` tells, with its faces read, none
    /// when its read is refused, which marks it unreadable. One whose read
    /// fails otherwise is left out.
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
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
        index.directories.reserve_exact(self.counts.len());
        let file_total: usize = self.files.iter().map(|r| r.len()).sum();
        index.files.reserve_exact(file_total);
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
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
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

        /// Optional directory prefix treated as package-managed during
        /// `scan::walk` on this thread, for unit testing `/usr/share/`
        /// directory-only rescanning inside a temporary directory.
        pub(crate) static MANAGED_PREFIX: std::cell::RefCell<Option<std::path::PathBuf>> =
            const { std::cell::RefCell::new(None) };
    }
}

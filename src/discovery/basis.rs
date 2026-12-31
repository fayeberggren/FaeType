//! What a start rests on (`docs/design.md`, Discovery, Cache): a stamp of
//! everything that decided the index and the configuration, so that a start
//! that finds them all as they were need look at nothing else.
//!
//! Stamped are, by path:
//!
//! - each file and directory of the configuration, and each place where one was
//!   looked for and was not;
//! - each font directory, there or not, each directory below one, and each link
//!   in them, which tell of entries added, removed, and renamed;
//! - each file in them, which can be overwritten in place, except in the
//!   directories under `/usr/share`. There only the package manager writes, by
//!   renaming a new file over the old, which its directory tells. A font that
//!   someone else overwrites there is noticed by the look that uses it and by
//!   who reads the index ([`super::list::List::holds`]), and else within a
//!   [`DAY`], after which a basis holds no more.
//!
//! A time within [`scan::RACY`] of the look, or after it, can hide a later
//! change, so there is no basis then, and the next start looks at everything
//! again. The same goes for a look that could not read something.

use std::fs;
use std::io::ErrorKind;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use super::package_managed;
use super::scan::{self, Index, Kind as Entry};
use super::store::{self, BASIS, Corrupt, Reader, Store, Stored, Writer};

/// How long a basis holds.
pub(super) const DAY: Duration = Duration::from_secs(24 * 3600);

/// What a stat of a path tells: its size, and its modification and status-change
/// times.
pub(super) type Stamp = [i64; 3];

/// Effective trust cutoff for `trusted` (shifted in tests by `tests::LATER`).
/// O(1).
pub(super) fn effective_trusted(trusted: i64) -> i64 {
    #[cfg(test)]
    let trusted = trusted + tests::LATER.get();
    trusted
}

/// Device/inode-based status-change stamp for package-store images whose ctime
/// is constant. Outlined so the common [`stamp_meta`] path stays compact and
/// inlineable. O(1).
#[cold]
fn constant_stamp(dev: u64, ino: u64) -> Option<i64> {
    /// A name for the system's present run, which a restart changes.
    static RUN: LazyLock<Option<Vec<u8>>> =
        LazyLock::new(|| fs::read("/proc/sys/kernel/random/boot_id").ok());
    let mut name = Writer(RUN.clone()?);
    name.u64(dev);
    name.u64(ino);
    // Before every time of a change.
    Some(store::checksum(&name.0) as i64 | i64::MIN)
}

/// The stamp of `meta`. O(1).
#[inline]
pub(super) fn stamp_meta(meta: &fs::Metadata) -> Option<Stamp> {
    let mut changed = scan::ctime(meta);
    if scan::is_constant(changed) {
        changed = constant_stamp(meta.dev(), meta.ino())?;
    }
    Some([meta.len() as i64, scan::mtime(meta), changed])
}

/// The stamp of `path`, links followed; `None` where it can't be told. The
/// status-change time of what an image of a package store holds is a constant:
/// there its device and inode take that time's place, which name it as long as
/// the system runs. O(path length).
pub(super) fn stamp(path: &Path) -> Option<Stamp> {
    let meta = match fs::metadata(path) {
        Ok(meta) => meta,
        Err(error) => {
            let nothing = matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory);
            return nothing.then_some([-1, 0, 0]);
        }
    };
    stamp_meta(&meta)
}

/// A basis whose stamps all held when it was read.
pub(super) struct Basis {
    stored: Stored,
    /// The checksum of the file of its index.
    pub index: u64,
    /// The checksum of the cached configuration file, or 0 when none.
    pub config: u64,
    /// The index's faces `<selectfont>` rejects, in ascending order.
    pub rejected: Vec<u32>,
}

impl Basis {
    /// The basis that `store` keeps, if it still holds. O(b) for its b bytes,
    /// plus a stat of each path.
    pub fn read(store: &Store) -> Option<Basis> {
        let stored = store.read(BASIS, b"").ok()??;
        let made = stored.meta.modified().ok()?;
        let age = SystemTime::now().duration_since(made).ok()?;
        // One of the superuser holds until a stamp changes: no one else can write
        // it anew, for programs that can't.
        if age > DAY && stored.meta.uid() != 0 {
            return None;
        }
        Basis::check(stored).ok()?
    }

    /// The checksum of its file, by which a look names it.
    pub fn sum(&self) -> u64 {
        self.stored.sum
    }

    /// What [`body`] made it of.
    pub fn body(&self) -> &[u8] {
        self.stored.body()
    }

    /// The basis in `stored`, `None` where a stamp doesn't hold. O(b) for its b
    /// bytes, plus a stat of each path.
    fn check(stored: Stored) -> Result<Option<Basis>, Corrupt> {
        let mut reader = Reader::new(stored.body());
        let index = reader.u64()?;
        let config = reader.u64()?;
        let count = reader.count(4, scan::MAX_INDEX_FACES)?;
        let mut rejected = Vec::with_capacity(count);
        let mut previous = None;
        for _ in 0..count {
            let face = reader.u32()?;
            if face as usize >= scan::MAX_INDEX_FACES || previous >= Some(face) {
                return Err(Corrupt("rejected"));
            }
            previous = Some(face);
            rejected.push(face);
        }
        while reader.left() > 0 {
            let path = reader.path()?;
            if stamp(path) != Some([reader.i64()?, reader.i64()?, reader.i64()?]) {
                return Ok(None);
            }
        }
        Ok(Some(Basis {
            index,
            config,
            rejected,
            stored,
        }))
    }
}

/// The body of the basis file of `index`, in the file of the checksum `sum`,
/// with optional cached config checksum `config_sum`, of whose faces `rejected`
/// are left out, for a look that came to `looked` (the paths of the
/// configuration, optionally pre-stamped in `known_stamps`, and the font
/// directories), and trusts times to `trusted`. `None` where a later change
/// could go unseen. O(b + d log d) for the b bytes of the paths stamped, d of
/// them directories and configuration, plus a stat of each not in
/// `known_stamps`.
pub(super) fn body(
    index: &Index,
    sum: u64,
    config_sum: u64,
    rejected: &[u32],
    looked: &[PathBuf],
    known_stamps: &[(PathBuf, Stamp)],
    trusted: i64,
) -> Option<Vec<u8>> {
    let trusted = effective_trusted(trusted);
    if index
        .files
        .iter()
        .any(|file| file.mtime == scan::UNVERIFIED)
        || index
            .directories
            .iter()
            .any(|dir| dir.mtime == scan::UNVERIFIED)
    {
        return None;
    }
    let mut body = Writer::default();
    body.u64(sum);
    body.u64(config_sum);
    body.u32(rejected.len() as u32);
    rejected.iter().for_each(|&face| body.u32(face));
    let mut add_stamp = |path: &Path, stamp: Stamp, present: bool| -> Option<()> {
        if (present && stamp[0] < 0) || stamp[1].max(stamp[2]) > trusted {
            return None;
        }
        body.bytes(path.as_os_str().as_bytes());
        stamp.iter().for_each(|&word| body.i64(word));
        Some(())
    };
    // Each once: a root that is there is among the index's directories too.
    // Known stamps come from the configuration scan that just ran.
    let known = known_stamps
        .iter()
        .map(|(path, s)| (path.as_os_str(), false, Some(*s)));
    let looked = looked.iter().map(|path| (path.as_os_str(), false, None));
    let directories = index.directories.iter().map(|directory| {
        let known = (!scan::is_constant(directory.ctime)).then_some([
            directory.size as i64,
            directory.mtime,
            directory.ctime,
        ]);
        (directory.path.as_os_str(), true, known)
    });
    let mut paths: Vec<_> = known.chain(looked).chain(directories).collect();
    paths.sort_unstable_by(|a, b| {
        a.0.cmp(b.0)
            .then(b.1.cmp(&a.1))
            .then(b.2.is_some().cmp(&a.2.is_some()))
    });
    paths.dedup_by(|a, b| a.0 == b.0);
    for (path, present, known) in paths {
        let s = match known {
            Some(s) => s,
            None => stamp(path.as_ref())?,
        };
        add_stamp(path.as_ref(), s, present)?;
    }
    let mut managed_dirs: std::collections::HashMap<&Path, bool> =
        std::collections::HashMap::with_capacity(index.directories.len());
    for directory in &index.directories {
        let managed = if let Some(parent) = directory.path.parent()
            && managed_dirs.get(parent) == Some(&true)
            && !directory.is_link
        {
            true
        } else {
            package_managed(&directory.path)
        };
        managed_dirs.insert(&directory.path, managed);
        let dir_files = &index.files
            [directory.first_file as usize..(directory.first_file + directory.files) as usize];
        let mut file_cursor = 0usize;
        for (name, kind) in directory.entries.iter() {
            if kind == Entry::Link || kind == Entry::File && !managed {
                let path = directory.path.join(name);
                // Reuse settled non-constant file stamps already read during the walk.
                let mut known = None;
                if kind == Entry::File {
                    while file_cursor < dir_files.len() {
                        let f = &dir_files[file_cursor];
                        match f.path().as_os_str().cmp(path.as_os_str()) {
                            std::cmp::Ordering::Less => file_cursor += 1,
                            std::cmp::Ordering::Equal => {
                                file_cursor += 1;
                                if f.mtime != scan::UNVERIFIED && !scan::is_constant(f.ctime) {
                                    known = Some([f.size as i64, f.mtime, f.ctime]);
                                }
                                break;
                            }
                            std::cmp::Ordering::Greater => break,
                        }
                    }
                }
                let s = match known {
                    Some(s) => s,
                    None => stamp(&path)?,
                };
                add_stamp(&path, s, false)?;
            }
        }
    }
    Some(body.0)
}

#[cfg(test)]
pub(super) mod tests {
    use std::cell::Cell;

    /// Too early for any time to be trusted.
    pub(crate) const NEVER: i64 = -(1 << 60);

    thread_local! {
        /// How much later than they come this thread's looks trust times, so that
        /// a test need not wait; unless it asks, it gets no basis, however long
        /// it takes.
        pub(crate) static LATER: Cell<i64> = const { Cell::new(NEVER) };
    }
}

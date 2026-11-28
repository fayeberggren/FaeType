//! Read-only file mappings (`docs/design.md`, Discovery): faces in the font
//! directories under `/usr/share`, which only the package manager writes,
//! are mapped rather than read, so their pages stay shared with the page
//! cache and every other process mapping them, and only the pages a face
//! touches take memory.
//!
//! The standard library has no memory mapping, so this module declares the
//! C library's `mmap` and `munmap`. A private read-only mapping of a file
//! that is replaced rather than written in place, as package managers do,
//! never changes; one truncated in place would fault the process with
//! `SIGBUS` when read past the new end, which is why only package-managed
//! directories are mapped.

use std::ffi::{c_int, c_long, c_void};
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: c_long,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

/// `PROT_READ` and `MAP_PRIVATE`, the same on every Linux architecture.
const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;

/// The directory whose fonts are mapped.
const PACKAGE_MANAGED: &str = "/usr/share/";

/// A whole file mapped read-only.
pub struct Mapping {
    pointer: *mut c_void,
    length: usize,
}

// SAFETY: the mapping is read-only and owned by this value alone, so
// sharing or sending the pointer to it shares only immutable bytes.
unsafe impl Send for Mapping {}
// SAFETY: as for `Send`; no method mutates the mapping.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// The file at `path` mapped whole, read-only. An empty file cannot be
    /// mapped and is an error. O(1) plus the kernel's work.
    pub fn open(path: &Path) -> io::Result<Mapping> {
        // `off_t` is `c_long` only where pointers are 64-bit (not on x32
        // or 32-bit musl), which the declaration above assumes.
        if cfg!(not(target_pointer_width = "64")) {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        }
        let file = File::open(path)?;
        let length = usize::try_from(file.metadata()?.len())
            .ok()
            .filter(|&length| length <= isize::MAX as usize)
            .ok_or_else(|| io::Error::from(io::ErrorKind::FileTooLarge))?;
        if length == 0 {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        // SAFETY: a null address lets the kernel choose; the length is the
        // file's, nonzero; the descriptor is open for reading for the
        // call, and a mapping outlives the descriptor closed after it.
        let pointer = unsafe {
            mmap(
                std::ptr::null_mut(),
                length,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        // `MAP_FAILED`.
        if pointer as usize == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        Ok(Mapping { pointer, length })
    }
}

impl AsRef<[u8]> for Mapping {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: `mmap` returned `length` readable bytes at `pointer`, at
        // most `isize::MAX`, mapped until `drop`, and a package-managed
        // file is replaced, not written, so they do not change while
        // borrowed.
        unsafe { std::slice::from_raw_parts(self.pointer.cast::<u8>(), self.length) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the range is the one `mmap` returned, and no borrow of
        // it outlives `self`.
        unsafe {
            munmap(self.pointer, self.length);
        }
    }
}

/// Whether the font at `path` is mapped rather than read: it lies, its
/// links followed, in a package-managed directory, on a target that maps
/// files. O(path length) plus the kernel's work.
pub fn package_managed(path: &Path) -> bool {
    cfg!(target_pointer_width = "64")
        && std::fs::canonicalize(path).is_ok_and(|real| real.starts_with(PACKAGE_MANAGED))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_a_file_and_rejects_an_empty_one() {
        let dir = std::env::temp_dir().join(format!("faetype-map-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bytes");
        std::fs::write(&path, b"mapped bytes").unwrap();
        let mapping = Mapping::open(&path).unwrap();
        // Replacing the file leaves the mapping of the old one whole.
        std::fs::write(dir.join("new"), b"other").unwrap();
        std::fs::rename(dir.join("new"), &path).unwrap();
        assert_eq!(mapping.as_ref(), b"mapped bytes");
        std::fs::write(&path, b"").unwrap();
        assert!(Mapping::open(&path).is_err());
        assert!(Mapping::open(&dir.join("missing")).is_err());
        assert!(!package_managed(&path));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

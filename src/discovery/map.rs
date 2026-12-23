//! Read-only file mappings (`docs/design.md`, Discovery and Shared
//! cache): faces in the font directories under `/usr/share`, which only the
//! package manager writes, are mapped rather than read, unless
//! [`Options::map_installed`](super::Options::map_installed) says no, so
//! their pages stay shared with the page cache and every other process
//! mapping them, and only the pages a face touches take memory; strike
//! files of the [shared cache](crate::shared) are mapped shared, so every
//! process that maps one holds its pages once.
//!
//! The standard library has no memory mapping, so this module declares the
//! C library's `mmap` and `munmap`. A read-only mapping of a file that is
//! replaced rather than written in place, as package managers and the
//! shared cache's publishers do, never changes; one written in place
//! changes under its readers, and one truncated in place faults them with
//! `SIGBUS` when read past the new end. So, of fonts, only package-managed
//! ones are mapped; strike files are mapped because sharing their pages is
//! the shared cache's purpose, and their writers only rename them into
//! place (`docs/design.md`, Shared cache, Trust).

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

/// `PROT_READ`, `MAP_SHARED`, and `MAP_PRIVATE`, the same on every Linux
/// architecture.
const PROT_READ: c_int = 1;
const MAP_SHARED: c_int = 1;
const MAP_PRIVATE: c_int = 2;

/// The directory whose fonts are mapped.
const PACKAGE_MANAGED: &str = "/usr/share/";

/// A whole file mapped read-only.
pub struct Mapping {
    pointer: *mut c_void,
    length: usize,
}

// SAFETY: the mapping is read-only and owned by this value alone, so
// sharing or sending the pointer to it shares only bytes no method
// writes.
unsafe impl Send for Mapping {}
// SAFETY: as for `Send`; no method mutates the mapping.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// The file at `path` mapped whole, read-only and private. An empty
    /// file cannot be mapped and is an error. O(1) plus the kernel's work.
    pub fn open(path: &Path) -> io::Result<Mapping> {
        let file = File::open(path)?;
        let length = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::from(io::ErrorKind::FileTooLarge))?;
        Mapping::map(&file, length, MAP_PRIVATE)
    }

    /// The first `length` bytes of `file`, open for reading, mapped
    /// read-only and shared, so every process mapping the file holds its
    /// pages once. Reading past the file's end faults, so `length` comes
    /// from the file's own metadata. O(1) plus the kernel's work.
    pub fn shared(file: &File, length: usize) -> io::Result<Mapping> {
        Mapping::map(file, length, MAP_SHARED)
    }

    /// `length` bytes of `file` mapped read-only under `flags`; zero bytes
    /// cannot be mapped. O(1) plus the kernel's work.
    fn map(file: &File, length: usize, flags: c_int) -> io::Result<Mapping> {
        // `off_t` is `c_long` only where pointers are 64-bit (not on x32
        // or 32-bit musl), which the declaration above assumes.
        if cfg!(not(target_pointer_width = "64")) {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        }
        if length > isize::MAX as usize {
            return Err(io::Error::from(io::ErrorKind::FileTooLarge));
        }
        if length == 0 {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        // SAFETY: a null address lets the kernel choose; the length is
        // nonzero; the descriptor is open for reading for the call, and a
        // mapping outlives the descriptor closed after it.
        let pointer = unsafe {
            mmap(
                std::ptr::null_mut(),
                length,
                PROT_READ,
                flags,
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
        // most `isize::MAX`, mapped until `drop`. The borrow is sound while
        // no one writes the file in place, as holds for package-managed
        // fonts and for strike files as FæType writes them, renamed into
        // place. A program that writes a strike in place breaks that, and
        // Rust then promises nothing about the borrowed bytes; the shared
        // cache limits what such a writer reaches by reading a strike's
        // header and entry table once, into its own memory, and after
        // that only coverage bytes, of which every value is valid. A
        // strike truncated in place faults its readers with `SIGBUS`.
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

/// Whether the font at `path` may be mapped rather than read: it lies, its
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
        let shared = Mapping::shared(&File::open(&path).unwrap(), 6).unwrap();
        // Replacing the file leaves the mappings of the old one whole.
        std::fs::write(dir.join("new"), b"other").unwrap();
        std::fs::rename(dir.join("new"), &path).unwrap();
        assert_eq!(mapping.as_ref(), b"mapped bytes");
        assert_eq!(shared.as_ref(), b"mapped");
        std::fs::write(&path, b"").unwrap();
        assert!(Mapping::open(&path).is_err());
        assert!(Mapping::shared(&File::open(&path).unwrap(), 0).is_err());
        assert!(Mapping::open(&dir.join("missing")).is_err());
        assert!(!package_managed(&path));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! The most memory a piece of code holds, for the unit tests that bound it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// The unit tests' allocator: the system's, counting the bytes each
/// thread holds and the most it has held since [`peak_while`] last
/// asked. A reallocation counts as holding both blocks at once, as one
/// that copies does.
struct Counting;

thread_local! {
    /// The bytes the thread holds, and the most it has held.
    static HELD: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

/// Adds `bytes` to what the thread holds. O(1).
fn hold(bytes: isize) {
    // A thread being torn down counts nothing more.
    let _ = HELD.try_with(|held| {
        let (now, most) = held.get();
        held.set((now + bytes, most.max(now + bytes)));
    });
}

// SAFETY: each method passes its arguments to `System`'s, whose
// contract its caller's is, and only counts the bytes of what it gets
// back.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as the method's own contract.
        let block = unsafe { System.alloc(layout) };
        if !block.is_null() {
            hold(layout.size() as isize);
        }
        block
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as the method's own contract.
        let block = unsafe { System.alloc_zeroed(layout) };
        if !block.is_null() {
            hold(layout.size() as isize);
        }
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        // SAFETY: as the method's own contract.
        unsafe { System.dealloc(block, layout) };
        hold(-(layout.size() as isize));
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: as the method's own contract.
        let moved = unsafe { System.realloc(block, layout, size) };
        if !moved.is_null() {
            hold(size as isize);
            hold(-(layout.size() as isize));
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What `f` gives, and the most bytes the calling thread held while it
/// ran beyond what it held before.
pub(crate) fn peak_while<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = HELD.with(|held| {
        let (now, _) = held.get();
        held.set((now, now));
        now
    });
    let out = f();
    let most = HELD.with(|held| held.get().1);
    (out, (most - before) as usize)
}

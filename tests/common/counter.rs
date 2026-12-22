//! The retired user-space instructions of the calling thread, counted by
//! Linux's `perf_event_open` (`PERF_COUNT_HW_INSTRUCTIONS`, kernel and
//! hypervisor excluded) and read before and after each measured span.
//!
//! The counter is its suites' only `unsafe` code ([`sys`]): three calls
//! into the C library, `syscall`, `read`, and `close`, on a descriptor it
//! owns.

use std::cell::Cell;
use std::ffi::c_int;
use std::hint::black_box;

/// The counter's system calls on Linux for x86-64 and AArch64.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod sys {
    use std::ffi::{c_int, c_long, c_ulong, c_void};
    use std::io;

    /// `struct perf_event_attr` as Linux first published it
    /// (`PERF_ATTR_SIZE_VER0`, 64 bytes), which every later kernel accepts.
    #[repr(C)]
    #[derive(Default)]
    struct Attr {
        kind: u32,
        size: u32,
        config: u64,
        sample_period: u64,
        sample_type: u64,
        read_format: u64,
        /// The bit fields from `disabled` (bit 0) on.
        flags: u64,
        wakeup_events: u32,
        bp_type: u32,
        config1: u64,
    }

    const PERF_TYPE_HARDWARE: u32 = 0;
    const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
    const PERF_ATTR_SIZE_VER0: u32 = 64;
    /// `read_format`: the time the event was enabled and the time it ran,
    /// which differ when the kernel multiplexed it with other events.
    const PERF_FORMAT_TOTAL_TIME_ENABLED: u64 = 1 << 0;
    const PERF_FORMAT_TOTAL_TIME_RUNNING: u64 = 1 << 1;
    /// The `exclude_kernel` and `exclude_hv` bits of `flags`.
    const EXCLUDE_KERNEL: u64 = 1 << 5;
    const EXCLUDE_HV: u64 = 1 << 6;
    const PERF_FLAG_FD_CLOEXEC: c_ulong = 1 << 3;

    #[cfg(target_arch = "x86_64")]
    const SYS_PERF_EVENT_OPEN: c_long = 298;
    #[cfg(target_arch = "aarch64")]
    const SYS_PERF_EVENT_OPEN: c_long = 241;

    unsafe extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn close(fd: c_int) -> c_int;
    }

    /// A new counter of the calling thread's instructions on whichever CPU
    /// it runs, counting from now; an error names why the kernel refused
    /// it.
    pub fn open() -> Result<c_int, String> {
        let mut attr = Attr {
            kind: PERF_TYPE_HARDWARE,
            size: PERF_ATTR_SIZE_VER0,
            config: PERF_COUNT_HW_INSTRUCTIONS,
            read_format: PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING,
            flags: EXCLUDE_KERNEL | EXCLUDE_HV,
            ..Attr::default()
        };
        // SAFETY: `attr` is a valid, writable `perf_event_attr` of the size
        // its `size` field states and lives across the call, which reads it
        // and on `E2BIG` writes the size the kernel expects into it; pid 0
        // and cpu −1 count the calling thread on any CPU, group −1 makes
        // the event its own group, and the flag only marks the new
        // descriptor close-on-exec.
        let fd = unsafe {
            syscall(
                SYS_PERF_EVENT_OPEN,
                &mut attr as *mut Attr,
                0 as c_int,
                -1 as c_int,
                -1 as c_int,
                PERF_FLAG_FD_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(format!("perf_event_open: {}", io::Error::last_os_error()));
        }
        Ok(fd as c_int)
    }

    /// The count of counter `fd`, with the times it was enabled and ran.
    pub fn read_counter(fd: c_int) -> Result<[u64; 3], String> {
        let mut values = [0u64; 3];
        // SAFETY: `values` is 24 writable bytes, the size of what a read of
        // a counter with this `read_format` returns, and the caller owns
        // the open counter `fd`.
        let read = unsafe { read(fd, values.as_mut_ptr().cast(), size_of_val(&values)) };
        if read != size_of_val(&values) as isize {
            return Err(format!(
                "reading the instruction counter: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(values)
    }

    pub fn close_counter(fd: c_int) {
        // SAFETY: the caller owns the open counter `fd` and closes it only
        // here.
        unsafe { close(fd) };
    }
}

/// Elsewhere no counter opens.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod sys {
    use std::ffi::c_int;

    pub fn open() -> Result<c_int, String> {
        Err("the instruction counter is read on Linux for x86-64 and AArch64".into())
    }

    pub fn read_counter(_fd: c_int) -> Result<[u64; 3], String> {
        unreachable!("no counter opens")
    }

    pub fn close_counter(_fd: c_int) {}
}

/// An open instruction counter of the calling thread.
pub struct Counter {
    fd: c_int,
    /// What one pair of reads retires between them, subtracted from every
    /// span.
    overhead: u64,
    /// Whether any span ran while the kernel multiplexed the counter, which
    /// leaves its count short.
    multiplexed: Cell<bool>,
    /// Whether any span ran while the counter counted nothing at all, as on
    /// a core whose PMU does not take the event.
    stopped: Cell<bool>,
}

impl Counter {
    /// Opens the counter on the calling thread and calibrates the reads'
    /// own instructions as the least of 1.000 empty spans; an error names
    /// why the kernel refused it.
    pub fn open() -> Result<Counter, String> {
        let mut counter = Counter {
            fd: sys::open()?,
            overhead: 0,
            multiplexed: Cell::new(false),
            stopped: Cell::new(false),
        };
        sys::read_counter(counter.fd)?;
        counter.overhead = (0..1000).map(|_| counter.count(|| ()).0).min().unwrap_or(0);
        counter.trouble()?;
        Ok(counter)
    }

    /// The instructions `f` retires, less the reads' own, with its result.
    pub fn count<R>(&self, f: impl FnOnce() -> R) -> (u64, R) {
        let before = sys::read_counter(self.fd).expect("the counter read before");
        let result = black_box(f());
        let after = sys::read_counter(self.fd).expect("the counter read after");
        let (enabled, running) = (after[1] - before[1], after[2] - before[2]);
        if running == 0 && enabled > 0 {
            self.stopped.set(true);
        } else if running != enabled {
            self.multiplexed.set(true);
        }
        ((after[0] - before[0]).saturating_sub(self.overhead), result)
    }

    /// Why the counts so far cannot be trusted, if they cannot: a span ran
    /// while the counter counted nothing, or while the kernel multiplexed
    /// it.
    pub fn trouble(&self) -> Result<(), String> {
        if self.stopped.get() {
            return Err(
                "the instruction counter counted nothing on this CPU; on a CPU with \
                        cores of more than one kind, run on the cores whose PMU counts \
                        instructions, such as with taskset"
                    .into(),
            );
        }
        if self.multiplexed.get() {
            return Err("the kernel multiplexed the instruction counter".into());
        }
        Ok(())
    }
}

impl Drop for Counter {
    fn drop(&mut self) {
        sys::close_counter(self.fd);
    }
}

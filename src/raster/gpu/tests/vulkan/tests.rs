//! The watchdog's abort, in a child process of the test binary; it opens
//! no device.

use std::os::unix::process::ExitStatusExt;
use std::process::Command;
use std::time::{Duration, Instant};

use super::Watchdog;

/// The child process of `the_watchdog_aborts_a_call_past_its_deadline`:
/// with `FAETYPE_TEST_WATCHDOG` set, it makes itself undumpable, so its
/// abort leaves no core dump, returns from guarded calls in time, nested
/// too, outlives their limits unguarded, prints `in time`, and then
/// sleeps for 10 s in a call guarded for 100 ms; without, it does
/// nothing.
#[test]
fn watchdog_process() {
    if std::env::var_os("FAETYPE_TEST_WATCHDOG").is_none() {
        return;
    }
    unsafe extern "C" {
        fn prctl(option: std::ffi::c_int, ...) -> std::ffi::c_int;
    }
    /// `PR_SET_DUMPABLE` from `<linux/prctl.h>`.
    const PR_SET_DUMPABLE: std::ffi::c_int = 4;
    // SAFETY: PR_SET_DUMPABLE takes one integer argument and changes only
    // whether the process may dump core.
    assert_eq!(unsafe { prctl(PR_SET_DUMPABLE, 0 as std::ffi::c_ulong) }, 0);
    let watchdog = Watchdog::start();
    let limit = Duration::from_millis(100);
    watchdog.guard("an outer call", 3 * limit, || {
        watchdog.guard("an inner call", limit, || ());
        std::thread::sleep(2 * limit);
    });
    std::thread::sleep(3 * limit);
    eprintln!("in time");
    watchdog.guard("a sleeping call", limit, || {
        std::thread::sleep(Duration::from_secs(10))
    });
    eprintln!("past the deadline");
}

#[test]
fn the_watchdog_aborts_a_call_past_its_deadline() {
    let start = Instant::now();
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "raster::gpu::tests::vulkan::tests::watchdog_process",
        ])
        .args(["--test-threads=1", "--nocapture"])
        .env("FAETYPE_TEST_WATCHDOG", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.signal(), Some(6), "{stderr}");
    assert!(start.elapsed() < Duration::from_secs(5));
    assert!(stderr.contains("in time\n"), "{stderr}");
    assert!(
        stderr.contains("gpu watchdog: a sleeping call passed its deadline: aborting the process"),
        "{stderr}"
    );
    assert!(!stderr.contains("past the deadline"), "{stderr}");
}

//! The device tests' self-destruct: a thread that aborts the process when
//! a call into the driver outlives its deadline, so a call that blocks,
//! on a hung GPU or inside the driver, ends the process rather than
//! leaving it waiting. The process's death closes its device file, so the
//! kernel drops its GPU context, and the kernel's own job timeout recovers
//! a hung queue.

use std::io::Write;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// A watchdog thread and the deadline it watches; clones share both.
#[derive(Clone)]
pub struct Watchdog {
    shared: Arc<Shared>,
}

struct Shared {
    armed: Mutex<Option<Armed>>,
    changed: Condvar,
}

/// The call being watched.
#[derive(Clone, Copy)]
struct Armed {
    what: &'static str,
    deadline: Instant,
}

impl Watchdog {
    /// Starts the watchdog thread, which lives as long as the process.
    pub fn start() -> Watchdog {
        let shared = Arc::new(Shared {
            armed: Mutex::new(None),
            changed: Condvar::new(),
        });
        let watched = shared.clone();
        std::thread::Builder::new()
            .name("gpu watchdog".into())
            .spawn(move || watch(&watched))
            .expect("the watchdog thread starts");
        Watchdog { shared }
    }

    /// Runs `call`, aborting the process when it has not returned within
    /// `limit`, or by the deadline of a guarded call it runs within, if
    /// that is earlier; `what` names it in the message.
    pub fn guard<R>(&self, what: &'static str, limit: Duration, call: impl FnOnce() -> R) -> R {
        let deadline = Instant::now() + limit;
        let outer = self.update(|outer| {
            let deadline = outer.map_or(deadline, |outer| outer.deadline.min(deadline));
            Some(Armed { what, deadline })
        });
        // Rearms the outer call when `call` returns or unwinds.
        struct Restore<'a>(&'a Watchdog, Option<Armed>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                let outer = self.1;
                self.0.update(|_| outer);
            }
        }
        let _restore = Restore(self, outer);
        call()
    }

    /// Replaces the armed call by what `next` makes of it, and wakes the
    /// thread; returns the call that was armed.
    fn update(&self, next: impl FnOnce(Option<Armed>) -> Option<Armed>) -> Option<Armed> {
        let mut armed = self
            .shared
            .armed
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let previous = *armed;
        *armed = next(previous);
        self.shared.changed.notify_one();
        previous
    }
}

/// The watchdog thread: sleeps until the armed deadline or a change, and
/// aborts once a deadline passes while its call is still armed.
fn watch(shared: &Shared) {
    let mut armed = shared.armed.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        armed = match *armed {
            None => shared
                .changed
                .wait(armed)
                .unwrap_or_else(PoisonError::into_inner),
            Some(call) => {
                let now = Instant::now();
                if now >= call.deadline {
                    abort(&format!("gpu watchdog: {} passed its deadline", call.what));
                }
                shared
                    .changed
                    .wait_timeout(armed, call.deadline - now)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
        };
    }
}

/// Writes `message` straight to the standard error, past the test
/// harness's capture, which an abort would discard, and aborts the
/// process.
pub fn abort(message: &str) -> ! {
    let _ = writeln!(std::io::stderr(), "{message}: aborting the process");
    std::process::abort()
}

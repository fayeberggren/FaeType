//! How the unit tests that read `target/data/` say that it is absent.

use std::io::Write;

/// Prints that `test` did not run for want of `input`, a path within
/// `target/data/`, on standard error itself: Rust's test harness hides what
/// a passing test prints through `eprintln!`. O(1).
pub(crate) fn not_run(test: &str, input: &str) {
    let _ = writeln!(
        std::io::stderr(),
        "{test}: not run: target/data/{input} is absent (tools/fetch-data.sh)"
    );
}

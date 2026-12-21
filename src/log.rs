//! The library's messages, one line each on standard error, all written
//! by [`line`].
//!
//! `eprintln!` panics when a write to standard error fails, as on a full
//! disk. No message is worth the caller's process, so one that cannot be
//! written is dropped.

use std::fmt;
use std::io::{self, Write};

/// Writes `message` after the library's name as a line on standard error, or
/// drops it when that fails. O(message length).
pub(crate) fn line(message: fmt::Arguments<'_>) {
    let line = format!("{}: {message}\n", env!("CARGO_PKG_NAME"));
    let _ = io::stderr().write_all(line.as_bytes());
}

#[cfg(test)]
mod tests {
    use std::process::{Command, Output, Stdio};

    use super::*;

    /// The child process of the tests below, which logs a line; without
    /// `FAETYPE_TEST_LOG` it does nothing.
    #[test]
    fn logging_process() {
        if std::env::var_os("FAETYPE_TEST_LOG").is_some() {
            line(format_args!("a {}", "message"));
        }
    }

    /// Runs [`logging_process`] with `stderr` as its standard error, which
    /// `--nocapture` leaves to it.
    fn log_to(stderr: impl Into<Stdio>) -> Output {
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "log::tests::logging_process", "--nocapture"])
            .env("FAETYPE_TEST_LOG", "1")
            .stderr(stderr)
            .output()
            .unwrap()
    }

    #[test]
    fn a_message_is_one_line_on_standard_error() {
        let output = log_to(Stdio::piped());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(stderr, "faetype: a message\n");
    }

    #[test]
    fn a_message_that_cannot_be_written_is_dropped() {
        let (reader, broken) = io::pipe().unwrap();
        drop(reader);
        let output = log_to(broken);
        assert!(output.status.success(), "a broken pipe: {output:?}");
        #[cfg(target_os = "linux")]
        {
            let full = std::fs::OpenOptions::new().write(true).open("/dev/full");
            let output = log_to(full.unwrap());
            assert!(output.status.success(), "/dev/full: {output:?}");
        }
    }
}

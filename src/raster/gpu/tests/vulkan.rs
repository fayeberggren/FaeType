//! What the device tests need to run kernels on a real GPU safely: the
//! [`Watchdog`] that aborts the process when a call into the driver
//! outlives its limit.

mod tests;
mod watchdog;

pub use watchdog::Watchdog;

//! Shaping conformance of `faetype::shape`, on HarfBuzz's test data alone.

mod common;
#[path = "shaping/runner.rs"]
mod runner;
mod shaper {
    use std::ops::Range;

    use faetype::tables::Tag;

    pub use faetype::shape::plan::Feature;
    pub use faetype::shape::unicode::is_default_ignorable;
    pub use faetype::shape::{Direction, Run, ShapedRun, native_direction, shape};

    /// `tag` set to `value` for the bytes of `range`, or for the whole run.
    pub fn feature(tag: Tag, value: u32, range: Option<Range<u32>>) -> Feature {
        let range = range.unwrap_or(0..Feature::GLOBAL_END);
        Feature {
            tag,
            value,
            start: range.start,
            end: range.end,
        }
    }
}

fn main() -> std::process::ExitCode {
    runner::run(&runner::Choice {
        folders: &[],
        excluded: &[],
        waits: |_, _| None,
        check: |_, _, _, _, _| None,
        again: false,
    })
}

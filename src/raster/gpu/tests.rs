//! The kernels' interface and layouts, and `spirv-val`'s check of their
//! modules.

use super::*;
use crate::shader::tests::validates;

#[test]
fn emits_coverage_kernels_that_spirv_val_accepts() {
    for (kernel, name) in [
        (Kernel::Accumulate, "coverage_accumulate"),
        (Kernel::Resolve, "coverage_resolve"),
    ] {
        let words = kernel.spirv();
        validates(name, &words);
        assert_eq!(words, kernel.spirv());
    }
}

#[test]
fn lays_the_push_constants_out_as_four_words() {
    let push = Push {
        first: 1,
        count: 2,
        jobs: 3,
        coverage: 0x0405_0607,
    };
    let bytes = push.bytes();
    assert_eq!(bytes[0..4], 1u32.to_ne_bytes());
    assert_eq!(bytes[12..16], 0x0405_0607u32.to_ne_bytes());
    assert_eq!(
        [
            std::mem::offset_of!(Push, first),
            std::mem::offset_of!(Push, count),
            std::mem::offset_of!(Push, jobs),
            std::mem::offset_of!(Push, coverage),
        ],
        [0, 4, 8, 12]
    );
}

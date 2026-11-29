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

#[test]
fn plans_each_sequence_s_clear_and_dispatches() {
    use crate::raster::FillRule;
    use crate::raster::tests::polygon;
    // Four supersampled 256 px jobs: three fit the first sequence, the
    // fourth starts the second.
    let mut batch = RasterBatch::default();
    let square = polygon(&[[0, 0], [1024, 0], [1024, 1024], [0, 1024]]);
    for _ in 0..4 {
        batch.push(256, 256, FillRule::NonZero, true, 0, &square, [0, 0]);
    }
    let mut words = vec![7; 5];
    let tables = batch.words(&mut words);
    assert_eq!(batch.sequences.len(), 2);
    let second = &batch.sequences[1];
    let plan = plan(second, tables);
    assert_eq!(plan.clear, 4 * u64::from(second.cells));
    let accumulate: Vec<Dispatch> = plan.accumulate.collect();
    assert_eq!(
        accumulate,
        [Dispatch {
            push: Push {
                first: tables.walks + second.walks.start * WALK_WORDS as u32,
                count: second.walks.end - second.walks.start,
                jobs: tables.jobs,
                coverage: second.cells,
            },
            groups: 1,
        }]
    );
    let resolve: Vec<Dispatch> = plan.resolve.collect();
    assert_eq!(resolve.len(), 1);
    assert_eq!(resolve[0].push.first, tables.rows + 768 * ROW_WORDS as u32);
    assert_eq!((resolve[0].push.count, resolve[0].groups), (256, 4));
    // The fourth job's coverage follows its sequence's cells.
    let fourth = coverage(&batch, 3);
    assert_eq!(
        fourth,
        Coverage {
            offset: 4 * u64::from(second.cells),
            row_length: 256,
            width: 256,
            height: 256,
        }
    );
    assert_eq!(
        coverage(&batch, 1).offset,
        4 * u64::from(batch.sequences[0].cells) + 4 * 64 * 256
    );
}

#[test]
fn splits_dispatches_at_the_least_workgroup_count_limit() {
    let most = MAX_GROUPS * WORKGROUP;
    let sequence = Sequence {
        jobs: 0..1,
        walks: 3..3 + 2 * most + 5,
        rows: 0..0,
        cells: 12,
        words: 3,
    };
    let tables = Tables {
        jobs: 1,
        rows: 9,
        walks: 9,
    };
    let plan = plan(&sequence, tables);
    let dispatches: Vec<Dispatch> = plan.accumulate.collect();
    let counts: Vec<(u32, u32, u32)> = dispatches
        .iter()
        .map(|dispatch| (dispatch.push.first, dispatch.push.count, dispatch.groups))
        .collect();
    let first = 9 + 3 * WALK_WORDS as u32;
    let step = most * WALK_WORDS as u32;
    assert_eq!(
        counts,
        [
            (first, most, MAX_GROUPS),
            (first + step, most, MAX_GROUPS),
            (first + 2 * step, 5, 1)
        ]
    );
    assert!(
        dispatches
            .iter()
            .all(|dispatch| dispatch.push.coverage == 12)
    );
    // No rows, no resolution; no cells, no clear.
    assert_eq!(plan.resolve.count(), 0);
    let empty = Sequence {
        cells: 0,
        ..sequence
    };
    assert_eq!(super::plan(&empty, tables).clear, 0);
}

#[test]
fn pads_coverage_rows_to_whole_words() {
    use crate::raster::FillRule;
    let mut batch = RasterBatch::default();
    batch.push(10, 3, FillRule::EvenOdd, false, 0, &[], [0, 0]);
    batch.push(5, 2, FillRule::NonZero, true, 1, &[], [0, 0]);
    let cells = batch.sequences[0].cells;
    assert_eq!(cells, 10 * 3 + 20 * 8);
    assert_eq!(
        coverage(&batch, 1),
        Coverage {
            offset: 4 * u64::from(cells + 3 * 3),
            row_length: 8,
            width: 5,
            height: 2,
        }
    );
}

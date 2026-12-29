//! The kernels on a real GPU (or software Vulkan), against the CPU's drawing
//! bit for bit, as the interpreter tests compare them. The device tests never
//! run in a plain `cargo test`: each is ignored, and runs, when asked for with
//! `--ignored`, on the device whose DRM render node `FAETYPE_TEST_GPU` names
//! (or on software Vulkan when `FAETYPE_TEST_GPU=cpu`), printing `not run`
//! without it. Setting `FAETYPE_TEST_GPU_VALIDATE=1` with
//! `FAETYPE_TEST_GPU=cpu` loads `libvulkan.so.1` restricted to `lvp_icd*.json`
//! with `VK_LAYER_KHRONOS_validation` enabled and fails on any validation
//! error; it is refused on the hardware render-node path.
//!
//! Each test runs the steps before its own first, on the same device, so
//! a device never meets a batch before the kernels without loops have run
//! and the one small batch has matched: (1) a no-op kernel, then a kernel
//! that copies input words and the push constants into the scratch, which
//! shows the words and push constants every later kernel reads arrive
//! intact; (2) one small batch; (3) the interpreter tests' batches. Every
//! module must pass `spirv-val`. Before a batch is submitted, the
//! interpreter runs the same modules on the same words and push constants
//! and checks that every invocation ends within its step limit, without an
//! access out of bounds, a race, or an operation Vulkan leaves undefined,
//! and that its result matches the CPU's, so the kernels end on every
//! batch the device takes, and that the batch stays within
//! [`MAX_INSTRUCTIONS`]. No dispatch takes more than [`MAX_DEVICE_GROUPS`]
//! workgroups. A submission that has not finished within the context's
//! fence timeout aborts the process ([`super::vulkan`]).

use std::path::Path;

use super::vulkan::{
    ACCESS_2_HOST_READ, ACCESS_2_SHADER_STORAGE_READ, ACCESS_2_SHADER_STORAGE_WRITE,
    ACCESS_2_TRANSFER_READ, ACCESS_2_TRANSFER_WRITE, BUFFER_USAGE_STORAGE_BUFFER,
    BUFFER_USAGE_TRANSFER_DST, BUFFER_USAGE_TRANSFER_SRC, Commands, ComputePipeline, Gpu,
    GpuBuffer, MEMORY_PROPERTY_DEVICE_LOCAL, MEMORY_PROPERTY_HOST_CACHED,
    MEMORY_PROPERTY_HOST_COHERENT, MEMORY_PROPERTY_HOST_VISIBLE, PIPELINE_STAGE_2_ALL_TRANSFER,
    PIPELINE_STAGE_2_COMPUTE_SHADER, PIPELINE_STAGE_2_HOST,
};
use super::*;
use crate::raster::edges::strips::tests::cases;
use crate::shader::{
    self, Access,
    tests::{spirv_val, validates},
};

/// The kernels' storage-buffer accesses.
const STORAGE: u64 = ACCESS_2_SHADER_STORAGE_READ | ACCESS_2_SHADER_STORAGE_WRITE;

/// Parses `FAETYPE_TEST_GPU_VALIDATE`: unset or `0` disables validation,
/// `1` enables it, and anything else panics.
fn validation_requested() -> bool {
    match std::env::var_os("FAETYPE_TEST_GPU_VALIDATE") {
        None => false,
        Some(value) if value == "0" => false,
        Some(value) if value == "1" => true,
        Some(value) => panic!(
            "FAETYPE_TEST_GPU_VALIDATE must be 0 or 1, not {:?}",
            value.to_string_lossy()
        ),
    }
}

/// The context on the device `FAETYPE_TEST_GPU` names (a DRM render node,
/// or `cpu` for software Vulkan); `None`, printing that `test` did not run,
/// without it.
fn gpu(test: &str) -> Option<Gpu> {
    let Some(target) = std::env::var_os("FAETYPE_TEST_GPU") else {
        eprintln!("{test}: not run: FAETYPE_TEST_GPU names no render node");
        return None;
    };
    let validate = validation_requested();
    let gpu = if target == "cpu" {
        Gpu::open_cpu(validate)
    } else if validate {
        panic!("FAETYPE_TEST_GPU_VALIDATE=1 is only supported with FAETYPE_TEST_GPU=cpu");
    } else {
        Gpu::open(Path::new(&target))
    }
    .unwrap_or_else(|error| panic!("{error}"));
    eprintln!("{test}: on {}", gpu.name);
    Some(gpu)
}

#[test]
#[ignore = "runs on a real GPU: see docs/testing.md"]
fn device_1_runs_kernels_without_loops() {
    let Some(gpu) = gpu("device kernels without loops") else {
        return;
    };
    runs_kernels_without_loops(&gpu);
}

#[test]
#[ignore = "runs on a real GPU: see docs/testing.md"]
fn device_2_matches_the_cpu_on_one_small_batch() {
    let Some(gpu) = gpu("device small batch") else {
        return;
    };
    runs_kernels_without_loops(&gpu);
    draws_one_small_batch(&Kernels::new(&gpu));
}

#[test]
#[ignore = "runs on a real GPU: see docs/testing.md"]
fn device_3_matches_the_cpu_on_the_corpus() {
    let Some(gpu) = gpu("device batches") else {
        return;
    };
    runs_kernels_without_loops(&gpu);
    let kernels = Kernels::new(&gpu);
    draws_one_small_batch(&kernels);
    let mut check = |case: &Case, random: &mut Random| kernels.check(case, random);
    random_figures(200, &mut check);
    eprintln!("device figures: matched");
    windings(&mut check);
    eprintln!("device windings: matched");
    cases(60, &mut |case, random| {
        check(case, random);
    });
    eprintln!("device strips: matched");
    sequences(&mut check);
    eprintln!("device sequences: matched");
    bundled_glyphs("device", &mut check);
    test_data_glyphs("device", &mut check);
}

/// Fails unless `spirv-val` accepts `words`, the module of the kernel
/// `name`: the device tests need it installed. O(w) for w words, besides
/// `spirv-val`'s work.
fn valid(name: &str, words: &[u32]) {
    match spirv_val(words) {
        Some(Ok(())) => {}
        Some(Err(message)) => panic!("spirv-val rejects {name}: {message}"),
        None => panic!("{name}: spirv-val is not installed, and the device tests need it"),
    }
}

/// The module of a kernel of the same interface built by
/// `body` from the push constants and both buffers.
fn interface_kernel(
    name: &'static str,
    body: impl FnOnce(&mut Builder, [U32; 6], Buffer<u32>, Buffer<i32>),
) -> Vec<u32> {
    shader::build(name, WORKGROUP, |b| {
        let push = b.push_constants();
        let input = b.storage::<u32>(INPUT_BINDING.set, INPUT_BINDING.binding, Access::Read);
        let scratch = b.storage::<i32>(
            SCRATCH_BINDING.set,
            SCRATCH_BINDING.binding,
            Access::ReadWrite,
        );
        body(b, push, input, scratch);
    })
    .unwrap_or_else(|error| panic!("{name}: {error:?}"))
    .spirv()
}

/// Step 1: kernels of the same interface without loops,
/// each between the uploads, a clear, and the copy-out a sequence
/// records. First one workgroup of a kernel that does nothing: the
/// scratch read back must hold the noise uploaded but for the cleared
/// words. Then two workgroups of one that stores input word `first` + x
/// plus `jobs`, `figures`, and `blocks` at scratch word `cells` + x for each
/// invocation x below `count`: the scratch read back must match the
/// interpreter's and that rule, so the words and every push constant reach
/// the kernels intact, and invocations from `count` on write nothing.
fn runs_kernels_without_loops(gpu: &Gpu) {
    let no_op = interface_kernel("no_op", |_, _, _, _| {});
    valid("no_op", &no_op);
    let pipeline = gpu
        .pipeline(&no_op)
        .unwrap_or_else(|error| panic!("{error}"));
    let mut random = Random(3);
    let noise: Vec<u32> = (0..16).map(|_| random.next() as u32).collect();
    let mut buffers = Buffers::new(gpu, &noise[..4], &noise);
    buffers.run(gpu, |commands, buffers| {
        commands.fill(&buffers.scratch, 32);
        clear_to_kernels(commands);
        commands.dispatch(&pipeline, &Push::default().bytes(), 1);
        copy_out(commands, buffers, 64);
    });
    let mut expected = noise;
    expected[..8].fill(0);
    assert_eq!(buffers.download.read(16), expected, "the no-op kernel");
    eprintln!("device no-op: ran");
    let echo = Echo::new(&mut random);
    assert_eq!(
        echo.interpreted(),
        echo.expected,
        "the interpreted echo kernel"
    );
    valid("echo", &echo.words);
    let pipeline = gpu
        .pipeline(&echo.words)
        .unwrap_or_else(|error| panic!("{error}"));
    let mut buffers = Buffers::new(gpu, &echo.input, &echo.noise);
    buffers.run(gpu, |commands, buffers| {
        commands.fill(&buffers.scratch, 32);
        clear_to_kernels(commands);
        commands.dispatch(&pipeline, &echo.push.bytes(), ECHO_GROUPS);
        copy_out(commands, buffers, 4 * echo.noise.len() as u64);
    });
    assert_eq!(
        buffers.download.read(echo.noise.len()),
        echo.expected,
        "the echo kernel"
    );
    eprintln!("device echo: matched");
}

/// The workgroups of the echo kernel's dispatch: 128 invocations, of which
/// those from [`Echo::push`]'s `count` on write nothing.
const ECHO_GROUPS: u32 = 2;

/// The echo kernel of step 1 and its case: invocation x below `count`
/// stores input word `first` + x plus `jobs`, `figures`, and `blocks` at scratch
/// word `cells` + x, after a clear of the scratch's first 8 words.
struct Echo {
    words: Vec<u32>,
    push: Push,
    input: Vec<u32>,
    /// The scratch's starting words.
    noise: Vec<u32>,
    /// The scratch's words afterwards.
    expected: Vec<u32>,
}

impl Echo {
    /// The kernel, with input and noise from `random`. O(1): the case is
    /// fixed.
    fn new(random: &mut Random) -> Echo {
        let words = interface_kernel(
            "echo",
            |b, [first, count, jobs, figures, blocks, cells], input, scratch| {
                let id = b.invocation_x();
                b.if_then(id.lt(count), |_| {
                    let word = input.load(first + id) + jobs + figures + blocks;
                    scratch.store(cells + id, word.to_i32_bits());
                });
            },
        );
        let push = Push {
            first: 5,
            count: 100,
            jobs: 0x9e37_79b9,
            figures: 0x7f4a_7c15,
            blocks: 0x0102_0304,
            cells: 20,
        };
        let input: Vec<u32> = (0..128).map(|_| random.next() as u32).collect();
        let noise: Vec<u32> = (0..256).map(|_| random.next() as u32).collect();
        let mut expected = noise.clone();
        expected[..8].fill(0);
        for x in 0..push.count as usize {
            let more = [push.jobs, push.figures, push.blocks];
            expected[push.cells as usize + x] = more
                .into_iter()
                .fold(input[push.first as usize + x], u32::wrapping_add);
        }
        Echo {
            words,
            push,
            input,
            noise,
            expected,
        }
    }

    /// The scratch's words after the interpreter runs the clear and the
    /// dispatch. O(1): the case is fixed.
    fn interpreted(&self) -> Vec<u32> {
        let mut input = self.input.clone();
        let mut scratch = self.noise.clone();
        scratch[..8].fill(0);
        let buffers = &mut [
            (INPUT_BINDING.set, INPUT_BINDING.binding, &mut input[..]),
            (
                SCRATCH_BINDING.set,
                SCRATCH_BINDING.binding,
                &mut scratch[..],
            ),
        ];
        Module::parse(&self.words)
            .and_then(|module| {
                module.dispatch(ECHO_GROUPS, &self.push.bytes(), buffers, &mut Random(4))
            })
            .unwrap_or_else(|error| panic!("the echo kernel: {error}"));
        scratch
    }
}

#[test]
fn the_echo_kernel_copies_words_and_push_constants() {
    let echo = Echo::new(&mut Random(5));
    validates("echo", &echo.words);
    assert_eq!(echo.interpreted(), echo.expected);
}

/// Step 2: one small batch with both small LDS-privatised jobs and a larger
/// overlapping job so that all four kernels have something to do.
fn draws_one_small_batch(kernels: &Kernels) {
    let mut case = Case::default();
    let corners = [[2.3, 1.1], [12.9, 3.4], [10.2, 13.8], [1.7, 9.5]];
    let moved = corners.map(|[x, y]| [x + 2.6, y + 1.3]);
    let two = many(&[(&corners, 1), (&moved, 1)], FillRule::NonZero);
    case.view(&two, two.pixels());
    let one = shape(&square([0.4, 0.0], 8.0), FillRule::NonZero);
    case.view(&one, one.pixels());
    // Large overlapping pair (> 16 KiB LDS) exercises Accumulate, Resolve, and Settle.
    let big = corners.map(|[x, y]| [x * 5.0, y * 5.0]);
    let big_moved = moved.map(|[x, y]| [x * 5.0, y * 5.0]);
    let global_two = many(&[(&big, 1), (&big_moved, 1)], FillRule::NonZero);
    case.view(&global_two, global_two.pixels());
    let sequence = &case.batch.sequences[0];
    assert!(!sequence.locals.is_empty());
    assert!(!sequence.pixels.is_empty());
    kernels.check(&case, &mut Random(2));
    eprintln!("device small batch: matched");
}

/// The kernels' pipelines on a device.
struct Kernels<'a> {
    gpu: &'a Gpu,
    pipelines: [ComputePipeline<'a>; 4],
}

impl<'a> Kernels<'a> {
    fn new(gpu: &'a Gpu) -> Kernels<'a> {
        let pipelines = [
            Kernel::Accumulate,
            Kernel::Resolve,
            Kernel::Settle,
            Kernel::Local,
        ]
        .map(|kernel| {
            let words = kernel.spirv();
            valid(&format!("{kernel:?}"), &words);
            gpu.pipeline(&words)
                .unwrap_or_else(|error| panic!("{kernel:?}: {error}"))
        });
        Kernels { gpu, pipelines }
    }

    /// Checks a batch in the interpreter, as [`Case::check`] does, and only then on the
    /// device, and gives the instructions that the interpreter ran. O(i + p) for i of
    /// them and p pixels, besides the device's work.
    fn check(&self, case: &Case, random: &mut Random) -> u64 {
        let ran = case.check(random);
        assert!(
            ran <= MAX_INSTRUCTIONS,
            "a batch of {ran} instructions passes {MAX_INSTRUCTIONS}"
        );
        case.is(&self.on_the_device(&case.batch, random), "the device");
        ran
    }

    /// The light of each job from the device, recorded as [`interpreted`] runs the
    /// interpreter and a caller records a batch, with `docs/design.md`'s Atlas
    /// dependencies: the uploads of the words and of noise into the scratch, then per
    /// sequence its clear, each kernel's dispatches, and the copy-out of all that it
    /// takes, one submission per sequence. O(w + p) for w words and p pixels, besides
    /// the device's work.
    fn on_the_device(&self, batch: &RasterBatch, random: &mut Random) -> Vec<Vec<u8>> {
        let mut light = Vec::new();
        if batch.sequences.is_empty() {
            return light;
        }
        let mut input = Vec::new();
        let tables = batch.words(&mut input);
        let mut buffers = Buffers::new(self.gpu, &input, &noise(batch, random));
        for sequence in &batch.sequences {
            let plan = plan(sequence, tables);
            let used = sequence.words();
            buffers.run(self.gpu, |commands, buffers| {
                if plan.clear > 0 {
                    commands.fill(&buffers.scratch, plan.clear);
                    clear_to_kernels(commands);
                }
                let mut ran_global = false;
                for (i, (kernel, dispatches)) in plan.kernels.into_iter().enumerate() {
                    let mut dispatches = dispatches.short().peekable();
                    if dispatches.peek().is_none() {
                        continue;
                    }
                    if ran_global && kernel != Kernel::Local {
                        commands.barrier(
                            PIPELINE_STAGE_2_COMPUTE_SHADER,
                            ACCESS_2_SHADER_STORAGE_WRITE,
                            PIPELINE_STAGE_2_COMPUTE_SHADER,
                            STORAGE,
                        );
                    }
                    for Dispatch { push, groups } in dispatches {
                        commands.dispatch(&self.pipelines[i], &push.bytes(), groups);
                    }
                    if kernel != Kernel::Local {
                        ran_global = true;
                    }
                }
                copy_out(commands, buffers, 4 * used);
            });
            let scratch = buffers.download.read(used as usize);
            copy(batch, sequence, &scratch, &mut light);
        }
        light
    }
}

/// A batch's buffers on the device: its words and the scratch, the
/// upload of both, and the scratch's copy for the host to read.
struct Buffers<'a> {
    input: GpuBuffer<'a>,
    scratch: GpuBuffer<'a>,
    download: GpuBuffer<'a>,
    /// The upload, the words then the scratch's noise, and its bytes of
    /// words, until the first submission has copied them.
    upload: Option<(GpuBuffer<'a>, u64)>,
}

impl<'a> Buffers<'a> {
    /// The buffers of `input` and of a scratch of `noise.len()` words, at
    /// least 1, starting as `noise`. O(w) for w words.
    fn new(gpu: &'a Gpu, input: &[u32], noise: &[u32]) -> Buffers<'a> {
        let bytes = |words: usize| 4 * words.max(1) as u64;
        let device = |bytes: u64, usage: u32| {
            gpu.buffer(bytes, usage, MEMORY_PROPERTY_DEVICE_LOCAL, 0)
                .unwrap_or_else(|error| panic!("{error}"))
        };
        let host = |bytes: u64, usage: u32| {
            gpu.buffer(
                bytes,
                usage,
                MEMORY_PROPERTY_HOST_VISIBLE | MEMORY_PROPERTY_HOST_COHERENT,
                MEMORY_PROPERTY_HOST_CACHED,
            )
            .unwrap_or_else(|error| panic!("{error}"))
        };
        let (input_bytes, scratch_bytes) = (bytes(input.len()), bytes(noise.len()));
        let mut upload = host(input_bytes + scratch_bytes, BUFFER_USAGE_TRANSFER_SRC);
        upload.write(0, input);
        upload.write((input_bytes / 4) as usize, noise);
        Buffers {
            input: device(
                input_bytes,
                BUFFER_USAGE_STORAGE_BUFFER | BUFFER_USAGE_TRANSFER_DST,
            ),
            scratch: device(
                scratch_bytes,
                BUFFER_USAGE_STORAGE_BUFFER | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
            ),
            download: host(scratch_bytes, BUFFER_USAGE_TRANSFER_DST),
            upload: Some((upload, input_bytes)),
        }
    }

    /// Submits the commands `record` gives, after the uploads in the
    /// first submission, with the input and scratch bound to the kernels'
    /// descriptor set, and waits for them.
    fn run(&mut self, gpu: &Gpu, record: impl FnOnce(&mut Commands, &Buffers)) {
        let upload = self.upload.take();
        let buffers = &*self;
        gpu.submit(&buffers.input, &buffers.scratch, |commands| {
            if let Some((upload, input_bytes)) = &upload {
                commands.copy(upload, 0, &buffers.input, 0, *input_bytes);
                let scratch_bytes = buffers.scratch.bytes();
                commands.copy(upload, *input_bytes, &buffers.scratch, 0, scratch_bytes);
            }
            // The uploads, or the previous sequence's kernels and copy,
            // before this submission's clear and kernels.
            commands.barrier(
                PIPELINE_STAGE_2_ALL_TRANSFER | PIPELINE_STAGE_2_COMPUTE_SHADER,
                ACCESS_2_TRANSFER_WRITE,
                PIPELINE_STAGE_2_ALL_TRANSFER | PIPELINE_STAGE_2_COMPUTE_SHADER,
                ACCESS_2_TRANSFER_WRITE | STORAGE,
            );
            record(commands, buffers);
        })
        .unwrap_or_else(|error| panic!("{error}"));
    }
}

/// A clear's writes before the kernels' accesses.
fn clear_to_kernels(commands: &mut Commands) {
    commands.barrier(
        PIPELINE_STAGE_2_ALL_TRANSFER,
        ACCESS_2_TRANSFER_WRITE,
        PIPELINE_STAGE_2_COMPUTE_SHADER,
        STORAGE,
    );
}

/// The kernels' writes before the copy of the scratch's first `bytes`
/// into the download, and that copy before the host reads it.
fn copy_out(commands: &mut Commands, buffers: &Buffers, bytes: u64) {
    commands.barrier(
        PIPELINE_STAGE_2_COMPUTE_SHADER,
        ACCESS_2_SHADER_STORAGE_WRITE,
        PIPELINE_STAGE_2_ALL_TRANSFER,
        ACCESS_2_TRANSFER_READ,
    );
    if bytes > 0 {
        commands.copy(&buffers.scratch, 0, &buffers.download, 0, bytes);
    }
    commands.barrier(
        PIPELINE_STAGE_2_ALL_TRANSFER,
        ACCESS_2_TRANSFER_WRITE,
        PIPELINE_STAGE_2_HOST,
        ACCESS_2_HOST_READ,
    );
}

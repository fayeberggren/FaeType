//! Kernels of the coverage kernels' interface on a real GPU. The tests
//! never run in a plain `cargo test`: each is ignored, and runs, when
//! asked for with `--ignored`, on the device whose DRM render node
//! `FAETYPE_TEST_GPU` names, printing `not run` without it.
//!
//! Step 1 runs kernels without loops: a no-op kernel, then a kernel that
//! copies input words and the push constants into the scratch, which shows
//! the words and push constants every later kernel reads arrive intact.
//! Every module must pass `spirv-val`, and runs on the interpreter before
//! the device. A submission that has not finished within the context's
//! fence timeout aborts the process ([`super::vulkan`]).

use std::path::Path;

use super::vulkan::{
    ACCESS_2_HOST_READ, ACCESS_2_SHADER_STORAGE_READ, ACCESS_2_SHADER_STORAGE_WRITE,
    ACCESS_2_TRANSFER_READ, ACCESS_2_TRANSFER_WRITE, BUFFER_USAGE_STORAGE_BUFFER,
    BUFFER_USAGE_TRANSFER_DST, BUFFER_USAGE_TRANSFER_SRC, Commands, Gpu, GpuBuffer,
    MEMORY_PROPERTY_DEVICE_LOCAL, MEMORY_PROPERTY_HOST_CACHED, MEMORY_PROPERTY_HOST_COHERENT,
    MEMORY_PROPERTY_HOST_VISIBLE, PIPELINE_STAGE_2_ALL_TRANSFER, PIPELINE_STAGE_2_COMPUTE_SHADER,
    PIPELINE_STAGE_2_HOST,
};
use super::*;
use crate::shader::{self, Access, tests::spirv_val};

/// The kernels' storage-buffer accesses, reads and atomic adds.
const STORAGE: u64 = ACCESS_2_SHADER_STORAGE_READ | ACCESS_2_SHADER_STORAGE_WRITE;

/// The context on the device `FAETYPE_TEST_GPU` names; `None`, printing
/// that `test` did not run, without it.
fn gpu(test: &str) -> Option<Gpu> {
    let Some(node) = std::env::var_os("FAETYPE_TEST_GPU") else {
        eprintln!("{test}: not run: FAETYPE_TEST_GPU names no render node");
        return None;
    };
    let gpu = Gpu::open(Path::new(&node)).unwrap_or_else(|error| panic!("{error}"));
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

/// The module of a kernel of the coverage kernels' interface built by
/// `body` from the push constants and both buffers, checked by
/// `spirv-val`.
fn interface_kernel(
    name: &'static str,
    body: impl FnOnce(&mut shader::Builder, [U32; 4], shader::Buffer<u32>, shader::Buffer<i32>),
) -> Vec<u32> {
    let words = shader::build(name, WORKGROUP, |b| {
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
    .spirv();
    valid(name, &words);
    words
}

/// Step 1: kernels of the coverage kernels' interface without loops,
/// each between the uploads, a clear, and the copy-out a sequence
/// records. First one workgroup of a kernel that does nothing: the
/// scratch read back must hold the noise uploaded but for the cleared
/// words. Then two workgroups of one that stores input word `first` + x
/// plus `jobs` at scratch word `coverage` + x for each invocation x below
/// `count`: the scratch read back must match the interpreter's and that
/// rule, so the words and every push constant reach the kernels intact,
/// and invocations from `count` on write nothing.
fn runs_kernels_without_loops(gpu: &Gpu) {
    let no_op = interface_kernel("no_op", |_, _, _, _| {});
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
/// stores input word `first` + x plus `jobs` at scratch word `coverage` +
/// x, after a clear of the scratch's first 8 words.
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
    /// The kernel, checked by `spirv-val`, with input and noise from
    /// `random`. O(1): the case is fixed.
    fn new(random: &mut Random) -> Echo {
        let words = interface_kernel(
            "echo",
            |b, [first, count, jobs, coverage], input, scratch| {
                let id = b.invocation_x();
                b.if_then(id.lt(count), |_| {
                    let word = input.load(first + id) + jobs;
                    scratch.store(coverage + id, word.to_i32_bits());
                });
            },
        );
        let push = Push {
            first: 5,
            count: 100,
            jobs: 0x9e37_79b9,
            coverage: 20,
        };
        let input: Vec<u32> = (0..128).map(|_| random.next() as u32).collect();
        let noise: Vec<u32> = (0..256).map(|_| random.next() as u32).collect();
        let mut expected = noise.clone();
        expected[..8].fill(0);
        for x in 0..push.count as usize {
            expected[push.coverage as usize + x] =
                input[push.first as usize + x].wrapping_add(push.jobs);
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
    assert_eq!(echo.interpreted(), echo.expected);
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
    /// least 1, starting as `noise`, bound to the kernels' descriptor set.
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
        let buffers = Buffers {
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
        };
        gpu.bind(&buffers.input, input_bytes, &buffers.scratch, scratch_bytes);
        buffers
    }

    /// Submits the commands `record` gives, after the uploads in the
    /// first submission, and waits for them.
    fn run(&mut self, gpu: &Gpu, record: impl FnOnce(&mut Commands, &Buffers)) {
        let upload = self.upload.take();
        let buffers = &*self;
        gpu.submit(|commands| {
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

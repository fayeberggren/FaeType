//! The builder's emission and checks: SPIR-V that `spirv-val` accepts
//! under Vulkan 1.2's rules when it is installed, the module's interface
//! and layout, and the scope, loop, and interface errors.

use std::io::Write;
use std::process::{Command, Stdio};

use super::ir::ErrorKind;
use super::*;

/// Runs `spirv-val` under Vulkan 1.2's rules on `words`: `None` when it is
/// not installed, else whether it accepted them, with its message.
pub(crate) fn spirv_val(words: &[u32]) -> Option<Result<(), String>> {
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    child
        .stdin
        .take()
        .expect("piped")
        .write_all(&bytes)
        .expect("writing to spirv-val");
    let output = child.wait_with_output().expect("running spirv-val");
    if output.status.success() {
        Some(Ok(()))
    } else {
        let mut message = String::from_utf8_lossy(&output.stdout).into_owned();
        message.push_str(&String::from_utf8_lossy(&output.stderr));
        Some(Err(message))
    }
}

/// Checks `words`, the module of the kernel `name`, with `spirv-val`, or
/// says it did not run.
pub(crate) fn validates(name: &str, words: &[u32]) {
    match spirv_val(words) {
        Some(result) => result.unwrap_or_else(|error| panic!("spirv-val rejects {name}: {error}")),
        None => eprintln!("{name}: spirv-val not run: not installed"),
    }
}

fn fails(result: Result<Shader, Error>) -> ErrorKind {
    result.expect_err("the kernel is rejected").kind
}

/// A kernel with every form the builder has: push constants, a read-only
/// and a read-write buffer, every operator, comparison, and function, a
/// variable, a branch with and without `otherwise`, and a loop.
fn everything() -> Shader {
    build("everything", 32, |b| {
        let [first, count] = b.push_constants();
        let input = b.storage::<u32>(0, 0, Access::Read);
        let output = b.storage::<i32>(0, 1, Access::ReadWrite);
        let id = b.invocation_x();
        b.if_then(id.lt(count), |b| {
            let word = input.load(first + id);
            let x = word.to_i32_bits();
            let sum = b.var(I32::lit(0));
            let step = b.var(U32::lit(0));
            b.loop_(|b| {
                b.break_if(step.get().eq(4u32));
                let k = step.get().to_i32_bits();
                let mixed = (x + k) * 3 - (x / 7 + x % 5) + ((x & 12) | (x >> 2)) + (k << 1);
                let bounded = mixed.abs().min(1 << 20).max(-3);
                let signs = select(x.gt(0) & !x.ge(100) | k.eq(2), I32::lit(1), I32::lit(-1));
                sum.set(sum.get() + bounded * signs);
                step.set(step.get() + 1u32);
            });
            let unsigned = (word / 3u32 + word % 3u32 - 1u32) & 0xff | (word >> 4u32) << 1u32;
            b.if_(
                (word & 1u32).eq(1u32),
                |_| output.store(id, sum.get()),
                |_| {
                    let _ = output.atomic_add(unsigned % 4u32, sum.get());
                },
            );
        });
    })
    .unwrap()
}

/// The instructions of a SPIR-V module, as opcode and operand words.
fn instructions(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        out.push((words[at] as u16, &words[at + 1..at + count]));
        at += count;
    }
    out
}

#[test]
fn emits_a_valid_spirv_1_5_compute_module() {
    let shader = everything();
    let words = shader.spirv();
    validates("everything", &words);
    assert_eq!(&words[..3], &[0x0723_0203, 0x0001_0500, 0]);
    assert_eq!(words[4], 0);
    let instructions = instructions(&words);
    // The Shader capability alone, then the GLSL.std.450 import.
    assert_eq!(instructions[0], (17, &[1][..]));
    assert_eq!(instructions[1].0, 11);
    assert_eq!(
        instructions
            .iter()
            .filter(|&&(opcode, _)| opcode == 17)
            .count(),
        1
    );
    // A GLCompute entry point named main, 32 invocations along x.
    let entry = instructions
        .iter()
        .find(|&&(opcode, _)| opcode == 15)
        .unwrap();
    assert_eq!(entry.1[0], 5);
    assert_eq!(entry.1[2], u32::from_le_bytes(*b"main"));
    assert!(
        instructions
            .iter()
            .any(|&(opcode, operands)| opcode == 16 && operands[1..] == [17, 32, 1, 1])
    );
    // The push constants' words at offsets 0 and 4, the arrays' stride 4,
    // the read-only buffer NonWritable, the invocation's built-in index.
    let offsets: Vec<u32> = instructions
        .iter()
        .filter(|&&(opcode, operands)| opcode == 72 && operands[2] == 35)
        .map(|&(_, operands)| operands[3])
        .collect();
    assert_eq!(offsets, [0, 4, 0, 0]);
    assert!(
        instructions
            .iter()
            .any(|&(opcode, operands)| opcode == 71 && operands[1..] == [6, 4])
    );
    assert!(
        instructions
            .iter()
            .any(|&(opcode, operands)| opcode == 71 && operands[1..] == [24])
    );
    assert!(
        instructions
            .iter()
            .any(|&(opcode, operands)| opcode == 71 && operands[1..] == [11, 28])
    );
    // Signed division and remainder, an arithmetic shift, an atomic add.
    for opcode in [135, 138, 195, 234] {
        assert!(
            instructions.iter().any(|&(other, _)| other == opcode),
            "{opcode}"
        );
    }
}

#[test]
fn runs_spirv_val_as_a_check_that_can_fail() {
    // A header claiming SPIR-V 1.5, then an instruction of opcode 0xbeef.
    let broken = [0x0723_0203, 0x0001_0500, 0, 1, 0, 0x0001_beef];
    match spirv_val(&broken) {
        Some(result) => assert!(result.is_err()),
        None => eprintln!("broken: spirv-val not run: not installed"),
    }
}

#[test]
fn emits_the_same_words_each_time() {
    assert_eq!(everything().spirv(), everything().spirv());
}

#[test]
fn rejects_values_outside_their_blocks() {
    let result = build("scope", 1, |b| {
        let id = b.invocation_x();
        let mut escaped = None;
        b.if_then(id.lt(4u32), |_| escaped = Some(id + 1u32));
        let out = b.storage::<u32>(0, 0, Access::ReadWrite);
        out.store(id, escaped.unwrap());
    });
    assert_eq!(fails(result), ErrorKind::OutOfScope);
    // A value of one branch is not the other's either.
    let result = build("branches", 1, |b| {
        let id = b.invocation_x();
        let then_value = std::cell::Cell::new(None);
        b.if_(
            id.lt(4u32),
            |_| then_value.set(Some(id + 1u32)),
            |_| {
                let _ = then_value.get().unwrap() * 2u32;
            },
        );
    });
    assert_eq!(fails(result), ErrorKind::OutOfScope);
}

#[test]
fn checks_structured_control_flow() {
    let result = build("break", 1, |b| {
        let id = b.invocation_x();
        b.break_if(id.eq(0u32));
    });
    assert_eq!(fails(result), ErrorKind::OutsideLoop);
    let result = build("endless", 1, |b| {
        b.loop_(|_| {});
    });
    assert_eq!(fails(result), ErrorKind::EndlessLoop);
}

#[test]
fn checks_the_interface() {
    let result = build("read_only", 1, |b| {
        let cells = b.storage::<i32>(0, 0, Access::Read);
        let _ = cells.atomic_add(U32::lit(0), I32::lit(1));
    });
    assert_eq!(fails(result), ErrorKind::ReadOnly);
    let result = build("store", 1, |b| {
        let cells = b.storage::<u32>(0, 0, Access::Read);
        cells.store(U32::lit(0), U32::lit(1));
    });
    assert_eq!(fails(result), ErrorKind::ReadOnly);
    let result = build("binding", 1, |b| {
        let _ = b.storage::<u32>(0, 3, Access::Read);
        let _ = b.storage::<i32>(0, 3, Access::ReadWrite);
    });
    assert_eq!(fails(result), ErrorKind::Duplicate("a binding"));
    let result = build("push", 1, |b| {
        let [_] = b.push_constants();
        let [_, _] = b.push_constants();
    });
    assert_eq!(fails(result), ErrorKind::Duplicate("push constants"));
    assert_eq!(
        Error {
            shader: "push",
            kind: ErrorKind::Duplicate("push constants")
        }
        .to_string(),
        "shader push declares push constants twice"
    );
}

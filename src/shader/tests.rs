//! The builder's emission and checks: SPIR-V that `spirv-val` accepts
//! under Vulkan 1.2's rules when it is installed, the module's interface
//! and layout, and the scope, loop, and interface errors.

use std::io::Write;
use std::process::{Command, Stdio};

use super::ir::ErrorKind;
use super::*;

/// Runs `spirv-val` under Vulkan 1.2's rules on `words`: `None` when it is
/// not installed, else whether it accepted them, with its message. O(w)
/// for w words, besides `spirv-val`'s own work.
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
                let mixed = (x + k) * 3 - (x / 7 + x % 5)
                    + ((x & 12) | (x >> 2))
                    + (k << 1)
                    + (x ^ k).count_ones();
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
                    let old = output.atomic_add(unsigned % 4u32, sum.get());
                    let _ = output.atomic_exchange(unsigned % 4u32, old);
                },
            );
        });
    })
    .unwrap()
}

/// The instructions of a SPIR-V module, as opcode and operand words. O(w)
/// for w words.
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
    // Signed division and remainder, an arithmetic shift, a count of bits, an
    // atomic exchange and an add.
    for opcode in [135, 138, 195, 205, 229, 234] {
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

/// Runs `shader`'s module in the interpreter over `invocations`, with
/// `input` at binding 0 and `output` at binding 1 of set 0 and the
/// invocation count as its one push-constant word.
fn interpret(
    shader: &Shader,
    invocations: u32,
    input: &mut [u32],
    output: &mut [u32],
    seed: u64,
) -> Result<u64, String> {
    let module = interpret::Module::parse(&shader.spirv())?;
    let groups = invocations.div_ceil(shader.local_size);
    module.dispatch(
        groups,
        &invocations.to_ne_bytes(),
        &mut [(0, 0, input), (0, 1, output)],
        &mut interpret::Random(seed),
    )
}

#[test]
fn interprets_integer_arithmetic_as_spirv_defines_it() {
    // Each invocation reads a pair and writes 16 results.
    let shader = build("arithmetic", 8, |b| {
        let [count] = b.push_constants();
        let input = b.storage::<u32>(0, 0, Access::Read);
        let output = b.storage::<i32>(0, 1, Access::ReadWrite);
        let id = b.invocation_x();
        b.if_then(id.lt(count), |_| {
            let a = input.load(id * 2u32).to_i32_bits();
            let b = input.load(id * 2u32 + 1u32).to_i32_bits();
            let ua = a.to_u32_bits();
            let shift = (b & 31).to_u32_bits();
            let (na, nb) = (a.abs(), b.abs());
            let results = [
                a + b,
                a - b,
                a * b,
                na % nb,
                na / nb,
                a >> (b & 31),
                (ua >> shift).to_i32_bits(),
                (ua << shift).to_i32_bits(),
                (ua / b.abs().to_u32_bits()).to_i32_bits(),
                (ua % b.abs().to_u32_bits()).to_i32_bits(),
                a & b | (a & 7),
                a.abs(),
                a.min(b),
                a.max(b),
                select(a.lt(b) & !a.eq(0) | b.gt(a + 5), a, b),
                select(a.ge(b) | ua.lt(b.to_u32_bits()), I32::lit(1), I32::lit(0)),
            ];
            for (k, value) in results.into_iter().enumerate() {
                output.store(id * 16u32 + k as u32, value);
            }
        });
    })
    .unwrap();
    let mut random = interpret::Random(0x2545_f491_4f6c_dd1d);
    let mut pairs = Vec::new();
    for _ in 0..203 {
        let a = random.below(1 << 21) as i32 - (1 << 20);
        let mut b = random.below(1 << 13) as i32 - (1 << 12);
        if b == 0 {
            b = 3;
        }
        pairs.push((a, b));
    }
    let mut input: Vec<u32> = pairs
        .iter()
        .flat_map(|&(a, b)| [a as u32, b as u32])
        .collect();
    let mut output = vec![0; 16 * pairs.len()];
    let count = pairs.len() as u32;
    interpret(&shader, count, &mut input, &mut output, 7).unwrap();
    for (index, &(a, b)) in pairs.iter().enumerate() {
        let (ua, shift) = (a as u32, (b & 31) as u32);
        let expected = [
            a.wrapping_add(b),
            a.wrapping_sub(b),
            a.wrapping_mul(b),
            a.abs() % b.abs(),
            a.abs() / b.abs(),
            a >> (b & 31),
            (ua >> shift) as i32,
            (ua << shift) as i32,
            (ua / b.unsigned_abs()) as i32,
            (ua % b.unsigned_abs()) as i32,
            a & b | (a & 7),
            a.abs(),
            a.min(b),
            a.max(b),
            if (a < b && a != 0) || b > a + 5 { a } else { b },
            i32::from(a >= b || ua < b as u32),
        ];
        let got: Vec<i32> = output[index * 16..index * 16 + 16]
            .iter()
            .map(|&word| word as i32)
            .collect();
        assert_eq!(got, expected, "{a} and {b}");
    }
}

#[test]
fn fails_on_what_a_device_leaves_undefined() {
    let kernel = |name: &'static str, op: fn(I32, I32) -> I32| {
        build(name, 4, move |b| {
            let [count] = b.push_constants();
            let input = b.storage::<u32>(0, 0, Access::Read);
            let output = b.storage::<i32>(0, 1, Access::ReadWrite);
            let id = b.invocation_x();
            b.if_then(id.lt(count), |_| {
                let a = input.load(U32::lit(0)).to_i32_bits();
                let b = input.load(U32::lit(1)).to_i32_bits();
                output.store(id, op(a, b));
            });
        })
        .unwrap()
    };
    let run = |shader: &Shader, a: i32, b: i32| {
        let mut input = [a as u32, b as u32];
        let mut output = [0; 4];
        interpret(shader, 4, &mut input, &mut output, 1)
    };
    let divide = kernel("divide", |a, b| a / b);
    assert!(run(&divide, 7, 2).is_ok());
    // The rounding of −7 / 2 is unstated; −8 / 2 is exact.
    assert!(run(&divide, -7, 2).unwrap_err().contains("inexact"));
    assert!(run(&divide, 7, -2).unwrap_err().contains("inexact"));
    assert!(run(&divide, -8, 2).is_ok());
    assert!(run(&divide, 1, 0).unwrap_err().contains("undefined"));
    assert!(
        run(&divide, i32::MIN, -1)
            .unwrap_err()
            .contains("undefined")
    );
    let remainder = kernel("remainder", |a, b| a % b);
    assert!(run(&remainder, 7, 2).is_ok());
    assert!(run(&remainder, -7, 2).unwrap_err().contains("poison"));
    assert!(run(&remainder, 7, -2).unwrap_err().contains("poison"));
    assert!(run(&remainder, 7, 0).is_err());
    let shift = kernel("shift", |a, b| a >> b);
    assert!(run(&shift, -7, 31).is_ok());
    assert!(run(&shift, -7, 32).unwrap_err().contains("poison"));
    // A load past the buffer's end.
    let past = build("past", 4, |b| {
        let input = b.storage::<u32>(0, 0, Access::Read);
        let output = b.storage::<u32>(0, 1, Access::ReadWrite);
        let id = b.invocation_x();
        output.store(id, input.load(id + 1u32));
    })
    .unwrap();
    let (mut input, mut output) = ([0; 4], [0; 4]);
    let error = interpret(&past, 4, &mut input, &mut output, 1).unwrap_err();
    assert!(error.contains("past its 4"), "{error}");
}

#[test]
fn adds_atomically_in_any_order_and_finds_races() {
    let atomic = build("atomic", 16, |b| {
        let [count] = b.push_constants();
        let cells = b.storage::<i32>(0, 1, Access::ReadWrite);
        let id = b.invocation_x();
        b.if_then(id.lt(count), |_| {
            let _ = cells.atomic_add(id % 3u32, id.to_i32_bits() * 2 - 7);
        });
    })
    .unwrap();
    let invocations = 1000u32;
    for seed in 1..6 {
        let mut cells = [0; 3];
        let ran = interpret(&atomic, invocations, &mut [], &mut cells, seed).unwrap();
        assert!(ran > u64::from(invocations));
        let expected: Vec<i32> = (0..3)
            .map(|k| {
                (0..invocations as i32)
                    .filter(|i| i % 3 == k)
                    .map(|i| 2 * i - 7)
                    .sum()
            })
            .collect();
        assert_eq!(cells.map(|word| word as i32), *expected);
    }
    // Two invocations storing one word, one reading another's store, and
    // one reading a word another adds to atomically.
    let racy = |name: &'static str, body: fn(&Buffer<i32>, U32)| {
        build(name, 4, move |b| {
            let cells = b.storage::<i32>(0, 1, Access::ReadWrite);
            let id = b.invocation_x();
            body(&cells, id);
        })
        .unwrap()
    };
    let shared = racy("shared", |cells, id| {
        cells.store(U32::lit(0), id.to_i32_bits())
    });
    let neighbour = racy("neighbour", |cells, id| {
        cells.store(id, I32::lit(1));
        cells.store(id + 4u32, cells.load((id + 1u32) & 3u32));
    });
    let mixed = racy("mixed", |cells, id| {
        let _ = cells.atomic_add(U32::lit(0), I32::lit(1));
        cells.store(id + 1u32, cells.load(U32::lit(0)));
    });
    for shader in [shared, neighbour, mixed] {
        let mut cells = [0; 8];
        let error = interpret(&shader, 4, &mut [], &mut cells, 3).unwrap_err();
        assert!(error.contains("race"), "{error}");
    }
}

#[test]
fn emits_and_interprets_workgroup_shared_memory_and_barriers() {
    let reducer = build("reduce", 8, |b| {
        let [count] = b.push_constants();
        let input = b.storage::<u32>(0, 0, Access::Read);
        let output = b.storage::<i32>(0, 1, Access::ReadWrite);
        let lds = b.shared::<i32>(8);
        let local = b.local_x();
        let group = b.workgroup_x();
        let global = b.invocation_x();
        lds.store(local, I32::lit(0));
        b.workgroup_barrier();
        b.if_then(global.lt(count), |_| {
            let val = input.load(global).to_i32_bits();
            let _ = lds.atomic_add(local & 3u32, val);
        });
        b.workgroup_barrier();
        b.if_then(local.eq(0u32), |_| {
            let sum = lds.load(U32::lit(0))
                + lds.load(U32::lit(1))
                + lds.load(U32::lit(2))
                + lds.load(U32::lit(3));
            let old = lds.atomic_exchange(U32::lit(4), sum);
            output.store(group, sum + old);
        });
    })
    .unwrap();
    let words = reducer.spirv();
    validates("reduce", &words);
    assert_eq!(words, reducer.spirv());

    let mut input: Vec<u32> = (1..=20).collect();
    let mut output = [0u32; 3];
    let module = interpret::Module::parse(&words).unwrap();
    for seed in 1..6 {
        output.fill(0);
        let stats = module
            .dispatch_stats(
                3,
                &20u32.to_ne_bytes(),
                &mut [(0, 0, &mut input[..]), (0, 1, &mut output[..])],
                &mut interpret::Random(seed),
            )
            .unwrap();
        assert_eq!(stats.global_atomics, 0);
        assert_eq!(stats.workgroup_atomics, 20 + 3);
        assert_eq!(stats.workgroup_barriers, 6);
        assert_eq!(
            output.map(|w| w as i32),
            [(1..=8).sum(), (9..=16).sum(), (17..=20).sum()]
        );
    }

    // Zero-length shared array is rejected.
    let empty = build("empty_shared", 4, |b| {
        let _ = b.shared::<i32>(0);
    });
    assert_eq!(fails(empty), ErrorKind::EmptyShared);

    // Uninitialised shared read fails.
    let uninit = build("uninit_shared", 4, |b| {
        let out = b.storage::<i32>(0, 1, Access::ReadWrite);
        let lds = b.shared::<i32>(4);
        let local = b.local_x();
        out.store(local, lds.load(local));
    })
    .unwrap();
    let mut out = [0; 4];
    let err = interpret(&uninit, 4, &mut [], &mut out, 1).unwrap_err();
    assert!(err.contains("before it is written"), "{err}");

    // Missing barrier between shared write and peer read is caught as a race.
    let racy = build("racy_shared", 4, |b| {
        let out = b.storage::<i32>(0, 1, Access::ReadWrite);
        let lds: Shared<i32> = b.shared(4);
        let local = b.local_x();
        lds.store(local, I32::lit(0));
        b.workgroup_barrier();
        lds.store(local, local.to_i32_bits());
        out.store(local, lds.load((local + 1u32) & 3u32));
    })
    .unwrap();
    let err = interpret(&racy, 4, &mut [], &mut out, 1).unwrap_err();
    assert!(err.contains("race"), "{err}");

    // Divergent barrier deadlocks and is caught.
    let deadlock = build("deadlock_shared", 4, |b| {
        let local = b.local_x();
        b.if_then(local.lt(2u32), |b| {
            b.workgroup_barrier();
        });
    })
    .unwrap();
    let err = interpret(&deadlock, 4, &mut [], &mut out, 1).unwrap_err();
    assert!(err.contains("deadlock"), "{err}");

    // Divergent barrier targets (two distinct barriers in opposite branches) are caught.
    let divergent = build("divergent_shared", 4, |b| {
        let local = b.local_x();
        b.if_(
            local.lt(2u32),
            |b| b.workgroup_barrier(),
            |b| b.workgroup_barrier(),
        );
    })
    .unwrap();
    let err = interpret(&divergent, 4, &mut [], &mut out, 1).unwrap_err();
    assert!(err.contains("divergent"), "{err}");
}

#[test]
fn emits_and_interprets_umul_extended_and_find_umsb() {
    let shader = build("wide_and_msb", 8, |b| {
        let [count] = b.push_constants();
        let input = b.storage::<u32>(0, 0, Access::Read);
        let output = b.storage::<u32>(0, 1, Access::ReadWrite);
        let id = b.invocation_x();
        b.if_then(id.lt(count), |_| {
            let a = input.load(id * 2u32);
            let b_val = input.load(id * 2u32 + 1u32);
            let (lo, hi) = a.mul_wide(b_val);
            let hi_only = a.mul_hi(b_val);
            let msb_a = a.find_umsb();
            let lz_a = a.leading_zeros();
            let msb_b = b_val.find_umsb();
            let lz_b = b_val.leading_zeros();
            let base = id * 7u32;
            output.store(base, lo);
            output.store(base + 1u32, hi);
            output.store(base + 2u32, hi_only);
            output.store(base + 3u32, msb_a);
            output.store(base + 4u32, lz_a);
            output.store(base + 5u32, msb_b);
            output.store(base + 6u32, lz_b);
        });
    })
    .unwrap();
    let words = shader.spirv();
    validates("wide_and_msb", &words);

    let insts = instructions(&words);
    // Only the Shader capability (1) is emitted; no Int64 (11).
    let caps: Vec<u32> = insts
        .iter()
        .filter(|&&(op, _)| op == 17)
        .map(|&(_, ops)| ops[0])
        .collect();
    assert_eq!(caps, [1]);
    // OpUMulExtended (151) produces an undecorated two-u32 OpTypeStruct.
    let umul_ops: Vec<&[u32]> = insts
        .iter()
        .filter(|&&(op, _)| op == 151)
        .map(|&(_, ops)| ops)
        .collect();
    assert_eq!(umul_ops.len(), 2);
    let pair_ty = umul_ops[0][0];
    assert_eq!(umul_ops[1][0], pair_ty);
    let pair_decl = insts
        .iter()
        .find(|&&(op, ops)| op == 30 && ops[0] == pair_ty)
        .expect("OpTypeStruct for U32Pair");
    assert_eq!(pair_decl.1.len(), 3);
    assert_eq!(pair_decl.1[1], pair_decl.1[2]);
    let u32_decl = insts
        .iter()
        .find(|&&(op, ops)| op == 21 && ops[0] == pair_decl.1[1])
        .expect("OpTypeInt for pair member");
    assert_eq!(&u32_decl.1[1..], &[32, 0]);
    // No Block (2) decoration on U32Pair and no Offset (35) member decoration on it.
    assert!(
        !insts
            .iter()
            .any(|&(op, ops)| op == 71 && ops[0] == pair_ty && ops[1] == 2)
    );
    assert!(
        !insts
            .iter()
            .any(|&(op, ops)| op == 72 && ops[0] == pair_ty && ops[2] == 35)
    );
    // First UMulExtended (mul_wide) extracts 0 and 1; second (mul_hi) extracts 1 only.
    let extracts_for = |id: u32| -> Vec<u32> {
        insts
            .iter()
            .filter(|&&(op, ops)| op == 81 && ops[2] == id)
            .map(|&(_, ops)| ops[3])
            .collect()
    };
    assert_eq!(extracts_for(umul_ops[0][1]), [0, 1]);
    assert_eq!(extracts_for(umul_ops[1][1]), [1]);
    // GLSL.std.450 FindUMsb (75) is emitted for both operands.
    let glsl_id = insts
        .iter()
        .find(|&&(op, _)| op == 11)
        .expect("GLSL.std.450 import")
        .1[0];
    let find_umsb_count = insts
        .iter()
        .filter(|&&(op, ops)| op == 12 && ops[2] == glsl_id && ops[3] == 75)
        .count();
    assert_eq!(find_umsb_count, 4);

    let scalars: [u32; 12] = [
        0,
        1,
        2,
        3,
        65_536,
        131_070,
        0x7FFF_FFFF,
        0x8000_0000,
        0xAAAA_AAAB,
        u32::MAX - 1,
        u32::MAX,
        0x1234_5678,
    ];
    let mut pairs: Vec<(u32, u32)> = vec![
        (0, 0),
        (0, u32::MAX),
        (1, u32::MAX),
        (2, 0x7FFF_FFFF),
        (2, 0x8000_0000),
        (0x7FFF_FFFF, 0x7FFF_FFFF),
        (0x8000_0000, 0x8000_0000),
        (u32::MAX, u32::MAX),
        (65_536, 65_536),
        (131_070, 65_536),
        (131_070, 131_070),
    ];
    for k in scalars {
        pairs.push((0xAAAA_AAAB, k));
        pairs.push((k, 0xAAAA_AAAB));
    }
    for bit in 0..32u32 {
        let pow = 1u32 << bit;
        pairs.push((pow, pow));
        pairs.push((pow.wrapping_sub(1), pow));
    }
    let mut input: Vec<u32> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
    let mut output = vec![0u32; pairs.len() * 7];
    interpret(&shader, pairs.len() as u32, &mut input, &mut output, 13).unwrap();
    for (idx, &(a, b)) in pairs.iter().enumerate() {
        let prod = u64::from(a) * u64::from(b);
        let lo = prod as u32;
        let hi = (prod >> 32) as u32;
        let expected_msb = |x: u32| {
            if x == 0 {
                u32::MAX
            } else {
                31 - x.leading_zeros()
            }
        };
        let expected = [
            lo,
            hi,
            hi,
            expected_msb(a),
            a.leading_zeros(),
            expected_msb(b),
            b.leading_zeros(),
        ];
        assert_eq!(
            &output[idx * 7..idx * 7 + 7],
            &expected,
            "pair ({a:#x}, {b:#x})"
        );
    }
}

#[test]
#[should_panic(expected = "Extract index")]
fn rejects_out_of_range_pair_extract() {
    use super::value::Handle;
    let _ = build("bad_extract", 1, |b| {
        let x = b.invocation_x();
        let pair = ir::with(|state| {
            state.define_typed(
                ir::ValueType::U32Pair,
                ir::Expr::UMulExtended(x.value(), x.value()),
            )
        });
        let _ = ir::with(|state| state.define(ir::Scalar::U32, ir::Expr::Extract(pair, 2)));
    });
}

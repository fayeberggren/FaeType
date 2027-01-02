//! A test-only interpreter of the SPIR-V subset the emitter writes, which
//! runs a compute module's invocations without a GPU, so tests can compare
//! what the emitted words compute with the CPU's result. It decodes the
//! module's own words with its own opcode numbers, taken from the SPIR-V
//! grammar (`spirv.core.grammar.json`), not the emitter's, so a wrong
//! opcode shows as a wrong result or an error.
//!
//! A dispatch's invocations run interleaved, a few instructions at a time
//! in a seeded random order, its workgroups shuffled, as a device may run
//! them. The race check, not the order, makes a result hold for every
//! order: it fails unless each word that a dispatch's invocations share is
//! only added to atomically, and integer addition commutes.
//!
//! Execution fails on what a device leaves undefined or racy: an access
//! outside a buffer or to a read-only one, a division by zero or one that
//! overflows, an inexact `OpSDiv` with a negative operand (SPIR-V states no
//! rounding for it), an `OpSRem` with one (poison in Vulkan without
//! `maintenance8`), a shift by 32 or more (poison), a read of an unwritten
//! variable, and a buffer word that one invocation writes without an
//! atomic and another reads or writes in the same dispatch, or that one
//! reads plainly while another adds to it atomically.

use std::collections::HashMap;

/// The opcodes of the subset.
mod op {
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const BITCAST: u16 = 124;
    pub const I_ADD: u16 = 128;
    pub const I_SUB: u16 = 130;
    pub const I_MUL: u16 = 132;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const U_MOD: u16 = 137;
    pub const S_REM: u16 = 138;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const BIT_COUNT: u16 = 205;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
}

/// A xorshift generator.
pub(crate) struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in [0, `bound`), for `bound` > 0.
    pub fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    Undef,
    Int(u32),
    Bool(bool),
    UVec3([u32; 3]),
    U32Pair([u32; 2]),
    Ptr(Ptr),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ptr {
    /// A function variable, by slot.
    Var(u32),
    /// The `GlobalInvocationId` input.
    InvocationId,
    /// The `LocalInvocationId` input.
    LocalId,
    /// The `WorkgroupId` input.
    WorkgroupId,
    PushBlock,
    /// A push-constant word, by byte offset.
    PushWord(u32),
    /// A storage buffer's block, by slot among the module's buffers.
    Block(u32),
    /// An element of a storage buffer, by slot and index.
    Element(u32, u32),
    /// A workgroup-shared array, by slot.
    SharedArray(u32),
    /// An element of a workgroup-shared array, by slot and index.
    SharedElement(u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bin {
    IAdd,
    ISub,
    IMul,
    UDiv,
    SDiv,
    UMod,
    SRem,
    ShiftLeft,
    ShiftRightLogical,
    ShiftRightArithmetic,
    BitAnd,
    BitOr,
    BitXor,
    LogicalAnd,
    LogicalOr,
    Equal,
    ULess,
    SLess,
    UGreater,
    SGreater,
    UGreaterEqual,
    SGreaterEqual,
}

/// `GLSL.std.450`'s integer functions of the subset: `SAbs` (5), `SMin`
/// (39), `SMax` (42), `FindUMsb` (75).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ext {
    Abs,
    Min,
    Max,
    FindUMsb,
}

/// One decoded instruction of a function's block; IDs index an
/// invocation's values, and branches name blocks by index.
#[derive(Clone, Debug)]
enum Inst {
    Load {
        result: u32,
        pointer: u32,
    },
    Store {
        pointer: u32,
        value: u32,
    },
    Chain {
        result: u32,
        base: u32,
        indexes: Vec<u32>,
    },
    Extract {
        result: u32,
        composite: u32,
        index: u32,
    },
    Bitcast {
        result: u32,
        operand: u32,
    },
    Not {
        result: u32,
        operand: u32,
    },
    BitCount {
        result: u32,
        operand: u32,
    },
    Binary {
        result: u32,
        op: Bin,
        a: u32,
        b: u32,
    },
    UMulExtended {
        result: u32,
        a: u32,
        b: u32,
    },
    Select {
        result: u32,
        condition: u32,
        a: u32,
        b: u32,
    },
    Ext {
        result: u32,
        function: Ext,
        args: Vec<u32>,
    },
    /// An add, or else an exchange, at device or workgroup scope.
    Atomic {
        adds: bool,
        workgroup_scope: bool,
        result: u32,
        pointer: u32,
        value: u32,
    },
    WorkgroupBarrier,
    Branch(usize),
    BranchIf {
        condition: u32,
        then: usize,
        otherwise: usize,
    },
    Return,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Type {
    Void,
    Bool,
    Int,
    UVec3,
    FixedArray(u32, u32),
    Array(u32),
    Struct(Vec<u32>),
    Pointer(u32, u32),
    Function,
}

/// A storage buffer the module declares.
#[derive(Clone, Copy, Debug)]
struct BufferDecl {
    set: u32,
    binding: u32,
    writable: bool,
}

/// A decoded compute module.
#[derive(Debug)]
pub(crate) struct Module {
    local_size: u32,
    /// Each ID's value before an invocation computes any: constants and
    /// the global variables' pointers.
    initial: Vec<Val>,
    /// Function variables.
    vars: usize,
    /// The entry point's blocks; the first is its entry.
    blocks: Vec<Vec<Inst>>,
    /// The push-constant block's members' byte offsets.
    push_offsets: Vec<u32>,
    buffers: Vec<BufferDecl>,
    /// Element count of each workgroup-shared array.
    shared_lens: Vec<usize>,
}

/// Dynamic execution counts collected by [`Module::dispatch_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DispatchStats {
    pub instructions: u64,
    pub global_atomics: u64,
    /// Device-scoped atomics to word 0 of a writable buffer (e.g. `scratch[0]`).
    pub global_hot_atomics: u64,
    pub workgroup_atomics: u64,
    pub workgroup_barriers: u64,
}

/// A literal string's text and its words. O(l) for l bytes.
fn string(words: &[u32]) -> Result<(String, usize), String> {
    let mut bytes = Vec::new();
    for (index, word) in words.iter().enumerate() {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                let text = String::from_utf8(bytes).map_err(|_| "a string not UTF-8")?;
                return Ok((text, index + 1));
            }
            bytes.push(byte);
        }
    }
    Err("an unterminated string".into())
}

/// The decorations of IDs: each with its operands.
type Decorations = HashMap<u32, Vec<(u32, Vec<u32>)>>;

/// The operands of `id`'s decoration `kind`. O(d) for the ID's d
/// decorations.
fn decoration(decorations: &Decorations, id: u32, kind: u32) -> Option<&[u32]> {
    decorations
        .get(&id)?
        .iter()
        .find(|(known, _)| *known == kind)
        .map(|(_, operands)| operands.as_slice())
}

const STORAGE_INPUT: u32 = 1;
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_FUNCTION: u32 = 7;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_NON_WRITABLE: u32 = 24;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;
const BUILT_IN_WORKGROUP_ID: u32 = 26;
const BUILT_IN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILT_IN_GLOBAL_INVOCATION_ID: u32 = 28;

impl Module {
    /// Decodes `words`, a SPIR-V 1.5 module of the subset with one
    /// `GLCompute` entry point. O(w + t × l) for w words, t branch targets,
    /// and l labels, each target found among the labels.
    pub fn parse(words: &[u32]) -> Result<Module, String> {
        if words.len() < 5 || words[0] != 0x0723_0203 || words[1] != 0x0001_0500 {
            return Err("not a SPIR-V 1.5 module".into());
        }
        if words[4] != 0 {
            return Err("a non-zero schema".into());
        }
        let bound = words[3] as usize;
        let mut initial = vec![Val::Undef; bound];
        let mut defined = vec![false; bound];
        let mut types: HashMap<u32, Type> = HashMap::new();
        let mut decorations: Decorations = HashMap::new();
        let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
        let mut glsl = None;
        let mut entry = None;
        let mut local_size = None;
        let mut vars = 0;
        let mut push_offsets = Vec::new();
        let mut buffers = Vec::new();
        let mut shared_lens = Vec::new();
        // The function's blocks by label, with branches to labels until
        // its end maps them to indices.
        let mut in_function = false;
        let mut labels: Vec<u32> = Vec::new();
        let mut blocks: Vec<Vec<Inst>> = Vec::new();
        let mut at = 5;
        let define = |id: u32, defined: &mut Vec<bool>| -> Result<(), String> {
            match defined.get_mut(id as usize) {
                Some(seen) if !*seen && id != 0 => {
                    *seen = true;
                    Ok(())
                }
                _ => Err(format!("ID {id} defined twice or outside the bound")),
            }
        };
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            let opcode = words[at] as u16;
            if count == 0 || at + count > words.len() {
                return Err(format!("word {at}: a word count of {count}"));
            }
            let o = &words[at + 1..at + count];
            at += count;
            let need = |n: usize| -> Result<(), String> {
                if o.len() < n {
                    Err(format!("opcode {opcode} lacks operands"))
                } else {
                    Ok(())
                }
            };
            let code = |block: &mut Vec<Vec<Inst>>, inst: Inst| -> Result<(), String> {
                block
                    .last_mut()
                    .ok_or_else(|| format!("opcode {opcode} outside a block"))?
                    .push(inst);
                Ok(())
            };
            match opcode {
                op::CAPABILITY => {
                    need(1)?;
                    if o[0] != 1 {
                        return Err(format!("capability {}", o[0]));
                    }
                }
                op::EXT_INST_IMPORT => {
                    need(2)?;
                    define(o[0], &mut defined)?;
                    if string(&o[1..])?.0 != "GLSL.std.450" {
                        return Err("an import other than GLSL.std.450".into());
                    }
                    glsl = Some(o[0]);
                }
                op::MEMORY_MODEL => {
                    if o != [0, 1] {
                        return Err("a memory model other than logical GLSL450".into());
                    }
                }
                op::ENTRY_POINT => {
                    need(3)?;
                    if o[0] != 5 || string(&o[2..])?.0 != "main" || entry.is_some() {
                        return Err("an entry point other than one GLCompute main".into());
                    }
                    entry = Some(o[1]);
                }
                op::EXECUTION_MODE => {
                    let local = o.len() == 5 && Some(o[0]) == entry && o[1] == 17;
                    if !local || o[3] != 1 || o[4] != 1 || o[2] == 0 {
                        return Err("an execution mode other than LocalSize x 1 1".into());
                    }
                    local_size = Some(o[2]);
                }
                op::DECORATE => {
                    need(2)?;
                    decorations
                        .entry(o[0])
                        .or_default()
                        .push((o[1], o[2..].to_vec()));
                }
                op::MEMBER_DECORATE => {
                    need(3)?;
                    if o[2] != DECORATION_OFFSET || o.len() != 4 {
                        return Err(format!("member decoration {}", o[2]));
                    }
                    offsets.insert((o[0], o[1]), o[3]);
                }
                op::TYPE_VOID
                | op::TYPE_BOOL
                | op::TYPE_INT
                | op::TYPE_VECTOR
                | op::TYPE_ARRAY
                | op::TYPE_RUNTIME_ARRAY
                | op::TYPE_STRUCT
                | op::TYPE_POINTER
                | op::TYPE_FUNCTION => {
                    need(1)?;
                    define(o[0], &mut defined)?;
                    let known = |id: u32| types.get(&id).cloned();
                    let ty = match (opcode, &o[1..]) {
                        (op::TYPE_VOID, []) => Type::Void,
                        (op::TYPE_BOOL, []) => Type::Bool,
                        (op::TYPE_INT, [32, 0 | 1]) => Type::Int,
                        (op::TYPE_VECTOR, &[component, 3])
                            if known(component) == Some(Type::Int) =>
                        {
                            Type::UVec3
                        }
                        (op::TYPE_ARRAY, &[element, len_id])
                            if known(element) == Some(Type::Int) =>
                        {
                            match initial.get(len_id as usize).copied() {
                                Some(Val::Int(len)) if len > 0 => Type::FixedArray(element, len),
                                _ => return Err("an array length not a positive constant".into()),
                            }
                        }
                        (op::TYPE_RUNTIME_ARRAY, &[element])
                            if known(element) == Some(Type::Int) =>
                        {
                            Type::Array(element)
                        }
                        (op::TYPE_STRUCT, members)
                            if members.iter().all(|&member| known(member).is_some()) =>
                        {
                            Type::Struct(members.to_vec())
                        }
                        (op::TYPE_POINTER, &[class, pointee]) if known(pointee).is_some() => {
                            Type::Pointer(class, pointee)
                        }
                        (op::TYPE_FUNCTION, &[ret]) if known(ret) == Some(Type::Void) => {
                            Type::Function
                        }
                        _ => return Err(format!("type opcode {opcode} outside the subset")),
                    };
                    types.insert(o[0], ty);
                }
                op::CONSTANT_TRUE | op::CONSTANT_FALSE | op::CONSTANT => {
                    need(2)?;
                    define(o[1], &mut defined)?;
                    initial[o[1] as usize] = match (opcode, types.get(&o[0]), &o[2..]) {
                        (op::CONSTANT_TRUE, Some(Type::Bool), []) => Val::Bool(true),
                        (op::CONSTANT_FALSE, Some(Type::Bool), []) => Val::Bool(false),
                        (op::CONSTANT, Some(Type::Int), &[bits]) => Val::Int(bits),
                        _ => return Err(format!("constant {} outside the subset", o[1])),
                    };
                }
                op::VARIABLE => {
                    if o.len() != 3 {
                        return Err("a variable with an initialiser".into());
                    }
                    let (pointer, id, class) = (o[0], o[1], o[2]);
                    define(id, &mut defined)?;
                    let Some(Type::Pointer(pointer_class, pointee)) = types.get(&pointer).cloned()
                    else {
                        return Err(format!("variable {id} of a non-pointer type"));
                    };
                    if pointer_class != class {
                        return Err(format!("variable {id} in the wrong storage class"));
                    }
                    let pointee_type = types.get(&pointee).cloned();
                    initial[id as usize] = Val::Ptr(match class {
                        STORAGE_FUNCTION if in_function => {
                            if !matches!(pointee_type, Some(Type::Int | Type::Bool)) {
                                return Err(format!("variable {id} of a non-scalar type"));
                            }
                            vars += 1;
                            Ptr::Var(vars as u32 - 1)
                        }
                        STORAGE_INPUT if !in_function => {
                            let built_in = decoration(&decorations, id, DECORATION_BUILT_IN);
                            if pointee_type != Some(Type::UVec3) {
                                return Err(format!("input {id} not a uvec3 built-in"));
                            }
                            match built_in {
                                Some(&[BUILT_IN_GLOBAL_INVOCATION_ID]) => Ptr::InvocationId,
                                Some(&[BUILT_IN_LOCAL_INVOCATION_ID]) => Ptr::LocalId,
                                Some(&[BUILT_IN_WORKGROUP_ID]) => Ptr::WorkgroupId,
                                _ => {
                                    return Err(format!(
                                        "input {id} other than invocation built-in"
                                    ));
                                }
                            }
                        }
                        STORAGE_WORKGROUP if !in_function => {
                            let Some(Type::FixedArray(_, len)) = pointee_type else {
                                return Err(format!("workgroup variable {id} not a fixed array"));
                            };
                            shared_lens.push(len as usize);
                            Ptr::SharedArray(shared_lens.len() as u32 - 1)
                        }
                        STORAGE_PUSH_CONSTANT if !in_function => {
                            let Some(Type::Struct(members)) = pointee_type else {
                                return Err("push constants not a struct".into());
                            };
                            if decoration(&decorations, pointee, DECORATION_BLOCK).is_none()
                                || !push_offsets.is_empty()
                            {
                                return Err("push constants not one Block".into());
                            }
                            for (member, ty) in members.iter().enumerate() {
                                let offset = offsets.get(&(pointee, member as u32));
                                match (types.get(ty), offset) {
                                    (Some(Type::Int), Some(&offset)) if offset % 4 == 0 => {
                                        push_offsets.push(offset)
                                    }
                                    _ => return Err("a push-constant member not a word".into()),
                                }
                            }
                            Ptr::PushBlock
                        }
                        STORAGE_STORAGE_BUFFER if !in_function => {
                            let array = match &pointee_type {
                                Some(Type::Struct(members)) if members.len() == 1 => members[0],
                                _ => 0,
                            };
                            let element = types.get(&array).cloned();
                            let stride = decoration(&decorations, array, DECORATION_ARRAY_STRIDE);
                            let wrapped = decoration(&decorations, pointee, DECORATION_BLOCK)
                                .is_some()
                                && offsets.get(&(pointee, 0)) == Some(&0);
                            if !matches!(element, Some(Type::Array(_)))
                                || stride != Some(&[4][..])
                                || !wrapped
                            {
                                return Err(format!("buffer {id} not a Block of a word array"));
                            }
                            let (Some(&[set]), Some(&[binding])) = (
                                decoration(&decorations, id, DECORATION_DESCRIPTOR_SET),
                                decoration(&decorations, id, DECORATION_BINDING),
                            ) else {
                                return Err(format!("buffer {id} without a set and binding"));
                            };
                            let writable =
                                decoration(&decorations, id, DECORATION_NON_WRITABLE).is_none();
                            buffers.push(BufferDecl {
                                set,
                                binding,
                                writable,
                            });
                            Ptr::Block(buffers.len() as u32 - 1)
                        }
                        _ => return Err(format!("variable {id} in storage class {class}")),
                    });
                }
                op::FUNCTION => {
                    need(4)?;
                    define(o[1], &mut defined)?;
                    if in_function || Some(o[1]) != entry || !blocks.is_empty() {
                        return Err("a function other than the one entry point".into());
                    }
                    in_function = true;
                }
                op::FUNCTION_END => {
                    if !in_function {
                        return Err("a function end outside a function".into());
                    }
                    in_function = false;
                    let index = |label: usize| -> Result<usize, String> {
                        labels
                            .iter()
                            .position(|&known| known as usize == label)
                            .ok_or_else(|| format!("a branch to {label}, no label"))
                    };
                    for block in &mut blocks {
                        for inst in block.iter_mut() {
                            match inst {
                                Inst::Branch(target) => *target = index(*target)?,
                                Inst::BranchIf {
                                    then, otherwise, ..
                                } => {
                                    *then = index(*then)?;
                                    *otherwise = index(*otherwise)?;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                op::LABEL => {
                    need(1)?;
                    define(o[0], &mut defined)?;
                    if !in_function {
                        return Err("a label outside a function".into());
                    }
                    labels.push(o[0]);
                    blocks.push(Vec::new());
                }
                op::SELECTION_MERGE | op::LOOP_MERGE => {}
                op::BRANCH => {
                    need(1)?;
                    code(&mut blocks, Inst::Branch(o[0] as usize))?;
                }
                op::BRANCH_CONDITIONAL => {
                    need(3)?;
                    code(
                        &mut blocks,
                        Inst::BranchIf {
                            condition: o[0],
                            then: o[1] as usize,
                            otherwise: o[2] as usize,
                        },
                    )?;
                }
                op::RETURN => code(&mut blocks, Inst::Return)?,
                op::CONTROL_BARRIER => {
                    if o.len() != 3 {
                        return Err(format!("ControlBarrier with {} operands", o.len()));
                    }
                    let constant = |id: u32| initial.get(id as usize).copied();
                    if constant(o[0]) != Some(Val::Int(2))
                        || constant(o[1]) != Some(Val::Int(2))
                        || constant(o[2]) != Some(Val::Int(0x108))
                    {
                        return Err(
                            "a control barrier other than Workgroup AcquireRelease|WorkgroupMemory"
                                .into(),
                        );
                    }
                    code(&mut blocks, Inst::WorkgroupBarrier)?;
                }
                op::STORE => {
                    if o.len() != 2 {
                        return Err("a store with memory operands".into());
                    }
                    code(
                        &mut blocks,
                        Inst::Store {
                            pointer: o[0],
                            value: o[1],
                        },
                    )?;
                }
                _ => {
                    // Instructions with a result type and a result ID.
                    need(2)?;
                    let (result, rest) = (o[1], &o[2..]);
                    define(result, &mut defined)?;
                    let operands = |n: usize| -> Result<(), String> {
                        if rest.len() == n {
                            Ok(())
                        } else {
                            Err(format!("opcode {opcode} with {} operands", rest.len()))
                        }
                    };
                    let binary = |op: Bin| -> Result<Inst, String> {
                        operands(2)?;
                        Ok(Inst::Binary {
                            result,
                            op,
                            a: rest[0],
                            b: rest[1],
                        })
                    };
                    let inst = match opcode {
                        op::LOAD => {
                            operands(1)?;
                            Inst::Load {
                                result,
                                pointer: rest[0],
                            }
                        }
                        op::ACCESS_CHAIN => {
                            if rest.is_empty() {
                                return Err("an access chain without a base".into());
                            }
                            Inst::Chain {
                                result,
                                base: rest[0],
                                indexes: rest[1..].to_vec(),
                            }
                        }
                        op::COMPOSITE_EXTRACT => {
                            operands(2)?;
                            Inst::Extract {
                                result,
                                composite: rest[0],
                                index: rest[1],
                            }
                        }
                        op::BITCAST => {
                            operands(1)?;
                            Inst::Bitcast {
                                result,
                                operand: rest[0],
                            }
                        }
                        op::BIT_COUNT => {
                            operands(1)?;
                            Inst::BitCount {
                                result,
                                operand: rest[0],
                            }
                        }
                        op::LOGICAL_NOT => {
                            operands(1)?;
                            Inst::Not {
                                result,
                                operand: rest[0],
                            }
                        }
                        op::SELECT => {
                            operands(3)?;
                            Inst::Select {
                                result,
                                condition: rest[0],
                                a: rest[1],
                                b: rest[2],
                            }
                        }
                        op::EXT_INST => {
                            if rest.len() < 2 || Some(rest[0]) != glsl {
                                return Err("an extended instruction outside GLSL.std.450".into());
                            }
                            let (function, arity) = match rest[1] {
                                5 => (Ext::Abs, 1),
                                39 => (Ext::Min, 2),
                                42 => (Ext::Max, 2),
                                75 => (Ext::FindUMsb, 1),
                                other => return Err(format!("GLSL.std.450 instruction {other}")),
                            };
                            operands(2 + arity)?;
                            Inst::Ext {
                                result,
                                function,
                                args: rest[2..].to_vec(),
                            }
                        }
                        op::ATOMIC_I_ADD | op::ATOMIC_EXCHANGE => {
                            operands(4)?;
                            // Device (1) or Workgroup (2) scope, relaxed semantics (0).
                            let constant = |id: u32| initial.get(id as usize).copied();
                            let workgroup_scope = match (constant(rest[1]), constant(rest[2])) {
                                (Some(Val::Int(1)), Some(Val::Int(0))) => false,
                                (Some(Val::Int(2)), Some(Val::Int(0))) => true,
                                _ => {
                                    return Err(
                                        "an atomic not at device/workgroup scope and relaxed"
                                            .into(),
                                    );
                                }
                            };
                            Inst::Atomic {
                                adds: opcode == op::ATOMIC_I_ADD,
                                workgroup_scope,
                                result,
                                pointer: rest[0],
                                value: rest[3],
                            }
                        }
                        op::U_MUL_EXTENDED => {
                            operands(2)?;
                            Inst::UMulExtended {
                                result,
                                a: rest[0],
                                b: rest[1],
                            }
                        }
                        op::I_ADD => binary(Bin::IAdd)?,
                        op::I_SUB => binary(Bin::ISub)?,
                        op::I_MUL => binary(Bin::IMul)?,
                        op::U_DIV => binary(Bin::UDiv)?,
                        op::S_DIV => binary(Bin::SDiv)?,
                        op::U_MOD => binary(Bin::UMod)?,
                        op::S_REM => binary(Bin::SRem)?,
                        op::SHIFT_LEFT_LOGICAL => binary(Bin::ShiftLeft)?,
                        op::SHIFT_RIGHT_LOGICAL => binary(Bin::ShiftRightLogical)?,
                        op::SHIFT_RIGHT_ARITHMETIC => binary(Bin::ShiftRightArithmetic)?,
                        op::BITWISE_AND => binary(Bin::BitAnd)?,
                        op::BITWISE_OR => binary(Bin::BitOr)?,
                        op::BITWISE_XOR => binary(Bin::BitXor)?,
                        op::LOGICAL_AND => binary(Bin::LogicalAnd)?,
                        op::LOGICAL_OR => binary(Bin::LogicalOr)?,
                        op::I_EQUAL => binary(Bin::Equal)?,
                        op::U_LESS_THAN => binary(Bin::ULess)?,
                        op::S_LESS_THAN => binary(Bin::SLess)?,
                        op::U_GREATER_THAN => binary(Bin::UGreater)?,
                        op::S_GREATER_THAN => binary(Bin::SGreater)?,
                        op::U_GREATER_THAN_EQUAL => binary(Bin::UGreaterEqual)?,
                        op::S_GREATER_THAN_EQUAL => binary(Bin::SGreaterEqual)?,
                        _ => return Err(format!("opcode {opcode} outside the subset")),
                    };
                    code(&mut blocks, inst)?;
                }
            }
        }
        if in_function || blocks.is_empty() {
            return Err("no complete entry point function".into());
        }
        Ok(Module {
            local_size: local_size.ok_or("no LocalSize")?,
            initial,
            vars,
            blocks,
            push_offsets,
            buffers,
            shared_lens,
        })
    }

    /// Runs `groups` workgroups with the push-constant bytes `push` and
    /// the storage buffers `buffers`, each its set, its binding, and its
    /// words, interleaving the invocations in an order `random` draws;
    /// returns the instructions run. O(i + b + n × B) for i instructions
    /// run, b words of the written buffers, whose accesses the race check
    /// tracks, and n invocations, each starting from a copy of the B values
    /// of the module's ID bound.
    pub fn dispatch(
        &self,
        groups: u32,
        push: &[u8],
        buffers: &mut [(u32, u32, &mut [u32])],
        random: &mut Random,
    ) -> Result<u64, String> {
        Ok(self
            .dispatch_stats(groups, push, buffers, random)?
            .instructions)
    }

    /// As [`Module::dispatch`], returning full dynamic execution statistics.
    /// O(i + b + n × B).
    pub fn dispatch_stats(
        &self,
        groups: u32,
        push: &[u8],
        buffers: &mut [(u32, u32, &mut [u32])],
        random: &mut Random,
    ) -> Result<DispatchStats, String> {
        // Each declared buffer's words, by slot.
        let mut bound: Vec<Option<&mut [u32]>> = self.buffers.iter().map(|_| None).collect();
        for (set, binding, words) in buffers.iter_mut() {
            if let Some(slot) = self
                .buffers
                .iter()
                .position(|buffer| (buffer.set, buffer.binding) == (*set, *binding))
            {
                bound[slot] = Some(&mut **words);
            }
        }
        let mut memory: Vec<&mut [u32]> = Vec::new();
        for (slot, words) in bound.into_iter().enumerate() {
            let buffer = self.buffers[slot];
            memory.push(
                words.ok_or_else(|| {
                    format!("set {} binding {} unbound", buffer.set, buffer.binding)
                })?,
            );
        }
        let mut uses: Vec<Vec<Use>> = self
            .buffers
            .iter()
            .zip(&memory)
            .map(|(buffer, words)| {
                if buffer.writable {
                    vec![Use::default(); words.len()]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut stats = DispatchStats::default();
        let mut machine = Machine {
            module: self,
            push,
            memory,
            uses: &mut uses,
            stats: &mut stats,
        };
        let mut order: Vec<u32> = (0..groups).collect();
        for index in (1..order.len()).rev() {
            order.swap(index, random.below(index as u64 + 1) as usize);
        }
        let mut pending = order.into_iter();
        let spawn = |group_id: u32| -> ActiveGroup {
            let local_size = self.local_size;
            ActiveGroup {
                shared: self
                    .shared_lens
                    .iter()
                    .map(|&len| vec![Val::Undef; len])
                    .collect(),
                shared_uses: self
                    .shared_lens
                    .iter()
                    .map(|&len| vec![Use::default(); len])
                    .collect(),
                invocations: (0..local_size)
                    .map(|local_id| Invocation {
                        id: group_id * local_size + local_id,
                        local_id,
                        group_id,
                        block: 0,
                        at: 0,
                        values: self.initial.clone(),
                        vars: vec![Val::Undef; self.vars],
                        ran: 0,
                    })
                    .collect(),
                done: 0,
                waiting: 0,
                barrier_pos: None,
            }
        };
        const WINDOW_GROUPS: usize = 2;
        let mut active: Vec<Option<ActiveGroup>> = Vec::with_capacity(WINDOW_GROUPS);
        let mut runnable: Vec<(usize, usize)> = Vec::new();
        for slot in 0..WINDOW_GROUPS {
            let Some(group_id) = pending.next() else {
                break;
            };
            active.push(Some(spawn(group_id)));
            for local in 0..self.local_size as usize {
                runnable.push((slot, local));
            }
        }
        let local_size = self.local_size as usize;
        loop {
            if runnable.is_empty() {
                if active.iter().any(Option::is_some) {
                    return Err("workgroup barrier deadlock".into());
                }
                return Ok(stats);
            }
            let pick = random.below(runnable.len() as u64) as usize;
            let (slot, local) = runnable[pick];
            let burst = 1 + random.below(16);
            for _ in 0..burst {
                let group = active[slot].as_mut().expect("runnable group is active");
                let step = {
                    let invocation = &mut group.invocations[local];
                    machine
                        .step(invocation, &mut group.shared, &mut group.shared_uses)
                        .map_err(|error| format!("invocation {}: {error}", invocation.id))?
                };
                machine.stats.instructions += 1;
                match step {
                    Step::Continue => {}
                    Step::Return => {
                        group.done += 1;
                        runnable.swap_remove(pick);
                        if group.done + group.waiting == local_size {
                            if group.waiting > 0 {
                                return Err(
                                    "workgroup barrier deadlock: invocation returned before barrier"
                                        .into(),
                                );
                            }
                            if let Some(next_id) = pending.next() {
                                active[slot] = Some(spawn(next_id));
                                for l in 0..local_size {
                                    runnable.push((slot, l));
                                }
                            } else {
                                active[slot] = None;
                            }
                        }
                        break;
                    }
                    Step::Barrier(pos) => {
                        if let Some(expected) = group.barrier_pos {
                            if expected != pos {
                                return Err("divergent workgroup barrier".into());
                            }
                        } else {
                            group.barrier_pos = Some(pos);
                        }
                        group.waiting += 1;
                        runnable.swap_remove(pick);
                        if group.done + group.waiting == local_size {
                            if group.done > 0 {
                                return Err(
                                    "workgroup barrier deadlock: invocation returned before barrier"
                                        .into(),
                                );
                            }
                            group.waiting = 0;
                            group.barrier_pos = None;
                            for uses in &mut group.shared_uses {
                                uses.fill(Use::default());
                            }
                            machine.stats.workgroup_barriers += 1;
                            for l in 0..local_size {
                                runnable.push((slot, l));
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
}

/// A live workgroup's shared memory, per-word race table, and invocations.
struct ActiveGroup {
    shared: Vec<Vec<Val>>,
    shared_uses: Vec<Vec<Use>>,
    invocations: Vec<Invocation>,
    done: usize,
    waiting: usize,
    barrier_pos: Option<(usize, usize)>,
}

enum Step {
    Continue,
    Return,
    Barrier((usize, usize)),
}

/// How the invocations of the current dispatch used one buffer word:
/// the one that wrote it plainly, read it plainly, and added to it
/// atomically, [`NONE`] or [`MANY`] for none or several.
#[derive(Clone, Copy, Debug)]
struct Use {
    writer: u32,
    reader: u32,
    atomic: u32,
}

const NONE: u32 = u32::MAX;
const MANY: u32 = u32::MAX - 1;

impl Default for Use {
    fn default() -> Use {
        Use {
            writer: NONE,
            reader: NONE,
            atomic: NONE,
        }
    }
}

/// Whether an invocation other than `me` is in `slot`.
fn other(slot: u32, me: u32) -> bool {
    slot != NONE && slot != me
}

/// Adds `me` to `slot`.
fn join(slot: &mut u32, me: u32) {
    *slot = if *slot == NONE || *slot == me {
        me
    } else {
        MANY
    };
}

/// An invocation's state.
struct Invocation {
    id: u32,
    local_id: u32,
    group_id: u32,
    block: usize,
    at: usize,
    values: Vec<Val>,
    vars: Vec<Val>,
    ran: u64,
}

/// The most instructions one invocation may run.
const MAX_STEPS: u64 = 1 << 26;

/// A dispatch's shared state.
struct Machine<'a, 'b> {
    module: &'a Module,
    push: &'a [u8],
    memory: Vec<&'b mut [u32]>,
    uses: &'a mut Vec<Vec<Use>>,
    stats: &'a mut DispatchStats,
}

fn int(value: Val) -> Result<u32, String> {
    match value {
        Val::Int(bits) => Ok(bits),
        other => Err(format!("{other:?} where an integer belongs")),
    }
}

fn boolean(value: Val) -> Result<bool, String> {
    match value {
        Val::Bool(bit) => Ok(bit),
        other => Err(format!("{other:?} where a boolean belongs")),
    }
}

/// `op` of `a` and `b`, or why a device leaves it undefined. O(1).
fn binary(op: Bin, a: Val, b: Val) -> Result<Val, String> {
    if matches!(op, Bin::LogicalAnd | Bin::LogicalOr) {
        let (a, b) = (boolean(a)?, boolean(b)?);
        return Ok(Val::Bool(if op == Bin::LogicalAnd {
            a && b
        } else {
            a || b
        }));
    }
    let (x, y) = (int(a)?, int(b)?);
    let (sx, sy) = (x as i32, y as i32);
    let signed = |checked: Option<i32>| {
        checked
            .map(|value| Val::Int(value as u32))
            .ok_or_else(|| format!("{op:?} of {sx} by {sy}, undefined"))
    };
    Ok(match op {
        Bin::IAdd => Val::Int(x.wrapping_add(y)),
        Bin::ISub => Val::Int(x.wrapping_sub(y)),
        Bin::IMul => Val::Int(x.wrapping_mul(y)),
        Bin::UDiv => Val::Int(x.checked_div(y).ok_or("UDiv by zero")?),
        Bin::UMod => Val::Int(x.checked_rem(y).ok_or("UMod by zero")?),
        Bin::SDiv => {
            if (sx < 0 || sy < 0) && sy != 0 && sx.wrapping_rem(sy) != 0 {
                return Err(format!(
                    "SDiv of {sx} by {sy}, inexact and negative, whose rounding SPIR-V does not state"
                ));
            }
            signed(sx.checked_div(sy))?
        }
        Bin::SRem if sx < 0 || sy < 0 => {
            return Err(format!(
                "SRem of {sx} by {sy}, negative, poison in Vulkan without maintenance8"
            ));
        }
        Bin::SRem => signed(sx.checked_rem(sy))?,
        Bin::ShiftLeft | Bin::ShiftRightLogical | Bin::ShiftRightArithmetic if y >= 32 => {
            return Err(format!("a shift by {y}, poison"));
        }
        Bin::ShiftLeft => Val::Int(x << y),
        Bin::ShiftRightLogical => Val::Int(x >> y),
        Bin::ShiftRightArithmetic => Val::Int((sx >> y) as u32),
        Bin::BitAnd => Val::Int(x & y),
        Bin::BitOr => Val::Int(x | y),
        Bin::BitXor => Val::Int(x ^ y),
        Bin::Equal => Val::Bool(x == y),
        Bin::ULess => Val::Bool(x < y),
        Bin::SLess => Val::Bool(sx < sy),
        Bin::UGreater => Val::Bool(x > y),
        Bin::SGreater => Val::Bool(sx > sy),
        Bin::UGreaterEqual => Val::Bool(x >= y),
        Bin::SGreaterEqual => Val::Bool(sx >= sy),
        Bin::LogicalAnd | Bin::LogicalOr => unreachable!("handled above"),
    })
}

impl Machine<'_, '_> {
    /// The word `index` of buffer `slot`, checked against its length.
    fn word(&self, slot: u32, index: u32) -> Result<usize, String> {
        let length = self.memory[slot as usize].len();
        if (index as usize) < length {
            Ok(index as usize)
        } else {
            Err(format!("word {index} of buffer {slot}, past its {length}"))
        }
    }

    /// The element `index` of workgroup-shared array `slot`, checked against its length.
    fn shared_word(shared: &[Vec<Val>], slot: u32, index: u32) -> Result<usize, String> {
        let length = shared[slot as usize].len();
        if (index as usize) < length {
            Ok(index as usize)
        } else {
            Err(format!(
                "word {index} of shared array {slot}, past its {length}"
            ))
        }
    }

    /// Loads through `pointer` for invocation `me`.
    fn load(
        &mut self,
        invocation: &Invocation,
        pointer: Ptr,
        shared: &[Vec<Val>],
        shared_uses: &mut [Vec<Use>],
    ) -> Result<Val, String> {
        let me = invocation.id;
        match pointer {
            Ptr::Var(slot) => match invocation.vars[slot as usize] {
                Val::Undef => Err(format!("variable {slot} read before it is written")),
                value => Ok(value),
            },
            Ptr::InvocationId => Ok(Val::UVec3([me, 0, 0])),
            Ptr::LocalId => Ok(Val::UVec3([invocation.local_id, 0, 0])),
            Ptr::WorkgroupId => Ok(Val::UVec3([invocation.group_id, 0, 0])),
            Ptr::PushWord(offset) => {
                let at = offset as usize;
                let bytes = self
                    .push
                    .get(at..at + 4)
                    .ok_or_else(|| format!("push-constant byte {at}, past the range"))?;
                Ok(Val::Int(u32::from_ne_bytes(bytes.try_into().expect("4"))))
            }
            Ptr::Element(slot, index) => {
                let at = self.word(slot, index)?;
                if self.module.buffers[slot as usize].writable {
                    let used = &mut self.uses[slot as usize][at];
                    if other(used.writer, me) || other(used.atomic, me) {
                        return Err(format!("a race on word {at} of buffer {slot}"));
                    }
                    join(&mut used.reader, me);
                }
                Ok(Val::Int(self.memory[slot as usize][at]))
            }
            Ptr::SharedElement(slot, index) => {
                let at = Self::shared_word(shared, slot, index)?;
                let used = &mut shared_uses[slot as usize][at];
                if other(used.writer, me) || other(used.atomic, me) {
                    return Err(format!("a race on word {at} of shared array {slot}"));
                }
                join(&mut used.reader, me);
                match shared[slot as usize][at] {
                    Val::Undef => Err(format!(
                        "shared array {slot} word {at} read before it is written"
                    )),
                    value => Ok(value),
                }
            }
            Ptr::PushBlock | Ptr::Block(_) | Ptr::SharedArray(_) => {
                Err("a load of a whole block".into())
            }
        }
    }

    /// Stores `value` through `pointer` for `invocation`.
    fn store(
        &mut self,
        invocation: &mut Invocation,
        pointer: Ptr,
        value: Val,
        shared: &mut [Vec<Val>],
        shared_uses: &mut [Vec<Use>],
    ) -> Result<(), String> {
        if value == Val::Undef {
            return Err("a store of an undefined value".into());
        }
        match pointer {
            Ptr::Var(slot) => {
                invocation.vars[slot as usize] = value;
                Ok(())
            }
            Ptr::Element(slot, index) => {
                let at = self.word(slot, index)?;
                if !self.module.buffers[slot as usize].writable {
                    return Err(format!("a store to read-only buffer {slot}"));
                }
                let me = invocation.id;
                let used = &mut self.uses[slot as usize][at];
                if other(used.writer, me) || other(used.reader, me) || other(used.atomic, me) {
                    return Err(format!("a race on word {at} of buffer {slot}"));
                }
                join(&mut used.writer, me);
                self.memory[slot as usize][at] = int(value)?;
                Ok(())
            }
            Ptr::SharedElement(slot, index) => {
                let at = Self::shared_word(shared, slot, index)?;
                let me = invocation.id;
                let used = &mut shared_uses[slot as usize][at];
                if other(used.writer, me) || other(used.reader, me) || other(used.atomic, me) {
                    return Err(format!("a race on word {at} of shared array {slot}"));
                }
                join(&mut used.writer, me);
                shared[slot as usize][at] = Val::Int(int(value)?);
                Ok(())
            }
            _ => Err(format!("a store through {pointer:?}")),
        }
    }

    /// Runs `invocation`'s next instruction. O(1), or O(k) for an access chain
    /// or call of k operands.
    fn step(
        &mut self,
        invocation: &mut Invocation,
        shared: &mut [Vec<Val>],
        shared_uses: &mut [Vec<Use>],
    ) -> Result<Step, String> {
        invocation.ran += 1;
        if invocation.ran > MAX_STEPS {
            return Err("more instructions than the step limit".into());
        }
        let pos = (invocation.block, invocation.at);
        let inst = self.module.blocks[invocation.block]
            .get(invocation.at)
            .ok_or("a block without a terminator")?;
        invocation.at += 1;
        let get = |invocation: &Invocation, id: u32| -> Result<Val, String> {
            match invocation.values.get(id as usize) {
                Some(Val::Undef) | None => Err(format!("ID {id} used before it is computed")),
                Some(&value) => Ok(value),
            }
        };
        let pointer = |invocation: &Invocation, id: u32| -> Result<Ptr, String> {
            match get(invocation, id)? {
                Val::Ptr(pointer) => Ok(pointer),
                other => Err(format!("{other:?} where a pointer belongs")),
            }
        };
        let (result, value) = match inst {
            Inst::Load { result, pointer: p } => {
                let target = pointer(invocation, *p)?;
                (*result, self.load(invocation, target, shared, shared_uses)?)
            }
            Inst::Store { pointer: p, value } => {
                let (target, value) = (pointer(invocation, *p)?, get(invocation, *value)?);
                self.store(invocation, target, value, shared, shared_uses)?;
                return Ok(Step::Continue);
            }
            Inst::Chain {
                result,
                base,
                indexes,
            } => {
                let indexes = indexes
                    .iter()
                    .map(|&index| get(invocation, index).and_then(int))
                    .collect::<Result<Vec<u32>, String>>()?;
                let target = match (pointer(invocation, *base)?, indexes.as_slice()) {
                    (Ptr::PushBlock, &[member]) => Ptr::PushWord(
                        *self
                            .module
                            .push_offsets
                            .get(member as usize)
                            .ok_or("a push-constant member past the block")?,
                    ),
                    (Ptr::Block(slot), &[0, index]) => Ptr::Element(slot, index),
                    (Ptr::SharedArray(slot), &[index]) => Ptr::SharedElement(slot, index),
                    (base, _) => return Err(format!("an access chain into {base:?}")),
                };
                (*result, Val::Ptr(target))
            }
            Inst::Extract {
                result,
                composite,
                index,
            } => match get(invocation, *composite)? {
                Val::UVec3(components) if *index < 3 => {
                    (*result, Val::Int(components[*index as usize]))
                }
                Val::U32Pair(parts) if *index < 2 => (*result, Val::Int(parts[*index as usize])),
                other => return Err(format!("an extract from {other:?}")),
            },
            Inst::Bitcast { result, operand } => {
                (*result, Val::Int(int(get(invocation, *operand)?)?))
            }
            Inst::Not { result, operand } => {
                (*result, Val::Bool(!boolean(get(invocation, *operand)?)?))
            }
            Inst::BitCount { result, operand } => (
                *result,
                Val::Int(int(get(invocation, *operand)?)?.count_ones()),
            ),
            Inst::Binary { result, op, a, b } => (
                *result,
                binary(*op, get(invocation, *a)?, get(invocation, *b)?)?,
            ),
            Inst::UMulExtended { result, a, b } => {
                let (a, b) = (int(get(invocation, *a)?)?, int(get(invocation, *b)?)?);
                let product = u64::from(a) * u64::from(b);
                (
                    *result,
                    Val::U32Pair([product as u32, (product >> 32) as u32]),
                )
            }
            Inst::Select {
                result,
                condition,
                a,
                b,
            } => {
                let (a, b) = (get(invocation, *a)?, get(invocation, *b)?);
                let chosen = if boolean(get(invocation, *condition)?)? {
                    a
                } else {
                    b
                };
                (*result, chosen)
            }
            Inst::Ext {
                result,
                function,
                args,
            } => {
                let args = args
                    .iter()
                    .map(|&arg| get(invocation, arg).and_then(int))
                    .collect::<Result<Vec<u32>, String>>()?;
                let value = match function {
                    Ext::Abs => (args[0] as i32).wrapping_abs() as u32,
                    Ext::Min => (args[0] as i32).min(args[1] as i32) as u32,
                    Ext::Max => (args[0] as i32).max(args[1] as i32) as u32,
                    Ext::FindUMsb => {
                        let u = args[0];
                        if u == 0 {
                            u32::MAX
                        } else {
                            31 - u.leading_zeros()
                        }
                    }
                };
                (*result, Val::Int(value))
            }
            Inst::Atomic {
                adds,
                workgroup_scope,
                result,
                pointer: p,
                value,
            } => {
                let given = int(get(invocation, *value)?)?;
                let me = invocation.id;
                let old = match pointer(invocation, *p)? {
                    Ptr::Element(slot, index) => {
                        if *workgroup_scope {
                            return Err("a workgroup-scoped atomic on a storage buffer".into());
                        }
                        let at = self.word(slot, index)?;
                        if !self.module.buffers[slot as usize].writable {
                            return Err(format!("an atomic operation on read-only buffer {slot}"));
                        }
                        let used = &mut self.uses[slot as usize][at];
                        if other(used.writer, me) || other(used.reader, me) {
                            return Err(format!("a race on word {at} of buffer {slot}"));
                        }
                        join(&mut used.atomic, me);
                        self.stats.global_atomics += 1;
                        if at == 0 {
                            self.stats.global_hot_atomics += 1;
                        }
                        let word = &mut self.memory[slot as usize][at];
                        let old = *word;
                        *word = if *adds {
                            old.wrapping_add(given)
                        } else {
                            given
                        };
                        old
                    }
                    Ptr::SharedElement(slot, index) => {
                        if !*workgroup_scope {
                            return Err("a device-scoped atomic on workgroup-shared memory".into());
                        }
                        let at = Self::shared_word(shared, slot, index)?;
                        let used = &mut shared_uses[slot as usize][at];
                        if other(used.writer, me) || other(used.reader, me) {
                            return Err(format!("a race on word {at} of shared array {slot}"));
                        }
                        join(&mut used.atomic, me);
                        self.stats.workgroup_atomics += 1;
                        let cell = &mut shared[slot as usize][at];
                        let old = match *cell {
                            Val::Int(bits) => bits,
                            Val::Undef => {
                                return Err(format!(
                                    "atomic on uninitialised shared array {slot} word {at}"
                                ));
                            }
                            other => {
                                return Err(format!("{other:?} where an integer belongs"));
                            }
                        };
                        *cell = Val::Int(if *adds {
                            old.wrapping_add(given)
                        } else {
                            given
                        });
                        old
                    }
                    _ => return Err("an atomic operation outside a buffer or shared array".into()),
                };
                (*result, Val::Int(old))
            }
            Inst::WorkgroupBarrier => return Ok(Step::Barrier(pos)),
            Inst::Branch(target) => {
                (invocation.block, invocation.at) = (*target, 0);
                return Ok(Step::Continue);
            }
            Inst::BranchIf {
                condition,
                then,
                otherwise,
            } => {
                let taken = boolean(get(invocation, *condition)?)?;
                invocation.block = if taken { *then } else { *otherwise };
                invocation.at = 0;
                return Ok(Step::Continue);
            }
            Inst::Return => return Ok(Step::Return),
        };
        invocation.values[result as usize] = value;
        Ok(Step::Continue)
    }
}

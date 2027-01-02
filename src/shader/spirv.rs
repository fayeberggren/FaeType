//! SPIR-V 1.5 emission for Vulkan: one `GLCompute` entry point, `main`,
//! under logical addressing and the GLSL450 memory model, with the
//! `Shader` capability alone.

use std::collections::HashMap;

use super::ir::{
    Access, Atomic, AtomicTarget, Binary, Compare, Expr, Function, Place, Scalar, Shader, Stmt,
    Value, ValueType,
};

const MAGIC: u32 = 0x0723_0203;
const VERSION_1_5: u32 = 0x0001_0500;

/// The opcodes the emitter writes.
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

const CAPABILITY_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;
const MODEL_GL_COMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;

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

/// Memory and execution scopes, and memory semantics.
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SEMANTICS_RELAXED: u32 = 0;
/// `AcquireRelease` (0x8) | `WorkgroupMemory` (0x100).
const SEMANTICS_WORKGROUP_ACQ_REL: u32 = 0x108;

/// `GLSL.std.450`'s instruction numbers.
mod glsl {
    pub const S_ABS: u32 = 5;
    pub const S_MIN: u32 = 39;
    pub const S_MAX: u32 = 42;
    pub const FIND_U_MSB: u32 = 75;
}

/// Appends an instruction: its word count and opcode, then `operands`.
/// O(w) for w operand words.
fn instruction(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    out.push((((operands.len() + 1) as u32) << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

/// A literal string's words: UTF-8, NUL-terminated, padded with NULs to a
/// whole word, little-endian within each. O(l) for l bytes.
fn string(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Function,
    Scalar(Scalar),
    /// Undecorated two-`u32` struct returned by `OpUMulExtended`.
    U32Pair,
    /// The `uvec3` of `GlobalInvocationId`.
    UVec3,
    /// The push constants: a `Block` struct of this many `u32` words.
    Push(usize),
    /// A fixed-length array of the element type ID.
    Array(u32, u32),
    /// A runtime array of the element type ID, with its stride.
    RuntimeArray(u32, u32),
    /// The `Block` struct around a storage buffer's array type ID.
    Wrapper(u32),
    /// A pointer of a storage class to a type ID.
    Pointer(u32, u32),
}

struct Emitter<'a> {
    shader: &'a Shader,
    /// The last ID allocated.
    last_id: u32,
    annotations: Vec<u32>,
    /// Types, constants, and global variables, in dependency order.
    globals: Vec<u32>,
    /// The function's variables, at the start of its first block.
    variables: Vec<u32>,
    /// The function's code after its variables.
    code: Vec<u32>,
    types: HashMap<TypeKey, u32>,
    constants: HashMap<(Scalar, u32), u32>,
    /// Each value's ID, 0 until it is computed.
    values: Vec<u32>,
    var_ids: Vec<u32>,
    buffer_ids: Vec<u32>,
    shared_ids: Vec<u32>,
    invocation_id: u32,
    local_id: u32,
    workgroup_id: u32,
    push_id: u32,
    glsl: u32,
}

impl Shader {
    /// The kernel as a SPIR-V 1.5 module with one entry point, `main`.
    /// O(n) for n statements and values.
    pub fn spirv(&self) -> Vec<u32> {
        Emitter::new(self).module()
    }
}

impl<'a> Emitter<'a> {
    /// O(v) for v values.
    fn new(shader: &'a Shader) -> Emitter<'a> {
        Emitter {
            shader,
            last_id: 0,
            annotations: Vec::new(),
            globals: Vec::new(),
            variables: Vec::new(),
            code: Vec::new(),
            types: HashMap::new(),
            constants: HashMap::new(),
            values: vec![0; shader.values.len()],
            var_ids: Vec::new(),
            buffer_ids: Vec::new(),
            shared_ids: Vec::new(),
            invocation_id: 0,
            local_id: 0,
            workgroup_id: 0,
            push_id: 0,
            glsl: 0,
        }
    }

    fn id(&mut self) -> u32 {
        self.last_id += 1;
        self.last_id
    }

    fn decorate(&mut self, target: u32, decoration: u32, operands: &[u32]) {
        let mut words = vec![target, decoration];
        words.extend_from_slice(operands);
        instruction(&mut self.annotations, op::DECORATE, &words);
    }

    fn member_offset(&mut self, structure: u32, member: u32, offset: u32) {
        instruction(
            &mut self.annotations,
            op::MEMBER_DECORATE,
            &[structure, member, DECORATION_OFFSET, offset],
        );
    }

    /// The ID of the type `key`, emitted with what it is made of on first
    /// use. O(1) amortised, plus the push constants' words on first use.
    fn type_id(&mut self, key: TypeKey) -> u32 {
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = match key {
            TypeKey::Void => {
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_VOID, &[id]);
                id
            }
            TypeKey::Function => {
                let void = self.type_id(TypeKey::Void);
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_FUNCTION, &[id, void]);
                id
            }
            TypeKey::Scalar(scalar) => {
                let id = self.id();
                match scalar {
                    Scalar::Bool => instruction(&mut self.globals, op::TYPE_BOOL, &[id]),
                    Scalar::U32 => instruction(&mut self.globals, op::TYPE_INT, &[id, 32, 0]),
                    Scalar::I32 => instruction(&mut self.globals, op::TYPE_INT, &[id, 32, 1]),
                }
                id
            }
            TypeKey::U32Pair => {
                let u32_ty = self.type_id(TypeKey::Scalar(Scalar::U32));
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_STRUCT, &[id, u32_ty, u32_ty]);
                id
            }
            TypeKey::UVec3 => {
                let component = self.type_id(TypeKey::Scalar(Scalar::U32));
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_VECTOR, &[id, component, 3]);
                id
            }
            TypeKey::Push(words) => {
                let word = self.type_id(TypeKey::Scalar(Scalar::U32));
                let id = self.id();
                let mut operands = vec![id];
                operands.extend(std::iter::repeat_n(word, words));
                instruction(&mut self.globals, op::TYPE_STRUCT, &operands);
                for member in 0..words as u32 {
                    self.member_offset(id, member, 4 * member);
                }
                self.decorate(id, DECORATION_BLOCK, &[]);
                id
            }
            TypeKey::Array(element, len) => {
                let count = self.constant(Scalar::U32, len);
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_ARRAY, &[id, element, count]);
                id
            }
            TypeKey::RuntimeArray(element, stride) => {
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_RUNTIME_ARRAY, &[id, element]);
                self.decorate(id, DECORATION_ARRAY_STRIDE, &[stride]);
                id
            }
            TypeKey::Wrapper(array) => {
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_STRUCT, &[id, array]);
                self.member_offset(id, 0, 0);
                self.decorate(id, DECORATION_BLOCK, &[]);
                id
            }
            TypeKey::Pointer(class, pointee) => {
                let id = self.id();
                instruction(&mut self.globals, op::TYPE_POINTER, &[id, class, pointee]);
                id
            }
        };
        self.types.insert(key, id);
        id
    }

    fn scalar_type(&mut self, scalar: Scalar) -> u32 {
        self.type_id(TypeKey::Scalar(scalar))
    }

    fn value_type(&mut self, ty: ValueType) -> u32 {
        match ty {
            ValueType::Scalar(scalar) => self.scalar_type(scalar),
            ValueType::U32Pair => self.type_id(TypeKey::U32Pair),
        }
    }

    fn pointer_type(&mut self, class: u32, scalar: Scalar) -> u32 {
        let pointee = self.scalar_type(scalar);
        self.type_id(TypeKey::Pointer(class, pointee))
    }

    /// The ID of the constant of type `scalar` with `bits`.
    fn constant(&mut self, scalar: Scalar, bits: u32) -> u32 {
        if let Some(&id) = self.constants.get(&(scalar, bits)) {
            return id;
        }
        let ty = self.scalar_type(scalar);
        let id = self.id();
        match (scalar, bits) {
            (Scalar::Bool, 0) => instruction(&mut self.globals, op::CONSTANT_FALSE, &[ty, id]),
            (Scalar::Bool, _) => instruction(&mut self.globals, op::CONSTANT_TRUE, &[ty, id]),
            _ => instruction(&mut self.globals, op::CONSTANT, &[ty, id, bits]),
        }
        self.constants.insert((scalar, bits), id);
        id
    }

    /// A signed index constant, as access chains take.
    fn index(&mut self, index: usize) -> u32 {
        self.constant(Scalar::I32, index as u32)
    }

    /// The ID of `value` as an operand: its constant, or the result of the
    /// instruction that computed it.
    fn operand(&mut self, value: Value) -> u32 {
        let info = &self.shader.values[value.index()];
        if let Expr::Const(bits) = info.expr {
            let ValueType::Scalar(scalar) = info.ty else {
                unreachable!("constants are always scalar");
            };
            return self.constant(scalar, bits);
        }
        let id = self.values[value.index()];
        debug_assert_ne!(id, 0, "values are computed before use");
        id
    }

    /// Declares a global variable of the type `pointee` in `class`.
    fn global_variable(&mut self, class: u32, pointee: u32) -> u32 {
        let pointer = self.type_id(TypeKey::Pointer(class, pointee));
        let id = self.id();
        instruction(&mut self.globals, op::VARIABLE, &[pointer, id, class]);
        id
    }

    /// Declares the invocation built-ins, push constants, storage buffers,
    /// and workgroup-shared arrays. O(w + b + s) for w push-constant words,
    /// b buffers, and s shared arrays.
    fn interface(&mut self) {
        let shader = self.shader;
        if shader.invocation_id {
            let vector = self.type_id(TypeKey::UVec3);
            self.invocation_id = self.global_variable(STORAGE_INPUT, vector);
            self.decorate(
                self.invocation_id,
                DECORATION_BUILT_IN,
                &[BUILT_IN_GLOBAL_INVOCATION_ID],
            );
        }
        if shader.local_id {
            let vector = self.type_id(TypeKey::UVec3);
            self.local_id = self.global_variable(STORAGE_INPUT, vector);
            self.decorate(
                self.local_id,
                DECORATION_BUILT_IN,
                &[BUILT_IN_LOCAL_INVOCATION_ID],
            );
        }
        if shader.workgroup_id {
            let vector = self.type_id(TypeKey::UVec3);
            self.workgroup_id = self.global_variable(STORAGE_INPUT, vector);
            self.decorate(
                self.workgroup_id,
                DECORATION_BUILT_IN,
                &[BUILT_IN_WORKGROUP_ID],
            );
        }
        if let Some(words) = shader.push {
            let block = self.type_id(TypeKey::Push(words));
            self.push_id = self.global_variable(STORAGE_PUSH_CONSTANT, block);
        }
        for buffer in &shader.buffers {
            let element = self.scalar_type(buffer.element);
            let array = self.type_id(TypeKey::RuntimeArray(element, 4));
            let wrapper = self.type_id(TypeKey::Wrapper(array));
            let id = self.global_variable(STORAGE_STORAGE_BUFFER, wrapper);
            self.decorate(id, DECORATION_DESCRIPTOR_SET, &[buffer.set]);
            self.decorate(id, DECORATION_BINDING, &[buffer.binding]);
            if buffer.access == Access::Read {
                self.decorate(id, DECORATION_NON_WRITABLE, &[]);
            }
            self.buffer_ids.push(id);
        }
        for shared in &shader.shared {
            let element = self.scalar_type(shared.element);
            let array = self.type_id(TypeKey::Array(element, shared.len));
            let id = self.global_variable(STORAGE_WORKGROUP, array);
            self.shared_ids.push(id);
        }
    }

    /// A pointer to `place`, through an access chain for push-constant
    /// words and buffer elements.
    fn pointer(&mut self, place: Place) -> u32 {
        match place {
            Place::Var(index) => self.var_ids[index],
            Place::Push(word) => {
                let pointer = self.pointer_type(STORAGE_PUSH_CONSTANT, Scalar::U32);
                let member = self.index(word);
                let id = self.id();
                instruction(
                    &mut self.code,
                    op::ACCESS_CHAIN,
                    &[pointer, id, self.push_id, member],
                );
                id
            }
            Place::Buffer { buffer, index } => {
                let element = self.shader.buffers[buffer].element;
                let pointer = self.pointer_type(STORAGE_STORAGE_BUFFER, element);
                let array = self.index(0);
                let element = self.operand(index);
                let id = self.id();
                instruction(
                    &mut self.code,
                    op::ACCESS_CHAIN,
                    &[pointer, id, self.buffer_ids[buffer], array, element],
                );
                id
            }
            Place::Shared { shared, index } => {
                let element = self.shader.shared[shared].element;
                let pointer = self.pointer_type(STORAGE_WORKGROUP, element);
                let element = self.operand(index);
                let id = self.id();
                instruction(
                    &mut self.code,
                    op::ACCESS_CHAIN,
                    &[pointer, id, self.shared_ids[shared], element],
                );
                id
            }
        }
    }

    /// Emits the instructions that compute `value`. O(o) for o operands.
    fn value(&mut self, value: Value) {
        let shader = self.shader;
        let info = &shader.values[value.index()];
        let ty = self.value_type(info.ty);
        let signed =
            |operand: &Value| shader.values[operand.index()].ty == ValueType::Scalar(Scalar::I32);
        let (opcode, operands): (u16, Vec<u32>) = match &info.expr {
            Expr::Const(_) => unreachable!("constants are not computed in code"),
            Expr::InvocationX | Expr::LocalX | Expr::WorkgroupX => {
                let source = match info.expr {
                    Expr::InvocationX => self.invocation_id,
                    Expr::LocalX => self.local_id,
                    Expr::WorkgroupX => self.workgroup_id,
                    _ => unreachable!(),
                };
                let vector = self.type_id(TypeKey::UVec3);
                let loaded = self.id();
                instruction(&mut self.code, op::LOAD, &[vector, loaded, source]);
                (op::COMPOSITE_EXTRACT, vec![loaded, 0])
            }
            Expr::Not(operand) => (op::LOGICAL_NOT, vec![self.operand(*operand)]),
            Expr::Binary(binary, a, b) => {
                let signed = signed(a);
                let opcode = match binary {
                    Binary::Add => op::I_ADD,
                    Binary::Sub => op::I_SUB,
                    Binary::Mul => op::I_MUL,
                    Binary::Div if signed => op::S_DIV,
                    Binary::Div => op::U_DIV,
                    Binary::Rem if signed => op::S_REM,
                    Binary::Rem => op::U_MOD,
                    Binary::BitAnd => op::BITWISE_AND,
                    Binary::BitOr => op::BITWISE_OR,
                    Binary::BitXor => op::BITWISE_XOR,
                    Binary::Shl => op::SHIFT_LEFT_LOGICAL,
                    Binary::Shr if signed => op::SHIFT_RIGHT_ARITHMETIC,
                    Binary::Shr => op::SHIFT_RIGHT_LOGICAL,
                    Binary::LogicalAnd => op::LOGICAL_AND,
                    Binary::LogicalOr => op::LOGICAL_OR,
                };
                (opcode, vec![self.operand(*a), self.operand(*b)])
            }
            Expr::Compare(compare, a, b) => {
                let opcode = match (compare, signed(a)) {
                    (Compare::Lt, true) => op::S_LESS_THAN,
                    (Compare::Lt, false) => op::U_LESS_THAN,
                    (Compare::Gt, true) => op::S_GREATER_THAN,
                    (Compare::Gt, false) => op::U_GREATER_THAN,
                    (Compare::Ge, true) => op::S_GREATER_THAN_EQUAL,
                    (Compare::Ge, false) => op::U_GREATER_THAN_EQUAL,
                    (Compare::Eq, _) => op::I_EQUAL,
                };
                (opcode, vec![self.operand(*a), self.operand(*b)])
            }
            Expr::Select(condition, a, b) => (
                op::SELECT,
                vec![self.operand(*condition), self.operand(*a), self.operand(*b)],
            ),
            Expr::Call(function, arguments) => {
                let number = match function {
                    Function::Abs => glsl::S_ABS,
                    Function::Min => glsl::S_MIN,
                    Function::Max => glsl::S_MAX,
                    Function::FindUMsb => glsl::FIND_U_MSB,
                };
                let mut words = vec![self.glsl, number];
                words.extend(arguments.iter().map(|&argument| self.operand(argument)));
                (op::EXT_INST, words)
            }
            Expr::Bitcast(operand) => (op::BITCAST, vec![self.operand(*operand)]),
            Expr::BitCount(operand) => (op::BIT_COUNT, vec![self.operand(*operand)]),
            Expr::UMulExtended(a, b) => {
                (op::U_MUL_EXTENDED, vec![self.operand(*a), self.operand(*b)])
            }
            Expr::Extract(composite, index) => (
                op::COMPOSITE_EXTRACT,
                vec![self.operand(*composite), *index],
            ),
            Expr::Load(place) => (op::LOAD, vec![self.pointer(*place)]),
            Expr::Atomic {
                operation,
                target,
                index,
                value: given,
            } => {
                let (place, scope) = match *target {
                    AtomicTarget::Buffer(buffer) => (
                        Place::Buffer {
                            buffer,
                            index: *index,
                        },
                        SCOPE_DEVICE,
                    ),
                    AtomicTarget::Shared(shared) => (
                        Place::Shared {
                            shared,
                            index: *index,
                        },
                        SCOPE_WORKGROUP,
                    ),
                };
                let pointer = self.pointer(place);
                let scope = self.constant(Scalar::U32, scope);
                let semantics = self.constant(Scalar::U32, SEMANTICS_RELAXED);
                let opcode = match operation {
                    Atomic::Add => op::ATOMIC_I_ADD,
                    Atomic::Exchange => op::ATOMIC_EXCHANGE,
                };
                (
                    opcode,
                    vec![pointer, scope, semantics, self.operand(*given)],
                )
            }
        };
        let id = self.id();
        let mut words = vec![ty, id];
        words.extend(operands);
        instruction(&mut self.code, opcode, &words);
        self.values[value.index()] = id;
    }

    fn label(&mut self, id: u32) {
        instruction(&mut self.code, op::LABEL, &[id]);
    }

    /// Emits `block` into the current SPIR-V block, with `merge` the
    /// innermost loop's merge block. O(n) for n statements.
    fn block(&mut self, block: &[Stmt], merge: Option<u32>) {
        for stmt in block {
            match stmt {
                Stmt::Let(value) => self.value(*value),
                Stmt::Store(place, value) => {
                    let pointer = self.pointer(*place);
                    let value = self.operand(*value);
                    instruction(&mut self.code, op::STORE, &[pointer, value]);
                }
                Stmt::WorkgroupBarrier => {
                    let scope = self.constant(Scalar::U32, SCOPE_WORKGROUP);
                    let semantics = self.constant(Scalar::U32, SEMANTICS_WORKGROUP_ACQ_REL);
                    instruction(
                        &mut self.code,
                        op::CONTROL_BARRIER,
                        &[scope, scope, semantics],
                    );
                }
                Stmt::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    let condition = self.operand(*condition);
                    let end = self.id();
                    let then_label = self.id();
                    let else_label = if otherwise.is_empty() { end } else { self.id() };
                    instruction(&mut self.code, op::SELECTION_MERGE, &[end, 0]);
                    instruction(
                        &mut self.code,
                        op::BRANCH_CONDITIONAL,
                        &[condition, then_label, else_label],
                    );
                    self.label(then_label);
                    self.block(then, merge);
                    instruction(&mut self.code, op::BRANCH, &[end]);
                    if !otherwise.is_empty() {
                        self.label(else_label);
                        self.block(otherwise, merge);
                        instruction(&mut self.code, op::BRANCH, &[end]);
                    }
                    self.label(end);
                }
                Stmt::Loop(body) => {
                    let header = self.id();
                    let end = self.id();
                    let continue_target = self.id();
                    let body_label = self.id();
                    instruction(&mut self.code, op::BRANCH, &[header]);
                    self.label(header);
                    instruction(&mut self.code, op::LOOP_MERGE, &[end, continue_target, 0]);
                    instruction(&mut self.code, op::BRANCH, &[body_label]);
                    self.label(body_label);
                    self.block(body, Some(end));
                    instruction(&mut self.code, op::BRANCH, &[continue_target]);
                    self.label(continue_target);
                    instruction(&mut self.code, op::BRANCH, &[header]);
                    self.label(end);
                }
                Stmt::BreakIf(condition) => {
                    let end = merge.expect("break_if is inside a loop");
                    let condition = self.operand(*condition);
                    let next = self.id();
                    instruction(
                        &mut self.code,
                        op::BRANCH_CONDITIONAL,
                        &[condition, end, next],
                    );
                    self.label(next);
                }
            }
        }
    }

    /// The whole module. O(n) for n statements and values.
    fn module(mut self) -> Vec<u32> {
        let shader = self.shader;
        self.glsl = self.id();
        self.interface();
        let void = self.type_id(TypeKey::Void);
        let function_type = self.type_id(TypeKey::Function);
        let main = self.id();
        let entry = self.id();
        for &scalar in &shader.vars {
            let pointer = self.pointer_type(STORAGE_FUNCTION, scalar);
            let id = self.id();
            instruction(
                &mut self.variables,
                op::VARIABLE,
                &[pointer, id, STORAGE_FUNCTION],
            );
            self.var_ids.push(id);
        }
        self.block(&shader.body, None);
        instruction(&mut self.code, op::RETURN, &[]);

        let mut words = vec![MAGIC, VERSION_1_5, 0, self.last_id + 1, 0];
        instruction(&mut words, op::CAPABILITY, &[CAPABILITY_SHADER]);
        let mut import = vec![self.glsl];
        import.extend(string("GLSL.std.450"));
        instruction(&mut words, op::EXT_INST_IMPORT, &import);
        instruction(
            &mut words,
            op::MEMORY_MODEL,
            &[ADDRESSING_LOGICAL, MEMORY_GLSL450],
        );
        let mut entry_point = vec![MODEL_GL_COMPUTE, main];
        entry_point.extend(string("main"));
        // SPIR-V 1.4 and later list every global variable the entry point
        // uses.
        for id in [
            self.invocation_id,
            self.local_id,
            self.workgroup_id,
            self.push_id,
        ] {
            if id != 0 {
                entry_point.push(id);
            }
        }
        entry_point.extend(&self.buffer_ids);
        entry_point.extend(&self.shared_ids);
        instruction(&mut words, op::ENTRY_POINT, &entry_point);
        instruction(
            &mut words,
            op::EXECUTION_MODE,
            &[main, MODE_LOCAL_SIZE, shader.local_size, 1, 1],
        );
        words.extend(&self.annotations);
        words.extend(&self.globals);
        instruction(&mut words, op::FUNCTION, &[void, main, 0, function_type]);
        instruction(&mut words, op::LABEL, &[entry]);
        words.extend(&self.variables);
        words.extend(&self.code);
        instruction(&mut words, op::FUNCTION_END, &[]);
        words
    }
}

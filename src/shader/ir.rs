//! The intermediate form a kernel is recorded in, the builder that records
//! it, and the checks that run when it is finished: scopes, structured
//! control flow, and the interface.
//!
//! Value handles carry no reference to the builder, so operators on them
//! reach the kernel being built through a thread-local slot that [`build`]
//! fills for the duration of its closure and empties after.

use std::cell::RefCell;
use std::fmt;
use std::marker::PhantomData;

use super::value::{Bool, Handle, I32, U32};

/// A value's type: a 32-bit unsigned or signed integer, or a boolean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    U32,
    I32,
    Bool,
}

/// The type of an IR value. `U32Pair` is internal and does not implement
/// `Handle`, keeping variables, buffers, shared arrays, `select`, and binary
/// operations strictly 32-bit scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ValueType {
    Scalar(Scalar),
    /// The `(low, high)` 32-bit word pair produced by `OpUMulExtended`.
    U32Pair,
}

/// A value the kernel computes, by its index among the kernel's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value(u32);

impl Value {
    pub(crate) fn index(self) -> usize {
        self.0 as usize
    }
}

/// Whether a kernel writes a storage buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    ReadWrite,
}

/// A workgroup-shared array: a fixed-size array of `element`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedDecl {
    pub element: Scalar,
    pub len: u32,
}

/// Which memory an atomic operation acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtomicTarget {
    /// A storage buffer, at device scope.
    Buffer(usize),
    /// A workgroup-shared array, at workgroup scope.
    Shared(usize),
}
/// A storage buffer: a runtime array of `element` at a descriptor set and
/// binding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BufferDecl {
    pub set: u32,
    pub binding: u32,
    pub element: Scalar,
    pub access: Access,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    LogicalAnd,
    LogicalOr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Compare {
    Lt,
    Gt,
    Ge,
    Eq,
}

/// What an atomic operation leaves in the element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Atomic {
    /// Its sum with the value.
    Add,
    /// The value.
    Exchange,
}

/// GLSL.std.450's integer functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Function {
    Abs,
    Min,
    Max,
    FindUMsb,
}

/// Where a load reads or a store writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// A push-constant word, by index.
    Push(usize),
    /// An element of a storage buffer.
    Buffer { buffer: usize, index: Value },
    /// An element of a workgroup-shared array.
    Shared { shared: usize, index: Value },
    /// A function variable, by index.
    Var(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Expr {
    /// A constant's bits: a `u32`, an `i32`'s, or 0 and 1 for a `Bool`.
    Const(u32),
    /// The invocation's index in the dispatch along x.
    InvocationX,
    /// The invocation's index in its workgroup along x.
    LocalX,
    /// The workgroup's index in the dispatch along x.
    WorkgroupX,
    /// Logical negation.
    Not(Value),
    Binary(Binary, Value, Value),
    Compare(Compare, Value, Value),
    Select(Value, Value, Value),
    Call(Function, Vec<Value>),
    /// A reinterpretation of the bits as the value's type.
    Bitcast(Value),
    /// How many bits are set.
    BitCount(Value),
    /// Unsigned 32 × 32 → 64-bit product as a `(low, high)` [`ValueType::U32Pair`].
    UMulExtended(Value, Value),
    /// Extracts word `0` (low) or `1` (high) from a [`ValueType::U32Pair`].
    Extract(Value, u32),
    Load(Place),
    /// An atomic operation with `value` on an integer element of a storage
    /// buffer or workgroup-shared array, whose old value it is.
    Atomic {
        operation: Atomic,
        target: AtomicTarget,
        index: Value,
        value: Value,
    },
}

impl Expr {
    /// Calls `f` with each operand. O(o) for o operands.
    pub(crate) fn for_each_operand(&self, mut f: impl FnMut(Value)) {
        match self {
            Expr::Const(_) | Expr::InvocationX | Expr::LocalX | Expr::WorkgroupX => {}
            Expr::Call(_, values) => values.iter().copied().for_each(f),
            Expr::Not(value)
            | Expr::Bitcast(value)
            | Expr::BitCount(value)
            | Expr::Extract(value, _) => f(*value),
            Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::UMulExtended(a, b) => {
                f(*a);
                f(*b);
            }
            Expr::Select(condition, a, b) => {
                f(*condition);
                f(*a);
                f(*b);
            }
            Expr::Load(place) => {
                if let Place::Buffer { index, .. } | Place::Shared { index, .. } = place {
                    f(*index);
                }
            }
            Expr::Atomic { index, value, .. } => {
                f(*index);
                f(*value);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Stmt {
    /// Computes the value, whose expression its info holds.
    Let(Value),
    Store(Place, Value),
    /// Synchronises all invocations and workgroup-shared memory of the workgroup.
    WorkgroupBarrier,
    If {
        condition: Value,
        then: Vec<Stmt>,
        otherwise: Vec<Stmt>,
    },
    Loop(Vec<Stmt>),
    /// Leaves the innermost loop when the condition holds.
    BreakIf(Value),
}

#[derive(Clone, Debug)]
pub(crate) struct ValueInfo {
    pub ty: ValueType,
    pub expr: Expr,
    /// The block that computes it; [`GLOBAL`] for constants.
    pub scope: u32,
}

/// The scope of constants, which every block sees.
const GLOBAL: u32 = 0;

/// Why a kernel could not be generated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// A value used outside the block that computes it, which does not
    /// dominate the use.
    OutOfScope,
    /// `break_if` outside a loop.
    OutsideLoop,
    /// A loop without a `break_if`, which never ends.
    EndlessLoop,
    /// A store or an atomic operation to a buffer declared read-only.
    ReadOnly,
    /// A binding, or push constants of another size, declared twice.
    Duplicate(&'static str),
    /// A workgroup-shared array with zero elements.
    EmptyShared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error {
    pub shader: &'static str,
    pub kind: ErrorKind,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = match self.kind {
            ErrorKind::OutOfScope => "uses a value outside the block that computes it",
            ErrorKind::OutsideLoop => "breaks outside a loop",
            ErrorKind::EndlessLoop => "has a loop without break_if",
            ErrorKind::ReadOnly => "writes a read-only buffer",
            ErrorKind::EmptyShared => "declares a zero-length shared array",
            ErrorKind::Duplicate(what) => {
                return write!(f, "shader {} declares {what} twice", self.shader);
            }
        };
        write!(f, "shader {} {what}", self.shader)
    }
}

impl std::error::Error for Error {}

/// A generated compute kernel: its interface and the statements of its one
/// entry point, which [`Shader::spirv`] emits.
#[derive(Debug)]
pub struct Shader {
    /// Invocations per workgroup along x; y and z are 1.
    pub local_size: u32,
    pub(crate) values: Vec<ValueInfo>,
    pub(crate) vars: Vec<Scalar>,
    /// Whether it reads the invocation's global index.
    pub(crate) invocation_id: bool,
    /// Whether it reads the invocation's local index in its workgroup.
    pub(crate) local_id: bool,
    /// Whether it reads the workgroup's index.
    pub(crate) workgroup_id: bool,
    /// Its push constants' `u32` words, if it has any.
    pub(crate) push: Option<usize>,
    pub(crate) buffers: Vec<BufferDecl>,
    pub(crate) shared: Vec<SharedDecl>,
    pub(crate) body: Vec<Stmt>,
}

enum OpenKind {
    Root,
    Then { condition: Value },
    Else { condition: Value, then: Vec<Stmt> },
    Loop,
}

/// A block being recorded.
struct Open {
    stmts: Vec<Stmt>,
    scope: u32,
    kind: OpenKind,
}

/// The kernel being recorded.
pub(crate) struct State {
    name: &'static str,
    local_size: u32,
    values: Vec<ValueInfo>,
    vars: Vec<Scalar>,
    invocation_id: bool,
    local_id: bool,
    workgroup_id: bool,
    push: Option<usize>,
    buffers: Vec<BufferDecl>,
    shared: Vec<SharedDecl>,
    open: Vec<Open>,
    next_scope: u32,
    error: Option<ErrorKind>,
}

thread_local! {
    static CURRENT: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Runs `f` on the kernel being built.
///
/// # Panics
///
/// Outside [`build`]'s closure, where no kernel is being built.
pub(crate) fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    CURRENT.with(|current| {
        let mut current = current.borrow_mut();
        f(current
            .as_mut()
            .expect("shader values are used only inside shader::build"))
    })
}

/// Empties the thread's slot when [`build`] returns or unwinds.
struct Reset;

impl Drop for Reset {
    fn drop(&mut self) {
        CURRENT.with(|current| current.borrow_mut().take());
    }
}

/// Records the compute kernel `name`, `local_size` invocations per
/// workgroup along x, from `body`, then checks it. O(n × d) for n recorded
/// operations and nesting depth d, as each operand's scope check walks the
/// open blocks.
///
/// # Panics
///
/// When called inside another kernel's `body`.
pub fn build(
    name: &'static str,
    local_size: u32,
    body: impl FnOnce(&mut Builder),
) -> Result<Shader, Error> {
    CURRENT.with(|current| {
        let mut current = current.borrow_mut();
        assert!(current.is_none(), "shader::build does not nest");
        *current = Some(State::new(name, local_size));
    });
    let reset = Reset;
    body(&mut Builder { _private: () });
    let state = CURRENT
        .with(|current| current.borrow_mut().take())
        .expect("the shader is still being built");
    drop(reset);
    state.finish()
}

impl State {
    fn new(name: &'static str, local_size: u32) -> State {
        State {
            name,
            local_size,
            values: Vec::new(),
            vars: Vec::new(),
            invocation_id: false,
            local_id: false,
            workgroup_id: false,
            push: None,
            buffers: Vec::new(),
            shared: Vec::new(),
            open: vec![Open {
                stmts: Vec::new(),
                scope: 1,
                kind: OpenKind::Root,
            }],
            next_scope: 2,
            error: None,
        }
    }

    /// Records the first error; later ones follow from it.
    fn fail(&mut self, kind: ErrorKind) {
        self.error.get_or_insert(kind);
    }

    /// Checks that `value` is computed in an open block, which dominates
    /// the current one. O(d) for nesting depth d.
    fn check_use(&mut self, value: Value) {
        let scope = self.values[value.index()].scope;
        if scope != GLOBAL && !self.open.iter().any(|open| open.scope == scope) {
            self.fail(ErrorKind::OutOfScope);
        }
    }

    fn push_stmt(&mut self, stmt: Stmt) {
        let top = self.open.last_mut().expect("the root block stays open");
        top.stmts.push(stmt);
    }

    /// Checks operand and result types for pair and unsigned-MSB expressions.
    /// O(1).
    fn check_expr_types(&self, ty: ValueType, expr: &Expr) {
        match expr {
            Expr::UMulExtended(a, b) => {
                assert_eq!(ty, ValueType::U32Pair, "UMulExtended returns U32Pair");
                assert_eq!(
                    self.values[a.index()].ty,
                    ValueType::Scalar(Scalar::U32),
                    "UMulExtended lhs must be U32"
                );
                assert_eq!(
                    self.values[b.index()].ty,
                    ValueType::Scalar(Scalar::U32),
                    "UMulExtended rhs must be U32"
                );
            }
            Expr::Extract(composite, index) => {
                assert_eq!(
                    ty,
                    ValueType::Scalar(Scalar::U32),
                    "Extract from U32Pair returns U32"
                );
                assert_eq!(
                    self.values[composite.index()].ty,
                    ValueType::U32Pair,
                    "Extract composite must be U32Pair"
                );
                assert!(
                    *index < 2,
                    "Extract index {index} out of bounds for U32Pair"
                );
            }
            Expr::Call(Function::FindUMsb, values) => {
                assert_eq!(ty, ValueType::Scalar(Scalar::U32), "FindUMsb returns U32");
                assert_eq!(values.len(), 1, "FindUMsb expects 1 operand");
                assert_eq!(
                    self.values[values[0].index()].ty,
                    ValueType::Scalar(Scalar::U32),
                    "FindUMsb operand must be U32"
                );
            }
            _ => {}
        }
    }

    /// A new value of type `ty` computed by `expr` in the current
    /// block. O(o × d) for o operands and nesting depth d.
    pub(crate) fn define_typed(&mut self, ty: ValueType, expr: Expr) -> Value {
        self.check_expr_types(ty, &expr);
        let mut operands = Vec::new();
        expr.for_each_operand(|operand| operands.push(operand));
        for operand in operands {
            self.check_use(operand);
        }
        match expr {
            Expr::InvocationX => self.invocation_id = true,
            Expr::LocalX => self.local_id = true,
            Expr::WorkgroupX => self.workgroup_id = true,
            _ => {}
        }
        let value = Value(self.values.len() as u32);
        let scope = self.open.last().expect("the root block stays open").scope;
        self.values.push(ValueInfo { ty, expr, scope });
        self.push_stmt(Stmt::Let(value));
        value
    }

    /// A new scalar value of type `scalar` computed by `expr` in the current
    /// block. O(o × d) for o operands and nesting depth d.
    pub(crate) fn define(&mut self, scalar: Scalar, expr: Expr) -> Value {
        self.define_typed(ValueType::Scalar(scalar), expr)
    }

    /// A constant of type `scalar` with `bits`, visible everywhere.
    pub(crate) fn constant(&mut self, scalar: Scalar, bits: u32) -> Value {
        let value = Value(self.values.len() as u32);
        self.values.push(ValueInfo {
            ty: ValueType::Scalar(scalar),
            expr: Expr::Const(bits),
            scope: GLOBAL,
        });
        value
    }

    /// Writes `value` to `place`. O(d) for nesting depth d.
    pub(crate) fn store(&mut self, place: Place, value: Value) {
        match place {
            Place::Buffer { buffer, index } => {
                if self.buffers[buffer].access == Access::Read {
                    self.fail(ErrorKind::ReadOnly);
                }
                self.check_use(index);
            }
            Place::Shared { index, .. } => {
                self.check_use(index);
            }
            Place::Push(_) | Place::Var(_) => {}
        }
        self.check_use(value);
        self.push_stmt(Stmt::Store(place, value));
    }

    fn open_block(&mut self, kind: OpenKind) {
        let scope = self.next_scope;
        self.next_scope += 1;
        self.open.push(Open {
            stmts: Vec::new(),
            scope,
            kind,
        });
    }

    /// O(d) for nesting depth d.
    fn begin_if(&mut self, condition: Value) {
        self.check_use(condition);
        self.open_block(OpenKind::Then { condition });
    }

    fn begin_else(&mut self) {
        let then = self.open.pop().expect("an if_ is open");
        let OpenKind::Then { condition } = then.kind else {
            unreachable!("begin_else follows begin_if");
        };
        self.open_block(OpenKind::Else {
            condition,
            then: then.stmts,
        });
    }

    fn end_if(&mut self) {
        let otherwise = self.open.pop().expect("an if_ is open");
        let OpenKind::Else { condition, then } = otherwise.kind else {
            unreachable!("end_if follows begin_else");
        };
        self.push_stmt(Stmt::If {
            condition,
            then,
            otherwise: otherwise.stmts,
        });
    }

    /// O(n) for n statements of the loop's body.
    fn end_loop(&mut self) {
        let body = self.open.pop().expect("a loop_ is open");
        debug_assert!(matches!(body.kind, OpenKind::Loop));
        if !breaks(&body.stmts) {
            self.fail(ErrorKind::EndlessLoop);
        }
        self.push_stmt(Stmt::Loop(body.stmts));
    }

    /// O(d) for nesting depth d.
    fn in_loop(&self) -> bool {
        self.open
            .iter()
            .any(|open| matches!(open.kind, OpenKind::Loop))
    }

    /// Hands over the recorded kernel, or its first error.
    fn finish(mut self) -> Result<Shader, Error> {
        if let Some(kind) = self.error {
            return Err(Error {
                shader: self.name,
                kind,
            });
        }
        debug_assert_eq!(self.open.len(), 1, "every block was closed");
        let body = self.open.pop().expect("the root block").stmts;
        Ok(Shader {
            local_size: self.local_size,
            values: self.values,
            vars: self.vars,
            invocation_id: self.invocation_id,
            local_id: self.local_id,
            workgroup_id: self.workgroup_id,
            push: self.push,
            buffers: self.buffers,
            shared: self.shared,
            body,
        })
    }
}

/// Whether a loop body has a `break_if` for its own loop, outside any
/// nested loop. O(n) for n statements.
fn breaks(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::BreakIf(_) => true,
        Stmt::If {
            then, otherwise, ..
        } => breaks(then) || breaks(otherwise),
        _ => false,
    })
}

/// The handle a kernel's body records through. Operators on value handles
/// append operations to the same kernel; the builder adds what needs an
/// explicit place in the program: the interface, structured control flow,
/// and variables.
pub struct Builder {
    _private: (),
}

/// A function variable, which carries a value across control flow.
pub struct Var<T> {
    index: usize,
    _type: PhantomData<T>,
}

impl<T: Handle> Var<T> {
    /// Its value here. O(d) for nesting depth d.
    pub fn get(&self) -> T {
        T::wrap(with(|state| {
            state.define(T::SCALAR, Expr::Load(Place::Var(self.index)))
        }))
    }

    /// Gives it `value`. O(d) for nesting depth d.
    pub fn set(&self, value: T) {
        with(|state| state.store(Place::Var(self.index), value.value()));
    }
}

/// A Rust type a storage buffer's elements may have, with the handle of a
/// loaded element.
pub trait Element {
    type Handle: Handle;
}

impl Element for u32 {
    type Handle = U32;
}

impl Element for i32 {
    type Handle = I32;
}

/// A storage buffer: a runtime array of `T`.
pub struct Buffer<T> {
    index: usize,
    _type: PhantomData<T>,
}

impl<T: Element> Buffer<T> {
    /// The element at `index`. O(d) for nesting depth d.
    pub fn load(&self, index: U32) -> T::Handle {
        T::Handle::wrap(with(|state| {
            state.define(
                T::Handle::SCALAR,
                Expr::Load(Place::Buffer {
                    buffer: self.index,
                    index: index.value(),
                }),
            )
        }))
    }

    /// Writes the element at `index`. O(d) for nesting depth d.
    pub fn store(&self, index: U32, value: T::Handle) {
        let place = Place::Buffer {
            buffer: self.index,
            index: index.value(),
        };
        with(|state| state.store(place, value.value()));
    }
}

impl Buffer<i32> {
    /// Adds `value` to the element at `index` atomically, at device scope
    /// with relaxed memory semantics, and returns the element's old value.
    /// O(d) for nesting depth d.
    pub fn atomic_add(&self, index: U32, value: I32) -> I32 {
        self.atomic(Atomic::Add, index, value)
    }

    /// Puts `value` into the element at `index` as [`Buffer::atomic_add`] adds it,
    /// and returns the element's old value. O(d) for nesting depth d.
    pub fn atomic_exchange(&self, index: U32, value: I32) -> I32 {
        self.atomic(Atomic::Exchange, index, value)
    }

    fn atomic(&self, operation: Atomic, index: U32, value: I32) -> I32 {
        I32::wrap(with(|state| {
            if state.buffers[self.index].access == Access::Read {
                state.fail(ErrorKind::ReadOnly);
            }
            state.define(
                Scalar::I32,
                Expr::Atomic {
                    operation,
                    target: AtomicTarget::Buffer(self.index),
                    index: index.value(),
                    value: value.value(),
                },
            )
        }))
    }
}

/// A workgroup-shared array of `T` with a fixed element count.
#[derive(Clone, Copy)]
pub struct Shared<T> {
    index: usize,
    _type: PhantomData<T>,
}

impl<T: Element> Shared<T> {
    /// The element at `index`. O(d) for nesting depth d.
    pub fn load(&self, index: U32) -> T::Handle {
        T::Handle::wrap(with(|state| {
            state.define(
                T::Handle::SCALAR,
                Expr::Load(Place::Shared {
                    shared: self.index,
                    index: index.value(),
                }),
            )
        }))
    }

    /// Writes the element at `index`. O(d) for nesting depth d.
    pub fn store(&self, index: U32, value: T::Handle) {
        let place = Place::Shared {
            shared: self.index,
            index: index.value(),
        };
        with(|state| state.store(place, value.value()));
    }
}

impl Shared<i32> {
    /// Adds `value` to the element at `index` atomically, at workgroup scope
    /// with relaxed memory semantics, and returns the element's old value.
    /// O(d) for nesting depth d.
    pub fn atomic_add(&self, index: U32, value: I32) -> I32 {
        self.atomic(Atomic::Add, index, value)
    }

    /// Puts `value` into the element at `index` atomically at workgroup scope
    /// with relaxed memory semantics, and returns the element's old value.
    /// O(d) for nesting depth d.
    pub fn atomic_exchange(&self, index: U32, value: I32) -> I32 {
        self.atomic(Atomic::Exchange, index, value)
    }

    fn atomic(&self, operation: Atomic, index: U32, value: I32) -> I32 {
        I32::wrap(with(|state| {
            state.define(
                Scalar::I32,
                Expr::Atomic {
                    operation,
                    target: AtomicTarget::Shared(self.index),
                    index: index.value(),
                    value: value.value(),
                },
            )
        }))
    }
}

impl Builder {
    /// The invocation's index in the dispatch along x,
    /// `GlobalInvocationId.x`. O(d) for nesting depth d.
    pub fn invocation_x(&mut self) -> U32 {
        U32::wrap(with(|state| state.define(Scalar::U32, Expr::InvocationX)))
    }

    /// The invocation's index within its workgroup along x,
    /// `LocalInvocationId.x`. O(d) for nesting depth d.
    pub fn local_x(&mut self) -> U32 {
        U32::wrap(with(|state| state.define(Scalar::U32, Expr::LocalX)))
    }

    /// The workgroup's index in the dispatch along x, `WorkgroupId.x`.
    /// O(d) for nesting depth d.
    pub fn workgroup_x(&mut self) -> U32 {
        U32::wrap(with(|state| state.define(Scalar::U32, Expr::WorkgroupX)))
    }

    /// Declares a workgroup-shared array of `len` elements of `T` (uninitialised
    /// at entry). O(1).
    pub fn shared<T: Element>(&mut self, len: u32) -> Shared<T> {
        let index = with(|state| {
            if len == 0 {
                state.fail(ErrorKind::EmptyShared);
            }
            state.shared.push(SharedDecl {
                element: T::Handle::SCALAR,
                len,
            });
            state.shared.len() - 1
        });
        Shared {
            index,
            _type: PhantomData,
        }
    }

    /// Synchronises all invocations of the workgroup and makes their prior
    /// workgroup-shared writes visible to all invocations in the workgroup.
    /// Must be reached uniformly by every invocation of the workgroup. O(1).
    pub fn workgroup_barrier(&mut self) {
        with(|state| state.push_stmt(Stmt::WorkgroupBarrier));
    }

    /// The push constants, `N` `u32` words at byte offsets 0, 4, 8, …,
    /// each loaded where this is called. O(N × d) for nesting depth d.
    pub fn push_constants<const N: usize>(&mut self) -> [U32; N] {
        with(|state| match state.push {
            Some(known) if known != N => state.fail(ErrorKind::Duplicate("push constants")),
            _ => state.push = Some(N),
        });
        std::array::from_fn(|word| {
            U32::wrap(with(|state| {
                state.define(Scalar::U32, Expr::Load(Place::Push(word)))
            }))
        })
    }

    /// The storage buffer at `set` and `binding`, an array of `T`. O(b)
    /// for b buffers.
    pub fn storage<T: Element>(&mut self, set: u32, binding: u32, access: Access) -> Buffer<T> {
        let index = with(|state| {
            let taken = state
                .buffers
                .iter()
                .any(|buffer| (buffer.set, buffer.binding) == (set, binding));
            if taken {
                state.fail(ErrorKind::Duplicate("a binding"));
            }
            state.buffers.push(BufferDecl {
                set,
                binding,
                element: T::Handle::SCALAR,
                access,
            });
            state.buffers.len() - 1
        });
        Buffer {
            index,
            _type: PhantomData,
        }
    }

    /// Runs `then` when `condition` holds and `otherwise` when it does not.
    /// Values computed in either branch stay in it; a [`Var`] carries one
    /// out. O(d) for nesting depth d, besides the branches.
    pub fn if_(
        &mut self,
        condition: Bool,
        then: impl FnOnce(&mut Builder),
        otherwise: impl FnOnce(&mut Builder),
    ) {
        with(|state| state.begin_if(condition.value()));
        then(self);
        with(State::begin_else);
        otherwise(self);
        with(State::end_if);
    }

    /// Runs `then` when `condition` holds. O(d) for nesting depth d,
    /// besides `then`.
    pub fn if_then(&mut self, condition: Bool, then: impl FnOnce(&mut Builder)) {
        self.if_(condition, then, |_| {});
    }

    /// Runs `body` until a [`Builder::break_if`] in it leaves. O(n) for n
    /// statements of the body, besides `body`.
    pub fn loop_(&mut self, body: impl FnOnce(&mut Builder)) {
        with(|state| state.open_block(OpenKind::Loop));
        body(self);
        with(State::end_loop);
    }

    /// Leaves the innermost loop when `condition` holds. O(d) for nesting
    /// depth d.
    pub fn break_if(&mut self, condition: Bool) {
        with(|state| {
            if !state.in_loop() {
                state.fail(ErrorKind::OutsideLoop);
            }
            state.check_use(condition.value());
            state.push_stmt(Stmt::BreakIf(condition.value()));
        });
    }

    /// A function variable starting at `init`. O(d) for nesting depth d.
    pub fn var<T: Handle>(&mut self, init: T) -> Var<T> {
        let index = with(|state| {
            state.vars.push(T::SCALAR);
            let index = state.vars.len() - 1;
            state.store(Place::Var(index), init.value());
            index
        });
        Var {
            index,
            _type: PhantomData,
        }
    }
}

//! Typed value handles. Each is an index into the kernel being built;
//! operators and methods on them append operations to it, so kernel code
//! reads as ordinary Rust integer arithmetic. Literals convert with
//! `From`, so `x.min(1)` and `2 * x` work. Each operation records one
//! value, O(d) for nesting depth d, as its operands' scopes are checked.
//!
//! The operators keep Rust's meaning: `+`, `-`, and `*` wrap, and `>>`
//! shifts an `I32` arithmetically. An `I32`'s `/` and `%` are `OpSDiv`,
//! whose rounding SPIR-V does not state, and `OpSRem`, which Vulkan makes
//! poison for a negative operand without the `maintenance8` feature, so a
//! kernel divides only non-negative values, where truncating and flooring
//! division agree.

use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Not, Rem, Shl, Shr, Sub};

use super::ir::{self, Binary, Compare, Expr, Function, Scalar, Value, ValueType};

/// A typed kernel value.
pub trait Handle: Copy {
    const SCALAR: Scalar;
    fn wrap(value: Value) -> Self;
    fn value(self) -> Value;
}

/// A new value of type `T` computed by `expr`.
fn define<T: Handle>(expr: Expr) -> T {
    T::wrap(ir::with(|state| state.define(T::SCALAR, expr)))
}

fn constant<T: Handle>(bits: u32) -> T {
    T::wrap(ir::with(|state| state.constant(T::SCALAR, bits)))
}

macro_rules! handle {
    ($($(#[$meta:meta])* $name:ident: $scalar:ident;)*) => {$(
        $(#[$meta])*
        #[derive(Clone, Copy, Debug)]
        pub struct $name(Value);

        impl Handle for $name {
            const SCALAR: Scalar = Scalar::$scalar;
            fn wrap(value: Value) -> $name {
                $name(value)
            }
            fn value(self) -> Value {
                self.0
            }
        }
    )*};
}

handle! {
    /// `uint`.
    U32: U32;
    /// `int`.
    I32: I32;
    /// `bool`.
    Bool: Bool;
}

impl U32 {
    pub fn lit(value: u32) -> U32 {
        constant(value)
    }
}

impl I32 {
    pub fn lit(value: i32) -> I32 {
        constant(value as u32)
    }
}

impl From<u32> for U32 {
    fn from(value: u32) -> U32 {
        U32::lit(value)
    }
}

impl From<i32> for I32 {
    fn from(value: i32) -> I32 {
        I32::lit(value)
    }
}

/// One binary operator between two values of `$name`, and with its Rust
/// literal on either side.
macro_rules! operator {
    ($name:ident, $literal:ty, $trait:ident, $method:ident, $op:expr) => {
        impl $trait for $name {
            type Output = $name;
            fn $method(self, rhs: $name) -> $name {
                define(Expr::Binary($op, self.0, rhs.0))
            }
        }

        impl $trait<$literal> for $name {
            type Output = $name;
            fn $method(self, rhs: $literal) -> $name {
                self.$method($name::from(rhs))
            }
        }

        impl $trait<$name> for $literal {
            type Output = $name;
            fn $method(self, rhs: $name) -> $name {
                $name::from(self).$method(rhs)
            }
        }
    };
}

/// The arithmetic and bitwise operators of an integer handle.
macro_rules! integer {
    ($name:ident, $literal:ty) => {
        operator!($name, $literal, Add, add, Binary::Add);
        operator!($name, $literal, Sub, sub, Binary::Sub);
        operator!($name, $literal, Mul, mul, Binary::Mul);
        operator!($name, $literal, Div, div, Binary::Div);
        operator!($name, $literal, Rem, rem, Binary::Rem);
        operator!($name, $literal, BitAnd, bitand, Binary::BitAnd);
        operator!($name, $literal, BitOr, bitor, Binary::BitOr);
        operator!($name, $literal, BitXor, bitxor, Binary::BitXor);
        operator!($name, $literal, Shl, shl, Binary::Shl);
        operator!($name, $literal, Shr, shr, Binary::Shr);
    };
}

integer!(U32, u32);
integer!(I32, i32);

impl BitAnd for Bool {
    type Output = Bool;
    fn bitand(self, rhs: Bool) -> Bool {
        define(Expr::Binary(Binary::LogicalAnd, self.0, rhs.0))
    }
}

impl BitOr for Bool {
    type Output = Bool;
    fn bitor(self, rhs: Bool) -> Bool {
        define(Expr::Binary(Binary::LogicalOr, self.0, rhs.0))
    }
}

impl Not for Bool {
    type Output = Bool;
    fn not(self) -> Bool {
        define(Expr::Not(self.0))
    }
}

fn compare<T: Handle>(compare: Compare, a: T, b: T) -> Bool {
    define(Expr::Compare(compare, a.value(), b.value()))
}

impl U32 {
    pub fn lt(self, rhs: impl Into<U32>) -> Bool {
        compare(Compare::Lt, self, rhs.into())
    }

    pub fn eq(self, rhs: impl Into<U32>) -> Bool {
        compare(Compare::Eq, self, rhs.into())
    }

    /// The same bits as an `I32`.
    pub fn to_i32_bits(self) -> I32 {
        define(Expr::Bitcast(self.0))
    }

    /// Full 32 × 32 → 64-bit unsigned product, returning `(low, high)`.
    /// Emits one `OpUMulExtended` and two `OpCompositeExtract`s.
    pub fn mul_wide(self, rhs: impl Into<U32>) -> (U32, U32) {
        let rhs = rhs.into();
        let pair = ir::with(|state| {
            state.define_typed(ValueType::U32Pair, Expr::UMulExtended(self.0, rhs.0))
        });
        (
            define(Expr::Extract(pair, 0)),
            define(Expr::Extract(pair, 1)),
        )
    }

    /// Upper 32 bits of the full 32 × 32 → 64-bit unsigned product.
    pub fn mul_hi(self, rhs: impl Into<U32>) -> U32 {
        let rhs = rhs.into();
        let pair = ir::with(|state| {
            state.define_typed(ValueType::U32Pair, Expr::UMulExtended(self.0, rhs.0))
        });
        define(Expr::Extract(pair, 1))
    }

    /// Bit index of the most significant set bit (`GLSL.std.450` `FindUMsb`).
    /// Returns `0xFFFF_FFFF` when `self == 0`; for `self >= 1`,
    /// `leading_zeros == 31 - self.find_umsb()`.
    pub fn find_umsb(self) -> U32 {
        define(Expr::Call(Function::FindUMsb, vec![self.0]))
    }

    /// Number of leading zero bits (`0..=32`).
    pub fn leading_zeros(self) -> U32 {
        select(self.eq(0u32), U32::lit(32), U32::lit(31) - self.find_umsb())
    }
}

impl I32 {
    pub fn lt(self, rhs: impl Into<I32>) -> Bool {
        compare(Compare::Lt, self, rhs.into())
    }

    pub fn gt(self, rhs: impl Into<I32>) -> Bool {
        compare(Compare::Gt, self, rhs.into())
    }

    pub fn ge(self, rhs: impl Into<I32>) -> Bool {
        compare(Compare::Ge, self, rhs.into())
    }

    pub fn eq(self, rhs: impl Into<I32>) -> Bool {
        compare(Compare::Eq, self, rhs.into())
    }

    pub fn abs(self) -> I32 {
        define(Expr::Call(Function::Abs, vec![self.0]))
    }

    pub fn min(self, other: impl Into<I32>) -> I32 {
        define(Expr::Call(Function::Min, vec![self.0, other.into().0]))
    }

    pub fn max(self, other: impl Into<I32>) -> I32 {
        define(Expr::Call(Function::Max, vec![self.0, other.into().0]))
    }

    /// How many of its bits are set.
    pub fn count_ones(self) -> I32 {
        define(Expr::BitCount(self.0))
    }

    /// The same bits as a `U32`.
    pub fn to_u32_bits(self) -> U32 {
        define(Expr::Bitcast(self.0))
    }
}

/// `if_true` where `condition` holds, else `if_false`; both are computed.
pub fn select<T: Handle>(condition: Bool, if_true: T, if_false: T) -> T {
    define(Expr::Select(condition.0, if_true.value(), if_false.value()))
}

//! The compute-kernel builder that writes the GPU executor's kernels
//! (`docs/design.md`, Rasterisation). With no shader compiler among the
//! build tools, a kernel is Rust code over typed value handles: operators
//! on handles record operations, Rust functions compose kernel functions,
//! and control flow that depends on kernel values uses the [`Builder`]'s
//! structured forms. A finished [`Shader`] emits a SPIR-V 1.5 module for
//! Vulkan.
//!
//! ```ignore
//! let kernel = shader::build("double", 64, |b| {
//!     let [count] = b.push_constants();
//!     let values = b.storage::<i32>(0, 0, Access::ReadWrite);
//!     let id = b.invocation_x();
//!     b.if_then(id.lt(count), |_| values.store(id, values.load(id) * 2));
//! })?;
//! let words = kernel.spirv();
//! ```
//!
//! Values are 32-bit integers and booleans, the only types the coverage
//! kernels compute with, so no device needs `shaderInt64` or float
//! controls.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        unused_imports,
        reason = "the coverage kernels are its first user"
    )
)]

#[cfg(test)]
mod tests;

mod ir;
mod spirv;
mod value;

pub use ir::{Access, Error, ErrorKind, Shader, build};
pub use value::{I32, U32, select};

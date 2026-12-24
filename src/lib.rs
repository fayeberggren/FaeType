//! FæType: font parsing, text shaping, and the path renderer that fills
//! glyphs and paths with integer area coverage (see `docs/design.md`,
//! whose Status table lists each part and its module).

// Messages go through `log`, which never panics.
#![cfg_attr(not(test), deny(clippy::print_stderr, clippy::print_stdout))]

pub mod atlas;
pub mod bitmap;
mod chain;
pub mod color;
pub mod compress;
pub mod container;
pub mod convert;
#[cfg(target_os = "linux")]
pub mod discovery;
pub mod face;
pub mod fit;
pub mod flatten;
mod geometry;
pub mod image;
pub mod layout;
mod log;
mod lookup;
#[cfg(target_os = "linux")]
mod map;
pub mod outline;
pub mod overlap;
pub mod paint;
pub mod raster;
mod shader;
pub mod shape;
#[cfg(target_os = "linux")]
pub mod shared;
pub mod simd;
pub mod strips;
pub mod stroke;
pub mod svg;
pub mod tables;
#[cfg(test)]
#[path = "../tests/common/area.rs"]
mod test_area;
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod test_common;
#[cfg(test)]
mod test_data;
#[cfg(test)]
mod test_fonts;
#[cfg(test)]
mod test_memory;
pub mod unicode;
pub mod xml;

/// Compiles the example of `README.md` as a doc test.
#[cfg(all(doctest, target_os = "linux"))]
#[doc = include_str!("../README.md")]
struct Readme;

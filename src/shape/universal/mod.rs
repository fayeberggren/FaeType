//! The Universal Shaping Engine (`docs/design.md`, Shaping), as
//! Microsoft's "Creating and supporting OpenType fonts for the Universal
//! Shaping Engine" describes it: each character's class ([`category`])
//! and cluster validation ([`machine`]).

pub mod category;
pub mod machine;

//! The Indic shaper (`docs/design.md`, Shaping), for Devanagari, Bengali,
//! Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, and Malayalam: each
//! character's category and position ([`category`]) and the run's
//! syllables ([`machine`]).

pub mod category;
pub mod machine;

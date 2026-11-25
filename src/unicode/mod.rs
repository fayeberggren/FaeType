//! Unicode: character properties, normalization, case, segmentation,
//! dictionary line breaking, and bidi, from tables `tools/ucd-gen/`
//! generates from the pinned Unicode Character Database and ICU's
//! dictionary sources and commits in `tables/` (see `docs/design.md`,
//! Unicode).

pub mod bidi;
pub mod case;
pub mod complex;
pub mod normalize;
pub mod props;
pub mod segment;

//! FæType: font parsing, text shaping, and the path renderer that fills
//! glyphs and paths with integer area coverage (see `docs/design.md`,
//! whose Status table lists the parts not built yet).

pub mod atlas;
pub mod bitmap;
pub mod compress;
pub mod container;
pub mod face;
pub mod flatten;
pub mod image;
pub mod layout;
pub mod outline;
pub mod overlap;
pub mod raster;
pub mod shape;
pub mod strips;
pub mod tables;
#[cfg(test)]
mod test_fonts;
pub mod unicode;
pub mod xml;

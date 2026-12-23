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

/// Whether the primary language subtag of `tag`, a BCP 47 tag or empty, is
/// one of `languages`. O(tag length + languages).
pub(crate) fn has_language(tag: &str, languages: &[&str]) -> bool {
    let primary = tag.split(['-', '_']).next().unwrap_or("");
    let same = |language: &&str| language.eq_ignore_ascii_case(primary);
    languages.iter().any(same)
}

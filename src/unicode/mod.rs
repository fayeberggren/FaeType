//! Unicode: character properties, normalization, case, segmentation, the
//! words of scripts that write none apart, and bidi, from tables
//! `tools/ucd-gen/` generates from the pinned Unicode Character Database and
//! from marked texts and commits in `tables/` (see `docs/design.md`,
//! Unicode).

pub mod bidi;
pub mod case;
pub mod complex;
pub mod normalize;
pub mod props;
mod scan;
pub mod segment;

/// Whether the primary language subtag of `tag`, a BCP 47 tag or empty, is
/// one of `languages`. O(bytes of the languages).
pub(crate) fn has_language(tag: &str, languages: &[&str]) -> bool {
    !tag.is_empty()
        && languages.iter().any(|language| {
            let parts = tag.as_bytes().split_at_checked(language.len());
            parts.is_some_and(|(primary, rest)| {
                primary.eq_ignore_ascii_case(language.as_bytes())
                    && matches!(rest.first(), None | Some(b'-' | b'_'))
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_is_a_whole_first_subtag() {
        for tag in ["tr", "TR", "tr-Latn-TR", "tr_TR", "az-", "Az"] {
            assert!(has_language(tag, &["tr", "az"]), "{tag}");
        }
        for tag in ["", "t", "trx", "-tr", "en-tr", "t\u{E9}", "\u{1F600}"] {
            assert!(!has_language(tag, &["tr", "az"]), "{tag}");
        }
    }
}

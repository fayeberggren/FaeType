//! Itemization (`docs/design.md`, Paragraph layout, step 1) by
//! script and face: common and inherited characters take the script
//! around them, and each grapheme cluster takes the first face of a
//! chain that covers all its code points, in its NFC or its NFD form.
//! Default-ignorables count as covered by every face, and spaces by every
//! face with U+0020, except U+1680 OGHAM SPACE MARK; a cluster no face
//! covers takes the first face that covers its base, else the first face,
//! which draws `.notdef`. [`itemize_runs`] itemises ranges of a text,
//! each with its own chain, as paragraph layout cuts it by style and bidi
//! level; presentation is not considered yet.

use std::ops::Range;

use crate::face::FaceInstance;
use crate::unicode::normalize::{self, Form};
use crate::unicode::props::{self, GeneralCategory, Script};
use crate::unicode::segment::graphemes;

/// A run of one script in one face of the chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub range: Range<usize>,
    pub script: Script,
    /// The face's index in the chain.
    pub face: usize,
}

/// Whether `face` draws `c`: maps it, or `c` is default-ignorable, or a
/// space the face's U+0020 draws. O(log s).
fn covers(face: &FaceInstance, c: char) -> bool {
    let properties = props::get(c);
    if properties.default_ignorable {
        return true;
    }
    if properties.general_category == GeneralCategory::Zs && c != '\u{1680}' {
        return face.glyph(' ').is_some();
    }
    face.glyph(c).is_some()
}

/// The face of a grapheme cluster: the first of `faces` that covers it
/// whole in either form, else the first that covers its base, else 0.
/// O(faces × cluster).
fn face_of(cluster: &str, faces: &[&FaceInstance]) -> usize {
    let forms = [
        normalize::normalize(cluster, Form::Nfc),
        normalize::normalize(cluster, Form::Nfd),
    ];
    if let Some(i) = faces.iter().position(|face| {
        forms
            .iter()
            .any(|form| form.chars().all(|c| covers(face, c)))
    }) {
        return i;
    }
    let base = cluster.chars().next().unwrap_or(' ');
    faces
        .iter()
        .position(|face| covers(face, base))
        .unwrap_or(0)
}

/// The script of each character: its own, or for common and inherited
/// characters the resolved script before them, else the first after
/// them; `Common` when the text has no other. O(n).
fn scripts(text: &str) -> Vec<Script> {
    let own: Vec<Script> = text.chars().map(|c| props::get(c).script).collect();
    let real = |s: Script| !matches!(s, Script::Common | Script::Inherited | Script::Unknown);
    let first = own
        .iter()
        .copied()
        .find(|&s| real(s))
        .unwrap_or(Script::Common);
    let mut current = first;
    own.into_iter()
        .map(|s| {
            if real(s) {
                current = s;
            }
            current
        })
        .collect()
}

/// `text` cut into items of one script and face of `faces`, a fallback
/// chain in order. O(n × faces + n log n).
pub fn itemize(text: &str, faces: &[&FaceInstance]) -> Vec<Item> {
    itemize_runs(text, &[(0..text.len(), faces)])
        .into_iter()
        .map(|(_, item)| item)
        .collect()
}

/// The items of each of `runs`, ranges of `text` in order with their
/// fallback chains, each with the index of the run it lies in. Scripts
/// resolve over the whole text, across the runs; grapheme clusters do
/// not cross a run's ends. O(n × faces + n log n) for n bytes and the
/// longest chain, the log from finding each cluster's script.
pub fn itemize_runs(text: &str, runs: &[(Range<usize>, &[&FaceInstance])]) -> Vec<(usize, Item)> {
    let scripts = scripts(text);
    let starts: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
    let script_at = |byte: usize| scripts[starts.partition_point(|&s| s < byte)];
    let mut items: Vec<(usize, Item)> = Vec::new();
    for (run, (range, faces)) in runs.iter().enumerate() {
        let first = items.len();
        let mut boundaries: Vec<usize> = graphemes(&text[range.clone()])
            .map(|at| range.start + at)
            .chain(std::iter::once(range.end))
            .collect();
        boundaries.dedup();
        for window in boundaries.windows(2) {
            let (start, end) = (window[0], window[1]);
            let face = face_of(&text[start..end], faces);
            // A cluster may hold more than one script only through marks,
            // which take their base's.
            let script = script_at(start);
            match items[first..].last_mut() {
                Some((_, last)) if last.face == face && last.script == script => {
                    last.range.end = end
                }
                _ => items.push((
                    run,
                    Item {
                        range: start..end,
                        script,
                        face,
                    },
                )),
            }
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fonts as text;

    #[test]
    fn clusters_take_the_first_face_that_covers_them() {
        let [mono, _, neue, _] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let neue = FaceInstance::new(neue, &[]);
        let chain = [&mono, &neue];
        // Comic Mono has ASCII but not é, which Comic Neue has; e + U+0301
        // composes to é, so it takes Comic Neue whole.
        let items = itemize("caf\u{e9} cafe\u{301}!", &chain);
        let faces: Vec<(Range<usize>, usize)> =
            items.iter().map(|i| (i.range.clone(), i.face)).collect();
        assert_eq!(
            faces,
            [(0..3, 0), (3..5, 1), (5..9, 0), (9..12, 1), (12..13, 0)]
        );
        // Default-ignorables and spaces never split a run.
        let items = itemize("a\u{200D}b\u{2003}c", &chain);
        assert_eq!(items.len(), 1);
        // Nothing covers U+4E00, so it takes the first face.
        assert_eq!(itemize("\u{4E00}", &chain)[0].face, 0);
    }

    #[test]
    fn runs_itemize_with_their_own_chains() {
        let [mono, _, neue, _] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let neue = FaceInstance::new(neue, &[]);
        let first: &[&FaceInstance] = &[&mono, &neue];
        let second: &[&FaceInstance] = &[&neue, &mono];
        let found = |text: &str, cut: usize| -> Vec<(usize, Range<usize>, Script, usize)> {
            itemize_runs(text, &[(0..cut, first), (cut..text.len(), second)])
                .into_iter()
                .map(|(run, i)| (run, i.range, i.script, i.face))
                .collect()
        };
        // Comic Mono lacks é: the first run falls back to Comic Neue for
        // it, the second takes Comic Neue first.
        assert_eq!(
            found("1 \u{e9}\u{e9}", 4),
            [
                (0, 0..2, Script::Latin, 0),
                (0, 2..4, Script::Latin, 1),
                (1, 4..6, Script::Latin, 0),
            ]
        );
        // The digit and space take the Greek after them across the runs'
        // boundary.
        let greek = found("1 \u{3b1}", 2);
        assert_eq!((greek[0].1.clone(), greek[0].2), (0..2, Script::Greek));
        assert!(greek.iter().all(|item| item.2 == Script::Greek));
    }

    #[test]
    fn common_characters_take_the_surrounding_script() {
        let [mono, ..] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        // The digit takes the first script after it; the space after the
        // Greek takes the Greek.
        let items = itemize("1 \u{3b1}\u{3b2} ab", &[&mono]);
        let scripts: Vec<(Range<usize>, Script)> =
            items.iter().map(|i| (i.range.clone(), i.script)).collect();
        assert_eq!(scripts, [(0..7, Script::Greek), (7..9, Script::Latin)]);
    }
}

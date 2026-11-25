//! Itemization (`docs/design.md`, Paragraph layout, step 1) by
//! script and face: common and inherited characters take the script
//! around them, and each grapheme cluster takes the first face of a
//! chain that covers all its code points, in its NFC or its NFD form.
//! Default-ignorables count as covered by every face, and spaces by every
//! face with U+0020, except U+1680 OGHAM SPACE MARK; a cluster no face
//! covers takes the first face that covers its base, else the first face,
//! which draws `.notdef`. Bidi levels, presentation, and style come with
//! the rest of paragraph layout.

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
/// chain in order. O(n × faces).
pub fn itemize(text: &str, faces: &[&FaceInstance]) -> Vec<Item> {
    let scripts = scripts(text);
    let starts: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
    let script_at = |byte: usize| scripts[starts.partition_point(|&s| s < byte)];
    let mut items: Vec<Item> = Vec::new();
    let mut boundaries: Vec<usize> = graphemes(text).chain(std::iter::once(text.len())).collect();
    boundaries.dedup();
    for window in boundaries.windows(2) {
        let (start, end) = (window[0], window[1]);
        let face = face_of(&text[start..end], faces);
        // A cluster may hold more than one script only through marks,
        // which take their base's.
        let script = script_at(start);
        match items.last_mut() {
            Some(last) if last.face == face && last.script == script => last.range.end = end,
            _ => items.push(Item {
                range: start..end,
                script,
                face,
            }),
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

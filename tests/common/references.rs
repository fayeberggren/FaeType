//! The reference characters that fit the glyphs of a face without a text, for
//! the suites that fit every glyph.

use faetype::face::Face;
use faetype::fit::Reference;
use faetype::unicode::props::{self, Script};

/// What fits each glyph of `face`: the reference of the first letter that maps
/// to it, in text of the letter's script, else that of a character which every
/// script uses, and for a glyph that no such character maps to, as for a
/// joined form, that of most of the face's letters. O(g) for g glyphs, and as
/// for [`Face::characters`].
pub fn of_glyphs(face: &Face) -> Vec<Reference> {
    let mut found = vec![None; usize::from(face.glyph_count)];
    // How many letters each reference fits.
    let mut letters: Vec<(Reference, usize)> = vec![(Reference::LATIN, 0)];
    face.characters(|c, glyph| {
        let (script, slot) = (props::get(c).script, &mut found[usize::from(glyph)]);
        let reference = Reference::of(script, c);
        match script {
            Script::Common => *slot = slot.or(Some((false, reference))),
            Script::Inherited | Script::Unknown => {}
            _ if slot.is_some_and(|(letter, _)| letter) => {}
            _ => {
                *slot = Some((true, reference));
                match letters.iter_mut().find(|(of, _)| *of == reference) {
                    Some((_, count)) => *count += 1,
                    None => letters.push((reference, 1)),
                }
            }
        }
    });
    let (main, _) = letters.iter().max_by_key(|(_, count)| count).unwrap();
    let or_main = |found: Option<(bool, Reference)>| found.map_or(*main, |(_, of)| of);
    found.into_iter().map(or_main).collect()
}

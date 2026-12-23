//! What only vertical runs take (`vertical.md`): the presentation forms of a font
//! without the feature `vert`, and the way of the glyphs onto the line and off it.

use super::position::advance;
use super::{Direction, Job, Record, Run, ShapeCache, ShapedRun};
use crate::face::FaceInstance;
use crate::unicode::props::Script;

/// Characters with their vertical presentation forms, sorted. They are
/// Unicode's, but that a form whose character is in ASCII stands for the
/// fullwidth one, which alone stands upright (UAX #50).
#[rustfmt::skip]
static FORMS: [(char, char); 33] = [
    ('\u{2013}', '\u{FE32}'), ('\u{2014}', '\u{FE31}'), ('\u{2025}', '\u{FE30}'),
    ('\u{2026}', '\u{FE19}'), ('\u{3001}', '\u{FE11}'), ('\u{3002}', '\u{FE12}'),
    ('\u{3008}', '\u{FE3F}'), ('\u{3009}', '\u{FE40}'), ('\u{300A}', '\u{FE3D}'),
    ('\u{300B}', '\u{FE3E}'), ('\u{300C}', '\u{FE41}'), ('\u{300D}', '\u{FE42}'),
    ('\u{300E}', '\u{FE43}'), ('\u{300F}', '\u{FE44}'), ('\u{3010}', '\u{FE3B}'),
    ('\u{3011}', '\u{FE3C}'), ('\u{3014}', '\u{FE39}'), ('\u{3015}', '\u{FE3A}'),
    ('\u{3016}', '\u{FE17}'), ('\u{3017}', '\u{FE18}'), ('\u{FE4F}', '\u{FE34}'),
    ('\u{FF01}', '\u{FE15}'), ('\u{FF08}', '\u{FE35}'), ('\u{FF09}', '\u{FE36}'),
    ('\u{FF0C}', '\u{FE10}'), ('\u{FF1A}', '\u{FE13}'), ('\u{FF1B}', '\u{FE14}'),
    ('\u{FF1F}', '\u{FE16}'), ('\u{FF3B}', '\u{FE47}'), ('\u{FF3D}', '\u{FE48}'),
    ('\u{FF3F}', '\u{FE33}'), ('\u{FF5B}', '\u{FE37}'), ('\u{FF5D}', '\u{FE38}'),
];

/// Puts the vertical form in place of each character that has one in the font,
/// if the run is vertical and has no `vert`. O(characters), times the logs of
/// the forms and of the font's ranges.
pub(super) fn stand(job: &Job, characters: &mut [Record]) {
    if !job.recipe.shaped.is_vertical() || job.recipe.setting(b"vert").is_some() {
        return;
    }
    let face = job.instance.face();
    for record in characters {
        if let Ok(at) = FORMS.binary_search_by_key(&record.character, |its| its.0)
            && face.cmap_glyph(FORMS[at].1).is_some()
        {
            record.character = FORMS[at].1;
        }
    }
}

/// Moves each glyph from its origin onto the line, as
/// [`FaceInstance::vertical_origin`], but once the work is spent without another
/// outline. O(glyphs), times what an origin takes.
#[cold]
pub(super) fn onto_line(job: &mut Job) {
    let widths = job.instance.advances();
    for glyph in &mut job.placed {
        let width = advance(&widths, glyph.glyph, job.work, job.scratch);
        let load = !job.work.spent();
        glyph.x_offset = job.instance.top(glyph.glyph, load, job.scratch) as i32;
        glyph.y_offset = -(width / 2);
        job.work.load(job.scratch.work());
    }
}

/// Turns the page back, from along and across the line to x and y. O(glyphs).
#[cold]
pub(super) fn turn_page(job: &mut Job) {
    for glyph in &mut job.placed {
        glyph.y_advance = glyph.x_advance.wrapping_neg();
        glyph.x_advance = 0;
        let down = glyph.x_offset.wrapping_neg();
        (glyph.x_offset, glyph.y_offset) = (glyph.y_offset, down);
    }
}

impl ShapeCache {
    /// Whether the font has a form of `character` for vertical lines: from top to
    /// bottom it gives it another glyph than from left to right. Without one, the
    /// character lies on its side there if UAX #50 has it as `Tr`. O(shaping it)
    /// twice, or O(1) while the cache holds both runs.
    pub fn has_vertical_form(
        &mut self,
        font: &FaceInstance,
        character: char,
        script: Script,
        language: &str,
    ) -> bool {
        let text = character.to_string();
        let [down, right] = [Direction::TopToBottom, Direction::LeftToRight].map(|direction| {
            let run = Run {
                text: &text,
                range: 0..text.len(),
                script,
                language,
                direction,
                size: 0,
            };
            self.shape(font, &run, &[])
        });
        let glyphs = |shaped: &ShapedRun| -> Vec<u16> {
            shaped.glyphs.iter().map(|glyph| glyph.glyph).collect()
        };
        glyphs(&down) != glyphs(&right)
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::HashMap;
    use std::fs;
    use std::sync::Arc;

    use super::*;
    use crate::face::Face;
    use crate::test_data::not_run;

    #[test]
    fn a_form_comes_from_vert_or_from_unicode() {
        let folder = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/shaping/vertical/fonts/"
        );
        // In the second one `vert` is for `a` alone.
        for (font, having) in [("forms", "\u{3002}\u{FF08}"), ("forms-vert", "a")] {
            let data = fs::read(format!("{folder}{font}.ttf")).expect("the font of a case");
            let face = Face::parse(Cow::Owned(data), 0).expect("a sound font");
            let (font, mut cache) = (FaceInstance::new(Arc::new(face), &[]), ShapeCache::new());
            let mut has = |&c: &char| cache.has_vertical_form(&font, c, Script::Han, "ja");
            let found: String = "a(\u{3002}\u{FF08}\u{4E00}"
                .chars()
                .filter(|c| has(c))
                .collect();
            assert_eq!(found, having);
        }
    }

    #[test]
    fn the_forms_are_those_that_unicode_names() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/target/data/ucd/UnicodeData.txt"
        );
        let Ok(data) = fs::read_to_string(path) else {
            return not_run("vertical forms", "ucd/UnicodeData.txt");
        };
        let fields = data.lines().map(|line| line.split(';').collect::<Vec<_>>());
        let named = fields.filter_map(|fields| {
            let code = u32::from_str_radix(fields[0], 16).ok()?;
            Some((fields[1].to_string(), char::from_u32(code)?))
        });
        let named: HashMap<String, char> = named.collect();
        let mut forms: Vec<_> = named
            .iter()
            .filter_map(|(name, &form)| {
                // One of them has its last word misspelt for good.
                let of = name.strip_prefix("PRESENTATION FORM FOR VERTICAL ")?;
                let of = of.replace("BRAKCET", "BRACKET");
                let wide = named.get(&format!("FULLWIDTH {of}"));
                Some((*wide.unwrap_or_else(|| &named[&of]), form))
            })
            .collect();
        forms.sort();
        assert_eq!(forms, FORMS);
    }
}

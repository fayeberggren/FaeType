//! Syllables of the syllabic shapers (`docs/design.md`, Shaping): each
//! glyph's `syllable` holds its syllable's serial number (1–15,
//! wrapping, so neighbours differ) above the syllable's kind, so lookups
//! that apply within a syllable see where it ends; syllables longer than
//! [`MAX_LENGTH`] glyphs are cut; and a broken syllable, whose marks have
//! no base, takes a dotted circle as its base.

use super::apply::Tables;
use super::buffer::{Buffer, GlyphInfo, gprops};
use super::unicode;

/// The longest syllable reordering takes as one: longer ones are cut
/// into pieces of this length, and their glyphs merged into one cluster
/// (`docs/design.md`, Shaping, limits).
pub const MAX_LENGTH: usize = 64;

/// The kind of the syllable `info` belongs to, the shaper's own value.
pub fn kind(info: &GlyphInfo) -> u8 {
    info.syllable & 0x0F
}

/// The ends of the syllables of `buffer`, each a run of glyphs with one
/// syllable value, and of one that lookups or a dotted circle made
/// longer than [`MAX_LENGTH`] glyphs, of its pieces of that length. O(n).
pub fn ends(buffer: &Buffer) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut start = 0;
    while start < buffer.len() {
        let limit = (start + MAX_LENGTH).min(buffer.len());
        let syllable = buffer.info[start].syllable;
        start = (start + 1..limit)
            .find(|&i| buffer.info[i].syllable != syllable)
            .unwrap_or(limit);
        ends.push(start);
    }
    ends
}

/// Cuts each syllable that lookups or a dotted circle made longer than
/// [`MAX_LENGTH`] glyphs as `number` does, so later lookups take its
/// pieces for syllables too, and returns the ends of all. O(n).
pub fn cut(buffer: &mut Buffer) -> Vec<usize> {
    let ends = ends(buffer);
    let info = &buffer.info;
    let is_whole = |end: usize| {
        info.get(end)
            .is_none_or(|next| next.syllable != info[end - 1].syllable)
    };
    if !ends.iter().all(|&end| is_whole(end)) {
        let whole: Vec<(usize, u8)> = ends
            .iter()
            .filter(|&&end| is_whole(end))
            .map(|&end| (end, kind(&info[end - 1])))
            .collect();
        number(buffer, 0, &whole);
    }
    ends
}

/// Numbers the syllables from glyph `first` on, given as each one's end
/// and kind, cutting those longer than [`MAX_LENGTH`] glyphs into pieces
/// of that length, each a syllable of the same kind, after merging the
/// long one's glyphs into one cluster so the cut is no break. O(n).
fn number(buffer: &mut Buffer, first: usize, syllables: &[(usize, u8)]) {
    let mut serial = 0u8;
    let mut start = first;
    for &(end, kind) in syllables {
        if end - start > MAX_LENGTH {
            buffer.merge_clusters(start, end);
        }
        let mut piece = start;
        while piece < end {
            let piece_end = (piece + MAX_LENGTH).min(end);
            serial = serial % 15 + 1;
            for info in &mut buffer.info[piece..piece_end] {
                info.syllable = serial << 4 | (kind & 0x0F);
            }
            piece = piece_end;
        }
        start = end;
    }
}

/// Numbers the run's syllables, given as each one's end and kind in
/// order, as `number` does, and marks each unsafe to break inside. The
/// glyphs before `first` are of none, which a lookup within syllables
/// takes for part of any. O(n).
pub fn setup(buffer: &mut Buffer, first: usize, syllables: &[(usize, u8)]) {
    number(buffer, first, syllables);
    let mut start = 0;
    for end in ends(buffer) {
        buffer.unsafe_to_break(start, end);
        start = end;
    }
}

/// Whether `u` is a generic base, which takes marks as a consonant does
/// in Khmer and Myanmar text: a Unicode `Consonant_Placeholder` other
/// than the dotted circle, or one of the further generic bases of
/// Microsoft's Myanmar specification (U+2015, U+2022, U+25FB–U+25FE).
/// O(1).
pub fn is_generic_base(u: u32) -> bool {
    use crate::unicode::props::{self, IndicSyllabicCategory};
    match u {
        0x25CC => false,
        0x2015 | 0x2022 | 0x25FB..=0x25FE => true,
        _ => char::from_u32(u).is_some_and(|c| {
            props::get(c).indic_syllabic_category == IndicSyllabicCategory::ConsonantPlaceholder
        }),
    }
}

/// How a shaper inserts dotted circles.
#[derive(Clone, Copy, Debug)]
pub struct DottedCircle {
    /// The face's glyph for U+25CC.
    pub glyph: u16,
    /// The kind of syllable that takes one.
    pub broken: u8,
    /// The circle's category and position, the shaper's own values.
    pub category: u8,
    pub position: u8,
    /// The category of the leading glyphs, such as a reph, the circle
    /// goes after.
    pub after: Option<u8>,
}

/// Puts a dotted circle at the start of each syllable of `circle`'s
/// broken kind, after its leading glyphs of `circle.after`, as the base
/// its marks lack; its cluster, mask, and syllable are the syllable's
/// first glyph's, and its glyph class `GDEF`'s, or a base's without one.
/// O(n).
pub fn insert_dotted_circles(buffer: &mut Buffer, t: &Tables, circle: &DottedCircle) {
    if !buffer.info.iter().any(|info| kind(info) == circle.broken) {
        return;
    }
    let mut template = GlyphInfo::new(0x25CC, 0);
    unicode::set_props(&mut template, &mut buffer.scratch);
    template.glyph = circle.glyph;
    template.glyph_props = if t.gdef.has_glyph_classes() {
        t.glyph_props(circle.glyph)
    } else {
        gprops::BASE_GLYPH
    };
    template.shaper = circle.category;
    template.shaper_position = circle.position;
    buffer.clear_output();
    let mut last = None;
    while buffer.idx < buffer.len() && buffer.successful {
        let first = *buffer.cur();
        if last != Some(first.syllable) && kind(&first) == circle.broken {
            last = Some(first.syllable);
            while buffer.idx < buffer.len()
                && buffer.successful
                && buffer.cur().syllable == first.syllable
                && Some(buffer.cur().shaper) == circle.after
            {
                buffer.next_glyph();
            }
            buffer.output_info(GlyphInfo {
                cluster: first.cluster,
                mask: first.mask,
                syllable: first.syllable,
                ..template
            });
        } else {
            last = Some(first.syllable);
            buffer.next_glyph();
        }
    }
    buffer.sync();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::accel::GSUB;
    use crate::shape::buffer::Direction;
    use crate::tables::layout::Gdef;

    fn buffer(codepoints: &[u32]) -> Buffer {
        let mut buffer = Buffer::new(codepoints.len(), Direction::LeftToRight);
        buffer.info = codepoints
            .iter()
            .enumerate()
            .map(|(i, &u)| GlyphInfo::new(u, i as u32))
            .collect();
        buffer
    }

    #[test]
    fn long_syllables_are_cut_and_serials_wrap() {
        let mut b = buffer(&[0x61; 150]);
        setup(&mut b, 0, &[(10, 1), (140, 2), (150, 3)]);
        assert_eq!(ends(&b), [10, 74, 138, 140, 150]);
        // The long syllable's glyphs share a cluster; its pieces keep its
        // kind.
        assert!(b.info[10..140].iter().all(|i| i.cluster == 10));
        assert!(b.info[10..140].iter().all(|i| kind(i) == 2));
        let serials: Vec<u8> = ends(&b)
            .iter()
            .map(|&e| b.info[e - 1].syllable >> 4)
            .collect();
        assert_eq!(serials, [1, 2, 3, 4, 5]);
        let mut b = buffer(&[0x61; 16]);
        let one_each: Vec<(usize, u8)> = (1..=16).map(|end| (end, 0)).collect();
        setup(&mut b, 0, &one_each);
        assert_eq!(b.info[14].syllable >> 4, 15);
        assert_eq!(b.info[15].syllable >> 4, 1);
        // A syllable that grew is walked in pieces.
        let mut b = buffer(&[0x61; 130]);
        assert_eq!(ends(&b), [64, 128, 130]);
        b.info[100].syllable = 0x11;
        assert_eq!(ends(&b), [64, 100, 101, 130]);
    }

    #[test]
    fn a_grown_syllable_is_cut_into_syllables_of_one_cluster() {
        // Syllables of 2, 130, and 3 glyphs.
        let mut b = buffer(&[0x61; 135]);
        for (i, info) in b.info.iter_mut().enumerate() {
            info.syllable = [0x11, 0x22, 0x31][usize::from(i >= 2) + usize::from(i >= 132)];
        }
        let pieces = [2, 66, 130, 132, 135];
        assert_eq!(cut(&mut b), pieces);
        let syllables = pieces.map(|end| b.info[end - 1].syllable);
        assert_eq!(syllables, [0x11, 0x22, 0x32, 0x42, 0x51]);
        assert!(b.info[2..132].iter().all(|info| info.cluster == 2));
        assert_eq!((b.info[1].cluster, b.info[132].cluster), (1, 132));
        // Cut, the syllables are as they stay.
        assert_eq!(cut(&mut b), pieces);
        assert_eq!(pieces.map(|end| b.info[end - 1].syllable), syllables);
    }

    #[test]
    fn generic_bases_are_unicode_placeholders_and_microsofts() {
        for u in [0x2D, 0xA0, 0xD7, 0x2010, 0x2015, 0x2022, 0x25FB] {
            assert!(is_generic_base(u), "U+{u:04X}");
        }
        for u in [0x25CC, 0x41, 0x2016, 0x110000] {
            assert!(!is_generic_base(u), "U+{u:04X}");
        }
    }

    #[test]
    fn broken_syllables_take_a_dotted_circle() {
        let t = Tables {
            which: GSUB,
            data: &[],
            lookups: &[],
            gdef: Gdef::default(),
            found: &Default::default(),
            store: None,
            scalars: &[],
            ppem: 0,
            upem: 1000,
        };
        // A syllable of kind 0, then two broken ones of kind 1, the second
        // led by a glyph of category 5 the circle goes after.
        let mut b = buffer(&[0x1780, 0x17B7, 0x17B7, 0x17CC, 0x17BB]);
        setup(&mut b, 0, &[(2, 0), (3, 1), (5, 1)]);
        b.info[3].shaper = 5;
        let circle = DottedCircle {
            glyph: 9,
            broken: 1,
            category: 7,
            position: 8,
            after: Some(5),
        };
        insert_dotted_circles(&mut b, &t, &circle);
        let glyphs: Vec<(u32, u32, u8)> = b
            .info
            .iter()
            .map(|i| (i.codepoint, i.cluster, i.shaper))
            .collect();
        assert_eq!(
            glyphs,
            [
                (0x1780, 0, 0),
                (0x17B7, 1, 0),
                (0x25CC, 2, 7),
                (0x17B7, 2, 0),
                (0x17CC, 3, 5),
                (0x25CC, 3, 7),
                (0x17BB, 4, 0),
            ]
        );
        assert_eq!(b.info[2].syllable, b.info[3].syllable);
        assert_eq!(b.info[5].glyph, 9);
        assert_eq!(b.info[5].shaper_position, 8);
        assert_eq!(b.info[5].glyph_props, gprops::BASE_GLYPH);
        // A run without broken syllables is left alone.
        let mut b = buffer(&[0x1780]);
        setup(&mut b, 0, &[(1, 0)]);
        insert_dotted_circles(&mut b, &t, &circle);
        assert_eq!(b.len(), 1);
        // The 16th syllable has the first one's number, and is broken too.
        let mut b = buffer(&[0x17B7; 16]);
        let syllables = std::array::from_fn::<_, 16, _>(|i| (i + 1, u8::from(i % 15 == 0)));
        setup(&mut b, 0, &syllables);
        insert_dotted_circles(&mut b, &t, &circle);
        let circles = b.info.iter().filter(|info| info.glyph == 9);
        assert!(circles.map(|info| info.cluster).eq([0, 15]));
    }
}

//! The Thai shaper, for Thai and Lao (`docs/design.md`, Shaping), as
//! HarfBuzz's `hb-ot-shaper-thai.cc` shapes fonts with OpenType tables:
//! SARA AM decomposes into NIKHAHIT and SARA AA, and the NIKHAHIT moves
//! back over the above-base marks before it, so it sits under them, as
//! Uniscribe orders them. Marks are otherwise ordered by their modified
//! combining classes ([`unicode`](super::unicode)), which put U+0E3A
//! after U+0E38 and U+0E39. Positioning by Private Use code points for
//! fonts without Thai layout tables is not done.

use crate::unicode::props::GeneralCategory;

use super::buffer::{Buffer, LastCluster, uflag};

/// Whether `u` is Thai or Lao SARA AM.
fn is_sara_am(u: u32) -> bool {
    matches!(u, 0x0E33 | 0x0EB3)
}

/// Whether `u` is a Thai or Lao mark written above the base: MAI HAN-AKAT,
/// the above vowels, MAI KON, MAITAIKHU, the tone marks, THANTHAKHAT,
/// NIKHAHIT, and YAMAKKAN. O(1).
fn is_above_base_mark(u: u32) -> bool {
    matches!(
        u,
        0x0E31
            | 0x0E34..=0x0E37
            | 0x0E47..=0x0E4E
            | 0x0EB1
            | 0x0EB4..=0x0EB7
            | 0x0EBB
            | 0x0EC8..=0x0ECE
    )
}

/// Decomposes each SARA AM into NIKHAHIT and SARA AA, as Uniscribe does
/// though Unicode does not, and moves the NIKHAHIT back over the
/// above-base marks before it: `<0E14, 0E4B, 0E33>` becomes `<0E14,
/// 0E4D, 0E4B, 0E32>`. A NIKHAHIT typed as such does not move. The
/// NIKHAHIT is a mark of combining class 0, and the clusters it crosses,
/// or else the preceding glyph's, merge with the SARA AM's. O(n): a mark
/// is passed over by one SARA AM at most, since the SARA AA after it
/// stops the next, and a cluster's glyphs take it once.
pub fn preprocess(buffer: &mut Buffer) {
    if !buffer.info.iter().any(|info| is_sara_am(info.codepoint)) {
        return;
    }
    buffer.clear_output();
    let mut last = LastCluster::default();
    while buffer.idx < buffer.len() && buffer.successful {
        let info = *buffer.cur();
        if !is_sara_am(info.codepoint) {
            buffer.next_glyph();
            let at = buffer.out_len - 1;
            last.push(buffer.out_info_mut(), at, info.cluster);
            continue;
        }
        let mut nikhahit = info;
        nikhahit.codepoint = info.codepoint + 0x1A;
        nikhahit.category = GeneralCategory::Mn;
        nikhahit.uflags |= uflag::CONTINUATION;
        if !buffer.output_info(nikhahit) || !buffer.replace_chars(1, &[info.codepoint - 1]) {
            break;
        }
        // The output ends with the NIKHAHIT at `at` and the SARA AA.
        let at = buffer.out_len - 2;
        if at == 0 {
            last.push(buffer.out_info_mut(), 0, info.cluster);
            continue;
        }
        let marks = buffer.out_info()[..at]
            .iter()
            .rev()
            .take_while(|info| is_above_base_mark(info.codepoint))
            .count();
        merge(buffer, &mut last, at - marks.max(1), info.cluster);
        buffer.out_info_mut()[at - marks..=at].rotate_right(1);
    }
    last.write(buffer.out_info_mut());
    buffer.sync();
}

/// Merges the output from `start`, the marks before a SARA AM of `cluster`
/// or else the glyph before it, which lie in the last cluster before it as
/// graphemes form them, to the output's end, with the charge of
/// [`Buffer::merge_out_clusters`]. O(1), besides the input glyphs left of
/// the SARA AM's cluster.
fn merge(buffer: &mut Buffer, last: &mut LastCluster, start: usize, cluster: u32) {
    let (idx, end) = (buffer.idx, buffer.out_len);
    let merged = cluster.min(last.cluster);
    // A merge that lowers the last cluster takes all of its glyphs.
    let start = if merged < last.cluster {
        last.start
    } else {
        start
    };
    let left = (buffer.info[idx..].iter())
        .take_while(|info| info.cluster == cluster)
        .count();
    for info in &mut buffer.info[idx..idx + left] {
        Buffer::set_cluster(info, merged, 0);
    }
    buffer.charge(end - start + left);
    last.lower(buffer.out_info(), end, merged, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::{Direction, GlyphInfo};
    use crate::shape::unicode::set_props;
    use crate::unicode::props::{self, IndicPositionalCategory};

    /// The code points and clusters `codepoints` preprocess to, each mark
    /// in its base's cluster as graphemes form them.
    fn run(codepoints: &[u32]) -> Vec<(u32, u32)> {
        let mut buffer = Buffer::new(codepoints.len(), Direction::LeftToRight);
        let mut flags = 0;
        let mut cluster = 0;
        buffer.info = codepoints
            .iter()
            .enumerate()
            .map(|(i, &u)| {
                let mut info = GlyphInfo::new(u, i as u32);
                set_props(&mut info, &mut flags);
                if info.is_mark_category() {
                    info.cluster = cluster;
                }
                cluster = info.cluster;
                info
            })
            .collect();
        preprocess(&mut buffer);
        buffer
            .info
            .iter()
            .map(|i| (i.codepoint, i.cluster))
            .collect()
    }

    #[test]
    fn sara_am_decomposes_with_nikhahit_under_the_marks_before_it() {
        assert_eq!(
            run(&[0x0E14, 0x0E4B, 0x0E33]),
            [(0x0E14, 0), (0x0E4D, 0), (0x0E4B, 0), (0x0E32, 0)]
        );
        assert_eq!(
            run(&[0x0E81, 0x0EBB, 0x0EC8, 0x0EB3, 0x0E81]),
            [
                (0x0E81, 0),
                (0x0ECD, 0),
                (0x0EBB, 0),
                (0x0EC8, 0),
                (0x0EB2, 0),
                (0x0E81, 4)
            ]
        );
        // Without above-base marks, the decomposition joins the base's
        // cluster; a below-base mark stops the move.
        assert_eq!(
            run(&[0x0E01, 0x0E33, 0x0E01]),
            [(0x0E01, 0), (0x0E4D, 0), (0x0E32, 0), (0x0E01, 2)]
        );
        assert_eq!(
            run(&[0x0E01, 0x0E38, 0x0E33]),
            [(0x0E01, 0), (0x0E38, 0), (0x0E4D, 0), (0x0E32, 0)]
        );
        assert_eq!(run(&[0x0E33]), [(0x0E4D, 0), (0x0E32, 0)]);
        assert_eq!(
            run(&[0x0E01, 0x0E4B, 0x0E4D]),
            [(0x0E01, 0), (0x0E4B, 0), (0x0E4D, 0)]
        );
    }

    #[test]
    fn above_base_marks_are_those_unicode_places_above() {
        for u in (0x0E00..0x0F00).filter_map(char::from_u32) {
            let p = props::get(u);
            let above = matches!(p.general_category, GeneralCategory::Mn)
                && p.indic_positional_category == IndicPositionalCategory::Top;
            assert_eq!(is_above_base_mark(u as u32), above, "U+{:04X}", u as u32);
        }
    }
}

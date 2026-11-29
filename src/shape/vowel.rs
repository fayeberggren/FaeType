//! Vowel constraints (`docs/design.md`, Shaping): a dotted circle goes
//! before the last character of each sequence Microsoft's
//! `IndicShapingInvalidCluster.txt` lists, where an independent vowel and
//! vowel signs, or signs together, would look like another letter, so
//! the sequence shows as two and cannot spoof the letter, as the Indic
//! shapers of Uniscribe and HarfBuzz do. When listed sequences share a
//! start, the shortest is the one that applies.

use crate::unicode::props::{self, Script};

use super::buffer::Buffer;
use super::unicode;

/// The sequences of Microsoft's `IndicShapingInvalidCluster.txt`
/// (`microsoft/font-tools`, `USE/`, at 27a31fa6), in its order.
#[rustfmt::skip]
const SEQUENCES: [&[u32]; 103] = [
    &[0x0905, 0x0946],
    &[0x0905, 0x093E],
    &[0x0930, 0x094D, 0x0907],
    &[0x0909, 0x0941],
    &[0x090F, 0x0945],
    &[0x090F, 0x0946],
    &[0x090F, 0x0947],
    &[0x0905, 0x0949],
    &[0x0906, 0x0945],
    &[0x0905, 0x094A],
    &[0x0906, 0x0946],
    &[0x0905, 0x094B],
    &[0x0906, 0x0947],
    &[0x0905, 0x094C],
    &[0x0906, 0x0948],
    &[0x0905, 0x0945],
    &[0x0905, 0x093A],
    &[0x0905, 0x093B],
    &[0x0906, 0x093A],
    &[0x0905, 0x094F],
    &[0x0905, 0x0956],
    &[0x0905, 0x0957],
    &[0x0985, 0x09BE],
    &[0x098B, 0x09C3],
    &[0x098C, 0x09E2],
    &[0x0A05, 0x0A3E],
    &[0x0A72, 0x0A3F],
    &[0x0A72, 0x0A40],
    &[0x0A73, 0x0A41],
    &[0x0A73, 0x0A42],
    &[0x0A72, 0x0A47],
    &[0x0A05, 0x0A48],
    &[0x0A73, 0x0A4B],
    &[0x0A05, 0x0A4C],
    &[0x0A85, 0x0ABE],
    &[0x0A85, 0x0AC5],
    &[0x0A85, 0x0AC7],
    &[0x0A85, 0x0AC8],
    &[0x0A85, 0x0AC9],
    &[0x0A85, 0x0ACB],
    &[0x0A85, 0x0ABE, 0x0AC5],
    &[0x0A85, 0x0ACC],
    &[0x0A85, 0x0ABE, 0x0AC8],
    &[0x0AC5, 0x0ABE],
    &[0x0B05, 0x0B3E],
    &[0x0B0F, 0x0B57],
    &[0x0B13, 0x0B57],
    &[0x0B85, 0x0BC2],
    &[0x0C12, 0x0C55],
    &[0x0C12, 0x0C4C],
    &[0x0C3F, 0x0C55],
    &[0x0C46, 0x0C55],
    &[0x0C4A, 0x0C55],
    &[0x0C89, 0x0CBE],
    &[0x0C92, 0x0CCC],
    &[0x0C8B, 0x0CBE],
    &[0x0D07, 0x0D57],
    &[0x0D09, 0x0D57],
    &[0x0D0E, 0x0D46],
    &[0x0D12, 0x0D3E],
    &[0x0D12, 0x0D57],
    &[0x0D85, 0x0DCF],
    &[0x0D85, 0x0DD0],
    &[0x0D85, 0x0DD1],
    &[0x0D8B, 0x0DDF],
    &[0x0D8D, 0x0DD8],
    &[0x0D8F, 0x0DDF],
    &[0x0D91, 0x0DCA],
    &[0x0D91, 0x0DD9],
    &[0x0D91, 0x0DDA],
    &[0x0D91, 0x0DDC],
    &[0x0D91, 0x0DDD],
    &[0x0D91, 0x0DDE],
    &[0x0D94, 0x0DDF],
    &[0x11005, 0x11038],
    &[0x1100B, 0x1103E],
    &[0x1100F, 0x11042],
    &[0x11680, 0x116AD],
    &[0x11686, 0x116B2],
    &[0x11680, 0x116B4],
    &[0x11680, 0x116B5],
    &[0x11200, 0x1122C],
    &[0x11240, 0x1122E],
    &[0x11206, 0x1122C],
    &[0x11200, 0x11231],
    &[0x11200, 0x11233],
    &[0x11200, 0x1122C, 0x11231],
    &[0x1122C, 0x11230],
    &[0x1122C, 0x11231],
    &[0x112B0, 0x112E0],
    &[0x112B0, 0x112E5],
    &[0x112B0, 0x112E6],
    &[0x112B0, 0x112E7],
    &[0x112B0, 0x112E8],
    &[0x11481, 0x114B0],
    &[0x114AA, 0x114B5],
    &[0x114AA, 0x114B6],
    &[0x1148B, 0x114BA],
    &[0x1148D, 0x114BA],
    &[0x11600, 0x11639],
    &[0x11600, 0x1163A],
    &[0x11601, 0x11639],
    &[0x11601, 0x1163A],
];

/// The script of a sequence: its first character's.
fn script_of(sequence: &[u32]) -> Option<Script> {
    char::from_u32(sequence[0]).map(|c| props::get(c).script)
}

/// Puts a dotted circle before the last character of each listed
/// sequence of `script` in the run, scanning on after the sequence; the
/// circle takes the cluster and mask of the character after it. O(n ×
/// sequences of the script).
pub fn insert_dotted_circles(buffer: &mut Buffer, script: Script) {
    let mut sequences: Vec<&[u32]> = SEQUENCES
        .iter()
        .copied()
        .filter(|&sequence| script_of(sequence) == Some(script))
        .collect();
    if sequences.is_empty() || buffer.len() < 2 {
        return;
    }
    sequences.sort_by_key(|sequence| sequence.len());
    buffer.clear_output();
    while buffer.idx + 1 < buffer.len() && buffer.successful {
        let at = buffer.idx;
        let found = sequences.iter().find(|sequence| {
            buffer.info[at..]
                .iter()
                .map(|info| info.codepoint)
                .take(sequence.len())
                .eq(sequence.iter().copied())
        });
        let Some(sequence) = found else {
            buffer.next_glyph();
            continue;
        };
        buffer.next_glyphs(sequence.len() - 1);
        let mut circle = *buffer.cur();
        circle.codepoint = 0x25CC;
        unicode::set_props(&mut circle, &mut buffer.scratch);
        buffer.output_info(circle);
        buffer.next_glyph();
    }
    buffer.sync();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::{Direction, GlyphInfo};

    fn run(text: &[u32]) -> Buffer {
        let mut buffer = Buffer::new(text.len(), Direction::LeftToRight);
        let mut flags = 0;
        buffer.info = text
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut info = GlyphInfo::new(c, i as u32);
                unicode::set_props(&mut info, &mut flags);
                info
            })
            .collect();
        buffer
    }

    fn chars(buffer: &Buffer) -> Vec<(u32, u32)> {
        buffer
            .info
            .iter()
            .map(|i| (i.codepoint, i.cluster))
            .collect()
    }

    #[test]
    fn spoofing_sequences_take_a_dotted_circle() {
        // Devanagari A + AA looks like AA: the circle goes between, in
        // the sign's cluster.
        let mut buffer = run(&[0x0905, 0x093E, 0x0915]);
        insert_dotted_circles(&mut buffer, Script::Devanagari);
        assert_eq!(
            chars(&buffer),
            [(0x0905, 0), (0x25CC, 1), (0x093E, 1), (0x0915, 2)]
        );
        // Ra + virama + I: before the I.
        let mut buffer = run(&[0x0930, 0x094D, 0x0907]);
        insert_dotted_circles(&mut buffer, Script::Devanagari);
        assert_eq!(
            chars(&buffer),
            [(0x0930, 0), (0x094D, 1), (0x25CC, 2), (0x0907, 2)]
        );
        // Gujarati A + AA + candra E: the shorter A + AA applies.
        let mut buffer = run(&[0x0A85, 0x0ABE, 0x0AC5]);
        insert_dotted_circles(&mut buffer, Script::Gujarati);
        assert_eq!(
            chars(&buffer),
            [(0x0A85, 0), (0x25CC, 1), (0x0ABE, 1), (0x0AC5, 2)]
        );
        // Another script's run is left alone.
        let mut buffer = run(&[0x0905, 0x093E]);
        insert_dotted_circles(&mut buffer, Script::Bengali);
        assert_eq!(buffer.len(), 2);
    }

    #[test]
    fn the_sequences_are_microsofts() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/target/data/ms-font-tools/IndicShapingInvalidCluster.txt"
        );
        // The file is test data that `tools/fetch-data.sh` fetches.
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        let listed: Vec<Vec<u32>> = text
            .lines()
            .filter_map(|line| {
                let data = line.split('#').next()?.split(';').next()?.trim();
                (!data.is_empty()).then(|| {
                    data.split_whitespace()
                        .map(|c| u32::from_str_radix(c, 16).unwrap())
                        .collect()
                })
            })
            .collect();
        let ours: Vec<Vec<u32>> = SEQUENCES.iter().map(|s| s.to_vec()).collect();
        assert_eq!(ours, listed);
    }
}

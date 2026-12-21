//! Vowel constraints (`docs/design.md`, Shaping): a dotted circle goes
//! before the last character of each sequence Microsoft's
//! `IndicShapingInvalidCluster.txt` lists, where an independent vowel and
//! vowel signs, or signs together, would look like another letter, so
//! the sequence shows as two and cannot spoof the letter, as the Indic
//! shapers of Uniscribe and HarfBuzz do. When listed sequences share a
//! start, the shortest is the one that applies. Default-ignorable
//! characters between the listed ones change nothing, as they draw
//! nothing.

use std::sync::OnceLock;

use crate::unicode::props::{self, Script};

use super::buffer::{Buffer, GlyphInfo};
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

/// The sequences with their scripts, in the order of their scripts and
/// first characters, the shortest first of those that share both, sorted
/// on first use. O(s log s) once for s sequences.
fn sorted() -> &'static [(Script, &'static [u32])] {
    static SORTED: OnceLock<Vec<(Script, &'static [u32])>> = OnceLock::new();
    SORTED.get_or_init(|| {
        let mut sorted: Vec<(Script, &[u32])> = SEQUENCES
            .iter()
            .filter_map(|&sequence| Some((script_of(sequence)?, sequence)))
            .collect();
        sorted.sort_by_key(|&(script, sequence)| (script as u16, sequence[0], sequence.len()));
        sorted
    })
}

/// The sequences of `script`, in the order of their first characters.
/// O(log s).
fn of_script(script: Script) -> &'static [(Script, &'static [u32])] {
    let all = sorted();
    let start = all.partition_point(|&(of, _)| (of as u16) < script as u16);
    let count = all[start..].partition_point(|&(of, _)| of == script);
    &all[start..start + count]
}

/// How many of `infos`, from their start on, are default-ignorable.
/// O(those).
fn ignorables(infos: &[GlyphInfo]) -> usize {
    infos
        .iter()
        .take_while(|info| info.is_default_ignorable())
        .count()
}

/// Where in `infos` the last character of `sequence` is, when they start
/// with it, whatever default-ignorable characters stand between its
/// characters. O(sequence + those).
fn last_of(sequence: &[u32], infos: &[GlyphInfo]) -> Option<usize> {
    let mut last = 0;
    for &c in &sequence[1..] {
        last += 1;
        last += ignorables(&infos[last..]);
        if infos.get(last)?.codepoint != c {
            return None;
        }
    }
    Some(last)
}

/// Where in `infos` the last character is of the shortest of
/// `sequences`, those of one script by first character, that `infos`
/// start with. O(log s + the sequences that start with the first
/// character × the default-ignorable characters among them).
fn sequence_at(sequences: &[(Script, &'static [u32])], infos: &[GlyphInfo]) -> Option<usize> {
    let first = infos.first()?.codepoint;
    let start = sequences.partition_point(|&(_, sequence)| sequence[0] < first);
    sequences[start..]
        .iter()
        .take_while(|&&(_, sequence)| sequence[0] == first)
        .find_map(|&(_, sequence)| last_of(sequence, infos))
}

/// Puts a dotted circle before the last character of each listed
/// sequence of `script` in the run, scanning on after the sequence; the
/// circle takes the cluster and mask of the character after it, and the
/// sequence is unsafe to break. O(n × (log s + the sequences that start
/// with a character)).
pub fn insert_dotted_circles(buffer: &mut Buffer, script: Script) {
    let sequences = of_script(script);
    let count = buffer.len();
    let Some(first) = (0..count.saturating_sub(1))
        .find(|&at| sequence_at(sequences, &buffer.info[at..]).is_some())
    else {
        // No sequence is in the run: the pass would copy it unchanged.
        return;
    };
    buffer.clear_output();
    buffer.next_glyphs(first);
    while buffer.idx + 1 < buffer.len() && buffer.successful {
        let Some(last) = sequence_at(sequences, &buffer.info[buffer.idx..]) else {
            buffer.next_glyph();
            continue;
        };
        let start = buffer.out_len;
        buffer.next_glyphs(last);
        let mut circle = *buffer.cur();
        circle.codepoint = 0x25CC;
        unicode::set_props(&mut circle, &mut buffer.scratch);
        buffer.output_info(circle);
        buffer.next_glyphs(1 + ignorables(&buffer.info[buffer.idx + 1..]));
        buffer.unsafe_to_break_in_outbuffer(start);
    }
    buffer.sync();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::{Direction, GlyphInfo, UNSAFE_TO_BREAK};
    use crate::test_data::not_run;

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
        // A sequence after other letters, and another after it.
        let mut buffer = run(&[0x0915, 0x0905, 0x093E, 0x0909, 0x0941]);
        insert_dotted_circles(&mut buffer, Script::Devanagari);
        assert_eq!(
            chars(&buffer),
            [
                (0x0915, 0),
                (0x0905, 1),
                (0x25CC, 2),
                (0x093E, 2),
                (0x0909, 3),
                (0x25CC, 4),
                (0x0941, 4)
            ]
        );
        // A joiner or another default-ignorable character inside the
        // sequence does not split it, and goes with the character before.
        let mut buffer = run(&[
            0x0905, 0x200D, 0x093E, 0x034F, 0x0930, 0x200C, 0x094D, 0x0907,
        ]);
        insert_dotted_circles(&mut buffer, Script::Devanagari);
        assert_eq!(
            chars(&buffer),
            [
                (0x0905, 0),
                (0x200D, 1),
                (0x25CC, 2),
                (0x093E, 2),
                (0x034F, 3),
                (0x0930, 4),
                (0x200C, 5),
                (0x094D, 6),
                (0x25CC, 7),
                (0x0907, 7)
            ]
        );
        let unsafe_clusters: Vec<u32> = buffer
            .info
            .iter()
            .filter(|info| info.mask & UNSAFE_TO_BREAK != 0)
            .map(|info| info.cluster)
            .collect();
        assert_eq!(unsafe_clusters, [1, 2, 2, 3, 5, 6, 7, 7]);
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
            not_run(
                "vowel sequences",
                "ms-font-tools/IndicShapingInvalidCluster.txt",
            );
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

//! `CFF ` and `CFF2` tables for charstrings (Adobe TN 5176, and OpenType
//! 1.9.1's CFF2 chapter): one font without hints.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use super::charstrings::{Charstrings, Objects, number};
use super::variations::{Regions, Store};
use crate::tables::cff::{STANDARD_STRINGS, op};
use crate::tables::{Error, Result};

/// The most strings that a font has names for beside the standard ones: SIDs
/// go up to 64.999 (TN 5176, table 3).
const MAX_STRINGS: usize = 65_000 - 391;

/// The bytes of a CFF2 header.
const CFF2_HEADER: usize = 5;

/// What a table says of its font beside the charstrings.
pub struct Fields<'a> {
    pub units_per_em: u16,
    /// The bounds of all glyphs: x min, y min, x max, y max.
    pub bounds: [i16; 4],
    /// The PostScript name.
    pub name: Vec<u8>,
    /// The glyphs' names, those of a name-keyed font, each once.
    pub names: Option<Vec<Cow<'a, [u8]>>>,
    /// `defaultWidthX` and `nominalWidthX`.
    pub widths: [u16; 2],
}

/// Appends an INDEX of `objects`, with a 32-bit count in CFF2. O(b) for its
/// b bytes.
fn index(out: &mut Vec<u8>, objects: &Objects, cff2: bool) {
    let count = objects.ends.len() as u32;
    out.extend(&count.to_be_bytes()[if cff2 { 0 } else { 2 }..]);
    if count == 0 {
        return;
    }
    // Offsets count from the byte before the objects.
    let last = objects.bytes.len() as u32 + 1;
    let size = 4 - last.leading_zeros() as usize / 8;
    out.push(size as u8);
    for end in [0].iter().chain(&objects.ends) {
        out.extend(&(*end as u32 + 1).to_be_bytes()[4 - size..]);
    }
    out.extend(&objects.bytes);
}

/// [`Objects`] of one object.
fn single(bytes: Vec<u8>) -> Objects {
    let ends = vec![bytes.len()];
    Objects { bytes, ends }
}

/// A DICT in the making.
#[derive(Default)]
struct Dict(Vec<u8>);

impl Dict {
    /// Adds the operator `op` with `operands`. O(o) for o operands.
    fn add(&mut self, op: u16, operands: &[i32]) -> &mut Dict {
        for &operand in operands {
            if i16::try_from(operand).is_ok() {
                number(&mut self.0, operand, 0);
            } else {
                self.place(operand as usize);
            }
        }
        self.operator(op)
    }

    /// Adds an operand that takes five bytes whatever its value, for an
    /// offset known later than the DICT's length. O(1).
    fn place(&mut self, value: usize) -> &mut Dict {
        self.0.push(29);
        self.0.extend((value as u32).to_be_bytes());
        self
    }

    fn operator(&mut self, op: u16) -> &mut Dict {
        if op >= 1200 {
            self.0.push(12);
        }
        self.0.push((op % 1200) as u8);
        self
    }

    /// Adds the FontMatrix of a font of `units_per_em`, unless it is the
    /// default, that of 1.000. O(1).
    fn matrix(&mut self, units_per_em: u16) -> &mut Dict {
        if units_per_em == 1000 {
            return self;
        }
        let scale = (1.0 / f32::from(units_per_em)).to_string();
        for value in [&scale[1..], "0", "0", &scale[1..], "0", "0"] {
            if value == "0" {
                number(&mut self.0, 0, 0);
                continue;
            }
            // A number as decimal digits and a point, four bits each.
            self.0.push(30);
            let digits = value.bytes().map(|byte| match byte {
                b'.' => 0xa,
                digit => digit - b'0',
            });
            let mut nibbles: Vec<u8> = digits.chain([0xf]).collect();
            nibbles.resize(nibbles.len().next_multiple_of(2), 0xf);
            let pairs = nibbles.as_chunks::<2>().0.iter();
            self.0.extend(pairs.map(|[high, low]| high << 4 | low));
        }
        self.operator(op::FONT_MATRIX)
    }
}

/// The names that a font's glyphs have in a charset, from what `post` or
/// another charset gives: `.notdef` for glyph 0, and for a glyph with no name
/// or one that an earlier glyph has, `glyph` and its number. O(b) for names
/// of b bytes.
pub fn charset_names<'a>(names: &[&'a [u8]], count: u16) -> Vec<Cow<'a, [u8]>> {
    let mut taken: HashSet<Cow<[u8]>> = HashSet::from([Cow::Borrowed(&b".notdef"[..])]);
    let mut out = vec![Cow::Borrowed(&b".notdef"[..])];
    let first: Vec<Option<&[u8]>> = (1..usize::from(count))
        .map(|glyph| {
            let name = names.get(glyph).copied().filter(|name| !name.is_empty())?;
            taken.insert(Cow::Borrowed(name)).then_some(name)
        })
        .collect();
    out.extend(first.into_iter().enumerate().map(|(at, name)| match name {
        Some(name) => Cow::Borrowed(name),
        None => {
            // Each name passed over is another glyph's, so that all glyphs
            // together pass over each once.
            let base = format!("glyph{:05}", at + 1);
            let mut name = base.clone();
            for more in 1.. {
                if taken.insert(Cow::Owned(name.clone().into_bytes())) {
                    break;
                }
                name = format!("{base}.{more}");
            }
            Cow::Owned(name.into_bytes())
        }
    }));
    out
}

/// The charset of glyphs whose SIDs or CIDs from glyph 1 on are `ids`, in the
/// shortest of its formats. O(g) for g glyphs.
fn charset(ids: &[u16]) -> Vec<u8> {
    // Runs of IDs that count up.
    let runs: Vec<&[u16]> = (ids.chunk_by(|&a, &b| b == a.wrapping_add(1))).collect();
    let short: usize = runs.iter().map(|run| run.len().div_ceil(256)).sum();
    let mut out = Vec::new();
    if ids.len() * 2 <= (3 * short).min(4 * runs.len()) {
        out.push(0);
        out.extend(ids.iter().flat_map(|id| id.to_be_bytes()));
    } else if 3 * short <= 4 * runs.len() {
        out.push(1);
        for run in runs.iter().flat_map(|run| run.chunks(256)) {
            out.extend(run[0].to_be_bytes());
            out.push((run.len() - 1) as u8);
        }
    } else {
        out.push(2);
        for run in runs {
            out.extend(run[0].to_be_bytes());
            out.extend((run.len() as u16 - 1).to_be_bytes());
        }
    }
    out
}

/// The strings of `names` that are not standard ones, and each name's SID.
/// `None` where there are more than SIDs. O(b) for b bytes.
fn strings(names: &[Cow<[u8]>]) -> Option<(Objects, Vec<u16>)> {
    let standard: HashMap<&[u8], u16> = (STANDARD_STRINGS.split(' ').map(str::as_bytes))
        .zip(0..)
        .collect();
    let mut strings = Objects::default();
    let mut ids = Vec::with_capacity(names.len());
    for name in names {
        ids.push(match standard.get(&**name) {
            Some(&id) => id,
            None => {
                strings.bytes.extend(&**name);
                strings.ends.push(strings.bytes.len());
                (standard.len() + strings.ends.len() - 1) as u16
            }
        });
    }
    (strings.ends.len() <= MAX_STRINGS).then_some((strings, ids))
}

/// The `CFF ` table of `charstrings`, and whether its glyphs have names. A
/// font without names, or with more than there are SIDs, is keyed by CIDs
/// that are its glyphs' numbers (Adobe-Identity-0). O(b) for its b bytes.
pub fn cff(charstrings: Charstrings, fields: &Fields) -> (Vec<u8>, bool) {
    let [charstrings, subroutines] = charstrings.finish(false);
    let count = charstrings.ends.len();
    let named = fields.names.as_ref().and_then(|names| strings(names));
    let keyed = named.is_some();
    let (strings, ids) = named.unwrap_or_else(|| {
        let strings = Objects {
            bytes: b"AdobeIdentity".to_vec(),
            ends: vec![5, 13],
        };
        (strings, (0..count as u16).collect())
    });
    let charset = charset(&ids[1..]);
    let select: Vec<u8> = if keyed {
        Vec::new()
    } else {
        // Format 3 with one range of all glyphs.
        let [high, low] = (count as u16).to_be_bytes();
        vec![3, 0, 1, 0, 0, 0, high, low]
    };
    let mut private = Dict::default();
    let [default, nominal] = fields.widths.map(i32::from);
    private.add(op::DEFAULT_WIDTH_X, &[default]);
    private.add(op::NOMINAL_WIDTH_X, &[nominal]);
    let mut glyphs = Vec::new();
    index(&mut glyphs, &charstrings, false);
    // The parts after the global subroutines, whose offsets the Top DICT
    // gives, each in five bytes.
    let head = |base: usize| {
        let mut top = Dict::default();
        if !keyed {
            top.add(op::ROS, &[391, 392, 0]);
        }
        top.matrix(fields.units_per_em);
        top.add(op::FONT_BBOX, &fields.bounds.map(i32::from));
        let select_at = base + charset.len();
        let glyphs_at = select_at + select.len();
        let private_at = glyphs_at + glyphs.len();
        top.place(base).operator(op::CHARSET);
        top.place(glyphs_at).operator(op::CHAR_STRINGS);
        let mut fonts = Vec::new();
        let place_private = |dict: &mut Dict| {
            dict.place(private.0.len())
                .place(private_at)
                .operator(op::PRIVATE);
        };
        if keyed {
            place_private(&mut top);
        } else {
            top.add(op::CID_COUNT, &[count as i32]);
            let mut font = Dict::default();
            place_private(&mut font);
            index(&mut fonts, &single(font.0), false);
            let fonts_at = private_at + private.0.len();
            top.place(fonts_at).operator(op::FD_ARRAY);
            top.place(select_at).operator(op::FD_SELECT);
        }
        let mut out = vec![1, 0, 4, 4];
        index(&mut out, &single(fields.name.clone()), false);
        index(&mut out, &single(top.0), false);
        index(&mut out, &strings, false);
        index(&mut out, &subroutines, false);
        (out, fonts)
    };
    let base = head(0).0.len();
    let (mut out, fonts) = head(base);
    for part in [charset, select, glyphs, private.0, fonts] {
        out.extend(part);
    }
    (out, keyed)
}

/// The `CFF2` table of `charstrings`, over `axes` axes, whose `vsindex` are
/// the data of `store`. O(b) for its b bytes.
pub fn cff2(
    charstrings: Charstrings,
    units_per_em: u16,
    store: &Store,
    regions: &Regions,
    axes: usize,
) -> Result<Vec<u8>> {
    let [charstrings, subroutines] = charstrings.finish(true);
    let store = store.write(regions, axes);
    let length =
        u16::try_from(store.len()).map_err(|_| Error::Limit("CFF2 item variation store"))?;
    let mut glyphs = Vec::new();
    index(&mut glyphs, &charstrings, true);
    let mut globals = Vec::new();
    index(&mut globals, &subroutines, true);
    let head = |top_length: usize| {
        let store_at = CFF2_HEADER + top_length + globals.len();
        let glyphs_at = store_at + 2 + store.len();
        let fonts_at = glyphs_at + glyphs.len();
        let mut top = Dict::default();
        top.matrix(units_per_em);
        top.place(store_at).operator(op::VSTORE);
        top.place(glyphs_at).operator(op::CHAR_STRINGS);
        top.place(fonts_at).operator(op::FD_ARRAY);
        // One font, whose Private DICT is empty and lies at the end.
        let font = |end: usize| {
            let mut font = Dict::default();
            font.place(0).place(end).operator(op::PRIVATE);
            let mut fonts = Vec::new();
            index(&mut fonts, &single(font.0), true);
            fonts
        };
        let end = fonts_at + font(0).len();
        (top.0, font(end))
    };
    let (top, fonts) = head(head(0).0.len());
    let mut out = vec![2, 0, CFF2_HEADER as u8];
    out.extend((top.len() as u16).to_be_bytes());
    for part in [&top, &globals, &length.to_be_bytes().to_vec(), &store] {
        out.extend(part);
    }
    out.extend(glyphs);
    out.extend(fonts);
    Ok(out)
}

/// The `defaultWidthX` and `nominalWidthX` with which the widths of glyphs
/// with these `advances` take the fewest bytes: the most frequent one, and
/// that nearest to which, within the reach of one byte and of two, most of the
/// others are. O(g + w) for g glyphs and the w = 65.536 widths.
pub fn widths(advances: impl Iterator<Item = u16>) -> [u16; 2] {
    // The glyphs narrower than each width.
    let mut counts = vec![0u32; (1 << 16) + 1];
    for advance in advances {
        counts[usize::from(advance) + 1] += 1;
    }
    let most = (1..counts.len()).rev().max_by_key(|&at| counts[at]);
    let default = most.map_or(0, |at| at - 1);
    counts[default + 1] = 0;
    for at in 1..counts.len() {
        counts[at] += counts[at - 1];
    }
    let within = |nominal: usize, reach: usize| {
        let end = (nominal + reach + 1).min(counts.len() - 1);
        counts[end] - counts[nominal.saturating_sub(reach)]
    };
    let nominal = (0..=usize::from(u16::MAX))
        .rev()
        .max_by_key(|&nominal| within(nominal, 107) + within(nominal, 1131));
    [default as u16, nominal.unwrap_or(0) as u16]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::cff::Cff;

    /// The table of `count` blank glyphs with `names`.
    fn blank(count: u16, names: Option<Vec<Cow<[u8]>>>) -> (Vec<u8>, bool) {
        let mut charstrings = Charstrings::default();
        for _ in 0..count {
            charstrings.push(None, Some(None), 0);
        }
        let fields = Fields {
            units_per_em: 2048,
            bounds: [-10, -200, 1900, 2000],
            name: b"Name".to_vec(),
            names,
            widths: [500, 600],
        };
        cff(charstrings, &fields)
    }

    #[test]
    fn names_are_kept_and_each_is_one_glyphs() {
        let names: [&[u8]; 7] = [b"zero", b"A", b"own", b"", b"own", b"glyph00003", b"space"];
        let names = charset_names(&names, 9);
        let expected = [
            ".notdef",
            "A",
            "own",
            "glyph00003.1",
            "glyph00004",
            "glyph00003",
            "space",
            "glyph00007",
            "glyph00008",
        ];
        assert_eq!(names, expected.map(|name| Cow::Borrowed(name.as_bytes())));
        let (table, named) = blank(9, Some(names));
        assert!(named);
        let read = Cff::parse(&table, false).unwrap();
        let read = read.glyph_names(&table).unwrap();
        assert_eq!(read, expected.map(str::as_bytes));
    }

    #[test]
    fn a_font_without_names_is_keyed_by_its_glyphs() {
        for count in [1, 2, 300] {
            let (table, named) = blank(count, None);
            assert!(!named);
            let cff = Cff::parse(&table, false).unwrap();
            assert!(cff.glyph_names(&table).is_none());
            assert_eq!(cff.font(&table, count - 1), Ok(0));
            assert_eq!(cff.charstring(&table, count - 1), Ok(&[14][..]));
        }
    }

    #[test]
    fn a_charset_takes_its_shortest_format() {
        let formats = |ids: &[u16]| {
            let charset = charset(ids);
            (charset[0], charset.len())
        };
        assert_eq!(formats(&[]), (0, 1));
        assert_eq!(formats(&[1, 7, 3]), (0, 7));
        assert_eq!(formats(&[4, 5, 6]), (1, 4));
        assert_eq!(formats(&(1..=600).collect::<Vec<u16>>()), (2, 5));
        assert_eq!(charset(&[4, 5, 6, 9, 10, 11]), [1, 0, 4, 2, 0, 9, 2]);
    }

    #[test]
    fn the_widths_are_those_of_the_fewest_bytes() {
        let sum = |advances: &[u16], [default, nominal]: [u16; 2]| -> usize {
            let coded = advances.iter().filter(|&&advance| advance != default);
            coded
                .map(|&advance| match advance.abs_diff(nominal) {
                    ..=107 => 1,
                    108..=1131 => 2,
                    _ => 3,
                })
                .sum()
        };
        let sets: [&[u16]; 5] = [
            &[],
            &[600; 9],
            &[500, 500, 250, 260, 300, 290, 1000, 990],
            &[0, 0, 0, 2000, 2100, 2050, 65_535],
            &[1, 400, 800, 1200, 1600, 2000],
        ];
        for advances in sets {
            let chosen = widths(advances.iter().copied());
            let best = (0..=u16::MAX).map(|nominal| sum(advances, [chosen[0], nominal]));
            assert_eq!(sum(advances, chosen), best.min().unwrap(), "{advances:?}");
        }
    }
}

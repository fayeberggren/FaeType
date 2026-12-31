//! The tables a CFF font lacks that every face has: a PDF file embeds such
//! a font as its bare `CFF ` table, or in an sfnt that need not hold much
//! more (ISO 32000-1, 9.9, table 126). They are written from its Top DICT and
//! its charstrings (Adobe TN 5176 and 5177) after the font's own bytes, which
//! are then read as any other font's.

use crate::compress::Limits;
use crate::geometry::{Affine, IDENTITY};
use crate::outline::cff::widths;
use crate::outline::{MAX_WORK, Work};
use crate::tables::cff::{Cff, Top};
use crate::tables::metrics::Head;
use crate::tables::{Directory, Error, Font, Record, Result, Tag};

use super::write;

pub(super) const CFF: Tag = Tag::new(b"CFF ");
const HEAD: Tag = Tag::new(b"head");
const HHEA: Tag = Tag::new(b"hhea");
const HMTX: Tag = Tag::new(b"hmtx");
const MAXP: Tag = Tag::new(b"maxp");
/// The version of an sfnt with CFF outlines.
pub(super) const OTTO: u32 = u32::from_be_bytes(*b"OTTO");

/// A font given the tables it lacked.
pub(crate) struct Completed {
    /// Its bytes, and after them the tables it was given and a directory of all.
    pub data: Vec<u8>,
    pub directory: Directory,
    /// What takes the charstrings of each font of its CFF table to font
    /// units, none where all are in font units.
    pub matrices: Vec<Affine>,
}

/// The font whose tables `directory` lists in `data`, given those that it
/// [lacks](lacking), `None` when it lacks none. O(t + d) for t tables and the d
/// bytes of `data`, beside what [`lacking`] takes with [`MAX_WORK`].
pub(crate) fn complete(data: &[u8], directory: &Directory) -> Result<Option<Completed>> {
    let font = Font::new(data, directory);
    let lacks = lacking(|tag| font.table(tag), &mut Work::new(MAX_WORK))?;
    let Some(Lacking { tables, matrices }) = lacks else {
        return Ok(None);
    };
    if data.len() as u64 > Limits::MAX_FONT {
        return Err(Error::Limit("completed font size"));
    }
    let (mut data, mut records) = (data.to_vec(), directory.records(data));
    for (tag, table) in tables {
        records.retain(|record| record.tag != tag);
        records.push(Record {
            tag,
            offset: data.len() as u32,
            length: table.len() as u32,
        });
        data.extend(table);
    }
    let start = data.len();
    let records = records.iter();
    let records = records.map(|record| (record.tag, [0, record.offset, record.length]));
    write::directory(&mut data, directory.version, records);
    data.shrink_to_fit();
    Ok(Some(Completed {
        directory: Directory::parse(&data, start)?,
        data,
        matrices,
    }))
}

/// What a CFF font lacks.
pub(crate) struct Lacking {
    pub tables: Vec<(Tag, Vec<u8>)>,
    /// As [`Completed::matrices`].
    pub matrices: Vec<Affine>,
}

/// Those of `head`, `hhea`, `hmtx`, and `maxp` that the font whose tables
/// `table` gives lacks beside its `CFF `; `None` when it lacks none, or has no
/// `CFF `.
///
/// - `head`: the units per em of FontMatrix ([`font_units`]) and the bounds of
///   FontBBox. A font with a `head` is in its units, whatever FontMatrix says.
/// - `hhea`, with `hmtx`: an ascender and a descender as far as FontBBox
///   goes, or 0,8 and 0,2 em where that is not given or empty.
/// - `hmtx`, with `hhea`: the charstrings' widths. Once their operators and
///   operands pass `work`'s limit the rest have the default one.
/// - `maxp`: the count of the charstrings.
///
/// O(g + min(o, limit)) for g glyphs and the o operators and operands up to
/// where the charstrings give their widths.
pub(crate) fn lacking<'a>(
    table: impl Fn(Tag) -> Option<&'a [u8]>,
    work: &mut Work,
) -> Result<Option<Lacking>> {
    let Some(data) = table(CFF) else {
        return Ok(None);
    };
    let has = |tag| table(tag).is_some();
    let (measured, counted) = (has(HHEA) && has(HMTX), has(MAXP));
    let head = table(HEAD).map(Head::parse).transpose()?;
    if head.is_some() && measured && counted {
        return Ok(None);
    }
    let cff = Cff::parse(data, false)?;
    let top = Top::read(data)?;
    let bounds = top
        .bounds
        .filter(|[_, low, _, high]| low < high)
        .map(|[x0, y0, x1, y1]| [x0.floor(), y0.floor(), x1.ceil(), y1.ceil()]);
    let count = (cff.charstrings.count as u16).to_be_bytes();
    let (units, matrices) = match head {
        Some(head) => (head.units_per_em, Vec::new()),
        None => font_units(top.matrices(data)),
    };
    let mut tables = Vec::new();
    if head.is_none() {
        let mut head = vec![0; 54];
        head[..4].copy_from_slice(&[0, 1, 0, 0]);
        head[12..16].copy_from_slice(&[0x5f, 0x0f, 0x3c, 0xf5]);
        head[18..20].copy_from_slice(&units.to_be_bytes());
        let bounds = bounds.unwrap_or_default().map(|v| (v as i16).to_be_bytes());
        head[36..44].copy_from_slice(bounds.as_flattened());
        tables.push((HEAD, head));
    }
    if !measured {
        let em = f64::from(units);
        let [_, low, _, high] = bounds.unwrap_or([0.0, -0.2 * em, 0.0, 0.8 * em]);
        let mut hhea = vec![0; 36];
        hhea[..4].copy_from_slice(&[0, 1, 0, 0]);
        hhea[4..6].copy_from_slice(&(high.max(0.0) as i16).to_be_bytes());
        hhea[6..8].copy_from_slice(&(low.min(0.0) as i16).to_be_bytes());
        // An upright caret.
        hhea[19] = 1;
        hhea[34..].copy_from_slice(&count);
        tables.push((HHEA, hhea));
        tables.push((HMTX, advances(data, &cff, &matrices, work)));
    }
    if !counted {
        // Version 0.5, which a CFF font has.
        tables.push((MAXP, [[0, 0, 0x50, 0].as_slice(), &count].concat()));
    }
    Ok(Some(Lacking { tables, matrices }))
}

/// The units per em of a font whose FontMatrices are `matrices`, one per
/// font of its table: as many as go into an em upward under the first,
/// rounded. With them what takes the charstrings under each matrix to those
/// units, none where every one leaves them within 1/4.096 as they are. A
/// matrix with units outside `head`'s 16 to 16.384, or with an entry past
/// ±1, counts as 0,001 upright. O(f) for f fonts.
pub(crate) fn font_units(mut matrices: Vec<Affine>) -> (u16, Vec<Affine>) {
    if matrices.is_empty() {
        return (1000, Vec::new());
    }
    let units = |matrix: &Affine| (1.0 / matrix[2].abs().max(matrix[3].abs())).round();
    for matrix in &mut matrices {
        let possible = (16.0..=16_384.0).contains(&units(matrix));
        if !possible || !matrix.iter().all(|value| value.abs() <= 1.0) {
            *matrix = Top::MATRIX;
        }
    }
    let em = units(&matrices[0]);
    for value in matrices.as_flattened_mut() {
        *value *= em;
    }
    let near = |matrix: &Affine| {
        let mut pairs = matrix.iter().zip(&IDENTITY);
        pairs.all(|(value, identity)| (value - identity).abs() <= 1.0 / 4096.0)
    };
    if matrices.iter().all(near) {
        matrices.clear();
    }
    (em as u16, matrices)
}

/// An `hmtx` of a long metric per charstring of the CFF table `data`: its
/// width under its font's matrix of `matrices`, rounded, and a side bearing
/// of 0, which nothing reads beside CFF outlines. O(g + min(o, limit)) for g
/// glyphs, the o operators and operands up to their widths, and `work`'s limit.
fn advances(data: &[u8], cff: &Cff, matrices: &[Affine], work: &mut Work) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * cff.charstrings.count as usize);
    for (width, glyph) in widths(data, cff, work).zip(0..) {
        let matrix = matrices.get(cff.font(data, glyph).unwrap_or(0));
        let advance = f64::from(width) * matrix.map_or(1.0, |matrix| matrix[0]);
        out.extend((advance.round() as u16).to_be_bytes());
        out.extend([0, 0]);
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::face::{Face, FaceInstance, Scratch};
    use crate::fit::{Mode, Reference};
    use crate::outline::cff::tests::{cff1_private, n};
    use crate::outline::{Command, IDENTITY};
    use crate::raster::Raster;
    use crate::tables::MAX_TABLES;
    use crate::tables::cff::tests::{Parts, int};
    use crate::tables::tests::sfnt;
    use std::sync::Arc;

    /// A DICT entry of real `operands` and the operator `op`.
    pub fn entry(operands: &[f64], op: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for operand in operands {
            let mut nibbles: Vec<u8> = operand
                .to_string()
                .bytes()
                .map(|byte| match byte {
                    b'.' => 0xa,
                    b'-' => 0xe,
                    digit => digit - b'0',
                })
                .collect();
            nibbles.push(0xf);
            if nibbles.len() % 2 == 1 {
                nibbles.push(0xf);
            }
            out.push(30);
            out.extend(nibbles.chunks(2).map(|pair| pair[0] << 4 | pair[1]));
        }
        [&out, op].concat()
    }

    pub const MATRIX: &[u8] = &[12, 7];
    const BOUNDS: &[u8] = &[5];

    /// The charstring of a box from (100, 0) to (300, 700), with the width
    /// operand `width`.
    fn rectangle(width: Option<i32>) -> Vec<u8> {
        let mut out = width.map_or(Vec::new(), n);
        out.extend([n(100), n(0), vec![21]].concat());
        out.extend([n(200), n(700), n(-200), vec![6, 14]].concat());
        out
    }

    /// A font of a `.notdef` and two boxes, of 600 (the default) and of 450
    /// units (500 nominal, less 50), with the Top DICT entries `top`.
    pub fn boxes(top: Vec<u8>) -> Parts {
        let private = [int(600), vec![20], int(500), vec![21]].concat();
        Parts {
            charstrings: vec![vec![14], rectangle(None), rectangle(Some(-50))],
            top,
            fonts: vec![(vec![], private)],
            ..Parts::default()
        }
    }

    fn open(table: Vec<u8>) -> FaceInstance {
        FaceInstance::new(Arc::new(Face::parse(table.into(), 0).unwrap()), &[])
    }

    fn advances_of(face: &FaceInstance) -> Vec<f32> {
        let mut scratch = Scratch::default();
        (0..face.face().glyph_count)
            .map(|glyph| face.advance(glyph, &mut scratch))
            .collect()
    }

    /// The outline of `glyph` in font units.
    fn outline(face: &FaceInstance, glyph: u16) -> Vec<Command> {
        let mut out = Vec::new();
        face.outline(glyph, IDENTITY, &mut Scratch::default(), &mut out)
            .unwrap();
        out
    }

    /// The box of a charstring under `map`.
    fn mapped(map: impl Fn(f32, f32) -> [f32; 2]) -> Vec<Command> {
        vec![
            Command::Move(map(100.0, 0.0)),
            Command::Line(map(300.0, 0.0)),
            Command::Line(map(300.0, 700.0)),
            Command::Line(map(100.0, 700.0)),
            Command::Close,
        ]
    }

    #[test]
    fn opens_a_bare_font_with_its_widths_and_bounds() {
        let bounds = entry(&[-50.5, -210.0, 1010.0, 790.25], BOUNDS);
        let face = open(boxes(bounds).write());
        assert_eq!(face.face().head.bounds, [-51, -210, 1010, 791]);
        let metrics = face.metrics();
        assert_eq!(metrics.units_per_em, 1000);
        assert_eq!((metrics.ascender, metrics.descender), (791.0, -210.0));
        assert_eq!((metrics.line_gap, metrics.x_height), (0.0, None));
        assert_eq!(advances_of(&face), [600.0, 600.0, 450.0]);
        assert_eq!(outline(&face, 2), mapped(|x, y| [x, y]));
        // It says nothing of characters, and names its glyphs by ISOAdobe.
        let face = face.face();
        assert_eq!((face.glyph('A'), face.name(1)), (None, None));
        assert!(face.cmap_subtable(1, 0).is_none());
        face.characters(|c, _| panic!("{c}"));
        assert_eq!(face.glyph_names().unwrap().glyph(b"space"), Some(1));
        assert_eq!(face.encoding().unwrap()[32], 1);
        // There is one face, and no part of one.
        let table = boxes(vec![]).write();
        assert_eq!(crate::container::faces(&table), Ok(1));
        assert!(Face::parse(table.clone().into(), 1).is_err());
        assert!(Face::parse(table[..table.len() / 2].to_vec().into(), 0).is_err());
    }

    #[test]
    fn metrics_without_bounds_are_shares_of_the_em() {
        let em_2000 = entry(&[0.0005, 0.0, 0.0, 0.0005, 0.0, 0.0], MATRIX);
        for (top, expected) in [
            (vec![], (1000, 800.0, -200.0)),
            (em_2000, (2000, 1600.0, -400.0)),
            (entry(&[0.0; 4], BOUNDS), (1000, 800.0, -200.0)),
            // Negative bounds written without their sign.
            (
                entry(&[65_080.0, 65_231.0, 2158.0, 989.0], BOUNDS),
                (1000, 800.0, -200.0),
            ),
            // Bounds wholly above the baseline.
            (
                entry(&[0.0, 10.0, 500.0, 700.0], BOUNDS),
                (1000, 700.0, 0.0),
            ),
        ] {
            let metrics = open(boxes(top).write()).metrics();
            let found = (metrics.units_per_em, metrics.ascender, metrics.descender);
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn reads_widths_before_every_operator_that_may_have_one() {
        // By operator: a width of 7 beyond 500 where there is one operand
        // more, and the default of 600 where there is none.
        let subr = |code: Vec<u8>| [code, vec![11]].concat();
        let cases: &[(Vec<u8>, f32)] = &[
            ([n(7), vec![14]].concat(), 507.0),
            (vec![14], 600.0),
            ([n(7), n(5), vec![22, 14]].concat(), 507.0),
            ([n(5), vec![4, 14]].concat(), 600.0),
            (
                [n(7), n(1), n(2), vec![1], n(3), vec![22, 14]].concat(),
                507.0,
            ),
            (
                [n(1), n(2), vec![23], n(9), n(3), vec![22, 14]].concat(),
                600.0,
            ),
            ([n(7), n(1), n(2), vec![19, 0x80, 14]].concat(), 507.0),
            ([n(7), vec![20, 14]].concat(), 507.0),
            // Computed, 3 + 4, and from a local subroutine.
            ([n(3), n(4), vec![12, 10, 14]].concat(), 507.0),
            ([n(-107), vec![10]].concat(), 507.0),
            // A line first has no width, and nothing after it one.
            ([n(7), n(1), vec![5]].concat(), 600.0),
            // Malformed before the first of them, and after.
            (vec![10], 600.0),
            ([n(7), n(5), vec![22, 0]].concat(), 507.0),
            // An accented letter: a width before seac's four operands, whose
            // glyphs are not there.
            ([n(7), n(0), n(0), n(65), n(66), vec![14]].concat(), 507.0),
        ];
        let charstrings: Vec<Vec<u8>> = cases.iter().map(|(code, _)| code.clone()).collect();
        let fields = [int(600), vec![20], int(500), vec![21]].concat();
        let locals = [subr([n(7), n(5), vec![22]].concat())];
        let table = cff1_private(&charstrings, &[], &locals, &fields);
        let expected: Vec<f32> = cases.iter().map(|&(_, width)| width).collect();
        assert_eq!(advances_of(&open(table)), expected);
    }

    #[test]
    fn draws_through_what_a_matrix_does_beyond_its_scale() {
        // Oblique, of 1.000 units, moved by a tenth of an em; narrow, of
        // 2.000 units up and 4.000 across.
        let oblique = entry(&[0.001, 0.0, 0.0002, 0.001, 0.1, 0.0], MATRIX);
        let face = open(boxes(oblique).write());
        assert_eq!(advances_of(&face), [600.0, 600.0, 450.0]);
        let slanted = mapped(|x, y| [x + 0.2 * y + 100.0, y]);
        let drawn = outline(&face, 1);
        assert_eq!(drawn.len(), slanted.len());
        for (found, expected) in drawn.iter().zip(&slanted) {
            let point = |command: &Command| match *command {
                Command::Move(p) | Command::Line(p) => p,
                _ => [0.0, 0.0],
            };
            let ([x0, y0], [x1, y1]) = (point(found), point(expected));
            assert!((x0 - x1).abs() < 0.01 && (y0 - y1).abs() < 0.01);
        }
        let narrow = entry(&[0.00025, 0.0, 0.0, 0.0005, 0.0, 0.0], MATRIX);
        let face = open(boxes(narrow).write());
        assert_eq!(face.metrics().units_per_em, 2000);
        assert_eq!(advances_of(&face), [300.0, 300.0, 225.0]);
        assert_eq!(outline(&face, 1), mapped(|x, y| [x / 2.0, y]));
        // Glyphs are drawn and fitted through it too.
        let mut scratch = Scratch::default();
        let drawn = face.raster(1, 20.0, [0.0; 2], Mode::None, &mut scratch);
        let Raster {
            x,
            y,
            width,
            height,
        } = drawn.unwrap();
        assert_eq!((x, y, width, height), (0, -7, 2, 7));
        let mut pixels = [0; 2 * 7];
        scratch.fill(&mut pixels, 2);
        assert_eq!(pixels, [128; 2 * 7]);
        let mut fitted = Vec::new();
        face.fitted_outline(
            1,
            20.0,
            Mode::Light(Reference::LATIN),
            &mut scratch,
            &mut fitted,
        )
        .unwrap();
        assert!(fitted.contains(&Command::Move([50.0, 0.0])));
        // One that goes with its scale changes nothing, as rounded as
        // 1/2.048 is written.
        let em_2048 = entry(&[0.000488281, 0.0, 0.0, 0.000488281, 0.0, 0.0], MATRIX);
        let face = open(boxes(em_2048).write());
        assert_eq!(face.metrics().units_per_em, 2048);
        assert_eq!(outline(&face, 1), mapped(|x, y| [x, y]));
    }

    #[test]
    fn stem_hints_in_other_units_than_the_fonts_do_not_fit_a_glyph() {
        // A box without a stem hint, and one with that of a thin stem.
        let hints = [n(330), n(40), vec![1]].concat();
        let plain = rectangle(None);
        let hinted = [hints, plain.clone()].concat();
        let fitted = |scale: f64| {
            let matrix = entry(&[0.001 * scale, 0.0, 0.0, 0.001, 0.0, 0.0], MATRIX);
            let face = open(
                Parts {
                    charstrings: vec![vec![14], plain.clone(), hinted.clone()],
                    ..boxes(matrix)
                }
                .write(),
            );
            [1, 2].map(|glyph| {
                let (mut scratch, mut out) = (Scratch::default(), Vec::new());
                face.fitted_outline(
                    glyph,
                    13.0,
                    Mode::Light(Reference::LATIN),
                    &mut scratch,
                    &mut out,
                )
                .unwrap();
                out
            })
        };
        let [plain_fit, hinted_fit] = fitted(1.0);
        assert_ne!(plain_fit, hinted_fit);
        let [plain_fit, hinted_fit] = fitted(0.5);
        assert_eq!(plain_fit, hinted_fit);
    }

    #[test]
    fn a_matrix_that_no_font_could_have_counts_as_none() {
        for matrix in [
            [0.0; 6],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.00001, 0.0, 0.0, 0.00001, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.001, 0.0, 0.0],
            [0.001, 0.0, 0.0, 0.001, 0.0, 200.0],
        ] {
            let face = open(boxes(entry(&matrix, MATRIX)).write());
            assert_eq!(face.metrics().units_per_em, 1000, "{matrix:?}");
            assert_eq!(outline(&face, 1), mapped(|x, y| [x, y]), "{matrix:?}");
        }
    }

    /// A CID-keyed font of a box per Font DICT, each with the FontMatrix of
    /// `matrices` and the width 600, beside the Top DICT's `top`.
    pub fn cid_keyed(top: &[f64], matrices: &[&[f64]]) -> Vec<u8> {
        let matrix = |values: &[f64]| match values {
            [] => vec![],
            values => entry(values, MATRIX),
        };
        let private = [int(600), vec![20]].concat();
        Parts {
            charstrings: vec![rectangle(None); matrices.len()],
            top: [int(391), int(391), int(0), vec![12, 30], matrix(top)].concat(),
            strings: vec![b"Adobe".to_vec()],
            fd_select: [vec![0], (0..matrices.len() as u8).collect()].concat(),
            fonts: matrices
                .iter()
                .map(|values| (matrix(values), private.clone()))
                .collect(),
            cid: true,
            ..Parts::default()
        }
        .write()
    }

    #[test]
    fn each_font_of_a_cid_keyed_one_has_its_matrix_under_the_tops() {
        const UPRIGHT: [f64; 6] = [0.001, 0.0, 0.0, 0.001, 0.0, 0.0];
        let whole = mapped(|x, y| [x, y]);
        // The scale in the Top DICT, in the Font DICTs, and in neither.
        for (top, own) in [
            (&UPRIGHT[..], &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0][..]),
            (&[], &UPRIGHT),
            (&[], &[]),
        ] {
            let face = open(cid_keyed(top, &[own; 2]));
            assert_eq!(face.metrics().units_per_em, 1000);
            assert_eq!(advances_of(&face), [600.0; 2]);
            assert_eq!(outline(&face, 1), whole);
        }
        // Both scale: 2.000 units.
        let face = open(cid_keyed(&UPRIGHT, &[&[0.5, 0.0, 0.0, 0.5, 0.0, 0.0]]));
        assert_eq!(face.metrics().units_per_em, 2000);
        assert_eq!(outline(&face, 0), whole);
        // Fonts of 1.000 and 2.000 units, in those of the first.
        let half = [0.0005, 0.0, 0.0, 0.0005, 0.0, 0.0];
        let face = open(cid_keyed(&[], &[&UPRIGHT, &half]));
        assert_eq!(face.metrics().units_per_em, 1000);
        assert_eq!(advances_of(&face), [600.0, 300.0]);
        assert_eq!(outline(&face, 0), whole);
        assert_eq!(outline(&face, 1), mapped(|x, y| [x / 2.0, y / 2.0]));
        assert_eq!(face.face().cids().unwrap().registry, b"Adobe");
    }

    #[test]
    fn tables_that_share_their_bytes_make_no_larger_font() {
        // 1.000 tables of the same 2.000 bytes.
        let table = boxes(vec![]).write();
        let mut data = OTTO.to_be_bytes().to_vec();
        data.extend(1001u16.to_be_bytes());
        data.extend([0; 6]);
        let start = 12 + 16 * 1001u32;
        let mut record = |tag: [u8; 4], length: usize| {
            data.extend(tag);
            data.extend(
                [0, start, length as u32]
                    .map(u32::to_be_bytes)
                    .as_flattened(),
            );
        };
        record(*b"CFF ", table.len());
        (0..1000u32).for_each(|tag| record((tag + 0x7000_0000).to_be_bytes(), 2000));
        data.extend(table);
        data.resize(start as usize + 2000, 0);
        let directory = Directory::parse(&data, 0).unwrap();
        assert_eq!(directory.records(&data).len(), usize::from(MAX_TABLES));
        let completed = complete(&data, &directory).unwrap().unwrap();
        let directory = 12 + 16 * (usize::from(MAX_TABLES) + 4);
        assert!(completed.data.len() < data.len() + 200 + directory);
    }

    #[test]
    fn completes_an_sfnt_with_what_it_lacks() {
        // A `head` of 500 units, whose word counts before FontMatrix's.
        let mut head = vec![0; 54];
        head[18..20].copy_from_slice(&500u16.to_be_bytes());
        let table = boxes(entry(&[0.0005, 0.0, 0.0, 0.0005, 0.0, 0.0], MATRIX)).write();
        let mut cmap = vec![0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 12, 0, 0, 1, 6, 0, 0];
        cmap.extend([0; 256]);
        cmap[18 + 65] = 2;
        let tables = [(b"CFF ", table), (b"cmap", cmap), (b"head", head)];
        let face = open(sfnt(OTTO, &tables));
        assert_eq!(face.metrics().units_per_em, 500);
        assert_eq!(
            (face.metrics().ascender, face.metrics().descender),
            (400.0, -100.0)
        );
        assert_eq!(advances_of(&face), [600.0, 600.0, 450.0]);
        assert_eq!(outline(&face, 1), mapped(|x, y| [x, y]));
        assert_eq!(face.glyph('A'), Some(2));
        // With `CFF ` and `cmap` alone, all PDF asks for.
        let face = open(sfnt(OTTO, &tables[..2]));
        assert_eq!(face.metrics().units_per_em, 2000);
        assert_eq!(face.glyph('A'), Some(2));
        // An `hhea` without its `hmtx` is written anew with it.
        let hhea = (b"hhea", vec![0; 36]);
        let face = open(sfnt(OTTO, &[tables[0].clone(), hhea]));
        assert_eq!(face.metrics().ascender, 1600.0);
        assert_eq!(advances_of(&face), [600.0, 600.0, 450.0]);
        // Nothing stands in for the tables of other fonts.
        let glyf = [(b"glyf", vec![0; 4]), (b"loca", vec![0; 4])];
        assert!(Face::parse(sfnt(0x0001_0000, &glyf).into(), 0).is_err());
    }

    #[test]
    fn widths_past_the_work_limit_are_the_default() {
        // Each glyph calls a subroutine that adds 1 to 0 as often as fits
        // before the width.
        let mut long = n(0);
        long.extend([n(1), vec![12, 10]].concat().repeat(99_990));
        long.push(14);
        let work = 2 + 1 + 2 * 99_990 + 1;
        let count = MAX_WORK as usize / work + 2;
        let fields = [int(600), vec![20], int(500), vec![21]].concat();
        let table = cff1_private(
            &vec![[n(-107), vec![10]].concat(); count],
            &[],
            &[long],
            &fields,
        );
        let Lacking { tables, .. } = lacking(
            |tag| (tag == CFF).then_some(table.as_slice()),
            &mut Work::new(MAX_WORK),
        )
        .unwrap()
        .unwrap();
        let hmtx = tables
            .iter()
            .find(|(t, _)| *t == HMTX)
            .unwrap()
            .1
            .as_slice();
        let advances: Vec<u16> = hmtx
            .as_chunks::<4>()
            .0
            .iter()
            .map(|entry| u16::from_be_bytes([entry[0], entry[1]]))
            .collect();
        let read = advances.iter().filter(|&&advance| advance != 600).count();
        assert_eq!(read, count - 2);
        assert_eq!(advances.last(), Some(&600));
    }
}

//! Converting fonts from TrueType's outlines, quadratic ones in `glyf`, to
//! the cubic ones of CFF.
//!
//! [`convert`] draws every glyph with FæType's own decoders, at the default
//! location and in each region of its variations, and writes the outlines
//! anew with the tables that belong to them. Glyphs keep their numbers, so
//! that every other table is carried over as it is. What the other kind of
//! font cannot hold is left out, and [`Converted::losses`] says so.
//!
//! A quadratic curve is a cubic one exactly, but for its points, which move to
//! the nearest font unit, or a finer grid in a font of fewer than 1.000 units
//! per em. A font with `fvar` gets `CFF2`, any other `CFF `. Instructions are
//! not kept, as they say nothing to CFF.

mod cff;
mod charstrings;
mod named_points;
mod shape;
mod variations;

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;

use crate::compress::Limits;
use crate::container::{self, Sfnt};
use crate::tables::glyph_names;
use crate::tables::{Error, Result, Tag, name, round, u16_at};
use charstrings::{Charstrings, Drawing};
use shape::Glyphs;
use variations::Store;

/// A kind of outlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outlines {
    /// `glyf`, with quadratic curves: a file named `.ttf`.
    TrueType,
    /// `CFF ` or `CFF2`, with cubic curves: a file named `.otf`.
    Cff,
}

/// A converted font.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Converted {
    /// The font file: an sfnt, or a collection for one.
    pub data: Vec<u8>,
    /// What it does not hold as the font it came from did.
    pub losses: Vec<Loss>,
}

/// Something that a conversion changed or left out, which its [`Display`]
/// form says in full.
///
/// [`Display`]: fmt::Display
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// Instructions.
    Hints,
    /// Names of the glyphs.
    Names,
    /// Places given by the number of a point on an outline: those of the text
    /// cursor within ligatures, and in Apple's tables also of baselines, optical
    /// bounds, and marks.
    Points,
    /// A signature over the file.
    Signature,
    /// So many glyphs whose contours overlap, in a `CFF ` table.
    Overlaps(usize),
    /// So many glyphs that are blank, as they could not be read or do not fit.
    Blank(usize),
    /// So many glyphs whose variations do not fit.
    Still(usize),
}

impl fmt::Display for Loss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Loss::Hints => write!(
                f,
                "hinting is left out: it only fits the other kind of outlines"
            ),
            Loss::Names => write!(f, "glyph names are left out"),
            Loss::Points => write!(
                f,
                "positions tied to points of the outlines are left out, such as the cursor's \
                 within ligatures"
            ),
            Loss::Signature => write!(f, "the digital signature is left out"),
            Loss::Overlaps(count) => write!(
                f,
                "glyphs with overlapping contours, which some programs draw with holes: {count}"
            ),
            Loss::Blank(count) => {
                write!(
                    f,
                    "glyphs that are blank, as they could not be converted: {count}"
                )
            }
            Loss::Still(count) => write!(f, "glyphs that no longer vary: {count}"),
        }
    }
}

const HEAD: Tag = Tag::new(b"head");
const HHEA: Tag = Tag::new(b"hhea");
const HMTX: Tag = Tag::new(b"hmtx");
const VHEA: Tag = Tag::new(b"vhea");
const VMTX: Tag = Tag::new(b"vmtx");
const MAXP: Tag = Tag::new(b"maxp");
const POST: Tag = Tag::new(b"post");
const VORG: Tag = Tag::new(b"VORG");
const HVAR: Tag = Tag::new(b"HVAR");
const VVAR: Tag = Tag::new(b"VVAR");
const DSIG: Tag = Tag::new(b"DSIG");
const GASP: Tag = Tag::new(b"gasp");
const GLYF: Tag = Tag::new(b"glyf");
const LOCA: Tag = Tag::new(b"loca");
const GVAR: Tag = Tag::new(b"gvar");
const CFF: Tag = Tag::new(b"CFF ");
const CFF2: Tag = Tag::new(b"CFF2");

/// The tables outlines are read from, or written with them, beside `head`.
const OUTLINES: [Tag; 14] = [
    HHEA, HMTX, VHEA, VMTX, MAXP, POST, VORG, HVAR, VVAR, GLYF, LOCA, GVAR, CFF, CFF2,
];

/// The tables of TrueType's instructions.
const INSTRUCTIONS: [Tag; 2] = [Tag::new(b"cvt "), Tag::new(b"fpgm")];

/// Those, and what goes with them.
const HINTS: [Tag; 8] = [
    INSTRUCTIONS[0],
    INSTRUCTIONS[1],
    Tag::new(b"prep"),
    Tag::new(b"cvar"),
    Tag::new(b"hdmx"),
    Tag::new(b"VDMX"),
    Tag::new(b"LTSH"),
    GASP,
];

/// The most tables that the faces of a collection have together.
const MAX_TABLES: usize = 1 << 16;

/// The work a conversion may spend on outlines, in units of the decoders'
/// ([`crate::outline::Work`]), for any file and for each of its bytes, and at
/// most: ten times what the heaviest font at hand takes, NotoSerifCJK with
/// 405.512.681 for 26 MB, so that a collection of its weights converts too.
const WORK: [u64; 3] = [1 << 28, 1 << 8, 1 << 32];

const OPENTYPE: u32 = u32::from_be_bytes(*b"OTTO");

/// The outlines of a face in the other kind: its sfnt version, each table
/// that takes the place of the one it had, or `None` for one left out, and the
/// 16-bit fields of `head` that change, each by its offset.
struct Outlined {
    version: u32,
    tables: Vec<(Tag, Option<Vec<u8>>)>,
    head: Vec<(usize, u16)>,
}

/// The font file `data`, of any [format](container::Format), with outlines of
/// the kind `to`, uncompressed. A face that has them already is as it was, and
/// one without any is an error, as is a file that cannot be read, or that
/// passes the limits of a decoded font or of the work of reading one. Faces of
/// a collection that share their outlines share them again, but those of a
/// WOFF2 collection, which are read one by one. O(n + w) for the n bytes of
/// the file, decoded, and of the new one, and the w work of drawing each glyph
/// in each region of its variations.
pub fn convert(data: &[u8], to: Outlines) -> Result<Converted> {
    let mut opened = Vec::new();
    let (mut decoded, mut tables) = (0, 0);
    for index in 0..container::faces(data)? {
        let face = container::open(data, index)?;
        if let Cow::Owned(data) = &face.data {
            decoded += data.len() as u64;
        }
        tables += usize::from(u16_at(&face.data, face.offset + 4)?);
        if decoded > Limits::MAX_FONT || tables > MAX_TABLES {
            return Err(Error::Limit("faces of a collection"));
        }
        opened.push(face);
    }
    let faces: Vec<Sfnt> = (opened.iter())
        .map(|face| Sfnt::read(&face.data, face.offset))
        .collect::<Result<_>>()?;
    let [base, each, most] = WORK;
    let mut work = most.min(base + each * (data.len() as u64 + decoded));
    let mut made = 0;
    // The faces' outlines, by the places of the tables they are read from, and
    // by the units per em, the bounds, and the format of `loca` from `head`.
    let mut outlined = Vec::new();
    let mut losses = Vec::new();
    let mut places = HashMap::new();
    let mut which = Vec::with_capacity(faces.len());
    for face in &faces {
        let table = |tag: Tag| face.tables.get(&tag).map(|table| &raw const **table);
        let head = face.tables.get(&HEAD);
        let fields = [18..20, 36..44, 50..52].map(|field| head.and_then(|head| head.get(field)));
        let key = (OUTLINES.map(table), fields);
        let at = match places.get(&key) {
            Some(&at) => at,
            None => {
                let new = outlines(face, to, &mut work, &mut losses)?;
                let tables = new.iter().flat_map(|new| &new.tables);
                let sizes = tables.map(|(_, table)| table.as_ref().map_or(0, Vec::len));
                made += sizes.sum::<usize>();
                within(made)?;
                outlined.push(new);
                places.insert(key, outlined.len() - 1);
                outlined.len() - 1
            }
        };
        which.push(at);
    }
    let mut converted = Vec::with_capacity(faces.len());
    for (mut face, at) in faces.into_iter().zip(which) {
        if let Some(outlined) = &outlined[at] {
            replace(&mut face, outlined, &mut losses)?;
        }
        converted.push(face);
    }
    Ok(Converted {
        data: container::write(&converted)?,
        losses,
    })
}

/// Gives `face` its new outlines, takes out what only the old ones had use
/// for, and adds what that loses to `losses`. O(b) for the b bytes of the
/// tables changed in part.
fn replace<'a>(face: &mut Sfnt<'a>, outlined: &'a Outlined, losses: &mut Vec<Loss>) -> Result<()> {
    face.version = outlined.version;
    if face.version == OPENTYPE {
        for tag in HINTS {
            if face.tables.remove(&tag).is_some() && INSTRUCTIONS.contains(&tag) {
                lose(losses, Loss::Hints);
            }
        }
    }
    for (tag, table) in &outlined.tables {
        match table {
            Some(table) => face.tables.insert(*tag, Cow::Borrowed(&**table)),
            None => face.tables.remove(tag),
        };
    }
    // Without instructions the advances depend neither on them (bit 4) nor on
    // the size (bit 2).
    let head = &face.tables[&HEAD];
    let flags = u16_at(head, 16)? & !(1 << 2 | 1 << 4);
    let mut fields = outlined.head.clone();
    fields.push((16, flags));
    let head = patched(head, &fields);
    face.tables.insert(HEAD, Cow::Owned(head));
    if let Some(signature) = face.tables.remove(&DSIG)
        && u16_at(&signature, 4).is_ok_and(|count| count > 0)
    {
        lose(losses, Loss::Signature);
    }
    if named_points::forget(face) {
        lose(losses, Loss::Points);
    }
    Ok(())
}

/// Adds `loss` to `losses`, or its count to that of one of its kind. O(l) for
/// l losses.
fn lose(losses: &mut Vec<Loss>, loss: Loss) {
    use Loss::{Blank, Overlaps, Still};
    if let Blank(0) | Overlaps(0) | Still(0) = loss {
        return;
    }
    for other in losses.iter_mut() {
        match (other, loss) {
            (Blank(a), Blank(b)) | (Overlaps(a), Overlaps(b)) | (Still(a), Still(b)) => {
                *a += b;
                return;
            }
            (other, loss) if *other == loss => return,
            _ => {}
        }
    }
    losses.push(loss);
}

/// The outlines of `face` in the kind `to`, `None` where it has them, for
/// which it takes from `work`, and what that loses in `losses`. O(as for
/// [`convert`]).
fn outlines(
    face: &Sfnt,
    to: Outlines,
    work: &mut u64,
    losses: &mut Vec<Loss>,
) -> Result<Option<Outlined>> {
    let has = |tag| face.tables.contains_key(&tag);
    let [glyf, cff] = [has(GLYF), has(CFF) || has(CFF2)];
    Ok(Some(match to {
        Outlines::Cff if cff => return Ok(None),
        Outlines::TrueType if glyf => return Ok(None),
        Outlines::Cff if glyf => to_cff(face, work, losses)?,
        Outlines::TrueType if cff => {
            return Err(Error::Unsupported("CFF outlines as TrueType's"));
        }
        _ => return Err(Error::Unsupported("a font without outlines")),
    }))
}

/// Fails where a table being made is `size` bytes long and passes the limit
/// of a font. O(1).
fn within(size: usize) -> Result<()> {
    if size as u64 > Limits::MAX_FONT {
        return Err(Error::Limit("font file size"));
    }
    Ok(())
}

/// `table` with the two bytes at each of `fields` replaced, those past its end
/// left out. O(b) for its b bytes.
fn patched(table: &[u8], fields: &[(usize, u16)]) -> Vec<u8> {
    let mut table = table.to_vec();
    for &(at, value) in fields {
        if let Some(field) = table.get_mut(at..at + 2) {
            field.copy_from_slice(&value.to_be_bytes());
        }
    }
    table
}

/// The first 32 bytes of `face`'s `post`, or zeros, with `version`.
fn post_header(face: &Sfnt, version: u32) -> Vec<u8> {
    let mut post = face
        .tables
        .get(&POST)
        .map_or(Vec::new(), |post| post.to_vec());
    post.resize(32, 0);
    post[..4].copy_from_slice(&version.to_be_bytes());
    post
}

/// The PostScript name of `face`, of the characters and the length that a
/// `CFF ` may have. O(n) for `name`'s n bytes.
fn postscript_name(face: &Sfnt) -> Vec<u8> {
    let table = face.tables.get(&Tag::new(b"name"));
    let name = table.and_then(|table| name::name(table, 6).ok()?);
    let mut name = name.unwrap_or_default().into_bytes();
    name.retain(|byte| (b'!'..=b'~').contains(byte) && !b"[](){}<>/%".contains(byte));
    name.truncate(63);
    if name.is_empty() {
        name.extend(b"Untitled");
    }
    name
}

/// The outlines of `face`, which has `glyf`, as CFF. O(as for [`convert`]).
fn to_cff(face: &Sfnt, work: &mut u64, losses: &mut Vec<Loss>) -> Result<Outlined> {
    let mut glyphs = Glyphs::new(face, false, work)?;
    let (count, units) = (glyphs.count, glyphs.units_per_em);
    let variable = glyphs.axes > 0;
    let vertical = glyphs.vmtx.is_some();
    // A thousandth of an em or finer.
    let grid = (0..).find(|grid| u32::from(units) << grid >= 1000);
    let grid = grid.expect("a power of two that takes any number past 1.000");
    let hmtx = glyphs.hmtx;
    let widths = cff::widths((0..count).map(|glyph| hmtx.advance(glyph)));
    let mut charstrings = Charstrings::default();
    let (mut store, mut metrics) = (Store::default(), [Store::default(), Store::default()]);
    let mut rows: [Vec<u32>; 3] = std::array::from_fn(|_| Vec::new());
    let mut origins = Vec::new();
    let (mut blank, mut overlaps, mut still) = (0, 0, 0);
    for glyph in 0..count {
        let shape = glyphs.shape(glyph)?;
        let drawing = shape.as_ref().and_then(|shape| Drawing::new(shape, grid));
        blank += usize::from(drawing.is_none());
        let vsindex = match &drawing {
            Some(drawing) if !drawing.regions.is_empty() => store.data(&drawing.regions)?,
            _ => 0,
        };
        let width = if variable {
            None
        } else {
            if let Some(shape) = shape {
                overlaps += usize::from(glyphs.overlaps(&shape)?);
            }
            let [default, nominal] = widths;
            let advance = hmtx.advance(glyph);
            let more = i32::from(advance) - i32::from(nominal);
            Some((advance != default).then(|| more.clamp(i16::MIN.into(), i16::MAX.into())))
        };
        still += usize::from(charstrings.push(drawing.as_ref(), width, vsindex));
        within(charstrings.bytes())?;
        if variable || vertical {
            let placement = glyphs.placement(glyph)?;
            origins.push(placement.origin.map_or(0, |y| round(y) as i16));
            for (place, rows) in rows.iter_mut().enumerate() {
                let deltas: Vec<(u16, i32)> = (placement.moves.iter())
                    .map(|(region, by)| (*region, round(by[place]) as i32))
                    .collect();
                rows.push(metrics[usize::from(place > 0)].row(&deltas)?);
            }
        }
    }
    lose(losses, Loss::Blank(blank));
    lose(losses, Loss::Overlaps(overlaps));
    lose(losses, Loss::Still(still));
    let mut tables = [GLYF, LOCA, GVAR, VORG].map(|tag| (tag, None)).to_vec();
    let mut add = |tag, table| tables.push((tag, Some(table)));
    if variable {
        let (regions, axes) = (&glyphs.regions, glyphs.axes);
        add(CFF2, cff::cff2(charstrings, units, &store, regions, axes)?);
        let [advances, origins, heights] = rows;
        if !face.tables.contains_key(&HVAR) {
            add(HVAR, metrics[0].metrics([advances], regions, axes));
        }
        if vertical {
            add(VVAR, metrics[1].metrics([heights, origins], regions, axes));
        }
    } else {
        let post = face.tables.get(&POST);
        let names = post.and_then(|post| glyph_names::post(post, count));
        let fields = cff::Fields {
            units_per_em: units,
            bounds: glyphs.bounds,
            name: postscript_name(face),
            names: names.map(|names| cff::charset_names(&names, count)),
            widths,
        };
        let (table, named) = cff::cff(charstrings, &fields);
        if fields.names.is_some() && !named {
            lose(losses, Loss::Names);
        }
        add(CFF, table);
        add(POST, post_header(face, 0x0003_0000));
    }
    if vertical {
        add(VORG, vorg(&origins));
    }
    let [high, low] = count.to_be_bytes();
    add(MAXP, vec![0, 0, 0x50, 0, high, low]);
    Ok(Outlined {
        version: OPENTYPE,
        tables,
        head: vec![(50, 0)],
    })
}

/// `VORG` of glyphs whose vertical origins lie at `origins`: the most
/// frequent one, the least of several, and the others. O(g log g) for g
/// glyphs.
fn vorg(origins: &[i16]) -> Vec<u8> {
    let mut sorted = origins.to_vec();
    sorted.sort_unstable();
    let most = sorted
        .chunk_by(|a, b| a == b)
        .rev()
        .max_by_key(|run| run.len());
    let default = most.map_or(0, |run| run[0]);
    let others: Vec<(i16, u16)> = (origins.iter().copied().zip(0..))
        .filter(|&(origin, _)| origin != default)
        .collect();
    let mut out = vec![0, 1, 0, 0];
    out.extend(default.to_be_bytes());
    out.extend((others.len() as u16).to_be_bytes());
    for (origin, glyph) in others {
        out.extend(glyph.to_be_bytes());
        out.extend(origin.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::glyf::tests::{composite, simple_glyph};

    const REGULAR: &[u8] = include_bytes!("../tests/fonts/ComicNeue-Regular.ttf");
    const BOLD: &[u8] = include_bytes!("../tests/fonts/ComicNeue-Bold.ttf");

    /// The faces of `data`.
    fn read(data: &[u8]) -> Vec<Sfnt<'_>> {
        (0..container::faces(data).unwrap())
            .map(|index| {
                let offset = container::open(data, index).unwrap().offset;
                Sfnt::read(data, offset).unwrap()
            })
            .collect()
    }

    #[test]
    fn a_font_gets_the_outlines_and_keeps_the_rest() {
        let there = convert(REGULAR, Outlines::Cff).unwrap();
        let face = &read(&there.data)[0];
        assert_eq!(face.version, OPENTYPE);
        assert!(face.tables.contains_key(&CFF) && !face.tables.contains_key(&GLYF));
        let before = &read(REGULAR)[0];
        for tag in [b"GPOS", b"cmap", b"name", b"OS/2"].map(Tag::new) {
            assert_eq!(face.tables[&tag], before.tables[&tag]);
        }
        assert_eq!(face.tables[&HMTX], before.tables[&HMTX]);
    }

    #[test]
    fn a_font_of_the_kind_stays_as_it_is() {
        let same = convert(REGULAR, Outlines::TrueType).unwrap();
        assert_eq!(same.losses, []);
        let again = container::write(&read(REGULAR)).unwrap();
        assert!(same.data == again);
    }

    #[test]
    fn a_font_without_outlines_is_refused() {
        let mut face = read(REGULAR).remove(0);
        face.tables.remove(&GLYF);
        let data = container::write(&[face]).unwrap();
        for to in [Outlines::TrueType, Outlines::Cff] {
            let refused = Error::Unsupported("a font without outlines");
            assert_eq!(convert(&data, to), Err(refused));
        }
    }

    #[test]
    fn a_font_without_glyphs_is_refused() {
        let mut face = read(REGULAR).remove(0);
        let maxp = patched(&face.tables[&MAXP], &[(4, 0)]);
        face.tables.insert(MAXP, Cow::Owned(maxp));
        let data = container::write(&[face]).unwrap();
        let refused = Error::Malformed("no glyphs");
        assert_eq!(convert(&data, Outlines::Cff), Err(refused));
    }

    /// A font of `glyphs`, whose `maxp` counts two more than `loca` has.
    fn cut_short(glyphs: &[Vec<u8>]) -> Vec<u8> {
        let mut face = read(REGULAR).remove(0);
        let mut offsets = vec![0];
        for glyph in glyphs {
            offsets.push(offsets[offsets.len() - 1] + glyph.len() as u32);
        }
        let (loca, _) = crate::tables::glyf::loca(&offsets, true);
        let head = patched(&face.tables[&HEAD], &[(50, 1)]);
        let maxp = patched(&face.tables[&MAXP], &[(4, glyphs.len() as u16 + 2)]);
        for (tag, table) in [
            (GLYF, glyphs.concat()),
            (LOCA, loca),
            (HEAD, head),
            (MAXP, maxp),
        ] {
            face.tables.insert(tag, Cow::Owned(table));
        }
        container::write(&[face]).unwrap()
    }

    #[test]
    fn a_font_that_needs_its_bytecode_is_refused() {
        let square = [(0, 0), (0, 100), (100, 100), (100, 0)].map(|(x, y)| (x, y, true));
        let stroke = simple_glyph(&[square.to_vec()], false);
        // At a place by numbers (0x0002), with a program (0x0100).
        let placed = |y| composite(&[(0, 0x0102, [0, y], vec![])]);
        let font = |y| convert(&cut_short(&[stroke.clone(), placed(y)]), Outlines::Cff);
        let refused = Error::Unsupported("a font that needs its bytecode");
        assert_eq!(font(-500), Err(refused));
        let whole = font(0).unwrap();
        let maxp = &read(&whole.data)[0].tables[&MAXP];
        assert_eq!(u16_at(maxp, 4), Ok(2), "the glyphs that loca has");
    }

    #[test]
    fn faces_that_share_their_outlines_share_them_again() {
        let [regular, bold] = [REGULAR, BOLD].map(|data| read(data).remove(0));
        let mut renamed = regular.clone();
        let name = Tag::new(b"name");
        renamed.tables.insert(name, bold.tables[&name].clone());
        let alone = [&regular, &bold].map(|face| {
            let data = container::write(std::slice::from_ref(face)).unwrap();
            convert(&data, Outlines::Cff).unwrap().data.len()
        });
        let collection = container::write(&[regular, renamed, bold]).unwrap();
        let collection = convert(&collection, Outlines::Cff).unwrap();
        let faces = read(&collection.data);
        let at = |face: &Sfnt| &raw const *face.tables[&CFF];
        assert_eq!(at(&faces[0]), at(&faces[1]));
        assert_ne!(at(&faces[0]), at(&faces[2]));
        let names = faces[0].tables[&name].len() + faces[1].tables[&name].len();
        assert!(collection.data.len() < alone[0] + alone[1] + names);
    }

    #[test]
    fn losses_of_one_kind_add_up() {
        let mut losses = Vec::new();
        for loss in [
            Loss::Blank(2),
            Loss::Hints,
            Loss::Still(0),
            Loss::Blank(3),
            Loss::Hints,
        ] {
            lose(&mut losses, loss);
        }
        assert_eq!(losses, [Loss::Blank(5), Loss::Hints]);
        assert!(losses[0].to_string().ends_with(": 5"));
    }
}

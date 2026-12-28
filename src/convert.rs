//! Converting fonts between their two kinds of outlines: TrueType's
//! quadratic ones in `glyf`, and the cubic ones of CFF.
//!
//! [`convert`] draws every glyph with FæType's own decoders, once for the
//! default location and all regions of its variations, and writes the outlines
//! anew with the tables that belong to them. Glyphs keep their numbers, so
//! that every other table is carried over as it is. What the other kind of
//! font cannot hold is left out, and [`Converted::losses`] says so.
//!
//! - **To CFF**, quadratic curves that follow each other become one cubic one
//!   where, with its points on the grid, it stays within half a thousandth of
//!   an em of them (or 0,707 of a grid step where that is more, so within
//!   0,707/1.000 em in all) under one time map for every peak; any other
//!   quadratic curve becomes a cubic one exactly. A font with `fvar` gets
//!   `CFF2`, any other `CFF `.
//! - **To TrueType**, a cubic curve becomes quadratic ones that lie within half
//!   a thousandth of an em of it, or within half a font unit where that is more.
//!
//! Then their points move to the nearest font unit, or, in CFF, to a finer grid
//! in a font of fewer than 1.000 units per em. That bound holds at every peak
//! and wherever regions combine without negative shares; at a corner of several
//! axes that has no region of its own, shares are negative and rounding errors
//! can add up further.
//!
//! Neither keeps instructions or stem hints: those of the one say nothing to
//! the other.

mod cff;
mod charstrings;
mod composites;
mod cubics;
mod layers;
mod named_points;
mod quadratics;
mod shape;
mod subroutines;
mod truetype;
mod variations;

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;

use crate::compress::Limits;
use crate::container::cff::{Lacking, lacking};
use crate::container::{self, Sfnt};
use crate::outline::{MAX_WORK, Work};
use crate::paint::Affine;
use crate::tables::cff::Cff;
use crate::tables::glyf::{self, Packed};
use crate::tables::glyph_names::{self, MACINTOSH};
use crate::tables::{Error, Result, Tag, layout, name, round, u16_at, u32_at, var};
use charstrings::Charstrings;
use composites::Composites;
use shape::{Glyphs, charge};
use truetype::{Contours, Known, Moves, Variations};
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
    /// Instructions, or stem hints and alignment zones.
    Hints,
    /// Curves drawn anew, cubic ones as quadratic ones or these as those.
    Curves,
    /// Names of the glyphs.
    Names,
    /// The numbers of the glyphs in a character collection.
    Cids,
    /// Places given by the number of a point on an outline: those of the text
    /// cursor within ligatures, and in Apple's tables also of baselines, optical
    /// bounds, and marks. Of these tables, kerning that varies with the outlines
    /// too.
    Points,
    /// Glyphs that a `VARC` table makes of others, each at a place of its own in
    /// the design space, where not all of these are as they were.
    Parts,
    /// Kerning, for the programs that read a `kern` table only beside
    /// TrueType's outlines, as OpenType has it. The table stays.
    Kerning,
    /// A signature over the file.
    Signature,
    /// What a WOFF file has beside its font: metadata, or private data.
    Metadata,
    /// So many glyphs whose contours overlap, in a `CFF ` table.
    Overlaps(usize),
    /// So many glyphs that are blank, as they could not be read or do not fit.
    Blank(usize),
    /// So many glyphs whose variations do not fit, all or those along some of
    /// the axes.
    Still(usize),
}

impl fmt::Display for Loss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Loss::Hints => write!(
                f,
                "hinting is left out: it only fits the outlines as they were"
            ),
            Loss::Curves => write!(
                f,
                "curves are redrawn, and move by about 1/1000 of the font size at most"
            ),
            Loss::Names => write!(f, "glyph names are left out"),
            Loss::Cids => write!(f, "character collection numbers (CIDs) are left out"),
            Loss::Points => write!(
                f,
                "positions tied to the old outlines are left out, such as the cursor's within \
                 ligatures"
            ),
            Loss::Parts => write!(f, "glyphs made of parts that vary are left out"),
            Loss::Kerning => write!(
                f,
                "letters are no longer kerned in browsers and some other programs, which ignore \
                 the old `kern` table in a font of this kind"
            ),
            Loss::Signature => write!(f, "the digital signature is left out"),
            Loss::Metadata => write!(
                f,
                "the notes in the web font file are left out, such as who made it and its licence"
            ),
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
            Loss::Still(count) => write!(
                f,
                "glyphs that no longer change along at least one axis, such as the weight: {count}"
            ),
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
const VARC: Tag = Tag::new(b"VARC");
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

/// How far an outline may lie from the one it was, in em, before its points move
/// to the font's grid: half of the unit that most fonts with cubic curves are
/// drawn on, which rounding to that unit moves a point by as well. That is 0,1 px
/// at 200 px per em, and 0,008 px at 16.
const TOLERANCE: f64 = 0.5 / 1000.0;

/// The most tables that the faces of a collection have together.
const MAX_TABLES: usize = 1 << 16;

/// The work a conversion may spend on outlines, in units of the decoders'
/// ([`crate::outline::Work`]), for any file and for each of its bytes, and at
/// most. A variable font that repeats a few components takes more than its size
/// says: Handjet 554 million for 0,3 MB, 48 % of its share. The most is
/// 17 times what a font of many glyphs takes, NotoSerifCJK-Bold with
/// 251 million for 27 MB, so that a collection of its weights converts too.
const WORK: [u64; 3] = [1 << 30, 1 << 8, 1 << 32];

const TRUETYPE: u32 = 0x0001_0000;
const OPENTYPE: u32 = u32::from_be_bytes(*b"OTTO");

/// The outlines of a face in the other kind: its sfnt version, each table
/// that takes the place of the one it had, or `None` for one left out, the
/// 16-bit fields of `head` that change, each by its offset, and whether a glyph
/// lost its outline or its variations.
struct Outlined {
    version: u32,
    tables: Vec<(Tag, Option<Vec<u8>>)>,
    head: Vec<(usize, u16)>,
    lost: bool,
}

/// The font file `data`, of any [format](container::Format), with outlines of
/// the kind `to`, uncompressed. A face that has them already is as it was, and
/// one without any is an error, as is a file that cannot be read, or that
/// passes the limits of a decoded font or of the work of reading one. A CFF
/// font gets the tables it lacks, as [`crate::face::Face`] has them. Of a face
/// with both kinds, the one that FæType draws is what counts. Faces of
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
    let [base, each, most] = WORK;
    let mut work = most.min(base + each * (data.len() as u64 + decoded));
    let mut made = 0;
    let mut faces = Vec::with_capacity(opened.len());
    let mut losses = Vec::new();
    if signed(data, opened.len()) {
        lose(&mut losses, Loss::Signature);
    }
    if annotated(data) {
        lose(&mut losses, Loss::Metadata);
    }
    for face in &opened {
        let mut face = Sfnt::read(&face.data, face.offset)?;
        let matrices = complete(&mut face, &mut made, &mut work)?;
        keep_drawn(&mut face);
        if let Some(signature) = face.tables.remove(&DSIG)
            && u16_at(&signature, 4).is_ok_and(|count| count > 0)
        {
            lose(&mut losses, Loss::Signature);
        }
        faces.push((face, matrices));
    }
    // The faces' outlines, by the places of the tables they are read from, and
    // by the units per em, the bounds, and the format of `loca` from `head`.
    let mut outlined = Vec::new();
    let mut places = HashMap::new();
    let mut which = Vec::with_capacity(faces.len());
    for (face, matrices) in &faces {
        let table = |tag: Tag| face.tables.get(&tag).map(|table| &raw const **table);
        let head = face.tables.get(&HEAD);
        let fields = [18..20, 36..44, 50..52].map(|field| head.and_then(|head| head.get(field)));
        let key = (OUTLINES.map(table), fields);
        let at = match places.get(&key) {
            Some(&at) => at,
            None => {
                let new = outlines(face, matrices, to, &mut work, &mut losses)?;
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
    for ((mut face, _), at) in faces.into_iter().zip(which) {
        if let Some(outlined) = &outlined[at] {
            replace(&mut face, outlined, &mut work, &mut losses)?;
            let own = face.tables.values().filter_map(|table| match table {
                Cow::Owned(table) => Some(table.len()),
                Cow::Borrowed(_) => None,
            });
            made += own.sum::<usize>();
            within(made)?;
        }
        converted.push(face);
    }
    Ok(Converted {
        data: container::write(&converted)?,
        losses,
    })
}

/// Whether the header of `data`, where it is a collection of `faces`, names a
/// signature over the file. O(1).
fn signed(data: &[u8], faces: usize) -> bool {
    let end = 12 + 4 * faces;
    data.starts_with(b"ttcf\0\x02") && data.get(end..end + 4) == Some(b"DSIG")
}

/// Whether `data` is a WOFF file with metadata or private data, by the lengths
/// of the two in its header. O(1).
fn annotated(data: &[u8]) -> bool {
    let lengths = match data.get(..4) {
        Some(b"wOFF") => [28, 40],
        Some(b"wOF2") => [32, 44],
        _ => return false,
    };
    (lengths.iter()).any(|&at| u32_at(data, at).is_ok_and(|length| length > 0))
}

/// Adds to `face` what a CFF font [lacks](lacking), its bytes to those `made`
/// so far, and returns what takes its charstrings to font units, nothing where
/// they are in them. It takes from `work` what the charstrings took, and a unit
/// for each byte, four for a glyph. O(as for [`lacking`]).
fn complete(face: &mut Sfnt, made: &mut usize, work: &mut u64) -> Result<Vec<Affine>> {
    let mut own = Work::new(MAX_WORK.min(*work));
    let table = |tag| face.tables.get(&tag).map(|table| &**table);
    let Some(Lacking { tables, matrices }) = lacking(table, &mut own)? else {
        return Ok(Vec::new());
    };
    let bytes = tables.iter().map(|(_, table)| table.len()).sum::<usize>();
    charge(work, own.spent + bytes as u64)?;
    *made += bytes;
    within(*made)?;
    let tables = tables.into_iter();
    (face.tables).extend(tables.map(|(tag, table)| (tag, Cow::Owned(table))));
    Ok(matrices)
}

/// Takes out of `face` the outlines that are not drawn, where it has both
/// kinds: those of CFF, as [`crate::face::Face`] has it, if `glyf` is whole.
/// O(1).
fn keep_drawn(face: &mut Sfnt) {
    let has = |tag| face.tables.contains_key(&tag);
    if !has(GLYF) || !(has(CFF) || has(CFF2)) {
        return;
    }
    let (version, others) = if has(LOCA) {
        (TRUETYPE, [CFF, CFF2, VORG])
    } else {
        (OPENTYPE, [GLYF, LOCA, GVAR])
    };
    face.version = version;
    for tag in others {
        face.tables.remove(&tag);
    }
}

/// Gives `face` its new outlines, takes out what only the old ones had use
/// for, for which it takes from `work`, and adds what that loses to `losses`.
/// O(as for [`named_points::forget`]).
fn replace<'a>(
    face: &mut Sfnt<'a>,
    outlined: &'a Outlined,
    work: &mut u64,
    losses: &mut Vec<Loss>,
) -> Result<()> {
    face.version = outlined.version;
    // A font with CFF outlines may hold them too, where nothing reads them.
    for tag in HINTS {
        if face.tables.remove(&tag).is_some() && INSTRUCTIONS.contains(&tag) {
            lose(losses, Loss::Hints);
        }
    }
    for (tag, table) in &outlined.tables {
        match table {
            Some(table) => face.tables.insert(*tag, Cow::Borrowed(&**table)),
            None => face.tables.remove(tag),
        };
    }
    // It names glyphs and axes alone, so it is right over any outlines that
    // draw and vary as they did.
    if outlined.lost && face.tables.remove(&VARC).is_some() {
        lose(losses, Loss::Parts);
    }
    // Without instructions the advances depend neither on them (bit 4) nor on
    // the size (bit 2).
    let head = &face.tables[&HEAD];
    let flags = u16_at(head, 16)? & !(1 << 2 | 1 << 4);
    let mut fields = outlined.head.clone();
    fields.push((16, flags));
    if face.version == TRUETYPE {
        // Every glyph's left bearing is at x = 0.
        fields.push((16, flags | 1 << 1));
    }
    let head = patched(head, &fields);
    face.tables.insert(HEAD, Cow::Owned(head));
    if named_points::forget(face, work)? {
        lose(losses, Loss::Points);
    }
    if face.version == OPENTYPE && kerned_by_kern(face) {
        lose(losses, Loss::Kerning);
    }
    Ok(())
}

/// Whether the kerning of `face` is in `kern` and not in `GPOS`. O(f) for the
/// f features of `GPOS`.
fn kerned_by_kern(face: &Sfnt) -> bool {
    let kern = Tag::new(b"kern");
    let gpos = face.tables.get(&Tag::new(b"GPOS"));
    let gpos = gpos.and_then(|gpos| layout::Table::parse(gpos).ok());
    let in_gpos = gpos.is_some_and(|gpos| {
        (0..gpos.feature_count()).any(|index| gpos.feature_tag(index) == Ok(kern))
    });
    !in_gpos && face.tables.contains_key(&kern)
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

/// The outlines of `face` in the kind `to`, for which it takes from `work`, and
/// what that loses in `losses`; `None` where it has them, with none of the
/// `matrices` that a CFF font with a `head` cannot have. O(as for
/// [`convert`]).
fn outlines(
    face: &Sfnt,
    matrices: &[Affine],
    to: Outlines,
    work: &mut u64,
    losses: &mut Vec<Loss>,
) -> Result<Option<Outlined>> {
    let has = |tag| face.tables.contains_key(&tag);
    let [glyf, cff] = [has(GLYF), has(CFF) || has(CFF2)];
    Ok(Some(match to {
        Outlines::Cff if cff && matrices.is_empty() => return Ok(None),
        Outlines::TrueType if glyf => return Ok(None),
        Outlines::Cff if glyf || cff => to_cff(face, matrices, work, losses)?,
        Outlines::TrueType if cff => to_truetype(face, matrices, work, losses)?,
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

/// The names of the `count` glyphs of `face`, those of its `CFF ` table or else
/// of its `post`, `None` where that has none. O(b) for names of b bytes.
fn names<'a>(face: &'a Sfnt, count: u16) -> Result<Option<Vec<&'a [u8]>>> {
    if let Some(cff) = face.tables.get(&CFF) {
        return Ok(Cff::parse(cff, false)?.glyph_names(cff));
    }
    let post = face.tables.get(&POST);
    Ok(post.and_then(|post| glyph_names::post(post, count)))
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

/// The outlines of `face`, which has `glyf`, or `CFF ` under `matrices`, as CFF
/// in font units. O(as for [`convert`]).
fn to_cff(
    face: &Sfnt,
    matrices: &[Affine],
    work: &mut u64,
    losses: &mut Vec<Loss>,
) -> Result<Outlined> {
    let cff = face.tables.contains_key(&CFF);
    let mut glyphs = Glyphs::new(face, cff, work)?;
    glyphs.matrices = matrices;
    let (count, units) = (glyphs.count, glyphs.units_per_em);
    let variable = glyphs.axes > 0;
    let vertical = glyphs.vmtx.is_some();
    // A thousandth of an em or finer.
    let grid = (0..).find(|grid| u32::from(units) << grid >= 1000);
    let grid = grid.expect("a power of two that takes any number past 1.000");
    let mut charstrings = Charstrings::new(grid, TOLERANCE * f64::from(units));
    let hmtx = glyphs.hmtx;
    let widths = cff::widths((0..count).map(|glyph| hmtx.advance(glyph)));
    let (mut store, mut metrics) = (Store::default(), [Store::default(), Store::default()]);
    let mut rows: [Vec<u32>; 3] = std::array::from_fn(|_| Vec::new());
    let mut origins = Vec::new();
    let (mut blank, mut overlaps, mut still, mut redrawn) = (0, 0, 0, false);
    for glyph in 0..count {
        let before = glyphs.still;
        let placement = glyphs.read(glyph)?;
        let width = if variable {
            None
        } else {
            overlaps += usize::from(glyphs.overlaps()?);
            let [default, nominal] = widths;
            let advance = hmtx.advance(glyph);
            let more = i32::from(advance) - i32::from(nominal);
            Some((advance != default).then(|| more.clamp(i16::MIN.into(), i16::MAX.into())))
        };
        // Of the variations that do not fit, those along one axis after another go.
        let mut held = glyphs.still > before;
        let anew = loop {
            let shape = glyphs.shape.as_ref();
            let vsindex = match shape {
                Some(shape) if !shape.regions.is_empty() => store.data(&shape.regions)?,
                _ => 0,
            };
            let mut spent = 0;
            let drawn = charstrings.push(shape, width, vsindex, &mut spent);
            glyphs.charge(spent)?;
            match drawn {
                Some(anew) => break anew,
                None if glyphs.varies() => glyphs.hold_an_axis()?,
                None => glyphs.shape = None,
            }
            held = true;
        };
        redrawn |= anew;
        blank += usize::from(glyphs.shape.is_none());
        still += usize::from(held && glyphs.shape.is_some());
        within(charstrings.bytes())?;
        if variable || vertical {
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
    if redrawn {
        lose(losses, Loss::Curves);
    }
    if glyphs.hinted {
        lose(losses, Loss::Hints);
    }
    lose(losses, Loss::Overlaps(overlaps));
    lose(losses, Loss::Still(still));
    let mut tables = [GLYF, LOCA, GVAR, VORG].map(|tag| (tag, None)).to_vec();
    let mut add = |tag, table| tables.push((tag, Some(table)));
    if variable {
        let (regions, axes) = (&glyphs.regions, glyphs.axes);
        add(CFF2, cff::cff2(charstrings, units, &store, regions, axes)?);
        let [advances, origins, heights] = rows;
        let own = face.tables.get(&HVAR);
        if !own.is_some_and(|own| var::Metrics::new(own).is_ok()) {
            add(HVAR, metrics[0].metrics([advances], regions, axes));
        }
        if vertical {
            add(VVAR, metrics[1].metrics([heights, origins], regions, axes));
        }
    } else {
        let names = names(face, count)?;
        if cff && names.is_none() {
            lose(losses, Loss::Cids);
        }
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
        // `VARC` has its parts vary in a font without axes as well.
        lost: blank + still > 0 || !variable && face.tables.contains_key(&GVAR),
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

/// A glyph in `hmtx` or `vmtx`: its advance, its bearing, and how far its
/// outline goes from there, `None` for one that draws nothing.
type Metric = (u16, i16, Option<i32>);

/// The `hmtx` or `vmtx` of `metrics`, and its `header`, `hhea` or `vhea`,
/// with the extremes of the bearings and the count of the long metrics. O(g)
/// for g glyphs.
fn metrics_tables(header: &[u8], metrics: &[Metric]) -> [Vec<u8>; 2] {
    let same = metrics
        .iter()
        .rev()
        .take_while(|metric| metric.0 == metrics[metrics.len() - 1].0);
    let long = metrics.len() - same.count().max(1) + 1;
    let mut table = Vec::with_capacity(4 * metrics.len());
    for (glyph, (advance, bearing, _)) in metrics.iter().enumerate() {
        if glyph < long {
            table.extend(advance.to_be_bytes());
        }
        table.extend(bearing.to_be_bytes());
    }
    let (mut first, mut last, mut extent) = (i32::MAX, i32::MAX, i32::MIN);
    for &(advance, bearing, length) in metrics {
        if let Some(length) = length {
            let end = i32::from(bearing) + length;
            first = first.min(bearing.into());
            last = last.min(i32::from(advance) - end);
            extent = extent.max(end);
        }
    }
    let extremes = if extent == i32::MIN {
        [0; 3]
    } else {
        [first, last, extent].map(|value| value.clamp(i16::MIN.into(), i16::MAX.into()) as i16)
    };
    let [first, last, extent] = extremes.map(|value| value as u16);
    let fields = [(12, first), (14, last), (16, extent), (34, long as u16)];
    [patched(header, &fields), table]
}

/// The outlines of `face`, which has `CFF ` or `CFF2`, as TrueType's. O(as
/// for [`convert`]).
fn to_truetype(
    face: &Sfnt,
    matrices: &[Affine],
    work: &mut u64,
    losses: &mut Vec<Loss>,
) -> Result<Outlined> {
    let mut glyphs = Glyphs::new(face, true, work)?;
    glyphs.matrices = matrices;
    let (count, axes) = (glyphs.count, glyphs.axes);
    // Half a unit where that is more, as rounding moves a point by as much.
    let tolerance = (TOLERANCE * f64::from(glyphs.units_per_em)).max(0.5);
    let (mut glyf, mut offsets) = (Vec::new(), vec![0]);
    let mut variations = Variations::default();
    let [mut horizontal, mut vertical]: [Vec<Metric>; 2] = Default::default();
    let mut bounds: Option<[i16; 4]> = None;
    let mut most = [0; 2];
    let (mut blank, mut redrawn) = (0, false);
    let mut still = vec![false; usize::from(count)];
    let mut packed = Packed::default();
    let mut composites = Composites::new(composites::ROOM);
    let mut known = Known::default();
    for glyph in 0..count {
        let before = glyphs.still;
        let placement = glyphs.read(glyph)?;
        let overlap = glyphs.overlaps()?;
        let (mut spent, mut held) = (0, glyphs.still > before);
        // As in `to_cff`.
        let contours = loop {
            let contours = glyphs.shape.as_ref().and_then(|shape| {
                let (contours, anew) = Contours::new(shape, tolerance, &mut known, &mut spent)?;
                contours.write(&mut glyf, overlap, &mut packed).ok()?;
                redrawn |= anew;
                Some(contours)
            });
            if contours.is_some() || !glyphs.varies() {
                break contours;
            }
            glyphs.charge(std::mem::take(&mut spent))?;
            glyphs.hold_an_axis()?;
            held = true;
        };
        blank += usize::from(contours.is_none());
        still[usize::from(glyph)] = held && contours.is_some();
        let contours = contours.unwrap_or_else(Contours::none);
        offsets.push(glyf.len() as u32);
        let own = contours.bounds();
        bounds = match (bounds, own) {
            (Some([a, b, c, d]), Some([e, f, g, h])) => {
                Some([a.min(e), b.min(f), c.max(g), d.max(h)])
            }
            (bounds, own) => bounds.or(own),
        };
        most = [0, 1].map(|of| most[of].max(contours.counts()[of]));
        let [x0, y0, x1, y1] = own.unwrap_or_default().map(i32::from);
        let length = |from, to| own.map(|_| to - from);
        horizontal.push((placement.advance, x0 as i16, length(x0, x1)));
        if let Some(vmtx) = &glyphs.vmtx {
            let bearing = match placement.origin {
                Some(origin) => (round(origin) as i32 - y1) as i16,
                None => vmtx.bearing(glyph),
            };
            vertical.push((vmtx.advance(glyph), bearing, length(y0, y1)));
        }
        let limit = f32::from(i16::MAX);
        let moves: Moves = (placement.moves.iter())
            .map(|(region, by)| (*region, by.map(|by| round(by.clamp(-limit, limit)) as i32)))
            .collect();
        if axes > 0 {
            let [count, _] = contours.counts();
            variations.push(count, contours.varied(), &moves, &mut spent);
        }
        composites.push(&contours, moves, overlap, &mut spent);
        glyphs.charge(spent)?;
        within(glyf.len() + variations.bytes())?;
    }
    drop(known);
    let mut spent = 0;
    let (parts, made_of) = composites.write(&mut glyf, &mut offsets, &mut variations, &mut spent);
    glyphs.charge(spent)?;
    lose(losses, Loss::Blank(blank));
    if redrawn {
        lose(losses, Loss::Curves);
    }
    if glyphs.hinted {
        lose(losses, Loss::Hints);
    }
    let mut tables = [CFF, CFF2, VORG].map(|tag| (tag, None)).to_vec();
    let mut add = |tag, table| tables.push((tag, Some(table)));
    let (loca, long) = glyf::loca(&offsets, false);
    add(GLYF, glyf);
    add(LOCA, loca);
    let still = if axes > 0 {
        let gvar = variations.write(&glyphs.regions, axes, &mut still, &made_of);
        add(GVAR, gvar);
        let count = still.into_iter().filter(|&held| held).count();
        lose(losses, Loss::Still(count));
        count
    } else {
        0
    };
    for (metrics, header, table) in [(horizontal, HHEA, HMTX), (vertical, VHEA, VMTX)] {
        if !metrics.is_empty() {
            let [first, second] = metrics_tables(&face.tables[&header], &metrics);
            add(header, first);
            add(table, second);
        }
    }
    // Of composites as of others, and one zone, as without instructions.
    let mut maxp = vec![0, 1, 0, 0];
    let [points, contours] = most;
    for value in [usize::from(count), points, contours, points, contours, 1] {
        maxp.extend((value as u16).to_be_bytes());
    }
    maxp.resize(28, 0);
    for value in [parts, 1.min(parts)] {
        maxp.extend((value as u16).to_be_bytes());
    }
    add(MAXP, maxp);
    // One range of every size: smoothing, in y as well, and no grid fitting.
    add(GASP, vec![0, 1, 0, 1, 0xff, 0xff, 0, 0x0a]);
    if face.tables.contains_key(&CFF) {
        match names(face, count)? {
            Some(names) => {
                let post = post(face, &names);
                if post.is_none() {
                    lose(losses, Loss::Names);
                }
                add(POST, post.unwrap_or_else(|| post_header(face, 0x0003_0000)));
            }
            None => lose(losses, Loss::Cids),
        }
    }
    let [x0, y0, x1, y1] = bounds.unwrap_or_default().map(|value| value as u16);
    let long = u16::from(long);
    let head = vec![(36, x0), (38, y0), (40, x1), (42, y1), (50, long)];
    Ok(Outlined {
        version: TRUETYPE,
        tables,
        head,
        lost: blank + still > 0 || axes == 0 && face.tables.contains_key(&CFF2),
    })
}

/// The `post` of `face` with `names` for its glyphs, version 2; `None` where
/// they are more than its indices reach, or one is longer than its 255 bytes.
/// O(b) for names of b bytes.
fn post(face: &Sfnt, names: &[&[u8]]) -> Option<Vec<u8>> {
    let standard = MACINTOSH.split(' ').map(str::as_bytes);
    let mut numbers: HashMap<&[u8], usize> = standard.zip(0..).collect();
    let own = numbers.len();
    let (mut indices, mut strings) = (Vec::new(), Vec::new());
    for name in names {
        let next = numbers.len();
        let number = *numbers.entry(name).or_insert(next);
        if number == next && next >= own {
            strings.push(u8::try_from(name.len()).ok()?);
            strings.extend(*name);
        }
        indices.extend(u16::try_from(number).ok()?.to_be_bytes());
    }
    let mut post = post_header(face, 0x0002_0000);
    post.extend((names.len() as u16).to_be_bytes());
    post.extend(indices);
    post.extend(strings);
    Some(post)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::cff::tests::{MATRIX, boxes, cid_keyed, entry};
    use crate::face::{Face, FaceInstance, Scratch};
    use crate::outline::cff::tests::{cff2, n};
    use crate::outline::glyf::tests::{composite, simple_glyph};
    use crate::outline::{Command, IDENTITY};
    use std::collections::BTreeSet;
    use std::sync::Arc;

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
    fn a_font_goes_there_and_back() {
        let there = convert(REGULAR, Outlines::Cff).unwrap();
        let face = &read(&there.data)[0];
        assert_eq!(face.version, OPENTYPE);
        assert!(face.tables.contains_key(&CFF) && !face.tables.contains_key(&GLYF));
        let back = convert(&there.data, Outlines::TrueType).unwrap();
        assert_eq!(there.losses, [Loss::Curves, Loss::Hints]);
        assert_eq!(back.losses, [Loss::Curves]);
        let face = &read(&back.data)[0];
        assert_eq!(face.version, TRUETYPE);
        assert!(face.tables.contains_key(&GLYF) && !face.tables.contains_key(&CFF));
        let before = &read(REGULAR)[0];
        for tag in [b"GPOS", b"cmap", b"name", b"OS/2"].map(Tag::new) {
            assert_eq!(face.tables[&tag], before.tables[&tag]);
        }
        assert_eq!(face.tables[&HMTX].len(), before.tables[&HMTX].len());
    }

    /// Of each glyph of the font file `data`, without curves: the units per em,
    /// the advance, and the corners.
    fn boxes_of(data: &[u8]) -> Vec<(u16, f32, BTreeSet<[i32; 2]>)> {
        let face = Arc::new(Face::parse(data.to_vec().into(), 0).unwrap());
        let (instance, mut scratch) = (FaceInstance::new(face.clone(), &[]), Scratch::default());
        (0..face.glyph_count)
            .map(|glyph| {
                let mut out = Vec::new();
                (instance.outline(glyph, IDENTITY, &mut scratch, &mut out)).unwrap();
                let corners = out.iter().filter_map(|command| match command {
                    Command::Move(p) | Command::Line(p) => Some(p.map(|v| v.round() as i32)),
                    _ => None,
                });
                let advance = instance.advance(glyph, &mut scratch);
                (face.head.units_per_em, advance, corners.collect())
            })
            .collect()
    }

    #[test]
    fn a_cff_table_alone_becomes_a_font_of_either_kind() {
        let matrix = |[a, c]: [f64; 2]| [a, 0.0, c, a, 0.0, 0.0];
        let [upright, half, slanted] = [[0.001, 0.0], [0.0005, 0.0], [0.001, 0.0002]].map(matrix);
        for (table, losses) in [
            (boxes(vec![]).write(), &[][..]),
            (boxes(entry(&half, MATRIX)).write(), &[]),
            // These two are drawn anew for either kind.
            (boxes(entry(&slanted, MATRIX)).write(), &[]),
            (cid_keyed(&[], &[&upright, &half]), &[Loss::Cids]),
        ] {
            for to in [Outlines::TrueType, Outlines::Cff] {
                let made = convert(&table, to).unwrap();
                assert_eq!(made.losses, losses);
                assert_eq!(boxes_of(&made.data), boxes_of(&table));
                let face = &read(&made.data)[0];
                assert_eq!(face.tables.contains_key(&GLYF), to == Outlines::TrueType);
            }
        }
    }

    #[test]
    fn a_way_to_a_point_alone_draws_nothing() {
        // The matrix slants, so the outlines are drawn anew.
        let mut parts = boxes(entry(&[0.001, 0.0, 0.0002, 0.001, 0.0, 0.0], MATRIX));
        // rmoveto twice, a box by rlineto, rmoveto and endchar.
        let away = [n(10), n(20), vec![21]].concat();
        let lines = [[50, 0], [0, 50], [-50, 0]].as_flattened();
        let lines: Vec<u8> = lines.iter().flat_map(|&by| n(by)).chain([5]).collect();
        parts.charstrings[1] = [&away[..], &away, &lines, &away, &[14]].concat();
        for to in [Outlines::TrueType, Outlines::Cff] {
            let made = convert(&parts.write(), to).unwrap();
            assert_eq!(boxes_of(&made.data)[1].2.len(), 4);
        }
    }

    #[test]
    fn instructions_beside_cff_outlines_go() {
        let there = convert(REGULAR, Outlines::Cff).unwrap();
        let mut face = read(&there.data).remove(0);
        let cvt = INSTRUCTIONS[0];
        face.tables.insert(cvt, Cow::Owned(vec![0, 1]));
        let data = container::write(&[face]).unwrap();
        let back = convert(&data, Outlines::TrueType).unwrap();
        assert_eq!(back.losses, [Loss::Curves, Loss::Hints]);
        assert!(!read(&back.data)[0].tables.contains_key(&cvt));
    }

    #[test]
    fn broken_tables_that_a_face_can_do_without_are_no_error() {
        let there = convert(REGULAR, Outlines::Cff).unwrap();
        for (data, to) in [(REGULAR, Outlines::Cff), (&there.data, Outlines::TrueType)] {
            let mut face = read(data).remove(0);
            for tag in [VHEA, VMTX, VORG, Tag::new(b"fvar"), GVAR, HVAR, VVAR] {
                face.tables.insert(tag, Cow::Owned(vec![0]));
            }
            let data = container::write(&[face]).unwrap();
            assert!(convert(&data, to).is_ok());
        }
    }

    #[test]
    fn a_font_of_the_kind_stays_as_it_is() {
        let same = convert(REGULAR, Outlines::TrueType).unwrap();
        assert_eq!(same.losses, []);
        let mut face = read(REGULAR).remove(0);
        face.tables.remove(&DSIG);
        assert!(same.data == container::write(&[face]).unwrap());
    }

    #[test]
    fn of_two_kinds_the_one_drawn_is_kept() {
        let truetype = read(REGULAR).remove(0);
        let other = convert(BOLD, Outlines::Cff).unwrap().data;
        let mut both = truetype.clone();
        both.version = OPENTYPE;
        both.tables
            .insert(CFF, read(&other)[0].tables[&CFF].clone());
        let data = container::write(&[both]).unwrap();
        for to in [Outlines::TrueType, Outlines::Cff] {
            assert!(convert(&data, to) == convert(REGULAR, to));
        }
    }

    #[test]
    fn a_signature_is_left_out() {
        let mut face = read(REGULAR).remove(0);
        let mut signed = |count| {
            let table = Cow::Owned(vec![0, 0, 0, 1, 0, count, 0, 0]);
            face.tables.insert(DSIG, table);
            let data = container::write(std::slice::from_ref(&face)).unwrap();
            convert(&data, Outlines::TrueType).unwrap()
        };
        let [none, one] = [signed(0), signed(1)];
        assert_eq!((none.losses, one.losses), (vec![], vec![Loss::Signature]));
        assert!(!read(&one.data)[0].tables.contains_key(&DSIG) && none.data == one.data);
        // The header of a collection of version 2.0 with one, and without.
        let mut header = b"ttcf\0\x02\0\0\0\0\0\x01\0\0\0\x20DSIG".to_vec();
        assert!(super::signed(&header, 1));
        header[5] = 1;
        assert!(!super::signed(&header, 1));
    }

    #[test]
    fn metadata_of_a_web_font_is_left_out() {
        for (signature, metadata, private) in [(b"wOFF", 24, 36), (b"wOF2", 28, 40)] {
            let mut file = [&signature[..], &[0; 44]].concat();
            assert!(!annotated(&file));
            for at in [metadata, private] {
                // The low byte of the length, which follows the offset.
                file[at + 7] = 1;
                assert!(annotated(&file));
                file[at + 7] = 0;
            }
        }
    }

    #[test]
    fn kerning_outside_gpos_is_lost_to_some_programs() {
        let mut face = read(REGULAR).remove(0);
        let kern = Cow::Owned(vec![0; 4]);
        face.tables.insert(Tag::new(b"kern"), kern);
        let losses = |face: &Sfnt, to| {
            let data = container::write(std::slice::from_ref(face)).unwrap();
            convert(&data, to).unwrap().losses
        };
        assert!(!losses(&face, Outlines::Cff).contains(&Loss::Kerning));
        face.tables.remove(&Tag::new(b"GPOS"));
        assert!(losses(&face, Outlines::Cff).contains(&Loss::Kerning));
        assert_eq!(losses(&face, Outlines::TrueType), []);
    }

    #[test]
    fn variable_composites_go_where_their_parts_no_longer_vary() {
        let mut face = read(REGULAR).remove(0);
        face.tables.insert(VARC, Cow::Owned(vec![0; 4]));
        let converted = |face: &Sfnt| {
            let data = container::write(std::slice::from_ref(face)).unwrap();
            let converted = convert(&data, Outlines::Cff).unwrap();
            let kept = read(&converted.data)[0].tables.contains_key(&VARC);
            (kept, converted.losses.contains(&Loss::Parts))
        };
        assert_eq!(converted(&face), (true, false));
        // Without axes, where the outlines vary for these glyphs alone.
        face.tables.insert(GVAR, Cow::Owned(vec![0; 4]));
        assert_eq!(converted(&face), (false, true));
    }

    #[test]
    fn a_glyph_stays_where_its_variations_do_not_fit() {
        // Points that the variations take 64.000 units from one another, which
        // no charstring's number holds, and 60.000 from the origin, past what
        // `glyf` does.
        let cubic = shape::tests::moved(&[[[0.0; 2], [-32e3, 0.0], [32e3, 0.0]]], &[]);
        let mut quadratic = cubic.clone();
        for tag in [GLYF, LOCA, GVAR] {
            quadratic.tables.remove(&tag);
        }
        let lines = [100, 0, 0, 100, 30_000, 0, 30_000, 0, 4].map(n).concat();
        let code = [n(0), n(0), vec![21], lines, vec![16, 5]].concat();
        let table = cff2(&[code, Vec::new()]);
        quadratic.tables.insert(CFF2, table.into());
        for (face, to) in [(cubic, Outlines::Cff), (quadratic, Outlines::TrueType)] {
            let font = convert(&container::write(&[face]).unwrap(), to).unwrap();
            let (blank, still) = (Loss::Blank(1), Loss::Still(1));
            assert!(font.losses.contains(&still), "{to:?} {:?}", font.losses);
            assert!(!font.losses.contains(&blank), "{to:?} {:?}", font.losses);
        }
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

    #[test]
    fn names_past_what_post_holds_are_left_out() {
        let face = read(REGULAR).remove(0);
        let names: Vec<&[u8]> = vec![b".notdef", b"A", b"own", b"own"];
        let table = post(&face, &names).unwrap();
        assert_eq!(glyph_names::post(&table, 4), Some(names));
        assert_eq!(post(&face, &[&[b'a'; 256]]), None);
    }
}

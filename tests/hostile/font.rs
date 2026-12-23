//! Fonts built in code, of the tables a test gives and the few every font
//! needs. Each is written in 16-bit values, as nearly every field of an
//! OpenType table is one or two of them.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance};
use faetype::tables::Tag;

/// The glyphs of every font. The glyph of a character from '!' to U+20FF
/// is the character's own number, so a run's glyphs read as its text; the
/// space has none.
pub const GLYPHS: u16 = 0x2100;

/// The advance of every glyph.
pub const ADVANCE: i32 = 500;

/// The combining marks U+0300 to U+036F.
pub const MARKS: (u16, u16) = (0x300, 0x36F);

/// The flag of a lookup that skips marks.
pub const IGNORE_MARKS: u16 = 8;

/// A table's 16-bit values.
pub type Table = Vec<u16>;

/// A field of a table.
#[derive(Clone)]
pub enum Field {
    /// A value.
    Is(u16),
    /// The 16-bit offset of a table, which follows the fields. Equal
    /// tables are written once, so many offsets may name one.
    At(Table),
}

use Field::{At, Is};

/// The table of `fields`, their tables behind them in the same order.
/// O(fields + the values of their tables).
pub fn table(fields: impl IntoIterator<Item = Field>) -> Table {
    let fields: Vec<Field> = fields.into_iter().collect();
    let mut out = Vec::with_capacity(fields.len());
    let mut behind: Table = Vec::new();
    let mut written: HashMap<&[u16], u16> = HashMap::new();
    for field in &fields {
        out.push(match field {
            Is(value) => *value,
            At(table) => *written.entry(table).or_insert_with(|| {
                let at = 2 * (fields.len() + behind.len());
                behind.extend(table);
                at.try_into().expect("a table within a 16-bit offset")
            }),
        });
    }
    out.extend(behind);
    out
}

/// The fields of `values`.
pub fn values(values: &[u16]) -> impl Iterator<Item = Field> {
    values.iter().map(|&value| Is(value))
}

/// The two values of a tag.
fn tag(tag: &[u8; 4]) -> [u16; 2] {
    [
        u16::from_be_bytes([tag[0], tag[1]]),
        u16::from_be_bytes([tag[2], tag[3]]),
    ]
}

/// A coverage of the glyphs `first` to `last`.
pub fn coverage(first: u16, last: u16) -> Table {
    vec![2, 1, first, last, 0]
}

/// A lookup of type `kind` with `flag` and `subtables`.
pub fn lookup(kind: u16, flag: u16, subtables: Vec<Table>) -> Table {
    let head = [Is(kind), Is(flag), Is(subtables.len() as u16)];
    table(head.into_iter().chain(subtables.into_iter().map(At)))
}

/// A `GSUB` or `GPOS` table whose `script` has one feature, `feature`,
/// which applies the first `applied` of `lookups`; contexts apply the
/// others. Its end is padded, as the bytes that a table may have checked
/// grow with its size.
pub fn layout(script: &[u8; 4], feature: &[u8; 4], applied: usize, lookups: Vec<Table>) -> Table {
    let list = |tag: [u16; 2], record: Table| table([Is(1), Is(tag[0]), Is(tag[1]), At(record)]);
    let language = At(vec![0, 0xFFFF, 1, 0]);
    let scripts = list(tag(script), table([language, Is(0)]));
    let applied = applied as u16;
    let indices: Table = [0, applied].into_iter().chain(0..applied).collect();
    let features = list(tag(feature), indices);
    let count = Is(lookups.len() as u16);
    let lookups = table([count].into_iter().chain(lookups.into_iter().map(At)));
    let mut out = table([Is(1), Is(0), At(scripts), At(features), At(lookups)]);
    out.resize(1 << 19, 0);
    out
}

/// A `GDEF` whose marks are [`MARKS`], with the variation store of its
/// deltas.
pub fn gdef(deltas: Option<Table>) -> Table {
    let classes = At(vec![2, 1, MARKS.0, MARKS.1, 3]);
    match deltas {
        None => table([Is(1), Is(0), classes, Is(0), Is(0), Is(0)]),
        Some(store) => {
            let none = values(&[0; 5]);
            let head = [Is(1), Is(3), classes].into_iter().chain(none);
            table(head.chain([At(store)]))
        }
    }
}

/// The variation store of one delta set for each of `deltas`, which adds
/// its delta once for each of `regions`, all of them at their peak at the
/// weight every font is set to.
pub fn store(regions: u16, deltas: &[u16]) -> Table {
    let region = [0, 0x4000, 0x4000];
    let list = [1, regions]
        .into_iter()
        .chain((0..regions).flat_map(|_| region));
    let sets = deltas
        .iter()
        .flat_map(|&delta| (0..regions).map(move |_| delta));
    let data = [deltas.len() as u16, regions, regions]
        .into_iter()
        .chain(0..regions)
        .chain(sets);
    let (list, data) = (list.collect(), data.collect());
    table([Is(1), Is(0), At(list), Is(1), Is(0), At(data)])
}

/// An `HVAR` table of the deltas in `store`, each of the glyph of its
/// index.
pub fn hvar(store: Table) -> Table {
    let head = [Is(1), Is(0), Is(0), At(store)];
    table(head.into_iter().chain(values(&[0; 6])))
}

/// An `fvar` table of `axes` axes, the last the weight every font is set
/// to.
pub fn fvar(axes: u16) -> Table {
    let axis = |name: &[u8; 4]| {
        let [first, last] = tag(name);
        [first, last, 100, 0, 400, 0, 900, 0, 0, 256]
    };
    let others = (1..axes).flat_map(|_| axis(b"AAAA"));
    [1, 0, 16, 2, axes, 20, 0, 4 + 4 * axes]
        .into_iter()
        .chain(others)
        .chain(axis(b"wght"))
        .collect()
}

/// A `gvar` table over `axes` axes that moves no glyph.
pub fn gvar(axes: u16) -> Table {
    let head = [1, 0, axes, 0, 0, 0, GLYPHS, 0, 0, 0];
    head.into_iter().chain((0..=GLYPHS).map(|_| 0)).collect()
}

/// The `glyf` and `loca` tables of `count` composites from `first` on, each
/// of the next glyph alone and with its metrics, and of empty glyphs.
pub fn nested(first: u16, count: u16) -> [Table; 2] {
    let composites = (0..count).flat_map(|i| [0xFFFF, 0, 0, 0, 0, 0x202, first + i + 1, 0]);
    let places = (0..=GLYPHS).map(|glyph| 8 * glyph.saturating_sub(first).min(count));
    [composites.collect(), places.collect()]
}

/// The font of `tables` ([`open`]), which must open.
pub fn font(tables: &[(&[u8; 4], Table)]) -> FaceInstance {
    open(tables).expect("the font parses")
}

/// A font of `tables` beside, or in place of, those every font needs, with
/// a weight axis, at its heaviest, if it opens. O(glyphs + the tables'
/// values).
pub fn open(tables: &[(&[u8; 4], Table)]) -> Option<FaceInstance> {
    let head = [
        1, 0, 0, 0, 0, 0, 0x5F0F, 0x3CF5, 0, 1000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 2, 0,
        0,
    ];
    let hhea = [1, 0, 800, -200i16 as u16, 0]
        .into_iter()
        .chain([0; 12])
        .chain([1]);
    let hmtx = [ADVANCE as u16].into_iter().chain((0..GLYPHS).map(|_| 0));
    let (first, last) = (b'!'.into(), 0x20FF);
    let subtable = [12, 0, 0, 28, 0, 0, 0, 1, 0, first, 0, last, 0, first];
    let cmap = [0, 1, 3, 10, 0, 12].into_iter().chain(subtable);
    let mut all: Vec<(&[u8; 4], Table)> = vec![
        (b"head", head.to_vec()),
        (b"hhea", hhea.collect()),
        (b"hmtx", hmtx.collect()),
        (b"maxp", vec![0, 0x5000, GLYPHS]),
        (b"cmap", cmap.collect()),
        (b"fvar", fvar(1)),
    ];
    all.retain(|(name, _)| tables.iter().all(|(other, _)| other != name));
    all.extend(tables.iter().cloned());
    all.sort_by_key(|(tag, _)| **tag);

    let mut out: Table = vec![1, 0, all.len() as u16, 0, 0, 0];
    let mut at = 2 * (out.len() + 8 * all.len());
    for (name, table) in &all {
        let size = 2 * table.len();
        let wide = |value: usize| [(value >> 16) as u16, value as u16];
        out.extend([tag(name), [0, 0], wide(at), wide(size)].concat());
        // Tables lie at multiples of four bytes.
        at += size.next_multiple_of(4);
    }
    for (_, table) in &all {
        out.extend(table);
        out.resize(out.len().next_multiple_of(2), 0);
    }
    let data: Vec<u8> = out.iter().flat_map(|value| value.to_be_bytes()).collect();
    let face = Face::parse(Cow::Owned(data), 0).ok()?;
    let heaviest = [(Tag::new(b"wght"), 900.0)];
    Some(FaceInstance::new(Arc::new(face), &heaviest))
}

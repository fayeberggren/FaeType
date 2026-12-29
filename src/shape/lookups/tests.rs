use super::*;
use crate::shape::boxes::Tables;
use crate::shape::held::tests::{Maker, run, varied};
use crate::shape::{Direction, Feature, shape};
use crate::tables::Directory;
use crate::tables::layout::tests::{classes2, coverage1, coverage2};
use crate::tables::tests::sfnt;

/// A part of a structure.
pub enum Part {
    Bytes(Vec<u8>),
    /// The 16-bit offset of a structure.
    Near(Vec<u8>),
    /// A 32-bit one.
    Far(Vec<u8>),
}

impl From<u16> for Part {
    fn from(number: u16) -> Part {
        Part::Bytes(number.to_be_bytes().to_vec())
    }
}

impl From<&[u8; 4]> for Part {
    fn from(tag: &[u8; 4]) -> Part {
        Part::Bytes(tag.to_vec())
    }
}

impl From<Vec<u8>> for Part {
    fn from(structure: Vec<u8>) -> Part {
        Part::Near(structure)
    }
}

/// The structure of `parts`, and behind it in order what its offsets lead
/// to. O(bytes).
pub fn join(parts: Vec<Part>) -> Vec<u8> {
    let size = |part: &Part| match part {
        Part::Bytes(bytes) => bytes.len(),
        Part::Near(_) => 2,
        Part::Far(_) => 4,
    };
    let head: usize = parts.iter().map(size).sum();
    let (mut out, mut behind) = (Vec::new(), Vec::new());
    for part in parts {
        let place = (head + behind.len()) as u32;
        match part {
            Part::Bytes(bytes) => out.extend(bytes),
            Part::Near(structure) => {
                out.extend((place as u16).to_be_bytes());
                behind.extend(structure);
            }
            Part::Far(structure) => {
                out.extend(place.to_be_bytes());
                behind.extend(structure);
            }
        }
    }
    out.extend(behind);
    out
}

/// The structure of the parts: numbers of 16 bits, tags, structures for
/// their offsets, and whatever else is a [`Part`].
macro_rules! table {
    ($($part:expr),* $(,)?) => { join(vec![$(Part::from($part)),*]) };
}
pub(in crate::shape) use table;

/// A `GSUB` or `GPOS` with one lookup.
fn with(kind: u16, subtables: Vec<Part>) -> Vec<u8> {
    let mut parts = vec![Part::from(kind), Part::from(0)];
    parts.push(Part::from(subtables.len() as u16));
    parts.extend(subtables);
    table![1, 0, 0, 0, table![1, join(parts)]]
}

/// The types of the subtables of its lookup, 0 for one that isn't there.
fn kinds(data: &[u8], positions: bool) -> Vec<u8> {
    let lookup = Layout { data, positions }.lookup(0);
    let kind = |its: Option<Subtable>| its.map_or(0, |its| its.kind);
    lookup.map_or(vec![], |its| its.subtables().map(kind).collect())
}

/// The coverage of the glyphs 1 and 2.
fn two() -> Vec<u8> {
    coverage1(&[1, 2])
}

/// Every type and format that OpenType 1.9 defines: whether it is of `GPOS`, the
/// type, and the subtable without what its offsets lead to, but for its coverage
/// at the end.
fn formats() -> Vec<(bool, u16, Vec<u8>)> {
    let mut all = Vec::new();
    for (positions, more) in [(false, 0), (true, 2)] {
        all.extend([
            (positions, 5 + more, table![1, two(), 2, 0, 0]),
            (positions, 5 + more, table![2, two(), 0, 1, 0]),
            (positions, 5 + more, table![3, 2, 1, two(), 0, 0, 0]),
            (positions, 6 + more, table![1, two(), 1, 0]),
            (positions, 6 + more, table![2, two(), 0, 0, 0, 2, 0, 0]),
            (
                positions,
                6 + more,
                table![3, 1, 0, 2, two(), 0, 1, 0, 1, 0, 0],
            ),
        ]);
    }
    all.extend([
        (false, 1, table![1, two(), 1]),
        (false, 1, table![2, two(), 2, 5, 6]),
        (false, 2, table![1, two(), 2, 0, 0]),
        (false, 3, table![1, two(), 1, 0]),
        (false, 4, table![1, two(), 1, 0]),
        (false, 8, table![1, two(), 1, 0, 1, 0, 2, 5, 6]),
        (true, 1, table![1, two(), 0x55, 1, 2, 0, 0]),
        (true, 1, table![2, two(), 5, 2, 1, 2, 3, 4]),
        (true, 2, table![1, two(), 4, 1, 2, 0, 0]),
        (true, 2, table![2, two(), 4, 0, 0, 0, 2, 2, 1, 2, 3, 4]),
        (true, 3, table![1, two(), 2, 0, 0, 0, 0]),
        (true, 4, table![1, two(), 0, 2, 0, 0]),
        (true, 5, table![1, two(), 0, 2, 0, 0]),
        (true, 6, table![1, two(), 0, 1, 0, 0]),
    ]);
    all
}

#[test]
fn a_rule_is_not_ruled_out_by_a_glyph_that_it_asks_for() {
    // How many glyphs beside each other it asks for, and whether that tells anything.
    for (many, tells) in [(1, true), (17, true), (31, true), (32, false), (90, false)] {
        for before in [false, true] {
            let asked = 40..40 + many;
            let coverage = coverage2(&[(asked.start, asked.end - 1, 0)]);
            let near = Near::default();
            near.learn(|| Some((before, &coverage)));
            let is_out = |glyph: u16| {
                near.rules_out(|side| {
                    assert_eq!(side, before);
                    Beside(glyph.into())
                })
                .is_some()
            };
            assert!(!asked.clone().any(is_out));
            assert_eq!((0..40).any(is_out), tells);
            assert_eq!(near.rules_out(|_| Beside::NOTHING).is_some(), tells);
            assert!(near.rules_out(|_| Beside::UNKNOWN).is_none());
        }
    }
}

#[test]
fn a_subtable_is_there_if_all_of_it_is() {
    for (positions, kind, subtable) in formats() {
        let extended = table![1, kind, Part::Far(subtable.clone())];
        for (by, subtable) in [(kind, subtable), (7 + 2 * u16::from(positions), extended)] {
            let data = with(by, vec![Part::from(subtable)]);
            for end in 0..=data.len() {
                let found = kinds(&data[..end], positions);
                let whole = if end == data.len() { kind as u8 } else { 0 };
                let there = found.iter().all(|&found| found == whole);
                assert!(there && (whole == 0 || found.len() == 1), "{kind}: {end}");
            }
        }
    }
    // One that counts more than is there behind it, though its coverage is.
    let counts = |count| kinds(&with(1, vec![table![2, two(), count, 5, 6].into()]), false);
    assert_eq!([counts(6), counts(7)], [[1], [0]]);
}

#[test]
fn a_sieve_holds_every_glyph_covered() {
    for count in [64, 65, 200, 300] {
        let glyphs: Vec<u16> = (10..10 + count).collect();
        let each: Vec<_> = glyphs.iter().map(|&glyph| (glyph, glyph, 0)).collect();
        for covered in [coverage1(&glyphs), coverage2(&each)] {
            let data = with(1, vec![table![1, covered, 1].into()]);
            let (data, positions) = (&data[..], false);
            let lookup = Layout { data, positions }.lookup(0).expect("a lookup");
            let offset = number(lookup.offsets, 0).expect("a subtable");
            let read = |before| {
                let mut sieve = Sieve::default();
                let subtable = lookup
                    .subtable_into(offset, before, 64, &mut sieve)
                    .expect("a sound one");
                (subtable, sieve)
            };
            let (subtable, sieve) = read(None);
            assert!(glyphs.iter().all(|&glyph| sieve.may_hold(glyph)), "{count}");
            assert_eq!(subtable.glyphs, sieve.narrow());
            // Behind one with the same coverage it isn't read again.
            let (again, none) = read(Some(&subtable));
            let span = |its: &Subtable| (its.first, its.last, its.glyphs);
            assert_eq!((span(&again), none), (span(&subtable), Sieve::default()));
        }
    }
}

#[test]
fn a_subtable_is_of_a_known_type_and_format_and_begins_somewhere() {
    let known = |positions, kind, subtable| kinds(&with(kind, vec![subtable]), positions);
    for (positions, kind, subtable) in formats() {
        for format in [0, 4] {
            let mut other = subtable.clone();
            other[..2].copy_from_slice(&u16::to_be_bytes(format));
            assert_eq!(known(positions, kind, other.into()), [0], "{kind}");
        }
        assert_eq!(known(positions, 0, subtable.clone().into()), [0]);
        assert_eq!(known(positions, 300, subtable.into()), [0]);
    }
    for (covered, kind) in [
        (Part::from(0), 0),
        (Part::from(9999), 0),
        (table![1, 0].into(), 0),
        (table![3, 1, 1, 1, 0].into(), 0),
        // One that runs backwards, and one behind another.
        (coverage2(&[(3, 1, 0)]).into(), 1),
        (coverage2(&[(1, 2, 0), (6, 4, 2)]).into(), 1),
    ] {
        assert_eq!(known(false, 1, table![1, covered, 1].into()), [kind]);
    }
    // A context by coverages that asks for no glyph begins at none.
    assert_eq!(known(false, 5, table![3, 0, 0, two()].into()), [0]);
    let chained = table![3, 1, two(), 0, 0, 0];
    assert_eq!(known(false, 6, chained.into()), [0]);
}

#[test]
fn each_extension_names_its_own_type() {
    let to = |kind: u16| Part::from(table![1, kind, Part::Far(table![1, two(), 0, 0])]);
    let long = |number: u32| Part::Bytes(number.to_be_bytes().to_vec());
    let all = vec![
        to(1),
        to(4),
        Part::from(0),
        // Another format, a null offset, one that leads outside, and an extension.
        table![2, 1, Part::Far(table![1, two(), 0])].into(),
        table![1, 1, long(0)].into(),
        table![1, 1, long(u32::MAX)].into(),
        to(7),
        to(300),
        to(1),
    ];
    assert_eq!(kinds(&with(7, all), false), [1, 4, 0, 0, 0, 0, 0, 0, 1]);
    // In `GPOS` it is type 9 that leads to others.
    assert_eq!(kinds(&with(9, vec![to(4), to(9)]), true), [4, 0]);
}

#[test]
fn a_lookup_is_there_if_all_that_it_counts_is() {
    let filtered = |more: Vec<u8>| {
        let lookup = table![1, 0x10, 1, 0, Part::Bytes(more)];
        table![1, 0, 0, 0, table![2, 0, lookup]]
    };
    let data = filtered(vec![0, 3]);
    fn layout(data: &[u8]) -> Layout<'_> {
        let positions = false;
        Layout { data, positions }
    }
    let found = layout(&data).lookup(1).expect("a lookup");
    assert_eq!((found.kind, found.flags, found.mark_set), (1, 0x10, 3));
    assert_eq!(found.len(), 1);
    for number in [0, 2, u16::MAX] {
        assert!(layout(&data).lookup(number).is_none());
    }
    assert!(layout(&filtered(vec![0])).lookup(1).is_none());
    // Too many subtables, and too many lookups.
    let count = table![1, 0, 0, 0, table![1, table![1, 0, 2, 0]]];
    assert_eq!(layout(&count).lookup(0).map_or(0, |its| its.len()), 0);
    assert!(
        layout(&table![1, 0, 0, 0, table![9, table![1, 0, 0]]])
            .lookup(0)
            .is_none()
    );
    assert!(layout(&table![1, 0, 0, 0, 0]).lookup(0).is_none());
}

#[test]
fn a_table_tells_whether_it_may_have_a_type() {
    let to = |kind: u16| Part::from(table![1, kind, Part::Far(table![1, two(), 0, 0])]);
    let of = |data: &[u8], kind| {
        let positions = false;
        Layout { data, positions }.may_have(kind)
    };
    let plain = with(3, vec![Part::from(0)]);
    let extended = with(7, vec![to(1), to(3)]);
    assert!(of(&plain, 3) && of(&extended, 3) && of(&extended, 1));
    assert!(!of(&plain, 1) && !of(&extended, 4) && !of(&[], 3));
    // All 600 lookups are one of 600 subtables.
    let subtables = (0..600).map(|_| Part::from(0));
    let one = join(
        [1, 0, 600]
            .map(Part::from)
            .into_iter()
            .chain(subtables)
            .collect(),
    );
    let mut shared = table![1, 0, 0, 0, 10, 600];
    (0..600).for_each(|_| shared.extend(1202_u16.to_be_bytes()));
    shared.extend(one);
    assert!(of(&shared, 3));
}

#[test]
fn a_face_has_the_tables_that_count() {
    let table = |major: u16, minor: u16| table![major, minor, 0, 0, 0, 0, 0];
    let checked = |tables: &[(&[u8; 4], Vec<u8>)]| {
        let data = sfnt(0x0001_0000, tables);
        let directory = Directory::parse(&data, 0).unwrap();
        let checked = Checked::new(&Font::new(&data, &directory));
        [checked.gsub, checked.gpos].map(|place| place.is_some())
    };
    for (major, minor, counts) in [(1, 0, true), (1, 1, true), (1, 2, false), (2, 0, false)] {
        let both = [
            (b"GPOS", table(major, minor)),
            (b"GSUB", table(major, minor)),
        ];
        assert_eq!(checked(&both), [counts; 2]);
    }
    let cut = [(b"GPOS", table![1, 0, 0]), (b"GSUB", table![1, 1, 0, 0, 0])];
    assert_eq!(checked(&cut), [false; 2]);
    // One of the three lists leads outside, or counts more than is there.
    for (list, count) in [(4, 1), (6, 1), (8, 3)] {
        for (at, count) in [(14, count), (99, 0)] {
            let mut data = [table(1, 0), table![count, 0, 0]].concat();
            data[list..list + 2].copy_from_slice(&u16::to_be_bytes(at));
            assert_eq!(checked(&[(b"GPOS", data)]), [false; 2]);
        }
    }
    assert_eq!(checked(&[]), [false; 2]);
}

/// A structure of a table: where the offset stands that leads to it, how many
/// bytes that has, and where the counts of the structure stand.
struct Led {
    field: usize,
    width: usize,
    counts: Vec<usize>,
    /// Where the count of the list stands that the offset is in, if it is that of
    /// a rule: a null offset is one too (N2).
    rules: Option<usize>,
}

/// Walks through a sound table by the pages of OpenType.
struct Walk<'a> {
    data: &'a [u8],
    positions: bool,
    found: Vec<Led>,
}

impl Walk<'_> {
    fn number(&self, at: usize) -> usize {
        word(self.data, at).expect("a sound table").into()
    }

    /// Where the offset at `field` leads from `base`, to a structure with counts
    /// at `counts`. `None` if it is null.
    fn lead(&mut self, base: usize, field: usize, counts: &[usize]) -> Option<usize> {
        let start = base + Some(self.number(field)).filter(|&offset| offset != 0)?;
        self.found.push(Led {
            field,
            width: 2,
            counts: counts.iter().map(|at| start + at).collect(),
            rules: None,
        });
        Some(start)
    }

    /// Goes through the offsets of a list whose count stands at `list`, each in
    /// `size` bytes, and gives where they lead.
    fn list(&mut self, base: usize, list: usize, size: usize, counts: &[usize]) -> Vec<usize> {
        let fields = (0..self.number(list)).map(|at| list + size * (at + 1));
        fields
            .filter_map(|field| self.lead(base, field, counts))
            .collect()
    }

    fn classes(&mut self, base: usize, field: usize) {
        let format = self.lead(base, field, &[]).map(|start| self.number(start));
        if let Some(format) = format {
            let last = self.found.last_mut().expect("the classes");
            let start = base + usize::from(word(self.data, field).expect("a sound table"));
            last.counts.push(start + 6 - 2 * format);
        }
    }

    fn layout(&mut self) {
        for script in self
            .lead(0, 4, &[0])
            .map_or(vec![], |at| self.list(at, at, 6, &[2]))
        {
            self.lead(script, script, &[4]);
            self.list(script, script + 2, 6, &[4]);
        }
        if let Some(features) = self.lead(0, 6, &[0]) {
            self.list(features, features, 6, &[2]);
        }
        let extension = if self.positions { 9 } else { 7 };
        for lookup in self
            .lead(0, 8, &[0])
            .map_or(vec![], |at| self.list(at, at, 2, &[4]))
        {
            let kind = self.number(lookup);
            let subtables = self.list(lookup, lookup + 4, 2, &[]);
            let first = self.found.len() - subtables.len();
            for (number, subtable) in subtables.into_iter().enumerate() {
                if kind != extension {
                    self.subtable(first + number, kind, subtable);
                    continue;
                }
                let start = subtable + long(self.data, subtable + 4).unwrap() as usize;
                self.found.push(Led {
                    field: subtable + 4,
                    width: 4,
                    counts: vec![],
                    rules: None,
                });
                self.subtable(self.found.len() - 1, self.number(subtable + 2), start);
            }
        }
    }

    /// Walks through a subtable, whose [`Led`] is the one numbered `itself`.
    fn subtable(&mut self, itself: usize, kind: usize, at: usize) {
        let format = self.number(at);
        let mut counts = vec![];
        let more = if self.positions { 2 } else { 0 };
        if kind == 5 + more || kind == 6 + more {
            counts = self.context(kind == 6 + more, format, at);
        } else {
            self.lead(at, at + 2, &[2]);
            match (self.positions, kind, format) {
                (false, 1, 1) => {}
                (false, 1, _) => counts = vec![4],
                (false, 2..=4, _) => {
                    counts = vec![4];
                    let sets = self.list(at, at + 4, 2, &[0]);
                    if kind == 2 {
                        self.found.truncate(self.found.len() - sets.len());
                    }
                    for set in sets.into_iter().filter(|_| kind == 4) {
                        self.list(set, set, 2, &[2]);
                    }
                }
                (false, ..) => {
                    let after = at + 6 + 2 * self.number(at + 4);
                    counts = vec![4, after - at, after + 2 + 2 * self.number(after) - at];
                    self.list(at, at + 4, 2, &[2]);
                    self.list(at, after, 2, &[2]);
                }
                (true, 1, 1) => self.value(at, at + 4, at + 6),
                (true, 1, _) => {
                    let size = width(self.number(at + 4));
                    counts.extend((size > 0).then_some(6));
                    let values = (0..self.number(at + 6)).map(|index| at + 8 + index * size);
                    values.for_each(|value| self.value(at, at + 4, value));
                }
                (true, 2, _) => counts = self.pairs(format, at),
                (true, 3, _) => {
                    counts = vec![4];
                    for index in 0..2 * self.number(at + 4) {
                        self.anchor(at, at + 6 + 2 * index);
                    }
                }
                _ => self.marks(kind, at),
            }
        }
        self.found[itself]
            .counts
            .extend(counts.iter().map(|count| at + count));
    }

    /// As [`Walk::subtable`], and gives where its counts stand.
    fn context(&mut self, chained: bool, format: usize, at: usize) -> Vec<usize> {
        if format == 3 {
            if !chained {
                let glyphs = (0..self.number(at + 2)).map(|index| at + 6 + 2 * index);
                glyphs.for_each(|field| _ = self.lead(at, field, &[2]));
                return vec![2, 4];
            }
            let (mut counts, mut list) = (vec![], at + 2);
            for _ in 0..3 {
                self.list(at, list, 2, &[2]);
                counts.push(list - at);
                list += 2 + 2 * self.number(list);
            }
            counts.push(list - at);
            return counts;
        }
        self.lead(at, at + 2, &[2]);
        let classes = if format == 1 {
            0
        } else {
            1 + 2 * usize::from(chained)
        };
        (0..classes).for_each(|index| self.classes(at, at + 4 + 2 * index));
        let sets = 4 + 2 * classes;
        for set in self.list(at, at + sets, 2, &[0]) {
            let first = self.found.len();
            for rule in self.list(set, set, 2, &[]) {
                let mut counts = vec![rule];
                if chained {
                    let input = rule + 2 + 2 * self.number(rule);
                    let after = input + 2 + 2 * self.number(input).saturating_sub(1);
                    counts.extend([input, after, after + 2 + 2 * self.number(after)]);
                } else {
                    counts.push(rule + 2);
                }
                let led = self.found[first..].iter_mut();
                let own = led
                    .filter(|led| set + usize::from(word(self.data, led.field).unwrap()) == rule);
                own.for_each(|led| led.counts = counts.clone());
            }
            self.found[first..]
                .iter_mut()
                .for_each(|led| led.rules = Some(set));
        }
        vec![sets]
    }

    fn value(&mut self, base: usize, fields: usize, at: usize) {
        let fields = self.number(fields);
        let before = |field: usize| 2 * (fields & ((1 << field) - 1)).count_ones() as usize;
        for field in (4..8).filter(|field| fields >> field & 1 != 0) {
            self.lead(base, at + before(field), &[]);
        }
    }

    fn pairs(&mut self, format: usize, at: usize) -> Vec<usize> {
        let sizes = [4, 6].map(|field| width(self.number(at + field)));
        let both = sizes[0] + sizes[1];
        let values = |walk: &mut Self, base, first: usize| {
            walk.value(base, at + 4, first);
            walk.value(base, at + 6, first + sizes[0]);
        };
        if format == 1 {
            for set in self.list(at, at + 8, 2, &[0]) {
                for index in 0..self.number(set) {
                    values(self, set, set + 4 + index * (2 + both));
                }
            }
            return vec![8];
        }
        self.classes(at, at + 8);
        self.classes(at, at + 10);
        for index in 0..self.number(at + 12) * self.number(at + 14) {
            values(self, at, at + 16 + index * both);
        }
        if both > 0 { vec![12, 14] } else { vec![] }
    }

    fn anchor(&mut self, base: usize, field: usize) {
        self.lead(base, field, &[]);
    }

    fn marks(&mut self, kind: usize, at: usize) {
        self.lead(at, at + 4, &[2]);
        if let Some(marks) = self.lead(at, at + 8, &[0]) {
            for index in 0..self.number(marks) {
                self.anchor(marks, marks + 4 + 4 * index);
            }
        }
        let Some(seats) = self.lead(at, at + 10, &[0]) else {
            return;
        };
        let rows = match kind {
            5 => self.list(seats, seats, 2, &[0]),
            _ => vec![seats],
        };
        for rows in rows {
            for index in 0..self.number(rows) * self.number(at + 6) {
                self.anchor(rows, rows + 2 + 2 * index);
            }
        }
    }

    fn definitions(&mut self) {
        self.classes(0, 4);
        self.classes(0, 10);
        self.lead(0, 12, &[2]);
    }
}

/// `data` with one of its structures damaged so that it isn't there whole, and
/// `data` as it is without that one.
fn damage(tag: &[u8; 4], data: &[u8], make: &mut Maker) -> Option<[Vec<u8>; 2]> {
    let mut walk = Walk {
        data,
        positions: tag == b"GPOS",
        found: vec![],
    };
    match tag {
        b"GDEF" => walk.definitions(),
        _ => walk.layout(),
    }
    if walk.found.is_empty() {
        return None;
    }
    let led = &walk.found[make.below(walk.found.len())];
    let (mut damaged, mut without) = (data.to_vec(), data.to_vec());
    let field = led.field..led.field + led.width;
    match make.below(led.counts.len() + 1) {
        0 => damaged[field.clone()].fill(0xFF),
        count => damaged[led.counts[count - 1]..][..2].fill(0xFF),
    }
    match led.rules {
        // The three lists count with the header (T1).
        None if led.field < 10 && tag != b"GDEF" => without.clear(),
        None => without[field].fill(0),
        Some(list) => {
            let count = walk.number(list);
            without[list..list + 2].copy_from_slice(&(count as u16 - 1).to_be_bytes());
            without.copy_within(led.field + 2..list + 2 + 2 * count, led.field);
        }
    }
    Some([damaged, without])
}

/// Shapes texts with one structure of font `number` damaged, and compares with the
/// font that lacks it, from the first run on and so with a box too. Whether there
/// was one that made a difference to the sound font.
fn compare(number: u64) -> bool {
    let mut make = Maker::new(number);
    let (tables, weight) = make.tables();
    let tags: [&[u8; 4]; 3] = [b"GSUB", b"GPOS", b"GDEF"];
    let tag = make.one_of(&tags);
    let own = tables.iter().find(|table| table.0 == tag);
    let Some([damaged, without]) = own.and_then(|own| damage(tag, &own.1, &mut make)) else {
        return false;
    };
    let at = (damaged.iter().zip(&without)).position(|(one, other)| one != other);
    let with = |data: &Vec<u8>| {
        let mut tables: Tables = tables.clone();
        let own = tables.iter_mut().find(|table| table.0 == tag);
        own.expect("the table").1.clone_from(data);
        varied(tables, weight)
    };
    let [damaged, without, sound] = [
        with(&damaged),
        with(&without),
        varied(tables.clone(), weight),
    ];
    let direction = make.one_of(&[
        Direction::LeftToRight,
        Direction::RightToLeft,
        Direction::TopToBottom,
    ]);
    let features = [
        Feature::new(b"ss01", 1),
        Feature::new(b"aalt", 2),
        Feature::new(b"ss02", 1),
    ];
    let features = &features[..make.below(4)];
    let mut differs = false;
    let texts: Vec<_> = (0..8).map(|_| make.text()).collect();
    for text in texts.iter().chain(&texts) {
        let size = make.one_of(&[0, 10]);
        let glyphs = |font| shape(font, &run(text, size, direction), features);
        let found = glyphs(&damaged);
        let same = found == glyphs(&without);
        assert!(same, "font {number}, {tag:?} from byte {at:?}, {text:?}");
        differs |= found != glyphs(&sound);
    }
    differs
}

#[test]
fn what_is_not_there_whole_changes_nothing_beside_it() {
    let given =
        |name, other| std::env::var(name).map_or(other, |its| its.parse().expect("a number"));
    let (first, fonts) = (
        given("FAETYPE_TEST_FIRST", 0),
        given("FAETYPE_TEST_FONTS", 1000),
    );
    let differ = (first..first + fonts)
        .filter(|&number| compare(number))
        .count();
    assert!(differ > fonts as usize / 20, "{differ} show");
}

#[test]
fn a_sequence_that_is_not_there_whole_deletes_nothing() {
    // One of two glyphs, a null one (R4), one that leads outside, and one that
    // counts too many.
    for (sequence, glyphs) in [
        (Part::from(table![2, 5, 6]), 3),
        (Part::from(0), 1),
        (Part::from(9999), 2),
        (Part::from(table![9, 5, 6]), 2),
    ] {
        let mut tables = Maker::new(0).tables().0;
        let covered = coverage1(&[1]);
        let lookups = with(2, vec![table![1, covered, 1, sequence].into()]);
        let list = &lookups[10..];
        let feature = table![1, b"ccmp", table![0, 1, 0]];
        let script = table![1, b"DFLT", table![table![0, 0xFFFF, 1, 0], 0]];
        let gsub = table![1, 0, script, feature, list.to_vec()];
        tables.retain(|table| ![b"GSUB", b"GPOS", b"GDEF"].contains(&table.0));
        tables.push((b"GSUB", gsub));
        let font = varied(tables, 400.0);
        let shaped = shape(&font, &run("ab", 0, Direction::LeftToRight), &[]);
        assert_eq!(shaped.glyphs.len(), glyphs);
    }
}

#[test]
fn an_anchor_that_is_not_there_whole_places_nothing() {
    // The mark `b` on `a`, whose anchor is the end of the table.
    let anchor = |x: u16| table![3, x, 0, 0, 0];
    let (marks, bases) = (table![1, 0, anchor(100)], table![1, anchor(300)]);
    let subtable = table![1, coverage1(&[2]), coverage1(&[1]), 1, marks, bases];
    let list = with(4, vec![subtable.into()])[10..].to_vec();
    let feature = table![1, b"mark", table![0, 1, 0]];
    let script = table![1, b"DFLT", table![table![0, 0xFFFF, 1, 0], 0]];
    let gpos = table![1, 0, script, feature, list];
    let placed = |end: usize| {
        let mut tables = Maker::new(0).tables().0;
        tables.retain(|table| ![b"GSUB", b"GPOS", b"GDEF"].contains(&table.0));
        tables.push((b"GPOS", gpos[..end].to_vec()));
        let font = varied(tables, 400.0);
        shape(&font, &run("ab", 0, Direction::LeftToRight), &[]).glyphs[1].x_offset
    };
    let [whole, cut, none] = [0, 2, 10].map(|less| placed(gpos.len() - less));
    assert!(whole != none && cut == none, "{whole} {cut} {none}");
}

#[test]
fn classes_that_are_not_there_whole_are_as_none() {
    use crate::tables::layout::Gdef;
    let whole = classes2(&[(1, 1, 3), (4, 5, 1)]);
    for end in 0..=whole.len() {
        let data = [table![1, 0, 12, 0, 0, 0], whole[..end].to_vec()].concat();
        let gdef = Gdef::parse(&data).expect("a header");
        assert_eq!(gdef.has_glyph_classes(), end == whole.len());
    }
    // Every glyph has class 0 in one of an unknown format (T3).
    let unknown = [table![1, 0, 12, 0, 0, 0], table![3]].concat();
    assert!(Gdef::parse(&unknown).expect("a header").has_glyph_classes());
}

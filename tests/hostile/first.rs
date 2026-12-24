//! The first run of a font, which asks its tables for all that it has not read
//! yet. Whatever they name again and again costs no more than their bytes.

use super::*;

/// Checks that the first run of a font of the larger of two `sizes` takes about
/// as much work as that of one of the smaller, which passes what a table may have
/// read in advance. Gives the glyphs of `text`.
fn bounded(
    name: &str,
    sizes: [usize; 2],
    text: &str,
    font: impl Fn(usize) -> FaceInstance,
) -> Vec<u16> {
    let fonts = sizes.map(font);
    let [small, large] = fonts.map(|font| {
        let case = Case::new(font, text);
        match Counter::open() {
            Ok(counter) => {
                let (instructions, glyphs) = counter.count(|| case.shape(text));
                (counter.trouble().map(|()| instructions), glyphs)
            }
            Err(why) => (Err(why), case.shape(text)),
        }
    });
    match (small.0, large.0) {
        (Ok(before), Ok(after)) => {
            println!("{name}: {before} and {after} instructions");
            let most = GROWTH * before as f64;
            assert!(after as f64 <= most, "{name}: {after} after {before}");
        }
        (Err(why), _) | (_, Err(why)) => println!("work not measured: {why}"),
    }
    ids(&large.1)
}

/// A lookup of `kind` whose 8.000 subtables are all one, for another letter than
/// those of the text.
fn crowd(kind: u16, subtable: Table) -> Table {
    lookup(kind, 0, vec![subtable; 8_000])
}

/// Many lookups that are one and the same, each with many subtables that are one.
#[test]
fn lookups_that_share_their_bytes() {
    let pair = subtable(B, B, [Is(4), Is(0), Is(1), Is(0)]);
    let cases = [
        (
            "substitutions",
            gsub as fn(_, _) -> _,
            crowd(1, substitute(B, C)),
        ),
        ("pairs", gpos, crowd(2, pair)),
        (
            "extensions",
            gsub,
            crowd(7, [vec![1, 1, 0, 8], substitute(B, C)].concat()),
        ),
        (
            "null subtables",
            gsub,
            [vec![1, 0, 8_000], vec![0; 8_000]].concat(),
        ),
        ("unknown subtables", gsub, crowd(300, substitute(B, C))),
    ];
    for (name, tables, lookup) in cases {
        let font = |lookups| font(&[tables(lookups, vec![lookup.clone(); lookups])]);
        assert_eq!(bounded(name, [2_000, 4_000], "a", font), [A], "{name}");
    }
}

/// Records of feature variations that share one set of conditions, of which the
/// last does not hold.
#[test]
fn records_that_share_their_conditions() {
    let glyphs = bounded("conditions", [40, 4_000], "a", |records| {
        let wide = |value: usize| [(value >> 16) as u16, value as u16];
        let count = 8_000;
        let (set, holds) = (8 + 8 * records, 2 + 4 * count);
        let mut variations = [vec![1, 0], wide(records).to_vec()].concat();
        variations.extend((0..records).flat_map(|_| [wide(set), [0; 2]].concat()));
        variations.push(count as u16);
        let conditions = (0..count).map(|at| if at + 1 < count { holds } else { holds + 8 });
        variations.extend(conditions.flat_map(wide));
        variations.extend([1, 0, 0xC000, 0x4000, 1, 0, 0xC000, 0xC000]);
        // The two values behind the header hold where the variations begin.
        let (_, mut layout) = gsub(1, vec![lookup(1, 0, vec![substitute(A, C)])]);
        let head = [1, 1, layout[2] + 4, layout[3] + 4, layout[4] + 4];
        layout.truncate(1 << 10);
        let at = 2 * (layout.len() + 2);
        let table = [&head[..], &wide(at), &layout[5..], &variations].concat();
        // Each byte more would allow more to be asked.
        let table = [table, vec![0; 1 << 17]].concat()[..1 << 17].to_vec();
        font(&[(b"GSUB", table)])
    });
    assert_eq!(glyphs, [C]);
}

/// Counts of 65.535 in a table of a few bytes.
#[test]
fn counts_past_the_end() {
    let of = |values: &[u16]| table(values.iter().map(|&value| Is(value)));
    for (name, lookup) in [
        ("subtables", of(&[1, 0, 0xFFFF, 8])),
        (
            "glyphs",
            lookup(1, 0, vec![vec![2, 6, 0xFFFF, 1, 0xFFFF, A]]),
        ),
        (
            "ranges",
            lookup(1, 0, vec![vec![1, 6, 2, 2, 0xFFFF, A, A, 0]]),
        ),
        (
            "pieces",
            lookup(2, 0, vec![vec![1, 8, 1, 14, 1, 1, A, 0xFFFF, C]]),
        ),
        (
            "rules",
            lookup(5, 0, vec![vec![1, 8, 1, 14, 1, 1, A, 0xFFFF, 1]]),
        ),
        (
            "columns",
            lookup(5, 0, vec![vec![3, 0xFFFF, 0xFFFF, 8, 1, 1, A]]),
        ),
    ] {
        let font = |_| {
            let (tag, mut table) = gsub(1, vec![lookup.clone()]);
            // Without what pads it behind the lookup.
            let end = usize::from(table[4]) / 2 + 2 + lookup.len();
            table.truncate(end);
            font(&[(tag, table)])
        };
        assert_eq!(bounded(name, [0, 1], "a", font), [A], "{name}");
    }
}

/// Lookups that call themselves or the next one, twice at every level, down to one
/// that does nothing.
#[test]
fn deep_chains() {
    let empty = || lookup(1, 0, vec![vec![0]; 8_000]);
    let null = || [vec![1, 0, 8_000], vec![0; 8_000]].concat();
    let extended = || crowd(7, [vec![1, 1, 0, 8], substitute(B, C)].concat());
    let not_there = || of_sets(0xFFFF);
    let cases: [(&str, &dyn Fn() -> Table); 4] = [
        ("empty subtables", &empty),
        ("null subtables", &null),
        ("extensions for others", &extended),
        ("rules that are not there", &not_there),
    ];
    for (name, last) in cases {
        let font = |_| {
            let mut lookups: Vec<Table> = (1..20)
                .map(|next| lookup(5, 0, vec![applying(A, next, 2)]))
                .collect();
            lookups.push(last());
            let (tag, mut table) = gsub(1, lookups);
            if name.contains("not there") {
                // Nothing behind the last offset, which leads outside.
                let end = table.iter().rposition(|&value| value != 0);
                table.truncate(end.map_or(0, |end| end + 1));
            }
            font(&[(tag, table)])
        };
        assert_eq!(bounded(name, [0, 1], "a", font), [A], "{name}");
    }
    let itself = |_| font(&[gsub(1, vec![lookup(5, 0, vec![applying(A, 0, 2)])])]);
    assert_eq!(bounded("itself", [0, 1], "a", itself), [A]);
    // A lookup that is none, named again and again.
    let none = |_| {
        font(&[gsub(
            1,
            vec![lookup(5, 0, vec![applying(A, 9, 60_000 / 4)])],
        )])
    };
    assert_eq!(bounded("no lookup", [0, 1], "a", none), [A]);
}

/// A lookup of contexts, whose rules for the letter all stand at `offset`.
fn of_sets(offset: u16) -> Table {
    let set = [vec![8_000], vec![offset; 8_000]].concat();
    lookup(5, 0, vec![subtable(A, A, [Is(1), At(set)])])
}

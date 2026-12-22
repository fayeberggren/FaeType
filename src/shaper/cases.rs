//! Runs the cases of `tests/data/shaping` that show lookups, and compares all
//! that the result has, but offsets only where `GPOS` gives them. What other
//! parts of the shaper do is here in the shortest form that these small fonts
//! need.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use super::check::check;
use super::position::{place, settle};
use super::rules::try_at;
use super::*;
use crate::face::Face;
use crate::tables::layout::Table;
use crate::tables::u32_at;
use crate::unicode::props::{GeneralCategory, get};

/// The features that are on by default, `None` for the one that draws.
const ON: [(&[u8; 4], Option<u32>); 7] = [
    (b"calt", Some(1)),
    (b"ccmp", Some(1)),
    (b"dist", Some(1)),
    (b"kern", Some(1)),
    (b"mark", Some(1)),
    (b"mkmk", Some(1)),
    (b"rand", None),
];

/// The glyphs of the fonts behind `.notdef`, a to z and x0 to x9.
const NAMED: [&str; 16] = [
    "acute", "grave", "below", "circle", "stem", "space", "zwj", "zwnj", "cgj", "alf", "bet",
    "gaml", "delt", "he", "wau", "dotted",
];

pub(super) fn name(glyph: u16) -> String {
    match glyph {
        0 => ".notdef".into(),
        1..=26 => char::from(b'a' + glyph as u8 - 1).into(),
        27..=36 => format!("x{}", glyph - 27),
        _ => NAMED
            .get(usize::from(glyph) - 37)
            .map_or_else(|| format!("glyph {glyph}"), |&name| name.into()),
    }
}

/// What `--features` asks of `GSUB` and `GPOS`: a switch for each request, and
/// for each feature that is on by default elsewhere.
fn recipe(tables: [Option<&[u8]>; 2], requests: &str, characters: usize) -> (Recipe, Vec<u32>) {
    // Tag, value or `None` to draw, characters.
    let mut settings: Vec<(Tag, Option<u32>, Range<usize>)> = Vec::new();
    for (tag, value) in ON {
        settings.push((Tag::new(tag), value, 0..characters));
    }
    let named = settings.len();
    for request in requests.split(',').filter(|request| !request.is_empty()) {
        let (request, value) = match (request.strip_prefix('-'), request.split_once('=')) {
            (Some(tag), _) => (tag, 0),
            (_, Some((tag, value))) => (tag, value.parse().expect("a number")),
            _ => (request, 1),
        };
        let range = request.split_once('[').map(|(_, range)| {
            let range = range
                .trim_end_matches(']')
                .split_once(':')
                .expect("a range");
            range.0.parse().unwrap()..range.1.parse().unwrap()
        });
        let tag = Tag(request.as_bytes()[..4].try_into().expect("a tag"));
        settings.push((tag, Some(value), range.unwrap_or(0..characters)));
    }
    let mut switches = vec![0; characters];
    for (at, (tag, _, range)) in settings.iter().enumerate() {
        for switches in &mut switches[range.clone()] {
            // The last setting of a feature holds.
            for (other, _) in settings
                .iter()
                .enumerate()
                .filter(|(_, other)| other.0 == *tag)
            {
                *switches &= !(1 << other);
            }
            *switches |= 1 << at;
        }
    }

    let (mut entries, mut choices, mut placing) = (Vec::new(), Vec::new(), 0);
    for (positions, data) in tables.into_iter().enumerate() {
        if positions == 1 {
            placing = entries.len() as u16;
        }
        let Some(table) = data.map(|data| Table::parse(data).expect("a sound table")) else {
            continue;
        };
        for lookup in 0..table.lookup_count() {
            let has = |tag: Tag| {
                (0..table.feature_count()).any(|index| {
                    let feature = table.feature(index).expect("a sound feature");
                    let mut lookups = feature.lookups();
                    table.feature_tag(index) == Ok(tag) && lookups.any(|own| own == lookup)
                })
            };
            let first = choices.len() as u16;
            let on = |(_, setting): &(usize, &(Tag, Option<u32>, Range<usize>))| {
                setting.1 != Some(0) && has(setting.0)
            };
            let on: Vec<_> = settings.iter().enumerate().filter(on).collect();
            for (at, setting) in on
                .iter()
                .rev()
                .filter(|(at, setting)| *at >= named || setting.1.is_none())
            {
                choices.push(Choice {
                    switch: 1 << at,
                    alternate: setting.1,
                });
            }
            choices.push(Choice {
                switch: 0,
                alternate: Some(1),
            });
            // S5.
            let marks = |tag: Tag| [b"mark", b"mkmk"].contains(&&tag.0);
            let (input, around) = match positions {
                0 => (!(hidden::ZWNJ | hidden::FIXED), !hidden::FIXED),
                _ if on.iter().any(|(_, setting)| marks(setting.0)) => (!hidden::ZWJ, !0),
                _ => (!0, !0),
            };
            if !on.is_empty() {
                entries.push(Entry {
                    lookup,
                    switches: on.iter().map(|(at, _)| 1 << at).sum(),
                    input,
                    around,
                    inside: false,
                    choices: first..choices.len() as u16,
                });
            }
        }
    }
    let recipe = Recipe {
        placing,
        entries,
        choices,
        ..tests::recipe()
    };
    (recipe, switches)
}

/// Where the table `tag` stands in the font `data`.
fn place_of(data: &[u8], tag: &[u8; 4]) -> Option<Range<usize>> {
    let entry = data.windows(4).position(|bytes| bytes == tag)?;
    let number = |at| u32_at(data, at).expect("a number") as usize;
    let start = number(entry + 8);
    Some(start..start + number(entry + 12))
}

/// The records that `text` is read into, with its characters as clusters.
fn read(job: &mut Job, text: &[char], switches: &[u32]) {
    let mut cluster = 0;
    for (at, &character) in text.iter().enumerate() {
        let properties = get(character);
        let mark = matches!(
            properties.general_category,
            GeneralCategory::Mn | GeneralCategory::Mc | GeneralCategory::Me
        );
        let tag = ('\u{E0020}'..='\u{E007F}').contains(&character);
        if !(mark || tag || character == '\u{200D}') {
            cluster = at as u32;
        }
        let class_of = |at: usize| {
            text.get(at)
                .map_or(0, |&c| get(c).canonical_combining_class)
        };
        let hidden = match character {
            _ if !properties.default_ignorable => 0,
            '\u{200D}' => hidden::ZWJ,
            '\u{200C}' => hidden::ZWNJ,
            _ if tag => hidden::FIXED,
            '\u{34F}' if at > 0 && (1..class_of(at - 1)).contains(&class_of(at + 1)) => {
                hidden::FIXED
            }
            _ => hidden::OTHER,
        };
        let space = || {
            job.instance
                .glyph(' ')
                .filter(|_| character.is_whitespace())
        };
        let glyph = job.instance.glyph(character).or_else(space).unwrap_or(0);
        let class = match job.gdef.has_glyph_classes() {
            true => job.gdef.glyph_class(glyph),
            false if properties.general_category == GeneralCategory::Mn && hidden == 0 => {
                glyph_class::MARK
            }
            false => glyph_class::BASE,
        };
        job.row.push(Record {
            character,
            cluster,
            switches: switches[at],
            advance: UNKNOWN,
            glyph,
            class: class as u8,
            attachment: job.gdef.mark_class(glyph) as u8,
            hidden,
            ..Record::default()
        });
    }
}

/// Runs `entries` over the row, each over all of it (S1).
pub(super) fn walk(job: &mut Job, entries: Range<usize>) {
    for entry in entries {
        job.entry = entry as u16;
        let lookup = job.recipe.entries[entry].lookup;
        let Some(layout) = job.layout() else {
            return;
        };
        let own = layout.lookups.list[usize::from(lookup)];
        let tries = |job: &Job, place| {
            let view = job.input(&own);
            view.is_on(&job.row[place]) && !view.passes(&job.row[place])
        };
        if own.kind == 8 && job.entry < job.recipe.placing {
            for place in (0..job.row.len()).rev() {
                if tries(job, place) {
                    try_at(job, lookup, place, None, 0);
                }
            }
            continue;
        }
        let mut place = 0;
        while place < job.row.len() {
            place = match tries(job, place) {
                true => {
                    let tried = try_at(job, lookup, place, None, 0);
                    if tried.matched { tried.on } else { place + 1 }
                }
                false => place + 1,
            };
        }
    }
}

/// Calls `then` with a job for the face in `data` and `text`, which it has read
/// and shapes by `options`. The bytes of the tables go through `damage` once
/// they are checked.
pub(super) fn with_text<T>(
    mut data: Vec<u8>,
    mut damage: impl FnMut(&mut [u8]),
    options: &str,
    text: &[char],
    then: impl FnOnce(&mut Job) -> T,
) -> T {
    let option = |name| {
        options
            .split(' ')
            .find_map(|option| option.strip_prefix(name))
    };
    let read_face = |data: Vec<u8>| Face::parse(Cow::Owned(data), 0).expect("a sound font");
    let checked = check(&read_face(data.clone()).font());
    let places = [b"GSUB", b"GPOS"].map(|tag| place_of(&data, tag));
    let tables = [0, 1].map(|at| places[at].clone().map(|place| &data[place]));
    let requests = option("--features=").unwrap_or("");
    let (mut recipe, switches) = recipe(tables, requests, text.len());
    for place in places.into_iter().flatten() {
        damage(&mut data[place]);
    }
    let weight = option("--variations=wght=").map(|value| value.parse().expect("a weight"));
    let settings = weight.map(|weight| (Tag::new(b"wght"), weight));
    let instance = FaceInstance::new(Arc::new(read_face(data)), settings.as_slice());
    let native = native_direction(get(text[0]).script).expect("a direction");
    recipe.shaped = native;
    let run = Run {
        text: "",
        range: 0..0,
        script: Script::Latin,
        language: "",
        direction: native,
        size: option("--font-ppem=").map_or(0, |size| size.parse().expect("a size")),
    };
    let (work, mut scratch) = (Work::of_run(text.len()), Scratch::default());
    let mut job = Job::new(&instance, &run, &[], &checked, &recipe, &work, &mut scratch);
    read(&mut job, text, &switches);
    if native == Direction::LeftToRight && option("--direction=") == Some("rtl") {
        job.row.turn_clusters();
    }
    let result = then(&mut job);
    assert!(job.taken.is_empty());
    result
}

/// Shapes what [`with_text`] has read.
pub(super) fn shape(job: &mut Job) {
    let placing = usize::from(job.recipe.placing);
    walk(job, 0..placing);
    place(job);
    walk(job, placing..job.recipe.entries.len());
    settle(job);
}

/// The result as the cases have it, name=cluster@offset+advance#flag for each
/// glyph in the order of the page, without offsets if `GPOS` doesn't count.
fn shown(job: &Job) -> String {
    let records: Vec<Record> = (0..job.row.len()).map(|place| job.row[place]).collect();
    let mut shown = Vec::new();
    for cluster in records.chunk_by(|a, b| a.cluster == b.cluster) {
        let flagged = cluster.iter().any(|record| record.is(history::UNSAFE));
        for record in cluster {
            let glyph = &job.placed[shown.len()];
            let name = if record.hidden != 0 {
                "space".into()
            } else {
                name(record.glyph)
            };
            let offset = match (glyph.x_offset, glyph.y_offset) {
                (0, 0) => String::new(),
                _ if job.gpos.is_none() => String::new(),
                (x, y) => format!("@{x},{y}"),
            };
            let flag = if flagged { "#1" } else { "" };
            let (cluster, advance) = (record.cluster, glyph.x_advance);
            shown.push(format!("{name}={cluster}{offset}+{advance}{flag}"));
        }
    }
    if job.recipe.shaped == Direction::RightToLeft {
        shown.reverse();
    }
    format!("[{}]", shown.join("|"))
}

/// An expected output without its offsets.
fn without_offsets(output: &str) -> String {
    let parts = output.split_inclusive(['@', '+']);
    let kept = parts.map(|part| match part.strip_suffix('+') {
        // An offset, if it doesn't follow a cluster.
        Some(offset) if offset.contains(',') => "+",
        _ => part.trim_end_matches('@'),
    });
    kept.collect()
}

/// Lines that show what isn't here, by a part of them.
const LEFT_OUT: [&str; 3] = [
    // The order of marks.
    "/ligature-mn-first.ttf;--show-flags;U+007A,U+0301,U+0323;",
    // The width of a space that the font lacks.
    "/ligature-space.ttf;--show-flags;U+2003,U+0061;",
    // The advance of a mark that is placed without `GPOS`.
    "/class-unicode.ttf;--show-flags --features=ss01;U+0062,U+1D165,",
];

/// Calls `then` with each line that is shown here: the line, its font, options,
/// characters and expected output.
fn each_case(mut then: impl FnMut(&str, &[u8], &str, &[char], &str)) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/shaping");
    for file in [
        "engine/tests/engine-classes",
        "engine/tests/engine-skipping",
        "engine/tests/engine-ligatures",
        "engine/tests/engine-replacements",
        "engine/tests/engine-clusters",
        "engine/tests/engine-contexts",
        "engine/tests/engine-values",
        "engine/tests/engine-cursive",
        "engine/tests/engine-marks",
        "rules/tests/rules-letters",
        "rules/tests/rules-nested",
        "rules/tests/rules-formats",
    ] {
        let file = folder.join(file).with_extension("tests");
        let lines = std::fs::read_to_string(&file).expect("a file of cases");
        for line in lines.lines().filter(|line| !line.starts_with('#')) {
            if LEFT_OUT.iter().any(|part| line.contains(part)) {
                continue;
            }
            let [font, options, text, output] = line.split(';').collect::<Vec<_>>()[..] else {
                panic!("{line}");
            };
            let data = std::fs::read(file.with_file_name(font)).expect("a font");
            let character = |code: &str| {
                let code = u32::from_str_radix(code.trim_start_matches("U+"), 16);
                char::from_u32(code.expect("a number")).expect("a character")
            };
            let text: Vec<char> = text.split(',').map(character).collect();
            then(line, &data, options, &text, output);
        }
    }
}

#[test]
fn lookups_give_the_glyphs_of_the_cases() {
    let (mut ran, mut wrong) = (0, String::new());
    each_case(|line, data, options, text, output| {
        let (shaped, placed) = with_text(
            data.to_vec(),
            |_| (),
            options,
            text,
            |job| {
                shape(job);
                (shown(job), job.gpos.is_some())
            },
        );
        ran += 1;
        let same = match placed {
            true => shaped == output,
            false => shaped == without_offsets(output),
        };
        if !same {
            wrong += &format!("{line}\n    gave {shaped}\n");
        }
    });
    assert!(wrong.is_empty(), "\n{wrong}");
    assert_eq!(ran, 413);
}

#[test]
fn damaged_lookups_only_give_other_glyphs() {
    let mut random = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = |end: usize| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        (random % end as u64) as usize
    };
    each_case(|_, data, options, text, _| {
        for _ in 0..20 {
            let damage = |table: &mut [u8]| {
                for _ in 0..4 {
                    table[below(table.len())] = [0, 1, 2, 0x7F, 0xFF][below(5)];
                }
            };
            with_text(data.to_vec(), damage, options, text, shape);
        }
    });
}

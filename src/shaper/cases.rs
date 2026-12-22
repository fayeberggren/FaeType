//! Runs the cases of `tests/data/shaping` that show lookups of `GSUB`, and
//! compares glyphs, clusters and flags. What other parts of the shaper do is
//! here in the shortest form that these small fonts need.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use super::check::check;
use super::substitute::substitute;
use super::*;
use crate::face::Face;
use crate::tables::layout::Table;
use crate::tables::{from, u32_at};
use crate::unicode::props::{GeneralCategory, get};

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

/// What `--features` asks of `GSUB`: a switch for each request, and one for
/// what is on by default elsewhere.
fn recipe(gsub: &[u8], requests: &str, characters: usize) -> (Recipe, Vec<u32>) {
    // Tag, value or `None` to draw, characters.
    let mut settings: Vec<(Tag, Option<u32>, Range<usize>)> = Vec::new();
    for tag in [b"calt", b"rand"] {
        let value = (tag == b"calt").then_some(1);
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

    let table = Table::parse(gsub).expect("a sound table");
    let (mut entries, mut choices) = (Vec::new(), Vec::new());
    for lookup in 0..table.lookup_count() {
        let has = |tag: Tag| {
            (0..table.feature_count()).any(|index| {
                let feature = table.feature(index).expect("a sound feature");
                table.feature_tag(index) == Ok(tag) && feature.lookups().any(|own| own == lookup)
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
        if !on.is_empty() {
            entries.push(Entry {
                lookup,
                switches: on.iter().map(|(at, _)| 1 << at).sum(),
                input: hidden::ZWJ | hidden::OTHER,
                around: hidden::ZWJ | hidden::ZWNJ | hidden::OTHER,
                inside: false,
                choices: first..choices.len() as u16,
            });
        }
    }
    let recipe = Recipe {
        placing: entries.len() as u16,
        entries,
        choices,
        ..tests::recipe()
    };
    (recipe, switches)
}

/// Where `GSUB` stands in the font `data`.
fn gsub(data: &[u8]) -> Range<usize> {
    let entry = data.windows(4).position(|tag| tag == b"GSUB");
    let entry = entry.expect("a table");
    let number = |at| u32_at(data, at).expect("a number") as usize;
    let start = number(entry + 8);
    start..start + number(entry + 12)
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
            glyph,
            class: class as u8,
            attachment: job.gdef.mark_class(glyph) as u8,
            hidden,
            ..Record::default()
        });
    }
}

/// Tries `lookup` at the glyph at `place`.
fn try_at(job: &mut Job, lookup: u16, place: Place) -> Tried {
    let layout = job.layout().expect("a table");
    let lookup = &layout.lookups.list[usize::from(lookup)];
    let mut saw = Saw::First;
    for subtable in layout.lookups.subtables_of(lookup) {
        let index = subtable.coverage.and_then(|at| {
            let glyphs = from(layout.data, at.get() as usize).ok()?;
            coverage(glyphs, job.row[place].glyph)
        });
        if let Some(index) = index {
            let data = &layout.data[subtable.at as usize..];
            let tried = substitute(job, lookup, data, index, place);
            saw = saw.max(tried.saw);
            if tried.matched {
                return tried;
            }
        }
    }
    Tried {
        matched: false,
        saw,
        on: place + 1,
        sum: 0,
    }
}

/// Runs each entry over the row (S1).
fn walk(job: &mut Job) {
    let Some(gsub) = job.gsub else {
        return;
    };
    for entry in 0..job.recipe.placing {
        job.entry = entry;
        let lookup = job.recipe.entries[usize::from(entry)].lookup;
        let own = gsub.lookups.list[usize::from(lookup)];
        let tries = |job: &Job, place| {
            let view = job.input(&own);
            view.is_on(&job.row[place]) && !view.passes(&job.row[place])
        };
        if own.kind == 8 {
            for place in (0..job.row.len()).rev() {
                if tries(job, place) {
                    try_at(job, lookup, place);
                }
            }
            continue;
        }
        let mut place = 0;
        while place < job.row.len() {
            place = match tries(job, place) {
                true => {
                    let tried = try_at(job, lookup, place);
                    if tried.matched { tried.on } else { place + 1 }
                }
                false => place + 1,
            };
        }
    }
}

/// `text` shaped with the face in `data`: glyphs, clusters and flags as the
/// cases have them. `None` if it needs a context. The bytes of `GSUB` go through
/// `damage` once they are checked.
fn shape(
    mut data: Vec<u8>,
    damage: impl FnOnce(&mut [u8]),
    options: &str,
    text: &[char],
) -> Option<Vec<(String, u32, bool)>> {
    let option = |name| {
        options
            .split(' ')
            .find_map(|option| option.strip_prefix(name))
    };
    let read_face = |data: Vec<u8>| Face::parse(Cow::Owned(data), 0).expect("a sound font");
    let checked = check(&read_face(data.clone()).font());
    let gsub = gsub(&data);
    let gsub = &mut data[gsub];
    let (recipe, switches) = recipe(gsub, option("--features=").unwrap_or(""), text.len());
    damage(gsub);
    let face = Arc::new(read_face(data));
    let instance = FaceInstance::new(face, &[]);
    let run = Run {
        text: "",
        range: 0..0,
        script: Script::Latin,
        language: "",
        direction: Direction::LeftToRight,
        size: 0,
    };
    let lookups = checked.gsub.iter().flat_map(|gsub| &gsub.list);
    if lookups.zip(0..).any(|(lookup, number)| {
        matches!(lookup.kind, 5 | 6) && recipe.entries.iter().any(|entry| entry.lookup == number)
    }) {
        return None;
    }
    let (work, mut scratch) = (Work::of_run(text.len()), Scratch::default());
    let mut job = Job::new(&instance, &run, &[], &checked, &recipe, &work, &mut scratch);
    read(&mut job, text, &switches);
    let turned = option("--direction=") == Some("rtl");
    if turned {
        job.row.turn_clusters();
    }
    walk(&mut job);
    assert!(job.taken.is_empty() && work.allows(job.row.len()));

    let records: Vec<Record> = (0..job.row.len()).map(|place| job.row[place]).collect();
    let same = |a: &Record, b: &Record| a.cluster == b.cluster;
    let mut shown = Vec::new();
    for cluster in records.chunk_by(same) {
        let flagged = cluster.iter().any(|record| record.is(history::UNSAFE));
        for record in cluster {
            let hidden = if record.hidden != 0 {
                "space".into()
            } else {
                name(record.glyph)
            };
            shown.push((hidden, record.cluster, flagged));
        }
    }
    Some(shown)
}

/// The glyphs of an expected output: name=cluster@offset+advance#flag. The flag
/// is `None` on a glyph with an offset, where `GPOS` may have set it.
fn expected(output: &str) -> Vec<(String, u32, Option<bool>)> {
    let glyphs = output.trim_matches(['[', ']']).split('|');
    let glyph = |glyph: &str| {
        let (name, rest) = glyph.split_once('=').expect("a cluster");
        let end = rest.find(['@', '+']).expect("an advance");
        (
            name.to_owned(),
            rest[..end].parse().expect("a number"),
            (!rest.contains('@')).then_some(rest.ends_with("#1")),
        )
    };
    glyphs
        .filter(|glyph| !glyph.is_empty())
        .map(glyph)
        .collect()
}

/// Lines that show what isn't here, by a part of them.
const LEFT_OUT: [&str; 4] = [
    // The order of marks.
    "/ligature-mn-first.ttf;--show-flags;U+007A,U+0301,U+0323;",
    // `GPOS`.
    "/hidden.ttf;--show-flags;U+0071,",
    "/hidden.ttf;--show-flags;U+0073,",
    "/member-context-skipped.ttf;--show-flags --features=ss02;",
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
        "rules/tests/rules-letters",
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
        let Some(shaped) = shape(data.to_vec(), |_| (), options, text) else {
            return;
        };
        ran += 1;
        let expected = expected(output);
        let same = shaped.iter().zip(&expected).all(|(shaped, expected)| {
            let flag = expected.2.unwrap_or(shaped.2);
            (&shaped.0, shaped.1, shaped.2) == (&expected.0, expected.1, flag)
        });
        if shaped.len() != expected.len() || !same {
            wrong += &format!("{line}\n    gave {shaped:?}\n");
        }
    });
    assert!(wrong.is_empty(), "\n{wrong}");
    assert_eq!(ran, 134);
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
            let damage = |gsub: &mut [u8]| {
                for _ in 0..4 {
                    gsub[below(gsub.len())] = [0, 1, 2, 0x7F, 0xFF][below(5)];
                }
            };
            shape(data.to_vec(), damage, options, text);
        }
    });
}

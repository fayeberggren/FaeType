//! `BASE` tables against HarfBuzz's reading of them, which
//! `tools/base-reference.lua` writes into `target/data/baselines/`: every
//! HarfBuzz API test font, in-house shaping font, and text-rendering-tests
//! font with a `BASE` table, among them subsets of Noto Sans CJK, variable
//! in CFF2 and in TrueType outlines, and of Noto Serif HK, Source Sans Pro,
//! and Adobe's variable prototype.
//!
//! At each location the reference lists, at a size of the face's units
//! per em, so that coordinates are font units, for each axis: its baseline
//! tags and scripts in order, as the reference tool reads them from the
//! table's bytes, since HarfBuzz has no call that lists them; and for each
//! script it lists, `DFLT`, and a
//! script no table lists, each read as HarfBuzz reads a script, from its
//! own record, else `DFLT`'s: the coordinate of each baseline tag, or its
//! absence, within the 1/64 unit the reference gives, and the min/max
//! extents for the default language and each language system, both or
//! neither, but for [`ONE_SIDED`]. A font whose face FæType rejects, such
//! as `base-minmax.ttf`, which has no `hmtx`, is read through its table
//! directory at its default location only; every reference file must name a
//! font one of the two reads, and the reference must hold at least
//! [`MIN_FILES`] files.
//!
//! A suite whose data is absent prints "not run".

mod common;

use std::borrow::Cow;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance};
use faetype::tables::base::{self, Axis, BaseAxis, BaseScript, BaseTable};
use faetype::tables::{Directory, Font, Tag};

use common::number;

/// The sets of the reference and the directories of their fonts under
/// `target/data/`.
const SETS: [(&str, &str); 3] = [
    ("api", "harfbuzz/test/api/fonts"),
    ("in-house", "harfbuzz/test/shape/data/in-house/fonts"),
    (
        "text-rendering-tests",
        "harfbuzz/test/shape/data/text-rendering-tests/fonts",
    ),
];

/// The fewest reference files: the 13 fonts with `BASE` tables at
/// HarfBuzz's pinned commit.
const MIN_FILES: usize = 13;

/// The font whose table gives some languages one extent without the other:
/// HarfBuzz then gives neither, and FæType the one.
const ONE_SIDED: &str = "api/base-missing-minmax.ttf";

/// How far a coordinate may differ from the reference's, which HarfBuzz
/// rounds to 1/64 unit.
const TOLERANCE: f32 = 1.0 / 64.0 + 1e-3;

struct Report {
    passed: usize,
    failed: Vec<String>,
}

impl Report {
    /// Records one check's result. O(name).
    fn check(&mut self, name: impl std::fmt::Display, result: Result<(), String>) {
        match result {
            Ok(()) => self.passed += 1,
            Err(reason) => self.failed.push(format!("{name}: {reason}")),
        }
    }
}

/// A tag as the reference writes it, a space as `_`. O(1).
fn tag(text: &str) -> Result<Tag, String> {
    let bytes: [u8; 4] = text
        .replace('_', " ")
        .as_bytes()
        .try_into()
        .map_err(|_| format!("a tag: {text}"))?;
    Ok(Tag(bytes))
}

/// A coordinate, or `None` for `none`. O(1).
fn value(text: &str) -> Result<Option<f32>, String> {
    match text {
        "none" => Ok(None),
        _ => text
            .parse::<f32>()
            .map(Some)
            .map_err(|e| format!("{text}: {e}")),
    }
}

/// Whether `found` is `expected`, within [`TOLERANCE`]. O(1).
fn same(found: Option<f32>, expected: Option<f32>) -> bool {
    match (found, expected) {
        (Some(found), Some(expected)) => (found - expected).abs() <= TOLERANCE,
        (None, None) => true,
        _ => false,
    }
}

/// Where a font's `BASE` table is read from.
enum Source {
    Face(Arc<Face>),
    /// For a font whose face FæType rejects: the table, which `check`
    /// accepted, and the font's units per em.
    Table(Vec<u8>, u16),
}

/// What a reference line is checked against: the face at its location,
/// the axis, and the script, as the lines before it set them.
#[derive(Default)]
struct Place {
    instance: Option<FaceInstance>,
    at: String,
    axis: Option<char>,
    script: Option<Tag>,
}

/// The axis `name` of the table of `source`, of `place`'s instance for a
/// face, at a size of its units per em. O(1).
fn axis<'a>(source: &'a Source, place: &'a Place, name: char) -> Option<BaseAxis<'a>> {
    let table = match source {
        Source::Face(face) => place
            .instance
            .as_ref()?
            .base(f32::from(face.units_per_em()))?,
        Source::Table(data, upem) => BaseTable::new(data, *upem, f32::from(*upem), None, &[]),
    };
    table.axis(match name {
        'h' => Axis::Horizontal,
        _ => Axis::Vertical,
    })
}

/// How a font that `Face::parse` rejects is read: its `BASE` table through
/// its table directory, with the units per em of its `head`, when `check`
/// accepts the table. O(t log t + n) for t tables and n bytes of `BASE`.
fn table_source(bytes: &[u8]) -> Option<Source> {
    let directory = Directory::parse(bytes, 0).ok()?;
    let font = Font::new(bytes, &directory);
    let table = font.table(Tag(*b"BASE"))?;
    let head = font.table(Tag(*b"head"))?;
    let upem = u16::from_be_bytes([*head.get(18)?, *head.get(19)?]);
    base::check(table).ok()?;
    Some(Source::Table(table.to_vec(), upem))
}

/// Script `script` of `axis` as HarfBuzz reads it: its record, else
/// `DFLT`'s. O(log s).
fn script<'a>(axis: &BaseAxis<'a>, script: Tag) -> Option<BaseScript<'a>> {
    axis.script(script).or_else(|| axis.script(base::DFLT))
}

/// Checks the reference of `source`'s file, `text`, into `report`. O(n
/// log t) for n lines and t tags.
fn compare(name: &str, source: &Source, text: &str, report: &mut Report) -> Result<(), String> {
    let mut place = Place::default();
    let mut index = None;
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        match fields[0] {
            "face" => {
                index = Some(fields[1].to_owned());
            }
            "location" => {
                let mut settings = Vec::new();
                for setting in fields[1..].iter().filter(|s| !s.is_empty()) {
                    let (axis, value) = setting.split_once('=').ok_or("a setting")?;
                    let axis = u32::from_str_radix(axis, 16).map_err(|e| e.to_string())?;
                    let value: f32 = value.parse().map_err(|e| format!("{value}: {e}"))?;
                    settings.push((Tag(axis.to_be_bytes()), value));
                }
                match index.as_deref() {
                    Some("0") => {}
                    Some(other) => return Err(format!("face {other}, of a collection")),
                    None => return Err("a location before its face".into()),
                }
                place.at = format!("{name} at {settings:?}");
                match source {
                    Source::Face(face) => {
                        let instance = FaceInstance::new(face.clone(), &settings);
                        if instance.base(16.0).is_none() {
                            report.check(&place.at, Err("no BASE table".into()));
                        }
                        place.instance = Some(instance);
                    }
                    Source::Table(..) if !settings.is_empty() => {
                        return Err("a location of a face FæType rejects".into());
                    }
                    Source::Table(..) => {}
                }
            }
            "axis" => {
                place.axis = fields[1].chars().next();
                place.script = None;
            }
            "tags" | "scripts" => {
                let found: Vec<Tag> = match axis(source, &place, place.axis.unwrap_or('h')) {
                    Some(axis) if fields[0] == "tags" => axis.baseline_tags().collect(),
                    Some(axis) => axis.script_tags().collect(),
                    None => Vec::new(),
                };
                let expected = fields[1..]
                    .iter()
                    .map(|t| tag(t))
                    .collect::<Result<Vec<Tag>, String>>()?;
                let result = if found == expected {
                    Ok(())
                } else {
                    Err(format!("{found:?}, not {expected:?}"))
                };
                report.check(format_args!("{}: axis {line}", place.at), result);
            }
            "script" => place.script = Some(tag(fields[1])?),
            "baseline" | "extents" => {
                let script_tag = place.script.ok_or("a value before its script")?;
                let axis = axis(source, &place, place.axis.ok_or("a value before its axis")?);
                let record = axis.as_ref().and_then(|axis| script(axis, script_tag));
                let at = format_args!(
                    "{}: axis {} script {script_tag:?} {line}",
                    place.at,
                    place.axis.unwrap_or('?')
                )
                .to_string();
                if fields[0] == "baseline" {
                    let expected = value(fields.get(2).ok_or("a short line")?)?;
                    let baseline = tag(fields[1])?;
                    let found = record.and_then(|r| r.baseline(baseline));
                    let result = if same(found, expected) {
                        Ok(())
                    } else {
                        Err(format!("found {found:?}"))
                    };
                    report.check(at, result);
                } else {
                    let language = tag(fields[1])?;
                    let found = record.map(|r| r.min_max(Some(language), None));
                    let found = found.map_or((None, None), |m| (m.min, m.max));
                    let agrees = match fields[2] {
                        "none" if name == ONE_SIDED => found.0.is_none() || found.1.is_none(),
                        "none" => found == (None, None),
                        min => {
                            let max = fields.get(3).ok_or("a short line")?;
                            same(found.0, value(min)?) && same(found.1, value(max)?)
                        }
                    };
                    let result = if agrees {
                        Ok(())
                    } else {
                        Err(format!("found {found:?}"))
                    };
                    report.check(at, result);
                }
            }
            _ => return Err(format!("an unknown line: {line}")),
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let reference = data.join("baselines");
    if !reference.is_dir() {
        println!("baselines: not run: target/data/baselines is absent (tools/fetch-data.sh)");
        return ExitCode::SUCCESS;
    }
    let mut report = Report {
        passed: 0,
        failed: Vec::new(),
    };
    let (mut files, mut tables) = (0, 0);
    for (set, fonts) in SETS {
        let Ok(entries) = fs::read_dir(reference.join(set)) else {
            report.check(set, Err("no reference directory".into()));
            continue;
        };
        let mut names: Vec<String> = entries
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".txt"))
            .collect();
        names.sort();
        for file in names {
            files += 1;
            let font = file.trim_end_matches(".txt");
            let name = format!("{set}/{font}");
            let (Ok(text), Ok(bytes)) = (
                fs::read_to_string(reference.join(set).join(&file)),
                fs::read(data.join(fonts).join(font)),
            ) else {
                report.check(&name, Err("the font or its reference is unreadable".into()));
                continue;
            };
            let source = match Face::parse(Cow::Owned(bytes.clone()), 0) {
                Ok(face) => Source::Face(Arc::new(face)),
                Err(error) => match table_source(&bytes) {
                    Some(source) => {
                        tables += 1;
                        source
                    }
                    None => {
                        report.check(&name, Err(error.to_string()));
                        continue;
                    }
                },
            };
            if let Err(reason) = compare(&name, &source, &text, &mut report) {
                report.check(&name, Err(reason));
            }
        }
    }
    if files < MIN_FILES {
        report.check(
            "reference",
            Err(format!(
                "{} files, fewer than {}",
                number(files),
                number(MIN_FILES)
            )),
        );
    }
    for failure in &report.failed {
        println!("baselines: FAILED {failure}");
    }
    println!(
        "baselines: {} passed, {} failed, 0 not run, over {} fonts, {} read through their \
         table directory",
        number(report.passed),
        number(report.failed.len()),
        number(files),
        number(tables)
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

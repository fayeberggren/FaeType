//! Shaping conformance: HarfBuzz's shaping test data (`test/shape/data`,
//! fetched by `tools/fetch-data.sh harfbuzz`), used as data only
//! (`docs/design.md`, Tests), and files of the same form in
//! `tests/data/shaping`. Each line names a font, `hb-shape`
//! options, the input code points, and the expected glyphs, clusters, and
//! positions in `hb-shape`'s text format; FæType's output in that format
//! must match exactly.
//!
//! Files and lines outside what FæType implements or shapes are listed in
//! `EXCLUDED` and by option, each with its reason, and are counted apart
//! from passes: the tables FæType does not read, vertical and rotated
//! layout, other shaping backends, HarfBuzz output options, Zawgyi, and
//! Arabic presentation-form fallback, as `docs/design.md` excludes them.
//! Of the glyph flags only `unsafe to break` is compared: FæType keeps
//! neither `unsafe to concat` nor `safe to insert tatweel`.
//! FæType shapes in font units; at `--font-size`, the
//! suite scales the result by HarfBuzz's fixed-point rule, rounding a
//! left-to-right mark's offset before its base's advance is taken off it
//! as HarfBuzz does, which matches HarfBuzz but for `EXCLUDED_LINES`. The
//! extents a line expects of a colour face's glyphs, those of the bitmaps
//! and pictures they draw, are left out of the comparison: FæType gives
//! extents of outlines. Without the data the suite prints "not run".

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance};
use faetype::tables::cff::{Cff, Index};
use faetype::tables::{Tag, u16_at};
use faetype::unicode::props::{self, Script};

use super::common::number;
use super::shaper::{
    Direction, Feature, Run, ShapedRun, feature, is_default_ignorable, native_direction, shape,
};

/// Test files not run, each with its reason.
const EXCLUDED: &[(&str, &str)] = &[
    ("aat-kerx.tests", "kerx is not read (design.md, Tables)"),
    ("aat-trak.tests", "trak is not read (design.md, Tables)"),
    (
        "kern-format1.tests",
        "kern format 1 is not read (design.md, Tables)",
    ),
    ("MORT-1.tests", "mort is not read (design.md, Tables)"),
    ("vertical.tests", "vertical layout (design.md, Tests)"),
    ("rotation.tests", "rotated layout (design.md, Tests)"),
    (
        "coretext.tests",
        "another shaping backend (design.md, Tests)",
    ),
    (
        "directwrite.tests",
        "another shaping backend (design.md, Tests)",
    ),
    (
        "uniscribe.tests",
        "another shaping backend (design.md, Tests)",
    ),
    (
        "graphite2-clusters.tests",
        "another shaping backend (design.md, Tests)",
    ),
    ("kbts.tests", "another shaping backend (design.md, Tests)"),
    ("macos.tests", "another shaping backend (design.md, Tests)"),
    ("myanmar-zawgyi.tests", "Zawgyi Myanmar (design.md, Tests)"),
    (
        "arabic-fallback-shaping.tests",
        "Arabic presentation-form fallback (design.md, Tests)",
    ),
];

/// Fonts FæType does not open, by file name, each with its reason.
const EXCLUDED_FONTS: &[(&str, &str)] = &[
    (
        "DFONT.dfont",
        "a Mac resource-fork font, not a container FæType reads (design.md, Containers)",
    ),
    (
        "932ad5132c2761297c74e9976fe25b08e5ffa10b.ttf",
        "a face without hhea and hmtx, which FæType rejects (design.md, Failure modes)",
    ),
    (
        "7fb6608532fe39dd993eb3fc74e84256bd2d547e.ttf",
        "a face without head, hhea, and hmtx, which FæType rejects (design.md, Failure modes)",
    ),
];

/// Fonts whose lines are not run, by file name, each with its reason.
const EXCLUDED_FONT_LINES: &[(&str, &str)] = &[
    (
        "4e9f0bc6a8f25b5fd3547bbc17423ce8cedb915f.ttf",
        "FeatureVariations 1.1's lookup variations, beyond OpenType 1.9 (design.md, Tests)",
    ),
    (
        "06d32d0954d07437b029bc7dca7c1deebb9191a7.ttf",
        "kerx is not read (design.md, Tables)",
    ),
];

/// Lines not run, by their font, options, and input, each with its
/// reason.
const EXCLUDED_LINES: &[(&str, &str)] = &[
    (
        "../fonts/a9fff8bd6db3b7426dac8e7eb74431145d5dc38f.ttf;--variations=wght=0.5 \
         --font-size=1500;",
        DELTAS,
    ),
    (
        "../fonts/a9fff8bd6db3b7426dac8e7eb74431145d5dc38f.ttf;--variations=wght=0.5 \
         --font-size=-1000;",
        DELTAS,
    ),
    (
        "../fonts/ecffb411b5ec4b1d9536c883377a81e9fb6aa861.ttf;--shapers=ot --font-funcs=ot \
         --font-size=2000;U+070F,U+0712,U+0712,U+0712;",
        "a stretched mark whose copies overlap by a fraction of a unit, rounded in font units here",
    ),
    (
        "../fonts/ecffb411b5ec4b1d9536c883377a81e9fb6aa861.ttf;--shapers=ot --font-funcs=ot \
         --font-size=-1000;U+070F,U+0712;",
        SPREAD,
    ),
    (
        "../fonts/ecffb411b5ec4b1d9536c883377a81e9fb6aa861.ttf;--shapers=ot --font-funcs=ot \
         --font-size=-1000;U+070F,U+0712,U+0712,U+0712;",
        SPREAD,
    ),
    (
        "../fonts/86a531ec997c2c3fabf0456c500515f615d78564.ttf;--font-funcs=ot --script=syrc \
         --direction=rtl --font-size=-1000;U+070F,U+0712,U+0712,U+0712,U+0712,U+0712;",
        SPREAD,
    ),
    (
        "../fonts/86a531ec997c2c3fabf0456c500515f615d78564.ttf;--font-funcs=ot --script=arab \
         --direction=ltr --font-size=-1000;U+0891,U+0661,U+0661,U+0661,U+0661,U+0661;",
        SPREAD,
    ),
];

const DELTAS: &str = "GPOS variation deltas rounded at the scaled size, in font units here";
const SPREAD: &str = "a stretched mark at a negative size, where HarfBuzz spreads the copies \
                      that overlap at a positive one";

/// Options whose lines are not run, each with its reason.
const EXCLUDED_OPTIONS: &[(&str, &str)] = &[
    (
        "--shaper=fallback",
        "another shaping backend (design.md, Tests)",
    ),
    (
        "--not-found-variation-selector-glyph",
        "a HarfBuzz output option (design.md, Tests)",
    ),
    (
        "--cluster-level=1",
        "a cluster level other than 0 (design.md, Tests)",
    ),
    (
        "--cluster-level=2",
        "a cluster level other than 0 (design.md, Tests)",
    ),
    (
        "--cluster-level=3",
        "a cluster level other than 0 (design.md, Tests)",
    ),
    ("--font-slant", "a HarfBuzz output option (synthetic slant)"),
    ("--font-bold", "a HarfBuzz output option (synthetic bold)"),
    ("--direction=t", "vertical layout (design.md, Tests)"),
    ("--direction=b", "vertical layout (design.md, Tests)"),
    ("--direction=T", "vertical layout (design.md, Tests)"),
    ("--direction=B", "vertical layout (design.md, Tests)"),
];

/// Glyph names: `post`'s, else the CFF charset's, else, also for an empty
/// name, `gidN`, as `hb-shape` prints them.
struct Names {
    names: Vec<Option<String>>,
}

impl Names {
    /// O(glyphs + post and CFF strings).
    fn new(face: &Face, mac: &[String], standard: &[String]) -> Names {
        let count = usize::from(face.glyph_count);
        let font = face.font();
        let mut names = vec![None; count];
        if let Some(post) = font.table(Tag::new(b"post")) {
            post_names(post, mac, &mut names);
        }
        if names.iter().all(Option::is_none) {
            if let Some(cff) = font.table(Tag::new(b"CFF ")) {
                cff_names(cff, standard, &mut names);
            }
        }
        Names { names }
    }

    fn get(&self, glyph: u16) -> String {
        match self.names.get(usize::from(glyph)) {
            Some(Some(name)) if !name.is_empty() => name.clone(),
            _ => format!("gid{glyph}"),
        }
    }
}

/// `post` formats 1 and 2. O(glyphs + strings).
fn post_names(post: &[u8], mac: &[String], names: &mut [Option<String>]) {
    let version = faetype::tables::u32_at(post, 0).unwrap_or(0);
    match version {
        0x0001_0000 => {
            for (glyph, name) in names.iter_mut().enumerate().take(mac.len()) {
                *name = Some(mac[glyph].clone());
            }
        }
        0x0002_0000 => {
            let Ok(count) = u16_at(post, 32) else { return };
            let count = usize::from(count);
            let mut strings = Vec::new();
            let mut at = 34 + 2 * count;
            while let Some(&length) = post.get(at) {
                let Some(bytes) = post.get(at + 1..at + 1 + usize::from(length)) else {
                    break;
                };
                strings.push(String::from_utf8_lossy(bytes).into_owned());
                at += 1 + usize::from(length);
            }
            for (glyph, name) in names.iter_mut().enumerate().take(count) {
                let Ok(index) = u16_at(post, 34 + 2 * glyph) else {
                    break;
                };
                let index = usize::from(index);
                *name = if index < 258 {
                    mac.get(index).cloned()
                } else {
                    strings.get(index - 258).cloned()
                };
            }
        }
        _ => {}
    }
}

/// A name-keyed CFF's charset names. O(glyphs).
fn cff_names(cff: &[u8], standard: &[String], names: &mut [Option<String>]) {
    let Ok(parsed) = Cff::parse(cff, false) else {
        return;
    };
    if parsed.cid || parsed.charset < 3 && parsed.charset != 0 {
        return;
    }
    let header = usize::from(cff[2]);
    let strings = (|| {
        let (_, at) = Index::parse(cff, header, false).ok()?;
        let (_, at) = Index::parse(cff, at, false).ok()?;
        Index::parse(cff, at, false).ok()
    })();
    let Some((strings, _)) = strings else { return };
    let name_of = |sid: u16| -> Option<String> {
        let sid = usize::from(sid);
        if sid < standard.len() {
            return Some(standard[sid].clone());
        }
        let bytes = strings.get(cff, (sid - standard.len()) as u32).ok()?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    };
    let count = names.len();
    let mut sids = vec![0u16; count];
    if parsed.charset == 0 {
        for (glyph, sid) in sids.iter_mut().enumerate() {
            *sid = glyph as u16;
        }
    } else {
        let at = parsed.charset as usize;
        let Some(&format) = cff.get(at) else { return };
        let mut glyph = 1;
        let mut at = at + 1;
        while glyph < count {
            match format {
                0 => {
                    let Ok(sid) = u16_at(cff, at) else { break };
                    sids[glyph] = sid;
                    glyph += 1;
                    at += 2;
                }
                1 | 2 => {
                    let Ok(first) = u16_at(cff, at) else { break };
                    let left = if format == 1 {
                        cff.get(at + 2).map(|&b| usize::from(b))
                    } else {
                        u16_at(cff, at + 2).ok().map(usize::from)
                    };
                    let Some(left) = left else { break };
                    at += if format == 1 { 3 } else { 4 };
                    for k in 0..=left {
                        if glyph >= count {
                            break;
                        }
                        sids[glyph] = first.wrapping_add(k as u16);
                        glyph += 1;
                    }
                }
                _ => return,
            }
        }
    }
    for (name, sid) in names.iter_mut().zip(sids) {
        *name = name_of(sid);
    }
}

/// The quoted strings of HarfBuzz's `HB_STR("...")` lists. O(text).
fn hb_strings(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.trim().strip_prefix("HB_STR(\""))
        .filter_map(|rest| rest.strip_suffix("\")"))
        .map(str::to_string)
        .collect()
}

/// A test line's options.
#[derive(Default)]
struct Options {
    features: Vec<Feature>,
    variations: Vec<(Tag, f32)>,
    direction: Option<Direction>,
    language: String,
    script: Option<Script>,
    font_size: Option<String>,
    ppem: u16,
    face_index: u32,
    no_glyph_names: bool,
    no_positions: bool,
    no_clusters: bool,
    no_advances: bool,
    show_flags: bool,
    show_extents: bool,
    remove_default_ignorables: bool,
    before: Vec<u32>,
    after: Vec<u32>,
}

/// Code points written `U+0041,U+0042` or `41,42`. O(text).
fn code_points(text: &str) -> Vec<u32> {
    text.split(',')
        .filter_map(|part| {
            let part = part.trim();
            let hex = ["U+", "u+", "0x"]
                .iter()
                .find_map(|prefix| part.strip_prefix(prefix))
                .unwrap_or(part);
            u32::from_str_radix(hex, 16).ok()
        })
        .collect()
}

/// The script whose ISO 15924 code is `code`, in any case. O(scripts).
fn script_named(code: &str) -> Option<Script> {
    let code = code.as_bytes();
    if code.len() != 4 {
        return None;
    }
    (0..=0x10FFFFu32)
        .step_by(1)
        .filter_map(char::from_u32)
        .map(|c| props::get(c).script)
        .find(|&script| props::script_code(script).eq_ignore_ascii_case(code))
}

/// Parses HarfBuzz feature strings: `kern`, `-liga`, `+dlig`, `aalt=2`,
/// `liga=0`, `kern[3:5]`, `kern[3:]=0`, comma separated; ranges are in
/// characters of the input. O(text).
fn parse_features(text: &str, char_starts: &[u32], text_len: u32) -> Option<Vec<Feature>> {
    let mut features = Vec::new();
    for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (mut value, mut item) = (1u32, item);
        if let Some(rest) = item.strip_prefix('-') {
            value = 0;
            item = rest;
        } else if let Some(rest) = item.strip_prefix('+') {
            item = rest;
        }
        let (head, explicit) = match item.split_once('=') {
            Some((head, v)) => (head, Some(v)),
            None => (item, None),
        };
        let (name, range) = match head.split_once('[') {
            Some((name, range)) => (name, Some(range.trim_end_matches(']'))),
            None => (head, None),
        };
        if let Some(v) = explicit {
            value = match v {
                "on" | "true" => 1,
                "off" | "false" => 0,
                v => v.parse().ok()?,
            };
        }
        let mut tag = [b' '; 4];
        for (slot, b) in tag.iter_mut().zip(name.trim_matches('"').bytes()) {
            *slot = b;
        }
        let at = |k: u32| char_starts.get(k as usize).copied().unwrap_or(text_len);
        let range = match range {
            None => 0..u32::MAX,
            Some(range) => match range.split_once(':') {
                Some((a, b)) => {
                    let start = if a.is_empty() { 0 } else { at(a.parse().ok()?) };
                    let end = if b.is_empty() {
                        u32::MAX
                    } else {
                        at(b.parse().ok()?)
                    };
                    start..end
                }
                None => {
                    let k: u32 = range.parse().ok()?;
                    at(k)..at(k + 1)
                }
            },
        };
        let range = Some(range).filter(|range| *range != (0..u32::MAX));
        features.push(feature(Tag(tag), value, range));
    }
    Some(features)
}

/// Splits `hb-shape` options, keeping quoted values whole. O(text).
fn split_options(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    for c in text.chars() {
        match c {
            '"' => quoted = !quoted,
            ' ' if !quoted => {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// A face of the suite and its glyph names.
type Loaded = (Arc<Face>, Arc<Names>);

/// The faces of the suite, by file and index, and their glyph names.
struct Fonts {
    faces: HashMap<(PathBuf, u32), Option<Loaded>>,
    mac: Vec<String>,
    standard: Vec<String>,
}

impl Fonts {
    fn get(&mut self, path: &Path, index: u32) -> Option<Loaded> {
        let (mac, standard) = (&self.mac, &self.standard);
        self.faces
            .entry((path.to_path_buf(), index))
            .or_insert_with(|| {
                let bytes = fs::read(path).ok()?;
                let face = Arc::new(Face::parse(Cow::Owned(bytes), index).ok()?);
                let names = Arc::new(Names::new(&face, mac, standard));
                Some((face, names))
            })
            .clone()
    }
}

/// How a line ended.
enum Outcome {
    Pass,
    Fail(String),
    Skip(String),
}

/// `text`, glyphs as `hb-shape` prints them, with only the `unsafe to
/// break` bit of each glyph's flags, which are printed as `#` and their
/// sum before a glyph's end or its extents. O(text).
fn only_unsafe_to_break(text: &str) -> String {
    let mut parts = text.split('#');
    let mut out = parts.next().unwrap_or("").to_string();
    for part in parts {
        let digits = part.bytes().take_while(u8::is_ascii_digit).count();
        match (part[..digits].parse::<u32>(), part.as_bytes().get(digits)) {
            (Ok(flags), Some(b'|' | b']' | b'<')) => {
                if flags & 1 != 0 {
                    out.push_str("#1");
                }
                out.push_str(&part[digits..]);
            }
            _ => {
                out.push('#');
                out.push_str(part);
            }
        }
    }
    out
}

/// Formats `shaped` as `hb-shape` prints it, with glyph extents at
/// `scale` 65.536ths of a font unit. O(glyphs).
fn serialize(
    shaped: &ShapedRun,
    names: &Names,
    options: &Options,
    cluster_of: &dyn Fn(u32) -> u32,
    instance: &FaceInstance,
    scale: i64,
) -> String {
    let down = |v: i32| (i64::from(v) * scale).div_euclid(65_536);
    let up = |v: i32| -(-i64::from(v) * scale).div_euclid(65_536);
    let mut out = String::from("[");
    let (mut x, mut y) = (0i32, 0i32);
    let mut scratch = faetype::face::Scratch::default();
    for (i, glyph) in shaped.glyphs.iter().enumerate() {
        if i > 0 {
            out.push('|');
        }
        if options.no_glyph_names {
            write!(out, "{}", glyph.glyph).unwrap();
        } else {
            out.push_str(&names.get(glyph.glyph));
        }
        if !options.no_clusters {
            write!(out, "={}", cluster_of(glyph.cluster)).unwrap();
        }
        if !options.no_positions {
            let (dx, dy) = (x + glyph.x_offset, y + glyph.y_offset);
            if dx != 0 || dy != 0 {
                write!(out, "@{dx},{dy}").unwrap();
            }
            if !options.no_advances {
                write!(out, "+{}", glyph.x_advance).unwrap();
                if glyph.y_advance != 0 {
                    write!(out, ",{}", glyph.y_advance).unwrap();
                }
            } else {
                x += glyph.x_advance;
                y += glyph.y_advance;
            }
        }
        if options.show_flags && glyph.unsafe_to_break {
            out.push_str("#1");
        }
        if options.show_extents {
            if let Some(e) = instance.extents(glyph.glyph, &mut scratch) {
                let (left, top) = (down(e.x_bearing), up(e.y_bearing));
                let width = up(e.x_bearing + e.width) - left;
                let height = down(e.y_bearing + e.height) - top;
                write!(out, "<{left},{top},{width},{height}>").unwrap();
            }
        }
    }
    out.push(']');
    out
}

/// What of the lines a test runs.
pub struct Choice {
    /// The folders of `tests/data/shaping` with lines of FæType's own.
    pub folders: &'static [&'static str],
    /// Lines not run, as [`EXCLUDED_LINES`].
    pub excluded: &'static [(&'static str, &'static str)],
    /// Why runs of the script aren't run in the face.
    pub waits: fn(&Face, Script) -> Option<&'static str>,
    /// Says what else is wrong with the result of the run of a line.
    pub check: fn(&str, &FaceInstance, &Run, &[Feature], &ShapedRun) -> Option<String>,
    /// Whether to run each line again with a new face, and all of them in the
    /// opposite order: what a face keeps from run to run must not show.
    pub again: bool,
}

/// `glyphs`, in `hb-shape`'s text format, without the extents that
/// `--show-extents` adds to each glyph. O(bytes).
fn without_extents(glyphs: &str) -> String {
    glyphs
        .split('<')
        .map(|part| part.split_once('>').map_or(part, |(_, rest)| rest))
        .collect()
}

/// Runs one test line. O(the line's shaping).
fn run_line(fonts: &mut Fonts, dir: &Path, line: &str, choice: &Choice) -> Outcome {
    let fields: Vec<&str> = line.splitn(4, ';').collect();
    let [font, option_text, input, expected] = fields[..] else {
        return Outcome::Fail(format!("unparsed line {line}"));
    };
    let mut excluded = EXCLUDED_LINES.iter().chain(choice.excluded);
    if let Some((_, reason)) = excluded.find(|(start, _)| line.starts_with(start)) {
        return Outcome::Skip((*reason).into());
    }
    for (option, reason) in EXCLUDED_OPTIONS {
        if option_text.contains(option) {
            return Outcome::Skip((*reason).into());
        }
    }
    let input = code_points(input);
    let mut options = Options::default();
    let mut feature_text = Vec::new();
    for option in split_options(option_text) {
        let (name, value) = option.split_once('=').unwrap_or((option.as_str(), ""));
        match name {
            "--features" => feature_text.push(value.to_string()),
            "--variations" => {
                for setting in value.split(',').filter(|s| !s.is_empty()) {
                    let Some((axis, v)) = setting.split_once('=') else {
                        return Outcome::Fail(format!("variation {setting}"));
                    };
                    let mut tag = [b' '; 4];
                    for (slot, b) in tag.iter_mut().zip(axis.bytes()) {
                        *slot = b;
                    }
                    options
                        .variations
                        .push((Tag(tag), v.parse().unwrap_or(0.0)));
                }
            }
            "--direction" => {
                options.direction = Some(match value {
                    "ltr" | "l" | "LTR" | "L" => Direction::LeftToRight,
                    "rtl" | "r" | "RTL" | "R" => Direction::RightToLeft,
                    other => return Outcome::Skip(format!("direction {other}")),
                })
            }
            "--language" => options.language = value.to_string(),
            "--script" => match script_named(value) {
                Some(script) => options.script = Some(script),
                None => return Outcome::Skip(format!("script {value} has no Unicode script")),
            },
            "--font-size" => options.font_size = Some(value.to_string()),
            "--font-ppem" => options.ppem = value.parse().unwrap_or(0),
            "--face-index" => options.face_index = value.parse().unwrap_or(0),
            "--no-glyph-names" => options.no_glyph_names = true,
            "--no-positions" => options.no_positions = true,
            "--no-clusters" => options.no_clusters = true,
            "--no-advances" => options.no_advances = true,
            "--ned" => {
                options.no_clusters = true;
                options.no_advances = true;
            }
            "--show-flags" => options.show_flags = true,
            "--show-extents" => options.show_extents = true,
            // FæType takes a run that starts or ends its text to start or
            // end the paragraph.
            "--bot" | "--eot" | "--preserve-default-ignorables" => {}
            "--remove-default-ignorables" => options.remove_default_ignorables = true,
            "--unicodes-before" => options.before = code_points(value),
            "--unicodes-after" => options.after = code_points(value),
            "--font-funcs" | "--shaper" | "--shapers" | "--single-par" | "--font-ptem" => {}
            "--unsafe-to-concat" | "--safe-to-insert-tatweel" | "--cluster-level" | "--verify" => {}
            other => return Outcome::Fail(format!("unknown option {other}")),
        }
    }
    if let Some((_, reason)) = EXCLUDED_FONT_LINES
        .iter()
        .find(|(name, _)| font.ends_with(name))
    {
        return Outcome::Skip((*reason).into());
    }
    let path = dir.join(font);
    let Some((face, names)) = fonts.get(&path, options.face_index) else {
        if let Some((_, reason)) = EXCLUDED_FONTS.iter().find(|(name, _)| font.ends_with(name)) {
            return Outcome::Skip((*reason).into());
        }
        return Outcome::Fail(format!("{font} does not open"));
    };
    let color = [b"COLR", b"CBDT", b"sbix", b"SVG "];
    let mut expected = only_unsafe_to_break(expected.trim());
    if options.show_extents
        && color
            .iter()
            .any(|t| face.font().table(Tag::new(t)).is_some())
    {
        options.show_extents = false;
        expected = without_extents(&expected);
    }
    // `--font-size` scales positions by HarfBuzz's fixed-point rule,
    // applied here to glyph's font units; a size per axis is not emulated.
    let scale = match &options.font_size {
        None => None,
        Some(size) => match size.parse::<i64>() {
            Ok(size) => Some((size << 16) / i64::from(face.units_per_em())),
            Err(_) => return Outcome::Skip("a font size per axis".into()),
        },
    };

    let chars: Option<Vec<char>> = options
        .before
        .iter()
        .chain(&input)
        .chain(&options.after)
        .map(|&u| char::from_u32(u))
        .collect();
    let Some(chars) = chars else {
        return Outcome::Skip("a code point that is not a scalar value".into());
    };
    let text: String = chars.iter().collect();
    let mut char_starts = Vec::new();
    let mut at = 0u32;
    for c in &chars {
        char_starts.push(at);
        at += c.len_utf8() as u32;
    }
    let first = options.before.len();
    let range_start = char_starts.get(first).copied().unwrap_or(at) as usize;
    let range_end = char_starts.get(first + input.len()).copied().unwrap_or(at) as usize;
    // Feature ranges count characters of the input.
    let input_starts: Vec<u32> = char_starts[first..first + input.len()]
        .iter()
        .map(|&s| s - range_start as u32)
        .collect();
    for text in &feature_text {
        match parse_features(text, &input_starts, (range_end - range_start) as u32) {
            Some(features) => options.features.extend(features),
            None => return Outcome::Fail(format!("features {text}")),
        }
    }

    // The run's script and direction, guessed as HarfBuzz guesses them.
    let script = options.script.unwrap_or_else(|| {
        input
            .iter()
            .filter_map(|&u| char::from_u32(u))
            .map(|c| props::get(c).script)
            .find(|s| !matches!(s, Script::Common | Script::Inherited | Script::Unknown))
            .unwrap_or(Script::Unknown)
    });
    let direction = options
        .direction
        .unwrap_or_else(|| native_direction(script).unwrap_or(Direction::LeftToRight));
    let sfnt = face.font();
    let morx_only =
        sfnt.table(Tag::new(b"morx")).is_some() && sfnt.table(Tag::new(b"GSUB")).is_none();
    if morx_only && !options.features.is_empty() {
        return Outcome::Skip(
            "features of a morx face, which FæType does not map to AAT settings (design.md, Tables)"
                .into(),
        );
    }
    if options.remove_default_ignorables && input.iter().any(|&u| is_default_ignorable(u)) {
        return Outcome::Skip("--remove-default-ignorables, a HarfBuzz output option".into());
    }

    if let Some(reason) = (choice.waits)(&face, script) {
        return Outcome::Skip(reason.into());
    }
    let instance = FaceInstance::new(face.clone(), &options.variations);
    let run = Run {
        text: &text,
        range: range_start..range_end,
        script,
        language: &options.language,
        direction,
        size: options.ppem,
    };
    let mut shaped = shape(&instance, &run, &options.features);
    let wrong = (choice.check)(line, &instance, &run, &options.features, &shaped);
    if let Some(mult) = scale {
        let em = |v: i32| ((i64::from(v) * mult + 32768) >> 16) as i32;
        // HarfBuzz rounds a mark's attachment at the scaled size before
        // it subtracts the scaled advance of the base, which in
        // left-to-right text lies between them: a zero-advance glyph's
        // offset is scaled from the nearest glyph before it with an
        // advance, taken as its base.
        let left_to_right = direction == Direction::LeftToRight;
        let mut base_advance = None;
        for g in &mut shaped.glyphs {
            let (advance, offset) = (g.x_advance, g.x_offset);
            g.x_advance = em(advance);
            g.y_advance = em(g.y_advance);
            g.x_offset = em(offset);
            g.y_offset = em(g.y_offset);
            match base_advance {
                Some(base) if left_to_right && advance == 0 => {
                    g.x_offset = em(offset + base) - em(base);
                }
                _ if advance != 0 => base_advance = Some(advance),
                _ => {}
            }
        }
    }
    let cluster_of = |byte: u32| -> u32 {
        let index = char_starts.partition_point(|&s| s < byte + range_start as u32);
        (index - first) as u32
    };
    let scale = scale.unwrap_or(65_536);
    let actual = serialize(&shaped, &names, &options, &cluster_of, &instance, scale);
    if let Some(wrong) = wrong {
        return Outcome::Fail(format!("{line}\n  {wrong}"));
    }
    // `*` expects any output: the line checks that shaping ends.
    if actual == expected || expected == "*" {
        Outcome::Pass
    } else {
        Outcome::Fail(format!(
            "{font};{option_text};{}\n  expected {}\n  actual   {actual}",
            input
                .iter()
                .map(|u| format!("U+{u:04X}"))
                .collect::<Vec<_>>()
                .join(","),
            expected
        ))
    }
}

/// Runs the lines that `choice` leaves. O(test lines × shaping).
pub fn run(choice: &Choice) -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/harfbuzz");
    let data = root.join("test/shape/data");
    let (Ok(mac), Ok(standard)) = (
        fs::read_to_string(root.join("src/hb-ot-post-macroman.hh")),
        fs::read_to_string(root.join("src/hb-ot-cff1-std-str.hh")),
    ) else {
        println!("shaping: not run: harfbuzz is missing (tools/fetch-data.sh harfbuzz fetches it)");
        return ExitCode::SUCCESS;
    };
    if !data.is_dir() {
        println!("shaping: not run: harfbuzz/test/shape/data is missing");
        return ExitCode::SUCCESS;
    }
    let filter = std::env::args().nth(1);
    let mut fonts = Fonts {
        faces: HashMap::new(),
        mac: hb_strings(&mac),
        standard: hb_strings(&standard),
    };
    let (mut passed, mut failed, mut skipped) =
        (Vec::new(), Vec::new(), HashMap::<String, usize>::new());
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/shaping");
    let theirs = ["in-house", "aots", "text-rendering-tests"].map(|suite| (&data, suite));
    let suites = choice.folders.iter().map(|&suite| (&own, suite));
    for (data, suite) in theirs.into_iter().chain(suites) {
        let tests = data.join(suite).join("tests");
        let Ok(entries) = fs::read_dir(&tests) else {
            continue;
        };
        // The files HarfBuzz itself does not pass, under its reasons, but
        // the one of a Mac OS Turkish `cmap`, which FæType maps.
        let mut disabled = HashMap::new();
        let mut reason = String::new();
        for line in fs::read_to_string(data.join(suite).join("DISABLED"))
            .unwrap_or_default()
            .lines()
        {
            if let Some(comment) = line.strip_prefix('#') {
                reason = comment.trim().to_string();
            } else if let Some(file) = line.trim().strip_prefix("tests/") {
                disabled.insert(file.to_string(), reason.clone());
            }
        }
        disabled.remove("CMAP-3.tests");
        let mut files: Vec<PathBuf> = entries.filter_map(|e| Some(e.ok()?.path())).collect();
        files.sort();
        for file in files {
            let name = file.file_name().unwrap().to_string_lossy().into_owned();
            if filter.as_ref().is_some_and(|f| !name.contains(f.as_str())) {
                continue;
            }
            if let Some((_, reason)) = EXCLUDED.iter().find(|(n, _)| *n == name) {
                *skipped.entry(format!("{name}: {reason}")).or_default() += 1;
                continue;
            }
            if let Some(reason) = disabled.get(&name) {
                *skipped
                    .entry(format!("{name}: disabled in HarfBuzz's suite ({reason})"))
                    .or_default() += 1;
                continue;
            }
            let text = fs::read_to_string(&file).unwrap_or_default();
            // `@shapers=` lists the backends the lines after it are for.
            let mut ours = true;
            for line in text.lines() {
                let line = line.trim();
                if let Some(list) = line.strip_prefix("@shapers=") {
                    let list = list.split('#').next().unwrap_or("");
                    ours = list.split(',').any(|shaper| shaper.trim() == "ot");
                    continue;
                }
                if line.is_empty() || line.starts_with('#') || line.starts_with('@') {
                    continue;
                }
                if !ours {
                    *skipped
                        .entry("another shaping backend (design.md, Tests)".into())
                        .or_default() += 1;
                    continue;
                }
                match run_line(&mut fonts, &tests, line, choice) {
                    Outcome::Pass => passed.push((tests.clone(), line.to_string())),
                    Outcome::Fail(message) => failed.push(format!("{suite}/{name}: {message}")),
                    Outcome::Skip(reason) => *skipped.entry(reason).or_default() += 1,
                }
            }
        }
    }
    if choice.again {
        let choice = Choice {
            check: |_, _, _, _, _| None,
            ..*choice
        };
        let mut run_again = |fonts: &mut Fonts, (tests, line): &(PathBuf, String), how| {
            if let Outcome::Fail(message) = run_line(fonts, tests, line, &choice) {
                failed.push(format!("{how}: {message}"));
            }
        };
        for line in &passed {
            fonts.faces.clear();
            run_again(&mut fonts, line, "with a new face");
        }
        for line in passed.iter().rev() {
            run_again(&mut fonts, line, "backwards");
        }
    }
    let mut reasons: Vec<_> = skipped.into_iter().collect();
    reasons.sort();
    for (reason, count) in &reasons {
        println!("shaping: not run: {} × {reason}", number(count));
    }
    for failure in &failed {
        println!("FAILED: {failure}");
    }
    println!(
        "shaping: {} passed, {} failed, {} not run",
        number(passed.len()),
        number(failed.len()),
        number(reasons.iter().map(|(_, count)| count).sum::<usize>())
    );
    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

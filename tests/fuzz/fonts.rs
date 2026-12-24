//! The fonts that random texts are set in, whole and damaged.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use faetype::face::{Face, FaceInstance};
use faetype::tables::{self, Directory, Tag, u16_at};
use faetype::unicode::props::{self, Script};

use crate::corpus::font_files;
use crate::random::Random;
use crate::text::one;

/// The characters of each script, as the font or Unicode has them.
pub type Characters = Vec<(Script, Vec<char>)>;

pub struct Font {
    pub path: PathBuf,
    data: Vec<u8>,
    face: Arc<Face>,
    /// What test data sets in it.
    pub texts: Vec<String>,
    /// The features that its layout tables have.
    pub features: Vec<Tag>,
    /// Whether the state machines of `morx` shape it.
    pub machines: bool,
    characters: OnceLock<Characters>,
}

/// The tables that shaping and layout read, which [`Font::instance`] damages.
#[rustfmt::skip]
const TABLES: [&[u8; 4]; 16] = [
    b"GSUB", b"GPOS", b"GDEF", b"GSUB", b"GPOS", b"kern", b"morx", b"cmap", b"BASE",
    b"hmtx", b"hhea", b"HVAR", b"vmtx", b"vhea", b"VVAR", b"VORG",
];

/// Fonts, by the start of their names, for a rule that changes a glyph behind its
/// input after it has deleted one, for a mark that begins a pair of the table
/// `kern`, and for runs that spend their work.
const UNCUT: [&str; 5] = [
    "shrink-last",
    "kern-",
    "spent-",
    "state-loop",
    "kerx-attachment-overflow",
];

/// Fonts with a machine of `morx` that stays forever, in which every run spends
/// all the work there is for it.
const ENDLESS: [&str; 2] = ["TestMORXFourteen", "TestMORXTwentyfour"];

/// The largest font that is copied to be damaged, in bytes.
const MAX_DAMAGED: usize = 1 << 20;

impl Font {
    /// The font of a file that opens. O(bytes).
    fn open(path: PathBuf, texts: &mut HashMap<String, Vec<String>>) -> Option<Font> {
        let data = fs::read(&path).ok()?;
        let face = Face::parse(Cow::Owned(data.clone()), 0).ok()?;
        let name = path.file_name()?.to_string_lossy();
        let has = |tag| face.font().table(Tag::new(tag)).is_some();
        Some(Font {
            machines: has(b"morx") && !has(b"GSUB"),
            texts: texts.remove(&*name).unwrap_or_default(),
            features: [b"GSUB", b"GPOS"]
                .into_iter()
                .filter_map(|tag| features(face.font().table(Tag::new(tag))?).ok())
                .flatten()
                .collect(),
            face: Arc::new(face),
            characters: OnceLock::new(),
            path,
            data,
        })
    }

    /// Whether its runs can't be cut wherever a cluster has no flag, or not once it
    /// is damaged: then a machine of `morx` may stay forever.
    pub fn is_uncut(&self, whole: bool) -> bool {
        self.machines && !whole || self.is_one_of(&UNCUT) || self.is_endless()
    }

    /// Whether every run in it spends all the work there is for it.
    pub fn is_endless(&self) -> bool {
        self.is_one_of(&ENDLESS)
    }

    fn is_one_of(&self, starts: &[&str]) -> bool {
        let name = self.path.file_name().unwrap_or_default().to_string_lossy();
        starts.iter().any(|start| name.starts_with(start))
    }

    /// Of `all` characters those that it has. O(all) the first time.
    pub fn characters(&self, all: &Characters) -> &Characters {
        self.characters.get_or_init(|| {
            let has = |c: &char| self.face.glyph(*c).is_some();
            let own = all.iter().map(|(script, characters)| {
                let own = characters.iter().copied().filter(has);
                (*script, own.collect::<Vec<_>>())
            });
            own.filter(|(_, own)| !own.is_empty()).collect()
        })
    }

    /// It at random coordinates, and one time in four with fields of its tables
    /// overwritten, if it opens like that. Whether it is whole. O(bytes) for a
    /// damaged one.
    pub fn instance(&self, random: &mut Random) -> (FaceInstance, bool) {
        let damaged = (random.below(4) == 0)
            .then(|| self.damaged(random))
            .flatten();
        let whole = damaged.is_none();
        let face = damaged.unwrap_or_else(|| self.face.clone());
        let mut settings = Vec::new();
        for axis in face.axes() {
            let middle = (axis.min + axis.max) / 2.0;
            let places = [axis.default, axis.default, axis.min, axis.max, middle, 1e9];
            settings.push((axis.tag, one(random, &places)));
        }
        (FaceInstance::new(face, &settings), whole)
    }

    fn damaged(&self, random: &mut Random) -> Option<Arc<Face>> {
        if self.data.len() > MAX_DAMAGED {
            return None;
        }
        let directory = Directory::parse(&self.data, 0).ok()?;
        let mut data = self.data.clone();
        for _ in 0..1 + random.below(4) {
            let font = tables::Font::new(&self.data, &directory);
            let Some(place) = font.place(Tag::new(one(random, &TABLES))) else {
                continue;
            };
            for _ in 0..1 + random.below(4) {
                // Most of what governs a table stands near its start.
                let length = place.len();
                let within = one(random, &[length, length.min(200)]);
                let at = place.start + 2 * random.below(within / 2);
                let any = random.next() as u16;
                let value = one(random, &[0, 1, 2, 0x7fff, 0x8000, 0xffff, any, any % 64]);
                if let Some(field) = data.get_mut(at..at + 2) {
                    field.copy_from_slice(&value.to_be_bytes());
                }
            }
        }
        Face::parse(Cow::Owned(data), 0).ok().map(Arc::new)
    }
}

/// The feature tags of a `GSUB` or `GPOS` table. O(features).
fn features(table: &[u8]) -> faetype::tables::Result<Vec<Tag>> {
    let list = usize::from(u16_at(table, 6)?);
    let tag = |index: usize| {
        table
            .get(list + 2 + 6 * index..)?
            .first_chunk()
            .map(Tag::new)
    };
    Ok((0..u16_at(table, list)?.into()).map_while(tag).collect())
}

pub struct Fonts {
    /// The fonts of each folder.
    folders: Vec<Vec<Font>>,
    /// All of Unicode's characters, but every 32nd of a script that has thousands.
    pub characters: Characters,
}

impl Fonts {
    /// Opens the fonts, and prints which are absent. O(bytes of the files).
    pub fn open() -> Fonts {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let shape = "target/data/harfbuzz/test/shape/data";
        let folders = [
            "tests/fonts",
            "tests/data/shaping",
            &format!("{shape}/in-house"),
            &format!("{shape}/text-rendering-tests"),
            &format!("{shape}/aots"),
            "target/data/harfbuzz/test/api/fonts",
            "target/data/noto-emoji/fonts",
        ];
        let mut open = Vec::new();
        for folder in folders {
            let mut texts = HashMap::new();
            read_texts(&root.join(folder), &mut texts);
            let mut paths = Vec::new();
            font_files(&root.join(folder), &mut paths);
            let fonts = paths
                .into_iter()
                .filter_map(|path| Font::open(path, &mut texts));
            let fonts: Vec<Font> = fonts.collect();
            if fonts.is_empty() {
                println!("fuzz: not run: {folder} is absent");
            } else {
                open.push(fonts);
            }
        }
        Fonts {
            folders: open,
            characters: characters(),
        }
    }

    pub fn len(&self) -> usize {
        self.folders.iter().map(Vec::len).sum()
    }

    /// A font of any folder, each folder as likely.
    pub fn one(&self, random: &mut Random) -> &Font {
        let folder = &self.folders[random.below(self.folders.len())];
        &folder[random.below(folder.len())]
    }
}

/// Collects the texts of the shaping cases below `dir`, lines of
/// `font;options;text;expected`, by the names of their fonts, those of each folder
/// in the order of their names. O(files' bytes + f log f) for f files.
fn read_texts(dir: &Path, texts: &mut HashMap<String, Vec<String>>) {
    let entries = fs::read_dir(dir).into_iter().flatten();
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            read_texts(&path, texts);
        } else if path
            .extension()
            .is_some_and(|extension| extension == "tests")
        {
            let cases = fs::read_to_string(&path).unwrap_or_default();
            for case in cases.lines() {
                let mut fields = case.split(';');
                let (Some(font), Some(text)) = (fields.next(), fields.nth(1)) else {
                    continue;
                };
                let number = |code: &str| u32::from_str_radix(code.trim_start_matches("U+"), 16);
                let text = text
                    .split(',')
                    .filter_map(|code| char::from_u32(number(code).ok()?));
                let name = font.rsplit('/').next().unwrap_or_default().to_string();
                texts.entry(name).or_default().push(text.collect());
            }
        }
    }
}

/// O(Unicode).
fn characters() -> Characters {
    let mut all: HashMap<Script, Vec<char>> = HashMap::new();
    for c in '\0'..=char::MAX {
        all.entry(props::get(c).script).or_default().push(c);
    }
    let mut all: Characters = all.into_iter().collect();
    all.sort_by_key(|(_, characters)| characters[0]);
    for (_, characters) in &mut all {
        if characters.len() > 10_000 {
            *characters = characters.iter().copied().step_by(32).collect();
        }
    }
    all
}

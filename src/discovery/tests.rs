//! Discovery tests: synthetic Fontconfig trees and font directories in
//! temporary directories, synthetic faces built table by table, the
//! bundled test fonts and HarfBuzz's test fonts, and a read-only scan of
//! the system's fonts that asserts only invariants.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use super::rules::{self, Pattern, Rules};
use super::store::{BASIS, CONFIG, FACES, checksum};
use super::*;
use crate::chain::Chain;
use crate::face::{FaceInstance, Scratch};
use crate::outline::Setting;
use crate::outline::cff::tests::cff1;
use crate::outline::glyf::tests as glyf;
use crate::tables::Tag;
use crate::tables::tests::{Bytes, sfnt};
use crate::test_common::number;
use crate::test_data::not_run;
use crate::test_memory::peak_while;
use crate::unicode::props::Script;

/// A directory under the system's temporary directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "faetype-discovery-{}-{name}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// Writes `data` to `relative`, creating its directories.
    fn write(&self, relative: &str, data: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, data).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Sets the modification time of `path` and everything below it a minute
/// back, past the walk's racy window. O(entries).
fn age(path: &Path) {
    let past = SystemTime::now() - Duration::from_secs(60);
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap() {
            age(&entry.unwrap().path());
        }
    }
    fs::File::open(path).unwrap().set_modified(past).unwrap();
}

/// The index a walk of `roots` that looks at everything makes, `old` where
/// nothing changed, and what the walk did.
fn indexed(
    roots: &[PathBuf],
    old: &scan::Index,
    accept: Option<&dyn Fn(&Path) -> bool>,
) -> (scan::Index, WalkStats) {
    let (index, stats) = scan::walk(roots, old, accept, None);
    (index.unwrap_or_else(|| old.clone()), stats)
}

/// An environment inside `root`: home `root/home`, no data directories
/// but `root/share`, and no locale.
fn environment(root: &Path) -> Environment {
    let home = root.join("home");
    Environment {
        data_home: Some(home.join(".local/share")),
        config_home: Some(home.join(".config")),
        cache_home: Some(home.join(".cache")),
        home: Some(home),
        data_dirs: vec![root.join("share")],
        locale: String::new(),
    }
}

/// Options inside `root`, its configuration `root/etc/fonts.conf` and its
/// cache `root/cache`.
fn options(root: &Path) -> Options {
    Options {
        environment: environment(root),
        config: Some(root.join("etc/fonts.conf")),
        cache: Some(root.join("cache")),
        language: String::new(),
        map_installed: true,
    }
}

/// The cache's files that [`options`] inside `root` reads and writes.
fn store(root: &TempDir) -> Store {
    Store::new(&options(root.path())).unwrap()
}

/// While it lives, this thread's looks trust what was written just now, as if
/// they came later, and so leave a basis.
struct Trust;

impl Trust {
    fn new() -> Trust {
        basis::tests::LATER.set(3600 * 1_000_000_000);
        Trust
    }
}

impl Drop for Trust {
    fn drop(&mut self) {
        basis::tests::LATER.set(basis::tests::NEVER);
    }
}

/// The index in the cache of `root`.
fn cached(root: &TempDir) -> Result<scan::Index, Corrupt> {
    let stored = store(root).read(FACES, b"")?;
    cache::decode(stored.ok_or(Corrupt("missing"))?.body())
}

/// Puts `index` into the cache of `root`.
fn cache_index(root: &TempDir, index: &scan::Index) {
    let body = cache::encode(index).unwrap();
    store(root).write(FACES, b"", &body).unwrap();
}

/// What the cache makes of `index`.
fn round_trip(index: &scan::Index) -> Result<scan::Index, Corrupt> {
    let body = cache::encode(index).map_err(|_| Corrupt("not written"))?;
    cache::decode(&body)
}

/// A Fontconfig document of `body`.
fn conf(body: &str) -> String {
    format!(
        "<?xml version=\"1.0\"?>\n<!DOCTYPE fontconfig SYSTEM \"urn:fontconfig:fonts.dtd\">\n\
         <fontconfig>\n{body}\n</fontconfig>\n"
    )
}

/// A synthetic face.
#[derive(Clone)]
struct Spec {
    family: &'static str,
    subfamily: &'static str,
    /// Name ID 16.
    typographic: Option<&'static str>,
    weight: u16,
    width: u16,
    selection: u16,
    italic_angle: i32,
    chars: Vec<char>,
    scripts: Vec<&'static [u8; 4]>,
    morx: bool,
    colr: bool,
    /// `fvar` axes (tag, min, default, max) and instances (name ID,
    /// coordinates).
    axes: Vec<(&'static [u8; 4], f32, f32, f32)>,
    instances: Vec<(u16, Vec<f32>)>,
    /// More name records.
    names: Vec<(u16, String)>,
    /// A `CFF ` table that can't be read, so the face fails to load.
    broken: Option<Vec<u8>>,
    /// `glyf`'s glyphs, `.notdef` first, one more than the characters, which
    /// bring an `fpgm`.
    glyphs: Vec<Vec<u8>>,
}

impl Default for Spec {
    fn default() -> Spec {
        Spec {
            family: "Test",
            subfamily: "Regular",
            typographic: None,
            weight: 400,
            width: 5,
            selection: 0,
            italic_angle: 0,
            chars: ('a'..='z').collect(),
            scripts: vec![b"latn"],
            morx: false,
            colr: false,
            axes: Vec::new(),
            instances: Vec::new(),
            names: Vec::new(),
            broken: None,
            glyphs: Vec::new(),
        }
    }
}

fn spec(family: &'static str, chars: &str) -> Spec {
    Spec {
        family,
        chars: chars.chars().collect(),
        scripts: Vec::new(),
        ..Spec::default()
    }
}

/// A name table of Windows English records. O(n).
fn name_table(names: &[(u16, &str)]) -> Vec<u8> {
    let encoded: Vec<Vec<u8>> = names
        .iter()
        .map(|(_, s)| s.encode_utf16().flat_map(u16::to_be_bytes).collect())
        .collect();
    let mut out = Bytes::default();
    out.u16(0)
        .u16(names.len() as u16)
        .u16(6 + 12 * names.len() as u16);
    let mut offset = 0;
    for ((id, _), bytes) in names.iter().zip(&encoded) {
        out.u16(3).u16(1).u16(0x409).u16(*id);
        out.u16(bytes.len() as u16).u16(offset);
        offset += bytes.len() as u16;
    }
    for bytes in &encoded {
        out.bytes(bytes);
    }
    out.0
}

/// The sfnt of `spec`: one glyph per character after `.notdef`.
fn font(spec: &Spec) -> Vec<u8> {
    let mut chars = spec.chars.clone();
    chars.sort_unstable();
    chars.dedup();
    let glyphs = chars.len() as u16 + 1;
    let mut head = Bytes::default();
    head.u32(0x0001_0000)
        .u32(0)
        .u32(0)
        .u32(0x5f0f_3cf5)
        .u16(0)
        .u16(1000);
    head.bytes(&[0; 16])
        .i16(0)
        .i16(0)
        .i16(1000)
        .i16(1000)
        .u16(0)
        .u16(8)
        .i16(2)
        .i16(0)
        .i16(0);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000)
        .i16(800)
        .i16(-200)
        .i16(0)
        .bytes(&[0; 24])
        .u16(1);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(glyphs);
    let mut cmap = Bytes::default();
    cmap.u16(0).u16(1).u16(3).u16(10).u32(12);
    cmap.u16(12)
        .u16(0)
        .u32(16 + 12 * chars.len() as u32)
        .u32(0)
        .u32(chars.len() as u32);
    for (glyph, &c) in chars.iter().enumerate() {
        cmap.u32(c as u32).u32(c as u32).u32(glyph as u32 + 1);
    }
    let mut names = vec![(1, spec.family), (2, spec.subfamily)];
    if let Some(typographic) = spec.typographic {
        names.push((16, typographic));
    }
    let instance_names: Vec<String> = (0..spec.instances.len())
        .map(|i| format!("Instance {i}"))
        .collect();
    for ((id, _), name) in spec.instances.iter().zip(&instance_names) {
        names.push((*id, name));
    }
    for (id, name) in &spec.names {
        names.push((*id, name));
    }
    names.sort_by_key(|&(id, _)| id);
    let mut os2 = vec![0u8; 78];
    os2[4..6].copy_from_slice(&spec.weight.to_be_bytes());
    os2[6..8].copy_from_slice(&spec.width.to_be_bytes());
    os2[62..64].copy_from_slice(&spec.selection.to_be_bytes());
    let mut post = Bytes::default();
    post.u32(0x0003_0000)
        .i32(spec.italic_angle << 16)
        .i16(0)
        .i16(0)
        .u32(0)
        .bytes(&[0; 16]);
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"OS/2", os2),
        (b"cmap", cmap.0),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", vec![0, 100, 0, 0]),
        (b"maxp", maxp.0),
        (b"name", name_table(&names)),
        (b"post", post.0),
    ];
    if !spec.scripts.is_empty() {
        let mut gsub = Bytes::default();
        let count = spec.scripts.len();
        let list = 10;
        let features = list + 2 + 6 * count + 4;
        gsub.u16(1)
            .u16(0)
            .u16(list as u16)
            .u16(features as u16)
            .u16(features as u16 + 2);
        gsub.u16(count as u16);
        for tag in &spec.scripts {
            gsub.tag(tag).u16(2 + 6 * count as u16);
        }
        gsub.u16(0).u16(0).u16(0).u16(0);
        tables.push((b"GSUB", gsub.0));
    }
    if spec.morx {
        tables.push((b"morx", vec![0, 2, 0, 0, 0, 0, 0, 0]));
    }
    if let Some(cff) = &spec.broken {
        tables.push((b"CFF ", cff.clone()));
    } else if spec.glyphs.is_empty() {
        // A strike of 1 px, so that it has something to draw.
        let mut strikes = vec![0; 56];
        (strikes[1], strikes[7]) = (2, 1);
        strikes[52..].fill(1);
        tables.extend([(b"EBDT", vec![0, 2, 0, 0]), (b"EBLC", strikes)]);
    }
    if !spec.glyphs.is_empty() {
        let (glyf, loca, _) = glyf::tables(&spec.glyphs);
        tables.extend([(b"fpgm", vec![0x2d]), (b"glyf", glyf), (b"loca", loca)]);
    }
    if spec.colr {
        tables.push((b"COLR", vec![0; 14]));
    }
    if !spec.axes.is_empty() {
        let mut fvar = Bytes::default();
        let axes = spec.axes.len() as u16;
        fvar.u32(0x0001_0000)
            .u16(16)
            .u16(2)
            .u16(axes)
            .u16(20)
            .u16(spec.instances.len() as u16)
            .u16(4 + 4 * axes);
        let fixed = |v: f32| (v * 65536.0) as i32;
        for (index, (tag, min, default, max)) in spec.axes.iter().enumerate() {
            fvar.tag(tag)
                .i32(fixed(*min))
                .i32(fixed(*default))
                .i32(fixed(*max))
                .u16(0)
                .u16(256 + index as u16);
        }
        for (name, coordinates) in &spec.instances {
            fvar.u16(*name).u16(0);
            for &value in coordinates {
                fvar.i32(fixed(value));
            }
        }
        tables.push((b"fvar", fvar.0));
    }
    tables.sort_by_key(|(tag, _)| **tag);
    sfnt(0x0001_0000, &tables)
}

/// A TrueType collection of `fonts`, each directory's offsets moved to
/// where it lands. O(n).
fn collection(fonts: &[Vec<u8>]) -> Vec<u8> {
    let header = 12 + 4 * fonts.len();
    let mut out = Bytes::default();
    out.tag(b"ttcf").u16(2).u16(0).u32(fonts.len() as u32);
    let mut at = header;
    for font in fonts {
        out.u32(at as u32);
        at += font.len();
    }
    let mut at = header;
    for font in fonts {
        let mut font = font.clone();
        let count = u16::from_be_bytes([font[4], font[5]]) as usize;
        for record in 0..count {
            let field = 12 + 16 * record + 8;
            let offset = u32::from_be_bytes(font[field..field + 4].try_into().unwrap());
            font[field..field + 4].copy_from_slice(&(offset + at as u32).to_be_bytes());
        }
        at += font.len();
        out.bytes(&font);
    }
    out.0
}

/// `families` after `rules`, at regular weight.
fn applied(rules: &Rules, families: &[&str]) -> Vec<String> {
    let mut pattern = Pattern {
        family: families.iter().map(|name| Name::new(name)).collect(),
        weight: Some(80.0),
        ..Pattern::default()
    };
    rules.apply(&mut pattern, None);
    pattern
        .family
        .iter()
        .map(|name| name.text.to_string())
        .collect()
}

/// The pattern rules of `body` applied to `families`.
fn substituted(body: &str, families: &[&str]) -> Vec<String> {
    let root = TempDir::new("rules");
    let config = Config::parse(
        &conf(body),
        &root.path().join("x.conf"),
        &environment(root.path()),
    );
    applied(&config.pattern_rules, families)
}

#[test]
fn reads_includes_in_order_and_resolves_their_paths() {
    let root = TempDir::new("includes");
    let r = root.path();
    root.write(
        "etc/fonts.conf",
        conf(
            "<dir>/abs/fonts</dir>
             <dir prefix=\"xdg\">fonts</dir>
             <dir>~/.fonts</dir>
             <dir prefix=\"relative\">local/../rel</dir>
             <alias><family>A</family><prefer><family>root</family></prefer></alias>
             <include ignore_missing=\"yes\">conf.d</include>
             <include ignore_missing=\"yes\" prefix=\"xdg\">fontconfig/fonts.conf</include>
             <include>~/home.conf</include>
             <include>missing.conf</include>
             <include ignore_missing=\"yes\">also-missing.conf</include>
             <cachedir>/var/cache</cachedir>
             <config><rescan><int>30</int></rescan></config>",
        ),
    );
    root.write(
        "etc/conf.d/20-b.conf",
        conf("<alias><family>A</family><prefer><family>b20</family></prefer></alias>"),
    );
    root.write(
        "etc/conf.d/10-a.conf",
        conf("<alias><family>A</family><prefer><family>a10</family></prefer></alias>"),
    );
    // Not digit-led or not `.conf`: skipped.
    root.write("etc/conf.d/README", "not xml");
    root.write("etc/conf.d/x-30.conf", "not xml");
    root.write("etc/conf.d/40-c.conf.bak", "not xml");
    root.write(
        "home/.config/fontconfig/fonts.conf",
        conf("<alias><family>A</family><prefer><family>user</family></prefer></alias>"),
    );
    root.write(
        "home/home.conf",
        conf("<alias><family>A</family><prefer><family>tilde</family></prefer></alias>"),
    );
    let config = Config::load(&r.join("etc/fonts.conf"), &environment(r));
    let d = &config.diagnostics;
    assert_eq!(d.files, 5);
    assert_eq!((d.missing, d.missing_ignored), (1, 1));
    assert_eq!(d.malformed, 0);
    assert_eq!(d.other.get("cachedir"), Some(&1));
    assert_eq!(d.other.get("config"), Some(&1));
    let home = r.join("home");
    assert_eq!(
        config.directories,
        [
            PathBuf::from("/abs/fonts"),
            home.join(".local/share/fonts"),
            r.join("share/fonts"),
            home.join(".fonts"),
            fs::canonicalize(r.join("etc")).unwrap().join("rel"),
        ]
    );
    // Each prepend lands just before the matched family, in rule order.
    assert_eq!(
        applied(&config.pattern_rules, &["A"]),
        ["root", "a10", "b20", "user", "tilde", "A"]
    );
}

#[test]
fn skips_cycles_repeats_and_includes_past_the_depth_limit() {
    let root = TempDir::new("cycles");
    root.write(
        "etc/fonts.conf",
        conf("<include>a.conf</include><include>a.conf</include><include>chain0.conf</include>"),
    );
    root.write(
        "etc/a.conf",
        conf("<include>b.conf</include><alias><family>A</family><accept><family>a</family></accept></alias>"),
    );
    root.write(
        "etc/b.conf",
        conf("<include>a.conf</include><include>fonts.conf</include>"),
    );
    // chain0 is at depth 1; chain15 at depth 16 includes chain16.
    for level in 0..20 {
        root.write(
            &format!("etc/chain{level}.conf"),
            conf(&format!(
                "<include>chain{}.conf</include><dir>/level{level}</dir>",
                level + 1
            )),
        );
    }
    root.write("etc/bad.conf", "<fontconfig><dir>unclosed</fontconfig>");
    let config = Config::load(
        &root.path().join("etc/fonts.conf"),
        &environment(root.path()),
    );
    let d = &config.diagnostics;
    // a.conf again from the root and from b.conf, and fonts.conf from b.
    assert_eq!(d.repeated, 3);
    assert_eq!(d.too_deep, 1);
    // Each file's include comes before its `<dir>`, so the deepest first.
    assert_eq!(config.directories.len(), 16);
    assert_eq!(config.directories.first(), Some(&PathBuf::from("/level15")));
    assert_eq!(config.directories.last(), Some(&PathBuf::from("/level0")));
    assert_eq!(d.files, 3 + 16);
    let broken = Config::load(&root.path().join("etc/bad.conf"), &environment(root.path()));
    assert_eq!(broken.diagnostics.malformed, 1);
    let missing = Config::load(
        &root.path().join("etc/none.conf"),
        &environment(root.path()),
    );
    assert_eq!(missing.diagnostics.missing, 1);
}

#[test]
fn aliases_prepend_append_and_append_last() {
    let body = "<alias><family>Foo</family>
                  <prefer><family>P1</family><family>P2</family></prefer>
                  <accept><family>A</family></accept>
                  <default><family>D</family></default></alias>";
    assert_eq!(
        substituted(body, &["Foo", "Bar"]),
        ["P1", "P2", "Foo", "A", "Bar", "D"]
    );
    // The family test ignores case and blanks.
    assert_eq!(substituted(body, &["f O o"])[0], "P1");
    assert_eq!(substituted(body, &["Bar"]), ["Bar"]);
}

#[test]
fn applies_match_edits_as_fontconfig_does() {
    // Fontconfig's own example: names without a generic get sans-serif.
    let generic = "<match target=\"pattern\">
          <test qual=\"all\" name=\"family\" compare=\"not_eq\"><string>sans-serif</string></test>
          <test qual=\"all\" name=\"family\" compare=\"not_eq\"><string>serif</string></test>
          <edit name=\"family\" mode=\"append_last\"><string>sans-serif</string></edit>
        </match>";
    assert_eq!(substituted(generic, &["X", "Y"]), ["X", "Y", "sans-serif"]);
    assert_eq!(substituted(generic, &["X", "serif"]), ["X", "serif"]);
    let edit = |mode: &str| {
        format!(
            "<match><test name=\"family\"><string>B</string></test>
               <edit name=\"family\" mode=\"{mode}\"><string>N1</string><string>N2</string></edit>
               <edit name=\"family\" mode=\"append\"><string>after</string></edit></match>"
        )
    };
    let abc = ["A", "B", "C"];
    assert_eq!(
        substituted(&edit("assign"), &abc),
        ["A", "N1", "after", "N2", "C"]
    );
    assert_eq!(
        substituted(&edit("assign_replace"), &abc),
        ["N1", "N2", "after"]
    );
    assert_eq!(
        substituted(&edit("prepend"), &abc),
        ["A", "N1", "N2", "B", "after", "C"]
    );
    assert_eq!(
        substituted(&edit("prepend_first"), &abc),
        ["N1", "N2", "A", "B", "after", "C"]
    );
    assert_eq!(
        substituted(&edit("append"), &abc),
        ["A", "B", "after", "N1", "N2", "C"]
    );
    assert_eq!(
        substituted(&edit("append_last"), &abc),
        ["A", "B", "after", "C", "N1", "N2"]
    );
    assert_eq!(substituted(&edit("delete"), &abc), ["A", "C", "after"]);
    assert_eq!(substituted(&edit("delete_all"), &abc), ["after"]);
    assert_eq!(substituted(&edit("assign"), &["A"]), ["A"]);
    // `first` and `not_first`, `contains`, and a weight test.
    let first = "<match><test qual=\"first\" name=\"family\"><string>B</string></test>
                   <edit name=\"family\" mode=\"prepend\"><string>hit</string></edit></match>";
    assert_eq!(substituted(first, &abc), abc);
    assert_eq!(substituted(first, &["B"]), ["hit", "B"]);
    let contains = "<match><test name=\"family\" compare=\"contains\"><string>ou</string></test>
                      <test name=\"weight\" compare=\"less\"><const>bold</const></test>
                      <edit name=\"family\" mode=\"append_last\"><string>hit</string></edit></match>";
    assert_eq!(substituted(contains, &["Courier"]), ["Courier", "hit"]);
    assert_eq!(substituted(contains, &["Arial"]), ["Arial"]);
}

#[test]
fn counts_what_it_skips() {
    let root = TempDir::new("skips");
    let body = "<match><test name=\"lang\"><string>ja</string></test>
                  <edit name=\"family\"><string>never</string></edit></match>
                <match target=\"scan\"><edit name=\"family\"><string>never</string></edit></match>
                <match><test name=\"family\"><name>family</name></test>
                  <edit name=\"family\"><string>never</string></edit></match>
                <match><test name=\"family\" qual=\"bogus\"><string>X</string></test>
                  <edit name=\"family\" mode=\"append\"><string>kept</string></edit>
                  <edit name=\"antialias\"><bool>true</bool></edit>
                  <edit name=\"family\"><plus><int>1</int></plus></edit></match>
                <match target=\"font\"><edit name=\"family\"><string>no</string></edit></match>
                <selectfont><rejectfont><pattern><patelt name=\"lang\"><string>x</string></patelt></pattern></rejectfont><bogus/></selectfont>
                <reset-dirs/><description>d</description>";
    let config = Config::parse(
        &conf(body),
        &root.path().join("x.conf"),
        &environment(root.path()),
    );
    let d = &config.diagnostics;
    assert_eq!(d.skipped_matches, 3);
    assert_eq!(d.invalid, 1);
    assert_eq!(d.skipped_edits, 3);
    assert_eq!(d.skipped_selectors, 2);
    assert_eq!(d.other.get("reset-dirs"), Some(&1));
    assert_eq!(d.other.get("description"), Some(&1));
    assert_eq!(config.pattern_rules.len(), 1);
    assert_eq!(config.font_rules.len(), 0);
    assert_eq!(applied(&config.pattern_rules, &["Y"]), ["Y", "kept"]);
}

/// The rules a pattern's names call for, in turn, have the effect of
/// every rule tried in document order, for random rules over few names.
#[test]
fn rules_found_by_name_act_as_every_rule_tried_in_order() {
    const NAMES: [&str; 8] = ["A", "a", "B", "A A", "é", "É", "Straße", "STRASSE"];
    let environment = environment(Path::new("/"));
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    let mut changed = 0;
    for _ in 0..500 {
        let pick = |random: &mut Random, from: &[&'static str]| from[random.below(from.len())];
        let names = |random: &mut Random, element: &str, least: usize| -> String {
            (0..least + random.below(3))
                .map(|_| format!("<{element}>{}</{element}>", pick(random, &NAMES)))
                .collect()
        };
        let mut body = String::new();
        for _ in 0..1 + random.below(12) {
            if random.below(2) == 0 {
                let family = names(&mut random, "family", 1);
                let [prefer, accept, default] = [(); 3].map(|()| names(&mut random, "family", 0));
                body += &format!(
                    "<alias>{family}<prefer>{prefer}</prefer><accept>{accept}</accept>
                     <default>{default}</default></alias>"
                );
                continue;
            }
            body += "<match>";
            for _ in 0..1 + random.below(3) {
                let qual = pick(&mut random, &["any", "any", "all", "first", "not_first"]);
                let compare = pick(&mut random, &["eq", "eq", "eq", "not_eq", "contains"]);
                let blanks = pick(&mut random, &["true", "false"]);
                let test = names(&mut random, "string", 1);
                body += &format!(
                    "<test name=\"family\" qual=\"{qual}\" compare=\"{compare}\"
                      ignore-blanks=\"{blanks}\">{test}</test>"
                );
                if random.below(2) == 0 {
                    let modes = [
                        ["assign", "assign_replace", "prepend", "prepend_first"],
                        ["append", "append_last", "delete", "delete_all"],
                    ];
                    let mode = pick(&mut random, modes.as_flattened());
                    let edit = names(&mut random, "string", 0);
                    body += &format!("<edit name=\"family\" mode=\"{mode}\">{edit}</edit>");
                }
            }
            body += "</match>";
        }
        let config = Config::parse(&conf(&body), Path::new("/x.conf"), &environment);
        for _ in 0..4 {
            let families = (0..random.below(4)).map(|_| Name::new(pick(&mut random, &NAMES)));
            let mut pattern = Pattern {
                family: families.collect(),
                ..Pattern::default()
            };
            let (given, mut every) = (pattern.clone(), pattern.clone());
            config.pattern_rules.apply(&mut pattern, None);
            config.pattern_rules.try_every(&mut every, None);
            let texts = |pattern: &Pattern| -> Vec<Arc<str>> {
                pattern
                    .family
                    .iter()
                    .map(|name| name.text.clone())
                    .collect()
            };
            assert_eq!(texts(&pattern), texts(&every), "{body}");
            changed += usize::from(texts(&pattern) != texts(&given));
        }
    }
    assert!(changed > 500, "{changed}");
}

/// What Fontconfig 2.18.4's `FcWeightFromOpenTypeDouble` gives.
#[test]
fn converts_weights_like_fontconfig() {
    for (css, weight) in [
        (0.0, 0.0),
        (100.0, 0.0),
        (125.0, 10.0),
        (200.0, 40.0),
        (300.0, 50.0),
        (350.0, 55.0),
        (380.0, 75.0),
        (400.0, 80.0),
        (450.0, 90.0),
        (500.0, 100.0),
        (600.0, 180.0),
        (700.0, 200.0),
        (800.0, 205.0),
        (900.0, 210.0),
        (1000.0, 215.0),
        (1100.0, 215.0),
        (f32::NAN, 215.0),
    ] {
        assert_eq!(rules::fontconfig_weight(css), weight, "{css}");
    }
}

#[test]
fn matches_globs_like_fontconfig() {
    use rules::glob_match;
    assert!(glob_match(
        b"/usr/share/fonts/ugly*",
        b"/usr/share/fonts/uglyfont/a.ttf"
    ));
    assert!(glob_match(b"*.pcf.gz", b"/x/y.pcf.gz"));
    assert!(!glob_match(b"*.pcf.gz", b"/x/y.pcf"));
    assert!(glob_match(b"/a/?/c", b"/a/b/c"));
    assert!(!glob_match(b"/a/?/c", b"/a/bb/c"));
    assert!(glob_match(b"*a*b*c*", b"xxaxxbxxcxx"));
    assert!(!glob_match(b"*a*b*c*", b"xxaxxcxxbxx"));
    assert!(glob_match(b"", b""));
    assert!(!glob_match(b"", b"a"));
    // Many stars stay quadratic at worst.
    let text = vec![b'a'; 4000];
    let glob = [b"*a".repeat(50), b"b".to_vec()].concat();
    assert!(!glob_match(&glob, &text));
}

/// Writes `fonts` under `root/fonts/` and `body` as the configuration
/// with that directory, ages the fonts, and scans.
fn collection_of(root: &TempDir, body: &str, fonts: &[(&str, Vec<u8>)]) -> FontCollection {
    for (name, data) in fonts {
        root.write(&format!("fonts/{name}"), data);
    }
    let dir = root.path().join("fonts");
    root.write(
        "etc/fonts.conf",
        conf(&format!("<dir>{}</dir>{body}", dir.display())),
    );
    age(&dir);
    FontCollection::scan(options(root.path()))
}

#[test]
fn records_names_styles_scripts_colors_and_collections() {
    let root = TempDir::new("records");
    let bold_italic = Spec {
        family: "Fam Bold Italic",
        subfamily: "Bold Italic",
        typographic: Some("Fam"),
        weight: 700,
        width: 3,
        selection: 1,
        scripts: vec![b"latn", b"cyrl", b"latn"],
        ..Spec::default()
    };
    let oblique = Spec {
        family: "Fam",
        subfamily: "Oblique",
        selection: 1 << 9,
        italic_angle: -12,
        morx: true,
        colr: true,
        scripts: Vec::new(),
        ..Spec::default()
    };
    let variable = Spec {
        family: "Var",
        axes: vec![
            (b"wght", 100.0, 400.0, 900.0),
            (b"wdth", 75.0, 100.0, 100.0),
            (b"slnt", -15.0, 0.0, 0.0),
        ],
        instances: vec![(300, vec![700.0, 75.0, -15.0])],
        ..Spec::default()
    };
    let fonts = [
        (
            "pair.ttc",
            collection(&[font(&bold_italic), font(&oblique)]),
        ),
        ("var.ttf", font(&variable)),
        ("notes.txt", b"not a font".to_vec()),
    ];
    let collection = collection_of(&root, "", &fonts);
    let faces = collection.faces();
    assert_eq!(faces.len(), 3);
    assert_eq!(collection.report().walk.not_fonts, 1);
    let a = &faces[0];
    assert_eq!((a.index, a.family()), (0, Some("Fam Bold Italic")));
    assert_eq!(a.typographic_family(), Some("Fam"));
    assert!(a.family_names().eq(["Fam", "Fam Bold Italic"]));
    assert_eq!(
        (a.weight, a.width),
        (Interval::point(700.0), Interval::point(75.0))
    );
    assert_eq!((a.italic, a.oblique), (Some(Interval::point(1.0)), None));
    assert!(a.scripts().eq([Tag::new(b"cyrl"), Tag::new(b"latn")]));
    assert!(a.has_script(Tag::new(b"latn")) && !a.has_script(Tag::new(b"arab")));
    assert!(!a.morx_only && !a.color.any() && !a.outlines);
    assert!(a.coverage().contains('q') && !a.coverage().contains('Q'));
    assert_eq!(a.coverage().len(), 26);
    let b = &faces[1];
    assert_eq!(b.index, 1);
    assert_eq!((b.italic, b.oblique), (None, Some(Interval::point(12.0))));
    assert!(b.morx_only);
    assert_eq!(b.color, ColorFormats(ColorFormats::COLR_V0));
    let v = &faces[2];
    assert_eq!(
        v.weight,
        Interval {
            min: 100.0,
            max: 900.0
        }
    );
    assert_eq!(
        v.width,
        Interval {
            min: 75.0,
            max: 100.0
        }
    );
    assert_eq!(
        v.oblique,
        Some(Interval {
            min: 0.0,
            max: 15.0
        })
    );
    assert_eq!(v.axes, Axes(Axes::WGHT | Axes::WDTH | Axes::SLNT));
    assert!(v.named_instances().eq([NamedStyle {
        name: Some("Instance 0"),
        weight: 700.0,
        width: 75.0,
        italic: 0.0,
        oblique: 15.0,
    }]));
    // Both faces of the collection are filed under the typographic name,
    // the first also under its own.
    assert_eq!(collection.family("fam"), [a, b]);
    assert_eq!(collection.family("FamBold Italic"), [a]);
    // A face loads on demand, once.
    let face = collection.face(b).unwrap();
    assert!(Arc::ptr_eq(&face, &collection.face(b).unwrap()));
    assert_eq!(face.glyph('b'), Some(2));
}

#[test]
fn reads_italic_and_oblique_from_subfamily_name_when_os2_bits_are_regular() {
    let root = TempDir::new("style-name-slope");
    // Mirrors RedHatText-Italic.otf and RedHatText-LightItalic.otf:
    // `fsSelection` sets REGULAR + USE_TYPO_METRICS (0x00C0), name ID 2 is
    // "Regular", and only name ID 17 names the italic style.
    let italic_regular_bits = Spec {
        family: "Red Hat Text Italic",
        subfamily: "Regular",
        typographic: Some("Red Hat Text"),
        weight: 400,
        selection: 0x00c0,
        italic_angle: -12,
        names: vec![(17, "Italic".into())],
        ..Spec::default()
    };
    let light_italic = Spec {
        family: "Red Hat Text Light Italic",
        subfamily: "Regular",
        typographic: Some("Red Hat Text"),
        weight: 300,
        selection: 0x00c0,
        italic_angle: -12,
        names: vec![(17, "Light Italic".into())],
        ..Spec::default()
    };
    let regular = Spec {
        family: "Red Hat Text",
        subfamily: "Regular",
        typographic: Some("Red Hat Text"),
        weight: 400,
        selection: 0x00c0,
        ..Spec::default()
    };
    let camel_oblique = Spec {
        family: "Camel",
        subfamily: "BoldOblique",
        weight: 700,
        selection: 0x00c0,
        italic_angle: -10,
        ..Spec::default()
    };
    // An upright script font with a non-zero `post` angle stays upright, and
    // words containing "it" or "slant" as substrings do not match.
    let slanted_regular = Spec {
        family: "Script",
        subfamily: "Regular",
        selection: 0x00c0,
        italic_angle: -15,
        ..Spec::default()
    };
    let false_friends = Spec {
        family: "Friends",
        subfamily: "Light White Title Unslanted",
        selection: 0x00c0,
        ..Spec::default()
    };
    let collection = collection_of(
        &root,
        "",
        &[
            ("0-italic.ttf", font(&italic_regular_bits)),
            ("1-light-italic.ttf", font(&light_italic)),
            ("2-regular.ttf", font(&regular)),
            ("3-oblique.ttf", font(&camel_oblique)),
            ("4-script.ttf", font(&slanted_regular)),
            ("5-friends.ttf", font(&false_friends)),
        ],
    );
    let faces = collection.faces();
    assert_eq!(
        (faces[0].italic, faces[0].oblique),
        (Some(Interval::point(1.0)), None)
    );
    assert_eq!(
        (faces[1].italic, faces[1].oblique),
        (Some(Interval::point(1.0)), None)
    );
    assert_eq!(
        (faces[2].italic, faces[2].oblique),
        (Some(Interval::point(0.0)), Some(Interval::point(0.0)))
    );
    assert_eq!(
        (faces[3].italic, faces[3].oblique),
        (None, Some(Interval::point(10.0)))
    );
    assert_eq!(
        (faces[4].italic, faces[4].oblique),
        (Some(Interval::point(0.0)), Some(Interval::point(0.0)))
    );
    assert_eq!(
        (faces[5].italic, faces[5].oblique),
        (Some(Interval::point(0.0)), Some(Interval::point(0.0)))
    );
    // Asking for upright weight 400 selects Regular even though Italic comes
    // first in walk order.
    let found = collection
        .match_face(&Query::family("Red Hat Text"))
        .unwrap();
    assert!(found.path.ends_with("2-regular.ttf"));
    assert_eq!(found.slope, Chosen::Oblique(0.0));
    let found_italic = collection
        .match_face(&Query {
            families: vec!["Red Hat Text".into()],
            slope: Slope::Italic,
            ..Query::default()
        })
        .unwrap();
    assert!(found_italic.path.ends_with("0-italic.ttf"));
    assert_eq!(found_italic.slope, Chosen::Italic(1.0));

    // Edge cases: negation prefixes stay upright, numbered styles stay italic,
    // acronym camelCase splits, European italic words match, non-ASCII letters
    // do not split words, and an empty name ID 17 falls back to name ID 2.
    let edge_root = TempDir::new("style-name-slope-edges");
    let upright = (Some(Interval::point(0.0)), Some(Interval::point(0.0)));
    let is_italic = (Some(Interval::point(1.0)), None);
    let is_oblique = (None, Some(Interval::point(14.0)));
    let cases = [
        ("NonItalic", None, upright),
        ("Non-Italic", None, upright),
        ("No Slant", None, upright),
        ("Not Oblique", None, upright),
        ("UnSlanted", None, upright),
        ("Éitalic", None, upright),
        ("No. 2 Italic", None, is_italic),
        ("VFItalic", None, is_italic),
        ("OTFOblique", None, is_oblique),
        ("Gras Italique", None, is_italic),
        ("Grassetto Corsivo", None, is_italic),
        ("Italic", Some(""), is_italic),
    ];
    let files: Vec<(String, Vec<u8>)> = cases
        .iter()
        .enumerate()
        .map(|(i, &(subfamily, typo, _))| {
            let names = typo.map_or_else(Vec::new, |t| vec![(17, t.into())]);
            let spec = Spec {
                family: "Edge",
                subfamily,
                selection: 0x00c0,
                names,
                ..Spec::default()
            };
            (format!("{i:02}.ttf"), font(&spec))
        })
        .collect();
    let refs: Vec<(&str, Vec<u8>)> = files
        .iter()
        .map(|(name, data)| (name.as_str(), data.clone()))
        .collect();
    let edge_collection = collection_of(&edge_root, "", &refs);
    for (face, &(subfamily, typo, expected)) in edge_collection.faces().iter().zip(&cases) {
        assert_eq!(
            (face.italic, face.oblique),
            expected,
            "subfamily={subfamily:?} typo={typo:?}"
        );
    }
}

/// The test fonts' coverage against what their faces map. O(0x30000 × log
/// s) per face.
#[test]
fn coverage_agrees_with_the_faces_cmap() {
    let root = TempDir::new("coverage");
    let mut fonts: Vec<(String, Vec<u8>)> = ["ComicMono.ttf", "ComicNeue-Bold.ttf"]
        .iter()
        .map(|name| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fonts")
                .join(name);
            (name.to_string(), fs::read(path).unwrap())
        })
        .collect();
    let harfbuzz =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/harfbuzz/test/api/fonts");
    for name in [
        "Mplus1p-Regular.ttf",
        "NotoColorEmoji.subset.ttf",
        "Roboto-Regular.abc.cmap-format12-only.ttf",
        "SourceSansPro-Regular.otf",
    ] {
        match fs::read(harfbuzz.join(name)) {
            Ok(data) => fonts.push((name.to_string(), data)),
            Err(_) => not_run(
                "coverage of a font",
                &format!("harfbuzz/test/api/fonts/{name}"),
            ),
        }
    }
    let named: Vec<(&str, Vec<u8>)> = fonts.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
    let collection = collection_of(&root, "", &named);
    assert_eq!(collection.faces().len(), fonts.len());
    for record in collection.faces() {
        let face = collection.face(record).unwrap();
        for c in (0..0x30000).filter_map(char::from_u32) {
            assert_eq!(
                record.coverage().contains(c),
                face.glyph(c).is_some(),
                "{} U+{:04X}",
                record.path().display(),
                c as u32
            );
        }
    }
}

/// A walk against a previous index keeps what is unchanged and gives what a
/// walk from nothing gives, whichever entry first differs.
#[test]
fn walks_against_a_previous_index_as_from_nothing() {
    let root = TempDir::new("prefix");
    let roots = [root.path().join("one"), root.path().join("two")];
    let accept = |_: &Path| true;
    let walked = |old: scan::Index| {
        let (index, stats) = indexed(&roots, &old, Some(&accept));
        let (fresh, _) = indexed(&roots, &scan::Index::default(), Some(&accept));
        assert_eq!(index, fresh);
        // Every walk's index passes the cache decoder's checks.
        assert!(round_trip(&index).is_ok());
        (index, stats)
    };
    // Sets `relative`'s modification time `step` seconds after a time
    // long past the racy window.
    let base = SystemTime::now() - Duration::from_secs(600);
    let set = |relative: &str, step: u64| {
        let path = root.path().join(relative);
        let time = base + Duration::from_secs(step);
        fs::File::open(path).unwrap().set_modified(time).unwrap();
    };
    root.write("one/a.ttf", font(&spec("A", "a")));
    root.write("one/b.ttf", font(&spec("B", "b")));
    root.write("one/sub/c.ttf", font(&spec("C", "c")));
    root.write("two/d.ttf", font(&spec("D", "d")));
    root.write("two/notes.txt", "not a font");
    for path in [
        "one/a.ttf",
        "one/b.ttf",
        "one/sub/c.ttf",
        "two/d.ttf",
        "two/notes.txt",
        "one/sub",
        "one",
        "two",
    ] {
        set(path, 0);
    }
    let (index, _) = walked(scan::Index::default());
    // Unchanged.
    let (index, stats) = walked(index);
    assert_eq!((stats.reused, stats.read, stats.listed), (5, 0, 0));
    // A file changed in place after the first.
    root.write("one/b.ttf", font(&spec("B", "bc")));
    set("one/b.ttf", 1);
    let (index, stats) = walked(index);
    assert_eq!((stats.reused, stats.read, stats.listed), (4, 1, 0));
    // A file added before every other, and a subdirectory removed.
    root.write("one/0.ttf", font(&spec("Zero", "z")));
    set("one/0.ttf", 2);
    fs::remove_dir_all(root.path().join("one/sub")).unwrap();
    set("one", 2);
    let (index, stats) = walked(index);
    assert_eq!((stats.reused, stats.read, stats.listed), (4, 1, 1));
    // The second root removed, after everything else was met unchanged.
    fs::remove_dir_all(&roots[1]).unwrap();
    let (mut index, stats) = walked(index);
    assert_eq!((stats.reused, stats.read, index.files.len()), (3, 0, 3));
    // Times stored before the clock went back to within the racy window of
    // them, as the file system keeps them: the directory is listed and the
    // file read again, and both are stored as unverified, to be checked
    // again by the next walk.
    let future = SystemTime::now() + Duration::from_secs(3600);
    let (dir, path) = (&roots[0], root.path().join("one/a.ttf"));
    for changed in [dir, &path] {
        let changed = fs::File::open(changed).unwrap();
        changed.set_modified(future).unwrap();
    }
    let kept = |path: &Path| {
        let meta = fs::metadata(path).unwrap();
        (scan::mtime(&meta), scan::ctime(&meta))
    };
    let stored = index.directories.iter_mut().find(|d| d.path == *dir);
    let stored = stored.unwrap();
    (stored.mtime, stored.ctime) = kept(dir);
    let file = index.files.iter_mut().find(|f| f.path() == path).unwrap();
    (file.mtime, file.ctime) = kept(&path);
    let (index, stats) = walked(index);
    assert_eq!((stats.reused, stats.read, stats.listed), (2, 1, 1));
    let stored = index.directories.iter().find(|d| d.path == *dir);
    assert_eq!(stored.unwrap().mtime, scan::UNVERIFIED);
    let file = index.files.iter().find(|f| f.path() == path).unwrap();
    assert_eq!(file.mtime, scan::UNVERIFIED);
}

/// A Chinese font of a stroke and two characters, which each place it `off`
/// their box from 0 to 100, with a program (0x0100).
fn strokes(family: &'static str, off: i16) -> Vec<u8> {
    let square = [(0, 0), (0, 100), (100, 100), (100, 0)].map(|(x, y)| (x, y, true));
    let stroke = glyf::simple_glyph(&[square.to_vec()], false);
    let character = glyf::composite(&[(0, 0x0102, [0, -off], vec![])]);
    font(&Spec {
        glyphs: vec![stroke, character.clone(), character],
        ..spec(family, "一丁")
    })
}

/// A Chinese font whose bytecode alone puts its strokes in place, which its
/// glyphs' boxes tell, is left out, so that another font draws the text; one
/// whose strokes lie in place stays. A caller who opens either is told.
#[test]
fn leaves_out_a_face_that_needs_its_bytecode() {
    let root = TempDir::new("bytecode");
    let (strewn, placed) = (strokes("Strewn", 500), strokes("Placed", 20));
    root.write("fonts/a.ttf", &strewn);
    root.write("fonts/b.ttf", &placed);
    let (index, stats) = indexed(&[root.path().join("fonts")], &scan::Index::default(), None);
    let families: Vec<_> = index.faces.iter().map(|face| face.family()).collect();
    assert_eq!(families, [Some("Placed")]);
    assert_eq!((index.files.len(), stats.failed_faces), (2, 1));
    let needs = |data| Face::parse(data, 0).unwrap().needs_bytecode();
    assert_eq!(
        [strewn, placed].map(|data| needs(data.into())),
        [true, false]
    );
}

/// Two faces in one TTC that share the exact same `cmap` (same offset and
/// length) and both have `fpgm` must evaluate `needs_bytecode` independently
/// from each face's own `head`/`loca`/`glyf`.
#[test]
fn ttc_shared_cmap_checks_bytecode_per_face() {
    fn share_cmap(ttc: &mut [u8], face0_len: usize) {
        let header = 12 + 4 * 2;
        let cmap_offset = |data: &[u8], base: usize| -> Option<usize> {
            let count = u16::from_be_bytes([data[base + 4], data[base + 5]]) as usize;
            (0..count).find_map(|i| {
                let rec = base + 12 + 16 * i;
                (&data[rec..rec + 4] == b"cmap").then_some(rec + 8)
            })
        };
        let off0 = cmap_offset(ttc, header).expect("face 0 cmap");
        let off1 = cmap_offset(ttc, header + face0_len).expect("face 1 cmap");
        let bytes0: [u8; 8] = ttc[off0..off0 + 8].try_into().unwrap();
        ttc[off1..off1 + 8].copy_from_slice(&bytes0);
    }

    let strewn = strokes("Strewn", 500);
    let placed = strokes("Placed", 20);

    let mut strewn_first = collection(&[strewn.clone(), placed.clone()]);
    share_cmap(&mut strewn_first, strewn.len());
    let root1 = TempDir::new("ttc-cmap-a");
    root1.write("fonts/ab.ttc", &strewn_first);
    let (index1, stats1) = indexed(&[root1.path().join("fonts")], &scan::Index::default(), None);
    let families1: Vec<_> = index1.faces.iter().map(|face| face.family()).collect();
    assert_eq!(families1, [Some("Placed")]);
    assert_eq!(stats1.failed_faces, 1);

    let mut placed_first = collection(&[placed.clone(), strewn.clone()]);
    share_cmap(&mut placed_first, placed.len());
    let root2 = TempDir::new("ttc-cmap-b");
    root2.write("fonts/ba.ttc", &placed_first);
    let (index2, stats2) = indexed(&[root2.path().join("fonts")], &scan::Index::default(), None);
    let families2: Vec<_> = index2.faces.iter().map(|face| face.family()).collect();
    assert_eq!(families2, [Some("Placed")]);
    assert_eq!(stats2.failed_faces, 1);
}

/// When a truncated `name` table finishes ID 16 with `MAX_NAMES` entries and
/// then truncates ID 21 while repeating a name ID 16 already added, rollback
/// must only discard ID 21's new additions rather than deleting ID 16's name.
/// Repeated oversized names must also deduplicate against the per-ID cap.
#[test]
fn truncated_name_rollback_preserves_prior_id_and_dedups_oversized() {
    fn patch_name_table(font: &mut [u8], new_name: &[u8]) {
        let count = u16::from_be_bytes([font[4], font[5]]) as usize;
        let rec = (0..count)
            .find_map(|i| {
                let at = 12 + 16 * i;
                (&font[at..at + 4] == b"name").then_some(at)
            })
            .expect("name table");
        let new_offset = font.len() as u32;
        font[rec + 8..rec + 12].copy_from_slice(&new_offset.to_be_bytes());
        font[rec + 12..rec + 16].copy_from_slice(&(new_name.len() as u32).to_be_bytes());
    }

    // Build a truncated `name` table: ID 16 has MAX_NAMES distinct names (first
    // is "Shared"), ID 21 repeats "Shared" and adds "Dropped21", and count
    // declares one more record than is present so `truncated` is true.
    let mut records: Vec<(u16, String)> = (0..record::MAX_NAMES)
        .map(|i| {
            let s = if i == 0 {
                "Shared".to_owned()
            } else {
                format!("Fam{i}")
            };
            (16, s)
        })
        .collect();
    records.push((21, "Shared".to_owned()));
    records.push((21, "Dropped21".to_owned()));
    let refs: Vec<(u16, &str)> = records.iter().map(|(id, s)| (*id, s.as_str())).collect();
    let mut name = name_table(&refs);
    let declared = ((name.len() - 6) / 12 + 1) as u16;
    name[2..4].copy_from_slice(&declared.to_be_bytes());

    let mut data = font(&spec("Fallback", "a"));
    patch_name_table(&mut data, &name);
    data.extend_from_slice(&name);
    let root = TempDir::new("trunc-name-rollback");
    root.write("fonts/a.ttf", &data);
    let (index, _) = indexed(&[root.path().join("fonts")], &scan::Index::default(), None);
    let face = &index.faces[0];
    let names: Vec<_> = face.family_names().collect();
    assert!(names.contains(&"Shared"), "lost Shared: {names:?}");
    assert!(!names.contains(&"Dropped21"), "kept Dropped21: {names:?}");
    assert_eq!(names.len(), record::MAX_NAMES);

    // Oversized duplicate dedup: MAX_NAMES identical names whose decoded UTF-8
    // length exceeds MAX_NAME_BYTES (while raw UTF-16BE length stays within
    // 2 * MAX_NAME_BYTES) plus 1 valid short name in a truncated table must
    // deduplicate to per_id_count = 2 < MAX_NAMES and roll back "ShortKept".
    let over = "é".repeat(record::MAX_NAME_BYTES / 2 + 2);
    let mut over_records: Vec<(u16, &str)> = (0..record::MAX_NAMES)
        .map(|_| (16, over.as_str()))
        .collect();
    over_records.push((16, "ShortKept"));
    let mut over_name = name_table(&over_records);
    let over_declared = ((over_name.len() - 6) / 12 + 1) as u16;
    over_name[2..4].copy_from_slice(&over_declared.to_be_bytes());

    let mut over_data = font(&spec("Fallback", "a"));
    patch_name_table(&mut over_data, &over_name);
    over_data.extend_from_slice(&over_name);
    let root2 = TempDir::new("trunc-name-over");
    root2.write("fonts/b.ttf", &over_data);
    let (index2, _) = indexed(&[root2.path().join("fonts")], &scan::Index::default(), None);
    let names2: Vec<_> = index2.faces[0].family_names().collect();
    assert!(
        !names2.contains(&"ShortKept"),
        "did not roll back: {names2:?}"
    );
}

/// Entries a walk leaves out of its index (a rejected file, a link whose
/// target went, and a directory it cannot read) and a file it may not read,
/// which it indexes as unreadable, leave a walk against that index giving
/// it again, without reading the file, and the files and faces a walk from
/// nothing gives, while they stay so; the link's file is read once its
/// target is back, and the directory's file and the file once they can be
/// read. The unreadable directory comes while the walk still meets the
/// index in order, the unreadable file after it.
#[test]
fn walks_past_entries_it_could_not_index() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let root = TempDir::new("unindexed");
    let fonts = root.path().join("fonts");
    let roots = [fonts.clone()];
    let accept = |path: &Path| !path.ends_with("b.ttf");
    let walk = |old: &scan::Index| indexed(&roots, old, Some(&accept));
    let nothing = scan::Index::default();
    root.write("fonts/a.ttf", font(&spec("A", "a")));
    root.write("fonts/b.ttf", font(&spec("B", "b")));
    let target = root.write("target.ttf", font(&spec("C", "c")));
    symlink(&target, fonts.join("c.ttf")).unwrap();
    root.write("fonts/d.ttf", font(&spec("D", "d")));
    let file = root.write("fonts/z/e.ttf", font(&spec("E", "e")));
    root.write("fonts/f/f.ttf", font(&spec("F", "f")));
    root.write("fonts/g.ttf", font(&spec("G", "g")));
    age(root.path());
    let (dir, mode) = (fonts.join("f"), |mode| fs::Permissions::from_mode(mode));
    fs::set_permissions(&file, mode(0)).unwrap();
    fs::set_permissions(&dir, mode(0)).unwrap();
    // Root reads them all the same.
    let locked = fs::File::open(&file).is_err() && fs::read_dir(&dir).is_err();
    // Past the racy window of the file's status-change time, which no call
    // sets back, so that a walk trusts it.
    std::thread::sleep(Duration::from_nanos(scan::RACY as u64 + 100_000_000));
    let (index, _) = walk(&nothing);
    fs::remove_file(&target).unwrap();
    let (index, _) = walk(&index);
    let walks: Vec<_> = (0..2).map(|_| walk(&index)).collect();
    let (fresh, _) = walk(&nothing);
    fs::write(&target, font(&spec("C", "c"))).unwrap();
    age(&target);
    let (back, back_stats) = walk(&index);
    fs::set_permissions(&file, mode(0o644)).unwrap();
    fs::set_permissions(&dir, mode(0o755)).unwrap();
    let (opened, opened_stats) = walk(&back);
    let (fresh_opened, _) = walk(&nothing);
    for (again, stats) in &walks {
        assert_eq!(*again, index);
        assert_eq!(
            (again.files.clone(), again.faces.clone()),
            (fresh.files.clone(), fresh.faces.clone())
        );
        // a, d, g, and e, then f's file when it can be read; c's target is
        // gone, and f fails when it cannot.
        let expected = match locked {
            true => (4, 0, 0, 1, 1, 1),
            false => (5, 0, 0, 1, 1, 0),
        };
        let counts = (
            stats.reused,
            stats.read,
            stats.listed,
            stats.rejected,
            stats.dangling,
            stats.unreadable,
        );
        assert_eq!(counts, expected);
    }
    assert_eq!(back.files.len(), index.files.len() + 1);
    assert_eq!(back_stats.read, 1);
    // Readable again, e and f's file are read, and give their faces.
    assert_eq!(opened, fresh_opened);
    assert_eq!(opened_stats.read, 2 * usize::from(locked));
    assert!(opened.files.iter().all(|file| !file.unreadable));
    let families: Vec<_> = opened
        .faces
        .iter()
        .filter_map(|face| face.family())
        .collect();
    assert_eq!(families, ["A", "C", "D", "G", "F", "E"]);
}

/// A directory whose listing breaks off, as the kernel's of an ended
/// process's network files does, counts as unreadable for a walk, which
/// leaves it out of the index, and for the configuration.
#[test]
fn counts_a_directory_whose_listing_breaks_off_as_unreadable() {
    let root = TempDir::new("breaks-off");
    let mut ended = std::process::Command::new("true").spawn().unwrap();
    let dir = PathBuf::from(format!("/proc/{}/net", ended.id()));
    // It opens, and gives its error only once it is listed.
    let broken = (0..1000).any(|_| {
        std::thread::sleep(Duration::from_millis(1));
        fs::read_dir(&dir).is_ok_and(|mut entries| matches!(entries.next(), Some(Err(_))))
    });
    let (index, stats) = indexed(std::slice::from_ref(&dir), &scan::Index::default(), None);
    let config = Config::load(&dir, &environment(root.path()));
    ended.wait().unwrap();
    if !broken {
        eprintln!("not run: no directory whose listing breaks off");
        return;
    }
    assert_eq!((stats.unreadable, index.directories.len()), (1, 0));
    assert_eq!(config.diagnostics.unreadable, 1);
}

/// Roots walked in another order find each directory's stored entries by
/// path, listing none, and give what a walk from nothing gives.
#[test]
fn walks_reordered_roots_from_their_stored_entries() {
    let root = TempDir::new("reordered");
    let (one, two) = (root.path().join("one"), root.path().join("two"));
    root.write("one/a.ttf", font(&spec("A", "a")));
    root.write("one/sub/b.ttf", font(&spec("B", "b")));
    root.write("two/c.ttf", font(&spec("C", "c")));
    age(root.path());
    let nothing = scan::Index::default();
    let (index, _) = indexed(&[one.clone(), two.clone()], &nothing, None);
    let roots = [two, one];
    let (again, stats) = indexed(&roots, &index, None);
    let (fresh, _) = indexed(&roots, &nothing, None);
    assert_eq!(again, fresh);
    assert_eq!((stats.reused, stats.read, stats.listed), (3, 0, 0));
}

/// A start from a cache whose stored time the clock has not yet passed by
/// the racy window, as after the clock was set back, reads the file again
/// and writes the cache with the time unverified.
#[test]
fn reads_again_from_the_cache_what_the_clock_has_not_passed() {
    let root = TempDir::new("clock");
    collection_of(&root, "", &[("a.ttf", font(&spec("Alpha", "abc")))]);
    let future = SystemTime::now() + Duration::from_secs(3600);
    let file = root.path().join("fonts/a.ttf");
    fs::File::open(&file).unwrap().set_modified(future).unwrap();
    let mut index = cached(&root).unwrap();
    let meta = fs::metadata(&file).unwrap();
    index.files[0].mtime = scan::mtime(&meta);
    index.files[0].ctime = scan::ctime(&meta);
    cache_index(&root, &index);
    let warm = FontCollection::scan(options(root.path()));
    assert_eq!(warm.report().cache, CacheState::Loaded);
    assert_eq!((warm.report().walk.read, warm.report().walk.reused), (1, 0));
    assert!(warm.report().cache_written);
    let stored = cached(&root).unwrap();
    assert_eq!(stored.files[0].mtime, scan::UNVERIFIED);
}

/// A font file whose stat succeeds but whose read fails is kept in the
/// cache as unreadable: a warm start passes over it without reading it or
/// writing the cache, until a change of its permissions lets a start read
/// it and record its face.
#[test]
fn passes_over_an_unreadable_file_until_it_changes() {
    use std::os::unix::fs::PermissionsExt;
    let root = TempDir::new("locked");
    root.write("fonts/a.ttf", font(&spec("Alpha", "a")));
    let file = root.write("fonts/b.ttf", font(&spec("Beta", "b")));
    let dir = root.path().join("fonts");
    root.write(
        "etc/fonts.conf",
        conf(&format!("<dir>{}</dir>", dir.display())),
    );
    age(&dir);
    let mode = |mode| fs::Permissions::from_mode(mode);
    fs::set_permissions(&file, mode(0)).unwrap();
    if fs::File::open(&file).is_ok() {
        // Root reads it all the same.
        return;
    }
    // Within the racy window of its status-change time, it is stored as
    // unverified, for the next walk to read again.
    let (racy, _) = indexed(std::slice::from_ref(&dir), &scan::Index::default(), None);
    let locked = racy.files.iter().find(|entry| entry.path() == file);
    assert!(locked.is_some_and(|entry| entry.unreadable && entry.mtime == scan::UNVERIFIED));
    // Past the window, which no call sets back, a walk trusts the time.
    std::thread::sleep(Duration::from_nanos(scan::RACY as u64 + 100_000_000));
    let cold = FontCollection::scan(options(root.path()));
    let walk = cold.report().walk;
    assert_eq!((walk.read, walk.unreadable), (2, 1));
    assert!(cold.report().cache_written);
    assert!(cold.family("Beta").is_empty());
    let stored = cached(&root).unwrap();
    assert_eq!(stored, cold.list().index);
    let locked = stored.files.iter().find(|entry| entry.path() == file);
    assert!(locked.is_some_and(|entry| entry.unreadable && entry.faces == 0));
    for _ in 0..2 {
        let warm = FontCollection::scan(options(root.path()));
        assert_eq!(warm.report().cache, CacheState::Loaded);
        let walk = warm.report().walk;
        assert_eq!((walk.read, walk.reused, walk.unreadable), (0, 2, 0));
        assert!(!warm.report().cache_written);
        assert_eq!(warm.list().index, cold.list().index);
    }
    fs::set_permissions(&file, mode(0o644)).unwrap();
    let opened = FontCollection::scan(options(root.path()));
    let walk = opened.report().walk;
    assert_eq!((walk.read, walk.reused, walk.unreadable), (1, 1, 0));
    assert!(opened.report().cache_written);
    assert_eq!(opened.family("Beta").len(), 1);
}

#[test]
fn rescans_read_only_added_and_changed_files() {
    let root = TempDir::new("rescan");
    let first = collection_of(
        &root,
        "",
        &[
            ("a.ttf", font(&spec("Alpha", "abc"))),
            ("sub/b.ttf", font(&spec("Beta", "abc"))),
        ],
    );
    assert_eq!(first.faces().len(), 2);
    assert_eq!(first.report().walk.read, 2);
    assert_eq!(first.report().cache, CacheState::Missing);
    assert!(first.report().cache_written);
    let alpha = first.face(first.family("Alpha")[0]).unwrap();
    assert!(first.rescan().is_none());
    // Added, changed in place, and removed files.
    root.write("fonts/sub/c.ttf", font(&spec("Gamma", "xyz")));
    root.write("fonts/a.ttf", font(&spec("Alpha", "abcdef")));
    fs::remove_file(root.path().join("fonts/sub/b.ttf")).unwrap();
    let after = first.rescan().unwrap();
    assert_eq!(after.report().cache, CacheState::Previous);
    let walk = after.report().walk;
    assert_eq!(
        (walk.read, walk.reused, walk.files, walk.listed),
        (2, 0, 2, 1)
    );
    assert!(after.report().cache_written);
    assert!(after.family("Beta").is_empty());
    assert_eq!(after.faces().len(), 2);
    let gamma = after.family("Gamma")[0];
    assert!(gamma.coverage().contains('y'));
    let alpha_record = after.family("Alpha")[0];
    assert_eq!(alpha_record.coverage().len(), 6);
    let reloaded = after.face(after.family("Alpha")[0]).unwrap();
    assert!(!Arc::ptr_eq(&alpha, &reloaded));
    assert_eq!(reloaded.glyph('f'), Some(6));
    // Files written within the racy window are checked again.
    let racy = after.rescan().unwrap();
    assert_eq!((racy.report().walk.read, racy.report().walk.listed), (2, 1));
    // A loaded face of an unchanged file carries over.
    age(&root.path().join("fonts"));
    let aged = racy.rescan().unwrap();
    let gamma_face = aged.face(aged.family("Gamma")[0]).unwrap();
    root.write("fonts/a.ttf", font(&spec("Alpha", "a")));
    let again = aged.rescan().unwrap();
    assert_eq!(again.report().walk.read, 1);
    assert!(Arc::ptr_eq(
        &gamma_face,
        &again.face(again.family("Gamma")[0]).unwrap()
    ));
    // A file added in the tick of its directory's listing, which leaves
    // the directory's time as it was, is still found: the listing was
    // within the racy window, so the next walk lists the directory again.
    let dir = root.path().join("fonts/new");
    fs::create_dir(&dir).unwrap();
    let tick = fs::metadata(&dir).unwrap().modified().unwrap();
    let listed = again.rescan().unwrap();
    root.write("fonts/new/d.ttf", font(&spec("Delta", "d")));
    fs::File::open(&dir).unwrap().set_modified(tick).unwrap();
    assert_eq!(fs::metadata(&dir).unwrap().modified().unwrap(), tick);
    let found = listed.rescan().unwrap();
    assert_eq!(found.family("Delta").len(), 1);
}

#[test]
fn rescan_rechecks_files_within_the_two_second_racy_window_until_settled() {
    let root = TempDir::new("racy-window");
    root.write(
        "etc/fonts.conf",
        conf(&format!(
            "<dir>{}</dir>",
            root.path().join("fonts").display()
        )),
    );
    root.write("fonts/a.ttf", font(&spec("Alpha", "abc")));
    // First scan immediately after writing: within the two-second racy window,
    // so an immediate rescan re-reads the file and returns a new collection
    // even though nothing changed.
    let first = FontCollection::scan(options(root.path()));
    let racy = first.rescan().unwrap();
    assert_eq!(racy.report().walk.read, 1);
    assert_eq!(racy.faces(), first.faces());
    // Once the directory and file are older than two seconds, one rescan
    // records their settled timestamps and the next returns `None`.
    age(&root.path().join("fonts"));
    let settled = racy.rescan().unwrap();
    assert_eq!(settled.report().walk.read, 1);
    assert!(settled.rescan().is_none());
}

/// Though the files of a list from the cache share their records, and a changed
/// one has the size and time that it had.
#[test]
fn a_rescan_keeps_the_faces_of_unchanged_files_only() {
    let root = TempDir::new("carried");
    let names = ["Alpha", "Omega"];
    let [alpha, omega] = names.map(|name| font(&spec(name, "abc")));
    drop(collection_of(
        &root,
        "",
        &[("a.ttf", alpha), ("o.ttf", omega)],
    ));
    let cached = FontCollection::scan(options(root.path()));
    assert_eq!(cached.report().cache, CacheState::Loaded);
    let faces = |of: &FontCollection| names.map(|name| of.face(of.family(name)[0]).unwrap());
    let before = faces(&cached);
    let path = root.path().join("fonts/a.ttf");
    let meta = fs::metadata(&path).unwrap();
    root.write("fonts/a.ttf", font(&spec("Alpha", "bcd")));
    let file = fs::File::open(&path).unwrap();
    file.set_modified(meta.modified().unwrap()).unwrap();
    assert_eq!(file.metadata().unwrap().len(), meta.len());
    let after = faces(&cached.rescan().unwrap());
    assert!(!Arc::ptr_eq(&before[0], &after[0]));
    assert!(Arc::ptr_eq(&before[1], &after[1]));
}

/// Bit 63 of one word and bit 28 of the next, a change that leaves the
/// state alone where each step multiplies and rotates, change the checksum.
#[test]
fn checksums_two_changed_words_apart() {
    let bytes = |words: [u64; 2]| words.map(u64::to_le_bytes).concat();
    let words = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
    let changed = [words[0] ^ 1 << 63, words[1] ^ 1 << 28];
    assert_ne!(checksum(&bytes(words)), checksum(&bytes(changed)));
}

#[test]
fn starts_from_a_valid_cache_and_rebuilds_a_corrupt_one() {
    let root = TempDir::new("cache");
    let fonts = [
        ("a.ttf", font(&spec("Alpha", "abc"))),
        (
            "b.ttc",
            collection(&[font(&spec("Beta", "x")), font(&Spec::default())]),
        ),
    ];
    let settled = collection_of(&root, "", &fonts);
    let path = store(&root).place(FACES, b"").0;
    assert!(path.exists());
    let warm = FontCollection::scan(options(root.path()));
    assert_eq!(warm.report().cache, CacheState::Loaded);
    assert_eq!(warm.report().walk.read, 0);
    assert!(!warm.report().cache_written);
    assert_eq!(warm.faces(), settled.faces());
    // The encoding round-trips.
    let data = fs::read(&path).unwrap();
    let body = store(&root).read(FACES, b"").unwrap().unwrap();
    let body = body.body();
    assert_eq!(cache::encode(&cache::decode(body).unwrap()).unwrap(), body);
    // Every truncation is rejected, of the file and of what it holds.
    for length in 0..data.len() {
        assert!(store::check(&data[..length]).is_err(), "length {length}");
        let end = body.len().min(length);
        assert!(end == body.len() || cache::decode(&body[..end]).is_err());
    }
    // Flipped bytes fail the checksum or a check; with the checksum
    // recomputed, they reach the checks and still never panic.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut checked = 0;
    for _ in 0..2000 {
        let mut bad = data.clone();
        for _ in 0..1 + random() % 4 {
            let at = (random() as usize) % bad.len();
            bad[at] ^= 1 << (random() % 8);
        }
        if bad != data {
            assert!(store::check(&bad).is_err());
        }
        let bad = &bad[data.len() - body.len()..];
        checked += usize::from(cache::decode(bad) != Err(Corrupt("checksum")));
    }
    assert_eq!(checked, 2000);
    // A corrupt file is discarded and rewritten.
    fs::write(&path, &data[..data.len() / 2]).unwrap();
    let rebuilt = FontCollection::scan(options(root.path()));
    assert_eq!(
        rebuilt.report().cache,
        CacheState::Discarded(Corrupt("length"))
    );
    assert!(rebuilt.report().cache_written);
    assert_eq!(rebuilt.faces().len(), 3);
    assert!(cached(&root).is_ok());
}

/// The writer process of `concurrent_cache_writers_leave_one_whole_file`:
/// with `FAETYPE_TEST_WRITER` naming a test root, it scans the root and
/// writes the cache file 50 times; without, it does nothing.
#[test]
fn cache_writer_process() {
    let Some(root) = std::env::var_os("FAETYPE_TEST_WRITER") else {
        return;
    };
    let root = PathBuf::from(root);
    let collection = FontCollection::scan(options(&root));
    let store = Store::new(&options(&root)).unwrap();
    let body = cache::encode(&collection.list().index).unwrap();
    for _ in 0..50 {
        store.write(FACES, b"", &body).unwrap();
    }
}

#[test]
fn concurrent_cache_writers_leave_one_whole_file() {
    let root = TempDir::new("writers");
    collection_of(&root, "", &[("a.ttf", font(&spec("Alpha", "abc")))]);
    let index = FontCollection::scan(options(root.path()))
        .list()
        .index
        .clone();
    let dir = root.path().join("cache");
    // Four processes and four threads write at once; every read meanwhile
    // finds one whole file.
    let mut children: Vec<std::process::Child> = (0..4)
        .map(|_| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "discovery::tests::cache_writer_process"])
                .args(["--test-threads=1", "--quiet"])
                .env("FAETYPE_TEST_WRITER", root.path())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..20 {
                    cache_index(&root, &index);
                    assert_eq!(cached(&root).unwrap(), index);
                }
            });
        }
    });
    while children
        .iter_mut()
        .any(|child| child.try_wait().unwrap().is_none())
    {
        assert_eq!(cached(&root).unwrap(), index);
    }
    // Each child ran the writer test, not none.
    for child in children {
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
    assert_eq!(cached(&root).unwrap(), index);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
}

#[test]
fn rejects_cache_files_past_the_scan_s_limits() {
    let root = TempDir::new("hostile");
    collection_of(&root, "", &[("a.ttf", font(&spec("Alpha", "abc")))]);
    let index = FontCollection::scan(options(root.path()))
        .list()
        .index
        .clone();
    assert!(round_trip(&index).is_ok());
    // Each change keeps a valid checksum, as a hostile writer would.
    let rejected = |change: &dyn Fn(&mut scan::Index)| {
        let mut bad = index.clone();
        change(&mut bad);
        round_trip(&bad).is_err()
    };
    let entry = |i: &mut scan::Index, name: &str| {
        i.directories[0]
            .entries
            .push(name.as_ref(), scan::Kind::Directory)
    };
    // Entry names the walk never lists, and entries out of order.
    assert!(rejected(&|i| entry(i, "..")));
    assert!(rejected(&|i| entry(i, "0")));
    assert!(rejected(&|i| entry(i, &"z".repeat(256))));
    assert!(rejected(&|i| {
        i.directories[0].entries = scan::Entries::default();
        for n in 0..(1 << 18) + 1 {
            entry(i, &format!("{n:08}"));
        }
    }));
    // A path past `PATH_MAX`.
    assert!(rejected(&|i| {
        let mut records = record::Records::default();
        i.files[0].path_at = records.push_bytes(format!("/{}", "x".repeat(5000)).as_bytes());
        i.files[0].records = Arc::new(records);
    }));
    // Too many faces, and faces out of order.
    let face = index.faces[0].clone();
    assert!(rejected(&|i| {
        i.faces = vec![face.clone(); 1025];
        i.files[0].faces = 1025;
    }));
    assert!(rejected(&|i| {
        let mut later = face.clone();
        later.index = 5;
        i.faces.insert(0, later);
        i.files[0].faces += 1;
    }));
    // Colour formats no table gives.
    assert!(rejected(&|i| i.faces[0].color = ColorFormats(32)));
    // Files whose face counts together pass the index's limit, rejected
    // by the count before their faces are looked for.
    let mut counted = index.clone();
    let file = counted.files[0].clone();
    counted.files = (0..65)
        .map(|n| {
            let mut records = record::Records::default();
            let path_at = records.push_bytes(format!("/fonts/{n:02}.ttf").as_bytes());
            scan::FileEntry {
                records: Arc::new(records),
                path_at,
                faces: 1024,
                ..file.clone()
            }
        })
        .collect();
    counted.faces.clear();
    let decoded = round_trip(&counted);
    assert_eq!(decoded.err(), Some(Corrupt("count")));
    // Too many names, and a name past the limit.
    let edited = |edit: &dyn Fn(&mut record::Records, &mut record::Parts)| {
        let mut records = (*face.records).clone();
        let mut parts = face.parts;
        edit(&mut records, &mut parts);
        record::FaceRecord {
            records: Arc::new(records),
            parts,
            ..face.clone()
        }
    };
    let many = edited(&|records, parts| {
        let name = records.push_str("n");
        let mut list = Vec::new();
        for _ in 0..17 {
            list.extend(name.start.to_le_bytes());
            list.extend(name.len.to_le_bytes());
        }
        parts.replace_runs(records, Some(&list), None, None, None);
    });
    assert_eq!(many.family_names().len(), 17);
    assert!(rejected(&|i| i.faces[0] = many.clone()));
    let long = edited(&|records, parts| parts.set_name(0, records.push_str(&"x".repeat(300))));
    assert_eq!(long.family().map(str::len), Some(300));
    assert!(rejected(&|i| i.faces[0] = long.clone()));
}

/// A cached name must start and end where characters do, within the text:
/// the encoder rewrites names, so the file's bytes are changed, under a
/// checksum made again.
#[test]
fn rejects_cache_names_that_split_characters() {
    let root = TempDir::new("split");
    collection_of(&root, "", &[("a.ttf", font(&spec("Ärger", "a")))]);
    let index = FontCollection::scan(options(root.path()))
        .list()
        .index
        .clone();
    let file = cache::encode(&index).unwrap();
    let decoded = cache::decode(&file).unwrap();
    assert_eq!(decoded.faces[0].family(), Some("Ärger"));
    let start = decoded.faces[0].parts.name(0).start;
    let text = decoded.files[0].records.text.len() as u32;
    // The file with its face's subfamily at `start` for `len` bytes; the
    // face record ends the file.
    let named = |start: u32, len: u16| {
        let mut file = file.clone();
        let at = file.len() - cache::FACE + 4 + 6;
        file[at..at + 4].copy_from_slice(&start.to_le_bytes());
        file[at + 4..at + 6].copy_from_slice(&len.to_le_bytes());
        cache::decode(&file).err()
    };
    assert_eq!(named(start, 2), None);
    assert_eq!(named(start + 2, 4), None);
    assert_eq!(named(start + 1, 2), Some(Corrupt("name")));
    assert_eq!(named(start, 1), Some(Corrupt("name")));
    assert_eq!(named(text - 1, 2), Some(Corrupt("name")));
}

#[test]
fn rejects_cache_files_holding_what_a_scan_never_writes() {
    let root = TempDir::new("never");
    let variable = Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        instances: vec![(2, vec![700.0])],
        ..spec("Vary", "a")
    };
    let collection = collection_of(
        &root,
        "",
        &[
            ("a.ttf", font(&spec("Alpha", "a"))),
            ("sub/b.ttf", font(&variable)),
            ("sub/c.ttf", font(&spec("Gamma", "c"))),
        ],
    );
    let index = collection.list().index.clone();
    assert_eq!((index.directories.len(), index.files.len()), (2, 3));
    assert!(round_trip(&index).is_ok());
    // Each change keeps a valid checksum, as a hostile writer would.
    let decoded = |change: &dyn Fn(&mut scan::Index)| {
        let mut bad = index.clone();
        change(&mut bad);
        round_trip(&bad).err()
    };
    let rejected = |change: &dyn Fn(&mut scan::Index)| decoded(change).is_some();
    // A NUL byte in an entry name.
    let entry = |i: &mut scan::Index, name: &str| {
        i.directories[0]
            .entries
            .push(name.as_ref(), scan::Kind::Other)
    };
    assert!(!rejected(&|i| entry(i, "zz")));
    assert!(rejected(&|i| entry(i, "zz\0")));
    // Or a slash, which a name never holds either, early or late in a long
    // name.
    assert!(rejected(&|i| entry(i, "zz/")));
    assert!(rejected(&|i| entry(i, "z/zzzzzzzzzzzzzzzz")));
    assert!(rejected(&|i| entry(i, "zzzzzzzzz\0zzzzzzzz")));
    // A path holding a NUL byte, past the first 128 bytes of the paths.
    let path = |i: &mut scan::Index, path: &str| {
        let mut records = record::Records::default();
        i.files[0].path_at = records.push_bytes(path.as_bytes());
        i.files[0].records = Arc::new(records);
    };
    let long = "x".repeat(200);
    assert!(!rejected(&|i| path(i, &format!("/{long}.ttf"))));
    assert!(rejected(&|i| path(i, &format!("/{long}\0.ttf"))));
    // Directories with more files than there are, or fewer.
    assert!(rejected(&|i| i.directories[1].files += 1));
    assert!(rejected(&|i| i.directories[1].files -= 1));
    assert!(rejected(&|i| i.directories[1].files = u32::MAX));
    // Intervals outside their values' ranges, a range without its axis, and
    // a face with neither an italic nor an oblique interval.
    let point = record::Interval::point;
    assert!(rejected(&|i| i.faces[0].weight = point(0.5)));
    assert!(rejected(&|i| i.faces[0].weight = point(1001.0)));
    assert!(rejected(&|i| i.faces[0].width = point(-1.0)));
    assert!(rejected(&|i| i.faces[0].italic = Some(point(2.0))));
    assert!(rejected(&|i| i.faces[0].oblique = Some(point(91.0))));
    assert!(!rejected(&|i| i.faces[0].weight = point(1000.0)));
    let range = record::Interval {
        min: 300.0,
        max: 500.0,
    };
    assert!(rejected(&|i| i.faces[0].weight = range));
    assert!(!rejected(&|i| i.faces[1].weight = range));
    // The ranges' ends, and no NaN.
    assert!(!rejected(&|i| i.faces[0].width = point(32768.0)));
    assert!(rejected(&|i| i.faces[0].width = point(32768.5)));
    assert!(rejected(&|i| i.faces[0].width = point(f32::NAN)));
    assert!(!rejected(&|i| i.faces[0].oblique = Some(point(-90.0))));
    assert!(rejected(&|i| i.faces[0].oblique = Some(point(-91.0))));
    assert!(!rejected(&|i| i.faces[0].italic = Some(point(1.0))));
    // A width, italic, or oblique range without its axis.
    let range = |min, max| record::Interval { min, max };
    assert!(rejected(&|i| i.faces[0].width = range(75.0, 100.0)));
    assert!(rejected(&|i| i.faces[0].italic = Some(range(0.0, 1.0))));
    assert!(rejected(&|i| i.faces[0].oblique = Some(range(0.0, 10.0))));
    assert!(rejected(&|i| {
        i.faces[0].italic = None;
        i.faces[0].oblique = None;
    }));
    // A named instance's value past what `fvar` holds.
    let varied = &index.faces[1];
    assert_eq!(varied.named_instances().len(), 1);
    // Its value at byte `at` of its entry: weight, width, italic, oblique.
    let instance = |at: usize, value: f32| {
        let mut records = (*varied.records).clone();
        let mut parts = varied.parts;
        let mut entry = records.bytes(parts.instances_span()).to_vec();
        entry[at..at + 4].copy_from_slice(&value.to_le_bytes());
        parts.replace_runs(&mut records, None, Some(&entry), None, None);
        record::FaceRecord {
            records: Arc::new(records),
            parts,
            ..varied.clone()
        }
    };
    assert!(!rejected(&|i| i.faces[1] = instance(6, -32768.0)));
    assert!(rejected(&|i| i.faces[1] = instance(6, 32769.0)));
    assert!(rejected(&|i| i.faces[1] = instance(18, -32769.0)));
    assert!(rejected(&|i| i.faces[1] = instance(10, f32::NAN)));
    assert!(rejected(&|i| i.faces[1] = instance(14, f32::NEG_INFINITY)));
    // A family name listed twice.
    let alpha = &index.faces[0];
    let twice = {
        let mut records = (*alpha.records).clone();
        let mut parts = alpha.parts;
        let mut list = Vec::new();
        for _ in 0..2 {
            let name = records.push_str("Alpha");
            list.extend(name.start.to_le_bytes());
            list.extend(name.len.to_le_bytes());
        }
        parts.replace_runs(&mut records, Some(&list), None, None, None);
        record::FaceRecord {
            records: Arc::new(records),
            parts,
            ..alpha.clone()
        }
    };
    assert_eq!(twice.family_names().len(), 2);
    assert_eq!(
        decoded(&|i| i.faces[0] = twice.clone()),
        Some(Corrupt("family name repeated"))
    );
    // Script tags out of their order, or repeated.
    let scripts = |tags: &[&[u8; 4]]| {
        let mut records = (*alpha.records).clone();
        let mut parts = alpha.parts;
        let list: Vec<u8> = tags.iter().flat_map(|tag| **tag).collect();
        parts.replace_runs(&mut records, None, None, Some(&list), None);
        record::FaceRecord {
            records: Arc::new(records),
            parts,
            ..alpha.clone()
        }
    };
    assert!(!rejected(
        &|i| i.faces[0] = scripts(&[b"DFLT", b"arab", b"latn"])
    ));
    assert!(rejected(&|i| i.faces[0] = scripts(&[b"latn", b"arab"])));
    assert!(rejected(
        &|i| i.faces[0] = scripts(&[b"arab", b"latn", b"latn"])
    ));
    // An unreadable file round-trips without faces, but not with them, nor
    // with a byte other than 0 or 1 for whether it could be read: the last
    // file's ends the files, before the faces.
    let unreadable = |i: &mut scan::Index| {
        let gone = i.files[2].face_range();
        i.faces.drain(gone);
        i.files[2].faces = 0;
        i.files[2].unreadable = true;
    };
    let mut locked = index.clone();
    unreadable(&mut locked);
    assert_eq!(round_trip(&locked), Ok(locked.clone()));
    assert_eq!(
        decoded(&|i| i.files[2].unreadable = true),
        Some(Corrupt("unreadable file"))
    );
    let mut file = cache::encode(&locked).unwrap();
    let at = file.len() - cache::FACE * locked.faces.len() - 1;
    assert_eq!(file[at], 1);
    file[at] = 2;
    assert_eq!(cache::decode(&file).err(), Some(Corrupt("unreadable file")));
    // A part of the last face of another length than its bytes in the data:
    // its family names, instances, scripts, and coverage, by the place of
    // its count or length in the record.
    for place in [40, 77, 79, 81] {
        for change in [1u8, 0xff] {
            let mut file = cache::encode(&index).unwrap();
            let at = file.len() - cache::FACE + place;
            file[at] = file[at].wrapping_add(change);
            assert!(cache::decode(&file).is_err(), "{place} {change}");
        }
    }
    // Such a file is discarded and rebuilt.
    let mut repeated = index.clone();
    repeated.faces[0] = twice;
    cache_index(&root, &repeated);
    let rebuilt = FontCollection::scan(options(root.path()));
    assert_eq!(
        rebuilt.report().cache,
        CacheState::Discarded(Corrupt("family name repeated"))
    );
    assert!(rebuilt.report().cache_written);
    assert_eq!(rebuilt.faces(), collection.faces());
}

#[test]
fn selectfont_filters_paths_and_faces() {
    let root = TempDir::new("select");
    let dir = root.path().join("fonts");
    let body = format!(
        "<selectfont>
           <rejectfont><glob>{0}/ugly/*</glob><glob>{0}/uglier</glob><glob>{0}/*.otf</glob>
             <pattern><patelt name=\"family\"><string>Symbol A</string></patelt></pattern>
             <pattern><patelt name=\"weight\"><const>bold</const></patelt></pattern>
             <pattern><patelt name=\"width\"><const>semicondensed</const></patelt></pattern></rejectfont>
           <acceptfont><glob>{0}/ugly/keep.ttf</glob>
             <pattern><patelt name=\"family\"><string>Bold Keep</string></patelt></pattern></acceptfont>
         </selectfont>",
        dir.display()
    );
    let bold = |family| Spec {
        family,
        weight: 700,
        ..Spec::default()
    };
    let collection = collection_of(
        &root,
        &body,
        &[
            ("ugly/drop.ttf", font(&spec("Ugly", "a"))),
            ("ugly/keep.ttf", font(&spec("Kept", "a"))),
            ("uglier/x.ttf", font(&spec("Uglier", "a"))),
            ("face.otf", font(&spec("Otf", "a"))),
            ("symbol.ttf", font(&spec("Symbol A", "a"))),
            ("bold.ttf", font(&bold("Bold Drop"))),
            ("keep.ttf", font(&bold("Bold Keep"))),
            ("plain.ttf", font(&spec("Plain", "a"))),
            // Width class 4, Fontconfig's 87, CSS's 87,5.
            (
                "narrow.ttf",
                font(&Spec {
                    width: 4,
                    ..spec("Narrow", "a")
                }),
            ),
        ],
    );
    let mut names: Vec<&str> = collection
        .faces()
        .iter()
        .map(|f| f.family().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["Bold Keep", "Kept", "Plain"]);
    let report = collection.report();
    // ugly/drop.ttf, uglier/, and face.otf by glob; three faces by pattern.
    assert_eq!((report.walk.rejected, report.rejected_faces), (3, 3));
}

/// A path each glob rejects and one it keeps, as Fontconfig 2.18.4 does.
#[test]
fn takes_globs_as_written_unless_they_start_with_dots() {
    let cwd = std::env::current_dir().unwrap();
    let beside = |path: &str| cwd.parent().unwrap().join(path);
    let far = |path: &str| Path::new("/far").join(path);
    for (glob, rejected, kept) in [
        ("*.pcf.gz", far("a/b.pcf.gz"), far("a/b.pcf")),
        ("*/Adwaita*", far("Adwaita/a.ttf"), far("a/b.ttf")),
        ("./*.ttf", far("a.ttf"), far("a.otf")),
        ("x/../*.ttf", far("a.ttf"), far("a.otf")),
        ("*/x/../b/*", far("b/a.ttf"), far("x/a.ttf")),
        ("/far//./a.ttf", far("a.ttf"), far("b.ttf")),
        ("../*.ttf", beside("a.ttf"), far("a.ttf")),
        ("a.ttf", "a.ttf".into(), cwd.join("a.ttf")),
    ] {
        let config = Config::parse(
            &conf(&format!(
                "<selectfont><rejectfont><glob>{glob}</glob></rejectfont></selectfont>"
            )),
            Path::new("/etc/fonts/x.conf"),
            &environment(Path::new("/")),
        );
        assert!(!config.select.accepts_path(&rejected), "{glob}");
        assert!(config.select.accepts_path(&kept), "{glob}");
    }
}

/// Which patterns reject a variable face: those that leave Fontconfig
/// nothing it lists the face as, its default values, its ranges, and its
/// named instances.
#[test]
fn a_variable_face_stays_while_fontconfig_lists_any_of_it() {
    let variable = Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        instances: vec![(256, vec![400.0]), (257, vec![700.0])],
        ..spec("Vary", "a")
    };
    let fonts = [("vary.ttf", font(&variable))];
    let element = |name: &str, value: &str| {
        format!("<pattern><patelt name=\"{name}\">{value}</patelt></pattern>")
    };
    let ranges = element("variable", "<bool>true</bool>");
    let points = element("variable", "<bool>false</bool>");
    let bold = element("weight", "<const>bold</const>");
    let style = element("style", "<string>Instance 1</string>");
    let family = element("family", "<string>Vary</string>");
    for (rejected, accepted, stays) in [
        (&ranges, "", true),
        (&points, "", true),
        (&format!("{ranges}{points}"), "", false),
        (&bold, "", true),
        (&format!("{bold}{ranges}"), "", true),
        (&style, "", true),
        (&family, "", false),
        (&family, &*style, true),
        (&family, &*ranges, true),
        (&element("width", "<int>100</int>"), "", false),
        (&element("slant", "<const>roman</const>"), "", false),
        (&element("slant", "<const>italic</const>"), "", true),
    ] {
        let root = TempDir::new("variable");
        let body = format!(
            "<selectfont><rejectfont>{rejected}</rejectfont>
             <acceptfont>{accepted}</acceptfont></selectfont>"
        );
        let faces = collection_of(&root, &body, &fonts).faces().len();
        assert_eq!(faces, usize::from(stays), "{body}");
    }
}

/// Checked against Fontconfig 2.18.4's `fc-list` with each `<patelt>`.
#[test]
fn a_range_takes_the_weights_and_widths_inside_it() {
    let variable = Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        ..spec("Vary", "a")
    };
    let bold = Spec {
        weight: 700,
        ..spec("Bold", "a")
    };
    let fonts = [
        ("bold.ttf", font(&bold)),
        ("plain.ttf", font(&spec("Plain", "a"))),
        ("vary.ttf", font(&variable)),
    ];
    let range =
        |low: &str, high: &str| format!("<range><int>{low}</int><double>{high}</double></range>");
    for (property, values, kept) in [
        ("weight", &*range("150", "250"), &["Plain", "Vary"][..]),
        ("weight", &range("200", "200"), &["Plain", "Vary"]),
        ("weight", &range("80", "200"), &["Vary"]),
        ("weight", &range("0", "209"), &["Vary"]),
        ("weight", &range("0", "210"), &[]),
        ("weight", &range("201", "210"), &["Bold", "Plain", "Vary"]),
        (
            "weight",
            &(range("0", "210") + "<int>80</int>"),
            &["Bold", "Vary"],
        ),
        ("width", &range("75", "100"), &[]),
        ("width", &range("101", "200"), &["Bold", "Plain", "Vary"]),
        // Ranges and values that Fontconfig takes from no face.
        ("weight", &range("250", "150"), &["Bold", "Plain", "Vary"]),
        (
            "weight",
            "<range><int>200</int></range>",
            &["Bold", "Plain", "Vary"],
        ),
        ("weight", "<int>x</int>", &["Bold", "Plain", "Vary"]),
        ("slant", &range("0", "110"), &["Bold", "Plain", "Vary"]),
        ("size", &range("0", "110"), &["Bold", "Plain", "Vary"]),
        // Without a value, an element takes every face.
        ("weight", "", &[]),
        ("weight", "<const>nonsense</const>", &[]),
    ] {
        let root = TempDir::new("range");
        let body = format!(
            "<selectfont><rejectfont><pattern><patelt name=\"{property}\">{values}</patelt>\
             </pattern></rejectfont></selectfont>"
        );
        let collection = collection_of(&root, &body, &fonts);
        let mut families: Vec<_> = (collection.faces().iter())
            .filter_map(|face| face.family())
            .collect();
        families.sort_unstable();
        assert_eq!(families, kept, "{body}");
    }
}

#[test]
fn outline_and_scalable_patterns_differ_for_colour_faces() {
    let colour = Spec {
        colr: true,
        ..spec("Colour", "a")
    };
    let fonts = [
        ("colour.ttf", font(&colour)),
        ("plain.ttf", font(&spec("Plain", "a"))),
    ];
    let families = |property: &str| {
        let root = TempDir::new("outline");
        let body = format!(
            "<selectfont><rejectfont><pattern><patelt name=\"{property}\"><bool>false</bool>\
             </patelt></pattern></rejectfont></selectfont>"
        );
        let collection = collection_of(&root, &body, &fonts);
        let names: Vec<String> = collection
            .faces()
            .iter()
            .filter_map(|f| f.family().map(str::to_owned))
            .collect();
        names
    };
    // Neither has outlines; only the colour face is scalable.
    assert!(families("outline").is_empty());
    assert_eq!(families("scalable"), ["Colour"]);
}

#[test]
fn font_matches_set_rendering_by_family_weight_and_size() {
    let root = TempDir::new("render");
    let body = "<match target=\"pattern\"><test name=\"family\"><string>Hinted</string></test>
                  <edit name=\"hintstyle\" mode=\"assign\"><const>hintfull</const></edit></match>
                <match target=\"pattern\"><edit name=\"hintstyle\" mode=\"append\"><const>hintslight</const></edit></match>
                <match target=\"font\"><test name=\"family\"><string>Bitmap</string></test>
                  <test name=\"size\" compare=\"less\"><double>12</double></test>
                  <edit name=\"embeddedbitmap\"><bool>true</bool></edit></match>
                <match target=\"font\"><test name=\"weight\" compare=\"more_eq\"><const>bold</const></test>
                  <edit name=\"hintstyle\" mode=\"prepend\"><const>hintnone</const></edit></match>
                <match target=\"font\"><test target=\"pattern\" name=\"family\"><string>Asked</string></test>
                  <edit name=\"hintstyle\" mode=\"assign_replace\"><const>hintmedium</const></edit></match>
                <alias><family>Asked</family><prefer><family>Bitmap</family></prefer></alias>";
    let bold = Spec {
        family: "Heavy",
        weight: 800,
        ..Spec::default()
    };
    let collection = collection_of(
        &root,
        body,
        &[
            ("bitmap.ttf", font(&spec("Bitmap", "a"))),
            ("hinted.ttf", font(&spec("Hinted", "a"))),
            ("heavy.ttf", font(&bold)),
        ],
    );
    let rendering = |family: &str, size: Option<f32>| {
        let query = Query {
            size,
            ..Query::family(family)
        };
        collection.match_face(&query).unwrap().rendering
    };
    let slight = Some(HintStyle::Slight);
    assert_eq!(rendering("Bitmap", Some(10.0)).embedded_bitmap, Some(true));
    assert_eq!(rendering("Bitmap", Some(14.0)).embedded_bitmap, None);
    assert_eq!(rendering("Bitmap", None).hint_style, slight);
    // An append keeps the earlier assign first.
    assert_eq!(rendering("Hinted", None).hint_style, Some(HintStyle::Full));
    assert_eq!(rendering("Heavy", None).hint_style, Some(HintStyle::None));
    // Tests of the request pattern within a font match.
    assert_eq!(rendering("Asked", None).hint_style, Some(HintStyle::Medium));
    assert_eq!(collection.config().font_rules.len(), 3);
}

/// The weight, width, and slope a family of `faces` selects for `query`.
fn chosen(faces: &[Spec], query: Query) -> (String, f32, f32, Chosen, Vec<Setting>) {
    let root = TempDir::new("match");
    let fonts: Vec<(String, Vec<u8>)> = faces
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            (
                format!("{i}.ttf"),
                font(&Spec {
                    family: "F",
                    ..spec.clone()
                }),
            )
        })
        .collect();
    let named: Vec<(&str, Vec<u8>)> = fonts.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
    let collection = collection_of(&root, "", &named);
    let found = collection
        .match_face(&Query {
            families: vec!["F".into()],
            ..query
        })
        .unwrap();
    (
        (found.path)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        found.weight,
        found.width,
        found.slope,
        found.variations,
    )
}

fn weighted(weight: u16) -> Spec {
    Spec {
        weight,
        ..Spec::default()
    }
}

/// The file a family of faces of `weights` selects for `desired`.
fn by_weight(weights: &[u16], desired: f32) -> f32 {
    let faces: Vec<Spec> = weights.iter().map(|&w| weighted(w)).collect();
    chosen(
        &faces,
        Query {
            weight: desired,
            ..Query::default()
        },
    )
    .1
}

#[test]
fn matches_weight_as_css_fonts_4() {
    // Desired 400–500: up to 500, then down, then above 500.
    assert_eq!(by_weight(&[300, 400, 500, 600], 400.0), 400.0);
    assert_eq!(by_weight(&[300, 450, 600], 400.0), 450.0);
    assert_eq!(by_weight(&[300, 500, 600], 450.0), 500.0);
    assert_eq!(by_weight(&[300, 600], 450.0), 300.0);
    assert_eq!(by_weight(&[600, 700], 500.0), 600.0);
    // Below 400: down first, then up.
    assert_eq!(by_weight(&[200, 400], 300.0), 200.0);
    assert_eq!(by_weight(&[400, 500], 300.0), 400.0);
    // Above 500: up first, then down.
    assert_eq!(by_weight(&[400, 500, 800], 600.0), 800.0);
    assert_eq!(by_weight(&[400, 500], 600.0), 500.0);
    // Faces of one weight class go by their bold bit.
    let bold = Spec {
        selection: 1 << 5,
        ..weighted(400)
    };
    let file = |weight| {
        let query = Query {
            weight,
            ..Query::default()
        };
        chosen(&[bold.clone(), weighted(400)], query).0
    };
    assert_eq!((file(400.0), file(700.0)), ("1.ttf".into(), "0.ttf".into()));
    // A variable face takes the desired weight itself.
    let variable = Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        ..Spec::default()
    };
    let (_, weight, _, _, settings) = chosen(
        &[weighted(400), variable],
        Query {
            weight: 450.0,
            ..Query::default()
        },
    );
    assert_eq!(weight, 450.0);
    assert_eq!(settings, [(Tag::new(b"wght"), 450.0)]);
}

#[test]
fn matches_width_before_style_before_weight() {
    let wide = |width: u16, weight: u16| Spec {
        width,
        weight,
        ..Spec::default()
    };
    // Width ≤ 100: narrower first, then wider.
    let widths = [wide(2, 400), wide(4, 400), wide(7, 400)];
    let at = |desired: f32| {
        chosen(
            &widths,
            Query {
                width: desired,
                ..Query::default()
            },
        )
        .2
    };
    assert_eq!(at(75.0), 62.5);
    assert_eq!(at(50.0), 62.5);
    assert_eq!(at(112.5), 125.0);
    assert_eq!(at(200.0), 125.0);
    // The width eliminates the regular face before weight is looked at.
    let (file, ..) = chosen(
        &[wide(3, 700), wide(5, 400)],
        Query {
            width: 75.0,
            ..Query::default()
        },
    );
    assert_eq!(file, "0.ttf");
    // So does the style.
    let italic = Spec {
        selection: 1,
        weight: 900,
        ..Spec::default()
    };
    let (file, ..) = chosen(
        &[weighted(400), italic],
        Query {
            slope: Slope::Italic,
            ..Query::default()
        },
    );
    assert_eq!(file, "1.ttf");
}

#[test]
fn matches_style_as_css_fonts_4() {
    let normal = Spec::default();
    let italic = Spec {
        selection: 1,
        ..Spec::default()
    };
    let oblique = |angle: i32| Spec {
        selection: 1 << 9,
        italic_angle: -angle,
        ..Spec::default()
    };
    let slope = |faces: &[Spec], slope: Slope| {
        chosen(
            faces,
            Query {
                slope,
                ..Query::default()
            },
        )
        .3
    };
    let (n, i, o) = (normal.clone(), italic.clone(), oblique(14));
    assert_eq!(
        slope(&[n.clone(), i.clone()], Slope::Italic),
        Chosen::Italic(1.0)
    );
    // Italic falls back to oblique, then to normal.
    assert_eq!(
        slope(&[n.clone(), o.clone()], Slope::Italic),
        Chosen::Oblique(14.0)
    );
    assert_eq!(
        slope(std::slice::from_ref(&n), Slope::Italic),
        Chosen::Italic(0.0)
    );
    // Oblique ≥ 11° prefers larger angles, then italic.
    let (o10, o20) = (oblique(10), oblique(20));
    assert_eq!(
        slope(&[o10.clone(), o20.clone()], Slope::Oblique(15.0)),
        Chosen::Oblique(20.0)
    );
    assert_eq!(
        slope(&[o10.clone(), i.clone()], Slope::Oblique(15.0)),
        Chosen::Oblique(10.0)
    );
    assert_eq!(
        slope(&[n.clone(), i.clone()], Slope::Oblique(15.0)),
        Chosen::Italic(1.0)
    );
    // Oblique below 11° prefers smaller angles.
    assert_eq!(
        slope(&[o10.clone(), o20.clone()], Slope::Oblique(8.0)),
        Chosen::Oblique(10.0)
    );
    assert_eq!(
        slope(&[oblique(5), o10.clone()], Slope::Oblique(8.0)),
        Chosen::Oblique(5.0)
    );
    assert_eq!(
        slope(&[n.clone(), o10.clone()], Slope::Oblique(0.0)),
        Chosen::Oblique(0.0)
    );
    // A negative angle mirrors the oblique search.
    assert_eq!(
        slope(&[oblique(-10), o10.clone()], Slope::Oblique(-8.0)),
        Chosen::Oblique(-10.0)
    );
    // Normal prefers upright, then oblique, then italic.
    assert_eq!(
        slope(&[i.clone(), n.clone()], Slope::Normal),
        Chosen::Oblique(0.0)
    );
    assert_eq!(
        slope(&[i.clone(), o.clone()], Slope::Normal),
        Chosen::Oblique(14.0)
    );
    assert_eq!(
        slope(std::slice::from_ref(&i), Slope::Normal),
        Chosen::Italic(1.0)
    );
    // A `slnt` axis supplies obliques, an `ital` axis italics.
    let slanted = Spec {
        axes: vec![(b"slnt", -15.0, 0.0, 0.0)],
        ..Spec::default()
    };
    let (_, _, _, found, settings) = chosen(
        std::slice::from_ref(&slanted),
        Query {
            slope: Slope::Italic,
            ..Query::default()
        },
    );
    assert_eq!(found, Chosen::Oblique(11.0));
    assert_eq!(settings, [(Tag::new(b"slnt"), -11.0)]);
    let italic_axis = Spec {
        axes: vec![(b"ital", 0.0, 0.0, 1.0)],
        ..Spec::default()
    };
    let (_, _, _, found, settings) = chosen(
        &[italic_axis],
        Query {
            slope: Slope::Italic,
            ..Query::default()
        },
    );
    assert_eq!(found, Chosen::Italic(1.0));
    assert_eq!(settings, [(Tag::new(b"ital"), 1.0)]);
}

/// The record of what `found` found in `collection`.
fn record_of<'a>(collection: &'a FontCollection, found: &Match) -> &'a FaceRecord {
    let is = |face: &&FaceRecord| face.path() == found.path && face.index == found.index;
    collection.faces().iter().find(is).unwrap()
}

/// The family of the face `collection` falls back to for `cluster`: its
/// typographic family, else its family.
fn fallback_family(
    collection: &FontCollection,
    chain: &[&str],
    cluster: &str,
    script: Script,
    language: &str,
    emoji: bool,
) -> Option<String> {
    let query = Query {
        families: chain.iter().map(|f| f.to_string()).collect(),
        ..Query::default()
    };
    let found = collection.fallback(&query, cluster, script, language, emoji)?;
    record_of(collection, &found)
        .family_names()
        .next()
        .map(str::to_owned)
}

#[test]
fn falls_back_by_chain_aliases_defaults_and_coverage() {
    let root = TempDir::new("fallback");
    let body = "<alias><family>Latin</family><accept><family>Arabic One</family><family>Arabic Two</family></accept></alias>
                <alias><family>sans-serif</family><prefer><family>Greek</family></prefer></alias>
                <alias><family>emoji</family><prefer><family>Emoji Face</family></prefer></alias>";
    let with = |family, chars: &str, scripts: Vec<&'static [u8; 4]>| Spec {
        scripts,
        ..spec(family, chars)
    };
    let morx = Spec {
        morx: true,
        ..spec("Morx Devanagari", "कख")
    };
    let collection = collection_of(
        &root,
        body,
        &[
            ("0.ttf", font(&with("Latin", "abc ", vec![b"latn"]))),
            ("1.ttf", font(&with("Arabic One", "ب", vec![]))),
            ("2.ttf", font(&with("Arabic Two", "ب", vec![b"arab"]))),
            ("3.ttf", font(&with("Greek", "αβ", vec![b"grek"]))),
            (
                "4.ttf",
                font(&with("Noto Sans CJK JP", "日か", vec![b"hani", b"kana"])),
            ),
            (
                "5.ttf",
                font(&with("Noto Sans CJK SC", "日", vec![b"hani"])),
            ),
            ("6.ttf", font(&with("Emoji Face", "😀", vec![]))),
            ("7.ttf", font(&morx)),
            ("8.ttf", font(&with("Plain Devanagari", "क", vec![]))),
            ("9.ttf", font(&with("Last Resort", "ख", vec![b"dev2"]))),
        ],
    );
    let pick = |cluster: &str, script, language: &str, emoji| {
        fallback_family(&collection, &["Latin"], cluster, script, language, emoji)
    };
    assert_eq!(
        pick("b", Script::Latin, "", false).as_deref(),
        Some("Latin")
    );
    // A space counts as covered by U+0020, a joiner by every face.
    assert_eq!(
        pick("b\u{200d}", Script::Latin, "", false).as_deref(),
        Some("Latin")
    );
    // Of the aliases, the face listing the script ranks first.
    assert_eq!(
        pick("ب", Script::Arabic, "ar", false).as_deref(),
        Some("Arabic Two")
    );
    // The `sans-serif` alias for other scripts.
    assert_eq!(
        pick("α", Script::Greek, "el", false).as_deref(),
        Some("Greek")
    );
    // Han by language, then locale, then Simplified Chinese.
    assert_eq!(
        pick("日", Script::Han, "ja", false).as_deref(),
        Some("Noto Sans CJK JP")
    );
    assert_eq!(
        pick("日", Script::Han, "zh-CN", false).as_deref(),
        Some("Noto Sans CJK SC")
    );
    assert_eq!(
        pick("日", Script::Han, "en", false).as_deref(),
        Some("Noto Sans CJK SC")
    );
    assert_eq!(
        pick("か", Script::Hiragana, "", false).as_deref(),
        Some("Noto Sans CJK JP")
    );
    // Without the TC face, any face covering it.
    assert_eq!(
        pick("日", Script::Han, "zh-TW", false).as_deref(),
        Some("Noto Sans CJK JP")
    );
    // The `emoji` alias.
    assert_eq!(
        pick("😀", Script::Common, "", true).as_deref(),
        Some("Emoji Face")
    );
    // Any face, for a script with a complex shaper: listing the script
    // first, `morx` only last.
    assert_eq!(
        pick("ख", Script::Devanagari, "", false).as_deref(),
        Some("Last Resort")
    );
    assert_eq!(
        pick("क", Script::Devanagari, "", false).as_deref(),
        Some("Plain Devanagari")
    );
    // For a script the default shaper serves, collection order alone.
    assert_eq!(
        pick("क", Script::Latin, "", false).as_deref(),
        Some("Morx Devanagari")
    );
    assert_eq!(pick("ꙮ", Script::Cyrillic, "", false), None);
    // The chain lists each step's faces in rank order, the ones fallback
    // tries before any face.
    let chain = |script, emoji| -> Vec<Vec<String>> {
        let query = Query::family("Latin");
        collection
            .fallback_chain(&query, script, "", emoji)
            .iter()
            .map(|step| {
                step.iter()
                    .map(|m| {
                        let face = record_of(&collection, m);
                        face.family_names().next().unwrap().to_owned()
                    })
                    .collect()
            })
            .collect()
    };
    assert_eq!(
        chain(Script::Arabic, false),
        [
            vec!["Latin"],
            vec!["Arabic Two", "Arabic One"],
            vec!["Greek"]
        ]
    );
    assert_eq!(
        chain(Script::Latin, true),
        [
            vec!["Latin"],
            vec!["Arabic One", "Arabic Two"],
            vec!["Emoji Face"]
        ]
    );
    // The locale picks the row when the run has no language.
    let mut options = options(root.path());
    options.environment.locale = "ja-JP".into();
    let japanese = FontCollection::scan(options.clone());
    assert_eq!(
        fallback_family(&japanese, &[], "日", Script::Han, "", false).as_deref(),
        Some("Noto Sans CJK JP")
    );
    // The caller's interface language comes before the locale.
    options.language = "zh-Hans".into();
    let chinese = FontCollection::scan(options);
    assert_eq!(
        fallback_family(&chinese, &[], "日", Script::Han, "", false).as_deref(),
        Some("Noto Sans CJK SC")
    );
    assert_eq!(
        fallback_family(&chinese, &[], "日", Script::Han, "ja", false).as_deref(),
        Some("Noto Sans CJK JP")
    );
}

#[test]
fn ranks_by_layout_tables_only_for_scripts_with_complex_shapers() {
    let root = TempDir::new("ranking");
    let body = "<alias><family>sans-serif</family><prefer>
                  <family>Comic Mono</family><family>Lister</family>
                  <family>Arabic Morx</family><family>Arabic Plain</family>
                  <family>Arabic Lister</family></prefer></alias>";
    let comic =
        fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fonts/ComicMono.ttf")).unwrap();
    let with = |family, chars: &str, scripts: Vec<&'static [u8; 4]>, morx| Spec {
        scripts,
        morx,
        ..spec(family, chars)
    };
    let collection = collection_of(
        &root,
        body,
        &[
            ("0.ttf", comic),
            ("1.ttf", font(&with("Lister", "abc", vec![b"latn"], false))),
            ("2.ttf", font(&with("Arabic Morx", "ب", vec![], true))),
            ("3.ttf", font(&with("Arabic Plain", "ب", vec![], false))),
            (
                "4.ttf",
                font(&with("Arabic Lister", "ب", vec![b"arab"], false)),
            ),
        ],
    );
    assert_eq!(collection.faces()[0].scripts().len(), 0);
    let pick = |chain: &[&str], cluster: &str, script| {
        fallback_family(&collection, chain, cluster, script, "", false)
    };
    // Latin needs no shaping data, so the first family covering the
    // cluster wins, in the alias step as in the caller's chain.
    assert_eq!(
        pick(&["sans-serif"], "a", Script::Latin).as_deref(),
        Some("Comic Mono")
    );
    assert_eq!(
        pick(&["Comic Mono", "Lister"], "a", Script::Latin).as_deref(),
        Some("Comic Mono")
    );
    // Arabic does: the face listing `arab` first, the `morx` face last.
    assert_eq!(
        pick(&["sans-serif"], "ب", Script::Arabic).as_deref(),
        Some("Arabic Lister")
    );
    assert_eq!(
        pick(&["Arabic Morx", "Arabic Plain"], "ب", Script::Arabic).as_deref(),
        Some("Arabic Plain")
    );
}

#[test]
fn cjk_runs_take_their_own_region_first_in_each_alias_style() {
    let root = TempDir::new("cjk");
    // Alias lists naming the Noto CJK regions in one order for every
    // language, as Fontconfig's do, each face covering every CJK script,
    // with a Latin face before them for the run's digits and a CJK face
    // a user prefers for `fantasy`.
    let body = "<alias><family>sans-serif</family><prefer>
                  <family>Latin Face</family><family>Noto Sans CJK SC</family>
                  <family>Noto Sans CJK KR</family><family>Noto Sans CJK JP</family>
                </prefer></alias>
                <alias><family>serif</family><prefer>
                  <family>Noto Serif CJK KR</family></prefer></alias>
                <alias><family>monospace</family><prefer>
                  <family>Noto Sans Mono CJK KR</family></prefer></alias>
                <alias><family>fantasy</family><prefer>
                  <family>User CJK</family><family>Noto Sans CJK KR</family>
                </prefer></alias>";
    let cjk = |family| font(&spec(family, "日かカ한ㄅ2"));
    collection_of(
        &root,
        body,
        &[
            ("latin.ttf", font(&spec("Latin Face", "a2"))),
            ("hk.ttf", cjk("Noto Sans CJK HK")),
            ("jp.ttf", cjk("Noto Sans CJK JP")),
            ("kr.ttf", cjk("Noto Sans CJK KR")),
            ("sc.ttf", cjk("Noto Sans CJK SC")),
            ("tc.ttf", cjk("Noto Sans CJK TC")),
            ("serif-jp.ttf", cjk("Noto Serif CJK JP")),
            ("serif-kr.ttf", cjk("Noto Serif CJK KR")),
            ("mono-jp.ttf", cjk("Noto Sans Mono CJK JP")),
            ("mono-kr.ttf", cjk("Noto Sans Mono CJK KR")),
            ("user.ttf", cjk("User CJK")),
        ],
    );
    let scan = |language: &str, locale: &str| {
        let mut options = options(root.path());
        options.language = language.into();
        options.environment.locale = locale.into();
        FontCollection::scan(options)
    };
    let plain = scan("", "");
    let pick = |collection: &FontCollection, chain: &[&str], cluster, script, language| {
        fallback_family(collection, chain, cluster, script, language, false)
    };
    let sans = &["sans-serif"][..];
    // Han by the run's language, else Simplified Chinese.
    for (language, family) in [
        ("ja", "Noto Sans CJK JP"),
        ("ko", "Noto Sans CJK KR"),
        ("zh-CN", "Noto Sans CJK SC"),
        ("zh-TW", "Noto Sans CJK TC"),
        ("", "Noto Sans CJK SC"),
    ] {
        assert_eq!(
            pick(&plain, sans, "日", Script::Han, language).as_deref(),
            Some(family),
            "{language}"
        );
    }
    // Kana is Japanese, Hangul Korean, Bopomofo Traditional Chinese,
    // whatever the language.
    assert_eq!(
        pick(&plain, sans, "か", Script::Hiragana, "zh-CN").as_deref(),
        Some("Noto Sans CJK JP")
    );
    assert_eq!(
        pick(&plain, sans, "한", Script::Hangul, "ja").as_deref(),
        Some("Noto Sans CJK KR")
    );
    assert_eq!(
        pick(&plain, sans, "ㄅ", Script::Bopomofo, "").as_deref(),
        Some("Noto Sans CJK TC")
    );
    // The run's language comes before the interface language, which
    // comes before the locale; a run tagged `en` falls through.
    let japanese_ui = scan("ja", "ko-KR");
    assert_eq!(
        pick(&japanese_ui, sans, "日", Script::Han, "").as_deref(),
        Some("Noto Sans CJK JP")
    );
    assert_eq!(
        pick(&japanese_ui, sans, "日", Script::Han, "en").as_deref(),
        Some("Noto Sans CJK JP")
    );
    assert_eq!(
        pick(&japanese_ui, sans, "日", Script::Han, "zh-TW").as_deref(),
        Some("Noto Sans CJK TC")
    );
    assert_eq!(
        pick(&scan("", "ko-KR"), sans, "日", Script::Han, "").as_deref(),
        Some("Noto Sans CJK KR")
    );
    // Katakana is Japanese too, and Hong Kong takes HK, also by tag rules
    // where the script subtag decides and Cantonese means Hong Kong.
    assert_eq!(
        pick(&plain, sans, "カ", Script::Katakana, "ko").as_deref(),
        Some("Noto Sans CJK JP")
    );
    for (language, family) in [
        ("zh-HK", "Noto Sans CJK HK"),
        ("yue", "Noto Sans CJK HK"),
        ("zh-Hans-HK", "Noto Sans CJK SC"),
        ("zh-Hant-CN", "Noto Sans CJK TC"),
        ("cmn-TW", "Noto Sans CJK TC"),
    ] {
        assert_eq!(
            pick(&plain, sans, "日", Script::Han, language).as_deref(),
            Some(family),
            "{language}"
        );
    }
    // The style of the generic's own CJK family stays.
    assert_eq!(
        pick(&plain, &["serif"], "日", Script::Han, "ja").as_deref(),
        Some("Noto Serif CJK JP")
    );
    assert_eq!(
        pick(&plain, &["monospace"], "한", Script::Hangul, "").as_deref(),
        Some("Noto Sans Mono CJK KR")
    );
    assert_eq!(
        pick(&plain, &["monospace"], "日", Script::Han, "ja").as_deref(),
        Some("Noto Sans Mono CJK JP")
    );
    // Families before the first Noto CJK one keep their place: the Latin
    // face draws the run's digits, and a CJK face the user prefers wins.
    assert_eq!(
        pick(&plain, sans, "2", Script::Han, "ja").as_deref(),
        Some("Latin Face")
    );
    assert_eq!(
        pick(&plain, &["fantasy"], "日", Script::Han, "ja").as_deref(),
        Some("User CJK")
    );
    // The caller's own chain keeps its order.
    assert_eq!(
        pick(&plain, &["Noto Sans CJK KR"], "日", Script::Han, "ja").as_deref(),
        Some("Noto Sans CJK KR")
    );
    // An alias list naming only the Korean face, as Fontconfig's own
    // `65-nonlatin.conf` does, still gives Japanese its face, and keeps
    // Korean where the run's region has no face.
    let korean = TempDir::new("cjk-korean");
    let only_kr = collection_of(
        &korean,
        "<alias><family>sans-serif</family><prefer>\
         <family>Noto Sans CJK KR</family></prefer></alias>",
        &[
            ("jp.ttf", cjk("Noto Sans CJK JP")),
            ("kr.ttf", cjk("Noto Sans CJK KR")),
        ],
    );
    assert_eq!(
        pick(&only_kr, sans, "日", Script::Han, "ja").as_deref(),
        Some("Noto Sans CJK JP")
    );
    assert_eq!(
        pick(&only_kr, sans, "日", Script::Han, "zh-TW").as_deref(),
        Some("Noto Sans CJK KR")
    );
    // A Han run no language names follows the aliases' own order, as
    // Fontconfig does, and Simplified Chinese waits for the defaults step.
    let preferred = TempDir::new("cjk-preferred");
    let japanese_first = collection_of(
        &preferred,
        "<alias><family>sans-serif</family><prefer>\
         <family>Noto Sans CJK JP</family></prefer></alias>\
         <alias><family>serif</family><prefer><family>Latin Face</family></prefer></alias>",
        &[
            ("latin.ttf", font(&spec("Latin Face", "a2"))),
            ("jp.ttf", cjk("Noto Sans CJK JP")),
            ("sc.ttf", cjk("Noto Sans CJK SC")),
        ],
    );
    assert_eq!(
        pick(&japanese_first, sans, "日", Script::Han, "").as_deref(),
        Some("Noto Sans CJK JP")
    );
    assert_eq!(
        pick(&japanese_first, &["serif"], "日", Script::Han, "en").as_deref(),
        Some("Noto Sans CJK SC")
    );
    // So with an English locale too, where an SC face is installed that
    // a chosen SC row would have put first.
    let mut english = options(preferred.path());
    english.environment.locale = "en-US".into();
    assert_eq!(
        pick(&FontCollection::scan(english), sans, "日", Script::Han, "").as_deref(),
        Some("Noto Sans CJK JP")
    );
    // Each style's first Noto CJK family of another region gets the run's
    // region, so a style missing from the system leaves the next one to
    // reach it.
    let forms = TempDir::new("cjk-forms");
    let sans_only = collection_of(
        &forms,
        "<alias><family>sans-serif</family><prefer>\
         <family>Noto Serif CJK KR</family><family>Noto Sans CJK KR</family>\
         </prefer></alias>",
        &[
            ("jp.ttf", cjk("Noto Sans CJK JP")),
            ("kr.ttf", cjk("Noto Sans CJK KR")),
        ],
    );
    assert_eq!(
        pick(&sans_only, sans, "日", Script::Han, "ja").as_deref(),
        Some("Noto Sans CJK JP")
    );
    // The Google Fonts subsets are recognised as their regions.
    let subsets = TempDir::new("cjk-subsets");
    let google = collection_of(
        &subsets,
        "<alias><family>sans-serif</family><prefer>\
         <family>Noto Sans KR</family></prefer></alias>\
         <alias><family>serif</family><prefer>\
         <family>noto serif kr</family></prefer></alias>",
        &[
            ("sans-jp.ttf", cjk("Noto Sans JP")),
            ("sans-kr.ttf", cjk("Noto Sans KR")),
            ("serif-jp.ttf", cjk("Noto Serif JP")),
            ("serif-kr.ttf", cjk("Noto Serif KR")),
        ],
    );
    assert_eq!(
        pick(&google, sans, "日", Script::Han, "ja").as_deref(),
        Some("Noto Sans JP")
    );
    assert_eq!(
        pick(&google, &["serif"], "日", Script::Han, "ja").as_deref(),
        Some("Noto Serif JP")
    );
    // A subset and a pan-CJK family are one style: with aliases naming
    // the Korean subset first and only the pan-CJK Japanese face
    // installed, Japanese still takes it.
    let mixed = TempDir::new("cjk-mixed");
    let mixed = collection_of(
        &mixed,
        "<alias><family>sans-serif</family><prefer>\
         <family>Noto Sans KR</family><family>Noto Sans CJK KR</family>\
         </prefer></alias>",
        &[
            ("sans-kr.ttf", cjk("Noto Sans KR")),
            ("cjk-jp.ttf", cjk("Noto Sans CJK JP")),
        ],
    );
    assert_eq!(
        pick(&mixed, sans, "日", Script::Han, "ja").as_deref(),
        Some("Noto Sans CJK JP")
    );
}

#[test]
fn last_step_skips_blank_glyph_faces_when_a_drawing_face_exists() {
    let root = TempDir::new("blank-fallback");
    let square = [(0, 0), (0, 100), (100, 100), (100, 0)].map(|(x, y)| (x, y, true));
    let drawn = glyf::simple_glyph(&[square.to_vec()], false);
    // Adobe Blank puts a 1-point contour at (0, 0) with bbox (0, 0, 0, 0).
    let point = glyf::simple_glyph(&[vec![(0, 0, true)]], false);
    let empty: Vec<u8> = Vec::new();
    // Chars covered: ' ' (space), 'ހ' (Thaana), '𐌰' (Gothic), '𓀀' (only in
    // blank), U+3164 (Hangul filler), and U+2800 (Braille blank).
    let blank_point = font(&Spec {
        glyphs: vec![
            drawn.clone(),
            point.clone(),
            point.clone(),
            point.clone(),
            point.clone(),
            point.clone(),
            point.clone(),
        ],
        ..spec("Adobe Blank", " ހ𐌰𓀀\u{3164}\u{2800}")
    });
    let blank_empty = font(&Spec {
        glyphs: vec![drawn.clone(), empty.clone(), empty],
        ..spec("Empty Glyf", "ހ𐌰")
    });
    let real_thaana = font(&Spec {
        glyphs: vec![drawn.clone(), drawn.clone()],
        ..spec("Noto Sans Thaana", "ހ")
    });
    let real_gothic = font(&Spec {
        glyphs: vec![drawn.clone(), drawn.clone(), drawn.clone(), drawn.clone()],
        ..spec("Noto Sans Gothic", "𐌰\u{3164}\u{2800}")
    });
    let collection = collection_of(
        &root,
        "",
        &[
            ("0-blank.ttf", blank_point),
            ("1-empty.ttf", blank_empty),
            ("2-thaana.ttf", real_thaana),
            ("3-gothic.ttf", real_gothic),
        ],
    );
    let pick =
        |cluster: &str, script| fallback_family(&collection, &[], cluster, script, "", false);
    assert_eq!(
        pick("ހ", Script::Thaana).as_deref(),
        Some("Noto Sans Thaana")
    );
    // Visible character paired with a variation selector or ZWJ still skips blank.
    assert_eq!(
        pick("ހ\u{fe0f}", Script::Thaana).as_deref(),
        Some("Noto Sans Thaana")
    );
    assert_eq!(
        pick("𐌰\u{200d}", Script::Gothic).as_deref(),
        Some("Noto Sans Gothic")
    );
    // When only a blank face covers the character, it still serves as last resort.
    assert_eq!(
        pick("𓀀", Script::EgyptianHieroglyphs).as_deref(),
        Some("Adobe Blank")
    );
    // Spaces, default-ignorable format chars, Hangul fillers, and Braille blank
    // expect no ink, so the first covering face stays.
    for (cluster, script) in [
        (" ", Script::Common),
        ("\u{200d}", Script::Common),
        ("\u{00ad}", Script::Common),
        ("\u{3164}", Script::Hangul),
        ("\u{2800}", Script::Braille),
    ] {
        assert_eq!(
            pick(cluster, script).as_deref(),
            Some("Adobe Blank"),
            "{cluster:?}"
        );
    }

    // Blank-face skipping is bounded so a directory of many blank fonts does
    // not open thousands of files per cluster.
    let many_root = TempDir::new("blank-fallback-cap");
    let mut many_files: Vec<(String, Vec<u8>)> = (0..35)
        .map(|i| {
            let data = font(&Spec {
                glyphs: vec![drawn.clone(), point.clone()],
                names: vec![(16, format!("Blank {i:02}"))],
                ..spec("Blank", "ހ")
            });
            (format!("{i:02}-blank.ttf"), data)
        })
        .collect();
    many_files.push((
        "99-real.ttf".into(),
        font(&Spec {
            glyphs: vec![drawn.clone(), drawn],
            ..spec("Real Thaana", "ހ")
        }),
    ));
    let many_refs: Vec<(&str, Vec<u8>)> = many_files
        .iter()
        .map(|(name, data)| (name.as_str(), data.clone()))
        .collect();
    let many = collection_of(&many_root, "", &many_refs);
    assert_eq!(
        fallback_family(&many, &[], "ހ", Script::Thaana, "", false).as_deref(),
        Some("Blank 00")
    );
}

#[test]
fn last_step_and_defaults_prefer_matching_cjk_language() {
    // Step 3 Linux defaults pick Google Fonts subsets (`Noto Sans SC/TC/HK/JP/KR`)
    // even when a Japanese font sits earlier in directory walk order.
    let google_root = TempDir::new("cjk-google-defaults");
    let google = collection_of(
        &google_root,
        "",
        &[
            ("0-kosugi.ttf", font(&spec("Kosugi", "一中日あ"))),
            ("1-hk.ttf", font(&spec("Noto Sans HK", "一中日"))),
            ("2-jp.ttf", font(&spec("Noto Sans JP", "一中日あ"))),
            ("3-kr.ttf", font(&spec("Noto Sans KR", "一中日한"))),
            ("4-sc.ttf", font(&spec("Noto Sans SC", "一中日"))),
            ("5-tc.ttf", font(&spec("Noto Sans TC", "一中日ㄅ"))),
        ],
    );
    for (script, lang, expected) in [
        (Script::Han, "zh-CN", "Noto Sans SC"),
        (Script::Han, "zh-TW", "Noto Sans TC"),
        (Script::Han, "zh-HK", "Noto Sans HK"),
        (Script::Han, "yue", "Noto Sans HK"),
        (Script::Han, "ja", "Noto Sans JP"),
        (Script::Han, "ko", "Noto Sans KR"),
        (Script::Bopomofo, "", "Noto Sans TC"),
    ] {
        let cluster = if script == Script::Bopomofo {
            "ㄅ"
        } else {
            "中"
        };
        assert_eq!(
            fallback_family(&google, &[], cluster, script, lang, false).as_deref(),
            Some(expected),
            "{script:?} {lang}"
        );
    }

    // Step 4 (`List::covering`) and `FontCollection::beyond` rank non-Noto CJK
    // faces by regional orthography coverage rather than taking an earlier
    // Japanese font for Chinese or Korean Han runs.
    let covering_root = TempDir::new("cjk-covering-lang");
    let collection = collection_of(
        &covering_root,
        "",
        &[
            ("0-jp.ttf", font(&spec("Kosugi", "中あいんアイ込働"))),
            ("1-sc.ttf", font(&spec("SimFont", "中这们为时说产进还"))),
            ("2-tc.ttf", font(&spec("TradFont", "中說產嗎呢吧啊這為"))),
            ("3-hk.ttf", font(&spec("HongKongFont", "中嘅咗喺啲嘢邨"))),
            ("4-kr.ttf", font(&spec("KorFont", "中가나다한글"))),
        ],
    );
    let query = Query::default();
    let family_of = |face: &FaceInstance| {
        collection
            .faces()
            .iter()
            .find(|r| {
                collection
                    .face(r)
                    .is_some_and(|f| Arc::ptr_eq(&f, face.face()))
            })
            .unwrap()
            .family()
            .unwrap()
            .to_owned()
    };
    for (lang, expected) in [
        ("zh-CN", "SimFont"),
        ("zh-TW", "TradFont"),
        ("zh-HK", "HongKongFont"),
        ("yue", "HongKongFont"),
        ("ja", "Kosugi"),
        ("ko", "KorFont"),
    ] {
        assert_eq!(
            fallback_family(&collection, &[], "中", Script::Han, lang, false).as_deref(),
            Some(expected),
            "fallback {lang}"
        );
        let beyond = collection
            .beyond(&query, &[], "中", Script::Han, lang, false)
            .unwrap();
        assert_eq!(family_of(&beyond), expected, "beyond {lang}");
    }

    // Without an HK-specific font, Hong Kong runs prefer Traditional Chinese
    // ahead of an earlier Japanese font.
    let hk_root = TempDir::new("cjk-covering-hk-tc");
    let hk_collection = collection_of(
        &hk_root,
        "",
        &[
            ("0-jp.ttf", font(&spec("Kosugi", "中あいんアイ込働"))),
            ("1-tc.ttf", font(&spec("TradFont", "中說產嗎呢吧啊這為"))),
        ],
    );
    assert_eq!(
        fallback_family(&hk_collection, &[], "中", Script::Han, "zh-HK", false).as_deref(),
        Some("TradFont")
    );
}

/// A watcher of the `fonts` in `root`, which it writes, and of the
/// configuration that names them, with `body`.
fn watcher_of(root: &TempDir, body: &str, fonts: &[(&str, Vec<u8>)]) -> Watcher {
    collection_of(root, body, fonts);
    Watcher::new(options(root.path())).unwrap()
}

#[test]
fn watcher_reports_changes_and_watches_new_directories() {
    let root = TempDir::new("watch");
    let mut watcher = watcher_of(&root, "", &[("sub/a.ttf", font(&spec("Alpha", "a")))]);
    assert_eq!(watcher.unwatched(), 0);
    assert!(!watcher.read().unwrap());
    // Editor-style dot files are not changes.
    root.write("fonts/.a.ttf.swp", "x");
    assert!(!watcher.read().unwrap());
    root.write("fonts/sub/b.ttf", font(&spec("Beta", "b")));
    assert!(watcher.read().unwrap());
    // The change stands until a rescan.
    assert!(watcher.read().unwrap());
    // A new directory, and one moved in with a subdirectory, are watched.
    fs::create_dir(root.path().join("fonts/new")).unwrap();
    root.write("outside/deep/d.ttf", font(&spec("Delta", "d")));
    fs::rename(root.path().join("outside"), root.path().join("fonts/moved")).unwrap();
    assert!(watcher.read().unwrap());
    assert!(watcher.rescan().is_some());
    for (path, family) in [
        ("fonts/new/c.ttf", "Gamma"),
        ("fonts/moved/deep/e.ttf", "Epsilon"),
    ] {
        assert!(!watcher.read().unwrap());
        root.write(path, font(&spec(family, "c")));
        assert!(watcher.read().unwrap());
        assert_eq!(watcher.rescan().unwrap().family(family).len(), 1);
    }
    fs::remove_file(root.path().join("fonts/sub/a.ttf")).unwrap();
    assert!(watcher.read().unwrap());
    let rescanned = watcher.rescan().unwrap();
    assert!(rescanned.family("Alpha").is_empty());
    for family in ["Beta", "Gamma", "Delta", "Epsilon"] {
        assert_eq!(rescanned.family(family).len(), 1, "{family}");
    }
    assert_eq!(watcher.unwatched(), 0);
}

#[test]
fn falls_back_across_mixed_scripts_with_harfbuzz_fonts() {
    let fonts = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/harfbuzz/test/api/fonts");
    let names = [
        "OpenSans-Regular.ttf",
        "NotoNastaliqUrdu-Regular.ttf",
        "Mplus1p-Regular.ttf",
        "NotoColorEmoji.subset.ttf",
        "aat-morx.ttf",
        "Estedad-VF.ttf",
    ];
    let Ok(data) = names
        .iter()
        .map(|name| fs::read(fonts.join(name)))
        .collect::<Result<Vec<_>, _>>()
    else {
        not_run("fallback across mixed scripts", "harfbuzz/test/api/fonts");
        return;
    };
    let root = TempDir::new("harfbuzz");
    let named: Vec<(&str, Vec<u8>)> = names.iter().copied().zip(data).collect();
    let collection = collection_of(&root, "", &named);
    assert_eq!(collection.faces().len(), names.len());
    let morx = collection.family("TestMORXTen");
    assert!(morx[0].morx_only);
    let estedad = collection.family("Estedad")[0];
    assert_eq!(
        estedad.weight,
        Interval {
            min: 100.0,
            max: 900.0
        }
    );
    let pick = |cluster: &str, script, language: &str, emoji| {
        fallback_family(
            &collection,
            &["Open Sans"],
            cluster,
            script,
            language,
            emoji,
        )
    };
    assert_eq!(
        pick("H", Script::Latin, "en", false).as_deref(),
        Some("Open Sans")
    );
    // Both Arabic faces list `arab`; the first in collection order, by
    // file name, wins.
    assert_eq!(
        pick("س", Script::Arabic, "ur", false).as_deref(),
        Some("Estedad")
    );
    assert_eq!(
        pick("日", Script::Han, "ja", false).as_deref(),
        Some("Mplus 1p")
    );
    assert_eq!(
        pick("か", Script::Hiragana, "ja", false).as_deref(),
        Some("Mplus 1p")
    );
    assert_eq!(
        pick("\u{2049}\u{fe0f}", Script::Common, "", true).as_deref(),
        Some("Noto Color Emoji")
    );
    // Open Sans covers neither, so the weight request reaches Estedad's
    // axis.
    let query = Query {
        families: vec!["Estedad".into()],
        weight: 650.0,
        ..Query::default()
    };
    let found = collection
        .fallback(&query, "ب", Script::Arabic, "fa", false)
        .unwrap();
    assert_eq!(found.variations[0], (Tag::new(b"wght"), 650.0));
}

#[test]
fn collection_is_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<FontCollection>();
}

#[test]
fn environment_follows_the_xdg_defaults() {
    let get = |vars: &'static [(&'static str, &'static str)]| {
        move |name: &str| {
            vars.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| std::ffi::OsString::from(v))
        }
    };
    let env = Environment::from_variables(get(&[("HOME", "/h"), ("LANG", "ja_JP.UTF-8")]));
    assert_eq!(env.data_home, Some(PathBuf::from("/h/.local/share")));
    assert_eq!(env.cache_home, Some(PathBuf::from("/h/.cache")));
    assert_eq!(
        env.data_dirs,
        [
            PathBuf::from("/usr/local/share"),
            PathBuf::from("/usr/share")
        ]
    );
    assert_eq!(env.locale, "ja-JP");
    assert_eq!(
        env.font_directories(),
        [
            PathBuf::from("/h/.local/share/fonts"),
            PathBuf::from("/h/.fonts"),
            PathBuf::from("/usr/local/share/fonts"),
            PathBuf::from("/usr/share/fonts"),
        ]
    );
    let env = Environment::from_variables(get(&[
        ("HOME", "/h"),
        ("XDG_DATA_HOME", "relative"),
        ("XDG_DATA_DIRS", "/a:b:/c"),
        ("LC_ALL", "C"),
        ("LANG", "de_DE"),
    ]));
    assert_eq!(env.data_home, Some(PathBuf::from("/h/.local/share")));
    assert_eq!(env.data_dirs, [PathBuf::from("/a"), PathBuf::from("/c")]);
    assert_eq!(env.locale, "");
    // `FC_LANG` lists languages; its first is the locale's.
    let env = Environment::from_variables(get(&[("FC_LANG", "zh_TW:en"), ("LANG", "de_DE")]));
    assert_eq!(env.locale, "zh-TW");
}

/// A read-only scan of the system's fonts, its cache kept in a temporary
/// directory, checked only for invariants that hold on any machine.
#[test]
fn scans_the_system_fonts() {
    let root = TempDir::new("system");
    let mut options = Options::new();
    options.cache = Some(root.path().join("cache"));
    let collection = FontCollection::scan(options.clone());
    let report = collection.report();
    assert_eq!(report.walk.files, report.walk.read + report.walk.reused);
    for face in collection.faces() {
        assert!(face.path().is_absolute());
        assert!(face.weight.min <= face.weight.max && face.width.min <= face.width.max);
        assert!(face.italic.is_some() || face.oblique.is_some());
        for name in face.family_names() {
            let family = collection.family(name);
            assert!(family.iter().any(|of| std::ptr::eq(*of, face)));
        }
    }
    // A sample of faces loads, and agrees with its record's coverage.
    let step = (collection.faces().len() / 16).max(1);
    for id in (0..collection.faces().len()).step_by(step) {
        let record = &collection.faces()[id];
        let Some(face) = collection.face(record) else {
            continue;
        };
        for c in (0..0x3000).filter_map(char::from_u32) {
            assert_eq!(record.coverage().contains(c), face.glyph(c).is_some());
        }
    }
    let warm = FontCollection::scan(options);
    assert_eq!(warm.faces().len(), collection.faces().len());
    if let Some(found) = collection.match_face(&Query::family("sans-serif")) {
        assert_eq!(record_of(&collection, &found).path(), found.path);
    }
    eprintln!(
        "system scan: {} faces in {} files, {} directories; config: {:?}",
        number(collection.faces().len()),
        number(report.walk.files),
        number(report.walk.directories),
        collection.config().diagnostics
    );
}

/// The page index lists a face under exactly the pages it covers a code
/// point of, and every face for a cluster that needs none.
#[test]
fn lists_faces_by_coverage_page() {
    let root = TempDir::new("pages");
    let fonts = ["abα", "é", "", "α\u{10fffd}", "\u{ffff}\u{10000}"];
    let fonts: Vec<(String, Vec<u8>)> = (fonts.iter().enumerate())
        .map(|(i, chars)| (format!("{i}.ttf"), font(&spec("Face", chars))))
        .collect();
    let fonts: Vec<(&str, Vec<u8>)> = (fonts.iter())
        .map(|(name, font)| (name.as_str(), font.clone()))
        .collect();
    let collection = collection_of(&root, "", &fonts);
    let records = collection.faces();
    assert_eq!(records.len(), fonts.len());
    let pages = matching::Pages::new(records);
    let every: Vec<FaceId> = (0..records.len() as u32).map(FaceId).collect();
    assert_eq!(pages.get(None), every);
    for page in 0..0x1100u32 {
        let chars = || (page << 8..(page + 1) << 8).filter_map(char::from_u32);
        let covers = |id: &&FaceId| {
            let coverage = records[id.0 as usize].coverage();
            chars().any(|c| coverage.contains(c))
        };
        let expected: Vec<FaceId> = every.iter().filter(covers).copied().collect();
        if let Some(c) = chars().next() {
            assert_eq!(pages.get(Some(c)), expected, "{page:x}");
        }
    }
}

/// A chain is kept under all it depends on and nothing else, its entries
/// share the instances they have in common, and it holds what
/// [`FontCollection::fallback_chain`] gives.
#[test]
fn keeps_chains_by_what_they_depend_on() {
    let root = TempDir::new("chains");
    let variable = Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        ..spec("Vary", "a")
    };
    let collection = collection_of(
        &root,
        "<alias><family>sans-serif</family><prefer><family>Vary</family></prefer></alias>",
        &[
            ("0.ttf", font(&spec("Alpha", "a"))),
            ("1.ttf", font(&variable)),
            ("2.ttf", font(&spec("Noto Sans CJK JP", "日"))),
            ("3.ttf", font(&spec("Rare", "☃"))),
            ("4.ttf", font(&spec("Rarer", "☃é\u{3164}"))),
        ],
    );
    let query = Query::family("Alpha");
    let kept = |query: &Query, script, language: &str, emoji| {
        collection.chain(query, &[], script, language, emoji)
    };
    let latin = kept(&query, Script::Latin, "", false);
    for (script, language) in [
        (Script::Latin, ""),
        (Script::Latin, "ja"),
        (Script::Common, ""),
        (Script::Greek, "el"),
    ] {
        assert!(Arc::ptr_eq(&latin, &kept(&query, script, language, false)));
    }
    let with = |change: &dyn Fn(&mut Query)| {
        let mut changed = query.clone();
        change(&mut changed);
        kept(&changed, Script::Latin, "", false)
    };
    let variations = [(Tag::new(b"wght"), 900.0)];
    let others = [
        with(&|query| query.families = vec!["Al".into(), "pha".into()]),
        with(&|query| query.families = vec!["sans-serif".into()]),
        with(&|query| query.weight = 700.0),
        with(&|query| query.width = 75.0),
        with(&|query| query.slope = Slope::Italic),
        with(&|query| query.slope = Slope::Oblique(0.0)),
        with(&|query| query.slope = Slope::Oblique(10.0)),
        with(&|query| query.size = Some(0.0)),
        collection.chain(&query, &variations, Script::Latin, "", false),
        kept(&query, Script::Latin, "", true),
        kept(&query, Script::Arabic, "", false),
        kept(&query, Script::Han, "", false),
        kept(&query, Script::Han, "ja", false),
    ];
    let mut entries: Vec<_> = others.iter().map(Arc::as_ptr).collect();
    entries.push(Arc::as_ptr(&latin));
    entries.sort();
    entries.dedup();
    assert_eq!(entries.len(), others.len() + 1);
    // Alpha, then the variable face of the `sans-serif` alias, whose
    // instance the chains of one weight share.
    assert_eq!(latin.faces.len(), 2);
    let address = |chain: &Chain, at: usize| chain.faces[at].get().unwrap().address();
    let shared = |other: &Chain| address(other, 1) == address(&latin, 1);
    assert_eq!(address(&others[1], 0), address(&latin, 1));
    assert!(!shared(&others[2]) && shared(&others[3]) && !shared(&others[8]));
    // The faces and their order are the public chain's.
    for (script, language) in [(Script::Latin, ""), (Script::Han, "ja"), (Script::Han, "")] {
        let chain = kept(&query, script, language, false);
        let steps = collection.fallback_chain(&query, script, language, false);
        let faces = steps.iter().flatten();
        let faces = faces.map(|found| FaceInstance::new(found.face.clone(), &found.variations));
        assert!(
            faces.eq(chain.faces.iter().map(|late| late.get().unwrap().clone())),
            "{script:?} {language}"
        );
    }
    // A cluster outside the chain, precomposed or not, takes the last
    // step's face, kept too.
    let beyond = |cluster: &str| collection.beyond(&query, &[], cluster, Script::Common, "", false);
    let family = |face: &FaceInstance| {
        let is = |record: &&FaceRecord| {
            let own = collection.face(record);
            own.is_some_and(|own| Arc::ptr_eq(&own, face.face()))
        };
        let record = collection.faces().iter().find(is).unwrap();
        record.family().unwrap().to_owned()
    };
    let snowman = beyond("☃").unwrap();
    assert_eq!(family(&snowman), "Rare");
    assert_eq!(beyond("☃").unwrap().address(), snowman.address());
    assert_eq!(family(&beyond("e\u{301}").unwrap()), "Rarer");
    // A Hangul filler needs its glyph, though it is default-ignorable.
    assert_eq!(family(&beyond("\u{3164}").unwrap()), "Rarer");
    assert_eq!(beyond("\u{10fffd}"), None);
}

/// However many keys are asked for, a limited number of entries is kept, and one
/// dropped comes back the same.
#[test]
fn keeps_a_limited_number_of_chains() {
    let root = TempDir::new("limit");
    let collection = collection_of(&root, "", &[("0.ttf", font(&spec("Alpha", "a")))]);
    let ask = |size: f32| {
        let query = Query {
            size: Some(size),
            ..Query::family("Alpha")
        };
        collection.chain(&query, &[], Script::Latin, "", false)
    };
    let first = ask(0.0);
    let kept = || collection.kept.lock().unwrap().chains.len();
    let counts: Vec<usize> = (1..3 * chains::CHAINS)
        .map(|size| {
            ask(size as f32);
            kept()
        })
        .collect();
    assert_eq!(counts.iter().max(), Some(&chains::CHAINS));
    assert_eq!(counts.last(), Some(&chains::CHAINS));
    let again = ask(0.0);
    assert!(!Arc::ptr_eq(&first, &again));
    assert_eq!(first.first(), again.first());
    // Few of them went to the cache.
    let files = fs::read_dir(root.path().join("cache")).unwrap().count();
    assert!(files < chains::CHAINS, "{files}");
}

/// The heap a collection grows by stays within the limit as layout fills
/// the instances it is given, here variable faces' at each step of a weight.
#[test]
fn keeps_the_heap_of_its_chains_within_the_limit() {
    let fonts = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/harfbuzz/test/api/fonts");
    let names = ["Mada-VF.ttf", "AdobeVFPrototype.abc.otf"];
    let Ok(files) = (names.iter())
        .map(|name| Ok((*name, fs::read(fonts.join(name))?)))
        .collect::<std::io::Result<Vec<_>>>()
    else {
        return not_run(
            "keeps_the_heap_of_its_chains_within_the_limit",
            "harfbuzz/test/api/fonts",
        );
    };
    let root = TempDir::new("heap");
    let collection = collection_of(
        &root,
        "<alias><family>sans-serif</family><prefer><family>Mada</family>
           <family>Adobe Variable Font Prototype</family></prefer></alias>",
        &files,
    );
    let mut scratch = Scratch::default();
    let mut fill = |weight: f32| {
        let query = Query {
            weight,
            ..Query::family("sans-serif")
        };
        let chain = collection.chain(&query, &[], Script::Latin, "", false);
        assert_eq!(chain.faces.len(), 2);
        for face in chain.faces.iter().map(|late| late.get().unwrap()) {
            face.fit_style(crate::fit::Reference::LATIN);
            face.advance(1, &mut scratch);
            face.layout_scalars();
            face.base(16.0);
        }
    };
    // What the faces and `scratch` keep of a first use is not the chains'.
    fill(400.0);
    let ((), peak) = peak_while(|| (0..200).for_each(|step| fill(401.0 + step as f32)));
    assert!(peak < 1 << 20, "{peak}");
}

/// A xorshift generator for the fuzz tests.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

#[test]
fn mutated_fonts_and_configurations_never_panic() {
    let root = TempDir::new("fuzz");
    let variable = Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0), (b"ital", 0.0, 0.0, 1.0)],
        instances: vec![(300, vec![700.0, 1.0])],
        scripts: vec![b"latn", b"grek"],
        colr: true,
        ..Spec::default()
    };
    let seeds = [
        font(&variable),
        collection(&[font(&Spec::default()), font(&variable)]),
        strokes("Strewn", 500),
    ];
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut builder = record::Builder::default();
    let path = root.path().join("font");
    for seed in &seeds {
        for _ in 0..400 {
            let mut data = seed.clone();
            for _ in 0..1 + random.below(8) {
                let at = random.below(data.len());
                data[at] = random.next() as u8;
            }
            if random.below(4) == 0 {
                data.truncate(random.below(data.len()));
            }
            fs::write(&path, &data).unwrap();
            let mut records = record::Records::default();
            let path_at = records.push_bytes(path.as_os_str().as_encoded_bytes());
            let size = data.len() as u64;
            let read = record::read_file(&path, size, 0, &mut records, path_at, &mut builder);
            if let Ok(read) = read {
                for face in read.share(Arc::new(records)).faces {
                    assert!(face.weight.min <= face.weight.max);
                    let _ = face.coverage().contains('a');
                    let _ = (face.family_names().count(), face.named_instances().count());
                }
            }
        }
    }
    let document = conf(
        "<dir prefix=\"xdg\">fonts</dir><include ignore_missing=\"yes\">conf.d</include>
         <alias binding=\"same\"><family>A</family><prefer><family>B</family></prefer></alias>
         <match target=\"font\"><test qual=\"all\" name=\"weight\" compare=\"more\"><const>bold</const></test>
           <edit name=\"hintstyle\" mode=\"prepend\"><const>hintfull</const></edit></match>
         <selectfont><rejectfont><glob>*.pcf</glob><pattern><patelt name=\"family\"><string>X</string></patelt></pattern></rejectfont></selectfont>",
    );
    let file = root.path().join("fonts.conf");
    let environment = environment(root.path());
    for _ in 0..2000 {
        let mut bytes = document.clone().into_bytes();
        for _ in 0..1 + random.below(6) {
            let at = random.below(bytes.len());
            bytes[at] = b"<>/=\"' azAZ09!-"[random.below(15)];
        }
        let text = String::from_utf8(bytes).unwrap();
        let config = Config::parse(&text, &file, &environment);
        let mut pattern = Pattern {
            family: vec![Name::new("A"), Name::new("B")],
            weight: Some(200.0),
            ..Pattern::default()
        };
        config.pattern_rules.apply(&mut pattern, None);
        let font_rules = &config.font_rules;
        font_rules.apply(&mut pattern.clone(), Some(&pattern));
    }
}

#[test]
fn walks_through_links_once_and_ends_on_cycles() {
    let root = TempDir::new("links");
    let collection = collection_of(
        &root,
        "",
        &[
            ("a.ttf", font(&spec("Alpha", "a"))),
            ("sub/b.ttf", font(&spec("Beta", "b"))),
        ],
    );
    let fonts = root.path().join("fonts");
    std::os::unix::fs::symlink(".", fonts.join("loop")).unwrap();
    std::os::unix::fs::symlink("..", fonts.join("sub/up")).unwrap();
    let rescanned = collection.rescan().unwrap();
    assert_eq!(rescanned.faces().len(), 2);
    assert_eq!(rescanned.report().walk.directories, 2);
}

#[test]
fn records_woff_faces_as_their_sfnt() {
    // A face whose record reads every table it can: names, OS/2, post's
    // angle, fvar, cmap, COLR, and GSUB's and GPOS's scripts.
    let data = font(&Spec {
        typographic: Some("Wrapped Family"),
        // Oblique, at its angle.
        selection: 1 << 9,
        italic_angle: -12,
        scripts: vec![b"arab", b"latn"],
        colr: true,
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        instances: vec![(2, vec![700.0])],
        ..spec("Wrapped", "abc")
    });
    let directory = crate::tables::Directory::parse(&data, 0).unwrap();
    let records = directory.records(&data);
    let mut woff = Bytes::default();
    woff.tag(b"wOFF")
        .u32(0x0001_0000)
        .u32(0)
        .u16(records.len() as u16)
        .u16(0)
        .u32(0);
    woff.u16(1).u16(0).u32(0).u32(0).u32(0).u32(0).u32(0);
    let mut offset = 44 + 20 * records.len();
    for record in &records {
        woff.tag(&record.tag.0)
            .u32(offset as u32)
            .u32(record.length)
            .u32(record.length)
            .u32(0);
        offset += record.length as usize;
    }
    for record in &records {
        woff.bytes(&data[record.offset as usize..(record.offset + record.length) as usize]);
    }
    let root = TempDir::new("woff");
    let collection = collection_of(&root, "", &[("a.woff", woff.0), ("a.ttf", data)]);
    let faces = collection.faces();
    let at = faces
        .iter()
        .position(|f| f.path().ends_with("a.woff"))
        .unwrap();
    let (woff, sfnt) = (&faces[at], &faces[1 - at]);
    assert_eq!(woff.family(), Some("Wrapped"));
    assert_eq!(held(woff), held(sfnt));
    assert_eq!(collection.face(woff).unwrap().glyph('c'), Some(3));
}

/// What `face`'s record holds but for its file's path, size, and time.
fn held(face: &FaceRecord) -> String {
    let names = [
        face.family(),
        face.subfamily(),
        face.typographic_family(),
        face.typographic_subfamily(),
        face.wws_family(),
        face.wws_subfamily(),
    ];
    format!(
        "{} {:?} {:?} {:?} {:?} {} {:?} {:?} {} {} {names:?} {:?} {:?} {:?} {:?}",
        face.index,
        face.weight,
        face.width,
        face.italic,
        face.oblique,
        face.bold,
        face.axes,
        face.color,
        face.morx_only,
        face.outlines,
        face.family_names().collect::<Vec<_>>(),
        face.named_instances().collect::<Vec<_>>(),
        face.scripts().collect::<Vec<_>>(),
        face.coverage().block(),
    )
}

/// The records of the font file at `path`.
fn records_of(path: &Path) -> record::FileFaces {
    let size = fs::metadata(path).unwrap().len();
    let mut records = record::Records::default();
    let at = records.push_bytes(path.as_os_str().as_encoded_bytes());
    let mut builder = record::Builder::default();
    let read = record::read_file(path, size, 0, &mut records, at, &mut builder).unwrap();
    read.share(Arc::new(records))
}

#[test]
fn records_the_faces_of_a_woff2_collection_as_of_a_plain_one() {
    let fonts = (1..=20).map(|weight| {
        font(&Spec {
            weight,
            ..spec("Packed", "abc")
        })
    });
    let plain = collection(&fonts.collect::<Vec<_>>());
    let packed = crate::container::to_woff2(&plain).unwrap();
    let root = TempDir::new("packed");
    let [plain, packed] = [("a.ttc", plain), ("a.woff2", packed)].map(|(name, data)| {
        let read = records_of(&root.write(name, data));
        assert_eq!(read.failed, 0, "{name}");
        read.faces.iter().map(held).collect::<Vec<_>>()
    });
    assert_eq!(plain.len(), 20);
    assert_eq!(plain, packed);
}

/// The faces of a file that share a large table are read within one budget,
/// four times the file's size and 16 MiB, also those of a WOFF2 file, whose
/// size is the compressed one.
#[test]
fn reads_the_faces_of_a_file_within_one_budget() {
    use crate::container::{Sfnt, to_woff2, write};
    // Instances that share a name read it once each.
    let named = font(&Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        instances: vec![(300, vec![400.0]); 256],
        names: vec![(300, "x".repeat(20_000))],
        ..spec("Named", "abc")
    });
    let named = write(&vec![Sfnt::read(&named, 0).unwrap(); 16]).unwrap();
    let font = font(&spec("Shared", "abc"));
    let mut face = Sfnt::read(&font, 0).unwrap();
    let mut cmap = face.tables[&Tag::new(b"cmap")].to_vec();
    cmap.resize(3_000_000, 0);
    face.tables.insert(Tag::new(b"cmap"), cmap.into());
    let plain = write(&vec![face; 16]).unwrap();
    let packed = to_woff2(&plain).unwrap();
    let root = TempDir::new("budget");
    let files = [
        ("a.ttc", plain, 9),
        ("a.woff2", packed, 5),
        ("named.ttc", named, 1),
    ];
    for (name, data, recorded) in files {
        let read = records_of(&root.write(name, data));
        assert_eq!((read.faces.len(), read.failed), (recorded, 16 - recorded));
    }
}

/// A WOFF or WOFF2 face's record, made from only the tables a record
/// reads, is the record of the sfnt the whole file decodes to: KaTeX's
/// builds of both, when fetched.
#[test]
fn records_woff_and_woff2_faces_as_their_whole_sfnts() {
    let fonts = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/katex/fonts");
    let Ok(entries) = fs::read_dir(&fonts) else {
        not_run("records of WOFF and WOFF2 faces", "katex/fonts");
        return;
    };
    let mut files: Vec<PathBuf> = (entries.filter_map(Result::ok))
        .map(|entry| entry.path())
        .filter(|path| {
            let extension = path.extension().and_then(|e| e.to_str());
            matches!(extension, Some("woff" | "woff2"))
        })
        .collect();
    files.sort();
    assert!(files.len() >= 2);
    let records = |path: &Path| {
        let read = records_of(path);
        assert_eq!(read.failed, 0, "{}", path.display());
        read.faces
    };
    let root = TempDir::new("whole");
    for file in &files {
        let data = fs::read(file).unwrap();
        let whole = crate::container::open(&data, 0).unwrap();
        let sfnt = root.write("whole.ttf", &whole.data);
        let (part, whole) = (records(file), records(&sfnt));
        assert_eq!(part.len(), 1, "{}", file.display());
        assert_eq!(held(&part[0]), held(&whole[0]), "{}", file.display());
    }
}

/// Two faces of one file read it once: when they load at the same time, and
/// when only one was loaded before a rescan.
#[test]
fn the_faces_of_a_file_share_its_bytes() {
    let root = TempDir::new("shared");
    let pair = collection(&[font(&spec("One", "a")), font(&spec("Two", "b"))]);
    let fonts = [("pair.ttc", pair), ("z.ttf", font(&spec("Other", "c")))];
    let first = collection_of(&root, "", &fonts);
    let bytes = |of: &FontCollection, family: &str| {
        let face = of.face(of.family(family)[0]).unwrap();
        Arc::as_ptr(&face.shared().unwrap()).addr()
    };
    let [one, two] = std::thread::scope(|scope| {
        let loads = ["One", "Two"].map(|family| scope.spawn(|| bytes(&first, family)));
        loads.map(|load| load.join().unwrap())
    });
    assert_eq!(one, two);
    let first = scanned_anew(&root);
    let one = bytes(&first, "One");
    root.write("fonts/z.ttf", font(&spec("Another", "cd")));
    let second = first.rescan().unwrap();
    assert_eq!(bytes(&second, "Two"), one);
    assert_ne!(bytes(&second, "Another"), one);
}

/// A font under `/usr/share/fonts`, if any is installed.
fn installed() -> Option<PathBuf> {
    let mut found = vec![PathBuf::from("/usr/share/fonts")];
    while let Some(path) = found.pop() {
        if path.extension().is_some_and(|extension| extension == "ttf") {
            return fs::canonicalize(path).ok();
        }
        let entries = fs::read_dir(path).into_iter().flatten().flatten();
        found.extend(entries.map(|entry| entry.path()));
    }
    None
}

#[test]
fn an_installed_font_is_mapped_unless_the_options_say_no() {
    let root = TempDir::new("installed");
    assert!(!package_managed(root.path()));
    let Some(font) = installed() else {
        return eprintln!("not run: no font is installed under /usr/share/fonts");
    };
    let link = root.path().join("share/fonts/link.ttf");
    fs::create_dir_all(link.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&font, link).unwrap();
    for map_installed in [false, true] {
        let collection = FontCollection::scan(Options {
            map_installed,
            ..options_of(root.path().join("share"))
        });
        let bytes = collection
            .face(&collection.faces()[0])
            .unwrap()
            .shared()
            .unwrap();
        let at = (*bytes).as_ref().as_ptr().addr();
        let maps = fs::read_to_string("/proc/self/maps").unwrap();
        let mapped = maps.lines().any(|line| {
            let (first, rest) = line.split_once('-').unwrap();
            let end = rest.split(' ').next().unwrap();
            let [first, end] = [first, end].map(|x| usize::from_str_radix(x, 16).unwrap());
            (first..end).contains(&at) && rest.ends_with(font.to_str().unwrap())
        });
        assert_eq!(mapped, map_installed && cfg!(target_pointer_width = "64"));
    }
}

#[test]
fn passes_over_faces_that_fail_to_load() {
    // One without charstrings, and one that ends before the Private DICT that all
    // its glyphs need.
    let mut cut = cff1(&[vec![], vec![], vec![]], &[], &[]);
    cut.truncate(cut.len() - 8);
    for (number, broken) in [vec![1, 0, 4, 4], cut].into_iter().enumerate() {
        let root = TempDir::new(&format!("broken-{number}"));
        let broken = Spec {
            broken: Some(broken),
            ..spec("Family", "ab")
        };
        let bold = Spec {
            weight: 700,
            ..spec("Family", "ab")
        };
        let collection = collection_of(
            &root,
            "",
            &[("0.ttf", font(&broken)), ("1.ttf", font(&bold))],
        );
        // The regular face is recorded, since recording reads no outlines,
        // but does not load.
        assert_eq!(collection.faces().len(), 2);
        assert!(collection.faces()[0].outlines);
        let found = collection.match_face(&Query::family("Family")).unwrap();
        assert!(found.path.ends_with("1.ttf"));
        assert!(collection.face(&collection.faces()[0]).is_none());
        let fallback = collection
            .fallback(&Query::family("Family"), "a", Script::Latin, "", false)
            .unwrap();
        assert!(fallback.path.ends_with("1.ttf"));
    }
}

#[test]
fn bounds_names_and_rejects_short_loca() {
    let root = TempDir::new("names");
    let many = Spec {
        names: (0..40).map(|n| (1, format!("Family {n}"))).collect(),
        ..spec("Many", "a")
    };
    let long = Spec {
        subfamily: "Regular",
        names: vec![(16, "x".repeat(300))],
        ..spec("Long", "a")
    };
    let collection = collection_of(
        &root,
        "",
        &[("many.ttf", font(&many)), ("long.ttf", font(&long))],
    );
    let faces = collection.faces();
    let long = faces.iter().find(|f| f.family() == Some("Long")).unwrap();
    assert_eq!(long.typographic_family(), None);
    assert!(long.family_names().eq(["Long"]));
    let many = faces.iter().find(|f| f.family_names().len() > 1).unwrap();
    assert_eq!(many.family_names().len(), record::MAX_NAMES);
    // An empty family name, the first the index files, is found as any.
    let empty = Spec {
        names: vec![(16, String::new())],
        ..spec("Named", "a")
    };
    let root = TempDir::new("empty-name");
    let collection = collection_of(&root, "", &[("empty.ttf", font(&empty))]);
    assert!(collection.faces()[0].family_names().eq(["", "Named"]));
    assert_eq!(collection.family(""), [&collection.faces()[0]]);
    assert_eq!(collection.family("named"), [&collection.faces()[0]]);
    // A `glyf` face whose `loca` is shorter than its glyphs is not
    // recorded.
    let base = font(&spec("Loca", "ab"));
    let directory = crate::tables::Directory::parse(&base, 0).unwrap();
    let records = directory.records(&base);
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = records
        .iter()
        .map(|r| {
            (
                &r.tag.0,
                base[r.offset as usize..(r.offset + r.length) as usize].to_vec(),
            )
        })
        .collect();
    tables.push((b"glyf", vec![0; 4]));
    tables.push((b"loca", vec![0; 2]));
    tables.sort_by_key(|(tag, _)| **tag);
    let data = sfnt(0x0001_0000, &tables);
    let read = records_of(&root.write("loca.ttf", &data));
    assert_eq!((read.faces.len(), read.failed), (0, 1));
}

#[test]
fn marks_again_and_keeps_the_first_alias_list_of_each_kind() {
    // After `assign_replace` clears the mark, a later test marks again.
    let body = "<match><test name=\"family\"><string>A</string></test>
                  <edit name=\"family\" mode=\"assign_replace\"><string>B</string><string>C</string></edit>
                  <test name=\"family\"><string>C</string></test>
                  <edit name=\"family\" mode=\"prepend\"><string>P</string></edit></match>";
    assert_eq!(substituted(body, &["A"]), ["B", "P", "C"]);
    // Fontconfig keeps the first `<prefer>` and applies `prefer`,
    // `accept`, and `default` in that order whatever the document's.
    let alias = "<alias><family>F</family>
                   <default><family>D</family></default>
                   <prefer><family>P1</family></prefer>
                   <prefer><family>P2</family></prefer>
                   <accept><family>A</family></accept></alias>";
    assert_eq!(substituted(alias, &["F"]), ["P1", "F", "A", "D"]);
}

#[test]
fn reads_only_regular_configuration_files() {
    let root = TempDir::new("fifo");
    let fifo = root.path().join("etc/fifo.conf");
    fs::create_dir_all(fifo.parent().unwrap()).unwrap();
    let made = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .is_ok_and(|status| status.success());
    if !made {
        eprintln!("not run: no mkfifo");
        return;
    }
    let locked = root.write("etc/locked.conf", conf(""));
    let mode = std::os::unix::fs::PermissionsExt::from_mode(0o000);
    fs::set_permissions(&locked, mode).unwrap();
    // Root reads it all the same.
    let unreadable = usize::from(fs::File::open(&locked).is_err());
    let includes = "<include>fifo.conf</include><include>locked.conf</include>";
    root.write("etc/fonts.conf", conf(includes));
    let config = Config::load(
        &root.path().join("etc/fonts.conf"),
        &environment(root.path()),
    );
    let d = &config.diagnostics;
    assert_eq!(
        (d.files, d.malformed, d.unreadable),
        (2 - unreadable, 1, unreadable)
    );
}

#[test]
fn watcher_finds_missing_roots_renamed_directories_and_link_cycles() {
    let root = TempDir::new("watch-roots");
    let mut watcher = watcher_of(&root, "", &[("a.ttf", font(&spec("Alpha", "a")))]);
    assert!(!watcher.read().unwrap());
    // Activity in an ancestor of a missing root that leads nowhere near
    // it is not a change.
    root.write("unrelated.txt", "x");
    assert!(!watcher.read().unwrap());
    // `$XDG_DATA_HOME/fonts` appears, as a font installer creates it.
    root.write("home/.local/share/fonts/b.ttf", font(&spec("Beta", "b")));
    assert_eq!(settled(&mut watcher).family("Beta").len(), 1);
    root.write("home/.local/share/fonts/c.ttf", font(&spec("Gamma", "c")));
    assert_eq!(settled(&mut watcher).family("Gamma").len(), 1);
    // A directory renamed away and made again is watched anew.
    let sub = root.path().join("fonts/sub");
    fs::create_dir(&sub).unwrap();
    settled(&mut watcher);
    fs::rename(&sub, root.path().join("fonts/sub.old")).unwrap();
    fs::create_dir(&sub).unwrap();
    settled(&mut watcher);
    root.write("fonts/sub/d.ttf", font(&spec("Delta", "d")));
    assert_eq!(settled(&mut watcher).family("Delta").len(), 1);
    // A tree with a link cycle moved in is walked once.
    root.write("outside/cycle/e.ttf", font(&spec("Epsilon", "e")));
    std::os::unix::fs::symlink(".", root.path().join("outside/cycle/self")).unwrap();
    std::os::unix::fs::symlink("..", root.path().join("outside/cycle/up")).unwrap();
    fs::rename(root.path().join("outside"), root.path().join("fonts/moved")).unwrap();
    settled(&mut watcher);
    root.write("fonts/moved/cycle/f.ttf", font(&spec("Zeta", "f")));
    let collection = settled(&mut watcher);
    for family in ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"] {
        assert_eq!(collection.family(family).len(), 1, "{family}");
    }
    assert_eq!(watcher.unwatched(), 0);
}

/// `~/.fonts` and `~/.local/share/fonts` appear behind steps whose names
/// start with `.`, which a walk skips below a font directory only.
#[test]
fn watcher_finds_missing_roots_behind_hidden_names() {
    for created in ["home/.fonts/b.ttf", "home/.local/share/fonts/b.ttf"] {
        let root = TempDir::new("watch-hidden");
        fs::create_dir(root.path().join("home")).unwrap();
        let mut watcher = watcher_of(&root, "", &[("a.ttf", font(&spec("Alpha", "a")))]);
        // Other hidden entries beside them lead to no font directory.
        root.write("home/.profile", "x");
        root.write("home/.config/x", "x");
        assert!(!watcher.read().unwrap());
        root.write(created, font(&spec("Beta", "b")));
        assert_eq!(settled(&mut watcher).family("Beta").len(), 1, "{created}");
    }
}

/// The nearest existing ancestor of a missing font directory is removed or
/// renamed, and the font directory made under a new one of its name.
#[test]
fn watcher_reports_a_missing_root_s_ancestor_replaced() {
    for renamed in [false, true] {
        let root = TempDir::new("watch-ancestor");
        let share = root.path().join("home/.local/share");
        fs::create_dir_all(&share).unwrap();
        let mut watcher = watcher_of(&root, "", &[("a.ttf", font(&spec("Alpha", "a")))]);
        match renamed {
            true => fs::rename(&share, root.path().join("home/.local/old")).unwrap(),
            false => fs::remove_dir(&share).unwrap(),
        }
        assert!(watcher.read().unwrap());
        // Which changes nothing by itself.
        assert!(watcher.rescan().is_none());
        root.write("home/.local/share/fonts/b.ttf", font(&spec("Beta", "b")));
        assert_eq!(settled(&mut watcher).family("Beta").len(), 1);
    }
}

/// A font file and a directory of fonts, neither of which the scan may read,
/// become readable. The directory it may not watch either; the reports end
/// all the same, and a font beside it is found.
#[test]
fn watcher_reports_a_change_of_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let root = TempDir::new("watch-permissions");
    let file = root.write("fonts/b.ttf", font(&spec("Beta", "b")));
    let dir = root.path().join("fonts/sub");
    root.write("fonts/sub/c.ttf", font(&spec("Gamma", "c")));
    let mode = |path: &Path, mode| {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    };
    collection_of(&root, "", &[]);
    mode(&file, 0);
    mode(&dir, 0);
    // Root reads them all the same.
    let locked = fs::read_dir(&dir).is_err();
    let mut watcher = Watcher::new(options(root.path())).unwrap();
    assert_eq!(watcher.unwatched(), usize::from(locked));
    root.write("fonts/a.ttf", font(&spec("Alpha", "a")));
    assert_eq!(settled(&mut watcher).family("Alpha").len(), 1);
    for (path, open, family) in [(&file, 0o644, "Beta"), (&dir, 0o755, "Gamma")] {
        mode(path, open);
        assert!(watcher.read().unwrap(), "{family}");
        assert_eq!(settled(&mut watcher).family(family).len(), 1);
    }
    assert_eq!(watcher.unwatched(), 0);
}

/// Links whose targets appear, turn from a file to a directory and back, or
/// go, none of which changes the links' directory: every walk against a
/// previous index gives what a walk from nothing gives.
#[test]
fn walks_links_to_what_they_point_to_now() {
    use std::os::unix::fs::symlink;
    let root = TempDir::new("links-now");
    let (fonts, store) = (root.path().join("fonts"), root.path().join("store"));
    root.write("fonts/b.ttf", font(&spec("B", "b")));
    root.write("fonts/sub/d.ttf", font(&spec("D", "d")));
    for name in ["a", "c", "sub/e"] {
        symlink(store.join(name), fonts.join(name)).unwrap();
    }
    for path in ["fonts/b.ttf", "fonts/sub/d.ttf", "fonts/sub", "fonts"] {
        let past = SystemTime::now() - Duration::from_secs(60);
        let path = fs::File::open(root.path().join(path)).unwrap();
        path.set_modified(past).unwrap();
    }
    let roots = [fonts.clone()];
    let mut index = scan::Index::default();
    let mut walked = |families: &[&str]| {
        let (again, stats) = indexed(&roots, &index, None);
        let (fresh, _) = indexed(&roots, &scan::Index::default(), None);
        assert_eq!(again, fresh);
        assert!(round_trip(&again).is_ok());
        let found: Vec<_> = again
            .faces
            .iter()
            .filter_map(|face| face.family())
            .collect();
        assert_eq!(found, families);
        index = again;
        stats
    };
    walked(&["B", "D"]);
    // Nothing is listed or read again while the links dangle.
    let stats = walked(&["B", "D"]);
    assert_eq!((stats.listed, stats.read, stats.dangling), (0, 0, 3));
    for name in ["a", "c", "sub/e"] {
        let family: &'static str = match name {
            "a" => "A",
            "c" => "C",
            _ => "E",
        };
        let path = root.write(&format!("store/{name}"), font(&spec(family, "x")));
        age(&path);
    }
    let stats = walked(&["A", "B", "C", "D", "E"]);
    assert_eq!((stats.listed, stats.read, stats.dangling), (0, 3, 0));
    let stats = walked(&["A", "B", "C", "D", "E"]);
    assert_eq!((stats.listed, stats.read, stats.reused), (0, 0, 5));
    for (name, family) in [("a", "Dir A"), ("c", "Dir C")] {
        fs::remove_file(store.join(name)).unwrap();
        root.write(&format!("store/{name}/x.ttf"), font(&spec(family, "x")));
        age(&store.join(name));
    }
    let stats = walked(&["B", "Dir A", "Dir C", "D", "E"]);
    assert_eq!((stats.listed, stats.read, stats.reused), (2, 2, 3));
    fs::remove_dir_all(store.join("a")).unwrap();
    root.write("store/a", font(&spec("A", "x")));
    fs::remove_dir_all(store.join("c")).unwrap();
    walked(&["A", "B", "D", "E"]);
}

/// A link to nothing gives its font once its target is there, to a rescan
/// and to a start from the cache.
#[test]
fn finds_the_font_of_a_link_that_pointed_to_nothing() {
    let root = TempDir::new("dangling");
    let link = root.path().join("fonts/b.ttf");
    fs::create_dir(root.path().join("fonts")).unwrap();
    std::os::unix::fs::symlink(root.path().join("store/b.ttf"), &link).unwrap();
    root.write("fonts/a.ttf", font(&spec("Alpha", "a")));
    root.write(
        "etc/fonts.conf",
        conf(&format!(
            "<dir>{}</dir>",
            root.path().join("fonts").display()
        )),
    );
    let past = SystemTime::now() - Duration::from_secs(60);
    for path in ["fonts/a.ttf", "fonts"] {
        let path = fs::File::open(root.path().join(path)).unwrap();
        path.set_modified(past).unwrap();
    }
    let collection = FontCollection::scan(options(root.path()));
    assert_eq!(collection.faces().len(), 1);
    root.write("store/b.ttf", font(&spec("Beta", "b")));
    for found in [
        collection.rescan().unwrap(),
        FontCollection::scan(options(root.path())),
    ] {
        assert_eq!(found.family("Beta").len(), 1);
    }
}

/// Sets the modification time of `path` to one second after the epoch, as
/// Nix's store does for everything in it; OSTree sets the epoch.
fn stamp(path: impl AsRef<Path>) {
    let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1);
    fs::File::open(path).unwrap().set_modified(time).unwrap();
}

/// Package stores give every file and directory one modification time, so
/// an update shows only in what else a stat says: a profile's link moves
/// to another tree, as in Nix, and a file is replaced by one of its size
/// and time, as between two OSTree deployments.
#[test]
fn finds_updates_in_stores_with_constant_times() {
    let root = TempDir::new("stores");
    let (profile, fonts) = (
        root.path().join("profile"),
        root.path().join("profile/fonts"),
    );
    root.write(
        "etc/fonts.conf",
        conf(&format!("<dir>{}</dir>", fonts.display())),
    );
    // The trees of two updates are made more than a clock tick apart.
    let tree = |files: &[(&str, &'static str)]| {
        std::thread::sleep(Duration::from_millis(20));
        for (path, family) in files {
            let path = root.write(path, font(&spec(family, "a")));
            stamp(&path);
            stamp(path.parent().unwrap());
        }
    };
    tree(&[("1/fonts/a.ttf", "Alpha 1")]);
    tree(&[("2/fonts/a.ttf", "Alpha 2"), ("2/fonts/b.ttf", "Beta")]);
    let size = |path: &str| fs::metadata(root.path().join(path)).unwrap().len();
    assert_eq!(size("1/fonts/a.ttf"), size("2/fonts/a.ttf"));
    let link = |tree: &str| {
        let _ = fs::remove_file(&profile);
        std::os::unix::fs::symlink(root.path().join(tree), &profile).unwrap();
    };
    // What a rescan and a start from the cache find, which reads what
    // changed and then nothing.
    let found = |collection: FontCollection, families: &[&str], read: usize| {
        let rescanned = collection.rescan();
        let files_read = rescanned
            .as_ref()
            .map_or(0, |found| found.report().walk.read);
        assert_eq!(files_read, read);
        let rescanned = rescanned.unwrap_or(collection);
        let warm = FontCollection::scan(options(root.path()));
        assert_eq!(warm.report().cache, CacheState::Loaded);
        assert_eq!((warm.report().walk.read, warm.report().walk.listed), (0, 0));
        for collection in [&rescanned, &warm] {
            let faces = collection.faces().iter();
            let found: Vec<_> = faces.filter_map(|face| face.family()).collect();
            assert_eq!(found, families);
        }
        rescanned
    };
    link("1");
    let collection = FontCollection::scan(options(root.path()));
    let collection = found(collection, &["Alpha 1"], 0);
    link("2");
    let collection = found(collection, &["Alpha 2", "Beta"], 2);
    // In place, the directory's entries staying as they were.
    tree(&[("new/a.ttf", "Gamma 3")]);
    let directory = root.path().join("2/fonts");
    fs::rename(root.path().join("new/a.ttf"), directory.join("a.ttf")).unwrap();
    stamp(directory);
    assert_eq!(size("1/fonts/a.ttf"), size("2/fonts/a.ttf"));
    found(collection, &["Gamma 3", "Beta"], 1);
}

/// In an image of a package store, as composefs mounts for OSTree, no time
/// tells of a change, and a renamed file leaves its directory's inode number
/// and size as they were too: every start lists the directories, and writes
/// the cache only when their entries changed.
#[test]
fn finds_updates_in_images_with_every_time_constant() {
    scan::tests::IN_IMAGE.set(true);
    let root = TempDir::new("image");
    let fonts = root.path().join("fonts");
    root.write("fonts/Foo-1.1.ttf", font(&spec("Foo 1.1", "a")));
    root.write("fonts/sub/Bar.ttf", font(&spec("Bar", "a")));
    root.write(
        "etc/fonts.conf",
        conf(&format!("<dir>{}</dir>", fonts.display())),
    );
    let stamped = || {
        for path in ["sub/Bar.ttf", "sub", ""] {
            stamp(fonts.join(path));
        }
    };
    let start = |families: &[&str], read, written| {
        let warm = FontCollection::scan(options(root.path()));
        let faces = warm.faces().iter();
        let found: Vec<_> = faces.filter_map(|face| face.family()).collect();
        assert_eq!(found, families);
        let report = warm.report();
        assert_eq!((report.walk.read, report.cache_written), (read, written));
    };
    stamp(fonts.join("Foo-1.1.ttf"));
    stamped();
    start(&["Foo 1.1", "Bar"], 2, true);
    start(&["Foo 1.1", "Bar"], 0, false);
    fs::remove_file(fonts.join("Foo-1.1.ttf")).unwrap();
    stamp(root.write("fonts/Foo-1.2.ttf", font(&spec("Foo 1.2", "a"))));
    stamped();
    start(&["Foo 1.2", "Bar"], 1, true);
    start(&["Foo 1.2", "Bar"], 0, false);
    // A directory whose files are what they were, one more among them.
    stamp(root.write("fonts/sub/Baz.ttf", font(&spec("Baz", "a"))));
    stamped();
    start(&["Foo 1.2", "Bar", "Baz"], 1, true);
    scan::tests::IN_IMAGE.set(false);
}

/// A font whose read fails for a reason its size and times do not show is
/// tried again by every start, and costs a start from the cache nothing
/// else: the index it leaves alone is not written again.
#[test]
fn retries_a_font_whose_read_fails_without_writing_the_cache() {
    // A regular file of 4.096 bytes by its stat whose reads fail with
    // `EINVAL`, since the loopback interface has no speed.
    let failing = Path::new("/sys/class/net/lo/speed");
    if !failing.is_file() || fs::read(failing).is_ok() {
        eprintln!("not run: {} is absent or readable", failing.display());
        return;
    }
    let root = TempDir::new("failing");
    let link = root.path().join("fonts/b.ttf");
    fs::create_dir(root.path().join("fonts")).unwrap();
    std::os::unix::fs::symlink(failing, &link).unwrap();
    root.write("fonts/a.ttf", font(&spec("Alpha", "a")));
    root.write("fonts/c.ttf", font(&spec("Gamma", "c")));
    root.write(
        "etc/fonts.conf",
        conf(&format!(
            "<dir>{}</dir>",
            root.path().join("fonts").display()
        )),
    );
    let past = SystemTime::now() - Duration::from_secs(60);
    for path in ["fonts/a.ttf", "fonts/c.ttf", "fonts"] {
        let path = fs::File::open(root.path().join(path)).unwrap();
        path.set_modified(past).unwrap();
    }
    let cold = FontCollection::scan(options(root.path()));
    assert_eq!(cold.report().walk.unreadable, 1);
    assert!(cold.report().cache_written);
    for _ in 0..2 {
        let warm = FontCollection::scan(options(root.path()));
        let walk = warm.report().walk;
        assert_eq!((walk.read, walk.reused, walk.unreadable), (0, 2, 1));
        assert!(!warm.report().cache_written);
    }
    // A watcher looks at it again with any change elsewhere.
    let mut watcher = Watcher::new(options(root.path())).unwrap();
    root.write("fonts/sub/d.ttf", font(&spec("Delta", "d")));
    assert!(looks(|| settled(&mut watcher)).1.contains(&link));
    fs::remove_dir_all(root.path().join("fonts/sub")).unwrap();
    // Once its file can be read, the font is there.
    let target = root.write("target.ttf", font(&spec("Beta", "b")));
    fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(target, &link).unwrap();
    fs::File::open(root.path().join("fonts"))
        .and_then(|dir| dir.set_modified(past))
        .unwrap();
    let healed = FontCollection::scan(options(root.path()));
    assert_eq!(healed.family("Beta").len(), 1);
    assert!(healed.report().cache_written);
}

/// Writing the cache removes, of any format, what nothing has written for a
/// month, temporary files that a writer left included, and leaves what is not
/// the cache's.
#[test]
fn writing_the_cache_removes_what_nothing_uses() {
    let root = TempDir::new("abandoned");
    let hours = |hours: u64| SystemTime::now() - Duration::from_secs(3600 * hours);
    let month = 24 * 30;
    let old = [
        ("faetype-7-0-123.tmp", month + 1),
        ("faetype-1-0123456789abcdef.look", month + 1),
        ("faetype-15-0123456789abcdef.basis", month + 1),
    ];
    let kept = [
        ("faetype-99999-1-123.tmp", month - 1),
        ("faetype-5-0123456789abcdef.faces", month - 1),
        ("faces-v13.bin", month + 1),
        (".other.tmp", month + 1),
    ];
    for (name, age) in old.iter().chain(&kept) {
        let path = root.write(&format!("cache/{name}"), "x");
        let file = fs::File::open(path).unwrap();
        file.set_modified(hours(*age)).unwrap();
    }
    let _trust = Trust::new();
    let fonts = [("a.ttf", font(&spec("Alpha", "a")))];
    assert!(collection_of(&root, "", &fonts).report().cache_written);
    let mut left: Vec<_> = fs::read_dir(root.path().join("cache"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    left.sort();
    let mut expected = kept.map(|(name, _)| name.to_owned()).to_vec();
    for kind in [FACES, BASIS, CONFIG] {
        let path = store(&root).place(kind, b"").0;
        expected.push(path.file_name().unwrap().to_str().unwrap().to_owned());
    }
    expected.sort();
    assert_eq!(left, expected);
}

/// The collection of `watcher` once each of its reports is answered with a
/// rescan, which must be so within five.
fn settled(watcher: &mut Watcher) -> Arc<FontCollection> {
    for _ in 0..5 {
        if !watcher.read().unwrap() {
            return Arc::clone(watcher.collection());
        }
        watcher.rescan();
    }
    panic!("the watcher reports without end");
}

/// A scan of `root` from nothing, without a cache.
fn scanned_anew(root: &TempDir) -> FontCollection {
    FontCollection::scan(Options {
        cache: None,
        ..options(root.path())
    })
}

/// What `run` gives, `looked` called after each look its scans take at a
/// path.
fn looking<T>(looked: impl FnMut(&Path) + 'static, run: impl FnOnce() -> T) -> T {
    watch::tests::LOOKED.set(Some(Box::new(looked)));
    let result = run();
    watch::tests::LOOKED.set(None);
    result
}

/// What `run` gives, with the paths its scans look at, in order.
fn looks<T>(run: impl FnOnce() -> T) -> (T, Vec<PathBuf>) {
    let (sender, looks) = std::sync::mpsc::channel();
    let looked = move |path: &Path| sender.send(path.to_owned()).unwrap();
    (looking(looked, run), looks.into_iter().collect())
}

/// A rescan looks at the entries that events named, at what is new below
/// them, and at their directories, and at nothing else.
#[test]
fn watcher_looks_only_at_what_changed() {
    let root = TempDir::new("narrow");
    let names = ["a.ttf", "b.ttf", "one/c.ttf", "two/d.ttf", "two/e.ttf"];
    let fonts = names.map(|name| (name, font(&spec("Alpha", "a"))));
    let mut watcher = watcher_of(&root, "", &fonts);
    let at = |path: &str| root.path().join("fonts").join(path);
    let mut looked = |change: &dyn Fn()| {
        change();
        assert!(watcher.read().unwrap());
        let (_, looks) = looks(|| watcher.rescan());
        assert_eq!(watcher.collection().faces(), scanned_anew(&root).faces());
        looks
    };
    assert_eq!(
        looked(&|| fs::write(at("two/d.ttf"), font(&spec("Beta", "b"))).unwrap()),
        [at("two"), at("two/d.ttf")]
    );
    // The first look at a directory tells that it changed, the second lists it.
    assert_eq!(
        looked(&|| fs::write(at("one/f.ttf"), font(&spec("Gamma", "c"))).unwrap()),
        [at("one"), at("one"), at("one/f.ttf")]
    );
    assert_eq!(
        looked(&|| fs::remove_file(at("b.ttf")).unwrap()),
        [at(""), at("")]
    );
    assert_eq!(
        looked(&|| {
            root.write("fonts/new/deep/g.ttf", font(&spec("Delta", "d")));
        }),
        [
            "",
            "",
            "new",
            "new",
            "new/deep",
            "new/deep",
            "new/deep/g.ttf"
        ]
        .map(at)
    );
    // Nothing changed, nothing to look at.
    let (rescanned, looks) = looks(|| watcher.rescan());
    assert!(rescanned.is_none() && looks.is_empty());
}

/// A font directory in another, where `<selectfont>` rejects it, keeps its place
/// after that one when a rescan looks elsewhere.
#[test]
fn watcher_keeps_the_place_of_a_font_directory_rejected_in_another() {
    let root = TempDir::new("rejected");
    let own = root.path().join("fonts/own").display().to_string();
    let body = format!(
        "<dir>{own}</dir><selectfont><rejectfont><glob>{own}</glob></rejectfont></selectfont>"
    );
    let fonts = ["own/a.ttf", "z/b.ttf"].map(|name| (name, font(&spec("Alpha", "a"))));
    let mut watcher = watcher_of(&root, &body, &fonts);
    root.write("fonts/z/c.ttf", font(&spec("Beta", "b")));
    let collection = settled(&mut watcher);
    assert_eq!(collection.faces().len(), 3);
    assert_eq!(collection.faces(), scanned_anew(&root).faces());
}

/// Files of the configuration are written, made, and removed, one of them
/// behind a link: font directories come and go with them.
#[test]
fn watcher_follows_the_configuration() {
    let root = TempDir::new("watch-configuration");
    let body = "<include ignore_missing=\"yes\">conf.d</include>\
                <include ignore_missing=\"yes\">../elsewhere/more.conf</include>";
    root.write("out/b.ttf", font(&spec("Beta", "b")));
    fs::create_dir_all(root.path().join("etc/conf.d")).unwrap();
    let link = root.path().join("etc/conf.d/60-linked.conf");
    std::os::unix::fs::symlink("../../store/linked.conf", link).unwrap();
    let mut watcher = watcher_of(&root, body, &[("a.ttf", font(&spec("Alpha", "a")))]);
    let dir = conf(&format!("<dir>{}</dir>", root.path().join("out").display()));
    for path in [
        "etc/conf.d/50-out.conf",
        "elsewhere/more.conf",
        "store/linked.conf",
    ] {
        for (written, faces) in [(true, 2), (false, 1)] {
            match written {
                true => drop(root.write(path, &dir)),
                false => fs::remove_file(root.path().join(path)).unwrap(),
            }
            assert!(watcher.read().unwrap(), "{path}");
            assert_eq!(settled(&mut watcher).faces().len(), faces, "{path}");
        }
    }
    root.write("etc/fonts.conf", &dir);
    let collection = settled(&mut watcher);
    let families: Vec<_> = collection.faces().iter().map(FaceRecord::family).collect();
    assert_eq!(families, [Some("Beta")]);
}

/// More events than the kernel queues, the one of a font added among those
/// it drops.
#[test]
fn watcher_looks_at_everything_after_events_were_lost() {
    let root = TempDir::new("overflow");
    let mut watcher = watcher_of(&root, "", &[("a.ttf", font(&spec("Alpha", "a")))]);
    let limit = fs::read_to_string("/proc/sys/fs/inotify/max_queued_events").unwrap();
    // The kernel joins equal events that follow each other.
    let hidden = ["one", "two"].map(|name| root.write(&format!("fonts/.{name}"), "x"));
    for event in 0..limit.trim().parse().unwrap() {
        let mode = fs::metadata(&hidden[0]).unwrap().permissions();
        fs::set_permissions(&hidden[event % 2], mode).unwrap();
    }
    root.write("fonts/sub/b.ttf", font(&spec("Beta", "b")));
    assert_eq!(settled(&mut watcher).family("Beta").len(), 1);
    root.write("fonts/sub/c.ttf", font(&spec("Gamma", "c")));
    assert_eq!(settled(&mut watcher).family("Gamma").len(), 1);
}

/// A font written through a hard link elsewhere, of which its directory's
/// watch does not tell, is found where the caller asks for a look at
/// everything.
#[test]
fn watcher_finds_what_no_event_told_when_distrusted() {
    let root = TempDir::new("distrust");
    let mut watcher = watcher_of(&root, "", &[("a.ttf", font(&spec("Alpha", "a")))]);
    let elsewhere = root.path().join("a.ttf");
    fs::hard_link(root.path().join("fonts/a.ttf"), &elsewhere).unwrap();
    settled(&mut watcher);
    fs::write(&elsewhere, font(&spec("Beta", "b"))).unwrap();
    assert!(!watcher.read().unwrap());
    watcher.distrust();
    assert_eq!(settled(&mut watcher).family("Beta").len(), 1);
}

/// Every kind of change, made after any look of a scan or a rescan, is seen
/// by it or reported: the collection the reports lead to is what a scan from
/// nothing finds.
#[test]
fn watcher_reports_what_changed_since_the_scan_began() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    type Change = fn(&TempDir);
    fn new(root: &TempDir, path: &str) {
        root.write(path, font(&spec("New", "n")));
    }
    /// Makes `out` a font directory by the configuration file at `path`.
    fn configure(root: &TempDir, path: &str) {
        new(root, "out/new.ttf");
        let out = root.path().join("out");
        root.write(path, conf(&format!("<dir>{}</dir>", out.display())));
    }
    fn mode(root: &TempDir, path: &str, mode: u32) {
        let _ = fs::set_permissions(root.path().join(path), fs::Permissions::from_mode(mode));
    }
    let changes: [(&str, Change); 15] = [
        ("a font added", |root| new(root, "fonts/new.ttf")),
        ("a font added below", |root| new(root, "fonts/sub/new.ttf")),
        ("a font removed", |root| {
            fs::remove_file(root.path().join("fonts/a.ttf")).unwrap();
        }),
        ("a font overwritten, its size and time kept", |root| {
            // A change comes a clock tick after what it changes.
            std::thread::sleep(Duration::from_millis(5));
            let path = root.path().join("fonts/sub/b.ttf");
            let before = fs::metadata(&path).unwrap();
            fs::write(&path, font(&spec("Atad", "b"))).unwrap();
            let file = fs::File::open(&path).unwrap();
            file.set_modified(before.modified().unwrap()).unwrap();
            assert_eq!(file.metadata().unwrap().len(), before.len());
        }),
        ("a font made readable", |root| {
            mode(root, "fonts/locked.ttf", 0o644);
        }),
        ("a directory made readable", |root| {
            mode(root, "fonts/locked", 0o755);
        }),
        ("a directory added", |root| {
            new(root, "fonts/new/deep/n.ttf")
        }),
        ("a directory renamed", |root| {
            let fonts = root.path().join("fonts");
            fs::rename(fonts.join("sub"), fonts.join("moved")).unwrap();
        }),
        ("a directory replaced by a link", |root| {
            let sub = root.path().join("fonts/sub");
            new(root, "out/new.ttf");
            fs::rename(&sub, root.path().join("away")).unwrap();
            symlink("../out", sub).unwrap();
        }),
        ("a font directory replaced", |root| {
            let fonts = root.path().join("fonts");
            fs::rename(&fonts, root.path().join("away")).unwrap();
            new(root, "fonts/new.ttf");
        }),
        ("a missing font directory made", |root| {
            new(root, "home/.fonts/deep/n.ttf");
        }),
        ("what a link points to made", |root| {
            new(root, "store/link/n.ttf");
        }),
        ("a configuration file added", |root| {
            configure(root, "etc/conf.d/50-out.conf");
        }),
        ("a configuration file added elsewhere", |root| {
            configure(root, "elsewhere/more.conf");
        }),
        ("the configuration written again", |root| {
            root.write("etc/fonts.conf", conf(""));
        }),
    ];
    let make = |what: &str, change: Change| {
        // The first scan, and then rescans that look at everything and only
        // where something changed.
        for before in [
            None,
            Some("home/.local/share/fonts/m.ttf"),
            Some("fonts/m.ttf"),
        ] {
            for look in 0_usize.. {
                let root = TempDir::new("gap");
                for dir in ["home", "elsewhere"] {
                    fs::create_dir(root.path().join(dir)).unwrap();
                }
                for path in ["b.ttf", "d.ttf"] {
                    root.write(&format!("fonts/locked/{path}"), font(&spec("Locked", "a")));
                }
                let fonts = ["a.ttf", "locked.ttf", "sub/b.ttf", "z/z.ttf"];
                let fonts = fonts.map(|path| (path, font(&spec("Data", "b"))));
                let includes = "<include>conf.d</include><include>../elsewhere/more.conf</include>";
                collection_of(&root, includes, &fonts);
                symlink("../store/link", root.path().join("fonts/link")).unwrap();
                let past = SystemTime::now() - Duration::from_secs(60);
                let dir = fs::File::open(root.path().join("fonts")).unwrap();
                dir.set_modified(past).unwrap();
                // While something is unreadable, every rescan looks at everything.
                if what.ends_with("made readable") {
                    mode(&root, "fonts/locked.ttf", 0);
                    mode(&root, "fonts/locked", 0);
                }
                let root = std::rc::Rc::new(root);
                let left = std::rc::Rc::new(std::cell::Cell::new(look));
                let looked = {
                    let (root, left) = (root.clone(), left.clone());
                    move |_: &Path| {
                        if left.replace(left.get().wrapping_sub(1)) == 0 {
                            change(&root);
                        }
                    }
                };
                let scan = || Watcher::new(options(root.path())).unwrap();
                let mut watcher = match before {
                    None => looking(looked, scan),
                    Some(path) => {
                        let mut watcher = scan();
                        root.write(path, font(&spec("Mu", "m")));
                        assert!(watcher.read().unwrap());
                        looking(looked, || watcher.rescan());
                        watcher
                    }
                };
                let collection = settled(&mut watcher);
                let anew = scanned_anew(&root);
                assert_eq!(
                    collection.faces(),
                    anew.faces(),
                    "{what}, look {look}, {before:?}"
                );
                // So that the test's directory can be removed.
                for locked in ["fonts/locked", "away/locked"] {
                    mode(&root, locked, 0o755);
                }
                // Whenever the change, the watcher is left watching.
                root.write("home/.fonts/last.ttf", font(&spec("Last", "l")));
                let last = settled(&mut watcher).family("Last").len();
                assert_eq!(last, 1, "{what}, look {look}, {before:?}");
                // The scan ended before that look.
                if left.get() < usize::MAX / 2 {
                    break;
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for (what, change) in changes {
            scope.spawn(move || make(what, change));
        }
    });
}

/// Options whose only font directory is `fonts` in `share`, without a cache.
fn options_of(share: PathBuf) -> Options {
    Options {
        environment: Environment {
            data_dirs: vec![share],
            ..Environment::default()
        },
        config: None,
        cache: None,
        language: String::new(),
        map_installed: true,
    }
}

/// Makes `link`, or switches it, to point to `target`, as Nix and others
/// switch a profile: by renaming a new link over it.
fn switch(link: &Path, target: impl AsRef<Path>) {
    let new = link.with_extension("new");
    fs::create_dir_all(link.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(target, &new).unwrap();
    fs::rename(new, link).unwrap();
}

/// A change anywhere on the way to a font is reported: to the font directory
/// `up/share/fonts`, there or not, and to what a link in it points to.
#[test]
fn watcher_reports_changes_on_the_way_to_fonts() {
    /// Makes files in the directory; what `change` returns is held open.
    type Make = fn(&TempDir);
    type Change = fn(&TempDir) -> Option<fs::File>;
    fn at(root: &TempDir, path: &str) -> PathBuf {
        root.path().join(path)
    }
    fn old(root: &TempDir, path: &str) {
        root.write(path, font(&spec("Old", "o")));
    }
    fn new(root: &TempDir, path: &str) -> Option<fs::File> {
        root.write(path, font(&spec("New", "n")));
        None
    }
    let ways: [(&str, Make, Change); 12] = [
        (
            "the font directory, a link, is switched",
            |root| {
                old(root, "store/1/a.ttf");
                new(root, "store/2/a.ttf");
                switch(&at(root, "up/share/fonts"), at(root, "store/1"));
            },
            |root| {
                switch(&at(root, "up/share/fonts"), at(root, "store/2"));
                None
            },
        ),
        (
            "a link above it is switched",
            |root| {
                old(root, "store/1/fonts/a.ttf");
                new(root, "store/2/fonts/a.ttf");
                switch(&at(root, "up/share"), "../store/1");
            },
            |root| {
                switch(&at(root, "up/share"), "../store/2");
                None
            },
        ),
        (
            "a link a link above it goes through is switched",
            |root| {
                old(root, "store/1/fonts/a.ttf");
                new(root, "store/2/fonts/a.ttf");
                switch(&at(root, "store/current"), "1");
                switch(&at(root, "up/share"), "../store/2/../current");
            },
            |root| {
                switch(&at(root, "store/current"), "2");
                None
            },
        ),
        (
            "the directory above it is replaced",
            |root| old(root, "up/share/fonts/a.ttf"),
            |root| {
                fs::rename(at(root, "up/share"), at(root, "up/away")).unwrap();
                new(root, "up/share/fonts/a.ttf")
            },
        ),
        (
            "it is missing, and a higher directory is replaced",
            |root| fs::create_dir_all(at(root, "up/share")).unwrap(),
            |root| {
                fs::rename(at(root, "up"), at(root, "away")).unwrap();
                new(root, "up/share/fonts/a.ttf")
            },
        ),
        (
            "it is empty, and replaced while something holds it open",
            |root| fs::create_dir_all(at(root, "up/share/fonts")).unwrap(),
            |root| {
                let held = fs::File::open(at(root, "up/share/fonts")).unwrap();
                fs::remove_dir(at(root, "up/share/fonts")).unwrap();
                new(root, "up/share/fonts/a.ttf");
                Some(held)
            },
        ),
        (
            "a directory in it is replaced while something holds it open",
            |root| fs::create_dir_all(at(root, "up/share/fonts/sub")).unwrap(),
            |root| {
                let held = fs::File::open(at(root, "up/share/fonts/sub")).unwrap();
                fs::remove_dir(at(root, "up/share/fonts/sub")).unwrap();
                new(root, "up/share/fonts/sub/a.ttf");
                Some(held)
            },
        ),
        (
            "the file of a link in it is written again",
            |root| {
                old(root, "build/a.ttf");
                switch(&at(root, "up/share/fonts/a.ttf"), "../../../build/a.ttf");
            },
            |root| new(root, "build/a.ttf"),
        ),
        (
            "the directory of a link in it is replaced",
            |root| {
                old(root, "build/fonts/a.ttf");
                switch(&at(root, "up/share/fonts/link"), at(root, "build/fonts"));
            },
            |root| {
                fs::rename(at(root, "build"), at(root, "away")).unwrap();
                new(root, "build/fonts/a.ttf")
            },
        ),
        (
            "a link in it goes through one that is switched",
            |root| {
                old(root, "store/1/a.ttf");
                new(root, "store/2/a.ttf");
                switch(&at(root, "store/current"), "1");
                switch(&at(root, "up/share/fonts/link"), at(root, "store/current"));
            },
            |root| {
                switch(&at(root, "store/current"), "2");
                None
            },
        ),
        (
            "what a link in it points to is made",
            |root| switch(&at(root, "up/share/fonts/link"), at(root, "build/fonts")),
            |root| new(root, "build/fonts/a.ttf"),
        ),
        (
            "links in it point to themselves and to each other",
            |root| {
                for (link, target) in [("a", "a"), ("b", "c"), ("c", "b/c"), ("d", "../fonts/d/d")]
                {
                    switch(&at(root, &format!("up/share/fonts/{link}")), target);
                }
            },
            |root| new(root, "up/share/fonts/a.ttf"),
        ),
    ];
    for (what, make, change) in ways {
        let root = TempDir::new("way");
        make(&root);
        let options = options_of(root.path().join("up/share"));
        let mut watcher = Watcher::new(options.clone()).unwrap();
        let collection = settled(&mut watcher);
        assert_eq!(watcher.unwatched(), 0, "{what}");
        assert!(collection.family("New").is_empty(), "{what}");
        // Entries on no way to a font, beside those that are.
        for beside in ["other", "up/other", "up/other.d/fonts"] {
            root.write(beside, "x");
            fs::remove_file(root.path().join(beside)).unwrap();
        }
        assert!(!watcher.read().unwrap(), "{what}");
        let held = change(&root);
        let collection = settled(&mut watcher);
        drop(held);
        assert_eq!(collection.family("New").len(), 1, "{what}");
        assert!(collection.family("Old").is_empty(), "{what}");
        assert_eq!(
            collection.faces(),
            FontCollection::scan(options).faces(),
            "{what}"
        );
    }
}

/// A font directory in one that this process may enter but not list, and so
/// not watch, is removed or renamed.
#[test]
fn watcher_reports_a_font_directory_gone_from_one_it_may_not_list() {
    use std::os::unix::fs::PermissionsExt;
    for renamed in [false, true] {
        let root = TempDir::new("unlisted");
        let share = root.path().join("share");
        let fonts = share.join("fonts");
        fs::create_dir_all(&fonts).unwrap();
        let mode = |mode| fs::set_permissions(&share, fs::Permissions::from_mode(mode)).unwrap();
        mode(0o311);
        let mut watcher = Watcher::new(options_of(share.clone())).unwrap();
        match renamed {
            true => fs::rename(&fonts, root.path().join("away")).unwrap(),
            false => fs::remove_dir(&fonts).unwrap(),
        }
        assert!(watcher.read().unwrap(), "renamed {renamed}");
        mode(0o755);
    }
}

/// A profile is switched to another of as many directories, at a limit of
/// watches that both together go past.
#[test]
fn watcher_drops_old_watches_for_new_ones_at_the_limit() {
    let root = TempDir::new("limit");
    for path in ["1/fonts/a", "1/fonts/b", "2/fonts/c", "2/fonts/d"] {
        root.write(&format!("{path}/a.ttf"), font(&spec("Alpha", "a")));
    }
    switch(&root.path().join("share"), "1");
    let mut watcher = Watcher::new(options_of(root.path().join("share"))).unwrap();
    watch::tests::LIMIT.set(watch::tests::held(&watcher));
    switch(&root.path().join("share"), "2");
    settled(&mut watcher);
    assert_eq!(watcher.unwatched(), 0);
    for (written, dir) in ["2/fonts/c", "2/fonts/d"].iter().enumerate() {
        root.write(&format!("{dir}/b.ttf"), font(&spec("Beta", "b")));
        let found = settled(&mut watcher).family("Beta").len();
        assert_eq!(found, written + 1, "{dir}");
    }
    // Past the limit, what no watch tells of is found with the next report.
    root.write("2/fonts/e/a.ttf", font(&spec("Gamma", "c")));
    settled(&mut watcher);
    assert_eq!(watcher.unwatched(), 1);
    root.write("2/fonts/e/b.ttf", font(&spec("Gamma", "c")));
    root.write("2/fonts/c/b.ttf", font(&spec("Gamma", "c")));
    assert_eq!(settled(&mut watcher).family("Gamma").len(), 3);
    watch::tests::LIMIT.set(usize::MAX);
}

/// A link in a font directory is switched from a directory to one file in it
/// and on to another: the directory stays watched, for that file alone.
#[test]
fn watcher_forgets_where_ways_led_before() {
    let root = TempDir::new("forgotten");
    let write = |name: &str| {
        root.write(&format!("out/{name}.ttf"), font(&spec("Alpha", "a")));
    };
    ["a", "b", "c"].into_iter().for_each(write);
    let link = root.path().join("share/fonts/link");
    switch(&link, "../../out");
    let mut watcher = Watcher::new(options_of(root.path().join("share"))).unwrap();
    for (target, reports) in [
        ("../../out", ["a", "b", "c"].as_slice()),
        ("../../out/a.ttf", &["a"]),
        ("../../out/b.ttf", &["b"]),
    ] {
        switch(&link, target);
        settled(&mut watcher);
        for name in ["a", "b", "c"] {
            write(name);
            let reported = watcher.read().unwrap();
            assert_eq!(reported, reports.contains(&name), "{target}: {name}");
            settled(&mut watcher);
        }
    }
}

/// Links whose texts go to and fro between two directories, each in its own
/// way: a scan goes once from any directory on them to the next.
#[test]
fn watcher_looks_at_each_directory_of_the_ways_once() {
    let root = TempDir::new("to-and-fro");
    let outs = ["one", "two"].map(|dir| root.path().join(dir));
    for out in &outs {
        fs::create_dir(out).unwrap();
        fs::write(out.join("a.ttf"), font(&spec("Alpha", "a"))).unwrap();
    }
    let fonts = root.path().join("share/fonts");
    for dir in ["share/fonts/a", "share/fonts/b"] {
        fs::create_dir_all(root.path().join(dir)).unwrap();
    }
    for link in 0..64 {
        let steps = (0..600).map(|step| ["a/../", "b/../"][link >> (step % 6) & 1]);
        let out = ["../../one/a.ttf", "../../two/a.ttf"][link % 2];
        let target = steps.collect::<String>() + out;
        std::os::unix::fs::symlink(target, fonts.join(format!("{link}.ttf"))).unwrap();
    }
    let scan = || Watcher::new(options_of(root.path().join("share")));
    let (watcher, looks) = looks(scan);
    let mut watcher = watcher.unwrap();
    assert_eq!(watcher.collection().faces().len(), 64);
    // Two of the walk, of which one lists, and one of the ways.
    for path in &looks {
        let times = looks.iter().filter(|look| *look == path).count();
        assert!(times <= 3, "{} {times}", path.display());
    }
    for (written, out) in outs.iter().enumerate() {
        fs::write(out.join("a.ttf"), font(&spec("Beta", "b"))).unwrap();
        let found = settled(&mut watcher).family("Beta").len();
        assert_eq!(found, 32 * (written + 1));
    }
}

/// While another thread changes font directories at random, a caller that
/// answers every report with a rescan, soon or later, ends with what a scan
/// from nothing finds.
#[test]
fn watcher_misses_nothing_whatever_the_order_of_events() {
    for seed in 1..=8 {
        let root = TempDir::new("order");
        let mut watcher = changing(&root);
        let last = std::thread::scope(|scope| {
            let changes = scope.spawn(|| {
                let mut random = Random(seed);
                for step in 0..300 {
                    change_at_random(&root, &mut random);
                    if step % 8 == 0 {
                        std::thread::sleep(Duration::from_micros(random.next() % 2000));
                    }
                }
            });
            let mut random = Random(seed << 32 | 1);
            loop {
                let ended = changes.is_finished();
                if watcher.read().unwrap() {
                    // More may come before it, and be read or not.
                    std::thread::sleep(Duration::from_micros(random.next() % 500));
                    if random.below(2) == 0 {
                        watcher.read().unwrap();
                    }
                    watcher.rescan();
                } else if ended {
                    break watcher.collection();
                }
            }
        });
        assert_eq!(last.faces(), scanned_anew(&root).faces(), "seed {seed}");
    }
}

/// Of changes made one at a time at random, each is reported by itself, with
/// no later one to make up for it, and the reports end.
#[test]
fn watcher_reports_each_change_by_itself() {
    for seed in 1..=8 {
        let root = TempDir::new("each");
        let mut watcher = changing(&root);
        let mut random = Random(seed);
        for step in 0..150 {
            change_at_random(&root, &mut random);
            let collection = settled(&mut watcher);
            let anew = scanned_anew(&root);
            assert_eq!(collection.faces(), anew.faces(), "seed {seed}, step {step}");
        }
    }
}

/// A watcher of a font directory in `root` and of a configuration that
/// [`change_at_random`] adds to.
fn changing(root: &TempDir) -> Watcher {
    fs::create_dir(root.path().join("home")).unwrap();
    let body = "<include ignore_missing=\"yes\">conf.d</include>";
    watcher_of(root, body, &[("a.ttf", font(&spec("Alpha", "a")))])
}

/// Makes one of the changes a watcher reports under `root`: a font added,
/// overwritten, moved in, or made unreadable or readable, a link to a file
/// or a directory made or switched, or a file, a link, or a whole directory
/// removed or renamed, in or among three font directories, and two others
/// that links in those point to, or a configuration file written or removed
/// that makes one of these a font directory too.
fn change_at_random(root: &TempDir, random: &mut Random) {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let roots = [
        "fonts",
        "home/.fonts",
        "home/.local/share/fonts",
        "out/a",
        "out/b",
    ];
    let directories = ["", "/one", "/two", "/one/deep", "/link"];
    let mut directory = || format!("{}{}", roots[random.below(5)], directories[random.below(5)]);
    let (dir, other) = (directory(), directory());
    let name = ["a.ttf", "b.ttf", "c.ttf"][random.below(3)];
    let families = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"];
    let data = font(&spec(families[random.below(5)], "a"));
    let (dir, other) = (root.path().join(dir), root.path().join(other));
    let target = ["out/a", "out/b", "out/a/one", "out/a/a.ttf", "out/b/b.ttf"][random.below(5)];
    // Each fails where what it needs is absent, as is its business.
    let _ = match random.below(12) {
        0..3 => fs::create_dir_all(&dir).and_then(|()| fs::write(dir.join(name), data)),
        3 => fs::remove_file(dir.join(name)),
        4 => fs::rename(dir.join(name), other.join("moved.ttf")),
        5 => fs::rename(&dir, &other),
        6 => {
            let outside = root.write("outside.ttf", data);
            fs::rename(outside, dir.join(name))
        }
        7 => fs::remove_dir_all(&dir),
        8 => {
            let _ = fs::remove_file(dir.join("link"));
            symlink(root.path().join(target), dir.join("link"))
        }
        9 => fs::remove_file(dir.join("link")),
        10 => {
            let (path, written) = (root.path().join("etc/conf.d"), random.below(3) > 0);
            let file = path.join(["1.conf", "2.conf"][random.below(2)]);
            let body = conf(&format!(
                "<dir>{}</dir>",
                root.path().join(target).display()
            ));
            match written {
                true => fs::create_dir_all(path).and_then(|()| fs::write(file, body)),
                false => fs::remove_file(file),
            }
        }
        _ => {
            let mode = fs::Permissions::from_mode([0o000, 0o644][random.below(2)]);
            fs::set_permissions(dir.join(name), mode)
        }
    };
}

/// Fonts for the tests of the cache: a family of two weights, a variable face
/// with colour, a script's own, and one that no chain has.
fn cache_fonts() -> Vec<(&'static str, Vec<u8>)> {
    let bold = Spec {
        weight: 700,
        selection: 0x20,
        ..spec("Alpha", "ab")
    };
    let variable = Spec {
        axes: vec![(b"wght", 100.0, 400.0, 900.0)],
        colr: true,
        ..spec("Vary", "a☂")
    };
    let arabic = Spec {
        scripts: vec![b"arab", b"latn"],
        ..spec("Arabic", "aب")
    };
    vec![
        ("0.ttf", font(&spec("Alpha", "ab"))),
        ("1.ttf", font(&bold)),
        ("2.ttf", font(&variable)),
        ("3.ttf", font(&arabic)),
        ("sub/4.ttf", font(&spec("Noto Sans CJK JP", "a日"))),
        ("sub/5.ttf", font(&spec("Rare", "☃"))),
    ]
}

/// A configuration that adds the families of [`cache_fonts`] but Rare to every
/// query, and has Alpha drawn with full hinting.
const CACHE_CONF: &str = "<match><edit name=\"family\" mode=\"append_last\">
    <string>sans-serif</string></edit></match><alias><family>sans-serif</family><prefer>
    <family>Vary</family><family>Arabic</family><family>Noto Sans CJK JP</family>
    </prefer></alias><match target=\"font\"><test name=\"family\"><string>Alpha</string></test>
    <edit name=\"hintstyle\"><const>hintfull</const></edit></match>";

/// Everything a program asks a collection for `query`, without what only the
/// list can tell: matches, chains, and the faces of clusters.
fn answers(collection: &FontCollection, query: &Query) -> Vec<String> {
    let shown = |found: &Match| {
        let name = found.path.file_name().unwrap();
        let (weight, slope, rendering) = (found.weight, found.slope, found.rendering);
        let variations = &found.variations;
        format!("{name:?} {weight} {slope:?} {variations:?} {rendering:?}")
    };
    let mut out: Vec<String> = collection.match_face(query).iter().map(shown).collect();
    for (script, language, emoji, cluster) in [
        (Script::Latin, "", false, "a"),
        (Script::Arabic, "ar", false, "ب"),
        (Script::Han, "ja", false, "日"),
        (Script::Han, "ko", false, "日"),
        (Script::Han, "", false, "日"),
        (Script::Common, "", true, "☂"),
    ] {
        let steps = collection.fallback_chain(query, script, language, emoji);
        for step in &steps {
            out.push(format!("{:?}", step.iter().map(shown).collect::<Vec<_>>()));
        }
        let found = collection.fallback(query, cluster, script, language, emoji);
        out.push(shown(&found.unwrap()));
        let chain = collection.chain(query, &[], script, language, emoji);
        for late in chain.faces.iter().chain(&chain.emoji) {
            out.push(format!("{} {}", late.colour, late.get().is_some()));
        }
    }
    out
}

/// Whether `collection` has read or made the list of every face.
fn listed(collection: &FontCollection) -> bool {
    collection.list.get().is_some()
}

/// A start whose cache holds gives what a scan gives, and looks at no list until
/// it is asked what no look tells.
#[test]
fn answers_from_the_cache_as_from_a_scan() {
    let _trust = Trust::new();
    let root = TempDir::new("looks");
    let scanned = collection_of(&root, CACHE_CONF, &cache_fonts());
    assert_eq!(scanned.report().cache, CacheState::Missing);
    let queries = [
        Query::family("Alpha"),
        Query::family("sans-serif"),
        Query {
            weight: 650.0,
            size: Some(9.0),
            slope: Slope::Oblique(-10.0),
            ..Query::family("Nothing")
        },
    ];
    let expected = queries.each_ref().map(|query| answers(&scanned, query));
    let start = || FontCollection::scan(options(root.path()));
    let held = start();
    assert_eq!(held.report().cache, CacheState::Held);
    assert_eq!(held.report().walk, WalkStats::default());
    assert_eq!(
        queries.each_ref().map(|query| answers(&held, query)),
        expected
    );
    assert!(!listed(&held));
    // What no face of the chain covers, a query that is new, and the list itself
    // need the list, which the cache has.
    let snowman = held
        .beyond(&queries[0], &[], "☃", Script::Common, "", false)
        .unwrap();
    let rare = scanned
        .beyond(&queries[0], &[], "☃", Script::Common, "", false)
        .unwrap();
    assert_eq!(snowman.glyph('☃'), rare.glyph('☃'));
    assert!(listed(&held));
    let new = Query::family("Vary");
    assert_eq!(answers(&start(), &new), answers(&scanned, &new));
    let held = start();
    assert_eq!(held.faces(), scanned.faces());
    assert_eq!(held.roots(), scanned.roots());
    assert_eq!(held.config(), scanned.config());
    // A rescan finds it as it was.
    assert!(start().rescan().is_none());
    // The cache tells nothing of the cluster that no chain covers.
    for entry in fs::read_dir(root.path().join("cache")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().unwrap() == "look" {
            let look = String::from_utf8_lossy(&fs::read(path).unwrap()).into_owned();
            assert!(!look.contains("5.ttf"));
        }
    }
}

/// Matching makes looks as long as the next start finds them, and past those
/// chooses the same face without one.
#[test]
fn matches_the_same_with_a_look_and_without() {
    let _trust = Trust::new();
    let root = TempDir::new("matches");
    let looking = collection_of(&root, CACHE_CONF, &cache_fonts());
    let options = Options {
        cache: None,
        ..options(root.path())
    };
    let alone = FontCollection::scan(options);
    let shown = |found: Match| {
        let (weight, slope, rendering) = (found.weight, found.slope, found.rendering);
        format!(
            "{:?} {weight} {slope:?} {:?} {rendering:?}",
            found.path, found.variations
        )
    };
    let families = ["Alpha", "sans-serif", "Vary", "Nothing"];
    for number in 0..chains::WRITTEN + 8 {
        let query = Query {
            weight: 100.0 + 20.0 * number as f32,
            ..Query::family(families[number % families.len()])
        };
        let [found, expected] = [&looking, &alone].map(|own| own.match_face(&query).map(shown));
        assert_eq!(found, expected, "{query:?}");
    }
    let files = fs::read_dir(root.path().join("cache")).unwrap().flatten();
    let looks = files.filter(|file| file.path().extension().unwrap() == "look");
    assert_eq!(looks.count(), chains::WRITTEN);
}

/// A watcher that starts from the cache watches nothing yet, and so has its
/// caller, who waits for the descriptor, rescan at once.
#[test]
fn a_watcher_that_starts_from_the_cache_is_due_at_once() {
    use std::io::Read;
    use std::os::fd::AsFd;
    let _trust = Trust::new();
    let root = TempDir::new("due");
    collection_of(&root, CACHE_CONF, &cache_fonts());
    let mut watcher = Watcher::new(options(root.path())).unwrap();
    assert_eq!(watcher.collection().report().cache, CacheState::Held);
    let descriptor = watcher.as_fd().try_clone_to_owned().unwrap();
    assert!(fs::File::from(descriptor).read(&mut [0; 64]).unwrap() > 0);
    assert!(watcher.read().unwrap());
    // Nothing changed since the cache was written, and now it is watched.
    assert!(watcher.rescan().is_none());
    assert!(!watcher.read().unwrap());
    root.write("fonts/new.ttf", font(&spec("New", "n")));
    assert!(watcher.read().unwrap());
    assert_eq!(watcher.rescan().unwrap().family("New").len(), 1);
}

/// The time does not come into it, only that something is no more as it was:
/// each change alone makes the next start look at everything, and find it.
#[test]
fn looks_again_when_anything_changed() {
    type Change = fn(&TempDir);
    /// Writes a font in place, its times but that of its status as they were.
    fn overwrite(root: &TempDir, path: &str, spec: &Spec) {
        let path = root.path().join(path);
        let modified = fs::metadata(&path).unwrap().modified().unwrap();
        fs::write(&path, font(spec)).unwrap();
        fs::File::open(&path)
            .unwrap()
            .set_modified(modified)
            .unwrap();
    }
    fn write_later(root: &TempDir, path: &str, body: &str) {
        root.write(path, conf(body));
    }
    let changes: [(&str, Change); 12] = [
        ("a font added", |root| {
            root.write("fonts/9.ttf", font(&spec("New", "n")));
        }),
        ("a font added below", |root| {
            root.write("fonts/sub/9.ttf", font(&spec("New", "n")));
        }),
        ("a font removed", |root| {
            fs::remove_file(root.path().join("fonts/0.ttf")).unwrap();
        }),
        ("a font that a look uses overwritten", |root| {
            overwrite(root, "fonts/0.ttf", &spec("Omega", "ab"));
        }),
        ("a font that no look uses overwritten", |root| {
            overwrite(root, "fonts/sub/5.ttf", &spec("Raro", "☃"));
        }),
        ("a font behind a link overwritten", |root| {
            overwrite(root, "elsewhere/l.ttf", &spec("Lonk", "l"));
        }),
        ("a link led elsewhere", |root| {
            let link = root.path().join("fonts/l.ttf");
            fs::remove_file(&link).unwrap();
            std::os::unix::fs::symlink("0.ttf", &link).unwrap();
        }),
        ("the configuration written", |root| {
            write_later(root, "etc/fonts.conf", "<dir>/nowhere</dir>");
        }),
        ("a file of the configuration written", |root| {
            write_later(root, "etc/conf.d/10-a.conf", "<dir>/nowhere</dir>");
        }),
        ("a file added to the configuration", |root| {
            write_later(root, "etc/conf.d/20-b.conf", "<dir>/nowhere</dir>");
        }),
        (
            "a file made that the configuration was to include",
            |root| {
                write_later(root, "etc/local.conf", "<dir>/nowhere</dir>");
            },
        ),
        ("a font directory made", |root| {
            root.write("home/.fonts/9.ttf", font(&spec("New", "n")));
        }),
    ];
    for (what, change) in changes {
        let trust = Trust::new();
        let root = TempDir::new("changes");
        root.write("elsewhere/l.ttf", font(&spec("Link", "l")));
        fs::create_dir(root.path().join("fonts")).unwrap();
        let link = root.path().join("fonts/l.ttf");
        std::os::unix::fs::symlink("../elsewhere/l.ttf", link).unwrap();
        root.write("etc/conf.d/10-a.conf", conf(""));
        let body = format!(
            "{CACHE_CONF}<include>conf.d</include>
             <include ignore_missing=\"yes\">local.conf</include>"
        );
        let first = collection_of(&root, &body, &cache_fonts());
        let query = Query::family("Alpha");
        first.match_face(&query).unwrap();
        let start = || FontCollection::scan(options(root.path()));
        let held = start();
        assert_eq!(held.report().cache, CacheState::Held, "{what}");
        // Past the clock's tick, which the status-change times go by.
        std::thread::sleep(Duration::from_millis(20));
        change(&root);
        let changed = start();
        assert_eq!(changed.report().cache, CacheState::Loaded, "{what}");
        let _ = fs::remove_dir_all(root.path().join("cache"));
        let anew = start();
        assert_eq!(changed.faces(), anew.faces(), "{what}");
        assert_eq!(changed.config(), anew.config(), "{what}");
        let faces = |of: &FontCollection| of.match_face(&query).map(|found| found.path);
        assert_eq!(faces(&changed), faces(&anew), "{what}");
        // A collection that came from the cache sees it as well.
        let rescanned = held.rescan().unwrap();
        assert_eq!(rescanned.faces(), anew.faces(), "{what}");
        drop(trust);
    }
}

/// A font that is no more as the cache has it, which the basis did not tell, as
/// one written over in place under `/usr/share`, is looked at anew; by who had
/// read the list before, once it scans again.
#[test]
fn reads_a_font_anew_that_changed_behind_the_basis() {
    let _trust = Trust::new();
    let root = TempDir::new("behind");
    let query = Query::family("Alpha");
    collection_of(&root, CACHE_CONF, &cache_fonts()).match_face(&query);
    let start = || FontCollection::scan(options(root.path()));
    for (chars, listed_before) in [("abc", false), ("abcd", true)] {
        age(&root.path().join("fonts"));
        start().match_face(&query).unwrap();
        let mut held = start();
        assert_eq!(held.report().cache, CacheState::Held);
        if listed_before {
            assert_eq!(held.family("Alpha").len(), 2);
        }
        let looks = || {
            let files = fs::read_dir(root.path().join("cache")).unwrap();
            let files = files.map(|file| fs::read(file.unwrap().path()).unwrap());
            files.collect::<Vec<_>>()
        };
        let before = looks();
        root.write("fonts/0.ttf", font(&spec("Alpha", chars)));
        if listed_before {
            // Nor does the look without it go to the cache.
            let found = held.match_face(&query).unwrap();
            assert!(found.path.ends_with("1.ttf"));
            assert_eq!(looks(), before);
            held = held.rescan().unwrap();
        }
        let found = held.match_face(&query).unwrap();
        assert!(found.path.ends_with("0.ttf"));
        let last = chars.chars().last().unwrap();
        assert_eq!(found.face.glyph(last), Some(chars.len() as u16));
    }
}

/// A basis from the future, as after the clock went back, or more than a day old
/// holds no more.
#[test]
fn trusts_a_basis_for_a_day() {
    let _trust = Trust::new();
    let root = TempDir::new("day");
    collection_of(&root, CACHE_CONF, &cache_fonts());
    let path = store(&root).place(BASIS, b"").0;
    let now = SystemTime::now();
    let hour = Duration::from_secs(3600);
    let made = |time| {
        let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_modified(time).unwrap();
        FontCollection::scan(options(root.path()))
    };
    let state = |time| made(time).report().cache;
    assert_eq!(state(now - 23 * hour), CacheState::Held);
    for time in [now - 25 * hour, now + hour] {
        assert_eq!(state(time), CacheState::Loaded);
        // That start wrote it anew.
        assert!(fs::metadata(&path).unwrap().modified().unwrap() >= now - hour);
        let next = FontCollection::scan(options(root.path()));
        assert_eq!(next.report().cache, CacheState::Held);
    }
}

/// Without the certainty that a later change would show there is no basis, and
/// every start looks.
#[test]
fn leaves_no_basis_that_could_hide_a_change() {
    let root = TempDir::new("hidden");
    let path = || store(&root).place(BASIS, b"").0;
    // Written just now, by the clock.
    basis::tests::LATER.set(0);
    let scanned = collection_of(&root, "", &cache_fonts());
    scanned.match_face(&Query::family("Alpha")).unwrap();
    assert!(!path().exists());
    let _trust = Trust::new();
    let looks = |body: &str| {
        root.write("etc/fonts.conf", conf(body));
        FontCollection::scan(options(root.path()));
        path().exists()
    };
    let dir = root.path().join("fonts");
    assert!(looks(&format!("<dir>{}</dir>", dir.display())));
    // A directory that depends on where the program runs.
    fs::remove_file(path()).unwrap();
    assert!(!looks("<dir>fonts</dir>"));
}

/// Damaged at random, with their checksums made right, the basis and a look are
/// refused or give faces that load, and never panic; and what a look names is
/// opened only where it is a regular file.
#[test]
fn a_hostile_cache_gives_no_worse_than_other_fonts() {
    let _trust = Trust::new();
    let root = TempDir::new("hostile-look");
    let query = Query::family("Alpha");
    let scanned = collection_of(&root, CACHE_CONF, &cache_fonts());
    let expected = answers(&scanned, &query);
    let start = || FontCollection::scan(options(root.path()));
    let find = |kind: &str| {
        let entries = fs::read_dir(root.path().join("cache")).unwrap();
        let mut paths = entries.map(|entry| entry.unwrap().path());
        paths
            .find(|path| path.extension().unwrap() == kind)
            .unwrap()
    };
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for kind in ["look", "basis", "config"] {
        let path = find(kind);
        let good = fs::read(&path).unwrap();
        for round in 0..400 {
            let mut bad = good.clone();
            if round % 8 == 0 {
                bad.truncate(store::HEADER + random.below(good.len() - store::HEADER));
            } else {
                for _ in 0..1 + random.below(4) {
                    let at = store::HEADER + random.below(good.len() - store::HEADER);
                    bad[at] = [0, 1, 0x7f, 0xff, random.below(256) as u8][random.below(5)];
                }
            }
            let (length, sum) = (bad.len() - store::HEADER, checksum(&bad[store::HEADER..]));
            bad[8..16].copy_from_slice(&(length as u64).to_le_bytes());
            bad[16..24].copy_from_slice(&sum.to_le_bytes());
            fs::write(&path, &bad).unwrap();
            let held = start();
            for script in [Script::Latin, Script::Han, Script::Arabic] {
                held.chain(&query, &[], script, "", false).first();
            }
            held.match_face(&query);
            fs::write(&path, &good).unwrap();
        }
    }
    assert_eq!(answers(&start(), &query), expected);
    // In place of the font: a pipe, which would block, a device, and a directory.
    let font = root.path().join("fonts/0.ttf");
    let pipe = root.path().join("pipe");
    let made = std::process::Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    for other in [pipe.as_path(), Path::new("/dev/zero"), root.path()] {
        assert!(store::open(other).is_err());
        age(&root.path().join("fonts"));
        start().match_face(&query).unwrap();
        let held = start();
        assert_eq!(held.report().cache, CacheState::Held);
        let bytes = fs::read(&font).unwrap();
        fs::remove_file(&font).unwrap();
        std::os::unix::fs::symlink(other, &font).unwrap();
        let found = held.match_face(&query).unwrap();
        assert!(found.path.ends_with("1.ttf"));
        fs::remove_file(&font).unwrap();
        fs::write(&font, bytes).unwrap();
        assert_eq!(answers(&start(), &query), expected);
    }
}

/// A child of the test below, which scans the root that `FAETYPE_TEST_FULL`
/// names and asks for a new query; without, it does nothing.
#[test]
fn full_disk_process() {
    let Some(root) = std::env::var_os("FAETYPE_TEST_FULL") else {
        return;
    };
    let _trust = Trust::new();
    let collection = FontCollection::scan(options(Path::new(&root)));
    let report = collection.report();
    assert!(!report.cache_written && report.cache_error.is_some());
    assert!(collection.match_face(&Query::family("Vary")).is_some());
}

/// Where nothing can be written, for want of space, of a home, or of permission,
/// each start looks and finds the same, and no part of a file stays.
#[test]
fn starts_without_a_cache_it_can_write() {
    use std::os::unix::fs::PermissionsExt;
    let _trust = Trust::new();
    let root = TempDir::new("unwritten");
    let scanned = collection_of(&root, CACHE_CONF, &cache_fonts());
    let expected = answers(&scanned, &Query::family("Alpha"));
    let cache = root.path().join("cache");
    fs::remove_dir_all(&cache).unwrap();
    // A write that fails past the first kilobyte, as on a full disk.
    let output = std::process::Command::new("sh")
        .args(["-c", "trap '' XFSZ; ulimit -f 1; exec \"$0\" \"$@\""])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", "discovery::tests::full_disk_process"])
        .args(["--test-threads=1", "--quiet"])
        .env("FAETYPE_TEST_FULL", root.path())
        .output()
        .unwrap();
    let told = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && told.contains("1 passed"),
        "{told}"
    );
    let left: Vec<_> = fs::read_dir(&cache).unwrap().collect();
    assert!(left.is_empty(), "{left:?}");
    fs::set_permissions(&cache, fs::Permissions::from_mode(0o555)).unwrap();
    let nowhere = Path::new("/proc/faetype");
    for (cache, state) in [
        (None, CacheState::Disabled),
        (Some(nowhere), CacheState::Missing),
        (Some(cache.as_path()), CacheState::Missing),
    ] {
        let options = Options {
            cache: cache.map(Path::to_owned),
            ..options(root.path())
        };
        let collection = FontCollection::scan(options);
        let report = collection.report();
        assert_eq!(report.cache, state);
        assert_eq!(
            report.cache_error.is_some(),
            !report.cache_written && cache.is_some()
        );
        assert_eq!(answers(&collection, &Query::family("Alpha")), expected);
    }
    fs::set_permissions(&cache, fs::Permissions::from_mode(0o755)).unwrap();
}

/// What a trusted program reads is the superuser's alone, whatever its
/// environment says.
#[test]
fn system_options_read_nothing_of_the_user_s() {
    let options = Options::system();
    let environment = &options.environment;
    let homes = [&environment.home, &environment.data_home];
    assert!(
        homes
            .into_iter()
            .chain([&environment.config_home])
            .all(Option::is_none)
    );
    let directories = environment.font_directories();
    let share = ["/usr/local/share/fonts", "/usr/share/fonts"];
    assert_eq!(directories, share.map(PathBuf::from));
    assert_eq!(options.cache, Some(PathBuf::from("/var/cache/faetype")));
    // Its files have other names than those of the user's programs.
    let key = |options: &Options| Store::new(options).unwrap().place(BASIS, b"").0;
    let user = Options {
        cache: options.cache.clone(),
        environment: self::environment(Path::new("/home/user")),
        ..options.clone()
    };
    assert_ne!(key(&options), key(&user));
}

/// Crafted looks, bases, and indexes with oversized files, invalid flags,
/// unsorted lists, or trailing bytes are rejected; cleaning never blocks on a
/// pipe and keeps the store's own index and basis past the file cap.
#[test]
fn rejects_crafted_look_basis_and_clean_edge_cases() {
    use std::os::unix::ffi::OsStrExt;
    let _trust = Trust::new();
    let root = TempDir::new("crafted-cache");
    let scanned = collection_of(&root, CACHE_CONF, &cache_fonts());
    let font_path = root.path().join("fonts/0.ttf");
    let meta = fs::metadata(&font_path).unwrap();
    let files = Files::new(false);
    let build_look = |size: u64, axes: u8, scripts: &[[u8; 4]], list_len: usize, extra: &[u8]| {
        let mut out = store::Writer::default();
        out.u64(42);
        out.u32(1);
        out.bytes(font_path.as_os_str().as_bytes());
        out.u64(size);
        out.i64(scan::mtime(&meta));
        out.u32(0);
        for value in [400.0_f32, 100.0, 0.0] {
            out.f32(value);
        }
        out.u8(0);
        out.u8(axes);
        out.u8(0);
        out.u8(0);
        out.u32(scripts.len() as u32);
        scripts.iter().for_each(|tag| out.0.extend_from_slice(tag));
        for at in 0..=look::MATCHED {
            let count = if at == 0 { list_len } else { 0 };
            out.u32(count as u32);
            (0..count).for_each(|_| out.u16(0));
        }
        out.0.extend_from_slice(extra);
        look::Look::read(&out.0, 42, &files)
    };
    assert!(build_look(meta.len(), 0, &[*b"arab", *b"latn"], 1, b"").is_ok());
    assert_eq!(
        build_look(meta.len(), 0, &[*b"arab"], 1, b"x").err(),
        Some(Corrupt("trailing bytes"))
    );
    assert_eq!(
        build_look(MAX_FILE + 1, 0, &[], 1, b"").err(),
        Some(Corrupt("size"))
    );
    assert_eq!(
        build_look(meta.len(), 0x80, &[], 1, b"").err(),
        Some(Corrupt("pick"))
    );
    for bad in [[*b"latn", *b"arab"], [*b"latn", *b"latn"]] {
        assert_eq!(
            build_look(meta.len(), 0, &bad, 1, b"").err(),
            Some(Corrupt("scripts"))
        );
    }
    assert_eq!(
        build_look(meta.len(), 0, &[], 5000, b"").err(),
        Some(Corrupt("count"))
    );

    // An index with faces in a file past `MAX_FILE` is rejected.
    let index = &scanned.list().index;
    let mut encoded = cache::encode(index).unwrap();
    // Locate the first file entry's size (right after directories, text, data,
    // file count, and the first file's 4-byte path length).
    let mut reader = store::Reader::new(&encoded);
    let dirs = reader.u32().unwrap();
    for _ in 0..dirs {
        let _ = reader.bytes().unwrap();
        let _ = reader.u64().unwrap();
        let _ = (reader.i64().unwrap(), reader.i64().unwrap());
        let _ = reader.u8().unwrap();
        let _ = reader.u32().unwrap();
        let entries = reader.u32().unwrap() as usize;
        let _ = reader.bytes().unwrap();
        let _ = reader.take(3 * entries).unwrap();
    }
    let _ = (reader.bytes().unwrap(), reader.bytes().unwrap());
    let cov_count = reader.u32().unwrap() as usize;
    let _ = reader.take(4 * cov_count).unwrap();
    let _ = (reader.u32().unwrap(), reader.u32().unwrap());
    let size_at = encoded.len() - reader.left();
    encoded[size_at..size_at + 8].copy_from_slice(&(MAX_FILE + 1).to_le_bytes());
    assert_eq!(cache::decode(&encoded).err(), Some(Corrupt("size")));

    // A basis whose rejected face list is unsorted or out of range is rejected.
    let store = store(&root);
    for rejected in [&[2_u32, 1][..], &[1, 1], &[scan::MAX_INDEX_FACES as u32]] {
        let mut body = store::Writer::default();
        body.u64(0);
        body.u64(0);
        body.u32(rejected.len() as u32);
        rejected.iter().for_each(|&face| body.u32(face));
        store.write(BASIS, b"", &body.0).unwrap();
        assert!(Basis::read(&store).is_none(), "{rejected:?}");
    }

    // `Store::clean` keeps its own index and basis past the file cap and does
    // not block when a pipe stands in place of its index.
    let clean_dir = TempDir::new("clean-cap");
    let clean_store = Store::new(&Options {
        cache: Some(clean_dir.path().to_owned()),
        ..options(root.path())
    })
    .unwrap();
    let index_path = clean_store.place(FACES, b"").0;
    let basis_path = clean_store.place(BASIS, b"").0;
    clean_store.write(FACES, b"", b"i").unwrap();
    clean_store.write(BASIS, b"", b"b").unwrap();
    for n in 0..1100 {
        fs::write(clean_dir.path().join(format!("faetype-old-{n}.look")), b"").unwrap();
    }
    clean_store.clean();
    assert!(index_path.exists());
    assert!(basis_path.exists());
    let remaining = fs::read_dir(clean_dir.path()).unwrap().count();
    assert!(remaining <= 1026, "left {remaining}");
    fs::remove_file(&index_path).unwrap();
    let made = std::process::Command::new("mkfifo")
        .arg(&index_path)
        .status();
    assert!(made.unwrap().success());
    clean_store.clean();
}

/// Restores `scan::tests::MANAGED_PREFIX` on drop.
struct ManagedPrefix;

impl ManagedPrefix {
    fn set(path: &Path) -> ManagedPrefix {
        let canonical = fs::canonicalize(path).unwrap();
        scan::tests::MANAGED_PREFIX.with_borrow_mut(|slot| *slot = Some(canonical));
        ManagedPrefix
    }
}

impl Drop for ManagedPrefix {
    fn drop(&mut self) {
        scan::tests::MANAGED_PREFIX.with_borrow_mut(|slot| *slot = None);
    }
}

/// Restores `watch::tests::LOOKED` on drop.
struct LookedGuard;

impl Drop for LookedGuard {
    fn drop(&mut self) {
        watch::tests::LOOKED.with_borrow_mut(|slot| *slot = None);
    }
}

#[test]
fn collection_ids_are_monotonic_and_unique() {
    let root = TempDir::new("collection-ids");
    let first = collection_of(&root, "", &[("a.ttf", font(&spec("Alpha", "a")))]);
    let id1 = first.id();
    drop(first);
    let second = FontCollection::scan(options(root.path()));
    let id2 = second.id();
    assert!(id2 > id1, "expected {id2} > {id1}");
    root.write("fonts/b.ttf", font(&spec("Beta", "b")));
    let third = second.rescan().unwrap();
    let id3 = third.id();
    assert!(id3 > id2, "expected {id3} > {id2}");
}

#[test]
fn families_returns_sorted_deduped_cached_display_names() {
    // Empty collection returns `&[]` and caches the same slice pointer.
    let empty_root = TempDir::new("families-empty");
    fs::create_dir_all(empty_root.path().join("fonts")).unwrap();
    let empty = collection_of(&empty_root, "", &[]);
    assert_eq!(empty.families(), &[] as &[String]);
    assert!(std::ptr::eq(empty.families(), empty.families()));

    let root = TempDir::new("families");
    let typographic = Spec {
        family: "Beta Bold",
        subfamily: "Bold",
        typographic: Some("Beta"),
        ..Spec::default()
    };
    let rejected = Spec {
        family: "Rejected",
        ..Spec::default()
    };
    let fonts = [
        ("z.ttf", font(&spec("Zeta", "a"))),
        ("b1.ttf", font(&spec("Beta", "a"))),
        ("b2.ttf", font(&typographic)),
        ("a.ttf", font(&spec("Alpha", "a"))),
        ("r.ttf", font(&rejected)),
    ];
    let conf = "<selectfont><rejectfont><pattern>\
                <patelt name=\"family\"><string>Rejected</string></patelt>\
                </pattern></rejectfont></selectfont>";
    let collection = collection_of(&root, conf, &fonts);
    let first = collection.families();
    assert_eq!(first, &["Alpha", "Beta", "Zeta"]);
    let second = collection.families();
    assert!(std::ptr::eq(first, second));
}

#[test]
fn managed_directory_skips_file_stats_on_rescan_while_detecting_changes_and_links() {
    let root = TempDir::new("managed-rescan");
    let managed = root.path().join("share/fonts");
    let sub = managed.join("sub");
    let outside = root.path().join("outside");
    let outside_sub = outside.join("dir");
    fs::create_dir_all(&sub).unwrap();
    fs::create_dir_all(&outside_sub).unwrap();

    fs::write(managed.join("top.ttf"), font(&spec("Top", "a"))).unwrap();
    fs::write(sub.join("nested.ttf"), font(&spec("Nested", "a"))).unwrap();
    fs::write(outside.join("ext.ttf"), font(&spec("Ext", "a"))).unwrap();
    fs::write(outside_sub.join("sub_ext.ttf"), font(&spec("SubExt", "a"))).unwrap();
    std::os::unix::fs::symlink(outside.join("ext.ttf"), managed.join("link.ttf")).unwrap();
    std::os::unix::fs::symlink(&outside_sub, managed.join("ext_dir")).unwrap();

    let _managed = ManagedPrefix::set(&managed);
    age(&managed);
    age(&outside);

    let first = FontCollection::scan(options(root.path()));
    assert_eq!(first.families(), &["Ext", "Nested", "SubExt", "Top"]);

    // Overwrite a regular file inside the unchanged managed directory: rescan
    // must NOT stat regular files in the managed directory or notice the
    // in-place overwrite.
    fs::write(managed.join("top.ttf"), font(&spec("TopNew", "ab"))).unwrap();
    let looked = std::rc::Rc::new(std::cell::RefCell::new(Vec::<PathBuf>::new()));
    let looked_ref = std::rc::Rc::clone(&looked);
    let _looked_guard = LookedGuard;
    watch::tests::LOOKED.with_borrow_mut(|slot| {
        *slot = Some(Box::new(move |path| {
            looked_ref.borrow_mut().push(path.to_owned());
        }));
    });
    assert!(first.rescan().is_none());
    let seen = looked.borrow().clone();
    assert!(
        !seen.contains(&managed.join("top.ttf")),
        "managed file should not be stat'd: {seen:?}"
    );
    assert!(
        !seen.contains(&sub.join("nested.ttf")),
        "managed subdir file should not be stat'd: {seen:?}"
    );
    assert!(
        seen.contains(&managed.join("link.ttf")),
        "symlink in managed dir must still be stat'd: {seen:?}"
    );
    assert!(
        seen.contains(&managed.join("ext_dir/sub_ext.ttf")),
        "file under symlink to outside dir must still be stat'd: {seen:?}"
    );
    drop(_looked_guard);

    // Overwriting the file behind the symlink to outside IS detected.
    fs::write(outside.join("ext.ttf"), font(&spec("ExtUpdated", "ab"))).unwrap();
    let second = first.rescan().unwrap();
    assert!(second.families().contains(&"ExtUpdated".to_owned()));
    assert!(!second.families().contains(&"Ext".to_owned()));

    // Overwriting a file inside the symlinked outside directory IS detected.
    age(&managed);
    age(&outside);
    let base = FontCollection::scan(options(root.path()));
    fs::write(
        outside_sub.join("sub_ext.ttf"),
        font(&spec("SubExtUpdated", "ab")),
    )
    .unwrap();
    let third = base.rescan().unwrap();
    assert!(third.families().contains(&"SubExtUpdated".to_owned()));

    // Adding, renaming, and removing a file inside the managed dir IS detected.
    age(&managed);
    age(&outside);
    let base = FontCollection::scan(options(root.path()));
    fs::write(managed.join("added.ttf"), font(&spec("Added", "a"))).unwrap();
    let with_added = base.rescan().unwrap();
    assert!(with_added.families().contains(&"Added".to_owned()));

    age(&managed);
    let base = FontCollection::scan(options(root.path()));
    fs::rename(managed.join("added.ttf"), managed.join("renamed.ttf")).unwrap();
    let renamed = base.rescan().unwrap();
    assert!(
        renamed
            .faces()
            .iter()
            .any(|face| face.path().ends_with("renamed.ttf"))
    );

    age(&managed);
    let base = FontCollection::scan(options(root.path()));
    fs::remove_file(managed.join("renamed.ttf")).unwrap();
    let removed = base.rescan().unwrap();
    assert!(!removed.families().contains(&"Added".to_owned()));
}

#[test]
fn managed_directory_rechecks_unreadable_file_after_chmod() {
    use std::os::unix::fs::PermissionsExt;

    let root = TempDir::new("managed-chmod");
    let managed = root.path().join("share/fonts");
    fs::create_dir_all(&managed).unwrap();
    let path = managed.join("locked.ttf");
    fs::write(&path, font(&spec("Locked", "a"))).unwrap();
    let _managed = ManagedPrefix::set(&managed);
    age(&managed);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
    if fs::read(&path).is_ok() {
        // Running as root bypasses mode 000 permission checks.
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o644));
        return;
    }

    let first = FontCollection::scan(options(root.path()));
    assert_eq!(first.report().walk.unreadable, 1);
    assert!(first.families().is_empty());

    // Restoring permissions updates only the file's ctime, not the directory's;
    // rescan must still recheck the previously unreadable file.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    let second = first.rescan().unwrap();
    assert_eq!(second.families(), &["Locked"]);

    // Also verify deterministically with settled timestamps (no wait) that
    // `unreadable: true` and future `mtime` both bypass the managed skip.
    age(&managed);
    let (mut settled, _) = indexed(
        std::slice::from_ref(&managed),
        &scan::Index::default(),
        None,
    );
    let orig = settled.files[0].clone();
    // Mark as previously unreadable with a settled mtime and older ctime
    // (as after `chmod 644` moved the file's ctime): must bypass the managed
    // skip and re-read the file.
    settled.files[0].unreadable = true;
    settled.files[0].ctime -= 1;
    settled.files[0].faces = 0;
    settled.faces.clear();
    let (rechecked, stats) = scan::walk(std::slice::from_ref(&managed), &settled, None, None);
    assert!(rechecked.is_some());
    assert_eq!(stats.read, 1);
    // Mark with a future mtime (clock rollback): must re-read.
    let mut future = settled;
    future.files[0] = orig;
    future.files[0].mtime = i64::MAX / 2;
    let (_, stats) = scan::walk(std::slice::from_ref(&managed), &future, None, None);
    assert_eq!(stats.read, 1);
}

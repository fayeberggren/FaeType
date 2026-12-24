//! Shared-cache tests: Comic Mono's glyphs rasterised privately and
//! through strike files in temporary directories, publishers in child
//! processes of this test binary, malformed and fuzzed strike files, the
//! directory limit, and a process that never opens the cache watched
//! through inotify.

use std::borrow::Cow;
use std::ffi::CString;
use std::fs;
use std::io::Read;
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use super::strike::{self, ENTRY, Entry, HEADER, StrikeKey, Written};
use super::*;
use crate::atlas::{GlyphCache, Kind};
use crate::face::{Face, FaceInstance, Scratch};
use crate::fit::{Mode, Reference};

const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fonts/ComicMono.ttf");

/// 16 px per em, in quarter pixels.
const SIZE: u32 = 64;

thread_local! {
    /// The times [`make_room`] has listed a directory on this thread.
    pub(super) static LISTINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A directory under the system's temporary directory, mode 0700,
/// removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "faetype-shared-{}-{name}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        // A strike directory grants no one else access.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Comic Mono read from its file, and the file's identity.
fn face() -> (FaceInstance, FaceFile) {
    let face = Face::parse(Cow::Owned(fs::read(FONT).unwrap()), 0).unwrap();
    let file = FaceFile::of(Path::new(FONT), 0).unwrap();
    (FaceInstance::new(Arc::new(face), &[]), file)
}

/// The glyphs of the printable ASCII characters other than space, each
/// drawing some pixels at 16 px.
fn glyphs(instance: &FaceInstance) -> Vec<u16> {
    ('!'..='~').filter_map(|c| instance.glyph(c)).collect()
}

fn key(instance: &FaceInstance, glyph: u16, phase: u8, fit: Mode) -> Key {
    Key::Glyph {
        instance: instance.clone(),
        glyph,
        size: SIZE,
        phase,
        fit,
        embedded: false,
    }
}

/// A glyph's coverage rasterised privately: sides, origin, and bytes.
#[derive(Debug, PartialEq, Eq)]
struct Private {
    width: u32,
    height: u32,
    origin: [i32; 2],
    coverage: Vec<u8>,
}

/// `key`'s glyph rasterised as the atlas fills it.
/// O(as for [`FaceInstance::raster`] and [`Scratch::fill`]).
fn private(key: &Key) -> Private {
    let Key::Glyph {
        instance,
        glyph,
        size,
        phase,
        fit,
        ..
    } = key
    else {
        unreachable!("a glyph key")
    };
    let offset = [f32::from(phase & 3) / 4.0, f32::from(phase >> 2) / 4.0];
    let mut scratch = Scratch::default();
    let raster = instance
        .raster(*glyph, *size as f32 / 4.0, offset, *fit, &mut scratch)
        .expect("the glyph draws pixels");
    let mut coverage = vec![0; (raster.width * raster.height) as usize];
    scratch.fill(&mut coverage, raster.width as usize);
    Private {
        width: raster.width,
        height: raster.height,
        origin: [raster.x, raster.y],
        coverage,
    }
}

fn of_hit(hit: &Hit) -> Private {
    Private {
        width: hit.width,
        height: hit.height,
        origin: hit.origin,
        coverage: hit.coverage().to_vec(),
    }
}

/// `key`'s coverage through `cache`: found, else rasterised and inserted.
fn draw(cache: &mut SharedCache, file: &FaceFile, key: &Key) -> Hit {
    if let Some(hit) = cache.find(file, key) {
        return hit;
    }
    let drawn = private(key);
    cache
        .insert(
            file,
            key,
            drawn.width,
            drawn.height,
            drawn.origin,
            &drawn.coverage,
        )
        .expect("the strike has room")
}

/// The strike key of Comic Mono at 16 px under `fit`.
fn strike_key(instance: &FaceInstance, file: &FaceFile, fit: Mode) -> StrikeKey {
    split(file, &key(instance, 0, 0, fit)).unwrap().0
}

/// The file of `key`'s strike in `dir`.
fn strike_path(dir: &Path, key: &StrikeKey) -> PathBuf {
    dir.join(key.name())
}

/// The glyphs the publisher with `seed` draws in `round`: 40 of them,
/// overlapping the other publishers' and its own other rounds'.
fn round_keys(instance: &FaceInstance, seed: usize, round: usize) -> Vec<Key> {
    let glyphs = glyphs(instance);
    (0..40)
        .map(|j| {
            let glyph = glyphs[(seed * 11 + round * 17 + j) % glyphs.len()];
            key(
                instance,
                glyph,
                ((seed + j) % 4) as u8,
                Mode::Light(Reference::LATIN),
            )
        })
        .collect()
}

/// The rounds each publisher draws.
const ROUNDS: usize = 12;

/// The publisher process of `eight_processes_publish_one_strike`: with
/// `FAETYPE_TEST_PUBLISHER` naming a strike directory, `FAETYPE_TEST_SEED`
/// a number, and `FAETYPE_TEST_START` a file to wait for, it draws
/// [`ROUNDS`] rounds of glyphs ten seconds apart on its clock, each hit
/// checked against private rasterisation, publishing after each and at
/// exit; without, it does nothing.
#[test]
fn publisher_process() {
    let Some(dir) = std::env::var_os("FAETYPE_TEST_PUBLISHER") else {
        return;
    };
    let seed: usize = std::env::var("FAETYPE_TEST_SEED").unwrap().parse().unwrap();
    let (instance, file) = face();
    let mut cache = SharedCache::open(Path::new(&dir)).unwrap();
    // Every publisher starts once the parent has started them all.
    let start = PathBuf::from(std::env::var_os("FAETYPE_TEST_START").unwrap());
    while !start.exists() {
        std::thread::yield_now();
    }
    // The glyphs and phases this process inserted.
    let mut inserted = std::collections::HashSet::new();
    let mut foreign = 0;
    for round in 0..ROUNDS {
        cache.begin_frame(INTERVAL * round as u32);
        for key in round_keys(&instance, seed, round) {
            let (_, glyph, phase) = split(&file, &key).unwrap();
            let hit = match cache.find(&file, &key) {
                Some(hit) => {
                    foreign += usize::from(hit.mapped() && !inserted.contains(&(glyph, phase)));
                    hit
                }
                None => {
                    inserted.insert((glyph, phase));
                    draw(&mut cache, &file, &key)
                }
            };
            assert_eq!(of_hit(&hit), private(&key));
        }
        cache.publish();
    }
    cache.close();
    println!("foreign hits: {foreign}");
}

#[test]
fn eight_processes_publish_one_strike() {
    let dir = TempDir::new("publishers");
    let start = TempDir::new("publishers-start");
    let go = start.path().join("go");
    let children: Vec<std::process::Child> = (0..8)
        .map(|seed| {
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "shared::tests::publisher_process"])
                .args(["--test-threads=1", "--quiet", "--nocapture"])
                .env("FAETYPE_TEST_PUBLISHER", dir.path())
                .env("FAETYPE_TEST_SEED", seed.to_string())
                .env("FAETYPE_TEST_START", &go)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    fs::write(&go, b"").unwrap();
    // Each child ran the publisher test, and some found glyphs that only
    // other processes rasterised.
    let mut foreign = 0;
    for child in children {
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("1 passed"), "{stdout}");
        let count = stdout.split("foreign hits: ").nth(1).unwrap();
        foreign += count
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<usize>()
            .unwrap();
    }
    assert!(foreign > 0);
    // One whole file and no temporary is left.
    let (instance, file) = face();
    let strike = strike_key(&instance, &file, Mode::Light(Reference::LATIN));
    let names: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, [std::ffi::OsString::from(strike.name())]);
    let bytes = fs::read(strike_path(dir.path(), &strike)).unwrap();
    let table = strike::validate(&bytes, &strike).unwrap();
    let count = table.entries.len();
    assert!(count >= PUBLISH_GLYPHS, "{count}");
    assert_eq!(table.compact, bytes.len());
    // Every entry matches private rasterisation bit for bit.
    for entry in &table.entries {
        let key = key(
            &instance,
            entry.glyph,
            entry.phase,
            Mode::Light(Reference::LATIN),
        );
        let found = Private {
            width: entry.width,
            height: entry.height,
            origin: entry.origin,
            coverage: bytes[entry.start..entry.start + entry.len()].to_vec(),
        };
        assert_eq!(
            found,
            private(&key),
            "glyph {} phase {}",
            entry.glyph,
            entry.phase
        );
    }
    // A reader maps it and finds each of them, among every glyph the
    // publishers drew.
    let mut reader = SharedCache::open(dir.path()).unwrap();
    reader.begin_frame(Duration::ZERO);
    let mut found = std::collections::HashSet::new();
    for seed in 0..8 {
        for round in 0..ROUNDS {
            for key in round_keys(&instance, seed, round) {
                if let Some(hit) = reader.find(&file, &key) {
                    assert!(hit.mapped());
                    assert_eq!(of_hit(&hit), private(&key));
                    let (_, glyph, phase) = split(&file, &key).unwrap();
                    found.insert((glyph, phase));
                }
            }
        }
    }
    assert_eq!(found.len(), count);
}

#[test]
fn a_reader_keeps_its_old_mapping_across_a_replacement() {
    let dir = TempDir::new("replacement");
    let (instance, file) = face();
    let glyphs = glyphs(&instance);
    let first: Vec<Key> = glyphs[..40]
        .iter()
        .map(|&g| key(&instance, g, 0, Mode::None))
        .collect();
    let second: Vec<Key> = glyphs[40..80]
        .iter()
        .map(|&g| key(&instance, g, 2, Mode::None))
        .collect();
    let mut writer = SharedCache::open(dir.path()).unwrap();
    writer.begin_frame(Duration::ZERO);
    for key in &first {
        draw(&mut writer, &file, key);
    }
    assert_eq!(writer.publish(), 1);
    let strike = strike_key(&instance, &file, Mode::None);
    let path = strike_path(dir.path(), &strike);
    let old = fs::read(&path).unwrap();

    let mut reader = SharedCache::open(dir.path()).unwrap();
    reader.begin_frame(Duration::ZERO);
    let held: Vec<Hit> = first
        .iter()
        .map(|key| reader.find(&file, key).unwrap())
        .collect();
    assert!(held.iter().all(Hit::mapped));
    // A miss takes the frame's one `stat`.
    assert!(reader.find(&file, &second[0]).is_none());

    // The writer replaces the file with the union of both sets.
    writer.begin_frame(INTERVAL);
    for key in &second {
        draw(&mut writer, &file, key);
    }
    assert_eq!(writer.publish(), 1);
    assert_ne!(fs::read(&path).unwrap(), old);

    // Within the frame, the reader keeps the old mapping, unchanged.
    assert!(reader.find(&file, &second[0]).is_none());
    let mapped = reader.strikes[&strike].mapped.clone().unwrap();
    assert_eq!(mapped.bytes(), old);
    for (key, hit) in first.iter().zip(&held) {
        assert_eq!(of_hit(hit), private(key));
        assert_eq!(of_hit(&reader.find(&file, key).unwrap()), private(key));
    }
    // The next frame's miss maps the new file; the hits held still read
    // the old one, whole.
    reader.begin_frame(Duration::from_millis(16));
    for key in second.iter().chain(&first) {
        let hit = reader.find(&file, key).unwrap();
        assert!(hit.mapped());
        assert_eq!(of_hit(&hit), private(key));
    }
    let entries = |reader: &SharedCache| {
        let mapped = reader.strikes[&strike].mapped.as_ref().unwrap();
        mapped.table.entries.len()
    };
    assert_eq!(entries(&reader), 80);
    for (key, hit) in first.iter().zip(&held) {
        assert_eq!(of_hit(hit), private(key));
    }
    assert_eq!(mapped.bytes(), old);

    // A malformed file renamed over the strike, and then none at all,
    // leave the reader drawing from the mapping it has.
    let garbage = dir.path().join("garbage");
    fs::write(&garbage, vec![0xa5; 4096]).unwrap();
    fs::rename(&garbage, &path).unwrap();
    let missing = key(&instance, glyphs[81], 3, Mode::None);
    for (frame, remove) in [(2, false), (3, true)] {
        if remove {
            fs::remove_file(&path).unwrap();
        }
        reader.begin_frame(Duration::from_millis(16 * frame));
        assert!(reader.find(&file, &missing).is_none());
        assert_eq!(entries(&reader), 80);
        for key in first.iter().chain(&second) {
            assert_eq!(of_hit(&reader.find(&file, key).unwrap()), private(key));
        }
    }
}

#[test]
fn publishes_at_thirty_two_glyphs_at_most_once_per_interval_and_at_exit() {
    let dir = TempDir::new("publish");
    let (instance, file) = face();
    let keys: Vec<Key> = glyphs(&instance)
        .iter()
        .flat_map(|&g| [0, 1].map(|phase| key(&instance, g, phase, Mode::Light(Reference::LATIN))))
        .take(PUBLISH_GLYPHS * 3 + 4)
        .collect();
    let strike = strike_key(&instance, &file, Mode::Light(Reference::LATIN));
    let path = strike_path(dir.path(), &strike);
    let count = || {
        let bytes = fs::read(&path).unwrap();
        strike::validate(&bytes, &strike).unwrap().entries.len()
    };
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(Duration::ZERO);
    for key in &keys[..PUBLISH_GLYPHS - 1] {
        assert!(!draw(&mut cache, &file, key).mapped());
    }
    assert_eq!(cache.publish(), 0);
    assert!(!path.exists());
    draw(&mut cache, &file, &keys[PUBLISH_GLYPHS - 1]);
    assert_eq!(cache.publish(), 1);
    assert_eq!(count(), PUBLISH_GLYPHS);
    // The published glyphs are now found in the mapping.
    assert!(cache.find(&file, &keys[0]).unwrap().mapped());
    assert!(cache.strikes[&strike].inserted.is_empty());

    // 32 more within the interval wait for it.
    cache.begin_frame(Duration::from_secs(5));
    for key in &keys[PUBLISH_GLYPHS..2 * PUBLISH_GLYPHS] {
        draw(&mut cache, &file, key);
    }
    assert_eq!(cache.publish(), 0);
    assert_eq!(count(), PUBLISH_GLYPHS);
    cache.begin_frame(Duration::from_millis(9_999));
    assert_eq!(cache.publish(), 0);
    cache.begin_frame(INTERVAL);
    assert_eq!(cache.publish(), 1);
    assert_eq!(count(), 2 * PUBLISH_GLYPHS);

    // At exit, the interval does not hold a publish back.
    cache.begin_frame(INTERVAL + Duration::from_secs(1));
    for key in &keys[2 * PUBLISH_GLYPHS..] {
        draw(&mut cache, &file, key);
    }
    assert_eq!(cache.publish(), 0);
    assert_eq!(cache.close(), 1);
    assert_eq!(count(), keys.len());
}

#[test]
fn closes_strikes_not_used_for_an_interval() {
    let dir = TempDir::new("idle");
    let (instance, file) = face();
    let at = Duration::from_millis;
    let keys: Vec<Key> = glyphs(&instance)
        .iter()
        .flat_map(|&g| [0, 1, 2].map(|phase| key(&instance, g, phase, Mode::None)))
        .collect();
    // A strike of 5 glyphs, never published, goes whole after 10 s.
    let few: Vec<Key> = keys[..5]
        .iter()
        .map(|key| {
            let (_, glyph, phase) = split(&file, key).unwrap();
            self::key(&instance, glyph, phase, Mode::Light(Reference::LATIN))
        })
        .collect();
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(at(0));
    for key in &few {
        draw(&mut cache, &file, key);
    }
    cache.begin_frame(at(9_999));
    assert_eq!(cache.publish(), 0);
    assert!(cache.find(&file, &few[0]).is_some());
    cache.begin_frame(at(9_999) + INTERVAL);
    assert_eq!(cache.publish(), 0);
    assert!(cache.strikes.is_empty());
    assert!(cache.find(&file, &few[0]).is_none());

    let (published, later) = (&keys[..32], &keys[32..64]);
    let strike = strike_key(&instance, &file, Mode::None);
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(at(0));
    for key in published {
        draw(&mut cache, &file, key);
    }
    assert_eq!(cache.publish(), 1);
    // Used last at 6 s, with 32 glyphs the file lacks, published once the
    // interval since the last publish has passed.
    cache.begin_frame(at(6_000));
    for key in later {
        draw(&mut cache, &file, key);
    }
    assert_eq!(cache.publish(), 0);
    cache.begin_frame(at(10_000));
    assert_eq!(cache.publish(), 1);
    cache.begin_frame(at(15_999));
    assert_eq!(cache.publish(), 0);
    assert!(cache.strikes[&strike].mapped.is_some());
    // At 16 s it is closed, its mapping dropped, but remembered until
    // 20 s, 10 s after its last publish.
    cache.begin_frame(at(16_000));
    assert_eq!(cache.publish(), 0);
    let closed = &cache.strikes[&strike];
    assert!(closed.mapped.is_none() && closed.inserted.is_empty());
    // Used again, it maps its file anew, and 32 new glyphs wait for 20 s.
    cache.begin_frame(at(16_500));
    assert!(cache.find(&file, &published[0]).unwrap().mapped());
    let fresh: Vec<Key> = glyphs(&instance)
        .iter()
        .map(|&g| key(&instance, g, 3, Mode::None))
        .take(PUBLISH_GLYPHS)
        .collect();
    for key in &fresh {
        draw(&mut cache, &file, key);
    }
    assert_eq!(cache.publish(), 0);
    cache.begin_frame(at(20_000));
    assert_eq!(cache.publish(), 1);
    // Not used for an interval after its last publish, it is forgotten.
    cache.begin_frame(at(30_000));
    assert_eq!(cache.publish(), 0);
    assert!(cache.strikes.is_empty());
}

#[test]
fn a_failed_write_is_tried_again_an_interval_later() {
    let dir = TempDir::new("failed-write");
    let (instance, file) = face();
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(Duration::ZERO);
    for &glyph in &glyphs(&instance)[..PUBLISH_GLYPHS] {
        draw(&mut cache, &file, &key(&instance, glyph, 0, Mode::None));
    }
    // A directory the process cannot write refuses the temporary file.
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o500)).unwrap();
    assert_eq!(cache.publish(), 0);
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    cache.begin_frame(Duration::from_millis(9_999));
    assert_eq!(cache.publish(), 0);
    cache.begin_frame(INTERVAL);
    assert_eq!(cache.publish(), 1);
}

/// A glyph key whose `EBDT` strike replaces outlines is neither found nor
/// inserted, as the strikes of processes that keep outlines hold the same
/// glyph's outline coverage.
#[test]
fn glyphs_of_embedded_bitmap_strikes_are_not_shared() {
    let dir = TempDir::new("embedded");
    let (instance, file) = face();
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(Duration::ZERO);
    let glyph = glyphs(&instance)[0];
    let outline = key(&instance, glyph, 0, Mode::None);
    draw(&mut cache, &file, &outline);
    // Nor is a glyph turned a quarter clockwise.
    assert!(
        cache
            .find(&file, &key(&instance, glyph, 16, Mode::None))
            .is_none()
    );
    let embedded = match outline {
        Key::Glyph {
            instance,
            glyph,
            size,
            phase,
            fit,
            ..
        } => Key::Glyph {
            instance,
            glyph,
            size,
            phase,
            fit,
            embedded: true,
        },
        _ => unreachable!("a glyph key"),
    };
    assert!(cache.find(&file, &embedded).is_none());
    let drawn = private(&embedded);
    assert!(
        cache
            .insert(
                &file,
                &embedded,
                drawn.width,
                drawn.height,
                drawn.origin,
                &drawn.coverage
            )
            .is_none()
    );
}

#[test]
fn a_reader_keeps_its_mapping_when_only_the_files_times_change() {
    let dir = TempDir::new("times");
    let (instance, file) = face();
    let keys: Vec<Key> = glyphs(&instance)[..=PUBLISH_GLYPHS]
        .iter()
        .map(|&glyph| key(&instance, glyph, 0, Mode::None))
        .collect();
    let mut writer = SharedCache::open(dir.path()).unwrap();
    writer.begin_frame(Duration::ZERO);
    for key in &keys[..PUBLISH_GLYPHS] {
        draw(&mut writer, &file, key);
    }
    assert_eq!(writer.close(), 1);
    let strike = strike_key(&instance, &file, Mode::None);
    let mut reader = SharedCache::open(dir.path()).unwrap();
    reader.begin_frame(Duration::ZERO);
    assert!(reader.find(&file, &keys[0]).unwrap().mapped());
    let mapped = reader.strikes[&strike].mapped.clone().unwrap();
    // Another process sets the file's modification time; the next
    // frame's miss `stat`s the file and keeps the mapping.
    let path = strike_path(dir.path(), &strike);
    let hour_ago = SystemTime::now() - Duration::from_secs(3600);
    fs::File::open(&path)
        .unwrap()
        .set_modified(hour_ago)
        .unwrap();
    reader.begin_frame(Duration::from_millis(16));
    assert!(reader.find(&file, &keys[PUBLISH_GLYPHS]).is_none());
    let strike = &reader.strikes[&strike];
    let stamp = Stamp::of(&fs::symlink_metadata(&path).unwrap());
    assert_eq!(strike.seen, Some(stamp));
    assert!(Arc::ptr_eq(strike.mapped.as_ref().unwrap(), &mapped));
}

#[test]
fn a_publisher_counts_only_glyphs_the_freshest_file_lacks() {
    let dir = TempDir::new("freshest");
    let (instance, file) = face();
    let keys: Vec<Key> = glyphs(&instance)[..60]
        .iter()
        .map(|&g| key(&instance, g, 0, Mode::Light(Reference::LATIN)))
        .collect();
    let mut a = SharedCache::open(dir.path()).unwrap();
    a.begin_frame(Duration::ZERO);
    for key in &keys[..PUBLISH_GLYPHS] {
        draw(&mut a, &file, key);
    }
    // Another process publishes 10 of the same glyphs and 22 others.
    let mut b = SharedCache::open(dir.path()).unwrap();
    b.begin_frame(Duration::ZERO);
    for key in keys[..10]
        .iter()
        .chain(&keys[PUBLISH_GLYPHS..PUBLISH_GLYPHS + 22])
    {
        draw(&mut b, &file, key);
    }
    assert_eq!(b.publish(), 1);
    // Its file now holds 10 of the first process's 32: 22 are left, too few.
    assert_eq!(a.publish(), 0);
    let strike = strike_key(&instance, &file, Mode::Light(Reference::LATIN));
    assert_eq!(a.strikes[&strike].inserted.len(), 22);
    assert!(a.find(&file, &keys[0]).unwrap().mapped());
}

#[test]
fn refuses_glyphs_past_the_strike_limit_and_publishes_those_within() {
    let dir = TempDir::new("strike-limit");
    let (instance, file) = face();
    let coverage = vec![0x80u8; 200 * 200];
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(Duration::ZERO);
    // Each takes 40.020 bytes: 52 fit 2 MiB with the header.
    let fits = (MAX_STRIKE - HEADER) / (ENTRY + coverage.len());
    assert_eq!(fits, 52);
    for glyph in 0..=fits as u16 {
        let key = key(&instance, glyph, 0, Mode::None);
        let hit = cache.insert(&file, &key, 200, 200, [0, -200], &coverage);
        assert_eq!(hit.is_some(), usize::from(glyph) < fits, "glyph {glyph}");
    }
    // Sides past an atlas entry, or coverage not of their size, are
    // refused too.
    let key = key(&instance, 999, 0, Mode::None);
    assert!(
        cache
            .insert(&file, &key, 257, 1, [0, 0], &[0; 257])
            .is_none()
    );
    assert!(cache.insert(&file, &key, 2, 2, [0, 0], &[0; 3]).is_none());
    assert!(cache.insert(&file, &key, 0, 0, [0, 0], &[]).is_none());
    assert_eq!(cache.publish(), 1);
    let strike = strike_key(&instance, &file, Mode::None);
    let bytes = fs::read(strike_path(dir.path(), &strike)).unwrap();
    assert!(bytes.len() <= MAX_STRIKE);
    assert_eq!(
        strike::validate(&bytes, &strike).unwrap().entries.len(),
        fits
    );
}

/// A valid strike file of `key` holding 40 of Comic Mono's glyphs at two
/// phases, rasterised privately, and those glyphs' keys.
fn valid_file(instance: &FaceInstance, key: &StrikeKey) -> (Vec<u8>, Vec<Key>) {
    let keys: Vec<Key> = glyphs(instance)[..20]
        .iter()
        .flat_map(|&g| [0, 5].map(|phase| self::key(instance, g, phase, key.fit)))
        .collect();
    let drawn: Vec<(Key, Private)> = keys.iter().map(|k| (k.clone(), private(k))).collect();
    let written: Vec<Written> = drawn
        .iter()
        .map(|(k, p)| {
            let (_, glyph, phase) = split(&key.file, k).unwrap();
            Written {
                entry: Entry {
                    glyph,
                    phase,
                    width: p.width,
                    height: p.height,
                    origin: p.origin,
                    start: 0,
                },
                coverage: &p.coverage,
            }
        })
        .collect();
    (strike::encode(key, &written), keys)
}

/// Whether a new cache over `dir` accepts `bytes` as `key`'s strike file:
/// it finds `probe` in a mapping. A refused file leaves the glyph to be
/// rasterised privately.
fn accepted(dir: &Path, key: &StrikeKey, file: &FaceFile, probe: &Key, bytes: &[u8]) -> bool {
    fs::write(strike_path(dir, key), bytes).unwrap();
    let mut cache = SharedCache::open(dir).unwrap();
    cache.begin_frame(Duration::ZERO);
    let found = cache.find(file, probe);
    if let Some(hit) = &found {
        assert!(hit.mapped());
    } else {
        assert!(!draw(&mut cache, file, probe).mapped());
    }
    found.is_some()
}

#[test]
fn ignores_truncated_oversized_wrong_key_and_malformed_strike_files() {
    let dir = TempDir::new("malformed");
    let (instance, file) = face();
    let key = strike_key(&instance, &file, Mode::Light(Reference::LATIN));
    let (bytes, keys) = valid_file(&instance, &key);
    let probe = &keys[3];
    let accept = |bytes: &[u8]| accepted(dir.path(), &key, &file, probe, bytes);
    assert!(accept(&bytes));
    let table = HEADER + keys.len() * ENTRY;

    // Truncated anywhere.
    for length in [0, 1, 4, 63, 64, table - 1, table, bytes.len() - 1] {
        assert!(!accept(&bytes[..length]), "truncated to {length}");
    }
    // Oversized: padding is slack up to the limit, and past it the file is
    // refused.
    let mut padded = bytes.clone();
    padded.resize(MAX_STRIKE, 0);
    assert!(accept(&padded));
    padded.push(0);
    assert!(!accept(&padded));

    // A wrong magic, format, or any part of the key.
    for at in [0, 4, 8, 16, 24, 32, 40, 48, 52, 56, 57] {
        let mut wrong = bytes.clone();
        wrong[at] ^= 1;
        assert!(!accept(&wrong), "byte {at} changed");
    }
    // A strike of another face file, size, or mode at the same name.
    let others = [
        StrikeKey {
            file: FaceFile {
                inode: file.inode + 1,
                ..file
            },
            ..key
        },
        StrikeKey {
            file: FaceFile {
                mtime: file.mtime + 1,
                ..file
            },
            ..key
        },
        StrikeKey { size: 65, ..key },
        StrikeKey {
            fit: Mode::None,
            ..key
        },
        StrikeKey {
            coords: key.coords ^ 1,
            ..key
        },
    ];
    for other in others {
        assert!(!accept(&valid_file(&instance, &other).0), "{other:?}");
    }

    // Malformed entries: each change to the first entry, or the table's
    // order or count.
    let first = HEADER;
    let patch = |at: usize, value: &[u8]| {
        let mut changed = bytes.clone();
        changed[at..at + value.len()].copy_from_slice(value);
        changed
    };
    let malformed = [
        ("phase 16", patch(first + 2, &[16])),
        ("reserved byte", patch(first + 3, &[1])),
        ("width 0", patch(first + 4, &0u16.to_le_bytes())),
        ("width 257", patch(first + 4, &257u16.to_le_bytes())),
        ("height 0", patch(first + 6, &0u16.to_le_bytes())),
        (
            "origin past 2²³",
            patch(first + 8, &((1 << 23) + 1i32).to_le_bytes()),
        ),
        (
            "origin past −2²³",
            patch(first + 12, &(-(1 << 23) - 1i32).to_le_bytes()),
        ),
        (
            "offset past the arena",
            patch(first + 16, &u32::MAX.to_le_bytes()),
        ),
        ("glyph out of order", patch(first, &u16::MAX.to_le_bytes())),
        (
            "duplicate entry",
            patch(first + ENTRY, &bytes[first..first + 3]),
        ),
        ("count past the table", patch(60, &(u32::MAX).to_le_bytes())),
    ];
    for (what, bytes) in malformed {
        assert!(!accept(&bytes), "{what}");
    }
    // Entries of 256 × 256 px that all share the arena's first bytes would
    // claim more than a strike holds, and refuse every glyph inserted.
    let mut shared = bytes.clone();
    for index in 0..keys.len() {
        let at = HEADER + index * ENTRY;
        shared[at + 4..at + 8].copy_from_slice(&[0, 1, 0, 1]);
        shared[at + 16..at + 20].copy_from_slice(&0u32.to_le_bytes());
    }
    shared.resize(table + (256 * 256), 0x40);
    assert!(!accept(&shared));
    // A file that is not a regular file is passed over, as is a link to a
    // valid one.
    let path = strike_path(dir.path(), &key);
    let target = dir.path().join("target");
    fs::write(&target, &bytes).unwrap();
    fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink(&target, &path).unwrap();
    let mut cache = SharedCache::open(dir.path()).unwrap();
    assert!(cache.find(&file, probe).is_none());
    fs::remove_file(&path).unwrap();
    fs::write(&path, &bytes).unwrap();
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    let mut cache = SharedCache::open(dir.path()).unwrap();
    assert!(cache.find(&file, probe).is_none());
    fs::remove_dir(&path).unwrap();
    // Nor is a FIFO opened, which would block until a writer came.
    if Command::new("mkfifo")
        .arg(&path)
        .status()
        .is_ok_and(|s| s.success())
    {
        let mut cache = SharedCache::open(dir.path()).unwrap();
        assert!(cache.find(&file, probe).is_none());
        fs::remove_file(&path).unwrap();
    }
}

#[test]
fn a_fifo_swapped_in_after_the_stat_is_not_waited_on() {
    let dir = TempDir::new("fifo-race");
    let fifo = dir.path().join("fifo");
    if !Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .is_ok_and(|s| s.success())
    {
        eprintln!("shared: not run: no mkfifo");
        return;
    }
    let regular = dir.path().join("regular");
    fs::write(&regular, vec![0u8; 128]).unwrap();
    let (instance, file) = face();
    let probe = key(&instance, glyphs(&instance)[0], 0, Mode::None);
    let path = strike_path(dir.path(), &strike_key(&instance, &file, Mode::None));
    let done = std::sync::atomic::AtomicBool::new(false);
    let finished = std::sync::atomic::AtomicBool::new(false);
    let mut blocked = false;
    std::thread::scope(|scope| {
        // A reader misses every frame, so it examines each file swapped in.
        scope.spawn(|| {
            let mut cache = SharedCache::open(dir.path()).unwrap();
            let mut frame = 0;
            while !done.load(Ordering::Relaxed) {
                frame += 1;
                cache.begin_frame(Duration::from_millis(frame));
                assert!(cache.find(&file, &probe).is_none());
            }
            finished.store(true, Ordering::Relaxed);
        });
        // A FIFO and a regular file take turns at the strike's name.
        let link = dir.path().join("link");
        for i in 0..20_000 {
            let source = if i % 2 == 0 { &fifo } else { &regular };
            fs::hard_link(source, &link).unwrap();
            fs::rename(&link, &path).unwrap();
        }
        done.store(true, Ordering::Relaxed);
        for _ in 0..1000 {
            if finished.load(Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // A reader waiting in `open` is let go by a writer, and fails.
        blocked = true;
        let _ = fs::OpenOptions::new()
            .write(true)
            .custom_flags(OPEN_FLAGS.unwrap())
            .open(&fifo);
    });
    assert!(!blocked, "the reader waited on a FIFO");
}

/// A xorshift64 step.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn fuzzed_strike_files_are_ignored_or_read_within_bounds() {
    let dir = TempDir::new("fuzz");
    let (instance, file) = face();
    let key = strike_key(&instance, &file, Mode::Light(Reference::LATIN));
    let (bytes, keys) = valid_file(&instance, &key);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let (mut refused, mut read) = (0, 0);
    for round in 0..20_000 {
        let mut mutant = bytes.clone();
        let changes = 1 + next(&mut state) % 4;
        let mut header = false;
        // Three changes in four fall in the header and table, the rest
        // anywhere.
        let table = HEADER + keys.len() * ENTRY;
        for _ in 0..changes {
            let within = if next(&mut state).is_multiple_of(4) {
                mutant.len()
            } else {
                table
            };
            let at = (next(&mut state) % within as u64) as usize;
            header |= at < 60;
            mutant[at] ^= 1 << (next(&mut state) % 8);
        }
        if next(&mut state).is_multiple_of(8) {
            mutant.truncate((next(&mut state) % mutant.len() as u64) as usize);
        }
        let Some(table) = strike::validate(&mutant, &key) else {
            refused += 1;
            continue;
        };
        // A change to the magic, format, or key is always refused.
        assert!(!header || mutant.len() < 60, "round {round}");
        read += 1;
        // An accepted file's every entry lies within it, fits the strike
        // limit with the others, and is found.
        let mut compact = HEADER + table.entries.len() * ENTRY;
        for entry in &table.entries {
            assert!(entry.start + entry.len() <= mutant.len());
            assert!(
                entry.width <= crate::atlas::MAX_ENTRY && entry.height <= crate::atlas::MAX_ENTRY
            );
            assert_eq!(table.find(entry.glyph, entry.phase), Some(entry));
            compact += entry.len();
        }
        assert!(compact == table.compact && compact <= MAX_STRIKE);
        // Through a mapping, every lookup is in bounds.
        if round % 64 == 0 {
            fs::write(strike_path(dir.path(), &key), &mutant).unwrap();
            let mut cache = SharedCache::open(dir.path()).unwrap();
            for probe in &keys {
                if let Some(hit) = cache.find(&file, probe) {
                    assert_eq!(hit.coverage().len(), (hit.width * hit.height) as usize);
                }
            }
        }
    }
    assert!(
        refused > 5_000 && read > 1_000,
        "{refused} refused, {read} read"
    );
}

#[test]
fn the_directory_limit_evicts_the_oldest_files_first() {
    let dir = TempDir::new("directory-limit");
    // 33 strikes of 2 MiB, sparse, a second apart, the one between the
    // two oldest a temporary a crashed publisher left; older still, a file
    // and a directory of other names, which are neither counted nor
    // deleted.
    let start = SystemTime::now() - Duration::from_secs(3600);
    let name = |i: u64| match i {
        1 => format!(".{:016x}.4242.0.tmp", 32 - i),
        _ => format!("{:016x}", 32 - i),
    };
    for (i, name) in (0..33).map(|i| (i, name(i))).chain([(0, "notes".into())]) {
        let file = fs::File::create(dir.path().join(name)).unwrap();
        file.set_len(MAX_STRIKE as u64).unwrap();
        file.set_modified(start + Duration::from_secs(i)).unwrap();
    }
    fs::create_dir(dir.path().join("0123456789abcdef")).unwrap();
    let (instance, file) = face();
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(Duration::ZERO);
    for &glyph in &glyphs(&instance)[..PUBLISH_GLYPHS] {
        draw(&mut cache, &file, &key(&instance, glyph, 0, Mode::None));
    }
    assert_eq!(cache.publish(), 1);
    // 66 MiB and the new strike: the two oldest go, which leaves 62 MiB
    // and it.
    let mut names: Vec<String> = fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    let mut expected: Vec<String> = (2..33).map(name).collect();
    expected.push(strike_key(&instance, &file, Mode::None).name());
    expected.extend(["notes".into(), "0123456789abcdef".into()]);
    expected.sort();
    assert_eq!(names, expected);
}

#[test]
fn eviction_sums_huge_sparse_files_exactly() {
    let dir = TempDir::new("sparse");
    // Oldest first: three files that together pass 2⁶⁴ bytes, then a
    // small one, which room for 4 KiB leaves.
    let start = SystemTime::now() - Duration::from_secs(3600);
    let sizes = [1u64 << 62, 3 << 61, (1 << 63) - 1, 1024];
    for (i, &size) in sizes.iter().enumerate() {
        let file = fs::File::create(dir.path().join(format!("{i:016x}"))).unwrap();
        if file.set_len(size).is_err() {
            eprintln!("shared: not run: the temporary directory holds no 2⁶³-byte sparse file");
            return;
        }
        file.set_modified(start + Duration::from_secs(i as u64))
            .unwrap();
    }
    make_room(dir.path(), &HashSet::new(), 4096).unwrap();
    let names: Vec<String> = fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(names, [format!("{:016x}", 3)]);
}

#[test]
fn the_directory_limit_keeps_a_used_strike_over_an_unused_one_written_after_it() {
    let dir = TempDir::new("used");
    let (instance, file) = face();
    let keys: Vec<Key> = glyphs(&instance)[..PUBLISH_GLYPHS]
        .iter()
        .map(|&glyph| key(&instance, glyph, 0, Mode::None))
        .collect();
    // A strike written an hour ago, then 32 unused strikes of 2 MiB,
    // sparse, written a second apart after it.
    let mut writer = SharedCache::open(dir.path()).unwrap();
    writer.begin_frame(Duration::ZERO);
    for key in &keys {
        draw(&mut writer, &file, key);
    }
    assert_eq!(writer.close(), 1);
    let used = strike_path(dir.path(), &strike_key(&instance, &file, Mode::None));
    let start = SystemTime::now() - Duration::from_secs(3600);
    fs::File::open(&used).unwrap().set_modified(start).unwrap();
    let unused = |i: u64| dir.path().join(format!("{i:016x}"));
    let write_unused = |i: u64| {
        let file = fs::File::create(unused(i)).unwrap();
        file.set_len(MAX_STRIKE as u64).unwrap();
        file.set_modified(start + Duration::from_secs(i + 1))
            .unwrap();
    };
    (0..32).for_each(write_unused);
    // A process finds a glyph in the old strike, and its frame's publish
    // refreshes the file's modification time.
    let mut reader = SharedCache::open(dir.path()).unwrap();
    reader.begin_frame(Duration::ZERO);
    assert!(reader.find(&file, &keys[0]).unwrap().mapped());
    assert_eq!(reader.publish(), 0);
    let modified = |path: &Path| fs::metadata(path).unwrap().modified().unwrap();
    assert!(modified(&used) > modified(&unused(31)));
    // A new strike passes 64 MiB: the oldest unused strike goes, which
    // leaves room, and the used one stays.
    let mut publisher = SharedCache::open(dir.path()).unwrap();
    publisher.begin_frame(Duration::ZERO);
    for &glyph in &glyphs(&instance)[..PUBLISH_GLYPHS] {
        draw(
            &mut publisher,
            &file,
            &key(&instance, glyph, 0, Mode::Light(Reference::LATIN)),
        );
    }
    assert_eq!(publisher.publish(), 1);
    assert!(used.exists());
    assert!(!unused(0).exists());
    assert!((1..32).all(|i| unused(i).exists()));
    // So does a process's that finds a glyph in the old strike, inserts
    // others, and exits before its frame's publish.
    write_unused(0);
    fs::File::open(&used).unwrap().set_modified(start).unwrap();
    let mut last = SharedCache::open(dir.path()).unwrap();
    last.begin_frame(Duration::ZERO);
    assert!(last.find(&file, &keys[0]).unwrap().mapped());
    fill(&mut last, &instance, &file, 100, 8);
    assert_eq!(last.close(), 1);
    assert!(used.exists());
    assert!(!unused(0).exists());
}

/// Inserts [`PUBLISH_GLYPHS`] glyphs of `side` × `side` pixels into the
/// strike of `size` quarter pixels per em.
fn fill(cache: &mut SharedCache, instance: &FaceInstance, file: &FaceFile, size: u32, side: u32) {
    let coverage = vec![size as u8; (side * side) as usize];
    for glyph in 0..PUBLISH_GLYPHS as u16 {
        let key = Key::Glyph {
            instance: instance.clone(),
            glyph,
            size,
            phase: 0,
            fit: Mode::None,
            embedded: false,
        };
        let hit = cache.insert(file, &key, side, side, [0, 0], &coverage);
        assert!(hit.is_some());
    }
}

/// Three strikes due at once make room in one listing, for their files
/// together, and the strike the process found a glyph in for the first
/// time that frame, the oldest of the directory till then, stays.
#[test]
fn makes_room_once_for_all_strikes_due() {
    let dir = TempDir::new("once");
    let (instance, file) = face();
    let mut writer = SharedCache::open(dir.path()).unwrap();
    writer.begin_frame(Duration::ZERO);
    fill(&mut writer, &instance, &file, SIZE, 8);
    assert_eq!(writer.close(), 1);
    let used = strike_path(dir.path(), &strike_key(&instance, &file, Mode::None));
    let start = SystemTime::now() - Duration::from_secs(3600);
    fs::File::open(&used).unwrap().set_modified(start).unwrap();
    // 62 MiB of unused strikes, sparse, a second apart after it.
    let unused = |i: u64| dir.path().join(format!("{i:016x}"));
    for i in 0..31 {
        let file = fs::File::create(unused(i)).unwrap();
        file.set_len(MAX_STRIKE as u64).unwrap();
        file.set_modified(start + Duration::from_secs(i + 1))
            .unwrap();
    }
    let mut publisher = SharedCache::open(dir.path()).unwrap();
    publisher.begin_frame(Duration::ZERO);
    let glyph = key(&instance, 0, 0, Mode::None);
    assert!(publisher.find(&file, &glyph).unwrap().mapped());
    // Three strikes of 1,5 MiB: two of the unused must go for them.
    for size in 100..103 {
        fill(&mut publisher, &instance, &file, size, 220);
    }
    let before = LISTINGS.get();
    assert_eq!(publisher.publish(), 3);
    assert_eq!(LISTINGS.get(), before + 1);
    assert!(used.exists());
    let kept: Vec<bool> = (0..31).map(|i| unused(i).exists()).collect();
    assert_eq!(kept, [&[false; 2][..], &[true; 29]].concat());
    let files = fs::read_dir(dir.path()).unwrap();
    let total: u64 = files.map(|f| f.unwrap().metadata().unwrap().len()).sum();
    assert!(total <= MAX_DIRECTORY, "{total} bytes");
    // A frame without a strike due lists nothing.
    publisher.begin_frame(Duration::from_millis(16));
    assert_eq!(publisher.publish(), 0);
    assert_eq!(LISTINGS.get(), before + 1);
}

/// Strikes due at once that together pass the directory's limit: those
/// that fit are written, and the one that does not is the next frame, for
/// which the oldest of the others goes.
#[test]
fn a_strike_past_the_limit_with_the_others_due_is_written_the_next_frame() {
    let dir = TempDir::new("together");
    let (instance, file) = face();
    let mut cache = SharedCache::open(dir.path()).unwrap();
    cache.begin_frame(Duration::ZERO);
    // 33 strikes of 2.081.504 bytes, of which 32 fit 64 MiB.
    for size in 100..133 {
        fill(&mut cache, &instance, &file, size, 255);
    }
    let files = || fs::read_dir(dir.path()).unwrap().count();
    assert_eq!((cache.publish(), files()), (32, 32));
    let waiting = |cache: &SharedCache| {
        let strikes = cache.strikes.values();
        strikes.filter(|strike| !strike.inserted.is_empty()).count()
    };
    assert_eq!(waiting(&cache), 1);
    cache.begin_frame(Duration::from_millis(16));
    assert_eq!((cache.publish(), files()), (1, 32));
    assert_eq!(waiting(&cache), 0);
}

#[test]
fn refreshes_a_used_strike_once_per_interval_and_its_readers_keep_their_mappings() {
    let dir = TempDir::new("refresh");
    let (instance, file) = face();
    let keys: Vec<Key> = glyphs(&instance)[..=PUBLISH_GLYPHS]
        .iter()
        .map(|&glyph| key(&instance, glyph, 0, Mode::None))
        .collect();
    let mut writer = SharedCache::open(dir.path()).unwrap();
    writer.begin_frame(Duration::ZERO);
    for key in &keys[..PUBLISH_GLYPHS] {
        draw(&mut writer, &file, key);
    }
    assert_eq!(writer.close(), 1);
    let strike = strike_key(&instance, &file, Mode::None);
    let path = strike_path(dir.path(), &strike);
    let old = SystemTime::now() - Duration::from_secs(3600);
    // The owner sets a time through a descriptor opened read-only.
    let age = || fs::File::open(&path).unwrap().set_modified(old).unwrap();
    let modified = || fs::metadata(&path).unwrap().modified().unwrap();
    age();
    // Two processes map the strike.
    let mut readers = [(); 2].map(|()| SharedCache::open(dir.path()).unwrap());
    let mapping = |reader: &SharedCache| reader.strikes[&strike].mapped.clone().unwrap();
    for reader in &mut readers {
        reader.begin_frame(Duration::ZERO);
        assert!(reader.find(&file, &keys[0]).unwrap().mapped());
    }
    let mapped = mapping(&readers[1]);
    // The first one's publish refreshes the file's modification time, at
    // most once per interval while it uses the strike.
    let [user, other] = &mut readers;
    let frame = |reader: &mut SharedCache, at: u64, used: bool, refreshed: bool| {
        reader.begin_frame(Duration::from_millis(at));
        if used {
            assert!(reader.find(&file, &keys[1]).is_some());
        }
        assert_eq!(reader.publish(), 0);
        assert_eq!(modified() > old, refreshed, "{at} ms");
    };
    frame(user, 0, false, true);
    // The other one's miss `stat`s the file, whose new time maps nothing
    // anew.
    other.begin_frame(Duration::from_millis(16));
    assert!(other.find(&file, &keys[PUBLISH_GLYPHS]).is_none());
    let stamp = Stamp::of(&fs::symlink_metadata(&path).unwrap());
    assert_eq!(other.strikes[&strike].seen, Some(stamp));
    assert!(Arc::ptr_eq(&mapping(other), &mapped));
    age();
    frame(user, 9_999, true, false);
    frame(user, 10_000, false, true);
    age();
    // Closed 10 s after its last use, the strike is remembered until 10 s
    // after its last refresh, so used again it is not refreshed sooner.
    frame(user, 19_999, false, false);
    assert!(user.strikes[&strike].mapped.is_none());
    frame(user, 19_999, true, false);
    frame(user, 20_000, false, true);
}

#[test]
fn knows_the_names_the_cache_writes() {
    for name in [
        "0123456789abcdef",
        ".0123456789abcdef.1.0.tmp",
        ".ffffffffffffffff.4242.17.tmp",
    ] {
        assert!(ours(name.as_bytes()), "{name}");
    }
    for name in [
        "0123456789ABCDEF",
        "0123456789abcde",
        "0123456789abcdef0",
        "notes",
        ".0123456789abcdef.tmp",
        ".0123456789abcdef.1.tmp",
        ".0123456789abcdef.1.0.0.tmp",
        ".0123456789abcdef.x.0.tmp",
        "0123456789abcdef.1.0.tmp",
        ".0123456789abcdef.1.0.tmpx",
    ] {
        assert!(!ours(name.as_bytes()), "{name}");
    }
}

#[test]
fn refuses_a_directory_open_to_other_users() {
    let dir = TempDir::new("mode");
    let open = dir.path().join("open");
    fs::create_dir(&open).unwrap();
    fs::set_permissions(&open, fs::Permissions::from_mode(0o750)).unwrap();
    assert_eq!(
        SharedCache::open(&open).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );
    // A missing directory is made at 0700 with its parents.
    let made = dir.path().join("a/b/strikes");
    SharedCache::open(&made).unwrap();
    for path in [dir.path().join("a"), dir.path().join("a/b"), made] {
        assert_eq!(fs::metadata(path).unwrap().mode() & 0o777, 0o700);
    }
    let regular = dir.path().join("file");
    fs::write(&regular, b"").unwrap();
    assert!(SharedCache::open(&regular).is_err());
}

/// The process of `a_process_that_does_not_open_the_cache_opens_no_file_under_it`:
/// with `FAETYPE_TEST_TRUSTED` set, it draws Comic Mono's glyphs as an
/// atlas caller does, privately when the variable is `private` and
/// through the cache in [`SharedCache::directory`] of the app `app`
/// otherwise; without, it does nothing.
#[test]
fn trusted_process() {
    let Some(mode) = std::env::var_os("FAETYPE_TEST_TRUSTED") else {
        return;
    };
    let (instance, file) = face();
    let mut shared = match mode.to_str() {
        Some("private") => None,
        _ => Some(SharedCache::open(&SharedCache::directory("app").unwrap()).unwrap()),
    };
    let mut atlas = GlyphCache::new();
    atlas.begin_frame();
    if let Some(shared) = &mut shared {
        shared.begin_frame(Duration::ZERO);
    }
    for &glyph in &glyphs(&instance) {
        let key = key(&instance, glyph, 0, Mode::None);
        if atlas.find(&key).is_some() {
            continue;
        }
        let (width, height, origin) = match shared.as_mut().and_then(|s| s.find(&file, &key)) {
            Some(hit) => (hit.width, hit.height, hit.origin),
            None => {
                let drawn = private(&key);
                (drawn.width, drawn.height, drawn.origin)
            }
        };
        atlas
            .insert(
                key,
                Kind::Coverage,
                width,
                height,
                origin,
                &mut |_, _, _| true,
            )
            .unwrap();
    }
}

#[test]
fn a_process_that_does_not_open_the_cache_opens_no_file_under_it() {
    let Some(flags) = crate::discovery::watch::FLAGS else {
        return;
    };
    let runtime = TempDir::new("trusted");
    let strikes = runtime
        .path()
        .join(format!("app/faetype/strikes-v{FORMAT}"));
    // A valid strike of the glyphs the child draws lies there.
    let (instance, file) = face();
    let mut cache = SharedCache::open(&strikes).unwrap();
    cache.begin_frame(Duration::ZERO);
    for &glyph in &glyphs(&instance) {
        draw(&mut cache, &file, &key(&instance, glyph, 0, Mode::None));
    }
    assert_eq!(cache.close(), 1);
    // SAFETY: `inotify_init1` takes flags only and returns a new
    // descriptor or −1.
    let fd = unsafe { crate::discovery::watch::inotify_init1(flags) };
    assert!(fd >= 0);
    // SAFETY: `fd` was just opened and nothing else owns it.
    let mut events = fs::File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    // `IN_ALL_EVENTS`, on each directory from the runtime one down: any
    // open, read, write, creation, deletion, rename, or change of
    // attributes of the directory or a file in it.
    const MASK: u32 = 0xfff;
    let mut path = runtime.path().to_path_buf();
    for part in [
        "",
        "app",
        "faetype",
        strikes.file_name().unwrap().to_str().unwrap(),
    ] {
        path.push(part);
        let name = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: the descriptor is open, and `name` is a NUL-terminated
        // path that outlives the call.
        let wd = unsafe { crate::discovery::watch::inotify_add_watch(fd, name.as_ptr(), MASK) };
        assert!(wd >= 0);
    }
    let mut run = |mode: &str| {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shared::tests::trusted_process"])
            .args(["--test-threads=1", "--quiet"])
            .env("FAETYPE_TEST_TRUSTED", mode)
            .env("XDG_RUNTIME_DIR", runtime.path())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}"
        );
        let mut buffer = [0u8; 4096];
        match events.read(&mut buffer) {
            Ok(length) => length,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => 0,
            Err(error) => panic!("{error}"),
        }
    };
    // The private process opens nothing there; one that opens the cache
    // maps the strike, which the watch sees.
    assert_eq!(run("private"), 0);
    assert!(run("shared") > 0);
}

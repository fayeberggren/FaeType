//! The shared-cache row: a hit's lookup and the copy of its coverage out
//! of the mapping.

use std::path::Path;
use std::time::Duration;

use faetype::atlas::Key;
use faetype::face::{FaceInstance, Scratch};
use faetype::fit::Mode;
use faetype::raster::{FillRule, rasterize};
use faetype::shared::{FaceFile, SharedCache};

use crate::counter::{Counter, Measured, Recorder};
use crate::face;
use crate::outlines::ATLAS_FACE;
use crate::text::LATIN;

/// The readers, each mapping the strike anew with its own hash seed.
const READERS: usize = 4;

/// The Latin sentences' glyphs in [`ATLAS_FACE`] at 16 px and four
/// horizontal phases, rasterised and published to a strike file in a
/// temporary directory by one cache, then found by [`READERS`] others, a
/// frame per sentence and phase: per hit, `SharedCache::find` and the copy
/// of its coverage into a staging buffer, as a GPU upload takes it. O(k)
/// for k keys of all frames, plus their rasterisation.
pub fn shared_cache_hit(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let instance = FaceInstance::new(face(data, ATLAS_FACE)?, &[]);
    let file = FaceFile::of(&data.join(ATLAS_FACE), 0).map_err(|error| error.to_string())?;
    let key = |glyph: u16, phase: u8| Key::Glyph {
        instance: instance.clone(),
        glyph,
        size: 64,
        phase,
        fit: Mode::None,
    };
    let mut frames: Vec<Vec<Key>> = Vec::new();
    for phase in 0..4 {
        for sentence in LATIN {
            let glyphs = sentence.chars().filter(|c| !c.is_whitespace());
            let frame = glyphs.filter_map(|c| instance.glyph(c));
            frames.push(frame.map(|glyph| key(glyph, phase)).collect());
        }
    }
    let dir = std::env::temp_dir().join(format!("faetype-budgets-shared-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let measured = measure(&dir, &instance, &file, &frames, counter);
    let _ = std::fs::remove_dir_all(&dir);
    measured
}

fn measure(
    dir: &Path,
    instance: &FaceInstance,
    file: &FaceFile,
    frames: &[Vec<Key>],
    counter: &Counter,
) -> Result<Measured, String> {
    let open = |dir: &Path| SharedCache::open(dir).map_err(|error| error.to_string());
    let mut publisher = open(dir)?;
    publisher.begin_frame(Duration::ZERO);
    let mut scratch = Scratch::default();
    for key in frames.iter().flatten() {
        let Key::Glyph { glyph, phase, .. } = key else {
            unreachable!("a glyph key")
        };
        let mut lines = Vec::new();
        let offset = [f32::from(phase & 3) / 4.0, f32::from(phase >> 2) / 4.0];
        let drawn = instance
            .raster(*glyph, 16.0, offset, Mode::None, &mut scratch, &mut lines)
            .ok_or("a Latin glyph draws nothing")?;
        let raster = drawn.raster;
        let coverage = rasterize(
            raster.width,
            raster.height,
            FillRule::NonZero,
            drawn.overlap,
            &lines,
        );
        publisher
            .insert(
                file,
                key,
                raster.width,
                raster.height,
                [raster.x, raster.y],
                &coverage,
            )
            .ok_or("the strike refused a glyph")?;
    }
    if publisher.close() != 1 {
        return Err("the strike was not published".into());
    }
    let mut recorder = Recorder::new(counter);
    let mut staging: Vec<u8> = Vec::with_capacity(1 << 16);
    let mut hits = 0;
    for _ in 0..READERS {
        // The first lookup maps the strike; a pass over every key warms
        // the reader.
        let mut reader = open(dir)?;
        reader.begin_frame(Duration::ZERO);
        for key in frames.iter().flatten() {
            if !reader.find(file, key).is_some_and(|hit| hit.mapped()) {
                return Err("a published glyph missed".into());
            }
        }
        for (index, frame) in frames.iter().enumerate() {
            reader.begin_frame(Duration::from_millis(16 * (index as u64 + 1)));
            staging.clear();
            for key in frame {
                let hit = recorder.part("find", || reader.find(file, key));
                let hit = hit.ok_or("a published glyph missed")?;
                recorder.part("copy", || {
                    staging.extend_from_slice(hit.coverage());
                    drop(hit);
                });
                recorder.end(1.0);
                hits += 1;
            }
        }
    }
    Ok(recorder.finish(format!(
        "{hits} hits of the Latin sentences' glyphs in {ATLAS_FACE} at 16 px and 4 phases, \
         one strike file, {READERS} readers"
    )))
}

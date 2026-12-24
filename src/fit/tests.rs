use super::super::face::{FaceInstance, Scratch as FaceScratch};
use super::super::outline::{Command, Hints, MAX_STEMS, Stem};
use super::super::tables::cff::HintValues;
use super::super::unicode::props::Script;
use super::blues::{Blues, Zone};
use super::scripts::{Characters, KHUTSURI, REFERENCES};
use super::*;

#[test]
fn chooses_the_mode_by_scale_size_and_hintstyle() {
    let light = Mode::Light(Reference::LATIN);
    let mode = |style, ppem, scale| mode(style, ppem, scale, Reference::LATIN);
    assert_eq!(mode(None, 16.0, 1.0), light);
    assert_eq!(mode(None, 24.0, 1.0), Mode::None);
    assert_eq!(mode(None, 12.0, 1.5), Mode::None);
    assert_eq!(mode(Some(HintStyle::None), 12.0, 1.0), Mode::None);
    for style in [HintStyle::Slight, HintStyle::Medium, HintStyle::Full] {
        assert_eq!(mode(Some(style), 40.0, 1.25), light);
        // At high density no hintstyle fits.
        assert_eq!(mode(Some(style), 12.0, 2.0), Mode::None);
    }
}

fn values(blue_values: &[f32], other_blues: &[f32]) -> HintValues {
    HintValues {
        blue_values: blue_values.to_vec(),
        other_blues: other_blues.to_vec(),
        ..HintValues::default()
    }
}

#[test]
fn clamps_blue_values_to_the_specification_s_ranges() {
    // Defaults, the first pair a bottom zone, the others top zones, and
    // OtherBlues bottom zones.
    let blues = Blues::new(
        &values(&[-15.0, 0.0, 500.0, 510.0], &[-250.0, -240.0]),
        16000.0,
    );
    assert_eq!(
        blues.zones,
        [
            Zone {
                top: false,
                low: -250.0,
                high: -240.0
            },
            Zone {
                top: false,
                low: -15.0,
                high: 0.0
            },
            Zone {
                top: true,
                low: 500.0,
                high: 510.0
            },
        ]
    );
    assert_eq!((blues.scale, blues.shift, blues.fuzz), (0.039625, 7.0, 1.0));
    // An odd last value, an inverted pair, a non-finite value, and a zone
    // overlapping an earlier one are dropped; values clamp to the limit.
    let blues = Blues::new(
        &values(
            &[
                -15.0,
                0.0,
                600.0,
                590.0,
                700.0,
                f32::NAN,
                5.0,
                8.0,
                99_999.0,
            ],
            &[-3.0, 2.0, -99_999.0, -20_000.0],
        ),
        16_000.0,
    );
    let zones: Vec<_> = blues.zones.iter().map(|z| (z.low, z.high)).collect();
    assert_eq!(zones, [(-16_000.0, -16_000.0), (-15.0, 0.0), (5.0, 8.0)]);
    // Of overlapping zones, BlueValues' baseline stays over an OtherBlues
    // pair below it.
    let blues = Blues::new(&values(&[-15.0, 0.0], &[-20.0, -5.0]), 16_000.0);
    let zones: Vec<_> = blues.zones.iter().map(|z| (z.low, z.high)).collect();
    assert_eq!(zones, [(-15.0, 0.0)]);
    // Past 7 pairs and 5 pairs the rest is ignored.
    let many: Vec<f32> = (0..20).map(|i| 100.0 * i as f32).collect();
    let blues = Blues::new(&values(&many[..], &many[..]), 16_000.0);
    assert_eq!(blues.zones.len(), 7);
    // BlueScale times the tallest zone stays under 1; BlueShift and
    // BlueFuzz are at least 0, and the fuzz keeps zones 2 × fuzz + 1
    // apart.
    let blues = Blues::new(
        &HintValues {
            blue_values: vec![-40.0, 0.0, 10.0, 20.0],
            blue_scale: Some(0.5),
            blue_shift: Some(-3.0),
            blue_fuzz: Some(9.0),
            ..HintValues::default()
        },
        16_000.0,
    );
    assert!(blues.scale < 1.0 / 40.0 && blues.scale > 0.0249);
    assert_eq!(blues.shift, 0.0);
    assert_eq!(blues.fuzz, 4.5);
    let blues = Blues::new(
        &HintValues {
            blue_scale: Some(-1.0),
            blue_fuzz: Some(f32::INFINITY),
            ..HintValues::default()
        },
        16_000.0,
    );
    assert_eq!((blues.scale, blues.fuzz), (0.039625, 1.0));
}

#[test]
fn places_edges_in_alignment_zones_by_blue_scale_and_shift() {
    let blues = Blues::new(&values(&[-15.0, 0.0, 500.0, 515.0], &[]), 16_000.0);
    // 12 ppem at 1.000 units per em is below BlueScale's 39,6: overshoots
    // are suppressed.
    let scale = 0.012;
    assert_eq!(blues.place(512.0, true, scale), Some(6.0));
    assert_eq!(blues.place(-12.0, false, scale), Some(0.0));
    // Fuzz extends a zone by a unit.
    assert_eq!(blues.place(499.0, true, scale), Some(6.0));
    assert_eq!(blues.place(498.0, true, scale), None);
    // The wrong side's zones do not hold an edge.
    assert_eq!(blues.place(505.0, false, scale), None);
    // At 60 ppem an overshoot of BlueShift or more keeps at least a
    // pixel; a smaller one under half a pixel is suppressed.
    let scale = 0.06;
    assert_eq!(blues.place(510.0, true, scale), Some(30.0 + 1.0));
    assert_eq!(blues.place(505.0, true, scale), Some(30.0));
}

/// A face instance of each bundled font.
fn bundled() -> Vec<FaceInstance> {
    crate::test_fonts::bundled()
        .into_iter()
        .map(|face| FaceInstance::new(face, &[]))
        .collect()
}

/// The points of `commands`.
fn points(commands: &[Command]) -> Points {
    let mut points = Points::default();
    points.load(commands);
    points
}

/// The y coordinates of `commands`' points.
fn ys(commands: &[Command]) -> Vec<f32> {
    points(commands).all.iter().map(|point| point.y).collect()
}

/// The lowest and highest y of the outline `commands` draw.
fn bounds(commands: &[Command]) -> (f32, f32) {
    let points = points(commands);
    let mut extrema = Vec::new();
    points.extrema(|extremum| extrema.push(extremum));
    points.y_bounds(&extrema).unwrap()
}

fn whole(value: f32) -> bool {
    (value - value.round()).abs() < 1e-3
}

#[test]
fn lands_the_baseline_and_x_height_on_whole_pixels() {
    for instance in bundled() {
        let upem = f32::from(instance.face().units_per_em());
        let mut scratch = FaceScratch::default();
        let mut out = Vec::new();
        for ppem in 9..=23 {
            let size = ppem as f32;
            let scale = size / upem;
            let mut tops = Vec::new();
            for c in ['x', 'z', 'v', 'u', 'n', 'o', 'e', 'H', 'E', 'O'] {
                out.clear();
                let glyph = instance.glyph(c).unwrap();
                instance
                    .fitted_outline(
                        glyph,
                        size,
                        Mode::Light(Reference::LATIN),
                        &mut scratch,
                        &mut out,
                    )
                    .unwrap();
                let (low, high) = bounds(&out);
                assert!(
                    whole(high * scale) && whole(low * scale),
                    "{c} at {ppem} ppem: {} to {} px",
                    low * scale,
                    high * scale
                );
                if matches!(c, 'x' | 'z' | 'v') {
                    tops.push((high * scale).round());
                }
            }
            // Flat-topped lowercase letters share the x-height pixel.
            assert!(
                tops.windows(2).all(|pair| pair[0] == pair[1]),
                "{:?} at {ppem} ppem: {tops:?}",
                instance.face()
            );
        }
    }
}

/// Checks fitting every glyph of `instance` at 9–23 ppem: same commands
/// and x coordinates, no y more than a pixel away, stems a whole number
/// of pixels and at least one, and a second load fitting alike. O(glyphs
/// × sizes × points log points).
fn check_every_glyph(instance: &FaceInstance) {
    let upem = f32::from(instance.face().units_per_em());
    let mut scratch = FaceScratch::default();
    let (mut plain, mut fitted) = (Vec::new(), Vec::new());
    for ppem in 9..=23 {
        let size = ppem as f32;
        let scale = size / upem;
        for glyph in 0..instance.face().glyph_count {
            plain.clear();
            fitted.clear();
            if instance
                .outline(
                    glyph,
                    super::super::outline::IDENTITY,
                    &mut scratch,
                    &mut plain,
                )
                .is_err()
            {
                continue;
            }
            instance
                .fitted_outline(
                    glyph,
                    size,
                    Mode::Light(Reference::LATIN),
                    &mut scratch,
                    &mut fitted,
                )
                .unwrap();
            assert_eq!(plain.len(), fitted.len());
            let mut reloaded = Vec::new();
            instance
                .fitted_outline(
                    glyph,
                    size,
                    Mode::Light(Reference::LATIN),
                    &mut scratch,
                    &mut reloaded,
                )
                .unwrap();
            assert_eq!(
                fitted, reloaded,
                "glyph {glyph} fits differently when loaded again"
            );
            for (a, b) in points(&plain).all.iter().zip(&points(&fitted).all) {
                assert_eq!(a.x, b.x, "glyph {glyph} moved horizontally");
                assert!(
                    ((b.y - a.y) * scale).abs() <= 1.0 + 1e-3,
                    "glyph {glyph} at {ppem} ppem moved {} to {}",
                    a.y,
                    b.y
                );
            }
            for &[low, high] in scratch.fitted_stems() {
                let width = (high - low) * scale;
                assert!(
                    whole(width) && width >= 1.0 - 1e-3,
                    "glyph {glyph} at {ppem} ppem: a stem of {width} px"
                );
            }
        }
    }
}

#[test]
fn fits_every_bundled_glyph_within_a_pixel() {
    for instance in bundled() {
        check_every_glyph(&instance);
    }
}

/// An outline of the rectangles `(x0, y0, x1, y1)`, clockwise as
/// TrueType draws them.
fn rectangles(rects: &[(f32, f32, f32, f32)]) -> Vec<Command> {
    let mut out = Vec::new();
    for &(x0, y0, x1, y1) in rects {
        out.extend([
            Command::Move([x0, y0]),
            Command::Line([x0, y1]),
            Command::Line([x1, y1]),
            Command::Line([x1, y0]),
            Command::Close,
        ]);
    }
    out
}

#[test]
fn snaps_stems_and_zones_of_an_analysed_outline() {
    // Without zones, an "E"-like glyph of three bars and a stem lands
    // every edge on the grid.
    let style = ScaledStyle::default();
    let mut commands = rectangles(&[
        (0.0, 0.0, 400.0, 70.0),
        (0.0, 215.0, 380.0, 283.0),
        (0.0, 430.0, 400.0, 500.0),
        (0.0, 0.0, 80.0, 500.0),
    ]);
    let mut scratch = Scratch::default();
    by_outline(&mut commands, 1000.0, &style, 0.011, &mut scratch);
    for y in ys(&commands) {
        assert!(whole(y * 0.011), "{y} lies at {} px", y * 0.011);
    }
    assert!(!scratch.stems().is_empty());
    for &[low, high] in scratch.stems() {
        let width = (high - low) * 0.011;
        assert!(whole(width) && width >= 1.0 - 1e-3, "{width}");
    }
    // Fitting it again changes nothing.
    let mut again = commands.clone();
    by_outline(&mut again, 1000.0, &style, 0.011, &mut scratch);
    assert_eq!(again, commands);
}

#[test]
fn fits_cff_stems_by_their_masks_and_zones() {
    let blues = Blues::new(&values(&[-15.0, 0.0, 480.0, 495.0], &[]), 16_000.0);
    let scale = 0.013;
    // A bar from 0 to 60 and one from 410 to 488 under the first mask,
    // and a top edge hint at 300 under the second, which the last
    // contour's points follow.
    let mut commands = rectangles(&[(0.0, 0.0, 300.0, 60.0), (0.0, 410.0, 300.0, 488.0)]);
    commands.extend(rectangles(&[(400.0, 100.0, 500.0, 300.0)]));
    let stem = |position, width| Stem {
        horizontal: true,
        position,
        width,
    };
    let mut first = [0; MAX_STEMS / 8];
    first[0] = 0b1100_0000;
    let mut second = [0; MAX_STEMS / 8];
    second[0] = 0b0010_0000;
    let mut hints = Hints {
        stems: vec![stem(0.0, 60.0), stem(410.0, 78.0), stem(300.0, -20.0)],
        masks: vec![(0, first), (10, second)],
    };
    let mut scratch = Scratch::default();
    assert!(by_hints(
        &mut commands,
        &mut hints,
        &blues,
        scale,
        &mut scratch
    ));
    let px: Vec<f32> = ys(&commands).iter().map(|y| y * scale).collect();
    // The baseline stem sits on pixel 0 at a whole width; the top bar's
    // upper edge, in the zone whose flat position is 480, lands on that
    // pixel, 6.
    assert_eq!(px[0], 0.0);
    assert!(whole(px[1]) && px[1] >= 1.0 - 1e-3);
    assert!((px[5] - 6.0).abs() < 1e-3);
    assert!(whole(px[4]));
    // The edge hint's contour moves with it: its top on a whole pixel,
    // its bottom by the same distance.
    assert!(whole(px[9]));
    assert!(((px[9] - 300.0 * scale) - (px[8] - 100.0 * scale)).abs() < 1e-4);
    // The hints now hold their fitted positions.
    assert_eq!(hints.stems[0].position, 0.0);
    assert!(whole(hints.stems[2].position * scale));
    assert_eq!(scratch.stems().len(), 2);
    // Fitting it again by the fitted hints changes nothing.
    let mut again = commands.clone();
    let mut fitted = hints.clone();
    assert!(by_hints(
        &mut again,
        &mut fitted,
        &blues,
        scale,
        &mut scratch
    ));
    for (a, b) in ys(&commands).iter().zip(ys(&again)) {
        assert!((a - b).abs() * scale < 1e-4, "{a} refits to {b}");
    }
    assert_eq!(fitted.stems.len(), hints.stems.len());
}

#[test]
fn widens_a_thin_stem_its_zone_and_the_grid_would_close() {
    // A face whose "x" spans 0 to 460, so its Latin zones put the x-height
    // at 460 and the baseline at 0, and a bar from 450 to 470: at 20 ppem
    // its lower edge lies on pixel 9 and its upper edge in the x-height
    // zone, fitted to pixel 9 as well.
    let globals = Globals::new(1000, Vec::new());
    let mut loads = 0;
    let mut load = |c, points: &mut Points| {
        points.load(&rectangles(&[(0.0, 0.0, 500.0, 460.0)]));
        loads += u32::from(c == 'x');
        c == 'x'
    };
    let scale = 0.02;
    let mut scratch = Scratch::default();
    let mut style = || globals.style(Reference::LATIN, &mut scratch, &mut load);
    let (style, zones) = (style().scaled(scale), style().zones.len());
    assert_eq!(zones, 2);
    // One load measures both zones, and the second call takes none.
    assert_eq!(loads, 1);
    let mut commands = rectangles(&[(0.0, 450.0, 400.0, 470.0)]);
    by_outline(&mut commands, 1000.0, &style, scale, &mut scratch);
    let (low, high) = bounds(&commands);
    assert_eq!((low * scale, high * scale), (8.0, 9.0));
    assert_eq!(scratch.stems().len(), 1);
}

#[test]
fn a_reference_is_that_of_the_text_but_for_characters_all_scripts_use() {
    use Script::*;
    let place = |script: Script| {
        let of = |characters: &Characters| characters.scripts.contains(&script);
        Reference(REFERENCES.iter().position(of).unwrap() as u8)
    };
    for (script, c, reference) in [
        (Latin, 'a', Reference::LATIN),
        (Cyrillic, 'а', place(Cyrillic)),
        // The scripts of CJK share theirs.
        (Hiragana, 'あ', place(Han)),
        (Hangul, '한', place(Han)),
        // Digits, punctuation, and signs that every script uses.
        (Arabic, '2', Reference::LATIN),
        (Han, '$', Reference::LATIN),
        // A comma, a digit, a lengthening stroke, and a mark of the text's
        // script or a few.
        (Arabic, '\u{60c}', place(Arabic)),
        (Arabic, '\u{662}', place(Arabic)),
        (Arabic, '\u{640}', place(Arabic)),
        (Hiragana, '\u{30fc}', place(Han)),
        (Devanagari, '\u{964}', place(Devanagari)),
        (Hebrew, '\u{5b8}', place(Hebrew)),
        // Text without letters.
        (Common, '\u{3001}', Reference::LATIN),
        (Inherited, '\u{301}', Reference::LATIN),
        (Unknown, '\u{e000}', Reference::LATIN),
        // The two alphabets of Georgian.
        (Georgian, 'ა', place(Georgian)),
        (Georgian, '\u{10a0}', Reference(KHUTSURI)),
        (Georgian, '\u{2d00}', Reference(KHUTSURI)),
        (Georgian, '1', Reference::LATIN),
        // A script without reference characters.
        (Cuneiform, '\u{12000}', Reference::LATIN),
    ] {
        assert_eq!(Reference::of(script, c), reference, "{script:?} {c}");
    }
}

#[test]
fn a_scratch_fits_by_each_reference_as_a_fresh_one_does() {
    let faces = crate::test_fonts::bundled();
    let instance = || FaceInstance::new(faces[0].clone(), &[]);
    // The face has no Han, so its zones move the letter for Latin alone.
    let references = [Reference::LATIN, Reference::of(Script::Han, '一')];
    let fit = |instance: &FaceInstance, by, scratch: &mut FaceScratch| {
        let (x, mut out) = (instance.glyph('x').unwrap(), Vec::new());
        instance
            .fitted_outline(x, 13.0, Mode::Light(by), scratch, &mut out)
            .unwrap();
        out
    };
    let alone = references.map(|by| fit(&instance(), by, &mut FaceScratch::default()));
    assert_ne!(alone[0], alone[1]);
    let (used, mut scratch) = (instance(), FaceScratch::default());
    for _ in 0..2 {
        assert_eq!(references.map(|by| fit(&used, by, &mut scratch)), alone);
    }
}

#[test]
fn a_face_without_latin_letters_gives_latins_zones_by_what_it_has() {
    // Digits 700 units tall, the round ones 10 more, and letters of 600.
    let zones = |reference, covers: &dyn Fn(char) -> bool| {
        let mut load = |c: char, points: &mut Points| {
            let high = match c {
                '1' | '4' | '5' | '7' => 700.0,
                _ if c.is_ascii_digit() => 710.0,
                _ => 600.0,
            };
            points.load(&rectangles(&[(0.0, 0.0, 500.0, high)]));
            covers(c)
        };
        let globals = Globals::new(1000, Vec::new());
        let style = globals.style(reference, &mut Scratch::default(), &mut load);
        let zones = style.zones.iter().map(|zone| zone.reference);
        (zones.collect::<Vec<_>>(), style.standard)
    };
    let [adlam, thai] = [(Script::Adlam, '𞤀'), (Script::Thai, 'ก')];
    let [adlam, thai] = [adlam, thai].map(|(script, c)| Reference::of(script, c));
    let letter = |c| matches!(c, '𞤀'..='𞥋');
    let digits_too = |c: char| c.is_ascii_digit() || letter(c);
    assert_eq!(zones(Reference::LATIN, &digits_too).0, [710.0, 0.0]);
    assert_eq!(zones(Reference::LATIN, &letter), zones(adlam, &letter));
    assert_eq!(zones(adlam, &letter).0, [600.0, 0.0, 600.0, 0.0]);
    // Another script has none, nor has a face of pictures.
    assert_eq!(zones(thai, &digits_too), (vec![], None));
    assert_eq!(zones(Reference::LATIN, &|_| false), (vec![], None));
}

#[test]
fn snaps_a_bottom_edge_hint_into_its_zone() {
    // A −21 edge hint at position 11 has its bottom edge at −10, in the
    // baseline zone from −15 to 0, which puts it on pixel 0.
    let blues = Blues::new(&values(&[-15.0, 0.0, 480.0, 495.0], &[]), 16_000.0);
    let scale = 0.013;
    let mut commands = rectangles(&[(0.0, -10.0, 300.0, 300.0)]);
    let mut hints = Hints {
        stems: vec![Stem {
            horizontal: true,
            position: 11.0,
            width: -21.0,
        }],
        masks: Vec::new(),
    };
    assert!(by_hints(
        &mut commands,
        &mut hints,
        &blues,
        scale,
        &mut Scratch::default()
    ));
    assert_eq!(bounds(&commands).0, 0.0);
    // The fitted hint keeps its width, its edge now at 0.
    assert_eq!(
        (hints.stems[0].position, hints.stems[0].width),
        (21.0, -21.0)
    );
}

#[test]
fn fits_contours_of_coincident_points_in_linear_time() {
    // 200.000 points at one place, beside a bar: each point is looked at
    // a bounded number of times, so this takes milliseconds.
    let mut commands = vec![Command::Move([100.0, 100.0])];
    commands.extend((0..200_000).map(|_| Command::Line([100.0, 100.0])));
    commands.push(Command::Close);
    commands.extend(rectangles(&[(0.0, 0.0, 400.0, 70.0)]));
    let style = ScaledStyle::default();
    by_outline(
        &mut commands,
        1000.0,
        &style,
        0.016,
        &mut Scratch::default(),
    );
    assert!(ys(&commands).iter().all(|y| y.is_finite()));
}

#[test]
fn leaves_an_analysed_outline_that_is_not_finite_alone() {
    let style = ScaledStyle::default();
    let mut scratch = Scratch::default();
    let bits = |commands: &[Command]| -> Vec<[u32; 2]> {
        let points = points(commands).all;
        points
            .iter()
            .map(|p| [p.x, p.y].map(f32::to_bits))
            .collect()
    };
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (at, axis) in (0..4).flat_map(|at| [(at, 0), (at, 1)]) {
            let mut commands = rectangles(&[(0.0, 3.0, 400.0, 70.0)]);
            if let Command::Move(p) | Command::Line(p) = &mut commands[at] {
                p[axis] = value;
            }
            let before = bits(&commands);
            by_outline(&mut commands, 1000.0, &style, 0.011, &mut scratch);
            assert_eq!(bits(&commands), before, "{value} at {at}, axis {axis}");
        }
    }
}

#[test]
fn leaves_an_outline_alone_at_a_scale_without_a_grid() {
    let hints = Hints {
        stems: vec![Stem {
            horizontal: true,
            position: 10.0,
            width: 55.0,
        }],
        masks: Vec::new(),
    };
    let outline = rectangles(&[(0.0, 10.0, 300.0, 65.0)]);
    let (blues, style, mut scratch) =
        (Blues::default(), ScaledStyle::default(), Scratch::default());
    for scale in [0.0, -0.01, f32::NAN, f32::INFINITY] {
        // The stems of a fit before are gone too.
        by_outline(&mut outline.clone(), 1000.0, &style, 0.016, &mut scratch);
        assert_eq!(scratch.stems().len(), 1);
        let (mut commands, mut kept) = (outline.clone(), hints.clone());
        assert!(!by_hints(
            &mut commands,
            &mut kept,
            &blues,
            scale,
            &mut scratch
        ));
        assert!(scratch.stems().is_empty());
        by_outline(&mut commands, 1000.0, &style, scale, &mut scratch);
        assert!(scratch.stems().is_empty());
        assert_eq!(
            (commands, kept),
            (outline.clone(), hints.clone()),
            "{scale}"
        );
    }
}

#[test]
fn fits_stems_past_the_range_of_pixels_without_a_panic() {
    // The lower edge lies at −∞ pixels and the stem is ∞ wide, so the upper
    // edge's place is not a number.
    let blues = Blues::default();
    let mut commands = rectangles(&[(0.0, -100.0, 300.0, -40.0)]);
    let mut hints = Hints {
        stems: vec![Stem {
            horizontal: true,
            position: -100.0,
            width: 60.0,
        }],
        masks: Vec::new(),
    };
    assert!(by_hints(
        &mut commands,
        &mut hints,
        &blues,
        3e38,
        &mut Scratch::default()
    ));
}

/// A xorshift generator.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn coordinate(&mut self) -> f32 {
        match self.below(8) {
            // Repeats, which make axis-aligned steps and segments.
            0 => 0.0,
            1 => 500.0,
            _ => self.below(2001) as f32 - 1000.0,
        }
    }

    fn point(&mut self) -> [f32; 2] {
        [self.coordinate(), self.coordinate()]
    }
}

#[test]
fn fits_random_outlines_and_hints_within_a_pixel() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let instance = &bundled()[0];
    let units = instance.fit_globals().units_per_em();
    let blues = Blues::new(
        &values(&[-15.0, 0.0, 480.0, 495.0], &[-250.0, -240.0]),
        16_000.0,
    );
    let mut scratch = Scratch::default();
    for iteration in 0..4000 {
        let mut commands = Vec::new();
        for _ in 0..random.below(40) {
            commands.push(match random.below(6) {
                0 => Command::Move(random.point()),
                1 | 2 => Command::Line(random.point()),
                3 => Command::Quad(random.point(), random.point()),
                4 => Command::Cubic(random.point(), random.point(), random.point()),
                _ => Command::Close,
            });
        }
        let original = ys(&commands);
        let scale = [0.001, 0.009, 0.016, 0.023, 0.5][random.below(5) as usize];
        let mut hints = Hints::default();
        for _ in 0..random.below(12) {
            hints.stems.push(Stem {
                horizontal: random.below(4) != 0,
                position: random.coordinate(),
                width: [-21.0, -20.0, 0.0, 30.0, 77.0, 400.0][random.below(6) as usize],
            });
        }
        for _ in 0..random.below(4) {
            let mut mask = [0; MAX_STEMS / 8];
            mask[0] = random.next() as u8;
            mask[1] = random.next() as u8;
            let at = random.below(commands.len() as u64 + 1) as usize;
            hints.masks.push((at, mask));
        }
        hints.masks.sort_by_key(|mask| mask.0);
        let hinted = iteration % 2 == 0;
        // Latin's zones, and those of a script without letters here.
        let reference = match random.below(4) {
            0 => Reference(random.below(REFERENCES.len() as u64) as u8),
            _ => Reference::LATIN,
        };
        if !(hinted && by_hints(&mut commands, &mut hints, &blues, scale, &mut scratch)) {
            let style = instance.fit_style(reference).scaled(scale);
            by_outline(&mut commands, units, &style, scale, &mut scratch);
        }
        for (a, b) in original.iter().zip(ys(&commands)) {
            assert!(
                ((b - a) * scale).abs() <= 1.0 + 1e-3,
                "iteration {iteration} moved {a} to {b}"
            );
        }
    }
}

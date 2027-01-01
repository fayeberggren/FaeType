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

/// Raw `(x, y)` coordinates of `commands`, without deduplicating closing
/// vertices so comparisons before and after fitting stay aligned even if
/// fitting moves two distinct vertices onto the same pixel row.
fn raw_coords(commands: &[Command]) -> Vec<[f32; 2]> {
    let mut out = Vec::new();
    for command in commands {
        match *command {
            Command::Move(p) | Command::Line(p) => out.push(p),
            Command::Quad(c, p) => out.extend([c, p]),
            Command::Cubic(c0, c1, p) => out.extend([c0, c1, p]),
            Command::Close => {}
        }
    }
    out
}

/// The y coordinates of `commands`' points.
fn ys(commands: &[Command]) -> Vec<f32> {
    raw_coords(commands).into_iter().map(|p| p[1]).collect()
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
            for (a, b) in raw_coords(&plain).iter().zip(raw_coords(&fitted)) {
                assert_eq!(a[0], b[0], "glyph {glyph} moved horizontally");
                assert!(
                    ((b[1] - a[1]) * scale).abs() <= 1.0 + 1e-3,
                    "glyph {glyph} at {ppem} ppem moved {} to {}",
                    a[1],
                    b[1]
                );
            }
            for &[low, high] in scratch.fitted_stems() {
                let width = (high - low) * scale;
                assert!(
                    width > 0.0 && (whole(low * scale) || whole(high * scale)),
                    "glyph {glyph} at {ppem} ppem: a stem from {} to {} px (width {width})",
                    low * scale,
                    high * scale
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
    // Without zones, an "E"-like glyph of three bars and a stem keeps each
    // bar positive-width with at least one edge on the pixel grid (at 0,011
    // the bars are ~0,75–0,77 px, so unified DeadZone(0.15) keeps their exact
    // optical width anchored on one grid edge).
    let style = ScaledStyle::default();
    let mut commands = rectangles(&[
        (0.0, 0.0, 400.0, 70.0),
        (0.0, 215.0, 380.0, 283.0),
        (0.0, 430.0, 400.0, 500.0),
        (0.0, 0.0, 80.0, 500.0),
    ]);
    let mut scratch = Scratch::default();
    by_outline(&mut commands, 1000.0, &style, 0.011, &mut scratch);
    assert!(!scratch.stems().is_empty());
    for &[low, high] in scratch.stems() {
        let width = (high - low) * 0.011;
        assert!(
            width > 0.0 && (whole(low * 0.011) || whole(high * 0.011)),
            "{} to {} px (width {width})",
            low * 0.011,
            high * 0.011
        );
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
    // The baseline stem sits on pixel 0 at its optical width; the top bar's
    // upper edge, in the zone whose flat position is 480, lands on that
    // pixel, 6, with at least one edge on the grid and positive width.
    assert_eq!(px[0], 0.0);
    assert!(px[1] > 0.0 && (whole(px[0]) || whole(px[1])));
    assert!((px[5] - 6.0).abs() < 1e-3);
    assert!(px[5] - px[4] > 0.0 && (whole(px[4]) || whole(px[5])));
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
    assert_eq!((low * scale, high * scale), (8.6, 9.0));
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
        // Hangul, Hiragana, and Katakana have dedicated reference sets.
        (Hiragana, 'あ', place(Hiragana)),
        (Katakana, 'ア', place(Katakana)),
        (Hangul, '한', place(Hangul)),
        // Digits, punctuation, and signs that every script uses.
        (Arabic, '2', Reference::LATIN),
        (Han, '$', Reference::LATIN),
        // A comma, a digit, a lengthening stroke, and a mark of the text's
        // script or a few.
        (Arabic, '\u{60c}', place(Arabic)),
        (Arabic, '\u{662}', place(Arabic)),
        (Arabic, '\u{640}', place(Arabic)),
        (Hiragana, '\u{30fc}', place(Hiragana)),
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

#[test]
fn wavy_ribbon_and_inner_hole_curve_ownership() {
    // 1. Wavy S-curve ribbon mirroring glyphs 37362/15351: a 2 u wall at x = 940
    // and 3 u wall at x = 249. Curve extremum ownership must stay local so the
    // outer and inner walls never invert and every contour closes cleanly.
    let style = ScaledStyle::default();
    let mut ribbon = vec![
        Command::Move([249.0, 421.0]),
        Command::Cubic([477.0, 450.0], [705.0, 364.0], [940.0, 368.0]),
        Command::Line([940.0, 354.0]),
        Command::Cubic([705.0, 350.0], [477.0, 436.0], [249.0, 407.0]),
        Command::Close,
        // Inner hollow stripe (opposite winding) separated by 2 u at x = 940
        // and 3 u at x = 249.
        Command::Move([249.0, 418.0]),
        Command::Cubic([477.0, 447.0], [705.0, 361.0], [940.0, 366.0]),
        Command::Line([940.0, 356.0]),
        Command::Cubic([705.0, 352.0], [477.0, 438.0], [249.0, 410.0]),
        Command::Close,
    ];
    let scale = 16.0 / 1000.0;
    by_outline(&mut ribbon, 1000.0, &style, scale, &mut Scratch::default());
    let (y_940_outer_top, y_940_inner_top) = match (ribbon[1], ribbon[6]) {
        (Command::Cubic(_, _, p), Command::Cubic(_, _, q)) => (p[1], q[1]),
        _ => unreachable!(),
    };
    assert!(
        y_940_outer_top >= y_940_inner_top - 1e-4,
        "outer wall inverted below inner wall: {y_940_outer_top} < {y_940_inner_top}"
    );
    // 2. Opposite-winding inner hole curve: a geometric peak (y_ext > y0) on a
    // clockwise hole must still claim the peak control point rather than the
    // valley control point.
    let mut hole = vec![
        // Outer anticlockwise box.
        Command::Move([0.0, 0.0]),
        Command::Line([1000.0, 0.0]),
        Command::Line([1000.0, 1000.0]),
        Command::Line([0.0, 1000.0]),
        Command::Close,
        // Inner clockwise hole with an S-curve whose first half peaks upward.
        Command::Move([100.0, 400.0]),
        Command::Cubic([300.0, 600.0], [700.0, 200.0], [900.0, 400.0]),
        Command::Line([900.0, 800.0]),
        Command::Line([100.0, 800.0]),
        Command::Close,
    ];
    let mut pts = Points::default();
    pts.load(&hole);
    let mut segs = segments::Scratch::default();
    assert!(segs.find(&pts, 1.0, 4.0, |_| false));
    assert!(
        !segs.curves.is_empty(),
        "expected curve bindings for hole S-curve"
    );
    for cb in &segs.curves {
        let p0_y = pts.all[cb.pts[0] as usize].y;
        let seg = segs.all[cb.seg as usize];
        let pull_up = seg.pos > p0_y;
        if pull_up {
            // Peak control point (idx 1, y=600) must be claimed, not valley (idx 2, y=200).
            assert_ne!(cb.claimed & (1 << 1), 0, "peak control not claimed");
        } else {
            assert_ne!(cb.claimed & (1 << 2), 0, "valley control not claimed");
        }
    }
    by_outline(&mut hole, 1000.0, &style, scale, &mut Scratch::default());
    if let Command::Cubic(c0, c1, _) = hole[6] {
        assert!(c0[1] > c1[1], "hole S-curve folded: {c0:?} vs {c1:?}");
    }
}

#[test]
fn closed_contours_do_not_tear_under_autofit_or_cff_hintmask() {
    // 1. Autofit closing duplicate vertex (Glyf/CFF style Move(P0)...Cubic(..., P0), Close).
    let style = ScaledStyle::default();
    let mut auto = vec![
        Command::Move([100.0, 120.0]),
        Command::Line([100.0, 500.0]),
        Command::Line([400.0, 500.0]),
        Command::Cubic([450.0, 300.0], [300.0, 80.0], [100.0, 120.0]),
        Command::Close,
    ];
    by_outline(&mut auto, 1000.0, &style, 0.016, &mut Scratch::default());
    let (Command::Move(m), Command::Cubic(_, _, end)) = (auto[0], auto[3]) else {
        unreachable!()
    };
    assert_eq!(
        m[1], end[1],
        "autofit tore closed contour: {} != {}",
        m[1], end[1]
    );

    // 2. CFF mid-contour hintmask switch between Move and closing Cubic.
    let blues = Blues::new(&values(&[-15.0, 0.0, 480.0, 495.0], &[]), 16_000.0);
    let mut cff = vec![
        Command::Move([100.0, 10.0]),
        Command::Line([400.0, 10.0]),
        Command::Line([400.0, 488.0]),
        Command::Cubic([300.0, 490.0], [200.0, 40.0], [100.0, 10.0]),
        Command::Close,
    ];
    let mut m1 = [0; MAX_STEMS / 8];
    m1[0] = 0b1000_0000;
    let mut m2 = [0; MAX_STEMS / 8];
    m2[0] = 0b0100_0000;
    let mut hints = Hints {
        stems: vec![
            Stem {
                horizontal: true,
                position: 0.0,
                width: 60.0,
            },
            Stem {
                horizontal: true,
                position: 420.0,
                width: 68.0,
            },
        ],
        masks: vec![(0, m1), (2, m2)],
    };
    assert!(by_hints(
        &mut cff,
        &mut hints,
        &blues,
        0.013,
        &mut Scratch::default()
    ));
    let (Command::Move(m), Command::Cubic(_, _, end)) = (cff[0], cff[3]) else {
        unreachable!()
    };
    assert_eq!(
        m[1], end[1],
        "CFF hintmask tore closed contour: {} != {}",
        m[1], end[1]
    );
}

#[test]
fn blue_edge_barrier_separates_floating_dot_from_stem() {
    // At 14 ppem (scale = 0,014), simulate an 'i'/'j' x-height top at 540 u
    // (7,56 px -> blue zone 8,0 px) directly beneath a small dot stem at
    // [585, 650] u (8,19..9,10 px). Without the 0-width blue barrier, the dot
    // would round down to 8,0 px and weld onto the stem top.
    let globals = Globals::new(1000, Vec::new());
    let mut load = |c: char, points: &mut Points| {
        if c == 'x' {
            points.load(&rectangles(&[(0.0, 0.0, 400.0, 540.0)]));
            true
        } else {
            false
        }
    };
    let scale = 0.014;
    let mut scratch = Scratch::default();
    let style = globals
        .style(Reference::LATIN, &mut scratch, &mut load)
        .scaled(scale);
    let mut commands = rectangles(&[
        // Tall stem top ending at x-height (no horizontal stem of its own, just a blue-pinned top edge).
        (100.0, 0.0, 200.0, 540.0),
        // Floating dot right above the stem.
        (100.0, 585.0, 200.0, 650.0),
    ]);
    by_outline(&mut commands, 1000.0, &style, scale, &mut scratch);
    let stem_top = ys(&commands)[1] * scale;
    let dot_bottom = ys(&commands)[4] * scale;
    assert!(
        dot_bottom > stem_top + 0.01,
        "dot welded onto stem top: stem_top={stem_top}, dot_bottom={dot_bottom}"
    );
}

#[test]
fn global_dp_preserves_counters_and_bounds_upper_edge() {
    // A tight stack of 4 bars inside [0, 1000] u at 12 ppem with pinned outer
    // blue zones must keep every bar positive-width within its upper bound,
    // and overlapping multi-mask wrapper stems must solve cleanly via DAG.
    let blues = Blues::new(&values(&[-10.0, 0.0, 990.0, 1005.0], &[]), 16_000.0);
    let scale = 0.012;
    let mut commands = rectangles(&[
        (0.0, 0.0, 400.0, 60.0),
        (0.0, 300.0, 400.0, 360.0),
        (0.0, 600.0, 400.0, 660.0),
        (0.0, 930.0, 400.0, 995.0),
    ]);
    let mut hints = Hints {
        stems: vec![
            Stem {
                horizontal: true,
                position: 0.0,
                width: 60.0,
            },
            Stem {
                horizontal: true,
                position: 300.0,
                width: 60.0,
            },
            Stem {
                horizontal: true,
                position: 600.0,
                width: 60.0,
            },
            Stem {
                horizontal: true,
                position: 930.0,
                width: 65.0,
            },
            // Overlapping wrapper stem active in a separate mask (like CJK 鬱).
            Stem {
                horizontal: true,
                position: 300.0,
                width: 360.0,
            },
        ],
        masks: {
            let mut m0 = [0; MAX_STEMS / 8];
            m0[0] = 0b1111_0000;
            let mut m1 = [0; MAX_STEMS / 8];
            m1[0] = 0b1000_1000;
            vec![(0, m0), (15, m1)]
        },
    };
    let mut scratch = Scratch::default();
    assert!(by_hints(
        &mut commands,
        &mut hints,
        &blues,
        scale,
        &mut scratch
    ));
    let mut prev_hi = f32::NEG_INFINITY;
    for &[lo, hi] in scratch.stems().iter().filter(|[lo, hi]| hi - lo < 200.0) {
        assert!(hi > lo, "collapsed stem {lo}..{hi}");
        assert!(lo * scale >= prev_hi - 1e-3, "overlapping stems");
        prev_hi = hi * scale;
    }
    assert!(
        prev_hi <= 12.0 + 1e-3,
        "top edge blew past upper bound: {prev_hi}"
    );
}

#[test]
fn cff_std_hw_and_stem_snap_h_filter_zero_and_dedup() {
    use super::super::outline::cff::tests::cff1_private;
    use super::super::tables::cff::Cff;
    // Decode StdHW (op 10) = 31 and StemSnapH (op 12 12) = [0, 31, 67] (deltas 0, 31, 36).
    let int_op = |v: i32| vec![28, (v >> 8) as u8, v as u8];
    let mut fields = [int_op(31), vec![10]].concat();
    fields.extend([int_op(0), int_op(31), int_op(36), vec![12, 12]].concat());
    let table = cff1_private(&[vec![14]], &[], &[], &fields);
    let cff = Cff::parse(&table, false).unwrap();
    let decoded = cff.hint_values(&table, 0, &[]).unwrap();
    assert_eq!(decoded.std_hw, Some(31.0));
    assert_eq!(decoded.stem_snap_h, [0.0, 31.0, 67.0]);

    // Blues::new filters 0.0, negatives, NaN, infinities, clamps to limit,
    // deduplicates StdHW, and sorts ascending.
    let blues = Blues::new(
        &HintValues {
            std_hw: Some(31.0),
            stem_snap_h: vec![f32::NAN, -5.0, 0.0, 67.0, 31.0, 20000.0, f32::INFINITY],
            ..HintValues::default()
        },
        16_000.0,
    );
    assert_eq!(blues.stem_snap_h, [31.0, 67.0, 16_000.0]);
    // Sub-pixel stem never snaps upward across 1.0 px.
    let (w, is_int) = stem_width_snaps(0.85, &[70.0], 16.0 / 1000.0);
    assert!((w - 0.85).abs() < 1e-5 && !is_int);
    // Stem inside DeadZone(0.15) snaps cleanly to integer.
    let (w, is_int) = stem_width_snaps(1.12, &[70.0], 16.0 / 1000.0);
    assert_eq!((w, is_int), (1.0, true));
}

#[test]
fn hangul_kana_have_dedicated_blue_zones_and_greek_has_flat_bottom() {
    use Script::*;
    assert!(REFERENCES.len() < 63);
    for (script, sample) in [(Hangul, '한'), (Hiragana, 'あ'), (Katakana, 'ア')] {
        let r = Reference::of(script, sample);
        assert!(REFERENCES[usize::from(r.0)].scripts.contains(&script));
        let globals = Globals::new(1000, Vec::new());
        let mut load = |c: char, points: &mut Points| {
            let ok = super::super::unicode::props::get(c).script == script;
            if ok {
                points.load(&rectangles(&[(0.0, 0.0, 500.0, 800.0)]));
            }
            ok
        };
        let style = globals.style(r, &mut Scratch::default(), &mut load);
        assert!(
            !style.zones.is_empty() && style.standard.is_some(),
            "{script:?} got no zones or standard stem"
        );
    }
    let greek = Reference::of(Greek, 'α');
    let bottom = REFERENCES[usize::from(greek.0)]
        .zones
        .iter()
        .find(|z| !z.top && z.characters.contains('α'))
        .unwrap();
    assert!(bottom.characters.contains('κ') && bottom.characters.contains('ν'));
}

#[test]
fn optimality_certificate_matches_unconditional_dp() {
    // Non-conflicting stems where total_g < min_du must match solve_chain_dp_cold
    // exactly.
    let cases: &[&[(f32, f32, f32, bool)]] = &[
        &[
            (0.2, 0.9, 0.7, false),
            (4.1, 5.2, 1.0, true),
            (9.3, 10.6, 1.3, false),
        ],
        &[
            (1.0, 2.0, 1.0, true),
            (5.0, 6.0, 1.0, true),
            (9.0, 10.0, 1.0, true),
        ],
        &[(0.1, 1.3, 1.2, false), (6.8, 7.6, 0.8, false)],
    ];
    let mut dp = DpScratch::default();
    for &case in cases {
        let mut fast = Vec::new();
        let mut total_g = 0.0f32;
        let mut min_du = f32::INFINITY;
        let mut prev: Option<(f32, f32)> = None;
        let mut conflict = false;
        dp.specs.clear();
        dp.order.clear();
        for (i, &(lo, hi, w, is_int)) in case.iter().enumerate() {
            let ((fl, fh), du) = place_free_unary(lo, hi, w, is_int);
            fast.push((fl, fh));
            min_du = min_du.min(du);
            if let Some((phi, pfhi)) = prev {
                let g_raw = lo - phi;
                let g_fit = fl - pfhi;
                if g_raw <= 1.0 / 1024.0 || g_fit < g_raw.min(0.5) {
                    conflict = true;
                } else {
                    let dg = g_fit - g_raw;
                    total_g += LAMBDA_G * dg * dg;
                }
            }
            prev = Some((hi, fh));
            dp.order.push(i);
            dp.specs.push(StemSpec {
                low: lo,
                high: hi,
                raw_width: hi - lo,
                width: w,
                pinned: None,
                blue_low: None,
                blue_high: None,
            });
        }
        if !conflict && total_g < min_du - 1e-5 {
            solve_chain_dp_cold(&mut dp);
            for (a, b) in fast.iter().zip(&dp.solved) {
                assert!(
                    (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4,
                    "fast {a:?} != dp {b:?}"
                );
            }
        }
    }
}

#[test]
fn build_cands_includes_plus_two_anchor_just_below_integer() {
    let spec = StemSpec {
        low: 1.999_999,
        high: 3.999_999,
        raw_width: 2.0,
        width: 2.0,
        pinned: None,
        blue_low: None,
        blue_high: None,
    };
    let list = build_cands(&spec);
    let has_plus_two = (0..usize::from(list.len)).any(|i| (list.cands[i].0 - 3.0).abs() < 1e-5);
    assert!(
        has_plus_two,
        "expected lf + 2.0 = 3.0 candidate, got {:?}",
        &list.cands[..usize::from(list.len)]
    );

    let frac = StemSpec {
        low: 2.25,
        high: 2.999_999,
        raw_width: 0.75,
        width: 0.8,
        pinned: None,
        blue_low: None,
        blue_high: None,
    };
    let flist = build_cands(&frac);
    let has_hf_plus_two =
        (0..usize::from(flist.len)).any(|i| (flist.cands[i].1 - 4.0).abs() < 1e-5);
    assert!(
        has_hf_plus_two,
        "expected hf + 2.0 = 4.0 candidate, got {:?}",
        &flist.cands[..usize::from(flist.len)]
    );
}

#[test]
fn place_free_unary_evaluates_all_four_floor_ceil_anchors() {
    let ((fl, fh), _) = place_free_unary(1.51, 4.49, 3.40, false);
    assert!(
        (fl - 1.0).abs() < 1e-5 && (fh - 4.40).abs() < 1e-5,
        "expected (1.0, 4.40), got ({fl}, {fh})"
    );
}

#[test]
fn both_blue_preserves_optical_stroke_and_baseline() {
    // Thin stroke (0.38 px) with both edges mapped to 0.0 keeps width 0.38 at baseline 0.0.
    let (thin, _, bl, bh) = super::place_both_blue(0.05, 0.43, 0.38, 0.38, false, 0.0, 0.0);
    assert_eq!(thin, (0.0, 0.38));
    assert_eq!((bl, bh), (Some(0.0), None));
    // Light stroke (0.60 px) spanning zones 0 and 1 keeps optical width 0.60 (never bloated to 1.0).
    let (light, _, bl, bh) = super::place_both_blue(0.05, 0.65, 0.60, 0.60, false, 0.0, 1.0);
    assert!((light.1 - light.0 - 0.60).abs() < 1e-5);
    assert!(bl.is_some() || bh.is_some());
    // Medium stroke (1.40 px) spanning zones 0 and 1 keeps optical width 1.40 (never crushed to 1.0).
    let (med, _, bl, bh) = super::place_both_blue(0.05, 1.45, 1.40, 1.40, false, 0.0, 1.0);
    assert!((med.1 - med.0 - 1.40).abs() < 1e-5);
    assert!(bl.is_some() || bh.is_some());
    // Tall body span (4.50 px, 0.50 / 4.50 = 11.1% <= 15%) pins both zones 0 and 5.
    let (body, du, bl, bh) = super::place_both_blue(0.05, 4.55, 4.50, 4.50, false, 0.0, 5.0);
    assert_eq!(body, (0.0, 5.0));
    assert!(du.is_infinite() && bl.is_none() && bh.is_none());
}

#[test]
fn overshoot_suppressed_zone_rounds_optical_midpoint() {
    let style = super::globals::Style {
        zones: vec![
            super::globals::Zone {
                top: false,
                reference: 0.0,
                overshoot: -12.0,
            },
            super::globals::Zone {
                top: true,
                reference: 496.0,
                overshoot: 508.0,
            },
        ],
        standard: None,
        reach: 25.0,
    };
    let scaled = style.scaled(0.011);
    assert_eq!(scaled.place(0.0, false, false), Some(0.0));
    // Midpoint 502 * 0.011 = 5.522 -> 6.0 (whereas raw reference 496 * 0.011 = 5.456 -> 5.0).
    assert_eq!(scaled.place(496.0, true, false), Some(6.0));
    let blues = Blues::new(&values(&[-12.0, 0.0, 496.0, 508.0], &[]), 1000.0);
    assert_eq!(blues.place(0.0, false, 0.011), Some(0.0));
    assert_eq!(blues.place(496.0, true, 0.011), Some(6.0));
}

#[test]
fn pixel_row_contrast_separates_bleeding_and_adjacent_stems() {
    // Same-row fractional bleed costs strictly more than adjacent rows with an empty gap.
    let bleed = super::pair_cost(0.8, 1.3, 0.4, 0.8, 0.9, 1.3);
    let adj = super::pair_cost(0.8, 1.3, 0.5, 0.9, 1.1, 1.5);
    let sep = super::pair_cost(0.8, 1.3, 0.0, 0.4, 2.0, 2.4);
    assert!(bleed > adj, "bleed={bleed} should exceed adj={adj}");
    assert!(adj > sep, "adj={adj} should exceed sep={sep}");
    // Mixed thick/thin stem pair with zero empty row costs more than separated rows.
    let mixed_tight = super::pair_cost(1.0, 1.6, 0.0, 1.0, 1.0, 1.4);
    let mixed_open = super::pair_cost(1.0, 1.6, 0.0, 1.0, 2.0, 2.4);
    assert!(
        mixed_tight > mixed_open,
        "mixed_tight={mixed_tight} should exceed mixed_open={mixed_open}"
    );
}

#[test]
fn row_contrast_cost_clamps_thin_stems_and_orders_bleed() {
    // Thin stem [1.5, 1.8] clamped to 0.30 (<= 0.35) against [2.0, 3.0] must cost 0.0.
    assert_eq!(super::row_contrast_cost(0.5, 0.2, 1.5, 1.8, 2.0, 3.0), 0.0);
    // Same-row bleed (k < c_a) > adjacent sub-pixel rows > separated rows (0.0).
    let bleed = super::row_contrast_cost(0.5, 0.1, 0.4, 0.8, 0.9, 1.3);
    let adj = super::row_contrast_cost(0.5, 0.2, 0.5, 0.9, 1.1, 1.5);
    let sep = super::row_contrast_cost(0.5, 1.6, 0.0, 0.4, 2.0, 2.4);
    assert!(bleed > adj, "bleed={bleed} should exceed adj={adj}");
    assert!(adj > sep && sep == 0.0, "adj={adj}, sep={sep}");
    // Descender negative coordinates behave identically to shifted positive coordinates.
    let neg_bleed = super::row_contrast_cost(0.5, 0.1, -2.6, -2.2, -2.1, -1.7);
    let neg_sep = super::row_contrast_cost(0.5, 1.6, -3.0, -2.6, -1.0, -0.6);
    assert!(
        (neg_bleed - bleed).abs() < 1e-5 && neg_sep == 0.0,
        "neg_bleed={neg_bleed} vs bleed={bleed}, neg_sep={neg_sep}"
    );
    // NaN inputs return 0.0 rather than falling through to the cold penalty path.
    assert_eq!(
        super::row_contrast_cost(f32::NAN, 0.2, 0.4, 0.8, 0.9, 1.3),
        0.0
    );
    assert_eq!(
        super::row_contrast_cost(0.5, f32::NAN, 0.4, 0.8, 0.9, 1.3),
        0.0
    );
}

#[test]
fn solve_dag_cold_refreshes_cur_i_across_multiple_below_neighbours() {
    // Masks: A=1, B=2, C=4. Stems 0 (mask A) and 1 (mask B) both precede stem 2
    // (mask A|B) and do not share a mask with each other, so below_bits[2] == {0, 1}.
    // Stem 0 is strongly stressed against stem 2 at unary and pushes stem 2 up;
    // stem 1 must then compare against stem 2's refreshed choice, never its stale one.
    let specs = vec![
        StemSpec {
            low: 0.40,
            high: 0.80,
            raw_width: 0.40,
            width: 0.40,
            pinned: None,
            blue_low: None,
            blue_high: None,
        },
        StemSpec {
            low: 1.00,
            high: 1.40,
            raw_width: 0.40,
            width: 0.40,
            pinned: None,
            blue_low: None,
            blue_high: None,
        },
        StemSpec {
            low: 1.70,
            high: 2.10,
            raw_width: 0.40,
            width: 0.40,
            pinned: None,
            blue_low: None,
            blue_high: None,
        },
    ];
    let masks = vec![1u64, 2, 1 | 2];
    let mut dp = DpScratch {
        specs,
        masks,
        order: vec![0, 1, 2],
        ..DpScratch::default()
    };
    solve_dag_cold(&mut dp, true, &[0, 1, 2], &[]);
    // No pair in the co-active graph (0,2) and (1,2) may overlap.
    assert!(dp.solved[2].0 >= dp.solved[0].1 - 1e-4, "{:?}", dp.solved);
    assert!(dp.solved[2].0 >= dp.solved[1].1 - 1e-4, "{:?}", dp.solved);
}

//! Unit tests of the SVG renderer: values and path data, style, the
//! rendering of each feature against hand-computed pixels, the subset the
//! design leaves out, embedded images, and the limits.

use super::style::{self, ColorValue, Declarations, Literal, Paint, Property};
use super::tree::Reader;
use super::*;
use crate::bitmap::tests::{broken_png, jpeg_gray, jpeg_gray_of, png, solid};
use crate::compress::crc32;
use crate::outline::Command;
use crate::paint::Picture;

/// `svg` drawn at one device pixel per CSS pixel into `width` × `height`.
fn draw(svg: &str, width: u32, height: u32) -> Picture {
    try_draw(svg, width, height).expect("the document draws")
}

fn try_draw(svg: &str, width: u32, height: u32) -> Result<Picture, Error> {
    draw_within(&Limits::DEFAULT, svg, width, height)
}

fn draw_within(limits: &Limits, svg: &str, width: u32, height: u32) -> Result<Picture, Error> {
    let document = SvgDocument::parse(svg.as_bytes(), limits)?;
    let area = Raster {
        x: 0,
        y: 0,
        width,
        height,
    };
    document.render(&crate::paint::IDENTITY, area)
}

/// The RGBA8 of pixel (`x`, `y`) in the atlas encoding.
fn at(p: &Picture, x: u32, y: u32) -> [u8; 4] {
    let i = 4 * (y * p.width + x) as usize;
    p.pixels[i..i + 4].try_into().unwrap()
}

/// A document of `body` in a 20 × 20 viewport.
fn doc(body: &str) -> String {
    format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
             width="20" height="20">{body}</svg>"#
    )
}

#[test]
fn reads_colors() {
    let rgba = |c: [f32; 4]| Some(ColorValue::from(Literal::Rgba(c)));
    assert_eq!(style::color("red", false), rgba([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(style::color("ReD", false), rgba([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(
        style::color("#0f08", false),
        rgba([0.0, 1.0, 0.0, 136.0 / 255.0])
    );
    assert_eq!(
        style::color("hsl(120, 100%, 25%)", false),
        rgba([0.0, 0.5, 0.0, 1.0])
    );
    // SVG 1.1's ICC colours are not CSS colours.
    assert_eq!(
        style::color("red icc-color(acmecmyk, 0.11, 0.48, 0.83, 0.00)", false),
        None
    );
    // The comma form takes all numbers or all percentages.
    assert_eq!(style::color("rgba(0, 50%, 0, 0.5)", false), None);
    assert_eq!(
        style::color("rgb(0 50% 0 / 50%)", false),
        rgba([0.0, 0.5, 0.0, 0.5])
    );
    assert_eq!(
        style::color("rgba(0, 127, 0, 50%)", false),
        rgba([0.0, 127.0 / 255.0, 0.0, 0.5])
    );
    assert_eq!(
        style::color("RebeccaPurple", false),
        rgba([0.4, 0.2, 0.6, 1.0])
    );
    for hue in ["90", "90deg", "100grad", "0.25turn", "-270DEG"] {
        assert_eq!(
            style::color(&format!("hsl({hue}, 100%, 50%)"), false),
            rgba([0.5, 1.0, 0.0, 1.0]),
            "{hue}"
        );
        assert_eq!(
            style::color(&format!("hwb({hue} 20% 40%)"), false),
            rgba([0.4, 0.6, 0.2, 1.0]),
            "{hue}"
        );
    }
    assert_eq!(
        style::color("hsl(3.14159265358979rad 100 25 / .5)", false).map(|c| match c.literal {
            Some(Literal::Rgba(c)) => c.map(|v| (v * 1000.0).round()),
            _ => panic!("{c:?}"),
        }),
        Some([0.0, 500.0, 500.0, 500.0])
    );
    // Whiteness and blackness past the whole give a grey in their ratio.
    assert_eq!(
        style::color("hwb(0 60 180 / 50%)", false),
        rgba([0.25, 0.25, 0.25, 0.5])
    );
    // A whiteness or blackness below 0 counts as it stands.
    assert_eq!(
        style::color("hwb(30 -20% 0%)", false),
        rgba([1.0, 0.4, 0.0, 1.0])
    );
    // `none` is 0 in the syntax without commas.
    assert_eq!(
        style::color("rgb(none 100% none/none)", false),
        rgba([0.0, 1.0, 0.0, 0.0])
    );
    for invalid in [
        "#0f00ff00f",
        "rgb(none, 0, 0)",
        "rgb(0, 0)",
        "rgb(0, 0, 0,)",
        "rgb(0, 0, 0, 0, 0)",
        "rgb(0, 0, 0 / 1)",
        "rgb(0, 0 0)",
        "rgb(0 0 0 1)",
        "rgb(0 0 0 / 1 1)",
        "rgb(0 0 0 /)",
        "rgb(0 0 90deg)",
        "rgb(1px 0 0)",
        "rgb()",
        "hsl(90, 100, 50)",
        "hsl(90%, 100%, 50%)",
        "hsl(90turns 100% 50%)",
        "hwb(90, 20%, 40%)",
        "lch(50% 30 90)",
    ] {
        assert_eq!(style::color(invalid, false), None, "{invalid}");
    }
    assert_eq!(
        style::color("currentcolor", false),
        Some(Literal::Current.into())
    );
    // Palette entries only in SVG-in-OpenType documents.
    let palette = |entries: &[u16], literal| {
        Some(ColorValue {
            entries: (!entries.is_empty()).then(|| entries.into()),
            literal,
        })
    };
    let red = Some(Literal::Rgba([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(style::color("var(--color2, red)", true), palette(&[2], red));
    assert_eq!(
        style::color("var(--color2, var(--a, VAR( --color0 ,red) ) )", true),
        palette(&[2, 0], red)
    );
    assert_eq!(style::color("var(--color2)", false), palette(&[], None));
    assert_eq!(style::color("var(--color02)", true), palette(&[], None));
    assert_eq!(style::color("var(--color2, var(a, red))", true), None);
    // At most 32 entries.
    let nested = |n: usize| format!("{}red{}", "var(--color1,".repeat(n), ")".repeat(n));
    assert_eq!(
        style::color(&nested(32), true),
        palette(&[1; 32], red),
        "32 entries"
    );
    assert_eq!(style::color(&nested(33), true), None, "33 entries");
}

/// A `var()` in the fallback of another, 100.000 deep, takes no stack to
/// read, copy, resolve, or drop: a call for each level would pass the
/// thread's.
#[test]
fn reads_variables_nested_to_any_depth() {
    let red = format!("{}red{}", "var(--a,".repeat(100_000), ")".repeat(100_000));
    let svg = doc(&format!(
        r#"<g fill="{red}" style="stroke:{red}"><rect width="20" height="20"/></g>"#
    ));
    assert_eq!(at(&draw(&svg, 20, 20), 10, 10), [255, 0, 0, 255]);
}

#[test]
fn reads_lengths_transforms_and_view_boxes() {
    use units::*;
    assert_eq!(length("1in").unwrap().resolve(Axis::X, [0.0, 0.0]), 96.0);
    assert_eq!(length("2em").unwrap().resolve(Axis::X, [0.0, 0.0]), 32.0);
    assert_eq!(length("50%").unwrap().resolve(Axis::Y, [10.0, 30.0]), 15.0);
    assert_eq!(length("1e1").unwrap().value, 10.0);
    assert_eq!(length("1e"), None);
    assert_eq!(
        transform("translate(1 2) scale(2)"),
        Some([2.0, 0.0, 0.0, 2.0, 1.0, 2.0])
    );
    assert_eq!(
        transform("rotate(90 1 1)").map(|m| m.map(|v| v.round() + 0.0)),
        Some([0.0, 1.0, -1.0, 0.0, 2.0, 0.0])
    );
    assert_eq!(transform("scale(1, 2, 3)"), None);
    assert_eq!(view_box("0 0 10 -1"), None);
    // xMaxYMid meet of a 10 × 10 box in a 40 × 20 viewport: scale 2,
    // pushed right.
    let ratio = aspect_ratio("xMaxYMid meet").unwrap();
    assert_eq!(
        fit([0.0, 0.0, 10.0, 10.0], ratio, [0.0, 0.0, 40.0, 20.0]),
        Some([2.0, 0.0, 0.0, 2.0, 20.0, 0.0])
    );
    for malformed in ["bogus", "", "defer", "xMidYMid cover", "none meet x"] {
        assert_eq!(aspect_ratio(malformed), None, "{malformed}");
    }
}

#[test]
fn reads_numbers_as_the_nearest_double() {
    let check = |text: &str| {
        let parsed: f64 = text.parse().unwrap();
        let read = units::number(text).map(f64::to_bits);
        assert_eq!(read, Some(parsed.to_bits()), "{text}");
    };
    for text in [
        "-0",
        "+.5",
        "7.",
        "0.1",
        "-.3e1",
        "2E-3",
        "000000000000000001.5",
        // The most digits that fit a double, one more, and an exact tie.
        "999999999999999",
        "99999999.9999999",
        "9007199254740993",
        "1234567890.123456789",
        "0.000000000000001",
        "184467440737095516160",
        "1e-400",
        "1.7976931348623157e308",
    ] {
        check(text);
    }
    for whole in [0_u64, 7, 63, 1_234, 99_999, 87_654_321] {
        for fraction in (0..10_000_000).step_by(9_973) {
            check(&format!("{whole}.{fraction}"));
            check(&format!("-{whole}.{fraction:07}"));
        }
    }
    for text in ["", "-", ".", "+.", "e5", "1e400", "1e+", "1 2"] {
        assert_eq!(units::number(text), None, "{text}");
    }
}

/// The commands of path data `d`.
fn outline(d: &str) -> Vec<Command> {
    path::parse(d, usize::MAX).commands
}

#[test]
fn reads_path_data_up_to_its_first_error() {
    let commands = outline("M 1 2 3 4 l 1 1 z L 0 0 H 5 v 1");
    assert_eq!(
        commands,
        vec![
            Command::Move([1.0, 2.0]),
            Command::Line([3.0, 4.0]),
            Command::Line([4.0, 5.0]),
            Command::Close,
            // A drawing command after a close starts at the closed start.
            Command::Move([1.0, 2.0]),
            Command::Line([0.0, 0.0]),
            Command::Line([5.0, 0.0]),
            Command::Line([5.0, 1.0]),
        ]
    );
    // An incomplete parameter set ends the path after the complete ones.
    assert_eq!(
        outline("M 10,10 L 20,20,30"),
        vec![Command::Move([10.0, 10.0]), Command::Line([20.0, 20.0])]
    );
    assert!(outline("L 1 1").is_empty());
    // Numbers run together, and arc flags need no separators.
    assert_eq!(outline("M0.6.5"), vec![Command::Move([0.6, 0.5])]);
    let arc = outline("M 0 0 a 5 5 0 0110 0");
    assert!(matches!(arc.last(), Some(Command::Cubic(_, _, [x, y])) if *x == 10.0 && *y == 0.0));
    // A radius too small to reach is scaled up: a half circle of radius 5.
    let bounds = path::bounds(&outline("M 0 0 A 1 1 0 0 1 10 0"), |p| p).unwrap();
    assert!(
        (bounds[1] + 5.0).abs() < 0.01 && bounds[3].abs() < 1e-6,
        "{bounds:?}"
    );
    // One so large that the arc's start on the ellipse rounds to no direction
    // makes a line.
    assert_eq!(
        outline("M 0 0 A 1e308 1e308 0 0 1 1e-20 0"),
        [Command::Move([0.0; 2]), Command::Line([1e-20, 0.0])]
    );
}

#[test]
fn boxes_reach_the_extremes_of_curves() {
    let two = 1.5 * 3f64.sqrt();
    for (path, expected) in [
        ("M0 0Q5 10 10 0", [0.0, 0.0, 10.0, 5.0]),
        // One control point beyond the ends, the first or the second.
        ("M0 0C3 9 4 0 6 0", [0.0, 0.0, 6.0, 4.0]),
        ("M0 0C2 0 3 -9 6 0", [0.0, -4.0, 6.0, 0.0]),
        // Extremes on either side.
        ("M0 0C0 9 6 -9 6 0", [0.0, -two, 6.0, two]),
    ] {
        let b = path::bounds(&outline(path), |p| p).unwrap();
        let near = b.iter().zip(expected).all(|(v, e)| (v - e).abs() < 1e-9);
        assert!(near, "{path}: {b:?}");
    }
}

/// The shape of path data `d`.
fn path_shape(d: &str) -> path::Shape {
    path::Shape::Path(Box::new(path::parse(d, usize::MAX)))
}

#[test]
fn boxes_reach_the_extremes_of_arcs_and_count_them_at_a_quarter_turn_a_cubic() {
    let user = units::Length::user;
    let circle = path::Shape::Circle(Box::new([0.0, 0.0, 1000.0].map(user)));
    // An ellipse of radii 1.000 and 300 turned by 30°, from its tip, and a
    // piece of a circle too short to reach further than its ends.
    let turned = "M 866.0254037844386 500 A 1000 300 30 1 1 -866.0254037844386 -500 \
                  A 1000 300 30 1 1 866.0254037844386 500";
    let across = (750_000f64 + 22_500.0).sqrt();
    let down = (250_000f64 + 67_500.0).sqrt();
    for (shape, segments, expected) in [
        (circle, 6, [-1000.0, -1000.0, 1000.0, 1000.0]),
        (path_shape(turned), 5, [-across, -down, across, down]),
        (
            path_shape("M 6 8 A 10 10 0 0 0 8 6"),
            2,
            [6.0, 6.0, 8.0, 8.0],
        ),
    ] {
        let bounds = |segments| {
            let limits = Limits {
                segments,
                ..Limits::DEFAULT
            };
            shape.bounds([0.0; 2], &mut render::Room::new(&limits, [0; 2]))
        };
        let b = bounds(segments).unwrap().unwrap();
        // Beside the rounding of points of up to 1.000 to f32.
        let near = b.iter().zip(expected).all(|(v, e)| (v - e).abs() < 2e-4);
        assert!(near, "{b:?} for {expected:?}");
        assert_eq!(
            bounds(segments - 1),
            Err(Error::Limit("path segments drawn"))
        );
    }
}

/// The outline of `shape` under `transform`.
fn geometry(shape: &path::Shape, transform: &crate::paint::Affine) -> Vec<Command> {
    let mut room = render::Room::new(&Limits::DEFAULT, [0; 2]);
    let commands = shape.geometry([0.0; 2], transform, &mut room).unwrap();
    commands.into_owned()
}

#[test]
fn cuts_arcs_into_as_few_cubics_as_keep_the_curve_and_its_length_at_a_scale() {
    // The cubics of `commands`, each from the point before it, in f64.
    let cubics = |commands: &[Command]| {
        let f = |p: [f32; 2]| [f64::from(p[0]), f64::from(p[1])];
        let mut current = [0.0; 2];
        let mut out = Vec::new();
        for command in commands {
            match *command {
                Command::Move(p) | Command::Line(p) => current = f(p),
                Command::Cubic(a, b, p) => {
                    out.push([current, f(a), f(b), f(p)]);
                    current = f(p);
                }
                Command::Quad(..) | Command::Close => {}
            }
        }
        out
    };
    let at = |c: &[[f64; 2]; 4], t: f64| {
        let u = 1.0 - t;
        let w = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
        [0, 1].map(|i| (0..4).map(|j| w[j] * c[j][i]).sum::<f64>())
    };
    // The length of `curve` over 0 to 1: that of its chords over equal steps
    // falls short with the square of the step.
    let length = |curve: &dyn Fn(f64) -> [f64; 2]| {
        let chords = |n: u32| {
            let points: Vec<_> = (0..=n)
                .map(|i| curve(f64::from(i) / f64::from(n)))
                .collect();
            let chord = |w: &[[f64; 2]]| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            points.windows(2).map(chord).sum::<f64>()
        };
        (4.0 * chords(256) - chords(128)) / 3.0
    };
    let circle = path::Shape::Circle(Box::new([0.0, 0.0, 1000.0].map(units::Length::user)));
    let turn = " A 1000 1000 0 0 1 -1000 0 A 1000 1000 0 0 1 1000 0";
    // Three quarters of an ellipse turned by 30°, and a quarter about the tip
    // of a thin one.
    let turned = "M 866.0254037844386 500 A 1000 300 30 1 1 150 -259.8076211353316";
    let tip = "M 707.1067811865476 -70.71067811865476 A 1000 100 0 0 1 \
               707.1067811865476 70.71067811865476";
    // Each with its smaller radius beside 1.000, its angle, the first
    // parameter in turns, and the quarters of a turn it runs.
    for (shape, ry, angle, start, quarters) in [
        (circle, 1000.0, 0f64, 0.0, 4),
        (path_shape(&format!("M 1000 0{turn}")), 1000.0, 0.0, 0.0, 4),
        (
            path_shape(&format!("M 1000 0{}", turn.repeat(10))),
            1000.0,
            0.0,
            0.0,
            40,
        ),
        (path_shape(turned), 300.0, 30.0, 0.0, 3),
        (path_shape(tip), 100.0, 0.0, -0.125, 1),
    ] {
        let arc = |turns: f64| {
            let (y, x) = (std::f64::consts::TAU * turns).sin_cos();
            [1000.0 * x, ry * y]
        };
        let true_length: f64 = (0..quarters)
            .map(|q| length(&|t| arc(start + 0.25 * (f64::from(q) + t))))
            .sum();
        let (sin, cos) = angle.to_radians().sin_cos();
        // Cubics of a quarter of a turn serve radii that add up to 57,3 px,
        // one for each, and halves of a cubic 64 times those that it does.
        for (radii, pieces) in [
            (57.0, 1),
            (58.0, 2),
            (57.0 * 64.0, 2),
            (58.0 * 64.0, 4),
            (57.0 * 4096.0, 4),
            (58.0 * 4096.0, 8),
            // As close as they come.
            (1e9, 8),
        ] {
            let scale = radii / f64::from(quarters) / 1000.0;
            let commands = geometry(&shape, &[0.0, scale, -scale, 0.0, 9.0, 9.0]);
            let cubics = cubics(&commands);
            assert_eq!(cubics.len(), pieces * quarters as usize, "{radii} px");
            // Beside the rounding of points of up to 1.000 to f32.
            for c in &cubics {
                for i in 0..=64 {
                    let [x, y] = at(c, f64::from(i) / 64.0);
                    let (x, y) = (cos * x + sin * y, cos * y - sin * x);
                    // How far along the ray from the centre the ellipse lies.
                    let off = x.hypot(y) * (1.0 - 1.0 / (x / 1000.0).hypot(y / ry)).abs();
                    assert!(
                        off * scale <= 1.0 / 64.0 + 2e-4 * scale,
                        "{off} at {radii} px"
                    );
                }
            }
            let excess = cubics.iter().map(|c| length(&|t| at(c, t))).sum::<f64>() - true_length;
            assert!(
                excess * scale <= 1.0 / 32.0 + 1e-6 * true_length * scale,
                "{excess} at {radii} px"
            );
        }
    }
    // A rounded rect has a move, four sides, four corners, and a close, as
    // the tree counts it.
    assert_eq!(
        path::rect(0.0, 0.0, 100.0, 50.0, 10.0, 5.0).commands.len(),
        10
    );
    // Commands about an arc stay as they are.
    let commands = geometry(
        &path_shape("M9 9H8 A1 1 0 0 1 9 9 Q1 2 3 4 A1 1 0 0 1 4 5 Z"),
        &[1e9, 0.0, 0.0, 1e9, 0.0, 0.0],
    );
    assert_eq!(commands.len(), 1 + 1 + 8 + 1 + 8 + 1);
    assert_eq!(
        commands[..2],
        [Command::Move([9.0; 2]), Command::Line([8.0, 9.0])]
    );
    assert_eq!(commands[10], Command::Quad([1.0, 2.0], [3.0, 4.0]));
    assert_eq!(commands[19], Command::Close);
}

#[test]
fn sizes_the_document_by_its_view_box() {
    let size = |attributes: &str| {
        let svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" {attributes}/>"#);
        SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT)
            .expect("the document parses")
            .size()
    };
    for (sides, expected) in [
        ("", [100.0, 200.0]),
        (r#"width="50" height="50""#, [50.0, 50.0]),
        // One side gives the other by the ratio.
        (r#"width="50""#, [50.0, 100.0]),
        (r#"height="50""#, [25.0, 50.0]),
        (r#"width="50%""#, [50.0, 100.0]),
        (r#"width="50" height="100%""#, [50.0, 200.0]),
        (r#"width="50" height="tall""#, [50.0, 100.0]),
        (r#"width="-50%" height="50""#, [25.0, 50.0]),
    ] {
        assert_eq!(
            size(&format!(r#"viewBox="0 0 100 200" {sides}"#)),
            expected,
            "{sides}"
        );
    }
    assert_eq!(size(r#"width="50""#), [50.0, 100.0]);
    assert_eq!(size(r#"width="50%" height="30""#), [50.0, 30.0]);
}

#[test]
fn fills_shapes_in_their_colours() {
    let p = draw(
        &doc(r##"<rect x="5" y="5" width="10" height="10" fill="#00ff00"/>"##),
        20,
        20,
    );
    assert_eq!(at(&p, 4, 10), [0, 0, 0, 0]);
    assert_eq!(at(&p, 5, 10), [0, 255, 0, 255]);
    assert_eq!(at(&p, 14, 14), [0, 255, 0, 255]);
    assert_eq!(at(&p, 15, 14), [0, 0, 0, 0]);
    // A half-covered column.
    let p = draw(
        &doc(r#"<rect x="5.5" y="0" width="5" height="20"/>"#),
        20,
        20,
    );
    assert_eq!(at(&p, 5, 3)[3], 128);
}

#[test]
fn cascades_style() {
    // A style declaration wins over its attribute; inherit takes the
    // parent's value; fill inherits.
    let svg = doc(
        r##"<g fill="#0000ff"><rect width="10" height="20" fill="red" style="fill: #00ff00"/>
           <rect x="10" width="10" height="20" style="fill: inherit"/></g>"##,
    );
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 5, 5), [0, 255, 0, 255]);
    assert_eq!(at(&p, 15, 5), [0, 0, 255, 255]);
    // currentColor inherits as a keyword, taking the child's colour.
    let svg = doc(
        r##"<g fill="currentColor" color="red"><rect width="20" height="20" color="#00ff00"/></g>"##,
    );
    assert_eq!(at(&draw(&svg, 20, 20), 5, 5), [0, 255, 0, 255]);
    // mix-blend-mode has no presentation attribute.
    let svg = doc(r##"<rect width="20" height="20" fill="#ff0000"/>
           <rect width="20" height="20" fill="#00ff00" mix-blend-mode="multiply"/>"##);
    assert_eq!(at(&draw(&svg, 20, 20), 5, 5), [0, 255, 0, 255]);
    let svg = doc(r##"<rect width="20" height="20" fill="#ff0000"/>
           <rect width="20" height="20" fill="#00ff00" style="mix-blend-mode: multiply"/>"##);
    assert_eq!(at(&draw(&svg, 20, 20), 5, 5), [0, 0, 0, 255]);
}

#[test]
fn important_declarations_win() {
    let filled = |attributes: &str| {
        let svg = doc(&format!(r#"<rect width="20" height="20" {attributes}/>"#));
        at(&draw(&svg, 20, 20), 5, 5)
    };
    let (green, red) = ([0, 255, 0, 255], [255, 0, 0, 255]);
    for style in [
        "fill:#0f0 !important;fill:red",
        "fill:red;fill:#0f0!important;fill:red",
        "fill:red !important;fill:#0f0 !important",
        "fill:#0f0 ! important;fill:red",
        "fill:#0f0 !/**/ImPortant ;fill:red",
        // One that does not parse is ignored with its importance.
        "fill:#0f0;fill:bogus !important",
        "fill:#0f0;fill:red !notable",
        // No comment starts inside quotes.
        "font-family:'/*';fill:#0f0",
    ] {
        assert_eq!(filled(&format!(r#"style="{style}""#)), green, "{style}");
    }
    // A presentation attribute has no importance to declare.
    let attribute = r##"fill="#0f0 !important""##;
    assert_eq!(filled(attribute), [0, 0, 0, 255]);
    assert_eq!(filled(r#"fill="red" style="fill:lime !""#), red);
}

#[test]
fn styles_match_names_and_keywords_in_either_case() {
    let mut reader = Reader::new(true);
    let mut declared = |style: &str| {
        let mut declarations = Declarations::default();
        declarations.declare_style(style, &mut reader);
        declarations
    };
    for lower in [
        "fill:none",
        "stroke:url(#Id) none",
        "color:var(--color1, red)",
        "fill-rule:evenodd",
        "clip-rule:nonzero",
        "stroke-linecap:round",
        "stroke-linejoin:bevel",
        "stroke-dasharray:none",
        "stroke-width:2px",
        "color-interpolation:linearrgb",
        "color-interpolation-filters:srgb",
        "visibility:hidden",
        "clip-path:url('#Id')",
        "mask:none",
        "filter:none",
        "filter:blur(2px)",
        "display:none",
        "mix-blend-mode:multiply",
        "isolation:isolate",
        "mask-type:alpha",
        "vector-effect:non-scaling-stroke",
        "overflow:visible",
        "opacity:inherit",
    ] {
        // Ids and custom properties keep their case.
        let upper = lower
            .to_ascii_uppercase()
            .replace("#ID", "#Id")
            .replace("--COLOR", "--color");
        assert_ne!(declared(lower), Declarations::default(), "{lower}");
        assert_eq!(declared(&upper), declared(lower), "{upper}");
    }
    let both = declared("filter:none; fill:Context-Fill; filter:URL(#a) Url(#B)").0;
    let urls = ["a", "B"].map(|name| reader.ids.id(name));
    assert_eq!(
        both,
        [
            Property::filter(Some(Some(urls.into()))),
            Property::fill(Some(Paint::None))
        ],
        "each property once"
    );
    // Attribute names are XML's, which do not fold.
    let p = draw(&doc(r#"<path d="M0 0h20v20H0z" FILL="red"/>"#), 20, 20);
    assert_eq!(at(&p, 5, 5), [0, 0, 0, 255]);
    let p = draw(&doc(r#"<path d="M0 0h20v20H0z" fill="NONE"/>"#), 20, 20);
    assert_eq!(at(&p, 5, 5), [0, 0, 0, 0]);
}

#[test]
fn draws_use_symbol_and_nested_viewports() {
    let svg = doc(
        r##"<defs><symbol id="s" viewBox="0 0 2 2"><rect width="1" height="1"/></symbol></defs>
           <use href="#s" x="10" width="10" height="10"/>
           <svg x="0" y="10" width="5" height="5"><rect width="20" height="20" fill="red"/></svg>"##,
    );
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 12, 2), [0, 0, 0, 255]);
    assert_eq!(at(&p, 17, 2), [0, 0, 0, 0]);
    // The nested viewport clips its content.
    assert_eq!(at(&p, 2, 12), [255, 0, 0, 255]);
    assert_eq!(at(&p, 7, 12), [0, 0, 0, 0]);
    // A use of its own ancestor draws nothing past the cycle.
    let svg = doc(r##"<g id="g"><rect width="5" height="5"/><use href="#g" x="10"/></g>"##);
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 2, 2)[3], 255);
    assert_eq!(at(&p, 12, 2)[3], 0);
}

#[test]
fn boxes_what_a_use_draws_at_the_size_the_use_gives_it() {
    // A symbol whose content fills its viewport: 10 × 5 units through the
    // use, the whole 20 × 20 at its own size. The clip keeps the box's left
    // half, the mask's region its top half.
    let defs = r##"<clipPath id="c" clipPathUnits="objectBoundingBox">
             <rect width=".5" height="1"/></clipPath>
           <mask id="m" x="0" y="0" width="1" height=".5">
             <rect width="20" height="20" fill="#fff"/></mask>"##;
    let filled = |body: &str| {
        let p = draw(&doc(&format!("{defs}{body}")), 20, 20);
        [(2, 1), (7, 1), (2, 4), (7, 4)].map(|(x, y)| at(&p, x, y)[3] == 255)
    };
    let content = r##"<rect width="100%" height="100%" fill="#00ff00"/>"##;
    let symbol = format!(r#"<symbol id="s">{content}</symbol>"#);
    for (effect, expected) in [
        (r##"clip-path="url(#c)""##, [true, false, true, false]),
        (r##"mask="url(#m)""##, [true, true, false, false]),
    ] {
        let sized = r##"width="10" height="5" href="#s""##;
        assert_eq!(
            filled(&format!("{symbol}<use {sized} {effect}/>")),
            expected,
            "{effect} on the use"
        );
        assert_eq!(
            filled(&format!("{symbol}<g {effect}><use {sized}/></g>")),
            expected,
            "{effect} on its parent"
        );
        for kind in ["symbol", "svg"] {
            assert_eq!(
                filled(&format!(
                    r#"<defs><{kind} id="s" {effect}>{content}</{kind}></defs><use {sized}/>"#
                )),
                expected,
                "{effect} on the {kind}"
            );
        }
    }
    // Two sizes of one symbol have a box each.
    let p = draw(
        &doc(&format!(
            r##"{defs}{symbol}
               <use width="10" height="5" href="#s" clip-path="url(#c)"/>
               <use y="10" width="20" height="5" href="#s" clip-path="url(#c)"/>"##
        )),
        20,
        20,
    );
    assert_eq!([4, 5].map(|x| at(&p, x, 2)[3]), [255, 0]);
    assert_eq!([9, 10].map(|x| at(&p, x, 12)[3]), [255, 0]);
}

#[test]
fn boxes_a_use_that_another_use_draws_where_it_translates_it() {
    let p = draw(
        &doc(r##"<clipPath id="c" clipPathUnits="objectBoundingBox">
                   <rect width=".5" height="1"/></clipPath>
                 <defs><rect id="r" width="8" height="8"/><use id="u" href="#r" x="10"/></defs>
                 <use href="#u" clip-path="url(#c)"/>"##),
        20,
        20,
    );
    assert_eq!([9, 10, 13, 14].map(|x| at(&p, x, 2)[3]), [0, 255, 255, 0]);
}

#[test]
fn boxes_a_switch_as_the_child_it_draws() {
    // The first child draws, 10 units wide; the box of both is 20.
    let defs = r##"<clipPath id="c" clipPathUnits="objectBoundingBox">
             <rect width=".5" height="1"/></clipPath>
           <mask id="m" width=".5" height="1" x="0" y="0">
             <rect width="20" height="20" fill="#fff"/></mask>
           <filter id="f" width=".5" height="1" x="0" y="0"><feOffset/></filter>"##;
    let children = r##"<rect systemLanguage="x" y="10" width="20" height="10"/>
           <g transform="translate(2)"><rect width="10" height="5"/></g>
           <rect x="15" width="5" height="20"/>"##;
    for effect in ["clip-path", "mask", "filter"] {
        let id = &effect[..1];
        for body in [
            format!(r##"<switch {effect}="url(#{id})">{children}</switch>"##),
            format!(r##"<g {effect}="url(#{id})"><switch>{children}</switch></g>"##),
        ] {
            let p = draw(&doc(&format!("{defs}{body}")), 20, 20);
            assert_eq!(
                [1, 2, 6, 7].map(|x| at(&p, x, 2)[3]),
                [0, 255, 255, 0],
                "{body}"
            );
        }
    }
}

#[test]
fn paints_gradients_and_patterns() {
    let svg = doc(
        r##"<linearGradient id="g" gradientUnits="userSpaceOnUse" x1="0" x2="20">
             <stop offset="0" stop-color="#000"/><stop offset="1" stop-color="#fff"/>
           </linearGradient>
           <linearGradient id="h" href="#g" spreadMethod="repeat" x2="10"/>
           <rect width="20" height="10" fill="url(#g)"/>
           <rect y="10" width="20" height="10" fill="url(#h)"/>"##,
    );
    let p = draw(&svg, 20, 20);
    // At pixel 9's centre t = 0,475: sRGB-encoded interpolation, then the
    // atlas encoding of an opaque colour, which keeps it.
    assert_eq!(at(&p, 9, 5)[0], (0.475f64 * 255.0).round() as u8);
    // The template's stops, repeating every 10 pixels.
    assert_eq!(at(&p, 14, 15)[0], at(&p, 4, 15)[0]);
    let svg = doc(
        r##"<pattern id="p" patternUnits="userSpaceOnUse" width="4" height="4">
             <rect width="2" height="2" fill="#00ff00"/></pattern>
           <rect width="20" height="20" fill="url(#p)"/>"##,
    );
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 9, 9), [0, 255, 0, 255]);
    assert_eq!(at(&p, 10, 9), [0, 0, 0, 0]);
    assert_eq!(at(&p, 10, 10), [0, 0, 0, 0]);
    assert_eq!(at(&p, 13, 13), [0, 255, 0, 255]);
}

#[test]
fn malformed_values_of_paint_servers_and_filters_count_as_absent() {
    let same = |malformed: &str, absent: &str| {
        let [malformed, absent] = [malformed, absent].map(|body| draw(&doc(body), 20, 20));
        assert!(malformed.pixels == absent.pixels);
        assert!(malformed.pixels.iter().any(|&v| v != 0));
    };
    let stops = r#"<stop stop-color="red"/><stop offset="1" stop-color="blue"/>"#;
    let rect = |id: &str| format!(r#"<rect width="20" height="20" fill="url(#{id})"/>"#);
    // A focal point falls back to the centre.
    let radial = |focus: &str| {
        format!(
            r#"<radialGradient id="g" cx=".2" cy=".3" {focus}>{stops}</radialGradient>{}"#,
            rect("g")
        )
    };
    same(&radial(r#"fx="bad" fy="1 2" fr="x""#), &radial(""));
    // Each attribute falls back to the template's.
    let linear = |own: &str| {
        format!(
            r##"<linearGradient id="t" gradientUnits="userSpaceOnUse" x1="2" x2="8" y2="4"
                  gradientTransform="rotate(9)" spreadMethod="reflect">{stops}</linearGradient>
                <linearGradient id="g" href="#t" {own}/>{}"##,
            rect("g")
        )
    };
    same(
        &linear(
            r#"gradientUnits="user" x1="foo" x2="" y2="4 4"
               gradientTransform="turn(9)" spreadMethod="mirror""#,
        ),
        &linear(""),
    );
    let focal = |own: &str| {
        format!(
            r##"<radialGradient id="t" fx=".7" fy=".6" fr=".1">{stops}</radialGradient>
                <radialGradient id="g" href="#t" {own}/>{}"##,
            rect("g")
        )
    };
    same(&focal(r#"fx="bad" fy="bad" fr="bad""#), &focal(""));
    let pattern = |own: &str| {
        format!(
            r##"<pattern id="t" patternUnits="userSpaceOnUse" x="1" width="8" height="6"
                  patternContentUnits="objectBoundingBox" patternTransform="scale(.5)"
                  viewBox="0 0 4 4" preserveAspectRatio="xMinYMin slice">
                  <rect width="2" height="2" fill="red"/></pattern>
                <pattern id="g" href="#t" {own}/>{}"##,
            rect("g")
        )
    };
    same(
        &pattern(
            r#"patternUnits="user" x="a" width="b" patternContentUnits="box"
               patternTransform="none" viewBox="0 0 4" preserveAspectRatio="fill""#,
        ),
        &pattern(""),
    );
    // A primitive's side falls back to the region's.
    let flood = |sides: &str| {
        format!(
            r##"<filter id="f" x="0" y="0" width="1" height="1">
                  <feFlood flood-color="red" {sides}/></filter>
                <rect x="4" y="2" width="14" height="16" filter="url(#f)"/>"##
        )
    };
    same(
        &flood(r#"x="foo" y="4" width="8" height="foo""#),
        &flood(r#"y="4" width="8""#),
    );
}

#[test]
fn pattern_tiles_meet_without_seams_between_pixels() {
    let p = draw(
        &doc(
            r##"<pattern id="p" patternUnits="userSpaceOnUse" width="5" height="5">
                 <rect width="5" height="5" fill="#00ff00"/></pattern>
               <rect width="20" height="20" fill="url(#p)" transform="translate(.5 .25)"/>"##,
        ),
        20,
        20,
    );
    for y in 1..20 {
        for x in 1..20 {
            assert_eq!(at(&p, x, y), [0, 255, 0, 255], "({x}, {y})");
        }
    }
}

#[test]
fn pattern_tiles_larger_than_the_picture_draw_at_their_scale() {
    // Tiles of a side in units at 100 pixels a unit, whose corners meet at
    // the picture's centre: a square at each tile's first corner, and one
    // at its last corner that lies half a unit past it. The document may
    // draw as many path segments as it has, those of its two rects, of 5 each,
    // and of the tile, of 8, and 8 more: a tile for each.
    let limits = Limits {
        segments: 8,
        ..Limits::DEFAULT
    };
    let area = Raster {
        x: 0,
        y: 0,
        width: 20,
        height: 20,
    };
    let pattern = |side: f64, transform: &str, opacity: f32| {
        let last = side - 0.05;
        let svg = doc(&format!(
            r##"<g transform="translate(10 10) {transform} scale(100)">
                  <pattern id="p" patternUnits="userSpaceOnUse" width="{side}" height="{side}">
                    <path d="M0 0H.05V.05H0" fill="#ff0000"/>
                    <path d="M{last} {last}h.5v.5h-.5" fill="#0000ff"/>
                  </pattern>
                  <rect x="-1" y="-1" width="1" height="2" fill="url(#p)" fill-opacity="{opacity}"/>
                  <rect y="-1" width="1" height="2" fill="url(#p)" fill-opacity="{opacity}"/></g>"##
        ));
        let document = SvgDocument::parse(svg.as_bytes(), &limits).unwrap();
        document
            .render(&crate::paint::IDENTITY, area)
            .unwrap_or_else(|e| panic!("a tile of {side} units: {e:?}"))
    };
    let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 255]);
    // 30, 3.000, 4.097, and 100.000 pixels.
    for side in [0.3, 30.0, 40.97, 1000.0] {
        let p = pattern(side, "", 1.0);
        for y in 0..20 {
            for x in 0..20 {
                let expected = match (x, y) {
                    (5..10, 5..10) => blue,
                    (10..15, 10..15) => red,
                    _ => [0; 4],
                };
                assert_eq!(at(&p, x, y), expected, "({x}, {y}), {side} units");
            }
        }
        let p = pattern(side, "rotate(90)", 0.5);
        let alpha = [(7, 7), (12, 7), (7, 12), (12, 12)].map(|(x, y)| at(&p, x, y)[3]);
        assert_eq!(alpha, [0, 128, 128, 0], "{side} units");
    }
    // Tiles past an image's side whose corners meet in a tile likewise.
    let p = draw(
        &doc(
            r##"<pattern id="p" patternUnits="userSpaceOnUse" x="10" y="10" width="5000"
                  height="5000"><path d="M0 0H5000V5000H0" fill="url(#q)"/></pattern>
                <pattern id="q" patternUnits="userSpaceOnUse" x="5" y="5" width="5000"
                  height="5000"><path d="M0 0H5000V5000H0" fill="#0000ff"/></pattern>
                <rect width="20" height="20" fill="url(#p)"/>"##,
        ),
        20,
        20,
    );
    assert!((0..20).all(|i| at(&p, i, i) == blue));
    // So do tiles far along the plane, farther than a double places.
    for (x, scale) in [("-1e12", 100.0), ("1e19", 100.0), ("1e300", 1.0)] {
        let p = draw(
            &doc(&format!(
                r##"<g transform="scale({scale})"><pattern id="p" x="{x}" width="5000"
                      height="5000" patternUnits="userSpaceOnUse">
                      <rect width="5000" height="5000" fill="#0000ff"/></pattern>
                    <rect width="20" height="20" fill="url(#p)"/></g>"##
            )),
            20,
            20,
        );
        assert_eq!(at(&p, 10, 10), blue, "at {x}, {scale} pixels a unit");
    }
    // Under a filter the region it reads shows, which may lie past the
    // picture: the square at the corner, moved in from 30 pixels left.
    let p = draw(
        &doc(
            r##"<pattern id="p" patternUnits="userSpaceOnUse" x="-30" width="5000" height="5000">
                 <rect width="5" height="5" fill="#ff0000"/></pattern>
               <filter id="f" x="0" y="0" width="1" height="1"><feOffset dx="40"/></filter>
               <rect x="-40" width="60" height="20" fill="url(#p)" filter="url(#f)"/>"##,
        ),
        20,
        20,
    );
    assert_eq!(
        [9, 10, 14, 15].map(|x| at(&p, x, 2)),
        [[0; 4], red, red, [0; 4]]
    );
}

#[test]
fn parts_of_pattern_tiles_take_the_work_of_what_they_show() {
    // 12 discs with a shadow each, whose filters' regions take 8,8 million
    // pixel operations of the 14,4 million a 100 pixel picture may: run
    // whole for each of four parts, they would pass it.
    let shadows: String = (0..12)
        .map(|i| {
            format!(
                r##"<circle cx="{}" cy="80" r="70" filter="url(#f)"/>"##,
                80 + 2 * i
            )
        })
        .collect();
    let picture = |tiles: &str| {
        let svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                  <filter id="f"><feDropShadow stdDeviation="4" dx="2" dy="2"/></filter>{tiles}
                  <rect width="100" height="100" fill="url(#p)"/></svg>"##
        );
        let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
        let area = Raster {
            x: 0,
            y: 0,
            width: 100,
            height: 100,
        };
        let work = document.picture_work(&crate::paint::IDENTITY, area);
        (work, document.render(&crate::paint::IDENTITY, area))
    };
    // A tile with a corner at the pixel (`at`, `at`).
    let tile = |id: &str, at: u32, side: u32, body: &str| {
        format!(
            r##"<pattern id="{id}" patternUnits="userSpaceOnUse" x="{at}" y="{at}"
                  width="{side}" height="{side}">{body}</pattern>"##
        )
    };
    let full = |id: &str| format!(r##"<path d="M0 0H9999V9999H0" fill="url(#{id})"/>"##);
    let blue = r##"<path d="M0 0H9999V9999H0" fill="#0000ff"/>"##;
    // Two halves, red from 100 on.
    let halves = format!(r##"{blue}<path d="M100 0H9999V9999H100" fill="#ff0000"/>"##);
    let clipped = format!(
        r##"<clipPath id="c"><path d="M0 0H9999V9999H0"/></clipPath>
            <g clip-path="url(#c)">{}</g>"##,
        full("q")
    );
    // Parts of four tiles, the discs in the tile, in a tile inside it,
    // beside one of which each part shows its own pixels, in a group or not,
    // and beside one in a tile inside it.
    let alone = tile("p", 50, 180, &shadows);
    let inside = tile("p", 50, 400, &full("q")) + &tile("q", 0, 180, &shadows);
    let beside = tile("p", 50, 180, &(full("q") + &shadows)) + &tile("q", 10, 1000, &halves);
    let grouped = tile("p", 50, 180, &(clipped + &shadows)) + &tile("q", 10, 1000, &halves);
    let within = tile("p", 50, 180, &full("q"))
        + &tile("q", 5, 500, &(full("r") + &shadows))
        + &tile("r", 930, 1000, &halves);
    // Dashes whose compilation for each part, as each shows its own pixels
    // of the tile beside them, would pass it.
    let ring =
        r##"<circle cx="60" cy="60" r="90" fill="none" stroke="#000" stroke-dasharray="2 1"/>"##;
    let disc = r##"<circle cx="80" cy="80" r="70"/>"##;
    let dashed =
        tile("p", 50, 180, &(full("q") + &ring.repeat(64) + disc)) + &tile("q", 0, 180, blue);
    let (clear, black) = ([0; 4], [0, 0, 0, 255]);
    let (sea, red) = ([0, 0, 255, 255], [255, 0, 0, 255]);
    for (tiles, corners) in [
        (alone, [clear, clear]),
        (inside, [black, clear]),
        (beside, [red, sea]),
        (grouped, [red, sea]),
        (within, [red, sea]),
        (dashed, [sea, sea]),
    ] {
        let (work, drawn) = picture(&tiles);
        assert!(work.unwrap() < 11_700_000, "{tiles}");
        let drawn = drawn.unwrap();
        // The first tile's last pixel, one near the last tile's first, and
        // one on its discs.
        let [last, first] = corners;
        assert_eq!(
            [49, 62, 99].map(|i| at(&drawn, i, i)),
            [last, first, black],
            "{tiles}"
        );
    }
    // Tiles inside a tile's parts draw for the parts alone, not for the
    // 3.000 pixels between them.
    let deep = tile("p", 10, 3000, &full("q")) + &tile("q", 10, 3000, blue);
    let (work, drawn) = picture(&deep);
    assert!(work.unwrap() < 300_000);
    let drawn = drawn.unwrap();
    assert!((0..100).all(|i| at(&drawn, i, i) == sea));
}

#[test]
fn pattern_tiles_of_whole_pixels_but_for_rounding_stay_sharp() {
    // 0,07 × 100 is 7,000000000000001 in doubles.
    let p = draw(
        &doc(
            r##"<pattern id="p" width=".07" height=".07"><path d="M0 0h1v7H0z"/></pattern>
               <rect width="100" height="100" fill="url(#p)"/>"##,
        ),
        20,
        20,
    );
    for x in 0..20 {
        let expected = if x % 7 == 0 { 255 } else { 0 };
        assert_eq!(at(&p, x, 10)[3], expected, "column {x}");
    }
}

#[test]
fn spread_methods_repeat_the_whole_gradient_vector() {
    // Stops inside the vector: red up to 0,4, blue from 0,6, over 10 pixels.
    let gradient = |method: &str, stops: &str| {
        draw(
            &doc(&format!(
                r##"<linearGradient id="g" gradientUnits="userSpaceOnUse" x2="10"
                      spreadMethod="{method}">{stops}</linearGradient>
                    <rect width="20" height="20" fill="url(#g)"/>"##
            )),
            20,
            20,
        )
    };
    let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 255]);
    let inner = r#"<stop offset=".4" stop-color="red"/><stop offset=".6" stop-color="blue"/>"#;
    let p = gradient("repeat", inner);
    assert_eq!([1, 8, 11, 18].map(|x| at(&p, x, 5)), [red, blue, red, blue]);
    let p = gradient("reflect", inner);
    assert_eq!([1, 8, 11, 18].map(|x| at(&p, x, 5)), [red, blue, blue, red]);
    // Coinciding stops part the vector in two colours.
    let edge = r#"<stop offset=".5" stop-color="red"/><stop offset=".5" stop-color="blue"/>"#;
    let p = gradient("repeat", edge);
    assert_eq!([1, 8, 11, 18].map(|x| at(&p, x, 5)), [red, blue, red, blue]);
    // A radial gradient repeats from its focal circle to its end circle.
    let p = draw(
        &doc(&format!(
            r##"<radialGradient id="g" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="10"
                  spreadMethod="repeat">{inner}</radialGradient>
                <rect width="20" height="20" fill="url(#g)"/>"##
        )),
        20,
        20,
    );
    assert_eq!([1, 8, 11, 18].map(|x| at(&p, x, 0)), [red, blue, red, blue]);
}

#[test]
fn strokes_and_fills_far_from_the_origin_meet() {
    // `f32` holds both ends, but not the way back to the picture.
    let far = |path: &str| {
        let body = format!(r#"<g transform="translate(-100000007)"><path {path}/></g>"#);
        draw(&doc(&body), 20, 20)
    };
    let stroke = far(r#"d="M100000008 10h16" stroke="black" stroke-width="4""#);
    assert_eq!(stroke, far(r#"d="M100000008 8h16v4h-16z""#));
    assert_eq!(
        [0, 1, 16, 17].map(|x| at(&stroke, x, 10)[3]),
        [0, 255, 255, 0]
    );
}

#[test]
fn lengths_past_the_largest_f32_draw_as_that_does() {
    for (body, covered) in [
        (
            r#"<rect x="-E" y="6" width="2E" height="8"/>"#,
            [true, true],
        ),
        (r#"<path d="M5 6HEV14H5z"/>"#, [false, true]),
        (r#"<path d="M-E -EHEV10H-Ez"/>"#, [true, false]),
        (r#"<ellipse cx="10" cy="10" rx="E" ry="4"/>"#, [true, true]),
        (
            r#"<path d="M-E 10HE" stroke="black" stroke-width="8"/>"#,
            [true, true],
        ),
        (
            r#"<line x1="-E" y1="10" x2="E" y2="10" stroke="black" stroke-width="8"/>"#,
            [true, true],
        ),
        (
            r#"<path d="M0 10H20" stroke="black" stroke-width="E"/>"#,
            [true, true],
        ),
        (
            r#"<path d="M0 8H20" stroke="black" stroke-width="16" stroke-dasharray="5 E"/>"#,
            [true, false],
        ),
    ] {
        for exponent in ["37", "39", "300"] {
            let body = body.replace("2E", &format!("2e{exponent}"));
            let p = draw(&doc(&body.replace('E', &format!("1e{exponent}"))), 20, 20);
            assert_eq!(
                [(2, 8), (12, 12)].map(|(x, y)| at(&p, x, y)[3] == 255),
                covered,
                "{body}, {exponent}"
            );
        }
    }
}

#[test]
fn shapes_past_the_coordinate_limit_keep_their_slopes() {
    let filled = |body: &str, points: [(u32, u32); 4]| {
        let p = draw(&doc(body), 20, 20);
        points.map(|(x, y)| at(&p, x, y)[3] == 255)
    };
    // The triangle under y = x / 2, its corner far past 2²² px, straight
    // and as a curve's chord.
    for size in [1e7, 1e9, 1e30] {
        assert_eq!(
            filled(
                &format!(r#"<path d="M0 0L{size} {}V20H0z"/>"#, size / 2.0),
                [(1, 4), (16, 9), (16, 5), (8, 2)]
            ),
            [true, true, false, false],
            "{size}"
        );
    }
    // A band along y = x from one far corner to the other: as a stroke, as
    // a rotated rect, and as a rotated clip of a nested viewport.
    let band = [(10, 10), (3, 3), (4, 16), (16, 4)];
    let kept = [true, true, false, false];
    let far = 16_777_216;
    assert_eq!(
        filled(
            &format!(r#"<path d="M-{far} -{far}L{far} {far}" stroke="black" stroke-width="8"/>"#),
            band
        ),
        kept
    );
    let rect = r#"x="-9e6" y="-4" width="18e6" height="8""#;
    assert_eq!(
        filled(&format!(r#"<rect {rect} transform="rotate(45)"/>"#), band),
        kept
    );
    assert_eq!(
        filled(
            &format!(
                r#"<g transform="rotate(45)"><svg {rect}>
                     <circle cx="9e6" cy="4" r="99"/></svg></g>"#
            ),
            band
        ),
        kept
    );
    // A circle whose far side is past the limit runs straight down x = 5.
    assert_eq!(
        filled(
            r#"<circle cx="8000005" cy="10" r="8000000"/>"#,
            [(6, 1), (18, 18), (4, 1), (3, 18)]
        ),
        [true, true, false, false]
    );
}

#[test]
fn shapes_far_past_the_coordinate_limit_draw_as_near_ones_do() {
    // A band across the picture whose ends lie past where `f32` places
    // whole pixels: filled, stroked, and clipping.
    for band in [
        r#"<rect x="-SIZE" y="6" width="2SIZE" height="8" TURN/>"#,
        r#"<path d="M-SIZE 10HSIZE" stroke="black" stroke-width="8" TURN/>"#,
        r#"<path d="M-SIZE 10HSIZE" stroke="black" stroke-width="8"
             vector-effect="non-scaling-stroke" TURN/>"#,
        r##"<clipPath id="c"><rect x="-SIZE" y="6" width="2SIZE" height="8" TURN/></clipPath>
            <rect width="20" height="20" clip-path="url(#c)"/>"##,
    ] {
        let band = band.replace("TURN", r#"transform="rotate(20 10 10)""#);
        let [near, far] = ["000", "000000000"].map(|zeros| {
            let body = band.replace("2SIZE", &format!("2{zeros}"));
            draw(&doc(&body.replace("SIZE", &format!("1{zeros}"))), 20, 20)
        });
        assert_eq!(
            [(10, 10), (2, 0)].map(|(x, y)| at(&near, x, y)[3]),
            [255, 0]
        );
        let apart = near.pixels.iter().zip(&far.pixels);
        assert!(apart.clone().all(|(a, b)| a.abs_diff(*b) <= 2), "{band}");
    }
}

#[test]
fn composites_opacity_clips_and_masks() {
    let svg = doc(
        r##"<clipPath id="c"><rect width="10" height="20"/><rect x="15" width="5" height="20"/></clipPath>
           <mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="20" height="10">
             <rect width="20" height="20" fill="#fff"/></mask>
           <rect width="20" height="20" fill="#00ff00" clip-path="url(#c)" mask="url(#m)"/>
           <rect width="20" height="20" fill="#0000ff" opacity="0" />"##,
    );
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 5, 5), [0, 255, 0, 255]);
    // Outside the clip's union, and outside the mask's region.
    assert_eq!(at(&p, 12, 5), [0, 0, 0, 0]);
    assert_eq!(at(&p, 17, 5), [0, 255, 0, 255]);
    assert_eq!(at(&p, 5, 15), [0, 0, 0, 0]);
    // A missing clip path clips nothing; a missing mask hides.
    let p = draw(
        &doc(r#"<rect width="20" height="20" clip-path="url(#none)"/>"#),
        20,
        20,
    );
    assert_eq!(at(&p, 5, 5)[3], 255);
    let p = draw(
        &doc(r#"<rect width="20" height="20" mask="url(#none)"/>"#),
        20,
        20,
    );
    assert_eq!(at(&p, 5, 5)[3], 0);
    // One shape's is that of its fill, or of its stops.
    let faded = |fill: &str, opacity: &str| {
        let stops =
            r#"<linearGradient id="g"><stop stop-color="red"/><stop offset="1"/></linearGradient>"#;
        let shape = format!(r#"{stops}<path d="M2 1l17 5-9 12z" fill="{fill}" {opacity}/>"#);
        draw(&doc(&shape), 20, 20).pixels
    };
    for fill in ["#a51", "url(#g)"] {
        let own = faded(fill, r#"fill-opacity=".4""#);
        assert_eq!(faded(fill, r#"opacity=".4""#), own, "{fill}");
        assert_ne!(faded(fill, ""), own, "{fill}");
    }
    // Group opacity applies once to overlapping content.
    let p = draw(
        &doc(
            r#"<g opacity="0.5"><rect width="20" height="20"/><rect width="20" height="20"/></g>"#,
        ),
        20,
        20,
    );
    assert_eq!(at(&p, 5, 5)[3], 128);
}

#[test]
fn clips_a_use_in_a_clip_path_by_its_own_clip_and_its_shapes() {
    // The pixels of row 2 and column 2 a clip path of `body` keeps.
    let kept = |body: &str| {
        let p = draw(
            &doc(&format!(
                r##"<clipPath id="left"><rect width="10" height="20"/></clipPath>
                    <clipPath id="top"><rect width="20" height="10"/></clipPath>
                    <clipPath id="half" clipPathUnits="objectBoundingBox">
                      <rect width=".5" height="1"/></clipPath>
                    {body}
                    <rect width="20" height="20" fill="#00ff00" clip-path="url(#c)"/>"##
            )),
            20,
            20,
        );
        [(2, 2), (7, 2), (12, 2), (17, 2), (2, 12), (12, 12)].map(|(x, y)| at(&p, x, y)[3] == 255)
    };
    // The shape's own clip path.
    let target = r##"<defs><rect id="r" width="20" height="20" clip-path="url(#left)"/></defs>"##;
    assert_eq!(
        kept(&format!(
            r##"{target}<clipPath id="c"><use href="#r"/></clipPath>"##
        )),
        [true, true, false, false, true, false]
    );
    // Both the shape's and the `use`'s.
    assert_eq!(
        kept(&format!(
            r##"{target}<clipPath id="c"><use href="#r" clip-path="url(#top)"/></clipPath>"##
        )),
        [true, true, false, false, false, false]
    );
    // The shape's takes its user space, which the `use`'s x and its own
    // transform move, and the `use`'s one that x moves.
    assert_eq!(
        kept(
            r##"<defs><rect id="r" width="20" height="20" transform="translate(5)"
                  clip-path="url(#left)"/></defs>
                <clipPath id="c"><use href="#r" x="5"/></clipPath>"##
        ),
        [false, false, true, true, false, true]
    );
    assert_eq!(
        kept(
            r##"<defs><rect id="r" width="20" height="20"/></defs>
                <clipPath id="c"><use href="#r" x="5" clip-path="url(#left)"/></clipPath>"##
        ),
        [false, true, true, false, false, true]
    );
    // Each takes the shape's box in its element's user space.
    assert_eq!(
        kept(
            r##"<defs><rect id="r" x="5" width="10" height="20" clip-path="url(#half)"/></defs>
                <clipPath id="c"><use href="#r" x="-5"/></clipPath>"##
        ),
        [true, false, false, false, true, false]
    );
    assert_eq!(
        kept(
            r##"<defs><rect id="r" width="10" height="20" transform="translate(5)"/></defs>
                <clipPath id="c"><use href="#r" clip-path="url(#half)"/></clipPath>"##
        ),
        [false, true, false, false, false, false]
    );
}

#[test]
fn runs_filters() {
    // A flood over half the region, offset by whole pixels: the offset's
    // subregion is its input's, which clips the moved flood.
    let svg = doc(
        r##"<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="20" height="20">
             <feFlood flood-color="#00ff00" x="0" y="0" width="10" height="10"/>
             <feOffset dx="5" dy="5"/></filter>
           <rect width="1" height="1" filter="url(#f)"/>"##,
    );
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 7, 7), [0, 255, 0, 255]);
    assert_eq!(at(&p, 2, 2), [0, 0, 0, 0]);
    assert_eq!(at(&p, 12, 12), [0, 0, 0, 0]);
    // A blur keeps the content's total alpha, spread out.
    let svg = doc(
        r#"<filter id="b" filterUnits="userSpaceOnUse" x="-10" y="-10" width="40" height="40">
             <feGaussianBlur stdDeviation="2" color-interpolation-filters="sRGB"/></filter>
           <rect x="8" y="8" width="4" height="4" filter="url(#b)"/>"#,
    );
    let p = draw(&svg, 20, 20);
    let total: u32 = p.pixels.chunks_exact(4).map(|px| u32::from(px[3])).sum();
    assert!(
        (i64::from(total) - 16 * 255).abs() < 16 * 255 / 20,
        "{total}"
    );
    assert!(at(&p, 10, 10)[3] < 255 && at(&p, 5, 10)[3] > 0);
    // A filter without primitives hides the element; a missing one does
    // not filter it.
    let p = draw(
        &doc(r#"<filter id="e"/><rect width="20" height="20" filter="url(#e)"/>"#),
        20,
        20,
    );
    assert_eq!(at(&p, 5, 5)[3], 0);
    let p = draw(
        &doc(r#"<rect width="20" height="20" filter="url(#none)"/>"#),
        20,
        20,
    );
    assert_eq!(at(&p, 5, 5)[3], 255);
}

#[test]
fn an_offset_between_pixels_mixes_those_it_lies_between() {
    let filtered = |effect: &str, content: &str| {
        let svg = doc(&format!(
            r##"<filter id="f" filterUnits="userSpaceOnUse" x="-20" y="-20" width="60"
                 height="60">{effect}</filter><g filter="url(#f)">{content}</g>"##
        ));
        draw(&svg, 20, 20)
    };
    let pixel = r#"<rect x="8" y="8" width="1" height="1"/>"#;
    let offset =
        |dx: &str, dy: &str| filtered(&format!(r#"<feOffset dx="{dx}" dy="{dy}"/>"#), pixel);
    // Three quarters and a quarter across, and a half each down.
    let moved = offset("2.25", "-2.5");
    let shares = [(10, 96), (11, 32)];
    let mut left = moved.clone();
    for (x, y, share) in [5, 6]
        .into_iter()
        .flat_map(|y| shares.map(|(x, a)| (x, y, a)))
    {
        assert_eq!(at(&moved, x, y), [0, 0, 0, share], "{x}, {y}");
        left.pixels[4 * (y * 20 + x) as usize + 3] = 0;
    }
    assert!(left.pixels.iter().all(|&v| v == 0));
    // A shadow without a blur is its input's alpha moved so.
    let shadow = filtered(
        r#"<feDropShadow stdDeviation="0" dx="2.25" dy="-2.5"/>"#,
        pixel,
    );
    assert_eq!(at(&shadow, 10, 5), [0, 0, 0, 96]);
    assert_eq!(at(&shadow, 11, 6), [0, 0, 0, 32]);
    // White and black mix to half the light, or half the encoded value.
    let pair = r#"<rect width="8" height="20" fill="white"/><rect x="8" width="8" height="20"/>"#;
    let edge = |dx: &str, space: &str| {
        let effect = format!(r#"<feOffset dx="{dx}" color-interpolation-filters="{space}"/>"#);
        filtered(&effect, pair)
    };
    for (space, grey) in [("linearRGB", 188), ("sRGB", 128)] {
        let mixed = at(&edge(".5", space), 8, 9);
        assert_eq!(mixed, [grey, grey, grey, 255], "{space}");
    }
    // Whole but for the rounding of a length: it leaves black black.
    assert!(edge("2.001", "linearRGB") == edge("2", "linearRGB"));
    assert!(edge("1.999", "linearRGB") == edge("2", "linearRGB"));
}

#[test]
fn a_filter_region_holds_every_pixel_it_covers_in_part() {
    // The columns, and the rows, that a flood paints over a region or a
    // subregion of each side given.
    let painted = |[start, length]: [&str; 2], transform: &str| {
        let sides = format!(r#"x="{start}" y="{start}" width="{length}" height="{length}""#);
        let all = r#"x="-40" y="-40" width="80" height="80""#;
        let [region, subregion] = [[sides.as_str(), ""], [all, sides.as_str()]].map(|[f, p]| {
            let svg = doc(&format!(
                r##"<filter id="f" filterUnits="userSpaceOnUse" {f}><feFlood {p}/></filter>
                   <rect width="1" height="1" filter="url(#f)" transform="{transform}"/>"##
            ));
            let p = draw(&svg, 20, 20);
            let line = |paints: &dyn Fn(u32, u32) -> bool| {
                let any = |a: &u32| (0..20).any(|b| paints(*a, b));
                let first = (0..20).find(any).unwrap();
                [first, (0..20).rfind(any).unwrap() + 1]
            };
            let columns = line(&|x, y| at(&p, x, y)[3] == 255);
            assert_eq!(columns, line(&|y, x| at(&p, x, y)[3] == 255), "{sides}");
            columns
        });
        assert_eq!(region, subregion, "{sides}");
        region
    };
    for (sides, pixels) in [
        (["2", "5"], [2, 7]),
        (["2.5", "5"], [2, 8]),
        (["2.9", "5.2"], [2, 9]),
        (["2.2", "5.7"], [2, 8]),
        (["2.2", ".1"], [2, 3]),
        (["2.01", "4.98"], [2, 7]),
        // Whole but for the rounding of a length.
        (["2", "5.000001"], [2, 7]),
        (["2", "4.999999"], [2, 7]),
        (["1.999999", "5"], [2, 7]),
        (["2.000001", "5"], [2, 7]),
        (["1.999", "5.002"], [2, 7]),
        (["1.99", "5"], [1, 7]),
        (["2", "5.01"], [2, 8]),
        // Never none.
        (["2.9999", ".0002"], [3, 4]),
    ] {
        assert_eq!(painted(sides, ""), pixels, "{sides:?}");
    }
    assert_eq!(painted(["1", "2.5"], "scale(1.5)"), [1, 6]);
    assert_eq!(painted(["1", "2.5"], "translate(.75 .75)"), [1, 5]);
}

#[test]
fn draws_what_shows_of_a_filter_region_of_any_size() {
    // Its result has a sharp edge without the blur.
    let filter = |region: [i32; 4], sigma: f64| {
        let [x, y, width, height] = region;
        format!(
            r#"<filter id="f" filterUnits="userSpaceOnUse" x="{x}" y="{y}"
                 width="{width}" height="{height}">
                 <feOffset dx="3" dy="-2"/><feGaussianBlur stdDeviation="{sigma}"/></filter>"#
        )
    };
    let rect = r##"<rect x="6" y="7" width="9" height="14" fill="#08f" filter="url(#f)"/>"##;
    // Parts of four tiles, each of which shows its own of the images.
    let parts = |around: &str| {
        let images = [[1, -6], [42, -5], [0, 40], [43, 41]]
            .map(|[x, y]| format!(r#"<g transform="translate({x} {y}) rotate(10)">{rect}</g>"#));
        format!(
            r#"<filter id="wide" filterUnits="userSpaceOnUse" x="-90" y="-90" width="240"
                 height="240"><feOffset dx="1"/></filter>
               <pattern id="p" patternUnits="userSpaceOnUse" x="10" y="12" width="60"
                 height="60"><g {around}>{}</g></pattern>
               <rect width="20" height="20" fill="url(#p)"/>"#,
            images.concat()
        )
    };
    let bodies = [
        rect.to_owned(),
        format!(r#"<g transform="rotate(30 10 10)">{rect}</g>"#),
        format!(r#"<g transform="translate(20 1) scale(-1 1)">{rect}</g>"#),
        format!(r#"<g transform="skewX(20)">{rect}</g>"#),
        format!(r#"<g filter="url(#f)"><g transform="rotate(-20 9 9)">{rect}</g></g>"#),
        // Drawn left of the picture, and moved into it.
        format!(
            r#"<filter id="right" filterUnits="userSpaceOnUse" x="-60" y="-20" width="90"
                 height="60"><feOffset dx="30"/></filter>
               <g filter="url(#right)"><g transform="translate(-30) rotate(20 9 9)">{rect}</g></g>"#
        ),
        format!(
            r#"<pattern id="p" patternUnits="userSpaceOnUse" width="16" height="18">
                 <g transform="rotate(10)">{rect}</g></pattern>
               <rect width="20" height="20" fill="url(#p)"/>"#
        ),
        parts(""),
        parts(r#"filter="url(#wide)""#),
    ];
    for (body, sigma) in bodies.iter().flat_map(|body| [(body, 0.0), (body, 2.5)]) {
        // One that holds all that the filter paints.
        let near = draw(&doc(&(filter([-9, -9, 37, 37], sigma) + body)), 20, 20);
        assert!(near.pixels.iter().any(|&v| v != 0));
        for far in [[-140, -150, 300, 300], [-9_000_000, -9, 18_000_000, 40]] {
            let drawn = draw(&doc(&(filter(far, sigma) + body)), 20, 20);
            assert!(drawn == near, "σ {sigma}, {body} in {far:?}");
        }
    }
    // A turned image holds the pixels its content paints, not all that the
    // picture shows of its region: here 2.899² each, two past the memory.
    let turned = format!(r#"<g transform="rotate(45) translate(0 -14)">{rect}</g>"#);
    let page = doc(&(filter([-9000, -9000, 18000, 18000], 2.5) + &turned.repeat(2)));
    let document = SvgDocument::parse(page.as_bytes(), &Limits::DEFAULT).unwrap();
    let area = Raster {
        x: 0,
        y: 0,
        width: 4096,
        height: 4,
    };
    let drawn = document
        .render(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], area)
        .unwrap();
    assert!(drawn.pixels.iter().any(|&v| v != 0));
}

/// What the whole of `svg` takes to draw with its longer side `size` pixels.
fn work_at(svg: &str, size: u32) -> Result<u64, Error> {
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let [width, height] = document.size();
    let scale = f64::from(size) / width.max(height);
    let area = Raster {
        x: 0,
        y: 0,
        width: (width * scale) as u32,
        height: (height * scale) as u32,
    };
    document.picture_work(&[scale, 0.0, 0.0, scale, 0.0, 0.0], area)
}

#[test]
fn a_blur_over_a_clear_flood_draws_large() {
    // As Figma writes a blur: over a flood that paints nothing. Held, that
    // would take 36 MiB here of the layers' 64, and the blend as much.
    let icon = doc(
        r##"<filter id="f" filterUnits="userSpaceOnUse" x="1" y="4" width="15" height="15">
             <feFlood flood-opacity="0" result="none"/><feBlend in="SourceGraphic" in2="none"/>
             <feGaussianBlur stdDeviation="1.25"/></filter>
           <ellipse cx="8.5" cy="12" rx="5" ry="4.5" filter="url(#f)"/>"##,
    );
    assert!(work_at(&icon, 2048).is_ok());
}

#[test]
fn a_flood_paints_nothing_only_where_the_document_itself_leaves_it_clear() {
    let paints = |flood: &str| {
        let svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg"><filter id="f"><feFlood {flood}/></filter>
                <rect id="glyph1" width="9" height="9" filter="url(#f)"/></svg>"##
        );
        let document = SvgDocument::parse_as(svg.as_bytes(), &Limits::DEFAULT, true).unwrap();
        let (clear, identity) = ([0.0; 4], crate::paint::IDENTITY);
        let palette = vec![Some(clear)];
        let glyph = document.render_element(1, 9.0, palette, clear, &identity);
        glyph.unwrap().is_some()
    };
    assert!(!paints(r#"flood-opacity="0""#));
    assert!(!paints(r#"flood-color="currentColor" flood-opacity="0""#));
    // Another text colour or palette may show these.
    assert!(paints(r#"flood-color="currentColor""#));
    assert!(paints(r#"flood-color="var(--color0)""#));
}

#[test]
fn a_flipped_element_is_filtered_on_the_device_s_pixels() {
    let flipped = |transform: &str, sides: &str, deviation: f64| {
        doc(&format!(
            r##"<filter id="f" x="-1" y="-1" width="3" height="3"><feOffset dx="2" dy="1"/>
                 <feGaussianBlur stdDeviation="{deviation}"/></filter>
               <rect {sides} fill="#08f" transform="{transform}" filter="url(#f)"/>"##
        ))
    };
    // The picture turned by half a turn shows it as one that is not flipped,
    // its sides as sharp.
    let sides = r#"x="3.25" y="4.5" width="6" height="7""#;
    let drawn = |transform| draw(&flipped(transform, sides, 1.0), 20, 20);
    let mut turned = drawn("matrix(-1 0 0 -1 20.5 20.5)");
    turned.pixels = turned.pixels.rchunks(4).flatten().copied().collect();
    assert!(turned == drawn("translate(-.5 -.5)"));
    // It takes no image, so no more memory than another.
    let page = flipped("matrix(-1 0 0 -1 20 20)", r#"width="20" height="20""#, 0.01);
    assert!(work_at(&page, 4096).is_ok());
}

/// The pixels of `part` in `whole`, a picture from the origin.
fn cut_out(whole: &Picture, part: Raster) -> Picture {
    let (x, y) = (part.x as usize, part.y as usize);
    let rows = whole.pixels.chunks(4 * whole.width as usize);
    let shown = rows.skip(y).take(part.height as usize);
    Picture {
        width: part.width,
        height: part.height,
        pixels: shown
            .flat_map(|row| &row[4 * x..4 * (x + part.width as usize)])
            .copied()
            .collect(),
    }
}

#[test]
fn draws_a_part_of_a_filtered_picture_as_the_whole_shows_it() {
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">
        <filter id="f"><feGaussianBlur stdDeviation="4"/></filter>
        <circle cx="100" cy="90" r="80" fill="#08f" filter="url(#f)"/>
        <g transform="rotate(20 100 100)"><rect x="60" y="20" width="60" height="130" fill="#f60"
          filter="url(#f)"/></g>
        <filter id="g" filterUnits="userSpaceOnUse" x="-100" y="-100" width="300" height="300">
          <feGaussianBlur stdDeviation="2"/></filter>
        <pattern id="p" patternUnits="userSpaceOnUse" width="25" height="25">
          <rect x="6" y="5" width="12" height="12" fill="#0a0" filter="url(#g)"
            transform="rotate(5)"/></pattern>
        <rect y="140" width="200" height="60" fill="url(#p)"/></svg>"##;
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let whole = draw(svg, 200, 200);
    let (width, height) = (20, 30);
    for (x, y) in [(0, 0), (40, 25), (110, 60), (130, 150), (180, 170)] {
        let part = Raster {
            x,
            y,
            width,
            height,
        };
        let drawn = document.render(&crate::paint::IDENTITY, part).unwrap();
        assert!(drawn == cut_out(&whole, part), "at {x}, {y}");
    }
}

/// The slanted sides of a filtered element under a skew lie alike in every tile.
#[test]
fn a_skewed_filtered_element_draws_in_tiles_as_in_the_whole() {
    let svg = doc(
        r##"<filter id="f" x="0" y="0" width="1" height="1"><feOffset/></filter>
        <rect x="3" y="1" width="11" height="17" fill="#175" filter="url(#f)"
            transform="skewX(50) skewY(7) translate(-9.3 -.7)"/>"##,
    );
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let scale = [10.0, 0.0, 0.0, 10.0, 0.0, 0.0];
    let square = |x, y, side| Raster {
        x,
        y,
        width: side,
        height: side,
    };
    let whole = document.render(&scale, square(0, 0, 200)).unwrap();
    assert_eq!(at(&whole, 100, 100), [17, 119, 85, 255]);
    for (x, y) in (0..25).map(|i| (i % 5 * 40, i / 5 * 40)) {
        let tile = square(x, y, 40);
        let drawn = document.render(&scale, tile).unwrap();
        assert!(drawn == cut_out(&whole, tile), "at {x}, {y}");
    }
}

#[test]
fn a_tile_of_a_filtered_icon_draws_wherever_the_whole_does() {
    // An inner shadow, a blur, and a drop shadow, each over most of an icon
    // of 24 units and five times over, drawn 512 px large. A tile of 8 px in
    // its middle reads so much around it that it takes more work than a
    // picture of 8 px may.
    let layers = r##"<g filter="url(#inner)"><circle cx="12" cy="12" r="7" fill="#e85"/></g>
        <path d="M7 7L17 17" stroke="#fff" stroke-width="3" filter="url(#soft)"/>
        <rect x="9" y="6" width="6" height="12" rx="2" fill="#5ae" filter="url(#drop)"/>"##;
    let region = r#"filterUnits="userSpaceOnUse" x="4" y="4" width="16" height="16""#;
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
        <filter id="inner" {region}>
          <feColorMatrix in="SourceAlpha" values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 99 0"
            result="hard"/>
          <feOffset dx="2" dy="1"/><feGaussianBlur stdDeviation="2"/>
          <feComposite in2="hard" operator="arithmetic" k2="-1" k3="1"/>
          <feBlend in2="SourceGraphic"/></filter>
        <filter id="soft" {region}><feGaussianBlur stdDeviation="3"/></filter>
        <filter id="drop" {region}><feOffset dx="1" dy="1"/>
          <feGaussianBlur stdDeviation="3"/><feBlend in="SourceGraphic"/></filter>{}</svg>"##,
        layers.repeat(5)
    );
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let scale = [512.0 / 24.0, 0.0, 0.0, 512.0 / 24.0, 0.0, 0.0];
    let square = |x, y, side| Raster {
        x,
        y,
        width: side,
        height: side,
    };
    let whole = document.render(&scale, square(0, 0, 512)).unwrap();
    for x in [248, 256] {
        let tile = square(x, 256, 8);
        let work = document.picture_work(&scale, tile).unwrap();
        assert!(work > crate::paint::max_work(8.0), "{work}");
        let drawn = document.render(&scale, tile).unwrap();
        assert!(drawn == cut_out(&whole, tile), "at {x}");
    }
}

#[test]
fn a_glyph_s_picture_holds_the_pixels_a_filter_paints() {
    let draw = |sigma: f64, region: &str, body: &str| {
        let svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg"><filter id="f" {region}>
                 <feGaussianBlur stdDeviation="{sigma}"/></filter><g id="glyph1">{body}</g></svg>"##
        );
        let document = SvgDocument::parse_as(svg.as_bytes(), &Limits::DEFAULT, true).unwrap();
        let identity = crate::paint::IDENTITY;
        let glyph = document.render_element(1, 64.0, Vec::new(), [0.0; 4], &identity);
        glyph.unwrap().map(|(picture, x, y, _)| (picture, x, y))
    };
    let square = r##"<rect x="20" y="18" width="24" height="24" fill="#08f" filter="url(#f)"/>"##;
    // Regions of 3 and of 20 boxes a side, 72 and 480 px.
    let near = r#"x="-1" y="-1" width="3" height="3""#;
    let far = r#"x="-9.5" y="-9.5" width="20" height="20""#;
    // A pixel whose centre is 3,6σ from the edge of so wide a square is half
    // a step of 8 bits, encoded as sRGB, and the blur reads on past it.
    for (sigma, reach) in [(2.0, 7), (1.5, 5), (0.8, 3)] {
        let (picture, x, y) = draw(sigma, far, square).unwrap();
        assert!(
            Some((picture.clone(), x, y)) == draw(sigma, near, square),
            "σ {sigma}"
        );
        let (width, height) = (picture.width as i32, picture.height as i32);
        assert!(
            x >= 20 - reach && x + width <= 44 + reach,
            "σ {sigma}: {x}, {width}"
        );
        assert!(
            y >= 18 - reach && y + height <= 42 + reach,
            "σ {sigma}: {y}, {height}"
        );
        // Each side paints.
        let paints = |x: i32, y: i32| at(&picture, x as u32, y as u32) != [0; 4];
        assert!((0..width).any(|x| paints(x, 0)) && (0..width).any(|x| paints(x, height - 1)));
        assert!((0..height).any(|y| paints(0, y)) && (0..height).any(|y| paints(width - 1, y)));
    }
    // Under a rotation, the image it draws as holds the same.
    let turn = format!(r#"<g transform="rotate(30 32 30)">{square}</g>"#);
    let (turned, ..) = draw(2.0, far, &turn).unwrap();
    assert!(turned.width < 64 && turned.height < 64);
    // One that its colours leave clear draws, as others may paint it.
    let clear = square.replace("#08f", "#0000");
    let (picture, ..) = draw(2.0, far, &clear).unwrap();
    assert_eq!((picture.width, picture.pixels), (1, vec![0; 4]));
}

/// Documents with the parts the design leaves out, and the same without
/// them, which must draw alike.
const SUBSET: &[(&str, &str)] = &[
    (
        r#"<script>alert(1)</script><rect width="10" height="10" onclick="x()" onload="y()"/>"#,
        r#"<rect width="10" height="10"/>"#,
    ),
    (
        r#"<foreignObject width="20" height="20"><div xmlns="http://www.w3.org/1999/xhtml">x</div></foreignObject><rect width="5" height="5"/>"#,
        r#"<rect width="5" height="5"/>"#,
    ),
    (
        r#"<style>rect { fill: red }</style><rect class="a" width="5" height="5"/>"#,
        r#"<rect class="a" width="5" height="5"/>"#,
    ),
    (
        r#"<image href="file:///etc/passwd" width="10" height="10"/><image href="https://example.com/a.png" width="10" height="10"/><image href="data:image/gif;base64,R0lGODlhAQABAAAAACw=" width="10" height="10"/><rect width="5" height="5"/>"#,
        r#"<rect width="5" height="5"/>"#,
    ),
    (
        r#"<use href="other.svg#a"/><rect width="5" height="5" fill="url(other.svg#g)" clip-path="url(other.svg#c)" mask="url(https://example.com/m.svg#m)" filter="url(other.svg#f)"/>"#,
        r#"<rect width="5" height="5"/>"#,
    ),
    (
        r#"<text x="0" y="10">text</text><marker id="m"><rect width="2" height="2"/></marker><animate attributeName="x" to="10"/><rect width="5" height="5"/>"#,
        r#"<rect width="5" height="5"/>"#,
    ),
];

#[test]
fn resolves_names_by_the_declarations_in_scope() {
    let rect = |prefix: &str| format!(r##"<{prefix}rect width="20" height="20" fill="#0f0"/>"##);
    let (svg, plain, prefixed) = ("http://www.w3.org/2000/svg", rect(""), rect("p:"));
    for (body, drawn) in [
        // Neither prefix nor default namespace outlives its element, and an
        // inner declaration hides an outer one until it ends.
        (format!(r#"<g xmlns:p="{svg}">{prefixed}</g>"#), true),
        (format!(r#"<g xmlns:p="{svg}"/>{prefixed}"#), false),
        (
            format!(r#"<g xmlns:p="{svg}"><g xmlns:p="urn:x">{prefixed}</g></g>"#),
            false,
        ),
        (
            format!(r#"<g xmlns:p="{svg}"><g xmlns:p="urn:x"/>{prefixed}</g>"#),
            true,
        ),
        (format!(r#"<x xmlns="urn:x"/>{plain}"#), true),
        (
            format!(r#"<p:g xmlns:p="{svg}" xmlns="">{plain}</p:g>"#),
            false,
        ),
    ] {
        let expected = if drawn { [0, 255, 0, 255] } else { [0; 4] };
        assert_eq!(at(&draw(&doc(&body), 20, 20), 5, 5), expected, "{body}");
    }
    // Of the `href`s of two prefixes of XLink the last counts, and one
    // without a prefix before any.
    let xlink = r##"xmlns:l="http://www.w3.org/1999/xlink""##;
    for (links, drawn) in [
        (r##"l:href="#none" xlink:href="#r""##, true),
        (r##"xlink:href="#r" l:href="#none""##, false),
        (r##"href="#r" l:href="#none""##, true),
        (r##"href="#none" l:href="#r""##, false),
    ] {
        let expected = if drawn { [0, 255, 0, 255] } else { [0; 4] };
        let target = plain.replace("<rect", r#"<rect id="r""#);
        let body = format!("<defs>{target}</defs><use {xlink} {links}/>");
        assert_eq!(at(&draw(&doc(&body), 20, 20), 5, 5), expected, "{body}");
    }
}

#[test]
fn draws_documents_without_the_parts_left_out() {
    for (with, without) in SUBSET {
        let (a, b) = (draw(&doc(with), 20, 20), draw(&doc(without), 20, 20));
        assert_eq!(a, b, "{with}");
        assert!(a.pixels.iter().any(|&v| v != 0), "{with}");
    }
    // An xml-stylesheet instruction is ignored too.
    let plain = doc("<rect width='5' height='5'/>");
    let sheet = format!(r#"<?xml-stylesheet href="s.css"?>{plain}"#);
    assert_eq!(draw(&sheet, 20, 20), draw(&plain, 20, 20));
}

#[test]
fn reads_nothing_outside_the_document() {
    // The renderer and everything it calls hold no I/O: no file, network,
    // or process access is reachable from parsing or drawing.
    let sources = [
        include_str!("mod.rs"),
        include_str!("tree.rs"),
        include_str!("style.rs"),
        include_str!("units.rs"),
        include_str!("path.rs"),
        include_str!("render.rs"),
        include_str!("servers.rs"),
        include_str!("filter.rs"),
        include_str!("image.rs"),
        include_str!("../xml/mod.rs"),
        include_str!("../paint/mod.rs"),
        include_str!("../paint/filter.rs"),
        include_str!("../paint/gradient.rs"),
        include_str!("../paint/image.rs"),
        include_str!("../image/png.rs"),
        include_str!("../image/jpeg.rs"),
    ];
    let forbidden = [
        "std::fs",
        "std::net",
        "std::process",
        "File::",
        "TcpStream",
        "env::var",
    ];
    for source in sources {
        for name in forbidden {
            assert!(!source.contains(name), "{name}");
        }
    }
}

/// `data` as a base64 `data:` URI of `kind`.
pub(crate) fn data_uri(kind: &str, data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = format!("data:image/{kind};base64,");
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[test]
fn decodes_base64() {
    assert_eq!(image::base64(b"aGVsbG8=").unwrap(), b"hello");
    assert_eq!(image::base64(b"aGVs\n bG8").unwrap(), b"hello");
    assert_eq!(image::base64(b"a"), None);
    assert_eq!(image::base64(b"a*bc"), None);
}

#[test]
fn decodes_base64_exhaustive_and_avx2_parity() {
    fn reference(text: &[u8]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let mut buffer = 0u32;
        let mut bits = 0u32;
        let mut padding = false;
        for &byte in text {
            let value = match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' => {
                    padding = true;
                    continue;
                }
                b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' => continue,
                _ => return None,
            };
            if padding {
                return None;
            }
            buffer = buffer << 6 | u32::from(value);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push((buffer >> bits) as u8);
                buffer &= (1 << bits) - 1;
            }
        }
        (bits < 6).then_some(out)
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = crate::simd::Kernel::supported()
        .iter()
        .any(|k| k.name() == "avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;

    let check = |input: &[u8]| {
        let expected = reference(input);
        assert_eq!(
            image::base64_with(input, false),
            expected,
            "scalar mismatch on len={}",
            input.len()
        );
        if has_avx2 {
            assert_eq!(
                image::base64_with(input, true),
                expected,
                "avx2 mismatch on len={}",
                input.len()
            );
        }
        assert_eq!(image::base64(input), expected);
    };

    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    // All 256 single-byte values at every position 0..32 in a 36-byte input.
    let base = *b"ABCDEFGHIJKLMNOPQRSTUVWXYZ012345+/ab";
    for pos in 0..32 {
        for byte in 0..=255u8 {
            let mut input = base;
            input[pos] = byte;
            check(&input);
        }
    }

    // All lengths 0..=128.
    let long: Vec<u8> = (0..128).map(|i| ALPHABET[i % 64]).collect();
    for len in 0..=128 {
        check(&long[..len]);
        if len % 4 == 2 {
            let mut padded = long[..len].to_vec();
            padded.extend_from_slice(b"==");
            check(&padded);
        } else if len % 4 == 3 {
            let mut padded = long[..len].to_vec();
            padded.push(b'=');
            check(&padded);
        }
    }

    // 76-char space-separated (XML-normalised, like pyrenees.svg) and CRLF-separated streams.
    for sep in [&b" "[..], &b"\r\n"[..]] {
        let mut stream = Vec::new();
        for line in 0..20 {
            for col in 0..76 {
                stream.push(ALPHABET[(line * 7 + col) % 64]);
            }
            stream.extend_from_slice(sep);
        }
        stream.extend_from_slice(b"aGVsbG8=");
        check(&stream);
    }

    // All padding and whitespace edge forms.
    let cases: &[&[u8]] = &[
        b"",
        b"=",
        b"==",
        b"===",
        b"====",
        b"a=",
        b"ab=",
        b"abc=",
        b"aGVs=a",
        b"ab==c",
        b"aGVs bG8=",
        b"aGVsbG8= \t\n\r\x0c",
        b"aGVs\t\r\n\x0c  bG8=",
        b"a==",
        b"abc==",
        b"aGVs= ",
        b"aGVs =a",
        b"aGVs==a",
        b"ab c= ",
        b"  \t\r\n\x0c  ",
        // Longer than 32 bytes with whitespace inside 4-byte groups and after '='.
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ012345ab cd ef gh ij kl mn op qr st uv wx==",
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/== \t\r\n\x0c",
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/=A",
    ];
    for case in cases {
        check(case);
    }
}

#[test]
fn draws_embedded_png_and_jpeg_pixels() {
    // A 4 × 2 PNG of distinct translucent texels, drawn texel for pixel.
    let texels: Vec<u8> = (0..8u8)
        .flat_map(|i| [i * 30, 255 - i * 30, 7 * i, 64 + 24 * i])
        .collect();
    let svg = doc(&format!(
        r#"<image width="4" height="2" href="{}"/>"#,
        data_uri("png", &png(4, 2, &texels))
    ));
    let p = draw(&svg, 4, 2);
    let mut expected = texels.clone();
    crate::image::color::to_texture(&mut expected);
    for (a, e) in p.pixels.iter().zip(&expected) {
        assert!(a.abs_diff(*e) <= 1, "{:?} {:?}", p.pixels, expected);
    }
    // The same data with two of three characters percent-encoded, in both
    // cases of the digits.
    let uri = data_uri("png", &png(4, 2, &texels));
    let (head, data) = uri.split_once(',').unwrap();
    let data: String = data
        .chars()
        .enumerate()
        .map(|(i, c)| match i % 3 {
            0 => format!("%{:02X}", c as u32),
            1 => format!("%{:02x}", c as u32),
            _ => c.to_string(),
        })
        .collect();
    let encoded = |data: &str| {
        doc(&format!(
            r#"<image width="4" height="2" href="{head},{data}"/>"#
        ))
    };
    assert_eq!(draw(&encoded(&data), 4, 2).pixels, p.pixels);
    // A `%` that starts no octet is not base64.
    let broken = draw(&encoded(&format!("{data}%")), 4, 2);
    assert!(broken.pixels.iter().all(|&v| v == 0));
    // An 8 × 8 grey JPEG of sample 128.
    let svg = doc(&format!(
        r#"<image width="8" height="8" href="{}"/>"#,
        data_uri("jpeg", &jpeg_gray())
    ));
    let p = draw(&svg, 8, 8);
    assert!(
        p.pixels
            .chunks_exact(4)
            .all(|px| px == [128, 128, 128, 255])
    );
}

#[test]
fn a_filter_s_inputs_count_each_time_it_compiles() {
    // 3.000 inputs, of 16 bytes each, for every element filtered by `f`:
    // 64 MiB hold those of 1.398, or those of 1.300 and 39.000 primitives
    // of `g`, of 120 bytes each. Each input is an element too, of which the
    // document's own may draw, and 100.000 more: 34 times 3.000.
    let nodes = "<feMergeNode/>".repeat(3000);
    let filtered = |limits: &Limits, elements: usize, primitives: usize| {
        let rect = |id| format!(r##"<rect width="1" height="1" filter="url(#{id})"/>"##);
        let region = r#"filterUnits="userSpaceOnUse" x="50" y="50" width="9" height="9""#;
        let svg = doc(&format!(
            r#"<filter id="f" {region}><feMerge>{nodes}</feMerge></filter>
            <filter id="g" {region}>{}</filter>{}{}"#,
            "<feFlood/>".repeat(primitives),
            rect("f").repeat(elements),
            rect("g"),
        ));
        draw_within(limits, &svg, 20, 20).map(|_| ())
    };
    let uncounted = Limits {
        instances: u64::MAX,
        ..Limits::DEFAULT
    };
    let over = Err(Error::Limit("compiled size"));
    assert_eq!(filtered(&uncounted, 1300, 1), Ok(()));
    assert_eq!(filtered(&uncounted, 1400, 1), over);
    assert_eq!(filtered(&uncounted, 1300, 45_000), over);
    assert_eq!(filtered(&Limits::DEFAULT, 34, 1), Ok(()));
    let over = Err(Error::Limit("elements drawn"));
    assert_eq!(filtered(&Limits::DEFAULT, 35, 1), over);
}

#[test]
fn the_points_of_shapes_count_among_what_a_picture_compiles_to() {
    // A saw of 4.000 points inside the picture, 32 kB each time it fills,
    // beside 1.350 filters of 3.000 inputs, 16 bytes each, out of sight:
    // these leave some 2 MB of the 64 MiB.
    let saw: String = (0..4000)
        .map(|i| format!("L{} {}", 0.1 + 0.01 * f64::from(i % 2), 5e-5 * f64::from(i)))
        .collect();
    let nodes = "<feMergeNode/>".repeat(3000);
    let filtered = r##"<rect width="1" height="1" filter="url(#f)"/>"##.repeat(1300);
    let limits = Limits {
        instances: u64::MAX,
        segments: u64::MAX,
        ..Limits::DEFAULT
    };
    let area = Raster {
        x: 0,
        y: 0,
        width: 20,
        height: 20,
    };
    let drawn = |saws: usize| {
        let svg = doc(&format!(
            r##"<filter id="f" filterUnits="userSpaceOnUse" x="50" y="50" width="9" height="9">
                  <feMerge>{nodes}</feMerge></filter>
                <defs><path id="a" d="M0 0{saw}H0"/></defs>{filtered}{}"##,
            r##"<use href="#a"/>"##.repeat(saws)
        ));
        let document = SvgDocument::parse(svg.as_bytes(), &limits).unwrap();
        // A part of the document at 2.000 px, whose work limit is far off.
        let picture = document.render(&[100.0, 0.0, 0.0, 100.0, 0.0, 0.0], area);
        picture.map(|_| ())
    };
    assert_eq!(drawn(10), Ok(()));
    assert_eq!(drawn(40), Err(Error::Limit("compiled size")));
}

#[test]
fn decodes_images_larger_than_the_picture_within_its_memory() {
    // A 2.560 × 2.560 photo draws at 16 px, though its pixels outnumber
    // the pixel operations the picture may take at that size.
    let photo = jpeg_gray_of(2560, 2560);
    assert!(2560 * 2560 > crate::paint::max_work(16.0));
    let svg = doc(&format!(
        r#"<image width="16" height="16" href="{}"/>"#,
        data_uri("jpeg", &photo)
    ));
    let p = draw(&svg, 16, 16);
    assert!(
        at(&p, 8, 8)
            .iter()
            .zip([128, 128, 128, 255])
            .all(|(a, e)| a.abs_diff(e) <= 1)
    );
}

/// Under a skew whose axes hardly part, the 20 × 20 pixels of the picture show
/// all of an image, at its own size: five photographs then take 80 MiB, and
/// draw one over another as small ones stretched over their place do.
#[test]
fn draws_photographs_one_over_another_in_the_memory_of_the_picture() {
    let picture = |side: u16| {
        let href = data_uri("jpeg", &jpeg_gray_of(side, side));
        let image = format!(
            r#"<image width="2048" height="2048" opacity=".4"
                 transform="matrix(1 0 -1 .001 0 0)" href="{href}"/>"#
        );
        let svg = doc(&format!(
            r##"<rect width="20" height="20" fill="#f00"/>{}
                <rect width="5" height="5"/>"##,
            image.repeat(5)
        ));
        SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap()
    };
    let area = Raster {
        x: 0,
        y: 0,
        width: 20,
        height: 20,
    };
    let (small, large) = (picture(8), picture(2048));
    let (p, peak) =
        crate::test_memory::peak_while(|| large.render(&crate::paint::IDENTITY, area).unwrap());
    assert!(p == small.render(&crate::paint::IDENTITY, area).unwrap());
    assert_eq!(at(&p, 2, 2), [0, 0, 0, 255]);
    assert_eq!(at(&p, 10, 10)[1], at(&p, 10, 10)[2]);
    assert!((60 << 20..65 << 20).contains(&peak), "{peak}");
}

/// The most by which a component of a pixel differs between `a` and `b`.
fn apart(a: &Picture, b: &Picture) -> u8 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let pairs = a.pixels.iter().zip(&b.pixels);
    pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap()
}

/// A rectangle that takes the memory that images may, but for 16 bytes for each
/// pixel of a picture of `side` pixels a side.
fn memory_taken(side: u32) -> String {
    // Under the skew the picture shows a tile whole, of 56 MiB.
    format!(
        r##"<pattern id="large" width="4096" height="3584" patternUnits="userSpaceOnUse"
              patternTransform="matrix(1 0 -1 .001 0 0)"><g/></pattern>
            <rect width="{side}" height="{side}" fill="url(#large)"/>"##
    )
}

/// Where the images of pattern tiles and filtered elements do not fit the
/// picture's memory together, the largest draw from fewer pixels, and the rest
/// as they do alone.
#[test]
fn images_past_the_memory_draw_the_largest_from_fewer_pixels() {
    let tile = |id: &str, side: u32, content: &str| {
        format!(
            r##"<pattern id="{id}" width="{side}" height="{side}" patternUnits="userSpaceOnUse"
                  patternTransform="matrix(1 0 -1 .001 0 0)">{content}</pattern>
                <rect width="100" height="100" fill="url(#{id})"/>"##
        )
    };
    let alone = |drawn: &str| {
        let rest = r#"<rect width="5" height="5" fill="red"/>"#;
        draw(&doc(&format!("{drawn}{rest}")), 100, 100)
    };
    let large = memory_taken(100);
    let beside = |drawn: &str| alone(&format!("{large}{drawn}"));
    let nothing = alone("");
    let fits = tile("p", 200, r#"<path d="M0 0h199v199"/>"#);
    assert!(beside(&fits) == alone(&fits) && alone(&fits) != nothing);
    let over = tile("p", 201, r#"<path d="M0 0h201v201H0"/>"#);
    assert!(beside(&over) == alone(&over) && alone(&over) != nothing);
    let filtered = |n: usize| {
        r##"<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="100"
             height="100"><feOffset/></filter><rect width="100" height="100" opacity=".5"
             transform="matrix(0 1 -1 0 100 0)" filter="url(#f)"/>"##
            .repeat(n)
    };
    assert!(beside(&filtered(4)) == alone(&filtered(4)));
    assert!(beside(&filtered(5)) == alone(&filtered(5)));
    assert!(alone(&filtered(5)) != alone(&filtered(4)));
    // Two tiles of 40.000 bytes that each draw two others, which are gone once
    // it is drawn.
    let inner = r##"<pattern id="q" width="100" height="100" patternUnits="userSpaceOnUse">
        <path d="M0 0h9v9"/></pattern>"##;
    let content = r##"<rect width="100" height="100" fill="url(#q)"/>"##.repeat(2);
    let two = [tile("p", 100, &content), tile("r", 100, &content)].concat();
    let nested = format!("{inner}{two}");
    assert!(beside(&nested) == alone(&nested));
}

/// A turned element with a filter draws from an image along its own axes, which
/// has more pixels a side than a picture may have.
#[test]
fn draws_turned_filtered_elements_from_images_longer_than_a_picture() {
    // Across the longest picture, 4.097 pixels, and the same from the 4.000 that
    // a shorter one shows.
    let line = doc(
        r##"<filter id="f" x="-.1" width="1.2" y="-1" height="3"><feOffset dx="3"/></filter>
            <rect width="4200" height="6" transform="rotate(1.39)" filter="url(#f)"/>"##,
    );
    let [long, short] = [4096, 4000].map(|width| draw(&line, width, 100));
    let rows = long.pixels.chunks(4 * 4096).map(|row| &row[..4 * 4000]);
    assert!(rows.eq(short.pixels.chunks(4 * 4000)));
    assert_eq!(at(&long, 2000, 51), [0, 0, 0, 255]);
}

/// A turned element with a filter draws from half as many pixels where they are
/// more than 8.192 a side, the filter's lengths with them, and one that a 16th
/// of them do not hold either is left out alone.
#[test]
fn draws_turned_filtered_elements_longer_than_an_image_from_fewer_pixels() {
    // Under the skew the picture shows all of either height, of which the
    // greater is past twice the longest picture's.
    let skewed = |height: u32| {
        let svg = doc(&format!(
            r##"<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="100"
                  height="{height}"><feOffset/></filter><rect width="100" height="{height}"
                  transform="matrix(1 0 -1 .01 0 0)" filter="url(#f)"/>"##
        ));
        draw(&svg, 100, 100)
    };
    let (whole, halved) = (skewed(8000), skewed(9000));
    assert_eq!(at(&whole, 50, 0), [0, 0, 0, 126]);
    assert!(apart(&whole, &halved) <= 1);
    // The picture shows 1.000.000 pixels of the height.
    let p = draw(
        &doc(
            r##"<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="100"
                  height="9000000"><feOffset/></filter>
                <rect width="100" height="9000000" fill="#083"
                  transform="matrix(1 0 -1 .0001 0 0)" filter="url(#f)"/>
                <rect width="5" height="5" fill="red"/>"##,
        ),
        100,
        100,
    );
    assert_eq!([at(&p, 2, 2), at(&p, 50, 0)], [[255, 0, 0, 255], [0; 4]]);
}

/// The arcs of a long outline halve only as often as leaves its commands within
/// the memory that a document's may take.
#[test]
fn halves_the_arcs_of_a_long_outline_within_its_memory() {
    let arcs = 300_000;
    let shape = path_shape(&format!("M0 0{}", "a1 1 0 0 1 1 1".repeat(arcs)));
    let room = || render::Room::new(&Limits::DEFAULT, [0, 1 << 20]);
    let zoomed = [1e9, 0.0, 0.0, 1e9, 0.0, 0.0];
    let commands = shape.geometry([0.0; 2], &zoomed, &mut room()).unwrap();
    // Three times would take 8 × 300.000 of 28 bytes, 67,2 MB.
    assert_eq!(commands.len(), 1 + 4 * arcs);
    assert!(size_of_val(&*commands) <= MAX_COMPILED);
}

/// A turned element with a filter draws as sharp from a region of which the
/// picture shows more pixels than an image may hold as from a smaller one, where
/// what it paints there holds few.
#[test]
fn a_filter_region_past_an_image_leaves_a_small_element_sharp() {
    // Under the skew the picture shows all of either height, and each line fills
    // one pixel of its first row.
    let drawn = |height: u32| {
        let svg = doc(&format!(
            r##"<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="300"
                  height="{height}"><feOffset/></filter>
                <path d="M10 0l100 100h1l-100-100zM14 0l100 100h1l-100-100z"
                  transform="matrix(1 0 -1 .01 0 0)" filter="url(#f)"/>"##
        ));
        draw(&svg, 100, 100)
    };
    let (small, large) = (drawn(1000), drawn(9000));
    let [line, gap] = [14, 12].map(|x| at(&small, x, 0)[3]);
    assert!(line > gap + 100, "{line} {gap}");
    assert!(small == large);
}

/// Turned elements with filters whose work passes the picture's limit, alone or
/// together, all draw, from fewer pixels.
#[test]
fn draws_turned_filtered_elements_past_the_work_from_fewer_pixels() {
    // The picture may take 1,98 × 10⁷ pixel operations. Each offset takes five
    // for each of 20.000 pixels.
    let document = |offsets: usize, fills: &[&str]| {
        let offsets = r#"<feOffset dx=".5"/><feOffset dx="-.5"/>"#.repeat(offsets / 2);
        let rects: String = fills
            .iter()
            .map(|fill| {
                format!(
                    r##"<rect x="-50" y="-50" width="200" height="200" {fill}
                          transform="rotate(45 50 50)" filter="url(#f)"/>"##
                )
            })
            .collect();
        let svg =
            format!(r##"<filter id="f" x="-1" y="-1" width="3" height="3">{offsets}</filter>"##);
        doc(&(svg + &rects))
    };
    let drawn = |offsets, fills: &[&str]| at(&draw(&document(offsets, fills), 100, 100), 50, 50);
    let green = r##"fill="#083""##;
    assert_eq!(drawn(600, &[green]), [0, 136, 51, 254]);
    // Scales that do not fit do not count the filter's primitives again.
    let tight = Limits {
        instances: 0,
        ..Limits::DEFAULT
    };
    let area = Raster {
        x: 0,
        y: 0,
        width: 100,
        height: 100,
    };
    let parsed = SvgDocument::parse(document(600, &[green]).as_bytes(), &tight).unwrap();
    let picture = parsed.render(&crate::paint::IDENTITY, area).unwrap();
    assert_eq!(at(&picture, 50, 50), [0, 136, 51, 254]);
    // Where half of the pixels along each axis are few enough, it draws from
    // those: a quarter would take less than 5 × 10⁶.
    let svg = document(300, &[green]);
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let work = document
        .picture_work(&crate::paint::IDENTITY, area)
        .unwrap();
    assert!(work > 10_000_000, "{work}");
    // The first alone would leave too little for the others.
    let light = r##"fill="#fff" fill-opacity=".5""##;
    let [r, g, b, a] = drawn(180, &[green, light, light]);
    assert!(a >= 254 && r.abs_diff(191) <= 1 && g.abs_diff(225) <= 1 && b.abs_diff(204) <= 1);
}

/// A picture that has no room for its turned elements with filters from the
/// fewest pixels either fails, rather than draw without them.
#[test]
fn a_picture_past_the_work_never_lacks_its_turned_filtered_elements() {
    // The offsets take 2,00 × 10⁷ of the 2,04 × 10⁷ pixel operations that the
    // picture may take, and each turned rect at least 1,0 × 10⁵.
    let drawn = |turned: usize| {
        let offsets = "<feOffset/>".repeat(960);
        let turned = r##"<rect width="100" height="100" fill="red"
              transform="rotate(45 50 50)" filter="url(#f)"/>"##
            .repeat(turned);
        let svg = doc(&format!(
            r##"<filter id="f"><feOffset/></filter>
                <filter id="g" x="0" y="0" width="1" height="1">{offsets}</filter>
                <rect width="100" height="100" filter="url(#g)"/>{turned}"##
        ));
        try_draw(&svg, 100, 100)
    };
    assert_eq!(at(&drawn(3).unwrap(), 50, 50), [255, 0, 0, 255]);
    let refused = drawn(4).map(|_| ());
    assert_eq!(refused, Err(Error::Paint(crate::paint::Error::Work)));
}

/// A non-scaling stroke is as wide in the picture from an image of fewer pixels:
/// where a user unit is a pixel, as wide as a scaling one.
#[test]
fn non_scaling_strokes_keep_their_width_in_images_of_fewer_pixels() {
    let ring = |effect: &str| {
        format!(
            r##"<path d="M20 20h60v60h-60z" fill="none" stroke="#083" stroke-width="9"
                  stroke-dasharray="28 6" vector-effect="{effect}"/>"##
        )
    };
    // An image of 141 pixels a side, whose offsets, of nothing, take 2,4 × 10⁷
    // pixel operations, where the picture may take 2,0 × 10⁷.
    let filtered = |effect: &str| {
        let offsets = "<feOffset/>".repeat(600);
        format!(
            r##"<filter id="f" x="-1" y="-1" width="3" height="3">{offsets}</filter>
                <g transform="rotate(45 50 50)" filter="url(#f)">{}</g>"##,
            ring(effect)
        )
    };
    // A tile of twice as many pixels along one axis as an image of it may have,
    // all of which the picture shows, and an image along other axes in it.
    let tiled = |effect: &str, group: &str| {
        format!(
            r##"<pattern id="p" width="8192" height="100" patternUnits="userSpaceOnUse"
                  patternTransform="matrix(1 0 -1 .01 0 0)"><g {group}>{}</g></pattern>
                <filter id="f" x="-1" y="-1" width="3" height="3"><feOffset/></filter>
                <rect width="100" height="100" fill="url(#p)"/>"##,
            ring(effect)
        )
    };
    let turned = r#"transform="rotate(90 50 50)" filter="url(#f)""#;
    let bodies: [&dyn Fn(&str) -> String; 3] =
        [&filtered, &|e| tiled(e, ""), &|e| tiled(e, turned)];
    for body in bodies {
        let drawn = |effect| draw(&doc(&body(effect)), 100, 100);
        let (scaling, kept) = (drawn("none"), drawn("non-scaling-stroke"));
        assert!(scaling.pixels.contains(&255) && apart(&scaling, &kept) <= 1);
    }
}

/// Photographs of 12 and 50 megapixels draw side by side in the memory of
/// what shows of them, whatever they would take whole: here 296 MB.
#[test]
fn draws_large_photographs_in_the_memory_of_the_picture() {
    let image = |x: usize, width: u16, height: u16| {
        let href = data_uri("jpeg", &jpeg_gray_of(width, height));
        format!(r#"<image x="{x}" width="10" height="7.5" href="{href}"/>"#)
    };
    let photos = [
        image(0, 4000, 3000),
        image(10, 4000, 3000),
        image(20, 8160, 6120),
    ];
    let svg = doc(&photos.concat()).replace(r#"width="20""#, r#"width="30""#);
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let area = Raster {
        x: 0,
        y: 0,
        width: 300,
        height: 75,
    };
    let (p, peak) =
        crate::test_memory::peak_while(|| document.render(&[10.0, 0.0, 0.0, 10.0, 0.0, 0.0], area));
    let grey = |pixel: &[u8]| pixel == [128, 128, 128, 255];
    assert!(p.unwrap().pixels.chunks_exact(4).all(grey));
    assert!(peak < 2 << 20, "{peak}");
}

/// An image drawn at more than half its size draws as the bilinear filter
/// samples its pixels, and a smaller one at least a third nearer to its exact
/// average over each device pixel than those samples are; and any part of the
/// picture draws as the whole has it, though it decodes less of the image.
#[test]
fn draws_smaller_images_near_to_their_area_averages() {
    // Rings that grow finer outwards, to a period of two pixels.
    let (width, height) = (320, 240);
    let texel = |x: usize, y: usize| {
        let (x, y) = (x.min(width - 1), y.min(height - 1));
        127.0 + (127.0 * ((x * x + y * y) as f64 / 200.0).sin()).round()
    };
    let texels = (0..width * height).flat_map(|i| {
        let value = texel(i % width, i / width) as u8;
        [value, value, value, 255]
    });
    let texels: Vec<u8> = texels.collect();
    let href = data_uri("png", &png(width as u32, height as u32, &texels));
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
             <image href="{href}"/></svg>"#
    );
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let bilinear = |[x, y]: [f64; 2]| {
        let (x, y) = ((x - 0.5).max(0.0), (y - 0.5).max(0.0));
        let (i, j) = (x as usize, y as usize);
        let across = |j| texel(i, j) + (texel(i + 1, j) - texel(i, j)) * x.fract();
        across(j) + (across(j + 1) - across(j)) * y.fract()
    };
    for (scale, angle) in [
        (0.9, 0.0),
        (0.55, 0.3),
        (0.45, 0.0),
        (0.3, 0.0),
        (0.3, 0.4),
        (0.13, 0.0),
        (0.13, 0.7),
    ] {
        let (sin, cos) = f64::sin_cos(angle);
        let transform = [cos, sin, -sin, cos, 0.3, 0.7].map(|v| v * scale);
        let area = Raster {
            x: 0,
            y: 0,
            width: 150,
            height: 200,
        };
        let whole = document.render(&transform, area).unwrap();
        for (x, y) in [(0, 0), (40, 30), (110, 160)] {
            let tile = Raster {
                x,
                y,
                width: 40,
                height: 40,
            };
            let tile = document.render(&transform, tile).unwrap();
            for (row, pixels) in tile.pixels.chunks(4 * 40).enumerate() {
                let at = 4 * ((y as usize + row) * 150 + x as usize);
                assert_eq!(pixels, &whole.pixels[at..][..4 * 40], "{scale} {angle}");
            }
        }
        let inverse = crate::paint::invert(&transform).unwrap();
        let source = |x: f64, y: f64| crate::paint::apply(&inverse, [x, y]);
        let (mut drawn, mut sampled) = (0.0, 0.0);
        for (i, pixel) in whole.pixels.chunks_exact(4).enumerate() {
            let (x, y) = ((i % 150) as f64, (i / 150) as f64);
            let inside = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
                .iter()
                .all(|c| {
                    let [u, v] = source(x + c[0], y + c[1]);
                    (0.0..width as f64).contains(&u) && (0.0..height as f64).contains(&v)
                });
            if !inside {
                continue;
            }
            let value = f64::from(pixel[0]);
            let sample = bilinear(source(x + 0.5, y + 0.5));
            if scale > 0.5 {
                assert!(
                    (value - sample).abs() < 0.51,
                    "{scale} {angle}: {value} {sample}"
                );
                continue;
            }
            let points = (0..256).map(|i| {
                let (i, j) = (f64::from(i % 16), f64::from(i / 16));
                let [u, v] = source(x + (i + 0.5) / 16.0, y + (j + 0.5) / 16.0);
                texel(u as usize, v as usize)
            });
            let average = points.sum::<f64>() / 256.0;
            drawn += (value - average).powi(2);
            sampled += (sample - average).powi(2);
        }
        assert!(
            drawn.sqrt() <= sampled.sqrt() * 2.0 / 3.0,
            "{scale} {angle}: {} {}",
            drawn.sqrt(),
            sampled.sqrt()
        );
    }
}

/// Each of 400 uses shows another part of one image, whose decoding for
/// each would pass the document's work.
#[test]
fn decodes_an_image_once_for_all_that_draw_it() {
    let href = data_uri("png", &solid(1100, 1100, [255, 0, 0]));
    let parts: String = (0..400)
        .map(|i| {
            let (x, y) = (i % 20, i / 20);
            format!(
                r##"<svg x="{x}" y="{y}" width="1" height="1">
                      <use href="#i" x="{}" y="{}"/></svg>"##,
                -50 * x,
                -50 * y
            )
        })
        .collect();
    let svg = doc(&format!(
        r#"<defs><image id="i" href="{href}"/></defs>{parts}"#
    ));
    let p = draw(&svg, 20, 20);
    assert!(
        p.pixels
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
}

/// The images of a glyph share one draw's decoding work, one that would
/// pass it being skipped while the rest draws; those of a document drawn on
/// its own share more.
#[test]
fn caps_the_decoding_work_of_a_glyph_s_images_below_a_document_s() {
    let image = |uri: &str| format!(r#"<image width="8" height="8" href="{uri}"/>"#);
    let red = image(&data_uri("png", &solid(1100, 1100, [255, 0, 0])));
    let rect = r#"<rect x="4" width="4" height="8"/>"#;
    // Whether the red image draws, over the rect or not.
    let drawn = |images: &str, opentype: bool| {
        let svg = doc(&format!(r#"<g id="glyph1">{images}{red}{rect}</g>"#));
        let document = SvgDocument::parse_as(svg.as_bytes(), &Limits::DEFAULT, true).unwrap();
        let identity = crate::paint::IDENTITY;
        let p = match opentype {
            true => document
                .render_element(1, 8.0, Vec::new(), [0.0; 4], &identity)
                .unwrap()
                .map(|(p, ..)| p)
                .unwrap(),
            false => draw(&svg, 8, 8),
        };
        let holds = |color: [u8; 4]| p.pixels.chunks_exact(4).any(|pixel| pixel == color);
        assert!(holds([0, 0, 0, 255]));
        holds([255, 0, 0, 255])
    };
    assert!(drawn("", true));
    // Two broken images of 2.048 × 2.048 leave less than a fifth of a
    // glyph's.
    let broken = image(&data_uri("png", &broken_png(2048, 2048))).repeat(2);
    assert!(!drawn(&broken, true));
    assert!(drawn(&broken, false));
}

#[test]
fn skips_broken_images_while_the_rest_draws() {
    let mut corrupt = solid(4, 4, [255, 0, 0]);
    let last = corrupt.len() - 20;
    corrupt[last] ^= 0xff;
    // An image declaring 2³² pixels in a few bytes.
    let mut bomb = solid(4, 4, [255, 0, 0]);
    bomb[16..24].copy_from_slice(&[0, 1, 0, 0, 0, 1, 0, 0]);
    let crc = crc32(crc32(0, b"IHDR"), &bomb[16..29]);
    bomb[29..33].copy_from_slice(&crc.to_be_bytes());
    for broken in [corrupt, bomb, b"not a png".to_vec()] {
        let svg = doc(&format!(
            r#"<image width="20" height="20" href="{}"/><rect width="5" height="5"/>"#,
            data_uri("png", &broken)
        ));
        let p = draw(&svg, 20, 20);
        assert_eq!(at(&p, 2, 2), [0, 0, 0, 255]);
        assert_eq!(at(&p, 10, 10), [0, 0, 0, 0]);
    }
    // A JPEG labelled as a PNG fails to decode as one.
    let svg = doc(&format!(
        r#"<image width="8" height="8" href="{}"/>"#,
        data_uri("png", &jpeg_gray())
    ));
    assert!(draw(&svg, 8, 8).pixels.iter().all(|&v| v == 0));
}

#[test]
fn rejects_documents_over_the_limits() {
    let limits = Limits {
        input: 64,
        ..Limits::DEFAULT
    };
    let big = doc(&"<g/>".repeat(20));
    assert_eq!(
        SvgDocument::parse(big.as_bytes(), &limits),
        Err(Error::InputSize)
    );
    let limits = Limits {
        elements: 10,
        ..Limits::DEFAULT
    };
    assert!(matches!(
        SvgDocument::parse(big.as_bytes(), &limits),
        Err(Error::Xml(_))
    ));
    // use fans out: three levels of ten uses of a rect draw a thousand.
    let mut body = String::from(r#"<defs><rect id="glyph0" width="1" height="1"/>"#);
    for level in 1..=3 {
        body.push_str(&format!(r#"<g id="glyph{level}">"#));
        for _ in 0..10 {
            body.push_str(&format!(r##"<use href="#glyph{}"/>"##, level - 1));
        }
        body.push_str("</g>");
    }
    body.push_str(r##"</defs><use href="#glyph3"/>"##);
    let limits = Limits {
        instances: 1000,
        ..Limits::DEFAULT
    };
    assert_eq!(
        SvgDocument::parse(doc(&body).as_bytes(), &limits),
        Err(Error::Limit("elements drawn"))
    );
    let limits = Limits {
        segments: 1000,
        ..Limits::DEFAULT
    };
    assert_eq!(
        SvgDocument::parse(doc(&body).as_bytes(), &limits),
        Err(Error::Limit("path segments drawn"))
    );
    assert!(SvgDocument::parse(doc(&body).as_bytes(), &Limits::DEFAULT).is_ok());
    // An SVG-in-OpenType document's glyphs count as they draw: 2 draws 100
    // rects, each in a use, and 3 ten times that.
    let limits = Limits {
        instances: 1000,
        ..Limits::DEFAULT
    };
    let document = SvgDocument::parse_as(doc(&body).as_bytes(), &limits, true).unwrap();
    let glyph = |glyph: u16| {
        let black = [0.0, 0.0, 0.0, 1.0];
        let work = document.element_work(glyph, 20.0, Vec::new(), black, &crate::paint::IDENTITY);
        work.map(|_| ())
    };
    assert_eq!(glyph(2), Ok(()));
    assert_eq!(glyph(3), Err(Error::Limit("elements drawn")));
    // Path data is kept as outline commands, at most 64 MiB of them, whether
    // it draws or not: 622.000 arcs of 3 cubics, each of 28 bytes and 8 that
    // mark it an arc's, come to 64,1 MiB from 7,5 MB.
    let arcs = |n: usize| {
        let arc = "a1 1 0 101 1".repeat(n);
        SvgDocument::parse(
            doc(&format!(r#"<defs><path d="M0 0{arc}"/></defs>"#)).as_bytes(),
            &Limits::DEFAULT,
        )
        .map(|_| ())
    };
    assert_eq!(arcs(621_000), Ok(()));
    assert_eq!(arcs(622_000), Err(Error::Limit("path data")));
    // Not an SVG root, or not UTF-8.
    assert_eq!(
        SvgDocument::parse(b"<svg/>", &Limits::DEFAULT),
        Err(Error::NotSvg)
    );
    assert_eq!(
        SvgDocument::parse(&[0xff, 0xfe], &Limits::DEFAULT),
        Err(Error::Encoding)
    );
}

#[test]
fn counts_the_children_that_draw_nothing_for_each_reference() {
    let limits = Limits {
        instances: 900,
        ..Limits::DEFAULT
    };
    let rest = "<defs/>".repeat(10);
    for (kind, attribute, child) in [
        ("mask", "mask", ""),
        ("pattern", "fill", ""),
        ("clipPath", "clip-path", ""),
        ("linearGradient", "fill", "<stop/><stop/>"),
        ("filter", "filter", "<feFlood/>"),
    ] {
        let drawn = |rects: usize| {
            let rect = format!(r##"<rect width="5" height="5" {attribute}="url(#r)"/>"##);
            let svg = doc(&format!(
                r#"<{kind} id="r" width="1" height="1">{rest}{child}</{kind}>{}"#,
                rect.repeat(rects)
            ));
            let document = SvgDocument::parse(svg.as_bytes(), &limits).unwrap();
            let area = Raster {
                x: 0,
                y: 0,
                width: 20,
                height: 20,
            };
            document.render(&crate::paint::IDENTITY, area).map(|_| ())
        };
        assert_eq!(drawn(50), Ok(()), "{kind}");
        assert_eq!(drawn(100), Err(Error::Limit("elements drawn")), "{kind}");
    }
}

#[test]
fn counts_what_it_measures_for_bounding_boxes() {
    // Symbols nested `levels` deep, each drawing the next at two sizes of its
    // own, so the last at 2^levels, in a group that is measured but, clipped
    // by an empty clip path, not drawn; in a mask, which parsing does not
    // count.
    let measured = |levels: usize, limits: Limits| {
        let symbols: String = (0..levels)
            .map(|k| {
                let next = |size| {
                    format!(
                        r##"<use href="#s{}" width="{size}%" height="50%"/>"##,
                        k + 1
                    )
                };
                format!(
                    r#"<symbol id="s{k}">{}{}</symbol>"#,
                    next(50 + k),
                    next(80 + k)
                )
            })
            .collect();
        let svg = doc(&format!(
            r##"<clipPath id="c"/>
                <defs>{symbols}<symbol id="s{levels}"><rect width="5" height="5"/></symbol></defs>
                <mask id="m"><g clip-path="url(#c)"><use href="#s0"/></g></mask>
                <rect width="20" height="20" mask="url(#m)"/>"##
        ));
        let document = SvgDocument::parse(svg.as_bytes(), &limits).unwrap();
        let area = Raster {
            x: 0,
            y: 0,
            width: 20,
            height: 20,
        };
        document.render(&crate::paint::IDENTITY, area).map(|_| ())
    };
    // A use and the symbol it draws for each size, and the last's rects: more
    // than the document's own 27.
    let elements = Limits {
        instances: 2 * (2 * 64 - 1) + 64 - 27,
        ..Limits::DEFAULT
    };
    assert_eq!(measured(6, elements), Ok(()));
    assert_eq!(measured(7, elements), Err(Error::Limit("elements drawn")));
    // Those of the last's rects, and of the masked one, more than the two
    // rects' own.
    let segments = Limits {
        segments: 5 * 64 + 5 - 2 * 5,
        ..Limits::DEFAULT
    };
    assert_eq!(measured(6, segments), Ok(()));
    assert_eq!(
        measured(7, segments),
        Err(Error::Limit("path segments drawn"))
    );
}

#[test]
fn counts_at_least_the_bytes_a_document_keeps() {
    let filled = |open: &str, body: &str, close: &str| {
        let body = format!("{open}{}{close}", body.repeat(1000));
        SvgDocument::parse(doc(&body).as_bytes(), &Limits::DEFAULT).unwrap()
    };
    let documents = [
        filled("", r#"<g/>"#, ""),
        filled("", r#"<svg width="9" viewBox="0 0 9 9"/>"#, ""),
        filled("", r##"<use href="#a" x="1"/><symbol id="a"/>"##, ""),
        filled("", r#"<rect rx="1"/><circle/><ellipse/><line/>"#, ""),
        filled(r#"<path d="M0 0"#, "h1", r#""/>"#),
        filled(r#"<polygon points=""#, "1 ", r#""/>"#),
        filled(r#"<image href=""#, "a", r#""/>"#),
        filled("", "<linearGradient/><radialGradient/><stop/>", ""),
        filled("", "<pattern/><mask/><clipPath/><filter/>", ""),
        filled("<filter><feMerge>", "<feMergeNode/>", "</feMerge></filter>"),
        filled("<filter>", r#"<feBlend in="a" result="b"/>"#, "</filter>"),
        filled(
            "",
            r##"<g fill="red" stroke="url(#a) red" color="red"/>"##,
            "",
        ),
        filled(r#"<g stroke-dasharray=""#, "1 ", r#""/>"#),
        filled(r#"<g filter=""#, "url(#a) ", r#""/>"#),
    ];
    for (i, document) in documents.iter().enumerate() {
        // A copy holds the same bytes, but for the lists it shares.
        let (_copy, held) = crate::test_memory::peak_while(|| document.clone());
        assert!(
            held <= document.bytes(),
            "{i}: {held} of {}",
            document.bytes()
        );
    }
    // An element without values counts none.
    let nodes = 1001 * size_of::<tree::Node>() + size_of::<element::Viewport>();
    assert_eq!(documents[0].bytes(), nodes);
    // Shared lists count whole: 1.000 lengths, and 1.000 ids.
    assert!(documents[12].bytes() >= 1000 * size_of::<units::Length>());
    assert!(documents[13].bytes() >= 1000 * size_of::<tree::Id>());
    // Ids of their own, each a glyph's.
    let ids: String = (0..5000)
        .map(|i| format!(r#"<g id="glyph{i}"/>"#))
        .collect();
    let document = SvgDocument::parse_as(doc(&ids).as_bytes(), &Limits::DEFAULT, true).unwrap();
    let (_copy, held) = crate::test_memory::peak_while(|| document.clone());
    assert!(held <= document.bytes(), "{held} of {}", document.bytes());
}

#[test]
fn charges_the_geometry_it_builds_to_the_pictures_work() {
    let compile = |body: &str, size: f32| {
        let document = SvgDocument::parse(doc(body).as_bytes(), &Limits::DEFAULT).unwrap();
        let context = style::Context {
            palette: Vec::new(),
            foreground: [0.0, 0.0, 0.0, 1.0],
            opentype: false,
            reads_foreground: Default::default(),
        };
        let area = Raster {
            x: 0,
            y: 0,
            width: 20,
            height: 20,
        };
        let (root, identity) = (render::Root::Document(area), &crate::paint::IDENTITY);
        let most = f64::INFINITY;
        let compiled = render::compile(&document, &context, root, identity, size, Some(area), most);
        compiled.map(|compiled| compiled.work.spent)
    };
    // At 1.024 px the picture may take 406.847.488.
    let work = |body: &str| compile(body, 1024.0).unwrap();
    // A stroke of zero-length butt dashes draws nothing, but each instance
    // charges its 2 dash lengths resolved, and its 2 commands, 2 dash
    // lengths, 1 part, 200.000 dots, and 199.999 gaps stroked, 8 units each.
    let body = r##"<defs><path id="p" d="M0 0H200000" fill="none" stroke="black"
              stroke-dasharray="0 1"/></defs><use href="#p"/><use href="#p"/><use href="#p"/>"##;
    let dotted = work(body);
    assert_eq!(dotted, 3 * (2 + 400_004 * 8));
    // The same charge passes the limit of a picture drawn at 20 px,
    // 6.918.144.
    assert!(dotted > crate::paint::max_work(20.0));
    let refused = Err(Error::Paint(crate::paint::Error::Work));
    assert_eq!(compile(body, 20.0), refused);
    // Fewer pixels for a turned element with a filter do not help there.
    let turned = format!(
        r##"<filter id="f"><feOffset/></filter><g transform="rotate(45)" filter="url(#f)">
              <rect width="9" height="9"/>{body}</g>"##
    );
    assert_eq!(compile(&turned, 20.0), refused);
    // A dash array is resolved and charged only for a stroked shape.
    let lengths = "1 ".repeat(4096);
    let rect = r#"<rect width="10" height="10"/>"#;
    let unstroked = work(&format!(r#"<g stroke-dasharray="{lengths}">{rect}</g>"#));
    let stroked = work(&format!(
        r#"<g stroke-dasharray="{lengths}" stroke="black">{rect}</g>"#
    ));
    assert!(unstroked < 1000, "{unstroked}");
    assert!(stroked > 5 * 4096, "{stroked}");
    // It is shared by the styles that inherit it, not copied.
    let context = style::Context {
        palette: Vec::new(),
        foreground: [0.0, 0.0, 0.0, 1.0],
        opentype: false,
        reads_foreground: Default::default(),
    };
    let mut declared = Declarations::default();
    declared.declare("stroke-dasharray", &lengths, &mut Reader::new(false));
    let parent = style::Style::initial(&context).child(&declared.0, &context);
    let child = parent.child(&[], &context);
    let (Some(a), Some(b)) = (&parent.stroke_dasharray, &child.stroke_dasharray) else {
        panic!("no dash array");
    };
    assert!(std::sync::Arc::ptr_eq(a, b));
    // A fill charges the points it samples and twice its union's work.
    let filled = work(r#"<path d="M0 0H10V10H0Z M2 2H8V8H2Z"/>"#);
    assert!((10..1000).contains(&filled), "{filled}");
    // What a shape fills outside the picture takes no work beyond its commands:
    // here 2.000 waves (4.002 commands at 4 each) that reach 10⁴ px to the right.
    let waves = work(&format!(r#"<path d="M0 0{}H0"/>"#, "l5 9V0".repeat(2000)));
    assert!((16_000..16_200).contains(&waves), "{waves}");
}

/// `open` `depth` times around a rect, then `close` as often, after
/// `defs`, in a 20 × 20 document.
fn nested(open: &str, close: &str, depth: usize, defs: &str) -> String {
    let rect = r#"<rect width="10" height="10"/>"#;
    doc(&format!(
        "{defs}{}{rect}{}",
        open.repeat(depth),
        close.repeat(depth)
    ))
}

#[test]
fn draws_nesting_at_its_limit_within_a_2_mib_stack() {
    // The document's root is the XML reader's first of 256 levels, the
    // rect its last: 254 levels between, which `use` takes past the
    // renderer's 256. A debug build's frames are the largest.
    let defs = r#"<defs><clipPath id="c"><rect width="15" height="15"/></clipPath>
        <mask id="m"><rect width="20" height="20" fill="white"/></mask>
        <filter id="f"><feOffset/></filter>
        <filter id="u" filterUnits="userSpaceOnUse" x="0" y="0" width="20" height="20">
          <feOffset dx="1"/></filter></defs>"#;
    let effects = r#"<g opacity="0.9" clip-path="url(#c)" mask="url(#m)" filter="url(#f)">"#;
    let deep = format!(
        r#"<defs><g id="d0">{}<rect width="10" height="10"/>{}</g></defs>"#,
        "<g>".repeat(200),
        "</g>".repeat(200)
    );
    // Uses, each in a group of its own, chained 30 deep onto the deep
    // group: 30 × 2 + 202 levels.
    let mut chain = deep.clone();
    for k in 1..=30 {
        chain.push_str(&format!(
            r##"<defs><g id="d{k}"><use href="#d{}"/></g></defs>"##,
            k - 1
        ));
    }
    chain.push_str(r##"<use href="#d30"/>"##);
    // Masks chained 30 deep, the last masking with the deep group, a
    // reference short of the limit.
    let mut masks = deep.clone();
    masks.push_str(r##"<mask id="k0"><use href="#d0"/></mask>"##);
    for k in 1..30 {
        masks.push_str(&format!(
            r##"<mask id="k{k}"><rect width="20" height="20" fill="white" mask="url(#k{})"/></mask>"##,
            k - 1
        ));
    }
    masks.push_str(r##"<rect width="20" height="20" mask="url(#k29)"/>"##);
    // Patterns chained 29 deep, each tile drawn into an image of its own
    // as the content nests, the last drawing the deep group.
    let mut patterns = deep.clone();
    let tile = r#"patternUnits="userSpaceOnUse" width="10" height="10""#;
    patterns.push_str(&format!(
        r##"<pattern id="p0" {tile}><use href="#d0"/></pattern>"##
    ));
    for k in 1..29 {
        patterns.push_str(&format!(
            r##"<pattern id="p{k}" {tile}><rect width="10" height="10" fill="url(#p{})"/></pattern>"##,
            k - 1
        ));
    }
    patterns.push_str(r##"<rect width="20" height="20" fill="url(#p28)"/>"##);
    // Clip paths chained 31 deep on a rect 220 levels down.
    let mut clips = String::from(r#"<clipPath id="q0"><rect width="15" height="15"/></clipPath>"#);
    for k in 1..31 {
        clips.push_str(&format!(
            r##"<clipPath id="q{k}"><rect width="15" height="15" clip-path="url(#q{})"/></clipPath>"##,
            k - 1
        ));
    }
    clips.push_str(&format!(
        r##"{}<rect width="10" height="10" clip-path="url(#q30)"/>{}"##,
        "<g>".repeat(220),
        "</g>".repeat(220)
    ));
    // Viewports clipping at every level, and effects at every level, are
    // compiled to the deepest level; the paint pipeline's groups then stop
    // at 64.
    let depth = Err(Error::Paint(crate::paint::Error::Depth));
    let cases = [
        (
            nested(r#"<svg width="20" height="20">"#, "</svg>", 254, ""),
            depth.clone(),
        ),
        (nested("<g>", "</g>", 254, ""), Ok(())),
        (nested(effects, "</g>", 254, defs), depth),
        // Each level's box measured through every level below it.
        (
            nested(r#"<g filter="url(#f)">"#, "</g>", 1, defs).replace(
                r#"<rect width="10" height="10"/>"#,
                &format!(
                    "{}<rect width=\"10\" height=\"10\"/>{}",
                    "<g>".repeat(253),
                    "</g>".repeat(253)
                ),
            ),
            Ok(()),
        ),
        // Filters under a rotation, each drawn as an image of its own.
        (
            nested(
                r#"<g transform="rotate(0.01)" filter="url(#u)">"#,
                "</g>",
                254,
                defs,
            ),
            Ok(()),
        ),
        (doc(&chain), Err(Error::Limit("element nesting"))),
        (doc(&masks), Ok(())),
        (doc(&patterns), Ok(())),
        (doc(&clips), Ok(())),
    ];
    let drawn = std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || {
            cases
                .into_iter()
                .map(|(svg, expected)| (try_draw(&svg, 20, 20).map(|_| ()), expected))
                .collect::<Vec<_>>()
        })
        .unwrap()
        .join()
        .unwrap();
    let (results, expected): (Vec<_>, Vec<_>) = drawn.into_iter().unzip();
    assert_eq!(results, expected);
}

#[test]
fn rejects_references_nested_too_deeply() {
    let mut body = String::from(r#"<defs><rect id="u0" width="1" height="1"/>"#);
    for level in 1..=40 {
        body.push_str(&format!(r##"<use id="u{level}" href="#u{}"/>"##, level - 1));
    }
    body.push_str(r##"</defs><use href="#u40"/>"##);
    assert_eq!(
        try_draw(&doc(&body), 20, 20),
        Err(Error::Limit("reference depth"))
    );
}

#[test]
fn opentype_documents_ignore_switch_and_links_and_read_palettes() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
        <g id="glyph1"><switch><rect width="5" height="5"/></switch>
          <a><rect width="5" height="5"/></a>
          <rect x="10" width="5" height="5" fill="var(--color1, red)"/></g></svg>"#;
    let document = SvgDocument::parse_as(svg.as_bytes(), &Limits::DEFAULT, true).unwrap();
    let palette = vec![Some([0.0, 0.0, 1.0, 1.0]), Some([0.0, 1.0, 0.0, 1.0])];
    let identity = crate::paint::IDENTITY;
    let (p, x, y, _) = document
        .render_element(1, 20.0, palette, [0.0; 4], &identity)
        .unwrap()
        .unwrap();
    assert_eq!((x, y, p.width, p.height), (10, 0, 5, 5));
    assert_eq!(at(&p, 2, 2), [0, 255, 0, 255]);
    let other = document.render_element(2, 20.0, Vec::new(), [0.0; 4], &identity);
    assert_eq!(other, Ok(None));
}

#[test]
fn finds_a_glyph_by_its_exact_id() {
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg"><g id="glyph07"/><g id="glyph+7"/>
        <use href="#glyph8"/><g id="glyph65536"/><g id="glyph"/><g id="glyph0"/>
        <rect id="glyph7" width="5" height="5"/><g id="glyph7"/></svg>"##;
    let document = SvgDocument::parse_as(svg.as_bytes(), &Limits::DEFAULT, true).unwrap();
    let found: Vec<u16> = (0..=u16::MAX)
        .filter(|&g| document.has_element(g))
        .collect();
    assert_eq!(found, [0, 7]);
    // Of two with one id, the first.
    let identity = crate::paint::IDENTITY;
    let glyph = document.render_element(7, 20.0, Vec::new(), [0.0; 4], &identity);
    assert!(glyph.unwrap().is_some());
}

#[test]
fn blurs_by_huge_deviations_without_overflow() {
    let svg = doc(
        r#"<filter id="h"><feGaussianBlur stdDeviation="1e39"/></filter>
           <rect width="5" height="5" filter="url(#h)"/>"#,
    );
    draw(&svg, 20, 20);
}

#[test]
fn reads_a_non_ascii_alignment_as_malformed() {
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"
        viewBox="0 0 10 20" preserveAspectRatio="xMiéMid"><rect width="10" height="20"/></svg>"##;
    // The default, xMidYMid meet: the box centred.
    let p = draw(svg, 20, 20);
    assert_eq!(at(&p, 10, 10)[3], 255);
    assert_eq!(at(&p, 2, 10)[3], 0);
}

#[test]
fn effects_size_by_the_box_of_their_own_user_space() {
    // A use's x and y belong to its own transform: its filter region
    // surrounds the drawn rect.
    let svg = doc(r##"<defs><rect id="r" width="4" height="4"/>
             <filter id="f"><feFlood flood-color="#00ff00"/></filter></defs>
           <use href="#r" x="8" y="8" filter="url(#f)"/>"##);
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 10, 10), [0, 255, 0, 255]);
    assert_eq!(at(&p, 2, 2), [0, 0, 0, 0]);
    // The root's mask applies in the space its viewBox sets up.
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="20"
        height="20" mask="url(#m)"><mask id="m"><rect width="40" height="40" fill="white"/></mask>
        <rect width="40" height="40"/></svg>"##;
    let p = draw(svg, 20, 20);
    assert_eq!(at(&p, 10, 10), [0, 0, 0, 255]);
    assert_eq!(at(&p, 19, 19), [0, 0, 0, 255]);
}

#[test]
fn a_negative_deviation_disables_the_blur() {
    let svg = doc(
        r#"<filter id="n" filterUnits="userSpaceOnUse" x="0" y="0" width="20" height="20">
             <feGaussianBlur stdDeviation="-1 3"/></filter>
           <rect x="10" y="10" width="5" height="5" filter="url(#n)"/>"#,
    );
    // The result is the input: the edges stay sharp.
    let p = draw(&svg, 20, 20);
    assert_eq!(at(&p, 12, 12), [0, 0, 0, 255]);
    assert_eq!(at(&p, 12, 16), [0, 0, 0, 0]);
}

#[test]
fn unresolved_palette_variables_without_fallbacks_are_unset() {
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg">
        <g id="glyph1" fill="#00ff00"><rect width="5" height="5" fill="var(--color9)"/>
          <rect x="5" width="5" height="5" fill="var(--color9, var(--color8))"/></g></svg>"##;
    let document = SvgDocument::parse_as(svg.as_bytes(), &Limits::DEFAULT, true).unwrap();
    let identity = crate::paint::IDENTITY;
    let (p, ..) = document
        .render_element(1, 20.0, vec![None], [0.0; 4], &identity)
        .unwrap()
        .unwrap();
    assert_eq!(at(&p, 2, 2), [0, 255, 0, 255]);
    assert_eq!(at(&p, 7, 2), [0, 255, 0, 255]);
}

#[test]
fn a_fill_past_the_limit_abandons_the_document() {
    // A zigzag of 2.000 lines down 16 px, whose union takes too long, so drawn
    // four times as large: each line crosses 64 rows, 520 units. Ten uses of it
    // take 1,04 × 10⁷, past the limit of a picture drawn in 16 px, 6,4 × 10⁶,
    // and what the document's own 2.000 segments add, as fills, as clips, and
    // stroked, a stroke's outline filled as a shape is, and within that of one
    // drawn in 256 px.
    let lines = " l0.0005 16 l0.0005 -16".repeat(1000);
    let drawn = |times: usize, attributes: &str, users: &str, rest: &str| {
        let users = users.repeat(times);
        doc(&format!(
            r##"<defs><path id="p" fill-rule="evenodd" d="M0 0{lines}" {attributes}/>
                  <clipPath id="c"><use href="#p" clip-rule="evenodd"/></clipPath></defs>
                {users}{rest}"##
        ))
    };
    let used = r##"<use href="#p"/>"##;
    let clipped = r##"<rect width="16" height="16" clip-path="url(#c)"/>"##;
    let stroked = r#"fill="none" stroke="black" stroke-width="0.01""#;
    for (attributes, users) in [("", used), ("", clipped), (stroked, used)] {
        let svg = drawn(40, attributes, users, "");
        assert_eq!(
            try_draw(&svg, 16, 16).map(|_| ()),
            Err(Error::Paint(crate::paint::Error::Work))
        );
        assert_eq!(try_draw(&svg, 256, 256).map(|_| ()), Ok(()));
    }
    let once = drawn(1, "", used, "");
    assert_eq!(try_draw(&once, 16, 16).map(|_| ()), Ok(()));
}

/// A document's own path segments never pass the limits, however small it draws,
/// since what each takes there adds to them.
#[test]
fn a_map_of_many_points_draws_at_any_size() {
    // 300.000 points around a circle, filled and stroked with round joins.
    let points: String = (0..300_000)
        .map(|i| {
            let (y, x) = (f64::from(i) / 300_000.0 * std::f64::consts::TAU).sin_cos();
            format!("{:.4} {:.4} ", 10.0 + 9.0 * x, 10.0 + 9.0 * y)
        })
        .collect();
    let map = doc(&format!(
        r#"<path d="M{points}z" fill="blue" stroke="red" stroke-width=".1"
             stroke-linejoin="round"/>"#
    ));
    let p = draw(&map, 20, 20);
    assert_eq!(at(&p, 10, 10), [0, 0, 255, 255]);
    assert!(at(&p, 19, 10)[0] > 0);
}

#[test]
fn strokes_a_path_of_any_length_or_says_that_it_does_not() {
    // To and fro over 1.024 × 400 px, 1 px lower each time, going up and down with
    // each pixel: 409.600 corners (> 2²⁰ stroke curves, past the old 2¹⁹ vertex
    // silent-drop threshold) covers everything; 614.400 corners passes the 64 MiB
    // compiled-size limit and fails explicitly instead of silently dropping.
    let limits = Limits {
        segments: 1 << 20,
        ..Limits::DEFAULT
    };
    let row = |way: &str| format!("{way}1 .2 {way}1 -.2 ").repeat(512);
    let draw = |pairs: usize| {
        let height = 2 * pairs;
        let rows = format!("{}0 1 {}0 1 ", row(""), row("-")).repeat(pairs);
        let document = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="{height}"
                viewBox="0 0 1024 {height}">
              <path fill="none" stroke="black" stroke-width="3" d="M0 0l{rows}"/></svg>"#
        );
        draw_within(&limits, &document, 1024, height as u32)
    };
    let picture = draw(200).unwrap();
    assert!(
        picture
            .pixels
            .iter()
            .skip(3)
            .step_by(4)
            .all(|&alpha| alpha == 255)
    );
    assert_eq!(draw(300).map(|_| ()), Err(Error::Limit("compiled size")));
}

/// The shapes of a document of `body` in a 20 × 20 viewport, at one pixel a
/// CSS pixel.
fn shapes(body: &str) -> Result<Shapes, Error> {
    let document = SvgDocument::parse(doc(body).as_bytes(), &Limits::DEFAULT)?;
    document.shapes(&crate::paint::IDENTITY)
}

#[test]
fn lists_the_drawn_shapes_in_order() {
    use crate::raster::FillRule;
    use crate::stroke::{Cap, Join, StrokeStyle};
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48"
             viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
             stroke-linecap="round" stroke-linejoin="round">
           <defs><line id="l" x1="1" x2="50%" y2="3"/></defs>
           <path d="m2 3 1 1q1 0 1 1t1 1c0 1 1 1 1 0z" transform="translate(1 2)"/>
           <polyline points="1,2 3,4" stroke="none"/>
           <polyline points="1,2 3,4" visibility="hidden"/>
           <g display="none"><polyline points="1,2 3,4"/></g>
           <text>A</text>
           <rect width="5"/>
           <polygon points="1,2 3,4 5,2" fill="red" fill-rule="evenodd" stroke="none"
             fill-opacity=".5" opacity=".25"/>
           <use href="#l" x="7" stroke="#00f" stroke-opacity=".5"/>
         </svg>"##;
    let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
    let shapes = document.shapes(&[3.0, 0.0, 0.0, 3.0, 10.0, 0.0]).unwrap();
    assert_eq!(shapes.left_out, [""; 0]);
    let round = StrokeStyle {
        width: 2.0,
        cap: Cap::Round,
        join: Join::Round,
        ..StrokeStyle::default()
    };
    let solid = crate::paint::Paint::Solid;
    let stroke = |color| Some((solid(color), round.clone()));
    let path = Shape {
        path: vec![
            Command::Move([2.0, 3.0]),
            Command::Line([3.0, 4.0]),
            Command::Quad([4.0, 4.0], [4.0, 5.0]),
            Command::Quad([4.0, 6.0], [5.0, 6.0]),
            Command::Cubic([5.0, 7.0], [6.0, 7.0], [6.0, 6.0]),
            Command::Close,
        ],
        transform: [6.0, 0.0, 0.0, 6.0, 16.0, 12.0],
        fill: None,
        stroke: stroke([0.0, 0.0, 0.0, 1.0]),
        opacity: 1.0,
    };
    let polygon = Shape {
        path: vec![
            Command::Move([1.0, 2.0]),
            Command::Line([3.0, 4.0]),
            Command::Line([5.0, 2.0]),
            Command::Close,
        ],
        transform: [6.0, 0.0, 0.0, 6.0, 10.0, 0.0],
        fill: Some((solid([1.0, 0.0, 0.0, 0.5]), FillRule::EvenOdd)),
        stroke: None,
        opacity: 0.25,
    };
    let line = Shape {
        path: vec![Command::Move([1.0, 0.0]), Command::Line([12.0, 3.0])],
        transform: [6.0, 0.0, 0.0, 6.0, 52.0, 0.0],
        fill: None,
        stroke: stroke([0.0, 0.0, 1.0, 0.5]),
        opacity: 1.0,
    };
    assert_eq!(shapes.list, [path, polygon, line]);
    // As for a picture, nothing draws under a transform that is no map.
    let nowhere = document.shapes(&[f64::NAN; 6]);
    assert_eq!(nowhere, Ok(Shapes::default()));
}

#[test]
fn names_what_a_list_of_shapes_lacks() {
    let rect = r#"<rect width="9" height="9"/>"#;
    let left_out = |body: &str| {
        let shapes = shapes(body).unwrap();
        (shapes.list.len(), shapes.left_out)
    };
    for (body, listed, names) in [
        (rect.to_string(), 1, &[][..]),
        (
            format!(r#"<g opacity=".5">{rect}{rect}</g>"#),
            2,
            &["opacity"],
        ),
        (format!(r#"<g opacity="0">{rect}</g>"#), 0, &[]),
        (
            format!(r#"<g style="isolation:isolate">{rect}</g>"#),
            1,
            &[],
        ),
        (
            format!(r#"<g style="mix-blend-mode:screen">{rect}</g>"#),
            1,
            &["mix-blend-mode"],
        ),
        (
            format!(
                r##"<clipPath id="c">{rect}</clipPath><mask id="m">{rect}</mask>
                   <filter id="f"><feOffset dx="1"/></filter>
                   <g clip-path="url(#c)">{rect}</g>
                   <g filter="url(#f)" mask="url(#m)" clip-path="url(#c)">{rect}</g>"##
            ),
            2,
            &["clip-path", "mask", "filter"],
        ),
        (
            format!(r#"<svg width="5" height="5">{rect}</svg>"#),
            1,
            &["overflow"],
        ),
        (
            format!(r#"<svg width="5" height="5" overflow="visible">{rect}</svg>"#),
            1,
            &[],
        ),
        (
            r##"<pattern id="p" width="1" height="1"><path d="M0 0h1v1"/></pattern>
               <rect width="9" height="9" fill="url(#p)"/>
               <rect width="9" height="9" fill="url(#p)" stroke="red"/>"##
                .to_string(),
            1,
            &["pattern"],
        ),
        (
            r#"<image width="9" height="9" href="data:image/png;base64,"/>
               <image visibility="hidden"/>"#
                .to_string(),
            0,
            &["image"],
        ),
    ] {
        assert_eq!(left_out(&body), (listed, names.to_vec()), "{body}");
    }
    // A gradient is a paint like another, placed in pixels.
    let gradient = r##"<linearGradient id="g"><stop stop-color="red"/><stop offset="1"/>
           </linearGradient><rect x="2" width="8" height="4" fill="url(#g)"/>"##;
    let shapes = shapes(gradient).unwrap();
    assert_eq!(shapes.left_out, [""; 0]);
    let Some((crate::paint::Paint::Linear(linear), _)) = &shapes.list[0].fill else {
        panic!("{shapes:?}");
    };
    assert_eq!(linear.transform, [8.0, 0.0, 0.0, 4.0, 2.0, 0.0]);
}

#[test]
fn a_list_of_shapes_keeps_within_the_limits() {
    let repeated = |target: &str, times: usize| {
        let users = r##"<use href="#a"/>"##.repeat(times);
        doc(&format!("<defs>{target}</defs>{users}"))
    };
    let limits = Limits {
        segments: u64::MAX,
        ..Limits::DEFAULT
    };
    let list = |svg: &str| {
        let document = SvgDocument::parse(svg.as_bytes(), &limits).unwrap();
        let shapes = document.shapes(&crate::paint::IDENTITY);
        shapes.map(|shapes| shapes.list.len())
    };
    // Each shape holds its 10.000 commands, 28 bytes each.
    let path = format!(r#"<path id="a" d="M0 0{}"/>"#, "h1".repeat(9_999));
    assert_eq!(list(&repeated(&path, 200)), Ok(200));
    let over = list(&repeated(&path, 240));
    assert_eq!(over, Err(Error::Limit("compiled size")));
    // And its own 50.000 dash lengths, each a unit of work.
    let dashes = "1 ".repeat(50_000);
    let rect =
        format!(r#"<rect id="a" width="9" height="9" stroke="red" stroke-dasharray="{dashes}"/>"#);
    assert_eq!(list(&repeated(&rect, 80)), Ok(80));
    let over = list(&repeated(&rect, 90));
    assert_eq!(over, Err(Error::Paint(crate::paint::Error::Work)));
}

#[test]
fn a_picture_of_one_colour_is_its_coverage_and_that_colour() {
    use crate::atlas::Kind;
    const RED: &str = r#"<path d="M1 1h9.5v9z" fill="red"/>"#;
    // An area that starts and ends within a block of eight pixels.
    let area = Raster {
        x: 3,
        y: 1,
        width: 14,
        height: 17,
    };
    let red = Some([1.0, 0.0, 0.0, 1.0]);
    let rect = r#"<rect x="4.5" width="9" height="9.5""#;
    let defs = r##"<clipPath id="c"><circle cx="8" cy="8" r="6"/></clipPath>
           <clipPath id="d"><circle r="9"/><circle cx="9" cy="9" r="3"/></clipPath>
           <mask id="m"><rect width="9" height="9" fill="white"/></mask>
           <linearGradient id="g"><stop stop-color="red"/><stop offset="1"/></linearGradient>
           <filter id="f"><feOffset dx="1"/></filter>"##;
    for (body, color) in [
        (RED.to_string(), red),
        // Shapes over one another, a semi-transparent one, faded, and clipped.
        (format!(r#"{RED}{rect} fill="none" stroke="red"/>"#), red),
        (
            format!(r#"{RED}{rect} fill="red" fill-opacity=".3"/>"#),
            red,
        ),
        (
            format!(r#"{RED}<g opacity=".4">{rect} fill="red"/>{RED}</g>"#),
            red,
        ),
        (
            format!(r#"{RED}<g clip-path="url(#c)">{rect} fill="red"/></g>"#),
            red,
        ),
        (
            format!(r#"<g color="lime">{rect} fill="currentColor"/></g>"#),
            Some([0.0, 1.0, 0.0, 1.0]),
        ),
        (
            format!(r#"{rect} fill="currentColor"/>"#),
            Some([0.0, 0.0, 0.0, 1.0]),
        ),
        (format!(r#"{RED}{rect}/>"#), None),
        // One that shows nowhere.
        (
            format!(r#"{RED}{rect} fill-opacity="0" stroke="lime" stroke-opacity="0"/>"#),
            red,
        ),
        // Outside the area, and too small to draw at this size.
        (format!(r#"{RED}<path d="M0 0h2v9"/>"#), None),
        (format!(r#"{RED}<path d="M9 9h.0001v.0001"/>"#), red),
        (format!(r##"{RED}{rect} fill="#ff0100"/>"##), None),
        (format!(r#"{rect} fill="url(#g)"/>"#), None),
        (
            format!(r#"{RED}<g mask="url(#m)">{rect} fill="red"/></g>"#),
            None,
        ),
        (
            format!(r#"{RED}<g clip-path="url(#d)">{rect} fill="red"/></g>"#),
            None,
        ),
        (
            format!(r#"{RED}<g filter="url(#f)">{rect} fill="red"/></g>"#),
            None,
        ),
        (
            format!(r#"{RED}<g style="mix-blend-mode:screen">{rect} fill="red"/></g>"#),
            None,
        ),
        (String::new(), None),
    ] {
        let svg = doc(&format!("<defs>{defs}</defs>{body}"));
        let document = SvgDocument::parse(svg.as_bytes(), &Limits::DEFAULT).unwrap();
        let picture = document.render(&crate::paint::IDENTITY, area).unwrap();
        let (image, own) = document.image(&crate::paint::IDENTITY, area).unwrap();
        assert_eq!(own, color, "{body}");
        let (kind, pixels) = match color {
            Some(_) => {
                let alphas = picture.pixels.chunks_exact(4).map(|p| p[3]);
                (Kind::Coverage, alphas.collect())
            }
            None => (Kind::Color, picture.pixels),
        };
        assert_eq!((image.kind, image.origin), (kind, [3, 1]), "{body}");
        assert_eq!((image.width, image.height), (14, 17), "{body}");
        assert_eq!(image.pixels, pixels, "{body}");
    }
}

#[test]
fn non_scaling_pattern_stroke_keeps_its_tiles() {
    let svg = doc(r#"<defs>
        <pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse">
            <rect width="4" height="4" fill="red"/>
        </pattern>
    </defs>
    <g id="glyph1" transform="scale(4)">
        <line x1="1" y1="2" x2="4" y2="2" stroke="url(#p)" stroke-width="6"
              vector-effect="non-scaling-stroke"/>
    </g>"#);
    let picture = draw(&svg, 20, 20);
    assert_eq!(at(&picture, 10, 8), [255, 0, 0, 255]);
    // With no prior area (as for a glyph), non-scaling stroke keeps area None.
    let document = SvgDocument::parse_as(svg.as_bytes(), &Limits::DEFAULT, true).unwrap();
    let (glyph, ..) = document
        .render_element(1, 20.0, Vec::new(), [0.0; 4], &crate::paint::IDENTITY)
        .unwrap()
        .unwrap();
    assert!(glyph.pixels.chunks_exact(4).any(|p| p == [255, 0, 0, 255]));
}

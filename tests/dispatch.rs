//! Whether the paint pipeline's loops over pixels run a kernel's
//! instructions in a build for a lower CPU level, as the workspace's
//! x86-64 builds are: pictures whose cost lies in one kind of loop each,
//! drawn with the SSE4.2 kernel and with AVX2's, and counted in retired
//! user-space instructions. A loop compiled for the build's CPU level alone
//! takes as many with either.
//!
//! A process keeps the kernel it chose, so this program runs itself once
//! for each. Debug builds, builds that have AVX2 throughout, CPUs without
//! it, and a counter the kernel refuses print "not run" and pass.

#[allow(dead_code)]
#[path = "common/counter.rs"]
mod counter;

use std::process::{Command, ExitCode};

use counter::Counter;
use faetype::paint::filter::{Filter, Input, Kind, Primitive};
use faetype::paint::*;
use faetype::raster::Raster;
use faetype::simd::Kernel;

/// The most instructions a picture may take with AVX2's kernel, of those it
/// takes with SSE4.2's.
const MOST: f64 = 0.85;

const SIZE: [u32; 2] = [1024, 64];

/// Pictures by the loop that takes most of their instructions.
fn pictures() -> Vec<(&'static str, Space, Vec<Op>)> {
    let fill = |paint| Op::Fill { shape: None, paint };
    let glass = || fill(Paint::Solid([0.3, 0.6, 0.2, 0.5]));
    let line = |interpolation| ColorLine {
        stops: [0.0, 1.0]
            .map(|v| Stop {
                offset: v,
                color: [v, 0.4, 1.0 - v, 1.0 - 0.5 * v],
            })
            .to_vec(),
        extend: Extend::Pad,
        interpolation,
    };
    let linear = |interpolation| {
        let p1 = [SIZE[0].into(), 30.0];
        let across = Linear::two_point([0.0; 2], p1, line(interpolation), IDENTITY);
        fill(Paint::Linear(across))
    };
    let light = || linear(Interpolation::LinearPremultiplied);
    let radial = Paint::Radial(Radial {
        c0: [500.0, 30.0],
        r0: 0.0,
        c1: [510.0, 32.0],
        r1: 600.0,
        line: line(Interpolation::LinearPremultiplied),
        transform: IDENTITY,
    });
    let group = |filter, mask: Vec<Op>| {
        let group = Group {
            filter,
            ..Group::new(Mode::SourceOver)
        };
        let content = [light(), Op::Push(group), light()];
        content.into_iter().chain(mask).chain([Op::Pop]).collect()
    };
    let region = [0, 0, SIZE[0] as i32, SIZE[1] as i32];
    let mut matrix = [0.1; 20];
    (matrix[0], matrix[6], matrix[12], matrix[18]) = (0.6, 0.5, 0.7, 0.8);
    let filtered = |kinds: Vec<Kind>| {
        let primitives = kinds.into_iter().map(|kind| Primitive {
            kind,
            subregion: region,
            space: Space::Linear,
        });
        let filter = Filter {
            region,
            primitives: primitives.collect(),
        };
        group(Some(filter.into()), Vec::new())
    };
    let input = Input::Source;
    let color_matrix = Kind::ColorMatrix { input, matrix };
    let blur = |sigma| Kind::Blur { input, sigma };
    let encoded = vec![linear(Interpolation::SrgbPremultiplied)];
    let mask = vec![Op::Mask(MaskKind::Luminance), light()];
    let hue = Op::Push(Group::new(Mode::Hue));
    vec![
        (
            "solid fills",
            Space::Linear,
            std::iter::once(light())
                .chain((0..8).map(|_| glass()))
                .collect(),
        ),
        ("linear gradients", Space::Linear, vec![light(), light()]),
        ("radial gradients", Space::Linear, vec![fill(radial)]),
        ("encoding linear light", Space::Linear, vec![light()]),
        ("encoding sRGB values", Space::Srgb, encoded),
        ("groups", Space::Linear, group(None, Vec::new())),
        ("masks", Space::Linear, group(None, mask)),
        (
            "blend modes",
            Space::Linear,
            vec![light(), hue, light(), Op::Pop],
        ),
        ("filters", Space::Linear, filtered(vec![color_matrix; 4])),
        (
            "narrow blurs",
            Space::Linear,
            filtered(vec![blur([0.9, 1.7]); 4]),
        ),
        (
            "wide blurs",
            Space::Linear,
            filtered(vec![blur([2.0, 5.0]); 4]),
        ),
    ]
}

/// Draws each picture with the kernel `name` and prints the instructions it
/// takes, a line each. O(pictures).
fn count(name: &str) -> Result<(), String> {
    let kernels = Kernel::supported();
    let kernel = kernels.iter().find(|kernel| kernel.name() == name);
    if !kernel.is_some_and(|kernel| kernel.choose()) {
        return Err(format!("this CPU lacks the {name} kernel"));
    }
    let counter = Counter::open()?;
    let area = Raster {
        x: 0,
        y: 0,
        width: SIZE[0],
        height: SIZE[1],
    };
    let mut counts = Vec::new();
    for (picture, space, ops) in pictures() {
        let draw = || execute(&ops, area, space, SIZE[0] as f32).map(|_| ());
        draw().map_err(|error| format!("{picture}: {error}"))?;
        counts.push(counter.count(draw).0);
    }
    counter.trouble()?;
    counts.iter().for_each(|count| println!("{count}"));
    Ok(())
}

/// What [`count`] prints with the kernel `name` in a process of its own.
fn counted(name: &str) -> Result<Vec<u64>, String> {
    let this = std::env::current_exe().map_err(|error| error.to_string())?;
    let run = Command::new(this).env("FAETYPE_DISPATCH", name).output();
    let output = run.map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().into());
    }
    let counts = String::from_utf8_lossy(&output.stdout);
    let counts = counts.lines().map(|line| line.parse());
    counts
        .collect::<Result<_, _>>()
        .map_err(|_| "no counts".into())
}

fn main() -> ExitCode {
    if let Ok(name) = std::env::var("FAETYPE_DISPATCH") {
        return match count(&name) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                ExitCode::FAILURE
            }
        };
    }
    if cfg!(any(debug_assertions, target_feature = "avx2")) {
        println!("dispatch: not run: only a release build without AVX2 shows it");
        return ExitCode::SUCCESS;
    }
    let (low, high) = match counted("sse4.2").and_then(|low| Ok((low, counted("avx2")?))) {
        Ok(counts) => counts,
        Err(error) => {
            println!("dispatch: not run: {error}");
            return ExitCode::SUCCESS;
        }
    };
    let mut failed = false;
    for (((name, ..), low), high) in pictures().iter().zip(low).zip(high) {
        let share = high as f64 / low as f64;
        let verdict = if share > MOST { "FAILED" } else { "pass" };
        println!("dispatch: {name}: {low} instructions, {high} with AVX2, {share:.2}: {verdict}");
        failed |= share > MOST;
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

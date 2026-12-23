//! The SVG renderer against resvg 0.50's test suite, which
//! `tools/fetch-data.sh` fetches into `target/data/resvg/`: each document
//! of `crates/resvg/tests/tests/` drawn at its reference PNG's size, the
//! document's size scaled to it as resvg's harness scales it.
//!
//! Both pictures compare as colour premultiplied in sRGB-encoded values,
//! the space SVG composites in and resvg stores its pixels in, each pixel
//! against the values the reference may stand for, given resvg's rounding
//! to premultiplied bytes and its PNG's straight bytes ([`distance`]). A
//! document is exact when every channel of every pixel is within one
//! 8-bit step; within the edge tolerance when every pixel off an
//! antialiased edge is, and every pixel on one within [`EDGE`], an edge
//! being a pixel whose 3 × 3 neighbourhood in either picture spans more
//! than [`STEP`], since resvg samples coverage and the path renderer
//! computes it exactly; and within two steps when, besides, some pixels
//! off the edges are two steps away, where resvg chains operations on
//! 8-bit values. Each kind is counted apart.
//!
//! Categories outside the design's feature set are not run, each with its
//! reason ([`EXCLUDED`]), and so are documents in other categories that
//! use such a feature ([`FEATURES`]), and those resvg's own harness does
//! not run ([`UNLISTED`]). Documents whose differences are understood and
//! listed in [`KNOWN`] with their reason and the largest difference they
//! may show still run and are counted apart; a listed one that passes is
//! printed, and an unlisted failure, or a listed one past its bound,
//! fails the suite. Set `SVG_DIFFS` to a directory to write each
//! failure's reference and rendering there as PPM files.
//!
//! **Margins.** Every runnable document that strokes, drawn with its
//! longer side at each of [`MARGIN_SIZES`] pixels, must keep each
//! stroke's fill work within [`paint::max_fill_work`] of that size /
//! [`STROKE_MARGIN`] ([`SvgDocument::stroke_work`]), so the limit keeps
//! that margin over real documents.
//!
//! **Pictures.** Every runnable document, drawn the same way at each of
//! [`MARGIN_SIZES`] pixels, must take at most [`paint::max_work`] of the
//! size / [`PICTURE_MARGIN`] in all, compilation, surface, and drawing
//! counted as drawing counts them ([`SvgDocument::picture_work`]), up to
//! 1.024 px; at 4.096 px, where the limit is its 2³¹ cap, the heaviest,
//! and the documents past the limit, are printed only.
//!
//! **Shapes.** Every runnable document and every Lucide icon
//! (`target/data/lucide/`) is drawn at each of [`SHAPE_SIZES`] pixels from its
//! list of shapes ([`SvgDocument::shapes`]) by the public flattener, overlap
//! test, and stroker, whose points round to `f32` pixels first. An icon must
//! come out within one step of a byte of what [`SvgDocument::render`] draws,
//! and a document within three, unless its list leaves something out, which
//! no icon's may.
//!
//! **One colour.** At the same sizes each comes out as
//! [`SvgDocument::image`] gives it: the same bytes, or, where it comes to one
//! colour, as every icon must, coverage that is the picture's alpha bit for
//! bit, and in that colour comes as near to the picture.
//!
//! The suite prints one line per category and one per exclusion reason,
//! the least stroke and picture margins at each size, and "not run"
//! without its data.

mod common;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use faetype::atlas::Image;
use faetype::color::{Rendered, Style, render};
use faetype::face::{Face, FaceInstance, Scratch};
use faetype::flatten::{Polygons, TOLERANCE, flatten};
use faetype::image::part::Part;
use faetype::image::{Form, MAX_WORK, Work, color, png};
use faetype::outline::Command;
use faetype::overlap::Sweep;
use faetype::paint::{self, Group, Mode, Op, Picture, Space};
use faetype::raster::{FillRule, Raster};
use faetype::stroke::stroke;
use faetype::svg::{Error, Limits, Shape, SvgDocument};

use common::number;

/// Categories the design leaves out, with the reason.
const EXCLUDED: &[(&str, &str)] = &[
    ("text/", "text elements are not drawn (design.md, SVG)"),
    ("painting/marker", "markers are not drawn (design.md, SVG)"),
    (
        "painting/context",
        "context paints come from markers and use content, not drawn",
    ),
    (
        "painting/paint-order",
        "paint-order is not among the design's properties",
    ),
    (
        "painting/shape-rendering",
        "shape-rendering is not among the design's properties",
    ),
    (
        "painting/image-rendering",
        "image-rendering is not among the design's properties",
    ),
    (
        "structure/style/",
        "style sheets and selectors are ignored (design.md, SVG)",
    ),
    (
        "structure/systemLanguage",
        "conditional processing beyond switch's rule",
    ),
    (
        "structure/transform-origin",
        "transform-origin is not among the design's properties",
    ),
    (
        "masking/clip/",
        "the deprecated clip property is not among the design's properties",
    ),
    (
        "filters/enable-background",
        "BackgroundImage, from the deprecated enable-background",
    ),
    (
        "filters/filter-functions",
        "CSS filter functions are not in the design's filter list",
    ),
    (
        "filters/feComponentTransfer",
        "a primitive outside the design's list",
    ),
    (
        "filters/feConvolveMatrix",
        "a primitive outside the design's list",
    ),
    (
        "filters/feDiffuseLighting",
        "a primitive outside the design's list",
    ),
    (
        "filters/feDisplacementMap",
        "a primitive outside the design's list",
    ),
    (
        "filters/feDistantLight",
        "a primitive outside the design's list",
    ),
    ("filters/feImage", "a primitive outside the design's list"),
    (
        "filters/feMorphology",
        "a primitive outside the design's list",
    ),
    (
        "filters/fePointLight",
        "a primitive outside the design's list",
    ),
    (
        "filters/feSpecularLighting",
        "a primitive outside the design's list",
    ),
    (
        "filters/feSpotLight",
        "a primitive outside the design's list",
    ),
    ("filters/feTile", "a primitive outside the design's list"),
    (
        "filters/feTurbulence",
        "a primitive outside the design's list",
    ),
];

/// Features that leave a document out of other categories: a substring
/// of its text and the reason.
const FEATURES: &[(&str, &str)] = &[
    ("<text", "text elements are not drawn"),
    ("<marker", "markers are not drawn"),
    ("marker-", "markers are not drawn"),
    ("<style", "style sheets are ignored"),
    ("xml-stylesheet", "style sheets are ignored"),
    ("context-fill", "context paints are not drawn"),
    ("context-stroke", "context paints are not drawn"),
    (
        "paint-order",
        "paint-order is not among the design's properties",
    ),
    (
        "shape-rendering",
        "shape-rendering is not among the design's properties",
    ),
    (
        "image-rendering",
        "image-rendering is not among the design's properties",
    ),
    (
        "transform-origin",
        "transform-origin is not among the design's properties",
    ),
    (
        "systemLanguage",
        "conditional processing beyond switch's rule",
    ),
    (
        "requiredFeatures",
        "conditional processing beyond switch's rule",
    ),
    (
        "requiredExtensions",
        "conditional processing beyond switch's rule",
    ),
    (
        "font-size",
        "font sizes, which em and ex units would follow",
    ),
    ("BackgroundImage", "BackgroundImage is not read"),
    ("BackgroundAlpha", "BackgroundAlpha is not read"),
    ("FillPaint", "FillPaint is not read"),
    ("StrokePaint", "StrokePaint is not read"),
    (
        "enable-background",
        "BackgroundImage, from the deprecated enable-background",
    ),
    ("feTurbulence", "a primitive outside the design's list"),
    ("feImage", "a primitive outside the design's list"),
    (
        "feComponentTransfer",
        "a primitive outside the design's list",
    ),
    ("feConvolveMatrix", "a primitive outside the design's list"),
    ("feMorphology", "a primitive outside the design's list"),
    ("feTile", "a primitive outside the design's list"),
    ("feDisplacementMap", "a primitive outside the design's list"),
    ("Lighting", "a primitive outside the design's list"),
    (
        "color-interpolation=\"linearRGB\"",
        "color-interpolation outside filters",
    ),
    (
        "color-interpolation:linearRGB",
        "color-interpolation outside filters",
    ),
    ("var(", "CSS custom properties outside SVG-in-OpenType"),
    (
        "plus-lighter",
        "plus-lighter, a blend mode of Compositing Level 2",
    ),
];

/// Units outside the design's list, which the documents named
/// `<unit>-values` test.
const UNITS: &[&str] = &[
    "cap", "ch", "ic", "lh", "rlh", "rem", "vw", "vh", "vi", "vb", "vmin", "vmax", "Q",
];

/// Documents resvg 0.50's own harness does not run, whose reference
/// images are left over from earlier versions.
const UNLISTED: &[&str] = &[
    "filters/feMorphology/huge-radius",
    "paint-servers/radialGradient/focal-point-correction",
    "structure/svg/negative-size",
    "structure/svg/no-size",
    "structure/svg/not-UTF-8-encoding",
    "structure/svg/zero-size",
];

/// Documents that fail for an understood reason, by reason; each reason
/// was checked on the documents it names, as stated. Each holds the
/// largest difference measured on its documents, which a known failure
/// may not pass, or `None` for documents that are rejected or abandoned.
const KNOWN: &[(&str, Option<u8>, &[&str])] = &[
    (
        "linearRGB filters: resvg keeps linear light in 8 bits through its sRGB tables and \
         rounds after each box pass, so its colours drift up to 13 steps in dark tones \
         (seagreen's blue 87 reads back 86 unblurred; feBlend's red is 31 exactly, 28 in resvg)",
        Some(13),
        &[
            "filters/feBlend/with-subregion-on-input-1",
            "filters/feBlend/with-subregion-on-input-2",
            "filters/feColorMatrix/type=hueRotate-without-an-angle",
            "filters/feColorMatrix/type=hueRotate",
            "filters/feColorMatrix/type=matrix-with-empty-values",
            "filters/feColorMatrix/type=matrix-with-non-normalized-values",
            "filters/feColorMatrix/type=matrix-with-not-enough-values",
            "filters/feColorMatrix/type=matrix-with-too-many-values",
            "filters/feColorMatrix/type=matrix-without-values",
            "filters/feColorMatrix/type=matrix",
            "filters/feColorMatrix/type=saturate-without-a-coefficient",
            "filters/feColorMatrix/type=saturate",
            "filters/feColorMatrix/without-attributes",
            "filters/feComposite/with-subregion-on-input-1",
            "filters/feGaussianBlur/simple-case",
            "filters/feGaussianBlur/small-stdDeviation",
            "filters/feGaussianBlur/stdDeviation-with-two-values",
            "filters/feGaussianBlur/stdDeviation=0-5",
            "filters/feGaussianBlur/stdDeviation=5-0",
            "filters/feMerge/color-interpolation-filters=linearRGB",
            "filters/feMerge/complex-transform",
            "filters/filter/default-color-interpolation-filters",
            "filters/filter/in-to-invalid-1",
            "filters/filter/initial-transform",
            "filters/filter/invalid-filterUnits",
            "filters/filter/invalid-primitive-1",
            "filters/filter/invalid-xlink-href",
            "filters/filter/multiple-primitives-4",
            "filters/filter/negative-subregion",
            "filters/filter/on-the-root-svg",
            "filters/filter/recursive-xlink-href",
            "filters/filter/self-recursive-xlink-href",
            "filters/filter/simple-case",
            "filters/filter/transform-on-filter",
            "filters/filter/transform-on-shape",
            "filters/filter/unresolved-xlink-href",
            "filters/filter/with-clip-path",
            "filters/filter/with-mask",
            "filters/filter/with-multiple-transforms-1",
            "filters/filter/with-region-and-filterUnits=userSpaceOnUse",
            "filters/filter/with-region-and-subregion",
            "filters/filter/with-region-outside-the-canvas",
            "filters/filter/with-subregion-2",
            "filters/filter/with-subregion-3",
            "filters/filter/without-region-and-filterUnits=userSpaceOnUse",
        ],
    ),
    (
        "resvg resamples raster images bicubically, the paint pipeline bilinearly: the \
         images' inner edges differ by up to 15 steps",
        Some(15),
        &[
            "structure/image/embedded-jpeg-as-image-jpeg",
            "structure/image/embedded-png",
            "structure/image/no-height-non-square",
            "structure/image/preserveAspectRatio=none",
            "structure/image/preserveAspectRatio=xMaxYMax-meet",
            "structure/image/preserveAspectRatio=xMaxYMax-slice",
            "structure/image/preserveAspectRatio=xMidYMid-meet",
            "structure/image/preserveAspectRatio=xMidYMid-slice",
            "structure/image/preserveAspectRatio=xMinYMin-meet",
            "structure/image/preserveAspectRatio=xMinYMin-slice",
            "structure/image/with-transform",
        ],
    ),
    (
        "resvg samples pattern tiles at the nearest texel, moving their content up to half a \
         pixel; the renderer interpolates between texels, which keeps it in place",
        Some(128),
        &[
            "paint-servers/pattern/fractional-tile-size",
            "paint-servers/pattern/out-of-order-referencing",
            "paint-servers/pattern/patternContentUnits-with-viewBox",
            "paint-servers/pattern/patternContentUnits=objectBoundingBox",
            "paint-servers/pattern/patternUnits=objectBoundingBox-with-percent",
            "paint-servers/pattern/patternUnits=objectBoundingBox",
            "paint-servers/pattern/patternUnits=userSpaceOnUse-with-percent",
            "paint-servers/pattern/with-x-and-y",
        ],
    ),
    (
        "resvg measures dashes along curves flattened to half a pixel: its dash ends drift \
         up to 0,27 user units around a circle (even-count's ends located on both pictures); \
         the stroker's lie at the length of the 8 cubics that draw the circle, which run \
         1,4 × 10⁻⁵ of its radius longer than it, within 10⁻³ of the circle's own",
        Some(145),
        &[
            "painting/stroke-dasharray/comma-ws-separator",
            "painting/stroke-dasharray/even-count",
            "painting/stroke-dasharray/mm-units",
            "painting/stroke-dasharray/odd-count",
            "painting/stroke-dasharray/on-a-circle",
            "painting/stroke-dasharray/percent-units",
            "painting/stroke-dasharray/ws-separator",
            "painting/stroke-dashoffset/default",
            "painting/stroke-dashoffset/mm-units",
            "painting/stroke-dashoffset/negative-value",
            "painting/stroke-dashoffset/percent-units",
            "painting/stroke-dashoffset/px-units",
        ],
    ),
    (
        "resvg's strokes of curves stray up to 0,45 of a pixel's coverage from the exact \
         stroke, the stroker's up to 0,07 (coverage error against an exact supersampled \
         stroke, summed over the ten worst pixels: M-A 2,73 in resvg, 0,37 here; M-C 4,18 in \
         resvg, 0,25 here; M-Q 2,46 in resvg, 0,37 here; M-T-T-rel 2,38 in resvg, 0,23 here)",
        Some(158),
        &[
            "painting/stroke-linejoin/arcs",
            "painting/stroke-linejoin/bevel",
            "painting/stroke-linejoin/miter",
            "painting/stroke-linejoin/round",
            "shapes/path/M-A-s",
            "shapes/path/M-A-t",
            "shapes/path/M-A-trimmed",
            "shapes/path/M-A",
            "shapes/path/M-C",
            "shapes/path/M-Q",
            "shapes/path/M-S-S",
            "shapes/path/M-T-Q",
            "shapes/path/M-T-S-rel",
            "shapes/path/M-T-T-rel",
            "shapes/path/invalid-transform",
        ],
    ),
    (
        "a curve with a control point 0,0001 from its end: the stroker takes its exact \
         tangent and sweeps the turn, as SVG 2's stroke shape does; resvg treats the points \
         as coinciding",
        Some(255),
        &[
            "painting/stroke/control-points-clamping-1",
            "painting/stroke/line-as-curve-1",
            "painting/stroke/line-as-curve-2",
        ],
    ),
    (
        "non-separable blend modes over a translucent source: resvg departs from W3C \
         Compositing's formulas (saturation of a half-transparent yellow over green keeps the \
         green, as computed by hand)",
        Some(31),
        &[
            "painting/mix-blend-mode/color",
            "painting/mix-blend-mode/hue",
            "painting/mix-blend-mode/saturation",
        ],
    ),
    (
        "undefined behaviour, as the document's title says, resolved otherwise by resvg",
        Some(255),
        &[
            "filters/feColorMatrix/type=saturate-with-a-large-coefficient",
            "filters/feColorMatrix/type=saturate-with-negative-coefficient",
            "paint-servers/linearGradient/invalid-gradientTransform",
            "paint-servers/pattern/invalid-patternTransform",
            "paint-servers/radialGradient/fr=-1",
            "paint-servers/radialGradient/fr=0.5",
            "paint-servers/radialGradient/invalid-gradientTransform",
            "paint-servers/radialGradient/negative-r",
            "painting/stroke-width/negative",
        ],
    ),
    (
        "a gradient without stops is a valid paint server that paints nothing (SVG 2, \
         gradient stops), so the paint's fallback does not apply; resvg applies it",
        Some(255),
        &[
            "painting/fill/invalid-FuncIRI-with-a-currentColor-fallback",
            "painting/fill/invalid-FuncIRI-with-a-fallback-color",
        ],
    ),
    (
        "rgba() with a percentage alpha, CSS Color 4 syntax, which resvg reads as invalid",
        Some(127),
        &["painting/fill/rgba-0-127-0-50percent"],
    ),
    (
        "a filter reference to a missing element applies no filter (Filter Effects 1, the \
         filter property); resvg does not draw the element",
        Some(255),
        &["filters/filter/invalid-FuncIRI"],
    ),
    (
        "a mask reference to a missing element hides the element as a transparent mask \
         layer (CSS Masking 1, mask-image); resvg draws it unmasked",
        Some(255),
        &["masking/mask/invalid-FuncIRI"],
    ),
    (
        "masks referencing each other: the renderer drops the reference that closes the \
         cycle, resvg drops another",
        Some(65),
        &[
            "masking/mask/recursive-on-child",
            "masking/mask/recursive-on-self",
        ],
    ),
    (
        "resvg's blurs stray from the Gaussian: they lose colour along every side of a filter's \
         region that cuts what they blur, as if each pass of a box blur were cut to it, up to \
         57 steps of alpha, or 94 under a skew, and are up to 25 off elsewhere, the most at \
         shapes' edges. The renderer's are within 1 of the convolution summed directly in \
         f64, but for up to 15 at shapes' edges, which differ before the blur",
        Some(94),
        &[
            "filters/feDropShadow/hsla-color",
            "filters/feGaussianBlur/complex-transform",
            "filters/feGaussianBlur/stdDeviation-with-two-different-values",
            "filters/feMerge/color-interpolation-filters=sRGB",
            "filters/filter/in-to-invalid-2",
            "filters/filter/on-a-thin-rect",
            "filters/filter/region-with-stroke",
            "filters/filter/transform-on-shape-with-filter-region",
            "filters/filter/with-region",
        ],
    ),
    (
        "resvg does not clip feOffset's result to its subregion, which Filter Effects 1 \
         requires and the renderer does",
        Some(255),
        &["filters/feFlood/partial-subregion"],
    ),
    (
        "href on filter elements, which Filter Effects 1 does not define",
        Some(255),
        &[
            "filters/filter/complex-order-and-xlink-href",
            "filters/filter/everything-via-xlink-href",
            "filters/filter/some-attributes-via-xlink-href",
        ],
    ),
    (
        "a filter region or primitive subregion holds every pixel it covers in part (Filter \
         Effects 1, section 9.4); resvg leaves out the last row or column of these, of which \
         they cover 0,15 to 0,5 (feFlood's, drawn under a rotation, also differs by up to 133 \
         steps along its edges)",
        Some(255),
        &[
            "filters/feFlood/complex-transform",
            "filters/feOffset/complex-transform",
            "filters/filter/path-bbox",
            "filters/filter/subregion-and-primitiveUnits=objectBoundingBox-3",
            "filters/filter/with-subregion-1",
        ],
    ),
    (
        "resvg cuts an offset to whole pixels; the renderer mixes the pixels that it lies \
         between, and its pictures are byte for byte those of the rectangle drawn where the \
         offset moves it",
        Some(255),
        &[
            "filters/feOffset/fractional-offset",
            "filters/feOffset/with-primitiveUnits=objectBoundingBox",
        ],
    ),
    (
        "properties outside the design's list: transform in a style declaration, and \
         background-color",
        Some(255),
        &[
            "structure/style-attribute/transform",
            "structure/svg/background-color-with-viewbox",
            "structure/svg/background-color",
        ],
    ),
    (
        "the miter-clip join, outside the design's joins (design.md, Stroker), drawn as miter",
        Some(255),
        &["painting/stroke-linejoin/miter-clip"],
    ),
    (
        "entities whose replacement text holds markup, which the XML reader rejects",
        None,
        &[
            "structure/svg/elements-via-ENTITY-reference-1",
            "structure/svg/elements-via-ENTITY-reference-2",
            "structure/svg/elements-via-ENTITY-reference-3",
        ],
    ),
    (
        "an element inside an unknown element, skipped with its subtree (design.md, SVG)",
        Some(255),
        &["structure/use/xlink-to-a-child-of-a-non-SVG-element"],
    ),
];

/// Whether an `href` of `text` points outside the document or at an image
/// format the design does not draw. O(n).
fn external(text: &str) -> bool {
    let mut rest = text;
    while let Some(at) = rest.find("href=") {
        rest = &rest[at + 5..];
        let quote = rest.chars().next();
        let value = match quote {
            Some(q @ ('"' | '\'')) => rest[1..].split(q).next().unwrap_or(""),
            _ => "",
        };
        let value = value.trim();
        let allowed = value.starts_with('#')
            || value.starts_with("data:image/png;base64,")
            || value.starts_with("data:image/jpeg;base64,");
        if !allowed {
            return true;
        }
    }
    false
}

/// Whether a filter value of `text` holds a CSS filter function. O(n).
fn filter_function(text: &str) -> bool {
    [
        "blur(",
        "drop-shadow(",
        "grayscale(",
        "sepia(",
        "saturate(",
        "hue-rotate(",
        "invert(",
        "brightness(",
        "contrast(",
    ]
    .iter()
    .any(|f| text.contains(f))
        || text.contains("opacity(")
}

/// The last component of a document's name.
fn parts_stem(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

/// Every `.svg` file below `dir`, sorted. O(files).
fn documents(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            documents(&path, out);
        } else if path.extension().is_some_and(|e| e == "svg") {
            out.push(path);
        }
    }
}

/// A reference PNG as straight RGBA8, with its size. O(p).
fn reference(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    let data = fs::read(path).ok()?;
    let size = png::size(&data).ok()?;
    let mut pixels = vec![0; size.bytes()];
    let (part, mut work) = (Part::whole(size), Work::new(MAX_WORK));
    png::decode(&data, &part, Form::Straight, &mut work, &mut pixels).ok()?;
    Some((size.width, size.height, pixels))
}

/// Straight RGBA8 premultiplied in sRGB-encoded values, rounded. O(p).
fn premultiply(pixels: &[u8]) -> Vec<u8> {
    let mut out = pixels.to_vec();
    for p in out.chunks_exact_mut(4) {
        let a = u32::from(p[3]);
        for c in &mut p[..3] {
            *c = ((u32::from(*c) * a + 127) / 255) as u8;
        }
    }
    out
}

/// A picture in the atlas encoding as colour premultiplied in
/// sRGB-encoded values, on 0 to 255, unrounded. O(p).
fn premultiplied_srgb(pixels: &[u8]) -> Vec<[f64; 4]> {
    pixels
        .chunks_exact(4)
        .map(|p| {
            let a = f64::from(p[3]) / 255.0;
            let c = |v: u8| {
                let linear = color::srgb_decode(f64::from(v) / 255.0);
                let straight = if a > 0.0 { (linear / a).min(1.0) } else { 0.0 };
                color::srgb_encode(straight) * a * 255.0
            };
            [c(p[0]), c(p[1]), c(p[2]), f64::from(p[3])]
        })
        .collect()
}

/// How far `ours` lies from the colours the straight reference pixel
/// `reference` may stand for. resvg stores premultiplied 8-bit colour P,
/// rounded from its value, and writes the straight byte C = round(P ×
/// 255 / A): P is any whole number C stands for, and the value P ± 0,5;
/// the alpha is its byte ± 0,5. O(1).
fn distance(ours: [f64; 4], reference: &[u8]) -> f64 {
    let a = f64::from(reference[3]);
    let mut d = ((ours[3] - a).abs() - 0.5).max(0.0);
    for k in 0..3 {
        let c = f64::from(reference[k]);
        let least = ((c - 0.5).max(0.0) * a / 255.0).ceil();
        let most = ((c + 0.5).min(255.0) * a / 255.0).floor().max(least);
        d = d.max(least - 0.5 - ours[k]).max(ours[k] - most - 0.5);
    }
    d
}

/// How a document fared.
enum Outcome {
    /// Every pixel within one step.
    Exact,
    /// Every pixel within one step but on antialiased edges, which are
    /// within [`EDGE`].
    Edges,
    /// As [`Outcome::Edges`], but some pixels off the edges two steps
    /// away, where resvg chains operations on 8-bit values.
    Near,
    /// The pixels past the tolerance and the largest difference.
    Failed(usize, u8),
    Error(String),
}

/// The largest difference on an antialiased edge: a quarter of a pixel's
/// coverage, twice the half-sample error of resvg's 4 × 4 supersampled
/// coverage (tiny-skia's `scan/path_aa.rs`) against the path renderer's
/// exact area.
const EDGE: u8 = 64;

/// The difference over which neighbouring reference pixels make an edge.
const STEP: u8 = 8;

/// Draws `svg` and compares it with `png`. O(the rendering + p).
fn check(svg: &Path, png: &Path, diffs: Option<&Path>, name: &str) -> Outcome {
    let Some((width, height, expected)) = reference(png) else {
        return Outcome::Error("no reference image".into());
    };
    let bytes = fs::read(svg).unwrap_or_default();
    let document = match SvgDocument::parse(&bytes, &Limits::DEFAULT) {
        Ok(document) => document,
        // A rejected document draws nothing, which its reference must show.
        Err(error) => {
            let blank = vec![[0.0; 4]; expected.len() / 4];
            return match compare(&blank, &expected, width, height, diffs, name) {
                Outcome::Exact => Outcome::Exact,
                _ => Outcome::Error(format!("rejected: {error}")),
            };
        }
    };
    let [w, h] = document.size();
    let transform = [
        f64::from(width) / w,
        0.0,
        0.0,
        f64::from(height) / h,
        0.0,
        0.0,
    ];
    let area = Raster {
        x: 0,
        y: 0,
        width,
        height,
    };
    match document.render(&transform, area) {
        Ok(picture) => compare(
            &premultiplied_srgb(&picture.pixels),
            &expected,
            width,
            height,
            diffs,
            name,
        ),
        Err(error) => Outcome::Error(format!("abandoned: {error}")),
    }
}

/// The sizes, in pixels on a document's longer side, its strokes and
/// pictures are measured at: the margin table's (`docs/design.md`,
/// Rasterisation).
const MARGIN_SIZES: [f32; 7] = [8.0, 16.0, 32.0, 64.0, 256.0, 1024.0, 4096.0];

/// The margin every stroke's fill work keeps under its limit, the least
/// measured, rounded down: at 4.096 px.
const STROKE_MARGIN: u64 = 93;

/// The margin every picture keeps under [`paint::max_work`] of its size
/// up to 1.024 px, the least measured, rounded down.
const PICTURE_MARGIN: u64 = 13;

/// The greatest share of its limit a stroke or a picture takes at each of
/// [`MARGIN_SIZES`], in 2⁻²⁰, and where.
type Heaviest = [(u64, String); MARGIN_SIZES.len()];

/// What the stroke or picture check found: the checks passed, the strokes
/// or pictures over their margin and the documents abandoned at a limit
/// they are charged against, the documents abandoned at another limit,
/// which leaves them unmeasured, and the heaviest at each size.
#[derive(Default)]
struct Margins {
    passed: usize,
    failed: Vec<String>,
    unmeasured: Vec<String>,
    heaviest: Heaviest,
}

/// The transform and device area that draw a document of `[w, h]` user
/// units with its longer side at `size` pixels. O(1).
fn fitted([w, h]: [f64; 2], size: f32) -> ([f64; 6], Raster) {
    let scale = f64::from(size) / w.max(h);
    let side = |v: f64| ((v * scale).round() as u32).max(1);
    let (width, height) = (side(w), side(h));
    let transform = [
        f64::from(width) / w,
        0.0,
        0.0,
        f64::from(height) / h,
        0.0,
        0.0,
    ];
    let area = Raster {
        x: 0,
        y: 0,
        width,
        height,
    };
    (transform, area)
}

/// The strokes of each of `documents`, named, drawn with their longer
/// side at each of [`MARGIN_SIZES`] pixels, within
/// [`paint::max_fill_work`] of the size / [`STROKE_MARGIN`], the documents
/// shared among the CPUs. O(d × z × c) for d documents, z sizes, and c, a
/// compilation's and its strokes' count's cost.
fn strokes(documents: &[(String, PathBuf)]) -> Margins {
    let next = AtomicUsize::new(0);
    let merged = Mutex::new(Margins::default());
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut own = Margins::default();
                while let Some((name, path)) = documents.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let bytes = fs::read(path).unwrap_or_default();
                    let Ok(document) = SvgDocument::parse(&bytes, &Limits::DEFAULT) else {
                        continue;
                    };
                    for (k, &size) in MARGIN_SIZES.iter().enumerate() {
                        let (transform, area) = fitted(document.size(), size);
                        let at = || format!("{name} at {} px", number(size));
                        let work = match document.stroke_work(&transform, area) {
                            Ok(work) => work,
                            Err(error @ Error::Paint(paint::Error::Fill | paint::Error::Work)) => {
                                own.failed.push(format!("{}: {error}", at()));
                                continue;
                            }
                            Err(error) => {
                                own.unmeasured.push(format!("{}: {error}", at()));
                                continue;
                            }
                        };
                        let limit = paint::max_fill_work(size);
                        let share = ((u128::from(work) << 20) / u128::from(limit)) as u64;
                        let candidate = (
                            share,
                            format!("{}: {} of {}", at(), number(work), number(limit)),
                        );
                        if candidate > own.heaviest[k] {
                            own.heaviest[k] = candidate;
                        }
                        if work <= limit / STROKE_MARGIN {
                            own.passed += 1;
                        } else {
                            own.failed.push(format!(
                                "{}: a stroke of {}, against {}",
                                at(),
                                number(work),
                                number(limit)
                            ));
                        }
                    }
                }
                let mut merged = merged.lock().unwrap();
                merged.passed += own.passed;
                merged.failed.extend(own.failed);
                merged.unmeasured.extend(own.unmeasured);
                for (all, one) in merged.heaviest.iter_mut().zip(own.heaviest) {
                    if one > *all {
                        *all = one;
                    }
                }
            });
        }
    });
    let mut found = merged.into_inner().unwrap();
    found.failed.sort();
    found.unmeasured.sort();
    found
}

/// Each of `documents`, named, drawn with its longer side at each of
/// [`MARGIN_SIZES`] pixels, within [`paint::max_work`] of the size /
/// [`PICTURE_MARGIN`] up to 1.024 px, counted without drawing, the
/// documents shared among the CPUs: the checks passed, the documents over
/// their margin or past the limit up to 1.024 px, those abandoned at
/// another limit, and the heaviest at each size, a document past the
/// limit at 4.096 px as the greatest share. O(d × z × c) for d documents,
/// z sizes, and c, a compilation's and its count's cost.
fn pictures(documents: &[(String, PathBuf)]) -> Margins {
    let next = AtomicUsize::new(0);
    let merged = Mutex::new(Margins::default());
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut own = Margins::default();
                while let Some((name, path)) = documents.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let bytes = fs::read(path).unwrap_or_default();
                    let Ok(document) = SvgDocument::parse(&bytes, &Limits::DEFAULT) else {
                        continue;
                    };
                    for (k, &size) in MARGIN_SIZES.iter().enumerate() {
                        let (transform, area) = fitted(document.size(), size);
                        let at = || format!("{name} at {} px", number(size));
                        let limit = paint::max_work(size);
                        let enforced = size <= 1024.0;
                        let work = match document.picture_work(&transform, area) {
                            Ok(work) => work,
                            Err(Error::Paint(paint::Error::Work)) if !enforced => {
                                let candidate =
                                    (u64::MAX, format!("{}: over {}", at(), number(limit)));
                                if candidate > own.heaviest[k] {
                                    own.heaviest[k] = candidate;
                                }
                                continue;
                            }
                            Err(error @ Error::Paint(paint::Error::Work)) => {
                                own.failed.push(format!("{}: {error}", at()));
                                continue;
                            }
                            Err(error) => {
                                own.unmeasured.push(format!("{}: {error}", at()));
                                continue;
                            }
                        };
                        let share = ((u128::from(work) << 20) / u128::from(limit)) as u64;
                        let candidate = (
                            share,
                            format!("{}: {} of {}", at(), number(work), number(limit)),
                        );
                        if candidate > own.heaviest[k] {
                            own.heaviest[k] = candidate;
                        }
                        if !enforced {
                            continue;
                        }
                        if work <= limit / PICTURE_MARGIN {
                            own.passed += 1;
                        } else {
                            own.failed.push(format!(
                                "{}: a picture of {}, against {}",
                                at(),
                                number(work),
                                number(limit)
                            ));
                        }
                    }
                }
                let mut merged = merged.lock().unwrap();
                merged.passed += own.passed;
                merged.failed.extend(own.failed);
                merged.unmeasured.extend(own.unmeasured);
                for (all, one) in merged.heaviest.iter_mut().zip(own.heaviest) {
                    if one > *all {
                        *all = one;
                    }
                }
            });
        }
    });
    let mut found = merged.into_inner().unwrap();
    found.failed.sort();
    found.unmeasured.sort();
    found
}

/// The sizes, in pixels on a document's longer side, its shapes are drawn at.
const SHAPE_SIZES: [f32; 6] = [16.0, 24.0, 32.0, 48.0, 96.0, 256.0];

/// The ops that draw `shape`, listed in pixels. O(as for flattening and
/// stroking it).
fn drawn(shape: &Shape) -> Vec<Op> {
    let fill = shape.fill.iter().map(|(paint, rule)| {
        let at = |p: [f32; 2]| paint::apply(&shape.transform, p.map(f64::from)).map(|v| v as f32);
        let commands = shape.path.iter().map(|command| match *command {
            Command::Move(p) => Command::Move(at(p)),
            Command::Line(p) => Command::Line(at(p)),
            Command::Quad(c, p) => Command::Quad(at(c), at(p)),
            Command::Cubic(c0, c1, p) => Command::Cubic(at(c0), at(c1), at(p)),
            Command::Close => Command::Close,
        });
        let mut polygons = Polygons::default();
        flatten(&commands.collect::<Vec<_>>(), &mut polygons);
        let crosses = Sweep::default().overlaps(&polygons, u64::MAX).0;
        (
            paint,
            polygons,
            *rule,
            *rule == FillRule::EvenOdd || crosses,
        )
    });
    let strokes = shape.stroke.iter().map(|(paint, style)| {
        let transform = shape.transform.map(|v| v as f32);
        let (outline, _) = stroke(&shape.path, style, &transform, TOLERANCE);
        let mut polygons = Polygons::default();
        for contour in outline.contours() {
            let lines = contour.iter().skip(1).map(|&p| Command::Line(p));
            let mut commands = vec![Command::Move(contour[0])];
            commands.extend(lines);
            flatten(&commands, &mut polygons);
        }
        (paint, polygons, FillRule::NonZero, true)
    });
    let fills = fill
        .chain(strokes)
        .map(|(paint, polygons, rule, supersample)| Op::Fill {
            shape: Some(paint::Shape {
                polygons,
                rule,
                supersample,
            }),
            paint: paint.clone(),
        });
    if shape.opacity == 1.0 {
        return fills.collect();
    }
    let group = Op::Push(Group {
        opacity: shape.opacity,
        ..Group::new(Mode::SourceOver)
    });
    [group].into_iter().chain(fills).chain([Op::Pop]).collect()
}

/// How far `picture`, `most` steps at most, lies from what
/// [`SvgDocument::image`] gives, whose coverage is drawn in its colour on
/// nothing, and whether it is coverage; `None` where their alphas or the
/// pixels of a picture in colour differ at all. O(p) for its p pixels.
fn apart(picture: &Picture, image: &Image, color: Option<paint::Color>) -> Option<(u8, bool)> {
    let Some(color) = color else {
        return (image.pixels == picture.pixels).then_some((0, false));
    };
    let drawn: Vec<[u8; 4]> = (0..=255)
        .map(|alpha| {
            let part = |v: f32| color::srgb_decode(f64::from(v)) * f64::from(alpha) / 255.0;
            let byte = |v: f32| (color::srgb_encode(part(v)) * 255.0).round() as u8;
            [byte(color[0]), byte(color[1]), byte(color[2]), alpha]
        })
        .collect();
    let mut most = 0;
    for (&alpha, pixel) in image.pixels.iter().zip(picture.pixels.chunks_exact(4)) {
        if pixel[3] != alpha {
            return None;
        }
        let bytes = drawn[usize::from(alpha)].iter().zip(pixel);
        most = bytes.map(|(a, b)| a.abs_diff(*b)).fold(most, u8::max);
    }
    Some((most, true))
}

/// What the other forms of documents' pictures gave.
#[derive(Default)]
struct Forms {
    /// The pictures drawn from a list of shapes that came out alike, and
    /// those whose list leaves something out.
    passed: usize,
    lacking: usize,
    /// The pictures that come to one colour.
    one_colour: usize,
    failed: Vec<String>,
}

impl Forms {
    /// The line the suite prints. O(1).
    fn line(&self) -> String {
        format!(
            "{} passed, {} failed, {} with something left out, {} in one colour",
            number(self.passed),
            number(self.failed.len()),
            number(self.lacking),
            number(self.one_colour)
        )
    }
}

/// Each document at `files` drawn from its list of shapes, and as an atlas
/// keeps it, at each of [`SHAPE_SIZES`] against [`SvgDocument::render`],
/// within `most` steps. A document `render` refuses is not counted. O(f)
/// drawings for f files.
fn forms(files: &[PathBuf], most: u8) -> Forms {
    let drawn_at = |size: f32| {
        let mut forms = Forms::default();
        for path in files {
            let bytes = fs::read(path).unwrap_or_default();
            let Ok(document) = SvgDocument::parse(&bytes, &Limits::DEFAULT) else {
                continue;
            };
            let (transform, area) = fitted(document.size(), size);
            let Ok(expected) = document.render(&transform, area) else {
                continue;
            };
            let mut fail = |apart: &dyn std::fmt::Debug| {
                let (path, size) = (path.display(), number(size));
                forms.failed.push(format!("{path} at {size} px: {apart:?}"));
            };
            let image = document.image(&transform, area);
            match image.map(|(image, color)| apart(&expected, &image, color)) {
                Ok(Some((apart, coverage))) if apart <= most => {
                    forms.one_colour += usize::from(coverage);
                }
                apart => fail(&apart),
            }
            let picture = match document.shapes(&transform) {
                Ok(shapes) if !shapes.left_out.is_empty() => {
                    forms.lacking += 1;
                    continue;
                }
                Ok(shapes) => {
                    let ops: Vec<Op> = shapes.list.iter().flat_map(drawn).collect();
                    paint::execute(&ops, area, Space::Srgb, size).map_err(Error::Paint)
                }
                Err(error) => Err(error),
            };
            let apart = picture.map(|picture| {
                let bytes = picture.pixels.iter().zip(&expected.pixels);
                bytes.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
            });
            match apart {
                Ok(apart) if apart <= most => forms.passed += 1,
                apart => fail(&apart),
            }
        }
        forms
    };
    std::thread::scope(|scope| {
        let sizes = SHAPE_SIZES.map(|size| scope.spawn(move || drawn_at(size)));
        let mut all = Forms::default();
        for size in sizes {
            let forms = size.join().unwrap();
            all.passed += forms.passed;
            all.lacking += forms.lacking;
            all.one_colour += forms.one_colour;
            all.failed.extend(forms.failed);
        }
        all
    })
}

/// Whether the 3 × 3 neighbourhood of pixel (`x`, `y`) of premultiplied
/// `pixels` spans more than [`STEP`] in a channel. O(1).
fn on_edge(pixels: &[u8], width: usize, height: usize, x: usize, y: usize) -> bool {
    let at = |x: usize, y: usize| &pixels[4 * (y * width + x)..4 * (y * width + x) + 4];
    let centre = at(x, y);
    for ny in y.saturating_sub(1)..(y + 2).min(height) {
        for nx in x.saturating_sub(1)..(x + 2).min(width) {
            let n = at(nx, ny);
            if (0..4).any(|i| n[i].abs_diff(centre[i]) > STEP) {
                return true;
            }
        }
    }
    false
}

/// The comparison of `actual`, premultiplied and unrounded, with the
/// straight reference `expected`. O(p).
fn compare(
    actual: &[[f64; 4]],
    expected: &[u8],
    width: u32,
    height: u32,
    diffs: Option<&Path>,
    name: &str,
) -> Outcome {
    let (w, h) = (width as usize, height as usize);
    let rounded: Vec<u8> = actual
        .iter()
        .flat_map(|p| p.map(|v| v.round().clamp(0.0, 255.0) as u8))
        .collect();
    let expected_premultiplied = premultiply(expected);
    let mut over = 0;
    let mut near = 0;
    let mut failing = 0;
    let mut largest = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let d = distance(actual[i], &expected[4 * i..4 * i + 4]);
            if d <= 1.0 {
                continue;
            }
            over += 1;
            let edge =
                on_edge(&expected_premultiplied, w, h, x, y) || on_edge(&rounded, w, h, x, y);
            if edge && d <= f64::from(EDGE) {
                continue;
            }
            if d <= 2.0 {
                near += 1;
                continue;
            }
            failing += 1;
            largest = largest.max(d);
        }
    }
    if over == 0 {
        return Outcome::Exact;
    }
    if failing == 0 {
        return if near == 0 {
            Outcome::Edges
        } else {
            Outcome::Near
        };
    }
    if let Some(dir) = diffs {
        let write = |suffix: &str, pixels: &[u8]| {
            let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
            for p in pixels.chunks_exact(4) {
                // Over mid-grey, so transparency shows.
                let a = u32::from(p[3]);
                for c in &p[..3] {
                    out.push(((u32::from(*c) * 255 + 128 * (255 - a)) / 255) as u8);
                }
            }
            let _ = fs::write(
                dir.join(format!("{}-{suffix}.ppm", name.replace('/', "_"))),
                out,
            );
        };
        write("expected", &expected_premultiplied);
        write("actual", &rounded);
    }
    Outcome::Failed(failing, largest.ceil() as u8)
}

/// The colour glyph of `glyph` of the font at `path`, at `size` pixels
/// per em, as a picture and its corner. O(the rendering).
fn opentype_glyph(
    path: &Path,
    glyph: u16,
    size: f32,
) -> Result<(Vec<u8>, i32, i32, u32, u32), String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    let face = Face::parse(Cow::Owned(data), 0).map_err(|e| e.to_string())?;
    let instance = FaceInstance::new(Arc::new(face), &[]);
    let style = Style {
        size,
        phase: [0.0, 0.0],
        palette: 0,
        foreground: [0.0, 0.0, 0.0, 1.0],
    };
    match render(&instance, glyph, &style, &mut Scratch::default()) {
        Ok(Rendered::Picture(p)) => Ok((
            p.picture.pixels,
            p.x,
            p.y,
            p.picture.width,
            p.picture.height,
        )),
        other => Err(format!("glyph {glyph}: {other:?}")),
    }
}

/// SVG-in-OpenType glyphs of HarfBuzz's test fonts: a plain document, a
/// gzip-compressed one, and two documents shared by glyph ranges. Prints
/// the count and returns the failures. O(the renderings).
fn opentype() -> Vec<String> {
    let fonts = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/harfbuzz/test");
    let mut failures = Vec::new();
    if !fonts.is_dir() {
        println!("svg: SVG-in-OpenType: not run: target/data/harfbuzz is absent");
        return failures;
    }
    let mut passed = 0;
    let mut check = |name: &str, result: Result<(), String>| match result {
        Ok(()) => passed += 1,
        Err(reason) => failures.push(format!("{name}: {reason}")),
    };
    // chromacheck-svg: the root, id glyph1, is a square of #320000 filling
    // the em above the baseline; 16 px per em at upem 1.024.
    let path = fonts.join("api/fonts/chromacheck-svg.ttf");
    check(
        "chromacheck-svg glyph 1",
        opentype_glyph(&path, 1, 16.0).and_then(|(pixels, x, y, w, h)| {
            if (x, y, w, h) != (0, -16, 16, 16) {
                return Err(format!("placed at {x}, {y}, {} × {}", number(w), number(h)));
            }
            match pixels.chunks_exact(4).find(|p| *p != [0x32, 0, 0, 255]) {
                Some(p) => Err(format!("a pixel {p:?}")),
                None => Ok(()),
            }
        }),
    );
    // TestSVGgzip: glyph 3, gzip-compressed, a face whose forehead pads the
    // gradient's first stop, #FEE133; viewBox 0 128 128 128 at upem 2.048,
    // so 128 px per em is one pixel per viewBox unit.
    let path = fonts.join("shape/data/text-rendering-tests/fonts/TestSVGgzip.otf");
    check(
        "TestSVGgzip glyph 3",
        opentype_glyph(&path, 3, 128.0).and_then(|(pixels, x, y, w, _)| {
            let (px, py) = (64 - x, 30 - 128 - y);
            let at = 4 * (py as usize * w as usize + px as usize);
            match &pixels[at..at + 4] {
                [0xfe, 0xe1, 0x33, 255] => Ok(()),
                other => Err(format!("the forehead is {other:?}")),
            }
        }),
    );
    // TestSVGmultiGlyphs: glyphs 3 to 7 share one document and 8 to 13
    // another; each draws.
    let path = fonts.join("shape/data/text-rendering-tests/fonts/TestSVGmultiGlyphs.otf");
    for glyph in 3..=13 {
        check(
            &format!("TestSVGmultiGlyphs glyph {glyph}"),
            opentype_glyph(&path, glyph, 64.0).and_then(|(pixels, ..)| {
                if pixels.chunks_exact(4).any(|p| p[3] != 0) {
                    Ok(())
                } else {
                    Err("nothing drawn".into())
                }
            }),
        );
    }
    println!(
        "svg: SVG-in-OpenType: {} passed, {} failed",
        number(passed),
        number(failures.len())
    );
    failures
}

fn main() -> ExitCode {
    let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let root = target.join("resvg/crates/resvg/tests/tests");
    if !root.is_dir() {
        println!("svg: not run: target/data/resvg is absent (tools/fetch-data.sh resvg)");
        return ExitCode::SUCCESS;
    }
    let diffs = std::env::var_os("SVG_DIFFS").map(PathBuf::from);
    if let Some(dir) = &diffs {
        let _ = fs::create_dir_all(dir);
    }
    let mut files = Vec::new();
    documents(&root, &mut files);
    // Category: exact, within the edge tolerance, within two steps,
    // failed, known, not run.
    let mut categories: BTreeMap<String, [usize; 6]> = BTreeMap::new();
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut known_passing = Vec::new();
    let mut known_reasons: BTreeMap<&str, usize> = BTreeMap::new();
    let jobs: Vec<(String, String, PathBuf)> = files
        .iter()
        .map(|path| {
            let relative = path.strip_prefix(&root).unwrap().with_extension("");
            let name = relative.to_string_lossy().into_owned();
            let parts: Vec<&str> = name.split('/').collect();
            let category = parts[..parts.len().saturating_sub(1)].join("/");
            (name, category, path.clone())
        })
        .collect();
    let mut runnable = Vec::new();
    let mut stroking = Vec::new();
    for (name, category, path) in &jobs {
        let entry = categories.entry(category.clone()).or_default();
        let prefixed = format!("{name}/");
        if let Some((_, reason)) = EXCLUDED
            .iter()
            .find(|(prefix, _)| prefixed.starts_with(prefix))
        {
            entry[5] += 1;
            *reasons.entry(reason).or_default() += 1;
            continue;
        }
        if UNLISTED.contains(&name.as_str()) {
            entry[5] += 1;
            *reasons
                .entry("not in resvg's own test list, its reference left over")
                .or_default() += 1;
            continue;
        }
        let text = fs::read_to_string(path).unwrap_or_default();
        let stem = parts_stem(name);
        let unit = UNITS.iter().any(|u| stem == format!("{u}-values"));
        let feature = unit
            .then_some("units outside the design's list")
            .or_else(|| {
                FEATURES
                    .iter()
                    .find(|(needle, _)| text.contains(needle))
                    .map(|(_, reason)| *reason)
            })
            .or_else(|| {
                external(&text).then_some("references outside the document or other image formats")
            })
            .or_else(|| filter_function(&text).then_some("CSS filter functions"));
        if let Some(reason) = feature {
            entry[5] += 1;
            *reasons.entry(reason).or_default() += 1;
            continue;
        }
        if text.contains("stroke") {
            stroking.push((name.clone(), path.clone()));
        }
        runnable.push((name.clone(), category.clone(), path.clone()));
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let chunk = runnable.len().div_ceil(threads.max(1)).max(1);
    let outcomes: Vec<(String, String, Outcome)> = std::thread::scope(|scope| {
        let handles: Vec<_> = runnable
            .chunks(chunk)
            .map(|jobs| {
                let diffs = diffs.clone();
                scope.spawn(move || {
                    jobs.iter()
                        .map(|(name, category, path)| {
                            let outcome =
                                check(path, &path.with_extension("png"), diffs.as_deref(), name);
                            (name.clone(), category.clone(), outcome)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    for (name, category, outcome) in outcomes {
        let entry = categories.entry(category).or_default();
        let known = KNOWN
            .iter()
            .find(|(_, _, names)| names.contains(&name.as_str()))
            .filter(|(_, bound, _)| match (&outcome, bound) {
                (Outcome::Failed(_, largest), Some(bound)) => largest <= bound,
                (Outcome::Error(_), None) => true,
                (Outcome::Exact | Outcome::Edges | Outcome::Near, _) => true,
                _ => false,
            })
            .map(|(reason, _, _)| *reason);
        match (outcome, known) {
            (Outcome::Exact, None) => entry[0] += 1,
            (Outcome::Edges, None) => entry[1] += 1,
            (Outcome::Near, None) => entry[2] += 1,
            (Outcome::Exact | Outcome::Edges | Outcome::Near, Some(_)) => {
                entry[2] += 1;
                known_passing.push(name);
            }
            (_, Some(reason)) => {
                entry[4] += 1;
                *known_reasons.entry(reason).or_default() += 1;
            }
            (Outcome::Failed(count, largest), None) => {
                entry[3] += 1;
                failures.push(format!(
                    "{name}: {} pixels past the tolerance, at most {}",
                    number(count),
                    number(largest)
                ));
            }
            (Outcome::Error(reason), None) => {
                entry[3] += 1;
                failures.push(format!("{name}: {reason}"));
            }
        }
    }
    let mut totals = [0; 6];
    for (category, counts) in &categories {
        println!(
            "svg: {category}: {} exact, {} within the edge tolerance, {} within two steps, \
             {} failed, {} known, {} not run",
            number(counts[0]),
            number(counts[1]),
            number(counts[2]),
            number(counts[3]),
            number(counts[4]),
            number(counts[5])
        );
        for i in 0..6 {
            totals[i] += counts[i];
        }
    }
    for (reason, count) in &reasons {
        println!("svg: not run: {} × {reason}", number(count));
    }
    for (reason, count) in &known_reasons {
        println!("svg: known: {} × {reason}", number(count));
    }
    for name in &known_passing {
        println!("svg: listed as known but passes: {name}");
    }
    for failure in &failures {
        println!("svg: failed: {failure}");
    }
    println!(
        "svg: {} exact, {} within the edge tolerance, {} within two steps, {} failed, \
         {} known, {} not run",
        number(totals[0]),
        number(totals[1]),
        number(totals[2]),
        number(totals[3]),
        number(totals[4]),
        number(totals[5])
    );
    let strokes = strokes(&stroking);
    println!(
        "svg: strokes: {} passed, {} failed, {} unmeasured",
        number(strokes.passed),
        number(strokes.failed.len()),
        number(strokes.unmeasured.len())
    );
    for (share, what) in &strokes.heaviest {
        let margin = f64::from(1 << 20) / (*share).max(1) as f64;
        println!(
            "svg: strokes: the heaviest stroke keeps a margin of {} ({what})",
            number(format_args!("{margin:.1}"))
        );
    }
    for document in &strokes.unmeasured {
        println!("svg: strokes: unmeasured: {document}");
    }
    for failure in &strokes.failed {
        println!("svg: strokes: failed: {failure}");
    }
    let documents: Vec<(String, PathBuf)> = runnable
        .iter()
        .map(|(name, _, path)| (name.clone(), path.clone()))
        .collect();
    let pictures = pictures(&documents);
    println!(
        "svg: pictures: {} passed, {} failed, {} unmeasured",
        number(pictures.passed),
        number(pictures.failed.len()),
        number(pictures.unmeasured.len())
    );
    for (share, what) in &pictures.heaviest {
        if *share == u64::MAX {
            println!("svg: pictures: the heaviest picture passes its limit ({what})");
            continue;
        }
        let margin = f64::from(1 << 20) / (*share).max(1) as f64;
        println!(
            "svg: pictures: the heaviest picture keeps a margin of {} ({what})",
            number(format_args!("{margin:.1}"))
        );
    }
    for document in &pictures.unmeasured {
        println!("svg: pictures: unmeasured: {document}");
    }
    for failure in &pictures.failed {
        println!("svg: pictures: failed: {failure}");
    }
    let files: Vec<PathBuf> = documents.into_iter().map(|(_, path)| path).collect();
    let found = forms(&files, 3);
    println!("svg: shapes: {}", found.line());
    let mut unlike = found.failed;
    let icons = target.join("lucide/icons");
    if icons.is_dir() {
        let mut files = Vec::new();
        self::documents(&icons, &mut files);
        let found = forms(&files, 1);
        println!("svg: icons: {}", found.line());
        if found.lacking > 0 || found.one_colour < found.passed {
            unlike.push("an icon's list leaves something out, or it has two colours".into());
        }
        unlike.extend(found.failed);
    } else {
        println!("svg: icons: not run: target/data/lucide is absent (tools/fetch-data.sh lucide)");
    }
    for failure in &unlike {
        println!("svg: shapes: failed: {failure}");
    }
    let opentype_failures = opentype();
    for failure in &opentype_failures {
        println!("svg: failed: {failure}");
    }
    let checks = [
        &strokes.failed,
        &pictures.failed,
        &unlike,
        &opentype_failures,
    ];
    if failures.is_empty() && checks.iter().all(|failed| failed.is_empty()) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

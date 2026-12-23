//! The elements of the tree: what each kind is, with the values of the
//! attributes it has, read once when the tree is built. A value is absent
//! when its attribute is, or is malformed, and an attribute with a default
//! in every use has that instead.

use std::sync::Arc;

use super::Error;
use super::image;
use super::path::{self, Shape};
use super::style::blend_mode;
use super::tree::{Id, Reader};
use super::units::{self, AspectRatio, Length};
use crate::image::Encoded;
use crate::paint::filter::Operator;
use crate::paint::{Affine, Extend, Mode};
use crate::xml::{Attribute, attribute};

/// `x`, `y`, `width`, and `height`.
pub(super) type Sides = [Option<Length>; 4];

/// An element's kind and its attributes' values.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Kind {
    Svg(Box<Viewport>),
    Symbol(Box<Viewport>),
    /// `g`, and `a`, which draws as one.
    Group,
    Defs,
    /// `switch`, with the child it draws: its first that draws at all and
    /// has no conditional attribute.
    Switch(Option<usize>),
    Use(Box<Sides>),
    Shape(Shape),
    Image(Box<Image>),
    Gradient(Box<Gradient>),
    /// `stop`, with its `offset` from 0 to 1.
    Stop(f32),
    Pattern(Box<Pattern>),
    /// `clipPath`, and whether its content is in units of the object
    /// bounding box.
    ClipPath(bool),
    Mask(Box<Region>),
    Filter(Box<Region>),
    Primitive(Box<Primitive>),
    /// `feMergeNode`, with its `in`.
    MergeNode(In),
}

/// What an `svg` or `symbol` establishes.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Viewport {
    pub sides: Sides,
    pub view_box: Option<[f64; 4]>,
    pub ratio: AspectRatio,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Image {
    pub sides: Sides,
    pub ratio: AspectRatio,
    /// The image its `href` holds, `None` when it is none that draws.
    pub encoded: Option<Arc<Encoded>>,
}

/// A `linearGradient` or `radialGradient`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Gradient {
    pub radial: bool,
    /// Whether its lengths are in units of the object bounding box.
    pub in_box: Option<bool>,
    pub transform: Option<Affine>,
    pub spread: Option<Extend>,
    /// `x1`, `y1`, `x2`, and `y2`, or `cx`, `cy`, `r`, `fx`, `fy`, and `fr`.
    pub lengths: [Option<Length>; 6],
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Pattern {
    pub sides: Sides,
    /// Whether its sides are in units of the object bounding box.
    pub in_box: Option<bool>,
    /// Whether its content is.
    pub content_in_box: Option<bool>,
    pub transform: Option<Affine>,
    pub view_box: Option<[f64; 4]>,
    pub ratio: Option<AspectRatio>,
}

/// The region of a `mask` or `filter`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Region {
    pub sides: [Length; 4],
    /// Whether its sides are in units of the object bounding box.
    pub in_box: bool,
    /// Whether a mask's content is, or the lengths of a filter's primitives.
    pub content_in_box: bool,
}

/// A filter primitive.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Primitive {
    pub effect: Effect,
    pub sides: Sides,
    pub result: Option<Id>,
}

/// What a filter primitive does, its lengths in primitive units.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Effect {
    Blur {
        input: In,
        deviation: [f64; 2],
    },
    Offset {
        input: In,
        offset: [f64; 2],
    },
    DropShadow {
        input: In,
        deviation: [f64; 2],
        offset: [f64; 2],
    },
    Flood,
    Composite {
        input: In,
        input2: In,
        operator: Operator,
    },
    /// `feMerge`, with the inputs of its `feMergeNode`s.
    Merge(Vec<In>),
    ColorMatrix {
        input: In,
        matrix: [f32; 20],
    },
    Blend {
        input: In,
        input2: In,
        mode: Mode,
    },
    /// A primitive the renderer does not implement.
    Pass {
        input: In,
    },
}

/// An input of a filter primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum In {
    /// None given: the previous result, or SourceGraphic for the first.
    Previous,
    Source,
    SourceAlpha,
    /// BackgroundImage, BackgroundAlpha, FillPaint, or StrokePaint, which
    /// read as transparent.
    Transparent,
    /// The closest preceding `result` of this name.
    Result(Id),
}

impl Kind {
    /// What the SVG element of local name `name`, `attributes`, and `href`
    /// `href` is, `None` for one that is skipped. O(l) for l bytes of its
    /// attributes.
    pub fn read(
        name: &str,
        attributes: &[Attribute],
        href: Option<&str>,
        reader: &mut Reader,
    ) -> Result<Option<Kind>, Error> {
        let text = |name: &str| attribute(attributes, name);
        let length = |name: &str| text(name).and_then(units::length);
        let at = |name: &str| length(name).unwrap_or(Length::ZERO);
        let transform = |name: &str| text(name).and_then(units::transform);
        let sides = || ["x", "y", "width", "height"].map(length);
        let view_box = || text("viewBox").and_then(units::view_box);
        let ratio = || text("preserveAspectRatio").and_then(units::aspect_ratio);
        let in_box = |name: &str| match text(name) {
            Some("objectBoundingBox") => Some(true),
            Some("userSpaceOnUse") => Some(false),
            _ => None,
        };
        let viewport = || {
            Box::new(Viewport {
                sides: sides(),
                view_box: view_box(),
                ratio: ratio().unwrap_or_default(),
            })
        };
        let region = |units: &str, content_units: &str| {
            let [x, y, width, height] = sides();
            Box::new(Region {
                sides: [
                    x.unwrap_or(Length::percent(-10.0)),
                    y.unwrap_or(Length::percent(-10.0)),
                    width.unwrap_or(Length::percent(120.0)),
                    height.unwrap_or(Length::percent(120.0)),
                ],
                in_box: in_box(units).unwrap_or(true),
                content_in_box: in_box(content_units).unwrap_or(false),
            })
        };
        let gradient = |radial, lengths| {
            Box::new(Gradient {
                radial,
                in_box: in_box("gradientUnits"),
                transform: transform("gradientTransform"),
                spread: text("spreadMethod").and_then(|v| match v {
                    "pad" => Some(Extend::Pad),
                    "reflect" => Some(Extend::Reflect),
                    "repeat" => Some(Extend::Repeat),
                    _ => None,
                }),
                lengths,
            })
        };
        Ok(Some(match name {
            "svg" => Kind::Svg(viewport()),
            "symbol" => Kind::Symbol(viewport()),
            "g" => Kind::Group,
            "a" if !reader.opentype => Kind::Group,
            "defs" => Kind::Defs,
            "switch" if !reader.opentype => Kind::Switch(None),
            "use" => Kind::Use(Box::new(sides())),
            "image" => Kind::Image(Box::new(Image {
                sides: sides(),
                ratio: ratio().unwrap_or_default(),
                encoded: href.and_then(image::read).map(Arc::new),
            })),
            "path" => {
                let data = text("d").unwrap_or_default();
                Kind::Shape(Shape::Path(reader.outline(|most| path::parse(data, most))?))
            }
            "polyline" | "polygon" => {
                let points = path::points(text("points").unwrap_or_default());
                let closed = name == "polygon";
                Kind::Shape(Shape::Path(
                    reader.outline(|most| path::polyline(points.take(most + 1), closed))?,
                ))
            }
            "rect" => Kind::Shape(Shape::Rect(Box::new((sides(), ["rx", "ry"].map(length))))),
            "circle" => Kind::Shape(Shape::Circle(Box::new(["cx", "cy", "r"].map(at)))),
            "ellipse" => Kind::Shape(Shape::Ellipse(Box::new((
                ["cx", "cy"].map(at),
                ["rx", "ry"].map(length),
            )))),
            "line" => Kind::Shape(Shape::Line(Box::new(["x1", "y1", "x2", "y2"].map(at)))),
            "linearGradient" => {
                let [x1, y1, x2, y2] = ["x1", "y1", "x2", "y2"].map(length);
                Kind::Gradient(gradient(false, [x1, y1, x2, y2, None, None]))
            }
            "radialGradient" => {
                let lengths = ["cx", "cy", "r", "fx", "fy", "fr"].map(length);
                Kind::Gradient(gradient(true, lengths))
            }
            "stop" => Kind::Stop(text("offset").and_then(units::proportion).unwrap_or(0.0)),
            "pattern" => Kind::Pattern(Box::new(Pattern {
                sides: sides(),
                in_box: in_box("patternUnits"),
                content_in_box: in_box("patternContentUnits"),
                transform: transform("patternTransform"),
                view_box: view_box(),
                ratio: ratio(),
            })),
            "clipPath" => Kind::ClipPath(in_box("clipPathUnits").unwrap_or(false)),
            "mask" => Kind::Mask(region("maskUnits", "maskContentUnits")),
            "filter" => Kind::Filter(region("filterUnits", "primitiveUnits")),
            "feMergeNode" => Kind::MergeNode(In::read(text("in"), reader)),
            _ => match Effect::read(name, attributes, reader) {
                Some(effect) => Kind::Primitive(Box::new(Primitive {
                    effect,
                    sides: sides(),
                    result: text("result").map(|name| reader.ids.id(name.trim())),
                })),
                None => return Ok(None),
            },
        }))
    }

    /// The bytes it keeps outside itself: its values, and a path's commands,
    /// an image's data, or a merge's inputs. O(1).
    pub fn bytes(&self) -> usize {
        match self {
            Kind::Svg(viewport) | Kind::Symbol(viewport) => size_of_val(&**viewport),
            Kind::Use(sides) => size_of_val(&**sides),
            Kind::Shape(shape) => shape.bytes(),
            Kind::Image(image) => {
                let encoded = image.encoded.as_ref();
                size_of_val(&**image) + encoded.map_or(0, |e| size_of::<Encoded>() + e.bytes())
            }
            Kind::Gradient(gradient) => size_of_val(&**gradient),
            Kind::Pattern(pattern) => size_of_val(&**pattern),
            Kind::Mask(region) | Kind::Filter(region) => size_of_val(&**region),
            Kind::Primitive(primitive) => {
                let inputs = match &primitive.effect {
                    Effect::Merge(inputs) => inputs.capacity() * size_of::<In>(),
                    _ => 0,
                };
                size_of_val(&**primitive) + inputs
            }
            Kind::Group
            | Kind::Defs
            | Kind::Switch(_)
            | Kind::Stop(_)
            | Kind::ClipPath(_)
            | Kind::MergeNode(_) => 0,
        }
    }

    /// Whether it draws where it stands, or, when `used` is set, where a
    /// `use` draws it, as a `symbol` does. O(1).
    pub fn draws(&self, used: bool) -> bool {
        match self {
            Kind::Svg(_)
            | Kind::Group
            | Kind::Switch(_)
            | Kind::Use(_)
            | Kind::Shape(_)
            | Kind::Image(_) => true,
            Kind::Symbol(_) => used,
            _ => false,
        }
    }
}

impl Effect {
    /// What the filter primitive of local name `name` and `attributes` does,
    /// `None` for a name that is none's. O(l) for l bytes of its attributes.
    fn read(name: &str, attributes: &[Attribute], reader: &mut Reader) -> Option<Effect> {
        let text = |name: &str| attribute(attributes, name);
        let number = |name: &str| text(name).and_then(units::number);
        let mut input = |name: &str| In::read(text(name), reader);
        // A negative deviation disables the blur, as one of 0 does.
        let deviation = |default: f64| {
            let [x, y] = match text("stdDeviation").and_then(units::numbers).as_deref() {
                Some([v]) => [*v, *v],
                Some([x, y]) => [*x, *y],
                _ => [default; 2],
            };
            if x < 0.0 || y < 0.0 { [0.0; 2] } else { [x, y] }
        };
        let offset = |default: f64| ["dx", "dy"].map(|name| number(name).unwrap_or(default));
        Some(match name {
            "feGaussianBlur" => Effect::Blur {
                input: input("in"),
                deviation: deviation(0.0),
            },
            "feOffset" => Effect::Offset {
                input: input("in"),
                offset: offset(0.0),
            },
            "feDropShadow" => Effect::DropShadow {
                input: input("in"),
                deviation: deviation(2.0),
                offset: offset(2.0),
            },
            "feFlood" => Effect::Flood,
            "feComposite" => Effect::Composite {
                input: input("in"),
                input2: input("in2"),
                operator: match text("operator").map(str::trim) {
                    Some("in") => Operator::Mode(Mode::SourceIn),
                    Some("out") => Operator::Mode(Mode::SourceOut),
                    Some("atop") => Operator::Mode(Mode::SourceAtop),
                    Some("xor") => Operator::Mode(Mode::Xor),
                    Some("lighter") => Operator::Mode(Mode::Plus),
                    Some("arithmetic") => Operator::Arithmetic(
                        ["k1", "k2", "k3", "k4"].map(|k| number(k).unwrap_or(0.0) as f32),
                    ),
                    _ => Operator::Mode(Mode::SourceOver),
                },
            },
            "feMerge" => Effect::Merge(Vec::new()),
            "feColorMatrix" => Effect::ColorMatrix {
                input: input("in"),
                matrix: color_matrix(
                    text("type").map_or("matrix", str::trim),
                    text("values").and_then(units::numbers).as_deref(),
                ),
            },
            "feBlend" => Effect::Blend {
                input: input("in"),
                input2: input("in2"),
                mode: text("mode")
                    .and_then(|v| blend_mode(v.trim()))
                    .unwrap_or(Mode::SourceOver),
            },
            "feComponentTransfer"
            | "feConvolveMatrix"
            | "feDiffuseLighting"
            | "feDisplacementMap"
            | "feImage"
            | "feMorphology"
            | "feSpecularLighting"
            | "feTile"
            | "feTurbulence" => Effect::Pass { input: input("in") },
            _ => return None,
        })
    }
}

impl In {
    /// The value of an `in` attribute. O(l) expected.
    fn read(value: Option<&str>, reader: &mut Reader) -> In {
        match value.map(str::trim) {
            None | Some("") => In::Previous,
            Some("SourceGraphic") => In::Source,
            Some("SourceAlpha") => In::SourceAlpha,
            Some("BackgroundImage" | "BackgroundAlpha" | "FillPaint" | "StrokePaint") => {
                In::Transparent
            }
            Some(name) => In::Result(reader.ids.id(name)),
        }
    }
}

/// The matrix of an `feColorMatrix` of type `kind`, one that does not parse
/// being the initial `matrix`; the identity when its `values` do not fit the
/// type. O(1).
fn color_matrix(kind: &str, values: Option<&[f64]>) -> [f32; 20] {
    const IDENTITY: [f32; 20] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0,
    ];
    match kind {
        "saturate" => {
            let s = match values {
                None => 1.0,
                Some([s]) => *s as f32,
                Some(_) => return IDENTITY,
            };
            [
                0.213 + 0.787 * s,
                0.715 - 0.715 * s,
                0.072 - 0.072 * s,
                0.0,
                0.0,
                0.213 - 0.213 * s,
                0.715 + 0.285 * s,
                0.072 - 0.072 * s,
                0.0,
                0.0,
                0.213 - 0.213 * s,
                0.715 - 0.715 * s,
                0.072 + 0.928 * s,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            ]
        }
        "hueRotate" => {
            let degrees = match values {
                None => 0.0,
                Some([a]) => *a,
                Some(_) => return IDENTITY,
            };
            let (sin, cos) = degrees.to_radians().sin_cos();
            let (s, c) = (sin as f32, cos as f32);
            [
                0.213 + c * 0.787 - s * 0.213,
                0.715 - c * 0.715 - s * 0.715,
                0.072 - c * 0.072 + s * 0.928,
                0.0,
                0.0,
                0.213 - c * 0.213 + s * 0.143,
                0.715 + c * 0.285 + s * 0.140,
                0.072 - c * 0.072 - s * 0.283,
                0.0,
                0.0,
                0.213 - c * 0.213 - s * 0.787,
                0.715 - c * 0.715 + s * 0.715,
                0.072 + c * 0.928 + s * 0.072,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            ]
        }
        "luminanceToAlpha" => [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2126,
            0.7152, 0.0722, 0.0, 0.0,
        ],
        _ => match values {
            Some(v) if v.len() == 20 => std::array::from_fn(|i| v[i] as f32),
            _ => IDENTITY,
        },
    }
}

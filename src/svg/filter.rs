//! `filter` elements resolved into device-space [`Filter`]s (Filter
//! Effects 1, "SVG Filter Sources", "Filter Region", "Filter
//! primitives").
//!
//! The filter region defaults to −10 %, −10 %, 120 %, 120 % of the
//! element's object bounding box (`filterUnits`); each primitive's
//! subregion defaults to the union of its inputs' subregions, or to the
//! region when it reads a standard input or none, and every length of a
//! primitive is in `primitiveUnits`. Regions become device pixels as
//! resvg rounds them: their transformed bounding box's corner rounded
//! down, its width and height rounded up. Standard deviations scale by
//! the length of the transform's columns, as resvg scales them, and
//! offsets by its linear part, truncated to whole device pixels as resvg
//! truncates them. An `in` names the closest preceding `result` of that
//! name; a missing or forward one reads as if absent: the previous
//! result, or SourceGraphic for the first primitive. BackgroundImage,
//! BackgroundAlpha, FillPaint, and StrokePaint read as transparent, and a
//! primitive this renderer does not implement passes its input through.
//! A region over 4 × the picture's area abandons the picture.

use std::sync::Arc;

use super::Error;
use super::render::{Compiler, Filters, State, bbox_units, length, map_rect};
use super::style::blend_mode;
use super::tree::{Attr, Kind, Node};
use super::units::{self, Axis, Length};
use crate::paint::filter::{Filter, Input, Kind as Primitive, Operator, Primitive as Step};
use crate::paint::{Affine, Mode, apply};

/// The device pixels of a user-space rectangle `[x, y, w, h]` under `m`,
/// as resvg rounds its regions: the bounding box's corner rounded down
/// and its width and height rounded up, at least 1. O(1).
fn pixels(rect: [f64; 4], m: &Affine) -> [i32; 4] {
    let [x0, y0, x1, y1] = map_rect([rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]], m);
    let limit = f64::from(1 << 24);
    let clamp = |v: f64| v.clamp(-limit, limit) as i32;
    let (x, y) = (clamp(x0.floor()), clamp(y0.floor()));
    let (w, h) = (
        clamp((x1 - x0).ceil()).max(1),
        clamp((y1 - y0).ceil()).max(1),
    );
    [x, y, x.saturating_add(w), y.saturating_add(h)]
}

/// A number attribute, `default` when absent or malformed. O(l).
fn number(node: &Node, attr: Attr, default: f64) -> f64 {
    node.attribute(attr)
        .and_then(units::number)
        .unwrap_or(default)
}

impl Compiler<'_> {
    /// The filters `ids` name, for an element of object bounding box
    /// `bbox`. O(d + p × i) per filter for its d ancestors, p primitives,
    /// and i inputs, each input name found among the earlier results.
    pub fn filters(
        &mut self,
        ids: &[String],
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Filters, Error> {
        let mut out = Vec::new();
        for id in ids {
            let Some(target) = self
                .tree
                .by_id(id)
                .filter(|&t| self.tree.nodes[t].kind == Kind::Filter)
            else {
                return Ok(Filters::None);
            };
            match self.filter(target, bbox, state)? {
                Some(filter) => out.push(Arc::new(filter)),
                None => return Ok(Filters::Hidden),
            }
        }
        Ok(Filters::Apply(out))
    }

    /// The filter `node`; `None` when it hides the element: no
    /// primitives, an empty region, or object-bounding-box units without
    /// a box. O(d + p × i).
    fn filter(
        &mut self,
        node: usize,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Option<Filter>, Error> {
        let tree = self.tree;
        let filter = &tree.nodes[node];
        let primitives: Vec<usize> = filter
            .children
            .iter()
            .copied()
            .filter(|&c| tree.nodes[c].kind.is_primitive())
            .collect();
        if primitives.is_empty() {
            return Ok(None);
        }
        let object = filter.attribute(Attr::FilterUnits) != Some("userSpaceOnUse");
        let object_primitives = filter.attribute(Attr::PrimitiveUnits) == Some("objectBoundingBox");
        let units = bbox_units(bbox);
        if (object || object_primitives) && units.is_none() {
            return Ok(None);
        }
        let box_of = |x: Length, y: Length, w: Length, h: Length, in_box: bool| -> [f64; 4] {
            match units {
                Some(m) if in_box => [
                    m[4] + x.fraction() * m[0],
                    m[5] + y.fraction() * m[3],
                    w.fraction() * m[0],
                    h.fraction() * m[3],
                ],
                _ => [
                    x.resolve(Axis::X, state.viewport),
                    y.resolve(Axis::Y, state.viewport),
                    w.resolve(Axis::X, state.viewport),
                    h.resolve(Axis::Y, state.viewport),
                ],
            }
        };
        let region = box_of(
            length(filter, Attr::X).unwrap_or(Length::percent(-10.0)),
            length(filter, Attr::Y).unwrap_or(Length::percent(-10.0)),
            length(filter, Attr::Width).unwrap_or(Length::percent(120.0)),
            length(filter, Attr::Height).unwrap_or(Length::percent(120.0)),
            object,
        );
        if !(region[2] > 0.0 && region[3] > 0.0) {
            return Ok(None);
        }
        let m = state.transform;
        let device = pixels(region, &m);
        let area = f64::from(device[2] - device[0]) * f64::from(device[3] - device[1]);
        if area > 4.0 * self.viewport_area {
            return Err(Error::Limit("filter region"));
        }
        // Lengths in primitive units: user units, or fractions of the box.
        let (scale_x, scale_y) = match units {
            Some(b) if object_primitives => (b[0], b[3]),
            _ => (1.0, 1.0),
        };
        let column_x = m[0].hypot(m[1]);
        let column_y = m[2].hypot(m[3]);
        let mut steps: Vec<Step> = Vec::new();
        let mut names: Vec<Option<String>> = Vec::new();
        let mut subregions: Vec<[f64; 4]> = Vec::new();
        let filter_style = self.tree_style(node);
        for &p in &primitives {
            self.count_element()?;
            let n = &tree.nodes[p];
            let style = filter_style.child(&n.style, false, self.context);
            let input_of = |attr: Attr, steps: &[Step], names: &[Option<String>]| -> Input {
                let previous = || {
                    if steps.is_empty() {
                        Input::Source
                    } else {
                        Input::Result(steps.len() - 1)
                    }
                };
                match n.attribute(attr).map(str::trim) {
                    None | Some("") => previous(),
                    Some("SourceGraphic") => Input::Source,
                    Some("SourceAlpha") => Input::SourceAlpha,
                    Some("BackgroundImage" | "BackgroundAlpha" | "FillPaint" | "StrokePaint") => {
                        Input::Result(usize::MAX)
                    }
                    Some(name) => match names.iter().rposition(|r| r.as_deref() == Some(name)) {
                        Some(i) => Input::Result(i),
                        None => previous(),
                    },
                }
            };
            let sigma = |default: f64| -> [f64; 2] {
                let values = n.attribute(Attr::StdDeviation).and_then(units::numbers);
                let [x, y] = match values.as_deref() {
                    Some([v]) => [*v, *v],
                    Some([x, y]) => [*x, *y],
                    _ => [default, default],
                };
                [x * scale_x * column_x, y * scale_y * column_y]
            };
            let offset = |default: f64| -> [i32; 2] {
                let dx = number(n, Attr::Dx, default) * scale_x;
                let dy = number(n, Attr::Dy, default) * scale_y;
                let v = apply(&[m[0], m[1], m[2], m[3], 0.0, 0.0], [dx, dy]);
                let limit = f64::from(1 << 24);
                [
                    v[0].clamp(-limit, limit) as i32,
                    v[1].clamp(-limit, limit) as i32,
                ]
            };
            let flood = || {
                let mut c = style.flood_color.resolve(style.color, self.context);
                c[3] *= style.flood_opacity;
                c
            };
            let kind = match n.kind {
                Kind::FeGaussianBlur => Primitive::Blur {
                    input: input_of(Attr::In, &steps, &names),
                    sigma: sigma(0.0),
                },
                Kind::FeOffset => Primitive::Offset {
                    input: input_of(Attr::In, &steps, &names),
                    offset: offset(0.0),
                },
                Kind::FeDropShadow => Primitive::DropShadow {
                    input: input_of(Attr::In, &steps, &names),
                    sigma: sigma(2.0),
                    offset: offset(2.0),
                    color: flood(),
                },
                Kind::FeFlood => Primitive::Flood { color: flood() },
                Kind::FeComposite => {
                    let operator = match n.attribute(Attr::Operator).map(str::trim) {
                        Some("in") => Operator::Mode(Mode::SourceIn),
                        Some("out") => Operator::Mode(Mode::SourceOut),
                        Some("atop") => Operator::Mode(Mode::SourceAtop),
                        Some("xor") => Operator::Mode(Mode::Xor),
                        Some("lighter") => Operator::Mode(Mode::Plus),
                        Some("arithmetic") => Operator::Arithmetic([
                            number(n, Attr::K1, 0.0) as f32,
                            number(n, Attr::K2, 0.0) as f32,
                            number(n, Attr::K3, 0.0) as f32,
                            number(n, Attr::K4, 0.0) as f32,
                        ]),
                        _ => Operator::Mode(Mode::SourceOver),
                    };
                    Primitive::Composite {
                        input: input_of(Attr::In, &steps, &names),
                        input2: input_of(Attr::In2, &steps, &names),
                        operator,
                    }
                }
                Kind::FeMerge => {
                    let mut inputs = Vec::new();
                    for &child in &n.children {
                        let c = &tree.nodes[child];
                        if c.kind != Kind::FeMergeNode {
                            continue;
                        }
                        let input = match c.attribute(Attr::In).map(str::trim) {
                            None | Some("") => {
                                if steps.is_empty() {
                                    Input::Source
                                } else {
                                    Input::Result(steps.len() - 1)
                                }
                            }
                            Some("SourceGraphic") => Input::Source,
                            Some("SourceAlpha") => Input::SourceAlpha,
                            Some(
                                "BackgroundImage" | "BackgroundAlpha" | "FillPaint" | "StrokePaint",
                            ) => Input::Result(usize::MAX),
                            Some(name) => {
                                match names.iter().rposition(|r| r.as_deref() == Some(name)) {
                                    Some(i) => Input::Result(i),
                                    None => {
                                        if steps.is_empty() {
                                            Input::Source
                                        } else {
                                            Input::Result(steps.len() - 1)
                                        }
                                    }
                                }
                            }
                        };
                        inputs.push(input);
                    }
                    Primitive::Merge { inputs }
                }
                Kind::FeColorMatrix => Primitive::ColorMatrix {
                    input: input_of(Attr::In, &steps, &names),
                    matrix: color_matrix(n),
                },
                Kind::FeBlend => Primitive::Blend {
                    input: input_of(Attr::In, &steps, &names),
                    input2: input_of(Attr::In2, &steps, &names),
                    mode: n
                        .attribute(Attr::Mode)
                        .and_then(|v| blend_mode(v.trim()))
                        .unwrap_or(Mode::SourceOver),
                },
                _ => Primitive::Pass {
                    input: input_of(Attr::In, &steps, &names),
                },
            };
            // The default subregion, `[x, y, w, h]` in user space: the
            // union of the inputs' subregions, or the region for a
            // standard input or none.
            let inputs = primitive_inputs(&kind);
            let mut default: Option<[f64; 4]> = None;
            let mut standard = inputs.is_empty();
            for input in &inputs {
                match input {
                    Input::Result(i) if *i < subregions.len() => {
                        let [x, y, w, h] = subregions[*i];
                        default = Some(match default {
                            None => [x, y, w, h],
                            Some([dx, dy, dw, dh]) => {
                                let (x0, y0) = (dx.min(x), dy.min(y));
                                let (x1, y1) = ((dx + dw).max(x + w), (dy + dh).max(y + h));
                                [x0, y0, x1 - x0, y1 - y0]
                            }
                        });
                    }
                    _ => standard = true,
                }
            }
            let fallback = match default {
                Some(d) if !standard => d,
                _ => region,
            };
            // Each side given in primitive units replaces the default's.
            let given = box_of(
                length(n, Attr::X).unwrap_or(Length::ZERO),
                length(n, Attr::Y).unwrap_or(Length::ZERO),
                length(n, Attr::Width).unwrap_or(Length::ZERO),
                length(n, Attr::Height).unwrap_or(Length::ZERO),
                object_primitives,
            );
            let pick = |attr: Attr, i: usize| if n.has(attr) { given[i] } else { fallback[i] };
            let user = [
                pick(Attr::X, 0),
                pick(Attr::Y, 1),
                pick(Attr::Width, 2),
                pick(Attr::Height, 3),
            ];
            let subregion = if user[2] > 0.0 && user[3] > 0.0 {
                let s = pixels(user, &m);
                [
                    s[0].max(device[0]),
                    s[1].max(device[1]),
                    s[2].min(device[2]),
                    s[3].min(device[3]),
                ]
            } else {
                [0, 0, 0, 0]
            };
            subregions.push(user);
            steps.push(Step {
                kind,
                subregion,
                space: style.color_interpolation_filters,
            });
            names.push(n.attribute(Attr::Result).map(|r| r.trim().to_owned()));
        }
        Ok(Some(Filter {
            region: device,
            primitives: steps,
        }))
    }
}

/// The inputs a primitive reads. O(i).
fn primitive_inputs(kind: &Primitive) -> Vec<Input> {
    match kind {
        Primitive::Blur { input, .. }
        | Primitive::Offset { input, .. }
        | Primitive::DropShadow { input, .. }
        | Primitive::ColorMatrix { input, .. }
        | Primitive::Pass { input } => vec![*input],
        Primitive::Composite { input, input2, .. } | Primitive::Blend { input, input2, .. } => {
            vec![*input, *input2]
        }
        Primitive::Merge { inputs } => inputs.clone(),
        Primitive::Flood { .. } | Primitive::Transparent => Vec::new(),
    }
}

/// The matrix of an `feColorMatrix`, the identity when its values do not
/// fit its type. O(l).
fn color_matrix(node: &Node) -> [f32; 20] {
    const IDENTITY: [f32; 20] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0,
    ];
    let values = node.attribute(Attr::Values).and_then(units::numbers);
    // A `type` that does not parse is the initial `matrix`.
    match node
        .attribute(Attr::Type)
        .map(str::trim)
        .unwrap_or("matrix")
    {
        "saturate" | "hueRotate" | "luminanceToAlpha" => {}
        _ => {
            return match values {
                Some(v) if v.len() == 20 => std::array::from_fn(|i| v[i] as f32),
                _ => IDENTITY,
            };
        }
    }
    match node
        .attribute(Attr::Type)
        .map(str::trim)
        .unwrap_or("matrix")
    {
        "matrix" => match values {
            None => IDENTITY,
            Some(v) if v.len() == 20 => std::array::from_fn(|i| v[i] as f32),
            Some(_) => IDENTITY,
        },
        "saturate" => {
            let s = match values.as_deref() {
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
            let degrees = match values.as_deref() {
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
        _ => IDENTITY,
    }
}

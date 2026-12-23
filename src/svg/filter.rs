//! `filter` elements resolved into device-space [`Filter`]s (Filter
//! Effects 1, "SVG Filter Sources", "Filter Region", "Filter
//! primitives").
//!
//! The filter region defaults to −10 %, −10 %, 120 %, 120 % of the
//! element's object bounding box (`filterUnits`); each primitive's
//! subregion defaults to the union of its inputs' subregions, or to the
//! region when it reads a standard input or none, and every length of a
//! primitive is in `primitiveUnits`. Region and subregions hold every
//! device pixel that they cover in part. A standard deviation is a length
//! along an axis of user space, so it scales by the length that a unit of
//! that axis has on the device, and an offset by the transform's linear
//! part. An `in` names the closest preceding `result` of that name; a
//! missing or forward one reads as if absent: the previous result, or
//! SourceGraphic for the first primitive. BackgroundImage,
//! BackgroundAlpha, FillPaint, and StrokePaint read as transparent, and a
//! primitive this renderer does not implement passes its input through.

use std::mem::size_of;
use std::sync::Arc;

use std::collections::HashMap;

use super::Error;
use super::element::{Effect, In, Kind, Region};
use super::render::{Compiler, Filters, State, bbox_units, map_rect, region};
use super::tree::Id;
use super::units::Length;
use crate::paint::filter::{Filter, Input, Kind as Primitive, Primitive as Step};
use crate::paint::{Affine, apply};

/// The device pixels that the user-space rectangle `[x, y, w, h]` covers in
/// part under `m`, at least one along each axis: all that its bounding box
/// partly intersects, as Filter Effects 1 requires of the filter region and
/// of primitive subregions (section 9.4). O(1).
fn pixels(rect: [f64; 4], m: &Affine) -> [i32; 4] {
    let limit = f64::from(1 << 24);
    let sides = map_rect([rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]], m);
    let [x0, y0, x1, y1] = sides.map(|v| on_grid(v).clamp(-limit, limit));
    let [left, top] = [x0, y0].map(|v| v.floor() as i32);
    let [right, bottom] = [x1, y1].map(|v| v.ceil() as i32);
    [left, top, right.max(left + 1), bottom.max(top + 1)]
}

/// `v`, or the whole number of pixels less than 1/512 from it. Lengths come
/// from decimals and `f32` points, so one meant to be whole may miss it by a
/// little, which must neither add a pixel that hardly any of a region covers
/// nor mix pixels under an offset. Of so little of a pixel its colour takes at
/// most 1/512. O(1).
fn on_grid(v: f64) -> f64 {
    let whole = v.round();
    if (v - whole).abs() < 1.0 / 512.0 {
        whole
    } else {
        v
    }
}

impl Compiler<'_> {
    /// The filters `ids` name, for an element of object bounding box
    /// `bbox`. O(as for each filter).
    pub fn filters(
        &mut self,
        ids: &[Id],
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Filters, Error> {
        let mut out = Vec::new();
        for &id in ids {
            let target = self.tree.target(id);
            let Some((target, Kind::Filter(filter))) =
                target.map(|t| (t, &self.tree.nodes[t].kind))
            else {
                return Ok(Filters::None);
            };
            match self.filter(target, filter, bbox, state)? {
                Some(filter) => out.push(Arc::new(filter)),
                None => return Ok(Filters::Hidden),
            }
        }
        Ok(Filters::Apply(out))
    }

    /// The filter `node`, `filter`; `None` when it hides the element: no
    /// primitives, an empty region, or object-bounding-box units without
    /// a box. O(c) expected for the c elements in it, each counted as drawn,
    /// and as for its [`Self::tree_style`].
    fn filter(
        &mut self,
        node: usize,
        filter: &Region,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Option<Filter>, Error> {
        let tree = self.tree;
        let units = bbox_units(bbox);
        if (filter.in_box || filter.content_in_box) && units.is_none() {
            return Ok(None);
        }
        let units_of = |in_box: bool| units.filter(|_| in_box);
        let whole = region(filter.sides, units_of(filter.in_box), state.viewport);
        if !(whole[2] > 0.0 && whole[3] > 0.0) {
            return Ok(None);
        }
        let m = state.transform;
        let device = pixels(whole, &m);
        // Lengths in primitive units: user units, or fractions of the box.
        let content_units = units_of(filter.content_in_box);
        let [scale_x, scale_y] = content_units.map_or([1.0; 2], |b| [b[0], b[3]]);
        let [column_x, column_y] = [m[0].hypot(m[1]), m[2].hypot(m[3])];
        let sigma = |[x, y]: [f64; 2]| [x * scale_x * column_x, y * scale_y * column_y];
        let offset = |[dx, dy]: [f64; 2]| {
            let by = [dx * scale_x, dy * scale_y];
            let v = apply(&[m[0], m[1], m[2], m[3], 0.0, 0.0], by);
            let limit = f64::from(1 << 24);
            v.map(|v| on_grid(v).clamp(-limit, limit))
        };
        let mut steps: Vec<Step> = Vec::new();
        // The last primitive so far of each result name.
        let mut results: HashMap<Id, usize> = HashMap::new();
        let mut subregions: Vec<[f64; 4]> = Vec::new();
        let filter_style = self.tree_style(node);
        for child in tree.children(node) {
            self.count_elements(1)?;
            let n = &tree.nodes[child];
            let Kind::Primitive(primitive) = &n.kind else {
                continue;
            };
            self.charge(size_of::<Step>())?;
            let style = filter_style.child(&n.style, self.context);
            let previous = match steps.len() {
                0 => Input::Source,
                n => Input::Result(n - 1),
            };
            let resolve = |input: &In| match input {
                In::Previous => previous,
                In::Source => Input::Source,
                In::SourceAlpha => Input::SourceAlpha,
                In::Transparent => Input::Result(usize::MAX),
                In::Result(name) => results.get(name).map_or(previous, |&i| Input::Result(i)),
            };
            let flood = || {
                let mut c = style.flood_color.resolve(style.color, self.context);
                c[3] *= style.flood_opacity;
                c
            };
            let kind = match &primitive.effect {
                Effect::Blur { input, deviation } => Primitive::Blur {
                    input: resolve(input),
                    sigma: sigma(*deviation),
                },
                Effect::Offset { input, offset: by } => Primitive::Offset {
                    input: resolve(input),
                    offset: offset(*by),
                },
                Effect::DropShadow {
                    input,
                    deviation,
                    offset: by,
                } => Primitive::DropShadow {
                    input: resolve(input),
                    sigma: sigma(*deviation),
                    offset: offset(*by),
                    color: flood(),
                },
                Effect::Flood => Primitive::Flood { color: flood() },
                Effect::Composite {
                    input,
                    input2,
                    operator,
                } => Primitive::Composite {
                    input: resolve(input),
                    input2: resolve(input2),
                    operator: *operator,
                },
                Effect::Merge(inputs) => {
                    self.count_elements(inputs.len() as u64)?;
                    self.charge(size_of::<Input>() * inputs.len())?;
                    Primitive::Merge {
                        inputs: inputs.iter().map(resolve).collect(),
                    }
                }
                Effect::ColorMatrix { input, matrix } => Primitive::ColorMatrix {
                    input: resolve(input),
                    matrix: *matrix,
                },
                Effect::Blend {
                    input,
                    input2,
                    mode,
                } => Primitive::Blend {
                    input: resolve(input),
                    input2: resolve(input2),
                    mode: *mode,
                },
                Effect::Pass { input } => Primitive::Pass {
                    input: resolve(input),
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
                _ => whole,
            };
            // Each side given in primitive units replaces the default's.
            let sides = primitive.sides;
            let given = sides.map(|side| side.unwrap_or(Length::ZERO));
            let given = region(given, content_units, state.viewport);
            let user: [f64; 4] = std::array::from_fn(|i| match sides[i] {
                Some(_) => given[i],
                None => fallback[i],
            });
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
            if let Some(name) = primitive.result {
                results.insert(name, steps.len() - 1);
            }
        }
        if steps.is_empty() {
            return Ok(None);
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

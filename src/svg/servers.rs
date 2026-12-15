//! Paints: solid colours and the paint servers, linear and radial
//! gradients and patterns (SVG 2, "Paint Servers").
//!
//! A server takes the attributes it lacks, and its children when it has
//! none, from the templates its `href` chain names, the nearest first,
//! linear and radial gradients sharing `gradientUnits`,
//! `gradientTransform`, `spreadMethod`, and stops; the chain is followed
//! at most [`MAX_REFERENCES`](super::MAX_REFERENCES) deep and stops at a
//! cycle. Stop offsets are clamped to 0 to 1 and to at least the previous
//! offset; no stops paint nothing and one paints its colour; a linear
//! gradient whose ends coincide, or a radial one of zero radius, paints
//! its last stop's colour. A radial gradient is the two-circle gradient
//! from the focal circle (`fx`, `fy`, `fr`) to the end circle, as SVG 2
//! draws it. Object-bounding-box units on a box without width or height
//! paint nothing.
//!
//! A pattern's tile renders once per fill into an image at the device
//! resolution of its transform's scale, at most 4.096 pixels a side, its
//! content's coordinate system's origin at the tile's corner, and repeats.
//! Standalone SVG gradients interpolate unpremultiplied in sRGB-encoded
//! values; SVG-in-OpenType ones premultiplied, in the space their
//! `color-interpolation` selects.

use std::sync::Arc;

use super::render::{Compiler, State, bbox_units, length};
use super::style::{self, Paint};
use super::tree::{Attr, Kind};
use super::units::{self, Axis, Length};
use super::{Error, MAX_REFERENCES};
use crate::paint::{
    self, Color, ColorLine, Extend, Group, IDENTITY, ImagePaint, Interpolation, Linear, MAX_SIDE,
    Mode, Op, Radial, Space, Stop, multiply,
};
use crate::raster::Raster;

/// What a paint server gives a fill.
enum Server {
    Paint(paint::Paint),
    /// It paints nothing.
    Nothing,
    /// It cannot apply, its object-bounding-box units on a box without
    /// width or height, so the paint's fallback applies, as for a
    /// reference that does not resolve.
    Unusable,
}

impl Compiler<'_> {
    /// The paint `paint` resolves to, its alpha multiplied by `opacity`,
    /// for an element whose `color` is `current` and whose object
    /// bounding box is `bbox`; `None` for no paint. O(as for the gradient
    /// or the pattern).
    pub fn paint(
        &mut self,
        paint: &Paint,
        opacity: f32,
        current: Color,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Option<paint::Paint>, Error> {
        let solid = |c: Color| {
            let mut c = c;
            c[3] *= opacity;
            paint::Paint::Solid(c)
        };
        match paint {
            Paint::None => Ok(None),
            Paint::Color(value) => Ok(Some(solid(value.resolve(current, self.context)))),
            Paint::Server(id, fallback) => {
                let target = self.tree.by_id(id).filter(|&t| {
                    matches!(
                        self.tree.nodes[t].kind,
                        Kind::LinearGradient | Kind::RadialGradient | Kind::Pattern
                    )
                });
                let Some(target) = target else {
                    return Ok(fallback
                        .as_ref()
                        .map(|f| solid(f.resolve(current, self.context))));
                };
                let server = if self.tree.nodes[target].kind == Kind::Pattern {
                    self.pattern(target, opacity, bbox, state)?
                } else {
                    self.gradient(target, opacity, bbox, state)?
                };
                Ok(match server {
                    Server::Paint(paint) => Some(paint),
                    Server::Nothing => None,
                    Server::Unusable => fallback
                        .as_ref()
                        .map(|f| solid(f.resolve(current, self.context))),
                })
            }
        }
    }

    /// The `href` chain of server `node`: itself, then each template of a
    /// kind in `kinds`, at most [`MAX_REFERENCES`] long, ending at a
    /// cycle. O(r²) for r ≤ 32 templates.
    fn chain(&self, node: usize, kinds: &[Kind]) -> Vec<usize> {
        let mut chain = vec![node];
        let mut at = node;
        while chain.len() < MAX_REFERENCES {
            let next = self.tree.nodes[at]
                .attribute(Attr::Href)
                .and_then(style::href)
                .and_then(|id| self.tree.by_id(id))
                .filter(|&t| kinds.contains(&self.tree.nodes[t].kind));
            match next {
                Some(next) if !chain.contains(&next) => {
                    chain.push(next);
                    at = next;
                }
                _ => break,
            }
        }
        chain
    }

    /// The first value of `attr` along `chain` among elements of `kinds`.
    /// O(r × a).
    fn chained<'t>(&'t self, chain: &[usize], attr: Attr, kinds: &[Kind]) -> Option<&'t str> {
        chain
            .iter()
            .map(|&n| &self.tree.nodes[n])
            .filter(|n| kinds.contains(&n.kind))
            .find_map(|n| n.attribute(attr))
    }

    /// The gradient `node`. O(r² + r × a + d + s) for r ≤ 32 templates, a
    /// attributes, the stops' parent d deep, and s stops.
    fn gradient(
        &mut self,
        node: usize,
        opacity: f32,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Server, Error> {
        const GRADIENTS: [Kind; 2] = [Kind::LinearGradient, Kind::RadialGradient];
        let tree = self.tree;
        let kind = tree.nodes[node].kind;
        let chain = self.chain(node, &GRADIENTS);
        let own = [kind];
        let object =
            self.chained(&chain, Attr::GradientUnits, &GRADIENTS) != Some("userSpaceOnUse");
        let gradient_transform = self
            .chained(&chain, Attr::GradientTransform, &GRADIENTS)
            .and_then(units::transform)
            .unwrap_or(IDENTITY);
        let extend = match self.chained(&chain, Attr::SpreadMethod, &GRADIENTS) {
            Some("reflect") => Extend::Reflect,
            Some("repeat") => Extend::Repeat,
            _ => Extend::Pad,
        };
        // The stops of the first element of the chain that has any.
        let stop_parent = chain.iter().copied().find(|&n| {
            tree.nodes[n]
                .children
                .iter()
                .any(|&c| tree.nodes[c].kind == Kind::Stop)
        });
        let Some(stop_parent) = stop_parent else {
            return Ok(Server::Nothing);
        };
        let mut stops = Vec::new();
        let mut last = 0.0f32;
        let parent_style = self.tree_style(stop_parent);
        for &child in &tree.nodes[stop_parent].children {
            let c = &tree.nodes[child];
            if c.kind != Kind::Stop {
                continue;
            }
            self.count_element()?;
            let offset = match c.attribute(Attr::Offset).and_then(units::length) {
                Some(Length {
                    unit: units::Unit::Percent,
                    value,
                }) => value / 100.0,
                Some(Length {
                    unit: units::Unit::None,
                    value,
                }) => value,
                _ => 0.0,
            };
            let offset = (offset.clamp(0.0, 1.0) as f32).max(last);
            last = offset;
            let stop_style = parent_style.child(&c.style, false, self.context);
            let mut color = stop_style
                .stop_color
                .resolve(stop_style.color, self.context);
            color[3] *= stop_style.stop_opacity * opacity;
            stops.push(Stop { offset, color });
        }
        self.charge(std::mem::size_of::<Stop>() * stops.len())?;
        let solid = |stop: &Stop| Ok(Server::Paint(paint::Paint::Solid(stop.color)));
        match stops.len() {
            0 => return Ok(Server::Nothing),
            1 => return solid(&stops[0]),
            _ => {}
        }
        let interpolation = if self.context.opentype {
            match self.tree_style(node).color_interpolation {
                Space::Linear => Interpolation::LinearPremultiplied,
                Space::Srgb => Interpolation::SrgbPremultiplied,
            }
        } else {
            Interpolation::SrgbStraight
        };
        let units = if object {
            match bbox_units(bbox) {
                Some(m) => m,
                None => return Ok(Server::Unusable),
            }
        } else {
            IDENTITY
        };
        let transform = multiply(&multiply(&state.transform, &units), &gradient_transform);
        let value = |attr: Attr, axis: Axis, default: Length| -> Option<f64> {
            let l = self.chained(&chain, attr, &own).and_then(units::length);
            let l = l.unwrap_or(default);
            Some(if object {
                l.fraction()
            } else {
                l.resolve(axis, state.viewport)
            })
        };
        let line = ColorLine {
            stops,
            extend,
            interpolation,
        };
        let last_color = line.stops[line.stops.len() - 1];
        if kind == Kind::LinearGradient {
            let p0 = [
                value(Attr::X1, Axis::X, Length::percent(0.0)).unwrap_or(0.0),
                value(Attr::Y1, Axis::Y, Length::percent(0.0)).unwrap_or(0.0),
            ];
            let p1 = [
                value(Attr::X2, Axis::X, Length::percent(100.0)).unwrap_or(0.0),
                value(Attr::Y2, Axis::Y, Length::percent(0.0)).unwrap_or(0.0),
            ];
            if p0 == p1 {
                return solid(&last_color);
            }
            return Ok(Server::Paint(paint::Paint::Linear(Linear::two_point(
                p0, p1, line, transform,
            ))));
        }
        let half = Length::percent(50.0);
        let cx = value(Attr::Cx, Axis::X, half).unwrap_or(0.0);
        let cy = value(Attr::Cy, Axis::Y, half).unwrap_or(0.0);
        let r = value(Attr::R, Axis::Other, half).unwrap_or(0.0);
        let fx = match self.chained(&chain, Attr::Fx, &own) {
            Some(_) => value(Attr::Fx, Axis::X, half).unwrap_or(cx),
            None => cx,
        };
        let fy = match self.chained(&chain, Attr::Fy, &own) {
            Some(_) => value(Attr::Fy, Axis::Y, half).unwrap_or(cy),
            None => cy,
        };
        let fr = value(Attr::Fr, Axis::Other, Length::percent(0.0)).unwrap_or(0.0);
        if r < 0.0 || fr < 0.0 {
            return Ok(Server::Nothing);
        }
        if r == 0.0 {
            return solid(&last_color);
        }
        Ok(Server::Paint(paint::Paint::Radial(Radial {
            c0: [fx, fy],
            r0: fr,
            c1: [cx, cy],
            r1: r,
            line,
            transform,
        })))
    }

    /// The pattern `node`, its tile drawn at `opacity`. O(r × a) plus the
    /// tile's compilation and drawing.
    fn pattern(
        &mut self,
        node: usize,
        opacity: f32,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Server, Error> {
        const PATTERNS: [Kind; 1] = [Kind::Pattern];
        let tree = self.tree;
        let chain = self.chain(node, &PATTERNS);
        let object = self.chained(&chain, Attr::PatternUnits, &PATTERNS) != Some("userSpaceOnUse");
        let object_content =
            self.chained(&chain, Attr::PatternContentUnits, &PATTERNS) == Some("objectBoundingBox");
        let pattern_transform = self
            .chained(&chain, Attr::PatternTransform, &PATTERNS)
            .and_then(units::transform)
            .unwrap_or(IDENTITY);
        let view_box = self
            .chained(&chain, Attr::ViewBox, &PATTERNS)
            .and_then(units::view_box);
        let ratio = self
            .chained(&chain, Attr::PreserveAspectRatio, &PATTERNS)
            .map(units::aspect_ratio)
            .unwrap_or_default();
        let get = |attr: Attr| {
            chain
                .iter()
                .find_map(|&n| length(&tree.nodes[n], attr))
                .unwrap_or(Length::ZERO)
        };
        let (x, y, w, h) = (
            get(Attr::X),
            get(Attr::Y),
            get(Attr::Width),
            get(Attr::Height),
        );
        let units = bbox_units(bbox);
        let rect = if object {
            let Some(m) = units else {
                return Ok(Server::Unusable);
            };
            [
                m[4] + x.fraction() * m[0],
                m[5] + y.fraction() * m[3],
                w.fraction() * m[0],
                h.fraction() * m[3],
            ]
        } else {
            [
                x.resolve(Axis::X, state.viewport),
                y.resolve(Axis::Y, state.viewport),
                w.resolve(Axis::X, state.viewport),
                h.resolve(Axis::Y, state.viewport),
            ]
        };
        let [tx, ty, tw, th] = rect;
        if !(tw > 0.0 && th > 0.0 && tw.is_finite() && th.is_finite()) {
            return Ok(Server::Nothing);
        }
        // The content's coordinate system, from the tile's corner.
        let content = match view_box {
            Some(b) => match units::fit(b, ratio, [0.0, 0.0, tw, th]) {
                Some(m) => m,
                None => return Ok(Server::Nothing),
            },
            None if object_content => match units {
                Some(m) => [m[0], 0.0, 0.0, m[3], 0.0, 0.0],
                None => return Ok(Server::Unusable),
            },
            None => IDENTITY,
        };
        let children_of = chain
            .iter()
            .copied()
            .find(|&n| !tree.nodes[n].children.is_empty());
        let Some(children_of) = children_of else {
            return Ok(Server::Nothing);
        };
        let m = multiply(&state.transform, &pattern_transform);
        let sx = m[0].hypot(m[1]);
        let sy = m[2].hypot(m[3]);
        let side = f64::from(MAX_SIDE);
        let iw = (tw * sx).ceil().clamp(1.0, side);
        let ih = (th * sy).ceil().clamp(1.0, side);
        if !(iw.is_finite() && ih.is_finite()) {
            return Ok(Server::Nothing);
        }
        if !self.enter(node)? {
            return Ok(Server::Nothing);
        }
        // Under a transform that only scales and moves, the tile's texels
        // are placed on the device grid: its content draws moved by the
        // fraction of a pixel its corner falls at, wrapped around the tile.
        let (corner_x, corner_y) = (m[0] * tx + m[2] * ty + m[4], m[1] * tx + m[3] * ty + m[5]);
        let aligned = m[1] == 0.0 && m[2] == 0.0 && m[0] > 0.0 && m[3] > 0.0;
        let (shift_x, shift_y) = if aligned {
            (
                (corner_x - corner_x.floor()) * iw / (m[0] * tw),
                (corner_y - corner_y.floor()) * ih / (m[3] * th),
            )
        } else {
            (0.0, 0.0)
        };
        let to_image = [iw / tw, 0.0, 0.0, ih / th, 0.0, 0.0];
        let viewport = match view_box {
            Some(b) => [b[2], b[3]],
            None => state.viewport,
        };
        let pattern_style = self.tree_style(children_of);
        let compiled = self.separately(|c| {
            if opacity < 1.0 {
                c.emit(Op::Push(Group {
                    opacity,
                    mode: Mode::SourceOver,
                    clip: None,
                    filter: None,
                }))?;
            }
            let xs: &[f64] = if shift_x > 0.0 { &[0.0, -1.0] } else { &[0.0] };
            let ys: &[f64] = if shift_y > 0.0 { &[0.0, -1.0] } else { &[0.0] };
            let wrapped = xs.len() * ys.len() > 1;
            for &wrap_y in ys {
                for &wrap_x in xs {
                    let (dx, dy) = (shift_x + wrap_x * iw, shift_y + wrap_y * ih);
                    let tile_state = State {
                        transform: multiply(
                            &[1.0, 0.0, 0.0, 1.0, dx, dy],
                            &multiply(&to_image, &content),
                        ),
                        viewport,
                    };
                    // Each copy is clipped to its tile; the copies cover
                    // disjoint pixel fractions, so they add.
                    if wrapped {
                        let tile =
                            super::render::rectangle([dx, dy, dx + iw, dy + ih], &IDENTITY).0;
                        c.emit(Op::Push(Group {
                            opacity: 1.0,
                            mode: Mode::Plus,
                            clip: Some(tile),
                            filter: None,
                        }))?;
                    }
                    c.children(children_of, &pattern_style, &tile_state)?;
                    if wrapped {
                        c.emit(Op::Pop)?;
                    }
                }
            }
            if opacity < 1.0 {
                c.emit(Op::Pop)?;
            }
            Ok(())
        });
        self.leave();
        let (ops, ()) = compiled?;
        let area = Raster {
            x: 0,
            y: 0,
            width: iw as u32,
            height: ih as u32,
        };
        let (image, work) = paint::execute_image(&ops, area, Space::Srgb, self.size, self.work)?;
        self.work = work;
        self.image_bytes += (image.width() as u64) * (image.height() as u64) * 4;
        if self.image_bytes > paint::MEMORY {
            return Err(Error::Paint(paint::Error::Memory));
        }
        let transform = if aligned {
            [
                m[0] * tw / iw,
                0.0,
                0.0,
                m[3] * th / ih,
                corner_x.floor(),
                corner_y.floor(),
            ]
        } else {
            multiply(&m, &[tw / iw, 0.0, 0.0, th / ih, tx, ty])
        };
        Ok(Server::Paint(paint::Paint::Image(ImagePaint {
            image: Arc::new(image),
            transform,
            extend: Extend::Repeat,
        })))
    }
}

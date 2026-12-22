//! Paints: solid colours and the paint servers, linear and radial
//! gradients and patterns (SVG 2, "Paint Servers").
//!
//! A server takes the attributes it lacks, a malformed one among them, and
//! its children when it has none, from the templates its `href` chain
//! names, the nearest first,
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
//! content's coordinate system's origin at the tile's corner, and repeats;
//! along an axis on which the part of its tiles the picture shows takes
//! fewer pixels, the image holds that part. The parts of several tiles it
//! may hold draw one by one, from the first one's compiled content unless
//! that draws an image cut to what the first shows.
//! Standalone SVG gradients interpolate unpremultiplied in sRGB-encoded
//! values; SVG-in-OpenType ones premultiplied, in the space their
//! `color-interpolation` selects.

use std::sync::Arc;

use super::render::{Compiler, State, bbox_units, map_rect};
use super::style::{self, Paint};
use super::tree::{Attr, Kind};
use super::units::{self, Axis, Length};
use super::{Error, MAX_REFERENCES};
use crate::paint::{
    self, Color, ColorLine, Extend, Group, IDENTITY, Image, ImagePaint, Interpolation, Linear,
    MAX_SIDE, Mode, Op, Radial, Space, Stop, multiply,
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

/// Whether a units attribute selects the object bounding box; `None` for
/// neither keyword. O(1).
fn in_box(value: &str) -> Option<bool> {
    match value {
        "objectBoundingBox" => Some(true),
        "userSpaceOnUse" => Some(false),
        _ => None,
    }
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

    /// The first value of `attr` that `read` accepts along `chain` among
    /// elements of `kinds`, a malformed one counting as absent. O(r × (a +
    /// l)) for values of l bytes.
    fn chained<T>(
        &self,
        chain: &[usize],
        attr: Attr,
        kinds: &[Kind],
        read: impl Fn(&str) -> Option<T>,
    ) -> Option<T> {
        chain
            .iter()
            .map(|&n| &self.tree.nodes[n])
            .filter(|n| kinds.contains(&n.kind))
            .find_map(|n| n.attribute(attr).and_then(&read))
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
        let object = self
            .chained(&chain, Attr::GradientUnits, &GRADIENTS, in_box)
            .unwrap_or(true);
        let gradient_transform = self
            .chained(
                &chain,
                Attr::GradientTransform,
                &GRADIENTS,
                units::transform,
            )
            .unwrap_or(IDENTITY);
        let extend = self
            .chained(&chain, Attr::SpreadMethod, &GRADIENTS, |v| match v {
                "pad" => Some(Extend::Pad),
                "reflect" => Some(Extend::Reflect),
                "repeat" => Some(Extend::Repeat),
                _ => None,
            })
            .unwrap_or(Extend::Pad);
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
        // The pipeline repeats a colour line from its first stop to its last;
        // a gradient repeats its whole vector, 0 to 1.
        if extend != Extend::Pad && stops.len() > 1 {
            let (first, end) = (stops[0], stops[stops.len() - 1]);
            if first.offset > 0.0 {
                stops.insert(
                    0,
                    Stop {
                        offset: 0.0,
                        ..first
                    },
                );
            }
            if end.offset < 1.0 {
                stops.push(Stop { offset: 1.0, ..end });
            }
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
        let resolve = |l: Length, axis: Axis| {
            if object {
                l.fraction()
            } else {
                l.resolve(axis, state.viewport)
            }
        };
        let given = |attr: Attr, axis: Axis| {
            self.chained(&chain, attr, &own, units::length)
                .map(|l| resolve(l, axis))
        };
        let value = |attr: Attr, axis: Axis, percent: f64| {
            given(attr, axis).unwrap_or_else(|| resolve(Length::percent(percent), axis))
        };
        let line = ColorLine {
            stops,
            extend,
            interpolation,
        };
        let last_color = line.stops[line.stops.len() - 1];
        if kind == Kind::LinearGradient {
            let p0 = [value(Attr::X1, Axis::X, 0.0), value(Attr::Y1, Axis::Y, 0.0)];
            let p1 = [
                value(Attr::X2, Axis::X, 100.0),
                value(Attr::Y2, Axis::Y, 0.0),
            ];
            if p0 == p1 {
                return solid(&last_color);
            }
            return Ok(Server::Paint(paint::Paint::Linear(Linear::two_point(
                p0, p1, line, transform,
            ))));
        }
        let cx = value(Attr::Cx, Axis::X, 50.0);
        let cy = value(Attr::Cy, Axis::Y, 50.0);
        let r = value(Attr::R, Axis::Other, 50.0);
        let fx = given(Attr::Fx, Axis::X).unwrap_or(cx);
        let fy = given(Attr::Fy, Axis::Y).unwrap_or(cy);
        let fr = value(Attr::Fr, Axis::Other, 0.0);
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
        let object = self
            .chained(&chain, Attr::PatternUnits, &PATTERNS, in_box)
            .unwrap_or(true);
        let object_content = self
            .chained(&chain, Attr::PatternContentUnits, &PATTERNS, in_box)
            .unwrap_or(false);
        let pattern_transform = self
            .chained(&chain, Attr::PatternTransform, &PATTERNS, units::transform)
            .unwrap_or(IDENTITY);
        let view_box = self.chained(&chain, Attr::ViewBox, &PATTERNS, units::view_box);
        let ratio = self
            .chained(
                &chain,
                Attr::PreserveAspectRatio,
                &PATTERNS,
                units::aspect_ratio,
            )
            .unwrap_or_default();
        let get = |attr: Attr| {
            self.chained(&chain, attr, &PATTERNS, units::length)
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
        if !((tw * sx).is_finite() && (th * sy).is_finite()) {
            return Ok(Server::Nothing);
        }
        // The tiles the picture shows, counted from this one's corner.
        let shown = self.area.zip(paint::invert(&m)).map(|(area, inverse)| {
            let [x0, y0, x1, y1] = map_rect(area, &inverse);
            [
                [(x0 - tx) / tw, (x1 - tx) / tw],
                [(y0 - ty) / th, (y1 - ty) / th],
            ]
        });
        let columns = Window::new(tw * sx, shown.map(|s| s[0]));
        let rows = Window::new(th * sy, shown.map(|s| s[1]));
        if !self.enter(node)? {
            return Ok(Server::Nothing);
        }
        let to_image = [columns.tile / tw, 0.0, 0.0, rows.tile / th, 0.0, 0.0];
        let viewport = match view_box {
            Some(b) => [b[2], b[3]],
            None => state.viewport,
        };
        let tile_state = State {
            transform: multiply(&to_image, &content),
            viewport,
        };
        let image = self.tiles(children_of, opacity, &tile_state, [&columns, &rows]);
        self.leave();
        let image = image?;
        self.cut |= columns.pixels < columns.tile || rows.pixels < rows.tile;
        let (sx, sy) = (tw / columns.tile, th / rows.tile);
        let x = tx + columns.before * tw + columns.start * sx;
        let y = ty + rows.before * th + rows.start * sy;
        Ok(Server::Paint(paint::Paint::Image(ImagePaint {
            image: Arc::new(image),
            transform: multiply(&m, &[sx, 0.0, 0.0, sy, x, y]),
            extend: Extend::Repeat,
        })))
    }

    /// The image of a pattern's tiles within the windows `columns` and
    /// `rows`, each the children of `node` drawn at `opacity` under
    /// `state` from its corner. It counts against the picture's memory
    /// before any of them draws. The ops of a whole tile, or of what one
    /// tile shows, draw all parts where they cover at most four times the
    /// parts' pixels. Past that the first part's do, unless they draw no
    /// other pixels ([`Compiler::cut`]) or the tile is so large that
    /// polygons, which reach 2²² pixels, may not reach every part from its
    /// corner: then each part has its own. O(the children's compilation, and
    /// drawing for each part, at most four, or both for each, and the
    /// image's pixels).
    fn tiles(
        &mut self,
        node: usize,
        opacity: f32,
        state: &State,
        [columns, rows]: [&Window; 2],
    ) -> Result<Image, Error> {
        let near = columns.tile.max(rows.tile) <= f64::from(1 << 21);
        let (width, height) = (columns.pixels as u32, rows.pixels as u32);
        let mut image = self.blank(width, height)?;
        let outer = self.drawn_bytes;
        // The ops that draw every part, once compiled.
        let mut shared = None;
        let ([left, right], [top, bottom]) = (columns.of_tile(), rows.of_tile());
        if near && (right - left) * (bottom - top) <= 4.0 * columns.pixels * rows.pixels {
            shared = Some(
                self.tile(node, opacity, state, [left, top, right, bottom])?
                    .0,
            );
        }
        for (y, [top, bottom]) in rows.tiles() {
            for (x, [left, right]) in columns.tiles() {
                // Where the tile's corner lies as it draws, and the part.
                let [cx, cy] = if near { [0.0; 2] } else { [x, y] };
                let [x0, y0] = [left - x + cx, top - y + cy];
                let (width, height) = (right - left, bottom - top);
                let (ops, cut) = match shared.take() {
                    Some(ops) => (ops, false),
                    None => {
                        // The last part's ops are gone, and their images.
                        self.drawn_bytes = outer;
                        let at = State {
                            transform: multiply(&[1.0, 0.0, 0.0, 1.0, cx, cy], &state.transform),
                            viewport: state.viewport,
                        };
                        self.tile(node, opacity, &at, [x0, y0, x0 + width, y0 + height])?
                    }
                };
                let area = Raster {
                    x: x0 as i32,
                    y: y0 as i32,
                    width: width as u32,
                    height: height as u32,
                };
                self.draw_ahead(&ops, area, image.rows_mut([left as usize, top as usize]))?;
                shared = (near && !cut).then_some(ops);
            }
        }
        self.drawn_bytes = outer;
        Ok(image)
    }

    /// The ops of the children of `node`, drawn at `opacity` under `state`
    /// over the pixels `area`, and whether they draw no others
    /// ([`Compiler::cut`]). O(the children's compilation).
    fn tile(
        &mut self,
        node: usize,
        opacity: f32,
        state: &State,
        area: [f64; 4],
    ) -> Result<(Vec<Op>, bool), Error> {
        let style = self.tree_style(node);
        let children = |c: &mut Self| {
            if opacity < 1.0 {
                c.emit(Op::Push(Group {
                    opacity,
                    mode: Mode::SourceOver,
                    clip: None,
                    filter: None,
                }))?;
            }
            c.children(node, &style, state)?;
            if opacity < 1.0 {
                c.emit(Op::Pop)?;
            }
            Ok(())
        };
        let ((ops, ()), cut) = self.within(Some(area), |c| c.separately(children))?;
        Ok((ops, cut))
    }
}

/// The pixels a pattern's image holds along one axis of the plane its
/// tiles fill: a whole tile, which repeats, or the part of the plane that
/// shows, where that takes fewer.
struct Window {
    /// The pixels a tile takes, whole, so that tiles meet between pixels.
    tile: f64,
    /// The tiles before the one the window is counted from.
    before: f64,
    /// The first pixel, from that tile's corner, and how many.
    start: f64,
    pixels: f64,
}

impl Window {
    /// The window of a tile that takes `size` pixels at the scale it draws
    /// at, of which the range `shown`, in tiles, shows, when known. A tile
    /// past [`MAX_SIDE`] of which more shows than fits, or past 2⁴⁰ pixels,
    /// whose own a double places to 2⁻¹², takes the pixels that fit. O(1).
    fn new(size: f64, shown: Option<[f64; 2]>) -> Window {
        let side = f64::from(MAX_SIDE);
        // Whole pixels that hold the tile but for less than a 256th of one,
        // to which polygons round: a size past a whole number by the
        // rounding of its arithmetic takes that number.
        let whole = (size - 1.0 / 256.0).ceil().max(1.0);
        if whole <= (1u64 << 40) as f64
            && let Some([from, to]) = shown
            && (0.0..1.0).contains(&(to - from))
        {
            // A pixel more on either side, which interpolation reads, and
            // the two its ends round to.
            let tile = if whole > side {
                whole.min(((side - 4.0) / (to - from)).floor())
            } else {
                whole
            };
            let before = from.floor();
            let start = ((from - before) * tile).floor() - 1.0;
            let pixels = ((to - before) * tile).ceil() + 1.0 - start;
            if pixels < tile {
                return Window {
                    tile,
                    before,
                    start,
                    pixels,
                };
            }
        }
        let tile = whole.min(side);
        Window {
            tile,
            before: 0.0,
            start: 0.0,
            pixels: tile,
        }
    }

    /// The pixels of a tile that hold every part of one in the window, from
    /// its corner: those of the only one, or all. O(1).
    fn of_tile(&self) -> [f64; 2] {
        let mut tiles = self.tiles();
        match (tiles.next(), tiles.next()) {
            (Some((at, [from, to])), None) => [from - at, to - at],
            _ => [0.0, self.tile],
        }
    }

    /// The pixel each tile in the window starts at, which may lie before
    /// the window, and the pixels of the window it takes. O(1), for at most
    /// two tiles.
    fn tiles(&self) -> impl Iterator<Item = (f64, [f64; 2])> {
        let first = (self.start / self.tile).floor() * self.tile - self.start;
        std::iter::successors(Some(first), |at| Some(at + self.tile))
            .take_while(|&at| at < self.pixels)
            .map(|at| (at, [at.max(0.0), (at + self.tile).min(self.pixels)]))
    }
}

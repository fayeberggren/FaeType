//! Paints: solid colours and the paint servers, linear and radial
//! gradients and patterns (SVG 2, "Paint Servers").
//!
//! A server takes the attributes it lacks, a malformed one among them, and
//! its children when it has none, from the templates its `href` chain
//! names, the nearest first, linear and radial gradients sharing
//! `gradientUnits`, `gradientTransform`, `spreadMethod`, and stops; the
//! chain is followed at most [`MAX_REFERENCES`] deep
//! and stops at a cycle. Stop offsets are clamped to 0 to 1 and to at least
//! the previous offset; no stops paint nothing and one paints its colour; a
//! linear gradient whose ends coincide, or a radial one of zero radius,
//! paints its last stop's colour. A radial gradient is the two-circle
//! gradient from the focal circle (`fx`, `fy`, `fr`) to the end circle, as
//! SVG 2 draws it. Object-bounding-box units on a box without width or
//! height paint nothing.
//!
//! A pattern's tile renders once per fill into an image at the device
//! resolution of its transform's scale, at most 4.096 pixels a side, or at
//! less where it does not fit the picture's limits, its content's
//! coordinate system's origin at the tile's corner, and repeats;
//! along an axis on which the part of its tiles the picture shows takes
//! fewer pixels, the image holds that part. The parts of several tiles it
//! may hold draw one by one, from the first one's compiled content unless
//! that draws an image cut to what the first shows.
//! Standalone SVG gradients interpolate unpremultiplied in sRGB-encoded
//! values; SVG-in-OpenType ones premultiplied, in the space their
//! `color-interpolation` selects.

use std::sync::Arc;

use super::element::{Kind, Pattern};
use super::path;
use super::render::{Compiler, SCALES, State, bbox_units, map_rect, region};
use super::style::Paint;
use super::tree::Tree;
use super::units::{self, Axis, Length};
use super::{Error, MAX_REFERENCES};
use crate::outline::Command;
use crate::paint::{
    self, Color, ColorLine, Drawing, Extend, Group, IDENTITY, Image, ImagePaint, Interpolation,
    Linear, MAX_SIDE, Mode, Op, Radial, Space, Stop, multiply,
};
use crate::raster::Raster;

/// What a paint server gives a fill.
enum Server {
    Paint(paint::Paint),
    /// It paints nothing.
    Nothing,
    /// The paint's fallback applies: the reference does not resolve, or its
    /// object-bounding-box units are on a box without width or height.
    Unusable,
}

/// The `href` chain of server `node`: itself, then each template of the same
/// sort, which `of` gives, at most [`MAX_REFERENCES`] long, ending at a
/// cycle. O(r²) for r ≤ 32 templates.
fn chain<'a, T>(
    tree: &'a Tree,
    node: usize,
    of: impl Fn(&'a Kind) -> Option<&'a T>,
) -> Vec<(usize, &'a T)> {
    let mut chain = Vec::new();
    let mut next = Some(node);
    while let Some(at) = next
        && chain.len() < MAX_REFERENCES
        && chain.iter().all(|&(node, _)| node != at)
        && let Some(server) = of(&tree.nodes[at].kind)
    {
        chain.push((at, server));
        next = tree.referenced(at);
    }
    chain
}

/// The first value `read` finds along `chain`. O(r) for r servers.
fn first<T, V>(chain: &[(usize, &T)], read: impl Fn(&T) -> Option<V>) -> Option<V> {
    chain.iter().find_map(|(_, server)| read(server))
}

impl Compiler<'_> {
    /// The paint `paint` resolves to, its alpha multiplied by `opacity`,
    /// for a shape of outline `commands` whose `color` is `current`, painted
    /// up to `reach` from it; `None` for no paint. O(1) for a colour, and O(c)
    /// for the c commands' bounding box and as for the gradient or the pattern
    /// for a server.
    pub fn paint(
        &mut self,
        paint: &Paint,
        opacity: f32,
        current: Color,
        commands: &[Command],
        reach: f64,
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
                let target = self.tree.target(*id);
                let bbox = path::bounds(commands, |p| p);
                let server = match target.map(|t| (t, &self.tree.nodes[t].kind)) {
                    Some((_, Kind::Pattern(_))) if self.leave_out("pattern") => Server::Nothing,
                    Some((node, Kind::Pattern(_))) => {
                        // Its tiles draw where the shape does alone.
                        let area = self.area;
                        if reach.is_finite()
                            && let Some([x0, y0, x1, y1]) = bbox
                        {
                            let painted = [x0 - reach, y0 - reach, x1 + reach, y1 + reach];
                            let [x0, y0, x1, y1] = map_rect(painted, &state.transform);
                            if [x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
                                let [left, top, right, bottom] =
                                    area.unwrap_or([f64::MIN, f64::MIN, f64::MAX, f64::MAX]);
                                self.area = Some([
                                    x0.floor().max(left),
                                    y0.floor().max(top),
                                    x1.ceil().min(right),
                                    y1.ceil().min(bottom),
                                ]);
                            }
                        }
                        let server = self.pattern(node, opacity, bbox, state);
                        self.area = area;
                        server?
                    }
                    Some((node, Kind::Gradient(_))) => self.gradient(node, opacity, bbox, state)?,
                    _ => Server::Unusable,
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

    /// The gradient `node`. O(r² + c) expected for r ≤ 32 templates and the
    /// c children read for stops, each counted as drawn, and as for the
    /// [`Self::tree_style`] of each template.
    fn gradient(
        &mut self,
        node: usize,
        opacity: f32,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Server, Error> {
        let tree = self.tree;
        let chain = chain(tree, node, |kind| match kind {
            Kind::Gradient(gradient) => Some(&**gradient),
            _ => None,
        });
        let object = first(&chain, |g| g.in_box).unwrap_or(true);
        let gradient_transform = first(&chain, |g| g.transform).unwrap_or(IDENTITY);
        let extend = first(&chain, |g| g.spread).unwrap_or(Extend::Pad);
        // The stops of the first server of the chain that has any.
        let mut stops: Vec<Stop> = Vec::new();
        for &(server, _) in &chain {
            let style = self.tree_style(server);
            for child in tree.children(server) {
                self.count_elements(1)?;
                let c = &tree.nodes[child];
                let Kind::Stop(offset) = c.kind else {
                    continue;
                };
                let last = stops.last().map_or(0.0, |stop| stop.offset);
                let stop_style = style.child(&c.style, self.context);
                let mut color = stop_style
                    .stop_color
                    .resolve(stop_style.color, self.context);
                color[3] *= stop_style.stop_opacity * opacity;
                stops.push(Stop {
                    offset: offset.max(last),
                    color,
                });
            }
            if !stops.is_empty() {
                break;
            }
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
        self.charge(size_of::<Stop>() * stops.len())?;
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
        // A gradient's lengths come from those of its own sort alone.
        let radial = chain[0].1.radial;
        let given = |index: usize, axis: Axis| {
            first(&chain, |g| g.lengths[index].filter(|_| g.radial == radial))
                .map(|l| resolve(l, axis))
        };
        let value = |index: usize, axis: Axis, percent: f64| {
            given(index, axis).unwrap_or_else(|| resolve(Length::percent(percent), axis))
        };
        let line = ColorLine {
            stops,
            extend,
            interpolation,
        };
        let last_color = line.stops[line.stops.len() - 1];
        if !radial {
            let p0 = [value(0, Axis::X, 0.0), value(1, Axis::Y, 0.0)];
            let p1 = [value(2, Axis::X, 100.0), value(3, Axis::Y, 0.0)];
            if p0 == p1 {
                return solid(&last_color);
            }
            return Ok(Server::Paint(paint::Paint::Linear(Linear::two_point(
                p0, p1, line, transform,
            ))));
        }
        let cx = value(0, Axis::X, 50.0);
        let cy = value(1, Axis::Y, 50.0);
        let r = value(2, Axis::Other, 50.0);
        let fx = given(3, Axis::X).unwrap_or(cx);
        let fy = given(4, Axis::Y).unwrap_or(cy);
        let fr = value(5, Axis::Other, 0.0);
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

    /// The pattern `node`, its tile drawn at `opacity`. O(r²) for r ≤ 32
    /// templates, plus the tile's compilation and drawing.
    fn pattern(
        &mut self,
        node: usize,
        opacity: f32,
        bbox: Option<[f64; 4]>,
        state: &State,
    ) -> Result<Server, Error> {
        let tree = self.tree;
        let chain = chain(tree, node, |kind| match kind {
            Kind::Pattern(pattern) => Some(&**pattern),
            _ => None,
        });
        let object = first(&chain, |p| p.in_box).unwrap_or(true);
        let object_content = first(&chain, |p| p.content_in_box).unwrap_or(false);
        let pattern_transform = first(&chain, |p| p.transform).unwrap_or(IDENTITY);
        let view_box = first(&chain, |p| p.view_box);
        let ratio = first(&chain, |p| p.ratio).unwrap_or_default();
        let sides = std::array::from_fn(|i| {
            first(&chain, |p: &Pattern| p.sides[i]).unwrap_or(Length::ZERO)
        });
        let units = bbox_units(bbox);
        if object && units.is_none() {
            return Ok(Server::Unusable);
        }
        let rect = region(sides, units.filter(|_| object), state.viewport);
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
        let mut chain = chain.iter().map(|&(n, _)| n);
        let Some(children_of) = chain.find(|&n| tree.children(n).next().is_some()) else {
            return Ok(Server::Nothing);
        };
        let m = multiply(&state.transform, &pattern_transform);
        let sx = m[0].hypot(m[1]);
        let sy = m[2].hypot(m[3]);
        if !((tw * sx).is_finite() && (th * sy).is_finite()) {
            return Ok(Server::Nothing);
        }
        if let Some([x0, y0, x1, y1]) = self.area
            && !(x0 < x1 && y0 < y1)
        {
            self.cut = true;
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
        if !self.enter(node)? {
            return Ok(Server::Nothing);
        }
        let viewport = match view_box {
            Some(b) => [b[2], b[3]],
            None => state.viewport,
        };
        let [px, py] = state.picture_lengths(&m);
        let fitting = SCALES.into_iter().find_map(|scale| {
            let columns = Window::new(tw * sx * scale, shown.map(|s| s[0]));
            let rows = Window::new(th * sy * scale, shown.map(|s| s[1]));
            let fits = self.fits(scale, columns.pixels, rows.pixels);
            fits.then_some((scale, columns, rows))
        });
        let Some((scale, columns, rows)) = fitting else {
            self.leave();
            return Ok(Server::Nothing);
        };
        let to_image = [columns.tile / tw, 0.0, 0.0, rows.tile / th, 0.0, 0.0];
        let tile_state = State {
            transform: multiply(&to_image, &content),
            viewport,
            scale: [
                sx / px * scale * columns.scale,
                sy / py * scale * rows.scale,
            ],
        };
        let image = self.tiles(children_of, opacity, &tile_state, [&columns, &rows])?;
        self.leave();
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
    /// `state` from its corner. The ops of a whole tile, or of what one
    /// tile shows, draw all parts where they cover at most four times the
    /// parts' pixels. Past that the first part's do, unless they draw no
    /// other pixels ([`Compiler::cut`]) or the tile is so large that
    /// polygons, which reach 2²¹ pixels, may not reach every part from its
    /// corner: then each part has its own. O(the children's compilation, for
    /// each of at most four parts).
    fn tiles(
        &mut self,
        node: usize,
        opacity: f32,
        state: &State,
        [columns, rows]: [&Window; 2],
    ) -> Result<Image, Error> {
        let near = columns.tile.max(rows.tile) <= f64::from(1 << 20);
        let ([left, right], [top, bottom]) = (columns.of_tile(), rows.of_tile());
        // Whether the last ops draw every part that follows.
        let mut shared =
            near && (right - left) * (bottom - top) <= 4.0 * columns.pixels * rows.pixels;
        let mut drawings = Vec::new();
        if shared {
            let (ops, _) = self.tile(node, opacity, state, [left, top, right, bottom], false)?;
            let parts = Vec::new();
            drawings.push(Drawing { ops, parts });
        }
        let several = [columns, rows].map(|w| w.tiles().nth(1).is_some());
        let parted = near && several != [false; 2];
        for (y, [top, bottom]) in rows.tiles() {
            for (x, [left, right]) in columns.tiles() {
                // Where the tile's corner lies as it draws, and the part.
                let [cx, cy] = if near { [0.0; 2] } else { [x, y] };
                let [x0, y0] = [left - x + cx, top - y + cy];
                let (width, height) = (right - left, bottom - top);
                if !shared {
                    let at = State {
                        transform: multiply(&[1.0, 0.0, 0.0, 1.0, cx, cy], &state.transform),
                        ..*state
                    };
                    let area = [x0, y0, x0 + width, y0 + height];
                    let (ops, cut) = self.tile(node, opacity, &at, area, parted)?;
                    let parts = Vec::new();
                    drawings.push(Drawing { ops, parts });
                    shared = near && !cut;
                }
                let area = Raster {
                    x: x0 as i32,
                    y: y0 as i32,
                    width: width as u32,
                    height: height as u32,
                };
                let last = drawings.last_mut().expect("the ops of this part");
                last.parts.push((area, [left, top].map(|v| v as u32)));
            }
        }
        let [width, height] = [columns, rows].map(|window| window.pixels as u32);
        Ok(Image::drawn(width, height, drawings))
    }

    /// The ops of the children of `node`, drawn at `opacity` under `state`
    /// over the pixels `area`, and over other parts of the tile if `parted`
    /// ([`Compiler::parted`]), and whether they draw no other pixels
    /// ([`Compiler::cut`]). O(the children's compilation).
    fn tile(
        &mut self,
        node: usize,
        opacity: f32,
        state: &State,
        area: [f64; 4],
        parted: bool,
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
        let outer = self.narrow(Some(area), parted);
        let (ops, ()) = self.separately(children)?;
        Ok((ops, self.widen(outer)))
    }
}

/// The pixels a pattern's image holds along one axis of the plane its
/// tiles fill: a whole tile, which repeats, or the part of the plane that
/// shows, where that takes fewer.
struct Window {
    /// The pixels a tile takes, whole, so that tiles meet between pixels,
    /// and how many that is for each it would take whatever fits.
    tile: f64,
    scale: f64,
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
                    scale: tile / whole,
                    before,
                    start,
                    pixels,
                };
            }
        }
        let tile = whole.min(side);
        Window {
            tile,
            scale: tile / whole,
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

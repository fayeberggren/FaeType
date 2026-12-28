//! Drawing a [`Plan`]: its steps run over one band of its part's rows at a
//! time, so its layers hold a band's pixels at most, but over all of them at
//! once where a filter reads others or its images take turns.

use super::blend::Mode;
use super::canvas::{Canvas, Layer};
use super::gradient::{Shade, Shader, Solid};
use super::pixels::{Block, CLEAR, LANES, lanes, weights};
use super::plan::{Plan, Step};
use super::tiles::{Brush, Coverage, Covers, Drawn, Pixels, Place, Tile, Tiles};
use super::{BAND, Bounds, Error, Images, MaskKind, Pixel, Shape, Space, fraction};
use crate::raster::cells::Rasterizer;
use crate::simd::Kernel;

/// What the steps of a plan draw with.
struct Drawing<'a> {
    space: Space,
    /// Over the band's rows; without a limit, as the plan counted it.
    canvas: Canvas<'a>,
    rasterizer: Rasterizer,
    /// The coverage of the shape rasterised last.
    cover: Coverage,
    images: &'a mut Images,
    /// The bytes that encoded images may take, decoded.
    room: u64,
}

/// Takes a band of a picture's pixels.
pub(super) type Emit<'a> = dyn FnMut(&mut Tiles) + 'a;

/// Draws `plan` in `space`, its encoded images decoded into `images`, and
/// gives `emit` each of its bands, top to bottom. O(n + b) for its n steps and
/// b bands, and for each band O(s + covered pixels × s) for the s steps that
/// reach it, and what decoding the images takes ([`Images::pixels`]).
pub(super) fn draw(
    plan: &Plan,
    space: Space,
    images: &mut Images,
    emit: &mut Emit,
) -> Result<(), Error> {
    images.keep(plan.room);
    let mut drawing = Drawing {
        space,
        canvas: Canvas {
            layers: vec![Layer::default()],
            draws: true,
            ..Canvas::unlimited()
        },
        rasterizer: Rasterizer::default(),
        cover: Coverage::default(),
        images,
        room: plan.room,
    };
    let (part, steps) = (plan.part, &plan.steps);
    // The steps that start with each band, as lists in their order: each
    // band's first, and the one after each.
    let mut first = vec![usize::MAX; part.height().div_ceil(plan.height)];
    let mut next = vec![usize::MAX; steps.len()];
    for (at, step) in steps.iter().enumerate().rev() {
        let above = (step.region().y0 - part.y0).max(0) as usize;
        next[at] = std::mem::replace(&mut first[above / plan.height], at);
    }
    let mut reaching: Vec<usize> = Vec::new();
    for (band, mut at) in part.bands(plan.height).zip(first) {
        reaching.retain(|&at| steps[at].region().y1 > band.y0);
        while at != usize::MAX {
            reaching.push(at);
            at = next[at];
        }
        // Merges the two, each in order.
        reaching.sort();
        drawing.canvas.layers[0].tiles.reset(band);
        // A filter also reads pixels past the picture's.
        let whole = plan.height > BAND;
        let reach = if whole { Bounds::ALL } else { band };
        for &at in &reaching {
            drawing.step(&steps[at], reach)?;
        }
        emit(&mut drawing.canvas.layers[0].tiles);
    }
    Ok(())
}

impl<'a> Drawing<'a> {
    /// Runs `step` over the rows of `band`. O(p log s) for the p pixels it
    /// covers and s gradient stops, plus its coverage and its filter.
    fn step(&mut self, step: &'a Step, band: Bounds) -> Result<(), Error> {
        match step {
            Step::Fill {
                region,
                shape,
                shader,
            } => {
                self.cover(*shape, region.intersect(&band));
                let pixels = match shader {
                    Shader::Image(texture) => self.images.pixels(&texture.image, self.room),
                    _ => Some(&[][..]),
                };
                let Some(pixels) = pixels else {
                    return Ok(());
                };
                let onto = self.canvas.top()?;
                match shader {
                    Shader::Solid(color) => onto.draw(Solid::new(*color), &self.cover),
                    Shader::Gradient(gradient) => onto.draw(Shade::new(gradient), &self.cover),
                    Shader::Image(texture) => onto.draw(texture.brush(pixels), &self.cover),
                }
            }
            Step::Layer { window, .. } => self.canvas.open(window.intersect(&band)),
            Step::Composite(composite) => {
                let mut mask = composite.mask.map(|kind| (kind, self.canvas.close()));
                let mut content = self.canvas.close();
                if let Some(filter) = &composite.group.filter {
                    content =
                        self.canvas
                            .run_filter(filter, &composite.spans, content, self.space)?;
                }
                let mut region = composite.region.intersect(&band);
                if composite.group.mode == Mode::SourceOver {
                    // Nothing past the content changes nothing.
                    region = region.intersect(&content.window());
                } else if region != region.intersect(&content.window()) {
                    content.crop();
                }
                self.cover(composite.clip, region);
                let blend = Blend {
                    mode: composite.group.mode,
                    opacity: fraction(composite.group.opacity),
                    content: &mut content,
                    mask: mask.as_mut().map(|(kind, mask)| (*kind, mask)),
                };
                self.canvas.top()?.draw(blend, &self.cover);
                let mask = mask.map_or(0, |(_, mask)| mask.bytes());
                self.canvas.release(content.bytes() + mask);
            }
        }
        Ok(())
    }

    /// Makes `cover` hold what `shape` covers of the pixels `region`, or all
    /// of them without one. O(p) for the p pixels of `region`, and as for
    /// [`Rasterizer::fill`].
    fn cover(&mut self, shape: Option<&Shape>, region: Bounds) {
        let Some(shape) = shape else {
            self.cover.whole(region);
            return;
        };
        self.cover.reset(region);
        if !region.is_empty() {
            let (out, stride) = self.cover.shape();
            let kernel = Kernel::chosen();
            (self.rasterizer).fill(kernel, shape, &region.raster(), out, stride);
        }
    }
}

/// What composites a group's content under its mode, opacity, and mask.
struct Blend<'a, 'b> {
    mode: Mode,
    opacity: f32,
    content: &'a mut Tiles<'b>,
    mask: Option<(MaskKind, &'a mut Tiles<'b>)>,
}

impl<'b> Brush<'b> for Blend<'_, 'b> {
    #[inline(always)]
    fn tile(&mut self, place: Place, below: Option<Tile<'b>>) -> Drawn<'b> {
        if self.mode != Mode::SourceOver {
            return Drawn::Pixels;
        }
        let content = self.content.tile(place);
        if content.is_clear() {
            return Drawn::Nothing;
        }
        let Some(below) = below else {
            return Drawn::Pixels;
        };
        let opaque = match content {
            Tile::One([.., a]) => a == 1.0,
            Tile::Shade(gradient) => gradient.is_opaque(),
            Tile::Held(_) => return Drawn::Pixels,
        };
        let mut effect = 1.0;
        if let Some((kind, mask)) = &self.mask {
            let Tile::One(mask) = mask.tile(place) else {
                return Drawn::Pixels;
            };
            effect = kind.of(mask);
        }
        effect *= self.opacity;
        if effect == 1.0 && (opaque || below.is_clear()) {
            return Drawn::Tile(content);
        }
        if let (Tile::One(color), Tile::One(below)) = (content, below) {
            let mut below = Block::splat(below);
            below.over(&Block::splat(color), &[effect; LANES]);
            return Drawn::Tile(Tile::One(below.get(0)));
        }
        Drawn::Pixels
    }

    #[inline(always)]
    fn pixels(&mut self, place: Place, covers: &Covers, onto: &mut Pixels) {
        let over = self.mode == Mode::SourceOver;
        let mut color = [CLEAR; 2];
        let (color, white) = color.split_at_mut(1);
        let content = self.content.read(place, &mut color[0]);
        let mask = match &mut self.mask {
            Some((kind, mask)) => Some((*kind, mask.read(place, &mut white[0]))),
            None => None,
        };
        if over && mask.is_none() && self.opacity == 1.0 {
            for i in 0..covers.len() {
                let source = &content[i & (content.len() - 1)];
                if covers[i] != [0; LANES] && !source.is_clear() {
                    onto[i].cover(source, &covers[i]);
                }
            }
            return;
        }
        for i in 0..covers.len() {
            let source = &content[i & (content.len() - 1)];
            if covers[i] == [0; LANES] || over && source.is_clear() {
                continue;
            }
            let mut effect = weights(&covers[i]);
            if let Some((kind, mask)) = &mask {
                let mask = &mask[i & (mask.len() - 1)];
                let mask = kind.of_block(mask);
                effect = lanes(|i| effect[i] * mask[i]);
            }
            if over {
                onto[i].over(source, &lanes(|i| effect[i] * self.opacity));
            } else {
                let source = Block::of(|c| lanes(|i| source.0[c][i] * self.opacity));
                onto[i].composite(self.mode, source, &effect);
            }
        }
    }
}

impl MaskKind {
    /// The value of a mask's pixel, on 0 to 1. O(1).
    #[inline(always)]
    fn of(self, pixel: Pixel) -> f32 {
        self.of_block(&Block::splat(pixel))[0]
    }

    /// The values of a mask's eight pixels, on 0 to 1. O(1).
    #[inline(always)]
    fn of_block(self, Block([r, g, b, a]): &Block) -> [f32; LANES] {
        let values = match self {
            MaskKind::Alpha => *a,
            MaskKind::Luminance => lanes(|i| 0.2125 * r[i] + 0.7154 * g[i] + 0.0721 * b[i]),
        };
        lanes(|i| fraction(values[i]))
    }
}

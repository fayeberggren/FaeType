//! Drawing a [`Plan`]: its steps run over one band of its part's rows at a
//! time, so its layers hold a band's pixels at most, but over all of them at
//! once where a filter reads others.

use super::blend::Mode;
use super::canvas::{Canvas, Layer};
use super::gradient::Shader;
use super::pixels::{self, Block, Cover, LANES, Plane};
use super::plan::{self, Coverage, Plan, Step};
use super::{BAND, Bounds, Error, MaskKind, Pixel, Space, fraction};
use crate::raster::{CpuRasterizer, Line, SUPERSAMPLE, UNIT};
use crate::simd::{Kernel, Task};

/// What the steps of a plan draw with.
struct Drawing<'a> {
    space: Space,
    /// Over the band's rows; without a limit, as the plan counted it.
    canvas: Canvas,
    rasterizer: CpuRasterizer,
    /// The plan's lines.
    lines: &'a mut Vec<Line>,
    /// The coverage of the shape rasterised last.
    cover: Plane<Cover>,
}

/// Takes a band of a picture's pixels.
pub(super) type Emit<'a> = dyn FnMut(&Plane<Block>) + 'a;

/// Draws `plan` in `space` and gives `emit` each of its bands, top to
/// bottom. O(n + b) for its n steps and b bands, and for each band O(s +
/// covered pixels × s) for the s steps that reach it.
pub(super) fn draw(plan: &mut Plan, space: Space, emit: &mut Emit) -> Result<(), Error> {
    let mut drawing = Drawing {
        space,
        canvas: Canvas {
            layers: vec![Layer::default()],
            limit: u64::MAX,
            draws: true,
            ..Canvas::default()
        },
        rasterizer: CpuRasterizer::default(),
        lines: &mut plan.lines,
        cover: Plane::default(),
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
        drawing.canvas.layers[0].plane.reset(band);
        // A filter also reads pixels past the picture's.
        let whole = plan.height > BAND;
        let reach = if whole { Bounds::ALL } else { band };
        for &at in &reaching {
            drawing.step(&steps[at], reach)?;
        }
        emit(&drawing.canvas.layers[0].plane);
    }
    Ok(())
}

impl Drawing<'_> {
    /// Runs `step` over the rows of `band`. O(p log s) for the p pixels it
    /// covers and s gradient stops, plus its coverage and its filter.
    fn step(&mut self, step: &Step, band: Bounds) -> Result<(), Error> {
        match step {
            Step::Fill {
                region,
                coverage,
                shader,
            } => {
                let region = region.intersect(&band);
                self.cover(coverage.as_ref(), region);
                Kernel::chosen().run(Fill {
                    shader,
                    region,
                    cover: &self.cover,
                    plane: self.canvas.top()?,
                });
            }
            Step::Layer { window, .. } => self.canvas.open(window.intersect(&band)),
            Step::Composite(composite) => {
                let mask = composite.mask.map(|kind| (kind, self.canvas.close()));
                let mut content = self.canvas.close();
                if let Some(filter) = &composite.group.filter {
                    let (spans, frame) = (&composite.spans, composite.frame);
                    content = self
                        .canvas
                        .run_filter(filter, spans, content, frame, self.space)?;
                }
                let region = composite.region.intersect(&band);
                self.cover(composite.clip.as_ref(), region);
                Kernel::chosen().run(Blend {
                    mode: composite.group.mode,
                    opacity: fraction(composite.group.opacity),
                    region,
                    content: &content,
                    mask: mask.as_ref().map(|(kind, mask)| (*kind, mask)),
                    cover: &self.cover,
                    plane: self.canvas.top()?,
                });
                let mask = mask.map_or(0, |(_, mask)| mask.bytes());
                self.canvas.release(content.bytes() + mask);
            }
        }
        Ok(())
    }

    /// Makes `cover` hold what `coverage` covers of the pixels `region`, or
    /// all of them without one, and 0 for the others of their blocks. O(p)
    /// for the p pixels of `region`, and as for [`Self::rasterize`].
    fn cover(&mut self, coverage: Option<&Coverage>, region: Bounds) {
        match coverage {
            Some(coverage) => self.rasterize(coverage, region),
            None => self.cover.reset(region),
        }
        let sides = pixels::sides(&region);
        for y in region.y0..region.y1 {
            let row = self.cover.span_mut(y, &region);
            if coverage.is_none() {
                row.fill([255; LANES]);
            }
            for (at, side) in [0, row.len() - 1].into_iter().zip(sides) {
                row[at] = std::array::from_fn(|i| row[at][i] & side[i]);
            }
        }
    }

    /// Rasterises `coverage` over the rows of `region` into `cover`, at most
    /// [`BAND`] at a time, which [`MAX_SIDE`](super::MAX_SIDE) pixels
    /// supersampled fit the rasteriser's scratch in. O(n + l b + c + p) for
    /// its n points and l lines, b bands of rows, c cells crossed, and p
    /// pixels.
    fn rasterize(&mut self, coverage: &Coverage, region: Bounds) {
        let (shape, bounds) = (coverage.shape, coverage.bounds);
        let lines = match &coverage.lines {
            Some(lines) => &self.lines[lines.clone()],
            None => {
                self.lines.clear();
                plan::lines(shape, bounds, u64::MAX, self.lines);
                &self.lines[..]
            }
        };
        let rows = Bounds {
            y0: region.y0,
            y1: region.y1,
            ..bounds
        };
        self.cover.reset(rows);
        let factor = if shape.supersample {
            SUPERSAMPLE as i32
        } else {
            1
        };
        let skip = bounds.x0.rem_euclid(LANES as i32) as usize;
        let stride = pixels::blocks(&bounds).len() * LANES;
        let cover = self.cover.values_mut().as_flattened_mut();
        for band in rows.bands(BAND) {
            self.rasterizer.fill(
                bounds.width() as u32,
                band.height() as u32,
                shape.rule,
                shape.supersample,
                0,
                lines,
                [0, (band.y0 - bounds.y0) * UNIT * factor],
                &mut cover[(band.y0 - rows.y0) as usize * stride + skip..],
                stride,
            );
        }
    }
}

/// Composites what `shader` gives of the pixels `region` onto `plane`,
/// source-over, limited by `cover`. O(p log s) for its p pixels and s
/// gradient stops.
struct Fill<'a> {
    shader: &'a Shader,
    region: Bounds,
    cover: &'a Plane<Cover>,
    plane: &'a mut Plane<Block>,
}

impl Task for Fill<'_> {
    #[inline(always)]
    fn run(self) {
        let region = &self.region;
        let first = pixels::blocks(region).start;
        for y in region.y0..region.y1 {
            let row = self.plane.span_mut(y, region);
            self.shader.fill(row, self.cover.span(y, region), first, y);
        }
    }
}

/// Composites the pixels `region` of `content` onto `plane` under `mode`
/// and `opacity`, limited by `cover` and the mask. O(p) for its p pixels.
struct Blend<'a> {
    mode: Mode,
    opacity: f32,
    region: Bounds,
    content: &'a Plane<Block>,
    mask: Option<(MaskKind, &'a Plane<Block>)>,
    cover: &'a Plane<Cover>,
    plane: &'a mut Plane<Block>,
}

impl Task for Blend<'_> {
    #[inline(always)]
    fn run(self) {
        let region = &self.region;
        let first = pixels::blocks(region).start;
        for y in region.y0..region.y1 {
            let content = self.content.row(y);
            let mask = self.mask.map(|(kind, mask)| (kind, mask.row(y)));
            let row = (first..).zip(self.plane.span_mut(y, region));
            for ((at, block), cover) in row.zip(self.cover.span(y, region)) {
                if *cover == [0; LANES] {
                    continue;
                }
                let mut effect = cover.map(|cover| f32::from(cover) / 255.0);
                if let Some((kind, mask)) = &mask {
                    let mask = mask.block(at);
                    for (i, effect) in effect.iter_mut().enumerate() {
                        *effect *= kind.of(mask.get(i));
                    }
                }
                let source = content.block(at).map(|c| c.map(|v| v * self.opacity));
                block.composite(self.mode, source, &effect);
            }
        }
    }
}

impl MaskKind {
    /// The value of a mask's pixel, on 0 to 1. O(1).
    #[inline(always)]
    fn of(self, [r, g, b, a]: Pixel) -> f32 {
        fraction(match self {
            MaskKind::Alpha => a,
            MaskKind::Luminance => 0.2125 * r + 0.7154 * g + 0.0721 * b,
        })
    }
}

//! Direct streaming painting onto a bounded small canvas (`<= 160 × 160`).
//!
//! Avoids accumulating `Vec<Op>`, cloning `Shape`s, and building `Plan` when
//! the target raster area is known upfront and fits in a small surface. Tiny
//! surfaces (`<= 32 × 32`) render directly into an L1d-resident stack
//! [`SmallCanvas`] without `Coverage` or `Tiles`, promoting to `Tiles<'static>`
//! only when a group, image, filter, or mask requires it.

use std::sync::Arc;

use super::draw::{Blend, PaintScratch, draw_onto};
use super::fused::{SMALL_MAX, SmallCanvas};
use super::gradient::{FastPaint, Gradient, Shader, Solid, StreamShade, premultiply};
use super::pixels::{CLEAR, Form, LANES, worked};
use super::tiles::{COLUMNS, Coverage, ROWS, Tiles};
use super::{
    BAND, Bounds, Error, Images, MAX_DEPTH, Mode, Op, Paint, Picture, PlanLimits, Planned, Shape,
    Space, WIDEST, Work, fraction, max_image,
};
use crate::raster::Raster;
use crate::raster::edges::Drawer;
use crate::simd::Kernel;

/// Maximum side for direct streaming onto a single surface without banding.
const MAX_STREAM_SIDE: u32 = 160;

/// Pixel operations counted for reading an op (matches `plan::READING`).
const READING: u64 = 32;

/// Pixel operations counted per gradient stop (matches `plan::STOP`).
const STOP: u64 = 8;

/// Maximum height a shape may rasterise in (matches `plan::TALLEST`).
const TALLEST: usize = 1 << 20;

/// Backing scratch storage: owned inline on the stack for standalone SVG
/// renders (avoiding an extra heap allocation), or borrowed from `Scratch`
/// across repeated COLR glyph renders.
#[allow(clippy::large_enum_variant)]
enum Storage<'s> {
    Owned {
        drawer: Drawer,
        scratch: PaintScratch,
    },
    Borrowed {
        drawer: &'s mut Drawer,
        scratch: &'s mut PaintScratch,
    },
}

impl Storage<'_> {
    #[inline(always)]
    fn parts(&mut self) -> (&mut Drawer, &mut PaintScratch) {
        match self {
            Storage::Owned { drawer, scratch } => (drawer, scratch),
            Storage::Borrowed { drawer, scratch } => (drawer, scratch),
        }
    }
}

/// Root canvas representation for streaming draws. `Small` stays unboxed so
/// `<= 32 × 32` renders allocate zero heap for the pixel surface.
#[allow(clippy::large_enum_variant)]
enum Canvas {
    /// Stack-resident `<= 32 × 32` zero-`Tiles`, zero-mask canvas.
    Small(SmallCanvas),
    /// Full-window tile surface (supports `Tile::One`, groups, images, filters).
    Tiled(Tiles<'static>),
}

/// One open streaming compositing group on [`Stream::layers`].
struct Layer {
    tiles: Tiles<'static>,
    window: Bounds,
    painted: Bounds,
    opacity: f32,
    mode: Mode,
    clip: Option<Shape>,
    mask: Option<(super::MaskKind, Vec<Op>)>,
}

/// Direct streaming painter for bounded pictures (`<= 160 × 160`).
pub(crate) struct Stream<'s> {
    window: Bounds,
    painted: Bounds,
    space: Space,
    size: f32,
    images: Images,
    /// Strong references keeping `self.images.drawn` raw-pointer keys valid for
    /// the lifetime of this stream (cleared on drop).
    drawn_arcs: Vec<Arc<super::Image>>,
    /// Cumulative bytes of drawn images retained in `self.images.drawn`.
    drawn_bytes: u64,
    storage: Storage<'s>,
    canvas: Canvas,
    layers: Vec<Layer>,
    spare: Vec<Tiles<'static>>,
}

impl<'s> Stream<'s> {
    /// Whether `area` is non-empty and small enough to stream directly without
    /// banding. O(1).
    #[inline(always)]
    pub(crate) fn can_stream(area: Raster) -> bool {
        area.width > 0
            && area.height > 0
            && area.width <= MAX_STREAM_SIDE
            && area.height <= MAX_STREAM_SIDE
    }

    /// Creates a standalone streaming painter for `area` (used by SVG). O(t)
    /// for t tiles if tiled, O(1) if `<= 32 × 32`.
    pub(crate) fn new(area: Raster, space: Space, size: f32, images: Images) -> Stream<'static> {
        let window = Bounds::of(area);
        let canvas = if window.width() <= SMALL_MAX && window.height() <= SMALL_MAX {
            Canvas::Small(SmallCanvas::new(window.width().div_ceil(LANES)))
        } else {
            let mut tiles = Tiles::default();
            tiles.reset(window);
            Canvas::Tiled(tiles)
        };
        Stream {
            window,
            painted: Bounds::EMPTY,
            space,
            size,
            images,
            drawn_arcs: Vec::new(),
            drawn_bytes: 0,
            storage: Storage::Owned {
                drawer: Drawer::default(),
                scratch: PaintScratch::default(),
            },
            canvas,
            layers: Vec::new(),
            spare: Vec::new(),
        }
    }

    /// Creates a streaming painter reusing `drawer` and `scratch` across
    /// renders (used by COLR). O(t) for t tiles if tiled, O(1) if `<= 32 × 32`.
    pub(crate) fn with_scratch(
        area: Raster,
        space: Space,
        size: f32,
        drawer: &'s mut Drawer,
        scratch: &'s mut PaintScratch,
    ) -> Stream<'s> {
        let window = Bounds::of(area);
        let canvas = if window.width() <= SMALL_MAX && window.height() <= SMALL_MAX {
            Canvas::Small(SmallCanvas::new(window.width().div_ceil(LANES)))
        } else {
            let mut tiles = Tiles::from_held(std::mem::take(&mut scratch.surface_held));
            tiles.reset(window);
            Canvas::Tiled(tiles)
        };
        let spare = scratch.spare_held.drain(..).map(Tiles::from_held).collect();
        Stream {
            window,
            painted: Bounds::EMPTY,
            space,
            size,
            images: Images::default(),
            drawn_arcs: Vec::new(),
            drawn_bytes: 0,
            storage: Storage::Borrowed { drawer, scratch },
            canvas,
            layers: Vec::new(),
            spare,
        }
    }

    /// Window of the active target layer. O(1).
    #[inline(always)]
    fn top_window(&self) -> Bounds {
        self.layers.last().map_or(self.window, |l| l.window)
    }

    /// Bytes attributed to live open streamed layers (excluding the root canvas,
    /// matching `Plan::new`'s documented invariant). O(d) for d open layers.
    fn live_bytes(&self) -> u64 {
        self.layers
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(Tiles::bytes(&l.window)))
    }

    /// Records `region` as painted on the active target layer. O(1).
    #[inline(always)]
    fn mark_painted(&mut self, region: Bounds) {
        if let Some(layer) = self.layers.last_mut() {
            layer.painted = layer.painted.union(&region);
        } else {
            self.painted = self.painted.union(&region);
        }
    }

    /// Promotes `Canvas::Small` to `Canvas::Tiled` when a group, image, or
    /// filtered sub-tree requires full `Tiles` compositing. O(w × h).
    fn ensure_tiled(&mut self) {
        if let Canvas::Small(small) = &self.canvas {
            let held = std::mem::take(&mut self.storage.parts().1.surface_held);
            let mut tiles = Tiles::from_held(held);
            small.write_tiles(self.window, &mut tiles);
            self.canvas = Canvas::Tiled(tiles);
        }
    }

    /// Streams one fill directly onto the active target layer without cloning
    /// `shape` or storing an `Op`. O(p + shape) for p covered pixels.
    pub(crate) fn fill(
        &mut self,
        shape: Option<&Shape>,
        paint: &Paint,
        work: &mut Work,
    ) -> Result<(), Error> {
        let top_window = self.top_window();
        work.spend(READING + STOP * paint.stops() as u64 + shape.map_or(0, Shape::size) as u64)?;
        let region = match shape {
            Some(s) => top_window.intersect(&Bounds::new(s.bounds())),
            None => top_window,
        };
        if region.is_empty() {
            return Ok(());
        }
        // Images backed by pre-drawn SVG ops (patterns, rotated filter images)
        // execute through `flush_ops` so nested drawn images are prepared cleanly.
        if let Paint::Image(ip) = paint
            && !ip.image.drawings().is_empty()
            && !self.images.drawn.contains_key(&Arc::as_ptr(&ip.image))
        {
            let op = Op::Fill {
                shape: shape.cloned(),
                paint: paint.clone(),
            };
            return self.flush_ops(&[op], work);
        }
        let shape = charge_cover(shape, region, work)?;
        let covered = u64::from(shape.is_some());
        match paint {
            Paint::Solid(raw) => {
                let color = premultiply(*raw, self.space);
                work.spend(worked(&region).saturating_mul(1 - covered))?;
                if color[3] == 0.0 {
                    return Ok(());
                }
                self.mark_painted(region);
                if self.layers.is_empty()
                    && let Canvas::Small(small) = &mut self.canvas
                {
                    let (drawer, _) = self.storage.parts();
                    let fast = FastPaint::Solid {
                        color,
                        opaque: color[3] == 1.0,
                    };
                    small.fill(drawer, self.window, region, shape, &fast);
                    return Ok(());
                }
                self.ensure_tiled();
                let (drawer, scratch) = self.storage.parts();
                raster_cover(drawer, &mut scratch.cover, shape, region);
                let onto = top_tiles_mut(&mut self.layers, &mut self.canvas);
                onto.draw(Solid::new(color), &scratch.cover);
            }
            Paint::Linear(_) | Paint::Radial(_) | Paint::Sweep(_) => {
                let Some(gradient) = Gradient::from_paint(paint, self.space) else {
                    return Ok(());
                };
                work.spend(
                    worked(&region).saturating_mul(gradient.work().saturating_sub(covered)),
                )?;
                self.mark_painted(region);
                if self.layers.is_empty()
                    && let Canvas::Small(small) = &mut self.canvas
                {
                    let (drawer, _) = self.storage.parts();
                    let fast = gradient.fast_paint(region);
                    small.fill(drawer, self.window, region, shape, &fast);
                    return Ok(());
                }
                self.ensure_tiled();
                let (drawer, scratch) = self.storage.parts();
                raster_cover(drawer, &mut scratch.cover, shape, region);
                if scratch.tile_scratch.is_empty() {
                    scratch.tile_scratch.push([CLEAR; COLUMNS * ROWS]);
                }
                let onto = top_tiles_mut(&mut self.layers, &mut self.canvas);
                onto.draw(
                    StreamShade::new(&gradient, &mut scratch.tile_scratch[0]),
                    &scratch.cover,
                );
            }
            Paint::Image(_) => {
                let Some(Shader::Image(texture)) = Shader::new(paint, self.space) else {
                    return Ok(());
                };
                let image_work: u64 = if texture.is_upright() { 1 } else { 8 };
                work.spend(worked(&region).saturating_mul(image_work.saturating_sub(covered)))?;
                self.ensure_tiled();
                self.mark_painted(region);
                let kept = self.layers.iter().fold(self.drawn_bytes, |acc, l| {
                    acc.saturating_add(l.tiles.bytes_used())
                });
                let room = super::MEMORY
                    .saturating_add(super::image_memory(self.size))
                    .saturating_sub(kept);
                self.images.keep(room);
                let pixels = self.images.pixels(&texture.image, room);
                if let Some(pixels) = pixels {
                    let (drawer, scratch) = self.storage.parts();
                    raster_cover(drawer, &mut scratch.cover, shape, region);
                    let onto = top_tiles_mut(&mut self.layers, &mut self.canvas);
                    onto.draw(texture.brush(pixels), &scratch.cover);
                }
            }
        }
        Ok(())
    }

    /// Opens a streaming compositing group (no filter; optional single-shape
    /// clip and optional mask ops). O(t) for the group's t tiles.
    pub(crate) fn push_group(
        &mut self,
        opacity: f32,
        mode: Mode,
        clip: Option<Shape>,
        mask: Option<(super::MaskKind, Vec<Op>)>,
        work: &mut Work,
    ) -> Result<(), Error> {
        if self.layers.len() >= MAX_DEPTH {
            return Err(Error::Depth);
        }
        self.ensure_tiled();
        let top_window = self.top_window();
        let layer_window = match &clip {
            Some(c) => top_window.intersect(&Bounds::new(c.bounds())),
            None => top_window,
        };
        work.spend(READING + clip.as_ref().map_or(0, Shape::size) as u64)?;
        if !layer_window.is_empty() {
            work.spend(worked(&layer_window))?;
        }
        let mut tiles = self.spare.pop().unwrap_or_default();
        tiles.reset(layer_window);
        self.layers.push(Layer {
            tiles,
            window: layer_window,
            painted: Bounds::EMPTY,
            opacity,
            mode,
            clip,
            mask,
        });
        Ok(())
    }

    /// Clears the top group's clip shape when its painted content already lies
    /// strictly inside it (avoiding double edge coverage on shared boundaries).
    /// O(1).
    pub(crate) fn drop_top_clip_if_surrounds(&mut self, painted: [f64; 4]) {
        if let Some(layer) = self.layers.last_mut() {
            layer.clip.take_if(|clip| clip.surrounds(painted));
        }
    }

    /// Closes the top streaming group, compositing it onto the layer below if
    /// `painted_extent` is `Some`. O(p) for the group's p composite pixels.
    pub(crate) fn pop_group(
        &mut self,
        painted_extent: Option<[f64; 4]>,
        work: &mut Work,
    ) -> Result<(), Error> {
        let mut layer = self.layers.pop().expect("balanced streaming group");
        work.spend(READING)?;
        if let Some(ext) = painted_extent {
            let region = if layer.mode == Mode::SourceOver {
                layer.painted.intersect(&layer.window)
            } else if layer.clip.is_some() {
                layer.window
            } else {
                let bounds = Bounds::new([
                    ext[0]
                        .floor()
                        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
                    ext[1]
                        .floor()
                        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
                    ext[2]
                        .ceil()
                        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
                    ext[3]
                        .ceil()
                        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
                ]);
                layer.window.intersect(&bounds)
            };
            if !region.is_empty() {
                let mut mask_rendered = if let Some((kind, mask_ops)) = layer.mask.take() {
                    let mut mask_tiles = Tiles::default();
                    mask_tiles.reset(region);
                    let mask_extra_bytes =
                        Tiles::bytes(&layer.window).saturating_add(Tiles::bytes(&region));
                    self.run_ops_onto(
                        &mask_ops,
                        region,
                        &mut mask_tiles,
                        1,
                        mask_extra_bytes,
                        work,
                    )?;
                    drop(mask_ops);
                    Some((kind, mask_tiles))
                } else {
                    None
                };
                let clip = charge_cover(layer.clip.as_ref(), region, work)?;
                work.spend(worked(&region).saturating_mul(layer.mode.work()))?;
                let (drawer, scratch) = self.storage.parts();
                raster_cover(drawer, &mut scratch.cover, clip, region);
                let onto = top_tiles_mut(&mut self.layers, &mut self.canvas);
                let blend = Blend {
                    mode: layer.mode,
                    opacity: fraction(layer.opacity),
                    content: &mut layer.tiles,
                    mask: mask_rendered.as_mut().map(|(k, m)| (*k, m)),
                };
                onto.draw(blend, &scratch.cover);
                self.mark_painted(region);
            }
        }
        if matches!(self.storage, Storage::Borrowed { .. }) && self.spare.is_empty() {
            layer.tiles.reset(Bounds::EMPTY);
            self.spare.push(layer.tiles);
        }
        Ok(())
    }

    /// Executes `ops` over `window` directly onto `target`, enforcing the
    /// remaining depth and memory budgets across streamed and buffered ops and
    /// retaining rendered drawn images for the lifetime of this stream. O(as
    /// for [`super::prepare`] and [`draw_onto`]).
    fn run_ops_onto(
        &mut self,
        ops: &[Op],
        window: Bounds,
        target_slot: &mut Tiles<'static>,
        extra_depth: usize,
        extra_bytes: u64,
        work: &mut Work,
    ) -> Result<(), Error> {
        if ops.is_empty() || window.is_empty() {
            return Ok(());
        }
        self.spare.clear();
        let limits = PlanLimits {
            max_depth: MAX_DEPTH.saturating_sub(self.layers.len().saturating_add(extra_depth)),
            base_bytes: self.live_bytes().saturating_add(extra_bytes),
        };
        let planned = Planned::new(
            ops,
            &[(window.raster(), [0, 0])],
            self.space,
            self.size,
            None,
            limits,
            work,
        )?;
        let image_cap = max_image(self.size);
        for (image, drawings) in planned.images {
            let key = Arc::as_ptr(image);
            if self.images.drawn.contains_key(&key) {
                continue;
            }
            let form = Form::Straight;
            let row = image.size().width as usize * form.bytes();
            let bytes_u64 = image.bytes();
            if self.drawn_bytes.saturating_add(bytes_u64) > image_cap {
                return Err(Error::Memory);
            }
            let bytes = bytes_u64 as usize;
            let mut pixels = vec![0; if drawings.is_empty() { bytes } else { 0 }];
            let (drawer, scratch) = self.storage.parts();
            for sub in drawings {
                sub.draw(
                    &mut self.images,
                    (drawer, scratch),
                    form,
                    &mut pixels,
                    bytes,
                    row,
                )?;
            }
            self.images.drawn.insert(key, pixels);
            self.drawn_arcs.push(Arc::clone(image));
            self.drawn_bytes = self.drawn_bytes.saturating_add(bytes_u64);
        }
        let mut target_static = std::mem::take(target_slot);
        let mut res = Ok(());
        for (surface, parts, _) in planned.surfaces {
            let mut first = Some(parts.first);
            for part in parts.rows {
                let plan = match first.take() {
                    Some(plan) => plan,
                    None => match super::plan::Plan::new(
                        ops,
                        &surface,
                        part,
                        parts.held,
                        &mut Work::unlimited(),
                    ) {
                        Ok(plan) => plan,
                        Err(err) => {
                            res = Err(err);
                            break;
                        }
                    },
                };
                let mut target = Tiles::from_static(target_static);
                let (drawer, scratch) = self.storage.parts();
                let step_res = draw_onto(
                    &plan,
                    &mut self.images,
                    drawer,
                    &mut scratch.cover,
                    &mut scratch.tile_scratch,
                    &mut scratch.spare_held,
                    &mut target,
                );
                target_static = target.into_static();
                if let Err(err) = step_res {
                    res = Err(err);
                    break;
                }
            }
            if res.is_err() {
                break;
            }
        }
        *target_slot = target_static;
        if let Storage::Owned { scratch, .. } = &mut self.storage {
            scratch.spare_held.clear();
        }
        res
    }

    /// Executes a self-contained batch of buffered ops (such as a filtered
    /// group or a pattern fill) directly onto the active target layer.
    /// O(as for [`super::prepare`] and [`draw_onto`]).
    pub(crate) fn flush_ops(&mut self, ops: &[Op], work: &mut Work) -> Result<(), Error> {
        if ops.is_empty() {
            return Ok(());
        }
        self.ensure_tiled();
        let window = self.top_window();
        if window.is_empty() {
            return Ok(());
        }
        let mut target_static = take_top_tiles(&mut self.layers, &mut self.canvas);
        let res = self.run_ops_onto(ops, window, &mut target_static, 0, 0, work);
        put_top_tiles(&mut self.layers, &mut self.canvas, target_static);
        res?;
        self.mark_painted(window);
        Ok(())
    }

    /// Encodes the root canvas into a [`Picture`] in `form`, returning reused
    /// buffers to borrowed scratch storage when applicable. O(w × h).
    pub(crate) fn finish(mut self, form: Form) -> Picture {
        debug_assert!(self.layers.is_empty());
        if let Storage::Owned { drawer, scratch } = &mut self.storage {
            self.spare.clear();
            *drawer = Drawer::default();
            scratch.cover = Coverage::default();
            scratch.spare_held.clear();
        }
        let width = self.window.width();
        let height = self.window.height();
        let row_bytes = width * form.bytes();
        let mut pixels = vec![0u8; height * row_bytes];
        let mut rows = pixels.chunks_exact_mut(row_bytes.max(1));
        match &self.canvas {
            Canvas::Small(small) => {
                small.encode(width, height, form, true, &mut rows);
            }
            Canvas::Tiled(tiles) => {
                let (_, scratch) = self.storage.parts();
                tiles.encode(form, true, &mut rows, &mut scratch.tile_scratch);
            }
        }
        self.return_scratch();
        Picture {
            width: width as u32,
            height: height as u32,
            pixels,
        }
    }

    /// Encodes a sub-rectangle `sub` inside `self.window` (optionally
    /// multiplied by a root `clip` shape when `!clip.surrounds(painted)`) into
    /// a [`Picture`] in `form`. O(w × h).
    pub(crate) fn finish_sub(mut self, sub: Raster, form: Form, clip: Option<&Shape>) -> Picture {
        debug_assert!(self.layers.is_empty());
        let sub_bounds = Bounds::of(sub).intersect(&self.window);
        if sub_bounds.is_empty() {
            self.return_scratch();
            return Picture {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            };
        }
        if let Some(clip) = clip {
            // Composite the root canvas through `clip` onto a fresh transparent
            // surface (`SourceOver` over clear == multiply by clip coverage).
            self.ensure_tiled();
            let mut content = take_top_tiles(&mut self.layers, &mut self.canvas);
            let mut dst = self.spare.pop().unwrap_or_default();
            dst.reset(sub_bounds);
            let (drawer, scratch) = self.storage.parts();
            raster_cover(drawer, &mut scratch.cover, Some(clip), sub_bounds);
            let blend = Blend {
                mode: Mode::SourceOver,
                opacity: 1.0,
                content: &mut content,
                mask: None,
            };
            dst.draw(blend, &scratch.cover);
            content.reset(Bounds::EMPTY);
            self.spare.push(content);
            self.canvas = Canvas::Tiled(dst);
            self.window = sub_bounds;
        }
        if sub_bounds == self.window {
            return self.finish(form);
        }
        let width = sub_bounds.width();
        let height = sub_bounds.height();
        let row_bytes = width * form.bytes();
        let mut pixels = vec![0u8; height * row_bytes];
        match &self.canvas {
            Canvas::Small(small) => {
                let mut rows = pixels.chunks_exact_mut(row_bytes.max(1));
                small.encode_sub(self.window, sub_bounds, form, true, &mut rows);
            }
            Canvas::Tiled(tiles) => {
                let full_w = self.window.width();
                let full_h = self.window.height();
                let full_row = full_w * form.bytes();
                let mut full = vec![0u8; full_h * full_row];
                let mut full_rows = full.chunks_exact_mut(full_row.max(1));
                let (_, scratch) = self.storage.parts();
                tiles.encode(form, true, &mut full_rows, &mut scratch.tile_scratch);
                let x_off = (sub_bounds.x0 - self.window.x0) as usize * form.bytes();
                let y_off = (sub_bounds.y0 - self.window.y0) as usize;
                for r in 0..height {
                    let src = &full[(y_off + r) * full_row + x_off..][..row_bytes];
                    pixels[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(src);
                }
            }
        }
        self.return_scratch();
        Picture {
            width: width as u32,
            height: height as u32,
            pixels,
        }
    }

    /// Releases retained drawn images and returns tile buffers to borrowed
    /// [`PaintScratch`] when streaming ends. O(i + s) for i drawn images and
    /// s spare layers.
    fn return_scratch(&mut self) {
        for arc in self.drawn_arcs.drain(..) {
            self.images.drawn.remove(&Arc::as_ptr(&arc));
        }
        self.drawn_bytes = 0;
        if let Storage::Borrowed { scratch, .. } = &mut self.storage {
            if let Canvas::Tiled(tiles) =
                std::mem::replace(&mut self.canvas, Canvas::Tiled(Tiles::default()))
            {
                scratch.surface_held = tiles.into_held();
            }
            for layer in self.layers.drain(..) {
                scratch.spare_held.push(layer.tiles.into_held());
            }
            for spare in self.spare.drain(..) {
                scratch.spare_held.push(spare.into_held());
            }
        }
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        self.return_scratch();
    }
}

/// Charges shape coverage work matching `plan::Planner::cover` and drops
/// `shape` when it surrounds `region`. O(p) for p pieces.
#[inline(always)]
fn charge_cover<'a>(
    shape: Option<&'a Shape>,
    region: Bounds,
    work: &mut Work,
) -> Result<Option<&'a Shape>, Error> {
    let whole = region.edges().map(f64::from);
    let Some(shape) = shape.filter(|shape| !shape.surrounds(whole)) else {
        return Ok(None);
    };
    if region.width() > WIDEST as usize || region.height() > TALLEST {
        return Err(Error::Size);
    }
    let again = shape.size() / 8 * (region.height() / BAND);
    let shape_work = shape.work(&region.raster());
    work.spend(worked(&region) + shape_work + again as u64)?;
    Ok(Some(shape))
}

/// Rasterises `shape` over `region` into `cover`. O(as for `Drawer::fill`).
#[inline(always)]
fn raster_cover(drawer: &mut Drawer, cover: &mut Coverage, shape: Option<&Shape>, region: Bounds) {
    let Some(shape) = shape else {
        cover.whole(region);
        return;
    };
    cover.reset(region);
    if !region.is_empty() {
        let (out, stride) = cover.shape();
        drawer.fill(Kernel::chosen(), shape, &region.raster(), out, stride);
    }
}

/// Mutable reference to the active `Tiles<'static>` (top group or root). O(1).
#[inline(always)]
fn top_tiles_mut<'a>(layers: &'a mut [Layer], canvas: &'a mut Canvas) -> &'a mut Tiles<'static> {
    if let Some(layer) = layers.last_mut() {
        return &mut layer.tiles;
    }
    match canvas {
        Canvas::Tiled(tiles) => tiles,
        Canvas::Small(_) => unreachable!("ensure_tiled called first"),
    }
}

/// Takes the active `Tiles<'static>` out for `draw_onto`. O(1).
#[inline(always)]
fn take_top_tiles(layers: &mut [Layer], canvas: &mut Canvas) -> Tiles<'static> {
    if let Some(layer) = layers.last_mut() {
        return std::mem::take(&mut layer.tiles);
    }
    match canvas {
        Canvas::Tiled(tiles) => std::mem::take(tiles),
        Canvas::Small(_) => unreachable!("ensure_tiled called first"),
    }
}

/// Restores the active `Tiles<'static>` after `draw_onto`. O(1).
#[inline(always)]
fn put_top_tiles(layers: &mut [Layer], canvas: &mut Canvas, tiles: Tiles<'static>) {
    if let Some(layer) = layers.last_mut() {
        layer.tiles = tiles;
        return;
    }
    match canvas {
        Canvas::Tiled(slot) => *slot = tiles,
        Canvas::Small(_) => unreachable!("ensure_tiled called first"),
    }
}

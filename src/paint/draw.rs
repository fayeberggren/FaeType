//! Drawing a [`Plan`]: its steps run over one band of its part's rows at a
//! time, so its layers hold a band's pixels at most, or over all of them at
//! once where it says so. A filter asks for its group's content in turn, whose
//! steps draw the rows that it needs next.

use super::blend::Mode;
use super::filter::Running;
use super::gradient::{Shade, Shader, Solid};
use super::pixels::{Block, CLEAR, LANES, lanes, weights};
use super::plan::{Composite, Plan, Scene, Step};
use super::tiles::{Brush, Coverage, Covers, Drawn, Pixels, Place, Tile, Tiles, places};
use super::{Bounds, Error, Images, MaskKind, Pixel, Shape, fraction};
use crate::raster::edges::Drawer;
use crate::simd::Kernel;

/// Reusable pixel, coverage, and gradient scratch buffers shared across
/// pictures so repeated renders (e.g. COLR glyphs) avoid per-picture tile and
/// coverage reallocations.
#[derive(Debug, Default)]
pub(crate) struct PaintScratch {
    pub(super) cover: Coverage,
    pub(super) surface_held: Vec<Pixels>,
    pub(super) spare_held: Vec<Vec<Pixels>>,
    pub(super) tile_scratch: Vec<Pixels>,
}

impl PaintScratch {
    /// Releases oversized buffers after a large picture so one huge render
    /// does not pin peak memory across subsequent calls. O(s) for s spare
    /// layers.
    pub(crate) fn trim(&mut self, max_held_tiles: usize, max_cover_bytes: usize) {
        if self.cover.bytes_kept() > max_cover_bytes {
            self.cover = Coverage::default();
        }
        if self.surface_held.capacity() > max_held_tiles {
            self.surface_held = Vec::new();
        }
        self.spare_held.truncate(1);
        if let Some(held) = self.spare_held.first_mut()
            && held.capacity() > max_held_tiles.min(4)
        {
            *held = Vec::new();
        }
    }
}

/// What the steps of a plan draw with.
struct Drawing<'a, 'i, 'd, 's> {
    drawer: &'d mut Drawer,
    /// The coverage of the shape drawn last.
    cover: &'s mut Coverage,
    /// Reusable single-tile scratch for gradient shading and encoding.
    tile_scratch: &'s mut Vec<Pixels>,
    images: &'i mut Images,
    /// The bytes that encoded images may take, decoded.
    room: u64,
    /// Closed layers, for others to open in their memory.
    spare: Vec<Tiles<'a>>,
}

/// A scene while its rows are drawn from top to bottom.
struct Rows<'a> {
    scene: &'a Scene<'a>,
    /// The steps in order of their first row; empty when the whole scene is
    /// drawn in one band and every step runs in its original order.
    order: Vec<usize>,
    /// The first of `order` that has not started yet.
    cursor: usize,
    /// The steps that reach the rows drawn last, in their order.
    reaching: Vec<usize>,
    /// Whether the whole scene fits in a single band.
    single: bool,
    /// The filters at work.
    filters: Vec<Option<Box<Filtering<'a>>>>,
}

/// A filter at work, and what draws the image that it reads.
struct Filtering<'a> {
    images: Running<'a>,
    content: Rows<'a>,
    /// Second independent cursor over `content` when `flow` splits a wide live
    /// range into early (blur) and late (direct) reads.
    late_content: Option<Rows<'a>>,
}

/// A layer, whose pixels exist once something draws into it.
struct Layer<'a> {
    window: Bounds,
    tiles: Tiles<'a>,
}

/// Takes a band of a picture's pixels and reusable gradient scratch storage.
pub(super) type Emit<'a> = dyn FnMut(&Tiles, &mut Vec<Pixels>) + 'a;

/// Draws `plan`, its encoded images decoded into `images`, and gives `emit` each
/// of its bands, top to bottom. O(n log n) for its n steps, and for each band
/// O(s log s + covered pixels × s) for the s steps that reach it, and what its
/// filters ([`Running::run_split`]) and decoding the images ([`Images::pixels`]) take.
pub(super) fn draw(
    plan: &Plan,
    images: &mut Images,
    drawer: &mut Drawer,
    scratch: &mut PaintScratch,
    emit: &mut Emit,
) -> Result<(), Error> {
    images.keep(plan.room);
    let spare = scratch.spare_held.drain(..).map(Tiles::from_held).collect();
    let mut surface = Tiles::from_held(std::mem::take(&mut scratch.surface_held));
    let mut drawing = Drawing {
        drawer,
        cover: &mut scratch.cover,
        tile_scratch: &mut scratch.tile_scratch,
        images,
        room: plan.room,
        spare,
    };
    let mut rows = Rows::new(&plan.scene);
    let mut res = Ok(());
    for band in plan.scene.window.bands(plan.scene.whole) {
        surface.reset(band);
        if let Err(err) = drawing.draw(&mut rows, band, &mut surface) {
            res = Err(err);
            break;
        }
        emit(&surface, drawing.tile_scratch);
    }
    let spare = drawing.spare;
    scratch.surface_held = surface.into_held();
    scratch
        .spare_held
        .extend(spare.into_iter().map(Tiles::into_held));
    res
}

/// Draws `plan` directly onto an already-initialised `surface` whose window
/// contains `plan.scene.window`, preserving existing backdrop pixels. O(as for
/// [`draw`]).
pub(super) fn draw_onto<'a>(
    plan: &'a Plan<'a>,
    images: &mut Images,
    drawer: &mut Drawer,
    cover: &mut Coverage,
    tile_scratch: &mut Vec<Pixels>,
    spare_held: &mut Vec<Vec<Pixels>>,
    surface: &mut Tiles<'a>,
) -> Result<(), Error> {
    images.keep(plan.room);
    let spare = spare_held.drain(..).map(Tiles::from_held).collect();
    let mut drawing = Drawing {
        drawer,
        cover,
        tile_scratch,
        images,
        room: plan.room,
        spare,
    };
    let mut rows = Rows::new(&plan.scene);
    let mut res = Ok(());
    for band in plan.scene.window.bands(plan.scene.whole) {
        if let Err(err) = drawing.draw(&mut rows, band, surface) {
            res = Err(err);
            break;
        }
    }
    spare_held.extend(drawing.spare.into_iter().map(Tiles::into_held));
    res
}

impl<'a> Rows<'a> {
    /// Those of `scene` before the first. O(n) when the scene draws in one
    /// band, else O(n log n) for its n steps.
    fn new(scene: &'a Scene<'a>) -> Rows<'a> {
        let single = scene.whole || scene.window.bands(false).nth(1).is_none();
        let order = if single {
            Vec::new()
        } else {
            let mut order: Vec<usize> = (0..scene.steps.len()).collect();
            order.sort_by_key(|&at| scene.steps[at].region().y0);
            order
        };
        Rows {
            scene,
            order,
            cursor: 0,
            reaching: Vec::new(),
            single,
            filters: if scene.filters == 0 {
                Vec::new()
            } else {
                (0..scene.filters).map(|_| None).collect()
            },
        }
    }

    /// Has `reaching` be the steps that may reach the rows of `band`, which are past
    /// those it was given before. O(s log s) for the s steps that reach these or the
    /// last ones.
    fn reach(&mut self, band: Bounds) {
        if self.single {
            return;
        }
        let steps = &self.scene.steps;
        (self.reaching).retain(|&at| steps[at].region().y1 > band.y0);
        let had = self.reaching.len();
        while self.cursor < self.order.len() && steps[self.order[self.cursor]].region().y0 < band.y1
        {
            let at = self.order[self.cursor];
            self.cursor += 1;
            if steps[at].region().y1 > band.y0 {
                self.reaching.push(at);
            }
        }
        if self.reaching.len() > had {
            self.reaching.sort_unstable();
        }
    }
}

impl<'a> Drawing<'a, '_, '_, '_> {
    /// Draws the rows of `band` on `surface`, the next ones of `rows`. O(as for
    /// [`draw`]).
    fn draw(
        &mut self,
        rows: &mut Rows<'a>,
        band: Bounds,
        surface: &mut Tiles<'a>,
    ) -> Result<(), Error> {
        rows.reach(band);
        let scene = rows.scene;
        let mut layers: Vec<Layer> = Vec::new();
        let count = if rows.single {
            scene.steps.len()
        } else {
            rows.reaching.len()
        };
        for idx in 0..count {
            let at = if rows.single { idx } else { rows.reaching[idx] };
            match &scene.steps[at] {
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
                        continue;
                    };
                    let onto = top(&mut layers, surface);
                    match shader {
                        Shader::Solid(color) => onto.draw(Solid::new(*color), self.cover),
                        Shader::Gradient(gradient) => {
                            if self.tile_scratch.is_empty() {
                                self.tile_scratch
                                    .push([CLEAR; super::tiles::COLUMNS * super::tiles::ROWS]);
                            }
                            onto.draw(Shade::new(gradient, &mut self.tile_scratch[0]), self.cover);
                        }
                        Shader::Image(texture) => onto.draw(texture.brush(pixels), self.cover),
                    }
                }
                Step::Layer { window, .. } => layers.push(Layer {
                    window: window.intersect(&band),
                    tiles: self.spare.pop().unwrap_or_default(),
                }),
                Step::Composite(composite) => {
                    let mut close = || layers.pop().expect("an open layer").tiles;
                    let mut mask = composite.mask.map(|kind| (kind, close()));
                    let mut region = composite.region.intersect(&band);
                    if let Some(filtered) = &composite.filtered {
                        if composite.group.mode == Mode::SourceOver {
                            region = region.intersect(&filtered.flow.window());
                        }
                        // Flat-shape bypass for trivial whole-pixel `feOffset`
                        // on a single solid fill: skip `Filtering`, `Running`,
                        // intermediate `Tiles`, `settle`, and `BlendMoved`.
                        if let Some((by, moved_window)) = filtered.flow.direct_move()
                            && composite.group.mode == Mode::SourceOver
                            && composite.clip.is_none()
                            && mask.is_none()
                            && composite.group.opacity >= 1.0
                            && let [
                                Step::Fill {
                                    region: fill_reg,
                                    shape,
                                    shader: Shader::Solid(color),
                                },
                            ] = filtered.content.steps.as_slice()
                        {
                            let src_rect = fill_reg
                                .intersect(&filtered.content.window)
                                .intersect(&filtered.flow.source());
                            if let (Some(sx0), Some(sy0), Some(sx1), Some(sy1)) = (
                                src_rect.x0.checked_add(by[0]),
                                src_rect.y0.checked_add(by[1]),
                                src_rect.x1.checked_add(by[0]),
                                src_rect.y1.checked_add(by[1]),
                            ) {
                                let hit = Bounds::new([sx0, sy0, sx1, sy1])
                                    .intersect(&region)
                                    .intersect(&moved_window);
                                if !hit.is_empty() {
                                    let onto = top(&mut layers, surface);
                                    match shape {
                                        None => self.cover(None, hit),
                                        Some(shape) => {
                                            let src_hit = Bounds::new([
                                                hit.x0 - by[0],
                                                hit.y0 - by[1],
                                                hit.x1 - by[0],
                                                hit.y1 - by[1],
                                            ]);
                                            self.cover.reset(hit);
                                            let (out, stride) = self.cover.shape();
                                            self.drawer.fill(
                                                Kernel::chosen(),
                                                shape,
                                                &src_hit.raster(),
                                                out,
                                                stride,
                                            );
                                        }
                                    }
                                    onto.draw(Solid::new(*color), self.cover);
                                }
                                continue;
                            }
                        }
                        let filter = rows.filters[filtered.at].get_or_insert_with(|| {
                            Box::new(Filtering {
                                images: Running::new(&filtered.flow),
                                content: Rows::new(&filtered.content),
                                late_content: filtered
                                    .flow
                                    .is_split()
                                    .then(|| Rows::new(&filtered.content)),
                            })
                        });
                        let Filtering {
                            images,
                            content,
                            late_content,
                        } = &mut **filter;
                        let whole = filtered.content.whole;
                        // Direct whole-pixel `feOffset` fast path: draw source once
                        // and shift-read directly in `BlendMoved`, skipping the copy layer.
                        if let Some((_, moved_window)) = filtered.flow.direct_move() {
                            for part in region.bands(false) {
                                let draw =
                                    |image: &mut Tiles<'a>, part| self.draw(content, part, image);
                                let Some((src, by, _)) = images.run_direct_move(
                                    &filtered.flow,
                                    part.y0..part.y1,
                                    whole,
                                    draw,
                                )?
                                else {
                                    unreachable!("checked direct_move");
                                };
                                let onto = top(&mut layers, surface);
                                let clip_win = if composite.group.mode == Mode::SourceOver {
                                    part.intersect(&moved_window)
                                } else {
                                    part
                                };
                                self.blend_moved(
                                    composite,
                                    src,
                                    mask.as_mut(),
                                    clip_win,
                                    onto,
                                    by,
                                    moved_window,
                                );
                            }
                        } else {
                            // Its images hold few rows at a time.
                            for part in region.bands(false) {
                                let result = images.run_split(
                                    &filtered.flow,
                                    part.y0..part.y1,
                                    whole,
                                    |is_late, image: &mut Tiles<'a>, part| {
                                        if is_late {
                                            if let Some(late) = late_content.as_mut() {
                                                self.draw(late, part, image)
                                            } else {
                                                Ok(())
                                            }
                                        } else {
                                            self.draw(content, part, image)
                                        }
                                    },
                                )?;
                                let onto = top(&mut layers, surface);
                                self.blend(composite, result, mask.as_mut(), part, onto);
                            }
                        }
                        if composite.region.y1 <= band.y1 {
                            rows.filters[filtered.at] = None;
                        }
                    } else {
                        let mut content = close();
                        let window = content.window();
                        if composite.group.mode == Mode::SourceOver {
                            // Nothing past the content changes nothing.
                            region = region.intersect(&window);
                        } else if region != region.intersect(&window) {
                            let [_, down] = places(&window);
                            content.settle(down);
                        }
                        let onto = top(&mut layers, surface);
                        self.blend(composite, &mut content, mask.as_mut(), region, onto);
                        self.free(content);
                    }
                    if let Some((_, mask)) = mask {
                        self.free(mask);
                    }
                }
            }
        }
        Ok(())
    }

    /// Composites the pixels `region` of `content`, that of a group, and its `mask`
    /// onto the layer below. O(p) for its p pixels, and as for [`Self::cover`].
    fn blend(
        &mut self,
        composite: &Composite,
        content: &mut Tiles<'a>,
        mask: Option<&mut (MaskKind, Tiles<'a>)>,
        region: Bounds,
        onto: &mut Tiles<'a>,
    ) {
        self.cover(composite.clip, region);
        let blend = Blend {
            mode: composite.group.mode,
            opacity: fraction(composite.group.opacity),
            content,
            mask: mask.map(|(kind, mask)| (*kind, mask)),
        };
        onto.draw(blend, self.cover);
    }

    /// Like [`Self::blend`], shifting `content` by whole pixels `by` and masking
    /// outside `moved_window` without materialising an intermediate copy layer.
    /// O(p) for its p pixels, and as for [`Self::cover`].
    #[allow(clippy::too_many_arguments)]
    fn blend_moved(
        &mut self,
        composite: &Composite,
        content: &mut Tiles<'a>,
        mask: Option<&mut (MaskKind, Tiles<'a>)>,
        region: Bounds,
        onto: &mut Tiles<'a>,
        by: [i32; 2],
        moved_window: Bounds,
    ) {
        self.cover(composite.clip, region);
        let blend = BlendMoved {
            mode: composite.group.mode,
            opacity: fraction(composite.group.opacity),
            content,
            mask: mask.map(|(kind, mask)| (*kind, mask)),
            by,
            moved_window,
        };
        onto.draw(blend, self.cover);
    }

    /// Keeps the memory of `tiles` for another layer. O(1).
    fn free(&mut self, mut tiles: Tiles<'a>) {
        tiles.reset(Bounds::EMPTY);
        self.spare.push(tiles);
    }

    /// Makes `cover` hold what `shape` covers of the pixels `region`, or all
    /// of them without one. O(p) for the p pixels of `region`, and as for
    /// [`Drawer::fill`].
    fn cover(&mut self, shape: Option<&Shape>, region: Bounds) {
        let Some(shape) = shape else {
            self.cover.whole(region);
            return;
        };
        self.cover.reset(region);
        if !region.is_empty() {
            let (out, stride) = self.cover.shape();
            let kernel = Kernel::chosen();
            (self.drawer).fill(kernel, shape, &region.raster(), out, stride);
        }
    }
}

/// The top one of `layers`, or `surface` without any, its pixels made when it has none
/// yet. O(t) for its t tiles.
fn top<'r, 'a>(layers: &'r mut [Layer<'a>], surface: &'r mut Tiles<'a>) -> &'r mut Tiles<'a> {
    let Some(Layer { window, tiles }) = layers.last_mut() else {
        return surface;
    };
    if tiles.window() != *window {
        tiles.reset(*window);
    }
    tiles
}

/// What composites a group's content under its mode, opacity, and mask.
pub(super) struct Blend<'a, 'b> {
    pub(super) mode: Mode,
    pub(super) opacity: f32,
    pub(super) content: &'a mut Tiles<'b>,
    pub(super) mask: Option<(MaskKind, &'a mut Tiles<'b>)>,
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
        let mut color = [CLEAR; 2];
        let (color, white) = color.split_at_mut(1);
        let content = self.content.read(place, &mut color[0]);
        let mask = self
            .mask
            .as_mut()
            .map(|(kind, mask)| (*kind, mask.read(place, &mut white[0])));
        blend_blocks(self.mode, self.opacity, content, mask, covers, onto);
    }
}

/// Composites a block slice `content` with optional `mask` onto `onto`. O(1).
#[inline(always)]
fn blend_blocks(
    mode: Mode,
    opacity: f32,
    content: &[Block],
    mask: Option<(MaskKind, &[Block])>,
    covers: &Covers,
    onto: &mut Pixels,
) {
    let over = mode == Mode::SourceOver;
    if over && mask.is_none() && opacity == 1.0 {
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
            onto[i].over(source, &lanes(|i| effect[i] * opacity));
        } else {
            let source = Block::of(|c| lanes(|i| source.0[c][i] * opacity));
            onto[i].composite(mode, source, &effect);
        }
    }
}

/// Composites a group's content shifted by whole pixels `by` and clipped to
/// `moved_window`, skipping an intermediate copy layer.
struct BlendMoved<'a, 'b> {
    mode: Mode,
    opacity: f32,
    content: &'a mut Tiles<'b>,
    mask: Option<(MaskKind, &'a mut Tiles<'b>)>,
    by: [i32; 2],
    moved_window: Bounds,
}

impl<'b> Brush<'b> for BlendMoved<'_, 'b> {
    #[inline(always)]
    fn tile(&mut self, place: Place, below: Option<Tile<'b>>) -> Drawn<'b> {
        if self.mode != Mode::SourceOver || !super::tiles::holds(&self.moved_window, place) {
            return Drawn::Pixels;
        }
        let Some(below) = below else {
            return Drawn::Pixels;
        };
        let mut shifted = [CLEAR; super::tiles::COLUMNS * super::tiles::ROWS];
        let count = self.content.moved(place, self.by, &mut shifted);
        if count != 1 {
            return Drawn::Pixels;
        }
        if shifted[0].is_clear() {
            return Drawn::Nothing;
        }
        let px = shifted[0].get(0);
        let mut effect = 1.0;
        if let Some((kind, mask)) = &self.mask {
            let Tile::One(mask) = mask.tile(place) else {
                return Drawn::Pixels;
            };
            effect = kind.of(mask);
        }
        effect *= self.opacity;
        if effect == 1.0 && (px[3] == 1.0 || below.is_clear()) {
            return Drawn::Tile(Tile::One(px));
        }
        if let Tile::One(below) = below {
            let mut below = Block::splat(below);
            below.over(&shifted[0], &[effect; LANES]);
            return Drawn::Tile(Tile::One(below.get(0)));
        }
        Drawn::Pixels
    }

    #[inline(always)]
    fn pixels(&mut self, place: Place, covers: &Covers, onto: &mut Pixels) {
        let mut white = CLEAR;
        let mut shifted = [CLEAR; super::tiles::COLUMNS * super::tiles::ROWS];
        let mut count = self.content.moved(place, self.by, &mut shifted);
        if !super::tiles::holds(&self.moved_window, place) {
            if count == 1 {
                shifted = [shifted[0]; super::tiles::COLUMNS * super::tiles::ROWS];
            }
            let mut win_covers = super::tiles::WHOLE;
            super::tiles::within(&self.moved_window, place, &mut win_covers);
            for (block, cover) in shifted.iter_mut().zip(&win_covers) {
                block.keep(cover);
            }
            count = shifted.len();
        }
        let mask = self
            .mask
            .as_mut()
            .map(|(kind, mask)| (*kind, mask.read(place, &mut white)));
        blend_blocks(
            self.mode,
            self.opacity,
            &shifted[..count],
            mask,
            covers,
            onto,
        );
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

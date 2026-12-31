//! Filter effects (W3C Filter Effects 1): a [`Filter`] on a group replaces
//! the group's content, its SourceGraphic, with the result of its
//! primitives before the group composites.
//!
//! A filter is given in device pixels, as an SVG renderer resolves a
//! `filter` element: its region bounds the group's layer, whose pixels
//! outside it are transparent, and each primitive's subregion, clipped
//! to the region, bounds that primitive's result. Each primitive reads
//! its inputs, the source, its alpha, or an earlier primitive's result,
//! converted into the colour space it operates in, linear light or
//! sRGB-encoded values, as `color-interpolation-filters` selects; a flood
//! is produced in sRGB-encoded values and an offset by whole pixels keeps
//! its input's space. Results are premultiplied colour clamped to 0 to 1;
//! the last primitive's result, converted to the picture's space, is the
//! group's content.
//!
//! Blurs are Gaussian to a fifth of a step of 8 bits (`paint::blur`), and
//! offsets by a fraction of a pixel bilinear.
//!
//! Each image holds only the pixels where it may be other than transparent
//! and what reads it uses it: the pixels used of the filter's result, moved
//! by the offsets and widened by the reach of the blurs that lead to them. It
//! reads as transparent past them. Which pixels it holds changes the bits of
//! none, so the result's are the same whatever part of it is used.
//!
//! The images are made together, from top to bottom and a few rows at a time.
//! Each is ahead of what reads it by the rows that this needs past its
//! own: a blur its reach, an offset what it moves by. And each holds only the rows
//! that something still reads. So a filter takes memory for its width, not its height.
//!
//! Against the picture's work limit, in whole blocks of eight pixels, each
//! primitive charges its result's pixels once for the result and once for each
//! input, mixing two under a blend mode counting as a group's composite does,
//! and moving one by a fraction of a pixel once for each of the up to four
//! images it adds; a blur one more for each four sums of nine values it takes;
//! and an image converted into another space once. Against the memory limit it
//! charges the most rows that its images hold at once, and what its blurs work in.

use super::blend::Mode;
use std::ops::Range;

use super::blur::{After, Blur, Blurring, Pass};
use super::gradient::convert;
use super::pixels::{Block, CLEAR, LANES, lanes, worked};
use super::plan::painted;
use super::tiles::{COLUMNS, Pixels, Place, ROWS, Tiles, places};
use super::{BAND, Bounds, Color, Error, Pixel, Space, fraction, premultiply};
#[cfg(target_arch = "x86_64")]
use crate::simd::Level;
use crate::simd::{Kernel, Task};

/// A filter in device pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Filter {
    /// The filter region, `[x0, y0, x1, y1]`, half-open.
    pub region: [i32; 4],
    pub primitives: Vec<Primitive>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Primitive {
    pub kind: Kind,
    /// Where its result may be other than transparent, `[x0, y0, x1, y1]`,
    /// half-open; the region clips it.
    pub subregion: [i32; 4],
    /// The space it operates in: [`Space::Linear`] for `linearRGB`,
    /// [`Space::Srgb`] for `sRGB`.
    pub space: Space,
}

/// What a primitive reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// The group's content, SourceGraphic.
    Source,
    /// Its alpha with black colour, SourceAlpha.
    SourceAlpha,
    /// The result of the primitive at this index, which must be earlier;
    /// a later or missing one reads as transparent.
    Result(usize),
}

impl Input {
    /// Where the image it names is among the source and the results.
    fn image(self) -> Option<usize> {
        match self {
            Input::Source | Input::SourceAlpha => Some(0),
            Input::Result(i) => i.checked_add(1),
        }
    }
}

/// How `feComposite` combines its inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Operator {
    /// `over`, `in`, `out`, `atop`, `xor`, or `lighter`, the input as the
    /// source and the second input as the backdrop.
    Mode(Mode),
    /// k1 i1 i2 + k2 i1 + k3 i2 + k4 on premultiplied components.
    Arithmetic([f32; 4]),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// `feGaussianBlur`, σ per axis in device pixels.
    Blur { input: Input, sigma: [f64; 2] },
    /// `feOffset`, in device pixels.
    Offset { input: Input, offset: [f64; 2] },
    /// `feDropShadow`: the input over its alpha blurred, offset, and
    /// filled with a straight sRGB-encoded colour whose alpha includes
    /// `flood-opacity`.
    DropShadow {
        input: Input,
        sigma: [f64; 2],
        offset: [f64; 2],
        color: Color,
    },
    /// `feFlood`: a straight sRGB-encoded colour whose alpha includes
    /// `flood-opacity`.
    Flood { color: Color },
    Composite {
        input: Input,
        input2: Input,
        operator: Operator,
    },
    /// `feMerge`: its inputs source-over in order, the first at the
    /// bottom.
    Merge { inputs: Vec<Input> },
    /// `feColorMatrix`: the 4 × 5 matrix, row by row, on unpremultiplied
    /// `[r, g, b, a, 1]`.
    ColorMatrix { input: Input, matrix: [f32; 20] },
    /// `feBlend`: the input blended as the source onto the second input.
    Blend {
        input: Input,
        input2: Input,
        mode: Mode,
    },
    /// Its input unchanged.
    Pass { input: Input },
    /// Transparent black, which holds no pixels.
    Transparent,
}

impl Filter {
    /// The pixels of its source that those `used` of its result come from,
    /// each `[x0, y0, x1, y1]`: no others change any of them. O(p + i) for p
    /// primitives and their i inputs.
    pub(crate) fn source(&self, used: [i32; 4]) -> [i32; 4] {
        let region = Bounds::new(self.region);
        self.spans(region, Bounds::new(used))[0].edges()
    }

    /// The pixels its result may paint, for a source that paints `ink`, each
    /// `[x0, y0, x1, y1]`. O(p + i) for p primitives and their i inputs.
    pub(crate) fn painted(&self, ink: [i32; 4]) -> [i32; 4] {
        self.ink(Bounds::new(ink)).edges()
    }

    /// How many inputs its primitives have in all. O(p + i) for p primitives
    /// and their i inputs.
    pub(super) fn inputs(&self) -> usize {
        let count = |primitive: &Primitive| inputs(&primitive.kind).len();
        self.primitives.iter().map(count).sum()
    }

    /// The pixels its images hold for the pixels `used` of its result, of a
    /// source that paints `ink`: the source's, and each primitive's result's, those
    /// where it may be other than transparent and what reads it uses it. O(p + i) for p
    /// primitives and their i inputs.
    pub(super) fn spans(&self, ink: Bounds, used: Bounds) -> Vec<Bounds> {
        let mut spans = self.backward(used, &self.inks(ink));
        spans[0] = spans[0].intersect(&ink);
        spans
    }

    /// The pixels its result may paint, of a source that paints `ink`.
    /// O(p + i) for p primitives and their i inputs.
    pub(super) fn ink(&self, ink: Bounds) -> Bounds {
        self.inks(ink).pop().unwrap_or_default()
    }

    /// The pixels each primitive's result may paint, of a source that paints
    /// `ink`. O(p + i) for p primitives and their i inputs.
    fn inks(&self, ink: Bounds) -> Vec<Bounds> {
        let region = Bounds::new(self.region);
        let ink = ink.intersect(&region);
        let mut inks: Vec<Bounds> = Vec::with_capacity(self.primitives.len());
        for primitive in &self.primitives {
            let of = |input: &Input| match input {
                Input::Source | Input::SourceAlpha => ink,
                Input::Result(i) => inks.get(*i).copied().unwrap_or_default(),
            };
            let clear = [0.0; 4];
            let painted = match &primitive.kind {
                Kind::Blur { input, sigma } => Blur::new(*sigma).around(of(input)),
                Kind::Offset { input, offset } => onto(of(input), *offset),
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    ..
                } => {
                    let shadow = Blur::new(*sigma).around(of(input));
                    of(input).union(&onto(shadow.intersect(&region), *offset))
                }
                Kind::Flood { .. } => region,
                Kind::Composite {
                    input,
                    input2,
                    operator,
                } => match operator {
                    Operator::Mode(mode) => painted(*mode, of(input), of(input2)),
                    Operator::Arithmetic(k) if arithmetic(*k, clear, clear) == clear => {
                        of(input).union(&of(input2))
                    }
                    Operator::Arithmetic(_) => region,
                },
                Kind::Merge { inputs } => inputs
                    .iter()
                    .fold(Bounds::EMPTY, |all, input| all.union(&of(input))),
                Kind::ColorMatrix { input, matrix } if color_matrix(matrix, clear) == clear => {
                    of(input)
                }
                Kind::ColorMatrix { .. } => region,
                Kind::Blend {
                    input,
                    input2,
                    mode,
                } => painted(*mode, of(input), of(input2)),
                Kind::Pass { input } => of(input),
                Kind::Transparent => Bounds::EMPTY,
            };
            inks.push(
                painted
                    .intersect(&Bounds::new(primitive.subregion))
                    .intersect(&region),
            );
        }
        inks
    }

    /// The pixels of each image that `used` of the filter's result comes
    /// from, the source's and each primitive's among those of `within`. O(p + i) for p
    /// primitives and their i inputs.
    fn backward(&self, used: Bounds, within: &[Bounds]) -> Vec<Bounds> {
        let mut spans = vec![Bounds::EMPTY; self.primitives.len() + 1];
        if let Some(last) = spans[1..].last_mut() {
            *last = used;
        }
        for (index, primitive) in self.primitives.iter().enumerate().rev() {
            let target = spans[index + 1].intersect(&within[index]);
            spans[index + 1] = target;
            if target.is_empty() {
                continue;
            }
            let mut read = |input: &Input, bounds: Bounds| {
                if let Some(image) = input.image().filter(|&image| image <= index) {
                    spans[image] = spans[image].union(&bounds);
                }
            };
            match &primitive.kind {
                Kind::Blur { input, sigma } => read(input, Blur::new(*sigma).around(target)),
                Kind::Offset { input, offset } => read(input, under(target, *offset)),
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    ..
                } => {
                    read(input, target);
                    read(input, Blur::new(*sigma).around(under(target, *offset)));
                }
                kind => inputs(kind).iter().for_each(|input| read(input, target)),
            }
        }
        spans
    }
}

/// The images a filter makes of some pixels, in an order in which each reads those
/// before it, the group's content first. All are made together, a few rows at a time.
#[derive(Debug)]
pub(super) struct Flow<'a> {
    nodes: Vec<Node<'a>>,
    reads: Vec<Read>,
    /// The first row that anything asks for, a multiple of [`ROWS`].
    start: i64,
    /// Whether any node splits its live range into an early (blur) cursor and
    /// a late (direct) cursor so wide delays do not buffer `O(width × σ)` rows.
    split: bool,
}

/// One of the images.
#[derive(Debug)]
struct Node<'a> {
    /// The pixels it holds; it is transparent past them.
    window: Bounds,
    space: Space,
    does: Does<'a>,
    /// Those of the flow's reads that it does.
    reads: Range<usize>,
    /// `[ahead, kept]`: how many rows past those asked for it is made, and from which
    /// on it is still read then, both multiples of [`ROWS`]; `None` where nothing
    /// reads it.
    live: Option<[i64; 2]>,
    /// The last node that reads this image, 0 if none.
    last: usize,
    /// Whether this node's RGB planes are guaranteed identically `0.0` so a
    /// downstream blur only needs to blur channel 3 (alpha).
    alpha_only: bool,
    /// Secondary `[ahead, kept]` live range when reads split across a wide gap
    /// (`> 2 × BAND`), rematerialising `Source` (and pure-pointwise nodes
    /// derived from it) on a second streaming cursor.
    late_live: Option<[i64; 2]>,
}

impl Node<'_> {
    /// Whether no row of it is read in a later step. O(1).
    fn once(&self, at: usize, last: usize, whole: bool) -> bool {
        at < last
            && !(at == 0 && whole)
            && self.late_live.is_none()
            && self.live.is_some_and(|[ahead, kept]| ahead == kept)
    }
}

/// An image that another is made of: none reads as transparent.
#[derive(Clone, Copy, Debug)]
struct Read {
    image: Option<usize>,
    /// Whether only its alpha is read, with black colour.
    alpha: bool,
    /// How far it is moved.
    by: [i32; 2],
    /// Whether this read draws from the target node's `late_live` cursor.
    late: bool,
}

/// What makes the pixels of an image, of those that it reads.
#[derive(Debug)]
enum Does<'a> {
    /// The group draws them.
    Source,
    /// All are of this colour.
    Fill(Pixel),
    /// A blur, and what it takes.
    Blur(Pass, After),
    /// Each composited onto those before it.
    Merge,
    /// Fused `feDropShadow`: tints alpha-only first read by this premultiplied
    /// colour and composites the second read `SourceOver` it in one pass.
    DropShadow(Pixel),
    /// The sum of these parts of each.
    Sum(Vec<f32>),
    /// The first onto the second.
    Onto(Mode),
    /// A single read copied/shifted without blending or clamping.
    Move,
    /// `feComposite`'s arithmetic operator of both.
    Arithmetic([f32; 4]),
    Matrix(&'a [f32; 20]),
    /// Each converted from the space of the one read.
    Convert(Space),
}

impl<'a> Flow<'a> {
    /// What `filter` does over the pixels `spans` of its images ([`Filter::spans`]), for
    /// a group and its layer below in `space`; and the pixel operations it takes. `None`
    /// where the result is empty. O(p + i) for its p primitives and their i inputs.
    pub fn new(filter: &'a Filter, spans: &[Bounds], space: Space) -> (Option<Flow<'a>>, u64) {
        let mut making = Making {
            flow: Flow {
                nodes: Vec::with_capacity(spans.len()),
                reads: Vec::new(),
                start: 0,
                split: false,
            },
            others: Vec::new(),
            work: 0,
        };
        let source = making.node(spans[0], space, Does::Source, &[]);
        let mut images = vec![Some(source)];
        for (primitive, &target) in filter.primitives.iter().zip(&spans[1..]) {
            let image = if target.is_empty() {
                None
            } else {
                making.primitive(filter, primitive, target, &images)
            };
            images.push(image);
        }
        let last = images.last().copied().flatten();
        let last = last
            .filter(|_| images.len() > 1)
            .map(|last| making.converted(last, space));
        let Making { mut flow, work, .. } = making;
        let Some(last) = last else {
            return (None, work);
        };
        flow.nodes.truncate(last + 1);
        flow.plan();
        (Some(flow), work)
    }

    /// Finds how far each image is ahead of the last, which nothing is, and which of
    /// its rows are kept, then fuses single-consumer `AlphaScale` nodes and splits
    /// wide blur-fed live ranges. O(n(n + r) + r log r) for n images and r reads.
    fn plan(&mut self) {
        let side = ROWS as i64;
        let floor = |row: i64| row.div_euclid(side) * side;
        let ceil = |row: i64| floor(row.saturating_add(side - 1));
        if let Some(last) = self.nodes.last_mut() {
            last.live = Some([0, 0]);
        }
        for at in (0..self.nodes.len()).rev() {
            let (before, after) = self.nodes.split_at_mut(at);
            let node = &after[0];
            let Some([ahead, _]) = node.live else {
                continue;
            };
            // A blur reads each row once, those that it needs.
            let past = match &node.does {
                Does::Blur(pass, _) => i64::from(pass.past()),
                _ => 0,
            };
            for read in &self.reads[node.reads.clone()] {
                let Some(image) = read.image else {
                    continue;
                };
                let row = ahead
                    .saturating_sub(i64::from(read.by[1]))
                    .saturating_add(past);
                let image = &mut before[image];
                image.last = image.last.max(at);
                image.live = Some(match image.live {
                    None => [ceil(row), floor(row)],
                    Some([ahead, kept]) => [ahead.max(ceil(row)), kept.min(floor(row))],
                });
            }
        }
        let first = self.nodes.iter().filter_map(|node| {
            let [ahead, _] = node.live?;
            (!node.window.is_empty()).then(|| i64::from(node.window.y0).saturating_sub(ahead))
        });
        self.start = floor(first.min().unwrap_or(0));

        // Skip Phase 1b (blur+AlphaScale fusion) and Phase 2 (blur live-range
        // splitting) when no node in this flow is a blur.
        if !self
            .nodes
            .iter()
            .any(|node| matches!(node.does, Does::Blur(..)))
        {
            return;
        }

        let n = self.nodes.len();
        let last = n.saturating_sub(1);
        // Phase 1b: fuse a single-consumer `AlphaScale` `feColorMatrix` directly
        // into a preceding alpha-only `Does::Blur(_, After::Clamp)`. O(n + r).
        let mut refs = vec![0usize; n];
        for read in &self.reads {
            if let Some(img) = read.image {
                refs[img] += 1;
            }
        }
        for at in 1..last {
            if self.nodes[at].live.is_none() {
                continue;
            }
            let Does::Matrix(m) = self.nodes[at].does else {
                continue;
            };
            let MatrixKind::AlphaScale(s) = MatrixKind::classify(m) else {
                continue;
            };
            let rr = self.nodes[at].reads.clone();
            if rr.len() != 1 {
                continue;
            }
            let r = self.reads[rr.start];
            let Some(img) = r.image else {
                continue;
            };
            if refs[img] != 1 || r.by != [0, 0] {
                continue;
            }
            let same_space = self.nodes[img].space == self.nodes[at].space;
            let fits =
                self.nodes[img].window.intersect(&self.nodes[at].window) == self.nodes[img].window;
            if !same_space || !fits {
                continue;
            }
            if let Does::Blur(pass, After::Clamp) = &self.nodes[img].does
                && pass.components() == (3..4)
            {
                let pass = pass.clone();
                self.nodes[img].does = Does::Blur(pass, After::Scale(s));
                self.nodes[img].live = self.nodes[at].live;
                self.nodes[img].last = self.nodes[at].last;
                self.nodes[at].live = None;
                for read in &mut self.reads {
                    if read.image == Some(at) {
                        read.image = Some(img);
                    }
                }
            }
        }

        // Phase 2: split wide live ranges on `Source` and pure-pointwise nodes
        // derived from it (e.g. Figma `hardAlpha` and drop/inner shadows) so
        // wide blurs do not buffer `O(width × σ)` rows. O(n + r).
        let mut splittable = vec![false; n];
        if n > 0 && matches!(self.nodes[0].does, Does::Source) {
            splittable[0] = true;
        }
        for at in 1..last {
            let node = &self.nodes[at];
            let pointwise = matches!(
                node.does,
                Does::Matrix(_) | Does::Convert(_) | Does::Fill(_)
            ) || matches!(node.does, Does::Move);
            if pointwise
                && self.reads[node.reads.clone()]
                    .iter()
                    .all(|r| r.by == [0, 0] && r.image.is_none_or(|img| splittable[img]))
            {
                splittable[at] = true;
            }
        }
        let mut feeds_blur = vec![false; n];
        for at in (0..n).rev() {
            let is_blur = matches!(self.nodes[at].does, Does::Blur(..)) || feeds_blur[at];
            if is_blur {
                for read in &self.reads[self.nodes[at].reads.clone()] {
                    if let Some(img) = read.image {
                        feeds_blur[img] = true;
                    }
                }
            }
        }
        let min_gap = 2 * BAND as i64;
        for at in (0..last).rev() {
            if !splittable[at]
                || !feeds_blur[at]
                || self.nodes[at].live.is_none()
                || self.nodes[at].window.is_empty()
            {
                continue;
            }
            // Collect `(read_index_opt, demanded_row)` for every consumer of `at`.
            // A consumer only reads upstream when new rows of `c` are created:
            // `c_ahead - by + past` for its main pass, plus `c_late_ahead - by`
            // if `c` itself split (`None` marks a late-eval demand).
            let mut demands: Vec<(Option<usize>, i64)> = Vec::new();
            for c in (at + 1)..n {
                let cnode = &self.nodes[c];
                let Some([c_ahead, _]) = cnode.live else {
                    continue;
                };
                let past = match &cnode.does {
                    Does::Blur(pass, _) => i64::from(pass.past()),
                    _ => 0,
                };
                for r_idx in cnode.reads.clone() {
                    let read = self.reads[r_idx];
                    if read.image != Some(at) {
                        continue;
                    }
                    let row = c_ahead
                        .saturating_sub(i64::from(read.by[1]))
                        .saturating_add(past);
                    demands.push((Some(r_idx), row));
                    if let Some([c_late_ahead, _]) = cnode.late_live {
                        let lrow = c_late_ahead.saturating_sub(i64::from(read.by[1]));
                        demands.push((None, lrow));
                    }
                }
            }
            if demands.is_empty() {
                continue;
            }
            demands.sort_unstable_by_key(|&(_, row)| row);
            let widen = |node: &mut Node, lo: i64, hi: i64| {
                if let Some([ahead, kept]) = node.live {
                    node.live = Some([ahead.max(ceil(hi)), kept.min(floor(lo))]);
                }
            };
            let (lo, hi) = (demands[0].1, demands.last().expect("non-empty").1);
            if demands.len() < 2 {
                widen(&mut self.nodes[at], lo, hi);
                continue;
            }
            let mut best_gap = 0_i64;
            let mut split_at = 0usize;
            for i in 1..demands.len() {
                let gap = demands[i].1.saturating_sub(demands[i - 1].1);
                if gap > best_gap {
                    best_gap = gap;
                    split_at = i;
                }
            }
            if best_gap <= min_gap {
                widen(&mut self.nodes[at], lo, hi);
                continue;
            }
            let late_min = floor(lo);
            let late_max = ceil(demands[split_at - 1].1);
            let early_min = floor(demands[split_at].1);
            let early_max = ceil(hi);
            // Do not split if any child's `late_eval` demand lands in the early
            // half: `Read::look` routes `late_eval` to `late_images[at]` whenever
            // `at` is split, so keep `at` unsplit and widen its live range instead.
            let late_in_early = demands[split_at..].iter().any(|&(r, _)| r.is_none());
            if early_min <= late_max || late_in_early {
                widen(&mut self.nodes[at], lo, hi);
                continue;
            }
            // Only split if two tiny live ranges strictly beat the single span.
            let old_span = early_max.saturating_sub(late_min);
            let new_span = early_max
                .saturating_sub(early_min)
                .saturating_add(late_max.saturating_sub(late_min))
                .saturating_add(BAND as i64);
            if new_span >= old_span {
                widen(&mut self.nodes[at], lo, hi);
                continue;
            }
            let node = &mut self.nodes[at];
            node.live = Some([early_max, early_min]);
            node.late_live = Some([late_max, late_min]);
            for &(r_opt, _) in &demands[..split_at] {
                if let Some(r_idx) = r_opt {
                    self.reads[r_idx].late = true;
                }
            }
            self.split = true;
        }
    }

    /// Whether this flow splits any wide live range across two cursors. O(1).
    pub(super) fn is_split(&self) -> bool {
        self.split
    }

    /// The pixels of its result, all others being transparent. O(1).
    pub fn window(&self) -> Bounds {
        self.nodes.last().map_or(Bounds::EMPTY, |node| node.window)
    }

    /// The pixels of the group's content that it reads. O(1).
    pub fn source(&self) -> Bounds {
        let source = &self.nodes[0];
        if source.live.is_none() {
            Bounds::EMPTY
        } else {
            source.window
        }
    }

    /// If this flow is solely a whole-pixel move of its source (same space,
    /// full colour, no blur or other primitives), returns `(offset, window)`.
    /// O(1).
    pub(super) fn direct_move(&self) -> Option<([i32; 2], Bounds)> {
        if self.nodes.len() != 2 {
            return None;
        }
        let (src, dst) = (&self.nodes[0], &self.nodes[1]);
        if !matches!(src.does, Does::Source) || !matches!(dst.does, Does::Move) {
            return None;
        }
        if dst.space != src.space || dst.reads.len() != 1 {
            return None;
        }
        let read = self.reads[dst.reads.start];
        if read.image != Some(0) || read.alpha {
            return None;
        }
        Some((read.by, dst.window))
    }

    /// The most bytes that its images take, and its blurs work in, with all rows of the
    /// source at once if `whole`. O(n) for its n images.
    pub fn bytes(&self, whole: bool) -> u64 {
        let last = self.nodes.len().saturating_sub(1);
        let tiles = |at: usize, node: &Node, [ahead, kept]: [i64; 2]| {
            let [across, down] = places(&node.window);
            let rows = (BAND as i64).saturating_add(ahead.saturating_sub(kept));
            let rows = (rows / ROWS as i64).saturating_add(1) as u64;
            let rows = if whole && at == 0 {
                down.len() as u64
            } else {
                (down.len() as u64).min(rows)
            };
            (across.len() as u64)
                .saturating_mul(rows)
                .saturating_mul(size_of::<Pixels>() as u64)
        };
        let (mut kept, mut live, mut peak) = (0_u64, 0_u64, 0_u64);
        let mut freed = vec![0_u64; self.nodes.len()];
        for (at, node) in self.nodes.iter().enumerate() {
            let Some(range) = node.live else {
                continue;
            };
            if let Does::Blur(pass, _) = &node.does {
                kept = kept.saturating_add(pass.bytes());
            }
            let bytes = if let Some(late_range) = node.late_live {
                if whole {
                    tiles(at, node, [range[0], late_range[1]])
                } else {
                    tiles(at, node, range).saturating_add(tiles(at, node, late_range))
                }
            } else {
                tiles(at, node, range)
            };
            if node.once(at, last, whole) {
                live = live.saturating_add(bytes);
                peak = peak.max(live);
                if node.last > at {
                    freed[node.last] = freed[node.last].saturating_add(bytes);
                } else {
                    live = live.saturating_sub(bytes);
                }
            } else {
                kept = kept.saturating_add(bytes);
            }
            live = live.saturating_sub(freed[at]);
        }
        kept.saturating_add(peak)
    }
}

/// A [`Flow`] being made.
struct Making<'a> {
    flow: Flow<'a>,
    /// For each image, the one that has it in the other space, once something reads it
    /// there.
    others: Vec<Option<usize>>,
    work: u64,
}

impl<'a> Making<'a> {
    /// Adds an image of the pixels `window`; its place among all. O(r) for its r reads.
    fn node(&mut self, window: Bounds, space: Space, does: Does<'a>, reads: &[Read]) -> usize {
        let first = self.flow.reads.len();
        self.flow.reads.extend(reads);
        let alpha_only = match &does {
            Does::Matrix(m) => matches!(MatrixKind::classify(m), MatrixKind::AlphaScale(_)),
            Does::Move | Does::Sum(_) => {
                !reads.is_empty()
                    && reads
                        .iter()
                        .all(|r| r.alpha || r.image.is_some_and(|i| self.flow.nodes[i].alpha_only))
            }
            Does::Blur(pass, _) => pass.components() == (3..4),
            _ => false,
        };
        self.flow.nodes.push(Node {
            window,
            space,
            does,
            reads: first..first + reads.len(),
            live: None,
            last: 0,
            alpha_only,
            late_live: None,
        });
        self.others.push(None);
        self.flow.nodes.len() - 1
    }

    /// The image `image` in `space`. O(1).
    fn converted(&mut self, image: usize, space: Space) -> usize {
        let &Node {
            window, space: own, ..
        } = &self.flow.nodes[image];
        if own == space {
            return image;
        }
        if let Some(other) = self.others[image] {
            return other;
        }
        self.work = self.work.saturating_add(worked(&window));
        let read = Read {
            image: Some(image),
            alpha: false,
            by: [0; 2],
            late: false,
        };
        let other = self.node(window, space, Does::Convert(own), &[read]);
        self.others[image] = Some(other);
        other
    }

    /// The result of `primitive` of `filter` over the pixels `target`, made of
    /// `images`, the source and each result before it; `None` where it is empty. O(i)
    /// for its i inputs.
    fn primitive(
        &mut self,
        filter: &Filter,
        primitive: &'a Primitive,
        target: Bounds,
        images: &[Option<usize>],
    ) -> Option<usize> {
        // Mixing its inputs into its result, up to four times one that moves by a
        // fraction of a pixel, and reading each.
        let (mix, keeps) = match primitive.kind {
            Kind::Blend { mode, .. } => (mode.work(), false),
            Kind::Offset { offset, .. } => {
                let steps = steps(offset).count() as u64;
                (steps, steps == 1)
            }
            Kind::DropShadow { offset, .. } => (steps(offset).count() as u64, false),
            Kind::Pass { .. } => (1, true),
            _ => (1, false),
        };
        let count = mix + inputs(&primitive.kind).len() as u64;
        self.work = (self.work).saturating_add(worked(&target).saturating_mul(count));
        // An offset by whole pixels and a pass keep their input's space.
        let mut read = |input: Input| {
            let image = input.image().and_then(|image| *images.get(image)?);
            let alpha = input == Input::SourceAlpha;
            let keeps = alpha || keeps;
            Read {
                image: image.map(|image| match keeps {
                    true => image,
                    false => self.converted(image, primitive.space),
                }),
                alpha,
                by: [0; 2],
                late: false,
            }
        };
        let (does, reads) = match &primitive.kind {
            Kind::Blur { input, sigma } => {
                let from = read(*input);
                return self.blur(from, *sigma, target, primitive.space, After::Clamp);
            }
            Kind::Offset { input, offset } => {
                let from = read(*input);
                let space = from.image.map(|image| self.flow.nodes[image].space);
                return self.moved(from, *offset, target, space.unwrap_or(primitive.space));
            }
            Kind::DropShadow {
                input,
                sigma,
                offset,
                color,
            } => {
                let from = read(*input);
                let alpha = Read {
                    alpha: true,
                    ..from
                };
                let shadowed = under(target, *offset).intersect(&Bounds::new(filter.region));
                let premul = premultiply(*color, primitive.space);
                let blurred = self.blur(alpha, *sigma, shadowed, primitive.space, After::Clamp);
                let shadow = Read {
                    image: blurred,
                    alpha: false,
                    by: [0; 2],
                    late: false,
                };
                let below = match whole(*offset) {
                    Some(by) => Read { by, ..shadow },
                    None => {
                        let around = blurred.map(|image| self.flow.nodes[image].window);
                        let around = onto(around.unwrap_or_default(), *offset);
                        let window = around.intersect(&target);
                        let image = self.moved(shadow, *offset, window, primitive.space);
                        Read { image, ..shadow }
                    }
                };
                (Does::DropShadow(premul), vec![below, from])
            }
            Kind::Flood { color } => {
                let color = premultiply(*color, Space::Srgb);
                return Some(self.node(target, Space::Srgb, Does::Fill(color), &[]));
            }
            Kind::Composite {
                input,
                input2,
                operator,
            } => {
                let does = match operator {
                    Operator::Mode(mode) => Does::Onto(*mode),
                    Operator::Arithmetic(k) => Does::Arithmetic(*k),
                };
                (does, vec![read(*input), read(*input2)])
            }
            Kind::Blend {
                input,
                input2,
                mode,
            } => {
                let (above, below) = (read(*input), read(*input2));
                let fits = |img: usize| {
                    self.flow.nodes[img].window.intersect(&target) == self.flow.nodes[img].window
                };
                match (above.image, below.image) {
                    (Some(img), None) if !above.alpha && mode.keeps_backdrop() && fits(img) => {
                        return Some(img);
                    }
                    (None, Some(img)) if !below.alpha && mode.keeps_backdrop() && fits(img) => {
                        return Some(img);
                    }
                    (None, None) => return None,
                    _ => (Does::Onto(*mode), vec![above, below]),
                }
            }
            Kind::Merge { inputs } => {
                let reads = inputs.iter().map(|input| read(*input));
                (Does::Merge, reads.collect())
            }
            Kind::ColorMatrix { input, matrix } => (Does::Matrix(matrix), vec![read(*input)]),
            Kind::Pass { input } => {
                let from = read(*input);
                let space = from.image.map(|image| self.flow.nodes[image].space);
                return self.moved(from, [0.0; 2], target, space.unwrap_or(primitive.space));
            }
            Kind::Transparent => return None,
        };
        Some(self.node(target, primitive.space, does, &reads))
    }

    /// The image of `read` moved by `offset`, over the pixels `target`. O(1).
    fn moved(
        &mut self,
        read: Read,
        offset: [f64; 2],
        target: Bounds,
        space: Space,
    ) -> Option<usize> {
        if target.is_empty() {
            return None;
        }
        if let Some(by) = whole(offset) {
            return Some(self.node(target, space, Does::Move, &[Read { by, ..read }]));
        }
        let reads: Vec<Read> = steps(offset).map(|(by, _)| Read { by, ..read }).collect();
        let shares = steps(offset).map(|(_, share)| share).collect();
        Some(self.node(target, space, Does::Sum(shares), &reads))
    }

    /// The image of `read` blurred by `sigma`, over the pixels of `target` in its
    /// reach. O(1).
    fn blur(
        &mut self,
        read: Read,
        sigma: [f64; 2],
        target: Bounds,
        space: Space,
        after: After,
    ) -> Option<usize> {
        let (blur, window) = (Blur::new(sigma), self.flow.nodes[read.image?].window);
        let target = blur.around(window).intersect(&target);
        if target.is_empty() {
            return None;
        }
        if blur.is_none() {
            return Some(self.node(target, space, Does::Merge, &[read]));
        }
        let is_alpha = read.alpha || self.flow.nodes[read.image?].alpha_only;
        let components = if is_alpha { 3..4 } else { 0..4 };
        let ink = blur.around(target).intersect(&window);
        let pass = Pass::new(blur, components, ink, target);
        self.work = self.work.saturating_add(pass.operations());
        Some(self.node(target, space, Does::Blur(pass, after), &[read]))
    }
}

/// Return value of [`Running::run_direct_move`].
pub(super) type DirectMove<'r, 'a> = (&'r mut Tiles<'a>, [i32; 2], Bounds);

/// The images of a [`Flow`] while their rows come and go.
#[derive(Debug)]
pub(super) struct Running<'a> {
    images: Vec<Tiles<'a>>,
    /// The first row of tiles past those each image has held.
    ends: Vec<i32>,
    /// Secondary late-cursor tile buffers for nodes with `late_live.is_some()`.
    late_images: Vec<Option<Tiles<'a>>>,
    /// First row of tiles past those each late image has held.
    late_ends: Vec<i32>,
    /// Tiles freed once read only in the step that made them.
    spare: Vec<Tiles<'a>>,
    /// Those that are blurs.
    blurs: Vec<Option<Box<Blurring>>>,
    /// The rows of the result before it are made.
    y: i64,
}

impl<'a> Running<'a> {
    /// The images of `flow` without any rows. O(n + w) for its n images, and the w
    /// columns that blurs read and write.
    pub fn new(flow: &Flow) -> Running<'a> {
        let image = |node: &Node| {
            let mut tiles = Tiles::default();
            tiles.begin(node.window);
            tiles
        };
        let end = |node: &Node| places(&node.window)[1].start;
        let late_image = |node: &Node| {
            node.late_live.map(|_| {
                let mut tiles = Tiles::default();
                tiles.begin(node.window);
                tiles
            })
        };
        let blur = |node: &Node| match &node.does {
            Does::Blur(pass, after) if node.live.is_some() => {
                Some(Box::new(Blurring::new(pass.clone(), *after)))
            }
            _ => None,
        };
        Running {
            images: flow.nodes.iter().map(image).collect(),
            ends: flow.nodes.iter().map(end).collect(),
            late_images: if flow.split {
                flow.nodes.iter().map(late_image).collect()
            } else {
                Vec::new()
            },
            late_ends: if flow.split {
                flow.nodes.iter().map(end).collect()
            } else {
                Vec::new()
            },
            spare: Vec::new(),
            blurs: flow.nodes.iter().map(blur).collect(),
            y: flow.start,
        }
    }

    /// Draws the source image of a pure whole-pixel move flow for `rows`,
    /// returning `(source_tiles, by, moved_window)`. Skips allocating and
    /// populating the intermediate offset tile layer. O(p) for the p pixels drawn.
    pub(super) fn run_direct_move(
        &mut self,
        flow: &Flow<'a>,
        rows: Range<i32>,
        whole: bool,
        mut draw: impl FnMut(&mut Tiles<'a>, Bounds) -> Result<(), Error>,
    ) -> Result<Option<DirectMove<'_, 'a>>, Error> {
        let Some((by, moved_window)) = flow.direct_move() else {
            return Ok(None);
        };
        let src = &flow.nodes[0];
        let side = super::tiles::ROWS as i64;
        let start_y = (i64::from(rows.start) - i64::from(by[1]))
            .div_euclid(side)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let end_y = if whole {
            i32::MAX
        } else {
            (i64::from(rows.end) - i64::from(by[1])).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                as i32
        };
        let new = self.images[0].flow(start_y, end_y);
        self.ends[0] = self.images[0].down_end();
        if !new.is_empty() {
            let part = Bounds {
                y0: src.window.y0.max(new.start * super::tiles::ROWS as i32),
                y1: src
                    .window
                    .y1
                    .min(new.end.saturating_mul(super::tiles::ROWS as i32)),
                ..src.window
            };
            draw(&mut self.images[0], part)?;
            self.images[0].settle(new);
        }
        Ok(Some((&mut self.images[0], by, moved_window)))
    }

    /// The result of `flow` in `rows`, past those it was asked for before,
    /// calling `draw(is_late, image, part)` so split flows can drive a second
    /// independent source cursor when `is_late` is `true`. O(p).
    pub fn run_split(
        &mut self,
        flow: &Flow<'a>,
        rows: Range<i32>,
        whole: bool,
        mut draw: impl FnMut(bool, &mut Tiles<'a>, Bounds) -> Result<(), Error>,
    ) -> Result<&mut Tiles<'a>, Error> {
        let side = ROWS as i64;
        let last = flow.nodes.len() - 1;
        let rows_end = i64::from(rows.end);
        let split = flow.split && !whole;
        while self.y < rows_end {
            let done = self.y;
            // Past the rows with which nothing is made, and no further than asked for but
            // for the rest of a row of tiles.
            let from = self.next(flow, split).max(done).div_euclid(side) * side;
            let to = ((rows_end - 1).div_euclid(side) + 1) * side;
            self.y = from.saturating_add(BAND as i64).min(to);
            for (at, node) in flow.nodes.iter().enumerate() {
                let Some([ahead, kept]) = node.live else {
                    continue;
                };
                if node.once(at, last, whole) {
                    let mut tiles = self.spare.pop().unwrap_or_default();
                    tiles.resume(node.window, self.ends[at]);
                    self.images[at] = tiles;
                }
                let start = if at == last {
                    i64::from(rows.start)
                } else if !split && let Some([_, late_kept]) = node.late_live {
                    done.saturating_add(late_kept)
                } else {
                    done.saturating_add(kept)
                };
                let end = if at == 0 && whole {
                    i64::from(i32::MAX)
                } else {
                    self.y.saturating_add(ahead)
                };
                let (before, images) = self.images.split_at_mut(at);
                let image = &mut images[0];
                let start_tile = start
                    .div_euclid(side)
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32;
                let end_pixel = end.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                let new = image.flow(start_tile, end_pixel);
                self.ends[at] = image.down_end();
                let reads = &flow.reads[node.reads.clone()];
                let late_before = if split {
                    &self.late_images[..at]
                } else {
                    &[][..]
                };
                if let Some(blur) = &mut self.blurs[at] {
                    if let Some(from) = reads[0].image {
                        let src_tiles = if split && reads[0].late {
                            late_before
                                .get(from)
                                .and_then(Option::as_ref)
                                .unwrap_or(&before[from])
                        } else {
                            &before[from]
                        };
                        blur.run(Kernel::chosen(), src_tiles, image, end);
                    }
                } else if !new.is_empty() {
                    if matches!(node.does, Does::Source) {
                        let part = Bounds {
                            y0: node.window.y0.max(new.start * ROWS as i32),
                            y1: node.window.y1.min(new.end.saturating_mul(ROWS as i32)),
                            ..node.window
                        };
                        draw(false, image, part)?;
                        image.settle(new);
                    } else {
                        let kernel = Kernel::chosen();
                        kernel.run(Points {
                            kernel,
                            node,
                            reads,
                            before,
                            late_before,
                            late_eval: false,
                            image,
                            rows: new,
                        });
                    }
                }
                if split
                    && let Some([late_ahead, late_kept]) = node.late_live
                    && let (late_prev, late_rest) = self.late_images.split_at_mut(at)
                    && let Some(late_img) = late_rest[0].as_mut()
                {
                    let lstart = done.saturating_add(late_kept);
                    let lend = self.y.saturating_add(late_ahead);
                    let lstart_tile = lstart
                        .div_euclid(side)
                        .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                        as i32;
                    let lend_pixel = lend.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                    let lnew = late_img.flow(lstart_tile, lend_pixel);
                    self.late_ends[at] = late_img.down_end();
                    if !lnew.is_empty() {
                        if matches!(node.does, Does::Source) {
                            let part = Bounds {
                                y0: node.window.y0.max(lnew.start * ROWS as i32),
                                y1: node.window.y1.min(lnew.end.saturating_mul(ROWS as i32)),
                                ..node.window
                            };
                            draw(true, late_img, part)?;
                            late_img.settle(lnew);
                        } else {
                            let kernel = Kernel::chosen();
                            kernel.run(Points {
                                kernel,
                                node,
                                reads,
                                before,
                                late_before: late_prev,
                                late_eval: true,
                                image: late_img,
                                rows: lnew,
                            });
                        }
                    }
                }
                for read in reads {
                    if let Some(i) = read.image
                        && !read.late
                        && flow.nodes[i].last == at
                        && flow.nodes[i].once(i, last, whole)
                        && !self.images[i].window().is_empty()
                    {
                        let mut tiles = std::mem::take(&mut self.images[i]);
                        tiles.reset(Bounds::EMPTY);
                        self.spare.push(tiles);
                    }
                }
            }
        }
        Ok(&mut self.images[last])
    }

    /// The row of the result with which something is next made or read. O(n) for its n
    /// images.
    fn next(&self, flow: &Flow, split: bool) -> i64 {
        let mut earliest = i64::MAX;
        for (at, node) in flow.nodes.iter().enumerate() {
            let Some([ahead, _]) = node.live else {
                continue;
            };
            let made = i64::from(self.ends[at]) * ROWS as i64;
            let own = if made < i64::from(node.window.y1) {
                made
            } else {
                i64::MAX
            };
            let read = self.blurs[at].as_ref().map_or(i64::MAX, |blur| blur.next());
            earliest = earliest.min(own.min(read).saturating_sub(ahead));
            if split && let Some([late_ahead, _]) = node.late_live {
                let lmade = i64::from(self.late_ends[at]) * ROWS as i64;
                if lmade < i64::from(node.window.y1) {
                    earliest = earliest.min(lmade.saturating_sub(late_ahead));
                }
            }
        }
        earliest
    }
}

/// Makes the tiles of an image that has its pixels of those of others alone. O(p r)
/// for their p pixels and r reads.
struct Points<'r, 'a> {
    kernel: Kernel,
    node: &'r Node<'a>,
    reads: &'r [Read],
    before: &'r [Tiles<'a>],
    late_before: &'r [Option<Tiles<'a>>],
    late_eval: bool,
    image: &'r mut Tiles<'a>,
    /// The rows of tiles.
    rows: Range<i32>,
}

impl Task for Points<'_, '_> {
    #[inline(always)]
    fn run(self) {
        let [across, _] = places(&self.node.window);
        for y in self.rows.clone() {
            for x in across.clone() {
                let mut own = [CLEAR; COLUMNS * ROWS];
                let count = self.tile([x, y], &mut own);
                self.image.put([x, y], &mut own, count);
            }
        }
    }
}

impl Points<'_, '_> {
    /// Makes the first blocks of `own` those of a tile; how many there are: one where
    /// all are like it. O(r) for r reads.
    #[inline(always)]
    fn tile(&self, place: Place, own: &mut Pixels) -> usize {
        let mut moved = [[CLEAR; COLUMNS * ROWS]; 2];
        let [first, second] = &mut moved;
        let mut count = 1;
        match &self.node.does {
            Does::Source | Does::Blur(..) => return 1,
            Does::Fill(color) => own[0] = Block::splat(*color),
            Does::Merge => {
                for read in self.reads {
                    let from =
                        read.look(self.before, self.late_before, self.late_eval, place, first);
                    count = spread(own, count, from.len());
                    for i in 0..count {
                        let from = &from[i & (from.len() - 1)];
                        if !from.is_clear() {
                            own[i].cover(from, &[255; LANES]);
                        }
                    }
                }
            }
            Does::DropShadow(color) => {
                let shadow =
                    self.reads[0].look(self.before, self.late_before, self.late_eval, place, first);
                let src = self.reads[1].look(
                    self.before,
                    self.late_before,
                    self.late_eval,
                    place,
                    second,
                );
                count = shadow.len().max(src.len());
                drop_shadow_tile(self.kernel, shadow, src, own, count, *color);
                return count;
            }
            Does::Sum(shares) => {
                for (read, share) in self.reads.iter().zip(shares) {
                    let from =
                        read.look(self.before, self.late_before, self.late_eval, place, first);
                    count = spread(own, count, from.len());
                    for i in 0..count {
                        let (sum, from) = (own[i].0, &from[i & (from.len() - 1)].0);
                        own[i] = Block::of(|c| lanes(|i| sum[c][i] + from[c][i] * share));
                    }
                }
            }
            Does::Onto(mode) => {
                let above =
                    self.reads[0].look(self.before, self.late_before, self.late_eval, place, first);
                let below = self.reads[1].look(
                    self.before,
                    self.late_before,
                    self.late_eval,
                    place,
                    second,
                );
                count = above.len().max(below.len());
                for i in 0..count {
                    let below = &below[i & (below.len() - 1)];
                    own[i] = above[i & (above.len() - 1)].onto(below, *mode);
                }
            }
            Does::Move => {
                let from =
                    self.reads[0].look(self.before, self.late_before, self.late_eval, place, first);
                own[..from.len()].copy_from_slice(from);
                return from.len();
            }
            Does::Arithmetic(k) => {
                let above =
                    self.reads[0].look(self.before, self.late_before, self.late_eval, place, first);
                let below = self.reads[1].look(
                    self.before,
                    self.late_before,
                    self.late_eval,
                    place,
                    second,
                );
                count = above.len().max(below.len());
                arithmetic_tile(self.kernel, above, below, own, count, *k);
                return count;
            }
            Does::Matrix(matrix) => {
                let from =
                    self.reads[0].look(self.before, self.late_before, self.late_eval, place, first);
                count = from.len();
                color_matrix_tile(self.kernel, from, own, count, matrix);
                return count;
            }
            Does::Convert(space) => {
                let from =
                    self.reads[0].look(self.before, self.late_before, self.late_eval, place, first);
                for i in 0..from.len() {
                    // Dearer than the comparison, and shapes are mostly flat.
                    if i > 0 && from[i].same(&from[i - 1]) {
                        own[i] = own[i - 1];
                    } else if !from[i].is_clear() {
                        own[i] = convert(from[i], *space, self.node.space);
                    }
                }
                return from.len();
            }
        }
        for own in &mut own[..count] {
            if !own.is_clear() {
                *own = own.clamped();
            }
        }
        count
    }
}

/// Has the first `count` blocks of `own`, one or all, become as many as `more` are, if
/// it are more; how many there are then. O(1).
#[inline(always)]
fn spread(own: &mut Pixels, count: usize, more: usize) -> usize {
    if count < more {
        *own = [own[0]; COLUMNS * ROWS];
    }
    count.max(more)
}

impl Read {
    /// The blocks it reads for a tile, one where all are like it, maybe put in `own`.
    /// O(1).
    #[inline(always)]
    fn look<'r>(
        &self,
        images: &'r [Tiles],
        late_images: &'r [Option<Tiles>],
        late_eval: bool,
        place: Place,
        own: &'r mut Pixels,
    ) -> &'r [Block] {
        let Some(idx) = self.image else {
            own[0] = CLEAR;
            return &own[..1];
        };
        let image = if self.late || late_eval {
            late_images
                .get(idx)
                .and_then(Option::as_ref)
                .unwrap_or(&images[idx])
        } else {
            &images[idx]
        };
        if self.by == [0; 2] && !self.alpha {
            return image.look(place, &mut own[0]);
        }
        let count = image.moved(place, self.by, own);
        if self.alpha {
            for block in &mut own[..count] {
                block.0[..3].fill([0.0; LANES]);
            }
        }
        &own[..count]
    }
}

/// `offset` if it is of whole pixels. O(1).
fn whole(offset: [f64; 2]) -> Option<[i32; 2]> {
    let mut steps = steps(offset);
    let (by, _) = steps.next()?;
    steps.next().is_none().then_some(by)
}

/// The whole offsets next to `offset`, two along an axis on which it lies
/// between them, each with the share of a colour that moves by it, greater the
/// nearer it is. The shares sum to 1. NaN moves nothing. O(1).
fn steps(offset: [f64; 2]) -> impl Iterator<Item = ([i32; 2], f32)> {
    let [x, y] = offset.map(|v| {
        let past = fraction((v - v.floor()) as f32);
        let whole = v.floor() as i32;
        [(whole, 1.0 - past), (whole.saturating_add(1), past)]
    });
    let across = move |(y, down): (i32, f32)| x.map(|(x, right)| ([x, y], right * down));
    y.into_iter()
        .flat_map(across)
        .filter(|(_, share)| *share > 0.0)
}

/// The pixels that those of `bounds` show in once moved by `offset`. O(1).
fn onto(bounds: Bounds, offset: [f64; 2]) -> Bounds {
    let moved = steps(offset).map(|(by, _)| bounds.moved(by));
    moved.fold(Bounds::EMPTY, |all, moved| all.union(&moved))
}

/// The pixels that show in those of `bounds` once moved by `offset`. O(1).
fn under(bounds: Bounds, offset: [f64; 2]) -> Bounds {
    let moved = steps(offset).map(|(by, _)| bounds.moved(by.map(i32::saturating_neg)));
    moved.fold(Bounds::EMPTY, |all, moved| all.union(&moved))
}

/// The inputs `kind` reads. O(inputs).
pub(crate) fn inputs(kind: &Kind) -> Vec<Input> {
    match kind {
        Kind::Blur { input, .. }
        | Kind::Offset { input, .. }
        | Kind::DropShadow { input, .. }
        | Kind::ColorMatrix { input, .. }
        | Kind::Pass { input } => vec![*input],
        Kind::Composite { input, input2, .. } | Kind::Blend { input, input2, .. } => {
            vec![*input, *input2]
        }
        Kind::Merge { inputs } => inputs.clone(),
        Kind::Flood { .. } | Kind::Transparent => Vec::new(),
    }
}

/// feComposite's arithmetic operator on premultiplied colours, each
/// component clamped to 0 to 1 and the colour to the alpha. O(1).
#[inline(always)]
fn arithmetic(k: [f32; 4], i1: [f32; 4], i2: [f32; 4]) -> [f32; 4] {
    let mut out: [f32; 4] = std::array::from_fn(|c| {
        fraction(k[0] * i1[c] * i2[c] + k[1] * i1[c] + k[2] * i2[c] + k[3])
    });
    for c in 0..3 {
        out[c] = out[c].min(out[3]);
    }
    out
}

/// Whether AVX-512F, AVX-512BW, and AVX-512VL are available on this CPU. O(1).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[inline(always)]
fn has_avx512() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    })
}

/// Whether `kernel` may dispatch to AVX-512F/BW/VL fast paths (respects
/// `Kernel::choose` so lower-kernel tests never jump to AVX-512, and compiles
/// out on Rust 1.88 where AVX-512 intrinsics are unstable). O(1).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[inline(always)]
pub(super) fn use_avx512_for(kernel: Kernel) -> bool {
    matches!(kernel.level(), Level::Avx2) && has_avx512()
}

/// Algebraic classification of a 4×5 `feColorMatrix` for zero-divide fast paths.
#[derive(Clone, Copy, Debug)]
enum MatrixKind {
    /// RGB rows are all 0 and alpha row is `m[18] * a`. Zero divides, zero RGB work.
    AlphaScale(f32),
    /// RGB rows depend only on RGB and `a_out = m[18] * a_in` with `0 <= m[18] <= 1`:
    /// `M_rgb * (a * C) * m[18] = (m[18] * a) * (M_rgb * C)`. Zero divides.
    Commutes { rgb: [f32; 9], a_scale: f32 },
    /// General 4×5 unpremultiplied colour matrix.
    General,
}

impl MatrixKind {
    /// Classifies `m` in O(1), guarding against non-finite entries so `0 * Inf`
    /// and `NaN` semantics match the scalar reference.
    #[inline(always)]
    fn classify(m: &[f32; 20]) -> Self {
        if !m.iter().all(|v| v.is_finite()) {
            return MatrixKind::General;
        }
        let alpha_only = m[15] == 0.0 && m[16] == 0.0 && m[17] == 0.0 && m[19] == 0.0;
        let rgb_no_ab = m[3] == 0.0
            && m[4] == 0.0
            && m[8] == 0.0
            && m[9] == 0.0
            && m[13] == 0.0
            && m[14] == 0.0;
        if !(alpha_only && rgb_no_ab) {
            return MatrixKind::General;
        }
        if m[0] == 0.0
            && m[1] == 0.0
            && m[2] == 0.0
            && m[5] == 0.0
            && m[6] == 0.0
            && m[7] == 0.0
            && m[10] == 0.0
            && m[11] == 0.0
            && m[12] == 0.0
        {
            return MatrixKind::AlphaScale(m[18]);
        }
        if m[18] == 0.0 {
            return MatrixKind::AlphaScale(0.0);
        }
        if m[18] > 0.0 && m[18] <= 1.0 {
            let s = m[18];
            return MatrixKind::Commutes {
                rgb: [
                    m[0] * s,
                    m[1] * s,
                    m[2] * s,
                    m[5] * s,
                    m[6] * s,
                    m[7] * s,
                    m[10] * s,
                    m[11] * s,
                    m[12] * s,
                ],
                a_scale: s,
            };
        }
        MatrixKind::General
    }
}

/// Applies `feComposite` arithmetic across `count` blocks of a tile,
/// dispatching to AVX-512, AVX2, or the inline lane fallback. O(count × LANES).
#[inline(always)]
fn arithmetic_tile(
    kernel: Kernel,
    above: &[Block],
    below: &[Block],
    own: &mut Pixels,
    count: usize,
    k: [f32; 4],
) {
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    if use_avx512_for(kernel) {
        // SAFETY: `use_avx512_for` verified AVX-512F/BW/VL and AVX2 kernel selection.
        unsafe { arithmetic_tile_avx512(above, below, own, count, k) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel.level(), Level::Avx2) {
        // SAFETY: `Level::Avx2` is constructed only when AVX2 is detected.
        unsafe { arithmetic_tile_avx2(above, below, own, count, k) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    let (amask, bmask) = (above.len() - 1, below.len() - 1);
    for i in 0..count {
        let s = &above[i & amask].0;
        let d = &below[i & bmask].0;
        let a = lanes(|l| {
            fraction(((k[0] * s[3][l]) * d[3][l] + k[1] * s[3][l]) + k[2] * d[3][l] + k[3])
        });
        let r = lanes(|l| {
            fraction(((k[0] * s[0][l]) * d[0][l] + k[1] * s[0][l]) + k[2] * d[0][l] + k[3])
                .min(a[l])
        });
        let g = lanes(|l| {
            fraction(((k[0] * s[1][l]) * d[1][l] + k[1] * s[1][l]) + k[2] * d[1][l] + k[3])
                .min(a[l])
        });
        let b = lanes(|l| {
            fraction(((k[0] * s[2][l]) * d[2][l] + k[1] * s[2][l]) + k[2] * d[2][l] + k[3])
                .min(a[l])
        });
        own[i] = Block([r, g, b, a]);
    }
}

/// AVX-512F 16-wide pack of two 8-lane `__m256` vectors into one `__m512`
/// without requiring `avx512dq`. O(1).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn pack_512(
    lo: std::arch::x86_64::__m256,
    hi: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    _mm512_shuffle_f32x4::<0x44>(_mm512_castps256_ps512(lo), _mm512_castps256_ps512(hi))
}

/// AVX-512F extract of the upper 8 lanes of a `__m512` without requiring
/// `avx512dq`. O(1).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn hi_256(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0xEE>(v, v))
}

/// AVX-512 16-wide `feComposite` arithmetic over 2 blocks per ZMM. O(count × LANES).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
#[allow(clippy::incompatible_msrv)]
unsafe fn arithmetic_tile_avx512(
    above: &[Block],
    below: &[Block],
    own: &mut Pixels,
    count: usize,
    k: [f32; 4],
) {
    use std::arch::x86_64::*;
    let vk0 = _mm512_set1_ps(k[0]);
    let vk1 = _mm512_set1_ps(k[1]);
    let vk2 = _mm512_set1_ps(k[2]);
    let vk3 = _mm512_set1_ps(k[3]);
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let (amask, bmask) = (above.len() - 1, below.len() - 1);
    let mut i = 0usize;
    while i + 2 <= count {
        // SAFETY: `i + 1 < count <= own.len()`, masked indices stay in bounds of `above`/`below`.
        unsafe {
            let s0 = &above[i & amask].0;
            let s1 = &above[(i + 1) & amask].0;
            let d0 = &below[i & bmask].0;
            let d1 = &below[(i + 1) & bmask].0;
            let sa = pack_512(
                _mm256_loadu_ps(s0[3].as_ptr()),
                _mm256_loadu_ps(s1[3].as_ptr()),
            );
            let da = pack_512(
                _mm256_loadu_ps(d0[3].as_ptr()),
                _mm256_loadu_ps(d1[3].as_ptr()),
            );
            let oa = _mm512_min_ps(
                _mm512_max_ps(
                    _mm512_add_ps(
                        _mm512_add_ps(
                            _mm512_add_ps(
                                _mm512_mul_ps(_mm512_mul_ps(vk0, sa), da),
                                _mm512_mul_ps(vk1, sa),
                            ),
                            _mm512_mul_ps(vk2, da),
                        ),
                        vk3,
                    ),
                    zero,
                ),
                one,
            );
            _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), _mm512_castps512_ps256(oa));
            _mm256_storeu_ps(own[i + 1].0[3].as_mut_ptr(), hi_256(oa));
            for c in 0..3 {
                let sc = pack_512(
                    _mm256_loadu_ps(s0[c].as_ptr()),
                    _mm256_loadu_ps(s1[c].as_ptr()),
                );
                let dc = pack_512(
                    _mm256_loadu_ps(d0[c].as_ptr()),
                    _mm256_loadu_ps(d1[c].as_ptr()),
                );
                let oc = _mm512_min_ps(
                    _mm512_max_ps(
                        _mm512_add_ps(
                            _mm512_add_ps(
                                _mm512_add_ps(
                                    _mm512_mul_ps(_mm512_mul_ps(vk0, sc), dc),
                                    _mm512_mul_ps(vk1, sc),
                                ),
                                _mm512_mul_ps(vk2, dc),
                            ),
                            vk3,
                        ),
                        zero,
                    ),
                    oa,
                );
                _mm256_storeu_ps(own[i].0[c].as_mut_ptr(), _mm512_castps512_ps256(oc));
                _mm256_storeu_ps(own[i + 1].0[c].as_mut_ptr(), hi_256(oc));
            }
        }
        i += 2;
    }
    if i < count {
        // SAFETY: `count == 1` tail uses AVX2 on the single remaining block.
        unsafe {
            arithmetic_tile_avx2(
                &above[i & amask..=i & amask],
                &below[i & bmask..=i & bmask],
                &mut own[i..i + 1],
                1,
                k,
            );
        }
    }
}

/// AVX2 8-wide `feComposite` arithmetic over 1 block per YMM. O(count × LANES).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arithmetic_tile_avx2(
    above: &[Block],
    below: &[Block],
    own: &mut [Block],
    count: usize,
    k: [f32; 4],
) {
    use std::arch::x86_64::*;
    let vk0 = _mm256_set1_ps(k[0]);
    let vk1 = _mm256_set1_ps(k[1]);
    let vk2 = _mm256_set1_ps(k[2]);
    let vk3 = _mm256_set1_ps(k[3]);
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let (amask, bmask) = (above.len() - 1, below.len() - 1);
    for i in 0..count {
        // SAFETY: `i < count <= own.len()`, masked indices stay in bounds of `above`/`below`.
        unsafe {
            let s = &above[i & amask].0;
            let d = &below[i & bmask].0;
            let sa = _mm256_loadu_ps(s[3].as_ptr());
            let da = _mm256_loadu_ps(d[3].as_ptr());
            let oa = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_add_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(
                                _mm256_mul_ps(_mm256_mul_ps(vk0, sa), da),
                                _mm256_mul_ps(vk1, sa),
                            ),
                            _mm256_mul_ps(vk2, da),
                        ),
                        vk3,
                    ),
                    zero,
                ),
                one,
            );
            _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), oa);
            for c in 0..3 {
                let sc = _mm256_loadu_ps(s[c].as_ptr());
                let dc = _mm256_loadu_ps(d[c].as_ptr());
                let oc = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_add_ps(
                            _mm256_add_ps(
                                _mm256_add_ps(
                                    _mm256_mul_ps(_mm256_mul_ps(vk0, sc), dc),
                                    _mm256_mul_ps(vk1, sc),
                                ),
                                _mm256_mul_ps(vk2, dc),
                            ),
                            vk3,
                        ),
                        zero,
                    ),
                    oa,
                );
                _mm256_storeu_ps(own[i].0[c].as_mut_ptr(), oc);
            }
        }
    }
}

/// Applies `feColorMatrix` across `count` blocks of a tile, dispatching to
/// zero-divide linear-commuting/alpha-scale fast paths and AVX-512 / AVX2 /
/// scalar kernels. O(count × LANES).
#[inline(always)]
fn color_matrix_tile(
    kernel: Kernel,
    from: &[Block],
    own: &mut Pixels,
    count: usize,
    m: &[f32; 20],
) {
    let kind = MatrixKind::classify(m);
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    if use_avx512_for(kernel) {
        // SAFETY: `use_avx512_for` verified AVX-512F/BW/VL and AVX2 kernel selection.
        unsafe { color_matrix_tile_avx512(from, own, count, m, kind) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel.level(), Level::Avx2) {
        // SAFETY: `Level::Avx2` is constructed only when AVX2 is detected.
        unsafe { color_matrix_tile_avx2(from, own, count, m, kind) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    match kind {
        MatrixKind::AlphaScale(s) => {
            for i in 0..count {
                let a = lanes(|l| fraction(from[i].0[3][l] * s));
                own[i] = Block([[0.0; LANES], [0.0; LANES], [0.0; LANES], a]);
            }
        }
        MatrixKind::Commutes { rgb, a_scale } => {
            for i in 0..count {
                let [r, g, b, a] = &from[i].0;
                let oa = lanes(|l| fraction(a[l] * a_scale));
                let or = lanes(|l| {
                    (rgb[0] * r[l] + rgb[1] * g[l] + rgb[2] * b[l])
                        .max(0.0)
                        .min(oa[l])
                });
                let og = lanes(|l| {
                    (rgb[3] * r[l] + rgb[4] * g[l] + rgb[5] * b[l])
                        .max(0.0)
                        .min(oa[l])
                });
                let ob = lanes(|l| {
                    (rgb[6] * r[l] + rgb[7] * g[l] + rgb[8] * b[l])
                        .max(0.0)
                        .min(oa[l])
                });
                own[i] = Block([or, og, ob, oa]);
            }
        }
        MatrixKind::General => {
            for i in 0..count {
                own[i] = from[i].map(|p| color_matrix(m, p));
            }
        }
    }
}

/// Fused alpha-only `feDropShadow`: tints `shadow[3]` by premultiplied `color`
/// and composites `src` `SourceOver` it in one pass (AVX-512 / AVX2 / scalar).
/// O(count × LANES).
#[inline(always)]
fn drop_shadow_tile(
    kernel: Kernel,
    shadow: &[Block],
    src: &[Block],
    own: &mut Pixels,
    count: usize,
    color: Pixel,
) {
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    if use_avx512_for(kernel) {
        // SAFETY: `use_avx512_for` verified AVX-512F/BW/VL and AVX2 kernel selection.
        unsafe { drop_shadow_tile_avx512(shadow, src, own, count, color) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel.level(), Level::Avx2) {
        // SAFETY: `Level::Avx2` is constructed only when AVX2 is detected.
        unsafe { drop_shadow_tile_avx2(shadow, src, own, count, color) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    let (shmask, smask) = (shadow.len() - 1, src.len() - 1);
    for i in 0..count {
        let sh = &shadow[i & shmask].0[3];
        let s = &src[i & smask].0;
        let out = std::array::from_fn(|c| {
            lanes(|l| {
                let sa = fraction(sh[l]);
                let inv_a = 1.0 - s[3][l];
                fraction(s[c][l] + (color[c] * sa) * inv_a)
            })
        });
        own[i] = Block(out);
    }
}

/// AVX-512 16-wide fused alpha-only `feDropShadow` over 2 blocks per ZMM.
/// O(count × LANES).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
#[allow(clippy::incompatible_msrv)]
unsafe fn drop_shadow_tile_avx512(
    shadow: &[Block],
    src: &[Block],
    own: &mut Pixels,
    count: usize,
    color: Pixel,
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let vc: [__m512; 4] = std::array::from_fn(|c| _mm512_set1_ps(color[c]));
    let (shmask, smask) = (shadow.len() - 1, src.len() - 1);
    let mut i = 0usize;
    while i + 2 <= count {
        // SAFETY: `i + 1 < count <= own.len()`, masked indices stay in bounds.
        unsafe {
            let sh0 = &shadow[i & shmask].0[3];
            let sh1 = &shadow[(i + 1) & shmask].0[3];
            let s0 = &src[i & smask].0;
            let s1 = &src[(i + 1) & smask].0;
            let sha = _mm512_min_ps(
                _mm512_max_ps(
                    pack_512(_mm256_loadu_ps(sh0.as_ptr()), _mm256_loadu_ps(sh1.as_ptr())),
                    zero,
                ),
                one,
            );
            let sa = pack_512(
                _mm256_loadu_ps(s0[3].as_ptr()),
                _mm256_loadu_ps(s1[3].as_ptr()),
            );
            let inv_a = _mm512_sub_ps(one, sa);
            for (c, &vcc) in vc.iter().enumerate() {
                let sc = pack_512(
                    _mm256_loadu_ps(s0[c].as_ptr()),
                    _mm256_loadu_ps(s1[c].as_ptr()),
                );
                let oc = _mm512_min_ps(
                    _mm512_max_ps(
                        _mm512_add_ps(sc, _mm512_mul_ps(_mm512_mul_ps(vcc, sha), inv_a)),
                        zero,
                    ),
                    one,
                );
                _mm256_storeu_ps(own[i].0[c].as_mut_ptr(), _mm512_castps512_ps256(oc));
                _mm256_storeu_ps(own[i + 1].0[c].as_mut_ptr(), hi_256(oc));
            }
        }
        i += 2;
    }
    if i < count {
        // SAFETY: `count == 1` tail uses AVX2 on the single remaining block.
        unsafe {
            drop_shadow_tile_avx2(
                &shadow[i & shmask..=i & shmask],
                &src[i & smask..=i & smask],
                &mut own[i..i + 1],
                1,
                color,
            );
        }
    }
}

/// AVX2 8-wide fused alpha-only `feDropShadow` over 1 block per YMM.
/// O(count × LANES).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn drop_shadow_tile_avx2(
    shadow: &[Block],
    src: &[Block],
    own: &mut [Block],
    count: usize,
    color: Pixel,
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let vc: [__m256; 4] = std::array::from_fn(|c| _mm256_set1_ps(color[c]));
    let (shmask, smask) = (shadow.len() - 1, src.len() - 1);
    for (i, dst) in own.iter_mut().enumerate().take(count) {
        // SAFETY: `i < count`, masked indices stay in bounds of `shadow`/`src`.
        unsafe {
            let sh = &shadow[i & shmask].0[3];
            let s = &src[i & smask].0;
            let sha = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sh.as_ptr()), zero), one);
            let inv_a = _mm256_sub_ps(one, _mm256_loadu_ps(s[3].as_ptr()));
            for (c, &vcc) in vc.iter().enumerate() {
                let sc = _mm256_loadu_ps(s[c].as_ptr());
                let oc = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_add_ps(sc, _mm256_mul_ps(_mm256_mul_ps(vcc, sha), inv_a)),
                        zero,
                    ),
                    one,
                );
                _mm256_storeu_ps(dst.0[c].as_mut_ptr(), oc);
            }
        }
    }
}

/// AVX-512 16-wide `feColorMatrix` over 2 blocks per ZMM with zero-divide
/// linear-commuting and alpha-scale fast paths. O(count × LANES).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
#[allow(clippy::incompatible_msrv)]
unsafe fn color_matrix_tile_avx512(
    from: &[Block],
    own: &mut Pixels,
    count: usize,
    m: &[f32; 20],
    kind: MatrixKind,
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let mut i = 0usize;
    match kind {
        MatrixKind::AlphaScale(s) => {
            let vs = _mm512_set1_ps(s);
            while i + 2 <= count {
                // SAFETY: `i + 1 < count <= from.len().min(own.len())`.
                unsafe {
                    let a = pack_512(
                        _mm256_loadu_ps(from[i].0[3].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[3].as_ptr()),
                    );
                    let oa = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(a, vs), zero), one);
                    for c in 0..3 {
                        _mm256_storeu_ps(own[i].0[c].as_mut_ptr(), _mm256_setzero_ps());
                        _mm256_storeu_ps(own[i + 1].0[c].as_mut_ptr(), _mm256_setzero_ps());
                    }
                    _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), _mm512_castps512_ps256(oa));
                    _mm256_storeu_ps(own[i + 1].0[3].as_mut_ptr(), hi_256(oa));
                }
                i += 2;
            }
        }
        MatrixKind::Commutes { rgb, a_scale } => {
            let v: [__m512; 9] = std::array::from_fn(|k| _mm512_set1_ps(rgb[k]));
            let vs = _mm512_set1_ps(a_scale);
            while i + 2 <= count {
                // SAFETY: `i + 1 < count <= from.len().min(own.len())`.
                unsafe {
                    let r = pack_512(
                        _mm256_loadu_ps(from[i].0[0].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[0].as_ptr()),
                    );
                    let g = pack_512(
                        _mm256_loadu_ps(from[i].0[1].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[1].as_ptr()),
                    );
                    let b = pack_512(
                        _mm256_loadu_ps(from[i].0[2].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[2].as_ptr()),
                    );
                    let a = pack_512(
                        _mm256_loadu_ps(from[i].0[3].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[3].as_ptr()),
                    );
                    let oa = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(a, vs), zero), one);
                    for row in 0..3 {
                        let base = row * 3;
                        let oc = _mm512_min_ps(
                            _mm512_max_ps(
                                _mm512_add_ps(
                                    _mm512_add_ps(
                                        _mm512_mul_ps(v[base], r),
                                        _mm512_mul_ps(v[base + 1], g),
                                    ),
                                    _mm512_mul_ps(v[base + 2], b),
                                ),
                                zero,
                            ),
                            oa,
                        );
                        _mm256_storeu_ps(own[i].0[row].as_mut_ptr(), _mm512_castps512_ps256(oc));
                        _mm256_storeu_ps(own[i + 1].0[row].as_mut_ptr(), hi_256(oc));
                    }
                    _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), _mm512_castps512_ps256(oa));
                    _mm256_storeu_ps(own[i + 1].0[3].as_mut_ptr(), hi_256(oa));
                }
                i += 2;
            }
        }
        MatrixKind::General => {
            let vm: [__m512; 20] = std::array::from_fn(|k| _mm512_set1_ps(m[k]));
            while i + 2 <= count {
                // SAFETY: `i + 1 < count <= from.len().min(own.len())`.
                unsafe {
                    let pr = pack_512(
                        _mm256_loadu_ps(from[i].0[0].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[0].as_ptr()),
                    );
                    let pg = pack_512(
                        _mm256_loadu_ps(from[i].0[1].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[1].as_ptr()),
                    );
                    let pb = pack_512(
                        _mm256_loadu_ps(from[i].0[2].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[2].as_ptr()),
                    );
                    let a = pack_512(
                        _mm256_loadu_ps(from[i].0[3].as_ptr()),
                        _mm256_loadu_ps(from[i + 1].0[3].as_ptr()),
                    );
                    let pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, zero);
                    let r =
                        _mm512_min_ps(_mm512_max_ps(_mm512_maskz_div_ps(pos, pr, a), zero), one);
                    let g =
                        _mm512_min_ps(_mm512_max_ps(_mm512_maskz_div_ps(pos, pg, a), zero), one);
                    let b =
                        _mm512_min_ps(_mm512_max_ps(_mm512_maskz_div_ps(pos, pb, a), zero), one);
                    let ca = _mm512_min_ps(_mm512_max_ps(a, zero), one);
                    let oa = _mm512_min_ps(
                        _mm512_max_ps(
                            _mm512_add_ps(
                                _mm512_add_ps(
                                    _mm512_add_ps(
                                        _mm512_add_ps(
                                            _mm512_mul_ps(vm[15], r),
                                            _mm512_mul_ps(vm[16], g),
                                        ),
                                        _mm512_mul_ps(vm[17], b),
                                    ),
                                    _mm512_mul_ps(vm[18], ca),
                                ),
                                vm[19],
                            ),
                            zero,
                        ),
                        one,
                    );
                    for row in 0..3 {
                        let base = row * 5;
                        let v = _mm512_add_ps(
                            _mm512_add_ps(
                                _mm512_add_ps(
                                    _mm512_add_ps(
                                        _mm512_mul_ps(vm[base], r),
                                        _mm512_mul_ps(vm[base + 1], g),
                                    ),
                                    _mm512_mul_ps(vm[base + 2], b),
                                ),
                                _mm512_mul_ps(vm[base + 3], ca),
                            ),
                            vm[base + 4],
                        );
                        let oc = _mm512_mul_ps(_mm512_min_ps(_mm512_max_ps(v, zero), one), oa);
                        _mm256_storeu_ps(own[i].0[row].as_mut_ptr(), _mm512_castps512_ps256(oc));
                        _mm256_storeu_ps(own[i + 1].0[row].as_mut_ptr(), hi_256(oc));
                    }
                    _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), _mm512_castps512_ps256(oa));
                    _mm256_storeu_ps(own[i + 1].0[3].as_mut_ptr(), hi_256(oa));
                }
                i += 2;
            }
        }
    }
    if i < count {
        // SAFETY: `count == 1` tail uses AVX2 on the single remaining block.
        unsafe { color_matrix_tile_avx2(&from[i..i + 1], &mut own[i..i + 1], 1, m, kind) };
    }
}

/// AVX2 8-wide `feColorMatrix` over 1 block per YMM with zero-divide
/// linear-commuting and alpha-scale fast paths. O(count × LANES).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn color_matrix_tile_avx2(
    from: &[Block],
    own: &mut [Block],
    count: usize,
    m: &[f32; 20],
    kind: MatrixKind,
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    match kind {
        MatrixKind::AlphaScale(s) => {
            let vs = _mm256_set1_ps(s);
            for i in 0..count {
                // SAFETY: `i < count <= from.len().min(own.len())`.
                unsafe {
                    let a = _mm256_loadu_ps(from[i].0[3].as_ptr());
                    let oa = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(a, vs), zero), one);
                    for plane in own[i].0.iter_mut().take(3) {
                        _mm256_storeu_ps(plane.as_mut_ptr(), zero);
                    }
                    _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), oa);
                }
            }
        }
        MatrixKind::Commutes { rgb, a_scale } => {
            let v: [__m256; 9] = std::array::from_fn(|k| _mm256_set1_ps(rgb[k]));
            let vs = _mm256_set1_ps(a_scale);
            for i in 0..count {
                // SAFETY: `i < count <= from.len().min(own.len())`.
                unsafe {
                    let r = _mm256_loadu_ps(from[i].0[0].as_ptr());
                    let g = _mm256_loadu_ps(from[i].0[1].as_ptr());
                    let b = _mm256_loadu_ps(from[i].0[2].as_ptr());
                    let a = _mm256_loadu_ps(from[i].0[3].as_ptr());
                    let oa = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(a, vs), zero), one);
                    for (row, plane) in own[i].0.iter_mut().enumerate().take(3) {
                        let base = row * 3;
                        let oc = _mm256_min_ps(
                            _mm256_max_ps(
                                _mm256_add_ps(
                                    _mm256_add_ps(
                                        _mm256_mul_ps(v[base], r),
                                        _mm256_mul_ps(v[base + 1], g),
                                    ),
                                    _mm256_mul_ps(v[base + 2], b),
                                ),
                                zero,
                            ),
                            oa,
                        );
                        _mm256_storeu_ps(plane.as_mut_ptr(), oc);
                    }
                    _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), oa);
                }
            }
        }
        MatrixKind::General => {
            let vm: [__m256; 20] = std::array::from_fn(|k| _mm256_set1_ps(m[k]));
            for i in 0..count {
                // SAFETY: `i < count <= from.len().min(own.len())`.
                unsafe {
                    let pr = _mm256_loadu_ps(from[i].0[0].as_ptr());
                    let pg = _mm256_loadu_ps(from[i].0[1].as_ptr());
                    let pb = _mm256_loadu_ps(from[i].0[2].as_ptr());
                    let a = _mm256_loadu_ps(from[i].0[3].as_ptr());
                    let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(a, zero);
                    let r = _mm256_min_ps(
                        _mm256_max_ps(_mm256_and_ps(pos, _mm256_div_ps(pr, a)), zero),
                        one,
                    );
                    let g = _mm256_min_ps(
                        _mm256_max_ps(_mm256_and_ps(pos, _mm256_div_ps(pg, a)), zero),
                        one,
                    );
                    let b = _mm256_min_ps(
                        _mm256_max_ps(_mm256_and_ps(pos, _mm256_div_ps(pb, a)), zero),
                        one,
                    );
                    let ca = _mm256_min_ps(_mm256_max_ps(a, zero), one);
                    let oa = _mm256_min_ps(
                        _mm256_max_ps(
                            _mm256_add_ps(
                                _mm256_add_ps(
                                    _mm256_add_ps(
                                        _mm256_add_ps(
                                            _mm256_mul_ps(vm[15], r),
                                            _mm256_mul_ps(vm[16], g),
                                        ),
                                        _mm256_mul_ps(vm[17], b),
                                    ),
                                    _mm256_mul_ps(vm[18], ca),
                                ),
                                vm[19],
                            ),
                            zero,
                        ),
                        one,
                    );
                    for (row, plane) in own[i].0.iter_mut().enumerate().take(3) {
                        let base = row * 5;
                        let v = _mm256_add_ps(
                            _mm256_add_ps(
                                _mm256_add_ps(
                                    _mm256_add_ps(
                                        _mm256_mul_ps(vm[base], r),
                                        _mm256_mul_ps(vm[base + 1], g),
                                    ),
                                    _mm256_mul_ps(vm[base + 2], b),
                                ),
                                _mm256_mul_ps(vm[base + 3], ca),
                            ),
                            vm[base + 4],
                        );
                        let oc = _mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(v, zero), one), oa);
                        _mm256_storeu_ps(plane.as_mut_ptr(), oc);
                    }
                    _mm256_storeu_ps(own[i].0[3].as_mut_ptr(), oa);
                }
            }
        }
    }
}

/// Flat-row integer `feOffset` over RGBA8 rows: single row `memcpy` with zero
/// tile shifts or blending. O(w × h).
#[cfg(test)]
pub(super) fn offset_flat_rgba(src: &[u8], dst: &mut [u8], w: usize, h: usize, dx: i32, dy: i32) {
    dst.fill(0);
    let rb = w * 4;
    let x_dst0 = dx.max(0) as usize;
    let x_src0 = (-dx).max(0) as usize;
    let copy_px = w.saturating_sub(dx.unsigned_abs() as usize);
    if copy_px == 0 {
        return;
    }
    let copy_bytes = copy_px * 4;
    let y_dst0 = dy.max(0) as usize;
    let y_src0 = (-dy).max(0) as usize;
    let copy_rows = h.saturating_sub(dy.unsigned_abs() as usize);
    for r in 0..copy_rows {
        let s = (y_src0 + r) * rb + x_src0 * 4;
        let d = (y_dst0 + r) * rb + x_dst0 * 4;
        dst[d..d + copy_bytes].copy_from_slice(&src[s..s + copy_bytes]);
    }
}

/// `matrix` applied to the unpremultiplied colour of `p`, each component
/// clamped to 0 to 1, premultiplied again. O(1).
#[inline(always)]
fn color_matrix(m: &[f32; 20], p: [f32; 4]) -> [f32; 4] {
    let a = p[3];
    let c = if a > 0.0 {
        [p[0] / a, p[1] / a, p[2] / a, a].map(fraction)
    } else {
        [0.0; 4]
    };
    let row = |r: usize| {
        let m = &m[r * 5..r * 5 + 5];
        fraction(m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3] * c[3] + m[4])
    };
    let out_a = row(3);
    [row(0) * out_a, row(1) * out_a, row(2) * out_a, out_a]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_blocks_bit_eq(a: &[Block], b: &[Block], count: usize, label: &str) {
        for i in 0..count {
            for c in 0..4 {
                for l in 0..LANES {
                    assert_eq!(
                        a[i].0[c][l].to_bits(),
                        b[i].0[c][l].to_bits(),
                        "{label} mismatch at block {i} ch {c} lane {l}: {} vs {}",
                        a[i].0[c][l],
                        b[i].0[c][l]
                    );
                }
            }
        }
    }

    #[test]
    fn simd_tile_kernels_are_bit_exact_including_subnormals() {
        let sub = f32::MIN_POSITIVE * 0.5;
        let samples: [Block; 4] = [
            Block([
                [0.13, 0.77, 0.0, 1.0, sub, 0.33, 0.91, f32::NAN],
                [0.42, 0.29, 0.0, 0.5, 0.0, 0.61, 0.17, 0.25],
                [0.88, 0.04, 0.0, 0.25, sub * 0.5, 0.19, 0.73, 0.5],
                [0.93, 0.51, 0.0, 1.0, sub, 0.67, 0.89, 0.5],
            ]),
            Block([
                [0.31, 0.59, 0.2, 0.0, 0.5, 0.11, 0.43, f32::INFINITY],
                [0.64, 0.12, 0.0, 0.0, 0.25, 0.83, 0.29, 0.0],
                [0.27, 0.95, 0.1, 0.0, 0.75, 0.47, 0.61, 0.0],
                [0.71, 0.83, 0.3, 0.0, 1.0, 0.97, 0.67, 0.5],
            ]),
            Block([
                [0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875, -0.0],
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
                [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25],
            ]),
            CLEAR,
        ];
        let below = [samples[1], samples[2], samples[0], samples[3]];
        let k = [0.37f32, 0.73, 0.61, -0.19];
        let matrix = [
            0.31, 0.59, 0.11, -0.07, 0.05, 0.29, 0.61, 0.13, 0.03, -0.02, 0.17, 0.23, 0.67, 0.11,
            0.04, 0.07, -0.05, 0.09, 1.15, 0.01,
        ];
        let color = [0.2f32, 0.4, 0.6, 0.8];

        // Scalar reference.
        let mut arith_ref = [CLEAR; COLUMNS * ROWS];
        for i in 0..3 {
            let s = &samples[i].0;
            let d = &below[i].0;
            let a = lanes(|l| {
                fraction(((k[0] * s[3][l]) * d[3][l] + k[1] * s[3][l]) + k[2] * d[3][l] + k[3])
            });
            let r = lanes(|l| {
                fraction(((k[0] * s[0][l]) * d[0][l] + k[1] * s[0][l]) + k[2] * d[0][l] + k[3])
                    .min(a[l])
            });
            let g = lanes(|l| {
                fraction(((k[0] * s[1][l]) * d[1][l] + k[1] * s[1][l]) + k[2] * d[1][l] + k[3])
                    .min(a[l])
            });
            let b = lanes(|l| {
                fraction(((k[0] * s[2][l]) * d[2][l] + k[1] * s[2][l]) + k[2] * d[2][l] + k[3])
                    .min(a[l])
            });
            arith_ref[i] = Block([r, g, b, a]);
        }
        let mut mat_ref = [CLEAR; COLUMNS * ROWS];
        for i in 0..3 {
            mat_ref[i] = samples[i].map(|p| color_matrix(&matrix, p));
        }
        let mut ds_ref = [CLEAR; COLUMNS * ROWS];
        for i in 0..3 {
            let sh = &below[i].0[3];
            let s = &samples[i].0;
            ds_ref[i] = Block(std::array::from_fn(|c| {
                lanes(|l| {
                    let sa = fraction(sh[l]);
                    let inv_a = 1.0 - s[3][l];
                    fraction(s[c][l] + (color[c] * sa) * inv_a)
                })
            }));
        }

        for kernel in Kernel::supported() {
            let mut got_a = [CLEAR; COLUMNS * ROWS];
            let mut got_m = [CLEAR; COLUMNS * ROWS];
            let mut got_d = [CLEAR; COLUMNS * ROWS];
            arithmetic_tile(kernel, &samples, &below, &mut got_a, 3, k);
            color_matrix_tile(kernel, &samples, &mut got_m, 3, &matrix);
            drop_shadow_tile(kernel, &below, &samples, &mut got_d, 3, color);
            assert_blocks_bit_eq(&got_a, &arith_ref, 3, &format!("arith {}", kernel.name()));
            assert_blocks_bit_eq(&got_m, &mat_ref, 3, &format!("matrix {}", kernel.name()));
            assert_blocks_bit_eq(&got_d, &ds_ref, 3, &format!("ds {}", kernel.name()));
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut got_a = [CLEAR; COLUMNS * ROWS];
            let mut got_m = [CLEAR; COLUMNS * ROWS];
            let mut got_d = [CLEAR; COLUMNS * ROWS];
            // SAFETY: AVX2 was detected right above.
            unsafe {
                arithmetic_tile_avx2(&samples, &below, &mut got_a[..3], 3, k);
                color_matrix_tile_avx2(&samples, &mut got_m[..3], 3, &matrix, MatrixKind::General);
                drop_shadow_tile_avx2(&below, &samples, &mut got_d[..3], 3, color);
            }
            assert_blocks_bit_eq(&got_a, &arith_ref, 3, "arith avx2");
            assert_blocks_bit_eq(&got_m, &mat_ref, 3, "matrix avx2");
            assert_blocks_bit_eq(&got_d, &ds_ref, 3, "ds avx2");
        }

        #[cfg(all(target_arch = "x86_64", has_avx512))]
        if has_avx512() {
            let mut got_a = [CLEAR; COLUMNS * ROWS];
            let mut got_m = [CLEAR; COLUMNS * ROWS];
            let mut got_d = [CLEAR; COLUMNS * ROWS];
            // SAFETY: `has_avx512()` verified AVX-512F/BW/VL.
            unsafe {
                arithmetic_tile_avx512(&samples, &below, &mut got_a, 3, k);
                color_matrix_tile_avx512(&samples, &mut got_m, 3, &matrix, MatrixKind::General);
                drop_shadow_tile_avx512(&below, &samples, &mut got_d, 3, color);
            }
            assert_blocks_bit_eq(&got_a, &arith_ref, 3, "arith avx512");
            assert_blocks_bit_eq(&got_m, &mat_ref, 3, "matrix avx512");
            assert_blocks_bit_eq(&got_d, &ds_ref, 3, "ds avx512");
        }
    }
}

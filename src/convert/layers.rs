//! A glyph's outline in layers: its points at the default location, and how
//! far each region of its variations moves each of them.
//!
//! What places a point only adds to it, or multiplies it by a constant: the
//! deltas of a tuple or a `blend`, the operands before it, a component's
//! transform and offset. So a region's part goes through the same steps as the
//! outline, and all layers come from one pass over the glyph's data, in which
//! each tuple and each operand is read once, however many regions there are.

use std::collections::HashMap;

use super::shape::Verb;
use super::variations::{Region, Regions, axis};
use crate::outline::cff::{self, CFF_STACK, CFF2_STACK};
use crate::outline::glyf::{self, Budget, Component};
use crate::outline::{CffSink, Hints, Point, Sink, Work};
use crate::tables::glyf::glyph;
use crate::tables::gvar;
use crate::tables::var::Store;
use crate::tables::{Error, Result};

/// The most regions of a glyph: those of a CFF2 `blend` beside the other
/// operands of its operator.
const MAX_REGIONS: usize = CFF2_STACK - 1 - CFF_STACK;

/// The most points of a glyph over all its layers.
const MAX_LAYERED: usize = 1 << 22;

/// The points of a layer that a unit of the decoders' work ([`Work`]) stands
/// for, measured.
pub const POINTS: u64 = 8;

/// The points that a layer itself takes as much work as, each time a component
/// or an operator adds to it, however few points that has. Measured.
const LAYER: u64 = 12;

/// The work of a tuple beside that on its points and axes, measured.
const TUPLE: u64 = 12;

/// The layers of a glyph.
#[derive(Debug, Default)]
pub struct Layers {
    /// The points at the default location, then for each of `regions` how
    /// far it moves them.
    pub points: Vec<Vec<Point>>,
    pub regions: Vec<u16>,
    /// The layer of each region of the font, 0 for one that has none.
    places: Vec<usize>,
    /// The simple glyphs that composites took last, of [`MAX_LAYERED`] points
    /// over all their layers at most, and how many these are.
    kept: HashMap<u16, Kept>,
    held: usize,
    /// Whether the glyph came without its variations: where they cannot be
    /// read, pass [`MAX_REGIONS`] or [`MAX_LAYERED`], or are no sum of its
    /// regions' parts, as those of a blend of blends are not
    /// ([`Cff::branches`]).
    pub still: bool,
}

/// A simple glyph as `glyf` has it.
#[derive(Debug)]
struct Kept {
    /// Its points with its phantom points at the default location, and how far
    /// each region that moves one of them does.
    points: Vec<Point>,
    moved: Vec<(u16, Vec<Point>)>,
    flags: Vec<u8>,
    ends: Vec<usize>,
}

impl Layers {
    /// Makes them those of a glyph without points. O(r) for r regions so far.
    fn clear(&mut self) {
        self.stop();
        self.points.clear();
        self.points.push(Vec::new());
        self.still = false;
    }

    /// Leaves out the variations of the glyph, here and from now on. O(r) for
    /// r regions.
    fn stop(&mut self) {
        for region in self.regions.drain(..) {
            self.places[usize::from(region)] = 0;
        }
        self.points.truncate(1);
        self.still = true;
    }

    /// The layer of `region`, a new one without points where it has none. O(1).
    fn of(&mut self, region: u16) -> usize {
        let at = usize::from(region);
        if self.places.len() <= at {
            self.places.resize(at + 1, 0);
        }
        if self.places[at] == 0 {
            self.places[at] = self.points.len();
            self.points.push(Vec::new());
            self.regions.push(region);
        }
        self.places[at]
    }

    /// Gives every layer as many points as the default one, new ones moved by
    /// nothing, or leaves out the variations where they pass [`MAX_LAYERED`].
    /// O(p) for p new points.
    fn fill(&mut self) {
        if self.points.len() == 1 || !self.room(0) {
            return;
        }
        let count = self.points[0].len();
        for points in &mut self.points[1..] {
            points.resize(count, [0.0; 2]);
        }
    }

    /// Whether the layers so far have room, with `more` points in each, without
    /// which the variations go. O(1), and O(r) for r regions that go.
    fn room(&mut self, more: usize) -> bool {
        if self.regions.is_empty() {
            return true;
        }
        let fits = self.regions.len() <= MAX_REGIONS
            && (self.points[0].len() + more) * self.points.len() <= MAX_LAYERED;
        if !fits {
            self.stop();
        }
        fits
    }
}

/// A reader of a `glyf` face's glyphs.
pub struct Glyf<'a, 'b> {
    pub source: &'b glyf::Source<'a>,
    pub scratch: &'b mut glyf::Scratch,
    pub regions: &'b mut Regions,
    pub layers: &'b mut Layers,
    pub budget: Budget,
}

/// What a contour's verbs are, and between which two points of a layer, which
/// may be one, each of the points they take lies halfway.
#[derive(Debug, Default)]
pub struct Contours {
    pub verbs: Vec<Verb>,
    pub points: Vec<[u32; 2]>,
}

/// Draws points of which each has its number for both its coordinates, so that
/// the one implied between two has the numbers of these.
impl Sink for Contours {
    fn implied_mid(&self, a: f32, _: f32, b: f32, _: f32) -> (f32, f32) {
        (a, b)
    }
    fn move_to(&mut self, x: f32, y: f32) {
        self.verbs.push(Verb::Move);
        self.points.push([x, y].map(|number| number as u32));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.verbs.push(Verb::Line);
        self.points.push([x, y].map(|number| number as u32));
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.verbs.push(Verb::Quad);
        let points = [[cx, cy], [x, y]];
        self.points
            .extend(points.map(|point| point.map(|number| number as u32)));
    }
    fn cubic_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {
        unreachable!("quadratic curves");
    }
    fn close(&mut self) {}
}

impl Glyf<'_, '_> {
    /// Reads `glyph` into the layers, its left phantom point at x = 0, and
    /// returns its contours, and its phantom points in each layer. O(w + p × l)
    /// for w units of the loader's work ([`glyf::outline`]) with each tuple
    /// applied, and the p points read and placed in l layers.
    pub fn read(&mut self, glyph: u16) -> Result<(Contours, Vec<[Point; 4]>)> {
        self.layers.clear();
        self.scratch.clear();
        let phantoms = self.load(glyph, 0)?;
        for (points, phantoms) in self.layers.points.iter_mut().zip(&phantoms) {
            let left = phantoms[0][0];
            if left != 0.0 {
                points.iter_mut().for_each(|point| point[0] -= left);
            }
        }
        let mut contours = Contours::default();
        self.scratch.draw_numbers(&mut contours);
        Ok((contours, phantoms))
    }

    /// Appends the points of `glyph`, `depth` composites deep, to each layer,
    /// and returns its phantom points in each, none for the later layers, which
    /// do not move them. A composite that has a simple glyph again takes it as
    /// it was read. O(as for [`Glyf::read`]).
    fn load(&mut self, number: u16, depth: u32) -> Result<Vec<[Point; 4]>> {
        self.budget.visit()?;
        let base = self.layers.points[0].len();
        if self.again(number) {
            return Ok(self.phantoms());
        }
        let data = glyph(self.source.glyf, &self.source.loca, number)?;
        // Its own points: a composite's are its components' offsets.
        let (mut components, mut ends) = (Vec::new(), Vec::new());
        match &data {
            Some(data) if data.contours < 0 => {
                if depth >= glyf::MAX_DEPTH {
                    return Err(Error::Limit("composite depth"));
                }
                Component::list(data, &mut components, &mut self.budget.work)?;
                self.layers.points[0].extend(components.iter().map(Component::offset));
            }
            Some(data) => {
                let own = self.scratch.read(data, base, &mut self.budget)?;
                self.layers.points[0].extend(own.0);
                ends.extend(own.1.iter().map(|end| end - base));
            }
            None => {}
        }
        let [x_min, _, _, y_max] = data.map_or([0; 4], |data| data.bounds).map(f32::from);
        let phantoms = glyf::default_phantoms(self.source, number, x_min, y_max);
        self.layers.points[0].extend(phantoms);
        if self.vary(number, base, &ends).is_err() {
            self.layers.stop();
        }
        if depth > 0 && components.is_empty() {
            self.keep(number, base, ends);
        }
        let mut phantoms = self.phantoms();
        if components.is_empty() {
            return Ok(phantoms);
        }
        let offsets: Vec<Vec<Point>> = (self.layers.points.iter_mut())
            .map(|points| points.split_off(base))
            .collect();
        self.scratch.path.push(number);
        for (place, component) in components.iter().enumerate() {
            if self.scratch.path.contains(&component.glyph) {
                continue;
            }
            let start = self.layers.points[0].len();
            let theirs = self.load(component.glyph, depth + 1)?;
            if component.gives_metrics() {
                phantoms.clone_from(&theirs);
            }
            let layers = &mut self.layers.points;
            let mut moved = Work::new(u64::MAX);
            for (at, points) in layers.iter_mut().enumerate() {
                component.place(
                    &mut points[base..],
                    start - base,
                    offsets.get(at).map_or([0.0; 2], |offsets| offsets[place]),
                    phantoms.get(at).copied().unwrap_or_default(),
                    theirs.get(at).copied().unwrap_or_default(),
                    &mut moved,
                )?;
            }
            let spent = moved.spent + LAYER * layers.len() as u64;
            self.budget.work.charge(spent / POINTS + 1)?;
            if layers[0].len() > glyf::MAX_POINTS {
                return Err(Error::Limit("points of a glyph"));
            }
        }
        self.scratch.path.pop();
        Ok(phantoms)
    }

    /// Takes the last four points off each layer: a glyph's phantom points.
    /// O(l) for l layers.
    fn phantoms(&mut self) -> Vec<[Point; 4]> {
        let last = |points: &mut Vec<Point>| {
            let last = *points.last_chunk().expect("four points");
            points.truncate(points.len() - 4);
            last
        };
        self.layers.points.iter_mut().map(last).collect()
    }

    /// Keeps the simple glyph `number`, whose points with its phantom points
    /// lie from `base` on in each layer, for the next composite that has it.
    /// O(p × l) for p points in l layers.
    fn keep(&mut self, number: u16, base: usize, ends: Vec<usize>) {
        if self.layers.still {
            return;
        }
        let (default, others) = self.layers.points.split_at(1);
        let points = default[0][base..].to_vec();
        let moved = (others.iter().zip(&self.layers.regions))
            .filter(|(layer, _)| layer[base..].iter().any(|by| *by != [0.0; 2]))
            .map(|(layer, &region)| (region, layer[base..].to_vec()));
        let moved: Vec<_> = moved.collect();
        let size = points.len() * (moved.len() + 1);
        if self.layers.held + size > MAX_LAYERED {
            self.layers.kept.clear();
            self.layers.held = 0;
        }
        self.layers.held += size;
        let kept = Kept {
            flags: self.scratch.flags(base, points.len() - 4).to_vec(),
            points,
            moved,
            ends,
        };
        self.layers.kept.insert(number, kept);
    }

    /// Appends the points of `number` to each layer, phantom points last, if it
    /// is kept, and says whether it is. O(p × l) for p points in l layers.
    fn again(&mut self, number: u16) -> bool {
        // Taken out, as its regions may add layers.
        let Some(kept) = self.layers.kept.remove(&number) else {
            return false;
        };
        let base = self.layers.points[0].len();
        self.scratch.again(base, &kept.flags, &kept.ends);
        self.layers.points[0].extend(&kept.points);
        for (region, by) in &kept.moved {
            if self.layers.still {
                break;
            }
            let layer = self.layers.of(*region);
            if !self.layers.room(0) {
                break;
            }
            let points = &mut self.layers.points[layer];
            points.resize(base, [0.0; 2]);
            points.extend(by);
        }
        self.layers.fill();
        self.layers.kept.insert(number, kept);
        true
    }

    /// Adds the points from `base` on, those of `glyph` with its phantom
    /// points, to every layer, moved by its tuple variations, whose regions get
    /// a layer each. Its contours end at `ends`, counted from `base`. O(p × (l +
    /// t)) for p points, l layers, and t tuples.
    fn vary(&mut self, glyph: u16, base: usize, ends: &[usize]) -> Result<()> {
        self.layers.fill();
        let Some(gvar) = self.source.gvar.filter(|_| !self.layers.still) else {
            return Ok(());
        };
        let work = &mut self.budget.work;
        let Some(mut tuples) = gvar.glyph(glyph, work)? else {
            return Ok(());
        };
        loop {
            let mut region: Region = [].into();
            let mut apply_whole = |own: gvar::Region| {
                region = (own.axes())
                    .map(|values| axis(values.map(|value| value as i16)))
                    .collect();
                1.0
            };
            let Some(tuple) = tuples.next(&mut apply_whole, work)? else {
                return Ok(());
            };
            work.charge(TUPLE + region.len() as u64)?;
            let at = self.layers.of(self.regions.id(region)?);
            if !self.layers.room(0) {
                return Ok(());
            }
            let count = self.layers.points[0].len();
            self.layers.points[at].resize(count, [0.0; 2]);
            let (default, others) = self.layers.points.split_at_mut(1);
            let mut points = Work::new(u64::MAX);
            let (original, deltas) = (&default[0][base..], &mut self.scratch.deltas);
            deltas.clear(original.len());
            let applied = deltas.apply(&tuple, original, ends, &mut points);
            work.charge(points.spent / POINTS + 1)?;
            applied?;
            deltas.add_to(&mut others[at - 1][base..]);
        }
    }
}

/// Takes a CFF outline in layers from the interpreter.
pub struct Cff<'a> {
    pub verbs: Vec<Verb>,
    layers: &'a mut Layers,
    store: Option<Store<'a>>,
    /// The number of each region of the store, `None` for one that applies
    /// nowhere.
    regions: &'a [Option<u16>],
    /// The item variation data of the last `blend`, and the layer of each of
    /// its regions, 0 for one that applies nowhere.
    data: Option<u16>,
    places: Vec<usize>,
    /// What each layer but the default one adds to the operands on the stack,
    /// 0 past the first `blended`.
    operands: Vec<Vec<f32>>,
    blended: usize,
    /// How far the accent of a `seac` lies from its base glyph.
    offset: Point,
    /// What the layers took, in points.
    spent: u64,
}

impl<'a> Cff<'a> {
    /// Reads `glyph` of `source` into `layers`, and returns its verbs and
    /// whether it has stem hints. The font has given the regions of the
    /// source's store the numbers `regions`. The work joins `work`'s. O(w + p ×
    /// l) for w units of the interpreter's work ([`cff::outline`]) and the p
    /// points drawn in l layers.
    pub fn read(
        source: &cff::Source<'a>,
        glyph: u16,
        regions: &'a [Option<u16>],
        layers: &'a mut Layers,
        scratch: &mut cff::Scratch,
        work: &mut Work,
    ) -> Result<(Vec<Verb>, bool)> {
        layers.clear();
        let mut hints = Hints::default();
        let mut sink = Cff {
            verbs: Vec::new(),
            layers,
            store: source.store,
            regions,
            data: None,
            places: Vec::new(),
            operands: Vec::new(),
            blended: 0,
            offset: [0.0; 2],
            spent: 0,
        };
        let drawn = cff::outline_with(source, glyph, &mut hints, scratch, &mut sink, work);
        work.charge(sink.spent / POINTS)?;
        drawn.map(|_| (sink.verbs, !hints.stems.is_empty()))
    }

    /// Finds the layers of the regions of the item variation data `vsindex`.
    /// O(r + l) for its r regions and l layers so far, and O(p) for the p points
    /// of each new one.
    fn select(&mut self, vsindex: u16) {
        let regions = self
            .store
            .and_then(|store| store.data_regions(vsindex).ok());
        self.places.clear();
        for &region in regions.unwrap_or_default().as_chunks().0 {
            let number = self.regions.get(usize::from(u16::from_be_bytes(region)));
            let layer = number
                .copied()
                .flatten()
                .map(|region| self.layers.of(region));
            self.places.push(layer.unwrap_or(0));
        }
        self.data = Some(vsindex);
        if self.layers.room(0) {
            self.layers.fill();
            let others = self.layers.points.len() - 1;
            self.operands.resize_with(others, || vec![0.0; CFF2_STACK]);
            self.spent += LAYER * others as u64;
        }
    }

    /// Whether the variations may choose what the operator `op` over `operands`
    /// draws: the subroutine it calls, or the axis along which a `flex1` goes
    /// farther. O(l) for l layers.
    fn branches(&self, op: [u8; 2], operands: &[f32]) -> bool {
        match op {
            [10 | 29, _] => self.blended == operands.len(),
            [12, 37] if operands.len() == 11 => {
                let [x, y] = cff::flex1_reach(operands).map(f32::abs);
                let moves = self.operands.iter().flat_map(|own| cff::flex1_reach(own));
                let most: f32 = moves.map(f32::abs).sum();
                most > 0.0 && most >= (x - y).abs()
            }
            _ => false,
        }
    }

    /// Appends `verb` with its `points`.
    fn draw<const N: usize>(&mut self, verb: Verb, points: [Point; N]) {
        let [dx, dy] = self.offset;
        self.verbs.push(verb);
        self.layers.points[0].extend(points.map(|[x, y]| [x + dx, y + dy]));
    }
}

impl CffSink for Cff<'_> {
    const LAYERS: bool = true;

    fn blend(&mut self, place: usize, count: usize, deltas: &[f32], vsindex: u16) {
        if deltas.is_empty() || self.layers.still {
            return;
        }
        if self.data != Some(vsindex) {
            self.select(vsindex);
        }
        // Deltas that vary themselves make no sum.
        if self.blended > place + count {
            self.layers.stop();
        }
        if self.layers.still {
            return;
        }
        self.blended = place + count;
        let rows = deltas.chunks_exact(self.places.len());
        for (operand, deltas) in (place..).zip(rows) {
            for (&layer, delta) in self.places.iter().zip(deltas) {
                if layer > 0 {
                    self.operands[layer - 1][operand] += delta;
                }
            }
        }
    }

    fn operator(&mut self, op: [u8; 2], operands: &[f32]) {
        if self.branches(op, operands) {
            self.layers.stop();
        }
        // A call takes the number of its subroutine alone, which does not vary.
        let count = operands.len();
        if matches!(op, [10 | 29, _]) || !self.layers.room(count) {
            return;
        }
        let layers = self.layers.points[1..].iter_mut();
        self.spent += (count as u64 + LAYER) * layers.len() as u64;
        for (points, own) in layers.zip(&mut self.operands) {
            cff::draw_layer(op, operands, &own[..count], points);
            own[..count].fill(0.0);
        }
        self.blended = 0;
    }

    fn set_offset(&mut self, offset: Point) {
        self.offset = offset;
    }

    fn len(&self) -> usize {
        self.verbs.len()
    }
}

impl Sink for Cff<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.draw(Verb::Move, [[x, y]]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.draw(Verb::Line, [[x, y]]);
    }
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {
        unreachable!("cubic curves");
    }
    fn cubic_to(&mut self, ax: f32, ay: f32, bx: f32, by: f32, x: f32, y: f32) {
        self.draw(Verb::Cubic, [[ax, ay], [bx, by], [x, y]]);
    }
    fn close(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::cff::tests::{cff2, n};
    use crate::tables::cff::Cff as Table;

    /// The layers of a CFF2 glyph with the charstring `code`, whose font's one
    /// region has the number 5.
    fn layers(code: &[Vec<u8>]) -> Layers {
        let data = cff2(&[code.concat()]);
        let cff = Table::parse(&data, true).unwrap();
        let store = cff.variation_store(&data);
        let source = cff::Source {
            data: &data,
            cff: &cff,
            store: store.map(|store| Store::new(store).unwrap()),
            scalars: &[],
        };
        let (mut layers, mut scratch) = (Layers::default(), cff::Scratch::default());
        let mut work = Work::new(u64::MAX);
        Cff::read(&source, 0, &[Some(5)], &mut layers, &mut scratch, &mut work).unwrap();
        layers
    }

    #[test]
    fn a_region_moves_all_that_comes_after_its_deltas() {
        // rmoveto (10 + 4s, 20 − 2s), then hlineto 100 and 50 + 6s, for the
        // region's scalar s.
        let [move_to, lines] = [vec![2, 16, 21], vec![1, 16, 6]].map(|mut code| {
            code[0] += 139;
            code
        });
        let layers = layers(&[
            [n(10), n(20), n(4), n(-2), move_to].concat(),
            [n(100), n(50), n(6), lines].concat(),
        ]);
        assert_eq!(layers.regions, [5]);
        assert_eq!(
            layers.points[0],
            [[10.0, 20.0], [110.0, 20.0], [110.0, 70.0]]
        );
        assert_eq!(layers.points[1], [[4.0, -2.0], [4.0, -2.0], [4.0, 4.0]]);
        assert!(!layers.still);
    }

    #[test]
    fn a_flex_that_may_turn_leaves_an_outline_still() {
        // rmoveto (5, 5), then a flex1 of five steps (10, 8 + `delta` s) that
        // ends 5 farther on: 50 along x, and 40 + 5 `delta` s along y.
        for (delta, still) in [(1, false), (2, true), (-90, true)] {
            let step = [n(10), n(8), n(delta), n(1), vec![16]].concat();
            let flex = [step.repeat(5), n(5), vec![12, 37]].concat();
            let layers = layers(&[n(5), n(5), vec![21], flex]);
            assert_eq!(
                (layers.points[0].len(), layers.still),
                (7, still),
                "{delta}"
            );
        }
    }

    #[test]
    fn a_blend_of_blends_leaves_an_outline_still() {
        // vmoveto 10 + (3 + 2s)s.
        let inner = [n(3), n(2), n(1), vec![16]].concat();
        let layers = layers(&[n(10), inner, n(1), vec![16, 4], n(9), vec![6]]);
        assert_eq!(layers.points, [[[0.0, 10.0], [9.0, 10.0]]]);
        assert!(layers.still && layers.regions.is_empty());
    }
}

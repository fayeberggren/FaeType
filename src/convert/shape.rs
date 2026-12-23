//! A face's glyphs as a conversion reads them: each outline at the default
//! location, and what every region of its variations adds to it.
//!
//! An outline is linear in the scalars of its regions, so FæType's own
//! decoders give a region's part: the outline drawn with that region's
//! scalar 1 and the others 0, less the default one.

use std::cell::RefCell;
use std::collections::BTreeSet;

use super::variations::{Region, Regions};
use crate::container::Sfnt;
use crate::flatten::{Polygons, flatten_within};
use crate::outline::cff::{CFF_STACK, CFF2_STACK};
use crate::outline::{Command, Hints, IDENTITY, MAX_WORK, Pen, Point, Work, cff, glyf};
use crate::overlap::Sweep;
use crate::tables::cff::Cff;
use crate::tables::glyf::Loca;
use crate::tables::gvar::{Gvar, Location};
use crate::tables::metrics::{Head, Header, Metrics, Vorg, glyph_count};
use crate::tables::var::{self, Fvar, Store};
use crate::tables::{Error, Result, Tag};

/// The most regions of a glyph: those of a CFF2 `blend` beside the other
/// operands of its operator.
const MAX_REGIONS: usize = CFF2_STACK - 1 - CFF_STACK;

/// The most points of a glyph over all its layers.
const MAX_LAYERED: usize = 1 << 23;

/// The most points an outline is flattened to for the overlap test.
const MAX_FLAT: usize = 1 << 20;

/// What a contour is made of: the point it starts at, then its lines and
/// curves, each from the last point. It closes with a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verb {
    Move,
    Line,
    Quad,
    Cubic,
}

impl Verb {
    /// The points it takes.
    pub fn points(self) -> usize {
        match self {
            Verb::Move | Verb::Line => 1,
            Verb::Quad => 2,
            Verb::Cubic => 3,
        }
    }
}

/// An outline and its variations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    pub verbs: Vec<Verb>,
    /// The points at the default location, then for each of `regions` how
    /// far it moves each of them.
    pub layers: Vec<Vec<Point>>,
    pub regions: Vec<u16>,
    /// For each of `regions`, those before it that apply at its peak, by their
    /// place, and how far.
    pub shares: Vec<Vec<(usize, f32)>>,
}

impl Shape {
    /// `layers`, which are the shape's own with other points, `scale` times
    /// as large and on whole numbers; and their regions, without those that
    /// move nothing. The default outline is on the nearest, and each region's
    /// part takes the outline at the region's peak, where those before it
    /// apply as far as they do, to the nearest as well. So a point is off by
    /// half a unit at each peak, however many regions have a part there, and
    /// by no more between two. O(p × r²) for p points and r regions.
    pub fn on_grid(
        &self,
        layers: Vec<Vec<[f64; 2]>>,
        scale: f64,
    ) -> (Vec<Vec<[i32; 2]>>, Vec<u16>) {
        let mut regions = Vec::new();
        let mut whole_layers = Vec::with_capacity(layers.len());
        // How far each layer so far is from its places.
        let mut left: Vec<Vec<[f64; 2]>> = Vec::with_capacity(layers.len());
        for (at, mut layer) in layers.into_iter().enumerate() {
            for value in layer.as_flattened_mut() {
                *value *= scale;
            }
            let mut due = layer.clone();
            if at > 0 {
                let before = self.shares[at - 1].iter();
                let before = before.map(|&(place, share)| (place + 1, share));
                for (place, share) in before.chain([(0, 1.0)]) {
                    let due = due.as_flattened_mut().iter_mut();
                    for (due, left) in due.zip(left[place].as_flattened()) {
                        *due += left * f64::from(share);
                    }
                }
            }
            let mut whole_layer = vec![[0; 2]; layer.len()];
            let wholes = whole_layer.as_flattened_mut().iter_mut();
            let values = wholes.zip(due.as_flattened());
            for ((whole, due), left) in values.zip(layer.as_flattened_mut()) {
                // Halves upward, as `tables::round` has them.
                *whole = (due + 0.5).floor() as i32;
                *left -= f64::from(*whole);
            }
            left.push(layer);
            if at == 0 {
                whole_layers.push(whole_layer);
            } else if whole_layer.iter().any(|by| *by != [0; 2]) {
                whole_layers.push(whole_layer);
                regions.push(self.regions[at - 1]);
            }
        }
        (whole_layers, regions)
    }

    /// Its outline at the default location, or, for a `layer` after that,
    /// where the layer's region alone applies, whole. O(p) for p points.
    fn commands(&self, layer: usize) -> Vec<Command> {
        let mut points = self.layers[0].iter().zip(&self.layers[layer]);
        let mut next = || {
            let (from, by) = points.next().expect("a point for each verb");
            if layer == 0 {
                *from
            } else {
                [from[0] + by[0], from[1] + by[1]]
            }
        };
        (self.verbs.iter())
            .map(|verb| match verb {
                Verb::Move => Command::Move(next()),
                Verb::Line => Command::Line(next()),
                Verb::Quad => Command::Quad(next(), next()),
                Verb::Cubic => Command::Cubic(next(), next(), next()),
            })
            .collect()
    }
}

/// Where a glyph is placed, and how that varies.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Placement {
    pub advance: u16,
    /// The y of the vertical origin, where the font gives one.
    pub origin: Option<f32>,
    /// How far each region moves the horizontal advance, the vertical
    /// origin, and the vertical advance.
    pub moves: Vec<(u16, [f32; 3])>,
}

/// A face's outlines and metrics.
pub struct Glyphs<'a> {
    pub count: u16,
    pub units_per_em: u16,
    pub axes: usize,
    pub regions: Regions,
    pub hmtx: Metrics<'a>,
    pub vmtx: Option<Metrics<'a>>,
    /// Whether an outline drawn so far has stem hints.
    pub hinted: bool,
    /// The outlines drawn so far that came without their variations.
    pub still: usize,
    /// The bounds of the font's glyphs, as `head` gives them.
    pub bounds: [i16; 4],
    source: Source<'a>,
    /// `VVAR` read as `HVAR` is, for its advances.
    vvar: Option<var::Metrics<'a>>,
    /// The work that may still be spent.
    work: &'a mut u64,
    commands: Vec<Command>,
    polygons: Polygons,
    sweep: Sweep,
}

enum Source<'a> {
    Glyf {
        source: glyf::Source<'a>,
        scratch: glyf::Scratch,
    },
    Cff {
        data: &'a [u8],
        cff: Cff,
        store: Option<Store<'a>>,
        vorg: Option<Vorg<'a>>,
        hvar: Option<var::Metrics<'a>>,
        /// `VVAR`'s vertical origins.
        origins: Option<var::Metrics<'a>>,
        scratch: Box<cff::Scratch>,
    },
}

/// A location where one region alone applies, whole.
struct Only<'a>(&'a Region);

/// The default location, which notes every region asked for.
struct Noting<'a> {
    axes: usize,
    found: &'a RefCell<BTreeSet<Region>>,
}

/// An axis of a region, 0 whole where its peak is, as it then restricts
/// nothing. O(1).
fn axis([start, peak, end]: [i16; 3]) -> [i16; 3] {
    if peak == 0 {
        [0; 3]
    } else {
        [start, peak, end]
    }
}

/// An axis of a region that `gvar` gives, whose values are 16-bit ones.
fn tuple_axis(values: [i32; 3]) -> [i16; 3] {
    axis(values.map(|value| value as i16))
}

impl Location for Only<'_> {
    fn axes(&self) -> usize {
        self.0.len()
    }

    fn scalar(&self, region: impl Iterator<Item = [i32; 3]>) -> f32 {
        let same = region.map(tuple_axis).eq(self.0.iter().copied());
        f32::from(u8::from(same))
    }
}

impl Location for Noting<'_> {
    fn axes(&self) -> usize {
        self.axes
    }

    fn scalar(&self, region: impl Iterator<Item = [i32; 3]>) -> f32 {
        self.found
            .borrow_mut()
            .insert(region.map(tuple_axis).collect());
        0.0
    }
}

/// The region with number `index` of `store` over `axes` axes, `None` for
/// one that applies nowhere, which restricts an axis the font has not.
fn store_region(store: &Store, index: usize, axes: usize) -> Option<Region> {
    let bytes = store.region(index)?.as_chunks::<6>().0;
    let mut region: Vec<[i16; 3]> = (bytes.iter())
        .map(|&[a, b, c, d, e, f]| axis([[a, b], [c, d], [e, f]].map(i16::from_be_bytes)))
        .collect();
    if region.iter().skip(axes).any(|axis| axis[1] != 0) {
        return None;
    }
    region.resize(axes, [0; 3]);
    Some(region.into())
}

impl<'a> Glyphs<'a> {
    /// Those of `face`, which has `glyf` outlines, or CFF ones where `cff`,
    /// to be read for `work` at most. O(1), and O(a) for a axes.
    pub fn new(face: &'a Sfnt, cff: bool, work: &'a mut u64) -> Result<Glyphs<'a>> {
        let table = |tag| face.tables.get(&Tag::new(tag)).map(|table| &**table);
        let required = |tag, missing| table(tag).ok_or(Error::Malformed(missing));
        let head = Head::parse(required(b"head", "no head table")?)?;
        let mut count = glyph_count(required(b"maxp", "no maxp table")?)?;
        let hhea = Header::parse(required(b"hhea", "no hhea table")?)?;
        let hmtx = Metrics::new(required(b"hmtx", "no hmtx table")?, hhea.metrics)?;
        // Of the others, those that cannot be read are as good as missing, as
        // for `crate::face::Face`.
        let vmtx = table(b"vhea").zip(table(b"vmtx"));
        let vmtx = vmtx.and_then(|(vhea, vmtx)| {
            let vhea = Header::parse(vhea).ok()?;
            Metrics::new(vmtx, vhea.metrics).ok()
        });
        let fvar = table(b"fvar").and_then(|fvar| Fvar::parse(fvar).ok());
        let axes = fvar.map_or(0, |fvar| fvar.axes.len());
        let varied = |tag| table(tag).filter(|_| axes > 0);
        let vvar = varied(b"VVAR").filter(|vvar| vmtx.is_some() && var::Metrics::new(vvar).is_ok());
        let source = if cff {
            let (data, cff2) = match table(b"CFF2") {
                Some(data) => (data, true),
                None => (required(b"CFF ", "no CFF table")?, false),
            };
            let cff = Cff::parse(data, cff2)?;
            let store = cff.variation_store(data).filter(|_| axes > 0);
            Source::Cff {
                data,
                cff,
                store: store.and_then(|store| Store::new(store).ok()),
                vorg: table(b"VORG").and_then(|vorg| Vorg::new(vorg).ok()),
                hvar: varied(b"HVAR").and_then(|hvar| var::Metrics::new(hvar).ok()),
                origins: vvar.and_then(var::Metrics::origins),
                scratch: Box::default(),
            }
        } else {
            let glyf = required(b"glyf", "no glyf table")?;
            let loca = required(b"loca", "no loca table")?;
            // A subset may count glyphs that its `loca` has no place for.
            let room = Loca::room(loca.len(), head.long_loca);
            count = count.min(room.try_into().unwrap_or(u16::MAX));
            let loca = Loca::new(loca, head.long_loca, count)?;
            if glyf::face_needs_bytecode(head.units_per_em, glyf, &loca, count) {
                return Err(Error::Unsupported("a font that needs its bytecode"));
            }
            let source = glyf::Source {
                glyf,
                loca,
                hmtx,
                vmtx,
                vertical: (hhea.ascender, hhea.descender),
                gvar: varied(b"gvar").and_then(|gvar| Gvar::new(gvar, axes).ok()),
            };
            Source::Glyf {
                source,
                scratch: glyf::Scratch::default(),
            }
        };
        if count == 0 {
            return Err(Error::Malformed("no glyphs"));
        }
        Ok(Glyphs {
            count,
            units_per_em: head.units_per_em,
            axes,
            regions: Regions::default(),
            hmtx,
            vmtx,
            hinted: false,
            still: 0,
            bounds: head.bounds,
            source,
            vvar: vvar.and_then(|vvar| var::Metrics::new(vvar).ok()),
            work,
            commands: Vec::new(),
            polygons: Polygons::default(),
            sweep: Sweep::default(),
        })
    }

    /// Takes the `spent` work, and one unit for the step that took it, from
    /// what may still be spent, or fails where that is less. O(1).
    pub fn charge(&mut self, spent: u64) -> Result<()> {
        let left = self.work.checked_sub(spent + 1);
        *self.work = left.ok_or(Error::Limit("outline work of a conversion"))?;
        Ok(())
    }

    /// Draws `glyph` of a `glyf` face at `location`, and says whether it
    /// could. O(w) for w units of [`Work`].
    fn draw_glyf(&mut self, glyph: u16, location: &impl Location) -> Result<bool> {
        let Source::Glyf { source, scratch } = &mut self.source else {
            unreachable!("glyf outlines");
        };
        self.commands.clear();
        let mut pen = Pen::new(&mut self.commands, IDENTITY, self.units_per_em);
        let mut work = Work::new(MAX_WORK);
        let drawn = glyf::outline(source, glyph, location, scratch, &mut pen, &mut work);
        self.charge(work.spent)?;
        Ok(drawn.is_ok())
    }

    /// Draws `glyph` of a CFF face with its CFF2 store's regions at
    /// `scalars`, and says whether it could. O(w) for w units of [`Work`].
    fn draw_cff(&mut self, glyph: u16, scalars: &[f32]) -> Result<bool> {
        let Source::Cff {
            data,
            cff,
            store,
            scratch,
            ..
        } = &mut self.source
        else {
            unreachable!("CFF outlines");
        };
        let source = cff::Source {
            data,
            cff,
            store: *store,
            scalars,
        };
        self.commands.clear();
        let mut pen = Pen::new(&mut self.commands, IDENTITY, self.units_per_em);
        let (mut hints, mut work) = (Hints::default(), Work::new(MAX_WORK));
        let drawn = cff::outline_into(&source, glyph, &mut hints, scratch, &mut pen, &mut work);
        self.hinted |= !hints.stems.is_empty();
        self.charge(work.spent)?;
        Ok(drawn.is_ok())
    }

    /// The points of the commands drawn. O(c) for c commands.
    fn points(&self) -> Vec<Point> {
        let mut points = Vec::with_capacity(self.commands.len());
        for command in &self.commands {
            match *command {
                Command::Close => {}
                Command::Move(p) | Command::Line(p) => points.push(p),
                Command::Quad(c, p) => points.extend([c, p]),
                Command::Cubic(c, d, p) => points.extend([c, d, p]),
            }
        }
        points
    }

    /// Adds what the commands drawn move of `shape` to its layer of
    /// `region`, and says whether they have its points and it has room for
    /// them. O(p + r) for p points and r regions.
    fn layer(&mut self, shape: &mut Shape, region: Region) -> Result<bool> {
        let mut points = self.points();
        let default = &shape.layers[0];
        if points.len() != default.len() {
            return Ok(false);
        }
        for (point, default) in points.iter_mut().zip(default) {
            *point = [point[0] - default[0], point[1] - default[1]];
        }
        if points.iter().all(|point| *point == [0.0; 2]) {
            return Ok(true);
        }
        let id = self.regions.id(region)?;
        if let Some(at) = shape.regions.iter().position(|&other| other == id) {
            let layer = shape.layers[at + 1].iter_mut().flatten();
            for (sum, delta) in layer.zip(points.iter().flatten()) {
                *sum += delta;
            }
            return Ok(true);
        }
        if shape.regions.len() == MAX_REGIONS
            || points.len() * (shape.layers.len() + 1) > MAX_LAYERED
        {
            return Ok(false);
        }
        shape.layers.push(points);
        shape.regions.push(id);
        Ok(true)
    }

    /// The outline of `glyph`, `None` where it has none that can be read.
    /// An outline with more regions than there is room for, or that is no sum
    /// of its regions' parts, as one with a blend of blends is not, comes
    /// without them, and [`Glyphs::still`] counts it.
    /// O(r × (w + r × a)) for its r regions of a axes and w units of [`Work`].
    pub fn shape(&mut self, glyph: u16) -> Result<Option<Shape>> {
        let found = RefCell::default();
        let axes = self.axes;
        let noting = Noting {
            axes,
            found: &found,
        };
        let store = match self.source {
            Source::Glyf { .. } => None,
            Source::Cff { store, .. } => Some(store),
        };
        let drawn = match store {
            None => self.draw_glyf(glyph, &noting)?,
            Some(_) => self.draw_cff(glyph, &[])?,
        };
        if !drawn {
            return Ok(None);
        }
        let verbs = self.commands.iter().filter_map(|command| {
            Some(match command {
                Command::Close => return None,
                Command::Move(_) => Verb::Move,
                Command::Line(_) => Verb::Line,
                Command::Quad(..) => Verb::Quad,
                Command::Cubic(..) => Verb::Cubic,
            })
        });
        let mut shape = Shape {
            verbs: verbs.collect(),
            layers: vec![self.points()],
            ..Shape::default()
        };
        let mut whole = true;
        for region in found.into_inner() {
            whole = self.draw_glyf(glyph, &Only(&region))? && self.layer(&mut shape, region)?;
            if !whole {
                break;
            }
        }
        if let Some(Some(store)) = store {
            let mut scalars = vec![0.0; store.region_count()];
            let mut halves = scalars.clone();
            for index in 0..scalars.len() {
                let Some(region) = store_region(&store, index, axes) else {
                    continue;
                };
                scalars[index] = 1.0;
                let drawn = self.draw_cff(glyph, &scalars)?;
                scalars[index] = 0.0;
                halves[index] = 0.5;
                whole = drawn && self.layer(&mut shape, region)?;
                if !whole {
                    break;
                }
            }
            if whole && !shape.regions.is_empty() {
                whole = self.draw_cff(glyph, &halves)? && self.halfway(&shape);
            }
        }
        if !whole {
            shape.layers.truncate(1);
            shape.regions.clear();
            self.still += 1;
        }
        self.order(&mut shape)?;
        Ok(Some(shape))
    }

    /// Whether the points of the commands drawn are those of `shape` where
    /// every region applies by half. O(p × r) for p points and r regions.
    fn halfway(&self, shape: &Shape) -> bool {
        let points = self.points();
        points.len() == shape.layers[0].len()
            && points.iter().enumerate().all(|(at, point)| {
                [0, 1].iter().all(|&axis| {
                    let parts = shape.layers[1..].iter().map(|layer| layer[at][axis] / 2.0);
                    let sum = shape.layers[0][at][axis] + parts.sum::<f32>();
                    (sum - point[axis]).abs() < 0.25
                })
            })
    }

    /// Orders the regions of `shape`, those that restrict fewer axes first and
    /// of these the wider, and finds their shares. O(r² × a) for r regions of a
    /// axes.
    fn order(&mut self, shape: &mut Shape) -> Result<()> {
        let mut order: Vec<usize> = (0..shape.regions.len()).collect();
        order.sort_by_cached_key(|&at| {
            let id = shape.regions[at];
            let region = self.regions.get(id);
            let restricted = region.iter().filter(|axis| axis[1] != 0).count();
            let sum = |of: fn(&[i16; 3]) -> i32| -region.iter().map(of).sum::<i32>();
            let wide = sum(|&[start, _, end]| i32::from(end) - i32::from(start));
            (restricted, wide, sum(|axis| i32::from(axis[1]).abs()), id)
        });
        let take = |at: &usize| std::mem::take(&mut shape.layers[at + 1]);
        let layers: Vec<Vec<Point>> = order.iter().map(take).collect();
        shape.layers.truncate(1);
        shape.layers.extend(layers);
        shape.regions = order.iter().map(|&at| shape.regions[at]).collect();
        self.charge((order.len() * order.len() * self.axes) as u64)?;
        let shares = shape.regions.iter().enumerate().map(|(at, &region)| {
            let before = shape.regions[..at].iter().enumerate();
            before
                .map(|(place, &other)| (place, self.regions.share(other, region)))
                .filter(|(_, share)| *share != 0.0)
                .collect()
        });
        shape.shares = shares.collect();
        let shares: usize = shape.shares.iter().map(Vec::len).sum();
        self.charge((shares * shape.layers[0].len()) as u64)
    }

    /// Whether contours of `shape` overlap, at the default location or where
    /// any one region applies whole, by FæType's own test on it at a font
    /// unit a pixel, for which one of more than [`MAX_FLAT`] points does.
    /// O(as for [`Sweep::overlaps`]) for each layer.
    pub fn overlaps(&mut self, shape: &Shape) -> Result<bool> {
        for layer in 0..shape.layers.len() {
            self.polygons.clear();
            let flat = flatten_within(&shape.commands(layer), &mut self.polygons, MAX_FLAT);
            let (overlap, work) = match flat {
                Some(_) => self.sweep.overlaps(&self.polygons, u64::MAX),
                None => (true, 0),
            };
            self.charge(work + flat.unwrap_or(MAX_FLAT) as u64)?;
            if overlap {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The horizontal advance, vertical origin, and vertical advance that
    /// the phantom points of `glyph` give at `location`, 0 where they cannot
    /// be read. O(w) for w units of [`Work`].
    fn phantoms(&mut self, glyph: u16, location: &impl Location) -> Result<[f32; 3]> {
        let Source::Glyf { source, scratch } = &mut self.source else {
            unreachable!("glyf outlines");
        };
        let mut work = Work::new(MAX_WORK);
        let phantoms = glyf::phantoms(source, glyph, location, scratch, &mut work);
        self.charge(work.spent)?;
        let [left, right, top, bottom] = phantoms.unwrap_or_default();
        Ok([right[0] - left[0], top[1], top[1] - bottom[1]])
    }

    /// Where `glyph` is placed. O(r × w) for its r regions and w units of
    /// [`Work`], or for r regions of a table of metrics and the w ≤ r it sums
    /// for a glyph.
    pub fn placement(&mut self, glyph: u16) -> Result<Placement> {
        let mut placement = Placement {
            advance: self.hmtx.advance(glyph),
            ..Placement::default()
        };
        let (axes, vvar) = (self.axes, self.vvar);
        let (hvar, origins) = match &self.source {
            Source::Cff {
                vorg,
                hvar,
                origins,
                ..
            } => {
                let vorg = vorg.filter(|_| self.vmtx.is_some());
                placement.origin = vorg.map(|vorg| vorg.origin(glyph).into());
                (*hvar, *origins)
            }
            Source::Glyf { .. } => {
                let found = RefCell::default();
                let noting = Noting {
                    axes,
                    found: &found,
                };
                let base = self.phantoms(glyph, &noting)?;
                placement.origin = self.vmtx.map(|_| base[1]);
                for region in found.into_inner() {
                    let there = self.phantoms(glyph, &Only(&region))?;
                    let mut moves = [0, 1, 2].map(|i| there[i] - base[i]);
                    if vvar.is_some() {
                        // Its vertical advances are the ones that count.
                        moves[2] = 0.0;
                    }
                    if moves != [0.0; 3] {
                        placement.moves.push((self.regions.id(region)?, moves));
                    }
                }
                (None, None)
            }
        };
        let moved = |place: usize, scalars: &[f32]| match place {
            0 => hvar.map_or(0.0, |hvar| hvar.advance(glyph, scalars)),
            1 => origins.map_or(0.0, |origins| origins.advance(glyph, scalars)),
            _ => vvar.map_or(0.0, |vvar| vvar.advance(glyph, scalars)),
        };
        let stores = [
            hvar.map(|hvar| hvar.store),
            origins.map(|origins| origins.store),
            vvar.map(|vvar| vvar.store),
        ];
        for (place, store) in stores.into_iter().enumerate() {
            let Some(store) = store else {
                continue;
            };
            let count = store.region_count();
            self.charge((count * store.max_regions()) as u64)?;
            let mut scalars = vec![0.0; count];
            for index in 0..count {
                scalars[index] = 1.0;
                let delta = moved(place, &scalars);
                scalars[index] = 0.0;
                if delta == 0.0 {
                    continue;
                }
                if let Some(region) = store_region(&store, index, axes) {
                    let id = self.regions.id(region)?;
                    let found = placement.moves.iter().position(|&(other, _)| other == id);
                    let at = found.unwrap_or(placement.moves.len());
                    if found.is_none() {
                        placement.moves.push((id, [0.0; 3]));
                    }
                    placement.moves[at].1[place] += delta;
                }
            }
        }
        Ok(placement)
    }
}

#[cfg(test)]
mod tests {
    use super::super::truetype::{Contours, Variations};
    use super::super::variations;
    use super::*;
    use crate::tables::glyf::Packed;

    #[test]
    fn each_peak_makes_good_what_the_others_left() {
        // Each part is 0,4 units, which alone rounds to nothing; at the peak
        // of the last, all three before it apply.
        let shape = Shape {
            regions: vec![7, 8, 9],
            shares: vec![vec![], vec![], vec![(0, 1.0), (1, 0.5)]],
            ..Shape::default()
        };
        let layers = vec![
            vec![[10.4, -10.4]],
            vec![[0.4, 0.4]],
            vec![[0.4, -0.4]],
            vec![[0.4; 2]],
        ];
        let (layers, regions) = shape.on_grid(layers, 1.0);
        // At the peaks the point is at (10,8; −10), (10,8; −10,8), and
        // (11,4; −9,8).
        assert_eq!(layers, [[[10, -10]], [[1, 0]], [[1, -1]], [[0, 1]]]);
        assert_eq!(regions, [7, 8, 9]);
    }

    #[test]
    fn regions_come_from_the_widest_in() {
        let head = Tag::new(b"head");
        let data = include_bytes!("../../tests/fonts/ComicMono.ttf");
        let face = Sfnt::read(data, 0).unwrap();
        assert!(face.tables.contains_key(&head));
        let mut work = u64::MAX;
        let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
        glyphs.axes = 2;
        let [half, one] = [0x2000, 0x4000];
        let regions = [
            [[0, one, one], [0, one, one]],
            [[0, half, one], [0; 3]],
            [[0, one, one], [0; 3]],
            [[-one, -one, 0], [0; 3]],
        ];
        let ids = regions.map(|region| glyphs.regions.id(region.into()).unwrap());
        let mut shape = Shape {
            layers: (0..5).map(|at| vec![[at as f32; 2]]).collect(),
            regions: ids.to_vec(),
            ..Shape::default()
        };
        glyphs.order(&mut shape).unwrap();
        assert_eq!(shape.regions, [ids[2], ids[3], ids[1], ids[0]]);
        let layers: Vec<f32> = shape.layers.iter().map(|layer| layer[0][0]).collect();
        assert_eq!(layers, [0.0, 3.0, 4.0, 2.0, 1.0]);
        // The whole axis applies by half where its middle has its peak, and
        // whole in the corner, where the middle does not.
        assert_eq!(
            shape.shares,
            [vec![], vec![], vec![(0, 0.5)], vec![(0, 1.0)]]
        );
    }

    /// A font of one glyph, which `regions` regions move, on one axis.
    fn moved(regions: u16) -> Sfnt<'static> {
        let data = include_bytes!("../../tests/fonts/ComicMono.ttf");
        let mut face = Sfnt::read(data, 0).unwrap();
        let mut list = Regions::default();
        let ids = (1..=regions as i16).map(|peak| list.id([[0, peak, 0x4000]].into()).unwrap());
        let ids: Vec<u16> = ids.collect();
        let points = vec![[0.0, 0.0], [0.0, 50.0], [100.0, 50.0]];
        let mut shape = Shape {
            verbs: vec![Verb::Move, Verb::Line, Verb::Line],
            layers: vec![vec![[1.0, 0.0]; 3]; ids.len() + 1],
            shares: vec![vec![]; ids.len()],
            regions: ids,
        };
        shape.layers[0] = points;
        let (contours, _) = Contours::new(&shape, 0.5, &mut 0).unwrap();
        let (mut glyf, mut variations) = (Vec::new(), Variations::default());
        contours
            .write(&mut glyf, false, &mut Packed::default())
            .unwrap();
        variations.push(&contours, &[]);
        let axis = [
            &b"\0\x01\0\0\0\x10\0\x02\0\x01\0\x14\0\0\0\x08"[..],
            b"wght\0\0\0\0\0\0\0\0\0\x01\0\0\0\0\x01\0",
        ];
        let offsets = [0, glyf.len() as u32];
        let mut maxp = face.tables[&Tag::new(b"maxp")].to_vec();
        maxp[4..6].copy_from_slice(&[0, 1]);
        for (tag, table) in [
            (b"loca", crate::tables::glyf::loca(&offsets, false).0),
            (b"glyf", glyf),
            (b"gvar", variations.write(&list, 1).0),
            (b"fvar", axis.concat()),
            (b"maxp", maxp),
        ] {
            face.tables.insert(Tag::new(tag), table.into());
        }
        face
    }

    #[test]
    fn a_glyph_of_more_regions_than_a_blend_takes_stays_still() {
        for (regions, layers, still) in [(464, 465, 0), (465, 1, 1)] {
            let (face, mut work) = (moved(regions), u64::MAX);
            let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
            let shape = glyphs.shape(0).unwrap().unwrap();
            assert_eq!((shape.layers.len(), glyphs.still), (layers, still));
        }
    }

    #[test]
    fn vertical_advances_vary_as_vvar_has_them() {
        let mut face = moved(1);
        let (mut store, mut list) = (variations::Store::default(), Regions::default());
        let region = list.id([[0, 1, 0x4000]].into()).unwrap();
        let row = store.row(&[(region, 30)]).unwrap();
        let vvar = store.metrics([vec![row], vec![row]], &list, 1);
        face.tables.insert(Tag::new(b"VVAR"), vvar.into());
        for (tag, from) in [(b"vhea", b"hhea"), (b"vmtx", b"hmtx")] {
            let table = face.tables[&Tag::new(from)].clone();
            face.tables.insert(Tag::new(tag), table);
        }
        let mut work = u64::MAX;
        let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
        let moves = glyphs.placement(0).unwrap().moves;
        assert_eq!(moves, [(0, [0.0, 0.0, 30.0])]);
    }
}

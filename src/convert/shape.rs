//! A face's glyphs as a conversion takes them: each outline at the default
//! location with what every region of its variations adds to it, and its
//! metrics.

use std::collections::BTreeMap;
use std::ops::Range;

use super::layers::{self, Contours, Layers, POINTS};
use super::variations::{Regions, axis};
use crate::container::Sfnt;
use crate::flatten::{Polygons, flatten_within};
use crate::outline::{Command, Point, Work, cff, glyf, limit};
use crate::overlap::{Answer, Union};
use crate::paint::{Affine, apply};
use crate::raster::{self, FillRule};
use crate::tables::cff::Cff;
use crate::tables::glyf::Loca;
use crate::tables::gvar::Gvar;
use crate::tables::metrics::{Head, Header, Metrics, Vorg, glyph_count};
use crate::tables::var::{self, Fvar, Store};
use crate::tables::{Error, Result, Tag};

/// The most points that a contour which varies may have in all of its layers.
const VARIED: usize = 1 << 20;

/// The work in parts of a unit, as [`POINTS`] has them, measured: of a point in a
/// layer, to read it and to place it, of a point in a share of another layer, and
/// of such a share beside its points.
const READ: usize = 10;
const PLACED: usize = 16;
const SHARED: usize = 1;
const SHARE: usize = 4;

/// The parts of a layer, as [`Grid::next`] adds them, that its points take
/// themselves with all that is done to each, measured.
const GRIDDED: usize = 32;

/// The work of a glyph beside that on its outline, measured: an empty one takes
/// 3.000 to 6.000 instructions.
const GLYPH: u64 = 128;

/// The work of a region's part in the metrics of a glyph, measured.
const MOVED: u64 = 16;

/// The work of numbering a region, and of each of its axes, measured.
const NUMBERED: u64 = 16;
const AXIS: u64 = 4;

/// The most units per em a font may have.
const MAX_UNITS: u16 = 1 << 14;

/// The most points an outline is flattened to for finding its union.
const MAX_FLAT: usize = 1 << 20;

/// What a unit of a union's work counts, of at most about 350 instructions
/// ([`Union::lines`]), beside the points alone, which count as one each.
const UNITED: u64 = 8;

/// What a contour is made of: the point it starts at, then its lines and
/// curves, each from the last point. It closes with a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    /// The two points of a layer, which may be one, halfway between which
    /// each point of the verbs lies; none where the layers have the verbs'
    /// own.
    pub halves: Vec<[u32; 2]>,
    pub regions: Vec<u16>,
    /// For each of `regions`, those before it that apply at its peak, by their
    /// place, and how far.
    pub shares: Vec<Vec<(usize, f32)>>,
}

impl Shape {
    /// The points of the verbs at `range` in `layer`, none farther from the origin
    /// than a face's may lie. O(p) for p points.
    pub fn points(&self, layer: usize, range: Range<usize>) -> impl Iterator<Item = Point> {
        let points = &self.layers[layer];
        let limit = limit(MAX_UNITS);
        let point = move |at: usize| match self.halves.get(at) {
            None => points[at],
            Some(halves) => {
                let [a, b] = halves.map(|number| points[number as usize]);
                [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
            }
        };
        range.map(move |at| point(at).map(|value| value.clamp(-limit, limit)))
    }

    /// The points of its verbs. O(1).
    pub fn count(&self) -> usize {
        if self.halves.is_empty() {
            self.layers[0].len()
        } else {
            self.halves.len()
        }
    }

    /// Each of its contours, with the range of its points.
    pub fn contours(&self) -> impl Iterator<Item = (&[Verb], Range<usize>)> {
        let mut end = 0;
        (self.verbs.chunk_by(|_, next| *next != Verb::Move)).map(move |verbs| {
            let start = end;
            end += verbs.iter().map(|verb| verb.points()).sum::<usize>();
            (verbs, start..end)
        })
    }

    /// Has in `layers` the points at `range` of every layer. `None` where they vary,
    /// and are more than [`VARIED`] in all layers. The work joins `work`. O(p × l) for
    /// p points in l layers.
    pub fn read(
        &self,
        range: Range<usize>,
        layers: &mut Vec<Vec<[f64; 2]>>,
        work: &mut u64,
    ) -> Option<()> {
        let count = range.len() * self.layers.len();
        if self.layers.len() > 1 && count > VARIED {
            return None;
        }
        *work += (READ * count) as u64 / POINTS;
        layers.resize_with(self.layers.len(), Vec::new);
        for (layer, points) in layers.iter_mut().enumerate() {
            let own = self.points(layer, range.clone());
            points.clear();
            points.extend(own.map(|point| point.map(f64::from)));
        }
        Some(())
    }

    /// Has the points in `layers`, as [`Shape::read`] has them, where they are at
    /// the peak of each layer's region, where the default ones and its shares of
    /// others apply too. The work, with that of [`Shape::wholes`], joins `work`.
    /// O(p × (l + s)) for p points in l layers with s shares.
    pub fn rise(&self, layers: &mut [Vec<[f64; 2]>], work: &mut u64) {
        let count = layers[0].len();
        let shares = self.shares.iter().map(Vec::len).sum::<usize>();
        let places = count * (PLACED * layers.len() + SHARED * shares);
        *work += (places + SHARE * shares) as u64 / POINTS;
        for layer in (1..layers.len()).rev() {
            let (before, own) = layers.split_at_mut(layer);
            for (place, share) in self.before(layer) {
                let before = before[place].as_flattened();
                for (own, other) in own[0].as_flattened_mut().iter_mut().zip(before) {
                    *own += other * share;
                }
            }
        }
    }

    /// Points that lie at `peaks`, as [`Shape::rise`] has them, on a grid of
    /// `scale` places to the unit: the default ones on the nearest, and each
    /// region's part takes those at its peak, where the ones before it apply as far
    /// as they do, to the nearest as well. So a point is off by half a place at each
    /// peak, however many regions have a part there, and by no more between two.
    /// O(p × (l + s)) as there.
    pub fn wholes(&self, peaks: &[Vec<[f64; 2]>], scale: f64) -> Vec<Vec<[i32; 2]>> {
        let mut wholes: Vec<Vec<[i32; 2]>> = Vec::with_capacity(peaks.len());
        let mut left = Vec::new();
        for (layer, peaks) in peaks.iter().enumerate() {
            left.clear();
            left.extend(peaks.iter().map(|point| point.map(|value| value * scale)));
            for (place, share) in self.before(layer) {
                let before = wholes[place].as_flattened();
                for (left, other) in left.as_flattened_mut().iter_mut().zip(before) {
                    *left -= f64::from(*other) * share;
                }
            }
            // Halves upward, as `tables::round` has them.
            let whole = |left: &[f64; 2]| left.map(|value| (value + 0.5).floor() as i32);
            wholes.push(left.iter().map(whole).collect());
        }
        wholes
    }

    /// The layers before `layer` that apply at its region's peak, and how far, the
    /// default one last.
    fn before(&self, layer: usize) -> impl Iterator<Item = (usize, f64)> {
        let shares = layer.checked_sub(1).map(|region| &self.shares[region]);
        let default = shares.map(|_| (0, 1.0));
        let shares = shares.into_iter().flatten();
        let shares = shares.map(|&(place, share)| (place + 1, f64::from(share)));
        shares.chain(default)
    }

    /// Its outline at the default location, or, for a `layer` after that,
    /// where the layer's region alone applies, whole. O(p) for p points.
    fn commands(&self, layer: usize) -> Vec<Command> {
        let [mut default, mut moved] = [0, layer].map(|layer| self.points(layer, 0..self.count()));
        let mut next = || {
            let from = default.next().expect("a point for each verb");
            let moves = (layer > 0).then(|| moved.next()).flatten();
            moves.map_or(from, |by| [from[0] + by[0], from[1] + by[1]])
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

/// A shape's layers on whole numbers, one after another. The default outline
/// is on the nearest, and each region's part takes the outline at the region's
/// peak, where those before it apply as far as they do, to the nearest as
/// well. So a point is off by half a unit at each peak, however many regions
/// have a part there, and by no more between two.
#[derive(Debug)]
pub struct Grid<'a> {
    shares: &'a [Vec<(usize, f32)>],
    /// How far each layer so far is from its places, nothing for one that
    /// lies on them.
    left: Vec<Vec<Point>>,
}

impl<'a> Grid<'a> {
    pub fn new(shape: &'a Shape) -> Grid<'a> {
        Grid {
            shares: &shape.shares,
            left: Vec::with_capacity(shape.layers.len()),
        }
    }

    /// The next layer, its points at `places`, on whole numbers; `None` for a
    /// region's that moves nothing. The work joins `work`. O(p × (s + 1)) for p
    /// points and the s regions before it that apply at its peak.
    pub fn next(&mut self, places: Vec<[f64; 2]>, work: &mut u64) -> Option<Vec<[i32; 2]>> {
        let at = self.left.len();
        let before = if at > 0 {
            &self.shares[at - 1][..]
        } else {
            &[]
        };
        let shares = before.len();
        let before = before.iter().map(|&(place, share)| (place + 1, share));
        let default = (at > 0).then_some((0, 1.0));
        let parted = |&(place, _): &(usize, f32)| !self.left[place].is_empty();
        // What those before leave at this one's peak.
        let mut due: Vec<Point> = vec![[0.0; 2]; places.len()];
        let mut parts = GRIDDED;
        for (place, share) in before.chain(default).filter(parted) {
            parts += 1;
            let due = due.as_flattened_mut().iter_mut();
            for (due, left) in due.zip(self.left[place].as_flattened()) {
                *due += left * share;
            }
        }
        *work += (parts * places.len() + 2 * shares) as u64 / POINTS;
        // Halves upward, as `tables::round` has them.
        let whole = |(place, due): (&[f64; 2], &Point)| {
            [0, 1].map(|axis| (place[axis] + f64::from(due[axis]) + 0.5).floor() as i32)
        };
        let wholes: Vec<[i32; 2]> = places.iter().zip(&due).map(whole).collect();
        let left = places
            .iter()
            .zip(&wholes)
            .map(|(place, whole)| [0, 1].map(|axis| (place[axis] - f64::from(whole[axis])) as f32));
        let mut left: Vec<Point> = left.collect();
        if left.iter().all(|left| *left == [0.0; 2]) {
            left.clear();
        }
        self.left.push(left);
        (at == 0 || wholes.iter().any(|by| *by != [0; 2])).then_some(wholes)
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
    pub moves: BTreeMap<u16, [f32; 3]>,
}

impl Placement {
    /// Adds the `deltas` that a table's regions, which have the numbers
    /// `regions`, give the metric at `place`, and returns how many there are.
    /// O(d × log d) for d deltas.
    fn vary(&mut self, place: usize, deltas: Vec<(usize, f32)>, regions: &[Option<u16>]) -> usize {
        for &(region, delta) in &deltas {
            if let Some(Some(region)) = regions.get(region) {
                self.moves.entry(*region).or_default()[place] += delta;
            }
        }
        deltas.len()
    }
}

/// The order of an outline's regions: those that restrict fewer axes first, and
/// of these the wider.
#[derive(Debug, Default)]
struct Order {
    /// The regions as the outline had them.
    regions: Vec<u16>,
    /// Their places there, in order, and the [`Shape::shares`] of each.
    places: Vec<usize>,
    shares: Vec<Vec<(usize, f32)>>,
}

impl Order {
    /// That of `regions`, by their numbers in `all`. O(r² × a) for r regions of
    /// a axes.
    fn new(all: &Regions, regions: &[u16]) -> Order {
        let mut places: Vec<usize> = (0..regions.len()).collect();
        places.sort_by_cached_key(|&at| {
            let region = all.get(regions[at]);
            let restricted = region.iter().filter(|axis| axis[1] != 0).count();
            let sum = |of: fn(&[i16; 3]) -> i32| -region.iter().map(of).sum::<i32>();
            let wide = sum(|&[start, _, end]| i32::from(end) - i32::from(start));
            let far = sum(|axis| i32::from(axis[1]).abs());
            (restricted, wide, far, regions[at])
        });
        let shares = places.iter().enumerate().map(|(place, &at)| {
            let before = places[..place].iter().enumerate();
            before
                .map(|(place, &other)| (place, all.share(regions[other], regions[at])))
                .filter(|(_, share)| *share != 0.0)
                .collect()
        });
        Order {
            regions: regions.to_vec(),
            shares: shares.collect(),
            places,
        }
    }
}

/// Takes the `spent` units from `work`, or fails where that has fewer. O(1).
pub fn charge(work: &mut u64, spent: u64) -> Result<()> {
    let left = work.checked_sub(spent);
    *work = left.ok_or(Error::Limit("work of a conversion"))?;
    Ok(())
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
    /// The outline of the last glyph read, `None` where it has none that can be
    /// read.
    pub shape: Option<Shape>,
    source: Source<'a>,
    /// What takes the charstrings of each font of a CFF table to font units,
    /// none where all are in them.
    pub matrices: &'a [Affine],
    /// `VVAR` read as `HVAR` is, for its advances.
    vvar: Option<Numbered<var::Metrics<'a>>>,
    /// The work that may still be spent.
    work: &'a mut u64,
    layers: Layers,
    /// The orders of the last two outlines' regions that differ, the later first.
    orders: [Order; 2],
    polygons: Polygons,
    union: Union,
}

/// A table with deltas by region, and the font's number for each region of its
/// store, `None` for one that applies nowhere.
type Numbered<T> = (T, Vec<Option<u16>>);

enum Source<'a> {
    Glyf {
        source: glyf::Source<'a>,
        scratch: glyf::Scratch,
    },
    Cff {
        data: &'a [u8],
        cff: Cff,
        store: Option<Numbered<Store<'a>>>,
        vorg: Option<Vorg<'a>>,
        hvar: Option<Numbered<var::Metrics<'a>>>,
        /// `VVAR`'s vertical origins.
        origins: Option<Numbered<var::Metrics<'a>>>,
        scratch: Box<cff::Scratch>,
    },
}

/// `table` with the numbers in `regions` of those of its `store`, where one
/// that restricts an axis past the font's `axes` applies nowhere. It takes from
/// `work`. O(r × a) for r regions of a axes.
fn numbered<T>(
    table: Option<T>,
    store: impl Fn(&T) -> &Store,
    axes: usize,
    regions: &mut Regions,
    work: &mut u64,
) -> Result<Option<Numbered<T>>> {
    let Some(table) = table else {
        return Ok(None);
    };
    let store = store(&table);
    let count = store.region_count() as u64;
    charge(work, count * (NUMBERED + AXIS * axes as u64))?;
    let number = |index| {
        let bytes = store.region(index).unwrap_or_default().as_chunks::<6>().0;
        let mut region: Vec<[i16; 3]> = (bytes.iter())
            .map(|&[a, b, c, d, e, f]| axis([[a, b], [c, d], [e, f]].map(i16::from_be_bytes)))
            .collect();
        if region.iter().skip(axes).any(|axis| axis[1] != 0) {
            return Ok(None);
        }
        region.resize(axes, [0; 3]);
        regions.id(region.into()).map(Some)
    };
    let numbers: Result<Vec<Option<u16>>> = (0..store.region_count()).map(number).collect();
    Ok(Some((table, numbers?)))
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
        let fvar = table(b"fvar");
        // A unit for each byte, as it is read whole, its named instances too.
        charge(work, fvar.map_or(0, |fvar| fvar.len() as u64))?;
        let fvar = fvar.and_then(|fvar| Fvar::parse(fvar).ok());
        let axes = fvar.map_or(0, |fvar| fvar.axes.len());
        let varied = |tag| table(tag).filter(|_| axes > 0);
        let vvar = varied(b"VVAR").filter(|vvar| vmtx.is_some() && var::Metrics::new(vvar).is_ok());
        let mut regions = Regions::default();
        let source = if cff {
            let (data, cff2) = match table(b"CFF2") {
                Some(data) => (data, true),
                None => (required(b"CFF ", "no CFF table")?, false),
            };
            let cff = Cff::parse(data, cff2)?;
            let store = cff.variation_store(data).filter(|_| axes > 0);
            let store = store.and_then(|store| Store::new(store).ok());
            let hvar = varied(b"HVAR").and_then(|hvar| var::Metrics::new(hvar).ok());
            let origins = vvar.and_then(var::Metrics::origins);
            Source::Cff {
                data,
                cff,
                store: numbered(store, |store| store, axes, &mut regions, work)?,
                vorg: table(b"VORG").and_then(|vorg| Vorg::new(vorg).ok()),
                hvar: numbered(hvar, |hvar| &hvar.store, axes, &mut regions, work)?,
                origins: numbered(origins, |origins| &origins.store, axes, &mut regions, work)?,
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
        let vvar = vvar.and_then(|vvar| var::Metrics::new(vvar).ok());
        Ok(Glyphs {
            count,
            units_per_em: head.units_per_em,
            axes,
            vvar: numbered(vvar, |vvar| &vvar.store, axes, &mut regions, work)?,
            regions,
            hmtx,
            vmtx,
            hinted: false,
            still: 0,
            bounds: head.bounds,
            shape: None,
            source,
            matrices: &[],
            work,
            layers: Layers::default(),
            orders: Default::default(),
            polygons: Polygons::default(),
            union: Union::default(),
        })
    }

    /// [Takes](charge) the `spent` work, and one unit for the step that took
    /// it, from what may still be spent. O(1).
    pub fn charge(&mut self, spent: u64) -> Result<()> {
        charge(self.work, spent + 1)
    }

    /// Reads `glyph` into [`Glyphs::shape`], and returns where it is placed. An
    /// outline whose variations [`Layers::still`] leaves out comes at the default
    /// location alone, and [`Glyphs::still`] counts it. O(w + p × l + r × (r × a +
    /// log r)) for w units of the decoder's work, p points in l layers, and r
    /// regions of a axes.
    pub fn read(&mut self, glyph: u16) -> Result<Placement> {
        self.shape = None;
        let mut placement = Placement {
            advance: self.hmtx.advance(glyph),
            ..Placement::default()
        };
        let mut work = Work::new(*self.work);
        let layers = &mut self.layers;
        // The regions that have a part in the metrics, by each table that has it.
        let mut moved = 0;
        let drawn = match &mut self.source {
            Source::Glyf { source, scratch } => {
                let mut reader = layers::Glyf {
                    source,
                    scratch,
                    regions: &mut self.regions,
                    layers,
                    budget: glyf::Budget::new(work),
                };
                let read = reader.read(glyph);
                work = reader.budget.work;
                let (contours, phantoms) = match read {
                    Ok((contours, phantoms)) => (Some(contours), phantoms),
                    Err(_) => {
                        let still = glyf::Source {
                            gvar: None,
                            ..*source
                        };
                        let own = glyf::phantoms(&still, glyph, &[], scratch, &mut work);
                        (None, vec![own.unwrap_or_default()])
                    }
                };
                placement.origin = self.vmtx.map(|_| phantoms[0][2][1]);
                for (&region, own) in layers.regions.iter().zip(&phantoms[1..]) {
                    let [left, right, top, bottom] = own;
                    // The vertical advances of a VVAR are the ones that count.
                    let height = match self.vvar {
                        Some(_) => 0.0,
                        None => top[1] - bottom[1],
                    };
                    (placement.moves).insert(region, [right[0] - left[0], top[1], height]);
                }
                moved += placement.moves.len();
                contours
            }
            Source::Cff {
                data,
                cff,
                store,
                vorg,
                hvar,
                origins,
                scratch,
            } => {
                let vorg = vorg.filter(|_| self.vmtx.is_some());
                placement.origin = vorg.map(|vorg| vorg.origin(glyph).into());
                if let Some((hvar, regions)) = hvar {
                    moved += placement.vary(0, hvar.deltas(glyph), regions);
                }
                if let Some((origins, regions)) = origins {
                    moved += placement.vary(1, origins.deltas(glyph), regions);
                }
                let (store, regions) = match store {
                    Some((store, regions)) => (Some(*store), &regions[..]),
                    None => (None, &[][..]),
                };
                let source = cff::Source {
                    data,
                    cff,
                    store,
                    scalars: &[],
                };
                let read = layers::Cff::read(&source, glyph, regions, layers, scratch, &mut work);
                if let Some(matrix) = self.matrices.get(cff.font(data, glyph).unwrap_or(0)) {
                    // `CFF ` has no variations.
                    for point in &mut layers.points[0] {
                        *point = apply(matrix, point.map(f64::from)).map(|value| value as f32);
                    }
                }
                read.ok().map(|(verbs, hinted)| {
                    self.hinted |= hinted;
                    Contours {
                        verbs,
                        points: Vec::new(),
                    }
                })
            }
        };
        if let Some((vvar, regions)) = &self.vvar {
            moved += placement.vary(2, vvar.deltas(glyph), regions);
        }
        placement.moves.retain(|_, by| *by != [0.0; 3]);
        self.charge(GLYPH + work.spent + MOVED * moved as u64)?;
        let Some(contours) = drawn else {
            return Ok(placement);
        };
        let mut shape = Shape {
            verbs: contours.verbs,
            halves: contours.points,
            layers: vec![std::mem::take(&mut self.layers.points[0])],
            ..Shape::default()
        };
        let others = self.layers.points.drain(1..).zip(&self.layers.regions);
        for (points, &region) in others {
            if points.iter().any(|by| *by != [0.0; 2]) {
                shape.layers.push(points);
                shape.regions.push(region);
            }
        }
        self.still += usize::from(self.layers.still);
        self.order(&mut shape)?;
        self.shape = Some(shape);
        Ok(placement)
    }

    /// Whether the outline read last has variations. O(1).
    pub fn varies(&self) -> bool {
        (self.shape.as_ref()).is_some_and(|shape| !shape.regions.is_empty())
    }

    /// Leaves out of the outline read last the regions that restrict the axis which
    /// most of them restrict, the last of several such axes, or all where none
    /// restricts any. So it is right wherever that axis is at its default, and
    /// elsewhere as it is there. O(r × a) for r regions of a axes, beside a new
    /// order.
    pub fn hold_an_axis(&mut self) -> Result<()> {
        let Some(mut shape) = self.shape.take() else {
            return Ok(());
        };
        let restricts = |region: u16, axis: usize| self.regions.get(region)[axis][1] != 0;
        let all = shape.regions.iter();
        let count = |axis: &usize| all.clone().filter(|at| restricts(**at, *axis)).count();
        let most = (0..self.axes)
            .max_by_key(count)
            .filter(|axis| count(axis) > 0);
        let stays = |region| most.is_some_and(|axis| !restricts(region, axis));
        let spent = shape.regions.len() * self.axes;
        let layers = shape.regions.drain(..).zip(shape.layers.drain(1..));
        let (regions, layers): (_, Vec<_>) = layers.filter(|(region, _)| stays(*region)).unzip();
        shape.regions = regions;
        shape.layers.extend(layers);
        self.charge(spent as u64 / POINTS)?;
        self.order(&mut shape)?;
        self.shape = Some(shape);
        Ok(())
    }

    /// Puts the regions of `shape` in their [`Order`], one of the last two where it
    /// has the same, as most of a font's outlines do, whole or with an axis held.
    /// O(r + s) for r regions with s shares, beside a new order.
    fn order(&mut self, shape: &mut Shape) -> Result<()> {
        if self.orders[0].regions != shape.regions {
            self.orders.swap(0, 1);
        }
        if self.orders[0].regions != shape.regions {
            self.orders[0] = Order::new(&self.regions, &shape.regions);
            let count = shape.regions.len();
            // Measured, as `POINTS` is.
            self.charge((count * count * (self.axes + 2)) as u64 / 2)?;
        }
        let Order { places, shares, .. } = &self.orders[0];
        let take = |&at: &usize| std::mem::take(&mut shape.layers[at + 1]);
        let layers: Vec<Vec<Point>> = places.iter().map(take).collect();
        shape.layers.truncate(1);
        shape.layers.extend(layers);
        shape.regions = places.iter().map(|&at| shape.regions[at]).collect();
        shape.shares.clone_from(shares);
        Ok(())
    }

    /// Whether contours of the glyph read last overlap, at the default location
    /// or where any one region applies whole, as FæType unites it at a font
    /// unit a pixel, for which one of more than [`MAX_FLAT`] points does. Those
    /// that share an edge may count as overlapping. O(as for [`Union::lines`])
    /// for each layer.
    pub fn overlaps(&mut self) -> Result<bool> {
        let Some(shape) = self.shape.take() else {
            return Ok(false);
        };
        let mut overlap = false;
        for layer in 0..shape.layers.len() {
            self.polygons.clear();
            let flat = flatten_within(&shape.commands(layer), &mut self.polygons, MAX_FLAT);
            self.charge(flat.unwrap_or(MAX_FLAT) as u64)?;
            let whole = raster::Shape::new(&self.polygons, FillRule::NonZero, usize::MAX);
            let (answer, work) = match flat {
                Some(_) => {
                    let polygons = whole.polylines();
                    let points = polygons.points.len() as u64;
                    let limit = points + *self.work / UNITED;
                    let (answer, work) = self.union.lines(polygons, FillRule::NonZero, limit);
                    (answer, work.saturating_sub(points))
                }
                None => (Answer::TooDear, 0),
            };
            self.charge(UNITED * work)?;
            if answer != Answer::Clean {
                overlap = true;
                break;
            }
        }
        self.shape = Some(shape);
        Ok(overlap)
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::truetype::{Contours, Variations};
    use super::super::variations;
    use super::*;
    use crate::tables::glyf::Packed;

    #[test]
    fn each_peak_makes_good_what_the_others_left() {
        // Each part is 0,4 units, which alone rounds to nothing; at the peak
        // of the last but one, all three before it apply.
        let layers = [[10.4, -10.4], [0.4, 0.4], [0.4, -0.4], [0.4; 2], [0.0; 2]];
        let shape = Shape {
            verbs: vec![Verb::Move],
            layers: layers.map(|by| vec![by]).to_vec(),
            regions: vec![7, 8, 9, 10],
            shares: vec![vec![], vec![], vec![(0, 1.0), (1, 0.5)], vec![]],
            ..Shape::default()
        };
        let mut peaks = Vec::new();
        shape.read(0..1, &mut peaks, &mut 0).unwrap();
        shape.rise(&mut peaks, &mut 0);
        let expected = [
            [10.4, -10.4],
            [10.8, -10.0],
            [10.8, -10.8],
            [11.4, -9.8],
            [10.4, -10.4],
        ];
        for (peak, [a, b]) in peaks.iter().zip(expected) {
            let [x, y] = peak[0];
            assert!((x - a).abs() < 1e-5 && (y - b).abs() < 1e-5, "{peaks:?}");
        }
        let wholes = shape.wholes(&peaks, 1.0);
        assert_eq!(
            wholes,
            [[[10, -10]], [[1, 0]], [[1, -1]], [[0, 1]], [[0, 0]]]
        );
    }

    #[test]
    fn shares_take_work_and_what_varies_has_a_limit() {
        let mut shape = Shape {
            layers: vec![vec![[1.0; 2]; 9]; 3],
            regions: vec![7, 8],
            shares: vec![vec![], vec![(0, 1.0); 800]],
            ..Shape::default()
        };
        let (mut peaks, mut work) = (Vec::new(), 0);
        assert!(shape.read(0..1, &mut peaks, &mut work).is_some());
        assert!(work < 10, "{work}");
        shape.rise(&mut peaks, &mut work);
        assert!((500..600).contains(&work), "{work}");
        shape.layers = vec![vec![[1.0; 2]; VARIED / 2]; 3];
        assert_eq!(shape.read(0..VARIED / 2, &mut peaks, &mut 0), None);
        shape.layers.truncate(1);
        shape.shares.clear();
        assert!(shape.read(0..VARIED / 2, &mut peaks, &mut 0).is_some());
    }

    #[test]
    fn a_grid_makes_good_what_the_others_left() {
        // Each part is 0,4 units, which alone rounds to nothing; at the peak
        // of the last, all three before it apply.
        let shape = Shape {
            regions: vec![7, 8, 9],
            shares: vec![vec![], vec![], vec![(0, 1.0), (1, 0.5)], vec![]],
            ..Shape::default()
        };
        let layers = vec![
            vec![[10.4, -10.4]],
            vec![[0.4, 0.4]],
            vec![[0.4, -0.4]],
            vec![[0.4; 2]],
        ];
        let mut grid = Grid::new(&shape);
        let wholes = layers.into_iter().map(|layer| grid.next(layer, &mut 0));
        let wholes: Vec<_> = wholes.map(Option::unwrap).collect();
        // At the peaks the point is at (10,8; −10), (10,8; −10,8), and
        // (11,4; −9,8).
        assert_eq!(wholes, [[[10, -10]], [[1, 0]], [[1, -1]], [[0, 1]]]);
        assert_eq!(
            grid.next(vec![[0.0, 0.0]], &mut 0),
            None,
            "it moves nothing"
        );
    }

    #[test]
    fn a_share_takes_work_where_nothing_is_left() {
        let shape = Shape {
            regions: vec![7, 8],
            shares: vec![vec![], vec![(0, 1.0); 800]],
            ..Shape::default()
        };
        let mut grid = Grid::new(&shape);
        let mut work = 0;
        for _ in 0..3 {
            grid.next(vec![[1.0; 2]], &mut work);
        }
        assert!((200..300).contains(&work), "{work}");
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

    /// A font of one glyph, a triangle that each of `parts` moves in a region of
    /// its own, on one axis, and of the glyph `other`.
    pub fn moved(parts: &[[Point; 3]], other: &[u8]) -> Sfnt<'static> {
        let data = include_bytes!("../../tests/fonts/ComicMono.ttf");
        let mut face = Sfnt::read(data, 0).unwrap();
        let mut list = Regions::default();
        let ids = (1..=parts.len() as i16).map(|peak| list.id([[0, peak, 0x4000]].into()).unwrap());
        let ids: Vec<u16> = ids.collect();
        let points = [[0.0, 0.0], [0.0, 50.0], [100.0, 50.0]];
        let shape = Shape {
            verbs: vec![Verb::Move, Verb::Line, Verb::Line],
            layers: ([&points].into_iter().chain(parts))
                .map(|layer| layer.to_vec())
                .collect(),
            shares: vec![vec![]; ids.len()],
            regions: ids,
            ..Shape::default()
        };
        let (contours, _) = Contours::new(&shape, 0.5, &mut 0).unwrap();
        let (mut glyf, mut variations) = (Vec::new(), Variations::default());
        contours
            .write(&mut glyf, false, &mut Packed::default())
            .unwrap();
        for own in [&contours, &Contours::none()] {
            variations.push(own.counts()[0], own.varied(), &[], &mut 0);
        }
        let axis = [
            &b"\0\x01\0\0\0\x10\0\x02\0\x01\0\x14\0\0\0\x08"[..],
            b"wght\0\0\0\0\0\0\0\0\0\x01\0\0\0\0\x01\0",
        ];
        let mut offsets = vec![0, glyf.len() as u32];
        glyf.extend(other);
        offsets.push(glyf.len() as u32);
        let mut maxp = face.tables[&Tag::new(b"maxp")].to_vec();
        maxp[4..6].copy_from_slice(&[0, 2]);
        for (tag, table) in [
            (b"hmtx", vec![0; face.tables[&Tag::new(b"hmtx")].len()]),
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

    /// A part that moves the whole glyph by one unit.
    const BY_ONE: [Point; 3] = [[1.0, 0.0]; 3];

    #[test]
    fn a_composites_parts_vary_with_the_glyph_they_repeat() {
        // Bounds of 0, then glyph 0 at (10, 20), and again at half its size:
        // flags 2 for an offset, 0x20 for another part, and 8 for a scale.
        let header = [&[0xff; 2][..], &[0; 8]].concat();
        let whole = [0, 0x22, 0, 0, 10, 20];
        let half = [0, 0x0a, 0, 0, 0, 0, 0x20, 0];
        let face = moved(&[BY_ONE; 2], &[&header[..], &whole, &half].concat());
        let mut work = u64::MAX;
        let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
        let [one, two] = [0, 1].map(|glyph| {
            glyphs.read(glyph).unwrap();
            glyphs.shape.take().unwrap()
        });
        let count = one.count();
        assert_eq!((two.count(), two.regions.len()), (2 * count, 2));
        for layer in 0..3 {
            let points: Vec<Point> = one.points(layer, 0..count).collect();
            let [x, y] = if layer == 0 { [10.0, 20.0] } else { [0.0; 2] };
            let mut parts: Vec<Point> = points.iter().map(|at| [at[0] + x, at[1] + y]).collect();
            parts.extend(points.iter().map(|at| at.map(|value| value / 2.0)));
            assert!(two.points(layer, 0..2 * count).eq(parts));
        }
    }

    #[test]
    fn an_axis_held_takes_its_regions_with_it() {
        let (face, mut work) = (moved(&[BY_ONE], &[]), u64::MAX);
        let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
        glyphs.axes = 2;
        let (rest, up) = ([0; 3], [0, 1, 1]);
        let regions = [[up, rest], [rest, up], [up, up], [rest, rest]];
        let regions = regions.map(|region| glyphs.regions.id(region.into()).unwrap());
        glyphs.shape = Some(Shape {
            layers: (0..5).map(|at| vec![[at as f32; 2]]).collect(),
            regions: regions.to_vec(),
            ..Shape::default()
        });
        // Two regions restrict each axis, so the second goes, then the first,
        // and then the one that applies everywhere.
        for stay in [&[3, 0][..], &[3], &[]] {
            glyphs.hold_an_axis().unwrap();
            let shape = glyphs.shape.as_ref().unwrap();
            let own: Vec<u16> = stay.iter().map(|&at: &usize| regions[at]).collect();
            assert_eq!(shape.regions, own);
            let layers = shape.layers.iter().map(|points| points[0][0] as usize);
            assert!(layers.eq([0].into_iter().chain(stay.iter().map(|at| at + 1))));
            assert_eq!(shape.shares.len(), stay.len());
        }
    }

    #[test]
    fn a_glyph_of_more_regions_than_a_blend_takes_stays_still() {
        for (regions, layers, still) in [(464, 465, 0), (465, 1, 1)] {
            let (face, mut work) = (moved(&vec![BY_ONE; regions], &[]), u64::MAX);
            let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
            let shape = glyphs
                .read(0)
                .map(|_| glyphs.shape.take())
                .unwrap()
                .unwrap();
            assert_eq!((shape.layers.len(), glyphs.still), (layers, still));
        }
    }

    #[test]
    fn a_part_takes_work_in_every_layer() {
        // The work of a composite that has glyph 0 so many times.
        let spent = |count| {
            let header = [&[0xff; 2][..], &[0; 8]].concat();
            let part = [0, 0x22, 0, 0, 0, 0];
            let mut other = [header, part.repeat(count)].concat();
            let last = other.len() - part.len();
            other[last + 1] = 2;
            let face = moved(&[BY_ONE; 400], &other);
            let mut work = u64::MAX;
            let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
            glyphs.read(1).unwrap();
            u64::MAX - work
        };
        let each = (spent(101) - spent(1)) / 100;
        assert!((400..1000).contains(&each), "{each}");
    }

    #[test]
    fn an_outline_too_long_to_unite_counts_as_overlapping() {
        let (face, mut work) = (moved(&[], &[]), u64::MAX);
        let mut glyphs = Glyphs::new(&face, false, &mut work).unwrap();
        // Of the same arch so many times, of about 360 points once flattened, and
        // the work.
        let mut overlaps = |arches: usize| {
            let arch = [[-16_000.0, 0.0], [0.0, 32_000.0], [16_000.0, 0.0]];
            glyphs.shape = Some(Shape {
                verbs: [Verb::Move, Verb::Quad].repeat(arches),
                layers: vec![arch.repeat(arches)],
                ..Shape::default()
            });
            let before = *glyphs.work;
            (glyphs.overlaps().unwrap(), before - *glyphs.work)
        };
        let [one, two, many] = [1, 2, 4000].map(&mut overlaps);
        assert_eq!([one.0, two.0, many.0], [false, true, true]);
        assert!(one.1 < 600, "a clean one takes its points: {}", one.1);
        assert!(many.1 > MAX_FLAT as u64, "4.000 pass the limit");
    }

    #[test]
    fn vertical_advances_vary_as_vvar_has_them() {
        let mut face = moved(&[BY_ONE], &[]);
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
        let moves = glyphs.read(0).unwrap().moves;
        assert_eq!(moves, [(0, [0.0, 0.0, 30.0])].into());
    }
}

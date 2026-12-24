//! Random outlines about each limit that `docs/design.md` states for an
//! outline, in fonts made in code: trees of composite glyphs, with and without
//! variations, and charstrings of nested subroutines. A model counts what each
//! takes as the design does, which tells whether an outline loads, and what
//! stops one that doesn't.

use faetype::face::{self, FaceInstance, MAX_FLATTENED, Scratch};
use faetype::fit::Mode;
use faetype::flatten::{Polygons, flatten_within};
use faetype::outline::cff::{CFF_STACK, CFF2_STACK, MAX_OPS, MAX_SUBR_DEPTH};
use faetype::outline::glyf::{MAX_DEPTH, MAX_POINTS, MAX_VISITS};
use faetype::outline::{Command, IDENTITY, MAX_WORK};
use faetype::raster::{self, Raster};
use faetype::tables::Error;

use crate::built::{self, Table};
use crate::fonts::Fonts;
use crate::random::Random;
use crate::text::one;

/// A font's tables, the glyph of it to load, the limits that a model finds it
/// to pass, any of which can stop it, and its decoder work if it passes none.
struct Case {
    tables: Vec<(&'static [u8; 4], Table)>,
    glyph: u16,
    over: Vec<&'static str>,
    work: u64,
}

/// Loads two outlines with one scratch and draws them, then loads them with
/// some of their font's fields overwritten. O(limits).
pub fn check(_: &Fonts, random: &mut Random) {
    let mut scratch = Scratch::default();
    for _ in 0..2 {
        let case = match random.below(2) {
            0 => tree(random),
            _ => charstring(random),
        };
        let what = || format!("glyph {} past {:?}", case.glyph, case.over);
        let instance = built::font(&case.tables);
        loads(&instance, &case, &mut scratch).unwrap_or_else(|why| panic!("{why}: {}", what()));
        if case.over.is_empty() {
            draws(random, &instance, case.glyph, &mut scratch)
                .unwrap_or_else(|why| panic!("{why}: {}", what()));
        }
        let mut tables = case.tables.clone();
        for _ in 0..1 + random.below(8) {
            let index = random.below(tables.len());
            let table = &mut tables[index].1;
            let at = random.below(table.len());
            let any = random.next() as u16;
            table[at] = one(random, &[0, 1, 0x7fff, 0xffff, any, any % 64]);
        }
        let Some(damaged) = built::open(&tables) else {
            continue;
        };
        for glyph in [case.glyph, 1, 2, 3, random.next() as u16] {
            let mut out = Vec::new();
            let loaded = damaged.outline(glyph, IDENTITY, &mut scratch, &mut out);
            assert!(loaded.is_err() || scratch.work() <= MAX_WORK, "{}", what());
        }
    }
}

/// Whether the case's glyph loads as its model says: with exactly its work, or
/// not for one of the limits it passes, and with `scratch`, of another load, as
/// with a new one. O(limits).
fn loads(instance: &FaceInstance, case: &Case, scratch: &mut Scratch) -> Result<(), String> {
    let load = |scratch: &mut Scratch, limit| {
        let mut out = Vec::new();
        let info = instance.outline_within(case.glyph, IDENTITY, scratch, &mut out, limit);
        (info, scratch.work(), out)
    };
    let fresh = load(&mut Scratch::default(), MAX_WORK);
    if load(scratch, MAX_WORK) != fresh {
        return Err("another outline with a scratch used before".into());
    }
    let (info, work, out) = fresh;
    match info {
        Err(Error::Limit(limit)) if case.over.contains(&limit) => return Ok(()),
        Ok(_) if case.over.is_empty() && work == case.work => {}
        _ => return Err(format!("{info:?} in {work} units, not {}", case.work)),
    }
    let far = |x: &f32| x.abs() > 65_535.0;
    if out
        .iter()
        .any(|command| points(command).iter().flatten().any(far))
    {
        return Err("a point past the limit".into());
    }
    if load(scratch, work).0 != info {
        return Err("no outline within its own work".into());
    }
    let short = load(scratch, work - 1).0;
    if short != Err(Error::Limit("outline work")) {
        return Err(format!("{short:?} within less than its work"));
    }
    Ok(())
}

/// The points of `command`.
fn points(command: &Command) -> Vec<[f32; 2]> {
    match *command {
        Command::Close => vec![],
        Command::Move(a) | Command::Line(a) => vec![a],
        Command::Quad(a, b) => vec![a, b],
        Command::Cubic(a, b, c) => vec![a, b, c],
    }
}

/// Whether `glyph`, which loads, flattens and rasterises at a random size where
/// it keeps to the limits of both, and only there: its outline's commands,
/// flattened and their fill counted apart, tell. O(limits).
fn draws(
    random: &mut Random,
    instance: &FaceInstance,
    glyph: u16,
    scratch: &mut Scratch,
) -> Result<(), String> {
    let size = one(random, &[8.0, 16.0, 16.0, 50.0, 300.0, 5_000.0]);
    let scale = size / 1000.0;
    let transform = [scale, 0.0, 0.0, -scale, 0.0, 0.0];
    let mut commands = Vec::new();
    instance
        .outline(glyph, transform, scratch, &mut commands)
        .expect("it loads");
    let mut polygons = Polygons::default();
    let sampled = flatten_within(&commands, &mut polygons, MAX_FLATTENED);
    let mut streamed = Polygons::default();
    let flattened = instance.polygons(glyph, transform, scratch, &mut streamed);
    if sampled.is_none() {
        polygons.clear();
    }
    let fits = sampled.map(|_| ()).ok_or(Error::Limit("flattened points"));
    if flattened != fits || (&streamed.points, &streamed.ends) != (&polygons.points, &polygons.ends)
    {
        return Err(format!(
            "{flattened:?}, not {fits:?}, or other points at {size} px"
        ));
    }

    let unit = raster::UNIT;
    let mut fits = Some(false);
    if let (Some(sampled), Some([x0, y0, x1, y1])) = (sampled, polygons.bounds()) {
        let [left, top] = [x0, y0].map(|least| least.div_euclid(unit));
        let [right, bottom] = [x1, y1].map(|most| -(-most).div_euclid(unit));
        let raster = Raster {
            x: left,
            y: top,
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        };
        if sampled <= face::max_flattened(size) && raster.width.min(raster.height) > 0 {
            fits = fills(&polygons, raster, size);
        }
    }
    // `.notdef`, which is empty, stands for a glyph past a limit.
    let drawn = instance.raster(glyph, size, [0.0; 2], Mode::None, scratch);
    if fits.is_some_and(|fits| fits != drawn.is_some()) {
        return Err(format!(
            "{drawn:?} at {size} px, where its fill keeps its limits: {fits:?}"
        ));
    }
    Ok(())
}

/// Whether filling `polygons` in `raster` keeps to the limits at `size` px,
/// counted a line at a time as `docs/design.md` has it (Fill work). `None`
/// where their union tells: when that is too dear they draw four times as
/// large, for up to four times as much. O(p) for p points.
fn fills(polygons: &Polygons, raster: Raster, size: f32) -> Option<bool> {
    let (unit, corner) = (raster::UNIT, [raster.x, raster.y]);
    let [x0, y0, x1, y1] = polygons.bounds()?;
    // The longest a line stays whole.
    let whole = 1024 * unit as u32;
    let cut = x0.abs_diff(x1).max(y0.abs_diff(y1)) > whole;
    let (mut walked, mut tiles) = (0, 0);
    for contour in polygons.contours() {
        // Its first point, and then the end of each line.
        walked += 8;
        tiles += 1;
        let from = contour.iter().cycle().skip(contour.len() - 1);
        for (from, to) in from.zip(contour) {
            let mut long = 0;
            for axis in 0..2 {
                let ends = [from, to].map(|point| point[axis] - corner[axis] * unit);
                let edges = |side| {
                    let [a, b] = ends.map(|at| at.div_euclid(side));
                    u64::from(a.abs_diff(b))
                };
                walked += 8 * edges(unit);
                tiles += edges(16 * unit);
                long = long.max(ends[0].abs_diff(ends[1]));
            }
            walked += 8 * if cut {
                u64::from(long.div_ceil(whole))
            } else {
                1
            };
        }
    }
    let pixels = u64::from(raster.width) * u64::from(raster.height);
    let keeps = |walks, fill| walks <= raster::max_work(size) && fill <= face::max_fill(size);
    match keeps(walked, walked + pixels.min(264 * tiles)) {
        true if !keeps(4 * walked, 4 * (walked + pixels)) => None,
        keeps => Some(keeps),
    }
}

/// The big-endian values of `bytes`, with a 0 behind them if they are odd.
fn table(bytes: &[u8]) -> Table {
    let pairs = bytes.chunks(2);
    pairs
        .map(|pair| u16::from_be_bytes([pair[0], *pair.get(1).unwrap_or(&0)]))
        .collect()
}

/// What loading a glyph of `glyf` takes.
#[derive(Clone, Copy, Default)]
struct Cost {
    visits: u64,
    points: u64,
    depth: u64,
    work: u64,
}

/// The units of a component record.
const RECORD: u64 = 6;

impl Cost {
    /// Adds what a component costs whose glyph costs `glyph`, once more for each
    /// of its points if it is `matched` to a point. O(1).
    fn place(&mut self, glyph: &Cost, matched: bool) {
        self.visits += glyph.visits;
        self.points += glyph.points;
        self.depth = self.depth.max(glyph.depth + 1);
        self.work += RECORD + glyph.work + glyph.points * (1 + u64::from(matched));
    }
}

/// Glyphs of `glyf`, each with its variations and its cost. The first is empty.
struct Glyphs {
    glyphs: Vec<Vec<u8>>,
    variations: Vec<Vec<u8>>,
    costs: Vec<Cost>,
}

impl Glyphs {
    fn push(&mut self, header: i16, body: Vec<u8>, variations: Vec<u8>, cost: Cost) {
        let mut glyph = header.to_be_bytes().to_vec();
        glyph.extend([0; 8]);
        glyph.extend(body);
        self.glyphs.push(glyph);
        self.variations.push(variations);
        self.costs.push(cost);
    }

    /// A simple glyph of up to `most` points, with `tuples` tuples. O(points +
    /// bytes of its variations).
    fn simple(&mut self, random: &mut Random, most: usize, tuples: usize) {
        let points = 1 + random.below(most);
        let contours = match random.below(8) {
            0 => points,
            _ => 1 + random.below(points.min(4)),
        };
        // Every contour but the last has one point.
        let ends = (0..contours - 1).chain([points - 1]);
        let mut body: Vec<u8> = ends.flat_map(|end| (end as u16).to_be_bytes()).collect();
        body.extend([0, 0]);
        // Points on the curve, on and off it in turn, or all off it, which go
        // right by up to 3 units, and up and down by 1.000 or not at all.
        let on = one(random, &[[1, 1], [1, 0], [0, 0]]);
        let steep = random.below(2) == 0;
        let flag = 0x12 | if steep { 0 } else { 0x20 };
        body.extend((0..points).map(|point| flag | on[point % 2]));
        body.extend((0..points).map(|_| random.below(4) as u8));
        if steep {
            let up = |point: usize| [1000i16, -1000][point % 2];
            body.extend((0..points).flat_map(|point| up(point).to_be_bytes()));
        }
        let (variations, varied) = variations(random, tuples, points);
        let cost = Cost {
            visits: 1,
            points: points as u64,
            depth: 0,
            work: 1 + (contours + points) as u64 + varied,
        };
        self.push(contours as i16, body, variations, cost);
    }

    /// A composite of `parts`, each a glyph before it and how often it comes,
    /// and now and then of itself, which counts for nothing but its record.
    /// O(components).
    fn composite(&mut self, random: &mut Random, parts: &[(usize, usize)], tuples: usize) {
        let own = self.glyphs.len();
        let parts = parts
            .iter()
            .flat_map(|&(glyph, times)| (0..times).map(move |_| glyph));
        let mut parts: Vec<usize> = parts.collect();
        if random.below(8) == 0 {
            parts.push(own);
        }
        let (variations, varied) = variations(random, tuples, parts.len());
        let mut cost = Cost {
            visits: 1,
            points: 0,
            depth: 1,
            work: 1 + varied,
        };
        let matches = random.below(4) == 0;
        let mut body = Vec::new();
        for (index, &glyph) in parts.iter().enumerate() {
            let part = self.costs.get(glyph);
            let to = (random.below(200), random.below(200));
            let matched = matches && random.below(4) == 0;
            // Words; an offset; more components; now and then the metrics of
            // this one, and a scale.
            let mut flags = 0x1 | if matched { 0 } else { 0x2 };
            flags |= if index + 1 < parts.len() { 0x20 } else { 0 };
            flags |= one(random, &[0, 0, 0, 0x200, 0x8]);
            for value in [flags, glyph as u16, to.0 as u16, to.1 as u16] {
                body.extend(value.to_be_bytes());
            }
            if flags & 0x8 != 0 {
                body.extend((random.next() as i16 / 2).to_be_bytes());
            }
            match part {
                None => cost.work += RECORD,
                Some(part) => {
                    // A number can be one of the four phantom points too.
                    let met = to.0 < cost.points as usize + 4 && to.1 < part.points as usize + 4;
                    cost.place(part, matched && met);
                }
            }
        }
        self.push(-1, body, variations, cost);
    }

    /// A composite of the glyphs so far whose `measure` is `target`, or as near
    /// below it as they allow. O(glyphs × log glyphs + components).
    fn filled(&mut self, random: &mut Random, measure: fn(&Cost) -> u64, target: u64) {
        let with = |glyph: &Cost| {
            let mut cost = Cost::default();
            cost.place(glyph, false);
            measure(&cost)
        };
        let mut sizes: Vec<(u64, usize)> = self.costs.iter().map(with).zip(0..).collect();
        sizes.retain(|&(size, _)| size > 0);
        sizes.sort();
        let mut left = target
            - measure(&Cost {
                visits: 1,
                work: 1,
                ..Cost::default()
            });
        let mut parts = Vec::new();
        for (size, glyph) in sizes.into_iter().rev() {
            let times = (left / size).min(2000);
            left -= times * size;
            parts.push((glyph, times as usize));
        }
        self.composite(random, &parts, 0);
    }
}

/// The variations of a glyph with `points` points or components: `tuples`
/// tuples, most of which apply, for all of its points; and their work. O(their
/// bytes).
fn variations(random: &mut Random, tuples: usize, points: usize) -> (Vec<u8>, u64) {
    if tuples == 0 {
        return (Vec::new(), 0);
    }
    let points = points + 4;
    let start = 4 + 6 * tuples;
    let mut head = [tuples as u16, start as u16].map(u16::to_be_bytes).concat();
    let (mut data, mut work) = (Vec::new(), 0);
    for _ in 0..tuples {
        let before = data.len();
        let mut runs = 0;
        for _ in 0..2 {
            for first in (0..points).step_by(64) {
                let more = (points - first).min(64) as u8 - 1;
                runs += 1;
                // A run of zeros, or of bytes.
                if random.below(16) > 0 {
                    data.push(0x80 | more);
                } else {
                    data.push(more);
                    data.extend((0..=more).map(|_| random.below(3) as u8));
                }
            }
        }
        // Its own peak, at the end of the axis where the font is or the other.
        let applies = random.below(4) > 0;
        let peak = if applies { 0x4000 } else { 0xC000 };
        let size = (data.len() - before) as u16;
        head.extend([size, 0x8000, peak].map(u16::to_be_bytes).concat());
        work += 1;
        if applies {
            // Each point, its delta, and the runs that hold the deltas.
            work += 2 * points as u64 + runs;
        }
    }
    head.extend(data);
    (head, work)
}

/// A tree of composites about one of the limits of `glyf`. O(limits).
fn tree(random: &mut Random) -> Case {
    let mut glyphs = Glyphs {
        glyphs: vec![Vec::new()],
        variations: vec![Vec::new()],
        costs: vec![Cost {
            visits: 1,
            work: 1,
            ..Cost::default()
        }],
    };
    glyphs.simple(random, 1, 0);
    glyphs.simple(random, 100, 0);
    glyphs.composite(random, &[(0, 50), (1, 1)], 0);
    let near = |random: &mut Random, limit: u64, off: usize| {
        limit - off as u64 / 2 + random.below(off) as u64
    };
    let aim = random.below(32);
    match aim {
        0..12 => {
            for _ in 0..near(random, MAX_DEPTH.into(), 5) {
                let last = glyphs.glyphs.len() - 1;
                let beside = random.below(last);
                let (times, tuples) = (random.below(2), random.below(3));
                glyphs.composite(random, &[(last, 1), (beside, times)], tuples);
            }
        }
        12..24 => {
            for _ in 0..random.below(3) {
                let part = (random.below(glyphs.glyphs.len()), 1 + random.below(9));
                glyphs.composite(random, &[part], 0);
            }
            let target = near(random, MAX_VISITS.into(), 5);
            glyphs.filled(random, |cost| cost.visits, target);
        }
        24..30 => {
            glyphs.simple(random, 8000, 0);
            let times = 1 + random.below(3);
            glyphs.composite(random, &[(4, times)], 0);
            let target = near(random, MAX_POINTS as u64, 5);
            glyphs.filled(random, |cost| cost.points, target);
        }
        _ => {
            for (points, tuples) in [(20, 100), (150, 3000)] {
                let tuples = 1 + random.below(tuples);
                glyphs.simple(random, points, tuples);
            }
            let target = near(random, MAX_WORK, 40);
            glyphs.filled(random, |cost| cost.work, target);
        }
    }

    let count = built::GLYPHS as usize;
    let places = |glyphs: &mut Vec<Vec<u8>>| {
        let mut places = vec![0];
        for glyph in glyphs.iter_mut() {
            glyph.resize(glyph.len().next_multiple_of(2), 0);
            places.push(places[places.len() - 1] + glyph.len() / 2);
        }
        places.resize(count + 1, places[places.len() - 1]);
        let places = places
            .into_iter()
            .map(|at| at.try_into().expect("a short offset"));
        places.collect::<Table>()
    };
    let loca = places(&mut glyphs.glyphs);
    let mut tables = vec![(b"loca", loca), (b"glyf", table(&glyphs.glyphs.concat()))];
    if glyphs
        .variations
        .iter()
        .any(|variations| !variations.is_empty())
    {
        // One axis, no shared tuples, and the data behind the offsets.
        let data = 20 + 2 * (count as u16 + 1);
        let mut gvar = vec![1, 0, 1, 0, 0, data, count as u16, 0, 0, data];
        gvar.extend(places(&mut glyphs.variations));
        gvar.extend(table(&glyphs.variations.concat()));
        tables.push((b"gvar", gvar));
    }
    let glyph = glyphs.glyphs.len() - 1;
    let cost = glyphs.costs[glyph];
    let limits = [
        ("composite depth", cost.depth > MAX_DEPTH.into()),
        ("glyphs visited", cost.visits > MAX_VISITS.into()),
        ("points of a glyph", cost.points > MAX_POINTS as u64),
        ("outline work", cost.work > MAX_WORK),
    ];
    let over = limits.into_iter().filter(|&(_, over)| over);
    Case {
        tables,
        glyph: glyph as u16,
        over: over.map(|(limit, _)| limit).collect(),
        work: cost.work,
    }
}

/// A part of a charstring.
#[derive(Clone, Copy)]
enum Token {
    /// So many numbers.
    Numbers(usize),
    /// An operator that takes all operands, as those that draw lines and curves
    /// do, whatever their number.
    Draw(u8),
    /// A call of the global subroutine of that number, up to 200.
    Call(usize),
    /// A `blend` of so many values, over no region.
    Blend(usize),
}

use Token::{Blend, Call, Draw, Numbers};

/// The charstring of `tokens`, with its end or return if there is one. O(its
/// bytes).
fn encoded(random: &mut Random, tokens: &[Token], end: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for token in tokens {
        match *token {
            Numbers(count) => out.extend((0..count).map(|_| 129 + random.below(21) as u8)),
            Draw(operator) => out.push(operator),
            // The numbers of up to 1.239 subroutines start at −107.
            Call(subroutine) => out.extend([32 + subroutine as u8, 29]),
            Blend(count) => {
                out.push(28);
                out.extend((count as u16).to_be_bytes());
                out.push(16);
            }
        }
    }
    out.extend(end);
    out
}

/// What running the charstring `main` with `subroutines` takes: the work, and
/// the limit that stops it. `cff2` has no operator to return with, or to end.
/// O(operators and operands run).
fn run(main: &[Token], subroutines: &[Vec<Token>], cff2: bool) -> (u64, Option<&'static str>) {
    let most = if cff2 { CFF2_STACK } else { CFF_STACK };
    let (mut count, mut blended, mut stack) = (0u64, 0u64, 0);
    let mut callers = Vec::new();
    let mut rest = main;
    loop {
        // How many more may be counted, and what stops the next.
        let (left, limit) = match MAX_WORK.saturating_sub(blended) {
            work if work < MAX_OPS.into() => (work.saturating_sub(count), "outline work"),
            _ => (u64::from(MAX_OPS) - count, "charstring operations"),
        };
        let Some((token, behind)) = rest.split_first() else {
            // The operator that ends it, or returns.
            if !cff2 {
                if left == 0 {
                    return (count + blended, Some(limit));
                }
                count += 1;
            }
            match callers.pop() {
                Some(caller) => rest = caller,
                None => return (count + blended, None),
            }
            continue;
        };
        rest = behind;
        let (pushed, operators) = match *token {
            Numbers(count) => (count, 0),
            Draw(_) => (0, 1),
            Call(_) | Blend(_) => (1, 1),
        };
        if pushed.min(most - stack + 1) as u64 > left {
            return (count + blended, Some(limit));
        }
        if stack + pushed > most {
            return (count + blended, Some("charstring operand stack"));
        }
        if (pushed + operators) as u64 > left {
            return (count + blended, Some(limit));
        }
        count += (pushed + operators) as u64;
        match *token {
            Numbers(count) => stack += count,
            Draw(_) => stack = 0,
            Call(subroutine) => {
                if callers.len() == MAX_SUBR_DEPTH as usize {
                    return (count + blended, Some("subroutine nesting"));
                }
                callers.push(rest);
                rest = &subroutines[subroutine];
            }
            Blend(values) => {
                blended += values as u64;
                if count + blended > MAX_WORK {
                    return (count + blended, Some("outline work"));
                }
            }
        }
    }
}

/// The operators that draw with any number of operands: `rlineto`, `hlineto`,
/// `vlineto`, and `rrcurveto`.
const DRAW: [u8; 4] = [5, 6, 7, 8];

/// A charstring of nested subroutines about one of the limits of CFF or CFF2.
/// O(limits).
fn charstring(random: &mut Random) -> Case {
    let aim = random.below(16);
    let cff2 = aim == 0 || random.below(2) == 0;
    let most = if cff2 { CFF2_STACK } else { CFF_STACK };
    let draw = |random: &mut Random| Draw(one(random, &DRAW));
    let mut subroutines: Vec<Vec<Token>> = Vec::new();
    let mut main = Vec::new();
    match aim {
        // Blends of as many values as the stack holds beside their number.
        0 => {
            let values = most - 1 - random.below(20);
            let times = 1 + random.below(150);
            subroutines.push(vec![Blend(values); times]);
            main.push(Numbers(values));
            let (one, _) = run(&[Numbers(values), Call(0)], &subroutines, true);
            let one = one - values as u64;
            let target = MAX_WORK - values as u64 - 3 + random.below(6) as u64;
            main.extend((0..target / one).map(|_| Call(0)));
            let left = (target % one) as usize;
            main.extend((0..left / (values + 2)).map(|_| Blend(values)));
            main.push(draw(random));
            main.push(Numbers((left % (values + 2)).saturating_sub(2)));
        }
        // Calls in calls.
        1..6 => {
            subroutines.push(vec![Numbers(random.below(4)), draw(random)]);
            for last in 0..MAX_SUBR_DEPTH as usize - 3 + random.below(5) {
                let mut tokens = vec![Numbers(random.below(4)), Call(last)];
                if random.below(4) == 0 {
                    tokens.extend([Call(random.below(last + 1)), draw(random)]);
                }
                subroutines.push(tokens);
            }
            main.push(Call(subroutines.len() - 1));
        }
        // Numbers, a few in each of some nested subroutines.
        6..11 => {
            let mut left = most - 3 + random.below(6);
            for level in 0..random.below(9) {
                let numbers = random.below(left + 1);
                left -= numbers;
                let call = level.checked_sub(1).map(Call);
                subroutines.push(call.into_iter().chain([Numbers(numbers)]).collect());
            }
            main.extend(subroutines.len().checked_sub(1).map(Call));
            main.extend([Numbers(left), draw(random)]);
        }
        // Operators and operands, most of them in calls of calls.
        _ => {
            let some = [Numbers(1 + random.below(40)), draw(random)];
            subroutines.push(some.repeat(1 + random.below(20)));
            subroutines.push(vec![Call(0); 1 + random.below(30)]);
            let (one, _) = run(&[Call(1)], &subroutines, cff2);
            let target = u64::from(MAX_OPS) - 3 + random.below(6) as u64;
            main.extend((0..target / one).map(|_| Call(1)));
            let left = (target % one) as usize;
            main.extend([Numbers(39), draw(random)].repeat(left / 40));
            main.push(Numbers(left % 40));
        }
    }
    // No operand is left, as four at the end would name an accented glyph.
    main.push(draw(random));
    let (work, over) = run(&main, &subroutines, cff2);

    let (end, back): (&[u8], &[u8]) = if cff2 { (&[], &[]) } else { (&[14], &[11]) };
    let subroutines: Vec<Vec<u8>> = subroutines
        .iter()
        .map(|tokens| encoded(random, tokens, back))
        .collect();
    let main = encoded(random, &main, end);
    let table = match cff2 {
        true => (b"CFF2", table(&cff2_table(&main, &subroutines))),
        false => (b"CFF ", table(&cff_table(&main, &subroutines))),
    };
    Case {
        tables: vec![table],
        glyph: 1,
        over: over.into_iter().collect(),
        work,
    }
}

/// An INDEX of `objects`, whose count takes four bytes in CFF2. O(bytes).
fn index(objects: &[Vec<u8>], cff2: bool) -> Vec<u8> {
    let count = (objects.len() as u32).to_be_bytes();
    let mut out = count[if cff2 { 0 } else { 2 }..].to_vec();
    if objects.is_empty() {
        return out;
    }
    out.push(4);
    let mut at = 1u32;
    out.extend(at.to_be_bytes());
    for object in objects {
        at += object.len() as u32;
        out.extend(at.to_be_bytes());
    }
    out.extend(objects.concat());
    out
}

/// A number of a DICT, in five bytes.
fn number(value: usize) -> [u8; 5] {
    let [a, b, c, d] = (value as u32).to_be_bytes();
    [29, a, b, c, d]
}

/// A `CFF ` table of an empty glyph and `glyph`. O(bytes).
fn cff_table(glyph: &[u8], subroutines: &[Vec<u8>]) -> Vec<u8> {
    let name = index(&[b"F".to_vec()], false);
    let subroutines = index(subroutines, false);
    let top = |at: usize| {
        // CharStrings, and a Private DICT of nothing.
        let private = [number(0), number(0)].concat();
        let top = [&number(at)[..], &[17], &private, &[18]].concat();
        [
            &[1, 0, 4, 1][..],
            &name,
            &index(&[top], false),
            &[0, 0],
            &subroutines,
        ]
        .concat()
    };
    let mut out = top(top(0).len());
    out.extend(index(&[vec![14], glyph.to_vec()], false));
    out
}

/// A `CFF2` table of an empty glyph and `glyph`, with item variation data of no
/// region. O(bytes).
fn cff2_table(glyph: &[u8], subroutines: &[Vec<u8>]) -> Vec<u8> {
    let store = built::store(0, &[0]);
    let store: Vec<u8> = store.iter().flat_map(|value| value.to_be_bytes()).collect();
    let store = [&(store.len() as u16).to_be_bytes()[..], &store].concat();
    // Its one font has a Private DICT of nothing.
    let private = [number(0), number(0)].concat();
    let fonts = index(&[[&private[..], &[18]].concat()], true);
    let subroutines = index(subroutines, true);
    let head = |at: usize| {
        let (at_fonts, at_glyphs) = (at + store.len(), at + store.len() + fonts.len());
        // The variation store, FDArray, and CharStrings.
        let mut top = [&number(at)[..], &[24]].concat();
        top.extend([&number(at_fonts)[..], &[12, 36]].concat());
        top.extend([&number(at_glyphs)[..], &[17]].concat());
        [&[2, 0, 5, 0, top.len() as u8][..], &top, &subroutines].concat()
    };
    let head = head(head(0).len());
    [head, store, fonts, index(&[vec![], glyph.to_vec()], true)].concat()
}

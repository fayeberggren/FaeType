//! Glyphs made of others: where the contours of one are those of whole other
//! glyphs, each at a place of its own, it is a composite of these, as an
//! accented letter is of the letter and its accent.

use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

use super::truetype::{Contours, Moves, Variations};
use crate::outline::glyf::{
    ARG_1_AND_2_ARE_WORDS, ARGS_ARE_XY_VALUES, MORE_COMPONENTS, OVERLAP_COMPOUND,
};

/// The most contours of a glyph that others are made of.
const MOST: usize = 16;

/// The work of a contour beside that on its points, measured.
const CONTOUR: u64 = 64;

/// The bytes that all may take of what tells their contours apart, several times
/// what the largest fonts need.
pub const ROOM: usize = 1 << 26;

/// What tells a glyph's contours from others'.
#[derive(Debug, Default)]
struct Glyph {
    /// What each contour is but for where it lies, and how it lies from the one
    /// before it.
    contours: Vec<[u64; 2]>,
    /// Where each starts, then for each of `regions` how far it moves that.
    starts: Vec<[i16; 2]>,
    regions: Vec<u16>,
    moves: Moves,
    overlap: bool,
}

fn minus<T: Into<i32>>([ax, ay]: [T; 2], [bx, by]: [T; 2]) -> [i32; 2] {
    [ax.into() - bx.into(), ay.into() - by.into()]
}

fn hashed(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

impl Glyph {
    /// The default layer and each region's.
    fn layers(&self) -> impl Iterator<Item = (Option<u16>, &[[i16; 2]])> {
        let regions = self.regions.iter().copied().map(Some);
        let layers = self.starts.chunks(self.contours.len().max(1));
        [None].into_iter().chain(regions).zip(layers)
    }

    /// What tells the contours from `from` on from others: the first alone, with
    /// the next, and so on. O(1) each.
    fn runs(&self, from: usize) -> impl Iterator<Item = u64> {
        let mut hasher = DefaultHasher::new();
        (from..self.contours.len()).map(move |at| {
            let [own, step] = self.contours[at];
            (own, if at > from { step } else { 0 }).hash(&mut hasher);
            hasher.finish()
        })
    }
}

/// The glyphs of a font so far.
#[derive(Debug)]
pub struct Composites {
    glyphs: Vec<Glyph>,
    /// The bytes that more may take, [`ROOM`] at first.
    room: usize,
}

impl Composites {
    pub fn new(room: usize) -> Composites {
        Composites {
            glyphs: Vec::new(),
            room,
        }
    }

    /// Adds the next glyph, as [`Contours::write`] and [`Variations::push`] have
    /// it. One that there is no room for stays as it is, and none is made of it. The
    /// work joins `work`. O(p × l) for p points in l layers.
    pub fn push(&mut self, glyph: &Contours, moves: Moves, overlap: bool, work: &mut u64) {
        let count = glyph.ends().len();
        *work += CONTOUR * count as u64;
        let own = size_of::<[u64; 2]>() + glyph.layers.len() * size_of::<[i16; 2]>();
        let Some(room) = (self.room).checked_sub(count * own + size_of_val(&moves[..])) else {
            return self.glyphs.push(Glyph::default());
        };
        self.room = room;
        let ends = glyph.ends().iter().copied();
        let from: Vec<usize> = [0].into_iter().chain(ends).collect();
        let mut steps: Vec<[i32; 2]> = Vec::new();
        let contour = |at: usize| {
            let own = from[at]..from[at + 1];
            let mut all = [hashed(&glyph.on()[own.clone()]), 0];
            let regions = glyph.regions.iter().copied().map(Some);
            for (region, points) in [None].into_iter().chain(regions).zip(&glyph.layers) {
                let start = points[own.start];
                steps.clear();
                steps.extend(points[own.clone()].iter().map(|point| minus(*point, start)));
                let step = [minus(start, points[from[at.saturating_sub(1)]])];
                for (all, steps) in all.iter_mut().zip([&steps[..], &step]) {
                    if steps.iter().any(|step| *step != [0; 2]) {
                        *all = all.wrapping_add(hashed((region, steps.as_flattened())));
                    }
                }
            }
            all
        };
        let contours = (0..count).map(contour).collect();
        let first = |points: &Vec<[i32; 2]>| -> Vec<[i16; 2]> {
            let starts = from[..count].iter().map(|&at| points[at]);
            starts
                .map(|start| start.map(|value| value as i16))
                .collect()
        };
        self.glyphs.push(Glyph {
            contours,
            starts: glyph.layers.iter().flat_map(first).collect(),
            regions: glyph.regions.clone(),
            moves,
            overlap,
        });
    }

    /// The glyphs that each is made of, with the first of its contours that is
    /// theirs, where that takes fewer bytes than its own from one of `offsets`
    /// to the next; none are made of composites. O(c + g log g) for c contours
    /// of g glyphs.
    fn parts(&self, offsets: &[u32]) -> Vec<Vec<(u16, usize)>> {
        let mut all = vec![Vec::new(); self.glyphs.len()];
        let mut order: Vec<usize> = (0..self.glyphs.len()).collect();
        order.sort_by_key(|&at| self.glyphs[at].contours.len());
        let mut known: HashMap<u64, u16> = HashMap::new();
        for at in order {
            let glyph = &self.glyphs[at];
            let count = glyph.contours.len();
            // With all so near, those of two lie within 16 bits of each other.
            let mut starts = glyph.starts.iter().flatten();
            if !starts.all(|value| value.unsigned_abs() < 1 << 14) {
                continue;
            }
            let mut from = 0;
            let mut parts = Vec::new();
            while from < count {
                let runs = glyph.runs(from).take(MOST).zip(from + 1..);
                let found = runs.filter_map(|(run, end)| Some((*known.get(&run)?, end)));
                let Some((part, end)) = found.last() else {
                    break;
                };
                parts.push((part, from));
                from = end;
            }
            let own = (offsets[at + 1] - offsets[at]) as usize;
            if from == count && 10 + 8 * parts.len() < own {
                all[at] = parts;
            } else if let (1..=MOST, Some(whole)) = (count, glyph.runs(0).last()) {
                known.entry(whole).or_insert(at as u16);
            }
        }
        all
    }

    /// Has the glyphs at `offsets` in `glyf`, with their `variations`, made of
    /// others where they can be, and returns the most that one is made of and
    /// the parts of each. The work joins `work`. O(b) for the b bytes of both,
    /// O(p × r log r) for p parts and the r regions that move them, and O(as
    /// for [`Composites::parts`]).
    pub fn write(
        self,
        glyf: &mut Vec<u8>,
        offsets: &mut [u32],
        variations: &mut Variations,
        work: &mut u64,
    ) -> (usize, Vec<Vec<(u16, usize)>>) {
        let parts = self.parts(offsets);
        let old = std::mem::take(variations);
        let mut old = old.glyphs();
        let (mut start, mut end) = (0, 0);
        for ((glyph, parts), offset) in self.glyphs.iter().zip(&parts).zip(&mut offsets[1..]) {
            let own = start..*offset as usize;
            start = own.end;
            let simple = old.next();
            if parts.is_empty() {
                glyf.copy_within(own.clone(), end);
                end += own.len();
                if let Some(simple) = simple {
                    variations.copy(simple);
                }
            } else {
                // Its bounds stay.
                let mut out = [&(-1i16).to_be_bytes(), &glyf[own.start + 2..][..8]].concat();
                // How far each part goes from where its contours lie, and how far
                // each region moves it.
                let mut places: BTreeMap<Option<u16>, Vec<[i32; 2]>> = BTreeMap::new();
                for (number, &(part, at)) in parts.iter().enumerate() {
                    for (own, at, sign) in
                        [(glyph, at, 1), (&self.glyphs[usize::from(part)], 0, -1)]
                    {
                        for (region, starts) in own.layers() {
                            let still = || vec![[0; 2]; parts.len()];
                            let by = &mut places.entry(region).or_insert_with(still)[number];
                            by[0] += sign * i32::from(starts[at][0]);
                            by[1] += sign * i32::from(starts[at][1]);
                        }
                    }
                }
                for (number, part) in parts.iter().enumerate() {
                    let more = if number + 1 < parts.len() {
                        MORE_COMPONENTS
                    } else {
                        0
                    };
                    let overlap = if number == 0 && glyph.overlap {
                        OVERLAP_COMPOUND
                    } else {
                        0
                    };
                    let flags = ARGS_ARE_XY_VALUES | more | overlap;
                    let mut words = |words: &[u16]| {
                        out.extend(words.iter().flat_map(|word| word.to_be_bytes()))
                    };
                    match places[&None][number].map(|by| (by as u16, i8::try_from(by))) {
                        [(_, Ok(x)), (_, Ok(y))] => {
                            words(&[flags, part.0, u16::from_be_bytes([x as u8, y as u8])]);
                        }
                        [(x, _), (y, _)] => words(&[flags | ARG_1_AND_2_ARE_WORDS, part.0, x, y]),
                    }
                }
                glyf[end..end + out.len()].copy_from_slice(&out);
                end += out.len();
                if simple.is_some() {
                    let layers = places
                        .iter()
                        .filter_map(|(region, places)| Some(((*region)?, &places[..])))
                        .filter(|(_, places)| places.iter().any(|by| *by != [0; 2]));
                    variations.push(parts.len(), layers, &glyph.moves, work);
                }
            }
            *offset = end as u32;
        }
        glyf.truncate(end);
        let most = parts.iter().map(Vec::len).max().unwrap_or(0);
        (most, parts)
    }
}

#[cfg(test)]
mod tests {
    use super::super::shape::{Shape, Verb};
    use super::super::truetype::Known;
    use super::*;
    use crate::outline::Point;
    use crate::tables::glyf::Packed;

    /// A contour: which it is, where it lies, and how far region 5 moves it, with
    /// a corner of its own if it varies.
    type Part = (u32, [i16; 2], Option<[i16; 2]>);

    /// The bytes of glyphs of these contours, made of others where they can be,
    /// their variations, and the most that one is made of.
    fn made(glyphs: &[(&[Part], bool)]) -> (Vec<Vec<u8>>, Variations, usize) {
        made_in(ROOM, glyphs)
    }

    /// The same with so much `room`.
    fn made_in(room: usize, glyphs: &[(&[Part], bool)]) -> (Vec<Vec<u8>>, Variations, usize) {
        let (mut glyf, mut offsets) = (Vec::new(), vec![0]);
        let (mut variations, mut composites) = (Variations::default(), Composites::new(room));
        for &(parts, overlap) in glyphs {
            let corners = |of: u32| (0..9).map(move |at| [at * of * 37 % 200, at * of * 71 % 300]);
            let at = |[x, y]: [i16; 2]| [x, y].map(f32::from);
            let points = parts.iter().flat_map(|&(of, by, _)| {
                corners(of).map(move |[x, y]| [x as f32 + at(by)[0], y as f32 + at(by)[1]])
            });
            let moves = parts.iter().flat_map(|&(_, _, moves)| {
                (0..9).map(move |corner| {
                    let [x, y] = moves.map_or([0.0; 2], at);
                    let own = if corner == 4 && moves.is_some() {
                        7.0
                    } else {
                        0.0
                    };
                    [x + own, y]
                })
            });
            let shape = Shape {
                verbs: parts
                    .iter()
                    .flat_map(|_| [&[Verb::Move][..], &[Verb::Line; 8]].concat())
                    .collect(),
                layers: vec![points.collect::<Vec<Point>>(), moves.collect()],
                regions: vec![5],
                shares: vec![Vec::new()],
                ..Shape::default()
            };
            let (contours, _) = Contours::new(&shape, 0.5, &mut Known::default(), &mut 0).unwrap();
            contours
                .write(&mut glyf, overlap, &mut Packed::default())
                .unwrap();
            offsets.push(glyf.len() as u32);
            let moves = vec![(5, [9, 0, 0])];
            variations.push(contours.counts()[0], contours.varied(), &moves, &mut 0);
            composites.push(&contours, moves, overlap, &mut 0);
        }
        let (most, _) = composites.write(&mut glyf, &mut offsets, &mut variations, &mut 0);
        assert_eq!(offsets[glyphs.len()] as usize, glyf.len());
        let own = offsets
            .windows(2)
            .map(|own| glyf[own[0] as usize..own[1] as usize].to_vec());
        (own.collect(), variations, most)
    }

    /// The components of a glyph, each its flags, its glyph, and its place, `None`
    /// for a simple one.
    fn components(glyph: &[u8]) -> Option<Vec<(u16, u16, [i16; 2])>> {
        let word = |at: usize| u16::from_be_bytes([glyph[at], glyph[at + 1]]);
        if word(0) != u16::MAX {
            return None;
        }
        let (mut at, mut all) = (10, Vec::new());
        loop {
            let (flags, part) = (word(at), word(at + 2));
            let place = if flags & ARG_1_AND_2_ARE_WORDS != 0 {
                at += 8;
                [word(at - 4) as i16, word(at - 2) as i16]
            } else {
                at += 6;
                [at - 2, at - 1].map(|at| i16::from(glyph[at] as i8))
            };
            all.push((
                flags & !(ARGS_ARE_XY_VALUES | ARG_1_AND_2_ARE_WORDS),
                part,
                place,
            ));
            if flags & MORE_COMPONENTS == 0 {
                assert_eq!(at, glyph.len());
                return Some(all);
            }
        }
    }

    #[test]
    fn a_glyph_of_others_is_a_composite_of_them() {
        let [letter, accent, ring] = [2, 3, 5].map(|of| (of, [10, 0], None));
        let moved = |(of, [x, y], by): Part, dx, dy| (of, [x + dx, y + dy], by);
        let (glyphs, _, most) = made(&[
            // Those that others are made of may come after them.
            (&[letter, moved(accent, 30, 400)], false),
            (&[letter], false),
            (&[accent], false),
            (&[ring, moved(ring, 60, 0)], false),
            // Two contours of a glyph go together, and it may be there twice.
            (
                &[
                    moved(ring, 1, 2),
                    moved(ring, 61, 2),
                    ring,
                    moved(ring, 60, 0),
                    accent,
                ],
                true,
            ),
            // Its contours are apart otherwise, so they are not that glyph's.
            (&[ring, moved(ring, 61, 0)], false),
            // Of glyphs that are made of others none is.
            (&[letter, moved(accent, 30, 400), accent], false),
            (&[], false),
        ]);
        let more = MORE_COMPONENTS;
        let parts: Vec<_> = glyphs[..7].iter().map(|glyph| components(glyph)).collect();
        assert_eq!(parts[0], Some(vec![(more, 1, [0, 0]), (0, 2, [30, 400])]));
        assert_eq!([&parts[1], &parts[2], &parts[3], &parts[5]], [&None; 4]);
        let twice = [
            (more | OVERLAP_COMPOUND, 3, [1, 2]),
            (more, 3, [0, 0]),
            (0, 2, [0, 0]),
        ];
        assert_eq!(parts[4], Some(twice.to_vec()));
        let three = [(more, 1, [0, 0]), (more, 2, [30, 400]), (0, 2, [0, 0])];
        assert_eq!(parts[6], Some(three.to_vec()));
        assert!(glyphs[7].is_empty());
        assert_eq!(most, 3);
    }

    #[test]
    fn components_move_as_their_contours_did() {
        let [letter, accent] = [(2, [0, 0], Some([4, 0])), (3, [0, 0], Some([0, 6]))];
        let higher = (3, [0, 300], Some([11, 26]));
        let (glyphs, variations, _) = made(&[
            (&[letter], false),
            (&[accent], false),
            (&[letter, higher], false),
            // One that does not vary is none of the glyph that does.
            (&[letter, (3, [0, 300], None)], false),
            // The region moves these as it does their glyphs.
            (&[letter, (3, [0, 300], accent.2)], false),
        ]);
        let parts = components(&glyphs[2]).unwrap();
        assert_eq!(parts, [(MORE_COMPONENTS, 0, [0, 0]), (0, 1, [0, 300])]);
        assert_eq!(components(&glyphs[3]), None);
        let mut expected = Variations::default();
        let by = [[0, 0], [11, 20]];
        expected.push(2, [(5, &by[..])].into_iter(), &[(5, [9, 0, 0])], &mut 0);
        expected.push(2, [].into_iter(), &[(5, [9, 0, 0])], &mut 0);
        assert_eq!(variations.glyphs().nth(2), expected.glyphs().next());
        assert_eq!(variations.glyphs().nth(4), expected.glyphs().nth(1));
        assert_eq!(variations.glyphs().count(), 5);
    }

    #[test]
    fn what_lies_far_away_stays_as_it_is() {
        let (far, near) = ((2, [17_000, 0], None), (2, [0, 0], None));
        let (glyphs, _, most) = made(&[(&[near], false), (&[far], false), (&[near, far], false)]);
        assert!(glyphs.iter().all(|glyph| components(glyph).is_none()));
        assert_eq!(most, 0);
    }

    #[test]
    fn past_the_room_glyphs_stay_as_they_are() {
        let letter: Part = (2, [0, 0], None);
        // Of a contour in two layers, and of what a region does to the metrics.
        let (own, moves) = (16 + 2 * 4, 16);
        for (room, most) in [(6 * own + 3 * moves, 3), (6 * own, 2), (own, 0)] {
            let [one, two, three] = [1, 2, 3].map(|count| vec![letter; count]);
            let glyphs = [(&one[..], false), (&two, false), (&three, false)];
            assert_eq!(made_in(room, &glyphs).2, most);
        }
    }
}

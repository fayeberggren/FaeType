//! What a run that is put together out of units, mostly words, tells of the places where they
//! meet: how far the tries at the glyphs of one have looked at those of the others. One that no
//! try looks into from outside, and none looks out of, comes out the same beside other units.

use std::cell::Cell;

/// How much of a unit has a say in what its last glyph does with the first one of the next unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tail {
    /// It does nothing with that.
    #[default]
    None,
    /// The last cluster alone.
    Cluster,
    All,
}

/// What a unit has to do with those beside it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Edge {
    /// What of it says how far from it the next unit stands, which hangs on the first glyph of that, and
    /// on no more behind it.
    pub tail: Tail,
    /// How much farther that is in this run. The last glyph's advance has it, and its offset too if it
    /// goes to the left.
    pub sum: i32,
    /// How much of it is in the advance of the first glyph of the next unit instead, and to the right in
    /// its offset.
    pub next: i32,
    /// Something else goes on across its end.
    pub open: bool,
    /// What stands before it has a say in it, and no more than the space right before it if the
    /// unit before isn't `open`.
    pub back: bool,
}

/// Units count from 1. 0 is before the run, and the number behind the last one's is behind it.
pub(super) struct Notes {
    /// The unit of each byte of the run, and the first byte of each.
    units: Vec<u32>,
    starts: Vec<u32>,
    pub edges: Vec<Edge>,
    /// The unit whose glyph is tried, and that glyph.
    own: u32,
    /// Whether all that it does across the end of its unit is said.
    settled: bool,
    seen: Cell<Seen>,
}

/// How far a try has looked.
#[derive(Clone, Copy, Default)]
struct Seen {
    /// The cluster of the first glyph, counted from 1, and the unit of the last one.
    first: u32,
    last: u32,
    /// Whether that is not the first glyph of its unit.
    deep: bool,
    /// The cluster before that unit, counted as `first` is.
    before: u32,
}

impl Notes {
    /// For a run whose units end at the bytes `ends`, the last one with the run. O(bytes + units).
    pub fn new(ends: &[u32]) -> Notes {
        let mut notes = Notes {
            units: Vec::with_capacity(ends.last().map_or(0, |&end| end as usize)),
            starts: Vec::with_capacity(ends.len()),
            edges: vec![Edge::default(); ends.len()],
            own: 0,
            settled: false,
            seen: Cell::default(),
        };
        for (&end, unit) in ends.iter().zip(1..) {
            notes.starts.push(notes.units.len() as u32);
            notes.units.resize(end as usize, unit);
        }
        notes
    }

    /// The unit of a `cluster`, or the number behind the last one's. O(1).
    pub fn unit(&self, cluster: Option<u32>) -> u32 {
        cluster.map_or(self.edges.len() as u32 + 1, |at| self.units[at as usize])
    }

    /// Begins a try at a glyph of `cluster`. O(1).
    pub fn begin(&mut self, cluster: u32) {
        let own = self.unit(Some(cluster));
        (self.own, self.settled) = (own, false);
        self.seen.set(Seen {
            first: cluster + 1,
            last: own,
            ..Seen::default()
        });
    }

    /// The try has looked back at `cluster`, or the start of the run. O(1).
    pub fn look_back(&self, cluster: Option<u32>) {
        let seen = self.seen.get();
        self.seen.set(Seen {
            first: seen.first.min(cluster.map_or(0, |its| its + 1)),
            ..seen
        });
    }

    /// The try has looked at `cluster`, or the end of the run, and `before` stands right before that.
    /// O(1).
    pub fn look_ahead(&self, cluster: Option<u32>, before: u32) {
        let (seen, unit) = (self.seen.get(), self.unit(cluster));
        if unit > self.own {
            self.seen.set(match self.unit(Some(before)) > self.own {
                true => Seen {
                    last: seen.last.max(unit),
                    deep: true,
                    ..seen
                },
                false => Seen {
                    last: seen.last.max(unit),
                    before: before + 1,
                    ..seen
                },
            });
        }
    }

    /// Ends the try, which `matched` or not; `pair` if it is a plain pair positioning lookup,
    /// `fixed` if the entry has no per-glyph feature switches. O(units that it looked at).
    pub fn end(&mut self, matched: bool, pair: bool, fixed: bool) {
        let (
            Seen {
                first,
                last,
                deep,
                before,
            },
            own,
        ) = (self.seen.get(), self.own);
        let start = self.starts[own as usize - 1];
        if first <= start {
            self.edges[own as usize - 1].back = true;
            if first < start {
                self.join(first, own);
            }
        }
        if last == own + 1
            && !deep
            && first > start
            && (self.settled || !matched && (pair || fixed && (own as usize) < self.edges.len()))
        {
            self.pair(
                own,
                if first == before {
                    Tail::Cluster
                } else {
                    Tail::All
                },
                [0; 2],
            );
        } else if last > own {
            self.join_units(own, last);
        }
    }

    /// `sum` is added to the last glyph of `unit`, and `next` to the first one of the next unit, which
    /// decides that with the `tail` of the unit. O(1).
    pub fn pair(&mut self, unit: u32, tail: Tail, [sum, next]: [i32; 2]) {
        self.settled = true;
        let edge = &mut self.edges[unit as usize - 1];
        edge.tail = edge.tail.max(tail);
        edge.sum = edge.sum.wrapping_add(sum);
        edge.next = edge.next.wrapping_add(next);
    }

    /// All from the cluster `first`, counted from 1, up to `unit` hangs together. O(units joined).
    pub fn join(&mut self, first: u32, unit: u32) {
        let first = first
            .checked_sub(1)
            .map_or(1, |first| self.unit(Some(first)));
        self.join_units(first, unit);
    }

    /// Marks edges between `first` and `last` open. O(last - first).
    fn join_units(&mut self, first: u32, last: u32) {
        for edge in &mut self.edges[first as usize - 1..last as usize - 1] {
            edge.open = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_wraps_on_extreme_adjustments() {
        let mut notes = Notes::new(&[1, 2]);
        notes.pair(1, Tail::Cluster, [i32::MAX, i32::MIN]);
        notes.pair(1, Tail::Cluster, [10, -10]);
        assert_eq!(notes.edges[0].sum, i32::MAX.wrapping_add(10));
        assert_eq!(notes.edges[0].next, i32::MIN.wrapping_add(-10));
    }
}

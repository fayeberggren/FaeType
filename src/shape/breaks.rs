//! Where the text can't be cut (C5 of `engine.md`). What a rule takes in is kept
//! by its clusters, so nothing that then becomes of its glyphs changes it.

/// What the rules of a run have taken in.
#[derive(Clone, Default)]
pub(super) struct Breaks {
    /// For each cluster behind which farthest one a range ends that begins with
    /// it, or 0. Nothing before the first range.
    ends: Vec<u32>,
    /// The bytes of the run, once they are known: room for all is made at once.
    pub bytes: usize,
}

impl Breaks {
    /// For a run of `bytes`.
    pub fn of(bytes: usize) -> Breaks {
        Breaks {
            ends: Vec::new(),
            bytes,
        }
    }

    /// Says that a break behind the lower of the two clusters is unsafe, as far as
    /// one before the higher. O(1), as the clusters are bytes of the run and each
    /// is made room for once.
    pub fn forbid(&mut self, one: u32, other: u32) {
        let (low, end) = (one.min(other) as usize, one.max(other) + 1);
        if self.ends.len() < end as usize {
            self.ends.resize(self.bytes.max(end as usize), 0);
        }
        self.ends[low] = self.ends[low].max(end);
    }

    /// Says all that `other` does too. O(clusters).
    pub fn add(&mut self, other: &Breaks) {
        for (cluster, &end) in (0..).zip(&other.ends) {
            if end != 0 {
                self.forbid(cluster, end - 1);
            }
        }
    }

    /// Ends it, with all said. O(clusters).
    pub fn end(mut self) -> Unsafe {
        let mut end = 0;
        for (cluster, its) in (0..).zip(&mut self.ends) {
            let inside = cluster < end;
            end = end.max(*its);
            *its = u32::from(inside);
        }
        Unsafe(self.ends)
    }
}

/// For each cluster 1 if a break before it is unsafe, else 0, as far as any is.
pub(super) struct Unsafe(Vec<u32>);

impl Unsafe {
    /// Whether a break before `cluster` is.
    pub fn before(&self, cluster: u32) -> bool {
        self.0.get(cluster as usize) == Some(&1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_break_is_unsafe_behind_the_start_of_a_range_and_up_to_its_end() {
        let of = |ranges: &[(u32, u32)]| {
            [0, 4, 10].map(|bytes| {
                let mut breaks = Breaks {
                    bytes,
                    ..Breaks::default()
                };
                ranges.iter().for_each(|&(a, b)| breaks.forbid(a, b));
                let breaks = breaks.end();
                let shown = |cluster| ['.', '!'][usize::from(breaks.before(cluster))];
                (0..10).map(shown).collect::<String>()
            })
        };
        assert_eq!(of(&[]), [".........."; 3]);
        assert_eq!(of(&[(1, 3)]), ["..!!......"; 3]);
        assert_eq!(of(&[(3, 1), (1, 2), (4, 4)]), ["..!!......"; 3]);
        assert_eq!(of(&[(4, 6), (0, 1), (5, 8), (6, 7)]), [".!...!!!!."; 3]);
    }
}

//! The Universal Shaping Engine's cluster validation (`docs/design.md`,
//! Shaping): it splits a run's classes into the clusters Microsoft's
//! specification defines ("Cluster validation"), taking at each position
//! the longest match, the earlier kind first on a tie, and a single
//! character outside any cluster when none matches. Over [`Category`]:
//!
//! ```text
//! halant    = H | HVM | Sk
//! base      = (R | CS)? (B | GB) VS? CMAbv* CMBlw*
//! conjuncts = (halant B VS? CMAbv* CMBlw* | SUB CMAbv* CMBlw*)*
//! vowels    = halant | VPre* VAbv* VBlw* VPst* HVM? (Sk B)? Sk?
//! tail      = MPre? MAbv? MBlw? MPst? vowels
//!             VMPre* VMAbv* VMBlw* VMPst* FAbv* FBlw* FPst* FM*
//!
//! standard cluster          = base conjuncts tail
//! virama-terminated cluster = base conjuncts (halant | RK)
//! independent cluster       = (IND | O | Rsv | WJ)? VS | IND | O | Rsv | WJ
//! number-joiner terminated  = N VS? (HN N VS?)* HN
//! numeral cluster           = N VS? (HN N VS?)*
//! symbol cluster            = (S | GB) VS? CMAbv* CMBlw*
//! hieroglyph cluster        = SB* G VS? HR? HM? SE* (J SB* G VS? HR? HM? SE*)* J?
//! broken cluster            = (R | CS)? CMAbv* CMBlw* conjuncts
//!                             (tail | halant | RK)
//! ```
//!
//! A broken cluster is a standard or virama-terminated one without its
//! base and the variation selector of the base; a variation selector
//! anywhere else is an independent cluster, as the specification says.
//! The hieroglyph cluster may end in a joiner, as the specification
//! asks for text being typed. Beyond the specification's grammar, as the
//! conformance data needs: a halant may stand in place of the vowels,
//! after the medials, with the vowel modifiers after it; the Sinhala
//! al-lakuna (HVM) may follow the vowels, as the split vowels it ends
//! decompose to; the Tai Tham sakot (Sk) may stack one more consonant
//! after the vowels and end the cluster; and final modifiers repeat.
//!
//! Inside a cluster CGJ is skipped wherever it stands, and the joiners
//! look past it: ZWNJ is skipped before a mark (`General_Category` Mn or
//! Mc) and ends the cluster before anything else; ZWJ is skipped but
//! before another ZWJ, where the cluster ends between them. A cluster
//! takes the joiners and CGJs after its last character up to where it
//! ends.

use super::category::Category;

/// The kinds of cluster, in the machine's order of preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    ViramaTerminated,
    Standard,
    Independent,
    NumberJoinerTerminated,
    Numeral,
    Symbol,
    Hieroglyph,
    Broken,
    /// A character outside any cluster.
    NonCluster,
}

impl Kind {
    const ALL: [Kind; 9] = [
        Kind::ViramaTerminated,
        Kind::Standard,
        Kind::Independent,
        Kind::NumberJoinerTerminated,
        Kind::Numeral,
        Kind::Symbol,
        Kind::Hieroglyph,
        Kind::Broken,
        Kind::NonCluster,
    ];

    /// The kind stored as `value`, NonCluster for a value of none. O(1).
    pub fn from_u8(value: u8) -> Kind {
        Kind::ALL
            .get(usize::from(value))
            .copied()
            .unwrap_or(Kind::NonCluster)
    }
}

/// What the machine reads of a character: its class, and whether its
/// general category is Mn or Mc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub category: Category,
    pub mark: bool,
}

/// Where skipping joiners from a position leads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Skip {
    /// The next character the grammar reads, or the end of the run.
    At(usize),
    /// The cluster ends here, after the joiners before it.
    Stop(usize),
}

/// The outcome of skipping from every position, from the right: O(n).
fn skips(units: &[Unit]) -> Vec<Skip> {
    use Category::*;
    let n = units.len();
    let mut out = vec![Skip::At(n); n + 1];
    // The first position at or after each that is not a CGJ.
    let mut after_cgj = n;
    for p in (0..n).rev() {
        let next = units.get(after_cgj);
        out[p] = match units[p].category {
            CGJ => out[p + 1],
            ZWNJ if next.is_some_and(|u| u.mark) => out[p + 1],
            ZWNJ => Skip::Stop(after_cgj),
            ZWJ if next.is_some_and(|u| u.category == ZWJ) => Skip::Stop(after_cgj),
            ZWJ => out[p + 1],
            _ => Skip::At(p),
        };
        if units[p].category != CGJ {
            after_cgj = p;
        }
    }
    out
}

/// A position in a match: the characters read end at `at`.
#[derive(Clone, Copy)]
struct Scan<'a> {
    units: &'a [Unit],
    skips: &'a [Skip],
    at: usize,
}

impl Scan<'_> {
    /// The class of the next character the cluster may take. O(1).
    fn peek(&self) -> Option<Category> {
        match self.skips[self.at] {
            Skip::At(p) => self.units.get(p).map(|u| u.category),
            Skip::Stop(_) => None,
        }
    }

    /// Takes the next character when its class is one of `of`. O(1).
    fn take(&mut self, of: &[Category]) -> bool {
        match (self.peek(), self.skips[self.at]) {
            (Some(c), Skip::At(p)) if of.contains(&c) => {
                self.at = p + 1;
                true
            }
            _ => false,
        }
    }

    /// Takes characters while their class is one of `of`. O(those
    /// read).
    fn take_all(&mut self, of: &[Category]) {
        while self.take(of) {}
    }

    /// Where the cluster ends: after the joiners that follow its last
    /// character. O(1).
    fn end(&self) -> usize {
        match self.skips[self.at] {
            Skip::At(p) | Skip::Stop(p) => p,
        }
    }
}

use Category::*;

/// `VS? CMAbv* CMBlw*` after a base. O(those read).
fn modifiers(scan: &mut Scan) {
    scan.take(&[VS]);
    scan.take_all(&[CMAbv]);
    scan.take_all(&[CMBlw]);
}

/// The halants.
const HALANT: [Category; 3] = [H, HVM, Sk];

/// `conjuncts`. O(those read).
fn conjuncts(scan: &mut Scan) {
    loop {
        let mut next = *scan;
        if next.take(&HALANT) {
            if !next.take(&[B]) {
                break;
            }
            modifiers(&mut next);
        } else if next.take(&[SUB]) {
            next.take_all(&[CMAbv]);
            next.take_all(&[CMBlw]);
        } else {
            break;
        }
        *scan = next;
    }
}

/// `tail`. O(those read).
fn tail(scan: &mut Scan) {
    for one in [MPre, MAbv, MBlw, MPst] {
        scan.take(&[one]);
    }
    if !scan.take(&HALANT) {
        for many in [VPre, VAbv, VBlw, VPst] {
            scan.take_all(&[many]);
        }
        scan.take(&[HVM]);
        let mut stacked = *scan;
        if stacked.take(&[Sk]) && stacked.take(&[B]) {
            *scan = stacked;
        }
        scan.take(&[Sk]);
    }
    for many in [VMPre, VMAbv, VMBlw, VMPst, FAbv, FBlw, FPst, FM] {
        scan.take_all(&[many]);
    }
}

/// The ends of the standard (or, without a base, broken) cluster from
/// `scan` and of the virama-terminated one, if any. O(those read).
fn cluster(mut scan: Scan, broken: bool) -> (Option<usize>, Option<usize>) {
    let start = scan.at;
    scan.take(&[R, CS]);
    if !broken && !scan.take(&[B, GB]) {
        return (None, None);
    }
    if broken {
        scan.take_all(&[CMAbv]);
        scan.take_all(&[CMBlw]);
    } else {
        modifiers(&mut scan);
    }
    conjuncts(&mut scan);
    let mut virama = scan;
    let virama = virama.take(&[H, HVM, Sk, RK]).then(|| virama.end());
    tail(&mut scan);
    let standard = (scan.at > start).then(|| scan.end());
    (standard, virama)
}

/// `N VS? (HN N VS?)*`, and the end with a final HN if there is one.
/// O(those read).
fn number(mut scan: Scan) -> (Option<usize>, Option<usize>) {
    if !scan.take(&[N]) {
        return (None, None);
    }
    scan.take(&[VS]);
    loop {
        let mut next = scan;
        if !(next.take(&[HN]) && next.take(&[N])) {
            break;
        }
        next.take(&[VS]);
        scan = next;
    }
    let numeral = scan.end();
    let joiner = scan.take(&[HN]).then(|| scan.end());
    (Some(numeral), joiner)
}

/// `SB* G VS? HR? HM? SE*`, once. O(those read).
fn hieroglyph(scan: &mut Scan) -> bool {
    scan.take_all(&[SB]);
    if !scan.take(&[G]) {
        return false;
    }
    for one in [VS, HR, HM] {
        scan.take(&[one]);
    }
    scan.take_all(&[SE]);
    true
}

/// The hieroglyph cluster from `scan`: its end, or, when there is none,
/// where the segment beginnings it read end, before which no position
/// among them starts one either. O(those read).
fn hieroglyph_cluster(mut scan: Scan) -> Result<usize, usize> {
    if !hieroglyph(&mut scan) {
        return Err(scan.end());
    }
    loop {
        let mut next = scan;
        if !(next.take(&[J]) && hieroglyph(&mut next)) {
            break;
        }
        scan = next;
    }
    scan.take(&[J]);
    Ok(scan.end())
}

/// The end of the longest cluster of `kind` from `at`, if any is longer
/// than nothing; `no_hieroglyph_before` is where a failed hieroglyph
/// scan stopped, so a run of segment beginnings without a hieroglyph is
/// read once. O(the characters read).
fn longest(
    units: &[Unit],
    skips: &[Skip],
    kind: Kind,
    at: usize,
    no_hieroglyph_before: &mut usize,
) -> Option<usize> {
    let mut scan = Scan { units, skips, at };
    let end = match kind {
        Kind::Standard => cluster(scan, false).0,
        Kind::ViramaTerminated => cluster(scan, false).1,
        Kind::Broken => {
            let (standard, virama) = cluster(scan, true);
            standard.max(virama)
        }
        Kind::Independent => {
            let base = scan.take(&[IND, O, Rsv, WJ]);
            (scan.take(&[VS]) || base).then(|| scan.end())
        }
        Kind::NumberJoinerTerminated => number(scan).1,
        Kind::Numeral => number(scan).0,
        Kind::Symbol => {
            if !scan.take(&[S, GB]) {
                return None;
            }
            modifiers(&mut scan);
            Some(scan.end())
        }
        Kind::Hieroglyph if at < *no_hieroglyph_before => None,
        Kind::Hieroglyph => match hieroglyph_cluster(scan) {
            Ok(end) => Some(end),
            Err(until) => {
                *no_hieroglyph_before = until;
                None
            }
        },
        Kind::NonCluster => None,
    };
    end.filter(|&end| end > at)
}

/// The clusters of `units`: each one's end and kind, in order, covering
/// every position. Each scan reads at most the cluster it matches and a
/// character or two beyond, the chosen cluster is the longest, and a
/// failed hieroglyph scan is not repeated inside what it read. O(n).
pub fn syllables(units: &[Unit]) -> Vec<(usize, Kind)> {
    let skips = skips(units);
    let mut out = Vec::new();
    let mut at = 0;
    let mut no_hieroglyph_before = 0;
    while at < units.len() {
        let mut best = (at + 1, Kind::NonCluster);
        for kind in &Kind::ALL[..Kind::ALL.len() - 1] {
            if let Some(end) = longest(units, &skips, *kind, at, &mut no_hieroglyph_before) {
                if end > best.0 || (end == best.0 && best.1 == Kind::NonCluster) {
                    best = (end, *kind);
                }
            }
        }
        out.push(best);
        at = best.0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(categories: &[Category]) -> Vec<(usize, Kind)> {
        let marks = [
            CMAbv, CMBlw, FAbv, FBlw, FPst, H, MAbv, MBlw, MPre, MPst, SUB, VAbv, VBlw, VPre, VPst,
            VMAbv, VMBlw, VMPre, VMPst, VS, CGJ, HVM, Sk,
        ];
        let units: Vec<Unit> = categories
            .iter()
            .map(|&category| Unit {
                category,
                mark: marks.contains(&category),
            })
            .collect();
        syllables(&units)
    }

    #[test]
    fn standard_and_virama_terminated_clusters() {
        // A base, a conjunct through a halant, and the signs in order.
        assert_eq!(
            kinds(&[B, H, B, MBlw, VPre, VAbv, VMAbv, FAbv]),
            [(8, Kind::Standard)]
        );
        assert_eq!(kinds(&[R, B, VAbv]), [(3, Kind::Standard)]);
        assert_eq!(kinds(&[B, H]), [(2, Kind::ViramaTerminated)]);
        assert_eq!(kinds(&[B, H, B, H]), [(4, Kind::ViramaTerminated)]);
        // Signs out of order start a broken cluster.
        assert_eq!(
            kinds(&[B, VBlw, VAbv]),
            [(2, Kind::Standard), (3, Kind::Broken)]
        );
        // A halant and the vowel modifier after it are one broken
        // cluster; after the medials, a halant may end a cluster.
        assert_eq!(
            kinds(&[B, VAbv, H, VMAbv]),
            [(2, Kind::Standard), (4, Kind::Broken)]
        );
        assert_eq!(kinds(&[B, MPst, H]), [(3, Kind::Standard)]);
        // The al-lakuna after the vowels; the sakot's stacked consonant.
        assert_eq!(kinds(&[B, VPre, VPst, HVM]), [(4, Kind::Standard)]);
        assert_eq!(kinds(&[B, Sk, B, VPst, Sk, B, Sk]), [(7, Kind::Standard)]);
        assert_eq!(
            kinds(&[B, VPst, Sk, B, MAbv]),
            [(4, Kind::Standard), (5, Kind::Broken)]
        );
        // Bases stand alone; spaces and punctuation are independent.
        assert_eq!(
            kinds(&[B, B, O, IND, VS]),
            [
                (1, Kind::Standard),
                (2, Kind::Standard),
                (3, Kind::Independent),
                (5, Kind::Independent)
            ]
        );
    }

    #[test]
    fn joiners_follow_the_specification() {
        // ZWNJ before a mark is skipped; before a base it ends the
        // cluster.
        assert_eq!(kinds(&[B, ZWNJ, H, CGJ, B]), [(5, Kind::Standard)]);
        assert_eq!(
            kinds(&[B, H, ZWNJ, CGJ, B]),
            [(4, Kind::ViramaTerminated), (5, Kind::Standard)]
        );
        assert_eq!(
            kinds(&[B, H, ZWNJ, B]),
            [(3, Kind::ViramaTerminated), (4, Kind::Standard)]
        );
        // ZWJ joins, but not to another ZWJ.
        assert_eq!(kinds(&[B, H, ZWJ, B]), [(4, Kind::Standard)]);
        assert_eq!(
            kinds(&[B, ZWJ, ZWJ, B]),
            [(2, Kind::Standard), (4, Kind::Standard)]
        );
        // Joiners alone are no cluster.
        assert_eq!(kinds(&[ZWJ]), [(1, Kind::NonCluster)]);
    }

    #[test]
    fn numbers_symbols_and_hieroglyphs() {
        assert_eq!(kinds(&[N, HN, N]), [(3, Kind::Numeral)]);
        assert_eq!(kinds(&[N, HN]), [(2, Kind::NumberJoinerTerminated)]);
        assert_eq!(kinds(&[S, VS, CMAbv]), [(3, Kind::Symbol)]);
        // A variation selector without a base stands alone.
        assert_eq!(
            kinds(&[VS, CMAbv]),
            [(1, Kind::Independent), (2, Kind::Broken)]
        );
        assert_eq!(kinds(&[GB, VAbv]), [(2, Kind::Standard)]);
        assert_eq!(kinds(&[SB, G, HR, J, G, SE, J]), [(7, Kind::Hieroglyph)]);
    }

    #[test]
    fn long_runs_scan_in_linear_time() {
        let mut run = vec![CGJ; 100_000];
        run.push(B);
        assert_eq!(kinds(&run).last(), Some(&(100_001, Kind::Standard)));
        let run = vec![VAbv; 100_000];
        assert_eq!(kinds(&run), [(100_000, Kind::Broken)]);
        // Segment beginnings without a hieroglyph are read once, each a
        // character outside any cluster; with one after them, they are
        // one cluster.
        let mut run = vec![SB; 100_000];
        let found = kinds(&run);
        assert_eq!(found.len(), 100_000);
        assert!(found.iter().all(|&(_, kind)| kind == Kind::NonCluster));
        run.push(G);
        assert_eq!(kinds(&run), [(100_001, Kind::Hieroglyph)]);
        let mut run = vec![G, J];
        run.extend([SB; 100_000]);
        assert_eq!(kinds(&run)[0], (2, Kind::Hieroglyph));
    }
}

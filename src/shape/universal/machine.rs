//! The Universal Shaping Engine's clusters (`docs/design.md`, Shaping): a
//! machine (`shape::grammar`) splits a run's classes into the clusters of
//! Microsoft's specification ("Cluster validation"), as HarfBuzz's grammar
//! extends them, taking at each position the longest match, the earlier
//! kind first on a tie, and a single character outside any cluster when
//! none matches. Over [`Category`]:
//!
//! ```text
//! halant  = H | HVM | IS | Sk
//! start   = (R | CS)? (B | GB)
//! mods    = CMAbv* CMBlw* ((halant B | SUB) CMAbv* CMBlw*)*
//! signs   = MPre? MAbv? MBlw? MPst? (VPre* VAbv* VBlw* VPst* | H)
//!           HVM? VMPre* VMAbv* VMBlw* VMPst* (Sk B)*
//! finals  = FAbv* FBlw* FPst* (FMAbv* FMBlw* | FMPst?)
//! tail    = mods (IS | RK | signs (Sk | finals)) | SMAbv* SMBlw*
//! segment = G HR? HM? SE*
//!
//! virama-terminated cluster = start mods (IS | RK)
//! sakot-terminated cluster  = start mods signs Sk
//! standard cluster          = start mods signs finals
//! number-joiner terminated  = N (HN N)* HN
//! numeral cluster           = N (HN N)*
//! symbol cluster            = (O | GB | SB) tail
//! hieroglyph cluster        = SB* segment (J SB* segment?)*
//! broken cluster            = R? (tail | (HN N)* HN?)
//! ```
//!
//! Each cluster may end in one ZWNJ, which alone is a broken one. A final
//! modifier without a place (FMPst) is no broken cluster but a character
//! outside any, so it takes no dotted circle; so are spaces and WJ, which
//! no cluster has.
//!
//! The machine does not read the characters of class CGJ, wherever they
//! stand, nor a ZWNJ before a mark (`General_Category` Mn, Mc, or Me): a
//! cluster has those that come after its characters, and those at the
//! start of the run are in none.

use std::sync::OnceLock;

use super::super::grammar::{Grammar, Machine, alt, opt, seq, star};
use super::category::Category;

/// The kinds of cluster, in the machine's order of preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    ViramaTerminated,
    SakotTerminated,
    Standard,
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
        Kind::SakotTerminated,
        Kind::Standard,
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
/// general category is Mn, Mc, or Me.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub category: Category,
    pub mark: bool,
}

use Category::*;

/// One character of a class among `categories`. O(categories).
fn one(categories: &[Category]) -> Grammar {
    Grammar::One(
        categories
            .iter()
            .fold(0, |set, &category| set | 1 << category as u8),
    )
}

/// Any number of characters of `category`.
fn many(category: Category) -> Grammar {
    star(one(&[category]))
}

fn start() -> Grammar {
    seq([opt(one(&[R, CS])), one(&[B, GB])])
}

fn mods() -> Grammar {
    seq([
        many(CMAbv),
        many(CMBlw),
        star(seq([
            alt([seq([one(&[H, HVM, IS, Sk]), one(&[B])]), one(&[SUB])]),
            many(CMAbv),
            many(CMBlw),
        ])),
    ])
}

fn signs() -> Grammar {
    seq([
        opt(one(&[MPre])),
        opt(one(&[MAbv])),
        opt(one(&[MBlw])),
        opt(one(&[MPst])),
        alt([
            seq([many(VPre), many(VAbv), many(VBlw), many(VPst)]),
            one(&[H]),
        ]),
        opt(one(&[HVM])),
        many(VMPre),
        many(VMAbv),
        many(VMBlw),
        many(VMPst),
        star(seq([one(&[Sk]), one(&[B])])),
    ])
}

fn finals() -> Grammar {
    seq([
        many(FAbv),
        many(FBlw),
        many(FPst),
        alt([seq([many(FMAbv), many(FMBlw)]), opt(one(&[FMPst]))]),
    ])
}

fn tail() -> Grammar {
    alt([
        seq([
            mods(),
            alt([one(&[IS, RK]), seq([signs(), alt([one(&[Sk]), finals()])])]),
        ]),
        seq([many(SMAbv), many(SMBlw)]),
    ])
}

fn segment() -> Grammar {
    seq([one(&[G]), opt(one(&[HR])), opt(one(&[HM])), many(SE)])
}

/// `(HN N)*`.
fn joined_numbers() -> Grammar {
    star(seq([one(&[HN]), one(&[N])]))
}

/// The machine of the kinds of cluster, compiled on first use. Segment
/// beginnings, which a hieroglyph cluster repeats before its hieroglyph,
/// are its loops.
fn machine() -> &'static Machine {
    static MACHINE: OnceLock<Machine> = OnceLock::new();
    MACHINE.get_or_init(|| {
        let clusters = [
            (
                Kind::ViramaTerminated,
                seq([start(), mods(), one(&[IS, RK])]),
            ),
            (
                Kind::SakotTerminated,
                seq([start(), mods(), signs(), one(&[Sk])]),
            ),
            (Kind::Standard, seq([start(), mods(), signs(), finals()])),
            (
                Kind::NumberJoinerTerminated,
                seq([one(&[N]), joined_numbers(), one(&[HN])]),
            ),
            (Kind::Numeral, seq([one(&[N]), joined_numbers()])),
            (Kind::Symbol, seq([one(&[O, GB, SB]), tail()])),
            (
                Kind::Hieroglyph,
                seq([
                    many(SB),
                    segment(),
                    star(seq([one(&[J]), many(SB), opt(segment())])),
                ]),
            ),
            (
                Kind::Broken,
                seq([
                    opt(one(&[R])),
                    alt([tail(), seq([joined_numbers(), opt(one(&[HN]))])]),
                ]),
            ),
        ];
        let mut kinds: Vec<(u8, Grammar)> = clusters
            .into_iter()
            .map(|(kind, grammar)| (kind as u8, seq([grammar, opt(one(&[ZWNJ]))])))
            .collect();
        // Before the broken cluster, which a final modifier would be too.
        kinds.insert(kinds.len() - 1, (Kind::NonCluster as u8, one(&[FMPst])));
        Machine::new(&kinds, Kind::NonCluster as u8, 1 << SB as u8)
    })
}

/// The first position of `units` in a cluster, their number when none is,
/// and the clusters from there on: each one's end and kind, in order,
/// covering every position. O(n).
pub fn syllables(units: &[Unit]) -> (usize, Vec<(usize, Kind)>) {
    // The positions the machine reads, from the last, and whether the
    // next one that is not of class CGJ has a mark.
    let mut read = Vec::with_capacity(units.len());
    let mut before_mark = false;
    for (i, unit) in units.iter().enumerate().rev() {
        if unit.category == CGJ {
            continue;
        }
        if unit.category != ZWNJ || !before_mark {
            read.push(i);
        }
        before_mark = unit.mark;
    }
    read.reverse();
    let categories: Vec<u8> = read.iter().map(|&i| units[i].category as u8).collect();
    let position = |i: usize| read.get(i).copied().unwrap_or(units.len());
    let clusters = machine()
        .syllables(&categories)
        .into_iter()
        .map(|(end, kind)| (position(end), Kind::from_u8(kind)))
        .collect();
    (position(0), clusters)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(categories: &[Category]) -> Vec<(usize, Kind)> {
        let marks = [
            CMAbv, CMBlw, FAbv, FBlw, FPst, H, MAbv, MBlw, MPre, MPst, SUB, VAbv, VBlw, VPre, VPst,
            VMAbv, VMBlw, VMPre, VMPst, CGJ, HVM, Sk,
        ];
        let units: Vec<Unit> = categories
            .iter()
            .map(|&category| Unit {
                category,
                mark: marks.contains(&category),
            })
            .collect();
        let (first, clusters) = syllables(&units);
        assert_eq!(first, categories.iter().take_while(|&&c| c == CGJ).count());
        clusters
    }

    #[test]
    fn clusters_take_their_signs_in_order() {
        // A base, a conjunct through a halant, and the signs in order.
        assert_eq!(
            kinds(&[B, H, B, MBlw, VPre, VAbv, VMAbv, FAbv]),
            [(8, Kind::Standard)]
        );
        assert_eq!(kinds(&[R, B, VAbv]), [(3, Kind::Standard)]);
        // A halant ends a standard cluster, after the medials too; an
        // invisible stacker or a reordering killer a cluster of its own.
        assert_eq!(kinds(&[B, H, B, H]), [(4, Kind::Standard)]);
        assert_eq!(kinds(&[B, MPst, H, VMAbv]), [(4, Kind::Standard)]);
        assert_eq!(kinds(&[B, IS]), [(2, Kind::ViramaTerminated)]);
        assert_eq!(kinds(&[B, CMAbv, RK]), [(3, Kind::ViramaTerminated)]);
        // Signs out of order start a broken cluster.
        assert_eq!(
            kinds(&[B, VBlw, VAbv]),
            [(2, Kind::Standard), (3, Kind::Broken)]
        );
        assert_eq!(
            kinds(&[B, VAbv, H, VMAbv]),
            [(2, Kind::Standard), (4, Kind::Broken)]
        );
        // The al-lakuna after the vowels; the sakot's stacked consonants.
        assert_eq!(kinds(&[B, VPre, VPst, HVM]), [(4, Kind::Standard)]);
        assert_eq!(
            kinds(&[B, Sk, B, VPst, Sk, B, Sk]),
            [(7, Kind::SakotTerminated)]
        );
        assert_eq!(
            kinds(&[B, VPst, Sk, B, MAbv]),
            [(4, Kind::Standard), (5, Kind::Broken)]
        );
    }

    #[test]
    fn joiners_are_read_past_but_zwnj_before_no_mark() {
        // ZWNJ before a mark is not read; before a base it ends the
        // cluster, which has it.
        assert_eq!(kinds(&[B, ZWNJ, H, CGJ, B]), [(5, Kind::Standard)]);
        assert_eq!(
            kinds(&[B, H, ZWNJ, CGJ, B]),
            [(4, Kind::Standard), (5, Kind::Standard)]
        );
        assert_eq!(kinds(&[B, CGJ, CGJ, H, CGJ, B]), [(6, Kind::Standard)]);
        assert_eq!(
            kinds(&[B, ZWNJ, ZWNJ]),
            [(2, Kind::Standard), (3, Kind::Broken)]
        );
        // Before the first character read there is no cluster.
        assert_eq!(kinds(&[CGJ, CGJ, B]), [(3, Kind::Standard)]);
        assert_eq!(kinds(&[CGJ]), []);
    }

    #[test]
    fn numbers_symbols_and_hieroglyphs() {
        assert_eq!(kinds(&[N, HN, N]), [(3, Kind::Numeral)]);
        assert_eq!(kinds(&[N, HN]), [(2, Kind::NumberJoinerTerminated)]);
        assert_eq!(kinds(&[HN, N]), [(2, Kind::Broken)]);
        // A symbol takes marks as a base does, a generic base being one;
        // a space takes none.
        assert_eq!(kinds(&[O, CGJ, CMAbv]), [(3, Kind::Symbol)]);
        assert_eq!(kinds(&[O, SMAbv, SMBlw]), [(3, Kind::Symbol)]);
        assert_eq!(kinds(&[GB, VAbv]), [(2, Kind::Standard)]);
        assert_eq!(
            kinds(&[SP, CMAbv, WJ]),
            [
                (1, Kind::NonCluster),
                (2, Kind::Broken),
                (3, Kind::NonCluster)
            ]
        );
        // A final modifier without a place needs no base.
        assert_eq!(kinds(&[FMPst]), [(1, Kind::NonCluster)]);
        assert_eq!(kinds(&[B, FMPst]), [(2, Kind::Standard)]);
        assert_eq!(kinds(&[SB, G, HR, J, G, SE, J]), [(7, Kind::Hieroglyph)]);
    }

    #[test]
    fn long_runs_scan_in_linear_time() {
        let mut run = vec![CGJ; 100_000];
        run.push(B);
        assert_eq!(kinds(&run), [(100_001, Kind::Standard)]);
        let run = vec![VAbv; 100_000];
        assert_eq!(kinds(&run), [(100_000, Kind::Broken)]);
        // Segment beginnings are skipped in one step to the hieroglyph
        // they come before; without one, each is a symbol.
        let mut run = vec![SB; 100_000];
        let found = kinds(&run);
        assert_eq!(found.len(), 100_000);
        assert!(found.iter().all(|&(_, kind)| kind == Kind::Symbol));
        run.push(G);
        assert_eq!(kinds(&run), [(100_001, Kind::Hieroglyph)]);
        let mut run = vec![G, J];
        run.extend([SB; 100_000]);
        assert_eq!(kinds(&run), [(100_002, Kind::Hieroglyph)]);
    }
}

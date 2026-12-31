//! What symbols cost to code, for the DEFLATE and Brotli encoders. Costs are
//! integers, so that an encoder writes the same bytes on every machine.

/// One bit, in a [`price`].
pub(super) const BIT: u32 = 1 << 16;

/// One bit in the costs a parser adds up: 32 bits hold those of a MiB of
/// literals, each of up to the 21 bits that one may cost.
pub(super) const FINE: u32 = 1 << 7;

/// log2(1 + i / 256) in [`BIT`]s, by squaring: a square past 2 gives the
/// next bit of the logarithm.
static LOG2: [u32; 257] = {
    let mut table = [0; 257];
    let mut i = 0;
    while i < 257 {
        // 1 to 2, in 2^-30ths.
        let mut x = (1u64 << 30) + ((i as u64) << 22);
        let mut log = 0;
        let mut bit = 0;
        while bit < 17 {
            let past = x >> 31;
            log = log << 1 | past as u32;
            x >>= past;
            x = (x * x) >> 30;
            bit += 1;
        }
        table[i] = log;
        i += 1;
    }
    table
};

/// Precomputed `n * log2(n)` in [`BIT`]s for `n < 2048`, avoiding repeated
/// [`log2`] calls in [`Tally::add`] and histogram clustering. Fits in `u32`
/// (`2047 * log2(2047) ≈ 1.48e9 < u32::MAX`) for an 8 KiB L1 footprint.
static NLOG2N: [u32; 2048] = {
    let mut table = [0u32; 2048];
    let mut i = 1usize;
    while i < 2048 {
        table[i] = i as u32 * log2(i as u32);
        i += 1;
    }
    table
};

/// log2(n) in [`BIT`]s, within a few of them, for n > 0. O(1).
#[inline(always)]
const fn log2(n: u32) -> u32 {
    let power = n.ilog2();
    // The bits below the highest, as a fraction.
    let fraction = n << (31 - power) << 1;
    let (index, rest) = ((fraction >> 24) as usize, fraction >> 8 & 0xffff);
    let (low, high) = (LOG2[index], LOG2[index + 1]);
    power * BIT + low + (((high - low) * rest) >> 16)
}

/// `count * log2(count)` in [`BIT`]s, or 0 for 0. O(1).
#[inline(always)]
pub(super) fn nlog2n(count: u32) -> u64 {
    if (count as usize) < NLOG2N.len() {
        u64::from(NLOG2N[count as usize])
    } else {
        u64::from(count) * u64::from(log2(count))
    }
}

/// About what symbols that occur `counts` times take with a code of their
/// own, which is written first, in [`BIT`]s: their entropy, and for the code
/// 60 bits and 2,5 for each symbol that occurs, or 4 bits and 10 for each
/// where that is less. O(s) for s symbols.
pub(super) fn price(counts: &[u32]) -> u64 {
    let mut tally = Tally::default();
    for &count in counts.iter().filter(|&&count| count > 0) {
        tally.add(0, count);
    }
    tally.price()
}

/// What the [`price`] of counts follows from.
#[derive(Clone, Copy, Default)]
pub(super) struct Tally {
    total: u32,
    /// The symbols that occur.
    used: u32,
    /// Each count times its logarithm.
    sum: u64,
}

impl Tally {
    /// Counts a symbol `more` times, `before` times so far. O(1).
    #[inline(always)]
    pub(super) fn add(&mut self, before: u32, more: u32) {
        self.total += more;
        self.used += u32::from(before == 0);
        self.sum += nlog2n(before + more) - nlog2n(before);
    }

    /// Like [`Self::add`], reusing precomputed `more_nlog = nlog2n(more)` to
    /// skip table lookups whenever `before == 0`. O(1).
    #[inline(always)]
    pub(super) fn add_pre(&mut self, before: u32, more: u32, more_nlog: u64) {
        self.total += more;
        if before == 0 {
            self.used += 1;
            self.sum += more_nlog;
        } else {
            self.sum += nlog2n(before + more) - nlog2n(before);
        }
    }

    /// O(1).
    #[inline(always)]
    pub(super) fn price(&self) -> u64 {
        self.price_with_header(60, 5)
    }

    /// [`Self::price`] with configurable complex-code fixed overhead `base`
    /// bits and `per_used_half` half-bits per distinct symbol. O(1).
    #[inline(always)]
    pub(super) fn price_with_header(&self, base: u32, per_used_half: u32) -> u64 {
        if self.used == 0 {
            return 0;
        }
        let code = (base + per_used_half * self.used / 2).min(4 + 10 * self.used);
        let code = u64::from(code) * u64::from(BIT);
        code + nlog2n(self.total) - self.sum
    }
}

/// What each symbol costs, in [`FINE`]s, in a code for symbols that occur
/// `counts` times, one that does not as if it did half a time: a bit at least,
/// as in every code but that of a single symbol. O(s) for s symbols.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn symbol_costs(counts: &[u32]) -> Vec<u32> {
    let mut out = vec![0u32; counts.len()];
    symbol_costs_into(counts, &mut out);
    out
}

/// Stack-friendly version of [`symbol_costs`] writing into `out`. O(s) for s
/// symbols.
pub(super) fn symbol_costs_into(counts: &[u32], out: &mut [u32]) {
    debug_assert_eq!(counts.len(), out.len());
    if counts.is_empty() {
        return;
    }
    let sum: u32 = counts.iter().sum();
    let total = log2(2u32.saturating_mul(sum).saturating_add(counts.len() as u32));
    let used = counts.iter().filter(|&&count| count > 0).count();
    let least = if used > 1 { FINE } else { 0 };
    for (dst, &count) in out.iter_mut().zip(counts) {
        *dst = ((total.saturating_sub(log2(2u32.saturating_mul(count).saturating_add(1))))
            / (BIT / FINE))
            .max(least);
    }
}

/// Adds `counts` to `total`, symbol by symbol. O(s) for s symbols.
pub(super) fn add(total: &mut [u32], counts: &[u32]) {
    for (total, count) in total.iter_mut().zip(counts) {
        *total += count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_logarithms_and_entropies() {
        for n in (1..5000).chain([1 << 20, (1 << 24) - 1, u32::MAX]) {
            let exact = f64::from(n).log2() * f64::from(BIT);
            assert!((f64::from(log2(n)) - exact).abs() < 3.0, "log2({n})");
        }
        // Two bits a symbol, and then four, and the code.
        let bits = 4 + 40 + 2 * 400;
        assert_eq!(price(&[100, 0, 100, 100, 100]), bits * u64::from(BIT));
        let bits = 60 + 40 + 4 * 1600;
        assert_eq!(price(&[100; 16]), bits * u64::from(BIT));
        assert_eq!(price(&[0; 5]), 0);
        // Of 2 × 4 + 4 halves, 1, 7, 1 and 3, where 7 of 12 make less than a bit.
        let bits = |n: f64, of: f64| ((of / n).log2() * f64::from(FINE)) as u32;
        let costs = [bits(1.0, 12.0), FINE, bits(1.0, 12.0), bits(3.0, 12.0)];
        assert_eq!(symbol_costs(&[0, 3, 0, 1]), costs);
        // One symbol alone.
        assert_eq!(symbol_costs(&[0, 3]), [bits(1.0, 8.0), bits(7.0, 8.0)]);
    }
}

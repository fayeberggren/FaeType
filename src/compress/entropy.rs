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

/// log2(n) in [`BIT`]s, within a few of them, for n > 0. O(1).
#[inline]
fn log2(n: u32) -> u32 {
    let power = n.ilog2();
    // The bits below the highest, as a fraction.
    let fraction = n << (31 - power) << 1;
    let (index, rest) = ((fraction >> 24) as usize, fraction >> 8 & 0xffff);
    let (low, high) = (LOG2[index], LOG2[index + 1]);
    power * BIT + low + (((high - low) * rest) >> 16)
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
    #[inline]
    pub(super) fn add(&mut self, before: u32, more: u32) {
        let product = |count: u32| match count {
            0 => 0,
            _ => u64::from(count) * u64::from(log2(count)),
        };
        self.total += more;
        self.used += u32::from(before == 0);
        self.sum += product(before + more) - product(before);
    }

    /// O(1).
    pub(super) fn price(&self) -> u64 {
        if self.used == 0 {
            return 0;
        }
        let code = (60 + 5 * self.used / 2).min(4 + 10 * self.used);
        let code = u64::from(code) * u64::from(BIT);
        code + u64::from(self.total) * u64::from(log2(self.total)) - self.sum
    }
}

/// What each symbol costs, in [`FINE`]s, in a code for symbols that occur
/// `counts` times, one that does not as if it did half a time: a bit at least,
/// as in every code but that of a single symbol. O(s) for s symbols.
pub(super) fn symbol_costs(counts: &[u32]) -> Vec<u32> {
    let total = log2(2 * counts.iter().sum::<u32>() + counts.len() as u32);
    let used = counts.iter().filter(|&&count| count > 0).count();
    let least = if used > 1 { FINE } else { 0 };
    let cost = |&count: &u32| ((total - log2(2 * count + 1)) / (BIT / FINE)).max(least);
    counts.iter().map(cost).collect()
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

//! The samples a row's measurement records.

use crate::counter::Counter;

/// What a row measured: one value per sample, in the row's unit, and the
/// mean instructions per unit each part of a sample took.
pub struct Measured {
    pub values: Vec<f64>,
    pub parts: Vec<(&'static str, f64)>,
    /// The data and inputs measured.
    pub what: String,
}

impl Measured {
    /// The nearest-rank 99th percentile of the values, of which there is
    /// at least one. O(n log n) for n values.
    pub fn p99(&self) -> f64 {
        let mut sorted = self.values.clone();
        sorted.sort_by(f64::total_cmp);
        let rank = (sorted.len() * 99).div_ceil(100).max(1);
        sorted[rank - 1]
    }
}

/// Samples being taken: each the sum of the parts counted since the last
/// sample ended.
pub struct Recorder<'a> {
    counter: &'a Counter,
    values: Vec<f64>,
    /// Each part's instructions over every sample, in first-use order.
    parts: Vec<(&'static str, u64)>,
    units: f64,
    current: u64,
}

impl<'a> Recorder<'a> {
    pub fn new(counter: &'a Counter) -> Recorder<'a> {
        Recorder {
            counter,
            values: Vec::new(),
            parts: Vec::new(),
            units: 0.0,
            current: 0,
        }
    }

    /// Runs `f`, counted as part `name` of the sample being taken. O(p)
    /// for p parts named so far.
    pub fn part<R>(&mut self, name: &'static str, f: impl FnOnce() -> R) -> R {
        let (spent, result) = self.counter.count(f);
        self.current += spent;
        match self.parts.iter_mut().find(|(part, _)| *part == name) {
            Some((_, total)) => *total += spent,
            None => self.parts.push((name, spent)),
        }
        result
    }

    /// Ends the sample as its instructions over `units`, the glyphs,
    /// clusters, or faces it covered.
    pub fn end(&mut self, units: f64) {
        self.values.push(self.current as f64 / units);
        self.units += units;
        self.current = 0;
    }

    /// Ends the sample as its instructions less `allowance`, one unit.
    pub fn end_less(&mut self, allowance: f64) {
        self.values.push(self.current as f64 - allowance);
        self.units += 1.0;
        self.current = 0;
    }

    /// The samples taken, described by `what`. O(p) for p parts.
    pub fn finish(self, what: String) -> Measured {
        let units = self.units.max(1.0);
        Measured {
            values: self.values,
            parts: self
                .parts
                .into_iter()
                .map(|(name, total)| (name, total as f64 / units))
                .collect(),
            what,
        }
    }
}

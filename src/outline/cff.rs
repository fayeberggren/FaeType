//! The Type 2 charstring interpreter of `CFF ` and `CFF2` (Adobe TN 5177,
//! the CFF2 chapter), bounded as HarfBuzz bounds it
//! (`hb-cff-interp-cs-common.hh`): an operand stack of 48 in CFF and 513 in
//! CFF2, subroutines nested at most 10 deep, and at most 200,000 operators
//! and operands per glyph, counted across its subroutine calls and `seac`
//! components (`HB_CFF_MAX_OPS`).
//!
//! It draws every path operator, `flex` and its variants as their two
//! curves, and `seac` as its base glyph and accent through Standard
//! Encoding and the charset; collects stem hints (`hstem`, `vstem`, their
//! `hm` forms, and `hintmask`'s masks) for grid fitting, dropping them for
//! a negative width other than an edge hint's −20 or −21 or more than 96
//! stems, and clamping the rest to the glyph's bounds; skips `cntrmask`,
//! and `dotsection`, which leaves the stack as it was in CFF and clears it
//! in CFF2, as in HarfBuzz; and evaluates CFF2's `blend` against the
//! instance's region scalars under the item variation data `vsindex`
//! selects. The
//! deprecated arithmetic and storage operators fail the glyph, as in
//! HarfBuzz.
//!
//! A load counts its work as it goes ([`Work`]) and fails once that passes
//! the caller's limit, before the work it would do: each operator and
//! operand, each operand a `blend` reads, which costs that much even
//! without regions, where it leaves the stack as it was, and the charset
//! entries `seac`'s two glyph lookups may search.

use super::super::tables::cff::{Cff, Index, standard_sid};
use super::super::tables::var::Store;
use super::super::tables::{Error, Result};
use super::{Hints, Info, Kind, MAX_STEMS, Pen, Point, Stem, Work};

/// The operand stack's depth in CFF and in CFF2.
pub const CFF_STACK: usize = 48;
pub const CFF2_STACK: usize = 513;
/// The deepest subroutine nesting.
pub const MAX_SUBR_DEPTH: u32 = 10;
/// The most operators and operands one glyph may execute.
pub const MAX_OPS: u32 = 200_000;

/// The most regions whose scalars a load keeps for `blend`: a blend of
/// n ≥ 1 values over k regions reads n × (k + 1) operands, which the stack
/// of [`CFF2_STACK`] holds only for k ≤ 512; a blend of none reads no
/// scalar.
const MAX_BLEND_REGIONS: usize = CFF2_STACK - 1;

/// The table a charstring runs against: its bytes and structure, and for
/// CFF2 its item variation store with the instance's region scalars.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub data: &'a [u8],
    pub cff: &'a Cff,
    pub store: Option<Store<'a>>,
    pub scalars: &'a [f32],
}

/// Draws `glyph` into `pen`, its stem hints into `hints`, counting its
/// work into `work` whether it succeeds or fails, and failing once that
/// passes `work`'s limit. O(min(o + w, limit)) for the o operators and
/// operands it executes and the w operands `blend` reads and charset
/// entries `seac` may search.
pub fn outline(
    source: &Source,
    glyph: u16,
    hints: &mut Hints,
    pen: &mut Pen,
    work: &mut Work,
) -> Result<Info> {
    hints.clear();
    let mut machine = Machine::new(source, glyph, pen, Some(hints), *work)?;
    let mut stack = Stack::new(source.cff.cff2);
    let drawn = machine.glyph(&mut stack, glyph);
    *work = machine.work();
    drawn?;
    let bounds = machine.bounds;
    let valid = machine.hints_valid;
    machine.pen.close();
    if let Some(hints) = machine.hints.take() {
        if !valid || hints.stems.len() > MAX_STEMS {
            hints.clear();
        } else if let Some([x0, y0, x1, y1]) = bounds {
            for stem in &mut hints.stems {
                let (low, high) = if stem.horizontal { (y0, y1) } else { (x0, x1) };
                stem.position = stem.position.clamp(low, high);
                if stem.width >= 0.0 {
                    stem.width = stem.width.min(high - stem.position);
                }
            }
        }
    }
    Ok(Info {
        kind: if source.cff.cff2 {
            Kind::Cff2
        } else {
            Kind::Cff
        },
        overlap_flag: false,
    })
}

/// A subroutine's bias, by its INDEX's count.
fn bias(count: u32) -> i32 {
    if count < 1240 {
        107
    } else if count < 33_900 {
        1131
    } else {
        32_768
    }
}

/// The operand stack: its values, how many it holds, and the most it may.
struct Stack {
    values: [f32; CFF2_STACK],
    len: usize,
    limit: usize,
}

impl Stack {
    fn new(cff2: bool) -> Stack {
        Stack {
            values: [0.0; CFF2_STACK],
            len: 0,
            limit: if cff2 { CFF2_STACK } else { CFF_STACK },
        }
    }

    /// The operands, bottom first.
    #[inline(always)]
    fn args(&self) -> &[f32] {
        &self.values[..self.len]
    }

    #[inline(always)]
    fn push(&mut self, value: f32) -> Result<()> {
        if self.len >= self.limit {
            return Err(Error::Limit("charstring operand stack"));
        }
        self.values[self.len] = value;
        self.len += 1;
        Ok(())
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<f32> {
        self.len = self.len.checked_sub(1)?;
        Some(self.values[self.len])
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
    }

    /// Removes the bottom operand. O(s) for the s operands.
    fn remove_first(&mut self) {
        self.values.copy_within(1..self.len, 0);
        self.len -= 1;
    }

    /// The top `N` operands, which must all be there.
    fn top<const N: usize>(&self) -> Result<[f32; N]> {
        if self.len < N {
            return Err(Error::Malformed("charstring operands"));
        }
        Ok(self.values[self.len - N..self.len].try_into().expect("N"))
    }
}

/// The charstring a subroutine call left, and where it goes on.
type Frame<'s> = (&'s [u8], usize);

struct Machine<'s, 'p, 'o, 'h> {
    source: &'s Source<'s>,
    pen: &'p mut Pen<'o>,
    hints: Option<&'h mut Hints>,
    hints_valid: bool,
    point: Point,
    open: bool,
    stems: usize,
    width_done: bool,
    /// The operators and operands counted.
    ops: u32,
    /// The work charged besides them: the work's at the start, the
    /// operands `blend` reads, and the charset entries `seac` may search.
    charged: u64,
    work_limit: u64,
    /// The most operators and operands that may be counted: [`MAX_OPS`],
    /// or what the work limit leaves past `charged`, whichever is less.
    cap: u32,
    local: Option<(Index, u32)>,
    vsindex: u16,
    /// The `vsindex` whose region scalars `blend_scalars` holds, and
    /// their count.
    blend_of: Option<(u16, usize)>,
    blend_scalars: [f32; MAX_BLEND_REGIONS],
    in_seac: bool,
    /// The bounds of the points drawn, x min, y min, x max, y max.
    bounds: Option<[f32; 4]>,
}

impl<'s, 'p, 'o, 'h> Machine<'s, 'p, 'o, 'h> {
    fn new(
        source: &'s Source<'s>,
        glyph: u16,
        pen: &'p mut Pen<'o>,
        hints: Option<&'h mut Hints>,
        work: Work,
    ) -> Result<Self> {
        let mut machine = Machine {
            source,
            pen,
            hints,
            hints_valid: true,
            point: [0.0, 0.0],
            open: false,
            stems: 0,
            width_done: source.cff.cff2,
            ops: 0,
            charged: work.spent,
            work_limit: work.limit,
            cap: 0,
            local: None,
            vsindex: 0,
            blend_of: None,
            blend_scalars: [0.0; MAX_BLEND_REGIONS],
            in_seac: false,
            bounds: None,
        };
        machine.cap = machine.cap();
        machine.select(glyph)?;
        Ok(machine)
    }

    /// The work spent so far.
    fn work(&self) -> Work {
        Work {
            spent: self.charged.saturating_add(u64::from(self.ops)),
            limit: self.work_limit,
        }
    }

    /// The most operators and operands that may be counted. O(1).
    fn cap(&self) -> u32 {
        let left = self.work_limit.saturating_sub(self.charged);
        left.min(u64::from(MAX_OPS)) as u32
    }

    /// Takes the local subroutines and default `vsindex` of `glyph`'s font.
    fn select(&mut self, glyph: u16) -> Result<()> {
        let font = self.source.cff.font(self.source.data, glyph)?;
        let private = self.source.cff.fonts[font];
        self.local = private.subrs;
        self.vsindex = private.vsindex;
        Ok(())
    }

    /// Runs `glyph`'s charstring from a fresh state.
    fn glyph(&mut self, stack: &mut Stack, glyph: u16) -> Result<()> {
        let code = self.source.cff.charstring(self.source.data, glyph)?;
        self.run(stack, code)
    }

    /// Counts an operator or operand against [`MAX_OPS`] and the work
    /// limit, failing past either as [`Work::charge`] fails, the work's
    /// first. O(1).
    #[inline(always)]
    fn count(&mut self) -> Result<()> {
        if self.ops < self.cap {
            self.ops += 1;
            return Ok(());
        }
        self.count_past()
    }

    /// Counts the operator or operand that passes a limit.
    #[cold]
    fn count_past(&mut self) -> Result<()> {
        self.ops += 1;
        if self.charged.saturating_add(u64::from(self.ops)) > self.work_limit {
            return Err(Error::Limit("outline work"));
        }
        Err(Error::Limit("charstring operations"))
    }

    /// Charges `units` of work besides operators and operands, failing
    /// when that passes the limit. O(1).
    fn charge(&mut self, units: u64) -> Result<()> {
        self.charged = self.charged.saturating_add(units);
        self.cap = self.cap();
        if self.charged.saturating_add(u64::from(self.ops)) > self.work_limit {
            return Err(Error::Limit("outline work"));
        }
        Ok(())
    }

    /// Drops the width before the first stack-clearing operator of a CFF
    /// charstring, present when the operands are one more than `expected`
    /// allows, by parity when `pairs`.
    fn width(&mut self, stack: &mut Stack, expected: usize, pairs: bool) {
        if self.width_done {
            return;
        }
        self.width_done = true;
        let extra = if pairs {
            stack.len % 2 == 1
        } else {
            stack.len > expected
        };
        if extra && stack.len > 0 {
            stack.remove_first();
        }
    }

    /// Takes `p`, in the charstring's units, into the bounds of the points
    /// drawn, where `seac` moves its accent by the pen's offset.
    #[inline(always)]
    fn grow(&mut self, p: Point) {
        let [x, y] = [
            p[0] + self.pen.mapping.offset[0],
            p[1] + self.pen.mapping.offset[1],
        ];
        let bounds = self.bounds.get_or_insert([x, y, x, y]);
        *bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x),
            bounds[3].max(y),
        ];
    }

    fn move_by(&mut self, dx: f32, dy: f32) {
        self.point = [self.point[0] + dx, self.point[1] + dy];
        self.pen.move_to(self.point);
        self.open = true;
        self.grow(self.point);
    }

    /// Opens a contour at the current point if none is open.
    #[inline(always)]
    fn ensure_open(&mut self) {
        if !self.open {
            self.pen.move_to(self.point);
            self.open = true;
        }
    }

    #[inline(always)]
    fn line_by(&mut self, dx: f32, dy: f32) {
        self.ensure_open();
        self.point = [self.point[0] + dx, self.point[1] + dy];
        self.pen.line_to(self.point);
        self.grow(self.point);
    }

    #[inline(always)]
    fn curve_by(&mut self, d: [f32; 6]) {
        self.ensure_open();
        let [x, y] = self.point;
        let c0 = [x + d[0], y + d[1]];
        let c1 = [c0[0] + d[2], c0[1] + d[3]];
        let end = [c1[0] + d[4], c1[1] + d[5]];
        self.pen.cubic_to(c0, c1, end);
        self.point = end;
        for p in [c0, c1, end] {
            self.grow(p);
        }
    }

    fn close(&mut self) {
        if self.open {
            self.pen.close();
            self.open = false;
        }
    }

    /// Records the stems of the operands, horizontal ones for `hstem`.
    fn stems(&mut self, stack: &mut Stack, horizontal: bool) {
        self.width(stack, 0, true);
        let mut edge = 0.0;
        for pair in stack.args().chunks_exact(2) {
            let position = edge + pair[0];
            let width = pair[1];
            edge = position + width;
            if width < 0.0 && width != -20.0 && width != -21.0 {
                self.hints_valid = false;
            }
            if !self.in_seac {
                if let Some(hints) = self.hints.as_deref_mut() {
                    hints.stems.push(Stem {
                        horizontal,
                        position,
                        width,
                    });
                }
            }
        }
        self.stems += stack.len / 2;
        stack.clear();
    }

    /// The region scalars of the item variation data `vsindex` selects,
    /// looked up once per load and `vsindex`: each region's scalar, 0 for
    /// one past the instance's; `None` past [`MAX_BLEND_REGIONS`]. O(k)
    /// for its k regions on the first call, O(1) after.
    fn blend_scalars(&mut self, store: &Store) -> Result<Option<&[f32]>> {
        let count = match self.blend_of {
            Some((of, count)) if of == self.vsindex => count,
            _ => {
                let regions = store.data_regions(self.vsindex)?;
                let count = regions.len() / 2;
                if count <= MAX_BLEND_REGIONS {
                    for (scalar, index) in
                        self.blend_scalars.iter_mut().zip(regions.chunks_exact(2))
                    {
                        let index = usize::from(u16::from_be_bytes([index[0], index[1]]));
                        *scalar = self.source.scalars.get(index).copied().unwrap_or(0.0);
                    }
                }
                self.blend_of = Some((self.vsindex, count));
                count
            }
        };
        Ok(self.blend_scalars.get(..count))
    }

    /// CFF2's `blend`: n values, each followed later by a delta per region
    /// of the selected item variation data, then n. O(n × k) for k regions.
    fn blend(&mut self, stack: &mut Stack) -> Result<()> {
        let n = stack
            .pop()
            .ok_or(Error::Malformed("blend without a count"))?;
        let n = n.max(0.0) as usize;
        let store = self
            .source
            .store
            .ok_or(Error::Malformed("blend without a store"))?;
        let k = match self.blend_scalars(&store)? {
            Some(scalars) => scalars.len(),
            None => store.data_regions(self.vsindex)?.len() / 2,
        };
        let total = n
            .checked_mul(k + 1)
            .ok_or(Error::Malformed("blend count"))?;
        if total > stack.len {
            return Err(Error::Malformed("blend operands"));
        }
        // Without regions a blend costs n but leaves the stack as it was.
        self.charge(total as u64)?;
        let base = stack.len - total;
        // Past MAX_BLEND_REGIONS, n is 0, and no scalar is read.
        let scalars = &self.blend_scalars[..k.min(MAX_BLEND_REGIONS)];
        let (values, deltas) = stack.values[base..stack.len].split_at_mut(n);
        if k > 0 {
            for (value, deltas) in values.iter_mut().zip(deltas.chunks_exact(k)) {
                let mut sum = *value;
                for (delta, scalar) in deltas.iter().zip(scalars) {
                    sum += delta * scalar;
                }
                *value = sum;
            }
        }
        stack.len = base + n;
        Ok(())
    }

    /// A path operator `op` (other than a move) over `args`. O(a) for its
    /// a operands.
    fn path(&mut self, op: u8, args: &[f32]) {
        match op {
            5 => {
                for pair in args.chunks_exact(2) {
                    self.line_by(pair[0], pair[1]);
                }
            }
            6 | 7 => {
                let mut horizontal = op == 6;
                for &d in args {
                    if horizontal {
                        self.line_by(d, 0.0)
                    } else {
                        self.line_by(0.0, d)
                    }
                    horizontal = !horizontal;
                }
            }
            8 => {
                for six in args.chunks_exact(6) {
                    self.curve_by(six.try_into().expect("six"));
                }
            }
            24 => {
                if args.len() >= 8 {
                    let curves = (args.len() - 2) / 6;
                    for six in args[..curves * 6].chunks_exact(6) {
                        self.curve_by(six.try_into().expect("six"));
                    }
                    let rest = &args[curves * 6..];
                    self.line_by(rest[0], rest[1]);
                }
            }
            25 => {
                if args.len() >= 8 {
                    let lines = (args.len() - 6) / 2;
                    for pair in args[..lines * 2].chunks_exact(2) {
                        self.line_by(pair[0], pair[1]);
                    }
                    let six = &args[lines * 2..lines * 2 + 6];
                    self.curve_by(six.try_into().expect("six"));
                }
            }
            26 | 27 => {
                // vvcurveto: dx1? {dya dxb dyb dyc}+; hhcurveto: dy1?
                // {dxa dxb dyb dxc}+.
                let mut args = args;
                let mut first = 0.0;
                if args.len() % 4 == 1 {
                    first = args[0];
                    args = &args[1..];
                }
                for four in args.chunks_exact(4) {
                    let d = if op == 26 {
                        [first, four[0], four[1], four[2], 0.0, four[3]]
                    } else {
                        [four[0], first, four[1], four[2], four[3], 0.0]
                    };
                    self.curve_by(d);
                    first = 0.0;
                }
            }
            _ => {
                // 30 and 31: curves alternating between starting vertical
                // and horizontal; the last may take a fifth operand.
                let mut horizontal = op == 31;
                let mut index = 0;
                while index + 4 <= args.len() {
                    let a = &args[index..index + 4];
                    let last = if args.len() - index == 5 {
                        args[index + 4]
                    } else {
                        0.0
                    };
                    let d = if horizontal {
                        [a[0], 0.0, a[1], a[2], last, a[3]]
                    } else {
                        [0.0, a[0], a[1], a[2], a[3], last]
                    };
                    self.curve_by(d);
                    horizontal = !horizontal;
                    index += 4;
                }
            }
        }
    }

    /// The escaped operator `12 op` over `s`, its operands: a flex as its
    /// two curves.
    fn escape(&mut self, op: u8, s: &[f32]) -> Result<()> {
        match (op, s.len()) {
            (35, 13) => {
                self.curve_by(s[0..6].try_into().expect("six"));
                self.curve_by(s[6..12].try_into().expect("six"));
            }
            (34, 7) => {
                self.curve_by([s[0], 0.0, s[1], s[2], s[3], 0.0]);
                self.curve_by([s[4], 0.0, s[5], -s[2], s[6], 0.0]);
            }
            (36, 9) => {
                self.curve_by([s[0], s[1], s[2], s[3], s[4], 0.0]);
                let dy6 = -(s[1] + s[3] + s[7]);
                self.curve_by([s[5], 0.0, s[6], s[7], s[8], dy6]);
            }
            (37, 11) => {
                let dx: f32 = s[0..10].iter().step_by(2).sum();
                let dy: f32 = s[1..10].iter().step_by(2).sum();
                self.curve_by(s[0..6].try_into().expect("six"));
                let (dx6, dy6) = if dx.abs() > dy.abs() {
                    (s[10], -dy)
                } else {
                    (-dx, s[10])
                };
                self.curve_by([s[6], s[7], s[8], s[9], dx6, dy6]);
            }
            (34..=37, _) => return Err(Error::Malformed("flex operands")),
            _ => return Err(Error::Unsupported("charstring operator")),
        }
        Ok(())
    }

    /// Runs the charstring `code` and the subroutines it calls, on a stack
    /// of the calls' frames, until it runs out or `endchar`. O(o) for its
    /// operations.
    fn run(&mut self, stack: &mut Stack, code: &'s [u8]) -> Result<()> {
        let cff2 = self.source.cff.cff2;
        let mut frames: [Frame<'s>; MAX_SUBR_DEPTH as usize] = [(&[], 0); MAX_SUBR_DEPTH as usize];
        let mut depth = 0;
        let (mut code, mut at) = (code, 0);
        let truncated = Error::Malformed("charstring truncated");
        loop {
            let Some(&b0) = code.get(at) else {
                // The charstring ran out: a subroutine returns.
                if depth == 0 {
                    return Ok(());
                }
                depth -= 1;
                (code, at) = frames[depth];
                continue;
            };
            if (32..=246).contains(&b0) {
                // A run of one-byte numbers, each counted and pushed, up to
                // where either would pass its limit: past it, the next is
                // counted and pushed alone, and fails as it should.
                let room = self.cap.saturating_sub(self.ops) as usize;
                let room = room.min(stack.limit - stack.len);
                let end = code.len().min(at + room);
                let slots = &mut stack.values[stack.len..stack.len + (end - at)];
                let mut taken = 0;
                for (slot, &byte) in slots.iter_mut().zip(&code[at..end]) {
                    if !(32..=246).contains(&byte) {
                        break;
                    }
                    *slot = f32::from(i16::from(byte) - 139);
                    taken += 1;
                }
                if taken > 0 {
                    self.ops += taken as u32;
                    stack.len += taken;
                    at += taken;
                    continue;
                }
                self.count()?;
                stack.push(f32::from(i16::from(b0) - 139))?;
                at += 1;
                continue;
            }
            self.count()?;
            at += 1;
            match b0 {
                28 => {
                    let bytes = code.get(at..at + 2).ok_or(truncated)?;
                    at += 2;
                    stack.push(f32::from(i16::from_be_bytes([bytes[0], bytes[1]])))?;
                }
                247..=254 => {
                    let b1 = i32::from(*code.get(at).ok_or(truncated)?);
                    at += 1;
                    let magnitude = (i32::from(b0) - 247) % 4 * 256 + b1 + 108;
                    let value = if b0 < 251 { magnitude } else { -magnitude };
                    stack.push(value as f32)?;
                }
                255 => {
                    let bytes = code.get(at..at + 4).ok_or(truncated)?;
                    at += 4;
                    let value = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    stack.push(value as f32 / 65536.0)?;
                }
                1 | 18 => self.stems(stack, true),
                3 | 23 => self.stems(stack, false),
                19 | 20 => {
                    // Operands before a mask are an implied vstem.
                    if stack.len > 0 {
                        self.stems(stack, false);
                    }
                    self.width(stack, 0, true);
                    stack.clear();
                    let length = self.stems.div_ceil(8);
                    let mask = code
                        .get(at..at + length)
                        .ok_or(Error::Malformed("hintmask truncated"))?;
                    at += length;
                    if b0 == 19 && !self.in_seac && length <= MAX_STEMS / 8 {
                        let mut bytes = [0; MAX_STEMS / 8];
                        bytes[..length].copy_from_slice(mask);
                        let command = self.pen.len();
                        if let Some(hints) = self.hints.as_deref_mut() {
                            hints.masks.push((command, bytes));
                        }
                    }
                }
                21 => {
                    self.width(stack, 2, false);
                    let [dx, dy] = stack.top::<2>()?;
                    self.close();
                    self.move_by(dx, dy);
                    stack.clear();
                }
                22 | 4 => {
                    self.width(stack, 1, false);
                    let [d] = stack.top::<1>()?;
                    self.close();
                    if b0 == 22 {
                        self.move_by(d, 0.0)
                    } else {
                        self.move_by(0.0, d)
                    }
                    stack.clear();
                }
                5..=8 | 24..=27 | 30 | 31 => {
                    self.path(b0, stack.args());
                    stack.clear();
                }
                10 | 29 => {
                    let index = stack
                        .pop()
                        .ok_or(Error::Malformed("callsubr without an index"))?;
                    if depth + 1 > MAX_SUBR_DEPTH as usize {
                        return Err(Error::Limit("subroutine nesting"));
                    }
                    let subrs = if b0 == 10 {
                        self.local
                            .ok_or(Error::Malformed("callsubr without local subrs"))?
                            .0
                    } else {
                        self.source.cff.global_subrs
                    };
                    let number = i64::from(index as i32) + i64::from(bias(subrs.count));
                    let number =
                        u32::try_from(number).map_err(|_| Error::Malformed("subroutine number"))?;
                    let subr = subrs.get(self.source.data, number)?;
                    frames[depth] = (code, at);
                    depth += 1;
                    (code, at) = (subr, 0);
                }
                11 => {
                    if cff2 {
                        return Err(Error::Malformed("return in CFF2"));
                    }
                    if depth == 0 {
                        return Ok(());
                    }
                    depth -= 1;
                    (code, at) = frames[depth];
                }
                14 => {
                    if cff2 {
                        return Err(Error::Malformed("endchar in CFF2"));
                    }
                    // A width before endchar makes one or five operands.
                    if !self.width_done {
                        self.width_done = true;
                        if matches!(stack.len, 1 | 5) {
                            stack.remove_first();
                        }
                    }
                    if stack.len == 4 {
                        self.seac(stack)?;
                    }
                    stack.clear();
                    self.close();
                    return Ok(());
                }
                15 if cff2 => {
                    let [index] = stack.top::<1>()?;
                    self.vsindex = index.clamp(0.0, 65535.0) as u16;
                    stack.clear();
                }
                16 if cff2 => self.blend(stack)?,
                12 => {
                    let b1 = *code.get(at).ok_or(truncated)?;
                    at += 1;
                    // `dotsection` does nothing; in CFF it leaves its
                    // operands to the next operator, so a `seac` endchar
                    // after it composes, and in CFF2 it clears them, as in
                    // HarfBuzz. TN 5177 marks it as clearing the stack.
                    if b1 != 0 {
                        self.escape(b1, stack.args())?;
                        stack.clear();
                    } else if cff2 {
                        stack.clear();
                    }
                }
                _ => return Err(Error::Malformed("charstring operator")),
            }
        }
    }

    /// `seac`: the base glyph of Standard Encoding code `bchar`, then the
    /// accent of `achar` moved by (adx, ady), from the operands adx, ady,
    /// bchar, achar; a seac inside a seac fails, as in HarfBuzz. O(g + o)
    /// for the charset's g glyphs, which its two lookups may search, and
    /// the o operations of the two components.
    fn seac(&mut self, stack: &mut Stack) -> Result<()> {
        if self.in_seac {
            return Err(Error::Malformed("seac within seac"));
        }
        let [adx, ady, bchar, achar] = stack.top::<4>()?;
        // Each glyph lookup may scan the whole charset.
        self.charge(2 * u64::from(self.source.cff.charstrings.count))?;
        let code = |value: f32| -> Result<u16> {
            let sid = standard_sid(value.clamp(0.0, 255.0) as u8);
            let glyph = self.source.cff.glyph_of_sid(self.source.data, sid);
            match glyph {
                Some(glyph) if glyph != 0 => Ok(glyph),
                _ => Err(Error::Malformed("seac glyph")),
            }
        };
        let (base, accent) = (code(bchar)?, code(achar)?);
        stack.clear();
        self.close();
        let saved = (self.local, self.vsindex, self.width_done, self.stems);
        self.in_seac = true;
        for (glyph, offset) in [(base, [0.0, 0.0]), (accent, [adx, ady])] {
            self.select(glyph)?;
            self.point = [0.0, 0.0];
            self.width_done = false;
            self.stems = 0;
            self.pen.mapping.offset = offset;
            let code = self.source.cff.charstring(self.source.data, glyph)?;
            self.run(stack, code)?;
            stack.clear();
            self.close();
        }
        self.pen.mapping.offset = [0.0, 0.0];
        (self.local, self.vsindex, self.width_done, self.stems) = saved;
        self.in_seac = false;
        Ok(())
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::super::tables::cff::tests::{index, int};
    use super::super::super::tables::var::tests::store;
    use super::super::{Command, IDENTITY, MAX_WORK};
    use super::*;

    /// A name-keyed CFF of `charstrings` with global and local subrs.
    /// O(n).
    pub fn cff1(charstrings: &[Vec<u8>], global: &[Vec<u8>], local: &[Vec<u8>]) -> Vec<u8> {
        cff1_private(charstrings, global, local, &[])
    }

    /// [`cff1`] with the Private DICT entries `fields` before its `Subrs`.
    /// O(n).
    pub fn cff1_private(
        charstrings: &[Vec<u8>],
        global: &[Vec<u8>],
        local: &[Vec<u8>],
        fields: &[u8],
    ) -> Vec<u8> {
        let global = index(global);
        let charstrings = index(charstrings);
        let local = index(local);
        // Header, a one-name INDEX, a Top DICT INDEX of 17 bytes, and an
        // empty String INDEX come first.
        let at_charstrings = 4 + 6 + 22 + 2 + global.len();
        let private = [fields, &int(fields.len() as i32 + 6), &[19]].concat();
        let at_private = at_charstrings + charstrings.len();
        let top = [
            int(at_charstrings as i32),
            vec![17],
            int(private.len() as i32),
            int(at_private as i32),
            vec![18],
        ]
        .concat();
        assert_eq!(top.len(), 17);
        let mut out = vec![1, 0, 4, 1];
        out.extend(index(&[b"T".to_vec()]));
        out.extend(index(&[top]));
        out.extend(index(&[]));
        out.extend(global);
        out.extend(charstrings);
        out.extend(private);
        out.extend(local);
        out
    }

    /// A CFF2 of `charstrings` over one axis, whose store has one region
    /// peaking at 1. O(n).
    pub fn cff2(charstrings: &[Vec<u8>]) -> Vec<u8> {
        cff2_store(
            charstrings,
            &store(1, &[vec![(0, 16384, 16384)]], &[], false),
        )
    }

    /// A CFF2 of `charstrings` with the item variation store `variation`.
    /// O(n).
    fn cff2_store(charstrings: &[Vec<u8>], variation: &[u8]) -> Vec<u8> {
        let index2 = |objects: &[Vec<u8>]| {
            let mut out = (objects.len() as u32).to_be_bytes().to_vec();
            out.extend(&index(objects)[2..]);
            out
        };
        let charstrings = index2(charstrings);
        let at_charstrings = 5 + 19 + 4;
        let at_fd_array = at_charstrings + charstrings.len();
        let fd = [int(0), int(0), vec![18]].concat();
        let fd_array = index2(&[fd]);
        let at_store = at_fd_array + fd_array.len();
        let top = [
            int(at_charstrings as i32),
            vec![17],
            int(at_fd_array as i32),
            vec![12, 36],
            int(at_store as i32),
            vec![24],
        ]
        .concat();
        assert_eq!(top.len(), 19);
        let mut out = vec![2, 0, 5, 0, 19];
        out.extend(top);
        out.extend([0, 0, 0, 0]);
        out.extend(charstrings);
        out.extend(fd_array);
        out.extend((variation.len() as u16).to_be_bytes());
        out.extend(variation);
        out
    }

    /// A charstring number.
    fn n(value: i32) -> Vec<u8> {
        if (-107..=107).contains(&value) {
            vec![(value + 139) as u8]
        } else {
            let mut out = vec![28];
            out.extend((value as i16).to_be_bytes());
            out
        }
    }

    fn code(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.concat()
    }

    /// The commands of `glyph` and its hints, at region `scalars`.
    fn run(table: &[u8], cff2: bool, glyph: u16, scalars: &[f32]) -> Result<(Vec<Command>, Hints)> {
        load(table, cff2, glyph, scalars, MAX_WORK).0
    }

    /// [`run`] within `limit`, with the load's work, failed or not.
    fn load(
        table: &[u8],
        cff2: bool,
        glyph: u16,
        scalars: &[f32],
        limit: u64,
    ) -> (Result<(Vec<Command>, Hints)>, u64) {
        let cff = match Cff::parse(table, cff2) {
            Ok(cff) => cff,
            Err(error) => return (Err(error), 0),
        };
        let store = cff
            .variation_store(table)
            .map(|data| Store::new(data).unwrap());
        let source = Source {
            data: table,
            cff: &cff,
            store,
            scalars,
        };
        let mut out = Vec::new();
        let mut hints = Hints::default();
        let mut pen = Pen::new(&mut out, IDENTITY, 1000);
        let mut work = Work::new(limit);
        let loaded = outline(&source, glyph, &mut hints, &mut pen, &mut work);
        (loaded.map(|_| (out, hints)), work.spent)
    }

    /// The work of loading `glyph`, failed or not.
    fn work(table: &[u8], cff2: bool, glyph: u16) -> u64 {
        load(table, cff2, glyph, &[], MAX_WORK).1
    }

    #[test]
    fn draws_path_operators_after_the_width() {
        // Width 500, rmoveto (10, 20), rlineto (100, 0), hvcurveto, then an
        // hmoveto that closes the first contour, vlineto, endchar.
        let glyph = code(&[
            n(500),
            n(10),
            n(20),
            vec![21],
            n(100),
            n(0),
            vec![5],
            n(10),
            n(20),
            n(30),
            n(40),
            vec![31],
            n(50),
            vec![22],
            n(60),
            n(-70),
            vec![7],
            vec![14],
        ]);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (commands, _) = run(&table, false, 1, &[]).unwrap();
        // 12 operands and 6 operators.
        assert_eq!(work(&table, false, 1), 18);
        assert_eq!(
            commands,
            [
                Command::Move([10.0, 20.0]),
                Command::Line([110.0, 20.0]),
                Command::Cubic([120.0, 20.0], [140.0, 50.0], [140.0, 90.0]),
                Command::Close,
                Command::Move([190.0, 90.0]),
                Command::Line([190.0, 150.0]),
                Command::Line([120.0, 150.0]),
                Command::Close,
            ]
        );
    }

    #[test]
    fn calls_subroutines_with_their_bias_and_collects_hints() {
        // Local subr 0 (biased −107) draws a line and returns; global subr
        // 1 (−106) calls it.
        let local = vec![code(&[n(5), n(5), vec![5, 11]])];
        let global = vec![vec![11], code(&[n(-107), vec![10, 11]])];
        // hstem with a width and two stems, then hintmask with an implied
        // vstem: three stems, one mask byte.
        let glyph = code(&[
            n(400),
            n(10),
            n(20),
            n(5),
            n(-21),
            vec![18],
            n(30),
            n(40),
            vec![19],
            vec![0b1010_0000],
            n(0),
            n(0),
            vec![21],
            n(-106),
            vec![29],
            vec![14],
        ]);
        let table = cff1(&[vec![14], glyph], &global, &local);
        let (commands, hints) = run(&table, false, 1, &[]).unwrap();
        assert_eq!(commands[1], Command::Line([5.0, 5.0]));
        assert_eq!(hints.stems.len(), 3);
        assert_eq!(
            hints.stems[1],
            Stem {
                horizontal: true,
                position: 5.0,
                width: -21.0
            }
        );
        assert!(!hints.stems[2].horizontal);
        assert_eq!(
            hints.masks,
            [(0, [0b1010_0000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]
        );
        // Stems are clamped to the glyph's bounds: the first at y 10 lies
        // above the line's y of 5.
        assert_eq!(hints.stems[0].position, 5.0);
    }

    #[test]
    fn drops_hints_with_a_negative_width_other_than_an_edge() {
        let glyph = code(&[
            n(10),
            n(-5),
            vec![1],
            n(0),
            n(0),
            vec![21],
            n(5),
            n(5),
            vec![5, 14],
        ]);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (_, hints) = run(&table, false, 1, &[]).unwrap();
        assert!(hints.stems.is_empty());
    }

    #[test]
    fn keeps_edge_hints_and_drops_more_than_96_stems() {
        // TN 5177's figure 4: 121 −21 400 −20 hstem, a bottom edge at 100
        // and a top edge at 500.
        let draw = [n(0), n(0), vec![21], n(0), n(600), vec![5, 14]].concat();
        let glyph = code(&[n(121), n(-21), n(400), n(-20), vec![1], draw.clone()]);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (_, hints) = run(&table, false, 1, &[]).unwrap();
        let stems: Vec<_> = hints.stems.iter().map(|s| (s.position, s.width)).collect();
        assert_eq!(stems, [(121.0, -21.0), (500.0, -20.0)]);
        // 97 stems of 1 unit, 1 apart, in hstems of at most 24 stems.
        let mut glyph = Vec::new();
        let mut left = 97;
        while left > 0 {
            let count = left.min(24);
            for _ in 0..count {
                glyph.extend([n(1), n(1)].concat());
            }
            glyph.push(1);
            left -= count;
        }
        glyph.extend(draw);
        let table = cff1(&[vec![14], glyph], &[], &[]);
        let (_, hints) = run(&table, false, 1, &[]).unwrap();
        assert!(hints.stems.is_empty());
    }

    #[test]
    fn draws_flex_as_two_curves() {
        let flex = code(&[
            n(0),
            n(0),
            vec![21],
            n(1),
            n(2),
            n(3),
            n(4),
            n(5),
            n(6),
            n(7),
            n(8),
            n(9),
            n(10),
            n(11),
            n(12),
            n(50),
            vec![12, 35],
            n(1),
            n(2),
            n(3),
            n(4),
            n(5),
            n(6),
            n(7),
            vec![12, 34],
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(1),
            n(9),
            vec![12, 37],
            vec![14],
        ]);
        let table = cff1(&[vec![14], flex], &[], &[]);
        let (commands, _) = run(&table, false, 1, &[]).unwrap();
        assert_eq!(
            commands[1],
            Command::Cubic([1.0, 2.0], [4.0, 6.0], [9.0, 12.0])
        );
        assert_eq!(
            commands[2],
            Command::Cubic([16.0, 20.0], [25.0, 30.0], [36.0, 42.0])
        );
        // hflex from (36, 42): (1, 0), (2, 3), (4, 0); (5, 0), (6, −3), (7, 0).
        assert_eq!(
            commands[3],
            Command::Cubic([37.0, 42.0], [39.0, 45.0], [43.0, 45.0])
        );
        assert_eq!(
            commands[4],
            Command::Cubic([48.0, 45.0], [54.0, 42.0], [61.0, 42.0])
        );
        // flex1 with equal sums: the last point returns in x, takes d6 in y.
        let Command::Cubic(_, _, end) = commands[6] else {
            panic!()
        };
        assert_eq!(end, [61.0, 42.0 + 5.0 + 9.0]);
    }

    #[test]
    fn composes_seac_from_standard_encoding() {
        // 40 glyphs under the ISOAdobe charset, glyph i of SID i: 'A' is
        // code 65, SID 34; the grave accent, code 193, SID 124, is too far,
        // so the accent is 'B', SID 35.
        let mut charstrings = vec![vec![14]; 40];
        charstrings[34] = code(&[n(0), n(0), vec![21], n(10), n(0), vec![5, 14]]);
        charstrings[35] = code(&[n(0), n(0), vec![21], n(0), n(10), vec![5, 14]]);
        charstrings[1] = code(&[n(300), n(100), n(200), n(65), n(66), vec![14]]);
        let table = cff1(&charstrings, &[], &[]);
        let (commands, _) = run(&table, false, 1, &[]).unwrap();
        assert_eq!(
            commands,
            [
                Command::Move([0.0, 0.0]),
                Command::Line([10.0, 0.0]),
                Command::Close,
                Command::Move([100.0, 200.0]),
                Command::Line([100.0, 210.0]),
                Command::Close,
            ]
        );
        // 6 items, 7 in each component, and two searches of 40 entries.
        assert_eq!(work(&table, false, 1), 6 + 2 * 7 + 2 * 40);
        // dotsection keeps the operands for endchar, as in HarfBuzz; in
        // CFF2 it clears them, so a line after it takes only the operands
        // that follow.
        charstrings[2] = code(&[n(100), n(200), n(65), n(66), vec![12, 0, 14]]);
        let table = cff1(&charstrings, &[], &[]);
        let (dotted, _) = run(&table, false, 2, &[]).unwrap();
        assert_eq!(dotted, commands);
        let line = code(&[
            n(0),
            n(0),
            vec![21],
            n(100),
            n(0),
            vec![12, 0],
            n(0),
            n(100),
            vec![5],
        ]);
        let (cleared, _) = run(&cff2(&[vec![], line]), true, 1, &[]).unwrap();
        assert_eq!(cleared[1], Command::Line([0.0, 100.0]));
        // A seac naming a code no glyph has fails, its work counted.
        charstrings[1] = code(&[n(100), n(200), n(65), n(193), vec![14]]);
        let table = cff1(&charstrings, &[], &[]);
        assert!(run(&table, false, 1, &[]).is_err());
        assert_eq!(work(&table, false, 1), 4 + 1 + 2 * 40);
    }

    #[test]
    fn stops_at_the_nesting_stack_and_operation_limits() {
        // Global subr i calls subr i + 1, eleven deep.
        let subrs: Vec<Vec<u8>> = (0..12)
            .map(|i| code(&[n(i + 1 - 107), vec![29, 11]]))
            .collect();
        let glyph = code(&[n(-107), vec![29, 14]]);
        let table = cff1(&[vec![14], glyph], &subrs, &[]);
        assert_eq!(
            run(&table, false, 1, &[]).map(|_| ()),
            Err(Error::Limit("subroutine nesting"))
        );
        let deep = code(&[(0..49).flat_map(|_| n(1)).collect(), vec![14]]);
        let table = cff1(&[vec![14], deep], &[], &[]);
        assert_eq!(
            run(&table, false, 1, &[]).map(|_| ()),
            Err(Error::Limit("charstring operand stack"))
        );
        let long: Vec<u8> = (0..70_000)
            .flat_map(|_| [140, 140, 5])
            .chain([14])
            .collect();
        let table = cff1(&[vec![14], long], &[], &[]);
        assert_eq!(work(&table, false, 1), u64::from(MAX_OPS) + 1);
        assert_eq!(
            run(&table, false, 1, &[]).map(|_| ()),
            Err(Error::Limit("charstring operations"))
        );
    }

    #[test]
    fn blends_cff2_operands_at_the_instance() {
        // rmoveto (10 + 4s, 20 − 2s), rlineto (100, 0), for scalar s.
        let glyph = code(&[
            n(10),
            n(20),
            n(4),
            n(-2),
            n(2),
            vec![16],
            vec![21],
            n(100),
            n(0),
            vec![5],
        ]);
        let table = cff2(&[vec![], glyph]);
        let (commands, _) = run(&table, true, 1, &[0.5]).unwrap();
        assert_eq!(
            commands,
            [
                Command::Move([12.0, 19.0]),
                Command::Line([112.0, 19.0]),
                Command::Close
            ]
        );
        let (commands, _) = run(&table, true, 1, &[0.0]).unwrap();
        assert_eq!(commands[0], Command::Move([10.0, 20.0]));
        // 10 operators and operands, and the blend's 2 values and 2
        // deltas, which it charges before it reads them: a limit of 9
        // fails there, past its 6 operations.
        assert_eq!(load(&table, true, 1, &[0.5], u64::MAX).1, 10 + 4);
        assert!(load(&table, true, 1, &[0.5], 14).0.is_ok());
        let (failed, spent) = load(&table, true, 1, &[0.5], 13);
        assert_eq!(
            (failed.map(|_| ()), spent),
            (Err(Error::Limit("outline work")), 14)
        );
        assert_eq!(load(&table, true, 1, &[0.5], 9).1, 6 + 4);
        // CFF2 has no endchar.
        let table = cff2(&[vec![], vec![14]]);
        assert!(run(&table, true, 1, &[0.0]).is_err());
    }

    #[test]
    fn stops_blends_without_regions_at_the_work_limit() {
        // 512 operands, then `512 blend` over and over against item
        // variation data of no regions: each blend reads 512 operands and
        // leaves them, for two operations. Under MAX_OPS alone its
        // 131,584 operations would read 512 × 2¹⁶ operands.
        let variation = store(1, &[], &[], false);
        let mut glyph = code(&(0..512).map(|_| n(0)).collect::<Vec<_>>());
        for _ in 0..(1 << 16) {
            glyph.extend(n(512));
            glyph.push(16);
        }
        let table = cff2_store(&[vec![], glyph], &variation);
        let (failed, spent) = load(&table, true, 1, &[], MAX_WORK);
        assert_eq!(failed.map(|_| ()), Err(Error::Limit("outline work")));
        // Past the limit by the last blend's charge at most.
        assert!(spent > MAX_WORK && spent <= MAX_WORK + 512, "{spent}");
    }
}

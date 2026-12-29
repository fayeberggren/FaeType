//! Eight lanes in two vectors of four, for a level whose vectors are half as
//! wide as AVX2's.

use super::*;

#[cfg(target_arch = "aarch64")]
#[path = "neon.rs"]
mod level;
#[cfg(target_arch = "x86_64")]
#[path = "sse.rs"]
mod level;

use level as v;

/// The pixels of a vector of light, and of two of changes.
const HALF: usize = RUN / 2;

/// Every bit of as many as are asked for, and none of the others.
static OWN: [i16; 2 * HALF] = {
    let mut own = [0; 2 * HALF];
    let mut i = 0;
    while i < HALF {
        own[i] = -1;
        i += 1;
    }
    own
};

/// The level of four lanes that the architecture has: SSE4.2 or NEON.
#[derive(Clone, Copy)]
pub struct Four(());

/// Eight `f32`, made only with a [`Four`].
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct F([v::F; 2]);

/// Eight `i32`, made only with a [`Four`].
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct I([v::I; 2]);

/// Four `f32` in a single hardware vector, for spill-free vertical kernels.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct HalfF(v::F);

/// Four `i32` in a single hardware vector, for spill-free vertical kernels.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct HalfI(v::I);

/// Single-vector 4-lane context for [`Vertical`].
#[derive(Clone, Copy)]
struct FourHalf;

macro_rules! half_ops {
    ($type:ident: $($operator:ident $name:ident $f:ident;)*) => { $(
        impl $operator for $type {
            type Output = $type;
            #[inline(always)]
            fn $name(self, other: Self) -> Self {
                // SAFETY: only constructed inside a `Four` kernel.
                $type(unsafe { v::$f(self.0, other.0) })
            }
        }
    )* };
}
half_ops! { HalfF:
    Add add add_f;
    Sub sub sub_f;
    Mul mul mul_f;
    Div div div;
    BitAnd bitand and_f;
    BitOr bitor or_f;
    BitXor bitxor xor_f;
}
half_ops! { HalfI:
    Add add add;
    Sub sub sub;
    Mul mul mul;
    BitAnd bitand and;
    BitOr bitor or;
}

impl Number for HalfI {
    type Test = HalfI;

    #[inline(always)]
    fn all(self, value: i32) -> HalfI {
        // SAFETY: only constructed inside a `Four` kernel.
        HalfI(unsafe { v::all(value) })
    }
    #[inline(always)]
    fn min(self, other: HalfI) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::min(self.0, other.0) })
    }
    #[inline(always)]
    fn max(self, other: HalfI) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::max(self.0, other.0) })
    }
    #[inline(always)]
    fn up<const N: i32>(self) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::up::<N>(self.0) })
    }
    #[inline(always)]
    fn down<const N: i32>(self) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::down::<N>(self.0) })
    }
    #[inline(always)]
    fn over(self, other: HalfI) -> HalfI {
        // SAFETY: as above.
        unsafe {
            let a = v::min(self.0, v::all(1 << 24));
            HalfI(v::cut(v::div(v::floats(a), v::floats(other.0))))
        }
    }
    #[inline(always)]
    fn above(self, other: HalfI) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::above(self.0, other.0) })
    }
    #[inline(always)]
    fn or(self, other: HalfI, mask: HalfI) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::choose(self.0, other.0, mask.0) })
    }
}

impl VertInts for HalfI {}

impl VertFloats for HalfF {
    type I = HalfI;

    #[inline(always)]
    fn min(self, other: HalfF) -> HalfF {
        // SAFETY: only constructed inside a `Four` kernel.
        HalfF(unsafe { v::min_f(self.0, other.0) })
    }
    #[inline(always)]
    fn max(self, other: HalfF) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::max_f(self.0, other.0) })
    }
    #[inline(always)]
    fn near(self) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::near(self.0) })
    }
    #[inline(always)]
    fn sqrt(self) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::sqrt(self.0) })
    }
    #[inline(always)]
    fn less(self, other: HalfF) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::less(self.0, other.0) })
    }
    #[inline(always)]
    fn at_most(self, other: HalfF) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::at_most(self.0, other.0) })
    }
    #[inline(always)]
    fn equal(self, other: HalfF) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::equal_f(self.0, other.0) })
    }
    #[inline(always)]
    fn or(self, other: HalfF, mask: HalfF) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe {
            v::same(v::choose(
                v::bits_of(self.0),
                v::bits_of(other.0),
                v::bits_of(mask.0),
            ))
        })
    }
    #[inline(always)]
    fn without(self, mask: HalfF) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::without_f(self.0, mask.0) })
    }
    #[inline(always)]
    fn signs(self) -> u32 {
        // SAFETY: as above.
        unsafe { v::signs(v::bits_of(self.0)) }
    }
    #[inline(always)]
    fn whole(self) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::whole(self.0) })
    }
    #[inline(always)]
    fn bits(self) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::bits_of(self.0) })
    }
}

impl Vertical for FourHalf {
    type F = HalfF;
    type I = HalfI;

    #[inline(always)]
    fn all(self, value: f32) -> HalfF {
        // SAFETY: only constructed inside a `Four` kernel.
        HalfF(unsafe { v::all_f(value) })
    }
    #[inline(always)]
    fn wholes(self, value: i32) -> HalfI {
        // SAFETY: as above.
        HalfI(unsafe { v::all(value) })
    }
    #[inline(always)]
    fn floats(self, values: HalfI) -> HalfF {
        // SAFETY: as above.
        HalfF(unsafe { v::floats(values.0) })
    }
}

impl Four {
    /// # Safety
    ///
    /// The CPU has the level and what it implies.
    pub unsafe fn new() -> Four {
        Four(())
    }
}

/// The two vectors that a function gives for those of each argument.
macro_rules! two {
    ($f:expr, $($arg:expr),*) => {
        // SAFETY: a value of either type proves that the CPU has the level.
        unsafe { [$f($($arg.0[0]),*), $f($($arg.0[1]),*)] }
    };
}
/// Methods of one value.
macro_rules! one {
    ($to:ident: $($name:ident $f:ident;)*) => { $(
        #[inline(always)]
        fn $name(self) -> $to {
            $to(two!(v::$f, self))
        }
    )* };
}
/// Methods of two values.
macro_rules! both {
    ($type:ident: $($name:ident $f:ident;)*) => { $(
        #[inline(always)]
        fn $name(self, other: Self) -> Self {
            $type(two!(v::$f, self, other))
        }
    )* };
}
/// Operators of two values.
macro_rules! operators {
    ($type:ident: $($operator:ident $name:ident $f:ident;)*) => { $(
        impl $operator for $type {
            type Output = $type;
            both! { $type: $name $f; }
        }
    )* };
}
operators! { F:
    Add add add_f;
    Sub sub sub_f;
    Mul mul mul_f;
    Div div div;
    BitAnd bitand and_f;
    BitOr bitor or_f;
    BitXor bitxor xor_f;
}
operators! { I:
    Add add add;
    Sub sub sub;
    Mul mul mul;
    BitAnd bitand and;
    BitOr bitor or;
    BitXor bitxor xor;
}

impl VertFloats for F {
    type I = I;

    both! { F:
        min min_f;
        max max_f;
        less less;
        at_most at_most;
        equal equal_f;
        without without_f;
    }
    one! { F: near near; sqrt sqrt; }
    one! { I: whole whole; bits bits_of; }
    #[inline(always)]
    fn or(self, other: F, mask: F) -> F {
        F(two!(v::same, self.bits().or(other.bits(), mask.bits())))
    }
    #[inline(always)]
    fn signs(self) -> u32 {
        self.bits().signs()
    }
}

impl Floats for F {
    one! { F: floor floor; ceil ceil; }
    #[inline(always)]
    fn then(self, next: F) -> F {
        let ([a, b], [c, _]) = (self.bits().0, next.bits().0);
        // SAFETY: as in `two`.
        let next = I(unsafe { [v::then(a, b), v::then(b, c)] });
        F(two!(v::same, next))
    }
    #[inline(always)]
    fn prev(self, before: F) -> F {
        let ([a, b], [_, prev]) = (self.bits().0, before.bits().0);
        // SAFETY: as in `two`.
        let out = I(unsafe { [v::prev(prev, a), v::prev(a, b)] });
        F(two!(v::same, out))
    }
    #[inline(always)]
    fn pick(self, lanes: I) -> F {
        F(two!(v::same, self.bits().pick(lanes)))
    }
    #[inline(always)]
    fn array(self) -> [f32; 8] {
        // SAFETY: two vectors and an array are 32 bytes of any value.
        unsafe { std::mem::transmute(self.0) }
    }
}

impl Number for I {
    type Test = I;

    both! { I: min min; max max; above above; }
    #[inline(always)]
    fn over(self, other: I) -> I {
        // The quotient lies at least 1 / b below the next whole number, and
        // rounding to 24 bits moves it by less.
        let quotient = F(two!(v::floats, self.min(self.all(1 << 24)))) / F(two!(v::floats, other));
        I(two!(v::cut, quotient))
    }
    #[inline(always)]
    fn all(self, value: i32) -> I {
        // SAFETY: as in `two`.
        I([unsafe { v::all(value) }; 2])
    }
    #[inline(always)]
    fn up<const N: i32>(self) -> I {
        I(two!(v::up::<N>, self))
    }
    #[inline(always)]
    fn down<const N: i32>(self) -> I {
        I(two!(v::down::<N>, self))
    }
    #[inline(always)]
    fn or(self, other: I, mask: I) -> I {
        I(two!(v::choose, self, other, mask))
    }
}

impl Bits for I {
    both! { I: up_by up_by; }
    #[inline(always)]
    fn every(self, test: I) -> I {
        test
    }
}

impl Ints for I {
    both! { I: equal equal; without without; }
    #[inline(always)]
    fn pick(self, lanes: I) -> I {
        // SAFETY: as in `two`.
        I(unsafe { [v::pick(self.0, lanes.0[0]), v::pick(self.0, lanes.0[1])] })
    }
    #[inline(always)]
    fn signs(self) -> u32 {
        let [low, high] = two!(v::signs, self);
        low | high << 4
    }
    #[inline(always)]
    fn array(self) -> [i32; 8] {
        // SAFETY: two vectors and an array are 32 bytes of any value.
        unsafe { std::mem::transmute(self.0) }
    }
}

/// Eight rows of eight as columns.
///
/// # Safety
///
/// The CPU has the level, and the rows can be read.
#[inline(always)]
unsafe fn columns_of(rows: [*const i32; 8]) -> [F; 8] {
    // SAFETY: the caller's; the halves of a row are four values each.
    unsafe {
        let four = |row: usize, from: usize| {
            let load = |row: usize| v::same(v::load(rows[row].add(from)));
            v::turned([load(row), load(row + 1), load(row + 2), load(row + 3)])
        };
        let ([a, b, c, d], [e, f, g, h]) = (four(0, 0), four(4, 0));
        let ([i, j, k, l], [m, n, o, p]) = (four(0, 4), four(4, 4));
        [
            F([a, e]),
            F([b, f]),
            F([c, g]),
            F([d, h]),
            F([i, m]),
            F([j, n]),
            F([k, o]),
            F([l, p]),
        ]
    }
}

/// [`Lanes::light`] of 16 pixels, from the `last` sum before them, the light of that,
/// and the greatest magnitudes so far on.
///
/// # Safety
///
/// The CPU has the level.
#[inline(always)]
unsafe fn half<const EVEN_ODD: bool, const KEEP: bool>(
    [sum, light, most]: &mut [v::I; 3],
    image: &mut [i16; HALF],
    out: &mut [u8; HALF],
) {
    let (image, out) = (image.as_mut_ptr().cast::<i32>(), out.as_mut_ptr().cast());
    // SAFETY: the caller's; those are two vectors of changes and one of light.
    unsafe {
        let changes = [v::load(image), v::load(image.add(4))];
        if v::is_zero(v::or(changes[0], changes[1])) {
            if KEEP {
                v::store(image, *sum);
                v::store(image.add(4), *sum);
            }
            v::store(out, *light);
            return;
        }
        let first = v::add16(v::sums16(changes[0]), *sum);
        let second = v::add16(v::sums16(changes[1]), v::last16(first));
        *sum = v::last16(second);
        let left = |sums: v::I| if KEEP { sums } else { v::all(0) };
        v::store(image, left(first));
        v::store(image.add(4), left(second));
        // [`shade`], 255 for all that is more.
        let mut shade = |sums: v::I| {
            let sums = if EVEN_ODD {
                let two = 2 * ONE as i16;
                let part = v::and(sums, v::all16(two - 1));
                v::min16(part, v::sub16(v::all16(two), part))
            } else {
                let sums = v::abs16(sums);
                *most = v::max16(*most, sums);
                sums
            };
            v::share16(sums, v::all16(255 * 32))
        };
        let some = v::pack16(shade(first), shade(second));
        v::store(out, some);
        *light = v::last8(some);
    }
}

impl Vertical for Four {
    type F = F;
    type I = I;

    #[inline(always)]
    fn all(self, value: f32) -> F {
        // SAFETY: `self` proves that the CPU has the level.
        F([unsafe { v::all_f(value) }; 2])
    }
    #[inline(always)]
    fn wholes(self, value: i32) -> I {
        // SAFETY: as above.
        I([unsafe { v::all(value) }; 2])
    }
    #[inline(always)]
    fn floats(self, values: I) -> F {
        F(two!(v::floats, values))
    }
}

impl Lanes for Four {
    type Perm = [v::Perm; 2];

    #[inline(always)]
    fn apart<R>(self, f: impl FnOnce() -> R) -> R {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.2"))]
        #[inline(never)]
        fn call<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        // SAFETY: `self` proves that the CPU has the level.
        unsafe { call(f) }
    }
    #[inline(always)]
    fn first(self, some: u32) -> I {
        // SAFETY: as above; a row of the table is 8 bytes.
        I(unsafe { v::first(FIRST[some as usize % 256].as_ptr()) })
    }
    #[inline(always)]
    fn perm(self, lanes: I) -> [v::Perm; 2] {
        two!(v::perm, lanes)
    }
    #[inline(always)]
    fn pick_f(self, v: F, perm: [v::Perm; 2]) -> F {
        self.same(self.pick_i(v.bits(), perm))
    }
    #[inline(always)]
    fn pick_i(self, v: I, perm: [v::Perm; 2]) -> I {
        // SAFETY: as above.
        I(unsafe { [v::pick_with(v.0, perm[0]), v::pick_with(v.0, perm[1])] })
    }
    #[inline(always)]
    fn deinterleave(self, lo: &[f32; 8], hi: &[f32; 8]) -> [F; 2] {
        let (a, b) = (self.load(lo), self.load(hi));
        // SAFETY: as above.
        unsafe {
            let [x0, y0] = v::deinterleave(a.0[0], a.0[1]);
            let [x1, y1] = v::deinterleave(b.0[0], b.0[1]);
            [F([x0, x1]), F([y0, y1])]
        }
    }
    #[inline(always)]
    fn load(self, values: &[f32; 8]) -> F {
        let from = values.as_ptr().cast();
        // SAFETY: as above, of eight values, 32 bits each.
        self.same(I(unsafe { [v::load(from), v::load(from.add(4))] }))
    }
    #[inline(always)]
    fn load_wholes(self, values: &[i32; 8]) -> I {
        let from = values.as_ptr();
        // SAFETY: as above.
        I(unsafe { [v::load(from), v::load(from.add(4))] })
    }
    #[inline(always)]
    fn columns(self, rows: [&[f32; 8]; 8]) -> [F; 8] {
        // SAFETY: as above, of rows that are there.
        unsafe { columns_of(map(rows, |row| row.as_ptr().cast())) }
    }
    #[inline(always)]
    fn whole_columns(self, rows: [&[i32; 8]; 8]) -> [I; 8] {
        // SAFETY: as above.
        map(
            unsafe { columns_of(map(rows, |row| row.as_ptr())) },
            F::bits,
        )
    }
    #[inline(always)]
    fn rows(self, columns: [F; 8]) -> [[f32; 8]; 8] {
        // SAFETY: as above; the columns are eight rows of 32 bytes of any value.
        unsafe {
            let ptrs = make(|i| std::ptr::from_ref(&columns[i]).cast());
            let rows = columns_of(ptrs);
            std::mem::transmute(rows)
        }
    }
    #[inline(always)]
    fn whole_rows(self, columns: [I; 8]) -> [[i32; 8]; 8] {
        let rows = self.rows(map(columns, |v| self.same(v)));
        // SAFETY: both are 32 bits of any value.
        unsafe { std::mem::transmute(rows) }
    }
    #[inline(always)]
    fn narrow(self, [a, b, c, d]: [I; 4]) -> [[u8; 8]; 4] {
        // SAFETY: as above; two vectors and four rows are 32 bytes of any value.
        unsafe {
            let half = |v: I| v::pack32(v.0[0], v.0[1]);
            std::mem::transmute([v::pack16(half(a), half(b)), v::pack16(half(c), half(d))])
        }
    }
    #[inline(always)]
    fn near(self, rows: &[u8], n: usize, mut found: impl FnMut(usize, usize, u32)) {
        let long = rows.len() / 4;
        assert!(long >= n + n / 2 + 32);
        let base = rows.as_ptr();
        for from in (0..n).step_by(16) {
            let some = u32::MAX >> 32_usize.saturating_sub(n - from);
            // SAFETY: as above; `from` is below n and `far` at most n / 2, so 16 bytes
            // from both together on are in a row.
            unsafe {
                let own0 = v::load(base.add(from).cast());
                let own1 = v::load(base.add(long + from).cast());
                let own2 = v::load(base.add(2 * long + from).cast());
                let own3 = v::load(base.add(3 * long + from).cast());
                for far in 2..=n / 2 {
                    let at = from + far;
                    let s0 = v::add8(own2, v::load(base.add(at).cast()));
                    let s1 = v::add8(own3, v::load(base.add(long + at).cast()));
                    let s2 = v::add8(own0, v::load(base.add(2 * long + at).cast()));
                    let s3 = v::add8(own1, v::load(base.add(3 * long + at).cast()));
                    let near = v::below_255(v::max8(v::max8(s0, s1), v::max8(s2, s3))) & some;
                    if near != 0 {
                        found(from, far, near);
                    }
                }
            }
        }
    }
    #[inline(always)]
    fn same(self, values: I) -> F {
        F(two!(v::same, values))
    }
    #[inline(always)]
    fn change(self, image: &mut [i16], places: I, [a, b, c]: [I; 3]) {
        let last = (image.len() - PAST) as i32;
        let places = I(two!(v::min_places, places, self.wholes(last))).array();
        let (two, third) = (I(two!(v::both, a, b)), c & self.wholes(0xffff));
        let (low, high) = (two!(v::zip_low, two, third), two!(v::zip_high, two, third));
        // SAFETY: as above; a place is at most `last`, from which `PAST` changes, 8
        // bytes of any value, are in the image, and as many are read from what holds 8
        // for each lane.
        unsafe {
            let changes: [[i16; 4]; 8] = std::mem::transmute([low[0], high[0], low[1], high[1]]);
            let image = image.as_mut_ptr();
            for (place, change) in places.into_iter().zip(&changes) {
                v::add_four(image.add(place as u32 as usize), change.as_ptr());
            }
        }
    }
    #[inline(always)]
    fn change_some(self, image: &mut [i16], places: I, [a, b]: [I; 2], some: u32) {
        let last = (image.len() - PAST) as i32;
        let places = I(two!(v::min_places, places, self.wholes(last))).array();
        let changes = I(two!(v::both, a, b)).array();
        for i in bits(some) {
            // SAFETY: as above, of two changes, the halves of a number.
            unsafe {
                v::add_two(
                    image.as_mut_ptr().add(places[i] as u32 as usize),
                    changes[i],
                );
            }
        }
    }
    #[inline(always)]
    fn change_row(self, image: &mut [i16], base: usize, [a, b]: [I; 2]) {
        assert!(base + 9 <= image.len());
        // SAFETY: as above, and `base + 9 <= image.len()`.
        unsafe {
            let a16 = v::pack32(a.0[0], a.0[1]);
            let b16 = v::pack32(b.0[0], b.0[1]);
            let delta = v::add16(a16, v::shl16_1(b16));
            let ptr = image.as_mut_ptr().add(base).cast::<i32>();
            v::store(ptr, v::add16(v::load(ptr), delta));
            let tail = v::extract_last16(b16);
            *image.get_unchecked_mut(base + 8) = image.get_unchecked(base + 8).wrapping_add(tail);
        }
    }
    #[inline(always)]
    fn eval_step(self, p: &[I; 8], line: I, bounds: [I; 2], some: u8) -> Step<I> {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.2"))]
        #[inline(never)]
        unsafe fn half<const H: usize>(p: &[I; 8], line: HalfI, bounds: [HalfI; 2]) -> Step<HalfI> {
            let ph = make(|k| HalfI(p[k].0[H]));
            let zero = HalfI(v::all(0));
            step_with(
                &ph,
                line,
                bounds,
                #[inline(always)]
                |low, high, next, bend| {
                    // SAFETY: only constructed inside a `Four` kernel.
                    if unsafe { v::signs((high[0].max(high[1]) - next).above(zero).0) } == 0 {
                        return zero;
                    }
                    Step::past_of(low, high, next, bend)
                },
            )
        }
        // SAFETY: `self` proves that the CPU has the level.
        unsafe {
            let lo = half::<0>(
                p,
                HalfI(line.0[0]),
                [HalfI(bounds[0].0[0]), HalfI(bounds[1].0[0])],
            );
            let hi = if some & 0xf0 != 0 {
                half::<1>(
                    p,
                    HalfI(line.0[1]),
                    [HalfI(bounds[0].0[1]), HalfI(bounds[1].0[1])],
                )
            } else {
                Step::empty(HalfI(bounds[0].0[1]))
            };
            Step::join(lo, hi, |a, b| I([a.0, b.0]))
        }
    }
    #[inline(always)]
    fn eval_from_ends(self, ends: [I; 2], across: [I; 3], sag: I, sign: I) -> Step<I> {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.2"))]
        #[inline(never)]
        unsafe fn half(
            ends: [HalfI; 2],
            across: [HalfI; 3],
            sag: HalfI,
            sign: HalfI,
        ) -> Step<HalfI> {
            let (zero, one) = (HalfI(v::all(0)), HalfI(v::all(1)));
            Step::from_ends(
                ends,
                across,
                sag,
                sign,
                #[inline(always)]
                |low, high, next, bend| {
                    // SAFETY: only constructed inside a `Four` kernel.
                    if unsafe { v::signs((high[0].max(high[1]) - next).above(zero).0) } == 0 {
                        return zero;
                    }
                    let over0 = (high[0] - next).max(zero);
                    let wide0 = (high[0] - low[0]).max(one);
                    let sum0 = (over0 + (low[0] - next).max(zero) - bend).max(zero);
                    let over1 = (high[1] - next).max(zero);
                    let wide1 = (high[1] - low[1]).max(one);
                    let sum1 = (over1 + (low[1] - next).max(zero) - bend).max(zero);
                    (over0.min(wide0) * sum0).over(wide0) + (over1.min(wide1) * sum1).over(wide1)
                },
            )
        }
        // SAFETY: `self` proves that the CPU has the level.
        unsafe {
            let lo = half(
                [HalfI(ends[0].0[0]), HalfI(ends[1].0[0])],
                [
                    HalfI(across[0].0[0]),
                    HalfI(across[1].0[0]),
                    HalfI(across[2].0[0]),
                ],
                HalfI(sag.0[0]),
                HalfI(sign.0[0]),
            );
            let hi = half(
                [HalfI(ends[0].0[1]), HalfI(ends[1].0[1])],
                [
                    HalfI(across[0].0[1]),
                    HalfI(across[1].0[1]),
                    HalfI(across[2].0[1]),
                ],
                HalfI(sag.0[1]),
                HalfI(sign.0[1]),
            );
            Step::join(lo, hi, |a, b| I([a.0, b.0]))
        }
    }
    #[inline(always)]
    fn eval_numbers(self, along: [I; 2], across: [I; 2], slopes: [F; 2], some: u8) -> [I; 4] {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.2"))]
        #[inline(never)]
        unsafe fn half(along: [HalfI; 2], across: [HalfI; 2], slopes: [HalfF; 2]) -> [HalfI; 4] {
            numbers(FourHalf, along, across, slopes)
        }
        // SAFETY: `self` proves that the CPU has the level.
        unsafe {
            let lo = half(
                [HalfI(along[0].0[0]), HalfI(along[1].0[0])],
                [HalfI(across[0].0[0]), HalfI(across[1].0[0])],
                [HalfF(slopes[0].0[0]), HalfF(slopes[1].0[0])],
            );
            let hi = if some & 0xf0 != 0 {
                half(
                    [HalfI(along[0].0[1]), HalfI(along[1].0[1])],
                    [HalfI(across[0].0[1]), HalfI(across[1].0[1])],
                    [HalfF(slopes[0].0[1]), HalfF(slopes[1].0[1])],
                )
            } else {
                lo
            };
            [
                I([lo[0].0, hi[0].0]),
                I([lo[1].0, hi[1].0]),
                I([lo[2].0, hi[2].0]),
                I([lo[3].0, hi[3].0]),
            ]
        }
    }
    #[inline(always)]
    fn eval_piece(self, curve: &[F; 8], last: F, some: u8) -> ([F; 6], I, F) {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.2"))]
        #[inline(never)]
        unsafe fn half<const H: usize>(curve: &[F; 8], last: HalfF) -> ([HalfF; 6], HalfI, HalfF) {
            let c = make(|k| HalfF(curve[k].0[H]));
            piece(FourHalf, c, last)
        }
        // SAFETY: `self` proves that the CPU has the level.
        unsafe {
            let (p0, n0, d0) = half::<0>(curve, HalfF(last.0[0]));
            let (p1, n1, d1) = if some & 0xf0 != 0 {
                half::<1>(curve, HalfF(last.0[1]))
            } else {
                (p0, n0, d0)
            };
            (
                make(|k| F([p0[k].0, p1[k].0])),
                I([n0.0, n1.0]),
                F([d0.0, d1.0]),
            )
        }
    }
    #[inline(always)]
    fn eval_halve(self, curve: &[F; 8], chords: F, within: &[F; 4], count: u8) -> [[F; 8]; 2] {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.2"))]
        #[inline(never)]
        unsafe fn half<const H: usize>(
            curve: &[F; 8],
            chords: HalfF,
            within: &[F; 4],
        ) -> [[HalfF; 8]; 2] {
            let c = make(|k| HalfF(curve[k].0[H]));
            let w = make(|k| HalfF(within[k].0[H]));
            halve(FourHalf, c, chords, &w)
        }
        // SAFETY: `self` proves that the CPU has the level.
        unsafe {
            let [a0, b0] = half::<0>(curve, HalfF(chords.0[0]), within);
            let [a1, b1] = if count > 4 {
                half::<1>(curve, HalfF(chords.0[1]), within)
            } else {
                [a0, b0]
            };
            [
                make(|k| F([a0[k].0, a1[k].0])),
                make(|k| F([b0[k].0, b1[k].0])),
            ]
        }
    }
    #[inline(always)]
    fn light<const EVEN_ODD: bool, const KEEP: bool>(
        self,
        image: &mut [[i16; RUN]],
        out: &mut [u8],
    ) -> u16 {
        // The last sum, its light, and the greatest magnitudes.
        let mut last = [self.wholes(0).0[0]; 3];
        let (images, _) = image.as_flattened_mut().as_chunks_mut::<HALF>();
        let (out, rest) = out.as_chunks_mut();
        let (whole, more) = images.split_at_mut(out.len());
        for (image, out) in whole.iter_mut().zip(out) {
            // SAFETY: as above, here and below.
            unsafe { half::<EVEN_ODD, KEEP>(&mut last, image, out) };
        }
        if let ([image, ..], false) = (more, rest.is_empty()) {
            let mut out = [0; HALF];
            // What is past the last pixel is no sum.
            let pixels = &OWN[HALF - rest.len()..][..HALF];
            // SAFETY: as above; all are 32 bytes of any value.
            unsafe {
                let img = image.as_mut_ptr().cast::<i32>();
                let pix = pixels.as_ptr().cast::<i32>();
                v::store(img, v::and(v::load(img), v::load(pix)));
                v::store(img.add(4), v::and(v::load(img.add(4)), v::load(pix.add(4))));
                half::<EVEN_ODD, KEEP>(&mut last, image, &mut out);
                let n = rest.len();
                let (dst, src) = (rest.as_mut_ptr(), out.as_ptr());
                let mut i = 0;
                if n >= 8 {
                    dst.cast::<u64>()
                        .write_unaligned(src.cast::<u64>().read_unaligned());
                    i = 8;
                }
                if n - i >= 4 {
                    dst.add(i)
                        .cast::<u32>()
                        .write_unaligned(src.add(i).cast::<u32>().read_unaligned());
                    i += 4;
                }
                while i < n {
                    *dst.add(i) = *src.add(i);
                    i += 1;
                }
            }
        }
        if EVEN_ODD {
            return 0;
        }
        // SAFETY: as above.
        unsafe { v::most16(last[2]) }
    }
}

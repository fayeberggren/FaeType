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

impl Floats for F {
    type I = I;

    both! { F:
        min min_f;
        max max_f;
        less less;
        at_most at_most;
        equal equal_f;
        without without_f;
    }
    one! { F: floor floor; ceil ceil; near near; sqrt sqrt; }
    one! { I: whole whole; bits bits_of; }
    #[inline(always)]
    fn or(self, other: F, mask: F) -> F {
        F(two!(v::same, self.bits().or(other.bits(), mask.bits())))
    }
    #[inline(always)]
    fn then(self, next: F) -> F {
        let ([a, b], [c, _]) = (self.bits().0, next.bits().0);
        // SAFETY: as in `two`.
        let next = I(unsafe { [v::then(a, b), v::then(b, c)] });
        F(two!(v::same, next))
    }
    #[inline(always)]
    fn pick(self, lanes: I) -> F {
        F(two!(v::same, self.bits().pick(lanes)))
    }
    #[inline(always)]
    fn signs(self) -> u32 {
        self.bits().signs()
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

impl Lanes for Four {
    type F = F;
    type I = I;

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
    fn all(self, value: f32) -> F {
        // SAFETY: as above, here and below.
        F([unsafe { v::all_f(value) }; 2])
    }
    #[inline(always)]
    fn wholes(self, value: i32) -> I {
        // SAFETY: as above.
        I([unsafe { v::all(value) }; 2])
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
        unsafe { columns_of(rows.map(|row| row.as_ptr().cast())) }
    }
    #[inline(always)]
    fn whole_columns(self, rows: [&[i32; 8]; 8]) -> [I; 8] {
        // SAFETY: as above.
        unsafe { columns_of(rows.map(|row| row.as_ptr())) }.map(F::bits)
    }
    #[inline(always)]
    fn rows(self, columns: [F; 8]) -> [[f32; 8]; 8] {
        // SAFETY: as above; the columns are eight rows of 32 bytes of any value.
        unsafe {
            let rows = columns_of(columns.each_ref().map(|v| std::ptr::from_ref(v).cast()));
            std::mem::transmute(rows)
        }
    }
    #[inline(always)]
    fn whole_rows(self, columns: [I; 8]) -> [[i32; 8]; 8] {
        let rows = self.rows(columns.map(|v| self.same(v)));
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
        // SAFETY: as above, of 16 bytes in a row wherever this is called.
        let load =
            |row: usize, i: usize| unsafe { v::load(rows.as_ptr().add(row * long + i).cast()) };
        for from in (0..n).step_by(16) {
            let some = u32::MAX >> 32_usize.saturating_sub(n - from);
            let own = [load(0, from), load(1, from), load(2, from), load(3, from)];
            for far in 2..=n / 2 {
                // SAFETY: as above; `from` is below n and `far` at most n / 2, so 16 bytes
                // from both together on are in a row.
                let near = unsafe {
                    let sum = |row: usize| v::add8(own[(row + 2) % 4], load(row, from + far));
                    v::below_255(v::max8(v::max8(sum(0), sum(1)), v::max8(sum(2), sum(3))))
                } & some;
                if near != 0 {
                    found(from, far, near);
                }
            }
        }
    }
    #[inline(always)]
    fn floats(self, values: I) -> F {
        F(two!(v::floats, values))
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
                let pixels = image.as_mut_ptr().add(places[i] as u32 as usize);
                let [a, b]: [i16; 2] = std::mem::transmute(changes[i]);
                *pixels = (*pixels).wrapping_add(a);
                *pixels.add(1) = (*pixels.add(1)).wrapping_add(b);
            }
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
            // What is past the last pixel is no sum.
            image[rest.len()..].fill(0);
            let mut out = [0; HALF];
            // SAFETY: as above.
            unsafe { half::<EVEN_ODD, KEEP>(&mut last, image, &mut out) };
            rest.copy_from_slice(&out[..rest.len()]);
        }
        if EVEN_ODD {
            return 0;
        }
        // SAFETY: as above.
        unsafe { v::most16(last[2]) }
    }
}

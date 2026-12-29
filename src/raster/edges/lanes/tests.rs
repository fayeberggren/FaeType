//! Every level against the scalar one.

use super::super::at_level;
use super::*;
use crate::shader::interpret::Random;
use crate::simd::Kernel;

/// Eight numbers of any kind, many of them at the ends of what there is.
fn some(random: &mut Random) -> [f32; 8] {
    const ODD: [f32; 12] = [
        0.0,
        -0.0,
        0.5,
        1.5,
        -2.5,
        8_388_609.0,
        1e30,
        1e-42,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    std::array::from_fn(|_| match random.below(3) {
        0 => ODD[random.below(12) as usize],
        1 => random.below(2_000) as f32 / 64.0 - 10.0,
        _ => f32::from_bits(random.next() as u32),
    })
}

fn wholes(random: &mut Random) -> [i32; 8] {
    std::array::from_fn(|_| match random.below(4) {
        0 => [0, 1, -1, i32::MAX, i32::MIN][random.below(5) as usize],
        1 => random.below(600) as i32 - 300,
        _ => random.next() as i32,
    })
}

/// The bits of numbers, all that are none alike.
fn bits_of(values: [f32; 8]) -> [i32; 8] {
    values.map(|v| if v.is_nan() { -1 } else { v.to_bits() as i32 })
}

/// What a level makes of numbers, by each of its operations.
#[inline(always)]
fn all<L: Lanes>(l: L, [a, b, c]: [[f32; 8]; 3], [i, j, k]: [[i32; 8]; 3]) -> Vec<[i32; 8]> {
    let mut out = Vec::new();
    let ([p, q, r], [m, n, o]) = (
        [l.load(&a), l.load(&b), l.load(&c)],
        [l.load_wholes(&i), l.load_wholes(&j), l.load_wholes(&k)],
    );
    let mask = q.less(r);
    out.extend([p + q, p - q, p * q, p / q, p.sqrt()].map(|v| bits_of(v.array())));
    out.extend([p.floor(), p.ceil(), p.near(), p.min(q), p.max(q)].map(|v| bits_of(v.array())));
    let perm_m = l.perm(m & l.wholes(7));
    let [dx, dy] = l.deinterleave(&a, &b);
    let bits = [
        p & q,
        p | q,
        p ^ q,
        p.without(q),
        p.or(q, mask),
        p.then(q),
        p.prev(q),
        dx,
        dy,
        p.less(q),
        p.at_most(q),
        p.equal(q),
        p.pick(m & l.wholes(7)),
        l.pick_f(p, perm_m),
        l.same(m),
        l.all(a[0]),
        l.floats(m.down::<7>()),
    ];
    out.extend(bits.map(|v| v.array().map(|v| v.to_bits() as i32)));
    let held = p.max(l.all(-1e9)).min(l.all(1e9));
    let small = n.down::<8>() & l.wholes(0xff_ffff);
    let whole = [
        held.whole(),
        p.bits(),
        m + n,
        m - n,
        m * n,
        m & n,
        m | n,
        m ^ n,
        m.min(n),
        m.max(n),
        m.above(n),
        m.equal(n),
        m.without(n),
        m.or(n, n.above(o)),
        m.up::<3>(),
        m.down::<5>(),
        m.up_by(n & l.wholes(31)),
        (m & l.wholes(i32::MAX)).over(small + l.wholes(1)),
        m.pick(n & l.wholes(7)),
        l.pick_i(m, l.perm(n & l.wholes(7))),
        l.wholes(i[0]),
        l.lanes(i[0] as u8),
        l.first(i[0] as u32),
    ];
    out.extend(whole.map(|v| v.array()));
    out.push([p.signs(), m.signs(), 0, 0, 0, 0, 0, 0].map(|v| v as i32));
    let rows = [&a, &b, &c, &a, &c, &b, &b, &c];
    let columns = l.columns(rows);
    out.extend(columns.map(|v| v.array().map(|v| v.to_bits() as i32)));
    out.extend(l.rows(columns).map(|v| v.map(|v| v.to_bits() as i32)));
    let columns = l.whole_columns([&i, &j, &k, &i, &k, &j, &j, &k]);
    out.extend(columns.map(|v| v.array()));
    out.extend(l.whole_rows(columns));
    let bytes = [m, n, o, m ^ n].map(|v| v & l.wholes(255));
    out.extend(l.narrow(bytes).map(|v| v.map(i32::from)));
    // Of numbers alone.
    let numbers = [p, q, r, held, q, r, p, q].map(|v| v.max(l.all(-9.0)));
    out.push(l.least(numbers).map(|v| (v + 0.0).to_bits() as i32));
    out
}

#[test]
fn every_operation_gives_what_the_scalar_level_does() {
    let mut random = Random(3);
    for _ in 0..3_000 {
        let floats = [0; 3].map(|_| some(&mut random));
        let numbers = [0; 3].map(|_| wholes(&mut random));
        let expected = all(Scalar, floats, numbers);
        for kernel in Kernel::supported() {
            let got = at_level!(kernel, l => all(l, floats, numbers));
            for (at, (got, expected)) in got.iter().zip(&expected).enumerate() {
                let name = kernel.name();
                assert_eq!(got, expected, "{name}, {at} of {floats:?} {numbers:?}");
            }
        }
    }
}

#[test]
fn every_level_finds_the_same_neighbours() {
    let mut random = Random(4);
    for n in (2..100).chain([255, 256, 512]) {
        let long = n + n / 2 + 32;
        let mut rows = vec![0; 4 * long];
        for row in rows.chunks_mut(long) {
            row.fill_with(|| [0, 100, 127, 128, 200, 254][random.below(6) as usize]);
            for i in n..long {
                row[i] = row[i - n];
            }
        }
        let found = |kernel: Kernel| {
            let mut pairs = Vec::new();
            at_level!(kernel, l => l.near(&rows, n, |from, far, near| {
                pairs.extend((0..32).filter(|i| near >> i & 1 != 0).map(|i| (from + i, far)));
            }));
            pairs.sort_unstable();
            pairs
        };
        let kernels = Kernel::supported();
        let expected = found(kernels[0]);
        for &kernel in &kernels {
            assert_eq!(found(kernel), expected, "{}, {n}", kernel.name());
        }
    }
}

#[test]
fn every_level_makes_the_same_light() {
    let mut random = Random(5);
    for _ in 0..3_000 {
        let width = 1 + random.below(150) as usize;
        let image = vec![[0i16; RUN]; width.div_ceil(RUN) + 1];
        let (mut places, mut changes) = ([0; 8], [[0; 8]; 3]);
        for lane in 0..8 {
            places[lane] = random.below(width as u64 + 40) as i32;
            for change in &mut changes {
                change[lane] = random.below(4_097) as i32 - 2_048;
            }
        }
        let some = random.below(256) as u32;
        let light = |kernel: Kernel| {
            let mut all = Vec::new();
            let (mut image, mut kept) = (image.clone(), image.clone());
            let (mut out, mut other) = (vec![1; width], vec![1; width]);
            at_level!(kernel, l => {
                let places = l.load_wholes(&places);
                let [a, b, c] = [0, 1, 2].map(|i| l.load_wholes(&changes[i]));
                l.change(image.as_flattened_mut(), places, [a, b, c]);
                l.change_some(image.as_flattened_mut(), places, [b, c], some);
                if width >= 9 {
                    let base = places.array()[0] as u32 as usize % (width - 8);
                    l.change_row(image.as_flattened_mut(), base, [a, b]);
                }
                all.extend(image.iter().flatten().map(|&v| i32::from(v)));
                kept.copy_from_slice(&image);
                let mut again = image.clone();
                all.push(l.light::<false, true>(&mut kept, &mut out).into());
                all.push(l.light::<false, false>(&mut image, &mut other).into());
                assert_eq!(out, other);
                all.extend(kept.as_flattened()[..width].iter().map(|&v| i32::from(v)));
                assert!(image.as_flattened()[..width].iter().all(|&v| v == 0));
                l.light::<true, false>(&mut again, &mut other);
            });
            (all, out, other)
        };
        let expected = light(Kernel::supported()[0]);
        for kernel in Kernel::supported() {
            assert!(light(kernel) == expected, "{}, {width}", kernel.name());
        }
    }
}

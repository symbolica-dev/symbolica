//! Run with cargo run --profile dev-optim --example multiquadratic_comparison.
//! The inversion timings exclude building the field and converting the inputs.
//! Each growth batch starts with a fresh field containing just Q(i).
use std::{
    hint::black_box,
    time::{Duration, Instant},
};
use symbolica::prelude::*;

fn measure<T>(n: u32, mut f: impl FnMut() -> T) -> Duration {
    let mut times = [Duration::ZERO; 5];
    for time in &mut times {
        let now = Instant::now();
        for _ in 0..n {
            black_box(f());
        }
        *time = now.elapsed() / n;
    }
    times.sort_unstable();
    times[2]
}

fn growth() {
    let primes: Vec<_> = (3i64..)
        .filter(|&n| Integer::from(n).is_prime(10))
        .take(256)
        .collect();
    for count in [8, 64, 128, 256] {
        for multiplier in [1, 2] {
            let time = measure(16, || {
                let k = MultiquadraticField::new();
                for &p in &primes[..count] {
                    black_box(k.sqrt(black_box(p * multiplier)));
                }
                assert_eq!(k.generator_count(), count + 1);
            });
            println!("{count} roots of {multiplier}*p: {time:?} per batch");
        }
    }
    // Force 128 actual splits of previously independent composite factors.
    let split = measure(4, || {
        let k = MultiquadraticField::new();
        for pair in primes.chunks_exact(2) {
            black_box(k.sqrt(pair[0] * pair[1]));
        }
        for pair in primes.chunks_exact(2) {
            black_box(k.sqrt(pair[0]));
        }
        assert_eq!(k.generator_count(), primes.len() + 1);
    });
    println!("128 products then 128 splits: {split:?} per batch");
    let k = MultiquadraticField::new();
    for &p in &primes {
        black_box(k.sqrt(p));
    }
    println!(
        "cached root: {:?}",
        measure(10000, || k.sqrt(black_box(primes[200])))
    );
}

fn sparse_gcd() {
    let k = MultiquadraticField::new();
    for n in [4, 6, 8] {
        let sum = |d: usize| {
            (0..n)
                .map(|i| format!("x{i}^{d}"))
                .collect::<Vec<_>>()
                .join("+")
        };
        let g = parse!(format!("{}+sqrt(2)*x1+1i", sum(2))).to_polynomial::<_, u16>(&k, None);
        let poly = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, g.variables().clone());
        let a = &g * &poly(&format!("{}+x0+2", sum(3)));
        let b = &g * &poly(&format!("{}+x1+3", sum(4)));
        let (d, l, r) = a.gcd_with_cofactors(&b);
        assert_eq!(d, g);
        assert_eq!(&d * &l, a);
        assert_eq!(&d * &r, b);
        println!(
            "GCD with cofactors, {n} variables: {:?}",
            measure(1, || a.gcd_with_cofactors(&b))
        );
    }
}

fn main() {
    let k = MultiquadraticField::new();
    let a = parse!("1+sqrt(2)+sqrt(3)+sqrt(5)");
    let b = parse!("3-sqrt(2)+2*sqrt(3)");
    let mut context = AlgebraicContext::from_atom(a.as_view()).unwrap();
    let x = context.convert_atom(a.as_view()).unwrap();
    let y = context.convert_atom(b.as_view()).unwrap();
    let u = k.convert_atom(a.as_view()).unwrap();
    let v = k.convert_atom(b.as_view()).unwrap();
    assert_eq!(
        context.field().mul(&x, &y),
        context
            .convert_atom(k.mul(&u, &v).to_atom().as_view())
            .unwrap()
    );
    println!(
        "Multiquadratic and primitive degree {} timings",
        context.field().poly().degree(0)
    );
    println!(
        "mul {:?} {:?}",
        measure(10000, || k.mul(&u, &v)),
        measure(10000, || context.field().mul(&x, &y))
    );
    for input in [
        a,
        b,
        parse!("2+3*sqrt(2)-sqrt(3)+sqrt(5)"),
        parse!("1/2+sqrt(2)/3+sqrt(3)/5-sqrt(5)/7"),
    ] {
        let u = k.convert_atom(input.as_view()).unwrap();
        let x = context.convert_atom(input.as_view()).unwrap();
        let inv = k.inv(&u);
        assert_eq!(k.mul(&inv, &u), k.one());
        assert_eq!(
            context.field().inv(&x),
            context.convert_atom(inv.to_atom().as_view()).unwrap()
        );
        println!(
            "inv {input} (degree {}): {:?} {:?}",
            x.poly().degree(0),
            measure(1000, || k.inv(black_box(&u))),
            measure(1000, || context.field().inv(black_box(&x)))
        );
    }
    growth();
    sparse_gcd();
}

//! Inverses of small dense matrices over the rationals and a prime field.
//!
//! Run the same source with baseline and candidate Numerica revisions. Timings
//! exclude the construction of the matrices.
use std::{hint::black_box, time::Instant};

use numerica::{
    domains::{
        Ring,
        finite_field::Zp64,
        rational::{Q, Rational},
    },
    tensors::matrix::Matrix,
};

fn main() {
    let rounds: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "100000".into())
        .parse()
        .unwrap();
    let zp = Zp64::new(9_223_372_036_854_775_783);
    println!("size,field,rounds,elapsed_ns");
    for n in 1..=4u32 {
        let entries: Vec<Rational> = (0..n * n)
            .map(|i| (if i % (n + 1) == 0 { 20 } else { i as i64 }, 3).into())
            .collect();
        let over_q = Matrix::from_linear(entries, n, n, Q).unwrap();
        let over_zp = over_q.map(|e| zp.nth(e.numerator()), zp.clone());

        let start = Instant::now();
        for _ in 0..rounds {
            black_box(black_box(&over_q).inv().unwrap());
        }
        println!("{n},Q,{rounds},{}", start.elapsed().as_nanos());

        let start = Instant::now();
        for _ in 0..rounds {
            black_box(black_box(&over_zp).inv().unwrap());
        }
        println!("{n},Zp64,{rounds},{}", start.elapsed().as_nanos());
    }
}

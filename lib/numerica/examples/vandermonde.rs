//! Compare batched solves with repeated solves on the same prepared system.
//! Run with `cargo run --release -p numerica --example vandermonde`.
use numerica::{
    domains::finite_field::{FiniteFieldCore, Zp64},
    tensors::matrix::VandermondeMatrix,
};
use std::{hint::black_box, time::Instant};

fn compare<T: Eq>(name: &str, single: impl Fn() -> T, batch: impl Fn() -> T) {
    assert!(single() == batch());
    let measure = |run: &dyn Fn() -> T| {
        let start = Instant::now();
        black_box(run());
        start.elapsed().as_secs_f64() * 1e3
    };
    let mut times = [[0.; 5]; 2];
    for i in 0..5 {
        for j in [i % 2, 1 - i % 2] {
            times[j][i] = measure(if j == 0 { &single } else { &batch });
        }
    }
    for t in &mut times {
        t.sort_by(f64::total_cmp);
    }
    let [a, b] = times;
    println!(
        "{name:12} {:8.3} [{:.3}, {:.3}]  {:8.3} [{:.3}, {:.3}]  {:.2}x",
        a[2],
        a[0],
        a[4],
        b[2],
        b[0],
        b[4],
        a[2] / b[2]
    );
}

fn main() {
    let f = Zp64::new(2_147_483_647);
    println!("Median [min, max] ms over five runs, repeated vs batched");
    for (n, width) in [(40, 346), (256, 8), (256, 64), (512, 346)] {
        let nodes: Vec<_> = (0..n).map(|i| f.to_element(19 * i + 58)).collect();
        let v = VandermondeMatrix::new(&f, &nodes).unwrap();
        let data: Vec<Vec<_>> = (0..width)
            .map(|j| {
                (0..n)
                    .map(|i| f.to_element((i + 31) * (j + 7) + 5))
                    .collect()
            })
            .collect();
        let rhs: Vec<_> = data.iter().map(Vec::as_slice).collect();
        println!("{n} nodes, {width} columns");
        compare(
            "ordinary",
            || rhs.iter().map(|c| v.solve(c).unwrap()).collect::<Vec<_>>(),
            || v.solve_many(&rhs).unwrap(),
        );
        compare(
            "transposed",
            || {
                rhs.iter()
                    .map(|c| v.solve_transposed(c).unwrap())
                    .collect::<Vec<_>>()
            },
            || v.solve_transposed_many(&rhs).unwrap(),
        );
        compare(
            "shifted",
            || {
                rhs.iter()
                    .map(|c| v.solve_shifted_transposed(c).unwrap())
                    .collect::<Vec<_>>()
            },
            || v.solve_shifted_transposed_many(&rhs).unwrap(),
        );
    }
}

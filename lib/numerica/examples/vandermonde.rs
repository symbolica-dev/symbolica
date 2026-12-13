//! Compare batched solves with repeated solves on the same prepared system.
//! Run with `cargo run --release -p numerica --example vandermonde`.
use numerica::{
    domains::{
        Ring,
        finite_field::{FiniteFieldCore, FiniteFieldElement, Zp64},
    },
    tensors::matrix::{Matrix, VandermondeMatrix},
};
use std::{hint::black_box, time::Instant};

fn measure<T>(run: impl FnOnce() -> T) -> f64 {
    let start = Instant::now();
    black_box(run());
    start.elapsed().as_secs_f64() * 1e3
}

fn compare(
    name: &str,
    single: impl Fn() -> Vec<Vec<FiniteFieldElement<u64>>>,
    batch: impl Fn() -> Matrix<Zp64>,
) {
    // Prepare both input layouts before timing and compare in row order.
    let result = batch();
    let expected = Matrix::from_nested_vec(single(), result.field().clone()).unwrap();
    assert_eq!(result, expected.transpose());
    let mut a = [0.; 5];
    let mut b = [0.; 5];
    for (i, (single_time, batch_time)) in a.iter_mut().zip(&mut b).enumerate() {
        if i % 2 == 0 {
            *single_time = measure(&single);
            *batch_time = measure(&batch);
        } else {
            *batch_time = measure(&batch);
            *single_time = measure(&single);
        }
    }
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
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
    for (n, width, geometric) in [
        (40, 346, false),
        (256, 8, false),
        (256, 64, false),
        (512, 346, false),
        (64, 8, true),
        (512, 8, true),
        (1024, 8, true),
    ] {
        let nodes: Vec<_> = (0..n)
            .map(|i| {
                if geometric {
                    f.pow(&f.to_element(7), i)
                } else {
                    f.to_element(19 * i + 58)
                }
            })
            .collect();
        let v = VandermondeMatrix::new(&f, &nodes).unwrap();
        let columns: Vec<Vec<_>> = (0..width)
            .map(|j| {
                (0..n)
                    .map(|i| f.to_element((i + 31) * (j + 7) + 5))
                    .collect()
            })
            .collect();
        let rhs = Matrix::from_nested_vec(columns.clone(), f.clone())
            .unwrap()
            .into_transposed();
        println!("{n} nodes, {width} columns, geometric={geometric}");
        if !geometric {
            compare(
                "ordinary",
                || columns.iter().map(|c| v.solve(c).unwrap()).collect(),
                || v.solve_many(&rhs).unwrap(),
            );
            compare(
                "transposed",
                || {
                    columns
                        .iter()
                        .map(|c| v.solve_transposed(c).unwrap())
                        .collect()
                },
                || v.solve_transposed_many(&rhs).unwrap(),
            );
        }
        compare(
            "shifted",
            || {
                columns
                    .iter()
                    .map(|c| v.solve_shifted_transposed(c).unwrap())
                    .collect()
            },
            || v.solve_shifted_transposed_many(&rhs).unwrap(),
        );
    }
}

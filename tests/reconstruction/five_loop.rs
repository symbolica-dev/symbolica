//! Synthetic univariate rows for measuring shared probes. The sizes follow
//! five-loop propagator reductions. The coefficients are generated here,
//! independently of any particular reduction or master integral.
use crate::common::*;
use std::collections::BTreeMap;

/// Sums of products of affine factors with roots clustered around c.
/// Form the inputs in x, without telling the reconstructor the center.
fn numerator(n: i32, c: i32, output: i32) -> String {
    (0..4)
        .map(|k| {
            (1..=n)
                .map(|j| {
                    let b = 1 + (17 * j + 11 * j * j + 11 * output + 7 * k) % 9;
                    let h = 1 + (13 * j + 7 * output + 19 * k + 3 * j * j) % 7;
                    let a = b * c + if (j + k) % 3 == 0 { h } else { -h };
                    format!("({b}*x-({a}))")
                })
                .collect::<Vec<_>>()
                .join("*")
        })
        .collect::<Vec<_>>()
        .join("+")
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Mode {
    DedicatedChecks,
    Group,
    Reuse,
    Default,
}

fn check_row(outputs: &[QFraction], budget: usize, mode: Mode) -> usize {
    let mut rec = QFraction::reconstructor(&Z, outputs[0].numerator.variables())
        .seed(3)
        .cores(1)
        .initial_degree_bound(512)
        .max_primes(50)
        .reuse_output_factors(mode == Mode::Reuse);
    if mode == Mode::DedicatedChecks {
        rec = rec.verify_on_image_primes(false);
    }
    if mode == Mode::Group {
        // The heavy outputs have three distinct denominator patterns.
        // Supply only their indices, without the factors or degrees.
        for i in 0..3 {
            rec = rec.shared_denominator_group((88 + i..138).step_by(3));
        }
    }
    let mut oracles = outputs.iter().map(q_oracle).collect::<Vec<_>>();
    let mut calls = BTreeMap::new();
    let results = rec
        .reconstruct_multiple(shared(|field, point| {
            *calls.entry(field.get_prime()).or_insert(0usize) += 1;
            oracles
                .iter_mut()
                .map(|oracle| oracle(field, point))
                .collect::<Vec<_>>()
        }))
        .unwrap();
    assert_eq!(
        results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
        outputs
    );
    let total: usize = calls.values().sum();
    println!(
        "{mode:?}, {} outputs, {total} shared probes, per prime {:?}",
        outputs.len(),
        calls.values()
    );
    assert_eq!(rec.stats().probes, total);
    assert!(total <= budget, "{total} > {budget}");
    total
}

#[test]
#[ignore = "synthetic probe benchmark, run with --ignored --nocapture"]
fn synthetic_five_loop_rows() {
    let v = vars(&["x"]);
    // A wide row with 88 smaller outputs and 50 degree-86 numerators.
    // The latter share most denominator factors of degrees 1 through 8.
    let mut outputs = (0..88)
        .map(|i| {
            q_fraction(
                &v,
                &format!("(x+{})^{}", i + 5, i % 20 + 1),
                &format!("(3*x-11)^{}", i % 22 + 3),
            )
        })
        .collect::<Vec<_>>();
    for i in 0..50 {
        let rest = [2, 2, 2, 2, 3, 5, 8]
            .into_iter()
            .enumerate()
            .map(|(j, p)| {
                format!(
                    "({}*(x-4)^{p}+{}*(x-4)+{})",
                    7 + 2 * j,
                    43 + i % 3 + j as i32,
                    61 + 3 * j
                )
            })
            .collect::<Vec<_>>()
            .join("*");
        let den = format!("(x-4)^14*(2*x-7)^14*(3*x-10)^14*(5*x-17)^15*{rest}");
        outputs.push(q_fraction(&v, &numerator(86, 4, i), &den));
    }
    let baseline = check_row(&outputs, 560, Mode::DedicatedChecks);
    assert!(check_row(&outputs, 560, Mode::Default) < baseline);
    check_row(&outputs, 490, Mode::Group);
    check_row(&outputs, 560, Mode::Reuse);

    // Smaller rows isolate the effect of degree and scalar denominators
    // on the outputs that determine the shared cost of each prime.
    for (n, c, linear, cubics, bits, budget) in [
        (103, 3, 65, 11, 0, 720),
        (265, 4, 138, 40, 0, 3700),
        (86, 4, 55, 8, 80, 580),
    ] {
        let mut outputs = vec![q_fraction(&v, "(x+5)^11", "(3*x-11)^10")];
        for i in 0..2 {
            let rest = (0..cubics)
                .map(|j| format!("({}*x^3+{}*x+{})", 7 + 2 * j, 43 + i + j, 61 + 3 * j))
                .collect::<Vec<_>>()
                .join("*");
            let k = linear / 4;
            let den = format!(
                "(x-4)^{k}*(2*x-7)^{k}*(3*x-10)^{k}*(5*x-17)^{}*{rest}*2^{bits}",
                linear - 3 * k
            );
            outputs.push(q_fraction(&v, &numerator(n, c, i), &den));
        }
        check_row(&outputs, budget, Mode::DedicatedChecks);
        check_row(&outputs, budget, Mode::Default);
        check_row(&outputs, budget, Mode::Reuse);
    }
}

/// Earlier low-degree numerators reveal common factors. The two expensive
/// outputs also have private factors and different pole orders.
#[test]
fn reuse_across_five_loop_outputs() {
    let v = vars(&["x"]);
    let common = "(x-4)^14*(2*x-7)^14*(3*x-10)^14*(5*x-17)^15";
    let mut outputs = [
        q_fraction(&v, "x+2", &format!("{common}*(x-11)")),
        q_fraction(&v, "(x+1)^3", &format!("{common}*(x-13)^2")),
        q_fraction(
            &v,
            &numerator(86, 4, 0),
            &format!("{common}*(x-4)^3*(x^3+x+2)^8"),
        ),
        q_fraction(
            &v,
            &numerator(86, 4, 1),
            &format!("{common}*(2*x-7)^2*(x^3+5*x+7)^9"),
        ),
    ];
    let baseline = check_row(&outputs, 800, Mode::Default);
    let reused = check_row(&outputs, 800, Mode::Reuse);
    assert!(reused < baseline);
    outputs.reverse();
    let discovered = check_row(&outputs, 800, Mode::Reuse);
    assert!(discovered < baseline);
}

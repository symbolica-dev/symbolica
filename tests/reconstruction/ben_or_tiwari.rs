//! The Ben-Or–Tiwari race of the univariate steps (the hidden switches
//! `Reconstructor::ben_or_tiwari_race` and `Reconstructor::ben_or_tiwari_lines`):
//! the same results as without it, over Z_p and Q, for one and several
//! outputs and on several cores; fewer oracle calls for sparse univariate
//! steps of high degree; and the interpolation that discovers the degree
//! takes over when the race fails.
use crate::common::*;
use symbolica::poly::reconstruction::BlackBox;

/// The settings with the Zippel race, the line race, or both.
const SWITCHES: [(bool, bool); 3] = [(true, false), (false, true), (true, true)];

fn with(settings: &Settings, (race, lines): (bool, bool)) -> Settings {
    settings
        .clone()
        .ben_or_tiwari_race(race)
        .ben_or_tiwari_lines(lines)
}

/// Sparse polynomials of high degree, which every univariate step finds
/// with few terms, and rational functions with such numerators.
const CASES: [(&str, &str); 4] = [
    ("x^60*y^2 + 3*y^45*z + 5*z^50 + 7", "1"),
    ("2*x^40*y^30 - x*z^55 + y + 1", "1"),
    ("x^30*y + 4*z^25 + 1", "x*y + z + 3"),
    ("y^20 + x^3*z", "x^25 + 2*y*z^3 + 1"),
];

#[test]
fn same_results_over_zp() {
    let field = field();
    let vars = vars(&["x", "y", "z"]);
    for (num, den) in CASES {
        for method in [Automatic, CuytLee, CuytLeePruned, BalancedZippel, HuMonagan] {
            let settings = settings().method(method);
            let off = assert_reconstructs_ratio(&field, &vars, num, den, &settings);
            assert_eq!(off.ben_or_tiwari_interpolations, 0);
            for switches in SWITCHES {
                let on =
                    assert_reconstructs_ratio(&field, &vars, num, den, &with(&settings, switches));
                // The Zippel race changes no point: it can only end steps
                // earlier.
                if switches == (true, false) {
                    assert!(on.probes <= off.probes, "{method:?} {num}: {on:?} {off:?}");
                }
            }
        }
    }
}

#[test]
fn same_results_for_polynomial_outputs() {
    let field = field();
    let vars = vars(&["x", "y", "z"]);
    for (num, _) in &CASES[..2] {
        for method in [Automatic, PolynomialBma, CuytLeePruned, BalancedZippel] {
            let settings = settings().method(method);
            assert_reconstructs_polynomial(&field, &vars, num, &settings);
            for switches in SWITCHES {
                assert_reconstructs_polynomial(&field, &vars, num, &with(&settings, switches));
            }
        }
    }
}

#[test]
fn same_results_over_q() {
    let vars = vars(&["x", "y", "z"]);
    let cases = [
        ("x^40*y^2 + 3/7*y^35*z + 5*z^30 - 7", "1"),
        ("x^25*y + 4/3*z^20 + 1", "2*x*y + z + 3"),
    ];
    for (num, den) in cases {
        let expected = q_fraction(&vars, num, den);
        for method in [Automatic, CuytLeePruned, BalancedZippel] {
            let settings = settings().method(method);
            assert_reconstructs_over_q(&expected, &settings);
            for switches in SWITCHES {
                assert_reconstructs_over_q(&expected, &with(&settings, switches));
            }
        }
    }
}

/// `reconstruct_multiple` of the cases over Z_p, with `cores` cores and a
/// batched oracle: the results and the work of each function.
fn multiple(
    settings: &Settings,
    functions: &[Fraction],
) -> (Vec<Fraction>, Vec<ReconstructionStats>) {
    let field = field();
    let vars = functions[0].numerator.variables().clone();
    let mut reconstructor = settings.reconstructor::<Fraction>(&field, vars);
    let results = reconstructor
        .reconstruct_multiple(BlackBox::batched(|batch| {
            batch
                .points()
                .map(|p| {
                    functions
                        .iter()
                        .map(|f| ratio(&f.numerator, &f.denominator)(batch.field(), p))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        }))
        .unwrap()
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let stats = reconstructor.output_stats().to_vec();
    (results, stats)
}

#[test]
fn same_results_for_multiple_outputs_on_two_cores() {
    let field = field();
    let vars = vars(&["x", "y", "z"]);
    let functions: Vec<_> = CASES
        .iter()
        .map(|(n, d)| fraction(&poly(&field, &vars, n), &poly(&field, &vars, d)))
        .collect();
    for method in [Automatic, CuytLeePruned] {
        let settings = settings().method(method);
        let (off, _) = multiple(&settings, &functions);
        assert_eq!(off, functions);
        for switches in SWITCHES {
            let on = with(&settings, switches);
            let (one, one_stats) = multiple(&on, &functions);
            assert_eq!(one, functions, "{method:?} {switches:?}");
            for lookahead in [Lookahead::Certain, Lookahead::Speculative] {
                let (two, two_stats) =
                    multiple(&on.clone().cores(2).lookahead(lookahead), &functions);
                assert_eq!(two, functions);
                // The work of each function does not depend on the cores.
                assert_eq!(
                    two_stats, one_stats,
                    "{method:?} {switches:?} {lookahead:?}"
                );
            }
        }
    }
}

/// A univariate polynomial with three terms of degree 200: Thiele
/// interpolation needs about 400 samples, Ben-Or–Tiwari 9.
#[test]
fn sparse_slices_save_calls() {
    let field = field();
    let vars = vars(&["x"]);
    for (num, den) in [("x^200 + 3*x^7 + 1", "1"), ("1", "x^150 + 2*x + 5")] {
        let settings = settings().method(BalancedZippel).initial_degree_bound(256);
        let off = assert_reconstructs_ratio(&field, &vars, num, den, &settings);
        let on = assert_reconstructs_ratio(
            &field,
            &vars,
            num,
            den,
            &settings.clone().ben_or_tiwari_lines(true),
        );
        assert!(on.ben_or_tiwari_interpolations >= 1, "{on:?}");
        assert!(10 * on.probes < off.probes, "{num}/{den}: {on:?} {off:?}");
    }
}

/// Cuyt–Lee with the Zippel race: a sparse coefficient of high degree in
/// the later variables ends after `2t + checks` steps instead of its degree.
#[test]
fn sparse_zippel_steps_save_calls() {
    let field = field();
    let vars = vars(&["x", "y", "z"]);
    let num = "x*y^40 + 2*y^3*z^37 + 5*z^41 + x^2";
    for method in [CuytLee, CuytLeePruned] {
        let settings = settings().method(method);
        let off = assert_reconstructs_polynomial(&field, &vars, num, &settings);
        let on = assert_reconstructs_polynomial(
            &field,
            &vars,
            num,
            &settings.clone().ben_or_tiwari_race(true),
        );
        assert!(on.ben_or_tiwari_interpolations >= 1, "{method:?} {on:?}");
        assert!(on.probes < off.probes, "{method:?}: {on:?} {off:?}");
    }
}

/// When the exponents exceed the degree bound, the scan finds too few roots
/// and the race is dropped: Thiele interpolation finds that the bound is too
/// small, and the attempt at a larger bound succeeds.
#[test]
fn falls_back_when_the_race_fails() {
    let field = field();
    let vars = vars(&["x"]);
    let settings = settings()
        .method(BalancedZippel)
        .initial_degree_bound(8)
        .ben_or_tiwari_lines(true);
    let stats = assert_reconstructs_ratio(&field, &vars, "x^20 + 1", "1", &settings);
    assert!(stats.attempts >= 2, "{stats:?}");
}

/// A sample without a value interrupts the geometric sequence: the race
/// starts again after it and finishes after `2t + checks = 9` values in a
/// row.
#[test]
fn restarts_after_samples_without_a_value() {
    let field = field();
    let vars = vars(&["x"]);
    let p = poly(&field, &vars, "x^120 + 3*x^5 + 2");
    let calls = AtomicUsize::new(0);
    let settings = settings()
        .method(BalancedZippel)
        .initial_degree_bound(128)
        .ben_or_tiwari_lines(true);
    let (result, stats) = reconstruct_as::<Poly>(
        &field,
        &vars,
        |_, x| (calls.fetch_add(1, Relaxed) % 13 != 5).then(|| p.replace_all(x)),
        &settings,
    );
    assert_eq!(result, p);
    assert!(stats.ben_or_tiwari_interpolations >= 1, "{stats:?}");
    assert!(stats.poles >= 1 && stats.probes < 30, "{stats:?}");
}

//! Every method reconstructs the same functions over a prime field.
use crate::common::*;

/// (variables, numerator, denominator)
const FUNCTIONS: &[(&[&str], &str, &str)] = &[
    // Zero, constants, polynomials and cancellation.
    (&["x"], "0", "1"),
    (&["x", "y", "z"], "0", "1"),
    (&["x"], "7", "3"),
    (&["x"], "x^7+3*x+1", "1"),
    (&["x"], "1", "x^7+3*x+1"),
    (&["x"], "x^2-1", "x-1"),
    (&["x"], "x", "x"),
    (&["x"], "1", "x^2"),
    (&["x", "y"], "0", "x+y"),
    (&["x", "y", "z"], "7", "3"),
    (&["x", "y"], "x^2-1", "x*y-y"),
    (&["x", "y", "z"], "(x+1)*(y+2)*(z+3)", "(x+1)*(x*y+z+1)"),
    // A variable that does not occur.
    (&["x", "y", "z"], "y^4+2*z+1", "y*z^2+5"),
    // Mixed monomials.
    (&["x", "y"], "x*y+2", "x*y-2*x+4"),
    (&["x", "y"], "3*x+7*y", "x+y+4*x*y"),
    (&["x", "y", "z"], "x^3*y+2*z^2+7", "x*y^2+z+3"),
    (&["x", "y", "z"], "x^4+y^4+z^4", "x*y+y*z+x*z"),
    (&["x", "y", "z"], "x^3*y^2+z^3", "x^2*y^3+z^2"),
    (
        &["x", "y", "z"],
        "x^7*y^3+z^3+2*x+5",
        "x^4*z^2+y^5*z+3*x*y+7",
    ),
    (&["x", "y", "z"], "(x+y+z+1)^3+7", "(x+2*y+3*z+5)^2"),
    // Numerator and denominator degrees that differ a lot in one variable.
    (&["x", "y"], "(x+1)*(y^5+3)", "x^4*(y^4+2)+x^2*(y+5)+3"),
    (&["x", "y"], "x^4*(y^4+2)+x^2*(y+5)+3", "(x+1)*(y^5+3)"),
    (&["x", "y", "z"], "3*x^51+5*y^43+7*z^2+11", "z^2+3*z+7"),
    // Four variables, in both orders.
    (&["x", "y", "z", "w"], "x^3*y+2*y*z+3*w+5", "y^2*w+z^2+x+1"),
    (&["w", "z", "y", "x"], "x^3*y+2*y*z+3*w+5", "y^2*w+z^2+x+1"),
];

#[test]
fn streaming_thiele_replays_univariate_probes() {
    let field = field();
    let vars = vars(&["x"]);
    let settings = settings().method(CuytLee).degree_race(false).seed(42);
    for (num, den) in [("x^5+3*x+1", "1"), ("x^4+2*x+1", "3*x^3+x+7")] {
        let n = poly(&field, &vars, num);
        let d = poly(&field, &vars, den);
        let expected = fraction(&n, &d);
        let oracle = ratio(&n, &d);
        let mut samples = Vec::new();
        assert_reconstructs(
            &expected,
            |f, p| {
                let y = oracle(f, p)?;
                samples.push((p[0], y));
                Some(y)
            },
            &settings,
        );

        let mut t = ThieleInterpolator::new(&field);
        for (x, y) in samples {
            if t.push(x, y) == ThieleStatus::Done {
                break;
            }
        }
        let (p, q) = t.into_result().unwrap();
        assert_eq!(
            p,
            expected
                .numerator
                .to_univariate_from_univariate(0)
                .coefficients()
        );
        assert_eq!(
            q,
            expected
                .denominator
                .to_univariate_from_univariate(0)
                .coefficients()
        );
    }
}

#[test]
fn every_method_reconstructs() {
    let field = field();
    for (row, &(names, num, den)) in FUNCTIONS.iter().enumerate() {
        let vars = vars(names);
        let (n, d) = (poly(&field, &vars, num), poly(&field, &vars, den));
        let expected = fraction(&n, &d);
        for method in METHODS {
            if method == PolynomialBma && !expected.denominator.is_constant() {
                continue;
            }
            // The BMA methods decode BMA sequences (`HuMonagan` in a single
            // variable may not need any).
            let bma = method == PolynomialBma || method == HuMonagan && vars.len() > 1;
            // Two different seeds per row.
            for seed in [row, row + FUNCTIONS.len()] {
                for degree_race in [false, true] {
                    let settings = settings()
                        .method(method)
                        .seed(seed as u64)
                        .degree_race(degree_race);
                    let stats = if method == PolynomialBma {
                        assert_reconstructs(&expected.numerator, ratio(&n, &d), &settings)
                    } else {
                        assert_reconstructs(&expected, ratio(&n, &d), &settings)
                    };
                    assert!(!bma || stats.bma_sequences > 0, "{settings:?}: {stats:?}");
                }
            }
        }
    }
}

#[test]
fn random_sparse_functions_over_a_small_prime() {
    use symbolica::rand::rngs::StdRng;
    // A prime of SMOOTH_PRIMES, so that the BMA methods apply.
    let field = Zp64::new(995_329);
    let mut rng = StdRng::seed_from_u64(1984);
    for case in 0..24 {
        let vars = vars(&["x", "y", "z", "w"][..1 + case % 4]);
        let mut n = Poly::new(&field, None, vars.clone());
        let mut d = n.zero();
        for p in [&mut n, &mut d] {
            for _ in 0..rng.random_range(1..9) {
                let exponents: Vec<_> = (0..vars.len()).map(|_| rng.random_range(0..4)).collect();
                p.append_monomial(field.to_element(rng.random_range(1..995_329)), &exponents);
            }
        }
        let expected = fraction(&n, &d);
        for method in METHODS {
            if method == PolynomialBma && !expected.denominator.is_constant() {
                continue;
            }
            let settings = settings()
                .method(method)
                .initial_degree_bound(16)
                .degree_race(true)
                .seed(case as u64);
            if method == PolynomialBma {
                assert_reconstructs(&expected.numerator, ratio(&n, &d), &settings);
            } else {
                assert_reconstructs(&expected, ratio(&n, &d), &settings);
            }
        }
    }
}

#[test]
fn unavailable_points_are_skipped() {
    // A deterministic oracle without values at two thirds of the points.
    let field = field();
    let vars = vars(&["x"]);
    let expected = fraction(&poly(&field, &vars, "x+1"), &poly(&field, &vars, "x"));
    for method in METHODS {
        if method == PolynomialBma {
            continue;
        }
        let stats = assert_reconstructs(
            &expected,
            |f, p| {
                (!f.is_zero(&p[0]) && f.from_element(&p[0]) % 3 == 0)
                    .then(|| arith!(f, &(p[0] + 1) / &p[0]))
            },
            &settings().method(method),
        );
        assert!(stats.poles > 0, "{method:?}");
    }
}

#[test]
fn caller_variable_order_is_preserved() {
    // Automatic moves the variable `a` of a separated denominator factor last
    // internally; the oracle and the result keep the caller's order.
    let field = field();
    for position in 0..5 {
        let mut names = ["a", "x", "y", "z", "w"];
        names.swap(0, position);
        let stats = assert_reconstructs_ratio(
            &field,
            &vars(&names),
            "a^3+x^3+y^3+z^3+w^3+x*y*z*w+1",
            "(a-2)^3*(a-3)^2*(x+y+z+w+4)^2",
            &settings().seed(41).initial_degree_bound(20),
        );
        assert_eq!(stats.selected_methods, [BalancedZippelSeparated]);
        assert!(stats.probes <= 2000, "{stats:?}");
    }
}

#[test]
fn degree_race_saves_probes_on_unbalanced_slices() {
    let field = field();
    let extended = vars(&["x", "h"]);
    let vars = vars(&["x"]);
    // (numerator, denominator, initial degree bound, probes with the race at most)
    for (num, den, degree, budget) in [
        ("x^50+5", "x^20+3", 64, 80),
        ("x^20+3", "x^50+5", 64, 80),
        ("x^30+3", "x^3+5", 40, 40),
        ("x^3+5", "x^30+3", 40, 40),
        // `h = x - r` for the first point `r`: the race starts from a zero value.
        ("h", "x^30+5", 40, 45),
        // Degrees above the initial bound, which the race reports.
        ("x^50+5", "x^20+3", 16, 80),
        ("x^20+3", "x^50+5", 16, 80),
        // Here the race reports the degree 40 above the bound 32 after about
        // 45 samples, before Thiele interpolation exceeds that bound after
        // about 66, and the retry at 64 starts from those samples.
        ("x^40+5", "x+3", 16, 50),
        ("x+3", "x^40+5", 16, 50),
    ] {
        let (n, d) = (poly(&field, &extended, num), poly(&field, &extended, den));
        for seed in 0..3 {
            let run = |race| {
                let hidden = Hidden::new(&[0]);
                let settings = settings()
                    .method(BalancedZippel)
                    .seed(seed)
                    .initial_degree_bound(degree)
                    .degree_race(race);
                let (result, stats) = reconstruct(&field, &vars, hidden.oracle(&n, &d), &settings);
                assert_eq!(result, hidden.expected(&n, &d, &vars), "{num}/{den}");
                stats.probes
            };
            let (plain, race) = (run(false), run(true));
            assert!(
                race <= budget && race < plain,
                "{num}/{den}: {race} and {plain} probes"
            );
        }
    }
}

#[test]
fn degree_race_limit_caps_only_the_smaller_degree_in_both_directions() {
    let field = Zp64::new((1 << 61) - 1);
    let x = vars(&["x"]);
    let base = settings().method(BalancedZippel).initial_degree_bound(512);
    let large = "x^220+2*x+7";
    let small = "x^129+3*x+11";
    for (n, d) in [(large, small), (small, large)] {
        let probes = |s: Settings| assert_reconstructs_ratio(&field, &x, n, d, &s).probes;
        let default = probes(base.clone());
        let capped = base.clone().degree_race_limit(Some(128));
        assert!(default <= 220 + 129 + 7);
        assert_eq!(probes(capped.clone().degree_race_limit(None)), default);
        assert_eq!(probes(base.clone().degree_race_limit(Some(129))), default);
        assert!(probes(capped) > default);
        assert!(probes(base.clone().degree_race(false).degree_race_limit(None)) > default);
    }
    for (n, d) in [(large, "1"), ("1", large)] {
        let zero = base.clone().degree_race_limit(Some(0));
        let enabled = assert_reconstructs_ratio(&field, &x, n, d, &zero);
        let disabled = assert_reconstructs_ratio(&field, &x, n, d, &zero.degree_race(false));
        assert!(enabled.probes < disabled.probes);
    }
}

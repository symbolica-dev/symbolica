//! Denominator hints: guesses of denominator factors save probes, and partial,
//! composite, scaled or wrong guesses never change the result.
use crate::common::*;

type Factorized = FactorizedRationalPolynomial<Zp64, u16>;
type QFactorized = FactorizedRationalPolynomial<IntegerRing, u16>;
type ZPoly = MultivariatePolynomial<IntegerRing, u16>;

/// The methods that reconstruct rational functions without hints.
const RATIONAL_METHODS: [ReconstructionMethod; 6] = [
    Automatic,
    HuMonagan,
    CuytLee,
    CuytLeePruned,
    BalancedZippel,
    BalancedZippelSeparated,
];

/// A hint with integer coefficients in `vars`.
fn z_poly(vars: &Arc<Vec<PolyVariable>>, expression: &str) -> ZPoly {
    parse!(expression).to_polynomial(&Z, vars.clone())
}

/// `settings` with the hints `(factor, power)` in `vars`.
fn hinted(settings: Settings, vars: &Arc<Vec<PolyVariable>>, hints: &[(&str, usize)]) -> Settings {
    hints.iter().fold(settings, |settings, (factor, power)| {
        settings.denominator_hint(z_poly(vars, factor), *power)
    })
}

fn unexpected(_: &Zp64, _: &[Element]) -> Option<Element> {
    panic!("unexpected oracle call")
}

#[test]
fn partial_composite_scaled_and_wrong_hints_give_the_same_result() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (num, den) = ("x+3*y+1", "(x+y+1)^3*(x^2+y+1)");
    // Composite and partly wrong, scaled, and wrong with a power.
    let hints = [("(x+y+1)^2*(x+3)", 1), ("2*(x+y+1)", 1), ("x+3", 2)];
    for method in RATIONAL_METHODS {
        let plain = settings().method(method).max_degree(24);
        let expected = assert_reconstructs_ratio(&field, &xy, num, den, &plain);
        let stats = assert_reconstructs_ratio(&field, &xy, num, den, &hinted(plain, &xy, &hints));
        assert!(stats.probes > 0, "{method:?}: {stats:?} after {expected:?}");
    }
}

#[test]
fn complete_hints_save_probes() {
    let field = field();
    let x = vars(&["x"]);
    let xy = vars(&["x", "y"]);
    // (variables, numerator, denominator, hints that make up the denominator)
    let cases: [(_, _, _, &[(&str, usize)]); 3] = [
        (&x, "x+1", "(x+3)^12", &[("x+3", 12)]),
        (
            &xy,
            "x^2+y",
            "(x+y+1)^3*(x*y+5)^2",
            &[("x+y+1", 3), ("x*y+5", 2)],
        ),
        (
            &xy,
            "x^5*y^3+7*x*y+2",
            "(x^2+3*y+1)^4*(y+2)",
            &[("(x^2+3*y+1)^2", 2), ("-y-2", 1)],
        ),
    ];
    for (vars, num, den, hints) in cases {
        let default = assert_reconstructs_ratio(&field, vars, num, den, &settings());
        for method in [Automatic, BalancedZippel, PolynomialBma] {
            let plain = settings().method(method);
            let without = if method == PolynomialBma {
                // Without hints, a rational output does not take `PolynomialBma`.
                default.clone()
            } else {
                assert_reconstructs_ratio(&field, vars, num, den, &plain)
            };
            let with =
                assert_reconstructs_ratio(&field, vars, num, den, &hinted(plain, vars, hints));
            assert!(
                with.probes < without.probes,
                "{num}/({den}), {method:?}: {} probes with hints, {} without",
                with.probes,
                without.probes
            );
        }
    }
}

#[test]
fn automatic_probes_for_a_polynomial_with_hints() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (num, den) = ("x^60*y^3+5*x^7*y^45+y^20+11", "(x+y+1)^2*(x^3+y^2+5)");
    let complete = [("x+y+1", 2), ("x^3+y^2+5", 1)];
    let partial = [("x+y+1", 2)];
    // With complete hints the hinted function is a sparse polynomial, which
    // the probe finds at the cost of `PolynomialBma`.
    let plain = assert_reconstructs_ratio(&field, &xy, num, den, &settings());
    let bma = hinted(settings().method(PolynomialBma), &xy, &complete);
    let bma = assert_reconstructs_ratio(&field, &xy, num, den, &bma);
    let automatic =
        assert_reconstructs_ratio(&field, &xy, num, den, &hinted(settings(), &xy, &complete));
    assert_eq!(automatic.selected_methods, [PolynomialBma]);
    assert!(
        automatic.probes == bma.probes && 10 * automatic.probes < plain.probes,
        "{automatic:?}, {bma:?}, {plain:?}"
    );
    // Otherwise it costs at most 32 + verification_points probes, counted as
    // selection probes; `bma_polynomial_probe_limit(0)` disables it.
    let without_probe = settings().bma_polynomial_probe_limit(0);
    for hints in [&partial[..], &[("x-y+7", 3)]] {
        let with =
            assert_reconstructs_ratio(&field, &xy, num, den, &hinted(settings(), &xy, hints));
        let without = hinted(without_probe.clone(), &xy, hints);
        let without = assert_reconstructs_ratio(&field, &xy, num, den, &without);
        let extra = with.probes - without.probes;
        assert!(extra > 0 && extra <= 32 + 3, "{with:?}, {without:?}");
        assert_eq!(with.selection_probes - without.selection_probes, extra);
    }
    // In a field outside `SMOOTH_PRIMES` it makes no oracle call.
    let other = Zp64::new(1_000_003);
    let with =
        assert_reconstructs_ratio(&other, &xy, num, den, &hinted(settings(), &xy, &complete));
    let without = assert_reconstructs_ratio(
        &other,
        &xy,
        num,
        den,
        &hinted(without_probe, &xy, &complete),
    );
    assert_eq!(with, without);
    // Over Q the images take smooth primes first, where the probe runs.
    let expected = q_fraction(&xy, "x^60*y^3/7+5*x^7*y^45+y^20+11", den);
    let (stats, calls) = assert_reconstructs_over_q(&expected, &hinted(settings(), &xy, &complete));
    assert!(stats.selected_methods.contains(&PolynomialBma), "{stats:?}");
    let smooth = |p: &u64| SMOOTH_PRIMES.iter().any(|(q, _, _)| q == p);
    assert!(calls.keys().any(smooth), "{calls:?}");
    let (plain, _) = assert_reconstructs_over_q(&expected, &settings());
    assert!(10 * stats.probes < plain.probes, "{stats:?}, {plain:?}");
}

#[test]
fn hints_over_q_are_normalized_and_reduced_per_prime() {
    let xy = vars(&["x", "y"]);
    let expected = q_fraction(&xy, "7*x+11/3", "(2*x+y)^2*(x+1)");
    let partial = hinted(settings(), &xy, &[("-6*(2*x+y)", 1)]);
    let (plain_stats, _) = assert_reconstructs_over_q(&expected, &settings());
    let (stats, calls) = assert_reconstructs_over_q(&expected, &partial);
    assert!(
        stats.primes >= 2 && calls.len() == stats.primes,
        "{stats:?}"
    );
    assert!(plain_stats.probes > 0);
    // Complete hints save probes over Q as well, with every method.
    let complete = [("2*x+y", 2), ("x+1", 1)];
    for method in RATIONAL_METHODS {
        let (without, _) = assert_reconstructs_over_q(&expected, &settings().method(method));
        let (with, _) = assert_reconstructs_over_q(
            &expected,
            &hinted(settings().method(method), &xy, &complete),
        );
        assert!(
            with.probes < without.probes,
            "{method:?}: {with:?}, {without:?}"
        );
    }
    let (with, _) = assert_reconstructs_over_q(
        &expected,
        &hinted(settings().method(PolynomialBma), &xy, &complete),
    );
    assert!(
        with.probes < plain_stats.probes,
        "{with:?}, {plain_stats:?}"
    );
}

#[test]
fn invalid_hints_fail_before_the_oracle_is_called() {
    let field = Zp64::new(1_000_003);
    let x = vars(&["x"]);
    let other = vars(&["z"]);
    let check = |label: &str, settings: Settings| {
        for result in [
            try_reconstruct::<Fraction, _>(&settings, &field, x.clone(), unexpected)
                .0
                .map(|_| ()),
            try_reconstruct::<Factorized, _>(&settings, &field, x.clone(), unexpected)
                .0
                .map(|_| ()),
            try_reconstruct::<QFraction, _>(&settings, &Z, x.clone(), unexpected)
                .0
                .map(|_| ()),
            try_reconstruct::<QFactorized, _>(&settings, &Z, x.clone(), unexpected)
                .0
                .map(|_| ()),
        ] {
            assert!(
                matches!(result, Err(ReconstructionError::InvalidSettings(_))),
                "{label}: {result:?}"
            );
        }
    };
    let hint = |factor: ZPoly, power: usize| settings().denominator_hint(factor, power);
    check("another variable", hint(z_poly(&other, "z+1"), 1));
    check("zero", hint(z_poly(&x, "0"), 1));
    check("constant", hint(z_poly(&x, "6"), 1));
    check("power zero", hint(z_poly(&x, "x+1"), 0));
    check("huge power", hint(z_poly(&x, "x+1"), usize::MAX));
    check("degree overflow", hint(z_poly(&x, "x^20000+1"), 2));
    check(
        "product overflow",
        hint(z_poly(&x, "x+1"), 20000).denominator_hint(z_poly(&x, "x+2"), 20000),
    );
    let wide: MultivariatePolynomial<IntegerRing, u32> =
        parse!("x^70000+1").to_polynomial(&Z, x.clone());
    check("wide exponent", settings().denominator_hint(wide, 1));
    // A valid hint after an invalid one does not help.
    check(
        "invalid among valid",
        hint(z_poly(&x, "x+1"), 1).denominator_hint(z_poly(&x, "-3"), 2),
    );
    // A hint that is constant modulo the prime is invalid in that field only.
    let modular = hint(z_poly(&x, "1000003*x+1"), 1);
    let result = try_reconstruct::<Fraction, _>(&modular, &field, x.clone(), unexpected).0;
    assert!(
        matches!(result, Err(ReconstructionError::InvalidSettings(_))),
        "{result:?}"
    );
    let calls = Calls::new();
    let (result, stats) = try_reconstruct::<QFraction, _>(&modular, &Z, x.clone(), |f, p| {
        count(&calls, 1000);
        Some(f.inv(&f.add(&p[0], &f.one())))
    });
    assert_eq!(result.unwrap(), q_fraction(&x, "1", "x+1"));
    assert_eq!(stats.probes, calls.get());
    // Polynomial outputs have no denominator to hint.
    let polynomial = hint(z_poly(&x, "x+1"), 1);
    let result = try_reconstruct::<Poly, _>(&polynomial, &field, x.clone(), unexpected).0;
    assert!(
        matches!(result, Err(ReconstructionError::InvalidSettings(_))),
        "{result:?}"
    );
    let result = try_reconstruct::<QPoly, _>(&polynomial, &Q, x.clone(), unexpected).0;
    assert!(
        matches!(result, Err(ReconstructionError::InvalidSettings(_))),
        "{result:?}"
    );
    // Without hints, a rational output does not take `PolynomialBma`.
    let result = try_reconstruct::<Fraction, _>(
        &settings().method(PolynomialBma),
        &field,
        x.clone(),
        unexpected,
    )
    .0;
    assert!(
        matches!(result, Err(ReconstructionError::InvalidSettings(_))),
        "{result:?}"
    );
}

#[test]
fn oracle_errors_and_limits_end_a_hinted_call() {
    #[derive(Clone, Debug, PartialEq)]
    struct Failed;
    let x = vars(&["x"]);
    let settings = hinted(settings(), &x, &[("x+1", 2)]);
    let small = Zp64::new(1_000_003);
    let mut calls = 0;
    let (result, stats) = try_reconstruct::<Fraction, _>(&settings, &small, x.clone(), |_, _| {
        calls += 1;
        Err::<Option<_>, _>(Failed)
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::Oracle(Failed));
    assert_eq!((calls, stats.probes, stats.primes), (1, 1, 1));
    let mut calls = 0;
    let (result, stats) = try_reconstruct::<QFraction, _>(&settings, &Z, x.clone(), |_, _| {
        calls += 1;
        Err::<Option<_>, _>(Failed)
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::Oracle(Failed));
    assert_eq!((calls, stats.probes, stats.primes), (1, 1, 1));
    // A hinted function that is not a polynomial fails `PolynomialBma` as any
    // such oracle does.
    let field = field();
    let (num, den) = (poly(&field, &x, "1"), poly(&field, &x, "(x+1)^2*(x+2)"));
    let bma = settings.clone().method(PolynomialBma).max_degree(8);
    let calls = Calls::new();
    let (result, stats) = try_reconstruct::<Fraction, _>(&bma, &field, x.clone(), |f, p| {
        count(&calls, 10_000);
        ratio(&num, &den)(f, p)
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    assert_eq!(stats.probes, calls.get());
    // A probe limit counts the oracle calls.
    let calls = Calls::new();
    let (result, stats) =
        try_reconstruct::<Fraction, _>(&settings.clone().max_probes(5), &field, x, |f, p| {
            count(&calls, 5);
            ratio(&num, &den)(f, p)
        });
    assert_eq!(result.unwrap_err(), ReconstructionError::ProbeLimit);
    assert_eq!((stats.probes, calls.get()), (5, 5));
}

#[test]
fn monomial_hints_with_every_method() {
    // `x` vanishes at the origin and on the hyperplane x = 0, which Cuyt–Lee
    // and `Automatic` probe. The oracle is called there, but the hinted
    // function has no value.
    let field = field();
    let xy = vars(&["x", "y"]);
    for (num, den, hints) in [
        ("x+y+1", "x^2*(y+2)", &[("x", 1)][..]),
        ("x+y+1", "x^2*(y+2)", &[("x", 2), ("y+2", 1)]),
        ("x*y+3", "x+y+3", &[("x", 1)]),
        ("x^3+y", "y^2*(x*y+1)", &[("x*y", 2)]),
    ] {
        for method in RATIONAL_METHODS {
            assert_reconstructs_ratio(
                &field,
                &xy,
                num,
                den,
                &hinted(settings().method(method), &xy, hints),
            );
        }
    }
    // Complete monomial hints: the hinted function is a polynomial.
    let complete = hinted(
        settings().method(PolynomialBma),
        &xy,
        &[("x", 2), ("y+2", 1)],
    );
    assert_reconstructs_ratio(&field, &xy, "x+y+1", "x^2*(y+2)", &complete);
}

#[test]
fn hint_variables_are_matched_by_name() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (num, den) = ("x+y*z", "(x*z+2)^2*(y+1)*(z+x+3)");
    // In another order, with a variable that the call does not have but the
    // hint does not depend on, and in a subset of the variables.
    let reordered = z_poly(&vars(&["z", "w", "x"]), "x*z+2");
    let subset = z_poly(&vars(&["y"]), "y+1");
    for method in [Automatic, BalancedZippel, CuytLeePruned] {
        let settings = settings()
            .method(method)
            .denominator_hint(reordered.clone(), 2)
            .denominator_hint(subset.clone(), 1);
        assert_reconstructs_ratio(&field, &xyz, num, den, &settings);
    }
    // The order of the call's variables does not matter either.
    let zyx = vars(&["z", "y", "x"]);
    let settings = settings().denominator_hint(reordered, 2);
    assert_reconstructs_ratio(&field, &zyx, num, den, &settings);
}

#[test]
fn factorized_outputs_with_hints_equal_the_unhinted_ones() {
    let xy = vars(&["x", "y"]);
    let hints = [("x+1", 3), ("x*y+3", 1), ("y-7", 1)];
    // Over Z_p.
    let field = field();
    let (n, d) = (
        poly(&field, &xy, "x^2+y"),
        poly(&field, &xy, "(x+1)^2*(x*y+3)*(y-2)^2"),
    );
    let (plain, _) = reconstruct_as::<Factorized>(&field, &xy, ratio(&n, &d), &settings());
    let (with, _) =
        reconstruct_as::<Factorized>(&field, &xy, ratio(&n, &d), &hinted(settings(), &xy, &hints));
    assert_eq!(with, plain);
    assert_eq!(plain.denominators.len(), 3);
    // Over Q.
    for (num, den) in [
        ("x/3+y", "(2*x+2)^2*(x*y+3)*(y-2)"),
        ("x+1", "(x*y+3)*(y-7)"),
        ("x^2-2", "1"),
    ] {
        let expected = q_fraction(&xy, num, den);
        let (plain, _, _) =
            reconstruct_over_q_as::<QFactorized>(&Z, &xy, q_oracle(&expected), &settings());
        let (with, _, _) = reconstruct_over_q_as::<QFactorized>(
            &Z,
            &xy,
            q_oracle(&expected),
            &hinted(settings(), &xy, &hints),
        );
        assert_eq!(with, plain, "{num}/({den})");
        assert_eq!(plain.to_rational_polynomial(), expected);
    }
}

#[test]
fn wrong_hints_keep_the_degree_settings_of_the_function() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (num, den) = ("x^8+y", "x^3*y^5+x+2");
    // `max_degree` 8 suffices for the function; the wrong hint has degree 10,
    // and in total degree 20.
    let wrong = [("(x*y+x+5)^10", 1)];
    for method in RATIONAL_METHODS {
        let plain = settings().method(method).max_degree(8);
        assert_reconstructs_ratio(&field, &xy, num, den, &plain);
        assert_reconstructs_ratio(&field, &xy, num, den, &hinted(plain, &xy, &wrong));
    }
    // An initial degree bound that fits the function fits the hinted one: the
    // first attempt succeeds.
    for method in [BalancedZippel, CuytLee] {
        let plain = settings().method(method).initial_degree_bound(8);
        let without = assert_reconstructs_ratio(&field, &xy, num, den, &plain);
        let with = assert_reconstructs_ratio(&field, &xy, num, den, &hinted(plain, &xy, &wrong));
        assert_eq!((without.attempts, with.attempts), (1, 1), "{method:?}");
    }
    // So do the bounds of the BMA box, per variable.
    let bounded = settings().method(HuMonagan).bma_degree_bounds(vec![8, 8]);
    assert_reconstructs_ratio(&field, &xy, num, den, &bounded);
    assert_reconstructs_ratio(&field, &xy, num, den, &hinted(bounded, &xy, &wrong));
    // And the exponent type: the function fits in `u8`, the hinted one not.
    let x = vars(&["x"]);
    let (n, d) = (poly(&field, &x, "x^200+1"), poly(&field, &x, "x+2"));
    let settings = hinted(settings(), &x, &[("x+3", 100)]);
    let (r, _) =
        reconstruct_as::<RationalPolynomial<Zp64, u8>>(&field, &x, ratio(&n, &d), &settings);
    assert_eq!(r.numerator.degree(0), 200);
    assert_eq!(r.denominator.degree(0), 1);
}

#[test]
fn one_reconstructor_serves_several_calls() {
    // The entries of a solution share the denominator of the system.
    let xy = vars(&["x", "y"]);
    let field = field();
    let den = "(x*y-2)*(x+y+1)";
    let settings = hinted(settings(), &xy, &[("x*y-2", 1), ("x+y+1", 1)]);
    let mut modular = settings.reconstructor::<Fraction>(&field, xy.clone());
    let mut rational = settings.reconstructor::<QFraction>(&Z, xy.clone());
    for num in ["x+1", "y^2-x"] {
        let (n, d) = (poly(&field, &xy, num), poly(&field, &xy, den));
        let calls = Calls::new();
        let r = modular
            .reconstruct(|f, p| {
                calls.add();
                ratio(&n, &d)(f, p)
            })
            .unwrap();
        assert_eq!(r, fraction(&n, &d));
        assert_eq!(modular.stats().probes, calls.get());
        let expected = q_fraction(&xy, num, den);
        let r = rational.reconstruct(q_oracle(&expected)).unwrap();
        assert_eq!(r, expected);
        assert!(rational.stats().primes >= 2);
    }
}

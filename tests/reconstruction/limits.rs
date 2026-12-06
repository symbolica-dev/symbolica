//! Settings validation, limits, termination, oracle values and errors,
//! statistics and the time limit.
use crate::common::*;

fn unexpected(_: &Zp64, _: &[Element]) -> Option<Element> {
    panic!("unexpected oracle call")
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TestOracleError(&'static str);

/// `expression` with integer coefficients in `vars`, as a denominator hint.
fn hint(
    vars: &Arc<Vec<PolyVariable>>,
    expression: &str,
) -> MultivariatePolynomial<IntegerRing, u16> {
    parse!(expression).to_polynomial(&Z, vars.clone())
}

/// Reconstruct a `T` from [`unexpected`], and return the error if any.
fn outcome<T: ReconstructionOutput>(
    settings: &Settings,
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
) -> Result<(), ReconstructionError> {
    try_reconstruct::<T, _>(settings, ring, vars.clone(), unexpected)
        .0
        .map(|_| ())
}

#[test]
fn invalid_settings_are_rejected_before_the_oracle_is_called() {
    // A field that every method supports, so that only the settings are wrong.
    let field = field();
    let x = vars(&["x"]);
    let bma = settings().method(PolynomialBma);
    let invalid = |result: Result<(), ReconstructionError>| {
        matches!(result, Err(ReconstructionError::InvalidSettings(_)))
    };
    // Settings that are invalid in every field and over Q, for every output.
    // The rows of the BMA bounds use `PolynomialBma` for the polynomial
    // outputs and `HuMonagan` for the rational ones.
    for (label, vars, settings, uses_bounds) in [
        ("no variables", vars(&[]), settings(), false),
        ("max_probes", x.clone(), settings().max_probes(0), false),
        ("max_attempts", x.clone(), settings().max_attempts(0), false),
        ("max_degree", x.clone(), settings().max_degree(0), false),
        (
            "initial_degree_bound",
            x.clone(),
            settings().initial_degree_bound(0),
            false,
        ),
        (
            "no verification points",
            x.clone(),
            settings().verification_points(0),
            false,
        ),
        (
            "verification points",
            x.clone(),
            settings().verification_points(65537),
            false,
        ),
        (
            "verification points",
            x.clone(),
            settings().verification_points(usize::MAX),
            false,
        ),
        (
            "bound count",
            x.clone(),
            bma.clone().bma_degree_bounds(vec![1, 2]),
            true,
        ),
        (
            "bound count",
            vars(&["x", "y"]),
            bma.clone().bma_degree_bounds(vec![1]),
            true,
        ),
        (
            "bound above max_degree",
            x.clone(),
            bma.clone().max_degree(4).bma_degree_bounds(vec![5]),
            true,
        ),
    ] {
        let rational = if uses_bounds {
            settings.clone().method(HuMonagan)
        } else {
            settings.clone()
        };
        for (output, result) in [
            ("Z_p(x)", outcome::<Fraction>(&rational, &field, &vars)),
            ("Z_p[x]", outcome::<Poly>(&settings, &field, &vars)),
            ("Q(x)", outcome::<QFraction>(&rational, &Z, &vars)),
            ("Q[x]", outcome::<QPoly>(&settings, &Q, &vars)),
        ] {
            assert!(invalid(result), "{label}, {output}");
        }
    }
    // For a polynomial output, `Automatic` checks the bounds as well, also in
    // a field where it never uses them.
    let not_smooth = Zp64::new(1_000_003);
    let bounds = settings().bma_degree_bounds(vec![1, 2]);
    assert!(invalid(outcome::<Poly>(&bounds, &not_smooth, &x)));
    assert!(invalid(outcome::<QPoly>(&bounds, &Q, &x)));
    // The rational methods ignore them.
    let result = try_reconstruct::<Fraction, _>(&bounds, &not_smooth, x.clone(), |f, p| {
        Some(f.add(&p[0], &f.one()))
    });
    assert!(result.0.is_ok());
    // Over Q, one image and one verification prime are the minimum.
    for primes in [0, 1] {
        let settings = settings().max_primes(primes);
        let result = outcome::<QFraction>(&settings, &Z, &x);
        assert!(invalid(result), "max_primes {primes}");
        let result = outcome::<QPoly>(&settings, &Q, &x);
        assert!(invalid(result), "max_primes {primes}");
    }
    // A prime too small for the verification points.
    let small = Zp64::new(31);
    assert!(invalid(outcome::<Fraction>(&settings(), &small, &x)));
    assert!(invalid(outcome::<Poly>(&settings(), &small, &x)));
    // `PolynomialBma` only reconstructs polynomials.
    assert!(invalid(outcome::<Fraction>(&bma, &field, &x)));
    assert!(invalid(outcome::<QFraction>(&bma, &Z, &x)));
    type Factorized = FactorizedRationalPolynomial<Zp64, u16>;
    type QFactorized = FactorizedRationalPolynomial<IntegerRing, u16>;
    assert!(invalid(outcome::<Factorized>(&bma, &field, &x)));
    assert!(invalid(outcome::<QFactorized>(&bma, &Z, &x)));

    // The BMA methods need a prime of SMOOTH_PRIMES whose multiplicative group
    // holds the Kronecker box.
    let unsupported = |result: Result<(), ReconstructionError>| {
        matches!(result, Err(ReconstructionError::UnsupportedField(_)))
    };
    let xy = vars(&["x", "y"]);
    let hu_monagan = settings().method(HuMonagan);
    for (label, field, settings) in [
        ("not smooth", &not_smooth, &bma),
        ("not smooth", &not_smooth, &hu_monagan),
        (
            "box too large",
            &Zp64::new(65537),
            &bma.clone().bma_degree_bounds(vec![300, 300]),
        ),
    ] {
        assert!(
            unsupported(outcome::<Poly>(settings, field, &xy)),
            "{label}"
        );
    }
    let result = outcome::<Fraction>(&hu_monagan, &not_smooth, &xy);
    assert!(unsupported(result), "not smooth");
    let settings = bma.bma_degree_bounds(vec![1500; 6]);
    assert!(
        unsupported(outcome::<QPoly>(&settings, &Q, &numbered_vars(6))),
        "no smooth prime below 2^63 holds the box"
    );
}

#[test]
fn limits_end_the_search_with_typed_errors() {
    let field = field();
    let x = vars(&["x"]);
    let polynomial = |f: &Zp64, p: &[Element]| Some(f.add(&f.pow(&p[0], 100), &f.one()));
    let (n, d) = (poly(&field, &x, "x^7+3*x+1"), poly(&field, &x, "x+7"));
    for method in METHODS {
        let settings = settings().method(method);
        // `PolynomialBma` needs a polynomial output.
        let run = |oracle: &(dyn Fn(&Zp64, &[Element]) -> Option<Element> + Sync),
                   settings: &Settings| {
            let calls = Calls::new();
            let counted = |f: &Zp64, p: &[Element]| {
                count(&calls, 100_000);
                oracle(f, p)
            };
            let result = if method == PolynomialBma {
                try_reconstruct::<Poly, _>(settings, &field, x.clone(), counted)
                    .0
                    .map(|_| ())
            } else {
                try_reconstruct::<Fraction, _>(settings, &field, x.clone(), counted)
                    .0
                    .map(|_| ())
            };
            (result.unwrap_err(), calls.get())
        };
        let probe_limit = (ReconstructionError::ProbeLimit, 5);
        let limited = settings.clone().max_probes(5);
        assert_eq!(run(&polynomial, &limited), probe_limit, "{method:?}");
        // Calls without a value count as well. (The BMA methods restart at
        // the first missing value and end with `NoValues` instead.)
        if !matches!(method, PolynomialBma | HuMonagan) {
            assert_eq!(run(&|_, _| None, &limited), probe_limit, "{method:?}");
        }
        let error = run(
            &|f, p| Some(f.pow(&p[0], 5)),
            &settings.clone().max_degree(2),
        )
        .0;
        assert_eq!(error, ReconstructionError::DegreeLimit, "{method:?}");
        let limited = settings.max_degree(1).max_attempts(1);
        let error = run(&ratio(&n, &d), &limited).0;
        assert_eq!(error, ReconstructionError::AttemptLimit, "{method:?}");
    }
    // So does the oracle of a function with denominator hints, which wraps
    // the caller's.
    let calls = Calls::new();
    let hinted = settings()
        .max_probes(5)
        .denominator_hint(hint(&x, "x+1"), 2);
    let (result, stats) = try_reconstruct::<Fraction, _>(&hinted, &field, x.clone(), |f, p| {
        count(&calls, 5);
        ratio(&n, &d)(f, p)
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::ProbeLimit);
    assert_eq!((stats.probes, calls.get()), (5, 5));
    // Automatic selection in several variables stops at the probe limit as
    // well: see `strategies::automatic_selects_the_expected_method`.
    // The degree of monomial factors removed by pruned Cuyt–Lee counts.
    let xy = vars(&["x", "y"]);
    let n = poly(&field, &xy, "x^6*y^6*(x+y+1)");
    let settings = settings().method(CuytLeePruned).max_degree(8);
    let (result, _) =
        try_reconstruct::<Fraction, _>(&settings, &field, xy, |_, p| Some(n.replace_all(p)));
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
}

#[test]
fn oracles_without_values_end_the_search() {
    // With default settings, a round of attempts without any value ends the
    // search.
    for names in [&["x"][..], &["x", "y"]] {
        let calls = Calls::new();
        let (result, _) = try_reconstruct::<Fraction, _>(
            &settings(),
            &Zp64::new(1_000_003),
            vars(names),
            |_, _| {
                count(&calls, 1_000_000);
                None
            },
        );
        assert_eq!(result.unwrap_err(), ReconstructionError::NoValues);
    }
    // Over Q every prime image fails the same way; four failed images in a row
    // end the lifting.
    let calls = Calls::new();
    let mut primes = HashSet::new();
    let (result, _) = try_reconstruct::<QFraction, _>(&settings(), &Z, vars(&["x"]), |field, _| {
        count(&calls, 1_000_000);
        primes.insert(field.get_prime());
        None
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::PrimeLimit);
    assert_eq!(primes.len(), 4);
    // The images (primes below 2^62) have values, but the verification primes
    // (above 2^62) have none: four undecided checks in a row end the lifting.
    let calls = Calls::new();
    let mut verification_primes = HashSet::new();
    let (result, _) = try_reconstruct::<QFraction, _>(
        &settings().method(BalancedZippel),
        &Z,
        vars(&["x"]),
        |f, p| {
            count(&calls, 100_000);
            if f.get_prime() > 1 << 62 {
                verification_primes.insert(f.get_prime());
                None
            } else {
                Some(f.add(&p[0], &f.to_element(7)))
            }
        },
    );
    assert_eq!(result.unwrap_err(), ReconstructionError::PrimeLimit);
    assert_eq!(verification_primes.len(), 4);
}

#[test]
fn oracles_beyond_the_degree_bound_end_the_search() {
    // A deterministic oracle that is no rational function of low degree.
    let calls = Calls::new();
    let (result, _) = try_reconstruct::<Fraction, _>(
        &settings().max_degree(4),
        &Zp64::new(1_000_003),
        vars(&["x", "y"]),
        |f, point| {
            count(&calls, 1_000_000);
            let hash = point.iter().fold(0x9e3779b97f4a7c15u64, |h, x| {
                (h ^ f.from_element(x))
                    .wrapping_mul(0xbf58476d1ce4e5b9)
                    .rotate_left(29)
            });
            Some(f.to_element(hash % f.get_prime()))
        },
    );
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);

    // The BMA methods refute exponents outside the box instead of sampling on.
    let field = field();
    let x = vars(&["x"]);
    let x200 = |f: &Zp64, p: &[Element]| Some(f.pow(&p[0], 200));
    let calls = Calls::new();
    let bma = settings().method(PolynomialBma);
    let (result, _) =
        try_reconstruct::<Poly, _>(&bma.clone().max_degree(16), &field, x.clone(), |f, p| {
            count(&calls, 10_000);
            x200(f, p)
        });
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    // Without a cap, the refuted attempts widen the box until it fits.
    let stats = assert_reconstructs(&poly(&field, &x, "x^200"), x200, &bma);
    assert_eq!(stats.attempts, 5);
    // A rational output with hints that miss a factor of the denominator is
    // no polynomial times the hints, and fails in the same way.
    let (one, den) = (poly(&field, &x, "1"), poly(&field, &x, "(x+1)^2*(x+2)"));
    let hinted = bma
        .clone()
        .max_degree(8)
        .denominator_hint(hint(&x, "x+1"), 2);
    let calls = Calls::new();
    let (result, stats) = try_reconstruct::<Fraction, _>(&hinted, &field, x.clone(), |f, p| {
        count(&calls, 10_000);
        ratio(&one, &den)(f, p)
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    assert_eq!(stats.probes, calls.get());
    // An explicit box is never widened: `PolynomialBma` ends after one round of
    // four attempts with at most `2 * 4 + 3` samples each.
    let calls = Calls::new();
    let (result, _) =
        try_reconstruct::<Poly, _>(&bma.bma_degree_bounds(vec![3]), &field, x, |f, p| {
            count(&calls, 4 * 11);
            Some(f.pow(&p[0], 5))
        });
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    // `HuMonagan` widens only the degree bound of the last variable.
    let xy = vars(&["x", "y"]);
    let (n, d) = (poly(&field, &xy, "x^5+1"), poly(&field, &xy, "y+3"));
    let calls = Calls::new();
    let (result, _) = try_reconstruct::<Fraction, _>(
        &settings()
            .method(HuMonagan)
            .max_degree(8)
            .bma_degree_bounds(vec![3, 3]),
        &field,
        xy.clone(),
        |f, p| {
            count(&calls, 100_000);
            ratio(&n, &d)(f, p)
        },
    );
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
}

#[test]
fn statistics_describe_the_last_call_also_after_an_error() {
    let field = field();
    let x = vars(&["x"]);
    let settings = settings().method(BalancedZippel).max_degree(2);
    let mut reconstructor = settings.reconstructor::<Fraction>(&field, x.clone());
    assert_eq!(*reconstructor.stats(), ReconstructionStats::default());
    let calls = Calls::new();
    let x7 = |f: &Zp64, p: &[Element]| {
        count(&calls, 10_000);
        Some(f.add(&f.pow(&p[0], 7), &f.one()))
    };
    let result = reconstructor.reconstruct(x7);
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    let stats = reconstructor.stats();
    assert!(
        stats.probes == calls.get() && stats.attempts == 4,
        "{stats:?}"
    );
    assert!(
        stats.primes == 1 && stats.selected_methods.is_empty(),
        "{stats:?}"
    );
    // The next call starts from zero.
    let x1 = |f: &Zp64, p: &[Element]| Some(f.add(&p[0], &f.one()));
    assert!(reconstructor.reconstruct(x1).is_ok());
    let (_, fresh) = try_reconstruct::<Fraction, _>(&settings, &field, x.clone(), x1);
    assert_eq!(*reconstructor.stats(), fresh);
    // Also when the settings or the field are rejected before the oracle is
    // called.
    let mut reconstructor = reconstructor.max_probes(0);
    let result = reconstructor.reconstruct(x1);
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));
    assert_eq!(*reconstructor.stats(), ReconstructionStats::default());
    let mut reconstructor = Fraction::reconstructor(&Zp64::new(1_000_003), x)
        .method(HuMonagan)
        .max_time(safety_net());
    let result = reconstructor.reconstruct(x1);
    assert!(matches!(
        result,
        Err(ReconstructionError::UnsupportedField(_))
    ));
    assert_eq!(*reconstructor.stats(), ReconstructionStats::default());
}

#[test]
fn limits_over_q_count_all_primes() {
    let xs = vars(&["x"]);
    let expected = q_fraction(&xs, "(10^100+37)*x+1", "1");
    let mut primes = HashSet::new();
    let mut oracle = q_oracle(&expected);
    let (result, _) = try_reconstruct::<QFraction, _>(
        &settings().method(BalancedZippel).max_primes(2),
        &Z,
        xs,
        |f, p| {
            primes.insert(f.get_prime());
            oracle(f, p)
        },
    );
    assert_eq!(result.unwrap_err(), ReconstructionError::PrimeLimit);
    assert!(primes.len() <= 2, "{primes:?}");

    // `max_probes` is the total over all primes, including verification.
    let expected = q_fraction(&vars(&["x", "y"]), "(10^60+37)*x^2+y+5", "x+y+3");
    let settings = settings().method(BalancedZippel);
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings);
    let total = stats.probes;
    assert!(
        calls.len() > 2 && *calls.values().max().unwrap() < total,
        "{calls:?}"
    );
    // The whole budget suffices, and the limit changes nothing else.
    let (limited, _) = assert_reconstructs_over_q(&expected, &settings.clone().max_probes(total));
    assert_eq!(limited, stats);
    // One probe less fails, although every prime alone needs far fewer.
    let calls = Calls::new();
    let mut oracle = q_oracle(&expected);
    let (result, stats) = try_reconstruct::<QFraction, _>(
        &settings.max_probes(total - 1),
        &Z,
        expected.numerator.variables().clone(),
        |f, p| {
            calls.add();
            oracle(f, p)
        },
    );
    assert_eq!(result.unwrap_err(), ReconstructionError::ProbeLimit);
    assert_eq!(calls.get(), total - 1);
    // The statistics of the failed call count its work.
    assert_eq!(stats.probes, total - 1);
    assert!(stats.primes > 2 && stats.successful_images > 1, "{stats:?}");
}

#[test]
fn the_degree_bound_adapts_and_unreached_limits_change_nothing() {
    // A slice of higher degree than the bound doubles the bound at once, and
    // the attempt is repeated at the same anchors. Its lines continue from the
    // cached oracle values, so a low initial bound costs no extra probes.
    let field = field();
    for (names, num, den) in [
        (&["x", "y"][..], "x^3*y^150+x+1", "x+y^2+3"),
        (&["x", "y", "z"][..], "x^2*z^140+y*z+x+1", "x+y+z^2+3"),
    ] {
        let vars = vars(names);
        for method in [Automatic, BalancedZippel, BalancedZippelSeparated] {
            let settings = settings().method(method);
            let low = settings.clone().initial_degree_bound(40);
            let low = assert_reconstructs_ratio(&field, &vars, num, den, &low);
            let high = settings.initial_degree_bound(160);
            let high = assert_reconstructs_ratio(&field, &vars, num, den, &high);
            let case = format!("{num}/{den}, {method:?}: {low:?}, {high:?}");
            // The bounds 40, 80 and 160.
            assert_eq!((low.attempts, high.attempts), (3, 1), "{case}");
            assert_eq!(low.probes, high.probes, "{case}");
        }
    }
    // An initial degree bound far below the degree is widened as well, and
    // limits that are not reached change nothing.
    let field = Zp64::new(1_000_003);
    let x = vars(&["x"]);
    let (n, d) = (poly(&field, &x, "x^7+3*x+1"), poly(&field, &x, "x+7"));
    let expected = fraction(&n, &d);
    let low = settings().method(BalancedZippel).initial_degree_bound(1);
    let stats = assert_reconstructs(&expected, ratio(&n, &d), &low);
    assert!(stats.attempts > 1);
    let unreached = low.max_probes(usize::MAX).max_attempts(usize::MAX);
    assert_eq!(
        assert_reconstructs(&expected, ratio(&n, &d), &unreached),
        stats
    );
    // A prime too small for the default initial degree bound clamps it, and
    // `max_primes` is ignored over Z_p.
    let field = Zp64::new(1009);
    for method in [Automatic, BalancedZippel] {
        let settings = settings().method(method).max_primes(1);
        assert_reconstructs_ratio(&field, &x, "x+1", "x+2", &settings);
    }
}

#[test]
fn oracles_may_return_options_or_results() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (n, d) = (poly(&field, &xy, "x^3+y"), poly(&field, &xy, "x*y+2"));
    let settings = settings().seed(5);
    let (option, option_stats) =
        try_reconstruct::<Fraction, _>(&settings, &field, xy.clone(), ratio(&n, &d));
    let (result, result_stats) =
        try_reconstruct::<Fraction, _>(&settings, &field, xy.clone(), |f, p| {
            Ok::<_, String>(ratio(&n, &d)(f, p))
        });
    let option: Result<Fraction, ReconstructionError> = option;
    let result: Result<Fraction, ReconstructionError<String>> = result;
    assert_eq!(option.unwrap(), result.unwrap());
    assert_eq!(option_stats, result_stats);

    // The associated functions accept both as well.
    with_safety_net(|| {
        let option: Fraction = RationalPolynomial::reconstruct(&field, &xy, ratio(&n, &d)).unwrap();
        let result = RationalPolynomial::reconstruct(&field, &xy, |f, p| {
            Ok::<_, String>(ratio(&n, &d)(f, p))
        });
        assert_eq!(result, Ok(option));
    });
}

#[test]
fn oracle_errors_end_the_call() {
    fn check<E: Clone + std::fmt::Debug + PartialEq + Send + Sync>(error: E) {
        let x = vars(&["x"]);
        // Also with a denominator hint, whose oracle wraps the caller's.
        for settings in [settings(), settings().denominator_hint(hint(&x, "x+1"), 2)] {
            let field = Zp64::new(1_000_003);
            let mut calls = 0;
            let (result, stats) =
                try_reconstruct::<Fraction, _>(&settings, &field, x.clone(), |_, _| {
                    calls += 1;
                    Err::<Option<_>, _>(error.clone())
                });
            assert_eq!(
                result.unwrap_err(),
                ReconstructionError::Oracle(error.clone())
            );
            assert_eq!(calls, 1);
            assert_eq!((stats.probes, stats.primes), (1, 1));
            let mut calls = 0;
            let (result, stats) =
                try_reconstruct::<QFraction, _>(&settings, &Z, x.clone(), |_, _| {
                    calls += 1;
                    Err::<Option<_>, _>(error.clone())
                });
            assert_eq!(
                result.unwrap_err(),
                ReconstructionError::Oracle(error.clone())
            );
            assert_eq!(calls, 1);
            assert_eq!((stats.probes, stats.primes), (1, 1));
        }
    }
    check(TestOracleError("no value"));
    // Errors that look like internal signals are returned unchanged as well.
    for error in [
        ReconstructionError::<std::convert::Infallible>::AttemptLimit,
        ReconstructionError::DegreeLimit,
        ReconstructionError::NoValues,
        ReconstructionError::ProbeLimit,
        ReconstructionError::PrimeLimit,
    ] {
        check(error);
    }
    // An error after successful values, here at the second prime, is not
    // followed by another call either.
    let mut primes = Vec::new();
    let mut calls_after_error = 0;
    let (result, _) = try_reconstruct::<QFraction, _>(&settings(), &Z, vars(&["x"]), |f, p| {
        if !primes.contains(&f.get_prime()) {
            primes.push(f.get_prime());
        }
        if primes.len() < 2 {
            return Ok(Some(f.add(&p[0], &f.to_element(7))));
        }
        calls_after_error += 1;
        Err(TestOracleError("second prime"))
    });
    let error = TestOracleError("second prime");
    assert_eq!(result.unwrap_err(), ReconstructionError::Oracle(error));
    assert_eq!(calls_after_error, 1);
}

#[test]
fn a_time_limit_stops_the_reconstruction() {
    use symbolica::poly::reconstruction::BlackBox;
    let x = vars(&["x"]);
    let field = Zp64::new(1_000_003);
    // A limit of zero has passed at the first check, before the first oracle
    // call: over a prime field and over Q, on one core and on several, with a
    // batched oracle, and for several functions.
    for cores in [1, 4] {
        let expired = settings().cores(cores).max_time(Duration::ZERO);
        let (result, stats) =
            try_reconstruct::<Fraction, _>(&expired, &field, x.clone(), unexpected);
        assert_eq!(result, Err(ReconstructionError::TimeLimit));
        assert_eq!(stats.probes, 0);
        let (result, _) = try_reconstruct::<QFraction, _>(&expired, &Z, x.clone(), unexpected);
        assert_eq!(result, Err(ReconstructionError::TimeLimit));
        let mut reconstructor = expired.reconstructor::<Fraction>(&field, x.clone());
        let result = reconstructor.reconstruct(BlackBox::batched(|_| -> Vec<Option<Element>> {
            panic!("unexpected batch")
        }));
        assert_eq!(result, Err(ReconstructionError::TimeLimit));
        assert_eq!(reconstructor.stats().batches, 0);
        let mut reconstructor = expired.reconstructor::<Fraction>(&field, x.clone());
        let result = reconstructor
            .reconstruct_multiple(|_, _| -> Option<Vec<Option<Element>>> { panic!("unexpected") });
        assert_eq!(result, Err(ReconstructionError::TimeLimit));
        let mut reconstructor = Rational::reconstructor()
            .cores(cores)
            .max_time(Duration::ZERO);
        let result = reconstructor.reconstruct(|_, _| -> Option<Element> { panic!("unexpected") });
        assert_eq!(result, Err(ReconstructionError::TimeLimit));
        assert_eq!(reconstructor.stats().probes, 0);
    }

    // The clock starts with each call: a reconstructor whose first call ran
    // out of time succeeds in the next one.
    let limited = settings().max_time(Duration::from_millis(100));
    let mut reconstructor = limited.reconstructor::<Fraction>(&field, x.clone());
    let slow = |f: &Zp64, p: &[Element]| {
        std::thread::sleep(Duration::from_millis(2));
        // No function of a low degree takes these values.
        let hash = (f.from_element(&p[0]) ^ 0x2545_f491).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20;
        Some(f.to_element(hash % f.get_prime()))
    };
    let begin = std::time::Instant::now();
    assert_eq!(
        reconstructor.reconstruct(slow),
        Err(ReconstructionError::TimeLimit)
    );
    assert!(begin.elapsed() < Duration::from_secs(2));
    let probes = reconstructor.stats().probes;
    assert!(probes > 0 && probes <= 51, "{probes}");
    let (n, d) = (poly(&field, &x, "x+1"), poly(&field, &x, "x-3"));
    assert_eq!(
        reconstructor.reconstruct(ratio(&n, &d)),
        Ok(fraction(&n, &d))
    );
}

#[test]
fn unusable_primes_are_skipped_over_q_and_fail_over_a_prime_field() {
    use symbolica::poly::reconstruction::{MAX_CONSECUTIVE_UNUSABLE_PRIMES, OracleValue};

    // Over Q, the first prime is rejected after one call; the reconstruction
    // continues at the next prime and still finds the function.
    let xy = vars(&["x", "y"]);
    let f = q_fraction(&xy, "3*x^2+y/7", "x-2*y+5");
    let mut oracle = q_oracle(&f);
    let mut first = None;
    let mut calls_at_first = 0;
    let (result, stats) = try_reconstruct::<QFraction, _>(&settings(), &Z, xy, |field, point| {
        let prime = field.get_prime();
        if *first.get_or_insert(prime) == prime {
            calls_at_first += 1;
            return OracleValue::UnusablePrime;
        }
        oracle(field, point).map_or(OracleValue::Unusable, OracleValue::Value)
    });
    assert_eq!(result.unwrap(), f);
    assert_eq!((calls_at_first, stats.unusable_primes), (1, 1));

    // An oracle that rejects every prime ends with `PrimeLimit`.
    let mut calls = 0;
    let (result, stats) = try_reconstruct::<QFraction, _>(&settings(), &Z, vars(&["x"]), |_, _| {
        calls += 1;
        OracleValue::<Element>::UnusablePrime
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::PrimeLimit);
    assert_eq!(calls, MAX_CONSECUTIVE_UNUSABLE_PRIMES);
    assert_eq!(stats.unusable_primes, MAX_CONSECUTIVE_UNUSABLE_PRIMES);

    // A candidate whose verification prime is unusable needs another
    // verification prime only, also when no image prime is left: this box
    // fits a single smooth prime.
    let box_size = 5560u64.pow(5);
    let holding = SMOOTH_PRIMES
        .iter()
        .filter(|(p, _, _)| *p < 1 << 63 && *p - 1 > box_size)
        .count();
    assert_eq!(holding, 1);
    let v = numbered_vars(5);
    let p: QPoly = parse!("v0*v1+3*v2^2+v3*v4+5").to_polynomial(&Q, v.clone());
    let bma = settings()
        .method(PolynomialBma)
        .bma_degree_bounds(vec![5559; 5]);
    let mut rejected = None;
    let (result, stats) = try_reconstruct::<QPoly, _>(&bma, &Q, v, |field, point| {
        let prime = field.get_prime();
        let smooth = SMOOTH_PRIMES.iter().any(|(s, _, _)| *s == prime);
        if !smooth && *rejected.get_or_insert(prime) == prime {
            return OracleValue::UnusablePrime;
        }
        let image = p.map_coeff(|c| c.to_finite_field(field), field.clone());
        OracleValue::Value(image.replace_all(point))
    });
    assert_eq!(result.unwrap(), p);
    assert_eq!((stats.primes, stats.unusable_primes), (3, 1));

    // Over a prime field there is no other prime: the call fails at once.
    let mut calls = 0;
    let (result, _) =
        try_reconstruct::<Fraction, _>(&settings(), &field(), vars(&["x"]), |_, _| {
            calls += 1;
            OracleValue::<Element>::UnusablePrime
        });
    assert_eq!(result.unwrap_err(), ReconstructionError::UnusablePrime);
    assert_eq!(calls, 1);
}

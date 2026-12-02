//! Settings validation, limits, termination, oracle values and errors,
//! statistics and resource budgets.
use crate::common::*;

fn unexpected(_: &Zp64, _: &[Element]) -> Option<Element> {
    panic!("unexpected oracle call")
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TestOracleError(&'static str);

/// Reconstruct a `T` from [`unexpected`], and return the error if any.
fn outcome<T: ReconstructionOutput>(
    settings: &Reconstructor,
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
        let run = |oracle: &dyn Fn(&Zp64, &[Element]) -> Option<Element>,
                   settings: &Reconstructor| {
            let calls = Cell::new(0);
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
        let calls = Cell::new(0);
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
    let calls = Cell::new(0);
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
    let calls = Cell::new(0);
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
    let calls = Cell::new(0);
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
    let calls = Cell::new(0);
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
    // An explicit box is never widened: `PolynomialBma` ends after one round of
    // four attempts with at most `2 * 4 + 3` samples each.
    let calls = Cell::new(0);
    let (result, _) =
        try_reconstruct::<Poly, _>(&bma.bma_degree_bounds(vec![3]), &field, x, |f, p| {
            count(&calls, 4 * 11);
            Some(f.pow(&p[0], 5))
        });
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    // `HuMonagan` widens only the degree bound of the last variable.
    let xy = vars(&["x", "y"]);
    let (n, d) = (poly(&field, &xy, "x^5+1"), poly(&field, &xy, "y+3"));
    let calls = Cell::new(0);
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
    let mut reconstructor = settings().method(BalancedZippel).max_degree(2);
    assert_eq!(*reconstructor.stats(), ReconstructionStats::default());
    let calls = Cell::new(0);
    let x7 = |f: &Zp64, p: &[Element]| {
        count(&calls, 10_000);
        Some(f.add(&f.pow(&p[0], 7), &f.one()))
    };
    let result: Result<Fraction, _> = reconstructor.reconstruct(&field, x.clone(), x7);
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
    let result: Result<Fraction, _> = reconstructor.reconstruct(&field, x.clone(), x1);
    assert!(result.is_ok());
    let (_, fresh) = try_reconstruct::<Fraction, _>(
        &settings().method(BalancedZippel).max_degree(2),
        &field,
        x.clone(),
        x1,
    );
    assert_eq!(*reconstructor.stats(), fresh);
    // Also when the settings or the field are rejected before the oracle is
    // called.
    let mut reconstructor = reconstructor.max_probes(0);
    let result: Result<Fraction, _> = reconstructor.reconstruct(&field, x.clone(), x1);
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));
    assert_eq!(*reconstructor.stats(), ReconstructionStats::default());
    let mut reconstructor = settings().method(HuMonagan);
    let result: Result<Fraction, _> = reconstructor.reconstruct(&Zp64::new(1_000_003), x, x1);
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
    let calls = Cell::new(0);
    let mut oracle = q_oracle(&expected);
    let (result, stats) = try_reconstruct::<QFraction, _>(
        &settings.max_probes(total - 1),
        &Z,
        expected.numerator.variables().clone(),
        |f, p| {
            calls.set(calls.get() + 1);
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
    let field = Zp64::new(1_000_003);
    let x = vars(&["x"]);
    let (n, d) = (poly(&field, &x, "x^7+3*x+1"), poly(&field, &x, "x+7"));
    let expected = fraction(&n, &d);
    // An initial degree bound below the degree is widened.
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
        let option: Fraction =
            RationalPolynomial::reconstruct(&field, xy.clone(), ratio(&n, &d)).unwrap();
        let result = RationalPolynomial::reconstruct(&field, xy.clone(), |f, p| {
            Ok::<_, String>(ratio(&n, &d)(f, p))
        });
        assert_eq!(result, Ok(option));
    });
}

#[test]
fn oracle_errors_end_the_call() {
    fn check<E: Clone + std::fmt::Debug + PartialEq>(error: E) {
        let field = Zp64::new(1_000_003);
        let mut calls = 0;
        let (result, stats) =
            try_reconstruct::<Fraction, _>(&settings(), &field, vars(&["x"]), |_, _| {
                calls += 1;
                Err(error.clone())
            });
        assert_eq!(
            result.unwrap_err(),
            ReconstructionError::Oracle(error.clone())
        );
        assert_eq!(calls, 1);
        assert_eq!((stats.probes, stats.primes), (1, 1));
        let mut calls = 0;
        let (result, stats) =
            try_reconstruct::<QFraction, _>(&settings(), &Z, vars(&["x"]), |_, _| {
                calls += 1;
                Err(error.clone())
            });
        assert_eq!(
            result.unwrap_err(),
            ReconstructionError::Oracle(error.clone())
        );
        assert_eq!(calls, 1);
        assert_eq!((stats.probes, stats.primes), (1, 1));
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
fn resource_budgets_stop_the_reconstruction() {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    let x = vars(&["x"]);
    let field = Zp64::new(1_000_003);
    // A budget in the settings applies before the first oracle call.
    let expired = settings().resource_limits(ResourceLimits {
        max_elapsed: Some(Duration::ZERO),
        ..Default::default()
    });
    let elapsed = |error| {
        matches!(
            error,
            ReconstructionError::ResourceLimit(ResourceLimitError::Elapsed { .. })
        )
    };
    let (result, _) = try_reconstruct::<Fraction, _>(&expired, &field, x.clone(), unexpected);
    assert!(elapsed(result.unwrap_err()));
    let (result, _) = try_reconstruct::<QFraction, _>(&expired, &Z, x.clone(), unexpected);
    assert!(elapsed(result.unwrap_err()));

    // An enclosing budget applies too: its memory monitor reports too much
    // memory after the first call.
    let exceeded = |result| {
        matches!(
            result,
            Err(ReconstructionError::ResourceLimit(
                ResourceLimitError::Memory {
                    limit_bytes: 10,
                    ..
                }
            ))
        )
    };
    let memory = ResourceLimits {
        max_process_rss_bytes: Some(10),
        ..Default::default()
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let budget = ResourceBudget::with_memory_monitor(memory, move || {
        Ok(if observed.load(Ordering::SeqCst) == 0 {
            0
        } else {
            11
        })
    });
    let result = budget.run(|| {
        let settings = settings().method(BalancedZippel);
        try_reconstruct::<Fraction, _>(&settings, &field, x.clone(), |f, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            Some(f.one())
        })
        .0
    });
    assert!(exceeded(result.map(|_| ())));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Over Q one enclosing budget covers all prime images: here it is
    // exceeded at the second prime.
    let primes = Arc::new(AtomicUsize::new(0));
    let last_prime = AtomicU64::new(0);
    let observed = primes.clone();
    let budget = ResourceBudget::with_memory_monitor(memory, move || {
        Ok(if observed.load(Ordering::SeqCst) < 2 {
            0
        } else {
            11
        })
    });
    let result = budget.run(|| {
        let settings = settings().method(BalancedZippel);
        try_reconstruct::<QFraction, _>(&settings, &Z, x, |f, _| {
            if last_prime.swap(f.get_prime(), Ordering::SeqCst) != f.get_prime() {
                primes.fetch_add(1, Ordering::SeqCst);
            }
            Some(f.to_element(3))
        })
        .0
    });
    assert!(exceeded(result.map(|_| ())));
    assert_eq!(primes.load(Ordering::SeqCst), 2);
}

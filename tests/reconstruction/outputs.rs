//! The output types: factorized denominators, also with denominator hints,
//! polynomials and exponent types, and the associated functions `reconstruct`
//! of the output types.
use crate::common::*;

type Factorized = FactorizedRationalPolynomial<Zp64, u16>;
type QFactorized = FactorizedRationalPolynomial<IntegerRing, u16>;

/// Whether `a` has the terms of `b`, with another exponent type.
fn same_terms<R: Ring, E: PositiveExponent>(
    a: &MultivariatePolynomial<R, E>,
    b: &MultivariatePolynomial<R, u16>,
) -> bool {
    a.variables() == b.variables()
        && a.coefficients == b.coefficients
        && a.exponents
            .iter()
            .map(|e| e.to_u32())
            .eq(b.exponents.iter().map(|&e| u32::from(e)))
}

/// The multiplicities of the denominator factors of `f`, in increasing order.
fn multiplicities<R: Ring>(f: &FactorizedRationalPolynomial<R, u16>) -> Vec<usize> {
    let mut powers: Vec<_> = f.denominators.iter().map(|(_, power)| *power).collect();
    powers.sort();
    powers
}

/// `first`, followed by the variables `v1`, ..., `v{count - 1}`.
fn sum_of_variables(first: &str, count: usize) -> String {
    (1..count).fold(first.to_string(), |sum, i| format!("{sum}+v{i}"))
}

/// Check that `associated`, an associated function `reconstruct` applied to
/// the oracle it is given, returns what `Reconstructor::new(ring, vars)` returns, with
/// the same oracle calls: the same primes and points in the same order, which
/// any other setting, even another seed, changes.
#[track_caller]
fn assert_uses_the_default_settings<T: ReconstructionOutput + PartialEq + std::fmt::Debug>(
    associated: impl FnOnce(
        &(dyn Fn(&Zp64, &[Element]) -> Option<Element> + Sync),
    ) -> Result<T, ReconstructionError>,
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    oracle: impl FnMut(&Zp64, &[Element]) -> Option<Element> + Send,
) {
    with_safety_net(|| {
        let calls = Mutex::new(Vec::new());
        let oracle = Mutex::new(oracle);
        let result = associated(&|f, p| {
            calls.lock().unwrap().push((f.get_prime(), p.to_vec()));
            (oracle.lock().unwrap())(f, p)
        });
        let calls = calls.into_inner().unwrap();
        let mut default_calls = Vec::new();
        let (expected, stats) =
            try_reconstruct::<T, _>(&Settings::default(), ring, vars.clone(), |f, p| {
                default_calls.push((f.get_prime(), p.to_vec()));
                (oracle.lock().unwrap())(f, p)
            });
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result, expected);
        assert!(
            calls == default_calls && calls.len() == stats.probes,
            "{} and {} calls",
            calls.len(),
            default_calls.len()
        );
    });
}

#[test]
fn factorized_outputs_equal_the_rational_ones() {
    let xy = vars(&["x", "y"]);
    // Denominator hints that are partial, too high or wrong for each function
    // change neither the factors nor their multiplicities.
    let hinted = [("x+1", 3), ("x*y+3", 1), ("y-7", 1)].into_iter().fold(
        settings(),
        |settings, (factor, power)| {
            let factor: MultivariatePolynomial<IntegerRing, u16> =
                parse!(factor).to_polynomial(&Z, xy.clone());
            settings.denominator_hint(factor, power)
        },
    );
    // Over Z_p.
    let field = field();
    // (numerator, denominator, multiplicities of the denominator factors)
    for (num, den, powers) in [
        ("x^2+y", "(x+1)^2*(x*y+3)*(y-2)", &[1, 1, 2][..]),
        ("x^3+y+1", "1", &[]),
        ("0", "1", &[]),
    ] {
        let (n, d) = (poly(&field, &xy, num), poly(&field, &xy, den));
        let settings = settings();
        let (rational, stats) = reconstruct(&field, &xy, ratio(&n, &d), &settings);
        let (factorized, factorized_stats) =
            reconstruct_as::<Factorized>(&field, &xy, ratio(&n, &d), &settings);
        assert_eq!(factorized.to_rational_polynomial(), rational, "{num}/{den}");
        assert_eq!(multiplicities(&factorized), powers, "{factorized}");
        assert_eq!(factorized_stats, stats);
        let (with_hints, _) = reconstruct_as::<Factorized>(&field, &xy, ratio(&n, &d), &hinted);
        assert_eq!(with_hints, factorized, "{num}/{den}");
        if n.is_zero() {
            // The canonical zero.
            assert_eq!(factorized, Factorized::new(&field, xy.clone()));
        }
    }

    // Over Q.
    for (num, den, powers) in [
        ("x/3+y", "(2*x+1)^2*(x*y+3)", &[1, 2][..]),
        ("x+1", "(x*y+3)*(y-7)", &[1, 1]),
        ("(10^30+7)*x+y/5", "1", &[]),
    ] {
        let expected = q_fraction(&xy, num, den);
        let rational = assert_reconstructs_over_q(&expected, &settings());
        let (factorized, factorized_stats, factorized_calls) =
            reconstruct_over_q_as::<QFactorized>(&Z, &xy, q_oracle(&expected), &settings());
        assert_eq!(factorized.to_rational_polynomial(), expected, "{num}/{den}");
        assert_eq!(multiplicities(&factorized), powers, "{factorized}");
        assert_eq!((factorized_stats, factorized_calls), rational);
        let (with_hints, _, _) =
            reconstruct_over_q_as::<QFactorized>(&Z, &xy, q_oracle(&expected), &hinted);
        assert_eq!(with_hints, factorized, "{num}/{den}");
    }
}

#[test]
fn polynomial_outputs_use_bma_where_the_field_allows_it() {
    let xy = vars(&["x", "y"]);
    let num = "3*x^90*y^2+5*x*y^70+7";
    // In a smooth prime field, `Automatic` uses `PolynomialBma`.
    let field = field();
    let stats = assert_reconstructs_polynomial(&field, &xy, num, &settings());
    assert_eq!(stats.selected_methods, [PolynomialBma]);
    assert!(stats.bma_sequences > 0 && stats.probes <= 20, "{stats:?}");
    // In another prime field, and when the explicit box of the BMA methods
    // does not fit the smooth prime, it uses `BalancedZippel`.
    let not_smooth = Zp64::new(1_000_003);
    let stats = assert_reconstructs_polynomial(&not_smooth, &xy, num, &settings());
    assert_eq!(stats.selected_methods, [BalancedZippel]);
    let small = Zp64::new(65537);
    let wide = settings().bma_degree_bounds(vec![300, 300]);
    let stats = assert_reconstructs_polynomial(&small, &xy, "x^7*y+3*y^5+1", &wide);
    assert_eq!(stats.selected_methods, [BalancedZippel]);
    // So it does at degree bounds whose box does not fit, so that the degree
    // bound grows as far as for the rational methods: here beyond the box of
    // 254 in two variables at 65537, and the box of 128 in eight variables.
    for (field, variables, num) in [
        (small, 2, sum_of_variables("v0^300", 2)),
        (field.clone(), 8, sum_of_variables("v0^200", 8)),
    ] {
        let stats =
            assert_reconstructs_polynomial(&field, &numbered_vars(variables), &num, &settings());
        assert_eq!(stats.selected_methods, [BalancedZippel], "{num}");
    }
    // Every rational method reconstructs polynomials as well.
    for method in [HuMonagan, CuytLee, CuytLeePruned, BalancedZippelSeparated] {
        let stats = assert_reconstructs_polynomial(
            &field,
            &xy,
            "x^7*y+3*y^5+1",
            &settings().method(method),
        );
        assert_eq!(stats.selected_methods.len(), 1, "{method:?}");
    }

    // Over Q, `Automatic` uses `PolynomialBma` at the smooth primes.
    let expected = q_fraction(&xy, "x^40*y/3+5/7*y^30+(10^40+3)*x+1", "1");
    let (stats, calls) = assert_reconstructs_polynomial_over_q(&expected, &settings());
    let methods = &stats.selected_methods;
    assert!(
        !methods.is_empty()
            && methods.iter().all(|&m| m == PolynomialBma)
            && stats.successful_images > 1,
        "{stats:?}"
    );
    let smooth = |p: &u64| SMOOTH_PRIMES.iter().any(|(q, _, _)| q == p);
    assert!(calls.keys().all(|p| smooth(p) || *p > 1 << 62), "{calls:?}");
    // An explicit rational method lifts the polynomial as a rational function.
    let (stats, _) =
        assert_reconstructs_polynomial_over_q(&expected, &settings().method(BalancedZippel));
    let methods = &stats.selected_methods;
    assert!(
        !methods.is_empty() && methods.iter().all(|&m| m == BalancedZippel),
        "{stats:?}"
    );
    // In 64 variables no smooth prime below 2^63 holds a box, and the images
    // use the primes and the method of the rational functions.
    let expected = q_fraction(&numbered_vars(64), &sum_of_variables("v0", 64), "1");
    let (stats, calls) = assert_reconstructs_polynomial_over_q(&expected, &settings());
    let methods = &stats.selected_methods;
    assert!(
        !methods.is_empty() && methods.iter().all(|&m| m == BalancedZippel),
        "{stats:?}"
    );
    assert!(calls.keys().all(|p| *p > 1 << 61), "{calls:?}");
}

#[test]
fn automatic_alternates_bma_with_balanced_zippel_for_polynomials() {
    // Polynomials with more terms than the first budget of 2 (128 + 1) + 3
    // samples take several turns. Since the BMA sequence goes first and
    // balanced Zippel never gets more probes than it, `Automatic` needs at
    // most twice the probes of `PolynomialBma`, whichever finishes first.
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let mut sparse = poly(&field, &xyz, "0");
    for i in 0..300u16 {
        let exponents = [(7 * i) % 31, (13 * i) % 29, (5 * i) % 23];
        sparse.append_monomial(field.to_element(u64::from(i) + 1), &exponents);
    }
    let dense = poly(&field, &xyz, "(x+2*y+3*z+4)^8");
    assert!(sparse.nterms() == 300 && dense.nterms() == 165);
    let one = sparse.one();
    for p in [&sparse, &dense] {
        let bma = assert_reconstructs(p, ratio(p, &one), &settings().method(PolynomialBma));
        let automatic = assert_reconstructs(p, ratio(p, &one), &settings());
        assert!(automatic.probes <= 2 * bma.probes, "{automatic:?}, {bma:?}");
        // Here BMA finishes first, with the samples of the explicit method.
        assert_eq!(automatic.selected_methods, [PolynomialBma]);
        assert_eq!(automatic.bma_sequences, 1);
    }
}

#[test]
fn rational_functions_are_not_polynomials() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (n, d) = (poly(&field, &xy, "x+y"), poly(&field, &xy, "x*y+3"));
    let not_a_polynomial = |result: Result<(), ReconstructionError>| {
        result == Err(ReconstructionError::NotAPolynomial)
    };
    // A rational method finds the denominator.
    let (result, stats) = try_reconstruct::<Poly, _>(
        &settings().method(BalancedZippel),
        &field,
        xy.clone(),
        ratio(&n, &d),
    );
    assert!(not_a_polynomial(result.map(|_| ())));
    assert_eq!(stats.selected_methods, [BalancedZippel]);
    let not_smooth = Zp64::new(1_000_003);
    let (n_small, d_small) = (
        poly(&not_smooth, &xy, "x+y"),
        poly(&not_smooth, &xy, "x*y+3"),
    );
    let oracle = ratio(&n_small, &d_small);
    let result = try_reconstruct::<Poly, _>(&settings(), &not_smooth, xy.clone(), oracle).0;
    assert!(not_a_polynomial(result.map(|_| ())));
    let f = q_fraction(&xy, "x+y", "x*y+3");
    let (result, stats) =
        try_reconstruct::<QPoly, _>(&settings().method(CuytLee), &Q, xy.clone(), q_oracle(&f));
    assert!(not_a_polynomial(result.map(|_| ())));
    assert_eq!(stats.selected_methods, [CuytLee], "{stats:?}");

    // So does `Automatic` in a smooth prime field, by default: in the first
    // attempt, after one turn of the BMA sequence and one of `BalancedZippel`,
    // each with a budget of 2 (128 + 1) + 3 probes.
    let budget = 2 * (128 + 1) + 3;
    let x = vars(&["x"]);
    let (one, x1) = (poly(&field, &x, "1"), poly(&field, &x, "x+1"));
    let rational: [(
        &Arc<Vec<PolyVariable>>,
        &(dyn Fn(&Zp64, &[Element]) -> Option<Element> + Sync),
    ); 2] = [(&xy, &ratio(&n, &d)), (&x, &ratio(&one, &x1))];
    for (vars, oracle) in rational {
        let calls = Calls::new();
        let (result, stats) =
            try_reconstruct::<Poly, _>(&settings(), &field, vars.clone(), |f, p| {
                count(&calls, 2 * budget);
                oracle(f, p)
            });
        assert!(not_a_polynomial(result.map(|_| ())));
        assert_eq!(stats.probes, calls.get());
        assert_eq!(stats.attempts, 1);
        assert_eq!(stats.selected_methods, [BalancedZippel]);
    }
    // Over Q, already at the first prime image.
    let calls = Calls::new();
    let mut oracle = q_oracle(&f);
    let (result, stats) = try_reconstruct::<QPoly, _>(&settings(), &Q, xy.clone(), |f, p| {
        count(&calls, 2 * budget);
        oracle(f, p)
    });
    assert!(not_a_polynomial(result.map(|_| ())));
    assert_eq!((stats.primes, stats.successful_images), (1, 1));
    // Also when the coefficients would need many primes.
    let f = q_fraction(&xy, "10^300*x+y", "x*y+3");
    let (result, stats) = try_reconstruct::<QPoly, _>(
        &settings().method(BalancedZippel),
        &Q,
        xy.clone(),
        q_oracle(&f),
    );
    assert!(not_a_polynomial(result.map(|_| ())));
    assert_eq!((stats.primes, stats.successful_images), (1, 1));

    // An explicit `PolynomialBma` does not check this: it fails to fit a
    // polynomial, and a degree cap bounds the work.
    let bma = settings().method(PolynomialBma).max_degree(8);
    let calls = Calls::new();
    let (result, stats) = try_reconstruct::<Poly, _>(&bma, &field, xy.clone(), |f, p| {
        count(&calls, 10_000);
        ratio(&n, &d)(f, p)
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    assert_eq!(stats.probes, calls.get());
    // Over Q every image fails that way.
    let f = q_fraction(&xy, "x+y", "x*y+3");
    let calls = Calls::new();
    let mut oracle = q_oracle(&f);
    let (result, stats) = try_reconstruct::<QPoly, _>(&bma, &Q, xy, |field, p| {
        count(&calls, 40_000);
        oracle(field, p)
    });
    assert_eq!(result.unwrap_err(), ReconstructionError::PrimeLimit);
    assert_eq!((stats.primes, stats.successful_images), (4, 0));
}

#[test]
fn associated_functions_use_the_default_settings() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (n, d) = (
        poly(&field, &xy, "x^3+y"),
        poly(&field, &xy, "(x+1)*(x*y+2)"),
    );
    assert_uses_the_default_settings::<Fraction>(
        |oracle| RationalPolynomial::reconstruct(&field, &xy, oracle),
        &field,
        &xy,
        ratio(&n, &d),
    );
    assert_uses_the_default_settings::<Factorized>(
        |oracle| FactorizedRationalPolynomial::reconstruct(&field, &xy, oracle),
        &field,
        &xy,
        ratio(&n, &d),
    );
    assert_uses_the_default_settings::<Poly>(
        |oracle| MultivariatePolynomial::reconstruct(&field, &xy, oracle),
        &field,
        &xy,
        ratio(&n, &n.one()),
    );

    let f = q_fraction(&xy, "x^3/7+y", "(x+1)*(x*y+2)");
    assert_uses_the_default_settings::<QFraction>(
        |oracle| RationalPolynomial::reconstruct(&Z, &xy, oracle),
        &Z,
        &xy,
        q_oracle(&f),
    );
    assert_uses_the_default_settings::<QFactorized>(
        |oracle| FactorizedRationalPolynomial::reconstruct(&Z, &xy, oracle),
        &Z,
        &xy,
        q_oracle(&f),
    );
    let p = q_fraction(&xy, "x^3/7+y", "3");
    assert_uses_the_default_settings::<QPoly>(
        |oracle| MultivariatePolynomial::reconstruct(&Q, &xy, oracle),
        &Q,
        &xy,
        q_oracle(&p),
    );
}

#[test]
fn the_ring_argument_determines_the_coefficient_ring_of_the_output() {
    // Neither `Reconstructor::new` with an annotation of the result nor the
    // associated functions `reconstructor` name the coefficient ring.
    let field = field();
    let x = vars(&["x"]);
    let (one, x1) = (poly(&field, &x, "1"), poly(&field, &x, "x+1"));
    let f = q_fraction(&x, "1", "x+1");
    let p = q_fraction(&x, "x/3+1", "1");
    with_safety_net(|| {
        let r: RationalPolynomial<_, u16> = Reconstructor::new(&field, &x)
            .reconstruct(ratio(&one, &x1))
            .unwrap();
        assert_eq!(r, fraction(&one, &x1));
        let r: FactorizedRationalPolynomial<_, u16> = Reconstructor::new(&Z, &x)
            .reconstruct(q_oracle(&f))
            .unwrap();
        assert_eq!(r.denominators.len(), 1);
        let r: MultivariatePolynomial<_, u16> = Reconstructor::new(&Q, &x)
            .reconstruct(q_oracle(&p))
            .unwrap();
        assert_eq!(r, q_polynomial(&p));

        let r = RationalPolynomial::<_, u16>::reconstructor(&Z, &x)
            .reconstruct(q_oracle(&f))
            .unwrap();
        assert_eq!(r, f);
        let r = FactorizedRationalPolynomial::<_, u16>::reconstructor(&field, &x)
            .reconstruct(ratio(&one, &x1))
            .unwrap();
        assert_eq!(r.denominators.len(), 1);
        let r = MultivariatePolynomial::<_, u16>::reconstructor(&field, &x)
            .reconstruct(ratio(&x1, &one))
            .unwrap();
        assert_eq!(r, x1);
    });
}

#[test]
fn narrow_exponent_types_cap_the_degree_bound() {
    let field = field();
    let x = vars(&["x"]);
    let xy = vars(&["x", "y"]);
    // Wider exponents give the same terms.
    let (n, d) = (
        poly(&field, &xy, "x^300+y^2"),
        poly(&field, &xy, "x*y^40+1"),
    );
    let (narrow, stats) = reconstruct(&field, &xy, ratio(&n, &d), &settings());
    let (wide, wide_stats) =
        reconstruct_as::<RationalPolynomial<Zp64, u32>>(&field, &xy, ratio(&n, &d), &settings());
    assert!(
        same_terms(&wide.numerator, &narrow.numerator)
            && same_terms(&wide.denominator, &narrow.denominator)
    );
    assert_eq!(wide_stats, stats);
    let f = q_fraction(&xy, "x^300/3+y^2", "x*y^40+1");
    let (wide, _, _) = reconstruct_over_q_as::<RationalPolynomial<IntegerRing, u32>>(
        &Z,
        &xy,
        q_oracle(&f),
        &settings(),
    );
    assert!(
        same_terms(&wide.numerator, &f.numerator) && same_terms(&wide.denominator, &f.denominator)
    );

    // `u8` holds degree 255: the degree bound is capped there.
    let (n, d) = (poly(&field, &x, "x^200+1"), poly(&field, &x, "x+3"));
    let (narrow, _) =
        reconstruct_as::<RationalPolynomial<Zp64, u8>>(&field, &x, ratio(&n, &d), &settings());
    assert!(same_terms(&narrow.numerator, &n) && same_terms(&narrow.denominator, &d));
    let x300 = |f: &Zp64, p: &[Element]| Some(f.add(&f.pow(&p[0], 300), &f.one()));
    // `u16` holds degree 300, `u8` does not.
    reconstruct(&field, &x, x300, &settings());
    let (result, stats) =
        try_reconstruct::<RationalPolynomial<Zp64, u8>, _>(&settings(), &field, x.clone(), x300);
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    // The first attempt exceeds the bound 128 and is repeated at the bound
    // 255 with the same samples; three more attempts fail there.
    assert_eq!(stats.attempts, 5, "{stats:?}");
    let (result, _) = try_reconstruct::<MultivariatePolynomial<Zp64, u8>, _>(
        &settings(),
        &field,
        x.clone(),
        x300,
    );
    assert_eq!(result.unwrap_err(), ReconstructionError::DegreeLimit);
    // The Cuyt–Lee methods bound the total degree, which may reach the
    // largest exponent once per variable.
    let n = poly(&field, &xy, "x^200*y^200+1");
    for method in [CuytLee, CuytLeePruned] {
        let (narrow, stats) = reconstruct_as::<MultivariatePolynomial<Zp64, u8>>(
            &field,
            &xy,
            ratio(&n, &n.one()),
            &settings().method(method),
        );
        assert!(same_terms(&narrow, &n), "{method:?}");
        assert_eq!(stats.selected_methods, [method]);
    }
    // An explicit box of the BMA methods must fit the exponent type.
    let x280 = |f: &Zp64, p: &[Element]| Some(f.pow(&p[0], 280));
    let bounds = settings().bma_degree_bounds(vec![300]);
    for settings in [bounds.clone(), bounds.clone().method(PolynomialBma)] {
        let (result, stats) = try_reconstruct::<MultivariatePolynomial<Zp64, u8>, _>(
            &settings,
            &field,
            x.clone(),
            x280,
        );
        assert!(
            matches!(result, Err(ReconstructionError::InvalidSettings(_))),
            "{result:?}"
        );
        assert_eq!(stats.probes, 0);
        let (result, _) = try_reconstruct::<Poly, _>(&settings, &field, x.clone(), x280);
        assert_eq!(result.unwrap(), poly(&field, &x, "x^280"));
    }
    // Over Q, every image fails.
    let f = q_fraction(&x, "x^300+1", "1");
    let (result, stats) =
        try_reconstruct::<RationalPolynomial<IntegerRing, u8>, _>(&settings(), &Z, x, q_oracle(&f));
    assert_eq!(result.unwrap_err(), ReconstructionError::PrimeLimit);
    assert_eq!((stats.primes, stats.successful_images), (4, 0));
}

#[test]
fn the_variables_take_the_forms_of_to_polynomial() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (n, d) = (poly(&field, &xy, "x^2+3*y"), poly(&field, &xy, "x*y+1"));
    let expected = fraction(&n, &d);
    let (x, y) = symbol!("x", "y");
    with_safety_net(|| {
        let results = [
            Reconstructor::new(&field, (x, y)).reconstruct(ratio(&n, &d)),
            Fraction::reconstructor(&field, [x, y]).reconstruct(ratio(&n, &d)),
            Fraction::reconstruct(&field, vec![parse!("x"), parse!("y")], ratio(&n, &d)),
            Fraction::reconstruct(&field, &xy, ratio(&n, &d)),
        ];
        for result in results {
            assert_eq!(result, Ok(expected.clone()));
        }
    });

    // No variables to discover, and an atom that is not a variable, fail as
    // invalid settings before the oracle is called.
    let unexpected = |_: &Zp64, _: &[Element]| -> Option<Element> { panic!("oracle called") };
    let message = |result: Result<Fraction, ReconstructionError>| match result {
        Err(ReconstructionError::InvalidSettings(message)) => message,
        other => panic!("expected InvalidSettings, got {other:?}"),
    };
    assert!(message(Fraction::reconstruct(&field, (), unexpected)).contains("discovered"));
    let mut reconstructor = Fraction::reconstructor(&field, vec![parse!("x"), parse!("x+1")]);
    assert!(message(reconstructor.reconstruct(unexpected)).contains("Cannot convert 1+x"));
    assert_eq!(*reconstructor.stats(), ReconstructionStats::default());
}

//! Several functions reconstructed at once from one oracle. Compare results
//! and costs with separate calls, exercise shared and dedicated verification,
//! and test how individual failures, unusable primes and hints affect a call.
use crate::common::*;
use symbolica::poly::reconstruction::{MAX_CONSECUTIVE_UNUSABLE_PRIMES, OracleValue};

/// The oracle of one function.
type Oracle<'a> = Box<dyn FnMut(&Zp64, &[Element]) -> Option<Element> + Send + 'a>;

/// The method of `reconstruct_multiple` for rational functions when the
/// settings ask for `Automatic`.
const MULTIPLE_AUTOMATIC: ReconstructionMethod = BalancedZippel;

/// `settings` with the method that `method` resolves to in a call of
/// `reconstruct_multiple` with rational outputs.
fn alone(settings: &Settings, method: ReconstructionMethod) -> Settings {
    let resolved = if method == Automatic {
        MULTIPLE_AUTOMATIC
    } else {
        method
    };
    settings.clone().method(resolved)
}

/// An oracle of `f` over its prime field.
fn zp_oracle(f: &Fraction) -> Oracle<'_> {
    Box::new(ratio(&f.numerator, &f.denominator))
}

/// An oracle of the polynomial `p` over its prime field.
fn poly_oracle(p: &Poly) -> Oracle<'_> {
    Box::new(move |_, x| Some(p.replace_all(x)))
}

/// An oracle of `f` over Q.
fn over_q(f: &QFraction) -> Oracle<'_> {
    Box::new(q_oracle(f))
}

/// The values of `functions` at `point`, `None` for each one with a pole
/// there.
fn values_of(functions: &[Fraction], field: &Zp64, point: &[Element]) -> Vec<Option<Element>> {
    functions
        .iter()
        .map(|f| ratio(&f.numerator, &f.denominator)(field, point))
        .collect()
}

/// The values of `functions` over Q at `point` modulo the prime of `field`.
fn q_values_of(functions: &[QFraction], field: &Zp64, point: &[Element]) -> Vec<Option<Element>> {
    functions
        .iter()
        .map(|f| q_oracle(f)(field, point))
        .collect()
}

/// `expression` with integer coefficients, as a denominator hint.
fn hint(
    vars: &Arc<Vec<PolyVariable>>,
    expression: &str,
) -> MultivariatePolynomial<IntegerRing, u16> {
    parse!(expression).to_polynomial(&Z, vars.clone())
}

/// The oracle calls of one call.
#[derive(Default)]
struct Log {
    /// Every point with its prime.
    points: HashSet<(u64, Vec<Element>)>,
    /// The primes in the order of their first call.
    primes: Vec<u64>,
}

impl Log {
    /// Record a call at `point` modulo the prime of `field`, and check that
    /// the oracle has not been called there before and that the prime is the
    /// current one or a new one: the oracle never comes back to a prime once
    /// the next one has started.
    #[track_caller]
    fn record(&mut self, field: &Zp64, point: &[Element]) {
        let prime = field.get_prime();
        if self.primes.last() != Some(&prime) {
            assert!(
                !self.primes.contains(&prime),
                "the oracle came back to the prime {prime} after {:?}",
                self.primes
            );
            self.primes.push(prime);
        }
        assert!(
            self.points.insert((prime, point.to_vec())),
            "repeated oracle call at {point:?} modulo {prime}"
        );
    }

    /// Check that `stats` count the calls as `probes` and list their primes,
    /// in order, as `used_primes`.
    #[track_caller]
    fn check(&self, stats: &ReconstructionStats) {
        assert_eq!(stats.probes, self.points.len(), "{stats:?}");
        assert_eq!(stats.used_primes, self.primes, "{stats:?}");
        assert_eq!(stats.primes, self.primes.len(), "{stats:?}");
    }
}

/// `reconstruct_multiple` of the functions `order` of `oracles` with
/// `reconstructor`, with every oracle call checked (see [`Log`]). The call
/// must succeed as a whole.
#[track_caller]
fn joint<T: ReconstructionOutput>(
    reconstructor: &mut Reconstructor<T>,
    oracles: &mut [Oracle<'_>],
    order: &[usize],
) -> Vec<Result<T, ReconstructionError>> {
    let mut log = Log::default();
    let results = reconstructor
        .reconstruct_multiple(shared(|field, point| {
            log.record(field, point);
            order
                .iter()
                .map(|&i| oracles[i](field, point))
                .collect::<Vec<_>>()
        }))
        .unwrap_or_else(|error| panic!("{error}"));
    log.check(reconstructor.stats());
    assert_eq!(results.len(), order.len());
    assert_eq!(reconstructor.output_stats().len(), order.len());
    results
}

// For these examples only the final check can use a different prime.
// Keep comparing every counter and all the primes used for lifting.
#[track_caller]
fn assert_same_work(joint: &ReconstructionStats, single: &ReconstructionStats) {
    let mut expected = single.clone();
    if let (Some(check), Some(&actual)) =
        (expected.used_primes.last_mut(), joint.used_primes.last())
    {
        *check = actual;
    }
    assert_eq!(joint, &expected);
}

/// Reconstruct each function of `oracles` alone with `settings`: the result
/// and the work of each.
fn one_by_one<T: ReconstructionOutput>(
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    oracles: &mut [Oracle<'_>],
    settings: &Settings,
) -> (
    Vec<Result<T, ReconstructionError>>,
    Vec<ReconstructionStats>,
) {
    oracles
        .iter_mut()
        .map(|oracle| try_reconstruct::<T, _>(settings, ring, vars.clone(), |f, p| oracle(f, p)))
        .unzip()
}

/// The work of a call without the methods, which list those of the
/// functions in the order of the functions.
fn without_methods(stats: &ReconstructionStats) -> ReconstructionStats {
    let mut stats = stats.clone();
    stats.selected_methods.clear();
    stats
}

/// Reconstruct each function of `oracles` alone with the settings `alone`,
/// and all of them together with `settings`, whose method for several
/// functions is that of `alone`, and check that
///
/// - each function gives the same result with the same work in these
///   examples, allowing the final check to share an image prime;
/// - the joint call makes no fewer oracle calls than the costliest function
///   alone, at most half again as many, and fewer than all functions alone
///   together;
/// - with the functions reversed, the results and the work of each function
///   are those of the first call, reversed, and the call does the same work;
/// - without every second function, the others do the same work.
///
/// Returns the results, and the work of the joint call and of each function.
#[track_caller]
fn assert_shares<T>(
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    oracles: &mut [Oracle<'_>],
    settings: &Settings,
    alone: &Settings,
) -> (Vec<T>, ReconstructionStats, Vec<ReconstructionStats>)
where
    T: ReconstructionOutput + PartialEq + std::fmt::Debug,
{
    let (singles, single_stats) = one_by_one::<T>(ring, vars, oracles, alone);
    let singles: Vec<T> = singles.into_iter().map(Result::unwrap).collect();
    let order: Vec<usize> = (0..oracles.len()).collect();
    let mut forward = settings.reconstructor::<T>(ring, vars.clone());
    let results: Vec<T> = joint(&mut forward, oracles, &order)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    assert_eq!(results, singles);
    for (joint, single) in forward.output_stats().iter().zip(&single_stats) {
        assert_same_work(joint, single);
    }

    let calls = forward.stats().probes;
    let largest = single_stats.iter().map(|s| s.probes).max().unwrap();
    let sum: usize = single_stats.iter().map(|s| s.probes).sum();
    assert!(
        largest <= calls && 2 * calls <= 3 * largest && calls < sum,
        "{calls} oracle calls, {largest} for the costliest function, {sum} for all"
    );

    let reversed: Vec<usize> = order.iter().rev().copied().collect();
    let mut backward = settings.reconstructor::<T>(ring, vars.clone());
    let mut results_reversed: Vec<T> = joint(&mut backward, oracles, &reversed)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    results_reversed.reverse();
    assert_eq!(results_reversed, results);
    let mut stats_reversed = backward.output_stats().to_vec();
    stats_reversed.reverse();
    assert_eq!(stats_reversed, forward.output_stats());
    assert_eq!(
        without_methods(backward.stats()),
        without_methods(forward.stats())
    );

    let kept: Vec<usize> = order.iter().copied().filter(|i| i % 2 == 1).collect();
    let mut fewer = settings.reconstructor::<T>(ring, vars.clone());
    let results_kept = joint(&mut fewer, oracles, &kept);
    for ((result, stats), &i) in results_kept
        .into_iter()
        .zip(fewer.output_stats())
        .zip(&kept)
    {
        assert_eq!(result.as_ref(), Ok(&results[i]));
        assert_same_work(stats, &single_stats[i]);
    }
    (
        results,
        forward.stats().clone(),
        forward.output_stats().to_vec(),
    )
}

/// Reconstruct the functions of `oracles` together and alone with
/// `settings`, and check that each has the result and does the work it has
/// alone, failures included. Returns the results and the work of each.
#[track_caller]
fn assert_isolated<T: ReconstructionOutput + PartialEq + std::fmt::Debug>(
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    oracles: &mut [Oracle<'_>],
    settings: &Settings,
) -> (
    Vec<Result<T, ReconstructionError>>,
    Vec<ReconstructionStats>,
) {
    let (singles, single_stats) = one_by_one::<T>(ring, vars, oracles, settings);
    let mut reconstructor = settings.reconstructor::<T>(ring, vars.clone());
    let order: Vec<_> = (0..oracles.len()).collect();
    let results = joint(&mut reconstructor, oracles, &order);
    assert_eq!(results, singles);
    for (joint, single) in reconstructor.output_stats().iter().zip(&single_stats) {
        assert_same_work(joint, single);
    }
    (results, reconstructor.output_stats().to_vec())
}

#[test]
fn thiele_batch_matches_shared_univariate_probes() {
    let f = field();
    let x = vars(&["x"]);
    let functions = [("5", "1"), ("x^3+1", "1"), ("x^4+2*x+1", "3*x^3+x+7")]
        .map(|(p, q)| fraction(&poly(&f, &x, p), &poly(&f, &x, q)));
    let mut batch = ThieleInterpolator::with_width(&f, functions.len());
    let mut reconstructor = settings()
        .method(CuytLee)
        .degree_race(false)
        .seed(42)
        .reconstructor::<Fraction>(&f, x);
    let results = reconstructor
        .reconstruct_multiple(shared(|field, point| {
            let values = values_of(&functions, field, point);
            batch.push_optional_row(point[0], &values).unwrap();
            values
        }))
        .unwrap();
    assert_eq!(results, functions.map(Ok));
    assert!(batch.is_done());
    for (i, result) in results.iter().enumerate() {
        let result = result.as_ref().unwrap();
        let (p, q) = batch.result(i).unwrap();
        assert_eq!(
            p,
            result
                .numerator
                .to_univariate_from_univariate(0)
                .coefficients()
        );
        assert_eq!(
            q,
            result
                .denominator
                .to_univariate_from_univariate(0)
                .coefficients()
        );
    }
}

#[test]
fn functions_with_common_factors_share_probes_over_a_prime_field() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let f = |num: &str, den: &str| fraction(&poly(&field, &xyz, num), &poly(&field, &xyz, den));
    let functions = [
        f("x^2+3*y*z", "(x+y+1)^2*(z-2)"),
        f("y^3-x", "(x+y+1)*(x*z+5)"),
        f("7", "(z-2)*(x*z+5)^2"),
        // A polynomial among rational functions.
        f("x*y*z+2*z^4", "1"),
    ];
    // `Automatic` becomes `BalancedZippel` for rational functions, also with
    // two functions, those left when every second one is dropped.
    for method in [Automatic, BalancedZippel, CuytLee] {
        let mut oracles: Vec<_> = functions.iter().map(zp_oracle).collect();
        let settings = settings().method(method);
        let alone = alone(&settings, method);
        let (results, stats, _) =
            assert_shares::<Fraction>(&field, &xyz, &mut oracles, &settings, &alone);
        assert_eq!(results, functions);
        // A single round, at the prime of the field.
        assert_eq!(stats.used_primes, [field.get_prime()]);
    }

    // Polynomial outputs keep `Automatic`, whose two methods draw their
    // points in the same box for every function.
    let polynomials = ["x^20*y+3*z^7", "x^2+y", "x*y*z+z^9+1", "5"].map(|p| poly(&field, &xyz, p));
    let mut oracles: Vec<_> = polynomials.iter().map(poly_oracle).collect();
    let (results, _, _) =
        assert_shares::<Poly>(&field, &xyz, &mut oracles, &settings(), &settings());
    assert_eq!(results, polynomials);

    // Factorized outputs factor each denominator on its own.
    let mut oracles: Vec<_> = functions[..3].iter().map(zp_oracle).collect();
    let settings = settings().method(CuytLee);
    let (results, _, _) = assert_shares::<FactorizedRationalPolynomial<Zp64, u16>>(
        &field,
        &xyz,
        &mut oracles,
        &settings,
        &settings,
    );
    let factors: Vec<_> = results.iter().map(|r| r.denominators.len()).collect();
    assert_eq!(factors, [2, 2, 2]);
}

#[test]
fn functions_over_q_share_primes_and_probes() {
    let xy = vars(&["x", "y"]);
    let functions = [
        q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)"),
        q_fraction(&xy, "x*y-11/13", "(x+y+3)^2"),
        q_fraction(&xy, "y^2+5", "(2*x-5)*(y+7)"),
        q_fraction(&xy, "98765432109876543210*x+y^3", "(y+7)*(x+y+3)"),
    ];
    for method in [BalancedZippel, CuytLee] {
        let mut oracles: Vec<_> = functions.iter().map(over_q).collect();
        let settings = settings().method(method);
        let (results, stats, outputs) =
            assert_shares::<QFraction>(&Z, &xy, &mut oracles, &settings, &settings);
        assert_eq!(results, functions);
        // The call uses the union of the primes reported by its outputs.
        let mut primes: Vec<u64> = outputs
            .iter()
            .flat_map(|s| s.used_primes.iter().copied())
            .collect();
        primes.sort_unstable();
        primes.dedup();
        let mut used = stats.used_primes.clone();
        used.sort_unstable();
        assert_eq!(used, primes, "{method:?}");
        assert!(stats.primes < outputs.iter().map(|s| s.primes).sum::<usize>());
    }

    // Polynomials over Q, and factorized denominators over Q.
    let polynomials = [
        q_fraction(&xy, "x^20*y+3*y^7/5", "1"),
        q_fraction(&xy, "x*y+123456789012345678901", "1"),
        q_fraction(&xy, "y^9-x^3*y^4+2", "1"),
    ];
    let mut oracles: Vec<_> = polynomials.iter().map(over_q).collect();
    let (results, _, _) = assert_shares::<QPoly>(&Q, &xy, &mut oracles, &settings(), &settings());
    assert_eq!(results, polynomials.each_ref().map(q_polynomial));

    let mut oracles: Vec<_> = functions[1..].iter().map(over_q).collect();
    let (results, _, _) = assert_shares::<FactorizedRationalPolynomial<IntegerRing, u16>>(
        &Z,
        &xy,
        &mut oracles,
        &settings(),
        &alone(&settings(), Automatic),
    );
    let factors: Vec<_> = results.iter().map(|r| r.denominators.len()).collect();
    assert_eq!(factors, [1, 2, 2]);
}

#[test]
fn one_function_does_the_work_of_reconstruct() {
    // With one function, `reconstruct_multiple` with `method` does what
    // `reconstruct` does with `settings`, which have the method `method`
    // becomes: the same results, oracle calls and statistics. So `Automatic`
    // becomes `BalancedZippel` for one rational function as for several.
    #[track_caller]
    fn check<T: ReconstructionOutput + PartialEq + std::fmt::Debug>(
        ring: &T::Ring,
        vars: &Arc<Vec<PolyVariable>>,
        oracle: &mut Oracle<'_>,
        settings: &Settings,
        method: ReconstructionMethod,
    ) {
        let mut one = settings.reconstructor::<T>(ring, vars.clone());
        let result = one.reconstruct(shared(|f, p| oracle(f, p))).unwrap();
        // `reconstruct` reports its only function as the call.
        assert_eq!(one.output_stats(), [one.stats().clone()]);
        let mut multiple = settings
            .clone()
            .method(method)
            .reconstructor::<T>(ring, vars.clone());
        let results = joint(&mut multiple, std::slice::from_mut(oracle), &[0]);
        assert_eq!(results, [Ok(result)]);
        assert_eq!(multiple.stats(), one.stats());
        assert_eq!(multiple.output_stats(), one.output_stats());
    }

    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let f = fraction(
        &poly(&field, &xyz, "x^3*y+3*y*z-1"),
        &poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    let xy = vars(&["x", "y"]);
    let g = q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)");
    for method in [Automatic, CuytLee, BalancedZippelSeparated] {
        let settings = alone(&settings(), method);
        check::<Fraction>(&field, &xyz, &mut zp_oracle(&f), &settings, method);
        check::<QFraction>(&Z, &xy, &mut over_q(&g), &settings, method);
    }
    let p = poly(&field, &xyz, "x^20*y+3*z^7");
    check::<Poly>(&field, &xyz, &mut poly_oracle(&p), &settings(), Automatic);

    // Also when the oracle declares the second prime, a verification prime,
    // unusable, which `reconstruct` accepts as an `OracleValue` too.
    let unusable_second = || {
        let mut oracle = q_oracle(&g);
        let mut primes = Vec::new();
        move |field: &Zp64, point: &[Element]| {
            if primes.last() != Some(&field.get_prime()) {
                primes.push(field.get_prime());
            }
            if primes.len() == 2 {
                return OracleValue::UnusablePrime;
            }
            oracle(field, point).map_or(OracleValue::Unusable, OracleValue::Value)
        }
    };
    let settings = alone(&settings(), Automatic);
    let mut one = settings.reconstructor::<QFraction>(&Z, xy.clone());
    assert_eq!(one.reconstruct(unusable_second()).unwrap(), g);
    assert_eq!(one.stats().unusable_primes, 1);
    let mut multiple = settings
        .method(Automatic)
        .reconstructor::<QFraction>(&Z, xy.clone());
    let mut oracle = unusable_second();
    let results = multiple
        .reconstruct_multiple(shared(|field, point| match oracle(field, point) {
            OracleValue::Value(value) => OracleValue::Value(vec![Some(value)]),
            OracleValue::Unusable => OracleValue::Value(vec![None]),
            _ => OracleValue::UnusablePrime,
        }))
        .unwrap();
    assert_eq!(results, [Ok(g.clone())]);
    assert_eq!(multiple.stats(), one.stats());
    assert_eq!(multiple.output_stats(), one.output_stats());
}

#[test]
fn a_failing_function_leaves_the_others_alone() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let f = |num: &str, den: &str| fraction(&poly(&field, &xyz, num), &poly(&field, &xyz, den));
    let functions = [
        f("x^2+3*y*z", "(x+y+1)^2*(z-2)"),
        // Beyond the degree cap.
        f("x^30*y+z", "x*z+5"),
        f("y^3-x", "(x+y+1)*(x*z+5)"),
        // More terms, and so more points, than the others.
        f("(x+y+z+1)^6", "(x+y+1)*(z-2)"),
    ];
    let mut oracles: Vec<_> = functions.iter().map(zp_oracle).collect();
    // A function without values.
    oracles.push(Box::new(|_, _| None));
    let settings = settings().method(BalancedZippel).max_degree(20);
    let (results, _) = assert_isolated::<Fraction>(&field, &xyz, &mut oracles, &settings);
    assert_eq!(results[0].as_ref(), Ok(&functions[0]));
    assert_eq!(results[1], Err(ReconstructionError::DegreeLimit));
    assert_eq!(results[2].as_ref(), Ok(&functions[2]));
    assert_eq!(results[3].as_ref(), Ok(&functions[3]));
    assert_eq!(results[4], Err(ReconstructionError::NoValues));

    // `max_probes` limits each function by itself: the one with the most
    // points fails, and the others count the points they share with it.
    let mut oracles: Vec<_> = [0, 2, 3].map(|i| zp_oracle(&functions[i])).into();
    let (_, stats) = assert_isolated::<Fraction>(&field, &xyz, &mut oracles, &settings);
    let limit = stats[0].probes.max(stats[1].probes);
    assert!(stats[2].probes > limit, "{stats:?}");
    let limited = settings.clone().max_probes(limit);
    let (results, stats) = assert_isolated::<Fraction>(&field, &xyz, &mut oracles, &limited);
    assert!(results[..2].iter().all(Result::is_ok));
    assert_eq!(results[2], Err(ReconstructionError::ProbeLimit));
    assert_eq!(stats[2].probes, limit);

    // A polynomial output whose function is not a polynomial.
    let polynomials = ["x^20*y+3*z^7", "(x+1)/(y+2)", "x*y*z+z^9+1"]
        .map(|p| -> Fraction { parse!(p).to_rational_polynomial(&field, &field, xyz.clone()) });
    let mut oracles: Vec<_> = polynomials.iter().map(zp_oracle).collect();
    let (results, _) = assert_isolated::<Poly>(&field, &xyz, &mut oracles, &self::settings());
    assert_eq!(results[0].as_ref(), Ok(&polynomials[0].numerator));
    assert_eq!(results[1], Err(ReconstructionError::NotAPolynomial));
    assert_eq!(results[2].as_ref(), Ok(&polynomials[2].numerator));

    // Over Q: a polynomial output that is not one fails at its first image,
    // and one without values after four failed images.
    let xy = vars(&["x", "y"]);
    let rational = [
        q_fraction(&xy, "123456789012345678901/7*x^3+y", "1"),
        q_fraction(&xy, "x+1", "y+2"),
        q_fraction(&xy, "x*y-11/13", "1"),
    ];
    let mut oracles: Vec<_> = rational.iter().map(over_q).collect();
    oracles.push(Box::new(|_, _| None));
    let settings = self::settings().max_primes(12);
    let (results, stats) = assert_isolated::<QPoly>(&Q, &xy, &mut oracles, &settings);
    assert_eq!(results[0], Ok(q_polynomial(&rational[0])));
    assert_eq!(results[1], Err(ReconstructionError::NotAPolynomial));
    assert_eq!(results[2], Ok(q_polynomial(&rational[2])));
    assert_eq!(results[3], Err(ReconstructionError::PrimeLimit));
    // A function whose images are not reductions of one function over Q
    // needs every prime. `max_primes` limits the whole call: that function
    // fails with `PrimeLimit`, and the others do the work they do alone.
    oracles.push(Box::new(|field: &Zp64, x: &[Element]| {
        Some(field.mul(&x[0], &field.to_element(field.get_prime() % 1000)))
    }));
    let mut reconstructor = settings.reconstructor::<QPoly>(&Q, xy.clone());
    let all = joint(&mut reconstructor, &mut oracles, &[0, 1, 2, 3, 4]);
    assert_eq!(all[..4], results);
    assert_eq!(reconstructor.output_stats()[..4], stats);
    assert_eq!(all[4], Err(ReconstructionError::PrimeLimit));
    assert_eq!(reconstructor.stats().primes, 12);
}

#[test]
fn zero_and_constant_functions_share_the_next_image() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let f = |num: &str, den: &str| fraction(&poly(&field, &xyz, num), &poly(&field, &xyz, den));
    let functions = [
        f("0", "1"),
        f("x^2+3*y*z", "(x+y+1)^2*(z-2)"),
        f("5", "1"),
        f("y^3-x", "(x+y+1)*(x*z+5)"),
    ];
    for method in [BalancedZippel, CuytLee] {
        let mut oracles: Vec<_> = functions.iter().map(zp_oracle).collect();
        let settings = settings().method(method);
        let mut with = settings.reconstructor::<Fraction>(&field, xyz.clone());
        let results = joint(&mut with, &mut oracles, &[0, 1, 2, 3]);
        assert_eq!(results, functions.clone().map(Ok));
        let mut without = settings.reconstructor::<Fraction>(&field, xyz.clone());
        joint(&mut without, &mut oracles, &[1, 3]);
        assert_eq!(with.stats().probes, without.stats().probes, "{method:?}");
    }

    // Over Q the zero and constant finish at the second image prime,
    // which the large coefficient needs anyway.
    let xy = vars(&["x", "y"]);
    let functions = [
        q_fraction(&xy, "0", "1"),
        q_fraction(&xy, "x*y-11/13", "(x+y+3)^2"),
        q_fraction(&xy, "-3/7", "1"),
        q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)"),
    ];
    for method in [BalancedZippel, CuytLee] {
        let mut oracles: Vec<_> = functions.iter().map(over_q).collect();
        let settings = settings().method(method);
        let mut with = settings.reconstructor::<QFraction>(&Z, xy.clone());
        let results = joint(&mut with, &mut oracles, &[0, 1, 2, 3]);
        assert_eq!(results, functions.clone().map(Ok));
        let mut without = settings.reconstructor::<QFraction>(&Z, xy.clone());
        joint(&mut without, &mut oracles, &[1, 3]);
        assert_eq!(with.stats().probes, without.stats().probes, "{method:?}");
        let first_round = &with.stats().used_primes[..2];
        assert_eq!(with.output_stats()[0].used_primes, first_round);
        assert_eq!(with.output_stats()[2].used_primes, first_round);

        // Even without the other small function, both checks share the
        // probes needed by the large function.
        let mut with = settings.reconstructor::<QFraction>(&Z, xy.clone());
        joint(&mut with, &mut oracles, &[0, 2, 3]);
        let mut without = settings.reconstructor::<QFraction>(&Z, xy.clone());
        joint(&mut without, &mut oracles, &[3]);
        assert_eq!(with.stats().probes, without.stats().probes, "{method:?}");
        assert_eq!(with.stats().used_primes, without.stats().used_primes);

        let mut dedicated = settings
            .reconstructor::<QFraction>(&Z, xy.clone())
            .verify_on_image_primes(false);
        joint(&mut dedicated, &mut oracles, &[0, 2, 3]);
        assert_eq!(dedicated.stats().probes, without.stats().probes + 3);
        assert_eq!(dedicated.stats().primes, without.stats().primes + 1);
    }
}

/// Reconstruct `functions` over Q with `settings` from an oracle that
/// declares the primes `rejected` unusable: together, in both orders, and
/// each alone. Check that each function has the result and does the work it
/// has alone, and return the results.
#[track_caller]
fn assert_as_alone_over_q(
    settings: &Settings,
    vars: &Arc<Vec<PolyVariable>>,
    functions: &[QFraction],
    rejected: &[u64],
) -> Vec<Result<QFraction, ReconstructionError>> {
    let call = |order: &[usize]| {
        let chosen: Vec<QFraction> = order.iter().map(|&i| functions[i].clone()).collect();
        let mut reconstructor = settings.reconstructor::<QFraction>(&Z, vars.clone());
        let results = reconstructor
            .reconstruct_multiple(|field, x| {
                if rejected.contains(&field.get_prime()) {
                    return OracleValue::UnusablePrime;
                }
                OracleValue::Value(q_values_of(&chosen, field, x))
            })
            .unwrap();
        (results, reconstructor.output_stats().to_vec())
    };
    let order: Vec<usize> = (0..functions.len()).collect();
    let (results, stats) = call(&order);
    for i in order.iter().copied() {
        let (single, single_stats) = call(&[i]);
        assert_eq!(results[i], single[0], "function {i}");
        assert_eq!(stats[i], single_stats[0], "function {i}");
    }
    let reversed: Vec<usize> = order.iter().rev().copied().collect();
    let (mut results_reversed, mut stats_reversed) = call(&reversed);
    results_reversed.reverse();
    stats_reversed.reverse();
    assert_eq!(results_reversed, results);
    assert_eq!(stats_reversed, stats);
    results
}

#[test]
fn unusable_primes_are_skipped_for_every_function() {
    let xy = vars(&["x", "y"]);
    let functions = [
        q_fraction(&xy, "3*x^2+y/7", "x-2*y+5"),
        q_fraction(&xy, "x+1", "y^2+3"),
    ];
    // Reconstruct `functions` with an oracle that declares the primes of the
    // call at the (1-based) positions `rejected` unusable. Returns the
    // results, the primes of the calls and the calls at rejected primes.
    let run = |reconstructor: &mut Reconstructor<QFraction>, rejected: &[usize]| {
        let mut primes = Vec::new();
        let mut calls_at_rejected = 0;
        let results = reconstructor.reconstruct_multiple(shared(|field, x| {
            let prime = field.get_prime();
            if primes.last() != Some(&prime) {
                primes.push(prime);
            }
            if rejected.contains(&primes.len()) {
                calls_at_rejected += 1;
                return OracleValue::UnusablePrime;
            }
            OracleValue::Value(q_values_of(&functions, field, x))
        }));
        (results, primes, calls_at_rejected)
    };
    let mut reconstructor = settings().reconstructor::<QFraction>(&Z, xy.clone());
    let (results, _, _) = run(&mut reconstructor, &[]);
    assert!(results.unwrap().iter().all(Result::is_ok));
    let usable = reconstructor.stats().clone();
    assert_eq!(usable.primes, 2, "{usable:?}");

    // Reject the second prime, at which both candidates of the first image
    // prime are to be checked: the next round checks them at its own prime,
    // without new images. The unusable prime is listed and counted.
    let (results, primes, calls_at_rejected) = run(&mut reconstructor, &[2]);
    for (result, f) in results.unwrap().into_iter().zip(&functions) {
        assert_eq!(&result.unwrap(), f);
    }
    let stats = reconstructor.stats();
    assert_eq!((calls_at_rejected, stats.unusable_primes), (1, 1));
    assert_eq!(stats.used_primes, primes);
    assert_eq!(stats.primes, 3, "{stats:?}");
    assert_eq!(stats.probes, usable.probes + 1);
    // Both functions asked for a value there, and only the first request
    // called the oracle: each did the work it does alone.
    for output in reconstructor.output_stats() {
        assert_eq!(output.unusable_primes, 1);
        assert_eq!(output.used_primes, primes);
    }

    // An unusable first prime is skipped as well, and counts towards
    // `max_primes`.
    let (results, _, _) = run(&mut reconstructor, &[1]);
    assert!(results.unwrap().iter().all(Result::is_ok));
    assert_eq!(reconstructor.stats().unusable_primes, 1);
    assert_eq!(reconstructor.stats().primes, 3);
    let mut limited = settings()
        .max_primes(2)
        .reconstructor::<QFraction>(&Z, xy.clone());
    let (results, _, _) = run(&mut limited, &[1]);
    let prime_limit = Err(ReconstructionError::PrimeLimit);
    assert_eq!(results.unwrap(), [prime_limit.clone(), prime_limit.clone()]);

    // After `MAX_CONSECUTIVE_UNUSABLE_PRIMES` unusable primes in a row,
    // every function fails with `PrimeLimit`, after one call at each.
    let after_first: Vec<usize> = (2..20).collect();
    let (results, primes, calls_at_rejected) = run(&mut reconstructor, &after_first);
    assert_eq!(results.unwrap(), [prime_limit.clone(), prime_limit]);
    let stats = reconstructor.stats();
    assert_eq!(stats.unusable_primes, MAX_CONSECUTIVE_UNUSABLE_PRIMES);
    assert_eq!(calls_at_rejected, MAX_CONSECUTIVE_UNUSABLE_PRIMES);
    assert_eq!(stats.used_primes, primes);
    assert_eq!(stats.primes, MAX_CONSECUTIVE_UNUSABLE_PRIMES + 1);
    // Before the first value vector the number of functions is unknown, and
    // the failure is that of the call.
    let every: Vec<usize> = (1..20).collect();
    let (results, _, _) = run(&mut reconstructor, &every);
    assert_eq!(results.unwrap_err(), ReconstructionError::PrimeLimit);
    assert_eq!(
        reconstructor.stats().probes,
        MAX_CONSECUTIVE_UNUSABLE_PRIMES
    );

    // With dedicated checks, retry at the next verification prime even
    // when another function finds the next image prime unusable.
    let functions = [
        q_fraction(&xy, "3*x^2+y/7", "x-2*y+5"),
        q_fraction(&xy, "123456789012345678901234567/7*x^3+y", "x+y+3"),
    ];
    let rejecting = |rejected: Vec<u64>| {
        let functions = &functions;
        move |field: &Zp64, x: &[Element]| {
            if rejected.contains(&field.get_prime()) {
                return OracleValue::UnusablePrime;
            }
            OracleValue::Value(q_values_of(functions, field, x))
        }
    };
    let dedicated = settings().verify_on_image_primes(false);
    let mut usable = dedicated.reconstructor::<QFraction>(&Z, xy.clone());
    usable.reconstruct_multiple(rejecting(vec![])).unwrap();
    // The first function has a candidate after the first image prime, the
    // second needs two.
    let [first, second] = [0, 1].map(|i| usable.output_stats()[i].used_primes.clone());
    let rejected = vec![first[1], second[1]];
    let mut together = dedicated.reconstructor::<QFraction>(&Z, xy.clone());
    let results = together
        .reconstruct_multiple(rejecting(rejected.clone()))
        .unwrap();
    assert_eq!(results, functions.clone().map(Ok));
    let mut single = alone(&dedicated, Automatic).reconstructor::<QFraction>(&Z, xy.clone());
    let result = single.reconstruct(|field, x| {
        if rejected.contains(&field.get_prime()) {
            return OracleValue::UnusablePrime;
        }
        q_oracle(&functions[0])(field, x).map_or(OracleValue::Unusable, OracleValue::Value)
    });
    assert_eq!(result.as_ref(), Ok(&functions[0]));
    assert_eq!(together.output_stats()[0], *single.stats());

    // Each function meets the unusable primes that it meets alone.
    let xyz = vars(&["x", "y", "z"]);
    let balanced = dedicated.method(BalancedZippel);
    // The image and verification primes of `BalancedZippel`, in order.
    let images: Vec<u64> = PrimeIteratorU64::new(1 << 61).take(8).collect();
    let checks: Vec<u64> = PrimeIteratorU64::new(1 << 62).take(8).collect();
    let big = q_fraction(
        &xyz,
        "123456789012345678901*x+98765432109876543*y^2",
        "z+1234567890123456789",
    );

    // A candidate with the coefficient 1/q_2 is undecided at q_2 without an
    // oracle call, and its function takes another image, as it does alone,
    // also when the other function finds q_2 unusable.
    let undecided = q_fraction(&xyz, &format!("x/{}+y+1", checks[1]), "1");
    let results = assert_as_alone_over_q(
        &balanced,
        &xyz,
        &[undecided.clone(), big.clone()],
        &checks[1..2],
    );
    assert_eq!(results, [Ok(undecided), Ok(big.clone())]);

    // The unusable primes in a row are counted for each function: with q_1
    // to q_7 and p_2 to p_8 unusable, each function meets fewer than
    // `MAX_CONSECUTIVE_UNUSABLE_PRIMES` of them in a row and succeeds, also
    // together, when the call meets more in a row.
    let small = q_fraction(&xyz, "x+2*y", "3+z");
    let rejected: Vec<u64> = checks[..7].iter().chain(&images[1..8]).copied().collect();
    let results = assert_as_alone_over_q(&balanced, &xyz, &[small.clone(), big.clone()], &rejected);
    assert_eq!(results, [Ok(small), Ok(big)]);

    // An unusable first prime, before the first value vector: the functions
    // created later start with the work of the first one there.
    let functions = [
        q_fraction(&xyz, "3*x^2+y/7", "x-2*y+5"),
        q_fraction(&xyz, "x+1", "y^2+3*z"),
    ];
    let results = assert_as_alone_over_q(&balanced, &xyz, &functions, &images[..1]);
    assert_eq!(results, functions.map(Ok));
}

#[test]
fn hints_of_one_function_leave_the_points_of_the_others() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let f = |num: &str, den: &str| fraction(&poly(&field, &xyz, num), &poly(&field, &xyz, den));
    let functions = [
        f("x^2+3*y*z", "(x+y+1)^3*(z-2)"),
        f("y^3-x", "(x+y+1)*(x*z+5)"),
        f("7", "(z-2)*(x*z+5)^2"),
    ];
    let reconstruct = |reconstructor: &mut Reconstructor<Fraction>| {
        let mut oracles: Vec<_> = functions.iter().map(zp_oracle).collect();
        let results = joint(reconstructor, &mut oracles, &[0, 1, 2]);
        assert_eq!(results, functions.clone().map(Ok));
    };
    let settings = settings().method(BalancedZippel);
    let mut plain = settings.reconstructor::<Fraction>(&field, xyz.clone());
    reconstruct(&mut plain);
    // The whole denominator of the first function, and a wrong hint for the
    // second: both raise the degree bounds of every function, which matters
    // to none of these.
    let mut hinted = settings
        .reconstructor::<Fraction>(&field, xyz.clone())
        .output_denominator_hint(0, hint(&xyz, "x+y+1"), 3)
        .output_denominator_hint(0, hint(&xyz, "z-2"), 1)
        .output_denominator_hint(1, hint(&xyz, "x-y+7"), 2);
    reconstruct(&mut hinted);
    let probes = |r: &Reconstructor<Fraction>| -> Vec<usize> {
        r.output_stats().iter().map(|s| s.probes).collect()
    };
    let (with, without) = (probes(&hinted), probes(&plain));
    // The first function is a polynomial times its hints, which takes fewer
    // points; the wrong hint costs the second some; the third, without
    // hints, does the same work as before.
    assert!(with[0] < without[0], "{with:?} {without:?}");
    assert!(with[1] > without[1], "{with:?} {without:?}");
    assert_eq!(hinted.output_stats()[2], plain.output_stats()[2]);
    let largest = with.iter().copied().max().unwrap();
    let sum: usize = with.iter().sum();
    let calls = hinted.stats().probes;
    assert!(largest <= calls && calls < sum, "{:?}", hinted.stats());

    // With one function, hints of output 0 are those of `denominator_hint`.
    let one = |mut reconstructor: Reconstructor<Fraction>| {
        let g = &functions[0];
        let result = reconstructor.reconstruct(ratio(&g.numerator, &g.denominator));
        assert_eq!(&result.unwrap(), g);
        reconstructor.stats().clone()
    };
    assert_eq!(
        one(settings
            .reconstructor(&field, xyz.clone())
            .output_denominator_hint(0, hint(&xyz, "(x+y+1)^3*(z-2)"), 1)),
        one(settings
            .clone()
            .denominator_hint(hint(&xyz, "(x+y+1)^3*(z-2)"), 1)
            .reconstructor(&field, xyz.clone()))
    );

    // `PolynomialBma` accepts rational functions once one function has
    // hints. A polynomial without hints then shares the Kronecker box of the
    // raised degree bound, and so every point, with the hinted function.
    let mut bma = settings
        .clone()
        .method(PolynomialBma)
        .reconstructor::<Fraction>(&field, xyz.clone())
        .output_denominator_hint(0, hint(&xyz, "(x+y+1)^3*(z-2)"), 1);
    let pair = [functions[0].clone(), f("x^5*y+2*z^3+11", "1")];
    let results = bma
        .reconstruct_multiple(|p, x| values_of(&pair, p, x))
        .unwrap();
    assert_eq!(results, pair.map(Ok));
    let largest = bma.output_stats().iter().map(|s| s.probes).max().unwrap();
    assert_eq!(bma.stats().probes, largest, "{:?}", bma.output_stats());
    // A function without hints need not be a polynomial: its BMA sequence
    // takes turns with balanced Zippel, which reconstructs it. That costs
    // one turn of the BMA sequence, 2 (131 + 1) + 3 samples at the raised
    // degree bound, more than balanced Zippel alone, instead of up to twice
    // the 132^3 exponents of the Kronecker box.
    let pair = [functions[0].clone(), functions[1].clone()];
    let results = bma
        .reconstruct_multiple(|p, x| values_of(&pair, p, x))
        .unwrap();
    assert_eq!(results, pair.clone().map(Ok));
    let mut balanced = settings.reconstructor::<Fraction>(&field, xyz.clone());
    assert_eq!(
        balanced
            .reconstruct(ratio(&pair[1].numerator, &pair[1].denominator))
            .unwrap(),
        pair[1]
    );
    let probes = bma.output_stats()[1].probes;
    assert!(probes <= balanced.stats().probes + 267, "{probes} probes");

    // Polynomial outputs take no hints.
    let result = settings
        .reconstructor::<Poly>(&field, xyz.clone())
        .output_denominator_hint(0, hint(&xyz, "x+1"), 1)
        .reconstruct_multiple(|_, x| vec![Some(x[0])]);
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));

    // Over Q, functions with and without hints share the primes: each starts
    // at the first image prime of the call. A function hinted with its whole
    // denominator, or a part of it, uses fewer points; the one without hints
    // does the same work as in a call without hints.
    let xy = vars(&["x", "y"]);
    let functions = [
        q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)^2*(2*x-5)"),
        q_fraction(&xy, "x*y-11/13", "(x+y+3)*(y+7)"),
        q_fraction(&xy, "y^2+5", "(2*x-5)*(y+7)"),
    ];
    for method in [BalancedZippel, CuytLee] {
        let settings = self::settings().method(method);
        let reconstruct = |reconstructor: &mut Reconstructor<QFraction>| {
            let mut oracles: Vec<_> = functions.iter().map(over_q).collect();
            let results = joint(reconstructor, &mut oracles, &[0, 1, 2]);
            assert_eq!(results, functions.clone().map(Ok));
        };
        let mut plain = settings.reconstructor::<QFraction>(&Z, xy.clone());
        reconstruct(&mut plain);
        let mut hinted = settings
            .reconstructor::<QFraction>(&Z, xy.clone())
            .output_denominator_hint(0, hint(&xy, "(x+y+3)^2*(2*x-5)"), 1)
            .output_denominator_hint(2, hint(&xy, "y+7"), 1);
        reconstruct(&mut hinted);
        let (with, without) = (hinted.output_stats(), plain.output_stats());
        assert!(with[0].probes < without[0].probes, "{method:?}");
        assert!(with[2].probes < without[2].probes, "{method:?}");
        assert_eq!(with[1], without[1], "{method:?}");
        let first = hinted.stats().used_primes[0];
        assert!(with.iter().all(|s| s.used_primes[0] == first), "{with:?}");
        let calls = hinted.stats().probes;
        assert!(
            calls < with.iter().map(|s| s.probes).sum::<usize>(),
            "{method:?}"
        );
    }
}

#[test]
fn the_first_value_vector_sets_the_number_of_functions() {
    let x = vars(&["x"]);
    let field = field();

    // No functions: one oracle call, and nothing to reconstruct.
    let mut reconstructor = settings().reconstructor::<Fraction>(&field, x.clone());
    let results = reconstructor
        .reconstruct_multiple(|_, _| Vec::new())
        .unwrap();
    assert!(results.is_empty() && reconstructor.output_stats().is_empty());
    assert_eq!(reconstructor.stats().probes, 1);

    // A vector of another length ends the call; the functions that had not
    // started have no work.
    let mut calls = 0;
    let mut reconstructor = settings().reconstructor::<Fraction>(&field, x.clone());
    let result = reconstructor.reconstruct_multiple(shared(|f, p| {
        calls += 1;
        vec![Some(p[0]); if calls < 3 { 2 } else { 3 }]
            .into_iter()
            .chain([Some(f.one())])
            .collect::<Vec<_>>()
    }));
    assert_eq!(
        result.unwrap_err(),
        ReconstructionError::OutputCount {
            expected: 3,
            found: 4
        }
    );
    assert_eq!(calls, 3);
    let probes: Vec<_> = reconstructor
        .output_stats()
        .iter()
        .map(|s| s.probes)
        .collect();
    assert_eq!(probes, [3, 0, 0]);

    // Over a prime field an unusable prime ends the call, for all functions.
    let mut reconstructor = settings().reconstructor::<Fraction>(&field, x.clone());
    let result = reconstructor
        .reconstruct_multiple(|_, _| OracleValue::<Vec<Option<Element>>>::UnusablePrime);
    assert_eq!(result.unwrap_err(), ReconstructionError::UnusablePrime);
    assert_eq!(reconstructor.stats().probes, 1);

    // Hints for a function beyond the first vector end the call when it
    // arrives, also when it is empty. `reconstruct` has output 0 only, which
    // it knows before calling the oracle.
    let invalid = |result| matches!(result, Err(ReconstructionError::InvalidSettings(_)));
    for length in [0, 2] {
        let mut reconstructor = settings()
            .reconstructor::<Fraction>(&field, x.clone())
            .output_denominator_hint(2, hint(&x, "x+1"), 1);
        let result = reconstructor.reconstruct_multiple(|_, p| vec![Some(p[0]); length]);
        assert!(invalid(result.map(|_| ())));
        assert_eq!(reconstructor.stats().probes, 1);
    }
    let mut reconstructor = settings()
        .reconstructor::<Fraction>(&field, x.clone())
        .output_denominator_hint(1, hint(&x, "x+1"), 1);
    assert!(invalid(
        reconstructor.reconstruct(|_, p| Some(p[0])).map(|_| ())
    ));
    assert_eq!(reconstructor.stats().probes, 0);

    // Before the first value vector, the first function is reconstructed
    // alone; points without any value (`None` for the whole vector) are
    // poles of every function.
    let xy = vars(&["x", "y"]);
    let f = |num: &str, den: &str| fraction(&poly(&field, &xy, num), &poly(&field, &xy, den));
    let functions = [f("x+y", "x-y+3"), f("x*y^2", "x+2"), f("1", "y+1")];
    let mut without_values = HashSet::new();
    let mut reconstructor = settings().reconstructor::<Fraction>(&field, xy.clone());
    let results = reconstructor
        .reconstruct_multiple(shared(|p, x| {
            if without_values.len() < 5 {
                without_values.insert(x.to_vec());
            }
            (!without_values.contains(x)).then(|| values_of(&functions, p, x))
        }))
        .unwrap();
    assert_eq!(results, functions.clone().map(Ok));
    // An oracle without values has no functions to reconstruct, and the
    // failure of the first one is that of the call.
    let mut reconstructor = settings().reconstructor::<Fraction>(&field, xy.clone());
    let result = reconstructor.reconstruct_multiple(|_, _| None::<Vec<Option<Element>>>);
    assert_eq!(result.unwrap_err(), ReconstructionError::NoValues);

    // Over Q, no value at the first prime: the first function fails its
    // first image. The others start at the second image prime, with what the
    // first one did before, which is what each of them does alone.
    let functions = [
        q_fraction(&xy, "x+y/3", "x-y+3"),
        q_fraction(&xy, "x*y^2", "x+2"),
    ];
    let no_values_at_first_prime = |functions: &[QFraction]| {
        let mut first = None;
        let mut reconstructor = settings().reconstructor::<QFraction>(&Z, xy.clone());
        let results = reconstructor
            .reconstruct_multiple(shared(|p, x| {
                let prime = p.get_prime();
                (*first.get_or_insert(prime) != prime).then(|| q_values_of(functions, p, x))
            }))
            .unwrap();
        (results, reconstructor)
    };
    let (results, reconstructor) = no_values_at_first_prime(&functions);
    assert_eq!(results, functions.clone().map(Ok));
    let outputs = reconstructor.output_stats();
    assert_eq!(outputs[0].used_primes, outputs[1].used_primes);
    assert_eq!(reconstructor.stats().used_primes, outputs[0].used_primes);
    for (i, f) in functions.iter().enumerate() {
        let (_, alone) = no_values_at_first_prime(std::slice::from_ref(f));
        assert_eq!(outputs[i], alone.output_stats()[0]);
    }
}

/// An oracle error.
#[derive(Clone, Debug, PartialEq)]
struct Cancelled;

#[test]
fn oracle_errors_end_the_whole_call() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let f = |num: &str, den: &str| fraction(&poly(&field, &xy, num), &poly(&field, &xy, den));
    let functions = [f("x+y", "x-y+3"), f("x*y^2", "x+2"), f("1", "y+1")];

    // The error of the 10th call ends the call for all functions, which keep
    // the work they had done, and the oracle is not called again.
    let mut calls = 0;
    let mut reconstructor = settings().reconstructor::<Fraction>(&field, xy.clone());
    let result = reconstructor.reconstruct_multiple(shared(|p, x| {
        calls += 1;
        if calls >= 10 {
            return Err(Cancelled);
        }
        Ok(values_of(&functions, p, x))
    }));
    assert_eq!(result.unwrap_err(), ReconstructionError::Oracle(Cancelled));
    assert_eq!((calls, reconstructor.stats().probes), (10, 10));
    assert_eq!(reconstructor.output_stats().len(), 3);
    assert!(reconstructor.output_stats()[0].probes > 0);

    // An oracle that only fails names the value type of its `Result`.
    let mut calls = 0;
    let result = settings()
        .reconstructor::<Fraction>(&field, xy.clone())
        .reconstruct_multiple(shared(|_, _| {
            calls += 1;
            Err::<Vec<Option<_>>, _>(Cancelled)
        }));
    assert_eq!(result.unwrap_err(), ReconstructionError::Oracle(Cancelled));
    assert_eq!(calls, 1);

    // Over Q, an error at the second prime, after the values of the first
    // one, in the `Result<OracleValue<_>, _>` form.
    let functions = [
        q_fraction(&xy, "x+y/3", "x-y+3"),
        q_fraction(&xy, "123456789012345678901/7*x^3+y", "x+2"),
    ];
    let mut primes = Vec::new();
    let mut calls_after_error = 0;
    let mut reconstructor = settings().reconstructor::<QFraction>(&Z, xy.clone());
    let result = reconstructor.reconstruct_multiple(shared(|p, x| {
        if primes.last() != Some(&p.get_prime()) {
            primes.push(p.get_prime());
        }
        if primes.len() == 2 {
            calls_after_error += 1;
            return Err(Cancelled);
        }
        Ok(OracleValue::Value(q_values_of(&functions, p, x)))
    }));
    assert_eq!(result.unwrap_err(), ReconstructionError::Oracle(Cancelled));
    assert_eq!(calls_after_error, 1);
    assert_eq!(reconstructor.stats().used_primes, primes);
    assert_eq!(reconstructor.output_stats().len(), 2);
}

#[test]
fn simultaneous_interpolation_shares_the_denominator_across_lanes() {
    let field = Zp64::new((1 << 61) - 1);
    let v = vars(&["x"]);
    // Ten degree-60 functions. With one monic denominator, each sample
    // supplies ten equations for the 10*61+60 unknowns.
    let mut rec = Fraction::reconstructor(&field, &v)
        .shared_denominator_group(0..10)
        .max_probes(73)
        .cores(3);
    for offset in [5, 9] {
        let den = poly(&field, &v, &format!("(x-{offset})^60"));
        let functions = (0..10)
            .map(|i| {
                fraction(
                    &poly(&field, &v, &format!("(x+{})^60+{}", i + 3, i + 17)),
                    &den,
                )
            })
            .collect::<Vec<_>>();
        let got = rec
            .reconstruct_multiple(|f, p| values_of(&functions, f, p))
            .unwrap();
        assert_eq!(
            got.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
            functions
        );
        assert_eq!(rec.stats().probes, 67 + 6);
    }
}

#[test]
fn joint_interpolation_skips_missing_values_and_keeps_scalar_fallback() {
    let field = Zp64::new((1 << 61) - 1);
    let v = vars(&["x"]);
    let make = |n: &str, d: &str| fraction(&poly(&field, &v, n), &poly(&field, &v, d));
    let functions = [
        make("(x+3)^44+5", "(x-4)^41"),
        make("(x+5)^44+7", "(x-4)^41"),
        make("1", "(x-7)^42"),
        make("0", "1"),
    ];
    for group in [vec![0, 1, 1], vec![0, 1, 2, 3], vec![0, 1, 9]] {
        let mut rec = Fraction::reconstructor(&field, &v).shared_denominator_group(group.clone());
        let mut calls = 0;
        let got = rec
            .reconstruct_multiple(shared(|f, p| {
                let mut values = values_of(&functions, f, p);
                calls += 1;
                if calls == 7 {
                    values[1] = None;
                }
                values
            }))
            .unwrap();
        assert_eq!(
            got.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
            functions
        );
        assert_eq!(rec.stats().probes, calls);
        if group == [0, 1, 1] {
            assert!(calls < 80);
        } else {
            assert!(calls <= 94);
        }
    }
}

#[test]
fn reuse_denominator_factors_recovers_residual_powers_and_cancels_excess() {
    let f = Zp64::new((1 << 61) - 1);
    let v = vars(&["x"]);
    let make = |n: &str, d: &str| fraction(&poly(&f, &v, n), &poly(&f, &v, d));
    let mut rec = Fraction::reconstructor(&f, &v)
        .reuse_output_factors(true)
        .seed(3);
    for (mut functions, limit) in [
        (vec![make("1", "(x+7)^50"), make("1", "(x+7)^100")], 65),
        (
            vec![
                make("x+1", "(x-4)^40*(x-7)^20*(x+9)^10"),
                make("x+2", "(x-4)^40*(x-7)^20*(x+8)^10"),
                make("(x+1)^80+2", "(x-4)^42*(x-7)^17*(x+6)^12"),
            ],
            115,
        ),
    ] {
        let got = rec
            .reconstruct_multiple(|field, p| values_of(&functions, field, p))
            .unwrap();
        assert_eq!(
            got.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
            functions
        );
        assert!(rec.stats().probes <= limit, "{} probes", rec.stats().probes);
        functions.reverse();
        let got = rec
            .reconstruct_multiple(|field, p| values_of(&functions, field, p))
            .unwrap();
        assert_eq!(
            got.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
            functions
        );
        assert!(
            rec.stats().probes <= limit + 10,
            "{} probes",
            rec.stats().probes
        );
    }
}

#[test]
fn unrelated_denominator_prediction_keeps_scalar_probe_count() {
    let f = Zp64::new((1 << 61) - 1);
    let v = vars(&["x"]);
    // The first output finishes early so the second really tries a wrong factor.
    let fs = (0..4)
        .map(|i| {
            fraction(
                &poly(&f, &v, if i == 0 { "x+1" } else { "(x+2)^60+3" }),
                &poly(&f, &v, &format!("(x+{})^50", i + 4)),
            )
        })
        .collect::<Vec<_>>();
    let probes = [false, true].map(|enabled| {
        let mut rec = Fraction::reconstructor(&f, &v).reuse_output_factors(enabled);
        let got = rec
            .reconstruct_multiple(|field, p| values_of(&fs, field, p))
            .unwrap();
        assert_eq!(got.into_iter().map(Result::unwrap).collect::<Vec<_>>(), fs);
        rec.stats().probes
    });
    assert_eq!(probes[0], probes[1]);
}

#[test]
fn verify_on_image_primes_shares_points_and_counts_distinct_primes() {
    let v = vars(&["x"]);
    let functions = [
        q_fraction(&v, "x+1", "x+2"),
        q_fraction(&v, "(10^95+33)*x^2+5", "x+3"),
    ];
    let mut oracles: Vec<_> = functions.iter().map(over_q).collect();
    for reuse in [true, false] {
        for checks in [1, 2] {
            let make = || {
                QFraction::reconstructor(&Z, &v)
                    .verification_primes(checks)
                    .verification_points(4)
                    .reuse_coefficients(reuse)
            };
            let mut alone = make();
            assert_eq!(
                joint(&mut alone, &mut oracles, &[1]),
                [Ok(functions[1].clone())]
            );
            let mut separate = make().verify_on_image_primes(false);
            assert_eq!(
                joint(&mut separate, &mut oracles, &[0, 1]),
                functions.clone().map(Ok)
            );
            assert_eq!(separate.stats().primes, alone.stats().primes + checks);
            for order in [[0, 1], [1, 0]] {
                let mut together = make().max_primes(alone.stats().primes);
                assert_eq!(
                    joint(&mut together, &mut oracles, &order),
                    order.map(|i| Ok(functions[i].clone()))
                );
                let stats = together.stats();
                assert_eq!(stats.used_primes, alone.stats().used_primes);
                assert_eq!(stats.probes, alone.stats().probes);
                let easy = &together.output_stats()[order[0]];
                assert_eq!(easy.used_primes, stats.used_primes[..=checks]);
                assert_eq!(easy.successful_images, 1);
                assert!(easy.used_primes.iter().all(|p| *p < 1 << 62));
                assert!(
                    stats
                        .used_primes
                        .iter()
                        .rev()
                        .take(checks)
                        .all(|p| *p > 1 << 62)
                );
            }
        }
    }
}

#[test]
fn verify_on_image_primes_refutes_and_resumes_lifting() {
    // A hidden coefficient vanishes in the first two images. The candidate
    // passes at the second prime and is refuted at the third.
    let mut primes = PrimeIteratorU64::new(1 << 61);
    let (p1, p2, p3) = (
        primes.next().unwrap(),
        primes.next().unwrap(),
        primes.next().unwrap(),
    );
    let v = vars(&["x"]);
    let functions = [
        q_fraction(&v, &format!("x+{p1}*{p2}*x^2"), "x+1"),
        q_fraction(&v, "(10^130+123)*x+1", "x^2+5"),
    ];
    let mut oracles: Vec<_> = functions.iter().map(over_q).collect();
    let mut rec = QFraction::reconstructor(&Z, &v).verification_primes(2);
    assert_eq!(
        joint(&mut rec, &mut oracles, &[0, 1]),
        functions.clone().map(Ok)
    );
    let stats = &rec.output_stats()[0];
    assert_eq!(stats.used_primes[..3], [p1, p2, p3]);
    assert!(stats.candidate_refutations >= 1);
    assert!(stats.successful_images > 1);
}

#[test]
fn verify_on_image_primes_skips_unusable_and_missing_checks() {
    let primes: Vec<_> = PrimeIteratorU64::new(1 << 61).take(6).collect();
    let v = vars(&["x"]);
    let functions = [
        q_fraction(&v, "x+1", "x+2"),
        q_fraction(&v, "(10^130+33)*x^2+5", "x+3"),
    ];
    for cores in [1, 2] {
        let mut rec = QFraction::reconstructor(&Z, &v)
            .cores(cores)
            .verification_primes(2);
        let got = rec
            .reconstruct_multiple(|f, x| {
                if f.get_prime() == primes[1] {
                    return OracleValue::UnusablePrime;
                }
                let mut values = q_values_of(&functions, f, x);
                // The first agreement is preserved over an inconclusive check.
                if f.get_prime() == primes[3] {
                    values[0] = None;
                }
                OracleValue::Value(values)
            })
            .unwrap();
        assert_eq!(
            got.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
            functions
        );
        assert_eq!(rec.stats().unusable_primes, 1);
        let easy = &rec.output_stats()[0];
        assert_eq!(easy.used_primes, primes[..5]);
        assert_eq!(easy.successful_images, 1);
        assert_eq!(easy.unusable_primes, 1);
        assert_eq!(easy.candidate_refutations, 0);
    }
}

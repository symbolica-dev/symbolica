//! Reconstruction over Q from images modulo several primes.
use crate::common::*;

#[test]
fn every_method_lifts_large_coefficients() {
    let vars = vars(&["x", "y"]);
    let high_degree = "(10^70+13)*x^55+17*x^3*y^2+19*y^7+23";
    // (numerator, denominator, methods, initial degree bound, images at least, primes at most)
    for (num, den, methods, degree, images, max_primes) in [
        (
            "1234567890123456789012345678901234567/37*x^2+7/19*y+11",
            "13*x*y+17/23*y^2+29",
            &METHODS[..],
            128,
            2,
            12,
        ),
        // High degree in one variable, as suits the BMA methods.
        (high_degree, "1", &[PolynomialBma][..], 64, 3, 20),
        (high_degree, "y^2+3*y+7", &[HuMonagan][..], 64, 3, 20),
    ] {
        let expected = q_fraction(&vars, num, den);
        for &method in methods {
            if method == PolynomialBma && !expected.denominator.is_constant() {
                continue;
            }
            let settings = settings().method(method).initial_degree_bound(degree);
            let (stats, _) = if method == PolynomialBma {
                assert_reconstructs_polynomial_over_q(&expected, &settings)
            } else {
                assert_reconstructs_over_q(&expected, &settings)
            };
            assert!(stats.successful_images >= images, "{method:?}: {stats:?}");
            assert!(stats.support_reuses > 0, "{method:?}: {stats:?}");
            assert!(stats.primes <= max_primes, "{method:?}: {stats:?}");
        }
    }
}

#[test]
fn automatic_keeps_each_image_in_the_callers_coordinates() {
    // Automatic removes sampled univariate factors and moves the variable of a
    // separated factor last in each image; both are undone before lifting.
    // (variables, numerator, denominator, method selected for the first image)
    for (names, num, den, selected) in [
        (
            &["x", "y", "z"][..],
            "12345678901234567890123456789012345678901234567/37*x^2*(x+2)^3*(y-3)^2*(z+4)^3*(1+x+y+z)^3",
            "y*(x-5)^2*(y+6)^3*(z-7)^2*(2+x+2*y+3*z)^2",
            BalancedZippel,
        ),
        (
            &["x", "y", "a", "z", "w"][..],
            "12345678901234567890123456789012345678901234567/37*(a^3+x^3+y^3+z^3+w^3+x*y*z*w+1)",
            "(a-2)^3*(a-3)^2*(x+y+z+w+4)^2",
            BalancedZippelSeparated,
        ),
    ] {
        let expected = q_fraction(&vars(names), num, den);
        let (stats, _) =
            assert_reconstructs_over_q(&expected, &settings().initial_degree_bound(20));
        assert_eq!(stats.selected_methods[0], selected);
        assert!(stats.successful_images >= 3, "{stats:?}");
        assert!(stats.support_reuses > 0, "{stats:?}");
        assert!(stats.primes <= 12, "{stats:?}");
    }
}

#[test]
fn learned_supports_are_reused_and_checked() {
    let mut primes = PrimeIteratorU64::new(1 << 61);
    let (first, second) = (primes.next().unwrap(), primes.next().unwrap());
    type Witness = fn(&ReconstructionStats, &HashMap<u64, usize>) -> bool;
    // (variables, numerator, denominator, primes at most, what must happen)
    let rows: [(&[&str], String, &str, usize, Witness); 4] = [
        // The first prime divides the x^2 coefficient: the first image misses
        // a term, and the lifting restarts when the support changes.
        (&["x"], format!("{first}*x^2+1"), "x+3", 12, |s, _| {
            s.support_resets > 0
        }),
        // The x^2 coefficient vanishes at the first two primes: the support
        // learned from them is rejected at the third.
        (
            &["x"],
            format!("{first}*{second}*x^2+(10^100+39)*x+1"),
            "x+3",
            20,
            |s, calls| {
                s.support_fallbacks > 0
                    && s.support_resets > 0
                    && s.support_reuses > 0
                    && calls.values().all(|&n| n <= 25)
            },
        ),
        // The first image suggests the small coefficient 7 for x^2, which is
        // off by a whole prime; the support stays the same.
        (
            &["x"],
            format!("({first}+7)*x^2+(10^100+39)*x+1"),
            "x+3",
            20,
            |s, calls| {
                s.support_fallbacks > 0
                    && s.support_resets == 0
                    && s.support_reuses > 0
                    && calls.values().all(|&n| n <= 25)
            },
        ),
        // Once the small coefficients are stable, a reused image has one
        // unknown coefficient: one interpolation probe and three verification
        // probes. The function has no value at the origin.
        (
            &["x", "y", "z"],
            "(10^100+39)*x^3*y+5*x*y^3+7*x^2*z^2+11*y*z+13*x^2+17*z^2".into(),
            "x^2+3*y*z",
            20,
            |s, calls| {
                s.support_reuses >= 2
                    && s.support_fallbacks == 0
                    && calls.values().filter(|&&n| n == 4).count() >= 2
            },
        ),
    ];
    for (names, num, den, max_primes, witness) in rows {
        let expected = q_fraction(&vars(names), &num, den);
        let (stats, calls) =
            assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
        assert!(witness(&stats, &calls), "{num}: {stats:?}, {calls:?}");
        assert!(stats.primes <= max_primes, "{num}: {stats:?}");
    }
}

#[test]
fn coefficient_reuse_saves_probes_on_the_smirnov_zeng_example() {
    // Smirnov–Zeng, arXiv:2409.19099, Eq. (28). Without reuse, three images
    // cost at most 3 * 451 (3 * 306) probes, plus 3 verification probes; see
    // `strategies::reconstruction_stays_within_known_probe_budgets`.
    let vars = vars(&["y", "d"]);
    let expected = q_fraction(&vars, "(d+13)^30*(y^2+9)^7+1", "(d-4)^29*(y^2-1)^5");
    for (method, budget) in [(BalancedZippel, 1356), (BalancedZippelSeparated, 921)] {
        let settings = settings().method(method).seed(1).initial_degree_bound(64);
        let (plain, _) =
            assert_reconstructs_over_q(&expected, &settings.clone().reuse_coefficients(false));
        assert_eq!((plain.support_reuses, plain.support_fallbacks), (0, 0));
        let (reuse, _) = assert_reconstructs_over_q(&expected, &settings);
        assert!(reuse.support_fallbacks > 0, "{method:?}: {reuse:?}");
        assert!(plain.probes <= budget, "{method:?}: {plain:?}");
        assert!(reuse.probes < plain.probes, "{method:?}: {reuse:?}");
        assert!(
            plain.primes <= 12 && reuse.primes <= 12,
            "{plain:?} {reuse:?}"
        );
    }
}

#[test]
fn univariate_factors_shrink_the_lifted_coefficients() {
    let vars = vars(&["x", "d"]);
    let expected = q_fraction(
        &vars,
        "(d-2)^4*((10^220+37)*x^8+(10^220+38)*x^7+(10^220+40)*x^4+(10^220+44)*x+19)",
        "(2*d-3)^4*(x^3+5*x+7)",
    );
    let settings = settings().seed(3).initial_degree_bound(32);
    let mut costs = Vec::new();
    for reuse in [false, true] {
        let (stats, _) =
            assert_reconstructs_over_q(&expected, &settings.clone().reuse_rational_factors(reuse));
        assert_eq!(stats.factor_reductions, usize::from(reuse));
        assert!(stats.successful_images > 4, "{stats:?}");
        assert!(stats.primes <= 32, "{stats:?}");
        costs.push(stats.probes);
    }
    assert!(
        costs[1] * 4 < costs[0] * 3,
        "probes without and with factors: {costs:?}"
    );
}

#[test]
fn small_factors_lift_when_their_product_has_large_coefficients() {
    let vars = vars(&["x", "d"]);
    let expected = q_fraction(
        &vars,
        "(d-17)^12*((10^220+37)*x^8+(10^220+38)*x^7+(10^220+40)*x^4+19)",
        "(d+x+3)^4+1",
    );
    let settings = settings().seed(3).initial_degree_bound(32);
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings);
    assert_eq!((stats.factor_hypotheses, stats.factor_reductions), (1, 1));
    // All primes before confirmation still contribute to the quotient CRT.
    let (unfactored, _) =
        assert_reconstructs_over_q(&expected, &settings.reuse_rational_factors(false));
    assert!(stats.successful_images <= unfactored.successful_images);
}

#[test]
fn a_factor_seen_only_at_its_discovery_prime_is_rejected() {
    // The term `p*d*x` vanishes modulo the third prime `p`, where the numerator
    // seems to have the factor (d-2)^4.
    let unlucky = PrimeIteratorU64::new(1 << 61).nth(2).unwrap();
    let expected = q_fraction(
        &vars(&["x", "d"]),
        &format!(
            "(d-2)^4*((10^110+37)*x^8+(10^110+38)*x^7+(10^110+40)*x^4+(10^110+44)*x+19)+{unlucky}*d*x"
        ),
        "(x+d+3)^4+1",
    );
    let (stats, _) =
        assert_reconstructs_over_q(&expected, &settings().seed(3).initial_degree_bound(32));
    assert_eq!(stats.factor_hypotheses, 1);
    assert_eq!(stats.factor_reductions, 0);
    assert!(stats.primes <= 32, "{stats:?}");
}

#[test]
fn adaptive_lifting_checks_for_completion_at_every_prime() {
    let vars = vars(&["x"]);
    let numerator = (0..16)
        .map(|i| format!("(10^180+{})*x^{i}", 11 + i))
        .collect::<Vec<_>>()
        .join("+");
    let expected = q_fraction(&vars, &numerator, "1");
    let settings = settings().method(BalancedZippel);
    let (eager, _) = assert_reconstructs_over_q(&expected, &settings);
    assert!(eager.successful_images > 6);
    let (adaptive, _) = assert_reconstructs_over_q(
        &expected,
        &settings
            .adaptive_lifting(true)
            .max_primes(eager.primes)
            .max_probes(eager.probes),
    );
    assert_eq!(adaptive.probes, eager.probes);
    assert_eq!(adaptive.used_primes, eager.used_primes);
    assert_eq!(adaptive.support_reuses, eager.support_reuses);
}

#[test]
fn adaptive_lifting_discards_refuted_frozen_coefficients() {
    let vars = vars(&["x"]);
    // The constant looks like 7 for four primes, then changes without
    // changing the support while the higher powers are still unresolved.
    let product = PrimeIteratorU64::new(1 << 61)
        .take(4)
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join("*");
    let numerator = (1..=16)
        .map(|i| format!("(10^220+{i})*x^{i}"))
        .collect::<Vec<_>>()
        .join("+");
    let expected = q_fraction(&vars, &format!("7+{product}+{numerator}"), "1");
    let (stats, _) = assert_reconstructs_over_q(
        &expected,
        &settings().method(BalancedZippel).adaptive_lifting(true),
    );
    assert_eq!(stats.support_resets, 0);
    assert_eq!(stats.support_fallbacks, 1);
    assert!(stats.support_reuses > 4);
}

#[test]
fn adaptive_lifting_can_spend_more_probes_on_mixed_sizes() {
    let vars = vars(&["x"]);
    // Only the constant becomes recoverable between full passes. Until
    // it is found, support reuse must still interpolate it at each prime.
    let numerator = (1..=16)
        .map(|i| format!("(10^220+{i})*x^{i}"))
        .collect::<Vec<_>>()
        .join("+");
    let expected = q_fraction(&vars, &format!("10^90+11+{numerator}"), "1");
    let settings = settings().method(BalancedZippel);
    let (eager, _) = assert_reconstructs_over_q(&expected, &settings);
    let adaptive = settings.adaptive_lifting(true);
    let (stats, _) = assert_reconstructs_over_q(&expected, &adaptive);
    assert_eq!(stats.used_primes, eager.used_primes);
    assert!(stats.probes > eager.probes && stats.probes <= eager.probes + 7);

    let (result, stats) = try_reconstruct::<QFraction, _>(
        &adaptive.max_probes(eager.probes),
        &Z,
        vars,
        q_oracle(&expected),
    );
    assert_eq!(result.unwrap_err(), ReconstructionError::ProbeLimit);
    assert_eq!(stats.probes, eager.probes);
}

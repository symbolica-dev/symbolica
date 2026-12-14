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

#[test]
fn newton_steps_can_switch_centers_and_finish_in_one_image() {
    let expected = q_fraction(&vars(&["x"]), "17+(x-3)^40*(x-5)^40", "(x-4)^20*(2*x-7)^12");
    // Expanding at either 3 or 5 leaves large binomial coefficients.
    // The Newton expansion at 3 and then 5 only needs 17, zeros and 1.
    let settings = settings()
        .method(BalancedZippel)
        .verification_primes(2)
        .max_primes(3);
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings);
    assert_eq!(stats.successful_images, 1);
    assert_eq!(stats.candidate_refutations, 0);
}

#[test]
fn an_apparent_factor_of_the_remainder_can_disappear_at_the_next_prime() {
    let p = PrimeIteratorU64::new(1 << 61).next().unwrap();
    // Only in the first image does (x-3)^40 (x-5)^40 divide N-17.
    let expected = q_fraction(
        &vars(&["x"]),
        &format!("17+(x-3)^40*(x-5)^40+{p}*(x-3)^2"),
        "(x-4)^20*(2*x-7)^12",
    );
    let settings = settings().method(BalancedZippel).verification_primes(2);
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings);
    assert!(stats.candidate_refutations >= 1);
    assert_eq!(stats.denominator_fallbacks, 0);
    assert_eq!(stats.support_resets, 0);
}

#[test]
fn mixed_centers_leave_a_single_unknown_after_monomial_removal() {
    let expected = q_fraction(
        &vars(&["x"]),
        "x^3*(17+(x-3)^40*(x-5)^40+(10^90+7)*(x-3)^30*(x-5)^30)",
        "(x-4)^20*(2*x-7)^12",
    );
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    let second = PrimeIteratorU64::new(1 << 61).nth(1).unwrap();
    assert_eq!(calls[&second], 1 + 3);
    assert_eq!(stats.support_fallbacks, 0);
}

#[test]
fn recombine_four_modular_pieces_of_a_single_denominator_factor() {
    // Each base is Eisenstein at 2 and splits into four pieces at the
    // first image prime. No pair or triple is a rational factor.
    let expected = q_fraction(
        &vars(&["x"]),
        "(10^110+19)*x^2+(10^105+7)*x+3",
        "(25*x^4+2*x+54)^4*(41*x^8+2*x+86)^3",
    );
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    let second = PrimeIteratorU64::new(1 << 61).nth(1).unwrap();
    assert_eq!(calls[&second], 2 + 3);
    assert_eq!(stats.factor_reductions, 1);
    assert_eq!(stats.denominator_fallbacks, 0);
}

#[test]
fn taylor_reuse_at_a_pole_only_interpolates_the_unknown_middle() {
    let v = vars(&["x"]);
    let settings = settings().method(BalancedZippel).verification_primes(2);
    let second = PrimeIteratorU64::new(1 << 61).nth(1).unwrap();
    for center in [4, -3, 23] {
        let expected = q_fraction(
            &v,
            &format!("x^3*((x-({center}))^42+(10^110+13)*(x-({center}))^19+3)"),
            &format!("(x-({center}))^18*(2*x-7)^15"),
        );
        for adaptive in [false, true] {
            let (stats, calls) =
                assert_reconstructs_over_q(&expected, &settings.clone().adaptive_lifting(adaptive));
            // The expansion point is a pole. Only one shifted coefficient
            // and the three independent image checks need oracle values.
            assert_eq!(calls[&second], 1 + 3, "{stats:?}");
            assert_eq!(stats.support_fallbacks, 0);
        }
    }
}

#[test]
fn a_complete_taylor_candidate_with_a_hint_still_needs_all_checks() {
    let p = PrimeIteratorU64::new(1 << 61).next().unwrap();
    let mut checks = PrimeIteratorU64::new(1 << 62);
    let q = checks.next().unwrap();
    let v = vars(&["x"]);
    let expected = q_fraction(&v, &format!("(x-4)^42+3+{p}*{q}"), "(x-4)^18*(2*x-7)^15");
    // The shifted constant looks like 3 both at the first image and
    // at the first verification prime. Only the second check refutes it.
    let settings = settings()
        .method(BalancedZippel)
        .denominator_hint(expected.denominator.clone(), 1);
    let mut one = settings.reconstructor::<QFraction>(&Z, v.clone());
    assert_eq!(
        one.reconstruct(q_oracle(&expected)).unwrap(),
        q_fraction(&v, "(x-4)^42+3", "(x-4)^18*(2*x-7)^15")
    );
    assert_eq!(one.stats().successful_images, 1);
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings.verification_primes(2));
    assert_eq!(calls[&q], 3);
    assert_eq!(calls[&checks.next().unwrap()], 1);
    // Later ordinary coefficient guesses can also be refuted.
    assert!(stats.candidate_refutations >= 1);
    assert_eq!(stats.support_resets, 0);
}

#[test]
fn refuting_a_shifted_coefficient_preserves_the_original_crt() {
    let p = PrimeIteratorU64::new(1 << 61).next().unwrap();
    let expected = q_fraction(
        &vars(&["x"]),
        &format!("(x-4)^42+(10^110+13)*(x-4)^19+{p}*(x-4)^2+3"),
        "(x-4)^18*(2*x-7)^15",
    );
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    assert_eq!(stats.support_fallbacks, 1);
    assert_eq!(stats.denominator_fallbacks, 0);
    assert_eq!(stats.support_resets, 0);
}

#[test]
fn a_frozen_scalar_denominator_saves_an_image() {
    let expected = q_fraction(
        &vars(&["x"]),
        "(10^40+7)*x^2-(10^39+3)*x+1",
        "(10^24+7)*(2*x-7)^23",
    );
    // The constant reveals the 80-bit denominator after two images. The
    // third has room for the 133-bit numerator, but not their product.
    let settings = settings()
        .method(BalancedZippel)
        .verification_primes(2)
        .max_primes(5);
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings);
    assert_eq!(stats.successful_images, 3);
    assert_eq!(stats.candidate_refutations, 0);
}

#[test]
fn first_image_factors_reduce_shared_univariate_probes() {
    let vars = vars(&["x"]);
    let mut outputs = vec![q_fraction(&vars, "x+5", "(2*x+3)^6")];
    for i in [6, 7] {
        let num = (0..=40)
            .map(|j| format!("(10^{}+{})*x^{j}", 65 + j, 37 + i + j))
            .collect::<Vec<_>>()
            .join("+");
        let quadratics = (0..6)
            .map(|j| {
                format!(
                    "({}*x^2+{}*x+{})",
                    1009 + 2 * j,
                    3 + i + j,
                    2071 + 2 * j + i
                )
            })
            .collect::<Vec<_>>()
            .join("*");
        outputs.push(q_fraction(
            &vars,
            &num,
            &format!("(2*x+3)^8*(3*x+5)^8*(5*x+7)^8*{quadratics}"),
        ));
    }
    // Some of the quadratics split at the first prime. All 36 degrees
    // should have been learned by the next image, leaving only 41 unknowns.
    let mut costs = Vec::new();
    for reuse in [false, true] {
        let mut rec = QFraction::reconstructor(&Z, &vars)
            .seed(3)
            .initial_degree_bound(128)
            .cores(1)
            .reuse_rational_factors(reuse);
        let mut oracles = outputs.iter().map(q_oracle).collect::<Vec<_>>();
        let mut calls = HashMap::new();
        let results = rec
            .reconstruct_multiple(shared(|field, point| {
                *calls.entry(field.get_prime()).or_insert(0usize) += 1;
                oracles
                    .iter_mut()
                    .map(|o| o(field, point))
                    .collect::<Vec<_>>()
            }))
            .unwrap();
        assert_eq!(
            results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
            outputs
        );
        let stats = rec.stats();
        if reuse {
            let second = PrimeIteratorU64::new(1 << 61).nth(1).unwrap();
            assert_eq!(calls[&second], 41 + 3);
            assert!(
                rec.output_stats()[1..]
                    .iter()
                    .all(|s| s.factor_reductions == 1)
            );
        }
        costs.push(stats.probes);
    }
    assert!(costs[1] * 4 < costs[0] * 3, "{costs:?}");
}

#[test]
fn denominator_parts_lift_at_different_primes() {
    let vars = vars(&["x"]);
    // Only the first factor fits in one prime. Each of the remaining
    // square-free parts is much smaller than its fourth or fifth power.
    let den = "(2*x+3)^10*((10^17+3)*x^2+7*x+11)^4*((10^34+9)*x^2+13)^5";
    let expected = q_fraction(&vars, "(10^185+3)*x^4+(10^182+7)*x+19", den);
    let settings = settings().method(BalancedZippel).initial_degree_bound(64);
    let (plain, _) =
        assert_reconstructs_over_q(&expected, &settings.clone().reuse_rational_factors(false));
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings);
    assert_eq!(stats.factor_reductions, 3, "{stats:?} {calls:?}");
    assert_eq!(stats.support_resets, 0);
    assert!(stats.probes * 2 < plain.probes, "{stats:?} {plain:?}");
    let counts = PrimeIteratorU64::new(1 << 61)
        .take(4)
        .map(|p| calls[&p])
        .collect::<Vec<_>>();
    assert!(counts.windows(2).all(|w| w[1] < w[0]), "{counts:?}");
    assert_eq!(counts[3], 2 + 3);
    assert!(stats.successful_images <= 11, "{stats:?}");
}

#[test]
fn incorrect_first_prime_denominator_falls_back_at_the_same_prime() {
    let first = PrimeIteratorU64::new(1 << 61).next().unwrap();
    // The true denominator agrees with (2*x+3)^24 at the first prime
    // only. Multiplying by this wrong guess would violate the degree cap.
    let expected = q_fraction(
        &vars(&["x"]),
        "(10^110+7)*x^10+3",
        &format!("(2*x+3)^24+{first}*x"),
    );
    let (stats, _) =
        assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel).max_degree(24));
    assert_eq!((stats.factor_hypotheses, stats.factor_reductions), (1, 0));
    assert_eq!(stats.denominator_fallbacks, 1);
    assert_eq!(stats.support_resets, 0);
    assert!(stats.support_fallbacks > 0, "{stats:?}");
}

#[test]
fn a_spurious_square_free_part_is_refuted_after_two_images() {
    let mut primes = PrimeIteratorU64::new(1 << 61);
    let (p, q) = (primes.next().unwrap(), primes.next().unwrap());
    let expected = q_fraction(
        &vars(&["x"]),
        "(10^140+1)*x^5+3",
        &format!("((10^17+3)*x^2+7*x+11)^4+{p}*{q}*x"),
    );
    let (stats, _) = assert_reconstructs_over_q(
        &expected,
        &settings()
            .method(BalancedZippel)
            .max_degree(8)
            .adaptive_lifting(true),
    );
    assert_eq!((stats.factor_hypotheses, stats.factor_reductions), (1, 0));
    assert_eq!(stats.denominator_fallbacks, 1);
    assert_eq!(stats.support_resets, 0);
    assert!(stats.support_fallbacks > 0, "{stats:?}");
}

#[test]
fn a_known_denominator_and_consecutive_unknown_powers_use_newton() {
    let expected = q_fraction(
        &vars(&["x"]),
        "1+(10^100+1)*x^3+(10^100+2)*x^4+(10^100+3)*x^5+x^8",
        "x^2+3*x+5",
    );
    // The numerator has known terms on both sides of the unknown interval.
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    assert_eq!(stats.factor_hypotheses, 0);
    assert_eq!(stats.linear_solves, 0);
    assert!(stats.support_reuses > 3 && stats.support_fallbacks == 0);
    assert_eq!(
        calls[&PrimeIteratorU64::new(1 << 61).nth(1).unwrap()],
        3 + 3
    );
}

#[test]
fn dense_univariate_images_use_cauchy_until_coefficients_freeze() {
    let vars = vars(&["x"]);
    let expected = q_fraction(
        &vars,
        "(10^88+7)*x^2+(10^88+11)*x+10^88+13",
        "x^3+(10^88+3)*x^2+(10^88+5)*x+10^88+9",
    );
    let (stats, _) = assert_reconstructs_over_q(
        &expected,
        &settings()
            .method(BalancedZippel)
            .reuse_rational_factors(false),
    );
    assert!(
        stats.support_reuses >= 4 && stats.support_fallbacks == 0,
        "{stats:?}"
    );
    assert_eq!(stats.linear_solves, 0);
}

#[test]
fn square_free_denominator_without_small_factors_keeps_ordinary_probes() {
    let dense = |power, offset| {
        (0..=50)
            .map(|j| format!("(10^{}+{})*x^{j}", power + j / 2, offset + j))
            .collect::<Vec<_>>()
            .join("+")
    };
    let expected = q_fraction(&vars(&["x"]), &dense(60, 101), &dense(50, 111));
    let settings = settings().method(BalancedZippel);
    let (ordinary, calls) =
        assert_reconstructs_over_q(&expected, &settings.clone().reuse_rational_factors(false));
    let (learned, reused_calls) = assert_reconstructs_over_q(&expected, &settings);
    assert_eq!(learned.factor_hypotheses, 0);
    assert_eq!(calls, reused_calls);
    assert_eq!(learned.probes, ordinary.probes);
}

#[test]
fn a_wrong_denominator_can_pass_reuse_but_fail_the_independent_checks() {
    let mut images = PrimeIteratorU64::new(1 << 61);
    let (p, q, r) = (
        images.next().unwrap(),
        images.next().unwrap(),
        images.next().unwrap(),
    );
    // Both of the first two images agree *everywhere* with 1/(2*x+3)^24.
    // The first two verification primes see the hidden term. The third
    // image refutes the factor and supplies enough bits to finish if we
    // kept the original residues of p and q.
    let expected = q_fraction(&vars(&["x"]), "1", &format!("(2*x+3)^24+{p}*{q}*x"));
    let settings = settings().method(BalancedZippel).max_degree(24);
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings.max_primes(6));
    let mut checks = PrimeIteratorU64::new(1 << 62);
    assert_eq!(calls[&checks.next().unwrap()], 1);
    assert_eq!(calls[&checks.next().unwrap()], 1);
    assert_eq!(calls[&checks.next().unwrap()], 3);
    assert_eq!(calls[&q], 3);
    assert!(calls[&r] > 24);
    assert_eq!(stats.successful_images, 3);
    assert_eq!(stats.factor_reductions, 1);
    assert_eq!(stats.support_fallbacks, 1);
    assert_eq!(stats.denominator_fallbacks, 1);
    assert_eq!(stats.support_resets, 0);
    assert_eq!(stats.candidate_refutations, 2);
}

#[test]
fn a_second_verification_prime_catches_an_identical_modular_function() {
    let p = PrimeIteratorU64::new(1 << 61).next().unwrap();
    let checks: Vec<_> = PrimeIteratorU64::new(1 << 62).take(6).collect();
    let v = vars(&["x"]);
    let expected = q_fraction(&v, "1", &format!("(2*x+3)^24+{p}*{}*x", checks[0]));
    let settings = settings()
        .method(BalancedZippel)
        .max_degree(24)
        .verification_points(5);
    // No number of samples at q_1 distinguishes the two functions.
    let mut one = settings.reconstructor::<QFraction>(&Z, v.clone());
    assert_eq!(
        one.reconstruct(q_oracle(&expected)).unwrap(),
        q_fraction(&v, "1", "(2*x+3)^24")
    );
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings.verification_primes(2));
    assert_eq!(calls[&checks[0]], 5);
    assert_eq!(calls[&checks[1]], 1);
    assert!(stats.candidate_refutations >= 1);
    assert_eq!(stats.denominator_fallbacks, 1);
    for q in stats.used_primes.iter().rev().take(2) {
        assert!(checks.contains(q));
        assert_eq!(calls[q], 5);
    }
}

#[test]
fn multiple_checks_keep_the_candidate_and_respect_the_prime_budget() {
    let v = vars(&["x"]);
    let expected = q_fraction(&v, "x+2", "x+1");
    let settings = settings().method(BalancedZippel).verification_primes(3);
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings.clone().max_primes(4));
    assert_eq!(stats.successful_images, 1);
    assert_eq!(stats.primes, 4);
    let mut short = settings
        .clone()
        .max_primes(3)
        .reconstructor::<QFraction>(&Z, v.clone());
    assert_eq!(
        short.reconstruct(q_oracle(&expected)),
        Err(ReconstructionError::PrimeLimit)
    );
    let mut invalid = settings
        .verification_primes(0)
        .reconstructor::<QFraction>(&Z, v);
    assert!(matches!(
        invalid.reconstruct(q_oracle(&expected)),
        Err(ReconstructionError::InvalidSettings(_))
    ));
}

/// A sum of proper fractions with small residues except, optionally, the
/// first. Expanding to one fraction creates much larger coefficients.
fn partial_sum(first: &str, power: usize) -> QFraction {
    let terms = (1..=12)
        .map(|i| {
            let c = if i == 1 {
                first.to_owned()
            } else {
                (i + 11).to_string()
            };
            format!(
                "({c})/({}*x^2+{}*x+{})^{power}",
                17 * i + 2,
                11 * i + 3,
                31 * i + 5
            )
        })
        .collect::<Vec<_>>()
        .join("+");
    q_fraction(&vars(&["x"]), &terms, "1")
}

#[test]
fn lift_partial_fractions_while_the_cofactor_is_unknown() {
    let v = vars(&["x"]);
    let remainder = q_fraction(&v, "3*x+7", "(10^95+7)*x^2+(10^70+9)*x+13");
    let settings = settings().method(BalancedZippel).verification_primes(2);
    let mut primes = PrimeIteratorU64::new(1 << 61).skip(1);
    let second = primes.next().unwrap();
    let third = primes.next().unwrap();
    for (first, power, extra) in [("3/7*x-5", 3, 0), ("10^20+7", 1, 2)] {
        let expected = &partial_sum(first, power) + &remainder;
        let (stats, calls) = assert_reconstructs_over_q(&expected, &settings);
        // Four unknowns for the proper fraction over the remaining quadratic.
        // The larger first residue needs a second image before it lifts.
        assert_eq!(calls[&second], 4 + extra + 3);
        assert_eq!(calls[&third], 4 + 3);
        assert_eq!(stats.support_fallbacks, 0);
    }
}

#[test]
fn adaptive_lifting_notices_when_stalled_residues_lift_together() {
    let v = vars(&["x"]);
    let scale = q_fraction(&v, "10^60+7", "1");
    let remainder = q_fraction(&v, "3*x+7", "(10^95+7)*x^2+(10^70+9)*x+13");
    let expected = &(&partial_sum("3", 1) * &scale) + &remainder;
    let settings = settings().method(BalancedZippel).adaptive_lifting(true);
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings);
    // Four primes give the residues enough bits, including the size margin.
    let fifth = PrimeIteratorU64::new(1 << 61).nth(4).unwrap();
    assert_eq!(calls[&fifth], 4 + 3);
    assert_eq!(stats.support_fallbacks, 0);
}

#[test]
fn a_factor_learned_later_reuses_earlier_images_for_its_residue() {
    let v = vars(&["x"]);
    let expected = q_fraction(
        &v,
        "(10^20+11)/((10^20+7)*x^2+9*x+13)^8 + 7/((10^95+7)*x^2+(10^70+9)*x+13)",
        "1",
    );
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    // Both the repeated factor and its residue need two primes. Replaying
    // the first image lets us omit the whole block at the third prime.
    let third = PrimeIteratorU64::new(1 << 61).nth(2).unwrap();
    assert_eq!(calls[&third], 4 + 3);
    assert_eq!(stats.support_fallbacks, 0);
}

#[test]
fn refuting_a_residue_preserves_the_unresolved_cofactor_crt() {
    let first = PrimeIteratorU64::new(1 << 61).next().unwrap();
    let remainder = q_fraction(&vars(&["x"]), "3*x+7", "(10^95+7)*x^2+(10^70+9)*x+13");
    let expected = &partial_sum(&format!("3+{first}"), 1) + &remainder;
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    assert_eq!(stats.support_fallbacks, 1);
    assert_eq!(stats.denominator_fallbacks, 0);
    assert_eq!(stats.support_resets, 0);
}

#[test]
fn small_partial_fractions_lift_in_one_image_including_repeated_poles() {
    let settings = settings()
        .method(BalancedZippel)
        .verification_primes(2)
        .max_primes(3);
    for power in [1, 3] {
        let (stats, _) = assert_reconstructs_over_q(&partial_sum("3/7*x-5", power), &settings);
        assert_eq!(stats.successful_images, 1);
        assert_eq!(stats.primes, 3);
    }
}

#[test]
fn mixed_partial_fractions_only_interpolate_the_unresolved_block() {
    let expected = partial_sum("10^140+7", 1);
    let (stats, calls) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    assert!(stats.successful_images >= 8);
    assert_eq!(stats.support_fallbacks, 0);
    let second = PrimeIteratorU64::new(1 << 61).nth(1).unwrap();
    assert_eq!(calls[&second], 2 + 3);
}

#[test]
fn a_wrong_partial_fraction_falls_back_without_losing_the_denominator() {
    let first = PrimeIteratorU64::new(1 << 61).next().unwrap();
    let expected = partial_sum("10^140+7", 1);
    // The first block is still large. Hide a change in a different block,
    // so the other small residues give a plausible but wrong prediction.
    let v = vars(&["x"]);
    let extra = q_fraction(&v, &first.to_string(), "36*x^2+25*x+67");
    let expected = &expected + &extra;
    let (stats, _) = assert_reconstructs_over_q(&expected, &settings().method(BalancedZippel));
    assert_eq!(stats.support_fallbacks, 1);
    assert_eq!(stats.denominator_fallbacks, 0);
    assert_eq!(stats.support_resets, 0);
}

#[test]
fn recombine_split_higher_degree_factors_before_lifting() {
    let den = (1..=20)
        .map(|j| format!("({}*x^{}+{}*x+{})", 100 + j, 3 + j % 6, 2 * j + 1, 231 + j))
        .collect::<Vec<_>>()
        .join("*");
    let expected = q_fraction(&vars(&["x"]), "(10^138+7)*x^4+(10^154+5)*x+11", &den);
    let (stats, _) = assert_reconstructs_over_q(
        &expected,
        &settings().method(BalancedZippel).initial_degree_bound(512),
    );
    assert!(stats.probes < 250, "{stats:?}");
}

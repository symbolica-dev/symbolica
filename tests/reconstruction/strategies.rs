//! Automatic method selection, the strategies that save probes, and the probe
//! points that outputs share. The probe counts, choices and shared points
//! asserted here follow from the heuristics and may change when they are tuned.
//! Every table row runs with each of the `SEEDS`.
use crate::common::*;

const SEEDS: [u64; 3] = [1, 17, 41];
const XZ: &[&str] = &["x", "z"];
const XY: &[&str] = &["x", "y"];
const XYZ: &[&str] = &["x", "y", "z"];
const XYWZ: &[&str] = &["x", "y", "w", "z"];

#[test]
fn automatic_selects_the_expected_method() {
    let field = field();
    // (variables, numerator, denominator, initial degree bound, selected method,
    // probes at most). 2000 is the loose cap these rows always had.
    #[rustfmt::skip]
    let rows: [(&[&str], &str, &str, u16, ReconstructionMethod, usize); 9] = [
        // A denominator that separates into a part in z and a part in x, y.
        (XYZ, "x^2+y*z+1", "(z+1)*(x+y+2)", 10, BalancedZippelSeparated, 2000),
        // Low total degree.
        (XYZ, "(x+y+z+1)^5", "(x+2*y+3*z+1)^4", 10, CuytLeePruned, 2000),
        (XYZ, "(x+y+z+1)^5", "x-y+(x*y*z)^3", 10, CuytLeePruned, 2000),
        (XYZ, "x-y+(x*y*z)^3", "(x+y+z+1)^5", 10, CuytLeePruned, 2000),
        // High individual degrees; the survey rows are reused as balanced rows.
        (XYZ, "x^4*y^4*z^4*(x+y+z+1)^3", "(x+y+z)^3", 10, BalancedZippel, 2000),
        (XYZ, "x^20+y^20+z^20", "x^20-y^20+2*z^20", 40, BalancedZippel, 192),
        // The total degree exceeds the bound but every individual degree fits.
        (XYZ, "x*y*z+1", "x+y*z+2", 2, BalancedZippel, 2000),
        // A factor solely in the last variable leaves the dense earlier
        // prefixes intact. Keep the selected pruned method for the quotient.
        (XYZ, "(z-2)*(z-3)*((1+x+y+z)^8-1)", "(1+x+y+z)^8-1+x^8",
            24, CuytLeePruned, 520),
        // Univariate factors seen in the slices are removed first.
        (XYZ, "x^2*(x+2)^3*(y-3)^2*(z+4)^3*(1+x+y+z)^3",
            "y*(x-5)^2*(y+6)^3*(z-7)^2*(2+x+2*y+3*z)^2", 20, BalancedZippel, 160),
    ];
    for (names, num, den, degree, selected, budget) in rows {
        let vars = vars(names);
        let (n, d) = (poly(&field, &vars, num), poly(&field, &vars, den));
        for seed in SEEDS {
            let settings = settings().seed(seed).initial_degree_bound(degree);
            let stats = assert_reconstructs(&fraction(&n, &d), ratio(&n, &d), &settings);
            let case = format!("{num}/{den}, seed {seed}: {stats:?}");
            assert_eq!(stats.selected_methods, [selected], "{case}");
            assert!(stats.selection_probes > 0, "{case}");
            assert_eq!(
                (stats.attempts, stats.separation_fallbacks),
                (1, 0),
                "{case}"
            );
            assert!(stats.probes <= budget, "{case}");
            // Each selection path stops after exactly `max_probes` calls.
            for limit in [1, 3, 5] {
                let calls = Calls::new();
                let (result, _) = try_reconstruct::<Fraction, _>(
                    &settings.clone().max_degree(degree).max_probes(limit),
                    &field,
                    vars.clone(),
                    |f, p| {
                        calls.add();
                        ratio(&n, &d)(f, p)
                    },
                );
                assert_eq!(
                    (result.map(|_| ()).unwrap_err(), calls.get()),
                    (ReconstructionError::ProbeLimit, limit),
                    "{num}/{den}, seed {seed}"
                );
            }
        }
    }
}

#[test]
fn automatic_selection_reuses_its_first_slice_in_two_variables() {
    // Selection reconstructs the first row from the same random stream as the
    // explicit method, so it costs no extra probes.
    let field = field();
    #[rustfmt::skip]
    let rows = [
        ("x^4+x*z+z^3+2", "(x^2-1)*(z^4+2*z+3)", BalancedZippelSeparated),
        ("x^3+z+1", "x*z+x^2+2", BalancedZippel),
        ("x^3+z^4+1", "x^7*(z+3)", BalancedZippelSeparated),
    ];
    for (num, den, selected) in rows {
        for seed in SEEDS {
            let settings = settings().seed(seed).initial_degree_bound(12);
            let explicit = settings.clone().method(selected);
            let explicit = assert_reconstructs_ratio(&field, &vars(XZ), num, den, &explicit);
            let automatic = assert_reconstructs_ratio(&field, &vars(XZ), num, den, &settings);
            let case = format!("{num}/{den}, seed {seed}: {explicit:?} {automatic:?}");
            for stats in [&explicit, &automatic] {
                assert_eq!(stats.selected_methods, [selected], "{case}");
                assert_eq!(stats.separation_fallbacks, 0, "{case}");
            }
            assert!(automatic.selection_probes > 0, "{case}");
            assert_eq!(automatic.probes, explicit.probes, "{case}");
        }
    }
}

#[test]
fn reconstruction_stays_within_known_probe_budgets() {
    let field = field();
    let eq28 = ("(d+13)^30*(y^2+9)^7+1", "(d-4)^29*(y^2-1)^5");
    let with = |method, degree| settings().method(method).initial_degree_bound(degree);
    let automatic = |degree| settings().initial_degree_bound(degree);
    // (variables, numerator, denominator, settings, probes at most)
    #[rustfmt::skip]
    let rows: [(&[&str], &str, &str, Settings, usize); 15] = [
        // Smirnov–Zeng, arXiv:2409.19099, Eq. (28) in the order (y, d). Their
        // Table 2 has 509 probes for balanced Zippel and 306 with the separated
        // denominator: 31 for the first slice, 62 for the first row, 30 for
        // each of the 7 other rows and 3 final checks. That is without the
        // degree race, which is on by default and saves a few more.
        (&["y", "d"], eq28.0, eq28.1, with(BalancedZippel, 64).degree_race(false), 451),
        (&["y", "d"], eq28.0, eq28.1, with(BalancedZippel, 64), 448),
        (&["y", "d"], eq28.0, eq28.1, with(BalancedZippelSeparated, 64).degree_race(false), 306),
        (&["y", "d"], eq28.0, eq28.1, with(BalancedZippelSeparated, 64), 303),
        // Monomial factors are removed before the homogeneous reconstruction.
        (XYZ, "(1+x+y+z)^6", "x^6*y^5*z^4*(1+x*y+y*z+z*x)", with(CuytLeePruned, 32), 500),
        (XYZ, "x^6*y^5*z^4*(1+x*y+y*z+z*x)", "(1+x+y+z)^6", with(CuytLeePruned, 32), 500),
        (XYZ, "x^4*(1+x+y+z)^6", "y^5*z^6*(1+x*y+y*z+z*x)", with(CuytLeePruned, 32), 500),
        // Monomial factors learned from the first balanced row are removed.
        (XY, "y^20*(x^4+x^3*y+x^2*y^2+x*y^3+y^4)", "x^3+x^2*y+x*y^2+y^3+1",
            with(BalancedZippel, 40), 100),
        (XY, "x^3+x^2*y+x*y^2+y^3+1", "y^20*(x^4+x^3*y+x^2*y^2+x*y^3+y^4)",
            with(BalancedZippel, 40), 100),
        // Automatic: homogeneous reconstruction of x, y, w after separating the
        // factors in z.
        (XYWZ, "(z+3)^5", "(x+w)*(x+y+w)^4*(z+2)^4", automatic(20), 160),
        // Automatic: a low-degree remainder reuses the survey in balanced rows.
        (XYWZ, "(z+3)^4", "(x+y)^3*(x+y+w)*(z+5)", automatic(20), 77),
        // Automatic: constant and univariate candidates from the slices are
        // checked in all variables at little cost.
        (XYZ, "0", "1", automatic(8), 11),
        (XYZ, "1", "1", automatic(8), 11),
        (XYZ, "7", "1", automatic(8), 11),
        (XYZ, "z^2+z+1", "z+3", automatic(8), 20),
    ];
    for (names, num, den, settings, budget) in rows {
        for seed in SEEDS {
            let settings = settings.clone().seed(seed);
            let stats = assert_reconstructs_ratio(&field, &vars(names), num, den, &settings);
            let case = format!("{num}/{den}, seed {seed}: {stats:?}");
            assert!(stats.probes <= budget, "{case}");
            assert_eq!(
                (stats.attempts, stats.separation_fallbacks),
                (1, 0),
                "{case}"
            );
        }
    }
}

#[test]
fn strategies_save_probes() {
    let field = field();
    let with = |method, degree| settings().method(method).initial_degree_bound(degree);
    let pruning = [with(CuytLeePruned, 32), with(CuytLee, 32)];
    let automatic = settings().initial_degree_bound(20);
    // (variables, numerator, denominator, [cheaper, dearer] settings, probes
    // saved at least, whether the cheaper count starts after selection)
    #[rustfmt::skip]
    let rows: [(&[&str], &str, &str, [Settings; 2], usize, bool); 7] = [
        // Pruned Cuyt–Lee finishes the homogeneous parts with few unknowns first.
        (XYZ, "(1+x+y+z)^6", "1", pruning.clone(), 1, false),
        (XYZ, "(1+x)^8+y^8+z^8", "1", pruning.clone(), 1, false),
        (XYZ, "(1+x+y+z)^6-1", "y-z+(x*y*z)^3", pruning, 1, false),
        // Automatic reuses the last-variable row reconstructed during selection.
        (XYZ, "(x+2)^3*(y+3)^2*(z+4)^7+x*y+1", "(x+y+2)*(z+5)^5",
            [automatic.clone(), with(BalancedZippelSeparated, 20)], 10, true),
        // Automatic separates a rational factor in z.
        (XYWZ, "(x+y+w+2)*(z+3)^5", "(x+y+w+1)^4*(x+2*y+w+3)*(z+2)^4",
            [automatic.clone(), with(BalancedZippel, 20)], 21, false),
        // Automatic removes a numerator factor in z common to the slices.
        (XYWZ, "(z+7)^6*((x+y+w+1)^5*z+(x+2*y+w+3)^4)", "(z+3)^3*(x+y+w+2)",
            [automatic, with(BalancedZippelSeparated, 20)], 41, false),
        // Separated denominator rows combine with a completed numerator.
        (XYWZ, "x*z+y+1", "(x+y+w+1)^4*(z+3)^2",
            [with(BalancedZippelSeparated, 12), with(BalancedZippel, 12)], 41, false),
    ];
    for (names, num, den, [cheaper, dearer], saving, after_selection) in rows {
        for seed in SEEDS {
            let run = |settings: &Settings| {
                let settings = settings.clone().seed(seed);
                let stats = assert_reconstructs_ratio(&field, &vars(names), num, den, &settings);
                let case = format!("{num}/{den}, seed {seed}: {stats:?}");
                assert_eq!(
                    (stats.attempts, stats.separation_fallbacks),
                    (1, 0),
                    "{case}"
                );
                stats
            };
            let (cheaper, dearer) = (run(&cheaper), run(&dearer));
            let selection = if after_selection {
                cheaper.selection_probes
            } else {
                0
            };
            assert!(
                cheaper.probes - selection + saving <= dearer.probes,
                "{num}/{den}, seed {seed}: {cheaper:?} {dearer:?}"
            );
        }
    }
}

#[test]
fn row_support_reuse_saves_probes() {
    // Balanced rows after the first are interpolated on its exponents.
    let field = field();
    for den in ["x^20-y^20+2*z^20", "(x^20+1)*(y^20+1)*(z^20+1)"] {
        for method in [BalancedZippel, BalancedZippelSeparated] {
            let settings = settings().method(method).initial_degree_bound(32);
            for seed in SEEDS {
                let [without, with] = [false, true].map(|reuse| {
                    let settings = settings.clone().seed(seed).reuse_row_support(reuse);
                    let num = "x^20+y^20+z^20";
                    assert_reconstructs_ratio(&field, &vars(XYZ), num, den, &settings)
                });
                let case = format!("{method:?}, {den}, seed {seed}: {with:?} {without:?}");
                assert!(without.sparse_rows == 0 && with.sparse_rows > 0, "{case}");
                assert!(with.probes < without.probes, "{case}");
            }
        }
    }
}

#[test]
fn sparse_additive_slices_are_checked_for_mixed_terms() {
    let field = field();
    let variables = vars(&["a", "b", "c", "d", "e"]);
    let additive = "a^12+b^12+c^12+d^12+e^12";
    let mixed = format!("{additive}+a*c^12");
    let den = "1+a^12-b^12+2*c^12-d^12+e^12";
    for seed in SEEDS {
        let settings = settings()
            .method(BalancedZippel)
            .initial_degree_bound(32)
            .seed(seed);
        let plain = assert_reconstructs_ratio(&field, &variables, additive, den, &settings);
        let with_product = assert_reconstructs_ratio(&field, &variables, &mixed, den, &settings);
        // The mixed term forces ordinary lifting at c. Both subsequent
        // additive extensions still succeed in the same attempt.
        assert_eq!((plain.attempts, with_product.attempts), (1, 1));
        assert!(plain.probes < with_product.probes);

        // The last variable has different exponents from the preceding
        // additive stage. Reject the predicted support and discover its row.
        let changed = assert_reconstructs_ratio(
            &field,
            &variables,
            &additive.replace("e^12", "e^15"),
            den,
            &settings,
        );
        assert_eq!(changed.attempts, 1);
        assert!(changed.sparse_row_fallbacks > 0);
    }
}

#[test]
fn outputs_share_probe_points_for_the_same_seed() {
    // Sample points are keyed by their role, not drawn in sequence. Functions
    // with the same variables and settings are therefore sampled at the same
    // points while their reconstructions take the same steps: here every point
    // of the cheaper output is a point of the other one, so an oracle computing
    // several outputs at once can cache them.
    let field = field();
    let xyz = vars(XYZ);
    let n = [
        poly(&field, &xyz, "(x+y+z+3)^3+1"),
        poly(&field, &xyz, "(x+2*y+3*z+5)^5+1"),
    ];
    let d = poly(&field, &xyz, "(x+y+2*z+7)^2");
    for method in [BalancedZippel, CuytLee, CuytLeePruned, HuMonagan] {
        for seed in SEEDS {
            for order in [[0, 1], [1, 0]] {
                let mut cache = HashMap::new();
                let mut requests = [0; 2];
                for output in order {
                    let (result, stats) = reconstruct(
                        &field,
                        &xyz,
                        |f, p| {
                            requests[output] += 1;
                            let values = cache
                                .entry(p.to_vec())
                                .or_insert_with(|| n.each_ref().map(|n| ratio(n, &d)(f, p)));
                            values[output]
                        },
                        &settings()
                            .method(method)
                            .seed(seed)
                            .initial_degree_bound(32),
                    );
                    assert_eq!(result, fraction(&n[output], &d));
                    assert_eq!(stats.probes, requests[output]);
                }
                assert_eq!(
                    cache.len(),
                    requests[0].max(requests[1]),
                    "{method:?}, seed {seed}, order {order:?}: {requests:?} requests"
                );
            }
        }
    }
    // Over Q, the images modulo the same primes share points as well.
    let vars = vars(&["x", "d"]);
    let expected = [
        q_fraction(&vars, "(10^110+37)*(x+d+3)^3+1", "(x+d+7)^2"),
        q_fraction(&vars, "(10^110+41)*(x+2*d+5)^5+1", "(x+d+7)^2"),
    ];
    let mut oracles = expected.each_ref().map(q_oracle);
    let mut cache = HashMap::new();
    let mut requests = [0; 2];
    for output in 0..2 {
        let (result, stats, _) = reconstruct_over_q(
            &vars,
            |f, p| {
                requests[output] += 1;
                cache
                    .entry((f.get_prime(), p.to_vec()))
                    .or_insert_with(|| oracles.each_mut().map(|oracle| oracle(f, p)))[output]
            },
            &settings().seed(3).initial_degree_bound(32),
        );
        assert_eq!(result, expected[output]);
        assert!(stats.support_reuses >= 3, "{stats:?}");
        assert!(stats.primes <= 32, "{stats:?}");
    }
    assert_eq!(
        cache.len(),
        requests[0].max(requests[1]),
        "{requests:?} requests"
    );
}

/// One attempt, in which a separation hypothesis was rejected.
fn one_fallback(s: &ReconstructionStats) -> bool {
    s.attempts == 1 && s.separation_fallbacks == 1
}

/// [`one_fallback`] to balanced Zippel, within the loose cap of 2000 probes
/// that these scenarios always had.
fn one_fallback_to_balanced(s: &ReconstructionStats) -> bool {
    one_fallback(s) && s.selected_methods == [BalancedZippel] && s.probes <= 2000
}

#[test]
fn rejected_hypotheses_fall_back() {
    // Each oracle adds a term `h` that vanishes on the first slices, so that
    // they suggest a structure the function does not have (see `Hidden`).
    let field = field();
    type Witness = fn(&ReconstructionStats) -> bool;
    let with = |method| settings().method(method);
    let automatic = |degree| settings().initial_degree_bound(degree);
    // (variables, numerator, denominator, variables of `h`, settings, what must happen)
    // The probe caps are the limits these scenarios were written with.
    #[rustfmt::skip]
    let rows: [(&[&str], &str, &str, &[usize], Settings, Witness); 14] = [
        // The degree profile at the first y loses four degrees in x, and the
        // monomial factors learned there are wrong.
        (XY, "x^2+h*x^6", "y^3*(x+2)", &[1], with(CuytLeePruned).initial_degree_bound(16),
            |s| s.attempts == 2),
        // The denominator does not separate.
        (XY, "x*y+3*x+5", "x+y+7", &[], with(BalancedZippelSeparated), one_fallback),
        // The first anchor of y is a zero of the x coefficient.
        (XY, "1+h*x", "1", &[1], with(BalancedZippel).initial_degree_bound(8), |s| s.attempts > 1),
        // A separated numerator and a non-separable denominator.
        (XYWZ, "1", "(x+y+w+1)^3*(z+3)^2+w*z", &[],
            with(BalancedZippelSeparated).initial_degree_bound(12), one_fallback),
        // Automatic: x^7 is hidden on the survey row reused for balanced Zippel.
        (XYZ, "x^20+y^20+z^20+h*x^7", "x^20-y^20+2*z^20", &[1], automatic(40),
            |s| (2..=3).contains(&s.attempts) && s.selected_methods == [BalancedZippel]
                && s.probes <= 1500),
        // Automatic: the denominator x^2-1 on the first slice has a mixed factor
        // elsewhere.
        (XZ, "x^2+z+5", "(x^2-1)*(z+3)+h*(x+1)", &[1], automatic(12),
            |s| one_fallback_to_balanced(s) && s.probes <= 150),
        // Automatic: the whole function seems to factor on both pilot slices.
        (XYZ, "(x+y+1)*(z+3)^2+h*z", "(x+2*y+1)*(z+5)", &[0, 0], automatic(12),
            one_fallback_to_balanced),
        // Automatic: the numerator seems to have a factor in z.
        (XYZ, "(x*z+y+1)*(z+7)^4+h*z", "(x+y+3)*(z+2)", &[0, 0], automatic(12),
            one_fallback_to_balanced),
        // Automatic: both pilot slices are constant.
        (XYZ, "1+h", "1", &[0, 0], automatic(8), |s| one_fallback(s) && s.probes <= 300),
        // Automatic: both pilot slices are univariate in z.
        (XYZ, "z^2+z+1+h", "z+3", &[0, 0], automatic(8), |s| one_fallback(s) && s.probes <= 300),
        // Automatic: the remainder after separating the factors in z seems to be
        // a polynomial in 1/w on the first x row.
        (XYWZ, "(z+3)^5+h*z", "(x+w)*(x+y+w)^4*(z+2)^4", &[0, 0, 2], automatic(20),
            one_fallback_to_balanced),
        // Automatic: univariate factors sampled on two slices in x do not divide.
        (XYZ, "(x+2)^2*(z+4)^3*(1+x+y+z)^3+h", "(y+6)^2*(z-7)^2*(2+x+2*y+3*z)^2", &[0, 0],
            automatic(20), |s| (2..=3).contains(&s.attempts) && s.probes <= 5000),
        // A sparse row misses a power of x that the first y row has.
        (XY, "x^20+y^20+1+h*y", "x^20-y^20+3", &[1, 0],
            with(BalancedZippel).initial_degree_bound(32),
            |s| s.probes <= 2000 && s.sparse_rows > 0 && s.sparse_row_fallbacks > 0),
        // HuMonagan: the first slice in x is zero, so it cannot fix the scale of
        // the denominator.
        (XY, "h*(x+1)", "x+y+3", &[1], with(HuMonagan), |s| s.attempts == 2 && s.probes <= 1000),
    ];
    for (names, num, den, hidden, settings, witness) in rows {
        let extended = vars(&[names, &["h"]].concat());
        let vars = vars(names);
        let (n, d) = (poly(&field, &extended, num), poly(&field, &extended, den));
        for seed in SEEDS {
            let hidden = Hidden::new(hidden);
            let settings = settings.clone().seed(seed);
            let (result, stats) = reconstruct(&field, &vars, hidden.oracle(&n, &d), &settings);
            let case = format!("{num}/{den}, seed {seed}: {stats:?}");
            assert_eq!(result, hidden.expected(&n, &d, &vars), "{case}");
            assert!(witness(&stats), "{case}");
        }
    }
}

/// The keyed sample streams of the implementation (`src/poly/reconstruction/keys.rs`),
/// written out again: SplitMix64 words, keys that absorb one word at a time,
/// and uniform nonzero residues by rejection.
mod keyed_stream {
    const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn with(key: u64, word: u64) -> u64 {
        mix(key.wrapping_add(GAMMA) ^ mix(word))
    }

    fn nonzero(key: u64, prime: u64, index: u64) -> u64 {
        let n = prime - 1;
        let excess = (u64::MAX % n + 1) % n;
        let mut state = with(key, index);
        loop {
            state = state.wrapping_add(GAMMA);
            let word = mix(state);
            if word <= u64::MAX - excess {
                return word % n + 1;
            }
        }
    }

    /// The coordinates of the main anchor of the first attempt, in the
    /// caller's variable order.
    pub fn first_anchor(seed: u64, prime: u64, variables: usize) -> Vec<u64> {
        let root = with(with(0, seed), prime);
        let anchor = with(with(root, u64::from_be_bytes(*b"anchor\0\0")), 0);
        (0..variables as u64)
            .map(|i| nonzero(anchor, prime, i))
            .collect()
    }
}

#[test]
fn a_failed_first_survey_falls_back_to_a_consistent_anchor() {
    // The denominator has a pole plane through the first survey anchor in z,
    // so every probe of the first-variable survey is a pole, while the
    // last-variable pilots are usable. No oracle query reveals that anchor
    // before the survey, so the test derives it from the keyed stream of the
    // implementation, written out again. The test thereby also pins the
    // derivation of the sample points.
    let field = field();
    let vars = vars(XYZ);
    let n = poly(&field, &vars, "x+y+z+1");
    let z = poly(&field, &vars, "z");
    for seed in SEEDS {
        let anchor: Vec<_> = keyed_stream::first_anchor(seed, field.get_prime(), 3)
            .into_iter()
            .map(|x| field.to_element(x))
            .collect();
        let d = (&z - &z.constant(anchor[2])) * &poly(&field, &vars, "x-y+z+5");
        let settings = settings().seed(seed).initial_degree_bound(8);
        let stats = assert_reconstructs(&fraction(&n, &d), ratio(&n, &d), &settings);
        // Every probe of the failed survey is a pole; 152 is the measured count.
        assert!(stats.poles >= 152, "{stats:?}");
        assert!(stats.probes <= 400 && stats.attempts == 1, "{stats:?}");
        assert_eq!(stats.selected_methods, [BalancedZippel]);
    }
}

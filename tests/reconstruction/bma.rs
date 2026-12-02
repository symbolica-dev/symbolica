//! The sparse BMA methods, `PolynomialBma` and `HuMonagan`.
use crate::common::*;

#[test]
fn sample_count_depends_on_terms_not_degree() {
    let field = field();
    let vars = vars(&["x", "y", "z"]);
    for seed in [3, 19] {
        let settings = settings()
            .method(PolynomialBma)
            .initial_degree_bound(2000)
            .seed(seed);
        let probes = [5, 50, 500, 2000].map(|degree| {
            let num = format!("3*x^{degree}*y^2+5*y^{degree}*z^3+7*z^{degree}*x+11");
            let stats = assert_reconstructs_polynomial(&field, &vars, &num, &settings);
            assert!(stats.bma_sequences > 0);
            stats.probes
        });
        // 2 * 4 terms and 3 checks for the recurrence, then 3 verification points.
        assert!(
            probes.iter().all(|&p| p == probes[0] && p <= 14),
            "{probes:?}"
        );
    }
}

#[test]
fn missing_samples_are_retried() {
    // A missing value breaks the geometric sequence, so the attempt is
    // restarted at a new anchor.
    let field = field();
    let vars = vars(&["x"]);
    let (n, one) = (poly(&field, &vars, "x^100+1"), poly(&field, &vars, "1"));
    let calls = Cell::new(0);
    let stats = assert_reconstructs(
        &n,
        |f, p| {
            calls.set(calls.get() + 1);
            (calls.get() != 2).then(|| ratio(&n, &one)(f, p).unwrap())
        },
        &settings().method(PolynomialBma),
    );
    assert_eq!((stats.attempts, stats.poles), (2, 1));
}

#[test]
fn degree_bounds_make_small_fields_injective() {
    // The uniform box of degree 300 in two variables does not fit in Z_65537,
    // but the explicit box [3, 2] does.
    let field = Zp64::new(65537);
    let settings = settings()
        .method(PolynomialBma)
        .initial_degree_bound(300)
        .bma_degree_bounds(vec![3, 2]);
    assert_reconstructs_polynomial(&field, &vars(&["x", "y"]), "x^3*y^2+7*x+11", &settings);
}

#[test]
fn roots_that_sum_to_zero_are_accepted() {
    // The monomial values `alpha^e` of these supports sum to zero for the
    // primitive root `alpha` of the field, independently of the random shift.
    for (prime, polynomial) in [(577, "1+x^12+x^20"), (641, "3+2*x^20+5*x^21")] {
        let field = Zp64::new(prime);
        let settings = settings().method(PolynomialBma);
        assert_reconstructs_polynomial(&field, &vars(&["x"]), polynomial, &settings);
    }
}

#[test]
fn a_misleading_zero_sequence_is_checked_at_fresh_points() {
    let field = field();
    let vars = vars(&["x"]);
    // The geometric sequence starts at the first query `r` and advances by the
    // generator `alpha` of the field: a polynomial with the roots
    // r, r*alpha, r*alpha^2, r*alpha^3 makes its first four samples zero.
    let (_, generator, _) = SMOOTH_PRIMES
        .iter()
        .find(|(p, _, _)| *p == field.get_prime())
        .unwrap();
    let alpha = field.to_element(u64::from(*generator));
    for seed in [17, 18] {
        let roots = RefCell::new(Vec::new());
        let (result, stats) = reconstruct_as::<Poly>(
            &field,
            &vars,
            |f, p| {
                let mut roots = roots.borrow_mut();
                if roots.is_empty() {
                    let mut root = p[0];
                    for _ in 0..4 {
                        roots.push(root);
                        f.mul_assign(&mut root, &alpha);
                    }
                }
                Some(
                    roots
                        .iter()
                        .fold(f.one(), |v, r| f.mul(&v, &f.sub(&p[0], r))),
                )
            },
            &settings().method(PolynomialBma).seed(seed),
        );
        let x = poly(&field, &vars, "x");
        let n = roots
            .borrow()
            .iter()
            .fold(x.one(), |n, r| &n * &(&x - &x.constant(*r)));
        assert_eq!(result, n);
        assert_eq!(stats.attempts, 2, "{stats:?}");
    }
}

#[test]
fn the_box_over_q_is_clamped_to_the_largest_smooth_prime() {
    // The default box of degree 128 in 9 variables exceeds every smooth prime
    // below 2^63; it is clamped as over Z_p.
    let expected = q_fraction(&numbered_vars(9), "v0*v8+3", "1");
    assert_reconstructs_polynomial_over_q(&expected, &settings().method(PolynomialBma));
}

#[test]
fn hu_monagan_tries_a_polynomial_first() {
    // The polynomial probe of `HuMonagan` saves the rational rows when the
    // function is a polynomial; without it, the rows reconstruct it as well.
    let field = field();
    let vars = vars(&["x", "y"]);
    for (num, den) in [("3*x^5*y^2+5*y^4+7", "1"), ("x^3+y", "x*y+2")] {
        let [without, with] = [0, 32].map(|samples| {
            let settings = settings()
                .method(HuMonagan)
                .bma_polynomial_probe_limit(samples);
            assert_reconstructs_ratio(&field, &vars, num, den, &settings).probes
        });
        if den == "1" {
            assert!(with < without, "{num}: {with} and {without} probes");
        }
    }
}

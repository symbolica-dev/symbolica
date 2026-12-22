//! Tests for core univariate-polynomial arithmetic.

use crate::{
    atom::AtomCore,
    domains::{
        Field, Ring, RingOps, RootRing, SampleableRing,
        finite_field::{FiniteFieldCore, Zp, Zp64},
        integer::Z,
        rational::{Q, Rational},
    },
    parse,
    poly::univariate::{
        DenseFiniteFieldRootContext, UnivariatePolynomial, UnivariatePolynomialRing,
        UnivariatePolynomialSamplingPolicy,
    },
    tensors::matrix::Matrix,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

#[test]
fn univariate_polynomial_roots() {
    let f = parse!("2*x*(x-1)")
        .to_polynomial::<_, u16>(&Z, None)
        .to_univariate_from_univariate(0);
    let ring = UnivariatePolynomialRing::from_polynomial(&f);
    assert_eq!(ring.try_pow(&f.pow(2), (1, 2)), Ok(f.clone()));
    assert_eq!(f.try_root(2), Err(crate::domains::PowerError::NoRoot));
    assert_eq!(f.zero().try_root(2), Ok(f.zero()));
}

#[test]
fn partial_fraction_digits_and_collisions() {
    let field = Zp64::new(101);
    let poly = |s: &str| {
        parse!(s)
            .to_polynomial::<_, u16>(&field, None)
            .to_univariate_from_univariate(0)
    };
    let factor = poly("(x+2)*(2*x+1)");
    let numerator = poly("(3+x+7*((x+2)*(2*x+1))^2)*(x+4)+5*((x+2)*(2*x+1))^3");
    let project = |d| numerator.partial_fraction_coefficients(&poly(d), &factor, 3);
    assert_eq!(
        project("((x+2)*(2*x+1))^3*(x+4)").unwrap(),
        [3, 1, 0, 0, 7, 0].map(|i| field.to_element(i))
    );
    assert!(project("((x+2)*(2*x+1))^3*(x+2)").is_none());
    assert!(project("((x+2)*(2*x+1))^4").is_none());
    assert!(project("((x+2)*(2*x+1))^3+1").is_none());
}

#[test]
fn positive_root_bound_does_not_underflow_or_overflow() {
    let tiny = parse!("2^2000*x-1")
        .to_polynomial::<_, u16>(&Z, None)
        .to_univariate_from_univariate(0);
    let large = parse!("x-2^2000")
        .to_polynomial::<_, u16>(&Z, None)
        .to_univariate_from_univariate(0);
    let tiny_bound = tiny.max_real_root_bound();
    let large_bound = large.max_real_root_bound();
    assert!(tiny_bound > crate::domains::rational::Rational::zero());
    assert!(tiny.map_coeff(|c| c.into(), Q).evaluate(&tiny_bound) > 0);
    assert!(large.map_coeff(|c| c.into(), Q).evaluate(&large_bound) > 0);
    assert_eq!(tiny.isolate_real_root_intervals().len(), 1);
    assert_eq!(large.isolate_real_root_intervals().len(), 1);
}

fn polynomial_with_roots(
    field: &Zp64,
    roots: &[u64],
) -> Vec<<Zp64 as crate::domains::Set>::Element> {
    let mut polynomial = vec![field.one()];
    for root in roots {
        let root = field.to_element(*root);
        let mut product = vec![field.zero(); polynomial.len() + 1];
        for (degree, coefficient) in polynomial.iter().enumerate() {
            field.sub_mul_assign(&mut product[degree], coefficient, &root);
            field.add_assign(&mut product[degree + 1], coefficient);
        }
        polynomial = product;
    }
    polynomial
}

#[test]
fn dense_finite_field_root_context_finds_distinct_nonzero_roots() {
    // Hu-Monagan starts its smooth-prime search here, above i64::MAX.
    let field = Zp64::new(10_030_613_004_288_000_001);
    let expected = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377];
    let polynomial = polynomial_with_roots(&field, &expected);
    let mut context = DenseFiniteFieldRootContext::new(&field);

    let mut actual = context
        .find_distinct_nonzero_roots(&polynomial)
        .unwrap()
        .iter()
        .map(|root| field.from_element(root))
        .collect::<Vec<_>>();
    actual.sort_unstable();

    assert_eq!(actual, expected);
}

#[test]
fn dense_finite_field_root_context_uses_u32_fields() {
    let field = Zp::new(1_088_391_169);
    let expected = [1u32, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377];
    let mut polynomial = vec![field.one()];
    for root in expected {
        let root = field.to_element(root);
        let mut product = vec![field.zero(); polynomial.len() + 1];
        for (degree, coefficient) in polynomial.iter().enumerate() {
            field.sub_mul_assign(&mut product[degree], coefficient, &root);
            field.add_assign(&mut product[degree + 1], coefficient);
        }
        polynomial = product;
    }

    let mut context = DenseFiniteFieldRootContext::new(&field);
    let mut actual = context
        .find_distinct_nonzero_roots(&polynomial)
        .unwrap()
        .iter()
        .map(|root| field.from_element(root))
        .collect::<Vec<_>>();
    actual.sort_unstable();

    assert_eq!(actual, expected);
}

#[test]
fn dense_finite_field_root_context_rejects_repeated_roots() {
    let field = Zp64::new(17);
    let polynomial = polynomial_with_roots(&field, &[3, 3]);
    let mut context = DenseFiniteFieldRootContext::new(&field);

    assert!(context.find_distinct_nonzero_roots(&polynomial).is_none());
}

#[test]
fn dense_finite_field_root_context_rejects_zero_roots() {
    let field = Zp64::new(17);
    let polynomial = polynomial_with_roots(&field, &[0, 3]);
    let mut context = DenseFiniteFieldRootContext::new(&field);

    assert!(context.find_distinct_nonzero_roots(&polynomial).is_none());
}

#[test]
fn dense_finite_field_root_context_rejects_nonsplit_polynomials() {
    let field = Zp64::new(17);
    let polynomial = vec![field.to_element(3), field.zero(), field.one()];
    let mut context = DenseFiniteFieldRootContext::new(&field);

    assert!(context.find_distinct_nonzero_roots(&polynomial).is_none());
}

#[test]
fn samples_with_degree_and_coefficient_policies() {
    let template = parse!("x")
        .to_polynomial::<_, u8>(&Z, None)
        .to_univariate_from_univariate(0);
    let ring = UnivariatePolynomialRing::from_polynomial(&template);
    let policy = UnivariatePolynomialSamplingPolicy {
        degree: 3..=3,
        coefficient: 1.into()..=1.into(),
    };
    let mut rng = StdRng::seed_from_u64(1);

    let sample = ring.sample(&mut rng, &policy);

    assert_eq!(sample.degree(), 3);
    assert!(
        sample
            .coefficients()
            .iter()
            .all(|coefficient| coefficient == &1)
    );
}

#[test]
fn exact_division_with_nonunit_constant_term() {
    let p = parse!("6*x^2+15*x+6")
        .to_polynomial::<_, u16>(&Z, None)
        .to_univariate_from_univariate(0);
    let d = parse!("2*x+4")
        .to_polynomial::<_, u16>(&Z, None)
        .to_univariate_from_univariate(0);
    let q = parse!("3*x+3/2")
        .to_polynomial::<_, u16>(&Q, None)
        .to_univariate_from_univariate(0);
    assert!(p.try_div(&d).is_none());
    assert_eq!(
        p.map_coeff(|c| c.into(), Q)
            .try_div(&d.map_coeff(|c| c.into(), Q)),
        Some(q)
    );
    let p = parse!("6*x^2+18*x+12")
        .to_polynomial::<_, u16>(&Z, None)
        .to_univariate_from_univariate(0);
    let q = parse!("3*x+3")
        .to_polynomial::<_, u16>(&Z, None)
        .to_univariate_from_univariate(0);
    assert_eq!(p.try_div(&d), Some(q));
}

#[test]
fn derivative_and_integral_are_inverses() {
    let polynomial = parse!("x^2+5x+x^7+3")
        .to_polynomial::<_, u8>(&Q, None)
        .to_univariate_from_univariate(0);

    assert_eq!(polynomial.integrate().derivative(), polynomial);
}

#[test]
fn arithmetic_and_evaluation() {
    let a = parse!("x^2+5x+x^7+3")
        .to_polynomial::<_, u8>(&Z, None)
        .to_univariate_from_univariate(0);
    let b = parse!("x^2 + 6")
        .to_polynomial::<_, u8>(&Z, None)
        .to_univariate_from_univariate(0);

    let expected_sum = parse!("9+5*x+2*x^2+x^7")
        .to_polynomial::<_, u8>(&Z, None)
        .to_univariate_from_univariate(0);
    let expected_product = parse!("18+30*x+9*x^2+5*x^3+x^4+6*x^7+x^9")
        .to_polynomial::<_, u8>(&Z, None)
        .to_univariate_from_univariate(0);
    let expected_quotient = parse!("1+36*x+-6*x^3+x^5")
        .to_polynomial::<_, u8>(&Z, None)
        .to_univariate_from_univariate(0);
    let expected_remainder = parse!("-3+-211*x")
        .to_polynomial::<_, u8>(&Z, None)
        .to_univariate_from_univariate(0);

    assert_eq!(&a + &b, expected_sum);
    assert_eq!(&a * &b, expected_product);
    assert!(a.clone().mul_coeff(&Z.zero()).is_zero());
    assert_eq!(a.quot_rem(&b), (expected_quotient, expected_remainder));
    assert_eq!(a.evaluate(&5.into()), 78178);
}

#[test]
fn pseudo_remainder_does_not_divide_coefficients() {
    let factor = parse!("2*x^2+3*x+5").to_polynomial::<_, u8>(&Z, None);
    let variables = factor.variables().clone();
    let cofactor = parse!("7*x^2-x+4")
        .to_polynomial::<_, u8>(&Z, Some(variables.clone()))
        .to_univariate_from_univariate(0);
    let factor = factor.to_univariate_from_univariate(0);
    let product = &factor * &cofactor;
    let non_factor = parse!("2*x+1")
        .to_polynomial::<_, u8>(&Z, Some(variables))
        .to_univariate_from_univariate(0);

    assert!(product.pseudo_remainder(&factor).is_zero());
    assert!(!product.pseudo_remainder(&non_factor).is_zero());
}

#[test]
fn gcd_over_rationals_uses_polynomial_gcd() {
    let a = parse!("(x^12+x+1)*(x^8-3*x^2+2)")
        .to_polynomial::<_, u16>(&Q, None)
        .to_univariate_from_univariate(0);
    let b = parse!("(x^10-x+3)*(x^8-3*x^2+2)")
        .to_polynomial::<_, u16>(&Q, None)
        .to_univariate_from_univariate(0);
    let expected = parse!("x^8-3*x^2+2")
        .to_polynomial::<_, u16>(&Q, None)
        .to_univariate_from_univariate(0);

    assert_eq!(a.gcd(&b), expected);
    assert_eq!(a.gcd_euclidean(&b), expected);
}

fn check_pade_recovery<F: crate::domains::Field>(field: F, degrees: &[(usize, usize)]) {
    use super::UnivariatePolynomial;
    use crate::poly::PolyVariable;
    use rand::Rng;

    let mut rng = StdRng::seed_from_u64(37461);
    let mut random_polynomial = |degree| {
        UnivariatePolynomial::from_coefficients(
            &field,
            (0..=degree)
                .map(|_| field.nth(rng.random_range(1..=7).into()))
                .collect(),
            PolyVariable::Temporary(0).into(),
        )
    };
    for &(n, d) in degrees {
        let num = random_polynomial(n);
        let mut den = random_polynomial(d);
        den.coefficients[0] = field.one();
        let order = n + d + 3;
        // Independent Taylor expansion by coefficient matching, d(0) = 1.
        let mut coeffs = vec![];
        for k in 0..order {
            let mut c = num
                .coefficients()
                .get(k)
                .cloned()
                .unwrap_or_else(|| field.zero());
            for j in 1..=d.min(k) {
                field.sub_mul_assign(&mut c, &den.coefficients()[j], &coeffs[k - j]);
            }
            coeffs.push(c);
        }
        let input = UnivariatePolynomial::from_coefficients(&field, coeffs, num.get_vars());
        let recovered = input.rational_reconstruct_mod_pow(order).unwrap();
        assert_eq!(recovered.numerator, num, "degrees ({n}, {d})");
        assert_eq!(recovered.denominator, den);
        assert_eq!(recovered.surplus, 2);
        let fixed = input.rational_approximant(n, d).unwrap();
        assert_eq!(
            (&fixed.numerator, &fixed.denominator, fixed.surplus),
            (&num, &den, 0)
        );
        let residual = &recovered.denominator * &input - recovered.numerator.clone();
        assert!(
            residual
                .coefficients()
                .iter()
                .take(order)
                .all(|c| field.is_zero(c))
        );

        let point = field.nth(
            StdRng::seed_from_u64((order + n) as u64)
                .random_range(10..=1000)
                .into(),
        );
        assert!(!field.is_zero(&den.evaluate(&point)));
        let agrees = |p: &super::PadeApproximant<UnivariatePolynomial<F>>| {
            field.mul(&p.numerator.evaluate(&point), &den.evaluate(&point))
                == field.mul(&p.denominator.evaluate(&point), &num.evaluate(&point))
        };
        assert!(agrees(&recovered));
        if let Some(short) = input.rational_reconstruct_mod_pow(n + d) {
            assert!(short.surplus == 0 || !agrees(&short));
        }
    }
}

#[test]
fn pade_recovers_unknown_degrees_over_zp64() {
    check_pade_recovery(
        Zp64::new(18_446_744_073_709_551_557),
        &[(0, 40), (40, 0), (3, 50), (50, 3), (150, 150)],
    );
}

#[test]
fn pade_recovers_unknown_degrees_over_q() {
    check_pade_recovery(Q, &[(0, 40), (40, 0), (3, 50), (50, 3), (150, 150)]);
}

#[test]
fn pade_skips_a_nonunit_before_the_maximal_admissible_quotient() {
    use crate::poly::PolyVariable;
    let field = Zp64::new(5);
    let poly = |coeffs: &[u64]| {
        super::UnivariatePolynomial::from_coefficients(
            &field,
            coeffs.iter().map(|c| field.to_element(*c)).collect(),
            PolyVariable::Temporary(0).into(),
        )
    };
    let input = poly(&[1, 4, 2, 1, 3, 3, 3, 1, 2, 1]);
    // The first quotient of degree two has cofactor 2t+3t²+t³+3t⁴+2t⁵.
    let result = input.rational_reconstruct_mod_pow(10).unwrap();
    assert_eq!(result.numerator, poly(&[1, 3]));
    assert_eq!(result.denominator, poly(&[1, 4, 2, 3, 2, 4, 1, 3]));
    assert_eq!(result.surplus, 1);
    assert!(input.rational_approximant(3, 6).is_none());
    assert!(
        input
            .to_multivariate::<u16>()
            .rational_approximant_univariate(3, 6)
            .is_none()
    );
}

#[test]
fn pade_thresholds_truncation_and_ties() {
    use crate::poly::PolyVariable;
    let poly = |coeffs: &[i64]| {
        super::UnivariatePolynomial::from_coefficients(
            &Q,
            coeffs.iter().copied().map(Into::into).collect(),
            PolyVariable::Temporary(0).into(),
        )
    };
    let high = poly(&[0, 0, 0, 0, 1]);
    assert!(high.rational_reconstruct_mod_pow(0).is_none());
    assert!(high.rational_approximant(usize::MAX, 0).is_none());
    let zero = high.rational_reconstruct_mod_pow(4).unwrap();
    assert_eq!(
        (zero.numerator, zero.denominator, zero.surplus),
        (high.zero(), high.one(), 3)
    );
    let input = poly(&[3, 0, 0, 0, 1]);
    // The short prefix can have high surplus and still predict the wrong value.
    let short = input.rational_reconstruct_mod_pow(4).unwrap();
    assert_eq!(short.numerator, poly(&[3]));
    assert_eq!(short.surplus, 3);
    assert_ne!(
        short.numerator.evaluate(&1.into()),
        input.evaluate(&1.into())
    );
    let tie = poly(&[1, 1]).rational_reconstruct_mod_pow(2).unwrap();
    assert_eq!((tie.denominator, tie.surplus), (input.one(), 0));
    let sparse = poly(&[1, 2, 4, 8, 16, 32, 99]).to_multivariate::<u16>();
    let (a, b) = sparse.rational_approximant_univariate(1, 1).unwrap();
    assert_eq!(a, poly(&[1]).to_multivariate());
    assert_eq!(b, poly(&[1, -2]).to_multivariate());
    assert_eq!(
        sparse.zero().rational_approximant_univariate(2, 2),
        Some((sparse.zero(), sparse.one()))
    );
}

fn poly_zp64(
    field: &Zp64,
    var: &std::sync::Arc<crate::poly::PolyVariable>,
    coeffs: &[u64],
) -> UnivariatePolynomial<Zp64> {
    UnivariatePolynomial::from_coefficients(
        field,
        coeffs.iter().map(|&c| field.to_element(c)).collect(),
        var.clone(),
    )
}

fn mod_inv_poly<F: Field>(
    a: &UnivariatePolynomial<F>,
    modulus: &UnivariatePolynomial<F>,
) -> Option<UnivariatePolynomial<F>> {
    let (g, s, _) = a.extended_gcd(modulus);
    if g.is_one() {
        Some(s.rem(modulus))
    } else {
        None
    }
}

/// Compute the exact dimension of `{(u, v) : deg(u) <= deg_n, deg(v) <= deg_d, u == f * v (mod m)}`
/// using dense Gaussian elimination over `Zp64`.
fn dense_cauchy_kernel_dim(
    f: &UnivariatePolynomial<Zp64>,
    modulus: &UnivariatePolynomial<Zp64>,
    deg_n: usize,
    deg_d: usize,
) -> usize {
    let field = f.coefficient_ring().clone();
    let m = modulus.degree();
    let n_u = deg_n + 1;
    let n_v = deg_d + 1;
    let ncols = n_u + n_v;
    let mut mat = Matrix::new(m as u32, ncols as u32, field.clone());

    for j in 0..n_u {
        mat[(j as u32, j as u32)] = field.one();
    }
    for j in 0..n_v {
        let term = (f * &f.monomial(field.one(), j)).rem(modulus);
        for (row, c) in term.coefficients().iter().enumerate() {
            mat[(row as u32, (n_u + j) as u32)] = field.neg(c);
        }
    }

    let rank = mat.partial_row_reduce(ncols as u32) as usize;
    ncols - rank
}

#[test]
fn cauchy_reconstruct_mod_composite_irreducible_and_non_monic() {
    let field = Zp64::new(1_000_000_007);
    let var = std::sync::Arc::new(crate::poly::PolyVariable::Temporary(0));

    let n = poly_zp64(&field, &var, &[5, 11, 23]);
    let d = poly_zp64(&field, &var, &[7, 13, 1]);
    assert!(n.gcd_euclidean(&d).is_one());

    // Interpolate the same seven samples in batch and incrementally.
    let nodes: Vec<_> = (0..7).map(|i| field.to_element(i)).collect();
    let v = crate::tensors::matrix::VandermondeMatrix::new(&field, &nodes).unwrap();
    let mut newton = crate::interpolation::NewtonInterpolator::new(&field);
    let mut values = Vec::new();
    for &x in &nodes {
        let y = field.div(&n.evaluate(&x), &d.evaluate(&x));
        newton.push(x, y).unwrap();
        values.push(y);
    }
    let (coefficients, master) = newton.into_parts();
    assert_eq!(v.solve(&values).unwrap(), coefficients);
    assert_eq!(v.master_polynomial(), master);
    let m_split = UnivariatePolynomial::from_coefficients(&field, master, var.clone());
    let f = UnivariatePolynomial::from_coefficients(&field, coefficients, var.clone());

    let rec = f.rational_reconstruct_mod(&m_split, 2, 2).unwrap();
    assert_eq!(rec.numerator, n);
    assert_eq!(rec.denominator, d);
    assert_eq!(rec.surplus, 7 - (2 + 2 + 1));
    assert_eq!(rec.kernel_dim, 1);

    // An unreduced input and a scaled modulus must give the same answer.
    let m_non_monic = m_split.clone().mul_coeff(&field.to_element(19));
    let rec_nm = (&f + &(&m_split * &n))
        .rational_reconstruct_mod(&m_non_monic, 2, 2)
        .unwrap();
    assert_eq!(rec_nm, rec);

    // Irreducible modulus over F_101.
    let f101 = Zp64::new(101);
    let m_irred = poly_zp64(&f101, &var, &[8, 1, 0, 0, 0, 1]);
    let n2 = poly_zp64(&f101, &var, &[4, 9, 2]);
    let d2 = poly_zp64(&f101, &var, &[3, 17, 1]);
    let d2_inv = mod_inv_poly(&d2, &m_irred).unwrap();
    let f2 = (&n2 * &d2_inv).rem(&m_irred);
    let rec2 = f2.rational_reconstruct_mod(&m_irred, 2, 2).unwrap();
    assert_eq!(rec2.numerator, n2);
    assert_eq!(rec2.denominator, d2);
    assert_eq!(rec2.surplus, 0);
    assert_eq!(rec2.kernel_dim, 1);

    // Rational coefficients with a non-monic modulus.
    let m_q = parse!("3*x^6 + 2*x^4 - 5*x + 7")
        .to_polynomial::<_, u16>(&Q, None)
        .to_univariate_from_univariate(0);
    let n_q = UnivariatePolynomial::from_coefficients(
        &Q,
        vec![
            Rational::from((1, 2)),
            Rational::from((-3, 5)),
            Rational::from((4, 1)),
        ],
        m_q.get_vars(),
    );
    let d_q = UnivariatePolynomial::from_coefficients(
        &Q,
        vec![
            Rational::from((2, 3)),
            Rational::from((-1, 4)),
            Rational::from(1),
        ],
        m_q.get_vars(),
    );
    let d_q_inv = mod_inv_poly(&d_q, &m_q).unwrap();
    let f_q = (&n_q * &d_q_inv).rem(&m_q);
    let rec_q = f_q.rational_reconstruct_mod(&m_q, 2, 2).unwrap();
    assert_eq!(rec_q.numerator, n_q);
    assert_eq!(rec_q.denominator, d_q);
    assert_eq!(rec_q.surplus, 1);
    assert_eq!(rec_q.kernel_dim, 1);
}

#[test]
fn cauchy_reconstruct_mod_negative_controls_and_coprimality() {
    let field = Zp64::new(1_000_000_007);
    let var = std::sync::Arc::new(crate::poly::PolyVariable::Temporary(0));

    let n = poly_zp64(&field, &var, &[2, 5, 9, 4]); // deg 3
    let d = poly_zp64(&field, &var, &[11, 3, 1]); // deg 2
    assert!(n.gcd_euclidean(&d).is_one());

    let mut m = d.one();
    for i in 10..17u64 {
        let lin = poly_zp64(&field, &var, &[field.get_prime() - i, 1]);
        m = &m * &lin;
    }
    let f = (&n * &mod_inv_poly(&d, &m).unwrap()).rem(&m);

    assert!(f.rational_reconstruct_mod(&m, 3, 2).is_some());
    for (a, b) in [(2, 2), (3, 1), (4, 3), (usize::MAX, 1)] {
        assert!(f.rational_reconstruct_mod(&m, a, b).is_none());
    }
    let perturbed = &f + &f.monomial(field.one(), 4);
    assert!(perturbed.rational_reconstruct_mod(&m, 3, 2).is_none());
    assert!(f.rational_reconstruct_mod(&f.zero(), 0, 0).is_none());
    assert!(f.rational_reconstruct_mod(&f.one(), 0, 0).is_none());

    // The first nonzero row inside the bounds is x/x. Cancelling x
    // would lose the value at zero (2 rather than 1).
    let bad = poly_zp64(&field, &var, &[2, field.get_prime() - 2, 1]);
    let repeated = poly_zp64(&field, &var, &[0, 1, field.get_prime() - 2, 1]);
    assert!(bad.rational_reconstruct_mod(&repeated, 1, 1).is_none());

    // Common factor between denominator and modulus: M = x*(x - 1), f = x, box (0, 1).
    let m_cf = poly_zp64(&field, &var, &[0, field.get_prime() - 1, 1]);
    let f_cf = poly_zp64(&field, &var, &[0, 1]);
    assert!(f_cf.rational_reconstruct_mod(&m_cf, 0, 1).is_none());

    // Zero polynomial mod M recovers (0, 1) with surplus = deg(M) - 1, kernel_dim = deg_d + 1.
    let zero_rec = m.rational_reconstruct_mod(&m, 0, 2).unwrap();
    assert!(zero_rec.numerator.is_zero());
    assert!(zero_rec.denominator.is_one());
    assert_eq!(zero_rec.surplus, 6);
    assert_eq!(zero_rec.kernel_dim, 3);
}

#[test]
fn cauchy_random_trials_match_dense_kernel() {
    let field = Zp64::new(1_000_000_007);
    let var = std::sync::Arc::new(crate::poly::PolyVariable::Temporary(0));
    let mut rng = StdRng::seed_from_u64(0xCA0C_BEEF);

    let random_poly = |deg: usize, monic: bool, rng: &mut StdRng| -> UnivariatePolynomial<Zp64> {
        let mut coeffs: Vec<_> = (0..=deg)
            .map(|_| field.to_element(rng.random_range(0..field.get_prime())))
            .collect();
        if monic || field.is_zero(&coeffs[deg]) {
            coeffs[deg] = field.one();
        }
        UnivariatePolynomial::from_coefficients(&field, coeffs, var.clone())
    };

    for trial in 0..320usize {
        let deg_m = rng.random_range(4..=12usize);
        let modulus = random_poly(deg_m, trial % 2 == 0, &mut rng);

        let true_dn = rng.random_range(0..=deg_m / 2 - 1);
        let max_dd = deg_m - true_dn - 1;
        let true_dd = rng.random_range(0..=max_dd.min(5));

        let n_raw = if trial % 17 == 0 {
            modulus.zero()
        } else {
            random_poly(true_dn, false, &mut rng)
        };
        let d_raw = random_poly(true_dd, true, &mut rng);
        let g = n_raw.gcd_euclidean(&d_raw);
        let n_true = &n_raw / &g;
        let d_true = &d_raw / &g;
        let Some(d_inv) = mod_inv_poly(&d_true, &modulus) else {
            continue;
        };
        let f = (&n_true * &d_inv).rem(&modulus);

        let slack_total = deg_m - 1 - (n_true.degree() + d_true.degree());
        let extra_n = rng.random_range(0..=slack_total);
        let extra_d = rng.random_range(0..=slack_total - extra_n);
        let deg_n = n_true.degree() + extra_n;
        let deg_d = d_true.degree() + extra_d;

        let approx = f
            .rational_reconstruct_mod(&modulus, deg_n, deg_d)
            .expect("exact coprime rational function must reconstruct");
        assert_eq!(approx.numerator, n_true);
        assert_eq!(approx.denominator, d_true);

        assert_eq!(
            approx.kernel_dim,
            dense_cauchy_kernel_dim(&f, &modulus, deg_n, deg_d)
        );
    }
}

#[test]
fn cauchy_agrees_with_pade_mod_x_pow_n() {
    let field = Zp64::new(1_000_000_007);
    let var = std::sync::Arc::new(crate::poly::PolyVariable::Temporary(0));

    let n = poly_zp64(&field, &var, &[3, 11, 5, 2]);
    let d = poly_zp64(&field, &var, &[1, 7, 13]);
    let order = 12usize;
    let x_pow = d.monomial(field.one(), order);
    let d_inv = mod_inv_poly(&d, &x_pow).unwrap();
    let series = (&n * &d_inv).rem(&x_pow);

    let pade = series.rational_reconstruct_mod_pow(order).unwrap();
    let cauchy = series.rational_reconstruct_mod(&x_pow, 4, 3).unwrap();

    assert_eq!(pade.numerator, n);
    assert_eq!(pade.denominator, d);
    assert!(field.is_one(&pade.denominator.get_constant()));
    assert!(field.is_one(&cauchy.denominator.lcoeff()));
    assert_eq!(
        &cauchy.numerator * &pade.denominator,
        &pade.numerator * &cauchy.denominator
    );
    assert_eq!(cauchy.surplus, pade.surplus);
    assert_eq!(pade.surplus, order - (3 + 2 + 1));
    assert!(!pade.has_tie());
    assert!(!pade.has_pole_at_origin());

    let raw = UnivariatePolynomial::rational_reconstruct_coefficients(
        &field,
        series.coefficients(),
        order,
    )
    .unwrap();
    assert_eq!(raw.numerator, pade.numerator.coefficients());
    assert_eq!(raw.denominator, pade.denominator.coefficients());
    assert_eq!(raw.surplus, pade.surplus);
    assert!(!raw.has_tie());
    assert!(!raw.has_pole_at_origin());
}

#[test]
fn cauchy_slices_trim_padding_and_reduce_modulo_a_scaled_power() {
    let reconstruct = |input: &[i64], modulus: &[i64]| {
        let coefficients = |s: &[i64]| s.iter().copied().map(Rational::from).collect::<Vec<_>>();
        UnivariatePolynomial::rational_reconstruct_mod_coefficients(
            &Q,
            &coefficients(input),
            &coefficients(modulus),
            1,
            1,
        )
    };
    let m = [0, 0, 0, 0, 3, 0, 0];
    // (1+x)/(1-x) through x^3. Higher coefficients are outside the modulus.
    let p = reconstruct(&[1, 2, 2, 2, 9, 4, 0], &m).unwrap();
    assert_eq!(p.numerator, [-1, -1]);
    assert_eq!(p.denominator, [-1, 1]);
    assert_eq!((p.surplus, p.kernel_dim), (1, 1));
    let zero = reconstruct(&[0, 0, 0, 0, 3, 0], &m).unwrap();
    assert!(zero.numerator.is_empty());
    assert_eq!(zero.denominator, [1]);
    assert_eq!((zero.surplus, zero.kernel_dim), (3, 2));
    assert!(reconstruct(&[1], &[0, 0]).is_none());
    assert!(reconstruct(&[1], &[0, 0, 1, 0]).is_none());
    // Only the singular row x/x fits the bounds.
    assert!(reconstruct(&[1, 0, 0, 1], &m).is_none());
}

#[test]
fn fixed_pade_and_cauchy_agree_for_every_small_prefix_and_degree_split() {
    let field = Zp64::new(3);
    let var = crate::poly::PolyVariable::Temporary(0).into();
    let order = 5;
    for k in 0..3u64.pow(order as u32) {
        let coefficients: Vec<_> = (0..order).map(|i| k / 3u64.pow(i as u32) % 3).collect();
        let input = poly_zp64(&field, &var, &coefficients);
        let modulus = input.monomial(field.one(), order);
        for n in 0..order {
            let d = order - n - 1;
            let pade = input.rational_approximant(n, d);
            let cauchy = input.rational_reconstruct_mod(&modulus, n, d);
            // Independent existence check: enumerate all d(x) with d(0)=1.
            // The high coefficients of f*d must vanish up to the given order.
            let exists = (0..3u64.pow(d as u32)).any(|digits| {
                (n + 1..order).all(|i| {
                    let mut c = coefficients[i];
                    for j in 1..=i.min(d) {
                        c += coefficients[i - j] * (digits / 3u64.pow((j - 1) as u32) % 3);
                    }
                    c % 3 == 0
                })
            });
            assert_eq!(pade.is_some(), exists, "prefix {k}, degrees ({n}, {d})");
            assert_eq!(cauchy.is_some(), exists, "prefix {k}, degrees ({n}, {d})");
            if let (Some(p), Some(c)) = (pade, cauchy) {
                assert_eq!(p.surplus, c.surplus);
                assert_eq!(&p.numerator * &c.denominator, &c.numerator * &p.denominator);
                assert!(field.is_one(&p.denominator.get_constant()));
                assert!(field.is_one(&c.denominator.lcoeff()));
                assert!(p.numerator.degree() <= n && p.denominator.degree() <= d);
                assert!(
                    (&input * &p.denominator - p.numerator)
                        .rem(&modulus)
                        .is_zero()
                );
            }
        }
    }
}

#[test]
fn pade_metadata_detects_ties_margin_and_pole_at_origin() {
    let field = Zp64::new(1_000_000_007);
    let var = std::sync::Arc::new(crate::poly::PolyVariable::Temporary(0));

    // Exact tie: f(x) = 1 + x^5 mod x^10 matches (1 + x^5)/1 and 1/(1 - x^5), both surplus 4.
    let f_tie = poly_zp64(&field, &var, &[1, 0, 0, 0, 0, 1]);
    let tie = f_tie.rational_reconstruct_mod_pow(10).unwrap();
    assert_eq!(tie.surplus, 4);
    assert_eq!(tie.runner_up_surplus, Some(4));
    assert!(tie.has_tie());
    assert!(!tie.has_pole_at_origin());

    // Exact tie at surplus 0: f(x) = 1 + x mod x^2.
    let tie0 = poly_zp64(&field, &var, &[1, 1])
        .rational_reconstruct_mod_pow(2)
        .unwrap();
    assert_eq!(tie0.surplus, 0);
    assert_eq!(tie0.runner_up_surplus, Some(0));
    assert!(tie0.has_tie());
    assert!(!tie0.has_pole_at_origin());

    // The next row has a nonunit denominator. The runner-up is a later row.
    let f_unique = poly_zp64(&field, &var, &[1, 0, 0, 0, 1]);
    let unique = f_unique.rational_reconstruct_mod_pow(10).unwrap();
    assert_eq!(unique.numerator, f_unique);
    assert!(unique.denominator.is_one());
    assert_eq!(unique.surplus, 5);
    assert_eq!(unique.runner_up_surplus, Some(1));
    assert!(!unique.has_tie());
    assert!(!unique.has_pole_at_origin());

    // With two more orders the next row is admissible.
    let unique12 = f_unique.rational_reconstruct_mod_pow(12).unwrap();
    assert_eq!(unique12.surplus, 7);
    assert_eq!(unique12.runner_up_surplus, Some(3));
    assert!(!unique12.has_tie());
    assert!(!unique12.has_pole_at_origin());

    // Pole at origin (order 1): perturb x^9 coefficient of (1 + 2x)/(1 - 3x) mod x^10.
    let n = poly_zp64(&field, &var, &[1, 2]);
    let d = poly_zp64(&field, &var, &[1, field.get_prime() - 3]);
    let x10 = d.monomial(field.one(), 10);
    let clean = (&n * &mod_inv_poly(&d, &x10).unwrap()).rem(&x10);
    let clean_pade = clean.rational_reconstruct_mod_pow(10).unwrap();
    assert_eq!(clean_pade.numerator, n);
    assert_eq!(clean_pade.denominator, d);
    assert_eq!(clean_pade.surplus, 7);
    assert_eq!(clean_pade.runner_up_surplus, Some(0));
    assert!(!clean_pade.has_tie());
    assert!(!clean_pade.has_pole_at_origin());

    let perturbed_1 = &clean + &clean.monomial(field.to_element(7), 9);
    let pole_1 = perturbed_1.rational_reconstruct_mod_pow(10).unwrap();
    assert_eq!(pole_1.pole_at_origin, Some((5, 1)));
    assert!(pole_1.has_pole_at_origin());
    assert!(field.is_one(&pole_1.denominator.get_constant()));
    assert!(
        (&pole_1.numerator - &(&perturbed_1 * &pole_1.denominator))
            .rem(&x10)
            .is_zero()
    );

    // Pole at origin (order 2): perturb x^8 and x^9 coefficients -> valuation 2.
    let perturbed_2 =
        &clean + &clean.monomial(field.to_element(5), 8) + clean.monomial(field.to_element(11), 9);
    let pole_2 = perturbed_2.rational_reconstruct_mod_pow(10).unwrap();
    assert_eq!(pole_2.pole_at_origin, Some((3, 2)));
    assert!(pole_2.has_pole_at_origin());

    // Existing mod-5 nonunit case: inadmissible b(0)==0 step ties winning surplus 1 with valuation 1.
    let f5 = Zp64::new(5);
    let nonunit = poly_zp64(&f5, &var, &[1, 4, 2, 1, 3, 3, 3, 1, 2, 1])
        .rational_reconstruct_mod_pow(10)
        .unwrap();
    assert_eq!(nonunit.surplus, 1);
    assert_eq!(nonunit.pole_at_origin, Some((1, 1)));
    assert!(nonunit.has_pole_at_origin());
}

#[test]
fn pade_diagnostics_match_full_euclidean_sequences() {
    let field = Zp64::new(3);
    let var = crate::poly::PolyVariable::Temporary(0).into();
    // Every prefix of length six in F_3, both as-is and with implicit zeros.
    for k in 0..3u64.pow(6) {
        let values: Vec<_> = (0..6).map(|i| k / 3u64.pow(i) % 3).collect();
        let f = poly_zp64(&field, &var, &values);
        for order in [6, 13] {
            let mut r0 = f.monomial(field.one(), order);
            let mut r1 = f.clone();
            let (mut b0, mut b1) = (f.zero(), f.one());
            let mut regular = Vec::new();
            let mut poles = Vec::new();
            // Use ordinary polynomial division without scaling or early exits.
            loop {
                let surplus = order - 1 - r1.degree() - b1.degree();
                let v = b1
                    .coefficients()
                    .iter()
                    .position(|c| !field.is_zero(c))
                    .unwrap();
                if v == 0 {
                    regular.push((surplus, r1.clone(), b1.clone()));
                } else {
                    poles.push((surplus, v));
                }
                if r1.is_zero() {
                    break;
                }
                let (q, r) = r0.quot_rem(&r1);
                if r.is_zero() {
                    break;
                }
                (r0, r1) = (r1, r);
                let next = b0 - q * &b1;
                (b0, b1) = (b1, next);
            }
            regular.sort_by_key(|row| std::cmp::Reverse(row.0));
            poles.sort_by_key(|row| std::cmp::Reverse(row.0));
            let (score, n, d) = &regular[0];
            let got = f.rational_reconstruct_mod_pow(order).unwrap();
            assert_eq!(&got.numerator * d, &got.denominator * n);
            assert!(field.is_one(&got.denominator.get_constant()));
            assert_eq!(got.surplus, *score);
            assert_eq!(got.runner_up_surplus, regular.get(1).map(|x| x.0));
            assert_eq!(
                got.pole_at_origin,
                poles.first().copied().filter(|x| x.0 >= *score)
            );
            let raw = UnivariatePolynomial::rational_reconstruct_coefficients(
                &field,
                f.coefficients(),
                order,
            )
            .unwrap();
            assert_eq!(raw.numerator, got.numerator.coefficients());
            assert_eq!(raw.denominator, got.denominator.coefficients());
            assert_eq!(raw.surplus, got.surplus);
            assert_eq!(raw.runner_up_surplus, got.runner_up_surplus);
            assert_eq!(raw.pole_at_origin, got.pole_at_origin);
        }
    }
}

#[test]
fn pade_slice_handles_extreme_orders_and_truncation() {
    let coeffs = [Q.one(), Q.one(), Q.zero(), Q.one()];
    let reconstruct =
        |order| UnivariatePolynomial::rational_reconstruct_coefficients(&Q, &coeffs[..2], order);
    assert!(reconstruct(0).is_none());
    let p = reconstruct(usize::MAX).unwrap();
    assert_eq!(p.numerator, [1, 1]);
    assert_eq!(p.denominator, [1]);
    assert_eq!(p.surplus, usize::MAX - 2);
    assert_eq!(p.runner_up_surplus, Some(0));
    assert_eq!(
        UnivariatePolynomial::rational_reconstruct_coefficients(&Q, &coeffs, 3),
        reconstruct(3)
    );
}

#[test]
fn division_mod_pow_over_rings() {
    let poly = |s: &str| {
        parse!(s)
            .to_polynomial::<_, u16>(&Z, None)
            .to_univariate_from_univariate(0)
    };
    let d = poly("x^2-1");
    let n = poly("x^3-x");
    assert_eq!(d.inverse_mod_pow(6).unwrap(), poly("-1-x^2-x^4"));
    assert_eq!(n.div_mod_pow(&d, 8).unwrap(), poly("x"));
    assert!(d.inverse_mod_pow(0).unwrap().is_zero());
    assert!(poly("x").inverse_mod_pow(0).is_none());
    assert!(poly("2+x").inverse_mod_pow(3).is_none());
    assert!(n.div_mod_pow(&d.zero(), 2).is_none());
    assert!(n.div_mod_pow(&poly("1+y"), 3).is_none());
    assert!(n.zero().div_mod_pow(&d, 3).unwrap().is_zero());
    let q = poly("2-x")
        .map_coeff(|c| c.into(), Q)
        .inverse_mod_pow(3)
        .unwrap();
    assert_eq!(
        q.coefficients(),
        &[(1, 2), (1, 4), (1, 8)].map(Rational::from)
    );
}

#[test]
fn division_mod_pow_finite_field_identity() {
    let poly = |s: &str, p| {
        parse!(s)
            .to_polynomial::<_, u16>(&Zp::new(p), None)
            .to_univariate_from_univariate(0)
    };
    let num = poly("1+x^3+x^10", 7);
    let den = poly("3+x+2*x^5", 7);
    assert!(num.div_mod_pow(&poly("1+x", 11), 3).is_none());
    for n in 0..20 {
        let modulus = den.monomial(den.ring.one(), n);
        let q = num.div_mod_pow(&den, n).unwrap();
        assert!(q.coefficients().len() <= n);
        assert_eq!((&q * &den).rem(&modulus), num.rem(&modulus));
    }
}

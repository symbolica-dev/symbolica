//! Tests for core univariate-polynomial arithmetic.

use crate::{
    atom::AtomCore,
    domains::{
        Ring, RingOps, SampleableRing,
        finite_field::{FiniteFieldCore, Zp, Zp64},
        integer::Z,
        rational::Q,
    },
    parse,
    poly::univariate::{
        DenseFiniteFieldRootContext, UnivariatePolynomialRing, UnivariatePolynomialSamplingPolicy,
    },
};
use rand::{SeedableRng, rngs::StdRng};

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
        let agrees = |p: &super::PadeApproximant<F>| {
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

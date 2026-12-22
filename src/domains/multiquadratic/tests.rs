use super::*;
use crate::{parse, prelude::*};

#[test]
fn rational_powers_do_not_extend_the_field() {
    let k = MultiquadraticField::new();
    let a = k.add(k.sqrt(2), k.one());
    let generators = k.generator_radicands();
    let square = k.pow(&a, 2);
    let root = k.try_root(&square, 2).unwrap();
    assert_eq!(k.pow(&root, 2), square);
    assert_eq!(k.try_pow(&k.constant(2), (3, 2)), Ok(k.sqrt(8)));
    assert_eq!(k.try_root(&k.constant(8), 3), Ok(k.constant(2)));
    assert_eq!(k.try_root(&k.constant(3), 2), Err(PowerError::NoRoot));
    let fourth = k.try_root(&k.constant(4), 4).unwrap();
    assert_eq!(k.pow(&fourth, 4), k.constant(4));
    assert_eq!(k.try_root(&k.pow(&a, 3), 3), Ok(a));
    assert_eq!(k.generator_radicands(), generators);
}

#[test]
fn canonical_square_classes() {
    let k = MultiquadraticField::new();
    assert_eq!(k.sqrt(0), k.zero());
    assert_eq!(k.sqrt((9, 16)), k.constant((3, 4)));
    assert_eq!(k.sqrt((-9, 16)), k.mul(k.constant((3, 4)), k.i()));
    assert_eq!(
        k.sqrt((-2, 3)),
        k.mul(k.sqrt(6), k.mul(k.i(), k.constant((1, 3))))
    );
    assert_eq!(k.pow(&k.i(), u64::MAX), k.neg(k.i()));
    assert_eq!(
        k.mul(k.sqrt(-6), k.sqrt(-10)),
        k.mul(k.constant(-2), k.sqrt(15))
    );
    assert_eq!(k.mul(k.sqrt(6), k.sqrt(10)), k.sqrt(60));
    assert_eq!(k.sqrt(8), k.add(k.sqrt(2), k.sqrt(2)));
    assert_eq!(k.sub(k.sqrt(8), k.sqrt(8)).terms().len(), 0);
    assert_eq!(k.sqrt(2).as_rational(), None);
    assert_eq!(k.zero().as_rational(), Some(Rational::zero()));
    assert!(!k.sqrt(-2).is_real());
    assert!(k.zero().is_real());
    for n in -25..=25 {
        for d in 1..=16 {
            assert_eq!(k.pow(&k.sqrt((n, d)), 2), k.constant((n, d)));
        }
    }
}

#[test]
fn canonical_atom_is_basis_independent() {
    let expected = parse!("1/2-3𝑖*sqrt(6)");
    for (a, b) in [(2, 3), (10, 15), (8, 3)] {
        let k = MultiquadraticField::new();
        k.sqrt(a);
        k.sqrt(b);
        let value = k.sub(k.constant((1, 2)), k.mul(k.constant(3), k.sqrt(-6)));
        let atom = value.to_canonical_atom();
        assert_eq!(atom, expected);
        assert_eq!(k.convert_atom(atom.as_view()), Some(value));
    }
}

#[test]
fn compact_storage_and_cancellation() {
    #[cfg(target_pointer_width = "64")]
    assert_eq!(std::mem::size_of::<MultiquadraticNumber>(), 32);

    let k = MultiquadraticField::new();
    let root = k.sqrt((2, 3));
    assert!(matches!(root.0, Terms::Inline(..)));
    assert!(root.1.is_some());
    assert!(matches!(k.inv(&root).0, Terms::Inline(..)));
    let sum = k.add(&root, &k.one());
    assert!(matches!(&sum.0, Terms::Other(Heap::Sum(ts)) if ts.len() == 2));
    assert_eq!(k.sub(&sum, &k.one()), root);
    let one = k.sub(&sum, &root);
    assert!(k.is_one(&one));
    assert!(one.1.is_none());
    let zero = k.sub(&sum, &sum);
    assert_eq!(zero, MultiquadraticNumber::default());
    assert!(zero.1.is_none());

    // The integer product kernel cancels the two irrational terms.
    let a = k.add(k.sqrt(3), k.sqrt(2));
    let b = k.sub(k.sqrt(3), k.sqrt(2));
    assert_eq!(k.mul(a, b), k.one());

    let large = k.constant(Integer::from(2).pow(150));
    assert!(matches!(&large.0, Terms::Other(Heap::Large(_))));
    assert!(large.1.is_none());
    let mixed = k.add(&large, &root);
    assert_eq!(k.sub(&mixed, &root), large);
    assert_eq!(k.sub(&mixed, &large), root);
    assert_eq!(k.mul(&large, &k.inv(&large)), k.one());
}

#[test]
fn growth_and_large_coefficients() {
    let k = MultiquadraticField::new();
    let primes = [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    ];
    let old = k.add(k.sqrt(3), k.i());
    let product = k.product(primes.into_iter().map(|p| k.sqrt(p)));
    let expected = primes
        .into_iter()
        .fold(Integer::one(), |a, b| a * Integer::from(b));
    assert_eq!(product.terms().len(), 1);
    assert_eq!(k.mul(&product, &product), k.constant(expected));
    assert_eq!(k.div(&k.mul(&old, &product), &product), old);
    let large = Integer::from(2).pow(190) + Integer::one();
    let scaled = k.mul(k.constant(large.clone()), k.sqrt(2));
    assert_eq!(k.div(&scaled, &k.constant(large)), k.sqrt(2));
    assert_eq!(k.mul(&scaled, &k.inv(&scaled)), k.one());
}

#[test]
fn conjugate_norm_inverse_and_field_laws() {
    let k = MultiquadraticField::new();
    assert!(k.try_inv(&k.zero()).is_none());
    assert!(k.try_div(&k.one(), &k.zero()).is_none());
    for text in [
        "1+sqrt(2)+sqrt(3)+sqrt(5)+1𝑖",
        "sqrt(6)+sqrt(10)+sqrt(15)",
        "sqrt(6)+sqrt(10)+sqrt(14)",
        "sqrt(2)*1𝑖+sqrt(3)*1𝑖",
        "7/5-sqrt(2/3)+3𝑖*sqrt(5/2)",
        "1+sqrt(2)*sqrt(3)-sqrt(6)",
    ] {
        let a = k.convert_atom(parse!(text).as_view()).unwrap();
        let inv = k.inv(&a);
        assert_eq!(k.mul(&a, &inv), k.one(), "{text}");
        assert_eq!(k.inv(&inv), a);
        assert_eq!(k.convert_atom(inv.to_atom().as_view()), Some(inv));
        assert_eq!(k.pow(&a, 2), k.mul(&a, &a.clone()));
        let mut b = k.i();
        k.add_mul_assign(&mut b, &a, &a);
        k.sub_mul_assign(&mut b, a.clone(), a);
        assert_eq!(b, k.i());
    }
}

#[test]
fn exact_expressions() {
    let k = MultiquadraticField::new();
    assert_eq!(
        k.convert_atom(parse!("1𝑖+2").as_view()),
        Some(k.add(k.i(), k.constant(2)))
    );
    assert_eq!(
        k.convert_atom(parse!("(1+sqrt(2))^-1").as_view()),
        Some(k.sub(k.sqrt(2), k.one()))
    );
    for text in [
        "2^(1/3)",
        "sqrt(x)",
        "x+1",
        "1/(sqrt(2)*sqrt(3)-sqrt(6))",
        "root(x^3-x-1,0)",
    ] {
        assert!(k.convert_atom(parse!(text).as_view()).is_none(), "{text}");
    }
    let expression = parse!("(sqrt(2)+sqrt(3))^2-5-2*sqrt(6)");
    assert_eq!(k.convert_atom(expression.as_view()), Some(k.zero()));
    assert!(
        expression
            .check_zero_with(
                &ZeroTestSettings::new()
                    .numerical_samples(0)
                    .finite_field_samples(0)
            )
            .is_true()
    );
}

#[test]
fn rational_polynomials_over_radicals() {
    let k = MultiquadraticField::new();
    let f: RationalPolynomial<_> =
        parse!("(x^2-2)/(x-sqrt(2))").to_rational_polynomial(&k, &k, None);
    assert_eq!(f.to_expression(), parse!("x+sqrt(2)"));
    assert_eq!(f.numerator.nvars(), 1);
    assert!(f.denominator.is_one());
    let g: RationalPolynomial<_> = parse!("(x^2+1)/(x-1𝑖)").to_rational_polynomial(&k, &k, None);
    assert_eq!(g.to_expression(), parse!("x+1𝑖"));
    let h: RationalPolynomial<_> = parse!("(x+sqrt(3))/(sqrt(2)*x-1𝑖)")
        .try_to_rational_polynomial(&k, &k, None)
        .unwrap();
    assert_eq!(h.numerator.nvars(), 1);
    assert_eq!(h.denominator.lcoeff(), k.one());
    assert_eq!(h.to_expression().to_rational_polynomial(&k, &k, None), h);
    assert_eq!(
        (&f * &g)
            .to_expression()
            .to_rational_polynomial(&k, &k, None),
        &f * &g
    );
}

#[test]
fn primitive_polynomial_gcd() {
    let k = MultiquadraticField::new();
    for (common, a, b) in [
        ("x^2+sqrt(2)*x+1", "x^2+sqrt(3)", "x^3+1𝑖"),
        ("x^2+sqrt(2)*x*y+y^2+1", "x^2+y^2+sqrt(3)", "x^2+1𝑖*y^2"),
        ("x*y+sqrt(3)*z+1", "x^2+y^2+z^2", "x^2+2*y^2+z^2"),
    ] {
        let vars = crate::symbol!("x", "y", "z");
        let poly = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, vars);
        let d = poly(common);
        let (p, q) = (&d * &poly(a), &d * &poly(b));
        assert_eq!(p.gcd(&q), d.make_monic());
    }
}

#[test]
fn machine_products_match_rational_arithmetic() {
    let k = MultiquadraticField::new();
    let factor = k.constant((1, 19));
    let radicals = [-15, -10, -6, -1, 1, 2, 3, 5, 7, 11];
    for n in 1..=radicals.len() {
        let x = k.sum(radicals[..n].iter().map(|&d| k.sqrt(d)));
        let y = k.sum(radicals[radicals.len() - n..].iter().map(|&d| k.sqrt(d)));
        let xy = k.mul(&x, &y);
        assert_eq!(k.mul(&xy, &factor), k.mul(&k.mul(&factor, &x), &y));
        assert_eq!(k.pow(&x, 2), k.mul(&x, &x.clone()));
    }
    let large = k.constant(i64::MAX);
    let a = k.add(&large, &k.sqrt(-2));
    let b = k.sub(&large, &k.sqrt(-2));
    assert_eq!(
        k.mul(a, b),
        k.constant(Integer::from(i64::MAX).pow(2) + Integer::from(2))
    );
}

#[test]
fn membership_refines_factors_without_changing_generators() {
    use std::hash::DefaultHasher;
    let hash = |v: &MultiquadraticNumber| {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    };
    let k = MultiquadraticField::new();
    assert_eq!(k.try_sqrt(-1), Some(k.i()));
    assert_eq!(k.try_sqrt((4, 9)), Some(k.constant((2, 3))));
    assert!(k.try_sqrt(6).is_none());
    let a = k.sqrt(6);
    let old = hash(&a);
    assert!(k.try_sqrt(2).is_none());
    let b = k.clone().sqrt(10);
    assert!(k.try_sqrt(2).is_none());
    let c = k.try_sqrt(15).unwrap();
    assert_eq!(
        c.masked_terms().next(),
        Some((&[6u64][..], Rational::from((1, 2))))
    );
    assert_eq!(k.mul(&a, &b), k.mul(&k.constant(2), &c));
    assert_eq!(
        k.try_sqrt((-3, 5)),
        Some(k.div(&k.mul(&k.i(), &c), &k.constant(5)))
    );
    assert_eq!(k.generator_count(), 3);
    let two = k.sqrt(2);
    assert_eq!(k.generator_count(), 4);
    assert_eq!(k.mul(&two, &k.try_sqrt(3).unwrap()), a);
    assert_eq!(k.mul(&two, &k.try_sqrt(5).unwrap()), b);
    assert_eq!(k.sqrt(15), c);
    assert_eq!(hash(&a), old);
    assert_eq!(k.generator_radicands(), [-1, 6, 10, 2]);
}

#[test]
fn composite_factors_and_square_parts() {
    let k = MultiquadraticField::new();
    let x = k.sqrt(12);
    assert_eq!(k.try_sqrt(3), Some(k.div(&x, &k.constant(2))));
    assert!(k.try_sqrt(2).is_none());
    let y = k.sqrt(18);
    assert_eq!(k.try_sqrt(2), Some(k.div(&y, &k.constant(3))));
    assert_eq!(k.generator_count(), 3);
    // Large overlapping composite radicands only need gcds and square tests.
    let p = Integer::from(2).pow(127) - Integer::one();
    let q = Integer::from(2).pow(107) - Integer::one();
    let r = Integer::from(2).pow(89) - Integer::one();
    let a = k.sqrt(&p * &q);
    let b = k.sqrt(&p * &r);
    let c = k.try_sqrt(&q * &r).unwrap();
    assert_eq!(k.mul(a, b), k.mul(c, k.constant(p)));
    assert_eq!(k.generator_count(), 5);
}

#[test]
fn generator_masks_grow_and_shrink_across_words() {
    let k = MultiquadraticField::new();
    let primes: Vec<_> = (2i64..)
        .filter(|&n| Integer::from(n).is_prime(10))
        .take(130)
        .collect();
    let roots: Vec<_> = primes.iter().map(|&p| k.sqrt(p)).collect();
    assert_eq!(k.generator_count(), 131);
    for &i in &[0, 62, 63, 64, 126, 127, 129] {
        let (mask, _) = roots[i].masked_terms().next().unwrap();
        assert_eq!(mask.len(), (i + 1) / 64 + 1);
        assert_eq!(mask[(i + 1) / 64], 1 << ((i + 1) % 64));
    }
    let mut product = k.i();
    let mut d = Integer::from(-1);
    for &i in &[0, 62, 63, 64, 126, 127, 129] {
        k.mul_assign(&mut product, &roots[i]);
        d *= primes[i];
    }
    assert_eq!(k.try_sqrt(d.clone()), Some(product.clone()));
    assert_eq!(k.pow(&product, 2), k.constant(d));
    assert_eq!(k.mul(&product, &k.inv(&product)), k.one());
    let x = k.sum([k.one(), roots[127].clone(), roots[0].clone()]);
    assert_eq!(k.mul(&x, &k.inv(&x)), k.one());
    assert!(matches!(roots[62].0, Terms::Inline(..)));
    assert!(matches!(&roots[63].0, Terms::Other(Heap::Large(_))));
    let wide = k.mul(&roots[0], &roots[129]);
    assert_eq!(k.div(&wide, &roots[129]), roots[0]);
    assert_eq!(k.convert_atom(wide.to_atom().as_view()), Some(wide));
    assert_eq!(k.generator_count(), 131);
}

#[test]
fn field_clones_share_growth_and_polynomial_coefficients() {
    let k = MultiquadraticField::new();
    let f: RationalPolynomial<_> =
        parse!("(x^2-6)/(x-sqrt(6))").to_rational_polynomial(&k, &k, None);
    let copy = k.clone();
    let _ = copy.sqrt(10);
    assert_eq!(f.numerator.ring().try_sqrt(15), k.try_sqrt(15));
    assert_eq!(f.to_expression(), parse!("x+sqrt(6)"));
    let other = MultiquadraticField::new();
    assert_ne!(other.sqrt(10), k.sqrt(6));
    assert_eq!(other.i(), k.i());
}

#[test]
fn dense_conjugation_matches_sparse_inversion() {
    let k = MultiquadraticField::new();
    // Leave gaps in the active bits, including a higher unused generator.
    for d in [2, 7, 3, 11, 5, 13] {
        k.sqrt(d);
    }
    for text in [
        "-7/11",
        "1𝑖",
        "sqrt(5)",
        "sqrt(2)-sqrt(3)",
        "1+sqrt(2)+sqrt(3)+sqrt(5)",
        "1/2+sqrt(2)/3+sqrt(3)/5-sqrt(5)/7",
        "1+sqrt(2)+sqrt(3)+sqrt(5)+1𝑖",
        "sqrt(6)+sqrt(10)-sqrt(15)+1𝑖*sqrt(30)",
    ] {
        let x = k.convert_atom(parse!(text).as_view()).unwrap();
        let basis = k.basis.read().unwrap();
        let fast =
            x.0.small_inverse(&basis)
                .unwrap_or_else(|| panic!("unexpected overflow for {text}"));
        assert_eq!(fast, x.0.sparse_inverse(&basis), "{text}");
        drop(basis);
        assert_eq!(k.mul(&x, &k.inv(&x)), k.one(), "{text}");
    }
}

#[test]
fn inverse_retries_after_overflow() {
    let k = MultiquadraticField::new();
    for x in [
        k.constant(i64::MIN),
        k.add(k.constant(i64::MAX), k.sqrt(2)),
        k.add(
            k.constant((1_i64, i64::MAX)),
            k.mul(k.constant((1, 2)), k.i()),
        ),
        k.sum([2, 3, 5, 7, 11].map(|d| k.sqrt(d))),
    ] {
        assert!(x.0.small_inverse(&k.basis.read().unwrap()).is_none());
        assert_eq!(k.mul(&x, &k.inv(&x)), k.one());
    }
}

#[test]
fn incremental_growth_with_shared_factors() {
    let k = MultiquadraticField::new();
    let primes: Vec<_> = (3_i64..)
        .filter(|&n| Integer::from(n).is_prime(10))
        .take(130)
        .collect();
    let roots: Vec<_> = primes.iter().map(|&p| k.sqrt(2 * p)).collect();
    assert_eq!(k.generator_count(), 131);
    assert!(k.try_sqrt(2).is_none());
    for i in 1..primes.len() {
        let d = primes[i - 1] * primes[i];
        let expected = k.div(&k.mul(&roots[i - 1], &roots[i]), &k.constant(2));
        assert_eq!(k.try_sqrt(d), Some(expected.clone()));
        assert_eq!(k.sqrt(d * 4), k.mul(&expected, &k.constant(2)));
    }
    assert_eq!(k.generator_count(), 131);
    // The unused square part of a new radicand may itself split later.
    let x = k.sqrt(2 * 17_i64.pow(2) * 809_i64.pow(2));
    assert_eq!(k.div(&x, &k.constant(17 * 809)), k.sqrt(2));
    let y = k.sqrt(809);
    assert_eq!(k.pow(&y, 2), k.constant(809));
    assert_eq!(k.generator_count(), 133);
}

#[test]
fn simultaneous_splits_rebase_wide_parity_rows() {
    let k = MultiquadraticField::new();
    let primes: Vec<_> = (2_i64..)
        .filter(|&n| Integer::from(n).is_prime(10))
        .take(144)
        .collect();
    let products: Vec<_> = primes
        .chunks_exact(2)
        .map(|p| k.sqrt(p[0] * p[1]))
        .collect();
    let mut left = 1_i64;
    let mut right = 1_i64;
    let mut all = k.one();
    for i in [0, 32, 70] {
        left *= primes[2 * i];
        right *= primes[2 * i + 1];
        k.mul_assign(&mut all, &products[i]);
    }
    assert!(k.try_sqrt(left).is_none());
    let a = k.sqrt(left);
    assert_eq!(k.try_sqrt(right), Some(k.div(&all, &a)));
    for (i, pair) in primes.chunks_exact(2).enumerate() {
        let first = k.sqrt(pair[0]);
        let second = k.try_sqrt(pair[1]).unwrap();
        assert_eq!(k.mul(first, second), products[i]);
    }
    assert_eq!(k.generator_count(), 145);
}

#[test]
fn square_roots_in_current_field() {
    let k = MultiquadraticField::new();
    let x = k.sqrt(6);
    let y = k.add(k.constant(5), k.add(&x, &x));
    assert!(k.try_sqrt_element(&y).is_none());
    assert_eq!(k.generator_count(), 2);
    k.sqrt(2);
    let z = k.try_sqrt_element(&y).unwrap();
    assert_eq!(k.mul(&z, &z), y);
    assert!(k.try_sqrt_element(&k.sqrt(2)).is_none());
    let a = k.sqrt(5);
    for b in [k.i(), x, a, k.sqrt(-3), k.constant((1, 7))] {
        for c in [k.zero(), k.sqrt(10), k.add(k.i(), k.sqrt(3)), k.sqrt(-2)] {
            let v = k.add(&b, &c);
            let square = k.mul(&v, &v);
            let root = k.try_sqrt_element(&square).unwrap();
            assert!(root == v || root == k.neg(v));
        }
    }
    assert_eq!(k.generator_count(), 4);
}

#[test]
fn factorization_tracks_the_field_without_extending_it() {
    let k = MultiquadraticField::new();
    let p = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, symbol!("x"));
    let f = p("x^2-2");
    assert!(f.is_irreducible());
    assert_eq!(k.generator_radicands(), [-1]);
    assert_eq!(p("x^2+1").factor().len(), 2);
    k.sqrt(6);
    assert!(f.is_irreducible());
    k.sqrt(3);
    let factors = f.factor();
    assert!(factors.contains(&(p("x+sqrt(2)"), 1)));
    assert!(factors.contains(&(p("x-sqrt(2)"), 1)));
    assert!(!f.is_irreducible());
    assert_eq!(k.generator_radicands(), [-1, 6, 3]);
    let g = p("x^2-5-2*sqrt(6)");
    assert!(g.factor().contains(&(p("x-sqrt(2)-sqrt(3)"), 1)));
    assert!(p("x^2-sqrt(2)").is_irreducible());
    assert!(p("0").factor().is_empty());
    assert_eq!(p("1").factor(), vec![(p("1"), 1)]);
    assert!(!p("1").is_irreducible());
    assert_eq!(p("2i").factor(), vec![(p("2i"), 1)]);
}

#[test]
fn multiquadratic_norms_and_lifting() {
    let k = MultiquadraticField::new();
    let p = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, symbol!("x"));
    let f = p("x^4-10*x^2+1");
    assert!(f.is_irreducible());
    k.sqrt(2);
    let factors = f.factor();
    assert_eq!(factors.len(), 2);
    assert!(factors.contains(&(p("x^2+2*sqrt(2)*x-1"), 1)));
    assert!(factors.contains(&(p("x^2-2*sqrt(2)*x-1"), 1)));
    k.sqrt(3);
    let factors = f.factor();
    assert_eq!(factors.len(), 4);
    assert!(factors.contains(&(p("x+sqrt(2)+sqrt(3)"), 1)));
    assert_eq!(factors.iter().fold(f.one(), |a, (b, n)| a * &b.pow(*n)), f);
    assert!(p("x^3-2").is_irreducible());
    let g = p("(x^2-3)*(x+sqrt(2))*(x+sqrt(3)+1i)");
    let fs = g.factor();
    assert_eq!(fs.len(), 4);
    assert_eq!(fs.iter().fold(g.one(), |a, (b, n)| a * &b.pow(*n)), g);
    assert_eq!(k.generator_count(), 3);
}

#[test]
fn multivariate_factorization_and_multiplicities() {
    let k = MultiquadraticField::new();
    let vars = symbol!("x", "y", "z");
    let p = |s: &str| parse!(s).to_polynomial::<_, u8>(&k, vars);
    let f = p("sqrt(2)*(x+sqrt(2)*y)^3*(x+1i*y)^2*(z+1)^4");
    for factors in [f.factor(), f.square_free_factorization()] {
        assert_eq!(factors[0], (p("sqrt(2)"), 1));
        assert_eq!(factors.iter().fold(f.one(), |a, (b, n)| a * &b.pow(*n)), f);
        assert!(factors.contains(&(p("x+sqrt(2)*y"), 3)));
        assert!(factors.contains(&(p("x+1i*y"), 2)));
        assert!(factors.contains(&(p("z+1"), 4)));
    }
    let a = p("x*y+sqrt(2)*x+y^2+1");
    let b = p("x*y+1i*x+y^2+2");
    let fs = (&a * &b).factor();
    assert!(fs.contains(&(a, 1)));
    assert!(fs.contains(&(b, 1)));
    let f = p("x^2 - 2*y^200 - 4*y^100 - 2");
    assert_eq!(f.factor().len(), 2);
    assert!(p("x^2+sqrt(2)*x*y+y^2+1").is_irreducible());
}

#[test]
fn factorization_with_many_generators() {
    let k = MultiquadraticField::new();
    for prime in (7i64..).filter(|&n| Integer::from(n).is_prime(10)).take(65) {
        k.sqrt(prime);
    }
    // Only the product of the two high generators is relevant to the quartic.
    k.sqrt(10);
    k.sqrt(15);
    let p = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, symbol!("x"));
    let f = p("x^4-10*x^2+1");
    let fs = f.factor();
    assert_eq!(fs.len(), 2);
    assert!(fs.contains(&(p("x^2-5-2*sqrt(6)"), 1)));
    assert!(fs.contains(&(p("x^2-5+2*sqrt(6)"), 1)));
    assert_eq!(k.generator_count(), 68);
    k.sqrt(2);
    let fs = f.factor();
    assert_eq!(fs.len(), 4);
    assert_eq!(fs.iter().fold(f.one(), |a, (b, n)| a * &b.pow(*n)), f);
    assert!(p("x^3-sqrt(2)").is_irreducible());
    assert_eq!(k.generator_count(), 69);
}

#[test]
fn multivariate_shift_and_norm() {
    let k = MultiquadraticField::new();
    let vars = symbol!("x", "y", "z");
    let p = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, vars);
    k.sqrt(2);
    // Sampling (y, z) = (2t, 3t) would always give the singular fiber x^4.
    let f = p("x^4-10*x^2*(3*y-2*z)^2+(3*y-2*z)^4");
    let factors = f.factor();
    assert_eq!(factors.len(), 2);
    assert!(factors.contains(&(p("x^2+2*sqrt(2)*(3*y-2*z)*x-(3*y-2*z)^2"), 1)));
    assert_eq!(factors.iter().fold(f.one(), |a, (b, n)| a * &b.pow(*n)), f);
    let g = p("(x+sqrt(2)*y+1)*(x+sqrt(2)*y+2)*(x+sqrt(2)*y+3)");
    let factors = g.factor();
    assert_eq!(factors.len(), 3);
    assert_eq!(factors.iter().fold(g.one(), |a, (b, n)| a * &b.pow(*n)), g);
}

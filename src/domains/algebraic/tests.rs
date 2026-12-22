//! Tests for algebraic extensions, elements, contexts, and roots.

use super::*;

#[test]
fn roots_in_algebraic_extensions() {
    let field = AlgebraicExtension::new(parse!("a^2-2").to_polynomial::<_, u16>(&Q, None));
    let two = field.nth(2.into());
    let root = field.try_root(&two, 2).unwrap();
    assert_eq!(field.pow(&root, 2), two);
    assert_eq!(
        field.try_root(&field.nth(3.into()), 2),
        Err(PowerError::NoRoot)
    );
    assert_eq!(field.try_root(&two, 0), Err(PowerError::ZeroDegree));

    let field = Zp::new(3).upgrade(2);
    let a = field.generator();
    assert_eq!(field.try_root(&field.pow(&a, 3), 3), Ok(a));
}

#[test]
fn galois_prime_downgrade_checks_membership() {
    let base = Zp::new(5);
    let extension = base.upgrade(2);
    let embedding = base.embedding_into(&extension);
    for value in [base.zero(), base.nth(2.into())] {
        let upgraded = base.upgrade_element(&value, &embedding);
        assert_eq!(
            base.try_downgrade_element(&upgraded, &embedding),
            Some(value)
        );
        assert_eq!(base.downgrade_element(&upgraded, &embedding), value);
    }
    assert!(
        base.try_downgrade_element(&extension.generator(), &embedding)
            .is_none()
    );
    assert!(
        Zp::new(7)
            .try_downgrade_element(&extension.one(), &embedding)
            .is_none()
    );
}

/// Check that the embedding of `GF(p,k)` into `GF(p,m)` is a field homomorphism whose image
/// is exactly what downgrading accepts.
fn check_galois_extension_embedding<U: FiniteFieldWorkspace>(
    base: FiniteField<U>,
    k: usize,
    m: usize,
) where
    FiniteField<U>: FiniteFieldCore<U> + PolynomialGCD<u16>,
    <FiniteField<U> as Set>::Element: Copy,
{
    let p = base.size().unwrap().to_i64().unwrap() as u64;
    let field = AlgebraicExtension::galois_field(base, k, PolyVariable::Temporary(0));
    let larger = field.upgrade(m);
    let embedding = field.embedding_into(&larger);

    // all elements of the smaller field
    let mut elements = vec![field.zero()];
    for i in 0..k {
        let power = field.pow(&field.generator(), i as u64);
        elements = elements
            .iter()
            .flat_map(|e| (0..p).map(move |c| (e.clone(), c)))
            .map(|(mut e, c)| arith!(field, e += &power * &field.nth(c.into()), e))
            .collect();
    }
    assert_eq!(elements.len(), (p as usize).pow(k as u32));

    let up = |e: &AlgebraicNumber<_>| field.upgrade_element(e, &embedding);
    let t = field.generator();
    for e in &elements {
        assert_eq!(larger.mul(&up(e), &up(&t)), up(&field.mul(e, &t)));
        assert_eq!(larger.add(&up(e), &up(&t)), up(&field.add(e, &t)));
        assert_eq!(
            field.try_downgrade_element(&up(e), &embedding).as_ref(),
            Some(e)
        );
    }

    // an element of the larger field is in the image iff it is fixed by x -> x^(p^k)
    let q = p.pow(k as u32);
    let mut x = larger.one();
    for _ in 0..50 {
        arith!(larger, x *= larger.generator(), x += 1);
        let fixed = larger.pow(&x, q) == x;
        assert_eq!(field.try_downgrade_element(&x, &embedding).is_some(), fixed);
    }
}

#[test]
fn galois_extension_embedding_is_a_homomorphism() {
    check_galois_extension_embedding(Z2, 2, 4);
    check_galois_extension_embedding(Z2, 3, 6);
    check_galois_extension_embedding(Zp::new(3), 2, 4);
    check_galois_extension_embedding(Zp::new(3), 2, 6);
    check_galois_extension_embedding(Zp::new(5), 2, 4);
    check_galois_extension_embedding(Zp::new(7), 3, 6);
    check_galois_extension_embedding(Zp::new(5), 2, 2);
    // finding the image of the generator splits quadratics over GF(2^16)
    check_galois_extension_embedding(Z2, 8, 16);
}

#[test]
#[should_panic(expected = "does not contain")]
fn galois_extension_upgrade_requires_a_multiple_of_the_degree() {
    let field = AlgebraicExtension::galois_field(Zp::new(5), 2, PolyVariable::Temporary(0));
    field.upgrade(3);
}

#[test]
fn contextual_conversion_of_new_rational_coefficients_with_zero_generator() {
    let x = symbol!("rational_context_zero_generator::x");
    let mut context = AlgebraicContext::new(AlgebraicExtension::trivial(Q));
    context.extend(Atom::zero().as_view()).unwrap();
    context.extend(Atom::one().as_view()).unwrap();
    let input = Atom::one() + Atom::var(x);
    let polynomial = context
        .to_polynomial::<u32>(input.as_view(), Arc::new(vec![PolyVariable::from(x)]))
        .unwrap();
    // Arithmetic creates a coefficient absent from the context's expression
    // cache. Its degree-zero generator term must not evaluate Atom::pow(0, 0).
    let doubled = &polynomial + &polynomial;
    let result = doubled.to_expression_with_context(&context).unwrap();
    assert!((result - Atom::num(2) * input).expand().is_zero());
}

#[test]
fn to_alg() {
    let a = crate::parse!("sqrt(2)+1");
    let ext = a.as_view().embedding_field().unwrap();
    let alg = a.as_view().to_algebraic(&ext).unwrap();
    let generator = ext.element_from_polynomial(ext.poly.one().mul_exp(&[1]));
    assert_eq!(ext.embedding.index(), Some(1));
    assert_eq!(alg, ext.add(&generator, &ext.one()));

    let b = crate::parse!("sqrt(2)+sqrt(3)");
    let ext = b.as_view().embedding_field().unwrap();
    let alg = b.as_view().to_algebraic(&ext).unwrap();
    let generator = ext.element_from_polynomial(ext.poly.one().mul_exp(&[1]));
    assert_eq!(ext.embedding.index(), Some(3));
    assert_eq!(alg, generator);

    let b = crate::parse!("sqrt(2)+sqrt(3)+sqrt(6)");
    let ext = b.as_view().embedding_field().unwrap();
    let alg = b.as_view().to_algebraic(&ext).unwrap();
    assert_eq!(ext.embedding.index(), Some(3));
    assert_eq!(ext.is_positive(&alg), Ok(true));

    let b = crate::parse!("sqrt(3+sqrt(2))+1");
    let ext = b.as_view().embedding_field().unwrap();
    let alg = b.as_view().to_algebraic(&ext).unwrap();
    let generator = ext.element_from_polynomial(ext.poly.one().mul_exp(&[1]));
    assert_eq!(ext.embedding.index(), Some(3));
    assert_eq!(alg, ext.add(&generator, &ext.one()));

    let b = crate::parse!("2^(2/3)");
    let ext = b.as_view().embedding_field().unwrap();
    let alg = b.as_view().to_algebraic(&ext).unwrap();
    assert_eq!(ext.embedding.index(), Some(0));
    assert_eq!(ext.pow(&alg, 3), ext.nth(4.into()));

    let b = crate::parse!("root(1-10*x^2+x^4,3)+1");
    let ext = b.as_view().embedding_field().unwrap();
    let alg = b.as_view().to_algebraic(&ext).unwrap();
    let generator = ext.element_from_polynomial(ext.poly.one().mul_exp(&[1]));
    assert_eq!(ext.embedding.index(), Some(3));
    assert_eq!(alg, ext.add(&generator, &ext.one()));
    let polynomial = b.as_view().try_to_polynomial::<_, u16>(&ext, None).unwrap();
    assert_eq!(polynomial.nvars(), 0);
    assert_eq!(polynomial.get_constant(), alg);

    let b = crate::parse!("root(x^3-2,1)+sqrt(3)");
    let ext = b.as_view().embedding_field().unwrap();
    let complex_cube_root = crate::parse!("root(x^3-2,1)")
        .as_view()
        .to_algebraic(&ext)
        .unwrap();
    let sqrt3 = crate::parse!("sqrt(3)")
        .as_view()
        .to_algebraic(&ext)
        .unwrap();
    let alg = b.as_view().to_algebraic(&ext).unwrap();
    assert_eq!(ext.pow(&complex_cube_root, 3), ext.nth(2.into()));
    assert_eq!(ext.mul(&sqrt3, &sqrt3), ext.nth(3.into()));
    assert_eq!(alg, ext.add(&complex_cube_root, &sqrt3));

    let b = crate::parse!("sqrt(2)+1𝑖");
    let ext = b.as_view().embedding_field().unwrap();
    let imaginary_unit = crate::parse!("1𝑖").as_view().to_algebraic(&ext).unwrap();
    let sqrt2 = crate::parse!("sqrt(2)")
        .as_view()
        .to_algebraic(&ext)
        .unwrap();
    let alg = b.as_view().to_algebraic(&ext).unwrap();
    assert_eq!(
        ext.mul(&imaginary_unit, &imaginary_unit),
        ext.neg(&ext.one())
    );
    assert_eq!(ext.mul(&sqrt2, &sqrt2), ext.nth(2.into()));
    assert_eq!(alg, ext.add(&sqrt2, &imaginary_unit));

    let b = crate::parse!("2+3𝑖");
    let ext = b.as_view().embedding_field().unwrap();
    assert_eq!(ext.embedding.index(), Some(1));
    let imaginary_unit = ext.imaginary_unit().unwrap();
    assert_eq!(
        b.as_view().to_algebraic(&ext).unwrap(),
        arith!(ext, 2 + &3 * &imaginary_unit)
    );
}

#[test]
fn algebraic_context_conversion() {
    let trivial = AlgebraicContext::from_atom(crate::parse!("x+1").as_view()).unwrap();
    assert!(trivial.is_trivial());

    let (trivial, polynomial) = crate::parse!("x^2+1")
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    assert!(trivial.is_trivial());
    assert_eq!(polynomial.degree(0), 2);

    let expression = crate::parse!("x+sqrt(2)+sqrt(3)");
    let (context, polynomial) = expression
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    assert_eq!(context.field().embedding.index(), Some(3));

    let sqrt2 = context
        .images()
        .get(&crate::parse!("sqrt(2)"))
        .unwrap()
        .clone();
    let sqrt3 = context
        .images()
        .get(&crate::parse!("sqrt(3)"))
        .unwrap()
        .clone();
    assert_eq!(
        context.field().mul(&sqrt2, &sqrt2),
        context.field().nth(2.into())
    );
    assert_eq!(
        context.field().mul(&sqrt3, &sqrt3),
        context.field().nth(3.into())
    );

    assert_eq!(
        polynomial.get_constant(),
        context.field().add(&sqrt2, &sqrt3)
    );
    assert_eq!(polynomial.coefficient(&[1]).unwrap(), context.field().one());

    let expression = crate::parse!("(x+sqrt(2))/(x-sqrt(3))");
    let (mut context, rational) = expression
        .to_rational_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    let sqrt2 = context
        .convert_atom(crate::parse!("sqrt(2)").as_view())
        .unwrap();
    let sqrt3 = context
        .convert_atom(crate::parse!("sqrt(3)").as_view())
        .unwrap();
    assert_eq!(rational.numerator.get_constant(), sqrt2);
    assert_eq!(
        rational.denominator.get_constant(),
        context.field().neg(&sqrt3)
    );
    assert_eq!(
        rational.numerator.coefficient(&[1]).unwrap(),
        context.field().one()
    );
    assert_eq!(
        rational.denominator.coefficient(&[1]).unwrap(),
        context.field().one()
    );
}

#[test]
fn algebraic_context_conversion_adds_sums_like_a_growing_sum() {
    let many = |n: usize, f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<Vec<_>>().join("+");
    let polynomial_source = many(40, &|k| {
        format!("{}*sqrt(2)^{}*x^{}*y^{}", k + 1, k % 3, k % 5, k % 3)
    }) + "+sqrt(3)*z+(x+sqrt(2))^2-x^2";
    let rational_source = many(30, &|k| {
        format!(
            "{}*sqrt(2)^{}*x^{}/(x+sqrt(2))^{}",
            k + 1,
            k % 2,
            k % 4,
            k % 2 + 1
        )
    }) + "+sqrt(3)/(y-1)+z";

    let x_map = symbol!("x").into_var_map().unwrap().unwrap();
    let terms_of = |expression: &Atom| {
        let AtomView::Add(sum) = expression.as_view() else {
            panic!("not a sum: {expression}");
        };
        sum.iter().map(|t| t.to_owned()).collect::<Vec<_>>()
    };

    let expression = crate::parse!(polynomial_source.as_str());
    let (context, bulk) = expression
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    let mut reference = MultivariatePolynomial::new(context.field(), None, x_map.clone());
    for term in terms_of(&expression) {
        let mut term = context
            .polynomial_from_images::<u16>(term.as_view(), reference.variables())
            .unwrap();
        reference.unify_variables(&mut term);
        reference = &reference + &term;
    }
    assert_eq!(bulk.variables(), reference.variables());
    assert_eq!(bulk, reference);

    let expression = crate::parse!(rational_source.as_str());
    let (context, bulk) = expression
        .to_rational_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    let mut reference = RationalPolynomial::new(context.field(), x_map.clone());
    for term in terms_of(&expression) {
        let mut term = context
            .rational_polynomial_from_images::<u16>(term.as_view(), reference.numerator.variables())
            .unwrap();
        reference.unify_variables(&mut term);
        reference = &reference + &term;
    }
    assert_eq!(bulk.numerator.variables(), reference.numerator.variables());
    assert_eq!(bulk, reference);
}

#[test]
fn algebraic_context_selects_positive_multiquadratic_conjugates() {
    let generators = [
        crate::parse!("sqrt(2)"),
        crate::parse!("sqrt(3)"),
        crate::parse!("sqrt(21)"),
    ];
    let context = AlgebraicContext::from_generators(&generators).unwrap();
    let field = context.field();
    assert_eq!(field.poly().degree(0), 8);
    for (generator, radicand) in generators.iter().zip([2, 3, 21]) {
        let image = context.image(generator).unwrap();
        assert_eq!(field.mul(image, image), field.nth(radicand.into()));
        assert!(field.is_positive_real(image).unwrap());
    }
}

#[test]
fn algebraic_context_adjoins_high_degree_rational_root() {
    let generators = [crate::parse!("sqrt(2)"), crate::parse!("root(x^7-4,0)")];
    let (context, polynomial) = crate::parse!("x^2-2")
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &generators)
        .unwrap();

    let sqrt_2 = context.image(&generators[0]).unwrap();
    assert_eq!(
        context.field().mul(sqrt_2, sqrt_2),
        context.field().nth(2.into())
    );
    let seventh_root = context.image(&generators[1]).unwrap();
    assert_eq!(
        context.field().pow(seventh_root, 7),
        context.field().nth(4.into())
    );
    assert_eq!(
        context
            .field()
            .root_index_of_element(
                seventh_root,
                &crate::parse!("x^7-4").to_polynomial::<_, u16>(&Q, None),
            )
            .unwrap(),
        0
    );
    assert_eq!(context.field().poly().degree(0), 14);
    assert_eq!(polynomial.factor().len(), 2);
}

#[test]
fn algebraic_context_adjoins_selected_rational_root() {
    let sqrt_2 = crate::parse!("sqrt(2)");
    let defining_polynomial = crate::parse!("y^4-7").to_polynomial::<_, u16>(&Q, None);
    let roots = [
        crate::parse!("root(y^4-7,0)"),
        crate::parse!("root(y^4-7,1)"),
        crate::parse!("root(y^4-7,2)"),
        crate::parse!("root(y^4-7,3)"),
    ];

    for (embedding, root) in roots.into_iter().enumerate() {
        let context = AlgebraicContext::from_generators(&[sqrt_2.clone(), root.clone()]).unwrap();
        let sqrt_2_image = context.image(&sqrt_2).unwrap();
        let root_image = context.image(&root).unwrap();

        assert_eq!(context.field().poly().degree(0), 8);
        assert_eq!(
            context.field().pow(sqrt_2_image, 2),
            context.field().nth(2.into())
        );
        assert_eq!(
            context.field().pow(root_image, 4),
            context.field().nth(7.into())
        );
        assert_eq!(
            context
                .field()
                .root_index_of_element(root_image, &defining_polynomial)
                .unwrap(),
            embedding
        );
    }
}

#[test]
fn algebraic_context_selects_factor_of_reducible_rational_root() {
    let sqrt_2 = crate::parse!("sqrt(2)");
    let root = crate::parse!("root((y^2-2)*(y^2-3),3)");
    let context = AlgebraicContext::from_generators(&[sqrt_2, root.clone()]).unwrap();
    let root_image = context.image(&root).unwrap();
    let defining_polynomial = crate::parse!("(y^2-2)*(y^2-3)").to_polynomial::<_, u16>(&Q, None);

    assert_eq!(context.field().poly().degree(0), 4);
    assert_eq!(
        context
            .field()
            .root_index_of_element(root_image, &defining_polynomial)
            .unwrap(),
        3
    );
}

#[test]
fn algebraic_display_hides_temporary_generators() {
    let (_, rational_polynomial) = crate::parse!("x^2-2")
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    assert_eq!(rational_polynomial.to_string(), "-2+x^2");

    let (context, algebraic_polynomial) = crate::parse!("x+sqrt(2)")
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    assert!(!algebraic_polynomial.to_string().contains("_TMP_"));
    assert!(!context.field().generator().to_string().contains("_TMP_"));
    assert!(algebraic_polynomial.to_string().contains('ξ'));
}

#[test]
fn algebraic_polynomial_to_expression() {
    let expression = crate::parse!("x+sqrt(2)");
    let (_, polynomial) = expression
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[])
        .unwrap();
    assert_eq!(polynomial.to_expression(), expression);

    let (context, polynomial) = crate::parse!("x^2-2")
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &[crate::parse!("sqrt(2)")])
        .unwrap();
    let factors = polynomial
        .factor()
        .into_iter()
        .map(|(factor, _)| {
            let automatic = factor.to_expression();
            let with_context = factor.to_expression_with_context(&context).unwrap();
            assert_eq!(automatic, with_context);
            with_context
        })
        .collect::<Vec<_>>();
    assert!(factors.contains(&crate::parse!("x-sqrt(2)")));
    assert!(factors.contains(&crate::parse!("x+sqrt(2)")));

    let other_context = AlgebraicContext::from_generators(&[crate::parse!("sqrt(3)")]).unwrap();
    assert_eq!(
        polynomial
            .to_expression_with_context(&other_context)
            .unwrap_err(),
        "The polynomial uses a different coefficient field"
    );
}

#[test]
fn factor_over_extension_of_large_prime_field() {
    let prime_field = crate::domains::finite_field::Zp64::new((1 << 61) - 1);
    let field = AlgebraicExtension::complex(prime_field);
    let polynomial = crate::parse!("(x-1)*(x-2)").to_polynomial::<_, u16>(&field, None);
    assert_eq!(polynomial.factor().len(), 2);
}

#[test]
fn factor_with_large_unrelated_extension() {
    let lll_before = crate::poly::factor::LLL_RECOMBINATION_SUCCESSES.with(|count| count.get());
    let expression = crate::parse!("x^6-2");
    let extensions = [crate::parse!("sqrt(2)"), crate::parse!("root(x^24-7,0)")];
    let (context, polynomial) = expression
        .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &extensions)
        .unwrap();

    let factors = polynomial
        .factor()
        .into_iter()
        .map(|(factor, exponent)| {
            assert_eq!(exponent, 1);
            factor.to_expression_with_context(&context).unwrap()
        })
        .collect::<Vec<_>>();

    assert_eq!(factors.len(), 2);
    assert!(factors.contains(&crate::parse!("x^3-sqrt(2)")));
    assert!(factors.contains(&crate::parse!("x^3+sqrt(2)")));
    let lll_after = crate::poly::factor::LLL_RECOMBINATION_SUCCESSES.with(|count| count.get());
    assert!(lll_after > lll_before);
}

#[test]
fn algebraic_context_preserves_integer_powers() {
    for expression in [
        crate::parse!("(1/2-1/2*13^(1/2))^2"),
        crate::parse!("root(-2+x^4,1)^2"),
        crate::parse!("root(1+4*x^3+x^6,1)^3"),
    ] {
        let context = AlgebraicContext::from_atom(expression.as_view()).unwrap();
        assert!(!context.is_trivial());
        assert!(context.images().contains_key(&expression));
    }
}

#[test]
fn factor_in_extension() {
    let factorization = crate::parse!("x^2+1")
        .factor_in_extension(&[Atom::i()])
        .unwrap();
    assert_eq!(factorization, crate::parse!("(x-1𝑖)*(x+1𝑖)"));

    let factorization = crate::parse!("x^2-2")
        .as_view()
        .factor_in_extension(&[crate::parse!("sqrt(2)")])
        .unwrap();
    assert_eq!(factorization.expand(), crate::parse!("x^2-2"));

    let factorization = crate::parse!("y^3-2")
        .as_view()
        .factor_in_extension(&[crate::parse!("root(x^3-2,2)")])
        .unwrap();
    assert_eq!(
        factorization,
        crate::parse!("(y-root(x^3-2,2))*(y*root(x^3-2,2)+y^2+root(x^3-2,2)^2)")
    );

    let factorization = crate::parse!("x^3-2")
        .as_view()
        .factor_in_extension(&[crate::parse!("root(x^3-2,2)")])
        .unwrap();
    assert_eq!(
        factorization,
        crate::parse!("(x-root(x^3-2,2))*(x*root(x^3-2,2)+x^2+root(x^3-2,2)^2)")
    );

    let factorization = crate::parse!("(x^2-2)/(x^2-3)")
        .as_view()
        .factor_in_extension(&[crate::parse!("sqrt(2)"), crate::parse!("sqrt(3)")])
        .unwrap();
    let mut context =
        AlgebraicContext::from_generators(&[crate::parse!("sqrt(2)"), crate::parse!("sqrt(3)")])
            .unwrap();
    let actual = context
        .to_rational_polynomial::<u16>(factorization.as_view(), None)
        .unwrap();
    let expected = context
        .to_rational_polynomial::<u16>(crate::parse!("(x^2-2)/(x^2-3)").as_view(), None)
        .unwrap();
    assert_eq!(actual, expected);

    let expression = crate::parse!("x^3+sqrt(2)*x^2-3*x-3*sqrt(2)");
    let factorization = expression.as_view().factor_in_extension(&[]).unwrap();
    assert_ne!(factorization, expression);
    assert_eq!(factorization.expand(), expression);

    let factorization = expression
        .as_view()
        .factor_in_extension(&[crate::parse!("sqrt(3)")])
        .unwrap();
    let mut context = AlgebraicContext::from_atom(expression.as_view()).unwrap();
    context
        .adjoin_generators(&[crate::parse!("sqrt(3)")])
        .unwrap();
    let actual = context
        .to_rational_polynomial::<u16>(factorization.as_view(), None)
        .unwrap();
    let expected = context
        .to_rational_polynomial::<u16>(expression.as_view(), None)
        .unwrap();
    assert_eq!(actual, expected);

    assert_eq!(
        crate::parse!("x^2-1")
            .as_view()
            .factor_in_extension(&[])
            .unwrap(),
        crate::parse!("(x-1)*(x+1)")
    );
    assert!(
        crate::parse!("x^2-2")
            .as_view()
            .factor_in_extension(&[crate::parse!("x")])
            .is_err()
    );
}

use std::cmp::Ordering;

use crate::atom::AtomCore;
use crate::domains::algebraic::{AlgebraicExtension, Root};
use crate::domains::finite_field::{PrimeIteratorU64, Z2, Zp, Zp64};
use crate::domains::float::Complex;
use crate::domains::integer::{IntegerRing, Z};
use crate::domains::rational::{Q, Rational};
use crate::domains::rational_polynomial::RationalPolynomialField;
use crate::domains::{RealEmbedding, Ring, RingOps};
use crate::{parse, symbol};

#[test]
fn simplify_parametric_root_struct() {
    type ParametricRoot = Root<RationalPolynomialField<IntegerRing, u16>>;
    let root = ParametricRoot::from_atom(parse!("-a+root_var^2").as_view(), 0).unwrap();
    assert_eq!(root.simplify().unwrap(), parse!("-a^(1/2)"));
    assert!(ParametricRoot::from_atom(parse!("-a+z^2").as_view(), 0).is_err());
    let explicit =
        ParametricRoot::from_atom_with_variable(parse!("-a+z^2").as_view(), symbol!("z").into(), 0)
            .unwrap();
    assert_eq!(explicit.simplify().unwrap(), root.simplify().unwrap());
}

#[test]
fn positive_nested_radicals_use_real_first_embeddings() {
    for degree in [3, 4] {
        let expression = parse!(format!("(3+sqrt(2))^(1/{degree})"));
        let field = expression.as_view().embedding_field().unwrap();
        let value = expression.as_view().to_algebraic(&field).unwrap();
        let base = parse!("3+sqrt(2)").as_view().to_algebraic(&field).unwrap();
        assert!(field.is_positive_real(&value).unwrap());
        assert_eq!(field.pow(&value, degree), base);
    }
}

#[test]
fn quadratic_root_order_is_independent_of_leading_coefficient_sign() {
    for polynomial in ["x^2-2", "x^2+1"] {
        for scale in [-3, -1, 2] {
            for index in 0..2 {
                let root = Root::<Q>::from_atom(
                    parse!(format!("({scale})*({polynomial})")).as_view(),
                    index,
                )
                .unwrap();
                assert_eq!(
                    root.to_atom(),
                    parse!(format!("root({polynomial},{index})"))
                );
            }
        }
    }
}

#[test]
fn normalize_degree_twenty_extension_without_rediscovering_embeddings() {
    // Use a non-canonical presentation of Q(i) so that Root::simplify is
    // forced to collapse the degree-ten polynomial to degree twenty over Q.
    let gaussian = AlgebraicExtension::from_polynomial_with_embedding(
        parse!("u^2+1").to_polynomial(&Q, None),
        1,
    );
    assert_ne!(gaussian, AlgebraicExtension::complex(Q));

    let polynomial = parse!("x^10+(2+1i)*x^7-3").to_polynomial::<_, u16>(&gaussian, None);
    let simplified = Root::new(polynomial, 3)
        .unwrap()
        .simplify()
        .unwrap()
        .unwrap();

    assert_eq!(simplified.polynomial().degree(0), 20);
    assert_eq!(simplified.index(), 6);
}

#[test]
fn adjoin_and_convert() {
    let sqrt2 = AlgebraicExtension::from_polynomial_with_embedding(
        parse!("a^2-2").to_polynomial(&Q, None),
        1,
    );
    let sqrt3 = AlgebraicExtension::from_polynomial_with_embedding(
        parse!("b^2-3")
            .to_polynomial(&Q, None)
            .to_number_field(&sqrt2),
        1,
    );

    let (sqrt23, _, _) = sqrt2.adjoin_with_embedding(&sqrt3, Some(symbol!("gamma").into()));

    let poly = parse!("gamma").to_polynomial(&Q, None);
    let var = sqrt23.element_from_polynomial(poly);

    let var2 = sqrt23.mul(&var, &var);
    let e = sqrt23.element_to_atom(&var2);
    println!("{}", e);
    println!(
        "comparison: {}",
        (e - parse!("(sqrt(2) + sqrt(3))^2")).to_float(16)
    );
}

#[test]
fn adjoin_with_embedding() {
    for (sqrt2_embedding, sqrt3_embedding, expected_embedding) in
        [(0, 0, 0), (1, 0, 1), (0, 1, 2), (1, 1, 3)]
    {
        let sqrt2 = AlgebraicExtension::from_polynomial_with_embedding(
            parse!("a^2-2").to_polynomial(&Q, None),
            sqrt2_embedding,
        );
        let sqrt3 = AlgebraicExtension::from_polynomial_with_embedding(
            parse!("b^2-3")
                .to_polynomial(&Q, None)
                .to_number_field(&sqrt2),
            sqrt3_embedding,
        );

        let (sqrt23, r1, r2) = sqrt2.adjoin_with_embedding(&sqrt3, Some(symbol!("gamma").into()));

        assert_eq!(sqrt23.embedding.index(), Some(expected_embedding));
        assert_eq!(sqrt23.mul(&r1, &r1), sqrt23.nth(2.into()));
        assert_eq!(sqrt23.mul(&r2, &r2), sqrt23.nth(3.into()));
    }
}

#[test]
fn adjoin_with_all_embeddings_from_degree_one_extension() {
    let base = AlgebraicExtension::new(parse!("a-2").to_polynomial(&Q, None));
    let polynomial = parse!("b^3-3")
        .to_polynomial(&Q, None)
        .to_number_field(&base);
    let gamma = symbol!("gamma");
    let (extensions, old_generator, new_generator) =
        base.adjoin_with_all_embeddings(&polynomial, Some(gamma.into()));

    assert_eq!(extensions.len(), 3);
    for (embedding, extension) in extensions.iter().enumerate() {
        assert_eq!(extension.embedding().index(), Some(embedding));
        assert_eq!(
            extension.poly().get_vars_ref(),
            &[crate::poly::PolyVariable::from(gamma)]
        );
        assert_eq!(&old_generator, &extension.nth(2.into()));
        assert_eq!(extension.pow(&new_generator, 3), extension.nth(3.into()));
    }
}

#[test]
fn imaginary_unit_in_gaussian_embeddings() {
    for index in 0..=1 {
        let field = AlgebraicExtension::from_polynomial_with_embedding(
            parse!("a^2+1").to_polynomial(&Q, None),
            index,
        );
        let expected = if index == 1 {
            field.generator()
        } else {
            field.neg(&field.generator())
        };

        assert!(field.imaginary_unit.get().is_none());
        let image = field.imaginary_unit().unwrap();
        assert_eq!(image, expected);
        assert_eq!(field.mul(&image, &image), field.neg(&field.one()));
        assert_eq!(field.imaginary_unit.get(), Some(&image));
        assert_eq!(field.element_to_atom(&image), parse!("1𝑖"));

        let mut isolated = field.clone();
        isolated.set_embedding(AlgebraicEmbedding::Isolated(Arc::new(
            field.isolated_embedding().unwrap(),
        )));
        assert!(isolated.imaginary_unit.get().is_none());
        assert_eq!(isolated.imaginary_unit().unwrap(), image);
    }
}

#[test]
fn adjoin_with_complex_embedding() {
    for (sqrt2_embedding, i_embedding, expected_embedding) in
        [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)]
    {
        let sqrt2 = AlgebraicExtension::from_polynomial_with_embedding(
            parse!("a^2-2").to_polynomial(&Q, None),
            sqrt2_embedding,
        );
        let i = AlgebraicExtension::from_polynomial_with_embedding(
            parse!("b^2+1")
                .to_polynomial(&Q, None)
                .to_number_field(&sqrt2),
            i_embedding,
        );

        let (extension, r1, r2) = sqrt2.adjoin_with_embedding(&i, Some(symbol!("gamma").into()));

        assert_eq!(extension.embedding.index(), Some(expected_embedding));
        assert_eq!(extension.mul(&r1, &r1), extension.nth(2.into()));
        assert_eq!(extension.mul(&r2, &r2), extension.neg(&extension.one()));
        let imaginary_unit = if i_embedding == 1 {
            r2.clone()
        } else {
            extension.neg(&r2)
        };
        assert_eq!(extension.poly.degree(0), 4);
        assert_eq!(extension.imaginary_unit.get(), Some(&imaginary_unit));
        assert_eq!(extension.imaginary_unit().unwrap(), imaginary_unit);
    }
}

#[test]
fn algebraic_number_to_atom_complex() {
    let ring = AlgebraicExtension::complex(Q);

    let i = ring.generator();
    assert_eq!(ring.element_to_atom(&i), parse!("1𝑖"));

    let one_plus_i = ring.add(&ring.one(), &i);
    assert_eq!(ring.element_to_atom(&one_plus_i), parse!("1+1𝑖"));

    let ring = AlgebraicExtension::from_polynomial_with_embedding(
        parse!("a^2+1").to_polynomial(&Q, None),
        1,
    );
    let a = ring.element_from_polynomial(parse!("a").to_polynomial::<_, u16>(&Q, None));
    assert_eq!(ring.element_to_atom(&a), parse!("1𝑖"));
}

#[test]
fn algebraic_number_to_atom_binomial_root() {
    let ring = AlgebraicExtension::from_polynomial_with_embedding(
        parse!("a^3-2").to_polynomial(&Q, None),
        2,
    );

    let a_squared = ring.element_from_polynomial(parse!("a^2").to_polynomial::<_, u16>(&Q, None));
    assert_eq!(ring.element_to_atom(&a_squared), parse!("root(a^3-2,2)^2"));
}

#[test]
fn gcd_number_field() {
    let ring = parse!("a^3 + 3a^2 - 46*a + 1").to_polynomial(&Q, None);
    let ring = AlgebraicExtension::new(ring);

    let a = parse!("x^3-2x^2+(-2a^2+8a+2)x-a^2+11a-1")
        .to_polynomial::<_, u16>(&Q, None)
        .to_number_field(&ring);

    let b = parse!("x^3-2x^2-x+1")
        .to_polynomial(&Q, a.variables().clone())
        .to_number_field(&ring);

    let r = a.gcd(&b).from_number_field();

    let expected = parse!("-50/91+x-23/91*a-1/91*a^2").to_polynomial(&Q, a.variables().clone());
    assert_eq!(r, expected);
}

#[test]
fn galois() {
    for j in 1..10 {
        let field = AlgebraicExtension::galois_field(Z2, j, symbol!("v1").into());
        // the defining polynomial must not be a power, e.g. 1+t^2+t^8 = (1+t+t^4)^2
        let poly = field.poly();
        assert_eq!(poly.factor(), vec![(poly.clone(), 1)]);
    }

    for i in PrimeIteratorU64::new(2).take(20) {
        for j in 1..10 {
            let _ = AlgebraicExtension::galois_field(Zp::new(i as u32), j, symbol!("v1").into());
        }
    }
}

fn check_extension_sampling<F>(field: &F, size: usize)
where
    F: UniformlySampleableRing,
{
    use rand::{SeedableRng, rngs::StdRng};

    for (nonzero, expected_count) in [(false, size), (true, size - 1)] {
        let mut rng = StdRng::seed_from_u64(42);
        let mut seen = HashSet::new();
        for _ in 0..1024 {
            let sample = if nonzero {
                field.sample_uniform_nonzero(&mut rng)
            } else {
                field.sample_uniform(&mut rng)
            };
            if nonzero {
                assert!(!field.is_zero(&sample));
            }
            seen.insert(sample);
        }
        assert_eq!(seen.len(), expected_count);
    }
}

#[test]
fn extension_sampling_nonzero_covers_the_whole_extension() {
    // Over GF(2), requiring every coefficient to be nonzero would produce
    // only 1 + a. Both 1 and a must also be reachable.
    let binary = AlgebraicExtension::new(parse!("a^2+a+1").to_polynomial::<_, u16>(&Z2, None));
    check_extension_sampling(&binary, 4);
    let odd = AlgebraicExtension::new(parse!("a^2+1").to_polynomial::<_, u16>(&Zp::new(3), None));
    check_extension_sampling(&odd, 9);
    check_extension_sampling(&AlgebraicExtension::trivial(Z2), 2);
}

#[test]
fn extension_sampling_nonzero_covers_nested_extensions_and_quotients() {
    let base = AlgebraicExtension::new(parse!("a^2+a+1").to_polynomial::<_, u16>(&Z2, None));
    let mut polynomial =
        MultivariatePolynomial::new(&base, None, Arc::new(vec![PolyVariable::Temporary(1)]));
    polynomial.append_monomial(base.generator(), &[0]);
    polynomial.append_monomial(base.one(), &[1]);
    polynomial.append_monomial(base.one(), &[2]);

    // b^2 + b + a defines GF(16) over GF(4).
    check_extension_sampling(&AlgebraicExtension::new(polynomial.clone()), 16);
    check_extension_sampling(&AlgebraicQuotient::new(polynomial.clone()), 16);

    let quotient = AlgebraicQuotient::new(base.poly().clone());
    check_extension_sampling(&quotient, 4);
    let polynomial = polynomial.map_coeff(|c| c.clone(), quotient);
    check_extension_sampling(&AlgebraicExtension::new(polynomial), 16);
}

#[test]
fn extension_sampling_preserves_explicit_coefficient_ranges() {
    use rand::{SeedableRng, rngs::StdRng};
    let field = AlgebraicExtension::new(parse!("a^2+a+1").to_polynomial::<_, u16>(&Z2, None));
    let mut rng = StdRng::seed_from_u64(43);
    for _ in 0..10 {
        assert_eq!(
            field.sample(&mut rng, &AlgebraicSamplingPolicy::new((1..=1).into())),
            field.add(&field.one(), &field.generator()),
        );
        assert_eq!(
            field.sample_nonzero(&mut rng, &AlgebraicSamplingPolicy::new((1..=1).into())),
            field.add(&field.one(), &field.generator()),
        );
        assert!(
            field.is_zero(&field.sample(&mut rng, &AlgebraicSamplingPolicy::new((0..=0).into())))
        );
    }

    let rational = AlgebraicExtension::new(parse!("a^2-2").to_polynomial::<_, u16>(&Q, None));
    assert_eq!(
        rational.sample(
            &mut rng,
            &AlgebraicSamplingPolicy::new(Integer::from(2)..=Integer::from(2)),
        ),
        arith!(rational, 2 * (1 + rational.generator())),
    );
}

#[test]
fn extension_sampling_degree_bounds() {
    use rand::{SeedableRng, rngs::StdRng};
    let field = AlgebraicExtension::galois_field(Z2, 3, PolyVariable::Temporary(0));
    let quotient = AlgebraicQuotient::new(field.poly().clone());
    let mut rng = StdRng::seed_from_u64(44);
    let g = field.generator();

    for (bound, expected) in [
        (Some(0), field.one()),
        (Some(1), arith!(field, &1 + &g)),
        (Some(usize::MAX), arith!(field, 1 .+ g.clone() .+ &g ^ 2)),
        (None, arith!(field, 1 .+ g.clone() .+ &g ^ 2)),
    ] {
        let policy = AlgebraicSamplingPolicy {
            max_degree: bound,
            coefficient: (1..2).into(),
        };
        assert_eq!(field.sample(&mut rng, &policy), expected);
        assert_eq!(quotient.sample(&mut rng, &policy), expected);
    }

    let policy = field.sampling_policy(Some(0), field.poly.ring().uniform_sampling_policy());
    for _ in 0..32 {
        assert!(field.sample(&mut rng, &policy).poly().is_constant());
        assert!(field.is_one(&field.sample_nonzero(&mut rng, &policy)));
    }
}

#[test]
fn extension_sampling_nested_degree_bounds_are_local() {
    use rand::{SeedableRng, rngs::StdRng};
    let base = AlgebraicExtension::new(parse!("a^2+a+1").to_polynomial::<_, u16>(&Z2, None));
    let mut polynomial =
        MultivariatePolynomial::new(&base, None, Arc::new(vec![PolyVariable::Temporary(1)]));
    polynomial.append_monomial(base.generator(), &[0]);
    polynomial.append_monomial(base.one(), &[1]);
    polynomial.append_monomial(base.one(), &[2]);
    let field = AlgebraicExtension::new(polynomial);
    let mut rng = StdRng::seed_from_u64(45);
    let policy = AlgebraicSamplingPolicy {
        max_degree: Some(0),
        coefficient: AlgebraicSamplingPolicy::new((1..=1).into()),
    };
    assert_eq!(
        field.sample_nonzero(&mut rng, &policy),
        field.constant(base.add(&base.one(), &base.generator())),
    );
}

#[test]
fn extension_nth_preserves_integer_embedding() {
    let field = AlgebraicExtension::galois_field(Zp::new(3), 2, PolyVariable::Temporary(0));
    for n in [-10, -1, 0, 1, 2, 3, 4, 10] {
        assert_eq!(
            field.nth(n.into()),
            field.constant(field.poly.ring().nth(n.into()))
        );
        assert_eq!(
            field.nth((n + 1).into()),
            field.add(&field.nth(n.into()), &field.one())
        );
    }
}

/// Convert the owned coefficient and its view in an expression, which must give the same result.
fn convert_coefficient<R: ConvertToRing>(
    ring: &R,
    c: &Complex<Rational>,
) -> Result<R::Element, String> {
    let owned = ring.try_element_from_coefficient(c.clone().into());
    let atom = Atom::num(c.clone());
    let AtomView::Num(number) = atom.as_view() else {
        unreachable!()
    };
    let view = ring.try_element_from_coefficient_view(number.get_coeff_view());
    assert!(view == owned, "different conversions of {c}");
    owned
}

/// Check that the conversion of coefficients preserves sums and products.
fn check_coefficient_homomorphism<R: ConvertToRing>(ring: &R, values: &[Complex<Rational>]) {
    let convert = |c: &_| convert_coefficient(ring, c).unwrap();
    for a in values {
        for b in values {
            let (ra, rb) = (convert(a), convert(b));
            assert!(ring.add(&ra, &rb) == convert(&(a + b)), "({a}) + ({b})");
            assert!(ring.mul(&ra, &rb) == convert(&(a * b)), "({a}) * ({b})");
        }
    }
}

#[test]
fn finite_extension_coefficient_conversion_is_a_homomorphism() {
    let large: Integer = Integer::from(10).pow(40) + 3;
    let real: Vec<_> = [
        Rational::zero(),
        Rational::one(),
        (-1).into(),
        (5, 1).into(),
        (-26, 1).into(),
        (3, 4).into(),
        (-17, 6).into(),
        large.clone().into(),
        (-large.clone(), Integer::from(8)).into(),
    ]
    .into_iter()
    .map(|r: Rational| Complex::new(r, Rational::zero()))
    .collect();

    for degree in [1, 2, 3] {
        let x = PolyVariable::Temporary(0);
        let field = AlgebraicExtension::galois_field(Zp::new(5), degree, x);
        check_coefficient_homomorphism(&field, &real);
        // `n * 1` agrees with the conversion of `n`
        for n in -30..30 {
            assert_eq!(field.element_from_integer(n.into()), field.nth(n.into()));
        }
    }

    // the generator of x^2+1 is the image of the imaginary unit
    let complex: Vec<_> = real
        .iter()
        .zip(real.iter().rev())
        .map(|(re, im)| Complex::new(re.re.clone(), im.re.clone()))
        .chain(real.iter().cloned())
        .chain([Complex::new_i()])
        .collect();
    let field = AlgebraicExtension::complex(Zp::new(7));
    check_coefficient_homomorphism(&field, &complex);
    assert_eq!(
        convert_coefficient(&field, &Complex::new_i()),
        Ok(field.generator())
    );
    let field = AlgebraicExtension::complex(Zp64::new((1 << 61) - 1));
    check_coefficient_homomorphism(&field, &complex);
    let i = convert_coefficient(&field, &Complex::new_i()).unwrap();
    assert_eq!(field.mul(&i, &i), field.neg(&field.one()));
}

#[test]
fn finite_extension_rejects_coefficients_without_an_image() {
    let gaussian = AlgebraicExtension::complex(Zp::new(7));
    for (re, im) in [((1, 7), (0, 1)), ((1, 7), (1, 2)), ((1, 2), (3, 14))] {
        let c = Complex::new(re.into(), im.into());
        assert!(convert_coefficient(&gaussian, &c).is_err(), "{c}");
    }

    // irreducible mod 5, but the generators are not imaginary units
    for polynomial in ["x^2+2", "x^2+x+1"] {
        let field = AlgebraicExtension::new(parse!(polynomial).to_polynomial(&Zp::new(5), None));
        assert!(convert_coefficient(&field, &Complex::new_i()).is_err());
    }
}

#[test]
fn finite_extension_integer_encoding_round_trips() {
    let field = AlgebraicExtension::galois_field(Zp::new(5), 2, PolyVariable::Temporary(0));
    let mut elements = HashSet::new();
    for n in 0..25 {
        let element = field.decode_integer(&n.into());
        assert_eq!(field.to_integer(&element), n);
        assert_eq!(
            field.decode_integer(&field.to_symmetric_integer(&element)),
            element
        );
        elements.insert(element);
    }
    assert_eq!(elements.len(), 25);
}

#[test]
fn extension_sampling_nonzero_through_a_fraction_field() {
    use crate::domains::rational::FractionField;
    let base = FractionField::new(Z2);
    let polynomial = parse!("a^2+a+1")
        .to_polynomial::<_, u16>(&Z2, None)
        .map_coeff(|c| base.to_element_numerator(*c), base.clone());
    check_extension_sampling(&AlgebraicExtension::new(polynomial), 4);
}

#[test]
fn norm() {
    let a = parse!("z^4+z^3+(2+a-a^2)z^2+(1+a^2-2a^3)z-2").to_polynomial::<_, u8>(&Q, None);
    let f = parse!("a^4-3").to_polynomial::<_, u16>(&Q, None);
    let f = AlgebraicExtension::new(f);
    let norm = a.to_number_field(&f).norm();

    let res = parse!("16-32*z-64*z^2-64*z^3-52*z^4-40*z^5-132*z^6-24*z^7-50*z^8+120*z^9+66*z^10+92*z^11+47*z^12+32*z^13+14*z^14+4*z^15+z^16")
    .to_polynomial::<_, u8>(&Q, a.variables().clone());

    assert_eq!(norm, res);
}

/// Res(g, m) differs from the norm by (-1)^(deg g deg m), which is -1 here.
#[test]
fn norm_with_odd_degrees() {
    let a = parse!("z^2-a").to_polynomial::<_, u8>(&Q, None);
    let f = parse!("a^3-2").to_polynomial::<_, u16>(&Q, None);
    let f = AlgebraicExtension::new(f);
    let norm = a.to_number_field(&f).norm();

    let res = parse!("z^6-2").to_polynomial::<_, u8>(&Q, a.variables().clone());
    assert_eq!(norm, res);
}

#[test]
fn extend() {
    let a = parse!("x^2-2").to_polynomial(&Q, None);
    let ae = AlgebraicExtension::new(a);

    let b = parse!("y^2-3").to_polynomial(&Q, None).to_number_field(&ae);

    let (c, rep1, rep2) = ae.adjoin(&b, None);

    let rf = parse!("1-10*y^2+y^4").to_polynomial(&Q, None);

    assert_eq!(c.poly.as_ref(), &rf);

    let r1 = parse!("-9/2y+1/2y^3").to_polynomial::<_, u16>(&Q, None);
    assert_eq!(rep1.poly, r1);

    let r2 = parse!("11/2*y-1/2*y^3").to_polynomial::<_, u16>(&Q, None);
    assert_eq!(rep2.poly, r2);
}

#[test]
fn simplify() {
    let poly =
        AlgebraicExtension::new(parse!("13-16v1+28v1^2+2v1^3+11v1^4+v1^6").to_polynomial(&Q, None));

    let a = poly.element_from_polynomial(
        parse!("-295/1882 -2693/1882v1 -237/1882v1^2 -385/941v1^3 -9/1882v1^4  -33/941v1^5")
            .to_polynomial::<_, u16>(&Q, None),
    );

    let r = poly.simplify(&a);
    let res = parse!("1+v1+v1^2").to_polynomial(&Q, None);
    assert_eq!(*r.poly, res);
}

#[test]
fn simplify_preserves_the_selected_embedding() {
    for (source_embedding, expected_embedding) in [(0, 1), (1, 1), (2, 0), (3, 0)] {
        let field = AlgebraicExtension::from_polynomial_with_embedding(
            parse!("x^4-2").to_polynomial(&Q, None),
            source_embedding,
        );
        let generator = field.generator();
        let squared = field.mul(&generator, &generator);
        let simplified = field.simplify(&squared);

        assert_eq!(simplified.poly(), &parse!("x^2-2").to_polynomial(&Q, None));
        assert_eq!(simplified.embedding().index(), Some(expected_embedding));
    }
}

#[test]
fn certified_ball_determines_real_sign() {
    let field = AlgebraicExtension::from_polynomial_with_embedding(
        parse!("x^2-2").to_polynomial(&Q, None),
        1,
    );
    let generator = field.generator();
    let negative_generator = field.neg(&generator);

    assert_eq!(field.is_positive_real(&generator), Ok(true));
    assert_eq!(field.is_positive_real(&negative_generator), Ok(false));
    assert_eq!(field.has_positive_real_part(&generator), Ok(true));
    assert_eq!(field.try_sign(&generator), Ok(Ordering::Greater));
    assert_eq!(
        field.try_cmp(&negative_generator, &generator),
        Ok(Ordering::Less)
    );

    let complex = AlgebraicExtension::complex(Q);
    assert!(complex.try_sign(&complex.generator()).is_err());
    assert!(
        complex
            .try_cmp(&complex.generator(), &complex.generator())
            .is_err()
    );
}

#[test]
fn try_div() {
    let extension = AlgebraicExtension::new(parse!("v1^3-2v1+3").to_polynomial(&Z, None));

    let f1 = extension.element_from_polynomial(parse!("v1^2-2").to_polynomial(&Z, None));
    let f2 = extension.element_from_polynomial(parse!("v1-5").to_polynomial(&Z, None));
    let prod = extension.mul(&f1, &f2);

    assert_eq!(extension.try_div(&prod, &f2).unwrap(), f1);
    assert_eq!(extension.try_div(&prod, &f1).unwrap(), f2);
    assert!(extension.try_div(&f2, &f1).is_none());
}

#[test]
fn univariate_divisibility_clears_number_field_denominators() {
    let field = AlgebraicExtension::new(parse!("a^3+a/2-2").to_polynomial(&Q, None));
    let factor_1 = parse!("x^2+a*x+1")
        .to_polynomial::<_, u16>(&Q, None)
        .to_number_field(&field);
    let factor_2 = parse!("2*x+a/3")
        .to_polynomial::<_, u16>(&Q, Some(factor_1.variables().clone()))
        .to_number_field(&field);
    let not_a_factor = parse!("x+a+1")
        .to_polynomial::<_, u16>(&Q, Some(factor_1.variables().clone()))
        .to_number_field(&field);
    let product = &factor_1 * &factor_2;

    assert!(<AlgebraicExtension<Q> as crate::poly::gcd::PolynomialGCD<
        u16,
    >>::divides_exact(&product, &factor_1));
    assert!(<AlgebraicExtension<Q> as crate::poly::gcd::PolynomialGCD<
        u16,
    >>::divides_exact(&product, &factor_2));
    assert!(
        !<AlgebraicExtension<Q> as crate::poly::gcd::PolynomialGCD<u16>>::divides_exact(
            &product,
            &not_a_factor,
        )
    );
}

#[test]
fn polynomial_power_variable_print() {
    let reciprocal = MultivariatePolynomial::<_, u16>::new(
        &Q,
        None,
        Arc::new(vec![PolyVariable::Power(parse!("x^-1"))]),
    )
    .monomial(1.into(), vec![1]);
    assert_eq!(reciprocal.to_string(), "1/x");

    let radical = parse!("sqrt(2)");
    let mut modulus = MultivariatePolynomial::<_, u16>::new(
        &Q,
        None,
        Arc::new(vec![PolyVariable::Power(radical)]),
    );
    let linear = modulus.monomial(1.into(), vec![1]);
    assert_eq!(linear.to_string(), "2^(1/2)");
    let mixed = &linear + &modulus.monomial(1.into(), vec![2]);
    let mixed_text = mixed.to_string();
    assert!(mixed_text.contains("(2^(1/2))^2"), "{mixed_text}");
    assert!(
        mixed_text.contains("2^(1/2)+") || mixed_text.ends_with("+2^(1/2)"),
        "{mixed_text}"
    );
    modulus.append_monomial((-2).into(), &[0]);
    modulus.append_monomial(1.into(), &[2]);
    let field = AlgebraicExtension::new(modulus);
    let text = field.to_string();
    assert!(text.contains("(2^(1/2))^2"), "{text}");
}

#[test]
fn select_close_conjugates_by_refining_the_embedding() {
    // At 32 and 64 bits the enclosures of 2^80 ± sqrt(2) overlap.
    let field = AlgebraicExtension::from_polynomial_with_embedding(
        parse!("t^2-2").to_polynomial(&Q, None),
        1,
    );
    let polynomial = parse!("(x-2^80)^2-2").to_polynomial(&Q, None);
    let shift = field.nth(Integer::from(2).pow(80));
    for (index, offset) in [field.neg(&field.generator()), field.generator()]
        .into_iter()
        .enumerate()
    {
        let root = field.embedded_rational_root(&polynomial, index).unwrap();
        assert_eq!(field.sub(&root, &shift), offset);
    }
}

#[test]
fn adjoin_selects_the_factor_containing_the_requested_root() {
    // The four cubic factors correspond to the four sign choices in
    // 1 ± sqrt(2) ± sqrt(3). The last real root has both signs positive.
    let generators = [
        Atom::i(),
        crate::parse!("sqrt(2)"),
        crate::parse!("sqrt(3)"),
        crate::parse!("root((x^3-1)^4-10*(x^3-1)^2+1,3)"),
    ];
    let context = AlgebraicContext::from_generators(&generators).unwrap();
    let field = context.field();
    let [_, a, b, root] = generators.each_ref().map(|g| context.image(g).unwrap());
    assert_eq!(
        field.pow(root, 3),
        field.add(&field.one(), &field.add(a, b))
    );
    assert!(field.is_positive_real(root).unwrap());
}

/// A root of `t^6-2` adjoined to Q(2^(1/3)) gives a field whose minimal
/// polynomial comes from a norm with odd degrees in both variables.
#[test]
fn adjoined_fields_have_monic_minimal_polynomials() {
    let generators = [crate::parse!("2^(1/3)"), crate::parse!("root(t^6-2,1)")];
    let mut context = AlgebraicContext::from_generators(&generators).unwrap();
    assert_eq!(context.field().poly().lcoeff(), Rational::one());

    for generator in &generators {
        let image = context.convert_atom(generator.as_view()).unwrap();
        let power = generator.pow(6);
        let expected = context.convert_atom(power.as_view()).unwrap();
        let field = context.field();
        assert_eq!(field.pow(&image, 6), expected, "{generator}");
    }

    // Cube roots of different rationals, and roots of polynomials that are
    // not monic.
    for zero in [
        "6^(1/3) - 2^(1/3)*3^(1/3)",
        "(-6)^(1/3) - 2^(1/3)*(-3)^(1/3)",
        "(root(-x^3+x+1,1)*x + root(x^3-x-1,2)*y)*(root(-x^3+x+1,1)*x - root(x^3-x-1,2)*y) \
         - root(-x^3+x+1,1)^2*x^2 + root(x^3-x-1,2)^2*y^2",
    ] {
        let (context, rational) = crate::parse!(zero)
            .to_rational_polynomial_in_algebraic_extension::<u16>(None, &[])
            .unwrap();
        assert_eq!(context.field().poly().lcoeff(), Rational::one(), "{zero}");
        assert!(rational.is_zero(), "{zero}");
    }
}

#[test]
fn context_normalizes_non_monic_root_polynomials() {
    let mut context = AlgebraicContext::new(AlgebraicExtension::trivial(Q));
    let polynomial = parse!("2*y^2-1")
        .to_polynomial(&Q, None)
        .to_number_field(context.field());
    let root = context.adjoin_root(polynomial, 1).unwrap();
    let field = context.field();
    let image = context.image(&root).unwrap();
    assert_eq!(field.poly().lcoeff(), Rational::one());
    assert_eq!(field.pow(image, 2), field.constant(Rational::from((1, 2))));
    assert!(field.is_positive_real(image).unwrap());
}

/// Fields of degree 16 must be built without factoring over the final field,
/// which used to take from seconds to minutes.
#[test]
fn degree_sixteen_fields_keep_generator_images() {
    for generators in [
        ["2^(1/2)", "3^(1/2)", "5^(1/2)", "7^(1/2)"],
        ["1i", "2^(1/2)", "3^(1/2)", "5^(1/2)"],
    ] {
        let generators = generators.map(|generator| crate::parse!(generator));
        let mut context = AlgebraicContext::from_generators(&generators).unwrap();
        assert_eq!(context.field().poly().degree(0), 16);
        for generator in &generators {
            let image = context.convert_atom(generator.as_view()).unwrap();
            let square = generator.pow(2);
            let expected = context.convert_atom(square.as_view()).unwrap();
            let field = context.field();
            assert_eq!(field.mul(&image, &image), expected, "{generator}");
        }
    }

    let identity = crate::parse!(
        "(2^(1/2)+3^(1/2))*(5^(1/2)+7^(1/2)) - 10^(1/2) - 14^(1/2) - 15^(1/2) - 21^(1/2)"
    );
    let (context, rational) = identity
        .to_rational_polynomial_in_algebraic_extension::<u16>(None, &[])
        .unwrap();
    assert_eq!(context.field().poly().degree(0), 16);
    assert!(rational.is_zero());
    // The exact zero test writes coefficients in the primitive element and
    // converts them back.
    assert_eq!(identity.check_zero(), crate::id::ConditionResult::True);
}

#[test]
fn roots_of_the_defining_polynomial_map_to_conjugates() {
    let generators = [crate::parse!("2^(1/2)"), crate::parse!("3^(1/2)")];
    let mut context = AlgebraicContext::from_generators(&generators).unwrap();
    let field = context.field().clone();
    let selected = field.element_to_atom(&field.generator());
    assert_eq!(
        context.convert_atom(selected.as_view()).unwrap(),
        field.generator()
    );

    // Every root of the defining polynomial, including the conjugates of the
    // generator, has the value of the root with that index.
    let polynomial = crate::parse!("x^4-10*x^2+1");
    for index in 0..4 {
        let root = polynomial.root(index);
        let image = context.convert_atom(root.as_view()).unwrap();
        let value = field.element_to_atom(&image);
        let difference = (value - root).expand();
        assert_eq!(
            difference.check_zero(),
            crate::id::ConditionResult::True,
            "root {index}"
        );
    }
}

/// The selected root of the field's own minimal polynomial is the generator,
/// also inside a radical. Factoring that polynomial over the field instead
/// took minutes for degree 16.
#[test]
fn radicals_of_the_selected_root_use_the_generator() {
    let generators = [
        crate::parse!("2^(1/2)"),
        crate::parse!("3^(1/2)"),
        crate::parse!("5^(1/2)"),
        crate::parse!("7^(1/2)"),
    ];
    let mut context = AlgebraicContext::from_generators(&generators).unwrap();
    let field = context.field().clone();
    let selected = field.element_to_atom(&field.generator());

    // Coefficient conversion can write -α as the first root of the
    // same degree-16 polynomial, even when α is the last root.
    let negative = field.element_to_atom_simplified(&field.neg(&field.generator()));
    assert_eq!(
        context.convert_atom(negative.as_view()).unwrap(),
        field.neg(&field.generator())
    );

    let radical = crate::parse!(&format!("({selected}^2)^(1/2)"));
    let image = context.convert_atom(radical.as_view()).unwrap();
    assert_eq!(context.field(), &field);
    assert_eq!(field.mul(&image, &image), field.pow(&field.generator(), 2));
    assert!(field.is_positive_real(&image).unwrap());
}

#[test]
fn reciprocal_radicals_keep_the_principal_root_image() {
    for (inverse, root) in [
        (parse!("1/sqrt(2)"), parse!("sqrt(2)")),
        (parse!("3^(-1/3)"), parse!("3^(1/3)")),
    ] {
        let context = AlgebraicContext::from_atom(inverse.as_view()).unwrap();
        let field = context.field();
        assert_eq!(context.image(&root), Some(&field.generator()));
        assert_eq!(
            field.mul(
                context.image(&inverse).unwrap(),
                context.image(&root).unwrap()
            ),
            field.one()
        );
    }
}

#[test]
fn integer_powers_use_cached_images() {
    let base = parse!("1+sqrt(2)+sqrt(3)");
    let mut context = AlgebraicContext::from_atom(base.as_view()).unwrap();
    let field = context.field().clone();
    let cube = field.pow(context.image(&base).unwrap(), 3);
    for (power, expected) in [(base.pow(-3), field.inv(&cube)), (base.pow(3), cube)] {
        assert_eq!(context.convert_atom(power.as_view()).unwrap(), expected);
        assert_eq!(context.field(), &field);
    }

    let zero_base = crate::parse!("(2^(1/2)*3^(1/2)-6^(1/2))^-1");
    assert!(
        zero_base
            .to_rational_polynomial_in_algebraic_extension::<u16>(None, &[])
            .is_err()
    );
}

#[test]
fn rational_radical_preserves_the_coefficient_field() {
    let generators = [Atom::i(), parse!("sqrt(2)")];
    let (before, expected) = parse!("2*x")
        .to_rational_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &generators)
        .unwrap();
    let (after, actual) = parse!("sqrt(4*(sqrt(2)+1)*(sqrt(2)-1))*x")
        .to_rational_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &generators)
        .unwrap();
    assert_eq!(before.field(), after.field());
    assert_eq!(expected, actual);
}

#[test]
fn nested_real_radical_over_complex_field() {
    let generators = [Atom::i(), parse!("sqrt(2)"), parse!("sqrt(3)")];
    let mut context = AlgebraicContext::from_generators(&generators).unwrap();
    let radical = parse!("(1+sqrt(2)+sqrt(3))^(1/3)");
    let image = context.convert_atom(radical.as_view()).unwrap();
    let base = context.image(&parse!("1+sqrt(2)+sqrt(3)")).unwrap();
    let field = context.field();
    assert_eq!(field.poly().degree(0), 24);
    assert_eq!(&field.pow(&image, 3), base);
    assert!(field.is_positive_real(&image).unwrap());
}

#[test]
fn rational_conversion_adjoins_generators() {
    let sqrt_3 = crate::parse!("sqrt(3)");
    let (context, rational) = crate::parse!("(x^2-3)/(x-1)")
        .to_rational_polynomial_in_algebraic_extension::<u16>(
            symbol!("x"),
            std::slice::from_ref(&sqrt_3),
        )
        .unwrap();
    let sqrt_3 = context.image(&sqrt_3).unwrap();
    assert_eq!(
        context.field().pow(sqrt_3, 2),
        context.field().nth(3.into())
    );
    assert_eq!(rational.numerator.factor().len(), 2);
}

/// The same rational function, written with different radicals. Without
/// generators, the forms get fields with different primitive elements.
const SAME_FUNCTION_WITH_DIFFERENT_RADICALS: [&str; 4] = [
    "((sqrt(2)+sqrt(3))*x+sqrt(6)*y)/(x+sqrt(2)*y)",
    "((sqrt(2)+sqrt(3))*x+sqrt(2)*sqrt(3)*y)/(x+sqrt(2)*y)",
    "((sqrt(2)+sqrt(6)*sqrt(2)/2)*x+sqrt(6)*y)/(x+sqrt(2)*y)",
    "((sqrt(3)+sqrt(6)*sqrt(3)/3)*x+sqrt(6)*y)/(x+sqrt(6)*sqrt(3)/3*y)",
];

#[test]
fn generators_are_adjoined_before_the_algebraic_numbers_of_the_expression() {
    let generators = [crate::parse!("sqrt(2)"), crate::parse!("sqrt(3)")];
    let reference = AlgebraicContext::from_generators(&generators).unwrap();

    let mut converted = vec![];
    for form in SAME_FUNCTION_WITH_DIFFERENT_RADICALS {
        let (context, rational) = crate::parse!(form)
            .to_rational_polynomial_in_algebraic_extension::<u16>(
                [symbol!("x"), symbol!("y")],
                &generators,
            )
            .unwrap();
        assert_eq!(context.field(), reference.field(), "{form}");
        converted.push(rational);
    }
    assert!(converted.windows(2).all(|pair| pair[0] == pair[1]));

    let mut converted = vec![];
    for form in ["sqrt(6)*x+sqrt(2)", "sqrt(2)*sqrt(3)*x+sqrt(2)"] {
        let (context, polynomial) = crate::parse!(form)
            .to_polynomial_in_algebraic_extension::<u16>(symbol!("x"), &generators)
            .unwrap();
        assert_eq!(context.field(), reference.field(), "{form}");
        converted.push(polynomial);
    }
    assert_eq!(converted[0], converted[1]);
}

#[test]
fn rational_polynomial_expression_does_not_depend_on_the_field() {
    let generator_sets = [
        vec![],
        vec![crate::parse!("sqrt(2)"), crate::parse!("sqrt(3)")],
        vec![
            Atom::i(),
            crate::parse!("sqrt(6)"),
            crate::parse!("sqrt(2)"),
        ],
    ];

    let mut expressions = vec![];
    for form in SAME_FUNCTION_WITH_DIFFERENT_RADICALS {
        for generators in &generator_sets {
            let (_, rational) = crate::parse!(form)
                .to_rational_polynomial_in_algebraic_extension::<u16>(
                    [symbol!("x"), symbol!("y")],
                    generators,
                )
                .unwrap();
            expressions.push(rational.to_expression());
        }
    }
    assert!(
        expressions.windows(2).all(|pair| pair[0] == pair[1]),
        "{expressions:?}"
    );
}

#[test]
fn multi_radical_rational_functions() {
    // The examples of symbolica-dev/symbolica#198.
    for zero in [
        "(1/2)^(1/2) - 2^(-1/2)",
        "1/(1+2^(1/2)+3^(1/2)) - (2+2^(1/2)-6^(1/2))/4",
        "1/(1i+2^(1/2)) - (2^(1/2)-1i)/3",
    ] {
        let (_, rational) = crate::parse!(zero)
            .to_rational_polynomial_in_algebraic_extension::<u16>(None, &[])
            .unwrap();
        assert!(rational.is_zero(), "{zero}");
    }

    let (_, ratio) = crate::parse!("(2^(1/2)*x+2*y)/(x+2^(1/2)*y)")
        .to_rational_polynomial_in_algebraic_extension::<u16>(None, &[])
        .unwrap();
    assert_eq!(ratio.to_expression(), crate::parse!("2^(1/2)"));
}

/// The generators are adjoined before the expression is read. A positive
/// radical must also be found when `x^d - base` splits over their field
/// without a linear factor, or when their field has no real embedding.
#[test]
fn positive_radicals_after_generators() {
    for (generators, expression) in [
        (vec!["2^(1/2)"], "x-2^(1/4)"),
        (vec!["2^(1/3)"], "x-2^(1/6)"),
        (vec!["2^(1/2)", "3^(1/2)"], "x-6^(1/4)"),
        (vec!["root(t^3-2,2)"], "x-2^(1/3)"),
        (vec!["1i", "2^(1/2)"], "x-2^(1/4)"),
    ] {
        let generators = generators
            .into_iter()
            .map(|generator| crate::parse!(generator))
            .collect::<Vec<_>>();
        let expression = crate::parse!(expression);

        assert!(
            expression
                .to_polynomial_in_algebraic_extension::<u16>(None, &generators)
                .is_ok(),
            "{expression}"
        );
        assert_eq!(
            expression.factor_in_extension(&generators).unwrap(),
            expression
        );
        let (_, rational) = expression
            .to_rational_polynomial_in_algebraic_extension::<u16>(None, &generators)
            .unwrap();
        let difference = (rational.to_expression() - &expression).expand();
        assert_eq!(
            difference.check_zero(),
            crate::id::ConditionResult::True,
            "{expression}"
        );
    }

    for generators in [["2^(1/2)", "2^(1/4)"], ["root(t^3-2,2)", "2^(1/3)"]] {
        let generators = generators.map(|generator| crate::parse!(generator));
        assert!(AlgebraicContext::from_generators(&generators).is_ok());
    }
}

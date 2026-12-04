//! Reconstruct one unknown of a linear system whose entries depend on the
//! parameters `x` and `y`, using only numerical solves modulo primes, and
//! compare it with the symbolic solution. Then reconstruct it again with the
//! determinant of the system as a denominator hint, which saves probes.
use std::sync::Arc;

use symbolica::{
    domains::finite_field::ToFiniteField, poly::reconstruction::Reconstructor, prelude::*,
};

fn main() {
    // The system A u = b in the unknowns u = (u_0, u_1, u_2).
    let a = [
        ["x + 2", "y", "987654321/1000003"],
        ["x*y - 1", "x + y", "2"],
        ["1", "y^2 - x", "x - 123456789/2"],
    ];
    let b = ["1", "x", "y + 1"];
    let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);

    let to_poly =
        |s: &&str| -> MultivariatePolynomial<Q, u16> { parse!(s).to_polynomial(&Q, vars.clone()) };
    let a_poly: Vec<_> = a.iter().flatten().map(to_poly).collect();
    let b_poly: Vec<_> = b.iter().map(to_poly).collect();

    // The oracle: evaluate the entries at the point modulo the prime of `field`
    // and solve the numerical system. A singular system has no value there.
    let oracle = |field: &Zp64, point: &[FiniteFieldElement<u64>]| {
        let eval = |p: &MultivariatePolynomial<Q, u16>| {
            p.map_coeff(|c| c.to_finite_field(field), field.clone())
                .replace_all(point)
        };
        let m = Matrix::from_linear(a_poly.iter().map(eval).collect(), 3, 3, field.clone()).ok()?;
        let rhs = Matrix::new_vec(b_poly.iter().map(eval).collect(), field.clone());
        m.solve(&rhs).ok().map(|u| u[(0, 0)])
    };

    // Over Q: the ring `Z` asks for a rational function with integer numerator
    // and denominator, so the annotation of `u0` need not name it.
    // `RationalPolynomial::reconstruct` does the same without the statistics.
    let mut reconstructor = Reconstructor::new(&Z, vars.clone());
    let u0: RationalPolynomial<_, u16> = reconstructor
        .reconstruct(oracle)
        .expect("reconstruction failed");
    println!("u_0 = {u0}");
    let stats = reconstructor.stats();
    println!("{} probes in {} primes", stats.probes, stats.primes);

    // The same unknown from a symbolic solve over the rational functions in x, y.
    let to_rat = |s: &&str| -> RationalPolynomial<IntegerRing, u16> {
        parse!(s).to_rational_polynomial(&Q, &Z, Some(vars.clone()))
    };
    let a_rat: Vec<_> = a.iter().flatten().map(to_rat).collect();
    let b_rat: Vec<_> = b.iter().map(to_rat).collect();
    let field = RationalPolynomialField::from_poly(&b_rat[0].numerator);
    let m = Matrix::from_linear(a_rat, 3, 3, field.clone()).unwrap();
    let u = m.solve(&Matrix::new_vec(b_rat, field)).unwrap();
    assert_eq!(u0, u[(0, 0)]);
    println!("The reconstruction agrees with the symbolic solution.");

    // By Cramer's rule, the denominator of every unknown divides the
    // determinant of the system, a cheap polynomial computation. Its numerator,
    // with integer coefficients, is a denominator hint.
    let det = m.det().unwrap();
    let mut hinted = RationalPolynomial::<_, u16>::reconstructor(&Z, vars.clone())
        .denominator_hint(det.numerator, 1);
    let u0_hinted = hinted.reconstruct(oracle).expect("reconstruction failed");
    assert_eq!(u0_hinted, u0);
    let stats = hinted.stats();
    println!(
        "With the determinant as a hint: {} probes in {} primes",
        stats.probes, stats.primes
    );
}

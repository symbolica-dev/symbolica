//! Reconstruct one unknown of a linear system whose entries depend on the
//! parameters `x` and `y`, using only numerical solves modulo primes, and
//! compare it with the symbolic solution. Then reconstruct it again with the
//! determinant of the system as a denominator hint, which saves probes, and
//! finally all unknowns at once from the same solves, also on several cores
//! and with a black box that solves a whole batch of points per call.
use std::sync::Arc;

use symbolica::{
    domains::finite_field::ToFiniteField,
    poly::reconstruction::{BlackBox, Reconstructor},
    prelude::*,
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

    // Evaluate the entries at the point modulo the prime of `field` and solve
    // the numerical system. A singular system has no solution there.
    let solve = |field: &Zp64, point: &[FiniteFieldElement<u64>]| {
        let eval = |p: &MultivariatePolynomial<Q, u16>| {
            p.map_coeff(|c| c.to_finite_field(field), field.clone())
                .replace_all(point)
        };
        let m = Matrix::from_linear(a_poly.iter().map(eval).collect(), 3, 3, field.clone()).ok()?;
        let rhs = Matrix::new_vec(b_poly.iter().map(eval).collect(), field.clone());
        m.solve(&rhs).ok()
    };
    // The oracle of the first unknown.
    let oracle =
        |field: &Zp64, point: &[FiniteFieldElement<u64>]| solve(field, point).map(|u| u[(0, 0)]);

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
    let hinted = RationalPolynomial::<_, u16>::reconstructor(&Z, vars.clone())
        .denominator_hint(det.numerator, 1);
    let mut first = hinted.clone();
    let u0_hinted = first.reconstruct(oracle).expect("reconstruction failed");
    assert_eq!(u0_hinted, u0);
    let stats = first.stats();
    println!(
        "With the determinant as a hint: {} probes in {} primes",
        stats.probes, stats.primes
    );

    // All unknowns from one solve per point: the oracle returns the whole
    // solution, and the unknowns share the points at which it is evaluated.
    let solution = |field: &Zp64, point: &[FiniteFieldElement<u64>]| {
        solve(field, point).map(|u| (0..3).map(|i| Some(u[(i, 0)])).collect::<Vec<_>>())
    };
    let mut all = hinted.clone();
    let unknowns = all
        .reconstruct_multiple(solution)
        .expect("reconstruction failed");
    for (i, unknown) in (0..3).zip(&unknowns) {
        assert_eq!(unknown.as_ref(), Ok(&u[(i, 0)]));
    }
    let alone: usize = all.output_stats().iter().map(|s| s.probes).sum();
    println!(
        "All three unknowns: {} probes, where separate calls would take {alone}",
        all.stats().probes
    );

    // The same on four threads, each with a clone of the oracle (one thread
    // without a license that allows more), and with a black box that solves
    // a whole batch of points per call, as a pool of processes or a GPU
    // would. Both use the same points for every unknown.
    let mut threads = hinted.clone().cores(4);
    let on_threads = threads
        .reconstruct_multiple(solution)
        .expect("reconstruction failed");
    assert_eq!(on_threads, unknowns);
    assert_eq!(threads.output_stats(), all.output_stats());
    let mut batches = hinted;
    let in_batches = batches
        .reconstruct_multiple(BlackBox::batched(|batch| {
            batch
                .points()
                .map(|point| solution(batch.field(), point))
                .collect()
        }))
        .expect("reconstruction failed");
    assert_eq!(in_batches, unknowns);
    assert_eq!(batches.output_stats(), all.output_stats());
    println!(
        "In batches: {} points in {} calls of the black box",
        batches.stats().probes,
        batches.stats().batches
    );
}

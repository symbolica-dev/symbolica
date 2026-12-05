//! Evaluation in the lane rings `Zp64x4` and `Zp64x8` agrees lane by lane with `Zp64`.

use rand::{Rng, SeedableRng, rngs::StdRng};
use symbolica::{
    atom::{Atom, AtomCore},
    coefficient::{Coefficient, CoefficientView, ConvertToRing},
    domains::{
        Ring,
        finite_field::{
            FiniteFieldCore, FiniteFieldElement, Zp64, Zp64LaneElement, Zp64Lanes, Zp64x4, Zp64x8,
        },
        float::Complex,
        integer::Integer,
        rational::Rational,
    },
    evaluate::ExpressionEvaluator,
    parse,
};

const PRIMES: [u64; 4] = [
    4611686018427388039,
    9223372036854775783,
    18336275865588989953,
    18446744073709551557,
];

/// Two outputs with rational coefficients, inverses and negative powers.
fn evaluator() -> ExpressionEvaluator<Complex<Rational>> {
    let params = [parse!("x"), parse!("y"), parse!("z")];
    let exprs = [
        parse!("3/7*x*y^3/(y + 2/5) - (x+1)^-2*(z-x) + 11/13*x^5*z^-1 - 5 + (x*y*z)^2/(1+x+y+z)"),
        parse!("(x - 2/3*y)^-3 + 17/19*z^4 - 1/(x*y + z) + (x + y + z)^7"),
    ];
    Atom::evaluator_multiple(&exprs, &params).build().unwrap()
}

/// Evaluate `N` random points at once and compare every lane with a `Zp64` evaluation of
/// that point.
fn check_lanes<const N: usize>(base: &ExpressionEvaluator<Complex<Rational>>, p: u64) {
    let field = Zp64::new(p);
    let lanes = Zp64Lanes::<N>::from_field(field.clone());
    let mut scalar = base.clone().map_to_ring(&field).unwrap();
    let mut vector = base.clone().map_to_ring(&lanes).unwrap();
    let mut rng = StdRng::seed_from_u64(p ^ N as u64);

    for _ in 0..20 {
        let points: [[FiniteFieldElement<u64>; 3]; N] = std::array::from_fn(|_| {
            std::array::from_fn(|_| field.to_element(rng.random_range(0..p)))
        });
        let params: Vec<Zp64LaneElement<N>> = (0..3)
            .map(|j| Zp64LaneElement::from_lanes(std::array::from_fn(|i| points[i][j])))
            .collect();

        let mut out = vec![lanes.zero(); 2];
        vector.evaluate_in_ring(&params, &mut out, &lanes);

        for (i, point) in points.iter().enumerate() {
            let mut expected = vec![field.zero(); 2];
            scalar.evaluate_in_ring(point, &mut expected, &field);
            for (o, e) in out.iter().zip(&expected) {
                assert_eq!(o.lane(i), *e, "p = {p}, lane {i} of {N}, point {point:?}");
            }
        }
    }
}

#[test]
fn lanes_match_scalar_evaluation() {
    let base = evaluator();
    for p in PRIMES {
        check_lanes::<4>(&base, p);
        check_lanes::<8>(&base, p);
    }
}

#[test]
fn zero_lane_in_inversion_fails_the_evaluation() {
    let lanes = Zp64x4::new(PRIMES[3]);
    let params = [parse!("x"), parse!("y")];
    for expr in ["1/(x - 2) + y", "(x - 2)^-3 + y", "y/(x^2 - 4)"] {
        let mut evaluator = parse!(expr)
            .evaluator(&params)
            .build()
            .unwrap()
            .map_to_ring(&lanes)
            .unwrap();
        let y = lanes.to_element([5, 6, 7, 8]);
        let mut out = vec![lanes.zero()];

        // x - 2 is zero in lane 1 only
        let x = lanes.to_element([1, 2, 3, 4]);
        assert!(
            evaluator
                .try_evaluate_in_ring(&[x, y], &mut out, &lanes)
                .is_err(),
            "{expr}"
        );

        let x = lanes.to_element([1, 3, 5, 7]);
        evaluator
            .try_evaluate_in_ring(&[x, y], &mut out, &lanes)
            .unwrap();
    }
}

#[test]
fn coefficients_are_splatted() {
    let field = Zp64::new(PRIMES[0]);
    let lanes = Zp64x8::from_field(field.clone());

    let n = Integer::from(-5) * Integer::from(u64::MAX);
    assert_eq!(
        lanes.element_from_integer(n.clone()),
        Zp64LaneElement::splat(&field.element_from_integer(n))
    );

    let r = Rational::from((-7, 11));
    assert_eq!(
        lanes.element_from_coefficient(r.clone().into()),
        Zp64LaneElement::splat(&field.element_from_coefficient(r.into()))
    );
    assert_eq!(
        lanes.element_from_coefficient_view(CoefficientView::from((3, 13))),
        Zp64LaneElement::splat(&field.element_from_coefficient_view((3, 13).into()))
    );

    assert!(
        lanes
            .try_element_from_coefficient(Coefficient::from(1.5))
            .is_err()
    );
    assert!(
        lanes
            .try_element_from_coefficient_view(CoefficientView::from((1, 0)))
            .is_err()
    );
}

/// A rational coefficient whose denominator is divisible by `p` gives an error, not a panic.
#[test]
fn denominator_divisible_by_p_is_an_error() {
    for p in [65537, PRIMES[3]] {
        let lanes = Zp64x4::new(p);
        let r = Rational::from((1, p));
        assert!(lanes.try_element_from_coefficient(r.into()).is_err());

        let evaluator = parse!(format!("x/{p} + 1"))
            .evaluator(&[parse!("x")])
            .build()
            .unwrap();
        assert!(evaluator.map_to_ring(&lanes).is_err());
    }
}

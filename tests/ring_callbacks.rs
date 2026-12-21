use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use symbolica::{
    atom::EvaluationInfo,
    coefficient::ConvertToRing,
    domains::finite_field::{FiniteFieldCore, Zp64},
    evaluate::EvaluationError,
    prelude::*,
};

#[test]
#[allow(deprecated)]
fn legacy_ring_api_keeps_its_generic_return_type() {
    fn map<R: ConvertToRing>(ring: &R) -> ExpressionEvaluator<R::Element> {
        parse!("x + 3")
            .evaluator(&[parse!("x")])
            .build()
            .unwrap()
            .map_to_ring(ring)
            .unwrap()
    }

    let field = Zp64::new(17);
    let mut eval = map(&field);
    let point = [field.to_element(15)];
    let mut out = [field.zero()];
    eval.evaluate_in_ring(&point, &mut out, &field);
    assert_eq!(out, [field.one()]);
    eval.try_evaluate_in_ring(&[field.one()], &mut out, &field)
        .unwrap();
    assert_eq!(out, [field.to_element(4)]);
    assert_eq!(eval.evaluate_single_in_ring(&point, &field), field.one());
}

#[test]
fn ring_evaluator_owns_its_ring_and_clones_independently() {
    let exact = parse!("x + 3").evaluator(&[parse!("x")]).build().unwrap();
    let mut eval: RingEvaluator<Zp64> = exact.into_ring_evaluator(&Zp64::new(17)).unwrap();
    let mut copy = eval.clone();
    assert_eq!(eval.ring().get_prime(), 17);
    assert_eq!(eval.get_input_len(), 1);
    assert_eq!(eval.get_output_len(), 1);
    assert_eq!(eval.count_operations().additions, 1);
    assert!(!eval.calls_external_implementations());
    let mut out = [eval.ring().zero()];
    assert!(matches!(
        eval.try_evaluate(&[], &mut out),
        Err(EvaluationError::InvalidParameterCount {
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        eval.try_evaluate(&out, &mut []),
        Err(EvaluationError::InvalidOutputCount {
            expected: 1,
            actual: 0
        })
    ));
    let point = [eval.ring().to_element(15)];
    eval.evaluate(&point, &mut out);
    assert_eq!(out, [eval.ring().one()]);
    assert_eq!(copy.evaluate_single(&out), copy.ring().to_element(4));
}

#[test]
#[cfg(feature = "serde")]
fn restored_exact_evaluator_resolves_callbacks_for_each_ring() {
    use symbolica::domains::float::Complex;

    let _ = symbol!(
        "restored_square",
        eval = EvaluationInfo::new()
            .register(|a: &[f64]| a[0] + 1.)
            .register_ring::<Zp64>(|field, _| {
                let field = field.clone();
                Ok(Box::new(move |args| field.pow(&args[0], 2)))
            })
    );
    let exact = parse!("restored_square(x) + restored_square(3)")
        .evaluator(&[parse!("x")])
        .build()
        .unwrap();
    let bytes = serde_json::to_vec(&exact).unwrap();
    let restored: ExpressionEvaluator<Complex<Rational>> = serde_json::from_slice(&bytes).unwrap();
    for p in [17, 41] {
        let field = Zp64::new(p);
        let mut eval = restored.clone().into_ring_evaluator(&field).unwrap();
        assert_eq!(
            eval.evaluate_single(&[field.to_element(4)]),
            field.to_element(25 % p)
        );
    }
}

#[test]
fn ring_callbacks_resolve_per_field_and_fold_fixed_calls() {
    static FACTORIES: AtomicUsize = AtomicUsize::new(0);
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let _ = symbol!(
        "square_in_field",
        eval = EvaluationInfo::new()
            .register(|a: &[f64]| a[0] * a[0])
            .register_ring::<Zp64>(|field, _| {
                FACTORIES.fetch_add(1, Relaxed);
                let field = field.clone();
                Ok(Box::new(move |a| {
                    CALLS.fetch_add(1, Relaxed);
                    field.pow(&a[0], 2)
                }))
            })
    );
    for direct in [false, true] {
        let expr = parse!("square_in_field(x) + square_in_field(3)");
        let exact = expr
            .evaluator(&[parse!("x")])
            .direct_translation(direct)
            .build()
            .unwrap();
        assert_eq!(
            exact
                .clone()
                .map_coeff(&|c| c.re.to_f64())
                .evaluate_single(&[4.]),
            25.
        );
        assert!(matches!(
            exact.clone().into_ring_evaluator(&Zp::new(17)),
            Err(EvaluationError::UndefinedFunction { .. })
        ));
        // The old return type cannot retain the ring required by this callback.
        #[allow(deprecated)]
        let legacy = exact.clone().map_to_ring(&Zp64::new(17));
        assert!(matches!(
            legacy,
            Err(EvaluationError::UndefinedFunction { .. })
        ));
        for p in [17, 41] {
            FACTORIES.store(0, Relaxed);
            CALLS.store(0, Relaxed);
            let field = Zp64::new(p);
            let mut eval = exact.clone().into_ring_evaluator(&field).unwrap();
            assert!(eval.calls_external_implementations());
            assert_eq!(eval.ring(), &field);
            assert_eq!(FACTORIES.load(Relaxed), 1);
            assert_eq!(CALLS.load(Relaxed), 1);
            for x in [4, 9, 16] {
                let result = eval.evaluate_single(&[field.to_element(x)]);
                assert_eq!(field.from_element(&result), (x * x + 9) % p);
            }
            assert_eq!(CALLS.load(Relaxed), 4);
        }
    }
}

#[test]
fn ring_callbacks_for_tagged_roots() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let _ = symbol!(
        "root_mod",
        eval = EvaluationInfo::new()
            .with_tags(1)
            .register_ring::<Zp64>(|field, tags| {
                let p = field.get_prime();
                let n = if tags[0] == -1 {
                    p - 1
                } else if tags[0] == 2 {
                    2
                } else {
                    return Err("unexpected root".into());
                };
                let root = match p {
                    1_000_000_009 if n == 2 => 291_087_696,
                    1_000_000_009 => 430_477_711,
                    7 | 17 | 41 => (0..p).find(|x| x * x % p == n).ok_or("no square root")?,
                    _ => return Err("unsupported prime".into()),
                };
                assert_eq!(root * root % p, n);
                let value = field.to_element(root);
                Ok(Box::new(move |args| {
                    assert!(args.is_empty());
                    CALLS.fetch_add(1, Relaxed);
                    value
                }))
            })
    );
    let expr = parse!("1i * conj(a) * (M + 2^(1/2)) / N")
        .replace(Atom::i())
        .with(parse!("root_mod(-1)"))
        .replace(parse!("2^(1/2)"))
        .with(parse!("root_mod(2)"));
    let params = ["conj(a)", "M", "N"].map(|s| parse!(s));
    for direct in [false, true] {
        let exact = expr
            .evaluator(&params)
            .direct_translation(direct)
            .build()
            .unwrap();
        assert!(matches!(
            exact.clone().into_ring_evaluator(&Zp64::new(7)),
            Err(EvaluationError::EvaluationFailed { .. })
        ));
        let field = Zp64::new(1_000_000_009);
        let mut eval = exact.clone().into_ring_evaluator(&field).unwrap();
        let point = [17, 41, 53].map(|x| field.to_element(x));
        assert_eq!(eval.evaluate_single(&point), field.to_element(304_431_560));

        for (p, i, sqrt2) in [(17, 4, 6), (41, 9, 17)] {
            let field = Zp64::new(p);
            CALLS.store(0, Relaxed);
            let mut eval = exact.clone().into_ring_evaluator(&field).unwrap();
            assert_eq!(CALLS.load(Relaxed), 2);
            for m in [5, 7] {
                let point = [3, m, 2].map(|x| field.to_element(x));
                let result = eval.evaluate_single(&point);
                assert_eq!(field.from_element(&result), (i * 3 * (m + sqrt2) / 2) % p);
            }
            assert_eq!(CALLS.load(Relaxed), 2);
        }
    }
}

#[test]
fn ring_callback_constants_are_not_literal_zeros() {
    let _ = symbol!(
        "ring_constant",
        eval = EvaluationInfo::new().register_ring::<Zp64>(|field, _| {
            let value = field.to_element(3);
            Ok(Box::new(move |_| value))
        })
    );
    let field = Zp64::new(17);
    for direct in [false, true] {
        let mut eval = parse!("if(ring_constant, x, 9) + if(x, ring_constant, 0)")
            .evaluator(&[parse!("x")])
            .direct_translation(direct)
            .build()
            .unwrap()
            .into_ring_evaluator(&field)
            .unwrap();
        for (x, expected) in [(0, 0), (1, 4)] {
            assert_eq!(
                eval.evaluate_single(&[field.to_element(x)]),
                field.to_element(expected)
            );
        }
    }
}

#[test]
fn ring_callback_with_and_without_arguments() {
    let _ = symbol!(
        "sum_mod",
        eval = EvaluationInfo::new().register_ring::<Zp64>(|field, _| {
            let field = field.clone();
            Ok(Box::new(move |args| field.sum(args.iter().copied())))
        })
    );
    let field = Zp64::new(17);
    for direct in [false, true] {
        let mut eval = parse!("sum_mod() + sum_mod(x, 3)")
            .evaluator(&[parse!("x")])
            .direct_translation(direct)
            .build()
            .unwrap()
            .into_ring_evaluator(&field)
            .unwrap();
        assert_eq!(eval.evaluate_single(&[field.one()]), field.to_element(4));
    }
}

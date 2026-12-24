use numerica::{
    domains::{
        Field, Ring, RingOps,
        finite_field::{FiniteFieldCore, Zp64},
        rational::{Q, Rational},
    },
    interpolation::{ThieleBatch, ThieleError::*, ThieleInterpolator, ThieleStatus::*},
};

#[test]
fn scalar_progress_and_diagnostics() {
    let mut t = ThieleInterpolator::with_capacity(&Q, 8);
    assert_eq!(t.verification_points(), 3);
    assert_eq!(t.degrees(), None);
    assert!(!t.check(&Q.zero(), &Q.zero()));
    assert_eq!(t.try_push(0.into(), 0.into()), Ok(NeedMore));
    assert_eq!(t.degrees(), Some((0, 0)));
    assert_eq!(t.try_push(0.into(), 2.into()), Err(RepeatedNode));
    assert_eq!(t.samples_needed(), 3);
    assert!(t.check(&1.into(), &0.into()));
    assert_eq!(t.len(), 1);
    assert_eq!(t.try_push(1.into(), 1.into()), Ok(NeedMore));
    assert_eq!(t.try_push(2.into(), 1.into()), Ok(NeedMore));
    assert_eq!(t.degrees(), Some((1, 1)));
    // The candidate x/x agrees away from zero, but fails at an old node.
    assert!(!t.check(&0.into(), &0.into()));
    assert_eq!(t.try_push(3.into(), 1.into()), Ok(NeedMore));
    assert_eq!(t.try_push(4.into(), 1.into()), Ok(NeedMore));
    assert_eq!(t.try_push(5.into(), 1.into()), Err(FailedVerification));
    assert!(!t.is_done());
    assert_eq!(t.samples_needed(), 3);
}

#[test]
fn missing_singular_and_repeated_nodes_are_local_to_a_column() {
    let mut t = ThieleBatch::with_verification_points(&Q, 2, 2);
    t.reserve(6);
    assert_eq!(t.samples_needed(), 3);
    assert_eq!(
        t.push_row((-1).into(), &[1.into(), 7.into()]).unwrap(),
        [NeedMore; 2]
    );
    t.push_optional_row(0.into(), &[Some(0.into()), None])
        .unwrap();
    assert_eq!(
        t.push_row(0.into(), &[0.into(), 7.into()]).unwrap(),
        [Unlucky, NeedMore]
    );
    assert_eq!(t.last_error(0), Some(RepeatedNode));
    assert_eq!(t.last_error(1), None);
    // x^2 is singular at x=1 after -1,0. The constant finishes anyway.
    assert_eq!(
        t.push_row(1.into(), &[1.into(), 7.into()]).unwrap(),
        [Unlucky, Done]
    );
    assert_eq!(t.last_error(0), Some(SingularUpdate));
    assert_eq!(t.column(0).unwrap().len(), 2);
    assert_eq!(t.result(1).unwrap().0, [7]);
    assert!(t.result(0).is_none());
    assert!(t.push_row(2.into(), &[4.into()]).is_none());
    assert!(t.push_optional_row(2.into(), &[None]).is_none());
    assert_eq!(t.last_error(0), Some(SingularUpdate));
    assert_eq!(t.column(0).unwrap().len(), 2);
    for x in [2, 1, 3, 4] {
        t.push_row(x.into(), &[(x * x).into(), 99.into()]).unwrap();
        assert_eq!(t.last_error(0), None);
    }
    assert!(t.is_done());
    assert_eq!(t.samples_needed(), 0);
    assert_eq!(t.column(1).unwrap().len(), 3);
    assert_eq!(t.evaluate_row(&5.into()), [Some(25.into()), Some(7.into())]);
    let pairs = t.clone().into_results().unwrap();
    assert_eq!(pairs[0].0, [0, 0, 1]);
    assert_eq!(pairs[1].0, [7]);
    t.clear();
    assert_eq!(t.width(), 2);
    assert_eq!(t.samples_needed(), 3);
    assert_eq!(t.evaluate_row(&1.into()), [None, None]);
    assert!(t.into_results().is_none());
}

#[test]
fn prime_field_rows_match_individual_streams() {
    let f = Zp64::new(2_305_843_009_213_693_951);
    let mut batch = ThieleInterpolator::with_width(&f, 23);
    let mut columns = vec![ThieleInterpolator::new(&f); batch.width()];
    batch.reserve(64);
    let mut out = vec![None; batch.width()];
    for i in 0..80u64 {
        let x = f.to_element(i);
        let row: Vec<_> = (0..batch.width() as u64)
            .map(|j| {
                if (i + j) % 11 == 0 {
                    return None;
                }
                let p = f.pow(&f.to_element(i + 2), j);
                let q = f.pow(&f.to_element(i + 3), j % 7);
                Some(f.div(&p, &q))
            })
            .collect();
        let states = batch.push_optional_row(x, &row).unwrap();
        for ((t, y), &state) in columns.iter_mut().zip(row).zip(states) {
            let expected = if t.is_done() {
                Done
            } else if let Some(y) = y {
                t.push(x, y)
            } else {
                NeedMore
            };
            assert_eq!(state, expected);
        }
        batch.evaluate_row_into(&x, &mut out).unwrap();
        for ((t, value), j) in columns.iter().zip(&out).zip(0..) {
            assert_eq!(t.candidate(), batch.column(j).unwrap().candidate());
            assert_eq!(t.result(), batch.result(j));
            assert_eq!(*value, t.evaluate(&x));
        }
        if batch.is_done() {
            break;
        }
    }
    assert!(batch.is_done());
    let mut short = [Some(f.one())];
    assert!(batch.evaluate_row_into(&f.zero(), &mut short).is_none());
    assert_eq!(short, [Some(f.one())]);
    let pole = f.neg(&f.to_element(3));
    let values = batch.evaluate_row(&pole);
    for (i, value) in values.into_iter().enumerate() {
        assert_eq!(value.is_none(), i % 7 != 0);
    }
}

#[test]
fn many_nodes_handle_poles_duplicates_and_empty_inputs() {
    let f = Zp64::new(101);
    let mut t = ThieleInterpolator::new(&f);
    let xs: Vec<_> = (0..40).map(|i| f.to_element(i % 13)).collect();
    assert_eq!(t.evaluate_many(&xs), vec![None; xs.len()]);
    for i in 1..15 {
        let x = f.to_element(i);
        if t.push(x, f.inv(&x)) == Done {
            break;
        }
    }
    assert!(t.is_done());
    assert!(t.evaluate_many(&[]).is_empty());
    assert_eq!(t.evaluate_many(&[f.zero(); 3]), [None; 3]);
    assert_eq!(
        t.evaluate_many(&xs),
        xs.iter().map(|x| t.evaluate(x)).collect::<Vec<_>>()
    );
    let mut out = [Some(f.one())];
    assert!(t.evaluate_many_into(&xs, &mut out).is_none());
    assert_eq!(out, [Some(f.one())]);
    let mut t = ThieleInterpolator::new(&Q);
    for i in 1..10 {
        if t.push(i.into(), Rational::from((1, i))) == Done {
            break;
        }
    }
    assert_eq!(
        t.evaluate_many(&[0.into(), 2.into()]),
        [None, Some((1, 2).into())]
    );
}

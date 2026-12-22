use std::error::Error;
use symbolica::prelude::*;

#[test]
fn series_expansion_keeps_the_3_0_2_error_contract() {
    let x = symbol!("series_compat_x");
    let expr = parse!("1 + series_compat_x");
    let error: SeriesError = expr.series(x, 0, SeriesDepth::relative(0)).unwrap_err();

    // Downstream code can exhaustively match the 3.0.2 enum without a wildcard.
    match error {
        SeriesError::NonPositiveRelativeDepth { depth } => {
            assert_eq!(depth, SeriesDepth::relative(0))
        }
        SeriesError::NonConstantIf { .. }
        | SeriesError::FunctionArgumentPole { .. }
        | SeriesError::UnsupportedComplexExponent { .. }
        | SeriesError::UnsupportedLargeExponent { .. }
        | SeriesError::NonRationalPower { .. }
        | SeriesError::UnexpectedExpLogSimplification { .. }
        | SeriesError::EssentialSingularity { .. }
        | SeriesError::MissingLogCoefficient
        | SeriesError::ConstantTermDependsOnExpansionVariable { .. }
        | SeriesError::NonIndeterminateSeriesVariable { .. }
        | SeriesError::ZeroPowerRequiresInfinitePrecision
        | SeriesError::DivisionByZero => panic!("unexpected error: {error}"),
    }

    let s = expr.series(x, 0, 3).unwrap();
    let left: Result<_, SeriesError> = &expr / &s.zero();
    let right: Result<_, SeriesError> = &s / &Atom::Zero;
    assert_eq!(left, Err(SeriesError::DivisionByZero));
    assert_eq!(right, Err(SeriesError::DivisionByZero));

    let shifted = s.one().mul_exp_units(isize::MIN);
    assert_eq!(shifted.inv(), Err(SeriesOperationError::OrderOverflow));
    assert!(matches!(
        expr / &shifted,
        Err(SeriesError::UnsupportedLargeExponent { .. })
    ));
}

#[test]
fn series_operations_preserve_shared_error_details() {
    let f: RationalPolynomial<Z> =
        parse!("1/(1-series_compat_x)").to_rational_polynomial(&Q, &Z, None);
    assert_eq!(
        f.series(1, 0, 2),
        Err(SeriesOperationError::InvalidVariableIndex(1))
    );
    let depth = SeriesDepth::relative(0);
    let error = f.series(0, 0, depth.clone()).unwrap_err();
    let cause = SeriesError::NonPositiveRelativeDepth { depth };
    assert_eq!(error, SeriesOperationError::Expansion(cause.clone()));
    assert_eq!(error.to_string(), cause.to_string());
    assert_eq!(
        error.source().unwrap().downcast_ref::<SeriesError>(),
        Some(&cause)
    );
}

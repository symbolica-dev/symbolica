use numerica::{
    domains::{
        Ring,
        finite_field::{FiniteFieldCore, Zp64},
        rational::{Q, Rational},
    },
    tensors::matrix::{Matrix, MatrixError},
};

fn matrix(rows: u32, cols: u32, entries: &[i64]) -> Matrix<Q> {
    Matrix::from_linear(
        entries.iter().copied().map(Rational::from).collect(),
        rows,
        cols,
        Q,
    )
    .unwrap()
}

#[test]
fn tall_system_swaps_rows_and_preserves_column_order() {
    let a = matrix(4, 2, &[0, 2, 3, 1, 6, 4, 0, 0]);
    let b = matrix(4, 3, &[1, 2, -4, 2, 1, 1, 5, 4, -2, 0, 0, 0]);
    let x = a.solve_many(&b).unwrap();
    assert_eq!(&a * &x, b);
    assert_eq!((x.nrows(), x.ncols()), (2, 3));
    assert_eq!(x[(0, 0)], Rational::from((1, 2)));
    let column = |m: &Matrix<Q>, j: usize| {
        Matrix::new_vec(m.row_iter().map(|row| row[j].clone()).collect(), Q)
    };
    for j in 0..b.ncols() {
        assert_eq!(column(&x, j), a.solve(&column(&b, j)).unwrap());
    }
    assert!(matches!(
        a.solve(&b),
        Err(MatrixError::RightHandSideIsNotVector)
    ));
    let mut invalid = b;
    invalid[(3, 2)] = 1.into();
    assert!(matches!(
        a.solve_many(&invalid),
        Err(MatrixError::Inconsistent)
    ));
}

#[test]
fn nonunique_solutions_keep_the_entire_augmented_matrix() {
    let a = matrix(3, 3, &[0, 2, 4, 1, 1, 3, 2, 2, 6]);
    let mut b = matrix(3, 2, &[6, 2, 7, 9, 14, 18]);
    let Err(MatrixError::Underdetermined {
        rank,
        row_reduced_augmented_matrix,
    }) = a.solve_many(&b)
    else {
        panic!("expected a consistent system of rank two");
    };
    assert_eq!(rank, 2);
    assert_eq!(
        row_reduced_augmented_matrix,
        matrix(3, 5, &[1, 0, 1, 4, 8, 0, 1, 2, 3, 1, 0, 0, 0, 0, 0])
    );
    b[(2, 1)] = 17.into();
    assert!(matches!(a.solve_many(&b), Err(MatrixError::Inconsistent)));
}

#[test]
fn empty_dimensions_and_incompatible_inputs() {
    let a = Matrix::new(2, 3, Q);
    assert_eq!(
        a.solve_many(&Matrix::new(2, 0, Q)).unwrap(),
        Matrix::new(3, 0, Q)
    );
    assert!(matches!(
        a.solve_many(&Matrix::new(1, 0, Q)),
        Err(MatrixError::ShapeMismatch)
    ));
    let no_vars = Matrix::new(2, 0, Q);
    assert_eq!(
        no_vars.solve_many(&Matrix::new(2, 3, Q)).unwrap(),
        Matrix::new(0, 3, Q)
    );
    assert!(matches!(
        no_vars.solve_many(&Matrix::identity(2, Q)),
        Err(MatrixError::Inconsistent)
    ));
    assert_eq!(
        Matrix::new(0, 0, Q)
            .solve_many(&Matrix::new(0, 2, Q))
            .unwrap(),
        Matrix::new(0, 2, Q)
    );
    assert!(matches!(
        Matrix::new(0, 3, Q).solve_many(&Matrix::new(0, 2, Q)),
        Err(MatrixError::Underdetermined { rank: 0, .. })
    ));
    assert!(matches!(
        Matrix::new(0, u32::MAX, Q).solve_many(&Matrix::new(0, 2, Q)),
        Err(MatrixError::ShapeMismatch)
    ));
    for width in [0, 2] {
        assert!(matches!(
            Matrix::identity(2, Zp64::new(101)).solve_many(&Matrix::new(2, width, Zp64::new(103))),
            Err(MatrixError::FieldMismatch)
        ));
    }
}

#[test]
fn prime_field_batches_match_known_solutions() {
    let f = Zp64::new(2_305_843_009_213_693_951);
    for n in [1u32, 2, 7, 32] {
        // A Vandermonde matrix with distinct nodes, in reverse power order.
        let a = Matrix::from_linear(
            (1..=n)
                .flat_map(|i| {
                    let f = &f;
                    (0..n)
                        .rev()
                        .map(move |j| f.pow(&f.to_element(i as u64), j as u64))
                })
                .collect(),
            n,
            n,
            f.clone(),
        )
        .unwrap();
        for width in [1, 2, 17, 65] {
            let x = Matrix::from_linear(
                (0..n * width)
                    .map(|i| f.to_element((i as u64 + 3).pow(2)))
                    .collect(),
                n,
                width,
                f.clone(),
            )
            .unwrap();
            assert_eq!(a.solve_many(&(&a * &x)).unwrap(), x);
        }
        let id = Matrix::identity(n, f.clone());
        assert_eq!(&a * &a.inv().unwrap(), id);
        assert_eq!(a.solve_many(&id).unwrap(), a.inv().unwrap());
    }
}

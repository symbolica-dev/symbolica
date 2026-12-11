//! Compile the public macro with a downstream crate's default recursion limit.
use numerica::{
    arith,
    domains::integer::{Integer, Z},
};

macro_rules! check_batches {
    ($first:literal $(, $next:literal)*) => {{
        let values = [Integer::from(2), Integer::from(3)];
        let indices = [$first, $($next),*];
        let expected = indices.iter().map(|&i| 2 + i as i32).sum::<i32>();
        let mut calls = 0;
        let mut term = |i: usize| {
            calls += 1;
            values[i].clone()
        };
        assert_eq!(arith!(Z, term($first) $(++ term($next))*), expected);
        let factor = |_: usize| Integer::from(-1);
        assert_eq!(arith!(Z, factor($first) $(.* factor($next))*), 1);

        let mut acc = Integer::from(7);
        arith!(Z, acc += &values[$first] * &values[0] $(++ &values[$next] * &values[0])*);
        assert_eq!(acc, 7 + 2 * expected);
        arith!(Z, acc -= &values[$first] * &values[0] $(++ &values[$next] * &values[0])*);
        assert_eq!(acc, 7);

        let extra = arith!(Z,
            0 $(++ term($next) ++ &values[$next] * &values[0] ++ (1 + 2))*,
        );
        assert_eq!(calls, 2 * indices.len() - 1);
        let remaining = expected - (2 + $first as i32);
        assert_eq!(extra, 3 * remaining + 3 * (indices.len() as i32 - 1));

        let mut slots = [Integer::from(7)];
        let result = arith!(Z,
            slots[0] += &values[$first] * &values[0] $(++ &values[$next] * &values[0])*,
            &slots[0] - &1,
        );
        assert_eq!(result, 6 + 2 * expected);
    }};
}

macro_rules! quadruple {
    ([] $($index:literal),+) => { check_batches!($($index),+) };
    ([_ $($rest:tt)*] $($index:literal),+) => {
        quadruple!([$($rest)*] $($index),+, $($index),+, $($index),+, $($index),+)
    };
}

#[test]
fn long_batches() {
    // 512 terms, including indexing, calls and borrowed factors.
    quadruple!([_ _ _ _] 0, 1);
}

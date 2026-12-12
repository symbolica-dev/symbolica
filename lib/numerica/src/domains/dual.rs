//! A hyperdual number is a number that keep track of (higher order) derivatives in one or multiple
//! variables.
//! ```
//! use numerica::{
//! create_hyperdual_from_components, create_hyperdual_single_derivative,
//! domains::{float::Numeric, rational::Rational},
//! };
//!
//! create_hyperdual_single_derivative!(SingleDual, 3);
//!
//! create_hyperdual_from_components!(
//! Dual,
//! [
//!     [0, 0, 0],
//!     [1, 0, 0],
//!     [0, 1, 0],
//!     [0, 0, 1],
//!     [1, 1, 0],
//!     [1, 0, 1],
//!     [0, 1, 1],
//!     [1, 1, 1],
//!     [2, 0, 0]
//! ]
//! );
//!
//! fn main() {
//! let x = Dual::<Rational>::new_variable(0, (1, 1).into());
//! let y = Dual::new_variable(1, (2, 1).into());
//! let z = Dual::new_variable(2, (3, 1).into());
//!
//! let t3 = x * y * z;
//!
//! println!("{}", t3.inv());
//! }
//! ```

use std::sync::Arc;

use ahash::HashMap;

use crate::domains::{
    float::{Constructible, ElementaryFunctions, Numeric, Scalar},
    rational::Rational,
};

/// Get the size of a dual number with the given maximum depth per variable.
pub const fn get_dual_size<const N: usize>(x: &[usize; N]) -> usize {
    let mut c = 1;
    let mut i = 0;
    while i < x.len() {
        c *= x[i] + 1;
        i += 1;
    }
    c
}

/// Get the dual components for a single derivative in multiple variables.
pub const fn get_single_derivative_dual_components<const N: usize, const N_PLUS_ONE: usize>()
-> [[usize; N]; N_PLUS_ONE] {
    let mut res = [[0; N]; N_PLUS_ONE];

    let mut i = 1;
    while i < res.len() {
        res[i][i - 1] = 1;
        i += 1;
    }
    res
}

// Get the dual components for a given shape.
pub const fn get_dual_components<const N: usize, const K: usize>(
    x: &[usize; N],
) -> [[usize; N]; K] {
    let mut res = [[0; N]; K];
    let mut cur = [0; N];

    let mut i = 0;
    let mut k;

    let mut max_depth = 0;
    while i < x.len() {
        max_depth += x[i];
        i += 1;
    }
    i = 0;

    let mut d = 0;
    let mut depth_sum = 0;
    while d <= max_depth {
        k = 0;
        'done: loop {
            if depth_sum == d {
                res[i] = cur;
                i += 1;
            }

            while cur[k] + 1 > x[k] {
                depth_sum -= cur[k];
                cur[k] = 0;
                if k + 1 == N {
                    break 'done;
                }

                k += 1;
            }
            cur[k] += 1;
            depth_sum += 1;
            k = 0;
        }

        d += 1;
    }
    res
}

/// Get the index in `r` of the multiplication of `a` and `b` in `r`.
pub const fn get_multiplication_index<const N: usize, const C: usize>(
    r: &[[usize; N]; C],
    a: usize,
    b: usize,
) -> Option<usize> {
    let mut sum = r[a];
    let mut i = 0;
    while i < N {
        sum[i] += r[b][i];
        i += 1;
    }

    i = 0;

    // find the index of the sum of powers
    while i < r.len() {
        let mut j = 0;
        while j < N {
            if r[i][j] != sum[j] {
                break;
            }
            j += 1;
        }
        if j == N {
            break;
        }
        i += 1;
    }

    if i == r.len() { None } else { Some(i) }
}

/// Check if every dual component's immediate ancestors are present in the shape.
pub const fn is_dual_shape_ancestor_closed<const N: usize, const C: usize>(
    r: &[[usize; N]; C],
) -> bool {
    let mut i = 0;
    while i < r.len() {
        let mut ancestor = r[i];
        let mut j = 0;
        while j < N {
            if ancestor[j] > 0 {
                ancestor[j] -= 1;

                let mut k = 0;
                'find_ancestor: loop {
                    if k == r.len() {
                        return false;
                    }

                    let mut l = 0;
                    while l < N {
                        if r[k][l] != ancestor[l] {
                            k += 1;
                            continue 'find_ancestor;
                        }
                        l += 1;
                    }
                    break;
                }

                ancestor[j] += 1;
            }
            j += 1;
        }
        i += 1;
    }

    true
}

/// Find the component for the first derivative with respect to `var`.
pub const fn get_single_derivative_index<const N: usize, const C: usize>(
    r: &[[usize; N]; C],
    var: usize,
) -> Option<usize> {
    if var >= N {
        return None;
    }

    if 1 + var < C && is_single_derivative_component(&r[1 + var], var) {
        return Some(1 + var);
    }

    let mut i = 0;
    while i < r.len() {
        if is_single_derivative_component(&r[i], var) {
            return Some(i);
        }
        i += 1;
    }

    None
}

const fn is_single_derivative_component<const N: usize>(
    component: &[usize; N],
    var: usize,
) -> bool {
    let mut i = 0;
    while i < N {
        let expected = if i == var { 1 } else { 0 };
        if component[i] != expected {
            return false;
        }
        i += 1;
    }

    true
}

/// Get the size of the multiplication table.
pub const fn get_mult_table_size<const N: usize, const C: usize>(r: &[[usize; N]; C]) -> usize {
    let mut max_single_pow = [0; N];
    let mut i = 0;
    while i < r.len() {
        let mut j = 0;
        while j < N {
            if r[i][j] > max_single_pow[j] {
                max_single_pow[j] = r[i][j];
            }
            j += 1;
        }
        i += 1;
    }

    let mut ri = 0;
    i = 0;
    while i < r.len() {
        let mut j = 1; // skip first entry
        'next_inner: while j < r.len() {
            let mut k = 0;
            while k < N {
                if r[i][k] + r[j][k] > max_single_pow[k] {
                    j += 1;
                    continue 'next_inner;
                }
                k += 1;
            }

            if get_multiplication_index::<N, C>(r, i, j).is_some() {
                ri += 1;
            }
            j += 1;
        }
        i += 1;
    }

    ri
}

// Construct the multiplication table for a dual.
pub const fn get_mult_table<const N: usize, const C: usize, const T: usize>(
    r: &[[usize; N]; C],
) -> [(usize, usize, usize); T] {
    let mut res = [(0, 0, 0); T];

    let mut max_single_pow = [0; N];
    let mut i = 0;
    while i < r.len() {
        let mut j = 0;
        while j < N {
            if r[i][j] > max_single_pow[j] {
                max_single_pow[j] = r[i][j];
            }
            j += 1;
        }
        i += 1;
    }

    let mut ri = 0;
    i = 0;
    while i < r.len() {
        let mut j = 1; // skip first entry
        'next_inner: while j < r.len() {
            let mut k = 0;
            while k < N {
                if r[i][k] + r[j][k] > max_single_pow[k] {
                    j += 1;
                    continue 'next_inner;
                }
                k += 1;
            }

            if let Some(index) = get_multiplication_index::<N, C>(r, i, j) {
                res[ri] = (i, j, index);
                ri += 1;
            }
            j += 1;
        }
        i += 1;
    }

    res
}

/// Create a new hyperdual number, with only single derivatives and with `$var` variables.
///
/// For example:
/// ```
/// # use numerica::{
/// # create_hyperdual_single_derivative,
/// # domains::{float::Numeric, rational::Rational},
/// # };
/// create_hyperdual_single_derivative!(Dual, 3);
///
/// fn main() {
///     let x = Dual::<Rational>::new_variable(0, (1, 1).into());
///     let y = Dual::new_variable(1, (2, 1).into());
///     let z = Dual::new_variable(2, (3, 1).into());
///
///     let t3 = x * y * z;
///
///     println!("{}", t3.inv());
/// }
/// ```
#[macro_export]
macro_rules! create_hyperdual_single_derivative {
    ($t: ident, $var: expr) => {
        $crate::create_hyperdual_from_components!(
            $t,
            $crate::domains::dual::get_single_derivative_dual_components::<{ $var }, { $var + 1 }>(
            )
        );
    };
}

/// Create a new hyperdual number, with a given derivative depth per variable.
#[macro_export]
macro_rules! create_hyperdual_from_depths {
    ($t: ident, $var: expr) => {
        $crate::create_hyperdual_from_components!(
            $t,
            $crate::domains::dual::get_dual_components::<
                { $var.len() },
                { $crate::domains::dual::get_dual_size(&$var) },
            >(&$var)
        );
    };
}

/// Describes the shape of dual numbers.
pub trait DualNumberStructure {
    // Get the length of the dual number.
    fn get_len(&self) -> usize;
    /// Get the shape of the dual number.
    fn get_shape(&self) -> Vec<&[usize]>;
    /// Borrow the derivative multi-index of a component, in [`Self::get_shape`] order.
    /// Returns `None` when `index` is outside the stored shape.
    ///
    /// The static dual macros and [`HyperDual`] borrow directly without allocating.
    /// The default uses [`Self::get_shape`] for compatibility with existing
    /// implementations. The borrowed row remains valid after that temporary
    /// vector of references is dropped.
    ///
    /// This inspects the shape independently of the values. In particular,
    /// resizing [`HyperDual::values`] does not add or remove shape components.
    fn get_shape_component(&self, index: usize) -> Option<&[usize]> {
        self.get_shape().get(index).copied()
    }
    /// Get the multiplication table of the dual number.
    fn get_multiplication_table(&self) -> &[(usize, usize, usize)];
    /// Get the maximum derivative depth of the dual number.
    fn get_max_depth(&self) -> usize;
}

/// Borrow scalar components of static and dynamic dual numbers uniformly.
///
/// Components follow [`DualNumberStructure::get_shape`] exactly, including the
/// primal value. Mutable access changes values without changing the shape.
/// This permits generic evaluators to flatten and restore existing dual carriers
/// without introducing another representation or comparing only primal values.
pub trait DualNumber<T>: DualNumberStructure {
    /// Borrow the primal and derivative coefficients in shape order.
    fn values(&self) -> &[T];
    /// Mutably borrow the coefficients without changing the dual's shape.
    fn values_mut(&mut self) -> &mut [T];
}

/// Create a new hyperdual number, from a specification of the components.
/// The first components must be the real value and the single derivatives of the variables in order.
///
/// For example:
/// ```
/// # use numerica::{
/// # create_hyperdual_from_components,
/// # domains::{float::Numeric, rational::Rational},
/// # };
/// create_hyperdual_from_components!(
///     Dual,
///     [
///         [0, 0, 0],
///         [1, 0, 0],
///         [0, 1, 0],
///         [0, 0, 1],
///         [1, 1, 0],
///         [1, 0, 1],
///         [0, 1, 1],
///         [1, 1, 1],
///         [2, 0, 0]
///     ]
/// );
///
/// fn main() {
///     let x = Dual::<Rational>::new_variable(0, (1, 1).into());
///     let y = Dual::new_variable(1, (2, 1).into());
///     let z = Dual::new_variable(2, (3, 1).into());
///
///     let t3 = x * y * z;
///
///     println!("{}", t3.inv());
/// }
/// ```
#[macro_export]
macro_rules! create_hyperdual_from_components {
    ($t: ident, $var: expr) => {
        #[allow(unused_imports)]
        use $crate::domains::float::Numeric as _;

        #[allow(long_running_const_eval)]
        const _: () = assert!(
            $crate::domains::dual::is_dual_shape_ancestor_closed(&$var),
            "Dual shape is not ancestor-closed"
        );

        /// A hyperdual with a given shape.
        /// The multiplication table is precomputed and (partially) unrolled
        /// for performance.
        #[derive(Clone, Debug)]
        pub struct $t<T> {
            pub values: [T; $var.len()],
        }

        impl<T> $t<T> {
            /// The shape of the hyperdual.
            pub const SHAPE: [[usize; { $var[0].len() }]; { $var.len() }] = $var;
            const MAX_POW: usize = {
                let mut max_pow = 0;
                let mut i = 0;
                while i < $var.len() {
                    let mut c = 0;
                    let mut j = 0;
                    while j < $var[i].len() {
                        c += $var[i][j];
                        j += 1;
                    }
                    if c > max_pow {
                        max_pow = c;
                    }
                    i += 1;
                }
                max_pow
            };
            #[allow(long_running_const_eval)]
            const MULT_TABLE: [(usize, usize, usize); {
                $crate::domains::dual::get_mult_table_size(&$var)
            }] = $crate::domains::dual::get_mult_table(&$var);

            fn single_derivative_index(var: usize) -> usize {
                $crate::domains::dual::get_single_derivative_index(&Self::SHAPE, var)
                    .unwrap_or_else(|| {
                        panic!("No single derivative component for variable {}", var)
                    })
            }
        }

        impl<T> $crate::domains::dual::DualNumber<T> for $t<T> {
            fn values(&self) -> &[T] {
                &self.values
            }

            fn values_mut(&mut self) -> &mut [T] {
                &mut self.values
            }
        }

        impl<T> $crate::domains::dual::DualNumberStructure for $t<T> {
            fn get_len(&self) -> usize {
                self.values.len()
            }

            fn get_shape(&self) -> Vec<&[usize]> {
                Self::SHAPE.iter().map(|s| s.as_slice()).collect()
            }

            fn get_shape_component(&self, index: usize) -> Option<&[usize]> {
                Self::SHAPE.get(index).map(|component| component.as_slice())
            }

            fn get_multiplication_table(&self) -> &[(usize, usize, usize)] {
                &Self::MULT_TABLE
            }

            fn get_max_depth(&self) -> usize {
                Self::MAX_POW
            }
        }

        impl<T: $crate::domains::float::Numeric> $t<T> {
            /// Create a new dual variable for the variable `var`, i.e. `value + 1*ε_var`,
            /// inheriting the floating point settings from `self`.
            #[allow(dead_code)]
            pub fn variable(&self, var: usize, value: T) -> Self {
                let mut values = std::array::from_fn(|_| self.values[0].zero());
                values[0] = value;
                values[Self::single_derivative_index(var)] = self.values[0].one();
                $t { values }
            }
        }

        impl<T: $crate::domains::float::Constructible> $t<T> {
            /// Create a new dual variable for the variable `var`, i.e. `value + 1*ε_var`.
            #[allow(dead_code)]
            pub fn new_variable(var: usize, value: T) -> Self {
                let mut values = std::array::from_fn(|_| T::new_zero());
                values[0] = value;
                values[Self::single_derivative_index(var)] = T::new_one();
                $t { values }
            }
        }

        impl<T: for<'a> std::ops::MulAssign<&'a T>> std::ops::Mul<&T> for $t<T> {
            type Output = Self;

            fn mul(mut self, other: &T) -> Self::Output {
                for s in self.values.iter_mut() {
                    *s *= other;
                }

                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::fmt::Display for $t<T> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                use std::fmt::Write;
                for (i, (v, s)) in self.values.iter().zip(Self::SHAPE).enumerate() {
                    if i > 0 && i < self.values.len() {
                        f.write_char('+')?;
                    }
                    f.write_char('(')?;
                    std::fmt::Display::fmt(v, f)?;
                    f.write_char(')')?;
                    if i > 0 {
                        f.write_char('*')?;
                    }
                    for (i, p) in s.iter().enumerate() {
                        if *p > 0 {
                            f.write_char('ε')?;
                            std::fmt::Display::fmt(&i, f)?;
                            if *p > 1 {
                                f.write_fmt(format_args!("^{}", p))?;
                            }
                        }
                    }
                }

                Ok(())
            }
        }

        impl<T: $crate::domains::float::Numeric> std::fmt::LowerExp for $t<T> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                use std::fmt::Write;
                for (i, (v, s)) in self.values.iter().zip(Self::SHAPE).enumerate() {
                    if i > 0 && i < self.values.len() {
                        f.write_char('+')?;
                    }
                    f.write_char('(')?;
                    std::fmt::LowerExp::fmt(v, f)?;
                    f.write_char(')')?;
                    if i > 0 {
                        f.write_char('*')?;
                    }
                    for (i, p) in s.iter().enumerate() {
                        if *p > 0 {
                            f.write_char('ε')?;
                            std::fmt::Display::fmt(&i, f)?;
                            if *p > 1 {
                                f.write_fmt(format_args!("^{}", p))?;
                            }
                        }
                    }
                }

                Ok(())
            }
        }

        impl<T: $crate::domains::float::Numeric> PartialEq for $t<T> {
            fn eq(&self, other: &Self) -> bool {
                // only compare the real part
                self.values[0].eq(&other.values[0])
            }
        }

        impl<T: $crate::domains::float::Numeric + PartialOrd> PartialOrd for $t<T> {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                self.values[0].partial_cmp(&other.values[0])
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Neg for $t<T> {
            type Output = Self;

            #[inline]
            fn neg(self) -> Self::Output {
                let mut res = self.clone();
                for (s, o) in res.values.iter_mut().zip(self.values.into_iter()) {
                    *s = -o;
                }
                res
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Add<&T> for $t<T> {
            type Output = Self;

            #[inline]
            fn add(mut self, rhs: &T) -> Self::Output {
                self.values[0] += rhs;
                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Add<T> for $t<T> {
            type Output = Self;

            #[inline]
            fn add(mut self, rhs: T) -> Self::Output {
                self.values[0] += rhs;
                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Sub<&T> for $t<T> {
            type Output = Self;

            #[inline]
            fn sub(mut self, rhs: &T) -> Self::Output {
                self.values[0] -= rhs;
                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Sub<T> for $t<T> {
            type Output = Self;

            #[inline]
            fn sub(mut self, rhs: T) -> Self::Output {
                self.values[0] -= rhs;
                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Add<&$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn add(mut self, rhs: &Self) -> Self::Output {
                for (s, o) in self.values.iter_mut().zip(&rhs.values) {
                    *s += o;
                }

                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Add<$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn add(mut self, rhs: Self) -> Self::Output {
                for (s, o) in self.values.iter_mut().zip(rhs.values.into_iter()) {
                    *s += o;
                }

                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Sub<&$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn sub(mut self, rhs: &Self) -> Self::Output {
                for (s, o) in self.values.iter_mut().zip(&rhs.values) {
                    *s -= o;
                }

                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Sub<$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn sub(mut self, rhs: Self) -> Self::Output {
                for (s, o) in self.values.iter_mut().zip(rhs.values.into_iter()) {
                    *s -= o;
                }

                self
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Mul<&$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: &Self) -> Self::Output {
                let mut res = self.clone();

                for s in &mut res.values {
                    *s *= rhs.values[0].clone();
                }

                // the compiler will (partially) unroll this
                for (si, oi, index) in Self::MULT_TABLE.iter() {
                    unsafe {
                        *res.values.get_unchecked_mut(*index) +=
                            self.values.get_unchecked(*si).clone() * rhs.values.get_unchecked(*oi);
                    }
                }

                res
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Mul<$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: Self) -> Self::Output {
                self * &rhs
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Div<&$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn div(self, rhs: &Self) -> Self::Output {
                use $crate::domains::float::Numeric;
                self * rhs.inv()
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::Div<$t<T>> for $t<T> {
            type Output = Self;

            #[inline]
            fn div(self, rhs: Self) -> Self::Output {
                use $crate::domains::float::Numeric;
                self * rhs.inv()
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::AddAssign<&T> for $t<T> {
            #[inline]
            fn add_assign(&mut self, rhs: &T) {
                self.values[0] += rhs;
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::AddAssign<T> for $t<T> {
            #[inline]
            fn add_assign(&mut self, rhs: T) {
                self.values[0] += rhs;
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::SubAssign<&T> for $t<T> {
            #[inline]
            fn sub_assign(&mut self, rhs: &T) {
                self.values[0] -= rhs;
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::SubAssign<T> for $t<T> {
            #[inline]
            fn sub_assign(&mut self, rhs: T) {
                self.values[0] -= rhs;
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::AddAssign<&$t<T>> for $t<T> {
            #[inline]
            fn add_assign(&mut self, rhs: &$t<T>) {
                for (s, o) in self.values.iter_mut().zip(&rhs.values) {
                    *s += o;
                }
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::AddAssign<$t<T>> for $t<T> {
            #[inline]
            fn add_assign(&mut self, rhs: $t<T>) {
                self.add_assign(&rhs)
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::SubAssign<&$t<T>> for $t<T> {
            #[inline]
            fn sub_assign(&mut self, rhs: &$t<T>) {
                for (s, o) in self.values.iter_mut().zip(&rhs.values) {
                    *s -= o;
                }
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::SubAssign<$t<T>> for $t<T> {
            #[inline]
            fn sub_assign(&mut self, rhs: $t<T>) {
                self.sub_assign(&rhs)
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::MulAssign<&$t<T>> for $t<T> {
            #[inline]
            fn mul_assign(&mut self, rhs: &$t<T>) {
                *self = self.clone() * rhs.clone();
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::MulAssign<$t<T>> for $t<T> {
            #[inline]
            fn mul_assign(&mut self, rhs: $t<T>) {
                *self = self.clone() * rhs;
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::DivAssign<&$t<T>> for $t<T> {
            #[inline]
            fn div_assign(&mut self, rhs: &$t<T>) {
                use $crate::domains::float::Numeric;
                *self = rhs.inv() * &*self;
            }
        }

        impl<T: $crate::domains::float::Numeric> std::ops::DivAssign<$t<T>> for $t<T> {
            #[inline]
            fn div_assign(&mut self, rhs: $t<T>) {
                use $crate::domains::float::Numeric;
                *self = rhs.inv() * &*self;
            }
        }

        impl<T: $crate::domains::float::Numeric> $crate::domains::float::Numeric for $t<T> {
            #[inline]
            fn is_exact_zero(&self) -> bool {
                self.values.iter().all(|value| value.is_exact_zero())
            }

            #[inline]
            fn is_self_conjugate(&self) -> bool {
                self.values.iter().all(|value| value.is_self_conjugate())
            }

            #[inline]
            fn real_sign(&self) -> Option<std::cmp::Ordering> {
                if !self.is_self_conjugate() {
                    return None;
                }
                let sign = self.values[0].real_sign()?;
                if sign == std::cmp::Ordering::Equal
                    && !self
                        .values
                        .iter()
                        .all(|value| value.real_sign() == Some(std::cmp::Ordering::Equal))
                {
                    return None;
                }
                Some(sign)
            }

            #[inline(always)]
            fn conj(&self) -> Self {
                // assume variable is real
                let mut r = self.clone();
                for x in &mut r.values {
                    *x = x.conj();
                }
                r
            }

            fn nan(&self) -> Option<Self> {
                let mut result = self.clone();
                for value in &mut result.values {
                    *value = value.nan()?;
                }
                Some(result)
            }

            #[inline]
            fn set_from(&mut self, other: &Self) {
                for (a, b) in self.values.iter_mut().zip(&other.values) {
                    a.set_from(b);
                }
            }

            #[inline(always)]
            fn mul_add(&self, a: &Self, b: &Self) -> Self {
                self.clone() * a + b
            }

            #[inline(always)]
            fn neg(&self) -> Self {
                -self.clone()
            }

            #[inline(always)]
            fn zero(&self) -> Self {
                $t {
                    values: std::array::from_fn(|_| self.values[0].zero()),
                }
            }

            #[inline(always)]
            fn new_zero() -> Self {
                $t {
                    values: std::array::from_fn(|_| T::new_zero()),
                }
            }

            #[inline(always)]
            fn one(&self) -> Self {
                let mut res = self.zero();
                res.values[0] = res.values[0].one();
                res
            }

            #[inline]
            fn pow(&self, e: u64) -> Self {
                if e == 0 {
                    return self.one();
                }
                // TODO: use binary exponentiation
                let mut res = self.clone();
                for _ in 1..e {
                    res = res.clone() * self;
                }
                res
            }

            #[inline(always)]
            fn inv(&self) -> Self {
                let e = self.values[0].inv();
                let mut r = self.clone() * &e;
                r.values[0] = r.values[0].zero();

                let mut accum = r.one();
                let mut res = r.one();

                for i in 1..Self::MAX_POW + 1 {
                    accum *= &r;
                    if i % 2 == 0 {
                        res += accum.clone()
                    } else {
                        res -= accum.clone()
                    }
                }

                res * &e
            }

            #[inline(always)]
            fn from_usize(&self, a: usize) -> Self {
                let mut res = self.zero();
                res.values[0] = res.values[0].from_usize(a);
                res
            }

            #[inline(always)]
            fn from_i64(&self, a: i64) -> Self {
                let mut res = self.zero();
                res.values[0] = res.values[0].from_i64(a);
                res
            }

            #[inline(always)]
            fn get_precision(&self) -> u32 {
                self.values[0].get_precision()
            }

            #[inline(always)]
            fn set_precision(&mut self, precision: u32) {
                for value in &mut self.values {
                    value.set_precision(precision);
                }
            }

            #[inline(always)]
            fn get_epsilon(&self) -> f64 {
                self.values[0].get_epsilon()
            }

            #[inline(always)]
            fn fixed_precision(&self) -> bool {
                self.values[0].fixed_precision()
            }

            fn sample_unit<R: $crate::rand::Rng + ?Sized>(&self, rng: &mut R) -> Self {
                let mut res = self.zero();
                res.values[0] = self.values[0].sample_unit(rng);
                res
            }

            #[inline(always)]
            fn is_fully_zero(&self) -> bool {
                self.values.iter().all(|v| v.is_fully_zero())
            }
        }

        impl<T: $crate::domains::float::Scalar> $crate::domains::float::Scalar for $t<T> {
            #[inline(always)]
            fn is_zero(&self) -> bool {
                self.values[0].is_zero()
            }

            #[inline(always)]
            fn is_one(&self) -> bool {
                self.values[0].is_one()
            }

            #[inline(always)]
            fn is_finite(&self) -> bool {
                self.values[0].is_finite()
            }

            #[inline(always)]
            fn from_rational(&self, rat: &$crate::domains::rational::Rational) -> Self {
                let mut res = self.zero();
                res.values[0] = self.values[0].from_rational(rat);
                res
            }
        }

        impl<T: $crate::domains::float::Constructible> $crate::domains::float::Constructible
            for $t<T>
        {
            #[inline(always)]
            fn new_one() -> Self {
                let mut res = <Self as $crate::domains::float::Numeric>::new_zero();
                res.values[0] = T::new_one();
                res
            }

            #[inline(always)]
            fn new_from_usize(a: usize) -> Self {
                let mut res = <Self as $crate::domains::float::Numeric>::new_zero();
                res.values[0] = T::new_from_usize(a);
                res
            }

            #[inline(always)]
            fn new_from_i64(a: i64) -> Self {
                let mut res = <Self as $crate::domains::float::Numeric>::new_zero();
                res.values[0] = T::new_from_i64(a);
                res
            }

            #[inline(always)]
            fn new_sample_unit<R: $crate::rand::Rng + ?Sized>(rng: &mut R) -> Self {
                let mut res = <Self as $crate::domains::float::Numeric>::new_zero();
                res.values[0] = T::new_sample_unit(rng);
                res
            }
        }

        impl<T: $crate::domains::float::ElementaryFunctions>
            $crate::domains::float::ElementaryFunctions for $t<T>
        {
            #[inline(always)]
            fn pi(&self) -> Self {
                let mut res = self.zero();
                res.values[0] = self.values[0].pi();
                res
            }

            #[inline(always)]
            fn e(&self) -> Self {
                let mut res = self.zero();
                res.values[0] = self.values[0].e();
                res
            }

            #[inline(always)]
            fn euler(&self) -> Self {
                let mut res = self.zero();
                res.values[0] = self.values[0].euler();
                res
            }

            #[inline(always)]
            fn phi(&self) -> Self {
                let mut res = self.zero();
                res.values[0] = self.values[0].phi();
                res
            }

            #[inline(always)]
            fn i(&self) -> Option<Self> {
                let mut res = self.zero();
                res.values[0] = self.values[0].i()?;
                Some(res)
            }

            #[inline(always)]
            fn norm(&self) -> Self {
                use $crate::domains::float::Numeric;

                // A real Taylor series has norm +/-self away from zero. Check
                // every component: a real primal may have complex derivatives.
                if self.is_self_conjugate() {
                    match self.values[0].real_sign() {
                        Some(std::cmp::Ordering::Greater) => return self.clone(),
                        Some(std::cmp::Ordering::Less) => return -self.clone(),
                        _ => {}
                    }
                }

                let n = self.values[0].norm();
                if self.is_exact_zero() {
                    let mut result = self.clone();
                    result.values[0] = n;
                    return result;
                }

                // The differentiation parameters are real, so conjugate all
                // coefficients. Normalize first to avoid squaring the primal
                // magnitude, which can overflow or underflow.
                let normalized = self.clone() * &n.inv();
                let mut squared = normalized.norm_squared();
                squared.values[0] = n.one();
                let mut result = squared.sqrt() * &n;
                result.values[0] = n;
                result
            }

            #[inline(always)]
            fn sqrt(&self) -> Self {
                use $crate::domains::float::Numeric;
                let e = self.values[0].sqrt();

                let norm = self.values[0].inv(); // TODO: check 0
                let mut r = self.clone() * &norm;
                r.values[0] = self.values[0].zero();

                let mut accum = self.one();
                let mut res = self.one();
                let mut num = self.values[0].one();

                let mut scale = 1;
                for p in 1..Self::MAX_POW + 1 {
                    scale *= p;
                    num = num.clone() * (num.from_usize(2).inv() - &num.from_usize(p as usize - 1));
                    accum *= &r;
                    res += accum.clone() * &num * &num.from_usize(scale).inv();
                }

                res * &e
            }

            #[inline(always)]
            fn log(&self) -> Self {
                let e = self.values[0].log();

                let norm = self.values[0].inv(); // TODO: check 0
                let mut r = self.clone() * &norm;
                r.values[0] = self.values[0].zero();

                let mut accum = r.clone();
                let mut res = self.one();
                res.values[0] = e.clone();

                let mut scale = -1;
                for p in 1..Self::MAX_POW + 1 {
                    scale *= -1;
                    res += accum.clone() * &e.from_i64(p as i64 * scale).inv();
                    accum *= &r;
                }

                res
            }

            #[inline(always)]
            fn exp(&self) -> Self {
                let e = self.values[0].exp();
                let mut res = self.one();

                let mut r = self.clone();
                r.values[0] = self.values[0].zero();
                let mut accum = self.one();
                let mut scale = 1;
                for p in 0..Self::MAX_POW {
                    scale *= p + 1;
                    accum *= &r; // TODO: many multiplications with 0
                    res += accum.clone() * &e.from_usize(scale).inv();
                }

                res * &e
            }

            #[inline]
            fn expm1(&self) -> Self {
                let e = self.values[0].exp();
                let mut r = self.clone();
                r.values[0] = self.values[0].zero();
                let mut term = self.one();
                let mut result = self.zero();
                for order in 1..=Self::MAX_POW {
                    term *= &r;
                    term = term * &e.from_usize(order).inv();
                    result += term.clone();
                }
                result = result * &e;
                result.values[0] = self.values[0].expm1();
                result
            }

            #[inline]
            fn sin_cos(&self) -> (Self, Self) {
                let (s, c) = self.values[0].sin_cos();
                let mut r = self.clone();
                r.values[0] = self.values[0].zero();
                let mut term = self.one();
                let mut sine = self.zero();
                let mut cosine = self.zero();
                sine.values[0] = s.clone();
                cosine.values[0] = c.clone();
                for order in 1..=Self::MAX_POW {
                    term *= &r;
                    term = term * &s.from_usize(order).inv();
                    match order % 4 {
                        0 => {
                            sine += term.clone() * &s;
                            cosine += term.clone() * &c;
                        }
                        1 => {
                            sine += term.clone() * &c;
                            cosine -= term.clone() * &s;
                        }
                        2 => {
                            sine -= term.clone() * &s;
                            cosine -= term.clone() * &c;
                        }
                        _ => {
                            sine -= term.clone() * &c;
                            cosine += term.clone() * &s;
                        }
                    }
                }
                sine.values[0] = s;
                cosine.values[0] = c;
                (sine, cosine)
            }

            #[inline(always)]
            fn sin(&self) -> Self {
                let s = self.values[0].sin();
                let c = self.values[0].cos();

                let mut p = self.clone();
                p.values[0] = self.values[0].zero();

                let mut e = self.one();
                e.values[0] = s.clone();
                let mut sp = p.clone();
                let mut scale = 1;
                for i in 1..Self::MAX_POW + 1 {
                    scale *= i;
                    let mut b = if i % 2 == 1 { c.clone() } else { s.clone() };

                    if i % 4 >= 2 {
                        b = b.neg();
                    }

                    let s = sp.clone() * &b * &e.from_usize(scale).inv();

                    sp *= &p;

                    e += s;
                }

                e
            }

            #[inline(always)]
            fn cos(&self) -> Self {
                let s = self.values[0].sin();
                let c = self.values[0].cos();

                let mut p = self.clone();
                p.values[0] = self.values[0].zero();

                let mut e = self.one();
                e.values[0] = c.clone();
                let mut sp = p.clone();
                let mut scale = 1;
                for i in 1..Self::MAX_POW + 1 {
                    scale *= i;
                    let mut b = if i % 2 == 1 { s.clone() } else { -c.clone() };

                    if i % 4 < 2 {
                        b = b.neg();
                    }

                    let s = sp.clone() * &b * &e.from_usize(scale).inv();

                    sp *= &p;

                    e += s;
                }

                e
            }

            #[inline(always)]
            fn tan(&self) -> Self {
                // TODO: improve
                self.sin() / self.cos()
            }

            #[inline(always)]
            fn asin(&self) -> Self {
                unimplemented!()
            }

            #[inline(always)]
            fn acos(&self) -> Self {
                unimplemented!()
            }

            #[inline(always)]
            fn atan2(&self, _x: &Self) -> Self {
                unimplemented!()
            }

            #[inline(always)]
            fn sinh(&self) -> Self {
                let s = self.values[0].sinh();
                let c = self.values[0].cosh();

                let mut p = self.clone();
                p.values[0] = self.values[0].zero();

                let mut e = self.one();
                e.values[0] = s.clone();
                let mut sp = p.clone();
                let mut scale = 1;
                for i in 1..Self::MAX_POW + 1 {
                    scale *= i;
                    let b = if i % 2 == 1 { &c } else { &s };

                    let s = sp.clone() * b * &e.from_usize(scale).inv();

                    sp *= &p;

                    e += s;
                }

                e
            }

            #[inline(always)]
            fn cosh(&self) -> Self {
                let s = self.values[0].sinh();
                let c = self.values[0].cosh();

                let mut p = self.clone();
                p.values[0] = self.values[0].zero();

                let mut e = self.one();
                e.values[0] = c.clone();
                let mut sp = p.clone();
                let mut scale = 1;
                for i in 1..Self::MAX_POW + 1 {
                    scale *= i;
                    let b = if i % 2 == 1 { &s } else { &c };

                    let s = sp.clone() * b * &e.from_usize(scale).inv();

                    sp *= &p;

                    e += s;
                }

                e
            }

            #[inline(always)]
            fn tanh(&self) -> Self {
                self.sinh() / self.cosh()
            }

            #[inline(always)]
            fn asinh(&self) -> Self {
                unimplemented!()
            }

            #[inline(always)]
            fn acosh(&self) -> Self {
                unimplemented!()
            }

            #[inline(always)]
            fn atanh(&self) -> Self {
                unimplemented!()
            }

            #[inline]
            fn powf(&self, e: &Self) -> Self {
                // TODO: improve
                (self.log() * e).exp()
            }
        }
    };
}

/// The shape of a dual number.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DualShape {
    shape: Vec<Vec<usize>>,
    max_pow: usize,
    mult_table: Vec<(usize, usize, usize)>,
}

/// A hyperdual with a given shape determined at runtime.
/// Alternatively, you can use the macros [create_hyperdual_single_derivative] or [create_hyperdual_from_components] to create types
/// with precomputed multiplication tables for better performance.
///
/// # Example
/// ```
/// # use numerica::domains::dual::HyperDual;
/// # use numerica::domains::float::Numeric;
/// # use numerica::domains::rational::Rational;
/// let dual = HyperDual::<Rational>::new_single_derivative(3);
/// let x = dual.variable(0, (1, 1).into());
/// let y = dual.variable(1, (2, 1).into());
/// let z = dual.variable(2, (3, 1).into());
///
/// let t3 = x * y * z;
/// let one = t3.clone() * t3.inv();
///
/// assert_eq!(one, t3.one());
/// ```
#[derive(Clone, Debug)]
pub struct HyperDual<T> {
    pub values: Vec<T>,
    shape: Arc<DualShape>,
}

impl<T> HyperDual<T> {
    /// Create a new dual with a given shape. If you already have a dual with the same shape,
    /// consider using methods such as [HyperDual::variable] to inherit the shape and floating point settings.
    pub fn from_values(shape: Vec<Vec<usize>>, values: Vec<T>) -> Self {
        if shape.is_empty() {
            panic!("Shape must contain at least one component");
        }

        if shape.iter().any(|s| s.len() != shape[0].len()) {
            panic!(
                "All shape vectors must have the same length: got {:?}",
                shape
            );
        }

        if shape.len() != values.len() {
            panic!(
                "Shape and values must have the same length: got {} and {}",
                shape.len(),
                values.len()
            );
        }

        // check if all ancestors appear in the shape
        for component in &shape {
            let mut ancestor = component.clone();

            for index in 0..ancestor.len() {
                if ancestor[index] > 0 {
                    ancestor[index] -= 1;
                    if !shape.iter().any(|s| s == &ancestor) {
                        panic!(
                            "Dual shape is not ancestor-closed: missing {:?} for component {:?}",
                            ancestor, component
                        );
                    }
                    ancestor[index] += 1;
                }
            }
        }

        let max_pow = shape
            .iter()
            .map(|s| s.iter().sum::<usize>())
            .max()
            .unwrap_or(0);

        let max_single_pow: Vec<_> = (0..shape[0].len())
            .map(|i| shape.iter().map(|s| s[i]).max().unwrap())
            .collect();

        let mut mult_table = vec![];

        let entries = shape
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect::<HashMap<_, _>>();

        let mut sum = vec![0; shape[0].len()];
        for (i, vi) in shape.iter().enumerate() {
            'next_inner: for (j, vj) in shape.iter().enumerate().skip(1) {
                for (r, (s, (vii, vjj))) in sum.iter_mut().zip(vi.iter().zip(vj.iter())).enumerate()
                {
                    *s = vii + vjj;

                    if *s > max_single_pow[r] {
                        continue 'next_inner;
                    }
                }

                if let Some(p) = entries.get(&sum) {
                    mult_table.push((i, j, *p));
                }
            }
        }

        HyperDual {
            values,
            shape: Arc::new(DualShape {
                shape,
                max_pow,
                mult_table,
            }),
        }
    }
}

impl<T: Default> HyperDual<T> {
    /// Create a new dual with a given shape. If you already have a dual with the same shape,
    /// consider using methods such as [HyperDual::variable] to inherit the shape and floating point settings.
    pub fn new(shape: Vec<Vec<usize>>) -> Self {
        let values = (0..shape.len()).map(|_| T::default()).collect();
        Self::from_values(shape, values)
    }

    /// Create a new dual number structure for single derivatives with `num_vars` variables,
    pub fn new_single_derivative(num_vars: usize) -> Self {
        let mut shape = vec![];
        shape.push(vec![0; num_vars]);
        for i in 0..num_vars {
            let mut s = vec![0; num_vars];
            s[i] = 1;
            shape.push(s);
        }
        Self::new(shape)
    }
}

impl<T> DualNumber<T> for HyperDual<T> {
    fn values(&self) -> &[T] {
        &self.values
    }

    fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T> DualNumberStructure for HyperDual<T> {
    fn get_len(&self) -> usize {
        self.values.len()
    }

    fn get_shape(&self) -> Vec<&[usize]> {
        self.shape.shape.iter().map(|s| s.as_slice()).collect()
    }

    fn get_shape_component(&self, index: usize) -> Option<&[usize]> {
        self.shape.shape.get(index).map(Vec::as_slice)
    }

    fn get_multiplication_table(&self) -> &[(usize, usize, usize)] {
        &self.shape.mult_table
    }

    fn get_max_depth(&self) -> usize {
        self.shape.max_pow
    }
}

impl<T: Numeric> HyperDual<T> {
    fn single_derivative_index(&self, var: usize) -> usize {
        if var >= self.shape.shape[0].len() {
            panic!("No single derivative component for variable {}", var);
        }

        let fast_index = 1 + var;
        if fast_index < self.shape.shape.len()
            && self.shape.shape[fast_index]
                .iter()
                .enumerate()
                .all(|(i, p)| *p == if i == var { 1 } else { 0 })
        {
            return fast_index;
        }

        self.shape
            .shape
            .iter()
            .position(|component| {
                component
                    .iter()
                    .enumerate()
                    .all(|(i, p)| *p == if i == var { 1 } else { 0 })
            })
            .unwrap_or_else(|| panic!("No single derivative component for variable {}", var))
    }

    /// Create a new dual variable for the variable `var`, i.e. `value + 1*ε_var`,
    /// inheriting the floating point settings from `self`.
    #[allow(dead_code)]
    pub fn variable(&self, var: usize, value: T) -> Self {
        let mut values = vec![self.values[0].zero(); self.values.len()];
        values[0] = value;
        values[self.single_derivative_index(var)] = self.values[0].one();
        HyperDual {
            values,
            shape: self.shape.clone(),
        }
    }
}

impl<T: for<'a> std::ops::MulAssign<&'a T>> std::ops::Mul<&T> for HyperDual<T> {
    type Output = Self;

    fn mul(mut self, other: &T) -> Self::Output {
        for s in self.values.iter_mut() {
            *s *= other;
        }

        self
    }
}

impl<T: Numeric> std::fmt::Display for HyperDual<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        for (i, (v, s)) in self.values.iter().zip(&self.shape.shape).enumerate() {
            if i > 0 && i < self.values.len() {
                f.write_char('+')?;
            }
            f.write_char('(')?;
            std::fmt::Display::fmt(v, f)?;
            f.write_char(')')?;
            if i > 0 {
                f.write_char('*')?;
            }
            for (i, p) in s.iter().enumerate() {
                if *p > 0 {
                    f.write_char('ε')?;
                    std::fmt::Display::fmt(&i, f)?;
                    if *p > 1 {
                        f.write_fmt(format_args!("^{}", p))?;
                    }
                }
            }
        }

        Ok(())
    }
}

impl<T: Numeric> std::fmt::LowerExp for HyperDual<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        for (i, (v, s)) in self.values.iter().zip(&self.shape.shape).enumerate() {
            if i > 0 && i < self.values.len() {
                f.write_char('+')?;
            }
            f.write_char('(')?;
            std::fmt::LowerExp::fmt(v, f)?;
            f.write_char(')')?;
            if i > 0 {
                f.write_char('*')?;
            }
            for (i, p) in s.iter().enumerate() {
                if *p > 0 {
                    f.write_char('ε')?;
                    std::fmt::Display::fmt(&i, f)?;
                    if *p > 1 {
                        f.write_fmt(format_args!("^{}", p))?;
                    }
                }
            }
        }

        Ok(())
    }
}

impl<T: Numeric> PartialEq for HyperDual<T> {
    fn eq(&self, other: &Self) -> bool {
        // only compare the real part
        self.values[0].eq(&other.values[0])
    }
}

impl<T: Numeric + PartialOrd> PartialOrd for HyperDual<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.values[0].partial_cmp(&other.values[0])
    }
}

impl<T: Numeric> std::ops::Neg for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        let mut res = self.clone();
        for (s, o) in res.values.iter_mut().zip(self.values.into_iter()) {
            *s = -o;
        }
        res
    }
}

impl<T: Numeric> std::ops::Add<&HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: &Self) -> Self::Output {
        if self.shape != rhs.shape {
            if self.shape.shape.is_empty() {
                return rhs.clone() + self;
            }

            if !rhs.shape.shape.is_empty() {
                panic!(
                    "Cannot add dual numbers with different shapes: {:?} vs {:?}",
                    self.shape.shape, rhs.shape.shape
                );
            }
        }

        for (s, o) in self.values.iter_mut().zip(&rhs.values) {
            *s += o;
        }

        self
    }
}

impl<T: Numeric> std::ops::Add<HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: Self) -> Self::Output {
        if self.shape != rhs.shape {
            if self.shape.shape.is_empty() {
                return rhs + self;
            }

            if !rhs.shape.shape.is_empty() {
                panic!(
                    "Cannot add dual numbers with different shapes: {:?} vs {:?}",
                    self.shape.shape, rhs.shape.shape
                );
            }
        }

        for (s, o) in self.values.iter_mut().zip(rhs.values.into_iter()) {
            *s += o;
        }

        self
    }
}

impl<T: Numeric> std::ops::Sub<&HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: &Self) -> Self::Output {
        if self.shape != rhs.shape {
            if self.shape.shape.is_empty() {
                return -rhs.clone() + self;
            }

            if !rhs.shape.shape.is_empty() {
                panic!(
                    "Cannot subtract dual numbers with different shapes: {:?} vs {:?}",
                    self.shape.shape, rhs.shape.shape
                );
            }
        }

        for (s, o) in self.values.iter_mut().zip(&rhs.values) {
            *s -= o;
        }

        self
    }
}

impl<T: Numeric> std::ops::Sub<HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: Self) -> Self::Output {
        if self.shape != rhs.shape {
            if self.shape.shape.is_empty() {
                return -rhs + self;
            }

            if !rhs.shape.shape.is_empty() {
                panic!(
                    "Cannot subtract dual numbers with different shapes: {:?} vs {:?}",
                    self.shape.shape, rhs.shape.shape
                );
            }
        }

        for (s, o) in self.values.iter_mut().zip(rhs.values.into_iter()) {
            *s -= o;
        }

        self
    }
}

impl<T: Numeric> std::ops::Add<&T> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: &T) -> Self::Output {
        self.values[0] += rhs;
        self
    }
}

impl<T: Numeric> std::ops::Add<T> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: T) -> Self::Output {
        self.values[0] += rhs;
        self
    }
}

impl<T: Numeric> std::ops::Sub<&T> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: &T) -> Self::Output {
        self.values[0] -= rhs;
        self
    }
}

impl<T: Numeric> std::ops::Sub<T> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: T) -> Self::Output {
        self.values[0] -= rhs;
        self
    }
}

impl<T: Numeric> std::ops::Mul<&HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: &Self) -> Self::Output {
        if self.shape != rhs.shape {
            if self.shape.shape.is_empty() {
                // multiply a constant
                return rhs.clone() * &self.values[0];
            }

            if rhs.shape.shape.is_empty() {
                // multiply a constant
                return self * &rhs.values[0];
            }

            panic!(
                "Cannot multiply dual numbers with different shapes: {:?} vs {:?}",
                self.shape.shape, rhs.shape.shape
            );
        }

        let mut res = self.clone();

        for s in &mut res.values {
            *s *= rhs.values[0].clone();
        }

        // the compiler will (partially) unroll this
        for (si, oi, index) in self.shape.mult_table.iter() {
            unsafe {
                *res.values.get_unchecked_mut(*index) +=
                    self.values.get_unchecked(*si).clone() * rhs.values.get_unchecked(*oi);
            }
        }

        res
    }
}

impl<T: Numeric> std::ops::Mul<HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        self * &rhs
    }
}

impl<T: Numeric> std::ops::Div<&HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: &Self) -> Self::Output {
        use Numeric;
        self * rhs.inv()
    }
}

impl<T: Numeric> std::ops::Mul<T> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: T) -> Self::Output {
        self * &rhs
    }
}

impl<T: Numeric> std::ops::Div<&T> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: &T) -> Self::Output {
        self * rhs.inv()
    }
}

impl<T: Numeric> std::ops::Div<HyperDual<T>> for HyperDual<T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        use Numeric;
        self * rhs.inv()
    }
}

impl<T: Numeric> std::ops::AddAssign<&HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn add_assign(&mut self, rhs: &HyperDual<T>) {
        for (s, o) in self.values.iter_mut().zip(&rhs.values) {
            *s += o;
        }
    }
}

impl<T: Numeric> std::ops::AddAssign<HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn add_assign(&mut self, rhs: HyperDual<T>) {
        self.add_assign(&rhs)
    }
}

impl<T: Numeric> std::ops::SubAssign<&HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: &HyperDual<T>) {
        for (s, o) in self.values.iter_mut().zip(&rhs.values) {
            *s -= o;
        }
    }
}

impl<T: Numeric> std::ops::SubAssign<HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: HyperDual<T>) {
        self.sub_assign(&rhs)
    }
}

impl<T: Numeric> std::ops::AddAssign<&T> for HyperDual<T> {
    #[inline]
    fn add_assign(&mut self, rhs: &T) {
        self.values[0] += rhs;
    }
}

impl<T: Numeric> std::ops::AddAssign<T> for HyperDual<T> {
    #[inline]
    fn add_assign(&mut self, rhs: T) {
        self.values[0] += rhs;
    }
}

impl<T: Numeric> std::ops::SubAssign<&T> for HyperDual<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: &T) {
        self.values[0] -= rhs;
    }
}

impl<T: Numeric> std::ops::SubAssign<T> for HyperDual<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: T) {
        self.values[0] -= rhs;
    }
}

impl<T: Numeric> std::ops::MulAssign<&HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: &HyperDual<T>) {
        *self = self.clone() * rhs.clone();
    }
}

impl<T: Numeric> std::ops::MulAssign<HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: HyperDual<T>) {
        *self = self.clone() * rhs;
    }
}

impl<T: Numeric> std::ops::DivAssign<&HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn div_assign(&mut self, rhs: &HyperDual<T>) {
        use Numeric;
        *self = rhs.inv() * &*self;
    }
}

impl<T: Numeric> std::ops::DivAssign<HyperDual<T>> for HyperDual<T> {
    #[inline]
    fn div_assign(&mut self, rhs: HyperDual<T>) {
        use Numeric;
        *self = rhs.inv() * &*self;
    }
}

impl<T: Numeric> Numeric for HyperDual<T> {
    #[inline]
    fn is_exact_zero(&self) -> bool {
        self.values.iter().all(|value| value.is_exact_zero())
    }

    #[inline]
    fn is_self_conjugate(&self) -> bool {
        self.values.iter().all(|value| value.is_self_conjugate())
    }

    #[inline]
    fn real_sign(&self) -> Option<std::cmp::Ordering> {
        if !self.is_self_conjugate() {
            return None;
        }
        let sign = self.values[0].real_sign()?;
        if sign == std::cmp::Ordering::Equal
            && !self
                .values
                .iter()
                .all(|value| value.real_sign() == Some(std::cmp::Ordering::Equal))
        {
            return None;
        }
        Some(sign)
    }

    #[inline(always)]
    fn conj(&self) -> Self {
        // assume variable is real
        let mut r = self.clone();
        for x in &mut r.values {
            *x = x.conj();
        }
        r
    }

    fn nan(&self) -> Option<Self> {
        Some(Self {
            values: self
                .values
                .iter()
                .map(Numeric::nan)
                .collect::<Option<_>>()?,
            shape: self.shape.clone(),
        })
    }

    #[inline]
    fn set_from(&mut self, other: &Self) {
        for (a, b) in self.values.iter_mut().zip(&other.values) {
            a.set_from(b);
        }
    }

    #[inline(always)]
    fn mul_add(&self, a: &Self, b: &Self) -> Self {
        self.clone() * a + b
    }

    #[inline(always)]
    fn neg(&self) -> Self {
        -self.clone()
    }

    #[inline(always)]
    fn zero(&self) -> Self {
        HyperDual {
            values: vec![self.values[0].zero(); self.values.len()],
            shape: self.shape.clone(),
        }
    }

    #[inline(always)]
    fn new_zero() -> Self {
        HyperDual {
            values: vec![T::new_zero()],
            shape: Arc::new(DualShape {
                shape: vec![],
                max_pow: 0,
                mult_table: vec![],
            }),
        }
    }

    #[inline(always)]
    fn one(&self) -> Self {
        let mut res = self.zero();
        res.values[0] = res.values[0].one();
        res
    }

    #[inline]
    fn pow(&self, e: u64) -> Self {
        if e == 0 {
            return self.one();
        }
        // TODO: use binary exponentiation
        let mut res = self.clone();
        for _ in 1..e {
            res = res.clone() * self;
        }
        res
    }

    #[inline(always)]
    fn inv(&self) -> Self {
        let e = self.values[0].inv();
        let mut r = self.clone() * &e;
        r.values[0] = r.values[0].zero();

        let mut accum = r.one();
        let mut res = r.one();

        for i in 1..self.shape.max_pow + 1 {
            accum *= &r;
            if i % 2 == 0 {
                res += accum.clone()
            } else {
                res -= accum.clone()
            }
        }

        res * &e
    }

    #[inline(always)]
    fn from_usize(&self, a: usize) -> Self {
        let mut res = self.zero();
        res.values[0] = res.values[0].from_usize(a);
        res
    }

    #[inline(always)]
    fn from_i64(&self, a: i64) -> Self {
        let mut res = self.zero();
        res.values[0] = res.values[0].from_i64(a);
        res
    }

    #[inline(always)]
    fn get_precision(&self) -> u32 {
        self.values[0].get_precision()
    }

    #[inline(always)]
    fn set_precision(&mut self, precision: u32) {
        for value in &mut self.values {
            value.set_precision(precision);
        }
    }

    #[inline(always)]
    fn get_epsilon(&self) -> f64 {
        self.values[0].get_epsilon()
    }

    #[inline(always)]
    fn fixed_precision(&self) -> bool {
        self.values[0].fixed_precision()
    }

    fn sample_unit<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Self {
        let mut res = self.zero();
        res.values[0] = self.values[0].sample_unit(rng);
        res
    }

    #[inline(always)]
    fn is_fully_zero(&self) -> bool {
        self.values.iter().all(|v| v.is_fully_zero())
    }
}

impl<T: Scalar> Scalar for HyperDual<T> {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        self.values[0].is_zero()
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        self.values[0].is_one()
    }

    #[inline(always)]
    fn is_finite(&self) -> bool {
        self.values[0].is_finite()
    }

    #[inline(always)]
    fn from_rational(&self, rat: &Rational) -> Self {
        let mut res = self.zero();
        res.values[0] = self.values[0].from_rational(rat);
        res
    }
}

impl<T: Constructible> Constructible for HyperDual<T> {
    #[inline(always)]
    fn new_one() -> Self {
        let mut res = <Self as Numeric>::new_zero();
        res.values[0] = T::new_one();
        res
    }

    #[inline(always)]
    fn new_from_usize(a: usize) -> Self {
        let mut res = <Self as Numeric>::new_zero();
        res.values[0] = T::new_from_usize(a);
        res
    }

    #[inline(always)]
    fn new_from_i64(a: i64) -> Self {
        let mut res = <Self as Numeric>::new_zero();
        res.values[0] = T::new_from_i64(a);
        res
    }

    #[inline(always)]
    fn new_sample_unit<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        let mut res = <Self as Numeric>::new_zero();
        res.values[0] = T::new_sample_unit(rng);
        res
    }
}

impl<T: ElementaryFunctions> ElementaryFunctions for HyperDual<T> {
    #[inline(always)]
    fn pi(&self) -> Self {
        let mut res = self.zero();
        res.values[0] = self.values[0].pi();
        res
    }

    #[inline(always)]
    fn e(&self) -> Self {
        let mut res = self.zero();
        res.values[0] = self.values[0].e();
        res
    }

    #[inline(always)]
    fn euler(&self) -> Self {
        let mut res = self.zero();
        res.values[0] = self.values[0].euler();
        res
    }

    #[inline(always)]
    fn phi(&self) -> Self {
        let mut res = self.zero();
        res.values[0] = self.values[0].phi();
        res
    }

    #[inline(always)]
    fn i(&self) -> Option<Self> {
        let mut res = self.zero();
        res.values[0] = self.values[0].i()?;
        Some(res)
    }

    #[inline(always)]
    fn norm(&self) -> Self {
        // A real Taylor series has norm +/-self away from zero. Check every
        // component: a real primal may have complex derivatives.
        if self.is_self_conjugate() {
            match self.values[0].real_sign() {
                Some(std::cmp::Ordering::Greater) => return self.clone(),
                Some(std::cmp::Ordering::Less) => return -self.clone(),
                _ => {}
            }
        }

        let n = self.values[0].norm();
        if self.is_exact_zero() {
            let mut result = self.clone();
            result.values[0] = n;
            return result;
        }

        // Normalize before forming the squared norm, preserving the scalar
        // norm's range while differentiating complex coefficients correctly.
        let normalized = self.clone() * &n.inv();
        let mut squared = normalized.norm_squared();
        squared.values[0] = n.one();
        let mut result = squared.sqrt() * &n;
        result.values[0] = n;
        result
    }

    #[inline(always)]
    fn sqrt(&self) -> Self {
        use Numeric;
        let e = self.values[0].sqrt();

        let norm = self.values[0].inv(); // TODO: check 0
        let mut r = self.clone() * &norm;
        r.values[0] = self.values[0].zero();

        let mut accum = self.one();
        let mut res = self.one();
        let mut num = self.values[0].one();

        let mut scale = 1;
        for p in 1..self.shape.max_pow + 1 {
            scale *= p;
            num = num.clone() * (num.from_usize(2).inv() - &num.from_usize(p as usize - 1));
            accum *= &r;
            res += accum.clone() * &num * &num.from_usize(scale).inv();
        }

        res * &e
    }

    #[inline(always)]
    fn log(&self) -> Self {
        let e = self.values[0].log();

        let norm = self.values[0].inv(); // TODO: check 0
        let mut r = self.clone() * &norm;
        r.values[0] = self.values[0].zero();

        let mut accum = r.clone();
        let mut res = self.one();
        res.values[0] = e.clone();

        let mut scale = -1;
        for p in 1..self.shape.max_pow + 1 {
            scale *= -1;
            res += accum.clone() * &e.from_i64(p as i64 * scale).inv();
            accum *= &r;
        }

        res
    }

    #[inline(always)]
    fn exp(&self) -> Self {
        let e = self.values[0].exp();
        let mut res = self.one();

        let mut r = self.clone();
        r.values[0] = self.values[0].zero();
        let mut accum = self.one();
        let mut scale = 1;
        for p in 0..self.shape.max_pow {
            scale *= p + 1;
            accum *= &r; // TODO: many multiplications with 0
            res += accum.clone() * &e.from_usize(scale).inv();
        }

        res * &e
    }

    #[inline]
    fn expm1(&self) -> Self {
        let e = self.values[0].exp();
        let mut r = self.clone();
        r.values[0] = self.values[0].zero();
        let mut term = self.one();
        let mut result = self.zero();
        for order in 1..=self.shape.max_pow {
            term *= &r;
            term = term * &e.from_usize(order).inv();
            result += term.clone();
        }
        result = result * &e;
        result.values[0] = self.values[0].expm1();
        result
    }

    #[inline]
    fn sin_cos(&self) -> (Self, Self) {
        let (s, c) = self.values[0].sin_cos();
        let mut r = self.clone();
        r.values[0] = self.values[0].zero();
        let mut term = self.one();
        let mut sine = self.zero();
        let mut cosine = self.zero();
        sine.values[0] = s.clone();
        cosine.values[0] = c.clone();
        for order in 1..=self.shape.max_pow {
            term *= &r;
            term = term * &s.from_usize(order).inv();
            match order % 4 {
                0 => {
                    sine += term.clone() * &s;
                    cosine += term.clone() * &c;
                }
                1 => {
                    sine += term.clone() * &c;
                    cosine -= term.clone() * &s;
                }
                2 => {
                    sine -= term.clone() * &s;
                    cosine -= term.clone() * &c;
                }
                _ => {
                    sine -= term.clone() * &c;
                    cosine += term.clone() * &s;
                }
            }
        }
        sine.values[0] = s;
        cosine.values[0] = c;
        (sine, cosine)
    }

    #[inline(always)]
    fn sin(&self) -> Self {
        let s = self.values[0].sin();
        let c = self.values[0].cos();

        let mut p = self.clone();
        p.values[0] = self.values[0].zero();

        let mut e = self.one();
        e.values[0] = s.clone();
        let mut sp = p.clone();
        let mut scale = 1;
        for i in 1..self.shape.max_pow + 1 {
            scale *= i;
            let mut b = if i % 2 == 1 { c.clone() } else { s.clone() };

            if i % 4 >= 2 {
                b = b.neg();
            }

            let s = sp.clone() * &b * &e.from_usize(scale).inv();

            sp *= &p;

            e += s;
        }

        e
    }

    #[inline(always)]
    fn cos(&self) -> Self {
        let s = self.values[0].sin();
        let c = self.values[0].cos();

        let mut p = self.clone();
        p.values[0] = self.values[0].zero();

        let mut e = self.one();
        e.values[0] = c.clone();
        let mut sp = p.clone();
        let mut scale = 1;
        for i in 1..self.shape.max_pow + 1 {
            scale *= i;
            let mut b = if i % 2 == 1 { s.clone() } else { -c.clone() };

            if i % 4 < 2 {
                b = b.neg();
            }

            let s = sp.clone() * &b * &e.from_usize(scale).inv();

            sp *= &p;

            e += s;
        }

        e
    }

    #[inline(always)]
    fn tan(&self) -> Self {
        // TODO: improve
        self.sin() / self.cos()
    }

    #[inline(always)]
    fn asin(&self) -> Self {
        unimplemented!()
    }

    #[inline(always)]
    fn acos(&self) -> Self {
        unimplemented!()
    }

    #[inline(always)]
    fn atan2(&self, _x: &Self) -> Self {
        unimplemented!()
    }

    #[inline(always)]
    fn sinh(&self) -> Self {
        let s = self.values[0].sinh();
        let c = self.values[0].cosh();

        let mut p = self.clone();
        p.values[0] = self.values[0].zero();

        let mut e = self.one();
        e.values[0] = s.clone();
        let mut sp = p.clone();
        let mut scale = 1;
        for i in 1..self.shape.max_pow + 1 {
            scale *= i;
            let b = if i % 2 == 1 { &c } else { &s };

            let s = sp.clone() * b * &e.from_usize(scale).inv();

            sp *= &p;

            e += s;
        }

        e
    }

    #[inline(always)]
    fn cosh(&self) -> Self {
        let s = self.values[0].sinh();
        let c = self.values[0].cosh();

        let mut p = self.clone();
        p.values[0] = self.values[0].zero();

        let mut e = self.one();
        e.values[0] = c.clone();
        let mut sp = p.clone();
        let mut scale = 1;
        for i in 1..self.shape.max_pow + 1 {
            scale *= i;
            let b = if i % 2 == 1 { &s } else { &c };

            let s = sp.clone() * b * &e.from_usize(scale).inv();

            sp *= &p;

            e += s;
        }

        e
    }

    #[inline(always)]
    fn tanh(&self) -> Self {
        self.sinh() / self.cosh()
    }

    #[inline(always)]
    fn asinh(&self) -> Self {
        unimplemented!()
    }

    #[inline(always)]
    fn acosh(&self) -> Self {
        unimplemented!()
    }

    #[inline(always)]
    fn atanh(&self) -> Self {
        unimplemented!()
    }

    #[inline]
    fn powf(&self, e: &Self) -> Self {
        // TODO: improve
        (self.log() * e).exp()
    }
}

#[cfg(test)]
mod test {
    use crate::domains::{
        dual::HyperDual,
        float::{ElementaryFunctions, Numeric},
        rational::Rational,
    };

    create_hyperdual_from_depths!(Dual, [1, 2, 3]);
    create_hyperdual_from_components!(ReorderedDual, [[0, 0], [0, 1], [1, 0]]);

    create_hyperdual_from_components!(PowerDual, [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1]]);

    #[test]
    fn integer_powers_preserve_components_precision_and_shape() {
        use super::DualNumberStructure;
        use crate::domains::float::{Complex, Float, Scalar};

        fn carriers<T: ElementaryFunctions + Scalar>(prototype: T)
        where
            Complex<T>: ElementaryFunctions,
        {
            for primal in [0, 2] {
                let values = [primal, 1, 3, 5, 7]
                    .map(|v| Complex::new(prototype.zero(), prototype.from_i64(v)));
                let fixed = PowerDual {
                    values: values.clone(),
                };
                let dynamic = HyperDual::from_values(
                    vec![vec![0, 0], vec![1, 0], vec![0, 1], vec![2, 0], vec![1, 1]],
                    values.to_vec(),
                );
                for power in 0..=3 {
                    let fixed_result = fixed.pow(power);
                    let dynamic_result = dynamic.pow(power);
                    assert_eq!(
                        fixed_result.values.as_slice(),
                        dynamic_result.values.as_slice()
                    );
                    assert_eq!(fixed_result.get_shape(), fixed.get_shape());
                    assert_eq!(dynamic_result.get_shape(), dynamic.get_shape());
                    if power == 0 {
                        assert_eq!(fixed_result.values, fixed.one().values);
                        assert_eq!(dynamic_result.values, dynamic.one().values);
                    } else if power == 1 {
                        assert_eq!(fixed_result.values, values);
                    }
                    for actual in &fixed_result.values {
                        assert_eq!(actual.re.get_precision(), prototype.get_precision());
                        assert_eq!(actual.im.get_precision(), prototype.get_precision());
                    }
                }
            }
        }
        carriers(0.);
        carriers(Float::new(192));
    }

    #[test]
    fn real_functions() {
        let x = Dual::<f64> {
            values: [
                0.2, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16., 17., 18.,
                19., 20., 21., 22., 23., 24.,
            ],
        };

        fn approx_eq(a: Dual<f64>, b: &Dual<f64>) -> bool {
            for (a, b) in a.values.iter().zip(b.values.iter()) {
                if (a - b).abs() / (a + b) > 1e-10
                    && (*a != 0. || *b > 1e-10)
                    && (*b != 0. || *a > 1e-10)
                {
                    return false;
                }
            }

            true
        }

        assert!(approx_eq(x.sqrt() * x.sqrt(), &x));
        assert!(approx_eq(x.log().exp(), &x));
        assert!(approx_eq(x.exp().log(), &x));
        assert!(approx_eq(x.sin() * x.sin() + x.cos() * x.cos(), &x.one()));
        assert!(approx_eq((-x.clone()).norm(), &x.norm()));
        assert!(approx_eq(
            x.cosh() * x.cosh() - x.sinh() * x.sinh(),
            &x.one()
        ));
        assert_eq!(x.cosh() * x.cosh() - x.sinh() * x.sinh(), x.one());
    }

    #[test]
    fn dual_inv() {
        let x = Dual::<Rational>::new_variable(0, (1, 1).into());
        let y = Dual::new_variable(1, (2, 1).into());
        let z = Dual::new_variable(2, (3, 1).into());

        let t3 = x * y * z;
        let one = t3.clone() * t3.inv();

        assert_eq!(one, t3.one());
    }

    #[test]
    #[should_panic(expected = "Dual shape is not ancestor-closed")]
    fn bad_shape() {
        HyperDual::<f64>::from_values(
            vec![vec![0, 0, 0], vec![1, 0, 0], vec![1, 1, 0]],
            vec![2., 1., 3.],
        );
    }

    #[test]
    fn reordered_single_derivative_indices() {
        let static_x = ReorderedDual::<f64>::new_variable(0, 2.);
        let static_y = ReorderedDual::<f64>::new_variable(1, 3.);

        assert_eq!(static_x.values, [2., 0., 1.]);
        assert_eq!(static_y.values, [3., 1., 0.]);

        let dual = HyperDual::<f64>::from_values(
            vec![vec![0, 0], vec![0, 1], vec![1, 0]],
            vec![0., 0., 0.],
        );
        let runtime_x = dual.variable(0, 2.);
        let runtime_y = dual.variable(1, 3.);

        assert_eq!(runtime_x.values, [2., 0., 1.]);
        assert_eq!(runtime_y.values, [3., 1., 0.]);
    }

    #[test]
    fn generic_component_views_preserve_static_and_dynamic_shapes() {
        use super::{DualNumber, DualNumberStructure};

        fn update(dual: &mut impl DualNumber<f64>) {
            assert_eq!(dual.values(), &[2., 0., 1.]);
            assert_eq!(dual.get_shape(), &[&[0, 0][..], &[0, 1], &[1, 0]]);
            dual.values_mut()[1] = 7.;
            assert_eq!(dual.values(), &[2., 7., 1.]);
        }
        let mut static_dual = ReorderedDual::<f64>::new_variable(0, 2.);
        let mut dynamic_dual =
            HyperDual::from_values(vec![vec![0, 0], vec![0, 1], vec![1, 0]], vec![2., 0., 1.]);
        update(&mut static_dual);
        update(&mut dynamic_dual);
        assert_eq!(static_dual.values(), dynamic_dual.values());
        assert_eq!(static_dual.get_shape(), dynamic_dual.get_shape());
    }

    #[test]
    fn runtime_dual() {
        let x = HyperDual::<f64>::from_values(
            vec![
                vec![0, 0, 0],
                vec![1, 0, 0],
                vec![0, 1, 0],
                vec![0, 0, 1],
                vec![1, 1, 0],
                vec![0, 2, 0],
                vec![1, 0, 1],
                vec![0, 1, 1],
                vec![0, 0, 2],
                vec![1, 2, 0],
                vec![1, 1, 1],
                vec![0, 2, 1],
                vec![1, 0, 2],
                vec![0, 1, 2],
                vec![0, 0, 3],
                vec![1, 2, 1],
                vec![1, 1, 2],
                vec![0, 2, 2],
                vec![1, 0, 3],
                vec![0, 1, 3],
                vec![1, 2, 2],
                vec![1, 1, 3],
                vec![0, 2, 3],
                vec![1, 2, 3],
            ],
            vec![
                0.2, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16., 17., 18.,
                19., 20., 21., 22., 23., 24.,
            ],
        );

        fn approx_eq(a: HyperDual<f64>, b: &HyperDual<f64>) -> bool {
            for (a, b) in a.values.iter().zip(b.values.iter()) {
                if (a - b).abs() / (a + b) > 1e-10
                    && (*a != 0. || *b > 1e-10)
                    && (*b != 0. || *a > 1e-10)
                {
                    return false;
                }
            }

            true
        }

        assert!(approx_eq(x.sqrt() * x.sqrt(), &x));
        assert!(approx_eq(x.log().exp(), &x));
        assert!(approx_eq(x.exp().log(), &x));
        assert!(approx_eq(x.sin() * x.sin() + x.cos() * x.cos(), &x.one()));
        assert!(approx_eq((-x.clone()).norm(), &x.norm()));
        assert!(approx_eq(
            x.cosh() * x.cosh() - x.sinh() * x.sinh(),
            &x.one()
        ));
        assert_eq!(x.cosh() * x.cosh() - x.sinh() * x.sinh(), x.one());
    }
}

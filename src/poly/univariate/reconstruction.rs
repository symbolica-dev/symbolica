//! Rational reconstruction from polynomial residues and Taylor coefficients.

use super::{Dense, Field, Ring, UnivariatePolynomial};

/// Result of Cauchy rational reconstruction modulo an arbitrary univariate polynomial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CauchyApproximant<F: Ring> {
    /// Reconstructed numerator polynomial `n(x)` with `deg(n) <= deg_n`.
    pub numerator: UnivariatePolynomial<F>,
    /// Monic reconstructed denominator polynomial `d(x)` with `deg(d) <= deg_d`
    /// and `gcd(n, d) = 1`.
    pub denominator: UnivariatePolynomial<F>,
    /// Degree surplus beyond the minimal uniqueness bound:
    /// `modulus.degree() - (deg(n) + deg(d) + 1)`.
    pub surplus: usize,
    /// Dimension of the degree-bounded linear solution space
    /// `{(u, v) : deg(u) <= deg_n, deg(v) <= deg_d, u == f * v (mod modulus)}`.
    /// The solutions are the polynomial multiples of the reduced pair within the bounds.
    pub kernel_dim: usize,
}

/// Surplus and ambiguity diagnostics for a Padé approximant reconstructed modulo `x^order`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadeInfo {
    /// Known orders beyond the sum of the two degrees plus one.
    pub surplus: usize,
    /// Best surplus among the other convergents with `denominator(0) != 0`.
    pub runner_up_surplus: Option<usize>,
    /// `(surplus, denominator valuation)` of the highest-scoring rejected
    /// convergent with `denominator(0) == 0`, if it matched or beat the winner.
    /// Equal scores keep the first such convergent.
    pub pole_at_origin: Option<(usize, usize)>,
}

impl PadeInfo {
    /// Whether another admissible convergent tied the winning surplus.
    #[inline]
    pub fn has_tie(&self) -> bool {
        self.runner_up_surplus == Some(self.surplus)
    }

    /// Whether a rejected denominator vanishing at zero matched or beat the winner.
    #[inline]
    pub fn has_pole_at_origin(&self) -> bool {
        self.pole_at_origin.is_some()
    }
}

/// A reduced Padé approximant and the number of unused reconstruction orders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadeApproximant<F: Ring> {
    /// Numerator in the input variable.
    pub numerator: UnivariatePolynomial<F>,
    /// Denominator in the input variable, normalized at the expansion point.
    pub denominator: UnivariatePolynomial<F>,
    /// Known orders beyond the sum of the two degrees plus one. For series,
    /// this is measured before restoring the Laurent shift. Zero is tight.
    /// Even a large surplus can arise by chance in a finite prefix.
    pub surplus: usize,
    /// Best surplus among the other convergents with `denominator(0) != 0`.
    pub runner_up_surplus: Option<usize>,
    /// `(surplus, denominator valuation)` of the highest-scoring rejected
    /// convergent with `denominator(0) == 0`, if it matched or beat the winner.
    /// Equal scores keep the first such convergent.
    pub pole_at_origin: Option<(usize, usize)>,
}

impl<F: Ring> PadeApproximant<F> {
    /// Return the surplus and ambiguity metadata as a [`PadeInfo`].
    #[inline]
    pub fn info(&self) -> PadeInfo {
        PadeInfo {
            surplus: self.surplus,
            runner_up_surplus: self.runner_up_surplus,
            pole_at_origin: self.pole_at_origin,
        }
    }

    /// Whether another admissible convergent tied the winning surplus.
    #[inline]
    pub fn has_tie(&self) -> bool {
        self.info().has_tie()
    }

    /// Whether a rejected denominator vanishing at zero matched or beat the winner.
    #[inline]
    pub fn has_pole_at_origin(&self) -> bool {
        self.info().has_pole_at_origin()
    }
}

impl<F: Field> UnivariatePolynomial<F> {
    /// Reconstruct a rational function from the coefficients below `t^order`
    /// by maximal-quotient rational reconstruction. Missing coefficients are zero.
    ///
    /// Among admissible Euclidean convergents, choose the one with greatest
    /// surplus, breaking ties by smallest denominator degree. The denominator
    /// has constant term one. Returns `None` for order zero. A zero prefix
    /// yields `0/1` with surplus `order - 1`.
    ///
    /// A pole diagnostic describes a rejected candidate. The initial
    /// polynomial over one is always admissible for positive order.
    /// Use the surplus to decide when to check the result at a fresh point
    /// or against additional coefficients.
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let s = UnivariatePolynomial::from_coefficients(
    ///     &Q, vec![1.into(), 2.into(), 2.into(), 2.into(), 2.into()], PolyVariable::from(symbol!("t")).into(),
    /// );
    /// let p = s.rational_reconstruct_mod_pow(5).filter(|p| p.surplus >= 2).unwrap();
    /// assert_eq!(p.numerator.coefficients(), &[Rational::from(1), Rational::from(1)]);
    /// assert_eq!(p.denominator.coefficients(), &[Rational::from(1), Rational::from(-1)]);
    /// ```
    pub fn rational_reconstruct_mod_pow(&self, order: usize) -> Option<PadeApproximant<F>> {
        self.pade_approximant(order, None)
    }

    /// Compute the Padé approximant with numerator degree at most `deg_n`
    /// and denominator degree at most `deg_d`, using the first
    /// `deg_n + deg_d + 1` coefficients. The denominator has constant term one.
    /// Returns `None` if no such pair exists or the order overflows.
    /// There is at most one admissible convergent within these bounds, so
    /// both the runner-up and pole diagnostics are `None` on success.
    pub fn rational_approximant(&self, deg_n: usize, deg_d: usize) -> Option<PadeApproximant<F>> {
        let order = deg_n.checked_add(deg_d)?.checked_add(1)?;
        self.pade_approximant(order, Some(deg_n))
    }

    /// Reconstruct a rational function `n(x) / d(x)` modulo an arbitrary nonzero
    /// polynomial `modulus` via the Cauchy extended Euclidean algorithm.
    ///
    /// Finds `(n, d)` with `d` monic, `deg(n) <= deg_n`, `deg(d) <= deg_d`,
    /// `gcd(n, d) = 1`, `gcd(d, modulus) = 1`, and `n(x) ≡ self(x) * d(x) (mod modulus)`.
    ///
    /// Returns `None` if `modulus` is zero or constant, if `modulus.degree() <= deg_n + deg_d`
    /// (insufficient modulus degree to uniquely determine `(n, d)`), if no EEA step satisfies
    /// the degree bounds, or if `gcd(n, d) != 1` (equivalently `gcd(d, modulus) != 1`).
    ///
    /// For sampled data use the interpolant as `self` and the product of
    /// the linear factors at the nodes as `modulus`. Coprimality ensures
    /// that the denominator is nonzero at every node.
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// // Samples of 1/(x+1) at 0, 1, 2.
    /// let mut p = NewtonInterpolator::new(&Q);
    /// for x in 0..3 {
    ///     p.push(x.into(), Rational::from((1, x + 1))).unwrap();
    /// }
    /// let (values, master) = p.into_parts();
    /// let poly = |c| UnivariatePolynomial::from_coefficients(
    ///     &Q, c, PolyVariable::Temporary(0).into(),
    /// );
    /// let result = poly(values).rational_reconstruct_mod(&poly(master), 0, 1).unwrap();
    /// assert_eq!(result.numerator.coefficients(), [1]);
    /// assert_eq!(result.denominator.coefficients(), [1, 1]);
    /// assert_eq!(result.surplus, 1);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `self` and `modulus` use different coefficient rings or variables.
    pub fn rational_reconstruct_mod(
        &self,
        modulus: &Self,
        deg_n: usize,
        deg_d: usize,
    ) -> Option<CauchyApproximant<F>> {
        assert_eq!(self.ring, modulus.ring, "incompatible coefficient fields");
        assert_eq!(self.variable, modulus.variable, "incompatible variables");
        if deg_n.checked_add(deg_d)? >= modulus.degree() {
            return None;
        }
        self.reconstruct_residue(
            self.coefficients.clone(),
            modulus.coefficients.clone(),
            deg_n,
            deg_d,
        )
    }

    // Take ownership of the two Newton buffers when reconstructing a sampled row.
    pub(in crate::poly) fn reconstruct_residue(
        &self,
        mut residue: Vec<F::Element>,
        modulus: Vec<F::Element>,
        deg_n: usize,
        deg_d: usize,
    ) -> Option<CauchyApproximant<F>> {
        let order = modulus.len() - 1;
        debug_assert!(deg_n + deg_d < order);
        let dense = Dense { field: &self.ring };
        if residue.len() >= modulus.len() {
            dense.remainder(&mut residue, &modulus);
        }
        let mut row = dense.bounded(modulus, residue, deg_n, deg_d)?;
        // The determinant of successive rows is a unit times the modulus.
        // Thus any common factor divides the modulus. Cancelling it could
        // destroy the congruence, e.g. at one of the interpolation nodes.
        if row.b.len() > 1 && dense.gcd_monic(row.r.clone(), row.b.clone()).len() != 1 {
            return None;
        }

        let n = row.r.len().saturating_sub(1);
        let d = row.b.len() - 1;
        dense.normalize(&mut row.b, d, &mut row.r);
        // Cross products have degree < order, so every solution is a
        // polynomial multiple of this reduced pair. Zero only limits d.
        let slack = if row.r.is_empty() {
            deg_d
        } else {
            (deg_n - n).min(deg_d - d)
        };
        Some(CauchyApproximant {
            numerator: Self::from_coefficients(&self.ring, row.r, self.variable.clone()),
            denominator: Self::from_coefficients(&self.ring, row.b, self.variable.clone()),
            surplus: order - n - d - 1,
            kernel_dim: slack + 1,
        })
    }

    /// Reconstruct directly from ascending coefficients, without a variable.
    /// Returns the numerator, denominator and diagnostics with the same
    /// truncation and zero padding as [`Self::rational_reconstruct_mod_pow`].
    /// The zero numerator is represented by an empty vector.
    pub fn rational_reconstruct_coefficients(
        field: &F,
        coefficients: &[F::Element],
        order: usize,
    ) -> Option<(Vec<F::Element>, Vec<F::Element>, PadeInfo)> {
        let (row, info) = Dense { field }.pade(coefficients, order, None)?;
        Some((row.r, row.b, info))
    }

    fn pade_approximant(&self, order: usize, bound: Option<usize>) -> Option<PadeApproximant<F>> {
        let (row, info) = Dense { field: &self.ring }.pade(&self.coefficients, order, bound)?;
        Some(PadeApproximant {
            numerator: Self::from_coefficients(&self.ring, row.r, self.variable.clone()),
            denominator: Self::from_coefficients(&self.ring, row.b, self.variable.clone()),
            surplus: info.surplus,
            runner_up_surplus: info.runner_up_surplus,
            pole_at_origin: info.pole_at_origin,
        })
    }
}

// One extended Euclidean row: r = b * input (mod modulus).
#[derive(Clone)]
struct Row<E> {
    r: Vec<E>,
    b: Vec<E>,
}

impl<F: Field> Dense<'_, F> {
    fn advance(&self, prev: &mut Row<F::Element>, cur: &mut Row<F::Element>) {
        // Limit coefficient growth over Q. In finite fields scale only the
        // quotient terms, which are usually much shorter than the entire row.
        if self.field.size().is_none() {
            let degree = cur.r.len() - 1;
            self.normalize(&mut cur.r, degree, &mut cur.b);
        }
        let gap = prev.r.len() - cur.r.len();
        prev.b.resize(cur.b.len() + gap, self.field.zero());
        self.divide(&mut prev.r, &cur.r, |shift, q| {
            for (a, b) in prev.b[shift..].iter_mut().zip(&cur.b) {
                self.field.sub_mul_assign(a, b, q);
            }
        });
        std::mem::swap(prev, cur);
    }

    fn bounded(
        &self,
        modulus: Vec<F::Element>,
        residue: Vec<F::Element>,
        deg_n: usize,
        deg_d: usize,
    ) -> Option<Row<F::Element>> {
        let mut cur = Row {
            r: residue,
            b: vec![self.field.one()],
        };
        let mut prev = Row {
            r: modulus,
            b: Vec::new(),
        };
        while cur.r.len() > deg_n + 1 {
            // The next denominator has degree deg(modulus) - deg(cur.r).
            // Once the numerator fits, all further denominators are too large.
            if cur.b.len() + (prev.r.len() - cur.r.len()) > deg_d + 1 {
                return None;
            }
            self.advance(&mut prev, &mut cur);
            if cur.r.is_empty() {
                return None;
            }
        }
        Some(cur)
    }

    fn pade(
        &self,
        coefficients: &[F::Element],
        order: usize,
        bound: Option<usize>,
    ) -> Option<(Row<F::Element>, PadeInfo)> {
        let last = order.checked_sub(1)?;
        let mut input = coefficients[..order.min(coefficients.len())].to_vec();
        self.truncate(&mut input);
        let degree = input.len().saturating_sub(1);
        let mut info = PadeInfo {
            surplus: last - degree,
            runner_up_surplus: None,
            pole_at_origin: None,
        };

        // A strict first winner needs no further denominators. In particular,
        // a short polynomial can be supplied with arbitrarily many implicit zeros.
        if bound.map_or(order - degree > degree, |n| degree <= n) {
            if bound.is_none() && degree > 0 {
                info.runner_up_surplus = self.polynomial_runner_up(&input, order);
            }
            return Some((
                Row {
                    r: input,
                    b: vec![self.field.one()],
                },
                info,
            ));
        }
        let mut modulus = Vec::new();
        modulus.try_reserve_exact(order.checked_add(1)?).ok()?;
        modulus.resize(order, self.field.zero());
        modulus.push(self.field.one());
        if let Some(n) = bound {
            let mut row = self.bounded(modulus, input, n, last - n)?;
            if self.field.is_zero(&row.b[0]) {
                return None;
            }
            info.surplus = last - (row.r.len() - 1) - (row.b.len() - 1);
            self.normalize(&mut row.b, 0, &mut row.r);
            return Some((row, info));
        }

        let mut prev = Row {
            r: modulus,
            b: Vec::new(),
        };
        let mut cur = Row {
            r: input,
            b: vec![self.field.one()],
        };
        let mut best = cur.clone();
        loop {
            self.advance(&mut prev, &mut cur);
            if cur.r.is_empty() {
                break;
            }
            // deg(b) = order - deg(prev.r), so the quotient gap equals
            // one plus the surplus. Earlier rows have smaller denominators.
            let surplus = prev.r.len() - cur.r.len() - 1;
            if self.field.is_zero(&cur.b[0]) {
                if surplus >= info.surplus && info.pole_at_origin.is_none_or(|(s, _)| surplus > s) {
                    let valuation = cur.b.iter().take_while(|c| self.field.is_zero(c)).count();
                    info.pole_at_origin = Some((surplus, valuation));
                }
            } else if surplus > info.surplus {
                info.runner_up_surplus = Some(info.surplus);
                info.surplus = surplus;
                best.clone_from(&cur);
            } else {
                info.runner_up_surplus = Some(surplus.max(info.runner_up_surplus.unwrap_or(0)));
            }

            // All remaining gaps sum to at most the current degree. Stop
            // only when neither the runner-up nor a tying pole can change.
            let remaining = cur.r.len() - 1;
            if info.surplus >= remaining && info.runner_up_surplus.map_or(0, |s| s + 1) >= remaining
            {
                break;
            }
        }
        info.pole_at_origin = info.pole_at_origin.filter(|&(s, _)| s >= info.surplus);
        self.normalize(&mut best.b, 0, &mut best.r);
        Some((best, info))
    }

    // For f = x^v g, cancel x^v from both starting remainders. Since
    // g(0) != 0, each subsequent b(0) is nonzero iff its remainder at 0
    // is nonzero. Only the remainder sequence is needed for the runner-up.
    fn polynomial_runner_up(&self, input: &[F::Element], order: usize) -> Option<usize> {
        let v = input.iter().position(|c| !self.field.is_zero(c))?;
        let mut g = input[v..].to_vec();
        if g.len() == 1 {
            return None;
        }
        self.make_monic(&mut g);
        // Compute x^(order-v) mod g by binary powering in O(deg g) space.
        // Unit factors do not affect quotient degrees or valuations.
        let exponent = order - v;
        let mut r = vec![self.field.one()];
        for bit in (0..exponent.ilog2() + 1).rev() {
            r = self.square_mod(&r, &g);
            if (exponent >> bit) & 1 != 0 {
                r.insert(0, self.field.zero());
                self.remainder(&mut r, &g);
            }
            self.make_monic(&mut r);
        }
        let mut gap = 0;
        while !r.is_empty() {
            if !self.field.is_zero(&r[0]) {
                gap = gap.max(g.len() - r.len());
            }
            if gap >= r.len() - 1 {
                break;
            }
            self.remainder(&mut g, &r);
            std::mem::swap(&mut g, &mut r);
            self.make_monic(&mut r);
        }
        gap.checked_sub(1)
    }
}

// Visit the same rows as bounded reconstruction, including the intermediate
// candidates needed by the degree race. Return the first excluded denominator.
pub(in crate::poly) fn visit_convergents<F: Field>(
    polynomial: &crate::interpolation::NewtonInterpolator<F>,
    bound: usize,
    mut visit: impl FnMut(&[F::Element], &[F::Element]),
) -> Vec<F::Element> {
    let field = polynomial.field();
    let dense = Dense { field };
    let mut prev = Row {
        r: polynomial.master_polynomial().to_vec(),
        b: Vec::new(),
    };
    let mut cur = Row {
        r: polynomial.coefficients().to_vec(),
        b: vec![field.one()],
    };
    while !cur.r.is_empty() && cur.b.len() - 1 <= bound {
        visit(&cur.r, &cur.b);
        dense.advance(&mut prev, &mut cur);
    }
    cur.b
}

//! Rational reconstruction from polynomial residues and Taylor coefficients.

use std::{borrow::Cow, sync::Arc};

use super::{Dense, Field, PolyVariable, UnivariatePolynomial};

/// A reduced rational function reconstructed modulo a univariate polynomial.
/// `P` is a [`UnivariatePolynomial`] or a vector of coefficients in ascending degree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CauchyApproximant<P> {
    /// Reconstructed numerator polynomial `n(x)` with `deg(n) <= deg_n`.
    pub numerator: P,
    /// Monic reconstructed denominator polynomial `d(x)` with `deg(d) <= deg_d`
    /// and `gcd(n, d) = 1`.
    pub denominator: P,
    /// Degree surplus beyond the minimal uniqueness bound:
    /// `modulus.degree() - (deg(n) + deg(d) + 1)`.
    pub surplus: usize,
    /// Dimension of the degree-bounded linear solution space
    /// `{(u, v) : deg(u) <= deg_n, deg(v) <= deg_d, u == f * v (mod modulus)}`.
    /// The solutions are the polynomial multiples of the reduced pair within the bounds.
    pub kernel_dim: usize,
}

/// A reduced Padé approximant and its reconstruction diagnostics.
/// `P` is a [`UnivariatePolynomial`] or a vector of coefficients in ascending degree.
/// For series, diagnostics refer to the local Taylor expansion before the
/// Laurent shift and the original variable are restored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadeApproximant<P> {
    /// Numerator in the input variable.
    pub numerator: P,
    /// Denominator in the input variable, normalized at the expansion point.
    pub denominator: P,
    /// Known orders beyond the sum of the two degrees plus one. Zero is tight.
    /// Even a large surplus can arise by chance in a finite prefix.
    pub surplus: usize,
    /// Best surplus among the other convergents with `denominator(0) != 0`.
    pub runner_up_surplus: Option<usize>,
    /// `(surplus, denominator valuation)` of the highest-scoring rejected
    /// convergent with `denominator(0) == 0`, if it matched or beat the winner.
    /// Equal scores keep the first such convergent.
    pub pole_at_origin: Option<(usize, usize)>,
}

impl<P> PadeApproximant<P> {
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
    pub fn rational_reconstruct_mod_pow(&self, order: usize) -> Option<PadeApproximant<Self>> {
        self.pade_approximant(order, None)
    }

    /// Compute the Padé approximant with numerator degree at most `deg_n`
    /// and denominator degree at most `deg_d`, using the first
    /// `deg_n + deg_d + 1` coefficients. The denominator has constant term one.
    /// Returns `None` if no such pair exists or the order overflows.
    /// There is at most one admissible convergent within these bounds, so
    /// both the runner-up and pole diagnostics are `None` on success.
    pub fn rational_approximant(
        &self,
        deg_n: usize,
        deg_d: usize,
    ) -> Option<PadeApproximant<Self>> {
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
    ) -> Option<CauchyApproximant<Self>> {
        assert_eq!(self.ring, modulus.ring, "incompatible coefficient fields");
        assert_eq!(self.variable, modulus.variable, "incompatible variables");
        let result = Self::rational_reconstruct_mod_coefficients(
            &self.ring,
            &self.coefficients,
            &modulus.coefficients,
            deg_n,
            deg_d,
        )?;
        let poly = |c| Self::from_coefficients(&self.ring, c, self.variable.clone());
        Some(CauchyApproximant {
            numerator: poly(result.numerator),
            denominator: poly(result.denominator),
            surplus: result.surplus,
            kernel_dim: result.kernel_dim,
        })
    }

    /// Cauchy reconstruction on ascending coefficient slices, with the same
    /// bounds and normalization as [`Self::rational_reconstruct_mod`].
    /// Trailing zeros in either slice are ignored.
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let mut p = NewtonInterpolator::new(&Q);
    /// for x in 0..3 {
    ///     p.push(x.into(), Rational::from((1, x + 1))).unwrap();
    /// }
    /// let r = UnivariatePolynomial::rational_reconstruct_mod_coefficients(
    ///     &Q, p.coefficients(), p.master_polynomial(), 0, 1,
    /// ).unwrap();
    /// assert_eq!(r.numerator, [1]);
    /// assert_eq!(r.denominator, [1, 1]);
    /// ```
    pub fn rational_reconstruct_mod_coefficients(
        field: &F,
        coefficients: &[F::Element],
        modulus: &[F::Element],
        deg_n: usize,
        deg_d: usize,
    ) -> Option<CauchyApproximant<Vec<F::Element>>> {
        let order = modulus.iter().rposition(|c| !field.is_zero(c))?;
        if deg_n.checked_add(deg_d)? >= order {
            return None;
        }
        let len = coefficients
            .iter()
            .rposition(|c| !field.is_zero(c))
            .map_or(0, |i| i + 1);
        Self::reconstruct_residue(
            field,
            coefficients[..len].to_vec(),
            Cow::Borrowed(&modulus[..=order]),
            deg_n,
            deg_d,
        )
    }

    /// For N/D and B = F^k, return N (D/B)^(-1) mod B in base F.
    /// Each digit occupies deg F consecutive coefficients, including zeros.
    /// Skip the projection if B does not divide D or collides with another
    /// factor at this prime. All polynomials use the same field and variable.
    pub(in crate::poly) fn partial_fraction_coefficients(
        &self,
        denominator: &Self,
        factor: &Self,
        power: usize,
    ) -> Option<Vec<F::Element>> {
        debug_assert!(power > 0 && factor.degree() > 0);
        let dense = Dense { field: &self.ring };
        let block = factor.pow(power);
        let modulus = &block.coefficients;
        let mut cofactor = dense.div_exact(&denominator.coefficients, modulus)?;
        dense.remainder(&mut cofactor, modulus);
        // The Euclidean row gives b (D/B) = r mod B. A nonzero constant
        // r gives the inverse b/r. A nontrivial gcd gives no such row.
        let mut row = dense.bounded(Cow::Borrowed(modulus), cofactor, 0, block.degree() - 1)?;
        if row.r.is_empty() {
            return None;
        }
        dense.normalize(&mut row.r, 0, &mut row.b);
        let mut residue = self.coefficients.clone();
        dense.remainder(&mut residue, modulus);
        residue = dense.mul_mod(&residue, &row.b, modulus);

        let mut digits = vec![self.ring.zero(); block.degree()];
        for digit in digits.chunks_exact_mut(factor.degree()) {
            if residue.len() <= digit.len() {
                digit[..residue.len()].clone_from_slice(&residue);
                break;
            }
            let mut quotient = vec![self.ring.zero(); residue.len() - digit.len()];
            dense.divide(&mut residue, &factor.coefficients, |i, c| {
                quotient[i] = c.clone()
            });
            digit[..residue.len()].clone_from_slice(&residue);
            residue = quotient;
        }
        Some(digits)
    }

    // Reuse both Newton buffers for a sampled row. Borrowed moduli only
    // need copying if the Euclidean algorithm takes at least one step.
    pub(in crate::poly) fn reconstruct_residue(
        field: &F,
        mut residue: Vec<F::Element>,
        modulus: Cow<'_, [F::Element]>,
        deg_n: usize,
        deg_d: usize,
    ) -> Option<CauchyApproximant<Vec<F::Element>>> {
        let order = modulus.len() - 1;
        debug_assert!(deg_n + deg_d < order);
        let dense = Dense { field };
        let power = modulus[..order].iter().all(|c| field.is_zero(c));
        if residue.len() > order {
            if power {
                residue.truncate(order);
                dense.truncate(&mut residue);
            } else {
                dense.remainder(&mut residue, &modulus);
            }
        }
        let mut row = dense.bounded(modulus, residue, deg_n, deg_d)?;
        let n = row.r.len().saturating_sub(1);
        let d = row.b.len() - 1;
        // The determinant of successive rows is a unit times the modulus.
        // Thus any common factor divides the modulus. For x^order the only
        // possible factor is x, detected by the denominator's constant term.
        if d > 0 && n > 0 {
            let coprime = if power {
                !field.is_zero(&row.b[0])
            } else {
                dense.gcd_monic(row.r.clone(), row.b.clone()).len() == 1
            };
            if !coprime {
                return None;
            }
        }
        dense.normalize(&mut row.b, d, &mut row.r);
        // Cross products have degree < order, so every solution is a
        // polynomial multiple of this reduced pair. Zero only limits d.
        let slack = if row.r.is_empty() {
            deg_d
        } else {
            (deg_n - n).min(deg_d - d)
        };
        Some(CauchyApproximant {
            numerator: row.r,
            denominator: row.b,
            surplus: order - n - d - 1,
            kernel_dim: slack + 1,
        })
    }

    /// Reconstruct from ascending Taylor coefficients without a variable.
    /// Truncation and zero padding follow [`Self::rational_reconstruct_mod_pow`].
    /// The zero numerator is represented by an empty vector.
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let coefficients = [1, 2, 2, 2, 2].map(Rational::from);
    /// let p = UnivariatePolynomial::rational_reconstruct_coefficients(
    ///     &Q, &coefficients, 5,
    /// ).unwrap();
    /// assert_eq!(p.numerator, [1, 1]);
    /// assert_eq!(p.denominator, [1, -1]);
    /// assert_eq!(p.surplus, 2);
    /// assert!(!p.has_tie());
    /// ```
    pub fn rational_reconstruct_coefficients(
        field: &F,
        coefficients: &[F::Element],
        order: usize,
    ) -> Option<PadeApproximant<Vec<F::Element>>> {
        let prefix = coefficients[..order.min(coefficients.len())].to_vec();
        Dense { field }.pade(prefix, order, None)
    }

    fn pade_approximant(
        &self,
        order: usize,
        bound: Option<usize>,
    ) -> Option<PadeApproximant<Self>> {
        let prefix = self.coefficients[..order.min(self.coefficients.len())].to_vec();
        Self::pade_from_prefix(&self.ring, &self.variable, prefix, order, bound)
    }

    // A series can pass its normalized prefix without another allocation.
    pub(in crate::poly) fn pade_from_prefix(
        field: &F,
        variable: &Arc<PolyVariable>,
        prefix: Vec<F::Element>,
        order: usize,
        bound: Option<usize>,
    ) -> Option<PadeApproximant<Self>> {
        let p = Dense { field }.pade(prefix, order, bound)?;
        let poly = |c| Self::from_coefficients(field, c, variable.clone());
        Some(PadeApproximant {
            numerator: poly(p.numerator),
            denominator: poly(p.denominator),
            surplus: p.surplus,
            runner_up_surplus: p.runner_up_surplus,
            pole_at_origin: p.pole_at_origin,
        })
    }
}

// One extended Euclidean row: r = b * input (mod modulus).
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
        modulus: Cow<'_, [F::Element]>,
        residue: Vec<F::Element>,
        deg_n: usize,
        deg_d: usize,
    ) -> Option<Row<F::Element>> {
        let mut cur = Row {
            r: residue,
            b: vec![self.field.one()],
        };
        if cur.r.len() <= deg_n + 1 {
            return Some(cur);
        }
        let mut prev = Row {
            r: modulus.into_owned(),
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
        mut input: Vec<F::Element>,
        order: usize,
        bound: Option<usize>,
    ) -> Option<PadeApproximant<Vec<F::Element>>> {
        debug_assert!(input.len() <= order);
        self.truncate(&mut input);
        // Divide both starting remainders by x^v. Every quotient, denominator
        // and degree gap stays the same. Restore the factor only on the winner.
        let v = input.iter().take_while(|c| self.field.is_zero(c)).count();
        let bound = match bound {
            Some(n) => Some(n.checked_sub(v)?),
            None => None,
        };
        if v == 0 {
            return self.pade_reduced(input, order, bound);
        }
        input.drain(..v);
        let mut result = self.pade_reduced(input, order - v, bound)?;
        result
            .numerator
            .resize(result.numerator.len() + v, self.field.zero());
        result.numerator.rotate_right(v);
        Some(result)
    }

    fn pade_reduced(
        &self,
        input: Vec<F::Element>,
        order: usize,
        bound: Option<usize>,
    ) -> Option<PadeApproximant<Vec<F::Element>>> {
        let last = order.checked_sub(1)?;
        let degree = input.len().saturating_sub(1);
        let mut best = PadeApproximant {
            numerator: input,
            denominator: vec![self.field.one()],
            surplus: last - degree,
            runner_up_surplus: None,
            pole_at_origin: None,
        };

        // A strict first winner needs no further denominators. In particular,
        // a short polynomial can be supplied with arbitrarily many implicit zeros.
        if bound.map_or(order - degree > degree, |n| degree <= n) {
            if bound.is_none() && degree > 0 {
                best.runner_up_surplus = self.polynomial_runner_up(&best.numerator, order);
            }
            return Some(best);
        }
        let mut modulus = Vec::new();
        modulus.try_reserve_exact(order.checked_add(1)?).ok()?;
        modulus.resize(order, self.field.zero());
        modulus.push(self.field.one());
        if let Some(n) = bound {
            let mut row = self.bounded(Cow::Owned(modulus), best.numerator, n, last - n)?;
            if self.field.is_zero(&row.b[0]) {
                return None;
            }
            best.surplus = last - (row.r.len() - 1) - (row.b.len() - 1);
            self.normalize(&mut row.b, 0, &mut row.r);
            best.numerator = row.r;
            best.denominator = row.b;
            return Some(best);
        }

        let mut prev = Row {
            r: modulus,
            b: Vec::new(),
        };
        let mut cur = Row {
            r: best.numerator.clone(),
            b: best.denominator.clone(),
        };
        loop {
            self.advance(&mut prev, &mut cur);
            if cur.r.is_empty() {
                break;
            }
            // deg(b) = order - deg(prev.r), so the quotient gap equals
            // one plus the surplus. Earlier rows have smaller denominators.
            let surplus = prev.r.len() - cur.r.len() - 1;
            if self.field.is_zero(&cur.b[0]) {
                if surplus >= best.surplus && best.pole_at_origin.is_none_or(|(s, _)| surplus > s) {
                    let valuation = cur.b.iter().take_while(|c| self.field.is_zero(c)).count();
                    best.pole_at_origin = Some((surplus, valuation));
                }
            } else if surplus > best.surplus {
                best.runner_up_surplus = Some(best.surplus);
                best.surplus = surplus;
                best.numerator.clone_from(&cur.r);
                best.denominator.clone_from(&cur.b);
            } else {
                best.runner_up_surplus = Some(surplus.max(best.runner_up_surplus.unwrap_or(0)));
            }

            // All remaining gaps sum to at most deg(cur.r). Once no later
            // row can even tie, only the runner-up can change. Finish with
            // remainders alone, avoiding potentially large denominator rows.
            let remaining = cur.r.len() - 1;
            if best.surplus >= remaining {
                let gap = best.runner_up_surplus.map_or(0, |s| s + 1);
                if gap < remaining {
                    self.make_monic(&mut cur.r);
                    self.remainder(&mut prev.r, &cur.r);
                    best.runner_up_surplus = self.runner_up(cur.r, prev.r, gap);
                }
                break;
            }
        }
        best.pole_at_origin = best.pole_at_origin.filter(|&(s, _)| s >= best.surplus);
        self.normalize(&mut best.denominator, 0, &mut best.numerator);
        Some(best)
    }

    fn polynomial_runner_up(&self, input: &[F::Element], order: usize) -> Option<usize> {
        let mut g = input.to_vec();
        self.make_monic(&mut g);
        // Compute x^order mod g by binary powering in O(deg g) space.
        // Unit factors do not affect quotient degrees or valuations.
        let mut r = vec![self.field.one()];
        for bit in (0..=order.ilog2()).rev() {
            r = self.square_mod(&r, &g);
            if (order >> bit) & 1 != 0 {
                r.insert(0, self.field.zero());
                self.remainder(&mut r, &g);
            }
            self.make_monic(&mut r);
        }
        self.runner_up(g, r, 0)
    }

    // After removing x^v the input has nonzero constant term. Hence b(0)
    // is nonzero iff its remainder at 0 is nonzero. Start at the first
    // unscored remainder r, with gap = 0 if no runner-up has been found.
    fn runner_up(
        &self,
        mut g: Vec<F::Element>,
        mut r: Vec<F::Element>,
        mut gap: usize,
    ) -> Option<usize> {
        while !r.is_empty() {
            if !self.field.is_zero(&r[0]) {
                gap = gap.max(g.len() - r.len());
            }
            if gap >= r.len() - 1 {
                break;
            }
            if self.field.size().is_none() {
                self.make_monic(&mut r);
            }
            self.remainder(&mut g, &r);
            std::mem::swap(&mut g, &mut r);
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

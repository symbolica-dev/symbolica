//! Square roots in an existing multiquadratic field.

use super::{MultiquadraticField, MultiquadraticNumber, Term, TermBuffer, basis};
use crate::domains::{Field, RingOps};

impl MultiquadraticNumber {
    pub(super) fn highest_bit(&self) -> Option<usize> {
        self.0
            .as_slice()
            .iter()
            .filter_map(|t| basis::highest_bit(t.words()))
            .max()
    }

    /// The automorphism that negates the generator at `bit`.
    pub(super) fn conjugate(&self, bit: usize) -> Self {
        let terms = self
            .0
            .as_slice()
            .iter()
            .map(|t| {
                if t.words()
                    .get(bit / 64)
                    .is_some_and(|w| w & (1 << (bit % 64)) != 0)
                {
                    Term::new(t.mask(), -t.coefficient())
                } else {
                    t.clone()
                }
            })
            .collect::<TermBuffer>();
        Self(terms.into(), self.1.clone())
    }
}

impl MultiquadraticField {
    /// Return one square root of `value` in this field, if it exists.
    /// This does not adjoin generators or select a principal branch.
    /// Use [`Self::try_sqrt`] for the principal square root of a rational.
    pub fn try_sqrt_element(&self, value: &MultiquadraticNumber) -> Option<MultiquadraticNumber> {
        self.check(value);
        if let Some(q) = value.as_rational() {
            return self.try_sqrt(q);
        }

        // For x = y² and the sign change σ, t = y σ(y) is a square
        // root of x σ(x). It is fixed by σ and by every higher sign
        // change (each of these maps y to ±y). This also bounds recursion
        // when a rational square root introduces another generator.
        let bit = value.highest_bit()?;
        let other = value.conjugate(bit);
        let t = self.try_sqrt_element(&self.mul(value, &other))?;
        if t.highest_bit().is_some_and(|i| i >= bit) {
            return None;
        }

        // Either sign of t works: u² = (y ± σ(y))²/4. Since x != σ(x),
        // both choices of u are nonzero, and y = u + (x - σ(x))/(4u).
        let sum = self.add(value, &other);
        let u2 = self.mul(self.add(sum, self.add(&t, &t)), self.constant((1, 4)));
        let u = self.try_sqrt_element(&u2)?;
        let v = self.div(&self.sub(value, &other), &self.mul(&self.constant(4), &u));
        let y = self.add(u, v);
        debug_assert_eq!(self.mul(&y, &y), *value);
        Some(y)
    }
}

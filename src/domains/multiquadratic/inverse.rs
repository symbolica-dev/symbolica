//! Checked machine arithmetic for inverses with at most four active generators.
//! Compress their bit positions locally. Stack space is independent of field size.

use super::{Basis, NonZeroI64, Term, TermBuffer, Terms};
use crate::domains::integer::gcd_signed;

const LIMIT: usize = 16;

impl Terms {
    /// Clear denominators once and compute the conjugate products in dense
    /// scratch space. Any failed check restarts in arbitrary precision.
    pub(super) fn small_inverse(&self, basis: &Basis) -> Option<Self> {
        if self.len() > LIMIT {
            return None;
        }
        let mut active = 0_u64;
        let mut denominator = 1_i64;
        let input = self.as_slice();
        for term in input.iter() {
            let &Term::Small(mask, _, q) = term else {
                return None;
            };
            active |= mask;
            if q.get() != 1 {
                let g = gcd_signed(denominator, q.get()) as i64;
                denominator = (denominator / g).checked_mul(q.get())?;
            }
        }
        if active.count_ones() > LIMIT.ilog2() {
            return None;
        }

        // masks[i] is the original generator mask of local monomial i.
        // scale[i] is its square, so e_i * e_j = scale[i & j] * e_(i ^ j).
        let mut masks = [0_u64; LIMIT];
        let mut scale = [1_i64; LIMIT];
        let mut len = 1;
        while active != 0 {
            let index = active.trailing_zeros();
            let d = basis.generators[index as usize].to_i64()?;
            for i in 0..len {
                masks[len + i] = masks[i] | (1 << index);
                scale[len + i] = scale[i].checked_mul(d)?;
            }
            active &= active - 1;
            len *= 2;
        }

        let mut coefficients = [0_i64; LIMIT];
        let mut terms = input.iter().peekable();
        for i in 0..len {
            if let Some(&&Term::Small(mask, n, q)) = terms.peek()
                && mask == masks[i]
            {
                coefficients[i] = n.checked_mul(denominator / q.get())?;
                terms.next();
            }
        }
        debug_assert!(terms.next().is_none());
        let norm = conjugate_product(&mut coefficients[..len], &scale)?;
        // A monomial inverse stays inline even if its mask has several bits.
        let mut out =
            TermBuffer::with_capacity(coefficients[..len].iter().filter(|&&c| c != 0).count());
        for (&mask, &c) in masks[..len].iter().zip(&coefficients) {
            if c == 0 {
                continue;
            }
            let n = c.checked_mul(denominator)?;
            let g = i64::try_from(gcd_signed(n, norm)).ok()?;
            let g = if norm < 0 { -g } else { g };
            out.push(Term::Small(
                mask,
                n.checked_div(g)?,
                NonZeroI64::new(norm.checked_div(g)?)?,
            ));
        }
        Some(out.into())
    }
}

/// Replace x by the numerator of its reciprocal and return the common
/// denominator. For x = a + b sqrt(d), recurse on a² - d b².
fn conjugate_product(x: &mut [i64], scale: &[i64; LIMIT]) -> Option<i64> {
    if x.len() == 1 {
        return Some(std::mem::replace(&mut x[0], 1));
    }
    let half = x.len() / 2;
    let mut norm = [0_i64; LIMIT / 2];
    // Cross terms between the halves cancel, and each off-diagonal
    // product within one half occurs twice.
    for (i, &a) in x.iter().enumerate() {
        if a == 0 {
            continue;
        }
        for j in (i & half)..=i {
            if x[j] == 0 {
                continue;
            }
            let mut c = a.checked_mul(x[j])?.checked_mul(scale[i & j])?;
            if i != j {
                c = c.checked_mul(2)?;
            }
            let dest = &mut norm[i ^ j];
            *dest = if i < half {
                dest.checked_add(c)?
            } else {
                dest.checked_sub(c)?
            };
        }
    }
    let denominator = conjugate_product(&mut norm[..half], scale)?;
    let mut out = [0_i64; LIMIT];
    for (i, &a) in x.iter().enumerate() {
        if a == 0 {
            continue;
        }
        let a = if i < half { a } else { a.checked_neg()? };
        for (j, &b) in norm[..half].iter().enumerate() {
            let c = a.checked_mul(b)?.checked_mul(scale[i & j])?;
            out[i ^ j] = out[i ^ j].checked_add(c)?;
        }
    }
    x.copy_from_slice(&out[..x.len()]);
    Some(denominator)
}

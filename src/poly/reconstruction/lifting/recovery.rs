//! Recover a candidate without modifying the CRT or trying subsets of primes.
//! A coefficient a/b agrees with a residue r at exactly the retained primes
//! dividing b*r - a. Intersect those sets by taking gcds with the modulus.
//! In particular, errors at different primes in two coefficients both count.
use super::*;
use crate::domains::{integer::Integer, rational::Rational};

/// The inconsistent primes are provisional until all fresh checks pass.
pub(super) struct Recovery {
    pub coefficients: Vec<Rational>,
    pub inconsistent: Vec<u64>,
}

pub(super) fn recover(
    residues: &[Integer],
    modulus: &Integer,
    primes: &[u64],
    deadline: &Deadline,
) -> Result<Option<Recovery>> {
    if primes.len() < 3 {
        return Ok(None);
    }
    let mut agreement = modulus.clone();
    let mut coefficients = Vec::with_capacity(residues.len());
    for r in residues {
        deadline.check()?;
        let Ok(c) = Rational::maximal_quotient_reconstruction_with_errors(r, modulus) else {
            return Ok(None);
        };
        agreement = agreement.gcd(&(r * c.denominator_ref() - c.numerator_ref()));
        // Insist on more evidence for the common good images than against.
        // The agreement modulus can only decrease as we add coefficients.
        if agreement != *modulus && &agreement * &agreement <= *modulus {
            return Ok(None);
        }
        coefficients.push(c);
    }
    if agreement == *modulus {
        return Ok(None);
    }
    let excluded = modulus.quot_rem(&agreement).0;
    let inconsistent = primes
        .iter()
        .copied()
        .filter(|&p| excluded.quot_rem(&Integer::from(p)).1.is_zero())
        .collect();
    Ok(Some(Recovery {
        coefficients,
        inconsistent,
    }))
}

/// Only verified evidence can diagnose a bad image or exhaust the limit.
pub(super) fn verified(
    inconsistent: Vec<u64>,
    limit: usize,
    stats: &mut ReconstructionStats,
) -> Result<()> {
    stats.inconsistent_primes = inconsistent;
    if stats.inconsistent_primes.len() > limit {
        Err(Error::BadPrimeLimit)
    } else {
        Ok(())
    }
}

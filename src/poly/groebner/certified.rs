//! Certified modular elimination for a single rational F4 matrix.
//!
//! The selected input pivots are monic and linearly independent. A prime
//! image with k additional pivots proves that the rational matrix has rank
//! at least r + k, where r is the number of input pivots. If every input
//! reduces to zero over Q by the r original and k reconstructed pivots,
//! their span contains the input row space and has dimension at most r + k.
//! Equality proves both inclusions, even for an unlucky prime. This keeps
//! the entire F4 computation exact, including cached multiples.

use crate::domains::{
    Field, Ring, RingOps,
    finite_field::{FiniteFieldCore, PrimeIteratorU64, ToFiniteField, Zp},
    integer::Integer,
    rational::{Q, Rational},
};

type Row<C> = Vec<(C, usize)>;

/// On failure leave the matrix untouched for direct rational elimination.
pub(super) fn echelonize(
    rows: &mut Vec<Row<Rational>>,
    input: &[Option<usize>],
    print_stats: bool,
) -> bool {
    let mut modulus = Integer::one();
    let mut residues: Vec<Row<Integer>> = vec![];
    let mut work = vec![];
    let mut pivots = vec![];
    let mut buffer = vec![];
    // A changed support, bad denominator or exhausted budget is harmless:
    // direct elimination can always finish this batch.
    for (i, prime) in PrimeIteratorU64::new(1 << 30).take(128).enumerate() {
        let field = Zp::new(prime as u32);
        work.resize_with(rows.len(), Vec::new);
        for (row, src) in work.iter_mut().zip(rows.iter()) {
            row.clear();
            for (c, col) in src {
                let mut value = c.numerator_ref().to_finite_field(&field);
                if !c.is_integer() {
                    let denominator = c.denominator_ref().to_finite_field(&field);
                    if field.is_zero(&denominator) {
                        return false;
                    }
                    value = field.div(&value, &denominator);
                }
                let value = field.from_element(&value);
                if value == 0 {
                    return false;
                }
                row.push((value, *col as u32));
            }
        }
        super::eliminate_zp(
            &mut work,
            input.len(),
            field.get_prime(),
            &mut buffer,
            &mut pivots,
            false,
        );

        // Index by pivot column: discovery order can differ between primes.
        let new_rows = pivots
            .iter()
            .zip(input)
            .filter_map(|(r, old)| match (r, old) {
                (Some(r), None) => Some(&work[*r]),
                _ => None,
            });
        if i == 0 {
            residues = new_rows
                .map(|r| {
                    r.iter()
                        .map(|&(c, j)| (Integer::from(c), j as usize))
                        .collect()
                })
                .collect();
        } else {
            let inv = field.inv(&modulus.to_finite_field(&field));
            let mut new_rows = new_rows;
            for row in &mut residues {
                let Some(image) = new_rows.next() else {
                    return false;
                };
                if row.len() != image.len() {
                    return false;
                }
                for ((r, j), &(c, k)) in row.iter_mut().zip(image) {
                    if *j != k as usize {
                        return false;
                    }
                    let delta = field.sub(field.to_element(c), r.to_finite_field(&field));
                    if !field.is_zero(&delta) {
                        let digit = field.from_element(&field.mul(inv, delta));
                        *r += &modulus * Integer::from(digit);
                    }
                }
            }
            if new_rows.next().is_some() {
                return false;
            }
        }
        modulus *= Integer::from(prime);

        // Space out expensive reconstruction attempts as coefficients grow.
        if (i < 4 || (i + 1).is_power_of_two())
            && let Some(candidate) = reconstruct(&residues, &modulus)
            && certify(rows, input, candidate)
        {
            if print_stats {
                println!("\tCertified F4 batch after {} primes", i + 1);
            }
            return true;
        }
        if residues.is_empty() {
            return false;
        }
    }
    false
}

fn reconstruct(rows: &[Row<Integer>], modulus: &Integer) -> Option<Vec<Row<Rational>>> {
    rows.iter()
        .map(|row| {
            row.iter()
                .map(|(c, j)| {
                    let value = Rational::maximal_quotient_reconstruction(c, modulus, None).ok()?;
                    (!Q.is_zero(&value)).then_some((value, *j))
                })
                .collect()
        })
        .collect()
}

fn certify(
    rows: &mut Vec<Row<Rational>>,
    input: &[Option<usize>],
    candidate: Vec<Row<Rational>>,
) -> bool {
    let mut pivots = input.to_vec();
    let n = rows.len();
    for (i, row) in candidate.iter().enumerate() {
        if !Q.is_one(&row[0].0) || pivots[row[0].1].replace(n + i).is_some() {
            return false;
        }
    }
    rows.extend(candidate);
    let mut buffer = vec![Q.zero(); pivots.len()];
    for r in 0..n {
        let head = rows[r][0].1;
        if input[head] == Some(r) {
            continue;
        }
        let scratch = rows.len();
        rows.push(rows[r].clone());
        super::reduce_row(rows, scratch, head, &Q, &mut buffer, &pivots);
        if !rows.pop().unwrap().is_empty() {
            rows.truncate(n);
            return false;
        }
    }
    for r in 0..n {
        if input[rows[r][0].1] != Some(r) {
            rows[r].clear();
        }
    }
    rows.retain(|row| !row.is_empty());
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        atom::AtomCore,
        parse,
        poly::{GrevLexOrder, groebner::GroebnerBasisOptions},
    };
    #[test]
    fn reconstructs_new_rows_with_large_rational_tails() {
        let c = Rational::new(123456789012345_i64, 127);
        let mut rows = vec![
            vec![(Q.one(), 0)],
            vec![(Q.one(), 0), (Q.one(), 1), (Q.one(), 2)],
            vec![(Q.one(), 0), (Q.one(), 2), (c.clone(), 3)],
        ];
        assert!(echelonize(&mut rows, &[Some(0), None, None, None], false));
        assert_eq!(rows[1], [(Q.one(), 1), (Q.neg(&c), 3)]);
        assert_eq!(rows[2], [(Q.one(), 2), (c, 3)]);
    }

    #[test]
    fn bad_image_and_wrong_tail_preserve_input_for_fallback() {
        // The two rows coincide in the first image, despite full rank over Q.
        let p = PrimeIteratorU64::new(1 << 30).next().unwrap();
        let mut rows = vec![
            vec![(Q.one(), 0), (Q.one(), 1)],
            vec![(Q.one(), 0), (Rational::from(p + 1), 1)],
        ];
        let input = [Some(0), None, None];
        let original = rows.clone();
        assert!(!echelonize(&mut rows, &input, false));
        assert_eq!(rows, original);
        assert!(!certify(
            &mut rows,
            &input,
            vec![vec![(Q.one(), 1), (Q.one(), 2)]]
        ));
        assert_eq!(rows, original);
        rows[1][1].0 = Rational::new(1, p as i64);
        let original = rows.clone();
        assert!(!echelonize(&mut rows, &input, false));
        assert_eq!(rows, original);
    }

    #[test]
    fn certified_basis_matches_direct_in_both_orders() {
        let input = [
            "a+b+c+d",
            "a*b+b*c+c*d+d*a",
            "a*b*c+b*c*d+c*d*a+d*a*b",
            "a*b*c*d-1",
        ]
        .map(|s| parse!(s).to_polynomial::<_, u16>(&Q, None));
        let certified = GroebnerBasisOptions::new().certified(true);
        let direct = GroebnerBasisOptions::new().modular(false);
        assert_eq!(
            certified.compute(&input).system(),
            direct.compute(&input).system()
        );
        let grev = input.map(|p| p.reorder::<GrevLexOrder>());
        assert_eq!(
            certified.compute(&grev).system(),
            direct.compute(&grev).system()
        );
    }
}

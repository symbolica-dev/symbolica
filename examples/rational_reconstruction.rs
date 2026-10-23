// Reconstructs one rational number; for whole functions see rational_function_reconstruction.rs.
use symbolica::prelude::*;

/// An arbitrarily complicated black-box function.
fn black_box(field: &Zp64, eval: &[FiniteFieldElement<u64>]) -> FiniteFieldElement<u64> {
    // eval -(x^2+y/3)
    field.neg(&field.add(
        &field.mul(&eval[0], &eval[0]),
        &field.div(&eval[1], &field.to_element(3)),
    ))
}

fn main() {
    // f(1/2, 3): the black box receives the point modulo each prime.
    let mut reconstructor = Rational::reconstructor().sample_point(&[(1, 2).into(), (3, 1).into()]);
    let r = reconstructor.reconstruct(|field, p| Some(black_box(field, p)));

    assert_eq!(r, Ok((-5, 4).into()));
    println!(
        "Reconstructed f(1/2,3)={} from {} black-box calls",
        r.unwrap(),
        reconstructor.stats().probes
    );
}

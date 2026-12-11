// Reconstructs one rational number; for whole functions see rational_function_reconstruction.rs.
use symbolica::prelude::*;

/// An arbitrarily complicated black-box function.
fn black_box(field: &Zp64, eval: &[FiniteFieldElement<u64>]) -> FiniteFieldElement<u64> {
    // eval -(x^2+y/3)
    arith!(field, -(&eval[0] ^ 2 + &eval[1] / &3))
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

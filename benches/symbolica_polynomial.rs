//! Single-core Symbolica polynomial benchmarks.

mod support;

use symbolica::prelude::{Zp, Zp64};

use support::cases::{
    EXACT_DIVISION_CASES, ExactDivisionCase, FINITE_FIELD_MULTIPLICATION_CASES, FINITE_FIELDS,
    FactorizationCase, FiniteFieldCase, FiniteFieldMultiplicationCase, GENERATED_FACTOR_CASES,
    GENERATED_GCD_CASES, GcdCaseConfig, INTEGER_MULTIPLICATION_CASES, IntegerMultiplicationCase,
    RESULTANT_CASES, ResultantCase, U32_ACCUMULATION_FIELDS, U32_ACCUMULATION_MULTIPLICATION_CASE,
};
use support::polybench_cases::{
    POLYBENCH_FACTOR_CASES, POLYBENCH_GCD_CASES, POLYBENCH_SEED, POLYBENCH_SOURCE_COMMIT,
    PolybenchFactorCase, PolybenchGcdCase,
};
use support::symbolica::{self as symbolica_bench, GcdAlgorithm};

fn main() {
    symbolica_bench::initialize_single_thread();
    eprintln!(
        "Symbolica {}; one Rayon thread",
        symbolica_bench::workspace_version_label()
    );
    eprintln!("polybench fixtures {POLYBENCH_SOURCE_COMMIT}; seed {POLYBENCH_SEED}");
    divan::main();
}

#[divan::bench_group(sample_count = 5, sample_size = 1, skip_ext_time)]
mod integer_multiplication {
    use super::*;

    #[divan::bench(args = INTEGER_MULTIPLICATION_CASES)]
    fn symbolica(bencher: divan::Bencher, case: IntegerMultiplicationCase) {
        symbolica_bench::benchmark_integer_multiplication(bencher, case);
    }
}

#[divan::bench_group(sample_count = 5, sample_size = 1, skip_ext_time)]
mod exact_division {
    use super::*;

    #[divan::bench(args = EXACT_DIVISION_CASES)]
    fn symbolica(bencher: divan::Bencher, case: ExactDivisionCase) {
        symbolica_bench::benchmark_exact_division(bencher, case);
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod finite_field_17_multiplication {
    use super::*;

    #[divan::bench(args = FINITE_FIELD_MULTIPLICATION_CASES)]
    fn symbolica(bencher: divan::Bencher, case: FiniteFieldMultiplicationCase) {
        symbolica_bench::benchmark_finite_multiplication(
            bencher,
            &Zp::new(FINITE_FIELDS[0].modulus as u32),
            case,
        );
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod finite_field_64_multiplication {
    use super::*;

    #[divan::bench(args = FINITE_FIELD_MULTIPLICATION_CASES)]
    fn symbolica(bencher: divan::Bencher, case: FiniteFieldMultiplicationCase) {
        symbolica_bench::benchmark_finite_multiplication(
            bencher,
            &Zp64::new(FINITE_FIELDS[1].modulus),
            case,
        );
    }
}

#[divan::bench_group(sample_count = 20, sample_size = 1, skip_ext_time)]
mod finite_field_u32_accumulation_multiplication {
    use super::*;

    #[divan::bench(args = U32_ACCUMULATION_FIELDS)]
    fn symbolica(bencher: divan::Bencher, field: FiniteFieldCase) {
        symbolica_bench::benchmark_finite_multiplication(
            bencher,
            &Zp::new(u32::try_from(field.modulus).unwrap()),
            U32_ACCUMULATION_MULTIPLICATION_CASE,
        );
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod resultants {
    use super::*;

    #[divan::bench(args = RESULTANT_CASES)]
    fn symbolica_default(bencher: divan::Bencher, case: ResultantCase) {
        symbolica_bench::benchmark_resultant_default(bencher, case);
    }

    #[divan::bench(args = RESULTANT_CASES)]
    fn symbolica_brown(bencher: divan::Bencher, case: ResultantCase) {
        symbolica_bench::benchmark_resultant_brown(bencher, case);
    }

    #[divan::bench(args = RESULTANT_CASES)]
    fn symbolica_crt(bencher: divan::Bencher, case: ResultantCase) {
        symbolica_bench::benchmark_resultant_crt(bencher, case);
    }
}

#[divan::bench_group(sample_count = 1, sample_size = 1, skip_ext_time)]
mod polynomial_gcd {
    use super::*;

    #[divan::bench]
    fn symbolica_products(bencher: divan::Bencher) {
        symbolica_bench::benchmark_gcd_products(bencher);
    }

    #[divan::bench]
    fn symbolica_auto(bencher: divan::Bencher) {
        symbolica_bench::benchmark_gcd(bencher, GcdAlgorithm::Auto);
    }

    #[divan::bench]
    fn symbolica_hu(bencher: divan::Bencher) {
        symbolica_bench::benchmark_gcd(bencher, GcdAlgorithm::Hu);
    }

    #[divan::bench]
    fn symbolica_zippel(bencher: divan::Bencher) {
        symbolica_bench::benchmark_gcd(bencher, GcdAlgorithm::Zippel);
    }
}

#[divan::bench_group(sample_count = 1, sample_size = 1, skip_ext_time)]
mod generated_gcd_regimes {
    use super::*;

    #[divan::bench(args = GENERATED_GCD_CASES)]
    fn products(bencher: divan::Bencher, case: GcdCaseConfig) {
        symbolica_bench::benchmark_gcd_products_for(bencher, case);
    }

    #[divan::bench(args = GENERATED_GCD_CASES)]
    fn gcd(bencher: divan::Bencher, case: GcdCaseConfig) {
        symbolica_bench::benchmark_gcd_for(bencher, GcdAlgorithm::Auto, case);
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod generated_factor_products {
    use super::*;

    #[divan::bench(args = GENERATED_FACTOR_CASES)]
    fn symbolica(bencher: divan::Bencher, case: FactorizationCase) {
        symbolica_bench::benchmark_factor_product(bencher, case);
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod generated_factorization {
    use super::*;

    #[divan::bench(args = GENERATED_FACTOR_CASES)]
    fn symbolica(bencher: divan::Bencher, case: FactorizationCase) {
        symbolica_bench::benchmark_factorization(bencher, case);
    }
}

#[divan::bench_group(sample_count = 5, sample_size = 1, skip_ext_time)]
mod polybench_gcd_products {
    use super::*;

    #[divan::bench(args = POLYBENCH_GCD_CASES)]
    fn symbolica(bencher: divan::Bencher, case: PolybenchGcdCase) {
        symbolica_bench::benchmark_polybench_gcd_products(bencher, case);
    }
}

#[divan::bench_group(sample_count = 5, sample_size = 1, skip_ext_time)]
mod polybench_factor_products {
    use super::*;

    #[divan::bench(args = POLYBENCH_FACTOR_CASES)]
    fn symbolica(bencher: divan::Bencher, case: PolybenchFactorCase) {
        symbolica_bench::benchmark_polybench_factor_product(bencher, case);
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod polybench_gcd {
    use super::*;

    #[divan::bench(args = POLYBENCH_GCD_CASES)]
    fn symbolica(bencher: divan::Bencher, case: PolybenchGcdCase) {
        symbolica_bench::benchmark_polybench_gcd(bencher, case);
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod polybench_factorization {
    use super::*;

    #[divan::bench(args = POLYBENCH_FACTOR_CASES)]
    fn symbolica(bencher: divan::Bencher, case: PolybenchFactorCase) {
        symbolica_bench::benchmark_polybench_factorization(bencher, case);
    }
}

#[divan::bench_group(sample_count = 3, sample_size = 1, skip_ext_time)]
mod polynomial_fixtures {
    use super::*;
    use support::polynomial_fixtures::{
        self, Case, FACTOR_CASES, GCD_CASES, RESULTANT_CASES, SegmentedCase,
    };
    use symbolica::poly::factor::Factorize;

    #[divan::bench(args = FACTOR_CASES)]
    fn factor(bencher: divan::Bencher, case: Case) {
        symbolica_bench::configure_factorization_auto();
        symbolica_bench::configure_gcd(symbolica_bench::GcdAlgorithm::Auto);
        let input = polynomial_fixtures::load(case);
        polynomial_fixtures::validate_factorization(&input.rational, &input.rational.factor());
        bencher.bench_local(|| input.rational.factor());
    }

    #[divan::bench(args = GCD_CASES)]
    fn gcd(bencher: divan::Bencher, case: Case) {
        symbolica_bench::configure_factorization_auto();
        symbolica_bench::configure_gcd(symbolica_bench::GcdAlgorithm::Auto);
        let input = polynomial_fixtures::load(case);
        let derivative = input.rational.derivative(case.gcd_variable.unwrap());
        let gcd = input.rational.gcd(&derivative);
        assert!(input.rational.try_div(&gcd).is_some());
        assert!(derivative.try_div(&gcd).is_some());
        bencher.bench_local(|| input.rational.gcd(&derivative));
    }

    #[divan::bench(args = RESULTANT_CASES)]
    fn resultant(bencher: divan::Bencher, case: SegmentedCase) {
        symbolica_bench::configure_factorization_auto();
        symbolica_bench::configure_gcd(symbolica_bench::GcdAlgorithm::Auto);
        let input = polynomial_fixtures::load_resultant(case);
        bencher.bench_local(|| input[0].resultant(&input[1]));
    }

    #[divan::bench(args = polynomial_fixtures::ELIMINATION_CASES)]
    fn elimination(bencher: divan::Bencher, case: polynomial_fixtures::EliminationCase) {
        symbolica_bench::configure_factorization_auto();
        symbolica_bench::configure_gcd(symbolica_bench::GcdAlgorithm::Auto);
        let input = polynomial_fixtures::load_elimination(case);
        bencher.bench_local(|| input.resultant_or_discriminant());
    }
}

/// Dense random prefixes usually take one Euclidean step per degree.
#[divan::bench(args = [64, 256, 1024], sample_count = 31)]
fn mqrr_zp64(bencher: divan::Bencher, order: usize) {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use symbolica::prelude::{FiniteFieldCore, PolyVariable, UnivariatePolynomial};

    let modulus = 18_446_744_073_709_551_557;
    let field = Zp64::new(modulus);
    let mut rng = StdRng::seed_from_u64(1328);
    let prefix = UnivariatePolynomial::from_coefficients(
        &field,
        (0..order)
            .map(|_| field.to_element(rng.random_range(0..modulus)))
            .collect(),
        PolyVariable::Temporary(0).into(),
    );
    bencher.bench(|| prefix.rational_reconstruct_mod_pow(order).unwrap());
}

#[divan::bench_group(sample_count = 7, sample_size = 1, skip_ext_time)]
mod groebner {
    use std::sync::Arc;
    use symbolica::prelude::*;

    fn cyclic(n: usize) -> Vec<String> {
        let mut polys: Vec<_> = (1..n)
            .map(|d| {
                (0..n)
                    .map(|j| {
                        (j..j + d)
                            .map(|k| format!("x{}", k % n))
                            .collect::<Vec<_>>()
                            .join("*")
                    })
                    .collect::<Vec<_>>()
                    .join("+")
            })
            .collect();
        let product = (0..n)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join("*");
        polys.push(format!("{product}-1"));
        polys
    }

    fn katsura(n: i32) -> Vec<String> {
        let sum = (1..=n).map(|i| format!("+2*x{i}")).collect::<String>();
        let mut polys = vec![format!("x0-1{sum}")];
        for i in 0..n {
            let terms = (i - n..=n)
                .map(|j| format!("x{}*x{}", j.abs(), (i - j).abs()))
                .collect::<Vec<_>>()
                .join("+");
            polys.push(format!("{terms}-x{i}"));
        }
        polys
    }

    fn ideal<F: Field + ConvertToRing>(
        field: F,
        polys: Vec<String>,
    ) -> Vec<MultivariatePolynomial<F, u16, GrevLexOrder>> {
        let vars = Arc::new(
            (0..polys.len())
                .map(|i| PolyVariable::from(symbol!(format!("x{i}"))))
                .collect::<Vec<_>>(),
        );
        polys
            .iter()
            .map(|p| {
                parse!(p.as_str())
                    .to_polynomial::<_, u16>(&field, Some(vars.clone()))
                    .reorder::<GrevLexOrder>()
            })
            .collect()
    }

    #[divan::bench(args = [5, 6])]
    fn cyclic_modular(bencher: divan::Bencher, n: usize) {
        let input = ideal(Q, cyclic(n));
        bencher.bench_local(|| GroebnerBasis::compute(&input));
    }

    #[divan::bench(args = [5, 6, 7])]
    fn katsura_modular(bencher: divan::Bencher, n: i32) {
        let input = ideal(Q, katsura(n));
        bencher.bench_local(|| GroebnerBasis::compute(&input));
    }

    #[divan::bench(args = [5, 6])]
    fn cyclic_direct(bencher: divan::Bencher, n: usize) {
        let input = ideal(Q, cyclic(n));
        bencher.bench_local(|| GroebnerBasisOptions::new().modular(false).compute(&input));
    }

    #[divan::bench(args = [5, 6, 7])]
    fn katsura_direct(bencher: divan::Bencher, n: i32) {
        let input = ideal(Q, katsura(n));
        bencher.bench_local(|| GroebnerBasisOptions::new().modular(false).compute(&input));
    }

    // Exercise both delayed reduction and the 31-bit modular-image path.
    const PRIMES: &[u32] = &[65521, 2013265921];

    #[divan::bench(consts = PRIMES, args = [5, 6, 7])]
    fn cyclic_prime<const P: u32>(bencher: divan::Bencher, n: usize) {
        let input = ideal(Zp::new(P), cyclic(n));
        bencher.bench_local(|| GroebnerBasis::compute(&input));
    }

    #[divan::bench(consts = PRIMES, args = [5, 6, 7, 8, 9])]
    fn katsura_prime<const P: u32>(bencher: divan::Bencher, n: i32) {
        let input = ideal(Zp::new(P), katsura(n));
        bencher.bench_local(|| GroebnerBasis::compute(&input));
    }
}

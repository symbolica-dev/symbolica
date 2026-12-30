//! Conversion of number atoms to integers.
//!
//! Run with `cargo bench --features symbolica_benchmarks --bench atom_integer`.

use symbolica::{domains::integer::Integer, parse};

const INPUTS: [&str; 8] = [
    "2",
    "-1",
    "1000000",
    "123456789012345678901234567890",
    "1/2",
    "2i",
    "1.5",
    "x",
];

#[divan::bench(args = INPUTS)]
fn to_i64(bencher: divan::Bencher, input: &str) {
    let atom = parse!(input);
    bencher.bench(|| i64::try_from(divan::black_box(&atom)));
}

#[divan::bench(args = INPUTS)]
fn to_integer(bencher: divan::Bencher, input: &str) {
    let atom = parse!(input);
    bencher.bench(|| Integer::try_from(divan::black_box(&atom)));
}

fn main() {
    divan::main();
}

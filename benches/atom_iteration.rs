//! Iteration over the terms and children of an expression.
//!
//! Run with `cargo bench --features symbolica_benchmarks --bench atom_iteration`.

use symbolica::{
    atom::{Atom, AtomCore, AtomView},
    parse,
};

const TERMS: [usize; 5] = [1, 3, 8, 30, 300];

fn sum(terms: usize) -> Atom {
    let sum = (0..terms)
        .map(|i| parse!(format!("{}*f(a{i},b,g(c))*h(b,d)^2*y{i}", i + 2)))
        .fold(Atom::new(), |sum, term| sum + term);
    assert_eq!(sum.terms().count(), terms);
    sum
}

#[divan::bench(args = TERMS)]
fn terms(bencher: divan::Bencher, terms: usize) {
    let sum = sum(terms);
    bencher.bench(|| {
        divan::black_box(&sum)
            .terms()
            .map(|term| term.get_byte_size())
            .sum::<usize>()
    });
}

#[divan::bench(args = TERMS)]
fn collect_terms(bencher: divan::Bencher, terms: usize) {
    let sum = sum(terms);
    bencher.bench(|| divan::black_box(&sum).terms().collect::<Vec<AtomView>>());
}

#[divan::bench]
fn children_of_product(bencher: divan::Bencher) {
    let product = sum(1);
    bencher.bench(|| {
        divan::black_box(&product)
            .children()
            .map(|factor| factor.get_byte_size())
            .sum::<usize>()
    });
}

fn main() {
    divan::main();
}

//! Canonization of small colored multigraphs with [Graph::canonize].
//!
//! Run with `cargo bench --features symbolica_benchmarks --bench graph_canonization`.
//!
//! The graphs resemble the contraction graphs of products of tensors: a vertex
//! per tensor, colored by its name, and an edge per contracted index, colored
//! by the slots it connects. Most edges are directed, some are self-loops
//! (traces) and tensors that share several indices are joined by multi-edges.
//! Every benchmark canonizes the same fixed set of `GRAPHS` pseudo-random
//! graphs; their construction is outside the timed region.
//!
//! - `random`: graphs with `n` vertices of a few colors and about `3n/2`
//!   edges.
//! - `symmetric`: two to four identical copies of a random component, with
//!   up to `n` vertices in total (`n` rounded down to a multiple of the number
//!   of copies), so that the search finds many automorphisms.

use std::hint::black_box;

use symbolica::graph::Graph;

const GRAPHS: usize = 256;

/// A deterministic pseudo-random number generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as usize % n
    }
}

/// Add a random component with `n` vertices, `copies` times.
fn add_component(g: &mut Graph<u8, (u8, u8)>, rng: &mut Rng, n: usize, copies: usize) {
    let vertices: Vec<u8> = (0..n).map(|_| rng.below(4) as u8).collect();
    let mut edges = vec![];
    for a in 1..n {
        // a spanning tree keeps the component connected
        edges.push((rng.below(a), a));
    }
    for _ in 0..n / 2 + 1 {
        edges.push((rng.below(n), rng.below(n)));
    }
    let edges: Vec<_> = edges
        .into_iter()
        .map(|(a, b)| {
            let data = (rng.below(3) as u8, rng.below(3) as u8);
            (a, b, rng.below(4) != 0, data)
        })
        .collect();

    for _ in 0..copies {
        let offset = g.nodes().len();
        for v in &vertices {
            g.add_node(*v);
        }
        for (a, b, directed, data) in &edges {
            g.add_edge(a + offset, b + offset, *directed, *data)
                .unwrap();
        }
    }
}

fn random_graphs(n: usize) -> Vec<Graph<u8, (u8, u8)>> {
    let mut rng = Rng(0x853c_49e6_748f_ea9b ^ n as u64);
    (0..GRAPHS)
        .map(|_| {
            let mut g = Graph::new();
            add_component(&mut g, &mut rng, n, 1);
            g
        })
        .collect()
}

fn symmetric_graphs(n: usize) -> Vec<Graph<u8, (u8, u8)>> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ n as u64);
    (0..GRAPHS)
        .map(|_| {
            let copies = 2 + rng.below(3);
            let mut g = Graph::new();
            add_component(&mut g, &mut rng, (n / copies).max(1), copies);
            g
        })
        .collect()
}

fn canonize_all(graphs: &[Graph<u8, (u8, u8)>]) -> usize {
    graphs
        .iter()
        .map(|g| g.canonize().orbit_generators.len())
        .sum()
}

fn main() {
    divan::main();
}

#[divan::bench(args = [6, 12, 24], sample_count = 20, sample_size = 1, skip_ext_time)]
fn random(bencher: divan::Bencher, n: usize) {
    let graphs = random_graphs(n);
    bencher.bench_local(|| canonize_all(black_box(&graphs)));
}

#[divan::bench(args = [6, 12, 24], sample_count = 20, sample_size = 1, skip_ext_time)]
fn symmetric(bencher: divan::Bencher, n: usize) {
    let graphs = symmetric_graphs(n);
    bencher.bench_local(|| canonize_all(black_box(&graphs)));
}

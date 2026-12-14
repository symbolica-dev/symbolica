# Sharing denominator information across outputs

[Measurements](overlap.csv) from the [benchmark](overlap.rs) on an AMD Ryzen 9 5900X, Linux, Rust 1.99.1. These are synthetic univariate inputs over the field of order 2⁶¹ − 1. Each probe returns every output. All modes share samples across outputs, including the scalar baseline.

The CPU column gives median process CPU time in microseconds over 15 runs, rotating the order after a warmup for each mode. A lookup and vector copy serve each probe from a shared cache. The benchmark checks exact equality after timing. The peak column comes from a separate run counting live Rust allocation bytes above the level at entry. It includes the returned functions and excludes the prefilled cache, stack and native allocations. It measures neither RSS nor the size of the basis alone.

## What changes the cost

- In the degree pairs such as 100/100, each numerator has degree 100. Each degree-100 denominator has a common power of x − 4 of degree s and a private factor of degree 100 − s. The group mode uses one group. Pairs and fives partition those same outputs into smaller groups.
- For k independent outputs with equal numerator and denominator degree d, whose private parts of degree u are pairwise coprime, the least common denominator has degree L = d + (k − 1)u. A joint solve has k(L + 1) numerator coefficients and L denominator coefficients after normalization. Counting constraints suggests L + 1 + ceil(L/k) nodes plus checks. Scalar interpolation needs about 2d + 1 plus checks. Ignoring rounding, joint interpolation can win when u < d/(k + 1). Dependencies or cancellations can change this estimate. Both paths run on the same nodes.
- In `easy_first`, two outputs with low-degree numerators precede four or fifty degree-100 outputs. Only the degree-100 outputs are grouped in the grouping benchmarks. In `hard_first` the order is reversed. In `powers` the functions are 1/A and 1/A² for A = (x − 4)⁵⁰, and `powers_reversed` starts with 1/A².
- The `reuse` mode enables the experimental Rust option `.reuse_output_factors(true)` on one core, without any group indices. It applies to univariate rational outputs using balanced Zippel without explicit denominator hints. While the first denominator is unknown, it looks at already sampled values of later outputs. At geometrically spaced prefixes of m nodes, it tests for numerators of degree up to approximately √m by looking for a short linear recurrence of weighted reciprocal values. A zero or missing value can exclude a peer from this test. The ordinary reconstruction still handles the peer.
- The prediction is a recovered denominator or the GCD of two recovered denominators. Multiplying an output N/D by a prediction H lowers its degree sum by 2 deg gcd(H,D) − deg H. Any excess powers can cancel when dividing H out again. The transformed search runs alongside scalar interpolation and uses the same points. A prediction can cost CPU time even when it saves no probes. The final result must pass the usual independent checks. Discovery can still depend on output order, especially if the first easy denominator is unrelated to the expensive outputs.
- To estimate the break-even cost per evaluation of the whole output vector, divide extra CPU time by probes saved. For four outputs at 90% overlap this is (5463 − 4679) / (207 − 170) ≈ 21 µs. For 50 outputs at the same overlap, one large group saves nothing. Pairs save 35 probes and break even near 224 µs. These estimates assume serial execution and an approximately constant cost per point.

## Effect of discovery

With the two easy outputs last, the first degree-100 output previously consumed all 207 baseline probes. At 75% shared degree, discovery reduces this to 146 probes for both the six-output and the 52-output cases. With the easy outputs first both cases use 141. On disjoint degree-100 outputs, the screen adds about 6–8% CPU time without saving probes. A plausible but unrelated prediction can cost more. The six-output case with the easy outputs last and no shared factors costs about 35% extra CPU time.

In the mixed four-output test over ℚ, the default used 522 probes. Reuse used 474 with the easy outputs first and 466 with the difficult ones first. The difference between orders comes from the spaced searches for a candidate. All savings were at the first prime. The other four synthetic rows showed no savings from reuse.

## Sharing verification primes

On the synthetic 138-output row over ℚ, the default used 6 primes and 522 probes. Dedicated verification with `.verify_on_image_primes(false)` used 9 primes and 531 probes. Both runs required one fresh verification prime per candidate. The default checked early candidates at primes already needed to lift the other outputs.

## Reproduce from the repository root

```sh
cargo rustc --locked --profile dev-optim --lib --no-default-features \
  --features tracing_max_level_info,integer-gmp,float-mpfr,native_code_generation \
  -- -C debuginfo=0 -C debug-assertions=no
for flag in '' '--cfg track'; do
  CARGO_CRATE_NAME=overlap rustc --edition=2024 -C opt-level=3 -C target-cpu=native \
    -L dependency=target/dev-optim/deps --extern symbolica=target/dev-optim/libsymbolica.rlib \
    $flag benches/reconstruction/overlap.rs -o target/dev-optim/overlap
  target/dev-optim/overlap
done
cargo test --test reconstruction -- five_loop:: --include-ignored --nocapture
```

The last command checks synthetic rows over ℚ through coefficient lifting and verification. Its probe counts include every prime. These rows use generated coefficients and do not measure an actual five-loop reduction.

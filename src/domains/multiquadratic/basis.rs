//! Square-class coordinates may change as factors split. Generator indices never do.

use ahash::HashMap;
use smallvec::{SmallVec, smallvec};

use super::{Integer, Rational};

/// Little-endian words, with exactly one word for masks below 2^64.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Mask(pub SmallVec<[u64; 1]>);

impl Mask {
    pub fn word(value: u64) -> Self {
        Self(smallvec![value])
    }

    pub(super) fn unit(index: usize) -> Self {
        let mut bits = Self::word(0);
        bits.set(index);
        bits
    }

    fn set(&mut self, index: usize) {
        if self.0.len() <= index / 64 {
            self.0.resize(index / 64 + 1, 0);
        }
        self.0[index / 64] |= 1 << (index % 64);
    }

    pub fn xor(&mut self, other: &[u64]) {
        if self.0.len() < other.len() {
            self.0.resize(other.len(), 0);
        }
        for (a, b) in self.0.iter_mut().zip(other) {
            *a ^= b;
        }
        while self.0.len() > 1 && self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
}

pub(super) fn highest_bit(words: &[u64]) -> Option<usize> {
    let last = *words.last().unwrap();
    (last != 0).then(|| (words.len() - 1) * 64 + last.ilog2() as usize)
}

pub(super) fn indices(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(i, &word)| {
        let mut bits = word;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(i * 64 + bit)
        })
    })
}

/// The square-class row is the XOR of the rows of the indicated generators.
#[derive(Clone)]
struct Row {
    class: Mask,
    generators: Mask,
}

impl Row {
    fn reduce(&mut self, pivots: &[Option<Row>]) -> Option<usize> {
        while let Some(i) = highest_bit(&self.class.0) {
            let Some(row) = &pivots[i] else {
                return Some(i);
            };
            self.class.xor(&row.class.0);
            self.generators.xor(&row.generators.0);
        }
        None
    }
}

fn is_square(n: &Integer) -> bool {
    let r = n.root(2);
    &r * &r == *n
}

#[derive(Clone)]
struct Factor {
    value: Integer,
    square: bool,
}

impl Factor {
    fn new(value: Integer) -> Self {
        Self {
            square: is_square(&value),
            value,
        }
    }
}

/// Refine pairwise coprime factors to also generate d multiplicatively.
/// Splitting f into g and f/g can expose further overlaps, e.g. 12 and 2.
fn refine(factors: &mut Vec<Factor>, d: Integer) {
    let mut pending = vec![d];
    while let Some(mut x) = pending.pop() {
        for f in factors.iter_mut() {
            if x.is_one() {
                break;
            }
            let g = x.gcd(&f.value);
            if g.is_one() {
                continue;
            }
            if g != f.value {
                pending.push(&f.value / &g);
                *f = Factor::new(g);
            }
            x /= &f.value;
            while !x.is_one() {
                let (q, r) = x.quot_rem(&f.value);
                if !r.is_zero() {
                    break;
                }
                x = q;
            }
            // x may still share a proper divisor with this factor.
            if !x.gcd(&f.value).is_one() {
                pending.push(x);
                x = Integer::one();
                break;
            }
        }
        if !x.is_one() {
            factors.push(Factor::new(x));
        }
    }
}

/// Strip known factors while collecting their parities. A coprime remainder
/// can be appended without changing any earlier coordinate. Only a proper
/// common divisor of an existing factor requires refinement.
fn decompose(d: &Integer, factors: &[Factor]) -> Option<(Mask, Integer)> {
    let mut rest = d.clone();
    let mut bits = Mask::word(0);
    for (i, f) in factors.iter().enumerate() {
        if rest.is_one() {
            break;
        }
        let mut odd = false;
        loop {
            let g = rest.gcd(&f.value);
            if g.is_one() {
                break;
            }
            if g != f.value {
                return None;
            }
            rest /= &f.value;
            odd = !odd;
        }
        if odd && !f.square {
            bits.set(i);
        }
    }
    Some((bits, rest))
}

/// Each nonsquare factor has a prime of odd valuation unique to that
/// factor, so its parity is an independent coordinate even if composite.
fn coordinates(d: &Integer, factors: &[Factor]) -> Mask {
    let mut rest = d.clone();
    let mut bits = Mask::word(0);
    for (i, f) in factors.iter().enumerate() {
        if rest.is_one() {
            break;
        }
        let mut odd = false;
        loop {
            let (q, r) = rest.quot_rem(&f.value);
            if !r.is_zero() {
                break;
            }
            rest = q;
            odd = !odd;
        }
        if odd && !f.square {
            bits.set(i);
        }
    }
    debug_assert!(rest.is_one());
    bits
}

pub(super) struct Basis {
    // Index 0 is always i. Only positive integers participate in refinement.
    pub generators: Vec<Integer>,
    factors: Vec<Factor>,
    pivots: Vec<Option<Row>>,
    roots: HashMap<Integer, (Mask, Rational)>,
}

impl Default for Basis {
    fn default() -> Self {
        Self {
            generators: vec![(-1).into()],
            factors: Vec::new(),
            pivots: Vec::new(),
            roots: HashMap::default(),
        }
    }
}

impl Basis {
    pub fn product(&self, mask: &[u64]) -> Integer {
        indices(mask).fold(Integer::one(), |p, i| p * &self.generators[i])
    }

    pub fn lookup(&self, d: &Integer) -> Option<(Mask, Rational)> {
        self.roots.get(d).cloned()
    }

    /// Change coordinates only for factors that split. Each delta removes
    /// the old bit and inserts its new parity vector. The generator masks
    /// still represent the same products, though pivot positions may move.
    fn refined_pivots(&self, factors: &[Factor]) -> Vec<Option<Row>> {
        let mut deltas = Vec::new();
        for (i, (old, new)) in self.factors.iter().zip(factors).enumerate() {
            if !old.square && old.value != new.value {
                let mut delta = coordinates(&old.value, factors);
                delta.xor(&Mask::unit(i).0);
                deltas.push((i, delta));
            }
        }
        let mut pivots: Vec<Option<Row>> = (0..factors.len()).map(|_| None).collect();
        for old in self.pivots.iter().flatten() {
            let mut row = old.clone();
            for (i, delta) in &deltas {
                if old
                    .class
                    .0
                    .get(i / 64)
                    .is_some_and(|w| w & (1 << (i % 64)) != 0)
                {
                    row.class.xor(&delta.0);
                }
            }
            let pivot = row.reduce(&pivots).expect("independent generator");
            pivots[pivot] = Some(row);
        }
        pivots
    }

    /// Express sqrt(d) in the current generators, optionally extending the field.
    pub fn resolve(&mut self, d: Integer, grow: bool) -> Option<(Mask, Rational)> {
        if let Some(root) = self.lookup(&d) {
            return Some(root);
        }
        let root = d.root(2);
        if &root * &root == d {
            return Some((Mask::word(0), root.into()));
        }

        let class = if let Some((mut class, rest)) = decompose(&d, &self.factors) {
            if !rest.is_one() {
                let square = rest != d && is_square(&rest);
                if !square {
                    if !grow {
                        return None;
                    }
                    class.set(self.factors.len());
                }
                // Keep square factors for future exact decompositions, but
                // never install factors from a membership-only probe.
                if grow {
                    self.factors.push(Factor {
                        value: rest,
                        square,
                    });
                    self.pivots.push(None);
                }
            }
            class
        } else {
            let mut factors = self.factors.clone();
            refine(&mut factors, d.clone());
            let pivots = self.refined_pivots(&factors);
            let class = coordinates(&d, &factors);
            if !grow {
                let mut row = Row {
                    class,
                    generators: Mask::word(0),
                };
                return row
                    .reduce(&pivots)
                    .is_none()
                    .then(|| self.scaled_root(&d, row.generators));
            }
            self.factors = factors;
            self.pivots = pivots;
            class
        };

        let mut row = Row {
            class,
            generators: Mask::word(0),
        };
        let result = if let Some(pivot) = row.reduce(&self.pivots) {
            if !grow {
                return None;
            }
            let generator = Mask::unit(self.generators.len());
            row.generators.xor(&generator.0);
            self.pivots[pivot] = Some(row);
            self.generators.push(d.clone());
            (generator, Rational::one())
        } else {
            self.scaled_root(&d, row.generators)
        };
        self.roots.insert(d, result.clone());
        Some(result)
    }

    fn scaled_root(&self, d: &Integer, mask: Mask) -> (Mask, Rational) {
        let product = self.product(&mask.0);
        if &product == d {
            return (mask, Rational::one());
        }
        // d / product is a rational square by elimination.
        let ratio = Rational::from((d.clone(), product));
        let c = Rational::from_int_unchecked(
            ratio.numerator_ref().root(2),
            ratio.denominator_ref().root(2),
        );
        debug_assert_eq!(&c * &c, ratio);
        (mask, c)
    }
}

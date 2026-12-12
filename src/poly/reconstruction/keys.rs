//! Keyed, portable streams of sample points.
//!
//! A sample point is a function of the seed, the prime and its role in the
//! reconstruction: the anchor of an epoch, the `j`-th verification point of an
//! epoch, the `j`-th sample along a line. It does not depend on how many points
//! were drawn before it. So two reconstructions with the same settings probe
//! the same points for as long as they take the same steps, whatever functions
//! they reconstruct, and a step that is repeated at the same anchors finds its
//! earlier samples in the cache.
//!
//! A key is a hash of a tuple of words. The `index`-th element of its stream is
//! computed directly from the key and `index`, without the elements before it.
//!
//! Every key of a reconstruction starts with `(seed, prime, role, epoch)` (see
//! `Context::epoch_key`), and no role is appended later, so keys of different
//! roles are hashes of different tuples. A keyed point takes its coordinate `i`
//! from element `i` of the stream of its key. Further words tell the points of
//! one role apart: point `j` of a check has the key `(..., epoch, j)`, and a
//! line appends its points at `t = 0` and `t = 1`; the stream of the line's key
//! gives the samples `t` along it.
//!
//! The hash is built from the SplitMix64 generator (Steele, Lea and Flood,
//! "Fast splittable pseudorandom number generators", OOPSLA 2014), written out
//! here together with a fixed rejection rule for field elements. The points
//! therefore do not change with the platform, the Rust release or a dependency.
//! Changing a role tag, the order of the words of a key or the mixing changes
//! every sample point: results stay correct, but the oracle is called at other
//! points than before.

/// The increment of SplitMix64: `2^64` divided by the golden ratio, made odd.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// The output function of SplitMix64 (Stafford's "Mix13"), a bijection of
/// `u64` that spreads every input bit over the whole word.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// An 8-byte ASCII name as a big-endian word, the tag of a [`Role`].
const fn tag(name: &[u8; 8]) -> u64 {
    u64::from_be_bytes(*name)
}

/// What a sample point is for: the third word of its key, after the seed and
/// the prime. Points with different roles are independent, even when the rest
/// of their keys agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(super) enum Role {
    /// The main anchor of an epoch: the point through which balanced Zippel,
    /// the slices of `Automatic` and the degree slices of Cuyt–Lee run.
    Anchor = tag(b"anchor\0\0"),
    /// The anchor of the second slice along the last variable of `Automatic`.
    OtherAnchor = tag(b"anchor2\0"),
    /// The direction of the affine line of `Automatic`.
    Direction = tag(b"directn\0"),
    /// The anchor of the second slices of the factored reconstruction.
    FactorAnchor = tag(b"factanch"),
    /// The shift of the Cuyt–Lee lines where the origin has no value.
    Shift = tag(b"shift\0\0\0"),
    /// The point whose powers are the directions of the Cuyt–Lee lines.
    DirectionBase = tag(b"dirbase\0"),
    /// The point whose powers are the directions of the lines of support
    /// reuse over Q. It differs from [`Role::DirectionBase`], so that the
    /// reconstruction that follows a refuted reuse does not inherit its lines,
    /// except the only line of a univariate function.
    ReuseBase = tag(b"reusebas"),
    /// The fixed point of the BMA methods.
    BmaFixed = tag(b"bmafixed"),
    /// The fixed point of the polynomial probe with denominator hints.
    HintProbe = tag(b"hintprob"),
    /// The points of the final check of a candidate: of an attempt in a
    /// prime field, or of a candidate over Q at a verification prime.
    Verification = tag(b"verify\0\0"),
    /// The points of the check of a candidate of the polynomial probe with
    /// denominator hints.
    HintCheck = tag(b"hintchck"),
    /// The points of the check of an image of support reuse over Q. They
    /// differ from the [`Role::Verification`] points, which the
    /// reconstruction that follows a refuted reuse probes at the same prime.
    ReuseCheck = tag(b"reusechk"),
    /// The points of the checks of a slice of the BMA methods, keyed further
    /// by the number of variables of the slice.
    SliceCheck = tag(b"slicechk"),
    /// Independent checks for an additive extension of a balanced slice.
    AdditiveCheck = tag(b"addcheck"),
    /// The samples along a line, keyed by the line.
    Line = tag(b"line\0\0\0\0"),
}

/// The key of a stream: a hash of a tuple of words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Key(u64);

impl Key {
    /// The key of the one-word tuple `(word)`.
    pub(super) const fn new(word: u64) -> Self {
        Self(0).with(word)
    }

    /// The key of this tuple followed by `word`. For a fixed key, different
    /// words give different keys.
    pub(super) const fn with(self, word: u64) -> Self {
        Self(mix(self.0.wrapping_add(GOLDEN_GAMMA) ^ mix(word)))
    }

    /// The key of this tuple followed by the tag of `role`.
    pub(super) const fn role(self, role: Role) -> Self {
        self.with(role as u64)
    }

    /// Element `index` of the stream of this key: a uniformly random integer
    /// in `1..prime`, so a nonzero residue modulo `prime`.
    ///
    /// The words come from the SplitMix64 generator seeded with the key of
    /// `index`. A word is accepted when it lies below `2^64 - (2^64 mod n)`,
    /// the largest multiple of `n = prime - 1` not above `2^64`, and then
    /// reduced modulo `n`; otherwise the next word is tried. Every residue is
    /// therefore equally likely, and at most half of the words are rejected.
    pub(super) fn nonzero(self, prime: u64, index: u64) -> u64 {
        debug_assert!(prime >= 2, "a field has at least two elements");
        let n = prime - 1;
        // `2^64 mod n`: the words from `2^64 - excess` on are rejected.
        let excess = (u64::MAX % n + 1) % n;
        let mut state = self.with(index).0;
        loop {
            state = state.wrapping_add(GOLDEN_GAMMA);
            let word = mix(state);
            if word <= u64::MAX - excess {
                return word % n + 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mixing is that of the reference SplitMix64: its first outputs from
    /// the state zero.
    #[test]
    fn mixing_matches_splitmix64() {
        let mut state = 0u64;
        let outputs = [
            0xe220_a839_7b1d_cdaf,
            0x6e78_9e6a_a1b9_65f4,
            0x06c4_5d18_8009_454f,
        ];
        for expected in outputs {
            state = state.wrapping_add(GOLDEN_GAMMA);
            assert_eq!(mix(state), expected);
        }
    }

    /// Fixed outputs: a change here moves every sample point of every
    /// reconstruction.
    #[test]
    fn streams_are_pinned() {
        let prime = (1 << 61) - 1;
        let root = Key::new(7).with(prime);
        assert_eq!(root, Key(0x5a92_cdd1_862e_8044));
        let anchor = root.role(Role::Anchor).with(0);
        assert_eq!(
            [0, 1, 2].map(|i| anchor.nonzero(prime, i)),
            [115702816173829719, 1666670227360866638, 2029462631054680499]
        );
        assert_eq!([0, 1, 2].map(|i| anchor.nonzero(2, i)), [1, 1, 1]);
    }

    /// The rejection rule, with a modulus that need not be prime: with
    /// `prime - 1 = 2^63 + 1`, almost half of the words are rejected. Elements
    /// 0 and 5 need three further words, element 1 none.
    #[test]
    fn rejection_is_pinned() {
        let prime = (1 << 63) + 2;
        let anchor = Key::new(7).with((1 << 61) - 1).role(Role::Anchor).with(0);
        assert_eq!(
            [0, 1, 5].map(|i| anchor.nonzero(prime, i)),
            [
                5867647063896835451,
                3972513236574560588,
                8652270659750440267
            ]
        );
    }
}

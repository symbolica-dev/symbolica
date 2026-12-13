//! The state of one reconstruction in a prime field: the keyed sample points
//! (see [`super::keys`]), the cache of oracle values, the transforms that the
//! methods apply to the oracle, restoring the caller's variable order, and the
//! final verification. Also the small helpers that evaluate a reconstructed
//! fraction.
use super::balanced::BalancedPilot;
use super::keys::{Key, Role};
use super::*;
use crate::{
    arith,
    domains::{Field, Ring, RingOps, finite_field::FiniteFieldCore},
    poly::univariate::UnivariatePolynomial,
};
use std::{borrow::Cow, cell::Cell, mem};

/// Random points drawn per needed sample before a sampling loop gives up;
/// repeated points and poles are skipped (tuned empirically).
pub(super) const DRAWS_PER_SAMPLE: usize = 16;

/// The step of a reconstruction that announces a point (see
/// [`Context::announce`]). Each announces as certain only points that the
/// function will ask for unless something fails first; in debug builds each
/// counts the points that it announced as certain and the function then did
/// not use (see [`Strands`]), so that a hook that announces more than its step
/// reads shows up in tests. Speculative points are not counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hook {
    /// The points of a check of a candidate ([`Context::check_at`]).
    Check,
    /// The samples of a row at known degrees (`Context::degree_row`).
    DegreeRow,
    /// The samples of a sparse row and its checks (`Context::sparse_row`).
    SparseRow,
    /// The samples of a linear solve on a line (`Context::line_solve`).
    LineSolve,
    /// The samples that a Thiele interpolation reads at least before it can
    /// end (`Context::thiele_seeded`).
    Thiele,
    /// The rows after the first of a stage of balanced Zippel.
    BalancedRows,
    /// The first samples of the degree slices of Cuyt–Lee.
    CuytLeeSlices,
    /// The origin, where Cuyt–Lee starts after its degree slices.
    Origin,
    /// The lines of the directions of a step of Zippel interpolation.
    Zippel,
    /// The samples of a BMA sequence up to its next possible recovery.
    BmaHorizon,
    /// The checks of a partially reconstructed slice (`Context::verify_active`).
    VerifyActive,
    /// The rows of Hu–Monagan up to the next possible recovery of every
    /// coefficient sequence.
    HuMonaganRows,
    /// The first samples of the two slices along the last variable with
    /// which `Automatic` selects a method.
    SelectionSlices,
    /// The anchor and the rows of a factored reconstruction.
    Factored,
    /// The lines and checks of a reuse of the support over Q.
    SupportReuse,
}

impl Hook {
    /// Every hook, in the order of [`Self::name`] and of the counts of
    /// `take_stranded`.
    const ALL: [Self; 15] = [
        Self::Check,
        Self::DegreeRow,
        Self::SparseRow,
        Self::LineSolve,
        Self::Thiele,
        Self::BalancedRows,
        Self::CuytLeeSlices,
        Self::Origin,
        Self::Zippel,
        Self::BmaHorizon,
        Self::VerifyActive,
        Self::HuMonaganRows,
        Self::SelectionSlices,
        Self::Factored,
        Self::SupportReuse,
    ];

    #[cfg(test)]
    fn name(self) -> &'static str {
        match self {
            Self::Check => "check",
            Self::DegreeRow => "degree_row",
            Self::SparseRow => "sparse_row",
            Self::LineSolve => "line_solve",
            Self::Thiele => "thiele",
            Self::BalancedRows => "balanced_rows",
            Self::CuytLeeSlices => "cuyt_lee_slices",
            Self::Origin => "origin",
            Self::Zippel => "zippel",
            Self::BmaHorizon => "bma_horizon",
            Self::VerifyActive => "verify_active",
            Self::HuMonaganRows => "hu_monagan_rows",
            Self::SelectionSlices => "selection_slices",
            Self::Factored => "factored",
            Self::SupportReuse => "support_reuse",
        }
    }
}

/// What [`STRANDED`] counts for each hook.
#[derive(Clone, Copy)]
enum Count {
    /// The points that the hook announced.
    Announced,
    /// The points that the function did not use, in work that succeeded with
    /// nothing failing after their announcement.
    StrandedInSuccess,
    /// The points that the function did not use.
    Stranded,
}

thread_local! {
    /// Debug builds: per hook, the points of each [`Count`] (see
    /// [`Strands`]). A counter per thread, so that each test sees the
    /// reconstructions it ran.
    static STRANDED: Cell<[[usize; 3]; Hook::ALL.len()]> =
        const { Cell::new([[0; 3]; Hook::ALL.len()]) };
}

/// Add `count` points of `hook` to the count `which` of [`STRANDED`].
fn count_points(hook: Hook, which: Count, count: usize) {
    STRANDED.with(|stranded| {
        let mut counts = stranded.get();
        counts[hook as usize][which as usize] += count;
        stranded.set(counts);
    });
}

/// The counts of [`STRANDED`] on one thread.
pub(super) type StrandedCounts = [[usize; 3]; Hook::ALL.len()];

/// Take the counts of [`STRANDED`] on this thread, and reset them: a lane
/// of a session hands them to the calling thread when it ends (see
/// [`add_stranded`]).
pub(super) fn take_stranded_counts() -> StrandedCounts {
    STRANDED.with(|stranded| stranded.replace([[0; 3]; Hook::ALL.len()]))
}

/// Add `counts`, taken on a lane of a session, to the counts of this thread,
/// so that the reconstruction counts as on one thread.
pub(super) fn add_stranded(counts: &StrandedCounts) {
    STRANDED.with(|stranded| {
        let mut sum = stranded.get();
        for (sum, counts) in sum.iter_mut().zip(counts) {
            for (sum, count) in sum.iter_mut().zip(counts) {
                *sum += count;
            }
        }
        stranded.set(sum);
    });
}

/// For the tests of the lookahead: the points that each hook announced on
/// this thread since the last call, those that the function did not use in
/// successful work, and those that it did not use, and reset the counts. All
/// zero in release builds, which do not count.
#[cfg(test)]
fn take_stranded() -> Vec<(&'static str, usize, usize, usize)> {
    let counts = take_stranded_counts();
    Hook::ALL
        .iter()
        .map(|&hook| {
            let [announced, success, all] = counts[hook as usize];
            (hook.name(), announced, success, all)
        })
        .collect()
}

/// Debug builds: the hook that announced each point that the function has
/// not used yet, and the number of failures before the announcement (see
/// [`Context::note_failure`]). A point that is announced as certain may stay
/// unused only when something fails after its announcement: a refuted
/// candidate, an unlucky point or a limit. When the work of the function
/// succeeds, a point without a failure after its announcement was announced
/// in error; [`STRANDED`] counts such points apart from the rest. Release
/// builds keep nothing, and the map never allocates there.
#[derive(Default)]
struct Strands {
    origin: PointMap<(Hook, u64)>,
    failures: u64,
}

impl Strands {
    fn announced(&mut self, point: &[Element], hook: Hook) {
        if cfg!(debug_assertions) {
            count_points(hook, Count::Announced, 1);
            self.origin.insert(point.into(), (hook, self.failures));
        }
    }

    fn used(&mut self, point: &[Element]) {
        if cfg!(debug_assertions) {
            self.origin.remove(point);
        }
    }

    fn failed(&mut self) {
        if cfg!(debug_assertions) {
            self.failures += 1;
        }
    }

    /// The function will not use `point`, which it announced.
    fn abandon(&mut self, point: &[Element]) {
        if cfg!(debug_assertions)
            && let Some((hook, _)) = self.origin.remove(point)
        {
            count_points(hook, Count::Stranded, 1);
        }
    }

    /// The work of the function succeeded: count the points that it did not
    /// use although nothing failed after their announcement.
    fn succeeded(&self) {
        if cfg!(debug_assertions) {
            for &(hook, failures) in self.origin.values() {
                if failures == self.failures {
                    count_points(hook, Count::StrandedInSuccess, 1);
                }
            }
        }
    }

    /// The work of the function at this prime has ended: it uses none of the
    /// points it announced and did not use.
    fn finish(&mut self) {
        if cfg!(debug_assertions) {
            for (_, (hook, _)) in self.origin.drain() {
                count_points(hook, Count::Stranded, 1);
            }
        }
    }
}

/// Raw oracle values by point, in the caller's variable order. The points are
/// pseudorandom field elements, so a fast hash serves (see [`PointMap`]).
pub(super) type Cache = ahash::HashMap<Vec<Element>, Option<Element>>;

pub(super) struct Context<'a> {
    pub(super) field: Zp64,
    /// The zero polynomial in the variables of the reconstruction.
    pub(super) template: Polynomial,
    pub(super) black_box: &'a mut (dyn OutputOracle + 'a),
    pub(super) settings: &'a Settings,
    /// The current bound of the adaptive degree search.
    pub(super) degree_bound: u16,
    /// Set when a Thiele interpolation of the untransformed oracle exceeded
    /// the degree bound during the current attempt. A slice of the function
    /// has no larger degrees than the function, so the bound is too small and
    /// the attempt is repeated with a larger one.
    pub(super) degree_overflow: bool,
    /// The key of every sample point: the seed and the prime.
    pub(super) root: Key,
    /// The epoch of the anchors, verification points and lines. A new attempt
    /// starts a new epoch, and so does balanced Zippel within an attempt when
    /// it cannot use the anchors of the selection: after a failed forecast
    /// that left no slices, or after a refuted separated candidate. An attempt
    /// repeated with a larger degree bound keeps its epoch, so that its lines
    /// continue from the cache.
    pub(super) epoch: u64,
    /// Raw oracle values by point, in the caller's variable order.
    pub(super) cache: Cache,
    /// The work of this reconstruction; `selected_methods` stays empty.
    pub(super) stats: ReconstructionStats,
    /// The method of the current attempt; for `Automatic`, the one selected.
    pub(super) selected_method: Option<ReconstructionMethod>,
    /// Oracle values other than `None`, including cached ones.
    pub(super) finite_values: usize,
    /// A cap on `stats.probes` during a turn of balanced Zippel in
    /// `automatic_polynomial`; a new probe beyond it fails with
    /// [`Error::TrialLimit`].
    pub(super) trial_probe_limit: Option<usize>,
    /// A variable that `Automatic` swapped with the last one for this attempt.
    /// Cache keys and the result use the caller's order.
    pub(super) swapped_variable: Option<usize>,

    // Transforms of the oracle that `probe` applies on top of the raw values.
    // Each is set around one reconstruction step and cleared afterwards, also
    // on errors. The cache and the final verification use the raw values.
    /// Monomial factors `[numerator, denominator]` divided out of the
    /// function, inside the pruned Cuyt–Lee reconstruction.
    pub(super) monomial_factors: Option<[Vec<u16>; 2]>,
    /// Univariate factors `[numerator, denominator]` per variable divided out
    /// of the function, during a factored reconstruction.
    pub(super) removed_factors: Vec<(usize, [UnivariatePolynomial<Zp64>; 2])>,
    /// A numerator factor in the last variable, hypothesized from two slices
    /// and divided out during a separated balanced reconstruction.
    pub(super) removed_numerator_factor: Option<UnivariatePolynomial<Zp64>>,
    /// Pins the last coordinate of every probe while the other variables of a
    /// separated function are reconstructed.
    pub(super) fixed_last_variable: Option<Element>,

    // Slices that `Automatic` reconstructed while selecting a method, handed to
    // balanced Zippel so that it does not probe them again. Each is consumed
    // once; selection clears them at the start of every attempt.
    /// A slice along the last variable.
    pub(super) balanced_pilot: Option<BalancedPilot>,
    /// The anchor and the slice along the first variable.
    pub(super) balanced_initial: Option<(Vec<Element>, Fraction)>,
    /// The slices along the other variables at the same anchor, by variable.
    pub(super) balanced_survey: Vec<Option<Fraction>>,

    /// The points announced ahead of their requests; `None` unless the
    /// settings ask for lookahead, so that the serial entry points never
    /// announce anything and call the oracle exactly at the requests.
    ahead: Option<Ahead>,
    /// The points that earlier phases of this function handed to the session
    /// and never used (see [`Handover`]).
    unused_before: usize,
}

/// The points that one function has announced ahead of its requests (see
/// [`Announced`]), and what has become of them. Announcements never enter the
/// cache, which holds only the values that the function has used, so they
/// change neither its probes nor its limits.
struct Ahead {
    /// Announced, not handed to the session yet: they go with the next
    /// request that the cache cannot answer.
    queue: Vec<Announced>,
    /// Announced and not used by this function yet: queued, or handed to the
    /// session.
    announced: PointSet,
    /// The points of `announced` that were announced as
    /// [`Priority::Speculative`] only. A step that later knows that it will
    /// read one announces it again as certain (see [`Context::announce_raw`]).
    speculated: PointSet,
    /// How many points a step that reads an unknown number of samples
    /// announces as [`Priority::Speculative`] beyond those that it will
    /// certainly read (see [`Context::speculative_end`]); zero unless the
    /// lookahead is [`Lookahead::Speculative`].
    width: u64,
    /// Debug builds: the hooks of the points in `announced` that were
    /// announced as certain.
    strands: Strands,
}

impl Ahead {
    /// The announcement state of a new context with `settings`, or `None`
    /// when nothing is announced.
    fn new(settings: &Settings) -> Option<Self> {
        (settings.lookahead != Lookahead::None).then(|| Self {
            queue: Vec::new(),
            announced: PointSet::default(),
            speculated: PointSet::default(),
            // As many points as the cores can evaluate while the step reads
            // the next one (see `Lookahead::Speculative`).
            width: if settings.lookahead == Lookahead::Speculative {
                settings.cores.max(1) as u64
            } else {
                0
            },
            strands: Strands::default(),
        })
    }
}

/// What a function keeps between its contexts: the oracle values that it has
/// used at the current prime, and the points that it has handed to the
/// session without using them. A context resumes from it and leaves it
/// behind for the next one: a reconstruction after a refuted reuse of the
/// support, at the same prime, or the next phase of a lifting.
///
/// The points handed over but not used count against `max_probes` (see
/// [`Context::announce`]), so that a function stops announcing once its
/// probe limit is reached and the points evaluated for it stay within twice
/// the limit (see `Reconstructor::max_probes`). Like the probes, the count
/// depends only on the work of the function, never on when the session
/// evaluates the points.
#[derive(Default)]
pub(super) struct Handover {
    /// Raw oracle values by point, in the caller's variable order.
    pub(super) cache: Cache,
    /// Handed to the session at the current prime and not used yet.
    announced: PointSet,
    /// The points of `announced` that were announced as speculative only.
    speculated: PointSet,
    /// Handed to the session at earlier primes and never used.
    unused: usize,
    /// Debug builds: the hooks of the points in `announced` that were
    /// announced as certain.
    strands: Strands,
}

impl Drop for Handover {
    /// The work of the function at this prime has ended, and the points that
    /// it announced and did not use stay unused.
    fn drop(&mut self) {
        self.strands.finish();
    }
}

impl Handover {
    /// The start of a phase of a function that left `unused` points unused
    /// in its earlier phases (see [`Self::unused`]).
    pub(super) fn new(unused: usize) -> Self {
        let mut handover = Self::default();
        handover.unused = unused;
        handover
    }

    /// The points that the function has handed to the session and not used,
    /// in all its phases so far. At the end of a phase, all of them stay
    /// unused: a later phase is at another prime.
    pub(super) fn unused(&self) -> usize {
        self.unused + self.announced.len()
    }
}

impl<'a> Context<'a> {
    pub(super) fn new(
        field: Zp64,
        template: Polynomial,
        black_box: &'a mut (dyn OutputOracle + 'a),
        settings: &'a Settings,
        degree_bound: u16,
    ) -> Self {
        let root = Key::new(settings.seed).with(field.get_prime());
        Self {
            field,
            template,
            black_box,
            settings,
            degree_bound,
            degree_overflow: false,
            root,
            epoch: 0,
            cache: Cache::default(),
            stats: ReconstructionStats::default(),
            selected_method: None,
            finite_values: 0,
            trial_probe_limit: None,
            monomial_factors: None,
            balanced_pilot: None,
            balanced_initial: None,
            balanced_survey: Vec::new(),
            removed_factors: Vec::new(),
            swapped_variable: None,
            removed_numerator_factor: None,
            fixed_last_variable: None,
            ahead: Ahead::new(settings),
            unused_before: 0,
        }
    }

    /// Continue the work of the function from `handover`, which is left
    /// empty until [`Self::handover`] fills it again.
    pub(super) fn resume(&mut self, handover: &mut Handover) {
        self.cache = mem::take(&mut handover.cache);
        self.unused_before = handover.unused;
        if let Some(ahead) = &mut self.ahead {
            ahead.announced = mem::take(&mut handover.announced);
            ahead.speculated = mem::take(&mut handover.speculated);
            ahead.strands = mem::take(&mut handover.strands);
        }
    }

    /// Leave the work of the function in `handover`, for the next context
    /// at the same prime or the next phase. Points still queued are dropped:
    /// the session never saw them.
    pub(super) fn handover(&mut self, handover: &mut Handover) {
        self.drop_queue();
        handover.cache = mem::take(&mut self.cache);
        handover.unused = self.unused_before;
        if let Some(ahead) = &mut self.ahead {
            handover.announced = mem::take(&mut ahead.announced);
            handover.speculated = mem::take(&mut ahead.speculated);
            handover.strands = mem::take(&mut ahead.strands);
        }
    }

    /// Record that a step of the function failed and the function goes on
    /// with other work: an attempt, a candidate that did not verify, or an
    /// optional step that did not succeed. The step may leave points unused
    /// that it announced (see [`Strands`]).
    pub(super) fn note_failure(&mut self) {
        if let Some(ahead) = &mut self.ahead {
            ahead.strands.failed();
        }
    }

    /// Record that the work of the function in this context succeeded (see
    /// [`Strands`]).
    pub(super) fn note_success(&self) {
        if let Some(ahead) = &self.ahead {
            ahead.strands.succeeded();
        }
    }
}

/// The coefficient of `variable^degree` in `p`, which must not depend on the
/// other variables.
pub(super) fn univariate_coefficient(p: &Polynomial, variable: usize, degree: u16) -> Element {
    p.into_iter()
        .find(|m| m.exponents[variable] == degree)
        .map_or_else(|| p.ring().zero(), |m| *m.coefficient)
}

/// Element `index` of the stream of `key`: a uniformly random nonzero element
/// of `field`.
fn keyed_nonzero(field: &Zp64, key: Key, index: u64) -> Element {
    field.to_element(key.nonzero(field.get_prime(), index))
}

/// The value of `r` at `point`, or `None` at a zero of its denominator.
pub(super) fn evaluate(r: &Fraction, point: &[Element]) -> Option<Element> {
    let f = r.numerator.ring();
    let d = r.denominator.replace_all(point);
    (!f.is_zero(&d)).then(|| f.div(&r.numerator.replace_all(point), &d))
}

impl Context<'_> {
    /// The number of random points tried to find `verification_points` usable ones.
    pub(super) fn verification_samples(&self) -> usize {
        self.settings
            .verification_points
            .saturating_mul(DRAWS_PER_SAMPLE)
    }

    /// The point of `key`, with uniformly random nonzero coordinates. They are
    /// drawn in the caller's variable order and then put in the order of this
    /// attempt, so a variable swap changes which lines through the point are
    /// used, not the point itself.
    pub(super) fn keyed_point(&self, key: Key) -> Vec<Element> {
        let point: Vec<_> = (0..self.template.nvars())
            .map(|i| keyed_nonzero(&self.field, key, i as u64))
            .collect();
        // The swap of two variables is its own inverse.
        self.original_point(&point).into_owned()
    }

    /// The key `(seed, prime, role, epoch)` of the points with `role` in the
    /// current epoch, which every key of a sample point starts with (see
    /// [`super::keys`]).
    pub(super) fn epoch_key(&self, role: Role) -> Key {
        self.root.role(role).with(self.epoch)
    }

    /// The point with `role` in the current epoch: an anchor, a direction, a
    /// shift, the base of the powers of a sequence or a fixed point.
    pub(super) fn epoch_point(&self, role: Role) -> Vec<Element> {
        self.keyed_point(self.epoch_key(role))
    }

    /// The key of the samples `t` along the line `t -> map(t)` in the current
    /// epoch: the points of the line at `t = 0` and `t = 1` as the oracle
    /// sees them (pinned and in the caller's variable order). For a line along
    /// one variable this is the variable and the other coordinates. Every
    /// interpolation along one line therefore reads the same samples: a Thiele
    /// interpolation, a row at known degrees or a sparse row and its checks,
    /// whatever step it belongs to, and a repeated step finds them cached.
    /// The epoch gives new samples in every attempt also on lines that do not
    /// pass through an anchor, such as the only line of a univariate function.
    fn line_key(&self, map: &impl Fn(Element) -> Vec<Element>) -> Key {
        let mut key = self.epoch_key(Role::Line);
        for t in [self.field.zero(), self.field.one()] {
            let point = map(t);
            let point = self.pinned(&point);
            for x in self.original_point(&point).iter() {
                key = key.with(self.field.from_element(x));
            }
        }
        key
    }

    /// `point` with its last coordinate pinned to `fixed_last_variable`.
    fn pinned<'b>(&self, point: &'b [Element]) -> Cow<'b, [Element]> {
        if let Some(anchor) = self.fixed_last_variable {
            let mut p = point.to_vec();
            *p.last_mut().unwrap() = anchor;
            Cow::Owned(p)
        } else {
            Cow::Borrowed(point)
        }
    }

    /// Whether the oracle is probed without transforms, so that the degrees
    /// of its slices are those of the function (see `degree_overflow`).
    pub(super) fn untransformed(&self) -> bool {
        self.monomial_factors.is_none()
            && self.removed_factors.is_empty()
            && self.removed_numerator_factor.is_none()
    }

    /// The value of the transformed oracle at `point`, or `None` where it has
    /// no value. See the transform fields of [`Context`].
    pub(super) fn probe(&mut self, point: &[Element]) -> Result<Option<Element>> {
        let pinned = self.pinned(point);
        let point = pinned.as_ref();
        let Some(mut value) = self.probe_raw(point)? else {
            return Ok(None);
        };
        for (variable, factors) in &self.removed_factors {
            let numerator = factors[0].evaluate(&point[*variable]);
            let denominator = factors[1].evaluate(&point[*variable]);
            if self.field.is_zero(&numerator) || self.field.is_zero(&denominator) {
                return Ok(None);
            }
            arith!(self.field, value *= &denominator, value /= &numerator);
        }
        if let Some(factor) = &self.removed_numerator_factor {
            let divisor = factor.evaluate(point.last().unwrap());
            if self.field.is_zero(&divisor) {
                return Ok(None);
            }
            value = self.field.div(&value, &divisor);
        }
        if let Some(powers) = &self.monomial_factors {
            let f = &self.field;
            for ((x, n), d) in point.iter().zip(&powers[0]).zip(&powers[1]) {
                if n != d && f.is_zero(x) {
                    // A removable zero or pole needs a limit, which a raw
                    // black-box value does not supply. Use another point.
                    return Ok(None);
                }
                if n > d {
                    arith!(f, value /= &(x ^ ((n - d) as u64)));
                } else if d > n {
                    arith!(f, value *= x ^ ((d - n) as u64));
                }
            }
        }
        Ok(Some(value))
    }

    /// `point` in the caller's variable order.
    pub(super) fn original_point<'b>(&self, point: &'b [Element]) -> Cow<'b, [Element]> {
        if let Some(variable) = self.swapped_variable {
            let mut original = point.to_vec();
            original.swap(variable, point.len() - 1);
            Cow::Owned(original)
        } else {
            Cow::Borrowed(point)
        }
    }

    pub(super) fn has_cached_probe(&self, point: &[Element]) -> bool {
        self.cache.contains_key(self.original_point(point).as_ref())
    }

    /// Undo the variable swap of this attempt in a reconstructed function.
    pub(super) fn restore_variable_order(&self, r: Fraction) -> Fraction {
        let Some(variable) = self.swapped_variable else {
            return r;
        };
        let restore = |p: Polynomial| {
            let mut restored = p.zero();
            for term in &p {
                let mut exponents = term.exponents.to_vec();
                exponents.swap(variable, p.nvars() - 1);
                restored.append_monomial(*term.coefficient, &exponents);
            }
            restored
        };
        Fraction {
            numerator: restore(r.numerator),
            denominator: restore(r.denominator),
        }
    }

    /// The raw oracle value at `point`, from the cache when possible. Every
    /// point that is not in the cache is a probe of this output, whether the
    /// session calls the oracle for it or reads it from the store of another
    /// output's call, and is checked against `max_probes` and the
    /// `trial_probe_limit`. The time limit is checked by the session before
    /// each oracle call (see `session::Values::value`).
    pub(super) fn probe_raw(&mut self, point: &[Element]) -> Result<Option<Element>> {
        let point = self.original_point(point);
        if let Some(v) = self.cache.get(point.as_ref()) {
            self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
            self.finite_values += usize::from(v.is_some());
            return Ok(*v);
        }
        if self
            .settings
            .max_probes
            .is_some_and(|max| self.stats.probes >= max)
        {
            return Err(Error::ProbeLimit);
        }
        if self
            .trial_probe_limit
            .is_some_and(|max| self.stats.probes >= max)
        {
            return Err(Error::TrialLimit);
        }
        // The points announced since the last request go with this one.
        // Without lookahead the queue is an empty vector, which costs nothing.
        let mut queue = self
            .ahead
            .as_mut()
            .map(|ahead| mem::take(&mut ahead.queue))
            .unwrap_or_default();
        let v = self.black_box.value(&self.field, &point, &mut queue);
        // The time limit, a panic on another thread, or the failure of a
        // lower output on another lane stops this output before the oracle
        // is called for it, so the point was not consumed; any other answer,
        // errors included, consumed it.
        let consumed = !matches!(v, Err(Error::TimeLimit | Error::Cancelled | Error::Stopped));
        if consumed {
            self.stats.probes = self.stats.probes.saturating_add(1);
        }
        if let Some(ahead) = &mut self.ahead {
            // The session took the queue; keep the allocation.
            ahead.queue = queue;
            if consumed && ahead.announced.remove(point.as_ref()) {
                ahead.speculated.remove(point.as_ref());
                ahead.strands.used(&point);
            }
        }
        let v = v?;
        self.stats.poles += usize::from(v.is_none());
        self.finite_values += usize::from(v.is_some());
        self.cache.insert(point.into_owned(), v);
        Ok(v)
    }

    /// Whether `candidate` agrees with the oracle at `verification_points`
    /// fresh points that are random in the first `active` coordinates and equal
    /// to `fixed` in the others. The random coordinates of check `j` are those
    /// of the point keyed by the epoch, `active` and `j`, so they do not depend
    /// on the probes before the check.
    pub(super) fn verify_active(
        &mut self,
        candidate: &Fraction,
        active: usize,
        fixed: &[Element],
        role: Role,
    ) -> Result<bool> {
        let key = self.epoch_key(role).with(active as u64);
        let check_point = |ctx: &Self, j: usize| {
            let mut point = fixed.to_vec();
            point[..active].copy_from_slice(&ctx.keyed_point(key.with(j as u64))[..active]);
            point
        };
        // Like a check of the output, this reads points until enough of them
        // have values, unless one refutes the candidate first.
        // An additive extension is an optional shortcut within a successful
        // stage. A single mismatch resumes ordinary lifting, so request these
        // checks on demand instead of queuing the rest of a rejected guess.
        let forecast = if role == Role::AdditiveCheck {
            0
        } else {
            self.settings.verification_points
        };
        let mut announced = self.announce_check_points(
            0,
            forecast,
            Hook::VerifyActive,
            Self::announce,
            check_point,
        );
        let mut checked = 0;
        for j in 0..self.verification_samples() {
            let point = check_point(self, j);
            if self.has_cached_probe(&point) {
                continue;
            }
            if let Some(y) = self.probe(&point)? {
                if evaluate(candidate, &point) != Some(y) {
                    return Ok(false);
                }
                checked += 1;
                if checked == self.settings.verification_points {
                    return Ok(true);
                }
            } else if forecast > 0 {
                announced = self.announce_check_points(
                    announced,
                    1,
                    Hook::VerifyActive,
                    Self::announce,
                    check_point,
                );
            }
        }
        Ok(false)
    }

    /// The key of the verification points of the current epoch.
    pub(super) fn verification_key(&self) -> Key {
        self.epoch_key(Role::Verification)
    }

    /// Whether `r` agrees with the raw oracle at `verification_points` fresh
    /// random points of the stream `key`, skipping points already probed
    /// (see [`Self::check_at`]).
    pub(super) fn verify_at(&mut self, r: &Fraction, key: Key) -> Result<bool> {
        Ok(self.check_at(r, key)? == Verdict::Agrees)
    }

    /// Check `r` against the raw oracle at the points of the stream `key`:
    /// point `j` is the point of `key` followed by `j`, for `j` below
    /// [`Self::verification_samples`]. Points already probed are skipped,
    /// and so are points without an oracle value.
    pub(super) fn check_at(&mut self, r: &Fraction, key: Key) -> Result<Verdict> {
        let samples = self.verification_samples();
        // The check reads points until `verification_points` of them have
        // values, unless one refutes `r` first.
        let mut announced = self.announce_checks(key, 0, self.settings.verification_points);
        let mut good = 0;
        for j in 0..samples {
            let point = self.keyed_point(key.with(j as u64));
            if self.has_cached_probe(&point) {
                continue;
            }
            if let Some(v) = self.probe_raw(&point)? {
                if evaluate(r, &point) != Some(v) {
                    return Ok(Verdict::Refuted);
                }
                good += 1;
                if good == self.settings.verification_points {
                    return Ok(Verdict::Agrees);
                }
            } else {
                announced = self.announce_checks(key, announced, 1);
            }
        }
        Ok(Verdict::Undecided)
    }

    /// Whether the function announces points (see [`Announced`]): only then
    /// do the hooks below compute the points that they announce.
    pub(super) fn announcing(&self) -> bool {
        self.ahead.is_some()
    }

    /// The samples that a Thiele interpolation along a line reads at least:
    /// a node and `verification_points` checks, one fewer when its first
    /// sample is known (see [`Self::thiele_seeded`]).
    pub(super) fn min_thiele_samples(&self, seeded: bool) -> u64 {
        (self.settings.verification_points + usize::from(!seeded)) as u64
    }

    /// Announce that the function will ask for the raw value at `point`, in
    /// the variable order of this attempt and pinned like a [`Self::probe`].
    /// `hook` is the step that announces it.
    pub(super) fn announce(&mut self, point: &[Element], priority: Priority, hook: Hook) {
        if self.announcing() {
            let point = self.pinned(point);
            self.announce_raw(&point, priority, hook);
        }
    }

    /// Announce that the function will ask for the raw value at `point`, in
    /// the variable order of this attempt, like a [`Self::probe_raw`]. Points
    /// that the function has used or announced already are skipped, except
    /// that a point announced as speculative is announced again when it
    /// becomes certain, so that it moves ahead of the speculative points and
    /// is evaluated before the phase ends. A point that would take the
    /// function's points beyond its probe limits is skipped as well: the
    /// probes, the points announced and not used, speculative ones included,
    /// and those of earlier phases.
    pub(super) fn announce_raw(&mut self, point: &[Element], priority: Priority, hook: Hook) {
        let point = self.original_point(point);
        let Some(ahead) = &mut self.ahead else {
            return;
        };
        if (priority == Priority::Speculative && ahead.width == 0)
            || self.cache.contains_key(point.as_ref())
        {
            return;
        }
        if ahead.announced.contains(point.as_ref()) {
            if priority == Priority::Certain && ahead.speculated.remove(point.as_ref()) {
                ahead.strands.announced(&point, hook);
                ahead.queue.push(Announced {
                    point: point.into(),
                    priority,
                });
            }
            return;
        }
        let outstanding = self.stats.probes.saturating_add(ahead.announced.len());
        if self
            .settings
            .max_probes
            .is_some_and(|max| outstanding.saturating_add(self.unused_before) >= max)
            || self.trial_probe_limit.is_some_and(|max| outstanding >= max)
        {
            return;
        }
        let point: Box<[Element]> = point.into();
        if priority == Priority::Speculative {
            // A speculative point may well stay unused, which is no error of
            // the hook (see `Strands`).
            ahead.speculated.insert(point.clone());
        } else {
            ahead.strands.announced(&point, hook);
        }
        ahead.announced.insert(point.clone());
        ahead.queue.push(Announced { point, priority });
    }

    /// The end of the samples that a step announces when it has read `read`
    /// samples of a sequence of at most `limit` and will certainly read those
    /// before `certain`: with [`Lookahead::Speculative`], as many more as it
    /// has read, plus one, and at most the speculation width (`cores`) more,
    /// so that a step of unknown length keeps the cores busy while wasting at
    /// most about as many points as it reads; otherwise `certain`. A short
    /// step speculates little, and a long one a fixed number of points.
    pub(super) fn speculative_end(&self, read: u64, certain: u64, limit: u64) -> u64 {
        let width = self.ahead.as_ref().map_or(0, |ahead| ahead.width);
        let ahead = read.saturating_add(1).min(width);
        certain.max(read.saturating_add(ahead).min(limit))
    }

    /// Announce the points `from..` of the stream `key` of a check (see
    /// [`Self::check_at`]) until `count` of them that the function has not
    /// used are announced. Returns the next point.
    fn announce_checks(&mut self, key: Key, from: usize, count: usize) -> usize {
        self.announce_check_points(from, count, Hook::Check, Self::announce_raw, |ctx, j| {
            ctx.keyed_point(key.with(j as u64))
        })
    }

    /// Announce the points `point(j)` of a check with `announce`, for `j`
    /// from `from`, until `count` of them that the function has not used are
    /// announced or the check runs out of points (see
    /// [`Self::verification_samples`]). A check skips the points that the
    /// function has used and reads the others in order until enough of them
    /// have values, so it reads at least these. Returns the next `j`.
    pub(super) fn announce_check_points(
        &mut self,
        from: usize,
        count: usize,
        hook: Hook,
        announce: fn(&mut Self, &[Element], Priority, Hook),
        point: impl Fn(&Self, usize) -> Vec<Element>,
    ) -> usize {
        if !self.announcing() {
            return from;
        }
        let end = self.verification_samples();
        let mut next = from;
        let mut announced = 0;
        while announced < count && next < end {
            let point = point(self, next);
            next += 1;
            if !self.has_cached_probe(&point) {
                announce(self, &point, Priority::Certain, hook);
                announced += 1;
            }
        }
        self.flush();
        next
    }

    /// Announce the samples `from..to` of `line` as points the function will
    /// ask for, and return `to`. `hook` is the step that announces them.
    pub(super) fn announce_line<M: Fn(Element) -> Vec<Element>>(
        &mut self,
        line: &LineSamples<M>,
        from: u64,
        to: u64,
        hook: Hook,
    ) -> u64 {
        self.announce_line_as(line, from, to, Priority::Certain, hook)
    }

    /// Whether the function announces [`Priority::Speculative`] points (see
    /// [`Lookahead::Speculative`]).
    pub(super) fn speculating(&self) -> bool {
        self.ahead.as_ref().is_some_and(|ahead| ahead.width > 0)
    }

    /// Announce the first samples of the Thiele interpolations along the
    /// lines `maps`, which a later step of the function may read, as
    /// [`Priority::Speculative`], so that each starts with its first round of
    /// samples evaluated while earlier steps run: those that it reads at
    /// least and one more, at most the speculation width. More would be
    /// wasted on short slices, and once an interpolation runs it speculates
    /// itself. `hook` is the step that announces them.
    pub(super) fn hoist_lines<M: Fn(Element) -> Vec<Element>>(
        &mut self,
        maps: impl IntoIterator<Item = M>,
        hook: Hook,
    ) {
        let width = self.ahead.as_ref().map_or(0, |ahead| ahead.width);
        let first = width.min(self.min_thiele_samples(true) + 1);
        if first == 0 {
            return;
        }
        for map in maps {
            let line = LineSamples::new(self, map);
            self.announce_line_as(&line, 0, first, Priority::Speculative, hook);
        }
    }

    /// Announce the samples `from..to` of `line` with `priority`, and return
    /// `to`. `hook` is the step that announces them.
    pub(super) fn announce_line_as<M: Fn(Element) -> Vec<Element>>(
        &mut self,
        line: &LineSamples<M>,
        from: u64,
        to: u64,
        priority: Priority,
        hook: Hook,
    ) -> u64 {
        if self.announcing() {
            for index in from..to {
                self.announce(&line.point_at(index), priority, hook);
            }
            self.flush();
        }
        to
    }

    /// Hand the points announced so far to the session now (see
    /// `session::Values::post`): otherwise they would wait for the next
    /// request that the cache cannot answer, which may come only after much
    /// computation, and the threads that evaluate them would idle meanwhile.
    /// A batched oracle evaluates them with that request all the same, so the
    /// batches do not change.
    pub(super) fn flush(&mut self) {
        if let Some(ahead) = &mut self.ahead
            && !ahead.queue.is_empty()
        {
            let mut queue = mem::take(&mut ahead.queue);
            self.black_box.post(&self.field, &mut queue);
            if let Some(ahead) = &mut self.ahead {
                ahead.queue = queue;
            }
        }
    }

    /// Announce the sample of `line` after the samples `..announced`, unless
    /// it is sample `reads` or later, and return the new end. A step that
    /// read a sample without a use for it (a repeated point, a pole) reads
    /// one more than it announced.
    pub(super) fn announce_one_more<M: Fn(Element) -> Vec<Element>>(
        &mut self,
        line: &LineSamples<M>,
        announced: u64,
        reads: u64,
        hook: Hook,
    ) -> u64 {
        self.announce_line(line, announced, (announced + 1).min(reads), hook)
    }

    /// Forget the points announced and not handed to the session yet, at the
    /// start of an attempt: they belonged to the work of a failed one.
    pub(super) fn drop_queue(&mut self) {
        if let Some(ahead) = &mut self.ahead {
            for Announced { point, priority } in ahead.queue.drain(..) {
                ahead.announced.remove(&point);
                ahead.speculated.remove(&point);
                if priority == Priority::Certain {
                    ahead.strands.abandon(&point);
                }
            }
        }
    }
}

/// The samples along one line `t -> map(t)`, read in order from the stream of
/// the line (see [`Context::line_key`]). The key and the points both come from
/// `map`, so they always describe the same line, and the position in the
/// stream is kept, so that a check of the line can continue at samples that
/// its interpolation did not read.
///
/// With [`Reconstructor::ben_or_tiwari_lines`], sample `i` is
/// `start * ratio^i` instead, with `start` and `ratio` the first two elements
/// of the stream, so that the samples of every line form a geometric
/// sequence (see [`super::ben_or_tiwari::LineRace`]).
pub(super) struct LineSamples<M> {
    map: M,
    key: Key,
    field: Zp64,
    /// The number of samples read so far.
    read: u64,
    /// The `start` and `ratio` of geometric samples, and the next sample.
    geometric: Option<(Element, Element, Element)>,
}

impl<M: Fn(Element) -> Vec<Element>> LineSamples<M> {
    /// The samples of the line `t -> map(t)` in the current epoch of `ctx`,
    /// from the first one.
    pub(super) fn new(ctx: &Context<'_>, map: M) -> Self {
        let key = ctx.line_key(&map);
        let geometric = ctx.settings.ben_or_tiwari_lines.then(|| {
            let start = keyed_nonzero(&ctx.field, key, 0);
            (start, keyed_nonzero(&ctx.field, key, 1), start)
        });
        Self {
            key,
            map,
            field: ctx.field.clone(),
            read: 0,
            geometric,
        }
    }

    /// The next sample `t`: a uniformly random nonzero field element, or the
    /// next element of the geometric sequence.
    pub(super) fn next_t(&mut self) -> Element {
        let t = if let Some((_, ratio, next)) = &mut self.geometric {
            let t = *next;
            self.field.mul_assign(next, &*ratio);
            t
        } else {
            keyed_nonzero(&self.field, self.key, self.read)
        };
        self.read += 1;
        t
    }

    /// The `start` and `ratio` of the samples `start * ratio^i`, when they
    /// form a geometric sequence.
    pub(super) fn geometric(&self) -> Option<(Element, Element)> {
        self.geometric.map(|(start, ratio, _)| (start, ratio))
    }

    /// The point of the line at `t`.
    pub(super) fn point(&self, t: Element) -> Vec<Element> {
        (self.map)(t)
    }

    /// The number of samples read so far: the position of the next one.
    pub(super) fn position(&self) -> u64 {
        self.read
    }

    /// The point of sample `index` of the stream, read or not: what
    /// [`Self::next_t`] gives at that position, so that the samples a step
    /// will read can be named before it reads them.
    pub(super) fn point_at(&self, index: u64) -> Vec<Element> {
        self.point(if let Some((start, ratio, _)) = &self.geometric {
            arith!(self.field, start * &(ratio ^ index))
        } else {
            keyed_nonzero(&self.field, self.key, index)
        })
    }
}

/// The outcome of [`Context::check_at`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// The candidate agrees with the oracle at `verification_points` points.
    Agrees,
    /// The oracle has a value at a point where the candidate differs from it
    /// or has a pole.
    Refuted,
    /// The points ran out before enough oracle values were found.
    Undecided,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        domains::{
            finite_field::{SMOOTH_PRIMES, ToFiniteField},
            rational_polynomial::FromNumeratorAndDenominator,
        },
        prelude::*,
    };
    use std::{collections::HashSet, result::Result, time::Duration};

    #[test]
    fn lane_evaluation_preserves_order_and_isolates_poles() {
        let field = Zp64::new(101);
        // A pole in the first group and one in the short final group.
        let residues: Vec<_> = (0..11).flat_map(|i| [i + 1, i % 9]).collect();
        let points: Vec<_> = residues.iter().map(|&x| field.to_element(x)).collect();
        let batch = Batch {
            field: &field,
            variables: 2,
            points: &points,
            residues: &residues,
            priorities: &[Priority::Certain; 11],
            blocking: 0,
            required: 11,
        };
        let expected: Vec<_> = batch
            .points()
            .map(|p| field.try_div(&p[0], &p[1]))
            .collect();
        assert_eq!(
            batch.evaluate_lanes::<4>(|r, p| r.try_div(&p[0], &p[1])),
            expected
        );
        assert_eq!(
            batch.evaluate_lanes::<8>(|r, p| r.try_div(&p[0], &p[1])),
            expected
        );
        let mut calls = 0;
        let sums = batch.evaluate_lanes::<8>(|r, p| {
            calls += 1;
            Some(r.add(&p[0], &p[1]))
        });
        assert_eq!(calls, 2);
        assert!(
            sums.into_iter()
                .eq(batch.points().map(|p| Some(field.add(&p[0], &p[1]))))
        );
    }

    /// `reconstructor` with a batched oracle that answers every point with
    /// the value of `num / den` modulo the prime of the batch.
    fn in_batches<T: ReconstructionOutput>(
        mut reconstructor: Reconstructor<T>,
        num: &MultivariatePolynomial<IntegerRing, u16>,
        den: &MultivariatePolynomial<IntegerRing, u16>,
    ) -> (Result<T, ReconstructionError>, ReconstructionStats) {
        reconstructor = reconstructor.max_time(Duration::from_secs(60));
        let result = reconstructor.reconstruct(BlackBox::batched(|batch| {
            let field = batch.field();
            let image = |p: &MultivariatePolynomial<IntegerRing, u16>| {
                p.map_coeff(|c| c.to_finite_field(field), field.clone())
            };
            let f = Fraction::from_num_den(image(num), image(den), field, false);
            batch.points().map(|p| evaluate(&f, p)).collect::<Vec<_>>()
        }));
        (result, reconstructor.stats().clone())
    }

    /// Every hook announces as certain only points that the work which
    /// succeeds then reads, on every path that announces: the methods over a
    /// prime field, the factored path of `Automatic` and the reuse of the
    /// support over Q.
    #[test]
    fn every_hook_announces_only_points_that_successful_work_reads() {
        let _ = take_stranded();
        let (prime, _, _) = SMOOTH_PRIMES.iter().find(|(p, _, _)| *p > 1 << 61).unwrap();
        let field = Zp64::new(*prime);
        let xyz = symbol!("x", "y", "z");
        let int = |e: &str| parse!(e).to_polynomial::<_, u16>(&Z, xyz);
        let modp = |e: &str| parse!(e).to_polynomial::<_, u16>(&field, xyz);

        let (n, d) = ("x^3*y+3*y*z-1", "(x+y+1)^2*(x*z+5)");
        let expected = Fraction::from_num_den(modp(n), modp(d), &field, true);
        for method in [
            ReconstructionMethod::Automatic,
            ReconstructionMethod::HuMonagan,
            ReconstructionMethod::CuytLee,
            ReconstructionMethod::CuytLeePruned,
            ReconstructionMethod::BalancedZippel,
            ReconstructionMethod::BalancedZippelSeparated,
        ] {
            let reconstructor = Reconstructor::<Fraction>::new(&field, xyz).method(method);
            let (result, _) = in_batches(reconstructor, &int(n), &int(d));
            assert_eq!(result, Ok(expected.clone()), "{method:?}");
        }
        let p = "x^20*y+3*z^7+x*y*z";
        let reconstructor = Reconstructor::<Polynomial>::new(&field, xyz)
            .method(ReconstructionMethod::PolynomialBma);
        let (result, _) = in_batches(reconstructor, &int(p), &int("1"));
        assert_eq!(result, Ok(modp(p)));
        // Two slices along `z` share the factor `z^2+z+7`, which `Automatic`
        // divides out of the oracle before balanced Zippel.
        let (n, d) = ("x^2*y+y*z+3", "(z^2+z+7)*(x+2*y+z+1)");
        let reconstructor = Reconstructor::<Fraction>::new(&field, xyz);
        let (result, _) = in_batches(reconstructor, &int(n), &int(d));
        let expected = Fraction::from_num_den(modp(n), modp(d), &field, true);
        assert_eq!(result, Ok(expected));
        // Over Q, the images after the first reuse the support.
        let xy = symbol!("x", "y");
        let f = parse!("(123456789012345678901/7*x^3+y)/((x+y+3)*(2*x-5))")
            .to_rational_polynomial::<_, _, u16>(&Q, &Z, xy);
        let reconstructor = Reconstructor::<RationalPolynomial<IntegerRing, u16>>::new(&Z, xy);
        let (result, stats) = in_batches(reconstructor, &f.numerator, &f.denominator);
        assert_eq!(result, Ok(f));
        assert!(stats.support_reuses >= 1, "{stats:?}");

        let counts = take_stranded();
        for (hook, _, in_success, _) in &counts {
            assert_eq!(*in_success, 0, "{hook}: {counts:?}");
        }
        // Release builds do not count. The hooks of the samples of one row or
        // line come after those that announce the whole step, which have named
        // the same points already.
        if cfg!(debug_assertions) {
            let announcing: HashSet<_> = counts
                .iter()
                .filter(|(_, announced, _, _)| *announced > 0)
                .map(|(hook, _, _, _)| *hook)
                .collect();
            for hook in Hook::ALL {
                let name = hook.name();
                let follows = matches!(hook, Hook::DegreeRow | Hook::SparseRow | Hook::LineSolve);
                assert!(follows || announcing.contains(name), "{name}: {counts:?}");
            }
        }
    }

    /// The same with the Ben-Or–Tiwari race on, on sparse functions whose
    /// univariate steps it finishes early.
    #[test]
    fn the_ben_or_tiwari_race_announces_only_points_that_successful_work_reads() {
        let _ = take_stranded();
        let (prime, _, _) = SMOOTH_PRIMES.iter().find(|(p, _, _)| *p > 1 << 61).unwrap();
        let field = Zp64::new(*prime);
        let xyz = symbol!("x", "y", "z");
        let int = |e: &str| parse!(e).to_polynomial::<_, u16>(&Z, xyz);
        let modp = |e: &str| parse!(e).to_polynomial::<_, u16>(&field, xyz);
        let mut wins = 0;
        for (n, d) in [
            ("x*y^30+2*y^3*z^27+5*z^31+x^2", "1"),
            ("x^25*y+4*z^20+1", "x*y+z+3"),
        ] {
            let expected = Fraction::from_num_den(modp(n), modp(d), &field, true);
            for method in [
                ReconstructionMethod::Automatic,
                ReconstructionMethod::HuMonagan,
                ReconstructionMethod::CuytLee,
                ReconstructionMethod::CuytLeePruned,
                ReconstructionMethod::BalancedZippel,
            ] {
                let reconstructor = Reconstructor::<Fraction>::new(&field, xyz)
                    .method(method)
                    .ben_or_tiwari_race(true)
                    .ben_or_tiwari_lines(true);
                let (result, stats) = in_batches(reconstructor, &int(n), &int(d));
                assert_eq!(result, Ok(expected.clone()), "{method:?}");
                wins += stats.ben_or_tiwari_interpolations;
            }
        }
        assert!(wins > 0);
        let counts = take_stranded();
        for (hook, _, in_success, _) in &counts {
            assert_eq!(*in_success, 0, "{hook}: {counts:?}");
        }
    }
}

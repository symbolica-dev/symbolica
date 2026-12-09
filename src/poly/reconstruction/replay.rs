//! The replay of recorded answers of the black box (see
//! [`Reconstructor::replay`]).
//!
//! The samples of a replay are kept as [`Samples`], built once by the setter:
//! by prime, the samples at points, keyed by their residues, and whether the
//! whole prime is unusable. A sample that the setter rejects, such as a value
//! that is not below its prime, is kept as the message of the
//! `InvalidSettings` error with which every call then fails before the oracle
//! is called; so is a sample that does not fit the call, such as a point with
//! another number of coordinates (see [`Replay::check`]).
//!
//! Each call has its own [`Replay`], which marks the samples that it used.
//! The sessions ask it before they would call the oracle, at the one place
//! where each of them does: [`SingleOracle`](super::session::SingleOracle)
//! and [`MultipleOracle`](super::session::MultipleOracle) at each request,
//! the [`Store`](super::store::Store) of the batched oracle and of the pool of
//! threads when a point enters it, requested or announced, and the window of
//! numbers (`prime_window.rs`) when a prime is handed over. A point with a
//! sample is answered at once, as though the oracle had been called there:
//! it counts in the log as a call, and as `replayed`. So the outputs read the
//! same values at the same points, and the reconstruction makes the same
//! requests, as without a replay, and only the black box sees fewer calls.
//! In particular, a [`BlackBox::with_state`] black box sets up a prime only
//! when it evaluates a point there, so not at a prime whose points all come
//! from the replay.
//!
//! A sample can only be used while the call evaluates points at its prime,
//! and the drivers of Q and of numbers never come back to a prime. So when
//! such a driver leaves a prime, after its phase there has ended, it closes
//! the prime ([`Replay::close`]): the samples there that the call did not
//! use stay unused, and are counted at once. The reports of the progress
//! callback read that count as `unused_replay_samples` (see
//! `progress.rs`), so that a callback sees a record of another call after
//! one prime, rather than when the call returns, which counts every unused
//! sample, at the primes that the call reached or not. A call over a prime
//! field has one prime, which no driver closes.
use super::session::NO_VALUE;
use super::store::Answer;
use super::*;
use crate::domains::finite_field::FiniteFieldCore;
use std::{
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

/// What a [`ReplaySample`] recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Recorded {
    /// No value at the point: `None` of a function, or `None` instead of the
    /// value vector of several.
    NoValue,
    /// The value of the only function of [`Reconstructor::reconstruct`].
    Value(u64),
    /// The values of the functions of
    /// [`Reconstructor::reconstruct_multiple`], `None` where one has none.
    Values(Box<[Option<u64>]>),
    /// The prime is unusable at every point without a sample of its own.
    UnusablePrime,
}

/// The answer of a sample at a point, with residues below its prime.
#[derive(Debug, PartialEq, Eq)]
enum Stored {
    NoValue,
    Value(u64),
    /// One value per function, [`NO_VALUE`] where one has none.
    Values(Box<[u64]>),
}

/// The samples of one prime.
#[derive(Debug, Default)]
struct PrimeSamples {
    /// The index of the sample that declares the prime unusable, if any,
    /// which answers the points without a sample of their own.
    unusable: Option<usize>,
    /// The samples at points, keyed by the residues of the point, with
    /// their index.
    points: HashMap<Box<[u64]>, (usize, Stored)>,
}

impl PrimeSamples {
    /// The indices of the samples of the prime.
    fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.unusable
            .into_iter()
            .chain(self.points.values().map(|&(index, _)| index))
    }
}

/// The samples of [`Reconstructor::replay`], by prime, or why they cannot be
/// used.
struct Samples {
    primes: HashMap<u64, PrimeSamples>,
    /// The number of distinct samples, which index them.
    len: usize,
    /// The number of coordinates of the samples at points, if any.
    coordinates: Option<usize>,
    /// A sample holds the value of one function.
    single: bool,
    /// The length of the value vectors of the samples that hold one.
    outputs: Option<usize>,
    /// The message of the `InvalidSettings` error of every call: a sample
    /// that cannot be right whatever the call.
    error: Option<String>,
}

impl fmt::Debug for Samples {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Samples")
            .field("len", &self.len)
            .field("primes", &self.primes.len())
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl Samples {
    /// The samples `samples`, with duplicates merged.
    fn new(samples: impl IntoIterator<Item = ReplaySample>) -> Self {
        let mut built = Self {
            primes: HashMap::new(),
            len: 0,
            coordinates: None,
            single: false,
            outputs: None,
            error: None,
        };
        for (index, sample) in samples.into_iter().enumerate() {
            if let Err(message) = built.add(sample) {
                built.error = Some(format!("replay sample {index}: {message}"));
                break;
            }
        }
        built
    }

    /// Add `sample`, or say why it is invalid.
    fn add(&mut self, sample: ReplaySample) -> std::result::Result<(), String> {
        let ReplaySample {
            prime,
            point,
            value,
        } = sample;
        let below = |residue: u64| residue < prime;
        if let Some(&coordinate) = point.iter().find(|&&c| !below(c)) {
            return Err(format!(
                "the coordinate {coordinate} is not below the prime {prime}"
            ));
        }
        let stored = match value {
            Recorded::UnusablePrime => {
                let samples = self.primes.entry(prime).or_default();
                if samples.unusable.is_none() {
                    samples.unusable = Some(self.len);
                    self.len += 1;
                }
                return Ok(());
            }
            Recorded::NoValue => Stored::NoValue,
            Recorded::Value(value) => {
                if !below(value) {
                    return Err(format!("the value {value} is not below the prime {prime}"));
                }
                self.single = true;
                Stored::Value(value)
            }
            Recorded::Values(values) => {
                if values.is_empty() {
                    return Err("a value vector with no values".to_owned());
                }
                if let Some(&value) = values.iter().flatten().find(|&&v| !below(v)) {
                    return Err(format!("the value {value} is not below the prime {prime}"));
                }
                match self.outputs {
                    Some(outputs) if outputs != values.len() => {
                        return Err(format!(
                            "{} values, where other samples have {outputs}",
                            values.len()
                        ));
                    }
                    _ => self.outputs = Some(values.len()),
                }
                Stored::Values(values.iter().map(|v| v.unwrap_or(NO_VALUE)).collect())
            }
        };
        match self.coordinates {
            Some(coordinates) if coordinates != point.len() => {
                return Err(format!(
                    "a point of {} coordinates, where other samples have {coordinates}",
                    point.len()
                ));
            }
            _ => self.coordinates = Some(point.len()),
        }
        let samples = self.primes.entry(prime).or_default();
        match samples.points.get(&point) {
            Some((_, earlier)) if *earlier == stored => {}
            Some(_) => {
                return Err(format!(
                    "another sample at the same point modulo {prime} has another value"
                ));
            }
            None => {
                samples.points.insert(point, (self.len, stored));
                self.len += 1;
            }
        }
        Ok(())
    }
}

/// The replay of one call: its samples, and which of them it used.
pub(super) struct Replay {
    samples: Arc<Samples>,
    used: Box<[AtomicBool]>,
    /// The primes that the call has left for good (see [`Self::close`]).
    closed: Mutex<HashSet<u64>>,
    /// The samples at the primes of `closed` that the call did not use.
    closed_unused: AtomicUsize,
}

impl fmt::Debug for Replay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Replay")
            .field("samples", &self.samples)
            .finish_non_exhaustive()
    }
}

impl Replay {
    /// The replay of `samples`, with duplicates merged, or `None` when there
    /// are none.
    pub(super) fn new(samples: impl IntoIterator<Item = ReplaySample>) -> Option<Self> {
        let samples = Samples::new(samples);
        (samples.len > 0 || samples.error.is_some()).then(|| Self::of(Arc::new(samples)))
    }

    /// The replay of `samples`, with no sample used yet.
    fn of(samples: Arc<Samples>) -> Self {
        let used = (0..samples.len).map(|_| AtomicBool::new(false)).collect();
        Self {
            samples,
            used,
            closed: Mutex::default(),
            closed_unused: AtomicUsize::new(0),
        }
    }

    /// The replay of the same samples for a call that starts now, with no
    /// sample used yet.
    pub(super) fn restart(&self) -> Self {
        Self::of(self.samples.clone())
    }

    /// Fail with [`Error::InvalidSettings`] when the samples are invalid, or
    /// do not fit a call whose oracle receives points of `coordinates`
    /// coordinates and returns value vectors (`multiple`) or single values.
    pub(super) fn check(&self, coordinates: usize, multiple: bool) -> Result<()> {
        let samples = &*self.samples;
        let message = if let Some(error) = &samples.error {
            error.clone()
        } else if samples.coordinates.is_some_and(|c| c != coordinates) {
            format!(
                "the replay has points of {} coordinates, but the black box receives {coordinates}",
                samples.coordinates.unwrap_or_default()
            )
        } else if multiple && samples.single {
            "the replay has single values (`ReplaySample::value`), but `reconstruct_multiple` \
             takes value vectors (`ReplaySample::values`)"
                .to_owned()
        } else if !multiple && samples.outputs.is_some() {
            "the replay has value vectors (`ReplaySample::values`), but `reconstruct` takes \
             single values (`ReplaySample::value`)"
                .to_owned()
        } else {
            return Ok(());
        };
        Err(Error::InvalidSettings(message))
    }

    /// Mark sample `index` as used.
    fn use_sample(&self, index: usize) {
        self.used[index].store(true, Ordering::Relaxed);
    }

    /// The recorded answer at `point` modulo the prime of `field`, if the
    /// replay has one, now marked as used: [`Answer::Value`] for a single
    /// value and [`Answer::Row`] for a value vector, as the oracle's answer
    /// would be stored.
    ///
    /// The sample at the point comes first, and a sample of an unusable
    /// prime answers only the points without one: a black box may give
    /// values at some points of a prime before it declares the prime
    /// unusable, and a replay of that record has to give the same values
    /// there, so that it evaluates the same points.
    pub(super) fn answer(&self, field: &Zp64, point: &[Element]) -> Option<Answer> {
        let samples = self.samples.primes.get(&field.get_prime())?;
        let residues: Vec<u64> = point.iter().map(|c| field.from_element(c)).collect();
        let Some((index, stored)) = samples.points.get(residues.as_slice()) else {
            let index = samples.unusable?;
            self.use_sample(index);
            return Some(Answer::UnusablePrime);
        };
        self.use_sample(*index);
        Some(match stored {
            Stored::NoValue => Answer::NoValue,
            Stored::Value(value) => Answer::Value(field.to_element(*value)),
            Stored::Values(values) => Answer::Row(
                values
                    .iter()
                    .map(|&value| {
                        if value == NO_VALUE {
                            NO_VALUE
                        } else {
                            *field.to_element(value).inner()
                        }
                    })
                    .collect(),
            ),
        })
    }

    /// The call has left `prime` for good: it evaluates no more points
    /// there, so the samples of the prime that it has not used are counted
    /// in [`Self::closed_unused`]. A prime is counted once, however often it
    /// is closed.
    pub(super) fn close(&self, prime: u64) {
        let Some(samples) = self.samples.primes.get(&prime) else {
            return;
        };
        if !self
            .closed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(prime)
        {
            return;
        }
        let unused = samples
            .indices()
            .filter(|&index| !self.used[index].load(Ordering::Relaxed))
            .count();
        self.closed_unused.fetch_add(unused, Ordering::Relaxed);
    }

    /// The number of distinct samples at the primes that the call has left
    /// (see [`Self::close`]) that it did not use: at most [`Self::unused`],
    /// and final, since the call does not come back to those primes.
    pub(super) fn closed_unused(&self) -> usize {
        self.closed_unused.load(Ordering::Relaxed)
    }

    /// The number of distinct samples that the call has not used.
    pub(super) fn unused(&self) -> usize {
        self.used
            .iter()
            .filter(|used| !used.load(Ordering::Relaxed))
            .count()
    }
}

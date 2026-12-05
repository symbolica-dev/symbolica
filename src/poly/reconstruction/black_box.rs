//! The black boxes with a state per prime of [`BlackBox::with_state`]: the
//! states of one call, each set up once, and the implementations of
//! [`OracleOutput`] and [`OracleValues`] for [`StatePoints`] and
//! [`StateBatches`], which run the call on the paths of a plain per-point
//! oracle and of a batched one. Also the sealed traits that join the forms
//! of the setup and of the black box.
//!
//! A state is set up lazily, when the first point of its prime is evaluated,
//! on the thread that evaluates it and under the lock of the states, so the
//! threads that need it meanwhile wait, and no point of that prime is
//! evaluated before the setup has returned. The oracle is called for one
//! prime at a time, and on several threads it sees a point of the next prime
//! only after every call at the previous one has returned (see
//! `parallel.rs`). So one slot suffices: when the first point of the next
//! prime arrives, no call holds the state of the previous prime any more,
//! and dropping it there before the next setup leaves at most one state
//! alive. The states belong to the call, so none outlives it. A [`Rational`]
//! number, whose plain closure is evaluated at several primes at once on
//! several threads (see `prime_window.rs`), runs a black box with a state on
//! the calling thread, one prime at a time, to keep it so.
//!
//! A prime whose setup returned `None` or an error is answered at every
//! point as the plain closure that runs the setup at each point would answer
//! it, with `UnusablePrime` or an error, without calling the black box, so
//! the session sees the same answers. The error of a setup is one value,
//! while every point of the prime must fail: the points fail with
//! [`Failure::Setup`], and the call replaces the one that it reports by the
//! error that the states keep.
use super::sealed::{PointForm, PointOutput, PointValues, SetupValue, StateOutput};
use super::*;
use std::sync::MutexGuard;

/// The setup and the black box of [`WithState`], which the clones of its
/// closure share. Each call takes its own clone of a per-point black box,
/// and calls a batch black box under the lock.
pub(super) struct Parts<Setup, Eval> {
    setup: Mutex<Setup>,
    eval: Mutex<Eval>,
}

impl<Setup, Eval> Parts<Setup, Eval> {
    pub(super) fn new(setup: Setup, eval: Eval) -> Self {
        Self {
            setup: Mutex::new(setup),
            eval: Mutex::new(eval),
        }
    }
}

/// Lock `mutex`, also when a panic poisoned it: the setup and the black box
/// are the caller's, who sees the panic, and a state left by a panicking
/// setup is marked as such (see [`Prepared::Pending`]).
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the setup made of the current prime.
enum Prepared<S> {
    /// The setup runs, under the lock of the states, or it panicked. A
    /// thread that finds a panicked setup fails its point; the panic is
    /// raised on the calling thread before that failure is reported.
    Pending,
    /// The state, which the calls at this prime share.
    Ready(Arc<S>),
    /// The setup returned `None`: the prime cannot be used.
    Unusable,
    /// The setup failed; the states keep its error.
    Failed,
}

impl<S> Clone for Prepared<S> {
    fn clone(&self) -> Self {
        match self {
            Self::Pending => Self::Pending,
            Self::Ready(state) => Self::Ready(state.clone()),
            Self::Unusable => Self::Unusable,
            Self::Failed => Self::Failed,
        }
    }
}

/// The error at a point of a black box with a state.
enum Failure<E> {
    /// The black box returned `Err`.
    Oracle(E),
    /// The setup of the prime failed (or panicked): its error is in
    /// [`States::error`].
    Setup,
}

/// The states of one call: the state of the current prime, and the error of
/// a setup that failed.
struct States<'a, Setup, S, E> {
    setup: &'a Mutex<Setup>,
    /// The current prime, zero before the first, and its state.
    current: Mutex<(u64, Prepared<S>)>,
    /// The error of the setup of the latest prime that failed. Once a point
    /// fails with it, the session ends at that prime, so the error that the
    /// call reports is this one.
    error: Mutex<Option<E>>,
}

impl<'a, Setup, S, E> States<'a, Setup, S, E> {
    fn new(setup: &'a Mutex<Setup>) -> Self {
        Self {
            setup,
            current: Mutex::new((0, Prepared::Pending)),
            error: Mutex::new(None),
        }
    }

    /// What the setup made of the prime of `field`, running it first if the
    /// prime is new.
    fn prepare<T, O>(&self, field: &Zp64) -> Prepared<S>
    where
        Setup: FnMut(&Zp64) -> T,
        T: SetupValue<State = S>,
        O: StateOutput<T, Error = E>,
    {
        let prime = field.get_prime();
        let mut current = lock(&self.current);
        if current.0 != prime {
            // Every call at the previous prime has returned, so this drops
            // its state before the setup of the next one allocates.
            *current = (prime, Prepared::Pending);
            let outcome = (lock(self.setup))(field).into_state();
            current.1 = match outcome {
                Ok(Some(state)) => Prepared::Ready(Arc::new(state)),
                Ok(None) => Prepared::Unusable,
                Err(error) => {
                    *lock(&self.error) = Some(O::setup_error(error));
                    Prepared::Failed
                }
            };
        }
        current.1.clone()
    }

    /// The value at `point` modulo the prime of `field`, from `eval` with the
    /// state of the prime.
    fn evaluate<T, O, Eval>(
        &self,
        eval: &mut Eval,
        field: &Zp64,
        point: &[Element],
    ) -> std::result::Result<OracleValue<O::Value>, Failure<E>>
    where
        Setup: FnMut(&Zp64) -> T,
        T: SetupValue<State = S>,
        O: StateOutput<T, Error = E>,
        Eval: FnMut(&S, &Zp64, &[Element]) -> O,
    {
        match self.prepare::<T, O>(field) {
            Prepared::Ready(state) => eval(&state, field, point)
                .into_joined()
                .map_err(Failure::Oracle),
            Prepared::Unusable => Ok(OracleValue::UnusablePrime),
            Prepared::Failed | Prepared::Pending => Err(Failure::Setup),
        }
    }

    /// The values at the points of `batch`, from `eval` with the state of
    /// the prime of the batch: one per point, also at a prime without a
    /// state, as the plain closure would answer.
    fn evaluate_batch<T, O, Eval>(
        &self,
        eval: &mut Eval,
        batch: &Batch<'_>,
    ) -> Vec<std::result::Result<OracleValue<O::Value>, Failure<E>>>
    where
        Setup: FnMut(&Zp64) -> T,
        T: SetupValue<State = S>,
        O: StateOutput<T, Error = E>,
        Eval: FnMut(&S, &Batch<'_>) -> Vec<O>,
    {
        match self.prepare::<T, O>(batch.field()) {
            Prepared::Ready(state) => eval(&state, batch)
                .into_iter()
                .map(|value| value.into_joined().map_err(Failure::Oracle))
                .collect(),
            Prepared::Unusable => (0..batch.len())
                .map(|_| Ok(OracleValue::UnusablePrime))
                .collect(),
            Prepared::Failed | Prepared::Pending => {
                (0..batch.len()).map(|_| Err(Failure::Setup)).collect()
            }
        }
    }

    /// The public error of the call, with the error of a failed setup in
    /// place of [`Failure::Setup`].
    fn lift(&self, error: ReconstructionError<Failure<E>>) -> ReconstructionError<E> {
        error.map_oracle(|failure| match failure {
            Failure::Oracle(error) => error,
            Failure::Setup => lock(&self.error)
                .take()
                .expect("a failed setup keeps its error, and a panicked one is raised first"),
        })
    }
}

/// The parts of the value of the closure of [`WithState`], which ignores
/// its arguments.
fn take<M, F: FnMut(&Zp64, &[Element]) -> M>(mut black_box: F) -> M {
    black_box(&Zp64::new(BATCHED_PLACEHOLDER_PRIME), &[])
}

impl<Setup, Eval> sealed::Sealed for StatePoints<Setup, Eval> {}

impl<Setup, Eval, T, O> OracleOutput for StatePoints<Setup, Eval>
where
    Setup: FnMut(&Zp64) -> T + Send,
    T: SetupValue<State: Send + Sync>,
    Eval: FnMut(&T::State, &Zp64, &[Element]) -> O + Clone + Send,
    O: StateOutput<T, Value = Element>,
{
    type Error = O::Error;

    fn reconstruct<R, F>(
        reconstructor: &mut Reconstructor<R>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<R, ReconstructionError<O::Error>>
    where
        R: ReconstructionOutput,
        F: FnMut(&Zp64, &[Element]) -> Self + Clone + Send,
        O::Error: Send,
    {
        let parts = take(black_box).0;
        let states = States::new(&parts.setup);
        let mut eval = lock(&parts.eval).clone();
        let states = &states;
        let oracle = move |field: &Zp64, point: &[Element]| {
            states.evaluate::<T, O, _>(&mut eval, field, point)
        };
        // A number has one point per prime: on several threads it would be
        // evaluated at several primes at once, each with a state of its own
        // (see `prime_window.rs`). One prime at a time keeps one state alive.
        if R::NUMBER {
            reconstructor.reconstruct_serial(oracle)
        } else {
            reconstructor.reconstruct_points(oracle)
        }
        .map_err(|error| states.lift(error))
    }
}

impl<Setup, Eval, T, O> OracleValues for StatePoints<Setup, Eval>
where
    Setup: FnMut(&Zp64) -> T + Send,
    T: SetupValue<State: Send + Sync>,
    Eval: FnMut(&T::State, &Zp64, &[Element]) -> O + Clone + Send,
    O: StateOutput<T, Value = ValueVector>,
{
    type Error = O::Error;

    fn reconstruct_multiple<R, F>(
        reconstructor: &mut Reconstructor<R>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<
        Vec<std::result::Result<R, ReconstructionError>>,
        ReconstructionError<O::Error>,
    >
    where
        R: ReconstructionOutput,
        F: FnMut(&Zp64, &[Element]) -> Self + Clone + Send,
        O::Error: Send,
    {
        let parts = take(black_box).0;
        let states = States::new(&parts.setup);
        let mut eval = lock(&parts.eval).clone();
        let states = &states;
        let oracle = move |field: &Zp64, point: &[Element]| {
            states.evaluate::<T, O, _>(&mut eval, field, point)
        };
        // One prime at a time for numbers, as for `reconstruct`.
        if R::NUMBER {
            reconstructor.reconstruct_multiple_serial(oracle)
        } else {
            reconstructor.reconstruct_multiple_points(oracle)
        }
        .map_err(|error| states.lift(error))
    }
}

impl<Setup, Eval> sealed::Sealed for StateBatches<Setup, Eval> {}

impl<Setup, Eval, T, O> OracleOutput for StateBatches<Setup, Eval>
where
    Setup: FnMut(&Zp64) -> T + Send,
    T: SetupValue<State: Send + Sync>,
    Eval: FnMut(&T::State, &Batch<'_>) -> Vec<O> + Send,
    O: StateOutput<T, Value = Element>,
{
    type Error = O::Error;

    fn reconstruct<R, F>(
        reconstructor: &mut Reconstructor<R>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<R, ReconstructionError<O::Error>>
    where
        R: ReconstructionOutput,
        F: FnMut(&Zp64, &[Element]) -> Self + Clone + Send,
        O::Error: Send,
    {
        let parts = take(black_box).0;
        let states = States::new(&parts.setup);
        reconstructor
            .reconstruct_batches(&mut |batch: &Batch<'_>| {
                states.evaluate_batch::<T, O, _>(&mut *lock(&parts.eval), batch)
            })
            .map_err(|error| states.lift(error))
    }
}

impl<Setup, Eval, T, O> OracleValues for StateBatches<Setup, Eval>
where
    Setup: FnMut(&Zp64) -> T + Send,
    T: SetupValue<State: Send + Sync>,
    Eval: FnMut(&T::State, &Batch<'_>) -> Vec<O> + Send,
    O: StateOutput<T, Value = ValueVector>,
{
    type Error = O::Error;

    fn reconstruct_multiple<R, F>(
        reconstructor: &mut Reconstructor<R>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<
        Vec<std::result::Result<R, ReconstructionError>>,
        ReconstructionError<O::Error>,
    >
    where
        R: ReconstructionOutput,
        F: FnMut(&Zp64, &[Element]) -> Self + Clone + Send,
        O::Error: Send,
    {
        let parts = take(black_box).0;
        let states = States::new(&parts.setup);
        reconstructor
            .reconstruct_multiple_batches(&mut |batch: &Batch<'_>| {
                states.evaluate_batch::<T, O, _>(&mut *lock(&parts.eval), batch)
            })
            .map_err(|error| states.lift(error))
    }
}

impl<S> SetupValue for Option<S> {
    type State = S;
    type Error = Infallible;

    fn into_state(self) -> std::result::Result<Option<S>, Infallible> {
        Ok(self)
    }
}

impl<S, E> SetupValue for std::result::Result<Option<S>, E> {
    type State = S;
    type Error = E;

    fn into_state(self) -> Self {
        self
    }
}

/// [`PointForm`] for a form of [`PointOutput`] (`$into` is `into_result`)
/// or of [`PointValues`] (`into_values`) with values `$value`.
macro_rules! point_form {
    ($value:ty, $into:ident: $($form:ty),+) => {
        $(
            impl PointForm for $form {
                type Value = $value;
                type Error = Infallible;

                fn into_form(self) -> std::result::Result<OracleValue<$value>, Infallible> {
                    self.$into()
                }
            }
        )+
    };
    ($value:ty, $into:ident; $($form:ty),+) => {
        $(
            impl<E> PointForm for std::result::Result<$form, E> {
                type Value = $value;
                type Error = E;

                fn into_form(self) -> std::result::Result<OracleValue<$value>, E> {
                    self.$into()
                }
            }
        )+
    };
}

point_form!(Element, into_result: Option<Element>, OracleValue<Element>);
point_form!(Element, into_result; Option<Element>, OracleValue<Element>);
point_form!(ValueVector, into_values: ValueVector, Option<ValueVector>, OracleValue<ValueVector>);
point_form!(ValueVector, into_values; ValueVector, Option<ValueVector>, OracleValue<ValueVector>);

// The two errors are joined by the form of the setup: an infallible one
// keeps the error of the black box, and a fallible one gives its error to an
// infallible black box, or converts it into that of a fallible one. The
// forms of the black box are named one by one, since a blanket implementation
// over infallible forms would overlap the one for `Result`.

impl<S, O: PointForm> StateOutput<Option<S>> for O {
    type Value = O::Value;
    type Error = O::Error;

    fn into_joined(self) -> std::result::Result<OracleValue<O::Value>, O::Error> {
        self.into_form()
    }

    fn setup_error(error: Infallible) -> O::Error {
        match error {}
    }
}

/// [`StateOutput`] of a fallible setup for the infallible forms `$form`.
macro_rules! infallible_state_output {
    ($($form:ty),+) => {
        $(
            impl<S, E> StateOutput<std::result::Result<Option<S>, E>> for $form {
                type Value = <$form as PointForm>::Value;
                type Error = E;

                fn into_joined(
                    self,
                ) -> std::result::Result<OracleValue<<$form as PointForm>::Value>, E> {
                    self.into_form().map_err(|error| match error {})
                }

                fn setup_error(error: E) -> E {
                    error
                }
            }
        )+
    };
}

infallible_state_output!(
    Option<Element>,
    OracleValue<Element>,
    ValueVector,
    Option<ValueVector>,
    OracleValue<ValueVector>
);

impl<S, E, V, F> StateOutput<std::result::Result<Option<S>, E>> for std::result::Result<V, F>
where
    std::result::Result<V, F>: PointForm<Error = F>,
    E: Into<F>,
{
    type Value = <Self as PointForm>::Value;
    type Error = F;

    fn into_joined(self) -> std::result::Result<OracleValue<<Self as PointForm>::Value>, F> {
        self.into_form()
    }

    fn setup_error(error: E) -> F {
        error.into()
    }
}

use super::*;

/// One signature per shared body, including its captured arguments.
pub(super) struct CallFacts<V> {
    pub(super) inputs: Vec<V>,
    result: V,
}

impl<T> ExpressionEvaluator<T> {
    /// Start with optimistic facts and only weaken them as more calls become
    /// known. Even without recursion the data dependencies can be cyclic:
    /// in f(f(x)) the result of f contributes to its own input signature.
    /// Revisit a body when its inputs change and its callers when its result
    /// changes. The root occupies the last index and has no callers.
    pub(super) fn analyze_calls<V: Copy + PartialEq>(
        &self,
        inputs: &[V],
        initial: V,
        merge: impl Fn(V, V) -> V,
        transfer: impl Fn(&Instr, &[V]) -> V,
    ) -> Vec<Option<CallFacts<V>>> {
        let root = self.external_fns.len();
        let mut facts: Vec<Option<CallFacts<V>>> = (0..root).map(|_| None).collect();
        if !self.external_fns.iter().any(|f| f.body.is_some()) {
            return facts;
        }

        let mut callers = vec![HashSet::default(); root];
        // Process siblings before revisiting their caller, so a wide fan-out
        // does not cost one scan of the root per function.
        let mut pending = std::collections::VecDeque::from([root]);
        let mut queued = vec![false; root + 1];
        while let Some(index) = pending.pop_front() {
            queued[index] = false;
            let mut enqueue = |i: usize| {
                if !queued[i] {
                    queued[i] = true;
                    pending.push_back(i);
                }
            };
            let (program, mut values) = if index == root {
                (self.program(), inputs.to_vec())
            } else {
                let body = self.external_fns[index].body.as_ref().unwrap();
                (
                    body.program(),
                    facts[index].as_ref().unwrap().inputs.clone(),
                )
            };
            values.resize(program.stack_size, initial);
            for (instr, _) in program.instructions {
                let Some(out) = instr.output() else { continue };
                values[out] = if let Instr::ExternalFun(_, f, args) = instr
                    && self.external_fns[*f].body.is_some()
                {
                    callers[*f].insert(index);
                    let call = facts[*f].get_or_insert_with(|| {
                        enqueue(*f);
                        CallFacts {
                            inputs: vec![initial; args.len()],
                            result: initial,
                        }
                    });
                    for (input, arg) in call.inputs.iter_mut().zip(args) {
                        let merged = merge(*input, values[*arg]);
                        if *input != merged {
                            *input = merged;
                            enqueue(*f);
                        }
                    }
                    call.result
                } else {
                    transfer(instr, &values)
                };
            }
            if index != root {
                let result = &mut facts[index].as_mut().unwrap().result;
                let value = values[program.result_indices[0]];
                if *result != value {
                    *result = value;
                    callers[index].iter().copied().for_each(enqueue);
                }
            }
        }
        facts
    }
}

/// Settings for operation realness of complex evaluators, used in [ExpressionEvaluator::set_real_params].
#[derive(Clone, Debug)]
pub struct ComplexEvaluatorSettings {
    /// Whether sqrt with real arguments yields real results.
    pub(crate) sqrt_real: bool,
    /// Whether log with real arguments yields real results.
    pub(crate) log_real: bool,
    /// Whether powf with real arguments yields real results.
    pub(crate) powf_real: bool,
    /// Whether custom evaluator functions with real arguments yield real results.
    pub(crate) real_if_args_real: bool,
    /// Report on the number of converted operations.
    pub(crate) verbose: bool,
}

impl ComplexEvaluatorSettings {
    /// Create complex evaluator settings, used for [ExpressionEvaluator::set_real_params].
    pub fn new(sqrt_real: bool, log_real: bool, powf_real: bool, verbose: bool) -> Self {
        ComplexEvaluatorSettings {
            sqrt_real,
            log_real,
            powf_real,
            real_if_args_real: false,
            verbose,
        }
    }

    /// Set that all square roots with real arguments yield real results.
    ///
    /// This is an assumption about the domain of the arguments, not a
    /// conversion: exported code and a
    /// [`BytecodeEvaluator`](crate::evaluate::BytecodeEvaluator) evaluate these
    /// square roots in the real domain, where a negative argument gives NaN
    /// rather than an imaginary result.
    pub fn sqrt_real(mut self) -> Self {
        self.sqrt_real = true;
        self
    }

    /// Set that all logarithms with real arguments yield real results.
    ///
    /// This is an assumption about the domain of the arguments, not a
    /// conversion: exported code and a
    /// [`BytecodeEvaluator`](crate::evaluate::BytecodeEvaluator) evaluate these
    /// logarithms in the real domain, where a negative argument gives NaN
    /// rather than a complex result.
    pub fn log_real(mut self) -> Self {
        self.log_real = true;
        self
    }

    /// Set that all powf with real arguments yield real results.
    ///
    /// This is an assumption about the domain of the arguments, not a
    /// conversion: exported code evaluates these powers in the real domain,
    /// where a negative base with a non-integer exponent gives NaN rather than
    /// a complex result.
    ///
    /// A [`BytecodeEvaluator`](crate::evaluate::BytecodeEvaluator) does the
    /// same if the imaginary part of the base is known to be `+0`, such as for
    /// a parameter declared real or the result of real arithmetic, and the
    /// exponent may be taken to be real. Otherwise, such as for
    /// `conj(x)^0.5`, whose base may carry an imaginary `-0` that is only
    /// known at run time, it evaluates the power in the complex domain, as
    /// the scalar evaluator does, so that the sign of that zero selects the
    /// side of the branch cut.
    pub fn powf_real(mut self) -> Self {
        self.powf_real = true;
        self
    }

    /// Set that all custom evaluator functions with real arguments yield real results.
    ///
    /// This is an assumption about the functions: a
    /// [`BytecodeEvaluator`](crate::evaluate::BytecodeEvaluator) passes the
    /// full arguments to such a call, with the signs of their imaginary zeros,
    /// and drops the imaginary part of its result.
    pub fn real_if_args_real(mut self) -> Self {
        self.real_if_args_real = true;
        self
    }

    /// Set verbose reporting.
    pub fn verbose(mut self) -> Self {
        self.verbose = true;
        self
    }
}

impl Default for ComplexEvaluatorSettings {
    /// Create default complex evaluator settings.
    fn default() -> Self {
        ComplexEvaluatorSettings {
            sqrt_real: false,
            log_real: false,
            powf_real: false,
            real_if_args_real: false,
            verbose: false,
        }
    }
}

impl<T: Default + PartialEq> ExpressionEvaluator<Complex<T>> {
    /// Set which parameters are fully real. This allows for more optimal
    /// assembly output that uses real arithmetic instead of complex arithmetic
    /// where possible.
    ///
    /// You can also set if all encountered sqrt, log, powf, and custom evaluator
    /// operations with real arguments are expected to yield real results.
    ///
    /// Shared functions use only assumptions valid at every call site.
    ///
    /// Must be called after all optimization functions and merging are performed
    /// on the evaluator, or the registration will be lost.
    pub fn set_real_params(
        &mut self,
        real_params: &[usize],
        settings: ComplexEvaluatorSettings,
    ) -> Result<(), String> {
        use ValuePhase::*;
        let mut inputs = vec![Any; self.reserved_indices];
        for &i in real_params {
            if i >= self.param_count {
                return Err(format!(
                    "Real parameter index {} out of bounds (parameter count {})",
                    i, self.param_count
                ));
            }
            inputs[i] = Real;
        }
        for (phase, c) in inputs.iter_mut().zip(&self.stack).skip(self.param_count) {
            if c.im == T::default() {
                *phase = Real;
            } else if c.re == T::default() {
                *phase = Imag;
            }
        }
        // A registered constant may still be a zero placeholder before map_coeff.
        for f in &self.external_fns {
            if let Some(i) = f.constant_index {
                inputs[self.param_count + i] = Any;
            }
        }

        let calls = self.analyze_calls(&inputs, Pending, ValuePhase::join, |instr, values| {
            settings.phases(instr, values).1
        });

        let mut div_components = 0;
        let mut mul_components = 0;
        let mut annotate = |instructions: &mut [(Instr, ComplexPhase)],
                            size,
                            args: &[ValuePhase]| {
            let mut values = args.to_vec();
            values.resize(size, Any);
            for (instr, tag) in instructions {
                let Some(out) = instr.output() else {
                    *tag = ComplexPhase::Any;
                    continue;
                };
                let (operation, result) = if let Instr::ExternalFun(_, f, _) = instr
                    && let Some(call) = &calls[*f]
                {
                    (call.result.tag(), call.result)
                } else {
                    settings.phases(instr, &values)
                };
                if let ComplexPhase::PartialReal(_) = operation
                    && let Instr::Mul(_, args) | Instr::Add(_, args) = instr
                {
                    args.sort_by_key(|&i| values[i] != Real);
                }
                match (&*instr, operation) {
                    (Instr::Mul(_, args), ComplexPhase::Real) => mul_components += args.len() - 1,
                    (Instr::Mul(..), ComplexPhase::PartialReal(n)) => mul_components += n - 1,
                    (Instr::Pow(..), ComplexPhase::Real) => div_components += 1,
                    _ => {}
                }
                *tag = operation;
                values[out] = result;
            }
        };
        annotate(&mut self.instructions, self.stack.len(), &inputs);
        for (external, call) in self.external_fns.iter_mut().zip(&calls) {
            if let (Some(body), Some(call)) = (&mut external.body, call) {
                let body = Arc::make_mut(body);
                annotate(&mut body.instructions, body.stack_size, &call.inputs);
            }
        }
        if settings.verbose {
            info!(
                "Changed {} mul ops and {} div ops from complex to double",
                mul_components, div_components
            );
        }
        Ok(())
    }
}

/// A property of a value, independent of how its producing instruction runs.
/// Pending is the identity for joining calls whose results are not yet known.
#[derive(Clone, Copy, PartialEq)]
enum ValuePhase {
    Pending,
    Real,
    Imag,
    Any,
}

impl ValuePhase {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Pending, x) | (x, Self::Pending) => x,
            (a, b) if a == b => a,
            _ => Self::Any,
        }
    }

    fn real_only(self) -> Self {
        if self == Self::Imag { Self::Any } else { self }
    }

    fn tag(self) -> ComplexPhase {
        match self {
            Self::Real => ComplexPhase::Real,
            Self::Imag => ComplexPhase::Imag,
            Self::Any | Self::Pending => ComplexPhase::Any,
        }
    }
}

impl ComplexEvaluatorSettings {
    /// Return the code generation hint and the phase seen by consumers.
    /// For example, squaring an imaginary input requires a complex operation
    /// even though its result is real.
    fn phases(&self, instr: &Instr, values: &[ValuePhase]) -> (ComplexPhase, ValuePhase) {
        use ValuePhase::*;
        let result = match instr {
            Instr::Add(_, args) | Instr::Mul(_, args) => {
                let mut real = 0;
                let mut imag = 0;
                for &i in args {
                    match values[i] {
                        Real => real += 1,
                        Imag => imag += 1,
                        Pending => return (ComplexPhase::Any, Pending),
                        Any => {}
                    }
                }
                if real == args.len() {
                    return (ComplexPhase::Real, Real);
                }
                let operation = if real > 0 {
                    ComplexPhase::PartialReal(real)
                } else {
                    ComplexPhase::Any
                };
                let result = if real + imag < args.len() {
                    Any
                } else if matches!(instr, Instr::Mul(..)) {
                    if imag % 2 == 0 { Real } else { Imag }
                } else if real == 0 {
                    Imag
                } else {
                    Any
                };
                return (operation, result);
            }
            Instr::Pow(_, b, power) => match values[*b] {
                Imag => return (ComplexPhase::Any, if power % 2 == 0 { Real } else { Imag }),
                phase => phase,
            },
            Instr::BuiltinFun(_, symbol, a) => {
                let input = values[*a];
                match symbol.get_id() {
                    _ if symbol.is_real() && input != Real => return (ComplexPhase::Any, Real),
                    Symbol::CONJ_ID => input,
                    _ if input == Pending => Pending,
                    _ if input != Real => Any,
                    Symbol::EXP_ID | Symbol::SIN_ID | Symbol::COS_ID => Real,
                    Symbol::SQRT_ID if self.sqrt_real => Real,
                    Symbol::LOG_ID if self.log_real => Real,
                    _ if symbol.is_real() => Real,
                    _ => Any,
                }
            }
            Instr::Join(_, _, t, f) => values[*t].join(values[*f]),
            Instr::Powf(_, a, b) if self.powf_real => values[*a].join(values[*b]).real_only(),
            Instr::ExternalFun(_, _, args) if self.real_if_args_real && !args.is_empty() => args
                .iter()
                .fold(Pending, |v, &a| v.join(values[a]))
                .real_only(),
            _ => Any,
        };
        (result.tag(), result)
    }
}

impl<T: Default + Clone + Eq + Hash> ExpressionEvaluator<T> {
    /// Merge evaluator `other` into `self`. The parameters must be the same, and
    /// the outputs will be concatenated.
    ///
    /// The optional `cpe_rounds` parameter can be used to limit the number of common
    /// pair elimination rounds after the merge.
    pub fn merge(&mut self, mut other: Self, cpe_rounds: Option<usize>) -> Result<(), String> {
        if self.param_count != other.param_count {
            return Err(format!(
                "Parameter count is different: {} vs {}",
                self.param_count, other.param_count
            ));
        }

        let mut constants = HashMap::default();

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum Constant<T: Default + Clone + Eq + Hash> {
            Literal(T),
            Function(Symbol, Vec<Atom>, Vec<Complex<Rational>>),
        }

        for (i, c) in self.stack[self.param_count..self.reserved_indices]
            .iter()
            .enumerate()
        {
            if let Some(ext) = self
                .external_fns
                .iter()
                .find(|f| f.constant_index == Some(i))
            {
                constants.insert(
                    Constant::Function(ext.symbol, ext.tags.clone(), ext.fixed_args.clone()),
                    i,
                );
            } else {
                constants.insert(Constant::Literal(c.clone()), i);
            }
        }

        let old_len = self.stack.len() - self.reserved_indices;

        self.stack.truncate(self.reserved_indices);

        // define new constants or update external function indices if they already exist
        let mut constant_indices = Vec::with_capacity(other.reserved_indices - other.param_count);
        for (i, c) in other.stack[self.param_count..other.reserved_indices]
            .iter()
            .enumerate()
        {
            if let Some(ext) = other
                .external_fns
                .iter()
                .find(|f| f.constant_index == Some(i))
            {
                let key = Constant::Function(ext.symbol, ext.tags.clone(), ext.fixed_args.clone());
                if !constants.contains_key(&key) {
                    let new_i = self.stack.len() - self.param_count;
                    constants.insert(key.clone(), new_i);
                    self.stack.push(c.clone());
                    // Preserve source indices while scanning incoming constants:
                    // the destination index may name a later incoming literal.
                    let mut destination = ext.clone();
                    destination.constant_index = Some(new_i);
                    self.external_fns.push(destination);
                }
                constant_indices.push(self.param_count + constants[&key]);
            } else {
                let key = Constant::Literal(c.clone());
                if !constants.contains_key(&key) {
                    let new_i = self.stack.len() - self.param_count;
                    constants.insert(key.clone(), new_i);
                    self.stack.push(c.clone());
                }
                constant_indices.push(self.param_count + constants[&key]);
            }
        }

        // add new external functions
        let mut external_fn_indices = Vec::with_capacity(other.external_fns.len());
        for mut external in std::mem::take(&mut other.external_fns) {
            if let Some(i) = self.external_fns.iter().position(|f| {
                f == &external && f.constant_index.is_some() == external.constant_index.is_some()
            }) {
                external_fn_indices.push(i);
            } else {
                if let Some(body) = &mut external.body {
                    for (instruction, _) in &mut Arc::make_mut(body).instructions {
                        if let Instr::ExternalFun(_, index, _) = instruction {
                            *index = external_fn_indices[*index];
                        }
                    }
                }
                external_fn_indices.push(self.external_fns.len());
                self.external_fns.push(external);
            }
        }

        let new_reserved_indices = self.stack.len();
        self.shift_temporaries(new_reserved_indices - self.reserved_indices);

        // Equal constants of `other` are merged, so that its temporary values may not need a shift.
        let delta = (old_len + new_reserved_indices).saturating_sub(other.reserved_indices);
        for (i, _) in &mut other.instructions {
            match i {
                Instr::Add(r, a) | Instr::Mul(r, a) => {
                    *r += delta;
                    for aa in a {
                        if *aa >= other.reserved_indices {
                            *aa += delta;
                        } else if *aa >= other.param_count {
                            *aa = constant_indices[*aa - other.param_count];
                        }
                    }
                }
                Instr::ExternalFun(r, s, a) => {
                    *r += delta;
                    *s = external_fn_indices[*s];
                    for aa in a {
                        if *aa >= other.reserved_indices {
                            *aa += delta;
                        } else if *aa >= other.param_count {
                            *aa = constant_indices[*aa - other.param_count];
                        }
                    }
                }
                Instr::Pow(r, b, _) | Instr::BuiltinFun(r, _, b) => {
                    *r += delta;
                    if *b >= other.reserved_indices {
                        *b += delta;
                    } else if *b >= other.param_count {
                        *b = constant_indices[*b - other.param_count];
                    }
                }
                Instr::Powf(r, b, e) => {
                    *r += delta;
                    if *b >= other.reserved_indices {
                        *b += delta;
                    } else if *b >= other.param_count {
                        *b = constant_indices[*b - other.param_count];
                    }
                    if *e >= other.reserved_indices {
                        *e += delta;
                    } else if *e >= other.param_count {
                        *e = constant_indices[*e - other.param_count];
                    }
                }
                Instr::IfElse(c, l) => {
                    if *c >= other.reserved_indices {
                        *c += delta;
                    } else if *c >= other.param_count {
                        *c = constant_indices[*c - other.param_count];
                    }

                    l.0 += self.instructions.len();
                }
                Instr::Join(r, c, t, f) => {
                    *r += delta;
                    if *c >= other.reserved_indices {
                        *c += delta;
                    } else if *c >= other.param_count {
                        *c = constant_indices[*c - other.param_count];
                    }
                    if *t >= other.reserved_indices {
                        *t += delta;
                    } else if *t >= other.param_count {
                        *t = constant_indices[*t - other.param_count];
                    }
                    if *f >= other.reserved_indices {
                        *f += delta;
                    } else if *f >= other.param_count {
                        *f = constant_indices[*f - other.param_count];
                    }
                }
                Instr::Goto(l) | Instr::Label(l) => {
                    l.0 += self.instructions.len();
                }
            }
        }

        for x in &mut other.result_indices {
            if *x >= other.reserved_indices {
                *x += delta;
            } else if *x >= other.param_count {
                *x = constant_indices[*x - other.param_count];
            }
        }

        self.instructions.append(&mut other.instructions);
        self.result_indices.append(&mut other.result_indices);
        self.reserved_indices = new_reserved_indices;

        self.undo_stack_optimization();

        // Constant and temporary remapping can change operand order. Keep
        // normalization independent of whether an elimination pass runs.
        for (instruction, _) in &mut self.instructions {
            if let Instr::Add(_, args) | Instr::Mul(_, args) = instruction {
                args.sort_unstable();
            }
        }
        loop {
            if self.settings.abort_level > 0 || self.remove_common_instructions() == 0 {
                self.settings.abort_level = 0;
                break;
            }
        }

        for _ in 0..cpe_rounds.unwrap_or(usize::MAX) {
            if self.settings.abort_level > 0 || self.remove_common_pairs() == 0 {
                self.settings.abort_level = 0;
                break;
            }

            // Reuse functions and other instructions whose operands became
            // identical after extracting common pairs.
            self.remove_common_instructions();
        }

        self.optimize_stack();

        Ok(())
    }
}

impl<T> ExpressionEvaluator<T> {
    /// Renumber the temporary slots to make room for `count` new constants in front of them.
    /// This does not change the stack itself.
    pub(super) fn shift_temporaries(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let shift = |slot: &mut usize| {
            if *slot >= self.reserved_indices {
                *slot += count;
            }
        };
        for (instr, _) in &mut self.instructions {
            instr.visit_inputs_mut(shift);
            if let Some(output) = instr.output_mut() {
                shift(output);
            }
        }
        self.result_indices.iter_mut().for_each(shift);
    }

    /// Reduce temporary storage by reusing stack slots after their last use,
    /// remapping instructions while preserving the evaluator's results.
    pub fn optimize_stack(&mut self) {
        let mut last_use: Vec<usize> = vec![0; self.stack.len()];

        for (i, (x, _)) in self.instructions.iter().enumerate() {
            match x {
                Instr::Add(_, a) | Instr::Mul(_, a) | Instr::ExternalFun(_, _, a) => {
                    for v in a {
                        last_use[*v] = i;
                    }
                }
                Instr::Pow(_, b, _) | Instr::BuiltinFun(_, _, b) => {
                    last_use[*b] = i;
                }
                Instr::Powf(_, a, b) => {
                    last_use[*a] = i;
                    last_use[*b] = i;
                }
                Instr::Join(_, c, a, b) => {
                    last_use[*c] = i;
                    last_use[*a] = i;
                    last_use[*b] = i;
                }
                Instr::IfElse(c, _) => {
                    last_use[*c] = i;
                }
                Instr::Goto(..) | Instr::Label(..) => {}
            };
        }

        // prevent init slots from being overwritten
        for i in 0..self.reserved_indices {
            last_use[i] = self.instructions.len();
        }

        // prevent the output slots from being overwritten
        for i in &self.result_indices {
            last_use[*i] = self.instructions.len();
        }

        let mut rename_map: Vec<_> = (0..self.stack.len()).collect(); // identity map

        let mut free_indices = BinaryHeap::<Reverse<(usize, usize)>>::new();

        let mut max_reg = self.reserved_indices;
        for (i, (x, _)) in self.instructions.iter_mut().enumerate() {
            let cur_reg = match x {
                Instr::Add(r, _)
                | Instr::Mul(r, _)
                | Instr::Pow(r, _, _)
                | Instr::Powf(r, _, _)
                | Instr::BuiltinFun(r, _, _)
                | Instr::ExternalFun(r, _, _)
                | Instr::Join(r, _, _, _) => *r,
                Instr::IfElse(c, _) => {
                    *c = rename_map[*c];
                    continue;
                }
                Instr::Goto(..) | Instr::Label(..) => continue,
            };

            let new_reg = if let Some(Reverse((last_pos, _))) = free_indices.peek()
                 // <= is ok because we store intermediate results in temp values
                && *last_pos <= i
            {
                free_indices.pop().unwrap().0.1
            } else {
                max_reg += 1;
                max_reg - 1
            };

            free_indices.push(Reverse((last_use[cur_reg], new_reg)));
            rename_map[cur_reg] = new_reg;

            match x {
                Instr::Add(r, a) | Instr::Mul(r, a) | Instr::ExternalFun(r, _, a) => {
                    *r = new_reg;
                    for v in a {
                        *v = rename_map[*v];
                    }
                }
                Instr::Pow(r, b, _) | Instr::BuiltinFun(r, _, b) => {
                    *r = new_reg;
                    *b = rename_map[*b];
                }
                Instr::Powf(r, a, b) => {
                    *r = new_reg;
                    *a = rename_map[*a];
                    *b = rename_map[*b];
                }
                Instr::Join(r, c, a, b) => {
                    *r = new_reg;
                    *c = rename_map[*c];
                    *a = rename_map[*a];
                    *b = rename_map[*b];
                }
                Instr::IfElse(_, _) | Instr::Goto(..) | Instr::Label(..) => {
                    unreachable!()
                }
            };
        }

        self.stack.truncate(max_reg + 1);

        for i in &mut self.result_indices {
            *i = rename_map[*i];
        }
    }
}

impl<T: Default> ExpressionEvaluator<T> {
    pub(super) fn undo_stack_optimization(&mut self) {
        // undo the stack optimization
        let mut unfold = HashMap::default();
        for (index, (i, _c)) in &mut self.instructions.iter_mut().enumerate() {
            match i {
                Instr::Add(r, a) | Instr::Mul(r, a) | Instr::ExternalFun(r, _, a) => {
                    for aa in a {
                        if *aa >= self.reserved_indices {
                            *aa = unfold[aa];
                        }
                    }

                    unfold.insert(*r, index + self.reserved_indices);
                    *r = index + self.reserved_indices;
                }
                Instr::Pow(r, b, _) | Instr::BuiltinFun(r, _, b) => {
                    if *b >= self.reserved_indices {
                        *b = unfold[b];
                    }
                    unfold.insert(*r, index + self.reserved_indices);
                    *r = index + self.reserved_indices;
                }
                Instr::Powf(r, b, e) => {
                    if *b >= self.reserved_indices {
                        *b = unfold[b];
                    }
                    if *e >= self.reserved_indices {
                        *e = unfold[e];
                    }
                    unfold.insert(*r, index + self.reserved_indices);
                    *r = index + self.reserved_indices;
                }
                Instr::IfElse(r, _) => {
                    if *r >= self.reserved_indices {
                        *r = unfold[r];
                    }
                }
                Instr::Join(r, c, t, f) => {
                    if *c >= self.reserved_indices {
                        *c = unfold[c];
                    }
                    if *t >= self.reserved_indices {
                        *t = unfold[t];
                    }
                    if *f >= self.reserved_indices {
                        *f = unfold[f];
                    }
                    unfold.insert(*r, index + self.reserved_indices);
                    *r = index + self.reserved_indices;
                }
                Instr::Goto(..) | Instr::Label(..) => {}
            }
        }

        for i in &mut self.result_indices {
            if *i >= self.reserved_indices {
                *i = unfold[i];
            }
        }

        for _ in 0..self.instructions.len() {
            self.stack.push(T::default());
        }
    }
}

#[cfg(test)]
mod phase_tests {
    use super::*;
    use crate::{parse, symbol};

    #[test]
    fn shared_phases_use_all_calls_and_reset_on_reannotation() {
        let mut ev = parse!("exp(phase_test::f(phase_test::f(x)) + phase_test::f(y))")
            .evaluator(&[parse!("x"), parse!("y")])
            .add_function_with_options(
                symbol!("phase_test::f"),
                vec![symbol!("a")],
                parse!("sqrt(a)"),
                FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
            )
            .unwrap()
            .build()
            .unwrap();
        let plain = ev.clone();
        for (params, expected) in [
            (&[0, 1][..], ComplexPhase::Real),
            (&[0][..], ComplexPhase::Any),
        ] {
            ev.set_real_params(params, ComplexEvaluatorSettings::default().sqrt_real())
                .unwrap();
            let body = ev.external_fns[0].body.as_ref().unwrap();
            assert_eq!(body.instructions[0].1, expected);
            assert_eq!(ev.instructions.last().unwrap().1, expected);
            assert_eq!(
                plain.external_fns[0].body.as_ref().unwrap().instructions[0].1,
                ComplexPhase::Any
            );
        }
    }

    #[test]
    fn real_results_can_require_complex_operands() {
        use ValuePhase::*;
        let settings = ComplexEvaluatorSettings::default();
        for instr in [
            Instr::Mul(2, vec![0, 1]),
            Instr::Pow(2, 0, 2),
            Instr::BuiltinFun(2, Symbol::ABS, 0),
        ] {
            let (tag, output) = settings.phases(&instr, &[Imag, Imag]);
            assert_eq!(tag, ComplexPhase::Any);
            assert!(output == Real);
        }
    }
}

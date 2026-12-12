use super::*;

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
    pub fn sqrt_real(mut self) -> Self {
        self.sqrt_real = true;
        self
    }

    /// Set that all logarithms with real arguments yield real results.
    pub fn log_real(mut self) -> Self {
        self.log_real = true;
        self
    }

    /// Set that all powf with real arguments yield real results.
    pub fn powf_real(mut self) -> Self {
        self.powf_real = true;
        self
    }

    /// Set that all custom evaluator functions with real arguments yield real results.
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
    /// Must be called after all optimization functions and merging are performed
    /// on the evaluator, or the registration will be lost.
    pub fn set_real_params(
        &mut self,
        real_params: &[usize],
        settings: ComplexEvaluatorSettings,
    ) -> Result<(), String> {
        let mut root_init = vec![ComplexPhase::Any; self.reserved_indices];
        for i in real_params {
            if *i >= self.param_count {
                return Err(format!(
                    "Real parameter index {} out of bounds (parameter count {})",
                    i, self.param_count
                ));
            }
            root_init[*i] = ComplexPhase::Real;
        }

        for (s, c) in root_init
            .iter_mut()
            .zip(self.stack.iter())
            .skip(self.param_count)
            .take(self.reserved_indices - self.param_count)
        {
            if c.im == T::default() {
                *s = ComplexPhase::Real;
            } else if c.re == T::default() {
                *s = ComplexPhase::Imag;
            }
        }

        let has_body: Vec<bool> = self.external_fns.iter().map(|e| e.body.is_some()).collect();
        let n_ext = self.external_fns.len();

        let meet_phase = |a: ComplexPhase, b: ComplexPhase| -> ComplexPhase {
            if a == b { a } else { ComplexPhase::Any }
        };

        let compute_op_phases = |instr: &Instr,
                                 subcomponents: &[ComplexPhase],
                                 fn_result_phase: &[ComplexPhase],
                                 settings: &ComplexEvaluatorSettings|
         -> (ComplexPhase, ComplexPhase) {
            match instr {
                Instr::Add(_, args) => {
                    let real_parts = args
                        .iter()
                        .filter(|x| subcomponents[**x] == ComplexPhase::Real)
                        .count();
                    if real_parts == args.len() {
                        (ComplexPhase::Real, ComplexPhase::Real)
                    } else if args.iter().all(|x| subcomponents[*x] == ComplexPhase::Imag) {
                        (ComplexPhase::Imag, ComplexPhase::Imag)
                    } else if real_parts > 0 {
                        (ComplexPhase::PartialReal(real_parts), ComplexPhase::Any)
                    } else {
                        (ComplexPhase::Any, ComplexPhase::Any)
                    }
                }
                Instr::Mul(_, args) => {
                    let real_parts = args
                        .iter()
                        .filter(|x| subcomponents[**x] == ComplexPhase::Real)
                        .count();
                    let imag_parts = args
                        .iter()
                        .filter(|x| subcomponents[**x] == ComplexPhase::Imag)
                        .count();
                    let tag = if real_parts == args.len() {
                        ComplexPhase::Real
                    } else if real_parts > 0 {
                        ComplexPhase::PartialReal(real_parts)
                    } else {
                        ComplexPhase::Any
                    };
                    let out = if real_parts + imag_parts == args.len() {
                        if imag_parts % 2 == 0 {
                            ComplexPhase::Real
                        } else {
                            ComplexPhase::Imag
                        }
                    } else {
                        ComplexPhase::Any
                    };
                    (tag, out)
                }
                Instr::Pow(_, b, e) => match subcomponents[*b] {
                    ComplexPhase::Real => (ComplexPhase::Real, ComplexPhase::Real),
                    ComplexPhase::Imag => (
                        ComplexPhase::Any,
                        if e % 2 == 0 {
                            ComplexPhase::Real
                        } else {
                            ComplexPhase::Imag
                        },
                    ),
                    _ => (ComplexPhase::Any, ComplexPhase::Any),
                },
                Instr::BuiltinFun(_, s, a) => {
                    if s.is_real() {
                        return (ComplexPhase::Real, ComplexPhase::Real);
                    }
                    if subcomponents[*a] != ComplexPhase::Real {
                        return (ComplexPhase::Any, ComplexPhase::Any);
                    }
                    let phase = match s.get_id() {
                        Symbol::EXP_ID | Symbol::CONJ_ID | Symbol::SIN_ID | Symbol::COS_ID => {
                            ComplexPhase::Real
                        }
                        Symbol::SQRT_ID if settings.sqrt_real => ComplexPhase::Real,
                        Symbol::LOG_ID if settings.log_real => ComplexPhase::Real,
                        _ => ComplexPhase::Any,
                    };
                    (phase, phase)
                }
                Instr::Join(_, _, t, f) => {
                    let phase = if subcomponents[*t] == subcomponents[*f] {
                        subcomponents[*t]
                    } else {
                        ComplexPhase::Any
                    };
                    (phase, phase)
                }
                Instr::Powf(_, b, e) => {
                    let phase = if settings.powf_real
                        && subcomponents[*b] == ComplexPhase::Real
                        && subcomponents[*e] == ComplexPhase::Real
                    {
                        ComplexPhase::Real
                    } else {
                        ComplexPhase::Any
                    };
                    (phase, phase)
                }
                Instr::ExternalFun(_, f, a) => {
                    if has_body[*f] {
                        let phase = fn_result_phase[*f];
                        (phase, phase)
                    } else if settings.real_if_args_real
                        && !a.is_empty()
                        && a.iter().all(|x| subcomponents[*x] == ComplexPhase::Real)
                    {
                        (ComplexPhase::Real, ComplexPhase::Real)
                    } else {
                        (ComplexPhase::Any, ComplexPhase::Any)
                    }
                }
                Instr::IfElse(..) | Instr::Goto(..) | Instr::Label(..) => {
                    (ComplexPhase::Any, ComplexPhase::Any)
                }
            }
        };

        // Fixed-point propagation across root and shared function bodies:
        // callees always appear at smaller external_fns indices than callers,
        // so walking root then external_fns in reverse propagates call-site
        // argument phases downward while the outer loop propagates return
        // phases upward.
        let mut fn_result_phase = vec![ComplexPhase::Any; n_ext];
        let mut fn_arg_phases: Vec<Option<Vec<ComplexPhase>>> = vec![None; n_ext];
        if has_body.iter().any(|&b| b) {
            for _ in 0..=n_ext + 1 {
                let mut next_arg_phases: Vec<Option<Vec<ComplexPhase>>> = vec![None; n_ext];
                let mut next_result_phase = vec![ComplexPhase::Any; n_ext];

                let analyze_one = |instructions: &[(Instr, ComplexPhase)],
                                   stack_len: usize,
                                   init: &[ComplexPhase],
                                   result_slot: Option<usize>,
                                   next_arg_phases: &mut [Option<Vec<ComplexPhase>>]|
                 -> ComplexPhase {
                    let mut subcomponents = vec![ComplexPhase::Any; stack_len];
                    subcomponents[..init.len()].copy_from_slice(init);
                    for (instr, _) in instructions {
                        if let Instr::ExternalFun(_, f, args) = instr
                            && has_body[*f]
                        {
                            match &mut next_arg_phases[*f] {
                                Some(existing) => {
                                    for (dst, arg) in existing.iter_mut().zip(args) {
                                        *dst = meet_phase(*dst, subcomponents[*arg]);
                                    }
                                }
                                None => {
                                    next_arg_phases[*f] =
                                        Some(args.iter().map(|arg| subcomponents[*arg]).collect());
                                }
                            }
                        }
                        let (_, out) =
                            compute_op_phases(instr, &subcomponents, &fn_result_phase, &settings);
                        match instr {
                            Instr::Add(r, _)
                            | Instr::Mul(r, _)
                            | Instr::Pow(r, _, _)
                            | Instr::Powf(r, _, _)
                            | Instr::BuiltinFun(r, _, _)
                            | Instr::ExternalFun(r, _, _)
                            | Instr::Join(r, _, _, _) => subcomponents[*r] = out,
                            Instr::IfElse(..) | Instr::Goto(..) | Instr::Label(..) => {}
                        }
                    }
                    result_slot.map_or(ComplexPhase::Any, |slot| subcomponents[slot])
                };

                analyze_one(
                    &self.instructions,
                    self.stack.len(),
                    &root_init,
                    None,
                    &mut next_arg_phases,
                );
                for f in (0..n_ext).rev() {
                    if let Some(body) = &self.external_fns[f].body
                        && let Some(arg_phases) = next_arg_phases[f].clone()
                    {
                        next_result_phase[f] = analyze_one(
                            &body.instructions,
                            body.stack_size,
                            &arg_phases,
                            Some(body.result_index),
                            &mut next_arg_phases,
                        );
                    }
                }
                let changed =
                    next_result_phase != fn_result_phase || next_arg_phases != fn_arg_phases;
                fn_result_phase = next_result_phase;
                fn_arg_phases = next_arg_phases;
                if !changed {
                    break;
                }
            }
        }

        let mut div_components = 0;
        let mut mul_components = 0;

        let apply_one = |instructions: &mut [(Instr, ComplexPhase)],
                         stack_len: usize,
                         init: &[ComplexPhase],
                         mul_components: &mut usize,
                         div_components: &mut usize| {
            let mut subcomponents = vec![ComplexPhase::Any; stack_len];
            subcomponents[..init.len()].copy_from_slice(init);
            for (instr, sc) in instructions {
                let is_add = matches!(instr, Instr::Add(_, _));
                match instr {
                    Instr::Add(_, args) | Instr::Mul(_, args) => {
                        let real_parts = args
                            .iter()
                            .filter(|x| subcomponents[**x] == ComplexPhase::Real)
                            .count();
                        if real_parts > 0 && real_parts != args.len() {
                            args.sort_by_key(|x| !matches!(subcomponents[*x], ComplexPhase::Real));
                        }
                        if !is_add && real_parts > 1 {
                            *mul_components += real_parts - 1;
                        }
                    }
                    Instr::Pow(_, b, _) if subcomponents[*b] == ComplexPhase::Real => {
                        *div_components += 1;
                    }
                    _ => {}
                }
                let (tag, out) =
                    compute_op_phases(instr, &subcomponents, &fn_result_phase, &settings);
                *sc = tag;
                match instr {
                    Instr::Add(r, _)
                    | Instr::Mul(r, _)
                    | Instr::Pow(r, _, _)
                    | Instr::Powf(r, _, _)
                    | Instr::BuiltinFun(r, _, _)
                    | Instr::ExternalFun(r, _, _)
                    | Instr::Join(r, _, _, _) => subcomponents[*r] = out,
                    Instr::IfElse(..) | Instr::Goto(..) | Instr::Label(..) => {}
                }
            }
        };

        apply_one(
            &mut self.instructions,
            self.stack.len(),
            &root_init,
            &mut mul_components,
            &mut div_components,
        );
        for f in 0..n_ext {
            if let Some(body_arc) = &mut self.external_fns[f].body
                && let Some(arg_phases) = &fn_arg_phases[f]
            {
                let body = Arc::make_mut(body_arc);
                apply_one(
                    &mut body.instructions,
                    body.stack_size,
                    arg_phases,
                    &mut mul_components,
                    &mut div_components,
                );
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
                    let new_i = constants.len();
                    constants.insert(key.clone(), new_i);
                    self.stack.push(T::default());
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
                    let new_i = constants.len();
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
        let mut delta = new_reserved_indices - self.reserved_indices;

        // shift stack indices
        if delta > 0 {
            for (i, _) in &mut self.instructions {
                match i {
                    Instr::Add(r, a) | Instr::Mul(r, a) | Instr::ExternalFun(r, _, a) => {
                        *r += delta;
                        for aa in a {
                            if *aa >= self.reserved_indices {
                                *aa += delta;
                            }
                        }
                    }
                    Instr::Pow(r, b, _) | Instr::BuiltinFun(r, _, b) => {
                        *r += delta;
                        if *b >= self.reserved_indices {
                            *b += delta;
                        }
                    }
                    Instr::Powf(r, b, e) => {
                        *r += delta;
                        if *b >= self.reserved_indices {
                            *b += delta;
                        }
                        if *e >= self.reserved_indices {
                            *e += delta;
                        }
                    }
                    Instr::IfElse(c, _) => {
                        if *c >= self.reserved_indices {
                            *c += delta;
                        }
                    }
                    Instr::Join(r, c, t, f) => {
                        *r += delta;
                        if *c >= self.reserved_indices {
                            *c += delta;
                        }
                        if *t >= self.reserved_indices {
                            *t += delta;
                        }
                        if *f >= self.reserved_indices {
                            *f += delta;
                        }
                    }
                    Instr::Goto(..) | Instr::Label(..) => {}
                }
            }

            for x in &mut self.result_indices {
                if *x >= self.reserved_indices {
                    *x += delta;
                }
            }
        }

        delta = old_len + new_reserved_indices - other.reserved_indices;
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

use super::*;

static DUAL_ARG: std::sync::OnceLock<Symbol> = std::sync::OnceLock::new();

fn dual_arg_symbol() -> Symbol {
    if let Some(symbol) = DUAL_ARG.get() {
        return *symbol;
    }
    // State initializers can reenter vectorization, so enter State first.
    let _ = crate::state::State::get_global_state();
    *DUAL_ARG.get_or_init(|| crate::symbol!("symbolica::evaluate::dual_arg"))
}

impl<T: Default + Clone> ExpressionEvaluator<T> {
    /// Retain one vector component without executing instructions exclusive to
    /// other components. Keep control-flow instructions and their conditions so
    /// singular expressions in inactive branches remain unevaluated.
    ///
    /// Also compacts unused input slots in `0..self.reserved_indices` and
    /// returns the original input indices kept (in order).
    fn retain_vector_component(&mut self, component: usize) -> Vec<usize> {
        self.result_indices = vec![self.result_indices[component]];
        self.undo_stack_optimization();
        let mut needed = vec![false; self.stack.len()];
        needed[self.result_indices[0]] = true;
        self.instructions = self
            .instructions
            .drain(..)
            .rev()
            .filter_map(|entry| {
                match &entry.0 {
                    Instr::Add(out, args)
                    | Instr::Mul(out, args)
                    | Instr::ExternalFun(out, _, args) => {
                        if !needed[*out] {
                            return None;
                        }
                        for arg in args {
                            needed[*arg] = true;
                        }
                    }
                    Instr::Pow(out, arg, _) | Instr::BuiltinFun(out, _, arg) => {
                        if !needed[*out] {
                            return None;
                        }
                        needed[*arg] = true;
                    }
                    Instr::Powf(out, a, b) => {
                        if !needed[*out] {
                            return None;
                        }
                        needed[*a] = true;
                        needed[*b] = true;
                    }
                    Instr::Join(out, c, a, b) => {
                        if !needed[*out] {
                            return None;
                        }
                        needed[*c] = true;
                        needed[*a] = true;
                        needed[*b] = true;
                    }
                    Instr::IfElse(c, _) => needed[*c] = true,
                    Instr::Goto(_) | Instr::Label(_) => {}
                }
                Some(entry)
            })
            .collect();
        self.instructions.reverse();
        self.undo_stack_optimization();
        self.optimize_stack();
        self.fix_labels();

        // Compact unused inputs (0..reserved_indices) so callers do not pass
        // dead dual components (e.g. derivative slots for primal helpers or
        // zero-tangent slots for derivative helpers).
        let old_reserved = self.reserved_indices;
        let used_inputs: Vec<usize> = (0..old_reserved).filter(|&i| needed[i]).collect();
        if used_inputs.len() < old_reserved {
            let mut input_map = vec![usize::MAX; old_reserved];
            for (new_idx, &old_idx) in used_inputs.iter().enumerate() {
                input_map[old_idx] = new_idx;
            }
            let new_reserved = used_inputs.len();
            let shift = old_reserved - new_reserved;
            let remap = |slot: &mut usize| {
                if *slot < old_reserved {
                    *slot = input_map[*slot];
                } else {
                    *slot -= shift;
                }
            };
            for (instr, _) in &mut self.instructions {
                match instr {
                    Instr::Add(out, args)
                    | Instr::Mul(out, args)
                    | Instr::ExternalFun(out, _, args) => {
                        remap(out);
                        for arg in args {
                            remap(arg);
                        }
                    }
                    Instr::Pow(out, arg, _) | Instr::BuiltinFun(out, _, arg) => {
                        remap(out);
                        remap(arg);
                    }
                    Instr::Powf(out, a, b) => {
                        remap(out);
                        remap(a);
                        remap(b);
                    }
                    Instr::Join(out, c, a, b) => {
                        remap(out);
                        remap(c);
                        remap(a);
                        remap(b);
                    }
                    Instr::IfElse(c, _) => remap(c),
                    Instr::Goto(_) | Instr::Label(_) => {}
                }
            }
            remap(&mut self.result_indices[0]);
            self.param_count = new_reserved;
            self.reserved_indices = new_reserved;
            let new_stack_len = self.stack.len().saturating_sub(shift).max(new_reserved);
            self.stack.truncate(new_stack_len);
        }
        used_inputs
    }

    /// Redefine every operation to take `n` components in and
    /// yield `n` components. This can be used to define efficient
    /// evaluation over dual numbers.
    ///
    /// Non built-in functions can be rewritten to functions with the suffix `_v`
    /// that take the vector index as an additional tag. If no such function exists,
    /// the vectorizer may generate the components automatically. [Dualizer] does
    /// this using the function's symbolic derivatives.
    /// The input to the functions
    /// is the flattened vector of all components of all parameters,
    /// followed by all previously computed output components.
    /// Shared function bodies are transformed recursively and remain shared.
    /// Each result component has its own scalar body, with unused instructions
    /// removed. Components can still repeat common intermediate work.
    ///
    /// # Example
    ///
    /// Create a dual number and evaluate an expression over it:
    /// ```
    /// use ahash::HashMap;
    /// use symbolica::prelude::*;
    /// use symbolica::create_hyperdual_single_derivative;
    ///
    /// create_hyperdual_single_derivative!(Dual2, 2);
    ///
    /// let ev = parse!("sin(x+y)^2+cos(x+y)^2 - 1")
    ///     .evaluator(&[parse!("x"), parse!("y")])
    ///     .build()
    ///    .unwrap();
    ///
    /// let dualizer = Dualizer::new(Dual2::<Complex<Rational>>::new_zero(), vec![]);
    /// let vec_ev = ev.vectorize(&dualizer).unwrap();
    ///
    /// let mut vec_f = vec_ev.map_coeff(&|x| x.re.to_f64());
    /// let mut dest = vec![0.; 3];
    /// vec_f.evaluate(&[2.0, 1.0, 0., 3.0, 1.0, 1.], &mut dest);
    ///
    /// assert!(dest.iter().all(|x| x.abs() < 1e-10));
    /// ```
    pub fn vectorize<V: Vectorize<T>>(self, v: &V) -> Result<ExpressionEvaluator<T>, String> {
        self.vectorize_impl(v, &mut HashMap::default(), None)
    }

    fn vectorize_impl<V: Vectorize<T>>(
        mut self,
        v: &V,
        bodies: &mut HashMap<(usize, Vec<(usize, usize)>), ExpressionEvaluator<T>>,
        function_zero_components: Option<&HashSet<(usize, usize)>>,
    ) -> Result<ExpressionEvaluator<T>, String> {
        let mut new_external_fns = vec![];
        let mut external_fn_index_map = HashMap::default();
        let mut unknown_constants = vec![false; self.reserved_indices - self.param_count];
        for external_fn in &self.external_fns {
            if external_fn.body.is_some() {
                continue;
            }

            if let Some(c_index) = external_fn.constant_index {
                unknown_constants[c_index] = true;
                let d = if v.duplicate_constants() {
                    v.get_dimension()
                } else {
                    1
                };
                for i in 0..d {
                    let mut e = external_fn.clone();
                    e.constant_index = Some(c_index * v.get_dimension() + i);
                    new_external_fns.push(e);
                }
                continue;
            }

            let Some(s) = get_symbol!(format!("{}_v", external_fn.symbol.get_name())) else {
                continue;
            };

            for i in 0..v.get_dimension() {
                let mut tags = external_fn.tags.clone();
                tags.push(i.into());
                new_external_fns.push(ExternalFunctionContainer::new(s, tags, vec![]));
                external_fn_index_map.insert((external_fn.clone(), i), new_external_fns.len() - 1);
            }
        }

        self.undo_stack_optimization();

        // unfold every instruction to a single operation
        let mut new_instr = vec![];
        for (x, c) in &mut self.instructions {
            match x {
                // Imported assignments are represented by a one-argument sum.
                Instr::Add(_, args) | Instr::Mul(_, args) if args.len() == 1 => {
                    new_instr.push((x.clone(), *c));
                }
                Instr::Add(o, a) => {
                    new_instr.push((Instr::Add(*o, vec![a[0], a[1]]), *c));
                    for x in a.iter().skip(2) {
                        new_instr.push((Instr::Add(*o, vec![*o, *x]), *c));
                    }
                }
                Instr::Mul(o, a) => {
                    new_instr.push((Instr::Mul(*o, vec![a[0], a[1]]), *c));
                    for x in a.iter().skip(2) {
                        new_instr.push((Instr::Mul(*o, vec![*o, *x]), *c));
                    }
                }
                _ => new_instr.push((x.clone(), *c)),
            }
        }

        self.instructions = new_instr;

        let mut constants = vec![];
        for c in &self.stack[self.param_count..self.reserved_indices] {
            if v.duplicate_constants() {
                for _ in 0..v.get_dimension() {
                    constants.push(c.clone());
                }
            } else {
                constants.push(c.clone());
                for _ in 1..v.get_dimension() {
                    constants.push(T::default());
                }
            }
        }

        let mut slot_map = HashMap::default();
        for x in 0..self.reserved_indices {
            slot_map.insert(x, x * v.get_dimension()); // set the start of the vector
        }

        self.param_count *= v.get_dimension();
        self.reserved_indices *= v.get_dimension();
        macro_rules! get_slot {
            ($i:expr) => {
                if $i < self.param_count {
                    Slot::Param($i)
                } else if $i < self.reserved_indices {
                    Slot::Const($i - self.param_count)
                } else {
                    Slot::Temp($i - self.reserved_indices)
                }
            };
        }

        let mut ins = InstructionList {
            instructions: vec![],
            constants,
            unknown_constants,
            dim: v.get_dimension(),
        };

        #[derive(Clone)]
        enum ComponentDispatch {
            Direct(usize),
            Call {
                fn_index: usize,
                used_inputs: Vec<usize>,
            },
        }
        let dim = v.get_dimension();
        // Pre-compute the intersection of guaranteed-zero argument components across
        // all call sites of each shared body so every callee emits at most one
        // specialization (preventing code-size multiplication when orientations pass
        // slightly different subsets of extra zeros).
        let mut common_zero_masks: HashMap<usize, Option<Vec<(usize, usize)>>> = HashMap::default();
        if self.external_fns.iter().any(|e| e.body.is_some()) {
            let orig_reserved = self.reserved_indices / dim;
            let mut slot_zeros = vec![vec![false; dim]; self.stack.len()];
            for s in 0..orig_reserved {
                let slot = get_slot!(slot_map[&s]);
                for k in 0..dim {
                    let comp = slot.index(k);
                    slot_zeros[s][k] = match function_zero_components {
                        Some(zeros) => v.is_zero_slot_in_function(&comp, &ins, zeros),
                        None => v.is_zero_slot(&comp, &ins),
                    };
                }
            }
            for (instr, _) in &self.instructions {
                match instr {
                    Instr::Add(o, args) => {
                        let next: Vec<bool> = (0..dim)
                            .map(|k| args.iter().all(|a| slot_zeros[*a][k]))
                            .collect();
                        slot_zeros[*o] = next;
                    }
                    Instr::Mul(o, args) => {
                        if args.iter().any(|a| slot_zeros[*a].iter().all(|&z| z)) {
                            slot_zeros[*o].fill(true);
                        } else {
                            let zero_primal = args.iter().any(|a| slot_zeros[*a][0]);
                            let const_derivs = !v.duplicate_constants()
                                && args.iter().all(|a| (1..dim).all(|k| slot_zeros[*a][k]));
                            slot_zeros[*o][0] = zero_primal;
                            for k in 1..dim {
                                slot_zeros[*o][k] = const_derivs;
                            }
                        }
                    }
                    Instr::Pow(o, a, _) | Instr::BuiltinFun(o, _, a) => {
                        let const_derivs =
                            !v.duplicate_constants() && (1..dim).all(|k| slot_zeros[*a][k]);
                        slot_zeros[*o][0] = false;
                        for k in 1..dim {
                            slot_zeros[*o][k] = const_derivs;
                        }
                    }
                    Instr::Powf(o, a, b) => {
                        let const_derivs = !v.duplicate_constants()
                            && (1..dim).all(|k| slot_zeros[*a][k] && slot_zeros[*b][k]);
                        slot_zeros[*o][0] = false;
                        for k in 1..dim {
                            slot_zeros[*o][k] = const_derivs;
                        }
                    }
                    Instr::Join(o, _, a, b) => {
                        let next: Vec<bool> = (0..dim)
                            .map(|k| slot_zeros[*a][k] && slot_zeros[*b][k])
                            .collect();
                        slot_zeros[*o] = next;
                    }
                    Instr::ExternalFun(o, f, a) => {
                        if self.external_fns[*f].body.is_some() {
                            let mut call_mask = Vec::new();
                            for (arg_pos, x) in a.iter().enumerate() {
                                for k in 0..dim {
                                    if slot_zeros[*x][k] {
                                        call_mask.push((arg_pos, k));
                                    }
                                }
                            }
                            common_zero_masks
                                .entry(*f)
                                .and_modify(|existing| {
                                    if let Some(mask) = existing {
                                        mask.retain(|item| call_mask.binary_search(item).is_ok());
                                    }
                                })
                                .or_insert(Some(call_mask));
                        }
                        let const_derivs = !v.duplicate_constants()
                            && a.iter().all(|x| (1..dim).all(|k| slot_zeros[*x][k]));
                        slot_zeros[*o][0] = false;
                        for k in 1..dim {
                            slot_zeros[*o][k] = const_derivs;
                        }
                    }
                    Instr::IfElse(_, _) | Instr::Goto(_) | Instr::Label(_) => {}
                }
            }
        }
        let mut generated_functions = HashMap::default();
        let mut shared_functions: HashMap<usize, (Vec<ComponentDispatch>, Vec<Slot>)> =
            HashMap::default();
        let mut next_label = self
            .instructions
            .iter()
            .filter_map(|(i, _)| match i {
                Instr::Label(l) => Some(l.0 + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0);

        for (i, _sc) in self.instructions.drain(..) {
            let (o, instr) = match i {
                Instr::Add(o, args) | Instr::Mul(o, args) if args.len() == 1 => {
                    (o, VectorInstruction::Assign(get_slot!(slot_map[&args[0]])))
                }
                Instr::Add(o, a) => (
                    o,
                    VectorInstruction::Add(get_slot!(slot_map[&a[0]]), get_slot!(slot_map[&a[1]])),
                ),
                Instr::Mul(o, a) => (
                    o,
                    VectorInstruction::Mul(get_slot!(slot_map[&a[0]]), get_slot!(slot_map[&a[1]])),
                ),
                Instr::Pow(o, a, e) => (o, VectorInstruction::Pow(get_slot!(slot_map[&a]), e)),
                Instr::Powf(o, b, e) => (
                    o,
                    VectorInstruction::Powf(get_slot!(slot_map[&b]), get_slot!(slot_map[&e])),
                ),
                Instr::BuiltinFun(o, f, a) => {
                    (o, VectorInstruction::BuiltinFun(f, get_slot!(slot_map[&a])))
                }
                Instr::ExternalFun(o, f, a) => {
                    if let Some(body) = &self.external_fns[f].body {
                        let mask_key = common_zero_masks
                            .get(&f)
                            .and_then(|m| m.as_ref())
                            .cloned()
                            .unwrap_or_default();
                        let (dispatches, constants) = match shared_functions.entry(f) {
                            Entry::Occupied(entry) => entry.into_mut(),
                            Entry::Vacant(entry) => {
                                let key = (Arc::as_ptr(body) as usize, mask_key.clone());
                                if !bodies.contains_key(&key) {
                                    let mut external_fns = self.external_fns[..f].to_vec();
                                    // The function's existing constants are captured
                                    // parameters. They are resolved in the root, not
                                    // in this temporary evaluator's empty constant pool.
                                    for external in &mut external_fns {
                                        external.constant_index = None;
                                    }
                                    let zero_set: HashSet<(usize, usize)> =
                                        mask_key.iter().copied().collect();
                                    let evaluator = ExpressionEvaluator {
                                        stack: vec![T::default(); body.stack_size],
                                        param_count: body.param_count,
                                        reserved_indices: body.param_count,
                                        instructions: body.instructions.clone(),
                                        result_indices: vec![body.result_index],
                                        external_fns,
                                        settings: self.settings.clone(),
                                        function_stacks: FunctionStacks::new(),
                                    }
                                    .vectorize_impl(v, bodies, Some(&zero_set))?;
                                    bodies.insert(key.clone(), evaluator);
                                }
                                let generated = &bodies[&key];
                                let (constants, function_indices) = generated.import_context(
                                    &mut ins,
                                    &mut new_external_fns,
                                    |ins, value| v.import_scalar_constant(value, ins),
                                );
                                let mut dispatches = Vec::with_capacity(dim);
                                for component in 0..dim {
                                    let mut evaluator = generated.clone();
                                    let used_inputs = evaluator.retain_vector_component(component);
                                    let direct_src = match evaluator.instructions.as_slice() {
                                        [] => Some(evaluator.result_indices[0]),
                                        [(Instr::Add(out, args), _)]
                                        | [(Instr::Mul(out, args), _)]
                                            if *out == evaluator.result_indices[0]
                                                && args.len() == 1
                                                && args[0] < evaluator.reserved_indices =>
                                        {
                                            Some(args[0])
                                        }
                                        _ => None,
                                    };
                                    if let Some(src) = direct_src {
                                        dispatches
                                            .push(ComponentDispatch::Direct(used_inputs[src]));
                                        continue;
                                    }
                                    // Exported functions are identified by symbol and
                                    // tags. Distinguish components and vectorization
                                    // rules, including different Dual shapes with the
                                    // same dimension, when exporting or merging.
                                    let mut signature =
                                        std::collections::hash_map::DefaultHasher::new();
                                    evaluator.instructions.hash(&mut signature);
                                    evaluator.reserved_indices.hash(&mut signature);
                                    evaluator.result_indices.hash(&mut signature);
                                    evaluator.external_fns.hash(&mut signature);
                                    let signature = signature.finish();
                                    let mut tags = self.external_fns[f].tags.clone();
                                    tags.push(signature.into());
                                    tags.push(component.into());
                                    for (instruction, _) in &mut evaluator.instructions {
                                        if let Instr::ExternalFun(_, function, _) = instruction {
                                            *function = function_indices[*function];
                                        }
                                    }
                                    let external = ExternalFunctionContainer::with_body(
                                        self.external_fns[f].symbol,
                                        tags,
                                        Arc::new(FunctionBody {
                                            instructions: evaluator.instructions,
                                            // Newly generated constants are explicit
                                            // scalar captures after the flattened inputs.
                                            param_count: evaluator.reserved_indices,
                                            result_index: evaluator.result_indices[0],
                                            stack_size: evaluator.stack.len(),
                                        }),
                                    );
                                    let index = new_external_fns
                                        .iter()
                                        .position(|f| f == &external)
                                        .unwrap_or_else(|| {
                                            new_external_fns.push(external);
                                            new_external_fns.len() - 1
                                        });
                                    dispatches.push(ComponentDispatch::Call {
                                        fn_index: index,
                                        used_inputs,
                                    });
                                }
                                entry.insert((dispatches, constants))
                            }
                        };
                        let full_args = a
                            .iter()
                            .flat_map(|x| {
                                let slot = get_slot!(slot_map[x]);
                                (0..dim).map(move |k| slot.index(k))
                            })
                            .chain(constants.iter().copied())
                            .collect::<Vec<_>>();
                        for dispatch in dispatches {
                            match dispatch {
                                ComponentDispatch::Direct(orig_idx) => {
                                    ins.add(VectorInstruction::Assign(full_args[*orig_idx]));
                                }
                                ComponentDispatch::Call {
                                    fn_index,
                                    used_inputs,
                                } => {
                                    let call_args =
                                        used_inputs.iter().map(|&idx| full_args[idx]).collect();
                                    ins.add(VectorInstruction::ExternalFun(*fn_index, call_args));
                                }
                            }
                        }
                        slot_map.insert(o, ins.instructions.len() + self.reserved_indices - dim);
                        continue;
                    }
                    if !external_fn_index_map.contains_key(&(self.external_fns[f].clone(), 0)) {
                        let external = &self.external_fns[f];
                        let generated = match generated_functions.entry((f, a.len())) {
                            Entry::Occupied(entry) => entry.into_mut(),
                            Entry::Vacant(entry) => {
                                let evaluator = v.vectorize_function(external.symbol, &external.tags, a.len())?
                                    .ok_or_else(|| format!(
                                        "To vectorize the function '{0}', the symbol '{0}_v' must be defined that takes the vector index as an additional tag",
                                        external.symbol.get_name()
                                    ))?;
                                if evaluator.param_count != a.len() * v.get_dimension()
                                    || evaluator.result_indices.len() != v.get_dimension()
                                {
                                    return Err(format!(
                                        "Generated vector function '{}' has incompatible input/output dimensions",
                                        external.symbol
                                    ));
                                }
                                entry.insert(evaluator)
                            }
                        };
                        let args = a
                            .iter()
                            .flat_map(|x| {
                                let slot = get_slot!(slot_map[x]);
                                (0..v.get_dimension()).map(move |k| slot.index(k))
                            })
                            .collect::<Vec<_>>();
                        let results = generated.inline_instructions(
                            &args,
                            &mut ins,
                            &mut new_external_fns,
                            &mut next_label,
                            |ins, value| v.import_scalar_constant(value, ins),
                        );
                        // Keep the components contiguous, as required by slot_map.
                        for result in results {
                            ins.add(VectorInstruction::Assign(result));
                        }
                        slot_map.insert(
                            o,
                            ins.instructions.len() + self.reserved_indices - v.get_dimension(),
                        );
                        continue;
                    }
                    let mut results = vec![];
                    for j in 0..v.get_dimension() {
                        let Some(index) =
                            external_fn_index_map.get(&(self.external_fns[f].clone(), j))
                        else {
                            return Err(format!(
                                "No external function mapping found for function '{}' with index {}",
                                self.external_fns[f], j
                            ));
                        };

                        // call with flattened arguments and pass all previously computed components
                        let r = ins.add(VectorInstruction::ExternalFun(
                            *index,
                            a.iter()
                                .map(|x| get_slot!(slot_map[x]))
                                .flat_map(|x| (0..v.get_dimension()).map(move |k| x.index(k)))
                                .chain(results.iter().cloned())
                                .collect(),
                        ));
                        results.push(r);
                    }

                    slot_map.insert(
                        o,
                        ins.instructions.len() + self.reserved_indices - v.get_dimension(),
                    );
                    continue;
                }
                Instr::Goto(l) => {
                    ins.instructions.push(VectorInstruction::Goto(l));
                    continue;
                }
                Instr::Label(l) => {
                    ins.instructions.push(VectorInstruction::Label(l));
                    continue;
                }
                Instr::IfElse(c, l) => {
                    ins.instructions
                        .push(VectorInstruction::IfElse(get_slot!(slot_map[&c]), l));
                    continue;
                }
                Instr::Join(o, c, t, f) => (
                    o,
                    VectorInstruction::Join(
                        get_slot!(slot_map[&c]),
                        get_slot!(slot_map[&t]),
                        get_slot!(slot_map[&f]),
                    ),
                ),
            };

            let r = match function_zero_components {
                Some(zeros) => v.map_instruction_in_function_with_zeros(&instr, &mut ins, zeros),
                None => v.map_instruction(&instr, &mut ins),
            };
            assert_eq!(r.len(), v.get_dimension());
            for ii in r {
                ins.add(ii);
            }

            slot_map.insert(
                o,
                ins.instructions.len() + self.reserved_indices - v.get_dimension(),
            );
        }

        let results = self
            .result_indices
            .iter()
            .flat_map(|index| {
                let slot = get_slot!(slot_map[index]);
                (0..v.get_dimension()).map(move |component| slot.index(component))
            })
            .collect();
        let mut evaluator = Self::from_instruction_list(
            self.param_count,
            ins,
            new_external_fns,
            results,
            self.settings,
        );
        if function_zero_components.is_some() {
            evaluator.optimize_instructions();
        } else {
            evaluator.remove_common_pairs();
        }
        evaluator.optimize_stack();
        evaluator.fix_labels();
        Ok(evaluator)
    }
}

/// A trait to define how to vectorize coefficients and instructions.
/// Every slot is mapped to `n` slots and every instruction is mapped to `n` instructions, where `n` is the dimension.
pub trait Vectorize<T> {
    /// Return `true` if the constants are duplicated across the vector dimension, and
    /// `false` if each constant only appears in the first slot and has zeros for all other slots.
    fn duplicate_constants(&self) -> bool;

    /// Import an already-generated scalar constant, without vectorizing it again.
    /// The returned slot must be a [`Slot::Const`] holding `value`. Implementations
    /// may reuse an existing literal constant. Registered constants are imported
    /// separately so equal placeholders cannot merge distinct symbolic values.
    ///
    /// The default keeps a separate vector-sized storage group for each scalar,
    /// preserving compatibility with vectorizers over types without equality.
    fn import_scalar_constant(&self, value: T, instructions: &mut InstructionList<T>) -> Slot
    where
        T: Default + Clone,
    {
        instructions.push_scalar_constant(value)
    }

    /// Map an instruction applied to a vector of slots (components accessible with [Slot::index])
    /// to a vector of instructions of [Vectorize::get_dimension] length.
    fn map_instruction(
        &self,
        instr: &VectorInstruction,
        instr_addr: &mut InstructionList<T>,
    ) -> Vec<VectorInstruction>;

    /// Map an instruction in a shared function body. Parameter indices here
    /// refer to that function's arguments and captures, not the root inputs.
    /// Override this when root-parameter assumptions affect instruction mapping.
    fn map_instruction_in_function(
        &self,
        instr: &VectorInstruction,
        instr_addr: &mut InstructionList<T>,
    ) -> Vec<VectorInstruction> {
        self.map_instruction(instr, instr_addr)
    }

    /// Map an instruction in a shared function body whose parameter components
    /// listed in `zero_components` (`(arg_index, component_index)`) are known
    /// to evaluate to zero at the call site.
    fn map_instruction_in_function_with_zeros(
        &self,
        instr: &VectorInstruction,
        instr_addr: &mut InstructionList<T>,
        _zero_components: &HashSet<(usize, usize)>,
    ) -> Vec<VectorInstruction> {
        self.map_instruction_in_function(instr, instr_addr)
    }

    /// Return whether `slot` is statically known to evaluate to zero in the
    /// root scope.
    fn is_zero_slot(&self, _slot: &Slot, _instr_addr: &InstructionList<T>) -> bool {
        false
    }

    /// Return whether `slot` is statically known to evaluate to zero inside a
    /// shared function body given its known-zero parameter components.
    fn is_zero_slot_in_function(
        &self,
        _slot: &Slot,
        _instr_addr: &InstructionList<T>,
        _zero_components: &HashSet<(usize, usize)>,
    ) -> bool {
        false
    }

    /// Get the dimension of the vectorization.
    fn get_dimension(&self) -> usize;

    /// Generate a scalar evaluator whose inputs and outputs are flattened vector
    /// components. Called for external functions without an explicit `_v` symbol.
    /// Return `None` if automatic vectorization is not supported.
    fn vectorize_function(
        &self,
        _symbol: Symbol,
        _tags: &[Atom],
        _argument_count: usize,
    ) -> Result<Option<ExpressionEvaluator<T>>, String> {
        Ok(None)
    }
}

/// A dualizer that maps coefficients and instructions to dual number components.
///
/// You can specify which components of the dual numbers are always zero
/// by providing a list of `(component index, dual index)` pairs in the constructor.
pub struct Dualizer<T: DualNumberStructure> {
    dual: Arc<T>,
    zero_components: HashSet<(usize, usize)>, // component, index
}

impl<T: DualNumberStructure> Dualizer<T> {
    /// Create a new dualizer for the given dual number structure.
    /// You can specify which components are always zero
    /// by providing a list of `(component index, dual index)` pairs.
    pub fn new(dual: T, zero_components_per_parameter: Vec<(usize, usize)>) -> Self {
        Self {
            dual: Arc::new(dual),
            zero_components: zero_components_per_parameter.into_iter().collect(),
        }
    }

    fn is_zero_slot_with_zeros(
        dim: usize,
        zero_components: &HashSet<(usize, usize)>,
        slot: &Slot,
        instrs: &InstructionList<Complex<Rational>>,
    ) -> bool {
        let mut cur = *slot;
        loop {
            if instrs.is_zero(&cur) {
                return true;
            }
            match cur {
                Slot::Param(x) => {
                    return zero_components.contains(&(x / dim, x % dim));
                }
                Slot::Temp(t) => match instrs.instructions.get(t) {
                    Some(VectorInstruction::Assign(src)) => cur = *src,
                    Some(VectorInstruction::Join(_, a, b)) => {
                        return Self::is_zero_slot_with_zeros(dim, zero_components, a, instrs)
                            && Self::is_zero_slot_with_zeros(dim, zero_components, b, instrs);
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
    }
}

impl<T: DualNumberStructure> Vectorize<Complex<Rational>> for Dualizer<T> {
    fn duplicate_constants(&self) -> bool {
        false
    }

    fn import_scalar_constant(
        &self,
        value: Complex<Rational>,
        instructions: &mut InstructionList<Complex<Rational>>,
    ) -> Slot {
        instructions.add_constant_in_first_component(value)
    }

    fn map_instruction_in_function(
        &self,
        instr: &VectorInstruction,
        instr_addr: &mut InstructionList<Complex<Rational>>,
    ) -> Vec<VectorInstruction> {
        Self {
            dual: self.dual.clone(),
            zero_components: HashSet::default(),
        }
        .map_instruction(instr, instr_addr)
    }

    fn map_instruction_in_function_with_zeros(
        &self,
        instr: &VectorInstruction,
        instr_addr: &mut InstructionList<Complex<Rational>>,
        zero_components: &HashSet<(usize, usize)>,
    ) -> Vec<VectorInstruction> {
        Self {
            dual: self.dual.clone(),
            zero_components: zero_components.clone(),
        }
        .map_instruction(instr, instr_addr)
    }

    fn is_zero_slot(&self, slot: &Slot, instr_addr: &InstructionList<Complex<Rational>>) -> bool {
        Self::is_zero_slot_with_zeros(
            self.get_dimension(),
            &self.zero_components,
            slot,
            instr_addr,
        )
    }

    fn is_zero_slot_in_function(
        &self,
        slot: &Slot,
        instr_addr: &InstructionList<Complex<Rational>>,
        zero_components: &HashSet<(usize, usize)>,
    ) -> bool {
        Self::is_zero_slot_with_zeros(self.get_dimension(), zero_components, slot, instr_addr)
    }

    fn vectorize_function(
        &self,
        symbol: Symbol,
        tags: &[Atom],
        argument_count: usize,
    ) -> Result<Option<ExpressionEvaluator<Complex<Rational>>>, String> {
        let shape = self.dual.get_shape();
        let dim = shape.len();
        let indices = shape
            .iter()
            .enumerate()
            .map(|(i, s)| (*s, i))
            .collect::<HashMap<_, _>>();
        let mut parameters = Vec::with_capacity(argument_count * dim);
        let mut index = 0usize;
        let parameter_symbol = dual_arg_symbol();
        while parameters.len() < argument_count * dim {
            let parameter = crate::function!(parameter_symbol, index);
            index += 1;
            // Tags are constants and must not capture an internal parameter.
            if !tags.iter().any(|tag| tag.contains(&parameter)) {
                parameters.push(parameter);
            }
        }
        let variables = parameters
            .iter()
            .cloned()
            .map(|p| Indeterminate::try_from(p).unwrap())
            .collect::<Vec<_>>();
        let mut function = crate::atom::FunctionBuilder::new(symbol);
        for tag in tags {
            function = function.add_arg(tag);
        }
        for args in parameters.chunks(dim) {
            function = function.add_arg(&args[0]);
        }
        let mut components = vec![Atom::new(); dim];
        components[0] = function.finish();

        // Components are Taylor coefficients. For a component alpha, choose
        // beta = alpha - e_i and apply the total derivative D_i to c_beta:
        // D_i = sum_(arg,gamma) (gamma_i + 1) a_(arg,gamma+e_i) d/da_(arg,gamma).
        // Dividing by alpha_i restores the Taylor factorial convention.
        let mut order = (1..dim).collect::<Vec<_>>();
        order.sort_by_key(|i| shape[*i].iter().sum::<usize>());
        for component in order {
            let alpha = shape[component];
            let axis = alpha
                .iter()
                .position(|p| *p > 0)
                .ok_or("Dual shape has a non-leading scalar component")?;
            let mut beta = alpha.to_vec();
            beta[axis] -= 1;
            let parent = &components[*indices
                .get(beta.as_slice())
                .ok_or("Dual shape is not ancestor-closed")?];
            let mut derivative = Atom::new();
            for (j, gamma) in shape.iter().enumerate() {
                let mut successor = gamma.to_vec();
                successor[axis] += 1;
                let Some(&next) = indices.get(successor.as_slice()) else {
                    continue;
                };
                for argument in 0..argument_count {
                    derivative += parent.derivative(&variables[argument * dim + j])
                        * &parameters[argument * dim + next]
                        * Atom::num(successor[axis]);
                }
            }
            components[component] = derivative / Atom::num(alpha[axis]);
            if components[component].contains_symbol(Symbol::DERIVATIVE) {
                return Err(format!(
                    "Cannot automatically dualize '{}': no explicit derivative for component {:?}: {}",
                    symbol.get_name(),
                    alpha,
                    components[component]
                ));
            }
        }
        let evaluator = Atom::evaluator_multiple(&components, &parameters)
            .build()
            .map_err(|e| format!("Cannot automatically dualize '{}': {e}", symbol.get_name()))?;
        Ok(Some(evaluator))
    }

    fn map_instruction(
        &self,
        i: &VectorInstruction,
        instrs: &mut InstructionList<Complex<Rational>>,
    ) -> Vec<VectorInstruction> {
        fn is_zero<T: DualNumberStructure>(
            a: &Slot,
            dualizer: &Dualizer<T>,
            instrs: &InstructionList<Complex<Rational>>,
        ) -> bool {
            Dualizer::<T>::is_zero_slot_with_zeros(
                dualizer.get_dimension(),
                &dualizer.zero_components,
                a,
                instrs,
            )
        }

        fn canonical_zero(instrs: &mut InstructionList<Complex<Rational>>) -> Slot {
            instrs.add_repeated_constant(Complex::new_zero())
        }

        fn scalar_add<T: DualNumberStructure>(
            a: &Slot,
            b: &Slot,
            dualizer: &Dualizer<T>,
            instrs: &mut InstructionList<Complex<Rational>>,
        ) -> Slot {
            if is_zero(a, dualizer, instrs) {
                if is_zero(b, dualizer, instrs) {
                    canonical_zero(instrs)
                } else {
                    *b
                }
            } else if is_zero(b, dualizer, instrs) {
                *a
            } else {
                instrs.add(VectorInstruction::Add(*a, *b))
            }
        }

        fn scalar_yield_add<T: DualNumberStructure>(
            a: &Slot,
            b: &Slot,
            dualizer: &Dualizer<T>,
            instrs: &mut InstructionList<Complex<Rational>>,
        ) -> VectorInstruction {
            if is_zero(a, dualizer, instrs) {
                if is_zero(b, dualizer, instrs) {
                    VectorInstruction::Assign(canonical_zero(instrs))
                } else {
                    VectorInstruction::Assign(*b)
                }
            } else if is_zero(b, dualizer, instrs) {
                VectorInstruction::Assign(*a)
            } else {
                VectorInstruction::Add(*a, *b)
            }
        }

        fn scalar_mul<T: DualNumberStructure>(
            a: &Slot,
            b: &Slot,
            dualizer: &Dualizer<T>,
            instrs: &mut InstructionList<Complex<Rational>>,
        ) -> Slot {
            if is_zero(a, dualizer, instrs) || is_zero(b, dualizer, instrs) {
                canonical_zero(instrs)
            } else if instrs.is_one(b) {
                *a
            } else if instrs.is_one(a) {
                *b
            } else {
                instrs.add(VectorInstruction::Mul(*a, *b))
            }
        }

        fn scalar_yield_mul<T: DualNumberStructure>(
            a: &Slot,
            b: &Slot,
            dualizer: &Dualizer<T>,
            instrs: &mut InstructionList<Complex<Rational>>,
        ) -> VectorInstruction {
            if is_zero(a, dualizer, instrs) || is_zero(b, dualizer, instrs) {
                VectorInstruction::Assign(canonical_zero(instrs))
            } else if instrs.is_one(b) {
                VectorInstruction::Assign(*a)
            } else if instrs.is_one(a) {
                VectorInstruction::Assign(*b)
            } else {
                VectorInstruction::Mul(*a, *b)
            }
        }

        fn rescale<T: DualNumberStructure>(
            a: &[Slot],
            c: &Slot,
            dualizer: &Dualizer<T>,
            instrs: &mut InstructionList<Complex<Rational>>,
        ) -> Vec<Slot> {
            a.iter()
                .map(|x| scalar_mul(x, c, dualizer, instrs))
                .collect()
        }

        fn add<T: DualNumberStructure>(
            a: &[Slot],
            b: &[Slot],
            dualizer: &Dualizer<T>,
            instrs: &mut InstructionList<Complex<Rational>>,
        ) -> Vec<Slot> {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| scalar_add(x, y, dualizer, instrs))
                .collect()
        }

        fn mul<T: DualNumberStructure>(
            a: &[Slot],
            b: &[Slot],
            table: &[(usize, usize, usize)],
            dualizer: &Dualizer<T>,
            instrs: &mut InstructionList<Complex<Rational>>,
        ) -> Vec<Slot> {
            let mut current_index = vec![];
            for j in 0..a.len() {
                current_index.push(scalar_mul(&a[j], &b[0], dualizer, instrs));
            }

            for (si, oi, index) in table.iter() {
                let tmp = scalar_mul(&a[*si], &b[*oi], dualizer, instrs);
                current_index[*index] = scalar_add(&current_index[*index], &tmp, dualizer, instrs);
            }
            current_index
        }

        let mult_table = self.dual.get_multiplication_table();

        match i {
            VectorInstruction::Add(a, b) => (0..self.dual.get_len())
                .map(|j| scalar_yield_add(&a.index(j), &b.index(j), self, instrs))
                .collect(),
            VectorInstruction::Mul(a, b) => {
                let mut current_index = vec![];
                for j in 0..self.dual.get_len() {
                    current_index.push(scalar_mul(&a.index(j), b, self, instrs));
                }

                for (si, oi, index) in self.dual.get_multiplication_table().iter() {
                    let tmp = scalar_mul(&a.index(*si), &b.index(*oi), self, instrs);
                    current_index[*index] = scalar_add(&current_index[*index], &tmp, self, instrs);
                }

                current_index
                    .iter()
                    .map(|x| VectorInstruction::Assign(*x))
                    .collect()
            }
            VectorInstruction::BuiltinFun(f, a) => match f.get_id() {
                Symbol::SQRT_ID => {
                    if (1..self.dual.get_len()).all(|j| is_zero(&a.index(j), self, instrs)) {
                        let zero = canonical_zero(instrs);
                        let mut out = Vec::with_capacity(self.dual.get_len());
                        out.push(VectorInstruction::BuiltinFun(*f, *a));
                        out.resize_with(self.dual.get_len(), || VectorInstruction::Assign(zero));
                        return out;
                    }
                    let e = instrs.add(VectorInstruction::BuiltinFun(*f, *a));
                    let norm = instrs.add(VectorInstruction::Pow(*a, -1)); // TODO: check 0?

                    let zero = instrs.add_repeated_constant(Complex::new_zero());
                    let mut r = vec![zero];
                    r.extend(
                        (1..self.dual.get_len())
                            .map(|j| scalar_mul(&a.index(j), &norm, self, instrs)),
                    );

                    let one =
                        instrs.add_constant_in_first_component(Complex::from(Rational::one()));

                    let mut accum = (0..self.dual.get_len())
                        .map(|j| one.index(j))
                        .collect::<Vec<_>>();
                    let mut res = (0..self.dual.get_len())
                        .map(|j| one.index(j))
                        .collect::<Vec<_>>();
                    let mut num = Complex::from(Rational::one());

                    let mut scale = 1;
                    for p in 1..self.dual.get_max_depth() + 1 {
                        scale *= p;
                        num = num.clone() * (num.from_usize(2).inv() - &num.from_usize(p - 1));
                        accum = mul(&accum, &r, mult_table, self, instrs);

                        let c = instrs
                            .add_constant_in_first_component(&num * &num.from_usize(scale).inv());

                        res = add(&res, &rescale(&accum, &c, self, instrs), self, instrs);
                    }

                    res.iter()
                        .map(|x| scalar_yield_mul(x, &e, self, instrs))
                        .collect()
                }
                Symbol::EXP_ID => {
                    if (1..self.dual.get_len()).all(|j| is_zero(&a.index(j), self, instrs)) {
                        let zero = canonical_zero(instrs);
                        let mut out = Vec::with_capacity(self.dual.get_len());
                        out.push(VectorInstruction::BuiltinFun(*f, *a));
                        out.resize_with(self.dual.get_len(), || VectorInstruction::Assign(zero));
                        return out;
                    }
                    let e = instrs.add(VectorInstruction::BuiltinFun(*f, *a));

                    let one =
                        instrs.add_constant_in_first_component(Complex::from(Rational::one()));

                    let mut accum = (0..self.dual.get_len())
                        .map(|j| one.index(j))
                        .collect::<Vec<_>>();
                    let mut res = (0..self.dual.get_len())
                        .map(|j| one.index(j))
                        .collect::<Vec<_>>();

                    let zero = instrs.add_repeated_constant(Complex::new_zero());
                    let mut r = vec![zero];
                    r.extend((1..self.dual.get_len()).map(|j| a.index(j)));
                    let mut scale = Complex::from(Rational::one());
                    for p in 0..self.dual.get_max_depth() {
                        scale *= Rational::from(p + 1);
                        accum = mul(&accum, &r, mult_table, self, instrs);

                        let c = instrs.add_constant_in_first_component(scale.inv());

                        res = add(&res, &rescale(&accum, &c, self, instrs), self, instrs);
                    }

                    res.iter()
                        .map(|x| scalar_yield_mul(x, &e, self, instrs))
                        .collect()
                }
                Symbol::LOG_ID => {
                    if (1..self.dual.get_len()).all(|j| is_zero(&a.index(j), self, instrs)) {
                        let zero = canonical_zero(instrs);
                        let mut out = Vec::with_capacity(self.dual.get_len());
                        out.push(VectorInstruction::BuiltinFun(*f, *a));
                        out.resize_with(self.dual.get_len(), || VectorInstruction::Assign(zero));
                        return out;
                    }
                    let e = instrs.add(VectorInstruction::BuiltinFun(*f, *a));

                    let norm = instrs.add(VectorInstruction::Pow(*a, -1)); // TODO: check 0?

                    let zero = instrs.add_repeated_constant(Complex::new_zero());
                    let mut r = vec![zero];
                    r.extend(
                        (1..self.dual.get_len())
                            .map(|j| scalar_mul(&a.index(j), &norm, self, instrs)),
                    );

                    let mut accum = r.clone();

                    let mut res = (0..self.dual.get_len()).map(|_| zero).collect::<Vec<_>>();
                    res[0] = e;

                    let mut scale = Complex::from(Rational::from(-1));
                    for p in 1..self.dual.get_max_depth() + 1 {
                        scale *= Rational::from(-1);

                        let c = instrs
                            .add_constant_in_first_component((&scale * Rational::from(p)).inv());

                        res = add(&res, &rescale(&accum, &c, self, instrs), self, instrs);
                        accum = mul(&accum, &r, mult_table, self, instrs);
                    }

                    res.iter().map(|x| VectorInstruction::Assign(*x)).collect()
                }
                Symbol::SIN_ID => {
                    let s = instrs.add(VectorInstruction::BuiltinFun(*f, *a));
                    let c = instrs.add(VectorInstruction::BuiltinFun(Symbol::COS, *a));

                    let zero = instrs.add_repeated_constant(Complex::new_zero());
                    let mut p = vec![zero];
                    p.extend((1..self.dual.get_len()).map(|j| a.index(j)));

                    let mut e = (0..self.dual.get_len()).map(|_| zero).collect::<Vec<_>>();
                    e[0] = s;

                    let mut sp = p.clone();
                    let mut scale = Complex::from(Rational::one());
                    for i in 1..self.dual.get_max_depth() + 1 {
                        scale *= Rational::from(i);
                        let b = if i % 2 == 1 { c } else { s };

                        let sc = instrs.add_constant_in_first_component(if i % 4 >= 2 {
                            -scale.inv()
                        } else {
                            scale.inv()
                        });

                        let s = rescale(&sp, &scalar_mul(&b, &sc, self, instrs), self, instrs);

                        sp = mul(&sp, &p, mult_table, self, instrs);

                        e = add(&e, &s, self, instrs);
                    }

                    e.iter().map(|x| VectorInstruction::Assign(*x)).collect()
                }
                Symbol::COS_ID => {
                    let s = instrs.add(VectorInstruction::BuiltinFun(Symbol::SIN, *a));
                    let c = instrs.add(VectorInstruction::BuiltinFun(*f, *a));

                    let zero = instrs.add_repeated_constant(Complex::new_zero());
                    let mut p = vec![zero];
                    p.extend((1..self.dual.get_len()).map(|j| a.index(j)));

                    let mut e = (0..self.dual.get_len()).map(|_| zero).collect::<Vec<_>>();
                    e[0] = c;

                    let mut sp = p.clone();
                    let mut scale = Complex::from(Rational::one());
                    for i in 1..self.dual.get_max_depth() + 1 {
                        scale *= Rational::from(i);
                        let b = if i % 2 == 1 { s } else { c };

                        let sc =
                            instrs.add_constant_in_first_component(if (i % 2 == 0) ^ (i % 4 < 2) {
                                -scale.inv()
                            } else {
                                scale.inv()
                            });

                        let s = rescale(&sp, &scalar_mul(&b, &sc, self, instrs), self, instrs);

                        sp = mul(&sp, &p, mult_table, self, instrs);

                        e = add(&e, &s, self, instrs);
                    }

                    e.iter().map(|x| VectorInstruction::Assign(*x)).collect()
                }
                Symbol::ABS_ID => {
                    // Differentiation parameters are real, but their coefficients can
                    // be complex. Reuse the dual product and square root for
                    // |z| = sqrt(z * conj(z)), including higher/mixed components.
                    // Normalize first, preserving the stable scalar norm instead
                    // of squaring a potentially very large or small primal value.
                    let norm = instrs.add(VectorInstruction::BuiltinFun(Symbol::ABS, *a));
                    let inverse = instrs.add(VectorInstruction::Pow(norm, -1));
                    let input = (0..self.dual.get_len())
                        .map(|j| scalar_mul(&a.index(j), &inverse, self, instrs))
                        .collect::<Vec<_>>();
                    let conjugate = input
                        .iter()
                        .map(|slot| instrs.add(VectorInstruction::BuiltinFun(Symbol::CONJ, *slot)))
                        .collect::<Vec<_>>();
                    let mut norm_squared = mul(&input, &conjugate, mult_table, self, instrs);
                    norm_squared[0] =
                        instrs.add_constant_in_first_component(Complex::from(Rational::one()));
                    let adjacent = norm_squared
                        .into_iter()
                        .map(|slot| instrs.add(VectorInstruction::Assign(slot)))
                        .collect::<Vec<_>>();
                    let result = self
                        .map_instruction(
                            &VectorInstruction::BuiltinFun(Symbol::SQRT, adjacent[0]),
                            instrs,
                        )
                        .into_iter()
                        .map(|instruction| instrs.add(instruction))
                        .collect::<Vec<_>>();
                    result
                        .iter()
                        .enumerate()
                        .map(|(j, slot)| {
                            if j == 0 {
                                VectorInstruction::Assign(norm)
                            } else {
                                scalar_yield_mul(slot, &norm, self, instrs)
                            }
                        })
                        .collect()
                }
                Symbol::CONJ_ID => {
                    // assume variables are real
                    (0..self.dual.get_len())
                        .map(|j| VectorInstruction::BuiltinFun(*f, a.index(j)))
                        .collect()
                }
                _ => unimplemented!(
                    "Vectorization not implemented for built-in function {}",
                    f.get_name()
                ),
            },
            VectorInstruction::Pow(a, b) => {
                assert_eq!(*b, -1); // only b = -1 is used in practice
                if (1..self.dual.get_len()).all(|j| is_zero(&a.index(j), self, instrs)) {
                    let zero = canonical_zero(instrs);
                    let mut out = Vec::with_capacity(self.dual.get_len());
                    out.push(VectorInstruction::Pow(*a, -1));
                    out.resize_with(self.dual.get_len(), || VectorInstruction::Assign(zero));
                    return out;
                }
                let a_inv = instrs.add(VectorInstruction::Pow(*a, -1));

                let zero = instrs.add_repeated_constant(Complex::new_zero());
                let mut r = vec![zero];
                r.extend(
                    (1..self.dual.get_len()).map(|j| scalar_mul(&a.index(j), &a_inv, self, instrs)),
                );

                let one = instrs.add_constant_in_first_component(Complex::from(Rational::one()));
                let neg_one =
                    instrs.add_constant_in_first_component(Complex::from(Rational::from(-1)));

                let mut accum = (0..self.dual.get_len())
                    .map(|j| one.index(j))
                    .collect::<Vec<_>>();
                let mut res = (0..self.dual.get_len())
                    .map(|j| one.index(j))
                    .collect::<Vec<_>>();

                for i in 1..self.dual.get_max_depth() + 1 {
                    accum = mul(&accum, &r, mult_table, self, instrs);
                    if i % 2 == 0 {
                        res = add(&res, &accum, self, instrs);
                    } else {
                        res = add(&res, &rescale(&accum, &neg_one, self, instrs), self, instrs);
                    }
                }

                res.iter()
                    .map(|x| scalar_yield_mul(x, &a_inv, self, instrs))
                    .collect()
            }
            VectorInstruction::Powf(b, e) => {
                let input = VectorInstruction::BuiltinFun(Symbol::LOG, *b);
                let log: Vec<_> = self
                    .map_instruction(&input, instrs)
                    .into_iter()
                    .map(|x| instrs.add(x))
                    .collect();
                let e = (0..self.dual.get_len())
                    .map(|j| e.index(j))
                    .collect::<Vec<_>>();
                let r = mul(&log, &e, mult_table, self, instrs);

                // exp needs adjacent slots
                let adjacent: Vec<_> = r
                    .into_iter()
                    .map(|x| instrs.add(VectorInstruction::Assign(x)))
                    .collect();
                let exp_in = VectorInstruction::BuiltinFun(Symbol::EXP, adjacent[0]);
                self.map_instruction(&exp_in, instrs)
            }
            VectorInstruction::Join(c, a, b) => (0..self.dual.get_len())
                .map(|j| VectorInstruction::Join(c.index(0), a.index(j), b.index(j)))
                .collect(),
            VectorInstruction::Assign(a) => (0..self.dual.get_len())
                .map(|j| VectorInstruction::Assign(a.index(j)))
                .collect(),
            VectorInstruction::ExternalFun(_, _)
            | VectorInstruction::Goto(_)
            | VectorInstruction::Label(_)
            | VectorInstruction::IfElse(..) => {
                unreachable!(
                    "Instruction {:?} should not appear inside vectorized instructions",
                    i
                )
            }
        }
    }

    fn get_dimension(&self) -> usize {
        self.dual.get_len()
    }
}

#[cfg(test)]
mod test {
    use numerica::domains::{
        dual::HyperDual,
        float::{Complex, Float},
        rational::Rational,
    };

    use crate::{
        atom::{Atom, AtomCore, EvaluationInfo, Symbol},
        evaluate::{
            Dualizer, FunctionMap, FunctionRegistrationOptions, InliningPolicy, InstructionList,
            Slot, VectorInstruction, Vectorize,
        },
        function, parse, symbol,
    };

    fn dualize(
        expression: &str,
        parameters: &[Atom],
        shape: Vec<Vec<usize>>,
    ) -> super::ExpressionEvaluator<Complex<Rational>> {
        parse!(expression)
            .evaluator(parameters)
            .build()
            .unwrap()
            .vectorize(&Dualizer::new(
                HyperDual::<Complex<Rational>>::new(shape),
                vec![],
            ))
            .unwrap()
    }

    #[test]
    fn automatic_tanh_higher_derivatives() {
        let evaluator = dualize(
            "tanh(x)",
            &[parse!("x")],
            vec![vec![0], vec![1], vec![2], vec![3]],
        );
        let mut real = evaluator.clone().map_coeff(&|r| r.re.to_f64());
        let x = 0.4_f64;
        let value = x.tanh();
        let slope = 1. - value * value;
        let mut out = [0.; 4];
        real.evaluate(&[x, 2., 3., 4.], &mut out);
        let expected = [
            value,
            2. * slope,
            slope * (3. - 4. * value),
            4. * slope - 12. * value * slope + 8. / 3. * slope * (3. * value * value - 1.),
        ];
        for (actual, expected) in out.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
        let mut complex = evaluator.map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
        let z = Complex::new(0.4, 0.2);
        let mut out = [Complex::new(0., 0.); 4];
        complex.evaluate(
            &[
                z,
                Complex::new(1., 0.),
                Complex::new(0., 0.),
                Complex::new(0., 0.),
            ],
            &mut out,
        );
        use crate::domains::float::ElementaryFunctions;
        let expected = z.tanh();
        assert!((out[0] - expected).norm().re < 1e-12);
        assert!(
            (out[1] - (Complex::new(1., 0.) - expected * expected))
                .norm()
                .re
                < 1e-12
        );
    }

    #[test]
    fn automatic_mixed_derivatives_and_multiple_arguments() {
        // Nonstandard component order and nonzero higher input coefficients.
        let shape = vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1], vec![2, 0]];
        let expressions = [
            "atan(x,y)",
            "tanh(x*y)+sinh(x+y)",
            "polygamma(2,x)",
            "polylog(3,x)",
            "bessel_j(2,x)",
            "gamma(x)",
            "erf(x)",
        ];
        let x = symbol!("x");
        let y = symbol!("y");
        for expression in expressions {
            let expr = parse!(expression);
            let mut expected = Atom::evaluator_multiple(
                &[
                    expr.clone(),
                    expr.derivative(y),
                    expr.derivative(x),
                    expr.derivative(x).derivative(y),
                    expr.derivative(x).derivative(x) / 2,
                ],
                &[Atom::from(x), Atom::from(y)],
            )
            .build()
            .unwrap()
            .map_coeff(&|r| r.re.to_f64());
            let mut actual = dualize(expression, &[x.into(), y.into()], shape.clone())
                .map_coeff(&|r| r.re.to_f64());
            let mut a = [0.; 5];
            let mut b = [0.; 5];
            actual.evaluate(&[0.4, 0., 1., 0., 0., 0.7, 1., 0., 0., 0.], &mut a);
            expected.evaluate(&[0.4, 0.7], &mut b);
            for (a, b) in a.into_iter().zip(b) {
                assert!(
                    (a - b).abs() < 1e-10 * b.abs().max(1.),
                    "{expression}: {a} != {b}"
                );
            }
        }
    }

    #[test]
    fn automatic_custom_function_reuses_scalar_output() {
        let f = symbol!(
            "auto_dual_exp",
            der = |f, i, out| {
                if i == 0 {
                    **out = f.to_owned();
                }
            },
            eval = EvaluationInfo::new().register(|args: &[f64]| args[0].exp())
        );
        let x = parse!("x");
        let expression = function!(f, &x);
        let evaluator = expression
            .evaluator(&[x])
            .build()
            .unwrap()
            .vectorize(&Dualizer::new(
                HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1], vec![2]]),
                vec![],
            ))
            .unwrap();
        assert_eq!(evaluator.count_operations().function_calls, 1);
        let mut evaluator = evaluator.map_coeff(&|r| r.re.to_f64());
        let mut out = [0.; 3];
        evaluator.evaluate(&[0.3, 2., 3.], &mut out);
        assert!((out[0] - 0.3_f64.exp()).abs() < 1e-12);
        assert!((out[1] - 2. * out[0]).abs() < 1e-12);
        assert!((out[2] - 5. * out[0]).abs() < 1e-12);
    }

    #[test]
    fn missing_derivatives_report_an_error() {
        let f = symbol!(
            "auto_dual_missing",
            eval = EvaluationInfo::new().register(|args: &[f64]| args[0])
        );
        let x = parse!("x");
        let error = function!(f, &x)
            .evaluator(&[x])
            .build()
            .unwrap()
            .vectorize(&Dualizer::new(
                HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]),
                vec![],
            ))
            .unwrap_err();
        assert!(error.contains("no explicit derivative"), "{error}");
        assert!(error.contains("auto_dual_missing"), "{error}");
    }

    #[test]
    fn explicit_vector_function_still_overrides_generation() {
        let f = symbol!(
            "auto_dual_override",
            eval = EvaluationInfo::new().register(|args: &[f64]| args[0])
        );
        symbol!(
            "auto_dual_override_v",
            eval = EvaluationInfo::new().with_tags(1).register_tagged(|tags| {
                let scalar = tags[0] == 0;
                Box::new(move |args: &[f64]| if scalar { args[0] } else { 7. * args[1] })
            })
        );
        let x = parse!("x");
        let mut evaluator = function!(f, &x)
            .evaluator(&[x])
            .build()
            .unwrap()
            .vectorize(&Dualizer::new(
                HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]),
                vec![],
            ))
            .unwrap()
            .map_coeff(&|r| r.re.to_f64());
        let mut out = [0.; 2];
        evaluator.evaluate(&[3., 2.], &mut out);
        assert_eq!(out, [3., 14.]);
    }

    #[test]
    fn generated_derivatives_preserve_branches_and_labels() {
        let f = symbol!(
            "auto_dual_branch",
            der = |f, i, out| {
                if i == 0 {
                    let x = f.as_fun_view().unwrap().iter().next().unwrap();
                    **out = function!(crate::atom::Symbol::IF, x, x.to_owned() * 2, 0);
                }
            },
            eval = EvaluationInfo::new().register(|args: &[f64]| args[0] * args[0])
        );
        let x = parse!("x");
        let c = parse!("c");
        let expr = function!(
            crate::atom::Symbol::IF,
            &c,
            function!(f, &x),
            function!(f, &x + 1)
        );
        let mut evaluator = expr
            .evaluator(&[c, x])
            .build()
            .unwrap()
            .vectorize(&Dualizer::new(
                HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]),
                vec![],
            ))
            .unwrap()
            .map_coeff(&|r| r.re.to_f64());
        for (c, x, expected) in [
            (1., 0.5, [0.25, 2.]),
            (0., 0.5, [2.25, 6.]),
            (1., 0., [0., 0.]),
        ] {
            let mut out = [0.; 2];
            evaluator.evaluate(&[c, 0., x, 2.], &mut out);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn deep_shared_dual_constants_stay_bounded() {
        let shape = vec![vec![0, 0], vec![1, 0], vec![0, 1], vec![2, 0], vec![1, 1]];
        let build = |depth, inlining| {
            let x = symbol!("dual_pool_x");
            let z = symbol!("dual_pool_z");
            let condition = symbol!("dual_pool_condition");
            let functions: Vec<_> = (0..depth)
                .map(|i| symbol!(format!("dual_pool_function_{i}")))
                .collect();
            let mut map = FunctionMap::new();
            for (index, &function) in functions.iter().enumerate() {
                let body = if index == 0 {
                    Symbol::IF.call((
                        condition,
                        (z.to_atom() + 2).sqrt() + Symbol::PI,
                        z.to_atom().pow(2),
                    ))
                } else {
                    functions[index - 1].call((z,)) + z.to_atom().pow(2)
                };
                map.add_function_with_options(
                    function,
                    vec![z],
                    body,
                    FunctionRegistrationOptions::new().inlining(inlining),
                )
                .unwrap();
            }
            functions[depth - 1]
                .call((x,))
                .evaluator(&[x.to_atom(), condition.to_atom()])
                .function_map(map)
                .build()
                .unwrap()
                .vectorize(&Dualizer::new(HyperDual::<f64>::new(shape.clone()), vec![]))
                .unwrap()
        };
        for depth in [1, 2, 4, 8] {
            let exact = build(depth, InliningPolicy::Never);
            let constants = exact.reserved_indices - exact.param_count;
            // This family introduces the same literals at every level. Its
            // constant pool must not grow by the Dual dimension per level.
            assert!(
                constants <= 64 * shape.len(),
                "depth={depth}, constants={constants}"
            );
            let max_parameters = exact
                .external_fns
                .iter()
                .filter_map(|external| external.body.as_ref().map(|body| body.param_count))
                .max()
                .unwrap();
            assert!(
                max_parameters <= 128 * shape.len(),
                "depth={depth}, captures={max_parameters}"
            );
            eprintln!(
                "shared Dual depth={depth}, constants={constants}, max_parameters={max_parameters}"
            );
            let map = |v: &Complex<Rational>| Complex::new(v.re.to_f64(), v.im.to_f64());
            let mut shared = exact.map_coeff(&map);
            let mut inline = build(depth, InliningPolicy::Always).map_coeff(&map);
            let c = |re, im| Complex::new(re, im);
            for (x, condition) in [(c(0.3, 0.2), 1.), (c(-2., 0.), 0.), (c(1.2, -0.1), 1.)] {
                let input = [
                    x,
                    c(0., 1.),
                    c(1., -0.5),
                    c(0.25, 0.),
                    c(0., 0.5),
                    c(condition, 0.),
                    c(0., 0.),
                    c(0., 0.),
                    c(0., 0.),
                    c(0., 0.),
                ];
                let mut actual = [c(0., 0.); 5];
                let mut expected = actual;
                shared.evaluate(&input, &mut actual);
                inline.evaluate(&input, &mut expected);
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!((actual.re - expected.re).abs() < 1e-11);
                    assert!((actual.im - expected.im).abs() < 1e-11);
                }
            }
        }
    }

    #[test]
    fn imported_registered_constants_keep_distinct_placeholders() {
        let first = symbol!(
            "dual_pool_registered_first",
            eval =
                EvaluationInfo::constant(|_, precision| Ok(Float::with_val(precision, 2).into()))
        );
        let second = symbol!(
            "dual_pool_registered_second",
            eval =
                EvaluationInfo::constant(|_, precision| Ok(Float::with_val(precision, 3).into()))
        );
        let x = symbol!("dual_pool_registered_x");
        let source = (first.to_atom() * x + second + 1)
            .evaluator(&[x.to_atom()])
            .build()
            .unwrap();
        let expected = source.clone().map_coeff_with_prec(
            &|v| Complex::new(v.re.to_multi_prec_float(192), v.im.to_multi_prec_float(192)),
            192,
        );
        let vectorizer = Dualizer::new(HyperDual::<f64>::new(vec![vec![0], vec![1]]), vec![]);
        let mut instructions = InstructionList {
            instructions: vec![],
            constants: vec![],
            unknown_constants: vec![],
            dim: 2,
        };
        let mut functions = vec![];
        let (slots, _) = source.import_context(&mut instructions, &mut functions, |ins, value| {
            vectorizer.import_scalar_constant(value, ins)
        });
        let registered: Vec<_> = functions.iter().filter_map(|f| f.constant_index).collect();
        assert_eq!(registered.len(), 2);
        assert_ne!(registered[0], registered[1]);
        let zero = vectorizer.import_scalar_constant(Complex::default(), &mut instructions);
        assert!(registered.iter().all(|index| zero != Slot::Const(*index)));
        let mut values: Vec<_> = instructions
            .constants
            .iter()
            .map(|v| Complex::new(v.re.to_multi_prec_float(192), v.im.to_multi_prec_float(192)))
            .collect();
        for function in functions {
            if let Some(index) = function.constant_index {
                values[index] = function.evaluate_constant::<Complex<Float>>(192).unwrap();
            }
        }
        for (slot, expected) in slots
            .iter()
            .zip(&expected.stack[expected.param_count..expected.reserved_indices])
        {
            let Slot::Const(index) = slot else {
                unreachable!()
            };
            assert_eq!(&values[*index], expected);
            assert_eq!(values[*index].re.prec(), expected.re.prec());
            assert_eq!(values[*index].im.prec(), expected.im.prec());
        }
    }

    #[test]
    fn scalar_constant_import_keeps_vectorizers_without_equality_supported() {
        #[derive(Clone, Default)]
        struct Value(i32);
        struct Custom;
        impl Vectorize<Value> for Custom {
            fn duplicate_constants(&self) -> bool {
                false
            }
            fn get_dimension(&self) -> usize {
                2
            }
            fn map_instruction(
                &self,
                _: &VectorInstruction,
                _: &mut InstructionList<Value>,
            ) -> Vec<VectorInstruction> {
                unreachable!()
            }
        }
        let mut instructions = InstructionList {
            instructions: vec![],
            constants: vec![],
            unknown_constants: vec![],
            dim: 2,
        };
        assert_eq!(
            Custom.import_scalar_constant(Value(7), &mut instructions),
            Slot::Const(0)
        );
        assert_eq!(instructions.constants[0].0, 7);
        assert_eq!(instructions.constants[1].0, 0);
    }

    #[test]
    fn shared_functions_preserve_captures_branches_and_higher_derivatives() {
        let build = |inlining| {
            let mut functions = FunctionMap::new();
            for (name, arg, expression) in [
                ("dual_shared::inner", "z", "if(c, sqrt(z+2)+pi, z^2)"),
                ("dual_shared::outer", "y", "dual_shared::inner(y)+q*y"),
            ] {
                functions
                    .add_function_with_options(
                        symbol!(name),
                        vec![symbol!(arg)],
                        parse!(expression),
                        FunctionRegistrationOptions::new().inlining(inlining),
                    )
                    .unwrap();
            }
            parse!("dual_shared::outer(x)+dual_shared::outer(x+1)")
                .evaluator(&[parse!("x"), parse!("q"), parse!("c")])
                .function_map(functions)
                .build()
                .unwrap()
                .vectorize(&Dualizer::new(
                    HyperDual::<Complex<Rational>>::new(vec![
                        vec![0, 0],
                        vec![1, 0],
                        vec![0, 1],
                        vec![2, 0],
                        vec![1, 1],
                    ]),
                    vec![],
                ))
                .unwrap()
        };
        let exact = build(InliningPolicy::Never);
        // Each function is shared across both call sites; generated component
        // bodies retain calls to the inner function instead of expanding it.
        assert_eq!(
            exact
                .external_fns
                .iter()
                .filter(|f| f.body.is_some())
                .count(),
            10
        );
        assert!(
            exact
                .external_fns
                .iter()
                .filter_map(|f| f.body.as_ref())
                .any(|body| {
                    body.instructions
                        .iter()
                        .any(|(instr, _)| matches!(instr, super::Instr::ExternalFun(..)))
                })
        );
        let mut shared = exact.map_coeff(&|r| r.re.to_f64());
        let mut inline = build(InliningPolicy::Always).map_coeff(&|r| r.re.to_f64());
        // At x=-2 the square root has singular derivatives, but this branch is
        // inactive. Repeated calls also exercise reuse of body-local stacks.
        for (x, c) in [(0.3, 1.), (-2., 0.), (1.2, 1.)] {
            let inputs = [x, 1., 0., 0., 0., 2., 0., 1., 0., 0., c, 0., 0., 0., 0.];
            let mut a = [0.; 5];
            let mut b = [0.; 5];
            shared.evaluate(&inputs, &mut a);
            inline.evaluate(&inputs, &mut b);
            for (a, b) in a.into_iter().zip(b) {
                assert!((a - b).abs() < 1e-10, "shared {a} != inline {b}");
            }
        }
    }

    #[test]
    fn shared_function_parameters_do_not_inherit_root_zero_assumptions() {
        let mut evaluator = parse!("x+dual_shared_zero::square(y)")
            .evaluator(&[parse!("x"), parse!("y")])
            .add_function_with_options(
                symbol!("dual_shared_zero::square"),
                vec![symbol!("z")],
                parse!("z^2"),
                FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
            )
            .unwrap()
            .build()
            .unwrap()
            .vectorize(&Dualizer::new(
                HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]),
                vec![(0, 1)],
            ))
            .unwrap()
            .map_coeff(&|r| r.re.to_f64());
        let mut out = [0.; 2];
        evaluator.evaluate(&[1., 0., 3., 1.], &mut out);
        assert_eq!(out, [10., 6.]);
    }

    #[test]
    fn shared_vectorized_functions_export_merge_and_serialize() {
        let build = |shape| {
            parse!("dual_shared_merge::f(x,y)")
                .evaluator(&[parse!("x"), parse!("y")])
                .add_function_with_options(
                    symbol!("dual_shared_merge::f"),
                    vec![symbol!("u"), symbol!("v")],
                    parse!("u^2+u*v"),
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap()
                .build()
                .unwrap()
                .vectorize(&Dualizer::new(
                    HyperDual::<Complex<Rational>>::new(shape),
                    vec![],
                ))
                .unwrap()
        };
        let mut evaluator = build(vec![vec![0], vec![1], vec![2]]);
        evaluator
            .merge(build(vec![vec![0, 0], vec![1, 0], vec![0, 1]]), Some(1))
            .unwrap();
        let exported = evaluator.export_instructions();
        let identities = exported
            .sub_evaluators
            .iter()
            .map(|body| (body.symbol, body.tags.clone()))
            .collect::<super::HashSet<_>>();
        assert_eq!(identities.len(), exported.sub_evaluators.len());
        let mut evaluator = evaluator.map_coeff(&|r| r.re.to_f64());
        #[cfg(feature = "bincode")]
        {
            let encoded = bincode::encode_to_vec(&evaluator, bincode::config::standard()).unwrap();
            evaluator = bincode::decode_from_slice_with_context(
                &encoded,
                bincode::config::standard(),
                crate::state::StateMap::default(),
            )
            .unwrap()
            .0;
        }
        let mut out = [0.; 6];
        evaluator.evaluate(&[3., 1., 0., 4., 0., 1.], &mut out);
        assert_eq!(out, [21., 10., 4., 21., 10., 3.]);

        #[cfg(feature = "native_code_generation")]
        for direct in [false, true] {
            // JIT call names and registered body names must use the same tags,
            // including after merging vectorizations with different shapes.
            let mut jit = evaluator
                .clone()
                .map_coeff(&|value| Complex::new(*value, 0.))
                .jit_compile(
                    crate::evaluate::JITCompilationSettings::new()
                        .direct_translation(direct)
                        .optimization_level(2),
                )
                .unwrap();
            let mut result = [Complex::new(0., 0.); 6];
            jit.evaluate(
                &[3., 1., 0., 4., 0., 1.].map(|value| Complex::new(value, 0.)),
                &mut result,
            );
            assert_eq!(result, out.map(|value| Complex::new(value, 0.)));
        }
    }

    #[test]
    fn complex_absolute_value_real_parameter_derivatives() {
        let mut evaluator = dualize(
            "abs(z)",
            &[parse!("z")],
            vec![vec![0, 0], vec![1, 0], vec![0, 1], vec![2, 0], vec![1, 1]],
        )
        .map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
        let mut out = [Complex::new(0., 0.); 5];
        // z(s,t) = 3 + 4i + s + it. Components are Taylor coefficients.
        evaluator.evaluate(
            &[
                Complex::new(3., 4.),
                Complex::new(1., 0.),
                Complex::new(0., 1.),
                Complex::new(0., 0.),
                Complex::new(0., 0.),
            ],
            &mut out,
        );
        for (actual, expected) in
            out.into_iter()
                .zip([5., 3. / 5., 4. / 5., 8. / 125., -12. / 125.])
        {
            assert!(
                (actual.re - expected).abs() < 1e-12,
                "{actual:?} != {expected}"
            );
            assert!(
                actual.im.abs() < 1e-12,
                "non-real modulus component: {actual:?}"
            );
        }
    }

    #[test]
    fn absolute_value_real_primal_retains_imaginary_seed_contributions() {
        let mut evaluator = dualize("abs(z)", &[parse!("z")], vec![vec![0], vec![1], vec![2]])
            .map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
        for primal in [-3., 3.] {
            let mut out = [Complex::new(0., 0.); 3];
            evaluator.evaluate(
                &[
                    Complex::new(primal, 0.),
                    Complex::new(0., 1.),
                    Complex::new(0., 0.),
                ],
                &mut out,
            );
            // |±3 + i*t| = 3 + t^2/6 + O(t^4). The real primal alone
            // cannot justify using the derivative of a real absolute value.
            for (actual, expected) in out.into_iter().zip([3., 0., 1. / 6.]) {
                assert!(
                    (actual.re - expected).abs() < 1e-12,
                    "{actual:?} != {expected}"
                );
                assert!(
                    actual.im.abs() < 1e-12,
                    "non-real modulus component: {actual:?}"
                );
            }
        }
    }

    #[test]
    fn absolute_value_preserves_extreme_primal_scales() {
        let mut evaluator =
            dualize("abs(x)", &[parse!("x")], vec![vec![0], vec![1]]).map_coeff(&|c| c.re.to_f64());
        for x in [1e200, -1e200, 1e-200, -1e-200] {
            let mut out = [0.; 2];
            evaluator.evaluate(&[x, 1.], &mut out);
            assert_eq!(out[0], x.abs());
            assert!((out[1] - x.signum()).abs() < 1e-12, "{x}: {out:?}");
        }
    }

    #[test]
    fn absolute_value_preserves_real_higher_input_components() {
        let mut evaluator = dualize(
            "abs(x)",
            &[parse!("x")],
            vec![vec![0], vec![1], vec![2], vec![3]],
        )
        .map_coeff(&|r| r.re.to_f64());
        for sign in [-1., 1.] {
            let mut out = [0.; 4];
            evaluator.evaluate(&[sign * 3., 2., 4., 6.], &mut out);
            for (actual, expected) in out.into_iter().zip([3., sign * 2., sign * 4., sign * 6.]) {
                assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn unknown_constant() {
        let expr = parse!("2*pi*x^2");

        let mut evaluator = expr.evaluator(&[parse!("x")]).build().unwrap();
        let dual = HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]);
        let dualizer = Dualizer::new(dual, vec![]);
        evaluator = evaluator.vectorize(&dualizer).unwrap();

        let mut evaluator = evaluator.map_coeff(&|r| r.re.to_f64());

        let mut out = vec![0.; 2];
        evaluator.evaluate(&[2., 1.], &mut out);
        assert_eq!(out, [25.132741228718345, 25.132741228718345]);
    }

    #[test]
    fn shared_dual_propagates_zero_components_and_compacts_dead_parameters() {
        let f = symbol!("dual_zero_prop::f");
        let g = symbol!("dual_zero_prop::g");
        let build = |zero_components: Vec<(usize, usize)>| {
            parse!("dual_zero_prop::f(c, x) + dual_zero_prop::f(c, x + 1) + dual_zero_prop::g(c)")
                .evaluator(&[parse!("c"), parse!("x")])
                .add_function_with_options(
                    f,
                    vec![symbol!("a"), symbol!("b")],
                    parse!("sqrt(a^4 + 1) * b + a^3"),
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap()
                .add_function_with_options(
                    g,
                    vec![symbol!("a")],
                    parse!("a^4 + sqrt(a^2 + 1)"),
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap()
                .build()
                .unwrap()
                .vectorize(&Dualizer::new(
                    HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]),
                    zero_components,
                ))
                .unwrap()
        };

        let generic = build(vec![]);
        let specialized = build(vec![(0, 1)]);

        let generic_exported = generic.export_instructions();
        let specialized_exported = specialized.export_instructions();

        // Constant-only helper `g(c)` folds its derivative component to zero,
        // so it emits only 1 sub-evaluator instead of 2.
        let count_for = |exported: &crate::evaluate::ExportedInstructions<_>, sym: Symbol| {
            exported
                .sub_evaluators
                .iter()
                .filter(|sub| sub.symbol == sym)
                .count()
        };
        assert_eq!(count_for(&generic_exported, g), 2);
        assert_eq!(count_for(&specialized_exported, g), 1);

        // `f`'s primal sub-evaluator compacts dead derivative parameters (`3` live
        // inputs `[a_0, b_0, const_1]` instead of `6`), and its derivative sub-evaluator
        // drops `a_1` and `b_0` (`3` live inputs vs `5` generic) and far fewer ops.
        let specialized_f: Vec<_> = specialized_exported
            .sub_evaluators
            .iter()
            .filter(|sub| sub.symbol == f)
            .collect();
        let generic_f: Vec<_> = generic_exported
            .sub_evaluators
            .iter()
            .filter(|sub| sub.symbol == f)
            .collect();
        assert_eq!(specialized_f.len(), 2);
        assert_eq!(specialized_f[0].instructions.input_count, 3);
        assert!(
            specialized_f[1].instructions.input_count < generic_f[1].instructions.input_count,
            "expected specialized derivative helper to compact dead parameters: {} vs {}",
            specialized_f[1].instructions.input_count,
            generic_f[1].instructions.input_count
        );
        let specialized_f_deriv_ops = specialized_f[1].instructions.instructions.len();
        let generic_f_deriv_ops = generic_f[1].instructions.instructions.len();
        assert!(
            specialized_f_deriv_ops < generic_f_deriv_ops / 2,
            "expected specialized derivative helper to drop constant-param work: {specialized_f_deriv_ops} vs {generic_f_deriv_ops}"
        );

        let mut generic_f64 = generic.map_coeff(&|r| r.re.to_f64());
        let mut specialized_f64 = specialized.map_coeff(&|r| r.re.to_f64());
        for (c, x) in [(1.5_f64, 0.7_f64), (-2.2, 3.1)] {
            let expected_val = (c.powi(4) + 1.0).sqrt() * (2.0 * x + 1.0)
                + 2.0 * c.powi(3)
                + c.powi(4)
                + (c * c + 1.0).sqrt();
            let expected_dx = 2.0 * (c.powi(4) + 1.0).sqrt();
            let mut out_g = [0.; 2];
            let mut out_s = [0.; 2];
            generic_f64.evaluate(&[c, 0.0, x, 1.0], &mut out_g);
            specialized_f64.evaluate(&[c, 0.0, x, 1.0], &mut out_s);
            assert!((out_s[0] - expected_val).abs() < 1e-12);
            assert!((out_s[1] - expected_dx).abs() < 1e-12);
            assert!((out_s[0] - out_g[0]).abs() < 1e-12);
            assert!((out_s[1] - out_g[1]).abs() < 1e-12);
        }
    }

    #[test]
    fn shared_dual_intersects_zero_masks_without_duplicating_bodies() {
        let h = symbol!("dual_zero_intersect::h");
        let build = |zero_components: Vec<(usize, usize)>| {
            // Three call sites with three different zero masks, all sharing `(0, 1)`.
            parse!("dual_zero_intersect::h(c, x, c) + dual_zero_intersect::h(c, c, y) + dual_zero_intersect::h(c, x, y)")
                .evaluator(&[parse!("c"), parse!("x"), parse!("y")])
                .add_function_with_options(
                    h,
                    vec![symbol!("a"), symbol!("b"), symbol!("d")],
                    parse!("sqrt(a^4 + 1) * (b + d) + a^3"),
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap()
                .build()
                .unwrap()
                .vectorize(&Dualizer::new(
                    HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]),
                    zero_components,
                ))
                .unwrap()
        };

        let generic = build(vec![]);
        let specialized = build(vec![(0, 1)]);

        let generic_h: Vec<_> = generic
            .export_instructions()
            .sub_evaluators
            .into_iter()
            .filter(|sub| sub.symbol == h)
            .collect();
        let specialized_h: Vec<_> = specialized
            .export_instructions()
            .sub_evaluators
            .into_iter()
            .filter(|sub| sub.symbol == h)
            .collect();

        // Must emit at most 1 primal + 1 derivative helper (never 3 specializations).
        assert_eq!(specialized_h.len(), 2);
        assert!(
            specialized_h[1].instructions.input_count < generic_h[1].instructions.input_count,
            "expected intersected zero mask to still compact dead constant derivative: {} vs {}",
            specialized_h[1].instructions.input_count,
            generic_h[1].instructions.input_count
        );

        let mut generic_f64 = generic.map_coeff(&|r| r.re.to_f64());
        let mut specialized_f64 = specialized.map_coeff(&|r| r.re.to_f64());
        let inputs = [1.4_f64, 0.0, 0.8, 1.0, -1.7, 0.5];
        let mut out_g = [0.0; 2];
        let mut out_s = [0.0; 2];
        generic_f64.evaluate(&inputs, &mut out_g);
        specialized_f64.evaluate(&inputs, &mut out_s);
        assert!((out_s[0] - out_g[0]).abs() < 1e-12);
        assert!((out_s[1] - out_g[1]).abs() < 1e-12);
    }

    #[test]
    fn set_real_params_propagates_into_shared_sub_evaluators_and_asm() {
        let f = symbol!("real_sub_eval::f");
        let build = |mark_real: bool| {
            let mut ev = parse!("real_sub_eval::f(x, y) + real_sub_eval::f(y, x)")
                .evaluator(&[parse!("x"), parse!("y")])
                .add_function_with_options(
                    f,
                    vec![symbol!("u"), symbol!("v")],
                    parse!("sqrt(u^2 + v^2) * u^3 + 𝑖 * u * v"),
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap()
                .build()
                .unwrap()
                .map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
            if mark_real {
                ev.set_real_params(
                    &[0, 1],
                    crate::evaluate::ComplexEvaluatorSettings::new(true, false, false, false),
                )
                .unwrap();
            }
            ev
        };

        let mut plain = build(false);
        let real_opt = build(true);

        // Verify that the shared helper's body instructions received ComplexPhase::Real tags.
        let body = real_opt.external_fns[0].body.as_ref().unwrap();
        assert!(
            body.instructions.iter().any(|(instr, phase)| matches!(
                instr,
                crate::evaluate::Instr::BuiltinFun(_, s, _) if s.get_id() == Symbol::SQRT_ID
            ) && *phase
                == crate::evaluate::ComplexPhase::Real),
            "expected sqrt inside shared sub-evaluator to be tagged ComplexPhase::Real"
        );
        assert!(
            body.instructions.iter().any(|(instr, phase)| matches!(
                instr,
                crate::evaluate::Instr::Mul(..)
            ) && matches!(
                phase,
                crate::evaluate::ComplexPhase::Real | crate::evaluate::ComplexPhase::PartialReal(_)
            )),
            "expected multiplications inside shared sub-evaluator to be tagged Real/PartialReal"
        );

        #[cfg(target_arch = "x86_64")]
        {
            let tmp = std::env::temp_dir()
                .join(format!("symbolica_real_sub_eval_{}", std::process::id()));
            let cpp_path = tmp.with_extension("cpp");
            let so_path = tmp.with_extension("so");
            let exported = real_opt
                .export_cpp::<Complex<f64>>(
                    &cpp_path,
                    "real_sub_eval_fn",
                    crate::evaluate::ExportSettings::new()
                        .inline_asm(crate::evaluate::InlineASM::X64),
                )
                .unwrap();
            let source = std::fs::read_to_string(&cpp_path).unwrap();
            assert!(
                source.contains("sqrtsd"),
                "expected inline sqrtsd inside shared sub-evaluator ASM"
            );
            let mut compiled = exported
                .compile(&so_path, crate::evaluate::CompileOptions::default())
                .unwrap()
                .load()
                .unwrap();
            for (x, y) in [(1.3_f64, 2.7_f64), (0.4, 3.5)] {
                let inputs = [Complex::new(x, 0.0), Complex::new(y, 0.0)];
                let expected = plain.evaluate_single(&inputs);
                let mut actual = [Complex::new(0.0, 0.0)];
                compiled.evaluate(&inputs, &mut actual);
                assert!((actual[0].re - expected.re).abs() < 1e-12);
                assert!((actual[0].im - expected.im).abs() < 1e-12);
            }
            let _ = std::fs::remove_file(&cpp_path);
            let _ = std::fs::remove_file(&so_path);
        }
    }

    #[test]
    fn dual_propagates_zero_through_deep_constant_chains_and_scalar_add_rhs() {
        // `c1, c2, c3` are constant (zero derivative); `x` varies.
        // Derivative of `x + (c1 * c2 + c3) + sqrt(c1^2 + c2^2) + 1 / (c1 + c3)` must fold to `dx`
        // with no derivative ops emitted for the constant sub-expressions.
        let build = |zero_components: Vec<(usize, usize)>| {
            parse!("x + (c1 * c2 + c3) + sqrt(c1^2 + c2^2) + 1 / (c1 + c3)")
                .evaluator(&[parse!("c1"), parse!("c2"), parse!("c3"), parse!("x")])
                .build()
                .unwrap()
                .vectorize(&Dualizer::new(
                    HyperDual::<Complex<Rational>>::new(vec![vec![0], vec![1]]),
                    zero_components,
                ))
                .unwrap()
        };

        let generic = build(vec![]);
        let specialized = build(vec![(0, 1), (1, 1), (2, 1)]);

        let generic_ops = generic.export_instructions().instructions.len();
        let specialized_ops = specialized.export_instructions().instructions.len();
        assert!(
            specialized_ops < generic_ops,
            "expected deep constant chain + scalar_add RHS zero elimination to shrink IR: {specialized_ops} vs {generic_ops}"
        );

        let mut generic_f64 = generic.map_coeff(&|r| r.re.to_f64());
        let mut specialized_f64 = specialized.map_coeff(&|r| r.re.to_f64());
        let inputs = [1.2_f64, 0.0, 2.3, 0.0, 0.7, 0.0, -4.5, 1.0];
        let mut out_g = [0.0; 2];
        let mut out_s = [0.0; 2];
        generic_f64.evaluate(&inputs, &mut out_g);
        specialized_f64.evaluate(&inputs, &mut out_s);
        assert!((out_s[0] - out_g[0]).abs() < 1e-12);
        assert!((out_s[1] - 1.0).abs() < 1e-12);
        assert!((out_s[1] - out_g[1]).abs() < 1e-12);
    }

    #[test]
    fn set_real_params_imag_product_and_partial_real_asm_accuracy() {
        // Exercises:
        // 1. `Imag * Imag -> Real` and `Pow(Imag, 2) -> Real`
        // 2. `real_acc * complex` (`acc_real` 2-instruction `unpcklpd; mulpd` fast path in X64 ASM)
        let build = |mark_real: bool| {
            let mut ev =
                parse!("(x * y) * z + (𝑖 * x) * (𝑖 * y) + (𝑖 * x)^2 * z + x * (y + z) * (x - z)")
                    .evaluator(&[parse!("x"), parse!("y"), parse!("z")])
                    .build()
                    .unwrap()
                    .map_coeff(&|r| Complex::new(r.re.to_f64(), r.im.to_f64()));
            if mark_real {
                ev.set_real_params(
                    &[0, 1],
                    crate::evaluate::ComplexEvaluatorSettings::new(false, false, false, false),
                )
                .unwrap();
            }
            ev
        };

        let mut plain = build(false);
        let real_opt = build(true);

        assert!(
            real_opt.instructions.iter().any(|(instr, phase)| matches!(
                instr,
                crate::evaluate::Instr::Mul(..)
            ) && matches!(
                phase,
                crate::evaluate::ComplexPhase::PartialReal(_)
            )),
            "expected PartialReal multiplication in real * complex expression"
        );

        #[cfg(target_arch = "x86_64")]
        {
            let tmp = std::env::temp_dir()
                .join(format!("symbolica_partial_real_asm_{}", std::process::id()));
            let cpp_path = tmp.with_extension("cpp");
            let so_path = tmp.with_extension("so");
            let exported = real_opt
                .export_cpp::<Complex<f64>>(
                    &cpp_path,
                    "partial_real_asm_fn",
                    crate::evaluate::ExportSettings::new()
                        .inline_asm(crate::evaluate::InlineASM::X64),
                )
                .unwrap();
            let source = std::fs::read_to_string(&cpp_path).unwrap();
            assert!(
                source.contains("unpcklpd"),
                "expected 2-instruction unpcklpd; mulpd real_acc * complex fast path in X64 ASM"
            );
            let mut compiled = exported
                .compile(&so_path, crate::evaluate::CompileOptions::default())
                .unwrap()
                .load()
                .unwrap();
            for (x, y, z) in [
                (1.7_f64, -2.3_f64, Complex::new(0.5, -1.25)),
                (-0.4, 3.1, Complex::new(-2.1, 4.7)),
                (0.0, 2.5, Complex::new(1.0, 3.0)),
            ] {
                let inputs = [Complex::new(x, 0.0), Complex::new(y, 0.0), z];
                let expected = plain.evaluate_single(&inputs);
                let mut actual = [Complex::new(0.0, 0.0)];
                compiled.evaluate(&inputs, &mut actual);
                assert!(
                    (actual[0].re - expected.re).abs() < 1e-11,
                    "re mismatch: actual={} expected={}",
                    actual[0].re,
                    expected.re
                );
                assert!(
                    (actual[0].im - expected.im).abs() < 1e-11,
                    "im mismatch: actual={} expected={}",
                    actual[0].im,
                    expected.im
                );
            }
            let _ = std::fs::remove_file(&cpp_path);
            let _ = std::fs::remove_file(&so_path);
        }
    }
}

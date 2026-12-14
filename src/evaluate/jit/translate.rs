//! Translation of Symbolica instructions to a SymJIT program.
//!
//! This file is compiled once for each SymJIT flavor: the parent module imports either
//! `symjit` or `symjit-wasm` as `sj`. Both crates have the same compiler API.

use super::sj::{self, Composer, Config, Translator};
use crate::atom::{Atom, Symbol};
use crate::evaluate::{Instruction, JITCompilationSettings, Slot};

/// Apply the JIT compilation settings to a SymJIT configuration.
pub(super) fn apply_settings(
    settings: &JITCompilationSettings,
    config: &mut Config,
) -> Result<(), String> {
    config.set_dicect(settings.direct_translation);
    config.set_opt_level(settings.optimization_level);
    for (key, value) in &settings.options {
        config.set_option(key, value).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Translate an instruction stream with `param_count` inputs to a SymJIT program. The call
/// `f(tags, args)` is emitted as a call of the function named `function_name(f, tags)`.
pub(super) fn translate_to_symjit(
    instructions: &[Instruction],
    constants: Vec<sj::Complex<f64>>,
    param_count: usize,
    mut config: Config,
    mut function_name: impl FnMut(Symbol, &[Atom]) -> Result<String, String>,
) -> Result<Translator, String> {
    // Retained bodies are compiled through this same boundary. Reserve the
    // actual call arity of each program, including hoisted constant arguments;
    // the number of inputs of the caller does not determine its call storage.
    let call_arity = instructions
        .iter()
        .filter_map(|instruction| match instruction {
            Instruction::Fun(_, function, _) => Some(function.2.len()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    if call_arity > config.num_args() as usize {
        config
            .set_option("num_args", &call_arity.to_string())
            .map_err(|error| error.to_string())?;
        // SymJIT clamps reservations to its supported capacity.
        if call_arity > config.num_args() as usize {
            return Err(format!(
                "Evaluator requires {call_arity} call arguments including hoisted constants, \
                 but SymJIT supports only {}",
                config.num_args()
            ));
        }
    }
    let mut translator = Translator::new(config);
    translator.set_num_params(param_count);

    for z in constants {
        translator.append_constant(z).map_err(|e| e.to_string())?;
    }

    fn slot(s: &Slot) -> sj::Slot {
        match *s {
            Slot::Param(id) => sj::Slot::Param(id),
            Slot::Out(id) => sj::Slot::Out(id),
            Slot::Const(id) => sj::Slot::Const(id),
            Slot::Temp(id) => sj::Slot::Temp(id),
        }
    }

    fn slot_list(v: &[Slot]) -> Vec<sj::Slot> {
        v.iter().map(slot).collect()
    }

    for q in instructions {
        match q {
            Instruction::Add(lhs, args, num_reals) => {
                translator.append_add(&slot(lhs), &slot_list(args), *num_reals)
            }
            Instruction::Mul(lhs, args, num_reals) => {
                translator.append_mul(&slot(lhs), &slot_list(args), *num_reals)
            }
            Instruction::Pow(lhs, arg, p, is_real) => {
                translator.append_pow(&slot(lhs), &slot(arg), *p, *is_real)
            }
            Instruction::Powf(lhs, arg, p, is_real) => {
                translator.append_powf(&slot(lhs), &slot(arg), &slot(p), *is_real)
            }
            Instruction::Assign(lhs, rhs) => translator.append_assign(&slot(lhs), &slot(rhs)),
            Instruction::Fun(lhs, fun, is_real) => {
                let (symbol, tags, args) = &**fun;
                let name = function_name(*symbol, tags)?;
                translator.append_fun(&slot(lhs), &name, &slot_list(args), *is_real)
            }
            Instruction::Join(lhs, cond, true_val, false_val) => {
                translator.append_join(&slot(lhs), &slot(cond), &slot(true_val), &slot(false_val))
            }
            Instruction::Label(id) => translator.append_label(*id),
            Instruction::IfElse(cond, id) => translator.append_if_else(&slot(cond), *id),
            Instruction::Goto(id) => translator.append_goto(*id),
        }
        .map_err(|e| e.to_string())?;
    }

    Ok(translator)
}

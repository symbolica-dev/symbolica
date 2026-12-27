//! Lowering of an [`ExpressionEvaluator`] to a flat [`Program`].
//!
//! The lowering
//! 1. validates the evaluator: stack indices are in range, every label is
//!    defined once, every jump goes forward to a label, the bodies of
//!    non-inlined functions do not call themselves and nest at most
//!    [`MAX_CALL_DEPTH`] deep, and the program expands to at most the
//!    configured number of instructions when every function body is inlined,
//! 2. renames the reused stack slots of the evaluator to SSA values, inlining
//!    the bodies of non-inlined functions at every call site (see
//!    [Branches](#branches)),
//! 3. tracks for every value whether its real or imaginary component is a
//!    structural zero, so that real and purely imaginary values occupy one
//!    slot and multiplications by them cost two real products instead of a
//!    complex product,
//! 4. fuses n-ary sums and products, keeping the left-to-right evaluation order
//!    of the scalar evaluator,
//! 5. removes dead instructions, and
//! 6. assigns the virtual registers to slots by liveness.
//!
//! # Branches
//!
//! The lanes of a block that disagree on a branch condition execute disjoint
//! parts of the program, and a value computed in one branch is garbage in the
//! lanes that skipped it. The scalar evaluator reads a stack slot after a
//! branch merges as whatever the branch that a point took last wrote to it.
//! The lowering therefore keeps, for every instruction, the branch conditions
//! known to hold in the lanes that reach it, and at a label merges the values
//! of the slots on the incoming jumps (the edges):
//!
//! - If the edges split into a decision tree, where every split is on a
//!   condition that is known on every edge below it, a slot that differs
//!   between them becomes a [`Slot::Merged`] value, which selects the value
//!   per lane by these conditions. A [`Instr::Join`] resolves it under its
//!   own condition, so the branch values that Symbolica joins cost nothing,
//!   and any other read materializes it with [`Op::Select`], skipping the
//!   sides that the known conditions exclude. A read under known conditions
//!   none of which is the condition of a merge that the value is connected
//!   to reuses the selection of every merge, which is emitted once, right
//!   after the label that created it, where it precedes all reads of the
//!   merge.
//! - Otherwise, such as for jumps to a shared label from a chain of
//!   independent branches, the slot gets a fresh register that every edge
//!   writes with an [`Op::Copy`] right before its jump, or right before the
//!   label when the lanes fall through. The kernels execute a jump only in
//!   the lanes that take it and an instruction only in the active lanes, so
//!   every lane keeps the copy of the edge that it took: a lane that passes
//!   a conditional jump without taking it writes the register again on the
//!   edge that it takes later. The copies are inserted when the label is
//!   reached, and the register is live from the first copy to the last read,
//!   so the slot assignment cannot reuse it in between.
//!
//! The work at a label is linear in the number of its edges for every slot
//! written since the first of them, with a decision tree of bounded depth,
//! and neither the merge nor the selection of a merged value recurses on the
//! native stack. A join whose condition is already known where it is
//! executed only reads the operand that it selects.
//!
//! # Unwritten slots
//!
//! Every stack slot other than the parameters and constants starts at zero,
//! as in the first evaluation of a newly built scalar evaluator, so a read of
//! a slot on a path that does not write it is zero. After the first
//! evaluation, the scalar evaluator reads what its stack holds instead: the
//! value of an earlier evaluation, or of an earlier call of a function body.
//! [`ExpressionEvaluator::from_instructions`] rejects programs that read a
//! slot before writing it, and Symbolica never builds such programs. The
//! zero is a register that the program sets to `+0` first rather than a
//! structural zero, so that it multiplies non-finite values as in the scalar
//! evaluator, and it is removed with the dead instructions where no path
//! reads it.
//!
//! # Realness
//!
//! An instruction that [`ExpressionEvaluator::set_real_params`] annotated as
//! [`ComplexPhase::Real`] or [`ComplexPhase::PartialReal`] skips the imaginary
//! arithmetic of the operands that the annotation declares real, as exported
//! code does, and the result of a [`ComplexPhase::Real`] instruction is real.
//! Sums and products of several operands, integer powers other than the
//! first, `sin`, `cos`, `log` and `abs` use the real parts of these
//! operands: the scalar evaluator computes their results from the imaginary
//! zeros with additions and multiplications, which never produce a negative
//! zero. `powf` uses the real parts when the imaginary part of the base is a
//! structural `+0`, and is otherwise evaluated in the complex domain, where a
//! square root keeps the sign of an imaginary zero. Copies (sums and products
//! of one operand, first powers and joins), conjugations, `exp`, `sqrt` and
//! calls of external functions see the full operands instead, so that the
//! sign of an imaginary zero, which may have been selected at run time by a
//! branch, reaches the branch cuts and the outputs as in the scalar
//! evaluator; `exp` and `sqrt` pass the imaginary part through. The exception
//! are calls of function bodies, whose instructions carry their own
//! annotations. No other instruction depends on the annotations: branch
//! conditions, outputs and the arguments of other calls see the full values.
//! Parameters that the caller of [`lower`] declares real have no imaginary
//! part at all.
//!
//! The annotations follow the instructions in program order and do not see
//! the control flow: they describe the value of the write to a stack slot
//! that precedes the read in the program, with operands described the same
//! way. Every value therefore records the write that produced it, its
//! [`Origin`], and whether the annotations of that write could be trusted. An
//! operand only follows the annotation if its origin is the last write to its
//! slot in program order and that write was trusted, or if it has no
//! imaginary component at all. A value that a merge selects per lane, or a
//! write that a branch skipped, does not follow the annotation: its
//! instruction computes the imaginary arithmetic, and its result is not
//! trusted either.
//!
//! # Signed zeros
//!
//! Double-double additions and multiplications never produce a negative zero,
//! so neither do the complex additions and multiplications of the scalar
//! evaluator. Negative zeros only come from parameters, constants,
//! conjugation and functions. The lowering keeps the zero signs of the
//! scalar evaluator, which decide the side of the branch cuts of `sqrt`,
//! `log`, `powf` and external functions:
//!
//! - structural zeros carry the sign that the scalar evaluator computes,
//! - real products keep the signs of their factors on the operands, so that
//!   they perform the operations of the scalar evaluator, and
//! - a component that the scalar evaluator computes with an operation that
//!   the lowering skips (a multiplication by `±1` or `±i`, or a sum with
//!   structural zeros) is marked [`Zero::Loose`], and normalized with
//!   [`Op::PosZero`] before an output or a call that sees its sign.
//!
//! Real evaluators perform exactly the operations of the scalar evaluator and
//! skip nothing.

use ahash::{HashMap, HashSet};

use super::program::*;
use super::sealed::Domain;
use crate::atom::Symbol;
use crate::evaluate::{ComplexPhase, ExpressionEvaluator, instruction::Instr};

/// How the sign of a zero in a lowered component compares with the value of
/// the scalar evaluator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Zero {
    /// Never a negative zero, like the value of the scalar evaluator.
    Positive,
    /// A zero has the sign of the value of the scalar evaluator, which may be
    /// negative.
    Exact,
    /// The scalar evaluator computes the component with an addition or a
    /// multiplication, which never produces a negative zero, but the lowered
    /// component may be one.
    Loose,
}

/// A lowered real component.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Comp {
    r: Ref,
    zero: Zero,
}

impl Comp {
    /// The positive structural zero.
    const ZERO: Comp = Comp {
        r: Ref::ZERO,
        zero: Zero::Positive,
    };

    fn new(r: Ref, zero: Zero) -> Self {
        Comp { r, zero }
    }

    fn exact(r: Ref) -> Self {
        Comp::new(r, Zero::Exact)
    }

    fn positive(r: Ref) -> Self {
        Comp::new(r, Zero::Positive)
    }

    /// A structural zero with the given sign.
    fn structural(negative: bool) -> Self {
        if negative {
            Comp::exact(Ref::ZERO.neg())
        } else {
            Comp::ZERO
        }
    }

    /// Whether the component is a structural zero, of either sign.
    fn is_zero(self) -> bool {
        self.r.is_zero()
    }

    /// The exact negation, as conjugation computes it.
    fn negated(self) -> Self {
        debug_assert_ne!(self.zero, Zero::Loose);
        if self.is_zero() {
            Comp::structural(!self.r.is_negative())
        } else {
            Comp::exact(self.r.neg())
        }
    }
}

/// A lowered value: its real and imaginary component.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Val {
    re: Comp,
    im: Comp,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Zero,
    Real,
    Imag,
    Complex,
}

impl Val {
    const ZERO: Val = Val {
        re: Comp::ZERO,
        im: Comp::ZERO,
    };

    fn real(re: Comp) -> Self {
        Val { re, im: Comp::ZERO }
    }

    fn imag(im: Comp) -> Self {
        Val { re: Comp::ZERO, im }
    }

    fn phase(self) -> Phase {
        match (self.re.is_zero(), self.im.is_zero()) {
            (true, true) => Phase::Zero,
            (false, true) => Phase::Real,
            (true, false) => Phase::Imag,
            (false, false) => Phase::Complex,
        }
    }

    /// Whether the value has no imaginary component.
    fn is_real(self) -> bool {
        self.im.is_zero()
    }

    /// The value of an operand that a realness annotation declares real, for
    /// an instruction whose result does not depend on the sign of an
    /// imaginary zero: an imaginary component in a slot is dropped and taken
    /// to be `+0`.
    fn real_part(self) -> Self {
        if self.is_real() {
            self
        } else {
            Val::real(self.re)
        }
    }

    /// Whether two conditions are the same value in every lane.
    fn same_condition(self, other: Val) -> bool {
        self.re.r == other.re.r && self.im.r == other.im.r
    }

    /// A key that identifies a condition, see [`Val::same_condition`].
    fn condition_key(self) -> (Ref, Ref) {
        (self.re.r, self.im.r)
    }
}

/// The write that produced a value, an index into [`Lowerer::trusted`].
type Origin = u32;

/// The origin of a value that no single write produced, such as a value
/// selected per lane, or of a write that the lowering skipped.
const MIXED: Origin = Origin::MAX;

/// The value of a stack slot during the lowering of a function.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slot {
    Val(Val, Origin),
    /// A value that depends on the branches that the lanes took, the index
    /// of a [`Merge`].
    Merged(usize),
}

/// A value selected per lane by a branch condition. Merges only refer to
/// earlier merges.
#[derive(Clone, Copy, Debug)]
struct Merge {
    condition: Val,
    /// The value in the lanes where the condition is not zero.
    nonzero: Slot,
    /// The value in the lanes where the condition is zero.
    zero: Slot,
    /// The label that created the merge, an index into [`Lowerer::sites`].
    site: usize,
}

/// The sides of a merge that the lanes where the `known` conditions hold may
/// take.
fn sides(m: &Merge, known: &HashMap<(Ref, Ref), bool>) -> [Option<Slot>; 2] {
    match known.get(&m.condition.condition_key()) {
        Some(true) => [Some(m.nonzero), None],
        Some(false) => [None, Some(m.zero)],
        None => [Some(m.nonzero), Some(m.zero)],
    }
}

/// A selected value and its origin.
type Selected = (Val, Origin);

/// The value of a slot that is not merged.
fn unmerged(s: Slot) -> Selected {
    match s {
        Slot::Val(v, origin) => (v, origin),
        Slot::Merged(_) => unreachable!("merged values are selected by their merges"),
    }
}

/// A label at which merges were created.
struct Site {
    /// The index of the label in [`Lowerer::ops`].
    at: usize,
    /// The conditions that hold in all lanes that reach the label.
    known: HashMap<(Ref, Ref), bool>,
}

/// The sets of merges that are connected by their sides, with their
/// conditions, as a union-find structure over the indices of the merges.
/// Unrelated merges stay apart, so that the conditions of one do not keep
/// the selections of the other from being reused, see
/// [`Lowerer::materialize`].
#[derive(Default)]
struct Components {
    /// The parent of every merge, itself for the representative of a set.
    parent: Vec<usize>,
    /// The conditions of the merges in the set of every representative, by
    /// [`Val::condition_key`]. Empty for other merges.
    conditions: Vec<HashSet<(Ref, Ref)>>,
}

impl Components {
    /// Add the merge with the next index, whose condition has the key
    /// `condition`, to the sets of the merges `sides`.
    fn push(&mut self, condition: (Ref, Ref), sides: [Option<usize>; 2]) {
        let i = self.parent.len();
        self.parent.push(i);
        self.conditions.push(HashSet::from_iter([condition]));
        for j in sides.into_iter().flatten() {
            self.union(i, j);
        }
    }

    /// The representative of the set of the merge `i`.
    fn find(&mut self, mut i: usize) -> usize {
        let mut root = i;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[i] != root {
            let next = self.parent[i];
            self.parent[i] = root;
            i = next;
        }
        root
    }

    /// Unite the sets of the merges `a` and `b`: the smaller set of
    /// conditions moves to the larger one.
    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return;
        }
        let (big, small) = if self.conditions[a].len() >= self.conditions[b].len() {
            (a, b)
        } else {
            (b, a)
        };
        self.parent[small] = big;
        let moved = std::mem::take(&mut self.conditions[small]);
        self.conditions[big].extend(moved);
    }

    /// The conditions of the merges that are connected to the merge `i`.
    fn conditions(&mut self, i: usize) -> &HashSet<(Ref, Ref)> {
        let root = self.find(i);
        &self.conditions[root]
    }
}

/// The maximal depth of the decision tree of the edges into a label. Deeper
/// splits are left to copies, see the section on branches of the module.
const MAX_DECISION_DEPTH: usize = 64;

/// The maximal number of nested calls of function bodies. The validation and
/// the lowering recurse into the bodies, and the bound keeps them from
/// exhausting the native stack.
pub(super) const MAX_CALL_DEPTH: usize = 256;

/// A branch condition and whether it is not zero.
type Literal = (Val, bool);

/// The conditions of a path, by [`Val::condition_key`].
fn known_conditions(path: &[Literal]) -> HashMap<(Ref, Ref), bool> {
    path.iter().map(|&(c, n)| (c.condition_key(), n)).collect()
}

/// The conditions that hold on all `paths`, in the order of the first one.
fn common_literals<'a>(mut paths: impl Iterator<Item = &'a [Literal]>) -> Vec<Literal> {
    let Some(first) = paths.next() else {
        return Vec::new();
    };
    let mut common = first.to_vec();
    for path in paths {
        if common.is_empty() {
            break;
        }
        let known = known_conditions(path);
        common.retain(|&(c, n)| known.get(&c.condition_key()) == Some(&n));
    }
    common
}

/// A jump to a label that has not been reached yet, or the lanes that fall
/// through to it.
struct Edge {
    /// The length of [`Flow::log`] at the jump.
    log: usize,
    /// The conditions that hold in the lanes that jump.
    path: Vec<Literal>,
    /// The index in [`Lowerer::ops`] of the jump, or of the label for the
    /// lanes that fall through. Copies on the edge are inserted before it.
    at: usize,
}

/// A node of the decision tree of the edges into a label.
enum Decision {
    /// Edges that no further condition tells apart.
    Leaf(Vec<usize>),
    /// The edges below `nonzero` are those where `condition` is not zero, and
    /// those below `zero` those where it is. Both nodes come later in the
    /// tree.
    Split {
        condition: Val,
        nonzero: usize,
        zero: usize,
    },
}

/// Split the edges into a decision tree, where every split is on a
/// condition that is known on every edge below it and that tells some of them
/// apart. Every split partitions its edges, so the tree has fewer than twice
/// as many nodes as there are edges, and every level costs time linear in the
/// total length of the paths.
fn decision_tree(edges: &[Edge]) -> Vec<Decision> {
    let mut tree = vec![Decision::Leaf((0..edges.len()).collect())];
    let mut depth = vec![0];
    let mut i = 0;
    while i < tree.len() {
        let Decision::Leaf(set) = &tree[i] else {
            unreachable!("splits replace leaves that were already visited");
        };
        if set.len() < 2 || depth[i] >= MAX_DECISION_DEPTH {
            i += 1;
            continue;
        }
        // The number of edges on which each condition is known not to be
        // zero, and to be zero.
        let mut counts: HashMap<(Ref, Ref), (usize, usize)> = HashMap::default();
        for &e in set {
            for &(c, n) in &edges[e].path {
                let entry = counts.entry(c.condition_key()).or_default();
                if n {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
        }
        // The first edge knows every condition that all edges know; take
        // the first one in its path, for a deterministic tree.
        let split = edges[set[0]].path.iter().find_map(|&(c, _)| {
            let (t, f) = counts[&c.condition_key()];
            (t > 0 && f > 0 && t + f == set.len()).then_some(c)
        });
        let Some(condition) = split else {
            i += 1;
            continue;
        };
        let (nonzero, zero): (Vec<usize>, Vec<usize>) = set.iter().copied().partition(|&e| {
            edges[e]
                .path
                .iter()
                .any(|&(c, n)| n && c.same_condition(condition))
        });
        let d = depth[i] + 1;
        tree[i] = Decision::Split {
            condition,
            nonzero: tree.len(),
            zero: tree.len() + 1,
        };
        tree.push(Decision::Leaf(nonzero));
        tree.push(Decision::Leaf(zero));
        depth.extend([d, d]);
        i += 1;
    }
    tree
}

/// The control flow state of the lowering of one function.
struct Flow {
    /// The index of the instruction that is lowered.
    pos: usize,
    /// The value of every stack slot in the lanes that reach the instruction.
    map: Vec<Slot>,
    /// The origin of the last write to every stack slot in program order,
    /// whatever the control flow, which the realness annotations describe.
    lexical: Vec<Origin>,
    /// The previous values of the slots written since the oldest pending
    /// edge, from which the values on the edges are recovered.
    log: Vec<(usize, Slot)>,
    /// The conditions that hold in the lanes that reach the instruction.
    path: Vec<Literal>,
    /// Whether any lane can reach the instruction.
    reachable: bool,
    /// The pending edges, by the index of the label that they jump to.
    pending: HashMap<usize, Vec<Edge>>,
}

impl Flow {
    fn write(&mut self, slot: usize, value: Slot) {
        if !self.pending.is_empty() {
            self.log.push((slot, self.map[slot]));
        }
        self.map[slot] = value;
    }

    /// Record a jump to `label` by the instruction at `at` in the program.
    fn jump(&mut self, label: usize, path: Vec<Literal>, at: usize) {
        if self.pending.is_empty() {
            self.log.clear();
        }
        let edge = Edge {
            log: self.log.len(),
            path,
            at,
        };
        self.pending.entry(label).or_default().push(edge);
    }
}

/// A value read from a stack slot.
#[derive(Clone, Copy, Debug)]
struct Operand {
    v: Val,
    /// Whether the realness annotations describe the value: it is the last
    /// write to the slot in program order, and that write was trusted.
    trusted: bool,
}

impl Operand {
    /// Whether an annotation that declares the operand real may be followed.
    fn real_if_annotated(self) -> bool {
        self.trusted || self.v.is_real()
    }
}

/// The state of a product that is accumulated from left to right.
enum Product {
    /// `i^imag * f0 * f1 * ...` with real factors.
    Scalar {
        factors: Vec<Comp>,
        imag: bool,
    },
    /// `re0 * re1 * ... + i im0 * im1 * ...`, where all but the first factor of
    /// each chain are real.
    Complex {
        re: Vec<Comp>,
        im: Vec<Comp>,
    },
    Zero,
}

/// Lowering errors.
pub(super) type LowerResult<T> = Result<T, String>;

/// The options of a lowering.
pub(super) struct LowerOptions<'a> {
    /// The parameters whose values are real: they have no imaginary slot.
    pub(super) real_params: &'a [usize],
    /// The maximal number of instructions after inlining all function bodies.
    pub(super) max_instructions: usize,
}

struct Lowerer<'a, T> {
    ev: &'a ExpressionEvaluator<T>,
    complex: bool,
    /// Whether a constant slot holds a nonzero value, by slot.
    nonzero_constant: Vec<bool>,
    ops: Vec<Op>,
    operands: Vec<u32>,
    calls: Vec<CallSite>,
    next_temp: u32,
    next_label: u32,
    overflow: bool,
    /// The merged values of all functions.
    merges: Vec<Merge>,
    /// The selection of every merge in all lanes that reach its label, emitted
    /// right after the label, by the index of the merge. `None` until a read
    /// needs it, see [`Lowerer::hoisted`].
    hoisted: Vec<Option<Selected>>,
    /// The labels that created merges.
    sites: Vec<Site>,
    /// The conditions of the merges, by the sets of connected merges.
    components: Components,
    /// The value of the stack slots that are not written yet, see the
    /// section on unwritten slots of the module.
    unwritten: Val,
    /// Instructions to insert before the instruction at an index of
    /// [`Lowerer::ops`]: the copies on the edges into labels, in order.
    inserts: Vec<(usize, Op)>,
    /// Whether the realness annotations of the write with an [`Origin`] may be
    /// followed by its readers.
    trusted: Vec<bool>,
}

/// The fixed slots of a program: zero, one and the constants.
struct Constants {
    complex: bool,
    values: Vec<(u32, [f64; 2])>,
    slots: HashMap<[u64; 2], u32>,
}

impl Constants {
    fn new(complex: bool) -> Self {
        let mut slots = HashMap::default();
        slots.insert([1f64.to_bits(), 0f64.to_bits()], ONE_SLOT);
        Constants {
            complex,
            values: vec![(ZERO_SLOT, [0., 0.]), (ONE_SLOT, [1., 0.])],
            slots,
        }
    }

    /// The slot of a constant value. Real evaluators keep the exact bits of
    /// both words, including the signs of zeros, and reuse a slot for the
    /// exact negation of its value. Complex evaluators also identify the
    /// signs of zero low words, so that `±1` maps to [`ONE_SLOT`].
    fn slot(&mut self, value: [f64; 2]) -> Ref {
        let [mut hi, mut lo] = value;
        let mut negative = false;
        if self.complex {
            negative = hi.is_sign_negative();
            if negative {
                (hi, lo) = (-hi, -lo);
            }
            if lo == 0. {
                lo = 0.;
            }
        }
        let key = |hi: f64, lo: f64| [hi.to_bits(), lo.to_bits()];
        if let Some(&s) = self.slots.get(&key(hi, lo)) {
            return Ref::new(s).neg_if(negative);
        }
        if let Some(&s) = self.slots.get(&key(-hi, -lo)) {
            return Ref::new(s).neg_if(!negative);
        }
        let s = self.values.len() as u32;
        self.values.push((s, [hi, lo]));
        self.slots.insert(key(hi, lo), s);
        Ref::new(s).neg_if(negative)
    }
}

/// Lower an evaluator to a program.
pub(super) fn lower<T: Domain>(
    ev: &ExpressionEvaluator<T>,
    options: &LowerOptions<'_>,
) -> LowerResult<Program> {
    let source_instructions = validate(ev, options.max_instructions)?;
    let complex = T::COMPLEX;

    let is_zero = |p: [f64; 2]| p[0] == 0. && p[1] == 0.;
    let mut constants = Constants::new(complex);
    let mut map = vec![Val::ZERO; ev.stack.len()];
    let constant_range = ev.param_count..ev.reserved_indices;
    for (v, c) in map[constant_range.clone()]
        .iter_mut()
        .zip(&ev.stack[constant_range])
    {
        let [re, im] = c.to_parts();
        // A zero constant has slots for both components, so that it
        // multiplies non-finite values as in the scalar evaluator. The zero
        // component of a constant with a nonzero component is structurally
        // absent.
        let comp = |p: [f64; 2], constants: &mut Constants| {
            let zero = if p[0] == 0. && p[0].is_sign_negative() {
                Zero::Exact
            } else {
                Zero::Positive
            };
            Comp::new(constants.slot(p), zero)
        };
        *v = if !complex {
            Val::real(comp(re, &mut constants))
        } else if is_zero(re) && is_zero(im) {
            Val {
                re: comp(re, &mut constants),
                im: comp(im, &mut constants),
            }
        } else {
            let mut part = |p: [f64; 2]| {
                if is_zero(p) {
                    Comp::structural(p[0].is_sign_negative())
                } else {
                    comp(p, &mut constants)
                }
            };
            Val {
                re: part(re),
                im: part(im),
            }
        };
    }
    let constants = constants.values;
    let mut nonzero_constant = vec![false; constants.len()];
    for &(slot, value) in &constants {
        nonzero_constant[slot as usize] = !is_zero(value);
    }

    let mut real = vec![!complex; ev.param_count];
    for &p in options.real_params {
        if p >= ev.param_count {
            return Err(format!(
                "Real parameter index {p} out of bounds (parameter count {})",
                ev.param_count
            ));
        }
        real[p] = true;
    }
    if constants.len() + 2 * ev.param_count >= (NEG - 1) as usize {
        return Err("The evaluator is too large to be lowered to bytecode".to_owned());
    }
    let mut next_slot = constants.len() as u32;
    let mut params = Vec::with_capacity(ev.param_count);
    for (i, real) in real.iter().enumerate() {
        let re = next_slot;
        let im = if *real { NO_SLOT } else { re + 1 };
        next_slot += 1 + !*real as u32;
        params.push([re, im]);
        map[i] = Val {
            re: Comp::exact(Ref::new(re)),
            im: if im == NO_SLOT {
                Comp::ZERO
            } else {
                Comp::exact(Ref::new(im))
            },
        };
    }
    let first_temp = next_slot;

    let mut lowerer = Lowerer {
        ev,
        complex,
        nonzero_constant,
        ops: Vec::with_capacity(ev.instructions.len() * 2),
        operands: Vec::new(),
        calls: Vec::new(),
        next_temp: first_temp,
        next_label: 0,
        overflow: false,
        merges: Vec::new(),
        hoisted: Vec::new(),
        sites: Vec::new(),
        components: Components::default(),
        unwritten: Val::ZERO,
        inserts: Vec::new(),
        trusted: Vec::new(),
    };
    // The register of the unwritten slots is set before the first
    // instruction, in all lanes.
    let zero = lowerer.temp();
    lowerer.inserts.push((
        0,
        Op::Copy {
            dst: zero,
            a: Ref::ZERO,
        },
    ));
    let zero = Comp::positive(Ref::new(zero));
    lowerer.unwritten = Val {
        re: zero,
        im: if complex { zero } else { Comp::ZERO },
    };
    // The parameters and constants are what the annotations assume; the
    // temporary slots are not written yet.
    let map = map
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            if i < ev.reserved_indices {
                Slot::Val(v, lowerer.origin(true))
            } else {
                Slot::Val(lowerer.unwritten, MIXED)
            }
        })
        .collect();
    let results = lowerer.lower_function(None, &ev.instructions, map, &ev.result_indices)?;
    let outputs = results
        .into_iter()
        .map(|o| {
            let v = lowerer.exact_val(o.v);
            [v.re.r, v.im.r]
        })
        .collect();
    if lowerer.overflow {
        return Err("The evaluator is too large to be lowered to bytecode".to_owned());
    }

    let mut program = Program {
        ops: insert_ops(lowerer.ops, lowerer.inserts),
        operands: lowerer.operands,
        calls: lowerer.calls,
        slot_count: lowerer.next_temp,
        constants,
        params,
        outputs,
        label_count: lowerer.next_label,
        label_pc: Vec::new(),
        source_instructions,
    };

    eliminate_dead_code(&mut program);
    renumber_labels(&mut program);
    assign_slots(&mut program, first_temp);
    program.label_pc = vec![0; program.label_count as usize];
    for (pc, op) in program.ops.iter().enumerate() {
        if let Op::Label { label } = op {
            program.label_pc[*label as usize] = pc as u32;
        }
    }
    Ok(program)
}

/// The name of the program with the given function index, or of the root.
fn program_name<T>(ev: &ExpressionEvaluator<T>, function: Option<usize>) -> String {
    match function {
        Some(f) => format!("function '{}'", ev.external_fns[f]),
        None => "the evaluator".to_owned(),
    }
}

/// Check that the stack indices of a program are in range, that every label
/// is defined once and that every jump goes forward to a label. The scalar
/// evaluator jumps to the instruction at the index of the label, which must be
/// that label.
fn check_program<T>(
    ev: &ExpressionEvaluator<T>,
    function: Option<usize>,
    instructions: &[(Instr, ComplexPhase)],
    stack_size: usize,
) -> LowerResult<()> {
    let error = |pos: usize, what: String| {
        Err(format!(
            "Instruction {pos} of {} {what}",
            program_name(ev, function)
        ))
    };
    let mut labels = std::collections::HashSet::new();
    for (pos, (instr, _)) in instructions.iter().enumerate() {
        let mut indices: Vec<usize> = Vec::new();
        let mut target = None;
        match instr {
            Instr::Add(o, a) | Instr::Mul(o, a) => {
                if a.is_empty() {
                    return error(pos, "has no operands".to_owned());
                }
                indices.push(*o);
                indices.extend(a);
            }
            Instr::Pow(o, b, _) | Instr::BuiltinFun(o, _, b) => indices.extend([*o, *b]),
            Instr::Powf(o, a, b) => indices.extend([*o, *a, *b]),
            Instr::ExternalFun(o, f, a) => {
                let Some(external) = ev.external_fns.get(*f) else {
                    return error(pos, format!("calls the unknown function {f}"));
                };
                if let Some(body) = &external.body
                    && (body.param_count != a.len()
                        || body.result_index >= body.stack_size
                        || body.stack_size < a.len())
                {
                    return error(
                        pos,
                        format!(
                            "calls function '{external}' with {} arguments, which does not match its body",
                            a.len()
                        ),
                    );
                }
                indices.push(*o);
                indices.extend(a);
            }
            Instr::IfElse(c, l) => {
                indices.push(*c);
                target = Some(l.0);
            }
            Instr::Goto(l) => target = Some(l.0),
            Instr::Label(l) => {
                if !labels.insert(l.0) {
                    return error(pos, format!("defines label {} more than once", l.0));
                }
            }
            Instr::Join(o, c, t, f) => indices.extend([*o, *c, *t, *f]),
        }
        if let Some(&i) = indices.iter().find(|&&i| i >= stack_size) {
            return error(
                pos,
                format!("uses stack index {i}, but the stack has {stack_size} entries"),
            );
        }
        if let Some(l) = target
            && !(l > pos && matches!(instructions.get(l), Some((Instr::Label(m), _)) if m.0 == l))
        {
            return error(pos, format!("jumps to {l}, which is not a later label"));
        }
    }
    Ok(())
}

/// The validation state of a function body.
#[derive(Clone, Copy)]
enum Body {
    Unvisited,
    Visiting,
    /// The number of instructions of the body with all function bodies
    /// inlined, and the number of nested bodies, including itself.
    Visited {
        size: usize,
        height: usize,
    },
}

/// The number of instructions of a program with all function bodies inlined,
/// and the maximal number of nested bodies that it calls. `depth` is the
/// number of bodies that call the program. Fails if the number exceeds
/// `max_instructions`, or the bodies nest deeper than [`MAX_CALL_DEPTH`].
fn expanded_size<T>(
    ev: &ExpressionEvaluator<T>,
    instructions: &[(Instr, ComplexPhase)],
    bodies: &mut [Body],
    depth: usize,
    max_instructions: usize,
) -> LowerResult<(usize, usize)> {
    let too_large = || {
        Err(format!(
            "The evaluator has too many instructions when its function bodies are inlined, more than the limit of {max_instructions}"
        ))
    };
    let too_deep = |f: usize| {
        Err(format!(
            "{} is called with more than {MAX_CALL_DEPTH} nested function bodies",
            program_name(ev, Some(f))
        ))
    };
    let mut n = instructions.len();
    let mut height = 0;
    if n > max_instructions {
        return too_large();
    }
    for (instr, _) in instructions {
        let Instr::ExternalFun(_, f, _) = instr else {
            continue;
        };
        let Some(body) = &ev.external_fns[*f].body else {
            continue;
        };
        let (size, h) = match bodies[*f] {
            Body::Visited { size, height } => (size, height),
            Body::Visiting => {
                return Err(format!(
                    "{} calls itself recursively",
                    program_name(ev, Some(*f))
                ));
            }
            Body::Unvisited => {
                if depth >= MAX_CALL_DEPTH {
                    return too_deep(*f);
                }
                bodies[*f] = Body::Visiting;
                check_program(ev, Some(*f), &body.instructions, body.stack_size)?;
                let (size, h) =
                    expanded_size(ev, &body.instructions, bodies, depth + 1, max_instructions)?;
                bodies[*f] = Body::Visited {
                    size,
                    height: h + 1,
                };
                (size, h + 1)
            }
        };
        // A body that was visited from a shallower call may still nest too
        // deep from here.
        if depth + h > MAX_CALL_DEPTH {
            return too_deep(*f);
        }
        height = height.max(h);
        // Any overflow exceeds the limit.
        match n.checked_add(size) {
            Some(m) if m <= max_instructions => n = m,
            _ => return too_large(),
        }
    }
    Ok((n, height))
}

/// Validate an evaluator and return the number of its instructions with all
/// function bodies inlined.
fn validate<T>(ev: &ExpressionEvaluator<T>, max_instructions: usize) -> LowerResult<usize> {
    let stack_size = ev.stack.len();
    if ev.param_count > ev.reserved_indices || ev.reserved_indices > stack_size {
        return Err("The evaluator has an inconsistent stack layout".to_owned());
    }
    if let Some(i) = ev.result_indices.iter().find(|&&i| i >= stack_size) {
        return Err(format!(
            "The evaluator returns stack index {i}, but the stack has {stack_size} entries"
        ));
    }
    check_program(ev, None, &ev.instructions, stack_size)?;
    let mut bodies = vec![Body::Unvisited; ev.external_fns.len()];
    let (size, _) = expanded_size(ev, &ev.instructions, &mut bodies, 0, max_instructions)?;
    Ok(size)
}

impl<T: Domain> Lowerer<'_, T> {
    /// A new [`Origin`] whose annotations may be followed if `trusted`.
    fn origin(&mut self, trusted: bool) -> Origin {
        if self.trusted.len() >= MIXED as usize {
            self.overflow = true;
            return MIXED;
        }
        self.trusted.push(trusted);
        (self.trusted.len() - 1) as Origin
    }

    fn temp(&mut self) -> u32 {
        if self.next_temp >= NEG - 1 {
            self.overflow = true;
            return ZERO_SLOT;
        }
        self.next_temp += 1;
        self.next_temp - 1
    }

    fn push_operands(&mut self, refs: impl IntoIterator<Item = u32>) -> u32 {
        let start = self.operands.len();
        self.operands.extend(refs);
        if self.operands.len() > u32::MAX as usize {
            self.overflow = true;
        }
        start as u32
    }

    fn is_nonzero_constant(&self, r: Ref) -> bool {
        self.nonzero_constant
            .get(r.slot() as usize)
            .copied()
            .unwrap_or(false)
    }

    /// The component `c`, negated if `negate` is set, where the scalar
    /// evaluator multiplies `c` by `±1` or adds zeros to it. Only complex
    /// evaluators skip such operations.
    fn rescaled(&self, c: Comp, negate: bool) -> Comp {
        debug_assert!(self.complex);
        if c.is_zero() {
            return Comp::ZERO;
        }
        let zero = if self.is_nonzero_constant(c.r) || (!negate && c.zero == Zero::Positive) {
            Zero::Positive
        } else {
            Zero::Loose
        };
        Comp::new(c.r.neg_if(negate), zero)
    }

    /// The zero state of the real result of an operation that may produce a
    /// negative zero where the scalar evaluator, which computes it in the
    /// complex domain, does not.
    fn real_op_zero(&self) -> Zero {
        if self.complex {
            Zero::Loose
        } else {
            Zero::Exact
        }
    }

    /// Give a loose component the zero sign of the scalar evaluator.
    fn exact(&mut self, c: Comp) -> Comp {
        if c.zero != Zero::Loose {
            return c;
        }
        let dst = self.temp();
        self.ops.push(Op::PosZero { dst, a: c.r });
        Comp::positive(Ref::new(dst))
    }

    fn exact_val(&mut self, v: Val) -> Val {
        Val {
            re: self.exact(v.re),
            im: self.exact(v.im),
        }
    }

    /// Lower the instructions of one function, where `map` holds the value of
    /// every stack slot on entry, and return the values of the slots
    /// `results` at its end.
    fn lower_function(
        &mut self,
        function: Option<usize>,
        instructions: &[(Instr, ComplexPhase)],
        map: Vec<Slot>,
        results: &[usize],
    ) -> LowerResult<Vec<Operand>> {
        let ev = self.ev;
        // The program label of the label at an instruction index.
        let mut labels: HashMap<usize, u32> = HashMap::default();
        let mut label = |l: usize, next: &mut u32| {
            *labels.entry(l).or_insert_with(|| {
                *next += 1;
                *next - 1
            })
        };
        let lexical = map
            .iter()
            .map(|s| match *s {
                Slot::Val(_, origin) => origin,
                _ => MIXED,
            })
            .collect();
        let mut flow = Flow {
            pos: 0,
            map,
            lexical,
            log: Vec::new(),
            path: Vec::new(),
            reachable: true,
            pending: HashMap::default(),
        };

        for (pos, (instr, phase)) in instructions.iter().enumerate() {
            flow.pos = pos;
            // No lane executes the instructions between a jump and the next
            // label that is jumped to, but the annotations of later
            // instructions describe their writes.
            if !flow.reachable && !matches!(instr, Instr::Label(_)) {
                if let Some(o) = instr.output() {
                    flow.lexical[o] = MIXED;
                }
                continue;
            }
            // Real evaluators ignore the annotations.
            let promised_real = self.complex && *phase == ComplexPhase::Real;
            match instr {
                Instr::Add(o, args) | Instr::Mul(o, args) => {
                    // A single operand is copied, with its imaginary zero.
                    let real_args = match phase {
                        _ if !self.complex || args.len() < 2 => 0,
                        ComplexPhase::Real => args.len(),
                        ComplexPhase::PartialReal(n) => *n,
                        ComplexPhase::Imag | ComplexPhase::Any => 0,
                    };
                    let mut values = Vec::with_capacity(args.len());
                    let mut trusted = true;
                    for (k, &a) in args.iter().enumerate() {
                        let a = self.read(&mut flow, a);
                        trusted &= a.trusted;
                        values.push(if k < real_args && a.real_if_annotated() {
                            a.v.real_part()
                        } else {
                            a.v
                        });
                    }
                    let v = if matches!(instr, Instr::Add(..)) {
                        self.add(&values)
                    } else {
                        self.mul(&values)
                    };
                    self.define(&mut flow, *o, v, trusted);
                }
                Instr::Pow(o, b, e) => {
                    let b = self.read(&mut flow, *b);
                    // The first power is a copy.
                    let base = if promised_real && *e != 1 && b.real_if_annotated() {
                        b.v.real_part()
                    } else {
                        b.v
                    };
                    let v = self.pow(base, *e);
                    self.define(&mut flow, *o, v, b.trusted);
                }
                Instr::Powf(o, a, b) => {
                    let (a, b) = (self.read(&mut flow, *a), self.read(&mut flow, *b));
                    // A real power of real numbers, as promised by
                    // `powf_real`, if the imaginary part of the base is
                    // `+0`. A square root keeps the sign of an imaginary
                    // zero, also with a positive real part.
                    let real = !self.complex
                        || (promised_real && a.v.im.r == Ref::ZERO && b.real_if_annotated());
                    let v = if real {
                        let re = self.real_call(CallKind::Powf, &[a.v.re, b.v.re]);
                        Val::real(Comp::new(re, self.real_op_zero()))
                    } else {
                        self.complex_call(CallKind::Powf, &[a.v, b.v], false)
                    };
                    self.define(&mut flow, *o, v, a.trusted && b.trusted);
                }
                Instr::BuiltinFun(o, symbol, a) => {
                    let a = self.read(&mut flow, *a);
                    let v = self.builtin(*symbol, a.v, promised_real && a.real_if_annotated())?;
                    self.define(&mut flow, *o, v, a.trusted);
                }
                Instr::ExternalFun(o, f, args) => {
                    let mut operands = Vec::with_capacity(args.len());
                    for &a in args {
                        operands.push(self.read(&mut flow, a));
                    }
                    let mut trusted = operands.iter().all(|a| a.trusted);
                    let args: Vec<Val> = operands.iter().map(|a| a.v).collect();
                    let external = &ev.external_fns[*f];
                    let v = if let Some(body) = &external.body {
                        // The instructions of the body carry their own
                        // annotations, which describe its arguments as the
                        // annotations of the caller do; a real annotation of
                        // the call only derives from them.
                        let mut body_map = vec![Slot::Val(self.unwritten, MIXED); body.stack_size];
                        for (s, a) in body_map.iter_mut().zip(&operands) {
                            *s = Slot::Val(a.v, self.origin(a.trusted));
                        }
                        let result = self.lower_function(
                            Some(*f),
                            &body.instructions,
                            body_map,
                            &[body.result_index],
                        )?[0];
                        trusted = result.trusted;
                        result.v
                    } else if external.imp.is_none() {
                        return Err(format!(
                            "External function '{external}' does not have an implementation for {}",
                            std::any::type_name::<T>()
                        ));
                    } else if !self.complex {
                        let args: Vec<Comp> = args.iter().map(|a| a.re).collect();
                        Val::real(Comp::exact(self.real_call(CallKind::External(*f), &args)))
                    } else {
                        // `real_if_args_real`: the result is real. The
                        // function sees the signs of the imaginary zeros of
                        // its arguments, as in the scalar evaluator.
                        let real_result =
                            promised_real && operands.iter().all(|a| a.real_if_annotated());
                        self.complex_call(CallKind::External(*f), &args, real_result)
                    };
                    self.define(&mut flow, *o, v, trusted);
                }
                Instr::IfElse(c, l) => {
                    let c = self.read(&mut flow, *c).v;
                    let label = label(l.0, &mut self.next_label);
                    match flow.path.iter().find(|(d, _)| d.same_condition(c)) {
                        // No lane jumps.
                        Some((_, true)) => {}
                        // Every lane jumps.
                        Some((_, false)) => {
                            self.ops.push(Op::Jump { label });
                            let path = std::mem::take(&mut flow.path);
                            flow.jump(l.0, path, self.ops.len() - 1);
                            flow.reachable = false;
                        }
                        None => {
                            self.ops.push(Op::JumpIfZero {
                                c_re: c.re.r,
                                c_im: c.im.r,
                                label,
                            });
                            let mut path = flow.path.clone();
                            path.push((c, false));
                            flow.jump(l.0, path, self.ops.len() - 1);
                            flow.path.push((c, true));
                        }
                    }
                }
                Instr::Goto(l) => {
                    let label = label(l.0, &mut self.next_label);
                    self.ops.push(Op::Jump { label });
                    let path = std::mem::take(&mut flow.path);
                    flow.jump(l.0, path, self.ops.len() - 1);
                    flow.reachable = false;
                }
                Instr::Label(_) => {
                    let label = label(pos, &mut self.next_label);
                    self.ops.push(Op::Label { label });
                    self.merge(&mut flow);
                }
                Instr::Join(o, c, t, f) => {
                    // The scalar evaluator copies the selected value with its
                    // imaginary zero, whatever the annotation. It only reads
                    // the selected operand, which the conditions of the path
                    // may already determine.
                    let c = self.read(&mut flow, *c).v;
                    let known = flow
                        .path
                        .iter()
                        .find(|(d, _)| d.same_condition(c))
                        .map(|&(_, n)| n);
                    let (v, trusted) = match known {
                        Some(true) => {
                            let t = self.read(&mut flow, *t);
                            (t.v, t.trusted)
                        }
                        Some(false) => {
                            let f = self.read(&mut flow, *f);
                            (f.v, f.trusted)
                        }
                        None => {
                            let t = self.read_if(&mut flow, *t, (c, true));
                            let f = self.read_if(&mut flow, *f, (c, false));
                            (self.join(c, t.v, f.v), t.trusted && f.trusted)
                        }
                    };
                    self.define(&mut flow, *o, v, trusted);
                }
            }
        }

        debug_assert!(flow.pending.is_empty());
        if !flow.reachable {
            return Err(format!(
                "The end of {} is unreachable",
                program_name(ev, function)
            ));
        }
        Ok(results.iter().map(|&r| self.read(&mut flow, r)).collect())
    }

    /// Write the result `v` of the current instruction to `slot`, as a new
    /// [`Origin`] whose annotations may be followed if `trusted`.
    fn define(&mut self, flow: &mut Flow, slot: usize, v: Val, trusted: bool) {
        let origin = self.origin(trusted);
        flow.lexical[slot] = origin;
        flow.write(slot, Slot::Val(v, origin));
    }

    /// The operand `v` with origin `origin`, read from `slot`.
    fn operand(&self, flow: &Flow, slot: usize, v: Val, origin: Origin) -> Operand {
        Operand {
            v,
            trusted: origin != MIXED
                && origin == flow.lexical[slot]
                && self.trusted[origin as usize],
        }
    }

    /// The value of a stack slot in all lanes that reach the instruction.
    fn read(&mut self, flow: &mut Flow, slot: usize) -> Operand {
        let (v, origin) = match flow.map[slot] {
            Slot::Val(v, origin) => (v, origin),
            s => {
                let (v, origin) = self.materialize(s, &flow.path);
                // Later reads reuse the selection.
                flow.write(slot, Slot::Val(v, origin));
                (v, origin)
            }
        };
        self.operand(flow, slot, v, origin)
    }

    /// The value of a stack slot in the lanes that reach the instruction and
    /// where `literal` holds.
    fn read_if(&mut self, flow: &mut Flow, slot: usize, literal: Literal) -> Operand {
        let (v, origin) = match flow.map[slot] {
            Slot::Val(v, origin) => (v, origin),
            s => {
                let mut known = flow.path.clone();
                known.push(literal);
                self.materialize(s, &known)
            }
        };
        self.operand(flow, slot, v, origin)
    }

    /// Emit the selections of a value in the lanes where the `known`
    /// conditions hold. The merges form a directed acyclic graph, whose
    /// nodes are visited once each with an explicit stack, and the sides
    /// that the known conditions exclude are skipped. If no known condition
    /// is the condition of a merge that is connected to the value, see
    /// [`Components`], no side can be skipped, and the selections of the
    /// merges at their labels are reused, see [`Lowerer::hoisted`].
    fn materialize(&mut self, s: Slot, known: &[Literal]) -> Selected {
        let Slot::Merged(root) = s else {
            return unmerged(s);
        };
        let known = known_conditions(known);
        let conditions = self.components.conditions(root);
        if !known.keys().any(|k| conditions.contains(k)) {
            return self.hoisted(root);
        }
        let mut done: HashMap<usize, Selected> = HashMap::default();
        let mut stack = vec![root];
        while let Some(&i) = stack.last() {
            if done.contains_key(&i) {
                stack.pop();
                continue;
            }
            let m = self.merges[i];
            let sides = sides(&m, &known);
            let height = stack.len();
            for side in sides.into_iter().flatten() {
                if let Slot::Merged(j) = side
                    && !done.contains_key(&j)
                {
                    stack.push(j);
                }
            }
            if stack.len() > height {
                continue;
            }
            stack.pop();
            let value = |s: Slot| match s {
                Slot::Merged(j) => done[&j],
                s => unmerged(s),
            };
            let result = match sides {
                [Some(t), Some(f)] => self.select_sides(m.condition, value(t), value(f)),
                [Some(s), None] | [None, Some(s)] => value(s),
                [None, None] => unreachable!(),
            };
            done.insert(i, result);
        }
        done[&root]
    }

    /// The value `t` in the lanes where `condition` is not zero and `f`
    /// elsewhere, emitted at the end of [`Lowerer::ops`].
    fn select_sides(&mut self, condition: Val, t: Selected, f: Selected) -> Selected {
        if t == f {
            t
        } else {
            (self.join(condition, t.0, f.0), MIXED)
        }
    }

    /// The selection of the merge `root` in all lanes that reach its label,
    /// emitted right after the label. Every merge is selected at most once,
    /// and only on demand.
    ///
    /// A merged value is only read in lanes that passed its label: the edges
    /// of jumps over the label recover the value of the slot before it. The
    /// selection at the label precedes every later instruction in program
    /// order, and the kernels execute it in all lanes that reach the label,
    /// so every read of the merged value can reuse it.
    fn hoisted(&mut self, root: usize) -> Selected {
        let mut stack = vec![root];
        while let Some(&i) = stack.last() {
            if self.hoisted[i].is_some() {
                stack.pop();
                continue;
            }
            let m = self.merges[i];
            let site = &self.sites[m.site];
            let sides = sides(&m, &site.known);
            let at = site.at + 1;
            let height = stack.len();
            for side in sides.into_iter().flatten() {
                if let Slot::Merged(j) = side
                    && self.hoisted[j].is_none()
                {
                    stack.push(j);
                }
            }
            if stack.len() > height {
                continue;
            }
            stack.pop();
            let value = |s: Slot| match s {
                Slot::Merged(j) => self.hoisted[j].expect("the sides are visited first"),
                s => unmerged(s),
            };
            let result = match sides {
                [Some(t), Some(f)] => {
                    let (t, f) = (value(t), value(f));
                    let mark = self.ops.len();
                    let result = self.select_sides(m.condition, t, f);
                    self.move_ops(mark, at);
                    result
                }
                [Some(s), None] | [None, Some(s)] => value(s),
                [None, None] => unreachable!(),
            };
            self.hoisted[i] = Some(result);
        }
        self.hoisted[root].expect("the merge was selected")
    }

    /// The value `nonzero` in the lanes where `condition` is not zero and
    /// `zero` elsewhere, created by the label `site`. Equal sides need no
    /// merge, and they keep the conditions of the merges that they are
    /// connected to apart from `condition`.
    fn merged(&mut self, condition: Val, nonzero: Slot, zero: Slot, site: usize) -> Slot {
        if nonzero == zero {
            return nonzero;
        }
        self.merges.push(Merge {
            condition,
            nonzero,
            zero,
            site,
        });
        self.hoisted.push(None);
        let merged = |s: Slot| match s {
            Slot::Merged(j) => Some(j),
            _ => None,
        };
        self.components
            .push(condition.condition_key(), [merged(nonzero), merged(zero)]);
        Slot::Merged(self.merges.len() - 1)
    }

    /// Merge the lanes that reach the label at the current instruction, the
    /// last one emitted, by a jump or by falling through.
    fn merge(&mut self, flow: &mut Flow) {
        let label_at = self.ops.len() - 1;
        let mut edges = flow.pending.remove(&flow.pos).unwrap_or_default();
        if flow.reachable {
            edges.push(Edge {
                log: flow.log.len(),
                path: std::mem::take(&mut flow.path),
                at: label_at,
            });
        }
        flow.reachable = !edges.is_empty();
        let Some(start) = edges.iter().map(|e| e.log).min() else {
            return;
        };
        // The conditions that hold on every edge.
        let path = common_literals(edges.iter().map(|e| e.path.as_slice()));
        if start < flow.log.len() {
            // The slots written since the oldest edge, and their values on
            // every edge.
            let mut slots: Vec<usize> = flow.log[start..].iter().map(|&(s, _)| s).collect();
            slots.sort_unstable();
            slots.dedup();
            let index: HashMap<usize, usize> =
                slots.iter().enumerate().map(|(k, &s)| (s, k)).collect();
            let values: Vec<Vec<Slot>> = edges
                .iter()
                .map(|e| {
                    let mut v: Vec<Slot> = slots.iter().map(|&s| flow.map[s]).collect();
                    for &(s, old) in flow.log[e.log..].iter().rev() {
                        v[index[&s]] = old;
                    }
                    v
                })
                .collect();
            let mut tree = None;
            let mut site = None;
            for (k, &s) in slots.iter().enumerate() {
                let value = |e: usize| values[e][k];
                let v = if (1..edges.len()).all(|e| value(e) == value(0)) {
                    value(0)
                } else {
                    let tree = tree.get_or_insert_with(|| decision_tree(&edges));
                    let site = *site.get_or_insert_with(|| {
                        self.sites.push(Site {
                            at: label_at,
                            known: known_conditions(&path),
                        });
                        self.sites.len() - 1
                    });
                    match self.decide(tree, site, value) {
                        Some(v) => v,
                        None => self.copies(&edges, value),
                    }
                };
                if v != flow.map[s] {
                    flow.write(s, v);
                }
            }
        }
        flow.path = path;
        if flow.pending.is_empty() {
            flow.log.clear();
        }
    }

    /// The value of a slot that is `value(e)` on the edge `e`, selected per
    /// lane by the decision tree of the edges, or `None` if the edges of one
    /// of its leaves disagree.
    fn decide(
        &mut self,
        tree: &[Decision],
        site: usize,
        value: impl Fn(usize) -> Slot,
    ) -> Option<Slot> {
        // Check every leaf before any merge is created, so that a failure
        // leaves no merges behind in the sets of their sides.
        let agree = |set: &[usize]| {
            let first = value(set[0]);
            set[1..].iter().all(|&e| value(e) == first)
        };
        if !tree.iter().all(|d| match d {
            Decision::Leaf(set) => agree(set),
            Decision::Split { .. } => true,
        }) {
            return None;
        }
        // Every node comes before its children, which replace the
        // placeholders first.
        let mut slots = vec![Slot::Merged(usize::MAX); tree.len()];
        for i in (0..tree.len()).rev() {
            slots[i] = match &tree[i] {
                Decision::Leaf(set) => value(set[0]),
                Decision::Split {
                    condition,
                    nonzero,
                    zero,
                } => self.merged(*condition, slots[*nonzero], slots[*zero], site),
            };
        }
        Some(slots[0])
    }

    /// The value of a slot that is `value(e)` on the edge `e`, in registers
    /// that every edge writes before its jump. Components on which the edges
    /// agree are shared.
    ///
    /// The kernels execute a conditional jump in all active lanes, so the
    /// copies before it also write the registers in the lanes that do not
    /// jump. Each of these lanes writes them again before the edge that it
    /// takes later.
    fn copies(&mut self, edges: &[Edge], value: impl Fn(usize) -> Slot) -> Slot {
        let mut values = Vec::with_capacity(edges.len());
        let mut ats = Vec::with_capacity(edges.len());
        for (e, edge) in edges.iter().enumerate() {
            // Select a merged value on the edge, in the lanes that take it.
            let mark = self.ops.len();
            let (v, _) = self.materialize(value(e), &edge.path);
            self.move_ops(mark, edge.at);
            values.push(v);
            ats.push(edge.at);
        }
        let mut re: Vec<Comp> = values.iter().map(|v| v.re).collect();
        let mut im: Vec<Comp> = values.iter().map(|v| v.im).collect();
        let re = self.copy_component(&ats, &mut re);
        let im = self.copy_component(&ats, &mut im);
        Slot::Val(Val { re, im }, MIXED)
    }

    /// The component that is `comps[e]` on the edge whose jump, or label, is
    /// at `ats[e]`: the common one if the edges agree, and otherwise a
    /// register that every edge writes with an [`Op::Copy`].
    fn copy_component(&mut self, ats: &[usize], comps: &mut [Comp]) -> Comp {
        // A loose component can only be merged with components whose zero is
        // positive in the scalar evaluator, as in `select`.
        if comps.iter().any(|c| c.zero == Zero::Loose)
            && comps.iter().any(|c| c.zero == Zero::Exact)
        {
            for (c, &at) in comps.iter_mut().zip(ats) {
                let mark = self.ops.len();
                *c = self.exact(*c);
                self.move_ops(mark, at);
            }
        }
        let zero = if comps.iter().any(|c| c.zero == Zero::Loose) {
            Zero::Loose
        } else if comps.iter().all(|c| c.zero == Zero::Positive) {
            Zero::Positive
        } else {
            Zero::Exact
        };
        let first = comps[0].r;
        if comps.iter().all(|c| c.r == first) {
            return Comp::new(first, zero);
        }
        let dst = self.temp();
        for (c, &at) in comps.iter().zip(ats) {
            self.inserts.push((at, Op::Copy { dst, a: c.r }));
        }
        Comp::new(Ref::new(dst), zero)
    }

    /// Move the instructions emitted since `mark` before the instruction at
    /// `at`.
    fn move_ops(&mut self, mark: usize, at: usize) {
        self.inserts
            .extend(self.ops.drain(mark..).map(|op| (at, op)));
    }

    /// Sum real components from left to right, skipping structural zeros.
    /// The scalar evaluator adds every term, so the sum is never a negative
    /// zero.
    fn sum(&mut self, terms: impl Iterator<Item = Comp>) -> Comp {
        let terms: Vec<Comp> = terms.filter(|t| !t.is_zero()).collect();
        match *terms {
            [] => Comp::ZERO,
            [a] => self.rescaled(a, false),
            [a, b] => {
                let dst = self.temp();
                self.ops.push(Op::Add {
                    dst,
                    a: a.r,
                    b: b.r,
                });
                Comp::positive(Ref::new(dst))
            }
            _ => {
                let dst = self.temp();
                let start = self.push_operands(terms.iter().map(|t| t.r.0));
                self.ops.push(Op::Sum {
                    dst,
                    start,
                    len: terms.len() as u32,
                });
                Comp::positive(Ref::new(dst))
            }
        }
    }

    /// Multiply real components from left to right, keeping the sign of every
    /// factor on its operand, as the scalar evaluator does. Complex evaluators
    /// fold factors of `±1` into the sign of another factor.
    fn product(&mut self, factors: &[Comp]) -> Comp {
        let mut negative = false;
        let mut kept: Vec<Ref> = Vec::with_capacity(factors.len());
        let mut single = Comp::ZERO;
        for f in factors {
            if self.complex && f.r.slot() == ONE_SLOT {
                negative ^= f.r.is_negative();
            } else {
                kept.push(f.r);
                single = *f;
            }
        }
        match *kept {
            [] => Comp::positive(Ref::ONE.neg_if(negative)),
            [_] if self.complex => self.rescaled(single, negative),
            [_] => single,
            [a, b] => {
                let dst = self.temp();
                self.ops.push(Op::Mul {
                    dst,
                    a: a.neg_if(negative),
                    b,
                });
                Comp::positive(Ref::new(dst))
            }
            _ => {
                kept[0] = kept[0].neg_if(negative);
                let dst = self.temp();
                let start = self.push_operands(kept.iter().map(|r| r.0));
                self.ops.push(Op::Prod {
                    dst,
                    start,
                    len: kept.len() as u32,
                });
                Comp::positive(Ref::new(dst))
            }
        }
    }

    /// A factor `-c` of a product.
    fn negated_factor(&self, c: Comp) -> Comp {
        self.rescaled(c, true)
    }

    fn add(&mut self, args: &[Val]) -> Val {
        if let [a] = args {
            return *a;
        }
        let re = self.sum(args.iter().map(|a| a.re));
        let im = self.sum(args.iter().map(|a| a.im));
        Val { re, im }
    }

    /// Multiply from left to right, as the scalar evaluator does, but skip
    /// products with structural zeros.
    fn mul(&mut self, args: &[Val]) -> Val {
        if let [a] = args {
            return *a;
        }
        let mut acc = Product::Scalar {
            factors: Vec::new(),
            imag: false,
        };
        for &b in args {
            acc = match (acc, b.phase()) {
                (Product::Zero, _) | (_, Phase::Zero) => Product::Zero,
                (Product::Scalar { mut factors, imag }, Phase::Real) => {
                    factors.push(b.re);
                    Product::Scalar { factors, imag }
                }
                (Product::Scalar { mut factors, imag }, Phase::Imag) => {
                    // i * i = -1
                    factors.push(if imag {
                        self.negated_factor(b.im)
                    } else {
                        b.im
                    });
                    Product::Scalar {
                        factors,
                        imag: !imag,
                    }
                }
                (Product::Scalar { factors, imag }, Phase::Complex) => {
                    if factors.is_empty() {
                        Product::Complex {
                            re: vec![b.re],
                            im: vec![b.im],
                        }
                    } else {
                        let s = self.product(&factors);
                        if imag {
                            // (i s) (b.re + i b.im) = -s b.im + i s b.re
                            Product::Complex {
                                re: vec![s, self.negated_factor(b.im)],
                                im: vec![s, b.re],
                            }
                        } else {
                            Product::Complex {
                                re: vec![s, b.re],
                                im: vec![s, b.im],
                            }
                        }
                    }
                }
                (Product::Complex { mut re, mut im }, Phase::Real) => {
                    re.push(b.re);
                    im.push(b.re);
                    Product::Complex { re, im }
                }
                (Product::Complex { mut re, mut im }, Phase::Imag) => {
                    // (re + i im) (i t) = -im t + i re t
                    im.push(self.negated_factor(b.im));
                    re.push(b.im);
                    Product::Complex { re: im, im: re }
                }
                (Product::Complex { re, im }, Phase::Complex) => {
                    let a = Val {
                        re: self.product(&re),
                        im: self.product(&im),
                    };
                    let v = self.cmul(a, b);
                    Product::Complex {
                        re: vec![v.re],
                        im: vec![v.im],
                    }
                }
            };
        }

        match acc {
            Product::Zero => Val::ZERO,
            Product::Scalar { factors, imag } => {
                let s = self.product(&factors);
                if imag { Val::imag(s) } else { Val::real(s) }
            }
            Product::Complex { re, im } => Val {
                re: self.product(&re),
                im: self.product(&im),
            },
        }
    }

    fn cmul(&mut self, a: Val, b: Val) -> Val {
        let (re, im) = (self.temp(), self.temp());
        let start = self.push_operands([a.re.r.0, a.im.r.0, b.re.r.0, b.im.r.0]);
        self.ops.push(Op::CMul { re, im, start });
        Val {
            re: Comp::positive(Ref::new(re)),
            im: Comp::positive(Ref::new(im)),
        }
    }

    /// `1 / a`, which is never a zero for a finite `a`.
    fn inv(&mut self, a: Ref) -> Comp {
        let dst = self.temp();
        self.ops.push(Op::Inv { dst, a });
        Comp::new(
            Ref::new(dst),
            if self.complex {
                Zero::Positive
            } else {
                Zero::Exact
            },
        )
    }

    fn cinv(&mut self, a: Val) -> Val {
        let (re, im) = (self.temp(), self.temp());
        self.ops.push(Op::CInv {
            re,
            im,
            a_re: a.re.r,
            a_im: a.im.r,
        });
        Val {
            re: Comp::positive(Ref::new(re)),
            im: Comp::positive(Ref::new(im)),
        }
    }

    /// `a^n` for a real `a` and `n >= 2`, or `n = 1` in a real evaluator. The
    /// scalar evaluator of a complex evaluator computes it with complex
    /// multiplications, which never produce a negative zero.
    fn real_pow(&mut self, a: Ref, n: u64) -> Comp {
        let dst = self.temp();
        let exp = self.push_operands([n as u32, (n >> 32) as u32]);
        self.ops.push(Op::Pow { dst, a, exp });
        Comp::new(Ref::new(dst), self.real_op_zero())
    }

    /// `b^e`, computed as the scalar evaluator does: `1 / b` for `e = -1` and
    /// `1 / b^-e` for `e < -1`.
    fn pow(&mut self, b: Val, e: i64) -> Val {
        if e == 0 {
            return Val::real(Comp::positive(Ref::ONE));
        }
        if e == 1 {
            // `Complex::pow` copies its base, while `DoubleFloat::pow`
            // multiplies it by one, which normalizes the low word of a zero.
            return if self.complex {
                b
            } else {
                Val::real(self.real_pow(b.re.r, 1))
            };
        }
        let n = e.unsigned_abs();
        match b.phase() {
            Phase::Zero | Phase::Real => {
                let p = if n == 1 {
                    b.re
                } else {
                    self.real_pow(b.re.r, n)
                };
                Val::real(if e < 0 { self.inv(p.r) } else { p })
            }
            Phase::Imag => {
                // (i t)^e = i^e t^e
                let p = if n == 1 {
                    b.im
                } else {
                    self.real_pow(b.im.r, n)
                };
                let p = if e < 0 { self.inv(p.r) } else { p };
                let p = |this: &Self, negate| this.rescaled(p, negate);
                match e.rem_euclid(4) {
                    0 => Val::real(p(self, false)),
                    1 => Val::imag(p(self, false)),
                    2 => Val::real(p(self, true)),
                    _ => Val::imag(p(self, true)),
                }
            }
            Phase::Complex => {
                let p = if n == 1 {
                    b
                } else {
                    let (re, im) = (self.temp(), self.temp());
                    let start =
                        self.push_operands([b.re.r.0, b.im.r.0, n as u32, (n >> 32) as u32]);
                    self.ops.push(Op::CPow { re, im, start });
                    Val {
                        re: Comp::positive(Ref::new(re)),
                        im: Comp::positive(Ref::new(im)),
                    }
                };
                if e < 0 { self.cinv(p) } else { p }
            }
        }
    }

    /// Emit a call evaluated lane by lane in the real domain on the real
    /// components `args`, and return the real component of the result.
    fn real_call(&mut self, kind: CallKind, args: &[Comp]) -> Ref {
        let re = self.temp();
        let start = self.push_operands(args.iter().map(|a| a.r.0));
        let call = self.calls.len() as u32;
        self.calls.push(CallSite {
            kind,
            complex: false,
            args: start,
            arg_count: args.len() as u32,
            out: [re, NO_SLOT],
        });
        self.ops.push(Op::Call { call });
        Ref::new(re)
    }

    /// Emit a call evaluated lane by lane in the complex domain. If
    /// `real_result` is set, the imaginary component of the result is
    /// discarded and taken to be `+0`.
    fn complex_call(&mut self, kind: CallKind, args: &[Val], real_result: bool) -> Val {
        debug_assert!(self.complex);
        // The functions see the signs of zeros.
        let args: Vec<Val> = args.iter().map(|&a| self.exact_val(a)).collect();
        let re = self.temp();
        let im = if real_result { NO_SLOT } else { self.temp() };
        let start = self.push_operands(args.iter().flat_map(|a| [a.re.r.0, a.im.r.0]));
        let call = self.calls.len() as u32;
        self.calls.push(CallSite {
            kind,
            complex: true,
            args: start,
            arg_count: args.len() as u32,
            out: [re, im],
        });
        self.ops.push(Op::Call { call });
        Val {
            re: Comp::exact(Ref::new(re)),
            im: if im == NO_SLOT {
                Comp::ZERO
            } else {
                Comp::exact(Ref::new(im))
            },
        }
    }

    /// A built-in function. If `promised_real` is set, the argument and the
    /// result are real up to the sign of their imaginary zeros: `sin`, `cos`,
    /// `log` and `abs`, whose scalar results do not depend on the sign, use
    /// the real part of the argument, and `exp` and `sqrt` pass its imaginary
    /// part through.
    fn builtin(&mut self, symbol: Symbol, a: Val, promised_real: bool) -> LowerResult<Val> {
        let a = if promised_real
            && matches!(
                symbol.get_id(),
                Symbol::SIN_ID | Symbol::COS_ID | Symbol::LOG_ID | Symbol::ABS_ID
            ) {
            a.real_part()
        } else {
            a
        };
        let real = promised_real || a.is_real();
        let (kind, maps_reals_to_reals) = match symbol.get_id() {
            Symbol::EXP_ID => (CallKind::Exp, true),
            Symbol::SIN_ID => (CallKind::Sin, true),
            Symbol::COS_ID => (CallKind::Cos, true),
            Symbol::LOG_ID => (CallKind::Log, false),
            Symbol::SQRT_ID => {
                return Ok(if !self.complex || promised_real {
                    // As promised by `sqrt_real`, the argument is not negative:
                    // `sqrt(a ± 0i) = sqrt(a) ± 0i`.
                    let dst = self.temp();
                    self.ops.push(Op::Sqrt { dst, a: a.re.r });
                    Val {
                        re: Comp::new(Ref::new(dst), self.real_op_zero()),
                        im: a.im,
                    }
                } else {
                    self.complex_call(CallKind::Sqrt, &[a], false)
                });
            }
            Symbol::ABS_ID => {
                return Ok(match a.phase() {
                    Phase::Zero => Val::ZERO,
                    Phase::Real | Phase::Imag => {
                        let dst = self.temp();
                        let a = if a.is_real() { a.re } else { a.im };
                        self.ops.push(Op::Abs { dst, a: a.r });
                        Val::real(Comp::positive(Ref::new(dst)))
                    }
                    Phase::Complex => self.complex_call(CallKind::Norm, &[a], true),
                });
            }
            Symbol::CONJ_ID => {
                let im = self.exact(a.im);
                return Ok(Val {
                    re: a.re,
                    im: im.negated(),
                });
            }
            _ => {
                return Err(format!(
                    "Unsupported built-in function {} in bytecode lowering",
                    symbol
                ));
            }
        };
        // exp, sin and cos map reals to reals; log only when promised by
        // `log_real`.
        if !self.complex || (real && (maps_reals_to_reals || promised_real)) {
            let re = self.real_call(kind, &[a.re]);
            if !self.complex {
                return Ok(Val::real(Comp::exact(re)));
            }
            // The complex functions of the scalar evaluator compute the real
            // part with multiplications; exp(a ± 0i) = exp(a) ± 0i keeps the
            // sign of the zero, and sin, cos and log return +0.
            let zero = match kind {
                CallKind::Exp | CallKind::Cos | CallKind::Log => Zero::Positive,
                _ => Zero::Loose,
            };
            let im = if kind == CallKind::Exp {
                a.im
            } else {
                Comp::ZERO
            };
            return Ok(Val {
                re: Comp::new(re, zero),
                im,
            });
        }
        Ok(self.complex_call(kind, &[a], false))
    }

    fn join(&mut self, c: Val, t: Val, f: Val) -> Val {
        let mut cond = None;
        let re = self.select(&mut cond, c, t.re, f.re);
        let im = self.select(&mut cond, c, t.im, f.im);
        Val { re, im }
    }

    /// Select `t` in the lanes where `c` is not zero and `f` elsewhere.
    fn select(&mut self, cond: &mut Option<u32>, c: Val, t: Comp, f: Comp) -> Comp {
        if t == f {
            return t;
        }
        // A loose component can only be selected next to another component
        // whose zero is positive in the scalar evaluator.
        let loose = |c: Comp| c.zero == Zero::Loose;
        let positive_or_loose = |c: Comp| c.zero != Zero::Exact;
        let (t, f) = if (loose(t) || loose(f)) && !(positive_or_loose(t) && positive_or_loose(f)) {
            (self.exact(t), self.exact(f))
        } else {
            (t, f)
        };
        let zero = match (t.zero, f.zero) {
            (Zero::Loose, _) | (_, Zero::Loose) => Zero::Loose,
            (Zero::Positive, Zero::Positive) => Zero::Positive,
            _ => Zero::Exact,
        };
        if t.r == f.r {
            return Comp::new(t.r, zero);
        }
        let cond = *cond.get_or_insert_with(|| self.push_operands([c.re.r.0, c.im.r.0]));
        let dst = self.temp();
        self.ops.push(Op::Select {
            dst,
            cond,
            t: t.r,
            f: f.r,
        });
        Comp::new(Ref::new(dst), zero)
    }
}

/// Insert every instruction of `inserts` before the instruction of `ops` at its
/// index, keeping the order of the instructions inserted at one index. The
/// instructions inserted at the end of `ops` are appended, such as the
/// selections after a label that is the last instruction.
fn insert_ops(ops: Vec<Op>, mut inserts: Vec<(usize, Op)>) -> Vec<Op> {
    if inserts.is_empty() {
        return ops;
    }
    inserts.sort_by_key(|&(at, _)| at);
    let len = ops.len();
    let mut result = Vec::with_capacity(ops.len() + inserts.len());
    let mut inserts = inserts.into_iter().peekable();
    for (i, op) in ops.into_iter().enumerate() {
        while let Some((_, inserted)) = inserts.next_if(|&(at, _)| at == i) {
            result.push(inserted);
        }
        result.push(op);
    }
    for (at, inserted) in inserts {
        debug_assert_eq!(at, len);
        result.push(inserted);
    }
    result
}

fn is_impure(program: &Program, op: &Op) -> bool {
    match op {
        Op::Call { call } => matches!(program.calls[*call as usize].kind, CallKind::External(_)),
        Op::JumpIfZero { .. } | Op::Jump { .. } | Op::Label { .. } => true,
        _ => false,
    }
}

/// Remove instructions whose results are never used, and the parameter
/// components that are never read. All jumps go forward, so every use follows
/// its definitions in program order.
fn eliminate_dead_code(program: &mut Program) {
    let mut live = vec![false; program.slot_count as usize];
    for o in &program.outputs {
        live[o[0].slot() as usize] = true;
        live[o[1].slot() as usize] = true;
    }
    let mut keep = vec![false; program.ops.len()];
    for (i, op) in program.ops.iter().enumerate().rev() {
        let mut needed = is_impure(program, op);
        program.for_each_output(op, |d| needed |= live[d as usize]);
        if needed {
            keep[i] = true;
            program.for_each_input(op, |r| live[r.slot() as usize] = true);
        }
    }

    let mut calls = Vec::new();
    let mut ops = Vec::with_capacity(program.ops.len());
    for (op, keep) in program.ops.iter().zip(keep) {
        if !keep {
            continue;
        }
        if let Op::Call { call } = op {
            let mut site = program.calls[*call as usize];
            // Drop unused result components.
            for o in &mut site.out {
                if *o != NO_SLOT && !live[*o as usize] {
                    *o = NO_SLOT;
                }
            }
            ops.push(Op::Call {
                call: calls.len() as u32,
            });
            calls.push(site);
        } else {
            ops.push(*op);
        }
    }
    program.ops = ops;
    program.calls = calls;
    for p in &mut program.params {
        for s in p.iter_mut() {
            if *s != NO_SLOT && !live[*s as usize] {
                *s = NO_SLOT;
            }
        }
    }
}

/// Number the labels in program order.
fn renumber_labels(program: &mut Program) {
    let mut map = vec![u32::MAX; program.label_count as usize];
    let mut next = 0;
    for op in &program.ops {
        if let Op::Label { label } = op {
            map[*label as usize] = next;
            next += 1;
        }
    }
    for op in &mut program.ops {
        match op {
            Op::Label { label } | Op::Jump { label } | Op::JumpIfZero { label, .. } => {
                debug_assert_ne!(map[*label as usize], u32::MAX);
                *label = map[*label as usize];
            }
            _ => {}
        }
    }
    program.label_count = next;
}

/// Assign the virtual registers from `first_temp` onwards to slots, reusing a
/// slot after the last read of its value. All jumps go forward and every lane
/// executes a subsequence of the program order, so a value stays intact from
/// its first definition up to its last read in program order in every lane.
/// The only registers with several definitions are those that the edges into
/// a label copy to, which all precede the reads after the label.
fn assign_slots(program: &mut Program, first_temp: u32) {
    const UNREAD: usize = usize::MAX;
    const FOREVER: usize = usize::MAX - 1;
    let n = program.slot_count as usize;
    let first = first_temp as usize;
    let mut last_read = vec![UNREAD; n];
    for (i, op) in program.ops.iter().enumerate() {
        program.for_each_input(op, |r| {
            let s = r.slot() as usize;
            if s >= first {
                last_read[s] = i;
            }
        });
    }
    for o in &program.outputs {
        for r in o {
            let s = r.slot() as usize;
            if s >= first {
                last_read[s] = FOREVER;
            }
        }
    }

    let mut slot = vec![u32::MAX; n];
    let mut freed = vec![false; n];
    let mut free: Vec<u32> = Vec::new();
    let mut next = first_temp;
    let mut unread = Vec::new();
    for (i, op) in program.ops.iter().enumerate() {
        program.for_each_input(op, |r| {
            let s = r.slot() as usize;
            if s >= first && last_read[s] == i && !freed[s] {
                freed[s] = true;
                free.push(slot[s]);
            }
        });
        program.for_each_output(op, |d| {
            let d = d as usize;
            debug_assert!(d >= first);
            // A register that the edges into a label copy to keeps its slot
            // from the first copy to its last read, which follows all copies.
            if slot[d] != u32::MAX {
                debug_assert!(!freed[d] && last_read[d] != UNREAD && last_read[d] > i);
                return;
            }
            slot[d] = free.pop().unwrap_or_else(|| {
                next += 1;
                next - 1
            });
            if last_read[d] == UNREAD {
                unread.push(slot[d]);
            }
        });
        free.append(&mut unread);
    }

    program.remap_slots(|s| {
        if s < first_temp || s == NO_SLOT {
            s
        } else {
            debug_assert_ne!(slot[s as usize], u32::MAX);
            slot[s as usize]
        }
    });
    program.slot_count = next;
}

//! The flat, precision-independent bytecode of a [`BytecodeEvaluator`](super::BytecodeEvaluator).
//!
//! Every slot holds one real number per lane. A complex value is a pair of
//! independent slot references, so that rotations by `i`, negations and
//! conjugations are free: they only change which slot, with which sign, a
//! consumer reads.
//!
//! Nothing in the program depends on the precision except the constants,
//! which are stored as double-double pairs. The kernels decide how many words
//! a slot takes per lane: the double-double kernels use two (high and low
//! parts). A kernel for `f64` and `Complex<f64>` would use one word per slot
//! and the same lowering.

/// The sign bit of a [`Ref`].
pub(super) const NEG: u32 = 1 << 31;
/// The slot that always holds zero.
pub(super) const ZERO_SLOT: u32 = 0;
/// The slot that always holds one.
pub(super) const ONE_SLOT: u32 = 1;
/// A missing slot: an unused parameter component or result of a call.
pub(super) const NO_SLOT: u32 = u32::MAX;

/// A reference to a slot, optionally negated.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Ref(pub(super) u32);

impl Ref {
    pub(super) const ZERO: Ref = Ref(ZERO_SLOT);
    pub(super) const ONE: Ref = Ref(ONE_SLOT);

    #[inline(always)]
    pub(super) const fn new(slot: u32) -> Self {
        Ref(slot)
    }

    #[inline(always)]
    pub(super) const fn slot(self) -> u32 {
        self.0 & !NEG
    }

    #[inline(always)]
    pub(super) const fn is_negative(self) -> bool {
        self.0 & NEG != 0
    }

    #[inline(always)]
    pub(super) const fn neg(self) -> Self {
        Ref(self.0 ^ NEG)
    }

    #[inline(always)]
    pub(super) const fn neg_if(self, negative: bool) -> Self {
        Ref(self.0 ^ ((negative as u32) << 31))
    }

    /// The structural zero, of either sign.
    #[inline(always)]
    pub(super) const fn is_zero(self) -> bool {
        self.slot() == ZERO_SLOT
    }

    #[inline(always)]
    pub(super) fn map_slot(self, f: impl FnOnce(u32) -> u32) -> Self {
        Ref(f(self.slot()) | (self.0 & NEG))
    }
}

/// One bytecode instruction. Destinations are unsigned slots and operands are
/// signed [`Ref`]s. Variable-length operand lists live in [`Program::operands`].
///
/// Every instruction reads all of its operands for a lane before it writes any
/// of its results for that lane, so a destination may share a slot with an
/// operand of the same instruction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Op {
    /// `dst = a + b`
    Add { dst: u32, a: Ref, b: Ref },
    /// `dst = t0 + t1 + ...`, accumulated from left to right over
    /// `operands[start..start + len]` (`len >= 3`).
    Sum { dst: u32, start: u32, len: u32 },
    /// `dst = a * b`
    Mul { dst: u32, a: Ref, b: Ref },
    /// `dst = f0 * f1 * ...`, accumulated from left to right over
    /// `operands[start..start + len]` (`len >= 3`).
    Prod { dst: u32, start: u32, len: u32 },
    /// `(re, im) = (a.re + i a.im) * (b.re + i b.im)` with the operands
    /// `operands[start..start + 4] = [a.re, a.im, b.re, b.im]`.
    CMul { re: u32, im: u32, start: u32 },
    /// `dst = 1 / a`
    Inv { dst: u32, a: Ref },
    /// `(re, im) = 1 / (a_re + i a_im)`
    CInv {
        re: u32,
        im: u32,
        a_re: Ref,
        a_im: Ref,
    },
    /// `dst = sqrt(a)` for a real `a`.
    Sqrt { dst: u32, a: Ref },
    /// `dst = |a|` for a real `a`.
    Abs { dst: u32, a: Ref },
    /// `dst = a`, bit for bit. The lowering writes a slot that the branches
    /// into a label set differently with a copy before every jump to the label
    /// and before the label itself, so that every lane keeps the value of the
    /// path that it took.
    Copy { dst: u32, a: Ref },
    /// `dst = a` with negative zero words replaced by positive zeros, which is
    /// what a double-double multiplication by one or addition of zero does to
    /// a finite value.
    PosZero { dst: u32, a: Ref },
    /// `dst = a^e` for an integer `e >= 1`, stored as two words at
    /// `operands[exp]`. Complex evaluators emit `e >= 2`; real evaluators also
    /// emit `e = 1`, because `DoubleFloat::pow(1)` multiplies by one, which
    /// normalizes the low word of a zero.
    Pow { dst: u32, a: Ref, exp: u32 },
    /// `(re, im) = (a.re + i a.im)^e` with `operands[start..start + 4] =
    /// [a.re, a.im, e_lo, e_hi]` and `e >= 2`.
    CPow { re: u32, im: u32, start: u32 },
    /// `dst = c != 0 ? t : f` with the condition components at
    /// `operands[cond..cond + 2]`.
    Select { dst: u32, cond: u32, t: Ref, f: Ref },
    /// Jump to `label` in the lanes where `c_re + i c_im` is zero.
    JumpIfZero { c_re: Ref, c_im: Ref, label: u32 },
    /// Jump to `label` in all active lanes.
    Jump { label: u32 },
    /// A jump target. Labels are numbered in program order.
    Label { label: u32 },
    /// A scalar call, evaluated lane by lane, see [`Program::calls`].
    Call { call: u32 },
}

/// A function evaluated lane by lane in the scalar domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallKind {
    /// The exponential function.
    Exp,
    /// The natural logarithm.
    Log,
    /// The sine.
    Sin,
    /// The cosine.
    Cos,
    /// The square root of a complex number.
    Sqrt,
    /// The absolute value of a complex number.
    Norm,
    /// A power with a floating-point exponent.
    Powf,
    /// A registered external function, by its index in the evaluator.
    External(usize),
}

/// A call evaluated lane by lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CallSite {
    pub(super) kind: CallKind,
    /// Evaluate in the complex domain rather than in the real domain.
    pub(super) complex: bool,
    /// The start of the arguments in [`Program::operands`]: the real and
    /// imaginary component of every argument of a complex call, and the real
    /// component of every argument of a real call.
    pub(super) args: u32,
    /// The number of arguments.
    pub(super) arg_count: u32,
    /// The slots of the real and imaginary component of the result, or
    /// [`NO_SLOT`] if the component is not needed.
    pub(super) out: [u32; 2],
}

impl CallSite {
    /// The number of operands per argument.
    #[inline(always)]
    pub(super) fn stride(&self) -> usize {
        1 + self.complex as usize
    }

    /// The range of the arguments in [`Program::operands`].
    #[inline(always)]
    pub(super) fn arg_range(&self) -> std::ops::Range<usize> {
        let start = self.args as usize;
        start..start + self.arg_count as usize * self.stride()
    }
}

/// The location of an output component and whether it is negated. Structural
/// zeros refer to [`ZERO_SLOT`].
pub(super) type OutputRef = [Ref; 2];

/// A lowered program.
#[derive(Clone, Debug)]
pub(super) struct Program {
    pub(super) ops: Vec<Op>,
    pub(super) operands: Vec<u32>,
    pub(super) calls: Vec<CallSite>,
    /// The number of slots per lane.
    pub(super) slot_count: u32,
    /// The constant slots and their double-double value `(hi, lo)`. Slots
    /// [`ZERO_SLOT`] and [`ONE_SLOT`] are included.
    pub(super) constants: Vec<(u32, [f64; 2])>,
    /// The slots of the real and imaginary component of every parameter, or
    /// [`NO_SLOT`] for a component that is never read: the imaginary
    /// component of a parameter declared real, or a component that no
    /// instruction or output uses.
    pub(super) params: Vec<[u32; 2]>,
    pub(super) outputs: Vec<OutputRef>,
    /// The number of labels.
    pub(super) label_count: u32,
    /// The program counter of every label.
    pub(super) label_pc: Vec<u32>,
    /// The number of instructions of the source evaluator, including inlined
    /// function bodies.
    pub(super) source_instructions: usize,
}

impl Program {
    /// Call `f` on every operand slot of `op`, including those in the operand
    /// pool.
    pub(super) fn for_each_input(&self, op: &Op, mut f: impl FnMut(Ref)) {
        let operands = &self.operands;
        match *op {
            Op::Inv { a, .. }
            | Op::Sqrt { a, .. }
            | Op::Abs { a, .. }
            | Op::Copy { a, .. }
            | Op::PosZero { a, .. }
            | Op::Pow { a, .. } => f(a),
            Op::Add { a, b, .. } | Op::Mul { a, b, .. } => {
                f(a);
                f(b);
            }
            Op::Sum { start, len, .. } | Op::Prod { start, len, .. } => {
                for r in &operands[start as usize..(start + len) as usize] {
                    f(Ref(*r));
                }
            }
            Op::CMul { start, .. } => {
                for r in &operands[start as usize..start as usize + 4] {
                    f(Ref(*r));
                }
            }
            Op::CPow { start, .. } => {
                f(Ref(operands[start as usize]));
                f(Ref(operands[start as usize + 1]));
            }
            Op::CInv { a_re, a_im, .. } => {
                f(a_re);
                f(a_im);
            }
            Op::Select { cond, t, f: e, .. } => {
                f(Ref(operands[cond as usize]));
                f(Ref(operands[cond as usize + 1]));
                f(t);
                f(e);
            }
            Op::JumpIfZero { c_re, c_im, .. } => {
                f(c_re);
                f(c_im);
            }
            Op::Call { call } => {
                for r in &operands[self.calls[call as usize].arg_range()] {
                    f(Ref(*r));
                }
            }
            Op::Jump { .. } | Op::Label { .. } => {}
        }
    }

    /// Call `f` on every destination slot of `op`.
    pub(super) fn for_each_output(&self, op: &Op, mut f: impl FnMut(u32)) {
        match *op {
            Op::Add { dst, .. }
            | Op::Sum { dst, .. }
            | Op::Mul { dst, .. }
            | Op::Prod { dst, .. }
            | Op::Inv { dst, .. }
            | Op::Sqrt { dst, .. }
            | Op::Abs { dst, .. }
            | Op::Copy { dst, .. }
            | Op::PosZero { dst, .. }
            | Op::Pow { dst, .. }
            | Op::Select { dst, .. } => f(dst),
            Op::CMul { re, im, .. } | Op::CInv { re, im, .. } | Op::CPow { re, im, .. } => {
                f(re);
                f(im);
            }
            Op::Call { call } => {
                for o in self.calls[call as usize].out {
                    if o != NO_SLOT {
                        f(o);
                    }
                }
            }
            Op::JumpIfZero { .. } | Op::Jump { .. } | Op::Label { .. } => {}
        }
    }

    /// Rewrite every slot of every instruction, operand, call and output.
    pub(super) fn remap_slots(&mut self, f: impl Fn(u32) -> u32) {
        let map_ref = |r: Ref| r.map_slot(&f);
        let mut pool_ranges: Vec<(usize, usize)> = Vec::new();
        for op in &mut self.ops {
            match op {
                Op::Inv { dst, a }
                | Op::Sqrt { dst, a }
                | Op::Abs { dst, a }
                | Op::Copy { dst, a }
                | Op::PosZero { dst, a }
                | Op::Pow { dst, a, .. } => {
                    *dst = f(*dst);
                    *a = map_ref(*a);
                }
                Op::Add { dst, a, b } | Op::Mul { dst, a, b } => {
                    *dst = f(*dst);
                    *a = map_ref(*a);
                    *b = map_ref(*b);
                }
                Op::Sum { dst, start, len } | Op::Prod { dst, start, len } => {
                    *dst = f(*dst);
                    pool_ranges.push((*start as usize, *len as usize));
                }
                Op::CMul { re, im, start } => {
                    *re = f(*re);
                    *im = f(*im);
                    pool_ranges.push((*start as usize, 4));
                }
                Op::CPow { re, im, start } => {
                    *re = f(*re);
                    *im = f(*im);
                    pool_ranges.push((*start as usize, 2));
                }
                Op::CInv { re, im, a_re, a_im } => {
                    *re = f(*re);
                    *im = f(*im);
                    *a_re = map_ref(*a_re);
                    *a_im = map_ref(*a_im);
                }
                Op::Select { dst, cond, t, f: e } => {
                    *dst = f(*dst);
                    *t = map_ref(*t);
                    *e = map_ref(*e);
                    pool_ranges.push((*cond as usize, 2));
                }
                Op::JumpIfZero { c_re, c_im, .. } => {
                    *c_re = map_ref(*c_re);
                    *c_im = map_ref(*c_im);
                }
                Op::Call { .. } | Op::Jump { .. } | Op::Label { .. } => {}
            }
        }
        for call in &mut self.calls {
            let range = call.arg_range();
            pool_ranges.push((range.start, range.len()));
            for o in &mut call.out {
                if *o != NO_SLOT {
                    *o = f(*o);
                }
            }
        }
        // Instructions may share operand ranges, such as the condition of the
        // selects of the components of one value: map every entry once.
        let mut mapped = vec![false; self.operands.len()];
        for (start, len) in pool_ranges {
            let range = start..start + len;
            for (r, done) in self.operands[range.clone()]
                .iter_mut()
                .zip(&mut mapped[range])
            {
                if !std::mem::replace(done, true) {
                    *r = map_ref(Ref(*r)).0;
                }
            }
        }
        for o in &mut self.outputs {
            o[0] = map_ref(o[0]);
            o[1] = map_ref(o[1]);
        }
        for p in &mut self.params {
            for s in p.iter_mut() {
                if *s != NO_SLOT {
                    *s = f(*s);
                }
            }
        }
        for (s, _) in &mut self.constants {
            *s = f(*s);
        }
    }
}

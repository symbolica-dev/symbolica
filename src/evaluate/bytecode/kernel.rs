//! The bytecode interpreter, generic over the vector type.
//!
//! A block of `W` lanes runs through the program in program order. Every
//! program counter carries the mask of the lanes that reach it: a branch
//! moves the lanes whose condition is zero to its label, and a label merges
//! the lanes that jump to it back in. As long as all lanes of the block take
//! the same path, every instruction runs on whole vectors. Once lanes diverge,
//! the instructions run lane by lane, only for the active lanes, with the same
//! arithmetic. All jumps go forward, so this is exact.

use super::dd::{DdLanes, Portable, cinv_fallback, pow_fallback};
use super::program::*;
use super::sealed::Domain;
use crate::evaluate::ExternalFunction;

/// The state of one evaluation that is shared by all blocks.
pub(super) struct Ctx<'a, T> {
    pub(super) prog: &'a Program,
    pub(super) label_pc: &'a [u32],
    pub(super) externals: &'a [Option<Box<dyn ExternalFunction<T>>>],
    /// The lanes that wait at every label.
    pub(super) pending: &'a mut [u32],
    /// The labels with waiting lanes, in decreasing order.
    pub(super) pending_labels: &'a mut Vec<u32>,
    pub(super) args: &'a mut Vec<[[f64; 2]; 2]>,
    pub(super) buffer: &'a mut Vec<T>,
}

impl<T> Ctx<'_, T> {
    #[inline]
    fn add_pending(&mut self, label: u32, lanes: u32) {
        let p = &mut self.pending[label as usize];
        if *p == 0 {
            let pos = self.pending_labels.partition_point(|&l| l > label);
            self.pending_labels.insert(pos, label);
        }
        *p |= lanes;
    }

    /// The program counter of the first label with waiting lanes.
    #[inline]
    fn next_target(&self) -> usize {
        match self.pending_labels.last() {
            Some(&l) => self.label_pc[l as usize] as usize,
            None => self.prog.ops.len(),
        }
    }
}

#[inline(always)]
unsafe fn read_lane(base: *const f64, w: usize, r: Ref) -> [f64; 2] {
    let p = unsafe { base.add(r.slot() as usize * 2 * w) };
    let (hi, lo) = unsafe { (*p, *p.add(w)) };
    if r.is_negative() {
        [-hi, -lo]
    } else {
        [hi, lo]
    }
}

#[inline(always)]
unsafe fn write_lane(base: *mut f64, w: usize, slot: u32, v: [f64; 2]) {
    let p = unsafe { base.add(slot as usize * 2 * w) };
    unsafe {
        *p = v[0];
        *p.add(w) = v[1];
    }
}

/// Run the program on the block of `W` lanes at `regs`. The lanes in `valid`
/// hold points; the other lanes are padding that is computed but never
/// observed.
///
/// # Safety
/// `regs` must hold `prog.slot_count` slots of `W` lanes, with the
/// constants and parameters in place.
#[inline(always)]
pub(super) unsafe fn run_block<T: Domain, L: DdLanes, const W: usize>(
    ctx: &mut Ctx<'_, T>,
    regs: *mut f64,
    valid: u32,
) {
    debug_assert_eq!(L::LANES, W);
    let prog = ctx.prog;
    let ops = &prog.ops;
    let mut mask = valid;
    let mut pc = 0;
    while pc < ops.len() {
        let op = unsafe { ops.get_unchecked(pc) };
        match *op {
            Op::Label { label } => {
                let waiting = ctx.pending[label as usize];
                if waiting != 0 {
                    debug_assert_eq!(ctx.pending_labels.last(), Some(&label));
                    ctx.pending_labels.pop();
                    ctx.pending[label as usize] = 0;
                    mask |= waiting;
                }
            }
            Op::JumpIfZero { c_re, c_im, label } => {
                let zero = if mask == valid {
                    let re = unsafe { L::load(regs.add(c_re.slot() as usize * 2 * W), W) };
                    let im = unsafe { L::load(regs.add(c_im.slot() as usize * 2 * W), W) };
                    L::bits(L::and(re.zero_mask(), im.zero_mask()))
                } else {
                    let mut z = 0;
                    let mut m = mask;
                    while m != 0 {
                        let l = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let re = unsafe { read_lane(regs.add(l), W, c_re) };
                        let im = unsafe { read_lane(regs.add(l), W, c_im) };
                        if re == [0., 0.] && im == [0., 0.] {
                            z |= 1 << l;
                        }
                    }
                    z
                } & mask;
                if zero != 0 {
                    ctx.add_pending(label, zero);
                    mask &= !zero;
                    if mask == 0 {
                        pc = ctx.next_target();
                        continue;
                    }
                }
            }
            Op::Jump { label } => {
                ctx.add_pending(label, mask);
                mask = 0;
                pc = ctx.next_target();
                continue;
            }
            Op::Call { call } => unsafe { exec_call::<T, W>(ctx, call, regs, mask) },
            _ => {
                if mask == valid {
                    unsafe { exec::<L, W>(op, prog, regs, valid) };
                } else {
                    let mut m = mask;
                    while m != 0 {
                        let l = m.trailing_zeros() as usize;
                        m &= m - 1;
                        unsafe { exec::<Portable<1>, W>(op, prog, regs.add(l), 1) };
                    }
                }
            }
        }
        pc += 1;
    }
    debug_assert!(ctx.pending_labels.is_empty());
}

/// The register file of one block, as seen by [`exec`]. The accessors are
/// functions rather than closures, so that they are inlined into the kernels
/// that are compiled with additional target features.
struct Block<const W: usize> {
    base: *mut f64,
    operands: *const u32,
}

impl<const W: usize> Block<W> {
    #[inline(always)]
    unsafe fn ld<L: DdLanes>(&self, r: Ref) -> L {
        unsafe { L::load(self.base.add(r.slot() as usize * 2 * W), W).neg_if(r.is_negative()) }
    }

    #[inline(always)]
    unsafe fn st<L: DdLanes>(&self, slot: u32, v: L) {
        unsafe { v.store(self.base.add(slot as usize * 2 * W), W) }
    }

    #[inline(always)]
    unsafe fn opnd(&self, i: u32) -> Ref {
        Ref(unsafe { *self.operands.add(i as usize) })
    }

    #[inline(always)]
    unsafe fn exponent(&self, i: u32) -> u64 {
        unsafe {
            *self.operands.add(i as usize) as u64
                | ((*self.operands.add(i as usize + 1) as u64) << 32)
        }
    }
}

/// The complex product, as `Complex<DoubleFloat>` computes it.
#[inline(always)]
fn cmul<L: DdLanes>(ar: L, ai: L, br: L, bi: L) -> (L, L) {
    (
        ar.mul(br).add(ai.mul(bi).neg_if(true)),
        ar.mul(bi).add(ai.mul(br)),
    )
}

/// Execute an arithmetic instruction on the vector at `base`. `active` holds
/// the lanes for which special cases are resolved by the scalar fallbacks.
#[inline(always)]
unsafe fn exec<L: DdLanes, const W: usize>(op: &Op, prog: &Program, base: *mut f64, active: u32) {
    let b = Block::<W> {
        base,
        operands: prog.operands.as_ptr(),
    };
    // SAFETY: the caller guarantees that `base` holds a block with every slot
    // of the program, and the lowering keeps all operand indices in bounds.
    unsafe {
        match *op {
            Op::Add { dst, a, b: c } => b.st(dst, b.ld::<L>(a).add(b.ld(c))),
            Op::Sum { dst, start, len } => {
                let mut acc = b.ld::<L>(b.opnd(start)).add(b.ld(b.opnd(start + 1)));
                for i in start + 2..start + len {
                    acc = acc.add(b.ld(b.opnd(i)));
                }
                b.st(dst, acc);
            }
            Op::Mul { dst, a, b: c } => b.st(dst, b.ld::<L>(a).mul(b.ld(c))),
            Op::Prod { dst, start, len } => {
                let mut acc = b.ld::<L>(b.opnd(start)).mul(b.ld(b.opnd(start + 1)));
                for i in start + 2..start + len {
                    acc = acc.mul(b.ld(b.opnd(i)));
                }
                b.st(dst, acc);
            }
            Op::CMul { re, im, start } => {
                let (ar, ai) = (b.ld::<L>(b.opnd(start)), b.ld(b.opnd(start + 1)));
                let (br, bi) = (b.ld(b.opnd(start + 2)), b.ld(b.opnd(start + 3)));
                let (r, i) = cmul(ar, ai, br, bi);
                b.st(re, r);
                b.st(im, i);
            }
            Op::Inv { dst, a } => b.st(dst, b.ld::<L>(a).recip()),
            Op::CInv { re, im, a_re, a_im } => {
                // As `Complex::inv`: divide by the squared norm unless it needs rescaling.
                let (x, y) = (b.ld::<L>(a_re), b.ld::<L>(a_im));
                let n = x.mul(x).add(y.mul(y));
                let r = n.recip();
                let (mut o_re, mut o_im) = (r.mul(x), r.mul(y.neg_if(true)));
                let mut special = n.not_normal() & active;
                while special != 0 {
                    let l = special.trailing_zeros() as usize;
                    special &= special - 1;
                    let [fr, fi] = cinv_fallback(x.lane(l), y.lane(l));
                    o_re.set_lane(l, fr);
                    o_im.set_lane(l, fi);
                }
                b.st(re, o_re);
                b.st(im, o_im);
            }
            Op::Sqrt { dst, a } => b.st(dst, b.ld::<L>(a).sqrt()),
            Op::Abs { dst, a } => b.st(dst, b.ld::<L>(a).abs()),
            Op::Copy { dst, a } => b.st(dst, b.ld::<L>(a)),
            Op::PosZero { dst, a } => b.st(dst, b.ld::<L>(a).pos_zero()),
            Op::Pow { dst, a, exp } => {
                // As `DoubleFloat::pow`.
                let e = b.exponent(exp);
                let x = b.ld::<L>(a);
                let mut result = L::splat(1., 0.);
                let mut power = x;
                let mut k = e;
                while k != 0 {
                    if k & 1 == 1 {
                        result = result.mul(power);
                    }
                    k >>= 1;
                    if k != 0 {
                        power = power.mul(power);
                    }
                }
                let mut special = x.pow_special() & active;
                while special != 0 {
                    let l = special.trailing_zeros() as usize;
                    special &= special - 1;
                    result.set_lane(l, pow_fallback(x.lane(l), e));
                }
                b.st(dst, result);
            }
            Op::CPow { re, im, start } => {
                // As the binary powering of `Complex::pow`.
                let mut k = b.exponent(start + 2);
                let (mut pr, mut pi) = (b.ld::<L>(b.opnd(start)), b.ld::<L>(b.opnd(start + 1)));
                while k & 1 == 0 {
                    (pr, pi) = cmul(pr, pi, pr, pi);
                    k >>= 1;
                }
                let (mut rr, mut ri) = (pr, pi);
                while k > 1 {
                    (pr, pi) = cmul(pr, pi, pr, pi);
                    k >>= 1;
                    if k & 1 != 0 {
                        (rr, ri) = cmul(rr, ri, pr, pi);
                    }
                }
                b.st(re, rr);
                b.st(im, ri);
            }
            Op::Select { dst, cond, t, f } => {
                let c_re = b.ld::<L>(b.opnd(cond));
                let c_im = b.ld::<L>(b.opnd(cond + 1));
                let zero = L::and(c_re.zero_mask(), c_im.zero_mask());
                b.st(dst, L::select(zero, b.ld(f), b.ld(t)));
            }
            Op::JumpIfZero { .. } | Op::Jump { .. } | Op::Label { .. } | Op::Call { .. } => {
                unreachable!()
            }
        }
    }
}

/// Evaluate a call lane by lane in the scalar domain.
#[cold]
#[inline(never)]
unsafe fn exec_call<T: Domain, const W: usize>(
    ctx: &mut Ctx<'_, T>,
    call: u32,
    regs: *mut f64,
    mask: u32,
) {
    let site = ctx.prog.calls[call as usize];
    let args = &ctx.prog.operands[site.arg_range()];
    let mut m = mask;
    while m != 0 {
        let l = m.trailing_zeros() as usize;
        m &= m - 1;
        let base = unsafe { regs.add(l) };
        ctx.args.clear();
        if site.complex {
            for &[re, im] in args.as_chunks::<2>().0 {
                let re = unsafe { read_lane(base, W, Ref(re)) };
                let im = unsafe { read_lane(base, W, Ref(im)) };
                ctx.args.push([re, im]);
            }
        } else {
            for &arg in args {
                let re = unsafe { read_lane(base, W, Ref(arg)) };
                ctx.args.push([re, [0., 0.]]);
            }
        }
        let [re, im] = T::eval_call(site.kind, site.complex, ctx.args, ctx.externals, ctx.buffer);
        if site.out[0] != NO_SLOT {
            unsafe { write_lane(base, W, site.out[0], re) };
        }
        if site.out[1] != NO_SLOT {
            unsafe { write_lane(base, W, site.out[1], im) };
        }
    }
}

/// The portable kernel on four lanes.
///
/// # Safety
/// See [`run_block`].
pub(super) unsafe fn run_portable<T: Domain>(ctx: &mut Ctx<'_, T>, regs: *mut f64, valid: u32) {
    unsafe { run_block::<T, Portable<4>, 4>(ctx, regs, valid) }
}

/// The AVX2 kernel on four lanes.
///
/// # Safety
/// See [`run_block`]. The CPU must support AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn run_avx2<T: Domain>(ctx: &mut Ctx<'_, T>, regs: *mut f64, valid: u32) {
    unsafe { run_block::<T, super::dd::Avx4, 4>(ctx, regs, valid) }
}

/// The AVX2 kernel on two interleaved vectors of four lanes.
///
/// # Safety
/// See [`run_block`]. The CPU must support AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn run_avx2x2<T: Domain>(ctx: &mut Ctx<'_, T>, regs: *mut f64, valid: u32) {
    unsafe { run_block::<T, super::dd::Pair<super::dd::Avx4>, 8>(ctx, regs, valid) }
}

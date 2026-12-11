//! Exact infix arithmetic over a ring. See [`arith!`](crate::arith!).

use super::Ring;

/// Used by [`arith!`](crate::arith) to accept both a ring and a reference to one.
#[doc(hidden)]
pub trait ArithRing: Ring {
    #[inline(always)]
    fn __arith_ring(&self) -> &Self {
        self
    }
}

impl<R: Ring> ArithRing for R {}

/// Evaluate ring operations in written order. A comma starts the next operation,
/// and the macro returns the result of the last one. The ring is evaluated once.
///
/// Operands are Rust method arguments. Write `x` to pass its value, `&x` to
/// borrow it, or `*x` to dereference it. Integer literals call [`Ring::nth`](crate::domains::Ring::nth).
/// Binary `+`, `-`, `*`, `/`, `%` and unary `-` call the corresponding ring methods.
/// Euclidean quotient `a ./ b` and remainder `a % b` call
/// [`EuclideanDomain::quot`](crate::domains::EuclideanDomain::quot) and
/// [`EuclideanDomain::rem`](crate::domains::EuclideanDomain::rem).
/// Both have the same precedence and left associativity as multiplication and division.
/// A chain `a .* b .* c` passes the owned factors to [`Ring::product`](crate::domains::Ring::product)
/// in source order. Ordinary multiplication and division bind more tightly than
/// `.*`, and addition binds less tightly.
/// Compound assignments take a mutable destination, such as `acc`, `*acc` or
/// `coeffs[i]`. When `acc` is a mutable reference, `acc* *= 5` also updates its
/// referent. Division and powers take the references required by
/// [`Field::div`](crate::domains::Field::div) and [`Ring::pow`](crate::domains::Ring::pow).
/// The exponent after `^` is a Rust `u64` expression, enclosed in parentheses
/// when it spans several tokens. Braces enclose an ordinary Rust expression.
///
/// An outermost product written directly after `+=` or `-=` selects
/// `add_mul_assign` or `sub_mul_assign`. Write `a += (b * c)` for separate
/// `mul` and `add_assign` calls.
///
/// Use `a ++ b ++ c` to call [`Ring::sum`](crate::domains::Ring::sum) once
/// with the owned terms in source order. The separator binds more loosely
/// than ordinary addition, so `a + b ++ c` sums two terms.
/// Long flat batches expand by repetition. Calls, indexed values, and products
/// of two factors can be mixed in a sum. Enclose more involved terms in
/// parentheses, e.g. `f(x) ++ (a + b) ++ values[i] * c`, to keep each term's
/// parsing depth independent of the length of the batch. For a batch of
/// products in an assignment, group the individual factors to preserve fusion.
/// When every term is an outermost product, `acc += a*b ++ c*d` calls
/// [`Ring::add_mul_assign_many`](crate::domains::Ring::add_mul_assign_many)
/// with the pairs `[(a, b), (c, d)]`. Its factors must be element references.
/// Use `-=` for the subtracting variant. Parenthesizing the whole batch as
/// `acc += (a*b ++ c*d)` computes the products, sums them, then adds to `acc`.
///
/// A leading dot calls a method on the selected ring. Its arguments are ordinary
/// Rust expressions, so iterators, closures, scalar exponents and mutable
/// references are passed exactly as written. For example, `.sum(terms)` takes
/// owned elements, and `.add_mul_assign_many(&mut acc, pairs)` takes pairs of
/// element references. The same syntax works for other methods, including
/// `.product(terms)`, `.sub_mul_assign_many(&mut acc, pairs)`, and `.inv(&x)`.
/// Bring the method's trait into scope as for a handwritten call.
///
/// ```
/// use numerica::{arith, domains::integer::{Integer, Z}};
///
/// let mut total = Integer::from(2);
/// let (x, y) = (Integer::from(3), Integer::from(4));
/// arith!(Z, total += &x * &y, total *= 5);
/// assert_eq!(total, Integer::from(70));
/// assert_eq!(arith!(Z, &total % &3), 1);
/// assert_eq!(arith!(Z, &total ./ &3), 23);
/// assert_eq!(arith!(Z, 2 .* 3 .* 4), 24);
/// let result = arith!(Z, total - (x * y));
/// assert_eq!(result, Integer::from(58));
/// ```
///
/// ```
/// use numerica::{arith, domains::{Ring, integer::{Integer, Z}}};
///
/// let xs = [Integer::from(2), Integer::from(3)];
/// let ys = [Integer::from(5), Integer::from(7)];
/// let mut acc = Integer::from(1);
/// arith!(Z, acc += &xs[0] * &ys[0] ++ &xs[1] * &ys[1]);
/// let result = arith!(Z, acc + .sum(xs));
/// assert_eq!(result, 37);
/// ```
#[macro_export]
macro_rules! arith {
    ($ring:expr, $($input:tt)+) => {{
        use $crate::domains::arith::ArithRing as _;
        match $ring {
            ref ring => {
                let ring = ring.__arith_ring();
                $crate::__arith!(@parse ring; $($input)+)
            }
        }
    }};
}

// The operator stack and its operand trees exist only during macro expansion.
// A leaf holds a Rust argument in brackets. Parentheses in the input start a
// fresh parse, so they also preserve the boundary around a rounded product.
#[doc(hidden)]
#[macro_export]
macro_rules! __arith {
    (@parse $r:ident; $($input:tt)+) => {
        $crate::__arith!(@sum $r []; ++ $($input)+)
    };

    // Prefix the first term with the separator too, so one repetition matches
    // calls, indexed values, single token trees and products in any order.
    // Keep the two operands of each product separate until assignment dispatch.
    (@sum $r:ident $ops:tt;
        $(+ + $a:tt $($an:ident)? $(($($args:tt)*))? $([$($idx:tt)*])?
            $(* $b:tt $($bn:ident)? $(($($bargs:tt)*))? $([$($bidx:tt)*])?)?)+
        $(, $($tail:tt)*)?
    ) => {
        $crate::__arith!(@sequence $r [@flat $r $ops batch;
            $(([$a $($an)? $(($($args)*))? $([$($idx)*])?]
                $([$b $($bn)? $(($($bargs)*))? $([$($bidx)*])?])?))+]; $($($tail)*)?)
    };
    (@sum $r:ident $ops:tt; + + $($input:tt)+) => {
        $crate::__arith!(@factors $r $ops; .* $($input)+)
    };
    (@factors $r:ident $ops:tt;
        $(. * $a:tt $($name:ident)? $(($($args:tt)*))? $([$($idx:tt)*])?)+
        $(, $($tail:tt)*)?
    ) => {
        $crate::__arith!(@sequence $r [@flat $r $ops factors;
            $(([$a $($name)? $(($($args)*))? $([$($idx)*])?]))+]; $($($tail)*)?)
    };
    (@factors $r:ident $ops:tt; . * $($input:tt)+) => {
        $crate::__arith!(@start $r $ops; []; $($input)+)
    };
    (@sequence $r:ident [$($call:tt)*];) => { $crate::__arith!($($call)*) };
    (@sequence $r:ident [$($call:tt)*]; $($rest:tt)+) => {{
        $crate::__arith!($($call)*);
        $crate::__arith!(@parse $r; $($rest)+)
    }};

    // A singleton uses the ordinary rules, including single fused updates.
    (@flat $r:ident $ops:tt $kind:ident; ([$($a:tt)+] $([$($b:tt)+])?)) => {
        $crate::__arith!(@start $r $ops; []; $($a)+ $(* $($b)+)?)
    };
    (@flat $r:ident [(assign $method:ident $place:tt)] batch; $(($a:tt $b:tt))+) => {
        $crate::__arith!(@emit $r (assign $method $place (batch $((mul $a $b))+)))
    };
    (@flat $r:ident [(assign $method:ident $place:tt)] $kind:ident; $($terms:tt)+) => {
        $crate::__arith!(@emit $r (assign $method $place (@flat $kind $($terms)+)))
    };
    (@flat $r:ident [] $kind:ident; $($terms:tt)+) => {
        $crate::__arith!(@emit $r (@flat $kind $($terms)+))
    };
    (@emit $r:ident (@flat batch $(([$($a:tt)+] $([$($b:tt)+])?))+)) => {
        $crate::domains::Ring::sum($r, [$($crate::__arith!(@start $r []; []; $($a)+ $(* $($b)+)?)),+])
    };
    (@emit $r:ident (@flat factors $(([$($a:tt)+]))+)) => {
        $crate::domains::Ring::product($r, [$($crate::__arith!(@start $r []; []; $($a)+)),+])
    };

    (@start $r:ident [$($ops:tt)*]; []; - $($tail:tt)+) => {
        $crate::__arith!(@start $r [(neg) $($ops)*]; []; $($tail)+)
    };
    (@start $r:ident $ops:tt; [$($prefix:tt)*]; * $($tail:tt)+) => {
        $crate::__arith!(@start $r $ops; [$($prefix)* *]; $($tail)+)
    };
    (@start $r:ident $ops:tt; [$($prefix:tt)*]; &mut $($tail:tt)+) => {
        $crate::__arith!(@start $r $ops; [$($prefix)* &mut]; $($tail)+)
    };
    (@start $r:ident $ops:tt; [$($prefix:tt)*]; & $($tail:tt)+) => {
        $crate::__arith!(@start $r $ops; [$($prefix)* &]; $($tail)+)
    };
    (@start $r:ident $ops:tt; [$($prefix:tt)*]; . $method:ident ($($args:tt)*) $($tail:tt)*) => {
        $crate::__arith!(@leaf $r $ops; [$($prefix)* $r.$method($($args)*)]; $($tail)*)
    };
    (@start $r:ident $ops:tt; [$($prefix:tt)*]; $head:tt $($tail:tt)*) => {
        $crate::__arith!(@leaf $r $ops; [$($prefix)* $head]; $($tail)*)
    };

    // Reduce four adjacent additions together while preserving their exact
    // left association. The following plus keeps higher-precedence operands
    // out of this rule. The general parser handles the end of the chain.
    (@leaf $r:ident []; $lhs:tt; + $a:tt + $b:tt + $c:tt + $d:tt + $($rest:tt)+) => {
        $crate::__arith!(@leaf $r []; (add (add (add (add $lhs [$a]) [$b]) [$c]) [$d]); + $($rest)+)
    };

    // Also accept a postfix dereference on the assignment destination.
    (@leaf $r:ident []; [$a:ident]; * += $($tail:tt)+) => {
        $crate::__arith!(@leaf $r []; [*$a]; += $($tail)+)
    };
    (@leaf $r:ident []; [$a:ident]; * -= $($tail:tt)+) => {
        $crate::__arith!(@leaf $r []; [*$a]; -= $($tail)+)
    };
    (@leaf $r:ident []; [$a:ident]; * *= $($tail:tt)+) => {
        $crate::__arith!(@leaf $r []; [*$a]; *= $($tail)+)
    };
    (@leaf $r:ident []; [$a:ident]; * /= $($tail:tt)+) => {
        $crate::__arith!(@leaf $r []; [*$a]; /= $($tail)+)
    };
    (@leaf $r:ident $ops:tt; [@pow $($p:tt)*]; ^ $($tail:tt)*) => {
        ::core::compile_error!("parenthesize chained powers in arith!")
    };
    (@leaf $r:ident $ops:tt; $x:tt; ^ $n:tt $($tail:tt)*) => {
        $crate::__arith!(@leaf $r $ops; [@pow $x $n]; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; += $($tail:tt)*) => {
        $crate::__arith!(@op $r (assign add_assign) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; -= $($tail:tt)*) => {
        $crate::__arith!(@op $r (assign sub_assign) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; *= $($tail:tt)*) => {
        $crate::__arith!(@op $r (assign mul_assign) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; /= $($tail:tt)*) => {
        $crate::__arith!(@op $r (assign div_assign) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; + + $($tail:tt)+) => {
        $crate::__arith!(@op $r (batch) $x $ops; $($tail)+)
    };
    (@leaf $r:ident $ops:tt; $x:tt; + $($tail:tt)*) => {
        $crate::__arith!(@op $r (sum add) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; - $($tail:tt)*) => {
        $crate::__arith!(@op $r (sum sub) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; * $($tail:tt)*) => {
        $crate::__arith!(@op $r (product mul) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; . * $($tail:tt)+) => {
        $crate::__arith!(@op $r (factors) $x $ops; $($tail)+)
    };
    (@leaf $r:ident $ops:tt; $x:tt; / $($tail:tt)*) => {
        $crate::__arith!(@op $r (product div) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; . / $($tail:tt)*) => {
        $crate::__arith!(@op $r (product quot) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; % $($tail:tt)*) => {
        $crate::__arith!(@op $r (product rem) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; , $($tail:tt)*) => {
        $crate::__arith!(@op $r (end) $x $ops; $($tail)*)
    };
    (@leaf $r:ident $ops:tt; $x:tt; ) => {
        $crate::__arith!(@op $r (end) $x $ops;)
    };
    (@leaf $r:ident $ops:tt; [$($leaf:tt)*]; $t:tt $($tail:tt)*) => {
        $crate::__arith!(@leaf $r $ops; [$($leaf)* $t]; $($tail)*)
    };

    // Reduce pending operators of equal or higher precedence before pushing
    // the next operator. Assignment is only valid at the start of an update.
    (@op $r:ident (assign $method:ident) $place:tt []; $($tail:tt)+) => {
        $crate::__arith!(@sum $r [(assign $method $place)]; ++ $($tail)+)
    };
    (@op $r:ident (assign $method:ident) $x:tt $ops:tt; $($tail:tt)*) => {
        ::core::compile_error!("expected a single assignment destination in arith!")
    };
    (@op $r:ident $op:tt $x:tt [(neg) $($ops:tt)*]; $($tail:tt)*) => {
        $crate::__arith!(@op $r $op (neg $x) [$($ops)*]; $($tail)*)
    };
    (@op $r:ident $op:tt $x:tt [(product $method:ident $lhs:tt) $($ops:tt)*]; $($tail:tt)*) => {
        $crate::__arith!(@op $r $op ($method $lhs $x) [$($ops)*]; $($tail)*)
    };
    (@op $r:ident (product $method:ident) $x:tt [$($ops:tt)*]; $($tail:tt)+) => {
        $crate::__arith!(@start $r [(product $method $x) $($ops)*]; []; $($tail)+)
    };
    (@op $r:ident (factors) $x:tt [(factors $($factors:tt)+) $($ops:tt)*]; $($tail:tt)+) => {
        $crate::__arith!(@start $r [(factors $($factors)+ $x) $($ops)*]; []; $($tail)+)
    };
    (@op $r:ident (factors) $x:tt [$($ops:tt)*]; $($tail:tt)+) => {
        $crate::__arith!(@start $r [(factors $x) $($ops)*]; []; $($tail)+)
    };
    (@op $r:ident $op:tt $x:tt [(factors $($factors:tt)+) $($ops:tt)*]; $($tail:tt)*) => {
        $crate::__arith!(@op $r $op (factors $($factors)+ $x) [$($ops)*]; $($tail)*)
    };
    (@op $r:ident $op:tt $x:tt [(sum $method:ident $lhs:tt) $($ops:tt)*]; $($tail:tt)*) => {
        $crate::__arith!(@op $r $op ($method $lhs $x) [$($ops)*]; $($tail)*)
    };
    (@op $r:ident (sum $method:ident) $x:tt [$($ops:tt)*]; $($tail:tt)+) => {
        $crate::__arith!(@start $r [(sum $method $x) $($ops)*]; []; $($tail)+)
    };
    // Keep all terms of one ++ chain together until its enclosing operation.
    (@op $r:ident (batch) $x:tt [(batch $($terms:tt)+) $($ops:tt)*]; $($tail:tt)+) => {
        $crate::__arith!(@start $r [(batch $($terms)+ $x) $($ops)*]; []; $($tail)+)
    };
    (@op $r:ident (batch) $x:tt [$($ops:tt)*]; $($tail:tt)+) => {
        $crate::__arith!(@start $r [(batch $x) $($ops)*]; []; $($tail)+)
    };
    (@op $r:ident (end) $x:tt [(batch $($terms:tt)+) $($ops:tt)*]; $($tail:tt)*) => {
        $crate::__arith!(@op $r (end) (batch $($terms)+ $x) [$($ops)*]; $($tail)*)
    };
    (@op $r:ident (end) $x:tt [(assign $method:ident $lhs:tt)]; $($tail:tt)*) => {
        $crate::__arith!(@op $r (end) (assign $method $lhs $x) []; $($tail)*)
    };
    (@op $r:ident (end) $x:tt []; ) => { $crate::__arith!(@emit $r $x) };
    (@op $r:ident (end) $x:tt []; $($tail:tt)+) => {{
        $crate::__arith!(@emit $r $x);
        $crate::__arith!(@parse $r; $($tail)+)
    }};

    (@emit $r:ident (assign add_assign $a:tt (batch $((mul $b:tt $c:tt))+))) => {
        $crate::domains::Ring::add_mul_assign_many($r, $crate::__arith!(@place $a),
            [$(($crate::__arith!(@emit $r $b), $crate::__arith!(@emit $r $c))),+])
    };
    (@emit $r:ident (assign sub_assign $a:tt (batch $((mul $b:tt $c:tt))+))) => {
        $crate::domains::Ring::sub_mul_assign_many($r, $crate::__arith!(@place $a),
            [$(($crate::__arith!(@emit $r $b), $crate::__arith!(@emit $r $c))),+])
    };
    (@emit $r:ident (assign add_assign $a:tt (mul $b:tt $c:tt))) => {
        $crate::domains::RingOps::add_mul_assign($r, $crate::__arith!(@place $a),
            $crate::__arith!(@emit $r $b), $crate::__arith!(@emit $r $c))
    };
    (@emit $r:ident (assign sub_assign $a:tt (mul $b:tt $c:tt))) => {
        $crate::domains::RingOps::sub_mul_assign($r, $crate::__arith!(@place $a),
            $crate::__arith!(@emit $r $b), $crate::__arith!(@emit $r $c))
    };
    (@emit $r:ident (assign div_assign $a:tt $b:tt)) => {
        $crate::domains::Field::div_assign($r, $crate::__arith!(@place $a), $crate::__arith!(@emit $r $b))
    };
    (@emit $r:ident (assign $method:ident $a:tt $b:tt)) => {
        $crate::domains::RingOps::$method($r, $crate::__arith!(@place $a), $crate::__arith!(@emit $r $b))
    };
    (@place [&mut $place:expr]) => { &mut ($place) };
    (@place [$place:ident]) => {{
        use ::core::borrow::BorrowMut as _;
        $place.borrow_mut()
    }};
    (@place [$place:expr]) => { &mut ($place) };
    (@emit $r:ident (div $a:tt $b:tt)) => {
        $crate::domains::Field::div($r, $crate::__arith!(@emit $r $a), $crate::__arith!(@emit $r $b))
    };
    (@emit $r:ident (rem $a:tt $b:tt)) => {
        $crate::domains::EuclideanDomain::rem($r, $crate::__arith!(@emit $r $a), $crate::__arith!(@emit $r $b))
    };
    (@emit $r:ident (quot $a:tt $b:tt)) => {
        $crate::domains::EuclideanDomain::quot($r, $crate::__arith!(@emit $r $a), $crate::__arith!(@emit $r $b))
    };
    (@emit $r:ident (batch $($terms:tt)+)) => {
        $crate::domains::Ring::sum($r, [$($crate::__arith!(@emit $r $terms)),+])
    };
    (@emit $r:ident (factors $($factors:tt)+)) => {
        $crate::domains::Ring::product($r, [$($crate::__arith!(@emit $r $factors)),+])
    };
    (@emit $r:ident ($method:ident $($args:tt)+)) => {
        $crate::domains::RingOps::$method($r, $($crate::__arith!(@emit $r $args)),+)
    };
    (@emit $r:ident [@pow $x:tt $n:tt]) => {
        $crate::domains::Ring::pow($r, $crate::__arith!(@emit $r $x), $n)
    };
    (@emit $r:ident [- $($x:tt)+]) => {
        $crate::domains::RingOps::neg($r, $crate::__arith!(@emit $r [$($x)+]))
    };
    (@emit $r:ident [. $method:ident ($($args:tt)*) $($tail:tt)*]) => {
        $r.$method($($args)*) $($tail)*
    };
    (@emit $r:ident [&mut $($x:tt)+]) => { &mut $crate::__arith!(@emit $r [$($x)+]) };
    (@emit $r:ident [& $($x:tt)+]) => { &$crate::__arith!(@emit $r [$($x)+]) };
    (@emit $r:ident [* $($x:tt)+]) => { *$crate::__arith!(@emit $r [$($x)+]) };
    (@emit $r:ident [$n:literal]) => { $crate::domains::Ring::nth($r, ($n).into()) };
    (@emit $r:ident [($($group:tt)+)]) => {
        $crate::__arith!(@parse $r; $($group)+)
    };
    (@emit $r:ident [$arg:expr]) => { $arg };
}

#[cfg(test)]
mod tests {
    use crate::domains::{
        EuclideanDomain, Field, Ring, RingOps,
        float::{F64, FloatField},
        integer::{Integer, Z},
        rational::{Q, Rational},
    };

    #[test]
    fn assignment_order_and_ownership() {
        fn update<R: Field>(
            ring: &R,
            a: &mut R::Element,
            b: R::Element,
            c: Box<R::Element>,
            d: &R::Element,
        ) {
            arith!(ring, a += b * *c, a* *= 5, *a -= d * d, *a /= d);
        }

        let mut a = Rational::from(2);
        update(&Q, &mut a, 3.into(), Box::new(4.into()), &2.into());
        assert_eq!(a, 33);
    }

    #[test]
    fn separate_and_fused_rounding() {
        let f = FloatField::<F64>::new();
        let (b, c) = (F64::from(0.1), F64::from(0.3));
        let product = f.mul(&b, &c);
        let mut separate = f.neg(&product);
        let mut fused = separate;
        arith!(f, separate += (&b * &c), fused += &b * &c);
        assert_eq!(separate, F64::from(0.));
        assert_ne!(fused, separate);
        let mut direct = f.neg(&product);
        f.add_mul_assign(&mut direct, &b, &c);
        assert_eq!(fused, direct);
        assert_eq!(arith!(f, product - (&c * &b)), separate);
    }

    #[test]
    fn evaluate_each_argument_once_in_call_order() {
        let mut trace = Vec::new();
        let mut a = [Integer::from(1)];
        let value = arith!(
            {
                trace.push(0);
                &Z
            },
            a[{
                trace.push(1);
                0
            }] += {
                trace.push(2);
                Integer::from(3)
            } * {
                trace.push(3);
                Integer::from(4)
            },
            a[0] *= {
                trace.push(4);
                Integer::from(5)
            },
            &a[0] - &1,
        );
        assert_eq!(trace, [0, 1, 2, 3, 4]);
        assert_eq!(value, 64);
    }

    #[test]
    fn precedence_and_parentheses() {
        let x = Integer::from(3);
        assert_eq!(arith!(Z, -&x ^ 2 + 10 - 3 * 2), -5);
        assert_eq!(arith!(Z, &(2 + 3) ^ (1 + 1)), 25);
        let x = Rational::from(24);
        assert_eq!(arith!(Q, &(&x / &4) / &2), 3);
        assert_eq!(arith!(Q, &x / &(&4 / &2)), 12);
    }

    #[test]
    fn euclidean_division() {
        fn eval<R: EuclideanDomain>(r: &R, a: &R::Element, b: &R::Element) -> R::Element {
            arith!(r, 1 + a % b * 2)
        }

        let (a, b) = (Integer::from(23), Integer::from(7));
        assert_eq!(eval(&Z, &a, &b), 5);
        assert_eq!(arith!(Z, &(&a * &b) % &10), 1);
        assert_eq!(arith!(Z, &a ./ &b * 2), 6);
    }

    #[test]
    fn batched_product_precedence_and_order() {
        let mut order = Vec::new();
        let mut factor = |n| {
            order.push(n);
            Integer::from(n)
        };
        let result = arith!(Z, 1 + factor(2) .* factor(3) .* factor(4) ++ 5);
        assert_eq!(result, 30);
        assert_eq!(order, [2, 3, 4]);
        // The quotient belongs to the second factor: 4 * (9 / 2).
        assert_eq!(arith!(Z, 4 .* &9 ./ &2), 16);
    }

    #[test]
    fn named_ring_methods() {
        let (a, b) = (Integer::from(2), Integer::from(3));
        let mut acc = Integer::from(10);
        arith!(Z,
            .add_mul_assign_many(&mut acc, [(&a, &a), (&b, &b)]),
            .sub_mul_assign_many(&mut acc, std::iter::once((&a, &b))),
        );
        assert_eq!(acc, 17);

        let sum = |x: i32| Integer::from(x);
        assert_eq!(arith!(Z, &.sum([]) ^ 2 + sum(3)), 3);
        assert_eq!(
            arith!(Z, .product([a, b]) + .sum((1..4).map(Integer::from))),
            12
        );

        let x = Rational::from(2);
        assert_eq!(arith!(Q, .inv(&x) * .pow(&x, 1 + 2)), 4);
    }

    #[test]
    fn explicit_batches() {
        let mut order = Vec::new();
        let mut term = |n| {
            order.push(n);
            Integer::from(n)
        };
        let total = arith!(Z, term(1) + term(2) ++ term(3) * term(4) ++ term(5));
        assert_eq!(total, 20);
        assert_eq!(order, [1, 2, 3, 4, 5]);

        let (a, b) = (Integer::from(2), Integer::from(3));
        let mut acc = Integer::from(5);
        arith!(Z,
            acc += &a * &b ++ &a * &a ++ &b * &b,
            acc -= &a * &a ++ &b * &b,
            acc += &a * &b ++ &a ^ 2,
        );
        assert_eq!(acc, 21);
    }

    #[test]
    fn grouped_batch_rounds_each_product() {
        let f = FloatField::<F64>::new();
        let (a, b, zero) = (F64::from(0.1), F64::from(0.3), F64::from(0.0));
        let mut grouped = f.neg(f.mul(&a, &b));
        let mut fused = grouped;
        let mut direct = grouped;
        arith!(f, grouped += (&a * &b ++ &zero * &b), fused += &a * &b ++ &zero * &b);
        f.add_mul_assign_many(&mut direct, [(&a, &b), (&zero, &b)]);
        assert_eq!(grouped, zero);
        assert_eq!(fused, direct);
        assert_ne!(grouped, fused);
    }
}

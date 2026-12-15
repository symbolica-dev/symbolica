//! Binding rules shared by flat output and the pageable MathML renderer.
use super::legacy::PrintState;
use super::*;

/// Binding strength, from weakest to strongest.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Precedence {
    /// A list or source whose internal structure is unknown.
    Lowest,
    /// Relations such as equality.
    Relation,
    /// Addition and subtraction.
    Sum,
    /// Products and inline division.
    Product,
    /// Exponentiation.
    Power,
    /// An identifier, a fenced expression, or another self-contained form.
    Atom,
}

/// Which operands of equal precedence may omit parentheses.
/// This only affects presentation and never changes the expression.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Associativity {
    /// Keep equal-precedence operands grouped on both sides.
    #[default]
    NonAssociative,
    /// Allow an ungrouped left operand, as in (a-b)-c.
    Left,
    /// Allow an ungrouped right operand, as in a^(b^c).
    Right,
    /// Allow ungrouped operands on either side.
    Both,
}

/// An infix symbol with explicit binding rules for its operands.
///
/// `PrintFragment::infix(InfixOperator::new("⊕", Precedence::Sum, Associativity::Left))`
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InfixOperator {
    pub symbol: String,
    pub precedence: Precedence,
    pub associativity: Associativity,
}

impl InfixOperator {
    /// Choose an operator, its binding strength and how to group operands of equal precedence.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let op = InfixOperator::new("⊕", Precedence::Sum, Associativity::Left);
    /// let add = symbol!("print_demo::add", print = P::infix(op));
    /// assert_eq!(function!(add, function!(add, 1, 2), 3).to_string(), "1⊕2⊕3");
    /// ```
    pub fn new(
        symbol: impl Into<String>,
        precedence: Precedence,
        associativity: Associativity,
    ) -> Self {
        Self {
            symbol: symbol.into(),
            precedence,
            associativity,
        }
    }

    // A middle operand has neighbours on both sides. Only Both allows
    // it to absorb an equal-precedence expression without parentheses.
    pub(super) fn operand(&self, index: usize, len: usize) -> Parent {
        use Associativity::*;
        let allow_equal = match self.associativity {
            NonAssociative => false,
            Left => index == 0,
            Right => index + 1 == len,
            Both => true,
        };
        Parent::Operand(self.precedence, allow_equal)
    }
}

impl<T: Into<String>> From<T> for InfixOperator {
    fn from(value: T) -> Self {
        let symbol = value.into();
        let precedence = match symbol.as_str() {
            "+" | "-" | "−" | "±" | "∓" => Precedence::Sum,
            "=" | "≠" | "<" | ">" | "≤" | "≥" => Precedence::Relation,
            "^" | "**" => Precedence::Power,
            _ => Precedence::Product,
        };
        Self::new(symbol, precedence, Associativity::NonAssociative)
    }
}

/// Carry the surrounding operator down to the first fragment that has a
/// binding of its own. An argument may itself be a callback. Resolving it
/// only when rendered preserves callback order and page limits.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Parent {
    Free,
    Sum,
    Product,
    Power,
    Script,
    DerivativeHead,
    Operand(Precedence, bool),
}

impl Parent {
    pub(crate) fn native(state: PrintState) -> Self {
        if state.in_exp_base {
            Self::Power
        } else if state.in_product || state.in_exp {
            Self::Product
        } else if state.in_sum {
            Self::Sum
        } else {
            Self::Free
        }
    }

    pub(crate) fn groups(self, precedence: Precedence) -> bool {
        use Precedence::*;
        match self {
            Self::Free => false,
            Self::Sum => precedence < Sum,
            Self::Product => precedence <= Product,
            Self::Power | Self::Script | Self::DerivativeHead => precedence <= Power,
            Self::Operand(parent, allow_equal) => {
                precedence < parent || precedence == parent && !allow_equal && precedence != Atom
            }
        }
    }

    // Legacy callbacks return verbatim source in native arithmetic. Inside
    // an explicit template we cannot infer how tightly that source binds.
    pub(crate) fn groups_raw(self) -> bool {
        matches!(
            self,
            Self::Operand(..) | Self::Script | Self::DerivativeHead
        )
    }

    pub(super) fn groups_native(self, atom: AtomView<'_>, mode: PrintMode) -> bool {
        if matches!(self, Self::Free) {
            return false;
        }
        let precedence = match atom {
            AtomView::Fun(f)
                if mode.is_mathml() && f.get_symbol() == Symbol::CONJ && f.get_nargs() == 1 =>
            {
                Precedence::Power
            }
            AtomView::Add(_) => Precedence::Sum,
            AtomView::Mul(m) => {
                if m.get_coefficient().is_some_and(|c| {
                    matches!(c, AtomView::Num(n)
                    if !matches!(n.get_coeff_view(), CoefficientView::Natural(0.., _, 0, _)))
                }) {
                    Precedence::Lowest
                } else {
                    Precedence::Product
                }
            }
            // A negative power becomes 1/x in inline output. In particular
            // a denominator of 1/x must keep its parentheses in a/(1/x).
            AtomView::Pow(p)
                if matches!(p.get_exp(), AtomView::Num(n)
                if matches!(n.get_coeff_view(), CoefficientView::Natural(..=-1, _, 0, 1))) =>
            {
                fraction_precedence(mode)
            }
            AtomView::Pow(_) => Precedence::Power,
            AtomView::Num(_) if alphabet::nonnegative_integer(atom).is_none() => Precedence::Lowest,
            _ => Precedence::Atom,
        };
        self.groups(precedence)
    }
}

fn fraction_precedence(mode: PrintMode) -> Precedence {
    if mode.is_mathml() || mode.is_latex() || mode.is_typst() {
        Precedence::Atom
    } else {
        Precedence::Product
    }
}

impl PrintFragmentView<'_> {
    // Return the grouping at this node and the context for transparent
    // children. An explicit override consumes the context exactly once.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn grouping(&self, mode: PrintMode, parent: Parent) -> (bool, Parent) {
        use PrintFragmentView::*;
        if matches!(parent, Parent::Free) {
            return (false, Parent::Free);
        }
        let precedence = match self {
            Leaf(_) => return (false, parent),
            Sequence(parts) if parts.len() == 1 => return (false, parent),
            Arguments(list) if list.len() == 1 => {
                return (false, parent);
            }
            Arguments(list) if list.separator == ArgumentSeparator::Product => Precedence::Product,
            Arguments(_) | Sequence(_) => Precedence::Lowest,
            Raw(_) => return (parent.groups_raw(), Parent::Free),
            Text(..) | Apply(..) | Fenced(..) | Root(..) | Accent(..) => Precedence::Atom,
            Infix(op, ..) => op.precedence,
            Fraction(..) => fraction_precedence(mode),
            // Only a post-superscript conflicts with an enclosing exponent.
            MultiScripts(_, _, right)
                if right.iter().any(|p| !matches!(p, ScriptPair::Lower(_))) =>
            {
                Precedence::Power
            }
            Script(_, super::Script::Sub, _) | MultiScripts(..) => {
                return (matches!(parent, Parent::Script), Parent::Free);
            }
            Script(..) | Scripts(..) => Precedence::Power,
            Binding(p, _) => *p,
        };
        (parent.groups(precedence), Parent::Free)
    }
}

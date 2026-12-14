//! Presentation templates. Argument references are relative to the current call.
use super::legacy::{PrintOptions, PrintState};
use super::*;
use crate::atom::SymbolBuilder;
use std::{
    ops::{Bound, RangeBounds},
    sync::{Arc, OnceLock},
};

mod transform;
pub use transform::PrintTransform;
mod output;
pub(crate) use output::LayoutChecks;
pub use output::PrintOutput;

const MAX_TEMPLATE_NODES: usize = 1024;
const MAX_FIXED_ARGUMENTS: usize = 1024;

/// A display template for a variable or function.
///
/// # Examples
///
/// Use [`Self::arg`] to show an argument by its zero-based index. For
/// example, the following template puts square brackets around the first
/// argument of `coef`, even in an expression that was parsed earlier.
///
/// ```
/// use symbolica::prelude::*;
/// let expr = parse!("example::coef(x+y)");
/// let _ = symbol!("example::coef", print = PrintFragment::fenced("[", PrintFragment::arg(0), "]"));
/// assert_eq!(expr.to_string(), "[x+y]");
/// ```
///
/// Use [`Self::index`] to turn integer arguments into index names such as
/// `i` and `j`. Use [`Self::arg`] to keep the original numbers.
///
/// ```
/// use symbolica::prelude::*;
/// use PrintFragment as P;
/// let p = symbol!("example::p", print = P::styled("p", MathStyle::Bold)
///     .subscript(P::index(0)));
/// let dot = symbol!("example::dot", print = P::infix("·"));
/// let expr = function!(dot, function!(p, 0), function!(p, 1));
/// assert_eq!(expr.to_string(), "𝐩_(i)·𝐩_(j)");
/// ```
///
/// Each argument may appear at most once. Unselected arguments are hidden.
/// A missing argument causes the whole template to fall back to ordinary
/// printing. Use [`Self::args`] or [`Self::factors`] to select a range and
/// [`Self::at`] to choose how a nested argument appears.
///
/// Templates can contain up to 1024 nodes and nest up to 32 levels deep.
/// Fixed argument indices range from 0 to 1023 at each level. Use
/// [`Self::arguments`] to display a list of any length with MathML paging.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrintFragment {
    /// A literal identifier, escaped for the output format.
    Text(String),
    /// A literal identifier with explicit lettering.
    Styled(String, MathStyle),
    /// Trusted, mode-specific source. In MathML use a fragment without a math
    /// root, viewer paths, or markers. Prefer [`Self::text`] for user input.
    Raw(String),
    /// Use the terminal foreground of a built-in symbol for this fragment.
    Head(Box<Self>),
    /// Render one argument with its own notation.
    Argument(usize),
    /// Apply a local layout to a child, using that child's argument numbering.
    At(usize, Arc<Self>),
    /// Resolve and edit the child's own layout, preserving its argument scope.
    MapArg(usize, PrintTransform),
    /// The current atom with its native notation. Descendants retain their printers.
    Native,
    /// Name a numeric index, preserving other arguments as ordinary children.
    Index(usize),
    /// An operator between all arguments of a call with at least two arguments.
    InfixArguments(InfixOperator),
    /// An operator between two explicit operands.
    Infix(InfixOperator, Box<Self>, Box<Self>),
    /// A quotient, with independent numerator and denominator children.
    Fraction(Box<Self>, Box<Self>),
    /// A radical, with an optional degree (square root by default).
    Root(Box<Self>, Option<Box<Self>>),
    /// Explicit outward precedence for an otherwise opaque composition.
    WithPrecedence(Precedence, Box<Self>),
    /// Apply a role to the enclosed layout without changing its binding strength.
    WithRole(PrintRole, Box<Self>),
    /// A named context inherited by all enclosed arguments.
    WithCustomRole(Arc<str>, Box<Self>),
    /// Render the native comma-separated, pageable argument list.
    Arguments,
    /// A half-open range of arguments, with an optional exclusive end.
    ArgumentRange {
        start: usize,
        end: Option<usize>,
        separator: ArgumentSeparator,
    },
    /// Juxtapose several fragments.
    Sequence(Vec<Self>),
    /// Delimit a fragment.
    Fenced(String, Box<Self>, String),
    /// A decoration applied to its entire child.
    Accent(Accent, Box<Self>),
    /// Attach a subscript.
    Subscript(Box<Self>, Box<Self>),
    /// Attach a superscript.
    Superscript(Box<Self>, Box<Self>),
    /// A lower and an upper script aligned on the same base.
    Scripts(Box<Self>, Box<Self>, Box<Self>),
    /// Script columns on either side of a base, each side in reading order.
    MultiScripts {
        base: Box<Self>,
        left: Box<[ScriptPair]>,
        right: Box<[ScriptPair]>,
    },
}

/// How to separate consecutive arguments in a display template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgumentSeparator {
    /// Ordinary function arguments.
    Comma,
    /// Spaced labels, without arithmetic grouping.
    Space,
    /// Multiply the arguments in order, adding parentheses around sums.
    Product,
}

impl ArgumentSeparator {
    pub(super) fn operand(self) -> Parent {
        match self {
            Self::Product => Parent::Operand(Precedence::Product, true),
            _ => Parent::Free,
        }
    }
}

/// Placement of an argument in [PrintFragment::positions].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexPosition {
    Lower,
    Upper,
}

/// A subscript, a superscript or a vertically aligned pair of both.
/// Use [`Self::both`] to place one index directly above another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScriptPair {
    Lower(PrintFragment),
    Upper(PrintFragment),
    Both {
        lower: PrintFragment,
        upper: Box<PrintFragment>,
    },
}

/// A lower index, upper index or aligned pair of indices on a tensor.
pub use self::ScriptPair as TensorIndex;

impl ScriptPair {
    /// Align two fragments, lower first, in one column.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let pair = ScriptPair::both(P::arg(0), P::arg(1));
    /// let layout = P::text("T").indices([pair]).unwrap();
    /// let t = symbol!("print_demo::aligned", print = layout);
    /// assert_eq!(function!(t, 1, 2).render().latex().to_string(), "T_{1}^{2}");
    /// ```
    pub fn both(lower: impl Into<PrintFragment>, upper: impl Into<PrintFragment>) -> Self {
        Self::Both {
            lower: lower.into(),
            upper: Box::new(upper.into()),
        }
    }

    /// Every column has one fragment, and an aligned pair has a second one.
    pub(super) fn first(&self) -> &PrintFragment {
        match self {
            Self::Lower(part) | Self::Upper(part) | Self::Both { lower: part, .. } => part,
        }
    }

    pub(super) fn parts(&self) -> [Option<&PrintFragment>; 2] {
        match self {
            Self::Lower(part) => [Some(part), None],
            Self::Upper(part) => [None, Some(part)],
            Self::Both { lower, upper } => [Some(lower), Some(upper)],
        }
    }

    // Adjacent one-sided indices share a script in flat output. Each aligned
    // pair keeps its own column, even if its neighbours are also aligned.
    pub(super) fn runs(columns: &[Self]) -> impl Iterator<Item = &[Self]> {
        columns.chunk_by(|a, b| {
            matches!(
                (a, b),
                (Self::Lower(_), Self::Lower(_)) | (Self::Upper(_), Self::Upper(_))
            )
        })
    }
}

impl From<String> for PrintFragment {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for PrintFragment {
    fn from(value: &str) -> Self {
        Self::text(value)
    }
}

impl PrintFragment {
    // Look through roles only when inspecting shape. Rendering must still
    // visit each wrapper so callbacks see the full context.
    pub(super) fn content(&self) -> &Self {
        let mut part = self;
        while let Self::WithRole(_, inner) | Self::WithCustomRole(_, inner) = part {
            part = inner;
        }
        part
    }

    pub(super) fn visible_content(&self) -> &Self {
        let mut part = self.content();
        while let Self::Head(inner) | Self::WithPrecedence(_, inner) = part {
            part = inner.content();
        }
        part
    }

    /// Construct a literal identifier.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::text", print = P::text("λ"));
    /// assert_eq!(f.to_atom().to_string(), "λ");
    /// ```
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Construct an identifier with explicit lettering. Combine styles
    /// with `|`, for example `MathStyle::Bold | MathStyle::Italic`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::styled", print = P::styled("p", MathStyle::Bold | MathStyle::Italic));
    /// assert_eq!(f.to_atom().to_string(), "𝒑");
    /// ```
    pub fn styled(text: impl Into<String>, style: MathStyle) -> Self {
        Self::Styled(text.into(), style)
    }

    /// Decorate the entire fragment. Apply an accent before a subscript
    /// to decorate the base alone, or after it to include the script.
    /// The child retains its native MathML paging and expression paths.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use {MathStyle as S, PrintFragment as P};
    /// let p = P::styled("p", S::Bold | S::Italic);
    /// let component = symbol!("example::component", print = p.accent(Accent::Hat).subscript(P::index(0)));
    /// assert_eq!(function!(component, 0).to_string(), "hat(𝒑)_(i)");
    /// ```
    pub fn accent(self, accent: Accent) -> Self {
        Self::Accent(accent, Box::new(self))
    }

    /// Place a hat over this fragment.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::hat", print = P::text("n").hat());
    /// assert_eq!(f.to_atom().to_string(), "hat(n)");
    /// ```
    pub fn hat(self) -> Self {
        self.accent(Accent::Hat)
    }

    /// Place a tilde over this fragment.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::tilde", print = P::text("f").tilde());
    /// assert_eq!(f.to_atom().to_string(), "tilde(f)");
    /// ```
    pub fn tilde(self) -> Self {
        self.accent(Accent::Tilde)
    }

    /// Place a short bar over this fragment.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::bar", print = P::text("z").bar());
    /// assert_eq!(f.to_atom().to_string(), "bar(z)");
    /// ```
    pub fn bar(self) -> Self {
        self.accent(Accent::Bar)
    }

    /// Mark a vector with a right arrow.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::vec", print = P::text("p").vec());
    /// assert_eq!(f.to_atom().to_string(), "vec(p)");
    /// ```
    pub fn vec(self) -> Self {
        self.accent(Accent::Vec)
    }

    /// Place one dot above this fragment, for example for a time derivative.
    /// For a dot product, use `PrintFragment::infix("·")`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::dot", print = P::text("x").dot());
    /// assert_eq!(f.to_atom().to_string(), "dot(x)");
    /// ```
    pub fn dot(self) -> Self {
        self.accent(Accent::Dot)
    }

    /// Place two dots above this fragment.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::ddot", print = P::text("x").ddot());
    /// assert_eq!(f.to_atom().to_string(), "ddot(x)");
    /// ```
    pub fn ddot(self) -> Self {
        self.accent(Accent::DDot)
    }

    /// Apply Feynman slash notation. LaTeX requires the `slashed` package.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::slashed", print = P::arg(0).slashed());
    /// assert_eq!(function!(f, parse!("p")).to_string(), "slashed(p)");
    /// ```
    pub fn slashed(self) -> Self {
        self.accent(Accent::Slashed)
    }

    /// Strike through this fragment. LaTeX requires the `cancel` package.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::cancel", print = P::text("x").cancel());
    /// assert_eq!(f.to_atom().to_string(), "cancel(x)");
    /// ```
    pub fn cancel(self) -> Self {
        self.accent(Accent::Cancel)
    }

    /// Draw a line over the full width of this fragment.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::overline", print = P::text("AB").overline());
    /// assert_eq!(f.to_atom().to_string(), "overline(AB)");
    /// ```
    pub fn overline(self) -> Self {
        self.accent(Accent::Overline)
    }

    /// Draw a line under the full width of this fragment.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::underline", print = P::text("AB").underline());
    /// assert_eq!(f.to_atom().to_string(), "underline(AB)");
    /// ```
    pub fn underline(self) -> Self {
        self.accent(Accent::Underline)
    }

    /// Color this fragment like a built-in symbol in plain output. Apply
    /// before attaching scripts to color only the base. Transparent elsewhere.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let layout = P::text("p").as_head().subscript(P::arg(0));
    /// let p = symbol!("print_demo::momentum", print = layout);
    /// let opts = RenderOptions::new().color_mode(ColorMode::Always);
    /// assert!(function!(p, 1).render().with(&opts).to_string().contains("\x1b["));
    /// ```
    #[allow(clippy::wrong_self_convention)]
    pub fn as_head(self) -> Self {
        Self::Head(Box::new(self))
    }

    /// Insert trusted source for the current print mode without escaping it.
    /// Use [Self::text] for ordinary labels.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let ell = symbol!("print_demo::ell", print = |_, opts, _| {
    ///     opts.mode.is_latex().then(|| P::raw(r"\ell"))
    /// });
    /// assert_eq!(ell.to_atom().render().latex().to_string(), r"\ell");
    /// ```
    pub fn raw(source: impl Into<String>) -> Self {
        Self::Raw(source.into())
    }

    /// Show the argument at a zero-based index using its own notation.
    /// A missing argument restores ordinary printing for the whole call.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::arg", print = P::arg(1));
    /// assert_eq!(function!(f, 3, 5, 7).to_string(), "5");
    /// ```
    pub fn arg(index: usize) -> Self {
        Self::Argument(index)
    }

    /// Render argument `index` with a replacement layout. Inside it, [`Self::arg`],
    /// [`Self::index`], [`Self::arguments`] and further `at` calls refer to the
    /// selected child. Its own printer is bypassed, but visible descendants
    /// retain their printers and original MathML paths.
    ///
    /// A local layout may omit metadata, such as a representation's dimension.
    /// Each selected argument must exist and appear at most once. A missing
    /// argument makes the entire outer template fall back to native notation.
    /// The layout may also be a shared `Arc<PrintFragment>`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    /// let dot = symbol!("example::dot", print = P::infix_between(
    ///     P::at(0, P::text("p").subscript(P::arg(0))),
    ///     "·",
    ///     P::at(1, P::text("q").subscript(P::arg(0))),
    /// ));
    /// let p = parse!("p(2,mink(4))");
    /// let q = parse!("q(3,mink(4))");
    /// assert_eq!(function!(dot, p, q).to_string(), "p_(2)·q_(3)");
    /// ```
    pub fn at(index: usize, layout: impl Into<Arc<Self>>) -> Self {
        Self::At(index, layout.into())
    }

    /// Display `0` as `i`, `1` as `j`, and so on through `h`, then `ii`, `ij`, …
    /// Other values keep their usual notation. To show `p(4)` with a numeric
    /// subscript, use `PrintFragment::text("p").subscript(PrintFragment::arg(0))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::index", print = P::text("p").subscript(P::index(0)));
    /// assert_eq!(function!(f, 4).to_string(), "p_(m)");
    /// ```
    pub fn index(argument: usize) -> Self {
        Self::Index(argument)
    }

    /// Tell child printers which position the fragment occupies.
    /// A custom role is visible to descendants through [PrintContext::has_role].
    /// Use [PrintContext::custom_role] for the nearest name.
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// let x = symbol!("context_demo::momentum", print = |_, ctx| {
    ///     (ctx.custom_role() == Some("trace")).then(|| PrintFragment::text("p"))
    /// });
    /// let layout = PrintFragment::arg(0).in_role(PrintRole::Custom("trace"));
    /// let t = symbol!("context_demo::trace", print = layout);
    /// assert_eq!(function!(t, Atom::var(x)).to_string(), "p");
    /// ```
    pub fn in_role(self, role: PrintRole) -> Self {
        match role {
            PrintRole::Custom(name) => Self::WithCustomRole(name.into(), Box::new(self)),
            _ => Self::WithRole(role, Box::new(self)),
        }
    }

    /// Join all arguments with an operator. Calls with fewer than two
    /// arguments retain their native notation. Use [Self::infix_between]
    /// for two explicit operands.
    /// Defaults recognize relations, sums and powers. Other symbols use
    /// product precedence. Use [InfixOperator] to choose the precedence
    /// and which equal-precedence operands may omit parentheses.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::infix", print = P::infix("++"));
    /// assert_eq!(function!(f, 1, 2, 3).to_string(), "1++2++3");
    /// ```
    pub fn infix(operator: impl Into<InfixOperator>) -> Self {
        Self::InfixArguments(operator.into())
    }

    /// Compose an infix expression from custom operands.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::infix_between", print = P::infix_between(P::arg(1), "/", P::arg(0)));
    /// assert_eq!(function!(f, 2, 3).to_string(), "3/2");
    /// ```
    pub fn infix_between(left: Self, operator: impl Into<InfixOperator>, right: Self) -> Self {
        Self::Infix(operator.into(), Box::new(left), Box::new(right))
    }

    /// Typeset a stacked fraction where supported, and inline division elsewhere.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::fraction", print = P::fraction(P::arg(0), P::arg(1)));
    /// assert_eq!(function!(f, 1, 2).to_string(), "1/2");
    /// ```
    pub fn fraction(numerator: Self, denominator: Self) -> Self {
        Self::Fraction(Box::new(numerator), Box::new(denominator))
    }

    /// Display a square root or, with a degree, an indexed root.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::root", print = P::root(P::arg(0), Some(P::text("3"))));
    /// assert_eq!(function!(f, 8).to_string(), "root(3,8)");
    /// ```
    pub fn root(radicand: Self, degree: Option<Self>) -> Self {
        Self::Root(Box::new(radicand), degree.map(Box::new))
    }

    /// Override the binding strength of a fragment. On an infix expression
    /// this also controls grouping of its operands.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let op = P::infix("⊕").with_precedence(Precedence::Sum);
    /// let add = symbol!("print_demo::add", print = op);
    /// let dot = symbol!("print_demo::dot", print = P::infix("·"));
    /// assert_eq!(function!(dot, function!(add, 1, 2), 3).to_string(), "(1⊕2)·3");
    /// ```
    pub fn with_precedence(mut self, precedence: Precedence) -> Self {
        let mut part = &mut self;
        while let Self::WithRole(_, inner) | Self::WithCustomRole(_, inner) | Self::Head(inner) =
            part
        {
            part = inner;
        }
        match part {
            Self::Infix(op, ..) | Self::InfixArguments(op) => op.precedence = precedence,
            Self::WithPrecedence(p, _) => *p = precedence,
            _ => return Self::WithPrecedence(precedence, Box::new(self)),
        }
        self
    }

    /// Display all arguments separated by commas, with paging in MathML.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::arguments", print = P::fenced("[", P::arguments(), "]"));
    /// assert_eq!(function!(f, 1, 2, 3).to_string(), "[1,2,3]");
    /// ```
    pub fn arguments() -> Self {
        Self::Arguments
    }

    /// Show a comma-separated range of arguments. Page numbers are relative
    /// to the range. Child paths always retain their original indices.
    /// You can also select individual arguments outside the range.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::args", print = P::args(1..3));
    /// assert_eq!(function!(f, 1, 2, 3, 4).to_string(), "2,3");
    /// ```
    pub fn args(range: impl RangeBounds<usize>) -> Self {
        Self::join(range, ArgumentSeparator::Comma)
    }

    /// Display the selected arguments as a product in their original order.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    /// let chain = symbol!("example::chain", print = P::fenced("[", P::factors(2..), "]")
    ///     .scripts(P::arg(0), P::arg(1)));
    /// let value = function!(chain, 1, 2, parse!("a+b"), parse!("c"));
    /// assert_eq!(value.render().latex().to_string(), "[(a+b) c]_{1}^{2}");
    /// ```
    pub fn factors(range: impl RangeBounds<usize>) -> Self {
        Self::join(range, ArgumentSeparator::Product)
    }

    /// Display a range of arguments separated by commas, spaces or product signs.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::join", print = P::join(1.., ArgumentSeparator::Space));
    /// assert_eq!(function!(f, 1, 2, 3).to_string(), "2 3");
    /// ```
    pub fn join(range: impl RangeBounds<usize>, separator: ArgumentSeparator) -> Self {
        let start = match range.start_bound() {
            Bound::Unbounded => 0,
            Bound::Included(&i) => i,
            Bound::Excluded(&i) => i.saturating_add(1),
        };
        let end = match range.end_bound() {
            Bound::Unbounded => None,
            Bound::Excluded(&i) => Some(i),
            Bound::Included(&i) => Some(i.saturating_add(1)),
        };
        Self::ArgumentRange {
            start,
            end,
            separator,
        }
    }

    /// Place the fragments in order without inserting a separator.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::sequence", print = P::sequence([P::text("Δ"), P::arg(0)]));
    /// assert_eq!(function!(f, parse!("x")).to_string(), "Δx");
    /// ```
    pub fn sequence(parts: impl IntoIterator<Item = Self>) -> Self {
        Self::Sequence(parts.into_iter().collect())
    }

    /// Surround the body with literal delimiters.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::fenced", print = P::fenced("|", P::arg(0), "|"));
    /// assert_eq!(function!(f, -3).to_string(), "|-3|");
    /// ```
    pub fn fenced(open: impl Into<String>, body: Self, close: impl Into<String>) -> Self {
        Self::Fenced(open.into(), Box::new(body), close.into())
    }

    /// Attach a subscript below this base. Use [Self::arg] to keep integer
    /// values or [Self::index] to turn them into index names. To align two
    /// scripts in one column, use [Self::scripts].
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let p = symbol!("print_demo::p", print = P::text("p").subscript(P::arg(0)));
    /// let opts = RenderOptions::new().num_sub_as_subscript(true);
    /// assert_eq!(function!(p, 2).render().with(&opts).to_string(), "p₂");
    /// ```
    pub fn subscript(self, script: Self) -> Self {
        Self::Subscript(Box::new(self), Box::new(script))
    }

    /// Attach a superscript above this base. Use [Self::scripts] to align it
    /// with a subscript in the same column.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::superscript", print = P::text("T").superscript(P::arg(0)));
    /// assert_eq!(function!(f, 2).render().latex().to_string(), "T^{2}");
    /// ```
    pub fn superscript(self, script: Self) -> Self {
        Self::Superscript(Box::new(self), Box::new(script))
    }

    /// Align a lower and an upper script in the same column. Chaining
    /// [Self::subscript] and [Self::superscript] instead nests the scripts.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let f = symbol!("print_demo::scripts", print = P::text("T").scripts("i", "j"));
    /// assert_eq!(f.to_atom().render().latex().to_string(), "T_{i}^{j}");
    /// ```
    pub fn scripts(self, lower: impl Into<Self>, upper: impl Into<Self>) -> Self {
        Self::Scripts(
            Box::new(self),
            Box::new(lower.into()),
            Box::new(upper.into()),
        )
    }

    /// Place this fragment above the baseline in [Self::indices].
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let layout = P::text("T").indices([P::arg(0).upper()]).unwrap();
    /// assert_eq!(layout, P::tensor("T", "^").unwrap());
    /// ```
    pub fn upper(self) -> TensorIndex {
        TensorIndex::Upper(self)
    }

    /// Place this fragment below the baseline in [Self::indices].
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let layout = P::text("T").indices([P::arg(0).lower()]).unwrap();
    /// assert_eq!(layout, P::tensor("T", "_").unwrap());
    /// ```
    pub fn lower(self) -> TensorIndex {
        TensorIndex::Lower(self)
    }

    /// Attach one index per argument in order. In a callback you can choose
    /// upper or lower positions based on the arguments of the current call.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use IndexPosition::{Upper, Lower};
    /// use PrintFragment as P;
    /// let r = P::text("R").positions([Upper, Lower, Lower, Lower])?;
    /// assert_eq!(r, P::tensor("R", "^___")?);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn positions(
        self,
        positions: impl IntoIterator<Item = IndexPosition>,
    ) -> Result<Self, &'static str> {
        let positions = positions.into_iter();
        let mut columns = Vec::with_capacity(positions.size_hint().0.min(MAX_TEMPLATE_NODES - 2));
        for (i, position) in positions.enumerate() {
            if i >= MAX_TEMPLATE_NODES - 2 {
                return Err("display template exceeds 1024 nodes");
            }
            columns.push(match position {
                IndexPosition::Upper => Self::arg(i).upper(),
                IndexPosition::Lower => Self::arg(i).lower(),
            });
        }
        if columns.is_empty() {
            return Err("expected at least one script column");
        }
        let right = columns.into_boxed_slice();
        // Sequential slots are unique by construction. Only a composite
        // base or argument reference can introduce extra nodes or conflicts.
        if matches!(self, Self::Text(_) | Self::Styled(..) | Self::Raw(_)) {
            Ok(Self::MultiScripts {
                base: Box::new(self),
                left: Box::default(),
                right,
            })
        } else {
            self.checked_multiscripts(Box::default(), right)
        }
    }

    /// Attach ordered indices to the right of this fragment. Use
    /// [ScriptPair::both] to align two scripts in a single column.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    /// let t = P::text("T").indices([P::arg(1).upper(), P::index(0).lower()])?;
    /// assert_eq!(t, P::tensor_with_indices("T", "^_", [P::arg(1), P::index(0)])?);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn indices(
        self,
        indices: impl IntoIterator<Item = ScriptPair>,
    ) -> Result<Self, &'static str> {
        let right = indices.into_iter().take(MAX_TEMPLATE_NODES - 1).collect();
        self.checked_multiscripts(Box::default(), right)
    }

    /// Attach columns on either side in left-to-right order. Each column
    /// holds a lower script, an upper script, or both. Empty sides are allowed,
    /// provided there is at least one column in total.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    /// let isotope = P::text("C").multiscripts(
    ///     [ScriptPair::both(P::arg(0), P::arg(1))],
    ///     [P::arg(2).upper()],
    /// )?;
    /// let c = symbol!("example::isotope", print = isotope);
    /// assert_eq!(function!(c, 6, 14, 2).to_string(), "_(6)^(14)C^(2)");
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn multiscripts(
        self,
        left: impl IntoIterator<Item = ScriptPair>,
        right: impl IntoIterator<Item = ScriptPair>,
    ) -> Result<Self, &'static str> {
        // Read at most one column past the node limit, even for an unbounded
        // iterator. The base and the enclosing fragment need two nodes.
        let limit = MAX_TEMPLATE_NODES - 1;
        let left: Box<[_]> = left.into_iter().take(limit).collect();
        let right = right.into_iter().take(limit - left.len()).collect();
        self.checked_multiscripts(left, right)
    }

    fn checked_multiscripts(
        self,
        left: Box<[ScriptPair]>,
        right: Box<[ScriptPair]>,
    ) -> Result<Self, &'static str> {
        let result = Self::MultiScripts {
            base: Box::new(self),
            left,
            right,
        };
        result.check()?;
        Ok(result)
    }

    /// Attach one index per argument, in order. Use ^ for an upper index
    /// and _ for a lower index. Numeric arguments retain their values.
    /// See [Self::positions] for typed positions and [Self::indices] for explicit indices.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let r = symbol!("example::riemann", print = PrintFragment::tensor("R", "^___").unwrap());
    /// assert_eq!(function!(r, 0, 1, 2, 3).to_string(), "R^(0)_(1,2,3)");
    /// ```
    pub fn tensor(base: impl Into<Self>, positions: &str) -> Result<Self, &'static str> {
        base.into().positions(Self::parse_positions(positions)?)
    }

    fn parse_positions(
        positions: &str,
    ) -> Result<impl ExactSizeIterator<Item = IndexPosition> + '_, &'static str> {
        if positions.len() > MAX_TEMPLATE_NODES - 2 {
            return Err("display template exceeds 1024 nodes");
        }
        if positions.is_empty() || !positions.bytes().all(|c| matches!(c, b'^' | b'_')) {
            return Err("tensor positions must be a nonempty string of ^ and _");
        }
        Ok(positions.bytes().map(|c| {
            if c == b'^' {
                IndexPosition::Upper
            } else {
                IndexPosition::Lower
            }
        }))
    }

    /// Use explicit fragments for reordered, named, or composed tensor indices.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let layout = P::tensor_with_indices("g", "__", [P::index(1), P::index(0)]).unwrap();
    /// let g = symbol!("print_demo::metric", print = layout);
    /// assert_eq!(function!(g, 0, 1).to_string(), "g_(j,i)");
    /// ```
    pub fn tensor_with_indices(
        base: impl Into<Self>,
        positions: &str,
        indices: impl IntoIterator<Item = Self>,
    ) -> Result<Self, &'static str> {
        let positions = Self::parse_positions(positions)?;
        let mut indices = indices.into_iter();
        let mut slots = Vec::with_capacity(positions.len());
        const LENGTH: &str = "expected one index per tensor position";
        for position in positions {
            let index = indices.next().ok_or(LENGTH)?;
            slots.push(match position {
                IndexPosition::Upper => index.upper(),
                IndexPosition::Lower => index.lower(),
            });
        }
        if indices.next().is_some() {
            return Err(LENGTH);
        }
        base.into()
            .checked_multiscripts(Box::default(), slots.into_boxed_slice())
    }

    /// Check the layout without applying it to an expression. This catches
    /// errors such as duplicate argument references.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let repeated = P::sequence([P::arg(0), P::arg(0)]);
    /// assert!(repeated.validate().is_err());
    /// ```
    pub fn validate(&self) -> Result<(), &'static str> {
        self.check().map(|_| ())
    }

    /// Check the template and all argument references, including nested
    /// `at` scopes. Extra arguments may intentionally be hidden.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let second = P::arg(1);
    /// assert!(second.validate_for(parse!("pair(1,2)").as_view()).is_ok());
    /// assert!(second.validate_for(parse!("pair(1)").as_view()).is_err());
    /// ```
    pub fn validate_for(&self, atom: AtomView<'_>) -> Result<(), &'static str> {
        if !self.check_for(Some(atom))?.arity().fits(atom) {
            return Err("missing display argument");
        }
        Ok(())
    }

    // Bound the template independently of the size of its arguments. In
    // particular, repeated references could multiply work at each nested call.
    pub(crate) fn check(&self) -> Result<Slots, &'static str> {
        self.check_for(None)
    }

    // Preflight the whole layout before writing or calling child printers.
    // A layout can be reused on calls with different nested shapes.
    fn check_for(&self, atom: Option<AtomView<'_>>) -> Result<Slots, &'static str> {
        fn visit(
            part: &PrintFragment,
            depth: usize,
            nodes: &mut usize,
            slots: &mut Slots,
            atom: Option<AtomView<'_>>,
        ) -> Result<(), &'static str> {
            use PrintFragment::*;
            *nodes += 1;
            if depth > 32 || *nodes > MAX_TEMPLATE_NODES {
                return Err("display template exceeds 32 levels or 1024 nodes");
            }
            match part {
                Text(_) | Raw(_) => (),
                Styled(_, style) => style.check()?,
                Argument(i) | Index(i) | At(i, _) | MapArg(i, _) => {
                    if *i >= MAX_FIXED_ARGUMENTS {
                        return Err("use arguments() for large argument lists");
                    }
                    if slots.all.is_some() {
                        return Err(
                            "a full list (arguments or infix) must be the only argument reference",
                        );
                    }
                    if !slots.insert(*i)
                        || slots.range.is_some_and(|(start, end)| {
                            *i >= start && end.is_none_or(|stop| *i < stop)
                        })
                    {
                        return Err("duplicate argument reference");
                    }
                    if let At(_, layout) = part {
                        slots.scoped = true;
                        let child = match atom {
                            None => None,
                            Some(AtomView::Fun(f)) => {
                                Some(f.iter().nth(*i).ok_or("missing display argument")?)
                            }
                            Some(_) => return Err("expected a function argument"),
                        };
                        let mut inner = Slots::default();
                        visit(layout, depth + 1, nodes, &mut inner, child)?;
                        if let Some(child) = child
                            && !inner.arity().fits(child)
                        {
                            return Err("missing display argument");
                        }
                    }
                }
                ArgumentRange { start, end, .. } => {
                    if slots.all.is_some() || slots.range.is_some() {
                        return Err("only one argument range is allowed per scope");
                    }
                    if end.is_some_and(|stop| stop < *start) {
                        return Err("argument range ends before its start");
                    }
                    if slots.overlaps(*start, *end) {
                        return Err("duplicate argument reference");
                    }
                    slots.range = Some((*start, *end));
                }
                Native | Arguments | InfixArguments(_) => {
                    if slots.all.is_some() || !slots.indices.is_empty() || slots.range.is_some() {
                        return Err(
                            "a full list (arguments or infix) must be the only argument reference",
                        );
                    }
                    slots.native = matches!(part, Native);
                    slots.all = Some(if matches!(part, InfixArguments(_)) {
                        2
                    } else {
                        0
                    });
                }
                Head(body)
                | WithCustomRole(_, body)
                | WithRole(_, body)
                | Accent(_, body)
                | WithPrecedence(_, body)
                | Fenced(_, body, _) => visit(body, depth + 1, nodes, slots, atom)?,
                Sequence(parts) => {
                    for p in parts {
                        visit(p, depth + 1, nodes, slots, atom)?;
                    }
                }
                Scripts(base, lower, upper) => {
                    for part in [base, lower, upper] {
                        visit(part, depth + 1, nodes, slots, atom)?;
                    }
                }
                MultiScripts { base, left, right } => {
                    if left.is_empty() && right.is_empty() {
                        return Err("expected at least one script column");
                    }
                    visit(base, depth + 1, nodes, slots, atom)?;
                    for pair in left.iter().chain(right.iter()) {
                        visit(pair.first(), depth + 1, nodes, slots, atom)?;
                        if let ScriptPair::Both { upper, .. } = pair {
                            visit(upper, depth + 1, nodes, slots, atom)?;
                        }
                    }
                }
                Root(body, None) => visit(body, depth + 1, nodes, slots, atom)?,
                Root(base, Some(script))
                | Fraction(base, script)
                | Subscript(base, script)
                | Superscript(base, script)
                | Infix(_, base, script) => {
                    visit(base, depth + 1, nodes, slots, atom)?;
                    visit(script, depth + 1, nodes, slots, atom)?;
                }
            }
            Ok(())
        }
        let mut slots = Slots::default();
        visit(self, 1, &mut 0, &mut slots, atom)?;
        Ok(slots)
    }

    /// Format a fragment after the caller has checked applicability.
    pub(crate) fn format_checked(
        &self,
        atom: AtomView<'_>,
        opts: &RenderOptions,
        state: Frame,
    ) -> Option<String> {
        let mut out = String::new();
        self.write_to(
            atom,
            opts,
            state.clone(),
            state.position.binding(),
            &mut out,
            &mut PrintCache::default().flat(),
        )
        .ok()?
        .then_some(out)
    }

    /// The caller checks applicability before the first write. A writer
    /// error must propagate even after partial output.
    pub(crate) fn write_to<W: fmt::Write>(
        &self,
        atom: AtomView<'_>,
        opts: &RenderOptions,
        state: Frame,
        parent: Parent,
        out: &mut W,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, fmt::Error> {
        if opts.mode.is_mathml() && !matches!(self, Self::Raw(_)) {
            let Some(html) = mathml::format_fragment(self, atom, opts, state) else {
                return Ok(false);
            };
            out.write_str(&html)?;
            return Ok(true);
        }
        Flat::new(atom, opts, state, out, scope).fragment(self, parent)?;
        Ok(true)
    }
}

pub(super) struct Flat<'a, 'w, 's, W> {
    atom: AtomView<'a>,
    opts: &'w RenderOptions,
    child: Frame,
    out: &'w mut W,
    scope: &'w mut FlatScope<'s>,
}

impl<'a, 'w, 's, W: fmt::Write> Flat<'a, 'w, 's, W> {
    pub(super) fn new(
        atom: AtomView<'a>,
        opts: &'w RenderOptions,
        state: Frame,
        out: &'w mut W,
        scope: &'w mut FlatScope<'s>,
    ) -> Self {
        let mut child = state.child(PrintRole::Argument);
        child.position.bracket_level = state.position.bracket_level.saturating_add(1);
        Flat {
            atom,
            opts,
            child,
            out,
            scope,
        }
    }

    fn native_operand(&mut self, atom: AtomView<'_>, parent: Parent) -> fmt::Result {
        // The current symbol was already resolved. Only descendants dispatch again.
        match atom {
            AtomView::Fun(f) => f
                .format_native(
                    None,
                    self.out,
                    self.opts,
                    self.child.clone(),
                    parent,
                    self.scope,
                )
                .map(|_| ()),
            AtomView::Var(v) => {
                v.get_symbol()
                    .format_with_custom(self.opts, self.child.clone(), false, self.out)
            }
            other => {
                other.format_operand(self.out, self.opts, self.child.clone(), parent, self.scope)
            }
        }
    }

    fn literal(&mut self, s: &str, styled: bool) -> fmt::Result {
        let out = &mut *self.out;
        let latex = self.opts.mode.is_latex();
        if latex {
            let mut chars = s.chars().peekable();
            while let Some(c) = chars.next() {
                if styled && let Some(command) = alphabet::greek_latex(c) {
                    out.write_str(command)?;
                    if chars.peek().is_some_and(char::is_ascii_alphabetic) {
                        out.write_str("{}")?;
                    }
                    continue;
                }
                match c {
                    '#' | '$' | '%' | '&' | '_' | '{' | '}' => {
                        out.write_char('\\')?;
                        out.write_char(c)?;
                    }
                    '\\' => out.write_str("\\backslash{}")?,
                    '^' => out.write_str("\\textasciicircum{}")?,
                    '~' => out.write_str("\\textasciitilde{}")?,
                    _ => out.write_char(c)?,
                }
            }
        } else if self.opts.mode.is_typst()
            && !(s.chars().count() == 1 && s.starts_with(char::is_alphanumeric))
        {
            write!(out, "{s:?}")?;
        } else {
            out.write_str(s)?;
        }
        Ok(())
    }
}

// Recognize exact integers only. Floats, fractions and finite-field elements
// keep their ordinary notation, even when their printed value looks integral.
fn script_integer(
    atom: AtomView<'_>,
    part: &PrintFragment,
) -> Option<(smartstring::alias::String, bool)> {
    use PrintFragment::*;
    let mut digits = smartstring::alias::String::new();
    let part = part.content();
    match part {
        Text(s) => {
            let unsigned = s.strip_prefix('-').unwrap_or(s);
            if unsigned.is_empty() || !unsigned.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            digits.push_str(s);
        }
        WithPrecedence(_, inner) => return script_integer(atom, inner),
        Head(inner) => return script_integer(atom, inner).map(|(n, _)| (n, true)),
        At(i, layout) => {
            let AtomView::Fun(f) = atom else { return None };
            return script_integer(f.get(*i), layout);
        }
        Argument(i) | Index(i) => {
            let AtomView::Fun(f) = atom else { return None };
            let arg = f.get(*i);
            if matches!(part, Index(_)) && alphabet::nonnegative_integer(arg).is_some() {
                return None;
            }
            let AtomView::Num(n) = arg else { return None };
            match n.get_coeff_view() {
                CoefficientView::Natural(n, 1, 0, _) => write!(digits, "{n}").unwrap(),
                CoefficientView::Large(r, i) if i.is_zero() => {
                    let r = r.to_rat();
                    if !r.is_integer() {
                        return None;
                    }
                    write!(digits, "{}", r.numerator_ref()).unwrap();
                }
                _ => return None,
            }
        }
        _ => return None,
    }
    Some((digits, false))
}

// Inner brackets, operators and child printers can reset the foreground.
// Restore the enclosing head color without buffering the rendered subtree.
struct HeadWriter<'a>(&'a mut dyn fmt::Write);

impl fmt::Write for HeadWriter<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for part in text.split_inclusive("\x1b[0m") {
            self.0.write_str(part)?;
            if part.ends_with("\x1b[0m") {
                AnsiWrap::purple("").write_start(&mut self.0)?;
            }
        }
        Ok(())
    }
}

fn color_heads(opts: &RenderOptions) -> bool {
    opts.mode.is_symbolica()
        && opts.style.color_builtin_symbols
        && AnsiWrap::<&str>::should_colorize_with_mode(opts.style.color_mode)
}

impl<W: fmt::Write> Backend for Flat<'_, '_, '_, W> {
    const MATHML: bool = false;
    fn frame(&mut self) -> &mut Frame {
        &mut self.child
    }

    fn mode(&self) -> PrintMode {
        self.opts.mode
    }
    fn atom(&self) -> AtomView<'_> {
        self.atom
    }
    fn write(&mut self, s: &str) -> fmt::Result {
        self.out.write_str(s)
    }

    fn text(&mut self, s: &str, style: Option<MathStyle>) -> fmt::Result {
        let Some(style) = style else {
            return self.literal(s, false);
        };
        let lettering = style.lettering();
        let latex = self.opts.mode.is_latex();
        if !latex && !self.opts.mode.is_typst() {
            return lettering.write_unicode(s, self.out);
        }
        let greek = latex && s.chars().any(|c| alphabet::greek_latex(c).is_some());
        let (open, close) = if greek && lettering == alphabet::Lettering::Bold {
            ("\\boldsymbol{", "}")
        } else {
            lettering.delimiters(latex)
        };
        self.out.write_str(open)?;
        self.literal(s, true)?;
        self.out.write_str(close)
    }

    fn delimiter(&mut self, s: &str) -> fmt::Result {
        if self.opts.mode.is_symbolica() && matches!(s, "(" | ")" | "[" | "]" | "{" | "}" | "|") {
            AtomPrinter::bracket(s.chars().next().unwrap(), self.out, self.opts, &self.child)
        } else if matches!(s, "(" | ")" | "[" | "]" | "|") {
            self.out.write_str(s)
        } else {
            self.literal(s, false)
        }
    }

    fn operator(&mut self, op: &str) -> fmt::Result {
        let out = &mut *self.out;
        let opts = self.opts;
        let latex = opts.mode.is_latex();
        if latex {
            match op {
                "·" | "⋅" => out.write_str("\\cdot ")?,
                "×" => out.write_str("\\times ")?,
                "⊗" => out.write_str("\\otimes ")?,
                "⊕" => out.write_str("\\oplus ")?,
                "±" => out.write_str("\\pm ")?,
                "∓" => out.write_str("\\mp ")?,
                "−" => out.write_char('-')?,
                _ => self.literal(op, false)?,
            }
        } else if opts.mode.is_typst() {
            match op {
                "·" | "⋅" => out.write_str(" dot ")?,
                "+" | "-" | "−" | "±" | "∓" | "×" | "⊗" | "⊕" => out.write_str(op)?,
                _ => self.literal(op, false)?,
            }
        } else if opts.mode.is_symbolica()
            && opts.style.color_top_level_sum
            && self.child.position.depth == 1
            && matches!(op, "+" | "-" | "−")
        {
            write!(
                out,
                "{}",
                AnsiWrap::yellow(op).color_mode(opts.style.color_mode)
            )?;
        } else {
            out.write_str(op)?;
        }

        Ok(())
    }

    fn head(&mut self, part: &PrintFragment, parent: Parent) -> fmt::Result {
        if !color_heads(self.opts) {
            return self.fragment(part, parent);
        }
        AnsiWrap::purple("").write_start(self.out)?;
        Flat {
            atom: self.atom,
            opts: self.opts,
            child: self.child.clone(),
            out: &mut HeadWriter(self.out),
            scope: self.scope,
        }
        .fragment(part, parent)?;
        self.out.write_str("\x1b[0m")
    }

    fn numeric_script<'p>(
        &mut self,
        kind: Script,
        parts: impl ExactSizeIterator<Item = &'p PrintFragment>,
    ) -> Result<bool, fmt::Error> {
        let enabled = match kind {
            Script::Sub => self.opts.style.num_sub_as_subscript,
            Script::Super => self.opts.style.num_exp_as_superscript,
            _ => false,
        };
        if !enabled || !self.opts.mode.is_symbolica() {
            return Ok(false);
        }
        // Decide the whole run before emitting anything. Never probe a child
        // callback or parse its output to decide whether a script is numeric.
        let Some(numbers) = parts
            .map(|p| script_integer(self.atom, p))
            .collect::<Option<smallvec::SmallVec<[_; 4]>>>()
        else {
            return Ok(false);
        };
        let (open, sep, close) = if matches!(kind, Script::Sub) {
            ('₍', ',', '₎')
        } else {
            ('⁽', '˒', '⁾')
        };
        if numbers.len() > 1 {
            self.out.write_char(open)?;
        }
        for (i, (n, head)) in numbers.iter().enumerate() {
            if i > 0 {
                self.out.write_char(sep)?;
            }
            if *head && color_heads(self.opts) {
                AnsiWrap::purple("").write_start(self.out)?;
                kind.write_integer(n, self.out)?;
                self.out.write_str("\x1b[0m")?;
            } else {
                kind.write_integer(n, self.out)?;
            }
        }
        if numbers.len() > 1 {
            self.out.write_char(close)?;
        }
        Ok(true)
    }

    #[inline(always)]
    fn argument(&mut self, index: usize, slot: view::Slot, parent: Parent) -> fmt::Result {
        let AtomView::Fun(f) = self.atom else {
            unreachable!()
        };
        let arg = f.get(index);
        if matches!(slot, view::Slot::Named)
            && let Some(name) = alphabet::index_name(arg)
        {
            return self.literal(&name, false);
        }
        if matches!(parent, Parent::Free) {
            arg.format_scoped(self.out, self.opts, self.child.clone(), self.scope)
                .map(|_| ())
        } else {
            arg.format_operand(self.out, self.opts, self.child.clone(), parent, self.scope)
        }
    }

    fn map_arg(&mut self, index: usize, transform: &PrintTransform, parent: Parent) -> fmt::Result {
        let AtomView::Fun(f) = self.atom else {
            unreachable!()
        };
        let arg = f.get(index);
        let result = self.scope.dispatch(
            arg.get_symbol(),
            arg,
            self.opts,
            self.child.clone(),
            parent,
            Some(transform),
            |scope, part, _| {
                Flat::new(arg, self.opts, self.child.clone(), self.out, scope)
                    .fragment(part, parent)
                    .map(Some)
            },
        )?;
        if result.is_none() {
            self.native_operand(arg, parent)?;
        }
        Ok(())
    }

    fn native(&mut self, parent: Parent) -> fmt::Result {
        // Native notation reuses the current node, including its accents.
        self.child.position.depth -= 1;
        let result = self.native_operand(self.atom, parent);
        self.child.position.depth += 1;
        result
    }

    fn at(&mut self, index: usize, layout: &PrintFragment, parent: Parent) -> fmt::Result {
        let AtomView::Fun(f) = self.atom else {
            unreachable!()
        };
        Flat::new(
            f.get(index),
            self.opts,
            self.child.clone(),
            self.out,
            self.scope,
        )
        .fragment(layout, parent)
    }

    fn infix_arguments(&mut self, op: &InfixOperator, len: usize) -> fmt::Result {
        let AtomView::Fun(f) = self.atom else {
            unreachable!()
        };
        for (i, arg) in f.iter().enumerate() {
            if i != 0 {
                self.operator(&op.symbol)?;
            }
            arg.format_operand(
                self.out,
                self.opts,
                self.child.clone(),
                op.operand(i, len),
                self.scope,
            )?;
        }
        Ok(())
    }

    fn arguments(&mut self, list: view::Arguments, parent: Parent) -> fmt::Result {
        let AtomView::Fun(f) = self.atom else {
            unreachable!()
        };
        let product = list.separator == ArgumentSeparator::Product && list.len() > 1;
        let mut previous_numeric = false;
        for (i, arg) in f.iter().skip(list.start).take(list.len()).enumerate() {
            if i != 0 {
                match list.separator {
                    // A list remains one operand inside hat(...), frac(...), etc.
                    ArgumentSeparator::Comma if self.opts.mode.is_typst() => {
                        self.out.write_str(r"\,")?
                    }
                    ArgumentSeparator::Comma => self.out.write_char(',')?,
                    ArgumentSeparator::Space => self.out.write_str(match self.opts.mode {
                        PrintMode::Latex => "\\,",
                        PrintMode::Typst => " thin ",
                        _ => " ",
                    })?,
                    ArgumentSeparator::Product
                        if previous_numeric
                            && matches!(arg, AtomView::Num(_))
                            && (self.opts.mode.is_latex() || self.opts.mode.is_typst()) =>
                    {
                        self.operator("·")?
                    }
                    ArgumentSeparator::Product => AtomPrinter::multiplication(self.out, self.opts)?,
                }
            }
            previous_numeric = matches!(arg, AtomView::Num(_));
            // Native arithmetic is already grouped by format_operand. Only
            // the callbacks themselves need the surrounding product flag.
            let mut state = self.child.clone();
            if product {
                state.position.role = PrintRole::Factor;
                if arg.get_symbol().is_some() {
                    state.position.parent = Parent::Product;
                }
            }
            arg.format_operand(self.out, self.opts, state, parent, self.scope)?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Slots {
    native: bool,
    scoped: bool,
    // Minimum arity for a template that consumes the whole argument list.
    all: Option<usize>,
    // Keep the first 128 slots inline. Only explicit high indices grow this
    // bitset. An open-ended argument range never causes an allocation.
    indices: smallvec::SmallVec<[u64; 2]>,
    range: Option<(usize, Option<usize>)>,
}

impl Slots {
    fn insert(&mut self, index: usize) -> bool {
        let word = index / 64;
        if self.indices.len() <= word {
            self.indices.resize(word + 1, 0);
        }
        let bit = 1 << (index % 64);
        let fresh = self.indices[word] & bit == 0;
        self.indices[word] |= bit;
        fresh
    }

    fn overlaps(&self, start: usize, end: Option<usize>) -> bool {
        self.indices.iter().enumerate().any(|(i, word)| {
            // Intersection of this word with the half-open range [start, end).
            let from = |n: usize| {
                u64::MAX
                    .checked_shl(n.saturating_sub(i * 64).min(64) as u32)
                    .unwrap_or(0)
            };
            word & from(start) & !end.map_or(0, from) != 0
        })
    }

    // The same minimum applies at the root and inside each at() scope.
    // An empty argument list still requires a call, unlike a literal label.
    fn arity(&self) -> Arity {
        if self.native {
            return Arity::Label;
        }
        if let Some(minimum) = self.all {
            return Arity::AtLeast(minimum);
        }
        if self.indices.is_empty() && self.range.is_none() {
            return Arity::Label;
        }
        let fixed = self.indices.last().map_or(0, |word| {
            self.indices.len() * 64 - word.leading_zeros() as usize
        });
        let minimum = self
            .range
            .map_or(fixed, |(start, end)| fixed.max(end.unwrap_or(start)));
        if self.scoped {
            Arity::Scoped(minimum)
        } else {
            Arity::AtLeast(minimum)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arity {
    Label,
    AtLeast(usize),
    Scoped(usize),
}

impl Arity {
    fn fits(self, atom: AtomView<'_>) -> bool {
        match self {
            Self::Label => true,
            Self::AtLeast(n) | Self::Scoped(n) => {
                matches!(atom, AtomView::Fun(f) if f.get_nargs() >= n)
            }
        }
    }

    fn check(self, atom: AtomView<'_>, layout: &PrintFragment) -> Result<(), &'static str> {
        if !self.fits(atom) {
            return Err("missing display argument");
        }
        if matches!(self, Self::Scoped(_)) {
            layout.check_for(Some(atom))?;
        }
        Ok(())
    }
}

// Cache the validated arity alongside the registered template.
#[derive(PartialEq, Eq)]
pub(crate) struct RegisteredDisplay {
    pub(crate) fragment: PrintFragment,
    arity: Arity,
}

impl RegisteredDisplay {
    pub(crate) fn new(fragment: PrintFragment) -> Result<Self, &'static str> {
        Ok(Self {
            arity: fragment.check()?.arity(),
            fragment,
        })
    }

    pub(crate) fn resolve(&self, atom: AtomView<'_>) -> Result<&PrintFragment, &'static str> {
        self.arity.check(atom, &self.fragment)?;
        Ok(&self.fragment)
    }
}

type LayoutCallback =
    dyn Fn(AtomView, PrintContext<'_>, &LegacyOptions) -> Option<PrintOutput> + Send + Sync;

pub(crate) enum CustomPrint {
    Flat(PrintFunction),
    Layout {
        callback: Arc<LayoutCallback>,
        flat: OnceLock<PrintFunction>,
    },
}

impl From<PrintFunction> for CustomPrint {
    fn from(f: PrintFunction) -> Self {
        Self::Flat(f)
    }
}

impl CustomPrint {
    pub(crate) fn layout(
        callback: impl Fn(AtomView, PrintContext<'_>, &LegacyOptions) -> Option<PrintOutput>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self::Layout {
            callback: Arc::new(callback),
            flat: OnceLock::new(),
        }
    }

    pub(crate) fn call(
        &self,
        atom: AtomView<'_>,
        ctx: PrintContext<'_>,
        compat: &LegacyOptions,
    ) -> Option<PrintOutput> {
        match self {
            Self::Layout { callback, .. } => callback(atom, ctx, compat),
            Self::Flat(f) => f(atom, compat.get(ctx.options()), &ctx.legacy_state())
                .map(|s| PrintFragment::raw(s).into()),
        }
    }

    pub(crate) fn flat(&self) -> &PrintFunction {
        match self {
            Self::Flat(f) => f,
            Self::Layout { callback, flat } => flat.get_or_init(|| {
                let callback = callback.clone();
                Box::new(move |a, o, s| {
                    let options = o.clone().into();
                    let ctx = PrintContext::legacy(&options, *s);
                    callback(a, ctx, &LegacyOptions::default())?
                        .resolve(a, &mut LayoutChecks::default())
                        .ok()?
                        .format_checked(a, &options, Frame::from_legacy(*s))
                })
            }),
        }
    }
}

// The macro gives inline closures their argument types through `callback`.
// Inherent methods take precedence over trait methods, so an unconstrained
// `None` or `Some("...".into())` still infers Option<String> as before.
// An explicit fragment result or a direct value uses ApplyPrint instead.
#[doc(hidden)]
pub struct PrintSpec<T>(pub T);

impl<F> PrintSpec<F> {
    pub fn callback<R>(callback: F) -> Self
    where
        F: Fn(AtomView, &PrintOptions, &PrintState) -> Option<R>,
    {
        Self(callback)
    }
}

impl<F> PrintSpec<F>
where
    F: Fn(AtomView, &PrintOptions, &PrintState) -> Option<String> + Send + Sync + 'static,
{
    pub fn apply(self, builder: SymbolBuilder) -> SymbolBuilder {
        builder.with_print_function(self.0)
    }
}

#[doc(hidden)]
pub trait ApplyPrint<Signature = ()> {
    fn apply(self, builder: SymbolBuilder) -> SymbolBuilder;
}

impl<F, R> ApplyPrint<(PrintContext<'static>,)> for PrintSpec<F>
where
    F: Fn(AtomView, PrintContext<'_>) -> Option<R> + Send + Sync + 'static,
    R: Into<PrintOutput>,
{
    fn apply(self, builder: SymbolBuilder) -> SymbolBuilder {
        builder.with_print_output(self.0)
    }
}

impl<F, R> ApplyPrint for PrintSpec<F>
where
    F: Fn(AtomView, &PrintOptions, &PrintState) -> Option<R> + Send + Sync + 'static,
    R: Into<PrintOutput>,
{
    fn apply(self, builder: SymbolBuilder) -> SymbolBuilder {
        builder.with_custom_print(CustomPrint::layout(move |a, ctx, compat| {
            (self.0)(a, compat.get(ctx.options()), &ctx.legacy_state()).map(Into::into)
        }))
    }
}

impl ApplyPrint for PrintSpec<PrintFragment> {
    fn apply(self, builder: SymbolBuilder) -> SymbolBuilder {
        builder.with_display(self.0)
    }
}

impl ApplyPrint for PrintSpec<String> {
    fn apply(self, builder: SymbolBuilder) -> SymbolBuilder {
        builder.with_display(self.0.into())
    }
}

impl ApplyPrint for PrintSpec<&str> {
    fn apply(self, builder: SymbolBuilder) -> SymbolBuilder {
        builder.with_display(self.0.into())
    }
}

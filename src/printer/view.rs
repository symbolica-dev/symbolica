//! Borrow one level of presentation at a time. A template owns its children,
//! while a built-in can compose the same operations from stack-local views.
//! Only the output backend resolves argument slots into expression children.
use super::*;
use notation::{Head, Notation};

#[derive(Clone, Copy)]
pub(super) enum Slot {
    Plain,
    Named,
    // Native application and derivative-order parentheses size themselves
    // based on the rendered MathML child.
    Fenced,
}

#[derive(Clone, Copy)]
pub(super) enum Child<'a> {
    Template(&'a PrintFragment),
    Head(&'a Head),
    Argument(usize, Slot),
    Star,
}

#[derive(Clone, Copy)]
pub(super) enum Fence<'a> {
    Literal(&'a str, &'a str),
    Absolute,
}

/// The selected arguments after validating the call's arity.
#[derive(Clone, Copy)]
pub(super) struct Arguments {
    pub start: usize,
    pub end: usize,
    pub separator: ArgumentSeparator,
}

impl Arguments {
    pub fn len(self) -> usize {
        self.end - self.start
    }
}

/// A shallow, borrowed layout. Ordinary heads keep the native argument loop
/// for line breaks, cursors and pagination. Apply is the fixed unary layout
/// used when other arguments have moved into the head.
#[derive(Clone, Copy)]
pub(super) enum PrintFragmentView<'a> {
    Text(&'a str, Option<MathStyle>),
    Raw(&'a str),
    Leaf(Child<'a>),
    Arguments(Arguments),
    Sequence(&'a [PrintFragment]),
    Binding(Precedence, &'a PrintFragment),
    Infix(
        &'a InfixOperator,
        Option<(&'a PrintFragment, &'a PrintFragment)>,
    ),
    Fraction(&'a PrintFragment, &'a PrintFragment),
    Root(&'a PrintFragment, Option<&'a PrintFragment>),
    Accent(Accent, &'a PrintFragment),
    Fenced(Fence<'a>, Child<'a>),
    Script(Child<'a>, Script, Child<'a>),
    Scripts(&'a PrintFragment, &'a PrintFragment, &'a PrintFragment),
    MultiScripts(&'a PrintFragment, &'a [ScriptPair], &'a [ScriptPair]),
    Apply(&'a Head, Option<Script>),
}

use PrintFragmentView as View;

impl Script {
    fn role(self) -> PrintRole {
        match self {
            Self::Sub => PrintRole::Subscript,
            _ => PrintRole::Superscript,
        }
    }
}

/// Output operations that depend on the destination. The traversal owns
/// operand order, binding and script placement. A slot can be rendered now
/// or reserved for the MathML page renderer.
pub(super) trait Backend {
    const MATHML: bool;
    fn frame(&mut self) -> &mut Frame;
    fn scoped(&mut self, frame: Frame, f: impl FnOnce(&mut Self) -> fmt::Result) -> fmt::Result {
        let old = std::mem::replace(self.frame(), frame);
        let result = f(self);
        *self.frame() = old;
        result
    }

    fn placed(&mut self, role: PrintRole, child: Child<'_>, parent: Parent) -> fmt::Result {
        let frame = self.frame().clone().placed(role);
        self.scoped(frame, |out| out.child(child, parent))
    }

    fn mode(&self) -> PrintMode;
    fn atom(&self) -> AtomView<'_>;
    fn write(&mut self, s: &str) -> fmt::Result;
    fn text(&mut self, s: &str, style: Option<MathStyle>) -> fmt::Result;
    fn operator(&mut self, s: &str) -> fmt::Result;
    fn delimiter(&mut self, s: &str) -> fmt::Result;
    fn head(&mut self, part: &PrintFragment, parent: Parent) -> fmt::Result {
        self.fragment(part, parent)
    }
    fn numeric_script<'a>(
        &mut self,
        _kind: Script,
        _parts: impl ExactSizeIterator<Item = &'a PrintFragment>,
    ) -> Result<bool, fmt::Error> {
        Ok(false)
    }
    fn argument(&mut self, index: usize, slot: Slot, parent: Parent) -> fmt::Result;
    fn arguments(&mut self, list: Arguments, parent: Parent) -> fmt::Result;
    fn infix_arguments(&mut self, op: &InfixOperator, len: usize) -> fmt::Result;
    fn map_arg(&mut self, index: usize, transform: &PrintTransform, parent: Parent) -> fmt::Result;
    fn native(&mut self, parent: Parent) -> fmt::Result;
    fn at(&mut self, index: usize, layout: &PrintFragment, parent: Parent) -> fmt::Result;

    #[inline(always)]
    fn child(&mut self, child: Child<'_>, parent: Parent) -> fmt::Result {
        match child {
            Child::Template(p) => self.fragment(p, parent),
            Child::Argument(i, slot) => self.argument(i, slot, parent),
            Child::Head(head) => self.write(head.name(self.mode())),
            Child::Star => self.write(if Self::MATHML { "<mo>*</mo>" } else { "*" }),
        }
    }

    #[inline]
    fn row(&mut self, body: impl FnOnce(&mut Self) -> fmt::Result) -> fmt::Result {
        if Self::MATHML {
            self.write("<mrow>")?;
        }
        body(self)?;
        if Self::MATHML {
            self.write("</mrow>")?;
        }
        Ok(())
    }

    #[inline]
    fn token(&mut self, source: &str) -> fmt::Result {
        if source.is_empty() {
            Ok(())
        } else {
            self.write(source)
        }
    }

    // The same terminal convention applies to bare, paired and tensor scripts.
    fn plain_script(&mut self, kind: Script, part: &PrintFragment) -> fmt::Result {
        if self.numeric_script(kind, std::iter::once(part))? {
            return Ok(());
        }
        self.write(if matches!(kind, Script::Super) {
            "^"
        } else {
            "_"
        })?;
        self.delimiter("(")?;
        self.placed(kind.role(), Child::Template(part), Parent::Free)?;
        self.delimiter(")")
    }

    #[inline(always)]
    fn script(&mut self, base: Child<'_>, kind: Script, script: Child<'_>) -> fmt::Result {
        let d = kind.delimiters(self.mode());
        self.token(d.open)?;
        self.placed(PrintRole::ScriptBase, base, Parent::Script)?;
        if self.mode().is_symbolica()
            && let Child::Template(part) = script
        {
            return self.plain_script(kind, part);
        }
        self.token(d.between)?;
        self.placed(kind.role(), script, Parent::Free)?;
        self.token(d.close)
    }

    /// Only special arities replace the ordinary, pageable argument list.
    /// Keep the native dispatch separate from the variadic formatting loop.
    fn builtin(
        &mut self,
        notation: &Notation,
        call: FunView<'_>,
        parent: Parent,
    ) -> Option<fmt::Result> {
        use Child::{Argument, Star};
        const FIRST: Child<'static> = Argument(0, Slot::Plain);
        Some(match (notation, call.get_nargs()) {
            (Notation::Abs, 1) => self.render(View::Fenced(Fence::Absolute, FIRST), parent),
            (Notation::Conjugate, 1) => {
                self.render(View::Script(FIRST, Script::Conjugate, Star), parent)
            }
            (Notation::Indexed(head), 2) => {
                self.render(View::Apply(head, Some(Script::Sub)), parent)
            }
            (Notation::DerivativeOrder(head), 2) => {
                let order = (!call.get(0).is_zero()).then_some(Script::Order);
                self.render(View::Apply(head, order), parent)
            }
            _ => return None,
        })
    }

    // Dispatch at the point where the variant is known so a recursive
    // template walk never needs to materialize the intermediate view.
    fn fragment(&mut self, part: &PrintFragment, parent: Parent) -> fmt::Result {
        use Child::Template;
        use PrintFragment as P;
        match part {
            P::Text(s) => self.render(View::Text(s, None), parent),
            P::Styled(s, style) => self.render(View::Text(s, Some(*style)), parent),
            P::Raw(s) => self.render(View::Raw(s), parent),
            P::Argument(i) => self.render(View::Leaf(Child::Argument(*i, Slot::Plain)), parent),
            P::Index(i) => self.render(View::Leaf(Child::Argument(*i, Slot::Named)), parent),
            P::Head(part) => self.head(part, parent),
            P::WithCustomRole(name, part) => {
                let frame = self.frame().clone().named(name.clone());
                self.scoped(frame, |out| out.fragment(part, parent))
            }
            P::WithRole(role, part) => self.placed(*role, Template(part), parent),
            P::Native => self.native(parent),
            P::MapArg(i, transform) => self.map_arg(*i, transform, parent),
            P::At(i, layout) => self.at(*i, layout, parent),
            P::Arguments | P::ArgumentRange { .. } => {
                let AtomView::Fun(f) = self.atom() else {
                    unreachable!()
                };
                let args = match part {
                    P::ArgumentRange {
                        start,
                        end,
                        separator,
                    } => Arguments {
                        start: *start,
                        end: end.unwrap_or(f.get_nargs()),
                        separator: *separator,
                    },
                    _ => Arguments {
                        start: 0,
                        end: f.get_nargs(),
                        separator: ArgumentSeparator::Comma,
                    },
                };
                self.render(View::Arguments(args), parent)
            }
            P::Sequence(parts) => self.render(View::Sequence(parts), parent),
            P::WithPrecedence(p, part) => self.render(View::Binding(*p, part), parent),
            P::InfixArguments(op) => self.render(View::Infix(op, None), parent),
            P::Infix(op, left, right) => self.render(View::Infix(op, Some((left, right))), parent),
            P::Fraction(num, den) => self.render(View::Fraction(num, den), parent),
            P::Root(body, degree) => self.render(View::Root(body, degree.as_deref()), parent),
            P::Accent(kind, body) => self.render(View::Accent(*kind, body), parent),
            P::Fenced(open, body, close) => self.render(
                View::Fenced(Fence::Literal(open, close), Template(body)),
                parent,
            ),
            P::Subscript(base, sub) => self.render(
                View::Script(Template(base), Script::Sub, Template(sub)),
                parent,
            ),
            P::Superscript(base, sup) => self.render(
                View::Script(Template(base), Script::Super, Template(sup)),
                parent,
            ),
            P::Scripts(base, sub, sup) => self.render(View::Scripts(base, sub, sup), parent),
            P::MultiScripts { base, left, right } => {
                self.render(View::MultiScripts(base, left, right), parent)
            }
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn render(&mut self, view: View<'_>, parent: Parent) -> fmt::Result {
        let mode = self.mode();
        let (wrap, pass) = view.grouping(mode, parent);
        let (open, close) = match (wrap, mode, view) {
            (false, _, _) => ("", ""),
            (_, PrintMode::MathML, _) => ("<mrow><mo>(</mo>", "<mo>)</mo></mrow>"),
            (_, PrintMode::Latex, View::Script(_, Script::Conjugate, _)) => ("\\left(", "\\right)"),
            _ => ("(", ")"),
        };
        if wrap && mode.is_symbolica() {
            self.delimiter(open)?;
        } else {
            self.token(open)?;
        }
        match view {
            View::Text(s, style) => self.text(s, style)?,
            View::Raw(s) => self.row(|out| out.write(s))?,
            View::Leaf(child) => self.child(child, pass)?,
            View::Arguments(list) => {
                let context = if list.len() == 1 {
                    pass
                } else {
                    list.separator.operand()
                };
                self.arguments(list, context)?;
            }
            View::Binding(_, part) => self.fragment(part, pass)?,
            View::Infix(op, operands) => {
                // Expose only actual infix boundaries, never operators inside
                // arbitrary raw markup. Grouping has already inserted fences.
                if Self::MATHML {
                    self.write(match op.precedence {
                        Precedence::Lowest => r#"<mrow data-symbolica-infix="lowest">"#,
                        Precedence::Relation => r#"<mrow data-symbolica-infix="relation">"#,
                        Precedence::Sum => r#"<mrow data-symbolica-infix="sum">"#,
                        Precedence::Product => r#"<mrow data-symbolica-infix="product">"#,
                        Precedence::Power => r#"<mrow data-symbolica-infix="power">"#,
                        Precedence::Atom => r#"<mrow data-symbolica-infix="atom">"#,
                    })?;
                }
                if let Some((left, right)) = operands {
                    self.fragment(left, op.operand(0, 2))?;
                    self.operator(&op.symbol)?;
                    self.fragment(right, op.operand(1, 2))?;
                } else {
                    let AtomView::Fun(f) = self.atom() else {
                        unreachable!()
                    };
                    let len = f.get_nargs();
                    if len == 2 {
                        // Keep a binary pair together and budget its children independently.
                        self.argument(0, Slot::Plain, op.operand(0, 2))?;
                        self.operator(&op.symbol)?;
                        self.argument(1, Slot::Plain, op.operand(1, 2))?;
                    } else {
                        self.infix_arguments(op, len)?;
                    }
                }
                if Self::MATHML {
                    self.write("</mrow>")?;
                }
            }
            View::Fraction(num, den) => {
                let d = Delimiters::fraction(mode);
                let (left, right) = if Self::MATHML || mode.is_latex() || mode.is_typst() {
                    (Parent::Free, Parent::Free)
                } else {
                    (
                        Parent::Operand(Precedence::Product, true),
                        Parent::Operand(Precedence::Product, false),
                    )
                };
                self.write(d.open)?;
                self.placed(PrintRole::Numerator, Child::Template(num), left)?;
                if !Self::MATHML {
                    self.write(d.between)?;
                }
                self.placed(PrintRole::Denominator, Child::Template(den), right)?;
                self.write(d.close)?;
            }
            View::Root(body, degree) => {
                let d = Delimiters::root(mode, degree.is_some());
                self.write(d.open)?;
                if !Self::MATHML
                    && let Some(degree) = degree
                {
                    self.fragment(degree, Parent::Free)?;
                    self.write(d.between)?;
                }
                self.fragment(body, Parent::Free)?;
                if Self::MATHML
                    && let Some(degree) = degree
                {
                    self.fragment(degree, Parent::Free)?;
                }
                self.write(d.close)?;
            }
            View::Accent(kind, body) => {
                let (open, close) = kind.delimiters(mode, body);
                self.write(open)?;
                let frame = self.frame().clone().decorated(kind);
                self.scoped(frame, |out| out.fragment(body, Parent::Free))?;
                self.write(close)?;
            }
            View::Sequence(parts) => self.row(|out| {
                for (i, part) in parts.iter().enumerate() {
                    // Typst reads adjacent letters as one variable name.
                    use PrintFragment::{Fenced, Raw};
                    if mode.is_typst()
                        && i != 0
                        && !matches!(part.visible_content(), Raw(_) | Fenced(..))
                        && !matches!(parts[i - 1].visible_content(), Raw(_) | Fenced(..))
                    {
                        out.write(" ")?;
                    }
                    out.fragment(part, pass)?;
                }
                Ok(())
            })?,
            View::Fenced(fence, body) => self.row(|out| match fence {
                Fence::Literal(left, right) => {
                    out.delimiter(left)?;
                    out.child(body, Parent::Free)?;
                    out.delimiter(right)
                }
                Fence::Absolute => {
                    const BAR: &str = "<mo fence=\"true\">|</mo>";
                    let (left, right) = match mode {
                        PrintMode::MathML => (BAR, BAR),
                        PrintMode::Latex => ("\\left|", "\\right|"),
                        _ => ("abs(", ")"),
                    };
                    out.write(left)?;
                    out.child(body, Parent::Free)?;
                    out.write(right)
                }
            })?,
            View::Script(base, kind, script) => self.script(base, kind, script)?,
            View::Scripts(base, lower, upper) if mode.is_symbolica() => {
                self.placed(PrintRole::ScriptBase, Child::Template(base), Parent::Script)?;
                self.plain_script(Script::Sub, lower)?;
                self.plain_script(Script::Super, upper)?;
            }
            View::Scripts(base, lower, upper) => {
                let (start, sub, sup, end) = match mode {
                    PrintMode::MathML => ("<msubsup>", "", "", "</msubsup>"),
                    PrintMode::Latex => ("", "_{", "}^{", "}"),
                    _ => ("", "_(", ")^(", ")"),
                };
                self.token(start)?;
                self.placed(PrintRole::ScriptBase, Child::Template(base), Parent::Script)?;
                self.token(sub)?;
                self.placed(PrintRole::Subscript, Child::Template(lower), Parent::Free)?;
                self.token(sup)?;
                self.placed(PrintRole::Superscript, Child::Template(upper), Parent::Free)?;
                self.write(end)?;
            }
            View::MultiScripts(base, left, right) => self.multiscripts(base, left, right)?,
            View::Apply(head, script) => {
                let d = Delimiters::application(mode);
                self.token(d.open)?;
                let base = Child::Head(head);
                if let Some(kind) = script {
                    let slot = if matches!(kind, Script::Order) {
                        Slot::Fenced
                    } else {
                        Slot::Plain
                    };
                    self.script(base, kind, Child::Argument(0, slot))?;
                } else {
                    self.child(base, Parent::Free)?;
                }
                self.write(d.between)?;
                self.argument(1, Slot::Fenced, Parent::Free)?;
                self.write(d.close)?;
            }
        }
        if wrap && mode.is_symbolica() {
            self.delimiter(close)
        } else {
            self.token(close)
        }
    }

    fn multiscripts(
        &mut self,
        base: &PrintFragment,
        left: &[ScriptPair],
        right: &[ScriptPair],
    ) -> fmt::Result {
        let mode = self.mode();
        if Self::MATHML {
            self.write("<mmultiscripts>")?;
            self.placed(PrintRole::ScriptBase, Child::Template(base), Parent::Script)?;
            // MathML places prescripts after postscripts. Both lists keep
            // their reading order, with a placeholder for each missing script.
            for (is_left, side) in [(false, right), (true, left)] {
                if side.is_empty() {
                    continue;
                }
                if is_left {
                    self.write("<mprescripts/>")?;
                }
                for run in ScriptPair::runs(side) {
                    let context = Self::index_context(run.len(), mode);
                    for pair in run {
                        for (role, part) in [PrintRole::Subscript, PrintRole::Superscript]
                            .into_iter()
                            .zip(pair.parts())
                        {
                            if let Some(part) = part {
                                self.placed(role, Child::Template(part), context)?;
                            } else {
                                self.write("<none/>")?;
                            }
                        }
                    }
                }
            }
            return self.write("</mmultiscripts>");
        }

        // Typst can anchor the innermost left column directly on the base.
        // Earlier columns and LaTeX prescripts use an empty nucleus.
        let mut prescripts = ScriptPair::runs(left).peekable();
        while let Some(run) = prescripts.next() {
            if mode.is_typst() {
                self.write("attach(")?;
                if prescripts.peek().is_none() {
                    self.placed(PrintRole::ScriptBase, Child::Template(base), Parent::Script)?;
                } else {
                    self.write("\"\"")?;
                }
                self.flat_column(run, true)?;
                self.write(")")?;
            } else {
                if mode.is_latex() {
                    self.write("{}")?;
                }
                self.flat_column(run, false)?;
            }
        }
        if !mode.is_typst() || left.is_empty() {
            self.placed(PrintRole::ScriptBase, Child::Template(base), Parent::Script)?;
        }
        for (i, run) in ScriptPair::runs(right).enumerate() {
            if i != 0 {
                match mode {
                    PrintMode::Latex => self.write("{}")?,
                    PrintMode::Typst => self.write("\"\"")?,
                    _ => (),
                }
            }
            self.flat_column(run, false)?;
        }
        Ok(())
    }

    fn index_context(count: usize, mode: PrintMode) -> Parent {
        // Side-by-side indices need grouping around a compound expression.
        if count > 1 && (mode.is_latex() || mode.is_typst() || mode.is_mathml()) {
            Parent::Operand(Precedence::Product, false)
        } else {
            Parent::Free
        }
    }

    #[inline]
    fn flat_column(&mut self, run: &[ScriptPair], typst_left: bool) -> fmt::Result {
        let mode = self.mode();
        let separator = match mode {
            PrintMode::Latex => "\\,",
            PrintMode::Typst => " thin ",
            _ => ",",
        };
        let context = Self::index_context(run.len(), mode);
        let upper = matches!(run[0], ScriptPair::Upper(_));
        let kind = if upper { Script::Super } else { Script::Sub };
        if mode.is_symbolica()
            && let [pair] = run
        {
            self.plain_script(kind, pair.first())?;
            if let ScriptPair::Both { upper, .. } = pair {
                self.plain_script(Script::Super, upper)?;
            }
            return Ok(());
        }
        if mode.is_symbolica() && self.numeric_script(kind, run.iter().map(ScriptPair::first))? {
            return Ok(());
        }
        let d = kind.delimiters(mode);
        if mode.is_symbolica() {
            self.write(if upper { "^" } else { "_" })?;
            self.delimiter("(")?;
        } else if typst_left {
            self.write(if upper { ", tl: " } else { ", bl: " })?;
        } else {
            self.write(d.between)?;
        }
        for (i, column) in run.iter().enumerate() {
            if i != 0 {
                self.write(separator)?;
            }
            self.placed(kind.role(), Child::Template(column.first()), context)?;
        }
        // An aligned column is always a run of one.
        if let ScriptPair::Both { upper, .. } = &run[0] {
            self.write(match mode {
                PrintMode::Latex => "}^{",
                PrintMode::Typst if typst_left => ", tl: ",
                _ => ")^(",
            })?;
            self.placed(PrintRole::Superscript, Child::Template(upper), Parent::Free)?;
        }
        if mode.is_symbolica() {
            self.delimiter(")")?;
        } else if !typst_left {
            self.write(d.close)?;
        }
        Ok(())
    }
}

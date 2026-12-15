//! Delimiters shared by fragment rendering and native arithmetic.
use super::PrintMode;

#[derive(Clone, Copy)]
pub(super) enum Script {
    Sub,
    Super,
    Order,
    Conjugate,
}

impl Script {
    /// The caller has verified that the input is a signed decimal integer.
    pub fn write_integer(self, text: &str, out: &mut impl std::fmt::Write) -> std::fmt::Result {
        let (digits, minus) = match self {
            Self::Super => (['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'], '⁻'),
            Self::Sub => (['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'], '₋'),
            _ => unreachable!(),
        };
        for c in text.bytes() {
            out.write_char(match c {
                b'-' => minus,
                b'0'..=b'9' => digits[(c - b'0') as usize],
                _ => return Err(std::fmt::Error),
            })?;
        }
        Ok(())
    }

    pub fn delimiters(self, mode: PrintMode) -> Delimiters {
        use PrintMode::*;
        use Script::*;
        let (open, between, close) = match (self, mode) {
            (Sub, MathML) => ("<msub>", "", "</msub>"),
            (_, MathML) => ("<msup>", "", "</msup>"),
            (Conjugate, Latex) => ("{", "}^{", "}"),
            (Conjugate, _) => ("", "^", ""),
            (Sub, Latex) => ("", "_{", "}"),
            (Sub, _) => ("", "_(", ")"),
            (Super, Latex) => ("", "^{", "}"),
            (Super, _) => ("", "^(", ")"),
            (Order, Latex) => ("", "^{(", ")}"),
            (Order, _) => ("", "^((", "))"),
        };
        Delimiters {
            open,
            between,
            close,
        }
    }
}

/// Delimiters before, between and after the operands, with no string building.
/// Native products can write each part separately around their own traversal.
pub(super) struct Delimiters {
    pub open: &'static str,
    pub between: &'static str,
    pub close: &'static str,
}

impl Delimiters {
    pub fn application(mode: PrintMode) -> Self {
        let (open, between, close) = match mode {
            PrintMode::MathML => ("<mrow>", "<mo>&#x2061;</mo>", "</mrow>"),
            PrintMode::Latex => ("", "\\!\\left(", "\\right)"),
            _ => ("", "(", ")"),
        };
        Self {
            open,
            between,
            close,
        }
    }

    pub fn fraction(mode: PrintMode) -> Self {
        let (open, between, close) = match mode {
            PrintMode::Latex => ("\\frac{", "}{", "}"),
            PrintMode::Typst => ("frac(", ",", ")"),
            PrintMode::MathML => ("<mfrac>", "", "</mfrac>"),
            _ => ("", "/", ""),
        };
        Self {
            open,
            between,
            close,
        }
    }

    /// MathML takes the radicand first. Other modes put the degree first.
    pub fn root(mode: PrintMode, indexed: bool) -> Self {
        let (open, between, close) = match (mode, indexed) {
            (PrintMode::Latex, false) => ("\\sqrt{", "", "}"),
            (PrintMode::Latex, true) => ("\\sqrt[", "]{", "}"),
            (PrintMode::MathML, false) => ("<msqrt>", "", "</msqrt>"),
            (PrintMode::MathML, true) => ("<mroot>", "", "</mroot>"),
            (_, false) => ("sqrt(", "", ")"),
            (_, true) => ("root(", ",", ")"),
        };
        Self {
            open,
            between,
            close,
        }
    }
}

/// A decoration around one complete [print fragment](super::PrintFragment).
/// Feynman slashes and cancellation use the LaTeX packages `slashed` and
/// `cancel`, respectively. Plain output spells out the operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Accent {
    Hat,
    Tilde,
    Bar,
    Vec,
    Dot,
    DDot,
    Slashed,
    Cancel,
    Overline,
    Underline,
}

impl Accent {
    pub(super) fn delimiters(
        self,
        mode: PrintMode,
        body: &super::PrintFragment,
    ) -> (&'static str, &'static str) {
        use super::PrintFragment::{Styled, Text};
        use Accent::*;
        // Terminal color and binding declarations have no visible width.
        let mut body = body;
        while let super::PrintFragment::Head(part) | super::PrintFragment::WithPrecedence(_, part) =
            body
        {
            body = part;
        }
        let short =
            matches!(body, Text(s) | Styled(s, _) if !s.is_empty() && s.chars().nth(1).is_none());
        match mode {
            PrintMode::MathML => {
                const OVER: &str = r#"<mover accent="true"><mrow>"#;
                match self {
                    Hat => (OVER, r#"</mrow><mo stretchy="true">ˆ</mo></mover>"#),
                    Tilde => (OVER, r#"</mrow><mo stretchy="true">˜</mo></mover>"#),
                    Bar => (OVER, r#"</mrow><mo stretchy="false">¯</mo></mover>"#),
                    Vec => (OVER, r#"</mrow><mo stretchy="true">→</mo></mover>"#),
                    Dot => (OVER, r#"</mrow><mo stretchy="false">˙</mo></mover>"#),
                    DDot => (OVER, r#"</mrow><mo stretchy="false">¨</mo></mover>"#),
                    Overline => (OVER, r#"</mrow><mo stretchy="true">¯</mo></mover>"#),
                    Underline => (
                        r#"<munder accentunder="true"><mrow>"#,
                        r#"</mrow><mo stretchy="true">_</mo></munder>"#,
                    ),
                    // MathML Core has no menclose. Paint the stroke on the row so
                    // the original children remain selectable and expandable.
                    // A steep slash fits one glyph. For a composite or a dynamic
                    // argument, span the row regardless of the final aspect ratio.
                    Slashed if short => (
                        r#"<mrow style="background:linear-gradient(115deg,transparent calc(50% - .025em),currentColor 0 calc(50% + .025em),transparent 0)">"#,
                        "</mrow>",
                    ),
                    Slashed | Cancel => (
                        r#"<mrow style="background:linear-gradient(to bottom right,transparent calc(50% - .025em),currentColor 0 calc(50% + .025em),transparent 0)">"#,
                        "</mrow>",
                    ),
                }
            }
            // The slashed package builds a control sequence name from the
            // operand. Give it a single local token for composite operands,
            // keeping its per-letter adjustments for literal identifiers.
            PrintMode::Latex
                if self == Slashed
                    && !matches!(body, Text(s) if s.chars().all(char::is_alphanumeric)) =>
            {
                (
                    r"{\def\symbolicaslashbase{",
                    r"}\slashed{\symbolicaslashbase}}",
                )
            }
            PrintMode::Latex => (
                match self {
                    Hat if short => r"\hat{",
                    Hat => r"\widehat{",
                    Tilde if short => r"\tilde{",
                    Tilde => r"\widetilde{",
                    Bar => r"\bar{",
                    Vec => r"\vec{",
                    Dot => r"\dot{",
                    DDot => r"\ddot{",
                    Slashed => r"\slashed{",
                    Cancel => r"\cancel{",
                    Overline => r"\overline{",
                    Underline => r"\underline{",
                },
                "}",
            ),
            _ => {
                let typst = mode.is_typst();
                (
                    match self {
                        Hat => "hat(",
                        Tilde => "tilde(",
                        Bar if typst => "macron(",
                        Bar => "bar(",
                        Vec if typst => "arrow(",
                        Vec => "vec(",
                        Dot => "dot(",
                        DDot if typst => "dot.double(",
                        DDot => "ddot(",
                        Slashed if typst => return ("cancel(", ", angle: #25deg, length: #100%)"),
                        Slashed => "slashed(",
                        Cancel => "cancel(",
                        Overline => "overline(",
                        Underline => "underline(",
                    },
                    ")",
                )
            }
        }
    }
}

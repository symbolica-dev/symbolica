//! Lettering for identifiers and deterministic names for numeric indices.
use super::*;

/// Lettering for a literal identifier. Combine styles with `|`, in any order.
///
/// Choose at most one family (calligraphic, blackboard or fraktur) and one
/// shape (upright or italic). Conflicts are errors at template validation.
/// A special family takes priority over shape. Bold is available for ordinary,
/// calligraphic and fraktur letters. Blackboard letters retain their usual weight.
/// Plain text and MathML leave characters without a matching Unicode glyph unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MathStyle(u8);

#[allow(non_upper_case_globals)]
impl MathStyle {
    pub const Upright: Self = Self(1);
    pub const Italic: Self = Self(2);
    pub const Bold: Self = Self(4);
    pub const Calligraphic: Self = Self(8);
    pub const Blackboard: Self = Self(16);
    pub const Fraktur: Self = Self(32);

    fn has(self, style: Self) -> bool {
        self.0 & style.0 != 0
    }

    pub(super) fn check(self) -> Result<(), &'static str> {
        if self.has(Self::Italic) && self.has(Self::Upright) {
            return Err("conflicting styles: choose either upright or italic");
        }
        let families = Self::Calligraphic | Self::Blackboard | Self::Fraktur;
        if (self.0 & families.0).count_ones() > 1 {
            return Err("conflicting styles: choose one of calligraphic, blackboard or fraktur");
        }
        Ok(())
    }

    pub(super) fn lettering(self) -> Lettering {
        use Lettering::*;
        let bold = self.has(Self::Bold);
        if self.has(Self::Blackboard) {
            Blackboard
        } else if self.has(Self::Calligraphic) {
            if bold { BoldCalligraphic } else { Calligraphic }
        } else if self.has(Self::Fraktur) {
            if bold { BoldFraktur } else { Fraktur }
        } else {
            match (bold, self.has(Self::Italic)) {
                (false, false) => Upright,
                (false, true) => Italic,
                (true, false) => Bold,
                (true, true) => BoldItalic,
            }
        }
    }
}

impl std::ops::BitOr for MathStyle {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Lettering {
    Upright,
    Italic,
    Bold,
    BoldItalic,
    Calligraphic,
    BoldCalligraphic,
    Blackboard,
    Fraktur,
    BoldFraktur,
}

impl Lettering {
    pub(super) fn mathml_variant(self) -> &'static str {
        match self {
            Self::Upright => "normal",
            Self::Italic => "italic",
            Self::Bold => "bold",
            Self::BoldItalic => "bold-italic",
            Self::Calligraphic => "script",
            Self::BoldCalligraphic => "bold-script",
            Self::Blackboard => "double-struck",
            Self::Fraktur => "fraktur",
            Self::BoldFraktur => "bold-fraktur",
        }
    }

    // Unicode has gaps for letters already encoded in Letterlike Symbols.
    pub(super) fn unicode(self, text: &str) -> String {
        let mut result = String::new();
        self.write_unicode(text, &mut result).unwrap();
        result
    }

    pub(super) fn write_unicode(
        self,
        text: &str,
        out: &mut impl std::fmt::Write,
    ) -> std::fmt::Result {
        use Lettering::*;
        let (latin, digits, greek) = match self {
            Upright => return out.write_str(text),
            Italic => ('𝐴', None, Some('𝛢')),
            Bold => ('𝐀', Some('𝟎'), Some('𝚨')),
            BoldItalic => ('𝑨', None, Some('𝜜')),
            Calligraphic => ('𝒜', None, None),
            BoldCalligraphic => ('𝓐', None, None),
            Blackboard => ('𝔸', Some('𝟘'), None),
            Fraktur => ('𝔄', None, None),
            BoldFraktur => ('𝕬', None, None),
        };
        let shift = |base: char, c: char, start: char, offset: u32| {
            char::from_u32(base as u32 + offset + c as u32 - start as u32).unwrap()
        };
        text.chars()
            .map(|c| match (self, c) {
                (Italic, 'h') => 'ℎ',
                (Calligraphic, 'B') => 'ℬ',
                (Calligraphic, 'E') => 'ℰ',
                (Calligraphic, 'F') => 'ℱ',
                (Calligraphic, 'H') => 'ℋ',
                (Calligraphic, 'I') => 'ℐ',
                (Calligraphic, 'L') => 'ℒ',
                (Calligraphic, 'M') => 'ℳ',
                (Calligraphic, 'R') => 'ℛ',
                (Calligraphic, 'e') => 'ℯ',
                (Calligraphic, 'g') => 'ℊ',
                (Calligraphic, 'o') => 'ℴ',
                (Blackboard, 'C') => 'ℂ',
                (Blackboard, 'H') => 'ℍ',
                (Blackboard, 'N') => 'ℕ',
                (Blackboard, 'P') => 'ℙ',
                (Blackboard, 'Q') => 'ℚ',
                (Blackboard, 'R') => 'ℝ',
                (Blackboard, 'Z') => 'ℤ',
                (Fraktur, 'C') => 'ℭ',
                (Fraktur, 'H') => 'ℌ',
                (Fraktur, 'I') => 'ℑ',
                (Fraktur, 'R') => 'ℜ',
                (Fraktur, 'Z') => 'ℨ',
                (_, 'A'..='Z') => shift(latin, c, 'A', 0),
                (_, 'a'..='z') => shift(latin, c, 'a', 26),
                (_, '0'..='9') => digits.map_or(c, |base| shift(base, c, '0', 0)),
                (_, 'Α'..='Ρ' | 'Σ'..='Ω') => greek.map_or(c, |base| shift(base, c, 'Α', 0)),
                (_, 'α'..='ω') => greek.map_or(c, |base| shift(base, c, 'α', 26)),
                _ => c,
            })
            .try_for_each(|c| out.write_char(c))
    }

    pub(super) fn delimiters(self, latex: bool) -> (&'static str, &'static str) {
        use Lettering::*;
        if latex {
            match self {
                BoldCalligraphic => ("\\boldsymbol{\\mathcal{", "}}"),
                BoldFraktur => ("\\boldsymbol{\\mathfrak{", "}}"),
                Upright => ("\\mathrm{", "}"),
                Italic => ("\\mathit{", "}"),
                Bold => ("\\mathbf{", "}"),
                BoldItalic => ("\\boldsymbol{", "}"),
                Calligraphic => ("\\mathcal{", "}"),
                Blackboard => ("\\mathbb{", "}"),
                Fraktur => ("\\mathfrak{", "}"),
            }
        } else {
            match self {
                Upright => ("upright(", ")"),
                Italic => ("italic(", ")"),
                Bold => ("bold(upright(", "))"),
                BoldItalic => ("bold(italic(", "))"),
                Calligraphic => ("cal(", ")"),
                BoldCalligraphic => ("bold(cal(", "))"),
                Blackboard => ("bb(", ")"),
                Fraktur => ("frak(", ")"),
                BoldFraktur => ("bold(frak(", "))"),
            }
        }
    }
}

// LaTeX has no distinct command for the Greek letters that look Latin.
pub(super) fn greek_latex(c: char) -> Option<&'static str> {
    Some(match c {
        'α' => "\\alpha",
        'β' => "\\beta",
        'γ' => "\\gamma",
        'δ' => "\\delta",
        'ε' => "\\epsilon",
        'ζ' => "\\zeta",
        'η' => "\\eta",
        'θ' => "\\theta",
        'ι' => "\\iota",
        'κ' => "\\kappa",
        'λ' => "\\lambda",
        'μ' => "\\mu",
        'ν' => "\\nu",
        'ξ' => "\\xi",
        'ο' => "{o}",
        'π' => "\\pi",
        'ρ' => "\\rho",
        'ς' => "\\varsigma",
        'σ' => "\\sigma",
        'τ' => "\\tau",
        'υ' => "\\upsilon",
        'φ' => "\\phi",
        'χ' => "\\chi",
        'ψ' => "\\psi",
        'ω' => "\\omega",
        'Α' => "A",
        'Β' => "B",
        'Γ' => "\\Gamma",
        'Δ' => "\\Delta",
        'Ε' => "E",
        'Ζ' => "Z",
        'Η' => "H",
        'Θ' => "\\Theta",
        'Ι' => "I",
        'Κ' => "K",
        'Λ' => "\\Lambda",
        'Μ' => "M",
        'Ν' => "N",
        'Ξ' => "\\Xi",
        'Ο' => "O",
        'Π' => "\\Pi",
        'Ρ' => "P",
        'Σ' => "\\Sigma",
        'Τ' => "T",
        'Υ' => "\\Upsilon",
        'Φ' => "\\Phi",
        'Χ' => "X",
        'Ψ' => "\\Psi",
        'Ω' => "\\Omega",
        _ => return None,
    })
}

pub(super) fn nonnegative_integer(atom: AtomView<'_>) -> Option<u64> {
    let AtomView::Num(n) = atom else { return None };
    let CoefficientView::Natural(i, 1, 0, 1) = n.get_coeff_view() else {
        return None;
    };
    u64::try_from(i).ok()
}

/// Zero-based names run from i through h, then ii, ij, and so on.
pub(super) fn index_name(atom: AtomView<'_>) -> Option<smartstring::alias::String> {
    const LETTERS: &[u8; 26] = b"ijklmnopqrstuvwxyzabcdefgh";
    let mut i = nonnegative_integer(atom)?;
    let base = LETTERS.len() as u64;
    let mut name = smartstring::alias::String::new();
    loop {
        name.insert(0, LETTERS[(i % base) as usize] as char);
        i /= base;
        if i == 0 {
            return Some(name);
        }
        i -= 1;
    }
}

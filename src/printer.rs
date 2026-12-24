//! Format numbers, ring elements and matrices.

#[doc(hidden)]
pub mod composite;
pub mod legacy;
#[doc(hidden)]
pub mod mathml;
mod structural;
pub use mathml::number as mathml_number;
pub use structural::*;

use std::{io::IsTerminal, sync::LazyLock};

use ahash::HashMap;

/// Whether standard output was connected to a terminal when first checked.
pub static TERMINAL_OUTPUT: LazyLock<bool> = LazyLock::new(|| std::io::stdout().is_terminal());

/// The output language or mathematical notation.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[derive(Default)]
pub enum PrintMode {
    #[default]
    Symbolica,
    Latex,
    Mathematica,
    Sympy,
    Typst,
    /// MathML markup for embedding in a `<math>` element.
    MathML,
}

impl PrintMode {
    pub fn is_symbolica(&self) -> bool {
        *self == PrintMode::Symbolica
    }

    pub fn is_latex(&self) -> bool {
        *self == PrintMode::Latex
    }

    pub fn is_mathematica(&self) -> bool {
        *self == PrintMode::Mathematica
    }

    pub fn is_sympy(&self) -> bool {
        *self == PrintMode::Sympy
    }

    pub fn is_typst(&self) -> bool {
        *self == PrintMode::Typst
    }

    pub fn is_mathml(&self) -> bool {
        *self == PrintMode::MathML
    }
}

/// Controls when print output should contain color/style escape codes.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum ColorMode {
    /// Colorize only when the output target supports it.
    #[default]
    Auto,
    /// Always emit color/style escape codes.
    Always,
    /// Never emit color/style escape codes.
    Never,
}

/// Represents user-defined data that can be used as a key in [PrintUserData].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PrintUserDataKey {
    /// A small integer value.
    Integer(i64),
    /// A string value.
    String(String),
}

/// Represents user-defined data that can be attached to [PrintOptions].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrintUserData {
    /// A small integer value.
    Integer(i64),
    /// A string value.
    String(String),
    /// A list of extended symbol data.
    List(Vec<PrintUserData>),
    /// A map from extended symbol data to extended symbol data.
    Map(HashMap<PrintUserDataKey, PrintUserData>),
}

/// Choose which printer to try first for a variable or function. Returning
/// `None` lets the other printer try. If neither supplies a layout, the
/// symbol keeps its usual notation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrinterOrder {
    /// Try the callback for this output first.
    #[default]
    ScopedFirst,
    /// Try the symbol's registered callback or display template first.
    RegisteredFirst,
}

/// Settings for the original formatting methods. Use [`legacy::PrintOptions`]
/// when implementing those methods for your own ring.
#[deprecated(
    note = "use RenderOptions in Symbolica, NumberOptions for numbers, or printer::legacy::PrintOptions for legacy hooks"
)]
pub type PrintOptions = legacy::PrintOptions;

/// Initial state for the original formatting methods. Use [`legacy::PrintState`]
/// when implementing those methods for your own ring.
#[deprecated(
    note = "use PrintContext in Symbolica, NumberState for numbers, or printer::legacy::PrintState for legacy hooks"
)]
pub type PrintState = legacy::PrintState;

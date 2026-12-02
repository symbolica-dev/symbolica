//! Parsing of general expressions.
//!
//! Most users will want to use [crate::parse] to parse an atom.
//!
//! Use [Token::parse] to tokenize an expression, and
//! [Token::to_polynomial], [Token::to_rational_polynomial] or [Token::to_factorized_rational_polynomial] for accelerated parsing of polynomials written
//! in Symbolica's fast format.

use std::{borrow::Cow, fmt::Write, str::Chars, string::String, sync::Arc};

use ahash::HashMap;

use smallvec::SmallVec;
use smartstring::{LazyCompact, SmartString};

use crate::{
    atom::{Atom, DefaultNamespace, NamespacedSymbol, Symbol, SymbolAttribute, SymbolBuilder},
    coefficient::{Coefficient, ConvertToRing},
    domains::{
        Ring,
        backend::integer::from_digits_radix,
        float::{Complex, Float, Numeric},
        integer::Integer,
        rational::Rational,
    },
    license::LicenseManager,
    poly::{PolyVariable, PositiveExponent, polynomial::MultivariatePolynomial},
    printer::AnsiWrap,
    state::{RecycledAtom, State, Workspace},
};

/// Mathematica names for Symbolica's built-in mathematical symbols.
///
/// Keep this table as the single source of truth for both Mathematica parsing
/// and printing. The Symbolica names are ASCII names (including aliases for
/// built-ins whose canonical name is Unicode).
pub(crate) const MATHEMATICA_SYMBOLS: &[(&str, &str)] = &[
    ("Pi", "pi"),
    ("E", "euler_e"),
    ("Sqrt", "sqrt"),
    ("Cos", "cos"),
    ("Sin", "sin"),
    ("Tan", "tan"),
    ("Cot", "cot"),
    ("Sec", "sec"),
    ("Csc", "csc"),
    ("ArcSin", "asin"),
    ("ArcCos", "acos"),
    ("ArcTan", "atan"),
    ("ArcCot", "acot"),
    ("ArcSec", "asec"),
    ("ArcCsc", "acsc"),
    ("Sinh", "sinh"),
    ("Cosh", "cosh"),
    ("Tanh", "tanh"),
    ("Coth", "coth"),
    ("Sech", "sech"),
    ("Csch", "csch"),
    ("ArcSinh", "asinh"),
    ("ArcCosh", "acosh"),
    ("ArcTanh", "atanh"),
    ("ArcCoth", "acoth"),
    ("ArcSech", "asech"),
    ("ArcCsch", "acsch"),
    ("Exp", "exp"),
    ("Log", "log"),
    ("Gamma", "gamma"),
    ("PolyGamma", "polygamma"),
    ("PolyLog", "polylog"),
    ("Zeta", "zeta"),
    ("Erf", "erf"),
    ("BesselJ", "bessel_j"),
    ("BesselY", "bessel_y"),
    ("BesselI", "bessel_i"),
    ("BesselK", "bessel_k"),
    ("EulerGamma", "euler_gamma"),
    ("Conjugate", "conj"),
    ("Abs", "abs"),
    ("Derivative", "der"),
];

fn mathematica_to_symbolica_name(name: &str) -> Option<&'static str> {
    MATHEMATICA_SYMBOLS
        .iter()
        .find_map(|(mathematica, symbolica)| (*mathematica == name).then_some(*symbolica))
}

pub(crate) fn symbolica_to_mathematica_name(name: &str) -> Option<&'static str> {
    MATHEMATICA_SYMBOLS
        .iter()
        .find_map(|(mathematica, symbolica)| (*symbolica == name).then_some(*mathematica))
}

/// The current parsing state.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ParseState {
    Identifier,
    Number,
    RationalPolynomial,
    Any,
}

/// An operator in the expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Operator {
    /// Multiplication.
    Mul,
    /// Addition.
    Add,
    /// Exponentiation.
    Pow,
    /// The comma separating function arguments.
    Argument, // comma
    /// Unary negation.
    Neg, // left side should be tagged as 'finished'
    /// Unary reciprocal, used to represent division during parsing.
    Inv, // left side should be tagged as 'finished', for internal use
}

/// The mode in which to parse the expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum ParseMode {
    #[default]
    /// Symbolica expression syntax, with parentheses for function arguments.
    Symbolica,
    /// Supported Mathematica expression syntax, with square brackets for function arguments.
    Mathematica,
}

/// Settings for parsing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParseSettings {
    pub(crate) mode: ParseMode,
    /// Convert completed terms to atoms during parsing, to save memory
    pub(crate) convert_mul_to_atom: bool,
    pub(crate) distribute_neg: bool,
}

impl ParseMode {
    /// Return whether this is Mathematica parsing mode.
    pub fn is_mathematica(&self) -> bool {
        *self == ParseMode::Mathematica
    }

    /// Return whether this is Symbolica parsing mode.
    pub fn is_symbolica(&self) -> bool {
        *self == ParseMode::Symbolica
    }
}

impl ParseSettings {
    /// Create default Symbolica parsing settings, converting completed products
    /// to expressions during parsing.
    pub const fn symbolica() -> Self {
        ParseSettings {
            mode: ParseMode::Symbolica,
            convert_mul_to_atom: true,
            distribute_neg: false,
        }
    }

    /// Create Mathematica parsing settings, converting completed products
    /// to expressions during parsing.
    pub const fn mathematica() -> Self {
        ParseSettings {
            mode: ParseMode::Mathematica,
            convert_mul_to_atom: true,
            distribute_neg: false,
        }
    }

    /// Create settings for direct polynomial parsing: retain product tokens
    /// and distribute leading negative signs.
    pub const fn polynomial() -> Self {
        ParseSettings {
            mode: ParseMode::Symbolica,
            convert_mul_to_atom: false,
            distribute_neg: true,
        }
    }

    /// Set the parser mode.
    pub fn mode(mut self, mode: ParseMode) -> Self {
        self.mode = mode;
        self
    }

    /// Enable or disable converting completed multiplications to atoms during parsing.
    pub fn convert_mul_to_atom(mut self, convert_mul_to_atom: bool) -> Self {
        self.convert_mul_to_atom = convert_mul_to_atom;
        self
    }

    /// Enable or disable distributing a leading negative sign.
    pub fn distribute_neg(mut self, distribute_neg: bool) -> Self {
        self.distribute_neg = distribute_neg;
        self
    }
}

impl Default for ParseSettings {
    fn default() -> Self {
        ParseSettings {
            mode: ParseMode::Symbolica,
            convert_mul_to_atom: true,
            distribute_neg: false,
        }
    }
}

impl std::fmt::Display for Operator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Operator::Mul => f.write_char('*'),
            Operator::Add => f.write_char('+'),
            Operator::Pow => f.write_char('^'),
            Operator::Argument => f.write_char(','),
            Operator::Neg => f.write_char('-'),
            Operator::Inv => f.write_char('/'),
        }
    }
}

impl Operator {
    #[inline]
    /// Return the operator's parsing arity: one for negation and reciprocal,
    /// two for the other operators.
    pub const fn get_arity(&self) -> usize {
        match self {
            Operator::Neg | Operator::Inv => 1,
            _ => 2,
        }
    }

    #[inline]
    /// Return the precedence level; higher values bind more tightly.
    pub const fn get_precedence(&self) -> u8 {
        match self {
            Operator::Mul => 8,
            Operator::Add => 7,
            Operator::Pow => 11,
            Operator::Argument => 6,
            Operator::Neg => 10,
            Operator::Inv => 9,
        }
    }

    #[inline]
    /// Return whether the parser may attach a same-precedence operator on
    /// the left. Exponentiation is excluded to retain right grouping.
    pub const fn left_associative(&self) -> bool {
        match self {
            Operator::Mul => true,
            Operator::Add => true,
            Operator::Pow => false,
            Operator::Argument => true,
            Operator::Neg => true,
            Operator::Inv => true,
        }
    }

    #[inline]
    /// Return whether the parser may attach a same-precedence operator on the right.
    pub const fn right_associative(&self) -> bool {
        match self {
            Operator::Mul => true,
            Operator::Add => true,
            Operator::Pow => true,
            Operator::Argument => true,
            Operator::Neg => true,
            Operator::Inv => true,
        }
    }
}

/// The position in a string, used for error messages.
pub struct Position {
    /// The line component of the source position.
    pub line_number: usize,
    /// The character-position component of the source position.
    pub char_pos: usize,
}

/// A token in a string.
///
/// From tokens, fast methods are available to parse
/// an expression or a polynomial.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Token {
    /// A numeric literal and a flag indicating an imaginary-unit suffix.
    Number(SmartString<LazyCompact>, bool),
    /// A special numeric literal identified by its character, such as infinity.
    SpecialNumber(char),
    /// A symbol name.
    ID(SmartString<LazyCompact>),
    /// A rational-polynomial coefficient in bracket notation.
    RationalPolynomial(SmartString<LazyCompact>),
    /// An operator and its operands. The first two flags indicate whether
    /// operands may still be attached on the left and right.
    Op(bool, bool, Operator, Vec<Token>),
    /// A function with its head as the first token, followed by its arguments.
    /// The flags indicate an unfinished argument list and square-bracket syntax.
    Fn(bool, bool, Vec<Token>),
    /// A completed product already converted to an expression to save parsing memory.
    ParsedMul(Box<RecycledAtom>), // a partially parsed and converted expression
    /// The start-of-input sentinel.
    Start,
    /// An opening parenthesis.
    OpenParenthesis,
    /// A closing parenthesis.
    CloseParenthesis,
    /// A closing square bracket.
    CloseBracket,
    /// The end-of-input sentinel.
    EOF,
}

impl Token {
    const OPS: [char; 11] = ['\0', '^', '+', '*', '-', '(', ')', '/', ',', '[', ']'];
    const WHITESPACE: [char; 5] = [' ', '\t', '\n', '\r', '\\'];
    const WHITESPACE_MATHEMATICA: [char; 4] = [' ', '\t', '\n', '\r'];
    const FORBIDDEN: [char; 12] = [';', '&', '!', '%', '.', '"', '¿', '⧞', '∞', '{', '}', '`'];
}

impl std::fmt::Display for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Token::Number(n, is_imag) => {
                if *is_imag {
                    f.write_str(n)?;
                    f.write_char('𝑖')
                } else {
                    f.write_str(n)
                }
            }
            Token::SpecialNumber(c) => f.write_char(*c),
            Token::ID(v) => f.write_str(v),
            Token::RationalPolynomial(v) => {
                f.write_char('[')?;
                f.write_str(v)?;
                f.write_char(']')
            }
            Token::Op(_, _, o, m) => {
                let mut first = true;
                f.write_char('(')?;

                for mm in m {
                    if !first {
                        match o {
                            Operator::Mul => f.write_char('*')?,
                            Operator::Add => f.write_char('+')?,
                            Operator::Pow => f.write_char('^')?,
                            Operator::Argument => f.write_char(',')?,
                            Operator::Neg => f.write_char('-')?,
                            Operator::Inv => f.write_str("1/")?,
                        }
                    } else if *o == Operator::Neg {
                        f.write_char('-')?;
                    } else if *o == Operator::Inv {
                        f.write_str("1/")?;
                    }
                    first = false;

                    mm.fmt(f)?;
                }
                f.write_char(')')
            }
            Token::Fn(_, _, args) => {
                let mut first = true;

                match &args[0] {
                    Token::ID(s) => f.write_str(s)?,
                    _ => unreachable!(),
                };

                f.write_char('(')?;
                for aa in args.iter().skip(1) {
                    if !first {
                        f.write_char(',')?;
                    }
                    first = false;

                    aa.fmt(f)?;
                }
                f.write_char(')')
            }
            Token::Start => f.write_str("START"),
            Token::OpenParenthesis => f.write_char('('),
            Token::CloseParenthesis => f.write_char(')'),
            Token::CloseBracket => f.write_char(']'),
            Token::EOF => f.write_str("EOF"),
            Token::ParsedMul(a) => write!(f, "Atom({})", a),
        }
    }
}

impl Token {
    /// Check the validity of a symbol name.
    pub fn check_symbol_name(symbol: &str) -> Result<(), String> {
        if !symbol.starts_with('"') && symbol.contains(':') {
            return Err(format!("Symbol name {} cannot contain ':'", symbol));
        }

        Token::check_symbol_namespace(symbol)
    }

    /// Check the validity of a symbol namespace.
    pub fn check_symbol_namespace(symbol: &str) -> Result<(), String> {
        if symbol.is_empty() {
            return Err("Empty symbol namespace".to_string());
        }

        if symbol.starts_with(|c: char| c.is_numeric()) {
            return Err(format!("Symbol namespace '{symbol}' starts with a number"));
        }

        if symbol.starts_with('"') && symbol.ends_with('"') {
            let mut escaped = false;
            for (i, c) in symbol.chars().enumerate().skip(1).take(symbol.len() - 2) {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    return Err(format!(
                        "Invalid character '\"' at position {} in symbol namespace '{symbol}'",
                        i
                    ));
                }
            }

            return Ok(());
        }

        for c in symbol.chars() {
            if Token::OPS.contains(&c)
                || Token::WHITESPACE.contains(&c)
                || Token::FORBIDDEN.contains(&c)
            {
                return Err(format!(
                    "Invalid character '{c}' in symbol namespace '{symbol}'"
                ));
            }
        }

        Ok(())
    }

    /// Return if the token does not require any further arguments.
    fn is_normal(&self) -> bool {
        match self {
            Token::Number(_, _) => true,
            Token::SpecialNumber(_) => true,
            Token::ID(_) => true,
            Token::RationalPolynomial(_) => true,
            Token::Op(more_left, more_right, _, _) => !more_left && !more_right,
            Token::Fn(more_right, _, _) => !more_right,
            _ => false,
        }
    }

    /// Get the precedence of the token.
    #[inline]
    const fn get_precedence(&self) -> u8 {
        match self {
            Token::Number(_, _) => 11,
            Token::SpecialNumber(_) => 11,
            Token::ID(_) => 11,
            Token::ParsedMul(_) => Operator::Mul.get_precedence(),
            Token::RationalPolynomial(_) => 11,
            Token::Op(_, _, o, _) => o.get_precedence(),
            Token::Fn(_, _, _)
            | Token::OpenParenthesis
            | Token::CloseParenthesis
            | Token::CloseBracket => 5,
            Token::Start | Token::EOF => 4,
        }
    }

    /// Add `other` to the left side of `self`, where `self` is a binary operation.
    #[inline]
    fn add_left(&mut self, other: Token) -> Result<(), String> {
        if let Token::Op(ml, _, o1, args) = self {
            debug_assert!(*ml);
            *ml = false;

            if let Token::Op(ml, mr, o2, mut args2) = other {
                debug_assert!(!ml && !mr);
                if *o1 == o2 && o2.left_associative() {
                    // add from the left by swapping and then extending from the right
                    std::mem::swap(args, &mut args2);
                    args.append(&mut args2);
                } else {
                    args.insert(0, Token::Op(false, false, o2, args2));
                }
            } else {
                args.insert(0, other);
            }
            Ok(())
        } else {
            Err(format!(
                "operator expected, but found '{self}'. Are parentheses unbalanced?"
            ))
        }
    }

    fn distribute_neg(&mut self, distribute_neg: bool) {
        match self {
            Token::Op(_, _, Operator::Neg, args) => {
                debug_assert!(args.len() == 1);
                *self = args.pop().unwrap();
            }
            Token::Op(_, _, Operator::Mul, args) => {
                if distribute_neg {
                    args[0].distribute_neg(distribute_neg);
                } else if let Token::Number(n, _) = &mut args[0] {
                    if n.starts_with('-') {
                        n.remove(0);
                    } else {
                        n.insert(0, '-');
                    }
                } else {
                    args.push(Token::Number("-1".into(), false));
                }
            }
            Token::Op(_, _, Operator::Add, args) => {
                if distribute_neg {
                    for a in args {
                        a.distribute_neg(true);
                    }
                } else {
                    let t = std::mem::replace(self, Token::EOF);
                    *self = Token::Op(false, false, Operator::Neg, vec![t]);
                }
            }
            Token::Number(n, _) => {
                if n.starts_with('-') {
                    n.remove(0);
                } else {
                    n.insert(0, '-');
                }
            }
            _ => {
                let t = std::mem::replace(self, Token::EOF);
                *self = Token::Op(false, false, Operator::Neg, vec![t]);
            }
        }
    }

    /// Add `other` to right side of `self`, where `self` is a binary operation.
    #[inline]
    fn add_right(&mut self, mut other: Token, distribute_neg: bool) -> Result<(), String> {
        if let Token::Op(_, mr, o1, args) = self {
            debug_assert!(*mr);
            *mr = false;

            if *o1 == Operator::Neg {
                if let Token::Number(n, _) = &mut other {
                    if n.starts_with('-') {
                        n.remove(0);
                    } else {
                        n.insert(0, '-');
                    }
                } else {
                    other.distribute_neg(distribute_neg);
                }
                *self = other;
                return Ok(());
            }

            if let Token::Op(ml, mr, o2, mut args2) = other {
                debug_assert!(!ml && !mr);
                if *o1 == o2 && o2.right_associative() {
                    if o2 == Operator::Neg || o2 == Operator::Inv {
                        // twice unary minus or inv cancels out
                        debug_assert!(args2.len() == 1);
                        *self = args2.pop().unwrap();
                    } else {
                        args.append(&mut args2)
                    }
                } else {
                    args.push(Token::Op(false, false, o2, args2));
                }
            } else {
                args.push(other);
            }

            Ok(())
        } else if let Token::Number(n, _) = other {
            Err(format!("operator expected between '{self}' and '{n}'"))
        } else if let Token::OpenParenthesis = self {
            // reached EOF
            Err("parenthesis not closed".to_string())
        } else if let Token::Fn(_, _, a) = self {
            Err(format!(
                "missing closing parenthesis for function '{}'",
                a[0]
            ))
        } else {
            Err(format!(
                "operator expected, but found '{self}'. Are parentheses unbalanced?"
            ))
        }
    }

    /// Parse the token into an atom.
    pub fn to_atom<T>(
        &self,
        namespace: &DefaultNamespace<T>,
        name_map: &mut HashMap<SmartString<LazyCompact>, Symbol>,
        workspace: &Workspace,
    ) -> Result<Atom, String> {
        let mut atom = workspace.new_atom();

        {
            let mut state = State::get_global_state().write().unwrap();
            // do not normalize to prevent potential deadlocks
            self.to_atom_with_output_no_norm(
                namespace, name_map, &mut state, workspace, &mut atom,
            )?;
        }

        let mut out = Atom::new();
        atom.as_view().normalize(workspace, &mut out);

        Ok(out)
    }

    /// Parse a symbol with potential attributes and tags. Existing symbols may
    /// have additional properties, but must have all specified attributes and tags.
    pub(crate) fn parse_symbol<T>(
        x: &str,
        namespace: &DefaultNamespace<T>,
        name_map: &mut HashMap<SmartString<LazyCompact>, Symbol>,
        state: &mut State,
    ) -> Result<Symbol, String> {
        if let Some(s) = name_map.get(x) {
            return Ok(*s);
        }

        let s = if let Some((namespace, attr)) = x.split_once("::{") {
            if let Some((attrs, symbol)) = attr.split_once("}::") {
                let mut attributes = vec![];
                let mut tags = vec![];
                for x in attrs.split(',') {
                    match x {
                        "" => {}
                        "linear" => attributes.push(SymbolAttribute::Linear),
                        "flat" => attributes.push(SymbolAttribute::Flat),
                        "symmetric" => attributes.push(SymbolAttribute::Symmetric),
                        "antisymmetric" => attributes.push(SymbolAttribute::Antisymmetric),
                        "cyclesymmetric" => attributes.push(SymbolAttribute::Cyclesymmetric),
                        "scalar" => attributes.push(SymbolAttribute::Scalar),
                        "real" => attributes.push(SymbolAttribute::Real),
                        "integer" => attributes.push(SymbolAttribute::Integer),
                        "positive" => attributes.push(SymbolAttribute::Positive),
                        x => {
                            if x.contains("::") {
                                tags.push(x.to_string());
                            } else {
                                Err(format!(
                                    "Unknown attribute or tag: {x}. Tags must contain a namespace"
                                ))?;
                            }
                        }
                    }
                }

                let symbol_whole = format!("{}::{}", namespace, symbol);

                // Parsed references do not carry aliases, callbacks, or user data.
                // Reuse a compatible definition rather than redefining it.
                if let Some(existing) = state.fetch_symbol(&symbol_whole)
                    && attributes.iter().all(|attr| {
                        existing
                            .get_attributes_tuple()
                            .contains(&(attr.clone(), true))
                    })
                    && tags.iter().all(|tag| existing.has_tag(tag))
                {
                    Ok(existing)
                } else {
                    SymbolBuilder::new(NamespacedSymbol::parse(&symbol_whole))
                        .with_attributes(attributes)
                        .with_tags(tags)
                        .build_with_state(state)
                        .map_err(|e| e.to_string())
                }
            } else {
                Err(format!("Malformatted attribute section in {}", x))
            }
        } else if state.is_builtin_name(x) {
            SymbolBuilder::new(NamespacedSymbol {
                symbol: format!("symbolica::{x}").into(),
                namespace: "symbolica".into(),
                file: namespace.file.clone(),
                line: namespace.line,
            })
            .build_with_state(state)
            .map_err(|e| e.to_string())
        } else {
            SymbolBuilder::new(namespace.attach_namespace_no_builtin(x))
                .build_with_state(state)
                .map_err(|e| e.to_string())
        }?;

        // store the name in a map to prevent string allocation when the default namespace
        // gets added to the symbol
        name_map.insert(x.into(), s);
        Ok(s)
    }

    /// Parse the token into the atom `out`.
    fn to_atom_with_output_no_norm<T>(
        &self,
        namespace: &DefaultNamespace<T>,
        name_map: &mut HashMap<SmartString<LazyCompact>, Symbol>,
        state: &mut State,
        workspace: &Workspace,
        out: &mut Atom,
    ) -> Result<(), String> {
        match self {
            Token::SpecialNumber(c) => match c {
                '¿' => {
                    out.to_num(Coefficient::Indeterminate);
                }
                '⧞' => {
                    out.to_num(Coefficient::Infinity(None));
                }
                '∞' => {
                    out.to_num(Coefficient::Infinity(Some(Rational::one().into())));
                }
                _ => unreachable!(),
            },
            Token::Number(n, is_imag) => match n.parse::<Integer>() {
                Ok(x) => {
                    if *is_imag {
                        out.to_num(Complex::new(Rational::zero(), x.into()));
                    } else {
                        out.to_num(x);
                    }
                }
                Err(_) => match Float::parse(n, None) {
                    Ok(f) => {
                        // derive precision from string length, should be overestimate
                        if *is_imag {
                            out.to_num(Complex::new(f.zero(), f));
                        } else {
                            out.to_num(Coefficient::Float(f.into()));
                        }
                    }
                    Err(e) => Err(format!("Error parsing number: {e}"))?,
                },
            },
            Token::ID(x) => {
                out.to_var(Self::parse_symbol(x, namespace, name_map, state)?);
            }
            Token::Op(_, _, op, args) => match op {
                Operator::Mul => {
                    let mul = out.to_mul();

                    let mut atom = workspace.new_atom();
                    for a in args {
                        a.to_atom_with_output_no_norm(
                            namespace, name_map, state, workspace, &mut atom,
                        )?;
                        mul.extend(atom.as_view());
                    }
                }
                Operator::Add => {
                    let add = out.to_add();

                    let mut atom = workspace.new_atom();
                    for a in args {
                        a.to_atom_with_output_no_norm(
                            namespace, name_map, state, workspace, &mut atom,
                        )?;
                        add.extend(atom.as_view());
                    }
                }
                Operator::Pow => {
                    // pow is right associative
                    args.last()
                        .unwrap()
                        .to_atom_with_output_no_norm(namespace, name_map, state, workspace, out)?;
                    for a in args.iter().rev().skip(1) {
                        let mut cur_base = workspace.new_atom();
                        a.to_atom_with_output_no_norm(
                            namespace,
                            name_map,
                            state,
                            workspace,
                            &mut cur_base,
                        )?;

                        let mut pow_h = workspace.new_atom();
                        pow_h.to_pow(cur_base.as_view(), out.as_view());
                        out.set_from_view(&pow_h.as_view());
                    }
                }
                Operator::Argument => return Err("Unexpected argument operator".into()),
                Operator::Neg => {
                    debug_assert!(args.len() == 1);

                    let mut base = workspace.new_atom();
                    args[0].to_atom_with_output_no_norm(
                        namespace, name_map, state, workspace, &mut base,
                    )?;

                    let num = workspace.new_num(-1);

                    let mul = out.to_mul();
                    mul.extend(base.as_view());
                    mul.extend(num.as_view());
                }
                Operator::Inv => {
                    debug_assert!(args.len() == 1);

                    let mut base = workspace.new_atom();
                    args[0].to_atom_with_output_no_norm(
                        namespace, name_map, state, workspace, &mut base,
                    )?;

                    let num = workspace.new_num(-1);

                    out.to_pow(base.as_view(), num.as_view());
                }
            },
            Token::Fn(_, _, args) => {
                let name = match &args[0] {
                    Token::ID(s) => s,
                    _ => unreachable!(),
                };

                let fun = out.to_fun(Self::parse_symbol(name, namespace, name_map, state)?);
                let mut atom = workspace.new_atom();
                for a in args.iter().skip(1) {
                    a.to_atom_with_output_no_norm(
                        namespace, name_map, state, workspace, &mut atom,
                    )?;
                    fun.add_arg(atom.as_view());
                }
            }
            Token::RationalPolynomial(_) => Err(format!(
                "Optimized rational polynomial input cannot be parsed yet as atom: {self}"
            ))?,
            Token::ParsedMul(a) => {
                out.set_from_view(&a.as_view());
            }
            x => return Err(format!("Unexpected token {x}")),
        }

        Ok(())
    }

    /// Parse the token into the atom `out` with pre-defined variables
    pub fn to_atom_with_output_and_var_map(
        &self,
        workspace: &Workspace,
        var_map: &Arc<Vec<PolyVariable>>,
        var_name_map: &[SmartString<LazyCompact>],
        out: &mut Atom,
    ) -> Result<(), String> {
        match self {
            Token::Number(n, is_imag) => match n.parse::<Integer>() {
                Ok(x) => {
                    if *is_imag {
                        out.to_num(Complex::new(Rational::zero(), x.into()));
                    } else {
                        out.to_num(x);
                    }
                }
                Err(_) => match Float::parse(n, None) {
                    Ok(f) => {
                        // derive precision from string length, should be overestimate
                        if *is_imag {
                            out.to_num(Complex::new(f.zero(), f));
                        } else {
                            out.to_num(Coefficient::Float(f.into()));
                        }
                    }
                    Err(e) => Err(format!("Error parsing number: {e}"))?,
                },
            },
            Token::ID(name) => {
                let index = var_name_map
                    .iter()
                    .position(|x| x == name)
                    .ok_or_else(|| format!("Undefined variable {name}"))?;
                if let PolyVariable::Symbol(id) = var_map[index] {
                    out.to_var(id);
                } else {
                    Err(format!("Undefined variable {name}"))?;
                }
            }
            Token::Op(_, _, op, args) => match op {
                Operator::Mul => {
                    let mut mul_h = workspace.new_atom();
                    let mul = mul_h.to_mul();

                    let mut atom = workspace.new_atom();
                    for a in args {
                        a.to_atom_with_output_and_var_map(
                            workspace,
                            var_map,
                            var_name_map,
                            &mut atom,
                        )?;
                        mul.extend(atom.as_view());
                    }

                    mul_h.as_view().normalize(workspace, out);
                }
                Operator::Add => {
                    let mut add_h = workspace.new_atom();
                    let add = add_h.to_add();

                    let mut atom = workspace.new_atom();
                    for a in args {
                        a.to_atom_with_output_and_var_map(
                            workspace,
                            var_map,
                            var_name_map,
                            &mut atom,
                        )?;
                        add.extend(atom.as_view());
                    }

                    add_h.as_view().normalize(workspace, out);
                }
                Operator::Pow => {
                    let mut base = workspace.new_atom();
                    args[0].to_atom_with_output_and_var_map(
                        workspace,
                        var_map,
                        var_name_map,
                        &mut base,
                    )?;

                    let mut exp = workspace.new_atom();
                    args[1].to_atom_with_output_and_var_map(
                        workspace,
                        var_map,
                        var_name_map,
                        &mut exp,
                    )?;

                    let mut pow_h = workspace.new_atom();
                    pow_h.to_pow(base.as_view(), exp.as_view());
                    pow_h.as_view().normalize(workspace, out);
                }
                Operator::Argument => return Err("Unexpected argument operator".into()),
                Operator::Neg => {
                    debug_assert!(args.len() == 1);

                    let mut base = workspace.new_atom();
                    args[0].to_atom_with_output_and_var_map(
                        workspace,
                        var_map,
                        var_name_map,
                        &mut base,
                    )?;

                    let num = workspace.new_num(-1);

                    let mut mul_h = workspace.new_atom();
                    let mul = mul_h.to_mul();
                    mul.extend(base.as_view());
                    mul.extend(num.as_view());
                    mul_h.as_view().normalize(workspace, out);
                }
                Operator::Inv => {
                    debug_assert!(args.len() == 1);

                    let mut base = workspace.new_atom();
                    args[0].to_atom_with_output_and_var_map(
                        workspace,
                        var_map,
                        var_name_map,
                        &mut base,
                    )?;

                    let num = workspace.new_num(-1);

                    let mut pow_h = workspace.new_atom();
                    pow_h.to_pow(base.as_view(), num.as_view());
                    pow_h.as_view().normalize(workspace, out);
                }
            },
            Token::Fn(_, _, args) => {
                let name = match &args[0] {
                    Token::ID(s) => s,
                    _ => unreachable!(),
                };

                let index = var_name_map
                    .iter()
                    .position(|x| x == name)
                    .ok_or_else(|| format!("Undefined variable {name}"))?;
                if let PolyVariable::Symbol(id) = var_map[index] {
                    let mut fun_h = workspace.new_atom();
                    let fun = fun_h.to_fun(id);
                    let mut atom = workspace.new_atom();
                    for a in args.iter().skip(1) {
                        a.to_atom_with_output_and_var_map(
                            workspace,
                            var_map,
                            var_name_map,
                            &mut atom,
                        )?;
                        fun.add_arg(atom.as_view());
                    }

                    fun_h.as_view().normalize(workspace, out);
                } else {
                    Err(format!("Undefined variable {name}"))?;
                }
            }
            x => return Err(format!("Unexpected token {x}")),
        }

        Ok(())
    }

    /// Map Mathematica `FullForm` symbols to internal functions and operators.
    /// The first argument is the function name.
    fn map_mathematica_full_form_symbols(args: &mut Vec<Token>) -> Result<Option<Self>, String> {
        if let Some(Token::ID(name)) = args.first() {
            match name.as_str() {
                "Power" => {
                    let mut args = std::mem::take(args);
                    args.remove(0);
                    Ok(Some(Token::Op(false, false, Operator::Pow, args)))
                }
                "Times" => {
                    let mut args = std::mem::take(args);
                    args.remove(0);
                    Ok(Some(Token::Op(false, false, Operator::Mul, args)))
                }
                "Plus" => {
                    let mut args = std::mem::take(args);
                    args.remove(0);
                    Ok(Some(Token::Op(false, false, Operator::Add, args)))
                }
                "Rational" => {
                    if args.len() != 3 {
                        return Err("Rational takes exactly two arguments".into());
                    }
                    let num = std::mem::replace(&mut args[1], Token::EOF);
                    let den = std::mem::replace(&mut args[2], Token::EOF);
                    Ok(Some(Token::Op(
                        false,
                        false,
                        Operator::Mul,
                        vec![num, Token::Op(false, false, Operator::Inv, vec![den])],
                    )))
                }
                "Complex" => {
                    if args.len() != 3 {
                        return Err("Complex takes exactly two arguments".into());
                    }
                    let real = std::mem::replace(&mut args[1], Token::EOF);
                    let imag = std::mem::replace(&mut args[2], Token::EOF);

                    Ok(Some(Token::Op(
                        false,
                        false,
                        Operator::Add,
                        vec![
                            real,
                            Token::Op(
                                false,
                                false,
                                Operator::Mul,
                                vec![imag, Token::Number("1".into(), true)],
                            ),
                        ],
                    )))
                }
                "DirectedInfinity" => {
                    if args.len() == 1 {
                        Ok(Some(Token::SpecialNumber('⧞')))
                    } else if args.len() == 2 {
                        let arg = std::mem::replace(&mut args[1], Token::EOF);
                        Ok(Some(Token::Op(
                            false,
                            false,
                            Operator::Mul,
                            vec![arg, Token::SpecialNumber('∞')],
                        )))
                    } else {
                        Err("DirectedInfinity takes at most one argument".into())
                    }
                }
                "Derivative" | "der" => {
                    // strip separator: Derivative[1, 0][f][x,y] => der(1,0,f,x,y)
                    args[0] = Token::ID("der".into());
                    let sep = Token::ID(Symbol::SEP_STR.into());
                    args.retain(|x| *x != sep);
                    Ok(None)
                }
                "Pattern" => {
                    if args.len() == 3
                        && let Some(Token::ID(_)) = args.get(1)
                        && let Some(Token::Fn(_, _, wildcard_type)) = args.get(2)
                        && wildcard_type.len() == 1
                        && let Some(Token::ID(wt)) = wildcard_type.first()
                    {
                        let level;
                        match wt.as_str() {
                            "Blank" => {
                                level = 1;
                            }
                            "BlankSequence" => {
                                level = 2;
                            }
                            "BlankNullSequence" => {
                                level = 3;
                            }
                            _ => {
                                return Ok(None);
                            }
                        }

                        let mut args = std::mem::take(args);
                        let mut t = args.swap_remove(1);
                        if let Token::ID(symbol) = &mut t {
                            for _ in 0..level {
                                symbol.push('_');
                            }
                        } else {
                            unreachable!();
                        }

                        Ok(Some(t))
                    } else {
                        Ok(None)
                    }
                }
                "SetAccuracy" => {
                    if args.len() == 3
                        && let Some(Token::Number(s, false)) = args.get(1)
                        && s == "0"
                        && let Some(Token::Number(prec, false)) = args.get(2)
                    {
                        // precision on 0 is treated as accuracy
                        Ok(Some(Token::Number(SmartString::from("0`") + prec, false)))
                    } else {
                        Ok(None)
                    }
                }
                _ => Ok(None),
            }
        } else {
            Ok(None)
        }
    }

    /// Format an error message with context.
    fn format_error_context(
        message: &str,
        line: usize,
        column: usize,
        input: &str,
        char_iter: Chars<'_>,
    ) -> String {
        const CONTEXT_BEFORE: usize = 16;
        const CONTEXT_AFTER: usize = 16;

        let cur_index = input.chars().count().saturating_sub(char_iter.count());

        let num_before = cur_index.min(CONTEXT_BEFORE);
        let context = input
            .chars()
            .skip(cur_index - num_before)
            .take(num_before + CONTEXT_AFTER)
            .collect::<String>()
            .replace('\n', " ");

        let mut caret_line = String::new();
        caret_line.push_str(&" ".repeat(num_before.saturating_sub(1)));

        caret_line.push_str(&AnsiWrap::red("^").to_string());

        let remaining_len = context.chars().count().saturating_sub(num_before);
        if remaining_len > 0 {
            caret_line.push_str(&AnsiWrap::red("~".repeat(remaining_len)).to_string());
        }

        format!("Error at line {line}, column {column}: {message}\n{context}\n{caret_line}\n",)
    }

    /// Parse a Symbolica expression, generating a token tree. For most users,
    /// it is recommended to use [crate::parse] instead, which returns an atom.
    pub fn parse(input: &str, settings: ParseSettings) -> Result<Token, String> {
        Token::parse_with_atom_info::<&'static str>(input, settings, None)
    }

    /// Parse a Symbolica expression, generating a token tree that may contain
    /// parsed atom. For most users, it is recommended to use [crate::parse] instead, which returns an atom.
    pub fn parse_with_atom_info<T>(
        input: &str,
        settings: ParseSettings,
        mut atom_info: Option<(
            &DefaultNamespace<T>,
            &mut HashMap<SmartString<LazyCompact>, Symbol>,
            &Workspace,
        )>,
    ) -> Result<Token, String> {
        LicenseManager::check();

        // Remove ANSI color codes from the input string.
        let mut input = Cow::Borrowed(input);
        if input.contains('\x1b') {
            let mut s = String::with_capacity(input.len());
            let mut in_ansi = false;
            for c in input.chars() {
                if c == '\x1b' {
                    in_ansi = true;
                } else if in_ansi && c == 'm' {
                    in_ansi = false;
                } else if !in_ansi {
                    s.push(c);
                }
            }

            input = Cow::Owned(s);
        }

        let whitespaces = if settings.mode.is_mathematica() {
            Token::WHITESPACE_MATHEMATICA.as_slice()
        } else {
            Token::WHITESPACE.as_slice()
        };

        let mut stack: Vec<_> = Vec::with_capacity(20);
        stack.push(Token::Start);
        let mut state = ParseState::Any;

        let mut char_iter = input.chars();
        let mut c = char_iter.next().unwrap_or('\0'); // add EOF as a token
        let mut extra_ops: SmallVec<[char; 6]> = SmallVec::new();

        let mut id_buffer = String::with_capacity(30);
        let mut preceded_by_separating_whitespace = false;

        let mut line_counter = 1;
        let mut column_counter = 1;

        macro_rules! error_context {
            ($message: expr) => {
                Token::format_error_context(
                    &$message,
                    line_counter,
                    column_counter,
                    &input,
                    char_iter.clone(),
                )
            };
        }

        let mut inside_mathematica_full_form = false;
        loop {
            match state {
                ParseState::Identifier => {
                    if inside_mathematica_full_form && c == '[' {
                        // convert \[Alpha] to ‖Alpha‖
                        if !id_buffer.ends_with(Symbol::SEP_STR) {
                            Err(error_context!(format!("unexpected '{c:?}'")))?;
                        }
                    } else if inside_mathematica_full_form && c == ']' {
                        inside_mathematica_full_form = false;
                        id_buffer.push_str(Symbol::SEP_STR);
                    } else if Token::OPS.contains(&c) || whitespaces.contains(&c) {
                        state = ParseState::Any;

                        if settings.mode.is_mathematica() {
                            if let Some(name) = mathematica_to_symbolica_name(id_buffer.as_str()) {
                                stack.push(Token::ID(name.into()));
                            } else {
                                match id_buffer.as_str() {
                                    "I" => {
                                        stack.push(Token::Number("1".into(), true));
                                    }
                                    "Indeterminate" => {
                                        stack.push(Token::SpecialNumber('¿'));
                                    }
                                    _ => {
                                        stack.push(Token::ID(id_buffer.as_str().into()));
                                    }
                                }
                            }
                        } else if id_buffer == "𝑖" {
                            stack.push(Token::Number("1".into(), true));
                        } else {
                            stack.push(Token::ID(id_buffer.as_str().into()));
                        }

                        id_buffer.clear();
                    } else if c == '{' && settings.mode == ParseMode::Symbolica {
                        while c != '}' && c != '\0' {
                            id_buffer.push(c);
                            c = char_iter.next().unwrap_or('\0');
                            column_counter += 1;
                        }

                        if c == '\0' {
                            Err(error_context!("missing }} of bracket"))?;
                        }

                        if Token::OPS.contains(&c) || Token::WHITESPACE.contains(&c) {
                            state = ParseState::Any;

                            stack.push(Token::ID(id_buffer.as_str().into()));
                            id_buffer.clear();
                        }

                        id_buffer.push(c);
                    } else if settings.mode.is_mathematica() && c == '`' {
                        id_buffer.push_str("::");
                    } else if settings.mode.is_mathematica() && c == '\\' {
                        inside_mathematica_full_form = true;
                        id_buffer.push_str(Symbol::SEP_STR);
                    } else if !Token::FORBIDDEN.contains(&c) {
                        id_buffer.push(c);
                    } else {
                        // check for some symbols that could be the result of copy-paste errors
                        // when importing from other languages
                        Err(error_context!(format!("unexpected '{c}'")))?;
                    }
                }
                ParseState::Number => {
                    let mut last_digit_is_exp = false;
                    loop {
                        if c.is_ascii_digit() {
                            id_buffer.push(c);
                            c = char_iter.next().unwrap_or('\0');
                            column_counter += 1;
                            last_digit_is_exp = false;
                            continue;
                        }

                        if last_digit_is_exp && c != '-' && c != '+' {
                            // input cannot be a floating point number
                            // add a multiplication operator, e.g 2.2ex => 2.2*ex

                            let e = id_buffer.pop().unwrap();
                            state = ParseState::Any;
                            stack.push(Token::Number(id_buffer.as_str().into(), false));
                            id_buffer.clear();

                            extra_ops.push(e);
                            extra_ops.push(c);
                            c = '*';

                            break;
                        }

                        if c == 'i' || c == '𝑖' {
                            let old_c = c;
                            // complex number has trailing i and must be followed by whitespace or an operator
                            c = char_iter.next().unwrap_or('\0');
                            column_counter += 1;

                            let is_imag = Token::WHITESPACE.contains(&c) || Token::OPS.contains(&c);

                            state = ParseState::Any;
                            stack.push(Token::Number(id_buffer.as_str().into(), is_imag));
                            id_buffer.clear();

                            if !is_imag {
                                extra_ops.push(old_c);
                                extra_ops.push(c);
                                c = '*';
                            }

                            last_digit_is_exp = true; // prevent adding the number again
                            break;
                        }

                        if c == '\0' {
                            last_digit_is_exp = false;
                            break;
                        }

                        if settings.mode.is_mathematica() && c == '*' {
                            c = char_iter.next().unwrap_or('\0');
                            column_counter += 1;

                            if c == '^' {
                                c = 'e';
                            } else {
                                extra_ops.push(c);
                                c = '*';
                                break;
                            }
                        }

                        let digit_is_exp = c == 'e' || c == 'E';

                        if c != '_' && c != ' ' {
                            if !digit_is_exp && !last_digit_is_exp && c != '.' && c != '`' {
                                break;
                            }

                            id_buffer.push(c);
                        }

                        last_digit_is_exp = digit_is_exp;

                        c = char_iter.next().unwrap_or('\0');
                        column_counter += 1;
                    }

                    if !last_digit_is_exp {
                        state = ParseState::Any;
                        stack.push(Token::Number(id_buffer.as_str().into(), false));
                        id_buffer.clear();
                    }
                }
                ParseState::RationalPolynomial => {
                    let start = char_iter.clone();
                    let mut pos = 0;

                    let mut s = SmartString::new();
                    s.push(c);

                    while c != ']' && c != '\0' {
                        pos += 1;
                        c = char_iter.next().unwrap_or('\0');
                        column_counter += 1;
                    }

                    if c == '\0' {
                        Err(error_context!("missing ] of bracket"))?;
                    }

                    if pos == 0 {
                        Err(error_context!("empty rational polynomial brackets"))?;
                    }

                    // `pos` counts characters, so slice by the number of bytes read, without the `]`
                    let len = start.as_str().len() - char_iter.as_str().len() - 1;
                    s.push_str(&start.as_str()[..len]);
                    stack.push(Token::RationalPolynomial(s));

                    state = ParseState::Any;

                    column_counter += pos + 1;
                    c = char_iter.next().unwrap_or('\0');
                    column_counter += 1;
                }
                ParseState::Any => {}
            }

            if state == ParseState::Any {
                if whitespaces.contains(&c) {
                    preceded_by_separating_whitespace |= c != '\\';

                    if c == '\n' {
                        column_counter = 1;
                        line_counter += 1;
                    } else {
                        column_counter += 1;
                    }

                    c = char_iter.next().unwrap_or('\0');
                    continue;
                }

                // Consume this once for the next non-whitespace character. This is important for
                // characters replayed through `extra_ops`, which must not inherit the whitespace.
                let had_leading_whitespace = std::mem::take(&mut preceded_by_separating_whitespace);

                match c {
                    '+' => {
                        if matches!(
                            unsafe { stack.last().unwrap_unchecked() },
                            Token::Start
                                | Token::OpenParenthesis
                                | Token::Fn(true, _, _)
                                | Token::Op(_, true, _, _)
                        ) {
                            // unary + operator, can be ignored as plus is the default
                        } else {
                            stack.push(Token::Op(true, true, Operator::Add, vec![]))
                        }
                    }
                    '^' => stack.push(Token::Op(true, true, Operator::Pow, vec![])),
                    '*' => stack.push(Token::Op(true, true, Operator::Mul, vec![])),
                    '-' => {
                        if matches!(
                            unsafe { stack.last().unwrap_unchecked() },
                            Token::Start
                                | Token::OpenParenthesis
                                | Token::Fn(true, _, _)
                                | Token::Op(_, true, _, _)
                        ) {
                            // unary minus only requires an argument to the right
                            stack.push(Token::Op(false, true, Operator::Neg, vec![]));
                        } else {
                            stack.push(Token::Op(true, true, Operator::Add, vec![]));
                            extra_ops.push('-'); // push a unary minus
                        }
                    }
                    '(' => {
                        // check if the opening bracket belongs to a function
                        // a space after an id is treated as an implicit multiplication
                        if settings.mode == ParseMode::Symbolica
                            && !had_leading_whitespace
                            && let Some(Token::ID(_)) = stack.last()
                        {
                            let name = unsafe { stack.pop().unwrap_unchecked() };
                            if let Token::ID(_) = name {
                                stack.push(Token::Fn(true, false, vec![name])); // serves as open paren
                            }
                        } else if unsafe { stack.last().unwrap_unchecked() }.is_normal() {
                            // insert multiplication: 3(...) -> 3*(...)
                            stack.push(Token::Op(true, true, Operator::Mul, vec![]));
                            extra_ops.push(c);
                        } else {
                            stack.push(Token::OpenParenthesis)
                        }
                    }
                    ')' => stack.push(Token::CloseParenthesis),
                    '/' => {
                        if matches!(
                            stack.last().unwrap(),
                            Token::Start
                                | Token::OpenParenthesis
                                | Token::Fn(true, _, _)
                                | Token::Op(_, true, _, _)
                        ) {
                            // unary inv only requires an argument to the right
                            stack.push(Token::Op(false, true, Operator::Inv, vec![]));
                        } else {
                            stack.push(Token::Op(true, true, Operator::Mul, vec![]));
                            extra_ops.push('/'); // push a (unary) inverse
                        }
                    }
                    ',' => stack.push(Token::Op(true, true, Operator::Argument, vec![])),
                    '\0' => stack.push(Token::EOF),
                    '[' => {
                        if unsafe { stack.last().unwrap_unchecked() }.is_normal() {
                            if let Token::ID(_) = unsafe { stack.last().unwrap_unchecked() } {
                                let name = unsafe { stack.pop().unwrap_unchecked() };
                                if let Token::ID(_) = name {
                                    stack.push(Token::Fn(true, true, vec![name]));
                                }
                            } else if settings.mode == ParseMode::Symbolica {
                                // insert multiplication: f(x)[3,4] -> f(x)*[3,4]
                                stack.push(Token::Op(true, true, Operator::Mul, vec![]));
                                extra_ops.push(c);
                            } else if settings.mode == ParseMode::Mathematica
                                && let Token::Fn(need_more, _, args) =
                                    unsafe { stack.last_mut().unwrap_unchecked() }
                            {
                                // parse curried functions, e.g. f[x][y]
                                *need_more = true;
                                args.push(Token::ID(Symbol::SEP_STR.into()));
                            } else {
                                Err(error_context!("unexpected '['"))?;
                            }
                        } else if settings.mode == ParseMode::Symbolica {
                            state = ParseState::RationalPolynomial;
                        } else {
                            Err(error_context!("unexpected '['"))?;
                        }
                    }
                    ']' => stack.push(Token::CloseBracket),
                    '"' => {
                        if !settings.mode.is_mathematica() {
                            Err(error_context!("unexpected '\"'"))?;
                        }

                        // parse a string as a literal id in the current namespace
                        id_buffer.clear();
                        let mut escape = true;
                        while (escape || c != '"') && c != '\0' {
                            id_buffer.push(c);
                            escape = c == '\\';
                            c = char_iter.next().unwrap_or('\0');
                            column_counter += 1;
                        }

                        if c == '\0' {
                            Err(error_context!("unexpected end of file"))?;
                        }

                        id_buffer.push(c);
                        stack.push(Token::ID(id_buffer.as_str().into()));
                        id_buffer.clear();
                    }
                    _ => {
                        if unsafe { stack.last().unwrap_unchecked() }.is_normal()
                            && (!c.is_ascii_digit()
                                || !matches!(
                                    unsafe { stack.last().unwrap_unchecked() },
                                    Token::Number(_, false)
                                ))
                        {
                            // insert implicit multiplication: x y -> x*y
                            // Two real numeric literals require an explicit operator to avoid
                            // copy-paste mistakes such as 2 3. An imaginary suffix makes
                            // products such as 3i 2 or Mathematica's I 3^(1/2) unambiguous.
                            stack.push(Token::Op(true, true, Operator::Mul, vec![]));
                            extra_ops.push(c);
                        } else if c.is_ascii_digit() {
                            state = ParseState::Number;
                            id_buffer.push(c);
                        } else if c == '¿' || c == '⧞' || c == '∞' {
                            stack.push(Token::SpecialNumber(c));
                        } else if !Token::FORBIDDEN.contains(&c) {
                            state = ParseState::Identifier;

                            if settings.mode.is_mathematica() && c == '\\' {
                                inside_mathematica_full_form = true;
                                id_buffer.push_str(Symbol::SEP_STR);
                            } else {
                                id_buffer.push(c);
                            }
                        } else {
                            Err(error_context!(format!("unexpected '{c}'")))?;
                        }
                    }
                }
            }

            // match on triplets of type operator identifier operator
            while state == ParseState::Any && stack.len() >= 2 {
                if !unsafe { stack.get_unchecked(stack.len() - 2) }.is_normal() {
                    // check for the empty function

                    // check if the left operator needs a right-hand side and the new operator still needs a left-hand side
                    match unsafe { stack.get_unchecked(stack.len() - 1) } {
                        Token::Op(true, _, op, _) => {
                            Err(error_context!(format!(
                                "operator '{op}' is missing left-hand side",
                            )))?;
                        }

                        x @ Token::CloseParenthesis | x @ Token::CloseBracket => {
                            let c = x.clone();
                            let pos = stack.len() - 2;
                            // check if we have an empty function
                            if let Token::Fn(f, bracket, args) =
                                unsafe { stack.get_unchecked_mut(pos) }
                            {
                                if c == Token::CloseParenthesis && !*bracket
                                    || c == Token::CloseBracket && *bracket
                                {
                                    *f = false;

                                    if settings.mode.is_mathematica()
                                        && let Some(rewrite) =
                                            Token::map_mathematica_full_form_symbols(args)?
                                    {
                                        *unsafe { stack.get_unchecked_mut(pos) } = rewrite;
                                    }

                                    stack.pop();
                                } else {
                                    Err(error_context!(format!(
                                        "unexpected '{}'",
                                        if c == Token::CloseParenthesis {
                                            ")"
                                        } else {
                                            "]"
                                        }
                                    )))?;
                                }
                            } else {
                                Err(error_context!(format!(
                                    "unexpected '{}'",
                                    if c == Token::CloseParenthesis {
                                        ")"
                                    } else {
                                        "]"
                                    }
                                )))?;
                            }
                        }
                        _ => {}
                    }

                    // no simplification, get new token
                    break;
                }

                if stack.len() == 2 {
                    break;
                }

                let mut last = unsafe { stack.pop().unwrap_unchecked() };
                let middle = unsafe { stack.pop().unwrap_unchecked() };
                let mut first = unsafe { stack.last_mut().unwrap_unchecked() };

                match first.get_precedence().cmp(&last.get_precedence()) {
                    std::cmp::Ordering::Greater => {
                        first
                            .add_right(middle, settings.distribute_neg)
                            .map_err(|e| error_context!(e))?;
                        stack.push(last);
                    }
                    std::cmp::Ordering::Less => {
                        last.add_left(middle).map_err(|e| error_context!(e))?;

                        stack.push(last);
                    }
                    std::cmp::Ordering::Equal => {
                        // same degree, special merges!
                        match (&mut first, middle, last) {
                            (Token::Start, mid, Token::EOF) => {
                                *first = mid;
                            }
                            (
                                Token::Fn(mr, bracket, args),
                                mid,
                                x @ Token::CloseParenthesis | x @ Token::CloseBracket,
                            ) => {
                                debug_assert!(*mr);
                                *mr = false;

                                if x == Token::CloseParenthesis && *bracket
                                    || x == Token::CloseBracket && !*bracket
                                {
                                    return Err(error_context!(format!(
                                        "unexpected '{}'",
                                        if x == Token::CloseParenthesis {
                                            ")"
                                        } else {
                                            "]"
                                        }
                                    )))?;
                                }

                                if let Token::Op(_, _, Operator::Argument, arg2) = mid {
                                    args.extend(arg2);
                                } else {
                                    args.push(mid);
                                }

                                if settings.mode.is_mathematica()
                                    && let Some(rewrite) =
                                        Token::map_mathematica_full_form_symbols(args)?
                                {
                                    *first = rewrite;
                                }
                            }
                            (Token::OpenParenthesis, mid, Token::CloseParenthesis) => {
                                *first = mid;
                            }
                            (
                                Token::Op(ml1, mr1, o1, m),
                                mid,
                                Token::Op(ml2, mr2, mut o2, mut mm),
                            ) => {
                                debug_assert!(!*ml1);
                                debug_assert!(*mr1 && ml2);
                                // same precedence, so left associate

                                // flatten if middle identifier is also a binary operator of the same type that
                                // is also right associative
                                if let Token::Op(_, _, o_mid, mut m_mid) = mid {
                                    if o_mid == *o1 && o_mid.right_associative() {
                                        m.append(&mut m_mid);
                                    } else {
                                        if settings.convert_mul_to_atom
                                            && o_mid == Operator::Mul
                                            && let Some((ns, name_map, ws)) = &mut atom_info
                                        {
                                            // convert a finished multiplication sandwiched between
                                            // two additions (a term) into an atom
                                            // this representation will be more memory efficient
                                            let t = Token::Op(false, false, o_mid, m_mid);

                                            let mut atom = ws.new_atom();

                                            {
                                                let mut state =
                                                    State::get_global_state().write().unwrap();
                                                // do not normalize to prevent potential deadlocks
                                                t.to_atom_with_output_no_norm(
                                                    ns, name_map, &mut state, ws, &mut atom,
                                                )?;
                                            }

                                            let mut norm = ws.new_atom();
                                            atom.as_view().normalize(ws, &mut norm);

                                            m.push(Token::ParsedMul(Box::new(norm)));
                                        } else {
                                            m.push(Token::Op(false, false, o_mid, m_mid));
                                        }
                                    }
                                } else {
                                    m.push(mid)
                                }

                                // may not be the same operator, in the case of * and /
                                if *o1 == o2 {
                                    m.append(&mut mm);
                                    *mr1 = mr2;
                                } else {
                                    // embed operator 1 in operator 2
                                    *mr1 = mr2;
                                    std::mem::swap(o1, &mut o2);
                                    std::mem::swap(m, &mut mm);
                                    m.insert(0, Token::Op(false, false, o2, mm));
                                }
                            }
                            _ => return Err("Cannot merge operator".to_string()),
                        }
                    }
                }
            }

            if c == '\0' {
                break;
            }

            // first drain the queue of extra operators
            if extra_ops.is_empty() {
                if c == '\n' {
                    column_counter = 1;
                    line_counter += 1;
                } else {
                    column_counter += 1;
                }

                c = char_iter.next().unwrap_or('\0');
            } else {
                c = extra_ops.remove(0);
            }
        }

        if stack.len() == 1 {
            Ok(stack.pop().unwrap())
        } else {
            match stack.get(stack.len() - 2) {
                Some(Token::Op(true, _, op, _)) => Err(error_context!(format!(
                    "operator '{op}' is missing left-hand side",
                ))),
                Some(Token::Op(false, true, op, _)) => Err(error_context!(format!(
                    "operator '{op}' is missing right-hand side",
                ))),
                Some(Token::OpenParenthesis) => Err(error_context!("missing closing parenthesis")),
                Some(Token::Fn(true, _, args)) => Err(error_context!(format!(
                    "missing closing parenthesis for function '{}'",
                    args[0]
                ))),
                Some(Token::Start) => Err("Expression is empty".to_string()),
                _ => Err(format!("Unknown parsing error: {stack:?}")),
            }
        }
    }

    /// Parse a polynomial written in expanded form, such as `3*v1^2*v2-v1+#1F`, in
    /// the variables `var_name_map`, which are mapped to the variables `var_map`.
    ///
    /// A term is a sequence of signs followed by factors separated by `*`. The first
    /// term does not need a sign. A factor is a decimal integer, a hexadecimal
    /// integer prefixed by `#`, or a variable with an optional non-negative integer
    /// power `^n`. A decimal integer may be followed by a variable without a `*`, as in `3v1`.
    /// Repeated factors are multiplied, so `2*v1*v1*3` is read as `6*v1^2`. Whitespace
    /// between tokens is ignored.
    ///
    /// Parsing stops before the first factor or term that cannot be read, for example because
    /// of a variable that is not in `var_name_map`, an exponent that does not fit in `E`,
    /// or an unexpected character such as `(` or `/`. The polynomial of the parsed part is returned
    /// together with the unparsed remainder of the input. The remainder is empty if the complete
    /// input is parsed and otherwise starts with a non-whitespace byte.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use symbolica::{atom::AtomCore, domains::integer::Z, parse, parser::Token, symbol};
    ///
    /// let names = ["x".into(), "y".into()];
    /// let vars = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
    ///
    /// let (rest, p) = Token::parse_polynomial::<_, u8>(b"3*x^2*y - x*x + 5", &vars, &names, &Z);
    /// assert!(rest.is_empty());
    /// assert_eq!(p, parse!("3*x^2*y-x^2+5").to_polynomial(&Z, vars.clone()));
    ///
    /// let (rest, p) = Token::parse_polynomial::<_, u8>(b"x + y*(x+1)", &vars, &names, &Z);
    /// assert_eq!(rest, b"*(x+1)");
    /// assert_eq!(p, parse!("x+y").to_polynomial(&Z, vars.clone()));
    /// ```
    pub fn parse_polynomial<'a, R: Ring + ConvertToRing, E: PositiveExponent>(
        input: &'a [u8],
        var_map: &Arc<Vec<PolyVariable>>,
        var_name_map: &[SmartString<LazyCompact>],
        field: &R,
    ) -> (&'a [u8], MultivariatePolynomial<R, E>) {
        assert_eq!(
            var_map.len(),
            var_name_map.len(),
            "Every polynomial variable needs exactly one name"
        );

        // unpack the names once instead of at every comparison
        let names: SmallVec<[&[u8]; 16]> = var_name_map.iter().map(|x| x.as_bytes()).collect();

        // the terms can be in any order, so collect them and sort them once
        let mut coefficients = vec![];
        let mut all_exponents = vec![];
        let mut exponents = vec![E::zero(); names.len()];
        let mut digit_buffer = vec![];

        // `pos` is always the end of the parsed input, including trailing whitespace
        let mut pos = skip_ascii_whitespace(input, 0);
        let mut first_term = true;
        while pos < input.len() {
            let mut p = pos;
            let mut negative = false;
            while let Some(&s @ (b'+' | b'-')) = input.get(p) {
                negative ^= s == b'-';
                p = skip_ascii_whitespace(input, p + 1);
            }

            // terms are separated by a sign
            if p == pos && !first_term {
                break;
            }

            exponents.fill(E::zero());
            let mut coeff = None;
            let Some((mut end, mut is_decimal)) = Self::parse_polynomial_factor(
                input,
                p,
                &names,
                field,
                &mut coeff,
                &mut negative,
                &mut exponents,
                &mut digit_buffer,
            ) else {
                break;
            };

            loop {
                let next = skip_ascii_whitespace(input, end);
                let factor_start = if input.get(next) == Some(&b'*') {
                    skip_ascii_whitespace(input, next + 1)
                } else if is_decimal && input.get(end).is_some_and(|&c| is_variable_start(c)) {
                    end // implicit multiplication, as in `3v1`
                } else {
                    break;
                };

                let Some(f) = Self::parse_polynomial_factor(
                    input,
                    factor_start,
                    &names,
                    field,
                    &mut coeff,
                    &mut negative,
                    &mut exponents,
                    &mut digit_buffer,
                ) else {
                    break;
                };
                (end, is_decimal) = f;
            }

            let coeff = match coeff {
                Some(c) if negative => field.neg(&c),
                Some(c) => c,
                None if negative => field.neg(&field.one()),
                None => field.one(),
            };
            coefficients.push(coeff);
            all_exponents.extend_from_slice(&exponents);

            pos = skip_ascii_whitespace(input, end);
            first_term = false;
        }

        let poly = MultivariatePolynomial::from_coefficient_list(
            coefficients,
            all_exponents,
            var_map.clone(),
            field,
        );
        (&input[pos..], poly)
    }

    /// Parse a factor of a polynomial term starting at `pos`, which is either an integer
    /// that is multiplied into `coeff` (`None` means one) or a variable with an optional
    /// power that is added to `exponents`. If `negate` is set, the sign may be absorbed into
    /// the first integer, in which case `negate` is cleared.
    ///
    /// Returns the position after the factor and whether it is a decimal integer, or `None`
    /// without changing `coeff`, `negate` and `exponents` if there is no valid factor at `pos`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn parse_polynomial_factor<R: Ring + ConvertToRing, E: PositiveExponent>(
        input: &[u8],
        pos: usize,
        names: &[&[u8]],
        field: &R,
        coeff: &mut Option<R::Element>,
        negate: &mut bool,
        exponents: &mut [E],
        digit_buffer: &mut Vec<u8>,
    ) -> Option<(usize, bool)> {
        let c = *input.get(pos)?;

        if c.is_ascii_digit() || c == b'#' {
            let is_decimal = c != b'#';
            let start = if is_decimal { pos } else { pos + 1 };
            let end = if is_decimal {
                scan(input, start, |c| c.is_ascii_digit())
            } else {
                scan(input, start, |c| c.is_ascii_hexdigit())
            };
            if end == start {
                return None;
            }

            // absorb the sign of the term into its first number
            let negative = coeff.is_none() && *negate;
            *negate &= !negative;

            let digits = &input[start..end];
            let n = if is_decimal && digits.len() <= 18 {
                // fast path: the number fits in an i64
                let n = digits.iter().fold(0i64, |n, &d| n * 10 + (d - b'0') as i64);
                field.element_from_coefficient(if negative { -n } else { n }.into())
            } else {
                let radix = if is_decimal { 10 } else { 16 };
                let n = integer_from_ascii_digits(digits, radix, negative, digit_buffer);
                field.element_from_coefficient(n.into())
            };

            match coeff {
                Some(c) => field.mul_assign(c, &n),
                None => *coeff = Some(n),
            }

            return Some((end, is_decimal));
        }

        if !is_variable_start(c) {
            return None;
        }

        let name_end = scan(input, pos, is_variable_byte);
        let name = &input[pos..name_end];
        // compare inline, as names are usually short
        let index = names
            .iter()
            .position(|x| x.len() == name.len() && x.iter().zip(name).all(|(a, b)| a == b))?;

        let mut end = name_end;
        let mut pow = E::one();
        let caret = skip_ascii_whitespace(input, name_end);
        if input.get(caret) == Some(&b'^') {
            let pow_start = skip_ascii_whitespace(input, caret + 1);
            end = scan(input, pow_start, |c| c.is_ascii_digit());
            if end == pow_start {
                return None;
            }

            // exponents of all types fit in an i32
            let mut n = 0i32;
            for &d in &input[pow_start..end] {
                n = n.checked_mul(10)?.checked_add((d - b'0') as i32)?;
            }
            pow = E::try_from(n).ok()?;
        }

        // a variable may occur more than once in a term, as in `v1*v1`
        exponents[index] = exponents[index].checked_add(&pow)?;
        Some((end, false))
    }
}

/// Return the position of the first byte at or after `pos` that is not ASCII whitespace.
#[inline(always)]
fn skip_ascii_whitespace(input: &[u8], pos: usize) -> usize {
    scan(input, pos, |c| c.is_ascii_whitespace())
}

/// Return the position of the first byte at or after `pos` that does not satisfy `accept`.
#[inline(always)]
fn scan(input: &[u8], mut pos: usize, accept: impl Fn(u8) -> bool) -> usize {
    while pos < input.len() && accept(input[pos]) {
        pos += 1;
    }
    pos
}

/// The bytes that can occur in the name of a variable in [Token::parse_polynomial].
/// Like in the general parser, a name ends at an operator or at whitespace.
const VARIABLE_BYTES: [bool; 256] = {
    let mut table = [true; 256];
    let mut i = 0;
    while i < 256 {
        let c = i as u8;
        table[i] = !c.is_ascii_whitespace()
            && !matches!(
                c,
                b'\0' | b'^' | b'+' | b'*' | b'-' | b'(' | b')' | b'/' | b',' | b'[' | b']'
            );
        i += 1;
    }
    table
};

/// Return whether `c` can occur in the name of a variable in [Token::parse_polynomial].
#[inline(always)]
fn is_variable_byte(c: u8) -> bool {
    VARIABLE_BYTES[c as usize]
}

/// Return whether `c` can start the name of a variable in [Token::parse_polynomial].
#[inline(always)]
fn is_variable_start(c: u8) -> bool {
    is_variable_byte(c) && !c.is_ascii_digit() && c != b'#'
}

/// Convert a non-empty string of ASCII digits in base `radix` (10 or 16) to an integer,
/// which is negated if `negative` is set.
fn integer_from_ascii_digits(
    digits: &[u8],
    radix: u32,
    negative: bool,
    digit_buffer: &mut Vec<u8>,
) -> Integer {
    // the digits are already validated
    let value = |d: u8| match d {
        b'0'..=b'9' => d - b'0',
        b'a'..=b'f' => d - b'a' + 10,
        _ => d - b'A' + 10,
    };

    // the largest number of digits for which every value fits in an i64 or i128
    let (max_i64, max_i128) = if radix == 16 { (15, 31) } else { (18, 38) };
    if digits.len() <= max_i64 {
        let n = digits
            .iter()
            .fold(0i64, |n, &d| n * radix as i64 + value(d) as i64);
        Integer::from(if negative { -n } else { n })
    } else if digits.len() <= max_i128 {
        let n = digits
            .iter()
            .fold(0i128, |n, &d| n * radix as i128 + value(d) as i128);
        Integer::from(if negative { -n } else { n })
    } else {
        digit_buffer.clear();
        digit_buffer.extend(digits.iter().map(|&d| value(d)));
        Integer::from(from_digits_radix(digit_buffer, radix, negative))
    }
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use crate::{
        atom::{AtomCore, SymbolAttribute},
        domains::{SelfRing, finite_field::Zp, integer::Z},
        parse,
        parser::{ParseSettings, Token},
        printer::{PrintOptions, PrintState},
        symbol,
    };

    #[test]
    fn unicode_imaginary_unit() {
        for (input, expected) in [
            ("𝑖", "1i"),
            ("-𝑖", "-1i"),
            ("1+𝑖", "1+1i"),
            ("1-𝑖", "1-1i"),
            ("𝑖/2", "1i/2"),
            ("𝑖^2", "-1"),
            ("𝑖*x", "1i*x"),
            ("𝑖(x+1)", "1i*(x+1)"),
            ("f(𝑖,-𝑖)", "f(1i,-1i)"),
            ("2𝑖", "2i"),
        ] {
            assert_eq!(parse!(input), parse!(expected), "{input}");
        }

        for name in ["i", "𝑖x", "x𝑖", "𝑖_", "test::𝑖"] {
            assert!(parse!(name).get_symbol().is_some(), "{name}");
        }
    }

    #[test]
    fn mathematica() {
        let a = parse!("cos(x+2i + 3)+sqrt(conj(x)) + test::y + exp(test::test2::x) + log(α)");
        let s = a.format_string(&PrintOptions::mathematica(), PrintState::default());
        let b = parse!(s, Mathematica);
        assert_eq!(a, b);

        let input = "a\\[Alpha]b+\\[Beta]";
        let b = parse!(input, Mathematica);
        assert_eq!(b, parse!("a‖Alpha‖b+‖Beta‖"));
        let s = b.format_string(&PrintOptions::mathematica(), PrintState::default());
        // Sum order depends on the registered symbol IDs. Check the round trip
        // and each escaped name without depending on other tests' registrations.
        assert_eq!(parse!(s, Mathematica), b);
        for name in ["a\\[Alpha]b", "\\[Beta]"] {
            let symbol = parse!(name, Mathematica);
            assert_eq!(
                symbol.format_string(&PrintOptions::mathematica(), PrintState::default()),
                name
            );
        }

        let input =
            "Pattern[f, Blank[]][Pattern[x, BlankSequence[]], Pattern[v, BlankNullSequence[]]]";
        let b = parse!(input, Mathematica);
        assert_eq!(b, parse!("f_(x__, v___)"));

        let a = parse!("2*x+2*^5y + SetAccuracy[0, 10.]", Mathematica);
        assert_eq!(a, parse!("2*x+2e5*y"));

        let a = parse!("\"a b $ * \\\" / // c\"", Mathematica);
        assert!(a.get_symbol().is_some());
    }

    #[test]
    fn mathematica_imaginary_implicit_multiplication() {
        use crate::{atom::Atom, parser::ParseSettings};

        for eager in [true, false] {
            for (input, expected) in [
                ("I 3", "3i"),
                ("1I 3^(1/2)", "1i*3^(1/2)"),
                ("2I 3", "6i"),
                ("I 3/2", "3i/2"),
                ("(1+I 3^(1/2))/2", "(1+1i*3^(1/2))/2"),
                ("I 3 x", "3i*x"),
            ] {
                let actual = Atom::parse(
                    input,
                    "imaginary_parse_test",
                    ParseSettings::mathematica().convert_mul_to_atom(eager),
                )
                .unwrap_or_else(|error| panic!("{input}: {error}"));
                let expected =
                    Atom::parse(expected, "imaginary_parse_test", ParseSettings::default())
                        .unwrap();
                assert_eq!(actual, expected, "{input}, eager={eager}");
            }
        }
    }

    #[test]
    fn symbolica_imaginary_implicit_multiplication() {
        use crate::{atom::Atom, parser::ParseSettings};

        for eager in [true, false] {
            for (input, expected) in [
                ("2+3i 2^3", "2+24i"),
                ("3i 2", "6i"),
                ("-3i 2", "-6i"),
                ("3i 2/3", "2i"),
                ("3i 2 x", "6i*x"),
                ("(2+3i 2^3)/2", "1+12i"),
                ("3i\t2", "6i"),
                ("3i\n2", "6i"),
                ("3𝑖 2", "6i"),
                ("𝑖 3", "3i"),
            ] {
                let actual = Atom::parse(
                    input,
                    "imaginary_parse_test",
                    ParseSettings::default().convert_mul_to_atom(eager),
                )
                .unwrap_or_else(|error| panic!("{input}: {error}"));
                let expected =
                    Atom::parse(expected, "imaginary_parse_test", ParseSettings::default())
                        .unwrap();
                assert_eq!(actual, expected, "{input}, eager={eager}");
            }
        }
    }

    #[test]
    fn mathematica_complex_print_parse_roundtrip() {
        use crate::{atom::Atom, parser::ParseSettings};

        for input in [
            "1i",
            "1i*3^(1/2)",
            "(1+1i*3^(1/2))/2",
            "2+3i",
            "1i/2",
            "(-1+1i*3^(1/2))/2",
            "complex_roundtrip::f((1+1i*3^(1/2))/2)",
            "-4/9*3^(-1/2)*complex_roundtrip::h(1,0,(1+1i*3^(1/2))/2)",
        ] {
            let atom = Atom::parse(input, "complex_roundtrip", ParseSettings::default()).unwrap();
            for explicit in [false, true] {
                let mut options = PrintOptions::mathematica();
                if explicit {
                    options.multiplication_operator = '*';
                }
                let text = atom.format_string(&options, PrintState::default());
                for eager in [true, false] {
                    let parsed = Atom::parse(
                        &text,
                        "complex_roundtrip",
                        ParseSettings::mathematica().convert_mul_to_atom(eager),
                    )
                    .unwrap_or_else(|error| panic!("{text}: {error}"));
                    assert_eq!(parsed, atom, "{text}, eager={eager}");
                }
            }
        }
    }

    #[test]
    fn imaginary_implicit_multiplication_preserves_other_tokens() {
        use crate::{atom::Atom, parser::ParseSettings};

        for settings in [ParseSettings::default(), ParseSettings::mathematica()] {
            for eager in [true, false] {
                let settings = settings.clone().convert_mul_to_atom(eager);
                for input in ["2 3", "2\t3", "2\n3", "2.0 3.0", "2e3 4", "2 3i", "3i 2 3"] {
                    assert!(
                        Atom::parse(input, "imaginary_parse_test", settings.clone()).is_err(),
                        "{input}, mode={:?}, eager={eager}",
                        settings.mode,
                    );
                }
                for (input, expected) in [
                    ("I3", "I3"),
                    ("1IntegerName", "IntegerName"),
                    ("2 I3", "2*I3"),
                    ("1i3", "i3"),
                    ("3i2", "3*i2"),
                    ("3ix", "3*ix"),
                ] {
                    assert_eq!(
                        Atom::parse(input, "imaginary_parse_test", settings.clone()).unwrap(),
                        Atom::parse(expected, "imaginary_parse_test", ParseSettings::default())
                            .unwrap(),
                        "{input}, mode={:?}, eager={eager}",
                        settings.mode,
                    );
                }
            }
        }
        for (input, expected) in [("I 3", "3*I"), ("1i3", "i3")] {
            assert_eq!(
                Atom::parse(input, "imaginary_parse_test", ParseSettings::default()).unwrap(),
                Atom::parse(expected, "imaginary_parse_test", ParseSettings::default()).unwrap(),
            );
        }
    }

    #[test]
    fn attributes() {
        let input = parse!("symbolica::b::{linear,flat,symmetric,test::a}::dot_ls");
        let s = input.get_symbol().unwrap();
        assert_eq!(s.get_name(), "symbolica::b::dot_ls");
        assert_eq!(
            s.get_attributes(),
            vec![
                SymbolAttribute::Symmetric,
                SymbolAttribute::Linear,
                SymbolAttribute::Flat,
            ]
        );
        assert_eq!(s.get_tags(), vec!["test::a"]);

        let input = parse!("symbolica::{}::f1()").get_symbol().unwrap();
        assert_eq!(input.get_name(), "symbolica::f1");
    }

    #[test]
    fn infinity() {
        let input = parse!("∞ + 5 - ¿ + 3*⧞ - ∞");
        assert_eq!(
            format!("{}", input.printer(PrintOptions::file_no_namespace())),
            "¿"
        );
    }

    #[test]
    fn pow() {
        let input = parse!("v1^v2^v3^3");
        assert_eq!(
            format!("{}", input.printer(PrintOptions::file_no_namespace())),
            "v1^v2^v3^3"
        );

        let input = parse!("(v1^v2)^v3");
        assert_eq!(
            format!("{}", input.printer(PrintOptions::file_no_namespace())),
            "(v1^v2)^v3"
        );
    }

    #[test]
    fn unary() {
        let input = parse!("-x^z");
        assert_eq!(
            format!("{}", input.printer(PrintOptions::file_no_namespace())),
            "-x^z"
        );

        let input = parse!("(-x)^z");
        assert_eq!(
            format!("{}", input.printer(PrintOptions::file_no_namespace())),
            "(-x)^z"
        );
    }

    #[test]
    fn liberal() {
        let input = parse!(
            "89233_21837281 x   \
            ^2 / y + 5 + 5x"
        );
        let res = parse!("8923321837281*x^2*y^-1+5+5x");
        assert_eq!(input, res);
    }

    #[test]
    fn whitespace_separates_parenthesized_implicit_multiplication() {
        assert_eq!(parse!("x y (a+b)"), parse!("x*y*(a+b)"));
        assert_eq!(parse!("x\ty\n(a+b)"), parse!("x*y*(a+b)"));
        assert_eq!(parse!("x y(a+b)"), parse!("x*y(a+b)"));

        assert_eq!(parse!("f (x)"), parse!("f*x"));
        assert_eq!(parse!("f\t(x)"), parse!("f*x"));
        assert_eq!(parse!("f\n(x)"), parse!("f*x"));
        assert_eq!(parse!("f(x)"), parse!(r"f\(x)"));
    }

    #[test]
    fn float() {
        let input = parse!("1.2`20x+1e-5`20+1e+5 * 1.1234e23 +2exp(5)");

        let r = format!("{}", input.printer(PrintOptions::file_no_namespace()));
        assert_eq!(r, "1.123400000000000e28+1.2000000000000000000*x+2*𝑒^5");
    }

    #[test]
    fn square_bracket_function() {
        let input = parse!("v1  [v1, v2]+5 + v1[]");
        let res = parse!("v1(v1,v2)+5+v1()");
        assert_eq!(input, res);
    }

    #[test]
    fn poly() {
        let var_names = ["v1".into(), "v2".into()];
        let var_map = Arc::new(vec![symbol!("v1").into(), symbol!("v2").into()]);
        let (rest, input) =
            Token::parse_polynomial::<_, u8>("#ABC*v1^2*v2+5".as_bytes(), &var_map, &var_names, &Z);

        assert!(rest.is_empty());
        assert_eq!(
            input,
            parse!("5+2748*v1^2*v2").to_polynomial(&Z, var_map.clone())
        );
    }

    fn parse_v1_v2(input: &str) -> (String, String) {
        let var_names = ["v1".into(), "v2".into()];
        let var_map = Arc::new(vec![symbol!("v1").into(), symbol!("v2").into()]);
        let (rest, p) =
            Token::parse_polynomial::<_, u8>(input.as_bytes(), &var_map, &var_names, &Z);
        (
            String::from_utf8(rest.to_vec()).unwrap(),
            p.to_expression().to_canonical_string(),
        )
    }

    #[test]
    fn poly_whitespace_and_signs() {
        for (input, expected) in [
            ("v1 + v2", "v1+v2"),
            ("v1+ v2", "v1+v2"),
            ("2*v1 -v2", "2*v1-v2"),
            (" v1", "v1"),
            ("v1+v2\n", "v1+v2"),
            ("\t3 * v1 ^ 2 * v2 - 5\r\n", "3*v1^2*v2-5"),
            ("- v1 - -v2", "-v1+v2"),
            ("+3v1+-2", "3*v1-2"),
            ("-v1", "-v1"),
            ("--v1", "v1"),
            ("-v1*3", "-3*v1"),
            ("-2*3", "-6"),
            ("", "0"),
            ("   ", "0"),
            ("0*v1+0", "0"),
            ("v1-v1", "0"),
        ] {
            let (rest, p) = parse_v1_v2(input);
            assert_eq!(rest, "", "{input:?}");
            assert_eq!(p, parse!(expected).to_canonical_string(), "{input:?}");
        }
    }

    #[test]
    fn poly_stops_at_unexpected_input() {
        for (input, parsed, rest) in [
            ("v1+v2)", "v1+v2", ")"),
            ("v1 + v2 )", "v1+v2", ")"),
            ("v1*(v2+1)", "v1", "*(v2+1)"),
            ("v1+(v2)", "v1", "+(v2)"),
            ("v1/v2", "v1", "/v2"),
            ("v1 v2", "v1", "v2"),
            ("v1, v2", "v1", ", v2"),
            ("v1*", "v1", "*"),
            ("v1 * ", "v1", "* "),
            ("v1+", "v1", "+"),
            ("v1 - ", "v1", "- "),
            ("v1^", "0", "v1^"),
            ("v1^-2", "0", "v1^-2"),
            ("v1^2.5", "v1^2", ".5"),
            ("v1*-2", "v1", "*-2"),
            ("-", "0", "-"),
            ("#", "0", "#"),
            ("v1+#G", "v1", "+#G"),
            ("2.5", "2", ".5"),
            ("(v1)", "0", "(v1)"),
            // unknown variables
            ("v1+v3", "v1", "+v3"),
            ("v1+2*v3", "v1+2", "*v3"),
            ("v1*v3", "v1", "*v3"),
            ("v1x", "0", "v1x"),
            ("v1;", "0", "v1;"),
            ("v1+é", "v1", "+é"),
            ("2v3", "2", "v3"),
            // exponents that do not fit in u8
            ("v1^256", "0", "v1^256"),
            (
                "v2+v1^99999999999999999999",
                "v2",
                "+v1^99999999999999999999",
            ),
            ("v1^200*v1^56*v2", "v1^200", "*v1^56*v2"),
        ] {
            let (r, p) = parse_v1_v2(input);
            assert_eq!(r, rest, "{input:?}");
            assert_eq!(p, parse!(parsed).to_canonical_string(), "{input:?}");
        }
    }

    #[test]
    fn poly_repeated_factors() {
        for (input, expected, rest) in [
            ("v1*v1", "v1^2", ""),
            ("3*v1^2*v2*v1", "3*v1^3*v2", ""),
            ("v2*v1^2*v2^3+v1*v1", "v1^2*v2^4+v1^2", ""),
            ("2*v1*3*v1^0", "6*v1", ""),
            ("v1*2*v2*-1", "2*v1*v2", "*-1"),
            ("v1^200*v1^55", "v1^255", ""),
        ] {
            let (r, p) = parse_v1_v2(input);
            assert_eq!(r, rest, "{input:?}");
            assert_eq!(p, parse!(expected).to_canonical_string(), "{input:?}");
        }
    }

    #[test]
    fn poly_numbers() {
        for (input, expected) in [
            ("#ABC*v1", "2748*v1"),
            ("#abc*v1", "2748*v1"),
            ("-#ff", "-255"),
            ("#FFFFFFFFFFFFFFFF", "18446744073709551615"),
            (
                "#FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
                "340282366920938463463374607431768211455",
            ),
            (
                "#10000000000000000000000000000000000000000",
                "1461501637330902918203684832716283019655932542976",
            ),
            ("999999999999999999", "999999999999999999"),
            ("-999999999999999999*v1", "-999999999999999999*v1"),
            ("9999999999999999999", "9999999999999999999"),
            ("-9223372036854775808", "-9223372036854775808"),
            (
                "-99999999999999999999999999999999999999",
                "-99999999999999999999999999999999999999",
            ),
            (
                "-123456789012345678901234567890123456789012345678901234567890*v2",
                "-123456789012345678901234567890123456789012345678901234567890*v2",
            ),
            ("007*v1", "7*v1"),
        ] {
            let (rest, p) = parse_v1_v2(input);
            assert_eq!(rest, "", "{input:?}");
            assert_eq!(p, parse!(expected).to_canonical_string(), "{input:?}");
        }
    }

    #[test]
    fn poly_variable_names() {
        let var_names = ["x_1".into(), "y'".into(), "α".into()];
        let var_map = Arc::new(vec![
            symbol!("x_1").into(),
            symbol!("y'").into(),
            symbol!("α").into(),
        ]);

        let (rest, p) = Token::parse_polynomial::<_, u16>(
            "x_1^2*y'-3α*x_1+y'^300".as_bytes(),
            &var_map,
            &var_names,
            &Z,
        );
        assert!(rest.is_empty());
        assert_eq!(
            p,
            parse!("x_1^2*y'-3*α*x_1+y'^300").to_polynomial(&Z, var_map.clone())
        );

        // non-ASCII names in the fast format
        let token = Token::parse("[α*α+x_1, α+2]", ParseSettings::default()).unwrap();
        let r = token
            .to_rational_polynomial::<_, _, u16>(&Z, &Z, &var_map, &var_names)
            .unwrap();
        assert_eq!(
            r,
            parse!("(α^2+x_1)/(α+2)").to_rational_polynomial(&Z, &Z, Some(var_map.clone()))
        );
    }

    #[test]
    fn poly_finite_field() {
        let var_names = ["v1".into()];
        let var_map = Arc::new(vec![symbol!("v1").into()]);
        let field = Zp::new(5);

        let (rest, p) =
            Token::parse_polynomial::<_, u8>(b"7*v1^2 - 3*v1 + 10", &var_map, &var_names, &field);
        assert!(rest.is_empty());
        assert_eq!(
            p,
            parse!("2*v1^2+2*v1").to_polynomial(&field, var_map.clone())
        );
    }

    #[test]
    fn rational_polynomial_fast_format() {
        let var_names = ["v1".into(), "v2".into()];
        let var_map = Arc::new(vec![symbol!("v1").into(), symbol!("v2").into()]);

        for (input, expected) in [
            ("[v1 + v2]", "v1+v2"),
            ("[v1+v2, v2]", "(v1+v2)/v2"),
            ("[ v1 , 1 ]", "v1"),
            ("[1, v1+1, 2, v2, 1]", "1/((v1+1)^2*v2)"),
            ("[v2, v1, 0]", "v2"),
            ("[0, v1]", "0"),
        ] {
            let token = Token::parse(input, ParseSettings::default()).unwrap();
            let r = token
                .to_rational_polynomial::<_, _, u8>(&Z, &Z, &var_map, &var_names)
                .unwrap();
            assert_eq!(
                r,
                parse!(expected).to_rational_polynomial(&Z, &Z, Some(var_map.clone())),
                "{input:?}"
            );

            let f = token
                .to_factorized_rational_polynomial::<_, _, u8>(&Z, &Z, &var_map, &var_names)
                .unwrap();
            assert_eq!(
                f,
                parse!(expected).to_factorized_rational_polynomial(&Z, &Z, Some(var_map.clone())),
                "{input:?}"
            );
        }
    }

    #[test]
    fn rational_polynomial_fast_format_rejects_invalid_input() {
        let var_names = ["v1".into(), "v2".into()];
        let var_map = Arc::new(vec![symbol!("v1").into(), symbol!("v2").into()]);

        for input in [
            "[v1 v2]",
            "[v1+v3]",
            "[v1*(v2+1)]",
            "[v1^256]",
            "[v1,]",
            "[,v1]",
            "[v1,0]",
            "[v1,v2,x]",
            "[v1,v2,-1]",
            "[v1,v2,1,v1]",
        ] {
            let token = Token::parse(input, ParseSettings::default()).unwrap();
            assert!(
                token
                    .to_rational_polynomial::<_, _, u8>(&Z, &Z, &var_map, &var_names)
                    .is_err(),
                "{input:?}"
            );
            assert!(
                token
                    .to_factorized_rational_polynomial::<_, _, u8>(&Z, &Z, &var_map, &var_names)
                    .is_err(),
                "{input:?}"
            );
        }

        // the expanded denominator fits in u8 exactly
        let token = Token::parse("[1, v1^100, 2, v1, 55]", ParseSettings::default()).unwrap();
        assert_eq!(
            token
                .to_rational_polynomial::<_, _, u8>(&Z, &Z, &var_map, &var_names)
                .unwrap(),
            parse!("v1^-255").to_rational_polynomial(&Z, &Z, Some(var_map.clone()))
        );

        // the expanded denominator does not fit in u8, but the factorized one does
        for input in [
            "[1,v1^200,2]",
            "[1,v1,256]",
            "[1,v1^200,1,v1^100,1]",
            "[1,v1*v2^100,3]",
            "[v1,v2,18446744073709551615]",
        ] {
            let token = Token::parse(input, ParseSettings::default()).unwrap();
            assert!(
                token
                    .to_rational_polynomial::<_, _, u8>(&Z, &Z, &var_map, &var_names)
                    .is_err(),
                "{input:?}"
            );
            assert!(
                token
                    .to_factorized_rational_polynomial::<_, _, u8>(&Z, &Z, &var_map, &var_names)
                    .is_ok(),
                "{input:?}"
            );
        }
    }

    #[test]
    fn two_way_parse() {
        let input = parse!("a::{real}::b(c)");
        let s = input.to_canonical_string();
        assert_eq!(parse!(s), input);
    }
}

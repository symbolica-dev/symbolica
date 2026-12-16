//! Adapters for callers and rings that implement the original formatting API.
use super::*;
use crate::printer::legacy::{PrintOptions, PrintState};

impl From<PrintOptions> for RenderOptions {
    fn from(o: PrintOptions) -> Self {
        Self {
            mode: o.mode,
            numbers: NumberOptions::from(&o),
            layout: LayoutOptions {
                max_line_length: o.max_line_length,
                indentation: o.indentation,
                fill_indented_lines: o.fill_indented_lines,
                terms_on_new_line: o.terms_on_new_line,
                pretty_matrix: o.pretty_matrix,
                max_terms: o.max_terms,
            },
            style: StyleOptions {
                color_mode: o.color_mode,
                color_top_level_sum: o.color_top_level_sum,
                color_builtin_symbols: o.color_builtin_symbols,
                bracket_level_colors: o.bracket_level_colors,
                multiplication_operator: (o.multiplication_operator != '*')
                    .then_some(o.multiplication_operator),
                double_star_for_exponentiation: o.double_star_for_exponentiation,
                function_brackets: o.function_brackets,
                num_exp_as_superscript: o.num_exp_as_superscript,
                num_sub_as_subscript: o.num_sub_as_subscript,
            },
            namespaces: NamespaceOptions {
                hide_namespace: o.hide_namespace,
                hide_all_namespaces: o.hide_all_namespaces,
                include_attributes: o.include_attributes,
                color_namespace: o.color_namespace,
            },
            print_ring: o.print_ring,
            explicit_rational_polynomial: o.explicit_rational_polynomial,
            printer_order: o.printer_order,
            custom_print_mode: o.custom_print_mode,
        }
    }
}

impl RenderOptions {
    pub(crate) fn legacy(&self) -> PrintOptions {
        self.clone().into_legacy()
    }

    pub(crate) fn into_legacy(self) -> PrintOptions {
        PrintOptions {
            mode: self.mode,
            printer_order: self.printer_order,
            max_line_length: self.layout.max_line_length,
            indentation: self.layout.indentation,
            fill_indented_lines: self.layout.fill_indented_lines,
            terms_on_new_line: self.layout.terms_on_new_line,
            pretty_matrix: self.layout.pretty_matrix,
            max_terms: self.layout.max_terms,
            color_mode: self.style.color_mode,
            color_top_level_sum: self.style.color_top_level_sum,
            color_builtin_symbols: self.style.color_builtin_symbols,
            bracket_level_colors: self.style.bracket_level_colors,
            multiplication_operator: self.style.multiplication_operator.unwrap_or('*'),
            double_star_for_exponentiation: self.style.double_star_for_exponentiation,
            function_brackets: self.style.function_brackets,
            num_exp_as_superscript: self.style.num_exp_as_superscript,
            num_sub_as_subscript: self.style.num_sub_as_subscript,
            print_ring: self.print_ring,
            explicit_rational_polynomial: self.explicit_rational_polynomial,
            symmetric_representation_for_finite_field: self.numbers.symmetric_finite_field,
            number_thousands_separator: self.numbers.thousands_separator,
            print_precision: self.numbers.print_precision,
            lossless_floats: self.numbers.lossless_floats,
            precision: self.numbers.precision,
            hide_namespace: self.namespaces.hide_namespace,
            hide_all_namespaces: self.namespaces.hide_all_namespaces,
            include_attributes: self.namespaces.include_attributes,
            color_namespace: self.namespaces.color_namespace,
            custom_print_mode: self.custom_print_mode,
        }
    }
}
impl Frame {
    pub(crate) fn from_legacy(s: PrintState) -> Self {
        Position::legacy_data(s).into()
    }
}
impl Position {
    fn legacy_data(s: PrintState) -> Self {
        let role = if s.in_exp_base {
            PrintRole::PowerBase
        } else if s.in_exp || s.superscript {
            PrintRole::Exponent
        } else if s.suppress_one {
            PrintRole::Coefficient
        } else if s.in_product {
            PrintRole::Factor
        } else if s.in_sum {
            PrintRole::Term
        } else if s.level == 0 {
            PrintRole::Root
        } else {
            PrintRole::Argument
        };
        Self {
            role,
            parent: if s.in_exp_base {
                Parent::Power
            } else if s.in_product || s.in_exp {
                Parent::Product
            } else if s.in_sum {
                Parent::Sum
            } else {
                Parent::Free
            },
            signed: s.in_sum,
            unit: s.suppress_one,
            depth: s.level as usize,
            script_depth: (s.in_exp || s.superscript) as usize,
            bracket_level: s.bracket_level,
            indentation_level: s.indentation_level,
            superscript: s.superscript,
            top_level_add_child: s.top_level_add_child,
            exponent: s.in_exp,
            accent: None,
            accents: 0,
        }
    }

    pub(crate) fn legacy(&self) -> PrintState {
        PrintState {
            level: self.depth.min(u16::MAX as usize) as u16,
            in_sum: self.signed,
            suppress_one: self.unit,
            in_product: self.product() && !self.exponent,
            in_exp_base: self.power_base(),
            in_exp: self.exponent,
            top_level_add_child: self.top_level_add_child,
            superscript: self.superscript,
            bracket_level: self.bracket_level,
            indentation_level: self.indentation_level,
        }
    }
}
impl<'a> PrintContext<'a> {
    pub(crate) fn legacy(options: &'a RenderOptions, state: PrintState) -> Self {
        let mut ctx = Self::new(options);
        ctx.position = Position::legacy_data(state);
        ctx
    }
    pub(crate) fn legacy_state(self) -> PrintState {
        self.position.legacy()
    }
}

// Materialize legacy options only if a callback or ring needs them.
#[derive(Default)]
pub(crate) struct LegacyOptions(std::cell::OnceCell<Box<PrintOptions>>);

impl LegacyOptions {
    pub(crate) fn get(&self, opts: &RenderOptions) -> &PrintOptions {
        self.0.get_or_init(|| Box::new(opts.legacy()))
    }
}

impl RenderOptions {
    fn numeric_adapter(&self) -> PrintOptions {
        let mut opts = self.legacy();
        opts.explicit_rational_polynomial = self.numbers.integer_format == IntegerFormat::HexLarge;
        opts.color_builtin_symbols &= AnsiWrap::<&str>::should_colorize_with_mode(opts.color_mode);
        if opts.mode.is_mathml() {
            opts.mode = PrintMode::Symbolica;
            opts.color_builtin_symbols = false;
        }
        opts
    }
}

impl LegacyOptions {
    pub(super) fn compat_scalar<R: Ring>(
        &self,
        options: &RenderOptions,
        ring: &R,
        value: &R::Element,
        state: Frame,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        self.0
            .get_or_init(|| Box::new(options.numeric_adapter()))
            .write_element(ring, value, state.position.legacy(), out)
    }

    pub(super) fn compat_number<T: SelfRing>(
        &self,
        options: &RenderOptions,
        value: &T,
        state: Frame,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        self.0
            .get_or_init(|| Box::new(options.numeric_adapter()))
            .write_value(value, state.position.legacy(), out)
    }
}

// Display is available for every Ring, including rings that supply only Ring::format.
struct RingDisplay<'a, T>(&'a T);

impl<'a, T: AlgebraicSource> Printable<RenderSession<'a>> for RingDisplay<'_, T> {
    fn print_to(&self, p: &mut RenderSession<'a>) -> PrintResult<RenderSession<'a>> {
        let compat = LegacyOptions::default();
        self.0.print_with(p, |ring, value, p| {
            let suppressed_unit = compat.get(p.options).write_element(
                ring,
                value,
                p.frame.position.legacy(),
                &mut p.out,
            )?;
            Ok(Printed {
                part: (),
                suppressed_unit,
            })
        })
    }
}

// The same traversal accepts either a structural coefficient printer or the
// original Ring hooks used by Display and downstream rings.
pub(crate) trait AlgebraicSource: Sized {
    fn fmt_display(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&RingDisplay(self).render(), f)
    }

    type Coefficients: Ring;

    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(
            &Self::Coefficients,
            &<Self::Coefficients as crate::domains::Set>::Element,
            &mut RenderSession<'s, E>,
        ) -> PrintResult<RenderSession<'s, E>>
        + Copy,
    ) -> PrintResult<RenderSession<'s, E>>;

    fn legacy_format(
        &self,
        opts: &legacy::PrintOptions,
        state: legacy::PrintState,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        let frame = Frame::from_legacy(state);
        let value = RingDisplay(self);
        let options = RenderOptions::from(opts.clone());
        let printed = if opts.mode.is_mathml() {
            Render::new(options).write_in(&value, out, frame)
        } else {
            let mut session = RenderSession::new(&options, out);
            session.frame = frame;
            value.print_to(&mut session)
        };
        printed.map(|v| v.suppressed_unit).map_err(|_| fmt::Error)
    }
}

use crate::{
    domains::rational_polynomial::RationalPolynomial,
    poly::{
        Exponent, MonomialOrder, PositiveExponent, polynomial::MultivariatePolynomial,
        series::Series, univariate::UnivariatePolynomial,
    },
};

// Keep the original page API for rings implementing only Ring::format.
macro_rules! legacy_pages {
    ([$($bounds:tt)*] $value:ty, $kind:literal) => {
        impl<$($bounds)*> mathml::AlgebraicMathMl for $value {
            fn kind(&self) -> &'static str { $kind }
            fn page(&self, opts: &PrintOptions, path: &[usize], page: &MathMlPageOptions<'_>) -> Option<MathMlPage> {
                Render::new(opts.clone()).mathml_page_at(&RingDisplay(self), path, page).ok().flatten()
            }
        }
    };
}

legacy_pages!([R: Ring, X: Exponent, O: MonomialOrder] MultivariatePolynomial<R, X, O>, "Polynomial");
legacy_pages!([R: Ring] UnivariatePolynomial<R>, "Polynomial");
legacy_pages!([R: Ring] Series<R>, "Series");
legacy_pages!([R: Ring, X: PositiveExponent] RationalPolynomial<R, X>, "Rational polynomial");

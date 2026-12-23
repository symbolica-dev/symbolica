use super::*;
use crate::domains::{Field, factorized_rational_polynomial::FactorizedRationalPolynomial};
use crate::poly::univariate::{IsolatedRoot, RootLocation, UnivariatePolynomial};

/// Proven location of an isolated root relative to the coordinate axes.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass_enum)]
#[pyclass(
    from_py_object,
    name = "RootLocation",
    eq,
    eq_int,
    module = "symbolica.core"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PythonRootLocation {
    Complex,
    Real,
    Imaginary,
    Zero,
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[pymethods]
impl PythonRootLocation {
    fn __hash__(&self) -> usize {
        // Match the integer hash because this enum supports integer equality.
        *self as usize
    }
}

impl From<RootLocation> for PythonRootLocation {
    fn from(location: RootLocation) -> Self {
        match location {
            RootLocation::Complex => Self::Complex,
            RootLocation::Real => Self::Real,
            RootLocation::Imaginary => Self::Imaginary,
            RootLocation::Zero => Self::Zero,
        }
    }
}

/// A certified isolated root in the complex plane.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "IsolatedRoot", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonIsolatedRoot {
    root: IsolatedRoot,
}

impl From<IsolatedRoot> for PythonIsolatedRoot {
    fn from(root: IsolatedRoot) -> Self {
        Self { root }
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonIsolatedRoot {
    /// Canonical index of this root within its defining polynomial.
    #[getter]
    pub fn index(&self) -> usize {
        self.root.index()
    }

    /// Center of the certified complex disk as exact real and imaginary parts.
    #[getter]
    pub fn center(&self) -> (PythonExpression, PythonExpression) {
        (
            Atom::num(self.root.enclosure().center().re.clone()).into(),
            Atom::num(self.root.enclosure().center().im.clone()).into(),
        )
    }

    /// Radius of the certified complex disk.
    #[getter]
    pub fn radius(&self) -> PythonExpression {
        Atom::num(self.root.enclosure().radius().clone()).into()
    }

    /// Convert this isolated root to an exact expression.
    pub fn to_expression(&self) -> PythonExpression {
        self.root.to_atom().into()
    }

    /// Return a new root whose cached enclosure has at most `tolerance` radius.
    pub fn refine(&self, tolerance: PythonMultiPrecisionFloat) -> PyResult<Self> {
        let tolerance = tolerance.0.to_rational();
        if tolerance <= Rational::zero() {
            return Err(exceptions::PyValueError::new_err(
                "Root refinement tolerance must be positive",
            ));
        }
        Ok(self.root.clone().refined(&tolerance).into())
    }

    /// Resolve and cache the root's exact relationship to the coordinate axes.
    pub fn location(&mut self) -> PythonRootLocation {
        self.root.classify_location().into()
    }

    /// Determine whether this root lies on the positive real axis.
    pub fn is_positive(&mut self) -> bool {
        self.root.is_positive_real()
    }

    fn __repr__(&self) -> String {
        format!(
            "IsolatedRoot(index={}, center=({}, {}), radius={}, polynomial={})",
            self.root.index(),
            self.root.enclosure().center().re,
            self.root.enclosure().center().im,
            self.root.enclosure().radius(),
            self.root.defining_polynomial()
        )
    }
}

/// A multivariate polynomial with rational coefficients.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "Polynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonPolynomial {
    pub poly: MultivariatePolynomial<RationalField, u16>,
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(&mut PythonPolynomial = PythonPolynomial);

#[cfg(feature = "python_stubgen")]
impl_stub_type!(OneOrMultiple<PythonExpression> = PythonExpression | Vec<PythonExpression>);

// Python stores all polynomials in lex order, even when the requested
// basis was computed in grevlex order. Reordering its terms for storage
// is separate from changing the basis with FGLM.
fn compute_groebner_basis<F: Field + 'static>(
    system: impl Iterator<Item = MultivariatePolynomial<F, u16>>,
    grevlex: bool,
    options: GroebnerBasisOptions,
) -> Vec<MultivariatePolynomial<F, u16>> {
    if grevlex {
        let ideal = system
            .map(|p| p.reorder::<GrevLexOrder>())
            .collect::<Vec<_>>();
        options
            .compute(&ideal)
            .into_system()
            .into_iter()
            .map(|p| p.reorder::<LexOrder>())
            .collect()
    } else {
        let ideal = system.collect::<Vec<_>>();
        options.compute(&ideal).into_system()
    }
}

fn as_univariate<F: Field>(
    poly: &MultivariatePolynomial<F, u16>,
) -> PyResult<UnivariatePolynomial<F>> {
    let var = if poly.nvars() == 1 {
        0
    } else {
        let mut active = (0..poly.nvars()).filter(|&v| poly.degree(v) != 0);
        match (active.next(), active.next()) {
            (Some(v), None) => v,
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Polynomial is not univariate",
                ));
            }
        }
    };
    Ok(poly.to_univariate_from_univariate(var))
}

// A constant can have an empty variable map. Align both operands before
// selecting the one active variable and restore unused variables on return.
fn div_mod_pow<F: Field>(
    num: &MultivariatePolynomial<F, u16>,
    den: &MultivariatePolynomial<F, u16>,
    order: usize,
) -> PyResult<Option<MultivariatePolynomial<F, u16>>> {
    if order > usize::from(u16::MAX) + 1 {
        return Err(exceptions::PyValueError::new_err(
            "order must be at most 65536",
        ));
    }
    if num.ring() != den.ring() {
        return Err(exceptions::PyValueError::new_err(
            "different coefficient fields",
        ));
    }
    let mut num = Cow::Borrowed(num);
    let mut den = Cow::Borrowed(den);
    if num.variables() != den.variables() {
        num.to_mut().unify_variables(den.to_mut());
    }
    let mut vars = (0..num.nvars()).filter(|&i| num.contains(i) || den.contains(i));
    let Some(var) = vars.next() else {
        return Ok(num.ring().try_inv(&den.get_constant()).map(|inv| {
            if order == 0 {
                num.zero()
            } else {
                num.constant(num.ring().mul(&num.get_constant(), &inv))
            }
        }));
    };
    if vars.next().is_some() {
        return Err(exceptions::PyValueError::new_err(
            "expected univariate polynomials in the same variable",
        ));
    }
    let quotient = num
        .to_univariate_from_univariate(var)
        .div_mod_pow(&den.to_univariate_from_univariate(var), order);
    Ok(quotient.map(|q| {
        let mut p = q.to_multivariate();
        p.embed_in_variable_map(num.variables());
        p
    }))
}

type PadeResult<P> = Option<(P, P, usize)>;

enum PadeOrder {
    Adaptive(usize),
    Fixed(u16, u16),
}

impl PadeOrder {
    fn reconstruct<F: Field, P>(
        self,
        poly: &MultivariatePolynomial<F, u16>,
        wrap: impl Fn(MultivariatePolynomial<F, u16>) -> P,
    ) -> PyResult<PadeResult<P>> {
        // Constants need no indeterminate and can have an empty variable map.
        if poly.is_constant() {
            let order = match self {
                Self::Adaptive(order) => order,
                Self::Fixed(n, d) => usize::from(n) + usize::from(d) + 1,
            };
            return Ok(order
                .checked_sub(1)
                .map(|surplus| (wrap(poly.clone()), wrap(poly.one()), surplus)));
        }
        let input = as_univariate(poly)?;
        let result = match self {
            Self::Adaptive(order) => input.rational_reconstruct_mod_pow(order),
            Self::Fixed(n, d) => input.rational_approximant(n.into(), d.into()),
        };
        let restore = |p: UnivariatePolynomial<F>| {
            let mut p = p.to_multivariate();
            p.embed_in_variable_map(poly.variables());
            wrap(p)
        };
        Ok(result.map(|p| (restore(p.numerator), restore(p.denominator), p.surplus)))
    }
}

impl PythonPolynomial {
    #[allow(clippy::too_many_arguments)]
    fn format_with_color_mode(
        &self,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        color_mode: ColorMode,
    ) -> String {
        self.poly.display_text(
            &display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            )
            .color_mode(color_mode),
        )
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonPolynomial {
    /// Invert a univariate polynomial modulo `x**order`, or return `None` for a zero constant term.
    pub fn inverse_mod_pow(&self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly.one(), &self.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Divide univariate polynomials modulo `x**order`, or return `None` if `den(0) == 0`.
    pub fn div_mod_pow(&self, den: &Self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly, &den.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Reconstruct a univariate rational function from coefficients below `x**order`.
    /// Return `(numerator, denominator, surplus)`, or `None` at order zero.
    /// The denominator has constant term one. Surplus counts unused orders.
    pub fn rational_reconstruct_mod_pow(
        &self,
        order: usize,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonPolynomial>> {
        detach(py, || {
            PadeOrder::Adaptive(order).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compute the univariate Padé approximant with the given degree bounds,
    /// each between 0 and 65535. Use the first `deg_n + deg_d + 1` coefficients. Return
    /// `(numerator, denominator, surplus)`, or `None` if no denominator
    /// with constant term one satisfies the bounds.
    pub fn rational_approximant(
        &self,
        deg_n: u16,
        deg_d: u16,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonPolynomial>> {
        detach(py, || {
            PadeOrder::Fixed(deg_n, deg_d).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonPolynomial>>(py) else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };

        match other {
            PolynomialOrInteger::Polynomial(other) => match op {
                CompareOp::Eq => Ok(self.poly == other.poly),
                CompareOp::Ne => Ok(self.poly != other.poly),
                _ => {
                    if self.poly.is_constant() && other.poly.is_constant() {
                        return Ok(match op {
                            CompareOp::Ge => self.poly.lcoeff() >= other.poly.lcoeff(),
                            CompareOp::Gt => self.poly.lcoeff() > other.poly.lcoeff(),
                            CompareOp::Le => self.poly.lcoeff() <= other.poly.lcoeff(),
                            CompareOp::Lt => self.poly.lcoeff() < other.poly.lcoeff(),
                            CompareOp::Eq => self.poly == other.poly,
                            CompareOp::Ne => self.poly != other.poly,
                        });
                    }

                    Err(exceptions::PyTypeError::new_err(format!(
                        "Inequalities between polynomials that are not numbers are not allowed in {} {} {}",
                        self.__str__()?,
                        match op {
                            CompareOp::Eq => "==",
                            CompareOp::Ge => ">=",
                            CompareOp::Gt => ">",
                            CompareOp::Le => "<=",
                            CompareOp::Lt => "<",
                            CompareOp::Ne => "!=",
                        },
                        other.__str__()?,
                    )))
                }
            },
            PolynomialOrInteger::Integer(i) => {
                if !self.poly.is_constant() && !matches!(op, CompareOp::Eq | CompareOp::Ne) {
                    return Err(exceptions::PyTypeError::new_err(format!(
                        "Inequalities between polynomials that are not numbers are not allowed in {} {} {}",
                        self.__str__()?,
                        match op {
                            CompareOp::Eq => "==",
                            CompareOp::Ge => ">=",
                            CompareOp::Gt => ">",
                            CompareOp::Le => "<=",
                            CompareOp::Lt => "<",
                            CompareOp::Ne => "!=",
                        },
                        i,
                    )));
                }

                let r: Rational = i.into();
                return Ok(match op {
                    CompareOp::Eq => self.poly == r,
                    CompareOp::Ne => self.poly != r,
                    CompareOp::Ge => self.poly.lcoeff() >= r,
                    CompareOp::Gt => self.poly.lcoeff() > r,
                    CompareOp::Le => self.poly.lcoeff() <= r,
                    CompareOp::Lt => self.poly.lcoeff() < r,
                });
            }
        }
    }

    /// Copy the polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Convert the polynomial into a human-readable string, with tunable settings.
    ///
    /// Examples
    /// --------
    /// >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
    /// >>> print(p.format(symmetric_representation_for_finite_field=True))
    /// Parameters
    /// ----------
    /// max_terms: int | None
    ///     The maximum number of terms to print before truncating the output.
    /// mode: PrintMode
    ///     The mode that controls how the input is interpreted or formatted.
    /// max_line_length: int | None
    ///     The preferred maximum line length before wrapping.
    /// indentation: int
    ///     The number of spaces used for wrapped lines.
    /// fill_indented_lines: bool
    ///     Whether wrapped lines should be padded to the configured indentation.
    /// terms_on_new_line: bool
    ///     Whether wrapped output should place terms on separate lines.
    /// color_top_level_sum: bool
    ///     Whether top-level sums should be colorized.
    /// color_builtin_symbols: bool
    ///     Whether built-in symbols should be colorized.
    /// bracket_level_colors: Sequence[int] | None
    ///     The colors assigned to successive nested bracket levels.
    /// print_ring: bool
    ///     Whether the coefficient ring should be included in the printed output.
    /// symmetric_representation_for_finite_field: bool
    ///     Whether finite-field elements should be printed using symmetric representatives.
    /// explicit_rational_polynomial: bool
    ///     Whether rational polynomials should be printed explicitly as numerator and denominator.
    /// number_thousands_separator: str | None
    ///     The separator inserted between groups of digits in printed integers.
    /// multiplication_operator: str | None
    ///     Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
    /// double_star_for_exponentiation: bool
    ///     Whether exponentiation should be printed as `**` instead of `^`.
    /// function_brackets: tuple[str, str]
    ///     The opening and closing brackets used when printing function arguments.
    /// num_exp_as_superscript: bool
    ///     Whether small integer exponents should be printed as superscripts.
    /// precision: int | None
    ///     The decimal precision used when printing numeric coefficients.
    /// show_namespaces: bool
    ///     Whether namespaces should be included in the formatted output.
    /// hide_namespace: str | None
    ///     A namespace prefix to omit from printed symbol names.
    /// include_attributes: bool
    ///     Whether symbol attributes should be included in the printed output.
    /// custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
    ///     Custom print data passed through to custom print callbacks.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None)
        )]
    pub fn format(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
    ) -> PyResult<String> {
        Ok(self.format_with_color_mode(
            mode,
            max_line_length,
            indentation,
            fill_indented_lines,
            terms_on_new_line,
            color_top_level_sum,
            color_builtin_symbols,
            bracket_level_colors,
            print_ring,
            symmetric_representation_for_finite_field,
            explicit_rational_polynomial,
            number_thousands_separator,
            multiplication_operator,
            double_star_for_exponentiation,
            function_brackets,
            num_exp_as_superscript,
            precision,
            show_namespaces,
            hide_namespace,
            include_attributes,
            max_terms,
            custom_print_mode,
            ColorMode::Auto,
        ))
    }

    /// Convert the polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    pub fn __pow__(&self, exponent: usize, modulo: Option<i64>) -> PyResult<PythonPolynomial> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        Ok(Self {
            poly: self.poly.pow(exponent),
        })
    }

    /// Convert the polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Get the number of terms.
    pub fn nterms(&self) -> usize {
        self.poly.nterms()
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_vars_ref() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Add two polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial | int
    ///     The right-hand-side operand.
    pub fn __add__(&self, rhs: PolynomialOrInteger<PythonPolynomial>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly + &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().add_constant(Rational::from(i)),
            }),
        }
    }

    /// Subtract polynomials `rhs` from `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial | int
    ///     The right-hand-side operand.
    pub fn __sub__(&self, rhs: PolynomialOrInteger<PythonPolynomial>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly - &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().add_constant(-Rational::from(i)),
            }),
        }
    }

    /// Multiply two polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial | int
    ///     The right-hand-side operand.
    pub fn __mul__(&self, rhs: PolynomialOrInteger<PythonPolynomial>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly * &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().mul_coeff(Rational::from(i)),
            }),
        }
    }

    pub fn __radd__(&self, rhs: PolynomialOrInteger<PythonPolynomial>) -> PyResult<Self> {
        self.__add__(rhs)
    }

    pub fn __rsub__(&self, rhs: PolynomialOrInteger<PythonPolynomial>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &p.poly - &self.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().neg().add_constant(Rational::from(i)),
            }),
        }
    }

    pub fn __rmul__(&self, rhs: PolynomialOrInteger<PythonPolynomial>) -> PyResult<Self> {
        self.__mul__(rhs)
    }

    pub fn __floordiv__(&self, rhs: Self) -> PyResult<Self> {
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }

        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        let (q, _r) = self.poly.quot_rem(&rhs.poly, false);

        Ok(Self { poly: q })
    }

    /// Divide the polynomial `self` by `rhs` if possible, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial
    ///     The right-hand-side operand.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }
        self.poly
            .try_div(&rhs.poly)
            .map(|poly| Self { poly })
            .ok_or_else(|| {
                exceptions::PyValueError::new_err("The division has a nonzero remainder")
            })
    }

    pub fn unify_variables(&mut self, other: &mut Self) {
        self.poly.unify_variables(&mut other.poly);
    }

    pub fn __contains__(&self, var: &PythonExpression) -> bool {
        self.contains(var)
    }

    pub fn contains(&self, var: &PythonExpression) -> bool {
        if let Some(p) =
            self.poly
                .get_vars_ref()
                .iter()
                .position(|v| match (v, var.expr.as_view()) {
                    (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                    (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                    _ => false,
                })
        {
            self.poly.contains(p)
        } else {
            false
        }
    }

    pub fn degree(&self, var: &PythonExpression) -> PyResult<isize> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        Ok(self.poly.degree(x) as isize)
    }

    /// Reorder the polynomial in-place to use the given variable order.
    ///
    /// Parameters
    /// ----------
    /// order: Sequence[Expression]
    ///     The variables treated as polynomial variables, in the given order.
    pub fn reorder(&mut self, order: Vec<PythonExpression>) -> PyResult<()> {
        let vars: Vec<PolyVariable> = order
            .into_iter()
            .map(|x| x.expr.try_into())
            .collect::<Result<_, _>>()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        self.poly = self
            .poly
            .rearrange_with_growth(&vars)
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Divide `self` by `rhs`, returning the quotient and remainder.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial
    ///     The right-hand-side operand.
    pub fn quot_rem(&self, rhs: Self) -> PyResult<(PythonPolynomial, PythonPolynomial)> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            let (q, r) = self.poly.quot_rem(&rhs.poly, false);
            Ok((Self { poly: q }, Self { poly: r }))
        }
    }

    /// Negate the polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the remainder of the division of `self` by `rhs`.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial
    ///     The right-hand-side operand.
    pub fn __mod__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            Ok(Self {
                poly: self.poly.rem(&rhs.poly),
            })
        }
    }

    /// Compute the greatest common divisor (GCD) of two or more polynomials.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial
    ///     The right-hand-side operand.
    #[pyo3(signature = (*rhs))]
    pub fn gcd(
        &self,
        #[gen_stub(override_type(type_repr = "Polynomial"))] rhs: &Bound<'_, PyTuple>,
    ) -> PyResult<Self> {
        let py = rhs.py();
        if rhs.len() == 1 {
            let rhs = rhs.get_item(0)?.extract::<Self>()?;
            if self.poly.ring() != rhs.poly.ring() {
                Err(exceptions::PyValueError::new_err(
                    "Polynomials have different rings".to_string(),
                ))
            } else {
                Ok(Self {
                    poly: detach(py, || self.poly.gcd(&rhs.poly)),
                })
            }
        } else {
            let mut args = vec![self.poly.clone()];
            for r in rhs.iter() {
                let p = r.extract::<Self>()?;
                if args[0].ring() != p.poly.ring() {
                    return Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ));
                }
                args.push(p.poly);
            }

            Ok(Self {
                poly: detach(py, || PolynomialGCD::gcd_multiple(args)),
            })
        }
    }

    /// Compute the extended GCD of two polynomials, yielding the GCD and the Bezout coefficients `s` and `t`
    /// such that `self * s + rhs * t = gcd(self, rhs)`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> E('(1+x)(20+x)').to_polynomial().extended_gcd(E('x^2+2').to_polynomial())
    ///
    /// yields `(1, 1/67-7/402*x, 47/134+7/402*x)`.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial
    ///     The right-hand-side operand.
    pub fn extended_gcd(
        &self,
        rhs: Self,
        py: Python<'_>,
    ) -> PyResult<(PythonPolynomial, PythonPolynomial, PythonPolynomial)> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        }

        if self.poly.variables() != rhs.poly.variables()
            || (0..self.poly.nvars())
                .filter(|i| self.poly.degree(*i) > 0 || rhs.poly.degree(*i) > 0)
                .count()
                > 1
        {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials are not univariate in the same variable".to_string(),
            ));
        }

        let (g, s, t) = detach(py, || self.poly.eea_univariate(&rhs.poly));
        Ok((Self { poly: g }, Self { poly: s }, Self { poly: t }))
    }

    /// Compute the resultant of two polynomials with respect to the variable `var`.
    ///
    /// Parameters
    /// ----------
    /// rhs: Polynomial
    ///     The right-hand-side operand.
    /// var: Expression
    ///     The variable with respect to which the resultant is computed.
    pub fn resultant(&self, rhs: Self, var: &PythonExpression, py: Python<'_>) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        if self.poly.get_vars_ref() == rhs.poly.get_vars_ref() {
            let self_uni = self.poly.to_univariate(x);
            let rhs_uni = rhs.poly.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();

            let self_uni = new_self.to_univariate(x);
            let rhs_uni = new_rhs.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        }
    }

    /// Compute the square-free factorization of the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
    /// >>> print('Square-free factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor_square_free():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor_square_free(&self, py: Python<'_>) -> Vec<(PythonPolynomial, usize)> {
        detach(py, || self.poly.square_free_factorization())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Factorize the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
    /// >>> print('Factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor(&self, py: Python<'_>) -> Vec<(PythonPolynomial, usize)> {
        detach(py, || self.poly.factor())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.derivative(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to differentiate.
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    /// Get the content, i.e., the GCD of the coefficients.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial()
    /// >>> print(p.content())
    pub fn content(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.content()),
        })
    }

    /// Get the primitive part of the polynomial, i.e., the polynomial divided
    /// by its content.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('6x^2+3x+9').to_polynomial().primitive()
    /// >>> print(p)
    ///
    /// Yields `2*x^2+x+3`.
    pub fn primitive(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_primitive(),
        })
    }

    /// Make the polynomial monic, i.e., divide by the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('6x^2+3x+9').to_polynomial().monic()
    /// >>> print(p)
    ///
    /// Yields `x^2+1/2*x+3/2`.
    pub fn monic(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_monic(),
        })
    }

    /// Get the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
    /// >>> print(p)
    ///
    /// Yields `3`.
    pub fn lcoeff(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.lcoeff().clone()),
        })
    }

    /// Get the coefficient list, optionally in the variables `vars`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> for n, pp in p.coefficient_list(x):
    /// >>>     print(n, pp)
    ///
    /// Parameters
    /// ----------
    /// vars: Expression | Sequence[Expression] | None
    ///     The variables with respect to which coefficients should be listed.
    #[pyo3(signature = (vars = None))]
    pub fn coefficient_list(
        &self,
        vars: Option<OneOrMultiple<PythonExpression>>,
    ) -> PyResult<Vec<(Vec<usize>, PythonPolynomial)>> {
        if let Some(vv) = vars {
            let mut vars = vec![];

            for vvv in vv.to_iter() {
                let x = self
                    .poly
                    .get_vars_ref()
                    .iter()
                    .position(|v| match (v, vvv.expr.as_view()) {
                        (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                        (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => {
                            f.as_view() == a
                        }
                        _ => false,
                    })
                    .ok_or(exceptions::PyValueError::new_err(format!(
                        "Variable {} not found in polynomial",
                        vvv.__str__()?
                    )))?;

                vars.push(x);
            }

            if vars.is_empty() {
                return Ok(self
                    .poly
                    .into_iter()
                    .map(|t| {
                        (
                            t.exponents.iter().map(|x| *x as usize).collect(),
                            Self {
                                poly: self.poly.constant(t.coefficient.clone()),
                            },
                        )
                    })
                    .collect());
            }

            if vars.len() == 1 {
                return Ok(self
                    .poly
                    .to_univariate_polynomial_list(vars[0])
                    .into_iter()
                    .map(|(f, p)| (vec![p as usize], Self { poly: f }))
                    .collect());
            }

            // sort the exponents wrt the var map
            let mut r: Vec<(Vec<_>, _)> = self
                .poly
                .to_multivariate_polynomial_list(&vars, true)
                .into_iter()
                .map(|(f, p)| {
                    (
                        vars.iter().map(|v| f[*v] as usize).collect(),
                        Self { poly: p },
                    )
                })
                .collect();
            r.sort_by(|a, b| a.0.cmp(&b.0));

            Ok(r)
        } else {
            Ok(self
                .poly
                .into_iter()
                .map(|t| {
                    (
                        t.exponents.iter().map(|x| *x as usize).collect(),
                        Self {
                            poly: self.poly.constant(t.coefficient.clone()),
                        },
                    )
                })
                .collect())
        }
    }

    /// Evaluate the polynomial at point `inputs`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> P('x*y+2*x+x^2').evaluate([2., 3.])
    ///
    /// Yields `14.0`.
    ///
    /// Parameters
    /// ----------
    /// inputs: npt.ArrayLike
    ///     The input value.
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, Ix1>,
    ) -> PyResult<f64> {
        let input = inputs.as_slice().map_err(|e| {
            exceptions::PyValueError::new_err(format!("Could not convert input to slice: {}", e))
        })?;

        if input.len() != self.poly.get_vars_ref().len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Expected {} variables, got {}",
                self.poly.get_vars_ref().len(),
                input.len()
            )));
        }

        Ok(self.poly.evaluate(|c| c.to_f64(), input))
    }

    /// Evaluate the polynomial at point `inputs` with complex input.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> P('x*y+2*x+x^2').evaluate([2+1j, 3+2j])
    ///
    /// Yields `11+13j`.
    ///
    /// Parameters
    /// ----------
    /// inputs: npt.ArrayLike
    ///     The input value.
    fn evaluate_complex<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, Ix1>,
    ) -> PyResult<Complex64> {
        let input = inputs.as_slice().map_err(|e| {
            exceptions::PyValueError::new_err(format!("Could not convert input to slice: {}", e))
        })?;

        if input.len() != self.poly.get_vars_ref().len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Expected {} variables, got {}",
                self.poly.get_vars_ref().len(),
                input.len()
            )));
        }

        let input = unsafe { std::mem::transmute::<&[Complex64], &[Complex<f64>]>(input) };

        let r = self.poly.evaluate(|c| Complex::new(c.to_f64(), 0.), input);
        Ok(Complex64::new(r.re, r.im))
    }

    /// Replace the variable `x` with a polynomial `v`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> r = E('y+1').to_polynomial()
    /// >>> p.replace(x, r)
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable to replace.
    /// v: Polynomial | int
    ///     The polynomial or scalar value that should replace `x`.
    pub fn replace(&self, x: PythonExpression, v: PolynomialOrInteger<Self>) -> PyResult<Self> {
        let var: PolyVariable = x
            .expr
            .try_into()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;

        let v = match v {
            PolynomialOrInteger::Polynomial(p) => p,
            PolynomialOrInteger::Integer(i) => Self {
                poly: self.poly.constant(i.into()),
            },
        };

        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|x| x == &var)
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {var} not found in polynomial",
            )))?;

        if self.poly.get_vars_ref() == v.poly.get_vars_ref() {
            Ok(Self {
                poly: self.poly.replace_with_poly(x, &v.poly),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = v.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();
            Ok(Self {
                poly: new_self.replace_with_poly(x, &new_rhs),
            })
        }
    }

    /// Parse a polynomial with integer coefficients from a string.
    /// The input must be written in an expanded format and a list of all
    /// the variables must be provided.
    ///
    /// If these requirements are too strict, use `Expression.to_polynomial()` or
    /// `RationalPolynomial.parse()` instead.
    ///
    /// Examples
    /// --------
    /// >>> e = Polynomial.parse('3*x^2+y+y*4', ['x', 'y'])
    ///
    /// Parameters
    /// ----------
    /// arg: str
    ///     The input value.
    /// vars: Sequence[str]
    ///     The variables treated as polynomial variables, in the given order.
    /// default_namespace: str | None
    ///     The namespace assumed for unqualified symbols during parsing.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the input is not a valid Symbolica polynomial.
    #[pyo3(signature = (arg, vars, default_namespace = None))]
    #[classmethod]
    pub fn parse(
        _cls: &Bound<'_, PyType>,
        py: Python,
        arg: &str,
        vars: Vec<PyBackedStr>,
        default_namespace: Option<String>,
    ) -> PyResult<Self> {
        let mut var_map: Vec<PolyVariable> = vec![];
        let mut var_name_map: SmallVec<[SmartString<LazyCompact>; INLINED_EXPONENTS]> =
            SmallVec::new();

        let namespace = DefaultNamespace {
            namespace: if let Some(ns) = default_namespace {
                ns.into()
            } else {
                get_namespace(py)?.into()
            },
            data: "",
            file: "".into(),
            line: 0,
        };

        for v in vars {
            let id = SymbolBuilder::new(namespace.attach_namespace(&v))
                .build()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            var_map.push(id.into());
            var_name_map.push((*v).into());
        }

        let e = Token::parse(arg, ParseSettings::polynomial())
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?
            .to_polynomial(&Q, &Arc::new(var_map), &var_name_map)
            .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;

        Ok(Self { poly: e })
    }

    /// Return one root from the canonical ordering, counting multiplicity.
    /// Indices start at zero. Real roots come first in increasing order, then
    /// nonreal roots ordered by real part and imaginary part.
    pub fn root(&self, index: usize) -> PyResult<Option<PythonIsolatedRoot>> {
        Ok(as_univariate(&self.poly)?.root(index).map(Into::into))
    }

    /// Isolate all distinct roots in the complex plane, together with their
    /// multiplicities. Real roots come first in increasing order, followed by
    /// nonreal roots ordered by real part and imaginary part.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> p = E('(x-1)^2*(x^2+1)').to_polynomial()
    /// >>> for root, multiplicity in p.isolate_roots():
    /// ...     print(root.center, multiplicity)
    pub fn isolate_roots(&self) -> PyResult<Vec<(PythonIsolatedRoot, usize)>> {
        Ok(as_univariate(&self.poly)?
            .isolate_roots()
            .into_iter()
            .map(|(root, multiplicity)| (root.into(), multiplicity))
            .collect())
    }

    /// Isolate all distinct real roots in increasing order, with multiplicities
    /// stored separately. Each entry defines one CAD section. A returned root's
    /// index belongs to its defining factor, not its position in this list.
    pub fn isolate_real_roots(&self) -> PyResult<Vec<(PythonIsolatedRoot, usize)>> {
        Ok(as_univariate(&self.poly)?
            .isolate_real_roots()
            .into_iter()
            .map(|(root, multiplicity)| (root.into(), multiplicity))
            .collect())
    }

    /// Isolate the real roots as rational intervals containing exactly one
    /// distinct root, together with their multiplicities.
    pub fn isolate_real_root_intervals(
        &self,
    ) -> PyResult<Vec<(PythonExpression, PythonExpression, usize)>> {
        Ok(as_univariate(&self.poly)?
            .isolate_real_root_intervals()
            .into_iter()
            .map(|(l, r, m)| (Atom::num(l).into(), Atom::num(r).into(), m))
            .collect())
    }

    /// Approximate all complex roots of a univariate polynomial, given a maximal number of iterations
    /// and a given tolerance. Returns the roots and their multiplicity.
    ///
    /// Computes using double-precision floating-point arithmetic unless `decimal_digit_precision`
    /// is provided, in which case it uses arbitrary precision and returns roots as
    /// `ComplexFloat` values.
    ///
    /// Examples
    /// --------
    ///
    /// >>> p = E('x^10+9x^7+4x^3+2x+1').to_polynomial()
    /// >>> for (r, m) in p.approximate_roots(1000, 1e-10):
    /// >>>     print(r, m)
    ///
    /// >>> p = E('x^2-2').to_polynomial()
    /// >>> for (r, m) in p.approximate_roots(1000, 1e-10, 100):
    /// >>>     print(r.real, r.imag, m)
    ///
    /// Parameters
    /// ----------
    /// max_iterations: int
    ///     The maximum number of iterations for the root finder.
    /// tolerance: float
    ///     The tolerance on a root `z`, relative to `max(1, abs(z))` and independent
    ///     of the scale of the coefficients.
    /// decimal_digit_precision: int | None
    ///     The decimal precision of the numerical type used for root finding.
    #[pyo3(signature = (max_iterations, tolerance, decimal_digit_precision = None))]
    #[gen_stub(override_return_type(
        type_repr = "list[tuple[complex, int]] | list[tuple[ComplexFloat, int]]"
    ))]
    pub fn approximate_roots(
        &self,
        max_iterations: usize,
        tolerance: f64,
        decimal_digit_precision: Option<u32>,
        py: Python,
    ) -> PyResult<Py<PyAny>> {
        let uni = as_univariate(&self.poly)?;

        let Some(decimal_digit_precision) = decimal_digit_precision else {
            let roots: Vec<_> = uni
                .approximate_roots::<F64>(max_iterations, &tolerance.into())
                .unwrap_or_else(|e| e)
                .into_iter()
                .map(|(r, p)| (PyComplex::from_doubles(py, r.re.to_f64(), r.im.to_f64()), p))
                .collect();

            return roots.into_py_any(py);
        };

        let prec = Float::decimal_digits_to_bits(decimal_digit_precision as f64)
            .map_err(exceptions::PyValueError::new_err)?;
        let tolerance = Float::with_val(prec, tolerance);

        uni.approximate_roots::<Float>(max_iterations, &tolerance)
            .unwrap_or_else(|e| e)
            .into_iter()
            .map(|(r, p)| (PythonMultiPrecisionComplex(r), p))
            .collect::<Vec<_>>()
            .into_py_any(py)
    }

    /// Convert the coefficients of the polynomial to a finite field with prime `prime`.
    ///
    /// Parameters
    /// ----------
    /// prime: int
    ///     The prime modulus of the target finite field.
    pub fn to_finite_field(&self, prime: u64, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if prime == 2 {
            PythonPrimeTwoPolynomial {
                poly: self.poly.map_coeff(|c| c.to_finite_field(&Z2), Z2.clone()),
            }
            .into_py_any(py)
        } else if prime < 3 || prime.is_multiple_of(2) {
            return Err(exceptions::PyValueError::new_err(
                "FiniteFieldPolynomial requires an odd modulus",
            ));
        } else {
            let f = Zp64::new(prime);
            PythonFiniteFieldPolynomial {
                poly: self.poly.map_coeff(|c| c.to_finite_field(&f), f.clone()),
            }
            .into_py_any(py)
        }
    }

    /// Compute the Groebner basis of a polynomial system.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// If `print_stats=True` intermediate statistics will be printed.
    ///
    /// By default, modular F4 checks the reconstructed basis against two
    /// fresh random primes. For exact results, use `certified=True` for
    /// certified modular F4 or `modular=False` for direct rational F4.
    ///
    /// Examples
    /// --------
    /// >>> basis = Polynomial.groebner_basis(
    /// >>>     [E("a b c d - 1").to_polynomial(),
    /// >>>     E("a b c + a b d + a c d + b c d").to_polynomial(),
    /// >>>     E("a b + b c + a d + c d").to_polynomial(),
    /// >>>     E("a + b + c + d").to_polynomial()],
    /// >>>     grevlex=True,
    /// >>>     print_stats=True
    /// >>> )
    /// >>> for p in basis:
    /// >>>     print(p)
    ///
    /// >>> ideal = [E("x^2-y").to_polynomial(), E("x*y-1").to_polynomial()]
    /// >>> lex = Polynomial.groebner_basis(ideal, grevlex=False, use_fglm=True)
    /// >>> checked = Polynomial.groebner_basis(ideal, verification_primes=4)
    /// >>> exact = Polynomial.groebner_basis(ideal, certified=True)
    /// >>> direct = Polynomial.groebner_basis(ideal, modular=False)
    ///
    /// Parameters
    /// ----------
    /// system: Sequence[Polynomial]
    ///     The equations or polynomials that define the system.
    /// grevlex: bool
    ///     Whether graded reverse lexicographic ordering should be used.
    /// print_stats: bool
    ///     Whether Groebner basis statistics should be printed during computation.
    /// modular: bool
    ///     Use modular F4 by default. Set `modular=False` for direct rational F4.
    /// certified: bool
    ///     Certify each reconstructed F4 batch over the rationals (default False).
    ///     Ignored when `modular=False`.
    /// verification_primes: int
    ///     Number of fresh primes used for probabilistic verification (default 2).
    ///     Must be positive. Ignored when `certified=True` or `modular=False`.
    /// use_fglm: bool
    ///     With `grevlex=False`, compute in grevlex order first and convert
    ///     to lex with FGLM for zero-dimensional systems. If conversion fails,
    ///     compute in lex order instead. Ignored when `grevlex=True`.
    #[pyo3(signature = (system, grevlex = true, print_stats = false, *, modular = true, certified = false, verification_primes = 2, use_fglm = false))]
    #[allow(clippy::too_many_arguments)]
    #[classmethod]
    pub fn groebner_basis(
        _cls: &Bound<'_, PyType>,
        system: Vec<Self>,
        grevlex: bool,
        print_stats: bool,
        modular: bool,
        certified: bool,
        verification_primes: isize,
        use_fglm: bool,
    ) -> PyResult<Vec<Self>> {
        if verification_primes < 1 {
            return Err(exceptions::PyValueError::new_err(
                "verification_primes must be positive",
            ));
        }
        Ok(detach(_cls.py(), || {
            compute_groebner_basis(
                system.into_iter().map(|p| p.poly),
                grevlex,
                GroebnerBasisOptions::new()
                    .modular(modular)
                    .certified(certified)
                    .verification_primes(verification_primes as usize)
                    .use_fglm(use_fglm)
                    .print_stats(print_stats),
            )
            .into_iter()
            .map(|poly| Self { poly })
            .collect()
        }))
    }

    /// Completely reduce the polynomial w.r.t. the polynomials `system`.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// Examples
    /// --------
    /// >>> E('y^2+x').to_polynomial().reduce([E('x').to_polynomial()])
    ///
    /// yields `y^2`
    ///
    /// Parameters
    /// ----------
    /// system: Sequence[Polynomial]
    ///     The polynomials that define the reducing set.
    /// grevlex: bool
    ///     Whether graded reverse lexicographic ordering should be used.
    #[pyo3(signature = (system, grevlex = true))]
    pub fn reduce(&self, system: Vec<Self>, grevlex: bool) -> Self {
        if grevlex {
            let p = self.poly.reorder::<GrevLexOrder>();
            let grevlex_ideal: Vec<_> = system
                .iter()
                .map(|p| p.poly.reorder::<GrevLexOrder>())
                .collect();

            let r = p.reduce(&grevlex_ideal);
            Self {
                poly: r.reorder::<LexOrder>(),
            }
        } else {
            let ideal: Vec<_> = system.into_iter().map(|p| p.poly).collect();
            Self {
                poly: self.poly.reduce(&ideal),
            }
        }
    }

    /// Integrate the polynomial in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.integrate(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to integrate.
    pub fn integrate(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.integrate(x),
        })
    }

    /// Convert the polynomial to an expression.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> e = E('x*y+2*x+x^2')
    /// >>> p = e.to_polynomial()
    /// >>> print(e - p.to_expression())
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        Ok(self.poly.to_expression().into())
    }

    /// Perform Newton interpolation in the variable `x` given the sample points
    /// `sample_points` and the values `values`.
    ///
    /// Examples
    /// --------
    /// >>> x, y = S('x', 'y')
    /// >>> a = Polynomial.interpolate(
    /// >>>         x, [4, 5], [(y**2+5).to_polynomial(), (y**3).to_polynomial()])
    /// >>> print(a)  # 25-5*x+5*y^2-y^2*x-4*y^3+y^3*x
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The interpolation variable.
    /// sample_points: Sequence[Expression | int]
    ///     The sample points used for interpolation.
    /// values: Sequence[Polynomial]
    ///     The values associated with the sample points.
    #[classmethod]
    pub fn interpolate(
        _cls: &Bound<'_, PyType>,
        x: PythonExpression,
        sample_points: Vec<ConvertibleToExpression>,
        values: Vec<PythonPolynomial>,
    ) -> PyResult<Self> {
        if values.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "Values must be provided".to_string(),
            ));
        }

        if sample_points.len() != values.len() {
            return Err(exceptions::PyValueError::new_err(
                "Sample points and values must have the same length".to_string(),
            ));
        }

        let var = x
            .expr
            .try_into()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;

        let sample_points: Vec<Rational> = sample_points
            .into_iter()
            .map(|x| {
                if let AtomView::Num(x) = x.to_expression().expr.as_view() {
                    match x.get_coeff_view() {
                        CoefficientView::Natural(r, d, 0, 1) => {
                            Ok(Rational::from_int_unchecked(r, d))
                        }
                        CoefficientView::Large(r, i) => {
                            if i.is_zero() {
                                Ok(r.to_rat())
                            } else {
                                Err(exceptions::PyValueError::new_err(
                                    "Sample points must be rational numbers".to_string(),
                                ))
                            }
                        }
                        _ => Err(exceptions::PyValueError::new_err(
                            "Sample points must be rational numbers".to_string(),
                        )),
                    }
                } else {
                    Err(exceptions::PyValueError::new_err(
                        "Sample points must be rational numbers".to_string(),
                    ))?
                }
            })
            .collect::<Result<_, _>>()?;

        let mut values: Vec<_> = values.into_iter().map(|x| x.poly).collect();

        // add the variable to all the polynomials
        for v in &mut values {
            v.add_variable(&var);
        }

        MultivariatePolynomial::unify_variables_list(&mut values);

        // find the index of the variable
        let index = values[0]
            .get_vars_ref()
            .iter()
            .position(|v| v == &var)
            .unwrap();

        Ok(Self {
            poly: MultivariatePolynomial::newton_interpolation(&sample_points, &values, index),
        })
    }

    #[doc = reconstruction::polynomial_reconstruct_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, verification_primes = 1, max_bad_primes = 0, max_primes = None, max_time = None, degree_race = true, degree_race_limit = None, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        verification_primes: i64,
        max_bad_primes: i64,
        max_primes: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes,
            max_bad_primes,
            max_primes,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints: None,
            output_denominator_hints: None,
            shared_denominator_groups: None,
            verify_on_image_primes: false,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let (poly, stats) = reconstruction::reconstruct::<
            MultivariatePolynomial<RationalField, u16>,
        >(py, &Q, &black_box, variables, settings, |py, poly| {
            Self { poly }.into_py_any(py)
        })?;
        reconstruction::output(py, Self { poly }, &stats, return_stats)
    }

    #[doc = reconstruction::polynomial_reconstruct_multiple_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, verification_primes = 1, max_bad_primes = 0, max_primes = None, max_time = None, degree_race = true, degree_race_limit = None, verify_on_image_primes = true, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_multiple(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        verification_primes: i64,
        max_bad_primes: i64,
        max_primes: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        verify_on_image_primes: bool,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes,
            max_bad_primes,
            max_primes,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints: None,
            output_denominator_hints: None,
            shared_denominator_groups: None,
            verify_on_image_primes,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let results = reconstruction::reconstruct_multiple::<
            MultivariatePolynomial<RationalField, u16>,
        >(py, &Q, &black_box, variables, settings, |py, poly| {
            Self { poly }.into_py_any(py)
        })?;
        reconstruction::multiple_output(py, results, |poly| Self { poly }, return_stats)
    }

    /// Convert the coefficients of the polynomial to a number field defined by the minimal polynomial `minimal_poly`.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> a = P('a').to_number_field(P('a^2-2'))
    /// >>> print(a * a)  # 2
    /// Parameters
    /// ----------
    /// minimal_poly: Polynomial
    ///     The minimal polynomial that defines the algebraic extension.
    pub fn to_number_field(&self, minimal_poly: Self) -> PyResult<PythonNumberFieldPolynomial> {
        let a = AlgebraicExtension::new(minimal_poly.poly.clone());
        let poly_nf = self.poly.to_number_field(&a);

        Ok(PythonNumberFieldPolynomial { poly: poly_nf })
    }

    /// Adjoin the coefficient ring of this polynomial `R[a]` with `b`, whose minimal polynomial
    /// is `R[a][b]` and form `R[b]`. Also return the new representation of `a` and `b`.
    ///
    /// `b`  must be irreducible over `R` and `R[a]`; this is not checked.
    ///
    /// If `new_symbol` is provided, the variable of the new extension will be renamed to it.
    /// Otherwise, the variable of the new extension will be the same as that of `b`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> sqrt2 = P('a^2-2')
    /// >>> sqrt23 = P('b^2-a-3')
    /// >>> (min_poly, rep2, rep23) = sqrt2.adjoin(sqrt23)
    /// >>>
    /// >>> # convert to number field
    /// >>> a = P('a^2+b').replace(S('b'), rep23).replace(S('a'), rep2).to_number_field(min_poly)
    ///
    /// Parameters
    /// ----------
    /// b: Polynomial
    ///     The polynomial that defines the extension to adjoin.
    /// new_symbol: Expression | None
    ///     The symbol chosen for the adjoined generator.
    #[pyo3(signature = (b, new_symbol = None))]
    pub fn adjoin(
        &self,
        b: Self,
        new_symbol: Option<PolyVariable>,
        py: Python<'_>,
    ) -> PyResult<(PythonPolynomial, PythonPolynomial, PythonPolynomial)> {
        let a = AlgebraicExtension::new(self.poly.clone());
        let bb = b.poly.to_number_field(&a);

        let (new_field, map1, map2) = detach(py, || {
            AlgebraicExtension::new(self.poly.clone()).adjoin(&bb, new_symbol)
        });

        Ok((
            Self {
                poly: new_field.poly().clone(),
            },
            PythonPolynomial {
                poly: map1.poly().clone(),
            },
            PythonPolynomial {
                poly: map2.poly().clone(),
            },
        ))
    }

    /// Find the minimal polynomial for the algebraic number represented by this polynomial
    /// expressed in the number field defined by `minimal_poly`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> (min_poly, rep2, rep23) = P('a^2-2').adjoin(P('b^2-3'))
    /// >>> rep2.simplify_algebraic_number(min_poly)
    ///
    /// Yields `b^2-2`.
    ///
    /// Parameters
    /// ----------
    /// minimal_poly: Polynomial
    ///     The minimal polynomial that defines the algebraic extension.
    pub fn simplify_algebraic_number(&self, minimal_poly: Self, py: Python<'_>) -> PyResult<Self> {
        let a = AlgebraicExtension::new(minimal_poly.poly);
        let m = a
            .try_element_from_polynomial(self.poly.clone())
            .map_err(|e| {
                exceptions::PyValueError::new_err(format!(
                    "Could not convert polynomial to algebraic number: {}",
                    e
                ))
            })?;
        let poly_nf = detach(py, || a.minimal_polynomial_of_element(&m));

        Ok(Self { poly: poly_nf })
    }
}

/// A Symbolica polynomial over finite fields.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "FiniteFieldPolynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonFiniteFieldPolynomial {
    pub poly: MultivariatePolynomial<Zp64, u16>,
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(&mut PythonFiniteFieldPolynomial = PythonFiniteFieldPolynomial);

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonFiniteFieldPolynomial {
    /// Invert a univariate polynomial modulo `x**order`, or return `None` for a zero constant term.
    pub fn inverse_mod_pow(&self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly.one(), &self.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Divide univariate polynomials modulo `x**order`, or return `None` if `den(0) == 0`.
    pub fn div_mod_pow(&self, den: &Self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly, &den.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Reconstruct a univariate rational function from coefficients below `x**order`.
    /// Return `(numerator, denominator, surplus)`, or `None` at order zero.
    /// The denominator has constant term one. Surplus counts unused orders.
    pub fn rational_reconstruct_mod_pow(
        &self,
        order: usize,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonFiniteFieldPolynomial>> {
        detach(py, || {
            PadeOrder::Adaptive(order).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compute the univariate Padé approximant with the given degree bounds,
    /// each between 0 and 65535. Use the first `deg_n + deg_d + 1` coefficients. Return
    /// `(numerator, denominator, surplus)`, or `None` if no denominator
    /// with constant term one satisfies the bounds.
    pub fn rational_approximant(
        &self,
        deg_n: u16,
        deg_d: u16,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonFiniteFieldPolynomial>> {
        detach(py, || {
            PadeOrder::Fixed(deg_n, deg_d).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonFiniteFieldPolynomial>>(py) else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };
        match op {
            CompareOp::Eq => match other {
                PolynomialOrInteger::Integer(i) => Ok(self.poly.is_constant()
                    && self.poly.get_constant() == self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly == p.poly),
            },
            CompareOp::Ne => match other {
                PolynomialOrInteger::Integer(i) => Ok(!self.poly.is_constant()
                    || self.poly.get_constant() != self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly != p.poly),
            },
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "Inequalities between polynomials are not allowed in {} {} {}",
                self.__str__()?,
                match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ge => ">=",
                    CompareOp::Gt => ">",
                    CompareOp::Le => "<=",
                    CompareOp::Lt => "<",
                    CompareOp::Ne => "!=",
                },
                match other {
                    PolynomialOrInteger::Integer(i) => i.to_string(),
                    PolynomialOrInteger::Polynomial(p) => p.__str__()?,
                }
            ))),
        }
    }

    /// Copy the polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Convert the polynomial into a human-readable string, with tunable settings.
    ///
    /// Examples
    /// --------
    /// >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
    /// >>> print(p.format(symmetric_representation_for_finite_field=True))
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            max_terms = None,
            custom_print_mode = None)
        )]
    pub fn format(
        &self,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
    ) -> PyResult<String> {
        Ok(self.poly.display_text(
            &display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            )
            .color_mode(ColorMode::Auto),
        ))
    }

    /// Convert the polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    pub fn __pow__(
        &self,
        exponent: usize,
        modulo: Option<i64>,
    ) -> PyResult<PythonFiniteFieldPolynomial> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        Ok(Self {
            poly: self.poly.pow(exponent),
        })
    }

    /// Convert the polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Get the number of terms.
    pub fn nterms(&self) -> usize {
        self.poly.nterms()
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_vars_ref() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Add two polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial | int
    ///     The right-hand-side operand.
    pub fn __add__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly + &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    /// Subtract polynomials `rhs` from `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial | int
    ///     The right-hand-side operand.
    pub fn __sub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly - &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().add_constant(
                    self.poly
                        .ring()
                        .neg(&self.poly.ring().element_from_integer(i)),
                ),
            }),
        }
    }

    /// Multiply two polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial | int
    ///     The right-hand-side operand.
    pub fn __mul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly * &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .mul_coeff(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __radd__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__add__(rhs)
    }

    pub fn __rsub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &p.poly - &self.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .neg()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __rmul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__mul__(rhs)
    }

    pub fn __floordiv__(&self, rhs: Self) -> PyResult<Self> {
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }

        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        let (q, _r) = self.poly.quot_rem(&rhs.poly, false);

        Ok(Self { poly: q })
    }

    /// Divide the polynomial `self` by `rhs` if possible, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial
    ///     The right-hand-side operand.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }
        self.poly
            .try_div(&rhs.poly)
            .map(|poly| Self { poly })
            .ok_or_else(|| {
                exceptions::PyValueError::new_err("The division has a nonzero remainder")
            })
    }

    pub fn unify_variables(&mut self, other: &mut Self) {
        self.poly.unify_variables(&mut other.poly);
    }

    pub fn __contains__(&self, var: &PythonExpression) -> bool {
        self.contains(var)
    }

    pub fn contains(&self, var: &PythonExpression) -> bool {
        if let Some(p) =
            self.poly
                .get_vars_ref()
                .iter()
                .position(|v| match (v, var.expr.as_view()) {
                    (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                    (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                    _ => false,
                })
        {
            self.poly.contains(p)
        } else {
            false
        }
    }

    pub fn degree(&self, var: &PythonExpression) -> PyResult<isize> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        Ok(self.poly.degree(x) as isize)
    }

    /// Reorder the polynomial in-place to use the given variable order.
    ///
    /// Parameters
    /// ----------
    /// order: Sequence[Expression]
    ///     The variables treated as polynomial variables, in the given order.
    pub fn reorder(&mut self, order: Vec<PythonExpression>) -> PyResult<()> {
        let vars: Vec<PolyVariable> = order
            .into_iter()
            .map(|x| x.expr.try_into())
            .collect::<Result<_, _>>()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;

        self.poly = self
            .poly
            .rearrange_with_growth(&vars)
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Divide `self` by `rhs`, returning the quotient and remainder.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial
    ///     The right-hand-side operand.
    pub fn quot_rem(
        &self,
        rhs: Self,
    ) -> PyResult<(PythonFiniteFieldPolynomial, PythonFiniteFieldPolynomial)> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            let (q, r) = self.poly.quot_rem(&rhs.poly, false);
            Ok((Self { poly: q }, Self { poly: r }))
        }
    }

    /// Negate the polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the remainder of the division of `self` by `rhs`.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial
    ///     The right-hand-side operand.
    pub fn __mod__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            Ok(Self {
                poly: self.poly.rem(&rhs.poly),
            })
        }
    }

    /// Compute the greatest common divisor (GCD) of two or more polynomials.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial
    ///     The right-hand-side operand.
    #[pyo3(signature = (*rhs))]
    pub fn gcd(
        &self,
        #[gen_stub(override_type(type_repr = "FiniteFieldPolynomial"))] rhs: &Bound<'_, PyTuple>,
    ) -> PyResult<Self> {
        let py = rhs.py();
        if rhs.len() == 1 {
            let rhs = rhs.get_item(0)?.extract::<Self>()?;
            if self.poly.ring() != rhs.poly.ring() {
                Err(exceptions::PyValueError::new_err(
                    "Polynomials have different rings".to_string(),
                ))
            } else {
                Ok(Self {
                    poly: detach(py, || self.poly.gcd(&rhs.poly)),
                })
            }
        } else {
            let mut args = vec![self.poly.clone()];
            for r in rhs.iter() {
                let p = r.extract::<Self>()?;
                if args[0].ring() != p.poly.ring() {
                    return Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ));
                }
                args.push(p.poly);
            }

            Ok(Self {
                poly: detach(py, || PolynomialGCD::gcd_multiple(args)),
            })
        }
    }

    /// Compute the extended GCD of two polynomials, yielding the GCD and the Bezout coefficients `s` and `t`
    /// such that `self * s + rhs * t = gcd(self, rhs)`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> E('(1+x)(20+x)').to_polynomial(modulus=5).extended_gcd(E('x^2+2').to_polynomial(modulus=5))
    ///
    /// yields `(1, 3+4*x, 3+x)`.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial
    ///     The right-hand-side operand.
    pub fn extended_gcd(
        &self,
        rhs: Self,
        py: Python<'_>,
    ) -> PyResult<(
        PythonFiniteFieldPolynomial,
        PythonFiniteFieldPolynomial,
        PythonFiniteFieldPolynomial,
    )> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        }

        if self.poly.variables() != rhs.poly.variables()
            || (0..self.poly.nvars())
                .filter(|i| self.poly.degree(*i) > 0 || rhs.poly.degree(*i) > 0)
                .count()
                > 1
        {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials are not univariate in the same variable".to_string(),
            ));
        }

        let (g, s, t) = detach(py, || self.poly.eea_univariate(&rhs.poly));
        Ok((Self { poly: g }, Self { poly: s }, Self { poly: t }))
    }

    /// Convert the polynomial to a polynomial with integer coefficients.
    ///
    /// Parameters
    /// ----------
    /// symmetric_representation: bool
    ///     Whether finite-field coefficients should use symmetric integer representatives.
    #[pyo3(signature = (symmetric_representation = true))]
    pub fn to_integer_polynomial(&self, symmetric_representation: bool) -> PythonPolynomial {
        PythonPolynomial {
            poly: if symmetric_representation {
                self.poly
                    .map_coeff(|x| self.poly.ring().to_symmetric_integer(x).into(), Q)
            } else {
                self.poly
                    .map_coeff(|x| self.poly.ring().to_integer(x).into(), Q)
            },
        }
    }

    /// Compute the resultant of two polynomials with respect to the variable `var`.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldPolynomial
    ///     The right-hand-side operand.
    /// var: Expression
    ///     The variable with respect to which the resultant is computed.
    pub fn resultant(&self, rhs: Self, var: PythonExpression, py: Python<'_>) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        if self.poly.get_vars_ref() == rhs.poly.get_vars_ref() {
            let self_uni = self.poly.to_univariate(x);
            let rhs_uni = rhs.poly.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();

            let self_uni = new_self.to_univariate(x);
            let rhs_uni = new_rhs.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        }
    }

    /// Compute the square-free factorization of the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
    /// >>> print('Square-free factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor_square_free():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor_square_free(&self, py: Python<'_>) -> Vec<(PythonFiniteFieldPolynomial, usize)> {
        detach(py, || self.poly.square_free_factorization())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Factorize the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
    /// >>> print('Factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor(&self, py: Python<'_>) -> Vec<(PythonFiniteFieldPolynomial, usize)> {
        detach(py, || self.poly.factor())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.derivative(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to differentiate.
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    pub fn get_modulus(&self) -> u64 {
        self.poly.ring().get_prime()
    }

    /// Make the polynomial monic, i.e., the polynomial
    /// with a leading coefficient of 1.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial().monic()
    /// >>> print(p)
    ///
    /// Yields `x^2+2*x+3`.
    pub fn monic(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_monic(),
        })
    }

    /// Get the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
    /// >>> print(p)
    ///
    /// Yields `3`.
    pub fn lcoeff(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.lcoeff().clone()),
        })
    }

    /// Get the coefficient list, optionally in the variables `vars`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> for n, pp in p.coefficient_list(x):
    /// >>>     print(n, pp)
    ///
    /// Parameters
    /// ----------
    /// vars: Expression | Sequence[Expression] | None
    ///     The variables with respect to which coefficients should be listed.
    #[pyo3(signature = (vars = None))]
    pub fn coefficient_list(
        &self,
        vars: Option<OneOrMultiple<PythonExpression>>,
    ) -> PyResult<Vec<(Vec<usize>, PythonFiniteFieldPolynomial)>> {
        if let Some(vv) = vars {
            let mut vars = vec![];

            for vvv in vv.to_iter() {
                let x = self
                    .poly
                    .get_vars_ref()
                    .iter()
                    .position(|v| match (v, vvv.expr.as_view()) {
                        (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                        (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => {
                            f.as_view() == a
                        }
                        _ => false,
                    })
                    .ok_or(exceptions::PyValueError::new_err(format!(
                        "Variable {} not found in polynomial",
                        vvv.__str__()?
                    )))?;

                vars.push(x);
            }

            if vars.is_empty() {
                return Ok(self
                    .poly
                    .into_iter()
                    .map(|t| {
                        (
                            t.exponents.iter().map(|x| *x as usize).collect(),
                            Self {
                                poly: self.poly.constant(*t.coefficient),
                            },
                        )
                    })
                    .collect());
            }

            if vars.len() == 1 {
                return Ok(self
                    .poly
                    .to_univariate_polynomial_list(vars[0])
                    .into_iter()
                    .map(|(f, p)| (vec![p as usize], Self { poly: f }))
                    .collect());
            }

            // sort the exponents wrt the var map
            let mut r: Vec<(Vec<_>, _)> = self
                .poly
                .to_multivariate_polynomial_list(&vars, true)
                .into_iter()
                .map(|(f, p)| {
                    (
                        vars.iter().map(|v| f[*v] as usize).collect(),
                        Self { poly: p },
                    )
                })
                .collect();
            r.sort_by(|a, b| a.0.cmp(&b.0));

            Ok(r)
        } else {
            Ok(self
                .poly
                .into_iter()
                .map(|t| {
                    (
                        t.exponents.iter().map(|x| *x as usize).collect(),
                        Self {
                            poly: self.poly.constant(*t.coefficient),
                        },
                    )
                })
                .collect())
        }
    }

    /// Evaluate the polynomial at point `values`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> P('x*y+2*x+x^2', modulus=5).evaluate([2, 3])
    ///
    /// Yields `4`.
    ///
    /// Parameters
    /// ----------
    /// values: Sequence[int]
    ///     The input value.
    pub fn evaluate(&self, values: Vec<Integer>) -> PyResult<Integer> {
        if values.len() != self.poly.get_vars_ref().len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Expected {} values, got {}",
                self.poly.get_vars_ref().len(),
                values.len()
            )));
        }

        let input = values
            .into_iter()
            .map(|x| self.poly.ring().element_from_integer(x))
            .collect::<Vec<_>>();

        let r = self.poly.replace_all(&input);

        Ok(self.poly.ring().to_integer(&r))
    }

    /// Replace the variable `x` with a polynomial `v`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> r = E('y+1').to_polynomial()
    /// >>> p.replace(S('x'), r)
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable to replace.
    /// v: FiniteFieldPolynomial | int
    ///     The polynomial or scalar value that should replace `x`.
    pub fn replace(&self, x: PythonExpression, v: PolynomialOrInteger<Self>) -> PyResult<Self> {
        let id = match x.expr.as_view() {
            AtomView::Var(x) => x.get_symbol(),
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Derivative must be taken wrt a variable",
                ));
            }
        };

        let v = match v {
            PolynomialOrInteger::Polynomial(p) => p.poly,
            PolynomialOrInteger::Integer(i) => {
                self.poly.constant(self.poly.ring().element_from_integer(i))
            }
        };

        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|x| match x {
                PolyVariable::Symbol(y) => *y == id,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        if self.poly.get_vars_ref() == v.get_vars_ref() {
            Ok(Self {
                poly: self.poly.replace_with_poly(x, &v),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = v.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();
            Ok(Self {
                poly: new_self.replace_with_poly(x, &new_rhs),
            })
        }
    }

    /// Compute the Groebner basis of a polynomial system.
    ///
    /// Examples
    /// --------
    /// >>> basis = Polynomial.groebner_basis(
    /// >>>     [E("a b c d - 1").to_polynomial(),
    /// >>>     E("a b c + a b d + a c d + b c d").to_polynomial(),
    /// >>>     E("a b + b c + a d + c d").to_polynomial(),
    /// >>>     E("a + b + c + d").to_polynomial()],
    /// >>>     grevlex=True,
    /// >>>     print_stats=True
    /// >>> )
    /// >>> for p in basis:
    /// >>>     print(p)
    ///
    /// Parameters
    /// ----------
    /// grevlex: bool
    ///     If `True`, reverse graded lexicographical ordering is used, otherwise the ordering is lexicographical.
    /// print_stats: bool
    ///     If `True`, intermediate statistics will be printed.
    /// use_fglm: bool
    ///     With `grevlex=False`, compute in grevlex order first and convert
    ///     to lex with FGLM for zero-dimensional systems. If conversion fails,
    ///     compute in lex order instead. Ignored when `grevlex=True`.
    #[pyo3(signature = (system, grevlex = true, print_stats = false, *, use_fglm = false))]
    #[classmethod]
    pub fn groebner_basis(
        _cls: &Bound<'_, PyType>,
        system: Vec<Self>,
        grevlex: bool,
        print_stats: bool,
        use_fglm: bool,
    ) -> Vec<Self> {
        detach(_cls.py(), || {
            compute_groebner_basis(
                system.into_iter().map(|p| p.poly),
                grevlex,
                GroebnerBasisOptions::new()
                    .use_fglm(use_fglm)
                    .print_stats(print_stats),
            )
            .into_iter()
            .map(|poly| Self { poly })
            .collect()
        })
    }

    /// Completely reduce the polynomial w.r.t. the polynomials `system`.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// Examples
    /// --------
    /// >>> E('y^2+x').to_polynomial().reduce([E('x').to_polynomial()])
    ///
    /// yields `y^2`
    ///
    /// Parameters
    /// ----------
    /// system: Sequence[Polynomial]
    ///     The polynomials that define the reducing set.
    /// grevlex: bool
    ///     Whether graded reverse lexicographic ordering should be used.
    #[pyo3(signature = (system, grevlex = true))]
    pub fn reduce(&self, system: Vec<Self>, grevlex: bool) -> Self {
        if grevlex {
            let p = self.poly.reorder::<GrevLexOrder>();
            let grevlex_ideal: Vec<_> = system
                .iter()
                .map(|p| p.poly.reorder::<GrevLexOrder>())
                .collect();

            let r = p.reduce(&grevlex_ideal);
            Self {
                poly: r.reorder::<LexOrder>(),
            }
        } else {
            let ideal: Vec<_> = system.into_iter().map(|p| p.poly).collect();
            Self {
                poly: self.poly.reduce(&ideal),
            }
        }
    }

    /// Integrate the polynomial in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.integrate(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to integrate.
    pub fn integrate(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.integrate(x),
        })
    }

    /// Parse a polynomial with integer coefficients from a string.
    /// The input must be written in an expanded format and a list of all
    /// the variables must be provided.
    ///
    /// If these requirements are too strict, use `Expression.to_polynomial()` or
    /// `RationalPolynomial.parse()` instead.
    ///
    /// Examples
    /// --------
    /// >>> e = FiniteFieldPolynomial.parse('18*x^2+y+y*4', ['x', 'y'], 17)
    ///
    /// Parameters
    /// ----------
    /// arg: str
    ///     The input value.
    /// vars: Sequence[str]
    ///     The variables treated as polynomial variables, in the given order.
    /// prime: int
    ///     The prime modulus of the finite field.
    /// default_namespace: str | None
    ///     The namespace assumed for unqualified symbols during parsing.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the input is not a valid Symbolica polynomial.
    #[pyo3(signature = (arg, vars, prime, default_namespace = None))]
    #[classmethod]
    pub fn parse(
        _cls: &Bound<'_, PyType>,
        py: Python,
        arg: &str,
        vars: Vec<PyBackedStr>,
        prime: u64,
        default_namespace: Option<String>,
    ) -> PyResult<Self> {
        let mut var_map: Vec<PolyVariable> = vec![];
        let mut var_name_map = vec![];

        let namespace = DefaultNamespace {
            namespace: if let Some(ns) = default_namespace {
                ns.into()
            } else {
                get_namespace(py)?.into()
            },
            data: "",
            file: "".into(),
            line: 0,
        };

        for v in vars {
            let id = SymbolBuilder::new(namespace.attach_namespace(&v))
                .build()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            var_map.push(id.into());
            var_name_map.push((*v).into());
        }

        if prime < 3 || prime.is_multiple_of(2) {
            return Err(exceptions::PyValueError::new_err(
                "FiniteFieldPolynomial requires an odd prime modulus greater than 2",
            ));
        }

        let e = Token::parse(arg, ParseSettings::polynomial())
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?
            .to_polynomial(&Zp64::new(prime), &Arc::new(var_map), &var_name_map)
            .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;

        Ok(Self { poly: e })
    }

    #[doc = reconstruction::finite_field_polynomial_reconstruct_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, prime, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, max_time = None, degree_race = true, degree_race_limit = None, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        prime: u64,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let field = reconstruction::prime_field(prime)?;
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes: 1,
            max_bad_primes: 0,
            max_primes: None,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints: None,
            output_denominator_hints: None,
            shared_denominator_groups: None,
            verify_on_image_primes: false,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let (poly, stats) = reconstruction::reconstruct::<MultivariatePolynomial<Zp64, u16>>(
            py,
            &field,
            &black_box,
            variables,
            settings,
            |py, poly| Self { poly }.into_py_any(py),
        )?;
        reconstruction::output(py, Self { poly }, &stats, return_stats)
    }

    #[doc = reconstruction::finite_field_polynomial_reconstruct_multiple_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, prime, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, max_time = None, degree_race = true, degree_race_limit = None, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_multiple(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        prime: u64,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let field = reconstruction::prime_field(prime)?;
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes: 1,
            max_bad_primes: 0,
            max_primes: None,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints: None,
            output_denominator_hints: None,
            shared_denominator_groups: None,
            verify_on_image_primes: false,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let results = reconstruction::reconstruct_multiple::<MultivariatePolynomial<Zp64, u16>>(
            py,
            &field,
            &black_box,
            variables,
            settings,
            |py, poly| Self { poly }.into_py_any(py),
        )?;
        reconstruction::multiple_output(py, results, |poly| Self { poly }, return_stats)
    }

    /// Convert the polynomial to an expression.
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        let p = self
            .poly
            .map_coeff(|x| self.poly.ring().to_symmetric_integer(x), Z);

        Ok(p.to_expression().into())
    }

    /// Convert the coefficients of the polynomial to a Galois field defined by the minimal polynomial `minimal_poly`.
    ///
    /// Parameters
    /// ----------
    /// minimal_poly: FiniteFieldPolynomial
    ///     The minimal polynomial that defines the algebraic extension.
    pub fn to_galois_field(&self, minimal_poly: Self) -> PyResult<PythonGaloisFieldPolynomial> {
        if self.poly.ring() != minimal_poly.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different moduli".to_string(),
            ));
        }

        let a = AlgebraicExtension::new(minimal_poly.poly.clone());
        let poly_nf = self.poly.to_number_field(&a);

        Ok(PythonGaloisFieldPolynomial { poly: poly_nf })
    }

    /// Adjoin the coefficient ring of this polynomial `R[a]` with `b`, whose minimal polynomial
    /// is `R[a][b]` and form `R[b]`. Also return the new representation of `a` and `b`.
    ///
    /// `b`  must be irreducible over `R` and `R[a]`; this is not checked.
    ///
    /// If `new_symbol` is provided, the variable of the new extension will be renamed to it.
    /// Otherwise, the variable of the new extension will be the same as that of `b`.
    ///
    /// Parameters
    /// ----------
    /// b: FiniteFieldPolynomial
    ///     The finite-field polynomial that defines the extension to adjoin.
    /// new_symbol: Expression | None
    ///     The symbol chosen for the adjoined generator.
    #[pyo3(signature = (b, new_symbol = None))]
    pub fn adjoin(
        &self,
        b: Self,
        new_symbol: Option<PolyVariable>,
        py: Python<'_>,
    ) -> PyResult<(
        PythonFiniteFieldPolynomial,
        PythonFiniteFieldPolynomial,
        PythonFiniteFieldPolynomial,
    )> {
        if self.poly.ring() != b.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different moduli".to_string(),
            ));
        }

        let a = AlgebraicExtension::new(self.poly.clone());
        let bb = b.poly.to_number_field(&a);

        let (new_field, map1, map2) = detach(py, || {
            AlgebraicExtension::new(self.poly.clone()).adjoin(&bb, new_symbol)
        });

        Ok((
            Self {
                poly: new_field.poly().clone(),
            },
            Self {
                poly: map1.poly().clone(),
            },
            Self {
                poly: map2.poly().clone(),
            },
        ))
    }

    /// Find the minimal polynomial for the algebraic number represented by this polynomial
    /// expressed in the number field defined by `minimal_poly`.
    ///
    /// Parameters
    /// ----------
    /// minimal_poly: FiniteFieldPolynomial
    ///     The minimal polynomial that defines the algebraic extension.
    pub fn simplify_algebraic_number(&self, minimal_poly: Self, py: Python<'_>) -> PyResult<Self> {
        let a = AlgebraicExtension::new(minimal_poly.poly);
        let m = a
            .try_element_from_polynomial(self.poly.clone())
            .map_err(|e| {
                exceptions::PyValueError::new_err(format!(
                    "Could not convert polynomial to algebraic number: {}",
                    e
                ))
            })?;
        let poly_nf = detach(py, || a.minimal_polynomial_of_element(&m));

        Ok(Self { poly: poly_nf })
    }
}

/// A Symbolica polynomial over Galois fields.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "PrimeTwoPolynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonPrimeTwoPolynomial {
    pub poly: MultivariatePolynomial<Z2, u16>,
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(&mut PythonPrimeTwoPolynomial = PythonPrimeTwoPolynomial);

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonPrimeTwoPolynomial {
    /// Invert a univariate polynomial modulo `x**order`, or return `None` for a zero constant term.
    pub fn inverse_mod_pow(&self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly.one(), &self.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Divide univariate polynomials modulo `x**order`, or return `None` if `den(0) == 0`.
    pub fn div_mod_pow(&self, den: &Self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly, &den.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Reconstruct a univariate rational function from coefficients below `x**order`.
    /// Return `(numerator, denominator, surplus)`, or `None` at order zero.
    /// The denominator has constant term one. Surplus counts unused orders.
    pub fn rational_reconstruct_mod_pow(
        &self,
        order: usize,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonPrimeTwoPolynomial>> {
        detach(py, || {
            PadeOrder::Adaptive(order).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compute the univariate Padé approximant with the given degree bounds,
    /// each between 0 and 65535. Use the first `deg_n + deg_d + 1` coefficients. Return
    /// `(numerator, denominator, surplus)`, or `None` if no denominator
    /// with constant term one satisfies the bounds.
    pub fn rational_approximant(
        &self,
        deg_n: u16,
        deg_d: u16,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonPrimeTwoPolynomial>> {
        detach(py, || {
            PadeOrder::Fixed(deg_n, deg_d).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonPrimeTwoPolynomial>>(py) else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };
        match op {
            CompareOp::Eq => match other {
                PolynomialOrInteger::Integer(i) => Ok(self.poly.is_constant()
                    && self.poly.get_constant() == self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly == p.poly),
            },
            CompareOp::Ne => match other {
                PolynomialOrInteger::Integer(i) => Ok(!self.poly.is_constant()
                    || self.poly.get_constant() != self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly != p.poly),
            },
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "Inequalities between polynomials are not allowed in {} {} {}",
                self.__str__()?,
                match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ge => ">=",
                    CompareOp::Gt => ">",
                    CompareOp::Le => "<=",
                    CompareOp::Lt => "<",
                    CompareOp::Ne => "!=",
                },
                match other {
                    PolynomialOrInteger::Integer(i) => i.to_string(),
                    PolynomialOrInteger::Polynomial(p) => p.__str__()?,
                }
            ))),
        }
    }

    /// Copy the polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Convert the polynomial into a human-readable string, with tunable settings.
    ///
    /// Examples
    /// --------
    /// >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
    /// >>> print(p.format(symmetric_representation_for_finite_field=True))
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            max_terms = None,
            custom_print_mode = None)
    )]
    pub fn format(
        &self,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
    ) -> PyResult<String> {
        Ok(self.poly.display_text(
            &display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            )
            .color_mode(ColorMode::Auto),
        ))
    }

    /// Convert the polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    pub fn __pow__(
        &self,
        exponent: usize,
        modulo: Option<i64>,
    ) -> PyResult<PythonPrimeTwoPolynomial> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        Ok(Self {
            poly: self.poly.pow(exponent),
        })
    }

    /// Convert the polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Get the number of terms.
    pub fn nterms(&self) -> usize {
        self.poly.nterms()
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_vars_ref() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Add two polynomials `self and `rhs`, returning the result.
    pub fn __add__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly + &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    /// Subtract polynomials `rhs` from `self`, returning the result.
    pub fn __sub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly - &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().add_constant(
                    self.poly
                        .ring()
                        .neg(&self.poly.ring().element_from_integer(i)),
                ),
            }),
        }
    }

    /// Multiply two polynomials `self and `rhs`, returning the result.
    pub fn __mul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly * &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .mul_coeff(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __radd__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__add__(rhs)
    }

    pub fn __rsub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &p.poly - &self.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .neg()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __rmul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__mul__(rhs)
    }

    pub fn __floordiv__(&self, rhs: Self) -> PyResult<Self> {
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }

        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        let (q, _r) = self.poly.quot_rem(&rhs.poly, false);

        Ok(Self { poly: q })
    }

    /// Divide the polynomial `self` by `rhs` if possible, returning the result.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }
        self.poly
            .try_div(&rhs.poly)
            .map(|poly| Self { poly })
            .ok_or_else(|| {
                exceptions::PyValueError::new_err("The division has a nonzero remainder")
            })
    }

    pub fn unify_variables(&mut self, other: &mut Self) {
        self.poly.unify_variables(&mut other.poly);
    }

    pub fn __contains__(&self, var: &PythonExpression) -> bool {
        self.contains(var)
    }

    pub fn contains(&self, var: &PythonExpression) -> bool {
        if let Some(p) =
            self.poly
                .get_vars_ref()
                .iter()
                .position(|v| match (v, var.expr.as_view()) {
                    (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                    (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                    _ => false,
                })
        {
            self.poly.contains(p)
        } else {
            false
        }
    }

    pub fn degree(&self, var: &PythonExpression) -> PyResult<isize> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        Ok(self.poly.degree(x) as isize)
    }

    /// Set a new variable ordering for the polynomial.
    /// This can be used to introduce new variables as well.
    pub fn reorder(&mut self, order: Vec<PythonExpression>) -> PyResult<()> {
        let vars: Vec<PolyVariable> = order
            .into_iter()
            .map(|x| x.expr.try_into())
            .collect::<Result<_, _>>()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        self.poly = self
            .poly
            .rearrange_with_growth(&vars)
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Divide `self` by `rhs`, returning the quotient and remainder.
    pub fn quot_rem(
        &self,
        rhs: Self,
    ) -> PyResult<(PythonPrimeTwoPolynomial, PythonPrimeTwoPolynomial)> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            let (q, r) = self.poly.quot_rem(&rhs.poly, false);
            Ok((Self { poly: q }, Self { poly: r }))
        }
    }

    /// Negate the polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the remainder `self % rhs.
    pub fn __mod__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            Ok(Self {
                poly: self.poly.rem(&rhs.poly),
            })
        }
    }

    /// Compute the greatest common divisor (GCD) of two polynomials.
    /// Compute the greatest common divisor (GCD) of two or more polynomials.
    #[pyo3(signature = (*rhs))]
    pub fn gcd(
        &self,
        #[gen_stub(override_type(type_repr = "FiniteFieldPolynomial"))] rhs: &Bound<'_, PyTuple>,
    ) -> PyResult<Self> {
        let py = rhs.py();
        if rhs.len() == 1 {
            let rhs = rhs.get_item(0)?.extract::<Self>()?;

            Ok(Self {
                poly: detach(py, || self.poly.gcd(&rhs.poly)),
            })
        } else {
            let mut args = vec![self.poly.clone()];
            for r in rhs.iter() {
                let p = r.extract::<Self>()?;

                args.push(p.poly);
            }

            Ok(Self {
                poly: detach(py, || PolynomialGCD::gcd_multiple(args)),
            })
        }
    }

    /// Compute the resultant of two polynomials with respect to the variable `var`.
    pub fn resultant(&self, rhs: Self, var: PythonExpression, py: Python<'_>) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        if self.poly.get_vars_ref() == rhs.poly.get_vars_ref() {
            let self_uni = self.poly.to_univariate(x);
            let rhs_uni = rhs.poly.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();

            let self_uni = new_self.to_univariate(x);
            let rhs_uni = new_rhs.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        }
    }

    /// Compute the square-free factorization of the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
    /// >>> print('Square-free factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor_square_free():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor_square_free(&self, py: Python<'_>) -> Vec<(PythonPrimeTwoPolynomial, usize)> {
        detach(py, || self.poly.square_free_factorization())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Factorize the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
    /// >>> print('Factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor(&self, py: Python<'_>) -> Vec<(PythonPrimeTwoPolynomial, usize)> {
        detach(py, || self.poly.factor())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.derivative(x))
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    /// Make the polynomial monic, i.e., divide by the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('6x^2+3x+9').to_polynomial().monic()
    /// >>> print(p)
    ///
    /// Yields `x^2+1/2*x+3/2`.
    pub fn monic(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_monic(),
        })
    }

    /// Get the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
    /// >>> print(p)
    ///
    /// Yields `3`.
    pub fn lcoeff(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.lcoeff().clone()),
        })
    }

    /// Get the coefficient list, optionally in the variables `vars`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> for n, pp in p.coefficient_list(x):
    /// >>>     print(n, pp)
    #[pyo3(signature = (vars = None))]
    pub fn coefficient_list(
        &self,
        vars: Option<OneOrMultiple<PythonExpression>>,
    ) -> PyResult<Vec<(Vec<usize>, PythonPrimeTwoPolynomial)>> {
        if let Some(vv) = vars {
            let mut vars = vec![];

            for vvv in vv.to_iter() {
                let x = self
                    .poly
                    .get_vars_ref()
                    .iter()
                    .position(|v| match (v, vvv.expr.as_view()) {
                        (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                        (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => {
                            f.as_view() == a
                        }
                        _ => false,
                    })
                    .ok_or(exceptions::PyValueError::new_err(format!(
                        "Variable {} not found in polynomial",
                        vvv.__str__()?
                    )))?;

                vars.push(x);
            }

            if vars.is_empty() {
                return Ok(self
                    .poly
                    .into_iter()
                    .map(|t| {
                        (
                            t.exponents.iter().map(|x| *x as usize).collect(),
                            Self {
                                poly: self.poly.constant(*t.coefficient),
                            },
                        )
                    })
                    .collect());
            }

            if vars.len() == 1 {
                return Ok(self
                    .poly
                    .to_univariate_polynomial_list(vars[0])
                    .into_iter()
                    .map(|(f, p)| (vec![p as usize], Self { poly: f }))
                    .collect());
            }

            // sort the exponents wrt the var map
            let mut r: Vec<(Vec<_>, _)> = self
                .poly
                .to_multivariate_polynomial_list(&vars, true)
                .into_iter()
                .map(|(f, p)| {
                    (
                        vars.iter().map(|v| f[*v] as usize).collect(),
                        Self { poly: p },
                    )
                })
                .collect();
            r.sort_by(|a, b| a.0.cmp(&b.0));

            Ok(r)
        } else {
            Ok(self
                .poly
                .into_iter()
                .map(|t| {
                    (
                        t.exponents.iter().map(|x| *x as usize).collect(),
                        Self {
                            poly: self.poly.constant(*t.coefficient),
                        },
                    )
                })
                .collect())
        }
    }

    /// Evaluate the polynomial at the given values.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial(modulus=5)
    /// >>> print(p.evaluate([2, 3]))
    /// 4
    pub fn evaluate(&self, values: Vec<Integer>) -> PyResult<Integer> {
        if values.len() != self.poly.get_vars_ref().len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Expected {} values, got {}",
                self.poly.get_vars_ref().len(),
                values.len()
            )));
        }

        let input = values
            .into_iter()
            .map(|x| self.poly.ring().element_from_integer(x))
            .collect::<Vec<_>>();

        let r = self.poly.replace_all(&input);

        Ok(self.poly.ring().to_integer(&r))
    }

    /// Replace the variable `x` with a polynomial `v`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> r = E('y+1').to_polynomial()
    /// >>> p.replace(x, r)
    pub fn replace(&self, x: PythonExpression, v: PolynomialOrInteger<Self>) -> PyResult<Self> {
        let id = match x.expr.as_view() {
            AtomView::Var(x) => x.get_symbol(),
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Derivative must be taken wrt a variable",
                ));
            }
        };

        let v = match v {
            PolynomialOrInteger::Polynomial(p) => p.poly,
            PolynomialOrInteger::Integer(i) => {
                self.poly.constant(self.poly.ring().element_from_integer(i))
            }
        };

        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|x| match x {
                PolyVariable::Symbol(y) => *y == id,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        if self.poly.get_vars_ref() == v.get_vars_ref() {
            Ok(Self {
                poly: self.poly.replace_with_poly(x, &v),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = v;
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();
            Ok(Self {
                poly: new_self.replace_with_poly(x, &new_rhs),
            })
        }
    }

    /// Compute the Groebner basis of a polynomial system.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// If `print_stats=True` intermediate statistics will be printed.
    ///
    /// Parameters
    /// ----------
    /// use_fglm: bool
    ///     With `grevlex=False`, compute in grevlex order first and convert
    ///     to lex with FGLM for zero-dimensional systems. If conversion fails,
    ///     compute in lex order instead. Ignored when `grevlex=True`.
    #[pyo3(signature = (system, grevlex = true, print_stats = false, *, use_fglm = false))]
    #[classmethod]
    pub fn groebner_basis(
        _cls: &Bound<'_, PyType>,
        system: Vec<Self>,
        grevlex: bool,
        print_stats: bool,
        use_fglm: bool,
    ) -> Vec<Self> {
        detach(_cls.py(), || {
            compute_groebner_basis(
                system.into_iter().map(|p| p.poly),
                grevlex,
                GroebnerBasisOptions::new()
                    .use_fglm(use_fglm)
                    .print_stats(print_stats),
            )
            .into_iter()
            .map(|poly| Self { poly })
            .collect()
        })
    }

    /// Completely reduce the polynomial w.r.t. the polynomials `system`.
    /// For example reducing `f=y^2+x` by `g=[x]` yields `y^2`.
    #[pyo3(signature = (system, grevlex = true))]
    pub fn reduce(&self, system: Vec<Self>, grevlex: bool) -> Self {
        if grevlex {
            let p = self.poly.reorder::<GrevLexOrder>();
            let grevlex_ideal: Vec<_> = system
                .iter()
                .map(|p| p.poly.reorder::<GrevLexOrder>())
                .collect();

            let r = p.reduce(&grevlex_ideal);
            Self {
                poly: r.reorder::<LexOrder>(),
            }
        } else {
            let ideal: Vec<_> = system.into_iter().map(|p| p.poly).collect();
            Self {
                poly: self.poly.reduce(&ideal),
            }
        }
    }

    /// Integrate the polynomial in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.integrate(x))
    pub fn integrate(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.integrate(x),
        })
    }

    /// Convert the polynomial to an expression.
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        let p = self
            .poly
            .map_coeff(|c| (*c as i64).into(), IntegerRing::new());

        Ok(p.to_expression().into())
    }
}

/// A Symbolica polynomial over Z2 Galois fields.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "GaloisFieldPrimeTwoPolynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonGaloisFieldPrimeTwoPolynomial {
    pub poly: MultivariatePolynomial<AlgebraicExtension<Z2>, u16>,
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(&mut PythonGaloisFieldPrimeTwoPolynomial = PythonGaloisFieldPrimeTwoPolynomial);

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonGaloisFieldPrimeTwoPolynomial {
    /// Invert a univariate polynomial modulo `x**order`, or return `None` for a zero constant term.
    pub fn inverse_mod_pow(&self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly.one(), &self.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Divide univariate polynomials modulo `x**order`, or return `None` if `den(0) == 0`.
    pub fn div_mod_pow(&self, den: &Self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly, &den.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Reconstruct a univariate rational function from coefficients below `x**order`.
    /// Return `(numerator, denominator, surplus)`, or `None` at order zero.
    /// The denominator has constant term one. Surplus counts unused orders.
    pub fn rational_reconstruct_mod_pow(
        &self,
        order: usize,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonGaloisFieldPrimeTwoPolynomial>> {
        detach(py, || {
            PadeOrder::Adaptive(order).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compute the univariate Padé approximant with the given degree bounds,
    /// each between 0 and 65535. Use the first `deg_n + deg_d + 1` coefficients. Return
    /// `(numerator, denominator, surplus)`, or `None` if no denominator
    /// with constant term one satisfies the bounds.
    pub fn rational_approximant(
        &self,
        deg_n: u16,
        deg_d: u16,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonGaloisFieldPrimeTwoPolynomial>> {
        detach(py, || {
            PadeOrder::Fixed(deg_n, deg_d).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonGaloisFieldPrimeTwoPolynomial>>(py)
        else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };
        match op {
            CompareOp::Eq => match other {
                PolynomialOrInteger::Integer(i) => Ok(self.poly.is_constant()
                    && self.poly.get_constant() == self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly == p.poly),
            },
            CompareOp::Ne => match other {
                PolynomialOrInteger::Integer(i) => Ok(!self.poly.is_constant()
                    || self.poly.get_constant() != self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly != p.poly),
            },
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "Inequalities between polynomials are not allowed in {} {} {}",
                self.__str__()?,
                match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ge => ">=",
                    CompareOp::Gt => ">",
                    CompareOp::Le => "<=",
                    CompareOp::Lt => "<",
                    CompareOp::Ne => "!=",
                },
                match other {
                    PolynomialOrInteger::Integer(i) => i.to_string(),
                    PolynomialOrInteger::Polynomial(p) => p.__str__()?,
                }
            ))),
        }
    }

    /// Copy the polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Convert the polynomial into a human-readable string, with tunable settings.
    ///
    /// Examples
    /// --------
    /// >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
    /// >>> print(p.format(symmetric_representation_for_finite_field=True))
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            max_terms = None,
            custom_print_mode = None)
    )]
    pub fn format(
        &self,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
    ) -> PyResult<String> {
        Ok(self.poly.display_text(
            &display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            )
            .color_mode(ColorMode::Auto),
        ))
    }

    /// Convert the polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    pub fn __pow__(
        &self,
        exponent: usize,
        modulo: Option<i64>,
    ) -> PyResult<PythonGaloisFieldPrimeTwoPolynomial> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        Ok(Self {
            poly: self.poly.pow(exponent),
        })
    }

    /// Convert the polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Get the number of terms.
    pub fn nterms(&self) -> usize {
        self.poly.nterms()
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_vars_ref() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Add two polynomials `self and `rhs`, returning the result.
    pub fn __add__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly + &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    /// Subtract polynomials `rhs` from `self`, returning the result.
    pub fn __sub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly - &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().add_constant(
                    self.poly
                        .ring()
                        .neg(&self.poly.ring().element_from_integer(i)),
                ),
            }),
        }
    }

    /// Multiply two polynomials `self and `rhs`, returning the result.
    pub fn __mul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly * &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .mul_coeff(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __radd__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__add__(rhs)
    }

    pub fn __rsub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &p.poly - &self.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .neg()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __rmul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__mul__(rhs)
    }

    pub fn __floordiv__(&self, rhs: Self) -> PyResult<Self> {
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }

        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        let (q, _r) = self.poly.quot_rem(&rhs.poly, false);

        Ok(Self { poly: q })
    }

    /// Divide the polynomial `self` by `rhs` if possible, returning the result.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }
        self.poly
            .try_div(&rhs.poly)
            .map(|poly| Self { poly })
            .ok_or_else(|| {
                exceptions::PyValueError::new_err("The division has a nonzero remainder")
            })
    }

    pub fn unify_variables(&mut self, other: &mut Self) {
        self.poly.unify_variables(&mut other.poly);
    }

    pub fn __contains__(&self, var: &PythonExpression) -> bool {
        self.contains(var)
    }

    pub fn contains(&self, var: &PythonExpression) -> bool {
        if let Some(p) =
            self.poly
                .get_vars_ref()
                .iter()
                .position(|v| match (v, var.expr.as_view()) {
                    (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                    (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                    _ => false,
                })
        {
            self.poly.contains(p)
        } else {
            false
        }
    }

    pub fn degree(&self, var: &PythonExpression) -> PyResult<isize> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        Ok(self.poly.degree(x) as isize)
    }

    /// Set a new variable ordering for the polynomial.
    /// This can be used to introduce new variables as well.
    pub fn reorder(&mut self, order: Vec<PythonExpression>) -> PyResult<()> {
        let vars: Vec<PolyVariable> = order
            .into_iter()
            .map(|x| x.expr.try_into())
            .collect::<Result<_, _>>()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        self.poly = self
            .poly
            .rearrange_with_growth(&vars)
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Divide `self` by `rhs`, returning the quotient and remainder.
    pub fn quot_rem(
        &self,
        rhs: Self,
    ) -> PyResult<(
        PythonGaloisFieldPrimeTwoPolynomial,
        PythonGaloisFieldPrimeTwoPolynomial,
    )> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            let (q, r) = self.poly.quot_rem(&rhs.poly, false);
            Ok((Self { poly: q }, Self { poly: r }))
        }
    }

    /// Negate the polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the remainder `self % rhs.
    pub fn __mod__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            Ok(Self {
                poly: self.poly.rem(&rhs.poly),
            })
        }
    }

    /// Compute the greatest common divisor (GCD) of two or more polynomials.
    #[pyo3(signature = (*rhs))]
    pub fn gcd(
        &self,
        #[gen_stub(override_type(type_repr = "FiniteFieldPolynomial"))] rhs: &Bound<'_, PyTuple>,
    ) -> PyResult<Self> {
        let py = rhs.py();
        if rhs.len() == 1 {
            let rhs = rhs.get_item(0)?.extract::<Self>()?;
            if self.poly.ring() != rhs.poly.ring() {
                Err(exceptions::PyValueError::new_err(
                    "Polynomials have different rings".to_string(),
                ))
            } else {
                Ok(Self {
                    poly: detach(py, || self.poly.gcd(&rhs.poly)),
                })
            }
        } else {
            let mut args = vec![self.poly.clone()];
            for r in rhs.iter() {
                let p = r.extract::<Self>()?;
                if args[0].ring() != p.poly.ring() {
                    return Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ));
                }
                args.push(p.poly);
            }

            Ok(Self {
                poly: detach(py, || PolynomialGCD::gcd_multiple(args)),
            })
        }
    }

    /// Compute the extended GCD of two polynomials, yielding the GCD and the Bezout coefficients `s` and `t`
    /// such that `self * s + rhs * t = gcd(self, rhs)`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> E('(1+x)(20+x)').to_polynomial(modulus=5).extended_gcd(E('x^2+2').to_polynomial(modulus=5))
    ///
    /// yields `(1, 3+4*x, 3+x)`.
    pub fn extended_gcd(
        &self,
        rhs: Self,
        py: Python<'_>,
    ) -> PyResult<(
        PythonGaloisFieldPrimeTwoPolynomial,
        PythonGaloisFieldPrimeTwoPolynomial,
        PythonGaloisFieldPrimeTwoPolynomial,
    )> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        }

        if self.poly.variables() != rhs.poly.variables()
            || (0..self.poly.nvars())
                .filter(|i| self.poly.degree(*i) > 0 || rhs.poly.degree(*i) > 0)
                .count()
                > 1
        {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials are not univariate in the same variable".to_string(),
            ));
        }

        let (g, s, t) = detach(py, || self.poly.eea_univariate(&rhs.poly));
        Ok((Self { poly: g }, Self { poly: s }, Self { poly: t }))
    }

    /// Compute the resultant of two polynomials with respect to the variable `var`.
    pub fn resultant(&self, rhs: Self, var: PythonExpression, py: Python<'_>) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        if self.poly.get_vars_ref() == rhs.poly.get_vars_ref() {
            let self_uni = self.poly.to_univariate(x);
            let rhs_uni = rhs.poly.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();

            let self_uni = new_self.to_univariate(x);
            let rhs_uni = new_rhs.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        }
    }

    /// Compute the square-free factorization of the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
    /// >>> print('Square-free factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor_square_free():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor_square_free(
        &self,
        py: Python<'_>,
    ) -> Vec<(PythonGaloisFieldPrimeTwoPolynomial, usize)> {
        detach(py, || self.poly.square_free_factorization())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Factorize the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
    /// >>> print('Factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor(&self, py: Python<'_>) -> Vec<(PythonGaloisFieldPrimeTwoPolynomial, usize)> {
        detach(py, || self.poly.factor())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.derivative(x))
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    /// Make the polynomial monic, i.e., divide by the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('6x^2+3x+9').to_polynomial().monic()
    /// >>> print(p)
    ///
    /// Yields `x^2+1/2*x+3/2`.
    pub fn monic(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_monic(),
        })
    }

    /// Get the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
    /// >>> print(p)
    ///
    /// Yields `3`.
    pub fn lcoeff(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.lcoeff().clone()),
        })
    }

    /// Get the coefficient list, optionally in the variables `vars`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> for n, pp in p.coefficient_list(x):
    /// >>>     print(n, pp)
    #[pyo3(signature = (vars = None))]
    pub fn coefficient_list(
        &self,
        vars: Option<OneOrMultiple<PythonExpression>>,
    ) -> PyResult<Vec<(Vec<usize>, PythonGaloisFieldPrimeTwoPolynomial)>> {
        if let Some(vv) = vars {
            let mut vars = vec![];

            for vvv in vv.to_iter() {
                let x = self
                    .poly
                    .get_vars_ref()
                    .iter()
                    .position(|v| match (v, vvv.expr.as_view()) {
                        (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                        (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => {
                            f.as_view() == a
                        }
                        _ => false,
                    })
                    .ok_or(exceptions::PyValueError::new_err(format!(
                        "Variable {} not found in polynomial",
                        vvv.__str__()?
                    )))?;

                vars.push(x);
            }

            if vars.is_empty() {
                return Ok(self
                    .poly
                    .into_iter()
                    .map(|t| {
                        (
                            t.exponents.iter().map(|x| *x as usize).collect(),
                            Self {
                                poly: self.poly.constant(t.coefficient.clone()),
                            },
                        )
                    })
                    .collect());
            }

            if vars.len() == 1 {
                return Ok(self
                    .poly
                    .to_univariate_polynomial_list(vars[0])
                    .into_iter()
                    .map(|(f, p)| (vec![p as usize], Self { poly: f }))
                    .collect());
            }

            // sort the exponents wrt the var map
            let mut r: Vec<(Vec<_>, _)> = self
                .poly
                .to_multivariate_polynomial_list(&vars, true)
                .into_iter()
                .map(|(f, p)| {
                    (
                        vars.iter().map(|v| f[*v] as usize).collect(),
                        Self { poly: p },
                    )
                })
                .collect();
            r.sort_by(|a, b| a.0.cmp(&b.0));

            Ok(r)
        } else {
            Ok(self
                .poly
                .into_iter()
                .map(|t| {
                    (
                        t.exponents.iter().map(|x| *x as usize).collect(),
                        Self {
                            poly: self.poly.constant(t.coefficient.clone()),
                        },
                    )
                })
                .collect())
        }
    }

    /// Evaluate the polynomial at the given values.
    ///
    /// In a field with `p^k` elements, the integer `c0 + c1*p + c2*p^2 + ...` with digits
    /// `0 <= ci < p` stands for the element `c0 + c1*a + c2*a^2 + ...`, where `a` generates the
    /// field, both in `values` and in the result. All other operations use an integer `n` as `n`
    /// times one.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial(modulus=5)
    /// >>> print(p.evaluate([2, 3]))
    /// 4
    pub fn evaluate(&self, values: Vec<Integer>) -> PyResult<Integer> {
        if values.len() != self.poly.get_vars_ref().len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Expected {} values, got {}",
                self.poly.get_vars_ref().len(),
                values.len()
            )));
        }

        let input = values
            .into_iter()
            .map(|x| self.poly.ring().decode_integer(&x))
            .collect::<Vec<_>>();

        let r = self.poly.replace_all(&input);

        Ok(self.poly.ring().to_integer(&r))
    }

    /// Replace the variable `x` with a polynomial `v`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> r = E('y+1').to_polynomial()
    /// >>> p.replace(x, r)
    pub fn replace(&self, x: PythonExpression, v: PolynomialOrInteger<Self>) -> PyResult<Self> {
        let id = match x.expr.as_view() {
            AtomView::Var(x) => x.get_symbol(),
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Derivative must be taken wrt a variable",
                ));
            }
        };

        let v = match v {
            PolynomialOrInteger::Polynomial(p) => p.poly,
            PolynomialOrInteger::Integer(i) => {
                self.poly.constant(self.poly.ring().element_from_integer(i))
            }
        };

        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|x| match x {
                PolyVariable::Symbol(y) => *y == id,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        if self.poly.get_vars_ref() == v.get_vars_ref() {
            Ok(Self {
                poly: self.poly.replace_with_poly(x, &v),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = v;
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();
            Ok(Self {
                poly: new_self.replace_with_poly(x, &new_rhs),
            })
        }
    }

    /// Compute the Groebner basis of a polynomial system.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// If `print_stats=True` intermediate statistics will be printed.
    ///
    /// Parameters
    /// ----------
    /// use_fglm: bool
    ///     With `grevlex=False`, compute in grevlex order first and convert
    ///     to lex with FGLM for zero-dimensional systems. If conversion fails,
    ///     compute in lex order instead. Ignored when `grevlex=True`.
    #[pyo3(signature = (system, grevlex = true, print_stats = false, *, use_fglm = false))]
    #[classmethod]
    pub fn groebner_basis(
        _cls: &Bound<'_, PyType>,
        system: Vec<Self>,
        grevlex: bool,
        print_stats: bool,
        use_fglm: bool,
    ) -> Vec<Self> {
        detach(_cls.py(), || {
            compute_groebner_basis(
                system.into_iter().map(|p| p.poly),
                grevlex,
                GroebnerBasisOptions::new()
                    .use_fglm(use_fglm)
                    .print_stats(print_stats),
            )
            .into_iter()
            .map(|poly| Self { poly })
            .collect()
        })
    }

    /// Completely reduce the polynomial w.r.t. the polynomials `system`.
    /// For example reducing `f=y^2+x` by `g=[x]` yields `y^2`.
    #[pyo3(signature = (system, grevlex = true))]
    pub fn reduce(&self, system: Vec<Self>, grevlex: bool) -> Self {
        if grevlex {
            let p = self.poly.reorder::<GrevLexOrder>();
            let grevlex_ideal: Vec<_> = system
                .iter()
                .map(|p| p.poly.reorder::<GrevLexOrder>())
                .collect();

            let r = p.reduce(&grevlex_ideal);
            Self {
                poly: r.reorder::<LexOrder>(),
            }
        } else {
            let ideal: Vec<_> = system.into_iter().map(|p| p.poly).collect();
            Self {
                poly: self.poly.reduce(&ideal),
            }
        }
    }

    /// Integrate the polynomial in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.integrate(x))
    pub fn integrate(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.integrate(x),
        })
    }

    /// Convert the polynomial to an expression.
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        Ok(self
            .poly
            .to_expression_with_coeff_map(|_, element, out| {
                let p = element
                    .poly
                    .map_coeff(|c| (*c as i64).into(), IntegerRing::new());
                p.to_expression_into(out);
            })
            .into())
    }

    /// Convert the polynomial to a polynomial over simple finite fields.
    pub fn to_polynomial(&self) -> PyResult<PythonPrimeTwoPolynomial> {
        let mut c = self.poly.clone();
        let mut min_poly = MultivariatePolynomial::new(
            c.ring(),
            None,
            Arc::new(self.poly.ring().poly().get_vars_ref().to_vec()),
        );
        c.unify_variables(&mut min_poly);

        let mut poly = MultivariatePolynomial::new(
            c.ring().poly().ring(),
            None,
            Arc::new(c.get_vars_ref().to_vec()),
        );

        let terms = c
            .into_iter()
            .map(|term| {
                let mut t = term.coefficient.poly.clone();
                poly.unify_variables(&mut t);
                t.mul_exp(&term.exponents)
            })
            .collect::<Vec<_>>();
        let poly = MultivariatePolynomial::sum(terms).unwrap_or(poly);
        Ok(PythonPrimeTwoPolynomial { poly })
    }

    /// Get the minimal polynomial of the algebraic extension.
    pub fn get_minimal_polynomial(&self) -> PythonPrimeTwoPolynomial {
        PythonPrimeTwoPolynomial {
            poly: self.poly.ring().poly().clone(),
        }
    }
}

/// A Symbolica polynomial over Galois fields.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "GaloisFieldPolynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonGaloisFieldPolynomial {
    pub poly: MultivariatePolynomial<AlgebraicExtension<Zp64>, u16>,
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(&mut PythonGaloisFieldPolynomial = PythonGaloisFieldPolynomial);

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonGaloisFieldPolynomial {
    /// Invert a univariate polynomial modulo `x**order`, or return `None` for a zero constant term.
    pub fn inverse_mod_pow(&self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly.one(), &self.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Divide univariate polynomials modulo `x**order`, or return `None` if `den(0) == 0`.
    pub fn div_mod_pow(&self, den: &Self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly, &den.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Reconstruct a univariate rational function from coefficients below `x**order`.
    /// Return `(numerator, denominator, surplus)`, or `None` at order zero.
    /// The denominator has constant term one. Surplus counts unused orders.
    pub fn rational_reconstruct_mod_pow(
        &self,
        order: usize,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonGaloisFieldPolynomial>> {
        detach(py, || {
            PadeOrder::Adaptive(order).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compute the univariate Padé approximant with the given degree bounds,
    /// each between 0 and 65535. Use the first `deg_n + deg_d + 1` coefficients. Return
    /// `(numerator, denominator, surplus)`, or `None` if no denominator
    /// with constant term one satisfies the bounds.
    pub fn rational_approximant(
        &self,
        deg_n: u16,
        deg_d: u16,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonGaloisFieldPolynomial>> {
        detach(py, || {
            PadeOrder::Fixed(deg_n, deg_d).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonGaloisFieldPolynomial>>(py) else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };
        match op {
            CompareOp::Eq => match other {
                PolynomialOrInteger::Integer(i) => Ok(self.poly.is_constant()
                    && self.poly.get_constant() == self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly == p.poly),
            },
            CompareOp::Ne => match other {
                PolynomialOrInteger::Integer(i) => Ok(!self.poly.is_constant()
                    || self.poly.get_constant() != self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly != p.poly),
            },
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "Inequalities between polynomials are not allowed in {} {} {}",
                self.__str__()?,
                match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ge => ">=",
                    CompareOp::Gt => ">",
                    CompareOp::Le => "<=",
                    CompareOp::Lt => "<",
                    CompareOp::Ne => "!=",
                },
                match other {
                    PolynomialOrInteger::Integer(i) => i.to_string(),
                    PolynomialOrInteger::Polynomial(p) => p.__str__()?,
                }
            ))),
        }
    }

    /// Copy the polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Convert the polynomial into a human-readable string, with tunable settings.
    ///
    /// Examples
    /// --------
    /// >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
    /// >>> print(p.format(symmetric_representation_for_finite_field=True))
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            max_terms = None,
            custom_print_mode = None)
    )]
    pub fn format(
        &self,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
    ) -> PyResult<String> {
        Ok(self.poly.display_text(
            &display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            )
            .color_mode(ColorMode::Auto),
        ))
    }

    /// Convert the polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    pub fn __pow__(
        &self,
        exponent: usize,
        modulo: Option<i64>,
    ) -> PyResult<PythonGaloisFieldPolynomial> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        Ok(Self {
            poly: self.poly.pow(exponent),
        })
    }

    /// Convert the polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Get the number of terms.
    pub fn nterms(&self) -> usize {
        self.poly.nterms()
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_vars_ref() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Add two polynomials `self and `rhs`, returning the result.
    pub fn __add__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly + &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    /// Subtract polynomials `rhs` from `self`, returning the result.
    pub fn __sub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly - &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().add_constant(
                    self.poly
                        .ring()
                        .neg(&self.poly.ring().element_from_integer(i)),
                ),
            }),
        }
    }

    /// Multiply two polynomials `self and `rhs`, returning the result.
    pub fn __mul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly * &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .mul_coeff(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __radd__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__add__(rhs)
    }

    pub fn __rsub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &p.poly - &self.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .neg()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __rmul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__mul__(rhs)
    }

    pub fn __floordiv__(&self, rhs: Self) -> PyResult<Self> {
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }

        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        let (q, _r) = self.poly.quot_rem(&rhs.poly, false);

        Ok(Self { poly: q })
    }

    /// Divide the polynomial `self` by `rhs` if possible, returning the result.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }
        self.poly
            .try_div(&rhs.poly)
            .map(|poly| Self { poly })
            .ok_or_else(|| {
                exceptions::PyValueError::new_err("The division has a nonzero remainder")
            })
    }

    pub fn unify_variables(&mut self, other: &mut Self) {
        self.poly.unify_variables(&mut other.poly);
    }

    pub fn __contains__(&self, var: &PythonExpression) -> bool {
        self.contains(var)
    }

    pub fn contains(&self, var: &PythonExpression) -> bool {
        if let Some(p) =
            self.poly
                .get_vars_ref()
                .iter()
                .position(|v| match (v, var.expr.as_view()) {
                    (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                    (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                    _ => false,
                })
        {
            self.poly.contains(p)
        } else {
            false
        }
    }

    pub fn degree(&self, var: &PythonExpression) -> PyResult<isize> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        Ok(self.poly.degree(x) as isize)
    }

    /// Set a new variable ordering for the polynomial.
    /// This can be used to introduce new variables as well.
    pub fn reorder(&mut self, order: Vec<PythonExpression>) -> PyResult<()> {
        let vars: Vec<PolyVariable> = order
            .into_iter()
            .map(|x| x.expr.try_into())
            .collect::<Result<_, _>>()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        self.poly = self
            .poly
            .rearrange_with_growth(&vars)
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Divide `self` by `rhs`, returning the quotient and remainder.
    pub fn quot_rem(
        &self,
        rhs: Self,
    ) -> PyResult<(PythonGaloisFieldPolynomial, PythonGaloisFieldPolynomial)> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            let (q, r) = self.poly.quot_rem(&rhs.poly, false);
            Ok((Self { poly: q }, Self { poly: r }))
        }
    }

    /// Negate the polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the remainder `self % rhs.
    pub fn __mod__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            Ok(Self {
                poly: self.poly.rem(&rhs.poly),
            })
        }
    }

    /// Compute the greatest common divisor (GCD) of two or more polynomials.
    #[pyo3(signature = (*rhs))]
    pub fn gcd(
        &self,
        #[gen_stub(override_type(type_repr = "GaloisFieldPolynomial"))] rhs: &Bound<'_, PyTuple>,
    ) -> PyResult<Self> {
        let py = rhs.py();
        if rhs.len() == 1 {
            let rhs = rhs.get_item(0)?.extract::<Self>()?;
            if self.poly.ring() != rhs.poly.ring() {
                Err(exceptions::PyValueError::new_err(
                    "Polynomials have different rings".to_string(),
                ))
            } else {
                Ok(Self {
                    poly: detach(py, || self.poly.gcd(&rhs.poly)),
                })
            }
        } else {
            let mut args = vec![self.poly.clone()];
            for r in rhs.iter() {
                let p = r.extract::<Self>()?;
                if args[0].ring() != p.poly.ring() {
                    return Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ));
                }
                args.push(p.poly);
            }

            Ok(Self {
                poly: detach(py, || PolynomialGCD::gcd_multiple(args)),
            })
        }
    }

    /// Compute the resultant of two polynomials with respect to the variable `var`.
    pub fn resultant(&self, rhs: Self, var: PythonExpression, py: Python<'_>) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        if self.poly.get_vars_ref() == rhs.poly.get_vars_ref() {
            let self_uni = self.poly.to_univariate(x);
            let rhs_uni = rhs.poly.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();

            let self_uni = new_self.to_univariate(x);
            let rhs_uni = new_rhs.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        }
    }

    /// Compute the square-free factorization of the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
    /// >>> print('Square-free factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor_square_free():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor_square_free(&self, py: Python<'_>) -> Vec<(PythonGaloisFieldPolynomial, usize)> {
        detach(py, || self.poly.square_free_factorization())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Factorize the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
    /// >>> print('Factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor(&self, py: Python<'_>) -> Vec<(PythonGaloisFieldPolynomial, usize)> {
        detach(py, || self.poly.factor())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.derivative(x))
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    /// Make the polynomial monic, i.e., divide by the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('6x^2+3x+9').to_polynomial().monic()
    /// >>> print(p)
    ///
    /// Yields `x^2+1/2*x+3/2`.
    pub fn monic(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_monic(),
        })
    }

    /// Get the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
    /// >>> print(p)
    ///
    /// Yields `3`.
    pub fn lcoeff(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.lcoeff().clone()),
        })
    }

    /// Get the coefficient list, optionally in the variables `vars`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> for n, pp in p.coefficient_list(x):
    /// >>>     print(n, pp)
    #[pyo3(signature = (vars = None))]
    pub fn coefficient_list(
        &self,
        vars: Option<OneOrMultiple<PythonExpression>>,
    ) -> PyResult<Vec<(Vec<usize>, PythonGaloisFieldPolynomial)>> {
        if let Some(vv) = vars {
            let mut vars = vec![];

            for vvv in vv.to_iter() {
                let x = self
                    .poly
                    .get_vars_ref()
                    .iter()
                    .position(|v| match (v, vvv.expr.as_view()) {
                        (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                        (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => {
                            f.as_view() == a
                        }
                        _ => false,
                    })
                    .ok_or(exceptions::PyValueError::new_err(format!(
                        "Variable {} not found in polynomial",
                        vvv.__str__()?
                    )))?;

                vars.push(x);
            }

            if vars.is_empty() {
                return Ok(self
                    .poly
                    .into_iter()
                    .map(|t| {
                        (
                            t.exponents.iter().map(|x| *x as usize).collect(),
                            Self {
                                poly: self.poly.constant(t.coefficient.clone()),
                            },
                        )
                    })
                    .collect());
            }

            if vars.len() == 1 {
                return Ok(self
                    .poly
                    .to_univariate_polynomial_list(vars[0])
                    .into_iter()
                    .map(|(f, p)| (vec![p as usize], Self { poly: f }))
                    .collect());
            }

            // sort the exponents wrt the var map
            let mut r: Vec<(Vec<_>, _)> = self
                .poly
                .to_multivariate_polynomial_list(&vars, true)
                .into_iter()
                .map(|(f, p)| {
                    (
                        vars.iter().map(|v| f[*v] as usize).collect(),
                        Self { poly: p },
                    )
                })
                .collect();
            r.sort_by(|a, b| a.0.cmp(&b.0));

            Ok(r)
        } else {
            Ok(self
                .poly
                .into_iter()
                .map(|t| {
                    (
                        t.exponents.iter().map(|x| *x as usize).collect(),
                        Self {
                            poly: self.poly.constant(t.coefficient.clone()),
                        },
                    )
                })
                .collect())
        }
    }

    /// Evaluate the polynomial at the given values.
    ///
    /// In a field with `p^k` elements, the integer `c0 + c1*p + c2*p^2 + ...` with digits
    /// `0 <= ci < p` stands for the element `c0 + c1*a + c2*a^2 + ...`, where `a` generates the
    /// field, both in `values` and in the result. All other operations use an integer `n` as `n`
    /// times one.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial(modulus=5)
    /// >>> print(p.evaluate([2, 3]))
    /// 4
    pub fn evaluate(&self, values: Vec<Integer>) -> PyResult<Integer> {
        if values.len() != self.poly.get_vars_ref().len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Expected {} values, got {}",
                self.poly.get_vars_ref().len(),
                values.len()
            )));
        }

        let input = values
            .into_iter()
            .map(|x| self.poly.ring().decode_integer(&x))
            .collect::<Vec<_>>();

        let r = self.poly.replace_all(&input);

        Ok(self.poly.ring().to_integer(&r))
    }

    /// Replace the variable `x` with a polynomial `v`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> r = E('y+1').to_polynomial()
    /// >>> p.replace(x, r)
    pub fn replace(&self, x: PythonExpression, v: PolynomialOrInteger<Self>) -> PyResult<Self> {
        let id = match x.expr.as_view() {
            AtomView::Var(x) => x.get_symbol(),
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Derivative must be taken wrt a variable",
                ));
            }
        };

        let v = match v {
            PolynomialOrInteger::Polynomial(p) => p.poly,
            PolynomialOrInteger::Integer(i) => {
                self.poly.constant(self.poly.ring().element_from_integer(i))
            }
        };

        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|x| match x {
                PolyVariable::Symbol(y) => *y == id,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        if self.poly.get_vars_ref() == v.get_vars_ref() {
            Ok(Self {
                poly: self.poly.replace_with_poly(x, &v),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = v;
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();
            Ok(Self {
                poly: new_self.replace_with_poly(x, &new_rhs),
            })
        }
    }

    /// Compute the Groebner basis of a polynomial system.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// If `print_stats=True` intermediate statistics will be printed.
    ///
    /// Parameters
    /// ----------
    /// use_fglm: bool
    ///     With `grevlex=False`, compute in grevlex order first and convert
    ///     to lex with FGLM for zero-dimensional systems. If conversion fails,
    ///     compute in lex order instead. Ignored when `grevlex=True`.
    #[pyo3(signature = (system, grevlex = true, print_stats = false, *, use_fglm = false))]
    #[classmethod]
    pub fn groebner_basis(
        _cls: &Bound<'_, PyType>,
        system: Vec<Self>,
        grevlex: bool,
        print_stats: bool,
        use_fglm: bool,
    ) -> Vec<Self> {
        detach(_cls.py(), || {
            compute_groebner_basis(
                system.into_iter().map(|p| p.poly),
                grevlex,
                GroebnerBasisOptions::new()
                    .use_fglm(use_fglm)
                    .print_stats(print_stats),
            )
            .into_iter()
            .map(|poly| Self { poly })
            .collect()
        })
    }

    /// Completely reduce the polynomial w.r.t. the polynomials `system`.
    /// For example reducing `f=y^2+x` by `g=[x]` yields `y^2`.
    #[pyo3(signature = (system, grevlex = true))]
    pub fn reduce(&self, system: Vec<Self>, grevlex: bool) -> Self {
        if grevlex {
            let p = self.poly.reorder::<GrevLexOrder>();
            let grevlex_ideal: Vec<_> = system
                .iter()
                .map(|p| p.poly.reorder::<GrevLexOrder>())
                .collect();

            let r = p.reduce(&grevlex_ideal);
            Self {
                poly: r.reorder::<LexOrder>(),
            }
        } else {
            let ideal: Vec<_> = system.into_iter().map(|p| p.poly).collect();
            Self {
                poly: self.poly.reduce(&ideal),
            }
        }
    }

    /// Integrate the polynomial in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.integrate(x))
    pub fn integrate(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.integrate(x),
        })
    }

    /// Convert the polynomial to an expression.
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        Ok(self
            .poly
            .to_expression_with_coeff_map(|_, element, out| {
                let p = element.poly.map_coeff(
                    |c| Integer::from_finite_field(&element.poly.ring(), *c),
                    IntegerRing::new(),
                );
                p.to_expression_into(out);
            })
            .into())
    }

    /// Convert the polynomial to a polynomial over simple finite fields.
    pub fn to_polynomial(&self) -> PyResult<PythonFiniteFieldPolynomial> {
        let mut c = self.poly.clone();
        let mut min_poly = MultivariatePolynomial::new(
            c.ring(),
            None,
            Arc::new(self.poly.ring().poly().get_vars_ref().to_vec()),
        );
        c.unify_variables(&mut min_poly);

        let mut poly = MultivariatePolynomial::new(
            c.ring().poly().ring(),
            None,
            Arc::new(c.get_vars_ref().to_vec()),
        );

        let terms = c
            .into_iter()
            .map(|term| {
                let mut t = term.coefficient.poly.clone();
                poly.unify_variables(&mut t);
                t.mul_exp(&term.exponents)
            })
            .collect::<Vec<_>>();
        let poly = MultivariatePolynomial::sum(terms).unwrap_or(poly);
        Ok(PythonFiniteFieldPolynomial { poly })
    }

    /// Get the minimal polynomial of the algebraic extension.
    pub fn get_minimal_polynomial(&self) -> PythonFiniteFieldPolynomial {
        PythonFiniteFieldPolynomial {
            poly: self.poly.ring().poly().clone(),
        }
    }

    /// Get the modulus of the base finite field.
    pub fn get_modulus(&self) -> u64 {
        self.poly.ring().poly().ring().get_prime()
    }
}

/// A Symbolica polynomial over number fields.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "NumberFieldPolynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonNumberFieldPolynomial {
    pub poly: MultivariatePolynomial<AlgebraicExtension<Q>, u16>,
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(&mut PythonNumberFieldPolynomial = PythonNumberFieldPolynomial);

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonNumberFieldPolynomial {
    /// Invert a univariate polynomial modulo `x**order`, or return `None` for a zero constant term.
    pub fn inverse_mod_pow(&self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly.one(), &self.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Divide univariate polynomials modulo `x**order`, or return `None` if `den(0) == 0`.
    pub fn div_mod_pow(&self, den: &Self, order: usize, py: Python<'_>) -> PyResult<Option<Self>> {
        detach(py, || {
            Ok(div_mod_pow(&self.poly, &den.poly, order)?.map(|poly| Self { poly }))
        })
    }

    /// Reconstruct a univariate rational function from coefficients below `x**order`.
    /// Return `(numerator, denominator, surplus)`, or `None` at order zero.
    /// The denominator has constant term one. Surplus counts unused orders.
    pub fn rational_reconstruct_mod_pow(
        &self,
        order: usize,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonNumberFieldPolynomial>> {
        detach(py, || {
            PadeOrder::Adaptive(order).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compute the univariate Padé approximant with the given degree bounds,
    /// each between 0 and 65535. Use the first `deg_n + deg_d + 1` coefficients. Return
    /// `(numerator, denominator, surplus)`, or `None` if no denominator
    /// with constant term one satisfies the bounds.
    pub fn rational_approximant(
        &self,
        deg_n: u16,
        deg_d: u16,
        py: Python<'_>,
    ) -> PyResult<PadeResult<PythonNumberFieldPolynomial>> {
        detach(py, || {
            PadeOrder::Fixed(deg_n, deg_d).reconstruct(&self.poly, |poly| Self { poly })
        })
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonNumberFieldPolynomial>>(py) else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };
        match op {
            CompareOp::Eq => match other {
                PolynomialOrInteger::Integer(i) => Ok(self.poly.is_constant()
                    && self.poly.get_constant() == self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly == p.poly),
            },
            CompareOp::Ne => match other {
                PolynomialOrInteger::Integer(i) => Ok(!self.poly.is_constant()
                    || self.poly.get_constant() != self.poly.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly != p.poly),
            },
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "Inequalities between polynomials are not allowed in {} {} {}",
                self.__str__()?,
                match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ge => ">=",
                    CompareOp::Gt => ">",
                    CompareOp::Le => "<=",
                    CompareOp::Lt => "<",
                    CompareOp::Ne => "!=",
                },
                match other {
                    PolynomialOrInteger::Integer(i) => i.to_string(),
                    PolynomialOrInteger::Polynomial(p) => p.__str__()?,
                }
            ))),
        }
    }

    /// Copy the polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Convert the polynomial into a human-readable string, with tunable settings.
    ///
    /// Examples
    /// --------
    /// >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
    /// >>> print(p.format(symmetric_representation_for_finite_field=True))
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            max_terms = None,
            custom_print_mode = None)
    )]
    pub fn format(
        &self,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
    ) -> PyResult<String> {
        Ok(self.poly.display_text(
            &display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            )
            .color_mode(ColorMode::Auto),
        ))
    }

    /// Convert the polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    pub fn __pow__(
        &self,
        exponent: usize,
        modulo: Option<i64>,
    ) -> PyResult<PythonNumberFieldPolynomial> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        Ok(Self {
            poly: self.poly.pow(exponent),
        })
    }

    /// Convert the polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Get the number of terms.
    pub fn nterms(&self) -> usize {
        self.poly.nterms()
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_vars_ref() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Add two polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial | int
    ///     The right-hand-side operand.
    pub fn __add__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly + &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    /// Subtract polynomials `rhs` from `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial | int
    ///     The right-hand-side operand.
    pub fn __sub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly - &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self.poly.clone().add_constant(
                    self.poly
                        .ring()
                        .neg(&self.poly.ring().element_from_integer(i)),
                ),
            }),
        }
    }

    /// Multiply two polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial | int
    ///     The right-hand-side operand.
    pub fn __mul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &self.poly * &p.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .mul_coeff(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __radd__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__add__(rhs)
    }

    pub fn __rsub__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        match rhs {
            PolynomialOrInteger::Polynomial(p) => {
                if self.poly.ring() != p.poly.ring() {
                    Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ))
                } else {
                    Ok(Self {
                        poly: &p.poly - &self.poly,
                    })
                }
            }
            PolynomialOrInteger::Integer(i) => Ok(Self {
                poly: self
                    .poly
                    .clone()
                    .neg()
                    .add_constant(self.poly.ring().element_from_integer(i)),
            }),
        }
    }

    pub fn __rmul__(&self, rhs: PolynomialOrInteger<Self>) -> PyResult<Self> {
        self.__mul__(rhs)
    }

    pub fn __floordiv__(&self, rhs: Self) -> PyResult<Self> {
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }

        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings".to_string(),
            ));
        };

        let (q, _r) = self.poly.quot_rem(&rhs.poly, false);

        Ok(Self { poly: q })
    }

    /// Divide the polynomial `self` by `rhs` if possible, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial
    ///     The right-hand-side operand.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }
        if rhs.poly.is_zero() {
            return Err(exceptions::PyValueError::new_err("Division by zero"));
        }
        self.poly
            .try_div(&rhs.poly)
            .map(|poly| Self { poly })
            .ok_or_else(|| {
                exceptions::PyValueError::new_err("The division has a nonzero remainder")
            })
    }

    pub fn unify_variables(&mut self, other: &mut Self) {
        self.poly.unify_variables(&mut other.poly);
    }

    pub fn __contains__(&self, var: &PythonExpression) -> bool {
        self.contains(var)
    }

    pub fn contains(&self, var: &PythonExpression) -> bool {
        if let Some(p) =
            self.poly
                .get_vars_ref()
                .iter()
                .position(|v| match (v, var.expr.as_view()) {
                    (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                    (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                    _ => false,
                })
        {
            self.poly.contains(p)
        } else {
            false
        }
    }

    pub fn degree(&self, var: &PythonExpression) -> PyResult<isize> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        Ok(self.poly.degree(x) as isize)
    }

    /// Reorder the polynomial in-place to use the given variable order.
    ///
    /// Parameters
    /// ----------
    /// order: Sequence[Expression]
    ///     The variables treated as polynomial variables, in the given order.
    pub fn reorder(&mut self, order: Vec<PythonExpression>) -> PyResult<()> {
        let vars: Vec<PolyVariable> = order
            .into_iter()
            .map(|x| x.expr.try_into())
            .collect::<Result<_, _>>()
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        self.poly = self
            .poly
            .rearrange_with_growth(&vars)
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Divide `self` by `rhs`, returning the quotient and remainder.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial
    ///     The right-hand-side operand.
    pub fn quot_rem(
        &self,
        rhs: Self,
    ) -> PyResult<(PythonNumberFieldPolynomial, PythonNumberFieldPolynomial)> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            let (q, r) = self.poly.quot_rem(&rhs.poly, false);
            Ok((Self { poly: q }, Self { poly: r }))
        }
    }

    /// Negate the polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the remainder of the division of `self` by `rhs`.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial
    ///     The right-hand-side operand.
    pub fn __mod__(&self, rhs: Self) -> PyResult<Self> {
        if self.poly.ring() != rhs.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }

        if rhs.poly.is_zero() {
            Err(exceptions::PyValueError::new_err("Division by zero"))
        } else {
            Ok(Self {
                poly: self.poly.rem(&rhs.poly),
            })
        }
    }

    /// Compute the greatest common divisor (GCD) of two or more polynomials.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial
    ///     The right-hand-side operand.
    #[pyo3(signature = (*rhs))]
    pub fn gcd(
        &self,
        #[gen_stub(override_type(type_repr = "NumberFieldPolynomial"))] rhs: &Bound<'_, PyTuple>,
    ) -> PyResult<Self> {
        let py = rhs.py();
        if rhs.len() == 1 {
            let rhs = rhs.get_item(0)?.extract::<Self>()?;
            if self.poly.ring() != rhs.poly.ring() {
                Err(exceptions::PyValueError::new_err(
                    "Polynomials have different rings".to_string(),
                ))
            } else {
                Ok(Self {
                    poly: detach(py, || self.poly.gcd(&rhs.poly)),
                })
            }
        } else {
            let mut args = vec![self.poly.clone()];
            for r in rhs.iter() {
                let p = r.extract::<Self>()?;
                if args[0].ring() != p.poly.ring() {
                    return Err(exceptions::PyValueError::new_err(
                        "Polynomials have different rings".to_string(),
                    ));
                }
                args.push(p.poly);
            }

            Ok(Self {
                poly: detach(py, || PolynomialGCD::gcd_multiple(args)),
            })
        }
    }

    /// Compute the resultant of two polynomials with respect to the variable `var`.
    ///
    /// Parameters
    /// ----------
    /// rhs: NumberFieldPolynomial
    ///     The right-hand-side operand.
    /// var: Expression
    ///     The variable with respect to which the resultant is computed.
    pub fn resultant(&self, rhs: Self, var: PythonExpression, py: Python<'_>) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, var.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                var.__str__()?
            )))?;

        if self.poly.get_vars_ref() == rhs.poly.get_vars_ref() {
            let self_uni = self.poly.to_univariate(x);
            let rhs_uni = rhs.poly.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();

            let self_uni = new_self.to_univariate(x);
            let rhs_uni = new_rhs.to_univariate(x);

            Ok(Self {
                poly: detach(py, || self_uni.resultant(&rhs_uni)),
            })
        }
    }

    /// Compute the square-free factorization of the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
    /// >>> print('Square-free factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor_square_free():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor_square_free(&self, py: Python<'_>) -> Vec<(PythonNumberFieldPolynomial, usize)> {
        detach(py, || self.poly.square_free_factorization())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Factorize the polynomial.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
    /// >>> print('Factorization of {}:'.format(p))
    /// >>> for f, exp in p.factor():
    /// >>>     print('\t({})^{}'.format(f, exp))
    pub fn factor(&self, py: Python<'_>) -> Vec<(PythonNumberFieldPolynomial, usize)> {
        detach(py, || self.poly.factor())
            .into_iter()
            .map(|(f, p)| (Self { poly: f }, p))
            .collect()
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.derivative(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to differentiate.
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    /// Get the content, i.e., the GCD of the coefficients.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial()
    /// >>> print(p.content())
    pub fn content(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.content()),
        })
    }

    /// Get the primitive part of the polynomial, i.e., the polynomial divided
    /// by its content.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('6x^2+3x+9').to_polynomial().primitive()
    /// >>> print(p)
    ///
    /// Yields `2*x^2+x+3`.
    pub fn primitive(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_primitive(),
        })
    }

    /// Make the polynomial monic, i.e., divide by the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('6x^2+3x+9').to_polynomial().monic()
    /// >>> print(p)
    ///
    /// Yields `x^2+1/2*x+3/2`.
    pub fn monic(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.clone().make_monic(),
        })
    }

    /// Get the leading coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression
    /// >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
    /// >>> print(p)
    ///
    /// Yields `3`.
    pub fn lcoeff(&self) -> PyResult<Self> {
        Ok(Self {
            poly: self.poly.constant(self.poly.lcoeff().clone()),
        })
    }

    /// Get the coefficient list, optionally in the variables `vars`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> for n, pp in p.coefficient_list(x):
    /// >>>     print(n, pp)
    ///
    /// Parameters
    /// ----------
    /// vars: Expression | Sequence[Expression] | None
    ///     The variables with respect to which coefficients should be listed.
    #[pyo3(signature = (vars = None))]
    pub fn coefficient_list(
        &self,
        vars: Option<OneOrMultiple<PythonExpression>>,
    ) -> PyResult<Vec<(Vec<usize>, PythonNumberFieldPolynomial)>> {
        if let Some(vv) = vars {
            let mut vars = vec![];

            for vvv in vv.to_iter() {
                let x = self
                    .poly
                    .get_vars_ref()
                    .iter()
                    .position(|v| match (v, vvv.expr.as_view()) {
                        (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                        (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => {
                            f.as_view() == a
                        }
                        _ => false,
                    })
                    .ok_or(exceptions::PyValueError::new_err(format!(
                        "Variable {} not found in polynomial",
                        vvv.__str__()?
                    )))?;

                vars.push(x);
            }

            if vars.is_empty() {
                return Ok(self
                    .poly
                    .into_iter()
                    .map(|t| {
                        (
                            t.exponents.iter().map(|x| *x as usize).collect(),
                            Self {
                                poly: self.poly.constant(t.coefficient.clone()),
                            },
                        )
                    })
                    .collect());
            }

            if vars.len() == 1 {
                return Ok(self
                    .poly
                    .to_univariate_polynomial_list(vars[0])
                    .into_iter()
                    .map(|(f, p)| (vec![p as usize], Self { poly: f }))
                    .collect());
            }

            // sort the exponents wrt the var map
            let mut r: Vec<(Vec<_>, _)> = self
                .poly
                .to_multivariate_polynomial_list(&vars, true)
                .into_iter()
                .map(|(f, p)| {
                    (
                        vars.iter().map(|v| f[*v] as usize).collect(),
                        Self { poly: p },
                    )
                })
                .collect();
            r.sort_by(|a, b| a.0.cmp(&b.0));

            Ok(r)
        } else {
            Ok(self
                .poly
                .into_iter()
                .map(|t| {
                    (
                        t.exponents.iter().map(|x| *x as usize).collect(),
                        Self {
                            poly: self.poly.constant(t.coefficient.clone()),
                        },
                    )
                })
                .collect())
        }
    }

    /// Replace the variable `x` with a polynomial `v`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x*y+2*x+x^2').to_polynomial()
    /// >>> r = E('y+1').to_polynomial()
    /// >>> p.replace(x, r)
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable to replace.
    /// v: NumberFieldPolynomial | int
    ///     The polynomial or scalar value that should replace `x`.
    pub fn replace(&self, x: PythonExpression, v: PolynomialOrInteger<Self>) -> PyResult<Self> {
        let id = match x.expr.as_view() {
            AtomView::Var(x) => x.get_symbol(),
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Derivative must be taken wrt a variable",
                ));
            }
        };

        let v = match v {
            PolynomialOrInteger::Polynomial(p) => p.poly,
            PolynomialOrInteger::Integer(i) => {
                self.poly.constant(self.poly.ring().element_from_integer(i))
            }
        };

        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|x| match x {
                PolyVariable::Symbol(y) => *y == id,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        if self.poly.get_vars_ref() == v.get_vars_ref() {
            Ok(Self {
                poly: self.poly.replace_with_poly(x, &v),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = v;
            new_self.unify_variables(&mut new_rhs);
            // the variable index may change after unification
            let x = new_self
                .get_vars_ref()
                .iter()
                .position(|y| *y == self.poly.get_vars_ref()[x])
                .unwrap();
            Ok(Self {
                poly: new_self.replace_with_poly(x, &new_rhs),
            })
        }
    }

    /// Compute the Groebner basis of a polynomial system.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// If `print_stats=True` intermediate statistics will be printed.
    ///
    /// Parameters
    /// ----------
    /// system: list[NumberFieldPolynomial]
    ///     The equations or polynomials that define the system.
    /// grevlex: bool
    ///     Whether graded reverse lexicographic ordering should be used.
    /// print_stats: bool
    ///     Whether Groebner basis statistics should be printed during computation.
    /// use_fglm: bool
    ///     With `grevlex=False`, compute in grevlex order first and convert
    ///     to lex with FGLM for zero-dimensional systems. If conversion fails,
    ///     compute in lex order instead. Ignored when `grevlex=True`.
    #[pyo3(signature = (system, grevlex = true, print_stats = false, *, use_fglm = false))]
    #[classmethod]
    pub fn groebner_basis(
        _cls: &Bound<'_, PyType>,
        system: Vec<Self>,
        grevlex: bool,
        print_stats: bool,
        use_fglm: bool,
    ) -> Vec<Self> {
        detach(_cls.py(), || {
            compute_groebner_basis(
                system.into_iter().map(|p| p.poly),
                grevlex,
                GroebnerBasisOptions::new()
                    .use_fglm(use_fglm)
                    .print_stats(print_stats),
            )
            .into_iter()
            .map(|poly| Self { poly })
            .collect()
        })
    }

    /// Completely reduce the polynomial w.r.t. the polynomials `system`.
    ///
    /// If `grevlex=True`, reverse graded lexicographical ordering is used,
    /// otherwise the ordering is lexicographical.
    ///
    /// Examples
    /// --------
    /// >>> E('y^2+x').to_polynomial().reduce([E('x').to_polynomial()])
    ///
    /// yields `y^2`
    ///
    /// Parameters
    /// ----------
    /// system: Sequence[Polynomial]
    ///     The polynomials that define the reducing set.
    /// grevlex: bool
    ///     Whether graded reverse lexicographic ordering should be used.
    #[pyo3(signature = (system, grevlex = true))]
    pub fn reduce(&self, system: Vec<Self>, grevlex: bool) -> Self {
        if grevlex {
            let p = self.poly.reorder::<GrevLexOrder>();
            let grevlex_ideal: Vec<_> = system
                .iter()
                .map(|p| p.poly.reorder::<GrevLexOrder>())
                .collect();

            let r = p.reduce(&grevlex_ideal);
            Self {
                poly: r.reorder::<LexOrder>(),
            }
        } else {
            let ideal: Vec<_> = system.into_iter().map(|p| p.poly).collect();
            Self {
                poly: self.poly.reduce(&ideal),
            }
        }
    }

    /// Integrate the polynomial in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('x^2+2').to_polynomial()
    /// >>> print(p.integrate(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to integrate.
    pub fn integrate(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.integrate(x),
        })
    }

    /// Convert the polynomial to an expression.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> e = E('x*y+2*x+x^2')
    /// >>> p = e.to_polynomial()
    /// >>> print((e - p.to_expression()).expand())
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        Ok(self
            .poly
            .to_expression_with_coeff_map(|field, element, out| {
                if matches!(field.poly().get_vars_ref()[0], PolyVariable::Temporary(_)) {
                    *out = field.element_to_atom_simplified(element);
                } else {
                    element.poly.to_expression_into(out);
                }
            })
            .into())
    }

    /// Convert the polynomial to a polynomial over rationals.
    pub fn to_polynomial(&self) -> PyResult<PythonPolynomial> {
        let mut c = self.poly.clone();
        let mut min_poly = MultivariatePolynomial::new(
            c.ring(),
            None,
            Arc::new(self.poly.ring().poly().get_vars_ref().to_vec()),
        );
        c.unify_variables(&mut min_poly);

        let mut poly = MultivariatePolynomial::new(&Q, None, Arc::new(c.get_vars_ref().to_vec()));

        let terms = c
            .into_iter()
            .map(|term| {
                let mut t = term.coefficient.poly.clone();
                poly.unify_variables(&mut t);
                t.mul_exp(&term.exponents)
            })
            .collect::<Vec<_>>();
        let poly = MultivariatePolynomial::sum(terms).unwrap_or(poly);
        Ok(PythonPolynomial { poly })
    }

    /// Get the minimal polynomial of the algebraic extension.
    pub fn get_minimal_polynomial(&self) -> PythonPolynomial {
        PythonPolynomial {
            poly: self.poly.ring().poly().clone(),
        }
    }
}

// Keep the two Python entry points consistent, converting to expressions
// only after division in the appropriate coefficient field.
enum RationalSeriesInput<'a> {
    Plain(Cow<'a, RationalPolynomial<Z>>),
    Factorized(Cow<'a, FactorizedRationalPolynomial<Z>>),
}

impl RationalSeriesInput<'_> {
    fn variables(&self) -> &[PolyVariable] {
        match self {
            Self::Plain(p) => p.get_variables(),
            Self::Factorized(p) => p.get_variables(),
        }
    }

    fn series(
        mut self,
        x: PolyVariable,
        point: Atom,
        depth: i64,
        depth_denom: i64,
        depth_is_absolute: bool,
    ) -> PyResult<PythonSeries> {
        use crate::poly::series::{SeriesDepth, SeriesOperationError};
        if depth_denom <= 0 {
            return Err(exceptions::PyValueError::new_err(
                "depth_denom must be positive",
            ));
        }
        let depth = if depth_is_absolute {
            SeriesDepth::absolute((depth, depth_denom))
        } else {
            SeriesDepth::relative((depth, depth_denom))
        };
        let var = self
            .variables()
            .iter()
            .position(|v| v == &x)
            .unwrap_or_else(|| {
                // A constant may have no entry for the expansion variable.
                let index = self.variables().len();
                match &mut self {
                    Self::Plain(p) => {
                        let p = p.to_mut();
                        p.numerator.add_variable(&x);
                        p.denominator.add_variable(&x);
                    }
                    Self::Factorized(p) => {
                        let p = p.to_mut();
                        p.numerator.add_variable(&x);
                        for (d, _) in &mut p.denominators {
                            d.add_variable(&x);
                        }
                    }
                }
                index
            });
        let error = |e: SeriesOperationError| exceptions::PyValueError::new_err(e.to_string());
        if let Ok(value) = Rational::try_from(&point) {
            let result = match &self {
                Self::Plain(p) => p.series(var, value, depth.clone()),
                Self::Factorized(p) => p.series(var, value, depth.clone()),
            };
            match result {
                Ok(s) => {
                    return Ok(PythonSeries {
                        series: s.into_atom_series(Atom::num),
                    });
                }
                Err(SeriesOperationError::NotUnivariateIn(_)) => (),
                Err(e) => return Err(error(e)),
            }
        }
        // Conversion can hide a dependence on x inside another formal
        // polynomial variable, such as sin(x).
        let variable = x.to_atom();
        if point.contains(&variable) {
            return Err(error(SeriesOperationError::VariableExpansionPoint(x)));
        }
        for (i, v) in self.variables().iter().enumerate() {
            if i != var
                && let PolyVariable::Function(_, f) | PolyVariable::Power(f) = v
                && f.contains(&variable)
                && match &self {
                    Self::Plain(p) => p.depends_on(i),
                    Self::Factorized(p) => p.depends_on(i),
                }
            {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Polynomial variable {v} depends on {x}"
                )));
            }
        }
        let invalid_point =
            |e| exceptions::PyValueError::new_err(format!("Invalid expansion point: {e}"));
        let series = match self {
            Self::Plain(p) => {
                let point = point
                    .try_to_rational_polynomial(&Q, &Z, None)
                    .map_err(invalid_point)?;
                p.series_with_parameters(var, &point, depth)
                    .map_err(error)?
                    .into_atom_series(|c| c.to_expression())
            }
            Self::Factorized(p) => {
                let point = point
                    .try_to_factorized_rational_polynomial(&Q, &Z, None)
                    .map_err(invalid_point)?;
                p.series_with_parameters(var, &point, depth)
                    .map_err(error)?
                    .into_atom_series(|c| c.to_expression())
            }
        };
        Ok(PythonSeries { series })
    }
}

/// A rational polynomial with a factorized denominator, created by
/// `Expression.to_factorized_rational_polynomial()`.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "FactorizedRationalPolynomial",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonFactorizedRationalPolynomial {
    pub poly: FactorizedRationalPolynomial<Z>,
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonFactorizedRationalPolynomial {
    pub fn __repr__(&self) -> String {
        self.poly.display_text(&PLAIN_PRINT_OPTIONS)
    }

    pub fn __str__(&self) -> String {
        self.poly.display_text(&DEFAULT_PRINT_OPTIONS)
    }

    /// Get the polynomial variables in their internal order.
    pub fn get_variables(&self) -> Vec<PolyVariable> {
        self.poly.get_variables().to_vec()
    }

    /// Convert to an expression, preserving the denominator factors.
    pub fn to_expression(&self) -> PythonExpression {
        self.poly.to_expression().into()
    }

    /// Like `RationalPolynomial.series`, keeping the denominator factorized.
    #[pyo3(signature = (x, expansion_point, depth, depth_denom = 1, depth_is_absolute = true))]
    pub fn series(
        &self,
        x: PolyVariable,
        expansion_point: ConvertibleToExpression,
        depth: i64,
        depth_denom: i64,
        depth_is_absolute: bool,
        py: Python<'_>,
    ) -> PyResult<PythonSeries> {
        detach(py, || {
            RationalSeriesInput::Factorized(Cow::Borrowed(&self.poly)).series(
                x,
                expansion_point.to_expression().expr,
                depth,
                depth_denom,
                depth_is_absolute,
            )
        })
    }
}

/// A Symbolica rational polynomial.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "RationalPolynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonRationalPolynomial {
    pub poly: RationalPolynomial<IntegerRing, u16>,
}

#[derive(FromPyObject)]
pub enum InterpolationValue {
    Polynomial(PythonPolynomial),
    Rational(ConvertibleToRationalPolynomial),
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(
    InterpolationValue = PythonPolynomial | PythonRationalPolynomial | PythonExpression | PyInt
);

impl InterpolationValue {
    fn into_poly(self) -> PyResult<RationalPolynomial<IntegerRing, u16>> {
        match self {
            Self::Polynomial(p) => {
                let one = p.poly.one();
                Ok(RationalPolynomial::from_num_den(p.poly, one, &Z, false))
            }
            Self::Rational(r) => Ok(r.to_rational_polynomial()?.poly),
        }
    }
}

// A fixed set of samples has no spare verification points. Check the final
// candidate at every node, including ones that matched an earlier convergent.
fn thiele_interpolate<F: Field>(
    field: &F,
    x: PolyVariable,
    points: Vec<F::Element>,
    values: Vec<F::Element>,
) -> PyResult<(UnivariatePolynomial<F>, UnivariatePolynomial<F>)> {
    use crate::interpolation::{ThieleInterpolator, ThieleStatus};

    let mut t = ThieleInterpolator::with_capacity(field, points.len());
    let mut pending: Vec<_> = points.iter().zip(&values).collect();
    loop {
        let before = pending.len();
        // An agreement can become a disagreement after a later update.
        // Singular nodes can also become usable after another node.
        pending.retain(|&(point, value)| {
            t.check(point, value) || t.push(point.clone(), value.clone()) == ThieleStatus::Unlucky
        });
        if pending.is_empty() || pending.len() == before {
            break;
        }
    }
    if !points.iter().zip(&values).all(|(p, v)| t.check(p, v)) {
        return Err(exceptions::PyValueError::new_err(
            "No regular Thiele interpolant for these samples. Try more points or a different order.",
        ));
    }
    let (num, den) = t.candidate().unwrap();
    if num.len().max(den.len()) > u16::MAX as usize + 1 {
        return Err(exceptions::PyOverflowError::new_err(
            "Interpolant degree exceeds u16",
        ));
    }
    let x = Arc::new(x);
    let poly = |coefficients: &[F::Element]| {
        UnivariatePolynomial::from_coefficients(field, coefficients.to_vec(), x.clone())
    };
    Ok((poly(num), poly(den)))
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonRationalPolynomial {
    /// Copy the rational polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonRationalPolynomial>>(py) else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };
        match op {
            CompareOp::Eq => match other {
                PolynomialOrInteger::Integer(i) => Ok(self.poly.denominator.is_one()
                    && self.poly.numerator.is_constant()
                    && self.poly.numerator.get_constant()
                        == self.poly.numerator.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly == p.poly),
            },
            CompareOp::Ne => match other {
                PolynomialOrInteger::Integer(i) => Ok(!self.poly.denominator.is_one()
                    || !self.poly.numerator.is_constant()
                    || self.poly.numerator.get_constant()
                        != self.poly.numerator.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly != p.poly),
            },
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "Inequalities between polynomials are not allowed in {} {} {}",
                self.__str__()?,
                match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ge => ">=",
                    CompareOp::Gt => ">",
                    CompareOp::Le => "<=",
                    CompareOp::Lt => "<",
                    CompareOp::Ne => "!=",
                },
                match other {
                    PolynomialOrInteger::Integer(i) => i.to_string(),
                    PolynomialOrInteger::Polynomial(p) => p.__str__()?,
                }
            ))),
        }
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_variables().iter() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Convert the rational polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the rational polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the rational polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the rational polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the rational polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the rational polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    /// Convert the rational polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Add two rational polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial
    ///     The right-hand-side operand.
    pub fn __add__(&self, rhs: Self) -> Self {
        if self.poly.get_variables() == rhs.poly.get_variables() {
            Self {
                poly: &self.poly + &rhs.poly,
            }
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Self {
                poly: &new_self + &new_rhs,
            }
        }
    }

    /// Subtract rational polynomials `rhs` from `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial
    ///     The right-hand-side operand.
    pub fn __sub__(&self, rhs: Self) -> Self {
        if self.poly.get_variables() == rhs.poly.get_variables() {
            Self {
                poly: &self.poly - &rhs.poly,
            }
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Self {
                poly: &new_self - &new_rhs,
            }
        }
    }

    /// Multiply two rational polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial
    ///     The right-hand-side operand.
    pub fn __mul__(&self, rhs: Self) -> Self {
        if self.poly.get_variables() == rhs.poly.get_variables() {
            Self {
                poly: &self.poly * &rhs.poly,
            }
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Self {
                poly: &new_self * &new_rhs,
            }
        }
    }

    /// Divide the rational polynomial `self` by `rhs` if possible, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial
    ///     The right-hand-side operand.
    ///
    /// Raises
    /// ------
    /// ZeroDivisionError
    ///     If `rhs` is zero.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        if rhs.poly.is_zero() {
            return Err(exceptions::PyZeroDivisionError::new_err("division by zero"));
        }

        if self.poly.get_variables() == rhs.poly.get_variables() {
            Ok(Self {
                poly: &self.poly / &rhs.poly,
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Ok(Self {
                poly: &new_self / &new_rhs,
            })
        }
    }

    /// Negate the rational polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the greatest common divisor (GCD) of two rational polynomials.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial
    ///     The right-hand-side operand.
    pub fn gcd(&self, rhs: Self, py: Python<'_>) -> Self {
        if self.poly.get_variables() == rhs.poly.get_variables() {
            Self {
                poly: detach(py, || self.poly.gcd(&rhs.poly)),
            }
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Self {
                poly: detach(py, || new_self.gcd(&new_rhs)),
            }
        }
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
    /// >>> print(p.derivative(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to differentiate.
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .numerator
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    /// Expand in `x` about an exact rational number or rational function
    /// independent of `x`, treating other variables as parameters.
    /// The depth `depth / depth_denom` includes the specified power for an
    /// absolute depth, or counts from the lowest power for a relative depth.
    #[pyo3(signature = (x, expansion_point, depth, depth_denom = 1, depth_is_absolute = true))]
    pub fn series(
        &self,
        x: PolyVariable,
        expansion_point: ConvertibleToExpression,
        depth: i64,
        depth_denom: i64,
        depth_is_absolute: bool,
        py: Python<'_>,
    ) -> PyResult<PythonSeries> {
        detach(py, || {
            RationalSeriesInput::Plain(Cow::Borrowed(&self.poly)).series(
                x,
                expansion_point.to_expression().expr,
                depth,
                depth_denom,
                depth_is_absolute,
            )
        })
    }

    /// Compute the partial fraction decomposition in `x`.
    ///
    /// If `None` is passed, the expression will be decomposed in all variables
    /// which involves a potentially expensive Groebner basis computation.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
    /// >>> for pp in p.apart(x):
    /// >>>     print(pp)
    ///
    /// Parameters
    /// ----------
    /// x: Expression | None
    ///     The variable with respect to which to perform the partial-fraction decomposition.
    #[pyo3(signature = (x = None))]
    pub fn apart(&self, x: Option<PythonExpression>, py: Python<'_>) -> PyResult<Vec<Self>> {
        if let Some(x) = x {
            let id = match x.expr.as_view() {
                AtomView::Var(x) => x.get_symbol(),
                _ => {
                    return Err(exceptions::PyValueError::new_err(
                        "Invalid variable specified.",
                    ));
                }
            };

            let x = self
                .poly
                .get_variables()
                .iter()
                .position(|x| match x {
                    PolyVariable::Symbol(y) => *y == id,
                    _ => false,
                })
                .ok_or(exceptions::PyValueError::new_err(format!(
                    "Variable {} not found in polynomial",
                    x.__str__()?
                )))?;

            Ok(detach(py, || self.poly.apart(x))
                .into_iter()
                .map(|f| Self { poly: f })
                .collect())
        } else {
            Ok(detach(py, || self.poly.apart_multivariate())
                .into_iter()
                .map(|f| Self { poly: f })
                .collect())
        }
    }

    /// Create a new rational polynomial from a numerator and denominator polynomial.
    ///
    /// Raises
    /// ------
    /// ZeroDivisionError
    ///     If `den` is zero.
    #[new]
    pub fn __new__(num: &PythonPolynomial, den: &PythonPolynomial) -> PyResult<Self> {
        if den.poly.is_zero() {
            return Err(exceptions::PyZeroDivisionError::new_err("division by zero"));
        }

        Ok(Self {
            poly: RationalPolynomial::from_num_den(num.poly.clone(), den.poly.clone(), &Z, true),
        })
    }

    /// Convert the coefficients to finite fields with prime `prime`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `prime` is not an odd prime.
    /// ZeroDivisionError
    ///     If the denominator vanishes modulo `prime`.
    pub fn to_finite_field(&self, prime: u64) -> PyResult<PythonFiniteFieldRationalPolynomial> {
        let field = reconstruction::prime_field(prime)?;
        let den = self
            .poly
            .denominator
            .map_coeff(|c| c.to_finite_field(&field), field.clone());
        if den.is_zero() {
            return Err(vanishing_denominator(prime));
        }
        let num = self
            .poly
            .numerator
            .map_coeff(|c| c.to_finite_field(&field), field.clone());

        Ok(PythonFiniteFieldRationalPolynomial {
            poly: RationalPolynomial::from_num_den(num, den, &field, true),
        })
    }

    /// Get the numerator.
    pub fn numerator(&self) -> PythonPolynomial {
        PythonPolynomial {
            poly: (&self.poly.numerator).into(),
        }
    }

    /// Get the denominator.
    pub fn denominator(&self) -> PythonPolynomial {
        PythonPolynomial {
            poly: (&self.poly.denominator).into(),
        }
    }

    /// Parse a rational polynomial from a string.
    /// The list of all the variables must be provided.
    ///
    /// If this requirements is too strict, use `Expression.to_polynomial()` instead.
    ///
    ///
    /// Examples
    /// --------
    /// >>> e = Polynomial.parse('3/4*x^2+y+y*4', ['x', 'y'])
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the input is not a valid Symbolica rational polynomial.
    /// ZeroDivisionError
    ///     If the input divides by zero.
    #[pyo3(signature = (arg, vars, default_namespace = None))]
    #[classmethod]
    pub fn parse(
        _cls: &Bound<'_, PyType>,
        py: Python,
        arg: &str,
        vars: Vec<PyBackedStr>,
        default_namespace: Option<String>,
    ) -> PyResult<Self> {
        let mut var_map: Vec<PolyVariable> = vec![];
        let mut var_name_map = vec![];

        let namespace = DefaultNamespace {
            namespace: if let Some(ns) = default_namespace {
                intern_string(&ns).into()
            } else {
                get_namespace(py)?.into()
            },
            data: "",
            file: "".into(),
            line: 0,
        };

        for v in vars {
            let id = SymbolBuilder::new(namespace.attach_namespace(&v))
                .build()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            var_map.push(id.into());
            var_name_map.push((*v).into());
        }

        let e = Token::parse(arg, ParseSettings::polynomial())
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?
            .to_rational_polynomial(&Q, &Z, &Arc::new(var_map), &var_name_map)
            .map_err(|e| {
                rational_polynomial_parse_error(&e, || {
                    exceptions::PyZeroDivisionError::new_err("division by zero")
                })
            })?;

        Ok(Self { poly: e })
    }

    /// Interpolate a rational function of `x` from exact samples using Thiele's
    /// continued fraction. The sample points must be distinct rational numbers.
    /// Values may depend on parameters other than `x`.
    ///
    /// The result agrees with every sample. The interpolant can depend on the
    /// order of the samples. If a singularity prevents interpolation, try more
    /// points or a different order.
    ///
    /// Examples
    /// --------
    /// >>> x = S("x")
    /// >>> f = RationalPolynomial.interpolate(x, [0, 1, 2], [1, N(3)/2, N(5)/3])
    /// >>> assert f == ((2*x + 1)/(x + 1)).to_rational_polynomial()
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the samples are empty, mismatched, invalid or singular.
    #[classmethod]
    pub fn interpolate(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        x: PolyVariable,
        sample_points: Vec<ConvertibleToExpression>,
        values: Vec<InterpolationValue>,
    ) -> PyResult<Self> {
        if sample_points.len() != values.len() || values.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "Sample points and values must have the same nonzero length",
            ));
        }
        let points = sample_points
            .into_iter()
            .map(|p| {
                Rational::try_from(p.to_expression().expr).map_err(|_| {
                    exceptions::PyValueError::new_err("Sample points must be rational numbers")
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        if points.iter().collect::<HashSet<_>>().len() != points.len() {
            return Err(exceptions::PyValueError::new_err(
                "Sample points must be distinct",
            ));
        }

        detach(py, move || {
            let values = values
                .into_iter()
                .map(InterpolationValue::into_poly)
                .collect::<PyResult<Vec<_>>>()?;
            if values.iter().all(|v| v.is_constant()) {
                let values = values
                    .into_iter()
                    .map(|v| {
                        Rational::from((v.numerator.get_constant(), v.denominator.get_constant()))
                    })
                    .collect();
                let (num, den) = thiele_interpolate(&Q, x, points, values)?;
                // Any common factor of Thiele convergents would vanish at a
                // sample point, which the final checks have ruled out.
                return Ok(Self {
                    poly: RationalPolynomial::from_num_den(
                        num.to_multivariate(),
                        den.to_multivariate(),
                        &Z,
                        false,
                    ),
                });
            }

            let variable = x.to_atom();
            for v in &values {
                if v.get_variables()
                    .iter()
                    .enumerate()
                    .any(|(i, var)| v.depends_on(i) && var.to_atom().contains(&variable))
                {
                    return Err(exceptions::PyValueError::new_err(
                        "Sample values must be independent of the interpolation variable",
                    ));
                }
            }
            let field = RationalPolynomialField::new(Z);
            let points = points
                .into_iter()
                .map(|p| field.div(&field.nth(p.numerator()), &field.nth(p.denominator())))
                .collect();
            let (num, den) = thiele_interpolate(&field, x, points, values)?;
            let mut poly = &RationalPolynomial::from_univariate(num)
                / &RationalPolynomial::from_univariate(den);
            // Match the default variable order of Expression.to_rational_polynomial().
            poly.sort_variables();
            Ok(Self { poly })
        })
    }

    #[doc = reconstruction::rational_polynomial_reconstruct_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, verification_primes = 1, max_bad_primes = 0, max_primes = None, max_time = None, degree_race = true, degree_race_limit = None, denominator_hints = None, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        verification_primes: i64,
        max_bad_primes: i64,
        max_primes: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        denominator_hints: Option<Vec<reconstruction::DenominatorHint>>,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes,
            max_bad_primes,
            max_primes,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints,
            output_denominator_hints: None,
            shared_denominator_groups: None,
            verify_on_image_primes: false,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let (poly, stats) = reconstruction::reconstruct::<RationalPolynomial<IntegerRing, u16>>(
            py,
            &Z,
            &black_box,
            variables,
            settings,
            |py, poly| Self { poly }.into_py_any(py),
        )?;
        reconstruction::output(py, Self { poly }, &stats, return_stats)
    }

    #[doc = reconstruction::rational_polynomial_reconstruct_multiple_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, verification_primes = 1, max_bad_primes = 0, max_primes = None, max_time = None, degree_race = true, degree_race_limit = None, denominator_hints = None, output_denominator_hints = None, shared_denominator_groups = None, verify_on_image_primes = true, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_multiple(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        verification_primes: i64,
        max_bad_primes: i64,
        max_primes: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        denominator_hints: Option<Vec<reconstruction::DenominatorHint>>,
        output_denominator_hints: Option<
            std::collections::BTreeMap<i64, Vec<reconstruction::DenominatorHint>>,
        >,
        shared_denominator_groups: Option<Vec<Vec<i64>>>,
        verify_on_image_primes: bool,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes,
            max_bad_primes,
            max_primes,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints,
            output_denominator_hints,
            shared_denominator_groups,
            verify_on_image_primes,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let results = reconstruction::reconstruct_multiple::<RationalPolynomial<IntegerRing, u16>>(
            py,
            &Z,
            &black_box,
            variables,
            settings,
            |py, poly| Self { poly }.into_py_any(py),
        )?;
        reconstruction::multiple_output(py, results, |poly| Self { poly }, return_stats)
    }

    /// Convert the polynomial to an expression.
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        Ok(self.poly.to_expression().into())
    }
}

/// The error for a rational polynomial whose denominator is zero modulo `prime`.
fn vanishing_denominator(prime: u64) -> PyErr {
    exceptions::PyZeroDivisionError::new_err(format!("the denominator vanishes modulo {prime}"))
}

/// Convert an error from parsing a rational polynomial: `zero_division` for a
/// zero denominator, including a coefficient whose denominator vanishes in the
/// field, and a `ValueError` otherwise.
fn rational_polynomial_parse_error(e: &str, zero_division: impl FnOnce() -> PyErr) -> PyErr {
    if e.to_ascii_lowercase().contains("zero denominator") {
        zero_division()
    } else {
        exceptions::PyValueError::new_err(e.to_owned())
    }
}

/// A Symbolica rational polynomial over finite fields.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "FiniteFieldRationalPolynomial",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonFiniteFieldRationalPolynomial {
    pub poly: RationalPolynomial<Zp64, u16>,
}

impl PythonFiniteFieldRationalPolynomial {
    /// Return an error if `self` and `rhs` have different moduli.
    fn check_ring(&self, rhs: &Self) -> PyResult<()> {
        if self.poly.numerator.ring() != rhs.poly.numerator.ring() {
            Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ))
        } else {
            Ok(())
        }
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonFiniteFieldRationalPolynomial {
    /// Copy the rational polynomial.
    pub fn __copy__(&self) -> Self {
        Self {
            poly: self.poly.clone(),
        }
    }

    /// Deep copy the polynomial without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Compare two polynomials.
    fn __richcmp__(&self, o: Py<PyAny>, op: CompareOp, py: Python) -> PyResult<bool> {
        let Ok(other) = o.extract::<PolynomialOrInteger<PythonFiniteFieldRationalPolynomial>>(py)
        else {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare Polynomial with Polynomial or integer.",
            ));
        };
        match op {
            CompareOp::Eq => match other {
                PolynomialOrInteger::Integer(i) => Ok(self.poly.denominator.is_one()
                    && self.poly.numerator.is_constant()
                    && self.poly.numerator.get_constant()
                        == self.poly.numerator.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly == p.poly),
            },
            CompareOp::Ne => match other {
                PolynomialOrInteger::Integer(i) => Ok(!self.poly.denominator.is_one()
                    || !self.poly.numerator.is_constant()
                    || self.poly.numerator.get_constant()
                        != self.poly.numerator.ring().element_from_integer(i)),
                PolynomialOrInteger::Polynomial(p) => Ok(self.poly != p.poly),
            },
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "Inequalities between polynomials are not allowed in {} {} {}",
                self.__str__()?,
                match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ge => ">=",
                    CompareOp::Gt => ">",
                    CompareOp::Le => "<=",
                    CompareOp::Lt => "<",
                    CompareOp::Ne => "!=",
                },
                match other {
                    PolynomialOrInteger::Integer(i) => i.to_string(),
                    PolynomialOrInteger::Polynomial(p) => p.__str__()?,
                }
            ))),
        }
    }

    /// Get the list of variables in the internal ordering of the polynomial.
    pub fn get_variables(&self) -> PyResult<Vec<PythonExpression>> {
        let mut var_list = vec![];

        for x in self.poly.get_variables().iter() {
            match x {
                PolyVariable::Symbol(x) => {
                    var_list.push(Atom::var(*x).into());
                }
                PolyVariable::Temporary(_) => {
                    Err(exceptions::PyValueError::new_err(
                        "Temporary variable in polynomial".to_string(),
                    ))?;
                }
                PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                    var_list.push(a.as_ref().clone().into());
                }
            }
        }

        Ok(var_list)
    }

    /// Convert the rational polynomial into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Print the rational polynomial in a human-readable format.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the polynomial into a plain string, useful for importing and exporting.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.poly.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the rational polynomial into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns the plain formatted text. Set `mathml=False` for
    /// highlighted text. `page_size` (1–500) sets the initial preview and popup
    /// page size, and `font_size` the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages.
    #[pyo3(signature =
        (max_terms = None,
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = None,
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = None,
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        &self,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: Option<char>,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        display::algebraic::formatted_with_options(
            self.poly.clone(),
            display::print_options(
                mode.for_display(mathml),
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            ),
            page_size,
            font_size,
        )
    }

    /// Convert the rational polynomial into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.poly))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.poly.clone(),
            display::default_options(),
            page_size,
            None,
        )
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.poly.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the rational polynomial into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the rational polynomial into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.poly.display_text(
                &RenderOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    /// Convert the rational polynomial into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.poly.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Add two rational polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldRationalPolynomial
    ///     The right-hand-side operand.
    pub fn __add__(&self, rhs: Self) -> PyResult<Self> {
        self.check_ring(&rhs)?;

        if self.poly.get_variables() == rhs.poly.get_variables() {
            Ok(Self {
                poly: &self.poly + &rhs.poly,
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Ok(Self {
                poly: &new_self + &new_rhs,
            })
        }
    }

    /// Subtract rational polynomials `rhs` from `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldRationalPolynomial
    ///     The right-hand-side operand.
    pub fn __sub__(&self, rhs: Self) -> PyResult<Self> {
        self.check_ring(&rhs)?;

        if self.poly.get_variables() == rhs.poly.get_variables() {
            Ok(Self {
                poly: &self.poly - &rhs.poly,
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Ok(Self {
                poly: &new_self - &new_rhs,
            })
        }
    }

    /// Multiply two rational polynomials `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldRationalPolynomial
    ///     The right-hand-side operand.
    pub fn __mul__(&self, rhs: Self) -> PyResult<Self> {
        self.check_ring(&rhs)?;

        if self.poly.get_variables() == rhs.poly.get_variables() {
            Ok(Self {
                poly: &self.poly * &rhs.poly,
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Ok(Self {
                poly: &new_self * &new_rhs,
            })
        }
    }

    /// Divide the rational polynomial `self` by `rhs` if possible, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldRationalPolynomial
    ///     The right-hand-side operand.
    ///
    /// Raises
    /// ------
    /// ZeroDivisionError
    ///     If `rhs` is zero.
    pub fn __truediv__(&self, rhs: Self) -> PyResult<Self> {
        self.check_ring(&rhs)?;
        if rhs.poly.is_zero() {
            return Err(exceptions::PyZeroDivisionError::new_err("division by zero"));
        }

        if self.poly.get_variables() == rhs.poly.get_variables() {
            Ok(Self {
                poly: &self.poly / &rhs.poly,
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Ok(Self {
                poly: &new_self / &new_rhs,
            })
        }
    }

    /// Negate the rational polynomial.
    pub fn __neg__(&self) -> Self {
        Self {
            poly: self.poly.clone().neg(),
        }
    }

    /// Compute the greatest common divisor (GCD) of two rational polynomials.
    ///
    /// Parameters
    /// ----------
    /// rhs: FiniteFieldRationalPolynomial
    ///     The right-hand-side operand.
    pub fn gcd(&self, rhs: Self, py: Python<'_>) -> PyResult<Self> {
        self.check_ring(&rhs)?;

        if self.poly.get_variables() == rhs.poly.get_variables() {
            Ok(Self {
                poly: detach(py, || self.poly.gcd(&rhs.poly)),
            })
        } else {
            let mut new_self = self.poly.clone();
            let mut new_rhs = rhs.poly.clone();
            new_self.unify_variables(&mut new_rhs);
            Ok(Self {
                poly: detach(py, || new_self.gcd(&new_rhs)),
            })
        }
    }

    /// Get the modulus of the finite field.
    pub fn get_modulus(&self) -> u64 {
        self.poly.numerator.ring().get_prime()
    }

    /// Take a derivative in `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
    /// >>> print(p.derivative(x))
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to differentiate.
    pub fn derivative(&self, x: PythonExpression) -> PyResult<Self> {
        let x = self
            .poly
            .numerator
            .get_vars_ref()
            .iter()
            .position(|v| match (v, x.expr.as_view()) {
                (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(Self {
            poly: self.poly.derivative(x),
        })
    }

    /// Compute the partial fraction decomposition in `x`.
    ///
    /// If `None` is passed, the expression will be decomposed in all variables
    /// which involves a potentially expensive Groebner basis computation.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
    /// >>> for pp in p.apart(x):
    /// >>>     print(pp)
    ///
    /// Parameters
    /// ----------
    /// x: Expression | None
    ///     The variable with respect to which to perform the partial-fraction decomposition.
    #[pyo3(signature = (x = None))]
    pub fn apart(&self, x: Option<PythonExpression>, py: Python<'_>) -> PyResult<Vec<Self>> {
        let Some(x) = x else {
            return Ok(detach(py, || self.poly.apart_multivariate())
                .into_iter()
                .map(|f| Self { poly: f })
                .collect());
        };

        let id = match x.expr.as_view() {
            AtomView::Var(x) => x.get_symbol(),
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Invalid variable specified.",
                ));
            }
        };

        let x = self
            .poly
            .get_variables()
            .iter()
            .position(|x| match x {
                PolyVariable::Symbol(y) => *y == id,
                _ => false,
            })
            .ok_or(exceptions::PyValueError::new_err(format!(
                "Variable {} not found in polynomial",
                x.__str__()?
            )))?;

        Ok(detach(py, || self.poly.apart(x))
            .into_iter()
            .map(|f| Self { poly: f })
            .collect())
    }

    /// Create a new rational polynomial from a numerator and denominator polynomial.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `num` and `den` have different moduli.
    /// ZeroDivisionError
    ///     If `den` is zero.
    #[new]
    pub fn __new__(
        num: &PythonFiniteFieldPolynomial,
        den: &PythonFiniteFieldPolynomial,
    ) -> PyResult<Self> {
        if num.poly.ring() != den.poly.ring() {
            return Err(exceptions::PyValueError::new_err(
                "Polynomials have different rings",
            ));
        }
        if den.poly.is_zero() {
            return Err(exceptions::PyZeroDivisionError::new_err("division by zero"));
        }

        Ok(Self {
            poly: RationalPolynomial::from_num_den(
                num.poly.clone(),
                den.poly.clone(),
                num.poly.ring(),
                true,
            ),
        })
    }

    /// Get the numerator.
    pub fn numerator(&self) -> PythonFiniteFieldPolynomial {
        PythonFiniteFieldPolynomial {
            poly: self.poly.numerator.clone(),
        }
    }

    /// Get the denominator.
    pub fn denominator(&self) -> PythonFiniteFieldPolynomial {
        PythonFiniteFieldPolynomial {
            poly: self.poly.denominator.clone(),
        }
    }

    /// Evaluate the rational polynomial at point `values`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> f = E('(x*y+2*x+x^2)/(x-y)').to_rational_polynomial().to_finite_field(5)
    /// >>> f.evaluate([2, 4])
    ///
    /// Yields `2`.
    ///
    /// Parameters
    /// ----------
    /// values: Sequence[int]
    ///     The input value.
    ///
    /// Raises
    /// ------
    /// ZeroDivisionError
    ///     If the denominator vanishes at `values`.
    pub fn evaluate(&self, values: Vec<Integer>) -> PyResult<Integer> {
        if values.len() != self.poly.get_variables().len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Expected {} values, got {}",
                self.poly.get_variables().len(),
                values.len()
            )));
        }

        let field = self.poly.numerator.ring();
        let input = values
            .into_iter()
            .map(|x| field.element_from_integer(x))
            .collect::<Vec<_>>();

        let den = self.poly.denominator.replace_all(&input);
        if field.is_zero(&den) {
            return Err(exceptions::PyZeroDivisionError::new_err(
                "the denominator vanishes at this point",
            ));
        }
        let num = self.poly.numerator.replace_all(&input);

        Ok(field.to_integer(&field.div(&num, &den)))
    }

    /// Parse a rational polynomial from a string.
    /// The list of all the variables must be provided.
    ///
    /// If this requirements is too strict, use `Expression.to_polynomial()` instead.
    ///
    /// Examples
    /// --------
    /// >>> e = FiniteFieldRationalPolynomial.parse('3*x^2+y+y*4', ['x', 'y'], 17)
    ///
    /// Parameters
    /// ----------
    /// arg: str
    ///     The input value.
    /// vars: Sequence[str]
    ///     The variables treated as polynomial variables, in the given order.
    /// prime: int
    ///     The prime modulus of the finite field.
    /// default_namespace: str | None
    ///     The namespace assumed for unqualified symbols during parsing.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the input is not a valid Symbolica rational polynomial, or if `prime`
    ///     is not an odd prime.
    /// ZeroDivisionError
    ///     If a denominator in the input vanishes modulo `prime`.
    #[pyo3(signature = (arg, vars, prime, default_namespace = None))]
    #[classmethod]
    pub fn parse(
        _cls: &Bound<'_, PyType>,
        py: Python,
        arg: &str,
        vars: Vec<PyBackedStr>,
        prime: u64,
        default_namespace: Option<String>,
    ) -> PyResult<Self> {
        let mut var_map: Vec<PolyVariable> = vec![];
        let mut var_name_map = vec![];

        let namespace = DefaultNamespace {
            namespace: if let Some(ns) = default_namespace {
                intern_string(&ns).into()
            } else {
                get_namespace(py)?.into()
            },
            data: "",
            file: "".into(),
            line: 0,
        };

        for v in vars {
            let id = SymbolBuilder::new(namespace.attach_namespace(&v))
                .build()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            var_map.push(id.into());
            var_name_map.push((*v).into());
        }

        let field = reconstruction::prime_field(prime)?;
        let e = Token::parse(arg, ParseSettings::polynomial())
            .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?
            .to_rational_polynomial(&field, &field, &Arc::new(var_map), &var_name_map)
            .map_err(|e| rational_polynomial_parse_error(&e, || vanishing_denominator(prime)))?;

        Ok(Self { poly: e })
    }

    #[doc = reconstruction::finite_field_rational_polynomial_reconstruct_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, prime, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, max_time = None, degree_race = true, degree_race_limit = None, denominator_hints = None, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        prime: u64,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        denominator_hints: Option<Vec<reconstruction::DenominatorHint>>,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let field = reconstruction::prime_field(prime)?;
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes: 1,
            max_bad_primes: 0,
            max_primes: None,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints,
            output_denominator_hints: None,
            shared_denominator_groups: None,
            verify_on_image_primes: false,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let (poly, stats) = reconstruction::reconstruct::<RationalPolynomial<Zp64, u16>>(
            py,
            &field,
            &black_box,
            variables,
            settings,
            |py, poly| Self { poly }.into_py_any(py),
        )?;
        reconstruction::output(py, Self { poly }, &stats, return_stats)
    }

    #[doc = reconstruction::finite_field_rational_polynomial_reconstruct_multiple_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, variables, prime, *, method = "automatic", seed = None, verification_points = 3, initial_degree_bound = None, max_degree = None, bma_degree_bounds = None, max_probes = None, max_attempts = None, max_time = None, degree_race = true, degree_race_limit = None, denominator_hints = None, output_denominator_hints = None, shared_denominator_groups = None, batch = false, n_cores = 1, lookahead = "certain", progress = None, interrupt_check = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_multiple(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
        prime: u64,
        method: &str,
        seed: Option<u64>,
        verification_points: i64,
        initial_degree_bound: Option<i64>,
        max_degree: Option<i64>,
        bma_degree_bounds: Option<Vec<i64>>,
        max_probes: Option<i64>,
        max_attempts: Option<i64>,
        max_time: Option<f64>,
        degree_race: bool,
        degree_race_limit: Option<i64>,
        denominator_hints: Option<Vec<reconstruction::DenominatorHint>>,
        output_denominator_hints: Option<
            std::collections::BTreeMap<i64, Vec<reconstruction::DenominatorHint>>,
        >,
        shared_denominator_groups: Option<Vec<Vec<i64>>>,
        batch: bool,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let field = reconstruction::prime_field(prime)?;
        let settings = reconstruction::Settings {
            method: method.to_owned(),
            seed,
            verification_points,
            initial_degree_bound,
            max_degree,
            bma_degree_bounds,
            max_probes,
            max_attempts,
            verification_primes: 1,
            max_bad_primes: 0,
            max_primes: None,
            max_time,
            degree_race,
            degree_race_limit,
            denominator_hints,
            output_denominator_hints,
            shared_denominator_groups,
            verify_on_image_primes: false,
            batch,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        };
        let results = reconstruction::reconstruct_multiple::<RationalPolynomial<Zp64, u16>>(
            py,
            &field,
            &black_box,
            variables,
            settings,
            |py, poly| Self { poly }.into_py_any(py),
        )?;
        reconstruction::multiple_output(py, results, |poly| Self { poly }, return_stats)
    }

    /// Convert the rational polynomial to an expression.
    ///
    /// The coefficients are written in the symmetric representation.
    pub fn to_expression(&self) -> PyResult<PythonExpression> {
        let field = self.poly.numerator.ring();
        let poly = RationalPolynomial {
            numerator: self
                .poly
                .numerator
                .map_coeff(|x| field.to_symmetric_integer(x), Z),
            denominator: self
                .poly
                .denominator
                .map_coeff(|x| field.to_symmetric_integer(x), Z),
        };

        Ok(poly.to_expression().into())
    }
}

/// A type that can be converted to a rational polynomial.
#[derive(FromPyObject)]
pub enum ConvertibleToRationalPolynomial {
    Literal(PythonRationalPolynomial),
    Expression(ConvertibleToExpression),
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(ConvertibleToRationalPolynomial = PythonRationalPolynomial | PythonExpression);

impl ConvertibleToRationalPolynomial {
    pub fn to_rational_polynomial(self) -> PyResult<PythonRationalPolynomial> {
        match self {
            Self::Literal(l) => Ok(l),
            Self::Expression(e) => {
                let expr = &e.to_expression().expr;

                let poly = expr.try_to_rational_polynomial(&Q, &Z, None).map_err(|_| {
                    exceptions::PyValueError::new_err(
                        "Expression cannot be converted to a rational polynomial.".to_string(),
                    )
                })?;

                Ok(PythonRationalPolynomial { poly })
            }
        }
    }
}

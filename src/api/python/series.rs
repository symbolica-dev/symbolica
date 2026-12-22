use super::*;
use std::sync::{MutexGuard, PoisonError, TryLockError};

/// A series expansion class.
///
/// Supports standard arithmetic operations, such
/// as addition and multiplication.
///
/// Examples
/// --------
/// >>> x = S('x')
/// >>> s = E("(1-cos(x))/sin(x)").series(x, 0, 4)
/// >>> print(s)
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "Series", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonSeries {
    pub series: Series<AtomField>,
}

impl PythonSeries {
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
        self.series
            .display_text(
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
            .to_string()
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonSeries {
    /// Get the coefficient of the `exp`th power of the expansion variable.
    /// Exponents refer to powers of `(x - expansion_point)`, including negative
    /// and rational powers. Raises `IndexError` at or above the absolute order.
    pub fn __getitem__(&self, exp: ConvertibleToExpression) -> PyResult<PythonExpression> {
        self.get_coefficient(exp)
    }

    /// Get the coefficient of the term with exponent `exp`. Alternatively, use `series[exp]`.
    /// Known absent terms return zero. Raises `IndexError` when `exp` is at or
    /// above the absolute order, where the coefficient is unknown.
    pub fn get_coefficient(&self, exp: ConvertibleToExpression) -> PyResult<PythonExpression> {
        let idx = exp.to_expression().expr;
        let r: Rational = idx
            .try_into()
            .map_err(|e| exceptions::PyTypeError::new_err(e))?;

        self.series
            .coefficient(r.clone())
            .map(Into::into)
            .ok_or_else(|| {
                exceptions::PyIndexError::new_err(format!(
                "Coefficient at exponent {r} is unknown: series is known only below exponent {}",
                self.series.absolute_order()
            ))
            })
    }

    /// Return `(numerator, denominator, surplus)` for the reconstructed rational
    /// function in the original expansion variable. The lowest nonzero Taylor
    /// coefficient of the denominator at the expansion point is one. Surplus
    /// counts unused orders after factoring out the leading Laurent power.
    /// Raises `ValueError` for ramified series or insufficient precision.
    pub fn rational_reconstruct(
        &self,
        py: Python<'_>,
    ) -> PyResult<(PythonExpression, PythonExpression, usize)> {
        detach(py, || {
            // The expansion field preserves symbolic sums. Euclidean division
            // needs a common denominator to recognize exact cancellations
            // before it measures the degree of a remainder.
            let normalize = |a: AtomView<'_>, out: &mut Atom| {
                if matches!(a, AtomView::Add(_) | AtomView::Mul(_) | AtomView::Pow(_)) {
                    a.together_into(out);
                    true
                } else {
                    false
                }
            };
            let field = AtomField {
                custom_normalization: Some(Box::new(normalize)),
                ..self.series.get_field().clone()
            };
            let p = self
                .series
                .rational_reconstruct_with(&field, |c| field.normalize(c.clone()))
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            let expression = |poly: crate::poly::univariate::UnivariatePolynomial<AtomField>| {
                let x = poly.get_vars_ref().to_atom();
                Atom::sum(
                    poly.coefficients()
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| !c.is_zero())
                        .map(|(power, c)| x.pow(Integer::from(power)) * c),
                )
                .into()
            };
            Ok((
                expression(p.numerator),
                expression(p.denominator),
                p.surplus,
            ))
        })
    }

    /// Iterate over the terms of the series, yielding pairs of exponent and coefficient.
    #[gen_stub(override_return_type(type_repr = "typing.Iterator[tuple[Expression, Expression]]"))]
    pub fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let v: Vec<(PythonExpression, PythonExpression)> = (&self.series)
            .into_iter()
            .map(|(c, a)| (Atom::num(c).into(), a.clone().into()))
            .collect();

        v.into_pyobject(py)?.try_iter()
    }

    /// Add this series to `rhs`, returning the result.
    pub fn __add__(&self, rhs: SeriesOrExpression) -> PyResult<Self> {
        match rhs {
            SeriesOrExpression::Series(rhs) => Ok(Self {
                series: &self.series + &rhs.series,
            }),
            SeriesOrExpression::Expression(rhs) => Ok(Self {
                series: (&self.series + &rhs.expr)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
            }),
        }
    }

    /// Add this series to `rhs`, returning the result.
    pub fn __radd__(&self, rhs: &PythonExpression) -> PyResult<Self> {
        Ok(Self {
            series: (&self.series + &rhs.expr)
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn __sub__(&self, rhs: SeriesOrExpression) -> PyResult<Self> {
        match rhs {
            SeriesOrExpression::Series(rhs) => Ok(Self {
                series: &self.series - &rhs.series,
            }),
            SeriesOrExpression::Expression(rhs) => Ok(Self {
                series: (&self.series - &rhs.expr)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
            }),
        }
    }

    pub fn __rsub__(&self, lhs: &PythonExpression) -> PyResult<Self> {
        Ok(Self {
            series: (&lhs.expr - &self.series)
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn __mul__(&self, rhs: SeriesOrExpression) -> PyResult<Self> {
        match rhs {
            SeriesOrExpression::Series(rhs) => Ok(Self {
                series: &self.series * &rhs.series,
            }),
            SeriesOrExpression::Expression(rhs) => Ok(Self {
                series: (&self.series * &rhs.expr)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
            }),
        }
    }

    pub fn __rmul__(&self, lhs: &PythonExpression) -> PyResult<Self> {
        Ok(Self {
            series: (&self.series * &lhs.expr)
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    /// Return the reciprocal with the same relative precision. A series with
    /// no known nonzero coefficient raises `ValueError`.
    pub fn inv(&self, py: Python<'_>) -> PyResult<Self> {
        detach(py, || {
            Ok(Self {
                series: self
                    .series
                    .inv()
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
            })
        })
    }

    pub fn __truediv__(&self, rhs: SeriesOrExpression) -> PyResult<Self> {
        match rhs {
            SeriesOrExpression::Series(rhs) => Ok(Self {
                series: self
                    .series
                    .try_div(&rhs.series)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
            }),
            SeriesOrExpression::Expression(rhs) => Ok(Self {
                series: (&self.series / &rhs.expr)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
            }),
        }
    }

    pub fn __rtruediv__(&self, lhs: &PythonExpression) -> PyResult<Self> {
        Ok(Self {
            series: (&lhs.expr / &self.series)
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn __pow__(&self, exponent: i64, modulo: Option<i64>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        Ok(Self {
            series: self
                .series
                .rpow((exponent, 1).into())
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn __neg__(&self) -> Self {
        Self {
            series: -self.series.clone(),
        }
    }

    /// Convert the series into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.series.display_text(&PLAIN_PRINT_OPTIONS))
    }

    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.series.display_text(&DEFAULT_PRINT_OPTIONS))
    }

    /// Convert the series into an HTML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::algebraic_html(&self.series))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(&self, py: Python<'_>, page_size: usize) -> PyResult<Py<PyAny>> {
        display::algebraic::viewer(
            py,
            self.series.clone(),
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
        display::algebraic::formatted(self.series.clone(), display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display native MathML with paging in marimo.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::algebraic::formatted(self.series.clone(), display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the series into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        self.to_latex()
    }

    /// Convert the series into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.format_with_color_mode(
                PythonPrintMode::Symbolica,
                Some(80),
                4,
                true,
                false,
                true,
                true,
                Some([
                    244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
                ]),
                true,
                false,
                false,
                None,
                None,
                false,
                ('(', ')'),
                true,
                None,
                false,
                None,
                false,
                Some(100),
                None,
                ColorMode::Never,
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    /// Convert the series into a LaTeX string.
    pub fn to_latex(&self) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            self.series.display_text(&LATEX_PRINT_OPTIONS)
        ))
    }

    /// Convert the series into a human-readable string.
    ///
    /// Parameters
    /// ----------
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
    /// max_terms: int | None
    ///     The maximum number of terms to print before truncating the output.
    /// custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
    ///     Custom print data passed through to custom print callbacks.
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = Some([
                244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
            ]),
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

    /// Convert the series into a rich display object, with tunable settings.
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
            bracket_level_colors = Some([
                244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
            ]),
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
            self.series.clone(),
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

    pub fn sin(&self) -> PyResult<Self> {
        Ok(Self {
            series: self
                .series
                .sin()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn cos(&self) -> PyResult<Self> {
        Ok(Self {
            series: self
                .series
                .cos()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn exp(&self) -> PyResult<Self> {
        Ok(Self {
            series: self
                .series
                .exp()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn log(&self) -> PyResult<Self> {
        Ok(Self {
            series: self
                .series
                .log()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    #[pyo3(signature=(num, den = 1))]
    pub fn pow(&self, num: i64, den: i64) -> PyResult<Self> {
        Ok(Self {
            series: self
                .series
                .rpow((num, den).into())
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    pub fn spow(&self, pow: &Self) -> PyResult<Self> {
        Ok(Self {
            series: self
                .series
                .pow(&pow.series)
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
        })
    }

    /// Substitute `x = expansion_point + scale*variable` and expand about zero.
    /// The variable defaults to `x`. The scale must be nonzero and independent
    /// of the original and new variables. Fractional powers use a common
    /// symbolic root of the scale.
    ///
    /// Examples
    /// --------
    /// >>> d, eps = S("d", "eps")
    /// >>> f = (d / (d - 4)).to_rational_polynomial()
    /// >>> s = f.series(d, 4, 2).rescale(-2, variable=eps)
    /// >>> assert s.to_expression() == 1 - 2 / eps
    #[pyo3(signature = (scale, *, variable = None))]
    pub fn rescale(
        &self,
        scale: ConvertibleToExpression,
        variable: Option<PolyVariable>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        detach(py, || {
            let scale = scale.to_expression().expr;
            let x = self.series.get_variable();
            let output = variable.filter(|v| v != x.as_ref());
            if scale.check_zero().is_true() {
                return Err(exceptions::PyValueError::new_err(
                    "variable scale must be nonzero",
                ));
            }
            if let Some(v) = &output
                && self.series.get_expansion_point().contains(v.to_atom())
            {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Expansion point depends on the output variable {v}"
                )));
            }
            for v in std::iter::once(x.as_ref()).chain(&output) {
                let atom = v.to_atom();
                if scale.contains(&atom) {
                    return Err(exceptions::PyValueError::new_err(format!(
                        "Scale depends on {v}"
                    )));
                }
                if self.series.coefficients().iter().any(|c| c.contains(&atom)) {
                    return Err(exceptions::PyValueError::new_err(format!(
                        "Series coefficient depends on {v}"
                    )));
                }
            }
            let mut series = self
                .series
                .clone()
                .rescale_with_roots(scale)
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            if let Some(v) = output {
                series = series.with_variable(v);
            }
            Ok(Self { series })
        })
    }

    /// Shift the series by `e` units of the ramification.
    ///
    /// Parameters
    /// ----------
    /// e: int
    ///     The shift measured in units of the series ramification.
    pub fn shift(&self, e: isize) -> Self {
        Self {
            series: self.series.clone().mul_exp_units(e),
        }
    }

    /// Get the ramification.
    pub fn get_ramification(&self) -> usize {
        self.series.get_ramification()
    }

    /// Get the trailing exponent; the exponent of the first non-zero term.
    pub fn get_trailing_exponent(&self) -> PyResult<(i64, i64)> {
        let r = self.series.get_trailing_exponent();
        if let Integer::Single(n) = r.numerator_ref() {
            if let Integer::Single(d) = r.denominator_ref() {
                return Ok((*n, *d));
            }
        }

        Err(exceptions::PyValueError::new_err("Order is too large"))
    }

    /// Get the relative order.
    pub fn get_relative_order(&self) -> PyResult<(i64, i64)> {
        let r = self.series.relative_order();
        if let Integer::Single(n) = r.numerator_ref() {
            if let Integer::Single(d) = r.denominator_ref() {
                return Ok((*n, *d));
            }
        }

        Err(exceptions::PyValueError::new_err("Order is too large"))
    }

    /// Get the absolute order.
    pub fn get_absolute_order(&self) -> PyResult<(i64, i64)> {
        let r = self.series.absolute_order();
        if let Integer::Single(n) = r.numerator_ref() {
            if let Integer::Single(d) = r.denominator_ref() {
                return Ok((*n, *d));
            }
        }

        Err(exceptions::PyValueError::new_err("Order is too large"))
    }

    /// Convert the stored terms into an expression, discarding the unknown remainder.
    pub fn to_expression(&self) -> PythonExpression {
        self.series.to_atom().into()
    }
}

type Stream = TermStreamer<CompressorWriter<BufWriter<File>>>;

thread_local! {
    /// The addresses of the term streamers that an operation which waits for the code
    /// running on this thread uses: the term streamers whose operation runs a Python
    /// callback on this thread, and those that this thread holds the lock of. The
    /// latter matters on a Rayon worker thread, which runs unrelated jobs while it
    /// waits for parallel work, so that a callback of another operation can run on
    /// the thread that holds a term streamer. Using such a term streamer would wait for
    /// the operation that holds it, so it raises an error instead.
    static STREAMS_IN_USE: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Marks term streamers as in use on the current thread until dropped.
struct InUseScope {
    len: usize,
}

impl InUseScope {
    fn enter(streams: &[usize]) -> Self {
        STREAMS_IN_USE.with_borrow_mut(|s| {
            let len = s.len();
            s.extend_from_slice(streams);
            InUseScope { len }
        })
    }
}

impl Drop for InUseScope {
    fn drop(&mut self) {
        STREAMS_IN_USE.with_borrow_mut(|s| s.truncate(self.len));
    }
}

/// Lock `stream`. A panic in an earlier operation, for example because a Python
/// callback raised an exception, poisons the lock. Keep using the stream in that
/// case, as a `RefCell` would.
fn lock_stream(stream: &Mutex<Stream>) -> MutexGuard<'_, Stream> {
    stream.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A term streamer that can handle large expressions, by
/// streaming terms to and from disk.
///
/// Threads
/// -------
/// A term streamer can be shared between threads. Calls on the same term streamer
/// wait for each other, without holding the GIL, so for example several threads can
/// push terms into one term streamer.
///
/// Calling a method of a term streamer from a callback of one of its own operations,
/// such as a Python function in the transformer of `map`, raises a `RuntimeError`.
/// Callbacks may use other term streamers, but callbacks on two threads that each use
/// the term streamer of the other thread's operation, for example when the
/// transformer of `s.map` pushes into `t` while that of `t.map` pushes into `s`,
/// wait for each other forever.
///
/// If an operation fails halfway, for example because a Python callback raised an
/// exception, the term streamer stays usable but may hold only part of its terms.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(name = "TermStreamer", subclass, frozen, module = "symbolica.core")]
pub struct PythonTermStreamer {
    /// The stream. Wait for its lock only without holding the GIL, as a Python
    /// callback of the operation that holds the lock attaches to Python.
    pub stream: Mutex<Stream>,
}

impl From<Stream> for PythonTermStreamer {
    fn from(stream: Stream) -> Self {
        PythonTermStreamer {
            stream: Mutex::new(stream),
        }
    }
}

impl PythonTermStreamer {
    fn address(&self) -> usize {
        self as *const Self as usize
    }

    /// Raise an error if the current thread runs a callback of an operation on this
    /// term streamer, or holds its lock, as waiting for the lock would then never end.
    fn check_not_in_use(&self) -> PyResult<()> {
        if STREAMS_IN_USE.with_borrow(|s| s.contains(&self.address())) {
            Err(exceptions::PyRuntimeError::new_err(
                "The term streamer cannot be used from a callback of one of its own operations, \
                 or from other work that runs on a thread while that thread waits in such an \
                 operation",
            ))
        } else {
            Ok(())
        }
    }

    /// The term streamers to mark as in use in the callbacks of an operation on this
    /// one: this one, and those in use on the thread that starts the operation.
    fn callback_scope(&self) -> Vec<usize> {
        let mut streams = STREAMS_IN_USE.with_borrow(|s| s.clone());
        streams.push(self.address());
        streams
    }

    /// Run the short operation `f` on the stream. If another thread holds the lock,
    /// wait for it without the GIL.
    fn with_stream<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Stream) -> R + Send,
    ) -> PyResult<R> {
        self.check_not_in_use()?;
        Ok(match self.stream.try_lock() {
            Ok(mut stream) => f(&mut stream),
            Err(TryLockError::Poisoned(e)) => f(&mut e.into_inner()),
            Err(TryLockError::WouldBlock) => detach(py, || f(&mut lock_stream(&self.stream))),
        })
    }

    /// Lock the stream and run `f` on it without the GIL.
    fn with_stream_detached<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Stream) -> R + Send,
    ) -> PyResult<R> {
        self.check_not_in_use()?;
        Ok(detach(py, || {
            let mut stream = lock_stream(&self.stream);
            let _held = InUseScope::enter(&[self.address()]);
            f(&mut stream)
        }))
    }

    /// Lock the streams of `self` and `other`, which must be different objects. Call
    /// this without the GIL.
    ///
    /// Never wait for one lock while holding the other, as the thread that holds the
    /// other lock may be running a Python callback that uses the first stream, or may
    /// be locking the same two streams in opposite roles. Instead, wait for one lock,
    /// try the other, and if that fails release the first and wait for the other.
    fn lock_pair<'a>(
        &'a self,
        other: &'a Self,
    ) -> (MutexGuard<'a, Stream>, MutexGuard<'a, Stream>) {
        debug_assert!(!std::ptr::eq(self, other));
        let (mut first, mut second) = (&self.stream, &other.stream);
        loop {
            let a = lock_stream(first);
            let b = match second.try_lock() {
                Ok(b) => b,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    drop(a);
                    std::mem::swap(&mut first, &mut second);
                    std::thread::yield_now();
                    continue;
                }
            };
            return if std::ptr::eq(first, &self.stream) {
                (a, b)
            } else {
                (b, a)
            };
        }
    }

    fn transformer_state(stats_to_file: Option<String>) -> PyResult<TransformerState> {
        Ok(if let Some(stats_to_file) = stats_to_file {
            let file = File::create(stats_to_file).map_err(|e| {
                exceptions::PyIOError::new_err(format!(
                    "Could not create file for transformer statistics: {e}",
                ))
            })?;
            TransformerState {
                stats_export: Some(Arc::new(Mutex::new(BufWriter::new(file)))),
                ..Default::default()
            }
        } else {
            TransformerState::default()
        })
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonTermStreamer {
    /// Create a new term streamer with a given path for its files,
    /// the maximum size of the memory buffer and the number of cores.
    #[pyo3(signature = (path = None, max_mem_bytes = None, n_cores = None))]
    #[new]
    pub fn __new__(
        path: Option<&str>,
        max_mem_bytes: Option<usize>,
        n_cores: Option<usize>,
    ) -> PyResult<Self> {
        let d = TermStreamerConfig::default();

        Ok(TermStreamer::new(TermStreamerConfig {
            n_cores: n_cores.unwrap_or(d.n_cores),
            max_mem_bytes: max_mem_bytes.unwrap_or(d.max_mem_bytes),
            path: path.map(|x| x.into()).unwrap_or(d.path),
        })
        .into())
    }

    /// Add this expression to `other`, returning the result.
    ///
    pub fn __add__(&self, rhs: &Self, py: Python<'_>) -> PyResult<Self> {
        self.check_not_in_use()?;
        rhs.check_not_in_use()?;

        Ok(detach(py, || {
            if std::ptr::eq(self, rhs) {
                let mut stream = lock_stream(&self.stream);
                let _held = InUseScope::enter(&[self.address()]);
                let mut sum = stream.map_single_thread(|x| x);
                sum += &mut *stream;
                sum
            } else {
                let (mut a, mut b) = self.lock_pair(rhs);
                let _held = InUseScope::enter(&[self.address(), rhs.address()]);
                &mut *a + &mut *b
            }
        })
        .into())
    }

    pub fn __iadd__(&self, rhs: &Self, py: Python<'_>) -> PyResult<()> {
        self.check_not_in_use()?;
        rhs.check_not_in_use()?;

        detach(py, || {
            if std::ptr::eq(self, rhs) {
                let mut stream = lock_stream(&self.stream);
                let _held = InUseScope::enter(&[self.address()]);
                let mut sum = stream.map_single_thread(|x| x);
                sum += &mut *stream;
                *stream = sum;
            } else {
                let (mut a, mut b) = self.lock_pair(rhs);
                let _held = InUseScope::enter(&[self.address(), rhs.address()]);
                *a += &mut *b;
            }
        });
        Ok(())
    }

    /// Clear all terms from the term streamer.
    pub fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.with_stream(py, |stream| stream.clear())
    }

    /// Load terms and their state from a binary stream into the term streamer.
    /// The state will be merged with the current one. If a symbol has conflicting attributes, the conflict
    /// can be resolved using the renaming function `conflict_fn`.
    ///
    /// A term stream can be exported using `TermStreamer.save`.

    #[pyo3(signature = (filename, conflict_fn=None))]
    pub fn load(
        &self,
        filename: &str,
        #[gen_stub(override_type(type_repr = "typing.Optional[typing.Callable[[str], str]]"))]
        conflict_fn: Option<Py<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<u64> {
        let f = File::open(filename)
            .map_err(|e| exceptions::PyIOError::new_err(format!("Could not read file: {e}")))?;
        let scope = self.callback_scope();

        // the conflict function attaches again when it is called
        self.with_stream_detached(py, move |stream| {
            let _scope = InUseScope::enter(&scope);
            let mut reader = brotli::Decompressor::new(BufReader::new(f), 4096);
            stream.import(
                &mut reader,
                match conflict_fn {
                    Some(f) => Some(Box::new(move |name: &str| -> SmartString<LazyCompact> {
                        Python::attach(|py| {
                            f.call1(py, (name,)).unwrap().extract::<String>(py).unwrap()
                        })
                        .into()
                    })),
                    None => None,
                },
            )
        })?
        .map_err(|e| exceptions::PyIOError::new_err(format!("Could not read file: {e}")))
    }

    /// Export terms and their state to a binary stream.
    /// The resulting file can be read back using `TermStreamer.load` or
    /// by using `Expression.load`. In the latter case, the whole term stream will be read into memory
    /// as a single expression.
    #[pyo3(signature = (filename, compression_level=9))]
    pub fn save(&self, filename: &str, compression_level: u32, py: Python<'_>) -> PyResult<()> {
        let f = File::create(filename)
            .map_err(|e| exceptions::PyIOError::new_err(format!("Could not create file: {e}")))?;
        self.with_stream_detached(py, move |stream| {
            let mut writer = CompressorWriter::new(BufWriter::new(f), 4096, compression_level, 22);
            stream.export(&mut writer)
        })?
        .map_err(exceptions::PyIOError::new_err)
    }

    /// Get the total number of bytes of the stream.
    pub fn get_byte_size(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_stream(py, |stream| stream.get_byte_size())
    }

    /// Return true iff the stream fits in memory.
    pub fn fits_in_memory(&self, py: Python<'_>) -> PyResult<bool> {
        self.with_stream(py, |stream| stream.fits_in_memory())
    }

    /// Get the number of terms in the stream.
    pub fn get_num_terms(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_stream(py, |stream| stream.get_num_terms())
    }

    /// Add an expression to the term stream.
    pub fn push(&self, expr: PythonExpression, py: Python<'_>) -> PyResult<()> {
        self.check_not_in_use()?;
        let expr = expr.expr;

        let mut stream = match self.stream.try_lock() {
            Ok(stream) => stream,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                detach(py, move || {
                    let mut stream = lock_stream(&self.stream);
                    let _held = InUseScope::enter(&[self.address()]);
                    stream.push(expr)
                });
                return Ok(());
            }
        };

        // only release the GIL if the memory buffer may be sorted and written to disk,
        // as releasing it costs more than pushing a few terms
        if stream.push_may_flush(expr.as_view()) {
            let stream = &mut *stream;
            detach(py, move || {
                let _held = InUseScope::enter(&[self.address()]);
                stream.push(expr)
            });
        } else {
            stream.push(expr);
        }
        Ok(())
    }

    /// Sort and fuse all terms in the stream.
    pub fn normalize(&self, py: Python<'_>) -> PyResult<()> {
        self.with_stream_detached(py, |stream| stream.normalize())
    }

    /// Create a new term streamer with a given path for its files,
    /// the maximum size of the memory buffer and the number of cores.
    ///
    /// Parameters
    /// ----------
    /// path: str | None
    ///     The directory used for the streamer's temporary files.
    /// max_mem_bytes: int | None
    ///     The maximum in-memory buffer size in bytes.
    /// n_cores: int | None
    ///     The number of CPU cores used for streaming operations.
    pub fn to_expression(&self, py: Python<'_>) -> PyResult<PythonExpression> {
        Ok(self
            .with_stream_detached(py, |stream| stream.to_expression())?
            .into())
    }

    /// Apply a transformer to all terms in the stream.
    ///
    /// Parameters
    /// ----------
    /// op: Transformer
    ///     The transformer to apply.
    /// stats_to_file: str, optional
    ///     If set, the output of the `stats` transformer will be written to a file in JSON format.
    #[pyo3(signature = (op, stats_to_file=None))]
    pub fn map(
        &self,
        op: PythonTransformer,
        stats_to_file: Option<String>,
        py: Python,
    ) -> PyResult<Self> {
        let state = Self::transformer_state(stats_to_file)?;
        let scope = self.callback_scope();

        // release the GIL as Python functions may be called from
        // within the term mapper
        self.with_stream_detached(py, move |stream| {
            // map every term in the expression
            stream
                .map(|x| {
                    let _scope = InUseScope::enter(&scope);
                    let mut out = Atom::default();
                    let _ = Workspace::get_local().with(|ws| {
                        let _ = Transformer::execute_chain(
                            x.as_view(),
                            &op.chain,
                            ws,
                            &state,
                            &mut out,
                        )
                        .unwrap_or_else(|e| {
                            // TODO: capture and abort the parallel run
                            panic!("Transformer failed during parallel execution: {e:?}")
                        });
                    });
                    out
                })
                .into()
        })
    }

    /// Apply a transformer to all terms in the stream using a single thread.
    ///
    /// Parameters
    /// ----------
    /// op: Transformer
    ///     The transformer to apply.
    /// stats_to_file: str, optional
    ///     If set, the output of the `stats` transformer will be written to a file in JSON format.
    #[pyo3(signature = (op, stats_to_file=None))]
    pub fn map_single_thread(
        &self,
        op: PythonTransformer,
        stats_to_file: Option<String>,
        py: Python,
    ) -> PyResult<Self> {
        let state = Self::transformer_state(stats_to_file)?;
        let scope = self.callback_scope();

        // release the GIL as Python functions may be called from
        // within the term mapper
        self.with_stream_detached(py, move |stream| {
            let _scope = InUseScope::enter(&scope);
            // map every term in the expression
            stream
                .map_single_thread(|x| {
                    let mut out = Atom::default();
                    Workspace::get_local().with(|ws| {
                        let _ = Transformer::execute_chain(
                            x.as_view(),
                            &op.chain,
                            ws,
                            &state,
                            &mut out,
                        )
                        .unwrap_or_else(|e| panic!("Transformer failed during execution: {e:?}"));
                    });
                    out
                })
                .into()
        })
    }
}

self_cell!(
    #[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
    #[pyclass(skip_from_py_object, name = "AtomIterator", module = "symbolica.core")]
    pub struct PythonAtomIterator {
        owner: Py<PythonExpression>,
        #[covariant]
        dependent: ListIterator,
    }
);

impl PythonAtomIterator {
    /// Create a self-referential structure for the iterator.
    pub fn from_expr(expr: Py<PythonExpression>) -> PythonAtomIterator {
        PythonAtomIterator::new(expr, |expr| match expr.get().expr.as_view() {
            AtomView::Add(a) => a.iter(),
            AtomView::Mul(m) => m.iter(),
            AtomView::Fun(f) => f.iter(),
            AtomView::Pow(p) => p.iter(),
            _ => unreachable!(),
        })
    }

    /// Create a self-referential structure for the iterator.
    pub fn term_iter(expr: Py<PythonExpression>) -> PythonAtomIterator {
        PythonAtomIterator::new(expr, |expr| match expr.get().expr.as_view() {
            AtomView::Add(a) => a.iter(),
            e => ListIterator::from_one(e),
        })
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonAtomIterator {
    /// Create the iterator.
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[gen_stub(override_return_type(type_repr = "Expression"))]
    fn __next__(&mut self) -> Option<PythonExpression> {
        self.with_dependent_mut(|_, i| {
            i.next().map(|e| {
                let mut owned = Atom::default();
                owned.set_from_view(&e);
                owned.into()
            })
        })
    }
}

type OwnedMatch = (Pattern, Atom, Condition<PatternRestriction>, MatchSettings);
type MatchIterator<'a> = PatternAtomTreeIterator<'a, 'a>;

self_cell!(
    /// An iterator over matches.
    #[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
    #[pyclass(skip_from_py_object, name = "MatchIterator", module = "symbolica.core")]
    pub struct PythonMatchIterator {
        owner: OwnedMatch,
        #[not_covariant]
        dependent: MatchIterator,
    }
);

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonMatchIterator {
    /// Create the iterator.
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Return the next match.
    #[gen_stub(override_return_type(type_repr = "builtins.dict[Expression, Expression]"))]
    fn __next__(&mut self, py: Python) -> Option<HashMap<PythonExpression, PythonExpression>> {
        // A condition has no held transformers, which could run Python callbacks on
        // worker threads, as a Condition returned by a match callback is evaluated
        // without the GIL. Keep the GIL for the Python callbacks of the condition.
        let keep_gil = replacement_keeps_gil(None, Some(&self.borrow_owner().2));
        detach_unless_callbacks(py, keep_gil, || {
            self.with_dependent_mut(|_, i| {
                i.next().map(|m| {
                    m.into_iter()
                        .map(|(k, v)| (Atom::var(k).into(), { v.into() }))
                        .collect()
                })
            })
        })
    }
}

type OwnedReplace = (
    Pattern,
    Atom,
    ReplaceWith<'static>,
    Condition<PatternRestriction>,
    MatchSettings,
);
type ReplaceIteratorOne<'a> = ReplaceIterator<'a, 'a>;

self_cell!(
    /// An iterator over all single replacements.
    #[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
    #[pyclass(
        skip_from_py_object,
        name = "ReplaceIterator",
        module = "symbolica.core"
    )]
    pub struct PythonReplaceIterator {
        owner: OwnedReplace,
        #[not_covariant]
        dependent: ReplaceIteratorOne,
    }
);

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonReplaceIterator {
    /// Create the iterator.
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Return the next replacement.
    #[gen_stub(override_return_type(type_repr = "Expression"))]
    fn __next__(&mut self, py: Python) -> PyResult<Option<PythonExpression>> {
        // Held transformers in the right-hand side may run Python callbacks on worker
        // threads, which deadlock if this thread keeps the GIL while it waits for them.
        let (_, _, rhs, condition, _) = self.borrow_owner();
        let keep_gil = replacement_keeps_gil(Some(rhs), Some(condition));
        detach_unless_callbacks(py, keep_gil, || {
            self.with_dependent_mut(|_, i| Ok(i.next().map(|x| x.into())))
        })
    }
}

/// A helper enum to extract either a polynomial or an integer.
#[derive(FromPyObject)]
pub enum PolynomialOrInteger<T> {
    Polynomial(T),
    Integer(Integer),
}

#[cfg(feature = "python_stubgen")]
impl<T: PyStubType> PyStubType for PolynomialOrInteger<T> {
    fn type_output() -> TypeInfo {
        T::type_output() | Integer::type_output()
    }
    fn type_input() -> TypeInfo {
        T::type_input() | Integer::type_input()
    }
}

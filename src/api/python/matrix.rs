use super::*;
use pyo3::PyRefMut;
use std::collections::hash_map::Entry;
use std::sync::{Condvar, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// The matrices that are changed in place, by the address of their Python object, and
/// the thread that changes each.
static MATRICES_IN_MUTATION: LazyLock<(Mutex<HashMap<usize, ThreadId>>, Condvar)> =
    LazyLock::new(|| (Mutex::new(HashMap::default()), Condvar::new()));

/// How long an in-place method waits for reads of the matrix on other threads to end,
/// before it raises an error.
const MAX_BORROW_WAIT: Duration = Duration::from_secs(1);

/// The exclusive right of a thread to change a matrix in place, from reading the
/// matrix until storing the result. Released when dropped.
struct MutationTurn(usize);

impl MutationTurn {
    /// Take the turn to change `matrix` if no thread has it. Raise an error if the
    /// current thread has it, as waiting for it would never end.
    fn try_take(matrix: usize) -> PyResult<Option<Self>> {
        let (busy, _) = &*MATRICES_IN_MUTATION;
        let mut busy = busy.lock().unwrap_or_else(PoisonError::into_inner);
        let thread = std::thread::current().id();
        match busy.entry(matrix) {
            Entry::Vacant(e) => {
                e.insert(thread);
                Ok(Some(MutationTurn(matrix)))
            }
            Entry::Occupied(e) if *e.get() == thread => Err(exceptions::PyRuntimeError::new_err(
                "Already borrowed: the matrix is changed in place while it is changed in place on the same thread",
            )),
            Entry::Occupied(_) => Ok(None),
        }
    }

    /// Wait for the turn to change `matrix`, which another thread has. Call this
    /// without the GIL, as the thread that has the turn may need the GIL to finish.
    fn take(matrix: usize) -> Self {
        let (busy, released) = &*MATRICES_IN_MUTATION;
        let mut busy = busy.lock().unwrap_or_else(PoisonError::into_inner);
        let thread = std::thread::current().id();
        loop {
            if let Entry::Vacant(e) = busy.entry(matrix) {
                e.insert(thread);
                return MutationTurn(matrix);
            }
            busy = released.wait(busy).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Drop for MutationTurn {
    fn drop(&mut self) {
        let (busy, released) = &*MATRICES_IN_MUTATION;
        busy.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.0);
        released.notify_all();
    }
}

/// A scalar or a matrix.
#[derive(FromPyObject)]
pub enum ScalarOrMatrix {
    Scalar(ConvertibleToRationalPolynomial),
    Matrix(PythonMatrix),
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(ScalarOrMatrix = ConvertibleToRationalPolynomial | PythonMatrix);

/// A Symbolica matrix with rational polynomial coefficients.
///
/// Threads
/// -------
/// A matrix can be shared between threads. The in-place methods `row_reduce`,
/// `swap_rows` and `swap_cols` wait for each other, without holding the GIL. They
/// store their result at once: a thread that reads the matrix while another thread
/// row-reduces it sees the matrix as it was before the reduction. Printing and `map`
/// work on a copy of the matrix, so their callbacks, such as the `print` function of a
/// symbol, can change the matrix in place.
///
/// Under free-threaded Python, a read that coincides with the moment that an in-place
/// method stores its result can still raise a `RuntimeError` saying that the matrix is
/// already borrowed. So can an in-place method that waits more than a second for a
/// read on another thread to finish.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "Matrix", subclass, module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonMatrix {
    pub matrix: Matrix<RationalPolynomialField<IntegerRing, u16>>,
}

impl PythonMatrix {
    /// Take the turn to change `slf` in place, waiting without the GIL while another
    /// thread changes it.
    fn mutation_turn(slf: &Bound<'_, Self>) -> PyResult<MutationTurn> {
        let matrix = slf.as_ptr() as usize;
        Ok(match MutationTurn::try_take(matrix)? {
            Some(turn) => turn,
            None => slf.py().detach(|| MutationTurn::take(matrix)),
        })
    }

    /// Borrow `slf` mutably. Call this only with the turn to change `slf`, so that no
    /// other thread borrows it mutably. Methods that read the matrix neither release
    /// the GIL nor run Python code while they borrow it, but another thread may still
    /// read it while the GIL switches threads, or at any time under free-threaded
    /// Python, so wait without the GIL until it is done. Raise an error if a read
    /// takes longer than `MAX_BORROW_WAIT`, for example because it runs on this thread.
    fn borrow_mut_with_turn<'py>(
        slf: &Bound<'py, Self>,
        _turn: &MutationTurn,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let start = Instant::now();
        let mut pause = Duration::from_micros(10);
        loop {
            match slf.try_borrow_mut() {
                Ok(matrix) => return Ok(matrix),
                Err(e) if start.elapsed() >= MAX_BORROW_WAIT => return Err(e.into()),
                Err(_) => {}
            }
            slf.py().check_signals()?;
            slf.py().detach(|| std::thread::sleep(pause));
            pause = (pause * 2).min(Duration::from_millis(10));
        }
    }

    /// Copy the matrix out of `slf`, so that no borrow is held while the GIL is released
    /// or Python code runs, for example a print function of a symbol.
    fn snapshot(slf: &Bound<'_, Self>) -> PyResult<Self> {
        Ok(slf.try_borrow()?.clone())
    }

    fn unify(&self, rhs: &PythonMatrix) -> (PythonMatrix, PythonMatrix) {
        let mut self_data = self.matrix.clone().into_vec();
        let n_self = self_data.len();
        self_data.extend(rhs.matrix.clone().into_vec());
        RationalPolynomial::unify_variables_list(&mut self_data);
        let new_rhs_data = self_data.split_off(n_self);

        (
            PythonMatrix {
                matrix: Matrix::from_linear(
                    self_data,
                    self.matrix.nrows() as u32,
                    self.matrix.ncols() as u32,
                    RationalPolynomialField::new(Z),
                )
                .unwrap(),
            },
            PythonMatrix {
                matrix: Matrix::from_linear(
                    new_rhs_data,
                    rhs.matrix.nrows() as u32,
                    rhs.matrix.ncols() as u32,
                    RationalPolynomialField::new(Z),
                )
                .unwrap(),
            },
        )
    }

    fn unify_scalar(
        &self,
        rhs: &PythonRationalPolynomial,
    ) -> (PythonMatrix, PythonRationalPolynomial) {
        let mut self_data = self.matrix.clone().into_vec();
        self_data.push(rhs.poly.clone());
        RationalPolynomial::unify_variables_list(&mut self_data);
        let new_rhs = self_data.pop().unwrap();

        (
            PythonMatrix {
                matrix: Matrix::from_linear(
                    self_data,
                    self.matrix.nrows() as u32,
                    self.matrix.ncols() as u32,
                    RationalPolynomialField::new(Z),
                )
                .unwrap(),
            },
            PythonRationalPolynomial { poly: new_rhs },
        )
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonMatrix {
    /// Create a new zeroed matrix with `nrows` rows and `ncols` columns.
    #[new]
    pub fn new(nrows: u32, ncols: u32) -> PyResult<PythonMatrix> {
        if nrows == 0 || ncols == 0 {
            return Err(exceptions::PyValueError::new_err(
                "The matrix must have at least one row and one column",
            ));
        }

        Ok(PythonMatrix {
            matrix: Matrix::new(nrows, ncols, RationalPolynomialField::new(Z)),
        })
    }

    /// Create a new square matrix with `nrows` rows and ones on the main diagonal and zeroes elsewhere.
    #[classmethod]
    pub fn identity(_cls: &Bound<'_, PyType>, nrows: u32) -> PyResult<PythonMatrix> {
        if nrows == 0 {
            return Err(exceptions::PyValueError::new_err(
                "The matrix must have at least one row and one column",
            ));
        }

        Ok(PythonMatrix {
            matrix: Matrix::identity(nrows, RationalPolynomialField::new(Z)),
        })
    }

    /// Create a new matrix with the scalars `diag` on the main diagonal and zeroes elsewhere.
    #[classmethod]
    pub fn eye(
        _cls: &Bound<'_, PyType>,
        diag: Vec<ConvertibleToRationalPolynomial>,
    ) -> PyResult<PythonMatrix> {
        if diag.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "The diagonal must have at least one entry",
            ));
        }

        let mut diag: Vec<_> = diag
            .into_iter()
            .map(|x| Ok(x.to_rational_polynomial()?.poly.clone()))
            .collect::<PyResult<_>>()?;

        // unify the entries
        RationalPolynomial::unify_variables_list(&mut diag);

        let field = RationalPolynomialField::new(Z);

        Ok(PythonMatrix {
            matrix: Matrix::eye(&diag, field),
        })
    }

    /// Create a new column vector from a list of scalars.
    #[classmethod]
    pub fn vec(
        _cls: &Bound<'_, PyType>,
        entries: Vec<ConvertibleToRationalPolynomial>,
    ) -> PyResult<PythonMatrix> {
        if entries.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "The matrix must have at least one row and one column",
            ));
        }

        let mut entries: Vec<_> = entries
            .into_iter()
            .map(|x| Ok(x.to_rational_polynomial()?.poly.clone()))
            .collect::<PyResult<_>>()?;

        // unify the entries
        RationalPolynomial::unify_variables_list(&mut entries);

        let field = RationalPolynomialField::new(Z);

        Ok(PythonMatrix {
            matrix: Matrix::new_vec(entries, field),
        })
    }

    /// Create a new zeroed matrix with `nrows` rows and `ncols` columns.
    ///
    /// Parameters
    /// ----------
    /// nrows: int
    ///     The number of rows.
    /// ncols: int
    ///     The number of columns.
    #[classmethod]
    pub fn from_linear(
        _cls: &Bound<'_, PyType>,
        nrows: u32,
        ncols: u32,
        entries: Vec<ConvertibleToRationalPolynomial>,
    ) -> PyResult<PythonMatrix> {
        if entries.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "The matrix must have at least one row and one column",
            ));
        }

        let mut entries: Vec<_> = entries
            .into_iter()
            .map(|x| Ok(x.to_rational_polynomial()?.poly.clone()))
            .collect::<PyResult<_>>()?;

        // unify the entries
        RationalPolynomial::unify_variables_list(&mut entries);

        let field = RationalPolynomialField::new(Z);

        Ok(PythonMatrix {
            matrix: Matrix::from_linear(entries, nrows, ncols, field)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Invalid matrix: {}", e)))?,
        })
    }

    /// Create a new matrix from a 2-dimensional vector of scalars.
    ///
    /// Parameters
    /// ----------
    /// entries: Sequence[Sequence[RationalPolynomial | Polynomial | Expression | int]]
    ///     The nested row entries of the matrix.
    #[classmethod]
    pub fn from_nested(
        cls: &Bound<'_, PyType>,
        entries: Vec<Vec<ConvertibleToRationalPolynomial>>,
    ) -> PyResult<PythonMatrix> {
        if entries.is_empty() || entries.iter().any(|x| x.is_empty()) {
            return Err(exceptions::PyValueError::new_err(
                "The matrix must have at least one row and one column",
            ));
        }

        let nrows = entries.len() as u32;
        let ncols = entries[0].len() as u32;

        if entries.iter().any(|x| x.len() != ncols as usize) {
            return Err(exceptions::PyValueError::new_err(
                "The matrix is not rectangular",
            ));
        }

        let entries: Vec<_> = entries.into_iter().flatten().collect();

        Self::from_linear(cls, nrows, ncols, entries)
    }

    /// Return the number of rows.
    pub fn nrows(&self) -> usize {
        self.matrix.nrows()
    }

    /// Return the number of columns.
    pub fn ncols(&self) -> usize {
        self.matrix.ncols()
    }

    /// Return true iff every entry in the matrix is zero.
    pub fn is_zero(&self) -> bool {
        self.matrix.is_zero()
    }

    /// Return true iff every non- main diagonal entry in the matrix is zero.
    pub fn is_diagonal(&self) -> bool {
        self.matrix.is_diagonal()
    }

    /// Return the transpose of the matrix.
    pub fn transpose(&self) -> PythonMatrix {
        PythonMatrix {
            matrix: self.matrix.transpose(),
        }
    }

    #[pyo3(signature = (row1, row2, start=0))]
    pub fn swap_rows(slf: &Bound<'_, Self>, row1: u32, row2: u32, start: u32) -> PyResult<()> {
        let turn = Self::mutation_turn(slf)?;
        let mut this = Self::borrow_mut_with_turn(slf, &turn)?;
        if row1 >= this.matrix.nrows() as u32 || row2 >= this.matrix.nrows() as u32 {
            return Err(exceptions::PyIndexError::new_err("Row index out of bounds"));
        }
        if start >= this.matrix.ncols() as u32 {
            return Err(exceptions::PyIndexError::new_err(
                "Start index out of bounds",
            ));
        }

        this.matrix.swap_rows(row1, row2, start);
        Ok(())
    }

    pub fn swap_cols(slf: &Bound<'_, Self>, col1: u32, col2: u32) -> PyResult<()> {
        let turn = Self::mutation_turn(slf)?;
        let mut this = Self::borrow_mut_with_turn(slf, &turn)?;
        if col1 >= this.matrix.ncols() as u32 || col2 >= this.matrix.ncols() as u32 {
            return Err(exceptions::PyIndexError::new_err(
                "Column index out of bounds",
            ));
        }

        this.matrix.swap_cols(col1, col2);
        Ok(())
    }

    /// Return the inverse of the matrix, if it exists.
    pub fn inv(slf: &Bound<'_, Self>, py: Python<'_>) -> PyResult<PythonMatrix> {
        let this = Self::snapshot(slf)?;
        Ok(PythonMatrix {
            matrix: detach(py, || this.matrix.inv())
                .map_err(|e| exceptions::PyValueError::new_err(format!("{}", e)))?,
        })
    }

    /// Return the determinant of the matrix.
    pub fn det(slf: &Bound<'_, Self>, py: Python<'_>) -> PyResult<PythonRationalPolynomial> {
        let this = Self::snapshot(slf)?;
        Ok(PythonRationalPolynomial {
            poly: detach(py, || this.matrix.det())
                .map_err(|e| exceptions::PyValueError::new_err(format!("{}", e)))?,
        })
    }

    /// Solve `A * x = b` for `x`, where `A` is the current matrix.
    ///
    /// Parameters
    /// ----------
    /// b: Matrix
    ///     The right-hand-side matrix `b` in `A * x = b`.
    pub fn solve(slf: &Bound<'_, Self>, b: PythonMatrix, py: Python<'_>) -> PyResult<PythonMatrix> {
        let (new_self, new_rhs) = slf.try_borrow()?.unify(&b);
        Ok(PythonMatrix {
            matrix: detach(py, || new_self.matrix.solve(&new_rhs.matrix))
                .map_err(|e| exceptions::PyValueError::new_err(format!("{}", e)))?,
        })
    }

    /// Solve `A * x = b` for `x`, where `A` is the current matrix and return any solution if the
    /// system is underdetermined.
    ///
    /// Parameters
    /// ----------
    /// b: Matrix
    ///     The right-hand-side matrix `b` in `A * x = b`.
    pub fn solve_any(
        slf: &Bound<'_, Self>,
        b: PythonMatrix,
        py: Python<'_>,
    ) -> PyResult<PythonMatrix> {
        let (new_self, new_rhs) = slf.try_borrow()?.unify(&b);
        Ok(PythonMatrix {
            matrix: detach(py, || new_self.matrix.solve_any(&new_rhs.matrix))
                .map_err(|e| exceptions::PyValueError::new_err(format!("{}", e)))?,
        })
    }

    /// Row-reduce the first `max_col` columns of the matrix in-place using Gaussian elimination and return the rank.
    ///
    /// The reduction runs on a copy of the matrix without the GIL, and the result is
    /// stored at the end, so other threads can read the matrix meanwhile. Concurrent
    /// in-place operations on the same matrix wait for each other.
    ///
    /// Parameters
    /// ----------
    /// max_col: int
    ///     The highest column index included in row reduction.
    pub fn row_reduce(slf: &Bound<'_, Self>, max_col: u32, py: Python<'_>) -> PyResult<usize> {
        let turn = Self::mutation_turn(slf)?;
        let mut matrix = slf.try_borrow()?.matrix.clone();
        let rank = detach(py, || matrix.row_reduce(max_col));
        let old = std::mem::replace(&mut Self::borrow_mut_with_turn(slf, &turn)?.matrix, matrix);
        drop(old);
        Ok(rank)
    }

    /// Augment the matrix with another matrix, e.g. create `[A B]` from matrix `A` and `B`.
    ///
    /// Returns an error when the matrices do not have the same number of rows.
    ///
    /// Parameters
    /// ----------
    /// b: Matrix
    ///     The matrix to append as additional columns.
    pub fn augment(&self, b: PythonMatrix) -> PyResult<PythonMatrix> {
        let (a, b) = self.unify(&b);

        Ok(PythonMatrix {
            matrix: a
                .matrix
                .augment(&b.matrix)
                .map_err(|e| exceptions::PyValueError::new_err(format!("{}", e)))?,
        })
    }

    /// Split the matrix into two matrices at column `index`.
    ///
    /// Parameters
    /// ----------
    /// index: int
    ///     The column index at which to split the matrix.
    pub fn split_col(&self, index: u32) -> PyResult<(PythonMatrix, PythonMatrix)> {
        let (a, b) = self
            .matrix
            .split_col(index)
            .map_err(|e| exceptions::PyValueError::new_err(format!("{}", e)))?;

        Ok((PythonMatrix { matrix: a }, PythonMatrix { matrix: b }))
    }

    /// Get the content of the matrix, i.e. the gcd of all entries.
    pub fn content(&self) -> PythonRationalPolynomial {
        PythonRationalPolynomial {
            poly: self.matrix.content(),
        }
    }

    /// Construct the same matrix, but with the content removed.
    pub fn primitive_part(&self) -> PythonMatrix {
        PythonMatrix {
            matrix: self.matrix.primitive_part(),
        }
    }

    /// Apply a function `f` to every entry of the matrix.
    ///
    /// Parameters
    /// ----------
    /// f: Callable[[RationalPolynomial], RationalPolynomial]
    ///     The callback or function to apply.
    pub fn map(
        slf: &Bound<'_, Self>,
        #[gen_stub(override_type(
            type_repr = "typing.Callable[[RationalPolynomial], RationalPolynomial]"
        ))]
        f: Py<PyAny>,
    ) -> PyResult<PythonMatrix> {
        // do not hold a borrow while calling Python, which may change this matrix
        let matrix = Self::snapshot(slf)?.matrix;
        let (nrows, ncols) = (matrix.nrows() as u32, matrix.ncols() as u32);
        let field = matrix.field().clone();
        let data = matrix
            .into_vec()
            .into_iter()
            .map(|x| {
                let expr = PythonRationalPolynomial { poly: x };

                Python::attach(|py| {
                    Ok(f.call1(py, (expr,))?
                        .extract::<ConvertibleToRationalPolynomial>(py)?
                        .to_rational_polynomial()?
                        .poly
                        .clone())
                })
            })
            .collect::<PyResult<_>>()?;

        Ok(PythonMatrix {
            matrix: Matrix::from_linear(data, nrows, ncols, field).unwrap(),
        })
    }

    fn __getitem__(&self, mut idx: (isize, isize)) -> PyResult<PythonRationalPolynomial> {
        if idx.0 < 0 {
            idx.0 += self.matrix.nrows() as isize;
        }
        if idx.1 < 0 {
            idx.1 += self.matrix.ncols() as isize;
        }

        if idx.0 as usize >= self.matrix.nrows() || idx.1 as usize >= self.matrix.ncols() {
            return Err(exceptions::PyIndexError::new_err("Index out of bounds"));
        }

        Ok(PythonRationalPolynomial {
            poly: self.matrix[(idx.0 as u32, idx.1 as u32)].clone(),
        })
    }

    /// Convert the matrix into a human-readable string, with tunable settings.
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
    /// pretty_matrix: bool
    ///     Whether matrices should be printed in the pretty multi-line layout.
    /// number_thousands_separator: str | None
    ///     The separator inserted between groups of digits in printed integers.
    /// multiplication_operator: str
    ///     The string used to print multiplication. LaTeX and Typst use implicit multiplication.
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
            pretty_matrix = true,
            number_thousands_separator = None,
            multiplication_operator = '·',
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
        slf: &Bound<'_, Self>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        pretty_matrix: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: char,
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
        // do not hold a borrow while printing, as print functions of symbols may change
        // this matrix
        Ok(Self::snapshot(slf)?.matrix.format_string(
            &PrintOptions {
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line: false,
                color_mode: ColorMode::Auto,
                color_top_level_sum: false,
                color_builtin_symbols: false,
                bracket_level_colors: None,
                print_ring: false,
                symmetric_representation_for_finite_field: false,
                explicit_rational_polynomial: false,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                mode: mode.into(),
                precision,
                print_precision: false,
                lossless_floats: false,
                pretty_matrix,
                hide_all_namespaces: !show_namespaces,
                color_namespace: true,
                hide_namespace: if show_namespaces {
                    hide_namespace.map(|x| std::borrow::Cow::Owned(x.to_owned()))
                } else {
                    None
                },
                include_attributes,
                max_terms,
                custom_print_mode: custom_print_mode
                    .map(|m| m.into_iter().map(|(k, v)| (k, v.0)).collect())
                    .unwrap_or_default(),
            },
            PrintState::default(),
        ))
    }

    /// Convert the matrix into a rich display object, with tunable settings.
    ///
    /// In notebooks, the returned object displays as native MathML with paging,
    /// while `str(...)` returns a short summary. Set `mathml=False` for highlighted
    /// text with the settings of `format`. `page_size` (1–500) sets the number of
    /// rows and the number of terms per entry in the preview, and `font_size` the
    /// MathML font size in CSS pixels. Use `.mathml_viewer()` on the result for a
    /// pager without notebook packages.
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            pretty_matrix = true,
            number_thousands_separator = None,
            multiplication_operator = '·',
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            max_terms = None,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None)
        )]
    pub fn formatted(
        slf: &Bound<'_, Self>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        pretty_matrix: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: char,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
    ) -> PyResult<PythonFormattedOutput> {
        let options = PrintOptions {
            pretty_matrix,
            ..display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                false,
                false,
                false,
                None,
                false,
                false,
                false,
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
        };
        let this = Self::snapshot(slf)?;
        if display::uses_mathml(&options, mathml) {
            let options = PrintOptions {
                mode: PrintMode::MathML,
                ..options
            };
            return display::matrix::formatted(this, options, page_size, font_size);
        }
        display::page_size(page_size)?;
        display::font_size(font_size)?;
        Ok(display::text_output(&options, |options| {
            this.matrix.format_string(options, PrintState::new())
        }))
    }

    /// Convert the matrix into a LaTeX string.
    pub fn to_latex(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(format!(
            "$${}$$",
            Self::snapshot(slf)?
                .matrix
                .format_string(&*LATEX_PRINT_OPTIONS, PrintState::new())
        ))
    }

    /// Compare two matrices.
    fn __richcmp__(&self, other: &Self, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.matrix == other.matrix),
            CompareOp::Ne => Ok(self.matrix != other.matrix),
            _ => Err(exceptions::PyTypeError::new_err(
                "Inequalities between matrices are not supported".to_string(),
            )),
        }
    }

    /// Copy the matrix.
    pub fn __copy__(&self) -> Self {
        Self {
            matrix: self.matrix.clone(),
        }
    }

    /// Deep copy the matrix without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Convert the matrix into a portable string.
    pub fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(Self::snapshot(slf)?
            .matrix
            .format_string(&*PLAIN_PRINT_OPTIONS, PrintState::new()))
    }

    /// Convert the matrix into a human-readable string.
    pub fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(Self::snapshot(slf)?
            .matrix
            .format_string(&*DEFAULT_PRINT_OPTIONS, PrintState::new()))
    }

    /// Convert the matrix into a plain string, useful for importing and exporting.
    pub fn format_plain(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(Self::snapshot(slf)?
            .matrix
            .format_string(&*PLAIN_PRINT_OPTIONS, PrintState::new()))
    }

    /// Render bounded native MathML cells in a matrix layout.
    pub fn _repr_html_(slf: &Bound<'_, Self>) -> PyResult<String> {
        display::matrix::static_html(&Self::snapshot(slf)?)
            .map(|html| display::sized_html(html, None))
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=25))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        page_size: usize,
    ) -> PyResult<Py<PyAny>> {
        display::matrix::viewer(py, Self::snapshot(slf)?, page_size)
    }

    /// Prefer the shared MathML pager in notebooks.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::matrix::formatted(Self::snapshot(slf)?, display::default_options(), None, None)?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Display a matrix with the shared pager in marimo.
    pub fn _display_(slf: &Bound<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::matrix::formatted(Self::snapshot(slf)?, display::default_options(), None, None)?
            ._display_(py)
    }

    /// Convert the matrix into a LaTeX representation.
    pub fn _repr_latex_(slf: &Bound<'_, Self>) -> PyResult<String> {
        Self::to_latex(slf)
    }

    /// Convert the matrix into a pretty string representation.
    pub fn _repr_pretty_(
        slf: &Bound<'_, Self>,
        pretty: &Bound<'_, PyAny>,
        cycle: bool,
    ) -> PyResult<()> {
        // do not hold a borrow while calling Python or printing
        let text = if cycle {
            "...".to_string()
        } else {
            Self::snapshot(slf)?.matrix.format_string(
                &PrintOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .max_terms(Some(100))
                    .color_mode(ColorMode::Always)
                    .pretty_matrix(true),
                PrintState::new(),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    /// Add two matrices `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Matrix
    ///     The right-hand-side operand.
    pub fn __add__(&self, rhs: PythonMatrix) -> PyResult<PythonMatrix> {
        if self.matrix.nrows() != rhs.matrix.nrows() || self.matrix.ncols() != rhs.matrix.ncols() {
            return Err(exceptions::PyValueError::new_err(format!(
                "Cannot add matrices of different dimensions: ({},{}) vs ({},{})",
                self.matrix.nrows(),
                self.matrix.ncols(),
                rhs.matrix.nrows(),
                rhs.matrix.ncols()
            )));
        }

        let (new_self, new_rhs) = self.unify(&rhs);
        Ok(PythonMatrix {
            matrix: &new_self.matrix + &new_rhs.matrix,
        })
    }

    /// Subtract matrix `rhs` from `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Matrix
    ///     The right-hand-side operand.
    pub fn __sub__(&self, rhs: PythonMatrix) -> PyResult<PythonMatrix> {
        self.__add__(rhs.__neg__())
    }

    /// Matrix multiply `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Matrix | RationalPolynomial | Polynomial | Expression | int
    ///     The right-hand-side operand.
    pub fn __mul__(&self, rhs: ScalarOrMatrix) -> PyResult<PythonMatrix> {
        match rhs {
            ScalarOrMatrix::Scalar(s) => {
                let (new_self, new_rhs) = self.unify_scalar(&s.to_rational_polynomial()?);

                Ok(Self {
                    matrix: new_self.matrix.mul_scalar(&new_rhs.poly),
                })
            }
            ScalarOrMatrix::Matrix(m) => {
                if self.matrix.ncols() != m.matrix.nrows() {
                    return Err(exceptions::PyValueError::new_err(format!(
                        "Cannot multiply matrices because of a dimension mismatch: ({},{}) vs ({},{})",
                        self.matrix.nrows(),
                        self.matrix.ncols(),
                        m.matrix.nrows(),
                        m.matrix.ncols()
                    )));
                }

                let (new_self, new_rhs) = self.unify(&m);
                Ok(PythonMatrix {
                    matrix: &new_self.matrix * &new_rhs.matrix,
                })
            }
        }
    }

    /// Matrix multiply  `rhs` and `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial | Polynomial | Expression | int
    ///     The right-hand-side operand.
    pub fn __rmul__(&self, rhs: ConvertibleToRationalPolynomial) -> PyResult<PythonMatrix> {
        self.__mul__(ScalarOrMatrix::Scalar(rhs))
    }

    /// Matrix multiply `self` and `rhs`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Matrix | RationalPolynomial | Polynomial | Expression | int
    ///     The right-hand-side operand.
    pub fn __matmul__(&self, rhs: ScalarOrMatrix) -> PyResult<PythonMatrix> {
        self.__mul__(rhs)
    }

    /// Matrix multiply  `rhs` and `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial | Polynomial | Expression | int
    ///     The right-hand-side operand.
    pub fn __rmatmul__(&self, rhs: ConvertibleToRationalPolynomial) -> PyResult<PythonMatrix> {
        self.__mul__(ScalarOrMatrix::Scalar(rhs))
    }

    /// Divide this matrix by scalar `rhs` and return the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: RationalPolynomial | Polynomial | Expression | int
    ///     The right-hand-side operand.
    pub fn __truediv__(&self, rhs: ConvertibleToRationalPolynomial) -> PyResult<PythonMatrix> {
        let rhs = rhs.to_rational_polynomial()?;
        if rhs.poly.is_zero() {
            return Err(exceptions::PyZeroDivisionError::new_err(
                "Cannot divide a matrix by zero",
            ));
        }

        Ok(PythonMatrix {
            matrix: self.matrix.div_scalar(&rhs.poly),
        })
    }

    /// Returns a warning that `**` should be used instead of `^` for taking a power.
    pub fn __xor__(&self, _rhs: Py<PyAny>) -> PyResult<PythonMatrix> {
        Err(exceptions::PyTypeError::new_err(
            "Cannot xor a matrix. Did you mean to write a power? Use ** instead, i.e. x**2",
        ))
    }

    /// Returns a warning that `**` should be used instead of `^` for taking a power.
    pub fn __rxor__(&self, _rhs: Py<PyAny>) -> PyResult<PythonMatrix> {
        Err(exceptions::PyTypeError::new_err(
            "Cannot xor a matrix. Did you mean to write a power? Use ** instead, i.e. x**2",
        ))
    }

    /// Negate the matrix, returning the result.
    pub fn __neg__(&self) -> PythonMatrix {
        PythonMatrix {
            matrix: -self.matrix.clone(),
        }
    }
}

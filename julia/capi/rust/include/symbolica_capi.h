/*
 * C ABI of Symbolica, version 1.
 *
 * Errors
 *   Functions that return `int32_t` return SYM_OK or one of the SYM_ERR_* codes. After an error,
 *   sym_last_error() describes it. The message is local to the thread and valid until the next
 *   error on that thread. Successful calls and sym_*_free leave it untouched. Outputs of failed
 *   calls must not be used, and output handles and strings are then NULL.
 *   Panics of the Rust library are caught and reported as SYM_ERR_PANIC.
 *
 * Ownership
 *   Handles are opaque and immutable. Every handle that is written to an output is owned by the
 *   caller, who frees it exactly once with the matching sym_*_free function. The same holds for
 *   strings and sym_string_free. Inputs are only borrowed for the duration of the call. Freeing
 *   NULL is allowed.
 *
 * Threads
 *   Handles can be used by several threads at the same time, and freed on any thread once they
 *   are no longer in use.
 *
 * Strings
 *   Inputs are UTF-8 with an explicit length in bytes and need no terminator. Outputs are UTF-8
 *   and NUL-terminated.
 *
 * Arrays
 *   An array of length 0 may be NULL. Any other NULL argument is reported as
 *   SYM_ERR_INVALID_ARGUMENT.
 */
#ifndef SYMBOLICA_CAPI_H
#define SYMBOLICA_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SYM_ABI_VERSION 1

#define SYM_OK 0
/* An argument is NULL, not UTF-8, out of range or of the wrong kind. */
#define SYM_ERR_INVALID_ARGUMENT 1
/* The operation is not possible for these arguments, e.g. a syntax error. */
#define SYM_ERR_OPERATION 2
/* Internal error. */
#define SYM_ERR_PANIC 3

typedef struct SymAtom SymAtom;                           /* expression or symbol */
typedef struct SymMatches SymMatches;                     /* result of a pattern match */
typedef struct SymPoly SymPoly;                           /* polynomial over the rationals */
typedef struct SymFactors SymFactors;                     /* factorized polynomial */
typedef struct SymEvaluator SymEvaluator;                 /* interpreted evaluator */
typedef struct SymCompiledEvaluator SymCompiledEvaluator; /* JIT-compiled evaluator */
typedef struct SymViewer SymViewer;                       /* MathML paged viewer */
typedef struct SymFFPoly SymFFPoly;                       /* polynomial over Zp64 */
typedef struct SymFFFactors SymFFFactors;                 /* factorized finite-field polynomial */
typedef struct SymRatPoly SymRatPoly;                     /* rational polynomial over Z */
typedef struct SymFFRatPoly SymFFRatPoly;                 /* rational polynomial over Zp64 */
typedef struct SymSeries SymSeries;                       /* Laurent / Puiseux series */
typedef struct SymMatrix SymMatrix;                       /* exact symbolic matrix */
typedef struct SymFFMatrix SymFFMatrix;                   /* exact finite-field matrix (Zp64) */
typedef struct SymSolutionSet SymSolutionSet;             /* exact equation solution set */
typedef struct SymCondition SymCondition;                 /* pattern-matching wildcard condition */
typedef struct SymTransformer SymTransformer;             /* composable transformation chain */
typedef struct SymIntegrator SymIntegrator;               /* adaptive continuous VEGAS integrator */
typedef struct SymGraph SymGraph;                         /* multigraph with int64 labels */
typedef struct SymRenderOptions SymRenderOptions;         /* structured render options */
typedef struct SymPrintFragment SymPrintFragment;         /* declarative print fragment AST */

typedef double (*SymIntegrandFn)(const double *coords, size_t dims, void *userdata);

typedef struct SymRenderConfig {
    int32_t mode;
    int32_t color_mode;
    int32_t color_top_level_sum;
    int32_t color_builtin_symbols;
    int32_t color_namespace;
    size_t max_line_length;
    size_t indentation;
    size_t max_terms;
    int32_t terms_on_new_line;
    int32_t pretty_matrix;
    int32_t num_exp_as_superscript;
    int32_t num_sub_as_subscript;
    int32_t double_star_for_exponentiation;
    int32_t symmetric_finite_field;
    int32_t print_ring;
    int32_t explicit_rational_polynomial;
    int32_t hide_all_namespaces;
    int32_t include_attributes;
    size_t precision;
    uint32_t multiplication_op;
    int32_t printer_order;
    int32_t strict;
    const char *hide_namespace;
    size_t hide_namespace_len;
} SymRenderConfig;

typedef struct SymPrintContextInfo {
    int32_t mode;
    int32_t role;
    size_t depth;
    size_t script_depth;
    int32_t accent;
    size_t matrix_row;
    size_t matrix_col;
} SymPrintContextInfo;

typedef SymPrintFragment *(*SymPrintCallbackFn)(SymAtom *atom, const SymPrintContextInfo *ctx,
                                                void *userdata, int32_t *error_flag);

/* ---- Library ---------------------------------------------------------------------------- */

/* Version of this ABI. Callers should compare it with SYM_ABI_VERSION. */
uint32_t sym_abi_version(void);
/* Version of Symbolica, as a static string. */
const char *sym_version(void);
const char *sym_last_error(void);
void sym_string_free(char *s);

int32_t sym_is_licensed(int32_t *out);
/* Must precede any other use of the library. */
int32_t sym_set_license_key(const char *key, size_t len);

/* ---- Construction of expressions --------------------------------------------------------- */

void sym_atom_free(SymAtom *a);

#define SYM_SYMMETRIC (1u << 0)
#define SYM_ANTISYMMETRIC (1u << 1)
#define SYM_CYCLESYMMETRIC (1u << 2)
#define SYM_LINEAR (1u << 3)
#define SYM_REAL (1u << 4)
#define SYM_INTEGER (1u << 5)
#define SYM_POSITIVE (1u << 6)
#define SYM_SCALAR (1u << 7)

/* Get or define a symbol, by default in the namespace `julia`. Attributes are fixed by the
 * definition; 0 accepts an existing symbol with any attributes. */
int32_t sym_symbol(const char *name, size_t len, uint32_t attributes, SymAtom **out);
int32_t sym_atom_parse(const char *input, size_t len, SymAtom **out);
int32_t sym_atom_from_i64(int64_t value, SymAtom **out);
/* Exact num/den from decimal integers of any size. */
int32_t sym_atom_from_ratio(const char *num, size_t num_len, const char *den, size_t den_len,
                            SymAtom **out);
int32_t sym_atom_from_f64(double value, SymAtom **out);
int32_t sym_atom_from_complex_f64(double re, double im, SymAtom **out);
/* Decimal float, stored with the given precision in bits. */
int32_t sym_atom_from_decimal(const char *value, size_t len, uint32_t binary_precision,
                              SymAtom **out);
/* Apply the symbol `f` as a function. */
int32_t sym_atom_call(const SymAtom *f, const SymAtom *const *args, size_t n_args, SymAtom **out);

/* ---- Inspection of expressions ----------------------------------------------------------- */

/* Structural equality. */
int32_t sym_atom_eq(const SymAtom *a, const SymAtom *b, int32_t *out);
/* Consistent with sym_atom_eq, but only within one process. */
int32_t sym_atom_hash(const SymAtom *a, uint64_t *out);
int32_t sym_atom_byte_size(const SymAtom *a, size_t *out);

#define SYM_FORMAT_PLAIN 0
#define SYM_FORMAT_LATEX 1
/* Includes namespaces and parses back to the same expression. Ignores max_terms. */
#define SYM_FORMAT_CANONICAL 2

/* Print at most `max_terms` top-level terms, or all if it is 0. */
int32_t sym_atom_to_string(const SymAtom *a, int32_t format, size_t max_terms, char **out);

#define SYM_NOT_A_NUMBER 0 /* not numeric, infinite or undetermined */
#define SYM_EXACT_REAL 1
#define SYM_EXACT_COMPLEX 2
#define SYM_FLOAT_REAL 3
#define SYM_FLOAT_COMPLEX 4

int32_t sym_atom_number_kind(const SymAtom *a, int32_t *out);

#define SYM_ATOM_NUM 0
#define SYM_ATOM_VAR 1
#define SYM_ATOM_ADD 2
#define SYM_ATOM_MUL 3
#define SYM_ATOM_POW 4
#define SYM_ATOM_FUN 5

int32_t sym_atom_type(const SymAtom *a, int32_t *out);
int32_t sym_atom_nargs(const SymAtom *a, size_t *out);
int32_t sym_atom_arg(const SymAtom *a, size_t index, SymAtom **out);
int32_t sym_atom_head(const SymAtom *a, SymAtom **out);
/* Decimal numerator and denominator of the real (part 0) or imaginary (part 1) part of an
 * exact number. */
int32_t sym_atom_to_ratio(const SymAtom *a, int32_t part, char **num, char **den);
/* Round any number to out[0] + i*out[1]. */
int32_t sym_atom_to_complex_f64(const SymAtom *a, double out[2]);

/* ---- Arithmetic and algebra -------------------------------------------------------------- */

int32_t sym_atom_neg(const SymAtom *a, SymAtom **out);
int32_t sym_atom_add(const SymAtom *a, const SymAtom *b, SymAtom **out);
int32_t sym_atom_sub(const SymAtom *a, const SymAtom *b, SymAtom **out);
int32_t sym_atom_mul(const SymAtom *a, const SymAtom *b, SymAtom **out);
int32_t sym_atom_div(const SymAtom *a, const SymAtom *b, SymAtom **out);
int32_t sym_atom_pow(const SymAtom *base, const SymAtom *exponent, SymAtom **out);
int32_t sym_atom_sin(const SymAtom *a, SymAtom **out);
int32_t sym_atom_cos(const SymAtom *a, SymAtom **out);
int32_t sym_atom_tan(const SymAtom *a, SymAtom **out);
int32_t sym_atom_exp(const SymAtom *a, SymAtom **out);
int32_t sym_atom_log(const SymAtom *a, SymAtom **out);
int32_t sym_atom_sqrt(const SymAtom *a, SymAtom **out);

/* `var` is a variable or a function with arguments. */
int32_t sym_atom_expand(const SymAtom *a, SymAtom **out);
int32_t sym_atom_expand_in(const SymAtom *a, const SymAtom *var, SymAtom **out);
int32_t sym_atom_factor(const SymAtom *a, SymAtom **out);
int32_t sym_atom_together(const SymAtom *a, SymAtom **out);
int32_t sym_atom_cancel(const SymAtom *a, SymAtom **out);
int32_t sym_atom_derivative(const SymAtom *a, const SymAtom *var, SymAtom **out);
int32_t sym_atom_collect(const SymAtom *a, const SymAtom *var, SymAtom **out);
/* Collect a symbol, also where it is the name of a function. */
int32_t sym_atom_collect_symbol(const SymAtom *a, const SymAtom *symbol, SymAtom **out);
int32_t sym_atom_apart(const SymAtom *a, const SymAtom *var, SymAtom **out);
/* Coefficient of var^power after expansion in `var`. */
int32_t sym_atom_coefficient(const SymAtom *a, const SymAtom *var, int64_t power, SymAtom **out);
/* Legacy (kept for ABI compatibility; see sym_series_from_atom for Series handles).
 * Series without its remainder. The depth depth_num/depth_den is the highest power of
 * (var - point), or the number of orders from the lowest power if `relative` is nonzero. */
int32_t sym_atom_series(const SymAtom *a, const SymAtom *var, const SymAtom *point,
                        int64_t depth_num, int64_t depth_den, int32_t relative, SymAtom **out);
/* Solve system[i] = 0 and write the values of vars[j] to out[j]. Coefficients are rational
 * functions over the rationals of all other symbols, which are treated as generic. Fails if the
 * system is nonlinear, inconsistent or underdetermined. */
int32_t sym_solve_linear_system(const SymAtom *const *system, size_t n_equations,
                                const SymAtom *const *vars, size_t n_vars, SymAtom **out);

/* ---- Pattern matching -------------------------------------------------------------------- */

/* Replace every match of patterns[i] by rhs[i] in one pass, where the first matching rule
 * applies. `changed` is set to 1 if the expression changed and to 0 otherwise. */
int32_t sym_atom_replace(const SymAtom *a, const SymAtom *const *patterns,
                         const SymAtom *const *rhs, size_t n_rules, int32_t *changed,
                         SymAtom **out);

int32_t sym_atom_matches(const SymAtom *a, const SymAtom *pattern, SymMatches **out);
void sym_matches_free(SymMatches *m);
int32_t sym_matches_len(const SymMatches *m, size_t *out);
/* Number of wildcards in match `i`. */
int32_t sym_matches_bindings(const SymMatches *m, size_t i, size_t *out);
/* Name, without namespace, and value of wildcard `j` in match `i`. */
int32_t sym_matches_get(const SymMatches *m, size_t i, size_t j, char **name, SymAtom **value);

/* ---- Evaluation at a single point -------------------------------------------------------- */

/* Evaluate with keys[i] = values[i]. */
int32_t sym_atom_evaluate(const SymAtom *a, const SymAtom *const *keys, const double *values,
                          size_t n, double *out);
/* As above, where values has n and out has one interleaved (re, im) pair. */
int32_t sym_atom_evaluate_complex(const SymAtom *a, const SymAtom *const *keys,
                                  const double *values, size_t n, double *out);

/* ---- Polynomials ------------------------------------------------------------------------- */

void sym_poly_free(SymPoly *p);
/* `vars` fixes the first variables and their order. Other variables and non-polynomial parts
 * of `a` are appended. */
int32_t sym_poly_from_atom(const SymAtom *a, const SymAtom *const *vars, size_t n_vars,
                           SymPoly **out);
int32_t sym_poly_to_atom(const SymPoly *p, SymAtom **out);
int32_t sym_poly_to_string(const SymPoly *p, int32_t latex, char **out);
/* Mathematical equality, for any order of the variables. */
int32_t sym_poly_eq(const SymPoly *a, const SymPoly *b, int32_t *out);

/* Operands may have different variables. Degrees are limited to 65535. */
int32_t sym_poly_neg(const SymPoly *p, SymPoly **out);
int32_t sym_poly_add(const SymPoly *a, const SymPoly *b, SymPoly **out);
int32_t sym_poly_sub(const SymPoly *a, const SymPoly *b, SymPoly **out);
int32_t sym_poly_mul(const SymPoly *a, const SymPoly *b, SymPoly **out);
/* Quotient and remainder of the multivariate division in lexicographic order. */
int32_t sym_poly_div(const SymPoly *a, const SymPoly *b, SymPoly **out);
int32_t sym_poly_rem(const SymPoly *a, const SymPoly *b, SymPoly **out);
int32_t sym_poly_gcd(const SymPoly *a, const SymPoly *b, SymPoly **out);
int32_t sym_poly_pow(const SymPoly *p, uint32_t power, SymPoly **out);

/* The gcd of the coefficients, as a rational number. */
int32_t sym_poly_content(const SymPoly *p, SymAtom **out);
int32_t sym_poly_nterms(const SymPoly *p, size_t *out);
int32_t sym_poly_nvars(const SymPoly *p, size_t *out);
int32_t sym_poly_variable(const SymPoly *p, size_t i, SymAtom **out);
/* 0 if `var` does not occur. */
int32_t sym_poly_degree(const SymPoly *p, const SymAtom *var, uint32_t *out);

/* Factor over the rationals into a constant and nonconstant irreducible polynomials. */
int32_t sym_poly_factor(const SymPoly *p, SymFactors **out);
void sym_factors_free(SymFactors *f);
int32_t sym_factors_len(const SymFactors *f, size_t *out);
int32_t sym_factors_constant(const SymFactors *f, SymAtom **out);
int32_t sym_factors_get(const SymFactors *f, size_t i, size_t *multiplicity, SymPoly **out);

/* ---- Evaluators -------------------------------------------------------------------------- */

/*
 * Every sample is a contiguous block: inputs[s * n_params + i] is parameter i of sample s, and
 * outputs[s * n_outputs + j] is the value of expression j. In C this is a row-major matrix with
 * a row per sample, in Julia and Fortran a column-major matrix with a column per sample.
 * Complex functions use interleaved (re, im) pairs, i.e. twice as many doubles.
 * Inputs and outputs must not overlap.
 */

/* `horner_iterations` factorization schemes are tried on `n_cores` threads. At most
 * `cpe_iterations` common pairs are eliminated, or all if it is negative. */
int32_t sym_evaluator_new(const SymAtom *const *exprs, size_t n_exprs,
                          const SymAtom *const *params, size_t n_params,
                          size_t horner_iterations, int64_t cpe_iterations, size_t n_cores,
                          SymEvaluator **out);
void sym_evaluator_free(SymEvaluator *e);
int32_t sym_evaluator_shape(const SymEvaluator *e, size_t *n_params, size_t *n_outputs);
/* Fails if the expressions contain complex coefficients. */
int32_t sym_evaluator_evaluate(const SymEvaluator *e, const double *inputs, double *outputs,
                               size_t n_samples);
int32_t sym_evaluator_evaluate_complex(const SymEvaluator *e, const double *inputs,
                                       double *outputs, size_t n_samples);

/* Compile to machine code in memory, without an external compiler. Independent of the lifetime
 * of `e`. Code for complex numbers is compiled on its first use. */
int32_t sym_evaluator_compile(const SymEvaluator *e, uint8_t optimization_level,
                              SymCompiledEvaluator **out);
void sym_compiled_free(SymCompiledEvaluator *e);
int32_t sym_compiled_shape(const SymCompiledEvaluator *e, size_t *n_params, size_t *n_outputs);
int32_t sym_compiled_evaluate(const SymCompiledEvaluator *e, const double *inputs,
                              double *outputs, size_t n_samples);
int32_t sym_compiled_evaluate_complex(const SymCompiledEvaluator *e, const double *inputs,
                                      double *outputs, size_t n_samples);

/* ---- Interactive MathML paged viewer ----------------------------------------------------- */

/* Static ES module source of Symbolica's shared MathML pager (`paging.js`). */
const char *sym_pager_javascript(void);
/* `font_size <= 0` keeps the default font size (21px / CSS variable). */
int32_t sym_viewer_from_atom(const SymAtom *a, size_t page_size, double font_size,
                             SymViewer **out);
int32_t sym_viewer_from_poly(const SymPoly *p, size_t page_size, double font_size,
                             SymViewer **out);
void sym_viewer_free(SymViewer *v);
/* Sets `*out` to 1 if the initial page has no pagination or omitted subexpressions. */
int32_t sym_viewer_is_compact(const SymViewer *v, int32_t *out);
int32_t sym_viewer_initial_page(const SymViewer *v, char **out_json);
int32_t sym_viewer_handle_message(const SymViewer *v, const char *msg_json, size_t msg_len,
                                  char **out_json);
int32_t sym_viewer_static_html(const SymViewer *v, char **out_html);

/* ---- Finite-field polynomials (Zp64, odd prime modulus) ---------------------------------- */

void sym_ffpoly_free(SymFFPoly *p);
int32_t sym_ffpoly_from_atom(const SymAtom *a, uint64_t prime, const SymAtom *const *vars,
                             size_t n_vars, SymFFPoly **out);
int32_t sym_ffpoly_to_atom(const SymFFPoly *p, SymAtom **out);
int32_t sym_ffpoly_to_string(const SymFFPoly *p, int32_t latex, char **out);
int32_t sym_ffpoly_eq(const SymFFPoly *a, const SymFFPoly *b, int32_t *out);

int32_t sym_ffpoly_neg(const SymFFPoly *p, SymFFPoly **out);
int32_t sym_ffpoly_add(const SymFFPoly *a, const SymFFPoly *b, SymFFPoly **out);
int32_t sym_ffpoly_sub(const SymFFPoly *a, const SymFFPoly *b, SymFFPoly **out);
int32_t sym_ffpoly_mul(const SymFFPoly *a, const SymFFPoly *b, SymFFPoly **out);
int32_t sym_ffpoly_div(const SymFFPoly *a, const SymFFPoly *b, SymFFPoly **out);
int32_t sym_ffpoly_rem(const SymFFPoly *a, const SymFFPoly *b, SymFFPoly **out);
int32_t sym_ffpoly_gcd(const SymFFPoly *a, const SymFFPoly *b, SymFFPoly **out);
int32_t sym_ffpoly_pow(const SymFFPoly *p, uint32_t power, SymFFPoly **out);

int32_t sym_ffpoly_nterms(const SymFFPoly *p, size_t *out);
int32_t sym_ffpoly_degree(const SymFFPoly *p, const SymAtom *var, uint32_t *out);
int32_t sym_ffpoly_prime(const SymFFPoly *p, uint64_t *out);

int32_t sym_ffpoly_factor(const SymFFPoly *p, SymFFFactors **out);
void sym_fffactors_free(SymFFFactors *f);
int32_t sym_fffactors_len(const SymFFFactors *f, size_t *out);
int32_t sym_fffactors_constant(const SymFFFactors *f, uint64_t *out);
int32_t sym_fffactors_get(const SymFFFactors *f, size_t i, size_t *multiplicity, SymFFPoly **out);

/* ---- Rational polynomials (over Z and over Zp64) ----------------------------------------- */

void sym_ratpoly_free(SymRatPoly *p);
int32_t sym_ratpoly_from_atom(const SymAtom *a, const SymAtom *const *vars, size_t n_vars,
                              SymRatPoly **out);
int32_t sym_ratpoly_to_atom(const SymRatPoly *p, SymAtom **out);
int32_t sym_ratpoly_to_string(const SymRatPoly *p, int32_t latex, char **out);
int32_t sym_ratpoly_eq(const SymRatPoly *a, const SymRatPoly *b, int32_t *out);

int32_t sym_ratpoly_neg(const SymRatPoly *p, SymRatPoly **out);
int32_t sym_ratpoly_add(const SymRatPoly *a, const SymRatPoly *b, SymRatPoly **out);
int32_t sym_ratpoly_sub(const SymRatPoly *a, const SymRatPoly *b, SymRatPoly **out);
int32_t sym_ratpoly_mul(const SymRatPoly *a, const SymRatPoly *b, SymRatPoly **out);
int32_t sym_ratpoly_div(const SymRatPoly *a, const SymRatPoly *b, SymRatPoly **out);
int32_t sym_ratpoly_pow(const SymRatPoly *p, int32_t power, SymRatPoly **out);
int32_t sym_ratpoly_numerator(const SymRatPoly *p, SymPoly **out);
int32_t sym_ratpoly_denominator(const SymRatPoly *p, SymPoly **out);

void sym_ffratpoly_free(SymFFRatPoly *p);
int32_t sym_ffratpoly_from_atom(const SymAtom *a, uint64_t prime, const SymAtom *const *vars,
                                size_t n_vars, SymFFRatPoly **out);
int32_t sym_ffratpoly_to_atom(const SymFFRatPoly *p, SymAtom **out);
int32_t sym_ffratpoly_to_string(const SymFFRatPoly *p, int32_t latex, char **out);
int32_t sym_ffratpoly_eq(const SymFFRatPoly *a, const SymFFRatPoly *b, int32_t *out);

int32_t sym_ffratpoly_neg(const SymFFRatPoly *p, SymFFRatPoly **out);
int32_t sym_ffratpoly_add(const SymFFRatPoly *a, const SymFFRatPoly *b, SymFFRatPoly **out);
int32_t sym_ffratpoly_sub(const SymFFRatPoly *a, const SymFFRatPoly *b, SymFFRatPoly **out);
int32_t sym_ffratpoly_mul(const SymFFRatPoly *a, const SymFFRatPoly *b, SymFFRatPoly **out);
int32_t sym_ffratpoly_div(const SymFFRatPoly *a, const SymFFRatPoly *b, SymFFRatPoly **out);
int32_t sym_ffratpoly_pow(const SymFFRatPoly *p, int32_t power, SymFFRatPoly **out);
int32_t sym_ffratpoly_numerator(const SymFFRatPoly *p, SymFFPoly **out);
int32_t sym_ffratpoly_denominator(const SymFFRatPoly *p, SymFFPoly **out);
int32_t sym_ffratpoly_prime(const SymFFRatPoly *p, uint64_t *out);

/* ---- First-class Laurent / Taylor / Puiseux series --------------------------------------- */

void sym_series_free(SymSeries *s);
int32_t sym_series_from_atom(const SymAtom *a, const SymAtom *var, const SymAtom *point,
                             int64_t depth_num, int64_t depth_den, int32_t relative,
                             SymSeries **out);
int32_t sym_series_to_atom(const SymSeries *s, SymAtom **out);
int32_t sym_series_to_string(const SymSeries *s, int32_t latex, char **out);
int32_t sym_series_eq(const SymSeries *a, const SymSeries *b, int32_t *out);

int32_t sym_series_neg(const SymSeries *s, SymSeries **out);
int32_t sym_series_add(const SymSeries *a, const SymSeries *b, SymSeries **out);
int32_t sym_series_sub(const SymSeries *a, const SymSeries *b, SymSeries **out);
int32_t sym_series_mul(const SymSeries *a, const SymSeries *b, SymSeries **out);
int32_t sym_series_div(const SymSeries *a, const SymSeries *b, SymSeries **out);
int32_t sym_series_pow(const SymSeries *s, const SymSeries *exp, SymSeries **out);
int32_t sym_series_rpow(const SymSeries *s, int64_t num, int64_t den, SymSeries **out);
int32_t sym_series_sin(const SymSeries *s, SymSeries **out);
int32_t sym_series_cos(const SymSeries *s, SymSeries **out);
int32_t sym_series_exp(const SymSeries *s, SymSeries **out);
int32_t sym_series_log(const SymSeries *s, SymSeries **out);
int32_t sym_series_derivative(const SymSeries *s, SymSeries **out);
int32_t sym_series_integrate(const SymSeries *s, SymSeries **out);
int32_t sym_series_coefficient(const SymSeries *s, int64_t num, int64_t den, SymAtom **out);
int32_t sym_series_relative_order(const SymSeries *s, int64_t *num, int64_t *den);
int32_t sym_series_absolute_order(const SymSeries *s, int64_t *num, int64_t *den);

/* ---- Exact symbolic matrices ------------------------------------------------------------- */

void sym_matrix_free(SymMatrix *m);
/* Entries are passed in column-major order: entry (row, col) is at entries[col * nrows + row]. */
int32_t sym_matrix_new(size_t nrows, size_t ncols, const SymAtom *const *entries_col_major,
                       SymMatrix **out);
int32_t sym_matrix_shape(const SymMatrix *m, size_t *nrows, size_t *ncols);
int32_t sym_matrix_get(const SymMatrix *m, size_t row, size_t col, SymAtom **out);
int32_t sym_matrix_add(const SymMatrix *a, const SymMatrix *b, SymMatrix **out);
int32_t sym_matrix_sub(const SymMatrix *a, const SymMatrix *b, SymMatrix **out);
int32_t sym_matrix_mul(const SymMatrix *a, const SymMatrix *b, SymMatrix **out);
int32_t sym_matrix_transpose(const SymMatrix *m, SymMatrix **out);
int32_t sym_matrix_det(const SymMatrix *m, SymAtom **out);
int32_t sym_matrix_inv(const SymMatrix *m, SymMatrix **out);
int32_t sym_matrix_solve(const SymMatrix *a, const SymMatrix *b, SymMatrix **out);
int32_t sym_matrix_row_reduce(const SymMatrix *m, SymMatrix **out, size_t *out_rank);
int32_t sym_matrix_from_ratpoly(size_t nrows, size_t ncols,
                                const SymRatPoly *const *entries_col_major, SymMatrix **out);
int32_t sym_matrix_get_ratpoly(const SymMatrix *m, size_t row, size_t col, SymRatPoly **out);
int32_t sym_matrix_det_ratpoly(const SymMatrix *m, SymRatPoly **out);

/* ---- Exact finite-field matrices (Zp64) -------------------------------------------------- */

void sym_ffmatrix_free(SymFFMatrix *m);
int32_t sym_ffmatrix_new(size_t nrows, size_t ncols, uint64_t prime,
                         const uint64_t *entries_col_major, SymFFMatrix **out);
int32_t sym_ffmatrix_shape(const SymFFMatrix *m, size_t *nrows, size_t *ncols);
int32_t sym_ffmatrix_prime(const SymFFMatrix *m, uint64_t *out);
int32_t sym_ffmatrix_get(const SymFFMatrix *m, size_t row, size_t col, uint64_t *out);
int32_t sym_ffmatrix_add(const SymFFMatrix *a, const SymFFMatrix *b, SymFFMatrix **out);
int32_t sym_ffmatrix_sub(const SymFFMatrix *a, const SymFFMatrix *b, SymFFMatrix **out);
int32_t sym_ffmatrix_mul(const SymFFMatrix *a, const SymFFMatrix *b, SymFFMatrix **out);
int32_t sym_ffmatrix_transpose(const SymFFMatrix *m, SymFFMatrix **out);
int32_t sym_ffmatrix_det(const SymFFMatrix *m, uint64_t *out);
int32_t sym_ffmatrix_inv(const SymFFMatrix *m, SymFFMatrix **out);
int32_t sym_ffmatrix_solve(const SymFFMatrix *a, const SymFFMatrix *b, SymFFMatrix **out);
int32_t sym_ffmatrix_row_reduce(const SymFFMatrix *m, SymFFMatrix **out, size_t *out_rank);

/* ---- General exact symbolic solver ------------------------------------------------------- */

#define SYM_SOLVE_COMPLEX 0
#define SYM_SOLVE_REAL 1
#define SYM_SOLVE_RATIONAL 2
#define SYM_SOLVE_INTEGER 3

int32_t sym_solve(const SymAtom *const *eqs, size_t n_eqs, const SymAtom *const *vars,
                  size_t n_vars, int32_t domain, SymSolutionSet **out);
void sym_solutionset_free(SymSolutionSet *ss);
int32_t sym_solutionset_len(const SymSolutionSet *ss, size_t *out);
int32_t sym_solutionset_is_complete(const SymSolutionSet *ss, int32_t *out);
int32_t sym_solutionset_sol_len(const SymSolutionSet *ss, size_t sol_idx, size_t *out);
int32_t sym_solutionset_sol_get(const SymSolutionSet *ss, size_t sol_idx, size_t coord_idx,
                                SymAtom **out_var, SymAtom **out_val);
int32_t sym_solutionset_to_string(const SymSolutionSet *ss, char **out);

/* ---- Pattern conditions and conditional replacement -------------------------------------- */

#define SYM_REL_EQ 0
#define SYM_REL_NE 1
#define SYM_REL_LT 2
#define SYM_REL_LE 3
#define SYM_REL_GT 4
#define SYM_REL_GE 5

void sym_condition_free(SymCondition *c);
int32_t sym_condition_and(const SymCondition *a, const SymCondition *b, SymCondition **out);
int32_t sym_condition_or(const SymCondition *a, const SymCondition *b, SymCondition **out);
int32_t sym_condition_not(const SymCondition *a, SymCondition **out);
int32_t sym_condition_req_type(const SymAtom *wild, int32_t atom_type, SymCondition **out);
int32_t sym_condition_req_lit(const SymAtom *wild, SymCondition **out);
int32_t sym_condition_req_len(const SymAtom *wild, size_t min_len, size_t max_len, int32_t has_max,
                              SymCondition **out);
int32_t sym_condition_relation(const SymAtom *lhs, const SymAtom *rhs, int32_t op,
                               SymCondition **out);
int32_t sym_atom_replace_cond(const SymAtom *a, const SymAtom *pat, const SymAtom *rhs,
                              const SymCondition *cond_or_null, int32_t repeat, int32_t *changed,
                              SymAtom **out);

/* ---- Composable transformers ------------------------------------------------------------- */

int32_t sym_transformer_new(SymTransformer **out);
void sym_transformer_free(SymTransformer *t);
int32_t sym_transformer_push_expand(SymTransformer *t, const SymAtom *var_or_null);
int32_t sym_transformer_push_collect(SymTransformer *t, const SymAtom *var);
int32_t sym_transformer_push_collect_symbol(SymTransformer *t, const SymAtom *sym);
int32_t sym_transformer_push_factor(SymTransformer *t);
int32_t sym_transformer_push_together(SymTransformer *t);
int32_t sym_transformer_push_cancel(SymTransformer *t);
int32_t sym_transformer_push_apart(SymTransformer *t, const SymAtom *var);
int32_t sym_transformer_push_derivative(SymTransformer *t, const SymAtom *var);
int32_t sym_transformer_push_replace(SymTransformer *t, const SymAtom *pat, const SymAtom *rhs,
                                     const SymCondition *cond_or_null, int32_t repeat);
int32_t sym_transformer_push_repeat(SymTransformer *t, const SymTransformer *sub_transformer);
int32_t sym_transformer_concat(const SymTransformer *first, const SymTransformer *second,
                               SymTransformer **out);
int32_t sym_transformer_execute(const SymTransformer *t, const SymAtom *a, SymAtom **out);

/* ---- VEGAS numerical integration --------------------------------------------------------- */

int32_t sym_integrator_continuous(size_t dims, size_t n_bins, size_t min_samples_for_update,
                                  SymIntegrator **out);
void sym_integrator_free(SymIntegrator *g);
int32_t sym_integrator_dims(const SymIntegrator *g, size_t *out);
int32_t sym_integrator_integrate_cfunc(const SymIntegrator *g, size_t n_samples,
                                       size_t n_iterations, uint64_t seed, double learning_rate,
                                       SymIntegrandFn cb, void *userdata, double *out_avg,
                                       double *out_err, double *out_chi_sq);
int32_t sym_integrator_integrate_compiled(const SymIntegrator *g, const SymCompiledEvaluator *cev,
                                          size_t n_samples, size_t n_iterations, uint64_t seed,
                                          double learning_rate, double *out_avg, double *out_err,
                                          double *out_chi_sq);
int32_t sym_integrator_sample_batch(const SymIntegrator *g, size_t n_samples, uint64_t seed,
                                    size_t stream_id, double *out_points, double *out_weights);
int32_t sym_integrator_update(const SymIntegrator *g, const double *points, const double *weights,
                              const double *values, size_t n_samples, double learning_rate,
                              double *out_avg, double *out_err, double *out_chi_sq);

/* ---- Graphs ------------------------------------------------------------------------------ */

int32_t sym_graph_new(SymGraph **out);
void sym_graph_free(SymGraph *g);
int32_t sym_graph_add_node(SymGraph *g, int64_t data, size_t *out_idx);
int32_t sym_graph_add_edge(SymGraph *g, size_t u, size_t v, int32_t directed, int64_t data,
                           size_t *out_idx);
int32_t sym_graph_counts(const SymGraph *g, size_t *out_nodes, size_t *out_edges,
                         size_t *out_loops);
int32_t sym_graph_is_connected(const SymGraph *g, int32_t *out);
int32_t sym_graph_is_isomorphic(const SymGraph *a, const SymGraph *b, int32_t *out);
int32_t sym_graph_canonize(const SymGraph *g, SymGraph **out_graph, char **out_aut_size);
int32_t sym_graph_to_dot(const SymGraph *g, char **out);
int32_t sym_graph_to_mermaid(const SymGraph *g, char **out);

/* ---- Binary expression serialization ----------------------------------------------------- */

int32_t sym_atom_serialize(const SymAtom *a, uint8_t **out_ptr, size_t *out_len);
int32_t sym_atom_deserialize(const uint8_t *data, size_t len, SymAtom **out);
void sym_bytes_free(uint8_t *ptr, size_t len);

/* ---- Structured rendering, PrintFragment templates & unified MathML viewers -------------- */

void sym_render_options_free(SymRenderOptions *opts);
int32_t sym_render_options_from_config(const SymRenderConfig *cfg, SymRenderOptions **out);

void sym_fragment_free(SymPrintFragment *f);
int32_t sym_fragment_clone(const SymPrintFragment *f, SymPrintFragment **out);
int32_t sym_fragment_text(const char *s, size_t len, SymPrintFragment **out);
int32_t sym_fragment_styled(const char *s, size_t len, uint8_t style_bits, SymPrintFragment **out);
int32_t sym_fragment_raw(const char *s, size_t len, SymPrintFragment **out);
int32_t sym_fragment_arg(size_t index, SymPrintFragment **out);
int32_t sym_fragment_index(size_t index, SymPrintFragment **out);
int32_t sym_fragment_arguments(SymPrintFragment **out);
int32_t sym_fragment_arg_range(size_t start, size_t end, int32_t has_end, int32_t sep,
                               SymPrintFragment **out);
int32_t sym_fragment_accent(const SymPrintFragment *body, int32_t accent, SymPrintFragment **out);
int32_t sym_fragment_fenced(const char *open, size_t open_len, const SymPrintFragment *body,
                            const char *close, size_t close_len, SymPrintFragment **out);
int32_t sym_fragment_infix(const char *op, size_t op_len, SymPrintFragment **out);
int32_t sym_fragment_infix_between(const SymPrintFragment *left, const char *op, size_t op_len,
                                   const SymPrintFragment *right, SymPrintFragment **out);
int32_t sym_fragment_fraction(const SymPrintFragment *num, const SymPrintFragment *den,
                              SymPrintFragment **out);
int32_t sym_fragment_root(const SymPrintFragment *radicand, const SymPrintFragment *degree,
                          SymPrintFragment **out);
int32_t sym_fragment_subscript(const SymPrintFragment *base, const SymPrintFragment *sub,
                               SymPrintFragment **out);
int32_t sym_fragment_superscript(const SymPrintFragment *base, const SymPrintFragment *sup,
                                 SymPrintFragment **out);
int32_t sym_fragment_scripts(const SymPrintFragment *base, const SymPrintFragment *sub,
                             const SymPrintFragment *sup, SymPrintFragment **out);
int32_t sym_fragment_tensor(const SymPrintFragment *base, const char *positions,
                            size_t positions_len, SymPrintFragment **out);
int32_t sym_fragment_sequence(const SymPrintFragment *const *parts, size_t n,
                              SymPrintFragment **out);
int32_t sym_fragment_with_precedence(const SymPrintFragment *body, int32_t prec,
                                     SymPrintFragment **out);
int32_t sym_fragment_as_head(const SymPrintFragment *body, SymPrintFragment **out);
int32_t sym_fragment_tensor_with_indices(const SymPrintFragment *base, const char *positions,
                                         size_t positions_len,
                                         const SymPrintFragment *const *indices, size_t n,
                                         SymPrintFragment **out);
int32_t sym_fragment_validate(const SymPrintFragment *f);
int32_t sym_fragment_validate_for(const SymPrintFragment *f, const SymAtom *a);

int32_t sym_symbol_with_display(const char *name, size_t len, uint32_t attributes,
                                const SymPrintFragment *display, SymAtom **out);
/* `var_frag` (nullable) is used for the bare variable, `call_frag` for function calls. With
 * `var_frag == NULL` the variable display is derived from `call_frag` (e.g. a tensor's base). */
int32_t sym_symbol_with_display_pair(const char *name, size_t len, uint32_t attributes,
                                     const SymPrintFragment *var_frag,
                                     const SymPrintFragment *call_frag, SymAtom **out);

int32_t sym_render_atom(const SymAtom *a, const SymRenderOptions *opts, SymPrintCallbackFn cb,
                        void *userdata, char **out);
int32_t sym_render_poly(const SymPoly *p, const SymRenderOptions *opts, SymPrintCallbackFn cb,
                        void *userdata, char **out);
int32_t sym_render_ffpoly(const SymFFPoly *p, const SymRenderOptions *opts, SymPrintCallbackFn cb,
                          void *userdata, char **out);
int32_t sym_render_ratpoly(const SymRatPoly *p, const SymRenderOptions *opts, SymPrintCallbackFn cb,
                           void *userdata, char **out);
int32_t sym_render_ffratpoly(const SymFFRatPoly *p, const SymRenderOptions *opts,
                             SymPrintCallbackFn cb, void *userdata, char **out);
int32_t sym_render_series(const SymSeries *s, const SymRenderOptions *opts, SymPrintCallbackFn cb,
                          void *userdata, char **out);
int32_t sym_render_matrix(const SymMatrix *m, const SymRenderOptions *opts, SymPrintCallbackFn cb,
                          void *userdata, char **out);
int32_t sym_render_ffmatrix(const SymFFMatrix *m, const SymRenderOptions *opts,
                            SymPrintCallbackFn cb, void *userdata, char **out);

int32_t sym_viewer_from_ffpoly(const SymFFPoly *p, size_t page_size, double font_size,
                               SymViewer **out);
int32_t sym_viewer_from_ratpoly(const SymRatPoly *p, size_t page_size, double font_size,
                                SymViewer **out);
int32_t sym_viewer_from_ffratpoly(const SymFFRatPoly *p, size_t page_size, double font_size,
                                  SymViewer **out);
int32_t sym_viewer_from_series(const SymSeries *s, size_t page_size, double font_size,
                               SymViewer **out);
int32_t sym_viewer_from_matrix(const SymMatrix *m, size_t page_size, double font_size,
                               SymViewer **out);
int32_t sym_viewer_from_ffmatrix(const SymFFMatrix *m, size_t page_size, double font_size,
                                 SymViewer **out);

#ifdef __cplusplus
}
#endif

#endif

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
/* Series without its remainder. The depth depth_num/depth_den is the highest power of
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

#ifdef __cplusplus
}
#endif

#endif

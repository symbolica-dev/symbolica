# Structured rendering (`RenderOptions`, `PrintFragment`, scoped `Render` callbacks,
# `IOContext` integration, and multi-format output).

struct CRenderConfig
    mode::Cint
    color_mode::Cint
    color_top_level_sum::Cint
    color_builtin_symbols::Cint
    color_namespace::Cint
    max_line_length::Csize_t
    indentation::Csize_t
    max_terms::Csize_t
    terms_on_new_line::Cint
    pretty_matrix::Cint
    num_exp_as_superscript::Cint
    num_sub_as_subscript::Cint
    double_star_for_exponentiation::Cint
    symmetric_finite_field::Cint
    print_ring::Cint
    explicit_rational_polynomial::Cint
    hide_all_namespaces::Cint
    include_attributes::Cint
    precision::Csize_t
    multiplication_op::UInt32
    printer_order::Cint
    strict::Cint
    hide_namespace::Ptr{Cchar}
    hide_namespace_len::Csize_t
end

struct CPrintContextInfo
    mode::Cint
    role::Cint
    depth::Csize_t
    script_depth::Csize_t
    accent::Cint
    matrix_row::Csize_t
    matrix_col::Csize_t
end
# ============================================================================================
# 1. PrintFragment — mode-agnostic declarative notation AST
# ============================================================================================

"""
    PrintFragment

A mode-agnostic presentation template rendered natively by Symbolica across plain/ANSI text,
LaTeX, Typst, Mathematica, SymPy, and interactive pageable MathML.

Build templates with the constructors of the [`Print`](@ref) submodule (`Print.text`,
`Print.tensor`, `Print.args`, `Print.fenced`, ...) and combine them with operators:

| Expression        | Meaning                       |
|:------------------|:------------------------------|
| `a * b`           | `Print.seq(a, b)`             |
| `a ^ b`           | `Print.sup(a, b)`             |
| `a / b`           | `Print.fraction(a, b)`        |
| `a[b]`            | `Print.sub(a, b)`             |
| `a[b, c]`         | `Print.scripts(a; sub = b, sup = c)` |

Strings and `Symbol`s are promoted to `Print.text` whenever one operand is a `PrintFragment`,
as in `Print.bold(:p)[Print.index(1)]`. Attach a template globally via
`S(:name; print = frag)` (or `print = (var = ..., call = ...)` to give the bare variable its
own display), or return one from a scoped [`render`](@ref) callback.
"""
mutable struct PrintFragment
    @atomic ptr::Ptr{CPrintFragment}

    global wrap_fragment(ptr::Ptr{CPrintFragment}) = finalizer(release!, new(ptr))
end

free_function(::Type{PrintFragment}) = ptr_sym_fragment_free[]
Base.deepcopy_internal(x::PrintFragment, ::IdDict) = x
Base.cconvert(::Type{Ptr{CPrintFragment}}, f::PrintFragment) = f
Base.unsafe_convert(::Type{Ptr{CPrintFragment}}, f::PrintFragment) = handle(f)
Base.cconvert(::Type{Ptr{Ptr{CPrintFragment}}}, v::Vector{PrintFragment}) =
    HandleArray{PrintFragment, CPrintFragment}(v, map(handle, v))
Base.unsafe_convert(::Type{Ptr{Ptr{CPrintFragment}}}, v::HandleArray{PrintFragment}) =
    pointer(v.ptrs)
Base.broadcastable(f::PrintFragment) = Ref(f)
Base.show(io::IO, ::PrintFragment) = print(io, "PrintFragment(...)")

macro new_fragment(call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CPrintFragment}}))
    esc(quote
        $out = Ref{Ptr{CPrintFragment}}(C_NULL)
        @capi $call
        wrap_fragment($out[])
    end)
end

const _STYLE_BITS = (
    upright = UInt8(1),
    italic = UInt8(2),
    bold = UInt8(4),
    calligraphic = UInt8(8),
    blackboard = UInt8(16),
    fraktur = UInt8(32),
)

const _STYLE_ALIASES = (cal = :calligraphic, bb = :blackboard, frak = :fraktur)

const _ACCENT_CODES = (
    hat = Cint(0),
    tilde = Cint(1),
    bar = Cint(2),
    vec = Cint(3),
    dot = Cint(4),
    ddot = Cint(5),
    slashed = Cint(6),
    cancel = Cint(7),
    overline = Cint(8),
    underline = Cint(9),
)

const _ACCENT_NAMES = (
    :hat, :tilde, :bar, :vec, :dot, :ddot, :slashed, :cancel, :overline, :underline,
)

const _PRECEDENCE_CODES = (
    lowest = Cint(0),
    relation = Cint(1),
    sum = Cint(2),
    product = Cint(3),
    power = Cint(4),
    atom = Cint(5),
)

const _MODE_CODES = (
    symbolica = Cint(0),
    plain = Cint(0),
    latex = Cint(1),
    mathematica = Cint(2),
    sympy = Cint(3),
    typst = Cint(4),
    mathml = Cint(5),
)

const _MODE_NAMES = (:symbolica, :latex, :mathematica, :sympy, :typst, :mathml)

const _ROLE_NAMES = (
    :root, :argument, :term, :factor, :coefficient, :variable, :expansion_point,
    :numerator, :denominator, :power_base, :exponent, :script, :script_base,
    :subscript, :superscript, :matrix_entry, :custom,
)

"""
    Print

Constructors for [`PrintFragment`](@ref) display templates and mode formatters. Use them
qualified (`Print.tensor("g", "__")`) or bring them into scope with `using SymbolicaCAPI.Print`.

- Literals: `text`, `styled`, `bold`, `italic`, `upright`, `cal`, `bb`, `frak`, `raw`
- Arguments: `arg`, `index`, `args`, `factors`
- Combinators: `seq`, `precedence`, `head`, `validate`
- Accents: `accent`, `hat`, `tilde`, `bar`, `vec`, `dot`, `ddot`, `slashed`, `cancel`,
  `overline`, `underline`
- Delimiters: `fenced`, `parens`, `brackets`, `braces`, `abs`, `ket`, `bra`
- Layout: `infix`, `fraction`, `root`, `sub`, `sup`, `scripts`, `tensor`
- Formatters: `latex`, `typst`, `mathematica`, `sympy`, `mathml`, `canonical`

Literal text, such as names, operators and delimiters, can be given as a string or a Julia
`Symbol`: `Print.cal(:L)`, `Print.tensor(:g, "__")`.

`abs`, `vec`, `dot`, and `cancel` are not exported (they would clash with `Base`,
`LinearAlgebra`, and `SymbolicaCAPI.cancel`); call them as `Print.abs(...)` etc.
"""
module Print

const _CONSTRUCTORS = (
    :text, :styled, :bold, :italic, :upright, :cal, :bb, :frak, :raw,
    :arg, :index, :args, :factors, :head, :seq, :precedence, :validate,
    :accent, :hat, :tilde, :bar, :ddot, :slashed, :overline, :underline,
    :fenced, :parens, :brackets, :braces, :ket, :bra,
    :infix, :fraction, :root, :sub, :sup, :scripts, :tensor,
    :latex, :typst, :mathematica, :sympy, :mathml, :canonical,
)
# Qualified-only: exporting these would clash with `Base.abs`, `Base.vec`,
# `LinearAlgebra.dot`, and `SymbolicaCAPI.cancel` under `using`.
const _QUALIFIED = (:abs, :vec, :dot, :cancel)

for name in (_CONSTRUCTORS..., _QUALIFIED...)
    @eval function $name end
end

eval(Expr(:export, _CONSTRUCTORS...))
@static if VERSION >= v"1.11"
    eval(Expr(:public, _QUALIFIED...))
end

end # module Print

_to_fragment(f::PrintFragment) = f
_to_fragment(s::SymName) = Print.text(s)
_to_fragment(c::AbstractChar) = Print.text(string(c))
_to_fragment(x) = throw(ArgumentError(
    "expected a PrintFragment, a string or a Symbol, got $(typeof(x))"))

_frag_or_null(::Nothing) = nothing
_frag_or_null(x) = _to_fragment(x)

# --- literals ---------------------------------------------------------------------------------

"""
    Print.text(s) -> PrintFragment

Literal identifier, escaped automatically for every output mode.
"""
function Print.text(s::SymName)
    s = String(s)
    @new_fragment sym_fragment_text(s::Ptr{UInt8}, sizeof(s)::Csize_t)
end

"""
    Print.styled(s, styles::Symbol...) -> PrintFragment

Literal identifier with explicit math lettering. Combine any compatible subset of
`:upright`, `:italic`, `:bold`, `:calligraphic` (`:cal`), `:blackboard` (`:bb`), and
`:fraktur` (`:frak`). See also the shorthands [`Print.bold`](@ref), `Print.italic`,
`Print.upright`, `Print.cal`, `Print.bb`, and `Print.frak`.
"""
function Print.styled(s::SymName, styles::Symbol...)
    isempty(styles) && throw(ArgumentError("Print.styled requires at least one style symbol"))
    bits = UInt8(0)
    for st in styles
        st = get(_STYLE_ALIASES, st, st)
        haskey(_STYLE_BITS, st) || throw(ArgumentError(
            "unknown style :$st; expected one of $(keys(_STYLE_BITS)) or $(keys(_STYLE_ALIASES))"))
        bits |= _STYLE_BITS[st]
    end
    s = String(s)
    @new_fragment sym_fragment_styled(s::Ptr{UInt8}, sizeof(s)::Csize_t, bits::UInt8)
end

"Bold literal, `Print.styled(s, :bold)`."
Print.bold(s::SymName) = Print.styled(s, :bold)
"Italic literal, `Print.styled(s, :italic)`."
Print.italic(s::SymName) = Print.styled(s, :italic)
"Upright (roman) literal, `Print.styled(s, :upright)`."
Print.upright(s::SymName) = Print.styled(s, :upright)
"Calligraphic literal, `Print.styled(s, :calligraphic)`."
Print.cal(s::SymName) = Print.styled(s, :calligraphic)
"Blackboard-bold literal, `Print.styled(s, :blackboard)`."
Print.bb(s::SymName) = Print.styled(s, :blackboard)
"Fraktur literal, `Print.styled(s, :fraktur)`."
Print.frak(s::SymName) = Print.styled(s, :fraktur)

"""
    Print.raw(s) -> PrintFragment

Mode-specific raw output (escape hatch; prefer [`Print.text`](@ref) when possible).
"""
function Print.raw(s::SymName)
    s = String(s)
    @new_fragment sym_fragment_raw(s::Ptr{UInt8}, sizeof(s)::Csize_t)
end

# --- arguments --------------------------------------------------------------------------------

"""
    Print.arg(i) -> PrintFragment

Render the `i`-th function argument (1-based) with its own notation.
"""
function Print.arg(i::Integer)
    i >= 1 || throw(ArgumentError("argument index must be >= 1, got $i"))
    @new_fragment sym_fragment_arg(Csize_t(i - 1)::Csize_t)
end

"""
    Print.index(i) -> PrintFragment

Render the `i`-th argument (1-based), turning integer values `0, 1, ...` into index names
`i, j, ...`.
"""
function Print.index(i::Integer)
    i >= 1 || throw(ArgumentError("index argument position must be >= 1, got $i"))
    @new_fragment sym_fragment_index(Csize_t(i - 1)::Csize_t)
end

function _sep_code(sep::Symbol)
    sep === :comma ? Cint(0) :
    sep === :space ? Cint(1) :
    sep === :product ? Cint(2) :
    throw(ArgumentError("unknown separator :$sep; expected :comma, :space, or :product"))
end

"""
    Print.args() -> PrintFragment
    Print.args(range::AbstractUnitRange; sep = :comma) -> PrintFragment
    Print.args(start::Integer; sep = :comma) -> PrintFragment

Render all arguments as a pageable list (`Print.args()`), or a 1-based range of arguments
separated by `:comma`, `:space`, or `:product`. A single integer `start` renders arguments
`start:end`.
"""
Print.args() = @new_fragment sym_fragment_arguments()
function Print.args(r::AbstractUnitRange{<:Integer}; sep::Symbol = :comma)
    first(r) >= 1 || throw(ArgumentError("argument range must start at >= 1, got $r"))
    stop = max(last(r), first(r) - 1)
    @new_fragment sym_fragment_arg_range(
        Csize_t(first(r) - 1)::Csize_t, Csize_t(stop)::Csize_t, Cint(1)::Cint, _sep_code(sep)::Cint)
end
function Print.args(start::Integer; sep::Symbol = :comma)
    start >= 1 || throw(ArgumentError("argument start must be >= 1, got $start"))
    @new_fragment sym_fragment_arg_range(
        Csize_t(start - 1)::Csize_t, Csize_t(0)::Csize_t, Cint(0)::Cint, _sep_code(sep)::Cint)
end

"""
    Print.factors(range::AbstractUnitRange) -> PrintFragment
    Print.factors(start::Integer) -> PrintFragment

Render a 1-based range of arguments multiplied together, parenthesizing sums.
"""
Print.factors(r::AbstractUnitRange{<:Integer}) = Print.args(r; sep = :product)
Print.factors(start::Integer) = Print.args(start; sep = :product)

# --- combinators ------------------------------------------------------------------------------

"""
    Print.seq(items...) -> PrintFragment

Juxtapose a sequence of fragments (strings become [`Print.text`](@ref)). `a * b` is
`Print.seq(a, b)`.
"""
function Print.seq(items...)
    frags = PrintFragment[_to_fragment(p) for p in items]
    @new_fragment sym_fragment_sequence(frags::Ptr{Ptr{CPrintFragment}}, length(frags)::Csize_t)
end

"""
    Print.precedence(body, prec::Symbol) -> PrintFragment

Set the outward precedence (`:lowest`, `:relation`, `:sum`, `:product`, `:power`, `:atom`)
of `body`, which controls when Symbolica parenthesizes it.
"""
function Print.precedence(body, prec::Symbol)
    haskey(_PRECEDENCE_CODES, prec) || throw(ArgumentError(
        "unknown precedence :$prec; expected one of $(keys(_PRECEDENCE_CODES))"))
    b = _to_fragment(body)
    @new_fragment sym_fragment_with_precedence(b::Ptr{CPrintFragment}, _PRECEDENCE_CODES[prec]::Cint)
end

"""
    Print.head(body) -> PrintFragment

Style `body` with Symbolica's built-in function-head color in terminal output.
"""
function Print.head(body)
    b = _to_fragment(body)
    @new_fragment sym_fragment_as_head(b::Ptr{CPrintFragment})
end

"""
    Print.validate(frag; atom = nothing) -> frag

Check a template (e.g. for repeated argument references), throwing an `ArgumentError` if it
is invalid. With `atom`, also check that every referenced argument exists in that
expression.
"""
function Print.validate(f::PrintFragment; atom = nothing)
    if atom === nothing
        @capi sym_fragment_validate(f::Ptr{CPrintFragment})
    else
        e = Expression(atom)
        @capi sym_fragment_validate_for(f::Ptr{CPrintFragment}, e::Ptr{CAtom})
    end
    f
end

# --- accents ----------------------------------------------------------------------------------

"""
    Print.accent(body, kind::Symbol) -> PrintFragment

Decorate `body` with `:hat`, `:tilde`, `:bar`, `:vec`, `:dot`, `:ddot`, `:slashed`, `:cancel`,
`:overline`, or `:underline`. Each kind also has a shorthand, e.g. `Print.hat(body)`.
"""
function Print.accent(body, kind::Symbol)
    haskey(_ACCENT_CODES, kind) || throw(ArgumentError(
        "unknown accent :$kind; expected one of $(keys(_ACCENT_CODES))"))
    b = _to_fragment(body)
    @new_fragment sym_fragment_accent(b::Ptr{CPrintFragment}, _ACCENT_CODES[kind]::Cint)
end

for kind in _ACCENT_NAMES
    doc = "    Print.$kind(body) -> PrintFragment\n\nShorthand for `Print.accent(body, :$kind)`."
    @eval begin
        Print.$kind(body) = Print.accent(body, $(QuoteNode(kind)))
        @doc $doc Print.$kind
    end
end

# --- delimiters -------------------------------------------------------------------------------

"""
    Print.fenced(open, body, close) -> PrintFragment

Wrap `body` in the delimiters `open` and `close`, e.g. `Print.fenced("⟨", Print.args(), "|")`.
Shorthands: `Print.parens`, `Print.brackets`, `Print.braces`, `Print.abs`, `Print.ket`,
`Print.bra`.
"""
function Print.fenced(open::SymName, body, close::SymName)
    open, close, b = String(open), String(close), _to_fragment(body)
    @new_fragment sym_fragment_fenced(
        open::Ptr{UInt8}, sizeof(open)::Csize_t, b::Ptr{CPrintFragment},
        close::Ptr{UInt8}, sizeof(close)::Csize_t)
end

"`(body)`"
Print.parens(body) = Print.fenced("(", body, ")")
"`[body]`"
Print.brackets(body) = Print.fenced("[", body, "]")
"`{body}`"
Print.braces(body) = Print.fenced("{", body, "}")
"`|body|`"
Print.abs(body) = Print.fenced("|", body, "|")
"Dirac ket `|body⟩`."
Print.ket(body) = Print.fenced("|", body, "⟩")
"Dirac bra `⟨body|`."
Print.bra(body) = Print.fenced("⟨", body, "|")

# --- layout -----------------------------------------------------------------------------------

"""
    Print.infix(op) -> PrintFragment
    Print.infix(left, op, right) -> PrintFragment

Place the operator `op` between all arguments of a call, or between `left` and `right`.
"""
function Print.infix(op::SymName)
    op = String(op)
    @new_fragment sym_fragment_infix(op::Ptr{UInt8}, sizeof(op)::Csize_t)
end
function Print.infix(left, op::SymName, right)
    l, op, r = _to_fragment(left), String(op), _to_fragment(right)
    @new_fragment sym_fragment_infix_between(
        l::Ptr{CPrintFragment}, op::Ptr{UInt8}, sizeof(op)::Csize_t, r::Ptr{CPrintFragment})
end

"""
    Print.fraction(num, den) -> PrintFragment

Render `num` over `den`. `a / b` is `Print.fraction(a, b)`.
"""
function Print.fraction(num, den)
    n, d = _to_fragment(num), _to_fragment(den)
    @new_fragment sym_fragment_fraction(n::Ptr{CPrintFragment}, d::Ptr{CPrintFragment})
end

"""
    Print.root(radicand, degree = nothing) -> PrintFragment

Render the radical `√radicand`, or the `degree`-th root when `degree !== nothing`.
"""
function Print.root(radicand, degree = nothing)
    r = _to_fragment(radicand)
    if degree === nothing
        @new_fragment sym_fragment_root(r::Ptr{CPrintFragment}, C_NULL::Ptr{CPrintFragment})
    else
        d = _to_fragment(degree)
        @new_fragment sym_fragment_root(r::Ptr{CPrintFragment}, d::Ptr{CPrintFragment})
    end
end

"""
    Print.sub(base, sub) -> PrintFragment

Attach the subscript `sub` to `base`. `a[b]` is `Print.sub(a, b)`.
"""
function Print.sub(base, sub)
    b, s = _to_fragment(base), _to_fragment(sub)
    @new_fragment sym_fragment_subscript(b::Ptr{CPrintFragment}, s::Ptr{CPrintFragment})
end

"""
    Print.sup(base, sup) -> PrintFragment

Attach the superscript `sup` to `base`. `a ^ b` is `Print.sup(a, b)`.
"""
function Print.sup(base, sup)
    b, s = _to_fragment(base), _to_fragment(sup)
    @new_fragment sym_fragment_superscript(b::Ptr{CPrintFragment}, s::Ptr{CPrintFragment})
end

"""
    Print.scripts(base; sub = nothing, sup = nothing) -> PrintFragment

Attach a subscript and/or a superscript to `base`; given both, they are vertically aligned.
`a[b, c]` is `Print.scripts(a; sub = b, sup = c)`.
"""
function Print.scripts(base; sub = nothing, sup = nothing)
    sub === nothing && sup === nothing &&
        throw(ArgumentError("Print.scripts requires `sub`, `sup`, or both"))
    sub === nothing && return Print.sup(base, sup)
    sup === nothing && return Print.sub(base, sub)
    b, lo, hi = _to_fragment(base), _to_fragment(sub), _to_fragment(sup)
    @new_fragment sym_fragment_scripts(
        b::Ptr{CPrintFragment}, lo::Ptr{CPrintFragment}, hi::Ptr{CPrintFragment})
end

"""
    Print.tensor(base, positions::AbstractString; indices = false) -> PrintFragment

Attach one index slot per argument from a position string of `'^'` (upper) and `'_'`
(lower), e.g. `Print.tensor("T", "^_^")` renders `T(mu, nu, rho)` as `T^{mu}_{nu}^{rho}`.

- `indices = false`: slots show the arguments as they are;
- `indices = true`: integer arguments are shown as index names (`Print.index`);
- `indices = [frag, ...]`: one explicit fragment per slot (reordered or composed indices).

As a bare variable, a tensor symbol displays as its `base`.
"""
function Print.tensor(base, positions::SymName; indices = false)
    b, pos = _to_fragment(base), String(positions)
    if indices === false
        return @new_fragment sym_fragment_tensor(
            b::Ptr{CPrintFragment}, pos::Ptr{UInt8}, sizeof(pos)::Csize_t)
    end
    frags = if indices === true
        PrintFragment[Print.index(i) for i in 1:ncodeunits(pos)]
    elseif indices isa Union{AbstractVector, Tuple}
        PrintFragment[_to_fragment(i) for i in indices]
    else
        throw(ArgumentError("`indices` must be a Bool or a collection of fragments"))
    end
    @new_fragment sym_fragment_tensor_with_indices(
        b::Ptr{CPrintFragment}, pos::Ptr{UInt8}, sizeof(pos)::Csize_t,
        frags::Ptr{Ptr{CPrintFragment}}, length(frags)::Csize_t)
end

# --- operators --------------------------------------------------------------------------------
# Every method has at least one `PrintFragment` argument (no type piracy on strings or
# `Symbol`s: `:a * :b` stays a `MethodError`).

const _FragmentLike = Union{PrintFragment, SymName}

Base.:*(a::PrintFragment, b::PrintFragment) = Print.seq(a, b)
Base.:*(a::PrintFragment, b::SymName) = Print.seq(a, b)
Base.:*(a::SymName, b::PrintFragment) = Print.seq(a, b)

Base.:^(a::PrintFragment, b::_FragmentLike) = Print.sup(a, b)
Base.:^(a::PrintFragment, n::Integer) = Print.sup(a, Print.text(string(n)))
Base.:^(a::SymName, b::PrintFragment) = Print.sup(a, b)
# A literal exponent, `f^-1` or `f^2`, is a superscript too (not `inv(f)` or `f * f`).
Base.literal_pow(::typeof(^), a::PrintFragment, ::Val{n}) where {n} = a^n

Base.:/(a::PrintFragment, b::_FragmentLike) = Print.fraction(a, b)
Base.:/(a::SymName, b::PrintFragment) = Print.fraction(a, b)

Base.getindex(a::PrintFragment, sub::_FragmentLike) = Print.sub(a, sub)
Base.getindex(a::PrintFragment, sub::_FragmentLike, sup::_FragmentLike) =
    Print.scripts(a; sub, sup)

# --- symbol display registration (used by `S(name; print = ...)`) ----------------------------

_display_pair(f::PrintFragment) = (nothing, f)
_display_pair(s::SymName) = (nothing, Print.text(s))
function _display_pair(nt::NamedTuple)
    for k in keys(nt)
        k in (:var, :call) || throw(ArgumentError(
            "unknown key `$k` in `print = (...)`; expected `call` and an optional `var`, " *
            "e.g. `print = (var = \"g\", call = Print.tensor(\"g\", \"__\"))`"))
    end
    haskey(nt, :call) || throw(ArgumentError(
        "`print = (...)` requires a `call` template, " *
        "e.g. `print = (var = \"g\", call = Print.tensor(\"g\", \"__\"))`"))
    (_frag_or_null(get(nt, :var, nothing)), _to_fragment(nt.call))
end
_display_pair(x) = throw(ArgumentError(
    "`print` must be a PrintFragment, a string, a Symbol, or a `(var = ..., call = ...)` " *
    "named tuple, got $(typeof(x))"))

"""
    _register_symbol_display(name::String, attrs::UInt32, print_spec) -> Sym

Define (or live-update) the symbol `name` with a display template. `print_spec` is a
`PrintFragment`, a string (`Print.text`), or a named tuple `(call = ..., var = ...)`. Without
`var`, the bare-variable display is derived from `call` (e.g. a tensor's base).
"""
function _register_symbol_display(name::String, attrs::UInt32, print_spec)
    var, call = _display_pair(print_spec)
    if var === nothing
        Sym(@new_atom sym_symbol_with_display_pair(
            name::Ptr{UInt8}, sizeof(name)::Csize_t, attrs::UInt32,
            C_NULL::Ptr{CPrintFragment}, call::Ptr{CPrintFragment}))
    else
        Sym(@new_atom sym_symbol_with_display_pair(
            name::Ptr{UInt8}, sizeof(name)::Csize_t, attrs::UInt32,
            var::Ptr{CPrintFragment}, call::Ptr{CPrintFragment}))
    end
end

# ============================================================================================
# 2. RenderOptions & PrintContext
# ============================================================================================

"""
    RenderOptions(; mode = :symbolica, color = nothing, max_line_length = nothing, ...)

Immutable formatting options mapped directly onto Symbolica's Rust `RenderOptions`.

Modes: `:symbolica` (or `:plain`), `:latex`, `:mathematica`, `:sympy`, `:typst`, `:mathml`.
Pass to [`render`](@ref), [`Formatted`](@ref), or `IOContext(io, :symbolica_options => opts)`.
`hide_namespace` is a namespace given as a string or a `Symbol`, as in
`hide_namespace = :julia`.
"""
Base.@kwdef struct RenderOptions
    mode::Symbol = :symbolica
    color::Union{Nothing, Bool} = nothing
    color_top_level_sum::Union{Nothing, Bool} = nothing
    color_builtin_symbols::Union{Nothing, Bool} = nothing
    color_namespace::Union{Nothing, Bool} = nothing
    max_line_length::Union{Nothing, Int} = nothing
    indentation::Int = 4
    max_terms::Union{Nothing, Int} = nothing
    terms_on_new_line::Bool = false
    pretty_matrix::Bool = false
    num_exp_as_superscript::Union{Nothing, Bool} = nothing
    num_sub_as_subscript::Union{Nothing, Bool} = nothing
    double_star_for_exponentiation::Union{Nothing, Bool} = nothing
    symmetric_finite_field::Bool = false
    print_ring::Union{Nothing, Bool} = nothing
    explicit_rational_polynomial::Bool = false
    hide_all_namespaces::Union{Nothing, Bool} = nothing
    hide_namespace::Union{Nothing, String} = nothing
    include_attributes::Bool = false
    precision::Union{Nothing, Int} = nothing
    multiplication_operator::Union{Nothing, Char} = nothing
    printer_order::Symbol = :scoped_first
    strict::Bool = false

    # Positional, as called by the keyword constructor: `hide_namespace = :julia` becomes a
    # string, and the other fields are converted as usual.
    function RenderOptions(fields...)
        length(fields) == fieldcount(RenderOptions) ||
            throw(MethodError(RenderOptions, fields))
        new(map(_render_option_field, fieldnames(RenderOptions), fields)...)
    end
end

_render_option_field(name::Symbol, value) =
    name === :hide_namespace && value isa Symbol ? String(value) : value

mutable struct _NativeRenderOptions
    @atomic ptr::Ptr{CRenderOptions}
    global _wrap_render_options(ptr::Ptr{CRenderOptions}) = finalizer(release!, new(ptr))
end
free_function(::Type{_NativeRenderOptions}) = ptr_sym_render_options_free[]
Base.deepcopy_internal(x::_NativeRenderOptions, ::IdDict) = x
Base.cconvert(::Type{Ptr{CRenderOptions}}, o::_NativeRenderOptions) = o
Base.unsafe_convert(::Type{Ptr{CRenderOptions}}, o::_NativeRenderOptions) = handle(o)

_tri(x::Nothing) = Cint(-1)
_tri(x::Bool) = Cint(x ? 1 : 0)

function _build_native_options(opts::RenderOptions)
    haskey(_MODE_CODES, opts.mode) || throw(ArgumentError(
        "unknown print mode :$(opts.mode); expected one of $(keys(_MODE_CODES))"))
    order_code = opts.printer_order === :scoped_first ? Cint(0) :
        opts.printer_order === :registered_first ? Cint(1) :
        throw(ArgumentError("unknown printer_order :$(opts.printer_order); expected :scoped_first or :registered_first"))
    color_code = opts.color === nothing ? Cint(0) : Cint(opts.color ? 1 : 0)
    ns = opts.hide_namespace === nothing ? "" : opts.hide_namespace
    mul_op = opts.multiplication_operator === nothing ? UInt32(0) : UInt32(opts.multiplication_operator)
    cfg = Ref(CRenderConfig(
        _MODE_CODES[opts.mode],
        color_code,
        _tri(opts.color_top_level_sum),
        _tri(opts.color_builtin_symbols),
        _tri(opts.color_namespace),
        Csize_t(opts.max_line_length === nothing ? 0 : max(0, opts.max_line_length)),
        Csize_t(max(0, opts.indentation)),
        Csize_t(opts.max_terms === nothing ? 0 : max(0, opts.max_terms)),
        Cint(opts.terms_on_new_line),
        Cint(opts.pretty_matrix),
        _tri(opts.num_exp_as_superscript),
        _tri(opts.num_sub_as_subscript),
        _tri(opts.double_star_for_exponentiation),
        Cint(opts.symmetric_finite_field),
        _tri(opts.print_ring),
        Cint(opts.explicit_rational_polynomial),
        _tri(opts.hide_all_namespaces),
        Cint(opts.include_attributes),
        Csize_t(opts.precision === nothing ? 0 : max(0, opts.precision)),
        mul_op,
        order_code,
        Cint(opts.strict),
        isempty(ns) ? Ptr{Cchar}(C_NULL) : Base.unsafe_convert(Ptr{Cchar}, ns),
        Csize_t(sizeof(ns)),
    ))
    out = Ref{Ptr{CRenderOptions}}(C_NULL)
    GC.@preserve ns cfg begin
        @capi sym_render_options_from_config(cfg::Ref{CRenderConfig}, out::Ref{Ptr{CRenderOptions}})
    end
    _wrap_render_options(out[])
end

"""
    PrintContext

Read-only context passed to a scoped custom print callback `fn(atom::Expression, ctx::PrintContext)`:
- `ctx.mode::Symbol` (`:symbolica`, `:latex`, `:mathematica`, `:sympy`, `:typst`, `:mathml`)
- `ctx.role::Symbol` (`:root`, `:variable`, `:coefficient`, `:factor`, `:exponent`, `:matrix_entry`, …)
- `ctx.depth::Int`, `ctx.script_depth::Int`
- `ctx.accent::Union{Nothing, Symbol}`
- `ctx.matrix_index::Union{Nothing, Tuple{Int, Int}}`: the 1-based `(row, col)` of the
  entry when the callback is asked for a whole entry of a rendered [`SymMatrix`](@ref)
  (`role === :matrix_entry`). It is `nothing` in every other call, including the calls for
  sub-expressions inside an entry, whose `role` is that of their own position.
"""
struct PrintContext
    mode::Symbol
    role::Symbol
    depth::Int
    script_depth::Int
    accent::Union{Nothing, Symbol}
    matrix_index::Union{Nothing, Tuple{Int, Int}}
end

function _decode_context(info::CPrintContextInfo)
    mode = 0 <= info.mode < length(_MODE_NAMES) ? _MODE_NAMES[info.mode + 1] : :symbolica
    role = 0 <= info.role < length(_ROLE_NAMES) ? _ROLE_NAMES[info.role + 1] : :root
    accent = 0 <= info.accent < length(_ACCENT_NAMES) ? _ACCENT_NAMES[info.accent + 1] : nothing
    mat_idx = role === :matrix_entry ? (Int(info.matrix_row) + 1, Int(info.matrix_col) + 1) : nothing
    PrintContext(mode, role, Int(info.depth), Int(info.script_depth), accent, mat_idx)
end

mutable struct _PrintCallbackState
    fn::Any
    err::Any
end

function _print_callback_trampoline(
        atom_ptr::Ptr{CAtom},
        ctx_ptr::Ptr{CPrintContextInfo},
        userdata::Ptr{Cvoid},
        err_flag::Ptr{Cint})::Ptr{CPrintFragment}
    state = unsafe_pointer_to_objref(userdata)::_PrintCallbackState
    try
        expr = wrap_atom(atom_ptr)
        ctx = _decode_context(unsafe_load(ctx_ptr))
        res = state.fn(expr, ctx)
        res === nothing && return Ptr{CPrintFragment}(C_NULL)
        frag = res isa PrintFragment ? res :
               res isa AbstractString ? Print.text(res) :
               throw(ArgumentError("custom print callback must return PrintFragment, AbstractString, or nothing, got $(typeof(res))"))
        # Clone an owned handle for Rust to consume so Julia's GC cannot free `frag` early.
        out = Ref{Ptr{CPrintFragment}}(C_NULL)
        @capi sym_fragment_clone(frag::Ptr{CPrintFragment}, out::Ref{Ptr{CPrintFragment}})
        return out[]
    catch e
        state.err = e
        unsafe_store!(err_flag, Cint(1))
        return Ptr{CPrintFragment}(C_NULL)
    end
end

const _PRINT_CALLBACK_CFUNC = Ref{Ptr{Cvoid}}(C_NULL)

function _init_render_callback()
    _PRINT_CALLBACK_CFUNC[] = @cfunction(
        _print_callback_trampoline,
        Ptr{CPrintFragment},
        (Ptr{CAtom}, Ptr{CPrintContextInfo}, Ptr{Cvoid}, Ptr{Cint}))
end

# ============================================================================================
# 3. Unified render() + mode formatters + IOContext & Formatted wrapper
# ============================================================================================

"Every Symbolica value that [`render`](@ref) can format."
const Renderable = Union{
    Symbolic, AbstractSymPoly, AbstractSymRatPoly, Series, SymMatrix,
}

function _render_call(e::Symbolic, native::_NativeRenderOptions, cb::Ptr{Cvoid}, ud::Ptr{Cvoid})
    e = Expression(e)
    out = Ref{Ptr{Cchar}}(C_NULL)
    if cb == C_NULL
        @capi_long sym_render_atom(e::Ptr{CAtom}, native::Ptr{CRenderOptions},
            cb::Ptr{Cvoid}, ud::Ptr{Cvoid}, out::Ref{Ptr{Cchar}})
    else
        @capi sym_render_atom(e::Ptr{CAtom}, native::Ptr{CRenderOptions},
            cb::Ptr{Cvoid}, ud::Ptr{Cvoid}, out::Ref{Ptr{Cchar}})
    end
    take_string(out)
end

for (T, C, fn) in (
        (:(Polynomial{<:Any, CPoly}), :CPoly, :sym_render_poly),
        (:(Polynomial{<:Any, CFFPoly}), :CFFPoly, :sym_render_ffpoly),
        (:(RationalPolynomial{<:Any, CRatPoly}), :CRatPoly, :sym_render_ratpoly),
        (:(RationalPolynomial{<:Any, CFFRatPoly}), :CFFRatPoly, :sym_render_ffratpoly),
        (:Series, :CSeries, :sym_render_series),
        (:(SymMatrix{<:Any, CMatrix}), :CMatrix, :sym_render_matrix),
        (:(SymMatrix{<:Any, CFFMatrix}), :CFFMatrix, :sym_render_ffmatrix))
    @eval function _render_call(x::$T, native::_NativeRenderOptions, cb::Ptr{Cvoid}, ud::Ptr{Cvoid})
        out = Ref{Ptr{Cchar}}(C_NULL)
        if cb == C_NULL
            @capi_long $fn(x::Ptr{$C}, native::Ptr{CRenderOptions},
                cb::Ptr{Cvoid}, ud::Ptr{Cvoid}, out::Ref{Ptr{Cchar}})
        else
            @capi $fn(x::Ptr{$C}, native::Ptr{CRenderOptions},
                cb::Ptr{Cvoid}, ud::Ptr{Cvoid}, out::Ref{Ptr{Cchar}})
        end
        take_string(out)
    end
end

function _merge_options(options::Union{Nothing, RenderOptions}, kwargs)
    options === nothing && return RenderOptions(; kwargs...)
    isempty(kwargs) && return options
    # Override specific fields of `options` with `kwargs`.
    nt = NamedTuple{fieldnames(RenderOptions)}(
        ntuple(i -> getfield(options, i), fieldcount(RenderOptions)))
    RenderOptions(; merge(nt, NamedTuple(kwargs))...)
end

"""
    render(x; options = nothing, printer = nothing, kwargs...) -> String

Format any Symbolica value (`Expression`, `Sym`, `Polynomial`, `RationalPolynomial`, `Series`,
`SymMatrix`, over any supported coefficient domain) with Symbolica's unified structural
renderer.

Pass either `options = RenderOptions(...)` or keyword arguments of [`RenderOptions`](@ref)
directly (e.g. `mode = :latex`, `color = true`, `terms_on_new_line = true`, `strict = true`).
Pass `printer = (atom, ctx) -> ...` for a scoped custom print callback returning a
[`PrintFragment`](@ref), a literal `String`, or `nothing` to fall back.

See also the mode formatters `Print.latex`, `Print.typst`, `Print.mathematica`,
`Print.sympy`, `Print.mathml`, and `Print.canonical`.
"""
function render(x::Renderable; options::Union{Nothing, RenderOptions} = nothing,
        printer = nothing, kwargs...)
    native = _build_native_options(_merge_options(options, kwargs))
    if printer === nothing
        return _render_call(x, native, C_NULL, C_NULL)
    end
    state = _PrintCallbackState(printer, nothing)
    cb = _PRINT_CALLBACK_CFUNC[]
    GC.@preserve state begin
        try
            return _render_call(x, native, cb, pointer_from_objref(state))
        catch
            state.err !== nothing && rethrow(state.err)
            rethrow()
        end
    end
end

"""
    Print.latex(x; printer = nothing, kwargs...) -> String

LaTeX source of `x` (without math delimiters); see [`render`](@ref) for the keywords.
"""
Print.latex(x::Renderable; kwargs...) = render(x; kwargs..., mode = :latex)

"""
    Print.typst(x; printer = nothing, kwargs...) -> String

Typst math source of `x`; see [`render`](@ref) for the keywords.
"""
Print.typst(x::Renderable; kwargs...) = render(x; kwargs..., mode = :typst)

"""
    Print.mathematica(x; printer = nothing, kwargs...) -> String

Mathematica input form of `x`; see [`render`](@ref) for the keywords.
"""
Print.mathematica(x::Renderable; kwargs...) = render(x; kwargs..., mode = :mathematica)

"""
    Print.sympy(x; printer = nothing, kwargs...) -> String

SymPy input form of `x`; see [`render`](@ref) for the keywords.
"""
Print.sympy(x::Renderable; kwargs...) = render(x; kwargs..., mode = :sympy)

"""
    Print.mathml(x; printer = nothing, kwargs...) -> String

MathML fragment of `x` (without the `<math>` root); see [`render`](@ref) for the keywords.
"""
Print.mathml(x::Renderable; kwargs...) = render(x; kwargs..., mode = :mathml)

"""
    Print.canonical(x) -> String

A complete, machine-readable form of an expression that includes namespaces and ignores
custom printers. `E` (or `parse(Expression, s)`) parses it back to an equal expression, also
in another session.
"""
Print.canonical(x::Symbolic) = format(x, 2)

Base.show(io::IO, ::MIME"text/latex", x::Renderable) = print(io, "\$\$", Print.latex(x), "\$\$")
Base.show(io::IO, ::MIME"text/typst", x::Renderable) = print(io, Print.typst(x))

# IOContext-aware text/plain display for expressions:
# Respects :color (ANSI rainbow colors in REPL), :displaysize, :limit, :compact,
# :symbolica_options, and :symbolica_printer.
function _options_from_io(io::IO; default_max_terms::Union{Nothing, Int} = nothing)
    base = get(io, :symbolica_options, nothing)
    if base isa RenderOptions
        return base
    end
    use_color = get(io, :color, false)::Bool
    limited = get(io, :limit, false)::Bool
    compact = get(io, :compact, false)::Bool
    max_terms = compact ? 25 : (limited ? default_max_terms : nothing)
    max_width = if limited && haskey(io, :displaysize)
        cols = displaysize(io)[2]
        cols >= 40 ? cols : nothing
    else
        nothing
    end
    RenderOptions(
        mode = :symbolica,
        color = use_color,
        max_line_length = max_width,
        max_terms = max_terms,
        num_exp_as_superscript = use_color ? true : nothing,
    )
end

function Base.show(io::IO, ::MIME"text/plain", e::Symbolic)
    opts = _options_from_io(io; default_max_terms = 100)
    printer = get(io, :symbolica_printer, nothing)
    if printer === nothing && !opts.terms_on_new_line && opts.color != true &&
            opts.max_line_length === nothing && opts.mode === :symbolica &&
            opts.num_exp_as_superscript === nothing
        print(io, format(e, 0, opts.max_terms === nothing ? 0 : opts.max_terms))
    else
        print(io, render(e; options = opts, printer))
    end
end

"""
    Formatted(value; options = nothing, printer = nothing, kwargs...)

Lightweight display wrapper that renders `value` with custom [`RenderOptions`](@ref) and/or a
scoped `printer` callback across `text/plain`, `text/latex`, `text/typst`, and `text/html`.
"""
struct Formatted{T <: Renderable, P}
    value::T
    options::RenderOptions
    printer::P
end

function Formatted(value::T; options::Union{Nothing, RenderOptions} = nothing,
        printer = nothing, kwargs...) where {T <: Renderable}
    Formatted(value, _merge_options(options, kwargs), printer)
end

# The mode formatters keep the options and printer of a `Formatted` value; keywords override
# them.
for (fn, mode) in ((:latex, :latex), (:typst, :typst), (:mathematica, :mathematica),
        (:sympy, :sympy), (:mathml, :mathml))
    @eval Print.$fn(f::Formatted; printer = f.printer, kwargs...) =
        render(f.value; options = f.options, printer, kwargs..., mode = $(QuoteNode(mode)))
end

"""
    render(mime::MIME, x; kwargs...) -> String

Format `x` for the MIME type `MIME"text/plain"` (`mode = :symbolica`), `MIME"text/latex"`,
`MIME"text/typst"` or `MIME"text/mathml"`, as in `render(MIME("text/latex"), x)`. `x` can also
be a [`Formatted`](@ref) value, whose options and printer are kept. The output is the same as
that of the mode formatters such as `Print.latex`, without math delimiters.
"""
render(::MIME"text/plain", x::Renderable; kwargs...) = render(x; kwargs..., mode = :symbolica)

for (mime, mode) in (("text/latex", :latex), ("text/typst", :typst), ("text/mathml", :mathml))
    @eval begin
        render(::MIME{Symbol($mime)}, x::Renderable; kwargs...) =
            render(x; kwargs..., mode = $(QuoteNode(mode)))
        render(::MIME{Symbol($mime)}, f::Formatted; printer = f.printer, kwargs...) =
            render(f.value; options = f.options, printer, kwargs...,
                mode = $(QuoteNode(mode)))
    end
end
render(::MIME"text/plain", f::Formatted; printer = f.printer, kwargs...) =
    render(f.value; options = f.options, printer, kwargs..., mode = :symbolica)

Base.show(io::IO, f::Formatted) = print(io, render(f.value; options = f.options, printer = f.printer))
function Base.show(io::IO, ::MIME"text/plain", f::Formatted)
    opts = f.options.color === nothing ?
        _merge_options(f.options, (color = get(io, :color, false)::Bool,)) : f.options
    print(io, render(f.value; options = opts, printer = f.printer))
end
Base.show(io::IO, ::MIME"text/latex", f::Formatted) = print(io, "\$\$", Print.latex(f), "\$\$")
Base.show(io::IO, ::MIME"text/typst", f::Formatted) = print(io, Print.typst(f))
function Base.show(io::IO, ::MIME"text/html", f::Formatted)
    mml = Print.mathml(f)
    write(io, STIX_FONT_STYLE, "<math display=\"block\" style=\"font-family:'STIX Two Math',Cambria Math,serif;\">", mml, "</math>")
end

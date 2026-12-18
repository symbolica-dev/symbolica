# Symbols and expressions.

"""
    Expression <: Number

An immutable symbolic expression. See [`E`](@ref) for its construction.

`==` tests structural equality of normalized expressions and promotes numbers, so that
`E("x+1") - x == 1`, but exact and floating-point numbers differ: `E(2) != 2.0`. Use `iszero(expand(a - b))` to compare up to expansion. `isequal` and hence
dictionary keys never identify an expression with a plain number.

As a `Number`, an expression is a scalar for broadcasting, iteration and `length`; use
[`atom_arguments`](@ref) to inspect its children.
"""
mutable struct Expression <: Number
    @atomic ptr::Ptr{CAtom}

    global wrap_atom(ptr::Ptr{CAtom}) = finalizer(release!, new(ptr))
end

free_function(::Type{Expression}) = ptr_sym_atom_free[]
Base.deepcopy_internal(x::Expression, ::IdDict) = x # immutable handle: shared, not duplicated

Base.cconvert(::Type{Ptr{CAtom}}, e::Expression) = e
Base.unsafe_convert(::Type{Ptr{CAtom}}, e::Expression) = handle(e)
Base.cconvert(::Type{Ptr{Ptr{CAtom}}}, v::Vector{Expression}) =
    HandleArray{Expression, CAtom}(v, map(handle, v))
Base.unsafe_convert(::Type{Ptr{Ptr{CAtom}}}, v::HandleArray{Expression}) = pointer(v.ptrs)

"Call a function that stores a new expression in its last argument, and return it."
macro new_atom(call, long = false)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CAtom}}))
    run = long ? :(@capi_long $call) : :(@capi $call)
    esc(quote
        $out = Ref{Ptr{CAtom}}(C_NULL)
        $run
        wrap_atom($out[])
    end)
end

"""
    Sym <: Number

A symbol: a variable, a function name or a wildcard. Create it with [`S`](@ref) or
[`@syms`](@ref). Calling a symbol applies it as a function: `S("f")(x, 2)`.
"""
struct Sym <: Number
    expression::Expression

    Sym(e::Expression) = new(e)
end

const Symbolic = Union{Expression, Sym}
const PlainNumber = Union{Real, Complex}

# Julia identifiers: a `Symbol` such as `:x` names the Symbolica symbol `x`.
const SymName = Union{Symbol, AbstractString}
# A variable argument: a symbolic value or the `Symbol` naming one, as in `derivative(e, :x)`.
const VarLike = Union{Symbolic, Symbol}

Expression(s::Sym) = s.expression
Expression(e::Expression) = e

"""
    S(name; symmetric, antisymmetric, cyclesymmetric, linear, real, integer, positive, scalar,
      print = nothing)

Get or define the symbol `name`. Names without a namespace are put in the namespace `julia`.
Names that end in one, two or three underscores are wildcards in patterns, which match one,
one or more, and zero or more arguments.

Attributes are fixed when a symbol is first defined. Omitting all of them returns an existing
symbol as it is, whereas different ones throw.

`name` is a string or a Julia `Symbol`: `S(:x) == S("x")`.

`print` attaches a custom notation to the symbol: a `PrintFragment`, a literal string or
`Symbol`, or a named tuple `(var = ..., call = ...)` with separate templates for the bare
symbol and for its calls.

    S(names...; attributes...)

Return a tuple of symbols, for any mix of strings and `Symbol`s.
"""
function S(name::AbstractString; symmetric::Bool = false, antisymmetric::Bool = false,
        cyclesymmetric::Bool = false, linear::Bool = false, real::Bool = false,
        integer::Bool = false, positive::Bool = false, scalar::Bool = false,
        print = nothing)
    # The order is part of the ABI.
    flags = (symmetric, antisymmetric, cyclesymmetric, linear, real, integer, positive, scalar)
    attributes = reduce(|, (UInt32(flag) << (i - 1) for (i, flag) in enumerate(flags)); init = UInt32(0))
    name = String(name)
    print === nothing || return _as_sym(_register_symbol_display(name, attributes, print))
    Sym(@new_atom sym_symbol(name::Ptr{UInt8}, sizeof(name)::Csize_t, attributes::UInt32))
end
S(name::Symbol; attributes...) = S(String(name); attributes...)
S(a::SymName, b::SymName, rest::SymName...; attributes...) =
    map(name -> S(name; attributes...), (a, b, rest...))

_as_sym(s::Sym) = s
_as_sym(e::Expression) = Sym(e)

_as_var(v::Symbolic) = v
_as_var(v::Symbol) = S(v)

"""
    Symbol(s::Sym) -> Symbol
    Symbol(e::Expression) -> Symbol

The name of a symbol, or of a variable expression, as a Julia `Symbol`, without its
namespace and ignoring any custom `print` notation: `Symbol(S(:x)) === :x`. Other
expressions throw an `ArgumentError`.
"""
function Base.Symbol(s::Sym)
    # The canonical form is `namespace::{attributes}::name`, and names contain no `::`.
    name = format(s, 2)
    i = findlast("::", name)
    Symbol(i === nothing ? name : name[(last(i) + 1):end])
end
function Base.Symbol(e::Expression)
    atom_type(e) === :var ||
        throw(ArgumentError("only variable expressions can be converted to Symbol"))
    Symbol(Sym(e))
end

"""
    @syms x y f [attribute=true...]

Define the Julia variables `x`, `y` and `f` as the symbols of the same name, for example
`@syms p q real=true`. See [`S`](@ref) for the attributes.
"""
macro syms(args...)
    names = filter(a -> a isa Symbol, args)
    options = [Expr(:kw, a.args[1], esc(a.args[2])) for a in args if Meta.isexpr(a, :(=), 2)]
    isempty(names) && throw(ArgumentError("@syms requires at least one name"))
    length(names) + length(options) == length(args) ||
        throw(ArgumentError("@syms expects names and attribute=value pairs"))
    definitions = [:($(esc(n)) = S($(String(n)); $(options...))) for n in names]
    result = length(names) == 1 ? esc(names[1]) : Expr(:tuple, esc.(names)...)
    Expr(:block, definitions..., result)
end

# Construction

"""
    E(x)
    Expression(x)

Convert to an expression. Strings are parsed in Symbolica syntax, as in `E("x^2 + sin(y)")`,
and a syntax error throws an `ErrorException`. Integers and rationals of any size are exact,
floats keep their precision, and `π` and `ℯ` become symbolic constants. A byte vector is
deserialized (see `Vector{UInt8}(e)`).

A Julia `Symbol` is the variable of that name, `E(:x) == S(:x)`, and a quoted Julia
expression is converted node by node, as in `E(:(x^2 + sin(π * y) / 3 + f(x, 1//3)))`; see
`Expression(::Expr)`.
"""
E(x) = Expression(x)

Expression(s::Symbol) = Expression(S(s))

"""
    Expression(ex::Expr)

Convert a quoted Julia expression, such as `:(x^2 + 2x*y + sin(π * z) + f(x, 1//3))`, to an
expression. Numbers are converted with `Expression`, interpolated symbolic values are kept,
`π`/`pi`, `ℯ` and `im` become the constants, and other names become symbols. Calls of `+`,
`-`, `*`, `/`, `//`, `^`, `inv`, `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs` and `conj`
are the Symbolica operations and functions, and calls of other names `f(args...)`, or of an
interpolated symbol `\$f(args...)`, are calls of the symbol `f`. Other operators (such as `<`
or `==`) and other syntax (such as blocks, assignments, keyword arguments or macros) throw an
`ArgumentError`.
"""
Expression(ex::Expr) = _from_julia(ex)

const _JULIA_CONSTANTS = (pi = π, π = π, ℯ = ℯ, im = im)
const _JULIA_UNARY = (inv = inv, sin = sin, cos = cos, tan = tan, exp = exp, log = log,
    sqrt = sqrt)
# Symbolica built-in functions without a Julia method on expressions.
const _SYMBOLICA_BUILTINS = (:abs, :conj)
const _JULIA_OPERATORS = (:+, :*, :-, :/, ://, :^)

_from_julia(x::Number) = Expression(x)
_from_julia(s::Symbol) =
    haskey(_JULIA_CONSTANTS, s) ? Expression(_JULIA_CONSTANTS[s]) : Expression(S(s))
_from_julia(x) = throw(ArgumentError(
    "cannot convert $(repr(x)) of type $(typeof(x)) in a Julia expression to an Expression"))

function _from_julia(ex::Expr)
    ex.head === :call || throw(ArgumentError(
        "cannot convert Julia syntax `$(ex.head)` to an Expression: $ex"))
    isempty(ex.args) && throw(ArgumentError("empty call expression cannot be converted to an Expression"))
    op, raw = ex.args[1], ex.args[2:end]
    op isa Union{Symbol, Sym} || throw(ArgumentError(
        "only calls of plain names can be converted to an Expression, got `$op` in $ex"))
    any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), raw) && throw(ArgumentError(
        "keyword and splatted arguments cannot be converted to an Expression: $ex"))
    args = map(_from_julia, raw)
    op isa Sym && return op(args...) # an interpolated symbol, `:($f(x))`
    n = length(args)
    if op === :+ && n >= 1
        return n == 1 ? args[1] : reduce(+, args)
    elseif op === :* && n >= 1
        return n == 1 ? args[1] : reduce(*, args)
    elseif op === :- && n in (1, 2)
        return n == 1 ? -args[1] : args[1] - args[2]
    elseif op in (:/, ://) && n == 2
        return args[1] / args[2]
    elseif op === :^ && n == 2
        return args[1]^args[2]
    elseif haskey(_JULIA_UNARY, op) && n == 1
        return _JULIA_UNARY[op](args[1])
    elseif op in _SYMBOLICA_BUILTINS && n == 1
        return Expression(String(op))(args[1])
    elseif op in _JULIA_OPERATORS || haskey(_JULIA_UNARY, op) || op in _SYMBOLICA_BUILTINS
        throw(ArgumentError("wrong number of arguments for `$op` in $ex"))
    elseif Base.isoperator(op)
        throw(ArgumentError("cannot convert the Julia operator `$op` to an Expression: $ex"))
    end
    S(op)(args...)
end

function Expression(s::AbstractString)
    s = String(s)
    @new_atom sym_atom_parse(s::Ptr{UInt8}, sizeof(s)::Csize_t)
end

"""
    parse(Expression, s::AbstractString) -> Expression
    tryparse(Expression, s::AbstractString) -> Union{Expression, Nothing}

Parse `s` in Symbolica syntax, like `Expression(s)`. `tryparse` returns `nothing` instead of
throwing on a syntax error.
"""
Base.parse(::Type{Expression}, s::AbstractString) = Expression(s)
function Base.tryparse(::Type{Expression}, s::AbstractString)
    try
        Expression(s)
    catch err
        err isa Union{ErrorException, ArgumentError} || rethrow()
        nothing
    end
end

function Expression(x::Integer)
    if typemin(Int64) <= x <= typemax(Int64)
        @new_atom sym_atom_from_i64(x::Int64)
    else
        from_ratio(x, 1)
    end
end
Expression(x::Rational) = from_ratio(numerator(x), denominator(x))

function from_ratio(n::Integer, d::Integer)
    n, d = string(n), string(d)
    @new_atom sym_atom_from_ratio(
        n::Ptr{UInt8}, sizeof(n)::Csize_t, d::Ptr{UInt8}, sizeof(d)::Csize_t)
end

Expression(x::Union{Float64, Float32, Float16}) = @new_atom sym_atom_from_f64(x::Float64)
function Expression(x::AbstractFloat)
    isfinite(x) || throw(ArgumentError("cannot convert $x to an expression"))
    s = string(x)
    @new_atom sym_atom_from_decimal(
        s::Ptr{UInt8}, sizeof(s)::Csize_t, precision(x)::UInt32)
end

Expression(x::Union{ComplexF64, ComplexF32, ComplexF16}) =
    @new_atom sym_atom_from_complex_f64(real(x)::Float64, imag(x)::Float64)
Expression(x::Complex) = Expression(real(x)) + Expression(imag(x)) * Expression("1i")

Expression(::Irrational{:π}) = Expression("pi")
Expression(::Irrational{:ℯ}) = Expression("exp(1)")
Expression(x::AbstractIrrational) = Expression(Float64(x))

(f::Sym)(args...) = f.expression(args...)
function (f::Expression)(args...)
    args = Expression[args...]
    @new_atom sym_atom_call(
        f::Ptr{CAtom}, args::Ptr{Ptr{CAtom}}, length(args)::Csize_t)
end

# Conversion to Julia numbers

"""
    to_number(e)

Convert a numeric expression to the narrowest of `BigInt`, `Rational{BigInt}`, `Float64` and
their `Complex` versions. Floats are rounded to double precision.
"""
function to_number(e::Symbolic)
    e = Expression(e)
    kind = Ref{Cint}(0)
    @capi sym_atom_number_kind(e::Ptr{CAtom}, kind::Ref{Cint})
    kind[] == 1 && return exact_part(e, 0)
    kind[] == 2 && return Complex(exact_part(e, 0), exact_part(e, 1))
    kind[] == 0 && throw(ArgumentError("$e is not a finite number"))
    value = Ref{ComplexF64}()
    @capi sym_atom_to_complex_f64(e::Ptr{CAtom}, value::Ref{ComplexF64})
    kind[] == 3 ? real(value[]) : value[]
end

function exact_part(e::Expression, part)
    num, den = Ref{Ptr{Cchar}}(C_NULL), Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_atom_to_ratio(
        e::Ptr{CAtom}, part::Cint, num::Ref{Ptr{Cchar}}, den::Ref{Ptr{Cchar}})
    num, den = parse(BigInt, take_string(num)), parse(BigInt, take_string(den))
    isone(den) ? num : num // den
end

"""
    Int(e), Int64(e), BigInt(e), Rational(e), Rational{T}(e), Float64(e), ComplexF64(e), ...
    convert(T, e)

Convert a numeric expression to the Julia number type `T`. Integer types require an exact
integer and real types a real number (`InexactError` otherwise); a non-numeric expression
throws an `ArgumentError`. Floats are rounded to double precision first. See
[`to_number`](@ref) for the narrowest exact type.
"""
_number_to(::Type{T}, e::Symbolic) where {T <: Number} = convert(T, to_number(e))::T

for T in (Base.BitInteger_types..., BigInt, Float16, Float32, Float64)
    @eval (::Type{$T})(e::Symbolic) = _number_to($T, e)
end
(::Type{Rational{T}})(e::Symbolic) where {T <: Integer} = _number_to(Rational{T}, e)
(::Type{Complex{T}})(e::Symbolic) where {T <: Real} = _number_to(Complex{T}, e)
Base.Rational(e::Symbolic) = Rational{BigInt}(e)
function Base.Complex(e::Symbolic)
    n = to_number(e)
    n isa Complex ? n : Complex(n)
end

const ConvertibleNumber = Union{Base.BitInteger, BigInt, Float16, Float32, Float64,
    Rational, Complex}
Base.convert(::Type{T}, e::Symbolic) where {T <: ConvertibleNumber} = T(e)

# AST / expression tree inspection (also used by the TermInterface extension)

const ATOM_TYPES = (:num, :var, :add, :mul, :pow, :fun)

"""
    atom_type(e) -> Symbol

Return the AST node kind of `e`: `:num`, `:var`, `:add`, `:mul`, `:pow`, or `:fun`.
"""
function atom_type(e::Symbolic)
    e = Expression(e)
    kind = Ref{Cint}(0)
    @capi sym_atom_type(e::Ptr{CAtom}, kind::Ref{Cint})
    ATOM_TYPES[kind[] + 1]
end

"""
    atom_nargs(e) -> Int

Return the number of direct child subexpressions of `e`.
"""
function atom_nargs(e::Symbolic)
    e = Expression(e)
    n = Ref{Csize_t}(0)
    @capi sym_atom_nargs(e::Ptr{CAtom}, n::Ref{Csize_t})
    Int(n[])
end

"""
    atom_arguments(e) -> Vector{Expression}

Return the direct child subexpressions of `e`.
"""
function atom_arguments(e::Symbolic)
    e = Expression(e)
    n = atom_nargs(e)
    args = Vector{Expression}(undef, n)
    for i in 1:n
        args[i] = @new_atom sym_atom_arg(e::Ptr{CAtom}, (i - 1)::Csize_t)
    end
    args
end

"""
    atom_head(e) -> Sym

Return the symbol of a variable or function-call expression.
"""
function atom_head(e::Symbolic)
    e = Expression(e)
    Sym(@new_atom sym_atom_head(e::Ptr{CAtom}))
end

# Equality, hashing and promotion

Base.promote_rule(::Type{<:Symbolic}, ::Type{<:PlainNumber}) = Expression
Base.promote_rule(::Type{Expression}, ::Type{Sym}) = Expression
Base.promote_rule(::Type{<:AbstractIrrational}, ::Type{<:Symbolic}) = Expression

function Base.:(==)(a::Expression, b::Expression)
    out = Ref{Cint}(0)
    @capi sym_atom_eq(a::Ptr{CAtom}, b::Ptr{CAtom}, out::Ref{Cint})
    out[] != 0
end
Base.:(==)(a::Sym, b::Sym) = a.expression == b.expression

Base.isequal(a::Symbolic, b::Symbolic) = a == b
Base.isequal(::Symbolic, ::Number) = false
Base.isequal(::Number, ::Symbolic) = false

function Base.hash(e::Expression, h::UInt)
    out = Ref{UInt64}(0)
    @capi sym_atom_hash(e::Ptr{CAtom}, out::Ref{UInt64})
    hash(out[], h)
end
Base.hash(s::Sym, h::UInt) = hash(s.expression, h)

Base.zero(::Type{<:Symbolic}) = Expression(0)
Base.one(::Type{<:Symbolic}) = Expression(1)
Base.zero(::Symbolic) = Expression(0)
Base.one(::Symbolic) = Expression(1)

# Arithmetic and functions

for (op, f) in ((:+, :sym_atom_add), (:-, :sym_atom_sub), (:*, :sym_atom_mul),
        (:/, :sym_atom_div), (:^, :sym_atom_pow))
    @eval Base.$op(a::Expression, b::Expression) =
        @new_atom $f(a::Ptr{CAtom}, b::Ptr{CAtom})
    @eval Base.$op(a::Sym, b::Sym) = $op(a.expression, b.expression)
end

# Base computes these by repeated multiplication or not at all.
Base.:^(a::Symbolic, b::Integer) = Expression(a)^Expression(b)
Base.:^(a::Symbolic, b::Rational) = Expression(a)^Expression(b)
Base.literal_pow(::typeof(^), a::Symbolic, ::Val{p}) where {p} = a^p
Base.inv(a::Symbolic) = Expression(1) / Expression(a)
Base.:+(a::Symbolic) = Expression(a)

for (f, c) in ((:-, :sym_atom_neg), (:sin, :sym_atom_sin), (:cos, :sym_atom_cos),
        (:tan, :sym_atom_tan), (:exp, :sym_atom_exp), (:log, :sym_atom_log),
        (:sqrt, :sym_atom_sqrt))
    @eval function Base.$f(e::Symbolic)
        e = Expression(e)
        @new_atom $c(e::Ptr{CAtom})
    end
end

# Printing

function format(e::Symbolic, format::Integer, max_terms::Integer = 0)
    e, out = Expression(e), Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_atom_to_string(
        e::Ptr{CAtom}, format::Cint, max_terms::Csize_t, out::Ref{Ptr{Cchar}})
    take_string(out)
end

# `text/latex`, `text/html` and the other formats are in render.jl and display.jl.
Base.show(io::IO, e::Symbolic) = print(io, format(e, 0))

"Number of bytes that the Rust library uses to store the expression."
function Base.sizeof(e::Expression)
    out = Ref{Csize_t}(0)
    @capi sym_atom_byte_size(e::Ptr{CAtom}, out::Ref{Csize_t})
    Int(out[])
end

# Binary serialization

"""
    Vector{UInt8}(e) -> Vector{UInt8}
    Expression(bytes::AbstractVector{UInt8}) -> Expression

Serialize an expression, including the definitions of the symbols it uses, to Symbolica's
compact binary format, and restore it, also in another session.
"""
(::Type{Vector{UInt8}})(e::Symbolic) = _serialize_bytes(e)
Expression(bytes::AbstractVector{UInt8}) = _deserialize_expression(bytes)

function _serialize_bytes(e::Symbolic)
    e = Expression(e)
    ptr = Ref{Ptr{UInt8}}(C_NULL)
    len = Ref{Csize_t}(0)
    @capi_long sym_atom_serialize(e::Ptr{CAtom}, ptr::Ref{Ptr{UInt8}}, len::Ref{Csize_t})
    p, n = ptr[], Int(len[])
    try
        buf = Vector{UInt8}(undef, n)
        n > 0 && unsafe_copyto!(pointer(buf), p, n)
        return buf
    finally
        ccall(ptr_sym_bytes_free[], Cvoid, (Ptr{UInt8}, Csize_t), p, Csize_t(n))
    end
end

function _deserialize_expression(bytes::AbstractVector{UInt8})
    buf = bytes isa DenseVector{UInt8} ? bytes : Vector{UInt8}(bytes)
    @new_atom sym_atom_deserialize(buf::Ptr{UInt8}, length(buf)::Csize_t) true
end

# Algebra

for (f, c, doc) in (
        (:expand, :sym_atom_expand, "Expand products and integer powers."),
        (:factor, :sym_atom_factor, "Factor over the rational numbers."),
        (:together, :sym_atom_together, "Write over a common denominator."),
        (:cancel, :sym_atom_cancel, "Cancel common factors of numerators and denominators."))
    @eval begin
        @doc $"    $f(e)\n\n$doc" function $f(e::Symbolic)
            e = Expression(e)
            @new_atom $c(e::Ptr{CAtom}) true
        end
    end
end

for (f, c, doc) in (
        (:expand, :sym_atom_expand_in, "Expand only in the variable or function `var`."),
        (:derivative, :sym_atom_derivative, "Derivative with respect to `var`."),
        (:collect_terms, :sym_atom_collect,
            "Expand and collect the powers of the variable or function `var`."),
        (:collect_symbol, :sym_atom_collect_symbol,
            "Collect all occurrences of the symbol `var`. If it is a function name, calls " *
            "with any arguments are collected."),
        (:apart, :sym_atom_apart, "Partial fraction decomposition in `var`."))
    @eval begin
        @doc $"    $f(e, var)\n\n$doc `var` can also be a Julia `Symbol`, such as `:x`." function $f(
                e::Symbolic, var::VarLike)
            e, var = Expression(e), Expression(_as_var(var))
            @new_atom $c(e::Ptr{CAtom}, var::Ptr{CAtom}) true
        end
    end
end

"""
    coefficient(e, var, power = 1)

Coefficient of `var^power` after expansion in `var`.
"""
function coefficient(e::Symbolic, var::VarLike, power::Integer = 1)
    e, var = Expression(e), Expression(_as_var(var))
    @new_atom sym_atom_coefficient(e::Ptr{CAtom}, var::Ptr{CAtom}, power::Int64) true
end

# Pattern matching

"""
    replace(e, pattern => rhs, ...; repeat = false)
    replace(e, rules::AbstractVector{<:Pair}; repeat = false)

Replace all matches of the patterns in `e` and its subexpressions, where the first matching rule
applies. Wildcards, which are symbols ending in underscores, can be used in `rhs`.

With `repeat = true`, replace until nothing matches. This can be interrupted, as it does not
terminate for rules such as `x => x + 1`.
"""
Base.replace(e::Symbolic, rule::Pair, rules::Pair...; repeat::Bool = false) =
    replace_all(e, (rule, rules...), repeat)
Base.replace(e::Symbolic, rules::AbstractVector{<:Pair}; repeat::Bool = false) =
    replace_all(e, rules, repeat)

function replace_all(e::Symbolic, rules, repeat::Bool)
    e = Expression(e)
    patterns, rhs = Expression[first(r) for r in rules], Expression[last(r) for r in rules]
    changed = Ref{Cint}(0)
    while true
        e = @new_atom sym_atom_replace(e::Ptr{CAtom}, patterns::Ptr{Ptr{CAtom}},
            rhs::Ptr{Ptr{CAtom}}, length(rhs)::Csize_t, changed::Ref{Cint}) true
        repeat && changed[] != 0 || return e
    end
end

mutable struct Matches
    @atomic ptr::Ptr{CMatches}
    Matches(ptr) = finalizer(release!, new(ptr))
end
free_function(::Type{Matches}) = ptr_sym_matches_free[]
Base.deepcopy_internal(x::Matches, ::IdDict) = x
Base.cconvert(::Type{Ptr{CMatches}}, m::Matches) = m
Base.unsafe_convert(::Type{Ptr{CMatches}}, m::Matches) = handle(m)

"""
    matches(e, pattern) -> Vector{Dict{String, Expression}}

All matches of `pattern` in `e` and its subexpressions, as maps from the names of the wildcards
to their values.
"""
function matches(e::Symbolic, pattern::Number)
    e, pattern, out = Expression(e), Expression(pattern), Ref{Ptr{CMatches}}(C_NULL)
    @capi_long sym_atom_matches(
        e::Ptr{CAtom}, pattern::Ptr{CAtom}, out::Ref{Ptr{CMatches}})
    found, n = Matches(out[]), Ref{Csize_t}(0)
    @capi sym_matches_len(found::Ptr{CMatches}, n::Ref{Csize_t})
    result = map(1:Int(n[])) do i
        @capi sym_matches_bindings(found::Ptr{CMatches}, (i - 1)::Csize_t, n::Ref{Csize_t})
        Dict{String, Expression}(binding(found, i - 1, j - 1) for j in 1:Int(n[]))
    end
    finalize(found)
    result
end

function binding(m::Matches, i, j)
    name, value = Ref{Ptr{Cchar}}(C_NULL), Ref{Ptr{CAtom}}(C_NULL)
    @capi sym_matches_get(m::Ptr{CMatches}, i::Csize_t, j::Csize_t,
        name::Ref{Ptr{Cchar}}, value::Ref{Ptr{CAtom}})
    take_string(name) => wrap_atom(value[])
end

# Evaluation at a single point

"""
    evaluate(e, values::AbstractDict)
    evaluate(e, var => value, ...)
    evaluate(T, e, values)

Evaluate numerically in double precision, where `values` maps variables and functions to
numbers; a key can also be a Julia `Symbol`, as in `evaluate(e, :x => 2.0, :y => 3.0)`. The
result is a `ComplexF64` if any value is complex and a `Float64` otherwise. Pass
`T = ComplexF64` to evaluate over the complex numbers also for real values, as in
`evaluate(ComplexF64, sqrt(x), x => -1.0)`.

Use an [`Evaluator`](@ref) to evaluate at many points.
"""
_evaluation_key(k::Symbol) = Expression(S(k))
_evaluation_key(k) = convert(Expression, k)

function _eval_pairs_dict(value::Pair, values::Pair...)
    d = Dict{Expression, Any}()
    d[_evaluation_key(first(value))] = last(value)
    for p in values
        d[_evaluation_key(first(p))] = last(p)
    end
    d
end

evaluate(e::Symbolic, values::AbstractDict) =
    all(v -> v isa Real, Base.values(values)) ? evaluate(Float64, e, values) :
    evaluate(ComplexF64, e, values)
evaluate(e::Symbolic, value::Pair, values::Pair...) =
    evaluate(e, _eval_pairs_dict(value, values...))
evaluate(::Type{T}, e::Symbolic, value::Pair, values::Pair...) where {
    T <: Union{Float64, ComplexF64}} = evaluate(T, e, _eval_pairs_dict(value, values...))

function evaluate(::Type{T}, e::Symbolic,
        values::AbstractDict) where {T <: Union{Float64, ComplexF64}}
    e = Expression(e)
    keys = Expression[]
    numbers = T[]
    sizehint!(keys, length(values))
    sizehint!(numbers, length(values))
    seen = Dict{Expression, Int}()
    for (k_raw, v_raw) in values
        k = _evaluation_key(k_raw)
        v = convert(T, v_raw)
        if haskey(seen, k)
            throw(ArgumentError(
                "duplicate evaluation key `$k` in dictionary (e.g. mixing Symbol and Sym keys)"))
        end
        seen[k] = length(keys) + 1
        push!(keys, k)
        push!(numbers, v)
    end
    n = length(keys)
    out = Ref{T}()
    if T === Float64
        @capi_long sym_atom_evaluate(e::Ptr{CAtom}, keys::Ptr{Ptr{CAtom}},
            numbers::Ptr{T}, n::Csize_t, out::Ref{T})
    else
        @capi_long sym_atom_evaluate_complex(e::Ptr{CAtom}, keys::Ptr{Ptr{CAtom}},
            numbers::Ptr{T}, n::Csize_t, out::Ref{T})
    end
    out[]
end

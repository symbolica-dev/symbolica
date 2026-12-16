# Symbols and expressions.

"""
    Expression <: Number

An immutable symbolic expression. See [`E`](@ref) for its construction.

`==` tests structural equality of normalized expressions and promotes numbers, so that
`E("x+1") - x == 1`, but exact and floating-point numbers differ: `E(2) != 2.0`. Use `iszero(expand(a - b))` to compare up to expansion. `isequal` and hence
dictionary keys never identify an expression with a plain number.
"""
mutable struct Expression <: Number
    @atomic ptr::Ptr{CAtom}

    global wrap_atom(ptr::Ptr{CAtom}) = finalizer(release!, new(ptr))
end

free_function(::Type{Expression}) = ptr_sym_atom_free[]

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

Expression(s::Sym) = s.expression
Expression(e::Expression) = e

"""
    S(name; symmetric, antisymmetric, cyclesymmetric, linear, real, integer, positive, scalar)

Get or define the symbol `name`. Names without a namespace are put in the namespace `julia`.
Names that end in one, two or three underscores are wildcards in patterns, which match one,
one or more, and zero or more arguments.

Attributes are fixed when a symbol is first defined. Omitting all of them returns an existing
symbol as it is, whereas different ones throw.

    S(names...; attributes...)

Return a tuple of symbols.
"""
function S(name::AbstractString; symmetric::Bool = false, antisymmetric::Bool = false,
        cyclesymmetric::Bool = false, linear::Bool = false, real::Bool = false,
        integer::Bool = false, positive::Bool = false, scalar::Bool = false)
    # The order is part of the ABI.
    flags = (symmetric, antisymmetric, cyclesymmetric, linear, real, integer, positive, scalar)
    attributes = sum(UInt32(flag) << (i - 1) for (i, flag) in enumerate(flags))
    name = String(name)
    Sym(@new_atom sym_symbol(name::Ptr{UInt8}, sizeof(name)::Csize_t, attributes::UInt32))
end
S(a::AbstractString, b::AbstractString, rest::AbstractString...; attributes...) =
    map(name -> S(name; attributes...), (a, b, rest...))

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
floats keep their precision, and `π` and `ℯ` become symbolic constants.
"""
E(x) = Expression(x)

function Expression(s::AbstractString)
    s = String(s)
    @new_atom sym_atom_parse(s::Ptr{UInt8}, sizeof(s)::Csize_t)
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

for T in (Int64, BigInt, Rational{BigInt}, Float64, ComplexF64)
    @eval (::Type{$T})(e::Symbolic) = convert($T, to_number(e))
end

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

Base.Rational(e::Symbolic) = Rational{BigInt}(e)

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

Base.show(io::IO, e::Symbolic) = print(io, format(e, 0))
# Interactive display is limited to 100 terms.
Base.show(io::IO, ::MIME"text/plain", e::Symbolic) =
    print(io, format(e, 0, get(io, :limit, false) ? 100 : 0))
Base.show(io::IO, ::MIME"text/latex", e::Symbolic) = print(io, "\$\$", to_latex(e), "\$\$")

"LaTeX source of an expression, without math delimiters."
to_latex(e::Symbolic) = format(e, 1)

"""
A complete, machine-readable form of an expression that includes namespaces. `E` parses it
back to an equal expression, also in another session.
"""
to_canonical_string(e::Symbolic) = format(e, 2)

"Number of bytes that the Rust library uses to store the expression."
function Base.sizeof(e::Expression)
    out = Ref{Csize_t}(0)
    @capi sym_atom_byte_size(e::Ptr{CAtom}, out::Ref{Csize_t})
    Int(out[])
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
        @doc $"    $f(e, var)\n\n$doc" function $f(e::Symbolic, var::Symbolic)
            e, var = Expression(e), Expression(var)
            @new_atom $c(e::Ptr{CAtom}, var::Ptr{CAtom}) true
        end
    end
end

"""
    coefficient(e, var, power = 1)

Coefficient of `var^power` after expansion in `var`.
"""
function coefficient(e::Symbolic, var::Symbolic, power::Integer = 1)
    e, var = Expression(e), Expression(var)
    @new_atom sym_atom_coefficient(e::Ptr{CAtom}, var::Ptr{CAtom}, power::Int64) true
end

"""
    series(e, var, point, depth; absolute = true)

Expand in `var` around `point` up to and including the power `depth`, dropping the remainder.
With `absolute = false`, `depth` instead is the number of orders that are kept, starting at the lowest
power that is encountered during the expansion.
"""
function series(e::Symbolic, var::Symbolic, point::Number, depth::Union{Integer, Rational};
        absolute::Bool = true)
    e, var, point = Expression(e), Expression(var), Expression(point)
    @new_atom sym_atom_series(e::Ptr{CAtom}, var::Ptr{CAtom}, point::Ptr{CAtom},
        numerator(depth)::Int64, denominator(depth)::Int64, (!absolute)::Cint) true
end

"""
    solve_linear_system(equations, vars) -> Vector{Expression}

Solve the linear system `equations .== 0` and return the values of `vars`. Other symbols are
parameters, for which the result holds generically. Throws if the system is nonlinear,
inconsistent or underdetermined.
"""
function solve_linear_system(equations::AbstractVector, vars::AbstractVector)
    equations, vars = Expression[equations...], Expression[vars...]
    out = fill(Ptr{CAtom}(C_NULL), length(vars))
    @capi_long sym_solve_linear_system(equations::Ptr{Ptr{CAtom}}, length(equations)::Csize_t,
        vars::Ptr{Ptr{CAtom}}, length(vars)::Csize_t, out::Ptr{Ptr{CAtom}})
    result = Vector{Expression}(undef, length(out))
    i = 1
    try
        while i <= length(out)
            ptr = out[i]
            out[i] = C_NULL
            result[i] = wrap_atom(ptr)
            i += 1
        end
    catch
        for j in i:length(out)
            ptr = out[j]
            ptr == C_NULL || ccall(ptr_sym_atom_free[], Cvoid, (Ptr{Cvoid},), ptr)
        end
        rethrow()
    end
    result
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

Evaluate numerically in double precision, where `values` maps variables and functions to
numbers. The result is a `ComplexF64` if any value is complex and a `Float64` otherwise. Use
[`evaluate_complex`](@ref) if the result is complex for real values.

Use an [`Evaluator`](@ref) to evaluate at many points.
"""
evaluate(e::Symbolic, values::AbstractDict) =
    all(v -> v isa Real, Base.values(values)) ? evaluate_as(Float64, e, values) :
    evaluate_complex(e, values)

"""
    evaluate_complex(e, values::AbstractDict) -> ComplexF64

Evaluate numerically over the complex numbers.
"""
evaluate_complex(e::Symbolic, values::AbstractDict) = evaluate_as(ComplexF64, e, values)

function evaluate_as(::Type{T}, e::Symbolic, values::AbstractDict) where {T}
    e, n = Expression(e), length(values)
    keys = Expression[k for k in Base.keys(values)]
    numbers = T[v for v in Base.values(values)]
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

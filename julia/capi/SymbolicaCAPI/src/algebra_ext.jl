# Extended algebraic domains: rational polynomials, Laurent/Puiseux series, exact symbolic
# matrices, and exact solving. The prime field `FiniteField{P}` and `Polynomial{D, C}` are in
# polynomial.jl.

# Opaque C types for the handles defined in this file.
struct CRatPoly end
struct CFFRatPoly end
struct CSeries end
struct CMatrix end
struct CFFMatrix end
struct CSolutionSet end

# ============================================================================================
# 1. Rational polynomials RationalPolynomial{D, C} over Z (`CRatPoly`) and GF(P) (`CFFRatPoly`)
# ============================================================================================

"""
    RationalPolynomial{D, C} <: AbstractSymRatPoly{D}

An immutable multivariate rational function `num / den`, reduced to lowest terms, over the
coefficient domain `D`. `C` is the opaque handle type of the backend.

- `RationalPolynomial(e; vars = nothing)` or `RationalPolynomial{IntegerDomain}(e)`: integer
  coefficients, a `RationalPolynomial{IntegerDomain, CRatPoly}`. `RationalPolynomial{RationalDomain}`
  is the same, as rational functions over the rationals normalize to integer coefficients.
- `RationalPolynomial(e, p)`, `RationalPolynomial(e, GF(p))` or `RationalPolynomial{GF(p)}(e)`:
  coefficients in the prime field `GF(p)`, a [`FiniteFieldRationalPolynomial{P}`](@ref).

`e` can be a number, an expression or a [`Polynomial`](@ref). `Expression(r)` converts back,
`numerator(r)` and `denominator(r)` are [`Polynomial`](@ref)s, and `Polynomial(r)` requires a
denominator of 1.
"""
mutable struct RationalPolynomial{D, C} <: AbstractSymRatPoly{D}
    @atomic ptr::Ptr{C}

    global wrap_ratpoly(ptr::Ptr{CRatPoly}) =
        finalizer(release!, new{IntegerDomain, CRatPoly}(ptr))
    global wrap_ffratpoly(ptr::Ptr{CFFRatPoly}, p::UInt64) =
        finalizer(release!, new{FiniteField{p}, CFFRatPoly}(ptr))
end

"""
    FiniteFieldRationalPolynomial{P} = RationalPolynomial{FiniteField{P}, CFFRatPoly}

A multivariate rational function over the prime field `GF(P)`, where `P::UInt64` is an odd
prime.
"""
const FiniteFieldRationalPolynomial{P} = RationalPolynomial{FiniteField{P}, CFFRatPoly}

# The rational functions with integer coefficients, which are also the entries of a
# `SymMatrix{RationalPolynomial}`.
const IntegerRationalPolynomial = RationalPolynomial{IntegerDomain, CRatPoly}

free_function(::Type{<:RationalPolynomial{<:Any, CRatPoly}}) = ptr_sym_ratpoly_free[]
free_function(::Type{<:RationalPolynomial{<:Any, CFFRatPoly}}) = ptr_sym_ffratpoly_free[]
Base.deepcopy_internal(x::RationalPolynomial, ::IdDict) = x
Base.cconvert(::Type{Ptr{CRatPoly}}, p::RationalPolynomial{<:Any, CRatPoly}) = p
Base.unsafe_convert(::Type{Ptr{CRatPoly}}, p::RationalPolynomial{<:Any, CRatPoly}) = handle(p)
Base.cconvert(::Type{Ptr{CFFRatPoly}}, p::RationalPolynomial{<:Any, CFFRatPoly}) = p
Base.unsafe_convert(::Type{Ptr{CFFRatPoly}}, p::RationalPolynomial{<:Any, CFFRatPoly}) =
    handle(p)
Base.cconvert(::Type{Ptr{Ptr{CRatPoly}}}, v::Vector{IntegerRationalPolynomial}) =
    HandleArray{IntegerRationalPolynomial, CRatPoly}(v, map(handle, v))
Base.unsafe_convert(::Type{Ptr{Ptr{CRatPoly}}}, v::HandleArray{<:Any, CRatPoly}) =
    pointer(v.ptrs)

macro new_ratpoly(call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CRatPoly}}))
    esc(quote
        $out = Ref{Ptr{CRatPoly}}(C_NULL)
        @capi_long $call
        wrap_ratpoly($out[])
    end)
end

macro new_ffratpoly(p, call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CFFRatPoly}}))
    esc(quote
        $out = Ref{Ptr{CFFRatPoly}}(C_NULL)
        @capi_long $call
        wrap_ffratpoly($out[], $p)
    end)
end

# Construction

const RatPolyInput = Union{Number, Polynomial}

function RationalPolynomial(e::Union{Number, Polynomial{RationalDomain, CPoly}}; vars = nothing)
    e, vars = Expression(e), _var_list(vars)
    @new_ratpoly sym_ratpoly_from_atom(
        e::Ptr{CAtom}, vars::Ptr{Ptr{CAtom}}, length(vars)::Csize_t)
end
function RationalPolynomial(e::RatPolyInput, prime::Integer; vars = nothing)
    e, vars = Expression(e), _var_list(vars)
    p = _check_odd_modulus(to_prime_u64(prime))
    @new_ffratpoly p sym_ffratpoly_from_atom(
        e::Ptr{CAtom}, p::UInt64, vars::Ptr{Ptr{CAtom}}, length(vars)::Csize_t)
end
RationalPolynomial(e::RatPolyInput, ::Type{FiniteField{P}}; vars = nothing) where {P} =
    RationalPolynomial(e, to_prime_u64(P); vars)
RationalPolynomial(e::RatPolyInput, ::Type{<:Union{IntegerDomain, RationalDomain}};
    vars = nothing) = RationalPolynomial(Expression(e); vars)
RationalPolynomial(p::FiniteFieldPolynomial{P}; vars = nothing) where {P} =
    RationalPolynomial(p, P; vars)

# A rational polynomial converts to itself, also through a type that contains it.
(::Type{T})(r::T) where {T <: AbstractSymRatPoly} = r

for T in (:(RationalPolynomial{IntegerDomain}), :(RationalPolynomial{RationalDomain}),
        :(RationalPolynomial{IntegerDomain, CRatPoly}))
    @eval (::Type{$T})(e::RatPolyInput; vars = nothing) = RationalPolynomial(Expression(e); vars)
end
(::Type{RationalPolynomial{FiniteField{P}}})(e::RatPolyInput; vars = nothing) where {P} =
    RationalPolynomial(e, FiniteField{P}; vars)
(::Type{RationalPolynomial{FiniteField{P}, CFFRatPoly}})(e::RatPolyInput;
    vars = nothing) where {P} = RationalPolynomial(e, FiniteField{P}; vars)
# A constant rational function over GF(P).
(::Type{RationalPolynomial{FiniteField{P}}})(x::FiniteField{P}; vars = nothing) where {P} =
    RationalPolynomial(Expression(x.val), FiniteField{P}; vars)
(::Type{RationalPolynomial{FiniteField{P}, CFFRatPoly}})(x::FiniteField{P};
    vars = nothing) where {P} = RationalPolynomial(Expression(x.val), FiniteField{P}; vars)

(::Type{AbstractSymRatPoly{D}})(e::RatPolyInput; vars = nothing) where {D} =
    RationalPolynomial{D}(e; vars)

"""
    Polynomial(r::RationalPolynomial) -> Polynomial

The numerator of `r`, which must have the denominator 1 (`InexactError` otherwise).
"""
function Polynomial(r::RationalPolynomial)
    isone(denominator(r)) || throw(InexactError(:Polynomial, Polynomial, r))
    numerator(r)
end

Base.convert(::Type{RationalPolynomial}, x::RatPolyInput) = RationalPolynomial(x)
Base.convert(::Type{RationalPolynomial{D}}, x::RatPolyInput) where {D} =
    RationalPolynomial{D}(x)
Base.convert(::Type{RationalPolynomial{D, C}}, x::RatPolyInput) where {D, C} =
    RationalPolynomial{D, C}(x)
Base.convert(::Type{Polynomial}, r::RationalPolynomial) = Polynomial(r)
Base.convert(::Type{Expression}, r::RationalPolynomial) = Expression(r)

# There are no values of type `RationalPolynomial{RationalDomain}`: the constructor is a domain
# hint that returns the canonical `RationalPolynomial{IntegerDomain, CRatPoly}`, so converting
# to that type, or its `zero` and `one`, would return a value that is not of the type.
const _CANONICAL_RATPOLY = "RationalPolynomial(e), a RationalPolynomial{IntegerDomain, CRatPoly},"
Base.convert(::Type{RationalPolynomial{RationalDomain}}, ::RatPolyInput) =
    _no_values(RationalPolynomial{RationalDomain}, _CANONICAL_RATPOLY)
Base.convert(::Type{RationalPolynomial{RationalDomain, C}}, ::RatPolyInput) where {C} =
    _no_values(RationalPolynomial{RationalDomain, C}, _CANONICAL_RATPOLY)
Base.zero(::Type{<:RationalPolynomial{RationalDomain}}) =
    _no_values(RationalPolynomial{RationalDomain}, _CANONICAL_RATPOLY)
Base.one(::Type{<:RationalPolynomial{RationalDomain}}) =
    _no_values(RationalPolynomial{RationalDomain}, _CANONICAL_RATPOLY)

# Promotion with scalars, e.g. `promote(r, 1)` and `[r, 1]`.
Base.promote_rule(::Type{IntegerRationalPolynomial}, ::Type{<:Union{Integer, Rational}}) =
    IntegerRationalPolynomial
Base.promote_rule(::Type{FiniteFieldRationalPolynomial{P}}, ::Type{FiniteField{P}}) where {P} =
    FiniteFieldRationalPolynomial{P}
Base.promote_rule(::Type{FiniteFieldRationalPolynomial{P}}, ::Type{<:Integer}) where {P} =
    FiniteFieldRationalPolynomial{P}

Expression(p::RationalPolynomial{<:Any, CRatPoly}) =
    @new_atom sym_ratpoly_to_atom(p::Ptr{CRatPoly}) true
Expression(p::RationalPolynomial{<:Any, CFFRatPoly}) =
    @new_atom sym_ffratpoly_to_atom(p::Ptr{CFFRatPoly}) true

prime(::RationalPolynomial{FiniteField{P}}) where {P} = to_prime_u64(P)
prime(::Type{<:RationalPolynomial{FiniteField{P}}}) where {P} = to_prime_u64(P)

# Printing

function format(p::RationalPolynomial{<:Any, CRatPoly}, latex::Bool)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_ratpoly_to_string(p::Ptr{CRatPoly}, latex::Cint, out::Ref{Ptr{Cchar}})
    take_string(out)
end
function format(p::RationalPolynomial{<:Any, CFFRatPoly}, latex::Bool)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_ffratpoly_to_string(p::Ptr{CFFRatPoly}, latex::Cint, out::Ref{Ptr{Cchar}})
    take_string(out)
end
Base.show(io::IO, p::RationalPolynomial) = print(io, format(p, false))

# Equality and hashing

function Base.:(==)(a::IntegerRationalPolynomial, b::IntegerRationalPolynomial)
    out = Ref{Cint}(0)
    @capi sym_ratpoly_eq(a::Ptr{CRatPoly}, b::Ptr{CRatPoly}, out::Ref{Cint})
    out[] != 0
end
function Base.:(==)(
        a::FiniteFieldRationalPolynomial{P}, b::FiniteFieldRationalPolynomial{P}) where {P}
    out = Ref{Cint}(0)
    @capi sym_ffratpoly_eq(a::Ptr{CFFRatPoly}, b::Ptr{CFFRatPoly}, out::Ref{Cint})
    out[] != 0
end
Base.:(==)(::RationalPolynomial, ::RationalPolynomial) = false
Base.hash(p::RationalPolynomial{D}, h::UInt) where {D} =
    hash(Expression(p), hash((:SymbolicaRatPoly, D), h))

# The domain of `zero(RationalPolynomial)` is the integers.
Base.zero(::Type{RationalPolynomial}) = RationalPolynomial(0)
Base.one(::Type{RationalPolynomial}) = RationalPolynomial(1)
Base.zero(::Type{<:RationalPolynomial{D}}) where {D} = RationalPolynomial{D}(0)
Base.one(::Type{<:RationalPolynomial{D}}) where {D} = RationalPolynomial{D}(1)
Base.zero(p::RationalPolynomial) = zero(typeof(p))
Base.one(p::RationalPolynomial) = one(typeof(p))
Base.broadcastable(p::RationalPolynomial) = Ref(p)

# Arithmetic

for (op, f, ff) in ((:+, :sym_ratpoly_add, :sym_ffratpoly_add),
        (:-, :sym_ratpoly_sub, :sym_ffratpoly_sub), (:*, :sym_ratpoly_mul, :sym_ffratpoly_mul),
        (:/, :sym_ratpoly_div, :sym_ffratpoly_div))
    @eval begin
        Base.$op(a::IntegerRationalPolynomial, b::IntegerRationalPolynomial) =
            @new_ratpoly $f(a::Ptr{CRatPoly}, b::Ptr{CRatPoly})
        Base.$op(a::FiniteFieldRationalPolynomial{P},
            b::FiniteFieldRationalPolynomial{P}) where {P} =
            @new_ffratpoly P $ff(a::Ptr{CFFRatPoly}, b::Ptr{CFFRatPoly})
        Base.$op(a::RationalPolynomial, b::RationalPolynomial) = throw(ArgumentError(
            "cannot combine rational polynomials over $(coeff_domain(a)) and $(coeff_domain(b))"))
        Base.$op(a::RationalPolynomial{D}, b::Union{Integer, Rational}) where {D} =
            $op(a, RationalPolynomial{D}(b))
        Base.$op(a::Union{Integer, Rational}, b::RationalPolynomial{D}) where {D} =
            $op(RationalPolynomial{D}(a), b)
    end
end
for op in (:+, :-, :*, :/)
    @eval begin
        Base.$op(a::FiniteFieldRationalPolynomial{P}, b::FiniteField{P}) where {P} =
            $op(a, FiniteFieldRationalPolynomial{P}(b))
        Base.$op(a::FiniteField{P}, b::FiniteFieldRationalPolynomial{P}) where {P} =
            $op(FiniteFieldRationalPolynomial{P}(a), b)
    end
end
Base.:-(p::IntegerRationalPolynomial) = @new_ratpoly sym_ratpoly_neg(p::Ptr{CRatPoly})
Base.:-(p::FiniteFieldRationalPolynomial{P}) where {P} =
    @new_ffratpoly P sym_ffratpoly_neg(p::Ptr{CFFRatPoly})

function _check_ratpoly_power(n::Integer)
    typemin(Int32) <= n <= typemax(Int32) ||
        throw(DomainError(n, "the power of a rational polynomial must fit in Int32"))
    Int32(n)
end
function Base.:^(p::IntegerRationalPolynomial, n::Integer)
    n = _check_ratpoly_power(n)
    @new_ratpoly sym_ratpoly_pow(p::Ptr{CRatPoly}, n::Int32)
end
function Base.:^(p::FiniteFieldRationalPolynomial{P}, n::Integer) where {P}
    n = _check_ratpoly_power(n)
    @new_ffratpoly P sym_ffratpoly_pow(p::Ptr{CFFRatPoly}, n::Int32)
end
Base.literal_pow(::typeof(^), p::RationalPolynomial, ::Val{n}) where {n} = p^n
Base.inv(p::RationalPolynomial) = p^-1

Base.numerator(p::IntegerRationalPolynomial) =
    @new_poly sym_ratpoly_numerator(p::Ptr{CRatPoly})
Base.denominator(p::IntegerRationalPolynomial) =
    @new_poly sym_ratpoly_denominator(p::Ptr{CRatPoly})
Base.numerator(p::FiniteFieldRationalPolynomial{P}) where {P} =
    @new_ffpoly P sym_ffratpoly_numerator(p::Ptr{CFFRatPoly})
Base.denominator(p::FiniteFieldRationalPolynomial{P}) where {P} =
    @new_ffpoly P sym_ffratpoly_denominator(p::Ptr{CFFRatPoly})

# ============================================================================================
# 2. First-class Laurent / Taylor / Puiseux series
# ============================================================================================

"""
    Series(e, var, point, depth; absolute = true) -> Series
    series(e, var, point, depth; absolute = true) -> Series

Expand `e` in `var` around `point` into a series that tracks its truncation order
`O((var - point)^N)` through arithmetic, composition with `sin`, `cos`, `exp` and `log`,
[`derivative`](@ref) and [`integrate`](@ref). With `absolute = true`, `depth` is the highest
power that is kept; with `absolute = false`, it is the number of orders kept, starting at the
lowest power that is encountered during the expansion.

`Expression(s)` drops the `O(...)` remainder, `s[k]` is the coefficient of
`(var - point)^k`, and [`absolute_order`](@ref) and [`relative_order`](@ref) give the
truncation order.
"""
mutable struct Series{D}
    @atomic ptr::Ptr{CSeries}

    global wrap_series(ptr::Ptr{CSeries}) = finalizer(release!, new{AtomDomain}(ptr))
end

coeff_domain(::Series{D}) where {D} = D
coeff_domain(::Type{<:Series{D}}) where {D} = D

free_function(::Type{<:Series}) = ptr_sym_series_free[]
Base.deepcopy_internal(x::Series, ::IdDict) = x
Base.cconvert(::Type{Ptr{CSeries}}, s::Series) = s
Base.unsafe_convert(::Type{Ptr{CSeries}}, s::Series) = handle(s)

macro new_series(call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CSeries}}))
    esc(quote
        $out = Ref{Ptr{CSeries}}(C_NULL)
        @capi_long $call
        wrap_series($out[])
    end)
end

function Series(e::Number, var::VarLike, point::Number, depth::Union{Integer, Rational};
        absolute::Bool = true)
    e, var, point = Expression(e), Expression(_as_var(var)), Expression(point)
    @new_series sym_series_from_atom(e::Ptr{CAtom}, var::Ptr{CAtom}, point::Ptr{CAtom},
        Int64(numerator(depth))::Int64, Int64(denominator(depth))::Int64, (!absolute)::Cint)
end
Series(s::Series) = s
series(e::Number, var::VarLike, point::Number, depth::Union{Integer, Rational};
    absolute::Bool = true) = Series(e, var, point, depth; absolute)

"Convert a series to an expression, dropping the `O(...)` remainder."
Expression(s::Series) = @new_atom sym_series_to_atom(s::Ptr{CSeries}) true
Base.convert(::Type{Expression}, s::Series) = Expression(s)

function format(s::Series, latex::Bool)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_series_to_string(s::Ptr{CSeries}, latex::Cint, out::Ref{Ptr{Cchar}})
    take_string(out)
end
Base.show(io::IO, s::Series) = print(io, format(s, false))

function Base.:(==)(a::Series, b::Series)
    out = Ref{Cint}(0)
    @capi sym_series_eq(a::Ptr{CSeries}, b::Ptr{CSeries}, out::Ref{Cint})
    out[] != 0
end
Base.hash(s::Series, h::UInt) =
    hash((Expression(s), absolute_order(s)), hash(:SymbolicaSeries, h))
Base.broadcastable(s::Series) = Ref(s)

for (op, f) in ((:+, :sym_series_add), (:-, :sym_series_sub),
        (:*, :sym_series_mul), (:/, :sym_series_div), (:^, :sym_series_pow))
    @eval Base.$op(a::Series, b::Series) = @new_series $f(a::Ptr{CSeries}, b::Ptr{CSeries})
end
Base.:-(s::Series) = @new_series sym_series_neg(s::Ptr{CSeries})
Base.:^(s::Series, exp::Union{Integer, Rational}) = @new_series sym_series_rpow(
    s::Ptr{CSeries}, Int64(numerator(exp))::Int64, Int64(denominator(exp))::Int64)
Base.literal_pow(::typeof(^), s::Series, ::Val{p}) where {p} = s^p
Base.inv(s::Series) = s^-1

for (f, c) in ((:sin, :sym_series_sin), (:cos, :sym_series_cos),
        (:exp, :sym_series_exp), (:log, :sym_series_log))
    @eval Base.$f(s::Series) = @new_series $c(s::Ptr{CSeries})
end

"Differentiate a [`Series`](@ref) term-by-term with respect to its expansion variable."
derivative(s::Series) = @new_series sym_series_derivative(s::Ptr{CSeries})

"Integrate a [`Series`](@ref) term-by-term with zero integration constant."
integrate(s::Series) = @new_series sym_series_integrate(s::Ptr{CSeries})

"""
    coefficient(s::Series, exp) -> Expression
    s[exp]

Coefficient of `(var - point)^exp` in `s`. Throws if `exp` is at or above `absolute_order(s)`.
"""
function coefficient(s::Series, exp::Union{Integer, Rational})
    @new_atom sym_series_coefficient(
        s::Ptr{CSeries}, Int64(numerator(exp))::Int64, Int64(denominator(exp))::Int64)
end
Base.getindex(s::Series, exp::Union{Integer, Rational}) = coefficient(s, exp)

"Relative truncation order of `s` (distance from lowest term to `O(...)`)."
function relative_order(s::Series)
    num, den = Ref{Int64}(0), Ref{Int64}(1)
    @capi sym_series_relative_order(s::Ptr{CSeries}, num::Ref{Int64}, den::Ref{Int64})
    num[] // den[]
end

"Absolute truncation order `N` of `s` (the exponent in `O((x - p)^N)`)."
function absolute_order(s::Series)
    num, den = Ref{Int64}(0), Ref{Int64}(1)
    @capi sym_series_absolute_order(s::Ptr{CSeries}, num::Ref{Int64}, den::Ref{Int64})
    num[] // den[]
end

# ============================================================================================
# 3. Exact domain-parameterized matrices: SymMatrix{T, C} <: AbstractMatrix{T}
# ============================================================================================

"""
    SymMatrix{T, C} <: AbstractMatrix{T}

An immutable exact matrix backed by Symbolica, with entries of type `T`:
- `SymMatrix(A)` or `SymMatrix{Expression}(A)`: rational-function entries accessed as
  [`Expression`](@ref)s.
- `SymMatrix{RationalPolynomial}(A)`, or `SymMatrix(A)` for a matrix of rational
  polynomials: entries of type `RationalPolynomial{IntegerDomain, CRatPoly}`, without
  conversion.
- `SymMatrix(A, GF(p))`, `SymMatrix(A, p)`, `SymMatrix{GF(p)}(A)`, or `SymMatrix(A)` for a
  matrix of [`FiniteField{P}`](@ref): native modular linear algebra.

Supports exact `+`, `-`, `*`, `transpose`, `adjoint` (equal to `transpose`, as entries are
real), `inv`, `A \\ b`, [`solve`](@ref), [`determinant`](@ref) and [`rref`](@ref), plus
`LinearAlgebra.det` and `LinearAlgebra.rank` when `LinearAlgebra` is loaded.
"""
mutable struct SymMatrix{T, C} <: AbstractMatrix{T}
    @atomic ptr::Ptr{C}

    global wrap_matrix(::Type{T}, ptr::Ptr{CMatrix}) where {T} =
        finalizer(release!, new{T, CMatrix}(ptr))
    global wrap_ffmatrix(::Type{FiniteField{P}}, ptr::Ptr{CFFMatrix}) where {P} =
        finalizer(release!, new{FiniteField{P}, CFFMatrix}(ptr))
end

coeff_domain(::SymMatrix{T}) where {T} = T
coeff_domain(::Type{<:SymMatrix{T}}) where {T} = T
prime(::SymMatrix{FiniteField{P}}) where {P} = to_prime_u64(P)
prime(::Type{<:SymMatrix{FiniteField{P}}}) where {P} = to_prime_u64(P)

free_function(::Type{<:SymMatrix{<:Any, CMatrix}}) = ptr_sym_matrix_free[]
free_function(::Type{<:SymMatrix{<:Any, CFFMatrix}}) = ptr_sym_ffmatrix_free[]
Base.deepcopy_internal(x::SymMatrix, ::IdDict) = x
Base.cconvert(::Type{Ptr{CMatrix}}, m::SymMatrix{<:Any, CMatrix}) = m
Base.unsafe_convert(::Type{Ptr{CMatrix}}, m::SymMatrix{<:Any, CMatrix}) = handle(m)
Base.cconvert(::Type{Ptr{CFFMatrix}}, m::SymMatrix{<:Any, CFFMatrix}) = m
Base.unsafe_convert(::Type{Ptr{CFFMatrix}}, m::SymMatrix{<:Any, CFFMatrix}) = handle(m)

macro new_matrix(T, call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CMatrix}}))
    esc(quote
        $out = Ref{Ptr{CMatrix}}(C_NULL)
        @capi_long $call
        wrap_matrix($T, $out[])
    end)
end

macro new_ffmatrix(FT, call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CFFMatrix}}))
    esc(quote
        $out = Ref{Ptr{CFFMatrix}}(C_NULL)
        @capi_long $call
        wrap_ffmatrix($FT, $out[])
    end)
end

# Construction. `_symmatrix` selects the backend from the element type.

function _symmatrix(A::AbstractMatrix)
    nrows, ncols = size(A)
    flat = Expression[Expression(A[i, j]) for i in axes(A, 1), j in axes(A, 2)][:]
    @new_matrix Expression sym_matrix_new(
        nrows::Csize_t, ncols::Csize_t, flat::Ptr{Ptr{CAtom}})
end
function _symmatrix(A::AbstractMatrix{<:IntegerRationalPolynomial})
    nrows, ncols = size(A)
    flat = IntegerRationalPolynomial[A[i, j] for i in axes(A, 1), j in axes(A, 2)][:]
    @new_matrix IntegerRationalPolynomial sym_matrix_from_ratpoly(
        nrows::Csize_t, ncols::Csize_t, flat::Ptr{Ptr{CRatPoly}})
end
_symmatrix(A::AbstractMatrix{FiniteField{P}}) where {P} = _ffmatrix(A, to_prime_u64(P))

_ff_entry(::Type{F}, x::Union{Integer, FiniteField}) where {F <: FiniteField} = F(x)
_ff_entry(::Type{F}, x::Rational) where {F <: FiniteField} =
    F(numerator(x)) / F(denominator(x))
_ff_entry(::Type{F}, x::Symbolic) where {F <: FiniteField} =
    _ff_entry(F, Rational{BigInt}(x))

function _ffmatrix(A::AbstractMatrix, prime::Integer)
    p = _check_odd_modulus(to_prime_u64(prime))
    F = FiniteField{p}
    nrows, ncols = size(A)
    flat = UInt64[_ff_entry(F, A[i, j]).val for i in axes(A, 1), j in axes(A, 2)][:]
    @new_ffmatrix F sym_ffmatrix_new(
        nrows::Csize_t, ncols::Csize_t, p::UInt64, flat::Ptr{UInt64})
end

_as_column(v::AbstractVector) = reshape(v, :, 1)

SymMatrix(A::AbstractMatrix) = _symmatrix(A)
SymMatrix(m::SymMatrix) = m
SymMatrix(v::AbstractVector) = _symmatrix(_as_column(v))
SymMatrix(A::AbstractVecOrMat, p::Integer) = _ffmatrix(A isa AbstractVector ? _as_column(A) : A, p)
SymMatrix(A::AbstractVecOrMat, ::Type{FiniteField{P}}) where {P} = SymMatrix(A, to_prime_u64(P))

(::Type{SymMatrix{Expression}})(A::AbstractMatrix) = _symmatrix(Expression[A[i, j]
    for i in axes(A, 1), j in axes(A, 2)])
(::Type{SymMatrix{Expression}})(m::SymMatrix{Expression}) = m

# `SymMatrix{RationalPolynomial}` normalizes to the concrete entry type.
for T in (:RationalPolynomial, :(RationalPolynomial{IntegerDomain}),
        :(RationalPolynomial{RationalDomain}), :IntegerRationalPolynomial)
    @eval begin
        (::Type{SymMatrix{$T}})(A::AbstractMatrix) = _symmatrix(IntegerRationalPolynomial[
            IntegerRationalPolynomial(A[i, j]) for i in axes(A, 1), j in axes(A, 2)])
        (::Type{SymMatrix{$T}})(m::SymMatrix{IntegerRationalPolynomial}) = m
    end
end

(::Type{SymMatrix{FiniteField{P}}})(A::AbstractMatrix) where {P} = SymMatrix(A, to_prime_u64(P))
function (::Type{SymMatrix{FiniteField{P}}})(m::SymMatrix{FiniteField{Q}}) where {P, Q}
    to_prime_u64(P) == to_prime_u64(Q) ||
        throw(ArgumentError("cannot convert SymMatrix{FiniteField{$Q}} to SymMatrix{FiniteField{$P}}"))
    m
end

# Size and indexing

function Base.size(m::SymMatrix{<:Any, CMatrix})
    nrows, ncols = Ref{Csize_t}(0), Ref{Csize_t}(0)
    @capi sym_matrix_shape(m::Ptr{CMatrix}, nrows::Ref{Csize_t}, ncols::Ref{Csize_t})
    (Int(nrows[]), Int(ncols[]))
end
function Base.size(m::SymMatrix{<:Any, CFFMatrix})
    nrows, ncols = Ref{Csize_t}(0), Ref{Csize_t}(0)
    @capi sym_ffmatrix_shape(m::Ptr{CFFMatrix}, nrows::Ref{Csize_t}, ncols::Ref{Csize_t})
    (Int(nrows[]), Int(ncols[]))
end

function Base.getindex(m::SymMatrix{Expression, CMatrix}, i::Int, j::Int)
    checkbounds(m, i, j)
    @new_atom sym_matrix_get(m::Ptr{CMatrix}, (i - 1)::Csize_t, (j - 1)::Csize_t)
end
function Base.getindex(m::SymMatrix{IntegerRationalPolynomial, CMatrix}, i::Int, j::Int)
    checkbounds(m, i, j)
    @new_ratpoly sym_matrix_get_ratpoly(m::Ptr{CMatrix}, (i - 1)::Csize_t, (j - 1)::Csize_t)
end
function Base.getindex(m::SymMatrix{FiniteField{P}, CFFMatrix}, i::Int, j::Int) where {P}
    checkbounds(m, i, j)
    out = Ref{UInt64}(0)
    @capi sym_ffmatrix_get(m::Ptr{CFFMatrix}, (i - 1)::Csize_t, (j - 1)::Csize_t, out::Ref{UInt64})
    FiniteField{P}(out[])
end

# Exact arithmetic

Base.:+(a::SymMatrix{T, CMatrix}, b::SymMatrix{T, CMatrix}) where {T} =
    @new_matrix T sym_matrix_add(a::Ptr{CMatrix}, b::Ptr{CMatrix})
Base.:-(a::SymMatrix{T, CMatrix}, b::SymMatrix{T, CMatrix}) where {T} =
    @new_matrix T sym_matrix_sub(a::Ptr{CMatrix}, b::Ptr{CMatrix})
Base.:*(a::SymMatrix{T, CMatrix}, b::SymMatrix{T, CMatrix}) where {T} =
    @new_matrix T sym_matrix_mul(a::Ptr{CMatrix}, b::Ptr{CMatrix})

Base.:+(a::SymMatrix{FiniteField{P}, CFFMatrix}, b::SymMatrix{FiniteField{P}, CFFMatrix}) where {P} =
    @new_ffmatrix FiniteField{P} sym_ffmatrix_add(a::Ptr{CFFMatrix}, b::Ptr{CFFMatrix})
Base.:-(a::SymMatrix{FiniteField{P}, CFFMatrix}, b::SymMatrix{FiniteField{P}, CFFMatrix}) where {P} =
    @new_ffmatrix FiniteField{P} sym_ffmatrix_sub(a::Ptr{CFFMatrix}, b::Ptr{CFFMatrix})
Base.:*(a::SymMatrix{FiniteField{P}, CFFMatrix}, b::SymMatrix{FiniteField{P}, CFFMatrix}) where {P} =
    @new_ffmatrix FiniteField{P} sym_ffmatrix_mul(a::Ptr{CFFMatrix}, b::Ptr{CFFMatrix})

for op in (:+, :-, :*, :\)
    @eval Base.$op(::SymMatrix{FiniteField{P}, CFFMatrix},
            ::SymMatrix{FiniteField{Q}, CFFMatrix}) where {P, Q} =
        throw(ArgumentError("cannot combine finite-field matrices with different primes ($P vs $Q)"))
end

Base.:-(m::SymMatrix{T, CMatrix}) where {T} =
    _symmatrix(T[-m[i, j] for i in 1:size(m, 1), j in 1:size(m, 2)])
Base.:-(m::SymMatrix{FiniteField{P}, CFFMatrix}) where {P} =
    _symmatrix(FiniteField{P}[-m[i, j] for i in 1:size(m, 1), j in 1:size(m, 2)])

# A right-hand side in the domain of `a`.
_wrap_rhs_matrix(a::SymMatrix{Expression, CMatrix}, b::AbstractMatrix) = SymMatrix{Expression}(b)
_wrap_rhs_matrix(a::SymMatrix{IntegerRationalPolynomial, CMatrix}, b::AbstractMatrix) =
    SymMatrix{IntegerRationalPolynomial}(b)
_wrap_rhs_matrix(a::SymMatrix{FiniteField{P}, CFFMatrix}, b::AbstractMatrix) where {P} =
    SymMatrix(b, to_prime_u64(P))
_wrap_rhs_matrix(a::SymMatrix, v::AbstractVector) = _wrap_rhs_matrix(a, _as_column(v))

function Base.:*(a::SymMatrix{T}, v::AbstractVector) where {T}
    res = a * _wrap_rhs_matrix(a, v)
    T[res[i, 1] for i in 1:size(res, 1)]
end

"Exact transpose of a [`SymMatrix`](@ref)."
Base.transpose(m::SymMatrix{T, CMatrix}) where {T} =
    @new_matrix T sym_matrix_transpose(m::Ptr{CMatrix})
Base.transpose(m::SymMatrix{FiniteField{P}, CFFMatrix}) where {P} =
    @new_ffmatrix FiniteField{P} sym_ffmatrix_transpose(m::Ptr{CFFMatrix})

"""
    adjoint(m::SymMatrix) == transpose(m)

Symbolica treats the entries of a [`SymMatrix`](@ref) as real (rational functions with real
variables, or elements of `GF(p)`), so the adjoint is the transpose.
"""
Base.adjoint(m::SymMatrix) = transpose(m)

"""
    determinant(m) -> entry

Exact determinant of a square [`SymMatrix`](@ref), or of a matrix that is converted to one.
The result has the entry type of the matrix. With `LinearAlgebra` loaded,
`LinearAlgebra.det(m)` is the same.
"""
determinant(m::SymMatrix{Expression, CMatrix}) = @new_atom sym_matrix_det(m::Ptr{CMatrix}) true
determinant(m::SymMatrix{IntegerRationalPolynomial, CMatrix}) =
    @new_ratpoly sym_matrix_det_ratpoly(m::Ptr{CMatrix})
function determinant(m::SymMatrix{FiniteField{P}, CFFMatrix}) where {P}
    out = Ref{UInt64}(0)
    @capi_long sym_ffmatrix_det(m::Ptr{CFFMatrix}, out::Ref{UInt64})
    FiniteField{P}(out[])
end
determinant(A::AbstractMatrix) = determinant(SymMatrix(A))

"Exact inverse of a square [`SymMatrix`](@ref); throws if it is singular."
Base.inv(m::SymMatrix{T, CMatrix}) where {T} = @new_matrix T sym_matrix_inv(m::Ptr{CMatrix})
Base.inv(m::SymMatrix{FiniteField{P}, CFFMatrix}) where {P} =
    @new_ffmatrix FiniteField{P} sym_ffmatrix_inv(m::Ptr{CFFMatrix})

"""
    a \\ b

Solve `a * x = b` exactly for `x`, where `b` is a vector or a matrix in the domain of `a`.
"""
Base.:\(a::SymMatrix{T, CMatrix}, b::SymMatrix{T, CMatrix}) where {T} =
    @new_matrix T sym_matrix_solve(a::Ptr{CMatrix}, b::Ptr{CMatrix})
Base.:\(a::SymMatrix{FiniteField{P}, CFFMatrix}, b::SymMatrix{FiniteField{P}, CFFMatrix}) where {P} =
    @new_ffmatrix FiniteField{P} sym_ffmatrix_solve(a::Ptr{CFFMatrix}, b::Ptr{CFFMatrix})
Base.:\(a::SymMatrix, b::AbstractMatrix) = a \ _wrap_rhs_matrix(a, b)
function Base.:\(a::SymMatrix{T}, b::AbstractVector) where {T}
    sol = a \ _wrap_rhs_matrix(a, b)
    T[sol[i, 1] for i in 1:size(sol, 1)]
end

function _row_reduce(m::SymMatrix{T, CMatrix}) where {T}
    out, rank = Ref{Ptr{CMatrix}}(C_NULL), Ref{Csize_t}(0)
    @capi_long sym_matrix_row_reduce(m::Ptr{CMatrix}, out::Ref{Ptr{CMatrix}}, rank::Ref{Csize_t})
    (wrap_matrix(T, out[]), Int(rank[]))
end
function _row_reduce(m::SymMatrix{FiniteField{P}, CFFMatrix}) where {P}
    out, rank = Ref{Ptr{CFFMatrix}}(C_NULL), Ref{Csize_t}(0)
    @capi_long sym_ffmatrix_row_reduce(
        m::Ptr{CFFMatrix}, out::Ref{Ptr{CFFMatrix}}, rank::Ref{Csize_t})
    (wrap_ffmatrix(FiniteField{P}, out[]), Int(rank[]))
end

"""
    rref(m) -> SymMatrix

The exact reduced row echelon form of `m`. With `LinearAlgebra` loaded, `LinearAlgebra.rank(m)`
gives the rank.
"""
rref(m::SymMatrix) = _row_reduce(m)[1]
rref(A::AbstractMatrix) = rref(SymMatrix(A))

# The rank of `m` (`LinearAlgebra.rank` in the extension).
_rank(m::SymMatrix) = _row_reduce(m)[2]
_rank(A::AbstractMatrix) = _rank(SymMatrix(A))

# ============================================================================================
# 4. Exact solving
# ============================================================================================

"""
    Solution <: AbstractDict{Expression, Expression}

One solution branch returned inside a [`SolutionSet`](@ref), mapping each assigned variable
to its symbolic [`Expression`](@ref) value in the requested variable order.
"""
struct Solution <: AbstractDict{Expression, Expression}
    assignments::Dict{Expression, Expression}
    order::Vector{Expression}
end

Base.length(s::Solution) = length(s.order)
Base.haskey(s::Solution, k::Symbolic) = haskey(s.assignments, Expression(k))
Base.haskey(::Solution, _) = false
Base.getindex(s::Solution, k::Symbolic) = s.assignments[Expression(k)]
Base.get(s::Solution, k::Symbolic, default) = get(s.assignments, Expression(k), default)
Base.get(s::Solution, _, default) = default
# `sol[:x]` for the variable x.
Base.haskey(s::Solution, var::Symbol) = haskey(s, S(var))
Base.getindex(s::Solution, var::Symbol) = s[S(var)]
Base.get(s::Solution, var::Symbol, default) = get(s, S(var), default)
function Base.iterate(s::Solution, state::Int = 1)
    state > length(s.order) && return nothing
    k = s.order[state]
    (k => s.assignments[k], state + 1)
end
function Base.show(io::IO, s::Solution)
    print(io, "{")
    for (i, k) in enumerate(s.order)
        i > 1 && print(io, ", ")
        print(io, k, " = ", s.assignments[k])
    end
    print(io, "}")
end

"""
    SolutionSet

Exact solution set returned by [`solve`](@ref). Indexable and iterable over its [`Solution`](@ref)
branches. Use [`is_complete`](@ref) to check whether the returned branches cover all parameter
values (`true`) or only generic parameter values (`false`).
"""
mutable struct SolutionSet
    @atomic ptr::Ptr{CSolutionSet}

    global wrap_solutionset(ptr::Ptr{CSolutionSet}) = finalizer(release!, new(ptr))
end

free_function(::Type{SolutionSet}) = ptr_sym_solutionset_free[]
Base.deepcopy_internal(x::SolutionSet, ::IdDict) = x
Base.cconvert(::Type{Ptr{CSolutionSet}}, ss::SolutionSet) = ss
Base.unsafe_convert(::Type{Ptr{CSolutionSet}}, ss::SolutionSet) = handle(ss)

function Base.length(ss::SolutionSet)
    n = Ref{Csize_t}(0)
    @capi sym_solutionset_len(ss::Ptr{CSolutionSet}, n::Ref{Csize_t})
    Int(n[])
end
Base.isempty(ss::SolutionSet) = length(ss) == 0
Base.firstindex(::SolutionSet) = 1
Base.lastindex(ss::SolutionSet) = length(ss)
Base.eltype(::Type{SolutionSet}) = Solution

function Base.getindex(ss::SolutionSet, i::Integer)
    n = length(ss)
    1 <= i <= n || throw(BoundsError(ss, i))
    sol_idx = Csize_t(i - 1)
    ncoords = Ref{Csize_t}(0)
    @capi sym_solutionset_sol_len(ss::Ptr{CSolutionSet}, sol_idx::Csize_t, ncoords::Ref{Csize_t})
    k = Int(ncoords[])
    order = Vector{Expression}(undef, k)
    assignments = Dict{Expression, Expression}()
    sizehint!(assignments, k)
    for j in 1:k
        var_ptr, val_ptr = Ref{Ptr{CAtom}}(C_NULL), Ref{Ptr{CAtom}}(C_NULL)
        @capi sym_solutionset_sol_get(ss::Ptr{CSolutionSet}, sol_idx::Csize_t,
            Csize_t(j - 1)::Csize_t, var_ptr::Ref{Ptr{CAtom}}, val_ptr::Ref{Ptr{CAtom}})
        var_expr = wrap_atom(var_ptr[])
        val_expr = wrap_atom(val_ptr[])
        order[j] = var_expr
        assignments[var_expr] = val_expr
    end
    Solution(assignments, order)
end

function Base.iterate(ss::SolutionSet, state::Int = 1)
    state > length(ss) && return nothing
    (ss[state], state + 1)
end

"Whether `ss` has complete coverage across all parameter values."
function is_complete(ss::SolutionSet)
    out = Ref{Cint}(0)
    @capi sym_solutionset_is_complete(ss::Ptr{CSolutionSet}, out::Ref{Cint})
    out[] != 0
end

function Base.show(io::IO, ss::SolutionSet)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_solutionset_to_string(ss::Ptr{CSolutionSet}, out::Ref{Ptr{Cchar}})
    print(io, take_string(out))
end
Base.show(io::IO, ::MIME"text/plain", ss::SolutionSet) = show(io, ss)

function solve_domain_code(domain::Symbol)
    domain === :complex && return Cint(0)
    domain === :real && return Cint(1)
    domain === :rational && return Cint(2)
    domain === :integer && return Cint(3)
    throw(ArgumentError(
        "unknown solve domain :$domain (expected :complex, :real, :rational, or :integer)"))
end

"""
    solve(equations, vars; domain = :complex) -> SolutionSet
    solve(equation, var; domain = :complex) -> SolutionSet

Solve the exact equation system `equations .== 0` for `vars` over `domain`
(`:complex`, `:real`, `:rational`, or `:integer`). Use [`solve_linear`](@ref) for a faster
solver of linear systems.

    solve(m::SymMatrix, b) -> x

Solve the linear system `m * x = b` exactly, as `m \\ b`, over the domain of `m` (rational
functions or `GF(p)`).
"""
function solve(equations::AbstractVector, vars::AbstractVector; domain::Symbol = :complex)
    eqs = Expression[Expression(e) for e in equations]
    vs = Expression[Expression(v) for v in vars]
    code = solve_domain_code(domain)
    out = Ref{Ptr{CSolutionSet}}(C_NULL)
    @capi_long sym_solve(eqs::Ptr{Ptr{CAtom}}, length(eqs)::Csize_t,
        vs::Ptr{Ptr{CAtom}}, length(vs)::Csize_t, code::Cint, out::Ref{Ptr{CSolutionSet}})
    wrap_solutionset(out[])
end
solve(equation::Number, var::VarLike; domain::Symbol = :complex) =
    solve([equation], [var]; domain)
solve(equation::Number, vars::AbstractVector; domain::Symbol = :complex) =
    solve([equation], vars; domain)
solve(equations::AbstractVector, var::VarLike; domain::Symbol = :complex) =
    solve(equations, [var]; domain)
solve(m::SymMatrix, b::AbstractVecOrMat) = m \ b

"""
    solve_linear(equations, vars) -> Vector{Expression}

Solve the linear system `equations .== 0` and return the values of `vars`, in order. Other
symbols are parameters, for which the result holds generically. Throws if the system is
nonlinear, inconsistent or underdetermined; use [`solve`](@ref) for those.
"""
function solve_linear(equations::AbstractVector, vars::AbstractVector)
    equations, vars = Expression[equations...], Expression[Expression(v) for v in vars]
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

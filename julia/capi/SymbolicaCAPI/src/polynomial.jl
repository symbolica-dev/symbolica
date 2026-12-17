# Coefficient domains, the prime field GF(P), and multivariate polynomials
# `Polynomial{D, C}` over the rationals (`CPoly`) or a prime field (`CFFPoly`).

# Opaque C types of the handles defined in this file (`CPoly` and `CFactors` are in capi.jl).
struct CFFPoly end
struct CFFFactors end

"""
    AbstractCoefficientDomain

Supertype of symbolic coefficient-domain tags (`IntegerDomain`, `RationalDomain`, `AtomDomain`).
The prime field [`FiniteField{P}`](@ref) is a domain too.
"""
abstract type AbstractCoefficientDomain end
struct IntegerDomain <: AbstractCoefficientDomain end
struct RationalDomain <: AbstractCoefficientDomain end
struct AtomDomain <: AbstractCoefficientDomain end

"""
    AbstractSymPoly{D}
    SymPoly{D}

Abstract supertype of Symbolica multivariate polynomials over the coefficient domain `D`; see
[`Polynomial`](@ref). `SymPoly{D}(e; vars)` is `Polynomial{D}(e; vars)`.
"""
abstract type AbstractSymPoly{D} end

"""
    AbstractSymRatPoly{D}
    SymRatPoly{D}

Abstract supertype of Symbolica multivariate rational functions over the coefficient domain
`D`; see [`RationalPolynomial`](@ref). `SymRatPoly{D}(e; vars)` is
`RationalPolynomial{D}(e; vars)`.
"""
abstract type AbstractSymRatPoly{D} end

const SymPoly = AbstractSymPoly
const SymRatPoly = AbstractSymRatPoly

"Return the coefficient domain type of a symbolic polynomial, rational polynomial, series, or matrix."
coeff_domain(::AbstractSymPoly{D}) where {D} = D
coeff_domain(::Type{<:AbstractSymPoly{D}}) where {D} = D
coeff_domain(::AbstractSymRatPoly{D}) where {D} = D
coeff_domain(::Type{<:AbstractSymRatPoly{D}}) where {D} = D

# ============================================================================================
# The prime field GF(P)
# ============================================================================================

function to_prime_u64(p::Integer)
    p > 0 && p <= typemax(UInt64) ||
        throw(ArgumentError("the modulus must be an odd 64-bit prime, not $p"))
    UInt64(p)
end

@inline _mulmod_u64(a::UInt64, b::UInt64, n::UInt64) = UInt64(widemul(a, b) % n)

function _powmod_u64(b::UInt64, e::UInt64, n::UInt64)
    r = one(UInt64)
    while e != 0
        isodd(e) && (r = _mulmod_u64(r, b, n))
        b = _mulmod_u64(b, b, n)
        e >>= 1
    end
    r
end

# Deterministic Miller-Rabin primality test, exact for every 64-bit integer with these bases
# (Jim Sinclair). It folds to a constant for the prime of `FiniteField{P}`.
Base.@assume_effects :foldable function _is_prime_u64(n::UInt64)
    n < 2 && return false
    for q in (0x02, 0x03, 0x05, 0x07, 0x0b, 0x0d, 0x11, 0x13, 0x17, 0x1d, 0x1f, 0x25)
        n == q && return true
        n % q == 0 && return false
    end
    n < 0x0559 && return true # 37^2: no factor up to 37
    d, s = n - 1, 0
    while iseven(d)
        d >>= 1
        s += 1
    end
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
        x = UInt64(a) % n
        x == 0 && continue
        x = _powmod_u64(x, d, n)
        (x == 1 || x == n - 1) && continue
        witness = true
        for _ in 1:(s - 1)
            x = _mulmod_u64(x, x, n)
            if x == n - 1
                witness = false
                break
            end
        end
        witness && return false
    end
    true
end

function _check_odd_modulus(p::UInt64)
    p >= 3 && isodd(p) && _is_prime_u64(p) ||
        throw(ArgumentError("the modulus must be an odd 64-bit prime, not $p"))
    p
end

"""
    FiniteField{P} <: Number
    GF(P) -> Type{FiniteField{UInt64(P)}}

Element and domain tag for prime finite-field arithmetic modulo the odd 64-bit prime `P`.
Supports exact field arithmetic (`+`, `-`, `*`, `/`, `inv`, `^`) without 64-bit overflow,
and serves as the domain parameter of [`Polynomial`](@ref), [`RationalPolynomial`](@ref),
and [`SymMatrix`](@ref).

```julia
F = GF(7)
F(3) * F(5)               # 1 (mod 7)
inv(F(3))                 # 5 (mod 7)
Polynomial(x^2 + 8, F)    # x^2+1 over GF(7)
SymMatrix([1 2; 3 4], F)
```
"""
struct FiniteField{P} <: Number
    val::UInt64

    function FiniteField{P}(x::Integer) where {P}
        p = _check_odd_modulus(to_prime_u64(P))
        v = x >= 0 ? UInt64(mod(x, p)) : UInt64(mod(x, Int128(p)))
        new{P}(v)
    end
end

function FiniteField{P}(x::FiniteField{Q}) where {P, Q}
    to_prime_u64(P) == to_prime_u64(Q) ||
        throw(ArgumentError("cannot convert FiniteField{$Q} to FiniteField{$P}"))
    FiniteField{P}(x.val)
end

"Return the canonical `FiniteField{UInt64(p)}` type for the odd prime `p`."
GF(p::Integer) = FiniteField{_check_odd_modulus(to_prime_u64(p))}


Base.UInt64(x::FiniteField) = x.val
Base.Int64(x::FiniteField) = Int64(x.val)
Base.Integer(x::FiniteField) = x.val
Base.zero(::Type{FiniteField{P}}) where {P} = FiniteField{P}(0)
Base.zero(x::FiniteField{P}) where {P} = FiniteField{P}(0)
Base.one(::Type{FiniteField{P}}) where {P} = FiniteField{P}(1)
Base.one(x::FiniteField{P}) where {P} = FiniteField{P}(1)
Base.iszero(x::FiniteField) = iszero(x.val)
Base.isone(x::FiniteField) = x.val == 1

Base.show(io::IO, x::FiniteField{P}) where {P} =
    print(io, x.val, " (mod ", to_prime_u64(P), ")")

Base.:(==)(a::FiniteField{P}, b::FiniteField{Q}) where {P, Q} =
    to_prime_u64(P) == to_prime_u64(Q) && a.val == b.val
Base.:(==)(a::FiniteField{P}, b::Integer) where {P} = a == FiniteField{P}(b)
Base.:(==)(a::Integer, b::FiniteField{P}) where {P} = FiniteField{P}(a) == b
Base.hash(x::FiniteField{P}, h::UInt) where {P} =
    hash(x.val, hash((:SymbolicaFiniteField, to_prime_u64(P)), h))
# `isequal` agrees with `hash`: a field element is never `isequal` to an integer, although
# `GF(7)(1) == 1`.
Base.isequal(a::FiniteField{P}, b::FiniteField{Q}) where {P, Q} =
    to_prime_u64(P) == to_prime_u64(Q) && a.val == b.val
Base.isequal(::FiniteField, ::Integer) = false
Base.isequal(::Integer, ::FiniteField) = false

Base.promote_rule(::Type{FiniteField{P}}, ::Type{<:Integer}) where {P} = FiniteField{P}

@inline function Base.:+(a::FiniteField{P}, b::FiniteField{P}) where {P}
    p = to_prime_u64(P)
    FiniteField{P}(UInt64((UInt128(a.val) + UInt128(b.val)) % UInt128(p)))
end
@inline function Base.:-(a::FiniteField{P}, b::FiniteField{P}) where {P}
    p = to_prime_u64(P)
    FiniteField{P}(a.val >= b.val ? a.val - b.val : p - (b.val - a.val))
end
@inline function Base.:-(a::FiniteField{P}) where {P}
    p = to_prime_u64(P)
    FiniteField{P}(a.val == 0 ? UInt64(0) : p - a.val)
end
@inline function Base.:*(a::FiniteField{P}, b::FiniteField{P}) where {P}
    p = to_prime_u64(P)
    FiniteField{P}(UInt64(widemul(a.val, b.val) % UInt128(p)))
end
@inline function Base.inv(a::FiniteField{P}) where {P}
    a.val == 0 && throw(DivideError())
    p = to_prime_u64(P)
    FiniteField{P}(invmod(a.val, p))
end
@inline Base.:/(a::FiniteField{P}, b::FiniteField{P}) where {P} = a * inv(b)
function Base.:^(a::FiniteField{P}, n::Integer) where {P}
    p = to_prime_u64(P)
    if n < 0
        return inv(a)^(-Int128(n))
    end
    FiniteField{P}(powermod(a.val, n, p))
end
Base.literal_pow(::typeof(^), a::FiniteField, ::Val{n}) where {n} = a^n

for op in (:+, :-, :*, :/)
    @eval function Base.$op(::FiniteField{P}, ::FiniteField{Q}) where {P, Q}
        to_prime_u64(P) == to_prime_u64(Q) &&
            throw(ArgumentError("normalize finite-field parameters via GF(p) before combining FiniteField{$P} and FiniteField{$Q}"))
        throw(ArgumentError("cannot combine finite-field elements with different primes ($P vs $Q)"))
    end
end

# ============================================================================================
# Polynomial{D, C}
# ============================================================================================

"""
    Polynomial{D, C} <: AbstractSymPoly{D}

An immutable multivariate polynomial over the coefficient domain `D`, which is much faster to
compute with than an [`Expression`](@ref). `C` is the opaque handle type of the backend.

- `Polynomial(e; vars = nothing)` or `Polynomial{RationalDomain}(e)`: rational coefficients,
  a `Polynomial{RationalDomain, CPoly}`.
- `Polynomial(e, p; vars = nothing)`, `Polynomial(e, GF(p))` or `Polynomial{GF(p)}(e)`:
  coefficients in the prime field `GF(p)`, a [`FiniteFieldPolynomial{P}`](@ref).

`e` is expanded; non-polynomial parts such as `sin(x)` become additional variables. `vars`
fixes the leading variables and their order, which matters for `div` and `rem`; its
elements can also be Julia `Symbol`s, as in `vars = [:x, :y]`.
`Expression(p)` converts back, `Polynomial(p)` is `p` itself, and
`Polynomial{GF(p)}(q::Polynomial{RationalDomain})` reduces `q` modulo `p`.
"""
mutable struct Polynomial{D, C} <: AbstractSymPoly{D}
    @atomic ptr::Ptr{C}

    global wrap_poly(ptr::Ptr{CPoly}) =
        finalizer(release!, new{RationalDomain, CPoly}(ptr))
    global wrap_ffpoly(ptr::Ptr{CFFPoly}, p::UInt64) =
        finalizer(release!, new{FiniteField{p}, CFFPoly}(ptr))
end

"""
    FiniteFieldPolynomial{P} = Polynomial{FiniteField{P}, CFFPoly}

A multivariate polynomial with coefficients in the prime field `GF(P)`, where `P::UInt64` is
an odd prime. Create it with `Polynomial(e, P)`, `Polynomial(e, GF(P))` or
`Polynomial{GF(P)}(e)`.
"""
const FiniteFieldPolynomial{P} = Polynomial{FiniteField{P}, CFFPoly}

free_function(::Type{<:Polynomial{<:Any, CPoly}}) = ptr_sym_poly_free[]
free_function(::Type{<:Polynomial{<:Any, CFFPoly}}) = ptr_sym_ffpoly_free[]
Base.deepcopy_internal(x::Polynomial, ::IdDict) = x
Base.cconvert(::Type{Ptr{CPoly}}, p::Polynomial{<:Any, CPoly}) = p
Base.unsafe_convert(::Type{Ptr{CPoly}}, p::Polynomial{<:Any, CPoly}) = handle(p)
Base.cconvert(::Type{Ptr{CFFPoly}}, p::Polynomial{<:Any, CFFPoly}) = p
Base.unsafe_convert(::Type{Ptr{CFFPoly}}, p::Polynomial{<:Any, CFFPoly}) = handle(p)

"Call a function that stores a new polynomial in its last argument, and return it."
macro new_poly(call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CPoly}}))
    esc(quote
        $out = Ref{Ptr{CPoly}}(C_NULL)
        @capi_long $call
        wrap_poly($out[])
    end)
end

"Like `@new_poly`, for a polynomial over `GF(p)`."
macro new_ffpoly(p, call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CFFPoly}}))
    esc(quote
        $out = Ref{Ptr{CFFPoly}}(C_NULL)
        @capi_long $call
        wrap_ffpoly($out[], $p)
    end)
end

_var_list(::Nothing) = Expression[]
_var_list(vars) = Expression[Expression(v) for v in vars] # `Expression(:x)` is the variable x

# Construction

function Polynomial(e::Number; vars = nothing)
    e, vars = Expression(e), _var_list(vars)
    @new_poly sym_poly_from_atom(e::Ptr{CAtom}, vars::Ptr{Ptr{CAtom}}, length(vars)::Csize_t)
end
function Polynomial(e::Number, prime::Integer; vars = nothing)
    e, vars = Expression(e), _var_list(vars)
    p = _check_odd_modulus(to_prime_u64(prime))
    @new_ffpoly p sym_ffpoly_from_atom(
        e::Ptr{CAtom}, p::UInt64, vars::Ptr{Ptr{CAtom}}, length(vars)::Csize_t)
end
Polynomial(e::Number, ::Type{FiniteField{P}}; vars = nothing) where {P} =
    Polynomial(e, to_prime_u64(P); vars)
Polynomial(e::Number, ::Type{<:Union{RationalDomain, IntegerDomain}}; vars = nothing) =
    Polynomial(e; vars)

# A polynomial converts to itself, also through a type that contains it.
(::Type{T})(p::T) where {T <: AbstractSymPoly} = p

(::Type{Polynomial{RationalDomain}})(e::Number; vars = nothing) = Polynomial(e; vars)
(::Type{Polynomial{IntegerDomain}})(e::Number; vars = nothing) = Polynomial(e; vars)
(::Type{Polynomial{RationalDomain, CPoly}})(e::Number; vars = nothing) = Polynomial(e; vars)
(::Type{Polynomial{FiniteField{P}}})(e::Number; vars = nothing) where {P} =
    Polynomial(e, FiniteField{P}; vars)
(::Type{Polynomial{FiniteField{P}, CFFPoly}})(e::Number; vars = nothing) where {P} =
    Polynomial(e, FiniteField{P}; vars)
(::Type{Polynomial{FiniteField{P}}})(q::Polynomial{RationalDomain, CPoly}) where {P} =
    Polynomial(Expression(q), FiniteField{P}; vars = variables(q))
(::Type{Polynomial{FiniteField{P}, CFFPoly}})(q::Polynomial{RationalDomain, CPoly}) where {P} =
    Polynomial(Expression(q), FiniteField{P}; vars = variables(q))
# A constant polynomial over GF(P).
(::Type{Polynomial{FiniteField{P}}})(x::FiniteField{P}; vars = nothing) where {P} =
    Polynomial(Expression(x.val), FiniteField{P}; vars)
(::Type{Polynomial{FiniteField{P}, CFFPoly}})(x::FiniteField{P}; vars = nothing) where {P} =
    Polynomial(Expression(x.val), FiniteField{P}; vars)

(::Type{AbstractSymPoly{D}})(e::Number; vars = nothing) where {D} = Polynomial{D}(e; vars)

Base.convert(::Type{Polynomial}, e::Number) = Polynomial(e)
Base.convert(::Type{Polynomial{D}}, e::Number) where {D} = Polynomial{D}(e)
Base.convert(::Type{Polynomial{D, C}}, e::Number) where {D, C} = Polynomial{D, C}(e)
Base.convert(::Type{Expression}, p::Polynomial) = Expression(p)

# There are no polynomials of type `Polynomial{IntegerDomain}`: `Polynomial{IntegerDomain}(e)`
# is a domain hint that returns the canonical `Polynomial{RationalDomain, CPoly}`. Converting to
# that type, or its `zero` and `one`, would return a value that is not of the type.
@noinline _no_values(T, canonical) = throw(ArgumentError(
    "there are no values of type $T: use $canonical (the canonical constructor) instead"))
Base.convert(::Type{Polynomial{IntegerDomain}}, ::Number) =
    _no_values(Polynomial{IntegerDomain}, "Polynomial(e), a Polynomial{RationalDomain, CPoly},")
Base.convert(::Type{Polynomial{IntegerDomain, C}}, ::Number) where {C} =
    _no_values(Polynomial{IntegerDomain, C}, "Polynomial(e), a Polynomial{RationalDomain, CPoly},")
for f in (:zero, :one)
    @eval Base.$f(::Type{<:Polynomial{IntegerDomain}}) = _no_values(Polynomial{IntegerDomain},
        "Polynomial($($f == :zero ? 0 : 1)), a Polynomial{RationalDomain, CPoly},")
end

# Promotion with scalars, e.g. `promote(p, 1)` and `[p, 1]`.
Base.promote_rule(::Type{Polynomial{RationalDomain, CPoly}},
    ::Type{<:Union{Integer, Rational}}) = Polynomial{RationalDomain, CPoly}
Base.promote_rule(::Type{FiniteFieldPolynomial{P}}, ::Type{FiniteField{P}}) where {P} =
    FiniteFieldPolynomial{P}
Base.promote_rule(::Type{FiniteFieldPolynomial{P}}, ::Type{<:Integer}) where {P} =
    FiniteFieldPolynomial{P}

"Convert a polynomial to an expanded expression (with coefficients in `0:(P-1)` over `GF(P)`)."
Expression(p::Polynomial{<:Any, CPoly}) = @new_atom sym_poly_to_atom(p::Ptr{CPoly}) true
Expression(p::Polynomial{<:Any, CFFPoly}) = @new_atom sym_ffpoly_to_atom(p::Ptr{CFFPoly}) true

"""
    prime(x) -> UInt64

The prime modulus of a finite-field domain, element, polynomial, rational polynomial or matrix.
"""
prime(::FiniteField{P}) where {P} = to_prime_u64(P)
prime(::Type{FiniteField{P}}) where {P} = to_prime_u64(P)
prime(::Polynomial{FiniteField{P}}) where {P} = to_prime_u64(P)
prime(::Type{<:Polynomial{FiniteField{P}}}) where {P} = to_prime_u64(P)

# Printing

# `text/latex` and the other formats are in render.jl.
function format(p::Polynomial{<:Any, CPoly}, latex::Bool)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_poly_to_string(p::Ptr{CPoly}, latex::Cint, out::Ref{Ptr{Cchar}})
    take_string(out)
end
function format(p::Polynomial{<:Any, CFFPoly}, latex::Bool)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_ffpoly_to_string(p::Ptr{CFFPoly}, latex::Cint, out::Ref{Ptr{Cchar}})
    take_string(out)
end
Base.show(io::IO, p::Polynomial) = print(io, format(p, false))

# Equality does not depend on the variable order, so neither may the hash.

function Base.:(==)(a::Polynomial{RationalDomain, CPoly}, b::Polynomial{RationalDomain, CPoly})
    out = Ref{Cint}(0)
    @capi sym_poly_eq(a::Ptr{CPoly}, b::Ptr{CPoly}, out::Ref{Cint})
    out[] != 0
end
function Base.:(==)(a::FiniteFieldPolynomial{P}, b::FiniteFieldPolynomial{P}) where {P}
    out = Ref{Cint}(0)
    @capi sym_ffpoly_eq(a::Ptr{CFFPoly}, b::Ptr{CFFPoly}, out::Ref{Cint})
    out[] != 0
end
Base.:(==)(::Polynomial, ::Polynomial) = false
Base.hash(p::Polynomial{D}, h::UInt) where {D} =
    hash(Expression(p), hash((:SymbolicaPolynomial, D), h))

# The domain of `zero(Polynomial)` is the rationals.
Base.zero(::Type{Polynomial}) = Polynomial(0)
Base.one(::Type{Polynomial}) = Polynomial(1)
Base.zero(::Type{<:Polynomial{D}}) where {D} = Polynomial{D}(0)
Base.one(::Type{<:Polynomial{D}}) where {D} = Polynomial{D}(1)
Base.zero(p::Polynomial) = zero(typeof(p))
Base.one(p::Polynomial) = one(typeof(p))
Base.broadcastable(p::Polynomial) = Ref(p)

# Arithmetic

for (op, f, ff) in ((:+, :sym_poly_add, :sym_ffpoly_add), (:-, :sym_poly_sub, :sym_ffpoly_sub),
        (:*, :sym_poly_mul, :sym_ffpoly_mul), (:div, :sym_poly_div, :sym_ffpoly_div),
        (:rem, :sym_poly_rem, :sym_ffpoly_rem), (:gcd, :sym_poly_gcd, :sym_ffpoly_gcd))
    @eval begin
        Base.$op(a::Polynomial{RationalDomain, CPoly}, b::Polynomial{RationalDomain, CPoly}) =
            @new_poly $f(a::Ptr{CPoly}, b::Ptr{CPoly})
        Base.$op(a::FiniteFieldPolynomial{P}, b::FiniteFieldPolynomial{P}) where {P} =
            @new_ffpoly P $ff(a::Ptr{CFFPoly}, b::Ptr{CFFPoly})
        Base.$op(a::Polynomial, b::Polynomial) = throw(ArgumentError(
            "cannot combine polynomials over $(coeff_domain(a)) and $(coeff_domain(b))"))
        Base.$op(a::Polynomial{D}, b::Union{Integer, Rational}) where {D} =
            $op(a, Polynomial{D}(b))
        Base.$op(a::Union{Integer, Rational}, b::Polynomial{D}) where {D} =
            $op(Polynomial{D}(a), b)
    end
end
for op in (:+, :-, :*)
    @eval begin
        Base.$op(a::FiniteFieldPolynomial{P}, b::FiniteField{P}) where {P} =
            $op(a, FiniteFieldPolynomial{P}(b))
        Base.$op(a::FiniteField{P}, b::FiniteFieldPolynomial{P}) where {P} =
            $op(FiniteFieldPolynomial{P}(a), b)
    end
end
Base.divrem(a::Polynomial, b::Polynomial) = (div(a, b), rem(a, b))
Base.:-(p::Polynomial{RationalDomain, CPoly}) = @new_poly sym_poly_neg(p::Ptr{CPoly})
Base.:-(p::FiniteFieldPolynomial{P}) where {P} = @new_ffpoly P sym_ffpoly_neg(p::Ptr{CFFPoly})

function _check_poly_power(n::Integer)
    0 <= n <= typemax(UInt32) ||
        throw(DomainError(n, "the power of a polynomial must be a nonnegative 32-bit integer"))
    UInt32(n)
end
function Base.:^(p::Polynomial{RationalDomain, CPoly}, n::Integer)
    n = _check_poly_power(n)
    @new_poly sym_poly_pow(p::Ptr{CPoly}, n::UInt32)
end
function Base.:^(p::FiniteFieldPolynomial{P}, n::Integer) where {P}
    n = _check_poly_power(n)
    @new_ffpoly P sym_ffpoly_pow(p::Ptr{CFFPoly}, n::UInt32)
end
Base.literal_pow(::typeof(^), p::Polynomial, ::Val{n}) where {n} = p^n

# Inspection

"""
    content(p::Polynomial{RationalDomain}) -> Rational{BigInt}

The greatest common divisor of the coefficients.
"""
content(p::Polynomial{RationalDomain, CPoly}) =
    Rational{BigInt}(@new_atom sym_poly_content(p::Ptr{CPoly}))

"Number of terms of a polynomial."
function nterms(p::Polynomial{<:Any, CPoly})
    out = Ref{Csize_t}(0)
    @capi sym_poly_nterms(p::Ptr{CPoly}, out::Ref{Csize_t})
    Int(out[])
end
function nterms(p::Polynomial{<:Any, CFFPoly})
    out = Ref{Csize_t}(0)
    @capi sym_ffpoly_nterms(p::Ptr{CFFPoly}, out::Ref{Csize_t})
    Int(out[])
end

"Variables of a polynomial over the rationals, in the order that is used for division."
function variables(p::Polynomial{<:Any, CPoly})
    n = Ref{Csize_t}(0)
    @capi sym_poly_nvars(p::Ptr{CPoly}, n::Ref{Csize_t})
    [@new_atom(sym_poly_variable(p::Ptr{CPoly}, (i - 1)::Csize_t)) for i in 1:Int(n[])]
end

"""
    degree(p::Polynomial, var)

Degree in `var`, which is 0 if it does not occur.
"""
function degree(p::Polynomial{<:Any, CPoly}, var::VarLike)
    var, out = Expression(_as_var(var)), Ref{UInt32}(0)
    @capi sym_poly_degree(p::Ptr{CPoly}, var::Ptr{CAtom}, out::Ref{UInt32})
    Int(out[])
end
function degree(p::Polynomial{<:Any, CFFPoly}, var::VarLike)
    var, out = Expression(_as_var(var)), Ref{UInt32}(0)
    @capi sym_ffpoly_degree(p::Ptr{CFFPoly}, var::Ptr{CAtom}, out::Ref{UInt32})
    Int(out[])
end

# Factorization

mutable struct Factors
    @atomic ptr::Ptr{CFactors}
    Factors(ptr) = finalizer(release!, new(ptr))
end
free_function(::Type{Factors}) = ptr_sym_factors_free[]
Base.deepcopy_internal(x::Factors, ::IdDict) = x
Base.cconvert(::Type{Ptr{CFactors}}, f::Factors) = f
Base.unsafe_convert(::Type{Ptr{CFactors}}, f::Factors) = handle(f)

mutable struct FFFactors
    @atomic ptr::Ptr{CFFFactors}
    FFFactors(ptr) = finalizer(release!, new(ptr))
end
free_function(::Type{FFFactors}) = ptr_sym_fffactors_free[]
Base.deepcopy_internal(x::FFFactors, ::IdDict) = x
Base.cconvert(::Type{Ptr{CFFFactors}}, f::FFFactors) = f
Base.unsafe_convert(::Type{Ptr{CFFFactors}}, f::FFFactors) = handle(f)

"""
    factor(p::Polynomial{RationalDomain}) -> (constant::Rational{BigInt}, factors::Vector{Tuple{Polynomial, Int}})
    factor(p::FiniteFieldPolynomial{P}) -> (constant::UInt64, factors::Vector{Tuple{FiniteFieldPolynomial{P}, Int}})

Factor into a constant and irreducible polynomials with their multiplicities, over the
rational numbers or over `GF(P)` (where the constant is in `0:(P-1)`).
"""
function factor(p::Polynomial{RationalDomain, CPoly})
    out, n = Ref{Ptr{CFactors}}(C_NULL), Ref{Csize_t}(0)
    @capi_long sym_poly_factor(p::Ptr{CPoly}, out::Ref{Ptr{CFactors}})
    f = Factors(out[])
    @capi sym_factors_len(f::Ptr{CFactors}, n::Ref{Csize_t})
    constant = Rational{BigInt}(@new_atom sym_factors_constant(f::Ptr{CFactors}))
    factors = map(1:Int(n[])) do i
        factor = @new_poly sym_factors_get(f::Ptr{CFactors}, (i - 1)::Csize_t, n::Ref{Csize_t})
        (factor, Int(n[]))
    end
    finalize(f)
    constant, factors
end

function factor(p::FiniteFieldPolynomial{P}) where {P}
    out, n, c = Ref{Ptr{CFFFactors}}(C_NULL), Ref{Csize_t}(0), Ref{UInt64}(0)
    @capi_long sym_ffpoly_factor(p::Ptr{CFFPoly}, out::Ref{Ptr{CFFFactors}})
    f = FFFactors(out[])
    @capi sym_fffactors_len(f::Ptr{CFFFactors}, n::Ref{Csize_t})
    @capi sym_fffactors_constant(f::Ptr{CFFFactors}, c::Ref{UInt64})
    mult = Ref{Csize_t}(0)
    factors = map(1:Int(n[])) do i
        fac = @new_ffpoly P sym_fffactors_get(
            f::Ptr{CFFFactors}, (i - 1)::Csize_t, mult::Ref{Csize_t})
        (fac, Int(mult[]))
    end
    finalize(f)
    c[], factors
end

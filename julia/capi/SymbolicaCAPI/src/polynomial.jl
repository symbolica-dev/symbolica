# Multivariate polynomials over the rational numbers.

"""
    Polynomial

An immutable multivariate polynomial with rational coefficients, which is much faster to
compute with than an [`Expression`](@ref). Create it with [`to_polynomial`](@ref).
"""
mutable struct Polynomial
    @atomic ptr::Ptr{CPoly}

    global wrap_poly(ptr::Ptr{CPoly}) = finalizer(release!, new(ptr))
end

free_function(::Type{Polynomial}) = ptr_sym_poly_free[]
Base.cconvert(::Type{Ptr{CPoly}}, p::Polynomial) = p
Base.unsafe_convert(::Type{Ptr{CPoly}}, p::Polynomial) = handle(p)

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

"""
    to_polynomial(e; vars = nothing) -> Polynomial

Expand `e` to a polynomial. `vars` fixes the leading variables and their order, which matters
for `div` and `rem`. Non-polynomial parts such as `sin(x)` become additional variables.
"""
function to_polynomial(e::Number; vars = nothing)
    e = Expression(e)
    vars = vars === nothing ? Expression[] : Expression[v for v in vars]
    @new_poly sym_poly_from_atom(e::Ptr{CAtom}, vars::Ptr{Ptr{CAtom}}, length(vars)::Csize_t)
end
Polynomial(e::Number; vars = nothing) = to_polynomial(e; vars)

"Convert a polynomial to an expanded expression."
to_expression(p::Polynomial) = @new_atom sym_poly_to_atom(p::Ptr{CPoly}) true
Expression(p::Polynomial) = to_expression(p)

function format(p::Polynomial, latex::Bool)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_poly_to_string(p::Ptr{CPoly}, latex::Cint, out::Ref{Ptr{Cchar}})
    take_string(out)
end
Base.show(io::IO, p::Polynomial) = print(io, format(p, false))
Base.show(io::IO, ::MIME"text/latex", p::Polynomial) = print(io, "\$\$", to_latex(p), "\$\$")
to_latex(p::Polynomial) = format(p, true)

# Equality does not depend on the variable order, so neither may the hash.
function Base.:(==)(a::Polynomial, b::Polynomial)
    out = Ref{Cint}(0)
    @capi sym_poly_eq(a::Ptr{CPoly}, b::Ptr{CPoly}, out::Ref{Cint})
    out[] != 0
end
Base.hash(p::Polynomial, h::UInt) = hash(to_expression(p), hash(:SymbolicaPolynomial, h))

Base.zero(::Union{Polynomial, Type{Polynomial}}) = to_polynomial(0)
Base.one(::Union{Polynomial, Type{Polynomial}}) = to_polynomial(1)
Base.broadcastable(p::Polynomial) = Ref(p)

for (op, f) in ((:+, :sym_poly_add), (:-, :sym_poly_sub), (:*, :sym_poly_mul),
        (:div, :sym_poly_div), (:rem, :sym_poly_rem), (:gcd, :sym_poly_gcd))
    @eval begin
        Base.$op(a::Polynomial, b::Polynomial) = @new_poly $f(a::Ptr{CPoly}, b::Ptr{CPoly})
        Base.$op(a::Polynomial, b::Union{Integer, Rational}) = $op(a, to_polynomial(b))
        Base.$op(a::Union{Integer, Rational}, b::Polynomial) = $op(to_polynomial(a), b)
    end
end
Base.divrem(a::Polynomial, b::Polynomial) = (div(a, b), rem(a, b))
Base.:-(p::Polynomial) = @new_poly sym_poly_neg(p::Ptr{CPoly})
function Base.:^(p::Polynomial, n::Integer)
    0 <= n <= typemax(UInt32) ||
        throw(DomainError(n, "the power of a polynomial must be a nonnegative 32-bit integer"))
    @new_poly sym_poly_pow(p::Ptr{CPoly}, n::UInt32)
end
Base.literal_pow(::typeof(^), p::Polynomial, ::Val{n}) where {n} = p^n

"""
    content(p::Polynomial) -> Rational{BigInt}

The greatest common divisor of the coefficients.
"""
content(p::Polynomial) = Rational{BigInt}(@new_atom sym_poly_content(p::Ptr{CPoly}))

"Number of terms of a polynomial."
function nterms(p::Polynomial)
    out = Ref{Csize_t}(0)
    @capi sym_poly_nterms(p::Ptr{CPoly}, out::Ref{Csize_t})
    Int(out[])
end

"Variables of a polynomial, in the order that is used for division."
function variables(p::Polynomial)
    n = Ref{Csize_t}(0)
    @capi sym_poly_nvars(p::Ptr{CPoly}, n::Ref{Csize_t})
    [@new_atom(sym_poly_variable(p::Ptr{CPoly}, (i - 1)::Csize_t)) for i in 1:Int(n[])]
end

"""
    degree(p::Polynomial, var)

Degree in `var`, which is 0 if it does not occur.
"""
function degree(p::Polynomial, var::Symbolic)
    var, out = Expression(var), Ref{UInt32}(0)
    @capi sym_poly_degree(p::Ptr{CPoly}, var::Ptr{CAtom}, out::Ref{UInt32})
    Int(out[])
end

mutable struct Factors
    @atomic ptr::Ptr{CFactors}
    Factors(ptr) = finalizer(release!, new(ptr))
end
free_function(::Type{Factors}) = ptr_sym_factors_free[]
Base.cconvert(::Type{Ptr{CFactors}}, f::Factors) = f
Base.unsafe_convert(::Type{Ptr{CFactors}}, f::Factors) = handle(f)

"""
    factor(p::Polynomial) -> (constant::Rational{BigInt}, factors::Vector{Tuple{Polynomial, Int}})

Factor over the rational numbers into a constant and irreducible polynomials with their
multiplicities.
"""
function factor(p::Polynomial)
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

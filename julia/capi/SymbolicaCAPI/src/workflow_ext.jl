# Pattern conditions and rules (submodule `Patterns`), composable transformers (submodule
# `Transforms`), SciML-ready differentiable evaluators, graphs (submodule `SymGraphs`) and
# VEGAS numerical integration (submodule `Vegas`).

struct CCondition end
struct CTransformer end

# ============================================================================
# 1. Pattern conditions, rules and conditional replacement
# ============================================================================

"""
    Condition

A pattern-matching condition restricting wildcard matches. Build them with the functions of
[`Patterns`](@ref) (`is_type`, `is_literal`, `has_length`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`)
or inside [`@rule`](@ref), and combine them with `&`, `|` and `!`.
"""
mutable struct Condition
    @atomic ptr::Ptr{CCondition}

    global wrap_condition(ptr::Ptr{CCondition}) = finalizer(release!, new(ptr))
end

free_function(::Type{Condition}) = ptr_sym_condition_free[]
Base.deepcopy_internal(x::Condition, ::IdDict) = x
Base.cconvert(::Type{Ptr{CCondition}}, c::Condition) = c
Base.unsafe_convert(::Type{Ptr{CCondition}}, c::Condition) = handle(c)

Base.show(io::IO, ::Condition) = print(io, "Condition()")

macro new_condition(call)
    out = gensym()
    push!(call.args, :($out::Ref{Ptr{CCondition}}))
    esc(quote
        $out = Ref{Ptr{CCondition}}(C_NULL)
        @capi $call
        wrap_condition($out[])
    end)
end

Base.:&(a::Condition, b::Condition) =
    @new_condition sym_condition_and(a::Ptr{CCondition}, b::Ptr{CCondition})
Base.:|(a::Condition, b::Condition) =
    @new_condition sym_condition_or(a::Ptr{CCondition}, b::Ptr{CCondition})
Base.:!(a::Condition) =
    @new_condition sym_condition_not(a::Ptr{CCondition})

function _atom_type_code(kind::Symbol)
    i = findfirst(==(kind), ATOM_TYPES)
    i === nothing && throw(ArgumentError(
        "unknown atom type :$kind; expected one of :num, :var, :add, :mul, :pow, :fun"))
    Cint(i - 1)
end

function _condition_is_type(wild::Symbolic, kind::Symbol)
    w = Expression(wild)
    code = _atom_type_code(kind)
    @new_condition sym_condition_req_type(w::Ptr{CAtom}, code::Cint)
end

function _condition_is_literal(wild::Symbolic)
    w = Expression(wild)
    @new_condition sym_condition_req_lit(w::Ptr{CAtom})
end

function _condition_has_length(wild::Symbolic, min_len::Integer,
        max_len::Union{Integer, Nothing})
    min_len >= 0 || throw(ArgumentError("min_len must be non-negative"))
    if max_len !== nothing && max_len < min_len
        throw(ArgumentError("max_len must be at least min_len"))
    end
    w = Expression(wild)
    has_max = max_len !== nothing
    max_val = has_max ? Csize_t(max_len) : Csize_t(0)
    @new_condition sym_condition_req_len(
        w::Ptr{CAtom}, Csize_t(min_len)::Csize_t, max_val::Csize_t, Cint(has_max)::Cint)
end

# The relation codes are part of the ABI: ==, !=, <, <=, >, >=.
function _condition_relation(lhs::Number, rhs::Number, relation::Integer)
    a, b = Expression(lhs), Expression(rhs)
    @new_condition sym_condition_relation(a::Ptr{CAtom}, b::Ptr{CAtom}, Cint(relation)::Cint)
end

"""
    Patterns

Builders of pattern [`Condition`](@ref)s, which restrict the values of wildcards:

- `is_type(w, kind)`: `w` is of the AST kind `:num`, `:var`, `:add`, `:mul`, `:pow` or `:fun`,
  or of the Julia type `Number`, `Sym` or `Function` (a call).
- `is_literal(w)`: `w` only matches itself literally.
- `has_length(w, min, max = nothing)`: `w` matches between `min` and `max` terms, factors or
  arguments (inclusive; no upper bound for `max = nothing`).
- `eq(a, b)`, `ne(a, b)`, `lt(a, b)`, `le(a, b)`, `gt(a, b)`, `ge(a, b)`: a relation between
  `a` and `b` after substituting the wildcards. Either side can be any number or expression.

Combine conditions with `&`, `|` and `!`. Inside [`@rule`](@ref), these functions and the
operators `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||` and `!` are available without
qualification, and `w isa T` is `is_type(w, T)`.
"""
module Patterns

using ..SymbolicaCAPI: Condition, Symbolic, Sym, _condition_is_type, _condition_is_literal,
    _condition_has_length, _condition_relation

export is_type, is_literal, has_length, eq, ne, lt, le, gt, ge
# Qualified only (`Patterns.Condition`): exporting it would clash with `Base.Condition`.
@static if VERSION >= v"1.11"
    eval(Expr(:public, :Condition))
end

"""
    is_type(wild, kind::Symbol) -> Condition
    is_type(wild, T::Type) -> Condition

Restrict `wild` to expressions of the AST kind `:num`, `:var`, `:add`, `:mul`, `:pow` or `:fun`.

The kinds of atoms that are Julia types can also be given as a type: `Number` (`:num`), `Sym`
(`:var`) and `Function` (`:fun`, a function call). In [`@rule`](@ref), `w isa T` is
`is_type(w, T)`, as in `@rule f(n_) => n_^2 when n_ isa Number && n_ > 2`. Narrower number
types such as `Integer` throw an `ArgumentError`, as Symbolica only distinguishes numbers from
other atoms.
"""
is_type(wild::Symbolic, kind::Symbol) = _condition_is_type(wild, kind)
is_type(wild::Symbolic, ::Type{Number}) = is_type(wild, :num)
is_type(wild::Symbolic, ::Type{Sym}) = is_type(wild, :var)
is_type(wild::Symbolic, ::Type{Function}) = is_type(wild, :fun)
is_type(::Symbolic, T::Type) = throw(ArgumentError(
    "unsupported type $T in a pattern condition; expected Number, Sym, Function or one of " *
    ":num, :var, :add, :mul, :pow, :fun"))

"""
    is_literal(wild) -> Condition

Restrict `wild` to match only itself literally.
"""
is_literal(wild::Symbolic) = _condition_is_literal(wild)

"""
    has_length(wild, min_len, max_len = nothing) -> Condition

Restrict `wild` to match between `min_len` and `max_len` terms, factors or arguments
(inclusive). There is no upper bound if `max_len === nothing`.
"""
has_length(wild::Symbolic, min_len::Integer, max_len::Union{Integer, Nothing} = nothing) =
    _condition_has_length(wild, min_len, max_len)

for (f, code, description) in ((:eq, 0, "equal to"), (:ne, 1, "not equal to"),
        (:lt, 2, "less than"), (:le, 3, "less than or equal to"), (:gt, 4, "greater than"),
        (:ge, 5, "greater than or equal to"))
    @eval begin
        @doc $"""
            $f(a, b) -> Condition

        Require `a` to be $description `b` after substituting the wildcards. Either side can be
        a number or an expression.
        """ $f(a::Number, b::Number) = _condition_relation(a, b, $code)
    end
end

end # module Patterns

"""
    Rule(pattern, rhs, condition = nothing)
    Rule(pattern => rhs, condition = nothing)

A pattern replacement rule with an optional [`Condition`](@ref). Usually constructed with
[`@rule`](@ref).
"""
struct Rule
    pattern::Expression
    rhs::Expression
    condition::Union{Condition, Nothing}
end

Rule(pattern::Number, rhs::Number, condition::Union{Condition, Nothing} = nothing) =
    Rule(Expression(pattern), Expression(rhs), condition)
Rule(pair::Pair, condition::Union{Condition, Nothing} = nothing) =
    Rule(first(pair), last(pair), condition)
Base.deepcopy_internal(x::Rule, ::IdDict) = x

function Base.show(io::IO, r::Rule)
    print(io, r.pattern, " => ", r.rhs)
    r.condition !== nothing && print(io, " when <Condition>")
end

const _RELATIONS = Dict{Symbol, Symbol}(:(==) => :eq, :!= => :ne, :≠ => :ne, :< => :lt,
    :<= => :le, :≤ => :le, :> => :gt, :>= => :ge, :≥ => :ge)
const _PATTERN_BUILDERS = (:is_type, :is_literal, :has_length, :eq, :ne, :lt, :le, :gt, :ge)

# The relation `op(a, b)` between already evaluated operands.
_lower_relation(op, a, b) = op isa Symbol && haskey(_RELATIONS, op) ?
    Expr(:call, GlobalRef(Patterns, _RELATIONS[op]), a, b) : Expr(:call, esc(op), a, b)

# Lower the condition of `@rule` to `Condition`-building calls. Anything else is user code
# that must evaluate to a `Condition`.
function _lower_condition(ex)
    ex isa Expr || return esc(ex)
    if ex.head === :&& && length(ex.args) == 2
        return Expr(:call, GlobalRef(Base, :&), map(_lower_condition, ex.args)...)
    elseif ex.head === :|| && length(ex.args) == 2
        return Expr(:call, GlobalRef(Base, :|), map(_lower_condition, ex.args)...)
    elseif ex.head === :comparison
        # `a < b <= c` is `(a < b) & (b <= c)`, with every operand evaluated once, in order.
        operands = ex.args[1:2:end]
        names = [gensym("operand") for _ in operands]
        bindings = [:($n = $(esc(o))) for (n, o) in zip(names, operands)]
        terms = [_lower_relation(ex.args[2i], names[i], names[i + 1])
                 for i in 1:(length(operands) - 1)]
        combined = foldl((a, b) -> Expr(:call, GlobalRef(Base, :&), a, b), terms)
        return Expr(:let, Expr(:block), Expr(:block, bindings..., combined))
    elseif ex.head === :call
        f, args = ex.args[1], ex.args[2:end]
        if f in (:&, :|) || (f === :! && length(args) == 1)
            return Expr(:call, GlobalRef(Base, f), map(_lower_condition, args)...)
        elseif f isa Symbol && haskey(_RELATIONS, f) && length(args) == 2
            return Expr(:call, GlobalRef(Patterns, _RELATIONS[f]), map(esc, args)...)
        elseif f === :isa && length(args) == 2
            return Expr(:call, GlobalRef(Patterns, :is_type), map(esc, args)...)
        elseif f in _PATTERN_BUILDERS
            return Expr(:call, GlobalRef(Patterns, f), map(esc, args)...)
        end
    end
    esc(ex)
end

function _rule_pair(ex)
    Meta.isexpr(ex, :call, 3) && ex.args[1] === :(=>) ||
        throw(ArgumentError("@rule expects `pat => rhs`, `pat => rhs when cond` or " *
                            "`@rule(pat => rhs, cond)`"))
    esc(ex.args[2]), esc(ex.args[3])
end

# The condition of `@rule` must be a `Condition`: `nothing`, `true`, ... are rejected rather
# than turned into an unconditional rule.
_rule_condition(c::Condition) = c
_rule_condition(c) = throw(ArgumentError(
    "the condition of @rule must evaluate to a Condition, got $(repr(c)) of type " *
    "$(typeof(c)); use `@rule pat => rhs` for a rule without a condition"))

"""
    @rule pat => rhs
    @rule pat => rhs when cond
    @rule(pat => rhs, cond)

Construct a [`Rule`](@ref) for [`replace`](@ref) and [`Transforms.replace`](@ref).

In `cond`, comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` (also chained, with every operand
evaluated once), the builders `is_type`, `is_literal`, `has_length`, `eq`, `ne`, `lt`, `le`,
`gt` and `ge` of [`Patterns`](@ref), type tests `w isa T` (`is_type(w, T)` for `T` one of
`Number`, `Sym` and `Function`), and `&&`, `||`, `!`, `&` and `|` are turned into a
[`Condition`](@ref); other code must evaluate to a `Condition` (anything else, such as
`nothing` or `true`, is an `ArgumentError`). Numbers can be compared directly.

```julia
@syms f x n_
r = @rule f(n_) => n_^2 when n_ isa Number && n_ > 2
replace(f(1) + f(3) + f(x), r) # f(1) + 9 + f(x)
```
"""
macro rule(ex)
    pattern, rhs = _rule_pair(ex)
    :($Rule($pattern, $rhs, nothing))
end

macro rule(ex, cond)
    pattern, rhs = _rule_pair(ex)
    :($Rule($pattern, $rhs, $_rule_condition($(_lower_condition(cond)))))
end

macro rule(ex, keyword, cond)
    keyword === :when ||
        throw(ArgumentError("@rule expects `pat => rhs when cond`, got keyword `$keyword`"))
    pattern, rhs = _rule_pair(ex)
    :($Rule($pattern, $rhs, $_rule_condition($(_lower_condition(cond)))))
end

function replace_cond(e::Symbolic, pat::Number, rhs::Number,
        cond::Union{Condition, Nothing}, repeat::Bool)
    e, pat, rhs = Expression(e), Expression(pat), Expression(rhs)
    changed = Ref{Cint}(0)
    if cond === nothing
        return @new_atom sym_atom_replace_cond(
            e::Ptr{CAtom}, pat::Ptr{CAtom}, rhs::Ptr{CAtom},
            C_NULL::Ptr{CCondition}, Cint(repeat)::Cint, changed::Ref{Cint}) true
    else
        return @new_atom sym_atom_replace_cond(
            e::Ptr{CAtom}, pat::Ptr{CAtom}, rhs::Ptr{CAtom},
            cond::Ptr{CCondition}, Cint(repeat)::Cint, changed::Ref{Cint}) true
    end
end

"""
    replace(e, pattern => rhs; condition = nothing, repeat = false)
    replace(e, rules::Rule...; repeat = false)
    replace(e, rules::AbstractVector{Rule}; repeat = false)

Replace the matches of patterns whose wildcards satisfy a [`Condition`](@ref). Several
rules are applied one after the other.
"""
function Base.replace(e::Symbolic, rule::Pair;
        condition::Union{Condition, Nothing} = nothing, repeat::Bool = false)
    if condition === nothing
        return replace_all(e, (rule,), repeat)
    end
    replace_cond(e, first(rule), last(rule), condition, repeat)
end

Base.replace(e::Symbolic, rule::Rule; repeat::Bool = false) =
    replace_cond(e, rule.pattern, rule.rhs, rule.condition, repeat)

Base.replace(e::Symbolic, r1::Rule, r2::Rule, rules::Rule...; repeat::Bool = false) =
    replace_rules(e, (r1, r2, rules...), repeat)

Base.replace(e::Symbolic, rules::AbstractVector{Rule}; repeat::Bool = false) =
    replace_rules(e, rules, repeat)

function replace_rules(e::Symbolic, rules, repeat::Bool)
    cur = Expression(e)
    while true
        prev = cur
        for r in rules
            cur = replace_cond(cur, r.pattern, r.rhs, r.condition, false)
        end
        (repeat && cur != prev) || return cur
    end
end

# ============================================================================
# 2. Composable transformers
# ============================================================================

"""
    Transformer()

A composable chain of symbolic transformations that runs inside Symbolica. `Transformer()`
is the identity; build steps with the functions of [`Transforms`](@ref).

A transformer is callable, `t(e)` or `e |> t`, composes as `t2 ∘ t1` (run `t1`, then `t2`),
and `t^n` runs `t` `n` times.
"""
mutable struct Transformer
    @atomic ptr::Ptr{CTransformer}

    global wrap_transformer(ptr::Ptr{CTransformer}) = finalizer(release!, new(ptr))

    function Transformer()
        out = Ref{Ptr{CTransformer}}(C_NULL)
        @capi sym_transformer_new(out::Ref{Ptr{CTransformer}})
        wrap_transformer(out[])
    end
end

free_function(::Type{Transformer}) = ptr_sym_transformer_free[]
Base.deepcopy_internal(x::Transformer, ::IdDict) = _refuse_deepcopy(x)
Base.cconvert(::Type{Ptr{CTransformer}}, t::Transformer) = t
Base.unsafe_convert(::Type{Ptr{CTransformer}}, t::Transformer) = handle(t)
Base.show(io::IO, ::Transformer) = print(io, "Transformer()")

# Steps are appended to a new transformer, which is not shared, so that transformers are
# immutable once they are returned.

function _push_expand!(t::Transformer, var::Union{VarLike, Nothing})
    if var === nothing
        @capi sym_transformer_push_expand(t::Ptr{CTransformer}, C_NULL::Ptr{CAtom})
    else
        v = Expression(_as_var(var))
        @capi sym_transformer_push_expand(t::Ptr{CTransformer}, v::Ptr{CAtom})
    end
    t
end

for (f, c) in ((:_push_collect!, :sym_transformer_push_collect),
        (:_push_collect_symbol!, :sym_transformer_push_collect_symbol),
        (:_push_apart!, :sym_transformer_push_apart),
        (:_push_derivative!, :sym_transformer_push_derivative))
    @eval function $f(t::Transformer, var::VarLike)
        v = Expression(_as_var(var))
        @capi $c(t::Ptr{CTransformer}, v::Ptr{CAtom})
        t
    end
end

for (f, c) in ((:_push_factor!, :sym_transformer_push_factor),
        (:_push_together!, :sym_transformer_push_together),
        (:_push_cancel!, :sym_transformer_push_cancel))
    @eval function $f(t::Transformer)
        @capi $c(t::Ptr{CTransformer})
        t
    end
end

function _push_replace!(t::Transformer, pat::Number, rhs::Number,
        condition::Union{Condition, Nothing}, repeat::Bool)
    p, r = Expression(pat), Expression(rhs)
    if condition === nothing
        @capi sym_transformer_push_replace(t::Ptr{CTransformer}, p::Ptr{CAtom}, r::Ptr{CAtom},
            C_NULL::Ptr{CCondition}, Cint(repeat)::Cint)
    else
        @capi sym_transformer_push_replace(t::Ptr{CTransformer}, p::Ptr{CAtom}, r::Ptr{CAtom},
            condition::Ptr{CCondition}, Cint(repeat)::Cint)
    end
    t
end

function _push_repeat!(t::Transformer, sub::Transformer)
    @capi sym_transformer_push_repeat(t::Ptr{CTransformer}, sub::Ptr{CTransformer})
    t
end

function (t::Transformer)(e::Symbolic)
    e = Expression(e)
    @new_atom sym_transformer_execute(t::Ptr{CTransformer}, e::Ptr{CAtom}) true
end
(t::Transformer)(x::Number) = t(Expression(x))

"""
    t2 ∘ t1 -> Transformer

Compose two transformers into a single native chain that executes `t1` followed by `t2`.
"""
function Base.:∘(t2::Transformer, t1::Transformer)
    out = Ref{Ptr{CTransformer}}(C_NULL)
    @capi sym_transformer_concat(
        t1::Ptr{CTransformer}, t2::Ptr{CTransformer}, out::Ref{Ptr{CTransformer}})
    wrap_transformer(out[])
end

"""
    t^n -> Transformer

Run `t` `n` times; `t^0` is the identity `Transformer()`. See [`Transforms.repeat`](@ref) to
repeat until the expression stops changing.
"""
function Base.:^(t::Transformer, n::Integer)
    n >= 0 || throw(DomainError(n, "a transformer can only be repeated a nonnegative number of times"))
    n == 0 && return Transformer()
    result = t
    for _ in 2:n
        result = t ∘ result
    end
    result
end
Base.literal_pow(::typeof(^), t::Transformer, ::Val{n}) where {n} = t^n

"""
    Transforms

Constructors of [`Transformer`](@ref) steps. Each returns a new transformer, so that they
compose with `∘`, [`Transforms.pipeline`](@ref) and `|>`:

```julia
pipe = Transforms.collect(x) ∘ Transforms.expand()
pipe = Transforms.pipeline(Transforms.expand(), Transforms.collect(x))
e |> Transforms.expand() |> Transforms.collect(x)
```

The functions are `expand(var = nothing)`, `collect(var)`, `collect_symbol(sym)`, `factor()`,
`together()`, `cancel()`, `apart(var)`, `derivative(var)`, `replace(pat => rhs)`,
`replace(rule)`, `repeat(t)` and `pipeline(steps...)`. As several of these names are also
functions of `Base` or `SymbolicaCAPI`, they are not exported: qualify them with
`Transforms.`. Variables can also be Julia `Symbol`s, as in `Transforms.collect(:x)`.
"""
module Transforms

using ..SymbolicaCAPI: Transformer, Rule, Condition, Symbolic, VarLike, _push_expand!,
    _push_collect!, _push_collect_symbol!, _push_factor!, _push_together!, _push_cancel!, _push_apart!,
    _push_derivative!, _push_replace!, _push_repeat!

"Expand products and powers, fully or only in `var`."
expand(var::Union{VarLike, Nothing} = nothing) = _push_expand!(Transformer(), var)

"Expand and collect the powers of the variable or function `var`."
collect(var::VarLike) = _push_collect!(Transformer(), var)

"Collect all occurrences of the symbol `sym`, also as a function name."
collect_symbol(sym::VarLike) = _push_collect_symbol!(Transformer(), sym)

"Factor over the rational numbers."
factor() = _push_factor!(Transformer())

"Write over a common denominator."
together() = _push_together!(Transformer())

"Cancel common factors of numerators and denominators."
cancel() = _push_cancel!(Transformer())

"Partial fraction decomposition in `var`."
apart(var::VarLike) = _push_apart!(Transformer(), var)

"Derivative with respect to `var`."
derivative(var::VarLike) = _push_derivative!(Transformer(), var)

"""
    replace(pattern => rhs; condition = nothing, repeat = false) -> Transformer
    replace(rule::Rule; repeat = false) -> Transformer
    replace(pattern, rhs; condition = nothing, repeat = false) -> Transformer

Replace the matches of a pattern, possibly under a [`Condition`](@ref) and until nothing
matches anymore.
"""
replace(pattern::Number, rhs::Number; condition::Union{Condition, Nothing} = nothing,
    repeat::Bool = false) = _push_replace!(Transformer(), pattern, rhs, condition, repeat)
replace(rule::Pair; condition::Union{Condition, Nothing} = nothing, repeat::Bool = false) =
    replace(first(rule), last(rule); condition, repeat)
function replace(rule::Rule; condition::Union{Condition, Nothing} = nothing,
        repeat::Bool = false)
    condition === nothing ||
        throw(ArgumentError("the condition of a Rule is part of the rule"))
    replace(rule.pattern, rule.rhs; condition = rule.condition, repeat)
end

"Repeat `t` until the expression stops changing."
repeat(t::Transformer) = _push_repeat!(Transformer(), t)

"""
    pipeline(steps::Transformer...) -> Transformer

Run `steps` from left to right: `pipeline(a, b, c) == c ∘ b ∘ a`.
"""
pipeline(steps::Transformer...) =
    isempty(steps) ? Transformer() : foldl((done, next) -> next ∘ done, steps)

end # module Transforms

# ============================================================================
# 3. SciML-ready compiled and differentiable evaluators
# ============================================================================

# Scratch buffers for packing the inputs of the SciML ODE right-hand side without allocation.
# A buffer is borrowed exclusively for one call, so that reentrant calls (an input vector whose
# `getindex` evaluates another evaluator, a task switch, ...) can never share or resize it: a
# call that finds the pool empty allocates a new buffer, which is pooled when it is returned.
struct _ScratchPool
    lock::Threads.SpinLock
    free::Vector{Vector{Float64}}
end
_ScratchPool() = _ScratchPool(Threads.SpinLock(), Vector{Float64}[])

const _ODE_IN_SCRATCH = _ScratchPool()
const _ODE_OUT_SCRATCH = _ScratchPool()

# A buffer of length at least `n`, owned by the caller until `_release_scratch!`.
@inline function _acquire_scratch!(pool::_ScratchPool, n::Int)
    lock(pool.lock)
    buf = isempty(pool.free) ? nothing : pop!(pool.free)
    unlock(pool.lock)
    buf === nothing && return Vector{Float64}(undef, n)
    length(buf) < n && resize!(buf, n)
    buf
end

@inline function _release_scratch!(pool::_ScratchPool, buf::Vector{Float64})
    lock(pool.lock)
    length(pool.free) < 2 * Threads.maxthreadid() && push!(pool.free, buf)
    unlock(pool.lock)
    nothing
end

# The parameter object `p` of SciML: `nothing`, `SciMLBase.NullParameters()` (matched by name,
# to avoid the dependency) and the empty tuple have no parameters.
_is_null_parameters(p) = nameof(typeof(p)) === :NullParameters

@inline _ode_param_len(::Nothing) = 0
@inline _ode_param_len(::Real) = 1
@inline _ode_param_len(p::AbstractVector) = length(p)
@inline _ode_param_len(p::Tuple) = length(p)
@inline _ode_param_len(p::NamedTuple) = length(p)
@inline _ode_param_len(p) = _is_null_parameters(p) ? 0 : _unsupported_ode_parameters(p)

@noinline _unsupported_ode_parameters(p) = throw(ArgumentError(
    "unsupported ODE parameters of type $(typeof(p)): use `nothing`, a real number, or a " *
    "vector, tuple or named tuple of real numbers"))

# How the inputs of an evaluator with `nin` inputs are packed from `u` (length `nu`), `np`
# parameters and `t`: 0 = (u...), 1 = (u..., p...), 2 = (u..., p..., t), 3 = (u..., t).
# The `StaticArrays` extension follows the same rules.
@inline function _ode_mode(nin::Int, nu::Int, np::Int)
    nin == nu && return 0
    np > 0 && nin == nu + np && return 1
    nin == nu + np + 1 && return 2
    np > 0 && nin == nu + 1 && return 3
    _ode_mismatch(nin, nu, np)
end

@noinline _ode_mismatch(nin, nu, np) = throw(DimensionMismatch(
    "a CompiledEvaluator with $nin inputs is incompatible with length(u) = $nu, $np " *
    "parameters and t"))

@inline _pack_ode_params!(buf::Vector{Float64}, offset::Int, ::Nothing) = offset
@inline function _pack_ode_params!(buf::Vector{Float64}, offset::Int, p::Real)
    @inbounds buf[offset + 1] = Float64(p)
    offset + 1
end
@inline function _pack_ode_params!(buf::Vector{Float64}, offset::Int,
        p::Union{AbstractVector, Tuple, NamedTuple})
    k = offset
    @inbounds for v in p
        v isa Real || _unsupported_ode_parameters(p)
        k += 1
        buf[k] = Float64(v)
    end
    k
end
@inline _pack_ode_params!(buf::Vector{Float64}, offset::Int, ::Any) = offset

"""
    (cev::CompiledEvaluator)(du, u, p, t) -> du

SciML `ODEProblem` in-place right-hand side interface. The inputs are packed according to
`cev.n_params`, checked in this order:
- `(u...)` when `n_params == length(u)` (`p` and `t` are ignored),
- `(u..., p...)` when `n_params == length(u) + length(p)` (`length(p) > 0`),
- `(u..., p..., t)` when `n_params == length(u) + length(p) + 1`,
- `(u..., t)` when `n_params == length(u) + 1` (`length(p) > 0`).

`p` is `nothing`, `SciMLBase.NullParameters()` (no parameters), a real number (one
parameter), or a vector, tuple or named tuple of real numbers. Any other `p` is an
`ArgumentError` unless it is ignored. The out-of-place form `cev(u::SVector, p, t)` of the
`StaticArrays` extension uses the same rules.
"""
function (cev::CompiledEvaluator)(du::AbstractVector{Float64}, u::AbstractVector{Float64}, p, t)
    nu = length(u)
    length(du) == cev.n_outputs || throw(DimensionMismatch(
        "expected du of length $(cev.n_outputs), got $(length(du))"))

    if cev.n_params == nu && du isa DenseVector{Float64} && u isa DenseVector{Float64} &&
            !Base.mightalias(du, u)
        unsafe_evaluate!(du, cev, u, 1)
        return du
    end

    mode = cev.n_params == nu ? 0 : _ode_mode(cev.n_params, nu, _ode_param_len(p))

    buf = _acquire_scratch!(_ODE_IN_SCRATCH, cev.n_params)
    try
        @inbounds for i in 1:nu
            buf[i] = u[i]
        end
        if mode == 1
            _pack_ode_params!(buf, nu, p)
        elseif mode == 2
            k = _pack_ode_params!(buf, nu, p)
            @inbounds buf[k + 1] = Float64(t)
        elseif mode == 3
            @inbounds buf[nu + 1] = Float64(t)
        end

        if du isa DenseVector{Float64}
            unsafe_evaluate!(du, cev, buf, 1)
        else
            out = _acquire_scratch!(_ODE_OUT_SCRATCH, cev.n_outputs)
            try
                unsafe_evaluate!(out, cev, buf, 1)
                copyto!(du, firstindex(du), out, 1, cev.n_outputs)
            finally
                _release_scratch!(_ODE_OUT_SCRATCH, out)
            end
        end
    finally
        _release_scratch!(_ODE_IN_SCRATCH, buf)
    end
    du
end


"""
    DifferentiableEvaluator(expressions, params; optimization_level = 3, cores = 1)
        -> DifferentiableEvaluator{NIn, NOut, NJac}

Bundles a SymJIT-compiled [`CompiledEvaluator`](@ref) for `expressions` with a SymJIT-compiled
symbolic Jacobian evaluator (`J[i, j] = ∂expressions[i] / ∂params[j]`). It is evaluated like
any [`AbstractEvaluator`](@ref), also over the complex numbers, and [`jacobian`](@ref) and
[`value_and_jacobian`](@ref) give the derivatives. Integrates with the `ChainRulesCore`,
`ForwardDiff`, and `StaticArrays` package extensions.
"""
struct DifferentiableEvaluator{NIn, NOut, NJac} <: AbstractEvaluator
    value::CompiledEvaluator{NIn, NOut}
    jacobian::CompiledEvaluator{NIn, NJac}

    function DifferentiableEvaluator(exprs::AbstractVector, params::AbstractVector;
            optimization_level::Integer = 3, cores::Integer = 1)
        exprs_vec = Expression[exprs...]
        params_vec = Expression[Expression(p) for p in params]
        isempty(exprs_vec) && throw(ArgumentError("at least one expression is required"))
        isempty(params_vec) && throw(ArgumentError("at least one parameter is required"))
        m, n = length(exprs_vec), length(params_vec)
        # Store Jacobian entries in Julia column-major order so `reshape(v, m, n)` is zero-copy.
        jac_exprs = Vector{Expression}(undef, m * n)
        idx = 0
        for j in 1:n
            p = params_vec[j]
            for i in 1:m
                idx += 1
                jac_exprs[idx] = derivative(exprs_vec[i], p)
            end
        end
        val_ev = Evaluator(exprs_vec, params_vec; optimization_level, cores)
        jac_ev = Evaluator(jac_exprs, params_vec; optimization_level, cores)
        val_c = compile(val_ev; optimization_level)
        jac_c = compile(jac_ev; optimization_level)
        new{n, m, m * n}(val_c, jac_c)
    end
end

DifferentiableEvaluator(e::Number, params::AbstractVector;
        optimization_level::Integer = 3, cores::Integer = 1) =
    DifferentiableEvaluator(Expression[e], params; optimization_level, cores)

@inline function Base.getproperty(de::DifferentiableEvaluator{NIn, NOut}, name::Symbol) where {NIn, NOut}
    name === :n_params && return NIn
    name === :n_outputs && return NOut
    getfield(de, name)
end
Base.propertynames(::DifferentiableEvaluator) = (:value, :jacobian, :n_params, :n_outputs)
Base.deepcopy_internal(x::DifferentiableEvaluator, ::IdDict) = x

@inline n_params(::DifferentiableEvaluator{NIn}) where {NIn} = NIn
@inline n_outputs(::DifferentiableEvaluator{NIn, NOut}) where {NIn, NOut} = NOut

Base.show(io::IO, de::DifferentiableEvaluator) =
    print(io, "DifferentiableEvaluator(", n_params(de), " parameters, ", n_outputs(de), " outputs)")

# Values are those of the compiled value evaluator.
unsafe_evaluate!(out::DenseArray, de::DifferentiableEvaluator, inputs::DenseArray, samples::Int) =
    unsafe_evaluate!(out, de.value, inputs, samples)
evaluate(de::DifferentiableEvaluator, x::Tuple{Vararg{Number}}) = evaluate(de.value, x)
evaluate(::Type{T}, de::DifferentiableEvaluator, x::Tuple{Vararg{Number}}) where {
    T <: EvalNumber} = evaluate(T, de.value, x)

"""
    jacobian(de::DifferentiableEvaluator, x) -> Matrix

The `(n_outputs, n_params)` Jacobian matrix of `de` at the point `x` (a vector or tuple), in
`Float64` for real and in `ComplexF64` for complex inputs.
"""
jacobian(de::DifferentiableEvaluator, x::AbstractVector{<:Number}) =
    reshape(evaluate(de.jacobian, x), n_outputs(de), n_params(de))
jacobian(de::DifferentiableEvaluator, x::Tuple{Vararg{Number}}) =
    reshape([evaluate(de.jacobian, x)...], n_outputs(de), n_params(de))

"In-place version of [`jacobian`](@ref) writing into `J` of size `(n_outputs, n_params)`."
function jacobian!(J::DenseMatrix{T}, de::DifferentiableEvaluator,
        x::DenseVector{T}) where {T <: EvalNumber}
    size(J) == (n_outputs(de), n_params(de)) || throw(DimensionMismatch(
        "expected J of size $((n_outputs(de), n_params(de))), got $(size(J))"))
    evaluate!(vec(J), de.jacobian, x)
    J
end

"Evaluate both `(value, jacobian)` of `de` at `x`."
value_and_jacobian(de::DifferentiableEvaluator, x::Union{AbstractVector{<:Number}, Tuple}) =
    (evaluate(de.value, x), jacobian(de, x))

"In-place version of [`value_and_jacobian`](@ref)."
function value_and_jacobian!(y::DenseVector{T}, J::DenseMatrix{T},
        de::DifferentiableEvaluator, x::DenseVector{T}) where {T <: EvalNumber}
    evaluate!(y, de.value, x)
    jacobian!(J, de, x)
    (y, J)
end

Base.broadcastable(x::Union{Condition, Rule, Transformer}) = Ref(x)

# ============================================================================
# 4. Graphs
# ============================================================================

"""
    SymGraphs

Multigraphs with integer node and edge labels: [`SymGraphs.SymGraph`](@ref) (also
`SymGraphs.Graph`), `add_node!`, `add_edge!`, `nnodes`, `nedges`, `nloops`, `is_connected`,
`is_isomorphic`, `canonicalize`, `to_dot` and `to_mermaid`.

With the `Graphs` package extension, `SymGraph(g)` converts a `Graphs.AbstractGraph`, and
`is_isomorphic` and `canonicalize` accept them. `SymbolicaCAPI` exports [`degree`](@ref) (of
polynomials), which clashes with `Graphs.degree` when both packages are loaded with `using`:
write `Graphs.degree(g, v)` for the degree of a vertex.
"""
module SymGraphs

using ..SymbolicaCAPI: @capi, @capi_long, check, release!, handle, take_string,
    _refuse_deepcopy, ptr_sym_graph_new, ptr_sym_graph_add_node, ptr_sym_graph_add_edge, ptr_sym_graph_counts,
    ptr_sym_graph_is_connected, ptr_sym_graph_is_isomorphic, ptr_sym_graph_canonize,
    ptr_sym_graph_to_dot, ptr_sym_graph_to_mermaid, ptr_sym_graph_free
import ..SymbolicaCAPI: free_function

export SymGraph, Graph, add_node!, add_edge!, nnodes, nedges, nloops, is_connected,
    is_isomorphic, canonicalize, to_dot, to_mermaid

struct CGraph end

"""
    SymGraph()
    Graph()

A multigraph with integer node and edge labels, supporting directed and undirected edges,
self-loops, isomorphism testing, and McKay canonical labeling. Node and edge indices returned
and accepted in Julia are 1-based.
"""
mutable struct SymGraph
    @atomic ptr::Ptr{CGraph}

    global wrap_graph(ptr::Ptr{CGraph}) = finalizer(release!, new(ptr))

    function SymGraph()
        out = Ref{Ptr{CGraph}}(C_NULL)
        @capi sym_graph_new(out::Ref{Ptr{CGraph}})
        wrap_graph(out[])
    end
end

const Graph = SymGraph

free_function(::Type{SymGraph}) = ptr_sym_graph_free[]
Base.deepcopy_internal(x::SymGraph, ::IdDict) = _refuse_deepcopy(x)
Base.cconvert(::Type{Ptr{CGraph}}, g::SymGraph) = g
Base.unsafe_convert(::Type{Ptr{CGraph}}, g::SymGraph) = handle(g)
Base.broadcastable(g::SymGraph) = Ref(g)

"Add a node with integer label `data` and return its 1-based node index."
function add_node!(g::SymGraph, data::Integer = 0)
    idx = Ref{Csize_t}(0)
    @capi sym_graph_add_node(g::Ptr{CGraph}, Int64(data)::Int64, idx::Ref{Csize_t})
    Int(idx[]) + 1
end

"Add an edge between 1-based nodes `u` and `v` and return its 1-based edge index."
function add_edge!(g::SymGraph, u::Integer, v::Integer;
        directed::Bool = false, data::Integer = 0)
    u >= 1 && v >= 1 || throw(ArgumentError("node indices must be >= 1"))
    idx = Ref{Csize_t}(0)
    @capi sym_graph_add_edge(g::Ptr{CGraph}, Csize_t(u - 1)::Csize_t, Csize_t(v - 1)::Csize_t,
        Cint(directed)::Cint, Int64(data)::Int64, idx::Ref{Csize_t})
    Int(idx[]) + 1
end

function _graph_counts(g::SymGraph)
    n, e, l = Ref{Csize_t}(0), Ref{Csize_t}(0), Ref{Csize_t}(0)
    @capi sym_graph_counts(g::Ptr{CGraph}, n::Ref{Csize_t}, e::Ref{Csize_t}, l::Ref{Csize_t})
    (Int(n[]), Int(e[]), Int(l[]))
end

"Number of nodes in `g`."
nnodes(g::SymGraph) = _graph_counts(g)[1]
"Number of edges in `g`."
nedges(g::SymGraph) = _graph_counts(g)[2]
"Number of independent loops in `g`."
nloops(g::SymGraph) = _graph_counts(g)[3]

"Whether `g` is connected."
function is_connected(g::SymGraph)
    out = Ref{Cint}(0)
    @capi sym_graph_is_connected(g::Ptr{CGraph}, out::Ref{Cint})
    out[] != 0
end

"Whether `a` and `b` are isomorphic graphs."
function is_isomorphic(a::SymGraph, b::SymGraph)
    out = Ref{Cint}(0)
    @capi_long sym_graph_is_isomorphic(a::Ptr{CGraph}, b::Ptr{CGraph}, out::Ref{Cint})
    out[] != 0
end

"""
    canonicalize(g::SymGraph) -> (graph::SymGraph, aut_size::BigInt)

Compute the canonical form of `g` and the size of its automorphism group.
"""
function canonicalize(g::SymGraph)
    out_g = Ref{Ptr{CGraph}}(C_NULL)
    out_aut = Ref{Ptr{Cchar}}(C_NULL)
    @capi_long sym_graph_canonize(g::Ptr{CGraph}, out_g::Ref{Ptr{CGraph}}, out_aut::Ref{Ptr{Cchar}})
    graph = wrap_graph(out_g[])
    aut = parse(BigInt, take_string(out_aut))
    (graph = graph, aut_size = aut)
end

"Render `g` as a Graphviz DOT string."
function to_dot(g::SymGraph)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_graph_to_dot(g::Ptr{CGraph}, out::Ref{Ptr{Cchar}})
    take_string(out)
end

"Render `g` as a Mermaid diagram string."
function to_mermaid(g::SymGraph)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi sym_graph_to_mermaid(g::Ptr{CGraph}, out::Ref{Ptr{Cchar}})
    take_string(out)
end

function Base.show(io::IO, g::SymGraph)
    n, e, l = _graph_counts(g)
    print(io, "SymGraph(", n, n == 1 ? " node, " : " nodes, ",
        e, e == 1 ? " edge, " : " edges, ",
        l, l == 1 ? " loop)" : " loops)")
end

end # module SymGraphs

# ============================================================================
# 5. VEGAS numerical integration
# ============================================================================

"""
    Vegas

Adaptive VEGAS Monte Carlo integration over the unit hypercube:
[`Vegas.NumericalIntegrator`](@ref) (also `Vegas.Integrator`), `sample_batch` and `update!`,
and [`integrate(f, grid)`](@ref integrate) for a Julia function, a C callback or a
[`CompiledEvaluator`](@ref).
"""
module Vegas

using ..SymbolicaCAPI: @capi, @capi_long, check, release!, handle, _refuse_deepcopy,
    CompiledEvaluator, CCompiledEvaluator, DifferentiableEvaluator,
    ptr_sym_integrator_continuous,
    ptr_sym_integrator_free, ptr_sym_integrator_integrate_cfunc,
    ptr_sym_integrator_integrate_compiled, ptr_sym_integrator_sample_batch,
    ptr_sym_integrator_update
import ..SymbolicaCAPI: free_function, integrate

export NumericalIntegrator, Integrator, sample_batch, update!

struct CIntegrator end

"""
    NumericalIntegrator(dims; bins = 128, min_samples_for_update = 100)
    Integrator(dims; ...)

An adaptive continuous VEGAS Monte Carlo integrator over the `dims`-dimensional unit hypercube
`[0, 1]^dims`. Use [`integrate`](@ref) with a Julia function, a raw `@cfunction` pointer, or a
1-output [`CompiledEvaluator`](@ref), or drive it manually with [`sample_batch`](@ref) and
[`update!`](@ref).
"""
mutable struct NumericalIntegrator
    @atomic ptr::Ptr{CIntegrator}
    const dims::Int

    function NumericalIntegrator(dims::Integer; bins::Integer = 128,
            min_samples_for_update::Integer = 100)
        dims >= 1 || throw(ArgumentError("dims must be at least 1"))
        bins >= 1 || throw(ArgumentError("bins must be at least 1"))
        min_samples_for_update >= 0 ||
            throw(ArgumentError("min_samples_for_update must be non-negative"))
        out = Ref{Ptr{CIntegrator}}(C_NULL)
        @capi sym_integrator_continuous(Csize_t(dims)::Csize_t, Csize_t(bins)::Csize_t,
            Csize_t(min_samples_for_update)::Csize_t, out::Ref{Ptr{CIntegrator}})
        finalizer(release!, new(out[], Int(dims)))
    end
end

const Integrator = NumericalIntegrator

free_function(::Type{NumericalIntegrator}) = ptr_sym_integrator_free[]
Base.deepcopy_internal(x::NumericalIntegrator, ::IdDict) = _refuse_deepcopy(x)
Base.cconvert(::Type{Ptr{CIntegrator}}, g::NumericalIntegrator) = g
Base.unsafe_convert(::Type{Ptr{CIntegrator}}, g::NumericalIntegrator) = handle(g)
Base.ndims(g::NumericalIntegrator) = g.dims
Base.show(io::IO, g::NumericalIntegrator) = print(io, "NumericalIntegrator(", g.dims, " dims)")
Base.broadcastable(g::NumericalIntegrator) = Ref(g)

# Zero-allocation AbstractVector view over a C double* point buffer passed to the integrand.
struct _PointView <: AbstractVector{Float64}
    ptr::Ptr{Float64}
    len::Int
end
Base.size(v::_PointView) = (v.len,)
Base.IndexStyle(::Type{_PointView}) = IndexLinear()
@inline function Base.getindex(v::_PointView, i::Int)
    @boundscheck (1 <= i <= v.len || throw(BoundsError(v, i)))
    unsafe_load(v.ptr, i)
end

struct _SingletonIntegrand{F, UseView} end

function (::_SingletonIntegrand{F, true})(
        ptr::Ptr{Cdouble}, n::Csize_t, err_ptr::Ptr{Cvoid})::Cdouble where {F}
    try
        return Float64(F.instance(_PointView(ptr, Int(n))))
    catch e
        if err_ptr != C_NULL
            (unsafe_pointer_to_objref(err_ptr)::Base.RefValue{Any})[] = e
        end
        return NaN
    end
end

function (::_SingletonIntegrand{F, false})(
        ptr::Ptr{Cdouble}, n::Csize_t, err_ptr::Ptr{Cvoid})::Cdouble where {F}
    try
        return Float64(F.instance(unsafe_wrap(Array, ptr, Int(n); own = false)))
    catch e
        if err_ptr != C_NULL
            (unsafe_pointer_to_objref(err_ptr)::Base.RefValue{Any})[] = e
        end
        return NaN
    end
end

mutable struct _ClosureIntegrandState{F}
    const f::F
    err::Any
end

function _closure_trampoline_view(
        ptr::Ptr{Cdouble}, n::Csize_t, userdata::Ptr{Cvoid})::Cdouble
    state = unsafe_pointer_to_objref(userdata)
    try
        return Float64(state.f(_PointView(ptr, Int(n))))
    catch e
        state.err = e
        return NaN
    end
end

function _closure_trampoline_vec(
        ptr::Ptr{Cdouble}, n::Csize_t, userdata::Ptr{Cvoid})::Cdouble
    state = unsafe_pointer_to_objref(userdata)
    try
        return Float64(state.f(unsafe_wrap(Array, ptr, Int(n); own = false)))
    catch e
        state.err = e
        return NaN
    end
end

# Note: intentionally NOT gc_safe = true because `cb` may execute Julia code.
@inline function _integrate_cfunc_raw(grid::NumericalIntegrator, samples::Integer,
        iterations::Integer, seed::Integer, learning_rate::Real,
        cb::Ptr{Cvoid}, userdata::Ptr{Cvoid},
        avg::Ref{Float64}, err::Ref{Float64}, chi_sq::Ref{Float64})
    samples >= 2 || throw(ArgumentError("samples must be at least 2"))
    iterations >= 1 || throw(ArgumentError("iterations must be at least 1"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    @ccall $(ptr_sym_integrator_integrate_cfunc[])(
        grid::Ptr{CIntegrator}, Csize_t(samples)::Csize_t, Csize_t(iterations)::Csize_t,
        UInt64(seed)::UInt64, Float64(learning_rate)::Cdouble,
        cb::Ptr{Cvoid}, userdata::Ptr{Cvoid},
        avg::Ref{Cdouble}, err::Ref{Cdouble}, chi_sq::Ref{Cdouble})::Cint
end

"""
    integrate(f, grid::Vegas.NumericalIntegrator; samples = 10_000, iterations = 5, seed = 1,
              learning_rate = 1.5) -> (estimate::Float64, error::Float64, chi_sq::Float64)

Integrate `f` over `[0, 1]^dims` using Symbolica's adaptive VEGAS integrator.

`f` may be:
- a `CompiledEvaluator` or `DifferentiableEvaluator` (1 real output, `dims` inputs):
  evaluated directly in Rust at SymJIT machine-code speed without callback overhead;
- a raw `Ptr{Cvoid}` C callback with signature `(Ptr{Float64}, Csize_t, Ptr{Cvoid}) -> Float64`
  (pass `userdata` as a keyword argument if needed);
- any Julia function or closure `f(x)` accepting a length-`dims` real vector. Non-capturing
  functions compile to a specialized zero-allocation `@cfunction` pointer; capturing closures
  pass state safely via `userdata`.

The sample point `x` passed to a Julia function is a view that *borrows* memory of the Rust
integrator for the duration of that one call only: read it inside the call, and `collect(x)`
(or `copy(x)`) whatever must outlive it. Do not reenter the same integrator (`integrate`,
`sample_batch`, `update!` on `grid`) from inside the callback.
"""
function integrate(f_cfunc::Ptr{Cvoid}, grid::NumericalIntegrator;
        samples::Integer = 10_000, iterations::Integer = 5, seed::Integer = 1,
        learning_rate::Real = 1.5, userdata::Ptr{Cvoid} = C_NULL)
    avg, err, chi_sq = Ref{Float64}(0.0), Ref{Float64}(0.0), Ref{Float64}(0.0)
    code = _integrate_cfunc_raw(grid, samples, iterations, seed, learning_rate,
        f_cfunc, userdata, avg, err, chi_sq)
    check(code)
    (estimate = avg[], error = err[], chi_sq = chi_sq[])
end

function integrate(cev::CompiledEvaluator, grid::NumericalIntegrator;
        samples::Integer = 10_000, iterations::Integer = 5, seed::Integer = 1,
        learning_rate::Real = 1.5)
    samples >= 2 || throw(ArgumentError("samples must be at least 2"))
    iterations >= 1 || throw(ArgumentError("iterations must be at least 1"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    avg, err, chi_sq = Ref{Float64}(0.0), Ref{Float64}(0.0), Ref{Float64}(0.0)
    @capi_long sym_integrator_integrate_compiled(
        grid::Ptr{CIntegrator}, cev::Ptr{CCompiledEvaluator},
        Csize_t(samples)::Csize_t, Csize_t(iterations)::Csize_t,
        UInt64(seed)::UInt64, Float64(learning_rate)::Cdouble,
        avg::Ref{Cdouble}, err::Ref{Cdouble}, chi_sq::Ref{Cdouble})
    (estimate = avg[], error = err[], chi_sq = chi_sq[])
end

integrate(de::DifferentiableEvaluator, grid::NumericalIntegrator; options...) =
    integrate(de.value, grid; options...)

function integrate(f::F, grid::NumericalIntegrator;
        samples::Integer = 10_000, iterations::Integer = 5, seed::Integer = 1,
        learning_rate::Real = 1.5) where {F}
    avg, err, chi_sq = Ref{Float64}(0.0), Ref{Float64}(0.0), Ref{Float64}(0.0)
    use_view = applicable(f, _PointView(Ptr{Float64}(C_NULL), 0))
    if Base.issingletontype(F)
        wrapper = _SingletonIntegrand{F, use_view}()
        cfunc = @cfunction($wrapper, Cdouble, (Ptr{Cdouble}, Csize_t, Ptr{Cvoid}))
        err_ref = Ref{Any}(nothing)
        code = GC.@preserve cfunc err_ref begin
            fn_ptr = Base.unsafe_convert(Ptr{Cvoid}, cfunc)
            _integrate_cfunc_raw(grid, samples, iterations, seed, learning_rate,
                fn_ptr, pointer_from_objref(err_ref), avg, err, chi_sq)
        end
        err_ref[] !== nothing && throw(err_ref[])
        check(code)
    else
        state = _ClosureIntegrandState{F}(f, nothing)
        fn_ptr = use_view ?
            @cfunction(_closure_trampoline_view, Cdouble, (Ptr{Cdouble}, Csize_t, Ptr{Cvoid})) :
            @cfunction(_closure_trampoline_vec, Cdouble, (Ptr{Cdouble}, Csize_t, Ptr{Cvoid}))
        code = GC.@preserve state begin
            _integrate_cfunc_raw(grid, samples, iterations, seed, learning_rate,
                fn_ptr, pointer_from_objref(state), avg, err, chi_sq)
        end
        state.err !== nothing && throw(state.err)
        check(code)
    end
    (estimate = avg[], error = err[], chi_sq = chi_sq[])
end

"""
    sample_batch(grid::NumericalIntegrator, n_samples; seed = 1, stream_id = 0)
        -> (points::Matrix{Float64}, weights::Vector{Float64})

Draw `n_samples` points from `grid`. Each column of `points` (`(dims, n_samples)`) is one
sample point, matching the native column layout of evaluators.
"""
function sample_batch(grid::NumericalIntegrator, n_samples::Integer;
        seed::Integer = 1, stream_id::Integer = 0)
    n_samples >= 0 || throw(ArgumentError("n_samples must be non-negative"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    stream_id >= 0 || throw(ArgumentError("stream_id must be non-negative"))
    points = Matrix{Float64}(undef, grid.dims, Int(n_samples))
    weights = Vector{Float64}(undef, Int(n_samples))
    @capi_long sym_integrator_sample_batch(
        grid::Ptr{CIntegrator}, Csize_t(n_samples)::Csize_t,
        UInt64(seed)::UInt64, Csize_t(stream_id)::Csize_t,
        points::Ptr{Cdouble}, weights::Ptr{Cdouble})
    (points = points, weights = weights)
end

"""
    update!(grid::NumericalIntegrator, points, weights, values; learning_rate = 1.5)
        -> (estimate::Float64, error::Float64, chi_sq::Float64)

Submit a batch of evaluated samples (`points` of size `(dims, n_samples)`, `weights`, and
`values` of length `n_samples`), adapt the VEGAS grid, and return the accumulated estimate.
"""
function update!(grid::NumericalIntegrator, points::AbstractMatrix{<:Real},
        weights::AbstractVector{<:Real}, values::AbstractVector{<:Real};
        learning_rate::Real = 1.5)
    size(points, 1) == grid.dims || throw(DimensionMismatch(
        "expected $(grid.dims) rows in points, got $(size(points, 1))"))
    n = size(points, 2)
    length(weights) == n && length(values) == n || throw(DimensionMismatch(
        "points columns ($n), weights ($(length(weights))), and values ($(length(values))) must match"))
    pts = points isa DenseMatrix{Float64} ? points : Matrix{Float64}(points)
    wts = weights isa DenseVector{Float64} ? weights : Vector{Float64}(weights)
    vals = values isa DenseVector{Float64} ? values : Vector{Float64}(values)
    avg, err, chi_sq = Ref{Float64}(0.0), Ref{Float64}(0.0), Ref{Float64}(0.0)
    @capi_long sym_integrator_update(
        grid::Ptr{CIntegrator}, pts::Ptr{Cdouble}, wts::Ptr{Cdouble}, vals::Ptr{Cdouble},
        Csize_t(n)::Csize_t, Float64(learning_rate)::Cdouble,
        avg::Ref{Cdouble}, err::Ref{Cdouble}, chi_sq::Ref{Cdouble})
    (estimate = avg[], error = err[], chi_sq = chi_sq[])
end

end # module Vegas

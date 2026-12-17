module SymbolicaCAPITermInterfaceExt

using SymbolicaCAPI
using TermInterface

# The Julia functions of the built-in (or library-defined) Symbolica functions, matched by
# symbol identity: a user symbol that merely *displays* as `sin` (`S("f"; print = "sin")`)
# or lives in another namespace (`S("julia::sin")`) is not `Base.sin`. Symbols are created
# at run time, as they cannot be stored in a precompilation cache.
const _BUILTIN_NAMES = (
    "sin" => Base.sin,
    "cos" => Base.cos,
    "tan" => Base.tan,
    "exp" => Base.exp,
    "log" => Base.log,
    "sqrt" => Base.sqrt,
    "conj" => Base.conj,
    "abs" => Base.abs,
)
const BUILTIN_OPS = Pair{Sym, Function}[]

function __init__()
    empty!(BUILTIN_OPS)
    for (name, f) in _BUILTIN_NAMES
        push!(BUILTIN_OPS, S(name) => f)
    end
end

function _builtin_op(head::Sym)
    for (s, f) in BUILTIN_OPS
        s == head && return f
    end
    head
end

TermInterface.isexpr(e::Expression) = atom_type(e) ∉ (:num, :var)
TermInterface.isexpr(::Sym) = false

TermInterface.iscall(e::Expression) = TermInterface.isexpr(e)
TermInterface.iscall(::Sym) = false

TermInterface.metadata(::Union{Expression, Sym}) = nothing

function TermInterface.operation(e::Expression)
    kind = atom_type(e)
    kind === :add && return +
    kind === :mul && return *
    kind === :pow && return ^
    if kind === :fun
        head_sym = atom_head(e)
        return _builtin_op(head_sym)
    end
    throw(ArgumentError("cannot get operation of leaf expression $e"))
end

TermInterface.head(e::Expression) = TermInterface.operation(e)

function TermInterface.arguments(e::Expression)
    TermInterface.iscall(e) || throw(ArgumentError("cannot get arguments of leaf expression $e"))
    return atom_arguments(e)
end

TermInterface.sorted_arguments(e::Expression) = TermInterface.arguments(e)

function TermInterface.maketerm(::Type{Expression}, op, args, metadata = nothing)
    if op === +
        return isempty(args) ? Expression(0) : reduce(+, Expression.(args))
    elseif op === *
        return isempty(args) ? Expression(1) : reduce(*, Expression.(args))
    elseif op === ^
        length(args) == 2 || throw(ArgumentError("power requires exactly 2 arguments"))
        return Expression(args[1]) ^ Expression(args[2])
    elseif op isa Sym
        return Expression(op(args...))
    elseif op isa Function
        applicable(op, args...) && return Expression(op(args...))
        # Built-ins without a Julia method for expressions (`conj`, `abs`): call the symbol.
        for (s, f) in BUILTIN_OPS
            op === f && return Expression(s(args...))
        end
        return Expression(op(args...))
    end
    throw(ArgumentError("unsupported operation $(repr(op)) for SymbolicaCAPI.Expression"))
end

end

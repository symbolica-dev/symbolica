module SymbolicaCAPITermInterfaceExt

using SymbolicaCAPI
using TermInterface

const BUILTIN_OPS = Dict{String, Function}(
    "sin" => Base.sin,
    "cos" => Base.cos,
    "tan" => Base.tan,
    "exp" => Base.exp,
    "log" => Base.log,
    "sqrt" => Base.sqrt,
    "conj" => Base.conj,
)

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
        return get(BUILTIN_OPS, string(head_sym), head_sym)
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
    elseif op isa Function || op isa Sym
        return Expression(op(args...))
    end
    throw(ArgumentError("unsupported operation $(repr(op)) for SymbolicaCAPI.Expression"))
end

end

module SymbolicaCAPISerializationExt

using Serialization
using SymbolicaCAPI: SymbolicaCAPI, Expression, Sym

# Expressions and symbols are stored in Symbolica's binary format, which includes the
# definitions (attributes) of the symbols they use.

function Serialization.serialize(s::Serialization.AbstractSerializer, e::Expression)
    Serialization.writetag(s.io, Serialization.OBJECT_TAG)
    Serialization.serialize(s, Expression)
    Serialization.serialize(s, SymbolicaCAPI._serialize_bytes(e))
end

function Serialization.deserialize(s::Serialization.AbstractSerializer, ::Type{Expression})
    bytes = Serialization.deserialize(s)::Vector{UInt8}
    return SymbolicaCAPI._deserialize_expression(bytes)
end

function Serialization.serialize(s::Serialization.AbstractSerializer, sym::Sym)
    Serialization.writetag(s.io, Serialization.OBJECT_TAG)
    Serialization.serialize(s, Sym)
    Serialization.serialize(s, SymbolicaCAPI._serialize_bytes(sym))
end

function Serialization.deserialize(s::Serialization.AbstractSerializer, ::Type{Sym})
    bytes = Serialization.deserialize(s)::Vector{UInt8}
    return Sym(SymbolicaCAPI._deserialize_expression(bytes))
end

end

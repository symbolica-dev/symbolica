module SymbolicaCAPIGraphsExt

using Graphs: Graphs
using SymbolicaCAPI: SymbolicaCAPI
using SymbolicaCAPI.SymGraphs: SymGraphs, SymGraph

"""
    SymGraph(g::Graphs.AbstractGraph)

Convert a `Graphs.jl` graph to a [`SymGraphs.SymGraph`](@ref) with the same (1-based)
vertices and edges, which are directed if `g` is.
"""
function SymGraphs.SymGraph(g::Graphs.AbstractGraph)
    sg = SymGraph()
    for _ in 1:Graphs.nv(g)
        SymGraphs.add_node!(sg)
    end
    dir = Graphs.is_directed(g)
    for e in Graphs.edges(g)
        SymGraphs.add_edge!(sg, Graphs.src(e), Graphs.dst(e); directed = dir)
    end
    return sg
end

SymGraphs.is_isomorphic(g1::Graphs.AbstractGraph, g2::Graphs.AbstractGraph) =
    SymGraphs.is_isomorphic(SymGraph(g1), SymGraph(g2))

SymGraphs.canonicalize(g::Graphs.AbstractGraph) = SymGraphs.canonicalize(SymGraph(g))

end

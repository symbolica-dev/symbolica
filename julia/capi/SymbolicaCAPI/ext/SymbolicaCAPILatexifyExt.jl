module SymbolicaCAPILatexifyExt

using Latexify: Latexify, LaTeXString
using SymbolicaCAPI: SymbolicaCAPI, Print, Renderable, Formatted

# `Print.latex` keeps the options and printer of a `Formatted` value.
const _Latexable = Union{Renderable, Formatted}

Latexify._latexraw(x::_Latexable; kwargs...) = LaTeXString(Print.latex(x))
Latexify.latexraw(x::_Latexable; kwargs...) = LaTeXString(Print.latex(x))

end

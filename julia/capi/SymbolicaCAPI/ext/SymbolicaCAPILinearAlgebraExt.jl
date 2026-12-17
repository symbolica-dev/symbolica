module SymbolicaCAPILinearAlgebraExt

using LinearAlgebra: LinearAlgebra
using SymbolicaCAPI: SymbolicaCAPI, SymMatrix, determinant

LinearAlgebra.det(m::SymMatrix) = determinant(m)
LinearAlgebra.rank(m::SymMatrix) = SymbolicaCAPI._rank(m)

end

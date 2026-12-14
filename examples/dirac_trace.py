"""From four slashed momenta to 10,395 terms.

Run `python -m examples.dirac_trace` from the repository root, or use
`%run examples/dirac_trace.py` in Jupyter with the notebook extra installed.
The notebook shows the same polynomial in two independently pageable views.
"""

import sys
from functools import cache

from symbolica import AtomType, Expression, N, Print as P, S


# Display p(0) as p_i, p(1) as p_j, and so on. Put the slash on the letter
# before adding the index. Both layouts use the same numeric argument.
letter = P.text("p", style=("bold", "italic"))
p = S("traceDemo::momentum", print=letter.subscript(P.index(0)))
slash = S("traceDemo::slash", print=P.at(0, letter.slashed().subscript(P.index(0))))
dot = S("traceDemo::dot", is_symmetric=True, print=P.infix("·"))

# Matrix order matters. Keep the chain in the arguments of a single call.
chain = P.sequence([P.text("Tr", style="upright"), P.fenced("(", P.factors(), ")")])
trace = S("traceDemo::trace", print=P.fraction(chain, "4"))
equals = S("traceDemo::equals", print=P.infix("="))


def normalized_trace(momenta):
    return trace(*(slash(k) for k in momenta))


@cache
def contract(momenta: tuple[Expression, ...]) -> Expression:
    """Evaluate Tr(slash(p1) ... slash(pn)) / 4 in four dimensions."""
    if not momenta:
        return N(1)
    if len(momenta) % 2:
        return N(0)

    # Pair the first momentum with each possible partner. Each intervening
    # gamma matrix contributes a minus sign through the Clifford relation.
    first, rest = momenta[0], momenta[1:]
    total = N(0)
    for i, partner in enumerate(rest):
        pair = dot(first, partner) * contract(rest[:i] + rest[i + 1:])
        total = total - pair if i % 2 else total + pair
    return total


# In this view only, print dot(p(i), p(j)) as G_ij. Each at() descends into
# one momentum, so index(0) reads its label without copying an expression.
gram = P.tensor("G", "__", indices=[P.at(0, P.index(0)), P.at(1, P.index(0))])


def gram_notation(atom, **options):
    if atom.get_type() == AtomType.Fn and atom.get_head() == dot:
        return gram
    return None  # Delegate everything else to its usual printer.


def main():
    momenta = tuple(p(i) for i in range(12))
    a, b, c = momenta[:3]
    # Adjacent equal slashes reduce to the squared momentum times the identity.
    assert contract((a, b, b, c)) == dot(a, c) * dot(b, b)
    identity = equals(normalized_trace(momenta[:4]), contract(momenta[:4]))

    # Keep the recursion factored until we actually want the individual terms.
    result = contract(momenta).expand()
    assert len(result) == 10_395  # 11 × 9 × 7 × 5 × 3 × 1 pairings

    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(identity.formatted())
        print("Now try twelve momenta")
        display(normalized_trace(momenta).formatted())
        print(f"{len(result):,} terms in scalar products")
        display(result.formatted(page_size=3))
        print("The same terms in Gram matrix notation")
        display(result.formatted(page_size=3, print=gram_notation))
    else:
        print("The four-momentum trace identity")
        print(identity.format(multiplication_operator="*", terms_on_new_line=True))
        print(f"\n12 slashed momenta give {len(result):,} terms. Here are the first two.")
        print(result.format(
            max_terms=2, max_line_length=None, multiplication_operator="*", terms_on_new_line=True
        ))


if __name__ == "__main__":
    main()

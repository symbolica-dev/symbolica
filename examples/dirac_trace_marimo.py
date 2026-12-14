"""Run from the repository root with marimo edit examples/dirac_trace_marimo.py."""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    import sys

    # Use the local extension and the same contraction rule as the Python example.
    _root = str(Path(__file__).resolve().parents[1])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from examples.dirac_trace import contract, dot, equals, gram_notation, normalized_trace, p

    return contract, dot, equals, gram_notation, mo, normalized_trace, p


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dirac trace explorer

    Each slash stands for $\gamma^\mu p_\mu$. Pair the first momentum with
    each of the others, changing sign every time you pass a matrix.
    For four momenta this gives three terms.
    """)
    return


@app.cell
def _(contract, dot, equals, normalized_trace, p):
    momenta = tuple(p(i) for i in range(12))
    _a, _b, _c, _d = momenta[:4]
    _four = contract(momenta[:4])
    assert _four == (
        dot(_a, _b) * dot(_c, _d)
        - dot(_a, _c) * dot(_b, _d)
        + dot(_a, _d) * dot(_b, _c)
    )
    equals(normalized_trace(momenta[:4]), _four).formatted(font_size=19)
    return (momenta,)


@app.cell(hide_code=True)
def _(mo):
    count = mo.ui.slider(4, 12, step=2, value=12, show_value=True, label="Momenta")
    notation = mo.ui.radio(
        ["Scalar products", "Gram matrix"], value="Gram matrix", inline=True
    )
    mo.vstack([
        mo.md(r"""
        ## Explore the pairings

        Choose an even number of momenta. Switch between scalar products
        and $G_{ij}=p_i\cdot p_j$ without recomputing the trace.
        """),
        mo.hstack([count, notation], wrap=True, align="center"),
    ])
    return count, notation


@app.cell
def _(contract, count, mo, momenta, normalized_trace):
    from math import prod

    _chain = momenta[:count.value]
    result = contract(_chain).expand()
    _choices = range(count.value - 1, 0, -2)
    assert len(result) == prod(_choices)
    mo.vstack([
        normalized_trace(_chain).formatted(),
        mo.md(f"**{' × '.join(map(str, _choices))} = {len(result):,} signed products**"),
    ])
    return (result,)


@app.cell(hide_code=True)
def _(mo, result):
    page_size = 5
    _pages = (len(result) + page_size - 1) // page_size
    page = mo.ui.number(1, _pages, step=1, value=1, label="Page")
    mo.hstack([page, mo.md(f"of **{_pages:,}**")], justify="start", align="center")
    return page, page_size


@app.cell
def _(gram_notation, mo, notation, page, page_size, result):
    _start = (int(page.value or 1) - 1) * page_size
    _printer = gram_notation if notation.value == "Gram matrix" else None
    # Keep each signed product on its own line. Only render the current slice.
    mo.vstack([
        mo.hstack([
            mo.md(f"**{_index:,}**").style({"min-width": "4em", "opacity": ".65"}),
            _term.formatted(print=_printer, font_size=20),
        ], justify="start", align="center")
        for _index, _term in enumerate(result[_start:_start + page_size], start=_start + 1)
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Which changes preserve the trace?

    A cyclic shift leaves the trace unchanged. Swapping the first two
    matrices generally changes it. The difference below uses six momenta.
    """)
    return


@app.cell
def _(contract, gram_notation, momenta):
    _six = momenta[:6]
    _rotated = _six[1:] + _six[:1]
    _swapped = (_six[1], _six[0]) + _six[2:]
    assert (contract(_six) - contract(_rotated)).expand() == 0
    difference = (contract(_six) - contract(_swapped)).expand()
    difference.formatted(page_size=4, print=gram_notation)
    return


if __name__ == "__main__":
    app.run()

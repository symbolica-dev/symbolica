"""Structured notation keeps the original expression's children navigable."""

from functools import cache, reduce
from uuid import uuid4
from xml.etree import ElementTree

import pytest

from symbolica import E, S, Associativity, AtomType, Expression, MathMLViewer, Precedence, Print, PrintMode


def name():
    return "display" + uuid4().hex


def request(viewer: MathMLViewer, action: str, **params):
    response = viewer.handle_message(dict(action=action, **params))
    assert response is not None
    _, page = response
    assert "error" not in page
    return page


def test_late_registration_and_conflicts():
    n = name()
    expr = E(f"{n}(x+y)")
    original_hash = hash(expr)
    template = Print.fenced("[", Print.arg(0), "]")
    S(n, print=template)
    assert S(n, print=template) == S(n)
    assert hash(expr) == original_hash
    assert expr == E(f"{n}(x+y)")
    assert expr.format() == "[x+y]"
    assert S(n)(1, 2).format() == "[1]"
    assert S(n).format() == n
    with pytest.raises(TypeError, match="different display"):
        S(n, print=Print.text("other"))
    other = name()
    S(other, print={"latex": "a"})
    with pytest.raises(TypeError, match="callback"):
        S(other, print=template)


@pytest.mark.parametrize("constructor", [S, Expression.symbol])
def test_callable_templates_and_legacy_values(constructor):
    def printer(expr, mode, **kwargs):
        if mode == PrintMode.Sympy:
            return None
        if mode == PrintMode.Mathematica:
            return "legacy"
        return Print.sequence([
            Print.text("T").subscript(Print.arg(0)),
            Print.fenced("(", Print.arg(1), ")"),
        ])

    n = name()
    head = constructor(n, print=printer)
    assert constructor(n, print=printer) == head
    expr = head(1, S(name(), print=Print.fenced("[", Print.arg(0), "]"))(2))
    assert expr.format(mode=PrintMode.Latex) == "T_{1}([2])"
    assert expr.format(mode=PrintMode.Typst) == "T_(1)([2])"
    assert expr.format(mode=PrintMode.Mathematica) == "legacy"
    assert n in expr.format(mode=PrintMode.Sympy)
    html = expr.format(mode=PrintMode.MathML)
    ElementTree.fromstring(html)
    assert "<msub>" in html and "<mo>[</mo>" in html


def test_pageable_wrapper_over_large_sum():
    coefficient = S(name(), print=Print.fenced("[", Print.arg(0), "]"))
    expr = coefficient(E("(a+b+c+d)^45").expand())
    viewer = expr.formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert "<mo>[</mo>" in page["html"]
        assert page["markers"][0][0] == [0]
        compact = next(layout for layout in page["layouts"] if layout["layout"] == 1)
        expanded = request(viewer, "expand", value=[0], layout=1, size=25)
        assert expanded["marker_starts"] == [compact["marker_starts"][0] + 25]
        assert "<mo>[</mo>" in expanded["html"]
        assert request(viewer, "collapse")["html"] == page["html"]
        child = request(viewer, "open", value=[0])
        assert child["kind"] == "Sum"
        assert child["total"] == 17296
        assert child["start"] == page["marker_starts"][0]
        more = request(viewer, "next")
        assert more["start"] == child["end"]
    finally:
        viewer.close()


def test_argument_list_paging_and_escaping():
    form = Print.sequence([Print.text("C&"), Print.fenced("<", Print.arguments(), ">")])
    expr = S(name(), print=form)(1, 2, 3, 4)
    viewer = expr.formatted(page_size=2).mathml_viewer()
    assert viewer is not None
    try:
        initial = viewer.page()
        assert (initial["start"], initial["end"], initial["total"]) == (0, 2, 4)
        last = request(viewer, "next")
        assert (last["start"], last["end"], last["total"]) == (2, 4, 4)
        for page in (initial, last):
            ElementTree.fromstring(page["html"])
            assert "<mi>C&amp;</mi>" in page["html"]
            assert "<mo>&lt;</mo>" in page["html"]
    finally:
        viewer.close()


def test_invalid_templates():
    with pytest.raises(ValueError, match="duplicate"):
        Print.sequence([Print.arg(0), Print.arg(0)])
    with pytest.raises(ValueError, match="only argument"):
        Print.sequence([Print.arguments(), Print.arg(0)])


def test_fixed_references_select_only_the_requested_arguments():
    letter = Print.text("p", style=("bold", "italic"))
    p = S(name(), print=letter.subscript(Print.arg(0)))
    assert p(4, 6).format() == p(4).format() == "𝒑₄"
    assert p(4, 6) != p(4)
    assert p(4, 6).format(mode=PrintMode.Latex) == p(4).format(mode=PrintMode.Latex)
    second = S(name(), print=Print.arg(1))
    assert second(4, 6, 8).format() == "6"
    assert second(4).format() == f"{second}(4)"
    label = S(name(), print=Print.index(2))
    assert label(4, 6, 0, 8).format() == "i"
    assert label(4, 6).format().endswith("(4,6)")


def test_sparse_references_keep_the_selected_argument_path():
    large = E("(a+b+c+d)^32").expand()
    f = S(name(), print=Print.arg(1))
    viewer = f(large, large, large).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert [m[0] for m in page["markers"]] == [[1]]
        assert request(viewer, "open", value=[1])["total"] == 6545
    finally:
        viewer.close()


def test_labels_follow_polynomial_variables():
    n = name()
    polynomial = (S(n)**2 + 1).to_polynomial()
    S(n, print=Print.text("κ"))
    for mode in [PrintMode.Symbolica, PrintMode.Latex, PrintMode.Typst, PrintMode.MathML]:
        assert "κ" in polynomial.format(mode=mode)


def test_infix_with_styled_identifiers_and_named_indices():
    bold_p = Print.text("p", style="bold")
    numeric = S(name(), print=bold_p.subscript(Print.arg(0)))
    assert numeric(0).format() == "𝐩₀"
    assert "𝐩" in numeric(0).to_mathml()
    assert '<mi mathvariant="bold">p</mi>' in numeric(0).to_mathml(preserve_letters=True)
    p = S(name(), print=bold_p.subscript(Print.index(0)))
    dot = S(name(), print=Print.infix("·"))
    assert str(dot(numeric(1), numeric(2))) == "𝐩₁·𝐩₂"
    expr = dot(p(0), p(1))
    assert expr.format() == "𝐩_(i)·𝐩_(j)"
    assert expr.format(mode=PrintMode.Latex) == r"\mathbf{p}_{i}\cdot \mathbf{p}_{j}"
    assert expr.format(mode=PrintMode.Typst) == "bold(upright(p))_(i) dot bold(upright(p))_(j)"
    assert (expr**2).format(mode=PrintMode.Latex) == r"(\mathbf{p}_{i}\cdot \mathbf{p}_{j})^{2}"
    assert p(26).format() == "𝐩_(ii)"
    assert p(-1).format() == "𝐩₋₁"
    assert p(E("x+y")).format() == "𝐩_(x+y)"
    html = expr.format(mode=PrintMode.MathML)
    ElementTree.fromstring(html)
    assert 'data-symbolica-path="1/0"><mi>j</mi>' in html
    assert "<mo>·</mo>" in html
    index = S(name(), print=Print.index(0))
    assert [index(i).format() for i in (0, 1, 25, 26)] == ["i", "j", "h", "ii"]
    assert (index(0)**2).format(mode=PrintMode.Latex) == "i^{2}"
    assert dot(index(E("x+y")), index(1)).format() == "(x+y)·j"
    assert len({p(i).format() for i in range(100)}) == 100
    # Dynamic templates can reorder operands without renumbering them.
    swap = S(name(), print=lambda *a, **kw: Print.infix("×", Print.arg(1), Print.arg(0)))
    assert swap(p(0), p(1)).format() == "𝐩_(j)×𝐩_(i)"


@pytest.mark.parametrize(("style", "letter", "glyph", "latex"), [
    ("upright", "Q", "Q", r"\mathrm{Q}"),
    ("bold", "A3μ", "𝐀𝟑𝛍", r"\boldsymbol{A3\mu}"),
    ("italic", "h", "ℎ", r"\mathit{h}"),
    (("bold", "italic"), "T", "𝑻", r"\boldsymbol{T}"),
    ("calligraphic", "B", "ℬ", r"\mathcal{B}"),
    ("blackboard", "R", "ℝ", r"\mathbb{R}"),
    ("fraktur", "g", "𝔤", r"\mathfrak{g}"),
])
def test_math_styles(style, letter, glyph, latex):
    sym = S(name(), print=Print.text(letter, style=style))
    assert sym.format() == glyph
    assert sym.format(mode=PrintMode.Latex) == latex
    html = sym.format(mode=PrintMode.MathML)
    assert f'<mi mathvariant="normal">{glyph}</mi>' in html


def test_mathml_product_defaults_and_overrides():
    x, y = S("x", "y")
    product = x * y
    assert product.format() == "x·y"
    assert "<mo>&#x2062;</mo>" in product.to_mathml()
    assert "<mo>&#x2062;</mo>" in product.format(mode=PrintMode.MathML)
    for op in ("·", "×", "∗", "*"):
        expected = "<mo>∗</mo>" if op == "*" else f"<mo>{op}</mo>"
        assert expected in product.to_mathml(multiplication_operator=op)
        assert expected in product.format(mode=PrintMode.MathML, multiplication_operator=op)
    dot = S(name(), print=Print.infix("·"))
    html = (2 * dot(x, y)).to_mathml(multiplication_operator="×")
    assert "<mo>×</mo>" in html and "<mo>·</mo>" in html


def test_mathml_centers_multiplication_asterisks():
    x, y = S("x", "y")
    for expr in (S(name(), print=Print.infix("*"))(x, y),
                 S(name(), print=Print.infix("*", Print.arg(0), Print.arg(1)))(x, y)):
        assert expr.format(multiplication_operator="*") == "x*y"
        assert "<mo>∗</mo>" in expr.to_mathml()
        assert "<mo>∗</mo>" in expr.format(mode=PrintMode.MathML, multiplication_operator="*")


def test_variadic_infix_and_explicit_binary_operands():
    a, b, c = S("a", "b", "c")
    n = name()
    concat = S(n, print=Print.infix("++"))
    assert concat().format() == f"{n}()"
    assert concat(a).format() == f"{n}(a)"
    assert concat(a, b, c).format() == "a++b++c"
    assert concat(a, b + c, c).format() == "a++(b+c)++c"
    assert concat(concat(a, b), c).format() == "(a++b)++c"
    assert concat(a, concat(b, c)).format() == "a++(b++c)"
    binary = S(name(), print=Print.infix("++", Print.arg(0)))
    assert binary(a, b).format() == "a++b"
    assert binary(a, b, c).format() == "a++b"


@pytest.mark.parametrize(("assoc", "expected"), [
    (Associativity.NonAssociative, "(1−2)−(3−4)−(5−6)"),
    (Associativity.Left, "1−2−(3−4)−(5−6)"),
    (Associativity.Right, "(1−2)−(3−4)−5−6"),
    (Associativity.Both, "1−2−3−4−5−6"),
])
def test_infix_grouping_uses_global_operand_positions(assoc, expected):
    sub = S(name(), print=Print.infix("−", associativity=assoc))
    expr = sub(sub(1, 2), sub(3, 4), sub(5, 6))
    assert expr.format() == expected
    viewer = expr.formatted(page_size=1).mathml_viewer()
    assert viewer is not None
    try:
        operands = []
        for i in range(3):
            page = request(viewer, "next") if i else viewer.page()
            assert (page["start"], page["end"], page["total"]) == (i, i + 1, 3)
            root = ElementTree.fromstring(page["html"])
            text = "".join(root.itertext()).removeprefix("⋯").removesuffix("−[1]")
            operands.append(text)
        assert "−".join(operands) == expected
    finally:
        viewer.close()


def test_variadic_infix_keeps_large_operands_and_suffix_independently_pageable():
    op = S(name(), print=Print.infix("++"))
    large = E("(a+b+c+d)^32").expand()
    viewer = op(1, large, *range(2, 300)).formatted(page_size=3).mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert (page["end"], page["total"]) == (3, 300)
        assert [m[0] for m in page["markers"]] == [[1], []]
        assert page["marker_starts"][-1] == 3
        assert page["html"].count("<mo>++</mo>") == 3
        assert request(viewer, "open", value=[1])["total"] == 6545
        request(viewer, "back")
        next_page = request(viewer, "next")
        assert (next_page["start"], next_page["end"]) == (3, 6)
        assert next_page["marker_starts"] == [6]
    finally:
        viewer.close()


def test_associative_infix_chain_keeps_its_operands_and_precedence():
    add = S(name(), print=Print.infix("⊕", precedence=Precedence.Sum, associativity=Associativity.Both))
    viewer = reduce(add, (S(f"vec{i}") for i in range(16))).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert not page["markers"]
        assert page["html"].count('data-symbolica-infix="sum"') == 15
        assert "".join(ElementTree.fromstring(page["html"]).itertext()) == "⊕".join(
            f"vec{i}" for i in range(16)
        )
    finally:
        viewer.close()


def test_ordered_factor_rows_preserve_paging_and_order():
    chain = S(name(), print=Print.fenced("[", Print.factors(1), "]"))
    viewer = chain(*range(10)).formatted(page_size=3).mathml_viewer()
    assert viewer is not None
    try:
        for start in (0, 3, 6):
            page = request(viewer, "next") if start else viewer.page()
            assert (page["start"], page["end"], page["total"]) == (start, start + 3, 9)
            assert page["marker_starts"] == ([start + 3] if start < 6 else [])
            root = ElementTree.fromstring(page["html"])
            factors = root.findall(".//*[@data-symbolica-factor]")
            assert len(factors) == 3 + len(page["markers"])
            assert [int(x.text) for x in root.findall(".//{*}mn")] == list(range(start + 1, start + 4))
    finally:
        viewer.close()


def test_infix_slots_remain_independently_pageable():
    dot = S(name(), print=Print.infix("·"))
    tensor = S(name(), print=Print.text("T").subscript(Print.index(0)))
    large = E("(a+b+c+d)^45").expand()
    assert "<mi>i</mi>" in dot(large, tensor(0)).format(mode=PrintMode.MathML)
    viewer = dot(large, tensor(large)).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert "<mo>·</mo>" in page["html"]
        assert [m[0] for m in page["markers"]] == [[0], [1, 0]]
        assert all(start > 0 for start in page["marker_starts"])
        compact = next(layout for layout in page["layouts"] if layout["layout"] == 1)
        for pos, path in enumerate(([0], [1, 0])):
            expanded = request(viewer, "expand", value=path, layout=1, size=25)
            assert expanded["marker_starts"][pos] == compact["marker_starts"][pos] + 25
            assert "<mo>·</mo>" in expanded["html"]
            assert request(viewer, "collapse")["html"] == page["html"]
        child = request(viewer, "open", value=[1, 0])
        assert child["total"] == 17296
        assert child["start"] == page["marker_starts"][1]
        assert request(viewer, "next")["start"] == child["end"]
    finally:
        viewer.close()


def test_infix_and_style_validation():
    with pytest.raises(ValueError, match="duplicate"):
        Print.infix("×", Print.arg(1), Print.arg(1))
    with pytest.raises(ValueError, match="duplicate"):
        Print.infix("×", Print.arg(1), Print.index(1))
    with pytest.raises(TypeError):
        Print.index(0, style="greek")  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        Print.index(0, "latin")  # ty: ignore[too-many-positional-arguments]
    with pytest.raises(ValueError, match="style"):
        Print.text("T", style="unknown")  # ty: ignore[invalid-argument-type]
    escaped = S(name(), print=Print.infix("<&"))(1, 2).format(mode=PrintMode.MathML)
    assert "<mo>&lt;&amp;</mo>" in escaped
    ElementTree.fromstring(escaped)


@pytest.mark.parametrize(("associativity", "expected"), [
    (Associativity.NonAssociative, "(1⊕2)⊕(3⊕4)"),
    (Associativity.Left, "1⊕2⊕(3⊕4)"),
    (Associativity.Right, "(1⊕2)⊕3⊕4"),
    (Associativity.Both, "1⊕2⊕3⊕4"),
])
def test_associativity_across_modes(associativity, expected):
    template = Print.infix("⊕", precedence=Precedence.Sum, associativity=associativity)
    op = S(name(), print=template)
    expr = op(op(1, 2), op(3, 4))
    assert expr.format() == expected
    assert expr.format(mode=PrintMode.Typst) == expected
    assert expr.format(mode=PrintMode.Latex) == expected.replace("⊕", r"\oplus ")
    xml = ElementTree.fromstring(expr.format(mode=PrintMode.MathML))
    assert "".join(xml.itertext()) == expected


def test_callback_precedence_through_transparent_templates():
    calls = []

    def printer(expr, mode, **kwargs):
        calls.append(mode)
        if mode == PrintMode.Typst:
            return Print.fenced("[", Print.arguments(), "]")
        return Print.infix("⊕", precedence=Precedence.Sum)

    op = S(name(), print=printer)
    alias = S(name(), print=Print.sequence([Print.arg(0)]))
    dot = S(name(), print=Print.infix("·"))
    expr = dot(1, alias(alias(op(2, 3))))
    assert expr.format() == "1·(2⊕3)"
    assert expr.format(mode=PrintMode.Typst) == r"1 dot [2\,3]"
    assert expr.format(mode=PrintMode.Latex) == r"1\cdot (2\oplus 3)"
    xml = ElementTree.fromstring(expr.format(mode=PrintMode.MathML))
    assert "".join(xml.itertext()) == "1·(2⊕3)"
    assert calls == [PrintMode.Symbolica, PrintMode.Typst, PrintMode.Latex, PrintMode.MathML]
    assert dot(1, alias(E("x"))).format() == "1·x"
    assert dot(1, alias(E("x+y"))).format() == "1·(x+y)"
    assert dot(1, alias(dot(2, 3))).format() == "1·(2·3)"


def test_precedence_override_and_native_arithmetic():
    dot = S(name(), print=Print.infix("·"))
    low = S(name(), print=Print.text("A").with_precedence(Precedence.Sum))
    label = S(
        name(),
        print=Print.sequence([Print.text("A"), Print.text("B")]).with_precedence(Precedence.Atom),
    )
    assert dot(low, label).format() == "(A)·AB"
    assert (2 * low).format(mode=PrintMode.Latex) == "2 (A)"
    relation = S(name(), print=Print.infix("="))
    for expr in (relation(1, 2) + 3, relation(1, 2) + relation(3, 4)):
        assert "(1=2)" in expr.format()
        xml = ElementTree.fromstring(expr.format(mode=PrintMode.MathML))
        assert "(1=2)" in "".join(xml.itertext())
    with pytest.raises(TypeError):
        Print.infix("+", precedence="sum")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="duplicate"):
        Print.fraction(Print.arg(0), Print.arg(0))


def test_fraction_backend_and_paging():
    ratio = S(name(), print=Print.fraction())
    expr = ratio(E("x+y"), E("a+b"))
    assert expr.format() == "(x+y)/(a+b)"
    assert expr.format(mode=PrintMode.Latex) == r"\frac{x+y}{a+b}"
    assert expr.format(mode=PrintMode.Typst) == "frac(x+y,a+b)"
    frac = ElementTree.fromstring(expr.format(mode=PrintMode.MathML)).find(".//mfrac")
    assert frac is not None and len(frac) == 2
    assert ["".join(child.itertext()) for child in frac] == ["x+y", "a+b"]
    assert ratio(1, ratio(2, 3)).format() == "1/(2/3)"
    assert ratio(1, E("x*y")).format() == "1/(x·y)"
    assert ratio(1, E("1/x")).format() == "1/(1/x)"
    assert ratio(1, E("1/x")).format(mode=PrintMode.Latex) == r"\frac{1}{\frac{1}{x}}"
    # Display order is independent of the original child paths.
    inverted = S(name(), print=Print.fraction(Print.arg(1), Print.arg(0)))
    large = E("(a+b+c+d)^45").expand()
    viewer = inverted(large, large).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert "<mfrac>" in page["html"]
        assert [m[0] for m in page["markers"]] == [[1], [0]]
        assert all(start > 0 for start in page["marker_starts"])
        compact = next(layout for layout in page["layouts"] if layout["layout"] == 1)
        for pos, path in enumerate(([1], [0])):
            expanded = request(viewer, "expand", value=path, layout=1, size=25)
            assert expanded["marker_starts"][pos] == compact["marker_starts"][pos] + 25
            assert "<mfrac>" in expanded["html"]
            assert request(viewer, "collapse")["html"] == page["html"]
        denominator = request(viewer, "open", value=[0])
        assert denominator["total"] == 17296
        assert request(viewer, "next")["start"] == denominator["end"]
    finally:
        viewer.close()


def test_root_children_and_backend_order():
    square = S(name(), print=Print.root())
    radical = S(name(), print=Print.root(degree=Print.arg(1)))
    assert square(E("x+y")).format(mode=PrintMode.Latex) == r"\sqrt{x+y}"
    assert "<msqrt>" in square(E("x+y")).format(mode=PrintMode.MathML)
    expr = radical(E("x+y"), 3)
    assert expr.format(mode=PrintMode.Latex) == r"\sqrt[3]{x+y}"
    assert expr.format(mode=PrintMode.Typst) == "root(3,x+y)"
    root = ElementTree.fromstring(expr.format(mode=PrintMode.MathML)).find(".//mroot")
    assert root is not None
    assert ["".join(child.itertext()) for child in root] == ["x+y", "3"]


def test_ordered_tensor_indices_and_powers():
    curvature = S(name(), print=Print.tensor("R", "^___"))
    expr = curvature(0, 1, 2, 3)
    assert expr.format() == "R⁰₍₁,₂,₃₎"
    assert expr.format(num_exp_as_superscript=False, num_sub_as_subscript=False) == "R^(0)_(1,2,3)"
    assert expr.format(mode=PrintMode.Latex) == r"R^{0}{}_{1\,2\,3}"
    assert expr.format(mode=PrintMode.Typst) == 'R^(0)""_(1 thin 2 thin 3)'
    assert (expr**2).format(mode=PrintMode.Latex) == r"(R^{0}{}_{1\,2\,3})^{2}"
    scripts = ElementTree.fromstring(expr.format(mode=PrintMode.MathML)).find(".//mmultiscripts")
    assert scripts is not None
    assert ["".join(part.itertext()) for part in scripts] == ["R", "", "0", "1", "", "2", "", "3", ""]
    children = curvature(*(E(f"f({i})") for i in range(4)))
    paths = ElementTree.fromstring(children.format(mode=PrintMode.MathML)).find(".//mmultiscripts")
    assert paths is not None
    assert [part.attrib["data-symbolica-path"] for part in paths if "data-symbolica-path" in part.attrib] == [
        "0", "1", "2", "3",
    ]
    assert "R^" not in curvature(1, 2).format()
    compound = curvature(0, E("b+c"), 2, 3)
    assert compound.format(mode=PrintMode.Latex) == r"R^{0}{}_{(b+c)\,2\,3}"
    assert compound.format(mode=PrintMode.Typst) == 'R^(0)""_((b+c) thin 2 thin 3)'
    assert compound.format(mode=PrintMode.MathML).count("<mo>(</mo>") == 1
    metric = S(name(), print=Print.tensor("g", "__", indices=[Print.index(0), Print.index(1)]))
    assert metric(0, 1).format() == "g_(i,j)"
    assert (metric(0, 1)**2).format(mode=PrintMode.Latex) == r"g_{i\,j}^{2}"


def test_tensor_variance_from_wrapped_arguments():
    up = S(name(), print=Print.arg(0))
    down = S(name(), print=Print.arg(0))

    @cache
    def layout(positions):
        return Print.tensor("T", positions)

    def display(expr, mode, **kwargs):
        if expr.get_type() != AtomType.Fn:
            return None
        positions = []
        for arg in expr:
            if arg.get_type() != AtomType.Fn or arg.get_head() not in (up, down):
                return None
            positions.append("^" if arg.get_head() == up else "_")
        if not positions:
            return None
        return layout("".join(positions))

    tensor = S(name(), print=display)
    i, j = S("i", "j")
    assert tensor(up(i), down(j)).format(mode=PrintMode.Latex) == r"T^{i}{}_{j}"
    assert tensor(down(i), up(j)).format(mode=PrintMode.Latex) == r"T_{i}{}^{j}"
    assert tensor(down(i), up(j), down(i)).format() == "T_(i)^(j)_(i)"
    assert tensor(up(j), down(i)).format() == "T^(j)_(i)"
    assert layout.cache_info().misses == 3
    assert layout.cache_info().hits >= 1
    large = E("(a+b+c+d)^32").expand()
    viewer = tensor(up(large), down(j)).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert "<mmultiscripts>" in page["html"]
        assert layout.cache_info().misses == 3
        assert [m[0] for m in page["markers"]] == [[0, 0]]
        compact = next(layout for layout in page["layouts"] if layout["layout"] == 1)
        expanded = request(viewer, "expand", value=[0, 0], layout=1, size=25)
        assert expanded["marker_starts"][0] == compact["marker_starts"][0] + 25
    finally:
        viewer.close()


def test_aligned_scripts_and_literal_labels():
    form = Print.text("T", style="bold").scripts(lower=Print.arg(0), upper="a")
    tensor = S(name(), print=form)
    expr = tensor(2)
    assert expr.format(mode=PrintMode.Latex) == r"\mathbf{T}_{2}^{a}"
    assert expr.format(mode=PrintMode.Typst) == "bold(upright(T))_(2)^(a)"
    pair = ElementTree.fromstring(expr.format(mode=PrintMode.MathML)).find(".//msubsup")
    assert pair is not None
    assert ["".join(part.itertext()) for part in pair] == ["𝐓", "2", "a"]
    label = S(name(), print=Print.tensor("A", "_^", indices=["i&j", Print.arg(0)]))
    assert label(1).format(mode=PrintMode.Latex) == r"A_{i\&j}{}^{1}"
    assert "<mi>i&amp;j</mi>" in label(1).format(mode=PrintMode.MathML)
    assert S(name(), print=Print.text("F").subscript("a_b")).format(mode=PrintMode.Latex) == r"F_{a\_b}"
    assert S(name(), print=Print.sequence(["v", Print.fenced("(", "x", ")")])).format() == "v(x)"
    pair = Print.sequence([Print.arg(0), Print.arg(1)])
    grouped = S(name(), print=Print.text("T").scripts(lower=pair, upper="k"))
    assert grouped(E("x"), E("y")).format(mode=PrintMode.Typst) == "T_(x y)^(k)"
    assert S(name(), print=Print.fraction("x", Print.root("y"))).format() == "x/sqrt(y)"
    assert S(name(), print=Print.infix("+", "a", "b")).format() == "a+b"


def test_multiscripts_preserve_left_and_right_paths():
    base = Print.text("C")
    with pytest.raises(ValueError, match="column"):
        base.multiscripts()
    with pytest.raises(ValueError, match="lower or upper"):
        base.multiscripts(left=[(None, None)])
    with pytest.raises(ValueError, match="duplicate"):
        base.multiscripts(left=[(Print.arg(0), None)], right=[(None, Print.arg(0))])

    carbon = S(name(), print=base.multiscripts(
        left=[(Print.arg(0), Print.arg(1))], right=[(None, Print.arg(2))],
    ))
    expr = carbon(6, 14, 2)
    assert expr.format() == "₆¹⁴C²"
    assert expr.format(num_exp_as_superscript=False) == "₆^(14)C^(2)"
    assert expr.format(mode=PrintMode.Latex) == r"{}_{6}^{14}C^{2}"
    assert expr.format(mode=PrintMode.Typst) == "attach(C, bl: 6, tl: 14)^(2)"
    element = ElementTree.fromstring(expr.format(mode=PrintMode.MathML)).find(".//mmultiscripts")
    assert element is not None
    assert [(x.tag, "".join(x.itertext())) for x in element] == [
        ("mi", "C"), ("none", ""), ("mrow", "2"), ("mprescripts", ""), ("mrow", "6"), ("mrow", "14"),
    ]
    large = E("(a+b+c+d)^32").expand()
    viewer = carbon(large, 14, large).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert [m[0] for m in page["markers"]] == [[2], [0]]
        compact = next(layout for layout in page["layouts"] if layout["layout"] == 1)
        for i, path in enumerate(([2], [0])):
            expanded = request(viewer, "expand", value=path, layout=1, size=25)
            assert expanded["marker_starts"][i] == compact["marker_starts"][i] + 25
            assert "<mprescripts/>" in expanded["html"]
            assert request(viewer, "collapse")["html"] == page["html"]
    finally:
        viewer.close()


def test_tensor_slots_validate_and_page_independently():
    for bad in ("", "_x", "i^"):
        with pytest.raises(ValueError, match="positions"):
            Print.tensor("R", bad)
    with pytest.raises(ValueError, match="one index"):
        Print.tensor("R", "^_", indices=[Print.arg(0)])
    with pytest.raises(ValueError, match="duplicate"):
        Print.text("T").scripts(Print.arg(0), Print.index(0))
    with pytest.raises(ValueError, match="duplicate"):
        Print.tensor("T", "_^", indices=[Print.arg(0), Print.arg(0)])
    large = E("(a+b+c+d)^45").expand()
    for form, tag in [
        (Print.tensor("R", "^_", indices=[Print.arg(1), Print.arg(0)]), "mmultiscripts"),
        (Print.text("T").scripts(Print.arg(1), Print.arg(0)), "msubsup"),
    ]:
        tensor = S(name(), print=form)
        viewer = tensor(large, large).formatted().mathml_viewer()
        assert viewer is not None
        try:
            page = viewer.page()
            assert f"<{tag}>" in page["html"]
            assert [m[0] for m in page["markers"]] == [[1], [0]]
            assert all(start > 0 for start in page["marker_starts"])
            compact = next(layout for layout in page["layouts"] if layout["layout"] == 1)
            for pos, path in enumerate(([1], [0])):
                expanded = request(viewer, "expand", value=path, layout=1, size=25)
                assert expanded["marker_starts"][pos] == compact["marker_starts"][pos] + 25
                assert f"<{tag}>" in expanded["html"]
                assert request(viewer, "collapse")["html"] == page["html"]
        finally:
            viewer.close()


def test_at_projects_tensor_slots_without_changing_child_printers():
    slot = S(name(), print=Print.fenced("[", Print.arguments(), "]"))
    dual = S(name(), print=Print.text("DUAL"))
    mu = S(name(), print=Print.text("μ"))
    index = Print.arg(1)
    tensor = S(name(), print=Print.tensor("T", "^_", indices=[
        Print.at(0, index),
        Print.at(1, Print.at(0, index)),
    ]))
    first = slot(4, mu)
    second = dual(slot(4, 3))
    assert first.format() == "[4,μ]"
    assert second.format() == "DUAL"
    expr = tensor(first, second)
    assert expr.format() == "T^(μ)₃"
    assert expr.format(mode=PrintMode.Latex) == "T^{μ}{}_{3}"
    html = expr.format(mode=PrintMode.MathML)
    assert "<mi>μ</mi>" in html and "<mn>3</mn>" in html
    assert "DUAL" not in html and "<mn>4</mn>" not in html
    assert first.format() == "[4,μ]"
    assert second.format() == "DUAL"


def test_at_preserves_dot_product_paging():
    p = S(name(), print=Print.text("vector"))
    rep = S(name())
    vector = Print.text("p").subscript(Print.arg(0))
    layout = Print.infix("·", Print.at(0, vector), Print.at(1, vector))
    dot = S(name(), print=lambda *_args, **_opts: layout)
    large = E("(a+b+c+d)^32").expand()
    expr = dot(p(large, rep(4)), p(3, rep(4)))
    viewer = expr.formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert page["html"].count("<msub>") == 2
        assert "<mo>·</mo>" in page["html"] and "<mn>3</mn>" in page["html"]
        assert [m[0] for m in page["markers"]] == [[0, 0]]
        compact = next(item for item in page["layouts"] if item["layout"] == 1)
        expanded = request(viewer, "expand", value=[0, 0], layout=1, size=25)
        assert expanded["marker_starts"][0] == compact["marker_starts"][0] + 25
        assert request(viewer, "collapse")["html"] == page["html"]
        child = request(viewer, "open", value=[0, 0])
        assert child["total"] == 6545
        assert request(viewer, "next")["start"] == child["end"]
    finally:
        viewer.close()


def test_at_checks_each_scope_before_rendering():
    n = name()
    child = S(name(), print=Print.fenced("[", Print.arguments(), "]"))
    f = S(n, print=Print.at(0, Print.arg(1)))
    assert f(child(1, 2, 3)).format() == "2"
    assert f(child(1)).format(max_line_length=None) == f"{n}([1])"
    assert f(7).format(max_line_length=None) == f"{n}(7)"
    assert f(child(1, 2), 3).format() == "2"
    with pytest.raises(ValueError, match="duplicate"):
        Print.sequence([Print.at(0, Print.arg(1)), Print.arg(0)])
    with pytest.raises(ValueError, match="only argument"):
        Print.sequence([Print.at(0, Print.arg(1)), Print.arguments()])
    with pytest.raises(ValueError, match="large argument"):
        Print.at(1024, Print.arg(0))


def test_high_rank_tensor_keeps_nested_index_paths():
    slot = S(name())
    layout = Print.tensor("T", "_" * 100, indices=[Print.at(i, Print.arg(1)) for i in range(100)])
    tensor = S(name(), print=layout)
    expr = tensor(*(slot(4, i) for i in range(100)))
    plain = expr.format(strict=True, max_line_length=None, num_sub_as_subscript=False)
    assert plain == "T_(" + ",".join(map(str, range(100))) + ")"
    assert expr.to_mathml(strict=True).count("<mn>") == 100
    page = expr.format(mode=PrintMode.MathML, strict=True)
    assert "<mmultiscripts>" in page
    assert 'data-symbolica-path="99"' in page
    assert "<mn>99</mn>" in page


def test_at_oversized_layout_restores_path_before_native_fallback():
    outer = S(name(), print=Print.fenced("[", Print.arg(0), "]"))
    inner = S(name(), print=Print.fenced("(", Print.arg(0), ")"))
    head = name()
    huge = Print.fenced("A" * 4096, Print.arg(0), "]")
    fallback = S(head, print=Print.at(0, Print.at(0, huge)))
    large = E("(a+b+c+d)^32").expand()
    viewer = outer(fallback(inner(inner(large)))).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert head in page["html"] and "A" * 4096 not in page["html"]
        assert [m[0] for m in page["markers"]] == [[0, 0, 0, 0]]
        assert request(viewer, "open", value=[0, 0, 0, 0])["kind"] == "Sum"
    finally:
        viewer.close()


def test_pageable_ranges_group_products_and_validate_fixed_slots():
    chain = S(name(), print=Print.fenced("[", Print.factors(2), "]").scripts(Print.arg(0), Print.arg(1)))
    expr = chain(1, 2, E("a+b"), S("c"))
    assert expr.format(mode=PrintMode.Latex) == "[(a+b) c]_{1}^{2}"
    assert expr.format(mode=PrintMode.Typst) == "[(a+b) c]_(1)^(2)"
    assert expr.format(mode=PrintMode.MathML).count(">(</mo>") == 1
    assert chain(1, 2, 3, 4).format(mode=PrintMode.Latex) == r"[3\cdot 4]_{1}^{2}"
    labels = S(name(), print=Print.args(1, 3, separator="space"))
    assert labels(0, 2, 4, 6).format(mode=PrintMode.Latex) == r"2\,4"
    with pytest.raises(ValueError, match="duplicate"):
        Print.sequence([Print.arg(3), Print.args(2)])
    with pytest.raises(ValueError, match="duplicate"):
        Print.sequence([Print.args(2, 4), Print.at(2, Print.arg(0))])
    with pytest.raises(ValueError, match="one argument range"):
        Print.sequence([Print.args(0, 2), Print.args(2)])
    with pytest.raises(ValueError, match="before"):
        Print.args(4, 2)
    with pytest.raises(ValueError, match="separator|comma"):
        Print.args(0, separator="bad")


def test_scoped_layouts_keep_page_offsets_and_are_local_to_the_viewer():
    f = S(name(), print=Print.text("default"))
    alias = S(name(), print=Print.text("ordinary"))
    other = S(name(), print=Print.text("retained"))
    expr = f(10, 11, alias, other, 4, 5, 6)
    layout = Print.fenced("[", Print.args(2), "]").subscript(Print.arg(0))

    def printer(atom, mode, **kwargs):
        assert mode == PrintMode.MathML
        if atom.get_type() == AtomType.Fn and atom.get_head() == f:
            return layout
        if atom == alias:
            return "<mi>local</mi>"
        return None

    output = expr.formatted(print=printer, page_size=2)
    assert "<mi>local</mi>" in output._repr_html_()
    viewer = output.mathml_viewer()
    ordinary = expr.formatted().mathml_viewer()
    assert viewer is not None and ordinary is not None
    try:
        page = viewer.page()
        assert (page["start"], page["end"], page["total"]) == (0, 2, 5)
        assert page["marker_starts"] == [2]
        assert 'data-symbolica-path="2"><mi>local</mi>' in page["html"]
        assert "<mi>retained</mi>" in page["html"]
        assert "<mi>default</mi>" in ordinary.page()["html"]
        for start, end in [(2, 4), (4, 5)]:
            page = request(viewer, "next")
            assert (page["start"], page["end"], page["total"]) == (start, end, 5)
            assert "<mn>10</mn>" in page["html"] and "<mn>11</mn>" not in page["html"]
            assert f"<mn>{start + 2}</mn>" in page["html"]
            ElementTree.fromstring(page["html"])
    finally:
        ordinary.close()
        viewer.close()
    assert expr.format() == "default"


def test_scoped_range_keeps_nested_paths_and_expansion():
    f = S(name())
    large = E("(a+b+c+d)^32").expand()
    layout = Print.fenced("[", Print.factors(2), "]")
    viewer = f(8, 9, large, 2).formatted(
        print=lambda atom, **kw: layout if atom.get_type() == AtomType.Fn and atom.get_head() == f else None
    ).mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert [m[0] for m in page["markers"]] == [[2]]
        compact = next(item for item in page["layouts"] if item["layout"] == 1)
        expanded = request(viewer, "expand", value=[2], layout=1, size=25)
        assert expanded["marker_starts"][0] == compact["marker_starts"][0] + 25
        assert request(viewer, "open", value=[2])["total"] == 6545
    finally:
        viewer.close()


def test_scoped_printer_errors_are_local_and_retryable():
    expr = E("f(x)")
    first = True

    def printer(atom, **kw):
        nonlocal first
        if first:
            first = False
            raise ValueError("stop this page")
        return Print.text("ok")

    viewer = expr.formatted(print=printer).mathml_viewer()
    assert viewer is not None
    try:
        with pytest.raises(ValueError, match="stop this page"):
            viewer.page()
        assert "<mi>ok</mi>" in viewer.page()["html"]
    finally:
        viewer.close()
    with pytest.raises(TypeError, match="callable"):
        expr.formatted(print=4)
    assert str(expr.formatted(mathml=False, print=printer)) == "ok"


def test_range_inside_at_uses_original_offsets_for_open_and_expand():
    child = S(name())
    outer = S(name(), print=Print.at(0, Print.fenced("[", Print.factors(2), "]")))
    viewer = outer(child(*range(140))).formatted().mathml_viewer()
    assert viewer is not None
    try:
        compact = next(item for item in viewer.page()["layouts"] if item["layout"] == 1)
        assert compact["marker_starts"] == [34]
        expanded = request(viewer, "expand", value=[0], layout=1, size=25)
        assert expanded["marker_starts"] == [59]
        opened = request(viewer, "open", value=[0])
        assert (opened["start"], opened["total"]) == (59, 140)
        assert "<mn>59</mn>" in opened["html"]
    finally:
        viewer.close()


@pytest.mark.parametrize(("styles", "glyph", "latex", "typst"), [
    (("italic", "bold"), "𝑨", r"\boldsymbol{A}", "bold(italic(A))"),
    (("calligraphic", "bold"), "𝓐", r"\boldsymbol{\mathcal{A}}", "bold(cal(A))"),
    (("bold", "fraktur"), "𝕬", r"\boldsymbol{\mathfrak{A}}", "bold(frak(A))"),
    (("blackboard", "bold", "italic"), "𝔸", r"\mathbb{A}", "bb(A)"),
    (("upright", "bold", "bold"), "𝐀", r"\mathbf{A}", "bold(upright(A))"),
])
def test_combined_styles(styles, glyph, latex, typst):
    n = name()
    letter = S(n, print=Print.text("A", style=styles))
    assert S(n, print=Print.text("A", style=list(reversed(styles)))) == letter
    assert letter.format() == glyph
    assert letter.format(mode=PrintMode.Latex) == latex
    assert letter.format(mode=PrintMode.Typst) == typst
    assert f'<mi mathvariant="normal">{glyph}</mi>' in letter.format(mode=PrintMode.MathML)


@pytest.mark.parametrize(("kind", "latex", "typst", "markup"), [
    ("hat", r"\hat{p}", "hat(p)", "ˆ"),
    ("tilde", r"\tilde{p}", "tilde(p)", "˜"),
    ("bar", r"\bar{p}", "macron(p)", 'stretchy="false">‾'),
    ("vec", r"\vec{p}", "arrow(p)", "→"),
    ("dot", r"\dot{p}", "dot(p)", "˙"),
    ("ddot", r"\ddot{p}", "dot.double(p)", "¨"),
    ("slashed", r"\slashed{p}", "cancel(p, angle: #25deg, length: #100%)", "115deg"),
    ("cancel", r"\cancel{p}", "cancel(p)", "to bottom right"),
    ("overline", r"\overline{p}", "overline(p)", 'stretchy="true">‾'),
    ("underline", r"\underline{p}", "underline(p)", "<munder"),
])
def test_automatic_accents(kind, latex, typst, markup):
    p = Print.text("p")
    n = name()
    expr = S(n, print=getattr(p, kind)())
    assert S(n, print=p.accent(kind)) == expr
    assert expr.format() == f"{kind}(p)"
    assert expr.format(mode=PrintMode.Latex) == latex
    assert expr.format(mode=PrintMode.Typst) == typst
    html = expr.format(mode=PrintMode.MathML)
    assert markup in html
    assert ElementTree.fromstring(html).find(".//mi").text == "p"


def test_decorated_layout_validation():
    for styles in [(), ("italic", "upright"), ("blackboard", "fraktur"), ("bold", "bad")]:
        with pytest.raises(ValueError, match="style"):
            Print.text("A", style=styles)
    with pytest.raises(ValueError, match="accent"):
        Print.arg(0).accent("invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="duplicate"):
        Print.arg(0).hat().superscript(Print.arg(0).tilde())
    layout = Print.arg(0)
    for _ in range(31):
        layout = layout.dot()
    with pytest.raises(ValueError, match="32 levels"):
        layout.bar()


def test_accented_arguments_keep_nested_paging_and_paths():
    child = S(name())
    outer = S(name(), print=Print.at(0, Print.arg(1).slashed()).hat())
    large = E("(a+b+c+d)^32").expand()
    viewer = outer(child(7, large)).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert [m[0] for m in page["markers"]] == [[0, 1]]
        compact = next(item for item in page["layouts"] if item["layout"] == 1)
        expanded = request(viewer, "expand", value=[0, 1], layout=1, size=25)
        assert expanded["marker_starts"][0] == compact["marker_starts"][0] + 25
        for item in (page, expanded):
            assert '<mover accent="true">' in item["html"] and "to bottom right" in item["html"]
        assert request(viewer, "open", value=[0, 1])["total"] == 6545
    finally:
        viewer.close()


def test_accents_protect_compound_operands():
    a = S(name(), print=Print.text("T", style=("bold", "calligraphic")).slashed())
    assert a.format(mode=PrintMode.Latex) == (
        r"{\def\symbolicaslashbase{\boldsymbol{\mathcal{T}}}\slashed{\symbolicaslashbase}}"
    )
    run = S(name(), print=Print.args().overline())(1, 2, 3)
    assert run.format(mode=PrintMode.Typst) == r"overline(1\,2\,3)"
    assert run.format(mode=PrintMode.Latex) == r"\overline{1,2,3}"


def test_local_printer_all_formats_and_errors():
    x = S(name(), print=Print.text("old"))
    f = S(name(), print=Print.fenced("[", Print.arg(0), "]"))
    expr = f(x)
    seen = []

    def alias(atom, mode, **kwargs):
        seen.append((atom, mode))
        return Print.text("k") if atom == x else None

    assert expr.format(print=alias) == "[k]"
    assert seen == [(expr, PrintMode.Symbolica), (x, PrintMode.Symbolica)]
    assert expr.to_latex(print=alias) == "$$[k]$$"
    assert expr.to_typst(print=alias) == "[k]"
    assert expr.format(mode=PrintMode.Latex, print=alias) == "[k]"
    assert expr.format(mode=PrintMode.Typst, print=alias) == "[k]"
    assert "<mi>k</mi>" in expr.format(mode=PrintMode.MathML, print=alias)
    assert "<mi>k</mi>" in expr.to_mathml(print=alias)
    assert str(expr.formatted(mathml=False, print=alias)) == "[k]"
    assert expr.format() == "[old]"

    def fail(*args, **kwargs):
        raise LookupError("missing label")

    for render in [expr.format, expr.to_latex, expr.to_typst, expr.to_mathml]:
        with pytest.raises(LookupError, match="missing label"):
            render(print=fail)
        with pytest.raises(TypeError, match="callable"):
            render(print=1)


def test_validation_and_strict_printing():
    layout = Print.at(0, Print.arg(1))
    layout.validate()
    layout.validate_for(E("f(g(1,2))"))
    with pytest.raises(ValueError, match="missing"):
        layout.validate_for(E("f(g(1))"))

    expr = E("f(x,g(y))")
    def invalid(atom, **kw):
        return Print.arg(1) if atom == E("g(y)") else None

    for render in [expr.format, expr.to_latex, expr.to_typst, expr.to_mathml]:
        assert render(print=invalid) == render()
        with pytest.raises(ValueError, match=r"\[1\].*missing"):
            render(print=invalid, strict=True)
    # A rejected first child stops the traversal with a suffix still pending.
    with pytest.raises(ValueError, match=r"\[0\].*missing"):
        E("f(g(y),x)").to_mathml(print=invalid, strict=True)
    output = expr.formatted(print=invalid, strict=True)
    with pytest.raises(ValueError, match="missing"):
        output._repr_html_()
    viewer = output.mathml_viewer()
    try:
        with pytest.raises(ValueError, match="missing"):
            viewer.page()
    finally:
        viewer.close()


def test_complete_mathml_and_terminal_styles():
    f = S(name(), print=Print.fenced("[", Print.arguments(), "]"))
    expr = f(*range(750))
    html = expr.to_mathml()
    assert ElementTree.fromstring(html).tag.endswith("}math")
    assert "⋯" not in html and "data-symbolica-marker" not in html
    assert html.count("<mn>") == 750
    assert "⋯" in expr.format(mode=PrintMode.MathML)
    with pytest.raises(ValueError, match="byte"):
        expr.to_mathml(max_bytes=len(html.encode()) - 1)
    with pytest.raises(ValueError, match="node"):
        expr.to_mathml(max_nodes=750)
    with pytest.raises(ValueError, match="depth"):
        expr.to_mathml(max_depth=1)
    power = S(name(), print=Print.text("T").superscript(Print.arg(0)))
    assert f(power(-12)).format(color=False) == "[T⁻¹²]"
    assert "\x1b[" in f(power(3)).format(color=True)
    assert "\x1b[" not in f(power(3)).format(mode=PrintMode.Typst, color=True)
    assert power(3).format(num_exp_as_superscript=False) == "T^(3)"
    assert power(E("x+1")).format() == "T^(1+x)"


def test_only_exact_integers_get_compact_scripts():
    q = S(name(), print=Print.text("q").subscript(Print.arg(0)))
    x = S(name(), print=Print.text("x").superscript(Print.arg(0)))
    assert q(-27).format() == "q₋₂₇"
    assert q(27).format(num_sub_as_subscript=False) == "q_(27)"
    assert q(E("123456789012345678901")).format() == "q₁₂₃₄₅₆₇₈₉₀₁₂₃₄₅₆₇₈₉₀₁"
    for value in [E("7.0"), E("7.5"), E("1/3"), E("x+y")]:
        assert q(value).format() == f"q_({value.format()})"
        assert x(value).format() == f"x^({value.format()})"
    decimal = S(name(), print=Print.text("e").scripts("7.0", "-2.5"))
    assert decimal.format() == "e_(7.0)^(-2.5)"
    tensor = S(name(), print=Print.tensor("T", "__^^"))
    assert tensor(2, 7, 8, 9).format() == "T₍₂,₇₎⁽⁸˒⁹⁾"
    assert tensor(2, E("i"), 8, 9).format() == "T_(2,i)⁽⁸˒⁹⁾"


def test_head_color_is_scoped_and_orthogonal_to_lettering():
    p = Print.text("p", style=("italic", "bold"))
    moment = S(name(), print=p.as_head().subscript(Print.arg(0)))
    whole = S(name(), print=p.subscript(Print.arg(0)).as_head())
    prefix, reset = "\x1b[0;38;5;5m", "\x1b[0m"
    assert moment(27).format(color=True) == f"{prefix}𝒑{reset}₂₇"
    assert whole(27).format(color=True) == f"{prefix}𝒑₂₇{reset}"
    assert whole(27).format(color=False) == "𝒑₂₇"
    index = S(name(), print=p.subscript(Print.arg(0).as_head()))
    assert index(27).format(color=True) == f"𝒑{prefix}₂₇{reset}"
    assert index(27).format(color=False) == "𝒑₂₇"
    # Inner bracket colors reset the terminal. The following script must
    # regain the enclosing head's foreground.
    fenced = S(name(), print=Print.fenced("[", p, "]").superscript("2").as_head())
    assert fenced.format(color=True).endswith(f"{prefix}²{reset}")
    assert whole(27).format(color=True, color_builtin_symbols=False) == "𝒑₂₇"
    plain = S(name(), print=p.subscript(Print.arg(0)))
    for mode in [PrintMode.Latex, PrintMode.Typst, PrintMode.MathML]:
        assert moment(27).format(mode=mode) == whole(27).format(mode=mode) == plain(27).format(mode=mode)
    add = S(name(), print=Print.infix("+").as_head())
    assert (add(1, 2)**2).format(color=False) == "(1+2)²"


def test_slash_follows_the_decorated_operand():
    p = Print.text("p", style="bold").as_head()
    base = S(name(), print=p.slashed().subscript(Print.arg(0)))
    full = S(name(), print=p.subscript(Print.arg(0)).slashed())
    assert "115deg" in base(1).to_mathml()
    assert "to bottom right" in full(1).to_mathml()
    assert "to bottom right" in S(name(), print=p.cancel()).to_mathml()
    assert "to bottom right" in S(name(), print=Print.text("abc").slashed()).to_mathml()


def test_registered_first_priority_and_delegation():
    calls = []

    def registered(a, **options):
        calls.append("registered")
        return Print.text("custom") if a == target else None

    def scoped(a, **options):
        calls.append("scoped")
        return Print.text("local")

    head = S(name(), print=registered)
    target = head(1)
    for method in ["format", "to_latex", "to_typst", "to_mathml"]:
        render = getattr(target, method)
        calls.clear()
        assert "local" in render(print=scoped)
        assert calls == ["scoped"]
        calls.clear()
        assert "custom" in render(print=scoped, printer_order="registered_first")
        assert calls == ["registered"]
        calls.clear()
        assert "local" in getattr(head(2), method)(print=scoped, printer_order="registered_first")
        assert calls == ["registered", "scoped"]
    with pytest.raises(ValueError, match="printer_order"):
        target.format(print=scoped, printer_order="wrong")
    fixed = S(name(), print=Print.fenced("[", Print.arg(0), "]"))
    viewer = fixed(head(2)).formatted(print=scoped, printer_order="registered_first").mathml_viewer()
    assert viewer is not None
    try:
        html = viewer.page()["html"]
        assert "<mo>[</mo>" in html and "<mi>local</mi>" in html
    finally:
        viewer.close()


def test_raw_preview_rejections_keep_navigation_and_export():
    raw = "<mi>" + "x" * 5000 + "</mi>"
    f = S(name(), print=lambda a, **kw: raw)
    expr = f(1, 2, 3)
    assert raw in expr.to_mathml(strict=True)
    with pytest.raises(ValueError, match="markup budget"):
        expr.format(mode=PrintMode.MathML, strict=True)
    viewer = expr.formatted(page_size=2).mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert (page["end"], page["total"]) == (2, 3)
        assert page["marker_ids"] == [0] and page["marker_starts"] == [2]
        assert "<mn>3</mn>" in request(viewer, "next")["html"]
    finally:
        viewer.close()
    # Opening an oversized nested call must also make progress.
    nested = S(name())(f(*range(600)))
    viewer = nested.formatted(page_size=2).mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert [m[0] for m in page["markers"]] == [[0]]
        opened = request(viewer, "open", value=[0])
        assert opened["start"] == page["marker_starts"][0]
        assert opened["total"] == 600 and opened["marker_starts"] == [opened["start"] + 2]
    finally:
        viewer.close()
    for value in [f, f(), S(name() + "z" * 4200)]:
        viewer = value.formatted().mathml_viewer()
        assert viewer is not None
        try:
            page = viewer.page()
            assert page["marker_ids"] == [] and "data-symbolica-marker" not in page["html"]
        finally:
            viewer.close()


def test_map_arg_uses_selected_layout_without_mutating_cached_fragments():
    p = S(name(), print=Print.text("p", style="bold").subscript(Print.index(0)))
    q = S(name(), print=Print.text("q").superscript(Print.index(0)))
    apply = S(name(), print=Print.map_arg(0, lambda child: child.map_base(Print.hat)))
    assert apply(p(0)).format() == "hat(𝐩)_(i)"
    assert apply(q(1)).format() == "hat(q)^(j)"
    assert p(0).format() == "𝐩_(i)"
    assert q(1).format() == "q^(j)"
    calls = []

    def override(a, **kwargs):
        if a.get_head() == p:
            calls.append(a)
            return Print.text("k").subscript(Print.index(0))

    assert apply(p(0)).format(print=override) == "hat(k)_(i)"
    assert calls == [p(0)]
    assert apply(p(0)).format(print=override, printer_order="registered_first") == "hat(𝐩)_(i)"
    assert calls == [p(0)]
    assert "<mover" in apply(p(0)).to_mathml(print=override)
    assert calls == [p(0), p(0)]


def test_edit_script_slots_and_tensor_bases():
    base = Print.text("p").scripts("old", "old")
    edited = base.with_base("q").with_style("bold").with_subscript("i").with_superscript("j")
    assert S(name(), print=edited).format() == "𝐪_(i)^(j)"
    assert S(name(), print=base).format() == "p_(old)^(old)"
    t = S(name(), print=Print.tensor("T", "_^"))
    bar = S(name(), print=Print.map_arg(0, lambda child: child.map_base(Print.bar)))
    assert bar(t(S("i"), S("j"))).format() == "bar(T)_(i)^(j)"
    assert "<mmultiscripts" in bar(t(2, 3)).to_mathml()
    with pytest.raises(TypeError):
        Print.map_arg(0, None)


def test_mapped_arguments_keep_paging_and_original_paths():
    child = S(name(), print=Print.text("A").subscript(Print.arg(1)))
    outer = S(name(), print=Print.map_arg(0, lambda part: part.map_base(Print.slashed)))
    large = E("(a+b+c+d)^32").expand()
    viewer = outer(child(7, large)).formatted().mathml_viewer()
    assert viewer is not None
    try:
        page = viewer.page()
        assert [m[0] for m in page["markers"]] == [[0, 1]]
        compact = next(item for item in page["layouts"] if item["layout"] == 1)
        expanded = request(viewer, "expand", value=[0, 1], layout=1, size=25)
        assert expanded["marker_starts"][0] == compact["marker_starts"][0] + 25
        for item in (page, expanded):
            assert "<msub>" in item["html"] and "115deg" in item["html"]
        assert request(viewer, "open", value=[0, 1])["total"] == 6545
    finally:
        viewer.close()


def test_mapped_invalid_edits_fall_back_and_report_the_child():
    child = S(name(), print=Print.text("C"))
    outer = S(name(), print=Print.map_arg(0, lambda part: part.with_subscript(Print.arg(1))))
    expr = outer(child(1))
    assert expr.format() == "C"
    for render in (expr.format, expr.to_mathml):
        with pytest.raises(ValueError, match=r"\[0\]"):
            render(strict=True)
    bad = S(name(), print=Print.map_arg(0, lambda part: 1 / 0))
    assert bad(child(1)).format() == "C"
    with pytest.raises(ValueError, match="child print transformation failed"):
        bad(child(1)).to_mathml(strict=True)


def test_map_arg_registration_can_be_repeated():
    symbol = name()

    def register():
        return S(symbol, print=Print.map_arg(0, lambda child: child.map_base(Print.hat)))

    assert register() == register()
    with pytest.raises(TypeError, match="different display template"):
        S(symbol, print=Print.map_arg(0, lambda child: child.map_base(Print.bar)))


def test_repeated_printers_in_fresh_notebook_namespaces():
    symbol, wrapper = name(), name()

    def run():
        # Each run gets fresh globals, just as in a new marimo session.
        namespace = {"P": Print}
        label = eval("lambda atom, ctx: P.text('p').subscript(P.arg(0))", namespace)
        slash = eval("lambda child: child.map_base(P.slashed)", namespace)
        p = S(symbol, print=label)
        return S(wrapper, print=Print.map_arg(0, slash))(p(1))

    assert run().format() == run().format() == "slashed(p)₁"

    def register(label):
        callback = eval("lambda atom, ctx: P.text(label)", {"P": Print, "label": label})
        return S(dependent, print=callback)

    dependent = name()
    assert register("a").format() == "a"
    with pytest.raises(TypeError, match="new print function"):
        register("b")


def test_context_callback_and_nested_page():
    from symbolica import PrintContext

    def label(atom, ctx):
        assert isinstance(ctx, PrintContext)
        return Print.text("s" if ctx.is_script() else "x")

    x = S(name(), print=label)
    t = S(name(), print=Print.text("T").subscript(Print.arg(0).bar()))
    assert x.format() == "x"
    assert t(x).format(mode=PrintMode.Latex) == r"T_{\bar{s}}"
    assert ">s</mi>" in t(x).to_mathml()

    def scoped(atom, context):
        assert context.mode == PrintMode.MathML
        if context.role == "term":
            assert context.script_depth == 1 and context.depth == 2
            assert context.has_accent("bar") and context.accent == "bar"
            return Print.text("index")
        return None

    viewer = t(E("+".join(f"x{i}" for i in range(800)))).formatted(
        page_size=2, print=scoped
    ).mathml_viewer()
    try:
        assert viewer.page()["markers"][0][0] == [0]
        assert ">index</mi>" in request(viewer, "open", value=[0])["html"]
    finally:
        viewer.close()


def test_argument_continuations_keep_script_and_custom_roles():
    args = Print.at(0, Print.arguments().in_role("inner"))
    t = S(name(), print=Print.text("T").subscript(args).in_role("trace"))
    x = S(name())

    def label(atom, ctx):
        if atom == x:
            assert ctx.is_script() and ctx.role == "argument"
            assert ctx.custom_role == "inner" and ctx.has_role("trace")
            return Print.text("index")

    expr = t(S(name())(*([x] * 2000)))
    viewer = expr.formatted(page_size=2, print=label).mathml_viewer()
    try:
        first = viewer.page()
        assert first["marker_starts"][0] == 500
        assert ">index</mi>" in first["html"]
        for action in ("preview", "open", "next", "previous", "back"):
            params = {"value": [0]} if action in ("preview", "open") else {}
            html = request(viewer, action, **params)["html"]
            assert ">index</mi>" in html
    finally:
        viewer.close()


def test_denominator_depth_matches_the_expression_tree():
    def label(atom, ctx):
        if atom == y:
            seen.append((ctx.role, ctx.depth))

    y = S(name())
    expr = S(name()) / y
    for mode in (PrintMode.Symbolica, PrintMode.Latex, PrintMode.Typst, PrintMode.MathML):
        seen = []
        expr.format(print=label, mode=mode)
        assert seen == [("denominator", 2)]


def test_named_script_retains_its_structural_role_and_settings():
    seen = []

    def remember(atom, ctx):
        seen.append((atom, ctx))

    x = S(name(), print=remember)
    t = S(name(), print=Print.text("T").subscript(Print.arg(0).in_role("leg")))
    t(x).format(custom_print_mode={"leg": 3})
    t(x).to_mathml()
    assert [ctx.custom_print_mode for _, ctx in seen] == [{"leg": 3}, {}]
    for atom, ctx in seen:
        assert atom == x and ctx.role == "subscript" and ctx.has_role("leg")


def test_role_metadata_preserves_script_and_fence_notation():
    index = Print.arg(0).in_role("leg")
    lower = S(name(), print=Print.text("p").subscript(index))
    upper = S(name(), print=Print.text("q").superscript(index))
    assert lower(4).format(num_sub_as_subscript=True) == "p₄"
    assert upper(4).format(num_exp_as_superscript=True) == "q⁴"
    args = Print.fenced("(", index, ")").in_role("body")
    call = S(name(), print=Print.sequence(["f", args]))
    assert call(4).format(mode=PrintMode.Typst) == "f(4)"

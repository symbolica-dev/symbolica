"""Accepted custom printer signatures for both symbol constructors."""

from symbolica import Expression, Print, PrintMode, S


strings: dict[str, str] = {"latex": r"\overline{a}"}
modes: dict[PrintMode, str] = {PrintMode.Typst: "#overline(a)"}
mixed: dict[str | PrintMode, str] = {**strings, **modes}

for formats in (strings, modes, mixed):
    symbol: Expression = S("print_typing_a", print=formats)
    symbols: list[Expression] = S("print_typing_b", "print_typing_c", print=formats)
    expression: Expression = Expression.symbol("print_typing_d", print=formats)
    expressions: list[Expression] = Expression.symbol(
        "print_typing_e", "print_typing_f", print=formats,
    )

S("print_typing_g", print={"latex": r"\overline{a}", PrintMode.Typst: "#overline(a)"})
S("print_typing_h", print=lambda _, mode, **kwargs: "custom")
isotope: Print = Print.text("C").multiscripts(
    left=[(Print.arg(0), Print.arg(1))], right=[(None, "+")],
)
carbon: Expression = S("print_typing_carbon", print=isotope)
slot_index: Print = Print.at(0, Print.arg(1))
tensor: Expression = S("print_typing_tensor", print=Print.text("T").superscript(slot_index))
chain: Print = Print.fenced("[", Print.factors(2), "]").scripts(Print.arg(0), Print.arg(1))
symbol.formatted(print=lambda atom, **options: chain)
labels: Print = Print.args(1, 4, separator="space")
momentum: Print = Print.text("p", style=("bold", "italic")).hat().subscript(Print.index(0))
slashed: Print = Print.arg(0).slashed().accent("tilde")

//! Regression tests for composing symbol notation with native MathML paging.
#![allow(deprecated)] // Exercise the original AtomView callbacks and paging entry points.
use std::sync::{Arc, LazyLock, Mutex};
use symbolica::{
    atom::SymbolBuilder,
    prelude::*,
    printer::{
        ColorMode, PrintFragment as P,
        mathml::{MathMlCursorCache, MathMlLayout, MathMlPageOptions},
    },
    wrap_symbol,
};

#[test]
fn registration_after_parsing_is_display_only() {
    let expr = parse!("display_tests::coef(x+y)");
    let symbol = expr.get_symbol().unwrap();
    let bytes = || {
        let mut out = vec![];
        symbol.export(&mut out).unwrap();
        out
    };
    let before = bytes();
    let file = expr.render().file().to_string();
    let display = P::fenced("[", P::arg(0), "]");
    symbol.register_display(display.clone()).unwrap();
    assert_eq!(symbol, symbol!("display_tests::coef", print = display));
    assert!(symbol.register_display(P::text("bad")).is_err());
    assert!(symbol.is_exportable());
    assert!(!symbol.has_semantic_callbacks());
    assert_eq!(before, bytes());
    assert_eq!(expr.render().file().to_string(), file);
    assert_eq!(expr.to_string(), "[x+y]");
    assert_eq!(expr, parse!("display_tests::coef(x+y)"));
    assert_eq!(parse!("display_tests::coef(x,y)").to_string(), "[x]");
    assert_eq!(parse!("display_tests::coef()").to_string(), "coef()");
    assert!(Symbol::SIN.register_display(P::text("bad")).is_err());
}

#[test]
fn callbacks_compose_with_static_notation() {
    let f = symbol!(
        "display_tests::tensor",
        print = |_, opts, _| {
            if opts.mode.is_sympy() {
                return None;
            }
            Some(P::sequence([
                P::text("T").subscript(P::arg(0)),
                P::fenced("(", P::arg(1), ")"),
            ]))
        }
    );
    assert!(!f.is_exportable());
    assert!(!f.has_semantic_callbacks());
    assert!(f.register_display(P::text("bad")).is_err());
    assert!(Symbol::PI.has_semantic_callbacks());
    let old = symbol!(
        "display_tests::old",
        print = |_, _, _| Some("legacy".into())
    );
    assert!(!old.is_exportable());
    assert!(!old.has_semantic_callbacks());
    let _ = symbol!(
        "display_tests::wrap",
        print = P::fenced("[", P::arg(0), "]")
    );
    let e = parse!("display_tests::tensor(i,display_tests::wrap(x))");
    assert_eq!(e.render().latex().to_string(), "T_{i}([x])");
    assert_eq!(e.render().typst().to_string(), "T_(i)([x])");
    assert!(e.render().sympy().to_string().contains("tensor"));
    let html = e.render().mathml().to_string();
    assert!(html.contains("<msub><mi>T</mi><mi>i</mi></msub>"), "{html}");
    assert!(html.contains("<mo>[</mo><mi>x</mi><mo>]</mo>"));
    let flat = f.get_print_function().unwrap();
    assert_eq!(
        flat(e.as_view(), &PrintOptions::mathml(), &PrintState::new()).unwrap(),
        html
    );
}

#[test]
fn builder_accepts_cached_and_mixed_print_outputs() {
    static FIRST: LazyLock<P> = LazyLock::new(|| P::arg(0));
    let first = SymbolBuilder::new(wrap_symbol!("display_tests::first"))
        .with_print_output(|_, _, _| Some(&*FIRST))
        .build()
        .unwrap();
    let layout = Arc::new(P::arg(1));
    let second = SymbolBuilder::new(wrap_symbol!("display_tests::second"))
        .with_print_output(move |_, _, _| Some(Arc::clone(&layout)))
        .build()
        .unwrap();
    assert_eq!(function!(first, 2, 6).to_string(), "2");
    assert_eq!(function!(second, 2, 6).to_string(), "6");
    let mixed = SymbolBuilder::new(wrap_symbol!("display_tests::mixed"))
        .with_print_output(|_, opts, _| {
            Some(if opts.mode.is_latex() {
                PrintOutput::Owned(P::arg(1))
            } else {
                PrintOutput::Borrowed(&FIRST)
            })
        })
        .build()
        .unwrap();
    let expr = function!(mixed, 2, 6);
    assert_eq!(expr.to_string(), "2");
    assert_eq!(expr.render().latex().to_string(), "6");
}

#[cfg(all(feature = "python_export", not(feature = "python_api")))]
#[test]
fn python_print_shares_its_layout_with_rust_callbacks() {
    use pyo3::prelude::{PyAnyMethods, Python};
    use symbolica::api::python::PythonPrint;

    Python::initialize();
    let layout = Python::attach(|py| {
        let class = py.get_type::<PythonPrint>();
        let obj = class.call_method1("arg", (1,)).unwrap();
        let layout = obj.extract::<PythonPrint>().unwrap();
        assert_eq!(layout.fragment(), &P::arg(1));
        let shared = obj.extract::<PythonPrint>().unwrap().into_shared();
        assert!(std::ptr::eq(layout.fragment(), shared.as_ref()));
        assert_eq!(layout.clone().into_fragment(), P::arg(1));
        layout
    });
    let f = SymbolBuilder::new(wrap_symbol!("display_tests::python_layout"))
        .with_print_output(move |_, _, _| Some(layout.clone()))
        .build()
        .unwrap();
    assert_eq!(function!(f, 2, 6).to_string(), "6");
    let expr = function!(f, 2, parse!("(a+b+c+d)^30").expand());
    let page = expr
        .as_view()
        .render_mathml_page(&PrintOptions::mathml(), &MathMlPageOptions::new().limit(5));
    assert_eq!(page.markers[0].path, [1]);
}

#[test]
fn borrowed_callbacks_choose_a_layout_for_each_render() {
    static BRACKET: LazyLock<P> = LazyLock::new(|| P::fenced("[", P::arg(0), "]"));
    static FRAC: LazyLock<P> = LazyLock::new(|| P::fraction(P::arg(0), P::arg(1)));
    let f = symbol!(
        "display_tests::borrowed",
        print = |_, opts, _| {
            Some(if opts.mode.is_latex() {
                &*FRAC
            } else {
                &*BRACKET
            })
        }
    );
    let one = function!(f, 1);
    let two = function!(f, 2, 3);
    assert_eq!(one.to_string(), "[1]");
    assert_eq!(function!(f, &one).to_string(), "[[1]]");
    assert_eq!(two.to_string(), "[2]");
    assert_eq!(two.render().latex().to_string(), r"\frac{2}{3}");
    assert!(one.render().latex().to_string().contains("borrowed"));
    let flat = f.get_print_function().unwrap();
    assert_eq!(
        flat(one.as_view(), &PrintOptions::new(), &PrintState::new()).as_deref(),
        Some("[1]")
    );
    assert_eq!(
        flat(two.as_view(), &PrintOptions::new(), &PrintState::new()).as_deref(),
        Some("[2]")
    );
}

#[test]
fn shared_templates_can_be_replaced_without_stale_validation() {
    let current = Arc::new(Mutex::new(Arc::new(P::fenced("[", P::arg(0), "]"))));
    let cache = current.clone();
    let f = symbol!(
        "display_tests::shared",
        print = move |_, _, _| { Some(Arc::clone(&cache.lock().unwrap())) }
    );
    let one = function!(f, 1);
    let two = function!(f, 2, 3);
    assert_eq!(one.to_string(), "[1]");
    assert_eq!(function!(f, 2).to_string(), "[2]");
    assert_eq!(two.to_string(), "[2]");
    {
        let mut entry = current.lock().unwrap();
        assert_eq!(Arc::strong_count(&entry), 1);
        *Arc::make_mut(&mut entry) = P::fenced("[", P::arguments(), "]");
    }
    assert_eq!(two.to_string(), "[2,3]");
    *current.lock().unwrap() = Arc::new(P::arg(1));
    assert_eq!(two.to_string(), "3");
    assert!(two.render().mathml().to_string().contains("<mn>3</mn>"));
    assert_eq!(one.to_string(), "shared(1)");
}

#[test]
fn user_defined_fragment_conversions_still_work() {
    struct Bracket;
    impl From<Bracket> for P {
        fn from(_: Bracket) -> P {
            P::fenced("[", P::arg(0), "]")
        }
    }
    let f = symbol!("display_tests::convert", print = |_, _, _| Some(Bracket));
    assert_eq!(function!(f, 2).to_string(), "[2]");
}

#[test]
fn argument_lists_resume_without_losing_the_wrapper() {
    let _ = symbol!(
        "display_tests::args",
        print = P::sequence([P::text("A&B"), P::fenced("<", P::arguments(), ">")])
    );
    let e = parse!("display_tests::args(a,b,c,d,e)");
    let opts = PrintOptions::mathml();
    let cache = MathMlCursorCache::new(e.as_view());
    for (start, end) in [(0, 2), (2, 4), (4, 5)] {
        let page = e
            .as_view()
            .render_mathml_page_cached(
                &opts,
                &MathMlPageOptions::new().start(start).limit(2),
                &cache,
                None,
            )
            .unwrap();
        assert_eq!((page.start, page.end, page.total), (start, end, 5));
        assert!(!page.opaque);
        assert!(page.html().contains("<mi>A&amp;B</mi>"));
        assert!(page.html().contains("<mo>&lt;</mo>"));
        assert!(page.html().contains("<mo>&gt;</mo>"));
        assert_eq!(
            page.markers.first().map(|m| m.start),
            (end < 5).then_some(end)
        );
    }
}

#[test]
fn large_nested_children_keep_their_original_paths() {
    static OUTER: LazyLock<P> = LazyLock::new(|| P::fenced("[", P::arg(0), "]"));
    let outer = symbol!("display_tests::outer", print = |_, _, _| Some(&*OUTER));
    let layout = Arc::new(P::text("T").subscript(P::arg(1)).superscript(P::arg(0)));
    let inner = symbol!(
        "display_tests::inner",
        print = move |_, _, _| Some(Arc::clone(&layout))
    );
    let sum = parse!("(x+y+z+w)^45").expand();
    let expr = function!(outer, function!(inner, 7, &sum));
    let cache = MathMlCursorCache::new(expr.as_view());
    let opts = PrintOptions::mathml();
    let page = expr
        .as_view()
        .render_mathml_page_cached(&opts, &MathMlPageOptions::new(), &cache, None)
        .unwrap();
    assert!(page.html().contains("<mo>[</mo>"));
    assert!(page.html().contains("<msub>"));
    assert!(page.html().contains("<msup>"));
    let marker = page.markers.iter().find(|m| m.path == [0, 1]).unwrap();
    let child = cache.locate(&marker.path).unwrap();
    assert_eq!(child, sum.as_view());
    let resumed = child.render_mathml_page(
        &opts,
        &MathMlPageOptions::new().start(marker.start).limit(5),
    );
    assert_eq!(resumed.total, 17296);
    assert_eq!(resumed.start, marker.start);
    assert!(resumed.end > resumed.start);
    for layout in MathMlLayout::all() {
        let page = expr
            .as_view()
            .render_mathml_page(&opts, &MathMlPageOptions::new().layout(layout));
        assert!(page.markers.iter().all(|m| cache.locate(&m.path).is_some()));
    }
}

#[test]
fn invalid_or_oversized_templates_never_hide_arguments() {
    let s = symbol!("display_tests::invalid");
    assert!(s.register_display(P::arg(1024)).is_err());
    assert!(
        s.register_display(P::sequence([P::arg(0), P::arg(0)]))
            .is_err()
    );
    assert!(
        s.register_display(P::sequence([P::arg(0), P::arguments()]))
            .is_err()
    );
    s.register_display(P::fenced("x".repeat(4096), P::arguments(), "]"))
        .unwrap();
    let e = parse!("display_tests::invalid(a,b,c)");
    let page = e
        .as_view()
        .render_mathml_page(&PrintOptions::mathml(), &MathMlPageOptions::new().limit(2));
    assert_eq!((page.end, page.total), (2, 3));
    assert!(page.html().contains("<mi>a</mi>"));
}

#[test]
fn scoped_printers_can_override_children_without_replacing_the_template() {
    let _ = symbol!(
        "display_tests::scope",
        print = P::fenced("[", P::arg(0), "]")
    );
    let expr = parse!("display_tests::scope(x)");
    let cache = MathMlCursorCache::new(expr.as_view());
    let mut calls = vec![];
    let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
        calls.push(atom.get_symbol().unwrap().get_stripped_name().to_owned());
        Ok(matches!(atom, AtomView::Var(_)).then(|| "<mi>χ</mi>".to_owned()))
    };
    let page = expr
        .as_view()
        .render_mathml_page_cached(
            &PrintOptions::mathml(),
            &MathMlPageOptions::new(),
            &cache,
            Some(&mut semantic),
        )
        .unwrap();
    assert_eq!(calls, ["scope", "x"]);
    assert!(page.html().contains("<mo>[</mo>"));
    assert!(page.html().contains("data-symbolica-path=\"0\"><mi>χ</mi>"));
}

#[test]
fn bare_argument_preserves_grouping_in_arithmetic() {
    let _ = symbol!("display_tests::bare", print = P::arg(0));
    for (input, expected) in [
        ("display_tests::bare(x+y)^2", "(x+y)^{2}"),
        ("2*display_tests::bare(x+y)", "2 (x+y)"),
    ] {
        let expr = parse!(input);
        assert_eq!(expr.render().latex().to_string(), expected);
        let html = expr.render().mathml().to_string();
        assert!(
            html.contains(">(</mo>") && html.contains(">)</mo>"),
            "{html}"
        );
    }
}

#[test]
fn print_accepts_strings_templates_and_legacy_callbacks() {
    use symbolica::try_symbol;
    fn legacy(_: AtomView<'_>, _: &PrintOptions, _: &PrintState) -> Option<String> {
        Some("old".to_owned())
    }
    fn template(_: AtomView<'_>, _: &PrintOptions, _: &PrintState) -> Option<P> {
        Some(P::fenced("[", P::arguments(), "]"))
    }

    let label = symbol!("display_tests::label", print = "R&D");
    assert!(label.is_exportable());
    assert_eq!(label.get_display(), Some(&P::text("R&D")));
    assert!(
        label
            .to_atom()
            .render()
            .mathml()
            .to_string()
            .contains("<mi>R&amp;D</mi>")
    );
    let owned = "R&D".to_owned();
    assert_eq!(
        try_symbol!("display_tests::label", print = owned).unwrap(),
        label
    );

    let old = symbol!("display_tests::named", print = legacy);
    assert_eq!(old.to_atom().to_string(), "old");
    let unchanged = symbol!("display_tests::unchanged", print = |_, _, _| None);
    assert!(unchanged.to_atom().to_string().ends_with("unchanged"));
    let inferred = symbol!(
        "display_tests::inferred",
        print = |_, opts, _| { opts.mode.is_mathml().then(|| "<mi>Z</mi>".into()) }
    );
    assert!(
        inferred
            .to_atom()
            .render()
            .mathml()
            .to_string()
            .contains("<mi>Z</mi>")
    );
    let symbol = try_symbol!("display_tests::template"; Symmetric; print = template).unwrap();
    assert_eq!(function!(symbol, 2, 1).to_string(), "[1,2]");
    let left = "[".to_string();
    let f = symbol!(
        "display_tests::moved",
        tags = ["display_tests::tag"],
        print = move |a, opt, _| {
            (a.get_symbol().is_some() && opt.mode.is_symbolica())
                .then(|| P::fenced(left.clone(), P::arg(0), "]"))
        },
        aliases = ["display_tests::alias"]
    );
    assert_eq!(function!(f, 1).to_string(), "[1]");
    let label: P = "q".into();
    assert_eq!(label, P::text("q"));
}

#[test]
fn forwarded_print_closures_keep_their_argument_types() {
    macro_rules! forwarded {
        ($printer:expr) => {
            symbol!("display_tests::forwarded", print = $printer)
        };
    }
    let f = forwarded!(|_, options, _| options.mode.is_latex().then(|| "L".into()));
    assert_eq!(f.to_atom().render().latex().to_string(), "L");
}

#[test]
fn vakint_scalar_products_after_parsing() {
    // From Vakint's tensor reduction tests. Keep the original numeric momenta.
    let expr = parse!("2*vakint::dot(vakint::k(1),vakint::k(2))");
    let file = expr.render().file().to_string();
    let k = symbol!(
        "vakint::k",
        print = P::styled("k", MathStyle::Bold).subscript(P::arg(0))
    );
    let dot = symbol!("vakint::dot", print = P::infix("·"));
    assert!(k.is_exportable() && dot.is_exportable());
    assert_eq!(expr.render().file().to_string(), file);
    assert_eq!(
        expr.render().latex().to_string(),
        r"2 (\mathbf{k}_{1}\cdot \mathbf{k}_{2})"
    );
    let html = expr.render().mathml().to_string();
    assert!(html.contains("<mo>·</mo>") && html.contains("𝐤"), "{html}");
    assert_eq!(html.matches("<msub>").count(), 2);
}

#[test]
fn infix_precedence_and_arity() {
    let _ = symbol!("display_tests::dot", print = P::infix("·"));
    let _ = symbol!("display_tests::minus", print = P::infix("-"));
    for (expr, expected) in [
        ("display_tests::dot(x+y,z)", r"(x+y)\cdot z"),
        ("display_tests::dot(x,y*z)", r"x\cdot (y z)"),
        ("display_tests::dot(x,y)^2", r"(x\cdot y)^{2}"),
        (
            "display_tests::dot(x,display_tests::dot(y,z))",
            r"x\cdot (y\cdot z)",
        ),
        ("display_tests::minus(x*y,z)", "x y-z"),
        (
            "display_tests::minus(x,display_tests::dot(y,z))",
            r"x-y\cdot z",
        ),
        ("display_tests::minus(x,y+z)", "x-(y+z)"),
        ("display_tests::dot(x,-1)", r"x\cdot (-1)"),
    ] {
        // Contain symbol creation order within this test.
        let e = parse!(expr, default_namespace = "infix_precedence");
        assert_eq!(e.render().latex().to_string(), expected, "{expr}");
        let html = e.render().mathml().to_string();
        assert_eq!(
            html.matches(">(</mo>").count(),
            expected.matches('(').count(),
            "{html}"
        );
    }
    assert_eq!(parse!("display_tests::dot(x,y,z)").to_string(), "x·y·z");
    assert_eq!(
        parse!("display_tests::dot(x,y)")
            .render()
            .typst()
            .to_string(),
        "x dot y"
    );
}

#[test]
fn infix_joins_all_operands_and_preserves_explicit_layouts() {
    let concat = symbol!("infix_tests::concat", print = P::infix("++"));
    assert_eq!(function!(concat, 1).to_string(), "concat(1)");
    assert_eq!(function!(concat, 1, 2, 3).to_string(), "1++2++3");
    let swap = symbol!(
        "infix_tests::swap",
        print = P::infix_between(P::arg(1), "++", P::arg(0))
    );
    assert_eq!(function!(swap, 1, 2).to_string(), "2++1");
    assert_eq!(function!(swap, 1, 2, 3).to_string(), "2++1");
    assert_eq!(function!(swap, 1).to_string(), "swap(1)");

    let plus = symbol!(
        "infix_tests::oplus",
        print = P::infix("⊕").with_precedence(Precedence::Sum)
    );
    let e = function!(plus, 1, parse!("a*b"), 3);
    assert_eq!(e.render().latex().to_string(), r"1\oplus a b\oplus 3");
    assert_eq!(e.render().typst().to_string(), "1⊕a b⊕3");
}

#[test]
fn variadic_infix_pages_escape_repeated_separators() {
    let head = symbol!("infix_tests::rel", print = P::infix("<&"));
    let expr = function!(head, 1, 2, 3, 4, 5);
    for (start, end) in [(0, 2), (2, 4), (4, 5)] {
        let page = expr.as_view().render_mathml_page(
            &PrintOptions::mathml(),
            &MathMlPageOptions::new().start(start).limit(2),
        );
        assert_eq!((page.start, page.end, page.total), (start, end, 5));
        assert_eq!(
            page.markers.first().map(|m| m.start),
            (end < 5).then_some(end)
        );
        assert_eq!(
            page.html().matches("<mo>&lt;&amp;</mo>").count(),
            end - start - 1 + usize::from(end < 5)
        );
    }
}

#[test]
fn styled_identifiers_with_named_indices() {
    let _ = symbol!(
        "display_tests::index",
        print = P::styled("T", MathStyle::Calligraphic)
            .subscript(P::index(0))
            .superscript(P::index(1))
    );
    let e = parse!("display_tests::index(0,1)");
    assert_eq!(e.render().latex().to_string(), r"(\mathcal{T}_{i})^{j}");
    let html = e.render().mathml().to_string();
    assert!(
        html.contains("𝒯")
            && html.contains("data-symbolica-path=\"0\"><mi>i</mi>")
            && html.contains("data-symbolica-path=\"1\"><mi>j</mi>"),
        "{html}"
    );
    assert_eq!(
        parse!("display_tests::index(25,26)").to_string(),
        "(𝒯_(h))^(ii)"
    );
    assert_eq!(
        parse!("display_tests::index(x,-1)").to_string(),
        "(𝒯_(x))^(-1)"
    );
}

#[test]
fn precedence_flows_through_aliases_and_callbacks_once() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let dynamic = symbol!(
        "binding::dynamic",
        print = move |_, _, _| {
            counter.fetch_add(1, Ordering::Relaxed);
            Some(P::infix("⊕").with_precedence(Precedence::Sum))
        }
    );
    let alias = symbol!("binding::alias", print = P::sequence([P::arg(0)]));
    let dot = symbol!("binding::dot", print = P::infix("·"));
    let child = function!(alias, function!(alias, function!(dynamic, 1, 2)));
    let expr = function!(dot, &child, 3);
    for (opts, expected) in [
        (RenderOptions::new(), "(1⊕2)·3"),
        (RenderOptions::latex(), r"(1\oplus 2)\cdot 3"),
        (RenderOptions::typst(), "(1⊕2) dot 3"),
    ] {
        assert_eq!(expr.render_with(&opts).to_string(), expected);
        assert_eq!(calls.swap(0, Ordering::Relaxed), 1);
    }
    let html = expr.render().mathml().to_string();
    assert_eq!(html.matches(">(</mo>").count(), 1, "{html}");
    assert!(html.contains("<mo>⊕</mo>"));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn associative_operators_group_the_correct_side() {
    for (i, (assoc, expected)) in [
        (Associativity::NonAssociative, "(1⊕2)⊕(3⊕4)"),
        (Associativity::Left, "1⊕2⊕(3⊕4)"),
        (Associativity::Right, "(1⊕2)⊕3⊕4"),
        (Associativity::Both, "1⊕2⊕3⊕4"),
    ]
    .into_iter()
    .enumerate()
    {
        let op = InfixOperator::new("⊕", Precedence::Sum, assoc);
        let head = symbol!(format!("binding::assoc{i}"), print = P::infix(op));
        let expr = function!(head, function!(head, 1, 2), function!(head, 3, 4));
        assert_eq!(expr.to_string(), expected);
        let html = expr.render().mathml().to_string();
        assert_eq!(
            html.matches(">(</mo>").count(),
            expected.matches('(').count(),
            "{html}"
        );
    }
}

#[test]
fn fraction_is_a_single_structural_form_across_modes() {
    let quotient = symbol!(
        "binding::quotient",
        print = P::fraction(P::arg(0), P::arg(1))
    );
    let expr = function!(quotient, parse!("x+y"), parse!("a+b"));
    assert_eq!(expr.to_string(), "(x+y)/(a+b)");
    assert_eq!(expr.render().latex().to_string(), r"\frac{x+y}{a+b}");
    assert_eq!(expr.render().typst().to_string(), "frac(x+y,a+b)");
    let html = expr.render().mathml().to_string();
    assert!(
        html.contains("<mfrac>") && !html.contains(">(</mo>"),
        "{html}"
    );
    let nested = function!(quotient, 2, function!(quotient, 3, 4));
    assert_eq!(nested.to_string(), "2/(3/4)");
    assert_eq!(
        nested.render().latex().to_string(),
        r"\frac{2}{\frac{3}{4}}"
    );
    assert!(quotient.is_exportable());
}

#[test]
fn writer_failure_stops_before_rendering_children() {
    use std::fmt::{self, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static VISITS: AtomicUsize = AtomicUsize::new(0);
    struct Stop;
    impl Write for Stop {
        fn write_str(&mut self, _: &str) -> fmt::Result {
            Err(fmt::Error)
        }
    }
    let child = symbol!(
        "streaming::leaf",
        print = |_, _, _| {
            VISITS.fetch_add(1, Ordering::Relaxed);
            Some(P::text("x"))
        }
    );
    let cached = symbol!("streaming::cached", print = P::fenced("[", P::arg(0), "]"));
    let callback = symbol!(
        "streaming::dynamic",
        print = |_, _, _| Some(P::fenced("[", P::arg(0), "]"))
    );
    for outer in [cached, callback] {
        let expr = function!(outer, child);
        for opts in [
            RenderOptions::new(),
            RenderOptions::latex(),
            RenderOptions::typst(),
        ] {
            VISITS.store(0, Ordering::Relaxed);
            let printer = expr.render_with(&opts);
            assert!(write!(Stop, "{printer}").is_err());
            assert_eq!(VISITS.load(Ordering::Relaxed), 0);
            assert_eq!(printer.to_string(), "[x]");
            assert_eq!(VISITS.load(Ordering::Relaxed), 1);
        }
    }

    // A native scripted head must also write the head before asking either
    // the subscript or the argument for its custom display.
    let expr = function!(symbolica::transcendental::bessel_k(), child, child);
    for (opts, expected) in [
        (RenderOptions::latex(), r"K_{x}\!\left(x\right)"),
        (RenderOptions::typst(), "K_(x)(x)"),
    ] {
        VISITS.store(0, Ordering::Relaxed);
        let printer = expr.render_with(&opts);
        assert!(write!(Stop, "{printer}").is_err());
        assert_eq!(VISITS.load(Ordering::Relaxed), 0);
        assert_eq!(printer.to_string(), expected);
        assert_eq!(VISITS.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn native_and_custom_radicals_share_notation() {
    let sqrt = symbol!("streaming::square", print = P::root(P::arg(0), None));
    let nth = symbol!(
        "streaming::nth",
        print = P::root(P::arg(0), Some(P::arg(1)))
    );
    for (custom, native) in [
        (function!(sqrt, parse!("x+y")), parse!("(x+y)^(1/2)")),
        (function!(nth, parse!("x+y"), 3), parse!("(x+y)^(1/3)")),
    ] {
        for opts in [RenderOptions::latex(), RenderOptions::typst()] {
            assert_eq!(
                custom.render_with(&opts).to_string(),
                native.render_with(&opts).to_string()
            );
        }
    }
    let expr = function!(nth, parse!("(a+b+c+d)^30").expand(), 3);
    let page = expr
        .as_view()
        .render_mathml_page(&PrintOptions::mathml(), &MathMlPageOptions::new().limit(5));
    assert!(page.body().contains("<mroot>"));
    assert_eq!(page.markers.len(), 1);
    assert_eq!(page.markers[0].path, vec![0]);
    assert!(page.markers[0].start > 0);
}

#[test]
fn hiding_a_zero_order_keeps_the_original_path_into_a_custom_argument() {
    let bracket = symbol!("streaming::bracket", print = P::fenced("[", P::arg(0), "]"));
    let psi = symbolica::transcendental::polygamma();
    let sum = parse!("(a+b+c+d)^30").expand();
    for (order, latex, typst) in [
        (0, r"\psi\!\left([x]\right)", "psi([x])"),
        (2, r"\psi^{(2)}\!\left([x]\right)", "psi^((2))([x])"),
    ] {
        let small = function!(psi, order, function!(bracket, parse!("x")));
        assert_eq!(small.render().latex().to_string(), latex);
        assert_eq!(small.render().typst().to_string(), typst);

        let expr = function!(psi, order, function!(bracket, &sum));
        let cache = MathMlCursorCache::new(expr.as_view());
        let opts = PrintOptions::mathml();
        let page = expr
            .as_view()
            .render_mathml_page_cached(&opts, &MathMlPageOptions::new(), &cache, None)
            .unwrap();
        assert!(page.body().contains("<mi>ψ</mi>"));
        assert_eq!(page.body().starts_with("<mrow><msup>"), order != 0);
        assert!(page.body().contains("<mo>[</mo>"));
        let marker = page.markers.iter().find(|m| m.path == [1, 0]).unwrap();
        assert!(marker.start > 0);
        let child = cache.locate(&marker.path).unwrap();
        assert_eq!(child, sum.as_view());
        let resumed = child.render_mathml_page(
            &opts,
            &MathMlPageOptions::new().start(marker.start).limit(5),
        );
        assert_eq!(
            (resumed.start, resumed.end),
            (marker.start, marker.start + 5)
        );
    }
}

#[test]
fn conjugation_groups_across_native_and_custom_scripts() {
    let square = symbol!(
        "streaming::power",
        print = P::arg(0).superscript(P::text("2"))
    );
    let expr = function!(square, parse!("conj(z)"));
    assert_eq!(
        expr.render().latex().to_string(),
        r"\left({z}^{*}\right)^{2}"
    );
    assert_eq!(expr.render().typst().to_string(), "(z^*)^(2)");
    let html = expr.render().mathml().to_string();
    assert_eq!(html.matches("<mo>(</mo>").count(), 1, "{html}");
    let sum = symbol!("streaming::plus", print = P::infix("+"));
    let expr = function!(Symbol::CONJ, function!(sum, parse!("a"), parse!("b")));
    assert_eq!(expr.render().typst().to_string(), "(a+b)^*");
    let html = expr.render().mathml().to_string();
    assert_eq!(html.matches("<mo>(</mo>").count(), 1, "{html}");
}

#[test]
fn ordered_indices_and_aligned_scripts_have_distinct_layouts() {
    let r = symbol!(
        "display_tests::curvature",
        print = P::tensor("R", "^___").unwrap()
    );
    let expr = function!(r, 0, 1, 2, 3);
    assert_eq!(expr.to_string(), "R^(0)_(1,2,3)");
    assert_eq!(expr.render().latex().to_string(), r"R^{0}{}_{1\,2\,3}");
    assert_eq!(
        expr.render().typst().to_string(),
        r#"R^(0)""_(1 thin 2 thin 3)"#
    );
    let html = expr.render().mathml().to_string();
    assert!(html.contains("<mmultiscripts><mi>R</mi><none/>"), "{html}");
    assert_eq!(html.matches("<none/>").count(), 4);
    // Native leaves need no viewer path. Composite arguments are navigable.
    let child = parse!("f(x)");
    let children = function!(r, &child, &child, &child, &child);
    let html = children.render().mathml().to_string();
    for i in 0..4 {
        assert!(
            html.contains(&format!("data-symbolica-path=\"{i}\"")),
            "{html}"
        );
    }
    assert!(r.is_exportable());
    assert!(!function!(r, 0, 1).to_string().contains("R^"));

    let pair = symbol!(
        "display_tests::pair",
        print = P::text("T").scripts(P::arg(0), "a")
    );
    let expr = function!(pair, 2);
    assert_eq!(expr.to_string(), "T_(2)^(a)");
    assert_eq!(expr.render().latex().to_string(), r"T_{2}^{a}");
    assert_eq!(expr.render().typst().to_string(), "T_(2)^(a)");
    let html = expr.render().mathml().to_string();
    assert!(
        html.contains("<msubsup><mi>T</mi>") && html.contains("<mi>a</mi></msubsup>"),
        "{html}"
    );
    assert_eq!(expr.pow(2).render().latex().to_string(), "(T_{2}^{a})^{2}");
}

#[test]
fn multiscripts_keep_both_sides_and_each_aligned_column() {
    let form = P::text("T")
        .multiscripts(
            [P::arg(0).upper(), ScriptPair::both(P::arg(1), P::arg(2))],
            [ScriptPair::both(P::arg(3), P::arg(4)), P::arg(5).lower()],
        )
        .unwrap();
    let t = symbol!("display_tests::multiscripts", print = form);
    let expr = function!(t, 1, 2, 3, 4, 5, 6);
    assert!(t.is_exportable());
    assert_eq!(
        expr.render().latex().to_string(),
        r"{}^{1}{}_{2}^{3}T_{4}^{5}{}_{6}"
    );
    assert_eq!(
        expr.render().typst().to_string(),
        r#"attach("", tl: 1)attach(T, bl: 2, tl: 3)_(4)^(5)""_(6)"#
    );
    let html = expr.render().mathml().to_string();
    assert!(
        html.contains(concat!(
            "<mmultiscripts><mi>T</mi>",
            "<mrow><mn>4</mn></mrow><mrow><mn>5</mn></mrow>",
            "<mrow><mn>6</mn></mrow><none/><mprescripts/>",
            "<none/><mrow><mn>1</mn></mrow>",
            "<mrow><mn>2</mn></mrow><mrow><mn>3</mn></mrow></mmultiscripts>"
        )),
        "{html}"
    );
    assert_eq!(
        expr.pow(2).render().latex().to_string(),
        r"({}^{1}{}_{2}^{3}T_{4}^{5}{}_{6})^{2}"
    );

    let pre = symbol!(
        "display_tests::prescripts",
        print = P::text("C")
            .multiscripts([ScriptPair::both(P::arg(0), P::arg(1))], [])
            .unwrap()
    );
    let isotope = function!(pre, 6, 14);
    assert_eq!(
        isotope.pow(2).render().latex().to_string(),
        r"{}_{6}^{14}C^{2}"
    );
    assert!(P::text("T").multiscripts([], []).is_err());
    assert!(
        P::text("T")
            .multiscripts([P::arg(0).lower()], [P::arg(0).upper()])
            .is_err()
    );
    assert!(
        P::text("T")
            .multiscripts(std::iter::repeat(P::text("i").lower()), [])
            .is_err()
    );
    assert!(
        P::text("T")
            .multiscripts([], std::iter::repeat_n(ScriptPair::both("i", "j"), 512))
            .is_err()
    );
}

#[test]
fn tensor_positions_can_follow_each_call() {
    use IndexPosition::{Lower, Upper};

    let up = symbol!("display_tests::up", print = P::arg(0));
    let down = symbol!("display_tests::down", print = P::arg(0));
    let tensor = symbol!(
        "display_tests::dynamic_tensor",
        print = move |atom, _, _| {
            let AtomView::Fun(call) = atom else {
                return None;
            };
            let positions = call.iter().map(|arg| {
                if arg.get_symbol() == Some(up) {
                    Upper
                } else {
                    Lower
                }
            });
            P::text("T").positions(positions).ok()
        }
    );
    let a = function!(tensor, function!(up, 1), function!(down, 2));
    let b = function!(
        tensor,
        function!(down, 1),
        function!(up, 2),
        function!(down, 3)
    );
    assert_eq!(a.render().latex().to_string(), r"T^{1}{}_{2}");
    assert_eq!(b.to_string(), "T_(1)^(2)_(3)");
    assert_eq!(P::text("T").positions([Upper, Lower]), P::tensor("T", "^_"));
    assert!(P::text("T").positions([]).is_err());
    assert!(P::arg(0).positions([Upper]).is_err());
    assert!(
        P::text("T")
            .subscript(P::arg(0))
            .positions([Lower])
            .is_err()
    );
    assert!(P::text("T").positions([Lower; 1022]).is_ok());
    assert!(P::text("T").positions(std::iter::repeat(Upper)).is_err());
}

#[test]
fn tensor_indices_preserve_original_slots_and_validate_composition() {
    let base = P::styled("A", MathStyle::Bold);
    let pattern = base
        .clone()
        .indices([P::index(1).lower(), P::arg(0).upper(), P::text("b").lower()])
        .unwrap();
    assert_eq!(
        pattern,
        P::tensor_with_indices(base, "_^_", [P::index(1), P::arg(0), "b".into()]).unwrap()
    );
    assert!(
        P::text("T")
            .indices([P::arg(0).upper(), P::index(0).lower()])
            .is_err()
    );
    let t = symbol!("display_tests::permute", print = pattern);
    let expr = function!(t, 7, 0);
    assert_eq!(
        expr.render().latex().to_string(),
        r"\mathbf{A}_{i}{}^{7}{}_{b}"
    );
    let html = function!(t, parse!("f(7)"), 0)
        .render()
        .mathml()
        .to_string();
    assert!(
        html.find("data-symbolica-path=\"1\"").unwrap()
            < html.find("data-symbolica-path=\"0\"").unwrap()
    );
    assert!(P::tensor("T", "").is_err());
    assert!(P::tensor("T", "^x").is_err());
    assert!(P::tensor("T", &"_".repeat(1023)).is_err());
    assert!(P::tensor_with_indices("T", "__", [P::arg(0)]).is_err());
    assert!(P::tensor_with_indices("T", "_", [P::arg(0), P::arg(1)]).is_err());
    assert!(P::tensor_with_indices("T", "_^", [P::arg(0), P::index(0)]).is_err());
}

#[test]
fn at_selects_momentum_labels_for_a_gram_entry() {
    let gram = P::text("G").subscript(P::sequence([P::at(0, P::arg(0)), P::at(1, P::arg(0))]));
    let dot = symbol!("at_tests::gram", print = gram);
    let p = symbol!(
        "at_tests::momentum",
        print = P::text("p").subscript(P::arg(0))
    );
    let rep = parse!("mink(4)");
    let a = function!(p, 2, &rep);
    let b = function!(p, 3, &rep);
    assert_eq!(a.to_string(), "p_(2)");
    let expr = function!(dot, &a, &b);
    assert_eq!(expr.render().latex().to_string(), "G_{23}");
    let html = expr.render().mathml().to_string();
    assert!(
        html.contains("<msub><mi>G</mi>") && !html.contains("mink"),
        "{html}"
    );

    let label = symbol!("at_tests::second_label", print = P::at(1, P::arg(0)));
    assert_eq!(function!(label, &a, &b, 99).to_string(), "3");
    assert_eq!(
        function!(label, &a, 7, 99).to_string(),
        "second_label(p_(2),7,99)"
    );
}

#[test]
fn at_reuses_a_layout_and_keeps_original_descendant_paths() {
    let p = symbol!("at_tests::p", print = P::text("standalone"));
    let vector = Arc::new(P::text("p").subscript(P::arg(0)));
    let dot = symbol!(
        "at_tests::dot",
        print = P::infix_between(P::at(0, vector.clone()), "·", P::at(1, vector))
    );
    let rep = parse!("mink(4)");
    let right = function!(p, 3, &rep);
    let expr = function!(dot, function!(p, 2, &rep), &right);
    assert_eq!(right.to_string(), "standalone");
    assert_eq!(expr.to_string(), "p_(2)·p_(3)");
    assert_eq!(expr.render().latex().to_string(), r"p_{2}\cdot p_{3}");
    assert_eq!(expr.render().typst().to_string(), "p_(2) dot p_(3)");
    let sum = parse!("(a+b+c+d)^32").expand();
    let expr = function!(
        dot,
        function!(p, &sum, &rep),
        function!(p, parse!("g(3)"), &rep)
    );
    let cache = MathMlCursorCache::new(expr.as_view());
    let page = expr
        .as_view()
        .render_mathml_page_cached(
            &PrintOptions::mathml(),
            &MathMlPageOptions::new(),
            &cache,
            None,
        )
        .unwrap();
    assert!(page.html().contains("data-symbolica-path=\"0\""));
    assert!(page.html().contains("data-symbolica-path=\"1/0\""));
    assert!(!page.html().contains("mink"));
    assert_eq!(page.markers.len(), 1);
    assert_eq!(page.markers[0].path, [0, 0]);
    assert_eq!(cache.locate(&page.markers[0].path), Some(sum.as_view()));
}

#[test]
fn at_passes_precedence_through_multiple_scopes_and_prints_each_visible_child_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let visible = symbol!(
        "at_tests::visible",
        print = move |_, _, _| {
            counter.fetch_add(1, Ordering::Relaxed);
            Some(P::infix("+"))
        }
    );
    let wrapper = symbol!(
        "at_tests::wrapper",
        print = |_, _, _| -> Option<String> { panic!("a local layout must bypass the wrapper") }
    );
    let outer = symbol!(
        "at_tests::nested",
        print = P::infix_between(P::at(0, P::at(1, P::arg(1))), "·", P::arg(1))
    );
    let child = function!(wrapper, 4, function!(wrapper, 5, function!(visible, 1, 2)));
    let expr = function!(outer, child, 3);
    assert_eq!(expr.to_string(), "(1+2)·3");
    assert_eq!(calls.swap(0, Ordering::Relaxed), 1);
    let html = expr.render().mathml().to_string();
    assert!(html.contains("data-symbolica-path=\"0/1/1\""), "{html}");
    assert_eq!(html.matches(">(</mo>").count(), 1);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn at_preflights_nested_shapes_even_for_cached_callbacks() {
    static LAYOUT: LazyLock<P> = LazyLock::new(|| {
        P::sequence([
            P::text("prefix"),
            P::arg(0),
            P::at(1, P::at(0, P::index(1))),
        ])
    });
    let f = symbol!("at_tests::project", print = |_, _, _| Some(&*LAYOUT));
    let flat = f.get_print_function().unwrap();
    let valid = function!(f, 9, parse!("dual(mink(4,0))"));
    assert_eq!(valid.to_string(), "prefix9i");
    let html = valid.render().mathml().to_string();
    assert!(
        html.contains("data-symbolica-path=\"1/0/1\"><mi>i</mi>"),
        "{html}"
    );
    for bad in ["7", "dual(7)", "dual(mink(4))", "dual()"] {
        let expr = function!(f, 9, parse!(bad));
        for options in [PrintOptions::new(), PrintOptions::mathml()] {
            assert!(flat(expr.as_view(), &options, &PrintState::new()).is_none());
            let text = expr.render_with(&options.into()).to_string();
            assert!(!text.contains("prefix"), "{text}");
            assert!(text.contains("project"), "{text}");
        }
    }
    assert_eq!(valid.to_string(), "prefix9i");
    let invalid = symbol!("at_tests::invalid");
    for layout in [
        P::sequence([P::at(0, P::arg(1)), P::arg(0)]),
        P::at(0, P::sequence([P::index(1), P::arg(1)])),
        P::at(0, P::sequence([P::arguments(), P::arg(0)])),
        P::at(0, P::arg(1024)),
        (0..32).fold(P::arg(0), |p, _| P::at(0, p)),
    ] {
        assert!(invalid.register_display(layout).is_err());
    }
}

#[test]
fn at_argument_lists_expand_independently_of_root_paging() {
    use symbolica::printer::mathml::MathMlExpansion;
    let inner = symbol!("at_tests::args");
    let outer = symbol!(
        "at_tests::lists",
        print = P::sequence([
            P::at(0, P::fenced("[", P::arguments(), "]")),
            P::at(1, P::fenced("[", P::arguments(), "]")),
        ])
    );
    let list = FunctionBuilder::new(inner)
        .add_args((0..100).map(Atom::num))
        .finish();
    let expr = function!(outer, &list, &list);
    let cache = MathMlCursorCache::new(expr.as_view());
    let expanded = [MathMlExpansion::new(vec![1], 12)];
    let page = expr
        .as_view()
        .render_mathml_page_cached(
            &PrintOptions::mathml(),
            &MathMlPageOptions::new()
                .layout(MathMlLayout::COMPACT)
                .expansions(&expanded),
            &cache,
            None,
        )
        .unwrap();
    assert_eq!(page.total, 1);
    assert_eq!(page.markers.len(), 2);
    assert_eq!(page.markers[0].path, [0]);
    assert_eq!(page.markers[1].path, [1]);
    assert_eq!(page.markers[1].start, 12);
    assert!(page.markers[0].start < 12);
    assert_eq!(cache.locate(&page.markers[1].path), Some(list.as_view()));
    let short = function!(outer, function!(inner, 1, 2), function!(inner, 3));
    assert_eq!(short.to_string(), "[1,2][3]");
}

#[test]
fn ordered_factor_ranges_keep_endpoints_and_factor_precedence() {
    let chain = symbol!(
        "range_tests::chain",
        print = P::fenced("[", P::factors(2..), "]").scripts(P::arg(0), P::arg(1))
    );
    let value = function!(chain, 1, 2, parse!("a+b"), parse!("c"));
    assert_eq!(value.to_string(), "[(a+b)*c]_(1)^(2)");
    assert_eq!(value.render().latex().to_string(), "[(a+b) c]_{1}^{2}");
    assert_eq!(value.render().typst().to_string(), "[(a+b) c]_(1)^(2)");
    let html = value
        .render_with(&RenderOptions::mathml().multiplication_operator('·'))
        .to_string();
    assert!(html.contains("&#x2062;"), "{html}");
    assert_eq!(html.matches(">(</mo>").count(), 1, "{html}");
    let product = symbol!("range_tests::product", print = P::factors(1..));
    let power = parse!("range_tests::product(1,x,y)^2");
    assert_eq!(power.render().latex().to_string(), "(x y)^{2}");
    assert_eq!(function!(product, 0, 7).to_string(), "7");
    let labels = symbol!(
        "range_tests::labels",
        print = P::join(1..=2, ArgumentSeparator::Space)
    );
    let labels = function!(labels, 0, 4, 5, 6);
    assert_eq!(labels.to_string(), "4 5");
    assert_eq!(labels.render().latex().to_string(), r"4\,5");
    assert_eq!(labels.render().typst().to_string(), "4 thin 5");
}

#[test]
fn argument_ranges_validate_before_output_and_page_beyond_fixed_slots() {
    let invalid = symbol!("range_tests::invalid");
    for layout in [
        P::sequence([P::args(1..), P::arg(2)]),
        P::sequence([P::arg(2), P::args(1..=2)]),
        P::sequence([P::args(..1), P::args(1..)]),
        P::sequence([P::arguments(), P::args(1..)]),
    ] {
        assert!(invalid.register_display(layout).is_err());
    }
    let bounded = symbol!(
        "range_tests::bounded",
        print = P::fenced("[", P::args(2..305), "]")
    );
    assert!(function!(bounded, 1, 2).to_string().contains("bounded"));
    let expr = FunctionBuilder::new(bounded)
        .add_args((0..400).map(Atom::num))
        .finish();
    let cache = MathMlCursorCache::new(expr.as_view());
    for start in [0, 1, 200, 301] {
        let page = expr
            .as_view()
            .render_mathml_page_cached(
                &PrintOptions::mathml(),
                &MathMlPageOptions::new().start(start).limit(2),
                &cache,
                None,
            )
            .unwrap();
        assert_eq!((page.start, page.end, page.total), (start, start + 2, 303));
        assert_eq!(
            page.markers.first().map(|m| m.start),
            (start < 301).then_some(start + 2)
        );
        assert!(page.html().contains(&format!("<mn>{}</mn>", start + 2)));
        assert!(page.html().contains(&format!("<mn>{}</mn>", start + 3)));
        assert!(!page.html().contains(&format!("<mn>{}</mn>", start + 4)));
    }
    let wrapper = symbol!("range_tests::wrapper", print = P::at(0, P::args(1..3)));
    assert_eq!(function!(wrapper, parse!("f(1,2,3,4)")).to_string(), "2,3");
    assert!(
        function!(wrapper, parse!("f(1,2)"))
            .to_string()
            .contains("wrapper")
    );
}

#[test]
fn scoped_layouts_page_in_original_coordinates_and_delegate() {
    use symbolica::printer::mathml::MathMlAborted;
    let head = symbol!("range_tests::scoped", print = P::text("default"));
    let alias = symbol!("range_tests::alias", print = P::text("old"));
    let expr = function!(head, 21, 22, 23, function!(alias, 42), 25);
    let cache = MathMlCursorCache::new(expr.as_view());
    let opts = PrintOptions::mathml();
    let page = MathMlPageOptions::new().limit(1).start(1);
    let layout = Arc::new(P::fenced("[", P::args(2..), "]").subscript(P::arg(0)));
    let label = Arc::new(P::text("new"));
    let mut calls = Vec::new();
    let result = expr
        .as_view()
        .render_mathml_page_with_printer(&opts, &page, &cache, &mut |atom, _, _| {
            let symbol = atom.get_symbol().unwrap();
            calls.push(symbol);
            Ok(if symbol == head {
                Some(layout.clone())
            } else if symbol == alias {
                Some(label.clone())
            } else {
                None
            })
        })
        .unwrap();
    assert_eq!(calls, [head, alias]);
    assert_eq!((result.start, result.end, result.total), (1, 2, 3));
    assert!(result.html().contains("data-symbolica-path=\"3\""));
    assert!(result.html().contains("<mi>new</mi>"));
    assert!(result.html().contains("<mn>21</mn>"));
    assert_eq!(result.markers[0].start, 2);
    assert!(
        expr.as_view()
            .render_mathml_page(&opts, &page)
            .html()
            .contains("default")
    );
    static SHARED: LazyLock<P> = LazyLock::new(|| P::args(2..));
    let aborted =
        expr.as_view()
            .render_mathml_page_with_printer(&opts, &page, &cache, &mut |atom, _, _| {
                if atom.get_symbol() == Some(head) {
                    Ok(Some(&*SHARED))
                } else {
                    Err(MathMlAborted)
                }
            });
    assert!(aborted.is_err());
    let fallback = expr
        .as_view()
        .render_mathml_page_with_printer(&opts, &page, &cache, &mut |_, _, _| {
            Ok(Some(P::args(9..)))
        })
        .unwrap();
    assert!(fallback.html().contains("default"));
}

#[test]
fn styles_compose_in_any_order_and_conflicts_are_rejected() {
    use MathStyle as S;
    assert_eq!(S::Bold | S::Italic, S::Italic | S::Bold);
    assert_eq!(S::Bold | S::Bold, S::Bold);
    let label = symbol!("style_tests::letter");
    for style in [S::Upright | S::Italic, S::Fraktur | S::Blackboard | S::Bold] {
        assert!(label.register_display(P::styled("A", style).hat()).is_err());
    }
    let form = P::styled("A", S::Bold | S::Calligraphic);
    label.register_display(form.clone()).unwrap();
    let a = label.to_atom();
    assert_eq!(a.to_string(), "𝓐");
    assert_eq!(a.render().latex().to_string(), r"\boldsymbol{\mathcal{A}}");
    assert_eq!(a.render().typst().to_string(), "bold(cal(A))");
    assert!(a.render().mathml().to_string().contains("𝓐"));
    assert_eq!(form.clone().accent(Accent::Slashed), form.slashed());
}

#[test]
fn accents_scope_scripts_and_group_like_atoms() {
    let base = P::styled("p", MathStyle::Bold | MathStyle::Italic);
    let head = symbol!(
        "accent_tests::head",
        print = base.clone().hat().subscript(P::index(0))
    );
    let whole = symbol!(
        "accent_tests::whole",
        print = base.subscript(P::index(0)).hat()
    );
    let a = function!(head, 0);
    let b = function!(whole, 0);
    assert_eq!(a.to_string(), "hat(𝒑)_(i)");
    assert_eq!(b.to_string(), "hat(𝒑_(i))");
    assert_eq!(a.render().latex().to_string(), r"\hat{\boldsymbol{p}}_{i}");
    assert_eq!(
        b.render().latex().to_string(),
        r"\widehat{\boldsymbol{p}_{i}}"
    );
    assert_eq!(b.render().typst().to_string(), "hat(bold(italic(p))_(i))");
    let a = a.render().mathml().to_string();
    let b = b.render().mathml().to_string();
    assert!(a.contains("<msub><mover") && b.contains("<mover accent=\"true\"><mrow><msub>"));
    let over = symbol!(
        "accent_tests::over",
        print = P::infix("+").overline().superscript(P::text("n"))
    );
    let value = function!(over, 2, 3);
    assert_eq!(value.to_string(), "overline(2+3)^(n)");
    assert_eq!(value.render().latex().to_string(), r"\overline{2+3}^{n}");
    let bad = symbol!("accent_tests::bad");
    assert!(
        bad.register_display(P::sequence([P::arg(0).vec(), P::arg(0).bar()]))
            .is_err()
    );
}

#[test]
fn accented_argument_ranges_retain_page_boundaries() {
    let group = symbol!(
        "accent_tests::group",
        print = P::args(1..).underline().tilde()
    );
    let expr = function!(group, 0, 1, 2, 3, 4);
    assert_eq!(
        expr.render().typst().to_string(),
        r"tilde(underline(1\,2\,3\,4))"
    );
    let cache = MathMlCursorCache::new(expr.as_view());
    for start in [0, 2] {
        let page = expr
            .as_view()
            .render_mathml_page_cached(
                &PrintOptions::mathml(),
                &MathMlPageOptions::new().start(start).limit(2),
                &cache,
                None,
            )
            .unwrap();
        assert_eq!((page.start, page.end, page.total), (start, start + 2, 4));
        assert!(page.html().contains("<mover") && page.html().contains("<munder"));
        assert!(page.html().contains(&format!("<mn>{}</mn>", start + 1)));
        assert!(page.html().contains(&format!("<mn>{}</mn>", start + 2)));
        assert!(!page.html().contains(&format!("<mn>{}</mn>", start + 3)));
    }
}

#[test]
fn scoped_flat_overrides_descend_through_native_and_registered_layouts() {
    let f = symbol!(
        "scope_flat::f",
        print = P::fenced("[", P::at(0, P::arg(1)), "]")
    );
    let x = symbol!("scope_flat::x", print = P::text("old"));
    let expr = parse!("scope_flat::f(g(unused,scope_flat::x))^2");
    let alias = Arc::new(P::text("k"));
    let mut seen = Vec::new();
    for (opts, expected) in [
        (PrintOptions::new(), "[k]^2"),
        (PrintOptions::latex(), "[k]^{2}"),
        (PrintOptions::typst(), "[k]^2"),
    ] {
        seen.clear();
        let result = expr.as_view().format_with_printer(&opts, |a, _, _| {
            seen.push(a.get_symbol().unwrap());
            (a.get_symbol() == Some(x)).then(|| alias.clone())
        });
        assert_eq!(result, expected);
        assert_eq!(seen, [f, x]);
    }
    assert_eq!(expr.to_string(), "[old]^2");
    assert_eq!(
        expr.as_view()
            .try_format_with_printer(&PrintOptions::new(), true, |a, _, _| {
                if a.get_symbol() == Some(x) {
                    Err("stop")
                } else {
                    Ok(None::<P>)
                }
            }),
        Err(PrintError::Callback("stop"))
    );
    let err = expr
        .as_view()
        .try_format_with_printer(&PrintOptions::new(), true, |a, _, _| {
            Ok::<_, ()>((a.get_symbol() == Some(x)).then(|| P::arg(0)))
        })
        .unwrap_err();
    let PrintError::Rejected(rejection) = err else {
        panic!()
    };
    assert_eq!(rejection.path, [0, 0, 1]);
}

#[test]
fn validation_and_rejections_are_distinct_from_paging() {
    let template = P::at(0, P::arg(1));
    template.validate().unwrap();
    template
        .validate_for(parse!("f(g(a,b),extra)").as_view())
        .unwrap();
    assert!(template.validate_for(parse!("f(g(a))").as_view()).is_err());
    assert!(P::arg(1).validate_for(parse!("f(a)").as_view()).is_err());
    assert!(P::sequence([P::arg(0), P::arg(0)]).validate().is_err());
    let bad = symbol!("scope_bad::bad", print = P::arg(2));
    let expr = function!(symbol!("scope_bad::root"), 1, function!(bad, 2));
    let opts = PrintOptions::mathml();
    let page = expr
        .as_view()
        .render_mathml_page(&opts, &MathMlPageOptions::new());
    assert!(!page.is_partial());
    assert_eq!(page.check_prints().unwrap_err().path, [1]);
    let page = expr
        .as_view()
        .render_mathml_page(&opts, &MathMlPageOptions::new().limit(1));
    assert!(page.is_partial());
    assert!(page.check_prints().is_ok());
    let limits = symbolica::printer::mathml::MathMlLimits::new();
    assert!(matches!(
        expr.as_view().render_mathml(&opts, &limits.strict(true)),
        Err(PrintError::Rejected(_))
    ));
}

#[test]
fn complete_mathml_has_explicit_limits_and_no_page_boundaries() {
    use symbolica::printer::mathml::MathMlLimits;
    let opts = PrintOptions::mathml().max_terms(Some(1));
    let limits = MathMlLimits::new();
    let f = symbol!("scope_export::f", print = P::infix("⊗"));
    let g = symbol!("scope_export::g");
    let expr = function!(g, f.call_args((0..700).map(Atom::num)));
    let view = expr.as_view();
    let html = view.render_mathml(&opts, &limits).unwrap();
    assert!(html.starts_with("<math ") && html.ends_with("</math>"));
    assert!(
        !html.contains('⋯')
            && !html.contains("data-symbolica-path")
            && !html.contains("data-symbolica-marker")
    );
    assert_eq!(html.matches("<mo>⊗</mo>").count(), 699);
    assert!(html.contains("<mn>699</mn>"));
    assert_eq!(
        view.render_mathml(&opts, &limits.max_bytes(html.len()))
            .unwrap(),
        html
    );
    assert_eq!(
        view.render_mathml(&opts, &limits.max_bytes(html.len() - 1)),
        Err(PrintError::ByteLimit)
    );
    assert_eq!(
        view.render_mathml(&opts, &limits.max_nodes(701)),
        Err(PrintError::NodeLimit)
    );
    assert_eq!(
        view.render_mathml(&opts, &limits.max_depth(2)),
        Err(PrintError::DepthLimit)
    );
    assert_eq!(
        view.render_mathml_with_printer(&opts, &limits, |_, _, _| Err::<Option<P>, _>("abort")),
        Err(PrintError::Callback("abort"))
    );
    let long = Arc::new(P::text("λ".repeat(3000)));
    let html = view
        .render_mathml_with_printer(&opts, &limits, |a, _, _| {
            Ok::<_, ()>((a.get_symbol() == Some(f)).then(|| long.clone()))
        })
        .unwrap();
    assert_eq!(html.matches('λ').count(), 3000);
    let page = view
        .render_mathml_page_with_printer(
            &opts,
            &MathMlPageOptions::new(),
            &MathMlCursorCache::new(view),
            &mut |a, _, _| Ok((a.get_symbol() == Some(f)).then(|| long.clone())),
        )
        .unwrap();
    assert_eq!(page.check_prints().unwrap_err().path, [0]);
}

#[test]
fn structured_plain_output_honors_color_and_script_settings() {
    let f = symbol!(
        "scope_flat::styled",
        print = P::fenced("[", P::text("T").superscript(P::arg(0)), "]")
    );
    let plain = RenderOptions::new()
        .num_exp_as_superscript(true)
        .color_mode(ColorMode::Never);
    for (n, expected) in [(0, "[T⁰]"), (-12, "[T⁻¹²]")] {
        let expr = function!(f, n);
        assert_eq!(expr.render_with(&plain).to_string(), expected);
        let colored = expr
            .render_with(&plain.clone().color_mode(ColorMode::Always))
            .to_string();
        assert!(colored.contains("\x1b[") && colored.contains(&expected[1..expected.len() - 1]));
    }
    assert_eq!(
        function!(f, 2)
            .render_with(&plain.num_exp_as_superscript(false))
            .to_string(),
        "[T^(2)]"
    );
}

#[test]
fn complete_mathml_charges_inline_slots_and_preserves_arithmetic() {
    use symbolica::printer::mathml::MathMlLimits;
    let opts = PrintOptions::mathml();
    let limits = MathMlLimits::new();
    let f = symbol!("scope_export::indexed", print = P::at(0, P::index(0)));
    let expr = function!(f, parse!("g(2)"));
    assert_eq!(
        expr.as_view().render_mathml(&opts, &limits.max_depth(2)),
        Err(PrintError::DepthLimit)
    );
    assert_eq!(
        expr.as_view().render_mathml(&opts, &limits.max_nodes(2)),
        Err(PrintError::NodeLimit)
    );
    let body = expr
        .as_view()
        .render_mathml(&opts, &limits.max_nodes(3))
        .unwrap();
    assert!(body.contains("<mi>k</mi>") && !body.contains("data-symbolica-path"));
    let expr = parse!("(1+x)/(y+z)");
    let html = expr.as_view().render_mathml(&opts, &limits).unwrap();
    assert!(html.contains("<mfrac") && html.contains("<mi>z</mi>"));
    assert_eq!(
        expr.as_view()
            .render_mathml(&opts, &limits.max_bytes(html.len()))
            .unwrap(),
        html
    );
}

#[test]
fn derivative_notation_preserves_children_and_scoped_heads() {
    use symbolica::printer::mathml::MathMlLimits;
    let opts = PrintOptions::new().num_exp_as_superscript(true);
    let limits = MathMlLimits::new().strict(true);
    let h = symbol!("H");
    for (src, expected) in [
        ("der(T(i),H(T(i)),T(i))", "der(T(i),[T(i)],T(i))"),
        ("der(1,H(T(i)),x)", "der(1,[T(i)],x)"),
        ("der(T(i),f,x)", "der(T(i),f,x)"),
        ("der(-1,f,x)", "der(-1,f,x)"),
        ("der(1/2,f,x)", "der(1/2,f,x)"),
    ] {
        let expr = parse!(src);
        let layout =
            |a: AtomView<'_>| (a.get_symbol() == Some(h)).then(|| P::fenced("[", P::arg(0), "]"));
        let view = expr.as_view();
        assert_eq!(
            view.format_with_printer(&opts, |a, _, _| layout(a)),
            expected
        );
        let html = view
            .render_mathml_with_printer(&opts, &limits, |a, _, _| Ok::<_, ()>(layout(a)))
            .unwrap();
        assert!(html.contains("<mi>der</mi>"), "{html}");
        assert_eq!(
            html.matches("<mi>T</mi>").count(),
            expected.matches("T(").count()
        );
        assert_eq!(html.contains("<mo>[</mo>"), expected.contains('['));
        assert_eq!(
            view.render_mathml_page(&opts, &MathMlPageOptions::new())
                .total,
            3
        );
    }

    let expr = parse!("der(1,H,x)");
    let view = expr.as_view();
    let alias = |a: AtomView<'_>| (a.get_symbol() == Some(h)).then(|| P::text("K"));
    assert_eq!(
        view.format_with_printer(&opts, |a, _, _| alias(a)),
        "K⁽¹⁾(x)"
    );
    let html = view
        .render_mathml_with_printer(&opts, &limits, |a, _, _| Ok::<_, ()>(alias(a)))
        .unwrap();
    assert!(
        html.contains("<msup>") && html.contains("<mi>K</mi>"),
        "{html}"
    );
    let err = view
        .render_mathml_with_printer(&opts, &limits, |a, _, _| {
            Ok::<_, ()>((a.get_symbol() == Some(h)).then(|| P::arg(2)))
        })
        .unwrap_err();
    assert!(matches!(err, PrintError::Rejected(r) if r.path == [1]));
}

#[test]
fn mathml_sum_children_inherit_their_immediate_context() {
    use symbolica::printer::mathml::MathMlLimits;
    let expr = parse!("g(f(x)+y)");
    let view = expr.as_view();
    let opts = PrintOptions::mathml();
    let state = PrintState {
        level: 7,
        in_product: true,
        ..PrintState::new()
    };
    let mut seen = Vec::new();
    view.render_mathml_with_printer(
        &opts,
        &MathMlLimits::new().initial_state(state),
        |_, _, s| {
            seen.push((s.level, s.in_product, s.in_sum));
            Ok::<_, ()>(None::<P>)
        },
    )
    .unwrap();
    seen.sort();
    assert_eq!(
        seen,
        [
            (7, true, false),
            (9, false, true),
            (9, false, true),
            (10, false, false)
        ]
    );
    seen.clear();
    view.render_mathml_page_with_printer(
        &opts,
        &MathMlPageOptions::new(),
        &MathMlCursorCache::new(view),
        &mut |_, _, s| {
            seen.push((s.level, s.in_product, s.in_sum));
            Ok(None::<P>)
        },
    )
    .unwrap();
    seen.sort();
    assert_eq!(
        seen,
        [
            (0, false, false),
            (2, false, true),
            (2, false, true),
            (3, false, false)
        ]
    );
}

#[test]
fn high_argument_slots_preserve_scope_and_range_checks() {
    for i in [63, 64, 127, 128, 256, 1023] {
        P::sequence([P::arg(i), P::args(..i)]).validate().unwrap();
        P::sequence([P::arg(i), P::args(i + 1..)])
            .validate()
            .unwrap();
        assert!(P::sequence([P::arg(i), P::args(i..)]).validate().is_err());
        assert!(P::sequence([P::args(..=i), P::arg(i)]).validate().is_err());
        assert!(P::sequence([P::arg(i), P::index(i)]).validate().is_err());
    }
    let slot = symbol!("high_slots::slot");
    let tensor = symbol!("high_slots::tensor", print = P::at(256, P::arg(1)));
    let expr = tensor.call_args((0..=256).map(|i| function!(slot, 4, i)));
    assert_eq!(expr.to_string(), "256");
    let page = expr
        .as_view()
        .render_mathml_page(&PrintOptions::mathml(), &MathMlPageOptions::new());
    page.check_prints().unwrap();
    assert!(page.body().contains("<mn>256</mn>"), "{}", page.body());
    assert!(P::arg(257).validate_for(expr.as_view()).is_err());
}

#[test]
fn registered_first_preserves_structured_output_and_delegates_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use symbolica::printer::mathml::MathMlLimits;
    let layout = Arc::new(P::text("L".repeat(5000)));
    let calls = Arc::new(AtomicUsize::new(0));
    let head = SymbolBuilder::new(wrap_symbol!("order_tests::custom"))
        .with_print_output({
            let calls = calls.clone();
            let layout = layout.clone();
            move |a, _, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                matches!(a, AtomView::Fun(_)).then(|| layout.clone())
            }
        })
        .build()
        .unwrap();
    let atom = function!(head, 1);
    let opts = PrintOptions::new().printer_order(PrinterOrder::RegisteredFirst);
    let callback = head.get_print_output().unwrap();
    let Some(PrintOutput::Shared(output)) = callback(atom.as_view(), &opts, &PrintState::new())
    else {
        panic!("expected the original shared layout")
    };
    assert!(Arc::ptr_eq(&output, &layout));
    let html = atom
        .as_view()
        .render_mathml_with_printer(
            &opts,
            &MathMlLimits::new().strict(true),
            |_, _, _| -> Result<Option<P>, ()> { panic!("already handled") },
        )
        .unwrap();
    assert!(html.contains(&"L".repeat(5000)));
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    let var = parse!("order_tests::custom");
    for options in [
        opts.clone(),
        PrintOptions::mathml().printer_order(PrinterOrder::RegisteredFirst),
    ] {
        calls.store(0, Ordering::Relaxed);
        let mut scoped = 0;
        let result = var.as_view().format_with_printer(&options, |_, _, _| {
            scoped += 1;
            None::<P>
        });
        assert!(result.contains("custom"));
        assert_eq!((calls.load(Ordering::Relaxed), scoped), (1, 1));
    }
}

#[test]
fn oversized_raw_layouts_fall_back_to_pageable_arguments() {
    use symbolica::printer::mathml::MathMlLimits;
    let head = symbol!(
        "raw_budget::root",
        print = |_, _, _| Some(format!("<mi>{}</mi>", "x".repeat(5000)))
    );
    let atom = function!(head, 1, 2, 3);
    let opts = PrintOptions::mathml();
    let view = atom.as_view();
    let page = view.render_mathml_page(&opts, &MathMlPageOptions::new().limit(2));
    assert_eq!((page.end, page.total), (2, 3));
    assert_eq!(page.check_prints().unwrap_err().path, Vec::<usize>::new());
    assert_eq!(page.markers.len(), 1);
    assert_eq!(page.markers[0].start, 2);
    assert!(page.body().contains("<mn>1</mn>"));
    assert!(
        view.render_mathml(&opts, &MathMlLimits::new().strict(true))
            .unwrap()
            .contains(&"x".repeat(5000))
    );
}

#[test]
fn map_arg_uses_the_selected_child_layout_once_without_mutating_it() {
    use symbolica::printer::mathml::MathMlLimits;
    let layout = Arc::new(P::text("p").subscript(P::index(0)));
    let cached = layout.clone();
    let p = symbol!(
        "map_tests::component",
        print = move |_, _, _| Some(cached.clone())
    );
    let hat = symbol!(
        "map_tests::hat",
        print = P::map_arg(0, |child| child.map_base(P::hat))
    );
    let child = function!(p, 1);
    let expr = function!(hat, &child);
    assert_eq!(expr.to_string(), "hat(p)_(j)");
    assert_eq!(child.to_string(), "p_(j)");
    let mut called = 0;
    let local = |a: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
        (a.get_symbol() == Some(p)).then(|| {
            called += 1;
            P::text("q").superscript(P::arg(0))
        })
    };
    assert_eq!(
        expr.as_view()
            .format_with_printer(&PrintOptions::new(), local),
        "hat(q)^(1)"
    );
    assert_eq!(called, 1);
    let opts = PrintOptions::mathml().printer_order(PrinterOrder::RegisteredFirst);
    let html = expr
        .as_view()
        .render_mathml_with_printer(
            &opts,
            &MathMlLimits::new().strict(true),
            |_, _, _| -> Result<Option<P>, ()> { panic!("already handled") },
        )
        .unwrap();
    assert!(
        html.contains("<msub>") && html.contains("<mover") && html.contains("<mi>j</mi>"),
        "{html}"
    );
    assert_eq!(*layout, P::text("p").subscript(P::index(0)));
}

#[test]
fn mapped_native_children_keep_paths_and_budget_without_redispatch() {
    use symbolica::printer::mathml::MathMlLimits;
    let outer = symbol!("map_tests::wrap", print = P::map_arg(0, P::hat));
    let h = symbol!("map_tests::h");
    let inner = h.call_args((0..100).map(Atom::num));
    let expr = function!(outer, &inner);
    let mut calls = 0;
    let result = expr
        .as_view()
        .format_with_printer(&PrintOptions::new(), |a, _, _| {
            calls += usize::from(a.get_symbol() == Some(h));
            None::<P>
        });
    assert!(result.starts_with("hat(h(0,1,2,"));
    assert_eq!(calls, 1);
    let math = PrintOptions::mathml();
    let page = expr.as_view().render_mathml_page(
        &math,
        &MathMlPageOptions::new().layout(MathMlLayout::COMPACT),
    );
    assert!(page.body().contains("<mover"));
    assert_eq!(page.markers[0].path, [0]);
    let limits = MathMlLimits::new().strict(true);
    assert_eq!(
        expr.as_view().render_mathml(&math, &limits.max_nodes(101)),
        Err(PrintError::NodeLimit)
    );
    let full = expr
        .as_view()
        .render_mathml(&math, &limits.max_nodes(102))
        .unwrap();
    assert!(full.contains("<mn>99</mn>"));
    assert!(!full.contains("data-symbolica-marker"));
    assert_eq!(function!(outer, parse!("x+y")).to_string(), "hat(x+y)");
    let squared = symbol!(
        "map_tests::square",
        print = P::map_arg(0, |child| child.superscript(P::text("a")))
    );
    assert_eq!(function!(squared, parse!("x+y")).to_string(), "(x+y)^(a)");
}

#[test]
fn mapped_layout_validation_reports_the_original_child() {
    let bad = symbol!("map_tests::bad", print = P::map_arg(0, |_| P::arg(2)));
    let p = symbol!("map_tests::label", print = P::text("L"));
    let expr = function!(bad, function!(p, 3));
    assert_eq!(expr.to_string(), "L");
    let page = expr
        .as_view()
        .render_mathml_page(&PrintOptions::mathml(), &MathMlPageOptions::new());
    assert_eq!(page.check_prints().unwrap_err().path, [0]);
    assert!(page.body().contains("<mi>L</mi>"));
    assert!(
        P::sequence([P::arg(0), P::map_arg(0, P::hat)])
            .validate()
            .is_err()
    );
    assert!(P::sequence([P::Native, P::arg(0)]).validate().is_err());
    assert!(P::sequence([P::Native, P::Native]).validate().is_err());
}

#[test]
fn algebraic_variables_use_registered_printers_and_signed_offsets() {
    use symbolica::{domains::SelfRing, printer::mathml::AlgebraicMathMl};
    let x = symbol!("map_tests::x", print = |_, _, _| Some(P::text("K")));
    let mut p = MultivariatePolynomial::<_, u32>::new(&Z, Some(1), Arc::new(vec![x.into()]));
    p.append_monomial_back(Integer::from(2), &[2]);
    let base = Series::new(&Q, None, Arc::new(x.into()), (-2).into(), 3.into());
    let s = base.monomial(2.into(), 2.into());
    let opts = PrintOptions::new().double_star_for_exponentiation(true);
    assert_eq!(p.format_string(&opts, PrintState::new()), "2*K**2");
    assert_eq!(
        s.format_string(&opts, PrintState::new()),
        "2*(K+2)**2+𝒪((K+2)**5)"
    );
    let page = MathMlPageOptions::new();
    let math = PrintOptions::mathml();
    for page in [
        p.page(&math, &[], &page).unwrap(),
        s.page(&math, &[], &page).unwrap(),
    ] {
        assert!(page.body().contains("<mi>K</mi>"), "{}", page.body());
    }
}

#[test]
fn mapped_native_grouping_depends_on_the_transformed_layout() {
    use symbolica::printer::mathml::MathMlLimits;
    let identity = symbol!(
        "map_tests::identity_power",
        print = P::map_arg(0, |child| child).superscript(P::text("n"))
    );
    let replaced = symbol!(
        "map_tests::constant_power",
        print = P::map_arg(0, |_| P::text("x")).superscript(P::text("n"))
    );
    let sum = parse!("x+y");
    let math = |head| {
        function!(head, &sum)
            .as_view()
            .render_mathml(&PrintOptions::mathml(), &MathMlLimits::new())
            .unwrap()
    };
    assert!(math(identity).contains(">(</mo>"));
    assert!(!math(replaced).contains(">(</mo>"));
    assert_eq!(function!(identity, &sum).to_string(), "(x+y)^(n)");
    assert_eq!(function!(replaced, &sum).to_string(), "x^(n)");
}

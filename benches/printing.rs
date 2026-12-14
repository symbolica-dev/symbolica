//! Run with cargo bench --features symbolica_benchmarks --bench printing.
//! To profile temporary allocations, add --no-default-features and include
//! integer-gmp,float-mpfr in the feature list. The output buffer is reused.
use std::{
    fmt::Write,
    hint::black_box,
    sync::{Arc, LazyLock},
};
use symbolica::{prelude::*, printer::mathml::MathMlPageOptions};

#[cfg(not(feature = "faster_alloc"))]
#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

fn template() -> PrintFragment {
    use PrintFragment as P;
    P::sequence([P::text("f"), P::fenced("(", P::arg(0), ")")]).with_precedence(Precedence::Atom)
}

fn expression(case: &str, head: Symbol) -> Atom {
    let (base, depth) = match case {
        "wide" => return Atom::sum((0..5000i64).map(|i| function!(head, i))),
        "nested" => (parse!("x"), 128),
        "large" => (parse!("(a+b+c+d)^45").expand(), 64),
        "sum" => (parse!("(a+b+c+d)^45").expand(), 1),
        _ => unreachable!(),
    };
    (0..depth).fold(base, |arg, _| function!(head, &arg))
}

fn render(bencher: divan::Bencher, case: &str, head: Symbol) {
    let mut options = PrintOptions::new();
    options.bracket_level_colors = None;
    options.color_top_level_sum = false;
    let expr = expression(case, head);
    let printer = expr.printer(options.clone());
    let mut buf = printer.to_string();
    let expected = expression(case, symbol!("native::f"))
        .printer(options)
        .to_string();
    assert_eq!(buf, expected);
    bencher.bench_local(|| {
        buf.clear();
        write!(&mut buf, "{printer}").unwrap();
        black_box(&buf);
    });
}

const CASES: [&str; 3] = ["wide", "nested", "large"];

#[divan::bench(args = CASES)]
fn native(bencher: divan::Bencher, case: &str) {
    render(bencher, case, symbol!("native::f"));
}

#[divan::bench(args = CASES)]
fn registered(bencher: divan::Bencher, case: &str) {
    render(bencher, case, symbol!("registered::f", print = template()));
}

#[divan::bench(args = ["wide", "sum"])]
fn mathml_page(bencher: divan::Bencher, case: &str) {
    let expr = expression(case, symbol!("registered::f", print = template()));
    let opts = PrintOptions::mathml();
    let page = MathMlPageOptions::new().limit(25);
    let render = || expr.as_view().render_mathml_page(&opts, &page);
    assert!(!render().markers.is_empty());
    bencher.bench_local(render);
}

#[divan::bench(args = CASES)]
fn callback(bencher: divan::Bencher, case: &str) {
    static HEAD: LazyLock<Symbol> =
        LazyLock::new(|| symbol!("dynamic::f", print = |_, _, _| Some(template())));
    render(bencher, case, *HEAD);
}

#[divan::bench(args = CASES)]
fn borrowed_callback(bencher: divan::Bencher, case: &str) {
    static LAYOUT: LazyLock<PrintFragment> = LazyLock::new(template);
    static HEAD: LazyLock<Symbol> =
        LazyLock::new(|| symbol!("borrowed::f", print = |_, _, _| Some(&*LAYOUT)));
    render(bencher, case, *HEAD);
}

#[divan::bench(args = CASES)]
fn shared_callback(bencher: divan::Bencher, case: &str) {
    static HEAD: LazyLock<Symbol> = LazyLock::new(|| {
        let layout = Arc::new(template());
        symbol!(
            "shared::f",
            print = move |_, _, _| Some(Arc::clone(&layout))
        )
    });
    render(bencher, case, *HEAD);
}

fn render_notation(bencher: divan::Bencher, mode: &str, expr: Atom) {
    let options = match mode {
        "latex" => PrintOptions::latex(),
        "typst" => PrintOptions::typst(),
        "mathml" => PrintOptions::mathml(),
        _ => unreachable!(),
    };
    let printer = expr.printer(options);
    let mut buf = printer.to_string();
    bencher.bench_local(|| {
        buf.clear();
        write!(&mut buf, "{printer}").unwrap();
        black_box(&buf);
    });
}

#[divan::bench(args = ["latex", "typst", "mathml"])]
fn builtins(bencher: divan::Bencher, mode: &str) {
    let expr = parse!("gamma(x)+abs(x)+conj(x)+polygamma(2,x)+bessel_k(n,x)+polylog(2,x)");
    render_notation(bencher, mode, expr);
}

// Exercise the layout dispatch repeatedly with distinct, nontrivial arguments.
// MathML renders a bounded page of the sum.
#[divan::bench(args = ["latex", "typst", "mathml"])]
fn builtins_wide(bencher: divan::Bencher, mode: &str) {
    use symbolica::transcendental as t;
    let f = symbol!("native::f");
    let expr = Atom::sum((1..=5000i64).map(|i| {
        let x = function!(f, i);
        match i % 6 {
            0 => function!(t::gamma(), x),
            1 => function!(Symbol::ABS, x),
            2 => function!(Symbol::CONJ, x),
            3 => function!(t::polygamma(), 2, x),
            4 => function!(t::bessel_k(), 2, x),
            _ => function!(t::polylog(), 2, x),
        }
    }));
    render_notation(bencher, mode, expr);
}

// The input calls have the same arity. The rendered lengths vary by layout.
// The fixed and callback tensor cases produce identical output.
fn render_columns(bencher: divan::Bencher, mode: &str, head: Symbol) {
    let expr = Atom::sum((1..=5000i64).map(|i| function!(head, i, 1, 2, 3)));
    render_notation(bencher, mode, expr);
}

#[divan::bench(args = ["latex", "typst", "mathml"])]
fn plain_call(bencher: divan::Bencher, mode: &str) {
    render_columns(bencher, mode, symbol!("native::T"));
}

#[divan::bench(args = ["latex", "typst", "mathml"])]
fn fixed_tensor(bencher: divan::Bencher, mode: &str) {
    let head = symbol!(
        "registered::T",
        print = PrintFragment::tensor("T", "^___").unwrap()
    );
    render_columns(bencher, mode, head);
}

#[divan::bench(args = ["latex", "typst", "mathml"])]
fn dynamic_tensor(bencher: divan::Bencher, mode: &str) {
    static HEAD: LazyLock<Symbol> = LazyLock::new(|| {
        symbol!(
            "dynamic::T",
            print = |_, _, _| {
                use IndexPosition::{Lower, Upper};
                PrintFragment::text("T")
                    .positions([Upper, Lower, Lower, Lower])
                    .ok()
            }
        )
    });
    render_columns(bencher, mode, *HEAD);
}

#[divan::bench(args = ["latex", "typst", "mathml"])]
fn borrowed_tensor(bencher: divan::Bencher, mode: &str) {
    static LAYOUT: LazyLock<PrintFragment> =
        LazyLock::new(|| PrintFragment::tensor("T", "^___").unwrap());
    static HEAD: LazyLock<Symbol> =
        LazyLock::new(|| symbol!("borrowed::T", print = |_, _, _| Some(&*LAYOUT)));
    render_columns(bencher, mode, *HEAD);
}

#[divan::bench(args = ["latex", "typst", "mathml"])]
fn shared_tensor(bencher: divan::Bencher, mode: &str) {
    static HEAD: LazyLock<Symbol> = LazyLock::new(|| {
        let layout = Arc::new(PrintFragment::tensor("T", "^___").unwrap());
        symbol!(
            "shared::T",
            print = move |_, _, _| Some(Arc::clone(&layout))
        )
    });
    render_columns(bencher, mode, *HEAD);
}

#[divan::bench(args = ["latex", "typst", "mathml"])]
fn mixed_columns(bencher: divan::Bencher, mode: &str) {
    use PrintFragment as P;
    let head = symbol!(
        "mixed::T",
        print = P::text("T")
            .multiscripts(
                [ScriptPair::both(P::arg(0), P::arg(1))],
                [P::arg(2).upper(), P::arg(3).lower()],
            )
            .unwrap()
    );
    render_columns(bencher, mode, head);
}

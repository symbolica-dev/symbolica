//! Run with --html to write a standalone MathML page to stdout.

use std::sync::Arc;
use symbolica::{
    prelude::*,
    printer::{
        PrintFragment as P,
        mathml::{MathMlLimits, MathMlPageOptions},
    },
};

fn polynomial<R: Ring>(
    ring: &R,
    variable: Symbol,
    coefficients: Vec<R::Element>,
) -> UnivariatePolynomial<R> {
    UnivariatePolynomial::from_coefficients(ring, coefficients, Arc::new(variable.into()))
}

fn main() -> Result<(), PrintError> {
    symbol!(
        "p",
        print = P::styled("p", MathStyle::Bold).subscript(P::arg(0))
    );
    symbol!("dot"; Linear; print = P::infix("·"));
    let dot = parse!("dot(p(1),p(2,5))");

    // Build 1 + z + (1 + x + y) z² - z³ in Z[x][y][z].
    let (x, y, z) = symbol!("x", "y", "z");
    let a = polynomial(&Z, x, vec![1.into(), 1.into()]);
    let rx = UnivariatePolynomialRing::from_polynomial(&a);
    let b = polynomial(&rx, y, vec![a, rx.one()]);
    let ry = UnivariatePolynomialRing::from_polynomial(&b);
    let f = polynomial(&ry, z, vec![ry.one(), ry.one(), b, ry.neg(&ry.one())]);

    // Use q_x, q_y and q_z only for polynomial variables in this view.
    let labels =
        [x, y, z].map(|s| Arc::new(P::text("q").subscript(P::text(s.get_stripped_name()))));
    let components = |atom: AtomView<'_>, ctx: PrintContext<'_>| {
        let symbol = atom.get_symbol()?;
        if ctx.role() != PrintRole::Variable {
            return None;
        }
        [x, y, z]
            .iter()
            .position(|s| *s == symbol)
            .map(|i| labels[i].clone())
    };
    let options = RenderOptions::new()
        .num_exp_as_superscript(true)
        .multiplication_operator('·');
    let mut render = Render::new(options).with_print(components);
    if std::env::args().nth(1).as_deref() == Some("--html") {
        let page = MathMlPageOptions::new().limit(2);
        let first = render.mathml_page(&f, &page)?;
        let second = render.mathml_page(&f, &page.start(first.end))?;
        let limits = MathMlLimits::new();
        println!(r#"<!doctype html><meta charset="utf-8"><title>Nested polynomials</title>"#);
        println!("<p>{}</p>", render.mathml(&dot, &limits)?);
        println!("<p>{}</p>", first.static_html());
        println!(
            "<details><summary>Next two terms</summary>{}</details>",
            second.static_html()
        );
        println!("<p>{}</p>", render.mathml(&f, &limits)?);
    } else {
        println!("{dot}");
        println!("{}", dot.render().latex());
        println!(
            "{}",
            render.mathml(&dot, &MathMlLimits::new().preserve_letters(true))?
        );
        println!("{}", parse!("(-x^3)^x").render().mathml());
        println!("{f}");
        println!("{}", render.format(&f)?);
        let column = Matrix::new_vec(
            vec![f.one(), f.clone()],
            UnivariatePolynomialRing::from_polynomial(&f),
        );
        println!(
            "{}",
            Render::new(RenderOptions::latex())
                .with_print(components)
                .format(&column)?
        );
    }
    Ok(())
}

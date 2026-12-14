//! Regression tests for preserving structure and notation across ring boundaries.
use std::sync::Arc;
use symbolica::{
    prelude::*,
    printer::legacy::{PrintOptions, PrintState},
    printer::mathml::{MathMlExpansion, MathMlLimits as Limits, MathMlPageOptions as Page},
};

fn plain() -> Render<'static> {
    Render::new(RenderOptions::new().color_mode(ColorMode::Never))
}

fn poly<R: Ring>(
    r: &R,
    x: Symbol,
    terms: impl IntoIterator<Item = (R::Element, u16)>,
) -> MultivariatePolynomial<R> {
    let mut p = MultivariatePolynomial::new(r, None, Arc::new(vec![x.into()]));
    for (coeff, exp) in terms {
        p.append_monomial_back(coeff, &[exp]);
    }
    p
}

#[test]
fn constants_are_transparent_at_every_level() {
    let (x, y, z) = symbol!("tower::x", "tower::y", "tower::z");
    let one = poly(&Z, x, [(1.into(), 0)]);
    let rx = PolynomialRing::from_poly(&one);
    let one_y = poly(&rx, y, [(one.clone(), 0)]);
    let ry = PolynomialRing::from_poly(&one_y);
    let one_z = poly(&ry, z, [(one_y.clone(), 0)]);
    let minus = ry.neg(&one_y);
    let just_z = poly(&ry, z, [(one_y.clone(), 1)]);
    let signed = poly(&ry, z, [(one_y.clone(), 0), (one_y.clone(), 1), (minus, 2)]);
    let sum = poly(&Z, x, [(1.into(), 0), (1.into(), 1)]);
    let nested = poly(&rx, y, [(sum, 0), (one.clone(), 1)]);
    let grouped = poly(&ry, z, [(one_y.clone(), 0), (nested, 1)]);
    let mut r = plain();
    for (p, expected) in [
        (&one_z, "1"),
        (&just_z, "z"),
        (&signed, "1+z-z^2"),
        (&grouped, "1+(1+x+y)*z"),
    ] {
        assert_eq!(r.format(p).unwrap(), expected);
        assert_eq!(p.to_string(), p.render().to_string());
    }
    assert_eq!(signed.render().latex().to_string(), "1+z-z^{2}");
    assert_eq!(just_z.render().typst().to_string(), "z");
    let m = r.mathml(&signed, &Limits::new()).unwrap();
    assert_eq!(m.matches("<mn>1</mn>").count(), 1, "{m}");
    assert!(m.contains(">−</mo>"), "{m}");
    assert!(m.contains(">+</mo>"), "{m}");
    let m = r.mathml(&just_z, &Limits::new()).unwrap();
    assert!(m.contains("<mi>z</mi>") && !m.contains("<mn>1</mn>"), "{m}");
    let m = r.mathml(&grouped, &Limits::new()).unwrap();
    assert!(m.contains(">(</mo>") && m.contains(">)</mo>"), "{m}");
}

#[test]
fn only_trivial_fractions_forward_the_unit_context() {
    let x = symbol!("tower::u");
    let p = poly(
        &Q,
        x,
        [
            (1.into(), 0),
            (1.into(), 1),
            ((1, 2).into(), 2),
            ((-1, 3).into(), 3),
        ],
    );
    assert_eq!(plain().format(&p).unwrap(), "1+u+1/2*u^2-1/3*u^3");
    let m = Render::default().mathml(&p, &Limits::new()).unwrap();
    assert!(m.contains("<mfrac><mn>1</mn><mn>2</mn></mfrac>"), "{m}");
    assert!(
        m.contains(r#"<mo form="infix">−</mo><mfrac><mn>1</mn>"#),
        "{m}"
    );
    assert!(p.render().latex().to_string().contains(r"-\frac{1}{3}u"));
    assert!(p.render().typst().to_string().contains("-frac(1,3)"));
    let one = poly(&Z, x, [(1.into(), 0)]);
    let sum = poly(&Z, x, [(1.into(), 0), (1.into(), 1)]);
    let rp = RationalPolynomial {
        numerator: one,
        denominator: sum,
    };
    assert_eq!(Render::default().format(&rp).unwrap(), "1/(1+u)");
}

#[test]
fn variable_layout_checks_are_shared_only_within_one_render() {
    let x = symbol!("page_parts::cached");
    let p = poly(&Z, x, [(1.into(), 1), (1.into(), 2)]);
    let label = Arc::new(PrintFragment::text("x"));
    let mut counts = vec![];
    let mut render = plain().with_print(|_, _| {
        counts.push(Arc::weak_count(&label));
        Some(label.clone())
    });
    render.format(&p).unwrap();
    render.mathml_page(&p, &Page::new()).unwrap();
    render.mathml(&p, &Limits::new()).unwrap();
    drop(render);
    assert_eq!(counts, [0, 1, 0, 1, 0, 1]);
    assert_eq!(Arc::weak_count(&label), 0);
}

#[test]
fn quotient_pages_skip_the_other_operand() {
    let (x, y) = symbol!("page_parts::x", "page_parts::y");
    let q = RationalPolynomial {
        numerator: poly(&Z, x, [(1.into(), 1)]),
        denominator: poly(&Z, y, [(1.into(), 0), (1.into(), 1), (1.into(), 2)]),
    };
    let mut seen = vec![];
    let mut render = plain().with_print(|a, ctx| {
        seen.push((a.get_symbol().unwrap(), ctx.depth()));
        None::<PrintFragment>
    });
    let opts = Page::new().start(1).limit(1);
    assert!(render.mathml_page_at(&q, &[2], &opts).unwrap().is_none());
    let page = render.mathml_page_at(&q, &[1], &opts).unwrap().unwrap();
    assert_eq!((page.start, page.end, page.total), (1, 2, 3));
    assert!(page.markers[0].path.is_empty());
    assert!(page.body().contains("data-symbolica-flow"));
    drop(render);
    assert_eq!(seen, [(y, 3)]);
}

fn matrix() -> Matrix<PolynomialRing<AtomField>> {
    let r = AtomField::new();
    let x = symbol!("tower::v");
    let entries = ["tower::b", "tower::a"].map(|name| poly(&r, x, [(parse!(name), 2)]));
    Matrix::new_vec(Vec::from(entries), PolynomialRing::new(r))
}

#[test]
fn callback_reaches_only_visible_children() {
    let mut seen = vec![];
    let mut render = plain().with_print(|a, ctx| {
        assert_eq!(ctx.mode(), PrintMode::MathML);
        seen.push((a.get_symbol().unwrap(), ctx.role()));
        None::<PrintFragment>
    });
    let page = render
        .mathml_page(&matrix(), &Page::new().limit(1))
        .unwrap();
    assert_eq!((page.start, page.end, page.total), (0, 1, 2));
    drop(render);
    let (b, v) = symbol!("tower::b", "tower::v");
    assert_eq!(
        seen,
        [(b, PrintRole::Coefficient), (v, PrintRole::Variable)]
    );
}

#[test]
fn scopes_restore_after_errors() {
    let mut fail = true;
    let mut render = plain().with_try_print(|_, ctx| {
        if std::mem::take(&mut fail) {
            return Err("stop");
        }
        let name = if ctx.depth() == 0 { "R" } else { "N" };
        Ok(Some(PrintFragment::text(name)))
    });
    assert_eq!(render.format(&matrix()), Err(PrintError::Callback("stop")));
    assert_eq!(render.format(&parse!("a")).unwrap(), "R");
    assert_eq!(render.format(&matrix()).unwrap(), "{{N*N^2},{N*N^2}}");
}

#[test]
fn legacy_options_use_render_defaults_for_new_settings() {
    let options = RenderOptions::from(PrintOptions::new().num_exp_as_superscript(true));
    assert!(options.style.num_exp_as_superscript);
    assert!(!options.style.num_sub_as_subscript);
    assert_eq!(options.printer_order, PrinterOrder::ScopedFirst);
}

#[test]
fn contextual_and_legacy_registration_coexist() {
    let x = symbol!(
        "tower::contextual",
        print = |_, ctx| Some(PrintFragment::text(if ctx.role() == PrintRole::Variable {
            "X"
        } else {
            "A"
        }))
    );
    let y = symbol!(
        "tower::old",
        print = |_, o, _| Some(PrintFragment::text(if o.mode.is_latex() {
            "Y"
        } else {
            "B"
        }))
    );
    let p = poly(&Z, x, [(1.into(), 1)]);
    assert_eq!(Render::default().format(&p).unwrap(), "X");
    assert_eq!(Atom::var(x).to_string(), "A");
    let mut r = Render::new(RenderOptions::latex().printer_order(PrinterOrder::RegisteredFirst))
        .with_print(|_, _| Some(PrintFragment::text("local")));
    assert_eq!(r.format(&Atom::var(y)).unwrap(), "Y");
    assert_eq!(r.format(&p).unwrap(), "X");
}

#[test]
fn series_and_expansion_points_share_the_callback() {
    let f = AtomField::new();
    let base = Series::new(
        &f,
        None,
        Arc::new(symbol!("tower::s").into()),
        parse!("tower::c"),
        3.into(),
    );
    let s = base.monomial(parse!("tower::a"), 2.into());
    let mut r = plain().with_print(|a, _| {
        Some(PrintFragment::text(
            a.get_symbol()?.get_stripped_name().to_uppercase(),
        ))
    });
    assert_eq!(r.format(&s).unwrap(), "A*(S-C)^2+𝒪((S-C)^5)");
    let m = r.mathml(&s, &Limits::new()).unwrap();
    for name in ["A", "S", "C"] {
        assert!(m.contains(&format!("<mi>{name}</mi>")), "{m}");
    }
}

#[test]
fn export_is_complete_and_limits_are_global() {
    let p = poly(
        &Z,
        symbol!("tower::w"),
        (0..121).map(|n| (Integer::from(1), n)),
    );
    let mut r = Render::new(RenderOptions::new().max_terms(1));
    let page = r.mathml_page(&p, &Page::new().limit(4)).unwrap();
    assert_eq!((page.start, page.end, page.total), (0, 4, 121));
    assert_eq!(page.markers.len(), 1);
    let m = r.mathml(&p, &Limits::new()).unwrap();
    assert_eq!(m.matches("<mi>w</mi>").count(), 120);
    assert!(!m.contains("marker") && !m.contains('⋯'));
    assert_eq!(
        r.mathml(&p, &Limits::new().max_bytes(m.len() - 1)),
        Err(PrintError::ByteLimit)
    );
    assert_eq!(
        r.mathml(&p, &Limits::new().max_nodes(8)),
        Err(PrintError::NodeLimit)
    );
    assert_eq!(
        r.mathml(&p, &Limits::new().max_depth(1)),
        Err(PrintError::DepthLimit)
    );
}

#[test]
fn marker_paths_are_relative_to_matrix_entries() {
    let m = Matrix::new_vec(vec![parse!("a+b+c"), parse!("d+e+f")], AtomField::new());
    let opts = Page::new().limit(2);
    let mut r = plain();
    let page = r.mathml_page(&m, &opts).unwrap();
    assert_eq!(
        page.markers
            .iter()
            .map(|m| m.path.clone())
            .collect::<Vec<_>>(),
        [vec![0], vec![1]]
    );
    let expanded = r
        .mathml_page(&m, &opts.expansions(&[MathMlExpansion::new(vec![0], 3)]))
        .unwrap();
    assert_eq!(expanded.markers.len(), 1);
    assert_eq!(expanded.markers[0].path, [1]);
}

#[test]
fn nested_rejection_paths_and_callback_failures() {
    let value = matrix();
    let mut r = Render::default()
        .strict(true)
        .with_print(|_, ctx| (ctx.role() == PrintRole::Variable).then(|| PrintFragment::arg(5)));
    for err in [
        r.format(&value).unwrap_err(),
        r.mathml_page(&value, &Page::new()).unwrap_err(),
        r.mathml(&value, &Limits::new()).unwrap_err(),
    ] {
        let PrintError::Rejected(rejection) = err else {
            panic!("{err:?}")
        };
        assert_eq!(rejection.path, [0, 0, 1]);
    }
    let mut r = Render::default().with_try_print(|_, _| Err::<Option<PrintFragment>, _>(42));
    assert_eq!(
        r.mathml(&value, &Limits::new()),
        Err(PrintError::Callback(42))
    );
    assert_eq!(
        r.mathml_page(&value, &Page::new()),
        Err(PrintError::Callback(42))
    );
}

#[test]
fn writing_stops_immediately_on_error() {
    struct NoOutput;
    impl std::fmt::Write for NoOutput {
        fn write_str(&mut self, _: &str) -> std::fmt::Result {
            Err(std::fmt::Error)
        }
    }
    let mut render = Render::default()
        .with_print(|_, _| -> Option<PrintFragment> { panic!("should not visit entries") });
    assert_eq!(
        render.write_to(&matrix(), &mut NoOutput),
        Err(PrintError::Write)
    );
}

#[test]
fn large_integer_format_is_independent_of_polynomial_syntax() {
    let n = Z.pow(&Integer::from(2), 256);
    let p = poly(&Z, symbol!("tower::n"), [(n.clone(), 0)]);
    let rp = RationalPolynomial {
        numerator: p.clone(),
        denominator: p.one(),
    };
    let options = RenderOptions::new().explicit_rational_polynomial(true);
    assert_eq!(
        Render::new(options.clone()).format(&rp).unwrap(),
        format!("[{n}]")
    );
    let options = options
        .explicit_rational_polynomial(false)
        .integer_format(IntegerFormat::HexLarge);
    assert!(Render::new(options).format(&rp).unwrap().starts_with("#1"));
}

#[test]
fn numeric_scope_and_mixed_quotients() {
    use symbolica::domains::rational::FractionField;
    let field = Zp::new(7);
    let n = field.wrap(field.to_element(6));
    let opts = RenderOptions::new().symmetric_finite_field(true);
    assert_eq!(Render::new(opts).format(&n).unwrap(), "-1");
    let x = symbol!("tower::t");
    let one = poly(&Z, x, [(1.into(), 0)]);
    let den = poly(&Z, x, [(1.into(), 0), (1.into(), 1)]);
    let r = FractionField::new(PolynomialRing::from_poly(&den));
    let c = r.to_element(one, den, false);
    let p = poly(&r, symbol!("tower::w"), [(c, 1), (r.one(), 2)]);
    let mut render = plain();
    assert_eq!(render.format(&p).unwrap(), "1/(1+t)*w+w^2");
    let html = render.mathml(&p, &Limits::new()).unwrap();
    assert_eq!(html.matches("<mn>1</mn>").count(), 2, "{html}");
}

#[test]
fn wide_rows_and_products_are_bounded_only_in_previews() {
    use symbolica::poly::PolyVariable;
    let mut render = plain();
    let row = Vector::new(vec![Integer::from(7); 2_000], Z);
    let page = render.mathml_page(&row, &Page::new()).unwrap();
    assert!(page.is_partial());
    assert!(page.body().len() < 18_000);
    assert_eq!(
        page.body().matches("<mtd>").count(),
        page.body().matches("</mtd>").count()
    );
    let all = render.mathml(&row, &Limits::new()).unwrap();
    assert_eq!(all.matches("<mn>7</mn>").count(), 2_000);

    let vars = Arc::new((0..2_000).map(PolyVariable::Temporary).collect());
    let mut product = MultivariatePolynomial::<_, u16>::new(&Z, None, vars);
    product.append_monomial_back(1.into(), &[1; 2_000]);
    let page = render.mathml_page(&product, &Page::new()).unwrap();
    assert!(page.is_partial());
    assert!(page.body().len() < 18_000);
    let all = render.mathml(&product, &Limits::new()).unwrap();
    assert_eq!(all.matches("<msub>").count(), 2_000);
}

#[test]
fn dense_and_sparse_polynomials_can_alternate_in_a_tower() {
    use symbolica::poly::univariate::{UnivariatePolynomial as Dense, UnivariatePolynomialRing};
    use symbolica::printer::mathml::AlgebraicMathMl;
    let (x, y, z) = symbol!("mixed_tower::x", "mixed_tower::y", "mixed_tower::z");
    let xsum = Dense::from_coefficients(&Z, vec![1.into(), 1.into()], Arc::new(x.into()));
    let rx = UnivariatePolynomialRing::from_polynomial(&xsum);
    let ysum = poly(&rx, y, [(xsum, 0), (rx.one(), 1)]);
    let ry = PolynomialRing::from_poly(&ysum);
    let dense = |coeffs| Dense::from_coefficients(&ry, coeffs, Arc::new(z.into()));
    let q = dense(vec![ry.zero(), ysum, ry.zero(), ry.one()]);
    let mut render = plain();
    assert_eq!(render.format(&q).unwrap(), "(1+x+y)*z+z^3");
    let opts = Page::new().limit(1);
    let page = render.mathml_page(&q, &opts).unwrap();
    let paths: Vec<_> = page.markers.into_iter().map(|m| m.path).collect();
    assert_eq!(paths, [vec![0, 0, 0, 0], vec![0, 0], vec![]]);
    let inner = render
        .mathml_page_at(&q, &[0, 0, 0, 0], &opts.start(1))
        .unwrap()
        .unwrap();
    assert_eq!((inner.start, inner.end, inner.total), (1, 2, 2));
    assert!(inner.body().contains("<mi>x</mi>"));
    let expansions = [
        MathMlExpansion::new(vec![0, 0], 2),
        MathMlExpansion::new(vec![0, 0, 0, 0], 2),
    ];
    let expanded = render
        .mathml_page(&q, &opts.expansions(&expansions))
        .unwrap();
    let legacy = q.page(&PrintOptions::mathml(), &[], &opts).unwrap();
    assert_eq!(expanded.body(), legacy.body());
    let page = render.mathml_page(&q, &opts.start(1)).unwrap();
    assert_eq!((page.start, page.end, page.total), (1, 2, 2));
    assert!(page.body().contains("<mn>3</mn>"));
}

#[test]
fn render_presets_and_terminal_defaults_are_shared() {
    let expr = parse!("display_api::x^2");
    let x = symbol!("display_api::x");
    let p = expr.to_polynomial::<_, u16>(&Z, [x]);
    assert_eq!(p.to_string(), expr.to_string());
    assert_eq!(p.render().to_string(), expr.to_string());
    assert_eq!(x.render().file().to_string(), "display_api::x");
    assert_eq!(p.render().file_no_namespace().to_string(), "x^2");
    assert_eq!(p.render().latex().to_string(), "x^{2}");
    let opts = RenderOptions::new().num_exp_as_superscript(true);
    assert_eq!(p.render().latex().with(&opts).to_string(), "x²");
    assert_eq!(p.render().with(&opts).latex().to_string(), "x^{2}");
    assert!(p.render().mathml().to_string().contains("<msup>"));
    let vector = Vector::new(vec![expr.clone()], AtomField::new());
    assert_eq!(vector.render().to_string(), format!("{{{expr}}}"));
}

#[test]
fn builders_can_be_reused_and_overridden() {
    let style = StyleOptions::new()
        .multiplication_operator('·')
        .num_exp_as_superscript(true);
    let layout = LayoutOptions::new().max_terms(3).max_line_length(60);
    let opts = RenderOptions::new()
        .style(style)
        .layout(layout)
        .numbers(NumberOptions::new().thousands_separator('_'))
        .namespaces(NamespaceOptions::new().hide_namespace("display_api"))
        .max_terms(None);
    assert_eq!(opts.layout.max_terms, None);
    assert_eq!(opts.layout.max_line_length, Some(60));
    let expr = parse!("-12345*display_api::x^2");
    let p = expr.to_polynomial::<_, u16>(&Z, [symbol!("display_api::x")]);
    assert_eq!(expr.render().with(&opts).to_string(), "-12_345·x²");
    assert_eq!(p.render().with(&opts).to_string(), "-12_345·x²");
    assert_eq!(
        parse!("other_api::y").render().with(&opts).to_string(),
        "other_api::y"
    );
}

#[test]
#[allow(deprecated)]
fn display_flags_match_the_original_printer_and_do_not_change_the_options() {
    let expr = parse!("display_flags::x+display_flags::y+display_flags::z");
    let opts = RenderOptions::new().color_mode(ColorMode::Never);
    let value = expr.render().with(&opts);
    let old = expr.printer(PrintOptions::new().color_mode(ColorMode::Never));
    assert_eq!(format!("{value:+}"), format!("{old:+}"));
    assert_eq!(format!("{value:#}"), format!("{old:#}"));
    assert_eq!(format!("{value:>+3}"), format!("{old:>+3}"));
    assert_eq!(value.to_string(), "x+y+z");
    let f = symbolica::domains::float::F64(2.375);
    let options = RenderOptions::new().precision(6);
    assert_eq!(
        format!("{:.2}", f.render().with(&options)),
        f.render()
            .with(&RenderOptions::new().precision(2))
            .to_string()
    );
    assert_eq!(options.numbers.precision, Some(6));
    let p = poly(&Z, symbol!("display_flags::x"), [(1.into(), 1)]);
    assert_eq!(format!("{p:+}"), "+x");
    assert_eq!(format!("{:+}", p.render()), "+x");
    let preview = RenderOptions::mathml().max_terms(1);
    assert_eq!(
        expr.render().with(&preview).to_string(),
        Render::new(preview.clone()).format(&expr).unwrap()
    );
}

#[test]
fn external_layouts_share_child_context_pagination_and_limits() {
    use std::fmt::Write;

    struct Tuple(Vec<Atom>);

    impl<'a, E> Printable<RenderSession<'a, E>> for Tuple {
        fn print_to(&self, p: &mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>> {
            let (open, sep, close) = match p.context().mode() {
                PrintMode::MathML => ("<mrow><mo>(</mo>", "<mo>,</mo>", "<mo>)</mo></mrow>"),
                _ => ("(", ", ", ")"),
            };
            p.write_str(open)?;
            p.items(self.0.len(), sep, |p, i| self.0[i].print_to(p))?;
            assert_eq!(p.context().role(), PrintRole::Root);
            p.write_str(close)?;
            Ok(Printed::shown(()))
        }
    }

    let tuple = Tuple(vec![parse!("i0"), parse!("i1"), parse!("i2")]);
    assert_eq!(tuple.render().latex().to_string(), "(i0, i1, i2)");
    let mut render = plain().with_print(|a, ctx| {
        assert_eq!((ctx.role(), ctx.depth()), (PrintRole::Argument, 1));
        assert_eq!(a.get_symbol(), Some(symbol!("i1")));
        Some(PrintFragment::text("x"))
    });
    let page = render
        .mathml_page(&tuple, &Page::new().start(1).limit(1))
        .unwrap();
    assert_eq!((page.start, page.end, page.total), (1, 2, 3));
    assert_eq!(page.body().matches("<mi>x</mi>").count(), 1);
    assert!(page.markers[0].path.is_empty());
    let full = plain().mathml(&tuple, &Limits::new()).unwrap();
    assert_eq!(full.matches("<mo>,</mo>").count(), 2);
}

#[test]
fn external_layouts_can_group_factors_and_suppress_unit_coefficients() {
    use std::fmt::Write;
    struct Scaled(Integer, Atom);

    impl<'a, E> Printable<RenderSession<'a, E>> for Scaled {
        fn print_to(&self, p: &mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>> {
            p.visit()?;
            let math = p.context().mode().is_mathml();
            if math {
                p.write_str("<mrow>")?;
            }
            let c = p.child(0, PrintRole::Coefficient, |p| self.0.print_to(p))?;
            if !c.suppressed_unit {
                p.write_str(if math { "<mo>⋅</mo>" } else { "*" })?;
            }
            p.child(1, PrintRole::Factor, |p| self.1.print_to(p))?;
            if math {
                p.write_str("</mrow>")?;
            }
            Ok(Printed::shown(()))
        }
    }

    let x = parse!("x+y");
    for (n, expected) in [(1, "(x+y)"), (-1, "-(x+y)"), (2, "2*(x+y)")] {
        let value = Scaled(n.into(), x.clone());
        assert_eq!(plain().format(&value).unwrap(), expected);
    }
    let unit = Scaled(1.into(), parse!("x"));
    assert_eq!(format!("{:+}", unit.render()), "+x");
    let mut render = plain().with_print(|_, ctx| {
        assert_eq!(ctx.role(), PrintRole::Factor);
        assert_eq!(ctx.parent_precedence(), Some(Precedence::Product));
        Some(PrintFragment::text("u"))
    });
    let body = render.mathml(&unit, &Limits::new()).unwrap();
    assert_eq!(body.matches("<mi>u</mi>").count(), 1);
}

#[test]
#[allow(deprecated)]
fn legacy_and_structural_output_agree_across_modes() {
    use symbolica::domains::SelfRing;
    use symbolica::poly::univariate::UnivariatePolynomial;
    fn compare<T: SelfRing + RenderExt>(value: &T) {
        for opts in [
            PrintOptions::new(),
            PrintOptions::file(),
            PrintOptions::latex(),
            PrintOptions::typst(),
            PrintOptions::mathml(),
        ] {
            let old = value.format_string(&opts, PrintState::new());
            let new = Render::new(opts.clone()).format(value).unwrap();
            assert_eq!(old, new, "{:?} in {:?}", value, opts.mode);
        }
    }
    let x = symbol!("adapter_parity::x");
    let half = Rational::from((1, 2));
    for n in [
        Integer::from(-1),
        Integer::from(i128::MAX),
        Z.pow(&2.into(), 230),
    ] {
        compare(&n);
        let opts = RenderOptions::new().integer_format(IntegerFormat::HexLarge);
        assert_eq!(
            format!("{:+}", n.render().with(&opts)),
            format!("{:+}", Z.wrap(n.clone()).render().with(&opts))
        );
    }
    compare(&half);
    compare(&-half.clone());
    compare(&Vector::new(vec![half.clone(), Q.one()], Q));
    compare(&Matrix::new_vec(vec![half.clone(), Q.one()], Q));
    compare(&poly(
        &Q,
        x,
        [(Q.one(), 0), (half.clone(), 1), (-half.clone(), 2)],
    ));
    compare(&UnivariatePolynomial::from_coefficients(
        &Q,
        vec![Q.zero(), half.clone(), Q.zero(), Q.one()],
        Arc::new(x.into()),
    ));
    let base = Series::new(&Q, None, Arc::new(x.into()), Q.zero(), 3.into());
    compare(&base.monomial(half.clone(), 1.into()));
    let mut body = String::new();
    Q.format_mathml(&half, &PrintOptions::new(), PrintState::new(), &mut body)
        .unwrap();
    assert_eq!(body, "<mfrac><mn>1</mn><mn>2</mn></mfrac>");
    assert_eq!(half.render().latex().to_string(), r"\frac{1}{2}");
}

#[test]
#[allow(deprecated)]
fn legacy_and_structural_output_call_dynamic_printers_once_per_occurrence() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use symbolica::domains::SelfRing;
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let x = symbol!(
        "adapter_parity::counted",
        print = |_, _, _| {
            CALLS.fetch_add(1, Ordering::Relaxed);
            Some(PrintFragment::text("t"))
        }
    );
    let value = poly(&Q, x, (1..4).map(|n| (Rational::from((1, 2)), n)));
    let old = value.format_string(&PrintOptions::latex(), PrintState::new());
    assert_eq!(CALLS.swap(0, Ordering::Relaxed), value.nterms());
    let new = value.render().latex().to_string();
    assert_eq!(CALLS.load(Ordering::Relaxed), value.nterms());
    assert_eq!(old, new);
}

#[test]
fn floats_suppress_only_exact_unit_coefficients() {
    use symbolica::domains::float::{F64, FloatField};
    let field = FloatField::<F64>::new();
    let x = symbol!("signs::x");
    let p = poly(&field, x, [(F64(1.), 1), (F64(-1.), 2), (F64(1.), 3)]);
    assert_eq!(p.to_string(), p.render().to_string());
    let value = F64(2.375);
    let mut r = Render::new(RenderOptions::mathematica().precision(2));
    assert_eq!(r.format(&value), r.format(&field.wrap(value)));
    assert_eq!(plain().format(&p).unwrap(), "x-x^2+x^3");
    let close = poly(&field, x, [(F64(1.00001), 1)]);
    assert!(
        Render::new(RenderOptions::new().precision(2))
            .format(&close)
            .unwrap()
            .contains('*')
    );
    use symbolica::domains::float::ErrorPropagatingFloat;
    let approximate = ErrorPropagatingFloat::new_with_absolute_error(F64(1.), 0.0001);
    let uncertain = poly(
        &FloatField::from_rep(approximate.clone()),
        x,
        [(approximate, 1)],
    );
    assert!(plain().format(&uncertain).unwrap().contains('*'));
    assert_eq!(uncertain.to_string(), uncertain.render().to_string());
}

#[test]
fn term_limits_count_nonzero_terms_and_leave_series_order_visible() {
    use symbolica::poly::univariate::UnivariatePolynomial;
    let x = symbol!("limits::x");
    let mut none = Render::new(RenderOptions::new().max_terms(0));
    assert_eq!(none.format(&parse!("x+y")).unwrap(), "...");
    let mut render = Render::new(RenderOptions::new().max_terms(2));
    let p = poly(&Z, x, [(1.into(), 0), (1.into(), 2), (2.into(), 3)]);
    assert_eq!(render.format(&p).unwrap(), "1+x^2+...");
    let dense = UnivariatePolynomial::from_coefficients(
        &Z,
        vec![1.into(), 0.into(), 1.into(), 2.into()],
        Arc::new(x.into()),
    );
    assert_eq!(render.format(&dense).unwrap(), "1+x^2+...");
    let base = Series::new(&Q, None, Arc::new(x.into()), Q.zero(), 5.into());
    let s = &base.monomial(Q.one(), 0.into()) + &base.monomial(Q.one(), 2.into());
    assert!(!render.format(&s).unwrap().contains("..."));
    let mut short = Render::new(RenderOptions::new().max_terms(1));
    assert!(short.format(&s).unwrap().starts_with("1+...+𝒪("));
    assert_eq!(none.format(&p).unwrap(), "...");
    let last = Page::new().start(100).limit(1);
    let page = short.mathml_page(&s, &last).unwrap();
    assert_eq!((page.start, page.end, page.total), (1, 2, 2));
    assert!(page.body().contains("<mn>2</mn>"));
    let page = short.mathml_page(&dense, &last).unwrap();
    assert_eq!((page.start, page.end, page.total), (2, 3, 3));
    assert!(page.body().contains("<mn>3</mn>"));
}

#[test]
fn cached_pages_share_custom_notation_and_export_can_preserve_letters() {
    use symbolica::printer::mathml::MathMlCursorCache;
    let x = symbol!("lettering::p");
    let a = parse!("lettering::p(1)+lettering::p(2)+lettering::p(3)");
    let cache = MathMlCursorCache::new(a.as_view());
    let options = RenderOptions::new()
        .max_terms(2)
        .color_mode(ColorMode::Always);
    let mut render = Render::new(options).with_print(|atom, ctx| {
        assert_eq!(ctx.options().style.color_mode, ColorMode::Never);
        assert_eq!(ctx.options().layout.max_terms, None);
        (atom.get_symbol() == Some(x))
            .then(|| PrintFragment::styled("p", MathStyle::Bold).subscript(PrintFragment::arg(0)))
    });
    for start in [0, 1, 2, 1] {
        let request = Page::new().start(start).limit(1);
        let page = render
            .mathml_page_cached(a.as_view(), &request, &cache)
            .unwrap();
        assert_eq!(
            page.body(),
            render.mathml_page(&a, &request).unwrap().body()
        );
        assert!(page.body().contains('𝐩'));
    }
    let export = render
        .mathml(&a, &Limits::new().preserve_letters(true))
        .unwrap();
    assert_eq!(
        export.matches(r#"<mi mathvariant="bold">p</mi>"#).count(),
        3
    );
    assert!(render.mathml(&a, &Limits::new()).unwrap().contains('𝐩'));
    assert_eq!(render.options().style.color_mode, ColorMode::Always);
    assert_eq!(render.options().layout.max_terms, Some(2));
}

#[test]
fn sparse_rows_match_dense_rows_and_wide_previews_stop_early() {
    use symbolica::tensors::sparse::SparseMatrix;
    let sparse = SparseMatrix::from_triplets(
        3,
        4,
        vec![(0, 2, Z.one()), (2, 0, 2.into()), (2, 3, (-1).into())],
        Z,
    );
    let dense = sparse.to_dense();
    assert_eq!(sparse.to_string(), dense.to_string());
    for options in [
        RenderOptions::new(),
        RenderOptions::latex(),
        RenderOptions::typst(),
        RenderOptions::mathml(),
    ] {
        let mut render = Render::new(options);
        assert_eq!(
            render.format(&sparse).unwrap(),
            render.format(&dense).unwrap()
        );
    }
    let wide = SparseMatrix::new(2, 20_000, Z);
    let page = plain().mathml_page(&wide, &Page::new().limit(1)).unwrap();
    assert_eq!((page.end, page.total), (1, 2));
    assert!(!page.markers.is_empty());
    assert!(page.body().len() < 100_000);
}

#[test]
fn factored_and_partial_fractions_keep_their_factors_and_callbacks() {
    use symbolica::{
        domains::{
            factorized_rational_polynomial::FactorizedRationalPolynomial,
            partial_fraction::PartialFractionRing,
        },
        poly::univariate::UnivariatePolynomial,
    };
    let x = symbol!("fractions::x");
    let f = FactorizedRationalPolynomial {
        numerator: poly(&Z, x, [(1.into(), 0)]),
        numer_coeff: 2.into(),
        denom_coeff: 3.into(),
        denominators: vec![(poly(&Z, x, [(1.into(), 0), (1.into(), 1)]), 12)],
    };
    assert_eq!(plain().format(&f).unwrap(), "2/(3*(1+x)^12)");
    assert_eq!(f.to_string(), f.render().to_string());
    let mut render = Render::default()
        .with_print(|atom, _| (atom.get_symbol() == Some(x)).then(|| PrintFragment::text("X")));
    let m = render.mathml(&f, &Limits::new()).unwrap();
    for tag in ["<mfrac>", "<msup>", "<mi>X</mi>", "<mn>12</mn>"] {
        assert!(m.contains(tag), "{m}");
    }
    let mut powered = f;
    powered.denominators = vec![(poly(&Z, x, [(1.into(), 2)]), 3)];
    assert_eq!(plain().format(&powered).unwrap(), "2/(3*(x^2)^3)");
    let var = Arc::new(symbolica::poly::PolyVariable::from(x));
    let hint = UnivariatePolynomial::from_coefficients(&Q, vec![Q.one(), Q.one()], var.clone());
    let ring = PartialFractionRing::new(Q, var, &[hint]);
    let value = ring.wrap(
        ring.element_from_coefficients(vec![Q.one()], vec![(0, vec![Q.zero(), -Q.one()])])
            .unwrap(),
    );
    assert_eq!(plain().format(&value).unwrap(), "1-1/(1+x)^2");
    assert_eq!(value.to_string(), value.render().to_string());
    let m = render.mathml(&value, &Limits::new()).unwrap();
    assert!(m.contains(r#"<mo form="infix">−</mo><mfrac>"#), "{m}");
    assert!(m.contains("<mi>X</mi>"), "{m}");
    let page = render.mathml_page(&value, &Page::new().limit(1)).unwrap();
    assert_eq!((page.end, page.total), (1, 2));
}

#[test]
fn layout_context_is_independent_of_grouping() {
    use PrintFragment as P;
    fn label(_: AtomView<'_>, ctx: PrintContext<'_>) -> Option<P> {
        Some(P::text(match ctx.role() {
            PrintRole::ScriptBase if !ctx.is_script() => "B",
            PrintRole::Subscript if ctx.script_depth() == 1 => "L",
            PrintRole::Superscript if ctx.script_depth() == 1 => "U",
            PrintRole::Term
                if ctx.is_script()
                    && ctx.custom_role() == Some("trace")
                    && ctx.has_role("outer")
                    && ctx.has_accent(Accent::Slashed)
                    && ctx.accent() == Some(Accent::Hat) =>
            {
                "I"
            }
            PrintRole::Argument if ctx.depth() == 1 && ctx.has_accent(Accent::Bar) => "V",
            PrintRole::Argument if ctx.depth() == 1 => "A",
            PrintRole::Numerator => "N",
            PrintRole::Denominator => "D",
            PrintRole::PowerBase => "P",
            PrintRole::Exponent => "E",
            _ => "X",
        }))
    }
    let native = symbol!("positions::bar", print = P::Native.bar());
    let indices = symbol!(
        "positions::index",
        print = P::text("x").subscript(P::arguments())
    );
    let x = symbol!("positions::x", print = label);
    let y = Atom::var(x);
    let t = symbol!(
        "positions::t",
        print = P::arg(0).scripts(P::arg(1), P::arg(2))
    );
    let f = symbol!("positions::f", print = P::fraction(P::arg(0), P::arg(1)));
    let g = symbol!(
        "positions::g",
        print = P::text("T")
            .subscript(
                P::arg(0)
                    .hat()
                    .slashed()
                    .in_role(PrintRole::Custom("trace"))
            )
            .in_role(PrintRole::Custom("outer"))
    );
    let opts = RenderOptions::new();
    let ctx = PrintContext::new(&opts).with_role(PrintRole::PowerBase);
    let flat = x.get_print_function().unwrap();
    assert_eq!(
        flat(y.as_view(), &PrintOptions::new(), &PrintState::new()).as_deref(),
        Some("X")
    );
    assert!(matches!(
        f.print_output(function!(f, y, y).as_view(), ctx),
        Some(PrintOutput::Borrowed(_))
    ));
    assert!(
        matches!(x.print_output(y.as_view(), ctx), Some(PrintOutput::Owned(p)) if p == P::text("P"))
    );
    assert_eq!(
        y.render()
            .in_role(PrintRole::PowerBase)
            .in_role(PrintRole::Custom("outer"))
            .latex()
            .to_string(),
        "P"
    );
    assert_eq!(
        Atom::num(1)
            .render()
            .in_role(PrintRole::Coefficient)
            .to_string(),
        "1"
    );
    for (expr, expected) in [
        (parse!("positions::f_native(positions::x)"), "A"),
        (function!(native, y), "V"),
        (function!(indices, y, y), "L"),
        (function!(t, y, y, y), "BLU"),
        (function!(f, y, y), "ND"),
        (function!(g, parse!("positions::x+1")), "I"),
        (parse!("positions::x^positions::x"), "PE"),
        (parse!("1/positions::x"), "D"),
    ] {
        let mut render = plain();
        for output in [
            expr.to_string(),
            expr.render().latex().to_string(),
            expr.render().typst().to_string(),
            render.mathml(&expr, &Limits::new()).unwrap(),
            render
                .mathml_page(&expr, &Page::new())
                .unwrap()
                .body()
                .to_owned(),
        ] {
            for c in expected.chars() {
                assert!(output.contains(c), "{c} missing from {output}");
            }
        }
    }
}

#[test]
fn markers_restore_enclosing_notation() {
    use PrintFragment as P;
    use symbolica::printer::mathml::{MathMlCursorCache, MathMlLayout};
    let f = symbol!("resume::f", print = P::text("F").subscript(P::arg(0).bar()));
    let expr = function!(f, parse!("a+b+c+d+e+f+g+h+i+j+k+l+m+n"));
    let cache = MathMlCursorCache::new(expr.as_view());
    let request = Page::new().limit(1).layout(MathMlLayout::COMPACT);
    let first = plain()
        .mathml_page_cached(expr.as_view(), &request, &cache)
        .unwrap();
    let marker = &first.markers[0];
    assert_eq!(marker.path, [0]);
    let inner = cache.locate(&marker.path).unwrap();
    let mut render = plain().at_marker(marker).with_print(|_, ctx| {
        assert_eq!(
            (ctx.role(), ctx.depth(), ctx.script_depth(), ctx.accent()),
            (PrintRole::Term, 2, 1, Some(Accent::Bar))
        );
        Some(P::text("index"))
    });
    let page = render
        .mathml_page_cached(inner, &request.start(marker.start), &cache)
        .unwrap();
    assert!(page.body().contains("index"));
}

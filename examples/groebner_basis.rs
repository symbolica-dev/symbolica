use symbolica::prelude::*;

fn main() {
    for x in 'a'..='z' {
        symbol!(x.to_string());
    }

    // cyclic-4
    let polys = [
        "a b c d - 1",
        "a b c + a b d + a c d + b c d",
        "a b + b c + a d + c d",
        "a + b + c + d",
    ];

    let ideal: Vec<MultivariatePolynomial<_, u16>> = polys
        .iter()
        .map(|x| {
            let a = parse!(x).expand();
            a.to_polynomial(&Zp::new(13), None)
        })
        .collect();

    // compute the Groebner basis with lex ordering
    let options = GroebnerBasisOptions::new().print_stats(true);
    let gb = options.compute(&ideal);

    println!("Lex order basis:");
    for g in gb.system() {
        println!("\t{g}");
    }

    // compute the Groebner basis with grevlex ordering by converting the polynomials
    let grevlex_ideal: Vec<_> = ideal.iter().map(|p| p.reorder::<GrevLexOrder>()).collect();
    let gb = options.compute(&grevlex_ideal);
    println!("Grevlex order basis:");
    for g in gb.system() {
        println!("\t{g}");
    }
}

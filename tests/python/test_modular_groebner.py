import pytest

from symbolica import E, Polynomial


@pytest.mark.parametrize("grevlex", [True, False])
def test_modular_groebner_is_default(grevlex, capfd):
    ideal = [E(s).to_polynomial() for s in ("x^2-y/3", "x*y+5/7")]
    default = Polynomial.groebner_basis(ideal, grevlex, True)
    assert "Modular F4 verified" in capfd.readouterr().out
    direct = Polynomial.groebner_basis(ideal, grevlex, True, modular=False)
    assert "F4 modulo" not in capfd.readouterr().out
    assert default == direct


@pytest.mark.parametrize("count", [1, 4])
def test_verification_primes(count, capfd):
    # One prime suffices to reconstruct this basis. The rest verify it.
    ideal = [E("x+y").to_polynomial()]
    basis = Polynomial.groebner_basis(
        ideal, print_stats=True, verification_primes=count
    )
    assert f"Modular F4 verified after {count + 1} primes" in capfd.readouterr().out
    assert basis == Polynomial.groebner_basis(ideal, modular=False)


@pytest.mark.parametrize("count", [0, -1])
def test_verification_primes_must_be_positive(count):
    with pytest.raises(ValueError, match="verification_primes"):
        Polynomial.groebner_basis([], verification_primes=count)


def test_certified_groebner(capfd):
    # Enough quadratic pairs to exercise modular lifting in certified mode.
    ideal = [E(f"x{i}*x{j}-1").to_polynomial() for i in range(6) for j in range(i, 6)]
    certified = Polynomial.groebner_basis(
        ideal, print_stats=True, certified=True, verification_primes=4
    )
    output = capfd.readouterr().out
    assert "Certified F4 batch" in output
    assert "Modular F4 verified" not in output
    direct = Polynomial.groebner_basis(
        ideal, print_stats=True, modular=False, certified=True, verification_primes=4
    )
    assert "Certified F4 batch" not in capfd.readouterr().out
    assert certified == direct


@pytest.mark.parametrize("modular", [True, False])
def test_lex_via_fglm(modular, capfd):
    ideal = [E(s).to_polynomial() for s in ("x^2-y", "x*y-1")]
    lex = Polynomial.groebner_basis(
        ideal, grevlex=False, modular=modular, use_fglm=True, print_stats=True
    )
    output = capfd.readouterr().out
    assert "FGLM converted" in output
    assert ("Modular F4 verified" in output) == modular
    assert lex == Polynomial.groebner_basis(ideal, grevlex=False, modular=False)
    assert lex != Polynomial.groebner_basis(ideal, grevlex=True, use_fglm=True)


def test_fglm_positive_dimensional_fallback(capfd):
    ideal = [E(s).to_polynomial() for s in ("x^2", "x*y")]
    lex = Polynomial.groebner_basis(
        ideal, grevlex=False, use_fglm=True, print_stats=True
    )
    assert "FGLM unavailable" in capfd.readouterr().out
    assert lex == Polynomial.groebner_basis(ideal, grevlex=False, modular=False)


@pytest.mark.parametrize("prime", [2, 65521])
def test_fglm_over_finite_fields(prime):
    ideal = [E(s).to_polynomial().to_finite_field(prime) for s in ("x^2-y", "x*y-1")]
    basis = type(ideal[0]).groebner_basis
    assert basis(ideal, grevlex=False, use_fglm=True) == basis(ideal, grevlex=False)

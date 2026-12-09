"""A minimal polynomial must be irreducible, also when it is a power."""

import unittest

from symbolica import S


class MinimalPolynomialTests(unittest.TestCase):
    def test_reducible_minimal_polynomials_are_rejected(self):
        x, a = S('minimal_poly_test::x', 'minimal_poly_test::a')
        e = x + 1
        cases = [
            (None, a**2),
            (None, (a**2 - 2)**2),
            (None, (a + 1)**2),
            (2, a**2 + 1),
            (2, a**4 + a**2 + 1),
            (2, a**8 + a**2 + 1),
            (3, a**2 + 2*a + 1),
            (3, a**4 + 2*a**2 + 1),
            (5, a**2 + 2*a + 1),
        ]
        for modulus, minimal_poly in cases:
            with self.subTest(modulus=modulus, minimal_poly=str(minimal_poly)):
                with self.assertRaises(ValueError):
                    e.to_polynomial(modulus=modulus,
                                    minimal_poly=minimal_poly.to_polynomial())

    def test_irreducible_minimal_polynomials_are_accepted(self):
        x, a = S('minimal_poly_test::x', 'minimal_poly_test::a')
        e = x + 1
        for modulus, minimal_poly in [
            (None, a**2 - 2),
            (2, a**2 + a + 1),
            (3, a**2 + 1),
            (5, a**2 + 2),
        ]:
            with self.subTest(modulus=modulus, minimal_poly=str(minimal_poly)):
                e.to_polynomial(modulus=modulus,
                                minimal_poly=minimal_poly.to_polynomial())


if __name__ == '__main__':
    unittest.main()

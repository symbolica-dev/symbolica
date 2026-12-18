"""Number fields constructed from `extensions` and the algebraic numbers of an expression."""
import unittest

from symbolica import E


class NumberFieldExtensions(unittest.TestCase):
    def test_extensions_are_adjoined_before_the_expression(self):
        # Without extensions, sqrt(6) and sqrt(2)*sqrt(3) lead to fields with
        # different primitive elements. The extensions are adjoined first, so
        # both expressions get the field of the extensions.
        extensions = [E('sqrt(2)'), E('sqrt(3)')]
        first = E('sqrt(6)*x+sqrt(2)').to_polynomial(extensions=extensions)
        second = E('sqrt(2)*sqrt(3)*x+sqrt(2)').to_polynomial(extensions=extensions)
        self.assertEqual(first.get_minimal_polynomial(), second.get_minimal_polynomial())
        self.assertEqual(first, second)

    def test_explicit_field_name_is_independent_of_the_expression(self):
        extensions = [E('sqrt(2)'), E('sqrt(3)')]
        radical = E('(sqrt(2)+sqrt(3))*x').to_polynomial(extensions=extensions)
        root = E('root(t^4-10*t^2+1,3)*x').to_polynomial(extensions=extensions)
        self.assertEqual(radical.get_minimal_polynomial(), root.get_minimal_polynomial())
        self.assertEqual(radical, root)

    def test_expression_numbers_outside_the_extensions_are_adjoined(self):
        poly = E('x^2-5').to_polynomial(extensions=[E('sqrt(2)')])
        self.assertEqual(len(poly.factor()), 1)
        poly = E('x^2-sqrt(5)*x').to_polynomial(extensions=[E('sqrt(2)')])
        self.assertEqual(len(poly.factor()), 2)
        self.assertEqual(poly.get_variables(), [E('x')])


if __name__ == '__main__':
    unittest.main()

"""Integration regressions for Numerica scalars in Symbolica's Python API."""
import unittest
from decimal import Decimal

from symbolica import ComplexFloat, E, Expression, Float, FunctionDefinition, N, S


class ScalarIntegration(unittest.TestCase):
    def test_expression_conversion_preserves_precision(self):
        x = Float("1.23456789012345678901234567890123456789", decimal_digits=80)
        z = ComplexFloat(x, -x)
        for value in [x, z]:
            expression = N(value)
            self.assertEqual(expression, value)
            self.assertEqual(value, expression)
            result = expression.evaluate({}, 80)
            self.assertIsInstance(result, ComplexFloat)
            expected = ComplexFloat(value)
            self.assertEqual(result.to_decimal_tuple(), expected.to_decimal_tuple())
        self.assertEqual(N(Float("1.25")), N(5)/4)
        self.assertEqual(N(1) + x, N(x) + 1)
        self.assertEqual(x + N(1), N(x) + 1)
        self.assertEqual(N(1) + z, N(z) + 1)
        self.assertEqual(z + N(1), N(z) + 1)
        self.assertEqual(N(1), Float(1))
        self.assertNotEqual(N(1), Float("1.0000000000000000000001"))
        self.assertEqual(N(ComplexFloat("0.3333333", "0.5"), 1e-5), N(1)/3 + Expression.I/2)

    def test_evaluation_and_legacy_inputs(self):
        x = S("scalar_evaluation_x")
        for value in [Float("1.25"), Decimal("1.25"), 1.25]:
            self.assertEqual((x*x).evaluate({x: value}, 60), ComplexFloat("1.5625", 0))
        z = ComplexFloat("1.234567890123456789012345678901", "2.5", decimal_digits=70)
        self.assertEqual(x.evaluate({x: z}, 70).to_decimal_tuple(), z.to_decimal_tuple())
        self.assertEqual(x.evaluate({x: (Decimal("1.25"), Decimal("2.5"))}, 60), ComplexFloat("1.25", "2.5"))
        self.assertIsInstance(x.evaluate({x: z}), complex)
        with self.assertRaises(ValueError):
            x.evaluate({x: z}, 0)

    def test_only_constructors_parse_strings(self):
        x = S("scalar_string_x")
        for value in ["0.5", "1+2j", ("1", "2"), (Decimal("1"), "2")]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    (x*x).evaluate({x: value}, 30)
                with self.assertRaises(TypeError):
                    (x*x).evaluate({x: value})
                with self.assertRaises(TypeError):
                    x.evaluator([x]).evaluate_complex_with_prec([value], 30)
        with self.assertRaises(TypeError):
            Expression.nsolve_system([x*x - 2], [x], ["1.0"], 1e-12)
        self.assertEqual(Float(1).set_from("0.25"), Float("0.25"))
        self.assertEqual(ComplexFloat(1).set_from("1+2j"), ComplexFloat(1, 2))
        self.assertEqual(ComplexFloat(1).set_from(("1", "2")), ComplexFloat(1, 2))
        self.assertEqual(Expression.num("0.25"), N(1)/4)
        self.assertEqual(Expression.num("1.5+2j"), N(3)/2 + 2*Expression.I)
        self.assertEqual(Expression.num("0.33", 0.1), N(1)/3)
        with self.assertRaises(ValueError):
            Expression.num("not a number")

    def test_evaluator_returns_scalars_for_all_precision_backends(self):
        x = S("scalar_evaluator_x")
        for digits in [32, 60, 77]:
            ev = (x*x).evaluator([x])
            for value in [Float("1.25", decimal_digits=digits), Decimal("1.25")]:
                result = ev.evaluate_with_prec([value], digits)
                self.assertIsInstance(result[0], Float)
                self.assertEqual(result[0], Float("1.5625"))
            for value in [ComplexFloat("1.25", "2.5", decimal_digits=digits),
                          (Decimal("1.25"), Decimal("2.5"))]:
                result = ev.evaluate_complex_with_prec([value], digits)
                self.assertIsInstance(result[0], ComplexFloat)
                self.assertEqual(result[0], ComplexFloat("-4.6875", "6.25"))
            self.assertEqual(ev.evaluate([1.25]).dtype.name, "float64")
            self.assertEqual(ev.evaluate_complex([1.25+2.5j]).dtype.name, "complex128")

    def test_evaluator_uses_float256_only_at_77_digits(self):
        x, y = S("scalar_precision_x", "scalar_precision_y")
        identity = x.evaluator([x])
        high = Float.from_ratio(2**300 + 1, 2**300, precision=320)
        for digits, bits in [(32, 106), (76, 320), (77, 256), (78, 320)]:
            (real,) = identity.evaluate_with_prec([high], digits)
            (z,) = identity.evaluate_complex_with_prec([(high, -high)], digits)
            self.assertEqual((real.precision, z.real.precision, z.imag.precision), (bits,) * 3)
            self.assertEqual(real, high if bits == 320 else 1)
            self.assertEqual(z, ComplexFloat(real, -real))

        # Float's precision tracking would reduce this power to a single bit.
        base = Float.from_ratio(2**255 + 1, 2**255, precision=256)
        exponent = Float(2**255, precision=256)
        (result,) = (x**y).evaluator([x, y]).evaluate_with_prec([base, exponent], 77)
        self.assertEqual(result.precision, 256)
        self.assertEqual(result, Float.from_ratio(
            78688883013276200091698248537162581920209762369847930022367595957783191892987,
            2**254, precision=256))
        (third,) = E("1/3").evaluator([]).evaluate_with_prec([], 77)
        self.assertEqual(third, Float.from_ratio(1, 3, precision=256))
        (pi,) = E("pi").evaluator([]).evaluate_complex_with_prec([], 77)
        self.assertEqual(pi.real, Float.pi(precision=256))
        self.assertEqual(pi.imag.precision, 256)

    def test_float256_evaluator_exceptional_inputs_and_results(self):
        x = S("scalar_exceptional_x")
        inverse = (1 / x).evaluator([x])
        self.assertTrue(inverse.evaluate_with_prec([0], 77)[0].is_infinite())
        self.assertEqual(inverse.evaluate_with_prec([2], 77)[0].precision, 256)
        self.assertTrue(x.evaluator([x]).evaluate_with_prec([float("nan")], 77)[0].is_nan())
        root = E("sqrt(scalar_exceptional_x)").evaluator([x])
        self.assertTrue(root.evaluate_with_prec([-1], 77)[0].is_nan())
        self.assertEqual(root.evaluate_complex_with_prec([(-1, -0.0)], 77)[0].imag, -1)
        with self.assertRaises(ValueError):
            inverse.evaluate_with_prec([], 77)
        with self.assertRaises(ValueError):
            inverse.evaluate_complex_with_prec([], 77)
        with self.assertRaises(ValueError):
            (x + Expression.I).evaluator([x]).evaluate_with_prec([1], 77)

        seen = []
        def zero(args):
            seen.append(args[0])
            return 0
        f = S("scalar_once_callback", eval={"decimal": zero})
        ev = (1 / f(x)).evaluator([x])
        self.assertTrue(ev.evaluate_with_prec([2], 77)[0].is_infinite())
        self.assertEqual(seen, [2])

    def test_float256_preserves_complex_branch_cuts_after_arithmetic(self):
        x = S("scalar_cut_x")
        # The reciprocal of -1 + 0i has imaginary part -0. A square
        # of -i produces the same signed zero without a zero imaginary input.
        for text, value in [("1/scalar_cut_x", (-1, 0)), ("scalar_cut_x^2", (0, -1))]:
            root = E(f"sqrt({text})").evaluator([x])
            log = E(f"log({text})").evaluator([x])
            for digits in [76, 77, 78]:
                self.assertEqual(root.evaluate_complex_with_prec([value], digits)[0], -1j)
                self.assertLess(log.evaluate_complex_with_prec([value], digits)[0].imag, 0)

        y, f = S("scalar_cut_y", "scalar_cut_f")
        power = ((1 / x)**y).evaluator([x, y])
        self.assertEqual(power.evaluate_complex_with_prec([(-1, 0), (0.5, 0)], 77)[0], -1j)

        # A non-inlined function can receive a computed value as a parameter.
        definition = FunctionDefinition(f, [y], E("sqrt(scalar_cut_y)"), inlining="never")
        nested = f(1 / x).evaluator([x], functions=[definition])
        self.assertEqual(nested.evaluate_complex_with_prec([(-1, 0)], 77)[0], -1j)

    def test_root_finders_return_scalars(self):
        x = S("scalar_root_x")
        for init in [1.0, Float(1, decimal_digits=60), Decimal("1.00000000000000000000")]:
            root = (x*x - 2).nsolve(x, init, 1e-12)
            self.assertIsInstance(root, Float)
            self.assertLess(abs(float(root)**2 - 2), 1e-10)
            roots = Expression.nsolve_system([x*x - 2], [x], [init], 1e-12)
            self.assertIsInstance(roots[0], Float)
        polynomial = (x*x-2).to_polynomial()
        for root, multiplicity in polynomial.approximate_roots(100, 1e-20, 60):
            self.assertIsInstance(root, ComplexFloat)
            self.assertEqual(multiplicity, 1)
            self.assertLess(abs(complex(root)**2 - 2), 1e-12)
        self.assertIsInstance(polynomial.approximate_roots(100, 1e-10)[0][0], complex)
        with self.assertRaises(ValueError):
            polynomial.approximate_roots(100, 1e-10, 0)

    def test_arbitrary_precision_callbacks_receive_scalars(self):
        seen = []
        def real(args):
            self.assertIsInstance(args[0], Float)
            seen.append("real")
            return args[0] * 2
        def complex_(args):
            self.assertIsInstance(args[0], ComplexFloat)
            seen.append("complex")
            return args[0] * 2
        f = S("scalar_callback", eval={"decimal": real, "decimal_complex": complex_})
        x = S("scalar_callback_x")
        evaluator = f(x).evaluator([x])
        self.assertEqual(evaluator.evaluate_with_prec([Float("1.25", decimal_digits=60)], 60), [Float("2.5")])
        self.assertEqual(evaluator.evaluate_complex_with_prec([ComplexFloat("1.25", "2.5", decimal_digits=60)], 60), [ComplexFloat("2.5", "5")])
        self.assertIn("real", seen)
        self.assertIn("complex", seen)
        # Existing callback return values remain accepted.
        legacy = S("scalar_callback_legacy", eval={"decimal_complex": lambda args: (Decimal("1.25"), Decimal("2.5"))})
        self.assertEqual(legacy(x).evaluate({x: 1}, 60), ComplexFloat("1.25", "2.5"))

    def test_constant_and_tagged_callbacks(self):
        value = ComplexFloat("1.2345678901234567890123456789", "2.5", decimal_digits=80)
        f = S("scalar_constant", eval={"constant": lambda tags, digits: value})
        self.assertEqual(f().evaluate({}, 80).to_decimal_tuple(), value.to_decimal_tuple())
        calls = []
        def tagged(tags):
            def evaluate(args):
                self.assertIsInstance(args[0], ComplexFloat)
                calls.append(tags)
                return args[0] + 1
            return evaluate
        f = S("scalar_tagged", eval={"tag_count": 1, "decimal_complex": tagged})
        x, tag = S("scalar_tagged_x", "scalar_tag")
        self.assertEqual(f(tag, x).evaluate({x: value}, 80), value + 1)
        self.assertTrue(calls)


if __name__ == "__main__":
    unittest.main()

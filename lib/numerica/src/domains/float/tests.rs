use std::str::FromStr;

use crate::domains::integer::Integer;

use super::DoubleFloat;
use super::{
    Complex, ElementaryFunctions, ErrorPropagatingFloat, Float, Numeric, Rational, RealBall,
    RealScalar, RoundingDirection,
};

fn assert_equal_hash<T: Eq + std::hash::Hash + std::fmt::Debug>(left: T, right: T) {
    use std::hash::{DefaultHasher, Hasher};
    assert_eq!(left, right);
    let hash = |value: &T| {
        let mut state = DefaultHasher::new();
        value.hash(&mut state);
        state.finish()
    };
    assert_eq!(hash(&left), hash(&right), "{left:?} and {right:?}");
    assert!(std::collections::HashSet::from([left]).contains(&right));
}

#[test]
fn signed_zero_hashes() {
    assert_equal_hash(super::F64::from(0.), super::F64::from(-0.));
    assert_equal_hash(DoubleFloat::from(0.), DoubleFloat::from(-0.));
    assert_equal_hash(Float::with_val(128, 0.), Float::with_val(128, -0.));
}

#[test]
fn signed_zero_norm_is_positive_zero() {
    let zero = Float::with_val(128, -0.).norm();
    assert_eq!(zero, Float::with_val(128, 0.));
    assert!(!zero.is_sign_negative());
}

#[test]
fn float_sign_predicates() {
    for value in [
        f64::NEG_INFINITY,
        -1.,
        -f64::from_bits(1),
        -0.,
        0.,
        f64::from_bits(1),
        1.,
        f64::INFINITY,
    ] {
        let float = Float::with_val(128, value);
        assert_eq!(float.is_negative(), value < 0., "{value}");
        assert_eq!(
            float.is_sign_negative(),
            value.is_sign_negative(),
            "{value}"
        );
    }
    for value in [f64::NAN, -f64::NAN] {
        assert!(!Float::with_val(128, value).is_negative());
    }
}

#[test]
fn float_copy_sign_preserves_signed_zero() {
    for sign in [0f64, -0., 1., -1.] {
        for value in [0f64, -0., 2., -2.] {
            let result = Float::with_val(128, value).copy_sign(&Float::with_val(128, sign));
            assert_eq!(result.to_f64(), value.copysign(sign));
            assert_eq!(result.is_sign_negative(), sign.is_sign_negative());
        }
    }
}

#[test]
fn float_signed_zero_branch_cuts() {
    for sign in [0f64, -0.] {
        let zero = Float::with_val(128, sign);
        let one = Float::with_val(128, 1.);
        for x in [0., -0., 1., -1.] {
            let result = zero.atan2(&Float::with_val(128, x));
            assert_eq!(result.to_f64(), sign.atan2(x));
            assert_eq!(result.is_sign_negative(), sign.is_sign_negative());
        }
        let z = Complex::new(-one.clone(), zero);
        let square_root = z.sqrt();
        assert_eq!(square_root.re.to_f64(), 0.);
        assert_eq!(square_root.im.to_f64(), 1f64.copysign(sign));
        let logarithm = z.log();
        assert_eq!(logarithm.re.to_f64(), 0.);
        assert_eq!(logarithm.im.to_f64(), std::f64::consts::PI.copysign(sign));
    }
}

#[test]
fn double_float_zero_low_component_hashes() {
    assert_equal_hash(DoubleFloat::from(-1.), -DoubleFloat::from(1.));
}

#[test]
fn float_equality_across_precisions() {
    for value in [0., -0., 1., -1.5, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(Float::with_val(53, value), Float::with_val(200, value));
    }
}

#[test]
fn float_hashes_across_precisions() {
    for value in [
        0.,
        -0.,
        1.,
        -1.5,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
    ] {
        for precision in [53, 64, 65, 128, 200, 256] {
            assert_equal_hash(
                Float::with_val(53, value),
                Float::with_val(precision, value),
            );
        }
    }
}

#[test]
#[cfg(feature = "float-astro")]
fn astro_raw_signed_zero_hashes() {
    assert_equal_hash(
        Float::with_val(128, 0.).into_raw(),
        Float::with_val(128, -0.).into_raw(),
    );
    assert_equal_hash(
        Float::with_val(53, 1.).into_raw(),
        Float::with_val(200, 1.).into_raw(),
    );
    assert_equal_hash(
        Float::with_val(53, f64::NAN).into_raw(),
        Float::with_val(200, -f64::NAN).into_raw(),
    );
}

#[test]
fn float_internal_ordering_distinguishes_nan() {
    use crate::domains::InternalOrdering;
    fn check<T: Eq + InternalOrdering>(values: Vec<T>) {
        for left in &values {
            for right in &values {
                assert_eq!(left == right, left.internal_cmp(right).is_eq());
                assert_eq!(left.internal_cmp(right), right.internal_cmp(left).reverse());
                for third in &values {
                    if left.internal_cmp(right).is_le() && right.internal_cmp(third).is_le() {
                        assert!(left.internal_cmp(third).is_le());
                    }
                }
            }
        }
    }
    let values = [
        f64::NEG_INFINITY,
        -1.,
        -0.,
        0.,
        1.,
        f64::INFINITY,
        f64::NAN,
        -f64::NAN,
    ];
    check(values.map(super::F64::from).to_vec());
    check(values.map(DoubleFloat::from).to_vec());
    check(values.map(|v| Float::with_val(128, v)).to_vec());
}

fn eval_test<T: ElementaryFunctions>(v: &[T]) -> T {
    v[0].sqrt() + v[1].log() + v[1].sin() - v[0].cos() + v[1].tan() - v[2].asin() + v[3].acos()
        - v[0].atan2(&v[1])
        + v[1].sinh()
        - v[0].cosh()
        + v[1].tanh()
        - v[4].asinh()
        + v[1].acosh() / v[5].atanh()
        + v[1].powf(&v[0])
}

#[test]
fn multi_precision_float_raw_roundtrip() {
    let value = Float::with_val(128, 1.25);

    let borrowed = Float::from_raw(value.as_raw().clone());
    assert_eq!(borrowed, value);

    let copied = Float::from_raw(value.to_raw());
    assert_eq!(copied, value);

    let consumed = Float::from_raw(value.clone().into_raw());
    assert_eq!(consumed, value);
}

#[test]
fn double() {
    let r = eval_test(&[5., 7., 0.3, 0.5, 0.7, 0.4]);
    assert_eq!(r, 17293.219725825093);
}

#[test]
fn double_float() {
    let r = eval_test(&[
        DoubleFloat::from(5.),
        DoubleFloat::from(7.),
        DoubleFloat::from(3.) / DoubleFloat::from(10.),
        DoubleFloat::from(1.) / DoubleFloat::from(2.),
        DoubleFloat::from(7.) / DoubleFloat::from(10.),
        DoubleFloat::from(4.) / DoubleFloat::from(10.),
    ]);

    const N: u32 = 106;
    let expected = eval_test(&[
        Float::with_val(N, 5.),
        Float::with_val(N, 7.),
        Float::with_val(N, 3.) / Float::with_val(N, 10.),
        Float::with_val(N, 1.) / Float::with_val(N, 2.),
        Float::with_val(N, 7.) / Float::with_val(N, 10.),
        Float::with_val(N, 4.) / Float::with_val(N, 10.),
    ])
    .to_double_float();

    assert!((r - expected).norm() < DoubleFloat::from(2e-27));
}

#[test]
fn error_propagation() {
    let a = ErrorPropagatingFloat::new(5., 16.);
    let b = ErrorPropagatingFloat::new(7., 16.);
    let c = ErrorPropagatingFloat::new(0.3, 16.);
    let d = ErrorPropagatingFloat::new(0.5, 16.);
    let e = ErrorPropagatingFloat::new(0.7, 16.);
    let f = ErrorPropagatingFloat::new(0.4, 16.);

    fn expression<T: ElementaryFunctions>(a: T, b: T, c: T, d: T, e: T, f: T) -> T {
        a.sqrt() + b.log() + b.sin() - a.cos() + b.tan() - c.asin() + d.acos() - a.atan2(&b)
            + b.sinh()
            - a.cosh()
            + b.tanh()
            - e.asinh()
            + b.acosh() / f.atanh()
            + b.powf(&a)
    }
    let inputs = [a, b, c, d, e, f];
    let [a, b, c, d, e, f] = inputs;
    let r = expression(a, b, c, d, e, f);
    assert_eq!(*r.get_num(), 17293.219725825093);
    assert!(r.get_precision().unwrap() > 14.);
    // Check the supplied uncertainty against independently evaluated high-
    // precision corners, rather than pinning a particular propagation formula.
    for corner in 0..64 {
        let values: [Float; 6] = std::array::from_fn(|i| {
            let sign = if corner & (1 << i) == 0 { -1 } else { 1 };
            Float::with_val(256, *inputs[i].get_num())
                + Float::with_val(256, inputs[i].get_absolute_error()) * sign
        });
        let [a, b, c, d, e, f] = values;
        let expected = expression(a, b, c, d, e, f);
        let difference = (expected - Float::with_val(256, *r.get_num())).absolute_magnitude();
        assert!(
            difference <= r.get_error_magnitude(),
            "corner {corner}: difference {difference:?}, error {:?}",
            r.get_error_magnitude()
        );
    }
}

#[test]
fn error_truncation() {
    let input = ErrorPropagatingFloat::new(0.0000000123456789, 9.);
    let a = input.exp().log();
    // Rounding exp(x) near one loses accuracy before log brings the center
    // back to x. Check independent endpoints rather than one error formula.
    assert!(a.get_precision().unwrap() > 7.);
    assert!(a.get_precision().unwrap() < input.get_precision().unwrap());
    for sign in [-1, 1] {
        let endpoint = Float::with_val(256, *input.get_num())
            + Float::with_val(256, input.get_absolute_error()) * sign;
        let reference = endpoint.exp().log();
        let difference = (reference - Float::with_val(256, *a.get_num())).absolute_magnitude();
        assert!(difference <= a.get_error_magnitude());
    }
}

#[test]
fn large_cancellation() {
    let a = ErrorPropagatingFloat::new(Float::with_val(200, 1e-50), 60.);
    let r = (a.exp() - a.one()) / a;
    assert!(format!("{r}").starts_with("1.00000000"));
    assert!(r.get_precision().unwrap() > 9.);
}

#[test]
fn complex() {
    let a = Complex::new(1., 2.);
    let b: Complex<f64> = Complex::new(3., 4.);

    let r = a.sqrt() + b.log() - a.exp() + b.sin() - a.cos() + b.tan() - a.asin() + b.acos()
        - a.atan2(&b)
        + b.sinh()
        - a.cosh()
        + b.tanh()
        - a.asinh()
        + b.acosh() / a.atanh()
        + b.powf(&a);
    assert!((r.re - 0.1924131450685842).abs() < 1e-14);
    assert!((r.im + 39.83285329561913).abs() < 1e-13);
}

#[test]
fn complex_tangents_large_arguments() {
    for x in [400.0, 1000.0, f64::MAX, f64::INFINITY] {
        for sign in [-1.0, 1.0] {
            for y in [0.0, 0.3, -2.0, f64::MAX] {
                assert_eq!(Complex::new(sign * x, y).tanh(), Complex::new(sign, 0.0));
                assert_eq!(Complex::new(y, sign * x).tan(), Complex::new(0.0, sign));
            }
        }
    }

    // Doubling the trigonometric argument must not overflow either.
    let t = Complex::new(f64::MAX, 0.0).tan();
    assert!((t.re - f64::MAX.tan()).abs() < 1e-15);
    assert_eq!(t.im, 0.0);
    let t = Complex::new(0.0, f64::MAX).tanh();
    assert_eq!(t.re, 0.0);
    assert!((t.im - f64::MAX.tan()).abs() < 1e-15);
}

#[test]
fn complex_tangents_against_high_precision() {
    // The original double-angle formula is a useful independent reference at
    // high precision, where these arguments neither overflow nor cancel.
    for x in [0.0, 1e-200, 1e-12, 0.1, 1.0, 20.0, 350.0, 370.0, 400.0] {
        for y in [0.0, 1e-200, 0.3, std::f64::consts::FRAC_PI_2, 2.0] {
            for sign in [-1.0, 1.0] {
                let x = sign * x;
                let re = Float::with_val(256, x);
                let im = Float::with_val(256, y);
                let two_re = re.clone() + &re;
                let two_im = im.clone() + &im;
                let denominator = two_re.cosh() + two_im.cos();
                let expected = Complex::new(
                    (two_re.sinh() / &denominator).to_f64(),
                    (two_im.sin() / denominator).to_f64(),
                );
                for (actual, expected) in [
                    (Complex::new(x, y).tanh(), expected),
                    (
                        Complex::new(y, x).tan(),
                        Complex::new(expected.im, expected.re),
                    ),
                ] {
                    for (actual, expected) in [(actual.re, expected.re), (actual.im, expected.im)] {
                        assert!(
                            (actual - expected).abs()
                                <= 2e-14 * expected.abs() + 8.0 * f64::from_bits(1),
                            "x={x}, y={y}: {actual} != {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn complex_tangents_double_float() {
    for x in [400.0, 1000.0, f64::MAX] {
        let z = Complex::new(DoubleFloat::from(x), DoubleFloat::from(0.0));
        assert_eq!(z.tanh(), z.one());
        let z = Complex::new(DoubleFloat::from(0.0), DoubleFloat::from(x));
        assert_eq!(z.tan(), z.i());
    }
}

#[test]
fn complex_tangents_preserve_precision() {
    for x in [0.1, 20.0, 400.0] {
        let re = Float::with_val(256, x);
        let im = Float::with_val(256, 0.3);
        let two_re = re.clone() + &re;
        let two_im = im.clone() + &im;
        let denominator = two_re.cosh() + two_im.cos();
        let expected = Complex::new(two_re.sinh() / &denominator, two_im.sin() / denominator);
        let actual = Complex::new(re, im).tanh();
        for (actual, expected) in [(&actual.re, &expected.re), (&actual.im, &expected.im)] {
            assert!(((actual.clone() - expected) / expected).norm().to_f64() < 1e-70);
        }

        if x < 400.0 {
            let actual = Complex::new(DoubleFloat::from(x), DoubleFloat::from(0.3)).tanh();
            for (actual, expected) in [(actual.re, &expected.re), (actual.im, &expected.im)] {
                let expected = expected.to_double_float();
                assert!(((actual - expected) / expected).norm() < DoubleFloat::from(1e-29));
            }
        }
    }
}

#[test]
fn float_int() {
    let a = Float::with_val(53, 0.123456789123456);
    let b = a / 10i64 * 1300;
    assert_eq!(b.get_precision(), 53);

    let a = Float::with_val(53, 12345.6789);
    let b = a - 12345;
    assert_eq!(b.get_precision(), 40);
}

#[test]
fn large_float_to_integer() {
    let value = Float::parse("123456789123456789123456789123456789", None).unwrap();
    assert_eq!(
        value.round_to_nearest_integer().to_string(),
        "123456789123456789123456789123456789"
    );
}

#[test]
fn high_precision_euler_constant() {
    let value = Float::new(200).euler();
    let formatted = format!("{value:.40e}");
    assert!(
        formatted.starts_with("5.77215664901532860606512090082402431042"),
        "{formatted}"
    );
}

#[test]
fn lower_exp_preserves_precision() {
    let value = Float::new(200).pi();
    let formatted = format!("{value:.55e}");
    assert!(formatted.starts_with("3.14159265358979323846264338327950288419716939937510"));
}

/// The float with the exact value `mantissa * 2^exponent`.
fn dyadic_float(prec: u32, mantissa: &Integer, exponent: i64) -> Float {
    let power = Integer::from(2u64).pow(exponent.unsigned_abs());
    let value = if exponent >= 0 {
        Rational::from(mantissa * power)
    } else {
        Rational::from((mantissa.clone(), power))
    };
    let float = value.to_multi_prec_float(prec);
    assert_eq!(
        float.to_rational(),
        value,
        "{mantissa} * 2^{exponent} at {prec} bits"
    );
    float
}

/// `mantissa * 2^exponent` with `digits` significant digits, rounded half to
/// even with integer arithmetic and laid out like `Float`'s `{:.N}` / `{:.Ne}`.
fn exact_decimal(mantissa: &Integer, exponent: i64, digits: usize, scientific: bool) -> String {
    let ten = |k: i64| Integer::from(10u64).pow(k as u64);
    let power = Integer::from(2u64).pow(exponent.unsigned_abs());
    let (num, den) = if exponent >= 0 {
        (mantissa.abs() * power, Integer::from(1u64))
    } else {
        (mantissa.abs(), power)
    };
    // `num * 10^shift / den` with the decimal exponent `k`.
    let scaled = |k: i64| {
        let shift = digits as i64 - 1 - k;
        if shift >= 0 {
            (&num * ten(shift), den.clone())
        } else {
            (num.clone(), &den * ten(-shift))
        }
    };
    let bits = mantissa.abs().significant_bits() as i64 + exponent;
    let mut k = ((bits - 1) as f64 * std::f64::consts::LOG10_2).floor() as i64;
    loop {
        let (n, d) = scaled(k);
        if n < &d * ten(digits as i64 - 1) {
            k -= 1;
        } else if n >= d * ten(digits as i64) {
            k += 1;
        } else {
            break;
        }
    }
    let (n, d) = scaled(k);
    let (mut quotient, remainder) = n.quot_rem(&d);
    let twice = remainder * Integer::from(2u64);
    if twice > d || (twice == d && &quotient % Integer::from(2u64) == 1u64) {
        quotient += Integer::from(1u64);
        if quotient == ten(digits as i64) {
            quotient = ten(digits as i64 - 1);
            k += 1;
        }
    }

    let mut text = quotient.to_string();
    if !scientific && (0..digits as i64).contains(&k) {
        if (k as usize) + 1 < digits {
            text.insert(k as usize + 1, '.');
        }
    } else {
        if digits > 1 {
            text.insert(1, '.');
        }
        text = format!("{text}e{k}");
    }
    if mantissa.is_negative() {
        text.insert(0, '-');
    }
    text
}

fn check_decimal(prec: u32, mantissa: &Integer, exponent: i64, digits: &[usize]) {
    let x = dyadic_float(prec, mantissa, exponent);
    // `{}` prints floor(prec * log10 2) digits, or round-trip digits when that is 0.
    let round_trip = 1 + (f64::from(prec) * std::f64::consts::LOG10_2).ceil() as usize;
    let default = (f64::from(prec) * std::f64::consts::LOG10_2).floor() as usize;
    let default = if default == 0 { round_trip } else { default };
    let outputs = [
        (format!("{x}"), default, false),
        (format!("{x:e}"), default, true),
        (format!("{x:.0}"), round_trip, false),
        (format!("{x:?}"), round_trip, false),
    ]
    .into_iter()
    .chain(digits.iter().flat_map(|&digits| {
        [
            (format!("{x:.digits$}"), digits, false),
            (format!("{x:.digits$e}"), digits, true),
        ]
    }));
    for (text, digits, scientific) in outputs {
        assert_eq!(
            text,
            exact_decimal(mantissa, exponent, digits, scientific),
            "{digits} digits of {mantissa} * 2^{exponent} at {prec} bits"
        );
    }
}

#[test]
fn decimal_output_is_correctly_rounded() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut random_bits = |bits: u32| {
        let mut mantissa = Integer::from(1u64);
        for _ in 1..bits {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            mantissa = mantissa * Integer::from(2u64) + Integer::from(state & 1);
        }
        mantissa
    };
    let digits = [1, 2, 9, 15, 17, 21, 40, 100, 300];
    for prec in [1, 2, 24, 32, 53, 64, 65, 96, 128, 200] {
        let p = i64::from(prec);
        for exponent in [1 - p, 30 - p, -40 - p, -300 - p, 1000, -3000] {
            for i in 0..12 {
                let mantissa = random_bits(prec);
                let mantissa = if i % 2 == 0 { mantissa } else { -mantissa };
                check_decimal(prec, &mantissa, exponent, &digits);
            }
        }
        let mantissa = random_bits(prec);
        check_decimal(prec, &mantissa, 100_000, &[1, 17, 40]);
        check_decimal(prec, &-mantissa, -100_000, &[1, 17, 40]);
    }

    for (prec, mantissa, exponent) in [
        // The default 15 digits of these doubles lie next to a decimal tie,
        // which rounding first to 20 digits turns into an exact one.
        (53, "8194405522515167", -52),
        (53, "6010081244032040", -52),
        (53, "7559689723279181", -52),
        // One 32-bit limb holds only 10 decimal digits.
        (32, "2469135781", -1),
        (32, "4294967295", -31),
        (32, "4037536652", -31),
        (32, "4088039282", -31),
        (24, "8833543", -23),
        (65, "32157937971057354094", -105),
        (128, "203996285518744585537236558671159300505", -127),
        // 1.25 + 2^-127: the 39 digits of 128 bits read 1.25000…, not a tie.
        (128, "212676479325586539664609129644855132161", -127),
        // Exact decimal ties round to even.
        (53, "5", -2),
        (53, "3", -3),
        (53, "45", -1),
        (53, "1", -1074),
    ] {
        let mantissa = Integer::from_str(mantissa).unwrap();
        for mantissa in [mantissa.clone(), -mantissa] {
            check_decimal(prec, &mantissa, exponent, &[1, 2, 3, 10, 12, 26, 40, 100]);
        }
    }
}

#[test]
fn decimal_output_of_extreme_exponents() {
    // `scale * 2^exponent`, by exact squaring (a rational would be too slow).
    let scaled = |scale: f64, mut exponent: i64| {
        let mut power = Float::with_val(53, if exponent < 0 { 0.5 } else { 2. });
        let mut x = Float::with_val(53, scale);
        exponent = exponent.abs();
        while exponent > 0 {
            if exponent & 1 == 1 {
                x *= &power;
            }
            power = power.clone() * &power;
            exponent >>= 1;
        }
        x
    };
    let x = scaled(1.5, 10_000_000);
    assert_eq!(
        format!("{x:.40e}"),
        "1.357472595954120045209460400156306103437e3010300"
    );
    let x = scaled(-1.5, -10_000_000);
    assert_eq!(
        format!("{x:.40e}"),
        "-1.657492023563505998839901186747424555045e-3010300"
    );
    assert_eq!(format!("{x}"), "-1.65749202356351e-3010300");
}

#[test]
fn float_debug_prints_decimal() {
    assert_eq!(
        format!("{:?}", Float::with_val(53, 1.5)),
        "1.5000000000000000"
    );
    assert_eq!(format!("{:.3?}", Float::with_val(53, -0.1)), "-1.00e-1");
    assert_eq!(format!("{:?}", Float::with_val(53, -0.)), "-0");
    assert_eq!(format!("{:?}", Float::with_val(53, f64::INFINITY)), "inf");
    assert_eq!(format!("{:?}", Float::with_val(53, f64::NAN)), "NaN");
}

#[test]
fn float_rational() {
    let a = Float::with_val(53, 1000);
    let b: Float = a * Rational::from((-3001, 30)) / Rational::from((1, 2));
    assert_eq!(b.get_precision(), 53);

    let a = Float::with_val(53, 1000);
    let b: Float = a + Rational::new(
        Integer::from_str("-3128903712893789123789213781279").unwrap(),
        Integer::from_str("30890231478123748912372").unwrap(),
    );
    assert_eq!(b.get_precision(), 71);
}

#[test]
fn float_cancellation() {
    let a = Float::with_val(10, 1000);
    let b = a + 10i64;
    assert_eq!(b.get_precision(), 11);

    let a = Float::with_val(53, -1001);
    let b = a + 1000i64;
    assert_eq!(b.get_precision(), 45); // tight bound is 44 digits

    let a = Float::with_val(53, 1000);
    let b = Float::with_val(100, -1001);
    let c = a + b;
    assert_eq!(c.get_precision(), 45); // tight bound is 44 digits

    let a = Float::with_val(20, 1000);
    let b = Float::with_val(40, 1001);
    let c = a + b;
    assert_eq!(c.get_precision(), 22);

    let a = Float::with_val(4, 18.0);
    let b = Float::with_val(24, -17.9199009);
    let c = a + b;
    assert_eq!(c.get_precision(), 1); // capped at 1

    let a = Float::with_val(24, 18.00000);
    let b = Float::with_val(24, -17.992);
    let c = a + b;
    assert_eq!(c.get_precision(), 14);
}

#[test]
fn float_growth() {
    let a = Float::with_val(53, 0.01);
    let b = a.exp();
    assert_eq!(b.get_precision(), 60);

    let a = Float::with_val(53, 0.8);
    let b = a.exp();
    assert_eq!(b.get_precision(), 54);

    let a = Float::with_val(53, 200);
    let b = a.exp();
    assert_eq!(b.get_precision(), 46);

    let a = Float::with_val(53, 0.8);
    let b = a.log();
    assert_eq!(b.get_precision(), 53);

    let a = Float::with_val(53, 300.0);
    let b = a.log();
    assert_eq!(b.get_precision(), 57);

    let a = Float::with_val(53, 1.5709);
    let b = a.sin();
    assert_eq!(b.get_precision(), 53);

    let a = Float::with_val(53, 14.);
    let b = a.tanh();
    assert_eq!(b.get_precision(), 66);

    let a = Float::with_val(53, 1.);
    let b = Float::with_val(53, 0.1);
    let b = a.powf(&b);
    assert_eq!(b.get_precision(), 57);

    let a = Float::with_val(53, 1.);
    let b = Float::with_val(200, 0.1);
    let b = a.powf(&b);
    assert_eq!(b.get_precision(), 57);
}

#[test]
fn powf_prec() {
    let a = Float::with_val(53, 10.);
    let b = Float::with_val(200, 0.1);
    let c = a.powf(&b);
    assert_eq!(c.get_precision(), 57);

    let a = Float::with_val(200, 2.);
    let b = Float::with_val(53, 0.1);
    let c = a.powf(&b);
    assert_eq!(c.get_precision(), 58);

    let a = Float::with_val(53, 3.);
    let b = Float::with_val(200, 20.);
    let c = a.powf(&b);
    assert_eq!(c.get_precision(), 49);

    let a = Float::with_val(200, 1.);
    let b = Float::with_val(53, 0.1);
    let c = a.powf(&b);
    assert_eq!(c.get_precision(), 57); // a=1 is anomalous

    let a = Float::with_val(200, 0.4);
    let b = Float::with_val(53, 0.1);
    let c = a.powf(&b);
    assert_eq!(c.get_precision(), 57);
}

/// `2^k` as a rational.
fn pow2(k: i64) -> Rational {
    let p = Rational::from(Integer::from(2).pow(k.unsigned_abs()));
    if k < 0 { p.inv() } else { p }
}

/// `|value - exact| / |exact|` in units of `2^-value.prec()`: below 1 when
/// `value` is correctly rounded to its precision and below 2 when it is faithful.
fn relative_error_units(value: &Float, exact: &Rational) -> Rational {
    (value.to_rational() - exact).abs() / exact.abs() * pow2(value.prec() as i64)
}

/// `exp(x)` for `|x| <= 2^-10` from its Taylor series, to well over 300 bits.
fn exp_taylor(x: &Rational) -> Rational {
    let (mut sum, mut term) = (Rational::one(), Rational::one());
    for k in 1..40 {
        term = term * x / Rational::from(k);
        sum += &term;
    }
    sum
}

/// `m 2^k` as a 64-bit float.
fn dyadic(m: i64, k: i64) -> Float {
    Float::from_rational_round(
        &(Rational::from(m) * pow2(k)),
        64,
        RoundingDirection::Nearest,
    )
}

/// The value of `x` at a high precision, as a reference for elementary functions.
fn reference(x: &Float, f: impl Fn(&Float) -> Float) -> Rational {
    let mut x = x.clone();
    x.set_prec(1024);
    f(&x).to_rational()
}

#[test]
fn elementary_functions_compute_at_claimed_precision() {
    // exp of a small argument claims more bits than its input has, and must
    // compute them: exp(2^-100) at 164 bits is 1 + 2^-100, not 1.
    let x = Float::from_rational_round(&pow2(-100), 64, RoundingDirection::Nearest);
    let r = x.exp();
    assert_eq!(r.prec(), 164);
    assert_eq!(r.to_rational() - Rational::one(), pow2(-100));

    let x = Float::from_rational_round(&(pow2(-10) + pow2(-70)), 64, RoundingDirection::Nearest);
    let r = x.exp();
    assert_eq!(r.prec(), 74);
    assert!(relative_error_units(&r, &exp_taylor(&x.to_rational())) < Rational::one());

    let x = Float::with_val(53, 2);
    let r = x.sqrt();
    assert_eq!(r.prec(), 54);
    assert!(relative_error_units(&r, &reference(&x, Float::sqrt)) < Rational::one());

    let log = Float::log as fn(&Float) -> Float;
    let tanh = Float::tanh as fn(&Float) -> Float;
    for (x, f, prec) in [
        (dyadic(3, 200), log, 72),
        (dyadic(5, -100), log, 71),
        (Float::with_val(64, 20), tanh, 80),
        (Float::with_val(64, 3), tanh, 71),
    ] {
        let r = f(&x);
        assert_eq!(r.prec(), prec);
        let error = relative_error_units(&r, &reference(&x, f));
        assert!(error < 2, "f({x}) = {r} is off by {error} units");
    }
}

#[test]
fn tracked_exp_of_small_argument_keeps_its_value() {
    let x = Float::from_rational_round(&pow2(-100), 64, RoundingDirection::Nearest);
    let exact = exp_taylor(&x.to_rational());

    let r = ErrorPropagatingFloat::new_with_absolute_error(x.clone(), 0.).exp();
    let error = (r.get_num().to_rational() - &exact).abs();
    assert!(error.to_f64() <= r.get_absolute_error());
    let m1 = r - &ErrorPropagatingFloat::new_with_absolute_error(Float::with_val(64, 1), 0.);
    assert_ne!(m1.get_num().to_rational(), Rational::zero());
    let error = (m1.get_num().to_rational() - (exact.clone() - Rational::one())).abs();
    assert!(error.to_f64() <= m1.get_absolute_error());

    let radius = Float::from_rational_round(&pow2(-110), 64, RoundingDirection::Nearest);
    let ball = RealBall::new(x, radius).exp();
    assert!(ball.lower_bound().to_rational() > Rational::one());
    assert!(ball.lower_bound().to_rational() < exact);
    assert!(ball.upper_bound().to_rational() > exact);
}

#[test]
fn powf_round_keeps_requested_precision() {
    use RoundingDirection::{Down, Nearest, Up};
    let base = Float::from_rational_round(&(Rational::one() + pow2(-255)), 256, Nearest);
    let exponent = Float::from_rational_round(&pow2(255), 256, Nearest);
    assert_eq!(base.powf(&exponent).prec(), 1);

    // Significand from MPFR at 256 bits, with the power evaluated directly.
    let significand = Integer::from_str(
        "78688883013276200091698248537162581920209762369847930022367595957783191892987",
    )
    .unwrap();
    let lower = Rational::from(significand) * pow2(-254);
    for direction in [Down, Nearest, Up] {
        let result = base.powf_round(&exponent, 256, direction);
        assert_eq!(result.prec(), 256);
        let expected = if direction == Up {
            &lower + &pow2(-254)
        } else {
            lower.clone()
        };
        assert_eq!(result.to_rational(), expected);
    }
}

#[test]
fn powf_round_matches_exact_powers() {
    use RoundingDirection::{Down, Nearest, Up};
    for (base, exponent, exact) in [
        (3, 2., Rational::from(9)),
        (-3, 3., Rational::from(-27)),
        (-3, -3., Rational::new(-1, 27)),
        (16, -0.25, Rational::new(1, 2)),
        (81, 0.75, Rational::from(27)),
        (0, 0., Rational::one()),
    ] {
        let base = Float::with_val(12, base);
        let exponent = Float::with_val(53, exponent);
        for prec in [1, 2, 3, 4, 53, 64, 127] {
            for direction in [Down, Nearest, Up] {
                let result = base.powf_round(&exponent, prec, direction);
                assert_eq!(result.prec(), prec);
                assert!(
                    result.is_finite(),
                    "{base}^{exponent} at {prec} bits, {direction:?}"
                );
                assert_eq!(
                    result.to_rational(),
                    round_to_bits_in(&exact, prec, direction),
                    "{base}^{exponent} at {prec} bits, {direction:?}"
                );
            }
        }
    }
}

#[test]
fn powf_round_handles_special_values() {
    use RoundingDirection::Nearest;
    let pow =
        |x: f64, y: f64| Float::with_val(53, x).powf_round(&Float::with_val(53, y), 53, Nearest);
    for (x, y, expected) in [
        (f64::NAN, 0., 1.0f64),
        (1., f64::NAN, 1.),
        (-1., f64::INFINITY, 1.),
        (0.5, f64::NEG_INFINITY, f64::INFINITY),
        (2., f64::NEG_INFINITY, 0.),
        (f64::NEG_INFINITY, -3., -0.),
        (-0., -3., f64::NEG_INFINITY),
    ] {
        assert_eq!(pow(x, y).to_f64().to_bits(), expected.to_bits(), "{x}^{y}");
    }
    assert!(pow(-2., 0.5).to_f64().is_nan());
}

#[test]
fn powf_round_directed_range_limits() {
    use RoundingDirection::{Down, Nearest, Up};
    let two = Float::with_val(64, 2);
    let huge = Float::with_val(64, 1u64 << 32);
    let pow = |e: &Float, direction| two.powf_round(e, 53, direction);
    assert!(pow(&huge, Down).is_finite());
    assert!(!pow(&huge, Up).is_finite());
    let tiny = -huge;
    assert_eq!(pow(&tiny, Nearest), Float::new(53));
    assert_eq!(pow(&tiny, Down), Float::new(53));
    assert!(pow(&tiny, Up) > Float::new(53));
}

#[test]
fn powf_round_resolves_near_halfway_roots() {
    use RoundingDirection::{Down, Nearest, Up};
    // sqrt(25/16) = 1.25, exactly halfway between 1 and 1.5 at two bits.
    let half = Float::with_val(8, 0.5);
    for delta in [-pow2(-400), Rational::zero(), pow2(-400)] {
        let x = Float::from_rational_round(&(Rational::new(25, 16) + &delta), 402, Nearest);
        let lower = Float::with_val(2, 1);
        let upper = Float::with_val(2, 1.5);
        assert_eq!(x.powf_round(&half, 2, Down), lower);
        assert_eq!(x.powf_round(&half, 2, Up), upper);
        assert_eq!(
            x.powf_round(&half, 2, Nearest),
            if delta > Rational::zero() {
                upper
            } else {
                lower
            }
        );
    }
}

#[test]
fn powf_rounds_only_the_result() {
    // The result has 84 bits; rounding the base to 84 bits first would give 1.
    let x = Float::from_rational_round(
        &(Rational::one() + pow2(-90)),
        100,
        RoundingDirection::Nearest,
    );
    let r = x.powf(&Float::with_val(100, 65536));
    assert_eq!(r.prec(), 84);
    assert_eq!(r.to_rational(), Rational::one() + pow2(-74));

    for (base, prec, e, result_prec) in [(1.1, 200, 1000i64, 191), (0.7, 200, -3000, 189)] {
        let x = Float::with_val(prec, base);
        let r = x.powf(&Float::with_val(prec, e));
        assert_eq!(r.prec(), result_prec);
        let exact = x.to_rational().pow(e.unsigned_abs());
        let exact = if e < 0 { exact.inv() } else { exact };
        assert!(relative_error_units(&r, &exact) < Rational::one());
    }

    // Here the result has more bits than the base, which must be computed and
    // not padded: if r = 10^(1/8) (1 + d), then r^8 = 10 (1 + 8 d + O(d^2)).
    let r = Float::with_val(53, 10).powf(&Float::with_val(53, 0.125));
    assert_eq!(r.prec(), 56);
    let d =
        (r.to_rational().pow(8) / Rational::from(10) - Rational::one()).abs() / Rational::from(8);
    assert!(d * pow2(56) < 2);
}

#[test]
fn lowered_exp_is_correctly_rounded() {
    // exp(x) for |x| in [32, 64) at 130 bits has 125 bits, which astro stores
    // in 128 bits: computing at that storage size leaves too few guard bits
    // to round correctly to 125 bits.
    let example = Integer::from_str("1104845570763379572331484618928217185129").unwrap();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Integer::from(state >> 1)
    };
    let mantissas = (0..100).map(|_| {
        // 2^129 <= m < 2^130
        Integer::from(2).pow(129) + next() * Integer::from(2).pow(66) + next()
    });
    for (i, m) in std::iter::once(example).chain(mantissas).enumerate() {
        let x = Rational::from(m) * pow2(-124);
        let x = if i % 2 == 1 { -x } else { x };
        let x = Float::from_rational_round(&x, 130, RoundingDirection::Nearest);
        let r = x.exp();
        assert_eq!(r.prec(), 125);
        let exact = round_to_bits_in(&reference(&x, Float::exp), 125, RoundingDirection::Nearest);
        assert_eq!(r.to_rational(), exact, "exp({x}) is not correctly rounded");
    }
}

#[test]
fn powf_cost_follows_result_precision() {
    // The result has 44 bits, so the base's other 299956 bits barely matter:
    // they must not be carried through ln and exp.
    let e = Float::with_val(53, 1000.3);
    let start = std::time::Instant::now();
    let r = Float::with_val(300_000, 1.1).powf(&e);
    let elapsed = start.elapsed();
    assert_eq!(r.prec(), 44);
    let mut e_ref = e.clone();
    e_ref.set_prec(1024);
    let exact = Float::with_val(1024, 1.1).powf(&e_ref).to_rational();
    assert!(relative_error_units(&r, &exact) < Rational::one());
    assert!(elapsed.as_secs_f64() < 1., "1.1^1000.3 took {elapsed:?}");
}

#[cfg(feature = "serde")]
#[test]
fn double_float_serde_checks_parts() {
    let value = DoubleFloat::from_compensated_sum(1., 2f64.powi(-60));
    let encoded = serde_json::to_string(&value).unwrap();
    let decoded: DoubleFloat = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, value);
    assert!(serde_json::from_str::<DoubleFloat>("[1.0, 0.5]").is_err());
}

#[cfg(feature = "bincode")]
#[test]
fn double_float_bincode_checks_parts() {
    let config = bincode::config::standard();
    let value = DoubleFloat::from_compensated_sum(1., 2f64.powi(-60));
    let encoded = bincode::encode_to_vec(value, config).unwrap();
    let (decoded, _) = bincode::decode_from_slice::<DoubleFloat, _>(&encoded, config).unwrap();
    assert_eq!(decoded, value);
    let invalid = bincode::encode_to_vec([1.0_f64, 0.5], config).unwrap();
    assert!(bincode::decode_from_slice::<DoubleFloat, _>(&invalid, config).is_err());
}

#[cfg(feature = "bincode")]
#[test]
fn bincode_export() {
    let a = Float::with_val(15, 1.127361273);
    let encoded = bincode::encode_to_vec(&a, bincode::config::standard()).unwrap();
    let b: Float = bincode::decode_from_slice(&encoded, bincode::config::standard())
        .unwrap()
        .0;
    assert_eq!(a, b);
}

#[test]
fn complex_gcd() {
    let gcd = Complex::new(Rational::new(3, 2), Rational::new(1, 2))
        .gcd(&Complex::new(Rational::new(1, 1), Rational::new(-1, 1)));
    assert_eq!(gcd, Complex::new((1, 2).into(), (-1, 2).into()));

    // Truncating both quotient coordinates gave zero in both directions.
    let g = Complex::new(Integer::from(3), Integer::zero()).gcd(Complex::new(2.into(), 2.into()));
    assert_eq!(&g.re * &g.re + &g.im * &g.im, Integer::one());
}

#[test]
fn mixed_precision_products_and_quotients_round_once() {
    use crate::domains::float::RoundingDirection;
    for precision in [128, 256, 512] {
        let tiny: Rational = (Integer::one(), Integer::from(2).pow(precision as u64)).into();
        let exact = Rational::one() + tiny;
        for higher_precision in [precision + 1, 2 * precision] {
            let high =
                Float::from_rational_round(&exact, higher_precision, RoundingDirection::Nearest);
            for sign in [1, -1] {
                let high = high.clone() * sign;
                for low in [
                    Float::with_val(precision, 1.5),
                    Float::with_val(precision, 1.25),
                ] {
                    let product = Float::from_rational_round(
                        &(high.to_rational() * low.to_rational()),
                        precision,
                        RoundingDirection::Nearest,
                    );
                    let quotient = Float::from_rational_round(
                        &(high.to_rational() / low.to_rational()),
                        precision,
                        RoundingDirection::Nearest,
                    );
                    for result in [
                        high.clone() * &low,
                        low.clone() * &high,
                        high.clone() * low.clone(),
                        low.clone() * high.clone(),
                    ] {
                        assert_eq!(
                            result, product,
                            "product at {precision}/{higher_precision} bits"
                        );
                        assert_eq!(result.prec(), precision);
                    }
                    for result in [high.clone() / &low, high.clone() / low.clone()] {
                        assert_eq!(
                            result, quotient,
                            "quotient at {precision}/{higher_precision} bits"
                        );
                        assert_eq!(result.prec(), precision);
                    }
                    let mut result = high.clone();
                    result *= &low;
                    assert_eq!(result, product);
                    let mut result = high.clone();
                    result *= low.clone();
                    assert_eq!(result, product);
                    let mut result = high.clone();
                    result /= &low;
                    assert_eq!(result, quotient);
                    let mut result = high.clone();
                    result /= low.clone();
                    assert_eq!(result, quotient);

                    let z = Complex::new(high.clone(), low);
                    let norm = z.clone() * z.conj();
                    assert!(
                        norm.im.is_fully_zero(),
                        "conjugate product at {precision}/{higher_precision} bits: {norm}"
                    );
                    let tracked: Complex<ErrorPropagatingFloat<Float>> = z.into();
                    let norm = tracked.clone() * tracked.conj();
                    assert!(norm.im.get_num().is_fully_zero());
                    assert!(
                        !norm.im.is_exact(),
                        "uncorrelated input errors must remain represented"
                    );
                }
            }
        }
    }
}

#[test]
fn plain_float_units_preserve_sqrt_precision() {
    for precision in [128, 256, 512] {
        let root = Float::with_val(precision, 2).sqrt();
        for unit_precision in [2, precision, 2 * precision] {
            for sign in [1, -1] {
                let unit = Float::with_val(unit_precision, sign);
                let expected = if sign == 1 {
                    root.clone()
                } else {
                    -root.clone()
                };
                for result in [
                    root.clone() * &unit,
                    unit.clone() * &root,
                    root.clone() * unit.clone(),
                    unit.clone() * root.clone(),
                    root.clone() / &unit,
                    root.clone() / unit.clone(),
                ] {
                    assert_eq!(result, expected);
                    assert_eq!(result.prec(), root.prec());
                }
                let mut result = root.clone();
                result *= &unit;
                assert_eq!(result, expected);
                assert_eq!(result.prec(), root.prec());
                let mut result = root.clone();
                result *= unit.clone();
                assert_eq!(result, expected);
                assert_eq!(result.prec(), root.prec());
                let mut result = root.clone();
                result /= &unit;
                assert_eq!(result, expected);
                assert_eq!(result.prec(), root.prec());
                let mut result = root.clone();
                result /= unit;
                assert_eq!(result, expected);
                assert_eq!(result.prec(), root.prec());
            }
        }
    }
}

#[test]
fn tracked_units_retain_uncertainty() {
    for precision in [128, 256, 512] {
        let value = ErrorPropagatingFloat::new_with_absolute_error(
            Float::with_val(precision, 2).sqrt(),
            0.,
        );
        for sign in [1, -1] {
            let unit = ErrorPropagatingFloat::new_with_absolute_error(
                Float::with_val(precision / 2, sign),
                0.125,
            );
            let expected_error = value.get_num().absolute_magnitude() * unit.get_error_magnitude();
            for result in [
                value.clone() * &unit,
                unit.clone() * &value,
                value.clone() / &unit,
            ] {
                assert!(!result.is_exact());
                assert!(result.get_error_magnitude() >= expected_error);
            }
        }
    }
}

#[test]
fn tracked_real_complex_operations_preserve_exact_imaginary_zero() {
    fn check<T: RealScalar + ElementaryFunctions>(
        x: Complex<ErrorPropagatingFloat<T>>,
        y: Complex<ErrorPropagatingFloat<T>>,
    ) {
        for (name, result) in [
            ("add", x.clone() + &y),
            ("sub", x.clone() - &y),
            ("mul", x.clone() * &y),
            ("div", x.clone() / &y),
            ("pow", x.pow(3)),
            ("powf", x.powf(&y)),
            ("sqrt", x.sqrt()),
            ("log", x.log()),
            ("exp", x.exp()),
            ("sin", x.sin()),
            ("cos", x.cos()),
        ] {
            assert!(
                result.im.is_exact_zero(),
                "{name} introduced imaginary uncertainty: {result}"
            );
            assert!(!result.re.is_exact(), "{name} discarded real uncertainty");
            assert!(
                result.re.get_num().is_finite(),
                "{name} returned a nonfinite center"
            );
        }
    }
    check(
        Complex::from(ErrorPropagatingFloat::new_with_absolute_error(2., 0.001)),
        Complex::from(ErrorPropagatingFloat::new_with_absolute_error(1.5, 0.001)),
    );
    for precision in [128, 256, 512] {
        for other_precision in [precision / 2, precision, 2 * precision] {
            check(
                Complex::from(ErrorPropagatingFloat::new_with_absolute_error(
                    Float::with_val(precision, 2),
                    0.001,
                )),
                Complex::from(ErrorPropagatingFloat::new_with_absolute_error(
                    Float::with_val(other_precision, 1.5),
                    0.001,
                )),
            );
        }
    }
}

#[test]
fn tracked_complex_sqrt_at_uncertain_origin_has_finite_error() {
    for precision in [128, 256, 512] {
        let exact = Complex::new(
            ErrorPropagatingFloat::<Float>::exact_zero(precision),
            ErrorPropagatingFloat::<Float>::exact_zero(precision),
        )
        .sqrt();
        assert!(exact.re.is_exact_zero());
        assert!(exact.im.is_exact_zero());
    }
    fn check<T: RealScalar + ElementaryFunctions>(value: Complex<ErrorPropagatingFloat<T>>) {
        let re_error = value.re.get_error_magnitude();
        let im_error = value.im.get_error_magnitude();
        let root = value.sqrt();
        for component in [&root.re, &root.im] {
            assert!(component.get_num().is_fully_zero());
            assert!(component.get_error_magnitude().is_finite());
            assert!(!component.is_exact());
        }
        // Compare with independently evaluated points, not the rounding excess
        // of a particular sequence of magnitude operations.
        for re_sign in [-1, 0, 1] {
            for im_sign in [-1, 0, 1] {
                let sample = Complex::new(
                    Float::with_val(256, re_error.to_f64().unwrap()) * re_sign,
                    Float::with_val(256, im_error.to_f64().unwrap()) * im_sign,
                )
                .sqrt();
                assert!(sample.re.absolute_magnitude() <= root.re.get_error_magnitude());
                assert!(sample.im.absolute_magnitude() <= root.im.get_error_magnitude());
            }
        }
    }
    for (re_error, im_error) in [(0.001, 0.002), (0., 0.002), (0.001, 0.)] {
        check(Complex::new(
            ErrorPropagatingFloat::new_with_absolute_error(0., re_error),
            ErrorPropagatingFloat::new_with_absolute_error(0., im_error),
        ));
        for precision in [128, 256, 512] {
            check(Complex::new(
                ErrorPropagatingFloat::new_with_absolute_error(
                    Float::with_val(precision, 0),
                    re_error,
                ),
                ErrorPropagatingFloat::new_with_absolute_error(
                    Float::with_val(2 * precision, 0),
                    im_error,
                ),
            ));
        }
    }
}

/// The integer nearest to `value`, with ties to even, by integer arithmetic.
fn round_half_even(value: &Rational) -> Integer {
    let (floor, remainder) = value.numerator_ref().quot_rem(value.denominator_ref());
    match (&remainder * &Integer::from(2)).cmp(value.denominator_ref()) {
        std::cmp::Ordering::Greater => floor + Integer::one(),
        std::cmp::Ordering::Equal if !floor.quot_rem(&Integer::from(2)).1.is_zero() => {
            floor + Integer::one()
        }
        _ => floor,
    }
}

fn exact(value: f64) -> Rational {
    Rational::try_from(value).unwrap()
}

/// Doubles with rounding hazards: ties, values just below a half, odd
/// integers where `x + 0.5` rounds, and doubles whose shortest decimal is not
/// their value.
const ROUNDING_CASES: [f64; 20] = [
    0.,
    0.5,
    1.5,
    2.5,
    3.5,
    0.7,
    2.7,
    9.99,
    0.49999999999999994,
    4503599627370495.5,
    4503599627370497.,
    9007199254740993.,
    1152921504606846976.,
    1e23,
    1e300,
    f64::MAX,
    f64::MIN_POSITIVE,
    5e-324,
    9.223372036854775e18,
    9223372036854775808.,
];

#[test]
fn integer_from_f64_is_exact() {
    for value in ROUNDING_CASES {
        for value in [value, -value] {
            let truncated = exact(value.trunc());
            assert_eq!(
                Rational::from(Integer::from_f64(value)),
                truncated,
                "{value:e}"
            );
        }
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(crate::domains::integer::MultiPrecisionInteger::from_f64(value).is_none());
    }
}

#[test]
fn float_to_usize_truncates_and_clamps_like_f64() {
    for value in [
        0.,
        -0.,
        0.3,
        0.5,
        0.99,
        1.5,
        2.5,
        2.7,
        -0.4,
        -0.6,
        -2.5,
        1e19,
        1.8446744073709552e19,
        1e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        for prec in [1, 53, 200] {
            let float = Float::with_val(prec, value);
            let expected = if prec == 1 { float.to_f64() } else { value } as usize;
            assert_eq!(float.to_usize_clamped(), expected, "{value:e} at {prec} bits");
        }
    }
    // A bin index of a sampler: n * r with r < 1 must stay below n.
    let r = Float::with_val(53, 1. - 2f64.powi(-53));
    assert_eq!((Float::with_val(53, 4.) * &r).to_usize_clamped(), 3);
}

#[test]
fn round_to_nearest_integer_is_exact_with_ties_to_even() {
    for value in ROUNDING_CASES {
        for value in [value, -value] {
            let expected = round_half_even(&exact(value));
            assert_eq!(value.round_to_nearest_integer(), expected, "f64 {value:e}");
            assert_eq!(
                super::F64::from(value).round_to_nearest_integer(),
                expected,
                "F64 {value:e}"
            );
            assert_eq!(
                DoubleFloat::from(value).round_to_nearest_integer(),
                expected,
                "DoubleFloat {value:e}"
            );
            for prec in [53, 64, 65, 200] {
                let float = Float::with_val(prec, value);
                assert_eq!(float.to_rational(), exact(value), "{value:e} at {prec}");
                assert_eq!(
                    float.round_to_nearest_integer(),
                    expected,
                    "{value:e} at {prec}"
                );
            }
        }
    }

    // Quarters around 0 and 2^100, which need more than one limb.
    for offset in [Integer::zero(), Integer::one() << 100u32] {
        for k in -40..=40 {
            let value = Rational::from((&offset * &Integer::from(4) + Integer::from(k), 4.into()));
            for prec in [110, 128, 129, 300] {
                let float =
                    Float::from_rational_round(&value, prec, super::RoundingDirection::Nearest);
                assert_eq!(float.to_rational(), value, "{value} at {prec}");
                assert_eq!(
                    float.round_to_nearest_integer(),
                    round_half_even(&value),
                    "{value} at {prec}"
                );
            }
        }
    }
}

#[test]
fn double_float_rounding_uses_both_parts() {
    let tiny = 2f64.powi(-60);
    for (hi, lo) in [
        (2f64.powi(60), 3.),
        (2f64.powi(53), 1.),
        (2f64.powi(60), 0.75),
        (2f64.powi(53), 0.5),
        (2f64.powi(53), 1.5),
        (2f64.powi(54), 2.5),
        (2f64.powi(52), 0.5),
        (2.5, tiny),
        (2.5, -tiny),
        (3.5, -tiny),
        (0.5, -tiny),
        (0.5 - 2f64.powi(-54), 2f64.powi(-56)),
        (0.5 - 2f64.powi(-54), -2f64.powi(-56)),
        (0.5 - 2f64.powi(-53), 2f64.powi(-56)),
        (2f64.powi(-54), 2f64.powi(-110)),
        (2f64.powi(51) + 0.5, tiny),
        (2f64.powi(51) + 1.5, -tiny),
        (1e300, 1e280),
    ] {
        for sign in [1., -1.] {
            let value = DoubleFloat::from_compensated_sum(sign * hi, sign * lo);
            let sum = exact(sign * hi) + exact(sign * lo);
            assert_eq!(
                value.round_to_nearest_integer(),
                round_half_even(&sum),
                "{hi:e} + {lo:e}"
            );
        }
    }

    // Reached by ordinary arithmetic: hi = -(1/2 - 2^-54) with lo < 0.
    let value = DoubleFloat::from(-0.5) + DoubleFloat::from(3. * 2f64.powi(-56));
    assert_eq!(value.round_to_nearest_integer(), Integer::zero());
}

#[test]
#[expect(
    clippy::approx_constant,
    reason = "PSLQ inputs are rounded to four decimal places"
)]
fn float_integer_relation() {
    let result = Integer::solve_integer_relation(
        &[
            Float::with_val(53, -32.0177),
            Float::with_val(53, 3.1416),
            Float::with_val(53, 2.7183),
        ],
        Float::with_val(53, 1e-4),
        100,
        Some(Integer::from(100000u64)),
        None,
    )
    .unwrap();
    assert_eq!(result, &[1, 5, 6]);

    let prec = 256;
    let [l2, l3, l5] = [2u32, 3, 5].map(|n| Float::with_val(prec, n).log());
    let x = Float::with_val(prec, 3u32) * &l2 - Float::with_val(prec, 7u32) * &l3
        + Float::with_val(prec, 11u32) * &l5;
    let result = Integer::solve_integer_relation(
        &[l2, l3, l5, x],
        Float::parse("1e-60", Some(prec)).unwrap(),
        1000,
        None,
        None,
    )
    .unwrap();
    let sign = result[3].clone();
    assert_eq!(sign.abs(), 1);
    assert_eq!(
        result.into_iter().map(|c| c * &sign).collect::<Vec<_>>(),
        &[-3, 7, -11, 1]
    );
}

/// `value` rounded once to `prec` bits in `direction`, by integer arithmetic.
fn round_to_bits_in(value: &Rational, prec: u32, direction: super::RoundingDirection) -> Rational {
    use super::RoundingDirection;

    if value.is_zero() {
        return Rational::zero();
    }
    let negative = value.is_negative();
    let num = value.numerator_ref().abs();
    let den = value.denominator();
    // The quotient has `prec` or `prec + 1` bits at this shift.
    let mut shift = i64::from(prec) - num.significant_bits() as i64 + den.significant_bits() as i64;
    let (mut quotient, remainder, divisor) = loop {
        let (n, d) = if shift >= 0 {
            (&num << shift as u64, den.clone())
        } else {
            (num.clone(), &den << shift.unsigned_abs())
        };
        let (quotient, remainder) = n.quot_rem(&d);
        if quotient.significant_bits() == u64::from(prec) {
            break (quotient, remainder, d);
        }
        shift -= 1;
    };
    let inexact = !remainder.is_zero();
    let round_up = match direction {
        RoundingDirection::Nearest => {
            let twice = &remainder + &remainder;
            twice > divisor || (twice == divisor && quotient.quot_rem(&Integer::new(2)).1.is_one())
        }
        RoundingDirection::Up => inexact && !negative,
        RoundingDirection::Down => inexact && negative,
    };
    if round_up {
        quotient += Integer::one();
    }
    let magnitude = if shift >= 0 {
        Rational::new(quotient, Integer::one() << shift as u64)
    } else {
        Rational::from(quotient << shift.unsigned_abs())
    };
    if negative { -magnitude } else { magnitude }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A random integer with a random length in `bits` and a random sign. Runs of
/// equal bits make ties and near-ties likely at every precision.
fn random_integer(state: &mut u64, bits: std::ops::RangeInclusive<u32>) -> Integer {
    let bits = bits.start() + (splitmix(state) % u64::from(bits.end() - bits.start() + 1)) as u32;
    let mut value = Integer::one();
    let mut remaining = bits - 1;
    while remaining > 0 {
        let chunk = remaining.min(64);
        let mut word = splitmix(state);
        match splitmix(state) % 4 {
            0 => word = 0,
            1 => word = u64::MAX,
            _ => {}
        }
        let word = if chunk == 64 {
            word
        } else {
            word >> (64 - chunk)
        };
        value = (value << chunk) + Integer::from(word);
        remaining -= chunk;
    }
    if splitmix(state).is_multiple_of(2) {
        -value
    } else {
        value
    }
}

#[test]
fn integers_convert_with_one_rounding_to_the_precision() {
    use super::RoundingDirection::Nearest;

    for (value, prec, expected) in [
        ((1i128 << 24) + 1, 24, 1i128 << 24),
        ((1 << 24) + 3, 24, (1 << 24) + 4),
        (-((1 << 24) + 3), 24, -((1 << 24) + 4)),
        (i64::MAX as i128, 24, 1 << 63),
        ((1 << 33) + 1, 33, 1 << 33),
        ((1 << 53) + 1, 53, 1 << 53),
        (u64::MAX as i128, 53, 1 << 64),
        (u32::MAX as i128, 8, 1 << 32),
        (-((1 << 20) + (1 << 12) + 1), 9, -((1 << 20) + (1 << 12))),
        (1000001, 10, 1000448),
        ((1 << 64) + (1 << 11) + 1, 53, (1 << 64) + (1 << 12)),
        (i128::MIN, 1, i128::MIN),
        (3, 1, 4),
        (5, 2, 4),
        (7, 2, 8),
        (0, 1, 0),
    ] {
        let expected = Rational::from(expected);
        let mut results = vec![
            Float::with_val(prec, value),
            Float::with_integer(prec, Integer::from(value).to_multi_prec()),
        ];
        if let Ok(value) = i64::try_from(value) {
            results.push(Float::with_val(prec, value));
        }
        if let Ok(value) = u64::try_from(value) {
            results.push(Float::with_val(prec, value));
        }
        if let Ok(value) = usize::try_from(value) {
            results.push(Float::with_val(prec, value));
        }
        if let Ok(value) = i32::try_from(value) {
            results.push(Float::with_val(prec, value));
        }
        if let Ok(value) = u32::try_from(value) {
            results.push(Float::with_val(prec, value));
        }
        for result in results {
            assert_eq!(result.to_rational(), expected, "{value} at {prec} bits");
            assert_eq!(result.prec(), prec);
        }
    }
    assert_eq!(
        Float::with_val(24, (1i64 << 24) + 1),
        Float::with_val(24, 1i64 << 24)
    );
    // Rounding to 64 bits first would make this a tie that rounds to even.
    let x = Float::with_val(53, (1i128 << 64) + (1 << 11) + 1);
    assert_eq!(x.to_f64(), 2f64.powi(64) + 2f64.powi(12));

    let big = (Integer::from(2).pow(200) + Integer::from(2).pow(147)) + Integer::one();
    let x = Float::with_integer(53, big.clone().to_multi_prec());
    assert_eq!(x.to_f64(), 2f64.powi(200) + 2f64.powi(148));
    assert_eq!(
        Rational::from(big).to_f64(),
        2f64.powi(200) + 2f64.powi(148)
    );

    let mut state = 0x1170;
    for _ in 0..4000 {
        let prec = 1 + (splitmix(&mut state) % 130) as u32;
        let value = random_integer(&mut state, 1..=127);
        let expected = round_to_bits_in(&Rational::from(value.clone()), prec, Nearest);
        let fixed = match &value {
            Integer::Single(value) => Float::with_val(prec, *value),
            Integer::Double(value) => Float::with_val(prec, value.get()),
            Integer::Large(_) => unreachable!(),
        };
        assert_eq!(fixed.to_rational(), expected, "{value} at {prec} bits");
    }
    for _ in 0..1000 {
        let prec = 1 + (splitmix(&mut state) % 300) as u32;
        let value = random_integer(&mut state, 1..=500);
        let expected = round_to_bits_in(&Rational::from(value.clone()), prec, Nearest);
        let result = Float::with_integer(prec, value.clone().to_multi_prec());
        assert_eq!(result.to_rational(), expected, "{value} at {prec} bits");
    }
}

#[test]
fn rationals_convert_with_one_rounding_to_the_precision() {
    use super::RoundingDirection::{self, Down, Nearest, Up};

    let third = Rational::from((1, 3));
    for (value, direction, expected) in [
        (third.clone(), Nearest, Rational::from((1, 4))),
        (third.clone(), Down, Rational::from((1, 4))),
        (third.clone(), Up, Rational::from((1, 2))),
        (-third.clone(), Down, Rational::from((-1, 2))),
        (-third.clone(), Up, Rational::from((-1, 4))),
    ] {
        let result = Float::from_rational_round(&value, 1, direction);
        assert_eq!(result.to_rational(), expected, "{value} {direction:?}");
    }
    assert_eq!(
        third.to_multi_prec_float(24).to_f64(),
        f64::from(1f32 / 3f32)
    );
    // The canonical encoding holds exactly the requested bits on every backend.
    let third_20 = Float::from_rational_round(&third, 20, Nearest);
    assert_eq!(third_20.serialize(), [0x01, 0x01, 0xb0, 0xaa, 0xaa]);

    let directions = [Nearest, Up, Down];
    let check = |value: &Rational, prec: u32, direction: RoundingDirection| {
        let result = Float::from_rational_round(value, prec, direction);
        let expected = round_to_bits_in(value, prec, direction);
        assert_eq!(
            result.to_rational(),
            expected,
            "{value} at {prec} bits, {direction:?}"
        );
        assert_eq!(result.prec(), prec);
    };
    for prec in [1, 2, 24, 31, 32, 33, 53, 63, 64, 65, 100, 128, 129] {
        for value in [third.clone(), -third.clone(), Rational::from((2, 7))] {
            for direction in directions {
                check(&value, prec, direction);
            }
        }
    }

    let mut state = 0x4a710;
    for _ in 0..3000 {
        let num = random_integer(&mut state, 1..=200);
        let den = random_integer(&mut state, 1..=200);
        let prec = 1 + (splitmix(&mut state) % 150) as u32;
        let value = Rational::new(num, den);
        for direction in directions {
            check(&value, prec, direction);
        }
        // An odd numerator over a power of two is a tie one bit below its length.
        let num = random_integer(&mut state, 1..=200);
        let num = &num + &num + Integer::new(if num.is_negative() { -1 } else { 1 });
        let tie = Rational::new(
            num.clone(),
            Integer::from(2).pow(splitmix(&mut state) % 300),
        );
        for direction in directions {
            check(&tie, num.significant_bits() as u32 - 1, direction);
        }
    }

    // Far outside the double range, the value is still exact.
    let tiny = Rational::new(Integer::one(), Integer::from(2).pow(100_000));
    assert_eq!(Float::from_rational_round(&tiny, 5, Up).to_rational(), tiny);
    let huge = Rational::new(
        Integer::from(3) * Integer::from(2).pow(100_000),
        Integer::from(7),
    );
    for direction in directions {
        check(&huge, 5, direction);
    }

    // Numerators or denominators beyond 128 bits convert to doubles with one rounding.
    for _ in 0..2000 {
        let num = random_integer(&mut state, 130..=249);
        let den = random_integer(&mut state, 130..=249).abs();
        let value = Rational::new(num, den);
        if !matches!(value.numerator_ref(), Integer::Large(_))
            && !matches!(value.denominator_ref(), Integer::Large(_))
        {
            continue;
        }
        let expected = round_to_bits_in(&value, 53, Nearest);
        assert_eq!(
            Rational::try_from(value.to_f64()).unwrap(),
            expected,
            "{value}"
        );
    }
}

#[test]
fn integer_and_rational_operands_are_converted_exactly() {
    use crate::domains::backend::float::{MultiPrecisionFloatInteger, MultiPrecisionFloatRational};

    use super::RoundingDirection::Nearest;

    // Multiples of 64 bits are whole limbs on every backend and word size,
    // so a single correctly rounded operation is the reference.
    let mut state = 0x0fe7a;
    for prec in [64, 128, 192] {
        for _ in 0..300 {
            let x = random_integer(&mut state, prec..=prec);
            let x = Float::from_rational_round(
                &Rational::new(x, Integer::from(2).pow(splitmix(&mut state) % 200)),
                prec,
                Nearest,
            );
            let exact = x.to_rational();
            let n = random_integer(&mut state, 1..=300);
            let d = random_integer(&mut state, 1..=300).abs();
            let n_rat = Rational::from(n.clone());
            let ratio = Rational::new(n.clone(), d.clone());
            let round = |value: Rational| round_to_bits_in(&value, prec, Nearest);

            let large = n.clone().to_multi_prec();
            let raw = x.to_raw();
            for (result, expected, op) in [
                (
                    raw.clone().add_integer(large.clone()),
                    round(&exact + &n_rat),
                    "+",
                ),
                (
                    raw.clone().mul_integer(large.clone()),
                    round(&exact * &n_rat),
                    "*",
                ),
                (
                    raw.clone().div_integer(large.clone()),
                    round(&exact / &n_rat),
                    "/",
                ),
                (
                    (x.clone() * n.clone()).into_raw(),
                    round(&exact * &n_rat),
                    "* Integer",
                ),
                (
                    (x.clone() / n.clone()).into_raw(),
                    round(&exact / &n_rat),
                    "/ Integer",
                ),
                (
                    (x.clone() * ratio.clone()).into_raw(),
                    round(&exact * &ratio),
                    "* Rational",
                ),
                (
                    (x.clone() / ratio.clone()).into_raw(),
                    round(&exact / &ratio),
                    "/ Rational",
                ),
                (
                    raw.clone()
                        .mul_integer_ratio(n.clone().to_multi_prec(), d.clone().to_multi_prec()),
                    round(&exact * &ratio),
                    "* ratio",
                ),
                (
                    raw.clone()
                        .div_integer_ratio(n.clone().to_multi_prec(), d.clone().to_multi_prec()),
                    round(&exact / &ratio),
                    "/ ratio",
                ),
            ]
            .map(|(result, expected, op)| (Float::from(result), expected, op))
            {
                assert_eq!(
                    result.to_rational(),
                    expected,
                    "{x} {op} {n}/{d} at {prec} bits"
                );
                assert_eq!(result.prec(), prec);
            }

            if let Integer::Single(_) | Integer::Double(_) = n {
                let n = match n {
                    Integer::Single(n) => i128::from(n),
                    Integer::Double(n) => n.get(),
                    Integer::Large(_) => unreachable!(),
                };
                for (result, expected) in [
                    (raw.clone() + n, round(&exact + &n_rat)),
                    (raw.clone() * n, round(&exact * &n_rat)),
                    (raw.clone() / n, round(&exact / &n_rat)),
                ] {
                    assert_eq!(Float::from(result).to_rational(), expected, "{x} op {n}");
                }
                if let Ok(n) = i64::try_from(n) {
                    for (result, expected) in [
                        (raw.clone() + n, round(&exact + &n_rat)),
                        (raw.clone() * n, round(&exact * &n_rat)),
                        (raw.clone() / n, round(&exact / &n_rat)),
                        (n - raw.clone(), round(&n_rat - &exact)),
                        (n / raw.clone(), round(&n_rat / &exact)),
                    ] {
                        assert_eq!(Float::from(result).to_rational(), expected, "{x} op {n}");
                    }
                }
            }

            let y = f64::from_bits(splitmix(&mut state) >> 2) * if prec == 64 { -1. } else { 1. };
            let y_rat = Rational::try_from(y).unwrap();
            for (result, expected) in [
                (raw.clone() + y, round(&exact + &y_rat)),
                (raw.clone() - y, round(&exact - &y_rat)),
                (raw.clone() * y, round(&exact * &y_rat)),
                (raw.clone() / y, round(&exact / &y_rat)),
            ] {
                assert_eq!(Float::from(result).to_rational(), expected, "{x} op {y:e}");
            }
        }
    }
}

#[test]
fn raw_float_compares_exactly_with_primitives() {
    // Each case is the 1-, 8- or 24-bit float `x` next to an integer that
    // rounds to it but is not equal to it.
    for (prec, x, other) in [(1, 4u32, 3u32), (8, 256, 257), (24, 1 << 24, (1 << 24) + 1)] {
        let float = Float::with_val(prec, x).into_raw();
        assert!(float == x && float == x as i32 && float == x as f64);
        assert!(float != other, "{x} == {other}u32 at {prec} bits");
        assert!(float != other as i32, "{x} == {other}i32 at {prec} bits");
        assert!(float != -(x as i32));
        assert!(float != other as f64, "{x} == {other}f64 at {prec} bits");
    }
    let third = Float::with_val(8, 1.0 / 3.0).into_raw();
    assert!(third != 1.0 / 3.0 && third == third.to_f64());
    assert!(Float::with_val(8, f64::INFINITY).into_raw() == f64::INFINITY);
}

mod parse {
    use std::{str::FromStr, time::Duration};

    use super::{Float, Integer, Rational, RealScalar, splitmix};
    use crate::domains::backend::float::{CompleteRound, MultiPrecisionFloat};

    /// `num / den` rounded to nearest, ties to even, to `prec` bits.
    fn round_ratio(num: &Integer, den: &Integer, prec: u32) -> Rational {
        super::round_to_bits_in(
            &Rational::from((num.clone(), den.clone())),
            prec,
            super::super::RoundingDirection::Nearest,
        )
    }

    /// The exact value of `[-]digits * radix^exponent`, correctly rounded.
    fn reference(
        negative: bool,
        digits: &Integer,
        radix: u32,
        exponent: i64,
        prec: u32,
    ) -> Rational {
        if digits.is_zero() {
            return Rational::from(0);
        }
        let power = Integer::from(radix).pow(exponent.unsigned_abs());
        let value = if exponent >= 0 {
            round_ratio(&(digits * &power), &Integer::from(1), prec)
        } else {
            round_ratio(digits, &power, prec)
        };
        if negative { -value } else { value }
    }

    fn check(text: &str, prec: u32, expected: &Rational) {
        let value = Float::parse(text, Some(prec)).unwrap();
        assert_eq!(value.prec(), prec, "{text} at {prec} bits");
        assert_eq!(&value.to_rational(), expected, "{text} at {prec} bits");
    }

    fn random_bits(state: &mut u64, bits: u32) -> Integer {
        let mut value = Integer::from(1);
        for _ in 1..bits {
            value = (value << 1u32) + Integer::from(splitmix(state) & 1);
        }
        value
    }

    #[test]
    fn decimal_rounds_once_to_prec_bits() {
        let pi = "3.14159265358979323846264338327950288419716939937510582097494459";
        let tie = "1.00000000000000011102230246251565404236316680908203125";
        let ratio = |n: &str, d: &str| {
            Rational::from((Integer::from_str(n).unwrap(), Integer::from_str(d).unwrap()))
        };
        for (text, prec, expected) in [
            ("0.1", 24, ratio("13421773", "134217728")),
            ("0.1", 32, ratio("3435973837", "34359738368")),
            ("0.1", 53, ratio("3602879701896397", "36028797018963968")),
            ("16777217", 24, ratio("16777216", "1")),
            ("16777219", 24, ratio("16777220", "1")),
            ("4294967297", 31, ratio("4294967296", "1")),
            ("4294967297", 32, ratio("4294967296", "1")),
            ("1.5", 1, ratio("2", "1")),
            ("2.5", 1, ratio("2", "1")),
            ("3", 1, ratio("4", "1")),
            ("-3", 1, ratio("-4", "1")),
            (tie, 53, ratio("1", "1")),
            (
                &format!("{tie}0000000000001"),
                53,
                ratio("4503599627370497", "4503599627370496"),
            ),
            (
                &format!("{}1249999999999", &tie[..tie.len() - 3]),
                53,
                ratio("1", "1"),
            ),
            (pi, 24, ratio("13176795", "4194304")),
        ] {
            check(text, prec, &expected);
        }

        // The default precision is that of f64.
        assert_eq!(Float::parse("0.1", None).unwrap(), Float::with_val(53, 0.1));
        let zero = Float::parse("-0.000e7", Some(20)).unwrap();
        assert!(zero.as_raw().is_zero() && zero.is_sign_negative());
    }

    #[test]
    fn decimal_near_ties_round_to_nearest_even() {
        let mut state = 0x181;
        for prec in 1..=100u32 {
            for _ in 0..6 {
                // An odd (prec+1)-bit integer times 2^k is a prec-bit midpoint.
                let m = (random_bits(&mut state, prec) << 1u32) + Integer::from(1);
                let k = (splitmix(&mut state) % 161) as i64 - 80;
                // Write midpoint * 10^places, an integer, with `places` decimals.
                let places = (-k).max(0) + (splitmix(&mut state) % 4) as i64;
                let ten = Integer::from(10).pow(places as u64);
                let two = Integer::from(1) << k.unsigned_abs();
                let scaled = if k >= 0 {
                    &m * &two * &ten
                } else {
                    &m * &ten / &two
                };
                for delta in [-1, 0, 1] {
                    let digits = &scaled + &Integer::from(delta);
                    let negative = splitmix(&mut state) & 1 == 1;
                    let expected = reference(negative, &digits, 10, -places, prec);
                    let sign = if negative { "-" } else { "" };
                    let text = digits.to_string();
                    let point = text.len() as i64 - places;
                    let fixed = if point > 0 {
                        format!(
                            "{sign}{}.{}",
                            &text[..point as usize],
                            &text[point as usize..]
                        )
                    } else {
                        format!("{sign}0.{}{text}", "0".repeat(-point as usize))
                    };
                    check(&fixed, prec, &expected);
                    check(&format!("{sign}{text}e-{places}"), prec, &expected);
                }
            }
        }
    }

    #[test]
    fn random_decimals_round_correctly() {
        let mut state = 0xdec;
        for _ in 0..1500 {
            let length = 1 + splitmix(&mut state) % 40;
            let digits: String = (0..length)
                .map(|_| char::from(b'0' + (splitmix(&mut state) % 10) as u8))
                .collect();
            let exponent = (splitmix(&mut state) % 701) as i64 - 350;
            let prec = 1 + (splitmix(&mut state) % 200) as u32;
            let expected = reference(
                false,
                &Integer::from_str(&digits).unwrap(),
                10,
                exponent,
                prec,
            );
            check(&format!("{digits}e{exponent}"), prec, &expected);
        }
    }

    #[test]
    fn radix_parse_rounds_once() {
        let mut state = 0x2816;
        let cases = [
            ("ff.8", 16, 8),
            ("ffffff8", 16, 24),
            (&*"1".repeat(33), 2, 32),
            ("000.0010111001", 2, 8),
            ("-00.0001000", 2, 1),
            ("00.000177", 8, 5),
        ];
        let mut random = Vec::new();
        for _ in 0..600 {
            let radix = [2u32, 8, 16][(splitmix(&mut state) % 3) as usize];
            let length = 1 + (splitmix(&mut state) % 60) as usize;
            let mut digits: String = (0..length)
                .map(|_| {
                    char::from_digit((splitmix(&mut state) % u64::from(radix)) as u32, radix)
                        .unwrap()
                })
                .collect();
            digits.insert((splitmix(&mut state) as usize) % (length + 1), '.');
            if splitmix(&mut state) & 1 == 1 {
                digits.insert(0, '-');
            }
            random.push((digits, radix, 1 + (splitmix(&mut state) % 100) as u32));
        }
        for (text, radix, prec) in cases
            .iter()
            .map(|&(t, r, p)| (t.to_owned(), r, p))
            .chain(random)
        {
            let unsigned = text.trim_start_matches('-');
            let fraction = unsigned.len() - 1 - unsigned.find('.').unwrap_or(unsigned.len() - 1);
            let mantissa = unsigned.replace('.', "");
            let digits = mantissa.chars().fold(Integer::from(0), |n, c| {
                n * Integer::from(radix) + Integer::from(c.to_digit(radix).unwrap())
            });
            let expected = reference(
                text.starts_with('-'),
                &digits,
                radix,
                -(fraction as i64),
                prec,
            );
            let raw = MultiPrecisionFloat::parse_radix(&text, radix as _)
                .unwrap()
                .complete(prec);
            assert_eq!(
                Float::from_raw(raw.clone()).to_rational(),
                expected,
                "{text} in radix {radix} at {prec} bits"
            );
            // Rounding further must see a normalized significand (astro kept
            // leading binary zeros, and set_prec then dropped significant bits).
            let mut lower = Float::from_raw(raw);
            lower.set_prec(prec.div_ceil(2));
            let again = if expected.is_zero() {
                expected
            } else {
                let (n, d) = (expected.numerator().abs(), expected.denominator());
                let again = round_ratio(&n, &d, prec.div_ceil(2));
                if expected.is_negative() {
                    -again
                } else {
                    again
                }
            };
            assert_eq!(
                lower.to_rational(),
                again,
                "{text} in radix {radix}, set_prec"
            );
        }
    }

    #[test]
    fn extreme_exponents_finish() {
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for text in [
                "1e-1000000000",
                "-1e-700000000",
                "1e-200000000",
                "0.00001e-170000000",
                "100000e-200000005",
                "1e1000000000",
                "-1e1000000000",
                "1e-99999999999999999999999",
            ] {
                send.send((text, Float::parse(text, Some(53)).unwrap()))
                    .unwrap();
            }
        });
        for _ in 0..8 {
            let (text, value) = receive
                .recv_timeout(Duration::from_secs(60))
                .expect("parse hangs");
            let negative = text.starts_with('-');
            assert_eq!(value.is_sign_negative(), negative, "{text}");
            match text.trim_start_matches('-') {
                "1e1000000000" => assert!(value.to_f64().is_infinite(), "{text}"),
                "1e-1000000000" | "1e-700000000" | "1e-99999999999999999999999" => {
                    assert!(value.as_raw().is_zero(), "{text}")
                }
                // Representable or not depending on the backend's exponent range.
                _ => assert!(value.is_finite() && value.to_f64() == 0., "{text}"),
            }
        }
    }
}

#[test]
fn complex_rational_arithmetic_with_zero_parts() {
    use crate::domains::{RingOps, rational::Q};

    let mut state = 4;
    let mut part = || {
        let bits = if splitmix(&mut state).is_multiple_of(2) {
            1..=20
        } else {
            1..=200
        };
        match splitmix(&mut state) % 3 {
            0 => Rational::zero(),
            1 => random_integer(&mut state, bits).into(),
            _ => Rational::new(
                random_integer(&mut state, bits.clone()),
                random_integer(&mut state, bits),
            ),
        }
    };
    for _ in 0..2000 {
        let [a, b, c, d] = std::array::from_fn(|_| part());
        let product = Complex::new(&(&a * &c) - &(&b * &d), &(&a * &d) + &(&b * &c));
        let sum = Complex::new(Q.add(a.clone(), c.clone()), Q.add(b.clone(), d.clone()));
        let difference = Complex::new(&a - &c, &b - &d);

        let (x, y) = (Complex::new(a, b), Complex::new(c, d));
        assert_eq!(&x * &y, product, "{x} * {y}");
        assert_eq!(x.clone() * &y, product, "{x} * {y}");
        let mut z = x.clone();
        z *= &y;
        assert_eq!(z, product, "{x} * {y}");
        z.clone_from(&x);
        z += &y;
        assert_eq!(z, sum, "{x} + {y}");
        z.clone_from(&x);
        z -= &y;
        assert_eq!(z, difference, "{x} - {y}");
        assert_eq!(x.clone() + y.clone(), sum, "{x} + {y}");
        z.clone_from(&x);
        z -= y.clone();
        assert_eq!(z, difference, "{x} - {y}");
    }
}

#[test]
fn complex_float_products_keep_signed_zeros_and_non_finite_values() {
    let values = [
        0.,
        -0.,
        1.5,
        -2.,
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    // The sign and payload of a NaN are not specified.
    let bits = |x: f64| if x.is_nan() { f64::NAN } else { x }.to_bits();
    let float = |x: f64| Float::with_val(128, x);
    for a in values {
        for b in values {
            for c in values {
                for d in values {
                    let z = Complex::new(a, b) * Complex::new(c, d);
                    let expected = [a * c - b * d, a * d + b * c];
                    assert_eq!(
                        [z.re, z.im].map(bits),
                        expected.map(bits),
                        "({a}+{b}i) * ({c}+{d}i)"
                    );

                    let z = Complex::new(float(a), float(b)) * Complex::new(float(c), float(d));
                    let expected = [
                        float(a) * float(c) - float(b) * float(d),
                        float(a) * float(d) + float(b) * float(c),
                    ];
                    assert_eq!(
                        [z.re, z.im].map(|x| bits(x.to_f64())),
                        expected.map(|x| bits(x.to_f64())),
                        "({a}+{b}i) * ({c}+{d}i)"
                    );
                }
            }
        }
    }
}

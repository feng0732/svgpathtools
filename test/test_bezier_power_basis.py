"""Tests for the Bezier control-point (Bernstein) <-> power-basis conversion.

The conversion under test lives in :mod:`svgpathtools.bezier`
(``bezier2polynomial`` / ``polynomial2bezier``) and is reached through the
public curve entries ``Line.poly``, ``QuadraticBezier.poly`` and
``CubicBezier.poly``, as well as the module-level ``poly2bez`` / ``bez2poly``
factory functions.

Correctness is anchored to the Bezier definition

    B(t) = sum_{k=0}^{n} C(n, k) * (1 - t)**(n-k) * t**k * P_k

using two independent sources of expected values:

1. Fixed hand-picked curves whose power coefficients and inverse control
   points are expanded/derived by hand from the definition and written as
   literal expected values.
2. A small Bernstein evaluator and differentiated Bernstein evaluator written
   directly from the formula above (they do not call the functions under
   test).

The two opposite conversions are therefore used only as one cross-check among
many; a test whose sole assertion was
``poly2bez(bez2poly(bp)).bpoints() == bp`` would not satisfy the intent.

The suite additionally pins the numpy coefficient ordering (highest degree
first, the order consumed by ``numpy.poly1d``) against the
``numpy_ordering=False`` ascending power order, verifies that curve position
and endpoint tangents are invariant under the representation switch, checks
that supported conversions keep producing equivalent SVG curves, and confirms
that unsupported coefficient/point counts keep raising the established
``AssertionError``.

Runs under both ``python -m unittest discover test`` and ``pytest``.
"""
from __future__ import division, absolute_import, print_function

import os
import random
import re
import tempfile
import unittest
from math import comb

import numpy as np

from svgpathtools import (
    CubicBezier,
    Line,
    QuadraticBezier,
    Path,
    bezier_point,
    bezier2polynomial,
    bpoints2bezier,
    parse_path,
    poly2bez,
    polynomial2bezier,
    paths2Drawing,
    svgstr2paths,
)
# ``bez2poly`` is a public conversion helper in ``svgpathtools.path`` but is
# not re-exported by the package ``__init__`` (the segment ``.poly()`` method
# is the documented public inverse entry).
from svgpathtools.path import bez2poly


# A dense-but-cheap parameter grid covering both endpoints and the symmetric
# interior parameters at which coefficient ordering / sign mistakes surface.
T_GRID = (0.0, 0.125, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 0.875, 1.0)

_TOKEN_SPLIT = re.compile(r"[,\s]+")


# ---------------------------------------------------------------------------
# Independent oracles, written straight from the Bezier / power definitions.
# They intentionally do not call the conversion functions under test.
# ---------------------------------------------------------------------------

def bernstein_point(bpoints, t):
    """Reference Bezier evaluation as a direct Bernstein-basis sum."""
    n = len(bpoints) - 1
    return sum(
        comb(n, k) * (1.0 - t) ** (n - k) * t ** k * bpoints[k]
        for k in range(n + 1)
    )


def bernstein_derivative(bpoints, t):
    """Reference first derivative via the differentiated Bernstein formula.

    B'(t) = n * sum_{k=0}^{n-1} C(n-1, k) (1-t)**(n-1-k) t**k
            * (P_{k+1} - P_k)
    """
    n = len(bpoints) - 1
    if n == 0:
        return 0j
    return n * sum(
        comb(n - 1, k) * (1.0 - t) ** (n - 1 - k) * t ** k
        * (bpoints[k + 1] - bpoints[k])
        for k in range(n)
    )


def power_eval_descending(coeffs, t):
    """Evaluate power coefficients in numpy order (degree n coefficient first)."""
    degree = len(coeffs) - 1
    return sum(complex(c) * t ** (degree - k) for k, c in enumerate(coeffs))


def power_eval_ascending(coeffs, t):
    """Evaluate ascending power coefficients c0 + c1*t + c2*t**2 + ... ."""
    return sum(complex(c) * t ** k for k, c in enumerate(coeffs))


def power_derivative_descending(coeffs, t):
    """Derivative of a polynomial stored in numpy (highest-degree-first) order."""
    degree = len(coeffs) - 1
    return sum(
        (degree - k) * complex(coeffs[k]) * t ** (degree - k - 1)
        for k in range(degree)
    )


def assert_complex_close(testcase, actual, expected, tol=1e-10, msg=None):
    """Assert two complex numbers (or numpy complex scalars) are within tol."""
    actual = complex(actual)
    expected = complex(expected)
    diff = abs(actual - expected)
    if msg is None:
        msg = "expected %r ~= %r (|diff|=%g > tol=%g)" % (
            actual, expected, diff, tol)
    testcase.assertLessEqual(diff, tol, msg=msg)


def assert_d_tokens_close(testcase, d_actual, d_expected, atol=1e-10):
    """Compare SVG d-strings token by token.

    Command letters must match exactly; numeric tokens are compared with
    ``np.isclose`` so platform float formatting / round-trip noise is tolerated
    while coefficient ordering and command structure stay pinned.
    """
    actual_tokens = [tok for tok in _TOKEN_SPLIT.split(d_actual.strip()) if tok]
    expected_tokens = [tok for tok in _TOKEN_SPLIT.split(d_expected.strip())
                       if tok]
    testcase.assertEqual(
        len(actual_tokens), len(expected_tokens),
        msg="d-string token count mismatch:\n  actual:   %r\n  expected: %r"
            % (d_actual, d_expected),
    )
    for i, (got, want) in enumerate(zip(actual_tokens, expected_tokens)):
        if got.isalpha() or want.isalpha():
            testcase.assertEqual(
                got, want,
                msg="d-string command token %d mismatch: %r != %r\n  %s\n  %s"
                    % (i, got, want, d_actual, d_expected),
            )
        else:
            testcase.assertTrue(
                np.isclose(float(got), float(want), rtol=0.0, atol=atol),
                msg="d-string numeric token %d mismatch: %r != %r\n  %s\n  %s"
                    % (i, got, want, d_actual, d_expected),
            )


# ---------------------------------------------------------------------------
# Hand-picked fixtures with expectations derived from the Bezier definition.
# The power coefficients below were expanded by hand from the Bernstein sum;
# they are literals in this test, not output of the code under test.
# ---------------------------------------------------------------------------

# Cubic control points P0=1+2j, P1=4-j, P2=6+3j, P3=9.
# Expanding
#   B(t) = (1-t)^3 P0 + 3(1-t)^2 t P1 + 3(1-t) t^2 P2 + t^3 P3
# gives B(t) = A t^3 + B t^2 + C t + D with numpy ordering (A, B, C, D):
#   A = -P0 + 3 P1 - 3 P2 + P3 = 2 - 14j
#   B =  3 (P0 - 2 P1 + P2)     = -3 + 21j
#   C =  3 (P1 - P0)            = 9 - 9j
#   D =  P0                     = 1 + 2j
CUBIC_BP = (1 + 2j, 4 - 1j, 6 + 3j, 9 + 0j)
CUBIC_COEFFS_NP = (2 - 14j, -3 + 21j, 9 - 9j, 1 + 2j)
CUBIC_D = "M 1.0,2.0 C 4.0,-1.0 6.0,3.0 9.0,0.0"

# Quadratic Q0=0, Q1=2+3j, Q2=5-j:
#   A = Q0 - 2 Q1 + Q2 = 1 - 7j
#   B = 2 (Q1 - Q0)     = 4 + 6j
#   C = Q0              = 0
QUAD_BP = (0 + 0j, 2 + 3j, 5 - 1j)
QUAD_COEFFS_NP = (1 - 7j, 4 + 6j, 0 + 0j)
QUAD_D = "M 0.0,0.0 Q 2.0,3.0 5.0,-1.0"

# Linear L0=-2+j, L1=3+4j -> numpy coefficients (L1-L0, L0) = (5+3j, -2+j).
LINE_BP = (-2 + 1j, 3 + 4j)
LINE_COEFFS_NP = (5 + 3j, -2 + 1j)
LINE_D = "M -2.0,1.0 L 3.0,4.0"

HAND_FIXTURES = (
    {"name": "line", "degree": 1, "cls": Line,
     "bp": LINE_BP, "coeffs_np": LINE_COEFFS_NP, "d": LINE_D},
    {"name": "quadratic", "degree": 2, "cls": QuadraticBezier,
     "bp": QUAD_BP, "coeffs_np": QUAD_COEFFS_NP, "d": QUAD_D},
    {"name": "cubic", "degree": 3, "cls": CubicBezier,
     "bp": CUBIC_BP, "coeffs_np": CUBIC_COEFFS_NP, "d": CUBIC_D},
)

# A power polynomial chosen directly: P(t) = t^3 - 6 t^2 + 11 t - 6,
# stored in numpy order (a3, a2, a1, a0).  The Bernstein endpoint and
# derivative identities derive its control points independently:
#   P0 = P(0) = a0 = -6
#   P3 = P(1) = a3 + a2 + a1 + a0 = 0
#   P1 = P0 + P'(0)/3 = P0 + a1/3 = -7/3
#   a2 = 3 (P0 - 2 P1 + P2)  ->  P2 = P0 + (a2 + 2 a1)/3 = -2/3
POLY_CUBIC_COEFFS_NP = (1.0, -6.0, 11.0, -6.0)
POLY_CUBIC_BP_EXPECTED = (-6.0 + 0j, -7.0 / 3.0 + 0j,
                         -2.0 / 3.0 + 0j, 0.0 + 0j)

# Degree-4 forward-only fixture: only P1 = 1 is nonzero, hence
#   B(t) = C(4,1) t (1-t)^3 = 4t - 12 t^2 + 12 t^3 - 4 t^4
# i.e. numpy-order coefficients (-4, 12, -12, 4, 0).
QUARTIC_BP = (0j, 1 + 0j, 0j, 0j, 0j)
QUARTIC_COEFFS_NP_EXPECTED = (-4 + 0j, 12 + 0j, -12 + 0j,
                              4 + 0j, 0j)

# Degree elevation of the quadratic fixture into a cubic using the standard
# quadratic->cubic elevation formulas:
#   E0 = Q0
#   E1 = (Q0 + 2 Q1) / 3
#   E2 = (2 Q1 + Q2) / 3
#   E3 = Q2
ELEVATED_CUBIC_BP = (
    QUAD_BP[0],
    (QUAD_BP[0] + 2 * QUAD_BP[1]) / 3.0,
    (2 * QUAD_BP[1] + QUAD_BP[2]) / 3.0,
    QUAD_BP[2],
)
ELEVATED_CUBIC_BP_EXPECTED = (
    0j,
    4.0 / 3.0 + 2.0j,
    3.0 + (5.0 / 3.0) * 1j,
    5.0 - 1.0j,
)

SVG_FILENAME = os.path.join(
    tempfile.gettempdir(), "test_bezier_power_basis_roundtrip.svg")


class TestForwardConversionMatchesHandDerivedExpansion(unittest.TestCase):
    """``bezier2polynomial`` and the segment ``.poly()`` entries must return
    the coefficients obtained by expanding the Bernstein definition."""

    def test_coefficients_match_independent_expansion(self):
        for fx in HAND_FIXTURES:
            with self.subTest(curve=fx["name"]):
                bp = fx["bp"]
                expected = fx["coeffs_np"]

                got = bezier2polynomial(bp)
                self.assertEqual(len(got), len(expected))
                for g, e in zip(got, expected):
                    assert_complex_close(self, g, e, tol=1e-12)

                seg = fx["cls"](*bp)
                got_method = seg.poly(return_coeffs=True)
                self.assertEqual(len(got_method), len(expected))
                for g, e in zip(got_method, expected):
                    assert_complex_close(self, g, e, tol=1e-12)

                # The public bez2poly entry accepts both a curve segment and
                # a raw tuple of control points.
                for converted in (bez2poly(seg), bez2poly(bp)):
                    for g, e in zip(converted, expected):
                        assert_complex_close(self, g, e, tol=1e-12)

    def test_ascending_option_is_reversed_power_order(self):
        for fx in HAND_FIXTURES:
            with self.subTest(curve=fx["name"]):
                ascending = bezier2polynomial(fx["bp"], numpy_ordering=False)
                expected_ascending = tuple(reversed(fx["coeffs_np"]))
                self.assertEqual(len(ascending), len(expected_ascending))
                for g, e in zip(ascending, expected_ascending):
                    assert_complex_close(self, g, e, tol=1e-12)

                # The ascending tuple must evaluate under the ascending
                # convention c0 + c1 t + ... and reproduce the Bernstein curve.
                for t in T_GRID:
                    assert_complex_close(
                        self, power_eval_ascending(ascending, t),
                        bernstein_point(fx["bp"], t), tol=1e-12,
                        msg="ascending evaluation mismatch at t=%r (%s)"
                            % (t, fx["name"]),
                    )

    def test_default_order_is_the_numpy_poly1d_evaluation_order(self):
        for fx in HAND_FIXTURES:
            with self.subTest(curve=fx["name"]):
                coeffs = fx["coeffs_np"]
                poly = np.poly1d(coeffs)
                returned_poly = bezier2polynomial(
                    fx["bp"], return_poly1d=True)
                self.assertIsInstance(returned_poly, np.poly1d)
                for g, e in zip(returned_poly.coeffs, coeffs):
                    assert_complex_close(self, g, e, tol=1e-12)

                seg = fx["cls"](*fx["bp"])
                for t in T_GRID:
                    oracle = bernstein_point(fx["bp"], t)
                    assert_complex_close(self, poly(t), oracle, tol=1e-12)
                    assert_complex_close(
                        self, power_eval_descending(coeffs, t),
                        oracle, tol=1e-12)
                    assert_complex_close(
                        self, seg.poly()(t), oracle, tol=1e-12)

    def test_ordering_options_are_not_interchangeable(self):
        """Pin the ordering convention against the actual evaluators.

        ``numpy_ordering=True`` is highest-degree-first and is what
        ``numpy.poly1d`` consumes; ``numpy_ordering=False`` is ascending.
        Feeding the ascending tuple to ``np.poly1d`` must evaluate a different
        curve -- otherwise the ordering flag would not mean what it says.
        """
        ascending = bezier2polynomial(CUBIC_BP, numpy_ordering=False)
        misused = np.poly1d(ascending)
        self.assertGreater(
            abs(misused(0.5) - bernstein_point(CUBIC_BP, 0.5)), 1.0,
            msg="ascending coefficients were interpreted as numpy order; "
                "the coefficient-ordering convention is not pinned",
        )
        assert_complex_close(
            self, np.poly1d(CUBIC_COEFFS_NP)(0.5),
            bernstein_point(CUBIC_BP, 0.5), tol=1e-12)
        assert_complex_close(
            self, power_eval_ascending(ascending, 0.5),
            bernstein_point(CUBIC_BP, 0.5), tol=1e-12)

    def test_generic_high_degree_expansion_is_independently_derived(self):
        # The generic degree-n forward branch must match the hand expansion
        # of the quartic fixture 4 t (1 - t)^3.
        got = bezier2polynomial(QUARTIC_BP)
        for g, e in zip(got, QUARTIC_COEFFS_NP_EXPECTED):
            assert_complex_close(self, g, e, tol=1e-12)

        ascending = bezier2polynomial(QUARTIC_BP, numpy_ordering=False)
        for t in T_GRID:
            oracle = bernstein_point(QUARTIC_BP, t)
            assert_complex_close(self, np.poly1d(got)(t), oracle, tol=1e-10)
            assert_complex_close(
                self, power_eval_ascending(ascending, t), oracle, tol=1e-10)
            # The public Bernstein evaluator must use the same basis ordering.
            assert_complex_close(
                self, bezier_point(QUARTIC_BP, t), oracle, tol=1e-12)


class TestInverseConversionAgainstIndependentDerivation(unittest.TestCase):
    """``polynomial2bezier`` / ``poly2bez`` must produce control points whose
    Bernstein curve is the input power polynomial."""

    def test_cubic_power_coefficients_yield_hand_derived_points(self):
        sources = (
            CUBIC_COEFFS_NP,
            list(CUBIC_COEFFS_NP),
            np.poly1d(CUBIC_COEFFS_NP),
            np.array(CUBIC_COEFFS_NP),
        )
        for source in sources:
            with self.subTest(source_type=type(source).__name__):
                bpoints = polynomial2bezier(source)
                self.assertEqual(len(bpoints), 4)
                for got, expected in zip(bpoints, CUBIC_BP):
                    assert_complex_close(self, got, expected, tol=1e-12)

    def test_quadratic_and_linear_power_coefficients(self):
        for coeffs, expected_bp in (
            (QUAD_COEFFS_NP, QUAD_BP),
            (LINE_COEFFS_NP, LINE_BP),
        ):
            with self.subTest(degree=len(coeffs) - 1):
                bpoints = polynomial2bezier(coeffs)
                for got, expected in zip(bpoints, expected_bp):
                    assert_complex_close(self, got, expected, tol=1e-12)

    def test_polynomial_chosen_directly_derives_fractional_points(self):
        bpoints = polynomial2bezier(POLY_CUBIC_COEFFS_NP)
        for got, expected in zip(bpoints, POLY_CUBIC_BP_EXPECTED):
            assert_complex_close(self, got, expected, tol=1e-12)

        seg = poly2bez(POLY_CUBIC_COEFFS_NP)
        self.assertIsInstance(seg, CubicBezier)
        self.assertIsInstance(
            poly2bez(np.poly1d(POLY_CUBIC_COEFFS_NP)), CubicBezier)
        returned_bpoints = poly2bez(
            POLY_CUBIC_COEFFS_NP, return_bpoints=True)
        for got, expected in zip(returned_bpoints, POLY_CUBIC_BP_EXPECTED):
            assert_complex_close(self, got, expected, tol=1e-12)

        # Geometry is checked against the power polynomial itself and against
        # the independent Bernstein oracle for the returned control points.
        for t in T_GRID:
            assert_complex_close(
                self, seg.point(t),
                power_eval_descending(POLY_CUBIC_COEFFS_NP, t), tol=1e-12)
            assert_complex_close(
                self, seg.point(t), bernstein_point(bpoints, t), tol=1e-10)

    def test_poly2bez_selects_the_public_curve_class_by_degree(self):
        self.assertIsInstance(poly2bez(LINE_COEFFS_NP), Line)
        self.assertIsInstance(poly2bez(QUAD_COEFFS_NP), QuadraticBezier)
        self.assertIsInstance(poly2bez(CUBIC_COEFFS_NP), CubicBezier)


class TestGeometryAndTangentsInvariantAcrossRepresentation(unittest.TestCase):
    """Position and endpoint tangents must not change when the same curve is
    switched between control-point and power-basis representations."""

    def test_hand_curves_position_and_endpoint_tangents(self):
        for fx in HAND_FIXTURES:
            with self.subTest(curve=fx["name"]):
                bp = fx["bp"]
                n = fx["degree"]
                seg = fx["cls"](*bp)

                # Control points -> power coefficients -> public curve entry.
                coeffs = seg.poly(return_coeffs=True)
                recon = poly2bez(coeffs)
                self.assertIsInstance(recon, fx["cls"])

                for t in T_GRID:
                    oracle = bernstein_point(bp, t)
                    assert_complex_close(
                        self, seg.point(t), oracle, tol=1e-12,
                        msg="original point mismatch at t=%r" % t)
                    assert_complex_close(
                        self, recon.point(t), oracle, tol=1e-10,
                        msg="reconstructed point mismatch at t=%r" % t)

                # Endpoint positions are exactly the curve's end controls.
                assert_complex_close(self, recon.start, bp[0], tol=1e-12)
                assert_complex_close(self, recon.end, bp[n], tol=1e-12)

                # Endpoint tangent vectors derived independently from the
                # Bernstein definition: B'(0) = n (P1 - P0) and
                # B'(1) = n (Pn - P_{n-1}).
                d0_expected = n * (bp[1] - bp[0])
                d1_expected = n * (bp[n] - bp[n - 1])
                assert_complex_close(
                    self, seg.derivative(0.0), d0_expected, tol=1e-12)
                assert_complex_close(
                    self, seg.derivative(1.0), d1_expected, tol=1e-12)
                assert_complex_close(
                    self, recon.derivative(0.0), d0_expected, tol=1e-10)
                assert_complex_close(
                    self, recon.derivative(1.0), d1_expected, tol=1e-10)
                # The power-basis derivative entry agrees with the same vector.
                assert_complex_close(
                    self, seg.poly().deriv()(0.0), d0_expected, tol=1e-10)
                assert_complex_close(
                    self, seg.poly().deriv()(1.0), d1_expected, tol=1e-10)

                # First derivative at every grid point vs the differentiated
                # Bernstein formula.
                for t in T_GRID:
                    d_oracle = bernstein_derivative(bp, t)
                    assert_complex_close(
                        self, seg.derivative(t), d_oracle, tol=1e-12)
                    assert_complex_close(
                        self, recon.derivative(t), d_oracle, tol=1e-10)

                # Unit endpoint tangents are representation-independent too.
                u0 = (bp[1] - bp[0]) / abs(bp[1] - bp[0])
                u1 = (bp[n] - bp[n - 1]) / abs(bp[n] - bp[n - 1])
                assert_complex_close(
                    self, seg.unit_tangent(0.0), u0, tol=1e-9)
                assert_complex_close(
                    self, seg.unit_tangent(1.0), u1, tol=1e-9)
                assert_complex_close(
                    self, recon.unit_tangent(0.0), u0, tol=1e-9)
                assert_complex_close(
                    self, recon.unit_tangent(1.0), u1, tol=1e-9)

                # The alternate public route bez2poly(return_poly1d=True)
                # followed by poly2bez preserves geometry as well.
                via_poly1d = poly2bez(bez2poly(seg, return_poly1d=True))
                for t in T_GRID:
                    assert_complex_close(
                        self, via_poly1d.point(t),
                        bernstein_point(bp, t), tol=1e-10)

    def test_random_control_point_curves(self):
        rng = random.Random(380)
        for degree in (1, 2, 3):
            for case in range(8):
                bp = tuple(
                    complex(rng.uniform(-9.0, 9.0),
                            rng.uniform(-9.0, 9.0))
                    for _ in range(degree + 1)
                )
                seg = bpoints2bezier(bp)
                coeffs = bezier2polynomial(bp)
                recon = poly2bez(coeffs)
                self.assertIsInstance(recon, type(seg))

                for t in T_GRID:
                    oracle = bernstein_point(bp, t)
                    assert_complex_close(
                        self, recon.point(t), oracle, tol=1e-8,
                        msg="random bp=%r degree=%d t=%r" % (bp, degree, t))
                    assert_complex_close(
                        self, np.poly1d(coeffs)(t), oracle, tol=1e-8)

                assert_complex_close(
                    self, recon.derivative(0.0),
                    degree * (bp[1] - bp[0]), tol=1e-7)
                assert_complex_close(
                    self, recon.derivative(1.0),
                    degree * (bp[degree] - bp[degree - 1]), tol=1e-7)

    def test_random_power_polynomials(self):
        rng = random.Random(2718)
        for degree in (1, 2, 3):
            for _ in range(8):
                coeffs = tuple(
                    complex(rng.uniform(-5.0, 5.0),
                            rng.uniform(-5.0, 5.0))
                    for _ in range(degree + 1)
                )
                seg = poly2bez(coeffs)
                self.assertEqual(len(seg.bpoints()), degree + 1)

                for t in T_GRID:
                    assert_complex_close(
                        self, seg.point(t),
                        power_eval_descending(coeffs, t), tol=1e-8,
                        msg="random coeffs=%r t=%r" % (coeffs, t))
                    assert_complex_close(
                        self, seg.point(t),
                        bernstein_point(seg.bpoints(), t), tol=1e-8)

                assert_complex_close(
                    self, seg.derivative(0.0),
                    power_derivative_descending(coeffs, 0.0), tol=1e-7)
                assert_complex_close(
                    self, seg.derivative(1.0),
                    power_derivative_descending(coeffs, 1.0), tol=1e-7)


class TestEquivalentSvgCurves(unittest.TestCase):
    """Supported conversions must keep producing equivalent SVG curves via the
    public d-string / SVG writer / SVG reader entries."""

    def test_known_d_strings_pin_control_point_order(self):
        for fx in HAND_FIXTURES:
            with self.subTest(curve=fx["name"]):
                seg = fx["cls"](*fx["bp"])
                assert_d_tokens_close(self, Path(seg).d(), fx["d"], atol=1e-12)

                parsed = parse_path(fx["d"])
                self.assertEqual(len(parsed), 1)
                self.assertIsInstance(parsed[0], fx["cls"])
                for got, expected in zip(parsed[0].bpoints(), fx["bp"]):
                    assert_complex_close(self, got, expected, tol=1e-10)

    def test_converted_curve_generates_equivalent_svg(self):
        for fx in HAND_FIXTURES:
            with self.subTest(curve=fx["name"]):
                bp = fx["bp"]
                seg = fx["cls"](*bp)
                recon = poly2bez(seg.poly(return_coeffs=True))

                d_before = Path(seg).d()
                d_after = Path(recon).d()
                assert_d_tokens_close(self, d_after, d_before)

                parsed_before = parse_path(d_before)
                parsed_after = parse_path(d_after)
                self.assertEqual(len(parsed_after), 1)
                self.assertIsInstance(
                    parsed_after[0], type(parsed_before[0]))
                for t in T_GRID:
                    assert_complex_close(
                        self, parsed_after[0].point(t),
                        bernstein_point(bp, t), tol=1e-9)

                # End-to-end through the public SVG writer (no file is saved
                # because paths2Drawing=True) and the SVG string reader.
                drawing = paths2Drawing(
                    paths=[Path(recon)], filename=SVG_FILENAME)
                svg_xml = drawing.tostring()
                paths, _attributes = svgstr2paths(svg_xml)
                self.assertEqual(len(paths), 1)
                roundtripped = paths[0][0]
                for t in T_GRID:
                    assert_complex_close(
                        self, roundtripped.point(t),
                        bernstein_point(bp, t), tol=1e-9,
                        msg="SVG writer/reader round-trip at t=%r (%s)"
                            % (t, fx["name"]))

    def test_hand_built_svg_document_roundtrip(self):
        for fx in HAND_FIXTURES:
            with self.subTest(curve=fx["name"]):
                svg = (
                    '<svg xmlns="http://www.w3.org/2000/svg">'
                    '<path d="%s"/></svg>' % fx["d"]
                )
                paths, _attributes = svgstr2paths(svg)
                self.assertEqual(len(paths), 1)
                for t in T_GRID:
                    assert_complex_close(
                        self, paths[0][0].point(t),
                        bernstein_point(fx["bp"], t), tol=1e-10)


class TestDegreeFollowsActualGeometry(unittest.TestCase):
    """Nominal coefficient count vs. geometric degree must not change the
    curve: a degree-elevated quadratic and a fully degenerate cubic are still
    converted and exported as the same geometry."""

    def test_degree_elevated_quadratic_remains_the_same_curve(self):
        q0, q1, q2 = QUAD_BP
        for got, expected in zip(ELEVATED_CUBIC_BP,
                                 ELEVATED_CUBIC_BP_EXPECTED):
            assert_complex_close(self, got, expected, tol=1e-15)

        elevated = CubicBezier(*ELEVATED_CUBIC_BP)
        elevated_coeffs = elevated.poly(return_coeffs=True)
        # The cubic leading power coefficient vanishes (only round-off): the
        # four-control-point representation is geometrically a quadratic.
        self.assertLess(abs(complex(elevated_coeffs[0])), 1e-12)

        quadratic = QuadraticBezier(q0, q1, q2)
        for t in T_GRID:
            oracle = bernstein_point(QUAD_BP, t)
            assert_complex_close(self, elevated.point(t), oracle, tol=1e-12)
            assert_complex_close(self, quadratic.point(t), oracle, tol=1e-12)

        # Endpoint tangents are the quadratic Bernstein tangents.
        assert_complex_close(
            self, elevated.derivative(0.0), 2 * (q1 - q0), tol=1e-12)
        assert_complex_close(
            self, elevated.derivative(1.0), 2 * (q2 - q1), tol=1e-12)

        # Converting the length-4 power tuple back uses the supported cubic
        # entry and yields an equivalent SVG curve.
        recon = poly2bez(elevated_coeffs)
        self.assertIsInstance(recon, CubicBezier)
        for t in T_GRID:
            assert_complex_close(
                self, recon.point(t),
                bernstein_point(QUAD_BP, t), tol=1e-10)
        assert_d_tokens_close(
            self, Path(recon).d(), Path(elevated).d())
        parsed = parse_path(Path(recon).d())[0]
        for t in T_GRID:
            assert_complex_close(
                self, parsed.point(t),
                bernstein_point(QUAD_BP, t), tol=1e-10)

        # The genuine quadratic power tuple builds a QuadraticBezier that is
        # geometrically identical to the elevated cubic and exports an
        # equivalent Q-command SVG curve.
        q_recon = poly2bez(QUAD_COEFFS_NP)
        self.assertIsInstance(q_recon, QuadraticBezier)
        q_svg = parse_path(Path(q_recon).d())[0]
        for t in T_GRID:
            assert_complex_close(
                self, q_svg.point(t), elevated.point(t), tol=1e-10)

    def test_fully_degenerate_cubic_converts_and_generates_svg(self):
        point = 7 + 2j
        degenerate = CubicBezier(point, point, point, point)
        coeffs = degenerate.poly(return_coeffs=True)
        for got in coeffs[:3]:
            assert_complex_close(self, got, 0j, tol=1e-12)
        assert_complex_close(self, coeffs[3], point, tol=1e-12)

        recon = poly2bez(coeffs)
        self.assertIsInstance(recon, CubicBezier)
        for t in T_GRID:
            assert_complex_close(self, recon.point(t), point, tol=1e-12)
        assert_complex_close(self, recon.derivative(0.0), 0j, tol=1e-12)
        assert_complex_close(self, recon.derivative(1.0), 0j, tol=1e-12)

        d = Path(recon).d()
        assert_d_tokens_close(
            self, d, "M 7.0,2.0 C 7.0,2.0 7.0,2.0 7.0,2.0", atol=1e-12)
        parsed = parse_path(d)[0]
        for t in T_GRID:
            assert_complex_close(self, parsed.point(t), point, tol=1e-12)


class TestUnsupportedInputsKeepErrorConvention(unittest.TestCase):
    """Unsupported degrees must keep raising the existing AssertionError."""

    def test_inverse_rejects_constant_and_quartic_coefficients(self):
        with self.assertRaises(AssertionError) as ctx:
            polynomial2bezier((3 + 2j,))
        self.assertIn(
            "only implemented for linear, quadratic, and cubic",
            str(ctx.exception),
        )

        bad_inputs = (
            (3 + 2j,),          # single constant coefficient -> degree 0
            (1, 2, 3, 4, 5),    # five coefficients -> quartic
            (),                 # empty coefficient sequence
            np.poly1d([1, 2, 3, 4, 5]),  # quartic poly1d
        )
        for bad in bad_inputs:
            with self.subTest(input=repr(bad)):
                with self.assertRaises(AssertionError):
                    polynomial2bezier(bad)
                with self.assertRaises(AssertionError):
                    poly2bez(bad)

    def test_bpoints_factory_rejects_unsupported_point_counts(self):
        with self.assertRaises(AssertionError):
            bpoints2bezier((1j,))                       # degree 0
        with self.assertRaises(AssertionError):
            bpoints2bezier((0j, 1j, 2j, 3j, 4j))         # degree 4

    def test_forward_direction_supports_degree_beyond_three(self):
        # Intentional asymmetry: Bernstein control points -> power coefficients
        # is implemented for arbitrary degree, whereas the inverse public curve
        # factory only supports linear / quadratic / cubic.
        coeffs = bezier2polynomial(QUARTIC_BP)
        self.assertEqual(len(coeffs), 5)
        with self.assertRaises(AssertionError):
            polynomial2bezier(coeffs)


if __name__ == "__main__":
    unittest.main()

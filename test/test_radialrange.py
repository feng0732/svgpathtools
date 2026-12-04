"""Unit tests for radial-extremum (nearest / farthest point) queries.

Motivation
----------
Snapping and selection tools need the points of a contour that are *closest
to* and *farthest from* a query point.  A point that merely lies on the
curve is not an answer: the extremum must be the **global** one over the
whole contour.  These tests therefore do not accept "some point on the
curve" -- they verify that the reported distance is the global minimum /
maximum over the parametric domain and that the reported location is the
point that realizes it.

Mathematical definition
-----------------------
For a parametric segment ``p: [0, 1] -> C`` and a query point ``z`` the
signed-free distance function is

    d(t) = |p(t) - z|,   r^2(t) = |p(t) - z|^2 = Re(p(t)-z)^2 + Im(p(t)-z)^2.

``r^2`` is a real polynomial in ``t``, so the interior extrema of ``d`` can
only occur where ``(r^2)'(t) = 0``, and the endpoints ``t = 0`` and
``t = 1``
must also be considered.  The global minimum/maximum is the smallest/largest
``d`` over the union of these candidates.  This is exactly the reference
computation used below (``_reference_segment_extrema``): the power-basis
coefficients are expanded by hand from the Bernstein form
``B(t) = sum_k C(n, k) (1-t)^(n-k) t^k P_k``, the derivative roots are
found with ``numpy``, and distances are evaluated with an independent
De Casteljau evaluator built from the control points.  Dense sampling
provides a second, independent global-optimality bound.

Interface conventions being pinned
----------------------------------
* Segment methods (``Line``/``QuadraticBezier``/``CubicBezier.radialrange``)
  return ``((d_min, t_min), (d_max, t_max))``.
* ``Path.radialrange`` returns the same pair with the owning segment index
  appended to every tuple: ``((d_min, t_min, idx_min), (d_max, t_max, idx_max))``.
* ``closest_point_in_path`` / ``farthest_point_in_path`` are the documented
  public wrappers for the two entries of ``Path.radialrange``.
* Only *one* extremal location is returned when several locations share the
  same distance; the docstring explicitly warns that multiple such extrema
  can exist.  Tests must therefore accept **any** location that realizes
  the extremal distance and must not treat one legal tie as the unique
  answer.
* ``return_all_global_extrema=True`` is the entry point for requesting every
  tied extremum.  Its currently declared support boundary is
  ``NotImplementedError`` (it advertises the parameter but does not yet
  implement it); the tests pin that boundary rather than inventing an
  unspecified return shape.
* ``Arc.radialrange`` is documented in the code base as not yet implemented
  (it raises a dedicated "not yet implemented for Arc objects" exception);
  that, too, is pinned as the current support boundary.

Runs under both ``python -m unittest test.test_radialrange`` and ``pytest``.
"""
from __future__ import division, absolute_import, print_function

import random
import unittest
from math import comb

import numpy as np

from svgpathtools import (
    Line, QuadraticBezier, CubicBezier, Arc, Path,
    closest_point_in_path, farthest_point_in_path,
)
from svgpathtools.path import bezier_radialrange

# Distances are compared with a tolerance relative to their magnitude;
# the analytic values below are exact to double precision, the tolerance
# only absorbs root-finding noise.
DIST_TOL = 1e-6
# Parameter values: extrema at interior critical points are located by
# solving a polynomial, so a small tolerance is unavoidable.
T_TOL = 1e-6
# Slack for the dense-sampling global-optimality bound (the sampled extrema
# may sit slightly inside the true extrema).
SAMPLE_SLACK = 1e-5


# ---------------------------------------------------------------------------
# Independent reference implementation (derived from the definition above).
# It deliberately does not call seg.poly(), polyroots* or the radialrange
# machinery under test.
# ---------------------------------------------------------------------------

def _control_points(seg):
    """Bernstein control points of a supported segment, in order."""
    if isinstance(seg, Line):
        return (seg.start, seg.end)
    if isinstance(seg, QuadraticBezier):
        return (seg.start, seg.control, seg.end)
    if isinstance(seg, CubicBezier):
        return (seg.start, seg.control1, seg.control2, seg.end)
    raise TypeError("unsupported segment type: {!r}".format(seg))


def _bernstein_point(seg, t):
    """Evaluate p(t) by De Casteljau from the control points.

    De Casteljau is numerically the Bernstein sum
    ``sum_k C(n, k) (1-t)^(n-k) t^k P_k`` and uses only the segment
    geometry, not the library's polynomial conversion.
    """
    pts = _control_points(seg)
    while len(pts) > 1:
        pts = tuple((1 - t) * a + t * b for a, b in zip(pts, pts[1:]))
    return pts[0]


def _power_coeffs(seg, origin):
    """Complex power-basis coefficients of ``p(t) - origin`` (ascending powers)."""
    pts = _control_points(seg)
    n = len(pts) - 1
    coeffs = []
    for j in range(n + 1):
        # coefficient of t^j in sum_k C(n,k) t^k (1-t)^(n-k) P_k
        total = 0j
        for k in range(j + 1):
            total += (comb(n, k) * comb(n - k, j - k) * (-1) ** (j - k)
                      * pts[k])
        coeffs.append(total)
    coeffs[0] -= origin
    return np.array(coeffs, dtype=complex)


def _critical_candidates(seg, origin, real_tol=1e-7):
    """Endpoints plus every real root of (r^2)' inside [0, 1]."""
    coeffs = _power_coeffs(seg, origin)
    re, im = coeffs.real, coeffs.imag
    # ascending-power convolution product, also ascending
    r2 = np.convolve(re, re) + np.convolve(im, im)
    scale = max(1.0, float(np.max(np.abs(r2))))
    while len(r2) > 1 and abs(r2[-1]) <= 1e-12 * scale:
        r2 = r2[:-1]  # drop numerically-zero leading (highest-order) terms

    ts = [0.0, 1.0]
    deriv = np.polynomial.polynomial.polyder(r2)
    if deriv.size > 1 and np.any(deriv != 0):
        for root in np.polynomial.polynomial.polyroots(deriv):
            if abs(root.imag) <= real_tol and -1e-9 <= root.real <= 1 + 1e-9:
                ts.append(float(np.clip(root.real, 0.0, 1.0)))

    candidates = []
    for t in ts:
        if any(abs(t - seen) <= 1e-8 for seen in candidates):
            continue
        candidates.append(t)
    return sorted(candidates)


def _reference_segment_extrema(seg, origin, tie_tol=1e-9):
    """Global (d_min, t_mins, d_max, t_maxs) for one segment, from the definition.

    Returns the extremal distances together with *all* parameter values that
    realize them (there may be several).
    """
    candidates = _critical_candidates(seg, origin)
    pairs = [(t, abs(_bernstein_point(seg, t) - origin)) for t in candidates]
    d_min = min(d for _, d in pairs)
    d_max = max(d for _, d in pairs)
    t_mins = tuple(sorted(t for t, d in pairs
                          if abs(d - d_min) <= tie_tol * max(1.0, d_min)))
    t_maxs = tuple(sorted(t for t, d in pairs
                          if abs(d - d_max) <= tie_tol * max(1.0, d_max)))
    return d_min, t_mins, d_max, t_maxs, pairs


def _sampled_distance_bounds(seg, origin, samples=4097):
    """Sampled (min, max) distances; a global-optimality bound.

    Any reported global minimum must be <= this sampled minimum (up to
    sampling slack), and any reported global maximum must be >= this sampled
    maximum.  The grid includes both endpoints exactly.
    """
    ts = np.linspace(0.0, 1.0, samples)
    vals = np.polynomial.polynomial.polyval(ts, _power_coeffs(seg, origin))
    ds = np.abs(vals)
    return float(np.min(ds)), float(np.max(ds))


def _reference_path_extrema(path, origin, tie_tol=1e-9):
    """Aggregate the per-segment reference extrema over a Path.

    Returns (d_min, [(idx, t)...], d_max, [(idx, t)...]) where the location
    lists contain every segment/parameter pair realizing the global extremum
    (so cross-segment ties are represented completely).
    """
    seg_ext = [_reference_segment_extrema(seg, origin)
               for seg in path]
    d_min = min(r[0] for r in seg_ext)
    d_max = max(r[2] for r in seg_ext)
    min_locations, max_locations = [], []
    for idx, (seg_d_min, t_mins, seg_d_max, t_maxs, _) in enumerate(seg_ext):
        if abs(seg_d_min - d_min) <= tie_tol * max(1.0, d_min):
            min_locations.extend((idx, t) for t in t_mins)
        if abs(seg_d_max - d_max) <= tie_tol * max(1.0, d_max):
            max_locations.extend((idx, t) for t in t_maxs)
    return d_min, min_locations, d_max, max_locations


def _make_segment(kind, points):
    """Build a segment of the requested kind from a point list."""
    return {"line": Line, "quad": QuadraticBezier,
            "cubic": CubicBezier}[kind](*points)


class RadialRangeTestCase(unittest.TestCase):
    """Shared assertions about a reported extremal (distance, location)."""

    def assert_corresponds(self, seg, origin, reported, label=""):
        """The reported distance must be the distance at the reported
        location of the *original* segment (evaluated independently)."""
        d, t = reported
        self.assertTrue(0.0 <= t <= 1.0,
                        msg="{}: t={} outside [0, 1]".format(label, t))
        expected_at_t = abs(_bernstein_point(seg, t) - origin)
        self.assertAlmostEqual(
            float(d), expected_at_t,
            delta=DIST_TOL * max(1.0, expected_at_t),
            msg=("{}: reported distance {} does not equal "
                 "|segment.point({}) - origin| = {}; a distance that does "
                 "not belong to the reported location is not an answer"
                 .format(label, d, t, expected_at_t)))
        return expected_at_t

    def assert_global_bounds(self, seg, origin, d_min, d_max, label=""):
        """Check global optimality against dense sampling."""
        sampled_min, sampled_max = _sampled_distance_bounds(seg, origin)
        self.assertLessEqual(
            float(d_min), sampled_min + SAMPLE_SLACK * max(1.0, sampled_min),
            msg=("{}: reported minimum {} is above a sampled distance {}; "
                 "it is not the global minimum"
                 .format(label, d_min, sampled_min)))
        self.assertGreaterEqual(
            float(d_max), sampled_max - SAMPLE_SLACK * max(1.0, sampled_max),
            msg=("{}: reported maximum {} is below a sampled distance {}; "
                 "it is not the global maximum"
                 .format(label, d_max, sampled_max)))

    def assert_expected_pair(self, seg, origin, reported, expected,
                             label=""):
        """Assert a (d, t) pair against an expected global extremum.

        ``expected`` is ``(distance, legal_t_values)``.  The location may be
        any of the legal tied values; it may not be an unrelated point.
        """
        d, t = reported
        exp_d, legal_ts = expected
        self.assert_corresponds(seg, origin, reported, label)
        self.assertAlmostEqual(
            float(d), exp_d,
            delta=DIST_TOL * max(1.0, exp_d),
            msg=("{}: reported extremal distance {} != expected global "
                 "extremum {}".format(label, d, exp_d)))
        self.assertTrue(
            any(abs(t - et) <= T_TOL for et in legal_ts),
            msg=("{}: reported location t={} is not one of the extremal "
                 "locations {}; a point on the curve that does not realize "
                 "the extremal distance is not an extremum"
                 .format(label, t, legal_ts)))

    def assert_path_pair_corresponds(self, path, origin, reported, label=""):
        """A Path result must point at the original segment that realizes it."""
        d, t, idx = reported
        self.assertIsInstance(idx, (int, np.integer),
                              msg="{}: segment index {!r} is not an int"
                              .format(label, idx))
        self.assertTrue(0 <= int(idx) < len(path),
                        msg="{}: segment index {} out of range"
                        .format(label, idx))
        seg = path[int(idx)]
        expected_at_t = abs(_bernstein_point(seg, t) - origin)
        self.assertTrue(0.0 <= t <= 1.0,
                        msg="{}: t={} outside [0, 1]".format(label, t))
        self.assertAlmostEqual(
            float(d), expected_at_t,
            delta=DIST_TOL * max(1.0, expected_at_t),
            msg=("{}: distance {} does not equal "
                 "|path[{}].point({}) - origin| = {}; the distance and the "
                 "reported segment location disagree"
                 .format(label, d, idx, t, expected_at_t)))
        return seg, expected_at_t

    def assert_path_global_bounds(self, path, origin, d_min, d_max, label=""):
        sampled = [_sampled_distance_bounds(seg, origin, samples=2049)
                   for seg in path]
        sampled_min = min(lo for lo, _ in sampled)
        sampled_max = max(hi for _, hi in sampled)
        self.assertLessEqual(
            float(d_min), sampled_min + SAMPLE_SLACK * max(1.0, sampled_min),
            msg=("{}: reported path minimum {} is above a sampled distance {}"
                 .format(label, d_min, sampled_min)))
        self.assertGreaterEqual(
            float(d_max), sampled_max - SAMPLE_SLACK * max(1.0, sampled_max),
            msg=("{}: reported path maximum {} is below a sampled distance {}"
                 .format(label, d_max, sampled_max)))


class TestSegmentRadialExtrema(RadialRangeTestCase):
    """Segment-level global extrema for Lines and Bezier segments."""

    def test_line_extrema_against_definition(self):
        # The distance along a line is quadratic in t, so the candidates are
        # t=0, t=1 and the perpendicular foot when it lies inside [0, 1].
        cases = [
            # Perpendicular foot beyond the end: both extrema are endpoints.
            dict(seg=Line(0, 10 + 10j), origin=20 + 20j,
                 expected_min=(np.sqrt(200), (1.0,)),
                 expected_max=(np.sqrt(800), (0.0,)),
                 label="foot beyond end"),
            # Interior foot: t = 0.45, min distance sqrt(0.5); farthest end
            # is t=1 with sqrt(61).
            dict(seg=Line(0, 10 + 10j), origin=4 + 5j,
                 expected_min=(np.sqrt(0.5), (0.45,)),
                 expected_max=(np.sqrt(61), (1.0,)),
                 label="interior foot"),
            # Symmetric case: the two endpoints tie for the global maximum.
            dict(seg=Line(-1 + 0j, 1 + 0j), origin=2j,
                 expected_min=(2.0, (0.5,)),
                 expected_max=(np.sqrt(5), (0.0, 1.0)),
                 label="symmetric endpoint tie"),
            # Query point lies on the line: the global minimum is zero; the
            # farthest point is the farther endpoint.
            dict(seg=Line(0, 10 + 10j), origin=2 + 2j,
                 expected_min=(0.0, (0.2,)),
                 expected_max=(np.sqrt(128), (1.0,)),
                 label="origin on the line"),
        ]
        for case in cases:
            with self.subTest(label=case["label"]):
                seg, origin = case["seg"], case["origin"]
                reported = seg.radialrange(origin)
                self.assertEqual(len(reported), 2)
                (d_min, t_min), (d_max, t_max) = reported
                self.assert_expected_pair(
                    seg, origin, (d_min, t_min), case["expected_min"],
                    case["label"] + " (min)")
                self.assert_expected_pair(
                    seg, origin, (d_max, t_max), case["expected_max"],
                    case["label"] + " (max)")
                self.assert_global_bounds(seg, origin, d_min, d_max,
                                          case["label"])

    def test_quadratic_extrema_against_definition(self):
        # (r^2)'(t) is cubic in t for a quadratic segment, so there can be
        # several interior critical points; only the globally extreme one
        # may be reported.
        cases = [
            # Symmetric arch: unique interior minimum at t=0.5; endpoints tie
            # for the maximum.
            dict(seg=QuadraticBezier(0, 5 + 10j, 10),
                 origin=5 + 20j,
                 expected_min=(15.0, (0.5,)),
                 expected_max=(np.sqrt(425), (0.0, 1.0)),
                 label="symmetric quadratic"),
            # Endpoint extrema despite interior critical points:
            # interior stationary values are 7.2643... and 7.4424..., but
            # the global minimum is 5.58033... at t=1 and the global maximum
            # is 9.31143... at t=0.  A solver that only examines interior
            # critical points reports a point on the curve that is not a
            # global extremum.
            dict(seg=QuadraticBezier(
                7.992347097448523 + 1.751275061066874j,
                -2.6400851406662067 - 5.074987202264277j,
                2.1640724703958476 - 5.749160926712058j),
                origin=7.447808198732517 - 7.544222224078352j,
                expected_min=(5.5803322757882254, (1.0,)),
                expected_max=(9.3114334229675464, (0.0,)),
                label="interior criticals are not global"),
            # A curve whose global maximum is interior while the global
            # minimum ties at both endpoints (symmetric, exactly zero).
            dict(seg=QuadraticBezier(0, 3 + 0j, 0),
                 origin=0j,
                 expected_min=(0.0, (0.0, 1.0)),
                 expected_max=(1.5, (0.5,)),
                 label="symmetric quadratic with endpoint minimum"),
        ]
        for case in cases:
            with self.subTest(label=case["label"]):
                seg, origin = case["seg"], case["origin"]
                (d_min, t_min), (d_max, t_max) = seg.radialrange(origin)
                self.assert_expected_pair(
                    seg, origin, (d_min, t_min), case["expected_min"],
                    case["label"] + " (min)")
                self.assert_expected_pair(
                    seg, origin, (d_max, t_max), case["expected_max"],
                    case["label"] + " (max)")
                self.assert_global_bounds(seg, origin, d_min, d_max,
                                          case["label"])

    def test_cubic_extrema_against_definition(self):
        # (r^2)' is quintic for a cubic segment: up to five interior critical
        # points, and endpoints still compete for the global extrema.
        cases = [
            # Classic symmetric cubic: two tied interior minima and one
            # interior maximum.
            dict(seg=CubicBezier(1 - 2j, 10 - 1j, 10 + 1j, 1 + 2j),
                 origin=3 + 0j,
                 expected_min=(1.7191878932122302,
                               (0.09268321785730704, 0.9073167821426914)),
                 expected_max=(4.75, (0.5,)),
                 label="symmetric cubic"),
            # Symmetric cubic with an endpoint-tied minimum and an interior
            # maximum.
            dict(seg=CubicBezier(0, 10j, 10 + 10j, 10),
                 origin=5 - 5j,
                 expected_min=(np.sqrt(50), (0.0, 1.0)),
                 expected_max=(12.5, (0.5,)),
                 label="symmetric cubic, endpoint minimum"),
            # Both global extrema are interior, but neither of the other
            # interior critical points; here t=0.0737 yields distance
            # 6.5032 (not global) and t=1 yields 2.3149 (not the minimum).
            dict(seg=CubicBezier(
                4.3693151451379375 - 5.572033462897696j,
                -3.816842377394747 + 7.506155477728569j,
                -0.31220838093362957 + 5.855128894479959j,
                -5.132180737336629 - 6.530648146581008j),
                origin=-2.8320790262506517 - 6.2689444411349875j,
                expected_min=(2.0568775277199371, (0.973045741122,)),
                expected_max=(9.881190214666713, (0.465694928648,)),
                label="multiple interior critical points"),
            # The global maximum lies at an interior point slightly inside
            # the arc, above both endpoint distances (8.2334..., 8.3771...).
            dict(seg=CubicBezier(
                -5.338310994848547 - 5.382669169180314j,
                -5.624379253246228 - 0.8079306852453279j,
                -4.204367708190288 - 9.570205894681823j,
                6.751559513251458 + 1.129086453048668j),
                origin=2.8458872586489115 - 6.281874682105646j,
                expected_min=(3.448545403756651, (0.7958174105900566,)),
                expected_max=(8.454572624445236, (0.14431400250152404,)),
                label="interior maximum above endpoints"),
            # Interior minima/maxima that beat the endpoints outright:
            # global min 1.72617... at t=0.9099, global max 5.51985... at
            # t=0.4736.  Both endpoints lie at sqrt(8) = 2.8284.
            dict(seg=CubicBezier(1 - 2j, 12 - 1j, 10 + 1j, 1 + 2j),
                 origin=3 + 0j,
                 expected_min=(1.7261732497014013, (0.909877372414818,)),
                 expected_max=(5.519858581976796, (0.47359637912259134,)),
                 label="asymmetric cubic"),
        ]
        for case in cases:
            with self.subTest(label=case["label"]):
                seg, origin = case["seg"], case["origin"]
                (d_min, t_min), (d_max, t_max) = seg.radialrange(origin)
                self.assert_expected_pair(
                    seg, origin, (d_min, t_min), case["expected_min"],
                    case["label"] + " (min)")
                self.assert_expected_pair(
                    seg, origin, (d_max, t_max), case["expected_max"],
                    case["label"] + " (max)")
                self.assert_global_bounds(seg, origin, d_min, d_max,
                                          case["label"])

    def test_distance_and_location_always_correspond(self):
        """For every segment kind, the reported distance must belong to the
        reported parameter on the original segment (not to a different
        candidate), and the pair must satisfy the global bounds."""
        segments = [
            Line(1 - 2j, 7 + 5j),
            QuadraticBezier(-2 - 3j, 5 + 10j, 8 - 1j),
            CubicBezier(1 - 2j, 12 - 1j, 10 + 1j, 1 + 2j),
        ]
        origins = [0j, 3 + 0j, -10 - 10j, 50 + 50j]
        for seg in segments:
            for origin in origins:
                with self.subTest(seg=type(seg).__name__, origin=origin):
                    (d_min, t_min), (d_max, t_max) = seg.radialrange(origin)
                    self.assert_corresponds(seg, origin, (d_min, t_min),
                                            "min correspondence")
                    self.assert_corresponds(seg, origin, (d_max, t_max),
                                            "max correspondence")
                    self.assert_global_bounds(seg, origin, d_min, d_max,
                                              "global bounds")
                    # Cross-check the distances against the reference
                    # computation derived from the Bernstein definition.
                    ref_min, _, ref_max, _, _ = _reference_segment_extrema(
                        seg, origin)
                    self.assertAlmostEqual(
                        float(d_min), ref_min,
                        delta=DIST_TOL * max(1.0, ref_min),
                        msg="minimum differs from the definition-derived value")
                    self.assertAlmostEqual(
                        float(d_max), ref_max,
                        delta=DIST_TOL * max(1.0, ref_max),
                        msg="maximum differs from the definition-derived value")

    def test_bezier_radialrange_matches_segment_method(self):
        """The module-level function and the segment method are one interface:
        they must return the same global extrema."""
        segments = [
            Line(-1 + 0j, 1 + 0j),          # endpoint tie for the maximum
            QuadraticBezier(0, 5 + 10j, 10),  # symmetric arch
            CubicBezier(1 - 2j, 12 - 1j, 10 + 1j, 1 + 2j),
        ]
        origins = [2j, 5 + 20j, 3 + 0j]
        for seg, origin in zip(segments, origins):
            with self.subTest(seg=type(seg).__name__, origin=origin):
                method = seg.radialrange(origin)
                function = bezier_radialrange(seg, origin)
                self.assertEqual(len(method), 2)
                self.assertEqual(len(function), 2)
                ref_min, ref_t_mins, ref_max, ref_t_maxs, _ = \
                    _reference_segment_extrema(seg, origin)
                for name, i, expected_d, legal_ts in (
                        ("min", 0, ref_min, ref_t_mins),
                        ("max", 1, ref_max, ref_t_maxs)):
                    (dm, tm), (df, tf) = method[i], function[i]
                    self.assertAlmostEqual(
                        float(dm), expected_d,
                        delta=DIST_TOL * max(1.0, expected_d),
                        msg="{}: segment method distance".format(name))
                    self.assertAlmostEqual(
                        float(df), expected_d,
                        delta=DIST_TOL * max(1.0, expected_d),
                        msg="{}: bezier_radialrange distance".format(name))
                    # Both may be tied legal locations; never demand a
                    # unique one.
                    self.assertTrue(
                        any(abs(tm - t) <= T_TOL for t in legal_ts),
                        msg="{}: method location is not extremal".format(name))
                    self.assertTrue(
                        any(abs(tf - t) <= T_TOL for t in legal_ts),
                        msg="{}: function location is not extremal"
                        .format(name))


class TestTieHandling(RadialRangeTestCase):
    """Multiple locations share the same extremal distance."""

    def test_single_value_entry_accepts_any_tied_solution(self):
        """The default entry returns only one extremum; any location that
        realizes the extremal distance is a legal answer, and the tests must
        not declare a particular tied location to be *the* answer."""
        cases = [
            # Endpoints tie for the global maximum on a symmetric line.
            dict(seg=Line(-1 + 0j, 1 + 0j), origin=2j,
                 extremum="max", expected_d=np.sqrt(5),
                 legal_ts=(0.0, 1.0), label="line endpoint tie"),
            # Endpoints tie for the global maximum of a quadratic arch;
            # the minimum itself is unique.
            dict(seg=QuadraticBezier(0, 5 + 10j, 10), origin=5 + 20j,
                 extremum="max", expected_d=np.sqrt(425),
                 legal_ts=(0.0, 1.0), label="quadratic endpoint tie"),
            # Symmetric cubic: two distinct interior points share the global
            # minimum distance.
            dict(seg=CubicBezier(1 - 2j, 10 - 1j, 10 + 1j, 1 + 2j),
                 origin=3 + 0j, extremum="min",
                 expected_d=1.7191878932122302,
                 legal_ts=(0.09268321785730704, 0.9073167821426914),
                 label="cubic interior tie"),
            # A quadratic whose global minimum ties at both endpoints.
            dict(seg=QuadraticBezier(0, 3 + 0j, 0), origin=0j,
                 extremum="min", expected_d=0.0,
                 legal_ts=(0.0, 1.0), label="quadratic endpoint minimum tie"),
        ]
        for case in cases:
            with self.subTest(label=case["label"]):
                seg, origin = case["seg"], case["origin"]
                pair = seg.radialrange(origin)[0 if case["extremum"] == "min"
                                             else 1]
                d, t = pair
                ref_min, ref_t_mins, ref_max, ref_t_maxs, _ = \
                    _reference_segment_extrema(seg, origin)
                expected_dts = (ref_t_mins if case["extremum"] == "min"
                                else ref_t_maxs)
                self.assert_corresponds(seg, origin, pair, case["label"])
                self.assertAlmostEqual(
                    float(d), case["expected_d"],
                    delta=DIST_TOL * max(1.0, case["expected_d"]),
                    msg="{}: tied extremal distance".format(case["label"]))
                # Several tied locations genuinely exist (otherwise this test
                # would not be testing ties at all).
                self.assertGreaterEqual(len(expected_dts), 2,
                                        msg="reference found no tie")
                # Any legal tied location is acceptable -- but it must be one.
                self.assertTrue(
                    any(abs(t - et) <= T_TOL
                        for et in case["legal_ts"]),
                    msg=("{}: returned t={} is not one of the legal tied "
                         "extremal locations {}"
                         .format(case["label"], t, case["legal_ts"])))
                # Every legal tied location really does realize the same
                # extremal distance (the tie is genuine, not a numeric fluke).
                for et in case["legal_ts"]:
                    self.assertAlmostEqual(
                        abs(_bernstein_point(seg, et) - origin),
                        case["expected_d"],
                        delta=DIST_TOL * max(1.0, case["expected_d"]),
                        msg="{}: candidate t={} does not realize the extremal "
                            "distance".format(case["label"], et))

    def test_return_all_global_extrema_declared_scope(self):
        """The all-extrema entry point declares, but does not implement,
        multiple-extremum support; the current support boundary is
        NotImplementedError.  Pinning this boundary means a silent,
        unspecified substitution of the single-extremum result -- or of an
        arbitrary member of a tie -- cannot masquerade as full support."""
        seg = CubicBezier(1 - 2j, 10 - 1j, 10 + 1j, 1 + 2j)  # tied minima
        path = Path(seg)
        for target, description in ((seg, "segment"),
                                    (path, "path")):
            with self.subTest(target=description):
                with self.assertRaises(NotImplementedError):
                    target.radialrange(3 + 0j,
                                       return_all_global_extrema=True)
                # The boolean flag must not change the supported single-result
                # interface when it is explicitly False.
                self.assertEqual(
                    target.radialrange(3 + 0j,
                                       return_all_global_extrema=False),
                    target.radialrange(3 + 0j))

    def test_arc_radialrange_declared_unsupported(self):
        """Arc radialrange is declared unimplemented in the code base; pin
        the documented exception instead of silently accepting a bogus
        answer."""
        arc = Arc(0, 10 + 10j, 0.0, False, True, 10 + 0j)
        for target, description in ((arc, "arc"),
                                    (Path(arc), "path containing an arc")):
            with self.subTest(target=description):
                with self.assertRaises(Exception) as raised:
                    target.radialrange(5 + 5j)
                self.assertIn("not yet been implemented for Arc objects",
                              str(raised.exception),
                              msg="{}: wrong unsupported-exception"
                              .format(description))


class TestPathRadialExtrema(RadialRangeTestCase):
    """Composite-path aggregation of segment extrema."""

    def test_aggregation_keeps_global_extremum_from_later_segments(self):
        # The first segment looks extreme (its min is 4.4746..., its max
        # 8.4851...), but the true global minimum belongs to the *last*
        # segment and the true global maximum to the *middle* segment.
        # Aggregation must not stop at the first segment and must not let
        # a later, smaller minimum be lost.
        seg0 = CubicBezier(1 - 2j, 10 - 1j, 10 + 1j, 1 + 2j)
        seg1 = Line(100 + 100j, 200 + 200j)
        seg2 = CubicBezier(
            -5.338310994848547 - 5.382669169180314j,
            -5.624379253246228 - 0.8079306852453279j,
            -4.204367708190288 - 9.570205894681823j,
            6.751559513251458 + 1.129086453048668j)
        path = Path(seg0, seg1, seg2)
        origin = 2.8458872586489115 - 6.281874682105646j

        reported = path.radialrange(origin)
        self.assertEqual(len(reported), 2)
        (d_min, t_min, idx_min), (d_max, t_max, idx_max) = reported

        # min: last segment; max: middle segment (indices are asserted
        # explicitly because the segment attribution is part of the answer).
        self.assertEqual(int(idx_min), 2,
                         msg="global minimum came from segment 2")
        self.assertEqual(int(idx_max), 1,
                         msg="global maximum came from segment 1")
        self.assertEqual(
            (t_min, t_max),
            (reported[0][1], reported[1][1]))

        self.assert_path_pair_corresponds(path, origin, reported[0],
                                          "path min")
        self.assert_path_pair_corresponds(path, origin, reported[1],
                                          "path max")
        self.assertAlmostEqual(
            float(d_min), 3.448545403756651,
            delta=DIST_TOL * 3.448545403756651,
            msg="path global minimum")
        self.assertAlmostEqual(
            float(d_max), 285.3453276175962,
            delta=DIST_TOL * 285.3453276175962,
            msg="path global maximum")
        self.assertAlmostEqual(float(t_min), 0.7958174105900566,
                               delta=T_TOL)
        self.assertAlmostEqual(float(t_max), 1.0, delta=T_TOL)
        self.assert_path_global_bounds(path, origin, d_min, d_max,
                                       "aggregated path")

        # Independent aggregation over the reference segment extrema must
        # agree in value and in the set of legal segment/parameter locations.
        ref_min, ref_min_locs, ref_max, ref_max_locs = \
            _reference_path_extrema(path, origin)
        self.assertAlmostEqual(
            float(d_min), ref_min,
            delta=DIST_TOL * max(1.0, ref_min),
            msg="path minimum disagrees with aggregation of segment minima")
        self.assertAlmostEqual(
            float(d_max), ref_max,
            delta=DIST_TOL * max(1.0, ref_max),
            msg="path maximum disagrees with aggregation of segment maxima")
        self.assertTrue(
            any(int(idx_min) == idx_ref and abs(t_min - t_ref) <= T_TOL
                for idx_ref, t_ref in ref_min_locs),
            msg="reported path minimum location is not an aggregated "
                "segment extremum")
        self.assertTrue(
            any(int(idx_max) == idx_ref and abs(t_max - t_ref) <= T_TOL
                for idx_ref, t_ref in ref_max_locs),
            msg="reported path maximum location is not an aggregated "
                "segment extremum")

    def test_path_tie_across_segments_returns_one_legal_solution(self):
        # Two congruent parallel lines both reach the same minimum (t=0.5,
        # distance 2) and tie for the same maximum (both endpoints,
        # distance sqrt(5)).  A composite path must report a legal
        # (segment, t) pair -- not necessarily the first one -- with the
        # correct extremal distance.
        path = Path(Line(-1 + 0j, 1 + 0j), Line(-1 + 4j, 1 + 4j))
        origin = 2j
        reported = path.radialrange(origin)
        (d_min, t_min, idx_min), (d_max, t_max, idx_max) = reported

        self.assertAlmostEqual(float(d_min), 2.0, delta=DIST_TOL,
                               msg="tied path minimum")
        self.assertAlmostEqual(float(d_max), np.sqrt(5), delta=DIST_TOL,
                               msg="tied path maximum")

        # The tie is genuine: both segments realize both extrema.
        for seg in path:
            ref_min, ref_t_mins, ref_max, ref_t_maxs, _ = \
                _reference_segment_extrema(seg, origin)
            self.assertAlmostEqual(ref_min, 2.0, delta=DIST_TOL)
            self.assertAlmostEqual(ref_max, np.sqrt(5), delta=DIST_TOL)

        # Any segment that realizes the distance is legal -- only require
        # membership, never a specific tie winner.
        self.assertIn(int(idx_min), (0, 1),
                      msg="minimum segment is not one of the tied segments")
        self.assertIn(int(idx_max), (0, 1),
                      msg="maximum segment is not one of the tied segments")
        self.assertTrue(abs(t_min - 0.5) <= T_TOL,
                        msg="minimum parameter is not the tied location")
        self.assertTrue(any(abs(t_max - et) <= T_TOL for et in (0.0, 1.0)),
                        msg="maximum parameter is not a tied location")
        self.assert_path_pair_corresponds(path, origin, reported[0],
                                          "tied path min")
        self.assert_path_pair_corresponds(path, origin, reported[1],
                                          "tied path max")
        self.assert_path_global_bounds(path, origin, d_min, d_max,
                                       "tied path")

    def test_single_segment_path_matches_segment_extrema(self):
        seg = CubicBezier(1 - 2j, 12 - 1j, 10 + 1j, 1 + 2j)
        path = Path(seg)
        origin = 3 + 0j
        (seg_d_min, seg_t_min), (seg_d_max, seg_t_max) = \
            seg.radialrange(origin)
        (d_min, t_min, idx_min), (d_max, t_max, idx_max) = \
            path.radialrange(origin)
        self.assertEqual(int(idx_min), 0,
                         msg="single-segment path must attribute to index 0")
        self.assertEqual(int(idx_max), 0,
                         msg="single-segment path must attribute to index 0")
        self.assertAlmostEqual(float(d_min), float(seg_d_min),
                               delta=DIST_TOL * max(1.0, abs(float(seg_d_min))))
        self.assertAlmostEqual(float(d_max), float(seg_d_max),
                               delta=DIST_TOL * max(1.0, abs(float(seg_d_max))))
        # The exact tied location is not part of the contract.
        self.assertTrue(any(abs(t_min - t) <= T_TOL
                            for t in _reference_segment_extrema(
                                seg, origin)[1]))
        self.assertTrue(any(abs(t_max - t) <= T_TOL
                            for t in _reference_segment_extrema(
                                seg, origin)[3]))

    def test_closest_and_farthest_helpers_agree_with_path_radialrange(self):
        seg0 = CubicBezier(1 - 2j, 10 - 1j, 10 + 1j, 1 + 2j)
        seg1 = Line(100 + 100j, 200 + 200j)
        seg2 = CubicBezier(
            -5.338310994848547 - 5.382669169180314j,
            -5.624379253246228 - 0.8079306852453279j,
            -4.204367708190288 - 9.570205894681823j,
            6.751559513251458 + 1.129086453048668j)
        path = Path(seg0, seg1, seg2)
        origins = [2.8458872586489115 - 6.281874682105646j, 0j, 300 + 300j]

        for origin in origins:
            with self.subTest(origin=origin):
                (d_min, t_min, idx_min), (d_max, t_max, idx_max) = \
                    path.radialrange(origin)
                closest = closest_point_in_path(origin, path)
                farthest = farthest_point_in_path(origin, path)

                # Documented wrappers: the triple (distance, t, segment index).
                self.assertEqual(len(closest), 3)
                self.assertEqual(len(farthest), 3)
                self.assertEqual(closest, (d_min, t_min, idx_min))
                self.assertEqual(farthest, (d_max, t_max, idx_max))
                self.assert_path_pair_corresponds(path, origin, closest,
                                                  "closest_point_in_path")
                self.assert_path_pair_corresponds(path, origin, farthest,
                                                  "farthest_point_in_path")

    def test_path_aggregates_all_segment_extrema(self):
        """Aggregation must be over *all* segments: the global extrema of a
        random composite path equal the min/max over the per-segment global
        extrema, and never a merely local point."""
        rng = random.Random(2024)
        for trial in range(25):
            segments = []
            for _ in range(rng.randint(2, 4)):
                kind = rng.choice(("line", "quad", "cubic"))
                pts = [complex(rng.uniform(-10, 10), rng.uniform(-10, 10))
                       for _ in range({"line": 2, "quad": 3, "cubic": 4}[kind])]
                segments.append(_make_segment(kind, pts))
            path = Path(*segments)
            origin = complex(rng.uniform(-10, 10), rng.uniform(-10, 10))
            (d_min, t_min, idx_min), (d_max, t_max, idx_max) = \
                path.radialrange(origin)
            with self.subTest(trial=trial):
                ref_min, ref_min_locs, ref_max, ref_max_locs = \
                    _reference_path_extrema(path, origin)
                self.assertAlmostEqual(
                    float(d_min), ref_min,
                    delta=DIST_TOL * max(1.0, ref_min),
                    msg="path minimum is not the global minimum")
                self.assertAlmostEqual(
                    float(d_max), ref_max,
                    delta=DIST_TOL * max(1.0, ref_max),
                    msg="path maximum is not the global maximum")
                self.assertTrue(
                    any(int(idx_min) == i and abs(t_min - t) <= T_TOL
                        for i, t in ref_min_locs),
                    msg="path minimum location is not a segment minimum")
                self.assertTrue(
                    any(int(idx_max) == i and abs(t_max - t) <= T_TOL
                        for i, t in ref_max_locs),
                    msg="path maximum location is not a segment maximum")
                self.assert_path_pair_corresponds(path, origin,
                                                  (d_min, t_min, idx_min),
                                                  "random path min")
                self.assert_path_pair_corresponds(path, origin,
                                                  (d_max, t_max, idx_max),
                                                  "random path max")


class TestRandomizedCrossCheck(RadialRangeTestCase):
    """Deterministic random cross-checks against the definition-derived
    reference and the sampling optimality bounds."""

    def test_random_segments_match_reference(self):
        rng = random.Random(2718)
        for trial in range(200):
            kind = rng.choice(("line", "quad", "cubic"))
            pts = [complex(rng.uniform(-10, 10), rng.uniform(-10, 10))
                   for _ in range({"line": 2, "quad": 3, "cubic": 4}[kind])]
            seg = _make_segment(kind, pts)
            origin = complex(rng.uniform(-10, 10), rng.uniform(-10, 10))
            (d_min, t_min), (d_max, t_max) = seg.radialrange(origin)
            ref_min, ref_t_mins, ref_max, ref_t_maxs, _ = \
                _reference_segment_extrema(seg, origin)
            with self.subTest(trial=trial, seg=type(seg).__name__):
                self.assert_corresponds(seg, origin, (d_min, t_min),
                                        "random min")
                self.assert_corresponds(seg, origin, (d_max, t_max),
                                        "random max")
                self.assertAlmostEqual(
                    float(d_min), ref_min,
                    delta=DIST_TOL * max(1.0, ref_min),
                    msg="random minimum is not the global minimum")
                self.assertAlmostEqual(
                    float(d_max), ref_max,
                    delta=DIST_TOL * max(1.0, ref_max),
                    msg="random maximum is not the global maximum")
                self.assert_global_bounds(seg, origin, d_min, d_max,
                                          "random segment")


if __name__ == "__main__":
    unittest.main()

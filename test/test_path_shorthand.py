"""Unit tests for SVG path shorthand parsing and re-output.

The expected values below are derived from the SVG path command
definition (W3C SVG 1.1, ``Paths`` chapter,
https://www.w3.org/TR/SVG/paths.html):

* A command letter may be omitted when a command is repeated: the
  remaining coordinate groups continue the previous command.  The first
  coordinate pair of a repeated ``M`` is an additional moveto and every
  later pair is treated as an implicit ``L``.
* Lower-case commands use coordinates relative to the current point
  (the first ``m`` of a path is nevertheless at the origin, i.e. it is
  equivalent to an absolute ``M``).
* ``S``/``s`` infer the first cubic control point by reflecting the
  previous cubic's *second* control point about the current point when
  the previous command was ``C``/``c``/``S``/``s``; otherwise the
  first control point coincides with the current point.
* ``T``/``t`` infer the quadratic control point by reflecting the
  previous quadratic's control point about the current point when the
  previous command was ``Q``/``q``/``T``/``t``; otherwise the control
  point coincides with the current point.
* ``Z``/``z`` appends a straight segment back to the current
  subpath's start (if needed), moves the current point to that start
  and resets the command state.  A following bare coordinate group is
  then invalid until a new command letter is given.
* ``M``/``m`` starts a new subpath; relative moves after an earlier
  subpath are measured from the current point left by that subpath.

The re-output tests parse a d-string, serialise it with
``Path.d`` (absolute / relative / smooth-shorthand / closed-attrib
modes) and parse the result again, checking that control points,
sampled geometry, segment types/count and subpath closure are preserved.
"""

from __future__ import division, absolute_import, print_function

import unittest
import warnings

from svgpathtools import (
    Arc,
    CubicBezier,
    Line,
    Path,
    QuadraticBezier,
    parse_path,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def c(x, y):
    """Build a complex coordinate from x/y (SVG uses x = real, y = imag)."""
    return complex(x, y)


def cubic_bernstein(p0, p1, p2, p3, t):
    """Independent evaluation of a cubic Bezier via the Bernstein basis."""
    u = 1.0 - t
    return (u ** 3 * p0
            + 3.0 * u ** 2 * t * p1
            + 3.0 * u * t ** 2 * p2
            + t ** 3 * p3)


def quad_bernstein(p0, p1, p2, t):
    """Independent evaluation of a quadratic Bezier via the Bernstein basis."""
    u = 1.0 - t
    return u * u * p0 + 2.0 * u * t * p1 + t * t * p2


def assert_same_geometry(testcase, p, q, tol=1e-8, samples=33):
    """Assert two paths have the same segment types, control data and shape.

    Exact ``Path.__eq__`` is too strict for floats that survive a
    serialize/parse cycle through relative deltas, so control points and
    densely sampled curve points are compared with a tolerance.
    """
    testcase.assertEqual(len(p), len(q),
                        msg='segment count differs: %d vs %d' % (len(p), len(q)))
    for i, (seg_a, seg_b) in enumerate(zip(p, q)):
        testcase.assertEqual(type(seg_a), type(seg_b),
                             msg='segment %d type differs' % i)
        if isinstance(seg_a, Arc):
            data_a = seg_a.apoints()
            data_b = seg_b.apoints()
        else:
            data_a = seg_a.bpoints()
            data_b = seg_b.bpoints()
        for field_a, field_b in zip(data_a, data_b):
            if isinstance(field_a, bool):
                testcase.assertEqual(field_a, field_b,
                                     msg='segment %d flag differs' % i)
            elif isinstance(field_a, complex):
                testcase.assertLessEqual(
                    abs(field_a - field_b), tol,
                    msg='segment %d point %r vs %r' % (i, field_a, field_b))
            else:
                testcase.assertAlmostEqual(
                    field_a, field_b, delta=tol,
                    msg='segment %d scalar %r vs %r' % (i, field_a, field_b))
        for k in range(samples):
            t = k / (samples - 1)
            testcase.assertLessEqual(
                abs(seg_a.point(t) - seg_b.point(t)), tol,
                msg='segment %d geometry differs at t=%r' % (i, t))


def subpath_structure(path):
    """Return ``(segment_count, start, end, is_closed)`` per continuous subpath."""
    return [(len(sp), sp[0].start, sp[-1].end, sp.isclosedac())
            for sp in path.continuous_subpaths()]


def assert_same_subpath_structure(testcase, p, q, tol=1e-9):
    sp_p = subpath_structure(p)
    sp_q = subpath_structure(q)
    testcase.assertEqual([item[0] for item in sp_p],
                         [item[0] for item in sp_q])
    testcase.assertEqual([item[3] for item in sp_p],
                         [item[3] for item in sp_q])
    for (_, start_p, end_p, _), (_, start_q, end_q, _) in zip(sp_p, sp_q):
        testcase.assertLessEqual(abs(start_p - start_q), tol)
        testcase.assertLessEqual(abs(end_p - end_q), tol)


# ---------------------------------------------------------------------------
# 1. Omitted command letters (implicit repetition)
# ---------------------------------------------------------------------------

class TestImplicitCommandRepetition(unittest.TestCase):
    """Repeated coordinate groups must continue the active command."""

    # (compact d with omitted repeated command letters, fully explicit d)
    REPETITION_PAIRS = [
        ('M 0 0 L 1 2 3 4 5 6',
         'M 0 0 L 1 2 L 3 4 L 5 6'),
        # Repeated M coordinate pairs are implicit lineto commands.
        ('M 0 0 10 10 20 0',
         'M 0 0 L 10 10 L 20 0'),
        ('M 10 20 H 30 40 50',
         'M 10 20 H 30 H 40 H 50'),
        ('M 10 20 V 30 40 50',
         'M 10 20 V 30 V 40 V 50'),
        ('M 0 0 C 1 1 2 2 3 3 4 4 5 5 6 6',
         'M 0 0 C 1 1 2 2 3 3 C 4 4 5 5 6 6'),
        ('M 0 0 Q 1 1 2 2 3 3 4 4',
         'M 0 0 Q 1 1 2 2 Q 3 3 4 4'),
        # A bare S group keeps reflecting the previous smooth cubic.
        ('M 0 0 C 0 1 1 1 2 0 S 3 -1 4 0 5 1 6 0',
         'M 0 0 C 0 1 1 1 2 0 S 3 -1 4 0 S 5 1 6 0'),
        # A bare T group keeps reflecting the previous smooth quadratic.
        ('M 0 0 Q 0 2 2 0 T 4 0 6 0',
         'M 0 0 Q 0 2 2 0 T 4 0 T 6 0'),
        ('M 0 0 A 5 5 0 0 1 10 0 5 5 0 0 0 20 0',
         'M 0 0 A 5 5 0 0 1 10 0 A 5 5 0 0 0 20 0'),
    ]

    def test_repeated_groups_match_explicit_commands(self):
        for shorthand, explicit in self.REPETITION_PAIRS:
            with self.subTest(shorthand=shorthand):
                self.assertEqual(parse_path(shorthand), parse_path(explicit))

    def test_repeated_lineto_coordinates(self):
        path = parse_path('M 0 0 L 1 2 3 4 5 6')
        self.assertEqual(
            path,
            Path(Line(c(0, 0), c(1, 2)),
                 Line(c(1, 2), c(3, 4)),
                 Line(c(3, 4), c(5, 6))))
        self.assertEqual(len(path), 3)

    def test_repeated_moveto_pairs_become_lineto(self):
        path = parse_path('M 0 0 10 10 20 0')
        self.assertEqual(len(path), 2)
        self.assertIsInstance(path[0], Line)
        self.assertEqual(path[0].start, 0j)
        self.assertEqual(path[0].end, c(10, 10))
        self.assertEqual(path[1].start, c(10, 10))
        self.assertEqual(path[1].end, c(20, 0))

    def test_repeated_horizontal_and_vertical(self):
        h = parse_path('M 10 20 H 30 40 50')
        self.assertEqual(
            h,
            Path(Line(c(10, 20), c(30, 20)),
                 Line(c(30, 20), c(40, 20)),
                 Line(c(40, 20), c(50, 20))))

        v = parse_path('M 10 20 V 30 40 50')
        self.assertEqual(
            v,
            Path(Line(c(10, 20), c(10, 30)),
                 Line(c(10, 30), c(10, 40)),
                 Line(c(10, 40), c(10, 50))))

    def test_repeated_cubic_groups_keep_each_control_set(self):
        path = parse_path('M 0 0 C 1 1 2 2 3 3 4 4 5 5 6 6')
        self.assertEqual(
            path,
            Path(CubicBezier(0j, c(1, 1), c(2, 2), c(3, 3)),
                 CubicBezier(c(3, 3), c(4, 4), c(5, 5), c(6, 6))))

    def test_repeated_quadratic_groups_keep_each_control(self):
        path = parse_path('M 0 0 Q 1 1 2 2 3 3 4 4')
        self.assertEqual(
            path,
            Path(QuadraticBezier(0j, c(1, 1), c(2, 2)),
                 QuadraticBezier(c(2, 2), c(3, 3), c(4, 4))))

    def test_packed_arc_flags_are_just_separators(self):
        # Flags may run directly into the following number ("0110" == "0 1 10").
        packed = parse_path('M 0 0 A 5 5 0 0110 0')
        spaced = parse_path('M 0 0 A 5 5 0 0 1 10 0')
        self.assertEqual(packed, spaced)
        arc = packed[0]
        self.assertIsInstance(arc, Arc)
        self.assertFalse(arc.large_arc)
        self.assertTrue(arc.sweep)
        self.assertEqual(arc.end, c(10, 0))

    def test_compact_number_separators(self):
        compact = parse_path('M100,200C100,100 250,100 250,200S400,300 400,200')
        spaced = parse_path('M 100 200 C 100 100 250 100 250 200 S 400 300 400 200')
        self.assertEqual(compact, spaced)


# ---------------------------------------------------------------------------
# 2. Relative coordinates
# ---------------------------------------------------------------------------

class TestRelativeCoordinates(unittest.TestCase):
    """Lower-case commands must denote the same absolute geometry."""

    # (absolute spelling, equivalent relative spelling)
    ABS_REL_PAIRS = [
        # Initial lowercase m is absolute because the origin is (0, 0).
        ('M 10 20 L 30 40 L 50 60',
         'm 10 20 l 20 20 l 20 20'),
        ('M 10 20 H 30 V 40 H -5 V 50',
         'M 10 20 h 20 v 20 h -35 v 10'),
        ('M 100 200 C 100 100 250 100 250 200',
         'm 100 200 c 0 -100 150 -100 150 0'),
        # Relative S: the reflected first control is derived in absolute
        # space from the previous segment's absolute control2.
        ('M 100 200 C 100 100 250 100 250 200 S 400 300 400 200',
         'm 100 200 c 0 -100 150 -100 150 0 s 150 100 150 0'),
        ('M 200 300 Q 400 50 600 300 T 1000 300',
         'm 200 300 q 200 -250 400 0 t 400 0'),
        # Relative arc endpoint and relative close.
        ('M 300 200 H 150 A 150 150 0 1 0 300 50 Z',
         'M 300 200 h -150 a 150 150 0 1 0 150 -150 z'),
        # A relative m starts the second subpath from the previous end.
        ('M 0 0 L 50 20 M 100 100 L 300 100 L 200 300 Z',
         'M 0 0 L 50 20 m 50 80 L 300 100 L 200 300 z'),
    ]

    def test_relative_and_absolute_are_same_path(self):
        for absolute_d, relative_d in self.ABS_REL_PAIRS:
            with self.subTest(relative=relative_d):
                self.assertEqual(parse_path(absolute_d),
                                 parse_path(relative_d))

    def test_initial_relative_moveto_at_origin(self):
        path = parse_path('m 10 20 l 5 0')
        self.assertEqual(path[0].start, c(10, 20))
        self.assertEqual(path[0].end, c(15, 20))
        self.assertEqual(path, parse_path('M 10 20 L 15 20'))

    def test_relative_lineto_accumulates_from_current(self):
        path = parse_path('M 5 5 l 2 -3 l 4 6')
        self.assertEqual(path[0].start, c(5, 5))
        self.assertEqual(path[0].end, c(7, 2))
        self.assertEqual(path[1].start, c(7, 2))
        self.assertEqual(path[1].end, c(11, 8))

    def test_relative_cubic_controls_are_translated(self):
        path = parse_path('M 10 10 c 1 2 3 4 5 6')
        cubic = path[0]
        self.assertEqual(cubic.start, c(10, 10))
        self.assertEqual(cubic.control1, c(11, 12))
        self.assertEqual(cubic.control2, c(13, 14))
        self.assertEqual(cubic.end, c(15, 16))

    def test_relative_quadratic_control_is_translated(self):
        path = parse_path('M 10 10 q 1 2 5 6')
        quad = path[0]
        self.assertEqual(quad.control, c(11, 12))
        self.assertEqual(quad.end, c(15, 16))


# ---------------------------------------------------------------------------
# 3. Implicit control points of S/T smooth shorthand
# ---------------------------------------------------------------------------

class TestSmoothShorthandControlPoints(unittest.TestCase):
    """Exact control points mandated by the SVG S/T reflection rules."""

    def test_s_reflects_previous_cubic_control2(self):
        # Current point of the S segment is (3, 0); previous cubic's
        # second control point is (2, 1).  Reflected: 2*(3,0) - (2,1)
        # = (4, -1).  The explicit S control2 is (5, -1), end (7, 0).
        path = parse_path('M 0 0 C 1 1 2 1 3 0 S 5 -1 7 0')
        self.assertEqual(
            path,
            Path(CubicBezier(0j, c(1, 1), c(2, 1), c(3, 0)),
                 CubicBezier(c(3, 0), c(4, -1), c(5, -1), c(7, 0))))
        prev, smooth = path[0], path[1]
        self.assertEqual(smooth.control1,
                         2.0 * smooth.start - prev.control2)

    def test_s_chain_reflects_each_previous_s_control2(self):
        path = parse_path('M 0 0 C 0 1 1 1 2 0 S 3 -1 4 0 S 5 1 6 0')
        self.assertEqual(len(path), 3)
        self.assertEqual(path[1].control1, c(3, -1))   # 2*(2,0)-(1,1)
        self.assertEqual(path[1].control2, c(3, -1))
        self.assertEqual(path[1].end, c(4, 0))
        # Second S reflects the first S's control2 (3, -1) about (4, 0).
        self.assertEqual(path[2].control1, c(5, 1))   # 2*(4,0)-(3,-1)
        self.assertEqual(path[2].control2, c(5, 1))
        self.assertEqual(path[2].end, c(6, 0))
        for i in (1, 2):
            self.assertEqual(path[i].control1,
                             2.0 * path[i].start - path[i - 1].control2)

    def test_s_without_previous_cubic_uses_current_point(self):
        # Leading S: no preceding C/S, so control1 is the current point.
        leading = parse_path('M 0 0 S 1 1 2 2')
        self.assertEqual(
            leading,
            Path(CubicBezier(0j, 0j, c(1, 1), c(2, 2))))

        # S after a plain line: same fallback.
        after_line = parse_path('M 0 0 L 1 0 S 2 1 3 0')
        self.assertEqual(
            after_line,
            Path(Line(0j, c(1, 0)),
                 CubicBezier(c(1, 0), c(1, 0), c(2, 1), c(3, 0))))

        # S immediately after Z (command state reset) also falls back.
        after_z = parse_path('M 0 0 C 0 1 1 1 2 0 Z S 1 1 2 2')
        self.assertEqual(after_z[-1].control1, after_z[-1].start)
        self.assertEqual(after_z[-1].start, 0j)

        # A new M subpath breaks the smooth-control chain; a relative s
        # translates its explicit control2/end from the new current point.
        after_m = parse_path('M 0 0 C 0 1 1 1 2 0 M 9 9 s 1 1 2 2')
        self.assertEqual(after_m[-1].control1, c(9, 9))
        self.assertEqual(after_m[-1].control2, c(10, 10))
        self.assertEqual(after_m[-1].end, c(11, 11))

    def test_t_reflects_previous_quadratic_control(self):
        # T at current (3, 0) after Q whose control is (1, 2):
        # reflected control = 2*(3,0) - (1,2) = (5, -2).
        path = parse_path('M 0 0 Q 1 2 3 0 T 7 0')
        self.assertEqual(
            path,
            Path(QuadraticBezier(0j, c(1, 2), c(3, 0)),
                 QuadraticBezier(c(3, 0), c(5, -2), c(7, 0))))
        self.assertEqual(path[1].control,
                         2.0 * path[1].start - path[0].control)

    def test_t_chain_reflects_previous_t_control(self):
        path = parse_path('M 0 0 Q 0 2 2 0 T 4 0 T 6 0')
        self.assertEqual(
            path,
            Path(QuadraticBezier(0j, c(0, 2), c(2, 0)),
                 QuadraticBezier(c(2, 0), c(4, -2), c(4, 0)),
                 QuadraticBezier(c(4, 0), c(4, 2), c(6, 0))))
        self.assertEqual(path[2].control,
                         2.0 * path[2].start - path[1].control)

    def test_t_without_previous_quadratic_uses_current_point(self):
        leading = parse_path('M 0 0 T 1 1')
        self.assertEqual(leading, Path(QuadraticBezier(0j, 0j, c(1, 1))))

        after_line = parse_path('M 0 0 L 1 0 T 3 0')
        self.assertEqual(
            after_line,
            Path(Line(0j, c(1, 0)),
                 QuadraticBezier(c(1, 0), c(1, 0), c(3, 0))))

    def test_relative_s_and_t_use_absolute_reflection(self):
        # Relative spellings must expand to exactly the same controls.
        self.assertEqual(
            parse_path('M 100 200 C 100 100 250 100 250 200 S 400 300 400 200'),
            parse_path('m 100 200 c 0 -100 150 -100 150 0 s 150 100 150 0'))
        self.assertEqual(
            parse_path('M 200 300 Q 400 50 600 300 T 1000 300'),
            parse_path('m 200 300 q 200 -250 400 0 t 400 0'))


# ---------------------------------------------------------------------------
# 4. The headline shorthand ambiguity: same endpoints, different shapes
# ---------------------------------------------------------------------------

class TestImplicitControlsChangeShape(unittest.TestCase):
    """Identical endpoint sequences can yield different curves because the
    implicit control point depends on the preceding command state."""

    def test_same_endpoints_different_inferred_control(self):
        # Both paths end their first segment at (3, 0) and feed the same
        # S arguments (control2=(5,-1), end=(7,0)).  The only difference
        # is the command history, which selects the S first control.
        via_s_after_c = parse_path('M 0 0 C 1 1 2 1 3 0 S 5 -1 7 0')
        via_s_after_l = parse_path('M 0 0 L 3 0 S 5 -1 7 0')

        smooth_c = via_s_after_c[1]
        smooth_l = via_s_after_l[1]

        # Same on-curve endpoint sequence ...
        self.assertEqual(smooth_c.start, smooth_l.start)
        self.assertEqual(smooth_c.end, smooth_l.end)
        # ... same explicitly supplied second control point ...
        self.assertEqual(smooth_c.control2, smooth_l.control2)
        # ... but different spec-derived first control points.
        self.assertEqual(smooth_c.control1, c(4, -1))
        self.assertEqual(smooth_l.control1, c(3, 0))
        self.assertNotEqual(smooth_c.control1, smooth_l.control1)

        # The two curves really do draw different shapes.  Hand-computed
        # Bernstein midpoints:
        #   after C: (P0 + 3P1 + 3P2 + P3)/8 = (37/8, -6/8)
        #   after L:                            = (34/8, -3/8)
        self.assertAlmostEqual(smooth_c.point(0.5), c(4.625, -0.75),
                               delta=1e-12)
        self.assertAlmostEqual(smooth_l.point(0.5), c(4.25, -0.375),
                               delta=1e-12)
        self.assertGreater(abs(smooth_c.point(0.5) - smooth_l.point(0.5)),
                           0.1)

    def test_shorthand_is_exactly_its_expanded_explicit_form(self):
        # The S spellings must be parse-equivalent to writing every
        # inferred control point out as an explicit C.
        expanded_after_c = parse_path('M 0 0 C 1 1 2 1 3 0 '
                                      'C 4 -1 5 -1 7 0')
        expanded_after_l = parse_path('M 0 0 L 3 0 '
                                      'C 3 0 5 -1 7 0')

        self.assertEqual(parse_path('M 0 0 C 1 1 2 1 3 0 S 5 -1 7 0'),
                         expanded_after_c)
        self.assertEqual(parse_path('M 0 0 L 3 0 S 5 -1 7 0'),
                         expanded_after_l)

        # Relative compact spellings carry the same meaning at the same
        # positions (deltas: S control2 (2,-1), end (4,0)).
        self.assertEqual(
            parse_path('M 0 0 c 1 1 2 1 3 0 s 2 -1 4 0'),
            expanded_after_c)
        self.assertEqual(
            parse_path('M 0 0 l 3 0 s 2 -1 4 0'),
            expanded_after_l)

    def test_t_same_endpoints_different_inferred_control(self):
        via_t_after_q = parse_path('M 0 0 Q 1 2 3 0 T 7 0')[1]
        via_t_after_l = parse_path('M 0 0 L 3 0 T 7 0')[1]
        self.assertEqual(via_t_after_q.start, via_t_after_l.start)
        self.assertEqual(via_t_after_q.end, via_t_after_l.end)
        self.assertEqual(via_t_after_q.control, c(5, -2))
        self.assertEqual(via_t_after_l.control, c(3, 0))
        self.assertNotEqual(via_t_after_q.point(0.5),
                            via_t_after_l.point(0.5))


# ---------------------------------------------------------------------------
# 5. Whole-segment geometry checked against the SVG definitions
# ---------------------------------------------------------------------------

class TestSegmentGeometry(unittest.TestCase):

    def test_quadratic_geometry_matches_bernstein(self):
        quad = parse_path('M 0 0 Q 0 2 2 0')[0]
        self.assertIsInstance(quad, QuadraticBezier)
        self.assertEqual(quad.start, 0j)
        self.assertEqual(quad.control, c(0, 2))
        self.assertEqual(quad.end, c(2, 0))

        # The control point (0,2) is off the curve; at t=1/2 the curve
        # passes through (0.5, 1): 0.5*(0,2) + 0.25*(2,0).
        self.assertAlmostEqual(quad.point(0.5), c(0.5, 1), delta=1e-12)
        for t in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            expected = quad_bernstein(0j, c(0, 2), c(2, 0), t)
            self.assertAlmostEqual(abs(quad.point(t) - expected), 0.0,
                                   delta=1e-12)

    def test_cubic_geometry_matches_bernstein(self):
        cubic = parse_path('M 0 0 C 0 1 1 1 2 0')[0]
        self.assertIsInstance(cubic, CubicBezier)
        self.assertEqual(cubic.control1, c(0, 1))
        self.assertEqual(cubic.control2, c(1, 1))
        self.assertEqual(cubic.end, c(2, 0))

        # Hand-computed midpoint: (3*1 + 3*1 + 2)/8 = 5/8 in x and
        # (3*1 + 3*1)/8 = 3/4 in y.
        self.assertAlmostEqual(cubic.point(0.5), c(0.625, 0.75),
                               delta=1e-12)
        for t in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            expected = cubic_bernstein(0j, c(0, 1), c(1, 1), c(2, 0), t)
            self.assertAlmostEqual(abs(cubic.point(t) - expected), 0.0,
                                   delta=1e-12)

    def test_arc_fields_endpoints_and_circle(self):
        # SVG spec example: relative horizontal + relative arc + close.
        path = parse_path('M 300 200 h-150 a150,150 0 1,0 150,-150 z')
        self.assertEqual(len(path), 3)
        self.assertIsInstance(path[0], Line)
        arc = path[1]
        self.assertIsInstance(arc, Arc)
        self.assertIsInstance(path[2], Line)  # Z closing segment

        self.assertEqual(arc.start, c(150, 200))
        self.assertEqual(arc.radius, c(150, 150))
        self.assertEqual(arc.rotation, 0.0)
        # The flag pair in "0 1,0" is large-arc=1, sweep=0.
        self.assertTrue(arc.large_arc)
        self.assertFalse(arc.sweep)
        self.assertEqual(arc.end, c(300, 50))
        self.assertEqual(path[2].start, c(300, 50))
        self.assertEqual(path[2].end, c(300, 200))

        # Endpoints and every sampled point lie on the radius-150 circle.
        # Arc.point reconstructs endpoints through its angle parameterisation,
        # so allow a few ulps of trigonometric noise.
        self.assertLessEqual(abs(arc.point(0.0) - arc.start), 1e-10)
        self.assertLessEqual(abs(arc.point(1.0) - arc.end), 1e-10)
        for k in range(17):
            t = k / 16.0
            self.assertAlmostEqual(abs(arc.point(t) - arc.center), 150.0,
                                   delta=1e-8)

    def test_arc_relative_and_absolute_endpoints_agree(self):
        relative = parse_path('M 275,175 v-150 a150,150 0 0,0 -150,150 z')
        absolute = parse_path('M 275,175 V 25 A 150,150 0 0,0 125,175 Z')
        self.assertEqual(relative, absolute)

    def test_zero_radius_arc_is_replaced_by_line(self):
        # Per SVG/browser behaviour a degenerate zero-radius arc is a line.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            path = parse_path('M 0 0 A 0 5 0 0 1 10 0')
        self.assertEqual(len(path), 1)
        self.assertIsInstance(path[0], Line)
        self.assertEqual(path[0].start, 0j)
        self.assertEqual(path[0].end, c(10, 0))
        self.assertTrue(any('zero radius' in str(w.message).lower()
                            for w in caught))


# ---------------------------------------------------------------------------
# 6. Subpath state and closure across commands
# ---------------------------------------------------------------------------

class TestSubpathStateAndClosure(unittest.TestCase):

    def test_moveto_starts_a_new_subpath(self):
        path = parse_path('M 0 0 L 1 0 M 10 10 L 20 10')
        self.assertEqual(len(path), 2)  # M itself adds no segment
        self.assertNotEqual(path[0].end, path[1].start)
        structure = subpath_structure(path)
        self.assertEqual([count for count, _, _, _ in structure], [1, 1])
        self.assertEqual(structure[0][1], 0j)
        self.assertEqual(structure[0][2], c(1, 0))
        self.assertEqual(structure[1][1], c(10, 10))
        self.assertEqual(structure[1][2], c(20, 10))
        self.assertEqual([closed for *_, closed in structure],
                         [False, False])

    def test_relative_moveto_continues_from_previous_current_point(self):
        path = parse_path('M 0 0 L 10 0 m 5 5 L 20 5')
        # The second m is relative to the end of the first subpath (10, 0).
        self.assertEqual(path[1].start, c(15, 5))
        self.assertEqual(path[1].end, c(20, 5))
        structure = subpath_structure(path)
        self.assertEqual(len(structure), 2)
        self.assertEqual(structure[1][1], c(15, 5))

    def test_close_appends_closing_line_to_subpath_start(self):
        path = parse_path('M 0 0 L 1 0 L 1 1 Z')
        self.assertEqual(len(path), 3)
        self.assertEqual(
            path,
            Path(Line(0j, c(1, 0)),
                 Line(c(1, 0), c(1, 1)),
                 Line(c(1, 1), 0j)))
        self.assertTrue(path._closed)
        self.assertTrue(path.iscontinuous())
        self.assertTrue(path.isclosed())

    def test_close_when_already_at_start_adds_no_segment(self):
        path = parse_path('M 0 0 L 1 0 L 0 0 Z')
        self.assertEqual(len(path), 2)
        self.assertEqual(path[-1].end, path[0].start)
        self.assertTrue(path._closed)
        self.assertTrue(path.isclosed())

    def test_close_resets_command_state(self):
        # A bare coordinate group after Z has no active command.
        with self.assertRaises(ValueError):
            parse_path('M 100 100 L 200 200 Z 100 200')

        # An explicit new M after Z starts a fresh subpath at its coords.
        path = parse_path('M 0 0 L 1 0 Z M 2 2 L 3 3')
        self.assertEqual(len(path), 3)
        self.assertEqual(path[1].end, 0j)          # Z closing line
        self.assertEqual(path[2].start, c(2, 2))  # new M subpath

        # A relative m after Z is measured from the subpath start that Z
        # restored the current point to.
        rel_after_z = parse_path('M 0 0 L 1 0 Z m 10 10 L 11 10')
        self.assertEqual(rel_after_z[2].start, c(10, 10))

    def test_each_subpath_keeps_its_own_closure(self):
        path = parse_path(
            'M 0 0 L 1 0 L 1 1 Z '
            'M 10 10 L 20 10 L 20 20 Z '
            'M 0 50 L 5 55')
        structure = subpath_structure(path)
        self.assertEqual([count for count, _, _, _ in structure],
                         [3, 3, 1])
        self.assertEqual([closed for *_, closed in structure],
                         [True, True, False])
        # Each closed subpath's final (Z-generated) segment returns to its
        # own moveto origin, not to the origin of the whole path.
        self.assertEqual(path[2].end, path[0].start)
        self.assertEqual(path[5].end, path[3].start)
        self.assertNotEqual(path[5].end, path[0].start)


# ---------------------------------------------------------------------------
# 7. Re-output (serialization) preserves curves and closure
# ---------------------------------------------------------------------------

class TestReoutputRoundTrip(unittest.TestCase):
    """Path.d() must re-emit d-strings that parse back to the same geometry."""

    ROUNDTRIP_D_STRINGS = [
        # Spec canonical closed triangle.
        'M 100 100 L 300 100 L 200 300 z',
        # Smooth cubic / smooth quadratic chains.
        'M100,200 C100,100 250,100 250,200 S400,300 400,200',
        'M200,300 Q400,50 600,300 T1000,300',
        # Spec arc examples with relative shorthand and Z.
        'M 300 200 h-150 a150,150 0 1,0 150,-150 z',
        'M275,175 v-150 a150,150 0 0,0 -150,150 z',
        # Implicit repetition.
        'M 0 0 L 1 2 3 4 5 6',
        'M 0 0 C 1.5 2.25 3.125 4.0625 6.5 6.25 7.75 8.5 9.0 10.0 '
        '12.25 12.5',
        # Packed arc flags from a real icon.
        'M 12 0a3.543 3.543 0 00-1.267 2.471A3.543 3.543 0 0012 0z',
        # Multiple closed subpaths and a relative-move subpath.
        'M 0 0 L 1 0 L 1 1 Z M 10 10 L 20 10 L 20 20 Z',
        'M 0 0 L 10 0 m 5 5 L 20 5',
        # H/V shorthand and mixed relative commands.
        'M 10 20 H 30 V 40 H -5 v 10',
        # Repeated arc groups.
        'M 0 0 A 5 5 0 0 1 10 0 A 5 5 0 0 0 20 0',
        # Mixed Q/T/S chain.
        'M 10 10 Q 20 -5 30 10 T 50 10 S 60 20 70 10',
        # Long S reflection chain.
        'M 0 0 C 1 1 2 1 3 0 S 4 -1 5 0 S 6 1 7 0',
        # Decimal-rich mixed path ending in a closed vertical edge.
        ('M 12.5 8.25 C 1.123456789 2.987654321 3.14159265358979 '
         '2.71828182845904 6.5 6.25 S 7.75 -1.5 9.0 10.0 '
         'Q 20.5 -5.25 30.25 10.0 T 50.75 10.0 L 40.0 20.0 '
         'H 12.5 V 3.0 Z'),
    ]

    def _roundtrip(self, d, **d_kwargs):
        original = parse_path(d)
        serialized = original.d(**d_kwargs)
        reparsed = parse_path(serialized)
        assert_same_geometry(self, original, reparsed)
        return original, serialized, reparsed

    def test_default_d_roundtrip_preserves_geometry(self):
        for d in self.ROUNDTRIP_D_STRINGS:
            with self.subTest(d=d):
                original, serialized, reparsed = self._roundtrip(d)
                self.assertTrue(serialized)
                assert_same_subpath_structure(self, original, reparsed)

    def test_relative_d_roundtrip_preserves_geometry(self):
        for d in self.ROUNDTRIP_D_STRINGS:
            with self.subTest(d=d):
                original, serialized, reparsed = self._roundtrip(d, rel=True)
                # d(rel=True) lower-cases every command letter.
                self.assertEqual(serialized, serialized.lower())
                self.assertTrue(serialized.lstrip().startswith('m'))
                assert_same_subpath_structure(self, original, reparsed)

    def test_smooth_shorthand_d_roundtrip_preserves_geometry(self):
        for d in self.ROUNDTRIP_D_STRINGS:
            with self.subTest(d=d):
                self._roundtrip(d, useSandT=True)

    def test_exact_absolute_strings_for_canonical_closed_path(self):
        path = parse_path('M 100 100 L 300 100 L 200 300 z')
        # Default output expands Z into the explicit closing line; all
        # coordinates are absolute and formatted with one decimal.
        self.assertEqual(
            path.d(),
            'M 100.0,100.0 L 300.0,100.0 L 200.0,300.0 L 100.0,100.0')
        # use_closed_attrib drops the generated closing segment and emits Z.
        self.assertEqual(
            path.d(use_closed_attrib=True),
            'M 100.0,100.0 L 300.0,100.0 L 200.0,300.0 Z')
        # Relative output expresses every segment as a delta and lower-cases.
        self.assertEqual(
            path.d(use_closed_attrib=True, rel=True),
            'm 100.0,100.0 l 200.0,0.0 l -100.0,200.0 z')

        # Each spelling re-parses to the original geometry exactly.
        for serialized in (path.d(),
                           path.d(use_closed_attrib=True),
                           path.d(use_closed_attrib=True, rel=True)):
            self.assertEqual(parse_path(serialized), path,
                             msg=serialized)

        # The Z spelling keeps the subpath closed.
        z_path = parse_path(path.d(use_closed_attrib=True))
        self.assertTrue(z_path.isclosed())
        self.assertEqual(z_path[-1].end, z_path[0].start)

    def test_implicit_repetition_is_expanded_on_output(self):
        path = parse_path('M 0 0 L 1 2 3 4')
        self.assertEqual(path.d(),
                         'M 0.0,0.0 L 1.0,2.0 L 3.0,4.0')
        self.assertEqual(parse_path(path.d()), path)

    def test_smooth_output_uses_s_and_t_when_reflection_holds(self):
        cubic_chain = parse_path(
            'M100,200 C100,100 250,100 250,200 S400,300 400,200')
        self.assertEqual(
            cubic_chain.d(useSandT=True),
            'M 100.0,200.0 C 100.0,100.0 250.0,100.0 250.0,200.0 '
            'S 400.0,300.0 400.0,200.0')
        self.assertEqual(parse_path(cubic_chain.d(useSandT=True)),
                         cubic_chain)

        quad_chain = parse_path('M200,300 Q400,50 600,300 T1000,300')
        self.assertEqual(
            quad_chain.d(useSandT=True),
            'M 200.0,300.0 Q 400.0,50.0 600.0,300.0 T 1000.0,300.0')
        self.assertEqual(parse_path(quad_chain.d(useSandT=True)),
                         quad_chain)

        # A non-reflection smooth join is not abbreviated to S.
        non_smooth = parse_path('M 0 0 C 0 1 1 1 2 0 C 2 5 3 5 4 0')
        output = non_smooth.d(useSandT=True)
        self.assertEqual(output.count(' C '), 2)
        self.assertNotIn(' S ', output)
        self.assertEqual(parse_path(output), non_smooth)

    def test_roundtrip_preserves_subpath_count_and_closure(self):
        d = ('M 0 0 L 1 0 L 1 1 Z '
             'M 10 10 L 20 10 L 20 20 Z '
             'M 0 50 L 5 55')
        path = parse_path(d)
        expected_structure = [
            (3, 0j, 0j, True),
            (3, c(10, 10), c(10, 10), True),
            (1, c(0, 50), c(5, 55), False),
        ]
        self.assertEqual(subpath_structure(path), expected_structure)

        for kwargs, move_letter in (({}, 'M '), ({'rel': True}, 'm ')):
            with self.subTest(kwargs=kwargs):
                serialized = path.d(**kwargs)
                reparsed = parse_path(serialized)
                assert_same_geometry(self, path, reparsed)
                assert_same_subpath_structure(self, path, reparsed)
                # One moveto per subpath: three subpaths survive output.
                self.assertEqual(serialized.count(move_letter), 3)
                structure = subpath_structure(reparsed)
                self.assertEqual([item[3] for item in structure],
                                 [True, True, False])
                # Both closed subpaths still return to their own origins.
                self.assertEqual(structure[0][2], structure[0][1])
                self.assertEqual(structure[1][2], structure[1][1])

    def test_roundtrip_of_relative_equivalence_table(self):
        # Every absolute/relative pair from the relative-coordinate tests
        # must survive an absolute and a relative re-output cycle.
        pairs = TestRelativeCoordinates.ABS_REL_PAIRS
        for absolute_d, relative_d in pairs:
            absolute_path = parse_path(absolute_d)
            relative_path = parse_path(relative_d)
            self.assertEqual(absolute_path, relative_path)
            for serialized in (absolute_path.d(),
                              absolute_path.d(rel=True),
                              relative_path.d(),
                              relative_path.d(rel=True)):
                with self.subTest(serialized=serialized):
                    assert_same_geometry(self, absolute_path,
                                         parse_path(serialized))


if __name__ == '__main__':
    unittest.main(verbosity=2)

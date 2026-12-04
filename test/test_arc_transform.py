"""Unit tests for the affine transformation of elliptical ``Arc`` segments.

An elliptical arc (per the SVG elliptical arc curve command) is fully
determined by:

* its two endpoints,
* its two radii and its ellipse rotation,
* its ``large_arc`` and ``sweep`` flags (which choose one of the four arcs
  joining the endpoints).

Applying a 2D affine transformation to such an arc must produce the geometric
*image* of the whole arc -- not merely a segment that joins the two
transformed endpoints.  Concretely, for every parameter value ``t`` and every
affine map ``T`` it must be true that

    transform(arc, T).point(t) == T(arc.point(t)),

and, because affine maps send tangent vectors through their linear part,

    transform(arc, T).unit_tangent(t) ~= T_linear(arc.unit_tangent(t)).

These tests check that property directly (using SVG arc semantics and 2D
affine geometry as the expected values), both for standalone ``Arc`` objects
and for arcs obtained by flattening transformed SVG document groups.  They
also check that equivalent layer-transform expressions give the same
geometry and that the inputs are left unmodified.

To run these tests (from the root svgpathtools directory):
    $ python -m unittest test.test_arc_transform
"""
from __future__ import division, absolute_import, print_function

import unittest

import numpy as np

# Internal dependencies
from svgpathtools import Arc, Line, Path, Document, parse_path, parse_transform
from svgpathtools.path import transform

# When an assert fails, show the full error message, don't truncate it.
unittest.util._MAX_LENGTH = 999999999

# Dense parameter grid: the midpoint samples are what distinguish a correctly
# oriented arc from the wrong one of the four SVG arc choices.
T_GRID = [k / 30.0 for k in range(31)]
POINT_TOL = 1e-8
TANGENT_TOL = 1e-6
ELLIPSE_TOL = 1e-7


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def apply_affine(tf, z):
    """Apply the 3x3 homogeneous matrix ``tf`` to the point ``z``."""
    w = tf.dot(np.array([[z.real], [z.imag], [1.0]]))
    return complex(w.item(0), w.item(1))


def apply_linear(tf, z):
    """Apply the linear (2x2) part of ``tf`` to the vector ``z``."""
    w = tf[:2, :2].dot(np.array([[z.real], [z.imag]]))
    return complex(w.item(0), w.item(1))


def ellipse_quadratic_form(arc):
    """Return the symmetric matrix ``Q`` of the arc's underlying ellipse.

    A point ``p`` lies on the (untransformed) ellipse, whose center is
    ``arc.center``, iff ``(p - c)^T Q (p - c) = 1``.
    """
    phi = np.radians(arc.rotation)
    c, s = np.cos(phi), np.sin(phi)
    rx, ry = arc.radius.real, arc.radius.imag
    # Rotation matrix taking the ellipse's own frame to the xy-plane.
    rot = np.array([[c, -s], [s, c]])
    diag = np.diag([1.0 / rx ** 2, 1.0 / ry ** 2])
    return rot.dot(diag).dot(rot.T)


def image_quadratic_form(arc, tf):
    """Quadratic form matrix of the transformed ellipse.

    If ``C`` is the original ellipse matrix and ``A`` is the linear part of
    the affine map, the image ellipse satisfies
    ``(p' - c')^T A^{-T} C A^{-1} (p' - c') = 1``.
    """
    inv_a = np.linalg.inv(tf[:2, :2])
    return inv_a.T.dot(ellipse_quadratic_form(arc)).dot(inv_a)


def as_point_array(z):
    return np.array([z.real, z.imag], dtype=float)


# ---------------------------------------------------------------------------
# Arc fixtures: the four SVG flag combinations on two different ellipses.
# ---------------------------------------------------------------------------
def _rotated_ellipse_point(center, rx, ry, rotation_deg, angle_deg):
    """Point at ``angle_deg`` on a rotated ellipse (ellipse-frame angle)."""
    phi = np.radians(rotation_deg)
    u = np.radians(angle_deg)
    rot = np.array([[np.cos(phi), -np.sin(phi)],
                    [np.sin(phi), np.cos(phi)]])
    xy = rot.dot(np.array([rx * np.cos(u), ry * np.sin(u)]))
    return complex(center.real + xy[0], center.imag + xy[1])


def make_arc_fixtures():
    # Axis-aligned ellipse, modest radii, short CCW arc.
    small = Arc(start=10 + 20j, radius=30 + 20j, rotation=0.0,
                large_arc=False, sweep=True, end=50 + 35j)
    # Rotated ellipse, large CW arc spanning exactly a semicircle (the
    # large_arc flag is geometrically degenerate at 180 degrees).
    semicircle_rotated = Arc(start=120 - 40j, radius=60 + 25j, rotation=35.0,
                             large_arc=True, sweep=False, end=30 + 90j)
    # Rotated ellipse, short CW arc.
    short_rotated = Arc(start=-70 + 10j, radius=45 + 18j, rotation=-50.0,
                        large_arc=False, sweep=False, end=-20 - 60j)
    # Axis-aligned circle-like ellipse, large CCW arc spanning 270 degrees.
    large_circle = Arc(start=0 + 50j, radius=50 + 50j, rotation=0.0,
                       large_arc=True, sweep=True, end=50 + 0j)
    # A genuine 270-degree large arc on a *rotated* ellipse: this is the
    # non-degenerate case in which a wrong large_arc choice would fit the
    # endpoints but trace the complementary (90-degree) arc.
    center = 60 - 20j
    rrx, rry, rot = 40.0, 18.0, 35.0
    p_start = _rotated_ellipse_point(center, rrx, rry, rot, 20.0)
    p_end = _rotated_ellipse_point(center, rrx, rry, rot, 290.0)
    large_rotated = Arc(p_start, complex(rrx, rry), rot,
                        large_arc=True, sweep=True, end=p_end)
    return [small, semicircle_rotated, short_rotated, large_circle,
            large_rotated]


# A representative collection of *composite* affine maps.  Each one is a
# product of SVG-style primitives (translations, rotations, non-uniform
# scales, skews).  Both orientation-preserving (det > 0) and
# orientation-reversing (det < 0) maps are included.
def rotation_matrix(angle_deg, center=(0.0, 0.0)):
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    x, y = center
    return np.array([
        [c, -s, x - x * c + y * s],
        [s, c, y - x * s - y * c],
        [0.0, 0.0, 1.0],
    ])


def translation_matrix(tx, ty):
    return np.array([[1.0, 0.0, tx],
                     [0.0, 1.0, ty],
                     [0.0, 0.0, 1.0]])


def scale_matrix(sx, sy):
    return np.array([[sx, 0.0, 0.0],
                     [0.0, sy, 0.0],
                     [0.0, 0.0, 1.0]])


def skew_x_matrix(angle_deg):
    return np.array([[1.0, np.tan(np.radians(angle_deg)), 0.0],
                     [0.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]])


def make_transform_matrices():
    # Rotation about an arbitrary point: T * R * T^{-1}.
    rotate_about = rotation_matrix(37.0, center=(110.0, -65.0))

    # Non-uniform scale followed by a translation (ellipses stay ellipses,
    # but the axes are generally re-oriented).
    scaled = translation_matrix(25.0, -40.0).dot(scale_matrix(2.0, 0.5))

    # Rotation composed with a horizontal shear.
    rotated_shear = rotation_matrix(-25.0).dot(skew_x_matrix(15.0))

    # Orientation-reversing map (a reflection + non-uniform scale + shear):
    # the sweep flag must flip.
    mirrored = (rotation_matrix(70.0)
                .dot(scale_matrix(-1.5, 0.8))
                .dot(skew_x_matrix(10.0)))

    # A rotation/shear composition with a *positive* determinant (so sweep
    # must be preserved) whose diagonal product a*d is negative.  The sweep
    # decision must follow det(A), not the sign of a*d.
    det_positive_ad_negative = rotation_matrix(120.0).dot(skew_x_matrix(60.0))

    # Full chain: translate, rotate about a point, non-uniform scale, skew.
    full_chain = (translation_matrix(-30.0, 55.0)
                  .dot(rotate_about)
                  .dot(scale_matrix(1.2, 0.7))
                  .dot(skew_x_matrix(-8.0)))

    matrices = [
        rotation_matrix(45.0),
        rotate_about,
        scaled,
        rotated_shear,
        mirrored,
        det_positive_ad_negative,
        full_chain,
    ]
    # Sanity: none of the linear parts are singular, and the dedicated
    # heuristic matrix really has det(A) > 0 while a*d < 0.
    for tf in matrices:
        assert abs(np.linalg.det(tf[:2, :2])) > 1e-9
    heuristic = matrices[5]
    assert np.linalg.det(heuristic[:2, :2]) > 0.0
    assert heuristic[0, 0] * heuristic[1, 1] < 0.0
    return matrices


class ArcTransformTestBase(unittest.TestCase):
    """Shared assertions comparing an arc with its expected affine image."""

    def assertArcIsAffineImage(self, arc, transformed, tf,
                               point_tol=POINT_TOL, tangent_tol=TANGENT_TOL):
        # The arc must remain an Arc for these non-singular affine maps.
        self.assertIsInstance(
            transformed, Arc,
            msg="Non-singular affine map must map an elliptical arc to an "
                "Arc, got {} for {}".format(type(transformed), arc))

        # -- Endpoint geometry: transformed endpoints match exactly. --
        self.assertAlmostEqual(transformed.start.real,
                               apply_affine(tf, arc.start).real,
                               delta=point_tol)
        self.assertAlmostEqual(transformed.start.imag,
                               apply_affine(tf, arc.start).imag,
                               delta=point_tol)
        self.assertAlmostEqual(transformed.end.real,
                               apply_affine(tf, arc.end).real,
                               delta=point_tol)
        self.assertAlmostEqual(transformed.end.imag,
                               apply_affine(tf, arc.end).imag,
                               delta=point_tol)

        # -- Whole-curve geometry: every sample point of the transformed arc
        # lies on the transformed arc's underlying ellipse AND equals the
        # image of the corresponding original point.  The second condition
        # cannot be satisfied by merely joining the correct endpoints with
        # the wrong arc. --
        q_image = image_quadratic_form(arc, tf)
        image_center = as_point_array(apply_affine(tf, arc.center))
        scale = max(1.0, np.linalg.norm(image_center))
        for t in T_GRID:
            expected = apply_affine(tf, arc.point(t))
            actual = transformed.point(t)
            self.assertAlmostEqual(
                actual.real, expected.real, delta=point_tol * scale,
                msg="x mismatch at t={} for arc {}\nwith tf=\n{}".format(
                    t, arc, tf))
            self.assertAlmostEqual(
                actual.imag, expected.imag, delta=point_tol * scale,
                msg="y mismatch at t={} for arc {}\nwith tf=\n{}".format(
                    t, arc, tf))

            # The point must also satisfy the implicit ellipse equation of
            # the image ellipse (independent check of the radii/rotation
            # parameters produced by the transform).
            delta = as_point_array(actual) - image_center
            ellipse_residual = delta.dot(q_image).dot(delta) - 1.0
            self.assertAlmostEqual(
                ellipse_residual, 0.0,
                delta=ELLIPSE_TOL * max(1.0, scale ** 2),
                msg="point off the image ellipse at t={} for arc {}".format(
                    t, arc))

        # -- Travel direction: tangents are mapped through the linear part.
        # A wrong sweep flag produces the wrong tangent (and wrong interior
        # points), so this guards the arc orientation. --
        for t in T_GRID:
            original_tangent = arc.unit_tangent(t)
            expected_tangent = apply_linear(tf, original_tangent)
            expected_tangent /= abs(expected_tangent)
            actual_tangent = transformed.unit_tangent(t)
            self.assertAlmostEqual(
                actual_tangent.real, expected_tangent.real,
                delta=tangent_tol,
                msg="tangent x mismatch at t={} for arc {}".format(t, arc))
            self.assertAlmostEqual(
                actual_tangent.imag, expected_tangent.imag,
                delta=tangent_tol,
                msg="tangent y mismatch at t={} for arc {}".format(t, arc))

        # -- SVG sweep semantics: orientation-reversing maps flip sweep,
        # orientation-preserving maps keep it; large_arc is unchanged. --
        expected_sweep = (arc.sweep if np.linalg.det(tf[:2, :2]) > 0
                          else not arc.sweep)
        self.assertEqual(
            transformed.sweep, expected_sweep,
            msg="sweep flag not adjusted for determinant sign for arc "
                "{}".format(arc))
        self.assertEqual(transformed.large_arc, arc.large_arc)


class TestStandaloneArcTransform(ArcTransformTestBase):
    """Affine transformation of independently constructed Arc objects."""

    def setUp(self):
        self.arcs = make_arc_fixtures()
        self.matrices = make_transform_matrices()

    def test_arc_is_geometric_image_under_affine_maps(self):
        for arc in self.arcs:
            for tf in self.matrices:
                transformed = transform(arc, tf)
                self.assertArcIsAffineImage(arc, transformed, tf)

    def test_orientation_reversing_map_flips_sweep_only(self):
        # Reflection across the x-axis: (x, y) -> (x, -y)
        reflect = scale_matrix(1.0, -1.0)
        for arc in self.arcs:
            transformed = transform(arc, reflect)
            self.assertIsInstance(transformed, Arc)
            self.assertNotEqual(transformed.sweep, arc.sweep)
            self.assertEqual(transformed.large_arc, arc.large_arc)
            self.assertArcIsAffineImage(arc, transformed, reflect)

    def test_sweep_follows_determinant_not_diagonal_product(self):
        # Regression test for the sweep-flag decision.  Orientation is
        # governed by det(A): an orientation-preserving map (det > 0) must
        # keep the sweep even when its diagonal product a*d is negative.
        tf = np.array([[1.0, 2.0, 7.0],
                       [-1.0, -1.0, -3.0],
                       [0.0, 0.0, 1.0]])
        self.assertGreater(np.linalg.det(tf[:2, :2]), 0.0)
        self.assertLess(tf[0, 0] * tf[1, 1], 0.0)
        # An axis-aligned arc isolates the flag logic from the rotation math.
        arc = Arc(start=10 + 20j, radius=30 + 20j, rotation=0.0,
                  large_arc=False, sweep=True, end=50 + 35j)
        transformed = transform(arc, tf)
        self.assertIsInstance(transformed, Arc)
        self.assertEqual(transformed.sweep, arc.sweep)
        self.assertEqual(transformed.large_arc, arc.large_arc)
        self.assertArcIsAffineImage(arc, transformed, tf)

    def test_nonuniform_scale_of_rotated_arc_keeps_image_geometry(self):
        # Regression test for double-counting the source ellipse rotation.
        # For an axis-aligned non-uniform scale the image-ellipse rotation
        # must come solely from the eigendecomposition of A^{-T} Q A^{-1};
        # adding the source rotation again rotates the ellipse twice.
        tf = scale_matrix(2.0, 0.5)
        arc = self.arcs[-1]  # the genuine 270-degree rotated large arc
        self.assertNotEqual(arc.rotation, 0.0)
        transformed = transform(arc, tf)
        self.assertIsInstance(transformed, Arc)
        self.assertArcIsAffineImage(arc, transformed, tf)
        # Independent check against the explicitly computed image ellipse.
        inv_a = np.linalg.inv(tf[:2, :2])
        q_image = inv_a.T.dot(ellipse_quadratic_form(arc)).dot(inv_a)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (q_image + q_image.T))
        expected_rotation = np.degrees(
            np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
        self.assertAlmostEqual(
            transformed.rotation, expected_rotation, delta=1e-6)
        self.assertAlmostEqual(
            transformed.radius.real, 1.0 / np.sqrt(eigvals[0]), delta=1e-6)
        self.assertAlmostEqual(
            transformed.radius.imag, 1.0 / np.sqrt(eigvals[1]), delta=1e-6)

    def test_rigid_motion_preserves_radii_and_length(self):
        # A rigid motion (rotation + translation) must preserve the radii
        # and the arc length exactly.
        rigid = translation_matrix(100.0, -250.0).dot(
            rotation_matrix(-63.0, center=(40.0, 40.0)))
        for arc in self.arcs:
            transformed = transform(arc, rigid)
            self.assertIsInstance(transformed, Arc)
            self.assertAlmostEqual(transformed.radius.real, arc.radius.real,
                                   delta=POINT_TOL)
            self.assertAlmostEqual(transformed.radius.imag, arc.radius.imag,
                                   delta=POINT_TOL)
            self.assertAlmostEqual(transformed.length(), arc.length(),
                                   delta=1e-6)
            self.assertArcIsAffineImage(arc, transformed, rigid)

    def test_uniform_scale_scales_radii_and_center(self):
        s = 2.5
        tf = translation_matrix(15.0, -8.0).dot(scale_matrix(s, s))
        for arc in self.arcs:
            transformed = transform(arc, tf)
            self.assertIsInstance(transformed, Arc)
            self.assertAlmostEqual(transformed.radius.real,
                                   s * arc.radius.real, delta=POINT_TOL)
            self.assertAlmostEqual(transformed.radius.imag,
                                   s * arc.radius.imag, delta=POINT_TOL)
            expected_center = apply_affine(tf, arc.center)
            self.assertAlmostEqual(transformed.center.real,
                                   expected_center.real, delta=POINT_TOL)
            self.assertAlmostEqual(transformed.center.imag,
                                   expected_center.imag, delta=POINT_TOL)
            self.assertArcIsAffineImage(arc, transformed, tf)

    def test_identity_matrix_returns_equivalent_arc(self):
        identity = np.identity(3)
        for arc in self.arcs:
            self.assertEqual(transform(arc, identity), arc)

    def test_equivalent_transform_expressions_give_same_geometry(self):
        # The same affine map expressed in different ways must produce the
        # same geometric arc (rotation about a point vs. its explicit
        # T*R*T^{-1} decomposition).
        cx, cy, angle = 130.0, -55.0, 48.0
        explicit = rotation_matrix(angle, center=(cx, cy))
        decomposed = (translation_matrix(cx, cy)
                      .dot(rotation_matrix(angle))
                      .dot(translation_matrix(-cx, -cy)))
        np.testing.assert_allclose(explicit, decomposed, atol=1e-12)

        for arc in self.arcs:
            arc_a = transform(arc, explicit)
            arc_b = transform(arc, decomposed)
            self.assertIsInstance(arc_a, Arc)
            self.assertIsInstance(arc_b, Arc)
            # Same SVG arc parameters (up to floating point rounding).
            self.assertAlmostEqual(arc_a.radius.real, arc_b.radius.real,
                                   delta=POINT_TOL)
            self.assertAlmostEqual(arc_a.radius.imag, arc_b.radius.imag,
                                   delta=POINT_TOL)
            self.assertAlmostEqual(arc_a.rotation, arc_b.rotation,
                                   delta=POINT_TOL)
            self.assertEqual(arc_a.sweep, arc_b.sweep)
            self.assertEqual(arc_a.large_arc, arc_b.large_arc)
            # And identical sampled geometry.
            for t in T_GRID:
                self.assertAlmostEqual(arc_a.point(t).real,
                                       arc_b.point(t).real, delta=POINT_TOL)
                self.assertAlmostEqual(arc_a.point(t).imag,
                                       arc_b.point(t).imag, delta=POINT_TOL)

    def test_transform_does_not_modify_input_arc(self):
        arc = make_arc_fixtures()[1]
        snapshot = arc.apoints()
        center_before = arc.center
        theta_before, delta_before = arc.theta, arc.delta
        tf = make_transform_matrices()[-1]
        transform(arc, tf)
        # The input segment must be untouched.
        self.assertEqual(arc.apoints(), snapshot)
        self.assertEqual(arc.center, center_before)
        self.assertEqual(arc.theta, theta_before)
        self.assertEqual(arc.delta, delta_before)


class TestTransformedPathOfArcs(ArcTransformTestBase):
    """Arcs embedded in a multi-segment Path (endpoint joints must hold)."""

    def setUp(self):
        self.arc1 = Arc(start=10 + 20j, radius=30 + 20j, rotation=15.0,
                        large_arc=False, sweep=True, end=60 + 70j)
        self.line = Line(start=60 + 70j, end=110 + 40j)
        self.arc2 = Arc(start=110 + 40j, radius=40 + 15j, rotation=-25.0,
                        large_arc=True, sweep=False, end=150 + 120j)
        self.path = Path(self.arc1, self.line, self.arc2)
        self.matrices = make_transform_matrices()

    def test_segments_are_jointly_transformed(self):
        for tf in self.matrices:
            transformed = transform(self.path, tf)
            self.assertEqual(len(transformed), 3)
            self.assertIsInstance(transformed[0], Arc)
            self.assertIsInstance(transformed[1], Line)
            self.assertIsInstance(transformed[2], Arc)

            # Endpoint joints must remain exactly connected.
            self.assertEqual(transformed[0].end, transformed[1].start)
            self.assertEqual(transformed[1].end, transformed[2].start)
            self.assertEqual(
                transformed.start, apply_affine(tf, self.path.start))
            self.assertEqual(
                transformed.end, apply_affine(tf, self.path.end))

            # Each arc is the true geometric image of its source arc.
            self.assertArcIsAffineImage(self.arc1, transformed[0], tf)
            self.assertArcIsAffineImage(self.arc2, transformed[2], tf)

            # The line segment is the affine image too.
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                expected = apply_affine(tf, self.line.point(t))
                actual = transformed[1].point(t)
                self.assertAlmostEqual(actual.real, expected.real,
                                       delta=POINT_TOL)
                self.assertAlmostEqual(actual.imag, expected.imag,
                                       delta=POINT_TOL)

    def test_transform_does_not_modify_input_path(self):
        tf = make_transform_matrices()[-2]
        before = [seg.apoints() if isinstance(seg, Arc) else
                  (seg.start, seg.end) for seg in self.path]
        transform(self.path, tf)
        after = [seg.apoints() if isinstance(seg, Arc) else
                 (seg.start, seg.end) for seg in self.path]
        self.assertEqual(before, after)
        self.assertTrue(self.path.iscontinuous())


# ---------------------------------------------------------------------------
# Document / group-flattening level tests
# ---------------------------------------------------------------------------
def make_grouped_arc_svg(outer_transform, inner_transform, path_d):
    return "\n".join([
        '<svg width="400" height="400" '
        'xmlns="http://www.w3.org/2000/svg">',
        '  <g id="outer" transform="{}">'.format(outer_transform),
        '    <g id="inner" transform="{}">'.format(inner_transform),
        '      <path id="slot" d="{}"/>'.format(path_d),
        '    </g>',
        '  </g>',
        '</svg>',
    ])


class TestGroupedArcDocument(ArcTransformTestBase):
    """Arcs expanded from SVG document groups with composite transforms."""

    # A path made of two arcs joined by a line (mirrors the negative-scale
    # fixture shape but with explicit, hand-checkable coordinates).
    PATH_D = ("M 10 20 A 30 20 15 0 1 60 70 "
              "L 110 40 "
              "A 40 15 -25 1 0 150 120")

    def setUp(self):
        self.reference_path = parse_path(self.PATH_D)
        self.assertEqual(len(self.reference_path), 3)
        self.outer = "translate(40 -25) rotate(20) scale(1.5 0.8)"
        self.inner = "skewX(-10) translate(5 12)"
        self.svg = make_grouped_arc_svg(
            self.outer, self.inner, self.PATH_D)

    def test_flattened_group_arcs_match_affine_geometry(self):
        doc = Document.from_svg_string(self.svg)
        paths = doc.paths()
        self.assertEqual(len(paths), 1)
        flattened = paths[0]
        self.assertEqual(len(flattened), 3)

        expected_tf = (parse_transform(self.outer)
                       .dot(parse_transform(self.inner)))

        arc0, line, arc2 = flattened
        self.assertIsInstance(arc0, Arc)
        self.assertIsInstance(line, Line)
        self.assertIsInstance(arc2, Arc)

        # Group expansion applies the composed transform, including joints.
        self.assertEqual(arc0.end, line.start)
        self.assertEqual(line.end, arc2.start)

        self.assertArcIsAffineImage(self.reference_path[0], arc0, expected_tf)
        self.assertArcIsAffineImage(self.reference_path[2], arc2, expected_tf)

        # Every segment, at its own local parameter t, must equal the affine
        # image of the corresponding source segment.  (A per-segment mapping
        # is required: Path.point() uses arc-length fractions, which a
        # non-similarity affine map does not preserve.)
        for source_seg, flat_seg in zip(self.reference_path, flattened):
            self.assertEqual(type(source_seg), type(flat_seg))
            for t in (0.0, 0.17, 0.33, 0.5, 0.67, 0.83, 1.0):
                expected = apply_affine(expected_tf, source_seg.point(t))
                actual = flat_seg.point(t)
                self.assertAlmostEqual(actual.real, expected.real,
                                       delta=1e-7)
                self.assertAlmostEqual(actual.imag, expected.imag,
                                       delta=1e-7)

        # The flattened path's two global endpoints are the transformed
        # global endpoints, and its joints stay connected.
        self.assertEqual(flattened.start,
                         apply_affine(expected_tf, self.reference_path.start))
        self.assertEqual(flattened.end,
                         apply_affine(expected_tf, self.reference_path.end))
        self.assertTrue(flattened.iscontinuous())

    def test_equivalent_layer_transforms_flatten_to_same_geometry(self):
        # Decompose rotate(20 100 100) into translate*rotate*translate and
        # check both expressions flatten to the same arc geometry.
        angle = 20.0
        rotate_about = "rotate({} 100 100)".format(angle)
        decomposed = ("translate(100 100) rotate({}) "
                      "translate(-100 -100)".format(angle))

        doc_a = Document.from_svg_string(
            make_grouped_arc_svg(rotate_about, "scale(1 -1)", self.PATH_D))
        doc_b = Document.from_svg_string(
            make_grouped_arc_svg(decomposed, "scale(1 -1)", self.PATH_D))

        flat_a = doc_a.paths()[0]
        flat_b = doc_b.paths()[0]
        self.assertEqual(len(flat_a), len(flat_b))
        for seg_a, seg_b in zip(flat_a, flat_b):
            self.assertEqual(type(seg_a), type(seg_b))
            if isinstance(seg_a, Arc):
                self.assertEqual(seg_a.sweep, seg_b.sweep)
                self.assertEqual(seg_a.large_arc, seg_b.large_arc)
                self.assertAlmostEqual(seg_a.radius.real, seg_b.radius.real,
                                       delta=1e-8)
                self.assertAlmostEqual(seg_a.radius.imag, seg_b.radius.imag,
                                       delta=1e-8)
            for t in T_GRID:
                self.assertAlmostEqual(
                    seg_a.point(t).real, seg_b.point(t).real, delta=1e-8)
                self.assertAlmostEqual(
                    seg_a.point(t).imag, seg_b.point(t).imag, delta=1e-8)

    def test_flattening_leaves_document_and_source_path_unmodified(self):
        svg_before = self.svg
        reference_snapshot = [
            seg.apoints() for seg in self.reference_path
            if isinstance(seg, Arc)
        ]
        doc = Document.from_svg_string(self.svg)
        doc.paths()  # flattening must not mutate the DOM

        # The serialized document keeps the original transform attributes.
        serialized = repr(doc)
        self.assertIn(self.outer, serialized)
        self.assertIn(self.inner, serialized)
        self.assertIn(self.PATH_D, serialized)
        self.assertEqual(svg_before, self.svg)

        # The independently parsed input path is also untouched.
        reference_after = [
            seg.apoints() for seg in self.reference_path
            if isinstance(seg, Arc)
        ]
        self.assertEqual(reference_snapshot, reference_after)

    def test_negative_scale_group_flips_sweep_but_keeps_geometry(self):
        # The scale(1,-1) case from the repository fixture: the y-axis
        # reflection reverses orientation, so every arc's sweep must flip
        # while the points remain the exact affine image.
        reflection = scale_matrix(1.0, -1.0)
        doc = Document.from_svg_string(make_grouped_arc_svg(
            "scale(1,-1)", "", self.PATH_D))
        flattened = doc.paths()[0]
        for source_seg, flat_seg in zip(self.reference_path, flattened):
            if isinstance(source_seg, Arc):
                self.assertIsInstance(flat_seg, Arc)
                self.assertNotEqual(flat_seg.sweep, source_seg.sweep)
                self.assertEqual(flat_seg.large_arc, source_seg.large_arc)
                self.assertArcIsAffineImage(
                    source_seg, flat_seg, reflection)
            else:
                self.assertEqual(
                    flat_seg.start,
                    apply_affine(reflection, source_seg.start))
                self.assertEqual(
                    flat_seg.end,
                    apply_affine(reflection, source_seg.end))


if __name__ == '__main__':
    unittest.main()

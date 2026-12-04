# External dependencies
from __future__ import division, absolute_import, print_function

import copy
import random
import unittest

import numpy as np

# Internal dependencies
from svgpathtools import (
    Line,
    QuadraticBezier,
    CubicBezier,
    Arc,
    Path,
)
from svgpathtools.splitting import (
    Provenance,
    TracedSegment,
    TracedPath,
    CutPoint,
    SplitResult,
    SplitError,
    split_path,
    split_segment,
    recut,
)

TOL = 1e-7
PARAM_TOL = 1e-9


def mixed_open_path():
    return Path(
        Line(0 + 0j, 10 + 0j),
        QuadraticBezier(10 + 0j, 15 + 5j, 10 + 10j),
        CubicBezier(10 + 10j, 5 + 15j, 15 + 20j, 0 + 20j),
    )


def square_path():
    return Path(
        Line(0 + 0j, 10 + 0j),
        Line(10 + 0j, 10 + 10j),
        Line(10 + 10j, 0 + 10j),
        Line(0 + 10j, 0 + 0j),
    )


def assert_geometry_matches_original(test, original, result):
    """Every original segment point must be reproduced by some fragment."""
    reconstructed = result.reconstruct()
    test.assertAlmostEqual(
        reconstructed.length(), original.length(), delta=TOL
    )
    # Fragment joins are continuous up to floating-point noise.
    for index in range(len(reconstructed) - 1):
        test.assertLess(
            abs(reconstructed[index].end - reconstructed[index + 1].start),
            TOL,
        )
    for seg_index, segment in enumerate(original):
        for t in np.linspace(0.0, 1.0, 25):
            target = segment.point(t)
            _fragment, traced, local_u = result.locate_segment(seg_index, t)
            test.assertAlmostEqual(traced.point(local_u), target, delta=TOL)


class ProvenanceTest(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            Provenance(0, 0.8, 0.2)
        with self.assertRaises(ValueError):
            Provenance(0, -0.1, 0.5)
        with self.assertRaises(ValueError):
            Provenance(0, 0.5, 1.2)

    def test_parameter_mapping(self):
        prov = Provenance(2, 0.25, 0.75)
        self.assertEqual(prov.local_to_source(0.0), 0.25)
        self.assertEqual(prov.local_to_source(1.0), 0.75)
        self.assertAlmostEqual(prov.local_to_source(0.5), 0.5)
        self.assertAlmostEqual(prov.source_to_local(0.5), 0.5)
        self.assertEqual(prov.source_to_local(0.25), 0.0)
        self.assertEqual(prov.source_to_local(0.75), 1.0)

    def test_compose_points_at_original_outline(self):
        # A piece covering [0.2, 0.8] of the original segment.
        outer = Provenance(3, 0.2, 0.8)
        # A sub-piece covering the first half of that piece.
        inner = Provenance(3, 0.0, 0.5)
        composed = outer.compose(inner)
        self.assertEqual(composed.segment_index, 3)
        self.assertAlmostEqual(composed.t0, 0.2)
        self.assertAlmostEqual(composed.t1, 0.5)
        # Composition must not depend on the inner segment index.
        inner_other = Provenance(99, 0.0, 0.5)
        self.assertEqual(outer.compose(inner_other), composed)

    def test_equality_and_hash(self):
        self.assertEqual(Provenance(1, 0.1, 0.4), Provenance(1, 0.1, 0.4))
        self.assertEqual(hash(Provenance(1, 0.1, 0.4)),
                         hash(Provenance(1, 0.1, 0.4)))
        self.assertNotEqual(Provenance(1, 0.1, 0.4), Provenance(2, 0.1, 0.4))


class BasicSplitTest(unittest.TestCase):
    def test_open_polyline_cut_into_three(self):
        outline = Path(
            Line(0 + 0j, 10 + 0j),
            Line(10 + 0j, 10 + 10j),
            Line(10 + 10j, 0 + 10j),
        )
        cutter = Line(5 - 5j, 5 + 15j)
        result = split_path(outline, cutter)
        self.assertIsInstance(result, SplitResult)
        self.assertEqual(len(result.fragments), 3)
        self.assertEqual(len(result.cut_points), 2)
        assert_geometry_matches_original(self, outline, result)

    def test_returns_traced_paths_and_plain_paths(self):
        result = split_path(mixed_open_path(), Line(7 - 5j, 7 + 25j))
        for fragment in result.fragments:
            self.assertIsInstance(fragment, TracedPath)
            for traced in fragment:
                self.assertIsInstance(traced, TracedSegment)
                self.assertIsInstance(traced.provenance, Provenance)
        plain = result.paths()
        self.assertTrue(all(type(path) is Path for path in plain))

    def test_single_line_cutter_accepted(self):
        outline = Path(Line(0 + 0j, 10 + 0j))
        result = split_path(outline, Line(5 - 1j, 5 + 1j))
        self.assertEqual(len(result.fragments), 2)

    def test_empty_cutter_list_leaves_one_fragment(self):
        outline = mixed_open_path()
        result = split_path(outline, [])
        self.assertEqual(len(result.fragments), 1)
        assert_geometry_matches_original(self, outline, result)

    def test_cut_point_records_both_parameter_sides(self):
        outline = Path(Line(0 + 0j, 10 + 0j))
        cutter = Line(5 - 5j, 5 + 5j)
        result = split_path(outline, cutter)
        cut = result.cut_points[0]
        self.assertIsInstance(cut, CutPoint)
        self.assertEqual(cut.segment_index, 0)
        self.assertAlmostEqual(cut.segment_t, 0.5)
        self.assertEqual(cut.cutter_index, 0)
        self.assertAlmostEqual(cut.cutter_t, 0.5)
        self.assertAlmostEqual(
            outline[cut.segment_index].point(cut.segment_t),
            cutter.point(cut.cutter_t),
        )

    def test_multiple_cutters(self):
        cubic = CubicBezier(0 + 0j, 20 + 10j, -10 + 10j, 10 + 0j)
        cutters = [Line(x - 5j, x + 5j) for x in (2, 5, 8)]
        result = split_path(Path(cubic), cutters)
        self.assertEqual(len(result.fragments), len(result.cut_points) + 1)
        # Every cutter index that produced a cut is represented.
        seen_cutters = {cp.cutter_index for cp in result.cut_points}
        self.assertTrue(seen_cutters.issubset({0, 1, 2}))


class GeometryPreservationTest(unittest.TestCase):
    def test_curve_types_are_preserved(self):
        outline = mixed_open_path()
        result = split_path(outline, Line(7 - 5j, 7 + 25j))
        for fragment in result.fragments:
            for traced in fragment:
                original = outline[traced.provenance.segment_index]
                self.assertIs(type(traced.segment), type(original))

    def test_geometry_preserved_mixed(self):
        outline = mixed_open_path()
        result = split_path(outline, Line(7 - 5j, 7 + 25j))
        assert_geometry_matches_original(self, outline, result)

    def test_geometry_preserved_closed(self):
        outline = square_path()
        result = split_path(
            outline, [Line(5 - 5j, 5 + 15j), Line(-5 + 5j, 15 + 5j)]
        )
        assert_geometry_matches_original(self, outline, result)

    def test_quadratic_split_stays_quadratic(self):
        quad = QuadraticBezier(0 + 0j, 10 + 10j, 20 + 0j)
        result = split_path(Path(quad), Line(10 - 5j, 10 + 5j))
        self.assertEqual(len(result.fragments), 2)
        for fragment in result.fragments:
            for traced in fragment:
                self.assertIsInstance(traced.segment, QuadraticBezier)

    def test_tangent_contact_is_isolated(self):
        cubic = CubicBezier(0 + 0j, 5 - 5j, 10 + 5j, 15 + 0j)
        point = cubic.point(0.5)
        tangent = cubic.unit_tangent(0.5)
        cutter = Line(point - tangent * 5, point + tangent * 5)
        result = split_path(Path(cubic), cutter)
        self.assertEqual(len(result.cut_points), 1)
        self.assertEqual(len(result.fragments), 2)


class OrderingTest(unittest.TestCase):
    def test_fragments_follow_outline_direction(self):
        outline = mixed_open_path()
        result = split_path(outline, Line(7 - 5j, 7 + 25j))
        keys = [
            (traced.provenance.segment_index, traced.provenance.t0)
            for fragment in result.fragments
            for traced in fragment
        ]
        self.assertEqual(keys, sorted(keys))

    def test_cutter_reversal_does_not_change_fragments(self):
        outline = mixed_open_path()
        forward = split_path(outline, Line(7 - 5j, 7 + 25j))
        backward = split_path(outline, Line(7 + 25j, 7 - 5j))

        def signature(result):
            return [
                [
                    (
                        traced.provenance.segment_index,
                        round(traced.provenance.t0, 10),
                        round(traced.provenance.t1, 10),
                    )
                    for traced in fragment
                ]
                for fragment in result.fragments
            ]

        self.assertEqual(signature(forward), signature(backward))

    def test_discontinuous_parts_stay_separated(self):
        outline = Path(
            Line(0 + 0j, 10 + 0j),
            Line(10 + 0j, 0 + 10j),
            Line(50 + 0j, 60 + 0j),
        )
        result = split_path(
            outline,
            [Line(5 - 20j, 5 + 20j), Line(55 - 20j, 55 + 20j)],
        )
        # Subpath 0 is cut twice (3 fragments), subpath 1 once (2 fragments).
        self.assertEqual(len(result.fragments), 5)
        subpath_groups = ({0, 1}, {2})
        for fragment in result.fragments:
            indices = {traced.provenance.segment_index for traced in fragment}
            self.assertTrue(
                any(indices <= group for group in subpath_groups),
                indices,
            )

    def test_open_traversal_order_consistent(self):
        outline = Path(Line(0 + 0j, 10 + 0j))
        result = split_path(outline, Line(5 - 1j, 5 + 1j))
        first, second = result.fragments
        self.assertAlmostEqual(first.start, 0 + 0j)
        self.assertAlmostEqual(second.end, 10 + 0j)


class ClosedContourTest(unittest.TestCase):
    def test_closed_cut_counts(self):
        result = split_path(
            square_path(), [Line(5 - 5j, 5 + 15j), Line(-5 + 5j, 15 + 5j)]
        )
        self.assertEqual(len(result.cut_points), 4)
        assert_geometry_matches_original(self, square_path(), result)

    def test_closed_seam_cut_is_deduped(self):
        # Diagonal cutter crosses the seam point (0, 0) only.
        result = split_path(square_path(), Line(-5 - 5j, 5 + 5j))
        self.assertEqual(len(result.cut_points), 1)

    def test_closed_fragments_carry_closed_flag(self):
        result = split_path(square_path(), Line(5 - 5j, 5 + 15j))
        self.assertTrue(all(fragment.closed for fragment in result.fragments))

    def test_open_fragments_carry_open_flag(self):
        result = split_path(
            Path(Line(0 + 0j, 10 + 0j)), Line(5 - 1j, 5 + 1j)
        )
        self.assertFalse(any(fragment.closed for fragment in result.fragments))


class ProvenanceMappingTest(unittest.TestCase):
    def test_segment_position_maps_to_original(self):
        outline = mixed_open_path()
        result = split_path(outline, Line(7 - 5j, 7 + 25j))
        for fragment in result.fragments:
            for traced in fragment:
                for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                    seg_index, source_t = traced.map_to_source(u)
                    self.assertAlmostEqual(
                        traced.point(u),
                        outline[seg_index].point(source_t),
                        delta=TOL,
                    )

    def test_original_position_finds_fragment(self):
        outline = mixed_open_path()
        result = split_path(outline, Line(7 - 5j, 7 + 25j))
        for seg_index, segment in enumerate(outline):
            for t in (0.1, 0.5, 0.9):
                fragment, traced, local_u = result.locate_segment(
                    seg_index, t
                )
                self.assertAlmostEqual(
                    traced.point(local_u), segment.point(t), delta=TOL
                )

    def test_map_to_source_returns_path_T(self):
        outline = Path(Line(0 + 0j, 10 + 0j), Line(10 + 0j, 10 + 10j))
        result = split_path(outline, Line(5 - 5j, 5 + 5j))
        fragment = result.fragments[0]
        T, seg_index, seg_t = fragment.map_to_source(0.0)
        self.assertEqual(seg_index, 0)
        self.assertAlmostEqual(seg_t, 0.0)
        self.assertAlmostEqual(T, 0.0)


class BoundaryOwnershipTest(unittest.TestCase):
    def test_half_open_ownership(self):
        outline = Path(Line(0 + 0j, 10 + 0j))
        result = split_path(outline, Line(5 - 1j, 5 + 1j))
        cut_T = result.cut_points[0].T
        first, second = result.fragments
        # The cut belongs to the fragment starting at the cut.
        self.assertIs(result.fragment_at(cut_T), second)
        # Endpoints keep their natural owners.
        self.assertIs(result.fragment_at(0.0), first)
        self.assertIs(result.fragment_at(1.0), second)

    def test_every_position_has_unique_owner(self):
        outline = mixed_open_path()
        result = split_path(outline, Line(7 - 5j, 7 + 25j))
        owners = {
            id(result.fragment_at(i / 50.0)) for i in range(51)
        }
        self.assertEqual(len(owners), len(result.fragments))


class RecutTest(unittest.TestCase):
    def test_recut_still_traces_original_outline(self):
        outline = mixed_open_path()
        first = split_path(outline, Line(7 - 5j, 7 + 25j))
        fragment = first.fragments[1]
        second = recut(fragment, Line(12 - 5j, 12 + 25j))
        self.assertIs(second.root, first.root)
        for sub in second.fragments:
            for traced in sub:
                self.assertLess(traced.provenance.segment_index, len(outline))
                for u in (0.0, 0.5, 1.0):
                    seg_index, source_t = traced.map_to_source(u)
                    self.assertAlmostEqual(
                        traced.point(u),
                        outline[seg_index].point(source_t),
                        delta=TOL,
                    )

    def test_three_generations_trace_to_original(self):
        outline = square_path()
        first = split_path(outline, Line(5 - 5j, 5 + 15j))
        second = recut(first.fragments[0], Line(2 - 5j, 2 + 5j))
        third = recut(second.fragments[0], Line(1 - 5j, 1 + 5j))
        for fragment in third.fragments:
            for traced in fragment:
                for u in np.linspace(0.0, 1.0, 10):
                    seg_index, source_t = traced.map_to_source(u)
                    self.assertAlmostEqual(
                        traced.point(u),
                        outline[seg_index].point(source_t),
                        delta=TOL,
                    )

    def test_split_segment_helper(self):
        cubic = CubicBezier(0 + 0j, 5 + 5j, 10 - 5j, 15 + 0j)
        traced = TracedSegment(cubic, Provenance(4, 0.0, 1.0))
        pieces = split_segment(traced, Line(7 - 5j, 7 + 5j))
        self.assertGreaterEqual(len(pieces), 2)
        for piece in pieces:
            self.assertEqual(piece.provenance.segment_index, 4)
            for u in (0.0, 0.5, 1.0):
                seg_index, source_t = piece.map_to_source(u)
                self.assertEqual(seg_index, 4)
                self.assertAlmostEqual(
                    piece.point(u), cubic.point(source_t), delta=TOL
                )

    def test_split_segment_on_sub_piece_with_nonzero_index(self):
        cubic = CubicBezier(0 + 0j, 5 + 5j, 10 - 5j, 15 + 0j)
        sub_geometry = cubic.cropped(0.2, 0.9)
        parent = TracedSegment(sub_geometry, Provenance(3, 0.2, 0.9))
        pieces = split_segment(parent, Line(7 - 5j, 7 + 5j))
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertEqual(piece.provenance.segment_index, 3)
            for u in np.linspace(0.0, 1.0, 10):
                seg_index, source_t = piece.map_to_source(u)
                self.assertEqual(seg_index, 3)
                self.assertTrue(0.2 - PARAM_TOL <= source_t <= 0.9 + PARAM_TOL)
                self.assertAlmostEqual(
                    piece.point(u), cubic.point(source_t), delta=TOL
                )

    def test_recut_closed_contour_traces_original(self):
        outline = square_path()
        first = split_path(outline, Line(5 - 5j, 5 + 15j))
        fragment = first.fragments[0]
        second = recut(fragment, Line(2 - 5j, 2 + 15j))
        for sub in second.fragments:
            self.assertTrue(sub.closed)
            for traced in sub:
                for u in (0.0, 0.5, 1.0):
                    seg_index, source_t = traced.map_to_source(u)
                    self.assertAlmostEqual(
                        traced.point(u),
                        outline[seg_index].point(source_t),
                        delta=TOL,
                    )


class ImmutabilityTest(unittest.TestCase):
    def test_input_outline_is_not_modified(self):
        outline = mixed_open_path()
        snapshot = copy.deepcopy(outline)
        result = split_path(outline, Line(7 - 5j, 7 + 25j))
        self.assertEqual(outline, snapshot)
        # Mutating returned geometry leaves the original untouched.
        for fragment in result.fragments:
            for traced in fragment:
                traced.segment.start = 999 + 999j
        self.assertEqual(outline, snapshot)

    def test_previous_fragments_not_rewritten_by_recut(self):
        outline = mixed_open_path()
        first = split_path(outline, Line(3 - 5j, 3 + 25j))
        before = [
            (traced.segment.start, traced.segment.end)
            for fragment in first.fragments
            for traced in fragment
        ]
        recut(first.fragments[0], Line(1 - 5j, 1 + 5j))
        after = [
            (traced.segment.start, traced.segment.end)
            for fragment in first.fragments
            for traced in fragment
        ]
        self.assertEqual(before, after)


class OverlapErrorTest(unittest.TestCase):
    def test_line_line_positive_overlap(self):
        with self.assertRaises(SplitError):
            split_path(Path(Line(0 + 0j, 10 + 0j)), Line(2 + 0j, 8 + 0j))

    def test_linear_quadratic_overlap(self):
        with self.assertRaises(SplitError):
            split_path(
                Path(QuadraticBezier(0 + 0j, 5 + 0j, 10 + 0j)),
                Line(3 + 0j, 6 + 0j),
            )

    def test_linear_cubic_overlap(self):
        with self.assertRaises(SplitError):
            split_path(
                Path(CubicBezier(0 + 0j, 2 + 0j, 8 + 0j, 10 + 0j)),
                Line(4 + 0j, 9 + 0j),
            )

    def test_overlap_inside_multi_segment_path(self):
        outline = Path(
            Line(0 + 0j, 10 + 0j), Line(10 + 0j, 10 + 10j)
        )
        with self.assertRaises(SplitError):
            split_path(outline, Line(2 + 0j, 4 + 0j))

    def test_collinear_disjoint_is_not_an_error(self):
        result = split_path(
            Path(Line(0 + 0j, 10 + 0j)), Line(20 + 0j, 30 + 0j)
        )
        self.assertEqual(len(result.cut_points), 0)

    def test_endpoint_touch_is_isolated_not_overlap(self):
        result = split_path(
            Path(Line(0 + 0j, 10 + 0j)), Line(10 + 0j, 10 + 5j)
        )
        self.assertEqual(len(result.cut_points), 1)

    def test_arc_segment_rejected(self):
        arc = Arc(0 + 0j, 5 + 5j, 0, 0, 1, 10 + 0j)
        with self.assertRaises(SplitError):
            split_path(Path(arc), Line(5 - 5j, 5 + 5j))

    def test_non_line_cutter_rejected(self):
        with self.assertRaises(TypeError):
            split_path(
                Path(Line(0 + 0j, 10 + 0j)),
                QuadraticBezier(0 + 0j, 5 + 5j, 10 + 0j),
            )

    def test_zero_length_cutter_rejected(self):
        with self.assertRaises(SplitError):
            split_path(Path(Line(0 + 0j, 10 + 0j)), Line(3 + 0j, 3 + 0j))

    def test_empty_outline_rejected(self):
        with self.assertRaises(SplitError):
            split_path(Path(), [Line(0 + 0j, 1 + 0j)])

    def test_non_path_outline_rejected(self):
        with self.assertRaises(TypeError):
            split_path(Line(0 + 0j, 1 + 0j), [Line(0 + 0j, 1 + 0j)])

    def test_zero_length_outline_segment_rejected(self):
        with self.assertRaises(SplitError):
            split_path(
                Path(Line(3 + 3j, 3 + 3j)), [Line(0 + 0j, 1 + 0j)]
            )


class TracedPathContractTest(unittest.TestCase):
    def setUp(self):
        outline = Path(
            Line(0 + 0j, 10 + 0j),
            CubicBezier(10 + 0j, 12 + 2j, 8 + 8j, 0 + 10j),
        )
        self.result = split_path(outline, [Line(5 - 5j, 5 + 15j)])
        self.outline = outline

    def test_point_matches_plain_path(self):
        for fragment in self.result.fragments:
            plain = fragment.to_path()
            for u in (0.0, 0.25, 0.7, 1.0):
                self.assertAlmostEqual(
                    fragment.point(u), plain.point(u), delta=TOL
                )

    def test_length_matches_plain_path(self):
        for fragment in self.result.fragments:
            self.assertAlmostEqual(
                fragment.length(), fragment.to_path().length(), delta=TOL
            )

    def test_locate_roundtrip_and_out_of_range(self):
        fragment = self.result.fragments[-1]
        T = (fragment.T0 + fragment.T1) / 2.0
        traced, local_u = fragment.locate(T)
        self.assertIsInstance(traced, TracedSegment)
        self.assertTrue(0.0 <= local_u <= 1.0)
        with self.assertRaises(LookupError):
            fragment.locate(fragment.T1 + 0.5)

    def test_map_to_source_validates_parameter(self):
        with self.assertRaises(ValueError):
            self.result.fragments[0].map_to_source(1.5)

    def test_locate_missing_segment_raises(self):
        with self.assertRaises(LookupError):
            self.result.locate_segment(99, 0.5)


class RandomizedPropertyTest(unittest.TestCase):
    def setUp(self):
        random.seed(1234)
        np.random.seed(1234)

    @staticmethod
    def _random_point():
        return complex(random.uniform(-8, 8), random.uniform(-8, 8))

    def _random_segment(self, start=None):
        kind = random.choice(("L", "Q", "C"))
        s = start if start is not None else self._random_point()
        if kind == "L":
            end = self._random_point()
            while end == s:
                end = self._random_point()
            return Line(s, end)
        if kind == "Q":
            return QuadraticBezier(s, self._random_point(),
                                   self._random_point())
        return CubicBezier(
            s,
            self._random_point(),
            self._random_point(),
            self._random_point(),
        )

    def _random_path(self, closed):
        segments = [self._random_segment()]
        for _ in range(random.randint(1, 3)):
            segments.append(self._random_segment(segments[-1].end))
        if closed and segments[-1].end != segments[0].start:
            segments.append(Line(segments[-1].end, segments[0].start))
        return Path(*segments)

    def test_random_outlines(self):
        successes = 0
        for _ in range(120):
            closed = random.random() < 0.4
            outline = self._random_path(closed)
            cutters = [
                Line(self._random_point(), self._random_point())
                for _ in range(random.randint(1, 3))
            ]
            try:
                result = split_path(outline, cutters)
            except SplitError:
                continue
            successes += 1

            # Geometry and provenance.
            assert_geometry_matches_original(self, outline, result)

            # Ordering.
            keys = [
                (traced.provenance.segment_index, traced.provenance.t0)
                for fragment in result.fragments
                for traced in fragment
            ]
            self.assertEqual(keys, sorted(keys))

            # Type preservation.
            for fragment in result.fragments:
                for traced in fragment:
                    self.assertIs(
                        type(traced.segment),
                        type(outline[traced.provenance.segment_index]),
                    )

            # Cutter correspondence.
            for cut in result.cut_points:
                self.assertAlmostEqual(
                    outline[cut.segment_index].point(cut.segment_t),
                    cutters[cut.cutter_index].point(cut.cutter_t),
                    delta=TOL,
                )

            # Reversal invariance.
            reversed_result = split_path(
                outline,
                [Line(cutter.end, cutter.start) for cutter in cutters],
            )
            signature = [
                [
                    (
                        traced.provenance.segment_index,
                        round(traced.provenance.t0, 9),
                    )
                    for traced in fragment
                ]
                for fragment in result.fragments
            ]
            reversed_signature = [
                [
                    (
                        traced.provenance.segment_index,
                        round(traced.provenance.t0, 9),
                    )
                    for traced in fragment
                ]
                for fragment in reversed_result.fragments
            ]
            self.assertEqual(signature, reversed_signature)
        self.assertGreater(successes, 50)


if __name__ == "__main__":
    unittest.main()

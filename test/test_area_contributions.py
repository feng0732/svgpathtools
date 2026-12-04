"""Tests for traceable signed-area contributions.

These tests cover the ``svgpathtools.areacontrib`` feature: per-segment
contributions under the explicit ``integral x dy`` convention (the same
convention as :meth:`Path.area`), traceability to the original segment
and owning contour, reconstruction of each closed contour's signed area,
hole/direction semantics across composite and multi-path inputs, and the
translation law that keeps coordinate changes explainable.
"""

from __future__ import division, absolute_import, print_function

import math
import os
import tempfile
import unittest

import numpy as np

from svgpathtools import (
    Path, Line, Arc, QuadraticBezier, CubicBezier, parse_path,
    Document, svg2paths,
    AreaContribution, ContourAreaReport, AreaContributionAnalysis,
    area_contributions, contour_area_reports, analyze_area_contributions,
    path_area_contributions, contour_area_report,
    segment_area_contribution, total_signed_area, arc_chord_segments,
    CONVENTION,
)
from svgpathtools.path import translate


def ccw_square(side=100.0, origin=0j):
    """Axis-aligned square parameterized counter-clockwise (y up)."""
    ox, oy = origin.real, origin.imag
    return Path(
        Line(complex(ox, oy), complex(ox + side, oy)),
        Line(complex(ox + side, oy), complex(ox + side, oy + side)),
        Line(complex(ox + side, oy + side), complex(ox, oy + side)),
        Line(complex(ox, oy + side), complex(ox, oy)),
    )


def cw_square(side=100.0, origin=0j):
    """Axis-aligned square parameterized clockwise (y up)."""
    ox, oy = origin.real, origin.imag
    return Path(
        Line(complex(ox, oy), complex(ox, oy + side)),
        Line(complex(ox, oy + side), complex(ox + side, oy + side)),
        Line(complex(ox + side, oy + side), complex(ox + side, oy)),
        Line(complex(ox + side, oy), complex(ox, oy)),
    )


def dense_xdy(seg, n=20001):
    """Independent dense quadrature of integral x(t) y'(t) dt."""
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    t = np.linspace(0.0, 1.0, n)
    points = np.array([seg.point(float(tt)) for tt in t], dtype=complex)
    dy = np.array([seg.derivative(float(tt)).imag for tt in t])
    return float(trapezoid(points.real * dy, t))


class TestLineContributions(unittest.TestCase):

    def test_ccw_square_terms_match_green_xdy(self):
        path = ccw_square()
        self.assertEqual(path.area(), 10000.0)

        records = path.area_contributions()
        self.assertIsInstance(records, list)
        self.assertEqual(len(records), 4)
        self.assertTrue(all(isinstance(r, AreaContribution) for r in records))

        # Under c = integral x dy the two horizontal edges have dy == 0 and
        # the right vertical edge (x = 100, dy = +100) carries the area.
        expected = [0.0, 10000.0, 0.0, 0.0]
        for record, expected_value in zip(records, expected):
            self.assertAlmostEqual(record.value, expected_value, places=12)
            self.assertEqual(record.contribution, record.value)
            self.assertEqual(record.signed_area, record.value)
            self.assertEqual(record.area, record.value)
            self.assertEqual(record.convention, CONVENTION)

        # The sum of contributions restores the existing total-area query.
        self.assertAlmostEqual(sum(r.value for r in records),
                               path.area(), places=12)
        self.assertAlmostEqual(sum(records), path.area(), places=12)

    def test_cw_square_terms_have_negative_direction(self):
        path = cw_square()
        self.assertEqual(path.area(), -10000.0)
        records = path.area_contributions()
        self.assertEqual([r.value for r in records],
                         [0.0, 0.0, -10000.0, 0.0])
        self.assertAlmostEqual(sum(r.value for r in records), -10000.0,
                               places=12)

        report = path.area_contribution_report()
        self.assertIsInstance(report, ContourAreaReport)
        self.assertEqual(report.signed_area, -10000.0)
        self.assertEqual(report.orientation, "cw")
        self.assertEqual(len(report), 4)
        self.assertEqual(list(report.values()), [r.value for r in records])

        ccw_report = ccw_square().area_contribution_report()
        self.assertEqual(ccw_report.orientation, "ccw")

    def test_records_trace_original_segments_and_contour(self):
        path = ccw_square()
        records = path.area_contributions()
        for index, record in enumerate(records):
            # Identity traceability to the original segment object.
            self.assertIs(record.segment, path[index])
            self.assertEqual(record.segment_index, index)
            self.assertEqual(record.contour_segment_index, index)
            # For a single-contour Path the contour is the Path itself.
            self.assertIs(record.contour, path)
            self.assertIs(record.source_path, path)
            self.assertIs(record["path"], path)
            self.assertEqual(record.contour_index, 0)
            self.assertEqual(record.source_index, 0)

        # Mapping-style and dict-style access.
        record = records[1]
        self.assertEqual(record["value"], 10000.0)
        self.assertEqual(record["segment_index"], 1)
        self.assertIs(record.get("missing", "default"), "default")
        data = record.to_dict()
        self.assertIn("contribution", data)
        self.assertIn("segment", data)
        self.assertTrue(data["convention"].startswith("green_x_dy"))

    def test_segment_helper_matches_record_value(self):
        path = ccw_square()
        for index, seg in enumerate(path):
            self.assertAlmostEqual(
                segment_area_contribution(seg),
                path.area_contributions()[index].value, places=12)

    def test_symmetric_and_fan_allocations_also_sum_to_area(self):
        path = ccw_square()
        report = contour_area_report(path)
        # Origin-referenced symmetric form splits 5000/5000 between the
        # right vertical and top horizontal edges.
        self.assertAlmostEqual(report.symmetric_area, 10000.0, places=12)
        self.assertAlmostEqual(report.fan_area, 10000.0, places=12)
        symmetric = [r.symmetric_value for r in report]
        self.assertAlmostEqual(symmetric[1], 5000.0, places=12)
        self.assertAlmostEqual(symmetric[2], 5000.0, places=12)
        # The fan is anchored at the contour start (0, 0) here, so it
        # coincides with the origin symmetric form.
        for record in report:
            self.assertAlmostEqual(record.fan_value,
                                   record.symmetric_value, places=12)


class TestBezierContributions(unittest.TestCase):

    def test_quadratic_arch_exact_integration(self):
        # QuadraticBezier P0=(0,0), P1=(50,100), P2=(100,0) has
        # x(t) = 100 t and y(t) = 200 t (1 - t), hence
        # c = integral x y' = -10000/3 for the left-to-right arch.
        arch = QuadraticBezier(0 + 0j, 50 + 100j, 100 + 0j)
        self.assertAlmostEqual(segment_area_contribution(arch),
                               -10000.0 / 3.0, places=12)

        # Closed "D" contour: arch (left -> right over the top) followed
        # by the baseline (100,0) -> (0,0); traversal is clockwise.
        path = Path(arch, Line(100 + 0j, 0 + 0j))
        self.assertTrue(path.isclosed())
        report = path.area_contribution_report()
        self.assertAlmostEqual(report.signed_area, -10000.0 / 3.0, places=12)
        self.assertEqual(report.orientation, "cw")
        self.assertAlmostEqual(report.reconstructed_area,
                               path.area(), places=10)

        # Independent dense quadrature agrees with the exact polynomial.
        self.assertAlmostEqual(dense_xdy(arch), -10000.0 / 3.0,
                               delta=1e-4)

    def test_mixed_line_cubic_reconstruction_and_quadrature(self):
        path = Path(
            Line(0 + 0j, 100 + 0j),
            CubicBezier(100 + 0j, 120 + 60j, 60 + 120j, 0 + 100j),
            Line(0 + 100j, 0 + 0j),
        )
        self.assertTrue(path.isclosed())
        total = path.area()
        records = path.area_contributions()

        # Contribution sum restores the existing area query.
        self.assertAlmostEqual(
            math.fsum(r.value for r in records), total, places=9)
        report = path.area_contribution_report()
        self.assertEqual(report.signed_area, total)
        self.assertAlmostEqual(report.reconstructed_area, total, places=9)
        # Every polynomial segment agrees with an independent dense
        # quadrature of the same stated integrand.
        for record in records:
            if record.arc_chord_count == 0:
                self.assertAlmostEqual(
                    dense_xdy(record.segment), record.value, delta=1e-5)
        # The alternative allocations reconstruct the same total.
        self.assertAlmostEqual(report.symmetric_area, total, places=9)
        self.assertAlmostEqual(report.fan_area, total, places=9)

    def test_reversed_path_negates_and_retraces(self):
        path = Path(
            Line(0 + 0j, 100 + 0j),
            CubicBezier(100 + 0j, 120 + 60j, 60 + 120j, 0 + 100j),
            Line(0 + 100j, 0 + 0j),
        )
        original_total = path.area()
        reversed_path = path.reversed()
        reversed_report = reversed_path.area_contribution_report()

        self.assertAlmostEqual(reversed_report.signed_area,
                               -original_total, places=12)
        self.assertEqual(len(reversed_report), len(path))
        for index, record in enumerate(reversed_report):
            self.assertIs(record.segment, reversed_path[index])
            self.assertEqual(record.segment_index, index)
            self.assertAlmostEqual(record.value,
                                   -path.area_contributions()[
                                       len(path) - 1 - index].value,
                                   places=10)


class TestArcContributions(unittest.TestCase):

    CHORD = 0.05

    def test_half_circle_matches_area_and_reference_value(self):
        # Same geometry as test_path.test_path_area (right half disk,
        # clockwise orientation): exact signed area is -pi*50^2/2.
        path = Path(
            Line(0 + 0j, 0 + 100j),
            Arc(start=(0 + 100j), radius=(50 + 50j), rotation=0,
                large_arc=False, sweep=False, end=(0 + 0j)),
        )
        expected = -3926.9908169872415
        total = path.area(chord_length=self.CHORD)
        report = path.area_contribution_report(chord_length=self.CHORD)

        self.assertAlmostEqual(report.signed_area, total, places=12)
        self.assertAlmostEqual(report.signed_area, expected, places=2)
        self.assertAlmostEqual(report.reconstructed_area, total, places=9)

        arc_record = [r for r in report if isinstance(r.segment, Arc)][0]
        self.assertIs(arc_record.segment, path[1])
        self.assertEqual(arc_record.segment_index, 1)
        self.assertGreater(arc_record.arc_chord_count, 100)
        # The arc record value equals the sum of its chord-line terms,
        # i.e. the same approximation the Area query uses for the arc.
        chord_sum = sum(
            segment_area_contribution(line, chord_length=self.CHORD)
            for line in arc_chord_segments(path[1], self.CHORD))
        self.assertAlmostEqual(arc_record.value, chord_sum, places=12)

    def test_full_circle_two_arcs(self):
        # Clean CCW circle split into two semicircular arcs.
        path = parse_path("M0,50 A50,50 0 0,1 100,50 "
                          "A50,50 0 0,1 0,50 Z")
        self.assertEqual(len(path), 2)
        report = path.area_contribution_report(chord_length=self.CHORD)
        self.assertEqual(report.orientation, "ccw")
        self.assertAlmostEqual(report.signed_area, math.pi * 2500,
                               delta=0.05)
        self.assertAlmostEqual(report.reconstructed_area,
                               report.signed_area, places=9)
        expected_chords = sum(len(arc_chord_segments(seg, self.CHORD))
                              for seg in path)
        self.assertEqual(sum(r.arc_chord_count for r in report),
                         expected_chords)


class TestMultiContoursAndHoles(unittest.TestCase):

    HOLE_D = ("M0,0 L100,0 L100,100 L0,100 Z "
              "M20,20 L20,80 L80,80 L80,20 Z")

    def test_composite_path_splits_outer_and_hole(self):
        composite = parse_path(self.HOLE_D)
        self.assertEqual(len(composite), 8)
        self.assertFalse(composite.iscontinuous())

        reports = contour_area_reports(composite)
        self.assertEqual(len(reports), 2)
        outer, hole = reports

        self.assertEqual(outer.contour_index, 0)
        self.assertEqual(hole.contour_index, 1)
        self.assertIs(outer.source_path, composite)
        self.assertIs(hole.source_path, composite)
        self.assertEqual(outer.signed_area, 10000.0)
        self.assertEqual(outer.orientation, "ccw")
        self.assertEqual(hole.signed_area, -3600.0)
        self.assertEqual(hole.orientation, "cw")

        # Every original segment is traced exactly once with its original
        # index in the composite Path, and each record points at the
        # contour object owned by the same analysis.
        analysis = analyze_area_contributions(composite)
        reports = analysis.contours
        flat = analysis.contributions
        self.assertEqual(sorted(r.segment_index for r in flat),
                         list(range(8)))
        for record in flat:
            self.assertIs(record.segment, composite[record.segment_index])
            self.assertIs(record.contour,
                         reports[record.contour_index].contour)

        # Hole-aware net area: outer minus hole, with no connector area.
        self.assertIsInstance(analysis, AreaContributionAnalysis)
        self.assertAlmostEqual(analysis.signed_area, 6400.0, places=12)
        self.assertAlmostEqual(total_signed_area(composite), 6400.0,
                               places=12)
        self.assertAlmostEqual(
            math.fsum(r.value for r in analysis.contributions), 6400.0,
            places=9)
        self.assertEqual(analysis.contour_areas(),
                         [(0, 10000.0, "ccw"), (1, -3600.0, "cw")])

    def test_multiple_separate_paths_get_distinct_contour_indices(self):
        outer_hole = parse_path(self.HOLE_D)
        extra = ccw_square(side=10)  # area 100
        reports = contour_area_reports([outer_hole, extra])
        self.assertEqual([(r.source_index, r.contour_index)
                          for r in reports],
                         [(0, 0), (0, 1), (1, 2)])
        self.assertAlmostEqual(total_signed_area([outer_hole, extra]),
                               6500.0, places=12)

        # A single Path is accepted directly as well.
        single = contour_area_reports(extra)
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0].contour_index, 0)

    def test_document_and_svg2paths_inputs(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg">'
            '<path d="M0,0 L200,0 L200,200 L0,200 Z '
            'M50,50 L50,150 L150,150 L150,50 Z"/>'
            '<path d="M0,50 A50,50 0 0,1 100,50 '
            'A50,50 0 0,1 0,50 Z"/>'
            '</svg>')
        doc = Document.from_svg_string(svg)
        analysis = analyze_area_contributions(doc, chord_length=0.05)
        areas = [r.signed_area for r in analysis.contours]
        self.assertAlmostEqual(areas[0], 40000.0, places=6)
        self.assertAlmostEqual(areas[1], -10000.0, places=6)
        self.assertAlmostEqual(areas[2], math.pi * 2500, delta=0.05)
        self.assertAlmostEqual(analysis.signed_area,
                               30000.0 + math.pi * 2500, delta=0.05)

        # svg2paths returns (paths, attributes); the tuple is accepted too.
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = os.path.join(tmp, "contours.svg")
            with open(svg_path, "w") as handle:
                handle.write(svg)
            loaded = svg2paths(svg_path)
            paths, _attributes = loaded
            self.assertEqual(len(paths), 2)
            via_list = total_signed_area(paths, chord_length=0.05)
            via_tuple = total_signed_area(loaded, chord_length=0.05)
            self.assertAlmostEqual(via_list, via_tuple, places=9)


class TestTranslationConvention(unittest.TestCase):

    SHIFT = 1000.0 + 2000.0j

    def test_canonical_delta_law_and_total_invariance(self):
        path = ccw_square()
        report = path.area_contribution_report()
        moved = translate(path, self.SHIFT)
        moved_report = moved.area_contribution_report()

        # Total signed area is invariant under a global translation.
        self.assertAlmostEqual(moved_report.signed_area,
                                report.signed_area, places=10)
        self.assertAlmostEqual(report.translation_total_delta(self.SHIFT),
                               0.0, places=9)

        for old, new in zip(report.contributions,
                            moved_report.contributions):
            predicted = old.translation_delta(self.SHIFT)
            self.assertAlmostEqual(new.value - old.value, predicted,
                                   places=9)
            # Explicit formula: dx * (y_end - y_start).
            self.assertAlmostEqual(
                predicted,
                self.SHIFT.real * (old.segment.end.imag
                                   - old.segment.start.imag),
                places=12)
            self.assertAlmostEqual(
                old.translated_value(self.SHIFT), new.value, places=9)

        # A pure vertical shift leaves the x-dy allocation unchanged.
        moved_y = translate(path, 0 + 7.5j)
        for old, new in zip(report.contributions,
                            moved_y.area_contribution_report().contributions):
            self.assertAlmostEqual(new.value, old.value, places=12)

    def test_anchor_fan_allocation_is_translation_invariant(self):
        path = Path(
            Line(10 + 20j, 90 + 20j),
            CubicBezier(90 + 20j, 110 + 60j, 60 + 110j, 10 + 90j),
            Line(10 + 90j, 10 + 20j),
        )
        self.assertTrue(path.isclosed())
        report = path.area_contribution_report()
        moved_report = translate(path, self.SHIFT).area_contribution_report()
        for old, new in zip(report.contributions,
                            moved_report.contributions):
            # The fan anchor is the contour start, which translates with
            # the contour, so anchor-relative fan terms are invariant.
            self.assertAlmostEqual(new.fan_value, old.fan_value, places=9)
        self.assertAlmostEqual(moved_report.fan_area, report.fan_area,
                               places=9)

    def test_translation_reconciles_multi_contour_batch(self):
        composite = parse_path(TestMultiContoursAndHoles.HOLE_D)
        analysis = analyze_area_contributions(composite)
        moved_paths = [translate(composite, self.SHIFT)]
        moved_analysis = analyze_area_contributions(moved_paths)
        self.assertAlmostEqual(moved_analysis.signed_area,
                               analysis.signed_area, places=9)
        self.assertAlmostEqual(
            analysis.translation_total_delta(self.SHIFT), 0.0, places=9)
        deltas = analysis.translation_deltas(self.SHIFT)
        self.assertEqual(len(deltas), len(analysis.contributions))


class TestApiContractAndImmutability(unittest.TestCase):

    def test_public_entry_points(self):
        path = ccw_square()
        self.assertIsInstance(path.area_contributions(), list)
        self.assertIsInstance(path.area_contribution(), list)  # singular alias
        self.assertIsInstance(path.area_contribution_report(),
                              ContourAreaReport)
        reports = path.contour_area_reports()
        self.assertEqual(len(reports), 1)
        self.assertIsInstance(contour_area_report(path), ContourAreaReport)
        self.assertEqual(len(area_contributions(path)), 4)
        self.assertIsInstance(analyze_area_contributions(path),
                              AreaContributionAnalysis)
        self.assertAlmostEqual(total_signed_area(path), 10000.0)

    def test_document_convenience_methods(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg">'
            '<path d="M0,0 L100,0 L100,100 L0,100 Z '
            'M20,20 L20,80 L80,80 L80,20 Z"/>'
            '</svg>')
        doc = Document.from_svg_string(svg)
        records = doc.area_contributions()
        reports = doc.contour_area_reports()
        self.assertEqual(len(reports), 2)
        self.assertEqual([r.signed_area for r in reports],
                         [10000.0, -3600.0])
        self.assertEqual(len(records), 8)
        self.assertAlmostEqual(
            sum(r.value for r in records), 6400.0, places=12)

    def test_report_sequence_protocol(self):
        report = ccw_square().area_contribution_report()
        self.assertEqual(len(report), 4)
        self.assertIsInstance(report[0], AreaContribution)
        self.assertEqual(list(report), report.contributions)
        self.assertTrue(all(r in report for r in report.contributions[:1]))
        with self.assertRaises(IndexError):
            report[10]

    def test_open_path_keeps_area_assertion_contract(self):
        open_path = Path(Line(0 + 0j, 100 + 0j), Line(100 + 0j, 100 + 100j))
        with self.assertRaises(AssertionError):
            open_path.area()
        with self.assertRaises(AssertionError):
            open_path.area_contributions()
        with self.assertRaises(AssertionError):
            path_area_contributions(open_path)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            contour_area_reports(ccw_square(), chord_length=0)
        with self.assertRaises(ValueError):
            segment_area_contribution(Line(0 + 0j, 1 + 0j),
                                     chord_length=-1.0)
        with self.assertRaises(TypeError):
            area_contributions("not a path")
        with self.assertRaises(TypeError):
            path_area_contributions("not a path")

    def test_input_geometry_is_not_mutated(self):
        svg_d = ("M0,0 L100,0 L100,100 L0,100 Z "
                 "M20,20 L20,80 L80,80 L80,20 Z")
        path = parse_path(svg_d)
        before_d = path.d()
        before_points = [(seg.start, seg.end) for seg in path]
        _ = area_contributions(path, chord_length=0.1)
        _ = contour_area_reports(path, chord_length=0.1)
        _ = analyze_area_contributions(path, chord_length=0.1)
        _ = total_signed_area(path, chord_length=0.1)
        self.assertEqual(path.d(), before_d)
        self.assertEqual([(seg.start, seg.end) for seg in path],
                         before_points)

    def test_existing_area_direction_convention_locked(self):
        # The existing total-area query keeps its sign/precision contract.
        self.assertEqual(cw_square().area(), -10000.0)
        self.assertEqual(ccw_square().area(), 10000.0)
        # A coarse chord approximation of the clockwise half disk keeps
        # the expected negative direction and magnitude (the fine-chord
        # 1e-3 reference check lives in test_path.test_path_area, which is
        # gated behind RUN_SLOW_TESTS).
        half = Path(
            Line(0 + 0j, 0 + 100j),
            Arc(start=(0 + 100j), radius=(50 + 50j), rotation=0,
                large_arc=False, sweep=False, end=(0 + 0j)),
        )
        self.assertAlmostEqual(half.area(chord_length=0.05),
                               -3926.9908169872415, delta=0.01)


if __name__ == "__main__":
    unittest.main()

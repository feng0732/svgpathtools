"""Tests for the SVG generation helpers in paths2svg.py."""
from __future__ import division, absolute_import, print_function
import unittest

from svgpathtools import Line, Path, paths2Drawing
from svgpathtools.paths2svg import styled_bounding_box


def _viewbox(dwg):
    return tuple(float(v) for v in dwg.attribs['viewBox'].split(' '))


class TestStyledBoundingBox(unittest.TestCase):

    def test_path_extended_by_its_own_stroke_width(self):
        path = Path(Line(0 + 0j, 10 + 0j))  # bbox: (0, 10, 0, 0)
        xmin, xmax, ymin, ymax = styled_bounding_box(
            [path], None, None, [4], None)
        # half stroke width (2) extends every side of the flat path
        self.assertAlmostEqual(xmin, -2)
        self.assertAlmostEqual(xmax, 12)
        self.assertAlmostEqual(ymin, -2)
        self.assertAlmostEqual(ymax, 2)

    def test_per_path_stroke_widths_not_global_max(self):
        thin = Path(Line(0 + 0j, 10 + 0j))
        thick = Path(Line(0 + 100j, 10 + 100j))
        xmin, xmax, ymin, ymax = styled_bounding_box(
            [thin, thick], None, None, [2, 20], None)
        self.assertAlmostEqual(xmin, -10)   # driven by thick path (-10)
        self.assertAlmostEqual(xmax, 20)    # driven by thick path (20)
        self.assertAlmostEqual(ymin, -1)    # thin path only: 0 - 2/2
        self.assertAlmostEqual(ymax, 110)   # thick path only: 100 + 20/2

    def test_nodes_counted_by_outer_circle_edge(self):
        node = 5 + 5j
        xmin, xmax, ymin, ymax = styled_bounding_box(
            None, [node], None, None, [3])
        self.assertAlmostEqual(xmin, 2)
        self.assertAlmostEqual(xmax, 8)
        self.assertAlmostEqual(ymin, 2)
        self.assertAlmostEqual(ymax, 8)

    def test_union_of_path_and_node_extents(self):
        path = Path(Line(0 + 0j, 10 + 0j))
        node = 20 + 0j
        xmin, xmax, ymin, ymax = styled_bounding_box(
            [path], [node], None, [2], [4])
        self.assertAlmostEqual(xmin, -1)
        self.assertAlmostEqual(xmax, 24)
        self.assertAlmostEqual(ymin, -4)   # node radius 4 beats half-width 1
        self.assertAlmostEqual(ymax, 4)

    def test_node_only_drawing_has_finite_box(self):
        xmin, xmax, ymin, ymax = styled_bounding_box(
            None, [3 + 4j], None, None, [2.5])
        self.assertEqual((xmin, xmax, ymin, ymax),
                         (0.5, 5.5, 1.5, 6.5))

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            styled_bounding_box(None, None, None, None, None)


class TestTightViewbox(unittest.TestCase):

    def test_tight_viewbox_wraps_per_path_stroke_extents(self):
        thin = Path(Line(0 + 0j, 10 + 0j))
        thick = Path(Line(0 + 100j, 10 + 100j))
        dwg = paths2Drawing([thin, thick], stroke_widths=[2, 20],
                            margin_size=0, mindim=None,
                            tight_viewbox=True)
        vx, vy, vw, vh = _viewbox(dwg)
        self.assertAlmostEqual(vx, -10)
        self.assertAlmostEqual(vy, -1)
        self.assertAlmostEqual(vw, 30)
        self.assertAlmostEqual(vh, 111)

    def test_tight_viewbox_includes_node_circles(self):
        path = Path(Line(0 + 0j, 10 + 0j))
        dwg = paths2Drawing([path], stroke_widths=[2],
                            nodes=[20 + 0j], node_radii=[4],
                            margin_size=0, mindim=None,
                            tight_viewbox=True)
        vx, vy, vw, vh = _viewbox(dwg)
        self.assertAlmostEqual(vx, -1)
        self.assertAlmostEqual(vy, -4)
        self.assertAlmostEqual(vw, 25)
        self.assertAlmostEqual(vh, 8)

    def test_node_only_drawing_gets_valid_viewbox(self):
        dwg = paths2Drawing(nodes=[5 + 5j], node_radii=[3],
                            margin_size=0, mindim=None,
                            tight_viewbox=True)
        vx, vy, vw, vh = _viewbox(dwg)
        self.assertAlmostEqual(vx, 2)
        self.assertAlmostEqual(vy, 2)
        self.assertAlmostEqual(vw, 6)
        self.assertAlmostEqual(vh, 6)

    def test_single_node_collapsed_extent_gets_unit_floor(self):
        # A zero-radius node is a point: styled extent collapses, so the
        # zero-dimension guard keeps the viewBox usable.
        dwg = paths2Drawing(nodes=[5 + 5j], node_radii=[0],
                            margin_size=0, mindim=None,
                            tight_viewbox=True)
        vx, vy, vw, vh = _viewbox(dwg)
        self.assertAlmostEqual(vx, 5)
        self.assertAlmostEqual(vy, 5)
        self.assertAlmostEqual(vw, 1)
        self.assertAlmostEqual(vh, 1)

    def test_margin_is_relative_to_styled_extent(self):
        path = Path(Line(0 + 0j, 10 + 0j))
        dwg = paths2Drawing([path], stroke_widths=[2],
                            margin_size=0.1, mindim=None,
                            tight_viewbox=True)
        vx, vy, vw, vh = _viewbox(dwg)
        # styled extent: x in [-1, 11] (width 12), y in [-1, 1] (height 2);
        # margin of 10% of each dimension is added on every side.
        self.assertAlmostEqual(vx, -1 - 0.1 * 12)
        self.assertAlmostEqual(vy, -1 - 0.1 * 2)
        self.assertAlmostEqual(vw, 12 * 1.2)
        self.assertAlmostEqual(vh, 2 * 1.2)

    def test_default_layout_unchanged_when_option_disabled(self):
        thin = Path(Line(0 + 0j, 10 + 0j))
        thick = Path(Line(0 + 100j, 10 + 100j))
        old = paths2Drawing([thin, thick], stroke_widths=[2, 20],
                            margin_size=0, mindim=None)
        new = paths2Drawing([thin, thick], stroke_widths=[2, 20],
                            margin_size=0, mindim=None,
                            tight_viewbox=False)
        self.assertEqual(_viewbox(old), _viewbox(new))
        # legacy behavior: everything padded by the largest stroke width
        vx, vy, vw, vh = _viewbox(old)
        self.assertAlmostEqual(vx, -10)   # 0 - 20/2
        self.assertAlmostEqual(vy, -10)   # 0 - 20/2 (global padding)
        self.assertAlmostEqual(vw, 30)
        self.assertAlmostEqual(vh, 120)

    def test_explicit_viewbox_takes_precedence(self):
        path = Path(Line(0 + 0j, 10 + 0j))
        explicit = (100, 200, 30, 40)
        dwg = paths2Drawing([path], stroke_widths=[2], viewbox=explicit,
                            tight_viewbox=True)
        self.assertEqual(_viewbox(dwg), explicit)

    def test_dimensions_take_precedence(self):
        path = Path(Line(0 + 0j, 10 + 0j))
        dwg = paths2Drawing([path], stroke_widths=[2],
                            dimensions=(50, 70), tight_viewbox=True)
        self.assertEqual(_viewbox(dwg), (0, 0, 50, 70))

    def test_paths_and_nodes_are_not_modified(self):
        path = Path(Line(0 + 0j, 10 + 0j))
        node = 20 + 0j
        original_d = path.d()
        paths2Drawing([path], stroke_widths=[2], nodes=[node],
                      node_radii=[4], margin_size=0, mindim=None,
                      tight_viewbox=True)
        self.assertEqual(path.d(), original_d)
        self.assertEqual(node, 20 + 0j)

    def test_default_stroke_width_and_node_radius_supported(self):
        # No explicit styles: defaults are derived from the geometry and
        # the tight viewBox must still enclose the styled extents.
        path = Path(Line(0 + 0j, 100 + 0j))
        node = 0 + 0j
        dwg = paths2Drawing([path], nodes=[node], margin_size=0,
                            mindim=None, tight_viewbox=True)
        vx, vy, vw, vh = _viewbox(dwg)
        # geometry spans 100 x 0; default stroke width = 0.001 * 100 = 0.1,
        # default node radius = 0.005 * 100 = 0.5.
        self.assertAlmostEqual(vx, -0.5)
        self.assertAlmostEqual(vx + vw, 100.05)
        self.assertAlmostEqual(vy, -0.5)
        self.assertAlmostEqual(vy + vh, 0.5)


if __name__ == '__main__':
    unittest.main()

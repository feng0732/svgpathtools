"""Tests for the optional coordinate-provenance recording.

Run with (from the repository root):
$ python -m unittest test.test_coordinate_provenance
"""
from __future__ import division, absolute_import, print_function
import unittest
from os.path import join, dirname

import numpy as np

from svgpathtools import (Document, CoordinateProvenance, TransformStep,
                          coordinate_provenances, get_coordinate_provenances,
                          parse_path, parse_transform)
from svgpathtools.document import (flattened_paths,
                                   flattened_paths_from_group,
                                   flattened_paths_with_provenance,
                                   flattened_paths_from_group_with_provenance)

SVG_NS = 'http://www.w3.org/2000/svg'
TEST_NS = 'some://testuri'


def _name(path):
    return path.element.get('{%s}name' % TEST_NS)


def _by_name(paths, name):
    return next(p for p in paths if _name(p) == name)


class TestCoordinateProvenance(unittest.TestCase):

    def setUp(self):
        self.doc = Document(join(dirname(__file__), 'groups.svg'))

    # ------------------------------------------------------------------
    # Opt-in behaviour and non-interference with existing reads
    # ------------------------------------------------------------------
    def test_disabled_by_default(self):
        for path in self.doc.paths():
            self.assertIsNone(path.coordinate_provenance)
        self.assertEqual(coordinate_provenances(self.doc.paths()), [])

    def test_paths_unchanged_when_enabled(self):
        plain = self.doc.paths()
        traced = self.doc.paths(coordinate_provenance=True)
        self.assertEqual(len(plain), len(traced))
        for before, after in zip(plain, traced):
            # Same geometry, same underlying XML element.
            self.assertEqual(before, after)
            self.assertIs(before.element, after.element)
            self.assertTrue(np.allclose(before.transform, after.transform))

    def test_filters_unchanged_when_enabled(self):
        wanted = ('path02', 'path03')
        path_filter = (lambda e: e.get('{%s}name' % TEST_NS) in wanted)
        plain = self.doc.paths(path_filter=path_filter)
        traced = self.doc.paths(path_filter=path_filter,
                                coordinate_provenance=True)
        self.assertEqual(len(plain), 2)
        self.assertEqual(len(traced), 2)
        for before, after in zip(plain, traced):
            self.assertEqual(before, after)

    def test_xml_not_modified(self):
        before = repr(self.doc)
        self.doc.paths(coordinate_provenance=True)
        self.doc.paths_from_group(['matrix group', 'scale group'],
                                  coordinate_provenance=True)
        self.assertEqual(before, repr(self.doc))

    # ------------------------------------------------------------------
    # Hierarchy/chain records
    # ------------------------------------------------------------------
    def test_chain_matches_real_hierarchy(self):
        paths = self.doc.paths(coordinate_provenance=True)
        p00 = _by_name(paths, 'path00')
        record = p00.coordinate_provenance
        self.assertIsInstance(record, CoordinateProvenance)
        self.assertEqual([s.kind for s in record],
                         ['root', 'group', 'path'])
        self.assertEqual([s.level for s in record], [0, 1, 2])
        self.assertIs(record.element, p00.element)
        self.assertIs(record.path, p00)
        self.assertEqual([g.get('id') for g in record.groups],
                         ['matrix group'])

        # Deeper nesting: the extra groups really are the SVG groups and
        # are exactly the ancestors of the path element.
        p05 = _by_name(paths, 'path05')
        record = p05.coordinate_provenance
        self.assertEqual([s.kind for s in record],
                         ['root', 'group', 'group', 'group', 'path'])
        self.assertEqual([g.get('id') for g in record.groups],
                         ['matrix group', 'scale group',
                          'nested group - translate xy'])
        # Every step but the last references a real element from the tree.
        root = self.doc.tree.getroot()
        for step in record.ancestors:
            self.assertTrue(any(step.element is e for e in root.iter()))

    def test_own_and_cumulative_transforms(self):
        paths = self.doc.paths(coordinate_provenance=True)
        for path in paths:
            record = path.coordinate_provenance
            cumulative = np.identity(3)
            for step in record:
                expected_own = parse_transform(step.element.get('transform'))
                self.assertTrue(np.allclose(step.own_transform, expected_own))
                cumulative = cumulative.dot(step.own_transform)
                self.assertTrue(np.allclose(step.cumulative_transform,
                                            cumulative))
            # The last cumulative equals the composite and path transform.
            self.assertTrue(np.allclose(cumulative, path.transform))
            self.assertTrue(np.allclose(record.composite_transform,
                                        path.transform))

    def test_composite_maps_local_to_flattened(self):
        paths = self.doc.paths(coordinate_provenance=True)
        for path in paths:
            record = path.coordinate_provenance
            local = parse_path(path.element.get('d'))
            for local_seg, flat_seg in zip(local, path):
                self.assertAlmostEqual(
                    record.to_document(local_seg.start), flat_seg.start)
                self.assertAlmostEqual(
                    record.to_document(local_seg.end), flat_seg.end)
                self.assertAlmostEqual(
                    record.to_local(flat_seg.end), local_seg.end)
            # The documented aliases all point at the same matrix.
            for alias in (record.matrix, record.transform,
                          record.local_to_document,
                          record.document_transform):
                self.assertIs(alias, record.composite_transform)
            self.assertTrue(np.allclose(
                record.composite_transform.dot(record.inverse_transform),
                np.identity(3)))

    # ------------------------------------------------------------------
    # Same document basis for whole-document and per-group reads
    # ------------------------------------------------------------------
    def test_group_and_document_share_basis(self):
        whole = self.doc.paths(coordinate_provenance=True)
        nested = self.doc.paths_from_group(
            ['matrix group', 'scale group'], coordinate_provenance=True)
        self.assertEqual(len(nested), 5)

        root = self.doc.tree.getroot()
        for path in nested:
            other = _by_name(whole, _name(path))
            record = path.coordinate_provenance
            other_record = other.coordinate_provenance
            self.assertIs(record.root, root)
            self.assertIs(other_record.root, root)
            self.assertIs(record.basis, root)
            # Same geometry and same composite matrix for the same contour.
            self.assertEqual(path, other)
            self.assertTrue(np.allclose(record.composite_transform,
                                        other_record.composite_transform))
            # Identical chains from the document root downwards.
            self.assertEqual([id(s.element) for s in record],
                             [id(s.element) for s in other_record])

    def test_low_level_group_basis(self):
        # The low-level helper cannot see ancestors, so its chain starts at
        # the requested group; the composite still equals path.transform.
        group = self.doc.get_group(['matrix group'])
        paths = flattened_paths(group, coordinate_provenance=True)
        self.assertTrue(paths)
        for path in paths:
            record = path.coordinate_provenance
            self.assertIs(record.root, group)
            self.assertIs(record.steps[0].element, group)
            self.assertTrue(np.allclose(record.composite_transform,
                                        path.transform))

    def test_from_group_helper(self):
        whole = self.doc.paths(coordinate_provenance=True)
        group = self.doc.get_group(['matrix group'])
        paths = flattened_paths_from_group(
            group, self.doc.tree.getroot(), coordinate_provenance=True)
        self.assertEqual(len(paths), len(whole))
        for path in paths:
            other = _by_name(whole, _name(path))
            self.assertTrue(np.allclose(
                path.coordinate_provenance.composite_transform,
                other.transform))

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------
    def test_root_transform_is_in_composite(self):
        svg = ('<svg xmlns="%s" transform="translate(7,11)">'
               '<g id="outer" transform="scale(2)">'
               '<path d="M1,2 L3,4" id="p"/></g></svg>' % SVG_NS)
        doc = Document.from_svg_string(svg)
        path = doc.paths(coordinate_provenance=True)[0]
        record = path.coordinate_provenance
        self.assertEqual([s.kind for s in record], ['root', 'group', 'path'])
        expected = parse_transform('translate(7,11)').dot(
            parse_transform('scale(2)'))
        self.assertTrue(np.allclose(record.composite_transform, expected))
        # The rendered start point is the local point mapped through it.
        self.assertAlmostEqual(record.to_document(1 + 2j),
                               path.start)

    def test_path_with_own_transform(self):
        paths = self.doc.paths(coordinate_provenance=True)
        p11 = _by_name(paths, 'path11')
        record = p11.coordinate_provenance
        # The path step's own transform is the path's transform attribute,
        # not the inherited one.
        path_own = parse_transform(p11.element.get('transform'))
        self.assertTrue(np.allclose(record.path_step.own_transform, path_own))
        self.assertTrue(np.allclose(record.path_step.cumulative_transform,
                                    p11.transform))

    def test_records_are_per_path_and_distinct(self):
        paths = self.doc.paths(coordinate_provenance=True)
        records = coordinate_provenances(paths)
        self.assertEqual(len(records), len(paths))
        # The descriptive alias returns the same records.
        self.assertEqual([id(r) for r in records],
                         [id(r) for r in get_coordinate_provenances(paths)])
        self.assertEqual(len({id(r) for r in records}), len(paths))
        for record in records:
            self.assertIsInstance(record, CoordinateProvenance)
            self.assertIsInstance(record.steps[0], TransformStep)
            self.assertIsInstance(record.to_dict()['composite_transform'],
                                  np.ndarray)

    def test_synonym_options(self):
        for option in ('provenance', 'return_provenance', 'with_provenance',
                       'include_provenance', 'record_provenance',
                       'track_provenance', 'coordinate_source'):
            paths = self.doc.paths(**{option: True})
            self.assertGreater(len(paths), 0)
            for path in paths:
                self.assertIsNotNone(path.coordinate_provenance,
                                     msg=option)
        # Falsy synonyms keep the default behaviour.
        paths = self.doc.paths(provenance=False)
        for path in paths:
            self.assertIsNone(path.coordinate_provenance)
        with self.assertRaises(TypeError):
            self.doc.paths(not_an_option=True)

    def test_convenience_pair_api(self):
        paths, records = self.doc.paths_with_provenance()
        self.assertEqual(len(records), len(paths))
        for path, record in zip(paths, records):
            self.assertIs(record, path.coordinate_provenance)
        # Same path selection as paths().
        plain = self.doc.paths()
        self.assertEqual([p.element for p in paths],
                         [p.element for p in plain])

        group_paths, group_records = \
            self.doc.paths_from_group_with_provenance(
                ['matrix group', 'scale group'])
        self.assertEqual(len(group_paths), 5)
        self.assertEqual(len(group_records), 5)
        for record in group_records:
            self.assertIs(record.root, self.doc.tree.getroot())

        low_paths, low_records = flattened_paths_with_provenance(
            self.doc.get_group(['matrix group']))
        self.assertEqual(len(low_records), len(low_paths))

    def test_non_recursive_group_read_keeps_ancestors(self):
        # recursive=False excludes descendant groups from the traversal,
        # but the provenance chain must still describe the ancestors that
        # were really applied to reach the group.
        group = self.doc.get_group(['matrix group'])
        paths = self.doc.paths_from_group(group, recursive=False,
                                          coordinate_provenance=True)
        self.assertTrue(paths)
        for path in paths:
            record = path.coordinate_provenance
            self.assertIs(record.root, self.doc.tree.getroot())
            # The requested group is the innermost ancestor group.
            self.assertEqual([g.get('id') for g in record.groups],
                             ['matrix group'])
            self.assertEqual(record.kind_sequence(),
                             ['root', 'group'] + ['path'])


if __name__ == '__main__':
    unittest.main()

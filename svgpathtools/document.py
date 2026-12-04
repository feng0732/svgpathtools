"""(Experimental) replacement for import/export functionality.

This module contains the `Document` class, a container for a DOM-style 
document (e.g. svg, html, xml, etc.) designed to replace and improve 
upon the IO functionality of svgpathtools (i.e. the svg2paths and 
disvg/wsvg functions). 

An Historic Note:
     The functionality in this module is meant to replace and improve 
     upon the IO functionality previously provided by the the 
     `svg2paths` and `disvg`/`wsvg` functions. 

Example:
    Typical usage looks something like the following.

        >> from svgpathtools import Document
        >> doc = Document('my_file.html')
        >> for path in doc.paths():
        >>     # Do something with the transformed Path object.
        >>     foo(path)
        >>     # Inspect the raw SVG element, e.g. change its attributes
        >>     foo(path.element)
        >>     transform = result.transform
        >>     # Use the transform that was applied to the path.
        >>     foo(path.transform)
        >> path = doc.paths()[0]
        >> # Optional: also learn how the local coordinates became these
        >> # document coordinates (ancestor groups and their transforms).
        >> record = path.coordinate_provenance
        >> record.composite_transform  # local -> document matrix
        >> [step.element for step in record.steps]
        >> foo(doc.tree)  # do stuff using ElementTree's functionality
        >> doc.display()  # display doc in OS's default application
        >> doc.save('my_new_file.html')

A Big Problem:  
    Derivatives and other functions may be messed up by 
    transforms unless transforms are flattened (and not included in 
    css)
"""

# External dependencies
from __future__ import division, absolute_import, print_function
import os
import collections
import xml.etree.ElementTree as etree
from xml.etree.ElementTree import Element, SubElement, register_namespace
from xml.dom.minidom import parseString
import warnings
from io import StringIO
from tempfile import gettempdir
from time import time
import numpy as np

# Internal dependencies
from .parser import parse_path
from .parser import parse_transform
from .svg_to_paths import (path2pathd, ellipse2pathd, line2pathd,
                           polyline2pathd, polygon2pathd, rect2pathd)
from .misctools import open_in_browser
from .path import transform, Path, is_path_segment
from .coordinate_provenance import (CoordinateProvenance, TransformStep,
                                    resolve_provenance_option)

# To maintain forward/backward compatibility
try:
    string = basestring
except NameError:
    string = str
try:
    from os import PathLike
except ImportError:
    PathLike = string

# Let xml.etree.ElementTree know about the SVG namespace
SVG_NAMESPACE = {'svg': 'http://www.w3.org/2000/svg'}
register_namespace('svg', 'http://www.w3.org/2000/svg')

# THESE MUST BE WRAPPED TO OUTPUT ElementTree.element objects
CONVERSIONS = {'path': path2pathd,
               'circle': ellipse2pathd,
               'ellipse': ellipse2pathd,
               'line': line2pathd,
               'polyline': polyline2pathd,
               'polygon': polygon2pathd,
               'rect': rect2pathd}

CONVERT_ONLY_PATHS = {'path': path2pathd}

SVG_GROUP_TAG = 'svg:g'


def flattened_paths(group, group_filter=lambda x: True,
                    path_filter=lambda x: True, path_conversions=CONVERSIONS,
                    group_search_xpath=SVG_GROUP_TAG,
                    strict_transform_parsing=False,
                    coordinate_provenance=False,
                    **provenance_options):
    """Returns the paths inside a group (recursively), expressing the
    paths in the base coordinates.

    Note that if the group being passed in is nested inside some parent
    group(s), we cannot take the parent group(s) into account, because
    xml.etree.Element has no pointer to its parent. You should use
    Document.flattened_paths_from_group(group) to flatten a specific nested group into
    the root coordinates.

    Args:
        group is an Element
        path_conversions (dict):
            A dictionary to convert from an SVG element to a path data
            string. Any element tags that are not included in this
            dictionary will be ignored (including the `path` tag). To
            only convert explicit path elements, pass in
            `path_conversions=CONVERT_ONLY_PATHS`.
        strict_transform_parsing (bool): If true, a ValueError is
            raised when a transform attribute contains invalid syntax;
            by default invalid transform substrings are skipped with
            an SVGSyntaxWarning.
        coordinate_provenance (bool): If true, every returned Path gets a
            `coordinate_provenance` attribute (a
            :class:`~svgpathtools.coordinate_provenance.CoordinateProvenance`
            record).  It lists the real element hierarchy from `group` to
            the path element (each level's own transform plus the
            cumulative transform) and the composite local-to-base
            transform, which equals `path.transform`.  The returned Path
            objects, their order and the XML tree are unchanged; without
            this option nothing extra is attached.  Note that the chain
            starts at `group`, so the base frame is the frame containing
            `group`; use `Document.paths_from_group()` for a nested group
            to get the full document basis.
        provenance_options: Optional synonym keywords for the same switch,
            e.g. ``provenance=True``; see
            :data:`svgpathtools.coordinate_provenance.PROVENANCE_OPTION_ALIASES`.
    """
    coordinate_provenance = resolve_provenance_option(
        coordinate_provenance, provenance_options)
    if not isinstance(group, Element):
        raise TypeError('Must provide an xml.etree.Element object. '
                        'Instead you provided {0}'.format(type(group)))

    # Stop right away if the group_selector rejects this group
    if not group_filter(group):
        warnings.warn('The input group [{}] (id attribute: {}) was rejected by the group filter'
                      .format(group, group.get('id')))
        return []

    # To handle the transforms efficiently, we'll traverse the tree of
    # groups depth-first using a stack of tuples.
    # The first entry in the tuple is a group element and the second
    # entry is its transform. As we pop each entry in the stack, we
    # will add all its child group elements to the stack.
    StackElement = collections.namedtuple('StackElement',
                                          ['group', 'transform', 'chain'])

    def new_stack_element(element, last_tf, last_chain, kind):
        own_tf = parse_transform(element.get('transform'),
                                 strict=strict_transform_parsing)
        tf = last_tf.dot(own_tf)
        # The chain is only built when provenance is requested; otherwise
        # it stays None so the ordinary traversal has no extra overhead.
        chain = None
        if coordinate_provenance:
            step = TransformStep(element, own_tf, tf, kind,
                                 len(last_chain))
            chain = last_chain + (step,)
        return StackElement(element, tf, chain)

    def get_relevant_children(parent, last_tf, last_chain):
        children = []
        for elem in filter(group_filter,
                           parent.iterfind(group_search_xpath, SVG_NAMESPACE)):
            children.append(new_stack_element(elem, last_tf, last_chain,
                                              'group'))
        return children

    # The traversal root; for provenance this is the outermost element of
    # the recorded chain and defines the output coordinate basis.
    traversal_root = group
    stack = [new_stack_element(group, np.identity(3), (), 'root')]

    paths = []
    while stack:
        top = stack.pop()

        # For each element type that we know how to convert into path
        # data, parse the element after confirming that the path_filter
        # accepts it.
        for key, converter in path_conversions.items():
            for path_elem in filter(path_filter, top.group.iterfind(
                    'svg:'+key, SVG_NAMESPACE)):
                own_tf = parse_transform(path_elem.get('transform'),
                                         strict=strict_transform_parsing)
                path_tf = top.transform.dot(own_tf)
                path = transform(parse_path(converter(path_elem)), path_tf)
                path.element = path_elem
                path.transform = path_tf
                if coordinate_provenance:
                    chain = top.chain + (
                        TransformStep(path_elem, own_tf, path_tf, 'path',
                                      len(top.chain)),)
                    path.coordinate_provenance = CoordinateProvenance(
                        path, path_elem, chain, root=traversal_root,
                        composite_transform=path_tf)
                paths.append(path)

        stack.extend(get_relevant_children(top.group, top.transform,
                                           top.chain))

    return paths


def flattened_paths_from_group(group_to_flatten, root, recursive=True,
                               group_filter=lambda x: True,
                               path_filter=lambda x: True,
                               path_conversions=CONVERSIONS,
                               group_search_xpath=SVG_GROUP_TAG,
                               strict_transform_parsing=False,
                               coordinate_provenance=False,
                               **provenance_options):
    """Flatten all the paths in a specific group.

    The paths will be flattened into the 'root' frame. Note that root
    needs to be an ancestor of the group that is being flattened.
    Otherwise, no paths will be returned.

    If `strict_transform_parsing` is true, a ValueError is raised when
    a transform attribute contains invalid syntax; by default invalid
    transform substrings are skipped with an SVGSyntaxWarning.

    If `coordinate_provenance` is true, every returned Path gets a
    `coordinate_provenance` record whose chain runs from `root` down
    through the ancestor groups to the path element.  Because `root` is
    the traversal root, the composite transform of the record uses the
    same coordinate basis as when flattening the whole document with a
    root-level call.  Synonym keywords (e.g. ``provenance=True``) are
    accepted too."""

    if not any(group_to_flatten is descendant for descendant in root.iter()):
        warnings.warn('The requested group_to_flatten is not a '
                      'descendant of root')
        # We will shortcut here, because it is impossible for any paths
        # to be returned anyhow.
        return []

    # We create a set of the unique IDs of each element that we wish to
    # flatten, if those elements are groups. Any groups outside of this
    # set will be skipped while we flatten the paths.
    desired_groups = set()
    if recursive:
        for group in group_to_flatten.iter():
            desired_groups.add(id(group))
    else:
        desired_groups.add(id(group_to_flatten))

    ignore_paths = set()
    # Use breadth-first search to find the path to the group that we care about
    if root is not group_to_flatten:
        search = [[root]]
        route = None
        while search:
            top = search.pop(0)
            frontier = top[-1]
            for child in frontier.iterfind(group_search_xpath, SVG_NAMESPACE):
                if child is group_to_flatten:
                    route = top
                    break
                future_top = list(top)
                future_top.append(child)
                search.append(future_top)

            if route is not None:
                for group in route:
                    # Add each group from the root to the parent of the desired group
                    # to the list of groups that we should traverse. This makes sure
                    # that paths will not stop before reaching the desired
                    # group.
                    desired_groups.add(id(group))
                    for key in path_conversions.keys():
                        for path_elem in group.iterfind('svg:'+key, SVG_NAMESPACE):
                            # Add each path in the parent groups to the list of paths
                            # that should be ignored. The user has not requested to
                            # flatten the paths of the parent groups, so we should not
                            # include any of these in the result.
                            ignore_paths.add(id(path_elem))
                break

        if route is None:
            raise ValueError('The group_to_flatten is not a descendant of the root!')

    def desired_group_filter(x):
        return (id(x) in desired_groups) and group_filter(x)

    def desired_path_filter(x):
        return (id(x) not in ignore_paths) and path_filter(x)

    return flattened_paths(root, desired_group_filter, desired_path_filter,
                           path_conversions, group_search_xpath,
                           strict_transform_parsing=strict_transform_parsing,
                           coordinate_provenance=coordinate_provenance,
                           **provenance_options)


def flattened_paths_with_provenance(group, **kwargs):
    """Like :func:`flattened_paths`, returning ``(paths, provenances)``.

    The second list holds one
    :class:`~svgpathtools.coordinate_provenance.CoordinateProvenance`
    record per path, in the same order; it is empty when the path list is
    empty.  Provenance is always enabled here, so callers do not need to
    pass ``coordinate_provenance=True`` themselves.
    """
    kwargs.pop('coordinate_provenance', None)
    paths = flattened_paths(group, coordinate_provenance=True, **kwargs)
    return paths, [path.coordinate_provenance for path in paths]


def flattened_paths_from_group_with_provenance(group_to_flatten, root,
                                               **kwargs):
    """Like :func:`flattened_paths_from_group`, returning a pair.

    Returns ``(paths, provenances)`` aligned by position; provenance is
    always enabled.
    """
    kwargs.pop('coordinate_provenance', None)
    paths = flattened_paths_from_group(
        group_to_flatten, root, coordinate_provenance=True, **kwargs)
    return paths, [path.coordinate_provenance for path in paths]


class Document:
    def __init__(self, filepath=None, strict_transform_parsing=False):
        """
        A container for a DOM-style SVG document.

        The `Document` class provides a simple interface to modify and analyze
        the path elements in a DOM-style document.  The DOM-style document is
        parsed into an ElementTree object (stored in the `tree` attribute).

        This class provides functions for extracting SVG data into Path objects.
        The output Path objects will be transformed based on their parent groups.

        Args:
            filepath (str or file-like): The filepath of the
                DOM-style object or a file-like object containing it.
            strict_transform_parsing (bool): If true, a ValueError is
                raised when a transform attribute containing invalid
                syntax is parsed (transforms are parsed lazily, by
                `paths()` and `paths_from_group()`); by default invalid
                transform substrings are skipped with an
                SVGSyntaxWarning.
        """
        self.strict_transform_parsing = strict_transform_parsing

        # strings are interpreted as file location everything else is treated as
        # file-like object and passed to the xml parser directly
        from_filepath = isinstance(filepath, string) or isinstance(filepath, PathLike)
        self.original_filepath = os.path.abspath(filepath) if from_filepath else None

        if filepath is None:
            self.tree = etree.ElementTree(Element('svg'))
        else:
            # parse svg to ElementTree object
            self.tree = etree.parse(filepath)

        self.root = self.tree.getroot()

    @classmethod
    def from_svg_string(cls, svg_string, strict_transform_parsing=False):
        """Constructor for creating a Document object from a string."""
        # wrap string into StringIO object
        svg_file_obj = StringIO(svg_string)
        # create document from file object
        return Document(svg_file_obj,
                        strict_transform_parsing=strict_transform_parsing)

    def paths(self, group_filter=lambda x: True,
              path_filter=lambda x: True, path_conversions=CONVERSIONS,
              coordinate_provenance=False, **provenance_options):
        """Returns a list of all paths in the document.

        Note that any transform attributes are applied before returning
        the paths.

        If `coordinate_provenance` is true, each returned Path carries a
        `coordinate_provenance` record.  The traversal starts at the
        document root, so the record's chain covers the real group
        hierarchy from the document root to the path element and its
        composite transform maps local coordinates to the document
        coordinates used by the flattened paths.  Synonym keywords
        (e.g. ``provenance=True``) are accepted too.
        """
        return flattened_paths(
            self.tree.getroot(), group_filter, path_filter, path_conversions,
            strict_transform_parsing=self.strict_transform_parsing,
            coordinate_provenance=coordinate_provenance,
            **provenance_options)

    def paths_from_group(self, group, recursive=True, group_filter=lambda x: True,
                         path_filter=lambda x: True, path_conversions=CONVERSIONS,
                         coordinate_provenance=False, **provenance_options):
        """Returns the paths inside a group, flattened into document
        coordinates.

        If `coordinate_provenance` is true, each returned Path carries a
        `coordinate_provenance` record.  The traversal starts at the
        document root (even for a nested group), so the record's chain
        and composite transform use exactly the same document coordinate
        basis as `paths()` does for the same path.  Synonym keywords
        (e.g. ``provenance=True``) are accepted too.
        """
        if all(isinstance(s, string) for s in group):
            # If we're given a list of strings, assume it represents a
            # nested sequence
            group = self.get_group(group)
        elif not isinstance(group, Element):
            raise TypeError(
                'Must provide a list of strings that represent a nested '
                'group name, or provide an xml.etree.Element object. '
                'Instead you provided {0}'.format(group))

        if group is None:
            warnings.warn("Could not find the requested group!")
            return []

        return flattened_paths_from_group(
            group, self.tree.getroot(), recursive, group_filter, path_filter,
            path_conversions,
            strict_transform_parsing=self.strict_transform_parsing,
            coordinate_provenance=coordinate_provenance,
            **provenance_options)

    def paths_with_provenance(self, group_filter=lambda x: True,
                              path_filter=lambda x: True,
                              path_conversions=CONVERSIONS):
        """Returns ``(paths, provenances)`` for the whole document.

        This is a convenience wrapper around
        ``paths(coordinate_provenance=True)``: the first item is the usual
        list of flattened Path objects and the second holds one
        :class:`~svgpathtools.coordinate_provenance.CoordinateProvenance`
        record per path, in the same order.  Path selection and the
        document coordinate basis are exactly those of :meth:`paths`.
        """
        paths = self.paths(group_filter, path_filter, path_conversions,
                           coordinate_provenance=True)
        return paths, [path.coordinate_provenance for path in paths]

    def paths_from_group_with_provenance(self, group, recursive=True,
                                         group_filter=lambda x: True,
                                         path_filter=lambda x: True,
                                         path_conversions=CONVERSIONS):
        """Returns ``(paths, provenances)`` for a group.

        Convenience wrapper around
        ``paths_from_group(..., coordinate_provenance=True)``; the
        document coordinate basis is the same as for :meth:`paths`.
        """
        paths = self.paths_from_group(
            group, recursive, group_filter, path_filter, path_conversions,
            coordinate_provenance=True)
        return paths, [path.coordinate_provenance for path in paths]

    def add_path(self, path, attribs=None, group=None):
        """Add a new path to the SVG."""

        # If not given a parent, assume that the path does not have a group
        if group is None:
            group = self.tree.getroot()

        # If given a list of strings (one or more), assume it represents
        # a sequence of nested group names
        elif len(group) > 0 and all(isinstance(elem, str) for elem in group):
            group = self.get_or_add_group(group)

        elif not isinstance(group, Element):
            raise TypeError(
                'Must provide a list of strings or an xml.etree.Element '
                'object. Instead you provided {0}'.format(group))

        else:
            # Make sure that the group belongs to this Document object
            if not self.contains_group(group):
                warnings.warn('The requested group does not belong to '
                              'this Document')

        # TODO: It might be better to use duck-typing here with a try-except
        if isinstance(path, Path):
            path_svg = path.d()
        elif is_path_segment(path):
            path_svg = Path(path).d()
        elif isinstance(path, string):
            # Assume this is a valid d-string.
            # TODO: Should we sanity check the input string?
            path_svg = path
        else:
            raise TypeError(
                'Must provide a Path, a path segment type, or a valid '
                'SVG path d-string. Instead you provided {0}'.format(path))

        if attribs is None:
            attribs = {}
        else:
            attribs = attribs.copy()

        attribs['d'] = path_svg

        return SubElement(group, 'path', attribs)

    def contains_group(self, group):
        return any(group is owned for owned in self.tree.iter())

    def get_group(self, nested_names, name_attr='id'):
        """Get a group from the tree, or None if the requested group
        does not exist. Use get_or_add_group(~) if you want a new group
        to be created if it did not already exist.

        `nested_names` is a list of strings which represent group names.
        Each group name will be nested inside of the previous group name.

        `name_attr` is the group attribute that is being used to
        represent the group's name. Default is 'id', but some SVGs may
        contain custom name labels, like 'inkscape:label'.

        Returns the request group. If the requested group did not
        exist, this function will return a None value.
        """
        group = self.tree.getroot()
        # Drill down through the names until we find the desired group
        while len(nested_names):
            prev_group = group
            next_name = nested_names.pop(0)
            for elem in group.iterfind(SVG_GROUP_TAG, SVG_NAMESPACE):
                if elem.get(name_attr) == next_name:
                    group = elem
                    break

            if prev_group is group:
                # The nested group could not be found, so we return None
                return None

        return group

    def get_or_add_group(self, nested_names, name_attr='id'):
        """Get a group from the tree, or add a new one with the given
        name structure.

        `nested_names` is a list of strings which represent group names.
        Each group name will be nested inside of the previous group name.

        `name_attr` is the group attribute that is being used to
        represent the group's name. Default is 'id', but some SVGs may
        contain custom name labels, like 'inkscape:label'.

        Returns the requested group. If the requested group did not
        exist, this function will create it, as well as all parent
        groups that it requires. All created groups will be left with
        blank attributes.

        """
        group = self.tree.getroot()
        # Drill down through the names until we find the desired group
        while len(nested_names):
            prev_group = group
            next_name = nested_names.pop(0)
            for elem in group.iterfind(SVG_GROUP_TAG, SVG_NAMESPACE):
                if elem.get(name_attr) == next_name:
                    group = elem
                    break

            if prev_group is group:
                # The group we're looking for does not exist, so let's
                # create the group structure
                nested_names.insert(0, next_name)

                while nested_names:
                    next_name = nested_names.pop(0)
                    group = self.add_group({'id': next_name}, group)
                # Now nested_names will be empty, so the topmost
                # while-loop will end
        return group

    def add_group(self, group_attribs=None, parent=None):
        """Add an empty group element to the SVG."""
        if parent is None:
            parent = self.tree.getroot()
        elif not self.contains_group(parent):
            warnings.warn('The requested group {0} does not belong to '
                          'this Document'.format(parent))

        if group_attribs is None:
            group_attribs = {}
        else:
            group_attribs = group_attribs.copy()

        return SubElement(parent, '{{{0}}}g'.format(
            SVG_NAMESPACE['svg']), group_attribs)

    def __repr__(self):
        return etree.tostring(self.tree.getroot()).decode()

    def pretty(self, **kwargs):
        return parseString(repr(self)).toprettyxml(**kwargs)

    def save(self, filepath, prettify=False, **kwargs):
        with open(filepath, 'w+') as output_svg:
            if prettify:
                output_svg.write(self.pretty(**kwargs))
            else:
                output_svg.write(repr(self))

    def display(self, filepath=None):
        """Displays/opens the doc using the OS's default application."""

        if filepath is None:
            if self.original_filepath is None: # created from empty Document
                orig_name, ext = 'unnamed', '.svg'
            else:
                orig_name, ext = \
                    os.path.splitext(os.path.basename(self.original_filepath))
            tmp_name = orig_name + '_' + str(time()).replace('.', '-') + ext
            filepath = os.path.join(gettempdir(), tmp_name)

        # write to a (by default temporary) file
        with open(filepath, 'w') as output_svg:
            output_svg.write(repr(self))

        open_in_browser(filepath)

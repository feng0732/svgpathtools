"""Optional coordinate provenance for flattened SVG paths.

``Document.paths()`` and ``Document.paths_from_group()`` return
:class:`svgpathtools.Path` objects whose coordinates have already been
transformed into the document coordinate system by applying every
``transform`` attribute found on the path element and on the groups
between it and the document root.  The transformed geometry alone does
not say *where it came from*: a downstream editor may still need to know
which ancestor groups contributed which matrix, and how to map the
original local coordinates onto the flattened ones.

This submodule makes that information available as an opt-in side
channel:

* :class:`TransformStep` records one level of the hierarchy -- the
  element whose ``transform`` attribute was applied, that element's own
  local matrix, and the cumulative matrix up to that level.
* :class:`CoordinateProvenance` ties a flattened :class:`Path` to the
  full chain of steps, from the traversal root down to the path element,
  and exposes the composite local-to-document transform.

The records reference the *actual* ``xml.etree.ElementTree.Element``
objects that were traversed, so they describe the real SVG hierarchy
without touching the XML tree.  When the feature is not requested the
parsing results are exactly the same objects, in the same order, as
before.

Coordinate basis
----------------
The flattened coordinates produced by a traversal are expressed in the
frame that *contains* the traversal root: the root element's own
``transform`` is applied (if present), just like every inner transform.
For ``Document.paths()`` and ``Document.paths_from_group()`` the
traversal always starts at the document root, so both APIs use the same
document coordinate basis.  Provenance therefore also uses that one
basis: the composite matrix returned here maps the path's original local
coordinates (as written in its ``d`` attribute / shape attributes) to
the same document coordinates that the flattened ``Path`` already uses.

``flattened_paths(group)`` is the low-level entry point and has no
knowledge of the ancestors *above* ``group`` (``ElementTree`` elements
do not point at their parents).  Its provenance chain consequently
starts at ``group`` and its basis is the frame containing ``group``.
Use ``Document.paths_from_group()`` when the full document basis is
needed for a nested group.
"""

# External dependencies
from __future__ import division, absolute_import, print_function
import numpy as np

#: Accepted keyword spellings for the opt-in switch.  The canonical name is
#: ``coordinate_provenance``; the others are accepted so callers can use the
#: wording they find natural.  All are resolved by
#: :func:`resolve_provenance_option`.
PROVENANCE_OPTION_ALIASES = (
    'provenance',
    'return_provenance',
    'with_provenance',
    'include_provenance',
    'record_provenance',
    'track_provenance',
    'coordinate_source',
)


def resolve_provenance_option(canonical=False, options=None):
    """Combine the canonical switch with any alias keywords.

    Args:
        canonical (bool): value of the explicit `coordinate_provenance` flag.
        options (dict or None): extra keyword arguments supplied by the
            caller; keys must come from :data:`PROVENANCE_OPTION_ALIASES`.

    Returns:
        bool: True when either the canonical switch or any alias is truthy.

    Raises:
        TypeError: if an unknown extra keyword is supplied.
    """
    if not options:
        return bool(canonical)
    unknown = [key for key in options
               if key not in PROVENANCE_OPTION_ALIASES]
    if unknown:
        raise TypeError(
            "Unknown provenance option(s) {0}; accepted spellings are "
            "'coordinate_provenance' and {1}".format(
                ', '.join(repr(key) for key in unknown),
                ', '.join(repr(alias) for alias in PROVENANCE_OPTION_ALIASES)))
    return bool(canonical) or any(bool(value) for value in options.values())


def _localname(tag):
    """Return the local part of a possibly namespaced ElementTree tag."""
    if isinstance(tag, str) and '}' in tag:
        return tag.rsplit('}', 1)[1]
    return tag


def _to_point(z):
    """Convert a complex number or a 2D sequence into a 3x1 column vector."""
    if isinstance(z, complex) or isinstance(z, (int, float, np.number)):
        return np.array([[float(np.real(z))], [float(np.imag(z))], [1.0]])
    values = tuple(z)
    if len(values) != 2:
        raise ValueError('Expected a complex number or a 2D point, '
                         'received {0!r}'.format(z))
    return np.array([[float(values[0])], [float(values[1])], [1.0]])


def _from_point(vector):
    return complex(float(vector.item(0)), float(vector.item(1)))


class TransformStep(object):
    """One level of an SVG element hierarchy that contributed a transform.

    Attributes
    ----------
    element : xml.etree.ElementTree.Element
        The real element at this level: the traversal root, an ancestor
        ``<g>``, or the path-like element itself.
    own_transform : numpy.ndarray
        3x3 homogeneous matrix parsed from *this element's own*
        ``transform`` attribute (identity when the attribute is absent).
        Aliases: ``transform``, ``matrix``, ``local_transform``.
    cumulative_transform : numpy.ndarray
        3x3 matrix obtained by composing every ``own_transform`` from the
        traversal root down to and including this level.  Aliases:
        ``cumulative``, ``composite_transform``.
    kind : str
        ``'root'`` for the traversal root, ``'group'`` for an ancestor
        group, or ``'path'`` for the path-like element whose geometry was
        flattened.
    level : int
        Zero-based depth in the chain; ``0`` is the traversal root.
    """

    __slots__ = ('element', 'own_transform', 'cumulative_transform',
                 'kind', 'level')

    def __init__(self, element, own_transform, cumulative_transform,
                 kind, level):
        self.element = element
        self.own_transform = own_transform
        self.cumulative_transform = cumulative_transform
        self.kind = kind
        self.level = level

    # Common aliases -----------------------------------------------------
    @property
    def transform(self):
        return self.own_transform

    @property
    def matrix(self):
        return self.own_transform

    @property
    def local_transform(self):
        return self.own_transform

    @property
    def cumulative(self):
        return self.cumulative_transform

    @property
    def composite_transform(self):
        return self.cumulative_transform

    @property
    def depth(self):
        return self.level

    @property
    def id(self):
        """The element's ``id`` attribute (``None`` if absent)."""
        return self.element.get('id')

    @property
    def tag(self):
        return self.element.tag

    @property
    def localname(self):
        return _localname(self.element.tag)

    @property
    def is_root(self):
        return self.kind == 'root'

    @property
    def is_path(self):
        return self.kind == 'path'

    @property
    def is_group(self):
        """True when this level is a real SVG ``<g>`` element.

        Note that the traversal root may itself be a ``<g>``; it is then
        both ``is_root`` and ``is_group``.
        """
        return (not self.is_path) and _localname(self.element.tag) == 'g'

    def to_dict(self):
        return {
            'element': self.element,
            'id': self.id,
            'tag': self.tag,
            'kind': self.kind,
            'level': self.level,
            'transform': self.own_transform,
            'own_transform': self.own_transform,
            'cumulative_transform': self.cumulative_transform,
        }

    def __repr__(self):
        return ('TransformStep(kind={0!r}, level={1}, id={2!r}, '
                'transform={3})'.format(self.kind, self.level, self.id,
                                        self.own_transform.tolist()))


class CoordinateProvenance(object):
    """Trace of how a flattened path's coordinates were produced.

    A provenance record is attached to each flattened
    :class:`svgpathtools.Path` as ``path.coordinate_provenance`` when the
    ``coordinate_provenance=True`` option is passed to
    ``Document.paths()``, ``Document.paths_from_group()``,
    ``flattened_paths()`` or ``flattened_paths_from_group()``.

    Attributes
    ----------
    path : svgpathtools.Path
        The flattened ``Path`` object that carries this record.  This is
        the very object returned by the flattening function; provenance
        never creates a copy.
    element : xml.etree.ElementTree.Element
        The original path-like element the geometry was parsed from.
        Identical to ``path.element``.
    steps : tuple of TransformStep
        The hierarchy chain, ordered from the traversal root (outermost)
        to the path element (innermost).  Aliases: ``chain``, ``levels``,
        ``sources``.
    root : xml.etree.ElementTree.Element or None
        The element the traversal started at.  For ``Document.paths()``
        and ``Document.paths_from_group()`` this is the document root;
        their shared coordinate basis is this element's containing frame.
    composite_transform : numpy.ndarray
        The 3x3 homogeneous matrix mapping the path's original local
        coordinates to the flattened (document) coordinates.  It equals
        ``path.transform``.  Aliases: ``matrix``, ``transform``,
        ``local_to_document``, ``document_transform``.
    """

    __slots__ = ('path', 'element', 'steps', 'root',
                 '_composite_transform', '_inverse_transform')

    def __init__(self, path, element, steps, root=None,
                 composite_transform=None):
        steps = tuple(steps)
        self.path = path
        self.element = element
        self.steps = steps
        self.root = root
        if composite_transform is None:
            composite_transform = np.identity(3)
            for step in steps:
                composite_transform = composite_transform.dot(
                    step.own_transform)
        self._composite_transform = np.asarray(composite_transform, dtype=float)
        self._inverse_transform = None

    # Chain access -------------------------------------------------------
    @property
    def chain(self):
        return self.steps

    @property
    def levels(self):
        return self.steps

    @property
    def sources(self):
        return self.steps

    @property
    def ancestors(self):
        """All non-path levels (traversal root and ancestor groups)."""
        return tuple(step for step in self.steps if not step.is_path)

    @property
    def groups(self):
        """The real SVG ``<g>`` elements in the chain, outermost first."""
        return tuple(step.element for step in self.steps if step.is_group)

    group_elements = groups

    @property
    def ancestor_groups(self):
        """Alias for :attr:`groups`."""
        return self.groups

    @property
    def path_step(self):
        """The innermost :class:`TransformStep` (the path element itself)."""
        return self.steps[-1] if self.steps else None

    def kind_sequence(self):
        """The ``kind`` of each level, from the root to the path element."""
        return [step.kind for step in self.steps]

    def element_sequence(self):
        """The real element at each level, from the root to the path."""
        return [step.element for step in self.steps]

    # Composite transform -------------------------------------------------
    @property
    def composite_transform(self):
        return self._composite_transform

    @property
    def transform(self):
        return self._composite_transform

    @property
    def matrix(self):
        return self._composite_transform

    @property
    def local_to_document(self):
        return self._composite_transform

    @property
    def document_transform(self):
        return self._composite_transform

    @property
    def inverse_transform(self):
        """The matrix mapping document coordinates back to local ones."""
        if self._inverse_transform is None:
            self._inverse_transform = np.linalg.inv(self._composite_transform)
        return self._inverse_transform

    # Coordinate basis ----------------------------------------------------
    @property
    def basis(self):
        """The element whose containing frame is the output coordinate basis."""
        return self.root

    @property
    def document_basis(self):
        """Alias for :attr:`basis`; see the module docstring."""
        return self.root

    @property
    def root_id(self):
        return None if self.root is None else self.root.get('id')

    # Point mapping -------------------------------------------------------
    def to_document(self, point):
        """Map a local coordinate to the flattened coordinate."""
        return _from_point(self._composite_transform.dot(_to_point(point)))

    document_point = to_document
    transform_point = to_document

    def to_local(self, point):
        """Map a flattened coordinate back to the path's local coordinate."""
        return _from_point(self.inverse_transform.dot(_to_point(point)))

    local_point = to_local

    def to_dict(self, include_steps=True):
        result = {
            'path': self.path,
            'element': self.element,
            'root': self.root,
            'composite_transform': self._composite_transform,
            'transform': self._composite_transform,
            'groups': self.groups,
            'basis': self.root,
        }
        if include_steps:
            result['steps'] = self.steps
        return result

    def __len__(self):
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    def __getitem__(self, index):
        return self.steps[index]

    def __repr__(self):
        return ('CoordinateProvenance(element_id={0!r}, steps={1}, '
                'composite_transform={2})'.format(
                    self.element.get('id'), len(self.steps),
                    self._composite_transform.tolist()))


def coordinate_provenances(paths):
    """Return the provenance records of a flattened path list.

    Elements for which provenance was not recorded are skipped, so the
    result is empty when the flattening was run without
    ``coordinate_provenance=True``.

    For convenience a single :class:`svgpathtools.Path` is accepted (its
    one record, or an empty list when it has none), as is a
    :class:`svgpathtools.Document` (whose paths are then flattened with
    provenance enabled).
    """
    if hasattr(paths, 'paths') and callable(getattr(paths, 'paths')):
        # A Document: flatten it with provenance enabled.
        paths = paths.paths(coordinate_provenance=True)
    else:
        from .path import Path
        if isinstance(paths, Path) or not _is_iterable_paths(paths):
            paths = [paths]
    records = []
    for path in paths:
        record = getattr(path, 'coordinate_provenance', None)
        if record is not None:
            records.append(record)
    return records


def _is_iterable_paths(value):
    if isinstance(value, (str, bytes)):
        return False
    try:
        iter(value)
    except TypeError:
        return False
    return True


# Descriptive alias for callers that prefer the longer name.
get_coordinate_provenances = coordinate_provenances

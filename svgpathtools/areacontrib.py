"""Traceable signed-area contributions for closed contours.

This submodule decomposes the signed area returned by
:meth:`svgpathtools.Path.area` into one contribution per *original* path
segment while keeping a direct reference to both that segment and the
closed contour it belongs to.  It is meant for contour editors that need
to explain *which segments contribute* the signed area of a closed figure
made of mixed line and Bezier (and arc) segments.

Integration convention
----------------------
For a segment parameterized in its stored direction as
``z(t) = x(t) + i*y(t)``, ``0 <= t <= 1``, the canonical contribution is

.. math::

    c_s = \\int_0^1 x(t)\\,y'(t)\\,dt.

This is exactly the per-segment term summed by ``Path.area`` (Green's
theorem: ``A = \\oint x\\,dy``).  In the complex plane used by
svgpathtools (real axis = x pointing right, imaginary axis = y pointing
up) the sum over a closed contour is positive for counter-clockwise
traversal and negative for clockwise traversal -- the same direction
convention as ``Path.area``.  Holes are simply contours drawn with the
opposite winding direction, so their signed contributions subtract in
the aggregate.

``Line``, ``QuadraticBezier`` and ``CubicBezier`` segments are integrated
exactly because their coordinates are polynomials in ``t``.  ``Arc``
segments are expanded into chord polylines with the same rule as
``Path.area`` (``num_lines = ceil(arc.length() / chord_length)``, uniformly
spaced samples) and the arc's contribution is the sum of its chord-line
terms.  The ``chord_length`` precision convention therefore matches
``Path.area`` exactly.

Two additional allocations are recorded for editors that prefer the
classical shoelace/fan view:

* ``symmetric_value`` -- ``0.5 * integral(x dy - y dx)`` (Green's symmetric
  form, origin-referenced);
* ``fan_value`` -- the same symmetric form with the reference point moved
  to the contour's start point (the signed area swept by the radius from
  the contour anchor to the segment).

For every closed contour all three allocations sum to the same signed
area.  The canonical ``value`` is the term-by-term decomposition of the
existing ``Path.area`` query.

Coordinate translation
----------------------
Translating the whole geometry by ``w = dx + i*dy`` (``z -> z + w``)
changes a canonical contribution by

.. math::

    c_s' - c_s = dx * (y_1 - y_0),

where ``(x_0, y_0)`` and ``(x_1, y_1)`` are the segment's endpoints.
Summing over a closed contour the endpoint y-displacements telescope to
zero, so the contour's total signed area is translation invariant; the
per-record deltas are available through
:meth:`AreaContribution.translation_delta` and
:meth:`ContourAreaReport.translation_deltas`.  The input geometry is
never mutated by any function in this module.
"""

# External dependencies
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

# Internal dependencies
from .path import Arc, Line, Path
from .polytools import imag, real

#: Default chord length used when approximating Arc segments.  This is the
#: same default as :meth:`svgpathtools.Path.area`.
DEFAULT_CHORD_LENGTH = 1e-4

#: Canonical convention identifier (see module docstring).
CONVENTION_X_DY = "green_x_dy"
#: Symmetric Green convention ``1/2 * integral(x dy - y dx)``.
CONVENTION_SYMMETRIC = "green_symmetric_half"
#: Symmetric Green convention anchored at the contour start point.
CONVENTION_ANCHORED_FAN = "green_fan_at_contour_start"

#: The convention used for :attr:`AreaContribution.value`.
CONVENTION = CONVENTION_X_DY

CONVENTION_DESCRIPTION = (
    "Canonical segment contribution c_s = integral_0^1 "
    "Re(z(t)) * Im(z'(t)) dt (Green's theorem, A = contour integral of "
    "x dy); polynomial segments integrated exactly, Arc segments "
    "expanded into chord lines with the same chord_length rule as "
    "Path.area(). Positive sum means counter-clockwise parameterization "
    "in the complex plane (y up); negative means clockwise."
)

# Keys exposed by the mapping-style access of :class:`AreaContribution`.
_RECORD_KEYS = (
    "value",
    "contribution",
    "signed_area",
    "area",
    "fan_value",
    "symmetric_value",
    "convention",
    "segment",
    "segment_index",
    "source_path",
    "path",
    "contour",
    "contour_index",
    "contour_segment_index",
    "source_index",
    "chord_length",
    "arc_chord_count",
    "anchor",
)

_NUMERIC_ALIASES = ("contribution", "signed_area", "area")


def _validate_chord_length(chord_length):
    if not isinstance(chord_length, (int, float, np.number)) or \
            chord_length <= 0:
        raise ValueError(
            "chord_length must be a positive number, got {!r}".format(
                chord_length))


def _poly_integral(poly):
    """Evaluate ``integral_0^1 poly(t) dt`` for a numpy poly1d."""
    antiderivative = poly.integ()
    return float(antiderivative(1) - antiderivative(0))


def _x_dy_term(segment):
    """Return ``integral_0^1 x(t) * y'(t) dt`` for a polynomial segment."""
    z_poly = segment.poly()
    x_poly = real(z_poly)
    dy_poly = imag(z_poly).deriv()
    return _poly_integral(x_poly * dy_poly)


def _green_terms(segment, anchor):
    """Return the three allocation terms for one polynomial segment.

    Returns ``(c_xdy, c_symmetric_origin, c_fan_anchor)`` where
    ``anchor`` is a complex number used as the fan reference point.
    """
    z_poly = segment.poly()
    x_poly = real(z_poly)
    y_poly = imag(z_poly)
    dx_poly = x_poly.deriv()
    dy_poly = y_poly.deriv()

    c_xdy = _poly_integral(x_poly * dy_poly)
    c_ydx = _poly_integral(y_poly * dx_poly)
    c_symmetric = 0.5 * (c_xdy - c_ydx)

    ax, ay = anchor.real, anchor.imag
    # integral of dy/dx over t equals the endpoint coordinate span; using
    # the polynomial antiderivative keeps the arithmetic uniform.
    delta_y = _poly_integral(dy_poly)
    delta_x = _poly_integral(dx_poly)
    c_fan = 0.5 * (c_xdy - c_ydx
                   - ax * delta_y + ay * delta_x)
    return c_xdy, c_symmetric, c_fan


def arc_chord_segments(arc, chord_length=DEFAULT_CHORD_LENGTH):
    """Piecewise-linear chord approximation of an :class:`Arc`.

    Uses exactly the same sampling rule as ``Path.area``: the number of
    chords is ``ceil(arc.length() / chord_length)`` and the sample
    parameters are uniformly spaced on ``[0, 1]``.
    """
    _validate_chord_length(chord_length)
    num_lines = int(np.ceil(arc.length() / chord_length))
    if num_lines < 1:
        num_lines = 1
    t_values = np.linspace(0.0, 1.0, num_lines + 1)
    points = [arc.point(t) for t in t_values]
    return [Line(points[i], points[i + 1])
            for i in range(num_lines)]


def segment_area_contribution(segment, chord_length=DEFAULT_CHORD_LENGTH):
    """Canonical signed-area contribution of a single original segment.

    For :class:`Arc` segments the value is the sum of the chord-line
    contributions produced by :func:`arc_chord_segments`.
    """
    _validate_chord_length(chord_length)
    if isinstance(segment, Arc):
        chords = arc_chord_segments(segment, chord_length)
        return sum(_x_dy_term(chord) for chord in chords)
    return _x_dy_term(segment)


class AreaContribution(object):
    """Traceable signed-area contribution of one original segment.

    Attributes
    ----------
    value : float
        Canonical contribution ``c_s = integral x dy`` (the term summed
        by ``Path.area``).  Aliases: ``contribution``, ``signed_area``,
        ``area``.
    fan_value : float
        Symmetric Green contribution ``1/2 integral (x dy - y dx)``
        referenced to :attr:`anchor` (the contour start point).  For a
        closed contour the sum of ``fan_value`` equals the signed area.
    symmetric_value : float
        Origin-referenced symmetric Green contribution.
    segment : PathSegment
        The *original* segment object from the input geometry (identity
        preserved; the record never references a copy).
    segment_index : int
        Index of :attr:`segment` inside :attr:`source_path`.
    source_path : Path
        The original input :class:`Path` containing the segment.  This may
        be a composite path holding several disconnected subpaths.  Alias:
        ``path``.
    contour : Path
        The closed contour (continuous subpath) that owns the segment.
    contour_index : int
        Zero-based index of the owning contour within the analyzed
        collection (batch).
    contour_segment_index : int
        Index of the segment within :attr:`contour`.
    source_index : int or None
        Index of :attr:`source_path` within a multi-path input batch.
    chord_length : float
        Arc chord approximation length in effect.
    arc_chord_count : int
        Number of chord lines used for an :class:`Arc` segment (0 for
        line/Bezier segments, which are integrated exactly).
    convention : str
        Identifier of the integration convention behind ``value``.
    anchor : complex
        Reference point used for ``fan_value`` (contour start).
    """

    __slots__ = (
        "_value", "_fan_value", "_symmetric_value",
        "segment", "segment_index", "source_path", "contour",
        "contour_index", "contour_segment_index", "source_index",
        "chord_length", "arc_chord_count", "convention", "anchor",
    )

    def __init__(self, value, segment, segment_index, source_path, contour,
                 contour_index, contour_segment_index, chord_length,
                 fan_value=None, symmetric_value=None,
                 arc_chord_count=0, convention=CONVENTION, anchor=0j,
                 source_index=None):
        self._value = float(value)
        self._fan_value = float(self._value if fan_value is None
                                else fan_value)
        self._symmetric_value = float(self._value if symmetric_value is None
                                      else symmetric_value)
        self.segment = segment
        self.segment_index = int(segment_index)
        self.source_path = source_path
        self.contour = contour
        self.contour_index = int(contour_index)
        self.contour_segment_index = int(contour_segment_index)
        self.source_index = source_index
        self.chord_length = float(chord_length)
        self.arc_chord_count = int(arc_chord_count)
        self.convention = convention
        self.anchor = anchor

    # -- primary numeric value -------------------------------------------
    @property
    def value(self):
        """Canonical signed contribution (``integral x dy``)."""
        return self._value

    @property
    def contribution(self):
        """Alias for :attr:`value`."""
        return self._value

    @property
    def signed_area(self):
        """Alias for :attr:`value` (the segment's signed area term)."""
        return self._value

    @property
    def area(self):
        """Alias for :attr:`value`."""
        return self._value

    @property
    def fan_value(self):
        """Anchor-referenced symmetric Green contribution."""
        return self._fan_value

    @property
    def symmetric_value(self):
        """Origin-referenced symmetric Green contribution."""
        return self._symmetric_value

    @property
    def sign(self):
        """+1 for a positive contribution, -1 for negative, 0 for zero."""
        if self._value > 0.0:
            return 1
        if self._value < 0.0:
            return -1
        return 0

    def endpoint_y_span(self):
        """``y_end - y_start`` of the original segment."""
        return self.segment.end.imag - self.segment.start.imag

    def endpoint_x_span(self):
        """``x_end - x_start`` of the original segment."""
        return self.segment.end.real - self.segment.start.real

    def translation_delta(self, shift):
        """Change of :attr:`value` if the geometry is translated by ``shift``.

        Under the canonical ``integral x dy`` convention the change is
        ``shift.real * (y_end - y_start)``.
        """
        shift = complex(shift)
        return shift.real * self.endpoint_y_span()

    def translated_value(self, shift):
        """Canonical contribution after translating geometry by ``shift``."""
        return self._value + self.translation_delta(shift)

    def fan_translation_delta(self, shift):
        """Change of ``symmetric_value`` (fixed origin) under translation."""
        shift = complex(shift)
        return 0.5 * (shift.real * self.endpoint_y_span()
                      - shift.imag * self.endpoint_x_span())

    # -- mapping / serialization helpers ---------------------------------
    def __getitem__(self, key):
        if key in _NUMERIC_ALIASES:
            return self._value
        if key == "path":
            return self.source_path
        if key in _RECORD_KEYS:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        return _RECORD_KEYS

    def to_dict(self):
        """Plain-data representation (complex points stay as complex)."""
        return {key: self[key] for key in _RECORD_KEYS}

    # -- numeric / sequence convenience ----------------------------------
    def __float__(self):
        return self._value

    def __index__(self):
        raise TypeError("AreaContribution is not an integer index")

    def __add__(self, other):
        if isinstance(other, AreaContribution):
            return self._value + other._value
        return self._value + other

    def __radd__(self, other):
        return other + self._value

    def __sub__(self, other):
        if isinstance(other, AreaContribution):
            return self._value - other._value
        return self._value - other

    def __rsub__(self, other):
        return other - self._value

    def __mul__(self, other):
        return self._value * other

    def __rmul__(self, other):
        return other * self._value

    def __truediv__(self, other):
        return self._value / other

    def __eq__(self, other):
        if isinstance(other, AreaContribution):
            return (self._value == other._value
                    and self.contour_index == other.contour_index
                    and self.segment_index == other.segment_index)
        if isinstance(other, (int, float, np.number)):
            return self._value == float(other)
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return hash((self.contour_index, self.contour_segment_index,
                     self.segment_index, self._value))

    def __repr__(self):
        return ("AreaContribution(value={!r}, segment_index={}, "
                "contour_index={}, segment={!r})".format(
                    self._value, self.segment_index, self.contour_index,
                    self.segment))


class ContourAreaReport(Sequence):
    """Area contribution report for a single closed contour.

    The report is a sequence of :class:`AreaContribution` records (one per
    segment of the contour) and additionally carries the contour-level
    signed area and orientation.
    """

    def __init__(self, contour, contour_index, contributions,
                 chord_length=DEFAULT_CHORD_LENGTH, source_path=None,
                 source_index=None, convention=CONVENTION,
                 signed_area=None):
        self.contour = contour
        self.source_path = source_path if source_path is not None else contour
        self.source_index = source_index
        self.contour_index = int(contour_index)
        self.contributions = list(contributions)
        self.chord_length = float(chord_length)
        self.convention = convention
        self.anchor = contour.start
        self.is_closed = bool(contour.start == contour.end
                              and len(contour) > 0)
        if signed_area is None:
            signed_area = math.fsum(c.value for c in self.contributions)
        self.signed_area = float(signed_area)
        if self.signed_area > 0.0:
            self.orientation = "ccw"
        elif self.signed_area < 0.0:
            self.orientation = "cw"
        else:
            self.orientation = "degenerate"

    # -- Sequence protocol ------------------------------------------------
    def __len__(self):
        return len(self.contributions)

    def __getitem__(self, index):
        return self.contributions[index]

    # -- contour-level views ---------------------------------------------
    @property
    def area(self):
        """Signed area of the contour (same value as ``Path.area``)."""
        return self.signed_area

    @property
    def reconstructed_area(self):
        """Sum of the per-record canonical contributions.

        This equals :attr:`signed_area` up to floating-point summation
        order; :attr:`signed_area` is taken from the existing
        ``Path.area`` query when the contour is a closed continuous path.
        """
        return math.fsum(c.value for c in self.contributions)

    @property
    def fan_area(self):
        """Sum of the anchor-referenced fan contributions."""
        return math.fsum(c.fan_value for c in self.contributions)

    @property
    def symmetric_area(self):
        """Sum of the origin-referenced symmetric contributions."""
        return math.fsum(c.symmetric_value for c in self.contributions)

    def values(self):
        """Plain list of canonical contribution floats."""
        return [c.value for c in self.contributions]

    def contribution_by_segment_index(self):
        """Map original ``segment_index`` -> :class:`AreaContribution`."""
        return {c.segment_index: c for c in self.contributions}

    def translation_deltas(self, shift):
        """Per-record canonical contribution changes under translation."""
        return [c.translation_delta(shift) for c in self.contributions]

    def translation_total_delta(self, shift):
        """Sum of :meth:`translation_deltas` (0 for a closed contour)."""
        return math.fsum(self.translation_deltas(shift))

    def as_dict(self):
        """Plain-data summary suitable for serialization/inspection."""
        return {
            "contour_index": self.contour_index,
            "source_index": self.source_index,
            "signed_area": self.signed_area,
            "reconstructed_area": self.reconstructed_area,
            "fan_area": self.fan_area,
            "symmetric_area": self.symmetric_area,
            "orientation": self.orientation,
            "is_closed": self.is_closed,
            "convention": self.convention,
            "chord_length": self.chord_length,
            "anchor": self.anchor,
            "contour_start": self.contour.start,
            "contour_end": self.contour.end,
            "segment_count": len(self.contributions),
            "contributions": [c.to_dict() for c in self.contributions],
        }

    def __repr__(self):
        return ("ContourAreaReport(contour_index={}, signed_area={!r}, "
                "orientation={!r}, segments={})".format(
                    self.contour_index, self.signed_area,
                    self.orientation, len(self.contributions)))


class AreaContributionAnalysis(object):
    """Aggregate area contribution analysis over several contours.

    The aggregate :attr:`signed_area` is the sum of every closed contour's
    signed area.  Contours drawn with the opposite winding direction
    (holes) therefore contribute negative terms and are accounted for
    without any connecting geometry between contours.
    """

    def __init__(self, contours):
        self.contours = list(contours)
        self.contributions = [c for report in self.contours
                              for c in report.contributions]
        self.closed_contours = [r for r in self.contours if r.is_closed]
        self.signed_area = math.fsum(r.signed_area
                                     for r in self.closed_contours)

    def __iter__(self):
        return iter(self.contours)

    def __len__(self):
        return len(self.contours)

    def __getitem__(self, index):
        return self.contours[index]

    @property
    def total_signed_area(self):
        """Net signed area over all closed contours (holes subtract)."""
        return self.signed_area

    @property
    def net_area(self):
        """Alias for :attr:`signed_area`."""
        return self.signed_area

    @property
    def reconstructed_area(self):
        return math.fsum(c.value for c in self.contributions)

    def contour_areas(self):
        """Return ``(contour_index, signed_area, orientation)`` tuples."""
        return [(r.contour_index, r.signed_area, r.orientation)
                for r in self.contours]

    def translation_deltas(self, shift):
        """Per-record canonical contribution changes across all contours."""
        return [c.translation_delta(shift) for c in self.contributions]

    def translation_total_delta(self, shift):
        """Total canonical contribution change (0 for closed contours)."""
        return math.fsum(self.translation_deltas(shift))

    def as_dict(self):
        return {
            "signed_area": self.signed_area,
            "reconstructed_area": self.reconstructed_area,
            "contour_count": len(self.contours),
            "closed_contour_count": len(self.closed_contours),
            "contours": [r.as_dict() for r in self.contours],
        }

    def __repr__(self):
        return ("AreaContributionAnalysis(contours={}, signed_area={!r})"
                .format(len(self.contours), self.signed_area))


def _build_report(source_path, contour, contour_index, chord_length,
                  source_index=None, use_path_area_total=True):
    """Build a :class:`ContourAreaReport` with full traceability records."""
    _validate_chord_length(chord_length)
    anchor = contour.start

    # Map each segment object to its index in the original source Path.
    source_index_by_id = {id(seg): i for i, seg in enumerate(source_path)}

    records = []
    for contour_seg_index, seg in enumerate(contour):
        if isinstance(seg, Arc):
            chords = arc_chord_segments(seg, chord_length)
            arc_chord_count = len(chords)
            chord_terms = [_green_terms(chord, anchor) for chord in chords]
            c_xdy = sum(terms[0] for terms in chord_terms)
            c_symmetric = sum(terms[1] for terms in chord_terms)
            c_fan = sum(terms[2] for terms in chord_terms)
        else:
            arc_chord_count = 0
            c_xdy, c_symmetric, c_fan = _green_terms(seg, anchor)

        seg_index = source_index_by_id.get(id(seg))
        if seg_index is None:
            # Defensive fallback: the contour was built from segments not
            # taken from source_path (e.g. user-constructed report).
            seg_index = contour_seg_index

        records.append(AreaContribution(
            value=c_xdy,
            fan_value=c_fan,
            symmetric_value=c_symmetric,
            segment=seg,
            segment_index=seg_index,
            source_path=source_path,
            contour=contour,
            contour_index=contour_index,
            contour_segment_index=contour_seg_index,
            chord_length=chord_length,
            arc_chord_count=arc_chord_count,
            convention=CONVENTION,
            anchor=anchor,
            source_index=source_index,
        ))

    signed_area = None
    if use_path_area_total and len(contour) > 0:
        try:
            if contour.iscontinuous() and contour.start == contour.end:
                # Reuse the existing total-area query so direction and
                # precision conventions stay exactly in effect.
                signed_area = contour.area(chord_length=chord_length)
        except AssertionError:
            signed_area = None

    return ContourAreaReport(
        contour=contour,
        contour_index=contour_index,
        contributions=records,
        chord_length=chord_length,
        source_path=source_path,
        source_index=source_index,
        convention=CONVENTION,
        signed_area=signed_area,
    )


def path_area_contributions(path, chord_length=DEFAULT_CHORD_LENGTH):
    """Return the traceable contribution records for one closed ``Path``.

    The path is treated as a single contour and must satisfy the same
    precondition as :meth:`Path.area` (non-empty, continuous and closed);
    otherwise the same ``AssertionError`` is raised.  For a path that may
    contain several disconnected subpaths (e.g. an outer shape plus a
    hole in one ``d`` string), use :func:`contour_area_reports` to split
    it into contours first.
    """
    if not isinstance(path, Path):
        raise TypeError("path must be a svgpathtools Path instance, "
                        "got {!r}".format(type(path)))
    # Mirror Path.area's precondition exactly: isclosed() returns False
    # for an open continuous path, so the assert is what raises.
    assert path.isclosed()
    report = _build_report(path, path, 0, chord_length, source_index=0)
    return report.contributions


def contour_area_report(path, chord_length=DEFAULT_CHORD_LENGTH):
    """Return a :class:`ContourAreaReport` for one closed ``Path``."""
    if not isinstance(path, Path):
        raise TypeError("path must be a svgpathtools Path instance, "
                        "got {!r}".format(type(path)))
    assert path.isclosed()
    return _build_report(path, path, 0, chord_length, source_index=0)


def _coerce_paths(paths):
    """Normalize the accepted input forms into a list of ``Path`` objects.

    Accepts a single :class:`Path`, an iterable of ``Path`` objects, a
    :class:`svgpathtools.document.Document` (or any object exposing
    ``paths()``), or an ``(paths, attributes)`` tuple as returned by
    ``svg2paths``.
    """
    if paths is None:
        return []

    if isinstance(paths, (str, bytes)):
        raise TypeError(
            "Expected a Path, an iterable of Path objects, or a Document; "
            "got a {!r} instead of path data.".format(type(paths)))

    # Document-like object (must be checked before generic iterables;
    # Path itself has no ``paths`` attribute).
    paths_method = getattr(paths, "paths", None)
    if callable(paths_method) and not isinstance(paths, Path):
        expanded = paths_method()
        if isinstance(expanded, (list, tuple)):
            return [p for p in expanded if isinstance(p, Path)]

    if isinstance(paths, Path):
        return [paths]

    # svg2paths / svg2paths2 return tuples whose first element is a list
    # of Path objects.
    if isinstance(paths, tuple) and len(paths) >= 1 and \
            isinstance(paths[0], (list, tuple)) and \
            len(paths[0]) > 0 and all(isinstance(p, Path) for p in paths[0]):
        return list(paths[0])

    def _collect(items):
        result = []
        for item in items:
            if isinstance(item, Path):
                result.append(item)
            else:
                method = getattr(item, "paths", None)
                if callable(method):
                    expanded = method()
                    if isinstance(expanded, (list, tuple)):
                        result.extend(p for p in expanded
                                      if isinstance(p, Path))
        return result

    if isinstance(paths, (list, tuple)):
        return _collect(paths)

    # Any other iterable of Path objects (generators, sets, ...).
    try:
        return _collect(iter(paths))
    except TypeError:
        raise TypeError(
            "Expected a Path, an iterable of Path objects, or a Document; "
            "got {!r}".format(type(paths)))


def contour_area_reports(paths, chord_length=DEFAULT_CHORD_LENGTH):
    """Build one :class:`ContourAreaReport` per closed contour.

    Each input :class:`Path` is split into its continuous subpaths via
    :meth:`Path.continuous_subpaths`.  Only closed subpaths become area
    contours; disconnected subpaths are never joined by synthetic
    connecting segments, so multiple contours (including holes) produce
    no extra connecting area.  Contour indices are assigned sequentially
    across all input paths.
    """
    _validate_chord_length(chord_length)
    reports = []
    contour_index = 0
    for source_index, source in enumerate(_coerce_paths(paths)):
        if len(source) == 0:
            continue
        for subpath in source.continuous_subpaths():
            if len(subpath) == 0 or subpath.start != subpath.end:
                # Open subpaths do not enclose an area and are not part
                # of the signed-area decomposition.
                continue
            reports.append(_build_report(
                source, subpath, contour_index, chord_length,
                source_index=source_index))
            contour_index += 1
    return reports


def area_contributions(paths, chord_length=DEFAULT_CHORD_LENGTH):
    """Return all traceable :class:`AreaContribution` records.

    This is the flat, traceable decomposition across every closed
    contour found in ``paths`` (a :class:`Path`, an iterable of
    ``Path``\\ s, or a :class:`Document`).  The records are ordered by
    contour then by segment order.
    """
    reports = contour_area_reports(paths, chord_length=chord_length)
    return [record for report in reports for record in report.contributions]


def analyze_area_contributions(paths, chord_length=DEFAULT_CHORD_LENGTH):
    """Return an :class:`AreaContributionAnalysis` for all input contours."""
    return AreaContributionAnalysis(
        contour_area_reports(paths, chord_length=chord_length))


def total_signed_area(paths, chord_length=DEFAULT_CHORD_LENGTH):
    """Sum the signed areas of all closed contours in ``paths``.

    This is the hole-aware net signed area: oppositely oriented contours
    (holes) contribute negatively.  It equals the sum of
    ``Path.area(chord_length)`` over the extracted contours and never
    includes connecting area between contours.
    """
    return math.fsum(report.signed_area
                     for report in contour_area_reports(
                         paths, chord_length=chord_length))


# --- Convenience aliases for alternative naming conventions --------------

#: Singular alias for :func:`contour_area_report` (one closed Path -> report).
area_contribution_report = contour_area_report

#: Verb-oriented alias for :func:`area_contributions`.
compute_area_contributions = area_contributions

#: Alias for :func:`analyze_area_contributions`.
area_contribution_analysis = analyze_area_contributions

#: Descriptive alias for the per-segment record.
AreaContributionResult = AreaContribution

#: Aliases for the per-contour report type.
AreaReport = ContourAreaReport
AreaContributionReport = ContourAreaReport

#: Descriptive alias for the batch analysis entry point.
contour_area_analysis = analyze_area_contributions

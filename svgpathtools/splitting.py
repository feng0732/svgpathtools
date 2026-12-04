"""Outline splitting with source-location provenance.

This submodule implements the "cut an outline with finite cutting lines"
operation for paths made up of :class:`Line`, :class:`QuadraticBezier` and
:class:`CubicBezier` segments.  The outline is split at every *isolated*
intersection it has with the cutting lines and every produced piece keeps a
mapping (:class:`Provenance`) back to the segment and parameter interval it
came from in the *original* input outline.

Design properties
-----------------
* Splitting never changes a curve's type or geometry -- a fragment is a
  sub-curve of the original segment(s), obtained with ``segment.cropped()``.
* The fragments are returned in the order in which they are visited when
  travelling along the original outline, regardless of the direction the
  cutting lines are given in.
* Open and closed contours are each handled with their own traversal order;
  discontinuous (multi-subpath) outlines stay separated.
* Cutting a fragment again produces pieces whose provenance still points at
  the very first outline (the mappings are composed).
* Neither the input outline nor any previously produced fragment is ever
  mutated; every returned geometry object is newly constructed.
* Intersections that are not isolated -- in particular two segments sharing a
  positive-length overlap -- raise :class:`SplitError` instead of silently
  producing a meaningless partition.
* The pre-existing intersection (``segment.intersect`` / ``Path.intersect``)
  and interval cropping (``segment.cropped`` / ``Path.cropped``) APIs are not
  modified; this module only builds on top of them.
"""

from __future__ import annotations

import copy

from .path import (
    Path,
    Line,
    QuadraticBezier,
    CubicBezier,
    is_bezier_segment,
)

# A parameter difference smaller than this is treated as "the same parameter"
# when snapping intersections onto joints and de-duplicating them.
_PARAM_TOL = 1e-9
# Two intersection points closer than this are considered the same geometric
# point (e.g. the same joint reported by both adjacent segments).
_POINT_TOL = 1e-9


class SplitError(ValueError):
    """Raised when an outline cannot be split as requested.

    The most common cause is a cutting line coinciding with an outline
    segment over a positive-length interval, which does not consist of
    isolated intersection points and therefore has no well-defined set of
    cut locations.
    """


# Provenance ##################################################################


class Provenance:
    """Location of a (sub-)segment inside the original input outline.

    Attributes
    ----------
    segment_index : int
        Index of the source segment in the original :class:`Path`.
    t0, t1 : float
        Parameter interval ``[t0, t1]`` (with ``t0 <= t1``) of the source
        segment covered by this piece.  A point evaluated at local parameter
        ``u`` (``0 <= u <= 1``) on this piece corresponds to source parameter
        ``t0 + u * (t1 - t0)``.
    """

    __slots__ = ("segment_index", "t0", "t1")

    def __init__(self, segment_index, t0, t1):
        if not (0.0 <= t0 <= t1 <= 1.0):
            raise ValueError(
                "Provenance requires 0 <= t0 <= t1 <= 1, got "
                "(segment_index=%r, t0=%r, t1=%r)."
                % (segment_index, t0, t1)
            )
        self.segment_index = int(segment_index)
        self.t0 = float(t0)
        self.t1 = float(t1)

    @property
    def length(self):
        """Parameter length of the source interval."""
        return self.t1 - self.t0

    def local_to_source(self, u):
        """Map a local parameter ``u in [0, 1]`` to the source parameter."""
        if not 0.0 <= u <= 1.0:
            raise ValueError("Local parameter must lie in [0, 1], got %r." % u)
        return self.t0 + u * (self.t1 - self.t0)

    def source_to_local(self, t):
        """Inverse of :meth:`local_to_source` for ``t in [t0, t1]``."""
        width = self.t1 - self.t0
        if width == 0.0:
            # Degenerate point piece: every local parameter maps to the same
            # source location; report the boundary itself.
            if abs(t - self.t0) <= _PARAM_TOL:
                return 0.0
            raise ValueError(
                "Source parameter %r is not on the point interval %r."
                % (t, self.t0)
            )
        u = (t - self.t0) / width
        if not (-_PARAM_TOL <= u <= 1.0 + _PARAM_TOL):
            raise ValueError(
                "Source parameter %r is not on the interval [%r, %r]."
                % (t, self.t0, self.t1)
            )
        return min(1.0, max(0.0, u))

    def compose(self, inner):
        """Return the provenance of a sub-piece ``inner`` of this piece.

        ``inner`` is a :class:`Provenance` expressed in the local parameter
        ``u`` of ``self``.  The result is expressed directly against the
        original outline, which is what makes repeated cutting trace all the
        way back to the first input.
        """
        if not isinstance(inner, Provenance):
            raise TypeError("inner must be a Provenance instance.")
        width = self.t1 - self.t0
        return Provenance(
            self.segment_index,
            self.t0 + inner.t0 * width,
            self.t0 + inner.t1 * width,
        )

    def __iter__(self):
        return iter((self.segment_index, self.t0, self.t1))

    def __eq__(self, other):
        if not isinstance(other, Provenance):
            return NotImplemented
        return (
            self.segment_index == other.segment_index
            and abs(self.t0 - other.t0) <= _PARAM_TOL
            and abs(self.t1 - other.t1) <= _PARAM_TOL
        )

    def __hash__(self):
        return hash((self.segment_index, round(self.t0, 12), round(self.t1, 12)))

    def __repr__(self):
        return "Provenance(segment_index=%d, t0=%.12g, t1=%.12g)" % (
            self.segment_index,
            self.t0,
            self.t1,
        )


# Traced geometry #############################################################


class TracedSegment:
    """A path segment together with its :class:`Provenance`.

    The wrapped :attr:`segment` is an ordinary ``Line``, ``QuadraticBezier``
    or ``CubicBezier`` -- splitting never converts between curve types.
    """

    __slots__ = ("segment", "provenance")

    def __init__(self, segment, provenance):
        if not is_bezier_segment(segment):
            raise TypeError(
                "Only Line, QuadraticBezier and CubicBezier segments are "
                "supported, got %r." % type(segment).__name__
            )
        if not isinstance(provenance, Provenance):
            raise TypeError("provenance must be a Provenance instance.")
        self.segment = segment
        self.provenance = provenance

    @property
    def start(self):
        return self.segment.start

    @property
    def end(self):
        return self.segment.end

    def point(self, u):
        """Evaluate the segment at local parameter ``u in [0, 1]``."""
        return self.segment.point(u)

    def map_to_source(self, u=0.0):
        """Return ``(segment_index, source_t)`` for local parameter ``u``."""
        return (
            self.provenance.segment_index,
            self.provenance.local_to_source(u),
        )

    def cropped(self, u0, u1):
        """Return a sub-piece ``[u0, u1]`` with composed provenance.

        The geometry comes from the (unchanged) ``segment.cropped`` method;
        the provenance is rebased onto the original outline.
        """
        if not (0.0 <= u0 <= u1 <= 1.0):
            raise ValueError("Require 0 <= u0 <= u1 <= 1.")
        new_segment = self.segment.cropped(u0, u1)
        inner = Provenance(
            self.provenance.segment_index,
            self.provenance.local_to_source(u0),
            self.provenance.local_to_source(u1),
        )
        return TracedSegment(new_segment, inner)

    def reversed(self):
        """Return an orientation-reversed copy with adjusted provenance."""
        return TracedSegment(
            self.segment.reversed(),
            Provenance(
                self.provenance.segment_index,
                self.provenance.t0,
                self.provenance.t1,
            ),
        )

    def __repr__(self):
        return "TracedSegment(%r, %r)" % (self.segment, self.provenance)


class TracedPath:
    """An editable fragment of an outline with full source correspondence.

    A :class:`TracedPath` is an ordered sequence of :class:`TracedSegment`
    objects.  It remembers the outline it ultimately derives from
    (:attr:`root`) and the interval ``[T0, T1]`` it occupies in that root's
    own path parameter (an arc-length style parameter as produced by
    :meth:`Path.T2t` / :meth:`Path.t2T`).

    Boundary ownership convention
    -----------------------------
    Every fragment owns its *start* boundary while the end boundary is owned
    by the following fragment (half-open intervals).  The terminal fragment
    of an open outline also owns its end point.  Hence a shared cut position
    has a single, consistent owner.
    """

    def __init__(self, traced_segments, root, T0, T1, closed=False):
        self._segments = list(traced_segments)
        self.root = root
        self.T0 = float(T0)
        self.T1 = float(T1)
        self.closed = bool(closed)
        if not self._segments:
            raise ValueError("A TracedPath must contain at least one segment.")

    # sequence-like access ---------------------------------------------------
    def __len__(self):
        return len(self._segments)

    def __iter__(self):
        return iter(self._segments)

    def __getitem__(self, index):
        return self._segments[index]

    @property
    def start(self):
        return self._segments[0].start

    @property
    def end(self):
        return self._segments[-1].end

    # geometry ---------------------------------------------------------------
    def to_path(self):
        """Return an ordinary :class:`Path` containing the same geometry."""
        return Path(*[ts.segment for ts in self._segments])

    def point(self, u):
        """Evaluate at a local path parameter ``u in [0, 1]``.

        Local parameters are distributed over the segments in proportion to
        their arc length, matching :meth:`Path.point` semantics.
        """
        return self.to_path().point(u)

    def length(self):
        return sum(ts.segment.length() for ts in self._segments)

    # provenance -------------------------------------------------------------
    def map_to_source(self, u=0.0):
        """Map a local path parameter ``u`` to the original outline.

        Returns ``(T, segment_index, segment_t)`` where ``T`` is the path
        parameter in the original outline and ``(segment_index, segment_t)``
        is the corresponding location inside that original segment.
        """
        if not 0.0 <= u <= 1.0:
            raise ValueError("Local parameter must lie in [0, 1].")
        total = self.length()
        # Locate the segment holding u by arc-length fraction.
        target = u * total
        accumulated = 0.0
        for ts in self._segments:
            seg_len = ts.segment.length()
            if accumulated + seg_len >= target or ts is self._segments[-1]:
                local_u = 0.0 if seg_len == 0.0 else (
                    (target - accumulated) / seg_len
                )
                local_u = min(1.0, max(0.0, local_u))
                seg_idx, seg_t = ts.map_to_source(local_u)
                break
            accumulated += seg_len
        T = self.T0 + u * (self.T1 - self.T0)
        return T, seg_idx, seg_t

    def locate(self, T):
        """Inverse lookup: find the fragment location of a root parameter ``T``.

        Returns ``(traced_segment, local_u)``.  Raises :class:`LookupError`
        if ``T`` is not on this fragment (using the half-open boundary
        convention).
        """
        if not self._contains(T):
            raise LookupError(
                "Root parameter %r is not on this fragment [%r, %r]."
                % (T, self.T0, self.T1)
            )
        width = self.T1 - self.T0
        u = 0.0 if width == 0.0 else (T - self.T0) / width
        u = min(1.0, max(0.0, u))
        # Walk the segments by length to find the right one.
        total = self.length()
        target = u * total
        accumulated = 0.0
        for ts in self._segments:
            seg_len = ts.segment.length()
            if accumulated + seg_len >= target or ts is self._segments[-1]:
                local_u = 0.0 if seg_len == 0.0 else (
                    (target - accumulated) / seg_len
                )
                return ts, min(1.0, max(0.0, local_u))
            accumulated += seg_len
        raise AssertionError  # pragma: no cover

    def _contains(self, T, include_end=True):
        """Half-open containment: start boundary owned, end boundary not.

        The terminal fragment of an open outline additionally owns its end
        point (``include_end``), so every outline position has exactly one
        owner.
        """
        tol = _PARAM_TOL
        if self.closed:
            # On a closed contour a fragment may straddle the T=0 seam.
            if self.T1 >= self.T0:
                lower_ok = T >= self.T0 - tol
                upper_ok = (T <= self.T1 + tol) if include_end else (
                    T < self.T1 - tol
                )
                return lower_ok and upper_ok
            return (T >= self.T0 - tol) or (
                (T <= self.T1 + tol) if include_end else (T < self.T1 - tol)
            )
        lower_ok = T >= self.T0 - tol
        upper_ok = (T <= self.T1 + tol) if include_end else (T < self.T1 - tol)
        return lower_ok and upper_ok

    def __repr__(self):
        return (
            "TracedPath(root_T=[%.6g, %.6g], closed=%r, segments=%d)"
            % (self.T0, self.T1, self.closed, len(self._segments))
        )


# Intersection records ########################################################


class CutPoint:
    """One isolated intersection, retaining both sides' parameters.

    Attributes
    ----------
    point : complex
        The geometric intersection point.
    subpath_index : int
        Index of the continuous subpath of the outline carrying this cut.
    T : float
        Path parameter of the intersection within that subpath.
    segment_index : int
        Index of the outline segment carrying the intersection (global index
        in the original :class:`Path`).
    segment_t : float
        Parameter of the intersection on that outline segment.
    cutter_index : int
        Index of the cutting line (in the input cutter sequence).
    cutter_t : float
        Parameter of the intersection on that cutting line.
    """

    __slots__ = (
        "point",
        "subpath_index",
        "T",
        "segment_index",
        "segment_t",
        "cutter_index",
        "cutter_t",
    )

    def __init__(self, point, subpath_index, T, segment_index, segment_t,
                 cutter_index, cutter_t):
        self.point = point
        self.subpath_index = int(subpath_index)
        self.T = float(T)
        self.segment_index = int(segment_index)
        self.segment_t = float(segment_t)
        self.cutter_index = int(cutter_index)
        self.cutter_t = float(cutter_t)

    def __iter__(self):
        # Handy (T, (seg_idx, seg_t), (cutter_idx, cutter_t)) unpacking.
        return iter(
            (
                self.T,
                (self.segment_index, self.segment_t),
                (self.cutter_index, self.cutter_t),
            )
        )

    def __repr__(self):
        return (
            "CutPoint(point=%r, subpath=%d, T=%.12g, segment=(%d, %.12g), "
            "cutter=(%d, %.12g))"
            % (
                self.point,
                self.subpath_index,
                self.T,
                self.segment_index,
                self.segment_t,
                self.cutter_index,
                self.cutter_t,
            )
        )


class SplitResult:
    """The outcome of :func:`split_path`.

    Attributes
    ----------
    fragments : list[TracedPath]
        The fragments in outline-traversal order.
    cut_points : list[CutPoint]
        Every isolated intersection used as a cut, sorted along the outline.
    root : Path
        The original, unmodified outline.
    """

    def __init__(self, fragments, cut_points, root):
        self.fragments = list(fragments)
        self.cut_points = list(cut_points)
        self.root = root

    # convenience access -----------------------------------------------------
    def __len__(self):
        return len(self.fragments)

    def __iter__(self):
        return iter(self.fragments)

    def __getitem__(self, index):
        return self.fragments[index]

    def paths(self):
        """Return the fragments as plain :class:`Path` objects."""
        return [f.to_path() for f in self.fragments]

    def reconstruct(self):
        """Concatenate all fragment geometry back into one :class:`Path`.

        For a continuous outline the reconstructed path has exactly the same
        segments (same curve types and geometry) as the input.  Multi-subpath
        outlines reconstruct in the same subpath order.
        """
        return Path(
            *[ts.segment for fragment in self.fragments for ts in fragment]
        )

    def fragment_at(self, T):
        """Return the fragment owning subpath parameter ``T``.

        Only valid for single-subpath outlines.  For multi-subpath outlines
        use :meth:`fragment_at_segment` instead.  Uses the half-open boundary
        convention: a cut point belongs to the fragment starting there while
        the terminal fragment also owns the outline's end point.
        """
        ordered = sorted(
            self.fragments,
            key=lambda f: (f.T0, f.T1),
        )
        last_index = len(ordered) - 1
        for index, fragment in enumerate(ordered):
            if fragment._contains(T, include_end=(index == last_index)):
                return fragment
        raise LookupError("No fragment contains parameter %r." % T)

    def locate(self, T):
        """Map a subpath parameter ``T`` to ``(fragment, traced_segment, u)``.

        Single-subpath convenience; see :meth:`fragment_at`.
        """
        fragment = self.fragment_at(T)
        traced_segment, u = fragment.locate(T)
        return fragment, traced_segment, u

    def fragment_at_segment(self, segment_index, segment_t):
        """Find the fragment containing original segment ``segment_index``.

        This is the robust lookup for outlines with several subpaths (whose
        individual path parameters ``T`` all restart at 0).  ``segment_t``
        must lie on that original segment.  Returns the owning
        :class:`TracedPath`.
        """
        segment_t = _snap_parameter(float(segment_t))
        for fragment in self.fragments:
            for ts in fragment:
                prov = ts.provenance
                if prov.segment_index != segment_index:
                    continue
                if prov.t0 - _PARAM_TOL <= segment_t <= prov.t1 + _PARAM_TOL:
                    return fragment
        raise LookupError(
            "No fragment contains segment %d at t=%r."
            % (segment_index, segment_t)
        )

    def locate_segment(self, segment_index, segment_t):
        """Map an original-outline location to its fragment and local point.

        Returns ``(fragment, traced_segment, local_u)`` where evaluating the
        traced segment at ``local_u`` gives the same geometric point as the
        original outline at ``(segment_index, segment_t)``.
        """
        segment_t = _snap_parameter(float(segment_t))
        fragment = self.fragment_at_segment(segment_index, segment_t)
        for ts in fragment:
            prov = ts.provenance
            if prov.segment_index == segment_index and (
                prov.t0 - _PARAM_TOL <= segment_t <= prov.t1 + _PARAM_TOL
            ):
                local_u = prov.source_to_local(
                    min(prov.t1, max(prov.t0, segment_t))
                )
                return fragment, ts, local_u
        raise LookupError(  # pragma: no cover
            "Inconsistent provenance while locating (%r, %r)."
            % (segment_index, segment_t)
        )

    def __repr__(self):
        return "SplitResult(fragments=%d, cut_points=%d)" % (
            len(self.fragments),
            len(self.cut_points),
        )


# Validation and overlap detection ############################################


def _validate_bezier_path(path, name="path"):
    if not isinstance(path, Path):
        raise TypeError(
            "%s must be a Path instance, got %r." % (name, type(path).__name__)
        )
    if len(path) == 0:
        raise SplitError("%s must contain at least one segment." % name)
    for index, seg in enumerate(path):
        if not is_bezier_segment(seg):
            raise SplitError(
                "Only Line, QuadraticBezier and CubicBezier segments are "
                "supported; segment %d of %s is a %s."
                % (index, name, type(seg).__name__)
            )
        if seg.start == seg.end:
            raise SplitError(
                "Zero-length segment at index %d of %s cannot be split."
                % (index, name)
            )


def _collinear_line_overlap(line_a, line_b, tol=_POINT_TOL):
    """Return ``True`` if two :class:`Line` objects overlap with length > 0."""
    direction_a = line_a.end - line_a.start
    direction_b = line_b.end - line_b.start
    # Parallel?
    cross = (
        direction_a.real * direction_b.imag
        - direction_a.imag * direction_b.real
    )
    scale = abs(direction_a) * abs(direction_b)
    if scale == 0.0:
        return False
    if abs(cross) / scale > tol:
        return False
    # Coplanar (collinear)?  The vector between the starts must be parallel
    # to the direction of line_a.
    delta = line_b.start - line_a.start
    coplanar = (
        delta.real * direction_a.imag - delta.imag * direction_a.real
    )
    if abs(coplanar) / max(abs(direction_a), 1.0) > tol:
        return False
    # Project the four endpoints onto line_a's supporting line and check for
    # a positive-length interval intersection.
    da = direction_a
    proj = lambda z: ((z - line_a.start) * da.conjugate()).real / abs(da) ** 2
    a0, a1 = 0.0, 1.0
    b0, b1 = proj(line_b.start), proj(line_b.end)
    lo = max(min(a0, a1), min(b0, b1))
    hi = min(max(a0, a1), max(b0, b1))
    return hi - lo > tol


def _bezier_line_overlap(seg, cutter, tol=_POINT_TOL):
    """Detect a positive-length overlap between a Bezier segment and a Line.

    The subdivision-based intersection solver silently returns an empty list
    when a (possibly curved-in-control-point but geometrically straight)
    Bezier is collinear with the cutting line, so the overlap has to be
    detected explicitly.
    """
    cutter_dir = cutter.end - cutter.start
    cutter_len = abs(cutter_dir)
    if cutter_len == 0.0:
        return False

    def cross_magnitude(z):
        delta = z - cutter.start
        return abs(
            delta.real * cutter_dir.imag - delta.imag * cutter_dir.real
        )

    # A Bezier is geometrically straight exactly when every control point
    # lies on the line through its endpoints.  Here every control point must
    # lie on the cutter's supporting line.
    control_points = seg.bpoints()
    scale = max(cutter_len, max(abs(p) for p in control_points), 1.0)
    if any(cross_magnitude(p) / scale > tol for p in control_points):
        return False

    # Project both segments' endpoints onto the cutter's supporting line and
    # test for a positive-length interval intersection.
    def proj(z):
        return ((z - cutter.start) * cutter_dir.conjugate()).real / cutter_len ** 2

    c0, c1 = proj(cutter.start), proj(cutter.end)
    s0, s1 = proj(seg.start), proj(seg.end)
    lo = max(min(c0, c1), min(s0, s1))
    hi = min(max(c0, c1), max(s0, s1))
    return (hi - lo) * cutter_len > tol


def _segment_intersections(seg, cutter_line):
    """Isolated ``(seg_t, cutter_t)`` intersections or raise on overlap."""
    if isinstance(seg, Line) and isinstance(cutter_line, Line):
        if _collinear_line_overlap(seg, cutter_line):
            raise SplitError(
                "A cutting line coincides with an outline Line over a "
                "positive-length interval; such non-isolated intersections "
                "are not supported."
            )
        try:
            return seg.intersect(cutter_line)
        except AssertionError:
            # Line.intersect asserts the two lines are not the same object;
            # an identical line is, by definition, a full overlap.
            raise SplitError(
                "A cutting line coincides with an outline segment; "
                "non-isolated intersections are not supported."
            )
    if isinstance(cutter_line, Line) and _bezier_line_overlap(
        seg, cutter_line
    ):
        raise SplitError(
            "A cutting line coincides with an outline Bezier segment over a "
            "positive-length interval; such non-isolated intersections are "
            "not supported."
        )
    try:
        pairs = seg.intersect(cutter_line)
    except Exception as exc:  # noqa: BLE001 - convert solver failures
        if isinstance(exc, SplitError):
            raise
        raise SplitError(
            "Intersection computation failed, possibly because the cutting "
            "line overlaps a curved outline segment: %s" % exc
        )
    # The subdivision solver terminates with an error for overlapping
    # Beziers; guard against an empty-but-suspicious result by sanity
    # checking every returned pair.
    verified = []
    for seg_t, cutter_t in pairs:
        if not (0.0 - _PARAM_TOL <= seg_t <= 1.0 + _PARAM_TOL) or not (
            0.0 - _PARAM_TOL <= cutter_t <= 1.0 + _PARAM_TOL
        ):
            raise SplitError(
                "Solver returned an out-of-range intersection parameter."
            )
        verified.append(
            (min(1.0, max(0.0, seg_t)), min(1.0, max(0.0, cutter_t)))
        )
    return verified


# Subpath handling ############################################################


def _subpath_bounds(path):
    """Return ``[(start, end), ...]`` segment-index ranges of subpaths."""
    if len(path) == 1:
        return [(0, 1)]
    bounds = []
    start = 0
    for i in range(len(path) - 1):
        if path[i].end != path[i + 1].start:
            bounds.append((start, i + 1))
            start = i + 1
    bounds.append((start, len(path)))
    return bounds


def _snap_parameter(t):
    """Snap numerically-near-boundary parameters exactly onto 0 or 1."""
    if abs(t) <= _PARAM_TOL:
        return 0.0
    if abs(t - 1.0) <= _PARAM_TOL:
        return 1.0
    return t


def _dedupe_cut_points(cut_points, closed):
    """Merge intersections landing on the same geometric point/joint."""
    unique = []
    for cp in cut_points:
        for existing in unique:
            if (
                abs(cp.point - existing.point) <= _POINT_TOL
                and abs(cp.T - existing.T) <= _PARAM_TOL
            ):
                break
        else:
            unique.append(cp)
    if closed:
        # T=0 and T=1 are the same point on a closed contour.
        seam = [cp for cp in unique if cp.T <= _PARAM_TOL or cp.T >= 1.0 - _PARAM_TOL]
        if len(seam) > 1:
            keep = min(seam, key=lambda c: c.T)
            unique = [cp for cp in unique if cp not in seam] + [keep]
    return unique


def _build_fragments(root, sub_segments, offset, cut_points, closed):
    """Partition one continuous subpath into :class:`TracedPath` fragments.

    ``sub_segments`` is the list of root segments belonging to this subpath;
    ``offset`` is the root segment index of the first one.  ``cut_points``
    are this subpath's cuts, each with a local path parameter ``T`` measured
    from the subpath start.
    """
    n = len(sub_segments)
    # Arc-length fractions give the path parameter T inside the subpath.
    lengths = [seg.length() for seg in sub_segments]
    total_length = sum(lengths)
    if total_length <= 0.0:
        raise SplitError("Subpath has zero total length and cannot be split.")
    fractions = [length / total_length for length in lengths]

    def seg_t_to_T(local_index, t):
        base = sum(fractions[:local_index])
        return base + fractions[local_index] * t

    # Group cuts by the segment they sit on.
    cuts_per_segment = [[] for _ in range(n)]
    boundaries = []  # (T, ) strictly interior boundary parameters
    for cp in cut_points:
        local_index = cp.segment_index - offset
        t = _snap_parameter(cp.segment_t)
        T = seg_t_to_T(local_index, t)
        if closed:
            # Normalize the seam to T=0.
            if T >= 1.0 - _PARAM_TOL:
                T = 0.0
            if T <= _PARAM_TOL:
                T = 0.0
            if T not in boundaries and T != 0.0:
                boundaries.append(T)
            cuts_per_segment[local_index].append(t)
        else:
            if t <= 0.0 or t >= 1.0:
                # An endpoint cut on an open contour does not create an
                # interior boundary; the joint itself already separates
                # segments and the point keeps its natural owner.
                continue
            if not any(abs(T - b) <= _PARAM_TOL for b in boundaries):
                boundaries.append(T)
            cuts_per_segment[local_index].append(t)

    boundaries.sort()

    # Build traced sub-segments: each original segment is cut at its local
    # cut parameters and each produced piece carries root provenance.
    traced_sub_segments = []  # (local_index, TracedSegment)
    for local_index, seg in enumerate(sub_segments):
        root_index = offset + local_index
        local_cuts = sorted(
            set(_snap_parameter(t) for t in cuts_per_segment[local_index])
        )
        local_cuts = [t for t in local_cuts if 0.0 < t < 1.0]
        if not local_cuts:
            traced_sub_segments.append(
                (
                    local_index,
                    TracedSegment(seg, Provenance(root_index, 0.0, 1.0)),
                )
            )
            continue
        cuts = [0.0] + local_cuts + [1.0]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            if hi - lo <= _PARAM_TOL:
                continue
            piece = seg.cropped(lo, hi)
            traced_sub_segments.append(
                (
                    local_index,
                    TracedSegment(piece, Provenance(root_index, lo, hi)),
                )
            )

    # Assemble fragments between consecutive boundary T values.  The traced
    # sub-segments already appear in traversal order; a boundary that falls
    # on a joint simply sits between two of them.
    fragments = []
    if not boundaries:
        T0, T1 = (0.0, 1.0)
        fragments.append(
            TracedPath(
                [ts for _, ts in traced_sub_segments],
                root,
                T0,
                T1,
                closed=closed,
            )
        )
        return fragments

    cuts_with_ends = [0.0] + boundaries + [1.0]
    # Map every traced sub-segment to its own [T_start, T_end] interval.
    intervals = []
    for local_index, ts in traced_sub_segments:
        t0 = ts.provenance.t0
        t1 = ts.provenance.t1
        T_start = seg_t_to_T(local_index, t0)
        T_end = seg_t_to_T(local_index, t1)
        intervals.append((T_start, T_end, ts))

    for boundary_lo, boundary_hi in zip(cuts_with_ends[:-1], cuts_with_ends[1:]):
        if boundary_hi - boundary_lo <= _PARAM_TOL:
            continue
        members = [
            ts
            for T_start, T_end, ts in intervals
            if T_end > boundary_lo + _PARAM_TOL
            and T_start < boundary_hi - _PARAM_TOL
        ]
        if not members:
            continue
        fragments.append(
            TracedPath(members, root, boundary_lo, boundary_hi, closed=closed)
        )
    return fragments


# Public API ##################################################################


def split_path(outline, cutter_lines):
    """Split an outline ``Path`` at every isolated cutter intersection.

    Parameters
    ----------
    outline : Path
        The contour to split.  Every segment must be a :class:`Line`,
        :class:`QuadraticBezier` or :class:`CubicBezier`.  The outline may be
        open or closed and may contain several discontinuous subpaths; each
        subpath is split independently and keeps its traversal order.
    cutter_lines : Line | list[Line]
        One finite cutting line or a sequence of them.  A line may be given
        in either direction -- reversing a cutter never changes the order of
        the fragments along the outline.

    Returns
    -------
    SplitResult
        Holds the ordered :class:`TracedPath` fragments, every
        :class:`CutPoint` (with the parameter correspondence on both the
        outline and the cutting line) and reconstruction/lookup helpers.

    Raises
    ------
    SplitError
        If a cutter shares a positive-length interval with the outline or if
        the inputs contain unsupported segment types.
    """
    _validate_bezier_path(outline, name="outline")

    if isinstance(cutter_lines, Line):
        cutters = [cutter_lines]
    else:
        cutters = list(cutter_lines)
    for cutter_index, cutter in enumerate(cutters):
        if not isinstance(cutter, Line):
            raise TypeError(
                "Every cutting line must be a Line, got %r at index %d."
                % (type(cutter).__name__, cutter_index)
            )
        if cutter.start == cutter.end:
            raise SplitError(
                "Cutting line at index %d has zero length." % cutter_index
            )

    # Deep-copy the input geometry so later mutation of either the caller's
    # outline or the returned fragment segments can never alias the other.
    root = copy.deepcopy(outline)

    sub_bounds = _subpath_bounds(root)
    all_fragments = []
    all_cut_points = []

    for sub_index, (seg_start, seg_end) in enumerate(sub_bounds):
        sub_segments = list(root[seg_start:seg_end])
        closed = sub_segments[0].start == sub_segments[-1].end
        sub_path = Path(*sub_segments)

        raw_cuts = []
        # Arc-length based path parameter T inside this subpath.
        sub_path._calc_lengths()
        for local_index, seg in enumerate(sub_segments):
            root_index = seg_start + local_index
            for cutter_index, cutter in enumerate(cutters):
                for seg_t, cutter_t in _segment_intersections(seg, cutter):
                    seg_t = _snap_parameter(seg_t)
                    cutter_t = _snap_parameter(cutter_t)
                    point = seg.point(seg_t)
                    T = sub_path.t2T(local_index, seg_t)
                    raw_cuts.append(
                        CutPoint(
                            point,
                            sub_index,
                            T,
                            root_index,
                            seg_t,
                            cutter_index,
                            cutter_t,
                        )
                    )

        raw_cuts = _dedupe_cut_points(raw_cuts, closed)
        raw_cuts.sort(key=lambda cp: cp.T)
        all_cut_points.extend(raw_cuts)

        fragments = _build_fragments(
            root,
            sub_segments,
            seg_start,
            raw_cuts,
            closed,
        )
        all_fragments.extend(fragments)

    all_cut_points.sort(
        key=lambda cp: (cp.segment_index, cp.segment_t, cp.cutter_index)
    )
    return SplitResult(all_fragments, all_cut_points, root)


def split_segment(traced_segment, cutter_line):
    """Split a single :class:`TracedSegment` with one cutting :class:`Line`.

    This is a convenience wrapper around :func:`split_path` for callers
    working at segment granularity.  Returns a list of :class:`TracedSegment`
    in the original direction; provenance still points at the original
    outline.  Raises :class:`SplitError` on a positive-length overlap.
    """
    if not isinstance(traced_segment, TracedSegment):
        raise TypeError("traced_segment must be a TracedSegment.")
    wrapper = Path(traced_segment.segment)
    result = split_path(wrapper, [cutter_line])
    out = []
    for fragment in result.fragments:
        for ts in fragment:
            # Re-base the freshly computed provenance through the parent.
            rebased = traced_segment.provenance.compose(
                Provenance(
                    ts.provenance.segment_index,
                    ts.provenance.t0,
                    ts.provenance.t1,
                )
            )
            out.append(TracedSegment(ts.segment, rebased))
    return out


def recut(traced_path, cutter_lines):
    """Cut an already-traced fragment again.

    The new fragments' provenance is composed through ``traced_path`` so it
    still refers to the *original* outline.  Neither ``traced_path`` nor the
    original outline is modified.
    """
    if not isinstance(traced_path, TracedPath):
        raise TypeError("traced_path must be a TracedPath.")
    plain = traced_path.to_path()
    result = split_path(plain, cutter_lines)

    rebased_fragments = []
    for fragment in result.fragments:
        rebased_segments = []
        for ts in fragment:
            # The inner provenance locates the piece within `plain`; map its
            # root segment parameter through the parent traced segment.
            parent = traced_path[ts.provenance.segment_index]
            new_prov = parent.provenance.compose(
                Provenance(
                    parent.provenance.segment_index,
                    ts.provenance.t0,
                    ts.provenance.t1,
                )
            )
            rebased_segments.append(TracedSegment(ts.segment, new_prov))
        rebased_fragments.append(
            TracedPath(
                rebased_segments,
                traced_path.root,
                traced_path.T0 + fragment.T0 * (traced_path.T1 - traced_path.T0),
                traced_path.T0 + fragment.T1 * (traced_path.T1 - traced_path.T0),
                closed=traced_path.closed,
            )
        )
    return SplitResult(rebased_fragments, result.cut_points, traced_path.root)

"""Path-provider construction and path provenance for a measurement run.

A measurement run reads each cilium's centerline from a ``PathProvider``,
``(cilium_id, centerline_mask) -> (N, 2) ndarray``. The mask it is given is
the cilium's centre-line mask
(:func:`ciliascope.measurement.estimators.centerline.centerline_mask`), made
once per cilium by the caller; a producer traces it as given, and a fixture
path is checked against it. The quantities of the mask itself (area,
perimeter, shape, the intensities within it, the local background) are
measured on the mask as drawn. The profile's ``skeleton_path`` estimator id
selects the mode:

* ``"not_measured"``, fixture mode: paths are read from a path-provider CSV
  by :func:`load_path_fixture`. The CLI requires ``--path-provider-fixture``
  in this mode, which is used for calibration runs and test fixtures.
* ``"medial_axis"`` or ``"skeletonize"``, producer mode: paths are traced
  from each cilium's mask and must pass the cilium shape check
  (:func:`ciliascope.measurement.estimators.centerline.admit_filament`).
  ``--path-provider-fixture`` is refused. This is the normal mode for
  annotated packages.

Notes
-----
Path provenance columns of the per-cilium CSV:

``skeleton_path_source``
    One of the ``PATH_SOURCE_*`` values below.
``skeleton_path_source_sha256``
    In fixture mode, the SHA256 of the fixture file's bytes. In producer
    mode, the package's primary cilium-instance mask SHA256 (the
    ``mask_sha256`` value). That mask is a lowest-id-wins label image: where
    cilia cross, a shared pixel belongs to the lowest id only.
``cilium_object_mask_sha256``
    Identifies the exact mask a cilium was measured on. A cilium with a
    stored object record was measured on its full object mask, shared pixels
    included, and this is that stored mask's hash; fetch the object mask by
    it, because re-deriving it with ``cilium_mask_for_label`` from the
    package mask under-counts a crossing cilium. A cilium without an object
    record owns its pixels in the label image outright, so
    ``cilium_mask_for_label(package_mask, cilium_id)`` is exact; in a
    package that has object records for other cilia this column holds the
    hash of that derived mask, and in a package with no object records at
    all it is blank for every cilium.
``nucleus_mask_sha256``
    The SHA256 recorded for the package's nucleus companion mask, the same
    in every row and blank when the package has none.
``skeleton_path_sha256``
    The canonical array digest (:func:`ciliascope.hashing.hash_sample_array`)
    of the cilium's own ``(N, 2)`` polyline as little-endian float64,
    computed by :func:`skeleton_path_sha256`.

``cilium_id`` equals ``cilium_label_id`` in every row, because the
per-cilium loop is driven by the mask labels.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.errors import InputRefusal
from ciliascope.hashing import hash_sample_array, sha256_of_file
from ciliascope.measurement.cilium_geometry_sources import validate_path_against_cilium_mask

#: ``(cilium_id, centerline_mask) -> path``; see the module docstring.
PathProvider = Callable[[int, np.ndarray], np.ndarray]

# The values the runtime writes into the per-cilium ``skeleton_path_source``
# column, one per way a polyline can be obtained.
PATH_SOURCE_FIXTURE = "path-provider-fixture"
PATH_SOURCE_CENTERLINE_MEDIAL_AXIS = "centerline-medial-axis"
PATH_SOURCE_CENTERLINE_SKELETONIZE = "centerline-skeletonize"
# The sources whose polyline was traced from the cilium's own mask. Only these
# may be stored on a package as its centerlines; a fixture path came from a
# file and says nothing about the mask.
PATH_SOURCES_TRACED_FROM_MASK = frozenset(
    {PATH_SOURCE_CENTERLINE_MEDIAL_AXIS, PATH_SOURCE_CENTERLINE_SKELETONIZE}
)


@dataclass(frozen=True)
class PathFixture:
    """In-memory representation of a path-provider CSV fixture.

    Attributes
    ----------
    paths_by_sample : dict[str | None, dict[int, np.ndarray]]
        Maps ``sample_id`` (or ``None`` when the fixture has no sample
        column) to a per-cilium dict of ``(N, 2)`` ``float64`` polylines.
    has_sample_id : bool
        Whether the source CSV carried a ``sample_id`` column.
    source_sha256 : str
        SHA256 of the on-disk fixture file's bytes; a fixture-mode run writes
        it into every per-cilium row's ``skeleton_path_source_sha256``.
    """

    paths_by_sample: dict[str | None, dict[int, np.ndarray]]
    has_sample_id: bool
    source_sha256: str

    def provider_for_sample(self, sample_id: str) -> PathProvider:
        """Return the path-provider callable for a single sample.

        Parameters
        ----------
        sample_id : str
            The sample whose paths to serve; ignored when the fixture has no
            ``sample_id`` column.

        Returns
        -------
        PathProvider
            A provider that returns a copy of the fixture path for a cilium
            after checking it against the cilium's centre-line mask, and
            raises ``ValueError`` for a cilium the fixture has no path for.

        Raises
        ------
        ValueError
            If the fixture has a ``sample_id`` column but no rows for
            ``sample_id``.
        """

        if self.has_sample_id:
            try:
                arrays = self.paths_by_sample[sample_id]
            except KeyError as exc:
                raise ValueError(
                    f"path-provider fixture has no rows for sample_id {sample_id!r}"
                ) from exc
        else:
            arrays = self.paths_by_sample[None]
        return _provider_for_arrays(arrays)


def load_path_fixture(path: Path) -> PathFixture:
    """Read a path-provider CSV from disk into a :class:`PathFixture`.

    Parameters
    ----------
    path : Path
        CSV with at least the columns ``cilium_id``, ``point_index``,
        ``row``, ``col``, and optionally ``sample_id`` to disambiguate
        per-sample paths in a multi-sample run (optional in single-sample
        runs).

    Returns
    -------
    PathFixture
        The paths, ordered by ``point_index``, with the SHA256 of the file's
        bytes for provenance.

    Raises
    ------
    InputRefusal
        If a required column is missing, a ``sample_id`` cell is empty, the
        file has no path rows, or a cilium's point indices repeat or are not
        the contiguous ``range(len(points))``.
    """

    paths: dict[str | None, dict[int, list[tuple[int, float, float]]]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"cilium_id", "point_index", "row", "col"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise InputRefusal(
                f"The path-provider fixture {path.name} lacks the columns {missing_text}."
            )
        has_sample_id = "sample_id" in set(reader.fieldnames or ())
        for row in reader:
            sample_id = row["sample_id"] if has_sample_id else None
            if has_sample_id and not sample_id:
                raise InputRefusal(
                    f"The path-provider fixture {path.name} has a row with an empty "
                    "sample_id; give every row the sample it belongs to."
                )
            cilium_id = int(row["cilium_id"])
            paths.setdefault(sample_id, {}).setdefault(cilium_id, []).append(
                (
                    int(row["point_index"]),
                    float(row["row"]),
                    float(row["col"]),
                )
            )
    if not paths:
        raise InputRefusal(f"The path-provider fixture {path.name} contains no path rows.")
    _validate_point_indices(paths)
    arrays_by_sample = {
        sample_id: {
            cilium_id: np.asarray(
                [[row, col] for _index, row, col in sorted(points)],
                dtype=np.float64,
            )
            for cilium_id, points in paths_for_sample.items()
        }
        for sample_id, paths_for_sample in paths.items()
    }
    return PathFixture(
        paths_by_sample=arrays_by_sample,
        has_sample_id=has_sample_id,
        source_sha256=sha256_of_file(path),
    )


def profile_uses_fixture(profile: MeasurementProfile) -> bool:
    """Return True iff ``profile``'s ``skeleton_path`` estimator is fixture-coupled.

    Parameters
    ----------
    profile : MeasurementProfile
        The measurement profile.

    Returns
    -------
    bool
        True when ``skeleton_path`` selects ``"not_measured"``, which
        requires ``--path-provider-fixture``. Producer-mode profiles
        (``"medial_axis"`` or ``"skeletonize"``) must not supply a fixture;
        their centerlines are traced from the cilium mask during the run.
    """

    return profile.estimators["skeleton_path"].estimator_id == "not_measured"


def build_path_provider_from_profile(
    profile: MeasurementProfile,
    *,
    fixture: PathFixture | None,
    sample_id: str,
) -> PathProvider:
    """Construct the per-sample path-provider callable for ``profile``.

    Parameters
    ----------
    profile : MeasurementProfile
        Its ``skeleton_path`` estimator id selects the mode.
    fixture : PathFixture or None
        Required for ``"not_measured"`` (fixture mode, external skeleton
        paths); must be ``None`` for ``"medial_axis"`` and ``"skeletonize"``.
    sample_id : str
        The sample whose fixture paths to serve in fixture mode.

    Returns
    -------
    PathProvider
        In fixture mode, :meth:`PathFixture.provider_for_sample`. For
        ``"medial_axis"``,
        :func:`ciliascope.measurement.estimators.centerline.trace_medial_axis_centerline_mask`
        on the centre-line mask; for ``"skeletonize"``,
        :func:`ciliascope.measurement.estimators.centerline.trace_skeletonize_centerline_mask`
        on the window of it that holds the foreground
        (:func:`trace_on_foreground_window`). Both producers pass the traced
        path through
        :func:`ciliascope.measurement.estimators.centerline.admit_filament`.

    Raises
    ------
    ValueError
        On a mismatched fixture / profile combination, an unknown estimator
        id, or a fixture without rows for ``sample_id``.
    """

    estimator_id = profile.estimators["skeleton_path"].estimator_id
    if estimator_id == "not_measured":
        if fixture is None:
            raise ValueError(
                "profile selects skeleton_path estimator 'not_measured', which "
                "requires --path-provider-fixture with externally supplied "
                "skeleton paths; pass a path-provider CSV or "
                "select a producer-mode estimator id (medial_axis or skeletonize)"
            )
        return fixture.provider_for_sample(sample_id)

    if fixture is not None:
        raise ValueError(
            f"profile selects skeleton_path estimator {estimator_id!r}, which "
            "produces paths from the cilium mask at runtime; "
            "--path-provider-fixture must not be supplied for producer-mode "
            "profiles"
        )

    # Producer-mode paths are derived from the mask and are about to have a
    # length, a curvature and a width read off them, so each object is checked
    # for a cilium's shape (`admit_filament`) before any of that happens; both
    # extractors admit the same objects.
    #
    # Fixture mode is left alone: those paths were declared in a file rather
    # than derived from the mask, so the mask's shape is not evidence about
    # the path the caller supplied.
    if estimator_id == "medial_axis":
        from ciliascope.measurement.estimators.centerline import (
            admit_filament,
            trace_medial_axis_centerline_mask,
        )

        def medial_axis_provider(
            cilium_id: int, centerline_mask: np.ndarray
        ) -> np.ndarray:
            return admit_filament(
                trace_medial_axis_centerline_mask(centerline_mask), centerline_mask
            )

        return medial_axis_provider

    if estimator_id == "skeletonize":
        from ciliascope.measurement.estimators.centerline import (
            admit_filament,
            trace_skeletonize_centerline_mask,
        )

        def skeletonize_provider(
            cilium_id: int, centerline_mask: np.ndarray
        ) -> np.ndarray:
            return admit_filament(
                trace_on_foreground_window(
                    trace_skeletonize_centerline_mask, centerline_mask
                ),
                centerline_mask,
            )

        return skeletonize_provider

    raise ValueError(
        f"unknown skeleton_path estimator_id {estimator_id!r}; expected "
        "one of 'not_measured', 'medial_axis', 'skeletonize'"
    )


def trace_on_foreground_window(
    trace: Callable[[np.ndarray], np.ndarray], mask: np.ndarray
) -> np.ndarray:
    """Run a skeletonize ``trace`` on the window of ``mask`` that holds its foreground.

    Parameters
    ----------
    trace : Callable[[np.ndarray], np.ndarray]
        A skeletonize tracer returning a ``(row, col)`` path.
    mask : np.ndarray
        2-D centre-line mask over the whole image.

    Returns
    -------
    np.ndarray
        The traced ``(row, col)`` path in image coordinates. A mask with no
        foreground is traced as given, so the tracer's own refusal reaches
        the caller unchanged.

    Notes
    -----
    The window is the foreground's bounding box grown by one background
    pixel on every side that does not lie on the image edge, and the traced
    path is moved back to image coordinates by the window's origin. The path
    equals the one traced on the whole image: thinning changes a pixel only
    from its eight neighbours and never adds foreground, so it ends at the
    same skeleton when everything past the window is background; the
    closed-loop check fills holes from the array edge, which within the
    window touches only background that reaches the image edge through the
    background around the box; and the tracer orders pixels row-major and
    walks a fixed neighbour ring, both unchanged by a translation. Tracing
    on the window spares thinning the whole field: about five million pixels
    on a 2032 x 2432 field for a cilium of a few hundred.
    """

    mask = np.asarray(mask)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return trace(mask)
    cols = np.flatnonzero(mask.any(axis=0))
    row_start = max(int(rows[0]) - 1, 0)
    row_stop = min(int(rows[-1]) + 2, mask.shape[0])
    col_start = max(int(cols[0]) - 1, 0)
    col_stop = min(int(cols[-1]) + 2, mask.shape[1])
    path = np.asarray(
        trace(mask[row_start:row_stop, col_start:col_stop]), dtype=np.float64
    )
    return path + np.array([row_start, col_start], dtype=np.float64)


def resolve_path_source(profile: MeasurementProfile) -> str:
    """Return the per-cilium CSV ``skeleton_path_source`` value for ``profile``.

    Parameters
    ----------
    profile : MeasurementProfile
        The measurement profile.

    Returns
    -------
    str
        The ``PATH_SOURCE_*`` value for its ``skeleton_path`` estimator id.

    Raises
    ------
    ValueError
        On an unknown ``skeleton_path`` estimator id.
    """

    estimator_id = profile.estimators["skeleton_path"].estimator_id
    if estimator_id == "not_measured":
        return PATH_SOURCE_FIXTURE
    if estimator_id == "medial_axis":
        return PATH_SOURCE_CENTERLINE_MEDIAL_AXIS
    if estimator_id == "skeletonize":
        return PATH_SOURCE_CENTERLINE_SKELETONIZE
    raise ValueError(
        f"unknown skeleton_path estimator_id {estimator_id!r}; expected "
        "one of 'not_measured', 'medial_axis', 'skeletonize'"
    )


def resolve_path_source_sha256(
    profile: MeasurementProfile,
    *,
    fixture: PathFixture | None,
    package_mask_sha256: str,
) -> str:
    """Return the per-cilium CSV ``skeleton_path_source_sha256`` value.

    Parameters
    ----------
    profile : MeasurementProfile
        The measurement profile.
    fixture : PathFixture or None
        Required in fixture mode.
    package_mask_sha256 : str
        The package's primary cilium-instance mask SHA256.

    Returns
    -------
    str
        The fixture file's SHA256 in fixture mode; in producer mode
        ``package_mask_sha256``, which identifies the traced mask exactly
        only for a cilium without an object record (module Notes).

    Raises
    ------
    ValueError
        If fixture mode has no fixture, or the estimator id is unknown.
    """

    estimator_id = profile.estimators["skeleton_path"].estimator_id
    if estimator_id == "not_measured":
        if fixture is None:
            raise ValueError(
                "fixture is required to resolve path_source_sha256 for "
                "the 'not_measured' estimator id"
            )
        return fixture.source_sha256
    if estimator_id in {"medial_axis", "skeletonize"}:
        return package_mask_sha256
    raise ValueError(
        f"unknown skeleton_path estimator_id {estimator_id!r}; expected "
        "one of 'not_measured', 'medial_axis', 'skeletonize'"
    )


def skeleton_path_sha256(path: np.ndarray) -> str:
    """Digest one centerline as the per-cilium table's ``skeleton_path_sha256`` records it.

    Parameters
    ----------
    path : numpy.ndarray
        The ``(N, 2)`` centerline points.

    Returns
    -------
    str
        The canonical array digest of the points as little-endian float64.
    """

    return hash_sample_array(np.ascontiguousarray(np.asarray(path, dtype="<f8")))


def _provider_for_arrays(arrays: dict[int, np.ndarray]) -> PathProvider:
    def provider(cilium_id: int, centerline_mask: np.ndarray) -> np.ndarray:
        try:
            path = np.array(arrays[int(cilium_id)], dtype=np.float64, copy=True)
        except KeyError as exc:
            raise ValueError(
                f"path fixture has no path for cilium_id {int(cilium_id)}"
            ) from exc
        validate_path_against_cilium_mask(
            cilium_id=int(cilium_id),
            path=path,
            centerline_mask=centerline_mask,
        )
        return path

    return provider


def _validate_point_indices(
    paths: dict[str | None, dict[int, list[tuple[int, float, float]]]],
) -> None:
    for sample_id, paths_for_sample in paths.items():
        for cilium_id, points in paths_for_sample.items():
            indices = [index for index, _row, _col in points]
            label = (
                f"cilium_id {cilium_id} of sample {sample_id}"
                if sample_id is not None
                else f"cilium_id {cilium_id}"
            )
            if len(indices) != len(set(indices)):
                raise InputRefusal(
                    f"The path-provider fixture has a duplicate point_index for {label}; "
                    "number each point of a path once."
                )
            expected = list(range(len(indices)))
            if sorted(indices) != expected:
                raise InputRefusal(
                    f"The path-provider fixture needs contiguous point_index values "
                    f"from 0 for {label}."
                )

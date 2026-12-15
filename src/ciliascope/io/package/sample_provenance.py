"""Human-readable provenance summary rows for a sample package, shared by the Corpus
view and headless callers.

Omits absent optional fields (slide, acquisition date) rather than emitting
placeholders, and phrases absent annotator or plugin version explicitly.
"""

from __future__ import annotations

from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.io.calibration.pixel_size_probes import channel_values_brief
from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_label,
    pixel_size_value_text,
)


_CARDINALITY_PHRASING: dict[str, str] = {
    "one_per_nucleus": "one cilium per nucleus",
    "multiple_per_nucleus": "several cilia per nucleus",
}


def sample_provenance_summary(package: SamplePackage) -> tuple[tuple[str, str], ...]:
    """Return ordered ``(label, value)`` provenance rows for ``package`` covering
    identity, calibration (µm/px and cross-check details), cardinality, seeding
    models, special-case flags, object counts, and plugin version.
    """

    rows: list[tuple[str, str]] = [("Sample", package.sample_id)]

    if package.annotator is None:
        rows.append(
            ("Annotator", "none; masks came from a model, with no hand annotation")
        )
    else:
        rows.append(("Annotator", package.annotator))

    if package.slide_id is not None:
        rows.append(("Slide", package.slide_id))
    if package.acquisition_date is not None:
        rows.append(("Acquired", package.acquisition_date))

    source = pixel_size_source_label(package.pixel_size_um_source)
    pixel_size = f"{package.pixel_size_um:g} µm/px, from {source}"
    if package.pixel_size_um_cross_checked_sources:
        # The other sources the value was compared with, and how far the
        # furthest of them was when that exceeded their rounding: a typed
        # value kept over the image's metadata reads as exactly that.
        stated = package.pixel_size_um_cross_checked_stated_um_per_px
        others = ", ".join(
            f"{pixel_size_source_label(other)} ({pixel_size_value_text(stated[other])} µm/px)"
            if other in stated
            else pixel_size_source_label(other)
            for other in package.pixel_size_um_cross_checked_sources
        )
        pixel_size += f"; checked against {others}"
        drift = package.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
        if drift is not None:
            pixel_size += f" (largest difference {drift:.3g} µm/px)"
    if package.pixel_size_um_stated_by_channel:
        # The channel files gave the image no value of their own; what each
        # stated is named by the channel's position, as the package records
        # no file names.
        pixel_size += (
            "; the channel files do not state one pixel size: "
            + channel_values_brief((), package.pixel_size_um_stated_by_channel)
        )
    rows.append(("Pixel size", pixel_size))

    rows.append(
        (
            "Cilia per nucleus",
            _CARDINALITY_PHRASING.get(
                package.object_cardinality, package.object_cardinality
            ),
        )
    )

    for role, model_id in sorted(package.prediction_source_model_ids.items()):
        if model_id:
            rows.append((f"{_role_label(role)} model", model_id))

    if package.confirmed_no_cilia:
        rows.append(("Contents", "confirmed to hold no cilia"))
    if package.confirmed_no_nuclei:
        rows.append(("Contents", "confirmed to hold no nuclei"))
    if package.overlay_derived:
        rows.append(
            (
                "Channels",
                "split from a packed overlay; intensities are not raw acquisition",
            )
        )

    rows.append(("Objects", _object_counts(package)))
    rows.append(
        (
            "Finalized by",
            (
                "CiliaSCOPE, version not recorded"
                if package.plugin_version is None
                else f"CiliaSCOPE {package.plugin_version}"
            ),
        )
    )
    return tuple(rows)


def _role_label(role: str) -> str:
    """Turn a companion-mask role key into a plain object name.

    Role keys are companion-mask keys such as ``cilium_predicted``; the
    ``_predicted`` marker is dropped and remaining underscores become spaces.
    """

    cleaned = role.removesuffix("_predicted").replace("_", " ").strip()
    return cleaned.capitalize() if cleaned else role


def _object_counts(package: SamplePackage) -> str:
    parts = [
        f"{len(package.cilium_objects)} cilia",
        f"{len(package.nucleus_objects)} nuclei",
    ]
    if package.parent_links:
        parts.append(f"{len(package.parent_links)} parent links")
    if package.basal_body_annotations:
        parts.append(f"{len(package.basal_body_annotations)} basal bodies")
    return ", ".join(parts)

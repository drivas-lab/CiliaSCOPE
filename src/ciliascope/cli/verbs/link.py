"""``ciliascope link``: parent-nucleus links by the proximity rule.

The verb reads a sample package from disk, applies the proximity rule to
its cilium and nucleus masks, and emits the resulting parent links as
YAML on stdout; with ``--scope persistent`` it also writes them into the
package.

The rule and its records are the ones a folder run (``ciliascope
batch``) and the napari link tool use, from
``ciliascope.linking.parent_assignment``: each cilium takes the nearest
nucleus by mask support within the default distance limit, converted to
pixels at the package's pixel size; a link is auto-confirmed or flagged
by its margin; and for a package declared one cilium per nucleus the
farther claimants of a contested nucleus have their parent withdrawn.
The package's own ``object_cardinality`` says which object type applies.
For the same masks the verb therefore stores the same ``parent_links``
as a folder run: a ``proximity_predicted`` record with its confidence, a
``proximity_predicted`` record with no parent when no nucleus is in
range, or a ``proximity_predicted_demoted`` record, each naming its
recipe.

Object-backed nucleus packages use accepted stored object masks rather
than the lossy nucleus companion projection. When a cilium is equally
near two nuclei the lowest nucleus id wins and the record is flagged;
the tie is also reported in ``contested_assignments``.

A person's links and orphan marks already in the package are never
replaced, and neither is a cascade model's link to a parent or its claim
that a cilium has none. Every other suggestion in the package, a parent
the cascade model withdrew among them, is derived again from the masks as
they are.

Three packages are refused. One whose recorded pixel size lies outside the
accepted range has no distance limit that can be expressed in pixels, so
it is not linked on either scope. One whose stored cilium or nucleus mask
holds a label in disconnected pieces is not linked on either scope
either: reading gives each piece a label of its own in memory, and links
to those labels would name labels the stored masks do not hold. Opening
the image in the plugin stores the split. A finalized package is not
written to: its finalization record covers its parent links, so a changed
link would leave a package that no longer is what was finalized. The
sample is unfinalized, linked and finalized again instead; ``--scope
ephemeral`` still shows what the rule gives.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import yaml

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_error, emit_success
from ciliascope.cli.verbs._guards import (
    SAMPLE_PACKAGE_LOAD_ERRORS,
    sample_package_error,
    sample_yaml_path,
)
from ciliascope.contracts.sample_package import (
    LINK_VERB_SCOPES,
    REVIEWED_ASSIGNMENT_SOURCES,
    ParentLink,
)
from ciliascope.data.nucleus_object_projection import accepted_nucleus_object_masks
from ciliascope.io.package.package_faults import fault_clause
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode
from ciliascope.contracts.sample_package_errors import (
    SamplePackageSemanticError,
    record_naming_absent_object,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    recorded_pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.pixel_size_conversions import micrometers_to_pixels
from ciliascope.io.package.finalization_records import (
    manifest_carries_finalization_record,
)
from ciliascope.io.package.manifest_rewrite import rewrite_package_manifest
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_package
from ciliascope.io.package.reader import (
    derive_persisted_annotation_status,
    load_sample_package,
    load_sample_payload,
)
from ciliascope.io.yaml_files import read_yaml
from ciliascope.instance_edit.piece_sentences import stored_label_in_pieces_refusal
from ciliascope.linking.parent_assignment import (
    DEFAULT_MAX_PARENT_LINK_DISTANCE_UM,
    ProximityAssignmentDiagnostic,
    assign_parents_by_proximity_to_nucleus_objects_with_diagnostics,
    assign_parents_by_proximity_with_diagnostics,
    parent_links_after_proximity_rule,
)
from ciliascope.measurement.payload_validation import stored_label_in_pieces_sources


def _build_parser() -> argparse.ArgumentParser:
    parser = YamlArgumentParser(
        prog="ciliascope link",
        description=(
            "Link each cilium of a sample package to its parent nucleus by "
            "the proximity rule a folder run and the plugin's link tool "
            "use: nearest nucleus by mask support within "
            f"{DEFAULT_MAX_PARENT_LINK_DISTANCE_UM:g} µm, one cilium per "
            "nucleus unless the package declares a multiciliated object "
            "type. Links and orphan marks a person made are kept."
        ),
    )
    parser.add_argument(
        "--sample",
        required=True,
        help="Path to the sample package directory or sample.yaml manifest.",
    )
    parser.add_argument(
        "--scope",
        choices=LINK_VERB_SCOPES,
        default="ephemeral",
        help=(
            "Whether to write the links into the package (persistent) or "
            "only emit them on stdout (ephemeral)."
        ),
    )
    return parser


def _persist_links(*, package, parent_links: tuple[ParentLink, ...]) -> None:
    updated = replace(
        package,
        parent_links=parent_links,
        annotation_status=derive_persisted_annotation_status(
            package,
            parent_links=parent_links,
        ),
    )
    if updated.root_dir is None:
        raise RuntimeError(
            "package loaded without root_dir; cannot persist parent links"
        )
    # The manifest writer always re-stamps the current
    # package_schema_version according to the writer contract.
    rewrite_package_manifest(updated, updated.root_dir)


def _keyed_by_package_cilium_ids(*, package, by_label: dict[int, object]) -> dict[int, object]:
    """Re-key per-label results by the package's cilium ids.

    A package that stores cilium polylines names its cilia by polyline id,
    which need not equal the mask label; a package without polylines uses
    the mask label itself.
    """

    polylines = tuple(package.cilium_polylines)
    if not polylines:
        return by_label

    cilium_ids_by_label_id: dict[int, list[int]] = {}
    for polyline in polylines:
        cilium_ids_by_label_id.setdefault(
            int(polyline.label_id),
            [],
        ).append(int(polyline.cilium_id))

    remapped: dict[int, object] = {}
    for label_id, value in sorted(by_label.items()):
        cilium_ids = cilium_ids_by_label_id.get(int(label_id), [])
        if not cilium_ids:
            raise ValueError(
                f"its cilium mask holds cilium {int(label_id)}, which none of its "
                "centerline records names"
            )
        if len(cilium_ids) > 1:
            raise ValueError(
                f"its centerline records {', '.join(str(i) for i in sorted(cilium_ids))} "
                f"all name cilium {int(label_id)} of its mask, so which of them to "
                "link is unclear; link them by hand in the CiliaSCOPE plugin"
            )
        remapped[cilium_ids[0]] = value
    return remapped


def _contested_assignments(
    diagnostics: dict[int, ProximityAssignmentDiagnostic],
) -> list[dict[str, int | float | None]]:
    """List cilia whose nearest nucleus was chosen over an equidistant runner-up.

    A vote is contested when the closest and next-closest nuclei lie at
    the same distance from the cilium footprint. The proximity rule
    breaks such ties in favour of the lowest nucleus id and flags the
    record, but the choice is arbitrary: both nuclei are equally
    plausible parents. Reporting these lets a reviewer confirm or correct
    the parent before per-nucleus aggregation treats the chosen winner as
    settled.

    Each record carries the package's ``cilium_id``, the nucleus the tie
    was broken toward, and both tied distances. Records are sorted by
    cilium id.
    """

    return [
        {
            "cilium_id": int(cilium_id),
            "parent_nucleus_id": diagnostic.parent_nucleus_id,
            "distance_best_px": diagnostic.distance_best_px,
            "distance_second_best_px": diagnostic.distance_second_best_px,
        }
        for cilium_id, diagnostic in sorted(diagnostics.items())
        if diagnostic.distance_best_px is not None
        and diagnostic.distance_second_best_px is not None
        and diagnostic.distance_best_px == diagnostic.distance_second_best_px
    ]


def run(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    sample_yaml = sample_yaml_path(args.sample)
    if sample_yaml is None or not sample_yaml.is_file():
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.SAMPLE_MANIFEST_NOT_FOUND,
            message=(
                f"--sample {args.sample} is not a sample package folder or its "
                "sample.yaml; give the folder that holds sample.yaml."
                if sample_yaml is None
                else f"No sample.yaml was found at {sample_yaml}; give a sample package "
                "folder that holds one."
            ),
            context={"sample": str(args.sample)},
        )
        emit_error(err)
        return err.exit_code

    try:
        package = load_sample_package(sample_yaml)
    except (*SAMPLE_PACKAGE_LOAD_ERRORS, yaml.YAMLError) as exc:
        err = sample_package_error(exc, context={"sample": str(args.sample)})
        emit_error(err)
        return err.exit_code
    if "nucleus" not in package.companion_masks:
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            message=(
                f"Sample {package.sample_id} is not linked because it has no nucleus "
                "mask; find or draw nuclei in the CiliaSCOPE plugin and save before "
                "linking."
            ),
            context={
                "sample_id": package.sample_id,
                "available_companion_roles": sorted(package.companion_masks),
            },
        )
        emit_error(err)
        return err.exit_code

    try:
        payload = load_sample_payload(sample_yaml)
    except SamplePackageSemanticError as err:
        absent = record_naming_absent_object(err)
        reason = (
            absent.plain_sentence
            if absent is not None
            else fault_clause(err) or "its records do not agree with its masks"
        )
        cli_error = CiliaScopeError(
            code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
            message=f"Sample {package.sample_id} is not linked because {reason}.",
            context={"sample_id": package.sample_id, "detail": str(err)},
        )
        emit_error(cli_error)
        return cli_error.exit_code
    except (*SAMPLE_PACKAGE_LOAD_ERRORS, yaml.YAMLError) as exc:
        err = sample_package_error(exc, context={"sample": str(args.sample)})
        emit_error(err)
        return err.exit_code

    package = payload.package
    if args.scope == "persistent":
        # A package CiliaML wrote is not written to, whether or not this
        # run would change a record in it, and that is said before any
        # other reason the package cannot take the links.
        refuse_writing_into_ciliaml_package(sample_yaml.parent)
    pixel_size_statement = recorded_pixel_size_outside_accepted_range(
        package.pixel_size_um, package.pixel_size_um_source
    )
    if pixel_size_statement is not None:
        # The distance limit is a length in micrometres; without a usable
        # pixel size it has no value in pixels, and no limit in pixels is
        # substituted for it.
        cli_error = CiliaScopeError(
            code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
            message=(
                f"Sample {package.sample_id} is not linked: {pixel_size_statement}; "
                "open the image in the plugin, state its pixel size in Load images and "
                "save it."
            ),
            context={
                "kind": "pixel_size_outside_accepted_range",
                "sample_id": package.sample_id,
                "pixel_size_um": float(package.pixel_size_um),
                "pixel_size_um_source": str(package.pixel_size_um_source),
                "accepted_range_um_per_px": list(PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX),
            },
        )
        emit_error(cli_error)
        return cli_error.exit_code
    split_sources = stored_label_in_pieces_sources(payload)
    if split_sources:
        # Reading gave each extra piece of a stored label a label of its own
        # and moved or dropped the records that named it. Links made against
        # those labels would name labels the stored masks do not hold, and
        # writing the read's records would retarget or erase a person's link
        # or basal-body mark. This verb writes only the manifest, so it does
        # not link such a sample on either scope; the plugin stores the split
        # masks and records together.
        cli_error = CiliaScopeError(
            code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
            message=(
                f"Sample {package.sample_id} is not linked: "
                f"{stored_label_in_pieces_refusal(split_sources, action='linked')}"
            ),
            context={
                "kind": "stored_label_in_pieces",
                "sample_id": package.sample_id,
                "split_sources": list(split_sources),
            },
        )
        emit_error(cli_error)
        return cli_error.exit_code
    # With no label in pieces the read changed no record, but the manifest
    # is still rewritten from the package as stored, so nothing the read
    # derived reaches the disk.
    stored_package = (
        payload.stored_package if payload.stored_package is not None else package
    )
    if args.scope == "persistent" and manifest_carries_finalization_record(
        read_yaml(sample_yaml)
    ):
        cli_error = CiliaScopeError(
            code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
            message=(
                f"No parent links were written because sample {package.sample_id} is "
                "finalized and its finalization record covers its parent links; "
                "unfinalize it in the plugin, link it and finalize it again, or run "
                "with --scope ephemeral to see the links without writing them."
            ),
            context={
                "kind": "finalized_package",
                "sample_id": package.sample_id,
            },
        )
        emit_error(cli_error)
        return cli_error.exit_code
    max_distance_px = micrometers_to_pixels(
        DEFAULT_MAX_PARENT_LINK_DISTANCE_UM, package.pixel_size_um
    )
    if package.nucleus_objects:
        try:
            diagnostics_by_label = (
                assign_parents_by_proximity_to_nucleus_objects_with_diagnostics(
                    payload.mask,
                    accepted_nucleus_object_masks(payload),
                    max_distance_px=max_distance_px,
                )
            )
        except ValueError as err:
            cli_error = CiliaScopeError(
                code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
                message=(
                    f"Sample {package.sample_id} is not linked because its nucleus "
                    "objects do not fit its masks; open the image in the CiliaSCOPE "
                    "plugin and save it again."
                ),
                context={"sample_id": package.sample_id, "detail": str(err)},
            )
            emit_error(cli_error)
            return cli_error.exit_code
    else:
        diagnostics_by_label = assign_parents_by_proximity_with_diagnostics(
            payload.mask,
            payload.companion_masks["nucleus"],
            max_distance_px=max_distance_px,
        )

    try:
        diagnostics = _keyed_by_package_cilium_ids(
            package=package,
            by_label=diagnostics_by_label,
        )
    except ValueError as err:
        cli_error = CiliaScopeError(
            code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
            message=f"Sample {package.sample_id} is not linked because {err}.",
            context={"sample_id": package.sample_id},
        )
        emit_error(cli_error)
        return cli_error.exit_code

    # The records come from the one writer a folder run and the plugin's
    # link tool share. A person's records stay, and so do a cascade model's
    # links and its claims that a cilium has no parent; every other
    # suggestion, a parent the cascade model withdrew among them, is derived
    # again.
    stored = {int(link.cilium_id): link for link in stored_package.parent_links}
    after = parent_links_after_proximity_rule(
        stored,
        diagnostics,
        max_distance_px=max_distance_px,
        allow_multiple_cilia_per_nucleus=(
            package.object_cardinality == "multiple_per_nucleus"
        ),
    )
    parent_links = tuple(after[cilium_id] for cilium_id in sorted(after))

    # The emitted links and the two counts are the same on both scopes: a
    # caller previewing the result sees what the persistent run stores,
    # so a parser does not have to special-case key absence.
    serialized_assignments = [
        {
            "cilium_id": int(cilium_id),
            "parent_nucleus_id": (
                None
                if after[cilium_id].parent_nucleus_id is None
                else int(after[cilium_id].parent_nucleus_id)
            ),
            "assignment_source": after[cilium_id].assignment_source,
            "predicted_confidence": after[cilium_id].predicted_confidence,
        }
        for cilium_id in sorted(diagnostics)
    ]
    reviewed_record_count = sum(
        1
        for link in stored_package.parent_links
        if link.assignment_source in REVIEWED_ASSIGNMENT_SOURCES
    )
    changed_count = sum(
        1 for cilium_id, link in after.items() if stored.get(cilium_id) != link
    ) + sum(1 for cilium_id in stored if cilium_id not in after)

    # Compared record by record with the manifest as stored, so the count
    # is what the write changes on disk.
    if args.scope == "persistent" and changed_count:
        _persist_links(package=stored_package, parent_links=parent_links)
    emit_success(
        {
            "sample_id": package.sample_id,
            "scope": args.scope,
            "assignments": serialized_assignments,
            "contested_assignments": _contested_assignments(diagnostics),
            "written_count": int(changed_count) if args.scope == "persistent" else 0,
            "skipped_reviewed_count": int(reviewed_record_count),
        }
    )
    return EXIT_SUCCESS


__all__ = ["run"]

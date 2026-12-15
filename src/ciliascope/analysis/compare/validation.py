"""Check a comparison for errors and limitations before analysis.

Each check yields a :class:`ValidationMessage` with a stable code; an error
blocks the analysis, a warning or information line does not.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import yaml

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.contracts.measurement_profile import (
    FieldAggregatorSettings,
    MeasurementProfile,
)
from ciliascope.name_lists import DESIGN_NAMES_SHOWN, some_names

from .pairing import pairing_summary, replicate_pairing
from .project import ASSUMED_REPLICATE_LABEL, AnalysisProject, ImageKey, ProjectImage
from .run_folder import RunFolder, distinct_run_names

Severity = Literal["error", "warning", "info"]
"""An error blocks the analysis; a warning and an information line do not."""

REFERENCE_NOT_CHOSEN = "reference_not_chosen"
"""Two groups are compared, no control was chosen, and neither name, or both,
reads as one."""


@dataclass(frozen=True)
class ValidationMessage:
    """One finding about a comparison.

    Attributes
    ----------
    severity : Severity
        ``"error"``, ``"warning"`` or ``"info"``.
    code : str
        A stable identifier of the check.
    text : str
        The finding as a sentence for the scientist.
    image_keys : tuple of ImageKey
        The images the finding concerns, if any.
    run_ids : tuple of str
        The runs the finding concerns, if any.
    """

    severity: Severity
    code: str
    text: str
    image_keys: tuple[ImageKey, ...] = ()
    run_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationReport:
    """Every finding about a comparison, errors first.

    Attributes
    ----------
    messages : tuple of ValidationMessage
    """

    messages: tuple[ValidationMessage, ...]

    @property
    def blocking(self) -> bool:
        """Whether any finding is an error."""
        return any(message.severity == "error" for message in self.messages)


def _image_word(count: int) -> str:
    return "image" if count == 1 else "images"


def _images_have(count: int) -> str:
    return f"{count} {_image_word(count)} {'has' if count == 1 else 'have'}"


def _is_are(count: int) -> str:
    return "is" if count == 1 else "are"


def validate_project(
    project: AnalysisProject,
    runs: Mapping[str, RunFolder],
    run_names: Mapping[str, str] | None = None,
) -> ValidationReport:
    """Report blocking comparison errors before warnings. Identical image digests block
    analysis. Repeated names with different pixels only warn. Mixed profiles require
    each run’s saved measurement profile.
    """

    names = distinct_run_names(runs, run_names)

    def label(run: RunFolder) -> str:
        return run.label_named(names[run.run_id])

    errors: list[ValidationMessage] = []
    warnings: list[ValidationMessage] = []
    included = project.included()
    included_run_ids = tuple(dict.fromkeys(image.run_id for image in included))

    for project_run in project.runs:
        if project_run.run_id not in runs:
            errors.append(
                ValidationMessage(
                    "error",
                    "run_missing",
                    f"Run folder not found: {project_run.path}. "
                    "Use Find moved folder… to point at its new location.",
                    run_ids=(project_run.run_id,),
                )
            )

    if not included:
        errors.append(ValidationMessage("error", "no_included_images", "No images are included."))

    missing_groups = tuple(
        (image.run_id, image.sample_id) for image in included if image.group is None
    )
    # An unassigned image is reported and left out of the analysis rather
    # than stopping it: the cohort is derived from fully assigned images only.
    if missing_groups:
        warnings.append(
            ValidationMessage(
                "warning",
                "no_group",
                f"{_images_have(len(missing_groups))} no Group and "
                f"{_is_are(len(missing_groups))} not analyzed.",
                image_keys=missing_groups,
            )
        )

    # An image with a Group and no Replicate is summarized under its Group's
    # one assumed replicate. It is never a declared replicate: a Group with
    # nothing else cannot be tested, and beside declared replicates it is
    # shown but not counted.
    assumed_by_group: dict[str, list[ImageKey]] = defaultdict(list)
    declared_groups: set[str] = set()
    for image in included:
        if image.group is None:
            continue
        if image.replicate_assumed:
            assumed_by_group[image.group].append((image.run_id, image.sample_id))
        else:
            declared_groups.add(image.group)
    for group, keys in assumed_by_group.items():
        if group in declared_groups:
            warnings.append(
                ValidationMessage(
                    "warning",
                    "assumed_replicate_beside_declared",
                    f"In Group {group}, {_images_have(len(keys))} no Replicate; "
                    f"{'it is' if len(keys) == 1 else 'they are'} shown as Replicate "
                    f"{ASSUMED_REPLICATE_LABEL} and not counted in the test.",
                    image_keys=tuple(keys),
                )
            )
        else:
            warnings.append(
                ValidationMessage(
                    "warning",
                    "assumed_replicate_group",
                    f"Group {group} has no declared Replicate, so its "
                    f"{_image_word(len(keys))} {_is_are(len(keys))} summarized as Replicate "
                    f"{ASSUMED_REPLICATE_LABEL} and not tested.",
                    image_keys=tuple(keys),
                )
            )
    reserved = tuple(
        (image.run_id, image.sample_id)
        for image in included
        if image.replicate is not None
        and image.replicate.strip().casefold() == ASSUMED_REPLICATE_LABEL.casefold()
    )
    if reserved:
        errors.append(
            ValidationMessage(
                "error",
                "reserved_replicate_label",
                f"Replicate {ASSUMED_REPLICATE_LABEL} marks images with no declared Replicate; "
                "give these images another Replicate label, or clear it.",
                image_keys=reserved,
            )
        )

    if len(project.groups()) < 2:
        errors.append(
            ValidationMessage(
                "error",
                "fewer_than_two_groups",
                "At least two Groups are needed to compare.",
                image_keys=tuple((image.run_id, image.sample_id) for image in included),
            )
        )

    identity_errors, identity_warnings = _image_identity_messages(
        project.analyzed(), runs, lambda run_id: names.get(run_id, run_id)
    )
    errors.extend(identity_errors)
    warnings.extend(identity_warnings)

    for run_id in included_run_ids:
        run = runs.get(run_id)
        if run is None:
            continue
        included_ids = {image.sample_id for image in included if image.run_id == run_id}
        included_images = tuple(image for image in run.images if image.sample_id in included_ids)
        if included_images and all(
            image.annotator is None and image.cilium_mask_model_id is None
            for image in included_images
        ):
            errors.append(
                ValidationMessage(
                    "error",
                    "anonymous_run",
                    f"Run {label(run)} records no annotator and no model; "
                    "set the annotator in Settings and measure again.",
                    image_keys=tuple((run_id, image.sample_id) for image in included_images),
                    run_ids=(run_id,),
                )
            )

    included_runs = tuple(runs[run_id] for run_id in included_run_ids if run_id in runs)
    fingerprints = tuple(dict.fromkeys(run.profile_fingerprint for run in included_runs))
    profiles_differ = len(fingerprints) > 1
    if profiles_differ:
        for run in included_runs:
            if run.profile_path is None:
                errors.append(
                    ValidationMessage(
                        "error",
                        "profile_file_missing",
                        f"Run {label(run)} has no record of its measurement settings; "
                        "measure it again to compare it with runs measured differently.",
                        run_ids=(run.run_id,),
                    )
                )

    reference = project.settings.reference_group
    if reference is not None and reference not in project.groups():
        errors.append(
            ValidationMessage(
                "error",
                "reference_not_a_group",
                f"{reference} is not one of the Groups being compared; "
                "pick another group to compare to.",
            )
        )
    elif (
        reference is None
        and len(project.groups()) == 2
        and project.default_reference_group() is None
    ):
        # A difference between two groups is one minus the other; with no
        # control chosen or named, which one is subtracted would follow the
        # order the images happen to be listed in.
        errors.append(
            ValidationMessage("error", REFERENCE_NOT_CHOSEN, "Choose the control group.")
        )

    replicates_by_group: dict[str, set[str]] = defaultdict(set)
    groups_by_replicate: dict[str, set[str]] = defaultdict(set)
    keys_by_group: dict[str, list[ImageKey]] = defaultdict(list)
    keys_by_replicate: dict[str, list[ImageKey]] = defaultdict(list)
    for image in included:
        if image.group is None or image.replicate is None:
            continue
        replicates_by_group[image.group].add(image.replicate)
        groups_by_replicate[image.replicate].add(image.group)
        keys_by_group[image.group].append((image.run_id, image.sample_id))
        keys_by_replicate[image.replicate].append((image.run_id, image.sample_id))

    for group, replicate_labels in replicates_by_group.items():
        if len(replicate_labels) == 1:
            warnings.append(
                ValidationMessage(
                    "warning",
                    "single_replicate_group",
                    f"Group {group} has one Replicate, so it can be summarized but not tested.",
                    image_keys=tuple(keys_by_group[group]),
                )
            )
    for group, replicate_labels in replicates_by_group.items():
        if len(replicate_labels) == 2:
            warnings.append(
                ValidationMessage(
                    "warning",
                    "two_replicate_group",
                    f"Group {group} has two Replicates; the test runs but is unlikely to "
                    "detect a real difference.",
                    image_keys=tuple(keys_by_group[group]),
                )
            )
    recurring = [replicate for replicate, groups in groups_by_replicate.items() if len(groups) > 1]
    if project.settings.replicates_matched:
        # With replicates declared matched a recurring label is the pairing
        # itself: the information line says which replicates pair across
        # which groups.
        pairing = replicate_pairing(project)
        warnings.append(
            ValidationMessage(
                "info",
                "replicate_pairing",
                pairing_summary(pairing),
                image_keys=tuple(
                    key for replicate in recurring for key in keys_by_replicate[replicate]
                ),
            )
        )
        for group in pairing.unpaired_groups:
            warnings.append(
                ValidationMessage(
                    "warning",
                    "replicates_unpaired_group",
                    f"No Replicate label of Group {group} appears in another Group, so "
                    f"none of {group}'s replicates is paired and it is not tested.",
                    image_keys=tuple(keys_by_group[group]),
                )
            )
    elif recurring:
        # One notice for all of them: a slide-and-well label that recurs in
        # every group is the ordinary case, and four copies of the same
        # sentence bury the checks that differ.
        if len(recurring) == 1:
            subject = f"Replicate {recurring[0]} is used"
        else:
            subject = f"Replicates {some_names(recurring, shown=DESIGN_NAMES_SHOWN)} are used"
        warnings.append(
            ValidationMessage(
                "warning",
                "replicate_label_recurs",
                f"{subject} in more than one Group; the same label in two Groups is "
                "treated as two separate replicates. If each replicate was one experiment "
                "that included every Group, tick Replicates are matched across groups.",
                image_keys=tuple(
                    key for replicate in recurring for key in keys_by_replicate[replicate]
                ),
            )
        )
    span_sentence = cilium_length_span_difference(included_runs, included, names)
    if profiles_differ or span_sentence is not None:
        run_labels = some_names((label(run) for run in included_runs), shown=DESIGN_NAMES_SHOWN)
        sentences = (
            field_aggregator_differences(included_runs, names) if profiles_differ else ()
        ) + (() if span_sentence is None else (span_sentence,))
        differences = "".join(f" {sentence}" for sentence in sentences)
        opening = (
            "Runs were measured with different settings"
            if profiles_differ
            else "Runs found cilia with different settings"
        )
        warnings.append(
            ValidationMessage(
                "warning",
                "mixed_profiles",
                f"{opening}: {run_labels}.{differences} "
                "Differences between groups may come from the settings.",
                run_ids=tuple(run.run_id for run in included_runs),
            )
        )

    return ValidationReport(tuple((*errors, *warnings)))


def _image_identity_messages(
    analyzed: Sequence[ProjectImage],
    runs: Mapping[str, RunFolder],
    run_name: Callable[[str], str],
) -> tuple[list[ValidationMessage], list[ValidationMessage]]:
    """The errors and warnings on which analyzed images might be one image.

    A compared image is the image a run measured under a name, so two runs
    may each hold an image of the same name and both are analyzed. Two
    analyzed images whose runs recorded the same pixel digest hold the same
    pixel data, whatever they are called, and would count one image twice:
    that is an error. Images that share a name and whose digests differ are
    analyzed, with a warning to make sure they are not the same images. An
    image left out of the analysis (excluded, or with no Group) counts for
    nothing, so it is checked against nothing.
    """

    digests: dict[ImageKey, str] = {}
    for image in analyzed:
        run = runs.get(image.run_id)
        if run is None:
            continue
        measured = next((item for item in run.images if item.sample_id == image.sample_id), None)
        if measured is not None:
            digests[(image.run_id, image.sample_id)] = measured.image_sha256

    def named(key: ImageKey) -> str:
        return f"{key[1]} in {run_name(key[0])}"

    errors: list[ValidationMessage] = []
    by_digest: dict[str, list[ImageKey]] = defaultdict(list)
    for key, digest in digests.items():
        by_digest[digest].append(key)
    identical = [keys for keys in by_digest.values() if len(keys) > 1]
    if identical:
        sets = [some_names(named(key) for key in keys) for keys in identical]
        listed = some_names(sets, separator="; ")
        errors.append(
            ValidationMessage(
                "error",
                "identical_image",
                "These images hold identical pixel data, so the same image would be "
                f"counted twice: {listed}. "
                "Leave all but one of each out of the comparison.",
                image_keys=tuple(key for keys in identical for key in keys),
                run_ids=tuple(dict.fromkeys(key[0] for keys in identical for key in keys)),
            )
        )

    identical_keys = {key for keys in identical for key in keys}
    by_name: dict[str, list[ImageKey]] = defaultdict(list)
    for key in digests:
        by_name[key[1]].append(key)
    shared = {
        name: keys
        for name, keys in by_name.items()
        if len({key[0] for key in keys}) > 1 and not set(keys) <= identical_keys
    }
    warnings: list[ValidationMessage] = []
    if shared:
        shared_runs = tuple(dict.fromkeys(key[0] for keys in shared.values() for key in keys))
        count = len(shared)
        names_text = some_names(shared)
        in_runs = some_names((run_name(run_id) for run_id in shared_runs), shown=DESIGN_NAMES_SHOWN)
        text = (
            f"{count} image {'name appears' if count == 1 else 'names appear'} in more than "
            f"one run ({names_text}, in {in_runs}); each is analyzed as a separate image."
        )
        text += (
            " Their recorded pixel data differ; make sure they are not the same images "
            "measured twice."
        )
        warnings.append(
            ValidationMessage(
                "warning",
                "shared_image_name",
                text,
                image_keys=tuple(key for keys in shared.values() for key in keys),
                run_ids=shared_runs,
            )
        )
    return errors, warnings


def _minimum_phrase(settings: FieldAggregatorSettings) -> str:
    minimum = settings.minimum_nucleus_diameter_um
    return "not stated" if minimum is None else f"{minimum:g} µm"


def _confluence_phrase(settings: FieldAggregatorSettings) -> str:
    if settings.confluence_area == "nuclei_meeting_minimum_diameter":
        return "only nuclei at or above the minimum diameter"
    return "all nucleus pixels"


def _edge_phrase(settings: FieldAggregatorSettings) -> str:
    edges = settings.excluded_edges
    if not edges:
        return "none"
    named = edges[0] if len(edges) == 1 else ", ".join(edges[:-1]) + " and " + edges[-1]
    fraction = settings.minimum_visible_arc_fraction
    if fraction is None:
        return named
    return (
        f"{named}, keeping nuclei with at least {fraction:.0%} of their outline visible"
    )


def _cilium_minimum_phrase(settings: FieldAggregatorSettings) -> str:
    minimum = settings.minimum_cilium_length_um
    return "not stated (every cilium counted)" if minimum == 0.0 else f"{minimum:g} µm"


# Each per-field setting a reader may need named when two runs disagree: the
# opening of its sentence and how one run's value reads in it.
_FIELD_AGGREGATOR_SENTENCES = (
    ("The minimum nucleus diameter was", _minimum_phrase),
    ("Confluence counted", _confluence_phrase),
    ("Objects touching these image edges were left out:", _edge_phrase),
    ("The minimum cilium length (judged on the centerline length) was", _cilium_minimum_phrase),
)


def field_aggregator_differences(
    runs: tuple[RunFolder, ...], run_names: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Plain sentences naming each per-field setting on which ``runs`` differ.

    Parameters
    ----------
    runs : tuple of RunFolder
        The runs to compare.
    run_names : Mapping[str, str] or None, optional
        Names to call runs by, by run id; others use their display name.

    Returns
    -------
    tuple of str
        One sentence per differing setting: minimum nucleus diameter,
        confluence area, excluded image edges, minimum cilium length. Read
        from each run's ``measurement_profile.yaml``; a run without a
        readable profile contributes nothing, so the sentences never guess
        at a setting no file records.
    """

    labelled: list[tuple[str, FieldAggregatorSettings]] = []
    for run in runs:
        if run.profile_path is None:
            continue
        try:
            profile = MeasurementProfile.read_yaml(run.profile_path)
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            continue
        labelled.append(
            ((run_names or {}).get(run.run_id, run.display_name), profile.field_aggregator)
        )
    sentences: list[str] = []
    for opening, phrase in _FIELD_AGGREGATOR_SENTENCES:
        by_value: dict[str, list[str]] = {}
        for name, settings in labelled:
            by_value.setdefault(phrase(settings), []).append(name)
        if len(by_value) < 2:
            continue
        parts = [f"{value} in {some_names(names, shown=DESIGN_NAMES_SHOWN)}" for value, names in by_value.items()]
        sentences.append(f"{opening} {some_names(parts, shown=DESIGN_NAMES_SHOWN, separator=', and ')}.")
    return tuple(sentences)


def _span_phrase(bounds: CiliumLengthBounds) -> str:
    return f"{bounds.minimum_length_um:g}–{bounds.maximum_length_um:g} µm"


def cilium_length_span_difference(
    runs: tuple[RunFolder, ...],
    included: Sequence[ProjectImage],
    run_names: Mapping[str, str] | None = None,
) -> str | None:
    """A sentence naming each cilium length span the included images were found under.

    Parameters
    ----------
    runs : tuple of RunFolder
        The runs to read.
    included : Sequence[ProjectImage]
        The images to consider; others are ignored.
    run_names : Mapping[str, str] or None, optional
        Names to call runs by, by run id; others use their display name.

    Returns
    -------
    str or None
        ``None`` when every included image that records a span records the
        same one. Otherwise one sentence naming each span with its runs.

    Notes
    -----
    The span is the one each run recorded for each image, copied from the
    image's package. An image that records none (cilia drawn by hand)
    contributes nothing, so the sentence never guesses at a span no file
    records. A span describes the prediction the cilia came from, so the
    sentence also counts the images whose cilia were edited by hand after
    it, which the span no longer covers in full.
    """

    included_ids = {(image.run_id, image.sample_id) for image in included}
    names_by_span: dict[str, list[str]] = {}
    edited_images = sum(
        1
        for run in runs
        for image in run.images
        if (run.run_id, image.sample_id) in included_ids
        and image.cilium_length_bounds is not None
        and image.cilium_length_bounds_objects_edited_by_hand
    )
    for run in runs:
        name = (run_names or {}).get(run.run_id, run.display_name)
        spans = {
            _span_phrase(image.cilium_length_bounds): image.cilium_length_bounds
            for image in run.images
            if (run.run_id, image.sample_id) in included_ids
            and image.cilium_length_bounds is not None
        }
        for phrase in sorted(spans, key=lambda key: (spans[key].minimum_length_um,
                                                     spans[key].maximum_length_um)):
            names_by_span.setdefault(phrase, []).append(name)
    if len(names_by_span) < 2:
        return None
    parts = [f"{span} in {some_names(names, shown=DESIGN_NAMES_SHOWN)}" for span, names in names_by_span.items()]
    edited = ""
    if edited_images:
        edited = (
            f"; cilia in {edited_images} {_image_word(edited_images)} were edited by hand "
            "after the length bound"
        )
    return f"Cilia were kept within a length of {some_names(parts, shown=DESIGN_NAMES_SHOWN, separator=', and ')}{edited}."


__all__ = [
    "Severity",
    "ValidationMessage",
    "ValidationReport",
    "cilium_length_span_difference",
    "validate_project",
]

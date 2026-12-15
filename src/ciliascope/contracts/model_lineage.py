"""What a trained model started from, what it saw, and how it was checked.

A model profile carries this record so a lab can tell two models apart and so a
held-out comparison can exclude images the starting model already trained on.
Images are named by the digests of the channel planes the model consumed
(``ciliascope.data.pixel_identity``), not by package fingerprints, which change
whenever an image is re-annotated.

Every field is complete or absent: an unknown seed is ``None``, never a
placeholder, and a model trained without a held-out check says so rather than
carrying an empty evaluation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ciliascope.contracts.code_provenance import CodeProvenance

from .validators import require_exact_keys, require_mapping, require_sha256, require_text

EVALUATION_MODES = frozenset({"held_out", "train_on_all"})
# What a held-out comparison concluded; how each is read from the paired
# interval is set out in ciliascope.training.evaluation.comparison.
HELD_OUT_VERDICTS = (
    "better",
    "worse",
    "no clear difference",
    "not enough held-out images to tell",
    "no starting model",
)
HELD_OUT_STATUSES = frozenset({"compared", "incomplete"})
LINEAGE_ROLES = frozenset({"nucleus", "cilium"})
# The training seed reaches the interpreter as PYTHONHASHSEED, whose range this is.
MAX_SEED = 4_294_967_295

_REQUIRED_KEYS = frozenset(
    {
        "trainer",
        "epochs",
        "markers_by_role",
        "training_plane_sha256s",
        "selection_plane_sha256s",
        "evaluation_mode",
        "held_out_plane_sha256s",
    }
)
_OPTIONAL_KEYS = frozenset(
    {
        "seed",
        "plans_identifier",
        "base_profile_id",
        "base_weights_sha256",
        "evaluation_grouping",
        "held_out_comparison",
        "code",
    }
)
_SUMMARY_KEYS = frozenset({"status", "iou_threshold", "images_excluded_seen_by_base"})
_SUMMARY_OPTIONAL_KEYS = frozenset(
    {
        "detail",
        "verdict",
        "images_scored",
        "annotated",
        "new_matched",
        "new_false_positives",
        "base_matched",
        "base_false_positives",
        "f1_difference",
        "f1_difference_interval",
    }
)
_SUMMARY_COUNTS = ("images_scored", "annotated", "new_matched", "new_false_positives")
_SUMMARY_BASE_COUNTS = ("base_matched", "base_false_positives")


def _digests(values: object, field_name: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        raise TypeError(f"{field_name} must be a list of SHA-256 digests")
    digests = tuple(require_sha256(value, field_name) for value in values)
    if digests != tuple(sorted(set(digests))):
        raise ValueError(f"{field_name} must be sorted and unique")
    return digests


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


@dataclass(frozen=True)
class HeldOutSummary:
    """How the trained model and its starting model scored on the held-out images.

    A ``compared`` summary carries the counts over every scored image (objects
    matched one-to-one at ``iou_threshold``), the mean per-image F1 difference
    (trained minus starting model) with its 95% interval when one formed, and
    the verdict. An ``incomplete`` summary says why the comparison did not
    finish and carries no numbers. Held-out images the starting model trained
    on are left out of both models' scores and counted here.
    """

    status: str
    iou_threshold: float
    images_excluded_seen_by_base: int
    detail: str | None = None
    verdict: str | None = None
    images_scored: int | None = None
    annotated: int | None = None
    new_matched: int | None = None
    new_false_positives: int | None = None
    base_matched: int | None = None
    base_false_positives: int | None = None
    f1_difference: float | None = None
    f1_difference_interval: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.status not in HELD_OUT_STATUSES:
            raise ValueError(f"status must be one of {sorted(HELD_OUT_STATUSES)}, got {self.status!r}")
        _count(self.images_excluded_seen_by_base, "images_excluded_seen_by_base")
        if not 0.0 < float(self.iou_threshold) <= 1.0:
            raise ValueError(f"iou_threshold must lie in (0, 1], got {self.iou_threshold!r}")
        if self.status == "incomplete":
            require_text(self.detail, "detail")
            filled = [name for name in (*_SUMMARY_COUNTS, *_SUMMARY_BASE_COUNTS, "verdict", "f1_difference",
                                        "f1_difference_interval") if getattr(self, name) is not None]
            if filled:
                raise ValueError(f"an incomplete comparison carries no results, got {filled}")
            return
        if self.detail is not None:
            raise ValueError("a completed comparison carries no detail")
        if self.verdict not in HELD_OUT_VERDICTS:
            raise ValueError(f"verdict must be one of {list(HELD_OUT_VERDICTS)}, got {self.verdict!r}")
        for name in _SUMMARY_COUNTS:
            _count(getattr(self, name), name)
        has_base = self.verdict != "no starting model"
        for name in _SUMMARY_BASE_COUNTS:
            if has_base:
                _count(getattr(self, name), name)
            elif getattr(self, name) is not None:
                raise ValueError(f"a model with no starting model has no {name}")
        if self.f1_difference_interval is not None:
            low, high = (float(value) for value in self.f1_difference_interval)
            if not low <= high:
                raise ValueError("f1_difference_interval must run from low to high")
            if self.f1_difference is None:
                raise ValueError("an interval needs the difference it surrounds")
            object.__setattr__(self, "f1_difference_interval", (low, high))
        if self.verdict in ("better", "worse", "no clear difference") and self.f1_difference_interval is None:
            raise ValueError(f"the verdict {self.verdict!r} is read from an interval, and none is recorded")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        for name in ("status", "iou_threshold", "images_excluded_seen_by_base", "detail", "verdict",
                     *_SUMMARY_COUNTS, *_SUMMARY_BASE_COUNTS, "f1_difference"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = value
        if self.f1_difference_interval is not None:
            payload["f1_difference_interval"] = list(self.f1_difference_interval)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> HeldOutSummary:
        mapping = dict(require_exact_keys(payload, _SUMMARY_KEYS, "held_out_comparison",
                                          optional=_SUMMARY_OPTIONAL_KEYS))
        interval = mapping.pop("f1_difference_interval", None)
        return cls(**mapping, f1_difference_interval=None if interval is None else tuple(interval))


@dataclass(frozen=True)
class TrainingLineage:
    """The starting point, data, schedule and evaluation of one trained model."""

    trainer: str
    epochs: int
    seed: int | None
    plans_identifier: str | None
    base_profile_id: str | None
    base_weights_sha256: str | None
    # Given as a mapping of role to markers; held as sorted (role, markers)
    # pairs so the record stays hashable like the profile entry that carries it.
    markers_by_role: tuple[tuple[str, tuple[str, ...]], ...]
    training_plane_sha256s: tuple[str, ...]
    selection_plane_sha256s: tuple[str, ...]
    evaluation_mode: str
    evaluation_grouping: str | None
    held_out_plane_sha256s: tuple[str, ...]
    code: CodeProvenance | None = field(default=None)
    held_out_comparison: HeldOutSummary | None = field(default=None)

    def __post_init__(self) -> None:
        require_text(self.trainer, "trainer")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError(f"epochs must be an integer of at least 1, got {self.epochs!r}")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= MAX_SEED
        ):
            raise ValueError(f"seed must be absent or an integer from 0 to {MAX_SEED}, got {self.seed!r}")
        if self.plans_identifier is not None:
            require_text(self.plans_identifier, "plans_identifier")
        if (self.base_profile_id is None) != (self.base_weights_sha256 is None):
            raise ValueError("lineage names base_profile_id and base_weights_sha256 together or neither")
        if self.base_profile_id is not None:
            require_text(self.base_profile_id, "base_profile_id")
            require_sha256(self.base_weights_sha256, "base_weights_sha256")

        markers = (
            dict(self.markers_by_role)
            if isinstance(self.markers_by_role, tuple)
            else require_mapping(self.markers_by_role, "markers_by_role")
        )
        if not markers or not set(markers) <= LINEAGE_ROLES:
            raise ValueError(
                f"markers_by_role must name one or more of {sorted(LINEAGE_ROLES)}, got {sorted(markers)}"
            )
        normalized: dict[str, tuple[str, ...]] = {}
        for role, values in markers.items():
            if isinstance(values, str) or not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"markers_by_role must name at least one marker per role; {role!r} has none")
            normalized[role] = tuple(sorted({require_text(value, f"markers_by_role.{role}") for value in values}))
        object.__setattr__(self, "markers_by_role", tuple(sorted(normalized.items())))

        training = _digests(self.training_plane_sha256s, "training_plane_sha256s")
        if not training:
            raise ValueError("training_plane_sha256s must name at least one trained image plane")
        selection = _digests(self.selection_plane_sha256s, "selection_plane_sha256s")
        held_out = _digests(self.held_out_plane_sha256s, "held_out_plane_sha256s")
        object.__setattr__(self, "training_plane_sha256s", training)
        object.__setattr__(self, "selection_plane_sha256s", selection)
        object.__setattr__(self, "held_out_plane_sha256s", held_out)

        if self.evaluation_mode not in EVALUATION_MODES:
            raise ValueError(
                f"evaluation_mode must be one of {sorted(EVALUATION_MODES)}, got {self.evaluation_mode!r}"
            )
        if self.evaluation_mode == "held_out":
            require_text(self.evaluation_grouping, "evaluation_grouping")
            if not held_out:
                raise ValueError("held_out lineage must name its held_out_plane_sha256s")
        elif self.evaluation_grouping is not None or held_out:
            raise ValueError("train_on_all lineage carries no evaluation_grouping or held_out_plane_sha256s")
        overlap = sorted(set(training) & set(held_out))
        if overlap:
            raise ValueError(f"image planes {overlap} are both trained on and held out")
        # Choosing a checkpoint on an image makes it no longer held out.
        overlap = sorted(set(selection) & set(held_out))
        if overlap:
            raise ValueError(f"image planes {overlap} both selected the checkpoint and are held out")
        if self.code is not None and not isinstance(self.code, CodeProvenance):
            raise TypeError("code must be a CodeProvenance or absent")
        if self.held_out_comparison is not None:
            if not isinstance(self.held_out_comparison, HeldOutSummary):
                raise TypeError("held_out_comparison must be a HeldOutSummary or absent")
            if self.evaluation_mode != "held_out":
                raise ValueError("a model trained on every image has no held-out comparison")

    def markers_for(self, role: str) -> tuple[str, ...]:
        """The markers seen in training for ``role``; empty when the model has no such input."""

        return dict(self.markers_by_role).get(role, ())

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "trainer": self.trainer,
            "epochs": self.epochs,
            "markers_by_role": {role: list(values) for role, values in self.markers_by_role},
            "training_plane_sha256s": list(self.training_plane_sha256s),
            "selection_plane_sha256s": list(self.selection_plane_sha256s),
            "evaluation_mode": self.evaluation_mode,
            "held_out_plane_sha256s": list(self.held_out_plane_sha256s),
        }
        for name in ("seed", "plans_identifier", "base_profile_id", "base_weights_sha256", "evaluation_grouping"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = value
        if self.code is not None:
            payload["code"] = self.code.to_dict()
        if self.held_out_comparison is not None:
            payload["held_out_comparison"] = self.held_out_comparison.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> TrainingLineage:
        mapping = require_exact_keys(payload, _REQUIRED_KEYS, "lineage", optional=_OPTIONAL_KEYS)
        code = mapping.get("code")
        comparison = mapping.get("held_out_comparison")
        return cls(
            trainer=mapping["trainer"],
            epochs=mapping["epochs"],
            seed=mapping.get("seed"),
            plans_identifier=mapping.get("plans_identifier"),
            base_profile_id=mapping.get("base_profile_id"),
            base_weights_sha256=mapping.get("base_weights_sha256"),
            markers_by_role=require_mapping(mapping["markers_by_role"], "markers_by_role"),
            training_plane_sha256s=mapping["training_plane_sha256s"],
            selection_plane_sha256s=mapping["selection_plane_sha256s"],
            evaluation_mode=mapping["evaluation_mode"],
            evaluation_grouping=mapping.get("evaluation_grouping"),
            held_out_plane_sha256s=mapping["held_out_plane_sha256s"],
            code=None if code is None else CodeProvenance.from_dict(dict(require_mapping(code, "code"))),
            held_out_comparison=(None if comparison is None
                                 else HeldOutSummary.from_dict(require_mapping(comparison, "held_out_comparison"))),
        )


def held_out_note(lineage: TrainingLineage | None) -> str | None:
    """What a trained model's held-out check found, as the model pickers state it; ``None`` when it records none."""

    if lineage is None:
        return None
    if lineage.evaluation_mode == "train_on_all":
        return "no held-out check, quality unknown"
    summary = lineage.held_out_comparison
    if summary is None:
        return None
    if summary.status == "incomplete":
        return "held-out check incomplete"
    if summary.verdict == "better":
        return "better than its starting model on held-out images"
    if summary.verdict == "worse":
        return "worse than its starting model on held-out images"
    if summary.verdict == "no clear difference":
        return "no clear difference from its starting model on held-out images"
    if summary.verdict == "no starting model":
        return f"found {summary.new_matched} of {summary.annotated} held-out objects"
    return "too few held-out images to compare with its starting model"


__all__ = [
    "EVALUATION_MODES",
    "HELD_OUT_VERDICTS",
    "HeldOutSummary",
    "LINEAGE_ROLES",
    "TrainingLineage",
    "held_out_note",
]

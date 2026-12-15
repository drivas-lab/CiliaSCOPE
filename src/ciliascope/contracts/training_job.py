"""One training run, described completely in one YAML document.

A ``TrainingJob`` is what the Train tab builds, what ``ciliascope train
write-job`` writes for this or another computer, and what ``ciliascope train
run`` reads: which kind of model, where it
starts, which training recipe it follows, which sample packages it
learns from and which channel plays each role in each of them, which images are
held out and how they were grouped, how long it trains, its seed, and the model
name it will be installed under.

Nothing here has a silent default. A fine-tune's peak learning rate and warmup
are stated in the job; a new cilium model trains on nnU-Net's own schedule,
named below. A seed left out is drawn when the run starts and written into the
run's copy of the job, so the run records the seed it used. A device left out is
the GPU of the computer that runs the job, found when the run starts and written
into the run's copy in the same way.

A job file moves between computers with its packages. Every path in it is
written relative to the job file's folder, packages beside or above that folder
included, and read against the folder the file is in, so a folder tree holding
the job and its packages can be copied anywhere. A path is written absolute only
when it has no relative form, as for a package on another Windows drive. The job
names no nnU-Net installation: a run uses the one installed beside the
interpreter that runs it, and records which.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from ciliascope.io.yaml_files import read_yaml_document, write_yaml

from .validators import require_exact_keys, require_mapping, require_sha256, require_text

CILIUM_NNUNET = "cilium-nnunet"
NUCLEUS_CPSAM = "nucleus-cpsam"
JOB_KINDS = (CILIUM_NNUNET, NUCLEUS_CPSAM)
ROLES_BY_KIND = {CILIUM_NNUNET: ("nucleus", "cilium"), NUCLEUS_CPSAM: ("nucleus",)}
HEAD_POLICIES = ("transfer", "reinitialize")
EVALUATION_MODES = ("held_out", "train_on_all")
# The recipes a job can follow. ``supervised`` trains one network on the
# packages' annotations, from scratch or from an installed model's weights.
# ``basal_body_student`` is the basal-body-marker distillation recipe under
# evaluation for the paper's cilium model (no paper model has been chosen): a
# three-channel teacher that reads the packages' basal-body marker plane is
# trained first, its logits are written for every training image, and a
# two-channel student, the model a lab would run, is trained against them and
# the annotations. It trains from scratch only: the teacher reads the marker
# plane at every forward, so it has no logits to give images without one, and a
# trained student is fine-tuned by the supervised recipe from its weights. A job
# that names no recipe is read as ``supervised``.
#
# A ``basal_body_student`` job may also train the student's matched control
# (``with_control``): the same two-channel network trained on the same images
# without the teacher's logits, the comparison that shows what distillation
# adds. It is scored beside the student on the job's held-out images, so it
# needs a held-out evaluation; the student is still the model installed.
SUPERVISED_RECIPE = "supervised"
BASAL_BODY_STUDENT_RECIPE = "basal_body_student"
TRAINING_RECIPES = (SUPERVISED_RECIPE, BASAL_BODY_STUDENT_RECIPE)
# A new nnU-Net model trains on nnU-Net's own schedule: PolyLRScheduler from
# nnUNetTrainer's initial_lr of 1e-2, with no warmup.
NNUNET_NEW_MODEL_PEAK_LR = 1e-2
NNUNET_NEW_MODEL_WARMUP_EPOCHS = 0
# A run trains on an NVIDIA GPU (CUDA) or an Apple GPU (MPS); CPU training is
# refused, since a 25-epoch nnU-Net run would take days on a CPU.
TRAINING_DEVICES = ("cuda", "mps")
# The training seed reaches the interpreter as PYTHONHASHSEED, whose range this is.
MAX_SEED = 4_294_967_295
# A trained model's profile id is its name in this namespace, so it can never
# take the id of a built-in or bundled model.
USER_PROFILE_PREFIX = "user-"

_TOP_KEYS = frozenset({"kind", "start", "packages", "evaluation", "epochs", "model_name", "output_dir"})
_OPTIONAL_TOP_KEYS = frozenset({"seed", "device", "max_hours", "recipe", "with_control"})


# Said of a run whose records name its images by sample id rather than by
# the key of their pixels. Such a run is
# not continued: its held-out images and exported cases cannot be matched
# to images named by key without reading every package again, and a run
# continued on a guessed match would train on inputs it never recorded.
RECORDED_BEFORE_IMAGE_KEYS = (
    "the run was recorded before images were identified by their pixels "
    "and must be started again"
)


class TrainingJobError(ValueError):
    """A training job that cannot be run as written."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise TrainingJobError(message)


def _integer(value: object, name: str) -> int:
    _check(isinstance(value, int) and not isinstance(value, bool), f"{name} must be an integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class FineTuneStart:
    """The installed model a fine-tune starts from, named by profile and weights digest."""

    base_profile_id: str
    base_weights_sha256: str
    heads: str | None = None
    peak_lr: float | None = None
    warmup_epochs: int | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "mode": "fine_tune",
            "base_profile_id": self.base_profile_id,
            "base_weights_sha256": self.base_weights_sha256,
        }
        for name in ("heads", "peak_lr", "warmup_epochs"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = value
        return payload


@dataclass(frozen=True)
class JobPackage:
    """One sample package the run learns from, bound to the bytes it had when the job was written."""

    path: Path
    payload_fingerprint: str
    channel_roles: tuple[tuple[str, str], ...]

    def role_marker(self, role: str) -> str:
        return dict(self.channel_roles)[role]


@dataclass(frozen=True)
class Evaluation:
    """Held-out images and how they were grouped, or training on everything.

    The held-out images are named by the keys of their images
    (:mod:`ciliascope.io.package.image_key`), not by sample id: packages
    from several labs may share a sample id while holding different images.
    """

    mode: str
    grouping_key: str | None = None
    held_out_image_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        if self.mode == "train_on_all":
            return {"mode": "train_on_all"}
        return {
            "mode": "held_out",
            "grouping_key": self.grouping_key,
            "held_out_image_keys": list(self.held_out_image_keys),
        }


@dataclass(frozen=True)
class TrainingJob:
    """One training run as a job file describes it (see the module docstring)."""

    kind: str
    start: FineTuneStart | None
    packages: tuple[JobPackage, ...]
    evaluation: Evaluation
    epochs: int
    seed: int | None
    # ``None``: the GPU of the computer that runs the job, resolved when the run starts.
    device: str | None
    model_name: str
    output_dir: Path
    max_hours: float | None = None
    recipe: str = SUPERVISED_RECIPE
    with_control: bool = False

    def __post_init__(self) -> None:
        _check(self.kind in JOB_KINDS, f"kind must be one of {list(JOB_KINDS)}, got {self.kind!r}")
        _check(self.recipe in TRAINING_RECIPES,
               f"recipe must be one of {list(TRAINING_RECIPES)}, got {self.recipe!r}")
        if self.recipe == BASAL_BODY_STUDENT_RECIPE:
            _check(self.kind == CILIUM_NNUNET,
                   f"the {BASAL_BODY_STUDENT_RECIPE} recipe trains a cilium model, not a {self.kind} model")
            _check(self.start is None,
                   f"the {BASAL_BODY_STUDENT_RECIPE} recipe trains its teacher and student from scratch; "
                   f"a trained student is fine-tuned from its weights as a {SUPERVISED_RECIPE} fine-tune")
        _check(isinstance(self.with_control, bool), f"with_control must be true or false, got {self.with_control!r}")
        if self.with_control:
            _check(self.recipe == BASAL_BODY_STUDENT_RECIPE,
                   f"with_control trains the {BASAL_BODY_STUDENT_RECIPE} recipe's matched control; the "
                   f"{self.recipe} recipe has none")
            _check(self.evaluation.mode == "held_out",
                   "with_control scores the matched control beside the student on the job's held-out images; "
                   "a train_on_all job holds none out")
        roles = ROLES_BY_KIND[self.kind]
        epochs = _integer(self.epochs, "epochs")
        _check(epochs >= 1, f"epochs must be at least 1, got {epochs}")
        if self.start is None:
            _check(self.kind == CILIUM_NNUNET,
                   "a nucleus model is fine-tuned from Cellpose-SAM, never trained from scratch")
        else:
            require_text(self.start.base_profile_id, "start.base_profile_id")
            require_sha256(self.start.base_weights_sha256, "start.base_weights_sha256")
            schedule = (self.start.heads, self.start.peak_lr, self.start.warmup_epochs)
            if self.kind == CILIUM_NNUNET:
                _check(None not in schedule,
                       "a cilium fine-tune states heads, peak_lr and warmup_epochs; none has a default")
                _check(self.start.heads in HEAD_POLICIES,
                       f"start.heads must be one of {list(HEAD_POLICIES)}, got {self.start.heads!r}")
                peak = self.start.peak_lr
                _check(isinstance(peak, (int, float)) and not isinstance(peak, bool)
                       and math.isfinite(peak) and peak > 0, f"start.peak_lr must be a positive number, got {peak!r}")
                warmup = _integer(self.start.warmup_epochs, "start.warmup_epochs")
                _check(warmup >= 0, "start.warmup_epochs must not be negative")
                _check(warmup < epochs,
                       f"warmup of {warmup} epochs must end before the last of {self.epochs} epochs")
            else:
                _check(schedule == (None, None, None),
                       "a nucleus fine-tune trains on the documented Cellpose-SAM recipe; "
                       "heads, peak_lr and warmup_epochs do not apply")
        if self.seed is not None:
            seed = _integer(self.seed, "seed")
            _check(0 <= seed <= MAX_SEED, f"seed must be from 0 to {MAX_SEED}, got {seed}")
        _check(self.device is None or self.device in TRAINING_DEVICES,
               f"training runs on a GPU ({', '.join(TRAINING_DEVICES)}); CPU training is refused; "
               f"got {self.device!r}")
        _check(len(self.packages) > 0, "a training job names at least one package")
        paths = [package.path for package in self.packages]
        _check(len(set(paths)) == len(paths), "a training job names each package once")
        for package in self.packages:
            require_sha256(package.payload_fingerprint, f"payload_fingerprint of {package.path}")
            named = {role for role, _ in package.channel_roles}
            _check(named == set(roles),
                   f"package {package.path} must name channel roles {list(roles)}, got {sorted(named)}")
            for role, marker in package.channel_roles:
                require_text(marker, f"channel_roles.{role} of {package.path}")
        _check(self.evaluation.mode in EVALUATION_MODES,
               f"evaluation.mode must be one of {list(EVALUATION_MODES)}, got {self.evaluation.mode!r}")
        if self.evaluation.mode == "held_out":
            _check(bool(self.evaluation.grouping_key), "a held-out evaluation names its grouping_key")
            _check(bool(self.evaluation.held_out_image_keys), "a held-out evaluation names its held-out images")
            keys = self.evaluation.held_out_image_keys
            _check(len(set(keys)) == len(keys), "held_out_image_keys must not repeat")
            for key in keys:
                require_sha256(key, "held_out_image_keys")
        else:
            _check(self.evaluation.grouping_key is None and not self.evaluation.held_out_image_keys,
                   "train_on_all carries no grouping_key or held_out_image_keys")
        if self.max_hours is not None:
            _check(isinstance(self.max_hours, (int, float)) and not isinstance(self.max_hours, bool)
                   and math.isfinite(self.max_hours) and self.max_hours > 0,
                   f"max_hours must be a positive number, got {self.max_hours!r}")
        require_text(self.model_name, "model_name")
        self.profile_id()

    def profile_id(self) -> str:
        """The installed profile id: the model name, slugged, in the user namespace."""

        slug = re.sub(r"[^a-z0-9]+", "-", self.model_name.lower()).strip("-")
        _check(bool(slug), f"model_name {self.model_name!r} has no letters or digits to name the model by")
        return USER_PROFILE_PREFIX + slug

    @property
    def target_role(self) -> str:
        return "cilium" if self.kind == CILIUM_NNUNET else "nucleus"

    def with_seed(self, seed: int) -> TrainingJob:
        return replace(self, seed=seed)

    def with_device(self, device: str | None) -> TrainingJob:
        return replace(self, device=device)

    def to_dict(self, *, relative_to: Path | None = None) -> dict[str, object]:
        # Both ends of a relative path are taken with their links resolved: a
        # package reached through a link (macOS /tmp, a linked home folder, a
        # Windows junction or mapped drive) and a job folder reached directly
        # would otherwise be related through the link's target, and the written
        # path would climb out of the folder tree that moves with the job.
        base = None if relative_to is None else Path(relative_to).resolve()

        def path_text(path: Path) -> str:
            if base is None:
                return Path(path).as_posix()
            resolved = Path(path).resolve()
            try:
                return Path(os.path.relpath(resolved, base)).as_posix()
            except ValueError:  # no relative path between two Windows drives
                return resolved.as_posix()

        payload: dict[str, object] = {
            "kind": self.kind,
            "recipe": self.recipe,
            "start": {"mode": "new"} if self.start is None else self.start.to_dict(),
            "packages": [
                {
                    "path": path_text(package.path),
                    "payload_fingerprint": package.payload_fingerprint,
                    "channel_roles": dict(package.channel_roles),
                }
                for package in self.packages
            ],
            "evaluation": self.evaluation.to_dict(),
            "epochs": self.epochs,
            "model_name": self.model_name,
            "output_dir": path_text(self.output_dir),
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.device is not None:
            payload["device"] = self.device
        if self.max_hours is not None:
            payload["max_hours"] = self.max_hours
        if self.recipe == BASAL_BODY_STUDENT_RECIPE:
            payload["with_control"] = self.with_control
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object], *, base_dir: Path) -> TrainingJob:
        """Read a job; relative package and output paths resolve against ``base_dir``, the job file's folder."""

        try:
            mapping = require_exact_keys(payload, _TOP_KEYS, "training job", optional=_OPTIONAL_TOP_KEYS)
            start = _start_from(mapping["start"])
            packages = tuple(_package_from(item, base_dir) for item in _list(mapping["packages"], "packages"))
            evaluation = _evaluation_from(mapping["evaluation"])
        except (TypeError, ValueError) as error:
            if isinstance(error, TrainingJobError):
                raise
            raise TrainingJobError(str(error)) from error
        output_dir = Path(str(mapping["output_dir"]))
        try:
            return cls(
                kind=mapping["kind"],
                start=start,
                packages=packages,
                evaluation=evaluation,
                epochs=mapping["epochs"],
                seed=mapping.get("seed"),
                device=mapping.get("device"),
                model_name=mapping["model_name"],
                output_dir=_resolved(output_dir, base_dir),
                max_hours=mapping.get("max_hours"),
                recipe=mapping.get("recipe", SUPERVISED_RECIPE),
                with_control=mapping.get("with_control", False),
            )
        except TypeError as error:
            raise TrainingJobError(str(error)) from error

    @classmethod
    def read_yaml(cls, path: str | Path) -> TrainingJob:
        path = Path(path)
        payload = read_yaml_document(path)
        if not isinstance(payload, Mapping):
            raise TrainingJobError(f"{path} must hold one YAML mapping describing the training job")
        return cls.from_dict(payload, base_dir=path.parent.resolve())

    def write_yaml(self, path: str | Path) -> None:
        path = Path(path)
        write_yaml(path, self.to_dict(relative_to=path.parent.resolve()))


def _resolved(path: Path, base_dir: Path) -> Path:
    """``path`` read against ``base_dir``; a relative path's leading ``..`` steps are taken up from it.

    ``base_dir`` is the job file's folder with its links resolved, so stepping up
    from it by name reaches the folder the file system would.
    """

    return path if path.is_absolute() else Path(os.path.normpath(base_dir / path))


def _list(value: object, name: str) -> list:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TrainingJobError(f"{name} must be a list")
    return list(value)


def _start_from(value: object) -> FineTuneStart | None:
    mapping = require_mapping(value, "start")
    mode = mapping.get("mode")
    if mode == "new":
        require_exact_keys(mapping, frozenset({"mode"}), "start")
        return None
    if mode != "fine_tune":
        raise TrainingJobError(f"start.mode must be 'new' or 'fine_tune', got {mode!r}")
    require_exact_keys(mapping, frozenset({"mode", "base_profile_id", "base_weights_sha256"}), "start",
                       optional=frozenset({"heads", "peak_lr", "warmup_epochs"}))
    return FineTuneStart(
        base_profile_id=mapping["base_profile_id"],
        base_weights_sha256=mapping["base_weights_sha256"],
        heads=mapping.get("heads"),
        peak_lr=mapping.get("peak_lr"),
        warmup_epochs=mapping.get("warmup_epochs"),
    )


def _package_from(value: object, base_dir: Path) -> JobPackage:
    mapping = require_exact_keys(value, frozenset({"path", "payload_fingerprint", "channel_roles"}), "package")
    path = Path(require_text(mapping["path"], "package path"))
    roles = require_mapping(mapping["channel_roles"], "channel_roles")
    return JobPackage(
        path=_resolved(path, base_dir),
        payload_fingerprint=mapping["payload_fingerprint"],
        channel_roles=tuple(sorted((str(role), marker) for role, marker in roles.items())),
    )


def _evaluation_from(value: object) -> Evaluation:
    mapping = require_mapping(value, "evaluation")
    mode = mapping.get("mode")
    if mode == "train_on_all":
        require_exact_keys(mapping, frozenset({"mode"}), "evaluation")
        return Evaluation(mode="train_on_all")
    if "held_out_sample_ids" in mapping:
        raise TrainingJobError(RECORDED_BEFORE_IMAGE_KEYS)
    require_exact_keys(mapping, frozenset({"mode", "grouping_key", "held_out_image_keys"}), "evaluation")
    return Evaluation(
        mode=str(mode),
        grouping_key=mapping["grouping_key"],
        held_out_image_keys=tuple(str(item) for item in _list(mapping["held_out_image_keys"],
                                                              "held_out_image_keys")),
    )


__all__ = [
    "CILIUM_NNUNET",
    "EVALUATION_MODES",
    "Evaluation",
    "FineTuneStart",
    "HEAD_POLICIES",
    "JOB_KINDS",
    "JobPackage",
    "NNUNET_NEW_MODEL_PEAK_LR",
    "NNUNET_NEW_MODEL_WARMUP_EPOCHS",
    "NUCLEUS_CPSAM",
    "RECORDED_BEFORE_IMAGE_KEYS",
    "BASAL_BODY_STUDENT_RECIPE",
    "ROLES_BY_KIND",
    "SUPERVISED_RECIPE",
    "TRAINING_RECIPES",
    "TrainingJob",
    "TrainingJobError",
    "USER_PROFILE_PREFIX",
]

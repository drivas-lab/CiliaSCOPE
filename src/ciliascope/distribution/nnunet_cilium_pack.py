"""Assemble a discoverable model pack from a trained nnU-Net cilium run.

A trained nnU-Net v2 run leaves an ``nnUNet_results`` tree
(``<dataset>/<trainer>__<plans>__<config>/`` holding ``dataset.json``,
``plans.json``, and ``fold_<n>/<checkpoint>.pth``). :func:`build_nnunet_cilium_pack`
turns one such trained fold into the ``nnunet_cilium_artifact`` pack format the
Run picker reads and a release carries in its ``models/`` folder: a
``profile.yaml`` role entry, a portable ``model_manifest.yaml`` identity, and
the minimal results subtree the runner needs. The assembled pack is validated
before it is returned, so a malformed source raises here rather than at
discovery time.

A fold returned from a training run elsewhere may carry only its checkpoint.
nnU-Net stores the plans and the dataset description it trained with inside
the checkpoint (``init_args``), so with ``descriptors_from_checkpoint`` the
pack's ``plans.json`` and ``dataset.json`` are written from those, exactly the
values the network was built from.

A network trained with auxiliary heads declares which of them training
supervised and the base target its base head learned; the checkpoint itself
cannot say, because every head is built and saved whether or not it was
trained. The run that trained it can: :func:`auxiliary_heads_from_training_record`
reads the head selection the trainer was given from the record the run wrote
beside the checkpoint, and ``training_record`` makes the pack take its
``auxiliary_heads`` from there.

The record names the checkpoint it describes by digest. A fold returned
without its optimizer momentum has other bytes than the checkpoint as trained;
it is taken for the recorded one only when the return's part manifest lists
it, at its path under the returned run root, as the copy of the recorded
checkpoint (:func:`~ciliascope.training.nnunet.returned_checkpoint.attest_checkpoint`),
and the manifest's ``checkpoint_attestation`` records which basis held.

A network that takes a derived input plane (the nucleus-distance prior) names
it ``noNorm`` in ``dataset.json``; the ``derived_channels.yaml`` training
copied beside that file says which plane each such channel is. The pack
carries the same list as the manifest's ``derived_channels`` and writes the
record beside the packed ``dataset.json``. A results folder
whose ``dataset.json`` declares a ``noNorm`` channel and holds no such record
is refused, since the pack could not say what to feed that channel.

Every pack's checkpoint is checked against the network its plans build, the
way nnU-Net's predictor rebuilds it: a tensor the network does not build, one
it builds that the checkpoint lacks, or a shape that differs is refused here
rather than on a user's first run. A checkpoint saved by an earlier version of
the multi-head network carries heads the current network no longer builds;
when the run's record shows those heads were never supervised,
``remove_unsupervised_heads`` packs a derived checkpoint without them and
records the derivation in the manifest's ``derived_from``.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from ciliascope.hashing import sha256_of_file
from ciliascope.io.atomic import atomic_write_text
from ciliascope.contracts.model_lineage import TrainingLineage
from ciliascope.contracts.model_profiles import (
    MODEL_PROFILE_FILENAME,
    NNUNET_CILIUM_ARTIFACT_FORMAT,
    ModelProfileEntry,
)
from ciliascope.contracts.auxiliary_head_selection import (
    AUX_HEAD_SELECTION_ENV,
    AUX_TRAINER_BASE_TARGET_REPRESENTATION,
    SELECTION_SUPERVISED_HEADS,
)
from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
    AUXILIARY_HEAD_BASE,
    MODEL_MANIFEST_FILENAME,
    NNUNET_RESULTS_DIRNAME,
    AttestedCheckpoint,
    AuxiliaryHeads,
    DerivedCheckpoint,
    EnsembleCheckpoint,
    NnUnetCiliumArtifactError,
    NucleusPriorSpec,
    validate_nnunet_cilium_artifact,
)
from ciliascope.io.formats.nnunet_derived_channels import (
    DERIVED_CHANNELS_RECORD_NAME,
    DerivedChannel,
    derived_channels_beside,
    write_derived_channels_record,
)
from ciliascope.io.formats.nnunet_json import dump_nnunet_dataset_json
from ciliascope.io.yaml_files import read_yaml_document
from ciliascope.training.nnunet.returned_checkpoint import (
    attest_checkpoint,
    returned_run_root,
)

_MODEL_FAMILY = "nnU-Net v2"
_DEFAULT_CHECKPOINT_NAME = "checkpoint_final.pth"


class NnUnetCiliumPackBuildError(ValueError):
    """A trained nnU-Net cilium run could not be assembled into a pack."""


@dataclass(frozen=True)
class EnsembleCheckpointInput:
    """One additional ensemble checkpoint to bundle inside a multi-seed/multi-fold pack."""

    path: Path
    filename: str | None = None
    seed: int | None = None
    source_checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class NnUnetCiliumPack:
    """A built, validated nnU-Net cilium model pack."""

    pack_dir: Path
    entry: ModelProfileEntry
    checkpoint_sha256: str


def _parse_model_folder(model_folder: Path) -> tuple[str, str, str, str]:
    """Return (dataset_id, trainer, plans, configuration) from a results folder.

    nnU-Net names the folder ``<trainer>__<plans>__<config>`` inside a
    ``<dataset_id>`` directory, so the identity is recovered from the path the
    trainer wrote rather than asked for again and risked disagreeing.
    """

    folder_name = model_folder.name
    parts = folder_name.split("__")
    if len(parts) != 3 or not all(parts):
        raise NnUnetCiliumPackBuildError(
            "nnU-Net results folder must be named "
            f"'<trainer>__<plans>__<config>', got {folder_name!r}"
        )
    dataset_id = model_folder.parent.name
    if not dataset_id:
        raise NnUnetCiliumPackBuildError(
            f"cannot resolve dataset id from {model_folder}"
        )
    trainer, plans, configuration = parts
    return dataset_id, trainer, plans, configuration


def _attest_recorded_checkpoint(
    record: Mapping[str, object], checkpoint_path: Path
) -> AttestedCheckpoint:
    """Take ``checkpoint_path`` for the checkpoint ``record`` names by digest, or refuse it.

    The file is the recorded checkpoint on its own digest, or, when it sits
    in a returned run root, on a return part manifest there that lists it as
    the copy without optimizer momentum of the recorded checkpoint.
    """

    recorded_sha256 = record.get("checkpoint_sha256")
    if recorded_sha256 is None:
        raise NnUnetCiliumPackBuildError(
            "the training record names no checkpoint_sha256, so it cannot be tied "
            "to the checkpoint being packed"
        )
    try:
        attestation = attest_checkpoint(
            checkpoint_path,
            recorded_sha256=str(recorded_sha256),
            run_root=returned_run_root(checkpoint_path),
        )
    except ValueError as err:
        raise NnUnetCiliumPackBuildError(
            f"the training record describes checkpoint {recorded_sha256}, not the "
            f"packed checkpoint: {err}"
        ) from err
    return_manifest = None
    if attestation.return_manifest is not None and attestation.run_root is not None:
        return_manifest = (
            attestation.return_manifest.resolve()
            .relative_to(attestation.run_root.resolve())
            .as_posix()
        )
    try:
        return AttestedCheckpoint.from_mapping(
            {
                "basis": attestation.basis,
                "checkpoint_sha256": attestation.file_sha256,
                "recorded_checkpoint_sha256": attestation.recorded_sha256,
                **(
                    {}
                    if return_manifest is None
                    else {
                        "return_manifest": return_manifest,
                        "return_manifest_sha256": attestation.return_manifest_sha256,
                    }
                ),
            }
        )
    except NnUnetCiliumArtifactError as err:
        raise NnUnetCiliumPackBuildError(str(err)) from err


def nnunet_descriptors_from_checkpoint(checkpoint_path: str | Path) -> tuple[dict, dict]:
    """The ``(plans, dataset_json)`` a trained nnU-Net checkpoint was built from.

    nnU-Net saves its trainer's constructor arguments in every checkpoint
    (``init_args``), and those include the full plans and dataset description;
    a checkpoint without them is refused rather than paired with descriptors
    from somewhere else.
    """

    checkpoint_path = Path(checkpoint_path)
    return _descriptors_from_loaded_checkpoint(_load_checkpoint(checkpoint_path), checkpoint_path)


def auxiliary_heads_from_training_record(
    record: Mapping[str, object],
    *,
    trainer_name: str,
    checkpoint_sha256: str,
) -> AuxiliaryHeads | None:
    """The auxiliary heads a trained fold's own run record says training supervised.

    ``record`` is what the run wrote beside its checkpoint: the training
    runner's ``nnunet_runtime_metadata.yaml``, whose ``environment`` holds the
    trainer environment the nnU-Net subprocess received, or a decision-run
    fold's ``model_manifest.yaml``, which carries the arm's
    ``trainer_objective_env``. Where a record holds both, they must agree. The
    record must name ``checkpoint_sha256`` (the digest of the packed
    checkpoint as trained, which a returned copy is attested against) and the
    trainer that wrote the results folder, or it describes another run and is
    refused.

    A record whose trainer environment has no head selection describes a
    network trained without auxiliary heads, and ``None`` is returned. A
    selection is read through the trainers' own table of which heads it puts a
    loss on; the base head, when supervised, learned the attested endpoint-side
    target.
    """

    recorded_sha256 = record.get("checkpoint_sha256")
    if recorded_sha256 is None:
        raise NnUnetCiliumPackBuildError(
            "the training record names no checkpoint_sha256, so it cannot be tied "
            "to the checkpoint being packed"
        )
    if str(recorded_sha256) != checkpoint_sha256:
        raise NnUnetCiliumPackBuildError(
            f"the training record describes checkpoint {recorded_sha256}, not the "
            f"packed checkpoint {checkpoint_sha256}"
        )
    recorded_trainer = record.get("trainer_name")
    if recorded_trainer is None or str(recorded_trainer) != trainer_name:
        raise NnUnetCiliumPackBuildError(
            f"the training record names trainer {recorded_trainer!r}, not "
            f"{trainer_name!r}, the trainer that wrote the results folder"
        )

    environments = []
    environment = record.get("environment")
    if environment is not None:
        if not isinstance(environment, Mapping):
            raise NnUnetCiliumPackBuildError("the training record's environment must be a mapping")
        if "trainer_objective_env" in environment:
            environments.append(environment["trainer_objective_env"])
    if "trainer_objective_env" in record:
        environments.append(record["trainer_objective_env"])
    selections = set()
    for objective_env in environments:
        if objective_env is None:
            selections.add(None)
            continue
        if not isinstance(objective_env, Mapping):
            raise NnUnetCiliumPackBuildError(
                "the training record's trainer_objective_env must be a mapping"
            )
        selection = objective_env.get(AUX_HEAD_SELECTION_ENV)
        selections.add(None if selection is None else str(selection))
    if len(selections) > 1:
        raise NnUnetCiliumPackBuildError(
            f"the training record gives conflicting {AUX_HEAD_SELECTION_ENV} values "
            f"{sorted(selections, key=str)}"
        )
    selection = next(iter(selections), None)
    if selection is None:
        return None
    supervised = SELECTION_SUPERVISED_HEADS.get(selection)
    if supervised is None:
        raise NnUnetCiliumPackBuildError(
            f"the training record's {AUX_HEAD_SELECTION_ENV}={selection!r} is not a "
            f"known head selection; known: {sorted(SELECTION_SUPERVISED_HEADS)}"
        )
    payload: dict[str, object] = {"supervised": sorted(supervised)}
    if AUXILIARY_HEAD_BASE in supervised:
        payload["base_target_representation"] = AUX_TRAINER_BASE_TARGET_REPRESENTATION
    return AuxiliaryHeads.from_mapping(payload)


#: The module of each auxiliary head training can supervise, by the head name
#: the run record and the manifest use.
_HEAD_MODULES = {AUXILIARY_HEAD_BASE: "base_head", "nucleus_distance": "distance_head"}


def _load_checkpoint(checkpoint_path: Path) -> dict:
    """The checkpoint as the weights-only unpickler reads it, so a pickled call is refused unrun."""

    from ciliascope.training.nnunet.checkpoint_reading import (
        UntrustedCheckpointRefused,
        load_checkpoint_weights_only,
    )

    try:
        return load_checkpoint_weights_only(checkpoint_path, mmap=False)
    except UntrustedCheckpointRefused as error:
        raise NnUnetCiliumPackBuildError(str(error)) from error


def _descriptors_from_loaded_checkpoint(checkpoint: Mapping, checkpoint_path: Path) -> tuple[dict, dict]:
    init_args = checkpoint.get("init_args")
    if not isinstance(init_args, dict):
        raise NnUnetCiliumPackBuildError(
            f"{checkpoint_path} records no trainer init_args, so the plans and "
            "dataset description it trained with are unknown"
        )
    plans = init_args.get("plans")
    dataset_json = init_args.get("dataset_json")
    if not isinstance(plans, dict) or not isinstance(dataset_json, dict):
        raise NnUnetCiliumPackBuildError(
            f"{checkpoint_path} init_args carry no plans or dataset_json mapping"
        )
    return plans, dataset_json


def _without_unsupervised_heads(
    checkpoint: dict,
    modules: Sequence[str],
    *,
    supervised: frozenset[str],
    source_checkpoint_sha256: str,
) -> tuple[dict, DerivedCheckpoint]:
    """The checkpoint with the named head modules' weights left out, and its record.

    A module whose head the run supervised is refused, and so is one the
    checkpoint carries no weights for. Nothing else in the checkpoint changes.
    """

    supervised_modules = {_HEAD_MODULES[head] for head in supervised if head in _HEAD_MODULES}
    refused = sorted(set(modules) & supervised_modules)
    if refused:
        raise NnUnetCiliumPackBuildError(
            f"the run supervised the heads of {refused}; a trained head is never "
            "removed from a checkpoint"
        )
    weights = checkpoint["network_weights"]
    removed: list[str] = []
    for module in modules:
        names = [name for name in weights if name.startswith(f"{module}.")]
        if not names:
            raise NnUnetCiliumPackBuildError(
                f"the checkpoint carries no weights for {module!r} to remove"
            )
        removed.extend(names)
    kept = type(weights)((name, tensor) for name, tensor in weights.items() if name not in removed)
    derived = dict(checkpoint)
    derived["network_weights"] = kept
    trained = ", ".join(sorted(supervised)) or "no auxiliary"
    reason = (
        f"Training supervised only the {trained} head; the removed weights belong "
        f"to {', '.join(sorted(modules))}, which received no loss in this run and "
        "which the network serving the model no longer builds. Segmentation and "
        "the supervised heads read none of them, so their outputs are unchanged."
    )
    try:
        record = DerivedCheckpoint.from_mapping(
            {
                "source_checkpoint_sha256": source_checkpoint_sha256,
                "removed_tensors": removed,
                "reason": reason,
            }
        )
    except NnUnetCiliumArtifactError as err:
        raise NnUnetCiliumPackBuildError(str(err)) from err
    return derived, record


def _require_checkpoint_loads_into_network(
    checkpoint: Mapping,
    *,
    plans: Mapping,
    dataset_json: Mapping,
    trainer: str,
    configuration: str,
    checkpoint_path: Path,
) -> None:
    """Refuse a checkpoint whose weights do not fit the network its plans build.

    The network is rebuilt as nnU-Net's predictor rebuilds it at inference:
    the trainer class named by the results folder, the plans' configuration,
    the dataset's input channels and labels, deep supervision off. Every
    tensor name and shape must match.
    """

    import inspect

    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    from ciliascope.training.nnunet.trainer_discovery import find_trainer_class

    try:
        trainer_class = find_trainer_class(trainer)
    except RuntimeError as error:
        raise NnUnetCiliumPackBuildError(
            f"trainer {trainer!r} is neither in the installed nnunetv2 nor among "
            "CiliaSCOPE's trainers, so the network the checkpoint belongs to cannot "
            "be rebuilt"
        ) from error
    plans_manager = PlansManager(dict(plans))
    configuration_manager = plans_manager.get_configuration(configuration)
    num_inputs = determine_num_input_channels(plans_manager, configuration_manager, dict(dataset_json))
    num_outputs = plans_manager.get_label_manager(dict(dataset_json)).num_segmentation_heads
    if "plans_manager" in inspect.signature(trainer_class.build_network_architecture).parameters:
        network = trainer_class.build_network_architecture(
            plans_manager, configuration_manager, num_inputs, num_outputs,
            enable_deep_supervision=False,
        )
    else:
        network = trainer_class.build_network_architecture(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_inputs,
            num_outputs,
            enable_deep_supervision=False,
        )
    expected = {name: tuple(tensor.shape) for name, tensor in network.state_dict().items()}
    saved = {name: tuple(tensor.shape) for name, tensor in checkpoint["network_weights"].items()}
    unexpected = sorted(set(saved) - set(expected))
    missing = sorted(set(expected) - set(saved))
    reshaped = sorted(
        f"{name} {saved[name]} != {expected[name]}"
        for name in set(saved) & set(expected)
        if saved[name] != expected[name]
    )
    if unexpected or missing or reshaped:
        parts = []
        if unexpected:
            parts.append(f"tensors the network does not build: {unexpected}")
        if missing:
            parts.append(f"tensors the network builds that the checkpoint lacks: {missing}")
        if reshaped:
            parts.append(f"tensors of another shape: {reshaped}")
        raise NnUnetCiliumPackBuildError(
            f"{checkpoint_path} does not load into the network {trainer} builds from "
            f"its plans; " + "; ".join(parts)
        )


def _read_dataset_json(model_folder: Path) -> dict:
    dataset_json_path = model_folder / "dataset.json"
    if not dataset_json_path.is_file():
        raise NnUnetCiliumPackBuildError(
            f"nnU-Net dataset.json not found: {dataset_json_path}"
        )
    payload = read_yaml_document(dataset_json_path)
    if not isinstance(payload, dict):
        raise NnUnetCiliumPackBuildError(
            f"nnU-Net dataset.json must be a mapping: {dataset_json_path}"
        )
    return payload


def _channel_order_from_dataset_json(dataset_json: Mapping) -> tuple[str, ...]:
    channel_names = dataset_json.get("channel_names")
    if not isinstance(channel_names, Mapping):
        raise NnUnetCiliumPackBuildError(
            "nnU-Net dataset.json must declare channel_names"
        )
    order = []
    for index in range(len(channel_names)):
        key = str(index)
        if key not in channel_names:
            raise NnUnetCiliumPackBuildError(
                "nnU-Net dataset.json channel_names must be indexed 0..n-1"
            )
        order.append(str(channel_names[key]))
    return tuple(order)


def _cilium_label_from_dataset_json(dataset_json: Mapping) -> int:
    labels = dataset_json.get("labels")
    if not isinstance(labels, Mapping):
        raise NnUnetCiliumPackBuildError(
            "nnU-Net dataset.json must declare a labels mapping"
        )
    value = labels.get("cilium")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise NnUnetCiliumPackBuildError(
            "nnU-Net cilium model must declare a positive integer 'cilium' label"
        )
    return int(value)


def _derived_channels_from_model_folder(
    model_folder: Path, channel_order: tuple[str, ...]
) -> tuple[DerivedChannel, ...]:
    """The derived-channel record training left in ``model_folder``, held to ``channel_order``.

    Refuses a folder whose channels include ``noNorm`` and that holds no
    record, and a record that is malformed or does not name exactly the
    ``noNorm`` channels.
    """

    try:
        return derived_channels_beside(model_folder / "dataset.json", channel_order)
    except ValueError as err:
        raise NnUnetCiliumPackBuildError(str(err)) from err


def build_nnunet_cilium_pack(
    *,
    model_folder: str | Path,
    out_dir: str | Path,
    profile_id: str,
    display_name: str,
    fold: str,
    nnunet_package_version: str,
    intended_use: str,
    training_domain: str,
    training_commit: str | None = None,
    held_out_evaluation: Mapping[str, object] | None = None,
    nucleus_role: str = "dapi",
    cilium_role: str = "arl13b",
    secondary_cilium_role: str | None = None,
    checkpoint_name: str = _DEFAULT_CHECKPOINT_NAME,
    role: str = "local_intermediate",
    model_status: str = "local_only",
    evaluation_records: Sequence[str] = (),
    aliases: Sequence[str] = (),
    lineage: TrainingLineage | None = None,
    descriptors_from_checkpoint: bool = False,
    training_record: str | Path | None = None,
    remove_unsupervised_heads: Sequence[str] = (),
    nucleus_prior: NucleusPriorSpec | Mapping[str, object] | None = None,
    extra_checkpoints: Sequence[EnsembleCheckpointInput] = (),
) -> NnUnetCiliumPack:
    """Assemble a discoverable nnU-Net cilium pack from a trained results folder.

    ``model_folder`` is the ``<dataset>/<trainer>__<plans>__<config>`` directory
    the trainer wrote. The pack that lands in ``out_dir`` carries only the files
    inference needs (``dataset.json``, ``plans.json``, and the one fold
    checkpoint), plus the role entry and portable identity manifest. ``fold`` may
    be ``"all"`` for a run that trained a fixed schedule on every case. The
    ``lineage``, when given, is written into the role entry.

    ``descriptors_from_checkpoint`` writes the pack's ``dataset.json`` and
    ``plans.json`` from the checkpoint's own ``init_args`` (for a results
    folder that holds only the fold checkpoint); without it both must sit in
    ``model_folder``. Either way, a network with a ``noNorm`` channel needs
    the ``derived_channels.yaml`` training wrote in ``model_folder``; the
    manifest's ``derived_channels`` is copied from it. ``training_record``
    names the record the run wrote beside the checkpoint, and the auxiliary heads the pack declares are read
    from it (:func:`auxiliary_heads_from_training_record`); there is no other
    way to declare one. The record names the checkpoint it describes by
    digest; the checkpoint packed must hash to it, or sit in a returned run
    root whose part manifest lists it as the momentum-free copy of that
    checkpoint, and the manifest's ``checkpoint_attestation`` records which.
    A checkpoint that carries a base head needs a record
    that names the run's head selection, so the head is neither declared
    without evidence it was trained nor dropped in silence; a plain
    segmentation network needs no record.

    ``remove_unsupervised_heads`` names network modules (``assign_head``,
    ``orphan_head``) whose weights the packed checkpoint leaves out. It needs
    ``training_record``, and a module whose head the record shows was
    supervised, or that the checkpoint does not carry, is refused. Every other
    tensor is kept as saved, and the manifest records the source checkpoint's
    digest and the tensors removed in ``derived_from``.
    """

    model_folder = Path(model_folder)
    if not model_folder.is_dir():
        raise NnUnetCiliumPackBuildError(
            f"nnU-Net results folder does not exist: {model_folder}"
        )
    dataset_id, trainer, plans, configuration = _parse_model_folder(model_folder)
    auxiliary_heads: AuxiliaryHeads | None = None

    checkpoint_path = model_folder / f"fold_{fold}" / checkpoint_name
    if not checkpoint_path.is_file():
        raise NnUnetCiliumPackBuildError(
            f"nnU-Net checkpoint not found: {checkpoint_path}"
        )

    # Hashed before anything is written, so a record that describes another
    # run is refused with no partial pack left behind.
    attestation: AttestedCheckpoint | None = None
    if training_record is not None:
        record = read_yaml_document(Path(training_record))
        if not isinstance(record, Mapping):
            raise NnUnetCiliumPackBuildError(
                f"training record must be a mapping: {training_record}"
            )
        attestation = _attest_recorded_checkpoint(record, checkpoint_path)
        checkpoint_sha256 = attestation.checkpoint_sha256
        auxiliary_heads = auxiliary_heads_from_training_record(
            record,
            trainer_name=trainer,
            checkpoint_sha256=attestation.recorded_checkpoint_sha256,
        )
    else:
        checkpoint_sha256 = sha256_of_file(checkpoint_path)
    if training_record is None and remove_unsupervised_heads:
        raise NnUnetCiliumPackBuildError(
            "removing heads from a checkpoint needs the run's training record, "
            "which shows whether training supervised them"
        )

    checkpoint = _load_checkpoint(checkpoint_path)
    if auxiliary_heads is None and any(
        str(name).startswith("base_head.") for name in checkpoint["network_weights"]
    ):
        raise NnUnetCiliumPackBuildError(
            f"{checkpoint_path} carries a base head, but "
            + (
                "no training record was given"
                if training_record is None
                else "its training record names no head selection"
            )
            + "; the record of the run that trained it says whether the head was "
            "trained, and without it the head is neither declared nor dropped"
        )
    if descriptors_from_checkpoint:
        plans_payload, dataset_json_payload = _descriptors_from_loaded_checkpoint(
            checkpoint, checkpoint_path
        )
    else:
        plans_path = model_folder / "plans.json"
        if not plans_path.is_file():
            raise NnUnetCiliumPackBuildError(f"nnU-Net plans.json not found: {plans_path}")
        # Read as nnU-Net's predictor reads them: strict JSON, where a YAML
        # reader would take an exponent such as 1e-05 for text.
        from batchgenerators.utilities.file_and_folder_operations import load_json

        _read_dataset_json(model_folder)
        dataset_json_payload = load_json(str(model_folder / "dataset.json"))
        plans_payload = load_json(str(plans_path))
        if not isinstance(plans_payload, dict):
            raise NnUnetCiliumPackBuildError(f"nnU-Net plans.json must be a mapping: {plans_path}")

    derived_channels = _derived_channels_from_model_folder(
        model_folder, _channel_order_from_dataset_json(dataset_json_payload)
    )

    derived_from = None
    if remove_unsupervised_heads:
        checkpoint, derived_from = _without_unsupervised_heads(
            checkpoint,
            remove_unsupervised_heads,
            supervised=frozenset() if auxiliary_heads is None else auxiliary_heads.supervised,
            source_checkpoint_sha256=checkpoint_sha256,
        )
    _require_checkpoint_loads_into_network(
        checkpoint,
        plans=plans_payload,
        dataset_json=dataset_json_payload,
        trainer=trainer,
        configuration=configuration,
        checkpoint_path=checkpoint_path,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_folder_rel = (
        Path(NNUNET_RESULTS_DIRNAME)
        / dataset_id
        / f"{trainer}__{plans}__{configuration}"
    )
    dst_folder = out_dir / model_folder_rel
    (dst_folder / f"fold_{fold}").mkdir(parents=True, exist_ok=True)
    if descriptors_from_checkpoint:
        dump_nnunet_dataset_json(dataset_json_payload, dst_folder / "dataset.json")
        dump_nnunet_dataset_json(plans_payload, dst_folder / "plans.json")
    else:
        shutil.copy2(model_folder / "dataset.json", dst_folder / "dataset.json")
        shutil.copy2(model_folder / "plans.json", dst_folder / "plans.json")
    if derived_channels:
        # The packed results folder carries the record beside its dataset.json,
        # as every trained model folder does, so anything that reads the pack
        # as an nnU-Net model folder finds the same identity the manifest names.
        write_derived_channels_record(dst_folder / DERIVED_CHANNELS_RECORD_NAME, derived_channels)
    dataset_json = _read_dataset_json(dst_folder)
    channel_order = _channel_order_from_dataset_json(dataset_json)
    cilium_label = _cilium_label_from_dataset_json(dataset_json)

    dataset_json_sha256 = sha256_of_file(dst_folder / "dataset.json")
    plans_sha256 = sha256_of_file(dst_folder / "plans.json")
    packed_checkpoint = dst_folder / f"fold_{fold}" / checkpoint_name
    if derived_from is None:
        shutil.copy2(checkpoint_path, packed_checkpoint)
    else:
        import torch

        torch.save(checkpoint, packed_checkpoint)
        checkpoint_sha256 = sha256_of_file(packed_checkpoint)

    prior_spec: NucleusPriorSpec | None = None
    if nucleus_prior is not None:
        prior_spec = (
            nucleus_prior
            if isinstance(nucleus_prior, NucleusPriorSpec)
            else NucleusPriorSpec.from_mapping(nucleus_prior)
        )

    packed_ensemble: list[EnsembleCheckpoint] = []
    used_member_names = {checkpoint_name}
    for idx, member_in in enumerate(extra_checkpoints, start=2):
        member_src = Path(member_in.path)
        if not member_src.is_file():
            raise NnUnetCiliumPackBuildError(
                f"extra ensemble checkpoint not found: {member_src}"
            )
        member_ckpt = _load_checkpoint(member_src)
        _require_checkpoint_loads_into_network(
            member_ckpt,
            plans=plans_payload,
            dataset_json=dataset_json_payload,
            trainer=trainer,
            configuration=configuration,
            checkpoint_path=member_src,
        )
        member_name = (
            member_in.filename
            if member_in.filename is not None
            else (
                f"checkpoint_seed{member_in.seed}.pth"
                if member_in.seed is not None
                else f"checkpoint_member{idx}.pth"
            )
        )
        if member_name in used_member_names:
            raise NnUnetCiliumPackBuildError(
                f"duplicate ensemble checkpoint filename in pack: {member_name!r}"
            )
        used_member_names.add(member_name)
        member_dst = dst_folder / f"fold_{fold}" / member_name
        shutil.copy2(member_src, member_dst)
        member_rel = (model_folder_rel / f"fold_{fold}" / member_name).as_posix()
        packed_ensemble.append(
            EnsembleCheckpoint(
                path=member_rel,
                sha256=sha256_of_file(member_dst),
                seed=member_in.seed,
                source_checkpoint_sha256=member_in.source_checkpoint_sha256,
            )
        )

    manifest_payload = {
        "dataset_id": dataset_id,
        "nnunet_configuration": configuration,
        "fold": str(fold),
        "trainer_name": trainer,
        "plans_identifier": plans,
        "checkpoint_name": checkpoint_name,
        "checkpoint_sha256": checkpoint_sha256,
        "dataset_json_sha256": dataset_json_sha256,
        "plans_sha256": plans_sha256,
        "nnunet_package_version": nnunet_package_version,
        "channel_order": list(channel_order),
        "nucleus_role": nucleus_role,
        "cilium_role": cilium_role,
        "cilium_label": cilium_label,
    }
    if secondary_cilium_role is not None:
        manifest_payload["secondary_cilium_role"] = secondary_cilium_role
    if training_commit is not None:
        manifest_payload["training_commit"] = training_commit
    if held_out_evaluation is not None:
        manifest_payload["held_out_evaluation"] = dict(held_out_evaluation)
    if auxiliary_heads is not None:
        manifest_payload["auxiliary_heads"] = auxiliary_heads.to_mapping()
    if derived_from is not None:
        manifest_payload["derived_from"] = derived_from.to_mapping()
    if attestation is not None:
        manifest_payload["checkpoint_attestation"] = attestation.to_mapping()
    if prior_spec is not None:
        manifest_payload["nucleus_prior"] = prior_spec.to_mapping()
    if packed_ensemble:
        manifest_payload["ensemble_checkpoints"] = [
            member.to_mapping() for member in packed_ensemble
        ]
    if derived_channels:
        manifest_payload["derived_channels"] = [
            channel.to_mapping() for channel in derived_channels
        ]
    atomic_write_text(
        out_dir / MODEL_MANIFEST_FILENAME,
        yaml.safe_dump(manifest_payload, sort_keys=True),
        encoding="utf-8",
    )

    entry = ModelProfileEntry(
        profile_id=profile_id,
        display_name=display_name,
        target_role="cilium",
        runner_id="nnunet-cilium",
        model_family=_MODEL_FAMILY,
        artifact_format=NNUNET_CILIUM_ARTIFACT_FORMAT,
        role=role,
        model_status=model_status,
        intended_use=intended_use,
        training_domain=training_domain,
        evaluation_records=tuple(evaluation_records),
        aliases=tuple(aliases),
        source_manifest_sha256=checkpoint_sha256,
        lineage=lineage,
    )
    atomic_write_text(
        out_dir / MODEL_PROFILE_FILENAME,
        yaml.safe_dump(entry.to_dict(), sort_keys=True),
        encoding="utf-8",
    )

    validate_nnunet_cilium_artifact(
        out_dir,
        verify_hashes=True,
        expected_checkpoint_sha256=checkpoint_sha256,
    )
    return NnUnetCiliumPack(
        pack_dir=out_dir,
        entry=entry,
        checkpoint_sha256=checkpoint_sha256,
    )


__all__ = [
    "EnsembleCheckpointInput",
    "NnUnetCiliumPack",
    "NnUnetCiliumPackBuildError",
    "auxiliary_heads_from_training_record",
    "build_nnunet_cilium_pack",
    "nnunet_descriptors_from_checkpoint",
]

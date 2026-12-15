"""CLI wrapper for installing a trained model as a discoverable profile.

The headless ``register_cellpose_nucleus_checkpoint`` core function installs
a fine-tuned Cellpose-SAM checkpoint into the model root so it becomes
selectable on the Predict surface. This module exposes that function as a
``ciliascope-register-model`` command verb so a checkpoint can be registered
without writing Python. The verb adds no numerical or scientific logic: it
parses arguments and forwards them to the core function.

A trained nnU-Net cilium pack already carries its ``profile.yaml`` and the
digests of its files; the ``register-cilium-artifact`` verb forwards such a
directory to the matching core registration function so the trained cilium
model can be selected from the same model store.

The ``pack-nnunet-cilium`` verb assembles one trained nnU-Net cilium fold
into a model pack under the model root, through
:func:`ciliascope.distribution.nnunet_cilium_pack.build_nnunet_cilium_pack`.
A fold that returned with only its checkpoint takes ``--descriptors-from-checkpoint``.
The checkpoint cannot say which of its auxiliary heads were trained, so
``--training-record`` names the record the run wrote beside it (the training
runner's runtime metadata or a decision-run fold's model manifest) and the
pack's auxiliary heads are read from there; a fold packed without one declares
no auxiliary head. The record names the checkpoint it describes by digest; a
fold returned without its optimizer momentum is packed only when the part
manifest of the returned run root it sits in lists it as the copy of that
checkpoint, and the pack's manifest records the basis.
``--remove-unsupervised-head`` packs a checkpoint without the weights of a
head the record shows was never supervised and the current network no longer
builds; every pack's checkpoint must load into the network its plans build.

The provenance-bearing descriptors a registered profile carries (intended
use and training domain) are required arguments rather than defaulted, so a
registered profile never claims an intended use or training domain it was not
told. The checkpoint carries no training lineage (commit, data manifest,
seeds), which the core function records as absent rather than fabricated.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

from ciliascope.inference.profiles.trained_model_registry import (
    register_cellpose_nucleus_checkpoint,
    register_cilium_artifact,
    user_model_root,
)
from ciliascope.cli._yaml_io import protect_output_streams


class RegistrationRefused(ValueError):
    """A pack, checkpoint or fold the command does not install, with the reason.

    The registration functions refuse what they cannot install (a pack in a
    format this version does not run, a pack whose files fail the format
    check, a missing manifest, a profile id already installed), and the pack
    builder what it cannot pack (a training record of another run, a fold
    whose descriptors are missing), with ``ValueError`` or ``OSError``; this
    carries that reason with the path the command was given.
    """


@contextmanager
def _refusal_naming(given: str, *, action: str = "register"):
    try:
        yield
    except (ValueError, OSError) as exc:
        raise RegistrationRefused(f"cannot {action} {given}: {exc}") from exc


def main(argv: list[str] | None = None):
    protect_output_streams()
    parser = argparse.ArgumentParser(prog="ciliascope-register-model")
    subparsers = parser.add_subparsers(dest="command", required=True)

    nucleus_parser = subparsers.add_parser(
        "register-nucleus-checkpoint",
        help="Install a fine-tuned Cellpose-SAM checkpoint as a nucleus profile.",
    )
    nucleus_parser.add_argument(
        "checkpoint_path",
        help="Path to the fine-tuned Cellpose-SAM checkpoint file.",
    )
    nucleus_parser.add_argument("--profile-id", required=True)
    nucleus_parser.add_argument("--display-name", required=True)
    nucleus_parser.add_argument(
        "--intended-use",
        required=True,
        help="What the profile is for (e.g. the imaging target and conditions).",
    )
    nucleus_parser.add_argument(
        "--training-domain",
        required=True,
        help="The data domain the checkpoint was fine-tuned on.",
    )
    nucleus_parser.add_argument(
        "--alias",
        action="append",
        default=[],
        dest="aliases",
        help="An additional selectable name for the profile; repeatable.",
    )
    nucleus_parser.add_argument(
        "--model-root",
        help="Model root to install into; defaults to the per-user model root.",
    )

    cilium_parser = subparsers.add_parser(
        "register-cilium-artifact",
        help="Install a trained nnU-Net cilium pack as a cilium profile.",
    )
    cilium_parser.add_argument(
        "artifact_dir",
        help=(
            "Path to the nnU-Net cilium pack directory, or to a file at its top "
            "level such as model_manifest.yaml."
        ),
    )
    cilium_parser.add_argument(
        "--model-root",
        help="Model root to install into; defaults to the per-user model root.",
    )

    pack_parser = subparsers.add_parser(
        "pack-nnunet-cilium",
        help="Assemble a trained nnU-Net cilium fold into a cilium model pack.",
    )
    pack_parser.add_argument(
        "model_folder",
        help=(
            "The nnU-Net results folder <dataset>/<trainer>__<plans>__<config> "
            "holding fold_<n>/<checkpoint>."
        ),
    )
    pack_parser.add_argument("--fold", required=True)
    pack_parser.add_argument("--checkpoint-name", default="checkpoint_final.pth")
    pack_parser.add_argument("--profile-id", required=True)
    pack_parser.add_argument("--display-name", required=True)
    pack_parser.add_argument("--intended-use", required=True)
    pack_parser.add_argument("--training-domain", required=True)
    pack_parser.add_argument(
        "--nnunet-package-version",
        required=True,
        help="The nnU-Net version the fold was trained with.",
    )
    pack_parser.add_argument("--training-commit")
    pack_parser.add_argument(
        "--descriptors-from-checkpoint",
        action="store_true",
        help="Write dataset.json and plans.json from the checkpoint's init_args.",
    )
    pack_parser.add_argument(
        "--training-record",
        help=(
            "The record the run wrote beside the checkpoint "
            "(nnunet_runtime_metadata.yaml or a decision-run fold's "
            "model_manifest.yaml); the auxiliary heads training supervised are "
            "read from it."
        ),
    )
    pack_parser.add_argument(
        "--remove-unsupervised-head",
        action="append",
        default=[],
        dest="remove_unsupervised_heads",
        help=(
            "A network module (assign_head, orphan_head) whose weights the packed "
            "checkpoint leaves out, allowed only when --training-record shows its "
            "head was never supervised; repeatable."
        ),
    )
    pack_parser.add_argument(
        "--held-out-evaluation",
        help="A YAML mapping of the fold's held-out scores, recorded in the manifest.",
    )
    pack_parser.add_argument(
        "--model-root",
        help="Model root to install into; defaults to the per-user model root.",
    )

    args = parser.parse_args(argv)

    if args.command == "register-nucleus-checkpoint":
        with _refusal_naming(args.checkpoint_path):
            entry = register_cellpose_nucleus_checkpoint(
                args.checkpoint_path,
                profile_id=args.profile_id,
                display_name=args.display_name,
                intended_use=args.intended_use,
                training_domain=args.training_domain,
                aliases=tuple(args.aliases),
                model_root=args.model_root,
            )
        install_root = (
            args.model_root if args.model_root is not None else str(user_model_root())
        )
        print(
            f"Registered {entry.target_role} profile {entry.profile_id!r} "
            f"({entry.display_name}) under {install_root}; "
            "it is now selectable for prediction."
        )
        return entry

    if args.command == "register-cilium-artifact":
        with _refusal_naming(args.artifact_dir):
            entry = register_cilium_artifact(
                args.artifact_dir,
                model_root=args.model_root,
            )
        install_root = (
            args.model_root if args.model_root is not None else str(user_model_root())
        )
        print(
            f"Registered {entry.target_role} profile {entry.profile_id!r} "
            f"({entry.display_name}) under {install_root}; "
            "it is now selectable for prediction."
        )
        return entry

    if args.command == "pack-nnunet-cilium":
        from ciliascope.distribution.nnunet_cilium_pack import (
            build_nnunet_cilium_pack,
        )
        from ciliascope.io.yaml_files import read_yaml

        with _refusal_naming(args.model_folder, action="pack"):
            held_out_evaluation = None
            if args.held_out_evaluation is not None:
                held_out_evaluation = read_yaml(args.held_out_evaluation)
                if not isinstance(held_out_evaluation, dict):
                    raise ValueError(
                        f"--held-out-evaluation {args.held_out_evaluation} must hold a mapping"
                    )
            install_root = (
                Path(args.model_root) if args.model_root is not None else user_model_root()
            )
            pack = build_nnunet_cilium_pack(
                model_folder=args.model_folder,
                out_dir=install_root / "cilium" / args.profile_id,
                profile_id=args.profile_id,
                display_name=args.display_name,
                fold=str(args.fold),
                checkpoint_name=args.checkpoint_name,
                nnunet_package_version=args.nnunet_package_version,
                intended_use=args.intended_use,
                training_domain=args.training_domain,
                training_commit=args.training_commit,
                held_out_evaluation=held_out_evaluation,
                descriptors_from_checkpoint=bool(args.descriptors_from_checkpoint),
                training_record=args.training_record,
                remove_unsupervised_heads=tuple(args.remove_unsupervised_heads),
            )
        print(
            f"Packed cilium profile {pack.entry.profile_id!r} "
            f"({pack.entry.display_name}) at {pack.pack_dir}; checkpoint "
            f"sha256 {pack.checkpoint_sha256}."
        )
        return pack.entry

    raise ValueError(f"unknown command: {args.command}")


def cli_main(argv: list[str] | None = None) -> int:
    """Run the command; what it refuses is reported on one line of stderr.

    The exit status of a refusal is 2, the status argparse gives the
    command's argument errors; nothing is installed.
    """

    try:
        main(argv)
    except RegistrationRefused as exc:
        print(f"ciliascope-register-model: {exc}", file=sys.stderr)
        return 2
    return 0


__all__ = ["RegistrationRefused", "main", "cli_main"]

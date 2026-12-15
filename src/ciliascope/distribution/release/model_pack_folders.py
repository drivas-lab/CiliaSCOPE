"""The model pack folders of a staged bundle, ``models/<role>/<pack>/``.

A bundle carries its model weights as one folder per pack, grouped by model
role. A pack folder is named by the first eight hexadecimal digits of the
SHA-256 of its profile id (:func:`model_pack_folder_name`): a name any reader
can recompute from the id the pack declares, and short, because a field
install unpacks an update several folders deep and Windows refuses a path
longer than 259 characters. The full profile id is in the pack's own
``profile.yaml`` and in the bundle's provenance record. Both the bundle contract and the bundle provenance read this layout. It
lives apart from the contract because the contract reads the supported nnU-Net
release from the training package, and the provenance module is imported by
the napari plugin, which must load without the training package.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from ciliascope.distribution.release.artifact_manifest import MODEL_PACK_ROLES

_MODEL_PACK_PROFILE = "profile.yaml"
_FOLDER_NAME_DIGITS = 8
_FOLDER_NAME = re.compile(rf"[0-9a-f]{{{_FOLDER_NAME_DIGITS}}}")


def model_pack_folder_name(profile_id: str) -> str:
    """The folder a bundle carries the pack of ``profile_id`` in.

    The first eight hexadecimal digits of the SHA-256 of the UTF-8 profile id.
    Two packs of one role whose ids share those digits cannot both be staged;
    the stage step refuses the pair by name.
    """

    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError(f"a model pack folder is named from a profile id, got {profile_id!r}")
    return hashlib.sha256(profile_id.encode("utf-8")).hexdigest()[:_FOLDER_NAME_DIGITS]


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _link_refusal(label: str) -> ValueError:
    return ValueError(
        f"{label} is a link; model packs must be real files and folders inside the bundle"
    )


def _refuse_links_within(pack: Path, label: str) -> None:
    for directory, folders, files in os.walk(pack, followlinks=False):
        for name in (*folders, *files):
            path = Path(directory) / name
            if _is_link(path):
                raise _link_refusal(f"{label}/{path.relative_to(pack).as_posix()}")


def model_pack_directories(root: Path) -> tuple[Path, ...]:
    """Return every model pack folder ``models/<role>/<pack>/`` of a staged bundle.

    Every role in the model-pack role set must have at least one pack. A pack
    folder is named as :func:`model_pack_folder_name` names one (eight
    lowercase hexadecimal digits) and holds a ``profile.yaml``. Anything else under ``models/``, a
    file beside the role or pack folders, an unknown role, or a link anywhere,
    is refused with the path named, because the bundle's provenance can only
    vouch for files it records inside pack folders.
    """

    models = Path(root) / "models"
    if _is_link(models):
        raise _link_refusal("models/")
    if not models.is_dir():
        raise ValueError(
            "bundle must carry its model weights as pack folders under models/<role>/<pack>/"
        )
    for entry in sorted(models.iterdir()):
        label = f"models/{entry.name}"
        if _is_link(entry):
            raise _link_refusal(label)
        if not entry.is_dir() or entry.name not in MODEL_PACK_ROLES:
            raise ValueError(
                f"{label} lies outside models/<role>/<pack>/; the model roles are "
                f"{', '.join(MODEL_PACK_ROLES)}"
            )
    packs: list[Path] = []
    for role in MODEL_PACK_ROLES:
        role_dir = models / role
        role_packs: list[Path] = []
        for entry in sorted(role_dir.iterdir()) if role_dir.is_dir() else ():
            label = f"models/{role}/{entry.name}"
            if _is_link(entry):
                raise _link_refusal(label)
            if not entry.is_dir():
                raise ValueError(f"{label} lies outside a pack folder models/{role}/<pack>/")
            if not _FOLDER_NAME.fullmatch(entry.name):
                raise ValueError(
                    f"{label} is not named as a model pack folder is: the first "
                    f"{_FOLDER_NAME_DIGITS} lowercase hexadecimal digits of the SHA-256 "
                    "of its profile id"
                )
            _refuse_links_within(entry, label)
            if not (entry / _MODEL_PACK_PROFILE).is_file():
                raise ValueError(f"{label} must hold a {_MODEL_PACK_PROFILE}")
            role_packs.append(entry)
        if not role_packs:
            raise ValueError(f"bundle carries no {role} model pack under models/{role}/")
        packs.extend(role_packs)
    return tuple(packs)


__all__ = ["model_pack_directories", "model_pack_folder_name"]

"""Which installed cilium models Click can add a cilium with.

Click predicts on a 256-pixel crop around the clicked point, from the nucleus
and cilium stains of that crop alone. A model that also reads a nucleus mask
(the two-head conditioned model, or an nnU-Net pack whose manifest declares a
nucleus prior channel) has no mask to read there. An nnU-Net cilium pack that
reads the two stains alone is the one kind of cilium model Click runs.

The Click tile asks :func:`cilium_click_add_refusal` before it enables itself,
and a click asks it again before it starts a run, so both say the same thing.
"""

from __future__ import annotations

from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    NNUNET_CILIUM_ARTIFACT_FORMAT,
)
from ciliascope.inference.profiles.artifact_registry import AvailableCiliumProfile


def cilium_click_add_refusal(profile: AvailableCiliumProfile) -> str | None:
    """Why Click cannot add a cilium with ``profile``, or ``None`` when it can.

    Parameters
    ----------
    profile : AvailableCiliumProfile
        The installed cilium model chosen on Find objects.

    Returns
    -------
    str | None
        One sentence for the person, naming the model, or ``None`` for an
        nnU-Net cilium pack whose manifest reads the two stains alone. A
        manifest that cannot be read is itself a refusal.
    """

    name = profile.display_name
    choose_another = "choose another cilium model on Find objects."
    reads_a_nucleus_mask = (
        f"{name} reads a nucleus mask as well as the two stains, so Click cannot "
        f"add a cilium with it; {choose_another}"
    )
    if profile.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT:
        return reads_a_nucleus_mask
    if profile.artifact_format == NNUNET_CILIUM_ARTIFACT_FORMAT:
        from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
            MODEL_MANIFEST_FILENAME,
            NnUnetCiliumArtifactError,
            NnUnetCiliumInferenceManifest,
        )

        try:
            manifest = NnUnetCiliumInferenceManifest.read_yaml(
                profile.model_dir / MODEL_MANIFEST_FILENAME
            )
        except (FileNotFoundError, NnUnetCiliumArtifactError, ValueError):
            return (
                f"Click cannot add a cilium with {name}: its "
                f"{MODEL_MANIFEST_FILENAME} could not be read; {choose_another}"
            )
        if manifest.requires_nucleus_prior:
            return reads_a_nucleus_mask
        return None
    return (
        f"Click cannot add a cilium with {name}: Click runs nnU-Net cilium "
        f"models that read the two stains alone; {choose_another}"
    )

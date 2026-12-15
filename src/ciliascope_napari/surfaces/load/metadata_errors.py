"""Expected experiment-metadata failures handled at Qt callbacks."""

from __future__ import annotations

from yaml import YAMLError

# The manifest validation layer refuses bad hand-edited metadata with
# sentences written for the user, raised as ``InputRefusal``; those pass
# through the failure helper on their own. This tuple only bounds what the
# Qt callbacks catch: OSError and YAMLError take the failure helper's
# file-name and line-number renderings; other ValueError/TypeError raises
# are contract violations whose detail belongs in the session log.
EXPERIMENT_METADATA_ERROR_TYPES: tuple[type[Exception], ...] = (
    OSError,
    TypeError,
    ValueError,
    YAMLError,
)

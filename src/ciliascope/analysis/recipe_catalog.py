"""Process-wide in-memory catalog of immutable analysis recipes.

A recipe is registered explicitly and resolved by its exact id and version.
A recipe released as ``validated_reported`` is admitted only while the
evidence files it cites still validate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from ciliascope.contracts.analysis_recipe import (
    AnalysisRecipe,
    validate_analysis_recipe_evidence,
)
from ciliascope.hashing import sha256_of_file

_RECIPES: dict[tuple[str, str], AnalysisRecipe] = {}
_RECIPE_EVIDENCE_ROOTS: dict[tuple[str, str], Path] = {}
_VALIDATED_EVIDENCE_SIGNATURES: dict[
    tuple[str, Path], tuple[tuple[str, str], ...]
] = {}


def register_analysis_recipe(
    recipe: AnalysisRecipe,
    *,
    repo_root: str | Path | None = None,
) -> AnalysisRecipe:
    """Register one recipe under its ``(recipe_id, recipe_version)`` identity.

    Parameters
    ----------
    recipe : AnalysisRecipe
        The recipe.
    repo_root : str or Path or None
        Root its evidence paths are relative to. Required, and remembered
        for later resolution, when ``recipe.release_status`` is
        ``validated_reported``; ignored otherwise.

    Returns
    -------
    AnalysisRecipe
        ``recipe``. Registering the same identity again with the same
        fingerprint replaces the stored recipe.

    Raises
    ------
    TypeError
        If ``recipe`` is not an ``AnalysisRecipe``.
    ValueError
        If the identity is already registered with a different fingerprint,
        or a ``validated_reported`` recipe has no ``repo_root``, malformed
        evidence, or evidence that changed while it was being verified.
        Refusals of :func:`validate_analysis_recipe_evidence` propagate.

    Notes
    -----
    A ``validated_reported`` recipe's evidence is every verification
    binding's ledger file, evidence artifact, and each ``path`` named in its
    source identity. Their SHA-256 digests (``missing`` for an absent file)
    are taken before and after validation; a validation is cached per
    recipe fingerprint and evidence root and reused only while those digests
    are unchanged.
    """

    if not isinstance(recipe, AnalysisRecipe):
        raise TypeError("recipe must be an AnalysisRecipe")
    evidence_root = _validate_live_recipe(recipe, repo_root)
    key = (recipe.recipe_id, recipe.recipe_version)
    existing = _RECIPES.get(key)
    if existing is not None:
        if existing.recipe_fingerprint != recipe.recipe_fingerprint:
            raise ValueError(f"analysis recipe {key!r} has a conflicting fingerprint")
        _RECIPES[key] = recipe
        if evidence_root is not None:
            _RECIPE_EVIDENCE_ROOTS[key] = evidence_root
        return recipe
    _RECIPES[key] = recipe
    if evidence_root is not None:
        _RECIPE_EVIDENCE_ROOTS[key] = evidence_root
    return recipe


def resolve_analysis_recipe(
    recipe_id: str,
    recipe_version: str,
    *,
    repo_root: str | Path | None = None,
) -> AnalysisRecipe:
    """Return the registered recipe for one exact identity, rechecking its evidence.

    Parameters
    ----------
    recipe_id, recipe_version : str
        The identity.
    repo_root : str or Path or None
        Evidence root for a ``validated_reported`` recipe; ``None`` uses the
        root given at registration.

    Returns
    -------
    AnalysisRecipe
        The registered recipe.

    Raises
    ------
    KeyError
        If no recipe is registered for the identity.
    ValueError
        If a ``validated_reported`` recipe's evidence no longer validates
        (see :func:`register_analysis_recipe`).
    """

    key = (recipe_id, recipe_version)
    try:
        recipe = _RECIPES[key]
    except KeyError as exc:
        raise KeyError(
            f"no analysis recipe registered for id {recipe_id!r}, version {recipe_version!r}"
        ) from exc
    evidence_root = repo_root
    if evidence_root is None:
        evidence_root = _RECIPE_EVIDENCE_ROOTS.get(key)
    _validate_live_recipe(recipe, evidence_root)
    return recipe


def clear_analysis_recipe_catalog() -> None:
    """Remove every registration, evidence root and cached evidence check."""

    _RECIPES.clear()
    _RECIPE_EVIDENCE_ROOTS.clear()
    _VALIDATED_EVIDENCE_SIGNATURES.clear()


def _validate_live_recipe(
    recipe: AnalysisRecipe,
    repo_root: str | Path | None,
) -> Path | None:
    if recipe.release_status != "validated_reported":
        return None
    if repo_root is None:
        raise ValueError("repo_root is required for a validated_reported recipe")
    evidence_root = Path(repo_root).resolve(strict=False)
    cache_key = (recipe.recipe_fingerprint, evidence_root)
    signature = _evidence_signature(recipe, evidence_root)
    if _VALIDATED_EVIDENCE_SIGNATURES.get(cache_key) == signature:
        return evidence_root
    try:
        validate_analysis_recipe_evidence(recipe, evidence_root)
    except (TypeError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"validated recipe contains malformed evidence: {exc}") from exc
    verified_signature = _evidence_signature(recipe, evidence_root)
    if verified_signature != signature:
        raise ValueError("validated recipe evidence changed during verification")
    _VALIDATED_EVIDENCE_SIGNATURES[cache_key] = verified_signature
    return evidence_root


def _evidence_signature(
    recipe: AnalysisRecipe,
    evidence_root: Path,
) -> tuple[tuple[str, str], ...]:
    relative_paths: set[str] = set()
    for binding in recipe.verification_bindings:
        relative_paths.add(binding.ledger_path)
        relative_paths.add(binding.evidence_artifact_path)
        _collect_source_paths(binding.source_identity, relative_paths)
    signature: list[tuple[str, str]] = []
    for relative_path in sorted(relative_paths):
        path = evidence_root / relative_path
        digest = sha256_of_file(path) if path.is_file() else "missing"
        signature.append((relative_path, digest))
    return tuple(signature)


def _collect_source_paths(value: object, paths: set[str], *, key: str | None = None) -> None:
    if isinstance(value, Mapping):
        for nested_key, nested_value in value.items():
            _collect_source_paths(nested_value, paths, key=str(nested_key))
        return
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        for nested_value in value:
            _collect_source_paths(nested_value, paths, key=key)
        return
    if key == "path" and isinstance(value, str) and value.strip():
        paths.add(value)

"""Persist-before-leave / restore-on-return policy for cohort field switching.

Kept free of Qt and of the store's internals: the widget injects three callables
so this policy can be exercised in isolation. ``before_leave`` writes the outgoing
field's live state into the cohort store; ``after_arrive`` rehydrates the incoming
field from the store when it has a saved package, making a field switch
non-destructive instead of discarding edits.
"""
from __future__ import annotations

from collections.abc import Callable


class CohortSwitchPersistence:
    def __init__(
        self,
        *,
        materialize_current: Callable[[str], bool],
        has_package: Callable[[str], bool],
        restore_from_store: Callable[[str], bool | None],
        shown_without_its_package: Callable[[str], None] = lambda _sample_id: None,
    ) -> None:
        self._materialize_current = materialize_current
        self._has_package = has_package
        self._restore_from_store = restore_from_store
        self._shown_without_its_package = shown_without_its_package

    def before_leave(self, *, current_sample_id: str | None) -> bool:
        """Persist the outgoing field; False means it did not reach the store."""
        if current_sample_id is None:
            return True
        return self._materialize_current(current_sample_id)

    def has_stored_package(self, sample_id: str) -> bool:
        """Whether the folder's record holds a package for this field."""

        return bool(self._has_package(sample_id))

    def after_arrive(self, *, target_sample_id: str) -> bool:
        """Rehydrate the incoming field from its package; False when the canvas was not given it.

        False covers a field with no package and a package that could not be
        read, so the caller loads the field's images instead of leaving the
        previous field on the canvas.
        """

        if not self._has_package(target_sample_id):
            return False
        return self._restore_from_store(target_sample_id) is not False

    def after_shown_from_source(self, *, target_sample_id: str) -> None:
        """Tell the folder side that a field was shown from its source images.

        A field whose stored package could not be read is shown that way
        while the folder still holds the package. The field is then given
        the identity the folder knows it by, so that the working copy kept
        for it is found. A field with no package is left as loaded.
        """

        if self._has_package(target_sample_id):
            self._shown_without_its_package(target_sample_id)

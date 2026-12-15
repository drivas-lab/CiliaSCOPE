"""Workspace-level finalization ledger for annotator round-trip provenance.

The ledger is a flat YAML list at ``<workspace_root>/finalization-ledger.yaml``.
Each entry tracks one sample's finalization/unfinalization/export history so
downstream training and review code can reconstruct who finalized what and
when samples were exported. The file layout is specified under
:func:`read_workspace_ledger`; :func:`append_ledger_event` is the writer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ciliascope.io.atomic import atomic_write_text
from ciliascope.contracts.validators import require_iso_timestamp
from ciliascope.io.yaml_files import read_yaml_document

LEDGER_FILENAME = "finalization-ledger.yaml"


def _required_string(data: dict[str, object], key: str, context: str) -> str:
    if key not in data:
        raise ValueError(f"{context}.{key} is required")
    value = data[key]
    if not isinstance(value, str):
        raise ValueError(f"{context}.{key} must be a string")
    return value


def _optional_string(data: dict[str, object], key: str, context: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{context}.{key} must be a string or null")
    return value


def _required_bool(data: dict[str, object], key: str, context: str) -> bool:
    if key not in data:
        raise ValueError(f"{context}.{key} is required")
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"{context}.{key} must be a boolean")
    return value


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class UnfinalizeHistoryEntry:
    """One return of a finalized sample to editable mode.

    ``from_dict`` raises ``ValueError`` when a field is missing or of the
    wrong type.
    """

    finalize_utc: str
    unfinalize_utc: str
    had_been_exported: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "finalize_utc": self.finalize_utc,
            "unfinalize_utc": self.unfinalize_utc,
            "had_been_exported": self.had_been_exported,
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, object], *, context: str = "unfinalize_history entry"
    ) -> UnfinalizeHistoryEntry:
        return cls(
            finalize_utc=_required_string(data, "finalize_utc", context),
            unfinalize_utc=_required_string(data, "unfinalize_utc", context),
            had_been_exported=_required_bool(data, "had_been_exported", context),
        )


@dataclass
class ExportHistoryEntry:
    """One export of a sample in an annotation transport ZIP.

    ``from_dict`` raises ``ValueError`` when a field is missing or of the
    wrong type.
    """

    exported_at_utc: str
    output_filename: str
    included_all: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "exported_at_utc": self.exported_at_utc,
            "output_filename": self.output_filename,
            "included_all": self.included_all,
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, object], *, context: str = "exported_history entry"
    ) -> ExportHistoryEntry:
        return cls(
            exported_at_utc=_required_string(data, "exported_at_utc", context),
            output_filename=_required_string(data, "output_filename", context),
            included_all=_required_bool(data, "included_all", context),
        )


@dataclass
class LedgerEntry:
    """One sample's record in the finalization ledger (layout under :func:`read_workspace_ledger`).

    ``to_dict`` always writes ``sample_id`` and ``finalized_at`` and omits
    every other field that is ``None`` or empty. ``from_dict`` raises
    ``ValueError`` for a missing ``sample_id``, a field of the wrong type, or
    a history that is not a list of mappings.
    """

    sample_id: str
    slide_id: str | None = None
    # SHA-256 over the package's source bytes and paths, mirrored from the
    # manifest; the package's stable identity. It disambiguates two slide-less
    # packages that share a sample id but come from different sources, whose
    # lifecycle records would otherwise alias on (None, sample_id) even though
    # they live in separate source-fingerprint buckets on disk. Optional
    # because not every stored record carries it.
    source_fingerprint: str | None = None
    batch_id: str | None = None
    finalized_at: str | None = None  # null when not currently finalized
    unfinalize_history: list[UnfinalizeHistoryEntry] = field(default_factory=list)
    exported_history: list[ExportHistoryEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "sample_id": self.sample_id,
            "finalized_at": self.finalized_at,
        }
        if self.slide_id is not None:
            result["slide_id"] = self.slide_id
        if self.source_fingerprint is not None:
            result["source_fingerprint"] = self.source_fingerprint
        if self.batch_id is not None:
            result["batch_id"] = self.batch_id
        if self.unfinalize_history:
            result["unfinalize_history"] = [e.to_dict() for e in self.unfinalize_history]
        if self.exported_history:
            result["exported_history"] = [e.to_dict() for e in self.exported_history]
        return result

    @classmethod
    def from_dict(
        cls, data: dict[str, object], *, context: str = "ledger record"
    ) -> LedgerEntry:
        finalized_at = _optional_string(data, "finalized_at", context)

        raw_unfinalize = data.get("unfinalize_history", [])
        if not isinstance(raw_unfinalize, list):
            raise ValueError(f"{context}.unfinalize_history must be a list")
        unfinalize_history = []
        for index, item in enumerate(raw_unfinalize):
            item_context = f"{context}.unfinalize_history[{index}]"
            if not isinstance(item, dict):
                raise ValueError(f"{item_context} must be a mapping")
            unfinalize_history.append(
                UnfinalizeHistoryEntry.from_dict(item, context=item_context)
            )

        raw_exported = data.get("exported_history", [])
        if not isinstance(raw_exported, list):
            raise ValueError(f"{context}.exported_history must be a list")
        exported_history = []
        for index, item in enumerate(raw_exported):
            item_context = f"{context}.exported_history[{index}]"
            if not isinstance(item, dict):
                raise ValueError(f"{item_context} must be a mapping")
            exported_history.append(
                ExportHistoryEntry.from_dict(item, context=item_context)
            )

        return cls(
            sample_id=_required_string(data, "sample_id", context),
            slide_id=_optional_string(data, "slide_id", context),
            source_fingerprint=_optional_string(data, "source_fingerprint", context),
            batch_id=_optional_string(data, "batch_id", context),
            finalized_at=finalized_at,
            unfinalize_history=unfinalize_history,
            exported_history=exported_history,
        )


# ---------------------------------------------------------------------------
# Reader / writer API
# ---------------------------------------------------------------------------


def read_workspace_ledger(workspace_root: Path) -> list[LedgerEntry]:
    """Read and return all entries from the workspace finalization ledger.

    Parameters
    ----------
    workspace_root : Path
        The working folder holding ``finalization-ledger.yaml``.

    Returns
    -------
    list[LedgerEntry]
        The entries in file order; empty when the ledger file does not exist
        yet or holds an empty document.

    Raises
    ------
    ValueError
        When the ledger is present but is not valid YAML, is not a YAML list,
        holds an item that is not a mapping, or holds a record that fails
        :meth:`LedgerEntry.from_dict`.

    Notes
    -----
    Ledger shape (per entry):

    .. code-block:: yaml

        - sample_id: <id>
          finalized_at: 2026-05-17T12:00:00+00:00   # null when not currently finalized
          slide_id: <id>                  # optional; names the slide directory
                                          # the finalized package lives under
                                          # (<workspace>/packages/<slide_id>/<sample_id>/)
          source_fingerprint: <sha256>    # optional; see LedgerEntry
          batch_id: <id>                  # optional; absent for flat packages
          unfinalize_history:             # omitted when empty
            - finalize_utc: 2026-05-17T11:00:00+00:00
              unfinalize_utc: 2026-05-17T11:30:00+00:00
              had_been_exported: true
          exported_history:               # omitted when empty
            - exported_at_utc: 2026-05-17T11:25:00+00:00
              output_filename: batch001_20260517T112500Z.zip
              included_all: false

    Writer contract:

    - The whole list is rewritten atomically (temporary file and rename), so
      a crash during a write does not corrupt the ledger.
    - ``finalized_at`` is ``null`` in YAML (not the string ``"null"`` or
      ``"unknown"``). Missing provenance is represented as absence or
      ``None``, never with placeholder strings.
    - Timestamps are ISO-8601 strings (a ``Z`` suffix is accepted), checked
      as such when an event is appended; the UTC offset itself is not
      checked.
    """
    ledger_path = Path(workspace_root) / LEDGER_FILENAME
    if not ledger_path.exists():
        return []
    try:
        raw = read_yaml_document(ledger_path)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"finalization ledger at {ledger_path} is not valid YAML"
        ) from exc
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(
            f"finalization ledger at {ledger_path} must be a YAML list, "
            f"got {type(raw).__name__}"
        )
    entries: list[LedgerEntry] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(
                f"finalization ledger entries must be YAML mappings, "
                f"got {type(item).__name__}"
            )
        try:
            entries.append(LedgerEntry.from_dict(item, context=f"entry {index}"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"finalization ledger record {index} at {ledger_path} is "
                f"malformed: {exc}"
            ) from exc
    return entries


def _write_workspace_ledger(workspace_root: Path, entries: list[LedgerEntry]) -> None:
    """Atomically write the full ledger list to disk."""
    ledger_path = Path(workspace_root) / LEDGER_FILENAME
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [e.to_dict() for e in entries]
    text = yaml.safe_dump(payload, default_flow_style=False, sort_keys=False)
    atomic_write_text(ledger_path, text)


def append_ledger_event(
    workspace_root: Path,
    sample_id: str,
    event: str,
    *,
    batch_id: str | None = None,
    slide_id: str | None = None,
    source_fingerprint: str | None = None,
    **kwargs: Any,
) -> LedgerEntry:
    """Append a lifecycle event to the per-sample record for ``sample_id``.

    The ledger is read, the record updated or created, and the whole ledger
    rewritten atomically.

    Parameters
    ----------
    workspace_root : Path
        The working folder.
    sample_id : str
        The sample the event is about.
    event : str
        ``"finalize"`` records ``finalized_at`` on the entry (required
        keyword: ``finalized_at``, an ISO string). ``"unfinalize"`` sets
        ``finalized_at`` to ``None`` and appends to ``unfinalize_history``
        (required keywords: ``finalize_utc``, ``unfinalize_utc``,
        ``had_been_exported``). ``"export"`` appends to ``exported_history``
        (required keywords: ``exported_at_utc``, ``output_filename``,
        ``included_all``).
    batch_id : str | None
        Stored only when the record is created.
    slide_id : str | None
        Slide directory of the package; selects the record and is stored by
        the rule in the notes.
    source_fingerprint : str | None
        The package's source fingerprint; selects the record and is stored
        by the same rule as ``slide_id``.
    **kwargs : Any
        The event's fields, as listed under ``event``.

    Returns
    -------
    LedgerEntry
        The updated record for the sample.

    Raises
    ------
    KeyError
        When a keyword the event requires is missing.
    ValueError
        For an unknown ``event``, a timestamp that is not ISO-8601, an empty
        ``output_filename``, or a malformed ledger (:func:`read_workspace_ledger`).

    Notes
    -----
    The most recent ``finalize`` event sets ``slide_id`` and
    ``source_fingerprint`` when it supplies them; any other event fills either
    field only when the record has none, so a stale caller cannot overwrite a
    known value with ``None``.
    """
    workspace_root = Path(workspace_root)
    entries = read_workspace_ledger(workspace_root)

    # Find or create the entry for this package. The source_fingerprint is the
    # package's stable identity and names it even when two slide-less packages
    # share a sample id, so when one is supplied an exact
    # (sample_id, source_fingerprint) match wins; failing that, an entry with
    # no fingerprint for the same sample (and slide, when given) is taken over
    # and given the fingerprint rather than duplicated. Such an entry is one
    # CiliaML wrote, which a workspace converted from CiliaML keeps, or one an
    # export wrote without a fingerprint. Without a fingerprint
    # (an export whose package fingerprint could not be read),
    # (slide_id, sample_id) applies: a named slide matches its own record then
    # falls back to a slide-less one for the same sample id, and an omitted
    # slide matches by sample id alone so a follow-up event still updates the
    # record its finalize created.
    index_found: int | None = None
    if source_fingerprint is not None:
        for index, entry in enumerate(entries):
            if (
                entry.sample_id == sample_id
                and entry.source_fingerprint == source_fingerprint
            ):
                index_found = index
                break
        if index_found is None:
            for index, entry in enumerate(entries):
                if (
                    entry.sample_id == sample_id
                    and entry.source_fingerprint is None
                    and (slide_id is None or entry.slide_id == slide_id)
                ):
                    index_found = index
                    break
    elif slide_id is not None:
        for index, entry in enumerate(entries):
            if entry.sample_id == sample_id and entry.slide_id == slide_id:
                index_found = index
                break
        if index_found is None:
            for index, entry in enumerate(entries):
                if entry.sample_id == sample_id and entry.slide_id is None:
                    index_found = index
                    break
    else:
        for index, entry in enumerate(entries):
            if entry.sample_id == sample_id:
                index_found = index
                break

    if index_found is None:
        entry = LedgerEntry(
            sample_id=sample_id,
            batch_id=batch_id,
            slide_id=slide_id,
            source_fingerprint=source_fingerprint,
        )
        entries.append(entry)
        index_found = len(entries) - 1
    else:
        entry = entries[index_found]

    # slide_id and source_fingerprint: the latest finalize wins, any other
    # event only fills an empty field (see Notes above).
    if event == "finalize" and slide_id is not None:
        effective_slide_id = slide_id
    elif entry.slide_id is not None:
        effective_slide_id = entry.slide_id
    else:
        effective_slide_id = slide_id

    if event == "finalize" and source_fingerprint is not None:
        effective_source_fingerprint = source_fingerprint
    elif entry.source_fingerprint is not None:
        effective_source_fingerprint = entry.source_fingerprint
    else:
        effective_source_fingerprint = source_fingerprint

    if event == "finalize":
        finalized_at = str(kwargs["finalized_at"])
        require_iso_timestamp(finalized_at, "finalized_at")
        entry = LedgerEntry(
            sample_id=entry.sample_id,
            slide_id=effective_slide_id,
            source_fingerprint=effective_source_fingerprint,
            batch_id=entry.batch_id,
            finalized_at=finalized_at,
            unfinalize_history=list(entry.unfinalize_history),
            exported_history=list(entry.exported_history),
        )

    elif event == "unfinalize":
        finalize_utc = str(kwargs["finalize_utc"])
        unfinalize_utc = str(kwargs["unfinalize_utc"])
        had_been_exported = bool(kwargs["had_been_exported"])
        require_iso_timestamp(finalize_utc, "finalize_utc")
        require_iso_timestamp(unfinalize_utc, "unfinalize_utc")
        unfinalize_entry = UnfinalizeHistoryEntry(
            finalize_utc=finalize_utc,
            unfinalize_utc=unfinalize_utc,
            had_been_exported=had_been_exported,
        )
        entry = LedgerEntry(
            sample_id=entry.sample_id,
            slide_id=effective_slide_id,
            source_fingerprint=effective_source_fingerprint,
            batch_id=entry.batch_id,
            finalized_at=None,  # cleared on unfinalize
            unfinalize_history=list(entry.unfinalize_history) + [unfinalize_entry],
            exported_history=list(entry.exported_history),
        )

    elif event == "export":
        exported_at_utc = str(kwargs["exported_at_utc"])
        output_filename = str(kwargs["output_filename"])
        included_all = bool(kwargs["included_all"])
        require_iso_timestamp(exported_at_utc, "exported_at_utc")
        if not output_filename.strip():
            raise ValueError("output_filename must not be empty")
        export_entry = ExportHistoryEntry(
            exported_at_utc=exported_at_utc,
            output_filename=output_filename,
            included_all=included_all,
        )
        entry = LedgerEntry(
            sample_id=entry.sample_id,
            slide_id=effective_slide_id,
            source_fingerprint=effective_source_fingerprint,
            batch_id=entry.batch_id,
            finalized_at=entry.finalized_at,
            unfinalize_history=list(entry.unfinalize_history),
            exported_history=list(entry.exported_history) + [export_entry],
        )

    else:
        raise ValueError(
            f"unknown ledger event {event!r}; expected 'finalize', 'unfinalize', or 'export'"
        )

    entries[index_found] = entry
    _write_workspace_ledger(workspace_root, entries)
    return entry


def reset_workspace_ledger(workspace_root: Path) -> Path | None:
    """Move any existing ledger aside as ``.broken`` and write a fresh empty one.

    If a ``.broken`` file from a previous recovery already exists, the ledger
    is parked at ``.broken.2``, ``.broken.3``, and so on, so the older
    unreadable history is preserved for inspection rather than overwritten.

    Parameters
    ----------
    workspace_root : Path
        The working folder.

    Returns
    -------
    Path or None
        The path the existing ledger was renamed to, or ``None`` if no ledger
        existed beforehand.
    """
    workspace_root = Path(workspace_root)
    ledger_path = workspace_root / LEDGER_FILENAME
    if not ledger_path.exists():
        _write_workspace_ledger(workspace_root, [])
        return None
    base_broken = ledger_path.with_suffix(ledger_path.suffix + ".broken")
    broken_path = base_broken
    counter = 2
    while broken_path.exists():
        broken_path = base_broken.with_suffix(f".broken.{counter}")
        counter += 1
    os.replace(ledger_path, broken_path)
    _write_workspace_ledger(workspace_root, [])
    return broken_path


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


__all__ = [
    "LEDGER_FILENAME",
    "LedgerEntry",
    "UnfinalizeHistoryEntry",
    "ExportHistoryEntry",
    "read_workspace_ledger",
    "append_ledger_event",
    "reset_workspace_ledger",
    "utc_now_iso",
]

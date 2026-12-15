"""Source folders recorded in a workspace, most recent first.

The run list uses this history, so entries have no age or count limit.
Deleting a run withdraws its entries until restoration.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_workspace
from ciliascope.io.yaml_files import read_yaml, write_yaml

@dataclass(frozen=True)
class RecentFolder:
    """Most recent opening record for a source folder (path, run name, workspace slot
    and ISO-8601 UTC timestamp).
    """
    source_folder: Path
    name: str
    store_dir: Path
    opened_at: str
    """ISO-8601 UTC timestamp of the most recent open."""


class RecentFolders:
    """A YAML ledger of opened folders, keyed on the resolved source path.

    Re-opening a folder moves it to the front and takes the name given
    this time.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        """Location of the YAML folder list."""
        return self._path

    def entries(self) -> tuple[RecentFolder, ...]:
        """Read valid folder entries in file order, skipping incomplete rows and
        returning ``()`` if the file is missing or unreadable.
        """
        if not self._path.is_file():
            return ()
        try:
            raw = read_yaml(self._path) or {}
        except Exception:
            return ()
        rows = raw.get("folders", []) if isinstance(raw, dict) else []
        entries: list[RecentFolder] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                entries.append(
                    RecentFolder(
                        source_folder=Path(str(row["source_folder"])),
                        name=str(row["name"]),
                        store_dir=Path(str(row["store_dir"])),
                        opened_at=str(row["opened_at"]),
                    )
                )
            except KeyError:
                continue
        return tuple(entries)

    def record_open(
        self, *, source_folder: str | Path, name: str, store_dir: str | Path
    ) -> None:
        """Move ``source_folder`` (keyed by resolved path) to the front with ``name``,
        ``store_dir`` and the current UTC timestamp.
        """
        key = _key(Path(source_folder))
        kept = [e for e in self.entries() if _key(e.source_folder) != key]
        entry = RecentFolder(
            source_folder=Path(source_folder),
            name=name,
            store_dir=Path(store_dir),
            opened_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self._write([entry, *kept])

    def rename(self, source_folder: str | Path, name: str) -> None:
        """Update the recorded name for ``source_folder`` in place without changing its
        order or timestamp.
        """

        key = _key(Path(source_folder))
        rows = [
            RecentFolder(e.source_folder, name, e.store_dir, e.opened_at)
            if _key(e.source_folder) == key
            else e
            for e in self.entries()
        ]
        self._write(rows)

    def forget(self, entries: tuple[RecentFolder, ...]) -> None:
        """Remove entries matching the resolved source paths of ``entries`` from the
        list without touching files on disk.
        """

        gone = {_key(entry.source_folder) for entry in entries}
        if not gone:
            return
        self._write([e for e in self.entries() if _key(e.source_folder) not in gone])

    def reinstate(self, entry: RecentFolder) -> None:
        """Insert ``entry`` in descending ``opened_at`` order, replacing any existing
        entry for the same resolved source path.
        """

        key = _key(entry.source_folder)
        kept = [e for e in self.entries() if _key(e.source_folder) != key]
        at = next(
            (index for index, e in enumerate(kept) if e.opened_at < entry.opened_at),
            len(kept),
        )
        self._write([*kept[:at], entry, *kept[at:]])

    def _write(self, rows: list[RecentFolder]) -> None:
        # The list lies at the root of the working folder; one CiliaML wrote
        # is not written into.
        refuse_writing_into_ciliaml_workspace(self._path.parent)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(
            self._path,
            {
                "folders": [
                    {
                        "source_folder": str(e.source_folder),
                        "name": e.name,
                        "store_dir": str(e.store_dir),
                        "opened_at": e.opened_at,
                    }
                    for e in rows
                ]
            },
        )


def _key(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


__all__ = ["RecentFolder", "RecentFolders"]

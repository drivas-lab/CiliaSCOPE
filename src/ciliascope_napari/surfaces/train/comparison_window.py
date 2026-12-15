"""The held-out comparison of a finished run, in its own window like Compare.

It shows the run's ``comparison.yaml`` as written: the verdict in words, the
pooled counts of both models, with and without the object filter (the rows
without it are marked "no filter"), then one row per held-out image, called a
test image on screen. How the numbers are scored, the paired F1 difference
and its interval included, is one click away under "How this is scored". A
run with no starting model has only the new model's columns, and the mask
overlap column appears only where the run scored one (cilium masks).
"""

from __future__ import annotations

from collections.abc import Mapping

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope_napari.shared.chrome.disclosure_group import DisclosureGroup
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width


def _number(value, digits: int = 2) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _change(value: float) -> str:
    """A signed difference to two places; one that rounds to zero reads 0.00, not -0.00."""

    text = f"{value:+.2f}"
    return "0.00" if float(text) == 0 else text


def _table(parent: QWidget, headers: tuple[str, ...], rows: list[tuple[str, ...]],
           *, first_column_elides: bool = False) -> QTableWidget:
    table = QTableWidget(len(rows), len(headers), parent)
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    # A read-out: no cell takes focus, so none is drawn as the current one.
    table.setSelectionMode(QTableWidget.NoSelection)
    table.setFocusPolicy(Qt.NoFocus)
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            if c > 0:
                item.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
            else:
                item.setToolTip(text)
            table.setItem(r, c, item)
    header = table.horizontalHeader()
    if first_column_elides:
        # Image names run to 80 characters; sized to its contents the first
        # column would push the numbers out of the window. It takes the room
        # the numbers leave and shortens a long name in the middle, so the
        # experiment at its start and the well and position at its end stay.
        table.setTextElideMode(Qt.ElideMiddle)
        table.setWordWrap(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
    else:
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
    table.resizeRowsToContents()
    return table


def _fit_height(table: QTableWidget) -> None:
    """Size a short table to its rows, so it shows no empty band beneath them."""

    table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    height = table.horizontalHeader().sizeHint().height() + table.verticalHeader().length()
    table.setFixedHeight(height + 2 * table.frameWidth() + 2)


def has_starting_model(record: Mapping[str, object]) -> bool:
    return record["pooled"]["base"] is not None


def has_mask_overlap(record: Mapping[str, object]) -> bool:
    readings = [record, *([record["unfiltered"]] if record.get("unfiltered") else [])]
    return any(pooled is not None and pooled.get("mean_mask_dice") is not None
               for reading in readings for pooled in reading["pooled"].values())


def pooled_headers(record: Mapping[str, object]) -> tuple[str, ...]:
    headers = ("Model", "Matched", "False finds", "F1")
    return headers + ("Mask overlap",) if has_mask_overlap(record) else headers


def pooled_rows(record: Mapping[str, object]) -> list[tuple[str, ...]]:
    """One row per model and filtering: matched of annotated, false finds, F1, and mask overlap where scored."""

    with_overlap = has_mask_overlap(record)
    rows = []
    readings = [("", record)]
    if record.get("unfiltered"):
        readings.append((", no filter", record["unfiltered"]))
    for suffix, reading in readings:
        for label, key in (("Starting model", "base"), ("New model", "new")):
            pooled = reading["pooled"][key]
            if pooled is None:
                continue
            row = (label + suffix, f"{pooled['matched']} of {pooled['annotated']}",
                   str(pooled["false_positives"]), _number(pooled["f1"]))
            rows.append(row + (_number(pooled.get("mean_mask_dice")),) if with_overlap else row)
    return rows


def image_headers(record: Mapping[str, object]) -> tuple[str, ...]:
    if has_starting_model(record):
        return ("Image", "Annotated", "Starting model", "New model", "F1 change")
    return ("Image", "Annotated", "Matched / false finds")


def image_rows(record: Mapping[str, object]) -> list[tuple[str, ...]]:
    """One row per held-out image: each model's matches and false finds, and the F1 difference."""

    new = record["images"]["new"]
    if not has_starting_model(record):
        return [(after["sample_id"], str(after["annotated"]),
                 f"{after['matched']} / {after['false_positives']}") for after in new]
    differences = record.get("f1_differences") or {}
    rows = []
    for before, after in zip(record["images"]["base"], new, strict=True):
        difference = differences.get(after["sample_id"])
        rows.append((after["sample_id"], str(after["annotated"]),
                     f"{before['matched']} / {before['false_positives']}",
                     f"{after['matched']} / {after['false_positives']}",
                     "" if difference is None else _change(difference)))
    return rows


def method_text(record: Mapping[str, object]) -> str:
    """How the numbers were made, in words, naming only what this window shows."""

    threshold = float(record["iou_threshold"])
    text = (f"A found object matches an annotated one when the pixels they share are at least "
            f"{threshold:.0%} of the pixels the two cover together (IoU {threshold:g}); each annotated "
            "object matches one found object at most. F1 weighs matched objects against missed objects "
            "and false finds; 1 is every object found and nothing else.")
    if has_mask_overlap(record):
        text += (" Mask overlap compares all the cilium pixels found with the annotated ones (the Dice score: "
                 "twice the pixels they share over the two pixel counts added), averaged over the images; 1 is "
                 "the same pixels.")
    if record.get("unfiltered"):
        text += (" The first rows count the objects that \"Find objects\" shows, after its filter removes "
                 "specks and short round blobs; the rows marked \"no filter\" count every separate patch the "
                 "model marked, so the two show what the filter removes.")
    if has_starting_model(record):
        text += (f" A verdict needs at least {record['min_images_for_verdict']} test images. The interval "
                 "is a 95% confidence range for the average change in F1 per image, from how much the change "
                 "varies between images; when it includes zero there is no clear difference.")
    return text


class ComparisonWindow(QWidget):
    """A run's held-out comparison: verdict, pooled counts, interval, per-image table."""

    def __init__(self, model_name: str, record: Mapping[str, object], headline: str,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(f"Comparison on the test images: {model_name}")
        layout = QVBoxLayout(self)
        # The headline is the verdict; the record's one-line summary says the
        # same in other words, so the tables carry the numbers instead.
        self.headline_label = QLabel(f"{model_name}: {headline}", self)
        self.headline_label.setWordWrap(True)
        font = self.headline_label.font()
        font.setBold(True)
        self.headline_label.setFont(font)
        layout.addWidget(self.headline_label)
        self.pooled_table = _table(self, pooled_headers(record), pooled_rows(record))
        _fit_height(self.pooled_table)
        layout.addWidget(self.pooled_table)
        layout.addWidget(QLabel("Per test image (matched / false finds):", self))
        self.image_table = _table(self, image_headers(record), image_rows(record), first_column_elides=True)
        layout.addWidget(self.image_table, 1)
        excluded = list(record.get("excluded_seen_by_base") or [])
        self.excluded_label = QLabel("", self)
        if excluded:
            # Counted on screen, named on hover: the starting model's own
            # training images can number in the hundreds.
            count = len(excluded)
            self.excluded_label.setText(
                f"{count} test {'image' if count == 1 else 'images'} left out (the starting model trained on "
                f"{'it' if count == 1 else 'them'}).")
            self.excluded_label.setToolTip(some_names(excluded, shown=TOOLTIP_NAMES_SHOWN))
        self.excluded_label.setWordWrap(True)
        self.excluded_label.setVisible(bool(excluded))
        layout.addWidget(self.excluded_label)
        self.method_group = DisclosureGroup("How this is scored", "", checked=False, parent=self)
        self.method_label = QLabel(method_text(record), self.method_group)
        self.method_label.setWordWrap(True)
        allow_narrow_width(self.method_label)
        self.method_group.content_layout.addWidget(self.method_label)
        layout.addWidget(self.method_group)
        self.resize(640, 520)


__all__ = [
    "ComparisonWindow",
    "has_mask_overlap",
    "has_starting_model",
    "image_headers",
    "image_rows",
    "method_text",
    "pooled_headers",
    "pooled_rows",
]

"""The words in which a pixel-size source is named to a person.

A pixel size is recorded with the source that supplied it, as one of the
keys of :data:`ciliascope.contracts.provenance.PIXEL_SIZE_SOURCE_VALUES`
(``tiff_metadata_ome``, ``sample_metadata_yaml``, ...). Those keys are for
manifests and tables. Every sentence a person reads, on the command line
and in the plugin, names the source with the label kept here, so the same
source is called the same thing wherever it is mentioned.
"""

from __future__ import annotations

PIXEL_SIZE_SOURCE_LABELS: dict[str, str] = {
    "tiff_metadata_ome": "OME-TIFF metadata",
    # The converter that wrote such a block divided each axis's length by
    # its pixel count; the X value, corrected for that, is the one used.
    "tiff_metadata_ome_pitch_corrected": (
        "OME-TIFF metadata, corrected for how its converter wrote the pixel size"
    ),
    "tiff_metadata_baseline": "TIFF resolution tags",
    "imagej_metadata": "ImageJ metadata",
    "leica_xml": "Leica sidecar",
    "keyence_xml": "Keyence metadata",
    "annotation_yaml": "annotation.yaml",
    "sample_metadata_yaml": "sample_metadata.yaml",
    "user_supplied": "a value entered by hand",
    "user_supplied_folder": "a value entered by hand for the folder",
}

# Labels that are grammatically plural, for the verb that follows them.
_PLURAL_LABELS = frozenset({"tiff_metadata_baseline"})

# Sources whose value is not one the source writes but one derived from it,
# named as a statement in words that say so. The corrected OME value is the
# stated value times N / (N - 1); "OME-TIFF metadata, corrected for how its
# converter wrote the pixel size, states 0.0913 µm/px" would say the
# metadata states a number it does not hold.
_STATES: dict[str, str] = {
    "tiff_metadata_ome_pitch_corrected": (
        "OME-TIFF metadata gives, once corrected for how its converter wrote the "
        "pixel size,"
    ),
}


def pixel_size_source_label(source: str) -> str:
    """Display a source label, replacing underscores with spaces for unknown keys."""

    key = str(source)
    return PIXEL_SIZE_SOURCE_LABELS.get(key, key.replace("_", " "))


def pixel_size_source_states(source: str) -> str:
    """Name the source and verb, distinguishing corrected values from stated ones."""

    if str(source) in _STATES:
        return _STATES[str(source)]
    verb = "state" if str(source) in _PLURAL_LABELS else "states"
    return f"{pixel_size_source_label(source)} {verb}"


def pixel_size_value_text(value_um: float) -> str:
    """Format µm/px to six significant digits without the unit. See ``same_calibration``."""

    return f"{float(value_um):.6g}"


def same_calibration(a_um: float, b_um: float) -> bool:
    """Compare pixel sizes in µm/px at the six significant digits shown to the reader.

    Retyping the displayed ImageJ value ``0.0913`` matches ``0.0913000043``,
    while ``0.0913001`` is distinct. Display precision can exceed the precision
    of saturated TIFF resolution tags. Half a denominator unit is 1.16e-6 µm/px
    for pixels per centimetre or 2.96e-6 µm/px for pixels per inch. See
    :meth:`ciliascope.io.calibration.source_encoding_precision.SourceEncodingPrecision.from_tiff_rational`.
    """

    return pixel_size_value_text(a_um) == pixel_size_value_text(b_um)


PIXEL_SIZE_SOURCE_WORDS = {
    "tiff_metadata_ome": "from file",
    "tiff_metadata_ome_pitch_corrected": "from file",
    "tiff_metadata_baseline": "from file",
    "leica_xml": "from file",
    "keyence_xml": "from file",
    "imagej_metadata": "from ImageJ",
    "annotation_yaml": "saved",
    "sample_metadata_yaml": "saved",
    "user_supplied": "entered",
    "user_supplied_folder": "folder",
}


# A folder-wide choice resolves disagreement among file sources.
FOLDER_CHOICE_WORD = "folder's choice"


def pixel_size_source_word(source: str | None) -> str:
    """Return the short provenance label, or an empty string for an unknown source."""

    return PIXEL_SIZE_SOURCE_WORDS.get(source or "", "")


__all__ = [
    "FOLDER_CHOICE_WORD",
    "pixel_size_value_text",
    "PIXEL_SIZE_SOURCE_LABELS",
    "PIXEL_SIZE_SOURCE_WORDS",
    "pixel_size_source_label",
    "pixel_size_source_states",
    "pixel_size_source_word",
    "same_calibration",
]

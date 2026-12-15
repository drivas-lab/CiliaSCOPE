"""The CiliaSCOPE knowledge pack: markers, channel conventions and presets.

The pack is the reference data the tool reads: the marker library
(``markers``) and each marker's default display appearance
(``marker_display``), the channel-naming conventions, measurement-profile
presets, cohort patterns and the pixel-size catalogue (``registry``,
``types``, ``yaml_io``).

Every name below is imported on first use. The contract layer imports
:mod:`ciliascope.knowledge.markers`, and the registry imports the contract
layer, so importing one knowledge submodule must not load the registry.
"""

from importlib import import_module

_EXPORT_MODULES = {
    "ChannelConvention": "ciliascope.knowledge.types",
    "ChannelRule": "ciliascope.knowledge.types",
    "KnowledgePackError": "ciliascope.knowledge.registry",
    "KnowledgeSchemaError": "ciliascope.knowledge.yaml_io",
    "MEASUREMENT_PROFILE_PRESET_STATUSES": "ciliascope.knowledge.types",
    "MeasurementProfilePreset": "ciliascope.knowledge.types",
    "MeasurementProfilePresetReading": "ciliascope.knowledge.registry",
    "NonChannelPattern": "ciliascope.knowledge.types",
    "load_channel_convention_yaml": "ciliascope.knowledge.yaml_io",
    "load_channel_conventions": "ciliascope.knowledge.registry",
    "load_cohort_patterns": "ciliascope.knowledge.registry",
    "load_measurement_profile_preset_yaml": "ciliascope.knowledge.yaml_io",
    "load_measurement_profile_presets": "ciliascope.knowledge.registry",
    "load_pixel_size_catalog": "ciliascope.knowledge.registry",
    "read_measurement_profile_presets": "ciliascope.knowledge.registry",
    "report_unreadable_measurement_profile_presets": "ciliascope.knowledge.registry",
    "UnreadablePresetFile": "ciliascope.knowledge.registry",
}

__all__ = sorted(_EXPORT_MODULES)


def __getattr__(name):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_name), name)

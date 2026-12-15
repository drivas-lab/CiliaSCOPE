"""Reading and writing everything CiliaSCOPE keeps on disk.

``source/`` reads raw microscope images: the sample loaders, TIFF metadata,
channel conventions and naming, the folder survey, and filename-derived
experiment metadata. ``calibration/`` recovers pixel size from every
file-borne source (vendor metadata, probes, sidecars) and decides between
them. ``package/`` reads, writes, verifies and inventories sample packages
and their finalization records. ``workspace/`` owns the annotator's working
copy: durable writes, locks, the finalization ledger, persistence state,
audit events and crash recovery. ``formats/`` holds the external formats:
annotation YAML and its import path, nnU-Net JSON and NIfTI, OME-TIFF, and
safe ZIP extraction.

The package root holds the primitives the rest write through: ``atomic``
(replace a file in one rename), ``yaml_files`` and ``csv_tables``, and
``folder_run_layout``, the directory names of a folder run's output. Import
each name from the module that defines it; this package re-exports nothing,
so importing ``ciliascope.io`` loads neither the contract layer nor the
mask and label-array code the sample-package reader imports.
"""

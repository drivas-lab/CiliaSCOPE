"""CiliaSCOPE's nnU-Net trainers, written as subclasses of stock nnU-Net v2.8.0.

The training runner supplies the seed and epoch budget through the
environment. On resume, ``seeded_base.nnUNetTrainerSeeded`` restores the
main process's random generator states from the checkpoint when present.
nnU-Net finds these classes by name through the
re-export modules in ``ciliascope.training.nnunet.ext_trainers``.
"""

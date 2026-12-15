"""The directory nnU-Net searches for CiliaSCOPE's trainers.

nnU-Net resolves a trainer by class name, first inside ``nnunetv2`` and then in
each directory ``nnUNet_extTrainer`` lists, importing every module there as a
top-level module and removing those modules again once the search ends. Each
module here holds one name, re-exported from the ``ciliascope`` module that
defines it, so the class nnU-Net finds is the very object that module defines,
and a spawned worker unpickles it from the ``ciliascope`` module.
``ciliascope.training.nnunet.trainer_discovery`` names this directory in the
environment of every nnU-Net process CiliaSCOPE starts.
"""

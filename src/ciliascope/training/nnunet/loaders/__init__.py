"""The data loaders the CiliaSCOPE nnU-Net trainers sample their batches with.

Each derives from the seeded loader in ``trainers.seeded_base``, so every
augmentation worker reseeds from the run seed.
"""

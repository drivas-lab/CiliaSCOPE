"""Train and validate cilium models with nnU-Net.

The training runner exports sample packages in nnU-Net's dataset layout.
CiliaSCOPE trainers can learn auxiliary targets alongside segmentation
and score those predictions on whole validation images.
"""

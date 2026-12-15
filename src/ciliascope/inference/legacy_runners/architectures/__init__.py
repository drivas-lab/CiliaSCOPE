"""Network definition of the nucleus-conditioned cilium model.

``conditioned_cilium_net`` is the multi-head cilium network, conditioned on a
nucleus mask; ``unet`` is the plain encoder-decoder U-Net it uses as its
trunk. Both import torch, so importing this package imports neither.
"""

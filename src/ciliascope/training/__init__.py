"""Train cilium and nucleus models and score them on held-out images.

The Train tab and the ``train`` command share a job definition for nnU-Net
cilium training and Cellpose-SAM nucleus fine-tuning. A nucleus prediction
can also supply the spatial prior for a cilium model.

Importing this package does not load PyTorch.
"""

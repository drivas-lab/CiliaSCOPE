"""Cellpose segmentation training that holds one batch in memory, not the training set.

Cellpose's ``train.train_seg``, given arrays, computes every image's flow targets
and normalised image before the first epoch and keeps all of them in memory. For
a 2032 x 2432 field that is about 140 MB (four float32 flow planes and three
float32 image planes), so the ~200 fields of one nucleus fold need more than
30 GB of RAM. Its file-reading mode (``load_files=False``) would avoid that, but
in Cellpose 4.2 it cannot run: it passes ``channel_axis`` to ``_get_batch``,
which does not accept it, and after dropping images with too few masks it
recounts them from ``train_data``, which is ``None`` in that mode.

:func:`train_seg_streaming` runs the same training with the per-image work done
once and written as uncompressed TIFF under a working folder, and each batch
read back from there, so memory holds one batch. Every step calls the Cellpose
function ``train_seg`` calls, in the same order: flow targets from
``dynamics.labels_to_flows``, diameters from ``utils.diameters`` (floored at
5 px), the ``min_train_masks`` filter, image normalisation through
``train._reshape_norm``, the learning-rate warm-up and decay, the per-epoch
permutation, the augmentation from ``transforms.random_rotate_and_resize``, the
segmentation and class losses, the validation pass, and the checkpoint saves.
With ``seed=0`` the random-number draws are also ``train_seg``'s; a test trains
one network through both and requires identical weights and losses. Only the
fields ``train_seg`` reads during training are written: the normalised image
and flow planes 1-3 (cell probability, Y flow, X flow).
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import tifffile

# Cellpose's train_seg defaults that this training keeps.
_SAVE_EVERY = 100
_SCALE_RANGE = 0.5


def train_seg_streaming(
    net,
    *,
    train_images: Sequence[np.ndarray],
    train_labels: Sequence[np.ndarray],
    val_images: Sequence[np.ndarray],
    val_labels: Sequence[np.ndarray],
    prepared_dir: Path,
    save_path: Path,
    model_name: str,
    n_epochs: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    min_train_masks: int,
    normalize: bool = True,
    seed: int = 0,
) -> tuple[Path, np.ndarray, np.ndarray]:
    """Train in place from disk-backed batches in a new temporary prepared_dir. Train
    bfloat16 networks in float32. Floor diameters at 5 px and exclude training images
    below min_train_masks.

    Seed training permutations with seed + epoch and validation with seed + 42 at
    epoch 5 and every tenth epoch including zero. Warm up over ten epochs. For
    100–300 epochs halve the rate in ten steps over the final 50 epochs, or over the
    final 100 for longer runs.
    """

    import torch
    from cellpose import models
    from cellpose import train as cellpose_train
    from cellpose.transforms import random_rotate_and_resize

    log = logging.getLogger(cellpose_train.__name__)
    device = net.device
    bsize = 256 if net.backbone == "sam_vitl" else 384
    original_net_dtype = net.dtype
    if net.dtype == torch.bfloat16:
        log.info(">>> converting bfloat16 network to float32 for training")
        net.dtype = torch.float32
    normalize_params = {**models.normalize_default, "normalize": bool(normalize)}

    prepared_dir = Path(prepared_dir)
    prepared_dir.mkdir(parents=True)
    try:
        train = _prepare(train_images, train_labels, prepared_dir / "train", device, normalize_params)
        val = (_prepare(val_images, val_labels, prepared_dir / "val", device, normalize_params)
               if len(val_images) else None)
        return _train(net, train, val, save_path=Path(save_path), model_name=model_name,
                      n_epochs=n_epochs, learning_rate=learning_rate, weight_decay=weight_decay,
                      batch_size=batch_size, min_train_masks=min_train_masks, bsize=bsize,
                      original_net_dtype=original_net_dtype, log=log,
                      random_rotate_and_resize=random_rotate_and_resize,
                      loss_seg=cellpose_train._loss_fn_seg, loss_class=cellpose_train._loss_fn_class,
                      seed=int(seed))
    finally:
        shutil.rmtree(prepared_dir, ignore_errors=True)


class _Prepared:
    """One split's prepared fields: image and flow files, diameters and mask counts.

    A single-channel field becomes three image planes, two of them zeros; only
    the planes holding a nonzero bit are written, and the rest are restored as
    zeros on reading, which gives back the same bytes. Diameters are in
    pixels, floored at 5.
    """

    def __init__(self, images: list[Path], image_planes: list[tuple[tuple[int, ...], tuple[int, ...]]],
                 flows: list[Path], diameters: np.ndarray, n_masks: np.ndarray):
        self.images = images
        self.image_planes = image_planes
        self.flows = flows
        self.diameters = diameters
        self.n_masks = n_masks

    def keep(self, indices: np.ndarray) -> "_Prepared":
        return _Prepared([self.images[i] for i in indices], [self.image_planes[i] for i in indices],
                         [self.flows[i] for i in indices], self.diameters[indices], self.n_masks[indices])

    def batch(self, indices) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return ([self._image(i) for i in indices], [tifffile.imread(self.flows[i]) for i in indices])

    def _image(self, i: int) -> np.ndarray:
        shape, written = self.image_planes[i]
        image = np.zeros(shape, dtype=np.float32)
        if written:
            image[list(written)] = tifffile.imread(self.images[i]).reshape((len(written), *shape[1:]))
        return image


def _prepare(images, labels, folder: Path, device, normalize_params) -> _Prepared:
    from cellpose import dynamics, utils
    from cellpose import train as cellpose_train

    if len(images) != len(labels):
        raise ValueError(f"{len(images)} images but {len(labels)} label images")
    folder.mkdir(parents=True)
    image_files, image_planes, flow_files = [], [], []
    diameters = np.zeros(len(images))
    n_masks = np.zeros(len(images))
    for k in range(len(images)):
        flows = dynamics.labels_to_flows([np.asarray(labels[k])], device=device)[0]
        diameters[k], all_diameters = utils.diameters(flows[0])
        n_masks[k] = len(all_diameters)
        image = cellpose_train._reshape_norm([np.asarray(images[k])], channel_axis=None,
                                             normalize_params=normalize_params)[0]
        if image.dtype != np.float32:
            raise TypeError(f"Cellpose normalisation returned {image.dtype}, expected float32")
        written = tuple(p for p in range(image.shape[0]) if image[p].view(np.uint32).any())
        image_files.append(folder / f"{k:05d}_image.tif")
        image_planes.append((tuple(image.shape), written))
        flow_files.append(folder / f"{k:05d}_flows.tif")
        if written:
            tifffile.imwrite(image_files[-1], np.ascontiguousarray(image[list(written)]),
                             photometric="minisblack")
        tifffile.imwrite(flow_files[-1], np.ascontiguousarray(flows[1:]), photometric="minisblack")
    diameters[diameters < 5] = 5.0
    return _Prepared(image_files, image_planes, flow_files, diameters, n_masks)


def _train(net, train: _Prepared, val: _Prepared | None, *, save_path, model_name, n_epochs, learning_rate,
           weight_decay, batch_size, min_train_masks, bsize, original_net_dtype, log,
           random_rotate_and_resize, loss_seg, loss_class, seed: int = 0):
    import torch

    device = net.device
    if min_train_masks > 0:
        n_remove = int((train.n_masks < min_train_masks).sum())
        if n_remove > 0:
            log.warning(f"{n_remove} train images with number of masks less than min_train_masks "
                        f"({min_train_masks}), removing from train set")
            train = train.keep(np.nonzero(train.n_masks >= min_train_masks)[0])

    net.diam_labels.data = torch.Tensor([train.diameters.mean()]).to(device)
    nimg = len(train.images)
    nimg_test = None if val is None else len(val.images)

    lr = np.linspace(0, learning_rate, 10)
    lr = np.append(lr, learning_rate * np.ones(max(0, n_epochs - 10)))
    if n_epochs > 300:
        lr = lr[:-100]
        for _ in range(10):
            lr = np.append(lr, lr[-1] / 2 * np.ones(10))
    elif n_epochs > 99:
        lr = lr[:-50]
        for _ in range(10):
            lr = np.append(lr, lr[-1] / 2 * np.ones(5))

    log.info(f">>> n_epochs={n_epochs}, n_train={nimg}, n_test={nimg_test}, bsize={bsize}, "
             f"batch_size={batch_size}, nimg_per_epoch={nimg}")
    log.info(f">>> AdamW, learning_rate={learning_rate:0.5f}, weight_decay={weight_decay:0.5f}")
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)

    t0 = time.time()
    filename = save_path / "models" / model_name
    (save_path / "models").mkdir(exist_ok=True)
    log.info(f">>> saving model to {filename}")

    lavg, nsum = 0, 0
    train_losses, test_losses = np.zeros(n_epochs), np.zeros(n_epochs)
    for iepoch in range(n_epochs):
        np.random.seed(int(seed) + iepoch)
        rperm = np.random.permutation(np.arange(0, nimg))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr[iepoch]
        net.train()
        for k in range(0, nimg, batch_size):
            inds = rperm[k:min(k + batch_size, nimg)]
            imgs, lbls = train.batch(inds)
            rsc = np.ones(len(inds), "float32")
            X, lbl = random_rotate_and_resize(imgs, lbls=lbls, rescale=rsc, bsize=bsize,
                                              scale_range=_SCALE_RANGE, device=device)[:2]
            with torch.autocast(device_type=device.type, dtype=net.dtype):
                y = net(X)[0]
            loss = loss_seg(lbl, y, device)
            if y.shape[1] > 3:
                loss += loss_class(lbl, y, class_weights=None)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss = loss.item() * len(X)
            lavg += train_loss
            nsum += len(X)
            train_losses[iepoch] += train_loss
        train_losses[iepoch] /= nimg

        if iepoch == 5 or iepoch % 10 == 0:
            lavgt = 0.0
            if val is not None:
                np.random.seed(int(seed) + 42)
                rperm = np.random.permutation(np.arange(0, nimg_test))
                for ibatch in range(0, len(rperm), batch_size):
                    with torch.no_grad():
                        net.eval()
                        inds = rperm[ibatch:ibatch + batch_size]
                        imgs, lbls = val.batch(inds)
                        rsc = np.ones(len(inds), "float32")
                        X, lbl = random_rotate_and_resize(imgs, lbls=lbls, rescale=rsc,
                                                          scale_range=_SCALE_RANGE, bsize=bsize,
                                                          device=device)[:2]
                        with torch.autocast(device_type=device.type, dtype=net.dtype):
                            y = net(X)[0]
                        loss = loss_seg(lbl, y, device)
                        if y.shape[1] > 3:
                            loss += loss_class(lbl, y, class_weights=None)
                        lavgt += loss.item() * len(X)
                lavgt /= len(rperm)
                test_losses[iepoch] = lavgt
            lavg /= nsum
            log.info(f"{iepoch}, train_loss={lavg:.4f}, test_loss={lavgt:.4f}, LR={lr[iepoch]:.6f}, "
                     f"time {time.time()-t0:.2f}s")
            lavg, nsum = 0, 0

        if iepoch == n_epochs - 1 or (iepoch % _SAVE_EVERY == 0 and iepoch != 0):
            log.info(f"saving network parameters to {filename}")
            net.save_model(filename)

    net.save_model(filename)
    if original_net_dtype != torch.float32:
        log.info(f">>> converting network back to {original_net_dtype} after training")
        net.dtype = original_net_dtype
    return filename, train_losses, test_losses

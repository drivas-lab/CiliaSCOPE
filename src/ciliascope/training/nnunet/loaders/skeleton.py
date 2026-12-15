"""Skeleton-recall loader: stock nnU-Net patch sampling that carries the skeleton target."""

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd

from ciliascope.training.nnunet.trainers.seeded_base import nnUNetDataLoaderSeeded


class nnUNetDataLoaderSkel(nnUNetDataLoaderSeeded):
    """Skeleton-recall loader with seeded workers.

    Extends :class:`~ciliascope.training.nnunet.trainers.seeded_base.nnUNetDataLoaderSeeded`.
    Sampling and cropping are identical to the stock ``nnUNetDataLoader``, so a
    skeleton-recall model draws the same patches as a Dice+CE model under the
    same seed; the only addition is carrying the ``"skel"`` target that
    ``SkeletonTransform`` writes into the augmentation dict through into the
    batch.
    """

    def generate_train_batch(self):
        """Return upstream's batch plus ``"skel"``, a tensor or one tensor per deep-supervision scale.

        Raises
        ------
        RuntimeError
            If the loader has no transform pipeline, so no skeleton target.
        """
        selected_keys = self.get_indices()
        # preallocate output tensors in final patch size and write transformed samples directly
        data_all = None
        seg_all = None
        skel_all = None

        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, i in enumerate(selected_keys):
                    # oversampling foreground will improve stability of model training, especially if many patches are empty
                    # (Lung for example)
                    force_fg = self.get_do_oversample(j)

                    data, seg, seg_prev, properties = self._data.load_case(i)

                    # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
                    # self._data.load_case(i) (see nnUNetDataset.load_case)
                    shape = data.shape[1:]

                    bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])
                    bbox = [[i, j] for i, j in zip(bbox_lbs, bbox_ubs)]

                    data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                    seg_cropped = torch.from_numpy(crop_and_pad_nd(seg, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                    if seg_prev is not None:
                        seg_prev_cropped = torch.from_numpy(crop_and_pad_nd(seg_prev, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                        seg_cropped = torch.cat((seg_cropped, seg_prev_cropped[None]), dim=0)

                    if self.patch_size_was_2d:
                        data_cropped = data_cropped[:, 0]
                        seg_cropped = seg_cropped[:, 0]

                    if self.transforms is not None:
                        transformed = self.transforms(**{'image': data_cropped, 'segmentation': seg_cropped})
                        data_sample = transformed['image']
                        seg_sample = transformed['segmentation']
                        skel_sample = transformed['skel']
                    else:
                        raise RuntimeError('nnUNetDataLoaderSkel requires the SkeletonTransform in its transform '
                                           'pipeline to produce the "skel" target; transforms is None.')

                    if data_all is None:
                        data_all = torch.empty((self.batch_size, *data_sample.shape), dtype=torch.float32)
                    data_all[j] = data_sample

                    if isinstance(seg_sample, list):
                        if seg_all is None:
                            seg_all = [torch.empty((self.batch_size, *s.shape), dtype=s.dtype) for s in seg_sample]
                        for s_idx, s in enumerate(seg_sample):
                            seg_all[s_idx][j] = s
                    else:
                        if seg_all is None:
                            seg_all = torch.empty((self.batch_size, *seg_sample.shape), dtype=seg_sample.dtype)
                        seg_all[j] = seg_sample

                    if isinstance(skel_sample, list):
                        if skel_all is None:
                            skel_all = [torch.empty((self.batch_size, *s.shape), dtype=s.dtype) for s in skel_sample]
                        for s_idx, s in enumerate(skel_sample):
                            skel_all[s_idx][j] = s
                    else:
                        if skel_all is None:
                            skel_all = torch.empty((self.batch_size, *skel_sample.shape), dtype=skel_sample.dtype)
                        skel_all[j] = skel_sample

        return {'data': data_all, 'target': seg_all, 'skel': skel_all, 'keys': selected_keys}

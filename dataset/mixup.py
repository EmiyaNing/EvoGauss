"""OccMixUp: mixed-sample augmentation for dense 3D occupancy.

The 2D mixup operator ``x = lam * x_a + (1 - lam) * x_b`` has a direct
occupancy counterpart only if the *labels* become a distribution, because the
Occ3D grid stores a class index per voxel rather than a real value.  This
module therefore produces

* a blended multi-view / multi-frame image tensor,
* a pair of hard label grids ``(occ_label, occ_label_other)`` plus the blend
  weight ``mix_lambda``,

and leaves the conversion to a soft 18-class target to
``loss/mixup_occupancy_loss.py``.  Keeping the two hard labels (instead of a
dense float target) costs two int64 grids per sample and lets the loss compute

    t(v) = lam * onehot(y_a(v)) + (1 - lam) * onehot(y_b(v))

without materialising ``[18, 200, 200, 16]`` targets.

LiDAR is an input of the GaussianFormer lifter, so image-only blending would
leave the second scene without anchors.  ``OccMixUp`` therefore also mixes the
ego-frame LiDAR: ``subsample`` keeps each point of the dominant scene with
probability ``lam`` and each point of the other scene with ``1 - lam`` (the
expected anchor count stays at one scene), while ``union`` concatenates both
clouds.  ``none`` is kept for ablation.

All coordinates are ego-centric for both scenes, so no pose transform is
required: both samples are already expressed in their own ego frame and the
mix-up identifies the two ego frames, exactly like image-space mixup identifies
the two image lattices.  The camera rig is shared across scenes, hence the
projection matrices of the primary sample remain valid for its images.
"""

from copy import deepcopy

import numpy as np

from . import OPENOCC_DATASET, OPENOCC_TRANSFORMS
from .dataset import NuScenesDataset


@OPENOCC_TRANSFORMS.register_module()
class OccMixUp(object):
    """Blend the current sample with ``results['mixup_other']``.

    The dataset puts the pre-mix dict of the paired sample in
    ``mixup_other`` and the blend weight in ``mix_lambda``.  When the dataset
    decides not to mix, both keys are absent and this transform is a no-op,
    which lets one pipeline serve mixed and clean samples.

    Args:
        mode (str): only ``'soft'`` is implemented.  It performs
            ``lam * img_a + (1 - lam) * img_b``.
        lidar (str): ``'subsample'`` (default), ``'union'`` or ``'none'``.
    """

    def __init__(self, mode='soft', lidar='subsample'):
        if mode != 'soft':
            raise NotImplementedError(
                'OccMixUp currently implements the soft (alpha-blended) mode; '
                'a geometry-gated mode would require a depth-consistent image '
                'mask and is intentionally left out of this reference.')
        if lidar not in ('subsample', 'union', 'none'):
            raise ValueError(f'Unknown lidar mix mode: {lidar}')
        self.mode = mode
        self.lidar = lidar

    def _mix_images(self, images, others, lam):
        if len(images) != len(others):
            raise ValueError(
                f'Cannot mix {len(images)} images with {len(others)} images')
        blended = []
        for image, other in zip(images, others):
            if image.shape != other.shape:
                raise ValueError(
                    f'Image shape mismatch: {image.shape} vs {other.shape}')
            blended.append((lam * image + (1.0 - lam) * other).astype(
                np.float32, copy=False))
        return blended

    def _mix_lidar(self, points, other_points, lam):
        if self.lidar == 'none':
            return points
        if self.lidar == 'union':
            return np.ascontiguousarray(
                np.concatenate([points, other_points], axis=0), dtype=np.float32)
        keep_primary = np.random.rand(points.shape[0]) < lam
        keep_other = np.random.rand(other_points.shape[0]) < (1.0 - lam)
        mixed = np.concatenate(
            [points[keep_primary], other_points[keep_other]], axis=0)
        return np.ascontiguousarray(mixed, dtype=np.float32)

    def __call__(self, results):
        other = results.pop('mixup_other', None)
        if other is None:
            return results

        lam = float(np.asarray(results['mix_lambda']).reshape(-1)[0])
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f'mix_lambda must be in [0, 1], got {lam}')

        results['img'] = self._mix_images(results['img'], other['img'], lam)
        results['lidar_points'] = self._mix_lidar(
            results['lidar_points'], other['lidar_points'], lam)

        label = results['occ_label']
        other_label = other['occ_label']
        if label.shape != other_label.shape:
            raise ValueError(
                f'Label grid mismatch: {label.shape} vs {other_label.shape}')
        results['occ_label_other'] = other_label

        # A per-voxel mask that is valid in only one of the two samples must
        # not contribute that sample's label, so the loss receives both masks.
        if 'occ_loss_mask' in results:
            results['occ_loss_mask_other'] = other.get(
                'occ_loss_mask', results['occ_loss_mask'])
        if 'occ_cam_mask' in other:
            results['occ_cam_mask_other'] = other['occ_cam_mask']
        if 'occ_lidar_mask' in other:
            results['occ_lidar_mask_other'] = other['occ_lidar_mask']
        if 'occ_nonempty_mask' in other:
            results['occ_nonempty_mask_other'] = other['occ_nonempty_mask']

        # A history frame is usable only when both scenes actually have it;
        # padded frames of one scene must not be aggregated as real history.
        if 'image_frame_valid' in results and 'image_frame_valid' in other:
            results['image_frame_valid'] = np.logical_and(
                results['image_frame_valid'], other['image_frame_valid'])

        meta = results.get('mixup_meta', {})
        meta.update(dict(lambda_=lam, lidar=self.lidar))
        results['mixup_meta'] = meta
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(mode={self.mode}, lidar={self.lidar})'


@OPENOCC_DATASET.register_module()
class NuScenesMixUpDataset(NuScenesDataset):
    """``NuScenesDataset`` that occasionally returns one OccMixUp sample.

    Pairing, the shared photometric-free augmentation and the blend weight are
    dataset-level decisions, because the two samples must be resized, cropped
    and flipped with the *same* ``aug_configs``; otherwise the blended pixels
    would come from different camera rays.

    ``other_lidar_history`` defaults to ``0``: the dominant sample (the one
    carrying ``lam >= 0.5``) keeps the full ten-sweep cloud while the secondary
    sample contributes its current sweep.  This halves the extra LiDAR IO and
    keeps the anchor count close to a single sample.  Set it to
    ``num_lidar_history`` when a fully symmetric cloud is required.
    """

    def __init__(self, mixup=None, **kwargs):
        super().__init__(**kwargs)
        self.mixup = mixup
        self.mixup_index = None
        self._scene_indices = None
        if mixup is not None:
            for index, transform in enumerate(self.pipeline):
                if transform.__class__.__name__ == 'OccMixUp':
                    self.mixup_index = index
                    break
            if self.mixup_index is None:
                raise ValueError(
                    'NuScenesMixUpDataset needs an OccMixUp transform in the '
                    'training pipeline')
            transform = self.pipeline[self.mixup_index]
            transform.mode = mixup.get('mode', transform.mode)
            transform.lidar = mixup.get('lidar', transform.lidar)
            if transform.mode != 'soft':
                raise NotImplementedError(
                    f'Unsupported OccMixUp mode: {transform.mode}')
            if transform.lidar not in ('subsample', 'union', 'none'):
                raise ValueError(
                    f'Unsupported OccMixUp lidar mode: {transform.lidar}')
            self.other_lidar_history = int(mixup.get('other_lidar_history', 0))
            names = [item.__class__.__name__ for item in self.pipeline]
            if 'PrepareReactVoxels' in names:
                if self.mixup_index > names.index('PrepareReactVoxels'):
                    raise ValueError(
                        'OccMixUp must run before PrepareReactVoxels, otherwise '
                        'the LiDAR is already voxelized and cannot be mixed')
            self._scene_indices = self._build_scene_indices()

    def _build_scene_indices(self):
        scene_indices = {}
        for index, (scene_token, _) in enumerate(self.keyframes):
            scene_indices.setdefault(scene_token, []).append(index)
        return {token: np.asarray(indices, dtype=np.int64)
                for token, indices in scene_indices.items()}

    def _sample_pair(self, index):
        scene_token = self.keyframes[index][0]
        if len(self._scene_indices) <= 1:
            # A one-scene corpus cannot provide a cross-scene partner.
            same_scene = self._scene_indices.get(scene_token, None)
            if same_scene is None or len(same_scene) < 2:
                return index
            pair = int(same_scene[np.random.randint(len(same_scene))])
            if pair == index:
                pair = int(same_scene[(np.flatnonzero(same_scene == index)[0] + 1)
                                      % len(same_scene)])
            return pair
        cross_scene = np.random.rand() < float(self.mixup.get('p_cross_scene', 0.5))
        same_scene = self._scene_indices.get(scene_token, None)
        if cross_scene or same_scene is None or len(same_scene) < 2:
            pair = np.random.randint(len(self.keyframes))
            # Rejection over ~850 scenes is cheaper than materialising a
            # per-scene exclusion list.
            while self.keyframes[pair][0] == scene_token:
                pair = np.random.randint(len(self.keyframes))
            return int(pair)
        pair = int(same_scene[np.random.randint(len(same_scene))])
        if pair == index:
            pair = int(same_scene[(np.flatnonzero(same_scene == index)[0] + 1)
                                  % len(same_scene)])
        return pair

    def _sample_lambda(self):
        mode = self.mixup.get('lambda_mode', 'dominant')
        if mode == 'beta':
            alpha = float(self.mixup.get('alpha', 0.4))
            lam = float(np.random.beta(alpha, alpha))
            # Beta is symmetric; swapping the pair so that lam >= 0.5 keeps
            # the same distribution while ensuring the dominant scene is the
            # one that receives the full LiDAR history.
            swap = lam < 0.5
            lam = max(lam, 1.0 - lam)
            return lam, bool(swap)
        if mode == 'dominant':
            # Blend weights in [0.5, 1] keep at least half of the sample
            # physically coherent; the random swap makes the dominant scene
            # uniformly distributed between the pair.
            lam = float(np.random.uniform(0.5, 1.0))
            return lam, bool(np.random.rand() < 0.5)
        raise ValueError(f'Unknown mixup lambda_mode: {mode}')

    def _load(self, index, aug_configs=None, stop=None, num_lidar_history=None):
        scene_token, frame_index = self.keyframes[index]
        info = self.scene_infos[scene_token][frame_index]
        # ``get_data_info`` does not mutate ``info``; the deepcopy of the
        # original dataset is kept for callers that later edit the dict.
        input_dict = self.get_data_info(
            deepcopy(info), scene_token=scene_token, frame_index=frame_index,
            num_lidar_history=num_lidar_history)
        if aug_configs is not None:
            input_dict['aug_configs'] = aug_configs
        pipeline = self.pipeline if stop is None else self.pipeline[:stop]
        for transform in pipeline:
            input_dict = transform(input_dict)
        return input_dict

    def _set_clean_pair_keys(self, input_dict):
        input_dict['occ_label_other'] = input_dict['occ_label']
        mask = input_dict.get('occ_loss_mask')
        if mask is not None:
            input_dict['occ_loss_mask_other'] = mask
        input_dict['mix_lambda'] = np.asarray([1.0], dtype=np.float32)

    def __getitem__(self, index):
        aug_configs = (self._sample_augmentation()
                       if self.data_aug_conf is not None else None)
        probability = float(self.mixup.get('prob', 0.5)) if self.mixup else 0.0
        if (not self.test_mode and self.mixup is not None
                and len(self.keyframes) > 1
                and np.random.rand() < probability):
            lam, swap = self._sample_lambda()
            pair = self._sample_pair(index)
            primary, secondary = (pair, index) if swap else (index, pair)
            primary_dict = self._load(
                primary, aug_configs, stop=self.mixup_index,
                num_lidar_history=self.num_lidar_history)
            secondary_dict = self._load(
                secondary, aug_configs, stop=self.mixup_index,
                num_lidar_history=self.other_lidar_history)
            primary_dict['mixup_other'] = secondary_dict
            primary_dict['mix_lambda'] = np.asarray([lam], dtype=np.float32)
            primary_dict['mixup_meta'] = dict(
                primary_index=int(primary), secondary_index=int(secondary),
                swap=bool(swap))
            input_dict = primary_dict
            for transform in self.pipeline[self.mixup_index:]:
                input_dict = transform(input_dict)
        else:
            input_dict = self._load(index, aug_configs)
            self._set_clean_pair_keys(input_dict)
        return {key: input_dict[key] for key in self.return_keys}

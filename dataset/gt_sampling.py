"""Instance-level copy-paste (GT sampling) for dense occupancy.

The augmentation follows the classic LiDAR GT-sampling recipe -- sample objects
from an offline database, place them in the current scene, copy their points
and labels -- and adds the piece that occupancy with cameras needs: a 2-D mask
obtained by projecting the pasted voxels, used to composite the object's
appearance in every camera that sees it.

Design notes
------------
* ``InstanceBank`` reads one directory per class (see
  ``tools/build_occ_gt_bank.py``).  Numeric arrays are memory mapped, patches
  are JPEG blobs decoded on demand, so a 1 GB bank costs a few MB of RAM.
* ``GTBoxPaste`` is a pure transform: ``ResizeCropFlipImage`` must already have
  run (the mask has to live in the network's image space) and
  ``PhotoMetricDistortion`` must run after it (one colour jitter for the whole
  image).  It needs no dataset-level pairing, unlike ``OccMixUp``.
* Label and point copy are exact; the image is re-projected.  Placement is
  *view anchored*: the object is put where the target camera sees it from the
  same bearing and relative heading as the source camera did, which reduces
  the image warp to a similarity and keeps the appearance plausible.  Cameras
  that see the object from another angle get a silhouette fill instead, so the
  six views stay geometrically consistent.
* Pasted cells rewrite ``occ_cam_mask`` with the *target* frame's visibility.
  This is required: ``OPUSSetLoss`` uses ``occ_cam_mask`` as its GT validity
  mask, so stale source-frame visibility would supervise the wrong voxels.

Composing with ``OccMixUp``: run ``OccMixUp`` first, then this transform.  With
``paste_both_labels=True`` the same cells are written into ``occ_label`` and
``occ_label_other``, so the mixed soft target still gives the pasted object
full mass instead of ``lam`` of it.

Reference: ``plans/occ_gt_sampling_design.md``.
"""

import json
import os
import warnings
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

from . import OPENOCC_TRANSFORMS
from . import paste_geometry as geo


# ---------------------------------------------------------------------------
# offline bank
# ---------------------------------------------------------------------------
class InstanceBank(object):
    """Memory-mapped reader for the instance database written by the builder."""

    def __init__(self, root, classes=None, preload=False):
        self.root = root
        index_path = os.path.join(root, 'index.json')
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f'Instance bank index not found: {index_path}. Build it with '
                'tools/build_occ_gt_bank.py first.')
        with open(index_path) as handle:
            index = json.load(handle)
        self.version = index.get('version', 1)
        self.classes = {}
        for class_id, spec in index['classes'].items():
            class_id = int(class_id)
            if classes is not None and class_id not in classes:
                continue
            if spec['count'] <= 0:
                continue
            self.classes[class_id] = _ClassShard(
                os.path.join(root, spec['dir']), spec['count'], class_id,
                preload=preload)
        if not self.classes:
            raise ValueError(
                f'Instance bank {root} has no entries for classes {classes}')

    @property
    def available(self):
        return sorted(self.classes)

    def count(self, class_id):
        return self.classes[class_id].count

    def sample(self, class_id, rng=None, with_image=True, with_points=True):
        rng = np.random if rng is None else rng
        shard = self.classes[class_id]
        return shard.entry(int(rng.randint(shard.count)),
                           with_image=with_image, with_points=with_points)

    def __repr__(self):
        return (f'{self.__class__.__name__}(root={self.root!r}, '
                f'classes={self.available})')


class _ClassShard(object):
    """Lazy view over ``class_XX/*.npy`` and the two blob files."""

    def __init__(self, directory, count, class_id, preload=False):
        self.directory = directory
        self.count = int(count)
        self.class_id = int(class_id)

        def load(name):
            # ``preload`` trades ~320 MB of shared RAM (the workers inherit it
            # through fork) for zero random reads during training, which is
            # what a slow data disk needs.
            path = os.path.join(directory, name)
            return (np.load(path) if preload else np.load(path, mmap_mode='r'))

        self.size_lwh = load('size_lwh.npy')
        self.focal = load('focal.npy')
        self.view = load('view.npy')
        self.patch_ptr = load('patch_ptr.npy')
        self.mask_ptr = load('mask_ptr.npy')
        self.offsets_ptr = load('offsets_ptr.npy')
        self.points_ptr = load('points_ptr.npy')
        self.offsets = load('offsets.npy')
        self.points = load('points.npy')
        if preload:
            self.patch_blob = np.fromfile(os.path.join(directory, 'patch.bin'),
                                          dtype=np.uint8)
            self.mask_blob = np.fromfile(os.path.join(directory, 'mask.bin'),
                                         dtype=np.uint8)
        else:
            self.patch_blob = np.memmap(os.path.join(directory, 'patch.bin'),
                                        dtype=np.uint8, mode='r')
            self.mask_blob = np.memmap(os.path.join(directory, 'mask.bin'),
                                       dtype=np.uint8, mode='r')

    def entry(self, index, with_image=True, with_points=True):
        offsets = np.asarray(self.offsets[
            self.offsets_ptr[index]:self.offsets_ptr[index + 1]])
        if with_points:
            points = np.asarray(self.points[
                self.points_ptr[index]:self.points_ptr[index + 1]])
        else:
            points = np.zeros((0, 4), dtype=np.float32)
        if with_image:
            patch = _decode_bytes(
                self.patch_blob[self.patch_ptr[index]:self.patch_ptr[index + 1]],
                mode='RGB')
            mask = _decode_bytes(
                self.mask_blob[self.mask_ptr[index]:self.mask_ptr[index + 1]],
                mode='L') > 0
        else:
            patch, mask = None, None
        # View layout: bearing, yaw_rel, distance, z_rel, elevation.
        view = dict(zip(('bearing', 'yaw_rel', 'distance', 'z_rel', 'elevation'),
                        (float(v) for v in self.view[index])))
        return dict(class_id=self.class_id,
                    size_lwh=self.size_lwh[index].astype(np.float64),
                    offsets=offsets.astype(np.int64),
                    points=points.astype(np.float32),
                    patch=patch, mask=mask,
                    focal=float(self.focal[index]),
                    view=view)


def _decode_bytes(blob, mode):
    return np.array(Image.open(BytesIO(bytes(blob))).convert(mode))


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------
DEFAULT_CLASS_WEIGHTS = {
    4: 0.28,   # car
    10: 0.10,  # truck
    3: 0.05,   # bus
    9: 0.05,   # trailer
    5: 0.05,   # construction_vehicle
    7: 0.20,   # pedestrian
    2: 0.08,   # bicycle
    6: 0.06,   # motorcycle
    1: 0.08,   # barrier
    8: 0.05,   # traffic_cone
}


@OPENOCC_TRANSFORMS.register_module()
class GTBoxPaste(object):
    """Paste sampled occupancy instances into the current sample (train only).

    Args:
        bank (str): instance-bank directory produced by
            ``tools/build_occ_gt_bank.py``.
        prob (float): per-sample probability of running the augmentation.
        num_objects (tuple): inclusive range for the number of pasted objects.
        class_weights (dict): ``{occ_class_id: weight}``; normalised inside.
        preload (bool): read the bank into RAM at construction instead of
            memory-mapping it.  The workers inherit the array through fork, so
            it costs one copy (~320 MB for the full bank) and removes all
            random reads from the training loop.
        lidar_mode (str): ``'copy_carve'``, ``'copy'`` or ``'none'``.  Use
            ``'copy_carve'`` only when the model consumes ``lidar_points``.
        image_mode (str): ``'patch'`` (default), ``'silhouette'`` or ``'none'``.
        placement (str): must be ``'view'`` for now (see the design doc).
        view_gate_deg (float): cameras whose bearing/heading differ by more
            than this get a silhouette fill instead of the patch.
        max_collision (float): rejected if more than this fraction of the
            pasted cells hits a non-ground, non-free label.
        max_placements (int): hard cap on placement attempts per sample, which
            bounds the worst-case worker latency (rejections cost ~0.8 ms).
        min_distance / max_distance (float): ego range of the placement.
        distance_jitter (tuple): multiplies the ground-solved distance.
        paste_both_labels (bool): also write ``occ_label_other`` when mixup is
            active, so the object keeps full target mass.
        update_loss_mask (bool): also rewrite ``occ_loss_mask`` for the pasted
            cells (needed only for ``train_mask_type='camera'``).  Kept off by
            default because the Occ3D recipe supervises every voxel.
        seed (int | None): private RNG; ``None`` uses ``np.random`` so the
            DataLoader worker seeding still applies.
    """

    def __init__(self, bank, prob=0.5, num_objects=(0, 3), classes=None,
                 class_weights=None, preload=False, lidar_mode='copy_carve',
                 image_mode='patch', placement='view', view_gate_deg=20.0,
                 max_collision=0.02, max_attempts=10, max_object_attempts=2,
                 max_placements=24,
                 min_distance=5.0,
                 max_distance=35.0, distance_jitter=(0.85, 1.25),
                 min_cells=6, min_pixels=48, silhouette_fill=True,
                 fill_max_pixels=4000, min_camera_distance=3.0,
                 color_gain=True, erode_mask=True, paste_both_labels=True,
                 update_loss_mask=False, depth_tolerance=0.5, debug=False,
                 seed=None):
        if placement != 'view':
            raise NotImplementedError(
                "GTBoxPaste currently implements placement='view'; "
                "'free' would need the render mode to keep images consistent.")
        if image_mode not in ('patch', 'silhouette', 'none'):
            raise ValueError(f'Unknown image_mode: {image_mode}')
        if lidar_mode not in ('copy_carve', 'copy', 'none'):
            raise ValueError(f'Unknown lidar_mode: {lidar_mode}')
        weights = dict(DEFAULT_CLASS_WEIGHTS if class_weights is None
                       else class_weights)
        if classes is not None:
            weights = {c: weights.get(c, 0.0) for c in classes}
        weights = {_class_id(c): float(w) for c, w in weights.items() if w > 0}
        self.bank = InstanceBank(bank, classes=set(weights), preload=preload)
        missing = sorted(set(weights) - set(self.bank.classes))
        if missing:
            # A rare class may legitimately have no entry in the bank; the
            # remaining classes are re-normalised below.  An empty bank is
            # already rejected by InstanceBank.
            warnings.warn(f'GTBoxPaste: classes {missing} are not in the bank '
                          f'{bank}; dropping them from the sampling prior')
            weights = {c: w for c, w in weights.items() if c in self.bank.classes}
        self.class_ids = np.array(sorted(weights), dtype=np.int64)
        probability = np.array([weights[c] for c in self.class_ids],
                               dtype=np.float64)
        self.class_probs = probability / probability.sum()

        self.prob = float(prob)
        self.num_objects = tuple(int(v) for v in num_objects)
        self.image_mode = image_mode
        self.lidar_mode = lidar_mode
        self.view_gate = np.deg2rad(float(view_gate_deg))
        self.max_collision = float(max_collision)
        self.max_attempts = int(max_attempts)
        self.max_object_attempts = int(max_object_attempts)
        # Hard cap on placement attempts per sample.  Rejections are cheap but
        # not free (~0.8 ms each), and a crowded frame can otherwise spend
        # 60 x 0.8 ms in the worker while the GPU waits.
        self.max_placements = int(max_placements)
        self.min_distance = float(min_distance)
        self.max_distance = float(max_distance)
        self.distance_jitter = tuple(float(v) for v in distance_jitter)
        self.min_cells = int(min_cells)
        self.min_pixels = int(min_pixels)
        self.silhouette_fill = bool(silhouette_fill)
        self.fill_max_pixels = int(fill_max_pixels)
        self.min_camera_distance = float(min_camera_distance)
        self.color_gain = bool(color_gain)
        self.erode_mask = bool(erode_mask)
        self.paste_both_labels = bool(paste_both_labels)
        self.update_loss_mask = bool(update_loss_mask)
        self.depth_tolerance = float(depth_tolerance)
        self.debug = bool(debug)
        self.rng = np.random if seed is None else np.random.RandomState(seed)

    # -- public API ---------------------------------------------------------
    def __call__(self, results):
        if self.rng.rand() >= self.prob:
            results['paste_meta'] = []
            return results
        if 'occ_label' not in results:
            raise KeyError('GTBoxPaste needs occ_label; put it after '
                           'LoadOccupancyOcc3D in the pipeline')
        if 'img_shape' not in results:
            raise KeyError('GTBoxPaste must run after ResizeCropFlipImage')
        if results['occ_label'].dtype == bool:
            raise TypeError('GTBoxPaste needs semantic occupancy labels; the '
                            'binary-label recipes cannot be pasted into')

        grid = _grid_from_results(results)
        occ = results['occ_label']
        images = results.get('img')
        height, width = results['img_shape'][0][:2]
        camera_positions = np.asarray(results['cam_positions'], dtype=np.float64)
        focal_positions = np.asarray(results['focal_positions'], dtype=np.float64)
        axis = focal_positions - camera_positions
        axis_yaws = np.arctan2(axis[:, 1], axis[:, 0])
        # Multi-frame recipes (React) keep T * num_cams images in ``img``;
        # only the current frame is composited.  The historical frames stay
        # untouched: the object did not exist there, and their camera poses are
        # not in ``cam_positions`` (which the placement needs).
        num_current = int(results.get('num_current_img', len(results['ego2img'])))
        num_current = min(num_current, len(camera_positions), len(results['ego2img']))
        if images is not None:
            images = images[:num_current] if num_current < len(images) else images
        ego2img = [np.asarray(matrix, dtype=np.float64)
                   for matrix in results['ego2img'][:num_current]]
        depth_cache = {}
        # One downsampled cloud for every camera's depth buffer.  The ten-sweep
        # React cloud is ~314k points; projecting it six times dominates the
        # transform.  A 1/8 subsample still fills the buffer (stride-2 grid).
        scene_points = results.get('lidar_points')
        if scene_points is not None and len(scene_points) > 100000:
            scene_points = np.ascontiguousarray(scene_points[::8])

        count = int(self.rng.randint(self.num_objects[0],
                                     self.num_objects[1] + 1))
        budget = [self.max_placements]
        meta = []
        lidar_cells = []
        lidar_points = []
        for _ in range(count):
            # Placement can fail (collision, no ground, occluded everywhere);
            # resample once before giving up on this slot.
            for _ in range(self.max_object_attempts):
                class_id = int(self.rng.choice(self.class_ids, p=self.class_probs))
                entry = self.bank.sample(
                    class_id, self.rng,
                    with_image=self.image_mode != 'none' and images is not None,
                    with_points=self.lidar_mode != 'none')
                placed = self._place(entry, occ, grid, camera_positions,
                                     axis_yaws, budget)
                if placed is None:
                    continue
                centre, yaw, anchor, indices, camera = placed
                if len(indices) < self.min_cells:
                    continue
                cameras = self._camera_masks(
                    results, entry, centre, yaw, indices, camera, grid,
                    ego2img, camera_positions, axis_yaws, depth_cache,
                    scene_points)
                if self.image_mode != 'none' and not cameras['visible'].any():
                    # The occupancy label would change while every camera still
                    # shows the background: exactly the inconsistency this
                    # augmentation must not create.
                    continue
                break
            else:
                continue

            occ[tuple(indices.T)] = class_id
            self._write_other_labels(results, indices, class_id)
            self._update_masks(results, indices, cameras['visible'])

            if images is not None and self.image_mode != 'none':
                self._apply_images(images, entry, centre, yaw, indices, camera,
                                   cameras, camera_positions, axis_yaws)
            if self.lidar_mode != 'none' and 'lidar_points' in results:
                lidar_cells.append(indices)
                lidar_points.append(
                    self._instance_points(entry, yaw, anchor, grid))

            record = dict(class_id=class_id, cells=int(len(indices)),
                          anchor=[int(v) for v in anchor],
                          yaw=float(yaw), camera=int(camera),
                          visible=int(cameras['visible'].sum()))
            if self.debug:
                record['cameras'] = [
                    dict(camera=int(item['camera']),
                         mask=int(item['mask'].sum()),
                         visible=int(item['visible'].sum()),
                         delta_deg=float(np.degrees(item['delta'])),
                         scale=round(float(item['scale']), 3),
                         mode=item.get('mode'))
                    for item in cameras['cameras']]
            meta.append(record)
        if lidar_points:
            # One carve + one concatenation for the whole sample: the ten-sweep
            # cloud is 314k points and a per-object carve would cost ~7 ms each.
            points = np.asarray(results['lidar_points'])
            if self.lidar_mode == 'copy_carve':
                points = geo.carve_lidar(points, np.concatenate(lidar_cells),
                                         grid, margin=0)
            results['lidar_points'] = np.concatenate(
                [points] + lidar_points, axis=0)
        results['paste_meta'] = meta
        return results

    # -- placement ----------------------------------------------------------
    def _place(self, entry, occ, grid, camera_positions, axis_yaws, budget):
        height = entry['size_lwh'][2]
        for _ in range(self.max_attempts):
            if budget[0] <= 0:
                return None
            budget[0] -= 1
            camera = int(self.rng.randint(len(camera_positions)))
            distance = entry['view']['distance'] * float(
                self.rng.uniform(*self.distance_jitter))
            centre, yaw = geo.place_by_view(
                entry['view'], height, ground_z=0.0, distance=distance,
                camera_position=camera_positions[camera],
                axis_yaw=axis_yaws[camera])
            ground = geo.ground_height(occ, grid, centre[0], centre[1])
            if ground is None:
                continue
            centre[2] = ground + 0.5 * height
            if not self.min_distance <= np.linalg.norm(centre[:2]) <= self.max_distance:
                continue
            if np.min(np.linalg.norm(camera_positions - centre[None, :], axis=1)) < \
                    self.min_camera_distance:
                continue
            anchor = grid.indices(centre[None, :])[0]
            # Probe with one cell per source cell first: a rejected attempt is
            # 3x cheaper and, in crowded frames, most attempts are rejected.
            indices = geo.paste_instance(entry['offsets'], anchor, yaw, grid,
                                         fill='center')
            if len(indices) < self.min_cells:
                continue
            if geo.collision_weight(occ, indices) > self.max_collision:
                continue
            if abs(np.sin(2.0 * yaw)) >= 0.1:
                indices = geo.paste_instance(entry['offsets'], anchor, yaw, grid,
                                             fill='corners')
                if geo.collision_weight(occ, indices) > self.max_collision:
                    continue
            return centre, yaw, anchor, indices, camera
        return None

    # -- labels / masks -----------------------------------------------------
    def _write_other_labels(self, results, indices, class_id):
        if self.paste_both_labels and 'occ_label_other' in results:
            results['occ_label_other'][tuple(indices.T)] = class_id

    def _update_masks(self, results, indices, visible_any):
        rows, cols, depths = indices.T
        for key in ('occ_nonempty_mask', 'occ_nonempty_mask_other'):
            if key in results:
                results[key][rows, cols, depths] = True
        if 'occ_cam_mask' in results:
            # Target-frame visibility, not the source frame's.
            results['occ_cam_mask'][rows, cols, depths] = visible_any
        if 'occ_cam_mask_other' in results:
            results['occ_cam_mask_other'][rows, cols, depths] = visible_any
        if self.update_loss_mask and 'occ_loss_mask' in results:
            results['occ_loss_mask'][rows, cols, depths] = visible_any
        if self.lidar_mode != 'none' and 'occ_lidar_mask' in results:
            # Only a pasted cloud gives LiDAR coverage of the new cells.
            results['occ_lidar_mask'][rows, cols, depths] = True

    # -- image --------------------------------------------------------------
    def _camera_masks(self, results, entry, centre, yaw, indices, anchor_camera,
                      grid, ego2img, camera_positions, axis_yaws, depth_cache,
                      scene_points=None):
        """Per-camera masks + visibility, without touching the images yet.

        Returns ``{'visible': [N] bool, 'cameras': [(camera, visible, mask,
        delta, scale), ...]}``.  ``visible`` is the per-cell union over the
        cameras: a pasted cell is "seen" if any camera observes it.
        """
        height, width = results['img_shape'][0][:2]
        centres = grid.centres(indices)
        visible_cells = np.zeros(len(indices), dtype=bool)
        target_view = geo.view_from_axes(centre, yaw,
                                         camera_positions[anchor_camera],
                                         axis_yaws[anchor_camera])
        cameras = []
        for camera in range(len(ego2img)):
            projection = ego2img[camera]
            focal = float(projection[0, 0])
            uv, depth, valid = geo.project_points(projection, centres, (width, height))
            if valid.sum() == 0:
                continue
            mask, object_depth = geo.splat(
                uv[valid], depth[valid],
                geo.voxel_radius_px(depth[valid], focal, grid.resolution),
                (height, width))
            if mask.sum() < self.min_pixels:
                continue
            if camera not in depth_cache:
                depth_cache[camera] = self._scene_depth(
                    projection, (width, height), scene_points)
            visible = geo.visible_mask(mask, object_depth, depth_cache[camera],
                                       tolerance=self.depth_tolerance)
            if visible.sum() < self.min_pixels:
                continue
            rows = np.clip(uv[valid, 1].astype(np.int64), 0, height - 1)
            cols = np.clip(uv[valid, 0].astype(np.int64), 0, width - 1)
            visible_cells[valid] |= visible[rows, cols]

            camera_view = geo.view_from_axes(centre, yaw, camera_positions[camera],
                                             axis_yaws[camera])
            delta = max(abs(_wrap(camera_view['bearing'] - target_view['bearing'])),
                        abs(_wrap(camera_view['yaw_rel'] - target_view['yaw_rel'])))
            distance = float(np.linalg.norm(centre - camera_positions[camera]))
            scale = (focal / max(entry['focal'], 1e-6)) * (
                entry['view']['distance'] / max(distance, 1e-6))
            cameras.append(dict(camera=camera, visible=visible, mask=mask,
                                delta=delta, scale=scale))
        return dict(visible=visible_cells, cameras=cameras, grid=grid)

    def _apply_images(self, images, entry, centre, yaw, indices, anchor_camera,
                      cameras, camera_positions, axis_yaws):
        for camera in cameras['cameras']:
            index = camera['camera']
            if self.image_mode == 'patch' and camera['delta'] <= self.view_gate:
                self._composite(images[index], entry, camera['visible'],
                                camera['mask'], camera['scale'],
                                cameras['grid'].resolution)
                camera['mode'] = 'patch'
            elif camera['visible'].sum() > self.fill_max_pixels:
                # A flat silhouette fill would paint a large monochrome blob;
                # a stretched patch is geometrically wrong but still textured.
                self._composite(images[index], entry, camera['visible'],
                                camera['mask'], camera['scale'],
                                cameras['grid'].resolution, stretch=True)
                camera['mode'] = 'stretch'
            elif self.silhouette_fill:
                self._fill_silhouette(images[index], entry, camera['visible'])
                camera['mode'] = 'fill'

    def _scene_depth(self, projection, image_wh, points):
        width, height = image_wh
        if points is None or len(points) == 0:
            return np.full((height, width), np.inf)
        uv, depth, valid = geo.project_points(projection, points[:, :3], image_wh)
        # 35k LiDAR points: the vectorised buffer is ~6 ms, a Python splat loop
        # over the same points is ~450 ms.
        return geo.depth_buffer(uv[valid], depth[valid], (height, width), stride=2)

    def _composite(self, image, entry, visible, mask, scale, resolution,
                   stretch=False):
        patch = entry['patch']
        patch_mask = entry['mask']
        if self.erode_mask:
            # The voxel-union mask is dilated by half a cell; erode by the
            # projected half cell so the source background rim is not pasted.
            radius = int(round(0.5 * resolution * entry['focal']
                               / max(entry['view']['distance'], 1e-3)))
            radius = min(radius, min(patch_mask.shape) // 4)
            patch_mask = _erode(patch_mask, radius)

        bbox = geo.bbox_of_mask(mask, pad=0)
        if bbox is None:
            return
        destination = (_stretch_rect(bbox) if stretch else
                       _destination_rect(bbox, scale, patch.shape[1],
                                        patch.shape[0]))
        window = _intersect(destination, image.shape[1], image.shape[0])
        if window is None:
            return
        x0, y0, x1, y1, sx, sy = window
        width, height = x1 - x0, y1 - y0
        resized_patch = np.asarray(Image.fromarray(patch).resize(
            (destination[2] - destination[0], destination[3] - destination[1]),
            Image.BILINEAR), dtype=np.float32)
        resized_mask = np.asarray(Image.fromarray(
            (patch_mask * 255).astype(np.uint8)).resize(
                (destination[2] - destination[0], destination[3] - destination[1]),
                Image.NEAREST)) > 0
        patch_pixels = resized_patch[sy:sy + height, sx:sx + width]
        patch_alpha = resized_mask[sy:sy + height, sx:sx + width]

        region = image[y0:y1, x0:x1].astype(np.float32)
        visible_window = visible[y0:y1, x0:x1]
        alpha = patch_alpha & visible_window
        if alpha.sum() < 8:
            return
        if self.color_gain:
            gain = _ring_gain(region, visible_window, patch_pixels, alpha)
            patch_pixels = np.clip(patch_pixels * gain, 0, 255)
        alpha = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(2.0)), dtype=np.float32) / 255.0
        image[y0:y1, x0:x1] = np.clip(
            region * (1 - alpha[..., None]) + patch_pixels * alpha[..., None],
            0, 255).astype(image.dtype)

    def _fill_silhouette(self, image, entry, visible):
        bbox = geo.bbox_of_mask(visible, pad=2)
        if bbox is None:
            return
        x0, y0, x1, y1 = bbox[0], bbox[1], bbox[2] + 1, bbox[3] + 1
        region = image[y0:y1, x0:x1].astype(np.float32)
        alpha = np.asarray(Image.fromarray(
            (visible[y0:y1, x0:x1] * 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0
        color = _foreground_mean(entry)
        image[y0:y1, x0:x1] = np.clip(
            region * (1 - alpha[..., None]) + color * alpha[..., None],
            0, 255).astype(image.dtype)

    # -- lidar --------------------------------------------------------------
    def _instance_points(self, entry, yaw, anchor, grid):
        """The instance cloud, rotated and translated into the ego frame."""
        rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                             [np.sin(yaw), np.cos(yaw), 0.0],
                             [0.0, 0.0, 1.0]])
        origin = grid.centres(anchor[None, :])[0]
        pasted = (rotation @ entry['points'][:, :3].T).T + origin
        if entry['points'].shape[1] > 3:
            intensity = entry['points'][:, 3:4]
        else:
            intensity = np.ones((len(pasted), 1), dtype=np.float32)
        return np.concatenate([pasted, intensity], axis=1).astype(np.float32)

    def __getstate__(self):
        # ``np.random`` is the module itself when seed is None, and modules are
        # not picklable.  Dropping it lets the dataset survive a spawn-style
        # DataLoader worker; the worker's global RNG is used instead.
        state = self.__dict__.copy()
        if state.get('rng') is np.random:
            state['rng'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.__dict__.get('rng') is None:
            self.rng = np.random

    def __repr__(self):
        return (f'{self.__class__.__name__}(prob={self.prob}, '
                f'classes={self.class_ids.tolist()}, '
                f'image={self.image_mode}, lidar={self.lidar_mode})')


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _class_id(key):
    """Accept ``4`` or ``'car'`` as a class key."""
    if isinstance(key, str):
        if key not in geo.OCC_CLASS_NAMES:
            raise ValueError(f'Unknown occupancy class name: {key!r}')
        return geo.OCC_CLASS_NAMES.index(key)
    return int(key)


def _grid_from_results(results):
    xyz = results.get('occ_xyz')
    if xyz is None:
        spec = results.get('static_occ_grid')
        if spec is None:
            raise KeyError('GTBoxPaste needs occ_xyz (or static_occ_grid) to '
                           'infer the occupancy grid')
        origin = np.asarray(spec['origin'], dtype=np.float64)
        shape = np.asarray(spec['shape'], dtype=np.int64)
        resolution = float(spec['resolution'])
        pc_range = np.concatenate([origin, origin + shape * resolution])
        return geo.OccGrid(pc_range, tuple(shape.tolist()), resolution)
    xyz = np.asarray(xyz)
    resolution = float(xyz[1, 0, 0, 0] - xyz[0, 0, 0, 0])
    origin = xyz[0, 0, 0, :3] - 0.5 * resolution
    pc_range = np.concatenate([origin,
                               origin + np.asarray(xyz.shape[:3]) * resolution])
    return geo.OccGrid(pc_range, xyz.shape[:3], resolution)


def _destination_rect(bbox, scale, patch_width, patch_height):
    """Full destination rect (may extend past the image), centred on ``bbox``."""
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    width = max(2, int(round(scale * patch_width)))
    height = max(2, int(round(scale * patch_height)))
    x0 = int(round(cx - 0.5 * width))
    y0 = int(round(cy - 0.5 * height))
    return x0, y0, x0 + width, y0 + height


def _stretch_rect(bbox):
    """Destination rect equal to the mask bbox (aspect is not preserved)."""
    return bbox[0], bbox[1], bbox[2] + 1, bbox[3] + 1


def _intersect(rect, image_width, image_height):
    """``(x0, y0, x1, y1, src_x, src_y)`` of ``rect`` clipped to the image."""
    x0, y0, x1, y1 = rect
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(image_width, x1), min(image_height, y1)
    if cx1 - cx0 < 2 or cy1 - cy0 < 2:
        return None
    return cx0, cy0, cx1, cy1, cx0 - x0, cy0 - y0


def _ring_gain(region, visible, patch_pixels, alpha, low=0.75, high=1.35):
    """Match the patch brightness to the ring around the silhouette."""
    grown = np.asarray(Image.fromarray((visible * 255).astype(np.uint8)).filter(
        ImageFilter.MaxFilter(9))) > 0
    ring = visible & ~grown
    if ring.sum() < 16:
        return 1.0
    source = patch_pixels[alpha].mean(axis=0) + 1e-3
    target = region[ring].mean(axis=0) + 1e-3
    return float(np.clip(np.mean(target / source), low, high))


def _erode(mask, radius):
    """Binary erosion by ``radius`` pixels without a (2r+1)^2 rank filter.

    ``PIL.ImageFilter.MinFilter(51)`` on a 300x200 patch is ~50 ms, which made
    the whole transform 4x slower than everything else combined.  A block-wise
    ``all`` over ``radius x radius`` tiles is O(n) and erodes the same amount
    up to the tile grid.
    """
    radius = int(radius)
    if radius <= 0:
        return mask
    if radius <= 2:
        return np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(
            ImageFilter.MinFilter(2 * radius + 1))) > 0
    height, width = mask.shape
    rows, cols = height // radius, width // radius
    if rows < 2 or cols < 2:
        return mask
    blocks = mask[:rows * radius, :cols * radius].reshape(
        rows, radius, cols, radius)
    eroded = blocks.all(axis=(1, 3))
    out = np.zeros_like(mask)
    out[:rows * radius, :cols * radius] = np.repeat(
        np.repeat(eroded, radius, axis=0), radius, axis=1)
    return out


def _foreground_mean(entry):
    if 'mean_color' not in entry:
        pixels = entry['patch'][entry['mask']]
        entry['mean_color'] = (pixels.mean(axis=0) if len(pixels)
                               else np.array([128.0, 128.0, 128.0]))
    return entry['mean_color'].reshape(1, 1, 3)


def _wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

"""Build the instance bank used by ``dataset.gt_sampling.GTBoxPaste``.

One entry per nuScenes instance, taken from the first keyframe where the object
is large enough, sufficiently visible and has enough LiDAR returns.  Each entry
stores

* ``offsets``   occupied cells of the instance in the *anchor* lattice frame
                (integer offsets, so a yaw = 0 copy is exact),
* ``points``    the LiDAR returns inside the box, in the anchor frame
                (x, y, z, intensity),
* ``patch``     the RGB crop of the best source camera around the projected
                voxel mask (JPEG),
* ``mask``      that mask (PNG),
* ``view``      bearing / relative heading / distance / height / elevation of
                the object in the chosen camera, used for view-anchored
                placement at training time,
* ``focal``     the source camera focal length (the paste scale needs it).

Layout (all arrays are memory-mappable, so training reads a few MB)::

    bank/
      index.json
      class_04/
        size_lwh.npy  focal.npy  view.npy
        patch_ptr.npy mask_ptr.npy offsets_ptr.npy points_ptr.npy
        offsets.npy   points.npy
        patch.bin     mask.bin          # raw bytes, np.memmap in the loader

Usage::

    python3 tools/build_occ_gt_bank.py \
        --imageset data/nuscenes_cam/nuscenes_infos_train_sweeps_occ.pkl \
        --out data/gt_bank/nuscenes_occ_train

    # quick smoke bank
    python3 tools/build_occ_gt_bank.py \
        --imageset data/nuscenes_cam/nuscenes_infos_val_sweeps_occ.pkl \
        --out data/gt_bank/nuscenes_occ_val_smoke --max-frames 60

Only numpy, Pillow and the nuScenes/Occ3D files are needed; the training stack
(torch / mmengine) is not imported.
"""

import argparse
import importlib.util
import json
import os
import pickle
import time

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
PC_RANGE = (-40.0, -40.0, -1.0, 40.0, 40.0, 5.4)
GRID_SHAPE = (200, 200, 16)
RESOLUTION = 0.4


def _load_geometry():
    path = os.path.join(REPO, 'dataset/paste_geometry.py')
    spec = importlib.util.spec_from_file_location('paste_geometry', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


geo = _load_geometry()
GRID = geo.OccGrid(PC_RANGE, GRID_SHAPE, RESOLUTION)


def quat_to_matrix(quaternion):
    w, x, y, z = quaternion
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = quat_to_matrix(pose['rotation'])
    matrix[:3, 3] = pose['translation']
    return matrix


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------
class Metadata(object):
    def __init__(self, data_root):
        root = os.path.join(data_root, 'v1.0-trainval')
        categories = {item['token']: item['name']
                      for item in json.load(open(os.path.join(root, 'category.json')))}
        self.category = {item['token']: categories[item['category_token']]
                         for item in json.load(open(os.path.join(root, 'instance.json')))}
        self.annotations = {item['token']: item
                            for item in json.load(open(os.path.join(root, 'sample_annotation.json')))}

    def class_of(self, annotation):
        name = self.category[annotation['instance_token']]
        return geo.CATEGORY_TO_OCC_CLASS.get(name), name


def camera_matrices(info):
    """Raw ``ego2img`` and ``ego2cam`` per camera (no image augmentation)."""
    ego2global = pose_matrix(info['data']['LIDAR_TOP']['pose'])
    ego2img, ego2cam, focal = [], [], []
    for camera in CAMS:
        entry = info['data'][camera]
        intrinsic = np.eye(4)
        intrinsic[:3, :3] = entry['calib']['camera_intrinsic']
        cam2ego = np.eye(4)
        cam2ego[:3, :3] = quat_to_matrix(entry['calib']['rotation'])
        cam2ego[:3, 3] = entry['calib']['translation']
        img2ego = ego2global @ cam2ego @ np.linalg.inv(intrinsic)
        ego2img.append(np.linalg.inv(img2ego) @ ego2global)
        ego2cam.append(np.linalg.inv(cam2ego))
        focal.append(float(intrinsic[0, 0]))
    return ego2img, ego2cam, focal


def lidar_in_ego(info, data_root):
    path = os.path.join(data_root, info['data']['LIDAR_TOP']['filename'])
    raw = np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :4]
    lidar2ego = np.eye(4)
    lidar2ego[:3, :3] = quat_to_matrix(info['data']['LIDAR_TOP']['calib']['rotation'])
    lidar2ego[:3, 3] = info['data']['LIDAR_TOP']['calib']['translation']
    points = (lidar2ego @ np.concatenate(
        [raw[:, :3], np.ones((len(raw), 1))], 1).T).T[:, :3]
    return np.concatenate([points, raw[:, 3:4]], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------
class BankWriter(object):
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.stats = {}
        self._handles = {}

    def _class_dir(self, class_id):
        directory = os.path.join(self.root, f'class_{class_id:02d}')
        os.makedirs(directory, exist_ok=True)
        return directory

    def add(self, class_id, size_lwh, offsets, points, patch, mask,
            focal, view):
        directory = self._class_dir(class_id)
        stats = self.stats.setdefault(class_id, dict(
            count=0, size_lwh=[], focal=[], view=[],
            offsets=[], points=[], patch_ptr=[0], mask_ptr=[0],
            offsets_ptr=[0], points_ptr=[0], patch_bytes=0, mask_bytes=0,
            cells=0, points_n=0))
        handles = self._handles.get(class_id)
        if handles is None:
            handles = dict(
                patch=open(os.path.join(directory, 'patch.bin'), 'wb'),
                mask=open(os.path.join(directory, 'mask.bin'), 'wb'))
            self._handles[class_id] = handles
        handles['patch'].write(patch)
        handles['mask'].write(mask)
        stats['patch_ptr'].append(stats['patch_ptr'][-1] + len(patch))
        stats['mask_ptr'].append(stats['mask_ptr'][-1] + len(mask))
        stats['patch_bytes'] += len(patch)
        stats['mask_bytes'] += len(mask)
        stats['offsets'].append(offsets.astype(np.int8))
        stats['points'].append(points.astype(np.float16))
        stats['offsets_ptr'].append(stats['offsets_ptr'][-1] + len(offsets))
        stats['points_ptr'].append(stats['points_ptr'][-1] + len(points))
        stats['size_lwh'].append(np.asarray(size_lwh, dtype=np.float32))
        stats['focal'].append(float(focal))
        stats['view'].append(np.asarray(view, dtype=np.float32))
        stats['count'] += 1
        stats['cells'] += len(offsets)
        stats['points_n'] += len(points)

    def close(self):
        index = dict(version=1, grid=dict(pc_range=list(PC_RANGE),
                                         shape=list(GRID_SHAPE),
                                         resolution=RESOLUTION),
                     classes={})
        for class_id, stats in sorted(self.stats.items()):
            if stats['count'] == 0:
                continue
            directory = self._class_dir(class_id)
            handles = self._handles[class_id]
            handles['patch'].close()
            handles['mask'].close()
            np.save(os.path.join(directory, 'size_lwh.npy'),
                    np.stack(stats['size_lwh']))
            np.save(os.path.join(directory, 'focal.npy'),
                    np.asarray(stats['focal'], dtype=np.float32))
            np.save(os.path.join(directory, 'view.npy'),
                    np.stack(stats['view']).astype(np.float32))
            np.save(os.path.join(directory, 'patch_ptr.npy'),
                    np.asarray(stats['patch_ptr'], dtype=np.int64))
            np.save(os.path.join(directory, 'mask_ptr.npy'),
                    np.asarray(stats['mask_ptr'], dtype=np.int64))
            np.save(os.path.join(directory, 'offsets_ptr.npy'),
                    np.asarray(stats['offsets_ptr'], dtype=np.int64))
            np.save(os.path.join(directory, 'points_ptr.npy'),
                    np.asarray(stats['points_ptr'], dtype=np.int64))
            np.save(os.path.join(directory, 'offsets.npy'),
                    np.concatenate(stats['offsets']))
            np.save(os.path.join(directory, 'points.npy'),
                    np.concatenate(stats['points']))
            index['classes'][str(class_id)] = dict(
                count=int(stats['count']), dir=f'class_{class_id:02d}',
                cells=int(stats['cells']), points=int(stats['points_n']),
                patch_mb=round(stats['patch_bytes'] / 1e6, 1),
                mask_mb=round(stats['mask_bytes'] / 1e6, 1),
                name=geo.OCC_CLASS_NAMES[class_id])
        with open(os.path.join(self.root, 'index.json'), 'w') as handle:
            json.dump(index, handle, indent=1)
        return index


# ---------------------------------------------------------------------------
# instance extraction
# ---------------------------------------------------------------------------
def _camera_mask(centres, ego2img, focal, image_wh, margin=2):
    """Local mask, depth buffer and bbox of the instance in one camera."""
    uv, depth, valid = geo.project_points(ego2img, centres, image_wh)
    if valid.sum() == 0:
        return None
    radius = geo.voxel_radius_px(depth[valid], focal, RESOLUTION)
    bbox = geo.projected_bbox(uv[valid], radius, image_wh, margin=margin)
    if bbox is None:
        return None
    mask, zbuffer = geo.splat_window(uv[valid], depth[valid], radius, bbox)
    if mask.sum() == 0:
        return None
    width, height = image_wh
    clipped = (bbox[0] <= 1 or bbox[1] <= 1
               or bbox[2] >= width - 2 or bbox[3] >= height - 2)
    return dict(mask=mask, depth=zbuffer, bbox=bbox,
                area=int(mask.sum()), clipped=clipped)


def _occlusion(candidate, points, ego2img, image_wh, tolerance=0.4):
    """Fraction of the mask whose pixels are behind a LiDAR return."""
    if points is None or len(points) == 0:
        return 0.0
    bbox = candidate['bbox']
    uv, depth, valid = geo.project_points(ego2img, points[:, :3], image_wh)
    inside = (valid & (uv[:, 0] >= bbox[0]) & (uv[:, 0] <= bbox[2])
              & (uv[:, 1] >= bbox[1]) & (uv[:, 1] <= bbox[3]))
    if inside.sum() == 0:
        return 0.0
    radius = np.full(int(inside.sum()), 3.0)
    _, scene_depth = geo.splat_window(uv[inside], depth[inside], radius, bbox)
    visible = geo.visible_mask(candidate['mask'], candidate['depth'],
                               scene_depth, tolerance)
    return float(1.0 - visible.sum() / max(candidate['mask'].sum(), 1))


def build(args):
    data_root = args.data_root
    metadata = Metadata(data_root)
    with open(args.imageset, 'rb') as handle:
        info = pickle.load(handle)
    infos, frames = info['infos'], info['metadata']
    if args.max_frames:
        frames = frames[:args.max_frames]

    writer = BankWriter(args.out)
    seen = set()
    image_cache = {}
    started = time.time()
    accepted = rejected = 0
    reasons = {}
    for frame_index, (scene, index) in enumerate(frames):
        if frame_index % 200 == 0:
            elapsed = time.time() - started
            print(f'[{frame_index}/{len(frames)}] accepted={accepted} '
                  f'elapsed={elapsed / 60:.1f}min', flush=True)
        entry = infos[scene][index]
        if not entry.get('occ_path'):
            continue
        labels_path = os.path.join(args.occ_root, entry['occ_path'])
        if not os.path.exists(labels_path):
            continue
        semantics = np.load(labels_path)['semantics']
        ego2img, ego2cam, focals = camera_matrices(entry)
        global2ego = np.linalg.inv(pose_matrix(entry['data']['LIDAR_TOP']['pose']))
        points = None
        image_cache.clear()
        for token in entry.get('anns', []):
            annotation = metadata.annotations.get(token)
            if annotation is None:
                continue
            if annotation['instance_token'] in seen:
                continue
            class_id, name = metadata.class_of(annotation)
            if class_id is None or class_id in args.skip_classes:
                continue
            if annotation['num_lidar_pts'] < args.min_lidar_pts:
                continue
            box = global2ego @ pose_matrix(dict(
                rotation=annotation['rotation'],
                translation=annotation['translation']))
            size = annotation['size']
            size_lwh = (float(size[1]), float(size[0]), float(size[2]))
            crop = geo.crop_instance(semantics, box, size_lwh, class_id, GRID)
            if len(crop['indices']) < args.min_cells:
                reasons['few_cells'] = reasons.get('few_cells', 0) + 1
                continue
            centres = GRID.centres(crop['indices'])
            candidates = []
            for camera in range(len(CAMS)):
                candidate = _camera_mask(centres, ego2img[camera],
                                         focals[camera], (1600, 900))
                if candidate is None or candidate['clipped']:
                    continue
                candidate['camera'] = camera
                candidates.append(candidate)
            if not candidates:
                rejected += 1
                reasons['clipped'] = reasons.get('clipped', 0) + 1
                continue
            candidates.sort(key=lambda item: -item['area'])
            chosen = None
            for candidate in candidates[:args.max_candidates]:
                if points is None:
                    points = lidar_in_ego(entry, data_root)
                occlusion = _occlusion(candidate, points,
                                       ego2img[candidate['camera']], (1600, 900))
                if occlusion <= args.max_occlusion:
                    candidate['occlusion'] = occlusion
                    chosen = candidate
                    break
            if chosen is None:
                rejected += 1
                reasons['occluded'] = reasons.get('occluded', 0) + 1
                continue
            camera = chosen['camera']
            mask, bbox = chosen['mask'], chosen['bbox']
            pad = args.patch_pad
            x0 = max(0, bbox[0] - pad)
            y0 = max(0, bbox[1] - pad)
            x1 = min(1599, bbox[2] + pad)
            y1 = min(899, bbox[3] + pad)
            path = os.path.join(data_root, entry['data'][CAMS[camera]]['filename'])
            image = image_cache.get(path)
            if image is None:
                image = np.array(Image.open(path).convert('RGB'))
                image_cache[path] = image
            patch = image[y0:y1 + 1, x0:x1 + 1]
            mx0 = bbox[0] - x0
            my0 = bbox[1] - y0
            patch_mask = np.zeros(patch.shape[:2], dtype=bool)
            patch_mask[my0:my0 + mask.shape[0], mx0:mx0 + mask.shape[1]] = mask
            if patch_mask.sum() < args.min_pixels:
                rejected += 1
                reasons['few_pixels'] = reasons.get('few_pixels', 0) + 1
                continue

            yaw = geo.yaw_from_matrix(box)
            anchor = crop['anchor']
            origin = GRID.centres(anchor[None, :])[0]
            local_points = points.copy()
            local_points[:, :3] -= origin
            rotation = np.array([[np.cos(-yaw), -np.sin(-yaw), 0.0],
                                 [np.sin(-yaw), np.cos(-yaw), 0.0],
                                 [0.0, 0.0, 1.0]])
            local_points[:, :3] = (rotation @ local_points[:, :3].T).T
            half = np.asarray(size_lwh) / 2 + 0.1
            inside = np.all(np.abs(local_points[:, :3]) <= half, axis=1)
            local_points = local_points[inside]
            if len(local_points) < args.min_points:
                rejected += 1
                reasons['few_points'] = reasons.get('few_points', 0) + 1
                continue

            view = geo.view_state(box[:3, 3], yaw, ego2cam[camera])
            writer.add(
                class_id=class_id, size_lwh=size_lwh, offsets=crop['offsets'],
                points=local_points, patch=_encode_jpeg(patch),
                mask=_encode_png(patch_mask), focal=focals[camera],
                view=(view['bearing'], view['yaw_rel'], view['distance'],
                      view['z_rel'], view['elevation']))
            seen.add(annotation['instance_token'])
            accepted += 1
    index = writer.close()
    elapsed = time.time() - started
    print(f'done: {accepted} instances, {rejected} rejected, '
          f'{elapsed / 60:.1f} min -> {args.out}')
    print('rejections:', reasons)
    print(json.dumps(index['classes'], indent=1))
    return index


def _encode_jpeg(patch):
    from io import BytesIO
    buffer = BytesIO()
    Image.fromarray(patch).save(buffer, format='JPEG', quality=92)
    return buffer.getvalue()


def _encode_png(mask):
    from io import BytesIO
    buffer = BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8), mode='L').save(
        buffer, format='PNG', optimize=False)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imageset', default=os.path.join(
        REPO, 'data/nuscenes_cam/nuscenes_infos_train_sweeps_occ.pkl'))
    parser.add_argument('--data-root', default=os.path.join(REPO, 'data/nuscenes'))
    parser.add_argument('--occ-root', default=os.path.join(REPO, 'data/occ3d'))
    parser.add_argument('--out', default=os.path.join(
        REPO, 'data/gt_bank/nuscenes_occ_train'))
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--min-lidar-pts', type=int, default=5)
    parser.add_argument('--min-cells', type=int, default=6)
    parser.add_argument('--min-pixels', type=int, default=256)
    parser.add_argument('--min-points', type=int, default=4)
    parser.add_argument('--patch-pad', type=int, default=8)
    parser.add_argument('--max-candidates', type=int, default=3)
    parser.add_argument('--max-occlusion', type=float, default=0.35)
    parser.add_argument('--skip-classes', type=int, nargs='*', default=(0, 11, 12, 13, 14, 15, 16))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    build(args)


if __name__ == '__main__':
    main()

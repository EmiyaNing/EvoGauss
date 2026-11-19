"""Geometry primitives for occupancy copy-paste (GT-sampling) augmentation.

The module is deliberately **numpy-only** so that the geometry can be unit
tested without torch / mmengine / CUDA.  The mmengine ``OpenOcc`` transform in
:mod:`dataset.gt_sampling` is a thin wrapper around these functions.

Coordinate conventions (identical to the Occ3D recipe used by this repo)
-----------------------------------------------------------------------
* ``ego`` frame: x forward, y left, z up.  Its origin sits on the ground
  plane, i.e. ``ego_pose`` in the infos has ``z = 0`` and the LiDAR/CAMERA
  calibration translations carry the 1.5--1.9 m sensor heights.  This is the
  frame of ``occ_label``, ``occ_xyz``, ``lidar_points`` and ``projection_mat``.
* occupancy grid: ``(i, j, k)`` cell centre is
  ``pc_range[:3] + (idx + 0.5) * resolution``; ``17`` is the free/empty class.
* image space: pixels ``(u, v)`` of the **augmented** image, i.e. after
  ``ResizeCropFlipImage``; ``projection_mat`` (``ego2img``) already contains
  the affine augmentation.  ``u = q0/q2``, ``v = q1/q2``.

Why the 3D -> 2D mask matters
-----------------------------
A pasted object is a sparse set of *occupied voxels*, not a box.  Projecting
those voxels gives the exact silhouette that the occupancy label claims, so
the 2D mask is the only thing that keeps image and label consistent.  The
mask is also the place where visibility is decided: a voxel that is behind an
existing surface must not overwrite the pixel in front of it (z-buffer test),
and a voxel that is outside every frustum must not be treated as "seen".

What the mask does *not* solve
------------------------------
It tells you **where** the object lands; it does not tell you **what the
object looks like from the new viewpoint**.  A single source view is a
projection, so re-projecting it to a different bearing/heading is only valid
for small viewpoint changes.  :func:`place_by_view` therefore inverts the
problem: given a sampled source view, it returns the placement that
*reproduces* that view in the target camera (same bearing, same relative
heading, ground contact).  For that placement the correct image warp is a
similarity about the object's projected centre, see
:func:`similarity_about_point`.
"""

import numpy as np

#: nuScenes-lidar 17-class order used by Occ3D (17 = free).
OCC_CLASS_NAMES = (
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation',
)
FREE = 17
#: Classes that are ground-like; a pasted object may sit on them.
GROUND_CLASSES = (11, 12, 13, 14)

#: nuScenes category -> Occ3D class.  ``None`` means "do not paste".
#: The table was checked against the actual ``labels.npz`` semantics of this
#: dataset (majority vote inside every annotation box, see the design doc);
#: the emergency vehicles are stored as ``others`` by the Occ3D pre-processing,
#: so pasting them would only add an unlabelled blob.
CATEGORY_TO_OCC_CLASS = {
    'vehicle.car': 4,
    'vehicle.truck': 10,
    'vehicle.bus.rigid': 3,
    'vehicle.bus.bendy': 3,
    'vehicle.trailer': 9,
    'vehicle.construction': 5,
    'vehicle.bicycle': 2,
    'vehicle.motorcycle': 6,
    'human.pedestrian.adult': 7,
    'human.pedestrian.child': 7,
    'human.pedestrian.construction_worker': 7,
    'human.pedestrian.police_officer': 7,
    'human.pedestrian.personal_mobility': 7,
    'human.pedestrian.stroller': 7,
    'human.pedestrian.wheelchair': 7,
    'movable_object.barrier': 1,
    'movable_object.trafficcone': 8,
    'vehicle.emergency.police': None,
    'vehicle.emergency.ambulance': None,
    'movable_object.pushable_pullable': None,
    'movable_object.debris': None,
    'static_object.bicycle_rack': None,
    'animal': None,
}


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------
class OccGrid(object):
    """Small dense-grid helper (no validation of the label tensor)."""

    def __init__(self, pc_range, shape, resolution):
        self.pc_range = np.asarray(pc_range, dtype=np.float64).reshape(6)
        self.shape = np.asarray(shape, dtype=np.int64).reshape(3)
        self.resolution = float(resolution)

    @property
    def pc_min(self):
        return self.pc_range[:3]

    def centres(self, indices):
        """``(N, 3)`` integer indices -> ``(N, 3)`` cell centres."""
        indices = np.asarray(indices)
        return indices * self.resolution + self.pc_min + 0.5 * self.resolution

    def indices(self, points):
        """``(N, 3)`` metric points -> nearest cell indices (may be outside)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return np.floor((points - self.pc_min) / self.resolution).astype(np.int64)

    def contains(self, indices):
        indices = np.asarray(indices)
        return np.all((indices >= 0) & (indices < self.shape[None, :]), axis=-1)

    def flat_index(self, indices):
        i = np.asarray(indices)
        return np.ravel_multi_index(
            (i[..., 0], i[..., 1], i[..., 2]), tuple(self.shape.tolist()))


# ---------------------------------------------------------------------------
# boxes
# ---------------------------------------------------------------------------
def yaw_from_matrix(matrix):
    """Z-yaw of a rigid transform (nuScenes annotations are yaw-only)."""
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def box_matrix(centre, yaw, size_lwh):
    """``box <- ego`` transform.  ``x`` = length, ``y`` = width, ``z`` = up."""
    c, s = np.cos(yaw), np.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    matrix[:3, 3] = np.asarray(centre, dtype=np.float64).reshape(3)
    return matrix


def box_corners(size_lwh):
    """``(8, 3)`` corners in the box frame."""
    length, width, height = size_lwh
    signs = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
                      [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]],
                     dtype=np.float64)
    return signs * np.array([length, width, height], dtype=np.float64) / 2.0


# ---------------------------------------------------------------------------
# instance extraction / pasting
# ---------------------------------------------------------------------------
def crop_instance(semantics, box_ego, size_lwh, class_id, grid):
    """Copy the occupied cells of one instance out of a dense label grid.

    ``semantics`` is ``[X, Y, Z]`` with ``17`` = free.  The instance is the
    intersection of the annotation box and ``semantics == class_id``, which is
    a good instance proxy for Occ3D (on sampled val frames: median box
    contamination 0.0, p90 0.18, almost all of it ground cells under the
    object).

    Cells are stored as integer offsets from an *anchor cell* (the cell that
    contains the box centre).  Keeping the lattice phase is what makes a
    yaw = 0 copy exact: storing continuous box-frame centres instead would
    round every cell by up to half a cell and fatten the object by ~2x when it
    is re-rasterised.

    Returns a dict with

    ``indices``  ``(N, 3)`` int64 source cell indices,
    ``offsets``  ``(N, 3)`` int64 source indices minus ``anchor``,
    ``anchor``   ``(3,)`` int64 anchor cell index,
    ``counts``   per-class histogram inside the box (diagnostics).
    """
    semantics = np.asarray(semantics)
    half = np.abs(box_ego[:3, :3]) @ (np.asarray(size_lwh, dtype=np.float64) / 2.0)
    low = grid.indices((box_ego[:3, 3] - half)[None, :])[0]
    high = grid.indices((box_ego[:3, 3] + half)[None, :])[0]
    low = np.clip(low, 0, grid.shape - 1)
    high = np.clip(high, 0, grid.shape - 1)
    empty = np.zeros((0, 3), dtype=np.int64)
    anchor = grid.indices(box_ego[:3, 3][None, :])[0]
    if np.any(high < low):
        return dict(indices=empty, offsets=empty, anchor=anchor,
                    counts=np.zeros(18, dtype=np.int64))
    crop = semantics[low[0]:high[0] + 1, low[1]:high[1] + 1, low[2]:high[2] + 1]
    ii, jj, kk = np.nonzero(crop == class_id)
    indices = np.stack([ii + low[0], jj + low[1], kk + low[2]], axis=1)
    counts = np.bincount(np.asarray(crop).ravel(), minlength=18)[:18]
    return dict(indices=indices, offsets=indices - anchor, anchor=anchor,
                counts=counts)


def paste_instance(offsets, anchor, yaw, grid, fill='center'):
    """Rasterise integer cell ``offsets`` at ``anchor`` with heading ``yaw``.

    ``anchor`` is the target cell index that plays the role of the source
    anchor; ``yaw`` rotates the copy about the anchor cell centre.  With
    ``fill='center'`` (default, exact at ``yaw = 0``) one target cell is
    written per source cell; ``fill='corners'`` additionally writes the cells
    hit by the 8 corners of every rotated cell, which keeps a strongly rotated
    copy closed at the cost of ~1 cell of dilation.

    Returns ``(N', 3)`` unique target indices.
    """
    offsets = np.asarray(offsets)
    anchor = np.asarray(anchor, dtype=np.int64).reshape(3)
    if offsets.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    res = grid.resolution
    local = offsets.astype(np.float64) * res
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    rotated = (rotation @ local.T).T
    base = grid.pc_min + (anchor + 0.5) * res
    ego = rotated + base[None, :]
    if fill == 'center':
        samples = ego
    elif fill == 'corners':
        corner = box_corners((res, res, res)) * 0.98
        samples = (ego[:, None, :]
                   + (rotation @ corner.T).T[None]).reshape(-1, 3)
    else:
        raise ValueError(f'Unknown fill mode: {fill}')
    indices = grid.indices(samples)
    keep = grid.contains(indices)
    return np.unique(indices[keep], axis=0)


# ---------------------------------------------------------------------------
# projection / masks
# ---------------------------------------------------------------------------
def project_points(ego2img, points, image_wh=None):
    """Project ego points into one camera.

    Returns ``(uv, depth, valid)`` where ``valid`` only encodes
    ``depth > 0`` and the image bounds; the caller adds its own margins.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    q = (np.asarray(ego2img, dtype=np.float64) @ _hom(points).T).T
    depth = q[:, 2]
    uv = q[:, :2] / np.maximum(depth, 1e-6)[:, None]
    valid = depth > 1e-6
    if image_wh is not None:
        width, height = image_wh
        valid &= ((uv[:, 0] >= 0) & (uv[:, 0] < width)
                  & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return uv, depth, valid


def voxel_radius_px(depth, focal, resolution):
    """Half size (pixels) of a projected voxel at ``depth``."""
    return 0.5 * float(resolution) * float(focal) / np.maximum(depth, 1e-3)


def splat(uv, depth, radius, image_shape):
    """Z-buffered square splatting.

    Returns ``(mask, zbuffer)`` where ``mask`` marks covered pixels and
    ``zbuffer`` is ``inf`` outside.  Pixels of a nearer splat win, which is
    what makes the mask usable as a silhouette and as an occlusion query.
    """
    height, width = image_shape
    mask = np.zeros((height, width), dtype=bool)
    zbuffer = np.full((height, width), np.inf, dtype=np.float64)
    for index in range(len(uv)):
        r = float(radius[index])
        if not np.isfinite(r) or r <= 0:
            continue
        x0 = int(np.floor(uv[index, 0] - r))
        x1 = int(np.ceil(uv[index, 0] + r)) + 1
        y0 = int(np.floor(uv[index, 1] - r))
        y1 = int(np.ceil(uv[index, 1] + r)) + 1
        if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
            continue
        x0, x1 = max(0, x0), min(width, x1)
        y0, y1 = max(0, y0), min(height, y1)
        window = zbuffer[y0:y1, x0:x1]
        closer = depth[index] < window
        window[closer] = depth[index]
        mask[y0:y1, x0:x1][closer] = True
    return mask, zbuffer


def projected_bbox(uv, radius, image_wh, margin=0):
    """Clipped ``(x0, y0, x1, y1)`` enclosing all splats, or ``None``."""
    if len(uv) == 0:
        return None
    width, height = image_wh
    x0 = int(np.floor(np.min(uv[:, 0] - radius))) - margin
    y0 = int(np.floor(np.min(uv[:, 1] - radius))) - margin
    x1 = int(np.ceil(np.max(uv[:, 0] + radius))) + margin
    y1 = int(np.ceil(np.max(uv[:, 1] + radius))) + margin
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width - 1, x1), min(height - 1, y1)
    if x1 < x0 or y1 < y0:
        return None
    return x0, y0, x1, y1


def splat_window(uv, depth, radius, bbox):
    """``splat`` restricted to ``bbox`` -- avoids a full-image buffer.

    Returns ``(mask, zbuffer)`` local to ``bbox``; the builder uses it to score
    candidate cameras without allocating six 1600x900 buffers per instance.
    """
    x0, y0, x1, y1 = bbox
    height, width = y1 - y0 + 1, x1 - x0 + 1
    mask = np.zeros((height, width), dtype=bool)
    zbuffer = np.full((height, width), np.inf, dtype=np.float64)
    for index in range(len(uv)):
        r = float(radius[index])
        if not np.isfinite(r) or r <= 0:
            continue
        px = uv[index, 0] - x0
        py = uv[index, 1] - y0
        ix0 = int(np.floor(px - r))
        ix1 = int(np.ceil(px + r)) + 1
        iy0 = int(np.floor(py - r))
        iy1 = int(np.ceil(py + r)) + 1
        if ix1 <= 0 or iy1 <= 0 or ix0 >= width or iy0 >= height:
            continue
        ix0, ix1 = max(0, ix0), min(width, ix1)
        iy0, iy1 = max(0, iy0), min(height, iy1)
        window = zbuffer[iy0:iy1, ix0:ix1]
        closer = depth[index] < window
        window[closer] = depth[index]
        mask[iy0:iy1, ix0:ix1][closer] = True
    return mask, zbuffer


def depth_buffer(uv, depth, image_shape, stride=2):
    """Dense min-depth buffer from sparse points (vectorised z-buffer).

    ``splat`` loops over points because it has to write squares of varying
    size; a scene depth buffer does not need that, and 35k LiDAR points in a
    Python loop cost ~100 ms per camera.  ``np.minimum.at`` over a ``stride``
    grid is a few milliseconds; the result is upsampled back to the image
    shape so it can be compared with the object depth directly.
    """
    height, width = image_shape
    sh, sw = (height + stride - 1) // stride, (width + stride - 1) // stride
    rows = np.clip((uv[:, 1] / stride).astype(np.int64), 0, sh - 1)
    cols = np.clip((uv[:, 0] / stride).astype(np.int64), 0, sw - 1)
    buffer = np.full((sh, sw), np.inf, dtype=np.float64)
    np.minimum.at(buffer, (rows, cols), depth)
    if stride > 1:
        buffer = np.repeat(np.repeat(buffer, stride, axis=0), stride, axis=1)
    return buffer[:height, :width]


def visible_mask(object_mask, object_depth, scene_depth, tolerance=0.4):
    """Drop object pixels that are behind an existing surface.

    ``scene_depth`` is ``inf`` where the scene has no depth sample; those
    pixels are kept (optimistic), which is the right default because the
    LiDAR/occupancy depth is sparse.  ``tolerance`` (metres) absorbs the 0.4 m
    quantisation of the grid.
    """
    occluded = np.isfinite(scene_depth) & (scene_depth + tolerance < object_depth)
    return object_mask & ~occluded


def bbox_of_mask(mask, pad=0):
    """``(x0, y0, x1, y1)`` inclusive, or ``None`` for an empty mask."""
    rows = np.flatnonzero(np.any(mask, axis=1))
    cols = np.flatnonzero(np.any(mask, axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    height, width = mask.shape
    return (max(0, int(cols[0]) - pad), max(0, int(rows[0]) - pad),
            min(width - 1, int(cols[-1]) + pad), min(height - 1, int(rows[-1]) + pad))


# ---------------------------------------------------------------------------
# viewpoint-aware placement
# ---------------------------------------------------------------------------
def view_from_axes(centre, yaw, camera_position, axis_yaw):
    """Describe the camera/object relation from explicit ego-frame axes.

    Same quantities as :func:`view_state`, but the camera is given by its
    position and the yaw of its optical axis.  The dataset exposes exactly
    that pair through ``cam_positions`` / ``focal_positions``, which is what
    the online paste uses (it must not invert the *augmented* ``ego2img``,
    because the image augmentation is not a rigid transform).
    """
    camera_position = np.asarray(camera_position, dtype=np.float64).reshape(3)
    offset = np.asarray(centre, dtype=np.float64).reshape(3) - camera_position
    return dict(bearing=float(_wrap(np.arctan2(offset[1], offset[0]) - axis_yaw)),
                yaw_rel=float(_wrap(yaw - axis_yaw)),
                axis_yaw=float(axis_yaw),
                distance=float(np.linalg.norm(offset)),
                z_rel=float(offset[2]),
                elevation=float(np.arctan2(offset[2], np.linalg.norm(offset[:2]))),
                camera_position=camera_position)


def view_state(centre, yaw, ego2cam):
    """Describe how one camera sees an object.

    ``ego2cam`` maps ego points into camera coordinates (the inverse of the
    camera's ``cam2ego`` calibration).  Everything returned is in the ego
    frame / ego yaw convention:

    ``bearing``    counter-clockwise angle from the camera's optical axis,
    ``yaw_rel``    object yaw minus the optical axis yaw,
    ``distance``   3-D distance from the camera centre,
    ``z_rel``      object centre height minus camera height,
    ``elevation``  vertical angle below the horizon.
    """
    ego2cam = np.asarray(ego2cam, dtype=np.float64)
    cam2ego = np.linalg.inv(ego2cam)
    axis = cam2ego[:3, :3] @ np.array([0., 0., 1.])
    axis[2] = 0.0
    axis /= max(np.linalg.norm(axis), 1e-8)
    return view_from_axes(centre, yaw, cam2ego[:3, 3],
                          np.arctan2(axis[1], axis[0]))


def place_by_view(view, height, ground_z=0.0, distance=None, bearing_jitter=0.0,
                  yaw_jitter=0.0, camera_position=None, axis_yaw=None):
    """Invert :func:`view_state`: where must the object go to look the same?

    Bearing and relative heading are preserved, so the target camera sees the
    same face of the object as the source camera did -- this is the key to a
    plausible image paste.  Without an explicit ``distance`` the placement is
    fixed by the ground contact:
    ``camera_z + s * z_rel = ground_z + height / 2``.

    ``camera_position`` / ``axis_yaw`` override the source camera, which is how
    one transfers a source view onto a *different* camera of the target frame
    (same relative bearing and heading, different absolute pose).

    Returns ``(centre, yaw)`` in the ego frame.
    """
    camera_position = (view['camera_position'] if camera_position is None
                       else np.asarray(camera_position, dtype=np.float64))
    axis_yaw = view['axis_yaw'] if axis_yaw is None else float(axis_yaw)
    facing = axis_yaw + view['bearing'] + bearing_jitter
    yaw = axis_yaw + view['yaw_rel'] + yaw_jitter
    if distance is None:
        camera_z = camera_position[2]
        target_z_rel = ground_z + 0.5 * height - camera_z
        # z_rel is negative for objects below the camera (the usual case); the
        # guard keeps a degenerate / above-horizon view from exploding.
        denominator = view['z_rel'] if abs(view['z_rel']) > 0.15 else -0.5
        scale = float(np.clip(target_z_rel / denominator, 0.5, 2.0))
        distance = scale * view['distance']
    centre = np.asarray(camera_position, dtype=np.float64).reshape(3).copy()
    centre[:2] += distance * np.array([np.cos(facing), np.sin(facing)])
    centre[2] = ground_z + 0.5 * height
    return centre, float(yaw)


def similarity_about_point(centre_uv, scale):
    """``2x3`` affine: scale about a point (the view-anchored image warp)."""
    cx, cy = centre_uv
    return np.array([[scale, 0.0, cx - scale * cx],
                     [0.0, scale, cy - scale * cy]], dtype=np.float64)


def bbox_affine(source_bbox, target_bbox):
    """Map one axis-aligned box's corners onto another (fallback 2-D warp).

    Both boxes are ``(x0, y0, x1, y1)`` in continuous pixel coordinates; the
    four corners map exactly, so this is a coordinate transform and not a
    pixel-count resize (the two differ by one pixel).
    """
    sx = (target_bbox[2] - target_bbox[0]) / max(
        source_bbox[2] - source_bbox[0], 1e-6)
    sy = (target_bbox[3] - target_bbox[1]) / max(
        source_bbox[3] - source_bbox[1], 1e-6)
    tx = target_bbox[0] - sx * source_bbox[0]
    ty = target_bbox[1] - sy * source_bbox[1]
    return np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64), (sx, sy)


# ---------------------------------------------------------------------------
# collision / ground
# ---------------------------------------------------------------------------
def ground_height(semantics, grid, x, y, classes=GROUND_CLASSES):
    """Top of the ground-like column at ``(x, y)`` (``None`` if unknown)."""
    cell = grid.indices(np.array([[x, y, 0.0]]))[0]
    if not grid.contains(cell):
        return None
    column = np.asarray(semantics)[cell[0], cell[1], :]
    hits = np.flatnonzero(np.isin(column, classes))
    if hits.size == 0:
        return None
    return float(grid.pc_min[2] + (hits[-1] + 1) * grid.resolution)


def collision_weight(labels, indices, free=FREE, allowed=GROUND_CLASSES):
    """Fraction of pasted cells that hit a non-ground, non-free label."""
    if len(indices) == 0:
        return 0.0
    values = np.asarray(labels)[tuple(np.asarray(indices).T)]
    blocked = (values != free) & ~np.isin(values, allowed)
    return float(blocked.mean())


def carve_lidar(points, indices, grid, margin=0):
    """Remove LiDAR points that fall inside a pasted cell (plus its margin).

    A thick occupancy label and a LiDAR point can only be reconciled one way:
    if the label says "car", the returns of the road that used to be there must
    go, otherwise the model is asked to explain two contradictory inputs.

    The ten-sweep React cloud has ~314k points; converting every point to a
    cell index costs ~10 ms and is wasted because the pasted cells occupy a
    small metric box.  A three-axis bounding-box prefilter leaves a few hundred
    candidates, and only those are converted.
    """
    points = np.asarray(points)
    if len(points) == 0 or len(indices) == 0:
        return points
    indices = np.asarray(indices)
    res = grid.resolution
    low = grid.pc_min + indices.min(axis=0) * res - (margin + 0.5) * res
    high = grid.pc_min + (indices.max(axis=0) + 0.5) * res + (margin + 0.5) * res
    xyz = points[:, :3]
    near = (xyz[:, 0] >= low[0]) & (xyz[:, 0] <= high[0])
    near &= (xyz[:, 1] >= low[1]) & (xyz[:, 1] <= high[1])
    near &= (xyz[:, 2] >= low[2]) & (xyz[:, 2] <= high[2])
    if not near.any():
        return points
    candidates = np.flatnonzero(near)

    occupied = grid.flat_index(indices)
    if margin > 0:
        steps = np.arange(-margin, margin + 1)
        shifts = np.stack(np.meshgrid(steps, steps, steps, indexing='ij'),
                          -1).reshape(-1, 3)
        expanded = (indices[:, None, :] + shifts[None]).reshape(-1, 3)
        expanded = expanded[grid.contains(expanded)]
        occupied = np.union1d(occupied, grid.flat_index(expanded))
    lookup = np.zeros(int(np.prod(grid.shape)), dtype=bool)
    lookup[occupied] = True

    subset = grid.indices(xyz[candidates])
    inside = grid.contains(subset)
    hit = np.zeros(len(candidates), dtype=bool)
    hit[inside] = lookup[grid.flat_index(subset[inside])]
    return _drop(points, candidates[hit])


def _drop(points, indices):
    keep = np.ones(len(points), dtype=bool)
    keep[indices] = False
    return points[keep]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _hom(points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.concatenate([points, np.ones((len(points), 1))], axis=1)


def _wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

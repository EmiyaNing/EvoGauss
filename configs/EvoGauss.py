"""EvoGauss.

Minimal configuration of ``img_voxel_react_fast_v5_img4f_lidar10f_world_model``:
a frozen React perceiver (current + 3 history image frames, current + 9 history
LiDAR scans, 704x256, 4 image frames x 6 cameras) followed by the Gaussian world
decoder (reg / cls / vel branches, six future steps at 0.5 s, ego planning).

The perceiver is ``ReactTemporalGaussianWorld`` (strict perception checkpoint
loading, frozen perception, future-occupancy readout). Only the world decoder
parameters are trained: ``ReactWorldLoss`` supervises the current occupancy,
six future occupancy grids and six waypoints.

All paths are relative to this project directory. ``./data`` and ``./ckpts``
are expected to contain the original GaussianFormer data / checkpoints; see
``setup_links.sh``.
"""
import os

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
data_root = 'data/nuscenes/'
anno_root = 'data/nuscenes_cam/'
occ3d_path = 'data/occ3d/gts'
future_occ3d_path = 'data/occ3d'
admlp_state_path = 'data/admlp/stp3_val/data_nuscene.pkl'
trajectory_path_train = 'data/occworld/nuscenes_infos_train_temporal_v3_scene.pkl'
trajectory_path_val = 'data/occworld/nuscenes_infos_val_temporal_v3_scene.pkl'
gt_bank_path = 'data/gt_bank/nuscenes_occ_train'

# The img4f perceiver trained for 17 epochs (no camera mask: mIoU 34.49,
# IoU 51.58 on the 6019-frame validation split). Override it with
# ``EVOGAUSS_PERCEPTION_CHECKPOINT`` or by editing ``model.perception_checkpoint``.
perception_checkpoint = os.environ.get(
    'EVOGAUSS_PERCEPTION_CHECKPOINT',
    'ckpts/img_voxel_react_occ3d_fast_v5_lidar10f_img4f.pth')

# ---------------------------------------------------------------------------
# data / geometry
# ---------------------------------------------------------------------------
dataset_name_flag = 'occ3d'
input_shape = (704, 256)          # (width, height) of one camera image
num_cameras = 6
num_image_frames = 4              # current + 3 history camera frames
num_lidar_history = 9             # current + 9 history LiDAR scans
future_steps = 6                  # 0.5 s per step, 3 s horizon
grid_size = 0.4
pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
batch_size = 1

data_aug_conf = dict(
    resize_lim=(.44, .44),
    final_dim=input_shape[::-1],
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(0.0, 0.0),
    H=900,
    W=1600,
    rand_flip=True)

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True)

# ---------------------------------------------------------------------------
# pipelines
# ---------------------------------------------------------------------------
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True, keep_original=False),
    dict(type='LoadReactImageHistory', num_history=num_image_frames - 1,
         num_cams=num_cameras, to_float32=True, test_mode=False, interval=(4, 8)),
    dict(type='LoadOccupancyOcc3D', occ3d_path=occ3d_path, semantic=True,
         pc_range=pc_range, grid_size=grid_size, model_coord='ego',
         train_mask_type='none', defer_xyz=True),
    dict(type='ResizeCropFlipImage'),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
    dict(type='NuScenesAdaptor', use_ego=True, num_cams=num_cameras * num_image_frames),
    dict(type='PrepareReactVoxels', pc_range=pc_range, voxel_size=grid_size),
    dict(type='CastReactImage'),
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True, keep_original=False),
    dict(type='LoadReactImageHistory', num_history=num_image_frames - 1,
         num_cams=num_cameras, to_float32=True, test_mode=True, interval=(4, 8)),
    dict(type='LoadOccupancyOcc3D', occ3d_path=occ3d_path, semantic=True,
         pc_range=pc_range, grid_size=grid_size, model_coord='ego',
         train_mask_type='none', defer_xyz=True),
    dict(type='ResizeCropFlipImage'),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
    dict(type='NuScenesAdaptor', use_ego=True, num_cams=num_cameras * num_image_frames),
    dict(type='PrepareReactVoxels', pc_range=pc_range, voxel_size=grid_size),
    dict(type='CastReactImage'),
]

# ---------------------------------------------------------------------------
# optional training augmentation: occupancy GT sampling (disabled by default)
# ---------------------------------------------------------------------------
# Code: dataset/gt_sampling.py + dataset/paste_geometry.py (+ the prebuilt
# instance bank under data/gt_bank, see tools/build_occ_gt_bank.py).
# It is inserted after ResizeCropFlipImage and before the photometric
# distortion, i.e. before PrepareReactVoxels, so the pasted LiDAR points are
# voxelized with the rest of the cloud.
use_gt_sampling = False
gt_sampling = dict(
    type='GTBoxPaste',
    bank=gt_bank_path,
    preload=True,
    prob=0.5,
    num_objects=(0, 3),
    class_weights=dict(
        car=0.28,
        truck=0.10,
        bus=0.05,
        trailer=0.05,
        construction_vehicle=0.05,
        pedestrian=0.20,
        bicycle=0.08,
        motorcycle=0.06,
        barrier=0.08,
        traffic_cone=0.05),
    image_mode='patch',
    placement='view',
    view_gate_deg=20.0,
    lidar_mode='copy_carve',
    max_collision=0.02,
    max_attempts=10,
    max_object_attempts=2,
    min_distance=5.0,
    max_distance=35.0,
    distance_jitter=(0.85, 1.25),
    paste_both_labels=True,
    silhouette_fill=True,
    fill_max_pixels=4000,
    min_camera_distance=3.0,
    color_gain=True,
    erode_mask=True,
    update_loss_mask=False,
    seed=None)

if use_gt_sampling:
    for index, transform in enumerate(train_pipeline):
        if transform['type'] == 'ResizeCropFlipImage':
            train_pipeline.insert(index + 1, dict(gt_sampling))
            break
    else:
        raise RuntimeError('ResizeCropFlipImage not found in train_pipeline')

# ``OccMixUp`` (dataset/mixup.py) and ``MixUpOccupancyLoss``
# (loss/mixup_occupancy_loss.py) are included as the perception-stage mixup
# recipe. They are not wired into this world-model config: ``OccMixUp`` swaps
# the whole sample at the dataset level (``NuScenesMixUpDataset``) and the
# soft occupancy target only covers the current frame, while ``ReactWorldLoss``
# supervises six future frames from the primary sample. Enabling mixup for the
# world model therefore needs a paired future-label loader and a mixed
# current/future target, which is deliberately out of scope for this minimal
# subset. See README.md, "Optional augmentations".

# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
world_return_keys = [
    'img', 'projection_mat', 'image_wh',
    'occ_label', 'occ_cam_mask', 'occ_lidar_mask', 'occ_nonempty_mask',
    'occ_loss_mask', 'cam_positions', 'focal_positions', 'lidar_pose',
    'ego_pose', 'react_voxels', 'static_occ_grid',
    'image_frame_indices', 'image_time_offsets', 'image_frame_valid',
    'image_frame_keys', 'image_aug_key', 'scene_token',
    'future_occ_labels', 'future_occ_cam_masks', 'future_occ_lidar_masks',
    'future_ego_to_current', 'temporal_ego_states', 'temporal_trajs',
    'ego2lidar', 'sample_idx', 'timestamp',
]

future_labels = dict(type='LoadSparseWorldFutureOccupancy',
                     occ3d_path=future_occ3d_path)

train_dataset_config = dict(
    type='NuScenesReactWorldDataset',
    data_root=data_root,
    imageset=anno_root + 'nuscenes_infos_train_sweeps_occ.pkl',
    data_aug_conf=data_aug_conf,
    pipeline=train_pipeline + [future_labels],
    pc_range=pc_range,
    occ3d=True,
    occ3d_coord='ego',
    phase='train',
    history_frames=0,
    future_steps=future_steps,
    num_lidar_history=num_lidar_history,
    admlp_state_path=admlp_state_path,
    trajectory_path=trajectory_path_train,
    return_keys=world_return_keys)

val_dataset_config = dict(
    type='NuScenesReactWorldDataset',
    data_root=data_root,
    imageset=anno_root + 'nuscenes_infos_val_sweeps_occ.pkl',
    data_aug_conf=data_aug_conf,
    pipeline=test_pipeline + [future_labels],
    pc_range=pc_range,
    occ3d=True,
    occ3d_coord='ego',
    phase='val',
    history_frames=0,
    future_steps=future_steps,
    num_lidar_history=num_lidar_history,
    admlp_state_path=admlp_state_path,
    trajectory_path=trajectory_path_val,
    return_keys=world_return_keys)

train_loader = dict(batch_size=batch_size, num_workers=4, shuffle=True,
                    persistent_workers=True, prefetch_factor=1)
val_loader = dict(batch_size=batch_size, num_workers=4,
                  persistent_workers=True, prefetch_factor=1)
non_blocking_transfer = True

# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
embed_dims = 128
num_groups = 4
num_decoder = 2
num_single_frame_decoder = 1
num_levels = 4
drop_out = 0.1
scale_range = [0.08, 0.64]
semantic_dim = 17
semantics = True
include_opa = True
phi_activation = 'sigmoid'
xyz_coordinate = 'cartesian'
use_deformable_func = True

model = dict(
    type='ReactTemporalGaussianWorld',
    freeze_perception=True,
    perception_checkpoint=perception_checkpoint,
    num_image_frames=num_image_frames,
    num_cameras=num_cameras,
    detach_history=True,
    image_checkpoint=True,
    image_cache_size=8,
    image_backbone_bf16=True,
    image_channels_last=True,
    image_frozen_bn=True,
    world_decoder=dict(
        type='ReactWorldDecoder',
        embed_dims=embed_dims,
        ego_state_dim=21,
        future_steps=future_steps,
        step_seconds=.5,
        reg_limit=.2,
        displacement_limit=10.,
        pc_range=pc_range),
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='caffe',
        with_cp=True),
    img_backbone_out_indices=[0, 1, 2, 3],
    img_neck=dict(
        type='FPN',
        num_outs=num_levels,
        start_level=1,
        out_channels=embed_dims,
        add_extra_convs='on_output',
        relu_before_extra_convs=True,
        in_channels=[256, 512, 1024, 2048]),
    lifter=dict(
        type='GaussianVoxelLearnear',
        num_anchor=25600,
        embed_dims=embed_dims,
        anchor_grad=True,
        feat_grad=False,
        phi_activation=phi_activation,
        semantics=semantics,
        semantic_dim=semantic_dim,
        include_opa=include_opa,
        pc_range=pc_range,
        voxel_size=grid_size),
    encoder=dict(
        type='GaussianOccEncoder',
        cache_image_features=True,
        skip_unused_anchor_embed=True,
        terminal_densify=True,
        checkpoint_ffn=True,
        checkpoint_deformable=True,
        anchor_encoder=dict(
            type='SparseGaussian3DEncoder',
            embed_dims=embed_dims,
            include_opa=include_opa,
            semantics=semantics,
            semantic_dim=semantic_dim),
        norm_layer=dict(type='LN', normalized_shape=embed_dims),
        ffn=dict(
            type='AsymmetricFFN',
            in_channels=embed_dims * 2,
            pre_norm=dict(type='LN'),
            embed_dims=embed_dims,
            feedforward_channels=embed_dims * 4,
            num_fcs=2,
            ffn_drop=drop_out,
            act_cfg=dict(type='ReLU', inplace=True)),
        deformable_model=dict(
            type='TemporalDeformableFeatureAggregation',
            embed_dims=embed_dims,
            num_groups=num_groups,
            num_levels=num_levels,
            num_cameras=num_cameras,
            num_image_frames=num_image_frames,
            num_cams=num_cameras * num_image_frames,
            attn_drop=0.15,
            use_deformable_func=use_deformable_func,
            use_camera_embed=True,
            residual_mode='cat',
            initial_history_logit_bias=-2.0,
            fuse_normalized_sampling=True,
            fuse_point_sum=True,
            batched_projection=True,
            factor_camera_weights=True,
            compact_weight_mask=True,
            fused_weight_softmax=True,
            kps_generator=dict(
                type='SparseGaussian3DKeyPointsGenerator',
                embed_dims=embed_dims,
                phi_activation=phi_activation,
                xyz_coordinate=xyz_coordinate,
                num_learnable_pts=2,
                fix_scale=[
                    [0, 0, 0],
                    [0.45, 0, 0],
                    [-0.45, 0, 0],
                    [0, 0.45, 0],
                    [0, -0.45, 0],
                    [0, 0, 0.45],
                    [0, 0, -0.45]],
                pc_range=pc_range,
                scale_range=scale_range)),
        refine_layer=dict(
            type='SparseGaussian3DRefinementModule',
            embed_dims=embed_dims,
            pc_range=pc_range,
            scale_range=scale_range,
            restrict_xyz=True,
            unit_xyz=[4.0, 4.0, 1.0],
            refine_manual=[0, 1, 2],
            phi_activation=phi_activation,
            semantics=semantics,
            semantic_dim=semantic_dim,
            include_opa=include_opa,
            xyz_coordinate=xyz_coordinate,
            semantics_activation='softplus'),
        densify_layer=dict(
            type='DensifyOnly',
            feat_embed_dim=embed_dims,
            semantic_dim=semantic_dim,
            topk_count=2560,
            pc_range=pc_range,
            scale_range=scale_range,
            unit_xyz=[4.0, 4.0, 1.0]),
        spconv_layer=dict(
            type='SparseConv3D',
            in_channels=embed_dims,
            embed_channels=embed_dims,
            pc_range=pc_range,
            grid_size=[grid_size, grid_size, grid_size],
            phi_activation=phi_activation,
            xyz_coordinate=xyz_coordinate,
            use_out_proj=True),
        num_decoder=num_decoder,
        num_single_frame_decoder=num_single_frame_decoder,
        operation_order=[
            'deformable', 'ffn', 'norm', 'refine',
            'spconv', 'norm', 'deformable', 'ffn', 'norm', 'refine', 'densify']),
    head=dict(
        type='GaussianHead',
        apply_loss_type='all',
        num_classes=semantic_dim + 1,
        empty_args=dict(mean=[0, 0, 2.2], scale=[80, 80, 6.4]),
        use_localagg_react=True,
        with_empty=True,
        analytic_covariance=True,
        separate_empty=True,
        incremental_densify=True,
        cache_render_grid=True,
        react_renderer='tiled',
        cuda_kwargs=dict(
            scale_multiplier=3,
            H=200, W=200, D=16,
            pc_min=[-40.0, -40.0, -1.0],
            grid_size=grid_size,
            tile_size=4,
            radius_hint=5,
            cache_query_map=True,
            validate_inputs=False)))

# ---------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------
loss = dict(
    type='ReactWorldLoss',
    occupancy_loss=dict(
        type='OccupancyLoss',
        weight=1.0,
        empty_label=17,
        num_classes=18,
        use_focal_loss=False,
        use_dice_loss=False,
        balance_cls_weight=True,
        multi_loss_weights=dict(
            loss_voxel_ce_weight=10.0,
            loss_voxel_lovasz_weight=1.0),
        use_sem_geo_scal_loss=False,
        use_lovasz_loss=True,
        lovasz_ignore=17,
        manual_class_weight=[
            1.01552756, 1.06897009, 1.30013094, 1.07253735, 0.94637502, 1.10087012,
            1.26960524, 1.06258364, 1.189019, 1.06217292, 1.00595144, 0.85706115,
            1.03923299, 0.90867526, 0.8936431, 0.85486129, 0.8527829, 0.5]),
    occupancy_weight=1.0,
    plan_weight=1.0,
    reg_weight=0.01,
    horizon_weights=[1.0] * future_steps)

loss_input_convertion = dict(
    future_occ_logits='future_occ_logits',
    future_occ_frame='future_occ_frame',
    pred_traj='pred_traj',
    forecast_reg_offsets='forecast_reg_offsets')

# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
optimizer = dict(optimizer=dict(type='AdamW', lr=2e-4, weight_decay=.01))
amp = False
onecyclelr = False
max_epochs = 24
grad_max_norm = 5
fail_on_nonfinite_grad = True
eval_every_epochs = 1
react_world_eval = True
occ3d_eval_mask = 'none'
# The perception is frozen and uses fixed BatchNorm statistics; new world
# modules use LayerNorm. Do not convert the model to SyncBatchNorm.
syncBN = False
seed = 17
dataloader_seed = 17
print_freq = 20
cuda_memory_log_interval = 100
warmup_iters = 200
warmup_lr_init = 2e-6
load_from = None
train_load_from = None

perception_baseline = dict(
    source='local full validation, epoch 17',
    camera_mask=False,
    mIoU=34.49,
    IoU=51.58,
    approximate=False,
    num_lidar_history=num_lidar_history,
    num_image_frames=num_image_frames,
    image_width_height=input_shape,
    epoch=17,
    checkpoint=perception_checkpoint,
    sha256='f2cf67421965a5276e47c56a48b318cc6094ac0542ceae410ef86135cbe511d7')

# ---------------------------------------------------------------------------
# optional two-sample link check (not a precision experiment)
# ---------------------------------------------------------------------------
# max_epochs = 1
# train_dataset_config = dict(train_dataset_config, vis_indices=[136, 264])
# val_dataset_config = dict(val_dataset_config, vis_indices=[136])
# train_loader = dict(train_loader, num_workers=0)
# val_loader = dict(val_loader, num_workers=0)
# print_freq = 1

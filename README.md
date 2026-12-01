# EvoGauss

**English** | [中文](README.zh-CN.md)

This is the official source-code repository for **EvoGauss: A Multimodal
Structured Gaussian Evolution World Model For Occupancy Forecasting and
Planning** by Kanglin Ning, Xingtao Wang, Wenrui Li, Kaiyuan Dong, Yu Gong, and
Xiaopeng Fan (Harbin Institute of Technology).

EvoGauss initializes semantic 3D Gaussians and their features from camera–LiDAR
observations. It recurrently refines Gaussian geometry, displaces movable
categories, and updates semantics while jointly forecasting occupancy and ego
waypoints at six half-second steps (up to 3 s). The paper also introduces a
training objective that preserves pairwise distances in reliable Gaussian
neighborhoods while allowing shared translation and rotation.

The released configuration uses a frozen React perceiver with four frames
from six cameras (704 × 256 pixels per view) and ten LiDAR sweeps. It trains
the world decoder and evaluates occupancy without the camera mask by default.
Its training loss covers occupancy, waypoints, and geometric offset
regularization. The local consistency objective and the paper's epoch-19
benchmark checkpoint are outside the scope of this release.
[`configs/EvoGauss.py`](configs/EvoGauss.py) ·
[`train.py`](train.py) · [`eval.py`](eval.py)

## Demo video

The 60-second visualization shows camera input, occupancy views, and
bird's-eye-view close-ups across five driving scenes. It ends with the
current scene and the +1 s, +2 s, and +3 s occupancy views from one source
timestamp.

**Synthetic visualization for illustration only.** The displayed
moving-object occupancy uses ground-truth-based adjustments, and the
SparseWorld panels include artificial perturbations.

[![Animated preview of the synthetic EvoGauss occupancy visualization](assets/evogauss-demo-preview.gif)](assets/evogauss-demo.mp4)

[Watch or download the full 60-second demo (MP4)](assets/evogauss-demo.mp4)

## Usage

### 1. Core package versions

These are the versions of the GaussianFormer training environment used by this
project (Python 3.8 + CUDA 11.8):

| Component | Version | Notes |
|---|---|---|
| Python | 3.8.20 | |
| PyTorch | **2.0.0+cu118** | `torch.version.cuda == 11.8` |
| CUDA | **11.8** | cuDNN 8.7.0; driver ≥ 520.61.05 |
| torchvision | 0.15.0+cu118 | |
| **mmengine** | **0.10.7** | |
| **mmcv** | **2.0.1** | |
| **mmsegmentation** | **1.0.0** | |
| **mmdetection** | **3.0.0** | |
| **mmdetection3d** | **1.1.1** | |
| **spconv** | **2.3.6** (`spconv-cu118`) | depends on `cumm-cu118 0.4.11` |
| timm | 1.0.19 | |
| numpy | 1.24.3 | |
| Pillow | 10.4.0 | |
| pyquaternion | 0.9.9 | |
| tensorboard | 2.14.0 | |
| ninja | 1.13.0 | builds the CUDA extensions |
| setuptools | 60.2.0 | recommended; newer versions can break old mmcv builds |

> The original repo's `requirements.txt` lists `spconv-cu117`, but the actual
> training image is **CUDA 11.8 + `spconv-cu118` 2.3.6**. This subset pins the
> actual image versions. For a CUDA 11.7-only machine, replace `+cu118` with
> `+cu117` and `spconv-cu118` with `spconv-cu117`.
>
> The original dependency list also mentions `frnn`; this subset does not need
> it. Its only reference was an unused `import frnn` in `DensifyOnly`, which has
> been removed here.

`requirements.txt` contains the exact versions above, including the PyTorch
cu118 index and the prebuilt mmcv wheel index.

### 2. Installation

```bash
conda create -n evogauss python=3.8.20 -y
conda activate evogauss

# Core dependencies (torch/mmcv/mmengine/mmseg/mmdet/mmdet3d/spconv/...)
pip install -r requirements.txt

# Build the three CUDA extensions shipped with this repo
./build_extensions.sh
```

`build_extensions.sh` builds:

1. `model/head/localagg_react` → Python package `local_aggregate_react`
2. `model/encoder/gaussian_encoder/ops` → `deformable_aggregation_ext`
3. `model/head/react_render_ops` → `_C` (tiled React renderer)

`nvcc` must match the CUDA version used by PyTorch (11.8 here). If building
mmcv fails, install the OpenMMLab prebuilt wheel instead:

```bash
pip install mmcv==2.0.1 \
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
```

### 3. Data layout

All paths are relative to the repository root. Recommended layout:

```text
EvoGauss/
├── data/
│   ├── nuscenes/                         # raw nuScenes
│   │   ├── samples/                      # keyframe camera images
│   │   ├── sweeps/                       # history camera images + LiDAR sweeps
│   │   ├── maps/
│   │   └── v1.0-trainval/                # sample.json / scene.json (optional fallback)
│   ├── nuscenes_cam/                     # preprocessed sweep annotations
│   │   ├── nuscenes_infos_train_sweeps_occ.pkl
│   │   └── nuscenes_infos_val_sweeps_occ.pkl
│   ├── occ3d/
│   │   └── gts/
│   │       └── <scene-name>/<sample-token>/labels.npz
│   ├── admlp/
│   │   └── stp3_val/data_nuscene.pkl
│   ├── occworld/
│   │   ├── nuscenes_infos_train_temporal_v3_scene.pkl
│   │   └── nuscenes_infos_val_temporal_v3_scene.pkl
│   └── gt_bank/                          # optional: GT-sampling instance bank
│       └── nuscenes_occ_train/
└── ckpts/
    └── img_voxel_react_occ3d_fast_v5_lidar10f_img4f.pth
```

| Content | Target | Source | Approx. size |
|---|---|---|---|
| nuScenes v1.0-trainval (camera + LiDAR samples/sweeps) | `data/nuscenes/` | official nuScenes | ~470 GB |
| Preprocessed sweep annotations | `data/nuscenes_cam/*_sweeps_occ.pkl` | GaussianFormer preprocessing | ~690 MB |
| Occ3D-nuScenes occupancy labels | `data/occ3d/gts/<scene>/<token>/labels.npz` | official Occ3D | ~5.5 GB |
| AD-MLP planning states | `data/admlp/stp3_val/data_nuscene.pkl` | AD-MLP / ST-P3 | ~25 MB |
| OccWorld temporal annotations | `data/occworld/*_temporal_v3_scene.pkl` | OccWorld | ~847 MB |
| GT-sampling instance bank (optional) | `data/gt_bank/nuscenes_occ_train/` | `tools/build_occ_gt_bank.py` | ~317 MB |

Notes:

- `data/nuscenes_cam/*_sweeps_occ.pkl`, `data/admlp/...` and
  `data/occworld/*.pkl` are **preprocessed annotations**. This subset does not
  include the converters that generate them; obtain them from the original
  GaussianFormer data preparation or the upstream projects.
- Current and future occupancy labels are read from
  `data/occ3d/gts/<scene-name>/<sample-token>/labels.npz`, where
  `<scene-name>` looks like `scene-0001`.
- `data/nuscenes/v1.0-trainval/sample.json` and `scene.json` are only used as a
  fallback when an annotation record has no `occ_path`; including them is
  recommended.
- If the data already exists in a GaussianFormer checkout, link it instead of
  copying:

  ```bash
  ./setup_links.sh /path/to/GaussianFormer
  ```

  It creates symlinks for `data/nuscenes`, `data/nuscenes_cam`, `data/occ3d`,
  `data/admlp`, `data/occworld`, `data/gt_bank` and `ckpts`.

### 4. Pretrained weights

| Weight | Location | Purpose |
|---|---|---|
| img4f perceiver (epoch 17) | `ckpts/img_voxel_react_occ3d_fast_v5_lidar10f_img4f.pth` | **required**; perception warm start |
| World-model checkpoints | `out/EvoGauss/epoch_*.pth`, `out/EvoGauss/latest.pth` | training output; pass with `--resume-from` |

Perception checkpoint:

- Size: 360,246,107 bytes
- sha256: `f2cf67421965a5276e47c56a48b318cc6094ac0542ceae410ef86135cbe511d7`
- Loaded strictly into 639 perception tensors (637 v5 weights + 2 temporal
  biases); the 54 new `world_decoder.*` parameters are randomly initialized.
- Reference perception metrics on the 6019-frame validation split without a
  camera mask: mIoU 34.49 / IoU 51.58.

Override the path with:

```bash
EVOGAUSS_PERCEPTION_CHECKPOINT=/path/to/perception.pth \
python train.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss
```

Note: both `train.py` and `eval.py` call `init_weights()` before loading a
resume checkpoint, so **the perception file must exist even when
`--resume-from` points to a complete world checkpoint**. For pure evaluation
with a complete world checkpoint, set `model.perception_checkpoint = None` in
the config to skip the perception file.

### 5. Training and evaluation

```bash
# Train (frozen perceiver, world_decoder only; 24 epochs by default)
python train.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# 4-GPU training (batch size 1 per GPU)
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
    --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# Evaluate one checkpoint
python eval.py --py-config configs/EvoGauss.py \
    --resume-from out/EvoGauss/epoch_24.pth --work-dir out/EvoGauss_eval

# Evaluate every epoch_*.pth in work-dir
python eval.py --py-config configs/EvoGauss.py \
    --work-dir out/EvoGauss --eval-all
```

Protocol: AdamW, lr 2e-4, 200-step warmup, cosine decay to 0.1×; gradient clip
5; `batch_size=1` (the React renderer supports a single sample); no camera
mask; 24 epochs.

### 6. Two included but unused data augmentations (important)

This repository also contains two data-augmentation implementations, but
**neither was used for the final paper results**; both are disabled by default:

| Augmentation | Code | Status |
|---|---|---|
| Occupancy GT sampling (`GTBoxPaste`) | [`dataset/gt_sampling.py`](dataset/gt_sampling.py), [`dataset/paste_geometry.py`](dataset/paste_geometry.py), [`tools/build_occ_gt_bank.py`](tools/build_occ_gt_bank.py) | **does not work**; no usable gain in our experiments, disabled |
| OccMixUp | [`dataset/mixup.py`](dataset/mixup.py), [`loss/mixup_occupancy_loss.py`](loss/mixup_occupancy_loss.py) | **works**, but was not included in the paper and not used for the paper results |

Details:

- **GT sampling does not work.** Our experiments with the current
  implementation did not produce a usable gain, so `use_gt_sampling = False`
  in `configs/EvoGauss.py`, and it was not used in any paper/report result. The
  code is kept for reference and debugging.
- **MixUp works, but was not written into the paper.** `OccMixUp` is a
  perception-stage recipe: it needs `NuScenesMixUpDataset` + the `OccMixUp`
  transform + `MixUpOccupancyLoss`. The EvoGauss world config does not enable
  it, because the world model needs paired labels for six future frames while
  the current mixup implementation only builds a soft target for the current
  frame. It can run for perception-only training, but we did not include it in
  the paper experiments.
- Both augmentations are training-only; the validation pipeline is untouched.

Keep both disabled when running the released training configuration.

### 7. Scope and verification boundary

This subset contains only the code needed by EvoGauss: the perceiver, world
decoder, Gaussian renderer, data loading/transforms, losses, metrics, and the
two unused augmentations above. Other models (OPUS, SparseWorld, ConvNeXt,
etc.), other configs, and visualization/experiment scripts from the original
repository are not included.

Static checks performed on the current host: the flattened config matches the
original expanded config key by key, the Python import closure is complete,
`compileall` passes, and every registered type resolves. In addition, model
construction was verified on CPU in the training image: 30,578,831 parameters
in total, 436,760 trainable `world_decoder.*` parameters (54 tensors), with all
perception parameters frozen. No real forward pass, backward pass, training
run, or evaluation was executed here because this host has no usable GPU
training environment. On a GPU machine, first run `./build_extensions.sh` and
a one-or-two-batch link check.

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

[Paper overview](#paper-overview) ·
[Forecasting diagnostics](#diagnosing-occupancy-forecasting) ·
[Main results](#main-results)

## Paper overview

[![Figure 1. SparseWorld examples of missing initial occupancy and structural drift, alongside EvoGauss examples of multimodal initialization and local geometry preservation.](assets/paper-overview.png)](assets/paper-overview.png)

**Figure 1.** EvoGauss uses camera–LiDAR perception to recover a more complete
initial scene and trains with a local consistency objective to preserve
reliable geometry during forecasting.

<details>
<summary>Full model architecture (Figure 3)</summary>

[![Figure 3. Camera–LiDAR Gaussian initialization, recurrent scene and ego updates, and the training-only neighborhood consistency objective.](assets/paper-framework.png)](assets/paper-framework.png)

The diagram shows occupancy at 1, 2, and 3 s, sampled from the six-step
rollout. During training, the consistency loss penalizes relative changes in
edge lengths between reliable neighbors. For actor classes, each selected
edge connects Gaussians within the same annotated instance.

</details>

## Diagnosing occupancy forecasting

Figure 2 examines perception quality and structural drift using fixed
SparseWorld weights and full-space evaluation.

[![Figure 2. A matched example, whole-scene mIoU for target-time perception and forecasting, and future ground-truth IoU for a shape-preserving reference and a pose-aligned forecast.](assets/paper-diagnostics.png)](assets/paper-diagnostics.png)

- **Perception quality.** Both outputs are scored against the same future
  occupancy across 150 validation scenes. At 3 s, perception with
  observations available at the target time achieves **17.92% semantic
  mIoU**, and forecasting from the source time achieves **11.50%**.
- **Structural drift.** Changes in the distribution of distances between
  points grow from 0.822 m at 1 s to 2.600 m at 3 s. To account for pose,
  the paper transports the source prediction using ground-truth object
  motion and rigidly aligns the forecast to this shape-preserving reference.
  On the matched fast-object subset at 3 s, the reference reaches
  **34.88% IoU** against future ground truth, and the aligned forecast
  reaches **17.06%**.

## Main results

### Table 1 · 4D occupancy forecasting

With the official camera mask, EvoGauss reaches **33.54% mean semantic mIoU**
and **57.38% mean geometric IoU** on Occ3D-nuScenes. This is **3.65** and
**3.86 percentage points** above the corresponding SparseWorld-TC-Large scores.

[![Table 1 from the paper. Sensor-input 4D occupancy forecasting on Occ3D-nuScenes, with semantic mIoU, geometric IoU, and FPS.](assets/paper-table-1-occupancy.png)](assets/paper-table-1-occupancy.png)

<details>
<summary>Table 1 as text</summary>

**Table 1. Sensor-input 4D occupancy forecasting on Occ3D-nuScenes.**

| Method | Input | CM | Semantic mIoU (%) ↑ at 1 / 2 / 3 s | mIoU Avg. ↑ | Geometric IoU (%) ↑ at 1 / 2 / 3 s | IoU Avg. ↑ | FPS ↑ |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| SparseWorld | Camera | NR | 14.93 / 13.15 / 11.51 | 13.20 | 22.96 / 22.10 / 21.05 | 22.03 | 8.00 |
| I²-World-STC | Camera | NR | 21.67 / 18.78 / 16.47 | 18.97 | 30.55 / 28.76 / 26.99 | 28.77 | 4.21 |
| DOME-F | Camera | NR | 24.12 / 17.41 / 13.24 | 18.25 | 35.18 / 27.90 / 23.44 | 28.84 | — |
| DTT | Camera | NR | 24.87 / 18.30 / 15.63 | 19.60 | 38.98 / 37.45 / 31.89 | 36.11 | — |
| COME | Camera | NR | 26.56 / 21.73 / 18.49 | 22.26 | 48.08 / 43.84 / 40.28 | 44.07 | — |
| SparseWorld-TC-Large* | Camera | Y | 32.76 / 29.62 / 27.28 | 29.89 | 55.28 / 53.56 / 51.71 | 53.52 | 2.08 |
| GEM | Camera | NR | 15.71 / 13.62 / 11.46 | 13.60 | 25.56 / 24.03 / 21.86 | 23.82 | — |
| GEM (LiDAR init.) | Camera + LiDAR | NR | 18.66 / 15.93 / 13.02 | 15.87 | 31.56 / 28.94 / 25.42 | 28.64 | — |
| EvoGauss | Camera + LiDAR | N | 28.45 / 25.27 / 22.74 | 25.49 | 46.49 / 43.04 / 39.72 | 43.08 | 9.21 |
| **EvoGauss** | Camera + LiDAR | Y | **37.91 / 33.25 / 29.47** | **33.54** | **62.72 / 57.30 / 52.11** | **57.38** | **9.21** |

CM denotes the camera mask (Y = on, N = off, NR = unverified). Avg. is the
mean at 1, 2, and 3 s. A dash indicates an unreported FPS. * indicates the
DINOv3-Base backbone. EvoGauss throughput was measured on one RTX 4090.
Baseline FPS retains the original hardware and timing conventions.

</details>

SparseWorld-TC-Large uses ground-truth future ego trajectories. EvoGauss
predicts its own waypoints and uses ground-truth ego poses to align the
predicted scene to the occupancy grid.

### Table 2 · Open-loop motion planning

The same EvoGauss checkpoint achieves **0.21 m mean-waypoint L2** and a
**0.14% collision rate**, averaged over 1, 2, and 3 s.

[![Table 2 from the paper. Open-loop motion planning on Occ3D-nuScenes, with waypoint L2 error and collision rates.](assets/paper-table-2-planning.png)](assets/paper-table-2-planning.png)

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

The released configuration uses a frozen React perceiver with four frames
from six cameras (704 × 256 pixels per view) and ten LiDAR sweeps. It trains
the world decoder and evaluates occupancy without the camera mask by default.
Its training loss covers occupancy, waypoints, and geometric offset
regularization. The local consistency objective and the paper's epoch-19
benchmark checkpoint are outside the scope of this release.

[`configs/EvoGauss.py`](configs/EvoGauss.py) ·
[`train.py`](train.py) · [`eval.py`](eval.py)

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

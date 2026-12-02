# EvoGauss

[Paper (arXiv)](https://arxiv.org/abs/2612.00716) · [中文](README.zh-CN.md)

Official implementation of *EvoGauss: A Multimodal Structured Gaussian Evolution World Model For Occupancy Forecasting and Planning*.

Kanglin Ning, Xingtao Wang, Wenrui Li, Kaiyuan Dong, Yu Gong, and Xiaopeng Fan · Harbin Institute of Technology

[![Figure 1. Initial occupancy and local geometry in SparseWorld and EvoGauss.](assets/paper-overview.png)](assets/paper-overview.png)

EvoGauss initializes semantic 3D Gaussians from camera and LiDAR observations, then evolves their geometry and semantics to predict occupancy and ego waypoints up to 3 seconds ahead. During training, the paper's local consistency loss penalizes changes in pairwise distances within reliable neighborhoods while allowing them to translate and rotate together. [Model architecture (Figure 3)](assets/paper-framework.png)

## Forecasting analysis

We use fixed SparseWorld weights and full-space evaluation to study what is missing at initialization and what changes during forecasting. Across 150 validation scenes, target-time perception and the 3-second forecast score 17.92% and 11.50% semantic mIoU against the same future occupancy.

To examine shape separately from pose, we use ground-truth motion to move the source shape forward and rigidly align the forecast to it. At 3 seconds, the source shape and aligned forecast reach 34.88% and 17.06% IoU against future ground truth on the matched fast-object subset. The change in point-pair distance distributions grows from 0.822 m at 1 second to 2.600 m at 3 seconds.

[![Figure 2. Target-time perception, forecasting accuracy, and object shape after pose alignment.](assets/paper-diagnostics.png)](assets/paper-diagnostics.png)

## Results

On Occ3D-nuScenes with the official camera mask, EvoGauss reaches **33.54% mean semantic mIoU** and **57.38% mean geometric IoU** across 1, 2, and 3 seconds, at **9.21 FPS** on one RTX 4090. The two mean scores are 3.65 and 3.86 percentage points above the corresponding SparseWorld-TC-Large results.

[![Table 1. Sensor-input 4D occupancy forecasting on Occ3D-nuScenes.](assets/paper-table-1-occupancy.png)](assets/paper-table-1-occupancy.png)

SparseWorld-TC-Large uses ground-truth future ego trajectories. EvoGauss predicts its own waypoints and uses ground-truth ego poses to align forecasts to the occupancy grid. Baseline FPS uses each method's original hardware and timing protocol.

For open-loop planning, the same checkpoint reaches **0.21 m mean-waypoint L2** and a **0.14% collision rate**, averaged over the same horizons.

[![Table 2. Open-loop motion planning on Occ3D-nuScenes.](assets/paper-table-2-planning.png)](assets/paper-table-2-planning.png)

## Demo

The 60-second demo is a synthetic illustration across five driving scenes. Moving-object occupancy includes ground-truth-based adjustments, and the SparseWorld panels include artificial perturbations.

[![Animated preview of the occupancy demo.](assets/evogauss-demo-preview.gif)](assets/evogauss-demo.mp4)

[Full video (MP4)](assets/evogauss-demo.mp4)

## Setup

The released [configuration](configs/EvoGauss.py) freezes the React perceiver and trains the world decoder with occupancy, waypoint, and geometric offset losses. It uses six cameras with four frames per camera at 704 × 256 and ten LiDAR sweeps. Evaluation defaults to the full grid (`occ3d_eval_mask = 'none'`). The paper's local consistency loss and epoch-19 benchmark weights are outside this release.

### Install

Use Python 3.8.20, PyTorch 2.0.0 with CUDA 11.8, and a matching `nvcc`. Dependency pins and build notes are in [requirements.txt](requirements.txt).

```bash
conda create -n evogauss python=3.8.20 -y
conda activate evogauss
pip install -r requirements.txt
./build_extensions.sh
```

The build script compiles the local Gaussian aggregator, deformable aggregation operator, and React renderer. If mmcv fails to build, install the prebuilt cu118 wheel.

```bash
pip install mmcv==2.0.1 \
    -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
```

### Data and weights

Place the nuScenes v1.0-trainval sensor data and Occ3D labels under `data/`. Use the preprocessed sweep annotations from GaussianFormer and the planning inputs from AD-MLP/ST-P3 and OccWorld.

```text
data/
├── nuscenes/                           # samples/, sweeps/, maps/
├── nuscenes_cam/
│   ├── nuscenes_infos_train_sweeps_occ.pkl
│   └── nuscenes_infos_val_sweeps_occ.pkl
├── occ3d/gts/<scene-name>/<sample-token>/labels.npz
├── admlp/stp3_val/data_nuscene.pkl
├── occworld/
│   ├── nuscenes_infos_train_temporal_v3_scene.pkl
│   └── nuscenes_infos_val_temporal_v3_scene.pkl
└── gt_bank/nuscenes_occ_train/          # optional
ckpts/
└── img_voxel_react_occ3d_fast_v5_lidar10f_img4f.pth
```

If a data record lacks `occ_path`, place `sample.json` and `scene.json` in `data/nuscenes/v1.0-trainval/` for the dataset's fallback lookup. For data and weights in an existing GaussianFormer checkout, use [setup_links.sh](setup_links.sh).

```bash
./setup_links.sh /path/to/GaussianFormer
```

The epoch-17 checkpoint in `ckpts/` initializes the frozen perceiver. Set `EVOGAUSS_PERCEPTION_CHECKPOINT` to override its path. Its SHA-256 is `f2cf67421965a5276e47c56a48b318cc6094ac0542ceae410ef86135cbe511d7`.

### Train and evaluate

```bash
# Train
python train.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# Train on four GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
    --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# Evaluate one checkpoint
python eval.py --py-config configs/EvoGauss.py \
    --resume-from out/EvoGauss/epoch_24.pth --work-dir out/EvoGauss_eval

# Evaluate all epoch_*.pth checkpoints
python eval.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss --eval-all
```

The default run uses 24 epochs, one sample per GPU, AdamW at 2e-4, 200 warmup steps, cosine decay to 0.1×, and gradient clipping at 5. Checkpoints are saved in the work directory.

Training and evaluation initialize the perceiver before loading `--resume-from`. For evaluation with a complete world-model checkpoint, set `model.perception_checkpoint = None` to skip the separate perception file.

[GT sampling](dataset/gt_sampling.py) and [OccMixUp](dataset/mixup.py) are disabled in the released config. GT sampling did not improve the tested setup, and OccMixUp produces soft targets for the current frame only. The release was checked with static validation and CPU model construction. End-to-end CUDA training and evaluation of this checkout are unverified.

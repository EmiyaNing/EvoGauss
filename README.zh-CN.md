# EvoGauss

[English](README.md) | **中文**

本仓库发布论文 **EvoGauss: A Multimodal Structured Gaussian Evolution World
Model For Occupancy Forecasting and Planning** 对应的官方源码。论文作者为
Kanglin Ning、Xingtao Wang、Wenrui Li、Kaiyuan Dong、Yu Gong 和 Xiaopeng Fan，
均来自哈尔滨工业大学。

EvoGauss 利用相机和 LiDAR 观测初始化三维语义高斯及其特征，再递归更新高斯几何、
可移动类别的位移和语义，联合预测未来六个时刻的占据和自车轨迹（每步 0.5 秒，
最远 3 秒）。论文还提出局部一致性训练目标，约束可靠高斯邻域内的两两距离，
同时允许邻域整体平移和旋转。

[论文主图](#论文主图) · [分析机制](#占据预测的分析机制) · [实验主表](#实验主表)

## 论文主图

[![图 1。SparseWorld 的初始占据缺失和结构漂移示例，以及 EvoGauss 的多模态初始化和局部几何保持示例。](assets/paper-overview.png)](assets/paper-overview.png)

**图 1。** EvoGauss 通过相机和 LiDAR 感知恢复更完整的初始场景，并以局部一致性
目标约束训练，使预测过程保留可靠的局部几何。

<details>
<summary>查看完整模型框架（图 3）</summary>

[![图 3。相机和 LiDAR 初始化语义高斯，场景与自车状态递归更新，训练时施加可靠邻域一致性约束。](assets/paper-framework.png)](assets/paper-framework.png)

图中的 1、2、3 秒占据结果来自六步递归预测。训练时，局部一致性损失惩罚可靠邻域
内连边长度的相对变化。对于交通参与者类别，连边两端的高斯须属于同一标注实例。

</details>

## 占据预测的分析机制

图 2 使用固定的 SparseWorld 权重，在全空间分析感知质量和结构漂移。

[![图 2。匹配场景示例、目标时刻感知与预测的全场景 mIoU，以及保形参考和刚性对齐预测相对于未来真值的 IoU。](assets/paper-diagnostics.png)](assets/paper-diagnostics.png)

- **感知质量。** 在 150 个验证场景中，两种输出都对照同一份未来占据真值。3 秒时，
  能够使用目标时刻观测的感知结果为 **17.92% 语义 mIoU**，从起始时刻外推的结果
  为 **11.50%**。
- **结构漂移。** 点对距离分布的变化从 1 秒时的 0.822 m 增至 3 秒时的 2.600 m。
  为了减少位姿偏差，论文用物体的真值运动把起始形状变换到未来时刻作为保形参考，
  并将预测形状刚性对齐到该参考。在 3 秒的匹配快速物体子集上，保形参考与未来
  真值的 IoU 为 **34.88%**，对齐后的预测为 **17.06%**。

## 实验主表

### 表 1 · 4D 占据预测

使用官方相机掩码时，EvoGauss 在 Occ3D-nuScenes 上达到 **33.54% 平均语义 mIoU**
和 **57.38% 平均几何 IoU**，分别比同样使用相机掩码的 SparseWorld-TC-Large
高 **3.65** 和 **3.86 个百分点**。

[![论文正文表 1。Occ3D-nuScenes 上以传感器观测为输入的 4D 占据预测，比较语义 mIoU、几何 IoU 和推理速度。](assets/paper-table-1-occupancy.png)](assets/paper-table-1-occupancy.png)

<details>
<summary>查看表 1 的文本版</summary>

**表 1。Occ3D-nuScenes 上以传感器观测为输入的 4D 占据预测。**

| 方法 | 输入 | CM | 语义 mIoU（%）↑，1 / 2 / 3 秒 | 平均 mIoU ↑ | 几何 IoU（%）↑，1 / 2 / 3 秒 | 平均 IoU ↑ | FPS ↑ |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| SparseWorld | 相机 | NR | 14.93 / 13.15 / 11.51 | 13.20 | 22.96 / 22.10 / 21.05 | 22.03 | 8.00 |
| I²-World-STC | 相机 | NR | 21.67 / 18.78 / 16.47 | 18.97 | 30.55 / 28.76 / 26.99 | 28.77 | 4.21 |
| DOME-F | 相机 | NR | 24.12 / 17.41 / 13.24 | 18.25 | 35.18 / 27.90 / 23.44 | 28.84 | — |
| DTT | 相机 | NR | 24.87 / 18.30 / 15.63 | 19.60 | 38.98 / 37.45 / 31.89 | 36.11 | — |
| COME | 相机 | NR | 26.56 / 21.73 / 18.49 | 22.26 | 48.08 / 43.84 / 40.28 | 44.07 | — |
| SparseWorld-TC-Large* | 相机 | Y | 32.76 / 29.62 / 27.28 | 29.89 | 55.28 / 53.56 / 51.71 | 53.52 | 2.08 |
| GEM | 相机 | NR | 15.71 / 13.62 / 11.46 | 13.60 | 25.56 / 24.03 / 21.86 | 23.82 | — |
| GEM（LiDAR 初始化） | 相机 + LiDAR | NR | 18.66 / 15.93 / 13.02 | 15.87 | 31.56 / 28.94 / 25.42 | 28.64 | — |
| EvoGauss | 相机 + LiDAR | N | 28.45 / 25.27 / 22.74 | 25.49 | 46.49 / 43.04 / 39.72 | 43.08 | 9.21 |
| **EvoGauss** | 相机 + LiDAR | Y | **37.91 / 33.25 / 29.47** | **33.54** | **62.72 / 57.30 / 52.11** | **57.38** | **9.21** |

CM 表示相机掩码（Y 为开启，N 为关闭，NR 为未核实）。平均值取 1、2、3 秒的
结果。横线表示 FPS 未报告，星号表示 DINOv3-Base 骨干。EvoGauss 的推理速度在
单张 RTX 4090 上测得。
基线 FPS 沿用各自原始硬件和计时协议。

</details>

SparseWorld-TC-Large 使用未来自车轨迹真值。EvoGauss 自行预测航点，并用自车
位姿真值将预测场景对齐到占据网格。

### 表 2 · 开环运动规划

EvoGauss 使用相同权重，在 1、2、3 秒上的平均航点 L2 误差为 **0.21 m**，
平均碰撞率为 **0.14%**。

[![论文正文表 2。Occ3D-nuScenes 上的开环运动规划，比较航点 L2 误差和碰撞率。](assets/paper-table-2-planning.png)](assets/paper-table-2-planning.png)

## 演示视频

这段 60 秒视频展示五个驾驶场景中的相机输入、占据视图和鸟瞰局部细节。片尾选取
同一起始时刻，依次展示当前及未来 1、2、3 秒的占据画面。

**合成可视化，仅用于示意。** 画面中的运动物体占据经过基于真值的调整，SparseWorld
画面包含人工扰动。

[![EvoGauss 合成占据可视化的动态预览](assets/evogauss-demo-preview.gif)](assets/evogauss-demo.mp4)

[观看或下载完整 60 秒演示（MP4）](assets/evogauss-demo.mp4)

## 使用方法

发布配置采用冻结的 React 感知器，输入六个相机各四帧图像（每张 704 × 256 像素）
和十次 LiDAR 扫描，只训练世界解码器，默认在全空间评测占据。训练损失涵盖占据、
自车航点和几何偏移正则化。论文的局部一致性目标和第 19 轮主实验权重属于本次
代码发布范围之外。

[`configs/EvoGauss.py`](configs/EvoGauss.py) ·
[`train.py`](train.py) · [`eval.py`](eval.py)

### 1. 核心 Python 包版本

以下版本来自本项目实际使用的 GaussianFormer 训练环境（Python 3.8 + CUDA 11.8）：

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.8.20 | |
| PyTorch | **2.0.0+cu118** | `torch.version.cuda == 11.8` |
| CUDA | **11.8** | cuDNN 8.7.0；驱动需 ≥ 520.61.05 |
| torchvision | 0.15.0+cu118 | |
| **mmengine** | **0.10.7** | |
| **mmcv** | **2.0.1** | |
| **mmsegmentation** | **1.0.0** | |
| **mmdetection** | **3.0.0** | |
| **mmdetection3d** | **1.1.1** | |
| **spconv** | **2.3.6**（`spconv-cu118`） | 依赖 `cumm-cu118 0.4.11` |
| timm | 1.0.19 | |
| numpy | 1.24.3 | |
| Pillow | 10.4.0 | |
| pyquaternion | 0.9.9 | |
| tensorboard | 2.14.0 | |
| ninja | 1.13.0 | 编译 CUDA 扩展 |
| setuptools | 60.2.0 | 建议；过新的 setuptools 可能导致旧版 mmcv 构建失败 |

> 原仓库 `requirements.txt` 中写的是 `spconv-cu117`，但实际训练镜像是
> **CUDA 11.8 + `spconv-cu118` 2.3.6**。本子集按实际镜像固定版本。
> 如果你的机器只有 CUDA 11.7，可把 `+cu118` 换成 `+cu117`，
> 并把 `spconv-cu118` 换成 `spconv-cu117`。
>
> 原仓库依赖列表里还有 `frnn`；本子集不需要安装。它的唯一引用是
> `DensifyOnly` 中一个未使用的 `import frnn`，该行已在子集中删除。

`requirements.txt` 已按上表写好，包含 PyTorch cu118 源和预编译 mmcv wheel 源。

### 2. 安装

```bash
conda create -n evogauss python=3.8.20 -y
conda activate evogauss

# 安装核心依赖（torch/mmcv/mmengine/mmseg/mmdet/mmdet3d/spconv/...）
pip install -r requirements.txt

# 编译本仓库自带的三个 CUDA 扩展
./build_extensions.sh
```

`build_extensions.sh` 会依次编译：

1. `model/head/localagg_react` → Python 包 `local_aggregate_react`
2. `model/encoder/gaussian_encoder/ops` → `deformable_aggregation_ext`
3. `model/head/react_render_ops` → `_C`（tiled React renderer）

要求 `nvcc` 与 PyTorch 使用的 CUDA 版本一致（本环境为 `/usr/local/cuda-11.8`）。
如果 `pip install -r requirements.txt` 在构建 mmcv 时失败，可改用 OpenMMLab
预编译 wheel：

```bash
pip install mmcv==2.0.1 \
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
```

### 3. 数据集放置

所有路径都相对于本仓库根目录。推荐目录结构：

```text
EvoGauss/
├── data/
│   ├── nuscenes/                         # nuScenes 原始数据
│   │   ├── samples/                      # 关键帧相机图像
│   │   ├── sweeps/                       # 历史相机图像 + 历史 LiDAR
│   │   ├── maps/
│   │   └── v1.0-trainval/                # sample.json / scene.json（可选回退）
│   ├── nuscenes_cam/                     # 预处理后的 sweeps 标注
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
│   └── gt_bank/                          # 可选：GT sampling 实例库
│       └── nuscenes_occ_train/
└── ckpts/
    └── img_voxel_react_occ3d_fast_v5_lidar10f_img4f.pth
```

| 内容 | 目标位置 | 来源 | 约大小 |
|---|---|---|---|
| nuScenes v1.0-trainval（相机 + LiDAR 的 samples/sweeps） | `data/nuscenes/` | nuScenes 官方 | ~470 GB |
| 预处理 sweeps 标注 | `data/nuscenes_cam/*_sweeps_occ.pkl` | GaussianFormer 预处理文件 | ~690 MB |
| Occ3D-nuScenes 占据标签 | `data/occ3d/gts/<scene>/<token>/labels.npz` | Occ3D 官方 | ~5.5 GB |
| AD-MLP 规划状态 | `data/admlp/stp3_val/data_nuscene.pkl` | AD-MLP / ST-P3 | ~25 MB |
| OccWorld 时序轨迹标注 | `data/occworld/*_temporal_v3_scene.pkl` | OccWorld | ~847 MB |
| GT sampling 实例库（可选） | `data/gt_bank/nuscenes_occ_train/` | `tools/build_occ_gt_bank.py` | ~317 MB |

说明：

- `data/nuscenes_cam/*_sweeps_occ.pkl`、`data/admlp/...` 和
  `data/occworld/*.pkl` 是**预处理后的标注文件**，本子集不包含生成这些 pkl 的
  转换脚本；请从原 GaussianFormer 数据准备流程或对应上游项目获取。
- 当前帧和未来帧标签都从 `data/occ3d/gts/<scene-name>/<sample-token>/labels.npz`
  读取；`<scene-name>` 形如 `scene-0001`。
- `data/nuscenes/v1.0-trainval/sample.json` 与 `scene.json` 只在标注记录缺少
  `occ_path` 时作为回退，建议一并放入。
- 如果数据已经在原 GaussianFormer 仓库中，可直接使用软链接，无需复制：

  ```bash
  ./setup_links.sh /path/to/GaussianFormer
  ```

  该脚本会创建 `data/nuscenes`、`data/nuscenes_cam`、`data/occ3d`、
  `data/admlp`、`data/occworld`、`data/gt_bank` 以及 `ckpts` 的软链接。

### 4. 预训练权重

| 权重 | 放置位置 | 用途 |
|---|---|---|
| img4f 感知器（epoch 17） | `ckpts/img_voxel_react_occ3d_fast_v5_lidar10f_img4f.pth` | **必需**；世界模型的感知 warm-start |
| 世界模型检查点 | `out/EvoGauss/epoch_*.pth`、`out/EvoGauss/latest.pth` | 训练产物；评测/恢复时通过 `--resume-from` 指定 |

感知权重信息：

- 大小：360,246,107 字节
- sha256：`f2cf67421965a5276e47c56a48b318cc6094ac0542ceae410ef86135cbe511d7`
- 严格加载 639 个感知张量（637 个 v5 权重 + 2 个时间 bias）；新增的
  54 个 `world_decoder.*` 参数随机初始化。
- 感知器在 6019 帧验证集、无 camera mask 下的参考指标为 mIoU 34.49 / IoU 51.58。

可以用环境变量指向其他位置：

```bash
EVOGAUSS_PERCEPTION_CHECKPOINT=/path/to/perception.pth \
python train.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss
```

注意：`train.py` 和 `eval.py` 启动时都会先执行 `init_weights()`，因此**即使使用
`--resume-from` 加载完整 world 检查点，也仍然需要感知权重文件存在**。如果只想用
完整 world 检查点做纯评测，可以把配置中的 `model.perception_checkpoint` 设为
`None`，这样会跳过感知文件、直接加载 world 检查点。

### 5. 训练与评测

```bash
# 训练（冻结感知器，只训练 world_decoder；默认 24 轮）
python train.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# 4 卡训练（每卡 batch size 1）
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
    --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# 评测单个检查点
python eval.py --py-config configs/EvoGauss.py \
    --resume-from out/EvoGauss/epoch_24.pth --work-dir out/EvoGauss_eval

# 依次评测 work-dir 下的所有 epoch_*.pth
python eval.py --py-config configs/EvoGauss.py \
    --work-dir out/EvoGauss --eval-all
```

训练协议：AdamW，学习率 2e-4，200 步 warmup，余弦衰减到 0.1 倍；梯度裁剪 5；
`batch_size=1`（React 渲染器只支持单样本）；无 camera mask；24 轮。

### 6. 两个未使用的数据增强（重要）

本仓库额外带了两套数据增强代码，但**都没有用于论文的最终结果**，默认关闭：

| 增强 | 代码位置 | 状态 |
|---|---|---|
| Occupancy GT sampling（`GTBoxPaste`） | [`dataset/gt_sampling.py`](dataset/gt_sampling.py)、[`dataset/paste_geometry.py`](dataset/paste_geometry.py)、[`tools/build_occ_gt_bank.py`](tools/build_occ_gt_bank.py) | **不 work**；实验中没有产生有效增益，默认关闭 |
| OccMixUp | [`dataset/mixup.py`](dataset/mixup.py)、[`loss/mixup_occupancy_loss.py`](loss/mixup_occupancy_loss.py) | **可以 work**，但我们没有把它写进论文，也没有用于论文结果 |

具体说明：

- **GT sampling 不 work。** 我们在当前实现中做了实验，它没有带来可用的增益，
  因此 `configs/EvoGauss.py` 中 `use_gt_sampling = False`，也没有在任何论文/报告
  结果中使用。代码保留仅供复现和后续排查。
- **MixUp 可以 work，但没有写入论文。** `OccMixUp` 属于感知阶段的 recipe：
  需要 `NuScenesMixUpDataset` + pipeline 中的 `OccMixUp` + `MixUpOccupancyLoss`
  三件套。EvoGauss 的 world 配置没有接入它：世界模型需要 6 个未来帧的成对标签，
  而现有 mixup 只处理当前帧的软目标。即使用于纯感知训练可以跑通，我们也没有把它
  纳入论文实验。
- 两套增强都是**训练专用**，验证 pipeline 不受影响。

使用本仓库发布的训练配置时，请保持这两项增强默认关闭。

### 7. 摘录范围与验证边界

本子集只包含 EvoGauss 模型所需的代码：感知器、world decoder、Gaussian renderer、
数据读取/变换、损失、评测指标，以及上述两套未使用的增强。原仓库中的其他模型
（OPUS、SparseWorld、ConvNeXt 等）、其他配置、可视化/实验脚本已移除。

在当前机器上完成了静态验证：配置与原展开配置逐键一致、Python 导入闭包完整、
`compileall` 通过、所有注册类型可解析。另外在训练镜像中完成了 CPU 侧的模型构建
校验：总参数 30,578,831，其中 `world_decoder.*` 可训练参数 436,760（54 个张量），
感知器参数全部冻结。由于本机没有可用的 GPU 训练环境，**仍未执行真实前向、反传、
训练或评测**；首次使用请先在目标 GPU 机器上跑通 `./build_extensions.sh` 和一两个
batch 的链路检查。

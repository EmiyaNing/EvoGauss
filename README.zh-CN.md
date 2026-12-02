# EvoGauss

[论文（arXiv）](https://arxiv.org/abs/2612.00716) · [English](README.md)

论文 *EvoGauss: A Multimodal Structured Gaussian Evolution World Model For Occupancy Forecasting and Planning* 的官方代码。

Kanglin Ning、Xingtao Wang、Wenrui Li、Kaiyuan Dong、Yu Gong、Xiaopeng Fan · 哈尔滨工业大学

[![图 1。SparseWorld 与 EvoGauss 的初始占据和局部几何。](assets/paper-overview.png)](assets/paper-overview.png)

EvoGauss 用相机和 LiDAR 观测初始化三维语义高斯，再递归更新其几何和语义，预测未来 3 秒的占据和自车轨迹。论文中的局部一致性损失约束可靠邻域内的点对距离，同时允许邻域整体平移和旋转。[方法框架（图 3）](assets/paper-framework.png)

## 预测误差分析

我们用固定的 SparseWorld 权重，在全空间评测下分析初始占据缺失和预测中的结构漂移。在 150 个验证场景上，以同一份未来占据真值为参照，目标时刻的感知结果和从起始时刻外推 3 秒的结果分别达到 17.92% 和 11.50% 语义 mIoU。

为了减小位姿差异的影响，我们用真值运动把起始形状移到未来时刻，再将预测形状与它刚性对齐。在 3 秒的匹配快速物体子集上，保形参考和对齐后预测的 IoU 分别为 34.88% 和 17.06%。点对距离分布的变化从 1 秒时的 0.822 m 增至 3 秒时的 2.600 m。

[![图 2。目标时刻感知、占据预测精度和位姿对齐后的物体形状。](assets/paper-diagnostics.png)](assets/paper-diagnostics.png)

## 实验结果

在 Occ3D-nuScenes 上使用官方相机掩码时，EvoGauss 在 1、2、3 秒上的**平均语义 mIoU 为 33.54%**，**平均几何 IoU 为 57.38%**，在单张 RTX 4090 上达到 **9.21 FPS**。两项平均指标较相同掩码设置下的 SparseWorld-TC-Large 分别提升 3.65 和 3.86 个百分点。

[![表 1。Occ3D-nuScenes 上的 4D 占据预测。](assets/paper-table-1-occupancy.png)](assets/paper-table-1-occupancy.png)

SparseWorld-TC-Large 使用未来自车轨迹真值。EvoGauss 自行预测航点，并用自车位姿真值将预测场景对齐到占据网格。基线 FPS 沿用各自的硬件和计时协议。

开环运动规划使用相同的检查点，在 1、2、3 秒上的**平均航点 L2 误差为 0.21 m**，**平均碰撞率为 0.14%**。

[![表 2。Occ3D-nuScenes 上的开环运动规划。](assets/paper-table-2-planning.png)](assets/paper-table-2-planning.png)

## 演示

这段 60 秒视频用五个场景做合成示意。运动物体的占据画面经过基于真值的调整，SparseWorld 画面包含人工扰动。

[![占据预测演示预览。](assets/evogauss-demo-preview.gif)](assets/evogauss-demo.mp4)

[完整视频（MP4）](assets/evogauss-demo.mp4)

## 使用方法

发布的[配置](configs/EvoGauss.py)冻结 React 感知器，使用占据、航点和几何偏移损失训练世界解码器。感知输入为 6 个相机各 4 帧图像（704 × 256）和 10 次 LiDAR 扫描，默认在全空间评测（`occ3d_eval_mask = 'none'`）。论文的局部一致性损失和第 19 轮主实验权重未随此次代码发布。

### 安装

使用 Python 3.8.20、PyTorch 2.0.0 和 CUDA 11.8，并确保 `nvcc` 与 CUDA 版本对应。依赖版本及编译说明见 [requirements.txt](requirements.txt)。

```bash
conda create -n evogauss python=3.8.20 -y
conda activate evogauss
pip install -r requirements.txt
./build_extensions.sh
```

脚本会编译局部高斯聚合、可变形聚合和 React 渲染器。如 mmcv 编译失败，可安装 cu118 的预编译包。

```bash
pip install mmcv==2.0.1 \
    -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
```

### 数据和权重

将 nuScenes v1.0-trainval 数据和 Occ3D 标签放在 `data/` 下。sweep 标注使用 GaussianFormer 的预处理文件，规划数据使用 AD-MLP/ST-P3 和 OccWorld 提供的文件。

```text
data/
├── nuscenes/                           # samples/、sweeps/、maps/
├── nuscenes_cam/
│   ├── nuscenes_infos_train_sweeps_occ.pkl
│   └── nuscenes_infos_val_sweeps_occ.pkl
├── occ3d/gts/<scene-name>/<sample-token>/labels.npz
├── admlp/stp3_val/data_nuscene.pkl
├── occworld/
│   ├── nuscenes_infos_train_temporal_v3_scene.pkl
│   └── nuscenes_infos_val_temporal_v3_scene.pkl
└── gt_bank/nuscenes_occ_train/          # 可选
ckpts/
└── img_voxel_react_occ3d_fast_v5_lidar10f_img4f.pth
```

若标注记录缺少 `occ_path`，将 `sample.json` 和 `scene.json` 放到 `data/nuscenes/v1.0-trainval/` 供回退查询。已有 GaussianFormer 数据和权重时，可以用 [setup_links.sh](setup_links.sh) 创建软链接。

```bash
./setup_links.sh /path/to/GaussianFormer
```

`ckpts/` 下的第 17 轮权重用于初始化冻结的感知器。可用环境变量 `EVOGAUSS_PERCEPTION_CHECKPOINT` 指定其他路径。权重的 SHA-256 为 `f2cf67421965a5276e47c56a48b318cc6094ac0542ceae410ef86135cbe511d7`。

### 训练和评测

```bash
# 训练
python train.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# 四卡训练
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py \
    --py-config configs/EvoGauss.py --work-dir out/EvoGauss

# 评测单个检查点
python eval.py --py-config configs/EvoGauss.py \
    --resume-from out/EvoGauss/epoch_24.pth --work-dir out/EvoGauss_eval

# 评测目录下所有 epoch_*.pth
python eval.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss --eval-all
```

默认训练 24 轮，每卡 1 个样本。AdamW 学习率为 2e-4，预热 200 步，余弦衰减到 0.1 倍，梯度裁剪阈值为 5。检查点保存在工作目录。

训练和评测脚本会先初始化感知器，再加载 `--resume-from` 指定的检查点。若用完整世界模型检查点做评测，可设置 `model.perception_checkpoint = None`，跳过单独的感知权重文件。

发布配置关闭了 [GT sampling](dataset/gt_sampling.py) 和 [OccMixUp](dataset/mixup.py)。GT sampling 在测试中未带来增益，OccMixUp 只为当前帧生成软标签。这份代码已通过静态检查和 CPU 模型构建验证，完整 CUDA 训练与评测仍待验证。

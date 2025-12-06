# Universal Medical Image Analysis Framework

[中文说明](#通用医学图像分析框架)

A flexible and configurable PyTorch framework for medical image analysis, supporting **3D Segmentation**, **2D Segmentation**, and **Classification**.

## Features

*   **Multi-Task Support**: Seamlessly switch between 3D segmentation, 2D segmentation, and classification tasks via configuration.
*   **Flexible Data Loading**:
    *   Supports various file formats: `.nii.gz`, `.nii`, `.npy`, `.npz`, `.tif`, `.png`, `.jpg`.
    *   Load data from directory structures or CSV files.
    *   Configurable DataFrame column names.
*   **Model Factory**: Built-in support for state-of-the-art models like **SwinUNETR** (3D/2D) and **ResNet**.
*   **Training Pipeline**:
    *   K-Fold Cross Validation.
    *   Automatic Mixed Precision (AMP) support.
    *   Early stopping and learning rate scheduling.
    *   Integration with SwanLab (optional) for experiment tracking.

## Project Structure

```
.
├── config/             # Configuration files (YAML)
├── dataset/            # Dataset classes and loaders
├── engine/             # Training and validation engines per task
├── model/              # Model definitions and factory
├── loss/               # Custom loss functions
├── metric/             # Evaluation metrics
├── optimizer/          # Optimizer and scheduler factory
├── utils/              # Utilities (logging, seeding, vis)
├── train.py            # Main entry point
└── setup_fake_data.py  # Script to generate fake data for testing
```

## Installation

```bash
pip install torch torchvision monai nibabel tifffile pandas numpy opencv-python omegaconf tqdm
# Optional
pip install swanlab
```

## Usage

### 1. Prepare Data

You can organize your data in folders or provide a CSV file.

**Option A: Directory Structure**
```
data/
  ├── images/
  │   ├── sample1.nii.gz
  │   └── sample2.nii.gz
  └── labels/
      ├── sample1.nii.gz
      └── sample2.nii.gz
```

**Option B: CSV File**
Create a CSV with columns for image and label paths (e.g., `image_path`, `label_path`).

### 2. Configure

Edit `config/config.yaml` or create a new config file.

**Example: 3D Segmentation**
```yaml
task: 3d_segmentation
dataset:
  images_dir: path/to/images
  labels_dir: path/to/labels
  volume_size: [64, 64, 64]
  patch_size: [32, 32, 32]
model:
  name: SwinUNETR
  spatial_dims: 3
```

**Example: Classification**
```yaml
task: classification
dataset:
  csv_path: data.csv
  class_map: {"normal": 0, "disease": 1}
model:
  name: ResNet18
  out_channels: 2
```

### 3. Train

```bash
# Run with default config
python train.py

# Run with specific config
python train.py -c config/config_2d.yaml

# Run in debug mode (fast 1-epoch test)
python train.py -c config/config_cls.yaml --debug
```

---

# 通用医学图像分析框架

这是一个灵活且可配置的 PyTorch 框架，专为医学图像分析设计，支持 **3D 分割**、**2D 分割** 和 **分类** 任务。

## 功能特点

*   **多任务支持**：通过配置文件无缝切换 3D 分割、2D 分割和分类任务。
*   **灵活的数据加载**：
    *   支持多种文件格式：`.nii.gz`, `.nii`, `.npy`, `.npz`, `.tif`, `.png`, `.jpg`。
    *   支持从目录结构或 CSV 文件加载数据。
    *   DataFrame 列名可配置。
*   **模型工厂**：内置支持 **SwinUNETR** (3D/2D) 和 **ResNet** 等先进模型。
*   **训练流程**：
    *   K折交叉验证 (K-Fold Cross Validation)。
    *   自动混合精度 (AMP) 支持。
    *   早停机制 (Early Stopping) 和 学习率调度。
    *   集成 SwanLab（可选）用于实验跟踪。

## 项目结构

```
.
├── config/             # 配置文件 (YAML)
├── dataset/            # 数据集类和加载器
├── engine/             # 每个任务的训练和验证引擎
├── model/              # 模型定义和工厂
├── loss/               # 自定义损失函数
├── metric/             # 评估指标
├── optimizer/          # 优化器和调度器工厂
├── utils/              # 工具类 (日志, 随机种子, 可视化)
├── train.py            # 主程序入口
└── setup_fake_data.py  # 生成测试假数据的脚本
```

## 安装

```bash
pip install torch torchvision monai nibabel tifffile pandas numpy opencv-python omegaconf tqdm
# 可选
pip install swanlab
```

## 使用方法

### 1. 准备数据

您可以将数据整理在文件夹中，或者提供一个 CSV 文件。

**选项 A: 目录结构**
```
data/
  ├── images/
  │   ├── sample1.nii.gz
  │   └── sample2.nii.gz
  └── labels/
      ├── sample1.nii.gz
      └── sample2.nii.gz
```

**选项 B: CSV 文件**
创建一个包含图像和标签路径列的 CSV 文件（例如 `image_path`, `label_path`）。

### 2. 配置

编辑 `config/config.yaml` 或创建新的配置文件。

**示例：3D 分割**
```yaml
task: 3d_segmentation
dataset:
  images_dir: path/to/images
  labels_dir: path/to/labels
  volume_size: [64, 64, 64]
  patch_size: [32, 32, 32]
model:
  name: SwinUNETR
  spatial_dims: 3
```

**示例：分类**
```yaml
task: classification
dataset:
  csv_path: data.csv
  class_map: {"normal": 0, "disease": 1}
model:
  name: ResNet18
  out_channels: 2
```

### 3. 训练

```bash
# 使用默认配置运行
python train.py

# 使用指定配置运行
python train.py -c config/config_2d.yaml

# 调试模式运行 (快速跑通 1 个 epoch)
python train.py -c config/config_cls.yaml --debug
```

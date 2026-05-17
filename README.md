# YOLOv8 饮料瓶检测器 (模型 A)

## 项目概述

本项目实现了一个基于 YOLOv8 的饮料瓶检测模型，专门用于从 640×640 预处理图像中准确检测并提取瓶子的 ROI（Region of Interest）。

### 核心目标

- **检测瓶子**：从预处理图像中定位瓶子位置
- **抗干扰能力强**：对手指遮挡、瓶身倾斜、复杂背景具有鲁棒性
- **几何包络学习**：模型学习瓶身整体几何包络线，而非标签局部矩形边界
- **数据集扩张**：从69张原始图片扩张至500张

## 数据集结构

### 原始数据（training-READONLY）

```
training-ORG/training-READONLY/
├── A/                          # 原始图片（只读）
│   ├── group1/                 # 4张
│   ├── group2/                 # 11张
│   └── group-failed/           # 54张
└── B/                          # YOLO格式标注
    ├── group1/
    │   ├── images/             # 预处理后的图片
    │   ├── labels/            # 标注文件
    │   ├── classes.txt
    │   └── notes.json
    ├── group2/
    └── group-failed/
```

### 增强后数据（training-SCALED）

```
training-ORG/training-SCALED/
├── A/                          # 增强后的原始图片
│   ├── group1/                 # ~80张
│   ├── group2/                 # ~170张
│   └── group-failed/           # ~250张
└── B/                          # YOLO格式标注
    ├── group1/
    │   ├── images/             # 增强后的图片（复制自A）
    │   ├── labels/            # 同步变换后的标签
    │   ├── classes.txt
    │   └── notes.json
    ├── group2/
    └── group-failed/
```

### 目标数据集（500张）

| 分组 | 目标数量 |
|------|---------|
| group1 | ~80 |
| group2 | ~170 |
| group-failed | ~250 |
| **总计** | **~500** |

## 数据增强方法

### 图像变换与标签同步

| 增强方法 | 文件后缀 | 标签变换 |
|---------|---------|---------|
| 水平翻转 | _flipx | x_center' = 1 - x_center |
| 垂直翻转 | _flipy | y_center' = 1 - y_center |
| 旋转±15° | _rot15, _rot-15 | 极坐标转换 |
| 旋转±30° | _rot30, _rot-30 | 极坐标转换 |
| 旋转±45° | _rot45, _rot-45 | 极坐标转换 |
| 缩放0.8x | _scale08 | 坐标归一化调整 |
| 缩放1.2x | _scale12 | 坐标归一化调整 |
| 亮度0.7x | _bright07 | 无（仅图像变换） |
| 亮度1.3x | _bright13 | 无 |
| 饱和度0.7x | _satur07 | 无 |
| 饱和度1.3x | _satur13 | 无 |

### 训练时的在线增强

| 增强方法 | 参数值 | 作用 |
|---------|--------|------|
| Mosaic | 1.0 | 4图组合，模拟复杂背景 |
| Mixup | 0.15 | 叠加增强 |
| Degrees | ±30° | 随机旋转 |
| Erasing | 0.2 | 随机遮挡（模拟手指） |
| HSV色相 | 0.015 | 色相抖动 |
| 饱和度变化 | 0.7 | 消除标签色彩吸引 |
| 亮度变化 | 0.2 | 降低高对比度 |
| 水平翻转 | 0.5 | 随机翻转 |
| 缩放 | 0.5 | 缩放变化 |

## 训练超参数

```python
{
    'epochs': 150,
    'batch': 16,
    'imgsz': 640,
    'patience': 20,
    'save_period': 10,
    'freeze': 10,
    'optimizer': 'SGD',
    'lr0': 0.01,
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'box': 7.5,
    'cls': 0.5,
    'dfl': 1.5,
    'label_smoothing': 0.1,
}
```

## 项目结构

```
label-main/
├── train.py                  # 训练脚本
├── expand_dataset.py         # 数据增强脚本
├── extract_roi.py            # ROI提取脚本
├── dataset.yaml              # 原始数据集配置
├── dataset_scaled.yaml       # 扩张后数据集配置
├── requirements.txt          # 依赖包
├── README.md                 # 本文件
├── training-ORG/
│   ├── training-READONLY/    # 原始数据（只读）
│   │   ├── A/               # 原始图片
│   │   └── B/               # 标注数据
│   └── training-SCALED/     # 增强后数据
│       ├── A/                # 增强图片
│       └── B/               # 增强标注
├── dataset_scaled/           # 训练用数据集（自动生成）
└── output/                   # 输出目录
    ├── results/
    │   ├── {group}/roi/    # ROI图片
    │   ├── {group}/labels/ # YOLO格式标签
    │   └── descriptions/   # 文字描述（扩展用）
    └── missing/             # 未检测到的图片
        ├── group1/
        ├── group2/
        └── group-failed/
```

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 数据扩张（如需生成更多数据）

```bash
cd label-main
python expand_dataset.py
```

将在 `training-ORG/training-SCALED/` 生成约500张图片。

### 3. 训练模型

```bash
cd label-main
python train.py
```

训练脚本会自动：
1. 从 `training-SCALED` 准备训练/验证数据集
2. 使用YOLOv8n预训练权重训练
3. 保存最佳模型到 `runs/detect/`

### 4. 提取ROI

```bash
# 使用默认模型
python extract_roi.py

# 指定其他模型
python extract_roi.py --model runs/detect/train_bottle/weights/best.pt

# 指定源目录和输出目录
python extract_roi.py --source training-ORG/training-SCALED/A/group1 --output output/results
```

### 5. 输出格式

```
output/results/
├── group1/
│   ├── roi/                  # ROI图片（命名: roi_原始文件名.jpg）
│   │   └── roi_xxx.jpg
│   └── labels/              # YOLO格式标签
│       └── roi_xxx.txt
├── group2/
│   └── ...
└── group-failed/
    └── ...

output/missing/                # 未检测到的图片（供手工标注）
├── group1/
│   └── missing_xxx.jpg
├── group2/
└── group-failed/
```

## 输出文件命名规则

| 类型 | 命名规则 | 示例 |
|------|---------|------|
| ROI图片 | roi_{原始文件名}.jpg | roi_07ffe5ef_IMG_20260509_214156.jpg |
| 标签文件 | roi_{原始文件名}.txt | roi_07ffe5ef_IMG_20260509_214156.txt |
| 未检测图片 | missing_{原始文件名}.jpg | missing_xxx.jpg |

## 注意事项

1. **数据只读**：不要修改 `training-READONLY` 目录下的任何文件
2. **GPU兼容性**：RTX 5070需要CUDA 12.x+PyTorch版本，当前使用CPU训练
3. **输出目录**：检测失败的图片会保存到 `output/missing/` 供手工标注

## 训练输出

- 最佳模型: `runs/detect/train_bottle/weights/best.pt`
- 训练日志: `runs/detect/train_bottle/`
- 每10个epoch保存检查点

## ROI裁剪策略

自动向外扩充 **15% 的像素 Padding**，确保瓶子边缘不被切除：

```python
def calculate_roi_with_padding(box, img_shape, padding_ratio=0.15):
    # 转换归一化坐标到像素坐标
    # 计算Padding像素
    # 返回裁剪坐标
```
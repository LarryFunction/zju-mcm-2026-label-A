#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 饮料瓶检测模型训练脚本

功能：
    - 使用YOLOv8n预训练权重训练bottle检测模型
    - 针对手指遮挡和标签干扰的数据增强策略
    - 冻结Backbone前10层进行微调

使用方法：
    python train.py
"""

import os
import sys
import shutil
import random
from pathlib import Path

project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

from ultralytics import YOLO


def prepare_dataset_from_scaled():
    """从training-SCALED准备YOLO格式数据集"""
    source_dir = project_root / "training-ORG" / "training-SCALED" / "B"
    target_dir = project_root / "dataset_scaled"

    if not source_dir.exists():
        print(f"[错误] 源数据目录不存在: {source_dir}")
        return False

    train_img_dir = target_dir / "images" / "train"
    val_img_dir = target_dir / "images" / "val"
    train_lbl_dir = target_dir / "labels" / "train"
    val_lbl_dir = target_dir / "labels" / "val"

    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    all_images = []
    for group in ["group1", "group2", "group-failed"]:
        group_img_dir = source_dir / group / "images"
        if group_img_dir.exists():
            for img_file in group_img_dir.glob("*.jpg"):
                all_images.append((img_file, group))

    random.seed(42)
    random.shuffle(all_images)

    val_size = int(len(all_images) * 0.15)
    val_data = all_images[:val_size]
    train_data = all_images[val_size:]

    print(f"  训练集: {len(train_data)} 张")
    print(f"  验证集: {len(val_data)} 张")

    for img_file, group in train_data:
        shutil.copy2(img_file, train_img_dir / img_file.name)

        label_file = source_dir / group / "labels" / f"{img_file.stem}.txt"
        if label_file.exists():
            shutil.copy2(label_file, train_lbl_dir / label_file.name)

    for img_file, group in val_data:
        shutil.copy2(img_file, val_img_dir / img_file.name)

        label_file = source_dir / group / "labels" / f"{img_file.stem}.txt"
        if label_file.exists():
            shutil.copy2(label_file, val_lbl_dir / label_file.name)

    print(f"  数据集准备完成: {target_dir}")
    return True


def main():
    """主训练函数"""

    print("=" * 60)
    print("YOLOv8 饮料瓶检测模型训练")
    print("=" * 60)

    print("\n准备数据集...")
    if not prepare_dataset_from_scaled():
        print("[错误] 数据集准备失败")
        return

    print("\n加载模型...")
    model = YOLO("yolov8n.pt")

    print("=" * 60)
    print(f"预训练权重: yolov8n.pt")
    print(f"数据集: {project_root / 'dataset_scaled'}")
    print("=" * 60)

    training_config = {
        "data": "dataset_scaled.yaml",
        "epochs": 150,  # 训练轮数（数据集更大）
        "imgsz": 640,  # 输入图像尺寸
        "batch": 16,  # 适当减小batch
        "device": "cpu",  # 使用CPU训练
        # ============================================================
        # 早停与保存策略
        # ============================================================
        "patience": 20,  # 早停耐心值（增加）
        "save_period": 10,  # 每10个epoch保存检查点
        # ============================================================
        # Backbone冻结策略（前15个epoch冻结前10层）
        # ============================================================
        "freeze": 10,  # 冻结前10层（backbone部分）
        # ============================================================
        # 数据增强策略 - 手指遮挡对抗
        # ============================================================
        "mosaic": 1.0,  # Mosaic增强（4图组合）
        "mixup": 0.15,  # Mixup叠加增强
        "degrees": 30.0,  # 随机旋转±30°
        "erasing": 0.2,  # 随机遮挡（模拟手指遮挡）
        # ============================================================
        # 数据增强策略 - 标签干扰对抗
        # ============================================================
        "hsv_h": 0.015,  # HSV色相抖动
        "hsv_s": 0.7,  # 饱和度变化
        "hsv_v": 0.2,  # 亮度变化
        # ============================================================
        # Heavy Augmentation（强制开启）
        # ============================================================
        "fliplr": 0.5,  # 水平翻转
        "scale": 0.5,  # 缩放范围0.5~1.5
        # ============================================================
        # 优化器配置
        # ============================================================
        "optimizer": "SGD",  # SGD优化器
        "lr0": 0.01,  # 初始学习率
        "momentum": 0.937,  # 动量
        "weight_decay": 0.0005,  # 权重衰减
        "warmup_epochs": 3.0,  # 预热轮数
        "warmup_momentum": 0.8,  # 预热动量
        "warmup_bias_lr": 0.1,  # 预热偏置学习率
        # ============================================================
        # 损失函数配置
        # ============================================================
        "box": 7.5,  # 边框损失权重
        "cls": 0.5,  # 分类损失权重
        "dfl": 1.5,  # Distribution Focal Loss权重
        # ============================================================
        # 防过拟合策略
        # ============================================================
        "label_smoothing": 0.1,  # 标签平滑（防止对噪点过拟合）
        # ============================================================
        # 训练输出配置
        # ============================================================
        "project": "runs/detect",  # 输出项目目录
        "name": "train_bottle",  # 实验名称
        "exist_ok": False,  # 如果存在则报错
        "verbose": True,  # 详细输出
        "seed": 42,  # 随机种子
    }

    # 打印训练配置
    print("\n【训练配置】")
    print("-" * 40)
    for key, value in training_config.items():
        print(f"  {key}: {value}")
    print("-" * 40)

    # ============================================================
    # 3. 开始训练
    # ============================================================
    print("\n开始训练...")
    print("=" * 60)

    results = model.train(**training_config)

    # ============================================================
    # 4. 训练完成
    # ============================================================
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)

    # 输出最佳模型路径
    best_model_path = (
        project_root / "runs" / "detect" / "train_bottle" / "weights" / "best.pt"
    )
    if best_model_path.exists():
        print(f"\n最佳模型路径: {best_model_path}")
    else:
        # 查找最新的训练目录
        train_dir = project_root / "runs" / "detect"
        if train_dir.exists():
            subdirs = sorted(
                [d for d in train_dir.iterdir() if d.is_dir()],
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            if subdirs:
                best_model_path = subdirs[0] / "weights" / "best.pt"
                print(f"\n最佳模型路径: {best_model_path}")

    # 输出训练日志路径
    print(f"\n训练日志: {project_root / 'runs' / 'detect' / 'train_bottle'}")

    return results


if __name__ == "__main__":
    main()

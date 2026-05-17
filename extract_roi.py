#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 饮料瓶ROI提取脚本

功能：
    - 加载训练好的bottle检测模型
    - 对输入图片进行目标检测
    - 自动裁剪检测到的瓶子ROI（向外扩充15% Padding）
    - 保存裁剪结果

使用方法：
    python extract_roi.py --model runs/detect/train_bottle/weights/best.pt

    # 或指定其他模型
    python extract_roi.py --model your_model.pt --source ../compressed/group1
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

from ultralytics import YOLO


def calculate_roi_with_padding(box, img_shape, padding_ratio=0.15):
    """
    计算带Padding的ROI区域

    参数:
        box: 检测框 [x_center, y_center, width, height]（归一化坐标0-1）
        img_shape: 图像尺寸 (height, width)
        padding_ratio: Padding比例（向外扩充15%）

    返回:
        roi: 裁剪后的ROI图像
        roi_coords: (x1, y1, x2, y2) 裁剪坐标
    """
    h, w = img_shape[:2]

    # 转换为像素坐标
    x_center = int(box[0] * w)
    y_center = int(box[1] * h)
    box_w = int(box[2] * w)
    box_h = int(box[3] * h)

    # 计算Padding像素
    pad_w = int(box_w * padding_ratio)
    pad_h = int(box_h * padding_ratio)

    # 计算ROI边界
    x1 = max(0, x_center - box_w // 2 - pad_w)
    y1 = max(0, y_center - box_h // 2 - pad_h)
    x2 = min(w, x_center + box_w // 2 + pad_w)
    y2 = min(h, y_center + box_h // 2 + pad_h)

    return x1, y1, x2, y2


def process_image_group(model, image_dir, output_dir, group_name, padding_ratio=0.15):
    """
    处理一个图片组的ROI提取

    参数:
        model: YOLO模型
        image_dir: 图片目录
        output_dir: 输出目录
        group_name: 组名称（用于日志）
        padding_ratio: Padding比例

    返回:
        stats: 处理统计信息
    """
    # 获取所有图片文件
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(image_dir).glob(f"*{ext}"))
        image_files.extend(Path(image_dir).glob(f"*{ext.upper()}"))

    if not image_files:
        print(f"  [警告] {group_name} 目录中没有找到图片")
        return {"total": 0, "detected": 0, "saved": 0}

    # 创建输出子目录
    group_output_dir = Path(output_dir) / group_name
    group_roi_dir = group_output_dir / "roi"
    group_label_dir = group_output_dir / "labels"
    group_missing_dir = Path(output_dir).parent / "missing" / group_name

    group_roi_dir.mkdir(parents=True, exist_ok=True)
    group_label_dir.mkdir(parents=True, exist_ok=True)
    group_missing_dir.mkdir(parents=True, exist_ok=True)

    stats = {"total": len(image_files), "detected": 0, "saved": 0, "missing": 0}

    print(f"\n处理 {group_name}: {len(image_files)} 张图片")
    print("-" * 40)

    for img_path in tqdm(image_files, desc=f"  {group_name}", leave=False):
        try:
            # 读取图片
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]

            # 执行推理（强制使用CPU）
            results = model(img, verbose=False, device="cpu")

            # 检查是否检测到瓶子
            if (
                len(results) > 0
                and results[0].boxes is not None
                and len(results[0].boxes) > 0
            ):
                # 获取第一个检测框
                box = results[0].boxes[0].xywhn[0].cpu().numpy()  # 归一化坐标

                # 计算带Padding的ROI
                x1, y1, x2, y2 = calculate_roi_with_padding(box, (h, w), padding_ratio)

                # 裁剪ROI
                roi = img[y1:y2, x1:x2]

                if roi.size > 0:
                    # 保存ROI图片 (命名规则: roi_原始文件名)
                    roi_filename = f"roi_{img_path.name}"
                    cv2.imwrite(str(group_roi_dir / roi_filename), roi)

                    # 保存YOLO格式标签
                    label_filename = f"roi_{img_path.stem}.txt"
                    with open(group_label_dir / label_filename, "w") as f:
                        f.write(
                            f"0 {box[0]:.8f} {box[1]:.8f} {box[2]:.8f} {box[3]:.8f}\n"
                        )

                    stats["saved"] += 1

                stats["detected"] += 1
            else:
                # 未检测到瓶子，保存到missing目录
                missing_filename = f"missing_{img_path.name}"
                shutil.copy2(img_path, group_missing_dir / missing_filename)
                stats["missing"] += 1

        except Exception as e:
            print(f"  [错误] 处理 {img_path.name} 时出错: {e}")
            continue

    print(
        f"  检测到: {stats['detected']}/{stats['total']}, 保存ROI: {stats['saved']}, 未检测: {stats['missing']}"
    )

    return stats


def main():
    """主函数"""

    # ============================================================
    # 1. 参数解析
    # ============================================================
    parser = argparse.ArgumentParser(
        description="YOLOv8 饮料瓶ROI提取工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python extract_roi.py
  python extract_roi.py --model runs/detect/train_bottle/weights/best.pt
  python extract_roi.py --model best.pt --source ../processed/group1
  python extract_roi.py --model best.pt --padding 0.2
        """,
    )

    parser.add_argument(
        "--model",
        type=str,
        default="runs/detect/train_bottle/weights/best.pt",
        help="模型权重路径 (default: runs/detect/train_bottle/weights/best.pt)",
    )

    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="图片源目录。如果未指定，则处理processed目录下的所有组",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output/roi",
        help="输出目录 (default: output/roi)",
    )

    parser.add_argument(
        "--padding",
        type=float,
        default=0.15,
        help="ROI向外扩充的Padding比例 (default: 0.15)",
    )

    parser.add_argument(
        "--conf", type=float, default=0.25, help="检测置信度阈值 (default: 0.25)"
    )

    args = parser.parse_args()

    # ============================================================
    # 2. 加载模型
    # ============================================================
    print("=" * 60)
    print("YOLOv8 饮料瓶ROI提取工具")
    print("=" * 60)

    model_path = project_root / args.model
    if not model_path.exists():
        print(f"\n[错误] 模型文件不存在: {model_path}")
        print("\n请先运行训练脚本:")
        print("  python train.py")
        sys.exit(1)

    print(f"\n加载模型: {model_path}")
    model = YOLO(str(model_path))
    model.to("cpu")  # 强制使用CPU

    # ============================================================
    # 3. 确定处理范围
    # ============================================================
    output_dir = project_root / args.output

    if args.source:
        # 处理指定目录
        source_dir = Path(args.source)
        if not source_dir.exists():
            print(f"[错误] 源目录不存在: {source_dir}")
            sys.exit(1)

        group_name = (
            source_dir.parent.name
            if source_dir.parent.name != "processed"
            else source_dir.name
        )
        print(f"\n处理目录: {source_dir}")
        print(f"输出目录: {output_dir / group_name}")

        stats = process_image_group(
            model, source_dir, output_dir, group_name, args.padding
        )

    else:
        # 处理processed目录下所有组
        processed_dir = project_root.parent / "processed"

        if not processed_dir.exists():
            print(f"[错误] processed目录不存在: {processed_dir}")
            sys.exit(1)

        print(f"\n图片源: {processed_dir}")
        print(f"输出目录: {output_dir}")
        print(f"Padding比例: {args.padding * 100}%")

        # 统计信息
        total_stats = {"total": 0, "detected": 0, "saved": 0}

        # 处理各个组
        for group_name in ["group1", "group2", "group-failed"]:
            group_dir = processed_dir / group_name / "images"

            if not group_dir.exists():
                print(f"\n跳过 {group_name}: 目录不存在")
                continue

            stats = process_image_group(
                model, group_dir, output_dir, group_name, args.padding
            )

            for key in total_stats:
                total_stats[key] += stats[key]

        # 打印总体统计
        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        print(f"  总图片数: {total_stats['total']}")
        print(f"  检测到瓶子: {total_stats['detected']}")
        print(f"  保存ROI: {total_stats['saved']}")

    print(f"\n输出目录: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

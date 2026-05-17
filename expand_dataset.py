#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集扩张脚本

功能：
    - 读取training-READONLY中已标注的图片
    - 应用多种数据增强方法
    - 同步变换YOLO格式标签
    - 保存到training-SCALED目录

使用方法：
    python expand_dataset.py
"""

import os
import sys
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

project_root = Path(__file__).parent.resolve()

SOURCE_A = project_root / "training-ORG" / "training-READONLY" / "A"
SOURCE_B = project_root / "training-ORG" / "training-READONLY" / "B"
TARGET_A = project_root / "training-ORG" / "training-SCALED" / "A"
TARGET_B = project_root / "training-ORG" / "training-SCALED" / "B"

TARGET_COUNTS = {
    "group1": 80,
    "group2": 170,
    "group-failed": 250,
}

AUGMENTATIONS = [
    {"type": "flipx", "params": {"flip": 1}, "label_transform": "flipx"},
    {"type": "flipy", "params": {"flip": 0}, "label_transform": "flipy"},
    {"type": "rot15", "params": {"angle": 15}, "label_transform": "rotate"},
    {"type": "rot-15", "params": {"angle": -15}, "label_transform": "rotate"},
    {"type": "rot30", "params": {"angle": 30}, "label_transform": "rotate"},
    {"type": "rot-30", "params": {"angle": -30}, "label_transform": "rotate"},
    {"type": "rot45", "params": {"angle": 45}, "label_transform": "rotate"},
    {"type": "rot-45", "params": {"angle": -45}, "label_transform": "rotate"},
    {"type": "scale08", "params": {"scale": 0.8}, "label_transform": "scale"},
    {"type": "scale12", "params": {"scale": 1.2}, "label_transform": "scale"},
    {"type": "bright07", "params": {"brightness": 0.7}, "label_transform": "none"},
    {"type": "bright13", "params": {"brightness": 1.3}, "label_transform": "none"},
    {"type": "satur07", "params": {"saturation": 0.7}, "label_transform": "none"},
    {"type": "satur13", "params": {"saturation": 1.3}, "label_transform": "none"},
]


def apply_augmentation(img, aug_type, params):
    """应用图像增强"""
    if aug_type == "flipx" or aug_type == "flipy":
        flip_code = params["flip"]
        return cv2.flip(img, flip_code)

    elif aug_type.startswith("rot"):
        angle = params["angle"]
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, matrix, (w, h), borderValue=(114, 114, 114))

    elif aug_type.startswith("scale"):
        scale = params["scale"]
        h, w = img.shape[:2]
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        if scale < 1.0:
            canvas = np.full((h, w, 3), 114, dtype=np.uint8)
            dx, dy = (w - new_w) // 2, (h - new_h) // 2
            canvas[dy : dy + new_h, dx : dx + new_w] = resized
            return canvas
        else:
            return resized[:h, :w]

    elif aug_type.startswith("bright"):
        factor = params["brightness"]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv = hsv.astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
        hsv[:, :, 2] = hsv[:, :, 2].astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    elif aug_type.startswith("satur"):
        factor = params["saturation"]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv = hsv.astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
        hsv[:, :, 1] = hsv[:, :, 1].astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return img


def transform_label(label_line, transform_type, img_shape, params=None):
    """同步变换YOLO格式标签"""
    parts = label_line.strip().split()
    if len(parts) < 5:
        return label_line

    cls = parts[0]
    x_center = float(parts[1])
    y_center = float(parts[2])
    width = float(parts[3])
    height = float(parts[4])

    if transform_type == "flipx":
        x_center = 1.0 - x_center

    elif transform_type == "flipy":
        y_center = 1.0 - y_center

    elif transform_type == "rotate":
        angle = params["angle"]
        angle_rad = np.radians(-angle)
        x_center_new = x_center - 0.5
        y_center_new = y_center - 0.5
        new_x = x_center_new * np.cos(angle_rad) - y_center_new * np.sin(angle_rad)
        new_y = x_center_new * np.sin(angle_rad) + y_center_new * np.cos(angle_rad)
        x_center = np.clip(new_x + 0.5, 0, 1)
        y_center = np.clip(new_y + 0.5, 0, 1)

    elif transform_type == "scale":
        scale = params["scale"]
        x_center = (x_center - 0.5) / scale + 0.5
        y_center = (y_center - 0.5) / scale + 0.5
        width = width / scale
        height = height / scale
        x_center = np.clip(x_center, 0, 1)
        y_center = np.clip(y_center, 0, 1)

    x_center = np.clip(x_center, 0, 1)
    y_center = np.clip(y_center, 0, 1)
    width = np.clip(width, 0.001, 1)
    height = np.clip(height, 0.001, 1)

    return f"{cls} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}\n"


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def copy_original_data():
    """复制原始数据到目标目录（从B目录复制，保持文件名对应关系）"""
    print("=" * 60)
    print("步骤1: 复制原始数据")
    print("=" * 60)

    for group in ["group1", "group2", "group-failed"]:
        src_b_images = SOURCE_B / group / "images"
        src_b_labels = SOURCE_B / group / "labels"
        dst_a = TARGET_A / group
        dst_b_images = TARGET_B / group / "images"
        dst_b_labels = TARGET_B / group / "labels"

        ensure_dir(dst_a)
        ensure_dir(dst_b_images)
        ensure_dir(dst_b_labels)

        if src_b_images.exists():
            for img_file in src_b_images.glob("*.jpg"):
                # 复制到B目录images（保持原始文件名）
                shutil.copy2(img_file, dst_b_images / img_file.name)
                # 同时复制到A目录
                shutil.copy2(img_file, dst_a / img_file.name)

        if src_b_labels.exists():
            for label_file in src_b_labels.glob("*.txt"):
                shutil.copy2(label_file, dst_b_labels / label_file.name)

        orig_count = len(list(dst_a.glob("*.jpg"))) if dst_a.exists() else 0
        print(f"  {group}: 复制 {orig_count} 张原始图片")

    copy_metadata()


def copy_metadata():
    """复制元数据文件"""
    for group in ["group1", "group2", "group-failed"]:
        src_classes = SOURCE_B / group / "classes.txt"
        src_notes = SOURCE_B / group / "notes.json"

        if src_classes.exists():
            shutil.copy2(src_classes, TARGET_B / group / "classes.txt")
        if src_notes.exists():
            shutil.copy2(src_notes, TARGET_B / group / "notes.json")


def augment_group(group_name):
    """对单个组进行数据增强"""
    src_a = TARGET_A / group_name
    src_labels = TARGET_B / group_name / "labels"
    dst_a = TARGET_A / group_name
    dst_labels = TARGET_B / group_name / "labels"

    current_count = len(list(dst_a.glob("*.jpg")))
    target_count = TARGET_COUNTS.get(group_name, 80)
    need_augment = target_count - current_count

    if need_augment <= 0:
        print(f"  {group_name}: 已满足 ({current_count}/{target_count})")
        return

    print(
        f"  {group_name}: 当前 {current_count}, 目标 {target_count}, 需生成 {need_augment}"
    )

    existing_imgs = sorted(list(dst_a.glob("*.jpg")))
    used_augmentations = {}

    for aug in AUGMENTATIONS:
        if need_augment <= 0:
            break

        aug_type = aug["type"]

        for img_file in existing_imgs:
            if need_augment <= 0:
                break

            img = cv2.imread(str(img_file))
            if img is None:
                continue

            label_file = src_labels / f"{img_file.stem}.txt"
            if not label_file.exists():
                continue

            with open(label_file, "r") as f:
                original_labels = f.read()

            aug_img = apply_augmentation(img, aug_type, aug["params"])

            new_filename = f"{img_file.stem}_{aug_type}.jpg"
            new_label_filename = f"{img_file.stem}_{aug_type}.txt"

            cv2.imwrite(str(dst_a / new_filename), aug_img)
            cv2.imwrite(str(dst_b_images / new_filename), aug_img) if hasattr(
                locals(), "dst_b_images"
            ) else None

            with open(dst_labels / new_label_filename, "w") as f:
                for line in original_labels.strip().split("\n"):
                    if line.strip():
                        transformed = transform_label(
                            line, aug["label_transform"], None, aug["params"]
                        )
                        f.write(transformed)

            need_augment -= 1

    final_count = len(list(dst_a.glob("*.jpg")))
    print(f"  {group_name}: 增强完成, 共 {final_count} 张")


def main():
    print("=" * 60)
    print("数据集扩张工具")
    print("=" * 60)
    print(f"源目录 A: {SOURCE_A}")
    print(f"源目录 B: {SOURCE_B}")
    print(f"目标目录 A: {TARGET_A}")
    print(f"目标目录 B: {TARGET_B}")
    print(f"目标数量: {TARGET_COUNTS}")
    print("=" * 60)

    ensure_dir(TARGET_A)
    ensure_dir(TARGET_B)

    copy_original_data()

    print("\n" + "=" * 60)
    print("步骤2: 数据增强")
    print("=" * 60)

    for group in ["group1", "group2", "group-failed"]:
        print(f"\n处理 {group}...")

        src_a = TARGET_A / group
        dst_b_images = TARGET_B / group / "images"
        dst_b_labels = TARGET_B / group / "labels"

        current_count = len(list(src_a.glob("*.jpg")))
        target_count = TARGET_COUNTS.get(group, 80)
        need_augment = target_count - current_count

        if need_augment <= 0:
            print(f"  {group}: 已满足 ({current_count}/{target_count})")
            continue

        print(
            f"  {group}: 当前 {current_count}, 目标 {target_count}, 需生成 {need_augment}"
        )

        existing_imgs = sorted(list(src_a.glob("*.jpg")))

        augmentation_cycle = []
        for aug in AUGMENTATIONS:
            augmentation_cycle.append(aug)

        aug_idx = 0
        while need_augment > 0 and aug_idx < len(augmentation_cycle) * 3:
            aug = augmentation_cycle[aug_idx % len(augmentation_cycle)]
            aug_idx += 1

            for img_file in existing_imgs:
                if need_augment <= 0:
                    break

                img = cv2.imread(str(img_file))
                if img is None:
                    continue

                label_file = dst_b_labels / f"{img_file.stem}.txt"
                if not label_file.exists():
                    label_file = TARGET_B / group / "labels" / f"{img_file.stem}.txt"
                if not label_file.exists():
                    continue

                with open(label_file, "r") as f:
                    original_labels = f.read()

                aug_img = apply_augmentation(img, aug["type"], aug["params"])

                new_filename = f"{img_file.stem}_{aug['type']}.jpg"
                new_label_filename = f"{img_file.stem}_{aug['type']}.txt"

                cv2.imwrite(str(src_a / new_filename), aug_img)
                cv2.imwrite(str(dst_b_images / new_filename), aug_img)

                with open(dst_b_labels / new_label_filename, "w") as f:
                    for line in original_labels.strip().split("\n"):
                        if line.strip():
                            transformed = transform_label(
                                line, aug["label_transform"], None, aug["params"]
                            )
                            f.write(transformed)

                need_augment -= 1

        final_count = len(list(src_a.glob("*.jpg")))
        print(f"  {group}: 增强完成, 共 {final_count} 张")

    print("\n" + "=" * 60)
    print("数据集扩张完成!")
    print("=" * 60)

    for group in ["group1", "group2", "group-failed"]:
        final = len(list((TARGET_A / group).glob("*.jpg")))
        print(f"  {group}: {final} 张")

    total = sum(
        len(list((TARGET_A / g).glob("*.jpg")))
        for g in ["group1", "group2", "group-failed"]
    )
    print(f"  总计: {total} 张")
    print("=" * 60)


if __name__ == "__main__":
    main()

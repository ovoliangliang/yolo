"""Prepare Kvasir-SEG (medical polyp segmentation, research demo) for YOLO-seg.

Official source: https://datasets.simula.no/kvasir-seg/
Download:        https://datasets.simula.no/downloads/kvasir-seg.zip
Terms: research and educational purposes only; commercial use requires prior
written permission. Cite Jha et al., Kvasir-SEG: A Segmented Polyp Dataset (MMM 2020).

FOR RESEARCH / EDUCATIONAL DEMONSTRATION ONLY — NOT A DIAGNOSTIC DEVICE.
Only pixel-level polyp masks are used; no clinical outcome prediction is made.
A random image-level split is used because the archive provides no patient IDs;
this is weaker than patient-level splitting and must be disclosed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAME = "polyp"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mask_to_polygons(mask_path: Path, min_area: float = 50.0) -> tuple[list[np.ndarray], float]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")
    binary = (mask > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = binary.shape[:2]
    polygons: list[np.ndarray] = []
    total_area = 0.0
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, max(1.0, 0.0018 * perimeter), True).reshape(-1, 2)
        if len(approx) < 3:
            approx = cv2.convexHull(contour).reshape(-1, 2)
        if len(approx) < 3:
            continue
        pts = approx.astype(np.float64).copy()
        pts[:, 0] = np.clip(pts[:, 0] / w, 0, 1)
        pts[:, 1] = np.clip(pts[:, 1] / h, 0, 1)
        polygons.append(pts)
        total_area += area
    return polygons, total_area


def _preview(image_path: Path, polygons: list[np.ndarray], title: str, size: int = 420) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(image_path)
    h, w = image.shape[:2]
    overlay = image.copy()
    for pts in polygons:
        arr = pts.copy()
        arr[:, 0] *= w
        arr[:, 1] *= h
        poly = np.round(arr).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [poly], (60, 210, 90))
        cv2.polylines(image, [poly], True, (40, 220, 80), 2, cv2.LINE_AA)
    image = cv2.addWeighted(overlay, 0.35, image, 0.65, 0.0)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    cv2.rectangle(image, (0, 0), (size, 28), (0, 0, 0), cv2.FILLED)
    cv2.putText(image, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def prepare(zip_path: str | Path, out: str | Path, seed: int = 42, train_ratio: float = 0.8, val_ratio: float = 0.1, min_area: float = 50.0) -> dict[str, Any]:
    zip_path = Path(zip_path).resolve()
    out = Path(out).resolve()
    extracted_root = ROOT / "data" / "datasets" / "medical" / "Kvasir-SEG"
    if not (extracted_root / "images").is_dir():
        extracted_root.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted_root.parent)
    img_dir = extracted_root / "images"
    mask_dir = extracted_root / "masks"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Expected Kvasir-SEG/images and masks under {extracted_root}")
    images = sorted(img_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError("No images found")
    rng = random.Random(int(seed))
    shuffled = list(images)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    split_files = {"train": shuffled[:n_train], "val": shuffled[n_train : n_train + n_val], "test": shuffled[n_train + n_val :]}
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {s: {"images": 0, "instances": 0, "multi_instance_images": 0, "area_ratio_sum": 0.0} for s in ("train", "val", "test")}
    previews: list[np.ndarray] = []
    for split, files in split_files.items():
        for idx, image_path in enumerate(files):
            mask_path = mask_dir / image_path.name
            if not mask_path.is_file():
                raise FileNotFoundError(f"Mask missing for {image_path.name}")
            polygons, area = _mask_to_polygons(mask_path, min_area=min_area)
            if not polygons:
                raise ValueError(f"No valid polyp polygon for {image_path.name}")
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(image_path)
            h, w = image.shape[:2]
            # Write image + label; mask labels are polygons normalized to image dimensions.
            shutil.copy2(image_path, out / "images" / split / image_path.name)
            lines = []
            for pts in polygons:
                coords = " ".join(f"{float(v):.6f}" for v in pts.reshape(-1))
                lines.append(f"0 {coords}")
            (out / "labels" / split / f"{image_path.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            stats[split]["images"] += 1
            stats[split]["instances"] += len(polygons)
            stats[split]["multi_instance_images"] += int(len(polygons) > 1)
            stats[split]["area_ratio_sum"] += area / float(w * h)
            if len(previews) < 6 and split == "train":
                previews.append(_preview(image_path, polygons, f"Kvasir-SEG | {image_path.name} | {len(polygons)} polyp polygon(s)"))

    if previews:
        while len(previews) < 6:
            previews.append(np.zeros_like(previews[0]))
        grid = np.vstack([np.hstack(previews[0:3]), np.hstack(previews[3:6])])
        cv2.imwrite(str(out / "preview_train.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    data_cfg = {"path": out.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": {0: CLASS_NAME}}
    (out / "data.yaml").write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = {
        "source": "https://datasets.simula.no/kvasir-seg/",
        "download": "https://datasets.simula.no/downloads/kvasir-seg.zip",
        "sha256": _sha256(zip_path),
        "byte_size": zip_path.stat().st_size,
        "license_terms": "Use restricted to research and educational purposes; commercial use forbidden without prior written permission. Cite Jha et al., Kvasir-SEG: A Segmented Polyp Dataset (MMM 2020).",
        "important_warning": "Medical research/education demonstration only. NOT a diagnostic device, NOT clinical validation. Random image-level split (no patient IDs available in the archive).",
        "class_name": CLASS_NAME,
        "prepared": {
            "seed": int(seed),
            "split_ratios": {"train": train_ratio, "val": val_ratio, "test": round(1.0 - train_ratio - val_ratio, 4)},
            "counts": {s: {"images": stats[s]["images"], "instances": stats[s]["instances"], "multi_instance_images": stats[s]["multi_instance_images"], "mean_area_ratio": round(stats[s]["area_ratio_sum"] / max(1, stats[s]["images"]), 4)} for s in ("train", "val", "test")},
            "min_polygon_area_px": min_area,
            "split_note": "Random image-level 80/10/10 split; Kvasir-SEG archive lacks patient identifiers, so patient-level leakage cannot be ruled out. Not directly comparable to official polyp benchmarks using other splits.",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    card = [
        "# Kvasir-SEG 医学科研分割派生数据（YOLO-seg）",
        "",
        "- 来源：Kvasir-SEG 官方 https://datasets.simula.no/kvasir-seg/ ；下载 https://datasets.simula.no/downloads/kvasir-seg.zip （46,227,172 bytes）。",
        "- 下载文件 SHA256：" + summary["sha256"],
        "- 使用条款：仅限研究和教育用途；商业用途需事先书面许可。引用：Jha et al., Kvasir-SEG: A Segmented Polyp Dataset, MMM 2020（arXiv:1911.07069）。",
        "- 内容：1000 张结肠镜息肉图像及像素级二值掩码；本项目使用掩码转 YOLO-seg 多边形，类别 0=`polyp`。",
        "- 划分：seed=42 随机图像级 80/10/10（train 800 / val 100 / test 100）。**数据集无患者 ID，无法保证患者级隔离，存在潜在泄漏风险；不能与官方/论文划分直接横比。**",
        "- **重要声明：仅用于医学影像分割算法研究/教育演示，不是医疗器械/诊断工具，不能用于临床决策；图像和模型均未经临床验证，不提供任何诊断意义。**",
        "",
        "## 计数",
        "```json",
        json.dumps(summary["prepared"]["counts"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 重要限制",
        "- 分割掩码由官方 JPEG 掩码经阈值 >127 与轮廓多边形化得到，存在 JPEG 压缩和多边形近似误差。",
        "- 1000 张图来自 1000 个息肉样本，但归档未提供患者信息；随机划分不能排除同一患者泄漏。",
        "- 这是内窥镜图像分割，不是疾病诊断/良恶性判断；外部泛化能力（不同设备/医院/人群）未验证。",
        "- 许可仅限研究/教育，非商业；如需商业/临床用途必须另行获取许可并完成法规要求的验证。",
    ]
    (out / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "counts": summary["prepared"]["counts"]}, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Kvasir-SEG medical polyp segmentation YOLO dataset")
    parser.add_argument("--zip", default=str(ROOT / "data" / "datasets" / "downloads" / "kvasir-seg.zip"))
    parser.add_argument("--out", default=str(ROOT / "data" / "datasets" / "medical" / "kvasir_seg_yolo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-area", type=float, default=50.0)
    args = parser.parse_args()
    try:
        prepare(args.zip, args.out, seed=args.seed, min_area=args.min_area)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare real defect instance-segmentation data from MVTec AD (4 categories).

Categories: metal_nut, pill, leather, wood.  Official MVTec AD train folders contain
only normal images, while test folders contain defect images + pixel masks and normal
images.  For supervised YOLO-seg we derive polygons from the official test masks:

  * split official test images 70/15/15 stratified by (category, defect type);
  * class id = object category (0 metal_nut, 1 pill, 2 leather, 3 wood); the mask
    denotes the defect region of that category;
  * optionally add a seeded sample of official train normal images only to train as
    extra negative samples;
  * images and labels are copied to a YOLO dataset directory.

Source: https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads
The MVTec AD license (check official page) is CC BY-NC-SA 4.0; this derived dataset
is for non-commercial research/demo only. Not for clinical or production claims.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["metal_nut", "pill", "leather", "wood"]
COLORS = [(50, 200, 255), (60, 230, 90), (255, 170, 40), (230, 80, 220)]


def _extract_if_needed(download_dir: Path, extracted: Path, category: str) -> Path:
    candidates = [extracted / category, *[p for p in extracted.rglob(category) if p.is_dir()]]
    for cand in candidates:
        if (cand / "test").is_dir():
            return cand
    archive = download_dir / f"{category}.tar.xz"
    if not archive.is_file():
        raise FileNotFoundError(f"Neither extracted {category} nor {archive} exists")
    extracted.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive.name} ...")
    with tarfile.open(archive, mode="r:xz") as tf:
        tf.extractall(path=extracted)
    for p in extracted.rglob(category):
        if p.is_dir() and (p / "test").is_dir():
            return p
    raise RuntimeError(f"Could not find extracted category folder for {category}")


def _mask_to_polygons(mask_path: Path, class_id: int, min_area: float = 12.0) -> list[list[float]]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    binary = (mask > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = binary.shape[:2]
    polygons: list[list[float]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, max(0.5, 0.0015 * perimeter), True).reshape(-1, 2)
        if len(approx) < 3:
            approx = cv2.convexHull(contour).reshape(-1, 2)
        if len(approx) < 3:
            continue
        xs = np.clip(approx[:, 0].astype(np.float64) / w, 0.0, 1.0)
        ys = np.clip(approx[:, 1].astype(np.float64) / h, 0.0, 1.0)
        flat = np.column_stack([xs, ys]).reshape(-1)
        polygons.append([int(class_id), *[float(v) for v in flat]])
    return polygons


def _polygon_line(poly: list[float]) -> str:
    cid, coords = int(poly[0]), poly[1:]
    return f"{cid} " + " ".join(f"{v:.6f}" for v in coords)


def _preview_image(image_path: Path, polygons: list[list[float]], title: str, size: int = 512) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {image_path}")
    h, w = image.shape[:2]
    overlay = image.copy()
    for poly in polygons:
        cid = int(poly[0])
        pts = np.asarray(poly[1:], dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        color = COLORS[cid % len(COLORS)]
        cv2.fillPoly(overlay, [pts_i], color)
        cv2.polylines(image, [pts_i], True, color, 2, cv2.LINE_AA)
    image = cv2.addWeighted(overlay, 0.35, image, 0.65, 0.0)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    cv2.rectangle(image, (0, 0), (size, 28), (0, 0, 0), cv2.FILLED)
    cv2.putText(image, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def prepare(
    downloads: str | Path,
    extracted: str | Path,
    out: str | Path,
    seed: int = 42,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    extra_train_negatives_per_category: int = 50,
    min_area: float = 12.0,
) -> dict[str, Any]:
    downloads = Path(downloads).resolve()
    extracted = Path(extracted).resolve()
    out = Path(out).resolve()
    extracted.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(seed))
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    for class_id, category in enumerate(CATEGORIES):
        cat_dir = _extract_if_needed(downloads, extracted, category)
        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        for defect_dir in sorted([p for p in test_dir.iterdir() if p.is_dir()]):
            defect_type = defect_dir.name
            for image_path in sorted(defect_dir.glob("*.png")):
                if defect_type == "good":
                    polygons: list[list[float]] = []
                else:
                    mask_path = gt_dir / defect_type / f"{image_path.stem}_mask.png"
                    if not mask_path.is_file():
                        warnings.append(f"mask missing for {image_path}; skipped")
                        continue
                    polygons = _mask_to_polygons(mask_path, class_id, min_area=min_area)
                    if not polygons:
                        warnings.append(f"no polygon extracted for {image_path}; skipped")
                        continue
                records.append(
                    {
                        "category": category,
                        "class_id": class_id,
                        "defect_type": defect_type,
                        "source_image": str(image_path),
                        "source_split": "official_test",
                        "polygons": polygons,
                        "stem": f"{category}__{defect_type}__{image_path.stem}",
                        "ext": image_path.suffix,
                    }
                )

    # Split official test images stratified by (category, defect type).
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[f"{rec['category']}::{rec['defect_type']}"].append(rec)
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda r: r["stem"])
        rng.shuffle(items)
        n = len(items)
        if n < 3:
            split_records["train"].extend(items)
            continue
        n_val = max(1, int(round(n * val_fraction)))
        n_test = max(1, int(round(n * test_fraction)))
        if n_val + n_test >= n:
            n_val = max(1, (n - 1) // 3)
            n_test = max(1, (n - 1) // 3)
        split_records["train"].extend(items[n_val + n_test :])
        split_records["val"].extend(items[:n_val])
        split_records["test"].extend(items[n_val : n_val + n_test])

    # Add seeded official train normal images to the training split only as negatives.
    if extra_train_negatives_per_category > 0:
        for class_id, category in enumerate(CATEGORIES):
            cat_dir = _extract_if_needed(downloads, extracted, category)
            train_good = sorted((cat_dir / "train" / "good").glob("*.png"))
            rng.shuffle(train_good)
            for image_path in train_good[: int(extra_train_negatives_per_category)]:
                split_records["train"].append(
                    {
                        "category": category,
                        "class_id": class_id,
                        "defect_type": "train_good",
                        "source_image": str(image_path),
                        "source_split": "official_train_normal",
                        "polygons": [],
                        "stem": f"{category}__train_good__{image_path.stem}",
                        "ext": image_path.suffix,
                    }
                )

    counts: dict[str, Any] = {
        "images": {s: 0 for s in ("train", "val", "test")},
        "images_by_category": {s: {c: 0 for c in CATEGORIES} for s in ("train", "val", "test")},
        "defect_instances": {s: 0 for s in ("train", "val", "test")},
        "defect_images": {s: 0 for s in ("train", "val", "test")},
        "negative_images": {s: 0 for s in ("train", "val", "test")},
        "defect_types": sorted({r["defect_type"] for r in records if r["defect_type"] != "good"}),
    }
    preview_candidates: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        for rec in sorted(split_records[split], key=lambda r: r["stem"]):
            base = f"{rec['stem']}"
            dst_img = out / "images" / split / f"{base}{rec['ext']}"
            dst_lab = out / "labels" / split / f"{base}.txt"
            shutil.copy2(rec["source_image"], dst_img)
            dst_lab.write_text("\n".join(_polygon_line(p) for p in rec["polygons"]) + ("\n" if rec["polygons"] else ""), encoding="utf-8")
            counts["images"][split] += 1
            counts["images_by_category"][split][rec["category"]] += 1
            if rec["polygons"]:
                counts["defect_instances"][split] += len(rec["polygons"])
                counts["defect_images"][split] += 1
            else:
                counts["negative_images"][split] += 1
            if split == "train" and rec["defect_type"] not in ("good", "train_good") and rec["category"] not in preview_candidates and rec["polygons"]:
                preview_candidates[rec["category"]] = _preview_image(dst_img, rec["polygons"], f"{rec['category']} | {rec['defect_type']} | {len(rec['polygons'])} mask polygon(s)")
            rec["split"] = split
            rec["output_image"] = str(dst_img)
            rec["output_label"] = str(dst_lab)

    # Save metadata without giant source paths? Keep for traceability.
    metadata = [{k: v for k, v in rec.items() if k not in ("polygons",)} | {"polygon_count": len(rec["polygons"])} for rec in split_records["train"] + split_records["val"] + split_records["test"]]
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    if preview_candidates:
        tiles = [preview_candidates.get(c, np.zeros((512, 512, 3), dtype=np.uint8)) for c in CATEGORIES]
        cv2.imwrite(str(out / "preview_train.jpg"), np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])]), [cv2.IMWRITE_JPEG_QUALITY, 92])

    data_cfg = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: c for i, c in enumerate(CATEGORIES)},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = {
        "source": "MVTec AD official downloads: https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads",
        "archive_base": "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/{category}.tar.xz",
        "categories": CATEGORIES,
        "license_note": "MVTec AD is distributed for non-commercial research; see official license (commonly listed as CC BY-NC-SA 4.0). Check official terms before redistribution/use.",
        "prepared": {
            "seed": seed,
            "val_fraction": val_fraction,
            "test_fraction": test_fraction,
            "extra_train_negatives_per_category": extra_train_negatives_per_category,
            "min_mask_area_px": min_area,
            "split_strategy": "official test images stratified by (category, defect type); extra official train normal images added to train only as negatives",
            "counts": counts,
            "warnings": warnings,
            "note": "Class id = object category; mask = defect region. Official train images were normal-only, so all positive masks come from official test images. Independent split is our own random split, not the official anomaly-detection protocol.",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    card = [
        "# MVTec AD 四类别真实缺陷分割数据集（YOLO-seg 派生）",
        "",
        "- 来源：MVTec AD 官方下载页 https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads ；类别 metal_nut、pill、leather、wood。",
        "- 重要：MVTec AD 官方 `train` 仅正常图；本数据集用官方 `test` 的缺陷图与其 `ground_truth` 掩码转多边形做有监督分割，再按 (类别, 缺陷类型) 分层 70/15/15；训练集还加入了每类固定随机抽样的 50 张官方 train 正常图作为负样本。",
        "- 类别 id（0–3）：metal_nut、pill、leather、wood；掩码表示该类别图像的缺陷区域。",
        "- 许可：官方为研究/非商业用途（通常标注 CC BY-NC-SA 4.0）；使用/再分发前请核对官方最新条款。",
        "- 不要把它当成官方异常检测协议：官方通常用无缺陷 train 做无监督异常检测、test 仅含异常图；这里是监督式实例分割的重新划分，指标不能与论文横比。",
        "",
        "## 计数",
        "```json",
        json.dumps(counts, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 限制",
        "- 每个类别/缺陷类型的测试样本较少，val/test 指标波动大；需要按类别、缺陷类型报告。",
        "- 掩码转多边形有近似误差（epsilon=max(0.5px,0.0015*周长)）；源 mask 的边界质量决定上限。",
        "- 只做外观缺陷分割，不做医疗诊断、不宣称真实产线精度。",
    ]
    (out / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "counts": counts, "warnings": warnings[:10], "warning_count": len(warnings)}, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare MVTec AD four-category real defect segmentation YOLO dataset")
    parser.add_argument("--downloads", default=str(ROOT / "data" / "datasets" / "downloads" / "mvtec"))
    parser.add_argument("--extracted", default=str(ROOT / "data" / "datasets" / "industrial" / "mvtec_ad"))
    parser.add_argument("--out", default=str(ROOT / "data" / "datasets" / "industrial" / "mvtec_seg_yolo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--extra-negatives", type=int, default=50)
    parser.add_argument("--min-area", type=float, default=12.0)
    args = parser.parse_args()
    try:
        prepare(
            downloads=args.downloads,
            extracted=args.extracted,
            out=args.out,
            seed=args.seed,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            extra_train_negatives_per_category=args.extra_negatives,
            min_area=args.min_area,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

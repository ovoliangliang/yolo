"""Prepare a clean, reproducible NEU-DET YOLO split from the public Zenodo archive.

Source archive (CC-BY-4.0): https://zenodo.org/records/16882077
It contains YOLO-format NEU-DET images (steel surface, 6 defect classes, with added
noise 15-30 dB according to the record).  The archive's own split is very uneven
(1770 train / 30 val) and filenames overlap ranges, so this script merges both
splits, removes exact MD5 duplicates, and re-splits 70/15/15 stratified by image
prefix.  This is a *derived* dataset; do not compare its metrics directly to
papers using the original NEU-DET split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
PREFIX_TO_CLASS = {name: i for i, name in enumerate(CLASS_NAMES)}
COLORS = [(50, 200, 255), (60, 230, 90), (255, 170, 40), (230, 80, 220), (60, 220, 240), (255, 80, 80)]


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _parse_label(path: Path) -> tuple[list[list[float]], int]:
    """Validate/clamp normalized YOLO boxes; return (clean_lines, bad_count)."""
    lines: list[list[float]] = []
    bad = 0
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            bad += 1
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, w, h = [float(v) for v in parts[1:]]
        except ValueError:
            bad += 1
            continue
        if cid < 0 or cid >= len(CLASS_NAMES) or w <= 0 or h <= 0:
            bad += 1
            continue
        # Clamp rare border corrections to the valid normalized range.
        cx = min(1.0, max(0.0, cx))
        cy = min(1.0, max(0.0, cy))
        w = min(1.0, max(1e-5, w))
        h = min(1.0, max(1e-5, h))
        lines.append([cid, cx, cy, w, h])
    return lines, bad


def _draw_preview(image_path: Path, label_lines: list[list[float]], title: str) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {image_path}")
    h, w = image.shape[:2]
    for cid, cx, cy, bw, bh in label_lines:
        x1, y1 = int(round((cx - bw / 2) * w)), int(round((cy - bh / 2) * h))
        x2, y2 = int(round((cx + bw / 2) * w)), int(round((cy + bh / 2) * h))
        color = COLORS[cid % len(COLORS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        label = f"{cid}:{CLASS_NAMES[cid]}"
        cv2.putText(image, label, (max(1, x1), max(10, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (w, 18), (0, 0, 0), cv2.FILLED)
    cv2.putText(image, title, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def prepare(source: str | Path, out: str | Path, seed: int = 42, train_ratio: float = 0.70, val_ratio: float = 0.15) -> dict[str, Any]:
    source = Path(source).resolve()
    out = Path(out).resolve()
    if not (source / "images").is_dir() or not (source / "labels").is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ under {source}")
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Require train_ratio>0, val_ratio>=0, train_ratio+val_ratio<1")

    # ---- collect + deduplicate ------------------------------------------------
    records: dict[str, dict[str, Any]] = {}
    duplicates: list[dict[str, str]] = []
    missing_labels: list[str] = []
    for source_split in ("train", "val"):
        img_dir = source / "images" / source_split
        lab_dir = source / "labels" / source_split
        for image_path in sorted(img_dir.glob("*.jpg")):
            label_path = lab_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                missing_labels.append(str(image_path))
                continue
            digest = _md5(image_path)
            if digest in records:
                duplicates.append({"duplicate": str(image_path), "kept": records[digest]["source_image"]})
                continue
            lines, bad = _parse_label(label_path)
            prefix = "_".join(image_path.stem.split("_")[:-1])
            group = prefix if prefix in PREFIX_TO_CLASS else "other"
            records[digest] = {
                "md5": digest,
                "source_image": str(image_path),
                "source_label": str(label_path),
                "source_split": source_split,
                "stem": image_path.stem,
                "group": group,
                "lines": lines,
                "bad_lines": bad,
            }

    # ---- stratified split -----------------------------------------------------
    rng = random.Random(int(seed))
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records.values():
        by_group[rec["group"]].append(rec)
    split_assignments: dict[str, str] = {}
    for group in sorted(by_group):
        items = sorted(by_group[group], key=lambda r: r["md5"])
        rng.shuffle(items)
        n = len(items)
        n_val = int(n * val_ratio)
        n_test = int(n * (1.0 - train_ratio - val_ratio))
        if n >= 3:
            n_val = max(1, n_val)
            n_test = max(1, n_test)
        n_train = n - n_val - n_test
        for index, item in enumerate(items):
            if index < n_train:
                split = "train"
            elif index < n_train + n_val:
                split = "val"
            else:
                split = "test"
            split_assignments[item["md5"]] = split

    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {"images": Counter(), "boxes": Counter(), "boxes_by_class": defaultdict(Counter), "bad_lines": 0}
    previews: list[np.ndarray] = []
    seen_preview_group: set[str] = set()
    for rec in sorted(records.values(), key=lambda r: r["stem"]):
        split = split_assignments[rec["md5"]]
        # Prefix names can collide across the source splits only for identical stems; include md5 in rare collisions.
        dst_stem = rec["stem"]
        dst_img = out / "images" / split / f"{dst_stem}.jpg"
        suffix = 2
        while dst_img.exists():
            dst_img = out / "images" / split / f"{dst_stem}_{suffix}.jpg"
            suffix += 1
        dst_stem_final = dst_img.stem
        dst_lab = out / "labels" / split / f"{dst_stem_final}.txt"
        shutil.copy2(rec["source_image"], dst_img)
        label_text = "\n".join(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in rec["lines"])
        dst_lab.write_text(label_text + ("\n" if label_text else ""), encoding="utf-8")

        stats["images"][split] += 1
        stats["bad_lines"] += rec["bad_lines"]
        for cid, *_ in rec["lines"]:
            stats["boxes"][split] += 1
            stats["boxes_by_class"][split][CLASS_NAMES[cid]] += 1
        if rec["group"] not in seen_preview_group and rec["lines"] and len(previews) < 6:
            seen_preview_group.add(rec["group"])
            previews.append(_draw_preview(dst_img, rec["lines"], f"{rec['group']} | {dst_img.name}"))
    del split_assignments  # only used during copying

    names = {i: name for i, name in enumerate(CLASS_NAMES)}
    data_cfg = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    if previews:
        while len(previews) < 6:
            previews.append(np.zeros_like(previews[0]))
        cv2.imwrite(str(out / "preview_train.jpg"), np.vstack([np.hstack(previews[0:3]), np.hstack(previews[3:6])]), [cv2.IMWRITE_JPEG_QUALITY, 92])

    summary = {
        "source": "https://zenodo.org/records/16882077 (NEU-DET.zip)",
        "source_license": "CC-BY-4.0 (Zenodo record; original NEU-DET credit to its authors)",
        "source_archive_etag_md5": "a62818cfdd92e617890e546ab40945ea",
        "source_desc": "YOLO-format NEU-DET derivative with noise added (15-30 dB per record); original 1800 images / 6 classes",
        "prepared": {
            "seed": int(seed),
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": round(1.0 - train_ratio - val_ratio, 4),
            "images": {k: int(stats["images"][k]) for k in ("train", "val", "test")},
            "boxes": {k: int(stats["boxes"][k]) for k in ("train", "val", "test")},
            "boxes_by_class": {k: {n: int(stats["boxes_by_class"][k].get(n, 0)) for n in CLASS_NAMES} for k in ("train", "val", "test")},
            "bad_lines_skipped_or_clamped": int(stats["bad_lines"]),
            "duplicates_removed": duplicates,
            "missing_labels": missing_labels,
            "note": "Derived re-split for this project; not directly comparable with papers using the original NEU-DET split or clean images.",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    card = [
        "# NEU-DET Public Steel Surface Defect Dataset (derived YOLO split)",
        "",
        "- 原始论文/数据：NEU-DET（东北大学热轧钢带表面缺陷）；本存档来自 Zenodo 16882077，CC-BY-4.0。",
        "- 来源：https://zenodo.org/records/16882077 ；文件 NEU-DET.zip，下载 MD5 与上面摘要一致。",
        "- 该 Zenodo 版本说明：转换为 YOLO 格式、加入 15–30 dB 随机噪声、原划分 1770/30（极不均衡）。",
        "- 本项目处理：合并原 train/val；按图像 MD5 去掉完全重复图；按文件名主类别分层，随机（seed=42）重新划分 70%/15%/15%。",
        "- 类别（6 类）：" + "，".join(f"{i}={n}" for i, n in enumerate(CLASS_NAMES)),
        "- 图像 200×200×3，真实工业表面纹理/噪声；仅用于**缺陷检测**；该数据集没有目标实例分割掩码。",
        "",
        "## 计数",
        "```json",
        json.dumps(summary["prepared"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 使用边界",
        "- 这是公开数据，但不是本项目自采产线数据；图像带噪声且划分由本项目重新生成，不能与论文指标直接横比。",
        "- 同一原始来源的不同缺陷类别/噪声条件存在域差异；测试集只用于最终评估。",
        "- 评测和简历中必须注明数据来源、Zenodo 派生版本和重新划分。",
    ]
    (out / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "counts": summary["prepared"]}, ensure_ascii=False, indent=2))
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare stratified NEU-DET YOLO dataset from extracted public source")
    parser.add_argument("--source", default=str(ROOT / "data" / "datasets" / "industrial" / "NEU-DET"))
    parser.add_argument("--out", default=str(ROOT / "data" / "datasets" / "industrial" / "neu_det_yolo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        prepare(args.source, args.out, seed=args.seed, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

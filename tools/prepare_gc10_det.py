"""Prepare public GC10-DET YOLO data (Zenodo record 16882077) for GVision.

The archive already provides train/val (no test).  We keep its val split as the
test set (never used for tuning) and split the original train into train/val
(90/10 stratified by the first label class).  Class-id->name mapping follows the
common GC10-DET order (0 punching_hole ... 9 waist_fold) and matches sample boxes
we inspected for classes 0-3 (punching hole, weld line, crescent gap, water spot).

Source: https://zenodo.org/records/16882077 (GC10-DET.zip, MD5 f1b760523f7497474b45dc5fc6020432, CC-BY-4.0)
Original dataset credit: Lv et al., Deep Metallic Surface Defect Detection, Sensors 2020.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = [
    "punching_hole",
    "welding_line",
    "crescent_gap",
    "water_spot",
    "oil_spot",
    "silk_spot",
    "inclusion",
    "rolled_pit",
    "crease",
    "waist_fold",
]
CLASS_NAMES_ZH = ["冲孔", "焊缝", "月牙弯", "水斑", "油斑", "丝斑", "异物/夹杂", "压痕/轧坑", "折痕", "腰折"]
COLORS = [(50, 200, 255), (60, 230, 90), (255, 170, 40), (230, 80, 220), (60, 220, 240), (255, 80, 80), (255, 210, 70), (170, 110, 255), (100, 255, 200), (255, 140, 160)]


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _read_label(path: Path) -> list[list[float]]:
    lines: list[list[float]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, w, h = [float(v) for v in parts[1:5]]
        except ValueError:
            continue
        if 0 <= cid < len(CLASS_NAMES) and w > 0 and h > 0:
            lines.append([cid, min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy)), min(1.0, w), min(1.0, h)])
    return lines


def _preview(img_path: Path, lines: list[list[float]], title: str, tw: int = 480, th: int = 234) -> np.ndarray:
    image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {img_path}")
    h, w = image.shape[:2]
    for cid, cx, cy, bw, bh in lines:
        x1, y1 = int(round((cx - bw / 2) * w)), int(round((cy - bh / 2) * h))
        x2, y2 = int(round((cx + bw / 2) * w)), int(round((cy + bh / 2) * h))
        color = COLORS[cid % len(COLORS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{cid}:{CLASS_NAMES[cid]}"
        cv2.putText(image, label, (max(2, x1), max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(image, (0, 0), (tw, 24), (0, 0, 0), cv2.FILLED)
    cv2.putText(image, title, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def prepare(source: str | Path, out: str | Path, seed: int = 42, val_fraction: float = 0.10) -> dict:
    source = Path(source).resolve()
    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for original_split in ("train", "val"):
        for image_path in sorted((source / "images" / original_split).glob("*.jpg")):
            label_path = source / "labels" / original_split / f"{image_path.stem}.txt"
            if not label_path.is_file():
                continue
            lines = _read_label(label_path)
            rec = {"image": image_path, "label": label_path, "stem": image_path.stem, "md5": _md5(image_path), "lines": lines, "original_split": original_split}
            if original_split == "val":
                splits["test"].append(rec)
            else:
                splits["train"].append(rec)

    # Split original train 90/10 stratified by first label class (or empty).
    rng = random.Random(int(seed))
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in splits["train"]:
        key = str(rec["lines"][0][0]) if rec["lines"] else "empty"
        groups[key].append(rec)
    train_pool: list[dict] = []
    val_pool: list[dict] = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda r: r["md5"])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_fraction))) if len(items) >= 2 else 0
        val_pool.extend(items[:n_val])
        train_pool.extend(items[n_val:])

    all_records = {"train": train_pool, "val": val_pool, "test": splits["test"]}
    counts = {"images": {}, "boxes": {}, "boxes_by_class": {}}
    previews: list[np.ndarray] = []
    preview_classes: set[int] = set()
    for split, records in all_records.items():
        counts["images"][split] = len(records)
        counts["boxes"][split] = sum(len(r["lines"]) for r in records)
        bc = Counter()
        for rec in records:
            dst_img = out / "images" / split / f"{rec['stem']}.jpg"
            dst_lab = out / "labels" / split / f"{rec['stem']}.txt"
            shutil.copy2(rec["image"], dst_img)
            text = "\n".join(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in rec["lines"])
            dst_lab.write_text(text + ("\n" if text else ""), encoding="utf-8")
            for cid, *_ in rec["lines"]:
                bc[CLASS_NAMES[cid]] += 1
            if split == "train" and len(previews) < 6 and rec["lines"] and rec["lines"][0][0] not in preview_classes:
                preview_classes.add(rec["lines"][0][0])
                previews.append(_preview(dst_img, rec["lines"], f"{rec['stem']} | {len(rec['lines'])} boxes"))
        counts["boxes_by_class"][split] = {name: int(bc.get(name, 0)) for name in CLASS_NAMES}

    if previews:
        while len(previews) < 6:
            previews.append(np.zeros_like(previews[0]))
        cv2.imwrite(str(out / "preview_train.jpg"), np.vstack([np.hstack(previews[0:3]), np.hstack(previews[3:6])]), [cv2.IMWRITE_JPEG_QUALITY, 92])

    data_cfg = {"path": out.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": {i: n for i, n in enumerate(CLASS_NAMES)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = {
        "source": "https://zenodo.org/records/16882077 (GC10-DET.zip)",
        "source_archive_md5": "f1b760523f7497474b45dc5fc6020432",
        "license": "CC-BY-4.0 per Zenodo record",
        "class_names": {str(i): n for i, n in enumerate(CLASS_NAMES)},
        "class_names_zh": {str(i): n for i, n in enumerate(CLASS_NAMES_ZH)},
        "prepared": {
            "seed": int(seed),
            "val_fraction_of_original_train": val_fraction,
            "split_strategy": "keep archive val as test; split archive train 90/10 stratified by first label class",
            "counts": counts,
            "note": "Mapping 0-9 follows common GC10-DET order; visually checked classes 0-3 sample crops (punching hole, weld line, crescent gap, water spot). Derived split, not directly comparable with papers.",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    card = [
        "# GC10-DET Public Steel Surface Defect Dataset (derived YOLO split)",
        "",
        "- 来源：Zenodo 16882077 的 GC10-DET.zip（CC-BY-4.0；原数据集来自 GC10-DET 论文，作者 Lv 等，Sensors 2020）。",
        "- 压缩包 MD5 与 Zenodo 记录一致：`f1b760523f7497474b45dc5fc6020432`。",
        "- 原始存档：train 1835 张 / val 459 张，图像 2048×1000；本项目保留 val 为 **test**，将原 train 按首个标签类别做 90/10 分层得到 train/val。",
        "- 仅用于**缺陷检测**；该数据集没有实例分割掩码。",
        "",
        "## 类别（10 类）",
        "| id | 英文名 | 中文示意 |",
        "|---:|---|---|",
        *[f"| {i} | {n} | {CLASS_NAMES_ZH[i]} |" for i, n in enumerate(CLASS_NAMES)],
        "",
        "类别顺序按 GC10-DET 常见顺序，已通过抽样框可视化核对 0–3（冲孔、焊缝、月牙弯、水斑）；其余名称按公开类别顺序记录。",
        "",
        "## 计数",
        "```json",
        json.dumps(counts, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 使用边界",
        "- 公开数据，高分辨率工业表面；不等同于本项目自采数据；衍生重划分与加噪（Zenodo 记录说明）可能导致结果不可与论文直接横比。",
        "- 类别不均衡，少数类（如 rolled_pit/crease）样本很少，需分层看每类 AP/召回；测试集只用于最终评估。",
    ]
    (out / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "images": counts["images"], "boxes": counts["boxes"]}, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare public GC10-DET YOLO data")
    parser.add_argument("--source", default=str(ROOT / "data" / "datasets" / "industrial" / "GC10-DET"))
    parser.add_argument("--out", default=str(ROOT / "data" / "datasets" / "industrial" / "gc10_det_yolo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    args = parser.parse_args()
    try:
        prepare(args.source, args.out, seed=args.seed, val_fraction=args.val_fraction)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

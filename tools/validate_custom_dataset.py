"""Validate a custom YOLO detection dataset (e.g. data/datasets/custom_steel/neu_det).

Checks:
- image/label pairs for train/val/test
- every non-empty YOLO label line has class id in names and normalized cx cy w h
- flags missing label files, orphan label files, empty splits and missing images

Usage:
  python tools/validate_custom_dataset.py --dataset data/datasets/custom_steel/neu_det
  python tools/validate_custom_dataset.py --dataset data/datasets/custom_steel/gc10_det --out reports/eda/custom_gc10_check.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def validate_dataset(dataset_dir: str | Path) -> dict[str, Any]:
    d = Path(dataset_dir).resolve()
    cfg = yaml.safe_load((d / "data.yaml").read_text(encoding="utf-8")) or {}
    names = {int(k): str(v) for k, v in (cfg.get("names") or {}).items()}
    report: dict[str, Any] = {"dataset": str(d), "classes": names, "splits": {}, "ok": True}

    for split in SPLITS:
        rel = cfg.get(split)
        if not rel:
            report["splits"][split] = {"error": f"missing '{split}' in data.yaml"}
            report["ok"] = False
            continue
        img_dir = d / str(rel)
        lab_dir = d / str(rel).replace("images", "labels")
        images = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS]) if img_dir.is_dir() else []
        labels = sorted(lab_dir.glob("*.txt")) if lab_dir.is_dir() else []
        label_stems = {p.stem for p in labels}
        image_stems = {p.stem for p in images}
        missing_labels: list[str] = []
        orphan_labels: list[str] = [p.name for p in labels if p.stem not in image_stems]
        invalid_lines: list[dict[str, Any]] = []
        class_counts: Counter[int] = Counter()
        empty_labels = 0
        total_boxes = 0
        for image in images:
            lp = lab_dir / f"{image.stem}.txt"
            if not lp.is_file():
                missing_labels.append(image.name)
                continue
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if not lines:
                empty_labels += 1
                continue
            for line_no, line in enumerate(lines, start=1):
                parts = line.split()
                try:
                    if len(parts) < 5:
                        raise ValueError("need 5 fields")
                    cid = int(float(parts[0]))
                    cx, cy, w, h = [float(v) for v in parts[1:5]]
                    if cid not in names:
                        raise ValueError(f"class id {cid} not in names")
                    if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                        raise ValueError("normalized coordinate outside [0,1]")
                    if w <= 0 or h <= 0:
                        raise ValueError("w/h must be > 0")
                    if cx - w / 2 < -1e-4 or cx + w / 2 > 1.0001 or cy - h / 2 < -1e-4 or cy + h / 2 > 1.0001:
                        raise ValueError("bbox extends outside image")
                except Exception as exc:
                    invalid_lines.append({"file": lp.name, "line": line_no, "error": str(exc), "text": line[:100]})
                    continue
                class_counts[cid] += 1
                total_boxes += 1
        report["splits"][split] = {
            "dir": str(img_dir),
            "images": len(images),
            "label_files": len(labels),
            "boxes": total_boxes,
            "empty_label_files": empty_labels,
            "missing_label_files": missing_labels[:50],
            "missing_label_count": len(missing_labels),
            "orphan_label_files": orphan_labels[:50],
            "orphan_label_count": len(orphan_labels),
            "invalid_lines": invalid_lines[:50],
            "invalid_line_count": len(invalid_lines),
            "class_counts": {names.get(cid, str(cid)): int(n) for cid, n in sorted(class_counts.items())},
        }
        if invalid_lines or orphan_labels:
            report["ok"] = False

    # Training can proceed with zero images technically, but this is a guard for accidental wrong path.
    if not any(report["splits"].get(s, {}).get("images", 0) > 0 for s in ("train", "val")):
        report["ok"] = False
        report.setdefault("warnings", []).append("no images in train/val yet — dataset template is empty")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a custom YOLO detection dataset")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    report = validate_dataset(args.dataset)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        out = Path(args.out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

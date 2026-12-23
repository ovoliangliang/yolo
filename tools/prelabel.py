"""Model-assisted pre-labelling skeleton (human review is mandatory).

Given an already-trained GVision YOLO detection or segmentation weight, write
YOLO-format label files for unlabelled images.  These are *candidate* labels, not
ground truth: an annotator must review/correct every polygon and box before the
files are used for training.  This script is part of the skeleton and was not run
in the documentation stage.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.quality import iter_images  # noqa: E402


def _polygon_line(class_id: int, normalized_points: list[float]) -> str | None:
    values = [float(v) for v in normalized_points]
    if len(values) < 6 or len(values) % 2 != 0:
        return None
    clipped = [min(1.0, max(0.0, v)) for v in values]
    return f"{int(class_id)} " + " ".join(f"{v:.6f}" for v in clipped)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate YOLO candidate labels for human review")
    parser.add_argument("--task", choices=["detect", "segment"], required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="Unlabelled images file/directory")
    parser.add_argument("--out", required=True, help="Output root: labels/*.txt, prelabels_summary.json")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-images", type=int, default=0, help="<=0 means all images")
    parser.add_argument("--copy-images", action="store_true", help="Also copy source images to <out>/images for review")
    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    if not weights.is_file():
        print(f"ERROR: weights not found: {weights}")
        return 2
    files = iter_images(args.source)
    if args.max_images > 0:
        files = files[: args.max_images]
    if not files:
        print(f"ERROR: no images found under {args.source}")
        return 2

    out = Path(args.out).resolve()
    labels_dir = out / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_images:
        (out / "images").mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO

        model = YOLO(str(weights))
    except Exception as exc:
        print(f"MODEL LOAD FAILED: {type(exc).__name__}: {exc}")
        return 1

    summary: list[dict] = []
    for index, file in enumerate(files, start=1):
        try:
            results = model.predict(source=str(file), conf=float(args.conf), imgsz=int(args.imgsz), device=str(args.device), verbose=False)
            result = results[0]
            names = getattr(result, "names", {}) or {}
            lines: list[str] = []
            if args.task == "detect":
                boxes = getattr(result, "boxes", None)
                if boxes is not None and len(boxes):
                    xyxy = boxes.xyxy.detach().cpu().numpy().astype(float)
                    classes = boxes.cls.detach().cpu().numpy().astype(int)
                    height, width = result.orig_shape
                    for (x1, y1, x2, y2), class_id in zip(xyxy, classes):
                        x1, x2 = sorted((float(np.clip(x1, 0, width)), float(np.clip(x2, 0, width))))
                        y1, y2 = sorted((float(np.clip(y1, 0, height)), float(np.clip(y2, 0, height))))
                        bw, bh = x2 - x1, y2 - y1
                        if bw <= 0 or bh <= 0:
                            continue
                        lines.append(
                            f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                            f"{bw / width:.6f} {bh / height:.6f}"
                        )
            else:
                boxes = getattr(result, "boxes", None)
                masks = getattr(result, "masks", None)
                if boxes is not None and masks is not None and len(boxes):
                    classes = boxes.cls.detach().cpu().numpy().astype(int)
                    polygons = masks.xyn
                    for polygon, class_id in zip(polygons, classes):
                        candidate = _polygon_line(int(class_id), np.asarray(polygon).reshape(-1).tolist())
                        if candidate is not None:
                            lines.append(candidate)
            label_path = labels_dir / f"{file.stem}.txt"
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if args.copy_images:
                shutil.copy2(file, out / "images" / file.name)
            entry = {
                "file": file.name,
                "candidate_label": str(label_path),
                "candidate_count": len(lines),
                "status": "candidate_needs_human_review",
            }
            summary.append(entry)
            print(f"[{index}/{len(files)}] {file.name}: {len(lines)} candidate(s)")
        except Exception as exc:
            summary.append({"file": file.name, "error": f"{type(exc).__name__}: {exc}", "status": "failed"})
            print(f"[{index}/{len(files)}] {file.name}: FAILED {type(exc).__name__}: {exc}")

    meta = {
        "task": args.task,
        "weights": str(weights),
        "conf": float(args.conf),
        "imgsz": int(args.imgsz),
        "warning": "Model-generated candidate labels only. Human review is mandatory. Do not treat as ground truth.",
        "files": summary,
    }
    (out / "prelabels_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Pre-labels written: {out} (human review required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Pixel-level Dice/IoU for Kvasir-SEG test predictions (research demo only).

Not a clinical endpoint. Uses YOLO-seg masks at conf=0.25 and compares the union of
predicted mask polygons with the official JPEG mask (threshold>127). Also writes a
4-panel prediction visualization.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _fit_tile(image: np.ndarray, size: int = 512) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Dice/IoU for Kvasir-SEG YOLO-seg test predictions")
    parser.add_argument("--weights", default=str(ROOT / "models" / "kvasir_seg_best.pt"))
    parser.add_argument("--data", default=str(ROOT / "data" / "datasets" / "medical" / "kvasir_seg_yolo" / "data.yaml"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports" / "medical"))
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import YOLO

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8")) or {}
    img_dir = Path(cfg["path"]) / cfg["test"]
    files = sorted(img_dir.glob("*.jpg"))
    gt_dir = ROOT / "data" / "datasets" / "medical" / "Kvasir-SEG" / "masks"
    model = YOLO(str(Path(args.weights).resolve()))
    per_image: list[dict] = []
    vis_candidates: list[dict] = []

    for index, path in enumerate(files, start=1):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        gt_mask = cv2.imread(str(gt_dir / path.name), cv2.IMREAD_GRAYSCALE)
        if gt_mask is None or gt_mask.shape[:2] != (h, w):
            raise ValueError(f"Ground-truth mask missing/shape mismatch: {path.name}")
        gt = gt_mask > 127
        result = model.predict(source=image, imgsz=int(args.imgsz), conf=float(args.conf), iou=0.7, device=str(args.device), verbose=False, retina_masks=True, max_det=100)[0]
        pred = np.zeros((h, w), dtype=bool)
        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        pred_count = 0
        if masks is not None and len(masks.data):
            data = masks.data.detach().cpu().numpy()
            if data.shape[1:] != (h, w):
                data = np.stack([cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for m in data])
            pred = (data > 0.5).any(axis=0)
            pred_count = int(len(data))
        tp = int(np.logical_and(gt, pred).sum())
        fp = int(np.logical_and(~gt, pred).sum())
        fn = int(np.logical_and(gt, ~pred).sum())
        dice = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        iou = tp / max(1, tp + fp + fn)
        per_image.append({"file": path.name, "dice": float(dice), "iou": float(iou), "tp": tp, "fp": fp, "fn": fn, "prediction_count": pred_count})
        if len(vis_candidates) < 4 and pred_count > 0:
            vis = image.copy()
            # GT contour green, predicted contour red + translucent fill
            contours, _ = cv2.findContours((gt.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (60, 230, 70), 3, cv2.LINE_AA)
            overlay = vis.copy()
            if masks is not None:
                try:
                    for poly in masks.xy:
                        pts = np.round(np.asarray(poly)).astype(np.int32).reshape(-1, 1, 2)
                        cv2.fillPoly(overlay, [pts], (40, 40, 255))
                except Exception:
                    pass
            vis = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0.0)
            if masks is not None:
                try:
                    for poly in masks.xy:
                        pts = np.round(np.asarray(poly)).astype(np.int32).reshape(-1, 1, 2)
                        cv2.polylines(vis, [pts], True, (40, 40, 255), 2, cv2.LINE_AA)
                except Exception:
                    pass
            tile = _fit_tile(vis)
            cv2.rectangle(tile, (0, 0), (512, 30), (0, 0, 0), cv2.FILLED)
            cv2.putText(tile, f"Kvasir-SEG test | {path.name} | Dice={dice:.3f}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            vis_candidates.append({"tile": tile, "file": path.name, "dice": float(dice)})
        if index % 25 == 0:
            print(f"processed {index}/{len(files)}", flush=True)

    dices = np.asarray([x["dice"] for x in per_image], dtype=np.float64)
    ious = np.asarray([x["iou"] for x in per_image], dtype=np.float64)
    metrics = {
        "note": "Kvasir-SEG colorectal polyp segmentation research/education demo only — NOT a diagnostic or clinical device. Random image-level split; no patient IDs; not comparable to official benchmarks.",
        "weights": str(Path(args.weights).resolve()),
        "imgsz": int(args.imgsz),
        "conf": float(args.conf),
        "test_images": len(per_image),
        "Dice": {"mean": float(dices.mean()), "median": float(np.median(dices)), "std": float(dices.std()), "p05": float(np.percentile(dices, 5)), "min": float(dices.min()), "max": float(dices.max())},
        "IoU": {"mean": float(ious.mean()), "median": float(np.median(ious)), "std": float(ious.std()), "p05": float(np.percentile(ious, 5)), "min": float(ious.min()), "max": float(ious.max())},
        "dice_lt_0.5": int((dices < 0.5).sum()),
        "empty_predictions": int(sum(1 for x in per_image if x["prediction_count"] == 0)),
        "per_image": per_image,
    }
    (out_dir / "kvasir_dice_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if vis_candidates:
        while len(vis_candidates) < 4:
            vis_candidates.append(vis_candidates[0])
        tiles = [x["tile"] for x in vis_candidates[:4]]
        cv2.imwrite(str(out_dir / "kvasir_predictions.jpg"), np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])]), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_image"}, ensure_ascii=False, indent=2))
    print("Written", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

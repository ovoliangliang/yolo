"""Compare GVision end-to-end predictions with synthetic GT geometry metadata.

Inputs:
  reports/demo/predictions.json  (written by tools/run_demo.py)
  data/datasets/synthetic/gvision_synth/metadata/test.json (ground-truth masks' geometry)

Metrics: center error px/mm, long/short side absolute/relative errors, angle error
for elongated GT objects (long/short >= 1.2), polygon mask IoU, end-to-end status
accuracy. Only valid for the synthetic test split; not a real metrology claim.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.geometry import mask_iou, polygon_to_mask  # noqa: E402


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate synthetic geometry measurements from run_demo predictions")
    parser.add_argument("--predictions", default=str(ROOT / "reports" / "demo" / "predictions.json"))
    parser.add_argument("--metadata", default=str(ROOT / "data" / "datasets" / "synthetic" / "gvision_synth" / "metadata" / "test.json"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "demo" / "measurement_metrics.json"))
    parser.add_argument("--match-radius-px", type=float, default=40.0)
    args = parser.parse_args()

    pred_payload = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    predictions = pred_payload["predictions"] if isinstance(pred_payload, dict) else pred_payload
    metadata_list = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    metadata = {str(item["file_name"]): item for item in metadata_list}

    center_err_px: list[float] = []
    long_abs_px: list[float] = []
    short_abs_px: list[float] = []
    long_rel_pct: list[float] = []
    short_rel_pct: list[float] = []
    angle_err_deg: list[float] = []
    iou_values: list[float] = []
    matched = 0
    missing_pred = 0
    unmatched_pred = 0
    status_correct = 0
    status_total = 0
    status_confusion: dict[str, int] = {"TP_NG": 0, "TN_OK": 0, "FP_NG": 0, "FN_OK": 0}

    for pred in predictions:
        name = str(pred.get("image_name") or Path(str(pred.get("image_path", ""))).name)
        if name not in metadata:
            continue
        gt = metadata[name]
        height, width = int(gt["height"]), int(gt["width"])
        mm_per_px = float(gt["mm_per_px"])
        gt_objects = list(gt["objects"])
        pred_objects = list(pred.get("objects", []))

        # end-to-end status
        actual_ng = bool(gt.get("defects"))
        predicted_ng = pred.get("decision", {}).get("status") == "NG"
        status_total += 1
        status_correct += int(actual_ng == predicted_ng)
        if actual_ng and predicted_ng:
            status_confusion["TP_NG"] += 1
        elif actual_ng and not predicted_ng:
            status_confusion["FN_OK"] += 1
        elif not actual_ng and predicted_ng:
            status_confusion["FP_NG"] += 1
        else:
            status_confusion["TN_OK"] += 1

        used: set[int] = set()
        for pobj in pred_objects:
            pcenter = np.asarray(pobj["center_px"], dtype=np.float64)
            best_idx, best_dist = -1, float("inf")
            for idx, gobj in enumerate(gt_objects):
                if idx in used:
                    continue
                gcenter = np.asarray(gobj["measurement"]["center_px"], dtype=np.float64)
                dist = float(np.linalg.norm(pcenter - gcenter))
                if dist < best_dist:
                    best_idx, best_dist = idx, dist
            if best_idx < 0 or best_dist > args.match_radius_px:
                unmatched_pred += 1
                continue
            used.add(best_idx)
            matched += 1
            gm = gt_objects[best_idx]["measurement"]
            center_err_px.append(best_dist)
            glong, gshort = float(gm["long_side_px"]), float(gm["short_side_px"])
            plong, pshort = float(pobj["long_side_px"]), float(pobj["short_side_px"])
            long_abs_px.append(abs(plong - glong))
            short_abs_px.append(abs(pshort - gshort))
            long_rel_pct.append(abs(plong - glong) / max(1e-9, glong) * 100.0)
            short_rel_pct.append(abs(pshort - gshort) / max(1e-9, gshort) * 100.0)
            if glong / max(1e-9, gshort) >= 1.2:
                diff = abs(float(pobj["angle_deg"]) - float(gm["angle_deg"])) % 180.0
                angle_err_deg.append(min(diff, 180.0 - diff))
            try:
                pred_mask = polygon_to_mask(pobj["polygon_px"], height, width)
                gt_mask = polygon_to_mask(gt_objects[best_idx]["polygon_px"], height, width)
                iou_values.append(mask_iou(pred_mask, gt_mask))
            except Exception:
                pass
        missing_pred += len(gt_objects) - len(used)

    metrics: dict[str, Any] = {
        "note": "Synthetic test split only; ground-truth metadata measured from masks. Not evidence for real-world metrology accuracy.",
        "images": status_total,
        "matched_objects": matched,
        "gt_objects_unmatched_or_missed": missing_pred,
        "pred_objects_unmatched": unmatched_pred,
        "end_to_end_status": {
            "correct": status_correct,
            "total": status_total,
            "accuracy": (status_correct / status_total) if status_total else None,
            "confusion": status_confusion,
        },
        "center_error": {**_stats(center_err_px), "mean_mm": float(np.mean(center_err_px) * mm_per_px) if center_err_px else None},
        "long_side_abs_error": {**_stats(long_abs_px), "mean_mm": float(np.mean(long_abs_px) * mm_per_px) if long_abs_px else None},
        "short_side_abs_error": {**_stats(short_abs_px), "mean_mm": float(np.mean(short_abs_px) * mm_per_px) if short_abs_px else None},
        "long_side_relative_error_pct": _stats(long_rel_pct),
        "short_side_relative_error_pct": _stats(short_rel_pct),
        "angle_error_deg_elongated_gt_only": _stats(angle_err_deg),
        "mask_iou_pred_polygon_vs_gt_polygon": _stats(iou_values),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("Written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

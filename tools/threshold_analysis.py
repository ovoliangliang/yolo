"""Per-class confidence-threshold calibration and test-set reporting.

For each detection model: run predictions at a low confidence on val, choose the
per-class confidence threshold maximizing F1 (0.01..0.99), then report test
precision/recall/F1 at those val-selected thresholds and at the default 0.25.
Predictions are matched to GT boxes (same class, IoU>=0.5) greedily by confidence.
This is a project-level analysis; not a production calibration guarantee.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    {
        "name": "neu_det_N1",
        "label": "NEU-DET tuned (448)",
        "weights": "models/neu_det_best.pt",
        "data": "data/datasets/industrial/neu_det_yolo/data.yaml",
        "imgsz": 448,
        "device": "0",
    },
    {
        "name": "gc10_det_G0",
        "label": "GC10-DET base (640)",
        "weights": "models/gc10_det_best.pt",
        "data": "data/datasets/industrial/gc10_det_yolo/data.yaml",
        "imgsz": 640,
        "device": "0",
    },
]
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
DEFAULT_THRESHOLD = 0.25


def _iou_1_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(1e-9, area1 + area2 - inter)


def _load_gt(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, classes = [], []
    if not label_path.is_file():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        boxes.append([(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height])
        classes.append(cid)
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(classes, dtype=np.int64)


def _collect(model: Any, cfg: dict[str, Any], split: str, imgsz: int, device: str) -> dict[str, Any]:
    base = Path(cfg["path"])
    image_dir = base / cfg[split]
    label_dir = base / str(cfg[split]).replace("images", "labels")
    files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
    names = {int(k): str(v) for k, v in (cfg.get("names") or {}).items()}
    all_pred = {"conf": [], "cls": [], "tp": []}
    gt_count: dict[int, int] = defaultdict(int)
    total_pred = 0
    for index, path in enumerate(files, start=1):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        gt_boxes, gt_cls = _load_gt(label_dir / f"{path.stem}.txt", w, h)
        for c in gt_cls.tolist():
            gt_count[int(c)] += 1
        result = model.predict(source=image, imgsz=int(imgsz), conf=0.001, iou=0.7, device=device, max_det=300, verbose=False)[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        conf = boxes.conf.detach().cpu().numpy().astype(np.float32)
        cls = boxes.cls.detach().cpu().numpy().astype(np.int64)
        total_pred += len(cls)
        order = np.argsort(-conf)
        used = np.zeros(len(gt_boxes), dtype=bool)
        is_tp = np.zeros(len(order), dtype=bool)
        for out_pos, idx in enumerate(order):
            same = np.where((gt_cls == cls[idx]) & (~used))[0]
            if len(same) == 0:
                continue
            ious = _iou_1_to_many(xyxy[idx], gt_boxes[same])
            best_pos = int(np.argmax(ious))
            if float(ious[best_pos]) >= 0.5:
                used[same[best_pos]] = True
                is_tp[out_pos] = True
        all_pred["conf"].append(conf[order])
        all_pred["cls"].append(cls[order])
        all_pred["tp"].append(is_tp)
        if index % 100 == 0:
            print(f"  {split}: {index}/{len(files)} images", flush=True)
    if all_pred["conf"]:
        conf = np.concatenate(all_pred["conf"])
        cls = np.concatenate(all_pred["cls"])
        tp = np.concatenate(all_pred["tp"])
    else:
        conf = np.zeros(0, dtype=np.float32)
        cls = np.zeros(0, dtype=np.int64)
        tp = np.zeros(0, dtype=bool)
    return {"conf": conf, "cls": cls, "tp": tp, "gt_count": dict(gt_count), "images": len(files), "total_pred_at_low_conf": total_pred, "names": names}


def _class_metrics(data: dict[str, Any], class_id: int, threshold: float) -> dict[str, Any]:
    selected = (data["cls"] == class_id) & (data["conf"] >= threshold)
    tp = int((selected & data["tp"]).sum())
    fp = int((selected & (~data["tp"])).sum())
    fn = int(data["gt_count"].get(class_id, 0) - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _overall_metrics(data: dict[str, Any], thresholds: dict[int, float]) -> dict[str, Any]:
    tp = fp = fn = 0
    for cid in sorted(data["names"]):
        thr = thresholds.get(cid, DEFAULT_THRESHOLD)
        selected = (data["cls"] == cid) & (data["conf"] >= thr)
        c_tp = int((selected & data["tp"]).sum())
        c_fp = int((selected & (~data["tp"])).sum())
        c_fn = int(data["gt_count"].get(cid, 0) - c_tp)
        tp += c_tp
        fp += c_fp
        fn += c_fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"thresholds": {str(k): float(v) for k, v in thresholds.items()}, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-class threshold calibration on val and report on test")
    parser.add_argument("--out-dir", default=str(ROOT / "reports" / "threshold"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    all_cases: dict[str, Any] = {}
    md_lines = [
        "# GVision 阈值分析（验证集选阈值，测试集报告）",
        "",
        "流程：在 val 上以 conf=0.001 收集预测，按同类 IoU>=0.5、置信度贪心匹配 GT；对每个类别在 0.01–0.99 网格上选 F1 最大的置信度阈值；然后在 test 上分别报告“验证集所选阈值”和默认 0.25 的结果。测试集不参与选阈值。",
        "",
        "> 小样本类别（尤其 GC10 rolled_pit/crease）的 F1 阈值可能不稳定；这是一份项目级分析，不是生产阈值标定。计算的是单阈值框匹配 F1，不是 mAP。",
        "",
    ]
    for case in CASES:
        print("=" * 70)
        print("CASE", case["name"])
        data_path = ROOT / case["data"]
        cfg = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
        model = YOLO(str((ROOT / case["weights"]).resolve()))
        data_by_split = {}
        for split in ("val", "test"):
            print("Collecting", split)
            data_by_split[split] = _collect(model, cfg, split, case["imgsz"], case["device"])
        names = data_by_split["val"]["names"]
        selected: dict[int, float] = {}
        val_best: dict[str, Any] = {}
        for cid in sorted(names):
            best = None
            for thr in GRID:
                m = _class_metrics(data_by_split["val"], cid, float(thr))
                key = (round(m["f1"], 8), round(m["recall"], 8), -abs(float(thr) - DEFAULT_THRESHOLD))
                if best is None or key > best[0]:
                    best = (key, m)
            m = best[1]
            selected[cid] = float(m["threshold"])
            val_best[names[cid]] = m
        test_tuned = {names[cid]: _class_metrics(data_by_split["test"], cid, selected[cid]) for cid in sorted(names)}
        test_default = {names[cid]: _class_metrics(data_by_split["test"], cid, DEFAULT_THRESHOLD) for cid in sorted(names)}
        val_default = {names[cid]: _class_metrics(data_by_split["val"], cid, DEFAULT_THRESHOLD) for cid in sorted(names)}
        overall = {
            "val_at_val_selected": _overall_metrics(data_by_split["val"], selected),
            "test_at_val_selected": _overall_metrics(data_by_split["test"], selected),
            "test_at_default_0.25": _overall_metrics(data_by_split["test"], {cid: DEFAULT_THRESHOLD for cid in names}),
        }
        all_cases[case["name"]] = {
            "label": case["label"],
            "weights": case["weights"],
            "data": case["data"],
            "imgsz": case["imgsz"],
            "val_images": data_by_split["val"]["images"],
            "test_images": data_by_split["test"]["images"],
            "val_best_thresholds": selected,
            "val_best": val_best,
            "val_at_default_0.25": val_default,
            "test_at_val_selected": test_tuned,
            "test_at_default_0.25": test_default,
            "overall": overall,
        }
        md_lines += [
            f"## {case['label']}（{case['name']}，imgsz={case['imgsz']}）",
            "",
            "| 类别 | val 选定阈值 | val F1@阈值 | test P@阈值 | test R@阈值 | test F1@阈值 | test P@0.25 | test R@0.25 | test F1@0.25 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cid in sorted(names):
            m = test_tuned[names[cid]]
            d = test_default[names[cid]]
            v = val_best[names[cid]]
            md_lines.append(
                f"| {names[cid]} | {selected[cid]:.2f} | {v['f1']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} |"
            )
        a = overall["test_at_val_selected"]
        b = overall["test_at_default_0.25"]
        md_lines += [
            "",
            f"- 汇总（test，验证集所选各类阈值）：P={a['precision']:.3f}，R={a['recall']:.3f}，F1={a['f1']:.3f}（TP={a['tp']}, FP={a['fp']}, FN={a['fn']}）",
            f"- 汇总（test，统一阈值 0.25）：P={b['precision']:.3f}，R={b['recall']:.3f}，F1={b['f1']:.3f}（TP={b['tp']}, FP={b['fp']}, FN={b['fn']}）",
            "",
        ]
        print(case["name"], "overall", overall["test_at_val_selected"], overall["test_at_default_0.25"])

    (out_dir / "threshold_analysis.json").write_text(json.dumps({"cases": all_cases, "grid": [float(x) for x in GRID]}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "threshold_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Written", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

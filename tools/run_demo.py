"""End-to-end YOLO demo: target masks -> geometry -> defect detection -> status.

Requires the weights produced by the later training phase. Run only after approval.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.pipeline import GvisionPipeline  # noqa: E402
from gvision.quality import iter_images  # noqa: E402
from gvision.visualize import annotate_result  # noqa: E402


def _resolve_project_path(value: str | None) -> str | None:
    if value is None:
        return None
    p = Path(value)
    return str(p if p.is_absolute() else (ROOT / p).resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description="GVision end-to-end YOLO detection + segmentation + measurement demo")
    parser.add_argument("--config", default=str(ROOT / "configs" / "gvision.yaml"))
    parser.add_argument("--det-weights", default=None)
    parser.add_argument("--seg-weights", default=None)
    parser.add_argument("--source", default=str(ROOT / "data" / "datasets" / "synthetic" / "gvision_synth" / "det" / "images" / "test"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "demo"))
    parser.add_argument("--max-images", type=int, default=12, help="<=0 means all images")
    parser.add_argument("--mm-per-px", type=float, default=None)
    parser.add_argument("--conf", type=float, default=None, help="Override both det_conf and seg_conf")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"ERROR: config not found: {config_path}")
        return 2
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    det_weights = _resolve_project_path(args.det_weights or cfg.get("det_weights"))
    seg_weights = _resolve_project_path(args.seg_weights or cfg.get("seg_weights"))
    for label, value in (("det_weights", det_weights), ("seg_weights", seg_weights)):
        if not value or not Path(value).is_file():
            print(f"ERROR: {label} not found: {value}. Train/copy weights first (see docs/05).")
            return 2

    try:
        pipe = GvisionPipeline.from_config(
            config_path,
            det_weights=det_weights,
            seg_weights=seg_weights,
            device=args.device,
            imgsz=args.imgsz,
        )
        if args.conf is not None:
            pipe.det_conf = float(args.conf)
            pipe.seg_conf = float(args.conf)
        if args.mm_per_px is not None:
            pipe.mm_per_px = float(args.mm_per_px)
    except Exception as exc:
        print(f"PIPELINE INIT FAILED: {type(exc).__name__}: {exc}")
        return 1

    files = iter_images(args.source)
    if args.max_images > 0:
        files = files[: args.max_images]
    if not files:
        print(f"ERROR: no images found under {args.source}")
        return 2
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    first_image = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
    if first_image is None:
        print(f"ERROR: cannot read {files[0]}")
        return 2
    if args.warmup > 0:
        print(f"Warm-up inference x{args.warmup} (not included in predictions)...")
        for _ in range(args.warmup):
            pipe.predict(first_image)

    predictions: list[dict] = []
    started = time.perf_counter()
    for index, file in enumerate(files, start=1):
        image = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[{index}/{len(files)}] SKIP unreadable: {file}")
            continue
        result = pipe.predict(image)
        result["image_name"] = file.name
        result["image_path"] = str(file)
        annotated = annotate_result(image, result)
        output_image = out / f"{file.stem}_pred.jpg"
        cv2.imwrite(str(output_image), annotated, [cv2.IMWRITE_JPEG_QUALITY, 94])
        result["annotated_path"] = str(output_image)
        predictions.append(result)
        print(
            f"[{index}/{len(files)}] {file.name}: {result['decision']['status']} "
            f"objects={result['decision']['object_count']} defects={result['decision']['defect_count']} "
            f"total_ms={result['latency_ms']['total_ms']:.1f}"
        )

    status_counts = Counter(pred["decision"]["status"] for pred in predictions)
    defect_counts = Counter()
    for pred in predictions:
        for defect in pred["defects"]:
            defect_counts[defect["class_name"]] += 1
    latencies = [float(pred["latency_ms"]["total_ms"]) for pred in predictions]
    summary = {
        "image_count": len(predictions),
        "status_counts": dict(status_counts),
        "defect_counts": dict(defect_counts),
        "total_ms_mean": float(np.mean(latencies)) if latencies else None,
        "total_ms_p50": float(np.percentile(latencies, 50)) if latencies else None,
        "total_ms_p95": float(np.percentile(latencies, 95)) if latencies else None,
        "wall_time_s": round(time.perf_counter() - started, 3),
        "note": "Single-run latency on whatever device was selected; not a substitute for a deployment benchmark. Synthetic images only.",
    }
    payload = {
        "config": {"config_path": str(config_path), "det_weights": det_weights, "seg_weights": seg_weights, "mm_per_px": pipe.mm_per_px, "imgsz": pipe.imgsz, "device": pipe.device},
        "summary": summary,
        "predictions": predictions,
    }
    (out / "predictions.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Summary:", summary)
    print(f"Predictions: {out / 'predictions.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

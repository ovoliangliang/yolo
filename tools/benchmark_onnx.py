"""Benchmark PyTorch vs ONNX Runtime end-to-end Ultralytics predict() latency.

Measures per-image `model.predict(source=image)` wall time (including Ultralytics
preprocess/letterbox/postprocess), batch=1, after warm-up.  Compares:
  * PyTorch on GPU (CUDA)
  * PyTorch on CPU
  * ONNX Runtime CUDAExecutionProvider on GPU (FP32 ONNX)
  * ONNX Runtime CPUExecutionProvider on CPU (FP32 ONNX)
This is a local demo benchmark on one desktop/laptop, not an edge-device guarantee.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "name": "synth_det_S1",
        "pt": "models/det_best.pt",
        "onnx": "models/det_best.onnx",
        "data": "data/datasets/synthetic/gvision_synth/det/data.yaml",
        "split": "test",
        "imgsz": 448,
        "conf": 0.25,
    },
    {
        "name": "synth_seg_S2",
        "pt": "models/seg_best.pt",
        "onnx": "models/seg_best.onnx",
        "data": "data/datasets/synthetic/gvision_synth/seg/data.yaml",
        "split": "test",
        "imgsz": 448,
        "conf": 0.25,
    },
    {
        "name": "neu_det_N1",
        "pt": "models/neu_det_best.pt",
        "onnx": "models/neu_det_best.onnx",
        "data": "data/datasets/industrial/neu_det_yolo/data.yaml",
        "split": "test",
        "imgsz": 448,
        "conf": 0.25,
    },
    {
        "name": "gc10_det_G0",
        "pt": "models/gc10_det_best.pt",
        "onnx": "models/gc10_det_best.onnx",
        "data": "data/datasets/industrial/gc10_det_yolo/data.yaml",
        "split": "test",
        "imgsz": 640,
        "conf": 0.25,
    },
    {
        "name": "mvtec_seg_M0",
        "pt": "models/mvtec_seg_best.pt",
        "onnx": "models/mvtec_seg_best.onnx",
        "data": "data/datasets/industrial/mvtec_seg_yolo/data.yaml",
        "split": "test",
        "imgsz": 640,
        "conf": 0.25,
    },
]


def _images_for(case: dict[str, Any]) -> list[Path]:
    data_path = ROOT / case["data"]
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    split_value = cfg[case["split"]]
    image_dir = Path(cfg["path"]) / split_value
    files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No images under {image_dir}")
    return files


def _bench_backend(name: str, model_path: Path, images: list[Path], imgsz: int, conf: float, device: str, repeats: int, warmup: int) -> dict[str, Any]:
    from ultralytics import YOLO

    load_started = time.perf_counter()
    model = YOLO(str(model_path))
    load_seconds = time.perf_counter() - load_started
    arrays = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in images]
    arrays = [a for a in arrays if a is not None]
    if not arrays:
        raise RuntimeError("No readable benchmark images")

    # warm-up (also initializes the runtime provider / CUDA context)
    for i in range(max(1, warmup)):
        model.predict(source=arrays[i % len(arrays)], imgsz=int(imgsz), conf=float(conf), device=device, verbose=False)
    all_ms: list[float] = []
    per_repeat: list[dict[str, Any]] = []
    started = time.perf_counter()
    for _ in range(int(repeats)):
        round_times = []
        for arr in arrays:
            t0 = time.perf_counter()
            result = model.predict(source=arr, imgsz=int(imgsz), conf=float(conf), device=device, verbose=False)[0]
            elapsed = (time.perf_counter() - t0) * 1000.0
            round_times.append(elapsed)
            all_ms.append(elapsed)
        per_repeat.append({"median_ms": float(np.median(round_times)), "mean_ms": float(np.mean(round_times))})
    wall = time.perf_counter() - started
    arr_ms = np.asarray(all_ms, dtype=np.float64)
    # result.speed from the last prediction (Ultralytics internal timings, ms per image; useful context only)
    speed = dict(getattr(result, "speed", {}) or {})
    return {
        "backend": name,
        "model_path": str(model_path),
        "device": device,
        "load_s": round(load_seconds, 3),
        "warmup_calls": max(1, warmup),
        "repeats": int(repeats),
        "images_per_round": len(arrays),
        "calls": int(arr_ms.size),
        "mean_ms": float(arr_ms.mean()),
        "median_ms": float(np.median(arr_ms)),
        "p95_ms": float(np.percentile(arr_ms, 95)),
        "min_ms": float(arr_ms.min()),
        "max_ms": float(arr_ms.max()),
        "wall_s": round(wall, 3),
        "last_result_speed_ms": {k: float(v) for k, v in speed.items() if isinstance(v, (int, float))},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark YOLO PyTorch vs ONNX Runtime predictions")
    parser.add_argument("--out", default=str(ROOT / "reports" / "onnx" / "benchmark.json"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=12, help="Images per round (first N sorted test images)")
    parser.add_argument("--include-pt-cpu", action="store_true", help="Also benchmark PyTorch CPU (adds time)")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for case in DEFAULT_CASES:
        case_dir = out.parent
        print("=" * 70)
        print("CASE", case["name"], "imgsz", case["imgsz"])
        images = _images_for(case)[: args.max_images]
        item: dict[str, Any] = {"case": case, "backends": {}}
        pt_path = (ROOT / case["pt"]).resolve()
        onnx_path = (ROOT / case["onnx"]).resolve()
        item["backends"]["pt_gpu"] = _bench_backend("pt_gpu", pt_path, images, case["imgsz"], case.get("conf", 0.25), "0", args.repeats, args.warmup)
        print("pt_gpu", {k: round(item["backends"]["pt_gpu"][k], 2) for k in ("mean_ms", "median_ms", "p95_ms")})
        if args.include_pt_cpu:
            item["backends"]["pt_cpu"] = _bench_backend("pt_cpu", pt_path, images, case["imgsz"], case.get("conf", 0.25), "cpu", args.repeats, args.warmup)
            print("pt_cpu", {k: round(item["backends"]["pt_cpu"][k], 2) for k in ("mean_ms", "median_ms", "p95_ms")})
        item["backends"]["onnx_cuda"] = _bench_backend("onnx_cuda", onnx_path, images, case["imgsz"], case.get("conf", 0.25), "0", args.repeats, args.warmup)
        print("onnx_cuda", {k: round(item["backends"]["onnx_cuda"][k], 2) for k in ("mean_ms", "median_ms", "p95_ms")})
        item["backends"]["onnx_cpu"] = _bench_backend("onnx_cpu", onnx_path, images, case["imgsz"], case.get("conf", 0.25), "cpu", args.repeats, args.warmup)
        print("onnx_cpu", {k: round(item["backends"]["onnx_cpu"][k], 2) for k in ("mean_ms", "median_ms", "p95_ms")})
        results.append(item)
        # incremental save in case a later case fails
        out.write_text(json.dumps({"note": "Ultralytics end-to-end predict() latency, batch=1, warmed up; local laptop, not an edge guarantee. onnx_cuda uses ONNX Runtime CUDAExecutionProvider; onnx_cpu uses CPUExecutionProvider.", "max_images_per_round": args.max_images, "repeats": args.repeats, "cases": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Export a trained GVision YOLO weight (.pt) to ONNX (FP32 by default).

Requires optional `onnx` (installed for v1.1). Export runs on CPU; no NMS is fused
(keep postprocessing in the runtime/Ultralytics AutoBackend for fair comparison).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO .pt to ONNX and write a sidecar metadata file")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--out", default=None, help="Output .onnx path; default: next to weights")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--half", action="store_true", help="Export FP16 ONNX (optional, not validated by default)")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic input shapes (optional; benchmark assumes static)")
    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    if not weights.is_file():
        print(f"ERROR: weights not found: {weights}")
        return 2

    from ultralytics import YOLO

    started = time.perf_counter()
    try:
        model = YOLO(str(weights))
        exported = model.export(format="onnx", imgsz=int(args.imgsz), opset=int(args.opset), simplify=False, dynamic=bool(args.dynamic), half=bool(args.half))
    except Exception as exc:
        print(f"EXPORT FAILED: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1
    elapsed = time.perf_counter() - started
    exported_path = Path(str(exported)).resolve()
    if not exported_path.is_file():
        print(f"ERROR: export returned but file missing: {exported_path}")
        return 1

    out = Path(args.out).resolve() if args.out else exported_path
    out.parent.mkdir(parents=True, exist_ok=True)
    if out != exported_path:
        shutil.copy2(exported_path, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    try:
        import onnx
        import onnxruntime as ort

        onnx_version = onnx.__version__
        ort_version = ort.__version__
    except Exception:
        onnx_version, ort_version = "unknown", "unknown"
    meta = {
        "weights": str(weights),
        "onnx": str(out),
        "imgsz": int(args.imgsz),
        "opset": int(args.opset),
        "half": bool(args.half),
        "dynamic": bool(args.dynamic),
        "simplify": False,
        "size_bytes": out.stat().st_size,
        "sha256": digest,
        "export_elapsed_s": round(elapsed, 2),
        "onnx_version": onnx_version,
        "onnxruntime_version": ort_version,
    }
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

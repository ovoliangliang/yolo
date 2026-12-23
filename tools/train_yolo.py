"""Train YOLO11 detection or segmentation from a local YAML (no pretrained download).

This is the training entry point described in docs/05. Run only after approval.
Ultralytics is imported inside main() so the repository's docs/skeleton can be
inspected without importing torch. Defaults favor a reproducible small smoke run:
nano model, 30 epochs, amp off (avoids AMP checks / extra downloads).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AUGMENT_KEYS = (
    "mosaic",
    "scale",
    "translate",
    "degrees",
    "fliplr",
    "flipud",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "erasing",
    "close_mosaic",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 for GVision (detect or segment)")
    parser.add_argument("--task", choices=["detect", "segment"], required=True)
    parser.add_argument("--model", default=None, help="Local bundled YAML, e.g. yolo11n.yaml / yolo11n-seg.yaml")
    parser.add_argument("--data", required=True, help="Dataset data.yaml written by generate_synthetic.py")
    parser.add_argument("--name", required=True, help="Run name under runs/<task>/")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="'0' for first CUDA GPU, or 'cpu'")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--project", default=None, help="Default: runs/<task>")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Default off to avoid extra AMP checks/downloads")
    parser.add_argument("--cache", choices=["ram", "disk"], default=None, help="Optional dataset cache (small datasets like NEU can use ram)")
    parser.add_argument("--plots", action="store_true", help="Optional Ultralytics plots; may need font cache")
    for key in AUGMENT_KEYS:
        parser.add_argument(f"--{key.replace('_', '-')}", dest=key, type=float, default=None)
    return parser.parse_args()


def _package_version(dist_name: str) -> str:
    try:
        import importlib.metadata as metadata

        return metadata.version(dist_name)
    except Exception:
        return "unknown"


def main() -> int:
    args = _parse_args()
    from ultralytics import YOLO

    model_arg = args.model or ("yolo11n-seg.yaml" if args.task == "segment" else "yolo11n.yaml")
    data_path = Path(args.data).resolve()
    if not data_path.is_file():
        print(f"ERROR: data yaml not found: {data_path}")
        return 2
    project = Path(args.project).resolve() if args.project else (ROOT / "runs" / args.task)

    kwargs: dict = {
        "data": str(data_path),
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "device": str(args.device),
        "workers": int(args.workers),
        "seed": int(args.seed),
        "deterministic": True,
        "patience": int(args.patience),
        "optimizer": args.optimizer,
        "project": str(project),
        "name": args.name,
        "exist_ok": bool(args.exist_ok),
        "amp": bool(args.amp),
        "plots": bool(args.plots),
        "verbose": True,
    }
    if args.cache is not None:
        kwargs["cache"] = args.cache
    for key in AUGMENT_KEYS:
        value = getattr(args, key)
        if value is not None:
            kwargs[key] = float(value)

    print("GVision train_yolo")
    print(f"task={args.task} model={model_arg} data={data_path}")
    print(f"imgsz={args.imgsz} epochs={args.epochs} batch={args.batch} device={args.device} workers={args.workers}")
    print("extra kwargs:", {k: v for k, v in kwargs.items() if k in AUGMENT_KEYS})
    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    try:
        model = YOLO(model_arg)
        model.train(**kwargs)
    except Exception as exc:
        print(f"TRAINING FAILED: {type(exc).__name__}: {exc}")
        return 1
    elapsed = time.perf_counter() - t0

    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None)
    meta = {
        "task": args.task,
        "requested_model": model_arg,
        "data": str(data_path),
        "name": args.name,
        "args": vars(args),
        "effective_train_kwargs": kwargs,
        "started_at": started_at,
        "elapsed_s": round(elapsed, 2),
        "save_dir": str(save_dir) if save_dir is not None else None,
        "versions": {
            "python": sys.version.split()[0],
            "ultralytics": _package_version("ultralytics"),
            "torch": _package_version("torch"),
            "opencv": _package_version("opencv-python"),
        },
        "note": "Synthetic smoke run from scratch unless manifest says otherwise. Metrics are only what reports/ says.",
    }
    report_dir = ROOT / "reports" / "experiments"
    report_dir.mkdir(parents=True, exist_ok=True)
    meta_path = report_dir / f"{args.name}_train_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Training finished in {elapsed:.1f}s; save_dir={save_dir}; meta={meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

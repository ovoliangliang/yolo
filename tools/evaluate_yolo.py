"""Validate/test a trained YOLO weight file and write a JSON metric report.

Run only after approval and training. This script reports real Ultralytics metrics;
do not pre-fill numbers if it fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _to_python(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_to_python(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _to_python(v) for k, v in value.items()}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _names_dict(names: Any) -> dict[str, str]:
    if isinstance(names, dict):
        return {str(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {str(i): str(v) for i, v in enumerate(names)}
    return {}


def _compact_metric(metric_obj: Any, names: Any) -> dict[str, Any] | None:
    if metric_obj is None:
        return None
    names_map = _names_dict(names)
    per_class: list[dict[str, Any]] = []
    try:
        class_indices = _to_python(metric_obj.ap_class_index) or []
        for pos, class_id in enumerate(class_indices):
            entry: dict[str, Any] = {
                "class_id": int(class_id),
                "class_name": names_map.get(str(int(class_id)), str(class_id)),
            }
            for out_key, attr in (
                ("precision", "p"),
                ("recall", "r"),
                ("f1", "f1"),
                ("ap50", "ap50"),
                ("ap50_95", "ap"),
            ):
                values = _to_python(getattr(metric_obj, attr, None)) or []
                if pos < len(values):
                    entry[out_key] = float(values[pos])
            per_class.append(entry)
    except Exception as exc:
        per_class.append({"error": f"per-class serialization failed: {exc}"})

    def number(attr: str) -> float | None:
        try:
            return float(getattr(metric_obj, attr))
        except Exception:
            return None

    return {
        "precision": number("mp"),
        "recall": number("mr"),
        "map50": number("map50"),
        "map50_95": number("map"),
        "per_class": per_class,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate GVision YOLO weights on a chosen split")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--agnostic-nms", action="store_true", help="Suppress overlapping boxes across classes")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference on CUDA")
    parser.add_argument("--project", default=str(ROOT / "runs" / "eval"))
    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    data = Path(args.data).resolve()
    if not weights.is_file():
        print(f"ERROR: weights not found: {weights}")
        return 2
    if not data.is_file():
        print(f"ERROR: data yaml not found: {data}")
        return 2

    from ultralytics import YOLO

    try:
        model = YOLO(str(weights))
        metrics = model.val(
            data=str(data),
            split=args.split,
            imgsz=int(args.imgsz),
            batch=int(args.batch),
            device=str(args.device),
            workers=int(args.workers),
            project=str(Path(args.project).resolve()),
            name=args.name,
            exist_ok=True,
            plots=bool(args.plots),
            agnostic_nms=bool(args.agnostic_nms),
            half=bool(args.half),
            verbose=True,
        )
    except Exception as exc:
        print(f"EVALUATION FAILED: {type(exc).__name__}: {exc}")
        return 1

    names = getattr(metrics, "names", None) or getattr(model, "names", {})
    report: dict[str, Any] = {
        "name": args.name,
        "split": args.split,
        "weights": str(weights),
        "data": str(data),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "agnostic_nms": bool(args.agnostic_nms),
        "half": bool(args.half),
        "box": _compact_metric(getattr(metrics, "box", None), names),
        "seg": _compact_metric(getattr(metrics, "seg", None), names),
        "results_dict": _to_python(getattr(metrics, "results_dict", {})),
        "speed_ms": _to_python(getattr(metrics, "speed", {})),
        "names": _names_dict(names),
        "save_dir": str(getattr(getattr(model, "validator", None), "save_dir", "")),
        "note": "Only trust this file if evaluation ran successfully; compare against baseline on the same test split.",
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report written: {out}")
    if report["box"]:
        print("BOX:", {k: report["box"][k] for k in ("precision", "recall", "map50", "map50_95")})
    if report["seg"]:
        print("SEG:", {k: report["seg"][k] for k in ("precision", "recall", "map50", "map50_95")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Batch image-quality CSV report (run after approval; not run in the skeleton stage)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.quality import DEFAULT_THRESHOLDS, batch_quality_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute GVision image-quality indicators into a CSV")
    parser.add_argument("--input", required=True, help="Image file or directory (recursive)")
    parser.add_argument("--out", default=str(ROOT / "reports" / "quality" / "quality.csv"))
    parser.add_argument("--min-blur-var", type=float, default=DEFAULT_THRESHOLDS["min_blur_var"])
    parser.add_argument("--min-mean", type=float, default=DEFAULT_THRESHOLDS["min_mean"])
    parser.add_argument("--max-mean", type=float, default=DEFAULT_THRESHOLDS["max_mean"])
    parser.add_argument("--min-contrast", type=float, default=DEFAULT_THRESHOLDS["min_contrast"])
    parser.add_argument("--max-clip-ratio", type=float, default=DEFAULT_THRESHOLDS["max_clip_ratio"])
    args = parser.parse_args()

    thresholds = {
        "min_blur_var": args.min_blur_var,
        "min_mean": args.min_mean,
        "max_mean": args.max_mean,
        "min_contrast": args.min_contrast,
        "max_clip_ratio": args.max_clip_ratio,
    }
    try:
        batch_quality_report(args.input, args.out, thresholds=thresholds)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

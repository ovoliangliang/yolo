"""Summarize evaluation JSON files into a Markdown table (no invented metrics)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def _row(report: dict[str, Any], path: Path) -> str:
    box = report.get("box") or {}
    seg = report.get("seg") or {}
    primary = box if box else seg
    name = str(report.get("name") or path.stem)
    split = str(report.get("split", "?"))
    m = [name, split]
    for source, key in ((box, "map50"), (box, "map50_95"), (seg, "map50"), (seg, "map50_95")):
        m.append(_fmt(source.get(key)) if source else "—")
    for key in ("precision", "recall"):
        m.append(_fmt(primary.get(key)) if primary else "—")
    return "| " + " | ".join(m) + " |"


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize GVision evaluation reports")
    parser.add_argument("--reports", default=str(ROOT / "reports" / "experiments"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "experiments" / "summary.md"))
    args = parser.parse_args()

    folder = Path(args.reports).resolve()
    report_files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    reports: list[tuple[Path, dict[str, Any]]] = []
    for path in report_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and ("box" in data or "seg" in data) and "name" in data and "split" in data:
            reports.append((path, data))

    lines = [
        "# GVision 实测评估汇总",
        "",
        "由 `tools/summarize_experiments.py` 从评估 JSON 自动生成。只汇总实际写出的结果；缺失显示 `—`。",
        "",
        "| 实验/结果 | split | Box mAP50 | Box mAP50-95 | Seg mAP50 | Seg mAP50-95 | Precision | Recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if reports:
        lines.extend(_row(report, path) for path, report in reports)
    else:
        lines.append("| 暂无评估结果（尚未运行评估） | — | — | — | — | — | — | — |")
    lines += [
        "",
        "> 注意：这些数值仅在对应的合成/真实数据及划分上有效；不要把合成集的结果写成真实产线精度。",
        "",
    ]
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Summary written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

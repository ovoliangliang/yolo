"""Exploratory data analysis for YOLO detection datasets.

Reads a YOLO data.yaml (detect or segment labels; bbox prefix is used for stats),
computes class balance, per-image counts, normalized bbox area/aspect statistics and
writes JSON + Markdown + a PNG chart. Test split is only described, never trained on.

CLI:
    python -m gvision.services.eda_analysis --data data/datasets/industrial/neu_det_yolo/data.yaml --out reports/eda/neu_det_yolo
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _resolve_dataset_base(cfg: dict[str, Any], yaml_path: Path) -> Path:
    raw = cfg.get("path")
    if raw:
        base = Path(raw)
        if not base.is_absolute():
            base = (yaml_path.parent / base).resolve()
        return base
    return yaml_path.parent


def _label_dir(base: Path, image_rel: str) -> Path:
    return base / str(image_rel).replace("images", "labels")


def analyze_yolo_dataset(data_yaml: str | Path) -> dict[str, Any]:
    import yaml as _yaml
    from PIL import Image

    yaml_path = Path(data_yaml).resolve()
    cfg = _yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    base = _resolve_dataset_base(cfg, yaml_path)
    names = {int(k): str(v) for k, v in (cfg.get("names") or {}).items()}
    splits = ("train", "val", "test")
    out: dict[str, Any] = {
        "data_yaml": str(yaml_path),
        "dataset_base": str(base),
        "names": {str(k): v for k, v in names.items()},
        "splits": {},
        "class_counts_all": {},
    }
    all_boxes: list[tuple[int, float, float]] = []  # class id, area, aspect
    class_counts_all: Counter[int] = Counter()
    class_areas: dict[int, list[float]] = defaultdict(list)
    class_aspects: dict[int, list[float]] = defaultdict(list)
    total_images = 0

    for split in splits:
        rel = cfg.get(split)
        if not rel:
            continue
        image_dir = base / str(rel)
        files = sorted([p for p in image_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")])
        label_dir = _label_dir(base, str(rel))
        sizes: Counter[tuple[int, int]] = Counter()
        boxes_per_image: list[int] = []
        missing = 0
        invalid = 0
        split_classes: Counter[int] = Counter()
        split_areas: list[float] = []
        split_aspects: list[float] = []
        for image_path in files:
            try:
                with Image.open(image_path) as im:
                    w, h = im.size
            except Exception:
                continue
            sizes[(w, h)] += 1
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                missing += 1
                boxes_per_image.append(0)
                continue
            n = 0
            for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                p = raw.split()
                if len(p) < 5:
                    invalid += 1
                    continue
                try:
                    cid = int(float(p[0]))
                    bw, bh = float(p[3]), float(p[4])
                except ValueError:
                    invalid += 1
                    continue
                area = max(0.0, bw) * max(0.0, bh)
                aspect = max(bw, bh) / max(1e-9, min(bw, bh)) if bw > 0 and bh > 0 else float("nan")
                n += 1
                split_classes[cid] += 1
                class_counts_all[cid] += 1
                split_areas.append(area)
                if np.isfinite(aspect):
                    split_aspects.append(float(aspect))
                class_areas[cid].append(area)
                if np.isfinite(aspect):
                    class_aspects[cid].append(float(aspect))
                all_boxes.append((cid, area, aspect if np.isfinite(aspect) else 0.0))
            boxes_per_image.append(n)

        total_images += len(files)
        bpi = np.asarray(boxes_per_image, dtype=np.float64)
        areas = np.asarray(split_areas, dtype=np.float64)
        aspects = np.asarray(split_aspects, dtype=np.float64)
        out["splits"][split] = {
            "images": len(files),
            "images_missing_label_file": int(missing),
            "invalid_label_lines": int(invalid),
            "boxes": int(sum(split_classes.values())),
            "boxes_per_image": {
                "mean": float(bpi.mean()) if len(bpi) else 0.0,
                "min": int(bpi.min()) if len(bpi) else 0,
                "p50": float(np.median(bpi)) if len(bpi) else 0.0,
                "p95": float(np.percentile(bpi, 95)) if len(bpi) else 0.0,
                "max": int(bpi.max()) if len(bpi) else 0,
                "background_images": int((bpi == 0).sum()),
            },
            "class_counts": {names.get(cid, str(cid)): int(n) for cid, n in sorted(split_classes.items())},
            "image_sizes": [{"width": int(w), "height": int(h), "n": int(n)} for (w, h), n in sizes.most_common(20)],
            "unique_image_sizes": len(sizes),
            "bbox_area_norm": {
                "mean": float(areas.mean()) if len(areas) else 0.0,
                "p50": float(np.median(areas)) if len(areas) else 0.0,
                "p95": float(np.percentile(areas, 95)) if len(areas) else 0.0,
                "min": float(areas.min()) if len(areas) else 0.0,
                "max": float(areas.max()) if len(areas) else 0.0,
            },
            "bbox_aspect": {
                "mean": float(aspects.mean()) if len(aspects) else 0.0,
                "p50": float(np.median(aspects)) if len(aspects) else 0.0,
                "p95": float(np.percentile(aspects, 95)) if len(aspects) else 0.0,
                "max": float(aspects.max()) if len(aspects) else 0.0,
            },
        }

    out["images_total"] = int(total_images)
    out["boxes_total"] = int(sum(class_counts_all.values()))
    per_class: dict[str, Any] = {}
    for cid in sorted(names):
        counts = class_counts_all.get(cid, 0)
        a = np.asarray(class_areas.get(cid, []), dtype=np.float64)
        asp = np.asarray(class_aspects.get(cid, []), dtype=np.float64)
        per_class[names[cid]] = {
            "boxes": int(counts),
            "share": float(counts / max(1, sum(class_counts_all.values()))),
            "bbox_area_norm_mean": float(a.mean()) if len(a) else 0.0,
            "bbox_area_norm_median": float(np.median(a)) if len(a) else 0.0,
            "bbox_aspect_median": float(np.median(asp)) if len(asp) else 0.0,
        }
    out["class_counts_all"] = per_class
    counts_nonzero = [v["boxes"] for v in per_class.values() if v["boxes"] > 0]
    out["imbalance"] = {
        "max_over_min": float(max(counts_nonzero) / min(counts_nonzero)) if counts_nonzero else None,
        "max_over_mean": float(max(counts_nonzero) / np.mean(counts_nonzero)) if counts_nonzero else None,
        "flag_over_5": bool(counts_nonzero and max(counts_nonzero) / min(counts_nonzero) > 5),
    }
    return out


def _chart(eda: dict[str, Any], out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(eda["class_counts_all"].keys())
    counts = [eda["class_counts_all"][n]["boxes"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].barh(names[::-1], counts[::-1], color="#3b82f6")
    axes[0].set_title(f"{title} - class counts (all splits)")
    axes[0].set_xlabel("boxes")
    for i, v in enumerate(counts[::-1]):
        axes[0].text(v, i, f" {v}", va="center", fontsize=8)
    # bbox area from test if present else all collected is not stored raw here; use per-class medians from all as proxy chart
    medians = [eda["class_counts_all"][n]["bbox_area_norm_median"] * 100 for n in names]
    axes[1].barh(names[::-1], medians[::-1], color="#f59e0b")
    axes[1].set_title("median bbox area (% of image)")
    axes[1].set_xlabel("%")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def write_report(eda: dict[str, Any], out_dir: str | Path, title: str | None = None) -> dict[str, str]:
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    title = title or Path(eda["data_yaml"]).parent.name
    (out / "eda.json").write_text(json.dumps(eda, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        _chart(eda, out / "class_distribution.png", title)
    except Exception:
        pass
    lines = [
        f"# EDA - {title}",
        "",
        f"- data.yaml: `{eda['data_yaml']}`",
        f"- total images: **{eda['images_total']}**, total boxes: **{eda['boxes_total']}**",
        f"- class imbalance max/min: **{eda['imbalance']['max_over_min']:.2f} : 1** (flag >5: {eda['imbalance']['flag_over_5']})",
        "",
        "## Split summary",
        "",
        "| split | images | boxes | boxes/image mean | min | max | background images | unique sizes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, s in eda["splits"].items():
        bp = s["boxes_per_image"]
        lines.append(f"| {split} | {s['images']} | {s['boxes']} | {bp['mean']:.2f} | {bp['min']} | {bp['max']} | {bp['background_images']} | {s['unique_image_sizes']} |")
    lines += ["", "## Classes (all splits)", "", "| class | boxes | share | median bbox area % | median aspect ratio |", "|---|---:|---:|---:|---:|"]
    for name, v in eda["class_counts_all"].items():
        lines.append(f"| {name} | {v['boxes']} | {v['share']*100:.1f}% | {v['bbox_area_norm_median']*100:.2f}% | {v['bbox_aspect_median']:.2f} |")
    lines += ["", "## Warnings", ""]
    if eda["imbalance"]["flag_over_5"]:
        lines.append(f"- Class imbalance exceeds 5:1 ({eda['imbalance']['max_over_min']:.2f}:1): collect/oversample rare classes before more training.")
    lines.append("- This is descriptive EDA only; test split is never used for threshold/training decisions.")
    (out / "EDA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(out / "eda.json"), "markdown": str(out / "EDA.md"), "chart": str(out / "class_distribution.png")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EDA for YOLO datasets")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    eda = analyze_yolo_dataset(args.data)
    paths = write_report(eda, args.out, args.title)
    print(json.dumps({"images": eda["images_total"], "boxes": eda["boxes_total"], "imbalance": eda["imbalance"], **paths}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

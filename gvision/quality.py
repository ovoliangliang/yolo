"""Image quality screening utilities.

Purpose: flag blurry / badly exposed / low-contrast inputs *before* they reach the
defect model.  Quality verdicts are advisory ("pass" / "review"); they are not
defect NG decisions.  Thresholds are starting points and must be calibrated per
camera, lighting and material.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULT_THRESHOLDS: dict[str, float] = {
    "min_blur_var": 40.0,
    "min_mean": 25.0,
    "max_mean": 230.0,
    "min_contrast": 12.0,
    "max_clip_ratio": 0.05,
}


def iter_images(path: str | Path) -> list[Path]:
    """Return sorted image paths from a file or a directory tree."""
    p = Path(path)
    if p.is_file():
        return [p] if p.suffix.lower() in IMAGE_EXTENSIONS else []
    if not p.is_dir():
        return []
    files = [
        child
        for child in p.rglob("*")
        if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[..., 0]
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def evaluate_quality(
    image: np.ndarray,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute quality indicators for one uint8 BGR / grayscale image."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image, got {arr.dtype}")
    if arr.ndim not in (2, 3) or arr.size == 0:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    cfg = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        cfg.update({key: float(value) for key, value in thresholds.items() if value is not None})

    gray = _gray(arr)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    contrast = float(gray.std())
    low_ratio = float((gray <= 5).mean())
    high_ratio = float((gray >= 250).mean())
    clipped_ratio = float(low_ratio + high_ratio)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = hist.sum()
    entropy = 0.0
    if total > 0:
        prob = hist / total
        prob = prob[prob > 0]
        entropy = float(-(prob * np.log2(prob)).sum())

    color_cast = 0.0
    if arr.ndim == 3 and arr.shape[2] >= 3:
        channel_means = arr[..., :3].reshape(-1, 3).mean(axis=0)
        color_cast = float(channel_means.max() - channel_means.min())

    reasons: list[str] = []
    if blur_var < cfg["min_blur_var"]:
        reasons.append(f"blurry(laplacian_var={blur_var:.2f})")
    if mean < cfg["min_mean"]:
        reasons.append(f"too_dark(mean={mean:.1f})")
    if mean > cfg["max_mean"]:
        reasons.append(f"too_bright(mean={mean:.1f})")
    if contrast < cfg["min_contrast"]:
        reasons.append(f"low_contrast(std={contrast:.1f})")
    if clipped_ratio > cfg["max_clip_ratio"]:
        reasons.append(f"clipping_ratio={clipped_ratio:.3f}")

    return {
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "blur_var": round(blur_var, 4),
        "mean": round(mean, 4),
        "contrast": round(contrast, 4),
        "entropy": round(entropy, 4),
        "clip_low_ratio": round(low_ratio, 6),
        "clip_high_ratio": round(high_ratio, 6),
        "color_cast": round(color_cast, 4),
        "verdict": "pass" if not reasons else "review",
        "reasons": ";".join(reasons),
    }


def batch_quality_report(
    input_path: str | Path,
    output_csv: str | Path,
    thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all images under ``input_path`` and write a UTF-8-SIG CSV file."""
    files = iter_images(input_path)
    if not files:
        raise FileNotFoundError(f"No images found under: {input_path}")
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for index, file in enumerate(files, start=1):
        image = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {file}")
        metrics = evaluate_quality(image, thresholds)
        row = {"file_name": file.name, "relative_path": str(file), **metrics}
        rows.append(row)
        print(f"[{index}/{len(files)}] {file.name}: {metrics['verdict']} {metrics['reasons']}")

    fieldnames = [
        "file_name",
        "relative_path",
        "width",
        "height",
        "blur_var",
        "mean",
        "contrast",
        "entropy",
        "clip_low_ratio",
        "clip_high_ratio",
        "color_cast",
        "verdict",
        "reasons",
    ]
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(1 for row in rows if row["verdict"] == "pass")
    print(f"Total={len(rows)}, pass={passed}, review={len(rows) - passed}; CSV={out}")
    return rows

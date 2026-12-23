"""Generate a reproducible synthetic inspection dataset (skeleton; run after approval).

Outputs both a detection dataset (scratch/stain/pit boxes) and an instance
segmentation dataset (target masks), plus metadata used only for measurement QA.

Synthetic images are deliberately simple: they validate the code path and label
formats, NOT real-world accuracy.  The dominant public API is ``generate_dataset``
so tests/future scripts can call it with a Namespace or keyword arguments.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.geometry import measure_from_mask  # noqa: E402

DEFECT_NAMES = ("scratch", "stain", "pit")
TARGET_NAMES = ("target",)
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Geometry / rendering helpers
# ---------------------------------------------------------------------------
def _rounded_rect_local(width: float, height: float, radius: float, n_arc: int = 6) -> np.ndarray:
    r = max(1.0, min(float(radius), width / 2.0 - 1.0, height / 2.0 - 1.0))
    pts: list[tuple[float, float]] = []
    corners = [
        (width / 2.0 - r, height / 2.0 - r, 0.0),
        (-width / 2.0 + r, height / 2.0 - r, 90.0),
        (-width / 2.0 + r, -height / 2.0 + r, 180.0),
        (width / 2.0 - r, -height / 2.0 + r, 270.0),
    ]
    for ccx, ccy, start in corners:
        for k in range(n_arc + 1):
            theta = math.radians(start + 90.0 * k / n_arc)
            pts.append((ccx + r * math.cos(theta), ccy + r * math.sin(theta)))
    return np.asarray(pts, dtype=np.float32)


def _shape_local(shape: str, params: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    if shape == "disc":
        radius = params["radius"]
        theta = np.linspace(0.0, 2.0 * math.pi, 65, endpoint=False, dtype=np.float32)
        return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1).astype(np.float32)
    if shape == "hexagon":
        radius = params["radius"]
        theta = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float32) + rng.uniform(0.0, math.pi / 3.0)
        return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1).astype(np.float32)
    if shape == "rounded_rect":
        return _rounded_rect_local(params["width"], params["height"], params["radius"])
    raise ValueError(f"Unknown shape: {shape}")


def _rotate_translate(points: np.ndarray, angle_deg: float, center: tuple[float, float]) -> np.ndarray:
    theta = math.radians(float(angle_deg))
    c, s = math.cos(theta), math.sin(theta)
    rot = np.asarray([[c, -s], [s, c]], dtype=np.float32)
    moved = points.astype(np.float32) @ rot.T + np.asarray(center, dtype=np.float32)[None, :]
    return moved.astype(np.float32)


def _sample_object(rng: np.random.Generator, size: int) -> dict[str, Any]:
    shape = str(rng.choice(["disc", "rounded_rect", "hexagon"], p=[0.34, 0.40, 0.26]))
    params: dict[str, float]
    angle = 0.0
    if shape == "disc":
        params = {"radius": float(rng.uniform(28.0, 62.0))}
    elif shape == "hexagon":
        params = {"radius": float(rng.uniform(30.0, 60.0))}
        angle = float(rng.uniform(0.0, 60.0))
    else:
        width = float(rng.uniform(72.0, 150.0))
        height = float(rng.uniform(45.0, max(46.0, min(96.0, width * 0.78))))
        radius = float(rng.uniform(6.0, max(7.0, min(16.0, height * 0.24))))
        params = {"width": width, "height": height, "radius": radius}
        angle = float(rng.uniform(0.0, 180.0))
    local = _shape_local(shape, params, rng)
    pack_radius = float(np.linalg.norm(local, axis=1).max())
    return {"shape": shape, "params": params, "angle_deg": angle, "local": local, "pack_radius": pack_radius}


def _place_objects(rng: np.random.Generator, size: int, count: int) -> list[dict[str, Any]]:
    placed: list[dict[str, Any]] = []
    margin = 8.0
    for _ in range(count):
        candidate = None
        for attempt in range(1800):
            obj = _sample_object(rng, size)
            local = obj["local"]
            shrink = 1.0 - 0.08 * min(3, attempt // 500)
            if shrink < 1.0:
                local = local * shrink
                obj["local"] = local
                if obj["shape"] == "rounded_rect":
                    obj["params"]["width"] *= shrink
                    obj["params"]["height"] *= shrink
                    obj["params"]["radius"] *= shrink
                else:
                    obj["params"]["radius"] *= shrink
                obj["pack_radius"] *= shrink
            xmin, ymin = local.min(axis=0)
            xmax, ymax = local.max(axis=0)
            cx_low, cx_high = -float(xmin) + margin, float(size) - margin - float(xmax)
            cy_low, cy_high = -float(ymin) + margin, float(size) - margin - float(ymax)
            if cx_low >= cx_high or cy_low >= cy_high:
                continue
            cx = float(rng.uniform(cx_low, cx_high))
            cy = float(rng.uniform(cy_low, cy_high))
            ok = True
            for other in placed:
                ox, oy = other["center"]
                min_dist = obj["pack_radius"] + other["pack_radius"] + 6.0
                if math.hypot(cx - ox, cy - oy) < min_dist:
                    ok = False
                    break
            if not ok:
                continue
            polygon = _rotate_translate(local, obj["angle_deg"], (cx, cy))
            obj["center"] = (cx, cy)
            obj["polygon"] = polygon
            candidate = obj
            break
        if candidate is None:
            raise RuntimeError("Could not place non-overlapping targets; reduce number/size or increase image size")
        placed.append(candidate)
    return placed


def _make_background(rng: np.random.Generator, size: int) -> np.ndarray:
    base = np.asarray(
        [rng.uniform(20.0, 42.0), rng.uniform(24.0, 48.0), rng.uniform(28.0, 56.0)], dtype=np.float32
    )
    image = np.empty((size, size, 3), dtype=np.float32)
    image[:] = base
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    gx = rng.uniform(-1.0, 1.0) * 12.0
    gy = rng.uniform(-1.0, 1.0) * 12.0
    image += (gx * (xx / size - 0.5) + gy * (yy / size - 0.5))[..., None]
    low = rng.normal(0.0, 1.0, (max(2, size // 16), max(2, size // 16))).astype(np.float32)
    low = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
    image += low[..., None] * 4.0
    image += rng.normal(0.0, 2.4, (size, size, 1)).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.float32)


def _make_surface(rng: np.random.Generator, base_bgr: np.ndarray, size: int) -> np.ndarray:
    surface = np.empty((size, size, 3), dtype=np.float32)
    surface[:] = base_bgr.astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    gx = rng.uniform(-0.18, 0.18)
    gy = rng.uniform(-0.18, 0.18)
    illum = 1.0 + gx * (xx / size - 0.5) + gy * (yy / size - 0.5)
    surface *= illum[..., None]
    low = rng.normal(0.0, 1.0, (max(2, size // 8), max(2, size // 8))).astype(np.float32)
    low = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
    surface *= 1.0 + 0.035 * low[..., None]
    direction = rng.uniform(0.0, math.pi)
    freq = rng.uniform(0.18, 0.42)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = np.sin(freq * (xx * math.cos(direction) + yy * math.sin(direction)) + phase)
    surface += (2.5 * wave)[..., None]
    surface += rng.normal(0.0, 3.2, (size, size, 1)).astype(np.float32)
    surface += rng.normal(0.0, 1.0, (size, size, 3)).astype(np.float32)
    return np.clip(surface, 0, 255).astype(np.float32)


def _choose_base_color(rng: np.random.Generator) -> np.ndarray:
    hue = int(rng.integers(0, 180))
    sat = int(rng.uniform(12, 62))
    val = int(rng.uniform(125, 215))
    hsv = np.uint8([[[hue, sat, val]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return bgr.astype(np.float32)


# ---------------------------------------------------------------------------
# Defect drawing
# ---------------------------------------------------------------------------
def _sample_from_dist(
    rng: np.random.Generator,
    dist: np.ndarray,
    clearance: float,
    size: int,
) -> tuple[int, int] | None:
    ys, xs = np.where(dist >= float(clearance))
    if len(xs) == 0:
        return None
    idx = int(rng.integers(0, len(xs)))
    x, y = int(xs[idx]), int(ys[idx])
    return x, y


def _bbox_from_points(points: np.ndarray, thickness: float, size: int) -> list[float]:
    x1 = max(0.0, float(points[:, 0].min()) - thickness / 2.0 - 1.0)
    y1 = max(0.0, float(points[:, 1].min()) - thickness / 2.0 - 1.0)
    x2 = min(float(size - 1), float(points[:, 0].max()) + thickness / 2.0 + 1.0)
    y2 = min(float(size - 1), float(points[:, 1].max()) + thickness / 2.0 + 1.0)
    return [x1, y1, x2, y2]


def _draw_defect(
    canvas: np.ndarray,
    obj: dict[str, Any],
    defect_class: str,
    rng: np.random.Generator,
    existing_centers: list[tuple[float, float, float]],
    size: int,
) -> tuple[np.ndarray, list[float], tuple[float, float, float]] | None:
    """Draw a defect inside ``obj`` and return (new_canvas, bbox_xyxy, region)."""
    mask = obj["mask"]
    dist = obj["dist"]
    base = obj["base_bgr"]

    for _ in range(40):
        if defect_class == "scratch":
            center = _sample_from_dist(rng, dist, 9.0, size)
            if center is None:
                return None
            cx, cy = center
            length = float(rng.uniform(18.0, 52.0))
            length = min(length, max(16.0, 1.6 * float(dist[cy, cx])))
            angle = float(rng.uniform(0.0, math.pi))
            dx, dy = math.cos(angle) * length / 2.0, math.sin(angle) * length / 2.0
            perp_x, perp_y = -dy / max(1e-6, length), dx / max(1e-6, length)
            jitter = float(rng.uniform(-2.5, 2.5))
            points = np.asarray(
                [
                    [cx - dx, cy - dy],
                    [cx + perp_x * jitter, cy + perp_y * jitter],
                    [cx + dx, cy + dy],
                ],
                dtype=np.float32,
            )
            pxi = np.clip(np.round(points[:, 0]).astype(int), 0, size - 1)
            pyi = np.clip(np.round(points[:, 1]).astype(int), 0, size - 1)
            if mask[pyi, pxi].min() == 0:
                continue
            bright = bool(rng.random() < 0.72)
            if bright:
                color = np.clip(base * 1.35 + 55.0, 25.0, 252.0)
            else:
                color = np.clip(base * 0.30 + 5.0, 8.0, 190.0)
            thickness = int(rng.integers(1, 4))
            temp = canvas.astype(np.uint8)
            cv2.polylines(temp, [np.round(points).astype(np.int32)], False, tuple(int(v) for v in color), thickness, cv2.LINE_AA)
            # Keep the trial separate so rejected overlap retries do not leave ghost defects.
            trial_canvas = temp.astype(np.float32)
            bbox = _bbox_from_points(points, float(thickness), size)
            region = (float(cx), float(cy), float(length / 2.0 + 4.0))
        elif defect_class == "stain":
            a = float(rng.uniform(5.0, 14.0))
            b = float(rng.uniform(4.0, min(10.0, a)))
            center = _sample_from_dist(rng, dist, max(a, b) + 4.0, size)
            if center is None:
                return None
            cx, cy = center
            # Draw on uint8 (widely supported by OpenCV drawing functions), then blur/blend.
            alpha_u8 = np.zeros((size, size), dtype=np.uint8)
            angle = float(rng.uniform(0.0, 180.0))
            cv2.ellipse(alpha_u8, (int(cx), int(cy)), (int(round(a)), int(round(b))), angle, 0.0, 360.0, 255, cv2.FILLED)
            # an offset smaller lump makes the stain less perfectly elliptical
            ox = int(round(rng.uniform(-a * 0.5, a * 0.5)))
            oy = int(round(rng.uniform(-b * 0.5, b * 0.5)))
            cv2.ellipse(alpha_u8, (int(cx + ox), int(cy + oy)), (max(2, int(round(a * 0.55))), max(2, int(round(b * 0.55)))), angle, 0.0, 360.0, 204, cv2.FILLED)
            alpha = cv2.GaussianBlur(alpha_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=float(rng.uniform(1.0, 2.4)))
            alpha = np.clip(alpha * float(rng.uniform(0.42, 0.78)), 0.0, 1.0)
            alpha *= mask.astype(np.float32) / 255.0
            ys, xs = np.where(alpha > 0.04)
            if len(xs) < 4:
                continue
            bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            dark_factor = float(rng.uniform(0.30, 0.64))
            tint = rng.normal(0.0, 7.0, 3).astype(np.float32)
            color = np.clip(base * dark_factor + tint, 8.0, 240.0)
            trial_canvas = canvas * (1.0 - alpha[..., None]) + color[None, None, :] * alpha[..., None]
            region = (float(cx + ox / 2.0), float(cy + oy / 2.0), float(max(a, b) + 5.0))
        elif defect_class == "pit":
            radius = float(rng.uniform(3.0, 6.5))
            center = _sample_from_dist(rng, dist, radius + 4.0, size)
            if center is None:
                return None
            cx, cy = center
            dark = np.clip(base * 0.24, 6.0, 120.0)
            highlight = np.clip(base * 1.25 + 30.0, 35.0, 252.0)
            temp = canvas.astype(np.uint8)
            cv2.circle(temp, (cx, cy), int(round(radius)), tuple(int(v) for v in dark), thickness=cv2.FILLED, lineType=cv2.LINE_AA)
            cv2.ellipse(
                temp,
                (cx, cy),
                (max(1, int(round(radius))), max(1, int(round(radius)))),
                0.0,
                195.0,
                320.0,
                tuple(int(v) for v in highlight),
                thickness=1,
                lineType=cv2.LINE_AA,
            )
            trial_canvas = temp.astype(np.float32)
            bbox = [max(0.0, cx - radius - 2.0), max(0.0, cy - radius - 2.0), min(float(size - 1), cx + radius + 2.0), min(float(size - 1), cy + radius + 2.0)]
            region = (float(cx), float(cy), float(radius + 4.0))
        else:
            raise ValueError(f"Unknown defect class: {defect_class}")

        if any(math.hypot(region[0] - ex, region[1] - ey) < region[2] + er + 2.0 for ex, ey, er in existing_centers):
            continue
        return trial_canvas, bbox, region
    return None


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------
def _polygon_from_mask(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Mask has no contour")
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, max(0.5, 0.002 * perimeter), True).reshape(-1, 2)
    if len(approx) < 3:
        approx = contour.reshape(-1, 2)
    return approx.astype(np.float32)


def _det_label_line(class_id: int, bbox: list[float], size: int) -> str:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1, x2 = sorted((max(0.0, min(float(size - 1), x1)), max(0.0, min(float(size - 1), x2))))
    y1, y2 = sorted((max(0.0, min(float(size - 1), y1)), max(0.0, min(float(size - 1), y2))))
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return f"{int(class_id)} {(x1 + x2) / 2.0 / size:.6f} {(y1 + y2) / 2.0 / size:.6f} {w / size:.6f} {h / size:.6f}"


def _seg_label_line(polygon: np.ndarray, size: int) -> str:
    pts = np.clip(polygon.astype(np.float32) / float(size), 0.0, 1.0)
    flat = " ".join(f"{float(v):.6f}" for v in pts.reshape(-1))
    return f"0 {flat}"


def _gt_overlay(image_bgr: np.ndarray, objects: list[dict[str, Any]], defects: list[dict[str, Any]]) -> np.ndarray:
    canvas = image_bgr.copy()
    for obj in objects:
        pts = np.round(np.asarray(obj["polygon"], dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, (60, 230, 80), 2, cv2.LINE_AA)
    for defect in defects:
        x1, y1, x2, y2 = [int(round(v)) for v in defect["bbox_xyxy"]]
        color = {"scratch": (40, 40, 255), "stain": (0, 160, 255), "pit": (235, 40, 220)}.get(defect["class_name"], (0, 0, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, defect["class_name"], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------
def generate_dataset(
    out: str | Path,
    train: int = 160,
    val: int = 40,
    test: int = 40,
    size: int = 448,
    seed: int = 42,
    mm_per_px: float = 0.1,
    overwrite: bool = False,
) -> dict[str, Any]:
    out = Path(out).resolve()
    if out == ROOT.resolve() or out.parent == out:
        raise ValueError(f"Refusing to use unsafe output path: {out}")
    if int(train) < 1 or int(val) < 1 or int(test) < 1:
        raise ValueError("train, val and test counts must all be >= 1")
    if int(size) < 256:
        raise ValueError("size must be >= 256 for meaningful synthetic targets")

    if out.exists():
        if any(out.iterdir()):
            if not overwrite:
                raise FileExistsError(f"Output directory is not empty: {out}. Use --overwrite to regenerate.")
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    for task in ("det", "seg"):
        for subset in ("images", "labels"):
            for split in SPLITS:
                (out / task / subset / split).mkdir(parents=True, exist_ok=True)
    (out / "metadata").mkdir(parents=True, exist_ok=True)

    split_counts = {"train": int(train), "val": int(val), "test": int(test)}
    all_metadata: dict[str, list[dict[str, Any]]] = {}
    all_previews: dict[str, list[np.ndarray]] = {}
    counts = {
        "images": {split: count for split, count in split_counts.items()},
        "defects": {split: {name: 0 for name in DEFECT_NAMES} for split in SPLITS},
        "targets": {split: 0 for split in SPLITS},
        "negative_images": {split: 0 for split in SPLITS},
    }

    for split_index, split in enumerate(SPLITS):
        rng = np.random.default_rng(int(seed) + 1009 * split_index)
        count = split_counts[split]
        records: list[dict[str, Any]] = []
        previews: list[np.ndarray] = []
        next_class = 0

        for image_index in range(count):
            n_objects = int(rng.integers(2, 5))
            objects = _place_objects(rng, int(size), n_objects)
            canvas = _make_background(rng, int(size))
            for obj_index, obj in enumerate(objects):
                mask = np.zeros((int(size), int(size)), dtype=np.uint8)
                pts = np.round(obj["polygon"]).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [pts], 255)
                obj["mask"] = mask
                obj["dist"] = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                obj["base_bgr"] = _choose_base_color(rng)
                obj["defect_count"] = 0
                obj["index"] = obj_index

                # drop shadow
                dx, dy = float(rng.uniform(3.0, 7.0)), float(rng.uniform(3.0, 7.0))
                shift = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
                shadow = cv2.warpAffine(mask.astype(np.float32) / 255.0, shift, (int(size), int(size)))
                shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=float(rng.uniform(3.5, 6.0)))
                canvas *= 1.0 - (0.34 * shadow)[..., None]

                surface = _make_surface(rng, obj["base_bgr"], int(size))
                canvas[mask > 0] = surface[mask > 0]
                temp = np.clip(canvas, 0, 255).astype(np.uint8)
                outline_color = tuple(int(v) for v in np.clip(obj["base_bgr"] * 0.55, 10.0, 200.0))
                cv2.polylines(temp, [pts], True, outline_color, 2, cv2.LINE_AA)
                canvas = temp.astype(np.float32)

            # ---- defects -------------------------------------------------
            planned = 0 if float(rng.random()) < 0.10 else int(rng.integers(1, 5))
            defects: list[dict[str, Any]] = []
            defect_regions: list[tuple[float, float, float]] = []
            for _ in range(planned):
                if all(obj["defect_count"] >= 2 for obj in objects):
                    break
                class_name = DEFECT_NAMES[next_class % len(DEFECT_NAMES)]
                for _attempt in range(60):
                    candidates = [obj for obj in objects if obj["defect_count"] < 2]
                    obj = candidates[int(rng.integers(0, len(candidates)))]
                    drawn = _draw_defect(canvas, obj, class_name, rng, defect_regions, int(size))
                    if drawn is None:
                        continue
                    new_canvas, bbox, region = drawn
                    canvas = new_canvas
                    defect_regions.append(region)
                    obj["defect_count"] += 1
                    class_id = DEFECT_NAMES.index(class_name)
                    defects.append(
                        {
                            "class_id": class_id,
                            "class_name": class_name,
                            "bbox_xyxy": [float(v) for v in bbox],
                            "center_px": [float((bbox[0] + bbox[2]) / 2.0), float((bbox[1] + bbox[3]) / 2.0)],
                            "object_index": int(obj["index"]),
                        }
                    )
                    next_class = (next_class + 1) % len(DEFECT_NAMES)
                    break

            image_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
            file_name = f"gv_{split}_{image_index:04d}.jpg"

            # Save a copy under each task's images/ directory (separate labels/ siblings).
            cv2.imwrite(str(out / "det" / "images" / split / file_name), image_u8, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "seg" / "images" / split / file_name), image_u8, [cv2.IMWRITE_JPEG_QUALITY, 95])

            det_lines: list[str] = []
            for defect in defects:
                det_lines.append(_det_label_line(defect["class_id"], defect["bbox_xyxy"], int(size)))
                counts["defects"][split][defect["class_name"]] += 1
            (out / "det" / "labels" / split / f"{Path(file_name).stem}.txt").write_text(
                "\n".join(det_lines) + ("\n" if det_lines else ""), encoding="utf-8"
            )

            seg_lines: list[str] = []
            object_records: list[dict[str, Any]] = []
            for obj in objects:
                polygon = _polygon_from_mask(obj["mask"])
                seg_lines.append(_seg_label_line(polygon, int(size)))
                measurement = measure_from_mask(obj["mask"], mm_per_px=float(mm_per_px)).to_dict()
                object_records.append(
                    {
                        "index": int(obj["index"]),
                        "shape": obj["shape"],
                        "params": {k: float(v) for k, v in obj["params"].items()},
                        "angle_deg": obj["angle_deg"],
                        "polygon_px": polygon.astype(float).round(3).tolist(),
                        "measurement": measurement,
                    }
                )
                counts["targets"][split] += 1
            (out / "seg" / "labels" / split / f"{Path(file_name).stem}.txt").write_text(
                "\n".join(seg_lines) + ("\n" if seg_lines else ""), encoding="utf-8"
            )

            if not defects:
                counts["negative_images"][split] += 1
            records.append(
                {
                    "file_name": file_name,
                    "split": split,
                    "width": int(size),
                    "height": int(size),
                    "mm_per_px": float(mm_per_px),
                    "objects": object_records,
                    "defects": defects,
                }
            )
            if len(previews) < 4:
                previews.append(_gt_overlay(image_u8, [{"polygon": np.round(o["polygon"]).astype(int)} for o in objects], defects))

        all_metadata[split] = records
        all_previews[split] = previews
        (out / "metadata" / f"{split}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{split}] images={count}, targets={counts['targets'][split]}, "
            f"defects={counts['defects'][split]}, negative_images={counts['negative_images'][split]}"
        )

    # ---- data.yaml files ------------------------------------------------
    for task, names in (("det", DEFECT_NAMES), ("seg", TARGET_NAMES)):
        data_cfg = {
            "path": (out / task).as_posix(),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {index: name for index, name in enumerate(names)},
        }
        (out / task / "data.yaml").write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # ---- preview grid (first 4 train images with ground-truth overlay) ---
    previews = all_previews.get("train", [])
    if previews:
        tiles = []
        for tile in previews[:4]:
            tile = cv2.resize(tile, (int(size), int(size)), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, "GROUND TRUTH (synthetic)", (12, int(size) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 60), 2, cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
        cv2.imwrite(str(out / "preview_train.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # ---- dataset card ---------------------------------------------------
    card = [
        "# GVision Synthetic Dataset Card",
        "",
        "- 状态：由 `tools/generate_synthetic.py` 生成；仅用于代码通路冒烟，不代表真实产线精度。",
        f"- 图像尺寸：{size}×{size}；随机种子：{seed}；mm_per_px：{mm_per_px}（仅演示换算）",
        f"- 划分：train={train}，val={val}，test={test}",
        "- 检测类别：" + "，".join(f"{i}={n}" for i, n in enumerate(DEFECT_NAMES)),
        "- 分割类别：" + "，".join(f"{i}={n}" for i, n in enumerate(TARGET_NAMES)),
        "",
        "## 计数",
        "```json",
        json.dumps(counts, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 用途与限制",
        "- 可验证标签格式、训练/推理/测量/可视化代码通路；",
        "- 合成纹理、光照、缺陷形态较简单，指标不能外推到真实材料、纺织或医疗图像；",
        "- 检测和分割是两份数据集目录，图像内容相同、标签独立；",
        "- `metadata/*.json` 仅用于合成数据定位/测量对照，不参与训练；",
        "- 重新生成会改变随机样本，除非 seed 与参数保持不变。",
    ]
    (out / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")

    summary = {"out": str(out), "size": int(size), "seed": int(seed), "mm_per_px": float(mm_per_px), "counts": counts}
    (out / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Dataset written to: {out}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate GVision synthetic detection + segmentation data")
    parser.add_argument("--out", default=str(ROOT / "data" / "datasets" / "synthetic" / "gvision_synth"))
    parser.add_argument("--train", type=int, default=160)
    parser.add_argument("--val", type=int, default=40)
    parser.add_argument("--test", type=int, default=40)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mm-per-px", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true", help="DANGER: remove and regenerate the output directory")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        generate_dataset(
            out=args.out,
            train=args.train,
            val=args.val,
            test=args.test,
            size=args.size,
            seed=args.seed,
            mm_per_px=args.mm_per_px,
            overwrite=bool(args.overwrite),
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

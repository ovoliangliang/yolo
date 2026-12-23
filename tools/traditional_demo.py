"""Classical OpenCV demo: preprocessing, Canny, Hough, contour measurement, matching.

Self-contained (no trained weights needed). Run only after approval. Outputs are
written to reports/traditional; the report includes actual computed values from
this script, not hand-written claims.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.geometry import (  # noqa: E402
    detect_edges,
    hough_circles,
    hough_lines,
    measure_bright_object,
)
from gvision.matching import (  # noqa: E402
    available_feature_methods,
    draw_feature_matches,
    match_features,
    template_match,
)
from gvision.preprocess import apply_preprocess  # noqa: E402


def _label_panel(image: np.ndarray, text: str) -> np.ndarray:
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (0, 0, 0), cv2.FILLED)
    cv2.putText(canvas, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _make_geometric_scene(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    height, width = 640, 640
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    background = np.empty((height, width, 3), dtype=np.float32)
    background[:] = (28.0, 31.0, 36.0)
    background += ((xx / width - 0.5) * 8.0 + (yy / height - 0.5) * 6.0)[..., None]
    background += rng.normal(0.0, 2.0, (height, width, 1)).astype(np.float32)
    scene = np.clip(background, 0, 255).astype(np.uint8)

    # A rotated bright plate: nominal 180 x 100 px -> 18 x 10 mm at 0.1 mm/px.
    plate = ((190.0, 250.0), (180.0, 100.0), 15.0)
    plate_pts = cv2.boxPoints(plate).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(scene, [plate_pts], (200, 205, 210))
    cv2.polylines(scene, [plate_pts], True, (235, 238, 240), 2, cv2.LINE_AA)
    # A tiny dark mark inside the plate (the bright object measurement still uses the outer contour).
    cv2.circle(scene, (190, 250), 6, (110, 115, 120), cv2.FILLED, cv2.LINE_AA)

    # Ring-like parts for Hough circle demonstration.
    rings = [((505, 135), 46), ((520, 365), 32)]
    for center, radius in rings:
        cv2.circle(scene, center, radius, (220, 225, 230), 4, cv2.LINE_AA)
        cv2.circle(scene, center, max(2, radius - 12), (70, 75, 80), 2, cv2.LINE_AA)

    # Straight guides for probabilistic Hough lines.
    guides = [((40, 570), (600, 570)), ((40, 598), (500, 598)), ((70, 500), (70, 625)), ((130, 500), (130, 625))]
    for p1, p2 in guides:
        cv2.line(scene, p1, p2, (190, 200, 205), 3, cv2.LINE_AA)

    meta = {
        "size": [width, height],
        "plate_nominal_px": {"long": 180.0, "short": 100.0, "angle_deg": 15.0, "center": [190.0, 250.0]},
        "rings_nominal": [{"center": [float(c[0]), float(c[1])], "radius": float(r)} for c, r in rings],
    }
    return scene, meta


def _make_pattern(rng: np.random.Generator, width: int = 220, height: int = 150) -> np.ndarray:
    pattern = np.full((height, width, 3), 38, dtype=np.uint8)
    cv2.rectangle(pattern, (8, 8), (width - 9, height - 9), (225, 228, 232), 3, cv2.LINE_AA)
    cv2.rectangle(pattern, (28, 28), (90, 78), (70, 170, 230), 3, cv2.LINE_AA)
    cv2.circle(pattern, (155, 55), 23, (230, 190, 60), 3, cv2.LINE_AA)
    for x in range(35, width - 20, 26):
        cv2.circle(pattern, (x, 110), 3, (190, 195, 200), -1, cv2.LINE_AA)
    cv2.putText(pattern, "GVision", (35, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 232, 235), 2, cv2.LINE_AA)
    noise = rng.normal(0.0, 2.5, pattern.shape).astype(np.float32)
    return np.clip(pattern.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _make_registration_scenes(
    rng: np.random.Generator,
    pattern: np.ndarray,
    width: int = 640,
    height: int = 480,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    base = np.full((height, width, 3), 27, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base += ((xx / width - 0.5) * 6.0 + (yy / height - 0.5) * 4.0)[..., None]
    base += rng.normal(0.0, 2.0, (height, width, 1)).astype(np.float32)
    base_u8 = np.clip(base, 0, 255).astype(np.uint8)

    ph, pw = pattern.shape[:2]
    # Plain scene: fixed orientation and scale; useful for normalized cross-correlation.
    plain = base_u8.copy()
    plain_top_left = [300, 170]
    plain[plain_top_left[1] : plain_top_left[1] + ph, plain_top_left[0] : plain_top_left[0] + pw] = pattern

    # Rotated + slightly scaled scene: feature matching is needed here.
    rotated = base_u8.copy()
    center = (width * 0.56, height * 0.52)
    matrix = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), 18.0, 0.95)
    matrix[0, 2] += center[0] - pw / 2.0
    matrix[1, 2] += center[1] - ph / 2.0
    warped = cv2.warpAffine(pattern, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpAffine(np.full((ph, pw), 255, dtype=np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rotated[mask > 0] = warped[mask > 0]
    return plain, rotated, plain_top_left


def _draw_lines(scene: np.ndarray, lines: list[dict]) -> np.ndarray:
    canvas = scene.copy()
    colors = [(60, 220, 80), (255, 160, 50), (80, 200, 255), (230, 90, 220), (240, 230, 70)]
    for index, line in enumerate(lines[:25]):
        color = colors[index % len(colors)]
        cv2.line(canvas, (int(round(line["x1"])), int(round(line["y1"]))), (int(round(line["x2"])), int(round(line["y2"]))), color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{line['angle_deg']:.0f}deg", (int(line["x1"]) + 3, int(line["y1"]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
    return _label_panel(canvas, f"Probabilistic Hough lines: {len(lines)}")


def _draw_circles(scene: np.ndarray, circles: list[dict]) -> np.ndarray:
    canvas = scene.copy()
    for circle in circles:
        x, y, r = int(round(circle["x"])), int(round(circle["y"])), int(round(circle["r"]))
        cv2.circle(canvas, (x, y), r, (60, 230, 90), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, (x, y), (255, 180, 50), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(canvas, f"r={r}px", (x + 5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 220, 90), 1, cv2.LINE_AA)
    return _label_panel(canvas, f"Gradient Hough circles: {len(circles)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run classical OpenCV GVision demo and save figures")
    parser.add_argument("--out", default=str(ROOT / "reports" / "traditional"))
    parser.add_argument("--mm-per-px", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))
    report: dict = {"mm_per_px": float(args.mm_per_px), "seed": int(args.seed)}

    t0 = time.perf_counter()
    scene, meta = _make_geometric_scene(rng)
    cv2.imwrite(str(out / "input_scene.png"), scene)

    # ---- preprocessing grid -------------------------------------------------
    recipe = [
        {"name": "gamma", "gamma": 1.15},
        {"name": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]},
    ]
    processed = apply_preprocess(scene, recipe)
    edges = detect_edges(scene, low=60, high=160)
    panel_size = 420
    original_panel = _label_panel(cv2.resize(scene, (panel_size, panel_size)), "original")
    gray_panel = _label_panel(cv2.resize(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), (panel_size, panel_size)), "gray")
    edge_panel = _label_panel(cv2.resize(edges, (panel_size, panel_size)), "Canny (60, 160)")
    enhanced_panel = _label_panel(cv2.resize(processed, (panel_size, panel_size)), "gamma 1.15 + CLAHE 2.0")
    grid = np.vstack([np.hstack([original_panel, gray_panel]), np.hstack([edge_panel, enhanced_panel])])
    cv2.imwrite(str(out / "01_preprocess.png"), grid)
    report["preprocess"] = {"recipe": recipe, "edge_pixel_count": int((edges > 0).sum())}

    # ---- Hough lines / circles ---------------------------------------------
    lines = hough_lines(scene, canny_low=60, canny_high=160, threshold=55, min_line_length=55, max_line_gap=8)
    cv2.imwrite(str(out / "02_hough_lines.png"), _draw_lines(scene, lines))
    report["hough_lines"] = {"count": len(lines), "top5": lines[:5]}

    circles = hough_circles(scene, dp=1.2, min_dist=55, param1=100, param2=24, min_radius=20, max_radius=70)
    cv2.imwrite(str(out / "03_hough_circles.png"), _draw_circles(scene, circles))
    report["hough_circles"] = {"count": len(circles), "detected": circles, "nominal": meta["rings_nominal"]}

    # ---- Otsu + Canny/contour + minAreaRect measurement --------------------
    t_measure = time.perf_counter()
    measurement, clean_mask, contour, binary = measure_bright_object(
        scene, mm_per_px=float(args.mm_per_px), blur_ksize=5, invert=False, close_kernel=5, min_area=64.0
    )
    measure_ms = (time.perf_counter() - t_measure) * 1000.0
    measure_canvas = scene.copy()
    overlay = measure_canvas.copy()
    cv2.drawContours(overlay, [contour], -1, (60, 210, 90), cv2.FILLED)
    measure_canvas = cv2.addWeighted(overlay, 0.25, measure_canvas, 0.75, 0.0)
    cv2.drawContours(measure_canvas, [contour], -1, (50, 240, 90), 2, cv2.LINE_AA)
    corners = np.round(np.asarray(measurement.corners_px)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(measure_canvas, [corners], True, (50, 200, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(measure_canvas, (int(round(measurement.center_px[0])), int(round(measurement.center_px[1]))), (40, 80, 255), cv2.MARKER_CROSS, 18, 2)
    text = f"L={measurement.long_side_mm:.2f}mm S={measurement.short_side_mm:.2f}mm angle={measurement.angle_deg:.1f}deg"
    cv2.putText(measure_canvas, text, (150, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (250, 230, 100), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "04_measurement.png"), _label_panel(measure_canvas, "Otsu + contour + minAreaRect measurement"))
    cv2.imwrite(str(out / "04_measurement_mask.png"), clean_mask * 255)

    nominal = meta["plate_nominal_px"]
    report["measurement"] = measurement.to_dict()
    report["measurement"].update(
        {
            "elapsed_ms": round(measure_ms, 3),
            "nominal_long_mm": nominal["long"] * float(args.mm_per_px),
            "nominal_short_mm": nominal["short"] * float(args.mm_per_px),
            "nominal_long_px": nominal["long"],
            "nominal_short_px": nominal["short"],
            "error_long_px": measurement.long_side_px - nominal["long"],
            "error_short_px": measurement.short_side_px - nominal["short"],
            "note": "Measured rectangle comes from a filled synthetic polygon; this is a toy demonstration, not real metrology.",
        }
    )

    # ---- template matching + SIFT / ORB / optional SURF --------------------
    pattern = _make_pattern(rng)
    plain_scene, rotated_scene, plain_top_left = _make_registration_scenes(rng, pattern)
    cv2.imwrite(str(out / "template.png"), pattern)
    cv2.imwrite(str(out / "registration_plain.png"), plain_scene)
    cv2.imwrite(str(out / "registration_rotated.png"), rotated_scene)

    tm = template_match(plain_scene, pattern)
    tm_canvas = plain_scene.copy()
    cv2.rectangle(tm_canvas, tuple(tm["top_left"]), tuple(tm["bottom_right"]), (50, 230, 80), 2)
    cv2.putText(tm_canvas, f"NCC={tm['score']:.4f}", (tm["top_left"][0], max(16, tm["top_left"][1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 240, 100), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "05_template_match.png"), _label_panel(tm_canvas, "Fixed-scale template match (TM_CCOEFF_NORMED)"))
    report["template_match"] = {**tm, "nominal_top_left": plain_top_left}

    feature_results: dict = {}
    availability = available_feature_methods()
    for method, filename, title in (
        ("sift", "06_sift_match.png", "SIFT + ratio test + RANSAC homography"),
        ("orb", "07_orb_match.png", "ORB + ratio test + RANSAC homography"),
    ):
        started = time.perf_counter()
        try:
            result, details = match_features(pattern, rotated_scene, method=method, return_details=True)
            elapsed = (time.perf_counter() - started) * 1000.0
            drawn = draw_feature_matches(details, max_matches=30)
            drawn = _label_panel(drawn, f"{method.upper()} inliers={result.inliers} good={result.good_matches} kp={result.keypoints_template}/{result.keypoints_scene}")
            cv2.imwrite(str(out / filename), drawn)
            feature_results[method] = {**result.to_dict(), "elapsed_ms": round(elapsed, 3), "available": True}
        except Exception as exc:
            feature_results[method] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"{method.upper()} unavailable/failed: {feature_results[method]['error']}")

    surf_entry: dict = {"available": bool(availability.get("surf"))}
    if surf_entry["available"]:
        try:
            started = time.perf_counter()
            result, details = match_features(pattern, rotated_scene, method="surf", return_details=True)
            elapsed = (time.perf_counter() - started) * 1000.0
            drawn = draw_feature_matches(details, max_matches=30)
            drawn = _label_panel(drawn, f"SURF inliers={result.inliers} good={result.good_matches}")
            cv2.imwrite(str(out / "08_surf_match.png"), drawn)
            surf_entry.update({**result.to_dict(), "elapsed_ms": round(elapsed, 3)})
        except Exception as exc:
            surf_entry.update({"available": True, "success": False, "error": f"{type(exc).__name__}: {exc}"})
    else:
        surf_entry["note"] = "SURF not available in this OpenCV build (no xfeatures2d); skipped honestly. SIFT/ORB used instead."
        print(surf_entry["note"])
    feature_results["surf"] = surf_entry
    report["features"] = feature_results
    report["opencv_feature_availability"] = availability
    report["total_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

    report_path = out / "traditional_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Traditional demo written to: {out}")
    print(f"plate: L={measurement.long_side_mm:.3f}mm S={measurement.short_side_mm:.3f}mm angle={measurement.angle_deg:.2f}")
    print(f"lines={len(lines)} circles={len(circles)} template_score={tm['score']:.4f}")
    for method in ("sift", "orb", "surf"):
        print(method.upper(), feature_results[method])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

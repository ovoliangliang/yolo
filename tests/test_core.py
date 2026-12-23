"""Standard-library unittest coverage for GVision's non-YOLO core.

These tests have NOT been executed in the documentation/skeleton stage. Run:
    python -m unittest discover -s tests -v
after approval. No test requires model weights or network access.
"""

from __future__ import annotations

import math
import sys
import unittest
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
    mask_iou,
    measure_bright_object,
    measure_from_mask,
    prepare_mask,
)
from gvision.matching import available_feature_methods, match_features, template_match  # noqa: E402
from gvision.preprocess import apply_preprocess  # noqa: E402
from gvision.quality import evaluate_quality  # noqa: E402
from gvision.visualize import annotate_result  # noqa: E402


def _rotated_rect_mask(size: int, center: tuple[float, float], dims: tuple[float, float], angle: float) -> np.ndarray:
    rect = (center, dims, angle)
    points = np.round(cv2.boxPoints(rect)).astype(np.int32).reshape(-1, 1, 2)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask


def _pattern(width: int = 240, height: int = 160) -> np.ndarray:
    pattern = np.full((height, width, 3), 30, dtype=np.uint8)
    cv2.rectangle(pattern, (8, 8), (width - 9, height - 9), (225, 228, 232), 3, cv2.LINE_AA)
    cv2.rectangle(pattern, (24, 24), (90, 78), (70, 170, 230), 3, cv2.LINE_AA)
    cv2.circle(pattern, (160, 52), 23, (230, 190, 60), 3, cv2.LINE_AA)
    for x in range(28, width - 15, 22):
        cv2.circle(pattern, (x, 104), 4, (200, 200, 205), -1, cv2.LINE_AA)
        cv2.line(pattern, (x, 88), (x + 12, 128), (150, 190, 240), 2, cv2.LINE_AA)
    cv2.putText(pattern, "GVision", (32, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (235, 235, 235), 2, cv2.LINE_AA)
    return pattern


def _warped_scene(pattern: np.ndarray, width: int = 640, height: int = 480, angle: float = 18.0, scale: float = 0.95) -> np.ndarray:
    ph, pw = pattern.shape[:2]
    scene = np.full((height, width, 3), 27, dtype=np.uint8)
    center = (width * 0.56, height * 0.52)
    matrix = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, scale)
    matrix[0, 2] += center[0] - pw / 2.0
    matrix[1, 2] += center[1] - ph / 2.0
    warped = cv2.warpAffine(pattern, matrix, (width, height), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.full((ph, pw), 255, np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST)
    scene[mask > 0] = warped[mask > 0]
    return scene


class TestPreprocess(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (128, 1))[..., None]
        self.image = np.repeat(self.image, 3, axis=2)

    def test_gamma_direction(self) -> None:
        original_mean = float(self.image.mean())
        self.assertGreater(float(apply_preprocess(self.image, [{"name": "gamma", "gamma": 0.5}]).mean()), original_mean)
        self.assertLess(float(apply_preprocess(self.image, [{"name": "gamma", "gamma": 2.0}]).mean()), original_mean)

    def test_clahe_preserves_shape_and_dtype(self) -> None:
        output = apply_preprocess(self.image, [{"name": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]}])
        self.assertEqual(output.shape, self.image.shape)
        self.assertEqual(output.dtype, np.uint8)

    def test_median_reduces_impulse_noise(self) -> None:
        rng = np.random.default_rng(0)
        clean = np.full((100, 100), 128, dtype=np.uint8)
        noisy = clean.copy()
        indices = rng.choice(noisy.size, size=500, replace=False)
        noisy.reshape(-1)[indices] = 0
        noisy.reshape(-1)[indices[:250]] = 255
        filtered = apply_preprocess(noisy, [{"name": "median", "ksize": 3}])
        self.assertLess(
            float(np.abs(filtered.astype(np.int16) - clean.astype(np.int16)).mean()),
            float(np.abs(noisy.astype(np.int16) - clean.astype(np.int16)).mean()),
        )

    def test_recipe_validation(self) -> None:
        output = apply_preprocess(self.image, [{"name": "gaussian", "ksize": 3}, {"name": "unsharp", "amount": 0.5}])
        self.assertEqual(output.shape, self.image.shape)
        with self.assertRaises(ValueError):
            apply_preprocess(self.image, [{"name": "does-not-exist"}])
        with self.assertRaises(ValueError):
            apply_preprocess(self.image, [{"name": "gaussian", "ksize": 4}])
        with self.assertRaises(TypeError):
            apply_preprocess(self.image.astype(np.float32), [])


class TestGeometry(unittest.TestCase):
    def test_rotated_rectangle_measurement(self) -> None:
        mask = _rotated_rect_mask(400, (200.0, 190.0), (160.0, 80.0), 30.0)
        m = measure_from_mask(mask, mm_per_px=0.1)
        self.assertLess(abs(m.center_px[0] - 200.0), 2.0)
        self.assertLess(abs(m.center_px[1] - 190.0), 2.0)
        self.assertLess(abs(m.long_side_px - 160.0), 4.0)
        self.assertLess(abs(m.short_side_px - 80.0), 4.0)
        self.assertAlmostEqual(m.long_side_mm, m.long_side_px * 0.1, places=6)
        angle_error = abs((m.angle_deg - 30.0 + 90.0) % 180.0 - 90.0)
        self.assertLess(angle_error, 2.0)
        self.assertEqual(len(m.corners_px), 4)
        self.assertGreaterEqual(len(m.polygon_px), 3)
        self.assertGreater(m.extent, 0.95)
        self.assertGreater(m.solidity, 0.95)

    def test_hole_is_filled_by_clean_mask(self) -> None:
        mask = np.zeros((100, 120), dtype=np.uint8)
        cv2.rectangle(mask, (20, 20), (99, 79), 1, cv2.FILLED)
        mask[42:58, 50:70] = 0
        cleaned, contour = prepare_mask(mask, close_kernel=3, min_area=10)
        self.assertGreater(int(cleaned.sum()), int((mask > 0).sum()))
        self.assertGreater(cv2.contourArea(contour), 3500.0)

    def test_empty_mask_and_bad_scale(self) -> None:
        with self.assertRaises(ValueError):
            measure_from_mask(np.zeros((50, 50), dtype=np.uint8))
        mask = _rotated_rect_mask(100, (50.0, 50.0), (40.0, 20.0), 0.0)
        with self.assertRaises(ValueError):
            measure_from_mask(mask, mm_per_px=0.0)

    def test_mask_iou(self) -> None:
        mask = _rotated_rect_mask(200, (100.0, 100.0), (100.0, 50.0), 0.0)
        self.assertEqual(mask_iou(mask, mask), 1.0)
        empty = np.zeros_like(mask)
        self.assertEqual(mask_iou(mask, empty), 0.0)
        left = np.zeros((100, 100), dtype=np.uint8)
        right = np.zeros((100, 100), dtype=np.uint8)
        left[:, :40] = 1
        right[:, 60:] = 1
        self.assertEqual(mask_iou(left, right), 0.0)
        shifted_left = np.zeros_like(left)
        shifted_left[:, 20:60] = left[:, :40]
        overlap = mask_iou(left, shifted_left)
        self.assertAlmostEqual(overlap, 20.0 / 60.0, places=6)

    def test_bright_object_measurement(self) -> None:
        image = np.zeros((300, 320, 3), dtype=np.uint8)
        cv2.rectangle(image, (60, 100), (219, 179), (220, 225, 230), cv2.FILLED)
        m, mask, contour, binary = measure_bright_object(image, mm_per_px=0.2, blur_ksize=3, close_kernel=3)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertGreater(len(contour), 0)
        self.assertEqual(binary.dtype, np.uint8)
        self.assertLess(abs(m.long_side_px - 160.0), 4.0)
        self.assertLess(abs(m.short_side_px - 80.0), 4.0)
        self.assertAlmostEqual(m.long_side_mm, m.long_side_px * 0.2, places=6)

    def test_canny_hough_line_and_circle(self) -> None:
        image = np.zeros((320, 320, 3), dtype=np.uint8)
        cv2.rectangle(image, (45, 70), (275, 250), (230, 230, 230), 3)
        cv2.circle(image, (160, 160), 45, (230, 230, 230), 3, cv2.LINE_AA)
        edges = detect_edges(image, low=60, high=160)
        self.assertGreater(int((edges > 0).sum()), 100)
        lines = hough_lines(image, canny_low=60, canny_high=160, threshold=40, min_line_length=50, max_line_gap=6)
        self.assertGreaterEqual(len(lines), 2)
        circles = hough_circles(image, dp=1.2, min_dist=50, param1=100, param2=16, min_radius=30, max_radius=65)
        self.assertGreaterEqual(len(circles), 1)
        self.assertTrue(any(math.hypot(c["x"] - 160, c["y"] - 160) < 8.0 for c in circles))


class TestQuality(unittest.TestCase):
    def test_sharp_vs_blurred(self) -> None:
        rng = np.random.default_rng(1)
        sharp = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
        blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=5.0)
        self.assertGreater(evaluate_quality(sharp)["blur_var"], evaluate_quality(blurred)["blur_var"])

    def test_dark_image_flagged(self) -> None:
        result = evaluate_quality(np.zeros((128, 128, 3), dtype=np.uint8))
        self.assertEqual(result["verdict"], "review")
        self.assertIn("too_dark", result["reasons"])
        self.assertIn("low_contrast", result["reasons"])

    def test_checkerboard_passes_default_thresholds(self) -> None:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        image[::2, ::2] = 190
        image[1::2, 1::2] = 190
        image[::2, 1::2] = 60
        image[1::2, ::2] = 60
        result = evaluate_quality(image)
        self.assertEqual(result["verdict"], "pass", result["reasons"])
        self.assertGreater(result["entropy"], 0.9)


class TestMatching(unittest.TestCase):
    def test_fixed_template_match(self) -> None:
        pattern = _pattern()
        scene = np.full((360, 520, 3), 25, dtype=np.uint8)
        x0, y0 = 170, 110
        scene[y0 : y0 + pattern.shape[0], x0 : x0 + pattern.shape[1]] = pattern
        result = template_match(scene, pattern)
        self.assertEqual(result["top_left"], [x0, y0])
        self.assertGreater(result["score"], 0.99)

    def test_sift_and_orb_match_rotated_template(self) -> None:
        pattern = _pattern()
        scene = _warped_scene(pattern)
        availability = available_feature_methods()
        self.assertTrue(availability["sift"])
        self.assertTrue(availability["orb"])
        sift = match_features(pattern, scene, method="sift")
        self.assertTrue(sift.success, sift.to_dict())
        self.assertGreaterEqual(sift.inliers, 8)
        self.assertEqual(np.asarray(sift.homography).shape, (3, 3))
        orb = match_features(pattern, scene, method="orb")
        self.assertTrue(orb.success, orb.to_dict())
        self.assertGreaterEqual(orb.inliers, 8)

    def test_surf_optional_behaviour(self) -> None:
        pattern = _pattern()
        scene = _warped_scene(pattern)
        if available_feature_methods()["surf"]:
            result = match_features(pattern, scene, method="surf")
            self.assertIn("inliers", result.to_dict())
        else:
            with self.assertRaises(RuntimeError):
                match_features(pattern, scene, method="surf")


class TestVisualization(unittest.TestCase):
    def test_annotate_consumes_result_dict(self) -> None:
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        result = {
            "decision": {"status": "NG", "reasons": ["1 defect(s) detected"]},
            "quality": {"verdict": "pass"},
            "objects": [
                {
                    "class_name": "target",
                    "confidence": 0.9,
                    "bbox_xyxy": [40, 60, 200, 190],
                    "center_px": [120, 125],
                    "corners_px": [[40, 60], [200, 60], [200, 190], [40, 190]],
                    "polygon_px": [[40, 60], [200, 60], [200, 190], [40, 190]],
                    "long_side_mm": 16.0,
                    "short_side_mm": 13.0,
                }
            ],
            "defects": [{"class_name": "scratch", "confidence": 0.8, "bbox_xyxy": [80, 90, 140, 110]}],
        }
        canvas = annotate_result(image, result)
        self.assertEqual(canvas.shape, image.shape)
        self.assertEqual(canvas.dtype, np.uint8)
        self.assertGreater(int(canvas.sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

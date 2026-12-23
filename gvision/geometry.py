"""Classical geometry: edges, contours, Hough transforms and measurements.

Pixel measurements here are deliberately plain OpenCV geometry.  They are suitable
for the synthetic smoke demo and for explaining the principle; sub-pixel metrology,
lens calibration and height compensation are real-production extensions described
in the manual, not claimed as implemented here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA/grayscale uint8 image to a single-channel uint8 copy."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image, got {arr.dtype}")
    if arr.ndim == 2:
        return arr.copy()
    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    if arr.shape[2] == 1:
        return arr[..., 0].copy()
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    if arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported channel count: {arr.shape}")


def normalize_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Return a uint8 {0,1} mask from bool / probability / 0-255 inputs."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[2] == 1 else arr.max(axis=2)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty 2D mask, got shape={arr.shape}")
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        return (arr > 0.5).astype(np.uint8)
    max_value = float(arr.max())
    if max_value <= 1:
        return (arr > 0).astype(np.uint8)
    return (arr > 127).astype(np.uint8)


def prepare_mask(
    mask: np.ndarray,
    close_kernel: int = 3,
    min_area: float = 16.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean a binary mask and return ``(largest_component_mask, contour)``.

    A small morphological close fills hairline cracks; only the largest external
    contour is kept.  This helps noisy network masks but changes dimensions slightly,
    so report and validate the kernel for real metrology.
    """
    binary = normalize_binary_mask(mask)
    if binary.max() == 0:
        raise ValueError("Mask is empty")
    k = int(close_kernel)
    if k > 1:
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No contour found in mask")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < float(min_area):
        raise ValueError(f"Largest contour area {cv2.contourArea(contour):.2f} < min_area={min_area}")
    clean = np.zeros(binary.shape, dtype=np.uint8)
    cv2.drawContours(clean, [contour], -1, 1, thickness=cv2.FILLED)
    return clean, contour


@dataclass
class Measurement:
    center_px: tuple[float, float]
    angle_deg: float
    long_side_px: float
    short_side_px: float
    long_side_mm: float
    short_side_mm: float
    equivalent_diameter_mm: float
    area_px: float
    area_mm2: float
    perimeter_px: float
    circularity: float
    extent: float
    solidity: float
    corners_px: list[list[float]]
    polygon_px: list[list[int]]

    def to_dict(self) -> dict:
        return {
            "center_px": [float(self.center_px[0]), float(self.center_px[1])],
            "angle_deg": float(self.angle_deg),
            "long_side_px": float(self.long_side_px),
            "short_side_px": float(self.short_side_px),
            "long_side_mm": float(self.long_side_mm),
            "short_side_mm": float(self.short_side_mm),
            "equivalent_diameter_mm": float(self.equivalent_diameter_mm),
            "area_px": float(self.area_px),
            "area_mm2": float(self.area_mm2),
            "perimeter_px": float(self.perimeter_px),
            "circularity": float(self.circularity),
            "extent": float(self.extent),
            "solidity": float(self.solidity),
            "corners_px": [[float(x), float(y)] for x, y in self.corners_px],
            "polygon_px": [[int(x), int(y)] for x, y in self.polygon_px],
        }


def measure_from_contour(contour: np.ndarray, mm_per_px: float = 1.0) -> Measurement:
    """Measure a contour via its minimum-area rotated rectangle.

    ``long_side_px`` is the longer rectangle edge; ``angle_deg`` is the direction
    of that edge in image coordinates (x right, y down), folded to [0, 180).
    For near-square objects the long-edge identity is unstable and the angle should
    not be used for pose control.  An object's pixel scale is assumed known and
    constant (planar, calibrated camera).
    """
    if not np.isfinite(mm_per_px) or mm_per_px <= 0:
        raise ValueError(f"mm_per_px must be > 0, got {mm_per_px}")
    contour = np.asarray(contour)
    area = float(cv2.contourArea(contour))
    if area <= 0:
        raise ValueError("Contour area must be positive")
    perimeter = float(cv2.arcLength(contour, True))
    rect = cv2.minAreaRect(contour)
    (cx, cy), _, _ = rect
    corners = cv2.boxPoints(rect).astype(np.float64)
    edges = np.roll(corners, -1, axis=0) - corners
    edge_lengths = np.linalg.norm(edges, axis=1)
    long_idx = int(np.argmax(edge_lengths))
    long_side = float(edge_lengths[long_idx])
    short_side = float(np.min(edge_lengths))
    long_vec = edges[long_idx]
    angle = float(math.degrees(math.atan2(float(long_vec[1]), float(long_vec[0]))) % 180.0)

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    approx_epsilon = max(0.3, 0.003 * perimeter)
    polygon = cv2.approxPolyDP(contour, approx_epsilon, True).reshape(-1, 2)
    if len(polygon) < 3:
        polygon = contour.reshape(-1, 2)
    equivalent_diameter_px = 2.0 * math.sqrt(area / math.pi)

    return Measurement(
        center_px=(float(cx), float(cy)),
        angle_deg=angle,
        long_side_px=long_side,
        short_side_px=short_side,
        long_side_mm=long_side * float(mm_per_px),
        short_side_mm=short_side * float(mm_per_px),
        equivalent_diameter_mm=equivalent_diameter_px * float(mm_per_px),
        area_px=area,
        area_mm2=area * float(mm_per_px) * float(mm_per_px),
        perimeter_px=perimeter,
        circularity=float(4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0,
        extent=float(area / (long_side * short_side)) if long_side * short_side > 0 else 0.0,
        solidity=float(area / hull_area) if hull_area > 0 else 0.0,
        corners_px=[[float(x), float(y)] for x, y in corners],
        polygon_px=[[int(x), int(y)] for x, y in polygon],
    )


def measure_from_mask(
    mask: np.ndarray,
    mm_per_px: float = 1.0,
    close_kernel: int = 3,
    min_area: float = 16.0,
) -> Measurement:
    """Clean a mask and measure its largest component."""
    _, contour = prepare_mask(mask, close_kernel=close_kernel, min_area=min_area)
    return measure_from_contour(contour, mm_per_px=mm_per_px)


def measure_bright_object(
    image: np.ndarray,
    mm_per_px: float = 1.0,
    blur_ksize: int = 5,
    invert: bool = False,
    close_kernel: int = 5,
    min_area: float = 64.0,
) -> tuple[Measurement, np.ndarray, np.ndarray, np.ndarray]:
    """Otsu-threshold a bright object on a dark background and measure its contour.

    Returns ``(measurement, clean_mask, contour, threshold_image)``.  This simple
    helper is intended for the synthetic classical demo; it is not a universal
    segmentation method for cluttered real scenes.
    """
    gray = to_gray(image)
    if blur_ksize and blur_ksize > 1:
        if blur_ksize % 2 == 0:
            raise ValueError("blur_ksize must be odd")
        gray = cv2.GaussianBlur(gray, (int(blur_ksize), int(blur_ksize)), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert:
        binary = cv2.bitwise_not(binary)
    clean, contour = prepare_mask(binary, close_kernel=close_kernel, min_area=min_area)
    measurement = measure_from_contour(contour, mm_per_px=mm_per_px)
    return measurement, clean, contour, binary


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """IoU of two binary masks of identical shape."""
    a = normalize_binary_mask(mask_a)
    b = normalize_binary_mask(mask_b)
    if a.shape != b.shape:
        raise ValueError(f"Mask shapes differ: {a.shape} vs {b.shape}")
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(intersection / union) if union else 0.0


def polygon_to_mask(
    polygon_px: np.ndarray | list[list[float]],
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize a pixel-coordinate polygon into a uint8 {0,1} mask."""
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    points = np.round(np.asarray(polygon_px, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [points], 1)
    return mask


def detect_edges(
    image: np.ndarray,
    low: float = 50.0,
    high: float = 150.0,
    aperture_size: int = 3,
    l2gradient: bool = True,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Canny edge map of a grayscale view of ``image``."""
    gray = to_gray(image)
    if blur_sigma and blur_sigma > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=float(blur_sigma))
    if low < 0 or high < 0 or low > high:
        raise ValueError("Canny thresholds must satisfy 0 <= low <= high")
    return cv2.Canny(gray, float(low), float(high), apertureSize=int(aperture_size), L2gradient=bool(l2gradient))


def hough_lines(
    image: np.ndarray,
    canny_low: float = 60.0,
    canny_high: float = 160.0,
    threshold: int = 50,
    min_line_length: float = 40.0,
    max_line_gap: float = 8.0,
    rho: float = 1.0,
    theta_deg: float = 1.0,
) -> list[dict[str, float]]:
    """Probabilistic Hough line segments, sorted by descending length."""
    edges = detect_edges(image, low=canny_low, high=canny_high)
    lines = cv2.HoughLinesP(
        edges,
        float(rho),
        math.radians(float(theta_deg)),
        int(threshold),
        minLineLength=float(min_line_length),
        maxLineGap=float(max_line_gap),
    )
    results: list[dict[str, float]] = []
    if lines is None:
        return results
    for raw in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in raw)
        dx, dy = x2 - x1, y2 - y1
        results.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "length_px": float(math.hypot(dx, dy)),
                "angle_deg": float(math.degrees(math.atan2(dy, dx)) % 180.0),
            }
        )
    return sorted(results, key=lambda item: item["length_px"], reverse=True)


def hough_circles(
    image: np.ndarray,
    dp: float = 1.2,
    min_dist: float = 30.0,
    param1: float = 100.0,
    param2: float = 30.0,
    min_radius: int = 20,
    max_radius: int = 200,
) -> list[dict[str, float]]:
    """Detect circles with the OpenCV gradient Hough transform.

    Lower ``param2`` -> more candidate circles / more false positives; set radius
    limits for the scene.  A light median blur reduces spurious edge votes.
    """
    gray = to_gray(image)
    blurred = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=float(dp),
        minDist=float(min_dist),
        param1=float(param1),
        param2=float(param2),
        minRadius=int(min_radius),
        maxRadius=int(max_radius),
    )
    results: list[dict[str, float]] = []
    if circles is None:
        return results
    for x, y, r in np.asarray(circles).reshape(-1, 3):
        results.append({"x": float(x), "y": float(y), "r": float(r)})
    return sorted(results, key=lambda item: item["r"], reverse=True)

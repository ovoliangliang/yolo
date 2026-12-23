"""Draw GVision results for demos and error analysis (English on-image labels)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

_OBJECT_COLORS = [
    (60, 200, 70),
    (255, 170, 40),
    (190, 90, 255),
    (40, 210, 230),
    (240, 220, 60),
]
_DEFECT_COLORS = {
    "scratch": (40, 40, 255),
    "stain": (0, 150, 255),
    "pit": (230, 40, 220),
}
_STATUS_COLORS = {
    "OK": (40, 150, 40),
    "NG": (30, 30, 220),
    "NO_TARGET": (0, 140, 230),
    "REVIEW": (0, 170, 240),
}


def _text_with_background(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.43,
    thickness: int = 1,
) -> None:
    x, y = origin
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(canvas, (x - 2, y - th - 3), (x + tw + 2, y + baseline + 2), color, cv2.FILLED)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def annotate_result(image: np.ndarray, result: dict[str, Any], alpha: float = 0.30) -> np.ndarray:
    """Overlay object masks/oriented boxes/measurements, defect boxes and status.

    The function only consumes the JSON-like result dict, so it can also visualize
    saved predictions without reloading YOLO.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    elif canvas.ndim == 3 and canvas.shape[2] == 4:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGRA2BGR)

    overlay = canvas.copy()
    objects = result.get("objects", [])
    for index, obj in enumerate(objects):
        polygon = np.asarray(obj.get("polygon_px", []), dtype=np.int32).reshape(-1, 2)
        if len(polygon) >= 3:
            color = _OBJECT_COLORS[index % len(_OBJECT_COLORS)]
            cv2.fillPoly(overlay, [polygon], color)
    canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)

    for index, obj in enumerate(objects):
        color = _OBJECT_COLORS[index % len(_OBJECT_COLORS)]
        polygon = np.asarray(obj.get("polygon_px", []), dtype=np.int32).reshape(-1, 2)
        if len(polygon) >= 3:
            cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        corners = np.asarray(obj.get("corners_px", []), dtype=np.float32).reshape(-1, 2)
        if len(corners) == 4:
            cv2.polylines(canvas, [np.round(corners).astype(np.int32).reshape(-1, 1, 2)], True, color, 1, cv2.LINE_AA)
        center = obj.get("center_px")
        if center is not None:
            cv2.drawMarker(canvas, (int(round(center[0])), int(round(center[1]))), color, cv2.MARKER_CROSS, 12, 2)
        x1, y1, x2, y2 = [int(round(v)) for v in obj.get("bbox_xyxy", [0, 0, 0, 0])]
        label = (
            f"{obj.get('class_name', 'target')}#{index + 1} {obj.get('confidence', 0.0):.2f} "
            f"L={obj.get('long_side_mm', 0.0):.1f} S={obj.get('short_side_mm', 0.0):.1f}mm"
        )
        text_y = y1 - 7 if y1 > 18 else min(canvas.shape[0] - 4, y2 + 16)
        _text_with_background(canvas, label, (max(2, x1), text_y), color)

    for defect in result.get("defects", []):
        color = _DEFECT_COLORS.get(str(defect.get("class_name", "")), (40, 40, 255))
        x1, y1, x2, y2 = [int(round(v)) for v in defect.get("bbox_xyxy", [0, 0, 0, 0])]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{defect.get('class_name', 'defect')} {defect.get('confidence', 0.0):.2f}"
        text_y = y1 - 6 if y1 > 18 else min(canvas.shape[0] - 4, y2 + 15)
        _text_with_background(canvas, label, (max(2, x1), text_y), color, scale=0.40)

    status = str(result.get("decision", {}).get("status", "UNKNOWN"))
    banner_color = _STATUS_COLORS.get(status, (80, 80, 80))
    cv2.rectangle(canvas, (8, 8), (168, 36), banner_color, cv2.FILLED)
    cv2.putText(canvas, f"STATUS: {status}", (15, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    quality = result.get("quality", {}).get("verdict")
    if quality:
        cv2.putText(
            canvas,
            f"quality: {quality}",
            (canvas.shape[1] - 150, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas

"""Visualize public-dataset YOLO test predictions (GT=green, prediction=red)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize public dataset GT vs YOLO predictions")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-images", type=int, default=6)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_path = Path(args.data).resolve()
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    names = {int(k): str(v) for k, v in (cfg.get("names") or {}).items()}
    split_value = cfg.get(args.split)
    if split_value is None:
        raise SystemExit(f"split {args.split} missing in data yaml")
    image_dir = Path(cfg["path"]) / split_value
    label_dir = Path(cfg["path"]) / str(split_value).replace("images", "labels")
    files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
    if not files:
        raise SystemExit(f"No images under {image_dir}")

    # Try one image per dominant/first label class, then fill from the start.
    selected: list[Path] = []
    seen_classes: set[int] = set()
    for file in files:
        lab = label_dir / f"{file.stem}.txt"
        cls_id = -1
        if lab.is_file():
            for line in lab.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        cls_id = int(float(line.split()[0]))
                    except Exception:
                        cls_id = -1
                    break
        if cls_id not in seen_classes:
            seen_classes.add(cls_id)
            selected.append(file)
        if len(selected) >= args.max_images:
            break
    for file in files:
        if file not in selected:
            selected.append(file)
        if len(selected) >= args.max_images:
            break

    model = YOLO(str(Path(args.weights).resolve()))
    tiles: list[np.ndarray] = []
    tile_w, tile_h = 480, 300
    for index, file in enumerate(selected, start=1):
        image = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        # Ground truth: thin green boxes.
        lab = label_dir / f"{file.stem}.txt"
        if lab.is_file():
            for line in lab.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 60), 1)
                cv2.putText(image, f"GT {names.get(cid, cid)}", (max(2, x1), max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 220, 60), 1, cv2.LINE_AA)
        # Predictions: red boxes.
        result = model.predict(source=image, conf=float(args.conf), imgsz=int(args.imgsz), device=str(args.device), verbose=False)[0]
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cid in zip(xyxy, confs, classes):
                cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (40, 40, 255), 2)
                cv2.putText(image, f"{names.get(cid, cid)} {conf:.2f}", (int(x1), max(28, int(y1) + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 255), 1, cv2.LINE_AA)
        tile = _fit(image, tile_w, tile_h)
        cv2.rectangle(tile, (0, 0), (tile_w, 24), (0, 0, 0), cv2.FILLED)
        cv2.putText(tile, f"{index}. {file.name}", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        raise SystemExit("No predictions to display")
    while len(tiles) % 3 != 0:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Wrote {out}; images={len(selected)}; GT=green thin, prediction=red thick")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

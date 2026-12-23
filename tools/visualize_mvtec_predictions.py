"""Visualize real MVTec four-category test predictions: GT=green thin, prediction=red thick."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["metal_nut", "pill", "leather", "wood"]
NAMES = {0: "metal_nut", 1: "pill", 2: "leather", 3: "wood"}


def _fit_tile(image: np.ndarray, size: int = 512) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize MVTec test segmentation predictions")
    parser.add_argument("--weights", default=str(ROOT / "runs" / "segment" / "mvtec_seg_640" / "weights" / "best.pt"))
    parser.add_argument("--data", default=str(ROOT / "data" / "datasets" / "industrial" / "mvtec_seg_yolo" / "data.yaml"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "public" / "mvtec_test_predictions.jpg"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_path = Path(args.data).resolve()
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    base = Path(cfg["path"])
    img_dir = base / cfg["test"]
    lab_dir = base / str(cfg["test"]).replace("images", "labels")
    model = YOLO(str(Path(args.weights).resolve()))

    tiles = []
    for cat in CATEGORIES:
        chosen = None
        for img_path in sorted(img_dir.glob(f"{cat}__*.png")):
            lab_path = lab_dir / f"{img_path.stem}.txt"
            if lab_path.is_file() and lab_path.read_text(encoding="utf-8").strip():
                chosen = img_path
                break
        if chosen is None:
            continue
        image = cv2.imread(str(chosen), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        result = model.predict(source=image, imgsz=int(args.imgsz), conf=float(args.conf), device=str(args.device), verbose=False, retina_masks=True)[0]

        # ground truth polygons (green thin)
        for line in (lab_dir / f"{chosen.stem}.txt").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 7:
                continue
            coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= w
            coords[:, 1] *= h
            cv2.polylines(image, [np.round(coords).astype(np.int32).reshape(-1, 1, 2)], True, (50, 230, 70), 2, cv2.LINE_AA)
        # prediction polygons (red thick + translucent fill)
        overlay = image.copy()
        pred_count = 0
        boxes = getattr(result, "boxes", None)
        masks = getattr(result, "masks", None)
        if boxes is not None and masks is not None and len(boxes):
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            confs = boxes.conf.detach().cpu().numpy()
            for polygon, cid, conf in zip(masks.xy, classes, confs):
                pred_count += 1
                pts = np.round(np.asarray(polygon)).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(overlay, [pts], (40, 40, 255))
                cv2.polylines(image, [pts], True, (40, 40, 255), 2, cv2.LINE_AA)
                if len(pts):
                    cv2.putText(image, f"{NAMES.get(int(cid), cid)} {float(conf):.2f}", (int(pts[:, 0, 0].min()), max(20, int(pts[:, 0, 1].min()) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 255), 2, cv2.LINE_AA)
        image = cv2.addWeighted(overlay, 0.22, image, 0.78, 0.0)
        tile = _fit_tile(image)
        cv2.rectangle(tile, (0, 0), (512, 30), (0, 0, 0), cv2.FILLED)
        cv2.putText(tile, f"{cat} | {chosen.name} | preds={pred_count} (GT green, pred red)", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
        print(cat, chosen.name, "preds", pred_count)
    if len(tiles) == 4:
        grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
    else:
        grid = np.hstack(tiles)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

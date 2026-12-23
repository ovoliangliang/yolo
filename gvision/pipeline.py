"""YOLO detection + instance segmentation + geometry orchestration.

``ultralytics`` is imported lazily inside ``GvisionPipeline.__init__`` so that the
classical modules and unit tests can be used without loading a model.  No weights
exist at the skeleton stage; model paths must point to real ``.pt`` files once the
training phase has produced them.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .geometry import measure_from_contour, prepare_mask
from .preprocess import apply_preprocess
from .quality import evaluate_quality


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _box_arrays(result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32).reshape(-1, 4)
    conf = boxes.conf.detach().cpu().numpy().astype(np.float32).reshape(-1)
    cls = boxes.cls.detach().cpu().numpy().astype(np.int64).reshape(-1)
    return xyxy, conf, cls


class GvisionPipeline:
    """Two-model inference pipeline with a JSON-friendly result.

    - segmentation model: YOLO*-seg on the target class (e.g. ``target``)
    - detection model: YOLO* on defect classes (e.g. scratch/stain/pit)
    - geometry: largest component mask -> min-area rectangle -> mm via ``mm_per_px``
    - decision: any defect -> NG (if reject_on_any_defect); objects and no defects -> OK;
      nothing detected -> NO_TARGET.
    """

    _CONFIG_KEYS = (
        "det_weights",
        "seg_weights",
        "device",
        "imgsz",
        "det_conf",
        "seg_conf",
        "det_iou",
        "seg_iou",
        "mm_per_px",
        "max_det",
        "preprocess",
        "reject_on_any_defect",
        "mask_close_kernel",
        "min_mask_area",
    )

    def __init__(
        self,
        det_weights: str | Path | None = None,
        seg_weights: str | Path | None = None,
        device: str | int | None = "0",
        imgsz: int = 448,
        det_conf: float = 0.25,
        seg_conf: float = 0.25,
        det_iou: float = 0.5,
        seg_iou: float = 0.5,
        mm_per_px: float = 0.1,
        max_det: int = 100,
        preprocess: list[dict[str, Any]] | None = None,
        reject_on_any_defect: bool = True,
        mask_close_kernel: int = 3,
        min_mask_area: float = 16.0,
    ) -> None:
        if det_weights is None and seg_weights is None:
            raise ValueError("At least one of det_weights / seg_weights must be provided")
        if mm_per_px <= 0:
            raise ValueError("mm_per_px must be > 0")

        # Lazy import: traditional utilities and unit tests should not need torch.
        from ultralytics import YOLO

        self.det_weights = str(det_weights) if det_weights is not None else None
        self.seg_weights = str(seg_weights) if seg_weights is not None else None
        self.device = None if device is None else str(device)
        self.imgsz = int(imgsz)
        self.det_conf = float(det_conf)
        self.seg_conf = float(seg_conf)
        self.det_iou = float(det_iou)
        self.seg_iou = float(seg_iou)
        self.mm_per_px = float(mm_per_px)
        self.max_det = int(max_det)
        self.preprocess = list(preprocess) if preprocess else []
        self.reject_on_any_defect = bool(reject_on_any_defect)
        self.mask_close_kernel = int(mask_close_kernel)
        self.min_mask_area = float(min_mask_area)

        self.det_model = None
        self.seg_model = None
        if self.det_weights is not None:
            if not Path(self.det_weights).is_file():
                raise FileNotFoundError(f"Detection weights not found: {self.det_weights}")
            self.det_model = YOLO(self.det_weights)
        if self.seg_weights is not None:
            if not Path(self.seg_weights).is_file():
                raise FileNotFoundError(f"Segmentation weights not found: {self.seg_weights}")
            self.seg_model = YOLO(self.seg_weights)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        det_weights: str | Path | None = None,
        seg_weights: str | Path | None = None,
        device: str | int | None = None,
        imgsz: int | None = None,
    ) -> "GvisionPipeline":
        """Build a pipeline from ``configs/gvision.yaml`` with optional CLI overrides."""
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        kwargs: dict[str, Any] = {}
        for key in cls._CONFIG_KEYS:
            if key in cfg:
                kwargs[key] = cfg[key]
        decision = cfg.get("decision") or {}
        if isinstance(decision, dict) and "reject_on_any_defect" in decision and "reject_on_any_defect" not in kwargs:
            kwargs["reject_on_any_defect"] = decision["reject_on_any_defect"]
        if det_weights is not None:
            kwargs["det_weights"] = det_weights
        if seg_weights is not None:
            kwargs["seg_weights"] = seg_weights
        if device is not None:
            kwargs["device"] = device
        if imgsz is not None:
            kwargs["imgsz"] = imgsz
        return cls(**kwargs)

    def _predict(self, model: Any, image: np.ndarray, conf: float, iou: float, retina_masks: bool = False) -> Any:
        kwargs: dict[str, Any] = {
            "source": image,
            "conf": float(conf),
            "iou": float(iou),
            "imgsz": int(self.imgsz),
            "max_det": int(self.max_det),
            "verbose": False,
        }
        if self.device not in (None, ""):
            kwargs["device"] = self.device
        if retina_masks:
            kwargs["retina_masks"] = True
        results = model.predict(**kwargs)
        if not results:
            raise RuntimeError("Ultralytics returned no results")
        return results[0]

    def predict(self, image: np.ndarray) -> dict[str, Any]:
        """Run the configured models on one BGR uint8 image."""
        arr = np.ascontiguousarray(image)
        if arr.dtype != np.uint8 or arr.ndim not in (2, 3) or arr.size == 0:
            raise ValueError(f"Expected non-empty uint8 grayscale/BGR image, got dtype={arr.dtype}, shape={arr.shape}")
        height, width = arr.shape[:2]
        t_start = time.perf_counter()

        quality = evaluate_quality(arr)
        processed = apply_preprocess(arr, self.preprocess)
        t_preprocess = time.perf_counter()

        objects: list[dict[str, Any]] = []
        defects: list[dict[str, Any]] = []
        masks_clean: list[np.ndarray] = []
        warnings: list[str] = []
        seg_ms = 0.0
        det_ms = 0.0

        if self.seg_model is not None:
            t = time.perf_counter()
            seg_result = self._predict(self.seg_model, processed, self.seg_conf, self.seg_iou, retina_masks=True)
            seg_ms = (time.perf_counter() - t) * 1000.0
            xyxy, conf, cls = _box_arrays(seg_result)
            names = getattr(seg_result, "names", {}) or getattr(self.seg_model, "names", {})
            masks_obj = getattr(seg_result, "masks", None)
            masks_data = masks_obj.data if masks_obj is not None else None
            if masks_data is not None:
                masks_np = masks_data.detach().cpu().numpy()
                for i in range(len(cls)):
                    if i >= len(masks_np):
                        warnings.append(f"segmentation result {i} has no mask; skipped")
                        continue
                    mask = np.asarray(masks_np[i], dtype=np.float32)
                    if mask.shape != (height, width):
                        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
                    try:
                        clean, contour = prepare_mask(
                            mask,
                            close_kernel=self.mask_close_kernel,
                            min_area=self.min_mask_area,
                        )
                        measurement = measure_from_contour(contour, mm_per_px=self.mm_per_px)
                    except ValueError as exc:
                        warnings.append(f"segmentation result {i} skipped: {exc}")
                        continue
                    objects.append(
                        {
                            "id": len(objects),
                            "class_id": int(cls[i]),
                            "class_name": _class_name(names, int(cls[i])),
                            "confidence": float(conf[i]),
                            "bbox_xyxy": [float(v) for v in xyxy[i]],
                            **measurement.to_dict(),
                        }
                    )
                    masks_clean.append(clean)

        if self.det_model is not None:
            t = time.perf_counter()
            det_result = self._predict(self.det_model, processed, self.det_conf, self.det_iou)
            det_ms = (time.perf_counter() - t) * 1000.0
            xyxy, conf, cls = _box_arrays(det_result)
            names = getattr(det_result, "names", {}) or getattr(self.det_model, "names", {})
            for i in range(len(cls)):
                x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                center = [(x1 + x2) / 2.0, (y1 + y2) / 2.0]
                object_index = None
                px, py = int(round(center[0])), int(round(center[1]))
                if 0 <= px < width and 0 <= py < height:
                    for idx, mask in enumerate(masks_clean):
                        if mask[py, px] > 0:
                            object_index = idx
                            break
                defects.append(
                    {
                        "id": len(defects),
                        "class_id": int(cls[i]),
                        "class_name": _class_name(names, int(cls[i])),
                        "confidence": float(conf[i]),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "center_px": center,
                        "object_index": object_index,
                    }
                )

        t_post = time.perf_counter()

        if defects:
            status = "NG" if self.reject_on_any_defect else "REVIEW"
            reasons = [f"{len(defects)} defect(s) detected"]
        elif objects:
            status = "OK"
            reasons = []
        else:
            status = "NO_TARGET"
            reasons = ["no target segmented and no defect detected"]
        if quality.get("verdict") == "review":
            reasons.append("image quality flagged for review: " + str(quality.get("reasons", "")))

        latency = {
            "preprocess_ms": round((t_preprocess - t_start) * 1000.0, 3),
            "seg_inference_ms": round(seg_ms, 3),
            "det_inference_ms": round(det_ms, 3),
            # t_preprocess -> t_post also contains the two model calls; subtract them
            # so postprocess_ms covers mask geometry, decision rules and bookkeeping.
            "postprocess_ms": round(max(0.0, (t_post - t_preprocess) * 1000.0 - seg_ms - det_ms), 3),
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        }
        return {
            "decision": {
                "status": status,
                "reasons": reasons,
                "object_count": len(objects),
                "defect_count": len(defects),
                "reject_on_any_defect": self.reject_on_any_defect,
            },
            "image": {"width": int(width), "height": int(height), "mm_per_px": self.mm_per_px},
            "quality": quality,
            "objects": objects,
            "defects": defects,
            "latency_ms": latency,
            "config": {
                "det_weights": self.det_weights,
                "seg_weights": self.seg_weights,
                "imgsz": self.imgsz,
                "det_conf": self.det_conf,
                "seg_conf": self.seg_conf,
                "device": self.device,
                "preprocess": self.preprocess,
            },
            "warnings": warnings,
        }

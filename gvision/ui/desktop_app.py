"""GVision Desktop — the native Tkinter desktop workbench for trained GVision models.

Run:
    python app.py
or double-click start_gvision.bat in the project root.

Modes:
    composite  - synthetic-domain YOLO detection + target segmentation + mm measurement
    neu_det    - NEU-DET steel surface defect detection (6 classes)
    gc10_det   - GC10-DET steel surface defect detection (10 classes)
    mvtec_seg  - MVTec AD metal_nut/pill/leather/wood real defect segmentation

The UI runs inference in a background thread, caches loaded models, supports
opening/saving JPG/PNG/BMP images, and can be smoke-tested with --self-test.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk
from PIL import Image as PILImage
from PIL import ImageTk

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.pipeline import GvisionPipeline  # noqa: E402
from gvision.router import SceneRouter  # noqa: E402
from gvision.services.data_export import export_bad_cases  # noqa: E402
from gvision.services.db_manager import REVIEW_LABELS_ZH, default_db_path, list_cases, save_case, stats, update_review  # noqa: E402
from gvision.visualize import annotate_result  # noqa: E402

APP_NAME = "GVision Desktop"
APP_VERSION = "v2.0"

# ---------------------------------------------------------------------------
# Palette / modes
# ---------------------------------------------------------------------------
BG = "#0b1220"
PANEL = "#111b2e"
CARD = "#16233a"
BORDER = "#263650"
TEXT = "#e5edf8"
MUTED = "#93a4be"
ACCENT = "#34d399"
ACCENT_DARK = "#052e1c"
BLUE = "#38bdf8"
RED = "#f87171"
AMBER = "#fbbf24"
VIOLET = "#c4b5fd"
COLORS = ["#f87171", "#fbbf24", "#34d399", "#60a5fa", "#c084fc", "#f472b6", "#22d3ee", "#fb923c", "#a3e635", "#94a3b8"]
CLASS_BGR = [(74, 74, 248), (36, 191, 251), (153, 211, 52), (250, 165, 96), (252, 132, 192), (182, 114, 244), (238, 211, 34), (60, 147, 251), (53, 230, 163), (248, 148, 148)]

MODES: dict[str, dict[str, Any]] = {
    "auto": {
        "label": "自动识别场景（推荐）",
        "short": "自动场景",
        "desc": "先用轻量域路由器判断图片属于哪个领域（合成/NEU/GC10/MVTec/Kvasir），再加载对应权重；低置信度会提示手动选择。统一的是入口和流程，不是合并各领域模型。",
        "weights": "models/scene_router.pt → 对应场景权重",
    },
    "composite": {
        "label": "综合演示 · 合成域（检测 + 分割 + 尺寸）",
        "short": "综合演示",
        "desc": "合成零件：YOLO 检测 scratch/stain/pit，YOLO-seg 分割 target，输出 OK/NG、目标尺寸(mm)与抓取定位信息。mm 为演示标定 0.1mm/px。",
        "weights": "models/det_best.pt + models/seg_best.pt",
    },
    "realistic": {
        "label": "真实环境模拟 · 难条件（检测 + 分割 + 尺寸）",
        "short": "真实环境模拟",
        "desc": "对合成场景加入偏色、不均光、眩光、阴影、运动模糊、噪声、压缩和灰尘/纤维后微调：480 张训练图；模拟测试更接近真实相机难条件（仍是合成零件，不是实拍）。",
        "weights": "models/sim_det_best.pt + models/sim_seg_best.pt",
    },
    "neu_det": {
        "label": "NEU-DET · 钢材表面缺陷检测（6 类）",
        "short": "NEU-DET 检测",
        "desc": "公开热轧钢带数据训练：crazing / inclusion / patches / pitted_surface / rolled-in_scale / scratches。仅检测框，无分割。",
        "weights": "models/neu_det_best.pt",
    },
    "gc10_det": {
        "label": "GC10-DET · 钢材表面缺陷检测（10 类）",
        "short": "GC10-DET 检测",
        "desc": "公开 GC10-DET 10 类缺陷检测：冲孔/焊缝/月牙弯/水斑/油斑/丝斑/夹杂/压痕/折痕/腰折。仅检测框，较难数据。",
        "weights": "models/gc10_det_best.pt",
    },
    "mvtec_seg": {
        "label": "MVTec AD · 真实缺陷分割（4 类）",
        "short": "MVTec 分割",
        "desc": "metal_nut / pill / leather / wood 四类真实缺陷区域掩码分割；类别名表示对象类别，掩码是缺陷区域。验证集 Mask mAP50 0.800 / 50-95 0.482。",
        "weights": "models/mvtec_seg_best.pt",
    },
    "medical_seg": {
        "label": "医学科研 · Kvasir-SEG 息肉分割（非诊断）",
        "short": "医学科研分割",
        "desc": "Kvasir-SEG 结肠镜图像息肉区域分割科研演示（YOLO11n-seg，公开研究数据）。仅用于算法学习/教育，不是医疗器械或诊断结论，不能用于临床决策。测试集 Mask mAP50 0.929 / mAP50-95 0.777，Dice 均值 0.892。",
        "weights": "models/kvasir_seg_best.pt",
    },
}
MODE_BY_LABEL = {spec["label"]: key for key, spec in MODES.items()}


def _device() -> str:
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def read_image(path: str | Path) -> np.ndarray:
    """Read a BGR uint8 image, including paths with Chinese characters on Windows."""
    p = Path(path)
    image = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if image is None:
        try:
            image = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            image = None
    if image is None:
        raise ValueError(f"无法读取图片：{p}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Write JPG/PNG/BMP, supporting Chinese paths on Windows."""
    p = Path(path)
    suffix = p.suffix.lower() or ".jpg"
    ext = ".jpg" if suffix not in (".jpg", ".jpeg", ".png", ".bmp") else suffix
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"无法编码图片：{p}")
    encoded.tofile(str(p))


AUTO_SAMPLE_RELATIVE = [
    "data/datasets/synthetic/gvision_synth/det/images/test/gv_test_0004.jpg",
    "data/datasets/synthetic/sim_realistic/det/images/test/gv_test_0004__hard_mix.jpg",
    "data/datasets/industrial/neu_det_yolo/images/test/patches_103.jpg",
    "data/datasets/industrial/gc10_det_yolo/images/test/img_01_3402617700_00001.jpg",
    "data/datasets/industrial/mvtec_seg_yolo/images/test/wood__color__003.png",
    "data/datasets/medical/kvasir_seg_yolo/images/test/cju7ajnbo1gvm098749rdouk0.jpg",
]


def auto_samples() -> list[Path]:
    return [ROOT / rel for rel in AUTO_SAMPLE_RELATIVE if (ROOT / rel).is_file()]


def sample_for_mode(mode: str) -> Path | None:
    if mode == "auto":
        samples = auto_samples()
        return samples[0] if samples else None
    candidates = {
        "composite": ROOT / "data/datasets/synthetic/gvision_synth/det/images/test/gv_test_0004.jpg",
        "realistic": ROOT / "data/datasets/synthetic/sim_realistic/det/images/test/gv_test_0004__hard_mix.jpg",
        "neu_det": ROOT / "data/datasets/industrial/neu_det_yolo/images/test",
        "gc10_det": ROOT / "data/datasets/industrial/gc10_det_yolo/images/test",
        "mvtec_seg": ROOT / "data/datasets/industrial/mvtec_seg_yolo/images/test",
        "medical_seg": ROOT / "data/datasets/medical/kvasir_seg_yolo/images/test",
    }
    p = candidates[mode]
    if p.is_file():
        return p
    if p.is_dir():
        files = sorted(p.glob("*.jpg")) + sorted(p.glob("*.png"))
        if mode == "neu_det":
            preferred = p / "patches_103.jpg"  # has a clear patches detection with the demo model
            if preferred.is_file():
                return preferred
        if mode == "mvtec_seg":
            wood = sorted(p.glob("wood__*.png"))
            if wood:
                return wood[0]
        if mode == "medical_seg":
            preferred = p / "cju7ajnbo1gvm098749rdouk0.jpg"  # clear polyp test example (Dice ~0.99 with demo model)
            if preferred.is_file():
                return preferred
        return files[0] if files else None
    return None


def _names_of(result: Any) -> dict[int, str]:
    names = getattr(result, "names", {}) or {}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def _extract_detections(result: Any, include_mask_area: bool = False) -> list[dict[str, Any]]:
    names = _names_of(result)
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy().astype(float)
    conf = boxes.conf.detach().cpu().numpy().astype(float)
    cls = boxes.cls.detach().cpu().numpy().astype(int)
    masks = getattr(result, "masks", None) if include_mask_area else None
    polygons = []
    if masks is not None:
        try:
            polygons = list(masks.xy)
        except Exception:
            polygons = []
    out: list[dict[str, Any]] = []
    for i in range(len(cls)):
        item: dict[str, Any] = {
            "class_id": int(cls[i]),
            "class_name": names.get(int(cls[i]), str(int(cls[i]))),
            "confidence": float(conf[i]),
            "bbox_xyxy": [round(float(v), 2) for v in xyxy[i]],
        }
        if masks is not None and i < len(polygons):
            pts = np.asarray(polygons[i], dtype=np.float32).reshape(-1, 2)
            area = abs(float(cv2.contourArea(pts))) if len(pts) >= 3 else 0.0
            item["mask_area_px"] = round(area, 1)
        out.append(item)
    return out


def _label_box(canvas: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float = 0.48) -> None:
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(2, min(x, max(2, canvas.shape[1] - tw - 8)))
    y = max(th + 5, min(y, canvas.shape[0] - 4))
    cv2.rectangle(canvas, (x - 3, y - th - 4), (x + tw + 3, y + baseline + 2), color, cv2.FILLED)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_detection_result(image: np.ndarray, detections: list[dict[str, Any]], caption: str = "") -> np.ndarray:
    canvas = image.copy()
    for det in sorted(detections, key=lambda d: d["confidence"]):
        cid = int(det.get("class_id", 0))
        color = CLASS_BGR[cid % len(CLASS_BGR)]
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        _label_box(canvas, f"{det['class_name']} {det['confidence']:.2f}", x1, y1 - 5, color, scale=0.46)
    if caption:
        _label_box(canvas, caption, 10, 26, (22, 101, 52), scale=0.55)
    return canvas


def draw_segmentation_result(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw MVTec-style defect masks directly from result.masks.xy (see parse in run_inference)."""
    # This function is not used directly for masks; run_inference calls draw_mvtec_predictions.
    return draw_detection_result(image, detections)


def draw_mvtec_predictions(image: np.ndarray, result: Any, caption: str = "") -> tuple[np.ndarray, list[dict[str, Any]]]:
    names = _names_of(result)
    boxes = getattr(result, "boxes", None)
    masks = getattr(result, "masks", None)
    detections: list[dict[str, Any]] = []
    overlay = image.copy()
    canvas = image.copy()
    if boxes is None or masks is None or len(boxes) == 0:
        if caption:
            _label_box(canvas, caption, 10, 26, (22, 101, 52), scale=0.55)
        return canvas, detections
    xyxy = boxes.xyxy.detach().cpu().numpy().astype(float)
    conf = boxes.conf.detach().cpu().numpy().astype(float)
    cls = boxes.cls.detach().cpu().numpy().astype(int)
    polygons = []
    try:
        polygons = list(masks.xy)
    except Exception:
        polygons = []
    for i in range(len(cls)):
        color = CLASS_BGR[int(cls[i]) % len(CLASS_BGR)]
        polygon = np.asarray(polygons[i], dtype=np.float32).reshape(-1, 2) if i < len(polygons) else np.zeros((0, 2), np.float32)
        area = abs(float(cv2.contourArea(polygon))) if len(polygon) >= 3 else 0.0
        detections.append(
            {
                "class_id": int(cls[i]),
                "class_name": names.get(int(cls[i]), str(int(cls[i]))),
                "confidence": float(conf[i]),
                "bbox_xyxy": [round(float(v), 2) for v in xyxy[i]],
                "mask_area_px": round(area, 1),
            }
        )
        if len(polygon) >= 3:
            pts = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], color)
    canvas = cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0.0)
    for i, det in enumerate(detections):
        color = CLASS_BGR[int(det["class_id"]) % len(CLASS_BGR)]
        polygon = np.asarray(polygons[i], dtype=np.float32).reshape(-1, 2) if i < len(polygons) else np.zeros((0, 2), np.float32)
        if len(polygon) >= 3:
            cv2.polylines(canvas, [np.round(polygon).astype(np.int32).reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
        x1, y1, _, _ = [int(round(v)) for v in det["bbox_xyxy"]]
        _label_box(canvas, f"{det['class_name']} {det['confidence']:.2f}", x1, y1 - 5, color, scale=0.46)
    if caption:
        _label_box(canvas, caption, 10, 26, (22, 101, 52), scale=0.55)
    return canvas, detections


# ---------------------------------------------------------------------------
# Inference (shared by UI and --self-test; models are cached per process)
# ---------------------------------------------------------------------------
CACHES: dict[str, Any] = {"models": {}, "pipelines": {}, "router": None}


def run_inference(mode: str, image_bgr: np.ndarray, image_name: str) -> tuple[np.ndarray, dict[str, Any]]:
    from ultralytics import YOLO

    device = _device()
    h, w = image_bgr.shape[:2]
    base = {"mode": mode, "mode_label": MODES[mode]["label"], "image_name": image_name, "image_size": [w, h], "device": device}

    if mode == "auto":
        router = CACHES.get("router")
        if router is None:
            router_path = ROOT / "models" / "scene_router.pt"
            if not router_path.is_file():
                raise FileNotFoundError(f"场景路由器不存在：{router_path}")
            router = SceneRouter.load(router_path, device=("cuda" if device != "cpu" else "cpu"))
            CACHES["router"] = router
        route = router.predict(image_bgr)
        if not route["confident"]:
            cand = MODES[route["mode"]]["short"]
            raise RuntimeError(
                f"自动场景识别置信度不足（最高 {route['confidence']:.3f} < 阈值 {route['threshold']:.2f}，候选：{cand}）。请在上方手动选择场景方案。"
            )
        annotated, result = run_inference(route["mode"], image_bgr, image_name)
        result["auto_route"] = route
        result["resolved_mode"] = route["mode"]
        result["mode"] = "auto"
        result["mode_label"] = MODES["auto"]["label"]
        return annotated, result

    if mode in ("composite", "realistic"):
        pipes = CACHES.setdefault("pipelines", {})
        if pipes.get(mode) is None:
            det_name = "det_best.pt" if mode == "composite" else "sim_det_best.pt"
            seg_name = "seg_best.pt" if mode == "composite" else "sim_seg_best.pt"
            pipes[mode] = GvisionPipeline.from_config(
                ROOT / "configs" / "gvision.yaml",
                det_weights=str(ROOT / "models" / det_name),
                seg_weights=str(ROOT / "models" / seg_name),
                device=device,
                imgsz=448,
            )
        pipe: GvisionPipeline = pipes[mode]
        result = pipe.predict(image_bgr)
        annotated = annotate_result(image_bgr, result)
        result.update(base)
        result["status"] = result["decision"]["status"]
        result["latency_ms_value"] = float(result["latency_ms"]["total_ms"])
        return annotated, result

    if mode in ("neu_det", "gc10_det"):
        weights = ROOT / "models" / ("neu_det_best.pt" if mode == "neu_det" else "gc10_det_best.pt")
        imgsz = 448 if mode == "neu_det" else 640
        if not weights.is_file():
            raise FileNotFoundError(f"模型文件不存在：{weights}")
        model = CACHES["models"].get(mode)
        if model is None:
            model = YOLO(str(weights))
            CACHES["models"][mode] = model
        t0 = time.perf_counter()
        pred = model.predict(source=image_bgr, imgsz=imgsz, conf=0.25, iou=0.7, device=device, verbose=False, max_det=300)[0]
        elapsed = (time.perf_counter() - t0) * 1000.0
        detections = _extract_detections(pred)
        caption = f"{'NEU-DET' if mode == 'neu_det' else 'GC10-DET'} | {len(detections)} defect(s)"
        annotated = draw_detection_result(image_bgr, detections, caption)
        result = {
            **base,
            "status": "DEFECT" if detections else "CLEAR",
            "count": len(detections),
            "detections": detections,
            "latency_ms_value": round(elapsed, 3),
            "weights": str(weights.relative_to(ROOT)),
            "imgsz": imgsz,
        }
        return annotated, result

    if mode in ("mvtec_seg", "medical_seg"):
        if mode == "mvtec_seg":
            weights = ROOT / "models" / "mvtec_seg_best.pt"
            imgsz = 640
        else:
            weights = ROOT / "models" / "kvasir_seg_best.pt"
            imgsz = 512
        if not weights.is_file():
            raise FileNotFoundError(f"模型文件不存在：{weights}")
        model = CACHES["models"].get(mode)
        if model is None:
            model = YOLO(str(weights))
            CACHES["models"][mode] = model
        t0 = time.perf_counter()
        pred = model.predict(source=image_bgr, imgsz=imgsz, conf=0.25, iou=0.7, device=device, verbose=False, max_det=100, retina_masks=True)[0]
        elapsed = (time.perf_counter() - t0) * 1000.0
        caption = f"MVTec AD | {len(getattr(pred, 'boxes', []) or [])} defect(s)" if mode == "mvtec_seg" else f"Kvasir-SEG research only | {len(getattr(pred, 'boxes', []) or [])} region(s)"
        annotated, detections = draw_mvtec_predictions(image_bgr, pred, caption=caption)
        result = {
            **base,
            "status": "DEFECT" if detections else "CLEAR",
            "count": len(detections),
            "detections": detections,
            "latency_ms_value": round(elapsed, 3),
            "weights": str(weights.relative_to(ROOT)),
            "imgsz": imgsz,
        }
        if mode == "medical_seg":
            result["research_only_warning"] = "Kvasir-SEG polyp segmentation research/education demo only. NOT a diagnostic device or clinical advice."
        return annotated, result

    raise ValueError(f"Unknown mode: {mode}")


def describe_result(mode: str, result: dict[str, Any]) -> dict[str, Any]:
    """Produce UI-friendly status, cards and detail text from a result dict."""
    status = result.get("status", "")
    if mode in ("composite", "realistic"):
        dec = result.get("decision", {})
        n_obj = len(result.get("objects", []))
        n_def = len(result.get("defects", []))
        status_map = {
            "OK": ("ok", "OK · 未发现缺陷"),
            "NG": ("ng", "NG · 发现缺陷"),
            "NO_TARGET": ("warn", "未检测到目标"),
            "REVIEW": ("warn", "需要人工复核"),
        }
        kind, headline = status_map.get(status, ("warn", status or "未知状态"))
        reasons = "；".join(dec.get("reasons", [])) or "无缺陷命中"
        subtitle = f"目标 {n_obj} 个 · 缺陷 {n_def} 个 · {reasons}"
        quality = result.get("quality", {})
        metric3 = f"目标 {n_obj} · 缺陷 {n_def}"
        metric4 = f"{quality.get('verdict', '—')} · blur {quality.get('blur_var', 0):.0f}"
        detail = []
        detail.append("【综合判定】" + headline)
        detail.append("【原因】" + reasons)
        detail.append(f"【图像】{result['image_size'][0]}×{result['image_size'][1]} px · mm_per_px={result.get('image', {}).get('mm_per_px', '—')} · 质量={quality.get('verdict', '—')}")
        detail.append(f"【图像质量】blur_var={quality.get('blur_var', '—')}  mean={quality.get('mean', '—')}  contrast={quality.get('contrast', '—')}  entropy={quality.get('entropy', '—')}")
        detail.append(f"\n【目标实例 · {n_obj}】")
        if not result.get("objects"):
            detail.append("（未分割到目标）")
        for i, obj in enumerate(result.get("objects", [])):
            c = obj.get("center_px", [0, 0])
            detail.append(
                f"#{i + 1:02d} {obj.get('class_name', 'target')}  conf={obj.get('confidence', 0):.3f}  "
                f"中心=({c[0]:.1f}, {c[1]:.1f})px  尺寸 L={obj.get('long_side_mm', 0):.2f}mm × S={obj.get('short_side_mm', 0):.2f}mm  "
                f"角度={obj.get('angle_deg', 0):.1f}°  圆度={obj.get('circularity', 0):.3f}"
            )
        detail.append(f"\n【缺陷检测 · {n_def}】")
        if not result.get("defects"):
            detail.append("（未检出缺陷）")
        for i, det in enumerate(result.get("defects", [])):
            b = det.get("bbox_xyxy", [0, 0, 0, 0])
            idx = det.get("object_index")
            target = f"目标 #{idx + 1}" if isinstance(idx, int) else "未关联目标"
            detail.append(f"{i + 1:02d} {det.get('class_name', 'defect')}  conf={det.get('confidence', 0):.3f}  bbox=({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})  归属={target}")
        if result.get("warnings"):
            detail.append("\n【警告】" + "；".join(result["warnings"]))
        latency = result.get("latency_ms_value", result.get("latency_ms", {}).get("total_ms", 0))
        if mode == "realistic":
            detail.append("\n提示：这是“真实环境模拟”难条件合成图（光照/噪声/模糊/灰尘干扰），不是实拍；mm 来自演示标定 0.1 mm/px，不是真实计量级结果。")
        else:
            detail.append("\n提示：mm 数值来自合成演示标定（0.1 mm/px），不是真实计量级结果。")
        return {
            "kind": kind, "headline": headline, "subtitle": subtitle,
            "metrics": [("图像尺寸", f"{result['image_size'][0]}×{result['image_size'][1]}"), ("推理耗时", f"{latency:.1f} ms"), ("识别数量", metric3), ("图像质量", metric4)],
            "details": "\n".join(detail),
        }

    detections = result.get("detections", [])
    n = len(detections)
    avg = float(np.mean([d["confidence"] for d in detections])) if detections else 0.0
    mode_title = MODES[mode]["short"]
    if mode == "medical_seg":
        headline = f"分割出 {n} 个息肉候选区域（科研演示）" if n else "未分割出息肉候选区域（科研演示）"
        subtitle = "Kvasir-SEG 结肠镜图像分割 · 仅研究/教育演示，不是诊断，不能用于临床决策"
        detail = ["【医学科研分割 · 非诊断】" + headline]
        area_total = result["image_size"][0] * result["image_size"][1]
        if detections:
            detail.append(f"【预测区域 · {n}】")
            for i, det in enumerate(sorted(detections, key=lambda x: -x["confidence"])):
                b = det["bbox_xyxy"]
                area = det.get("mask_area_px", 0)
                detail.append(f"{i + 1:02d} {det['class_name']}  conf={det['confidence']:.3f}  掩码面积={area:.0f}px ({area / max(1, area_total) * 100:.2f}%)  bbox=({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})")
        else:
            detail.append("（模型在 conf=0.25 未分割出候选区域；这不代表没有病变，本工具不提供任何诊断结论。）")
        detail.append("\n【重要声明】\nKvasir-SEG 为公开研究数据集，仅限研究和教育用途；本模型为科研/教学演示，不是医疗器械，未经临床验证，不能用于疾病诊断、筛查或任何临床决策。图像仅在本机离线处理，本程序不上传数据。")
        detail.append("参考：测试集 Mask mAP@0.5 0.9288 / mAP@0.5:0.95 0.7774（Ultralytics）；conf=0.25 时 Dice 均值约 0.892。随机图像级划分，无法保证患者级隔离。")
        result_metrics = [("图像尺寸", f"{result['image_size'][0]}×{result['image_size'][1]}"), ("推理耗时", f"{result['latency_ms_value']:.1f} ms"), ("识别数量", f"候选区域 {n}"), ("平均置信度", f"{avg:.3f}" if n else "—")]
        return {"kind": "warn", "headline": headline, "subtitle": subtitle, "metrics": result_metrics, "details": "\n".join(detail)}
    if mode == "mvtec_seg":
        headline = f"检出 {n} 处缺陷区域" if n else "未检出缺陷区域"
        subtitle = "MVTec AD 四类真实缺陷区域分割 · 掩码表示缺陷区域（非抓取目标）"
        detail = ["【缺陷分割】" + headline]
        if detections:
            counts = Counter(d["class_name"] for d in detections)
            detail.append("【分类统计】" + "  ".join(f"{k}: {v}" for k, v in counts.items()))
            detail.append("\n【缺陷实例】")
            area_total = result["image_size"][0] * result["image_size"][1]
            for i, det in enumerate(sorted(detections, key=lambda x: -x["confidence"])):
                b = det["bbox_xyxy"]
                area = det.get("mask_area_px", 0)
                detail.append(f"{i + 1:02d} {det['class_name']}  conf={det['confidence']:.3f}  掩码面积={area:.0f}px ({area / max(1, area_total) * 100:.2f}%)  bbox=({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})")
        else:
            detail.append("（无预测框；若为正常样本则可能正确，异常样本请人工复核）")
        detail.append("\n提示：MVTec 模型输出的是缺陷区域掩码，不是布匹/布卷抓取目标分割。")
        result_metrics = [("图像尺寸", f"{result['image_size'][0]}×{result['image_size'][1]}"), ("推理耗时", f"{result['latency_ms_value']:.1f} ms"), ("识别数量", f"缺陷 {n}"), ("平均置信度", f"{avg:.3f}" if n else "—")]
    else:
        headline = f"检出 {n} 个缺陷" if n else "未检出缺陷"
        subtitle = f"{mode_title} · 仅缺陷检测框，无实例分割掩码"
        detail = ["【缺陷检测】" + headline]
        if n:
            counts = Counter(d["class_name"] for d in detections)
            detail.append("【分类统计】" + "  ".join(f"{k}: {v}" for k, v in counts.items()))
            detail.append("\n【检测框明细】")
            for i, det in enumerate(sorted(detections, key=lambda x: -x["confidence"])):
                b = det["bbox_xyxy"]
                detail.append(f"{i + 1:02d} {det['class_name']}  conf={det['confidence']:.3f}  bbox=({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})")
        else:
            detail.append("（该图为模型未检出缺陷；不能单凭此结论判定产品合格，应结合阈值和人工复核）")
        detail.append("\n提示：模型为公开数据训练的缺陷检测；换材质/新缺陷需要重新标注和训练。")
        result_metrics = [("图像尺寸", f"{result['image_size'][0]}×{result['image_size'][1]}"), ("推理耗时", f"{result['latency_ms_value']:.1f} ms"), ("识别数量", f"缺陷 {n}"), ("平均置信度", f"{avg:.3f}" if n else "—")]
    return {
        "kind": "ng" if n else "ok",
        "headline": headline,
        "subtitle": subtitle,
        "metrics": result_metrics,
        "details": "\n".join(detail),
        "image_size": result["image_size"],
        "latency_ms": result["latency_ms_value"],
        "count": n,
        "average_confidence": avg,
    }


# ---------------------------------------------------------------------------
# Tkinter UI
# ---------------------------------------------------------------------------
BUTTON_BASE = {"font": ("Microsoft YaHei UI", 10, "bold"), "relief": "flat", "bd": 0, "padx": 16, "pady": 8, "cursor": "hand2"}


class GVisionDesktopApp:
    def __init__(self, root: tk.Tk, initial_image: str | None = None, initial_mode: str = "auto") -> None:
        self.root = root
        self.root.title(f"GVision Desktop {APP_VERSION} · 通用工业视觉检测与定位平台")
        self.root.configure(bg=BG)
        self.font_family = self._pick_font()
        self.mode_var = tk.StringVar(value=MODES[initial_mode]["label"])
        self.result: dict[str, Any] | None = None
        self.annotated_bgr: np.ndarray | None = None
        self.image_bgr: np.ndarray | None = None
        self.image_path: Path | None = None
        self.busy = False
        self.job_id = 0
        self._auto_sample_index = 0
        self.queue: queue.Queue = queue.Queue()
        self._photo_ref = None
        self._preview_source = None
        self.buttons: list[tk.Button] = []
        self.save_btn: tk.Button | None = None
        self._configure_window()
        self._setup_style()
        self._build_menu()
        self._build_ui()
        self._bind_events()
        self._render_canvas()
        self.root.after(80, self._poll_queue)
        if initial_image:
            self.root.after(250, lambda: self.load_image(initial_image, auto_run=True))

    # ---------- setup helpers ----------
    def _pick_font(self) -> str:
        # tkfont.families needs a root window; this is called after Tk() exists.
        try:
            available = set(tkfont.families(self.root))
        except Exception:
            available = set()
        for family in ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Segoe UI", "Arial"):
            if family in available:
                return family
        return "TkDefaultFont"

    def _configure_window(self) -> None:
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w, h = min(1400, sw - 80), min(880, sh - 100)
        x, y = max(0, (sw - w) // 2), max(0, (sh - h) // 2)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(1020, 680)
        try:
            self.root.iconname("GVision Desktop")
        except Exception:
            pass

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "GV.TCombobox",
            fieldbackground=CARD,
            background=CARD,
            foreground=TEXT,
            arrowcolor=TEXT,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            padding=5,
        )
        style.map(
            "GV.TCombobox",
            fieldbackground=[("readonly", CARD), ("disabled", PANEL)],
            foreground=[("readonly", TEXT), ("disabled", MUTED)],
            selectbackground=[("readonly", CARD)],
            selectforeground=[("readonly", TEXT)],
        )
        self.root.option_add("*TCombobox*Listbox.background", CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", BLUE)
        self.root.option_add("*TCombobox*Listbox.selectForeground", BG)
        self.root.option_add("*TCombobox*Listbox.font", (self.font_family, 10))
        style.configure("GV.Vertical.TScrollbar", background=CARD, troughcolor=BG, bordercolor=BG, arrowcolor=TEXT)

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root, bg=PANEL, fg=TEXT, activebackground=BLUE, activeforeground=BG, tearoff=False)
        file_menu = tk.Menu(menu, bg=PANEL, fg=TEXT, activebackground=BLUE, activeforeground=BG, tearoff=False)
        file_menu.add_command(label="打开图片...    Ctrl+O", command=self.open_image_dialog)
        file_menu.add_command(label="载入当前模式示例    Ctrl+E", command=self.load_sample)
        file_menu.add_command(label="重新推理    F5", command=self.start_inference)
        file_menu.add_command(label="保存标注图 + JSON    Ctrl+S", command=self.save_result_dialog)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.on_close)
        menu.add_cascade(label="文件", menu=file_menu)
        review_menu = tk.Menu(menu, bg=PANEL, fg=TEXT, activebackground=BLUE, activeforeground=BG, tearoff=False)
        review_menu.add_command(label="记录与复核...", command=self.show_records_dialog)
        review_menu.add_command(label="导出 Bad Case...", command=self.export_bad_cases_dialog)
        menu.add_cascade(label="数据", menu=review_menu)
        help_menu = tk.Menu(menu, bg=PANEL, fg=TEXT, activebackground=BLUE, activeforeground=BG, tearoff=False)
        help_menu.add_command(label="使用说明", command=self.show_help)
        help_menu.add_command(label="关于 GVision", command=self.show_about)
        menu.add_cascade(label="帮助", menu=help_menu)
        self.root.configure(menu=menu)

    def _button(self, parent: tk.Widget, text: str, command, primary: bool = False, secondary: bool = False) -> tk.Button:
        bg = ACCENT if primary else (CARD if secondary else PANEL)
        fg = ACCENT_DARK if primary else TEXT
        active_bg = "#6ee7b7" if primary else CARD
        button = tk.Button(parent, text=text, command=command, bg=bg, fg=fg, activebackground=active_bg, activeforeground=fg, disabledforeground="#64748b", highlightthickness=0, **BUTTON_BASE)
        return button

    def _build_ui(self) -> None:
        # Header ------------------------------------------------------------
        header = tk.Frame(self.root, bg=BG, padx=24, pady=12)
        header.pack(fill="x", pady=(4, 0))
        brand = tk.Frame(header, bg=BG)
        brand.pack(side="left")
        logo = tk.Label(brand, text="GV", bg=ACCENT, fg=ACCENT_DARK, font=(self.font_family, 18, "bold"), padx=10, pady=4)
        logo.pack(side="left", padx=(0, 12))
        title_box = tk.Frame(brand, bg=BG)
        title_box.pack(side="left")
        tk.Label(title_box, text="GVision 通用工业视觉检测与定位平台", bg=BG, fg=TEXT, font=(self.font_family, 19, "bold")).pack(anchor="w")
        tk.Label(title_box, text=f"{APP_VERSION}  ·  YOLO 检测/分割  +  OpenCV 传统视觉  +  桌面端演示", bg=BG, fg=MUTED, font=(self.font_family, 9)).pack(anchor="w", pady=(3, 0))

        mode_box = tk.Frame(header, bg=BG)
        mode_box.pack(side="right", anchor="e")
        tk.Label(mode_box, text="场景方案（选择模型/领域）", bg=BG, fg=MUTED, font=(self.font_family, 9)).pack(anchor="e")
        self.mode_combo = ttk.Combobox(mode_box, textvariable=self.mode_var, values=list(MODE_BY_LABEL), state="readonly", style="GV.TCombobox", width=46, font=(self.font_family, 10))
        self.mode_combo.pack(anchor="e", pady=(3, 0))
        self.mode_desc = tk.Label(self.root, text=MODES[self.current_mode()]["desc"], bg=BG, fg=MUTED, font=(self.font_family, 9), anchor="w", justify="left")
        self.mode_desc.pack(fill="x", padx=24, pady=(0, 10))

        # Toolbar -----------------------------------------------------------
        toolbar = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
        toolbar.pack(fill="x", padx=24)
        open_btn = self._button(toolbar, "打开图片", self.open_image_dialog, primary=True)
        open_btn.pack(side="left", padx=(0, 8))
        sample_btn = self._button(toolbar, "载入示例", self.load_sample, secondary=True)
        sample_btn.pack(side="left", padx=(0, 8))
        rerun_btn = self._button(toolbar, "重新推理", self.start_inference, secondary=True)
        rerun_btn.pack(side="left", padx=(0, 8))
        self.save_btn = self._button(toolbar, "保存结果", self.save_result_dialog)
        self.save_btn.pack(side="left", padx=(0, 8))
        self.buttons = [open_btn, sample_btn, rerun_btn]
        self.save_btn.configure(state="disabled")
        tk.Label(toolbar, text=f"运行环境：{Path(sys.executable).parent.name} · CUDA 优先", bg=PANEL, fg=MUTED, font=(self.font_family, 9)).pack(side="right", padx=(8, 4))

        # Body --------------------------------------------------------------
        body = tk.Frame(self.root, bg=BG, padx=24, pady=14)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=64, uniform="cols")
        body.grid_columnconfigure(1, weight=36, uniform="cols")
        body.grid_rowconfigure(0, weight=1)

        left_card = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        image_header = tk.Frame(left_card, bg=PANEL)
        image_header.pack(fill="x", padx=16, pady=(12, 8))
        tk.Label(image_header, text="图像预览", bg=PANEL, fg=TEXT, font=(self.font_family, 12, "bold")).pack(side="left")
        self.file_label = tk.Label(image_header, text="尚未选择图片", bg=PANEL, fg=MUTED, font=(self.font_family, 9))
        self.file_label.pack(side="right")
        self.canvas = tk.Canvas(left_card, bg="#070d19", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(2, weight=1)

        # status card
        status_card = tk.Frame(right, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        status_card.grid(row=0, column=0, sticky="ew")
        self.status_dot = tk.Label(status_card, text="●", bg=CARD, fg=MUTED, font=(self.font_family, 24))
        self.status_dot.grid(row=0, column=0, rowspan=2, padx=(16, 8), pady=12, sticky="n")
        self.status_title = tk.Label(status_card, text="等待载入图片", bg=CARD, fg=TEXT, font=(self.font_family, 17, "bold"), anchor="w")
        self.status_title.grid(row=0, column=1, sticky="w", pady=(14, 2), padx=(0, 12))
        self.status_sub = tk.Label(status_card, text="点击“打开图片”或“载入示例”，也可以直接选择上方场景方案（按领域加载不同权重）。", bg=CARD, fg=MUTED, font=(self.font_family, 9), anchor="w", justify="left", wraplength=440)
        self.status_sub.grid(row=1, column=1, sticky="w", pady=(0, 14), padx=(0, 12))

        # metrics grid
        metrics = tk.Frame(right, bg=BG)
        metrics.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        metrics.grid_columnconfigure(0, weight=1)
        metrics.grid_columnconfigure(1, weight=1)
        self.metric_labels: list[tuple[tk.Label, tk.Label]] = []
        for index in range(4):
            tile = tk.Frame(metrics, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
            tile.grid(row=index // 2, column=index % 2, sticky="ew", padx=(0 if index % 2 == 0 else 10, 0), pady=(0, 10))
            name_label = tk.Label(tile, text=["图像尺寸", "推理耗时", "识别数量", "检测质量"][index], bg=PANEL, fg=MUTED, font=(self.font_family, 8), anchor="w")
            name_label.pack(fill="x", padx=12, pady=(9, 0))
            value_label = tk.Label(tile, text="—", bg=PANEL, fg=TEXT, font=(self.font_family, 11, "bold"), anchor="w")
            value_label.pack(fill="x", padx=12, pady=(1, 9))
            self.metric_labels.append((name_label, value_label))

        # details card
        detail_card = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        detail_card.grid(row=2, column=0, sticky="nsew")
        detail_card.grid_columnconfigure(0, weight=1)
        detail_card.grid_rowconfigure(1, weight=1)
        tk.Label(detail_card, text="识别详情", bg=PANEL, fg=TEXT, font=(self.font_family, 12, "bold")).grid(row=0, column=0, sticky="w", padx=16, pady=(12, 6))
        text_frame = tk.Frame(detail_card, bg=PANEL)
        text_frame.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        text_frame.grid_columnconfigure(0, weight=1)
        text_frame.grid_rowconfigure(0, weight=1)
        self.detail_text = tk.Text(text_frame, bg="#0b1426", fg=TEXT, insertbackground=TEXT, relief="flat", borderwidth=0, wrap="word", padx=13, pady=11, font=(self.font_family, 9), spacing1=2, spacing3=2, highlightthickness=0, height=10)
        self.detail_text.grid(row=0, column=0, sticky="nsew")
        scroll = tk.Scrollbar(text_frame, orient="vertical", command=self.detail_text.yview, bg=CARD, activebackground=BORDER, troughcolor="#0b1426", highlightthickness=0, bd=0, width=14, relief="flat")
        scroll.grid(row=0, column=1, sticky="ns")
        self.detail_text.configure(yscrollcommand=scroll.set)
        self._set_detail_text("这里会显示判定结果、目标尺寸、缺陷列表与置信度。\n\n使用步骤：\n1. 在上方选择场景方案（按领域选择预训练权重，不是给缺陷分类）；\n2. 点击“打开图片”选择图片，或点击“载入示例”；\n3. 等待推理完成后查看标注图与右侧详情；\n4. 可点击“保存结果”导出标注图 + JSON。\n\n注意：不同场景方案使用不同领域的模型，请按图片内容选择方案；统一的是流程和界面，权重按领域分开。")

        # Footer ------------------------------------------------------------
        footer = tk.Frame(self.root, bg=BG, padx=24, pady=4)
        # Reserve footer space before the expandable body so it is not clipped on small screens.
        footer.pack(side="bottom", fill="x", pady=(0, 10), before=body)
        self.footer_label = tk.Label(footer, text="就绪 · 请选择图片", bg=BG, fg=MUTED, font=(self.font_family, 9), anchor="w")
        self.footer_label.pack(side="left")
        self.model_label = tk.Label(footer, text="", bg=BG, fg=MUTED, font=(self.font_family, 9), anchor="e")
        self.model_label.pack(side="right")
        self._update_mode_labels()

    def _bind_events(self) -> None:
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_selected)
        self.canvas.bind("<Configure>", lambda _event: self.root.after_idle(self._render_canvas))
        self.root.bind("<Control-o>", lambda _event: self.open_image_dialog())
        self.root.bind("<Control-O>", lambda _event: self.open_image_dialog())
        self.root.bind("<Control-s>", lambda _event: self.save_result_dialog())
        self.root.bind("<F5>", lambda _event: self.start_inference())
        self.root.bind("<Control-e>", lambda _event: self.load_sample())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- state helpers ----------
    def current_mode(self) -> str:
        return MODE_BY_LABEL.get(self.mode_var.get(), "composite")

    def _update_mode_labels(self) -> None:
        mode = self.current_mode()
        self.mode_desc.configure(text=MODES[mode]["desc"])
        self.model_label.configure(text="模型：" + MODES[mode]["weights"])

    def _set_status(self, kind: str, headline: str, subtitle: str = "") -> None:
        colors = {"ok": ACCENT, "ng": RED, "warn": AMBER, "busy": BLUE, "idle": MUTED, "error": RED}
        self.status_dot.configure(fg=colors.get(kind, MUTED))
        self.status_title.configure(text=headline, fg=TEXT)
        self.status_sub.configure(text=subtitle)

    def _set_metric(self, index: int, title: str, value: str) -> None:
        name_label, value_label = self.metric_labels[index]
        name_label.configure(text=title)
        value_label.configure(text=value)

    def _reset_metrics(self) -> None:
        defaults = ["图像尺寸", "推理耗时", "识别数量", "检测质量"]
        for i, title in enumerate(defaults):
            self._set_metric(i, title, "—")

    def _set_detail_text(self, text: str) -> None:
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("1.0", text)
        self.detail_text.configure(state="disabled")

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        for button in self.buttons:
            button.configure(state=state)
        self.mode_combo.configure(state="disabled" if busy else "readonly")
        self.save_btn.configure(state="disabled" if (busy or self.result is None) else "normal")

    def _render_canvas(self) -> None:
        try:
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        except Exception:
            return
        if cw <= 1 or ch <= 1:
            return
        self.canvas.delete("all")
        source = self.annotated_bgr if self.annotated_bgr is not None else self.image_bgr
        if source is None:
            self.canvas.create_text(cw // 2, ch // 2 - 18, text="尚未选择图片", fill=TEXT, font=(self.font_family, 20, "bold"))
            self.canvas.create_text(cw // 2, ch // 2 + 22, text="点击“打开图片”或“载入示例”，也可以按 Ctrl+O", fill=MUTED, font=(self.font_family, 10))
            return
        h, w = source.shape[:2]
        scale = min((cw - 24) / w, (ch - 24) / h)
        scale = max(0.01, scale)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        resized = cv2.resize(source, (nw, nh), interpolation=interpolation)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._photo_ref = ImageTk.PhotoImage(PILImage.fromarray(rgb))
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo_ref, anchor="center")
        # thin border around image
        self.canvas.create_rectangle(cw // 2 - nw // 2, ch // 2 - nh // 2, cw // 2 + nw // 2, ch // 2 + nh // 2, outline=BORDER, width=1)

    # ---------- file actions ----------
    def open_image_dialog(self) -> None:
        if self.busy:
            return
        path = filedialog.askopenfilename(title="选择图片", filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")])
        if path:
            self.load_image(path, auto_run=True)

    def load_sample(self) -> None:
        if self.busy:
            return
        if self.current_mode() == "auto":
            samples = auto_samples()
            path = samples[self._auto_sample_index % len(samples)] if samples else None
            self._auto_sample_index += 1
        else:
            path = sample_for_mode(self.current_mode())
        if path is None:
            messagebox.showwarning("无示例", "当前场景方案没有找到示例图片。请检查 datasets 目录，或直接打开自己的图片。")
            return
        self.load_image(path, auto_run=True)

    def load_image(self, path: str | Path, auto_run: bool = True) -> None:
        if self.busy:
            return
        try:
            image = read_image(path)
        except Exception as exc:
            messagebox.showerror("无法打开图片", str(exc))
            return
        self.image_bgr = image
        self.image_path = Path(path).resolve()
        self.annotated_bgr = None
        self.result = None
        h, w = image.shape[:2]
        self.file_label.configure(text=f"{self.image_path.name}  ·  {w}×{h} px")
        self.footer_label.configure(text=f"已载入：{self.image_path.name}  ·  等待 {MODES[self.current_mode()]['short']} 推理")
        self._set_status("idle", "图片已载入", f"{self.image_path.name}  ·  准备推理…")
        self._reset_metrics()
        for i, (title, value) in enumerate([("图像尺寸", f"{w}×{h}"), ("推理耗时", "—"), ("识别数量", "—"), ("检测质量", "—")]):
            self._set_metric(i, title, value)
        self._set_detail_text("图片已载入，正在准备推理…")
        self.save_btn.configure(state="disabled")
        self._render_canvas()
        if auto_run:
            self.start_inference()

    def save_result_dialog(self) -> None:
        if self.result is None or self.annotated_bgr is None:
            return
        out_dir = ROOT / "reports" / "desktop"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = self.image_path.stem if self.image_path else "image"
        default_name = f"{stem}_{self.current_mode()}_annotated.jpg"
        save_path = filedialog.asksaveasfilename(title="保存标注图（同时写出同名 JSON）", initialdir=str(out_dir), initialfile=default_name, defaultextension=".jpg", filetypes=[("JPEG 图片", "*.jpg;*.jpeg"), ("PNG 图片", "*.png"), ("所有文件", "*.*")])
        if not save_path:
            return
        try:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            write_image(save_path, self.annotated_bgr)
            payload = {"saved_at": datetime.now().isoformat(timespec="seconds"), "saved_image": str(save_path), **self.result}
            json_path = save_path.with_suffix(".json")
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            # Persist the saved result into the local review ledger. This is
            # append-only; filename-level images/JSON are still the primary
            # deliverable and the ledger is the path to future human review.
            effective_mode = self.result.get("resolved_mode", self.current_mode())
            try:
                info = describe_result(effective_mode, self.result)
                case_id = save_case(
                    image_path=self.image_path,
                    image_name=self.result.get("image_name", "image"),
                    requested_mode=self.result.get("mode", self.current_mode()),
                    resolved_mode=effective_mode,
                    status=self.result.get("status", ""),
                    headline=info.get("headline", ""),
                    average_confidence=info.get("average_confidence"),
                    detection_count=int(info.get("count", 0) or 0),
                    result=payload,
                    annotated_path=save_path,
                    saved_json_path=json_path,
                )
                db_note = f"\n记录库：#{case_id}（{default_db_path().name}）"
            except Exception as db_exc:  # saving the files must still succeed
                db_note = f"\n记录库写入失败：{type(db_exc).__name__}: {db_exc}"
            self.footer_label.configure(text=f"已保存标注图与 JSON：{save_path.name} / {json_path.name}{db_note}")
            messagebox.showinfo("保存成功", f"标注图：{save_path}\n结果 JSON：{json_path}{db_note}")
        except Exception as exc:
            messagebox.showerror("保存失败", f"{type(exc).__name__}: {exc}")

    # ---------- inference ----------
    def start_inference(self) -> None:
        if self.busy:
            return
        if self.image_bgr is None:
            messagebox.showinfo("请先载入图片", "请点击“打开图片”，或点击“载入示例”。")
            return
        self.job_id += 1
        job_id = self.job_id
        mode = self.current_mode()
        image = self.image_bgr.copy()
        image_name = self.image_path.name if self.image_path else "image"
        self._set_busy(True)
        self.save_btn.configure(state="disabled")
        self._set_status("busy", "正在推理…", f"{MODES[mode]['short']} · 首次载入模型可能需要几秒（CUDA 优先）")
        self.footer_label.configure(text=f"推理中：{image_name}  ·  {MODES[mode]['short']} …")
        self._set_detail_text(f"正在运行 {MODES[mode]['short']} 模型，请稍候…\n\n首次调用会加载权重；后续同一进程内复用已加载模型。")
        worker = threading.Thread(target=self._worker, args=(job_id, mode, image, image_name), daemon=True)
        worker.start()

    def _worker(self, job_id: int, mode: str, image: np.ndarray, image_name: str) -> None:
        try:
            annotated, result = run_inference(mode, image, image_name)
            self.queue.put((job_id, True, (annotated, result)))
        except Exception as exc:
            self.queue.put((job_id, False, f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"))

    def _poll_queue(self) -> None:
        try:
            while True:
                job_id, ok, payload = self.queue.get_nowait()
                if job_id != self.job_id:
                    continue
                self._finish_inference(ok, payload)
        except queue.Empty:
            pass
        except Exception:
            traceback.print_exc()
        try:
            self.root.after(80, self._poll_queue)
        except Exception:
            pass

    def _finish_inference(self, ok: bool, payload: Any) -> None:
        self._set_busy(False)
        if not ok:
            self.save_btn.configure(state="disabled")
            msg = str(payload)
            first = msg.splitlines()[0]
            if first.startswith("自动场景识别置信度不足"):
                self._set_status("warn", "自动识别不确定，请手动选择场景", first)
                self.footer_label.configure(text="自动路由被拒绝（置信度不足），请手动选择场景方案")
                self._set_detail_text(msg + "\n\n手动选择建议：\n- 钢材小图/2048×1000 大图 → NEU-DET 或 GC10-DET\n- MVTec 外观图 → MVTec AD\n- 结肠镜图 → 医学科研 Kvasir-SEG（非诊断）\n- 合成/模拟难条件 → 真实环境模拟\n\n本程序不会在低置信度时自动猜测。")
                messagebox.showinfo("请手动选择场景", first)
            else:
                self._set_status("error", "推理失败", first)
                self.footer_label.configure(text="推理失败，请检查模型文件或依赖")
                self._set_detail_text("推理失败：\n" + msg)
                messagebox.showerror("推理失败", first)
            return
        annotated, result = payload
        self.annotated_bgr = annotated
        self.result = result
        self.result["image_name"] = self.image_path.name if self.image_path else result.get("image_name", "image")
        effective_mode = result.get("resolved_mode", self.current_mode())
        info = describe_result(effective_mode, result)
        auto_route = result.get("auto_route")
        if auto_route:
            route_label = MODES[effective_mode]["short"]
            info["subtitle"] = f"自动识别：{route_label}（域置信度 {auto_route['confidence']:.3f}） · " + info["subtitle"]
            info["details"] = f"【自动场景路由】{MODES[effective_mode]['label']} · 域分类置信度 {auto_route['confidence']:.3f}（阈值 {auto_route['threshold']:.2f}）\n" + info["details"]
        self._set_status(info["kind"], info["headline"], info["subtitle"])
        for i, (title, value) in enumerate(info["metrics"]):
            self._set_metric(i, title, value)
        self._set_detail_text(info["details"])
        self.save_btn.configure(state="normal")
        mode_note = f"自动→{MODES[effective_mode]['short']}" if auto_route else MODES[effective_mode]["short"]
        self.footer_label.configure(text=f"完成：{self.result['image_name']}  ·  {mode_note}  ·  可保存结果")
        self._render_canvas()
        self.root.update_idletasks()

    def _on_mode_selected(self, _event: Any = None) -> None:
        self._update_mode_labels()
        if self.image_bgr is not None and not self.busy:
            self.annotated_bgr = None
            self.result = None
            self.save_btn.configure(state="disabled")
            self.footer_label.configure(text=f"已切换模式：{MODES[self.current_mode()]['short']}，重新推理中…")
            self.start_inference()
        elif self.image_bgr is None:
            self._set_status("idle", "等待载入图片", "点击“打开图片”或“载入示例”，或直接打开你自己的图片。")
            self.footer_label.configure(text=f"当前模式：{MODES[self.current_mode()]['short']}")

    # ---------- help ----------
    def show_records_dialog(self) -> None:
        """Lightweight desktop review ledger for saved results (SQLite)."""
        win = tk.Toplevel(self.root)
        win.title("记录与复核 · GVision")
        win.geometry("1040x620")
        win.configure(bg=BG)
        win.transient(self.root)
        tk.Label(win, text="记录与复核（保存结果后自动入库；复核状态用于导出 Bad Case）", bg=BG, fg=TEXT, font=(self.font_family, 13, "bold"), anchor="w").pack(fill="x", padx=16, pady=(14, 2))
        self._records_summary = tk.Label(win, text="", bg=BG, fg=MUTED, font=(self.font_family, 9), anchor="w")
        self._records_summary.pack(fill="x", padx=16)
        frame = tk.Frame(win, bg=BG)
        frame.pack(fill="both", expand=True, padx=16, pady=10)
        listbox = tk.Listbox(frame, bg=CARD, fg=TEXT, selectbackground=BLUE, selectforeground=BG, font=("Consolas", 9), activestyle="none", highlightthickness=1, highlightbackground=BORDER, borderwidth=0)
        scroll = tk.Scrollbar(frame, command=listbox.yview)
        listbox.configure(yscrollcommand=scroll.set)
        listbox.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        note_var = tk.StringVar()
        bottom = tk.Frame(win, bg=BG)
        bottom.pack(fill="x", padx=16, pady=(0, 10))
        tk.Label(bottom, text="复核备注：", bg=BG, fg=MUTED, font=(self.font_family, 9)).pack(side="left")
        tk.Entry(bottom, textvariable=note_var, bg=CARD, fg=TEXT, insertbackground=TEXT, relief="flat", font=(self.font_family, 10)).pack(side="left", fill="x", expand=True, padx=(4, 8))
        btns = tk.Frame(win, bg=BG)
        btns.pack(fill="x", padx=16, pady=(0, 14))
        row_ids: list[int] = []
        rows_cache: dict[int, dict[str, Any]] = {}

        def refresh() -> None:
            listbox.delete(0, "end")
            row_ids.clear()
            rows_cache.clear()
            records = list_cases(limit=300)
            for r in records:
                rid = int(r["id"])
                row_ids.append(rid)
                rows_cache[rid] = r
                conf = "" if r.get("average_confidence") is None else f"{float(r['average_confidence']):.3f}"
                label = REVIEW_LABELS_ZH.get(r.get("review_status"), str(r.get("review_status")))
                head = str(r.get("headline") or "")[:60]
                listbox.insert("end", f"#{rid:>4}  {str(r.get('created_at') or '')[:19]:19}  {str(r.get('resolved_mode') or ''):<11}  {label:<5}  conf={conf:>5}  {head}")
            s = stats()
            self._records_summary.configure(text=f"总记录 {s['total']} · DB: {s['db']} · 最近 {len(records)} 条")

        def selected_id() -> int | None:
            sel = listbox.curselection()
            if not sel:
                messagebox.showinfo("记录与复核", "请先选中一条记录。", parent=win)
                return None
            return row_ids[sel[0]]

        def mark(status: str) -> None:
            rid = selected_id()
            if rid is None:
                return
            update_review(rid, status, note_var.get())
            refresh()

        listbox.bind("<<ListboxSelect>>", lambda _e: note_var.set(str(rows_cache.get(row_ids[listbox.curselection()[0]], {}).get("review_note") or "")) if listbox.curselection() else None)
        for text, status in (("确认正确", "true_positive"), ("误报", "false_positive"), ("漏检", "missed"), ("错例", "bad_case"), ("未复核", "pending"), ("忽略", "ignored")):
            self._button(btns, text, lambda s=status: mark(s), secondary=True).pack(side="left", padx=(0, 6), pady=4)
        self._button(btns, "导出误报/漏检/错例", self.export_bad_cases_dialog, primary=True).pack(side="right", padx=(6, 0), pady=4)
        self._button(btns, "刷新", refresh, secondary=True).pack(side="right", padx=(6, 0), pady=4)
        refresh()

    def export_bad_cases_dialog(self) -> None:
        out_dir = ROOT / "exports" / f"bad_cases_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        try:
            manifest = export_bad_cases(out_dir)
            messagebox.showinfo("导出 Bad Case", f"已导出 {manifest['count']} 条误报/漏检/错例记录到：\n{out_dir}\n\n请先人工复核/重新标注，再用于训练。")
        except Exception as exc:
            messagebox.showerror("导出失败", f"{type(exc).__name__}: {exc}")

    def show_help(self) -> None:
        messagebox.showinfo(
            "使用说明",
            "GVision Desktop 使用步骤：\n\n"
            "1. 选择与图片匹配的场景方案（按领域加载不同权重，不是给缺陷分类）；\n"
            "2. 点击“打开图片”选择本地图片，或“载入示例”；\n"
            "3. 等待后台推理，左侧显示标注图，右侧显示判定与详情；\n"
            "4. “重新推理”可重复执行；切换模式会自动重跑当前图片；\n"
            "5. “保存结果”导出标注图和同名 JSON。\n\n"
            "快捷键：Ctrl+O 打开，F5 重新推理，Ctrl+S 保存，Ctrl+E 示例。\n"
            "说明：不同模式的数据域不同，不能拿合成模型直接判断钢材/皮革图；当前均为原型演示，不是生产判定依据。",
        )

    def show_about(self) -> None:
        messagebox.showinfo(
            "关于 GVision",
            f"GVision Desktop {APP_VERSION}\n\n"
            "YOLO11 检测/实例分割 + OpenCV 传统视觉 + 尺寸测量。\n"
            "公开真实数据验证：NEU-DET / GC10-DET / MVTec AD；真实环境模拟难条件；Kvasir-SEG 医学科研息肉分割（非诊断）。\n\n"
            "完整手册：docs/05、docs/06、docs/07、docs/09、docs/10。\n"
            "注意：MVTec AD 许可为非商业研究；Kvasir-SEG 仅研究/教育用途，不是医疗器械、不是诊断，不能用于临床决策；所有指标不等同于真实产线精度。",
        )

    def on_close(self) -> None:
        try:
            self.job_id += 1
            self.root.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------
def run_self_test(args: argparse.Namespace) -> int:
    """Run every mode on a sample image without opening a window (verifies backend)."""
    out_dir = ROOT / "reports" / "desktop"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"timestamp": datetime.now().isoformat(timespec="seconds"), "modes": {}}
    overall_ok = True
    for mode in MODES:
        path = Path(args.image).resolve() if (args.image and args.mode == mode) else sample_for_mode(mode)
        if path is None or not Path(path).is_file():
            summary["modes"][mode] = {"ok": False, "error": f"sample not found: {path}"}
            overall_ok = False
            continue
        try:
            image = read_image(path)
            started = time.perf_counter()
            annotated, result = run_inference(mode, image, Path(path).name)
            elapsed = (time.perf_counter() - started) * 1000.0
            annotated_path = out_dir / f"self_test_{mode}.jpg"
            write_image(annotated_path, annotated)
            effective_mode = result.get("resolved_mode", mode)
            info = describe_result(effective_mode, result)
            headline = info["headline"]
            if result.get("auto_route"):
                headline = f"自动→{MODES[effective_mode]['short']}（{result['auto_route']['confidence']:.3f}）| {headline}"
            raw_path = out_dir / f"self_test_{mode}.json"
            raw_path.write_text(json.dumps({"result": result, "display": {"headline": headline, "metrics": info["metrics"]}}, ensure_ascii=False, indent=2), encoding="utf-8")
            summary["modes"][mode] = {
                "ok": True,
                "sample": str(path),
                "annotated": str(annotated_path),
                "annotated_shape": list(annotated.shape),
                "headline": headline,
                "metrics": info["metrics"],
                "auto_route": result.get("auto_route"),
                "resolved_mode": effective_mode,
                "elapsed_ms_including_load": round(elapsed, 1),
                "annotated_is_not_blank": bool(int(annotated.sum()) > 0),
            }
            print(f"[self-test] {mode}: OK | {headline} | {info['metrics']} | {elapsed:.1f} ms")
        except Exception as exc:
            overall_ok = False
            summary["modes"][mode] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            print(f"[self-test] {mode}: FAILED {type(exc).__name__}: {exc}")
    summary["ok"] = overall_ok
    (out_dir / "self_test.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if overall_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="GVision Desktop (Tkinter) — run on the trained GVision models")
    parser.add_argument("--image", default=None, help="Optional image path to open at startup")
    parser.add_argument("--mode", choices=list(MODES), default="auto", help="Initial scene profile (default: auto route)")
    parser.add_argument("--self-test", action="store_true", help="Run all inference modes on samples without showing the GUI, write reports/desktop/self_test.json")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test(args)
    try:
        root = tk.Tk()
    except Exception as exc:
        print(f"无法启动桌面界面（需要桌面会话与 Tk）：{type(exc).__name__}: {exc}")
        return 1
    GVisionDesktopApp(root, initial_image=args.image, initial_mode=args.mode)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        try:
            root.destroy()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

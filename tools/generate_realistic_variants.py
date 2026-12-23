"""Generate harder 'simulated real environment' variants of the synthetic dataset.

The geometry (targets, defect bboxes, segmentation masks) stays identical to the
source labels; only photometric/camera effects and small nuisance dust/lint are
added.  Conditions include uneven warm/cool lighting, vignette, glare, shadows,
motion blur, defocus, sensor noise, JPEG compression, low exposure and dust/lint.

Splits:
  train: clean + 2 random styles per source image (160 -> 480)
  val:   clean + 1 random style per source image  (40 -> 80)
  test:  clean + all 5 styles per source image    (40 -> 240)
Outputs both detection and segmentation dataset views under data/datasets/synthetic/sim_realistic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
STYLES = ["warm_glare", "cool_shadow", "motion_noise", "lowlight_dust", "hard_mix"]
STYLE_ZH = {
    "clean": "原始干净合成图",
    "warm_glare": "偏暖光、亮度不均、反光眩光、轻噪声",
    "cool_shadow": "偏冷光、暗角、软阴影、轻噪声",
    "motion_noise": "运动模糊、高斯噪声、偏冷色调、JPEG压缩",
    "lowlight_dust": "欠曝、暗角、噪声、灰尘/纤维干扰",
    "hard_mix": "综合恶劣：不均光+冷暖偏色+眩光+阴影+模糊+噪声+灰尘+压缩",
}


def _rng(seed: int, key: str) -> np.random.Generator:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _illum_field(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    grid = rng.uniform(0.72, 1.22, (4, 4)).astype(np.float32)
    field = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=max(2.0, w / 10.0))
    return np.clip(field, 0.60, 1.30)


def _spot(h: int, w: int, cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.exp(-(((xx - cx) ** 2) / (2.0 * sx * sx) + ((yy - cy) ** 2) / (2.0 * sy * sy)))


def _draw_dust(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    alpha = np.zeros((h, w), np.float32)
    layer = np.zeros((h, w, 3), np.float32)
    n = int(rng.integers(35, 130))
    for _ in range(n):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.choice([1, 1, 1, 2, 2, 3]))
        if rng.random() < 0.55:  # bright dust
            val = float(rng.uniform(155, 235))
            a = rng.uniform(0.15, 0.45)
        else:  # dark dirt
            val = float(rng.uniform(25, 85))
            a = rng.uniform(0.15, 0.40)
        cv2.circle(layer, (x, y), r, (val, val, val), -1, cv2.LINE_AA)
        cv2.circle(alpha, (x, y), r, float(a), -1, cv2.LINE_AA)
    # a few faint lint fibers (nuisance, not labeled as defects)
    for _ in range(int(rng.integers(1, 5))):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        angle = rng.uniform(0, 2 * math.pi)
        length = float(rng.uniform(8, 30))
        x2, y2 = int(np.clip(x1 + math.cos(angle) * length, 0, w - 1)), int(np.clip(y1 + math.sin(angle) * length, 0, h - 1))
        val = float(rng.uniform(90, 185))
        a = rng.uniform(0.10, 0.25)
        cv2.line(layer, (x1, y1), (x2, y2), (val, val, val), 1, cv2.LINE_AA)
        cv2.line(alpha, (x1, y1), (x2, y2), float(a), 1, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.45)
    alpha = np.clip(alpha, 0.0, 0.75)
    out = img.astype(np.float32) * (1.0 - alpha[..., None]) + layer * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def simulate_environment(image_bgr: np.ndarray, style: str, seed: int) -> np.ndarray:
    """Apply photometric/camera effects to one BGR image. Geometry is unchanged."""
    if style == "clean":
        return image_bgr.copy()
    if style not in STYLES:
        raise ValueError(f"Unknown style: {style}")
    rng = _rng(seed, style)
    img = image_bgr.astype(np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx - w / 2.0) / (w / 2.0), (yy - h / 2.0) / (h / 2.0)
    r2 = nx * nx + ny * ny
    hard = style == "hard_mix"

    # uneven illumination
    if style in ("warm_glare", "cool_shadow", "hard_mix", "lowlight_dust"):
        img *= _illum_field(rng, h, w)[..., None]
    # exposure / gamma
    if style == "lowlight_dust":
        img *= rng.uniform(0.50, 0.72)
        img = 255.0 * np.power(np.clip(img / 255.0, 0, 1), rng.uniform(1.15, 1.35))
    elif style == "warm_glare":
        img *= rng.uniform(0.90, 1.04)
        img = 255.0 * np.power(np.clip(img / 255.0, 0, 1), rng.uniform(0.90, 1.05))
    else:
        img *= rng.uniform(0.78, 0.98)
    # warm/cool color cast
    warm = style in ("warm_glare", "lowlight_dust", "hard_mix")
    cool = style in ("cool_shadow", "motion_noise")
    strength = rng.uniform(0.04, 0.13) if warm else rng.uniform(0.03, 0.10) if cool else 0.0
    if warm:
        img[..., 2] *= 1.0 + strength
        img[..., 0] *= 1.0 - 0.7 * strength
        img[..., 1] *= 1.0 + 0.2 * strength
    if cool:
        img[..., 0] *= 1.0 + strength
        img[..., 2] *= 1.0 - 0.8 * strength
        img[..., 1] *= 1.0 + 0.15 * strength
    # lens vignette
    k = rng.uniform(0.15, 0.42) * (1.15 if style == "lowlight_dust" else 1.0)
    img *= (1.0 - k * np.clip(r2 / 2.0, 0.0, 1.0))[..., None]
    # soft cast shadows
    if style in ("cool_shadow", "hard_mix"):
        sm = np.zeros((h, w), np.uint8)
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(w // 5, w // 2)), int(rng.integers(h // 8, h // 3)))
        cv2.ellipse(sm, c, axes, float(rng.uniform(0, 180)), 0, 360, 255, cv2.FILLED)
        smf = cv2.GaussianBlur(sm.astype(np.float32) / 255.0, (0, 0), sigmaX=float(rng.uniform(12, 30)))
        img *= (1.0 - rng.uniform(0.22, 0.42) * smf)[..., None]
    # glare / specular reflections
    if style in ("warm_glare", "hard_mix"):
        for _ in range(2 if hard else 1):
            cx, cy = float(rng.uniform(0, w)), float(rng.uniform(0, h))
            sx, sy = float(rng.uniform(w * 0.07, w * 0.26)), float(rng.uniform(h * 0.05, h * 0.20))
            spot = _spot(h, w, cx, cy, sx, sy)
            tint = np.array([185, 220, 255], np.float32) if rng.random() < 0.65 else np.array([255, 220, 190], np.float32)
            img += spot[..., None] * tint[None, None, :] * float(rng.uniform(0.20, 0.48))
    # motion blur
    if style in ("motion_noise", "hard_mix"):
        length = int(rng.integers(5, 12)) if style == "motion_noise" else int(rng.integers(3, 7))
        angle = float(rng.uniform(0, math.pi))
        k = np.zeros((length, length), np.uint8)
        c = length // 2
        half = (length - 1) // 2
        p1 = (int(round(c - math.cos(angle) * half)), int(round(c - math.sin(angle) * half)))
        p2 = (int(round(c + math.cos(angle) * half)), int(round(c + math.sin(angle) * half)))
        cv2.line(k, p1, p2, 255, 1)
        kernel = k.astype(np.float32) / max(1.0, float(k.sum()))
        img = cv2.filter2D(img, -1, kernel)
    # slight defocus in hard conditions
    if hard:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=float(rng.uniform(0.45, 0.9)))
    # sensor noise (luminance + chroma)
    sigma = float(rng.uniform(4.0, 10.0)) if style in ("motion_noise", "lowlight_dust", "hard_mix") else float(rng.uniform(2.0, 5.0))
    img += rng.normal(0.0, sigma, (h, w, 1)).astype(np.float32)
    img += rng.normal(0.0, sigma * 0.35, (h, w, 3)).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if style in ("lowlight_dust", "hard_mix"):
        out = _draw_dust(out, rng)
    if style in ("motion_noise", "lowlight_dust", "hard_mix"):
        out = _jpeg_roundtrip(out, int(rng.integers(32, 72)))
    else:
        out = _jpeg_roundtrip(out, int(rng.integers(72, 93)))
    return out


def _draw_label_overlay(image_bgr: np.ndarray, label_path: Path) -> np.ndarray:
    img = image_bgr.copy()
    h, w = img.shape[:2]
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            color = [(74, 74, 248), (36, 191, 251), (153, 211, 52)][cid % 3]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    return img


def generate(source: str | Path, out: str | Path, seed: int = 2026) -> dict[str, Any]:
    source = Path(source).resolve()
    out = Path(out).resolve()
    if out.exists():
        shutil.rmtree(out)
    for task in ("det", "seg"):
        for split in ("train", "val", "test"):
            (out / task / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / task / "labels" / split).mkdir(parents=True, exist_ok=True)
    source_det_yaml = yaml.safe_load((source / "det" / "data.yaml").read_text(encoding="utf-8")) or {}
    source_seg_yaml = yaml.safe_load((source / "seg" / "data.yaml").read_text(encoding="utf-8")) or {}
    det_names = {int(k): str(v) for k, v in source_det_yaml["names"].items()}
    seg_names = {int(k): str(v) for k, v in source_seg_yaml["names"].items()}

    variants = {"train": 2, "val": 1, "test": len(STYLES)}
    style_counts = {split: Counter() for split in ("train", "val", "test")}
    records: list[dict[str, Any]] = []
    preview_set: list[tuple[str, np.ndarray]] = []

    for split in ("train", "val", "test"):
        src_images = sorted((source / "det" / "images" / split).glob("*.jpg"))
        if not src_images:
            raise FileNotFoundError(f"No source images for split={split} under {source}")
        sel_rng = random.Random(int(seed) + {"train": 11, "val": 23, "test": 37}[split])
        for src_path in src_images:
            base = src_path.stem
            if split == "test":
                styles = ["clean", *STYLES]
            else:
                chosen = sel_rng.sample(STYLES, variants[split])
                styles = ["clean", *chosen]
            image_orig = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if image_orig is None:
                raise ValueError(f"Cannot read {src_path}")
            for style in styles:
                dst_stem = f"{base}__{style}"
                if style == "clean":
                    raw = src_path.read_bytes()
                    img_for_preview = image_orig
                else:
                    aug = simulate_environment(image_orig, style, seed)
                    ok, enc = cv2.imencode(".jpg", aug, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    if not ok:
                        raise RuntimeError("JPEG encode failed")
                    raw = enc.tobytes()
                    img_for_preview = aug
                for task in ("det", "seg"):
                    (out / task / "images" / split / f"{dst_stem}.jpg").write_bytes(raw)
                    src_lab = source / task / "labels" / split / f"{base}.txt"
                    dst_lab = out / task / "labels" / split / f"{dst_stem}.txt"
                    dst_lab.write_bytes(src_lab.read_bytes() if src_lab.is_file() else b"")
                style_counts[split][style] += 1
                records.append({"file": f"{dst_stem}.jpg", "source": src_path.name, "split": split, "style": style})
                if split == "test" and base == "gv_test_0004":
                    preview_set.append((style, _draw_label_overlay(img_for_preview, source / "det" / "labels" / split / f"{base}.txt")))

    for task, names in (("det", det_names), ("seg", seg_names)):
        data_cfg = {"path": (out / task).as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": names}
        (out / task / "data.yaml").write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    if preview_set:
        tiles = []
        for style, img in preview_set:
            tile = cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (448, 28), (0, 0, 0), cv2.FILLED)
            cv2.putText(tile, style, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles) % 3 != 0:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(str(out / "preview_test_styles.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    summary = {
        "source": str(source),
        "out": str(out),
        "seed": int(seed),
        "styles": STYLES,
        "style_zh": STYLE_ZH,
        "split_strategy": {"train": "clean + 2 random styles per source image", "val": "clean + 1 random style", "test": "clean + all 5 styles"},
        "counts": {"images": {s: sum(style_counts[s].values()) for s in ("train", "val", "test")}, "by_style": {s: dict(style_counts[s]) for s in ("train", "val", "test")}},
        "geometric_labels": "identical to source det/seg labels; only photometric/camera effects + unlabeled dust/lint nuisances added",
        "important_note": "Simulated hard conditions on synthetic parts; NOT real camera captures and not evidence for production accuracy.",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    card = [
        "# GVision Simulated Real-Environment Dataset (sim_realistic)",
        "",
        "- 由 `data/datasets/synthetic/gvision_synth` 派生；几何标签（缺陷框/目标多边形）完全复用，只添加光照/相机退化与灰尘纤维干扰，不改目标位置/轮廓。",
        "- 风格：" + "，".join(f"`{s}`={STYLE_ZH[s]}" for s in STYLES),
        "- 划分：train=clean+2随机风格（480张）；val=clean+1随机风格（80张）；test=clean+全部5种风格（240张）。det/seg 两个视图，图像同名同内容。",
        "- 用途：作为“模拟真实环境”的**难测集/鲁棒性训练集**，检验检测与分割在偏色、阴影、眩光、模糊、噪声、压缩、灰尘干扰下的表现。",
        "- **它不是实拍照**，仍然只含合成零件与 scratch/stain/pit 三类缺陷；不能替代现场数据，也不代表医疗/纺织真实精度。",
        "- 灰尘/纤维等未标注干扰属于刻意设置的难负样本：被模型报出时按 FP 计入，这是本难测集的设计目的。",
        "",
        "## 预览",
        "见 `preview_test_styles.jpg`（同一张图在 clean 与 5 种风格下的对比，红/橙/绿框为 GT 缺陷框）。",
        "",
        "## 计数",
        "```json",
        json.dumps(summary["counts"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 重要限制",
        "- 图像由合成数据加光照/相机退化得到，不是实际拍摄；模型在真实场景上的表现仍需真实数据验证。",
        "- 标注沿用原几何标签，灰尘/纤维、光照变化等未改变目标标签；这些干扰作为难负样本存在。",
    ]
    (out / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "counts": summary["counts"]}, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate simulated hard real-environment variants from gvision_synth")
    parser.add_argument("--source", default=str(ROOT / "data" / "datasets" / "synthetic" / "gvision_synth"))
    parser.add_argument("--out", default=str(ROOT / "data" / "datasets" / "synthetic" / "sim_realistic"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        generate(args.source, args.out, args.seed)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

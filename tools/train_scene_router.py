"""Train a lightweight scene router (domain classifier) for desktop auto mode.

It routes an image to one of the existing domain profiles:
  realistic (synthetic clean/hard), neu_det, gc10_det, mvtec_seg, medical_seg
It is NOT a defect classifier and NOT a diagnostic model.

Approach: frozen ImageNet ResNet18 features (cached torchvision weights) -> linear
classifier trained on balanced train subsets; evaluated on held-out per-split val
and the test sets of each source. Saves a self-contained checkpoint for SceneRouter.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.router import ROUTER_CLASSES, ROUTER_IMGSZ, SceneRouter, prepare_tensor  # noqa: E402

CLASS_SOURCES = {
    "realistic": {
        "train": ["data/datasets/synthetic/gvision_synth/det/images/train", "data/datasets/synthetic/sim_realistic/det/images/train"],
        "val": ["data/datasets/synthetic/gvision_synth/det/images/val", "data/datasets/synthetic/sim_realistic/det/images/val"],
        "test": ["data/datasets/synthetic/gvision_synth/det/images/test", "data/datasets/synthetic/sim_realistic/det/images/test"],
    },
    "neu_det": {s: [f"data/datasets/industrial/neu_det_yolo/images/{s}"] for s in ("train", "val", "test")},
    "gc10_det": {s: [f"data/datasets/industrial/gc10_det_yolo/images/{s}"] for s in ("train", "val", "test")},
    "mvtec_seg": {s: [f"data/datasets/industrial/mvtec_seg_yolo/images/{s}"] for s in ("train", "val", "test")},
    "medical_seg": {s: [f"data/datasets/medical/kvasir_seg_yolo/images/{s}"] for s in ("train", "val", "test")},
}


def _collect(split: str) -> tuple[list[Path], list[int]]:
    files: list[Path] = []
    labels: list[int] = []
    for class_id, cls in enumerate(ROUTER_CLASSES):
        for rel in CLASS_SOURCES[cls][split]:
            folder = ROOT / rel
            found = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
            files.extend(found)
            labels.extend([class_id] * len(found))
    return files, labels


def _select(paths: list[Path], labels: list[int], max_per_class: int, seed: int) -> tuple[list[Path], list[int]]:
    if max_per_class <= 0:
        return list(paths), list(labels)
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        by_class[label].append(i)
    chosen: list[int] = []
    for label in sorted(by_class):
        indices = by_class[label]
        rng.shuffle(indices)
        chosen.extend(indices[:max_per_class])
    rng.shuffle(chosen)
    return [paths[i] for i in chosen], [labels[i] for i in chosen]


def _extract_features(backbone: nn.Module, files: list[Path], imgsz: int, batch_size: int, device: str) -> np.ndarray:
    features: list[np.ndarray] = []
    for start in range(0, len(files), batch_size):
        batch_files = files[start : start + batch_size]
        images = []
        for path in batch_files:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read router image: {path}")
            images.append(image)
        x = prepare_tensor(images, imgsz).to(device)
        with torch.inference_mode():
            feat = backbone(x).detach().cpu().numpy().astype(np.float32)
        features.append(feat)
        if start % (batch_size * 20) == 0:
            print(f"  features {start + len(batch_files)}/{len(files)}", flush=True)
    return np.concatenate(features, axis=0) if features else np.zeros((0, 512), dtype=np.float32)


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, np.ndarray, np.ndarray]:
    probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    pred = probs.argmax(axis=1)
    return float((pred == y).mean()), pred, probs


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ResNet18-feature linear scene router")
    parser.add_argument("--out", default=str(ROOT / "models" / "scene_router.pt"))
    parser.add_argument("--report-dir", default=str(ROOT / "reports" / "router"))
    parser.add_argument("--imgsz", type=int, default=ROUTER_IMGSZ)
    parser.add_argument("--max-train-per-class", type=int, default=450)
    parser.add_argument("--max-val-per-class", type=int, default=150)
    parser.add_argument("--max-test-per-class", type=int, default=0, help="0 = all test images")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report_dir = Path(args.report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.to(device).eval()

    split_data: dict[str, tuple[list[Path], list[int], list[Path], list[int]]] = {}
    counts: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    for split, limit, seed_offset in (("train", args.max_train_per_class, 0), ("val", args.max_val_per_class, 1000), ("test", args.max_test_per_class, 2000)):
        files, labels = _collect(split)
        selected_files, selected_labels = _select(files, labels, limit, args.seed + seed_offset)
        split_data[split] = (files, labels, selected_files, selected_labels)
        counts[split] = {ROUTER_CLASSES[i]: int(sum(1 for y in selected_labels if y == i)) for i in range(len(ROUTER_CLASSES))}
        print(split, counts[split])
        if len(selected_files) == 0:
            raise RuntimeError(f"No images for split {split}")

    features_by_split: dict[str, torch.Tensor] = {}
    labels_by_split: dict[str, torch.Tensor] = {}
    start = time.perf_counter()
    for split in ("train", "val", "test"):
        _, _, files, labels = split_data[split]
        print(f"Extracting {split} features ({len(files)} images)...")
        feat = _extract_features(backbone, files, args.imgsz, args.batch, device)
        features_by_split[split] = torch.from_numpy(feat).to(device)
        labels_by_split[split] = torch.tensor(labels, dtype=torch.long, device=device)
    print(f"Feature extraction done in {time.perf_counter() - start:.1f}s")

    head = nn.Linear(512, len(ROUTER_CLASSES)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    best_val = -1.0
    best_state = None
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        head.train()
        optimizer.zero_grad()
        logits = head(features_by_split["train"])
        loss = criterion(logits, labels_by_split["train"])
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            head.eval()
            with torch.inference_mode():
                val_logits = head(features_by_split["val"])
                val_acc, _, _ = _accuracy(val_logits, labels_by_split["val"])
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            if epoch % 50 == 0 or epoch == args.epochs:
                print(f"epoch {epoch}: loss={loss.item():.4f}, val_acc={val_acc:.4f}")

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()

    # Evaluate selected test subset and full test set with the trained head.
    evaluation: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        with torch.inference_mode():
            logits = head(features_by_split[split])
            acc, pred, probs = _accuracy(logits, labels_by_split[split])
        selected_labels = labels_by_split[split].detach().cpu().numpy()
        confs = probs.max(axis=1)
        per_class = {}
        for cid, cls in enumerate(ROUTER_CLASSES):
            mask = selected_labels == cid
            per_class[cls] = {
                "total": int(mask.sum()),
                "accuracy": float((pred[mask] == cid).mean()) if mask.any() else None,
                "mean_confidence": float(confs[mask].mean()) if mask.any() else None,
                "min_confidence": float(confs[mask].min()) if mask.any() else None,
            }
        cm = np.zeros((len(ROUTER_CLASSES), len(ROUTER_CLASSES)), dtype=int)
        for t, p in zip(selected_labels, pred):
            cm[int(t), int(p)] += 1
        _, _, files, labels = split_data[split]
        wrong = [
            {"file": str(files[i]), "true": ROUTER_CLASSES[int(selected_labels[i])], "predicted": ROUTER_CLASSES[int(pred[i])], "confidence": float(confs[i])}
            for i in range(len(pred))
            if pred[i] != selected_labels[i]
        ][:30]
        evaluation[split] = {
            "evaluated_images": int(len(selected_labels)),
            "accuracy": acc,
            "errors": int((pred != selected_labels).sum()),
            "per_class": per_class,
            "confusion_matrix_rows_true_cols_pred": cm.tolist(),
            "confidence_below_threshold_count": int((confs < args.threshold).sum()),
            "wrong_examples": wrong,
        }
        print(split, "accuracy", f"{acc:.4f}", "errors", evaluation[split]["errors"], "below_threshold", evaluation[split]["confidence_below_threshold_count"])

    # Build self-contained full model checkpoint (no pretrained download needed at inference).
    full = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    full.fc = nn.Linear(full.fc.in_features, len(ROUTER_CLASSES))
    with torch.no_grad():
        full.fc.weight.copy_(best_state["weight"])
        full.fc.bias.copy_(best_state["bias"])
    full.to("cpu").eval()
    ckpt = {
        "state_dict": full.state_dict(),
        "classes": list(ROUTER_CLASSES),
        "imgsz": int(args.imgsz),
        "confidence_threshold": float(args.threshold),
        "architecture": "torchvision resnet18 (frozen features + linear head)",
        "note": "Domain/scene router only. Not a defect classifier or diagnostic model.",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)

    # Reload via SceneRouter and smoke-check routing on a few test files.
    loaded = SceneRouter.load(out, device="cpu")
    smoke = []
    for cls_id, cls in enumerate(ROUTER_CLASSES):
        _, _, test_files, test_labels = split_data["test"]
        idx = next(i for i, y in enumerate(test_labels) if y == cls_id)
        img = cv2.imread(str(test_files[idx]), cv2.IMREAD_COLOR)
        pred = loaded.predict(img)
        smoke.append({"expected": cls, "predicted": pred["mode"], "confidence": pred["confidence"], "file": str(test_files[idx])})
    print("reload smoke:", smoke)

    metrics = {
        "classes": ROUTER_CLASSES,
        "architecture": "ResNet18 ImageNet features (frozen) + linear head",
        "imgsz": args.imgsz,
        "threshold": args.threshold,
        "seed": args.seed,
        "training": {"max_train_per_class": args.max_train_per_class, "max_val_per_class": args.max_val_per_class, "max_test_per_class": args.max_test_per_class, "epochs": args.epochs, "selected_counts": counts},
        "evaluation": evaluation,
        "reload_smoke": smoke,
        "note": "Domain router only. For supported GVision scene domains; unknown/out-of-distribution images should be manually verified; low-confidence predictions must not be auto-routed.",
    }
    (report_dir / "router_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# GVision 自动场景路由（ResNet18 域分类器）",
        "",
        "> 这是**图像领域路由器**，只决定加载哪套领域权重；不是缺陷分类器，也不做医学诊断。",
        "",
        f"- 架构：ImageNet 预训练 ResNet18 冻结特征 + 线性分类头；输入 {args.imgsz}×{args.imgsz}；类别：{', '.join(ROUTER_CLASSES)}",
        f"- 训练计数：{json.dumps(counts['train'], ensure_ascii=False)}；阈值：{args.threshold}；seed={args.seed}",
        "- 说明：`realistic` 同时代表干净合成图与模拟难条件图，由新版鲁棒模型处理；`medical_seg` 仍是科研/非诊断演示。",
        "",
        "## 准确率",
        "",
        "| split | 评估图像 | 准确率 | 错误数 | 置信度<threshold 数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "val", "test"):
        e = evaluation[split]
        lines.append(f"| {split} | {e['evaluated_images']} | {e['accuracy']:.4f} | {e['errors']} | {e['confidence_below_threshold_count']} |")
    lines += ["", "## 各类验证/测试精度（test）", "", "| 类别 | test 总数 | test 准确率 | 平均置信度 | 最低置信度 |", "|---|---:|---:|---:|---:|"]
    for cls in ROUTER_CLASSES:
        pc = evaluation["test"]["per_class"][cls]
        lines.append(f"| {cls} | {pc['total']} | {pc['accuracy']:.4f} | {pc['mean_confidence']:.4f} | {pc['min_confidence']:.4f} |")
    lines += ["", "## test 混淆矩阵（行=真值，列=预测；顺序同类别列表）", "", "```json", json.dumps(evaluation["test"]["confusion_matrix_rows_true_cols_pred"], ensure_ascii=False), "```"]
    if evaluation["test"]["wrong_examples"]:
        lines += ["", "## test 误分类样例（最多 30 个）", "", "```json", json.dumps(evaluation["test"]["wrong_examples"], ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 重载检查", "", "```json", json.dumps(smoke, ensure_ascii=False, indent=2), "```", "",
              "## 使用边界", "",
              "- 只对 GVision 已支持的公开场景领域做路由；任意陌生/未知图片可能被误分类，用户必须能手动覆盖。",
              "- 置信度低于阈值时桌面端应提示手动选择场景（不会自动猜）。",
              "- 不应把该域路由器当作缺陷类别、良恶性或诊断分类器；医学场景仍保留非诊断声明。"]
    (report_dir / "router_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved router to", out)
    print("Summary:", report_dir / "router_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

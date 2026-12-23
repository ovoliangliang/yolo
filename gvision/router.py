"""Lightweight scene router: chooses the right domain-specific weight set.

The router is a ResNet18 backbone fine-tuned (linear head on frozen ImageNet
features) for image-domain classification only. It does NOT classify defects or
make any diagnosis; it only routes an image to one of the existing GVision scene
profiles. Low-confidence predictions must be handled by asking the user to pick a
profile manually.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROUTER_CLASSES = ["realistic", "neu_det", "gc10_det", "mvtec_seg", "medical_seg"]
ROUTER_IMGSZ = 160
_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def prepare_tensor(images_bgr: list[np.ndarray], imgsz: int = ROUTER_IMGSZ):
    """Convert a list of BGR uint8 images to a normalized NCHW RGB float tensor."""
    import torch

    batch = []
    for image in images_bgr:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (int(imgsz), int(imgsz)), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - _MEAN[None, None, :]) / _STD[None, None, :]
        batch.append(arr.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(batch, axis=0).astype(np.float32))


class SceneRouter:
    """Inference wrapper saved as a self-contained checkpoint (no network needed)."""

    def __init__(self, num_classes: int = len(ROUTER_CLASSES), imgsz: int = ROUTER_IMGSZ):
        import torch.nn as nn
        from torchvision.models import resnet18

        self.net = resnet18(weights=None)
        self.net.fc = nn.Linear(self.net.fc.in_features, int(num_classes))
        self.classes = list(ROUTER_CLASSES)
        self.imgsz = int(imgsz)
        self.confidence_threshold = 0.80
        self.device = "cpu"

    def eval(self):
        self.net.eval()
        return self

    def to(self, device: str):
        self.device = str(device)
        self.net.to(device)
        return self

    @classmethod
    def load(cls, checkpoint: str | Path, device: str = "cpu") -> "SceneRouter":
        import torch

        ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        classes = list(ckpt.get("classes", ROUTER_CLASSES))
        obj = cls(num_classes=len(classes), imgsz=int(ckpt.get("imgsz", ROUTER_IMGSZ)))
        obj.classes = classes
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.confidence_threshold = float(ckpt.get("confidence_threshold", 0.80))
        obj.to(device).eval()
        return obj

    def predict(self, image_bgr: np.ndarray) -> dict[str, Any]:
        import torch

        x = prepare_tensor([image_bgr], self.imgsz).to(self.device)
        with torch.inference_mode():
            logits = self.net(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        idx = int(np.argmax(probs))
        return {
            "mode": self.classes[idx],
            "confidence": float(probs[idx]),
            "probabilities": {self.classes[i]: float(probs[i]) for i in range(len(self.classes))},
            "threshold": float(self.confidence_threshold),
            "confident": bool(float(probs[idx]) >= float(self.confidence_threshold)),
            "is_domain_classifier_not_defect_classifier": True,
        }

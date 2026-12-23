"""Read-only environment check for GVision. Run after user approval."""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED = ["torch", "torchvision", "ultralytics", "cv2", "numpy", "PIL", "yaml"]
OPTIONAL = ["matplotlib", "pandas", "tqdm", "scipy", "skimage", "onnx", "onnxruntime", "tensorrt", "pytest"]


def _version_from(module_name: str) -> str:
    dist_names = {
        "cv2": "opencv-python",
        "PIL": "pillow",
        "yaml": "PyYAML",
        "skimage": "scikit-image",
    }
    dist = dist_names.get(module_name, module_name)
    try:
        return importlib.metadata.version(dist)
    except Exception:
        return getattr(sys.modules.get(module_name), "__version__", "unknown")


def main() -> int:
    print("GVision environment doctor (read-only)")
    print(f"project_root: {ROOT}")
    print(f"python: {sys.version.split()[0]} | executable: {sys.executable}")
    print(f"platform: {platform.platform()}")

    ok = True
    for name in REQUIRED + OPTIONAL:
        try:
            importlib.import_module(name)
            label = "OK     " if name in REQUIRED else "optional"
            print(f"[{label}] {name:<13} {_version_from(name)}")
        except Exception as exc:
            print(f"[MISSING] {name:<13} {type(exc).__name__}: {exc}")
            if name in REQUIRED:
                ok = False

    try:
        import torch

        print(f"\ntorch.version.cuda: {torch.version.cuda}")
        available = bool(torch.cuda.is_available())
        print(f"torch.cuda.is_available: {available}")
        if available:
            props = torch.cuda.get_device_properties(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            print(f"GPU: {props.name}")
            print(f"GPU memory: free={free_bytes / 1024**3:.2f} GiB, total={total_bytes / 1024**3:.2f} GiB (momentary free memory)")
        else:
            print("WARNING: CUDA not available; CPU training will be very slow.")
    except Exception as exc:
        print(f"WARNING: torch check failed: {exc}")

    try:
        from gvision.geometry import to_gray  # noqa: F401
        from gvision.matching import available_feature_methods

        features = available_feature_methods()
        print(f"OpenCV feature availability: {features}")
        if not features.get("surf"):
            print("NOTE: SURF unavailable in this cv2 build (expected with opencv-python); use SIFT/ORB.")
    except Exception as exc:
        print(f"WARNING: GVision core import check failed: {exc}")
        ok = False

    try:
        disk = shutil.disk_usage(ROOT)
        print(f"Disk at project root: free={disk.free / 1024**3:.1f} GiB, total={disk.total / 1024**3:.1f} GiB")
    except Exception as exc:
        print(f"WARNING: disk check failed: {exc}")

    for rel in ["configs/gvision.yaml", "docs/01_需求与项目手册.md", "tools/generate_synthetic.py"]:
        print(f"{'FOUND' if (ROOT / rel).exists() else 'MISSING'}: {rel}")
    for rel in ["data/datasets/synthetic/gvision_synth", "runs", "models/det_best.pt", "models/seg_best.pt"]:
        note = "present" if (ROOT / rel).exists() else "not generated yet (expected at skeleton stage)"
        print(f"info: {rel}: {note}")

    print("\nRESULT:", "CORE ENVIRONMENT READY" if ok else "CORE ENVIRONMENT HAS MISSING REQUIRED PACKAGES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Configurable OpenCV preprocessing / enhancement operations.

All functions accept BGR or single-channel uint8 images and return uint8 images.
The order of operations is explicit: pass a list of steps to ``apply_preprocess``.
No operation is enabled by default; every scenario should validate its recipe on
its own validation set instead of assuming "more enhancement" is better.
"""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np


def _check_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image, got dtype={arr.dtype}")
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D grayscale or 3D BGR image, got shape={arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise ValueError(f"Expected 1, 3 or 4 channels, got shape={arr.shape}")
    if arr.size == 0:
        raise ValueError("Empty image")
    return arr


def _to_gray(image: np.ndarray) -> np.ndarray:
    arr = _check_uint8(image)
    if arr.ndim == 2:
        return arr.copy()
    if arr.shape[2] == 1:
        return arr[..., 0].copy()
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)


def _keeps_channels(image: np.ndarray) -> np.ndarray:
    """Convert BGRA to BGR for operations that only handle 1/3 channels."""
    arr = _check_uint8(image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[..., 0].copy()
    return arr


def gamma_correct(image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """Apply gamma correction.

    ``gamma > 1`` darkens midtones, ``gamma < 1`` brightens midtones.  Implemented
    with a 256-entry LUT so it works for grayscale and BGR images and is fast.
    """
    arr = _keeps_channels(image)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    lut = np.power(np.arange(256, dtype=np.float32) / 255.0, float(gamma)) * 255.0
    lut = np.clip(lut + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(arr, lut)


def white_balance_gray_world(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Simple gray-world white balance for BGR images.

    ``strength`` in [0, 1] blends between identity and full correction.  This is a
    *heuristic*: on dominated-color surfaces it can remove genuine color cues (for
    example a real stain).  Do not enable it blindly for color-defect inspection.
    """
    arr = _keeps_channels(image)
    if arr.ndim != 3:
        return arr.copy()
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    x = arr.astype(np.float32)
    means = x.reshape(-1, 3).mean(axis=0)
    target = float(means.mean())
    gains = np.ones(3, dtype=np.float32)
    for c in range(3):
        if means[c] > 1e-6:
            gains[c] = target / means[c]
    gains = 1.0 + (gains - 1.0) * float(strength)
    out = np.clip(x * gains[None, None, :], 0, 255).astype(np.uint8)
    return out


def clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization.

    For color images, only the L channel of CIELAB is enhanced to reduce color
    shifts.  High ``clip_limit`` / very small tiles amplify noise and texture.
    """
    arr = _keeps_channels(image)
    if clip_limit <= 0:
        raise ValueError("clip_limit must be > 0")
    tile = (int(tile_grid_size[0]), int(tile_grid_size[1]))
    if len(tile) != 2 or tile[0] <= 0 or tile[1] <= 0:
        raise ValueError("tile_grid_size must contain two positive ints")
    operator = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile)
    if arr.ndim == 2:
        return operator.apply(arr)
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    merged = cv2.merge((operator.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def gaussian_blur(image: np.ndarray, ksize: int = 3, sigma: float = 0.0) -> np.ndarray:
    """Light Gaussian smoothing; ksize must be odd. Large kernels blur small defects."""
    arr = _keeps_channels(image)
    k = int(ksize)
    if k < 1 or k % 2 == 0:
        raise ValueError("ksize must be a positive odd integer")
    return cv2.GaussianBlur(arr, (k, k), sigmaX=float(sigma))


def median_blur(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter, useful for impulse (salt-and-pepper) noise."""
    arr = _keeps_channels(image)
    k = int(ksize)
    if k < 3 or k % 2 == 0:
        raise ValueError("ksize must be an odd integer >= 3")
    return cv2.medianBlur(arr, k)


def bilateral_filter(
    image: np.ndarray,
    d: int = 7,
    sigma_color: float = 35.0,
    sigma_space: float = 35.0,
) -> np.ndarray:
    """Edge-preserving bilateral smoothing. May create halos if too strong."""
    arr = _keeps_channels(image)
    if d < 1:
        raise ValueError("d must be >= 1")
    return cv2.bilateralFilter(arr, int(d), float(sigma_color), float(sigma_space))


def non_local_means(
    image: np.ndarray,
    h: float = 7.0,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray:
    """Non-local means denoising (slower, optional; not in the default recipe)."""
    arr = _keeps_channels(image)
    tw = int(template_window_size)
    sw = int(search_window_size)
    if tw < 3 or tw % 2 == 0 or sw < 3 or sw % 2 == 0:
        raise ValueError("template/search window sizes must be odd integers >= 3")
    if arr.ndim == 2:
        return cv2.fastNlMeansDenoising(arr, None, float(h), tw, sw)
    return cv2.fastNlMeansDenoisingColored(arr, None, float(h), float(h), tw, sw)


def unsharp_mask(image: np.ndarray, amount: float = 1.0, radius: float = 1.0) -> np.ndarray:
    """Unsharp masking: original + amount * (original - Gaussian blur)."""
    arr = _keeps_channels(image)
    if amount < 0 or radius <= 0:
        raise ValueError("amount must be >= 0 and radius > 0")
    blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=float(radius))
    sharpened = arr.astype(np.float32) + float(amount) * (arr.astype(np.float32) - blurred.astype(np.float32))
    return np.clip(sharpened + 0.5, 0, 255).astype(np.uint8)


PreprocessFn = Callable[..., np.ndarray]

PREPROCESS_REGISTRY: dict[str, PreprocessFn] = {
    "gamma": gamma_correct,
    "white_balance": white_balance_gray_world,
    "clahe": clahe,
    "gaussian": gaussian_blur,
    "median": median_blur,
    "bilateral": bilateral_filter,
    "nlm": non_local_means,
    "unsharp": unsharp_mask,
}


def apply_preprocess(image: np.ndarray, steps: list[dict[str, Any]] | None) -> np.ndarray:
    """Apply a recipe in order.

    Example (YAML-friendly)::

        [{"name": "gamma", "gamma": 1.15},
         {"name": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]}]

    Unknown step names or mismatched keyword arguments raise a clear error instead
    of silently ignoring a configuration mistake.
    """
    out = _check_uint8(image).copy()
    if not steps:
        return out
    if not isinstance(steps, list):
        raise TypeError("preprocess steps must be a list of mappings")
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or "name" not in step:
            raise ValueError(f"preprocess step #{index} must be a mapping with a 'name' key")
        name = str(step["name"])
        if name not in PREPROCESS_REGISTRY:
            known = ", ".join(sorted(PREPROCESS_REGISTRY))
            raise ValueError(f"Unknown preprocess step '{name}' at index {index}; known: {known}")
        params = {key: value for key, value in step.items() if key != "name"}
        if "tile_grid_size" in params and isinstance(params["tile_grid_size"], list):
            params["tile_grid_size"] = tuple(params["tile_grid_size"])
        try:
            out = PREPROCESS_REGISTRY[name](out, **params)
        except TypeError as exc:
            raise ValueError(f"Invalid parameters for preprocess step '{name}' at index {index}: {exc}") from exc
    return out

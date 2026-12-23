"""Feature-based registration and template matching.

SIFT / ORB work in the observed OpenCV build. SURF is exposed as an optional
backend and raises a clear RuntimeError when the build lacks xfeatures2d/nonfree.
Feature matching is for *known templates / registration*, not for discovering
arbitrary unknown defects — YOLO is used for defect detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .geometry import to_gray


@dataclass
class FeatureMatchResult:
    method: str
    keypoints_template: int
    keypoints_scene: int
    good_matches: int
    inliers: int
    inlier_ratio: float
    homography: list[list[float]] | None
    success: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "keypoints_template": int(self.keypoints_template),
            "keypoints_scene": int(self.keypoints_scene),
            "good_matches": int(self.good_matches),
            "inliers": int(self.inliers),
            "inlier_ratio": float(self.inlier_ratio),
            "homography": self.homography,
            "success": bool(self.success),
        }


def available_feature_methods() -> dict[str, bool]:
    """Report which feature backends this OpenCV build exposes."""
    return {
        "sift": hasattr(cv2, "SIFT_create"),
        "orb": hasattr(cv2, "ORB_create"),
        "surf": bool(
            getattr(cv2, "xfeatures2d", None) is not None
            and hasattr(cv2.xfeatures2d, "SURF_create")
        ),
    }


def _create_detector(
    method: str,
    max_features: int,
    hessian_threshold: float,
) -> tuple[Any, int, str]:
    name = method.strip().lower()
    if name == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("This OpenCV build has no cv2.SIFT_create")
        return cv2.SIFT_create(nfeatures=int(max_features)), cv2.NORM_L2, "sift"
    if name == "orb":
        if not hasattr(cv2, "ORB_create"):
            raise RuntimeError("This OpenCV build has no cv2.ORB_create")
        return cv2.ORB_create(nfeatures=int(max_features)), cv2.NORM_HAMMING, "orb"
    if name == "surf":
        xfeatures = getattr(cv2, "xfeatures2d", None)
        constructor = getattr(xfeatures, "SURF_create", None) if xfeatures is not None else None
        if constructor is None:
            raise RuntimeError(
                "SURF is unavailable in this OpenCV build (no cv2.xfeatures2d.SURF_create). "
                "Use 'sift' or 'orb' instead; SURF is optional and is not required by GVision."
            )
        return constructor(hessianThreshold=float(hessian_threshold)), cv2.NORM_L2, "surf"
    raise ValueError(f"Unknown feature method '{method}'. Available: sift, orb, surf (optional)")


def match_features(
    template: np.ndarray,
    scene: np.ndarray,
    method: str = "sift",
    ratio: float = 0.75,
    ransac_reproj_threshold: float = 5.0,
    max_features: int = 4000,
    min_inliers: int = 8,
    hessian_threshold: float = 400.0,
    return_details: bool = False,
):
    """Detect, match and geometrically verify features between a template and scene.

    Pipeline: detectAndCompute -> BFMatcher.knnMatch(k=2) -> Lowe ratio test ->
    cv2.findHomography(RANSAC). ``success`` requires at least ``min_inliers``
    RANSAC inliers, not merely a homography matrix.

    With ``return_details=True`` returns ``(result, details)``; details holds
    keypoints, filtered inlier matches and images for visualisation.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be in (0, 1)")
    if ransac_reproj_threshold <= 0:
        raise ValueError("ransac_reproj_threshold must be > 0")
    normalized_method = method.strip().lower()
    gray_template = to_gray(template)
    gray_scene = to_gray(scene)

    detector, norm_type, name = _create_detector(normalized_method, max_features, hessian_threshold)
    kp_template, desc_template = detector.detectAndCompute(gray_template, None)
    kp_scene, desc_scene = detector.detectAndCompute(gray_scene, None)

    kp_template = list(kp_template) if kp_template is not None else []
    kp_scene = list(kp_scene) if kp_scene is not None else []
    good: list[cv2.DMatch] = []
    inlier_matches: list[cv2.DMatch] = []
    inlier_mask_bool = np.zeros(0, dtype=bool)
    homography: np.ndarray | None = None

    if desc_template is not None and desc_scene is not None and len(desc_template) > 0 and len(desc_scene) > 0:
        if desc_template.dtype != np.float32 and norm_type != cv2.NORM_HAMMING:
            desc_template = desc_template.astype(np.float32)
            desc_scene = desc_scene.astype(np.float32)
        matcher = cv2.BFMatcher(norm_type)
        try:
            knn = matcher.knnMatch(desc_template, desc_scene, k=2)
        except cv2.error:
            knn = []
        for pair in knn:
            if len(pair) == 2:
                m, n = pair
                if m.distance < ratio * n.distance:
                    good.append(m)
        if len(good) >= 4:
            src = np.float32([kp_template[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_scene[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, float(ransac_reproj_threshold))
            if inlier_mask is not None:
                inlier_mask_bool = inlier_mask.ravel().astype(bool)
                inlier_matches = [m for m, keep in zip(good, inlier_mask_bool) if keep]

    inliers = len(inlier_matches)
    result = FeatureMatchResult(
        method=name,
        keypoints_template=len(kp_template),
        keypoints_scene=len(kp_scene),
        good_matches=len(good),
        inliers=inliers,
        inlier_ratio=(inliers / len(good)) if good else 0.0,
        homography=homography.tolist() if homography is not None else None,
        success=bool(homography is not None and inliers >= int(min_inliers)),
    )

    if return_details:
        details = {
            "template": template,
            "scene": scene,
            "gray_template": gray_template,
            "gray_scene": gray_scene,
            "kp_template": kp_template,
            "kp_scene": kp_scene,
            "good_matches": good,
            "inlier_matches": inlier_matches,
            "inlier_mask": inlier_mask_bool,
        }
        return result, details
    return result


def draw_feature_matches(details: dict[str, Any], max_matches: int = 30) -> np.ndarray:
    """Draw RANSAC-inlier correspondences between template and scene."""
    selected = list(details.get("inlier_matches", []))[: int(max_matches)]
    return cv2.drawMatches(
        details["template"],
        details["kp_template"],
        details["scene"],
        details["kp_scene"],
        selected,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def template_match(
    scene: np.ndarray,
    template: np.ndarray,
    method: int = cv2.TM_CCOEFF_NORMED,
) -> dict[str, Any]:
    """Fixed-scale/fixed-rotation normalized template match.

    Returns the best top-left/bottom-right location in ``scene`` and a score.
    For TM_CCOEFF_NORMED the score is in [-1, 1], higher is better. It is not
    rotation/scale invariant; use feature matching for those cases.
    """
    scene_gray = to_gray(scene)
    template_gray = to_gray(template)
    if template_gray.shape[0] > scene_gray.shape[0] or template_gray.shape[1] > scene_gray.shape[1]:
        raise ValueError("Template must not be larger than scene")
    response = cv2.matchTemplate(scene_gray, template_gray, int(method))
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(response)
    if method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        top_left = min_loc
        raw = float(min_val)
        score = float(1.0 - min_val) if method == cv2.TM_SQDIFF_NORMED else float(-min_val)
    else:
        top_left = max_loc
        raw = float(max_val)
        score = raw
    h, w = template_gray.shape[:2]
    return {
        "top_left": [int(top_left[0]), int(top_left[1])],
        "bottom_right": [int(top_left[0] + w), int(top_left[1] + h)],
        "score": score,
        "raw_value": raw,
    }

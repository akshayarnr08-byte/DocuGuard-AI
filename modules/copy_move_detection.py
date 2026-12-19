"""Heuristic copy-move detection using OpenCV ORB keypoint matching."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

import config


def _count_coherent_matches(
    match_pairs: list[tuple[tuple[float, float], tuple[float, float], float]],
    displacement_tolerance: float = 15.0,
) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """Filter matches that share a consistent spatial shift vector with another match."""
    if len(match_pairs) < 2:
        return []

    displacements = np.array(
        [[q[0] - p[0], q[1] - p[1]] for p, q, _ in match_pairs],
        dtype=np.float32,
    )
    coherent = []
    for idx, pair in enumerate(match_pairs):
        vec = displacements[idx]
        # Account for either (dx, dy) or (-dx, -dy) ordering
        diff_same = np.linalg.norm(displacements - vec, axis=1)
        diff_rev = np.linalg.norm(displacements + vec, axis=1)
        neighbors = int(np.sum((diff_same <= displacement_tolerance) | (diff_rev <= displacement_tolerance)))
        if neighbors >= 2:  # Current match + at least one neighboring coherent match
            coherent.append(pair)
    return coherent


def detect_copy_move(
    image: Image.Image | np.ndarray,
    max_features: int = config.ORB_MAX_FEATURES,
    distance_threshold: float = config.COPY_MOVE_DISTANCE_THRESHOLD,
    min_spatial_shift: float = config.COPY_MOVE_MIN_SPATIAL_SHIFT,
    target_size: tuple[int, int] | None = config.ANALYSIS_SIZE,
) -> dict[str, Any]:
    """Identify potentially duplicated regions using ORB keypoint self-matching.

    Args:
        image: Input PIL image or RGB uint8 numpy array.
        max_features: Maximum ORB keypoints to detect.
        distance_threshold: Maximum Hamming descriptor distance for a candidate match.
        min_spatial_shift: Minimum Euclidean distance (pixels) between matched points.
        target_size: Optional standardized (width, height) for analysis.

    Returns:
        Dictionary with match counts, visualization image, and heuristic caveat.
    """
    if isinstance(image, Image.Image):
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        rgb = image.copy()
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    else:
        raise TypeError("image must be a PIL.Image.Image or numpy.ndarray.")

    if target_size is not None and (rgb.shape[1], rgb.shape[0]) != target_size:
        rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    keypoints_count = len(keypoints) if keypoints is not None else 0
    candidate_pairs: list[tuple[tuple[float, float], tuple[float, float], float]] = []

    if descriptors is not None and keypoints_count >= 4:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        k_neighbors = min(5, keypoints_count)
        knn_matches = matcher.knnMatch(descriptors, descriptors, k=k_neighbors)

        seen_pairs: set[tuple[int, int]] = set()
        for match_list in knn_matches:
            for m in match_list:
                if m.queryIdx == m.trainIdx:
                    continue
                if m.distance > distance_threshold:
                    continue

                pair_key = (min(m.queryIdx, m.trainIdx), max(m.queryIdx, m.trainIdx))
                if pair_key in seen_pairs:
                    continue

                pt1 = keypoints[m.queryIdx].pt
                pt2 = keypoints[m.trainIdx].pt
                spatial_dist = float(np.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1]))
                if spatial_dist < min_spatial_shift:
                    continue

                seen_pairs.add(pair_key)
                candidate_pairs.append((pt1, pt2, float(m.distance)))

    # Sort best matches first (lowest descriptor distance)
    candidate_pairs.sort(key=lambda item: item[2])
    coherent_pairs = _count_coherent_matches(candidate_pairs)

    # Prefer coherent matches for drawing if available, otherwise top candidate matches
    display_pairs = (
        coherent_pairs[: config.COPY_MOVE_MAX_DISPLAY_MATCHES]
        if coherent_pairs
        else candidate_pairs[: config.COPY_MOVE_MAX_DISPLAY_MATCHES]
    )

    annotated_rgb = rgb.copy()
    for pt1, pt2, _ in display_pairs:
        p1 = (int(round(pt1[0])), int(round(pt1[1])))
        p2 = (int(round(pt2[0])), int(round(pt2[1])))
        cv2.circle(annotated_rgb, p1, 5, (37, 99, 235), 2)
        cv2.circle(annotated_rgb, p2, 5, (239, 68, 68), 2)
        cv2.line(annotated_rgb, p1, p2, (245, 158, 11), 1)

    match_count = len(candidate_pairs)
    coherent_count = len(coherent_pairs)
    suspicious_detected = (
        coherent_count >= 4 or match_count >= config.COPY_MOVE_SUSPICIOUS_THRESHOLD
    )

    if match_count == 0:
        status_message = "No suspicious non-local ORB keypoint matches were detected."
    elif suspicious_detected:
        status_message = (
            f"Detected {match_count} non-local ORB matches ({coherent_count} spatially "
            "coherent), suggesting possible repeated visual patterns or duplicated regions."
        )
    else:
        status_message = (
            f"Detected {match_count} isolated ORB matches ({coherent_count} spatially "
            "coherent), below the strong duplication threshold."
        )

    heuristic_warning = (
        "Heuristic Notice: ORB-based copy-move detection searches for visually similar "
        "local features across different parts of the page. In document images, repeating "
        "fonts, table grid lines, checkboxes, logos, or identical characters frequently "
        "trigger false positives."
    )

    return {
        "keypoints_count": keypoints_count,
        "match_count": match_count,
        "coherent_match_count": coherent_count,
        "suspicious_detected": suspicious_detected,
        "annotated_image": annotated_rgb,
        "matches_summary": [
            {
                "pt1": (round(p1[0], 1), round(p1[1], 1)),
                "pt2": (round(p2[0], 1), round(p2[1], 1)),
                "descriptor_distance": round(dist, 2),
            }
            for p1, p2, dist in display_pairs[:10]
        ],
        "status_message": status_message,
        "heuristic_warning": heuristic_warning,
    }

"""HPatches geometry metrics and OpenCV homography estimation."""

import cv2
import numpy as np

THRESHOLDS = (1, 3, 5)
METRICS = (
    "homography_auc", "homography_success_rate",
    "matching_precision_macro", "matching_precision_micro",
)
RANSAC = {
    "method": "cv2.RANSAC",
    "reprojection_threshold_px": 3.0,
    "max_iterations": 10000,
    "confidence": 0.999,
    "seed": 2026
}


def project(points, H):
    p = np.column_stack((points, np.ones(len(points)))) @ H.T
    valid = np.isfinite(p).all(axis=1) & (np.abs(p[:, 2]) > 1e-12)
    out = np.full((len(points), 2), np.inf)
    out[valid] = p[valid, :2] / p[valid, 2, None]
    return out


def auc(errors, threshold):
    errors = np.sort(np.asarray(errors, dtype=float))
    recall = np.arange(1, len(errors) + 1, dtype=float) / len(errors)
    errors = np.r_[0., errors]
    recall = np.r_[0., recall]
    idx = np.searchsorted(errors, threshold, side="right")
    x = np.r_[errors[:idx], threshold]
    y = np.r_[recall[:idx], recall[idx - 1]]
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2) / threshold)


def validate_prediction(pred, pair):
    if pred.get("pair_id") != pair["pair_id"]:
        raise ValueError("Prediction pair order/ID mismatch")
    pts = []
    for name in ("keypoints0", "keypoints1"):
        p = np.asarray(pred[name], dtype=np.float64)
        if p.size == 0:
            p = p.reshape(0, 2)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError(f"Invalid {name}: {pair['pair_id']}")
        pts.append(p)
    raw = np.asarray(pred["matches"])
    if raw.size == 0:
        raw = raw.reshape(0, 2)
    if raw.ndim != 2 or raw.shape[1] != 2 or (
            raw.size and (not np.issubdtype(raw.dtype, np.integer))):
        raise ValueError("Matches must be integer Nx2 indices")
    raw = raw.astype(np.int64)
    for i in (0, 1):
        if len(raw) and ((raw[:, i] < 0).any() or
                         (raw[:, i] >= len(pts[i])).any()
                         or len(np.unique(raw[:, i])) != len(raw)):
            raise ValueError("Out-of-range or non-bijective matches")
    scores = np.asarray(pred["scores"], dtype=float)
    if scores.shape != (len(raw), ) or not np.isfinite(scores).all() or (
            scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid match confidence scores")
    return pts[0], pts[1], raw


def score_pair(pred, pair):
    k0, k1, matches = validate_prediction(pred, pair)
    p0 = k0[matches[:, 0]]
    p1 = k1[matches[:, 1]]
    H = np.array(pair["H_0to1"])
    # Forward transfer error in the ORIGINAL second image pixels.
    distance = np.linalg.norm(project(p0, H) - p1, axis=1)
    correct = {
        str(t): int(np.count_nonzero(distance <= t))
        for t in THRESHOLDS
    }
    error = float("inf")
    inliers = 0
    status = "insufficient_matches"
    if len(matches) >= 4:
        cv2.setRNGSeed(RANSAC["seed"])
        estimated, inlier = cv2.findHomography(
            p0,
            p1,
            cv2.RANSAC,
            RANSAC["reprojection_threshold_px"],
            maxIters=RANSAC["max_iterations"],
            confidence=RANSAC["confidence"])
        if estimated is not None and np.isfinite(estimated).all() and abs(
                np.linalg.det(estimated)) > 1e-12:
            w, h = pair["image0"]["size"]
            corners = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
            error = float(
                np.linalg.norm(project(corners, estimated) -
                               project(corners, H),
                               axis=1).mean())
            status = "ok" if np.isfinite(error) else "invalid_projection"
            inliers = int(inlier.sum()) if inlier is not None else 0
        else:
            status = "homography_failed"
    return {
        "pair_id": pair["pair_id"],
        "group": pair["group"],
        "num_keypoints0": len(k0),
        "num_keypoints1": len(k1),
        "num_matches": len(matches),
        "correct_matches": correct,
        "precision": {
            str(t): correct[str(t)] / len(matches) if len(matches) else 0.0
            for t in THRESHOLDS
        },
        "homography_corner_error_px": error if np.isfinite(error) else None,
        "ransac_inliers": inliers,
        "status": status
    }


def aggregate(rows):
    if not rows:
        raise ValueError("No pairs to aggregate")
    errors = [
        r["homography_corner_error_px"]
        if r["homography_corner_error_px"] is not None else float("inf")
        for r in rows
    ]
    total = sum(r["num_matches"] for r in rows)
    return {
        "num_pairs": len(rows),
        "zero_match_pairs": sum(r["num_matches"] == 0 for r in rows),
        "homography_estimation_failures":
        sum(r["status"] != "ok" for r in rows),
        "mean_matches_per_pair": total / len(rows),
        "matching_precision_macro": {
            str(t): float(np.mean([r["precision"][str(t)] for r in rows]))
            for t in THRESHOLDS
        },
        "matching_precision_micro": {
            str(t):
            sum(r["correct_matches"][str(t)]
                for r in rows) / total if total else 0.0
            for t in THRESHOLDS
        },
        "homography_success_rate": {
            str(t): float(np.mean(np.asarray(errors) <= t))
            for t in THRESHOLDS
        },
        "homography_auc": {
            str(t): auc(errors, t)
            for t in THRESHOLDS
        }
    }

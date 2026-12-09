"""相对深度和相对逆深度需要在各自的数值域逐图拟合尺度与偏移，再用米制深度计算 AbsRel 和 δ1。"""

import numpy as np


def score(prediction, target, mask, kind, min_depth=0.6, max_depth=350.0):
    """Score valid pixels in metres, aligning only relative representations."""
    target = target.squeeze()
    mask = mask.squeeze()
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("Prediction, target and mask must use the same image grid")
    valid = (
        mask.astype(bool)
        & np.isfinite(target)
        & (target >= min_depth)
        & (target <= max_depth)
    )
    gt = target[valid].astype(np.float64)
    raw = prediction[valid].astype(np.float64)
    if not len(gt) or not np.isfinite(raw).all():
        raise ValueError("No valid target pixels or nonfinite model prediction")
    if kind == "metric_depth":
        depth = raw.clip(min_depth, max_depth)
    else:
        if kind not in {"relative_inverse_depth", "relative_depth"}:
            raise ValueError(f"Unknown depth representation: {kind}")
        inverse = kind == "relative_inverse_depth"
        reference = 1 / gt if inverse else gt
        centered = raw - raw.mean()
        variance = np.dot(centered, centered)
        scale = (
            np.dot(centered, reference - reference.mean()) / variance
            if variance
            else 0.0
        )
        aligned = scale * centered + reference.mean()
        depth = (
            1 / aligned.clip(1 / max_depth, 1 / min_depth)
            if inverse
            else aligned.clip(min_depth, max_depth)
        )
    error = depth - gt
    return {
        "abs_rel": np.mean(np.abs(error) / gt),
        "delta1": np.mean(np.maximum(depth / gt, gt / depth) < 1.25),
    }

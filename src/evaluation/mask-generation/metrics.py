"""Original mask benchmark scoring rules, independent of the inference runtime."""
import json
import math
from collections import defaultdict


def binary_iou(prediction, truth):
    import numpy as np
    prediction, truth = np.asarray(prediction, dtype=bool), np.asarray(truth, dtype=bool)
    if prediction.shape != truth.shape or not prediction.size:
        raise ValueError(f"Mask shape mismatch/empty arrays: {prediction.shape}, {truth.shape}")
    union = np.count_nonzero(prediction | truth)
    return float(np.count_nonzero(prediction & truth) / union) if union else 1.0


def canonical_rle(rle):
    from pycocotools import mask as masks
    if isinstance(rle, str):
        rle = json.loads(rle)
    rle = dict(rle)
    h, w = rle["size"]
    if isinstance(rle["counts"], list):
        rle = masks.frPyObjects(rle, h, w)
    elif isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    return rle


def instance_set_iou(predictions, truths):
    """One-to-one matching, with zero for every unmatched instance."""
    import numpy as np
    from pycocotools import mask as masks
    from scipy.optimize import linear_sum_assignment
    if not predictions and not truths:
        return 1.0
    if not predictions or not truths:
        return 0.0
    p, g = list(map(canonical_rle, predictions)), list(map(canonical_rle, truths))
    shapes = {tuple(x["size"]) for x in p + g}
    if len(shapes) != 1:
        raise ValueError("Instance masks must have the same image shape")
    values = masks.iou(p, g, [0] * len(g))
    rows, columns = linear_sum_assignment(-values)
    return float(np.sum(values[rows, columns]) / max(len(p), len(g)))


def score_pairs(records):
    """Consume matched prediction/GT records; reject duplicate sample IDs.

Each record contains sample_id, prediction, truth. A single mask pair may be
NumPy arrays or COCO RLE dictionaries; lists denote instance sets. Optional
group denotes a video object (average frames first). Dataset readers own the
complete membership checks; no sample is silently skipped here.
"""
    from pycocotools import mask as masks
    seen, groups = set(), defaultdict(lambda: [0.0, 0])
    for record in records:
        key = str(record["sample_id"])
        if key in seen:
            raise ValueError(f"Duplicate prediction/GT pair: {key}")
        seen.add(key)
        p, g = record["prediction"], record["truth"]
        if isinstance(p, list) and isinstance(g, list):
            value = instance_set_iou(p, g)
        else:
            if isinstance(p, dict):
                p = masks.decode(canonical_rle(p))
            if isinstance(g, dict):
                g = masks.decode(canonical_rle(g))
            value = binary_iou(p, g)
        group = str(record.get("group", key))
        groups[group][0] += value
        groups[group][1] += 1
    if not groups:
        raise ValueError("No ground-truth/prediction pairs were evaluated")
    value = math.fsum(total / count for total, count in groups.values()) / len(groups)
    return {"miou": value, "units": len(groups), "mask_pairs": len(seen)}

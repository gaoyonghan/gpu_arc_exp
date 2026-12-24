"""Decode a batch into the existing per-sample ranked prediction contract."""
from functools import partial
from importlib import import_module

import torch


def format_ranked(scores, indices):
    return [[{"class_id": i, "score": s} for i, s in zip(ids, values, strict=True)]
            for ids, values in zip(indices.tolist(), scores.tolist(), strict=True)]


def topk(scores, k=5):
    values, ids = scores.topk(min(k, scores.size(-1)), dim=-1)
    return format_ranked(values, ids)


def rank_binary_threshold(scores, k=5, threshold=0.5):
    first = (scores[:, 1] >= threshold).long()
    ids = torch.stack((first, 1 - first), dim=1)[:, :k]
    return format_ranked(scores.gather(1, ids), ids)


def multilabel_predictions(scores, threshold, inclusive=True):
    # Each class has its own threshold decision. A sample may have no labels.
    if isinstance(threshold, list):
        if len(threshold) != scores.size(-1):
            raise ValueError('Expected one threshold per class')
        threshold = scores.new_tensor(threshold)
    predictions = []
    for sample in scores:
        indices = torch.where(sample >= threshold if inclusive else sample > threshold)[0]
        predictions.append(format_ranked(sample[indices][None], indices[None])[0])
    return predictions


def suppress_dense_boxes(outputs, confidence, iou, num_classes):
    """[B, 4+C, N] decoded xywh and probabilities → one xyxy/conf/class tensor per image."""
    non_max_suppression = import_module("ultralytics.utils.nms").non_max_suppression

    return non_max_suppression(outputs, conf_thres=confidence, iou_thres=iou, nc=num_classes)


def best_detection(detections, empty_class):
    predictions = []
    for boxes in detections:
        if len(boxes):
            best = boxes[boxes[:, 4].argmax()]
            label, score = int(best[5]), float(best[4])
        else:
            label, score = empty_class, 0.0
        predictions.append([{"class_id": label, "score": score}])
    return predictions


def topk_per_head(outputs, k=5):
    by_head = {name: topk(scores, k) for name, scores in outputs.items()}
    return [dict(zip(by_head, sample, strict=True)) for sample in zip(*by_head.values(), strict=True)]


OPERATIONS = {
    "suppress_dense_boxes": suppress_dense_boxes, "best_detection": best_detection,
    "class_slice": lambda scores, start, count: scores.narrow(-1, start, count),
    "select_axis": lambda scores, dim, index: scores.select(dim, index),
    "group_classes": lambda scores, group_size: scores.unflatten(-1, (-1, group_size)),
    "expected_score": lambda scores, values: (scores @ scores.new_tensor(values)).tolist(),
    "select_output": lambda out, field: out[field], "topk": topk,
    "softmax": lambda scores: scores.softmax(dim=-1),
    "sigmoid": lambda scores: scores.sigmoid(),
    "multilabel_predictions": multilabel_predictions,
    "binary_sigmoid": lambda out: out.squeeze(-1).sigmoid().float(),
    "expand_binary": lambda p: torch.stack((1 - p, p), dim=1),
    "rank_binary_threshold": rank_binary_threshold,
    "reorder_class_columns": lambda scores, indices: scores[:, indices],
    "select_named_heads": lambda out, names: {name: out[name] for name in names},
    "topk_per_head": topk_per_head,
}


def build_postprocessor(steps):
    operations = [partial(OPERATIONS[s['type']], **s.get('kwargs', {})) for s in steps if s.get('enabled', True)]

    def decode(output):
        for operation in operations:
            output = operation(output)
        return output

    return decode

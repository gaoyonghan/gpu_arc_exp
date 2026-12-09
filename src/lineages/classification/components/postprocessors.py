"""Decode a batch into the existing per-sample ranked prediction contract."""

from functools import partial

import torch


def format_ranked(scores, indices):
    return [
        [{"class_id": i, "score": s} for i, s in zip(ids, values, strict=True)]
        for ids, values in zip(indices.tolist(), scores.tolist(), strict=True)
    ]


def topk(scores, k):
    values, ids = scores.topk(min(k, scores.size(-1)), dim=-1)
    return format_ranked(values, ids)


def rank_binary_threshold(scores, k, threshold=0.5):
    first = (scores[:, 1] >= threshold).long()
    ids = torch.stack((first, 1 - first), dim=1)[:, :k]
    return format_ranked(scores.gather(1, ids), ids)


def topk_per_head(outputs, k):
    by_head = {name: topk(scores, k) for name, scores in outputs.items()}
    return [
        dict(zip(by_head, sample, strict=True))
        for sample in zip(*by_head.values(), strict=True)
    ]


OPERATIONS = {
    "select_output": lambda out, k, field: out[field],
    "topk": topk,
    "binary_sigmoid": lambda out, k: out.squeeze(-1).sigmoid().float(),
    "expand_binary": lambda p, k: torch.stack((1 - p, p), dim=1),
    "rank_binary_threshold": rank_binary_threshold,
    "reorder_class_columns": lambda scores, k, indices: scores[:, indices],
    "select_named_heads": lambda out, k, names: {name: out[name] for name in names},
    "topk_per_head": topk_per_head,
}


def build_postprocessor(steps):
    operations = [
        partial(OPERATIONS[s["type"]], **s.get("kwargs", {}))
        for s in steps
        if s.get("enabled", True)
    ]

    def decode(output, top_k):
        for operation in operations:
            output = operation(output, top_k)
        return output

    return decode

"""Decode a batch into the existing per-sample ranked prediction contract."""
from functools import partial

import torch
from torch.nn import functional as F


def format_ranked(scores, indices):
    return [[{"class_id": i, "score": s} for i, s in zip(ids, values, strict=True)]
            for ids, values in zip(indices.tolist(), scores.tolist(), strict=True)]


def topk(scores, k):
    values, ids = scores.topk(min(k, scores.size(-1)), dim=-1)
    return format_ranked(values, ids)


def build_mobileclip_postprocessor(classifier):
    def decode(features, top_k):
        logits = 100.0 * F.normalize(features, dim=-1) @ classifier
        return topk(logits, top_k)

    return decode


def rank_binary_threshold(scores, k, threshold=0.5):
    first = (scores[:, 1] >= threshold).long()
    ids = torch.stack((first, 1 - first), dim=1)[:, :k]
    return format_ranked(scores.gather(1, ids), ids)


def topk_per_head(outputs, k):
    by_head = {name: topk(scores, k) for name, scores in outputs.items()}
    return [dict(zip(by_head, sample, strict=True)) for sample in zip(*by_head.values(), strict=True)]


def mapped_imagenet1k_topk(scores, k, native_ids):
    mapped = [(index, native_id) for index, native_id in enumerate(native_ids) if native_id is not None]
    class_ids, columns = zip(*mapped, strict=True)
    column_tensor = torch.tensor(columns, device=scores.device, dtype=torch.long)
    restricted = scores.index_select(1, column_tensor)
    values, positions = restricted.topk(min(k, len(columns)), dim=-1)
    lookup = torch.tensor(class_ids, device=scores.device, dtype=torch.long)
    return format_ranked(values, lookup[positions])


def group_logsumexp(scores, k, groups):
    return torch.stack([torch.logsumexp(scores[:, ids], dim=1) for ids in groups], dim=1)


def map_class_ids(ranked, k, native_to_target):
    return [[{**item, "class_id": native_to_target[item["class_id"]]} for item in row]
            for row in ranked]


OPERATIONS = {
    "group_logsumexp": group_logsumexp,
    "map_class_ids": map_class_ids,
    "mapped_imagenet1k_topk": mapped_imagenet1k_topk,
    "select_output": lambda out, k, field: out[field], "topk": topk,
    "softmax": lambda scores, k: scores.float().softmax(dim=-1),
    "sigmoid": lambda scores, k: scores.sigmoid(),
    "select_class_score": lambda scores, k, index: scores[:, index],
    "binary_sigmoid": lambda out, k: out.squeeze(-1).sigmoid().float(),
    "expand_binary": lambda p, k: torch.stack((1 - p, p), dim=1),
    "rank_binary_threshold": rank_binary_threshold,
    "reorder_class_columns": lambda scores, k, indices: scores[:, indices],
    "select_named_heads": lambda out, k, names: {name: out[name] for name in names},
    "topk_per_head": topk_per_head,
}


def build_postprocessor(steps):
    operations = [partial(OPERATIONS[s['type']], **s.get('kwargs', {})) for s in steps if s.get('enabled', True)]

    def decode(output, top_k):
        for operation in operations:
            output = operation(output, top_k)
        return output

    return decode

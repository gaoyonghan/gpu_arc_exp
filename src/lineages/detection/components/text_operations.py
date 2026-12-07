import re
from typing import Any, Iterable, Sequence
from importlib.util import find_spec

# ONNX-only environments execute the NumPy operations without installing PyTorch.
if find_spec("torch") is not None:
    import torch


def dino_label(value: str) -> str:
    return " ".join(value.replace("_", " ").replace("(", " ").replace(")", " ").split()).lower()


def build_grounding_caption(categories: Sequence[dict[str, Any]]):
    caption = ""
    all_spans = []
    for category in categories:
        spans = []
        for word in dino_label(category["name"]).split():
            if caption:
                caption += " "
            start = len(caption)
            caption += word
            spans.append((start, len(caption)))
        caption += " ."
        all_spans.append(spans)
    return caption, all_spans


def grounding_positive_map(tokenizer, caption, spans, width, device):

    encoded = tokenizer(
        caption,
        add_special_tokens=True,
        truncation=True,
        max_length=width,
        return_offsets_mapping=True,
    )
    positive_map = torch.zeros((len(spans), width), dtype=torch.float32, device=device)
    for category_index, category_spans in enumerate(spans):
        for token_index, (token_start, token_end) in enumerate(encoded["offset_mapping"][:width]):
            if token_end > token_start and any(
                token_start < end and token_end > start for start, end in category_spans
            ):
                positive_map[category_index, token_index] = 1.0
    sums = positive_map.sum(dim=1, keepdim=True)
    if (sums == 0).any():
        raise RuntimeError("Grounding DINO 类别提示词被截断，无法构造官方 positive-map")
    return positive_map / sums


def batches(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def canonicalize_label(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9- ]", " ", value)
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"-+", "-", value)
    return value.strip()

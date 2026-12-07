import re
from typing import Any, Iterable, Sequence
import torch


PROMPT_TEMPLATES = (
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
)


def batches(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def canonicalize_label(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9- ]", " ", value)
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"-+", "-", value)
    return value.strip()


def prepare_owl_queries(tokenizer, model, categories, device, chunk_size=256):
    backbone = model.owlv2 if hasattr(model, "owlv2") else model.owlvit
    ensemble = []
    for template in PROMPT_TEMPLATES:
        prompts = [canonicalize_label(template.format(category["name"])) for category in categories]
        embeddings = []
        for prompt_batch in batches(prompts, chunk_size):
            tokens = tokenizer(
                list(prompt_batch),
                padding="max_length",
                max_length=16,
                truncation=True,
                return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            with torch.inference_mode():
                features = backbone.get_text_features(**tokens)
                # New Transformers wraps the projected tensor in ModelOutput.
                if not isinstance(features, torch.Tensor):
                    features = features.pooler_output
                if not isinstance(features, torch.Tensor):
                    raise TypeError("Expected projected text features to be a Tensor")
                embeddings.append(features)
        ensemble.append(torch.cat(embeddings, dim=0))
    return ensemble


def score_templates(model, query_ensemble, pixel_values):
    """Encode each image once; accumulate template logits without stacking them."""
    with torch.inference_mode():
        feature_map, _ = model.image_embedder(pixel_values)
        batch_size, grid_height, grid_width, hidden_dim = feature_map.shape
        image_features = feature_map.reshape(batch_size, grid_height * grid_width, hidden_dim)
        pred_boxes = model.box_predictor(image_features, feature_map)
        logits_sum = None
        for query_embeddings in query_ensemble:
            queries = query_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
            logits, _ = model.class_predictor(image_features, queries, query_mask=None)
            logits_sum = logits.float() if logits_sum is None else logits_sum + logits.float()
        return logits_sum / len(query_ensemble), pred_boxes

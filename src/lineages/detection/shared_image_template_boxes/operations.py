import math
import re
from typing import Any, Iterable, Sequence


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


def prepare_owl_queries(processor, model, categories, device, chunk_size=256):
    import torch

    backbone = model.owlv2 if hasattr(model, "owlv2") else model.owlvit
    ensemble = []
    for template in PROMPT_TEMPLATES:
        prompts = [canonicalize_label(template.format(category["name"])) for category in categories]
        embeddings = []
        for prompt_batch in batches(prompts, chunk_size):
            tokens = processor.tokenizer(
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


def scenic_resize_with_pad(images, target_size):
    """PyTorch equivalent of Scenic ResizeWithPad(size, pad_value=0.0)."""
    import numpy as np
    import torch
    import torch.nn.functional as functional

    padded = []
    for image in images:
        width, height = image.size
        ratio = max(height / target_size, width / target_size)
        fit_height = int(min(height / ratio, target_size))
        fit_width = int(min(width / ratio, target_size))
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        resized = functional.interpolate(
            pixels.unsqueeze(0),
            size=(fit_height, fit_width),
            mode="bilinear",
            align_corners=False,
            antialias=False,
        )[0]
        canvas = torch.zeros((3, target_size, target_size), dtype=torch.float32)
        canvas[:, :fit_height, :fit_width] = resized
        padded.append(canvas.permute(1, 2, 0).numpy())
    return padded


def owl_topk_predictions(probabilities, pred_boxes, records, category_ids, max_detections):
    """Match Scenic: global top-k, unpad cxcywh, then convert to LVIS xywh."""
    import torch

    result = []
    probabilities = probabilities.float()
    for batch_index, record in enumerate(records):
        scores, indexes = torch.topk(
            probabilities[batch_index].flatten(),
            min(max_detections, probabilities[batch_index].numel()),
        )
        class_count = probabilities.shape[-1]
        box_indexes = torch.div(indexes, class_count, rounding_mode="floor")
        labels = indexes.remainder(class_count)
        boxes = pred_boxes[batch_index][box_indexes].float()
        width, height = int(record["width"]), int(record["height"])
        padded_size = max(width, height)
        fractions = boxes.new_tensor([
            width / padded_size, height / padded_size,
            width / padded_size, height / padded_size,
        ]) + 1e-6
        boxes = torch.clamp(boxes / fractions, 0.0, 1.0)
        rows = []
        for box, score, label in zip(boxes.cpu().tolist(), scores.cpu().tolist(), labels.cpu().tolist()):
            cx, cy, box_width, box_height = [float(value) for value in box]
            if box_width <= 0 or box_height <= 0 or not math.isfinite(float(score)):
                continue
            rows.append({
                "image_id": int(record["id"]),
                "category_id": int(category_ids[int(label)]),
                "bbox": [
                    (cx - box_width / 2) * width,
                    (cy - box_height / 2) * height,
                    box_width * width,
                    box_height * height,
                ],
                "score": float(score),
            })
        result.append(rows)
    return result


def infer_owl_batch(processor, model, query_ensemble, images, records, category_ids, dtype, device, max_detections):
    import torch

    size = processor.image_processor.size
    if isinstance(size, (list, tuple)):
        target_size = int(size[0])
    else:
        target_size = int(size.get("height", size.get("shortest_edge")))
    padded_images = scenic_resize_with_pad(images, target_size)
    image_kwargs = {
        "images": padded_images,
        "return_tensors": "pt",
        "do_resize": False,
        "do_rescale": False,
    }
    if hasattr(model, "owlv2"):
        image_kwargs["do_pad"] = False
    inputs = processor.image_processor(**image_kwargs)
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
    logits, pred_boxes = score_templates(model, query_ensemble, pixel_values)
    return owl_topk_predictions(logits.sigmoid(), pred_boxes, records, category_ids, max_detections)


def score_templates(model, query_ensemble, pixel_values):
    """Encode each image once; accumulate template logits without stacking them."""
    import torch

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

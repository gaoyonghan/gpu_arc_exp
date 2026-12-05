"""MX publisher inference operations for OWL, Grounding DINO and OmDet."""


import re
import math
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


def grounding_positive_map(processor, caption, spans, width, device):
    import torch

    encoded = processor.tokenizer(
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


def move_inputs(inputs, device, dtype):
    import torch

    moved = {}
    for key, value in inputs.items():
        if not isinstance(value, torch.Tensor):
            moved[key] = value
        elif key == "pixel_values":
            moved[key] = value.to(device=device, dtype=dtype)
        else:
            moved[key] = value.to(device=device)
    return moved


def xyxy_predictions(image_id, boxes, scores, labels, category_ids, width, height):
    predictions = []
    for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        x1 = min(max(float(box[0]), 0.0), float(width))
        y1 = min(max(float(box[1]), 0.0), float(height))
        x2 = min(max(float(box[2]), 0.0), float(width))
        y2 = min(max(float(box[3]), 0.0), float(height))
        box_width, box_height = x2 - x1, y2 - y1
        if box_width <= 0 or box_height <= 0 or not math.isfinite(float(score)):
            continue
        predictions.append({
            "image_id": int(image_id),
            "category_id": int(category_ids[int(label)]),
            "bbox": [x1, y1, box_width, box_height],
            "score": float(score),
        })
    return predictions


def topk_xyxy(probabilities, pred_boxes, records, category_ids, max_detections):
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
        cx, cy, width, height = boxes.unbind(-1)
        boxes = torch.stack((cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2), -1)
        scale = boxes.new_tensor([record["width"], record["height"], record["width"], record["height"]])
        result.append(xyxy_predictions(
            record["id"], boxes.mul(scale).cpu(), scores.cpu(), labels.cpu(),
            category_ids, record["width"], record["height"],
        ))
    return result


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
        probabilities = torch.sigmoid(logits_sum / len(query_ensemble))
    return owl_topk_predictions(
        probabilities, pred_boxes, records, category_ids, max_detections
    )


def decode_dino(processor, outputs, records, caption, spans, category_ids, max_detections):
    positive_map = grounding_positive_map(
        processor, caption, spans, outputs.logits.shape[-1], outputs.logits.device
    )
    probabilities = outputs.logits.float().sigmoid() @ positive_map.T
    return topk_xyxy(probabilities, outputs.pred_boxes, records, category_ids, max_detections)


def decode_omdet(processor, outputs, records, labels, postprocess_labels, category_ids, max_detections):
    import torch

    target_sizes = [(record["height"], record["width"]) for record in records]
    results = processor.post_process_grounded_object_detection(
        outputs,
        text_labels=postprocess_labels,
        threshold=0.0,
        nms_threshold=0.5,
        target_sizes=target_sizes,
        max_num_det=max_detections,
    )
    label_to_index = {label: index for index, label in enumerate(labels)}
    predictions = []
    for record, result in zip(records, results):
        raw_labels = result.get("labels", result.get("classes"))
        if raw_labels is None:
            raise RuntimeError("OmDet 后处理未返回 labels/classes")
        if isinstance(raw_labels, torch.Tensor):
            label_indexes = raw_labels.cpu()
        else:
            label_indexes = torch.tensor([label_to_index[str(label)] for label in raw_labels])
        predictions.append(xyxy_predictions(
            record["id"], result["boxes"].cpu(), result["scores"].cpu(), label_indexes,
            category_ids, record["width"], record["height"],
        ))
    return predictions


def load_model(spec, model_path, dtype, device):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor_kwargs = {}
    if spec["family"] == "grounding_dino":
        processor_kwargs["use_fast"] = True
    elif spec["family"] == "omdet":
        processor_kwargs["use_fast"] = False
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, **processor_kwargs)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=dtype,
        trust_remote_code=False,
    )
    model.to(device).eval()
    return processor, model

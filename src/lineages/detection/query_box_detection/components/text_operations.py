import math
from typing import Any, Sequence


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
    import torch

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


def decode_dino(processor, outputs, records, caption, spans, category_ids, max_detections):
    positive_map = grounding_positive_map(
        processor.tokenizer, caption, spans, outputs.logits.shape[-1], outputs.logits.device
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

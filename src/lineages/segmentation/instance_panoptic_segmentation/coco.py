import numpy as np
from pycocotools import mask as mask_api
from torch.nn.functional import interpolate


def encode_mask(mask):
    rle = mask_api.encode(np.asfortranarray(mask, dtype=np.uint8))
    return dict(rle, counts=rle["counts"].decode("ascii")), int(mask_api.area(rle))


def encode_instance(mask, category, confidence):
    segmentation, area = encode_mask(mask)
    return {
        "category_id": int(category),
        "segmentation": segmentation,
        "area": area,
        "score": float(confidence),
    }


def universal_instances(outputs, size, category_map, thing_ids):
    logits = outputs.class_queries_logits[0].float()
    query_count = logits.shape[0]
    probabilities = logits.softmax(-1)[:, :-1]
    class_count = probabilities.shape[1]
    confidences, indices = probabilities.flatten().topk(query_count, sorted=False)
    labels = indices % class_count
    queries = indices // class_count
    masks = interpolate(
        outputs.masks_queries_logits.float(),
        size=size,
        mode="bilinear",
        align_corners=False,
    )[0, queries]
    foregrounds = masks > 0
    pixel_confidences = (masks.sigmoid() * foregrounds).flatten(1).sum(1)
    confidences *= pixel_confidences / (foregrounds.flatten(1).sum(1) + 1e-6)
    items = []
    for label, score, foreground in zip(
        labels.tolist(), confidences.tolist(), foregrounds.cpu().numpy(), strict=True
    ):
        category = category_map[label]
        if category in thing_ids and foreground.any():
            items.append(encode_instance(foreground, category, score))
    return items


def rf_detr_instances(output, size, *, processor, thing_ids, **options):
    result = processor.post_process_instance_segmentation(
        output, target_sizes=[size], return_binary_maps=True, **options
    )[0]
    segments = result["segments_info"]
    if not segments:
        return []
    return [
        encode_instance(mask.cpu().numpy(), item["label_id"], item["score"])
        for item, mask in zip(segments, result["segmentation"], strict=True)
        if item["label_id"] in thing_ids
    ]

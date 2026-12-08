import numpy as np
import torch
from torch.nn.functional import interpolate

from .coco import encode_instance, universal_instances


def project_panoptic(raw, shape, category_map, instances):
    semantic = np.full(shape, 255, dtype=np.uint8)
    partitions = np.asarray(raw["segmentation"].cpu())
    partition_ids = np.zeros(shape, dtype=np.int32)
    segments = []
    for segment in raw["segments_info"]:
        category = category_map.get(int(segment["label_id"]))
        if category is None:
            continue
        pixels = partitions == segment["id"]
        semantic[pixels] = category
        partition_ids[pixels] = len(segments) + 1
        metadata = {"id": len(segments) + 1, "category_id": category}
        if "score" in segment:
            metadata["score"] = float(segment["score"])
        segments.append(metadata)
    return {
        "mask": semantic,
        "segment_ids": partition_ids,
        "segments_info": segments,
        "instances": instances,
    }


def detr_instances(outputs, size, thing_ids):
    height, width = size
    probabilities = outputs.logits[0].double().softmax(-1)[:, :-1]
    confidences, labels = probabilities.max(-1)
    boxes = outputs.pred_boxes[0].double().tolist()
    masks = outputs.pred_masks[0].float().cpu()
    rows = []
    for label, score, box, mask in zip(
        labels.tolist(), confidences.tolist(), boxes, masks, strict=True
    ):
        if label not in thing_ids:
            continue
        center_x, center_y, box_width, box_height = box
        x0, x1 = np.clip(
            [(center_x - box_width / 2) * width, (center_x + box_width / 2) * width],
            0,
            width,
        )
        y0, y1 = np.clip(
            [
                (center_y - box_height / 2) * height,
                (center_y + box_height / 2) * height,
            ],
            0,
            height,
        )
        if x1 <= x0 or y1 <= y0:
            continue
        binary = (
            interpolate(
                mask[None, None], size=size, mode="bilinear", align_corners=False
            )[0, 0].numpy()
            > 0
        )
        if binary.any():
            rows.append(encode_instance(binary, label, score))
    return rows


def compute_panoptic(outputs, size, options, stuff):
    from transformers.models.mask2former.image_processing_mask2former import (
        compute_segments,
        remove_low_and_no_objects,
    )

    class_logits = outputs.class_queries_logits[0].float()
    probabilities = interpolate(
        outputs.masks_queries_logits.float(),
        size=size,
        mode="bilinear",
        align_corners=False,
    )[0].sigmoid()
    scores, labels = class_logits.softmax(-1).max(-1)
    probabilities, scores, labels = remove_low_and_no_objects(
        probabilities, scores, labels, options["threshold"], class_logits.shape[-1] - 1
    )
    if not len(probabilities):
        return {"segmentation": torch.full(size, -1), "segments_info": []}
    partitions, segments = compute_segments(
        mask_probs=probabilities,
        pred_scores=scores,
        pred_labels=labels,
        mask_threshold=options["mask_threshold"],
        overlap_mask_area_threshold=options["overlap_mask_area_threshold"],
        label_ids_to_fuse=stuff,
        target_size=None,
    )
    return {"segmentation": partitions, "segments_info": segments}


def stuff_labels(category_map, thing_ids):
    return {
        label for label, category in category_map.items() if category not in thing_ids
    }


def eomt_panoptic(output, size, *, processor, category_map, thing_ids, **options):
    result = processor.post_process_panoptic_segmentation(
        output,
        target_sizes=[size],
        stuff_classes=sorted(stuff_labels(category_map, thing_ids)),
        **options,
    )[0]
    regions = result["segmentation"].cpu().numpy()
    instances = [
        encode_instance(
            regions == item["id"], category_map[item["label_id"]], item["score"]
        )
        for item in result["segments_info"]
        if category_map[item["label_id"]] in thing_ids and "score" in item
    ]
    return project_panoptic(result, size, category_map, instances)


def detr_panoptic(output, size, *, processor, category_map, thing_ids):
    result = processor.post_process_panoptic_segmentation(output, target_sizes=[size])[
        0
    ]
    instances = detr_instances(output, size, thing_ids)
    return project_panoptic(result, size, category_map, instances)


def universal_panoptic(output, size, *, category_map, thing_ids, **options):
    result = compute_panoptic(
        output, size, options, stuff_labels(category_map, thing_ids)
    )
    instances = universal_instances(output, size, category_map, thing_ids)
    return project_panoptic(result, size, category_map, instances)

"""SuperPoint feature extraction and descriptor matching."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F


def extract(detector, image, max_keypoints):
    detector.keypoint_decoder.max_keypoints = max_keypoints
    outputs = detector(pixel_values=image, return_dict=True)
    keep = outputs.mask[0].bool()
    height, width = image.shape[-2:]
    points = torch.round(outputs.keypoints[0, keep] * image.new_tensor([width, height]))
    return SimpleNamespace(
        keypoints=points,
        descriptors=outputs.descriptors[0, keep],
        detection_scores=outputs.scores[0, keep],
    )


def mutual_nearest_neighbor(first, second):
    if min(len(first.descriptors), len(second.descriptors)) == 0:
        return (
            torch.empty((0, 2), dtype=torch.long, device=first.descriptors.device),
            first.descriptors.new_empty((0,)),
        )
    a = F.normalize(first.descriptors, p=2, dim=-1)
    b = F.normalize(second.descriptors, p=2, dim=-1)
    similarity = a @ b.T
    nearest1 = similarity.argmax(dim=1)
    nearest0 = similarity.argmax(dim=0)
    source = torch.arange(len(a), device=a.device)
    source = source[nearest0[nearest1] == source]
    destination = nearest1[source]
    scores = (similarity[source, destination].clamp(-1, 1) + 1) / 2
    return torch.stack((source, destination), dim=-1), scores


def detector_settings(model):
    config = model.config
    return {
        "color": "PIL grayscale replicated to RGB after resize; float32 [0,1]",
        "nms_radius": config.nms_radius,
        "detection_threshold": config.keypoint_threshold,
        "border_removal_distance": config.border_removal_distance,
    }

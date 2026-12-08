"""YOLOX document detectors: fit to a canvas, run the network, then decode."""
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch

from . import postprocessors as post, preprocessors as pre


def yolox_pafpn(package, network):
    ctor = import_module(f'{package}.yolox.yolo_pafpn').YOLOPAFPN
    return ctor(network['depth'], network['width'], in_channels=network['in_channels'], act=network['act'])


def yolox_head(package, network):
    ctor = import_module(f'{package}.yolox.yolo_head').YOLOXHead
    return ctor(len(network['labels']), network['width'], in_channels=network['in_channels'], act=network['act'])


def assemble_yolox(package, pyramid, head, *, batch_norm_eps):
    model = import_module(f'{package}.yolox.yolox').YOLOX(pyramid, head)
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eps = batch_norm_eps
    return model


NETWORK_PARTS = {fn.__name__: fn for fn in (yolox_pafpn, yolox_head, assemble_yolox)}


def prepare(images, *, config, device):
    image, = images
    pixels = torch.from_numpy(np.array(image)).to(device)
    hw = pixels.shape[:2]
    canvas = config['size']
    chw = pre.layout(pixels).float()
    resized = pre.resize(chw, pre.resize_hw(hw, canvas=canvas), backend='torch')
    padded, _ = pre.pad(resized.clamp(0, 255), canvas, value=config['pad_value'])
    if padded.max() <= 1:
        padded = padded * 255
    return padded.unsqueeze(0), (hw, canvas)


def decode(raw, geometry, threshold, *, recipe, labels):
    hw, size = geometry
    cfg = SimpleNamespace(**recipe['parameters'], size=size, labels=labels, num_classes=len(labels))
    cls_score, labels = post.best_per_query(raw[:, 5:5 + cfg.num_classes])
    scores = post.combine_objectness(cls_score, raw[:, 4])
    keep = scores >= cfg.conf_thresh
    boxes = post.convert_boxes(raw[keep, :4], source='cxcywh', target='xyxy')
    scores, labels = scores[keep], labels[keep]
    indices = post.class_nms(boxes, scores, labels, cfg.iou_thresh, agnostic=cfg.class_agnostic)
    scores, labels = scores[indices], labels[indices]
    size = raw.new_tensor(hw)
    gain = (raw.new_tensor(cfg.size) / size).min()
    boxes = post.clip_xyxy(boxes[indices] / gain, hw)
    keep = ((boxes[:, 2:] - boxes[:, :2]) > cfg.min_bbox_size).all(dim=1)
    cutoff = getattr(cfg, recipe['score_threshold'])
    if isinstance(cutoff, dict):
        cutoff = post.index_thresholds(labels, cfg.labels, cutoff)
    keep &= scores > cutoff
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    # Reading-order rounding is defined in normalized coordinates.
    if cfg.normalize_boxes:
        boxes = boxes / raw.new_tensor((hw[1], hw[0], hw[1], hw[0]))
    boxes, scores, labels = (v.detach().cpu().numpy() for v in (boxes, scores, labels))
    if 'reading_order' in recipe:
        order = post.reorder_groups(boxes, labels, cfg.labels, recipe['reading_order'])
        boxes, scores, labels = boxes[order], scores[order], labels[order]
    if cfg.normalize_boxes:
        boxes *= np.asarray((hw[1], hw[0], hw[1], hw[0]))
    keep = scores >= threshold
    return [post.detection_rows(boxes[keep], scores[keep], labels[keep])]

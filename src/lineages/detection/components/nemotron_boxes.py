"""YOLOX document detectors: fit to a canvas, run the network, then decode."""
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch

from .postprocessors import index_thresholds
from .registry import bind_slots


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


def bind_canvas_images(config):
    return bind_slots('preprocess', config['operations'], {
        'layout': (1, ()), 'size': (1, ('canvas',)), 'resize': (2, ()),
        'clip': (1, ()), 'pad': (2, ()),
    })


def prepare(images, *, config, operations, device):
    image, = images
    pixels = torch.from_numpy(np.array(image)).to(device)
    hw = pixels.shape[:2]
    chw = operations['layout'](pixels).float()
    resized = operations['resize'](chw, operations['size'](hw, canvas=config['size']))
    padded, _ = operations['pad'](operations['clip'](resized), config['size'])
    if padded.max() <= 1:
        padded = padded * 255
    return padded.unsqueeze(0), (hw, padded.shape[-2:])


def bind_yolox_boxes(config):
    slots = {
        'select': (1, ()), 'combine': (2, ()), 'initial_filter': (1, ()),
        'convert': (1, ()), 'nms': (3, ()), 'clip': (2, ()),
        'class_filter': (2, ()), 'request_filter': (2, ()), 'format': (3, ()),
    }
    if 'reading_order' in config['operations']:
        slots['reading_order'] = (3, ())
    return bind_slots('postprocess', config['operations'], slots)

def decode(raw, geometry, threshold, *, recipe, labels, operations):
    hw, size = geometry
    cfg = SimpleNamespace(**recipe['parameters'], size=size, labels=labels, num_classes=len(labels))
    cls_score, labels = operations['select'](raw[:, 5:5 + cfg.num_classes])
    scores = operations['combine'](cls_score, raw[:, 4])
    keep = operations['initial_filter'](scores)
    boxes = operations['convert'](raw[keep, :4])
    scores, labels = scores[keep], labels[keep]
    indices = operations['nms'](boxes, scores, labels)
    scores, labels = scores[indices], labels[indices]
    size = raw.new_tensor(hw)
    gain = (raw.new_tensor(cfg.size) / size).min()
    boxes = operations['clip'](boxes[indices] / gain, hw)
    keep = ((boxes[:, 2:] - boxes[:, :2]) > cfg.min_bbox_size).all(dim=1)
    cutoff = getattr(cfg, recipe['score_threshold'])
    if isinstance(cutoff, dict):
        cutoff = index_thresholds(labels, cfg.labels, cutoff)
    keep &= operations['class_filter'](scores, cutoff)
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    # Reading-order rounding is defined in normalized coordinates.
    if cfg.normalize_boxes:
        boxes = boxes / raw.new_tensor((hw[1], hw[0], hw[1], hw[0]))
    boxes, scores, labels = (v.detach().cpu().numpy() for v in (boxes, scores, labels))
    if 'reading_order' in operations:
        order = operations['reading_order'](boxes, labels, cfg.labels)
        boxes, scores, labels = boxes[order], scores[order], labels[order]
    if cfg.normalize_boxes:
        boxes *= np.asarray((hw[1], hw[0], hw[1], hw[0]))
    keep = operations['request_filter'](scores, threshold)
    return [operations['format'](boxes[keep], scores[keep], labels[keep])]

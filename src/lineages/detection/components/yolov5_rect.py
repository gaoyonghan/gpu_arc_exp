"""YOLOv5 rectangular batches: image transforms, one native forward, decoded boxes."""
import numpy as np
import torch
from yolov5.models.common import DetectMultiBackend

from . import loaders
from .registry import bind_slots
from yolov5.models.common import Bottleneck, C3, Concat, Conv, SPPF
from yolov5.models.yolo import Detect, DetectionModel

def load_rect_detector(weights, device, recipe):

    nn = torch.nn
    modules = [set, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d,
               nn.MaxPool2d, nn.Upsample, Bottleneck, C3, Concat, Conv, SPPF, Detect, DetectionModel]
    def load(path):
        with torch.serialization.safe_globals(modules):
            return DetectMultiBackend(path, device=device, fp16=recipe['half'] and device.type == 'cuda')
    return loaders.restore_serialized_module(load, weights, expected_sha256=recipe['sha256'])


def bind_rect_images(config):
    return bind_slots('preprocess', config['operations'], {
        'canvas': (3, ()), 'size': (1, ('canvas',)), 'downsample': (2, ()),
        'upsample': (2, ()), 'letterbox': (2, ()), 'layout': (1, ()),
        'stack': (1, ('dtype', 'device')), 'rescale': (1, ()),
    })


def prepare_batch(images, model, cfg, operations):
    sizes = [(image.height, image.width) for image in images]
    side = cfg['size']
    canvas = operations['canvas'](sizes, side, int(model.stride))
    frames, geometry = [], []
    for image, (h, w) in zip(images, sizes, strict=True):
        pixels = np.asarray(image)
        rh, rw = operations['size']((h, w), canvas=(side, side))
        if side != max(h, w):
            resize = operations['downsample' if side < max(h, w) else 'upsample']
            pixels = resize(pixels, (rh, rw))
        pixels, transform = operations['letterbox'](pixels, canvas)
        frames.append(operations['layout'](pixels))
        geometry.append(((h, w), rh / h, transform.ratio_pad[1]))
    dtype = torch.float16 if model.fp16 else torch.float32
    tensor = operations['stack'](frames, dtype=dtype, device=model.device)
    return operations['rescale'](tensor), geometry


def bind_rect_boxes(config):
    return bind_slots('postprocess', config['operations'], {
        'filter': (2, ()), 'combine': (2, ()), 'select': (2, ()),
        'convert': (1, ()), 'rank': (1, ()), 'nms': (3, ()),
        'restore': (3, ()), 'clip': (2, ()), 'round': (2, ()), 'format': (3, ()),
    })


def decode_image(raw, geometry, threshold, cfg, operations):
    original, gain, pad = geometry
    candidates = raw[operations['filter'](raw[:, 4], threshold)]
    probabilities = operations['combine'](candidates[:, 5:], candidates[:, 4:5])
    scores, ids, labels = operations['select'](probabilities, threshold)
    boxes = operations['convert'](candidates[:, :4])[ids].float()
    scores = scores.float()
    ranked = operations['rank'](scores)[:cfg['max_candidates']]
    boxes, scores, labels = boxes[ranked], scores[ranked], labels[ranked]
    keep = operations['nms'](boxes, scores, labels)[:cfg['max_det']]
    boxes = operations['clip'](operations['restore'](boxes[keep], gain, pad), original)
    boxes, scores = operations['round'](boxes, scores[keep])
    return operations['format'](boxes, scores, labels[keep].tolist())


def decode_batch(raw, geometry, threshold, cfg, operations):
    predictions = raw[0] if isinstance(raw, (tuple, list)) else raw
    return [decode_image(rows, transform, threshold, cfg, operations)
            for rows, transform in zip(predictions, geometry, strict=True)]

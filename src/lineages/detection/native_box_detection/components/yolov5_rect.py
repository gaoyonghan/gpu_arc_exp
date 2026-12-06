"""YOLOv5 rectangular batches: image transforms, one native forward, decoded boxes."""
import numpy as np
import torch
from yolov5.models.common import DetectMultiBackend

from ...components import loaders, postprocessors as post, preprocessors as pre
from ...components.predictors import forward
from .rectangular import RectangularBatches


def load_rect_detector(weights, device, recipe):
    from yolov5.models.common import Bottleneck, C3, Concat, Conv, SPPF
    from yolov5.models.yolo import Detect, DetectionModel

    nn = torch.nn
    modules = [set, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d,
               nn.MaxPool2d, nn.Upsample, Bottleneck, C3, Concat, Conv, SPPF, Detect, DetectionModel]
    def load(path):
        with torch.serialization.safe_globals(modules):
            return DetectMultiBackend(path, device=device, fp16=recipe['half'] and device.type == 'cuda')
    return loaders.restore_serialized_module(load, weights, expected_sha256=recipe['sha256'])


def prepare_batch(images, model, cfg):
    sizes = [(image.height, image.width) for image in images]
    side = cfg['size']
    canvas = pre.rect_batch_hw(sizes, side, int(model.stride), cfg['stride_padding'])
    frames, geometry = [], []
    for image, (h, w) in zip(images, sizes, strict=True):
        pixels = np.asarray(image)
        rh, rw = pre.resize_hw((h, w), canvas=(side, side), rounding=cfg['rounding'], cap_canvas=False)
        if side != max(h, w):
            interpolation = cfg['downsample'] if side < max(h, w) else cfg['upsample']
            pixels = pre.resize(pixels, (rh, rw), backend='cv2', interpolation=interpolation)
        pixels, transform = pre.letterbox(pixels, canvas, scaleup=False, value=cfg['pad_value'])
        frames.append(pre.layout(pixels))
        geometry.append(((h, w), rh / h, transform.ratio_pad[1]))
    dtype = torch.float16 if model.fp16 else torch.float32
    tensor = pre.stack(frames, dtype=dtype, device=model.device)
    return pre.rescale(tensor, None, divisor=cfg['divisor']), geometry


def decode_image(raw, geometry, threshold, cfg):
    original, gain, pad = geometry
    candidates = raw[post.threshold_mask(raw[:, 4], threshold)]
    probabilities = post.combine_objectness(candidates[:, 5:], candidates[:, 4:5])
    scores, ids, labels = post.positive_candidates(probabilities, threshold, multi_label=cfg['multi_label'])
    boxes = post.convert_boxes(candidates[:, :4], source='cxcywh', target='xyxy')[ids].float()
    scores = scores.float()
    ranked = post.rank_indices(scores, descending=True, stable=False)[:cfg['max_candidates']]
    boxes, scores, labels = boxes[ranked], scores[ranked], labels[ranked]
    keep = post.class_nms(boxes, scores, labels, cfg['iou'], max_wh=cfg['class_offset'])[:cfg['max_det']]
    boxes = post.clip_xyxy(post.undo_letterbox(boxes[keep], gain, pad), original)
    boxes, scores = post.round_export(boxes, scores[keep])
    return post.detection_rows(boxes, scores, labels[keep].tolist())


class YoloV5RectBoxes(RectangularBatches):
    def __init__(self, weights, device, recipe):
        self.model = load_rect_detector(weights, device, recipe['checkpoint'])
        self.preprocess = recipe['preprocess']
        self.postprocess = recipe['postprocess']

    def predict_batch(self, images, threshold):
        tensor, geometry = prepare_batch(images, self.model, self.preprocess)
        raw = forward(self.model, tensor, augment=False)
        predictions = raw[0] if isinstance(raw, (tuple, list)) else raw
        return [decode_image(rows, transform, threshold, self.postprocess)
                for rows, transform in zip(predictions, geometry, strict=True)]

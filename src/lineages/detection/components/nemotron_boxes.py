"""YOLOX document detectors: fit to a canvas, run the network, then decode."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

from . import loaders, postprocessors as post, preprocessors as pre
from .predictors import forward
from numpy.core.multiarray import scalar


class NemotronBoxes:
    def __init__(self, model, config, device, recipe):
        self.model = model
        self.config = config
        self.device = device
        self.recipe = recipe

    @classmethod
    def from_record(cls, record, model_path, backend):
        options = record['options']
        root = Path(model_path).resolve()
        package = options['package']
        # The local publisher network imports sibling modules by package name.
        sys.path.insert(0, str(root))
        network = record['network']
        channels = network['in_channels']
        blocks = f'{package}.yolox'
        pyramid = import_module(f'{blocks}.yolo_pafpn').YOLOPAFPN(
            network['depth'], network['width'], in_channels=channels, act=network['act'])
        head = import_module(f'{blocks}.yolo_head').YOLOXHead(
            len(network['labels']), network['width'], in_channels=channels, act=network['act'])
        model = import_module(f'{blocks}.yolox').YOLOX(pyramid, head)
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eps = network['batch_norm_eps']
        config = SimpleNamespace(**record['preprocess'], **record['postprocess']['parameters'],
                                 labels=network['labels'], num_classes=len(network['labels']))
        # Publisher checkpoints include a NumPy float64 training statistic.
        with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype('float64'))]):
            state = loaders.read_checkpoint(root / package / record['weights']['file'])
        model = loaders.bind_state_dict(model, state[record['weights']['key']])
        return cls(model.eval().to(backend.device), config, backend.device, record['postprocess'])

    def prepare(self, images):
        pixels = torch.from_numpy(np.array(images[0])).to(self.device)
        hw = pixels.shape[:2]
        canvas = self.config.size
        chw = pre.layout(pixels).float()
        resized = pre.resize(chw, pre.resize_hw(hw, canvas=canvas), backend='torch')
        padded, _ = pre.pad(resized.clamp(0, 255), canvas, value=114)
        if padded.max() <= 1:
            padded = padded * 255
        return padded.unsqueeze(0), hw

    def forward(self, inputs):
        return forward(self.model, inputs)[0]

    def decode(self, raw, hw, threshold):
        cfg = self.config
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
        cutoff = getattr(cfg, self.recipe['score_threshold'])
        if isinstance(cutoff, dict):
            cutoff = post.index_thresholds(labels, cfg.labels, cutoff)
        keep &= scores > cutoff
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        # Reading-order rounding is defined in normalized coordinates.
        if cfg.normalize_boxes:
            boxes = boxes / raw.new_tensor((hw[1], hw[0], hw[1], hw[0]))
        boxes, scores, labels = (v.detach().cpu().numpy() for v in (boxes, scores, labels))
        if 'reading_order' in self.recipe:
            order = post.reorder_groups(boxes, labels, cfg.labels, self.recipe['reading_order'])
            boxes, scores, labels = boxes[order], scores[order], labels[order]
        if cfg.normalize_boxes:
            boxes *= np.asarray((hw[1], hw[0], hw[1], hw[0]))
        keep = scores >= threshold
        return [post.detection_rows(boxes[keep], scores[keep], labels[keep])]

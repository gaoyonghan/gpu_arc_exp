"""Predict with the publisher's standalone validation transforms and box exporter."""
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics.nn.autobackend import AutoBackend

from .rectangular import RectangularBatches

try:
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils import ops
    legacy_resize = False
except ImportError:  # ultralytics 8.0.43
    from ultralytics.yolo.data.augment import LetterBox
    from ultralytics.yolo.v8.detect.val import DetectionValidator
    from ultralytics.yolo.utils import ops
    legacy_resize = True


class ImageLetterBox(LetterBox):
    def _update_labels(self, metadata, ratio, padw, padh):
        # The transform already wrote the image's resize ratio and padding.
        return metadata


class UltraRectBoxes(RectangularBatches):
    def __init__(self, network, device, options, loader):
        self.model = AutoBackend(network, device=device, fp16=options.get('half', False)).eval()
        self.size = options['imgsz']
        variant = DetectionValidator
        if loader == 'yolov10':
            from ultralytics.models.yolov10.val import YOLOv10DetectionValidator
            variant = YOLOv10DetectionValidator
        # Only the publisher's postprocessor and exporter are used. They need
        # neither a dataset nor the evaluation constructor's output directory.
        self.decoder = object.__new__(variant)
        self.decoder.args = SimpleNamespace(task='detect', conf=0., iou=options['iou'],
                                            max_det=options['max_det'], single_cls=False, agnostic_nms=False)
        self.decoder.nc = len(self.model.names)
        self.decoder.class_map = range(self.decoder.nc)
        self.decoder.end2end = getattr(self.model, 'end2end', False)
        self.decoder.lb = []

    def preprocess(self, image, transform):
        pixels = np.asarray(image)
        h, w = pixels.shape[:2]
        gain = self.size / max(w, h)
        if gain != 1:
            interpolation = cv2.INTER_AREA if legacy_resize and gain < 1 else cv2.INTER_LINEAR
            width, height = math.ceil(w * gain), math.ceil(h * gain)
            if not legacy_resize:
                width, height = min(width, self.size), min(height, self.size)
            pixels = cv2.resize(pixels, (width, height), interpolation=interpolation)
        rh, rw = pixels.shape[:2]
        padded = transform({'img': pixels, 'ratio_pad': (rh / h, rw / w)})
        return padded['img'].transpose(2, 0, 1), padded['ratio_pad']

    def predict_batch(self, images, threshold):
        self.decoder.args.conf = threshold
        shape = self.batch_shape(images)
        transform = ImageLetterBox(new_shape=shape, scaleup=False)
        frames, geometry = zip(*(self.preprocess(image, transform) for image in images))
        tensor = torch.from_numpy(np.stack(frames)).to(self.model.device)
        tensor = tensor.half() if self.model.fp16 else tensor.float()
        raw = self.model(tensor / 255, augment=False)
        batches = []
        for image, gain_pad, pred in zip(images, geometry, self.decoder.postprocess(raw), strict=True):
            metadata = dict(im_file='image', imgsz=shape, ori_shape=(image.height, image.width), ratio_pad=gain_pad)
            self.decoder.jdict = []
            if isinstance(pred, dict):
                scaled = self.decoder.scale_preds(pred, metadata)
                self.decoder.pred_to_json(scaled, metadata)
            else:
                scaled = pred.clone()
                ops.scale_boxes(shape, scaled[:, :4], metadata['ori_shape'], ratio_pad=gain_pad)
                self.decoder.pred_to_json(scaled, Path('image'))
            batches.append(self.native_boxes(self.decoder.jdict))
        return batches

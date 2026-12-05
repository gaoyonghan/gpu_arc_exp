"""Standalone image prediction with the YOLOv5 7.x rectangular validation geometry."""
from pathlib import Path

import cv2
import numpy as np
import torch
from yolov5.models.common import DetectMultiBackend
from yolov5.utils.augmentations import letterbox
from yolov5.utils.general import non_max_suppression, scale_boxes
from yolov5.val import save_one_json


class YoloV5RectBoxes:
    def __init__(self, weights, device, options):
        self.model = DetectMultiBackend(str(weights), device=device,
                                        fp16=options.get('half', False) and device.type == 'cuda')
        self.size = options['imgsz']
        self.iou = options['iou']
        self.max_det = options['max_det']

    def order_inputs(self, records, inputs):
        records = sorted(records, key=lambda row: row.get("sort_key", row["file_name"]))
        ratios = []
        for row in records:
            with inputs.load(row) as image:
                ratios.append(image.height / image.width)
        return [records[i] for i in np.argsort(ratios)]

    def predict_batch(self, images, threshold):
        ratios = [image.height / image.width for image in images]
        extent = np.array([min(1, max(ratios)), min(1, 1 / min(ratios))])
        stride = self.model.stride
        shape = (np.ceil(extent * self.size / stride + 0.5).astype(int) * stride).tolist()
        frames, geometry = [], []
        for image in images:
            pixels = np.asarray(image)
            height, width = pixels.shape[:2]
            gain = self.size / max(height, width)
            if gain != 1:
                interp = cv2.INTER_LINEAR if gain > 1 else cv2.INTER_AREA
                pixels = cv2.resize(pixels, (int(width * gain), int(height * gain)), interpolation=interp)
            resized_h, resized_w = pixels.shape[:2]
            pixels, _, pad = letterbox(pixels, shape, auto=False, scaleup=False)
            geometry.append(((height, width), ((resized_h / height, resized_w / width), pad)))
            frames.append(pixels.transpose(2, 0, 1))
        tensor = torch.from_numpy(np.stack(frames)).to(self.model.device)
        tensor = tensor.half() if self.model.fp16 else tensor.float()
        outputs = self.model(tensor / 255, augment=False)
        predictions = non_max_suppression(outputs, threshold, self.iou, multi_label=True, max_det=self.max_det)
        batches = []
        for rows, (original, gain_pad) in zip(predictions, geometry, strict=True):
            scale_boxes(shape, rows[:, :4], original, gain_pad)
            exported = []
            save_one_json(rows, exported, Path('image'), range(len(self.model.names)))
            boxes = []
            for item in exported:
                x, y, width, height = item['bbox']
                boxes.append({'class_id': item['category_id'], 'score': item['score'],
                              'bbox_xyxy': [x, y, x + width, y + height]})
            batches.append(boxes)
        return batches

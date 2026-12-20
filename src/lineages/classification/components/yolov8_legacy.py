"""Open the project's fixed YOLOv8 classifier and reproduce its inference transforms."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_classifier(path, spec):
    directory = path.parent.parent / 'inference'
    manifest = directory / 'vendor_manifest.json'
    if digest(manifest) != spec['vendor_manifest_sha256']:
        raise ValueError('YOLOv8 vendor manifest checksum mismatch')
    vendor = directory / 'vendor'
    for filename, checksum in json.loads(manifest.read_text()).items():
        candidate = (vendor / filename).resolve()
        if vendor.resolve() not in candidate.parents or digest(candidate) != checksum:
            raise ValueError(f'YOLOv8 vendor checksum mismatch: {filename}')
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/arc-yolo')
    sys.path.insert(0, str(vendor))
    try:
        from ultralytics.nn.tasks import temporary_modules

        aliases = {'ultralytics.yolo.utils': 'ultralytics.utils',
                   'ultralytics.yolo.v8': 'ultralytics.models.yolo',
                   'ultralytics.yolo.data': 'ultralytics.data'}
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != spec['sha256']:
                raise ValueError('YOLOv8 classifier checkpoint checksum mismatch')
            stream.seek(0)
            with temporary_modules(aliases):
                checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
    finally:
        sys.path.remove(str(vendor))
    model = checkpoint.get('ema') or checkpoint['model']
    actual = [model.names[index] for index in range(len(model.names))]
    if actual != spec['labels'] or model.model[-1].linear.out_features != len(actual):
        raise ValueError('YOLOv8 classifier labels do not match its recipe')
    model.model[-1].forward = MethodType(classify_forward, model.model[-1])
    return {'module': model.float()}


def classify_forward(head, features):
    if isinstance(features, list):
        features = torch.cat(features, 1)
    return head.linear(head.drop(head.pool(head.conv(features)).flatten(1)))


def square_crop_resize(image, size):
    import cv2

    pixels = np.asarray(image)
    height, width = pixels.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return cv2.resize(pixels[top:top + side, left:left + side], (size, size),
                      interpolation=cv2.INTER_LINEAR)

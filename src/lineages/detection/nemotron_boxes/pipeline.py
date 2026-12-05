from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import torch


class NemotronBoxes:
    @classmethod
    def from_record(cls, record, model_path, backend):
        opts = record['options']
        root = Path(model_path).resolve()
        package = opts['package']
        weight = root / package / 'weights.pth'
        if not weight.is_file():
            raise FileNotFoundError(weight)
        sys.path.insert(0, str(root))
        config = import_module(f"{package}.{opts['config']}").Exp()
        config.device = str(backend.device)
        native = config.get_model()
        native.load_state_dict(torch.load(weight, map_location='cpu', weights_only=False)['model'], strict=True)
        instance = cls()
        model_module = import_module(f'{package}.model')
        instance.model = model_module.YoloXWrapper(native, config).eval().to(backend.device)
        instance.relative = config.normalize_boxes
        instance.native_decode = getattr(import_module(f'{package}.utils'), opts['decoder'])
        instance.threshold = getattr(instance.model, opts['native_threshold'])
        return instance

    def prepare(self, images):
        image = images[0]
        pixels = np.array(image)
        return (self.model.preprocess(pixels), pixels.shape), image.size

    def forward(self, inputs):
        return self.model(*inputs)[0]

    def decode(self, raw, size, threshold):
        boxes, labels, scores = self.native_decode(raw, self.threshold, self.model.labels)
        if self.relative:
            boxes *= np.array(size * 2)
        return [[{'bbox_xyxy': box.tolist(), 'class_id': int(label), 'score': float(score)}
                 for box, label, score in zip(boxes, labels, scores, strict=True) if score >= threshold]]

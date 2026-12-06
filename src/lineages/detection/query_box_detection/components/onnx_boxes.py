from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoImageProcessor


class OnnxDetrBoxes:
    @classmethod
    def from_record(cls, record, model_path, backend):
        root = Path(model_path)
        self = cls()
        self.processor = AutoImageProcessor.from_pretrained(root, local_files_only=True, use_fast=False)
        provider = None
        providers = ['CPUExecutionProvider']
        if backend.device_type == 'cuda':
            provider = next((p for p in ('CUDAExecutionProvider', 'MACAExecutionProvider')
                             if p in ort.get_available_providers()), None)
            if not provider:
                raise RuntimeError('No MX-compatible ONNX GPU provider')
            providers.insert(0, (provider, {'device_id': backend.device_index}))
        self.session = ort.InferenceSession(str(root / record['options']['weight']), providers=providers)
        if provider and provider not in self.session.get_providers():
            raise RuntimeError('Requested ONNX GPU provider did not initialize')
        self.inputs = {i.name: i for i in self.session.get_inputs()}
        mask = self.inputs.get('pixel_mask')
        if mask is not None and (mask.shape[-2:] != [64, 64] or mask.type != 'tensor(int64)'):
            raise ValueError('Unexpected mask signature for the Xenova DETR graph')
        return self

    def prepare(self, images):
        image = images[0]
        encoded = self.processor(images=image, return_tensors='np')
        feeds = {k: np.asarray(v) for k, v in encoded.items() if k in self.inputs}
        if 'pixel_mask' in self.inputs:
            feeds['pixel_mask'] = np.ones((1, 64, 64), dtype=np.int64)
        return feeds, image

    def forward(self, feeds):
        return self.session.run(None, feeds)

    def decode(self, values, image, threshold):
        logits, boxes = (next(v[0] for v in values if v.ndim == 3 and (v.shape[-1] == 4) == is_box)
                         for is_box in (False, True))
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        scores = probs[:, :-1].max(axis=-1)
        labels = probs[:, :-1].argmax(axis=-1)
        rows = []
        for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            if scores[index] < threshold:
                continue
            x,y,w,h = map(float,boxes[index])
            rows.append({'bbox_xyxy': [(x-w/2)*image.width,(y-h/2)*image.height,
                                       (x+w/2)*image.width,(y+h/2)*image.height],
                         'score': float(scores[index]), 'class_id': int(labels[index])})
        return [rows]

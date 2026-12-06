"""Run single-image YOLO graphs while preserving the task batch's image order."""
import numpy as np
import onnxruntime as ort
import torch

from ...components import loaders, predictors, preprocessors as pre
from .configured_yolo import decode_boxes


class OnnxYoloBoxes:
    def __init__(self, path, device, recipe):
        providers = ['CPUExecutionProvider']
        required = providers[0]
        if device.type == 'cuda':
            required = next((name for name in ('CUDAExecutionProvider', 'MACAExecutionProvider')
                             if name in ort.get_available_providers()), None)
            if required is None:
                raise RuntimeError('No ONNX GPU provider available; select cpu for CPU inference')
            providers.insert(0, (required, {'device_id': device.index or 0}))
        self.session = loaders.open_onnx_session(path, providers, required_provider=required)
        signature = loaders.read_graph_signature(self.session)
        (self.input_name, field), = signature['inputs'].items()
        batch, channels, height, width = field['shape']
        if (batch, channels) != (1, 3) or not all(isinstance(s, int) for s in (height, width)):
            raise ValueError(f'Expected a fixed 1×3×H×W graph input, got {field["shape"]}')
        self.canvas = (height, width)
        self.dtype = {'tensor(float16)': np.float16, 'tensor(float)': np.float32}[field['type']]
        self.recipe = recipe

    def predict_batch(self, images, threshold):
        results = []
        for image in images:
            frame, geom = pre.letterbox(np.asarray(image), self.canvas)
            pixels = pre.layout(frame)[None].astype(self.dtype) / self.dtype(255)
            raw, = predictors.run_graph(self.session, {self.input_name: pixels})
            gain = geom.ratio_pad[0][0]
            h, w = geom.original_hw
            ch, cw = self.canvas
            pad = (round((cw - w * gain) / 2 - 0.1), round((ch - h * gain) / 2 - 0.1))
            geometry = [(geom.original_hw, gain, pad)]
            results.extend(decode_boxes(torch.from_numpy(raw), geometry, threshold, self.recipe))
        return results

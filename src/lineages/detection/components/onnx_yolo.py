"""Run single-image YOLO graphs while preserving the task batch's image order."""
import numpy as np
from dataclasses import dataclass
import torch

from . import loaders, predictors, preprocessors as pre


@dataclass
class YoloGraph:
    session: object
    input_name: str
    canvas: tuple
    dtype: type


def load_graph(path, device):
    providers = ['CPUExecutionProvider']
    required = providers[0]
    if device.type == 'cuda':
        import onnxruntime as ort
        required = next((name for name in ('CUDAExecutionProvider', 'MACAExecutionProvider')
                         if name in ort.get_available_providers()), None)
        if required is None:
            raise RuntimeError('No ONNX GPU provider available; select cpu for CPU inference')
        providers.insert(0, (required, {'device_id': device.index or 0}))
    session = loaders.open_onnx_session(path, providers, required_provider=required)
    signature = loaders.read_graph_signature(session)
    (input_name, field), = signature['inputs'].items()
    batch, channels, height, width = field['shape']
    if (batch, channels) != (1, 3) or not all(isinstance(s, int) for s in (height, width)):
        raise ValueError(f'Expected a fixed 1×3×H×W graph input, got {field["shape"]}')
    canvas = (height, width)
    dtype = {'tensor(float16)': np.float16, 'tensor(float)': np.float32}[field['type']]
    return YoloGraph(session, input_name, canvas, dtype)


def prepare(images, *, graph, recipe):
    image, = images
    frame, transform = pre.letterbox(np.asarray(image), graph.canvas, value=recipe['pad_value'])
    pixels = pre.layout(frame)[None].astype(graph.dtype) / graph.dtype(recipe['divisor'])
    gain = transform.ratio_pad[0][0]
    h, w = transform.original_hw
    ch, cw = graph.canvas
    pad = (round((cw - w * gain) / 2 - 0.1), round((ch - h * gain) / 2 - 0.1))
    return {graph.input_name: pixels}, [(transform.original_hw, gain, pad)]

def run_graph(graph, inputs):
    raw, = predictors.run_graph(graph.session, inputs)
    return torch.from_numpy(raw)

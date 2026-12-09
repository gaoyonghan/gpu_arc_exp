"""Run single-image YOLO graphs while preserving the task batch's image order."""
import numpy as np
from dataclasses import dataclass
import torch

from . import loaders
from .registry import bind_slots


@dataclass
class YoloGraph:
    session: object
    input_name: str
    canvas: tuple
    dtype: type


def load_graph(path, backend):
    session = backend.open_session(path)
    signature = loaders.read_graph_signature(session)
    (input_name, field), = signature['inputs'].items()
    batch, channels, height, width = field['shape']
    if (batch, channels) != (1, 3) or not all(isinstance(s, int) for s in (height, width)):
        raise ValueError(f'Expected a fixed 1×3×H×W graph input, got {field["shape"]}')
    canvas = (height, width)
    dtype = {'tensor(float16)': np.float16, 'tensor(float)': np.float32}[field['type']]
    return YoloGraph(session, input_name, canvas, dtype)





def graph_tensor_output(run, session, inputs):
    raw, = run(session, inputs)
    return torch.from_numpy(raw)

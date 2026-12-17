from dataclasses import dataclass
from collections.abc import Callable
from functools import partial

from torch import nn

from .components.loaders import read_checkpoint
from .components.preprocessors import build_preprocessor


def load_model(spec, model_path, runtime, build_network):
    weights = read_checkpoint(model_path, spec['checkpoint'])
    model = build_network(spec['network'], weights, model_path)
    if weights:
        raise ValueError(f'Unconsumed checkpoint tensors: {list(weights)[:8]}')
    # Some networks materialize device-specific attention caches in eval().
    return runtime.prepare_model(model).eval()


def build_batch_preprocessor(spec, runtime):
    transforms = {name: build_preprocessor(steps) for name, steps in spec['preprocess'].items()}
    unpack_single = spec['forward'].get('unpack_single', True)

    def prepare(images):
        inputs = {name: runtime.move_batch(transform(images)) for name, transform in transforms.items()}
        if unpack_single:
            (inputs,) = inputs.values()
        return inputs

    return prepare


@dataclass
class ClassificationStages:
    model: nn.Module
    preprocess: Callable
    predict: Callable
    postprocess: Callable

    @staticmethod
    def bind_forward(forward, runtime, options):
        kwargs = {key: value for key, value in options.items() if key != 'unpack_single'}
        return partial(forward, runtime=runtime, **kwargs)

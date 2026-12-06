"""Resolve public operations without importing unrelated runtime dependencies."""
from functools import partial
from importlib import import_module


_MODULES = {'loader': 'loaders', 'preprocess': 'preprocessors',
            'forward': 'predictors', 'postprocess': 'postprocessors'}


def resolve(stage, name):
    module = import_module(f'.{_MODULES[stage]}', __package__)
    return module.OPERATIONS[name]


def configured_steps(stage, specs):
    return [partial(resolve(stage, spec["type"]), **{k: v for k, v in spec.items() if k != "type"})
            for spec in specs]


def apply_steps(value, steps):
    for step in steps:
        value = step(value)
    return value

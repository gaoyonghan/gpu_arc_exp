"""Resolve public operations without importing unrelated runtime dependencies."""
from functools import partial
from importlib import import_module
from inspect import Parameter, signature


_MODULES = {'loader': 'loaders', 'preprocess': 'preprocessors',
            'forward': 'predictors', 'postprocess': 'postprocessors'}


def resolve(stage, name):
    module = import_module(f'.{_MODULES[stage]}', __package__)
    return module.OPERATIONS[name]


def bind_operation(stage, spec, *, inputs=(), runtime=()):
    """Bind configuration once. Runtime inputs are never valid configuration keys."""
    if isinstance(spec, str):
        spec = {"type": spec}
    if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
        raise ValueError(f"{stage} operation requires a string type")
    operation = resolve(stage, spec["type"])
    if "kwargs" in spec:
        if spec.keys() - {"type", "kwargs"}:
            raise ValueError(f"{stage}.{spec['type']} mixes kwargs and flat parameters")
        kwargs = spec["kwargs"]
    else:
        kwargs = {key: value for key, value in spec.items() if key != "type"}
    if not isinstance(kwargs, dict):
        raise ValueError(f"{stage}.{spec['type']} kwargs must be an object")
    sig = signature(operation)
    unknown = kwargs.keys() - sig.parameters.keys()
    if unknown and not any(p.kind == Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        raise ValueError(f"{stage}.{spec['type']} unknown parameters: {sorted(unknown)}")
    marker = object()
    try:
        if kwargs.keys() & set(runtime):
            raise TypeError("configuration attempts to override runtime inputs")
        check = sig.bind if inputs or runtime else sig.bind_partial
        check(*(marker for _ in inputs), **dict.fromkeys(runtime, marker), **kwargs)
    except TypeError as exc:
        raise ValueError(f"{stage}.{spec['type']}: {exc}") from exc
    return partial(operation, **kwargs)


def configured_steps(stage, specs):
    if stage == "loader":
        return [bind_operation(stage, spec) for spec in specs]
    return [bind_operation(stage, spec, inputs=("value",)) for spec in specs]


def apply_steps(value, steps):
    for step in steps:
        value = step(value)
    return value


def bind_slots(stage, specs, slots):
    """Bind named functions with the positional and keyword inputs of each call site."""
    if specs.keys() != slots.keys():
        raise ValueError(f"{stage} slots: missing {sorted(slots.keys() - specs.keys())}, "
                         f"unknown {sorted(specs.keys() - slots.keys())}")
    return {name: bind_operation(stage, specs[name], inputs=range(count), runtime=keywords)
            for name, (count, keywords) in slots.items()}

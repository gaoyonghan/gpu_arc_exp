from dataclasses import dataclass
from functools import partial
from inspect import signature
from pathlib import Path


@dataclass
class DetectionSample:
    path: Path
    sample_id: str
    image: object
    metadata: dict


def bind(operations, spec, *args):
    """Check configured arguments when building the lineage, before loading weights."""
    if set(spec) - {'type', 'kwargs'}:
        raise ValueError(f'Unexpected component fields: {set(spec) - {"type", "kwargs"}}')
    kind = spec['type']
    if kind not in operations:
        raise ValueError(f'Unknown operation {kind!r}; expected one of {list(operations)}')
    fn = operations[kind]
    kwargs = spec.get('kwargs', {})
    signature(fn).bind(*args, **kwargs)
    return partial(fn, **kwargs)

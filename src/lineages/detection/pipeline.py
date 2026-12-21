"""Shared stage binding; lineage subclasses organize the native data flow."""
from dataclasses import dataclass
from collections.abc import Callable

from .components.loaders import build_loader
from .components.preprocessors import build_preprocessor
from .components.postprocessors import build_postprocessor
from .contracts import bind


@dataclass
class DetectionStages:
    bundle: object
    preprocess: Callable
    predict: Callable
    postprocess: Callable

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record['components']
        extra = set(spec) - {'network', 'checkpoint', 'preprocess', 'forward', 'postprocess', 'batch_policy'}
        if extra or set(spec.get('batch_policy', {})) - {'max_size'}:
            raise ValueError(f'Unknown recipe or batch policy field: {extra or spec["batch_policy"]}')
        load = build_loader(spec['network'], spec['checkpoint'])
        prepare = build_preprocessor(spec['preprocess'], runtime)
        predict = bind(cls.predictors, spec['forward'], None, None)
        decode = build_postprocessor(spec['postprocess'], cls.outputs)
        return cls(load(model_path, runtime), prepare, predict, decode)

    def predict_batch(self, samples, input_config):
        batch = self.preprocess(samples, self.bundle, input_config)
        raw = self.predict(self.bundle.model, batch.inputs)
        return self.postprocess(raw, batch, input_config, self.bundle)

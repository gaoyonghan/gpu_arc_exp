"""The lineage controls input geometry. All model choices come from the recipe."""

from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from .components import loaders, postprocessors, preprocessors
from .contracts import Prediction, Sample


class SegmentationStages:
    strategies = {}
    axes = "YX"

    def __init__(self, spec, model_path, backend):
        extra = set(spec) - {
            "network",
            "checkpoint",
            "preprocess",
            "forward",
            "postprocess",
            "environment",
        }
        if extra:
            raise ValueError(f"Unexpected recipe fields: {extra}")
        self.forward = spec["forward"]
        strategy = self.forward["strategy"]
        if strategy not in self.strategies:
            raise ValueError(
                f"Unsupported strategy {strategy!r} for {type(self).__name__}"
            )
        adapter = self.forward.get("adapter")
        if adapter not in self.strategies[strategy]:
            raise ValueError(f"Unsupported adapter {adapter!r} for {strategy}")
        self.backend = backend
        root = Path(model_path)
        self.postprocess = postprocessors.build_postprocessor(spec["postprocess"])
        self.preprocess = preprocessors.build_preprocessor(
            spec["preprocess"], root, backend.device
        )
        self.model = loaders.load_model(spec, root, backend)

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record["components"], model_path, backend)

    def context(self, sample):
        raise NotImplementedError

    def predict(self, contexts):
        raise NotImplementedError

    @contextmanager
    def inference_context(self):
        precision = self.forward.get("matmul_precision")
        cast = nullcontext()
        if (
            self.forward["strategy"] == "stateful"
            and self.backend.device.type == "cuda"
        ):
            cast = torch.autocast("cuda", dtype=torch.bfloat16)
        if precision:
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(precision)
        try:
            with self.backend.inference_context(), cast:
                yield
        finally:
            if precision:
                torch.set_float32_matmul_precision(previous)

    def predict_batch(self, samples):
        contexts = [
            self.context(s if isinstance(s, Sample) else Sample(str(i), s))
            for i, s in enumerate(samples)
        ]
        for context in contexts:
            self.preprocess(context, self.model)
        results = []
        with self.inference_context():
            for context, raw in zip(contexts, self.predict(contexts), strict=True):
                mask = self.postprocess(raw, context)
                axes = context.extras.pop("axes", self.axes)
                if mask.ndim != len(axes) or (
                    self.axes != "YX" and mask.shape != context.size
                ):
                    raise ValueError(
                        f"{context.sample.sample_id}: invalid {axes} prediction shape {mask.shape}"
                    )
                results.append(Prediction(mask, axes, context.extras))
        return results

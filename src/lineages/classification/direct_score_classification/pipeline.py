from ..components.loaders import build_module
from ..components.postprocessors import build_postprocessor
from ..components.predictors import forward
from ..components.preprocessors import build_hf_image_preprocessor, build_naflex_preprocessor
from ..pipeline import ClassificationStages, build_batch_preprocessor, load_model


class DirectScoreClassificationLineage(ClassificationStages):
    """One image batch → one classifier invocation → one score vector per image."""

    @staticmethod
    def build_network(network, state, directory):
        return build_module(network, state, directory)

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record['components']
        model = load_model(spec, model_path, runtime, cls.build_network)
        if 'hf_image_processor' in spec:
            preprocess = build_hf_image_preprocessor(model_path, runtime, spec['hf_image_processor'])
        elif 'naflex_preprocess' in spec:
            preprocess = build_naflex_preprocessor(runtime, spec['naflex_preprocess'])
        else:
            preprocess = build_batch_preprocessor(spec, runtime, model_path)
        return cls(
            model=model,
            preprocess=preprocess,
            predict=cls.bind_forward(forward, runtime, spec['forward']),
            postprocess=build_postprocessor(spec['postprocess']),
        )

    def predict_batch(self, images, top_k):
        inputs = self.preprocess(images)
        output = self.predict(self.model, inputs)
        return self.postprocess(output, top_k)

from dataclasses import dataclass

from .components.loaders import LOADERS
from .components.preprocessors import PREPROCESSORS
from .components.postprocessors import POSTPROCESSORS
from .components.predictors import PREDICTORS


FAMILIES = {
    "prompted_image": {"sam_hf", "medical", "finegrain", "slim_onnx", "sam3_onnx"},
    "text_guided": {"gold", "falcon"},
    "video_object": {"video", "sec", "sam31"},
}


def build_components(recipe):
    backend = recipe["network"]["type"]
    for family, backends in FAMILIES.items():
        if backend in backends:
            return {
                "loader": LOADERS[family + "_loader"](),
                "preprocessor": PREPROCESSORS[family + "_preprocessor"](),
                "predictor": PREDICTORS[family + "_predictor"](),
                "postprocessor": POSTPROCESSORS["mask_postprocessor"](),
            }
    raise ValueError(f"Unknown mask network: {backend}")


@dataclass
class MaskGenerationLineage:
    bundle: object
    components: dict

    @classmethod
    def from_record(cls, record, model_path, runtime):
        recipe = record["components"]
        components = build_components(recipe)
        bundle = components["loader"].load(
            recipe, model_path, runtime, record["runtime_config"], record["output_dir"]
        )
        return cls(bundle, components)

    def predict_batch(self, requests):
        prepared = self.components["preprocessor"].preprocess(requests, self.bundle)
        rows = self.components["predictor"].predict(self.bundle, prepared)
        return self.components["postprocessor"].postprocess(rows)

    def execution_info(self):
        return self.bundle.execution_info()

    def close(self):
        self.bundle.close()

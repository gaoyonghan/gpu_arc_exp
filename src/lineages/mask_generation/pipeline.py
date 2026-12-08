from dataclasses import dataclass

from src.lineages.mask_generation.components.registry import build_components


@dataclass
class MaskGenerationLineage:
    bundle: object
    components: dict

    @classmethod
    def from_record(cls, record, model_path, runtime, runtime_config, output_dir):
        components = build_components(record)
        bundle = components["loader"].load(
            record, model_path, runtime, runtime_config, output_dir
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

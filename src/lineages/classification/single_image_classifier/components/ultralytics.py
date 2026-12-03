from pathlib import Path

from src.lineages.classification.single_image_classifier.contracts import Postprocessor, ModelLoader, Predictor
import torch

class UltralyticsLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        if len(runtime.devices) > 1:
            raise ValueError("Ultralytics classification currently supports one device")

        weight_path = Path(model_path)
        if not weight_path.is_file():
            raise FileNotFoundError(f"Ultralytics checkpoint not found: {weight_path}")

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("The ultralytics package is required for this model lineage") from error

        return YOLO(str(weight_path))


class UltralyticsPredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.predict(
            source=inputs,
            device=str(runtime.device),
            batch=len(inputs),
            verbose=False,
        )


class UltralyticsProbsTopKPostprocessor(Postprocessor):
    def postprocess(self, results, top_k):

        predictions = []
        for result in results:
            if result.probs is None:
                raise RuntimeError("Ultralytics result does not contain classification probabilities")

            probabilities = torch.as_tensor(result.probs.data).detach().float().cpu()
            count = min(top_k, probabilities.numel())
            scores, class_ids = probabilities.topk(count)
            predictions.append(
                [
                    {"class_id": int(class_id), "score": float(score)}
                    for score, class_id in zip(scores, class_ids)
                ]
            )
        return predictions

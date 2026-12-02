from pathlib import Path

import torch

from src.families.classification import ImageClassifierAdapter


class UltralyticsImageClassifier(ImageClassifierAdapter):
    """Adapter for Ultralytics classification checkpoints.

    Ultralytics owns image preprocessing and the forward call. The adapter only
    translates its classification probabilities to the shared prediction format.
    """

    def __init__(self, model, runtime):
        self.model = model
        self.runtime = runtime

    @classmethod
    def load(cls, model_record, runtime):
        if len(runtime.devices) > 1:
            raise ValueError("Ultralytics classification currently supports one device")

        weight_path = Path(model_record["weight_path"])
        if not weight_path.is_file():
            raise FileNotFoundError(f"Ultralytics checkpoint not found: {weight_path}")

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "The ultralytics package is required for this model lineage"
            ) from error

        model = YOLO(str(weight_path))
        return cls(model, runtime)

    def preprocess(self, images):
        # Ultralytics performs resize and normalization inside predict().
        return images

    def move_inputs(self, inputs, runtime):
        # PIL images are intentionally left on the host; Ultralytics moves
        # tensors to the configured device during predict().
        return inputs

    def forward(self, inputs):
        return self.model.predict(
            source=inputs,
            device=str(self.runtime.device),
            batch=len(inputs),
            verbose=False,
        )

    def decode(self, results, top_k):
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

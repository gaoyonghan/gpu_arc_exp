"""Mammogram cropping followed by the MammoScreen classifier ensemble."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..pipeline import ClassificationStages
from .loaders import local_auto_network, read_checkpoint
from .postprocessors import build_postprocessor
from .predictors import forward


def load_mammo_model(directory, class_name, checksum):
    config = json.loads((directory / "config.json").read_text())
    model = local_auto_network(directory, class_name, config)
    weights = read_checkpoint(directory, {
        "type": "safetensors",
        "file": "model.safetensors",
        "sha256": checksum,
    })
    model.load_state_dict(weights, strict=True)
    return model


class MammoScreenClassifier(nn.Module):
    def __init__(self, crop_model, ensemble):
        super().__init__()
        self.crop_model = crop_model
        self.ensemble = ensemble

    def forward(self, crop_inputs, images):
        probabilities = []
        for crop_input, image in zip(crop_inputs, images, strict=True):
            shape = torch.tensor([image.shape], device=crop_inputs.device)
            x, y, width, height = self.crop_model(crop_input.unsqueeze(0), shape)[0].tolist()
            region = image[y:y + height, x:x + width]
            if not region.size:
                raise ValueError("MammoScreen crop returned an empty image")
            result = self.ensemble([{"view": region}], device=str(crop_inputs.device))
            probabilities.append(result["cancer"])
        positive = torch.cat(probabilities)
        return torch.stack((1 - positive, positive), dim=-1)


class MammoScreenLineage(ClassificationStages):
    @classmethod
    def from_record(cls, record, model_path, runtime):
        root = Path(model_path)
        spec = record["components"]
        crop_model = load_mammo_model(root / "mammo_crop", "modeling.MammoCropModel", spec["crop_sha256"])
        ensemble = load_mammo_model(root / "ensemble", "modeling.MammoEnsemble", spec["ensemble_sha256"])
        model = runtime.prepare_model(MammoScreenClassifier(crop_model, ensemble).eval())

        def preprocess(images):
            pixels = [np.asarray(image.convert("L")) for image in images]
            crops = np.stack([crop_model.preprocess(image) for image in pixels])
            crop_inputs = runtime.move_batch(torch.from_numpy(crops).unsqueeze(1).float())
            return {"crop_inputs": crop_inputs, "images": pixels}

        return cls(
            model=model,
            preprocess=preprocess,
            predict=cls.bind_forward(forward, runtime, {"unpack_inputs": True}),
            postprocess=build_postprocessor(spec["postprocess"]),
        )

    def predict_batch(self, images, top_k):
        inputs = self.preprocess(images)
        return self.postprocess(self.predict(self.model, inputs), top_k)

"""Run the Granite UKI flood detector on nine-band rasters."""

from pathlib import Path

import numpy as np
import torch


class GeospatialSegmentationPipeline:
    @classmethod
    def from_record(cls, record, model_path, runtime):
        from terratorch.tasks import SemanticSegmentationTask

        # The supplied module registers the Granite backbone with TerraTorch.
        from ._vendor.granite_geo_flood.custom_modules import (
            granite_geospatial_uki,  # noqa: F401
        )

        recipe = record["components"]
        network = recipe["network"]
        if (
            network["type"] != "terratorch_semantic_segmentation"
            or recipe["checkpoint"]["type"] != "lightning"
        ):
            raise ValueError(
                "Granite requires a TerraTorch semantic segmentation network and a Lightning checkpoint"
            )
        if [step["type"] for step in recipe["postprocess"]] != ["argmax"]:
            raise ValueError("Granite requires argmax postprocessing")
        path = Path(model_path) / recipe["checkpoint"]["file"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model_args = dict(checkpoint["hyper_parameters"]["model_args"])
        model_args.pop("backbone_pretrained_cfg_overlay", None)
        model_args.update(network["kwargs"])
        del checkpoint
        model = (
            SemanticSegmentationTask.load_from_checkpoint(
                str(path), map_location="cpu", model_args=model_args
            )
            .to(runtime.device)
            .eval()
        )
        return cls(model, runtime.device, recipe)

    def __init__(self, model, device, recipe):
        self.model = model
        self.device = device
        preprocess = recipe["preprocess"]
        self.bands = preprocess["input_bands"]
        self.band_order = [self.bands.index(band) for band in preprocess["model_bands"]]
        self.scale = preprocess["scale"]
        self.mean = np.asarray(preprocess["mean"], dtype=np.float32)[:, None, None]
        self.std = np.asarray(preprocess["std"], dtype=np.float32)[:, None, None]
        self.output_field = recipe["forward"]["output_field"]
        self.class_axis = recipe["postprocess"][0]["kwargs"]["axis"]

    def _predict(self, sample):
        image = np.asanyarray(sample.image)
        if image.ndim != 3 or image.shape[0] != len(self.bands):
            raise ValueError(
                f"{sample.sample_id}: UKI Flood requires a nine-band CHW raster"
            )
        if np.ma.isMaskedArray(image):
            image = image.filled(0)
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        bands = image[self.band_order].astype(np.float32, copy=False)
        normalized = (bands * self.scale - self.mean) / self.std
        tensor = torch.from_numpy(normalized)[None].to(self.device)
        output = self.model(tensor)
        logits = (
            output
            if isinstance(output, torch.Tensor)
            else getattr(output, self.output_field)
        )
        if logits.shape != (1, 2, *image.shape[1:]):
            raise RuntimeError(
                f"{sample.sample_id}: Granite logits have unexpected shape {logits.shape}"
            )
        return logits.argmax(self.class_axis)[0].to(torch.uint8).cpu().numpy()

    def predict_samples(self, samples):
        with torch.inference_mode():
            return [self._predict(sample) for sample in samples]

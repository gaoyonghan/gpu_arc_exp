"""Propagate labeled MedSAM2 prompts over a native grayscale video."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image


class TemporalSegmentationPipeline:
    @classmethod
    def from_record(cls, record, model_path, runtime):
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        recipe = record["components"]
        network = recipe["network"]
        if (
            network["type"] != "sam2_video_predictor"
            or recipe["checkpoint"]["type"] != "torch"
        ):
            raise ValueError(
                "MedSAM2 requires a SAM2 video predictor and a Torch checkpoint"
            )
        if [step["type"] for step in recipe["postprocess"]] != ["frame_labels"]:
            raise ValueError("MedSAM2 requires frame label postprocessing")
        options = dict(network["kwargs"])
        config_path = Path(__file__).parent / options.pop("model_config")
        config = OmegaConf.load(config_path)
        model = instantiate(config.model, **options)
        checkpoint = Path(model_path) / recipe["checkpoint"]["file"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state, strict=True)
        model.to(runtime.device).eval()
        return cls(model, runtime.device, recipe)

    def __init__(self, model, device, recipe):
        self.model = model
        self.device = device
        self.classes = tuple(recipe["preprocess"]["prompt_classes"])
        self.state_options = recipe["forward"]["init_state"]
        self.threshold = recipe["postprocess"][0]["kwargs"]["logit_threshold"]

    def _frame_labels(self, object_ids, mask_logits, shape):
        logits = mask_logits.detach().float().cpu().numpy()
        if logits.shape != (len(object_ids), 1, *shape):
            raise RuntimeError(f"Unexpected MedSAM2 mask shape {logits.shape}")
        if set(object_ids) != set(self.classes) or len(object_ids) != len(self.classes):
            raise RuntimeError(f"Unexpected MedSAM2 object IDs {object_ids}")
        labels = np.zeros(shape, dtype=np.uint8)
        # The official protocol breaks overlaps in favor of the lower object ID.
        for index in sorted(
            range(len(object_ids)), key=object_ids.__getitem__, reverse=True
        ):
            labels[logits[index, 0] > self.threshold] = object_ids[index]
        return labels

    def _predict(self, sample):
        video = np.asarray(sample.image)
        if (
            video.ndim != 3
            or not video.size
            or not np.isfinite(video).all()
            or video.min() < 0
            or video.max() > 255
        ):
            raise ValueError(
                f"{sample.sample_id}: MedSAM2 expects finite TYX intensities in [0, 255]"
            )
        prompts = np.asarray(sample.metadata.get("prompt_masks"))
        if prompts.shape != video.shape[1:]:
            raise ValueError(
                f"{sample.sample_id}: the ED label mask must match the video frames"
            )
        prompt_ids = set(np.unique(prompts))
        if not set(self.classes).issubset(prompt_ids) or prompt_ids.difference(
            {0, *self.classes}
        ):
            raise ValueError(
                f"{sample.sample_id}: the ED label mask requires labels {self.classes}"
            )
        frame_ids = sample.metadata.get("original_indices", list(range(len(video))))
        if len(frame_ids) != len(video):
            raise ValueError(
                f"{sample.sample_id}: original_indices must match the video length"
            )

        labels = np.empty(video.shape, dtype=np.uint8)
        seen = set()
        with TemporaryDirectory(prefix="medsam2-video-") as directory:
            for index, frame in enumerate(video.astype(np.uint8, copy=False)):
                Image.fromarray(frame).convert("RGB").save(
                    Path(directory) / f"{index:05d}.jpg",
                    quality=95,
                    subsampling=0,
                    optimize=False,
                    progressive=False,
                )

            state = None
            try:
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
                ):
                    state = self.model.init_state(
                        video_path=directory, **self.state_options
                    )
                    for class_id in self.classes:
                        self.model.add_new_mask(
                            inference_state=state,
                            frame_idx=0,
                            obj_id=class_id,
                            mask=prompts == class_id,
                        )
                    for index, object_ids, logits in self.model.propagate_in_video(
                        state
                    ):
                        if index in seen or not 0 <= index < len(video):
                            raise RuntimeError(
                                f"{sample.sample_id}: invalid predicted frame {index}"
                            )
                        labels[index] = self._frame_labels(
                            object_ids, logits, video.shape[1:]
                        )
                        seen.add(index)
            finally:
                if state is not None:
                    self.model.reset_state(state)
        if len(seen) != len(video):
            raise RuntimeError(
                f"{sample.sample_id}: MedSAM2 did not return every input frame"
            )
        return labels

    def predict_samples(self, samples):
        with torch.inference_mode():
            return [self._predict(sample) for sample in samples]

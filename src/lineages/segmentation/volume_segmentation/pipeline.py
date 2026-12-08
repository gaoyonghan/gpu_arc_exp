"""Run segmentation on native 3D volumes and restore the input geometry."""

from pathlib import Path

import numpy as np
import torch


class _VesselFM:
    def __init__(self, recipe, model_path, runtime):
        from monai.inferers import SlidingWindowInfererAdapt
        from monai.networks.nets import DynUNet

        self.device = runtime.device
        self.model = DynUNet(**recipe["network"]["kwargs"])
        checkpoint = model_path / recipe["checkpoint"]["file"]
        self.model.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )
        self.model.to(self.device).eval()
        self.infer = SlidingWindowInfererAdapt(**recipe["forward"])
        self.percentiles = recipe["preprocess"]["percentiles"]
        self.threshold = recipe["postprocess"][0]["kwargs"]["threshold"]

    def predict(self, sample):
        image = np.asarray(sample.image, dtype=np.float32)
        if image.ndim != 3 or sample.metadata.get("axis_order") != "zyx":
            raise ValueError(f"{sample.sample_id}: vesselFM requires a ZYX volume")
        low, high = np.percentile(image, self.percentiles)
        scale = max(float(high - low), np.finfo(np.float32).eps)
        image = np.clip((image - low) / scale, 0, 1)
        tensor = torch.from_numpy(image)[None, None].to(self.device)
        logits = self.infer(tensor, self.model)[0, 0]
        if tuple(logits.shape) != image.shape:
            raise RuntimeError(
                f"{sample.sample_id}: vesselFM changed the input geometry"
            )
        return (logits.sigmoid() >= self.threshold).to(torch.uint8).cpu().numpy()


class _NVSegmentCT:
    def __init__(self, recipe, model_path, runtime):
        from monai.networks.nets import vista3d132
        from monai.transforms import (
            Compose,
            CropForegroundd,
            Invertd,
            Orientationd,
            ScaleIntensityRanged,
            Spacingd,
        )
        from safetensors.torch import load_file

        from ._vendor.vista_sliding_window import sliding_window_inference

        self.device = runtime.device
        self.network = vista3d132(**recipe["network"]["kwargs"])
        checkpoint = model_path / recipe["checkpoint"]["file"]
        weights = load_file(checkpoint, device="cpu")
        self.network.load_state_dict(
            {key.removeprefix("network."): value for key, value in weights.items()},
            strict=True,
        )
        self.network.to(self.device).eval()
        self.infer = sliding_window_inference
        self.window = recipe["forward"]["window"]
        self.classes = torch.tensor(
            [recipe["forward"]["class_prompt"]], dtype=torch.long, device=self.device
        )
        postprocess = recipe["postprocess"][0]["kwargs"]
        self.foreground_channel = postprocess["foreground_channel"]
        self.threshold = postprocess["logit_threshold"]

        preprocess = recipe["preprocess"]
        self.transform = Compose(
            [
                CropForegroundd(
                    keys="image",
                    source_key="image",
                    margin=preprocess["crop_margin"],
                    allow_smaller=True,
                ),
                Spacingd(
                    keys="image",
                    pixdim=preprocess["spacing_xyz_mm"],
                    mode="bilinear",
                    align_corners=True,
                ),
                ScaleIntensityRanged(
                    keys="image",
                    a_min=preprocess["hu_min"],
                    a_max=preprocess["hu_max"],
                    b_min=0.0,
                    b_max=1.0,
                    clip=True,
                ),
                Orientationd(keys="image", axcodes="RAS"),
            ]
        )
        self.restore = Invertd(
            keys="pred",
            orig_keys="image",
            transform=self.transform,
            nearest_interp=True,
            to_tensor=True,
        )

    def _predict_window(self, inputs, **kwargs):
        return self.network(input_images=inputs, **kwargs).transpose(1, 0)

    def predict(self, sample):
        from monai.data import MetaTensor

        volume = np.asarray(sample.image, dtype=np.float32)
        order = sample.metadata.get("axis_order")
        if order not in ("xyz", "zyx") or volume.ndim != 3:
            raise ValueError(
                f"{sample.sample_id}: NV-Segment-CT requires an XYZ or ZYX volume"
            )

        affine = sample.metadata.get("affine")
        if affine is None and sample.metadata.get("image_path"):
            from nibabel import load

            affine = load(sample.metadata["image_path"]).affine
        if affine is None and sample.metadata.get("spacing_zyx") is not None:
            affine = np.diag([*reversed(sample.metadata["spacing_zyx"]), 1.0])
        if np.shape(affine) != (4, 4) or not np.isfinite(affine).all():
            raise ValueError(
                f"{sample.sample_id}: NV-Segment-CT requires a finite 4 × 4 XYZ affine"
            )

        volume_xyz = volume.transpose(2, 1, 0) if order == "zyx" else volume
        image = MetaTensor(np.ascontiguousarray(volume_xyz[None]), affine=affine)
        transformed = self.transform({"image": image})
        tensor = transformed["image"][None].to(self.device)
        with torch.autocast(
            "cuda", dtype=torch.float16, enabled=self.device.type == "cuda"
        ):
            logits = self.infer(
                tensor,
                predictor=self._predict_window,
                sw_device=self.device,
                device=self.device,
                point_coords=None,
                point_labels=None,
                class_vector=self.classes,
                prompt_class=None,
                labels=None,
                label_set=None,
                use_cfp=True,
                brush_radius=None,
                val_point_sampler=None,
                **self.window,
            )
        prediction = (logits[0] > self.threshold).to(torch.uint8).cpu()
        transformed["pred"] = prediction
        restored = self.restore(transformed)["pred"][self.foreground_channel]
        labels_xyz = restored.cpu().numpy()
        labels = labels_xyz.transpose(2, 1, 0) if order == "zyx" else labels_xyz
        if labels.shape != volume.shape:
            raise RuntimeError(
                f"{sample.sample_id}: NV-Segment-CT changed the input geometry"
            )
        return labels.astype(np.uint8, copy=False)


class VolumeSegmentationPipeline:
    @classmethod
    def from_record(cls, record, model_path, runtime):
        recipe = record["components"]
        predictors = {
            "dynunet": (_VesselFM, "torch", "binary_mask"),
            "vista3d132": (_NVSegmentCT, "safetensors", "restore_volume_mask"),
        }
        predictor, checkpoint_type, postprocess_type = predictors[
            recipe["network"]["type"]
        ]
        if recipe["checkpoint"]["type"] != checkpoint_type:
            raise ValueError(
                f"{recipe['network']['type']} requires a {checkpoint_type} checkpoint"
            )
        if [step["type"] for step in recipe["postprocess"]] != [postprocess_type]:
            raise ValueError(
                f"{recipe['network']['type']} requires {postprocess_type} postprocessing"
            )
        return cls(predictor(recipe, Path(model_path), runtime))

    def __init__(self, predictor):
        self.predictor = predictor

    def predict_samples(self, samples):
        with torch.inference_mode():
            return [self.predictor.predict(sample) for sample in samples]

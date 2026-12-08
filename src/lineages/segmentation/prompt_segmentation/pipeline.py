"""Run text- and box-prompted segmentation at the image's original size."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

from ..components.preprocessors import build_preprocessor


def _text_prompt(sample, default=None):
    prompt = sample.metadata.get("text_prompt", default)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{sample.sample_id}: a nonempty text_prompt is required")
    return prompt


def _boxes(sample, image_size):
    if "boxes_xyxy" not in sample.metadata:
        raise ValueError(f"{sample.sample_id}: boxes_xyxy prompts are required")
    boxes = np.asarray(sample.metadata["boxes_xyxy"], dtype=np.float32)
    if boxes.shape == (0,):
        return boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
        raise ValueError(f"{sample.sample_id}: boxes_xyxy must be a finite N × 4 array")
    if (
        np.any(boxes[:, 2:] <= boxes[:, :2])
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] > image_size)
    ):
        raise ValueError(
            f"{sample.sample_id}: box coordinates must bound an image region"
        )
    return boxes


class _CLIPSeg:
    def __init__(self, recipe, model_path, runtime):
        from transformers import (
            CLIPSegConfig,
            CLIPSegForImageSegmentation,
            CLIPSegProcessor,
            CLIPTokenizer,
        )

        checkpoint = model_path / recipe["checkpoint"]["directory"]
        self.device = runtime.device
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        preprocess = recipe["preprocess"]
        image_processor, _ = build_preprocessor(preprocess)
        tokenizer = CLIPTokenizer.from_pretrained(
            model_path / preprocess["tokenizer_path"], local_files_only=True
        )
        self.processor = CLIPSegProcessor(
            image_processor=image_processor, tokenizer=tokenizer
        )
        network = dict(recipe["network"]["kwargs"])
        network["config"] = CLIPSegConfig.from_dict(network["config"])
        self.model = (
            CLIPSegForImageSegmentation.from_pretrained(
                checkpoint,
                local_files_only=True,
                dtype=self.dtype,
                **network,
            )
            .to(device=self.device, dtype=self.dtype)
            .eval()
        )
        self.output_field = recipe["forward"]["output_field"]
        self.threshold = recipe["postprocess"][0]["kwargs"]["threshold"]
        self.default_prompt = recipe["preprocess"].get("text_prompt")

    def predict(self, sample):
        with sample.image.convert("RGB") as image:
            prompt = _text_prompt(sample, self.default_prompt)
            features = self.processor(
                text=[prompt], images=[image], return_tensors="pt"
            )
            inputs = {
                name: tensor.to(
                    device=self.device,
                    dtype=self.dtype if tensor.is_floating_point() else tensor.dtype,
                )
                for name, tensor in features.items()
            }
            logits = getattr(self.model(**inputs), self.output_field)
            resized = interpolate(
                logits.float().reshape(1, 1, *logits.shape[-2:]),
                size=(image.height, image.width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
        return (resized.sigmoid() >= self.threshold).to(torch.uint8).cpu().numpy()


class _BreastSAM:
    def __init__(self, recipe, model_path, runtime):
        from transformers import SamConfig, SamModel, SamProcessor

        self.device = runtime.device
        checkpoint = model_path / recipe["checkpoint"]["directory"]
        image_processor, _ = build_preprocessor(recipe["preprocess"])
        self.processor = SamProcessor(image_processor=image_processor)
        network = dict(recipe["network"]["kwargs"])
        network["config"] = SamConfig.from_dict(network["config"])
        self.model = (
            SamModel.from_pretrained(checkpoint, local_files_only=True, **network)
            .to(self.device)
            .eval()
        )
        self.pad_oracle_boxes = recipe["preprocess"]["pad_oracle_boxes"]
        self.prompt_rng = random.Random(recipe["preprocess"]["prompt_seed"])
        self.forward_options = recipe["forward"]
        self.mask_threshold = recipe["postprocess"][0]["kwargs"]["mask_threshold"]

    def _pad_boxes(self, boxes, size):
        width, height = size
        padded = []
        for x0, y0, x1, y1 in boxes:
            left = max(0, int(x0) - self.prompt_rng.randint(0, 20))
            right = min(width - 1, int(x1) + self.prompt_rng.randint(0, 20))
            top = max(0, int(y0) - self.prompt_rng.randint(0, 20))
            bottom = min(height - 1, int(y1) + self.prompt_rng.randint(0, 20))
            padded.append([left, top, right, bottom])
        return padded

    def predict(self, sample):
        with sample.image.convert("RGB") as image:
            boxes = _boxes(sample, image.size)
            if not len(boxes):
                return np.zeros((image.height, image.width), dtype=np.uint8)
            if (
                self.pad_oracle_boxes
                and sample.metadata.get("prompt_source") == "ground_truth_oracle"
            ):
                box_values = self._pad_boxes(boxes, image.size)
            else:
                box_values = boxes.tolist()
            features = self.processor(
                images=image, input_boxes=[box_values], return_tensors="pt"
            )
        inputs = {
            name: features[name].to(self.device)
            for name in ("pixel_values", "input_boxes")
        }
        output = self.model(**inputs, **self.forward_options)
        masks = self.processor.image_processor.post_process_masks(
            output.pred_masks.cpu(),
            features["original_sizes"],
            features["reshaped_input_sizes"],
            mask_threshold=self.mask_threshold,
        )[0]
        return masks[:, 0].any(dim=0).to(torch.uint8).numpy()


class _MedicalSAM3:
    def __init__(self, recipe, model_path, runtime):
        self.device = runtime.device
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Medical-SAM3 requires CUDA with bfloat16 support")
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Medical-SAM3 requires CUDA with bfloat16 support")

        from ._vendor.sam3.model.sam3_image_processor import Sam3Processor
        from ._vendor.sam3.model_builder import build_sam3_image_model

        model = build_sam3_image_model(
            bpe_path=str(model_path / recipe["preprocess"]["bpe"]),
            device="cpu",
            load_from_HF=False,
            **recipe["network"]["kwargs"],
        )
        checkpoint = torch.load(
            model_path / recipe["checkpoint"]["file"],
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        state = checkpoint.get("model", checkpoint)
        if any(name.startswith("detector.") for name in state):
            state = {
                name.removeprefix("detector."): value
                for name, value in state.items()
                if name.startswith("detector.")
            }
        model.load_state_dict(state, strict=True)
        model.to(self.device)
        self.processor = Sam3Processor(
            model,
            device=str(self.device),
            **recipe["postprocess"][0]["kwargs"],
        )
        self.default_prompt = recipe["preprocess"].get("text_prompt")
        self.positive_box_label = recipe["forward"]["positive_box_label"]

    @staticmethod
    def _best_mask(state, shape):
        masks = state["masks"]
        if masks is None or not len(masks):
            return np.zeros(shape, dtype=bool)
        return masks[state["scores"].argmax()].reshape(shape).cpu().numpy() > 0

    def predict(self, sample):
        with sample.image.convert("RGB") as image:
            shape = (image.height, image.width)
            boxes = (
                _boxes(sample, image.size) if "boxes_xyxy" in sample.metadata else None
            )
            if boxes is not None and not len(boxes):
                return np.zeros(shape, dtype=np.uint8)
            with (
                torch.cuda.device(self.device),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                state = self.processor.set_image(image)
                if boxes is None:
                    self.processor.set_text_prompt(
                        _text_prompt(sample, self.default_prompt), state
                    )
                    return self._best_mask(state, shape).astype(np.uint8)

                mask = np.zeros(shape, dtype=bool)
                for x0, y0, x1, y1 in boxes:
                    self.processor.reset_all_prompts(state)
                    box = [
                        (x0 + x1) / (2 * image.width),
                        (y0 + y1) / (2 * image.height),
                        (x1 - x0) / image.width,
                        (y1 - y0) / image.height,
                    ]
                    self.processor.add_geometric_prompt(
                        box=box, label=self.positive_box_label, state=state
                    )
                    mask |= self._best_mask(state, shape)
                return mask.astype(np.uint8)


class PromptSegmentationPipeline:
    @classmethod
    def from_record(cls, record, model_path, runtime):
        recipe = record["components"]
        predictors = {
            "clipseg": (_CLIPSeg, "hf_pretrained", "resize_binary_mask"),
            "sam": (_BreastSAM, "hf_pretrained", "restore_sam_masks"),
            "sam3_image": (_MedicalSAM3, "torch", "best_mask_by_score"),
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

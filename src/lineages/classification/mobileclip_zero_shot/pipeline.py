"""ImageNet zero-shot classification using MobileCLIP-S0's paired text model."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from ..components.apple_models import import_model_source
from ..components.loaders import build_module, read_checkpoint
from ..components.postprocessors import topk
from ..components.predictors import forward
from ..pipeline import ClassificationStages


class MobileCLIPZeroShotLineage(ClassificationStages):
    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        source = import_model_source(model_path, spec["source_dir"], "mobileclip")
        from mobileclip.modules.common.mobileone import reparameterize_model
        from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES

        weights = read_checkpoint(model_path, spec["checkpoint"])
        encoder = build_module(spec["network"], weights)
        if weights:
            raise ValueError(f"Unconsumed MobileCLIP image weights: {list(weights)[:8]}")
        encoder = runtime.prepare_model(reparameterize_model(encoder.eval()))

        text_model, _, transform = source.create_model_and_transforms(
            "mobileclip_s0", pretrained=str(Path(model_path) / spec["paired_checkpoint"])
        )
        text_model = text_model.eval().to(runtime.device)
        tokenizer = source.get_tokenizer("mobileclip_s0")
        with runtime.inference_context():
            class_vectors = []
            for name in IMAGENET_CLASSNAMES:
                prompts = [template(name) for template in OPENAI_IMAGENET_TEMPLATES]
                tokens = runtime.move_batch(tokenizer(prompts))
                features = text_model.encode_text(tokens, normalize=True)
                class_vectors.append(F.normalize(features.mean(dim=0), dim=0))
            classifier = torch.stack(class_vectors, dim=1)

        def preprocess(images):
            return runtime.move_batch(torch.stack([transform(image) for image in images]))

        def postprocess(features, top_k):
            logits = 100.0 * F.normalize(features, dim=-1) @ classifier
            return topk(logits, top_k)

        return cls(encoder, preprocess, partial(forward, runtime=runtime), postprocess)

    def predict_batch(self, images, top_k):
        return self.postprocess(self.predict(self.model, self.preprocess(images)), top_k)

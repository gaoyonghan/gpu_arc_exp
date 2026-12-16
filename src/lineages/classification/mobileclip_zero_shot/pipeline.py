"""ImageNet zero-shot classification using MobileCLIP-S0's paired text model."""

from pathlib import Path

import torch
from torch.nn import functional as F

from ..components.apple_models import import_model_source
from ..components.loaders import build_module, read_checkpoint
from ..components.postprocessors import build_mobileclip_postprocessor
from ..components.predictors import forward
from ..components.preprocessors import build_transform_preprocessor
from ..pipeline import ClassificationStages


def build_mobileclip_zero_shot(spec, model_path, runtime):
    """Prepare the MobileCLIP image encoder and its prompt-based text classifier."""
    source = import_model_source(model_path, spec["source_dir"], "mobileclip")
    from mobileclip.modules.common.mobileone import reparameterize_model
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES

    weights = read_checkpoint(model_path, spec["checkpoint"])
    encoder = build_module(spec["network"], weights)
    encoder = runtime.prepare_model(reparameterize_model(encoder.eval()))

    paired_checkpoint = Path(model_path) / spec["paired_checkpoint"]
    text_model, _, transform = source.create_model_and_transforms(
        "mobileclip_s0", pretrained=str(paired_checkpoint)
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
    return encoder, transform, classifier


class MobileCLIPZeroShotLineage(ClassificationStages):
    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        model, transform, classifier = build_mobileclip_zero_shot(spec, model_path, runtime)
        return cls(
            model=model,
            preprocess=build_transform_preprocessor(transform, runtime),
            predict=cls.bind_forward(forward, runtime, {}),
            postprocess=build_mobileclip_postprocessor(classifier),
        )

    def predict_batch(self, images, top_k):
        inputs = self.preprocess(images)
        output = self.predict(self.model, inputs)
        return self.postprocess(output, top_k)

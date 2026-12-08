"""VAAS v1 pixel anomaly and image authenticity inference."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional
from transformers import (
    SegformerConfig,
    SegformerForSemanticSegmentation,
    ViTConfig,
    ViTModel,
)


def load_pixel_model(weights, config):
    config = SegformerConfig.from_dict(config)
    config.num_labels = 1
    config.id2label = {0: "tampered"}
    config.label2id = {"tampered": 0}
    state = torch.load(weights / "px_model.pth", map_location="cpu", weights_only=True)
    state = {key.removeprefix("segformer."): value for key, value in state.items()}
    # Let Transformers migrate the published legacy SegFormer keys for its current implementation.
    with TemporaryDirectory(prefix="vaas-segformer-") as directory:
        torch.save(state, Path(directory) / "pytorch_model.bin")
        model, info = SegformerForSemanticSegmentation.from_pretrained(
            directory, config=config, local_files_only=True, output_loading_info=True
        )
    regular = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    if any(info.get(key) for key in regular):
        raise RuntimeError(f"Incomplete VAAS pixel checkpoint load: {info}")
    return model


def load_feature_model(weights, config):
    checkpoint = weights / "backbones" / "google-vit-base-patch16-224"
    config = ViTConfig.from_dict(config)
    model, info = ViTModel.from_pretrained(
        checkpoint,
        config=config,
        add_pooling_layer=False,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    if any(
        info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")
    ) or set(info["unexpected_keys"]) - {"classifier.bias", "classifier.weight"}:
        raise RuntimeError(f"Incomplete VAAS feature checkpoint load: {info}")
    return model


class VaasPredictor:
    def __init__(self, checkpoint, runtime, pixel_config, feature_config):
        self.pixel = runtime.prepare_model(
            load_pixel_model(checkpoint, pixel_config)
        ).eval()
        self.feature = runtime.prepare_model(
            load_feature_model(checkpoint, feature_config)
        ).eval()
        stats = torch.load(
            checkpoint / "ref_stats.pth", map_location="cpu", weights_only=True
        )
        self.mean = float(torch.as_tensor(stats["mu_ref"]).item())
        self.deviation = float(torch.as_tensor(stats["sigma_ref"]).item())
        if self.deviation <= 0:
            raise ValueError("VAAS reference deviation must be positive")

        self.device = runtime.device

    def __call__(self, pixels):
        pixels = torch.from_numpy(pixels).to(self.device)
        logits = self.pixel(pixels).logits
        attentions = self.feature(pixels, output_attentions=True).attentions
        return logits, attentions, pixels.shape[-2:], self.mean, self.deviation


def authenticity(output, alpha):
    logits, attentions, size, reference_mean, reference_deviation = output
    probability = (
        functional.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        .sigmoid()[0, 0]
        .float()
        .cpu()
        .numpy()
    )
    mean_attention = torch.stack(
        [layer.mean(dim=1)[:, 0, 1:] for layer in attentions]
    ).mean(dim=0)
    attention_mean = float(mean_attention.float().mean().item())
    feature_score = math.exp(
        -abs(attention_mean - reference_mean) / (reference_deviation + 1e-8)
    )
    pixel_score = 1.0 - float(probability.mean())
    combined_score = alpha * feature_score + (1.0 - alpha) * pixel_score
    return {
        "alpha": probability,
        "scores": {"s_f": feature_score, "s_p": pixel_score, "s_h": combined_score},
    }

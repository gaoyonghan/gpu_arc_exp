from pathlib import Path

from safetensors.torch import load_file
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel


class ClipPooledEncoder(CLIPVisionModel):
    def forward(self, pixels):
        return super().forward(pixel_values=pixels).pooler_output


def load_clip_linear_heads(model_path):
    path = Path(model_path)
    weights = load_file(str(path / "model.safetensors"))
    config = CLIPVisionConfig.from_pretrained(path, local_files_only=True)
    encoder = ClipPooledEncoder(config)
    encoder_weights = {
        key.removeprefix("vision_model."): weights.pop(key)
        for key in list(weights) if key.startswith("vision_model.")
    }
    encoder.load_state_dict(encoder_weights)

    heads = {}
    for key in list(weights):
        if key.endswith("_head.weight"):
            name = key.removesuffix("_head.weight")
            weight = weights.pop(key)
            head = nn.Linear(config.hidden_size, weight.shape[0])
            head.load_state_dict({"weight": weight, "bias": weights.pop(f"{name}_head.bias")})
            heads[name] = head
    if not heads or weights:
        raise ValueError(f"Expected named linear heads in CLIP checkpoint; unused keys: {list(weights)}")
    return encoder, heads

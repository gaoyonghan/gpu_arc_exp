import json

from torch import nn
import torch
import timm
from peft import LoraConfig, get_peft_model
from transformers import SiglipVisionConfig, SiglipVisionModel


def load_siglip_pooled(path, config, weights):
    vision_config = json.loads((path / 'siglip_config.json').read_text())['vision_config']
    model = SiglipVisionModel(SiglipVisionConfig.from_dict(vision_config)).to(torch.bfloat16)
    lora = config['lora']
    model = get_peft_model(model, LoraConfig(r=lora['rank'], lora_alpha=lora['alpha'],
                           target_modules=lora['siglip_target_modules'], lora_dropout=lora['dropout']))
    # Transformers releases place these parameters either under vision_model or its parent.
    expected = set(model.state_dict())
    prefix = 'base_model.model.vision_model.'
    for key in list(weights):
        if key not in expected and key.startswith(prefix):
            target = 'base_model.model.' + key[len(prefix):]
            if target in expected and target not in weights:
                weights[target] = weights.pop(key)
    model.load_state_dict(weights)
    return SiglipPooledEncoder(model)


class SiglipPooledEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return self.model(pixel_values=pixels).pooler_output


class LoRALinear(nn.Module):
    def __init__(self, original, rank, alpha):
        super().__init__()
        self.original = original
        self.lora_A = nn.Linear(original.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, original.out_features, bias=False)
        self.scale = alpha / rank

    def forward(self, x):
        return self.original(x) + self.lora_B(self.lora_A(x)) * self.scale


def load_timm_qkv_lora(path, config, weights):
    model = timm.create_model(config['backbone_dinov2'], pretrained=False, num_classes=0,
                              img_size=config['image_size'])
    lora = config['lora']
    for block in model.blocks:
        block.attn.qkv = LoRALinear(block.attn.qkv, lora['rank'], lora['alpha'])
    model.load_state_dict(weights)
    return model

"""Load the author's ensemble from its offline snapshot on the selected device."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import timm
import torch
from peft import LoraConfig, get_peft_model
from transformers import SiglipImageProcessor, SiglipVisionConfig, SiglipVisionModel


@dataclass
class EnsembleBundle:
    model: torch.nn.Module
    processor: SiglipImageProcessor
    transform: object


def snapshot_model(path, expected_hash):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_hash:
        raise ValueError(f"Unrecognized Bombek model implementation: {path}")
    native = ModuleType('bombek_snapshot')
    exec(compile(source, str(path), 'exec'), native.__dict__)
    return native


class BombekLoader:
    def load(self, model_path, options, runtime):
        root = Path(model_path)
        native = snapshot_model(root / 'model.py', options['model_source_sha256'])
        config = json.loads((root / 'config.json').read_text())
        vision = json.loads((root / 'siglip_config.json').read_text())['vision_config']
        lora = config['lora']

        class OfflineEnsemble(native.EnsembleAIDetector):
            # Keep the author's forward; the checkpoint already contains both backbones.
            def __init__(self):
                torch.nn.Module.__init__(self)
                siglip = SiglipVisionModel(SiglipVisionConfig.from_dict(vision)).to(torch.bfloat16)
                self.siglip = get_peft_model(siglip, LoraConfig(
                    r=lora['rank'], lora_alpha=lora['alpha'], lora_dropout=lora['dropout'],
                    target_modules=lora['siglip_target_modules']))
                self.dinov2 = timm.create_model(config['backbone_dinov2'], pretrained=False,
                                                num_classes=0, img_size=config['image_size'])
                for block in self.dinov2.blocks:
                    block.attn.qkv = native.LoRALinear(block.attn.qkv, lora['rank'], lora['alpha'], lora['dropout'])
                self.classifier = native.ClassificationHead(config['combined_dim'], config['classifier_hidden_dim'],
                                                            config['classifier_dropout'])

        model = OfflineEnsemble()
        scalar_types = [(np.core.multiarray.scalar, 'numpy._core.multiarray.scalar'), np.dtype, type(np.dtype('float64'))]
        with torch.serialization.safe_globals(scalar_types):
            state = torch.load(root / 'pytorch_model.pt', map_location='cpu', weights_only=True)['model_state_dict']
        # Older Transformers checkpoints include an extra vision_model prefix.
        expected = set(model.state_dict())
        prefix = 'siglip.base_model.model.vision_model.'
        for key in list(state):
            if key not in expected and key.startswith(prefix):
                target = 'siglip.base_model.model.' + key[len(prefix):]
                if target in expected and target not in state:
                    state[target] = state.pop(key)
        model.load_state_dict(state)
        settings = json.loads((root / 'siglip_preprocessor_config.json').read_text())
        return EnsembleBundle(runtime.prepare_model(model.eval()), SiglipImageProcessor.from_dict(settings),
                              native.create_transforms(config['image_size']))

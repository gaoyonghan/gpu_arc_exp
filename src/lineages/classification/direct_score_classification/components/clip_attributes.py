"""Vision classifier as defined in syntheticbot's model card."""

from pathlib import Path

from safetensors.torch import load_file
from torch import nn
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

from .loaders import HuggingFaceModelBundle


class MultiTaskClipVisionModel(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.vision_model = CLIPVisionModel(config)
        self.age_head = nn.Linear(config.hidden_size, num_labels['age'])
        self.gender_head = nn.Linear(config.hidden_size, num_labels['gender'])
        self.race_head = nn.Linear(config.hidden_size, num_labels['race'])

    def forward(self, pixel_values):
        pooled = self.vision_model(pixel_values=pixel_values).pooler_output
        return {'age': self.age_head(pooled), 'gender': self.gender_head(pooled), 'race': self.race_head(pooled)}


class ClipAttributeLoader:
    def load(self, model_path, options, runtime):
        root = Path(model_path)
        state = load_file(str(root / 'model.safetensors'))
        sizes = {name: state[f'{name}_head.weight'].shape[0] for name in ('age', 'gender', 'race')}
        model = MultiTaskClipVisionModel(CLIPVisionConfig.from_pretrained(root, local_files_only=True), sizes)
        model.load_state_dict(state)
        processor = CLIPImageProcessor.from_pretrained(root, local_files_only=True)
        return HuggingFaceModelBundle(processor, runtime.prepare_model(model.eval()))

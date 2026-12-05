"""Vision classifier as defined in syntheticbot's model card."""

from torch import nn
import transformers


class MultiTaskClipVisionModel(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.vision_model = transformers.CLIPVisionModel(config)
        self.age_head = nn.Linear(config.hidden_size, num_labels['age'])
        self.gender_head = nn.Linear(config.hidden_size, num_labels['gender'])
        self.race_head = nn.Linear(config.hidden_size, num_labels['race'])

    def forward(self, pixel_values):
        pooled = self.vision_model(pixel_values=pixel_values).pooler_output
        return {'age': self.age_head(pooled), 'gender': self.gender_head(pooled), 'race': self.race_head(pooled)}

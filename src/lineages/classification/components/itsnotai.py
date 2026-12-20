"""BEiT backbone and binary classifier for ItsNotAI v2."""

from torch import nn
from transformers import BeitConfig, BeitModel


class ItsNotAIClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        config = BeitConfig.from_dict(config)
        self.beit = BeitModel(config, add_pooling_layer=True)
        self.binary_head = nn.Sequential(nn.Dropout(0.1), nn.Linear(config.hidden_size, 2))

    def forward(self, pixel_values):
        features = self.beit(pixel_values).last_hidden_state[:, 0]
        return self.binary_head(features)

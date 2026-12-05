from torch import nn


def load_binary_mlp(config, weights):
    width = config['classifier_hidden_dim']
    features = config['combined_dim']
    dropout = config['classifier_dropout']
    head = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, width), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(width, width // 2), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(width // 2, 1))
    head.load_state_dict({key.removeprefix('head.'): value for key, value in weights.items()})
    return head

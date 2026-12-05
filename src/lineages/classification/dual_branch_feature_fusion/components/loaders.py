import numpy as np
import torch


def read_prefixed_state_dict(path):
    # The checkpoint includes NumPy scalar metrics alongside its tensor state dict.
    scalar_types = [(np.core.multiarray.scalar, 'numpy._core.multiarray.scalar'), np.dtype, type(np.dtype('float64'))]
    with torch.serialization.safe_globals(scalar_types):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    groups = {}
    for key, value in checkpoint['model_state_dict'].items():
        prefix, name = key.split('.', 1)
        groups.setdefault(prefix, {})[name] = value
    return groups

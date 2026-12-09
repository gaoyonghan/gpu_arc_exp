"""Model-local workarounds for validated MUSA shape and stride issues."""
import torch
import torch.nn.functional as F


def get_matches_from_scores(scores, threshold):
    # Removing the dustbin row/column creates a strided view. MUSA reductions
    # need a dense matrix to return the same values and indices as CPU.
    batch_size = scores.shape[0]
    matrix = scores[:, :-1, :-1].contiguous()
    max0 = matrix.max(2)
    max1 = matrix.max(1)
    matches0 = max0.indices
    matches1 = max1.indices
    indices0 = torch.arange(matches0.shape[1], device=scores.device)[None]
    indices1 = torch.arange(matches1.shape[1], device=scores.device)[None]
    mutual0 = indices0 == matches1.gather(1, matches0)
    mutual1 = indices1 == matches0.gather(1, matches1)
    values = max0.values.exp()
    zero = values.new_tensor(0)
    scores0 = torch.where(mutual0, values, zero)
    scores1 = torch.where(mutual1, scores0.gather(1, matches1), zero)
    valid0 = mutual0 & (scores0 > threshold)
    valid1 = mutual1 & valid0.gather(1, matches1)
    matches0 = torch.where(valid0, matches0, -1)
    matches1 = torch.where(valid1, matches1, -1)
    matches = torch.stack([matches0,
                           matches1]).transpose(0,
                                                1).reshape(batch_size * 2, -1)
    confidence = torch.stack([scores0, scores1
                              ]).transpose(0, 1).reshape(batch_size * 2, -1)
    return matches, confidence


def configure_lightglue(device):
    if torch.device(device).type == "musa":
        from transformers.models.lightglue import modeling_lightglue
        modeling_lightglue.get_matches_from_scores = get_matches_from_scores


def disk_nms(signal, window_size=5, cutoff=0.0):
    if window_size % 2 != 1:
        raise ValueError("window_size must be odd")
    # Keep an explicit batch and channel dimension through max_pool2d.
    _, indices = F.max_pool2d(signal[:, None],
                              window_size,
                              stride=1,
                              padding=window_size // 2,
                              return_indices=True)
    height, width = signal.shape[-2:]
    locations = torch.arange(height * width,
                             device=signal.device).reshape(1, height, width)
    keep = indices.squeeze(1) == locations
    return keep if cutoff is None else keep & (signal > cutoff)


def configure_disk(device):
    if torch.device(device).type == "musa":
        from kornia.feature.disk import detector
        detector.nms = disk_nms

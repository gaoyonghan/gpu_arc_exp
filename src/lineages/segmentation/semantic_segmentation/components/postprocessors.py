import torch
from torch.nn.functional import interpolate


class SemanticMaskPostprocessor:
    def postprocess(self, model_output, target_sizes):
        dtype = torch.uint8 if model_output.shape[1] <= 256 else torch.uint16
        masks = []
        for logits, size in zip(model_output, target_sizes, strict=True):
            resized = interpolate(
                logits[None].float(), size=size, mode="bilinear", align_corners=False
            )
            mask = resized.argmax(dim=1)[0].to(device="cpu", dtype=dtype)
            masks.append(mask.numpy())
        return masks

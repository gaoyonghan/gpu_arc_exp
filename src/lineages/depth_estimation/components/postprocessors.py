"""Recover one floating-point depth map on the original RGB grid."""

from functools import partial

from torch.nn import functional as F


def sample(output, index, image):
    return output[index]


def sample_field(output, index, image, name):
    return output[name][index]


def resize_to_rgb(depth, index, image, mode, align_corners):
    return F.interpolate(
        depth[None, None],
        size=(image.height, image.width),
        mode=mode,
        align_corners=align_corners,
    )[0, 0]


OPERATIONS = {
    "sample": sample,
    "sample_field": sample_field,
    "resize_to_rgb": resize_to_rgb,
}


def build_postprocessor(spec):
    steps = []
    for step in spec:
        options = dict(step)
        steps.append(partial(OPERATIONS[options.pop("type")], **options))

    def postprocess(output, index, image):
        for operation in steps:
            output = operation(output, index, image)
        expected_shape = (image.height, image.width)
        if tuple(output.shape) != expected_shape:
            raise ValueError(
                f"Expected depth shape {expected_shape}, got {tuple(output.shape)}"
            )
        return output.float().cpu().numpy()

    return postprocess

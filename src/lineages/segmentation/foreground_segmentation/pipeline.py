"""Compose a local foreground network with its input, forward, and mask stages."""

from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def imagenet_array(image, size, resample=Image.Resampling.BILINEAR):
    rgb = np.asarray(image.convert("RGB").resize(size, resample), dtype=np.float32)
    normalized = (rgb / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def load_tensorflow_signature(checkpoint, runtime, signature):
    import tensorflow as tf

    device = str(runtime.device)
    if device.startswith("cuda"):
        index = int(device.partition(":")[2] or 0)
        if index >= len(tf.config.list_logical_devices("GPU")):
            raise RuntimeError(f"TensorFlow could not initialize requested GPU {index}")
        device = f"/GPU:{index}"
    elif device == "cpu":
        device = "/CPU:0"
    with tf.device(device):
        model = tf.saved_model.load(str(checkpoint))
    return model.signatures[signature], device


def load_network(checkpoint, network, model_path, runtime):
    path = Path(model_path) / checkpoint["file"]
    kind = network["type"]
    options = network["kwargs"]
    expected = {"onnx_graph": "onnx", "tensorflow_saved_model": "tensorflow"}.get(
        kind, "torch"
    )
    if checkpoint["type"] != expected:
        raise ValueError(f"{kind} requires a {expected} checkpoint")
    if kind == "onnx_graph":
        return runtime.open_session(path, **options)
    if kind == "tensorflow_saved_model":
        return load_tensorflow_signature(path, runtime, **options)
    if kind == "vaas":
        from ..binary_segmentation.vaas import VaasPredictor

        return VaasPredictor(path, runtime, **options)
    if kind == "isnet":
        from ..binary_segmentation.anime import load_network as load_isnet

        return load_isnet(path, runtime, **options)
    from ..binary_segmentation.torch_foreground import load_model

    return runtime.prepare_model(load_model(path, kind, **options)).eval()


def onnx_imagenet_resize(input_spec, fallback_size):
    height, width = input_spec.shape[-2:]
    if not all(isinstance(size, int) and size > 0 for size in (height, width)):
        height = width = fallback_size
    return partial(imagenet_array, size=(width, height))


def grayscale_resize(image, size):
    gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(gray, dtype=np.float32)[None, ..., None] / 255


def resize_modnet(image, short_edge, stride):
    width, height = image.size
    original_short_edge = min(width, height)
    scaled_width = short_edge * width // original_short_edge
    scaled_height = short_edge * height // original_short_edge
    size = (
        max(stride, scaled_width // stride * stride),
        max(stride, scaled_height // stride * stride),
    )
    pixels = np.asarray(image.resize(size, Image.Resampling.BILINEAR), np.float32)
    normalized = (pixels / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def build_preprocessor(spec, network):
    (step,) = spec["pixels"]
    kind = step["type"]
    options = step.get("kwargs", {})
    if kind == "anime_letterbox":
        from ..binary_segmentation.anime import prepare_image

        return partial(prepare_image, **options)
    if kind == "onnx_imagenet_resize":
        (input_spec,) = network.get_inputs()
        preprocess = onnx_imagenet_resize(input_spec, **options)
    elif kind == "imagenet_resize":
        size = options["size"]
        resample = Image.Resampling[options.get("resample", "BILINEAR")]
        preprocess = partial(imagenet_array, size=(size, size), resample=resample)
    elif kind == "grayscale_resize":
        preprocess = partial(grayscale_resize, **options)
    elif kind == "rmbg14_resize":
        from ..binary_segmentation.torch_foreground import rmbg14_input

        preprocess = partial(rmbg14_input, **options)
    elif kind == "modnet_resize":
        preprocess = partial(resize_modnet, **options)
    else:
        raise ValueError(f"Unknown foreground preprocessing step {kind}")
    return lambda image, metadata: (preprocess(image), None)


def onnx_forward(session):
    (input_spec,) = session.get_inputs()
    dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[
        input_spec.type
    ]
    return lambda pixels: session.run(
        None, {input_spec.name: pixels.astype(dtype, copy=False)}
    )


def tensorflow_forward(signature, device):
    import tensorflow as tf

    _, keyword_inputs = signature.structured_input_signature
    ((name, input_spec),) = keyword_inputs.items()

    def forward(pixels):
        with tf.device(device):
            tensor = tf.convert_to_tensor(pixels, dtype=input_spec.dtype)
            (result,) = signature(**{name: tensor}).values()
        return result

    return forward


def torch_forward(network, runtime, fp16_cuda=False):
    import torch

    dtype = (
        torch.float16
        if fp16_cuda and str(runtime.device).startswith("cuda")
        else torch.float32
    )
    model = network.to(dtype=dtype)

    def forward(pixels):
        tensor = torch.as_tensor(pixels).to(runtime.device, dtype=dtype)
        return model(tensor)

    return forward


def build_forward(spec, network, runtime):
    kind = spec["type"]
    options = spec.get("kwargs", {})
    if kind == "onnx_session":
        return onnx_forward(network, **options)
    if kind == "tensorflow_signature":
        return tensorflow_forward(*network, **options)
    if kind == "torch_model":
        return torch_forward(network, runtime, **options)
    if kind == "vaas_heads":
        return partial(network, **options)
    raise ValueError(f"Unknown foreground forward stage {kind}")


def select_output(output, image, geometry, indices):
    for index in indices:
        output = output[index]
    return output


def onnx_alpha_plane(output, image, geometry):
    output = np.asarray(output)
    if output.ndim != 4 or output.shape[:2] != (1, 1):
        raise ValueError(f"Expected an ONNX foreground plane, got {output.shape}")
    return output[0, 0].astype(np.float32)


def numpy_sigmoid(output, image, geometry):
    return 1 / (1 + np.exp(-np.clip(output, -80, 80)))


def onnx_resize_alpha(probability, image, geometry):
    pixels = (np.clip(probability, 0, 1) * 255).astype(np.uint8)
    with Image.fromarray(pixels) as mask:
        return (
            np.asarray(mask.resize(image.size, Image.Resampling.BILINEAR), np.float32)
            / 255
        )


def modnet_resize_alpha(alpha, image, geometry):
    pixels = (np.clip(alpha.squeeze(), 0, 1) * 255).astype(np.uint8)
    with Image.fromarray(pixels) as matte:
        resized = np.asarray(matte.resize(image.size, Image.Resampling.BILINEAR))
    return resized / 255.0


def binary_mask(
    prediction, image, geometry, threshold, operator=">=", include_alpha=False
):
    details = prediction if isinstance(prediction, dict) else {"alpha": prediction}
    alpha = details["alpha"]
    if alpha.ndim != 2 or not np.isfinite(alpha).all():
        raise ValueError("Native foreground prediction must be a finite image plane")
    mask = (alpha > threshold if operator == ">" else alpha >= threshold).astype(
        np.uint8
    )
    return dict(details, mask=mask) if include_alpha else mask


def torch_resize_plane(output, image, geometry, align_corners=False):
    from ..binary_segmentation.torch_foreground import resize_plane

    return resize_plane(output, image, align_corners)


def minmax_alpha(output, image, geometry, blur_radius=0):
    from ..binary_segmentation.torch_foreground import normalized_mask

    return normalized_mask(output, blur_radius)


def round_alpha(output, image, geometry):
    from ..binary_segmentation.torch_foreground import round_alpha as round_torch_alpha

    return round_torch_alpha(output)


def pil_resize_alpha(output, image, geometry):
    from ..binary_segmentation.torch_foreground import (
        pil_resize_alpha as resize_torch_alpha,
    )

    return resize_torch_alpha(output, image)


def anime_restore_size(output, image, geometry):
    from ..binary_segmentation.anime import restore_size

    return restore_size(output, image, geometry)


def vaas_authenticity(output, image, geometry, alpha):
    from ..binary_segmentation.vaas import authenticity

    return authenticity(output, alpha)


POSTPROCESSORS = {
    "select_output": select_output,
    "onnx_alpha_plane": onnx_alpha_plane,
    "numpy_sigmoid": numpy_sigmoid,
    "onnx_resize_alpha": onnx_resize_alpha,
    "modnet_resize_alpha": modnet_resize_alpha,
    "tensorflow_alpha_plane": lambda output, image, geometry: output.numpy()[0, ..., 0],
    "torch_sigmoid": lambda output, image, geometry: output.float().sigmoid(),
    "torch_resize_plane": torch_resize_plane,
    "torch_to_numpy": lambda output, image, geometry: output.cpu().numpy(),
    "torch_alpha_plane": lambda output, image, geometry: (
        output[0, 0].float().cpu().numpy()
    ),
    "round_alpha": round_alpha,
    "minmax_alpha": minmax_alpha,
    "pil_resize_alpha": pil_resize_alpha,
    "anime_restore_size": anime_restore_size,
    "vaas_authenticity": vaas_authenticity,
    "binary_mask": binary_mask,
}


class ForegroundSegmentationLineage:
    def __init__(self, preprocess, forward, postprocess, inference_context):
        self.preprocess = preprocess
        self.forward = forward
        self.postprocess = postprocess
        self.inference_context = inference_context

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        network = load_network(spec["checkpoint"], spec["network"], model_path, runtime)
        return cls(
            build_preprocessor(spec["preprocess"], network),
            build_forward(spec["forward"], network, runtime),
            tuple(
                partial(POSTPROCESSORS[step["type"]], **step.get("kwargs", {}))
                for step in spec["postprocess"]
            ),
            runtime.inference_context,
        )

    def predict_batch(self, images):
        return [self._predict(image, {}) for image in images]

    def predict_samples(self, samples):
        return [self._predict(sample.image, sample.metadata) for sample in samples]

    def _predict(self, image, metadata):
        pixels, geometry = self.preprocess(image, metadata)
        with self.inference_context():
            output = self.forward(pixels)
            for step in self.postprocess:
                output = step(output, image, geometry)
        return output

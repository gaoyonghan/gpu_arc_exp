"""Backend calls for independent samples, sliding windows and stateful predictors."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.runtime.tensorflow_backend import tf

from .loaders import resolve

try:
    from monai.inferers import SlidingWindowInfererAdapt
except ImportError:
    SlidingWindowInfererAdapt = None


def forward_dpt(model, inputs):
    pixels = inputs["pixel_values"]
    outputs = model.dpt(pixels, output_hidden_states=True, return_dict=True)
    hidden_states = [
        feature
        for index, feature in enumerate(outputs.hidden_states[1:])
        if index in model.config.backbone_out_indices
    ]
    patch_size = model.config.patch_size
    features = model.neck(
        hidden_states=hidden_states,
        patch_height=pixels.shape[-2] // patch_size,
        patch_width=pixels.shape[-1] // patch_size,
    )
    return SimpleNamespace(logits=model.head(features))


def _direct(model, batch, spec, runtime):
    options = spec.get("kwargs", {})
    backend = spec["backend"]
    if backend == "onnxruntime":
        (source,) = model.get_inputs()
        dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[
            source.type
        ]
        return model.run(
            None,
            {
                source.name: np.stack([c.inputs["pixels"] for c in batch]).astype(
                    dtype, copy=False
                )
            },
        )
    if backend == "tensorflow":
        if tf is None:
            raise ImportError("The TensorFlow backend requires tensorflow")

        pixels = tf.stack([c.inputs["pixels"] for c in batch])
        if spec.get("adapter") == "signature":
            ((name, info),) = model.structured_input_signature[1].items()
            (result,) = model(**{name: tf.cast(pixels, info.dtype)}).values()
            return result
        return model(pixels, **options)

    inputs = {}
    for key in spec.get("inputs", batch[0].inputs):
        values = [c.inputs[key] for c in batch]
        if key == "pixels":
            tensor = torch.stack(
                [
                    x
                    if torch.is_tensor(x)
                    else torch.from_numpy(np.ascontiguousarray(x))
                    for x in values
                ]
            )
        else:
            tensor = torch.cat(values)
        if (
            tensor.is_floating_point()
            and spec.get("fp16_cuda")
            and runtime.device.type == "cuda"
        ):
            tensor = tensor.half()
        inputs[key] = runtime.move_batch(tensor)
    if spec.get("adapter") == "dpt_rectangular":
        return forward_dpt(model, inputs)
    args = [inputs.pop("pixels")] if "pixels" in inputs else []
    return model(*args, **inputs, **options)


def _sliding_window(model, context, spec, runtime):
    if SlidingWindowInfererAdapt is None:
        raise ImportError("Sliding window inference requires MONAI")

    pixels = context.inputs["pixels"]
    options = spec["kwargs"]
    if spec.get("adapter") != "class_prompt":
        tensor = torch.as_tensor(pixels, device=runtime.device, dtype=torch.float32)[
            None, None
        ]
        return SlidingWindowInfererAdapt(**options)(tensor, model)

    def window(inputs, **kwargs):
        return model(input_images=inputs, **kwargs).transpose(1, 0)

    with torch.autocast(
        "cuda", dtype=torch.float16, enabled=runtime.device.type == "cuda"
    ):
        return resolve(spec["function"])(
            pixels[None].to(runtime.device),
            predictor=window,
            sw_device=runtime.device,
            device=runtime.device,
            point_coords=None,
            point_labels=None,
            class_vector=torch.tensor([options["class_prompt"]], device=runtime.device),
            prompt_class=None,
            labels=None,
            label_set=None,
            use_cfp=True,
            brush_radius=None,
            val_point_sampler=None,
            **options["window"],
        )


def _video(model, pixels, prompts, init_state):
    frames = {}
    with TemporaryDirectory(prefix="segmentation-video-") as directory:
        for index, image in enumerate(pixels):
            Image.fromarray(image).convert("RGB").save(
                Path(directory) / f"{index:05d}.jpg", quality=95, subsampling=0
            )
        state = model.init_state(video_path=directory, **init_state)
        try:
            for label, mask in prompts.items():
                model.add_new_mask(
                    inference_state=state, frame_idx=0, obj_id=label, mask=mask
                )
            for index, ids, logits in model.propagate_in_video(state):
                if (
                    index in frames
                    or set(ids) != set(prompts)
                    or len(ids) != len(prompts)
                ):
                    raise ValueError("Invalid frame or object IDs")
                frames[index] = (list(ids), logits.float().cpu())
        finally:
            model.reset_state(state)
    if set(frames) != set(range(len(pixels))):
        raise ValueError("Incomplete video prediction")
    return frames


def _image_prompts(processor, pixels, text, boxes, positive_box_label):
    state = processor.set_image(pixels)
    if boxes is None:
        processor.set_text_prompt(text, state)
        return [(state["scores"], state["masks"])]
    outputs = []
    for box in boxes:
        processor.reset_all_prompts(state)
        processor.add_geometric_prompt(box=box, label=positive_box_label, state=state)
        outputs.append((state["scores"], state["masks"]))
    return outputs


def predict(model, contexts, spec, runtime):
    # A precision choice in one recipe must not leak into subsequent models.
    precision = spec.get("matmul_precision")
    if not precision:
        yield from _predict(model, contexts, spec, runtime)
        return

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        yield from _predict(model, contexts, spec, runtime)
    finally:
        torch.set_float32_matmul_precision(previous)


def _predict(model, contexts, spec, runtime):
    strategy = spec["strategy"]
    if strategy == "direct" and spec.get("batch") and len(contexts) > 1:
        shapes = [{k: v.shape for k, v in c.inputs.items()} for c in contexts]
        if all(s == shapes[0] for s in shapes) and not any(c.empty for c in contexts):
            outputs = _direct(model, contexts, spec, runtime)
            for i, ctx in enumerate(contexts):
                if hasattr(outputs, "logits"):
                    yield ctx, SimpleNamespace(logits=outputs.logits[i : i + 1])
                else:
                    yield ctx, outputs[i : i + 1]
            return
    for ctx in contexts:
        if ctx.empty:
            raw = None
        elif strategy == "direct":
            raw = _direct(model, [ctx], spec, runtime)
        elif strategy == "sliding_window":
            raw = _sliding_window(model, ctx, spec, runtime)
        elif strategy == "stateful":
            call = {"image_prompts": _image_prompts, "video": _video}[spec["adapter"]]
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=runtime.device.type == "cuda"
            ):
                raw = call(model, **ctx.inputs, **spec["kwargs"])
        else:
            raise ValueError(f"Unknown inference strategy {strategy}")
        yield ctx, raw

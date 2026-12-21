"""Model calls for direct, sliding-window and stateful inference."""

from types import SimpleNamespace

import torch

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


def run_graph(session, inputs, output_names=None):
    names = output_names or [item.name for item in session.get_outputs()]
    return dict(zip(names, session.run(names, inputs), strict=True))


def forward(model, inputs, spec):
    options = spec.get("kwargs", {})
    if spec["backend"] == "onnx":
        return run_graph(model, inputs, **options)
    if spec.get("adapter") == "signature":
        (result,) = model(**inputs, **options).values()
        return result
    if spec.get("adapter") == "dpt_rectangular":
        return forward_dpt(model, inputs)
    args = [inputs.pop("pixels")] if "pixels" in inputs else []
    return model(*args, **inputs, **options)


def sliding_window(model, context, spec, runtime):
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


def video(model, directory, prompts, num_frames, init_state):
    frames = {}
    state = model.init_state(video_path=directory, **init_state)
    try:
        for label, mask in prompts.items():
            model.add_new_mask(
                inference_state=state, frame_idx=0, obj_id=label, mask=mask
            )
        for index, ids, logits in model.propagate_in_video(state):
            if index in frames or set(ids) != set(prompts) or len(ids) != len(prompts):
                raise ValueError("Invalid frame or object IDs")
            frames[index] = (list(ids), logits.float().cpu())
    finally:
        model.reset_state(state)
    if set(frames) != set(range(num_frames)):
        raise ValueError("Incomplete video prediction")
    return frames


def image_prompts(processor, pixels, text, boxes, positive_box_label):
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

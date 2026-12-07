"""Build upstream call arguments before entering the device timing scope."""

import torch


def tensor_forward(model, values, device, input_name=None):
    pixels = torch.stack(values).to(device)
    if input_name:
        return model, (), {input_name: pixels}
    return model, (pixels,), {}


def da3(model, values, device, **options):
    return model.inference, (), dict(image=list(values), **options)


def depth_pro(model, values, device):
    return model.infer, (values[0].to(device),), {}


def marigold(model, values, device, seed, **options):
    generator = torch.Generator(device=device).manual_seed(seed)
    return model, (), dict(image=values[0], generator=generator, **options)


def lotus(model, values, device, seed, timestep):
    task = torch.tensor([[1.0, 0.0]], device=device)
    embedding = torch.cat([task.sin(), task.cos()], dim=-1).half()
    generator = torch.Generator(device=device).manual_seed(seed)
    return (
        model,
        (),
        dict(
            rgb_in=values[0].to(device),
            prompt="",
            generator=generator,
            num_inference_steps=1,
            timesteps=[timestep],
            task_emb=embedding,
            output_type="np",
            processing_res=0,
            match_input_res=True,
        ),
    )


def depthcrafter(model, values, device, seed, num_inference_steps):
    frames = values[0]
    generator = torch.Generator(device=device).manual_seed(seed)
    return (
        model,
        (frames,),
        dict(
            height=frames.shape[1],
            width=frames.shape[2],
            generator=generator,
            guidance_scale=1.0,
            num_inference_steps=num_inference_steps,
            output_type="np",
        ),
    )


CALLS = {
    "tensor_forward": (tensor_forward, "model_forward", "model_default"),
    "da3": (
        da3,
        "native_inference",
        "upstream_autocast_bfloat16_if_supported_else_float16",
    ),
    "depth_pro": (depth_pro, "native_infer", "model_default"),
    "marigold": (marigold, "diffusers_pipeline", "float32"),
    "lotus": (lotus, "diffusers_pipeline", "float16"),
    "depthcrafter": (depthcrafter, "diffusers_pipeline", "float16"),
}

"""Synchronization and execution metadata for keypoint inference."""

import torch


def synchronize(backend):
    """Wait for work on the devices that participate in keypoint forward."""
    if backend.device.type == "musa":
        torch.musa.synchronize(backend.device)
    elif backend.device.type == "cuda":
        for index in backend.device_ids:
            torch.cuda.synchronize(index)


def device_name(backend):
    """Return the device name for timing and protocol reports."""
    if backend.device.type == "musa":
        return torch.musa.get_device_name(backend.device)
    if backend.device.type == "cuda":
        return torch.cuda.get_device_name(backend.device)
    return "CPU"


def execution_info(backend):
    """Report the active runtime version and precision settings."""
    kind = backend.device.type
    info = {"backend": kind, "logical_device": str(backend.device)}
    if kind == "musa":
        from torch_musa import __version__

        info.update(
            torch_musa=__version__,
            matmul_tf32=torch.backends.musa.matmul.allow_tf32,
            mudnn_tf32=torch.backends.mudnn.allow_tf32,
        )
    elif kind == "cuda":
        info.update(
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
        )
    return info

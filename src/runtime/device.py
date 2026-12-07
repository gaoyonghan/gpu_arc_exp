"""Lazy device selection with explicit MUSA synchronization."""

import importlib

import torch


def select_device(request="auto"):
    if request == "auto":
        request = "musa:0"
    if request == "cpu":
        return torch.device("cpu")
    kind, _, index = request.partition(":")
    index = int(index or 0)
    if kind not in ("musa", "cuda", "mlu"):
        raise ValueError("Supported devices are musa:N, cuda:N and mlu:N")
    if kind != "cuda":
        importlib.import_module("torch_" + kind)
    backend = getattr(torch, kind)
    if not backend.is_available() or not 0 <= index < backend.device_count():
        raise RuntimeError(f"Requested device is unavailable: {request}")
    device = torch.device(kind, index)
    backend.set_device(device)
    if kind == "musa":
        torch.backends.musa.matmul.allow_tf32 = False
        torch.backends.mudnn.allow_tf32 = False
    return device


def synchronize(device):
    if device.type != "cpu":
        getattr(torch, device.type).synchronize(device)


def device_name(device):
    return "CPU" if device.type == "cpu" else getattr(
        torch, device.type).get_device_name(device)


def execution_info(device):
    if device.type == "cpu":
        return {"backend": "cpu", "logical_device": "cpu"}
    if device.type == "musa":
        extension = importlib.import_module("torch_musa")
        return dict(
            backend="musa",
            logical_device=str(device),
            torch_musa=extension.__version__,
            matmul_tf32=torch.backends.musa.matmul.allow_tf32,
            mudnn_tf32=torch.backends.mudnn.allow_tf32,
        )
    if device.type == "cuda":
        return dict(
            backend="cuda",
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
        )
    extension = importlib.import_module("torch_mlu")
    return dict(
        backend="mlu",
        torch_mlu=extension.__version__,
        cnnl_tf32=torch.backends.cnnl.allow_tf32,
        matmul_tf32=torch.backends.mlu.matmul.allow_tf32,
    )

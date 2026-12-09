from importlib import import_module


BACKENDS = {
    "torch": ("src.runtime.torch_backend", "TorchBackend"),
    "onnxruntime": ("src.runtime.onnx_backend", "OnnxBackend"),
}


def create_backend(config):
    name = config["backend"]
    try:
        module_name, class_name = BACKENDS[name]
    except KeyError as error:
        raise KeyError(f"No runtime backend registered for: {name}") from error
    backend_type = getattr(import_module(module_name), class_name)
    return backend_type(config)

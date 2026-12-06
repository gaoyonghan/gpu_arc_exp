from importlib import import_module


BACKENDS = {
    'torch': ('src.runtime.torch_backend', 'TorchBackend'),
    'onnxruntime': ('src.runtime.onnx_backend', 'OnnxBackend'),
}


def create_backend(config):
    name = config['backend']
    try:
        module, class_name = BACKENDS[name]
    except KeyError as error:
        raise KeyError(f'No runtime backend registered for: {name}') from error
    return getattr(import_module(module), class_name)(config)

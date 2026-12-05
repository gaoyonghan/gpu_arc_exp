from src.runtime.torch_backend import TorchBackend


BACKENDS = {"torch": TorchBackend}


def create_backend(config):
    name = config["backend"]
    try:
        backend_type = BACKENDS[name]
    except KeyError as error:
        raise KeyError(f"No runtime backend registered for: {name}") from error
    return backend_type(config)

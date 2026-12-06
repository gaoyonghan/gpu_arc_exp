from src.runtime.torch_backend import TorchBackend

BACKENDS = {"torch": TorchBackend}


def create_backend(config):
    return BACKENDS[config["backend"]](config)

from src.runtime.onnx_backend import OnnxBackend
from src.runtime.tensorflow_backend import TensorFlowBackend
from src.runtime.torch_backend import TorchBackend

BACKENDS = {
    "torch": TorchBackend,
    "onnxruntime": OnnxBackend,
    "onnx": OnnxBackend,
    "tensorflow": TensorFlowBackend,
}


def create_backend(config):
    return BACKENDS[config["backend"]](config)

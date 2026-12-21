"""ONNX Runtime session services with explicit provider selection."""

from contextlib import nullcontext
from importlib import import_module


class OnnxBackend:
    def __init__(self, config):
        try:
            self.ort = import_module("onnxruntime")
        except ImportError as error:
            raise RuntimeError(
                "ONNX Runtime is required for runtime.backend='onnx'"
            ) from error
        self.device_name = config.get("device", "cpu")
        self.device = self.device_name
        self.threads = config.get("threads", 4)
        self.providers = self._providers(self.device_name)

    def _providers(self, device):
        available = set(self.ort.get_available_providers())
        if device == "cpu":
            if "CPUExecutionProvider" not in available:
                raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable")
            return ["CPUExecutionProvider"]
        kind, _, index = device.partition(":")
        provider = {
            "cuda": "CUDAExecutionProvider",
            "maca": "MACAExecutionProvider",
        }.get(kind)
        if not provider or not index.isdecimal():
            raise ValueError(f"Unsupported ONNX Runtime device: {device}")
        if provider not in available:
            raise RuntimeError(f"{device} was requested but {provider} is unavailable")
        settings = {"device_id": int(index)}
        if kind == "cuda":
            settings["arena_extend_strategy"] = "kSameAsRequested"
        return [(provider, settings)]

    def load_session(self, model_path, *, allow_cpu_nodes=False, **kwargs):
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        # A graph may require CPU-only operators. Still require the requested accelerator.
        if self.device_name != "cpu" and not allow_cpu_nodes:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = self.ort.InferenceSession(
            model_path, sess_options=options, providers=self.providers, **kwargs
        )
        active = set(session.get_providers())
        required = (
            "CPUExecutionProvider"
            if self.device_name == "cpu"
            else self.providers[0][0]
        )
        if required not in active:
            raise RuntimeError(
                f"Requested {required}, active providers are {sorted(active)}"
            )
        session.disable_fallback()
        return session

    def prepare_model(self, model):
        return model

    def move_batch(self, batch):
        return batch

    def inference_context(self):
        return nullcontext()

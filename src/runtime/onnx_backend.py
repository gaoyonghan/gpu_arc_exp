from contextlib import nullcontext

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class OnnxBackend:
    def __init__(self, config):
        self.device = config["device"]
        self.threads = config.get("threads", 4)

    def open_session(self, path):
        if ort is None:
            raise ImportError("The ONNX backend requires onnxruntime")

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        providers = ["CPUExecutionProvider"]
        if self.device.startswith("cuda"):
            # Load the environment's CUDA libraries before creating the provider.
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            device_id = int(self.device.partition(":")[2] or 0)
            providers.insert(
                0,
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": device_id,
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                ),
            )
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers
        )
        if (
            self.device.startswith("cuda")
            and session.get_providers()[0] != "CUDAExecutionProvider"
        ):
            raise RuntimeError(
                "ONNX Runtime could not initialize CUDAExecutionProvider"
            )
        return session

    def inference_context(self):
        return nullcontext()

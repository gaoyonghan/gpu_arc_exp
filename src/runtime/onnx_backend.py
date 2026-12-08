from contextlib import nullcontext


class OnnxBackend:
    def __init__(self, config):
        self.device = config["device"]
        self.threads = config.get("threads", 4)

    def open_session(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        providers = ["CPUExecutionProvider"]
        if self.device.startswith("cuda"):
            device_id = int(self.device.partition(":")[2] or 0)
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": device_id}))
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

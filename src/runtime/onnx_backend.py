from contextlib import nullcontext


class OnnxBackend:
    def __init__(self, config):
        name = config.get('device', 'cpu')
        kind, _, index = name.partition(':')
        if kind not in {'cpu', 'cuda'} or (index and not index.isdigit()):
            raise ValueError(f'Invalid ONNX device: {name}')
        self.device_type = kind
        self.device_index = int(index or 0)

    def inference_context(self):
        return nullcontext()

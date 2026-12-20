from contextlib import nullcontext


class OnnxBackend:
    def __init__(self, config):
        name = config.get('device', 'cpu')
        kind, _, index = name.partition(':')
        if kind not in {'cpu', 'cuda', 'mlu'} or (':' in name and (kind == 'cpu' or not index.isdigit())):
            raise ValueError(f'Invalid ONNX device: {name}')
        self.device_type = kind
        self.device_index = int(index or 0)

    def open_session(self, path):
        from src.lineages.detection.components.loaders import open_onnx_session

        if self.device_type == 'cpu':
            return open_onnx_session(path, ['CPUExecutionProvider'], required_provider='CPUExecutionProvider')
        if self.device_type == 'mlu':
            from .onnx_mlu import MLUSession
            session = MLUSession(path, self.device_index)
            self.device = session.device
            self.devices = [self.device]
            return session
        import onnxruntime as ort

        available = ort.get_available_providers()
        provider = next((name for name in ('MACAExecutionProvider', 'CUDAExecutionProvider')
                         if name in available), None)
        if provider is None:
            raise RuntimeError(f'ONNX GPU requested but no MACA or CUDA provider is available: {available}')
        return open_onnx_session(path, [(provider, {'device_id': self.device_index})],
                                 required_provider=provider)

    def inference_context(self):
        return nullcontext()

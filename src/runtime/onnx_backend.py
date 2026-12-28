"""ONNX Runtime session services with explicit provider selection."""
from contextlib import nullcontext
from importlib import import_module


class OnnxBackend:
    def __init__(self, config):
        self.device_name = config.get("device", "cpu")
        self.device = self.device_name
        if self.device_name.startswith("mlu:"):
            import os
            index = self.device_name[4:]
            if not index.isdecimal():
                raise ValueError(f"Invalid MLU device: {self.device_name}")
            for flag in ("ENABLE_FALLBACK_TO_CPU", "ENABLE_MLU_FAIL_FALLBACK"):
                if os.environ.get(flag) != "0":
                    raise RuntimeError(f"Set {flag}=0 before starting Python for strict MLU execution")
            torch = import_module("torch")
            import_module("torch_mlu")
            if not torch.mlu.is_available() or int(index) >= torch.mlu.device_count():
                raise RuntimeError(f"MLU device unavailable: {self.device_name}")
            self.device = torch.device(self.device_name)
            self.devices = [self.device]
            self.providers = None
            return
        self.providers = self._providers(self.device_name)

    @staticmethod
    def _providers(device):
        try:
            ort = import_module("onnxruntime")
        except ImportError as error:
            raise RuntimeError("ONNX Runtime is required for runtime.backend='onnx'") from error
        available = set(ort.get_available_providers())
        if device == "cpu":
            if "CPUExecutionProvider" not in available:
                raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable")
            return ["CPUExecutionProvider"]
        kind, _, index = device.partition(':')
        provider = {'cuda': 'CUDAExecutionProvider', 'maca': 'MACAExecutionProvider'}.get(kind)
        if not provider or not index.isdecimal():
            raise ValueError(f"Unsupported ONNX Runtime device: {device}")
        if provider not in available:
            raise RuntimeError(f"{device} was requested but {provider} is unavailable")
        return [(provider, {"device_id": int(index)})]

    def load_session(self, model_path, **kwargs):
        if self.providers is None:
            if kwargs:
                raise ValueError(f"Unsupported MLU session options: {list(kwargs)}")
            return MluOnnxSession(model_path, self.device)
        try:
            ort = import_module("onnxruntime")
        except ImportError as error:
            raise RuntimeError("ONNX Runtime is required for runtime.backend='onnx'") from error

        options = ort.SessionOptions()
        if self.device_name != 'cpu':
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(model_path, sess_options=options,
                                       providers=self.providers, **kwargs)
        active = set(session.get_providers())
        required = "CPUExecutionProvider" if self.device_name == "cpu" else self.providers[0][0]
        if required not in active:
            raise RuntimeError(f"Requested {required}, active providers are {sorted(active)}")
        session.disable_fallback()
        return session

    def prepare_model(self, model):
        return model

    def move_batch(self, batch):
        return batch

    def inference_context(self):
        return nullcontext()


# Only these two checked graphs use newer schemas with opset-17 equivalents.
_UNITY_FP16 = "341ad75c98ff88775c63e899e7cbbf497c13161e3393b95b620a6cab65052811"
_COMPAT_GRAPHS = {
    "4b2ed609fe0149b98e13ac0540a45dd295ff27c2e875cd72737819e59a665a19",  # Yolo-X
    _UNITY_FP16,  # Unity YOLO
}


def _conversion_graph(path, onnx):
    import hashlib
    graph = onnx.load(path)
    opset = next(x for x in graph.opset_import if not x.domain)
    digest = None
    if opset.version > 17:
        with open(path, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in _COMPAT_GRAPHS:
            init = {x.name: x for x in graph.graph.initializer}
            for node in graph.graph.node:
                if node.op_type == "Resize":
                    # Both defaults are implicit in opset 17.
                    for attr in list(node.attribute):
                        if (attr.name == "antialias" and attr.i == 0) or (
                            attr.name == "keep_aspect_ratio_policy" and attr.s == b"stretch"
                        ):
                            node.attribute.remove(attr)
                elif node.op_type == "ReduceMax":
                    axes = onnx.numpy_helper.to_array(init[node.input[1]]).tolist()
                    if not axes:
                        raise ValueError("Expected static reduction axes")
                    del node.input[1:]
                    attrs = [a for a in node.attribute if a.name != "noop_with_empty_axes"]
                    del node.attribute[:]
                    node.attribute.extend(attrs)
                    node.attribute.append(onnx.helper.make_attribute("axes", axes))
                elif node.op_type == "Reshape":
                    for attr in node.attribute:
                        if attr.name == "allowzero" and attr.i:
                            if 0 in onnx.numpy_helper.to_array(init[node.input[1]]):
                                raise ValueError("Cannot change literal zero dimensions")
                            attr.i = 0
            opset.version = 17
            onnx.checker.check_model(graph)
    for node in graph.graph.node:
        if node.op_type == "CumSum" and not any(a.name == "reverse" for a in node.attribute):
            node.attribute.append(onnx.helper.make_attribute("reverse", 0))
    return graph, digest == _UNITY_FP16


class MluOnnxSession:
    """Execute an ONNX graph via onnx2torch on the requested MLU."""

    def __init__(self, model_path, device):
        import onnx
        import torch
        from onnx2torch import convert

        self.device = device
        graph, self.promote_fp16 = _conversion_graph(model_path, onnx)
        constants = {x.name for x in graph.graph.initializer}
        self.inputs = [x for x in graph.graph.input if x.name not in constants]
        self.outputs = list(graph.graph.output)
        self.dtypes = {x.name: onnx.helper.tensor_dtype_to_np_dtype(x.type.tensor_type.elem_type)
                       for x in self.inputs + self.outputs}
        with torch.mlu.device(device):
            self.model = convert(graph).eval()
            # Match ORT CPU's promoted arithmetic for the verified Unity graph.
            if self.promote_fp16:
                self.model.float()
            self.model.to(device)
        print(f"ONNX execution: onnx2torch on {device}", flush=True)

    def get_inputs(self):
        return list(self.inputs)

    def get_outputs(self):
        return list(self.outputs)

    def run(self, output_names, input_feed):
        import numpy as np
        import torch

        names = [x.name for x in self.outputs]
        requested = output_names or names
        if set(requested) - set(names):
            raise ValueError(f"Unknown ONNX outputs: {requested}")
        if set(input_feed) != {x.name for x in self.inputs}:
            raise ValueError(f"Unexpected ONNX inputs: {list(input_feed)}")
        with torch.mlu.device(self.device), torch.inference_mode():
            tensors = []
            for x in self.inputs:
                value = np.asarray(input_feed[x.name])
                if value.dtype != self.dtypes[x.name]:
                    raise TypeError(f"{x.name} expected {self.dtypes[x.name]}, got {value.dtype}")
                tensor = torch.from_numpy(np.ascontiguousarray(value))
                if self.promote_fp16 and tensor.dtype == torch.float16:
                    tensor = tensor.float()
                tensors.append(tensor.to(self.device))
            cnnl, matmul = torch.backends.cnnl, torch.backends.mlu.matmul
            previous = cnnl.allow_tf32, matmul.allow_tf32
            try:
                cnnl.allow_tf32 = matmul.allow_tf32 = False
                values = self.model(*tensors)
            finally:
                cnnl.allow_tf32, matmul.allow_tf32 = previous
            if isinstance(values, torch.Tensor):
                values = [values]
            result = {}
            for name, value in zip(names, values, strict=True):
                if value.device != self.device:
                    raise RuntimeError(f"{name} on {value.device}, expected {self.device}")
                if self.promote_fp16 and self.dtypes[name] == np.float16:
                    value = value.half()
                result[name] = value.detach().cpu().numpy()
                if result[name].dtype != self.dtypes[name]:
                    raise TypeError(f"Unexpected output dtype for {name}: {result[name].dtype}")
            return [result[name] for name in requested]

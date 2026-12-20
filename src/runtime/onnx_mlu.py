"""Run frozen detector graphs via onnx2torch and torch_mlu."""
from pathlib import Path
import sys
import hashlib
from types import SimpleNamespace

import numpy as np
import onnx
import torch
import torch_mlu


def signature(items):
    for item in items:
        tensor = item.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor.elem_type).lower()
        shape = [d.dim_param or d.dim_value for d in tensor.shape.dim]
        yield SimpleNamespace(name=item.name, shape=shape, type=f'tensor({dtype})')


class MLUSession:
    def __init__(self, path, index):
        sys.path.insert(0, str(Path(__file__).with_name('onnx2torch-1.5.15.zip')))
        try:
            from onnx2torch import convert
        finally:
            sys.path.pop(0)
        self.device = torch.device('mlu', index)
        torch.mlu.set_device(self.device)
        for backend in (torch.backends.cnnl, torch.backends.mlu.matmul):
            backend.allow_tf32 = False
        graph = onnx.load(str(path))
        # Only this frozen YOLO11n graph uses the verified opset-17 subset.
        if graph.opset_import[0].version >= 19:
            with open(path, 'rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != '0690c675a942f4dc4f463b3e4e89520117aeea3fd767784df2934705c91ed11b':
                raise ValueError('Unverified ONNX graph for opset conversion')
            for node in graph.graph.node:
                if node.op_type == "Split" and any(a.name == "num_outputs" for a in node.attribute):
                    raise ValueError("Explicit split sizes required")
            graph.opset_import[0].version = 17
            onnx.checker.check_model(graph)
        self.inputs = list(signature(graph.graph.input))
        self.outputs = list(signature(graph.graph.output))
        for node in graph.graph.node:
            if node.op_type == 'CumSum' and not any(a.name == 'reverse' for a in node.attribute):
                node.attribute.append(onnx.helper.make_attribute('reverse', 0))
        self.model = convert(graph).eval().to(self.device)
        print(f'ONNX via torch_mlu on {self.device}', flush=True)

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    @torch.inference_mode()
    def run(self, output_names, feeds):
        inputs = [torch.from_numpy(np.ascontiguousarray(feeds[x.name])).to(self.device)
                  for x in self.get_inputs()]
        result = self.model(*inputs)
        values = [result] if isinstance(result, torch.Tensor) else result
        if any(t.device != self.device for t in values):
            raise RuntimeError('Expected MLU output tensors')
        outputs = {x.name: t for x, t in zip(self.get_outputs(), values, strict=True)}
        return [outputs[k].cpu().numpy() for k in (output_names or outputs)]
